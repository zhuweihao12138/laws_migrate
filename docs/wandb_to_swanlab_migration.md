# wandb → swanlab 迁移指南

本仓库的统一日志入口 `verl/utils/tracking.py::Tracking` 原生支持 wandb 与 swanlab 双后端，
切换日志后端**不需要改训练代码**，只改配置和环境变量。本文说明三件事：

1. [历史数据迁移](#1-历史数据迁移wandb--swanlab)：把 wandb 上已有的 run 迁到 swanlab
2. [训练脚本切换说明](#2-训练脚本切换说明)：本次已完成的改动，以及如何切回 wandb
3. [环境变量与配置对照](#3-环境变量与配置对照)

## 1. 历史数据迁移（wandb → swanlab）

swanlab 没有官方的 wandb 一键导入工具，本仓库提供了 `scripts/migrate_wandb_to_swanlab.py`：
通过 wandb Public API 拉取 run 的历史数据，按原始 step 用 `swanlab.log(..., step=...)` 重放，
在 swanlab 生成与原曲线一致的新实验。**该脚本对 wandb 只读，不会修改或删除 wandb 上的任何数据。**

### 前置条件

```bash
pip install wandb swanlab
```

- wandb 认证：`export WANDB_API_KEY=<你的key>`，或事先执行 `wandb login`
- swanlab 云端模式：到 [swanlab.ai](https://swanlab.ai) 注册，在 Settings → API Key 获取密钥
- swanlab 本地模式：无需账号

### 用法

```bash
# 迁移 wandb 项目下的全部 run 到 swanlab 云端
export SWANLAB_API_KEY=<你的swanlab key>
python scripts/migrate_wandb_to_swanlab.py \
    --entity <wandb用户名或团队名> \
    --project <wandb项目名>

# 只迁移指定 run（支持 run id 或 run 名）
python scripts/migrate_wandb_to_swanlab.py \
    --entity me --project myproj --runs <run_id1> <run名2>

# 迁移到本地离线看板（无需 swanlab 账号）
python scripts/migrate_wandb_to_swanlab.py \
    --entity me --project myproj --mode local --logdir ./swanlog_migrated
swanlab watch ./swanlog_migrated   # 打开离线看板
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--entity` / `--project` | wandb 的实体与项目名（必填） |
| `--runs` | 要迁移的 run id 或 run 名列表；缺省迁移项目下全部 run |
| `--mode` | `cloud`（默认，云端）/ `local`（本地离线） |
| `--api-key` | swanlab API Key；缺省读 `SWANLAB_API_KEY` 环境变量 |
| `--swanlab-project` | 目标 swanlab 项目名；缺省与 wandb 项目同名 |
| `--logdir` | swanlab 本地日志目录，默认 `./swanlog_migrated` |

### 迁移内容与限制

- **会迁移**：所有数值型指标（train/val 的 loss、reward、success rate 等曲线），按原始 step
  重放；原 run 的超参 config 会写入新实验的配置，并附加 `wandb_run_id` / `wandb_url` 便于溯源。
- **不会迁移**：wandb 的 Table（如 `val/generations`、`paw_use/examples`）、图片等非数值内容，
  脚本会按 key 打印跳过提示；这些数据仍保留在 wandb 上，可随时回去查看。
- 迁移生成的是**新的 swanlab 实验**：曲线一致，但 run id / 创建时间是新的。
- 正在运行（running）的 run 也可迁移，但只包含截至迁移时刻已记录的数据。
- 单个 run 迁移失败不影响其余 run，结束时打印成功/失败统计（全部失败时退出码为 1）。

## 2. 训练脚本切换说明

`examples/grpo_trainer/` 与 `examples/gigpo_trainer/` 下所有使用 wandb 的训练脚本
（共 13 个）已切换为 swanlab，改动点统一为：

```bash
# 原来
export WANDB_API_KEY="<key>"
export WANDB_MODE=online
...
trainer.logger='["console","wandb"]'

# 现在（默认云端，注释里保留本地模式写法）
export SWANLAB_API_KEY="YOUR_SWANLAB_API_KEY"  # swanlab.ai -> Settings -> API Key
export SWANLAB_MODE=cloud
# 本地离线模式（无需账号）：改为 SWANLAB_MODE=local，训练结束后用 `swanlab watch ./swanlog` 查看看板
...
trainer.logger='["console","swanlab"]'
```

使用前把 `YOUR_SWANLAB_API_KEY` 替换为你自己的 key（本地模式则无需替换）。

代码层的同步改动：

- `verl/trainer/ppo/ray_trainer.py` 的 `_log_paw_use_examples` 增加了 swanlab 分支：
  `paw_use/examples` 在 wandb 下是 Table，在 swanlab 下以文本卡片形式记录
  （写入本地 `paw_use_examples.jsonl` 的逻辑不受后端影响）。
- `val/generations` 验证样本日志原本就同时支持两个后端（见 `verl/utils/tracking.py`）。

**如何切回 wandb**：把脚本中上述三行改回 `WANDB_API_KEY` / `WANDB_MODE=online` /
`trainer.logger='["console","wandb"]'` 即可，wandb 相关代码与依赖均未删除。

> 安全提示：原脚本中硬编码过一个 wandb API Key（明文提交，且已进入 git 历史）。
> 本次改动已将其替换为占位符，建议到 wandb 后台轮换（rotate）该 Key。

## 3. 环境变量与配置对照

| wandb | swanlab | 说明 |
|---|---|---|
| `WANDB_API_KEY` | `SWANLAB_API_KEY` | 云端账号认证 |
| `WANDB_MODE=online` | `SWANLAB_MODE=cloud` | 云端记录（swanlab 默认） |
| `WANDB_MODE=offline` | `SWANLAB_MODE=local` | 本地离线记录，之后 `swanlab watch <logdir>` 查看离线看板 |
| — | `SWANLAB_LOG_DIR` | swanlab 本地日志目录，默认 `./swanlog` |
| `trainer.logger=['console','wandb']` | `trainer.logger=['console','swanlab']` | 日志后端（hydra 配置，可同时写多个，如 `['console','swanlab','tensorboard']`） |

注：`SWANLAB_API_KEY` / `SWANLAB_MODE` / `SWANLAB_LOG_DIR` 由 `verl/utils/tracking.py` 读取；
`trainer.logger` 还支持 `wandb` / `mlflow` / `tensorboard` / `console` / `clearml` 等后端，
完整列表见 `verl/utils/tracking.py::Tracking.supported_backend`。

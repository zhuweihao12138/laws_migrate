# 实际验证记录

实现日期：2026-10-19。以下检查确认实验代码能正确采集、计算、更新和恢复，**不把短流程结果当作训练失败的机制结论**。正式 5 个采样重复实验尚未运行。

Python：`/home/weihao/miniconda3/envs/paw310/bin/python`。

## CPU 与静态检查

- 新诊断 CPU 测试：26 项通过。包含原 loss hook 与原更新等价、分量梯度之和、observation mask、CE=0、已有 Adam 状态/RNG/scheduler 精确恢复、分支顺序不变、零范数、全局点积归约、真实 DP minibatch 选择、action token 定位、逐 episode 成功标签、grouped eval 默认限制、公共 probe 零权重 padding、GPU 自动选择、断点身份、进度心跳、配对报告及临时目录异常清理。
- 完整 CPU 回归（上述 26 项 + 原 action-only、observation rollout、task worker runtime、mixed training、PAW、PAW use-weight）：**142 passed、1 skipped**，耗时 94.93 秒。跳过项为原 PAW flash-attn varlen GPU 测试；日志见结果目录的 `logs/cpu_validation_final.log`，复现命令见 README。
- Python 编译检查、两个入口的 bash 语法检查、`git diff --check` 通过。
- 正式与 smoke 配置合成、CLI dry-run 通过。正式 dry-run 为 4608 条 episode、60 个独立 Adam 一步分支、最多 60 个等长位移，完整训练数为 0。

## 实际 GPU 集成检查

输出目录：[integration_smoke_v2_20261019](../../outputs/observation_interference/integration_smoke_v2_20261019/)。自动选择了物理 GPU **2、4**；没有固定使用 6、7。检查后 2、4 已释放。沙箱无法访问 NVIDIA 驱动，实际 GPU 检查在宿主机执行。

这是每任务 2 个目标×8 条 episode、最多 2 步、mini=16、每卡 micro=4 的短流程。实际覆盖：

| 检查 | 已执行的内容 | 结果 |
|---|---|---|
| 三个模型的数据采集 | initial、GRPO280、OBS280；ALFWorld/WebShop 各一个计算批次与一个独立 probe，共 12 批、192 条 episode | 通过；两个训练 checkpoint 的 actor、Adam、scheduler 和 rollout RNG 读取成功；实际计算/probe 目标无交集 |
| 四类梯度 | initial 的 repeat 0、native layout；四个主分量及两任务各自的 KL/entropy，共 8 次独立反传 | 通过；0 次真实 optimizer 更新；8 次状态恢复检查通过，参数恢复最大误差为 0；输出 240 行 norm、180 行 cosine |
| 带历史 Adam 的一步分支 | GRPO280 的 ALFWorld-action、ALFWorld-action+obs、WebShop-action、WebShop-action+obs | 四个分支均通过；每个 attempts=1、updates=1；更新前后恢复检查通过，参数恢复误差为 0 |
| 等长 observation 位移 | GRPO280 的 ALFWorld-obs_ce、WebShop-obs_ce | 均通过；共同半径约 0.00280675，实际长度相对误差分别约 0.00448%、0.00484%，均低于 1% |
| 等长 GRPO 位移 | GRPO280 的 ALFWorld-grpo、WebShop-grpo | 两项正确标记无效：本次短采样优势全为 0，原始 GRPO 梯度为 0；没有伪造方向或把无效项纳入均值 |
| 公共成功动作 probe | 检查健康 GRPO280 的两步短轨迹 | 两任务均无成功 episode，明确记录 `no_successful_grpo280_trajectory`，不生成有效的公共成功动作 NLL 结论 |
| 报告与断点 | CPU 单独读取现有缓存并生成 CSV、PNG、中文报告 | 通过；报告明确显示梯度 1/6、干预 8/24，整套 smoke 尚未跑齐 |

GRPO280 的真实 baseline：每个 rank 有 29 个 Adam state 条目，参数为 FP32，LR=1e-6，scheduler last_epoch=280。评分前后检查覆盖参数、buffer、Adam、scheduler、Python/NumPy/Torch CPU/CUDA RNG、模型模式与 actor config。上述所有分支均能精确回到同一个 baseline。

可检查的实际产物：

- [自动报告](../../outputs/observation_interference/integration_smoke_v2_20261019/report.md)
- [集成检查摘要](../../outputs/observation_interference/integration_smoke_v2_20261019/integration_checks.json)
- [更新与恢复原始表](../../outputs/observation_interference/integration_smoke_v2_20261019/tables/update_checks.csv)
- [梯度原始表](../../outputs/observation_interference/integration_smoke_v2_20261019/tables/gradient_cosines.csv)

已执行的一步干预命令：

```bash
PYTHON=/home/weihao/miniconda3/envs/paw310/bin/python \
  bash examples/grpo_trainer/run_observation_interference.sh interventions \
  --smoke-profile --models grpo280 --resume \
  --output-dir outputs/observation_interference/integration_smoke_v2_20261019
```

其余模型、重复和 layout 的 GPU 组合未全部执行。开发时曾在完整采集结束、initial/native 梯度完成后主动停止阶段运行，因此早期日志含有人工停止产生的 KeyboardInterrupt；它们不是训练崩溃证据。要补齐短流程，可运行 `smoke --resume --output-dir outputs/observation_interference/integration_smoke_v2_20261019`。正式实验按 README 的 `all` 命令使用新的正式目录。

## 工作区临时文件检查

按仓库 `CLAUDE.md`，最终入口将本次临时文件、Ray session、object store 映射文件和运行时缓存放在工作区 `tmp/`。这项收尾修改另用真实 Ray 本地实例验证：不加载训练模型、`num_gpus=0`，实际启动 worker，确认其 `tempfile.gettempdir()` 位于工作区，关闭实例后 session 与临时目录均被清理。记录见 `logs/runtime_local_check.log`。GPU 协作锁文件留在工作区内，关闭句柄即解锁，不删除可能仍被其他诊断进程使用的锁文件。

## 开发检查修复的实际问题

- Ray/faulthandler 要求日志 Tee 暴露 `fileno` 等原流属性，现已转发。
- 仓库 vLLM 禁止 `free_cache_engine=True` 与 `enforce_eager=False` 的组合。正式配置保持原训练的 `free_cache_engine=False`；smoke 使用 eager 缩短预热，仅用于流程检查。
- 生成序列的 BPE 切分不必与重新编码一致。action 内容定位改为原 token 解码前缀的边界映射，记录 `action_mask_version=2`；旧 smoke 的派生 action mask 已重建，训练 token、优势和 old/ref LP 不变。评分读取旧缓存时检查版本并重新定位。
- 进度心跳的事件名与分支 `label` 参数存在重名，真实 GPU 检查发现后已修复，并补充回归检查。
- 未运行的梯度 layout 不再生成整张 N/A 的热图，避免将缺失单元误读为已有结果。

这些是实现正确性检查。当前尚不能据此断言 observation 跨任务方向冲突、共享 Adam 放大或失败轨迹反馈就是训练崩溃的原因。

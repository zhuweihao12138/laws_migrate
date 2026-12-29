# 加入 observation CE 后的持续学习失败现象

本文记录用户已经确认的训练现象。

## 研究背景

研究思路是在训练 agent 时，除了训练 action，还利用环境提供的 observation 做额外的监督学习，以提高任务成功率。测试时仅执行 action，不要求模型预测 observation。

本文关注将这一思路扩展到持续学习后的表现：使用同一个模型，在 ALFWorld 和 WebShop 两个任务之间交替训练；action 使用 GRPO 训练，额外的 observation 监督使用普通交叉熵损失（CE）。

## 已确认的现象

| 训练场景 | 训练方式 | 已观察到的表现 |
|---|---|---|
| 单任务训练 | 在 action GRPO 上加入 observation CE | 相对仅训练 action，没有明显退化，未出现持续学习中的崩溃现象 |
| ALFWorld 与 WebShop 交替训练 | 仅使用 GRPO 训练 action | 训练正常 |
| ALFWorld 与 WebShop 交替训练 | GRPO 训练 action，同时加入 observation CE | 训练出现崩溃 |

关键现象是：**普通 observation CE 在单任务训练中没有造成明显退化，但在两个任务交替训练的持续学习设置中，会伴随训练崩溃；仅使用 action GRPO 的交替训练则正常。**

下面补充这两条持续学习运行中实际记录的成功率、退化时间线及伴随指标。单任务部分保留用户已确认的结论。

## SwanLab 记录来源与指标口径

以下数值从原运行的 SwanLab 本地 `.swanlab` 文件读取，并与同步输出的 `train.log` 核对。项目为 `verl_agent_alfworld_webshop_qwen2.5_1.5b`，workspace 为 `zhuweihao12138`。

| 训练方式 | 原运行名称 | SwanLab run ID | 本地已有记录 |
|---|---|---|---|
| 仅 action GRPO | `grpo_alfworld_webshop_20261015_220216` | `ioehg57z` | 320 个训练 step，16 次验证，最后验证为 step 320 |
| action GRPO + observation CE | `grpo_obs_alfworld_webshop_20261014_163313` | `3bpvz1q8` | 287 个训练 step，14 次验证，最后验证为 step 280 |

两条运行均关闭 PAW。前者关闭 observation prediction，后者启用普通 observation CE，系数为 1。任务按 ALFWorld、WebShop 逐步交替：奇数 global step 为 ALFWorld，偶数为 WebShop。

本文的成功率曲线使用 `val/alfworld/success_rate` 和 `val/webshop/success_rate`，每 20 个 global step 验证一次。它们与训练批次的 `train/<task>/episode/success_rate` 分开记录；WebShop 的 `webshop_task_score (not success_rate)` 不作为成功率。

global step 表示一次任务采样与训练迭代，一个 step 内可以执行多次 Adam 更新。训练批次成功率来自本 step 更新前采集的轨迹；验证成功率在本 step 更新后测量。因此，下文的 step 5 表示最早观察到训练批次成功率归零的位置，不能直接解释为“第 5 次 Adam 更新导致崩溃”。

## 已观察到的退化时间线

### ALFWorld：训练早期就严重退化

加入 observation CE 后，第 1 个训练批次成功率为 **13.28125%**，step 3 降到 **3.90625%**，step 5 的第 3 个 ALFWorld 采样批次首次为 **0%**，平均 episode 长度同时达到上限 **50 步**。step 5 指标的写入时间是北京时间 **2026-10-14 17:17:37**；这是日志记录时间。

step 5 之后偶有非零成功批次，但没有恢复到第 1 个批次的水平：后续 ALFWorld 训练批次成功率最高为 **5.46875%**；本地记录的 144 个 ALFWorld 训练批次中，91 个为 0%。

首次验证在 **step 20**，ALFWorld 成功率已经为 **0%**，指标写入时间为北京时间 **2026-10-14 18:53:27**。全部 14 个验证点中，**12 个为 0%**；另外两个是 step 120 的 **0.78125%** 和 step 280 的 **3.125%**。因此，现有记录呈现的是很早出现并长期持续的低成功率。

### WebShop：中途上升，随后明显回落

同一条 CE 运行中，WebShop 的验证成功率起初较低，step 160 达到 **29.296875%**，step 200 达到本次记录的最高值 **50.390625%**。随后依次为：

| Global step | WebShop 验证成功率 |
|---:|---:|
| 200 | 50.390625% |
| 220 | 46.875% |
| 240 | 22.65625% |
| 260 | 29.296875% |
| 280 | 12.109375% |

从 step 200 到 step 280 下降 **38.28125 个百分点**，期间 step 260 有反弹。验证记录能确定 step 220 已开始回落、step 240 已明显下降，不能精确指定两个验证点之间的某一次更新为崩溃时刻。

### 仅 action GRPO：有短期低谷，后续能够恢复

action-only 运行也有波动，例如 WebShop 在 step 140 为 **4.6875%**，ALFWorld 在 step 180 为 **3.125%**。随后两任务均恢复：step 280 的 ALFWorld / WebShop 成功率为 **72.65625% / 55.46875%**，step 320 为 **64.0625% / 64.453125%**。

相同 step 280 下，CE 运行的两任务成功率分别为 **3.125% / 12.109375%**。

## 完整验证成功率曲线

下图连接所有已记录的验证点，未做平滑。CE 运行最后一个验证点为 step 280，此后的空缺不补成 0。

![两条持续学习运行的验证成功率](assets/observation_ce_continual_learning/validation_success_rates.png)

下表保留两位小数，原始精度见 [验证成功率 CSV](assets/observation_ce_continual_learning/validation_success_rates.csv)。

| Global step | ALFWorld：仅 action | ALFWorld：加 CE | WebShop：仅 action | WebShop：加 CE |
|---:|---:|---:|---:|---:|
| 20 | 8.59% | 0.00% | 5.86% | 0.39% |
| 40 | 18.75% | 0.00% | 9.38% | 1.17% |
| 60 | 12.50% | 0.00% | 7.03% | 5.86% |
| 80 | 15.63% | 0.00% | 14.84% | 4.30% |
| 100 | 14.84% | 0.00% | 30.47% | 6.25% |
| 120 | 14.84% | 0.78% | 44.14% | 6.64% |
| 140 | 32.03% | 0.00% | 4.69% | 3.13% |
| 160 | 34.38% | 0.00% | 37.50% | 29.30% |
| 180 | 3.13% | 0.00% | 54.69% | 12.89% |
| 200 | 54.69% | 0.00% | 59.38% | 50.39% |
| 220 | 58.59% | 0.00% | 65.63% | 46.88% |
| 240 | 73.44% | 0.00% | 58.59% | 22.66% |
| 260 | 50.78% | 0.00% | 63.28% | 29.30% |
| 280 | 72.66% | 3.13% | 55.47% | 12.11% |
| 300 | 67.19% | — | 56.25% | — |
| 320 | 64.06% | — | 64.45% | — |

## 低成功率同时出现的训练指标

以下均为 CE 运行中 ALFWorld 的训练记录。observation CE 对应日志字段 `actor/world_model_loss`。

| Global step | 训练批次成功率 | 平均 episode 长度 | 动作有效比例 | observation CE |
|---:|---:|---:|---:|---:|
| 1 | 13.28% | 46.34 | 82.14% | 0.7097 |
| 3 | 3.91% | 49.11 | 98.52% | 0.3118 |
| 5 | 0.00% | 50.00 | 99.42% | 0.2059 |
| 15 | 0.00% | 50.00 | 100.00% | 0.0776 |
| 25 | 0.00% | 50.00 | 100.00% | 0.0142 |

这些记录中，observation CE 降低、高动作有效比例和低任务成功率同时存在。step 5、15、25 均记录了 25 次 optimizer 更新尝试及 25 次实际更新。运行在成功率退化后仍有后续训练记录，本地 SwanLab 训练指标一直记录到 step 287。

逐步数值与来源保存在：

- [训练指标 CSV](assets/observation_ce_continual_learning/training_observations.csv)：包含训练批次成功率、episode 长度、动作有效比例、CE、梯度范数、更新计数及 UTC 写入时间。
- [来源记录](assets/observation_ce_continual_learning/sources.json)：包含 run 身份、源文件路径与 SHA256、相关配置及日志核对数量；共核对了 6097 个标量值，核对时考虑终端只保留三位小数。
- [仅 action 的 SwanLab 原记录](../swanlog/run-20261015_220937-ioehg57z/run-ioehg57z.swanlab)及其 [train.log](../outputs/verl_agent_alfworld_webshop_qwen2.5_1.5b/grpo_alfworld_webshop_20261015_220216/20261015_220216/train.log)。
- [加入 CE 的 SwanLab 原记录](../swanlog/run-20261014_163936-3bpvz1q8/run-3bpvz1q8.swanlab)及其 [train.log](../outputs/verl_agent_alfworld_webshop_qwen2.5_1.5b/grpo_obs_alfworld_webshop_20261014_163313/20261014_163313/train.log)。

## 对应训练脚本

- 仅训练 action 的交替训练：[run_alfworld_webshop_grpo_qwen2.5_1.5b.sh](../examples/grpo_trainer/run_alfworld_webshop_grpo_qwen2.5_1.5b.sh)。
- 加入 observation CE 的交替训练：[run_alfworld_webshop_grpo_obs_qwen2.5_1.5b.sh](../examples/grpo_trainer/run_alfworld_webshop_grpo_obs_qwen2.5_1.5b.sh)。

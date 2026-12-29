# ALFWorld / WebShop 的 PAW joint 训练接入计划

本文记录 PAW joint 的接入设计。训练主链路、梯度诊断和两个启动脚本已实现；使用方法见第 11 节，验证情况见第 12 节。

## 1. 目标与交付物

以现有 `run_alfworld_webshop_grpo_joint_obs_qwen2.5_1.5b.sh` 为基础，新增使用标准 PAW 的 joint 训练入口。

计划新增两个脚本，均放在 `examples/grpo_trainer/`：

- `run_alfworld_webshop_paw_joint_qwen2.5_1.5b.sh`：从基础模型开始训练，也承接共用启动逻辑。
- `run_alfworld_webshop_paw_joint_qwen2.5_1.5b_resume.sh`：校验续训参数后调用上述脚本，恢复同一 PAW joint 实验。

接入范围为现有标准 PAW：转移去重、不确定性筛选、CMAE 观测预测损失、奖励自适应系数。`paw.use_weight.enabled=False`，本次不接入 use-weight v1 / v3。

保留 joint 的采样、任务权重、mini-batch 划分、优化器更新和梯度记录方式。现有 GRPO joint、GRPO joint + observation CE、交替 PAW 的脚本及其默认行为保持独立。

## 2. 代码检查结论

以下记录接入前的代码行为，作为修改依据；已有设计文档仅作参考。

| 检查位置 | 接入前行为 | 接入要求 |
| --- | --- | --- |
| [混合 PAW 脚本](../examples/grpo_trainer/run_alfworld_webshop_paw_qwen2.5_1.5b.sh) | 使用 `ppo_alfworld_webshop_mixed`，任务交替更新 | 复用 PAW 参数，训练调度以 joint 脚本为准 |
| [目标 joint obs 脚本](../examples/grpo_trainer/run_alfworld_webshop_grpo_joint_obs_qwen2.5_1.5b.sh) | 使用 `ppo_alfworld_webshop_joint`，PAW 关闭，普通观测 CE 开启 | 新脚本使用同一 joint 配置，开启 PAW |
| [rollout_loop.py](../agent_system/multi_turn_rollout/rollout_loop.py) | 已有 PAW 去重、筛选、追加预测轮和两种 mask | 直接复用，按任务分别执行 |
| [ray_trainer.py](../verl/trainer/ppo/ray_trainer.py) 的 `_prepare_joint_task_batch()` | 已调用 `_set_task_mode()` 和 `_prepare_observation_masks()`；但优势计算写死 `paw_reward_adaptive=False`，也没有设置 `wm_ep_rmax` | 补齐奖励自适应数据和更新前处理 |
| [dp_actor.py](../verl/workers/actor/dp_actor.py) 的 `update_policy()` | 已支持标准 PAW CMAE 和奖励自适应 | 复用现有损失；为诊断补充实际辅助损失字段 |
| [fsdp_workers.py](../verl/workers/fsdp_workers.py) 的 `joint_update_actor()` | 两任务分别计算半权重梯度，合并后更新 | 预计无需改动更新逻辑，验证 PAW 字段完整传递 |
| [gradient_diagnostics.py](../verl/utils/gradient_diagnostics.py) | `validate_diagnostics()` 明确禁止 PAW；观测分量使用 `observation_prediction.loss_coefficient` | 支持标准 PAW，并读取实际生效的 PAW 辅助损失 |
| [mixed_env.py](../verl/trainer/ppo/mixed_env.py) 与断点加载逻辑 | 签名包含 PAW、observation 和任务参数；joint 与交替训练有模式校验 | 保留严格校验，新增 PAW joint 续训覆盖 |

因此，只在启动脚本中设置 `paw.enabled=True` 不足以完成接入。按目标脚本当前默认值，梯度诊断会先拒绝 PAW；即使关闭诊断，actor 仍会缺少奖励自适应所需的 `wm_ep_group_mean` 和正数 `wm_ep_rmax`。

## 3. 训练目标与更新流程

每个 global step，两个任务都在参数更新前完成 rollout 和数据准备。分别计算各自的奖励、GRPO 优势、PAW 筛选结果和奖励系数，之后沿用现有 joint mini-batch 配对。

每对 mini-batch 的目标为：

```text
L_joint = 0.5 * L_alfworld + 0.5 * L_webshop

L_task = L_GRPO + kl_coef * L_KL - entropy_coef * H
         + paw_loss_coefficient * L_PAW

L_PAW = aggregate_obs_tokens[c_g * (1 - p) * I(p <= cmae_threshold)]
c_g   = max(0, (R_max - group_reward_mean) / R_max)
```

- `p` 是模型对真实下一观测 token 的预测概率，CMAE 复用现有 `compute_world_model_loss()`。
- CMAE 超过阈值的 token 不贡献损失，但分母仍按现有观测 mask 聚合，不能改为只对低概率 token 求平均。
- `group_reward_mean` 沿用现有 GRPO 输出口径，包含当前奖励处理的影响，不另算成功率。当前默认跨环境步统计，不能简单等同于轨迹成功比例。
- ALFWorld 和 WebShop 当前注册的 `R_max` 都是 `10.0`，仍按任务查询和传递，避免依赖这个数值恰好相同。
- 两个任务分别做组内统计和 PAW 筛选，不把两个任务的 `uid` 或筛选候选混在一起。
- 追加预测轮不参与 PPO、KL 或熵；仅观测答案参与 PAW。PAW 开启后不再额外叠加普通 observation CE。

一个 global step 可以包含多对 mini-batch，因此可以有多次 optimizer 更新。每对先累积两个任务各 `0.5` 的梯度，再统一裁剪并执行一次 `optimizer.step()`。学习率调度沿用当前逻辑，在该 global step 最后一对更新后推进一次。

## 4. Trainer 的具体修改

修改 `ray_trainer.py`，重点是 `_prepare_joint_task_batch()`：

1. 调用 `_set_task_mode(task)` 后保存本任务的奖励自适应状态和 `R_max`，避免后续切换任务时混用状态。
2. 保留现有 PAW rollout 和 `_prepare_observation_masks()`，使用已有去重与 `wm_selector_*` 决策。
3. 将 `compute_advantage()` 的 `paw_reward_adaptive` 从固定 `False` 改为本任务实际是否需要奖励自适应。启用时生成 `batch.batch['wm_ep_group_mean']`。
4. 将本任务的 `R_max` 写入 `batch.meta_info['wm_ep_rmax']`。确认切分、DP 分发及诊断数据包装均保留它。
5. 对奖励系数为零的行，沿用普通 PAW 更新前清零 `world_model_mask` 的规则，并记录各任务的 `paw_filter/reward_zero_rows`。诊断和真实训练必须使用同样的处理结果。
6. 如复用普通 PAW 对零系数行剥离预测轮的省算逻辑，attention 修改必须临时进行，并通过 `try/finally` 恢复；诊断和真实更新也必须保持一致。

奖励自适应关闭时，不要求 `wm_ep_group_mean` 或 `wm_ep_rmax`。PAW 关闭时，继续执行原有 GRPO / observation CE 分支。

`_fit_joint()` 的任务顺序、`split_joint_batches()` 的划分方式和 `joint_update_actor()` 的任务权重均沿用现有实现，不把两套不同长度的输入直接拼成一个普通 PPO batch。

## 5. 梯度诊断接入

目标 joint obs 脚本当前默认开启固定参数梯度诊断。新 PAW joint 入口计划保留该默认值，因此诊断适配属于本次实现范围。

### 5.1 使用实际辅助损失

在 `dp_actor.py` 的现有诊断 hook 中新增 `obs_scaled`，值直接使用本次训练计算出的 `wm_loss_scaled`，无观测监督时返回可求导的零。

保留已有 `obs_ce` 字段及其行为，避免影响 `diagnostics/` 中现有调用方。在线 joint 诊断改读 `obs_scaled`，不再自行乘普通 CE 的系数。

这样普通 CE 使用 `observation_prediction.loss_coefficient`，PAW 使用 `paw.loss_coefficient`，且 PAW 分量自然包含 CMAE 阈值、奖励系数和训练时的 mask。

### 5.2 校验与日志

- `validate_diagnostics()` 放行本次支持的标准 PAW CMAE，继续拒绝未适配的 use-weight 模式，并保留已有 FSDP、卡数、SP、静态 batch、PPO epoch 和 LoRA 限制。
- PAW 的 `obs` 分量定义为实际加权后的 PAW 辅助损失梯度；`grpo`、`total` 和 joint 的 `0.5/0.5` 定义不变。
- 日志增加明确的训练方法、辅助损失类型和实际损失系数。PAW 使用 `method=grpo_paw`、`obs_loss_type=cmae`，不继续标成普通 `grpo_obs`。
- 继续在 step 1 和每 10 step 检测，保持固定参数、原 mini-batch、不裁剪、不推进 optimizer / scheduler、恢复 RNG 和模型状态的语义。
- 覆盖空观测监督、所有奖励系数为零、所有观测 token 超过 CMAE 阈值的情况，沿用零范数和无效余弦的处理。

开发时可先关闭诊断验证训练主链路；交付前需要完成诊断开启时的验证。

## 6. 新训练脚本

新脚本从当前 joint obs 脚本提取完整启动参数，复用 `ppo_alfworld_webshop_joint.yaml`，无需新增 YAML 或修改全局默认值。

### 6.1 核心参数

| 配置 | 默认值 | 说明 |
| --- | --- | --- |
| `algorithm.adv_estimator` | `grpo` | 沿用 joint GRPO |
| `env.mixed.update_mode` | `joint` | 每个 global step 使用两个任务 |
| `observation_prediction.enabled` | `True` | 允许追加观测预测轮 |
| `paw.enabled` | `True` | 使用 PAW 辅助损失 |
| `paw.selection_ratio` | `0.75` | 对去重后的转移做不确定性筛选 |
| `paw.selector_valid_only` | `False` | 与参考 PAW 脚本一致，可通过环境变量覆盖 |
| `paw.loss_type` | `cmae` | 使用标准 PAW |
| `paw.cmae_threshold` | `0.2` | CMAE 概率阈值 |
| `paw.loss_coefficient` | `1.0` | 与参考 PAW 脚本一致 |
| `paw.reward_adaptive` | `True` | 启用组奖励自适应 |
| `paw.use_weight.enabled` | `False` | 本次使用标准 PAW |
| `gradient_diagnostics.enabled` | `True` | 与当前目标脚本一致，可关闭 |

PAW 模式的损失强度使用 `PAW_LOSS_COEFFICIENT`，不继承目标脚本的 `OBSERVATION_LOSS_COEFFICIENT=0.2`。普通 CE 的 `token_selection_ratio` 不作为 PAW 筛选参数；在两个新入口中采用相同的固定默认值，避免影响断点签名的一致性。

顶部提供 `PAW_SELECTION_RATIO`、`PAW_SELECTOR_VALID_ONLY`、`PAW_CMAE_THRESHOLD`、`PAW_LOSS_COEFFICIENT`、`PAW_REWARD_ADAPTIVE` 和 `GRADIENT_DIAGNOSTICS_ENABLED` 环境变量。实验名记录 `paw_joint`、阈值、筛选比例、损失系数、奖励自适应、有效候选开关及 goal split。

### 6.2 沿用当前 joint 的资源与预算

- 每个任务 `train_data_size=8`，`group_size=8`，每轮各采样 64 条轨迹；不能误抄交替 PAW 脚本的 `train_data_size=16`。
- ALFWorld 的 prompt / response 上限为 `2048 / 512`，PPO mini / micro batch 为 `256 / 32`。
- WebShop 的 prompt / response 上限为 `4096 / 512`，PPO mini / micro batch 为 `64 / 8`。
- ALFWorld 训练和验证的 `envs_per_worker` 均为 `4`；WebShop 为 `8`。其他环境参数沿用当前目标脚本。
- 默认使用两张 GPU，`CUDA_VISIBLE_DEVICES=0,1`，支持环境变量覆盖。
- 总训练预算 `320`，验证与正式保存间隔为 `10`，临时保存间隔为 `5`，`test_before_interval=False`。
- vLLM 的 `max_model_len=4608` 继续覆盖动作生成的最大 prompt + response；训练端追加真实观测后的完整序列仍须通过现有模型上下文检查。

追加观测会增加训练显存和时间。先保留当前 batch 默认值，用小规模真实运行检查；若需要降低 micro batch，须在训练与续训中使用一致配置。

### 6.3 启动行为

- 保留 engine 参数、Hydra 参数透传、环境变量覆盖和 `set -eo pipefail`。
- 所有数据准备、日志目录创建和临时目录初始化放在正常训练分支；`--cfg job` 只解析配置，不启动训练，也不创建这些目录。
- 新入口的训练日志和诊断 JSONL 放在对应 `OUTPUT_DIR`。
- 不调整现有共用脚本中的临时目录设置。

## 7. 继续训练脚本

续训脚本采用轻量包装方式，调用新训练脚本，避免复制整套 PAW、环境和资源参数。

正常续训必须显式提供 `RESUME_CKPT`，不硬编码某次实验路径。配置查看允许不提供断点。

训练启动前检查：

1. 路径末级为 `global_step_<number>`。
2. 包含 `actor/`、`data.pt` 和 `mixed_state.pt`。
3. trainer 加载时继续校验 joint 模式、配置签名、任务顺序和任务进度。

设置 `trainer.resume_mode=resume_path`、`trainer.resume_from_path`，并将 `trainer.default_local_dir` 指向断点的父目录。新日志使用新的输出目录，新断点继续写入原实验目录。

训练脚本与续训脚本的 PAW 参数、observation 参数和 worker 布局保持一致。不照搬现有 joint obs 续训脚本中为某个历史实验设置的 worker 布局覆盖。

`trainer.total_epochs` / `trainer.total_training_steps` 是包含已完成步数的总预算。例如从 100 恢复到总预算 320，继续执行剩余 220 个 global step。

**兼容边界：**

- 新 PAW joint 断点支持完整续训，恢复模型、优化器、调度器、数据进度及已有 RNG / 环境进度状态。
- 旧交替 PAW 断点与 joint 模式不兼容；旧 joint observation CE 断点与新 PAW 配置签名不一致，也不能直接完整恢复。
- 如需用旧模型开始新的 PAW joint 实验，应使用另行说明的模型权重初始化流程；不能通过放宽断点签名冒充原实验续训。
- `selector_valid_only` 等会改变训练行为的参数，续训时必须与源实验一致。

## 8. 预计涉及的文件

| 文件 | 计划操作 |
| --- | --- |
| `examples/grpo_trainer/run_alfworld_webshop_paw_joint_qwen2.5_1.5b.sh` | 新增主训练入口 |
| `examples/grpo_trainer/run_alfworld_webshop_paw_joint_qwen2.5_1.5b_resume.sh` | 新增续训包装入口 |
| `verl/trainer/ppo/ray_trainer.py` | 补齐 PAW joint 奖励字段、零系数处理和诊断方法标记 |
| `verl/workers/actor/dp_actor.py` | 为诊断暴露已计算的 `obs_scaled`，保留已有 hook 字段 |
| `verl/utils/gradient_diagnostics.py` | 支持标准 PAW 校验、读取实际辅助损失和记录正确元信息 |
| `tests/trainer/ppo/test_mixed_env_training.py` | 覆盖 PAW joint 数据准备、字段传递及断点恢复 |
| `tests/trainer/ppo/test_task_worker_runtime.py` | 覆盖 PAW 两任务梯度累积与实际更新 |
| `tests/trainer/ppo/test_gradient_diagnostics.py` | 覆盖 PAW 诊断分量、系数和状态恢复 |
| `tests/trainer/ppo/gradient_diagnostics_distributed.py` | 扩展分布式诊断验证中的 PAW 场景 |
| `tests/trainer/ppo/test_mixed_launchers.py` | 覆盖两个新入口的配置、参数透传和失败处理 |

`core_algos.py`、`rollout_loop.py`、joint YAML 和 FSDP joint 更新逻辑预计不需要修改。若验证发现接口问题，再补最小范围的修改。

## 9. 实施与验证顺序

1. **补齐 PAW joint 数据准备。** 验证每个任务的 `wm_ep_group_mean`、`wm_ep_rmax`、筛选 mask 和零系数处理。先用诊断关闭的模式跑通训练逻辑。
2. **适配梯度诊断。** 使用真实 `obs_scaled`，验证 PAW 系数与普通 CE 系数故意不同时仍选用正确值。保留现有调用方和 GRPO / CE 行为。
3. **新增训练与续训入口。** 共用启动参数，检查默认值、实验名、Hydra 覆盖、无断点配置查看和训练失败退出码。
4. **完成 CPU 回归。** 运行上述相关测试及现有 `test_paw.py`、`test_joint_update.py`。重点验证梯度与手工 `0.5/0.5` 累积一致，短 micro batch、空监督、奖励自适应关闭和恢复后的任务进度均正确。
5. **完成分布式验证。** 使用现有分布式诊断验证入口，检查标准 PAW 的任务分量和 joint 梯度与参考计算一致；开启诊断不改变随后真实训练的参数更新及 RNG。
6. **小规模真实训练与恢复。** 在可用 GPU 和环境中运行两个任务，限制交互步数，在总预算结束前保存并中断，再恢复到后续 step。比较连续运行与分段恢复的进度和更新结果，检查 PAW 损失、奖励系数、梯度及诊断记录为有限值。

验证产物放在工作区 `outputs/` 或 `tmp/` 下，任务新建的临时目录在结束后清理。

## 10. 验收标准

- 两个新入口能解析正确的 joint + 标准 PAW 配置，配置查看没有准备数据或创建日志的副作用。
- 每个 global step 在更新前完成两个任务的数据准备；每对 mini-batch 按原有 `0.5/0.5` 方式更新。
- PAW 筛选、CMAE、奖励自适应均实际生效，预测轮不进入策略、KL 和熵损失。
- 诊断开启时能记录真实 PAW 辅助梯度，且不改变正常训练过程。
- 同配置 PAW joint 断点能完整恢复；不兼容的模式或训练参数在加载 worker 状态前被拒绝。
- 原有 GRPO joint、joint observation CE 和交替 PAW 的相关回归通过，用户工作区已有改动得到保留。

## 11. 使用方法与实现说明

在安装好训练依赖的环境中启动：

```bash
CUDA_VISIBLE_DEVICES=0,1 \
bash examples/grpo_trainer/run_alfworld_webshop_paw_joint_qwen2.5_1.5b.sh
```

调整 PAW 参数：

```bash
PAW_SELECTION_RATIO=0.75 PAW_CMAE_THRESHOLD=0.2 \
PAW_LOSS_COEFFICIENT=1.0 PAW_REWARD_ADAPTIVE=True \
PAW_SELECTOR_VALID_ONLY=False GRADIENT_DIAGNOSTICS_ENABLED=True \
bash examples/grpo_trainer/run_alfworld_webshop_paw_joint_qwen2.5_1.5b.sh
```

完整续训时，指定实际存在的 PAW joint 断点，使用与原实验相同的训练参数：

```bash
RESUME_CKPT=checkpoints/verl_agent_alfworld_webshop_qwen2.5_1.5b/your_paw_joint_experiment/global_step_100 \
bash examples/grpo_trainer/run_alfworld_webshop_paw_joint_qwen2.5_1.5b_resume.sh
```

查看最终配置，无需断点，也不会准备数据或创建训练日志目录：

```bash
bash examples/grpo_trainer/run_alfworld_webshop_paw_joint_qwen2.5_1.5b_resume.sh --cfg job
```

Hydra 参数在命令末尾覆盖脚本默认值。实验名由环境变量生成；末尾覆盖 PAW 参数时，可通过 `EXPERIMENT_NAME` 设置准确名称。

新入口使用已有 SwanLab 登录状态或外部传入的凭据，日志目录默认是 `$OUTPUT_DIR/swanlog`。仅输出控制台日志时可追加 `trainer.logger='[console]'`。

joint 数据准备已传递任务独立的 `wm_ep_group_mean` 和 `wm_ep_rmax`，在 mini-batch 切分前统一清零奖励系数为零的监督 mask。当前保留完整训练序列，没有新增零系数行的 attention 剥离优化。诊断通过新增的 `obs_scaled` 读取实际训练辅助损失，同时保留旧 `obs_ce` hook 接口。

两卡 PAW 分布式验证入口：

```bash
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH="$PWD" \
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  tests/trainer/ppo/gradient_diagnostics_distributed.py --paw --short-micro-batches
```

## 12. 验证记录

验证日期：2026-11-16。CPU 回归和两卡小模型验证使用 conda 环境 `paw`；真实环境冒烟使用 `paw310` 和现有 `verl-agent-webshop` 环境。

- 两个新脚本通过 `bash -n`；真实 Hydra `--cfg job` 解析成功，无需提供断点。
- PAW 诊断、原生更新和 joint 恢复的定向回归为 **35 passed**。
- 扩展回归为 **292 passed、1 failed、11 deselected**。新增 PAW joint 用例全部通过；其中失败项及跳过项均在原始版本 `d220aa7` 上复现，具体见下表。
- 两卡 FSDP1 的 `--paw --short-micro-batches` 验证通过。与未分片参考梯度比较一致，诊断后参数、优化器和 RNG 保持一致，随后原生 joint 更新正常。
- Qwen2.5-1.5B 的真实单卡双任务冒烟已完成两个 global step，两个任务每步均参与更新，断点保存成功。两个任务均出现有效 PAW 监督，损失和梯度为有限值。
- 新续训入口从 `global_step_1` 加载模型、优化器及训练状态，成功完成剩余的第 2 步。与连续运行相比，两个任务的进度、环境重置计数、PAW RNG、Python / NumPy RNG 一致，成功更新总数均为 2。
- 真实续训未达到逐位一致：模型参数最大绝对差约为 `1.91e-6`，driver 的 Torch RNG 状态也不同。第 2 步梯度范数分别为 `4.313547` 和 `4.313919`，两次更新均成功，全部训练指标为有限值。本次沿用现有断点恢复逻辑，不将“能完整续训”表述为“逐位复现”；详细比较见验证目录的 `smoke_resume_comparison.json`。
- 冒烟使用每任务 2 个初始样本、每组 2 条轨迹、最多 2 次交互，micro batch 为 2。ALFWorld 使用本地真实游戏子集，WebShop 使用已有真实环境；未执行完整训练或验证集评估。单卡关闭固定参数诊断，多卡诊断由上述独立 FSDP 验证覆盖。真实两卡尝试因当时可用显存不足而未进入训练更新。

| 原有失败项 | 数量 | 原版本复现结果 |
| --- | --- | --- |
| mixed 验证调度的旧预期 | 2 | 同样失败 |
| frozen historical signatures 的固定签名预期 | 8 | 同样失败 |
| 原 `grpo_obs` 启动脚本的预算预期 | 1 | 同样失败 |
| 离线诊断的 `_plasma_directory` 预期（实际为 `/dev/shm`） | 1 | 同样失败；该实现与测试均未改动 |

这些原有问题未通过放宽断点校验或修改现有训练默认值来绕过。

验证日志保存在工作区 `outputs/paw_joint_validation_20261116/`。临时数据、冒烟断点和对照 worktree 在任务结束时清理，不作为正式实验断点保留。

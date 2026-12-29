# ALFWorld / WebShop 的 PAW_USE_WEIGHT v3 joint 训练接入计划

日期：2026-11-17。

本文记录接入设计和实现结果。训练链路、梯度诊断及两个启动脚本已实现；使用方法见第 11 节，验证情况见第 12 节。

## 1. 目标与交付物

将现有交替训练脚本中的 `paw_use_weight_v3` 方法接入 ALFWorld / WebShop joint 训练。训练调度、采样预算和资源参数以当前 joint obs 脚本为准；启动与续训结构参考已实现的标准 PAW joint。

参考入口：

- [交替 v3 训练](../examples/grpo_trainer/run_alfworld_webshop_paw_use_weight_v3_qwen2.5_1.5b.sh)。
- [目标 joint obs 训练](../examples/grpo_trainer/run_alfworld_webshop_grpo_joint_obs_qwen2.5_1.5b.sh)。
- [标准 PAW joint 训练](../examples/grpo_trainer/run_alfworld_webshop_paw_joint_qwen2.5_1.5b.sh)及其[续训入口](../examples/grpo_trainer/run_alfworld_webshop_paw_joint_qwen2.5_1.5b_resume.sh)。
- [v3 方法说明](paw_use_weight_v3.md)和[标准 PAW joint 接入记录](paw_joint_training_plan.md)。已有文档中的接入前描述仅作背景，具体修改以当前代码为准。

实施阶段计划新增两个入口：

```text
examples/grpo_trainer/run_alfworld_webshop_paw_use_weight_v3_joint_qwen2.5_1.5b.sh
examples/grpo_trainer/run_alfworld_webshop_paw_use_weight_v3_joint_qwen2.5_1.5b_resume.sh
```

新入口复用 `ppo_alfworld_webshop_joint` 配置，保留原有 GRPO、普通 observation CE、标准 PAW 和交替 v3 的入口及参数默认值。

## 2. 接入前代码检查结论

| 位置 | 当前能力或缺口 | 实施方向 |
| --- | --- | --- |
| `ray_trainer.py::_prepare_joint_task_batch()` | 已支持观测 mask 和标准 PAW 奖励自适应，但没有设置 attention 探针标记，也没有调用 use-weight 映射 | 补齐 old log-prob 探针和完整任务 batch 上的映射 |
| `ray_trainer.py::_set_task_mode()` | v3 已跳过奖励自适应，并切换任务的观测 profile 和 use-weight 状态 | 直接复用，确保每个任务在切换前完成映射 |
| `ray_trainer.py::_apply_paw_use_weight()` / `_apply_paw_use_v3()` | 已能将未来 action 的 attention 转为 `wm_use_token_resp` | 在 joint 数据准备中调用 |
| `rollout_loop.py` | 已支持 v3 的有效性检查、去重、来源与目标 token 对齐、action query mask；v3 跳过不确定性筛选 | 复用，并修复实际生成 BPE 拆分与重新编码不同时整行丢弃 query 的问题 |
| `fsdp_workers.py::compute_log_prob()` | 已读取 `paw_compute_obs_use`，返回 `wm_use_mass` 和探针耗时 | 复用现有 worker 接口 |
| `dp_actor.py` / `core_algos.py` | 已支持 v3 token 强度、鲁棒损失及停止梯度；诊断 hook 已有 `obs_scaled` | 复用公式和诊断字段，补极小概率路径的有限梯度处理 |
| `gradient_diagnostics.py::validate_diagnostics()` | 只允许标准 PAW CMAE，明确拒绝 use-weight，现有测试也固定检查该限制 | 增加严格限定的 v3 支持并更新测试 |
| `fsdp_workers.py::joint_update_actor()` | 两任务各计算半权重梯度，统一裁剪和更新 | 保留现有更新方式 |
| `mixed_env.py` 与断点加载 | 已保存 PAW 配置签名，区分 joint 与交替模式，并校验任务进度 | 复用现有校验，补 v3 joint 恢复测试 |

因此，仅在脚本里打开 `paw.enabled` 和 `paw.use_weight.enabled` 不足以接入：默认诊断会拒绝启动；即使关闭诊断，actor 更新仍缺少 `wm_use_token_resp`。

## 3. 训练目标与顺序

每个 global step，两个任务都先完成 rollout、old log-prob、v3 映射、reference log-prob 和优势计算，之后才开始参数更新。

每对 joint mini-batch 使用：

```text
L_joint = 0.5 * L_alfworld + 0.5 * L_webshop
L_task  = L_GRPO + kl_coef * L_KL - entropy_coef * H + paw_coef * L_v3
```

v3 沿用现有公式。先对实际有效的未来 action attention 求平均，再计算：

```text
a_i = mean(valid future-action attention on observation token i)
M   = sum_i(a_i)
u_i = M * N * max(a_i - M / N, 0)

ell(p, u) = ((1 + u) * log(1 + u) - (p + u) * log(p + u)
             + p * log(p)) / (2 * log(2))
```

`N` 是完整有效目标观测的 token 数，`p` 是真实目标 token 的预测概率。实现继续使用现有稳定计算形式和损失聚合方式，`u` 不参与反向传播。

- 默认预测目标 `o_(t+1)` 使用 `a_(t+1)`、`a_(t+2)`、`a_(t+3)` 的读取证据。
- 轨迹末尾不足三个 action，或某次读取不可见、对齐失败、没有有效 query 时，只使用有效读取，不用零样本稀释平均值。
- 保留有效性检查与去重；候选观测不再按不确定性比例筛选。
- v3 不使用奖励自适应系数、CMAE 阈值、片段排名或旧版 `gamma` 权重。
- 不额外叠加普通 observation CE。整个追加预测轮不参与 PPO、KL 或熵，观测答案通过 v3 辅助损失训练。
- `u=0` 的 token 辅助损失为零；空监督和全零强度仍需保留可求导的零值，策略损失继续正常计算。

一个 global step 可以包含多对 mini-batch。每对累积两个任务各 `0.5` 的梯度后执行一次优化器更新；调度器仍只在该 global step 最后一对更新后推进一次。

## 4. Trainer 接入步骤

主要修改 `verl/trainer/ppo/ray_trainer.py`。

### 4.1 在每个任务中收集 attention

在 `_prepare_joint_task_batch()` 中：

1. 保留 `_set_task_mode(task)`、任务独立 rollout、DP 对齐和观测 mask 准备。
2. 计算 actor old log-prob 前，按已有 `_paw_use_config` 判断是否需要探针，并临时设置 `batch.meta_info['paw_compute_obs_use']=True`。
3. 沿用 `_strip_wm_for_logprob()`，让探针读取策略 action 对历史观测的 attention，追加预测轮不进入此次计算。
4. 通过 `try/finally` 清理临时标记并恢复 attention mask，包括 RPC 异常路径。
5. 从返回的 metadata 中取出 `paw_probe_time_s`，记录任务独立耗时；合并 `old_log_probs` 和 `wm_use_mass`。
6. 调用已有 `_apply_paw_use_weight(batch, metrics)`，由其进入 v3 分支，生成 `wm_use_token_resp`。
7. reference log-prob 继续使用原流程，不启用探针。优势计算继续使用当前任务配置。

### 4.2 映射的时机与字段

映射必须在当前任务的完整 batch 上、`split_joint_batches()` 之前完成。未来读取行可能分布在不同 DP rank 或 mini-batch，不能在局部切片上重新计算使用强度。

保留并验证以下数据：

- 来源：`wm_use_source_slot`、`wm_use_source_token_idx`、`wm_use_source_token_map`。
- 目标与 query：`wm_tgt_token_idx_resp`、`wm_action_query_mask`、`wm_think_action_query_mask`、`wm_obs_mask_resp`、`world_model_mask`。
- 轨迹关系：`traj_uid`、`step_idx`。
- 探针输出及映射结果：`wm_use_mass`、`wm_use_token_resp`。

每个任务完成映射后才切换到下一个任务，避免混用 profile 或轨迹关系。去重后不承担观测监督的行仍可能提供未来读取证据，不能直接删除这些行。DP padding 复制的行不能被统计成额外 action。

映射完成后沿用现有逻辑移除已消费的 `wm_use_mass`。确认 `wm_use_token_resp` 的形状、顺序和零 mask 在 mini-batch 切分、DP 分发及 micro-batch 更新中保持一致。

### 4.3 奖励与指标

复用 `_set_task_mode()` 对 v3 的特殊处理：即使继承的 `reward_adaptive=True`，v3 也不应查询或使用 `R_max`，不要求 `wm_ep_group_mean` 或 `wm_ep_rmax`。新脚本仍显式设置 `reward_adaptive=False`。

保留 `train/alfworld/`、`train/webshop/` 下的 `paw_use_v3/*` 指标，以及 actor 已有的 v3 有效 token 比例、梯度量和辅助损失指标。增加任务独立探针耗时，便于判断接入后的计算开销。

## 5. 梯度诊断适配

新脚本默认保留 `GRADIENT_DIAGNOSTICS_ENABLED=True`，与目标 joint 脚本一致，因此诊断支持属于交付范围。

- 在 `validate_diagnostics()` 中保留标准 PAW CMAE 支持；额外允许 `paw.enabled=True`、`paw.loss_type=use_v3`、`paw.use_weight.enabled=True`、`paw.use_weight.method=v3` 的完整组合。
- 不同时放开 legacy use-weight 或其他尚未验证的组合。继续保留多卡 FSDP1、完整分片、SP=1、静态 batch、PPO epoch=1、无 LoRA 等限制。
- `measure_pair()` 已通过 `obs_scaled` 读取真实辅助损失，直接复用。v3 使用 `paw.loss_coefficient`，不能再乘一次普通 CE 系数。
- 诊断重放使用准备好的、已停止梯度的 `wm_use_token_resp`，不重新采集 attention，也不按诊断分量重新生成使用强度。
- 在 trainer 的诊断 metadata 中将 v3 方法标为 `grpo_paw_use_weight_v3`，`obs_loss_type=use_v3`，记录实际辅助损失系数；原有方法标签保持原行为。
- 保留第 1 步及每 10 步检测、原 mini-batch、固定参数、不裁剪、不推进 optimizer / scheduler、恢复 RNG 和模型状态的语义。
- 验证空 mask、全零使用强度及无未来读取时的零梯度，继续正确标记零范数和无效余弦。

开发时可以先关闭诊断排查主链路；验收需要覆盖诊断开启的运行。

## 6. 新主训练脚本

以当前标准 PAW joint 脚本的启动结构为基础，替换为 v3 参数，并与目标 joint obs 脚本核对资源和预算。复用现有 joint YAML，不新增全局默认配置。

以下配置路径中，`observation_prediction`、`paw` 和 `gradient_diagnostics` 均位于 `actor_rollout_ref.actor` 下。

| 配置 | 默认值 |
| --- | --- |
| `algorithm.adv_estimator` | `grpo` |
| `env.mixed.enabled` / `env.mixed.update_mode` | `True` / `joint` |
| `observation_prediction.enabled` | `True` |
| `observation_prediction.loss_coefficient` / `token_selection_ratio` | `1.0` / `1.0`，作为固定一致配置；PAW 模式不使用普通 CE 分支 |
| `paw.enabled` / `paw.loss_type` | `True` / `use_v3` |
| `paw.loss_coefficient` | `1.0` |
| `paw.selection_ratio` | `1.0`，明确表示保留候选；v3 分支不按该比例筛选 |
| `paw.reward_adaptive` | `False` |
| `paw.use_weight.enabled` / `method` | `True` / `v3` |
| `paw.use_weight.future_action_count` | `3` |
| `paw.use_weight.attention_layers` | `[9,11,14,16,18]` |
| `paw.use_weight.include_think_in_query` | `False` |
| `gradient_diagnostics.enabled` | `True` |

顶部暴露 `PAW_LOSS_COEFFICIENT`、`PAW_V3_FUTURE_ACTION_COUNT`、`PAW_V3_ATTENTION_LAYERS`、`PAW_V3_INCLUDE_THINK`、`GRADIENT_DIAGNOSTICS_ENABLED` 和已有 `FIX_GOAL_SPLIT` 等环境变量。不新增 v3 不使用的 CMAE、奖励自适应或旧版片段权重开关。

实验名包含 `paw_use_weight_v3_joint`、未来读取数、层号、query 模式、PAW 损失系数和 goal split。命令末尾继续支持 Hydra 参数覆盖；若用 Hydra 覆盖命名相关参数，可同时显式设置 `EXPERIMENT_NAME`。

### 6.1 资源与预算

| 参数 | ALFWorld | WebShop |
| --- | --- | --- |
| 每任务初始样本 / group size | `8 / 8`，每步 64 条轨迹 | `8 / 8`，每步 64 条轨迹 |
| prompt / response 上限 | `2048 / 512` | `4096 / 512` |
| PPO mini / 每卡 micro batch | `256 / 32` | `64 / 8` |
| rollout / ref log-prob 每卡 micro batch | `32 / 32` | `16 / 16` |
| 训练 / 验证 envs per worker | `4 / 4` | `8 / 8` |
| 每 worker CPU | `0.1` | `0.5` |
| 环境最大交互步数 | `50` | `15` |
| 验证占位数据量 / batch size | `128 / 128` | `256 / 128` |

默认两张 GPU，`CUDA_VISIBLE_DEVICES=0,1`；总预算为 320，验证与正式保存间隔均为 10，临时保存间隔为 5，`test_before_interval=False`。不照搬交替 v3 的每任务 16 个初始样本、400 步预算或历史 worker 布局。

保留当前 joint 的模型、学习率、KL、熵和无效动作惩罚设置。vLLM `max_model_len=4608` 覆盖动作生成长度；追加真实观测后的训练序列仍按现有模型上下文限制检查。先使用现有 micro batch 验证显存，实际调整时训练与续训参数需保持一致。

### 6.2 启动行为

- 保留 engine 参数、环境变量覆盖、Hydra 参数透传和 `set -eo pipefail`。
- 从基础模型开始时显式使用 `trainer.resume_mode=disable`；提供 `RESUME_CKPT` 后由共用逻辑切换到 `resume_path`。
- `--cfg job`、帮助和配置查看不执行数据准备、日志目录创建或临时目录初始化。
- 新日志与诊断 JSONL 使用对应 `OUTPUT_DIR`；SwanLab 目录沿用标准 PAW joint 的可配置方式，默认放在 `OUTPUT_DIR/swanlog`，凭据由现有登录状态或外部环境提供。
- 沿用已有公共临时目录脚本，不调整其存放设置。

## 7. 继续训练脚本与兼容范围

续训入口参考标准 PAW joint 的轻量包装：正常训练必须显式提供 `RESUME_CKPT`，不预设某个历史实验；配置查看允许不提供断点。参数检查后调用新主脚本，共用全部训练默认值。

训练启动前检查末级目录名为 `global_step_<number>`，并包含 `actor/`、`data.pt`、`mixed_state.pt`。主脚本将相对路径从仓库根目录解析，并设置：

```text
trainer.resume_mode=resume_path
trainer.resume_from_path=<checkpoint>
trainer.default_local_dir=<checkpoint parent>
```

新日志写入新的输出目录，后续断点继续写入源实验目录。总预算包含已完成步数，例如从 step 100 恢复到 320，继续执行剩余 220 个 global step。

继续沿用 trainer 的模式、签名、任务顺序和进度校验，不放宽检查。v3 参数已处于 PAW 配置签名内，未来读取数、层号、query 模式和损失系数等需与源实验保持一致。

- 同配置 v3 joint 断点支持恢复模型、优化器、调度器、数据进度，以及已有环境进度和随机状态。
- 交替 v3 断点的模式与任务计数不同，不能直接完整恢复为 joint。
- 标准 PAW joint 和普通 CE joint 断点的训练配置不同，也不能直接作为新方法的同实验续训。
- 如需使用旧实验模型权重，应按权重初始化流程开始新实验，不能绕过签名检查。
- 恢复验证比较进度和数值误差，不预先承诺真实环境训练逐位一致。

## 8. 预计涉及文件

| 文件 | 计划操作 |
| --- | --- |
| `examples/grpo_trainer/run_alfworld_webshop_paw_use_weight_v3_joint_qwen2.5_1.5b.sh` | 新增主入口 |
| `examples/grpo_trainer/run_alfworld_webshop_paw_use_weight_v3_joint_qwen2.5_1.5b_resume.sh` | 新增续训包装入口 |
| `verl/trainer/ppo/ray_trainer.py` | 补 joint attention 探针、token 映射、耗时和诊断方法标记 |
| `verl/utils/gradient_diagnostics.py` | 严格限定地支持 v3 诊断配置 |
| `agent_system/multi_turn_rollout/rollout_loop.py` | 在重新编码不一致时，按原始 token 的解码前缀恢复 query 坐标 |
| `verl/trainer/ppo/core_algos.py` | 在极小分母处使用等价的对数计算，避免反向溢出 |
| `tests/trainer/ppo/test_paw_use_v3.py` | 覆盖实际生成的不同 BPE 拆分、拆开的 UTF-8 字节和极低概率梯度 |
| `tests/trainer/ppo/test_mixed_env_training.py` | 覆盖双任务准备、探针调用、映射时机、异常清理及恢复 |
| `tests/trainer/ppo/test_task_worker_runtime.py` | 覆盖 v3 字段传递和半权重联合更新 |
| `tests/trainer/ppo/test_gradient_diagnostics.py` | 覆盖配置校验、v3 辅助梯度、系数及状态恢复 |
| `tests/trainer/ppo/gradient_diagnostics_distributed.py` | 增加 v3 两卡诊断验证场景 |
| `tests/trainer/ppo/test_mixed_launchers.py` | 覆盖两个新入口的配置、参数透传、恢复和失败处理 |

`dp_actor.py`、`paw_use_weight.py`、`fsdp_workers.py`、`mixed_env.py` 和 joint YAML 直接复用。实际冒烟发现 query 对齐和数值边界缺口，因此对 `rollout_loop.py`、`core_algos.py` 增加上述修复。

## 9. 实施与验证顺序

1. **补 joint 主链路。** 先关闭诊断，验证两个任务均通过 old log-prob 探针得到 attention，并在切分前生成非负、有限的 `wm_use_token_resp`。检查任务隔离、重复 padding 和临时状态恢复。
2. **补 CPU 回归。** 覆盖未来读取数 1/2/3、think 开关、轨迹末尾、不可见或对齐失败的读取、无 query、空 mask 和全零强度。验证 v3 不调用奖励系数、不经过 CMAE 阈值；两任务更新与手工 `0.5/0.5` 梯度累积一致，包括短 micro-batch。
3. **适配诊断。** 对照真实 v3 损失梯度检查 `obs_scaled`；故意设置不同的普通 CE 与 PAW 系数，确认诊断使用正确值。验证诊断不改变随后训练的参数更新、优化器、调度器和 RNG 状态。
4. **新增脚本。** 验证 `bash -n` 和 Hydra `--cfg job`、默认 joint 预算、环境变量与末尾参数覆盖、无断点配置查看、缺失或错误断点，以及数据准备和训练失败经 `tee` 后的退出码。
5. **完成相关回归。** 运行本节涉及的测试以及现有 `test_paw_use_v3.py`、`test_paw.py`、`test_joint_update.py`；确认标准 PAW joint、普通 CE joint 和交替 v3 的相关行为保持一致。已有失败应与接入前对照，不能归为本次验证通过。
6. **完成两卡验证。** 使用小模型及真实 FSDP1 分片验证 v3 诊断、短 micro-batch 和原生联合更新。固定 token 强度的诊断测试与真实 attention 探针测试分开验证，确保都被覆盖。
7. **真实小规模训练与恢复。** 使用 Qwen2.5-1.5B 和两个真实环境，缩小样本量及交互步数。验证两个任务每步都参与、出现有效 v3 信号、损失和梯度有限。比较连续运行与从中间断点恢复后的后续运行，记录任务计数、调度器进度、随机状态及参数误差；同时验证不同模式和不同 v3 参数的断点被拒绝。

验证产物放在工作区 `outputs/` 或 `tmp/` 下，任务新建的临时目录在结束后清理。实际验证情况见第 12 节。

## 10. 验收标准

- 两个新入口使用 joint + v3 配置，默认参数与本计划一致；配置查看没有数据或训练日志初始化副作用。
- 两任务都在参数更新前完成完整 batch 的 attention 收集与映射，未来读取不会因 mini-batch 或 DP 切分而丢失。
- v3 的 token 强度、有效读取平均、停止梯度和鲁棒损失实际生效；普通 CE、奖励自适应和 CMAE 阈值不混入 v3 辅助损失。
- joint 仍按每任务 `0.5` 累积梯度，按原有规则裁剪、更新和推进调度器。
- 默认开启的诊断能记录真实 v3 辅助梯度，且不改变正常训练状态。
- 同配置 v3 joint 断点可以继续训练，不兼容模式和参数在加载 worker 状态前被拒绝。
- 相关回归通过，或已明确区分接入前存在的问题；保留用户已有工作区改动。

## 11. 使用方法与实现说明

在已安装训练依赖并激活对应 conda 环境后启动：

```bash
CUDA_VISIBLE_DEVICES=0,1 \
bash examples/grpo_trainer/run_alfworld_webshop_paw_use_weight_v3_joint_qwen2.5_1.5b.sh
```

调整 v3 参数：

```bash
PAW_LOSS_COEFFICIENT=1.0 \
PAW_V3_FUTURE_ACTION_COUNT=3 \
PAW_V3_ATTENTION_LAYERS='[9,11,14,16,18]' \
PAW_V3_INCLUDE_THINK=False \
GRADIENT_DIAGNOSTICS_ENABLED=True \
bash examples/grpo_trainer/run_alfworld_webshop_paw_use_weight_v3_joint_qwen2.5_1.5b.sh
```

从同配置 v3 joint 断点继续训练：

```bash
RESUME_CKPT=checkpoints/verl_agent_alfworld_webshop_qwen2.5_1.5b/your_v3_joint_experiment/global_step_100 \
bash examples/grpo_trainer/run_alfworld_webshop_paw_use_weight_v3_joint_qwen2.5_1.5b_resume.sh
```

续训时重新传入源实验使用的非默认环境变量或 Hydra 参数。总训练预算仍包含已完成步数，不会在断点步数上另加 320。

无断点查看最终配置：

```bash
bash examples/grpo_trainer/run_alfworld_webshop_paw_use_weight_v3_joint_qwen2.5_1.5b_resume.sh --cfg job
```

新入口实际复用标准 PAW joint 的启动结构和资源参数。Trainer 在每个任务的 old log-prob RPC 中启用现有探针，随后在完整任务 batch 上完成 v3 映射；`train/<task>/timing_s/paw_use_probe` 记录探针耗时。正常和异常路径均清理探针标记、恢复 attention mask。

old log-prob 路径继续保留追加预测轮首个 token 的 attention，用于保护 packed 序列的标签边界；策略、KL、熵和探针 query 的 mask 仍排除追加轮。v3 强度在切分前已确定，诊断重放直接使用同一份停止梯度的强度。

诊断配置校验新增完整 v3 组合支持，梯度仍通过已有 `obs_scaled` 取得。v3 数学公式、FSDP 联合更新、断点格式及全局 YAML 默认值保持原有定义。

真实采样暴露出两个已有边界问题，也已修复：

- Qwen 可将 `<think>` 生成为 `<` + `think`，重新编码却得到 `<th` + `ink`。原实现因此跳过整行 action query，两个任务均得到全零强度。现在保留原始生成 token 的坐标；重新编码不一致时，通过解码前缀恢复字符区间，并处理拆开的 UTF-8 字节。无法可靠对齐时仍跳过 query。
- 当 `log(p)=-50`、`u=0` 时，原损失前向为零，但直接除法的反向会溢出为 NaN。现在在极小分母处使用等价的对数计算，其他区间保留原 `log1p` 计算精度。公式和停止梯度规则不变。

两卡小模型诊断验证入口：

```bash
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH="$PWD" \
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  tests/trainer/ppo/gradient_diagnostics_distributed.py --paw-use-v3 --short-micro-batches
```

该分布式验证使用固定 token 强度，检查分片梯度、诊断状态恢复和联合更新；真实 attention 探针另由 v3 集成测试与真实环境冒烟覆盖。

## 12. 验证记录

验证日期：2026-11-17。CPU 回归及最终两卡小模型验证均使用 `paw310`。

- 两个新脚本通过 `bash -n`，Python 修改通过语法检查，`git diff --check` 通过。
- 真实 Hydra `--cfg job` 解析成功，续训入口无需提供断点，且没有创建指定的输出目录。
- 相关回归最终结果为 **374 passed、11 deselected**。排除项均已在接入前版本独立复现，详见下表；未修改旧测试或旧训练默认值来绕过这些问题。
- 新增及扩展用例覆盖生成 BPE 拆分、UTF-8 token 对齐、低概率尾部的有限梯度，以及双任务隔离、映射时机、未来读取数 1/2/3、think 开关、空监督、无 query、DP padding、探针异常恢复、真实辅助梯度、短 micro-batch 半权重更新、诊断前后状态恢复、脚本与断点兼容性。
- 两卡 FSDP1 的 `--paw-use-v3 --short-micro-batches` 验证通过：与未分片参考梯度一致，诊断后参数、优化器及 RNG 保持一致，随后原生联合更新成功。
- 修复后使用 Qwen2.5-1.5B、两张 RTX 6000D 和真实 ALFWorld / WebShop 完成 2 个 global step。冒烟缩小为每任务 `train_batch_size=2`、`group_size=2`、最多交互 3 步、mini-batch 8、每卡 micro-batch 2；输出上限 512、采样温度 0.4，保持 v3 默认参数并开启诊断。两任务每步各有 12 条 transition，共完成 4 次有限梯度的联合更新，没有跳过更新。
- 真实采样的 query 缺失数降为零，两任务每步的 v3 强度均非零。首步辅助损失分别约为 `6.37e-5`、`1.74e-3`，辅助梯度范数分别约为 `0.00555`、`0.03198`。这些结果用于验证接入和数值稳定性，不代表任务成功率或长期训练效果。
- 使用新续训入口从 `global_step_1` 恢复到第 2 步成功。两任务继续产生非零 v3 强度，新增 2 次联合更新全部成功，没有 NaN 或跳过更新。

连续运行与恢复运行的最终断点对照：

| 项目 | 结果 |
| --- | --- |
| 每任务 `completed_updates` / `train_resets` | 均为 2，完整任务状态一致 |
| 累计成功联合优化更新数 | 均为 4 |
| 数据加载器状态 | 一致 |
| 两卡调度器 | 一致，`last_epoch=2` |
| 两卡 worker RNG | 一致 |
| 控制端 Python / NumPy RNG | 一致 |
| 控制端 torch RNG | 不一致，差异恰好等于多一次 int64 随机抽取 |
| 模型状态最大绝对误差 | `2.79397e-6` |
| 模型状态均方根误差 | `9.99977e-8` |
| 模型状态相对 L2 误差 | `2.49820e-6` |

控制端 torch RNG 的差异与恢复时重新创建数据迭代器、生成 `base_seed` 的行为一致。另外，现有 FSDP/vLLM 的独立 `gen_random_states` 未单独写入断点。本次复用现有恢复机制，进度和调度器恢复正确，但连续训练与恢复运行不保证采样或参数逐位一致。完整对照见 `smoke_comparison.json`。

| 接入前已存在的失败 | 数量 | 对照结果 |
| --- | --- | --- |
| mixed 默认预算与旧验证调度的预期 | 2 | 原版本同样失败 |
| frozen historical signatures 的固定签名预期 | 8 | 原版本同样失败 |
| 原 `grpo_obs` 脚本的观测系数预期 | 1 | 原版本同样失败 |

验证日志保存在 `outputs/paw_use_weight_v3_joint_validation_20261117/`，该目录的 `README.md` 和 `validation_summary.json` 索引最终结果。临时数据、断点、验证脚本和接入前对照工作树在验证后清理。

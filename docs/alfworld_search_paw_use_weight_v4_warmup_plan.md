# ALFWorld + Search 的 PAW `use_v4` Warmup 计划

## 目标

修改
`examples/grpo_trainer/paw_use_weight_v4_joint/run_alfworld_search_paw_use_weight_v4_joint_qwen2.5_1.5b.sh`，增加可调节的 warmup 训练：

1. 前若干 step 只进行 Agent 策略更新。
2. 接下来若干 step 打开 PAW `use_v4`，World Model 系数从 0 线性增加到 1。
3. Warmup 结束后保持普通的 PAW `use_v4` 训练。

默认设置为前 20 step 纯 Agent，之后 20 step 线性增加系数。两个阶段的长度都通过脚本环境变量配置。

## 当前实现约束

当前 `verl/trainer/ppo/training_modes.py` 会拒绝以下组合：

```text
paw.enabled=True
observation_prediction.enabled=False
```

因此不能在同一次运行中简单地把 `OBSERVATION_LOSS_ENABLED` 从 `False` 切换为 `True`。当前 mixed training 也不支持在训练中途动态切换 `paw.enabled`，这样做还可能影响 rollout 数据格式、mixed task 配置签名和断点续训。

## 推荐方案

### 1. 始终启用观测目标计算

将 `OBSERVATION_LOSS_ENABLED` 保持为 `True`。

前 20 step 仍然构造 observation prediction 目标，但把实际的 `paw_loss_coefficient` 设为 0。这样前 20 step 不会产生 World Model 参数更新，策略更新效果等价于纯 Agent，同时训练模式保持一致。

这会保留少量 observation target 构造和日志开销。如果后续确实需要完全跳过这些计算，应单独设计支持动态 observation mode 的训练逻辑，不放在这次脚本 warmup 中处理。

### 2. 增加脚本参数

建议增加以下环境变量：

```bash
PAW_WARMUP_AGENT_STEPS=${PAW_WARMUP_AGENT_STEPS:-20}
PAW_WARMUP_RAMP_STEPS=${PAW_WARMUP_RAMP_STEPS:-20}
PAW_WARMUP_START_COEFFICIENT=${PAW_WARMUP_START_COEFFICIENT:-0.0}
PAW_WARMUP_END_COEFFICIENT=${PAW_WARMUP_END_COEFFICIENT:-1.0}
GRADIENT_DIAGNOSTICS_START_STEP=${GRADIENT_DIAGNOSTICS_START_STEP:-20}
```

其中：

- `PAW_WARMUP_AGENT_STEPS` 表示系数保持 0 的全局训练 step 数。
- `PAW_WARMUP_RAMP_STEPS` 表示系数从 0 增加到 1 的全局训练 step 数。
- 两个阶段都设置为 0 时，直接使用普通 `use_v4`。
- 参数必须是非负整数，系数必须是有限的非负数。
- `GRADIENT_DIAGNOSTICS_START_STEP` 默认跟随纯 Agent 阶段结束时间，表示从哪个全局 step 开始执行梯度诊断。

这里默认按 `global_step` 计数。当前 joint mixed training 会按 task order 轮流更新任务，因此前 20 个全局 step 中每个任务大约只更新 10 次。实现时需要在日志中明确记录全局 step 和当前 task 的本地更新次数，避免把两种计数混淆。

### 3. 增加统一的系数调度函数

建议在训练器侧增加一个小型调度函数，而不是在 shell 中启动三个互相独立的训练进程。

设：

- `s = global_step`
- `A = PAW_WARMUP_AGENT_STEPS`
- `R = PAW_WARMUP_RAMP_STEPS`
- `c0 = PAW_WARMUP_START_COEFFICIENT`
- `c1 = PAW_WARMUP_END_COEFFICIENT`

系数定义为：

```text
s <= A        -> 0
A < s <= A+R  -> c0 + (c1-c0) * (s-A) / R
s > A+R       -> c1
```

建议在第 `A+1` 个 step 使用严格大于 0 的系数，并在第 `A+R` 个 step 达到 1。这样可以清楚地区分纯 Agent 阶段、线性 ramp 阶段和正常 PAW 阶段。

当前 actor 已经支持从 `task_runtime["paw_loss_coefficient"]` 读取动态系数，但 mixed task 的配置校验和 `task_request_parameters` 目前只对 v3 暴露该字段。实现需要扩展这一限制，使 `loss_type=use_v4` 也可以接收每个 step 注入的系数。warmup 参数建议放在 `trainer.paw_warmup`，避免改变旧 mixed checkpoint 的 PAW 配置签名。

建议的注入位置是训练循环选定 task、生成 rollout 之前。每个 step 构造当前 task 的 runtime 副本，并把调度后的系数同时放入 rollout batch 和 actor update batch，保证同一个 step 的 rollout、World Model 目标构造和 actor loss 使用同一配置。

### 4. `OBSERVATION_LOSS_COEFFICIENT` 的处理

本脚本启用 PAW 后，actor 实际读取的是：

```text
actor_rollout_ref.actor.paw.loss_coefficient
```

不是：

```text
actor_rollout_ref.actor.observation_prediction.loss_coefficient
```

因此本计划不再使用 `OBSERVATION_LOSS_COEFFICIENT` 控制 `use_v4` 的实际强度。可以保留该参数用于兼容普通 observation prediction，但需要在脚本注释中明确它不会控制 PAW `use_v4`。

建议新增：

```bash
PAW_LOSS_COEFFICIENT=${PAW_LOSS_COEFFICIENT:-1.0}
```

并将 warmup 的终点系数默认设为 `PAW_LOSS_COEFFICIENT`，而不是写死为 1。这样可以直接测试完整系数、0.2、0.1 等设置。

## 需要注意的问题

### 1. 前 20 step 不是完全没有额外计算

系数为 0 时，World Model loss 的梯度和参数更新为 0，但 observation target、attention 读取和 `use_v4` 权重仍可能被构造。日志中应区分：

- `observation_prediction.enabled`
- `paw_loss_coefficient`
- `world_model_loss_scaled`
- `wm_active_tokens`

不要把 `enabled=True` 误解为 World Model 正在更新。

### 2. 梯度诊断与 loss 系数分开

建议采用以下策略：

- 前 `PAW_WARMUP_AGENT_STEPS` 个 step 不做梯度诊断。
- 从 ramp 阶段开始启用梯度诊断。
- 梯度诊断中的 World Model 分量使用未乘 warmup 系数的原始 loss，等价于用系数 1 测量潜在梯度冲突。
- 实际 actor 更新仍使用当前 warmup 系数。

这样可以避免前 20 step 因系数为 0 而得到无意义的观测梯度比值，同时能在 ramp 阶段比较不同 step 的原始策略梯度和 World Model 梯度。当前诊断代码的 `obs` 分量使用 `obs_scaled`，需要增加诊断专用的未缩放 `obs_ce` 选项，或者在诊断 replay 中显式选择未缩放分量。

建议同时记录两类信息：

- 原始 World Model 与策略梯度的范数比，用来观察潜在冲突。
- 实际缩放后的 World Model 与策略梯度的范数比，用来观察当前更新真正受到的影响。

如果第一版实现只保留一种，优先保留原始范数比，并在日志中记录实际 `paw_loss_coefficient`。

### 3. ramp 阶段要记录实际系数

每一步都应记录：

```text
paw/warmup_phase
paw/warmup_global_step
paw/warmup_loss_coefficient
```

否则后续很难判断验证曲线变化究竟来自模型学习，还是来自 World Model loss 系数变化。

### 4. 断点续训要保持调度一致

调度必须基于恢复后的 `global_step`，不能每次 resume 都从 0 重新 warmup。脚本中 `RESUME_CKPT` 仍然使用原有逻辑，但需要验证：

- 从 step 10 恢复后，系数继续处于 0 阶段。
- 从 step 20 恢复后，系数从 ramp 阶段继续。
- 从 step 40 以后恢复后，系数保持为终点值。

建议把 warmup 参数写入 SwanLab 配置和 checkpoint 相关状态，避免恢复时使用了不同的 shell 环境变量。

### 5. 总训练步数必须覆盖 warmup

需要检查 `trainer.total_training_steps` 是否大于：

```text
PAW_WARMUP_AGENT_STEPS + PAW_WARMUP_RAMP_STEPS
```

如果总训练步数更短，运行结束时可能仍处于 warmup 阶段，不能把结果称为完整的 PAW `use_v4`。

### 6. 不要只看 World Model loss 数值

需要同时观察：

- ALFWorld 验证成功率
- Search 验证成功率
- 训练回合奖励和平均回合长度
- `wm_active_tokens`
- `wm_token_ratio`
- `paw_loss_coefficient`
- World Model 与策略梯度范数比
- `no_query_reads`、`no_future_read_observations` 和对齐失败行数

当前问题中，World Model loss 数值很小并不代表它对共享模型的梯度影响很小。

## 实现后的验证步骤

1. 运行配置检查，确认脚本默认得到 20、20、1.0。
2. 使用很小的数据规模做至少 45 step 的冒烟运行。
3. 检查 step 1–20 的 `paw_loss_coefficient=0` 和 `world_model_loss_scaled=0`。
4. 检查 step 1–20 没有梯度诊断记录。
5. 检查 step 21–40 的系数单调增加，并在 step 40 达到终点值。
6. 检查 step 21–40 已产生梯度诊断，且诊断使用未缩放的 World Model 分量。
7. 检查 step 41 以后系数保持不变。
8. 从 step 10、20、40 的 checkpoint 分别恢复，验证系数和梯度诊断阶段不会从 0 重新开始。
9. 比较 warmup 前后 ALFWorld 的回合长度、奖励和验证成功率，确认 warmup 没有让策略学习停滞。

## 推荐的第一组实验

先使用以下设置验证机制：

```bash
PAW_WARMUP_AGENT_STEPS=20 \
PAW_WARMUP_RAMP_STEPS=20 \
PAW_WARMUP_START_COEFFICIENT=0.0 \
PAW_WARMUP_END_COEFFICIENT=1.0
```

机制正确后，再比较 `PAW_WARMUP_RAMP_STEPS=40` 和终点系数 `0.2`、`0.1`。第一轮不建议同时改变 attention 层、future action 数量和 token 选择方式，以免无法判断收益来自哪项修改。

# ALFWorld 与 WebShop 的单步联合更新设计

本文说明如何把当前的“任务轮流更新”改成“一个 global step 同时使用 ALFWorld 和 WebShop 数据更新一次模型”。本文只描述设计，不代表代码已经实现。

## 1. 当前训练流程

当前 `ray_trainer.py` 在每个 global step 选择一个 task：

```text
global step k
    选择一个 task
    使用该 task 的 collector 做多轮环境 rollout
    计算 reward、old log probability、reference log probability 和 advantage
    调用一次 update_actor
    update_actor 内部遍历全部 PPO mini batch，并对每个 mini batch 执行 optimizer.step()
```

任务顺序由 `env.mixed.task_order` 决定。例如：

```text
step 1: ALFWorld
step 2: WebShop
step 3: ALFWorld
step 4: WebShop
```

这种方式是任务交替训练，不是同一个 global step 的联合更新。

## 2. 目标流程

方案一的目标是：两个任务分别 rollout，但使用同一个策略版本产生数据，最后在一次 actor update 中共同更新。

```text
policy θ_k
   ├── ALFWorld rollout ──> batch_A
   └── WebShop rollout  ──> batch_W

batch_A: reward / old_log_prob / ref_log_prob / advantage
batch_W: reward / old_log_prob / ref_log_prob / advantage

batch_A + batch_W
        ↓
task-aware loss
        ↓
一次 optimizer.step()
        ↓
policy θ_(k+1)
```

关键要求是两个 rollout 都发生在参数 `θ_k` 下。不能先完成 ALFWorld 的 optimizer update，再用更新后的参数执行 WebShop rollout，否则一个 global step 内的两个 batch 对应不同的旧策略。

## 3. DataProto 中一条 trajectory 的实际结构

当前多轮 rollout 不是“一条 trajectory 对应一行”。在 `agent_system/multi_turn_rollout/rollout_loop.py` 中，每个环境 step 都会产生一条 transition，并追加到对应 trajectory：

```python
total_batch_list[i].append(batch_list[i])
```

因此：

```text
一条 trajectory
    = 多个环境 step
    = DataProto 中的多行 transition
```

一条 trajectory 的行数等于它的 `episode_length`，即从 reset 到 done 之间执行的环境 step 数。

当前配置中：

```text
ALFWorld 最大 episode length = 50
WebShop 最大 episode length  = 15
```

训练时，`env.rollout.n=8` 会把每个输入 prompt 重复成 8 条 trajectory。例如：

```text
train_data_size = 8
env.rollout.n = 8
每个 task 的 trajectory 数 = 8 × 8 = 64
```

但每个 task 的 DataProto 行数不是 128，而是：

```text
N_A = ALFWorld 64 条 trajectory 的 episode_length 之和
N_W = WebShop  64 条 trajectory 的 episode_length 之和
```

理论最大值约为：

```text
N_A <= 64 × 50 = 3200
N_W <= 64 × 15 = 960
```

合并后的 actor batch 行数是：

```text
N_total = N_A + N_W
```

所以 `ppo_mini_batch_size=256` 表示每个 mini batch 有 256 行 transition。它不表示有 256 条 trajectory，也不表示一个 global step 只有一个 mini batch。例如当 `N_total=3840` 时，使用 `ppo_mini_batch_size=256` 大约有 15 个 mini batch。实际 `N_total` 由 episode length 决定。

## 4. 确定的单个 global step 流程

### 4.1 分别准备两个输入 batch

两个 task 应该各自拥有独立的：

```text
train dataloader 迭代器
environment manager
TrajectoryCollector
task config
```

两个输入 batch 固定为：

```text
ALFWorld train_data_size = 8
WebShop train_data_size  = 8
```

这样两个任务的初始 trajectory 数量相同：

```text
8 × 8 = 64 条 trajectory
```

两个 task 的 prompt 长度、response 长度、环境最大步数和环境资源配置可以继续不同。

### 4.2 分别执行 rollout

每个 task 使用自己的 collector：

```text
batch_A = collector_A.multi_turn_loop(
    gen_batch=batch_A_input,
    envs=alfworld_envs,
    is_train=True,
)

batch_W = collector_W.multi_turn_loop(
    gen_batch=batch_W_input,
    envs=webshop_envs,
    is_train=True,
)
```

两个 rollout 都使用同一个 `actor_rollout_wg`，因此它们读取的是同一份当前策略参数。rollout 阶段不做参数更新。

### 4.3 分别执行 rollout 后处理

每个 task 都需要独立完成当前训练循环中的后处理：

```text
adjust_batch
response_mask
observation prediction mask
reward
invalid action penalty
old log probability
reference log probability
PAW / observation loss 所需字段
GRPO advantage
```

其中，`adjust_batch` 需要在 task 内完成，因为两个 task 的 rollout/ref/actor micro batch 配置不同，且每个 task 的行数也不同。

### 4.4 advantage 必须按 task 和 group 独立计算

GRPO 的 group 是同一任务中由同一个 prompt 重复采样得到的多条 trajectory。ALFWorld 和 WebShop 的 group 不能混在一起计算。

正确方式是：

```text
ALFWorld batch:
    按 ALFWorld 的 uid/group 计算 advantage

WebShop batch:
    按 WebShop 的 uid/group 计算 advantage

最后再 concat 两个已经完成 advantage 的 batch
```

不能把两个 task 的 reward 先拼起来，再跨 task 做 GRPO group normalization。两个任务的 reward 范围、episode length 和成功率不同，这样会让一个任务影响另一个任务的 advantage 统计。

### 4.5 合并 batch

两个 batch 需要保留 task 标识，例如：

```text
task_id = "alfworld"
task_id = "webshop"
```

task 标识最好放在 `non_tensor_batch`，并且和每一行 transition 对齐。合并时必须同时合并：

```text
Tensor batch
non-tensor batch
task_id
traj_uid
loss mask
observation / PAW mask
```

合并前应确认两个 batch 的 tensor 字段集合兼容。对于只在某个 task 启用的辅助 loss，需要使用显式 mask 或补零字段，不能让缺失字段在 actor forward 中产生歧义。

## 5. Loss 的等权方式

“两个任务权重相同”定义为 task-level 等权，不直接把所有 token 拼起来做一次平均。

固定使用以下数学形式：

```text
L_A = ALFWorld 行的平均 loss
L_W = WebShop 行的平均 loss

L_total = 0.5 × L_A + 0.5 × L_W
```

这样即使 ALFWorld 的 transition 行更多、episode 更长，也不会自动获得更大的任务权重。

如果直接 concat 后使用当前默认的 `loss_agg_mode="token-mean"`，实际效果更接近：

```text
所有有效 action token 等权
```

这不一定等同于：

```text
ALFWorld loss 和 WebShop loss 各占 50%
```

原因包括：

```text
两个 task 的 transition 行数可能不同
每行的 action token 数量可能不同
WebShop 和 ALFWorld 的 observation token 数量可能不同
```

两个 task 的 `train_data_size` 和 `group_size` 固定相同；日志同时记录两个 task 的 transition 数、有效 token 数和单独 reward。

## 6. Mini batch 和 micro batch 的设置

### 6.1 `ppo_mini_batch_size`

两个 task 使用不同的 mini batch 上限：

```text
ALFWorld: 256 行
WebShop: 64 行
```

实际切分不再分别计算两个不同数量的 mini batch，而是按照第 6.4 节计算统一的 `K`。每个 task 都被切成 `K` 份，每一份不超过本 task 的上限。

因此：

```text
K = max(ceil(N_A / 256), ceil(N_W / 64))
```

`ppo_mini_batch_size` 表示每个 task 的单份 transition 行上限，不是 trajectory 数量，也不是 global step 数量。

### 6.2 `ppo_micro_batch_size_per_gpu`

两个 task 保留各自的 micro batch 配置：

```text
ALFWorld: 32
WebShop: 8
```

第 `i` 个联合 mini batch 内，ALFWorld 份额按 32 行切成 micro batch，WebShop 份额按 8 行切成 micro batch。两个 task 的 micro batch backward 都在同一个 `zero_grad()` 和 `optimizer.step()` 之间完成。

由于 WebShop 的 prompt 上限为 4096，ALFWorld 的 prompt 上限为 2048，这两个值不强制相同。每个 task 的实际切分仍需满足 DP、micro batch 和 sequence parallel 的整除约束。

### 6.3 rollout/ref log-prob micro batch

以下配置主要影响对应计算阶段的吞吐和显存，可以继续按 task 分开：

```text
rollout.log_prob_micro_batch_size_per_gpu
ref.log_prob_micro_batch_size_per_gpu
```

它们不需要相同，也不决定两个 task 的 loss 权重。

### 6.4 动态同步 task mini batch

联合训练采用以下固定规则：

```text
ALFWorld 最大 mini batch = 256
WebShop 最大 mini batch  = 64
```

这里的 256 和 64 是两个 task 的 mini batch 上限。它们不是每个实际 mini batch 必须达到的固定行数。

设两个 task 在独立完成 rollout、reward、old log-prob、reference log-prob、advantage 和 `adjust_batch` 后分别有：

```text
N_A = ALFWorld transition 行数
N_W = WebShop transition 行数
M_A = 256
M_W = 64
```

联合 mini batch 数固定计算为：

```text
K_A = ceil(N_A / M_A)
K_W = ceil(N_W / M_W)
K = max(K_A, K_W)
```

然后分别按照两个 task 的原始 DataProto 行顺序切成恰好 `K` 份：

```text
ALFWorld: batch_A_1, batch_A_2, ..., batch_A_K
WebShop:  batch_W_1, batch_W_2, ..., batch_W_K
```

每份数据满足：

```text
len(batch_A_i) <= M_A
len(batch_W_i) <= M_W
```

如果某个 task 的行数不能让 `K` 份同时满足 DP 和 micro batch 的整除要求，则在切分前按照现有 `adjust_batch` 的规则补齐。补齐只用于并行切分，不改变 task 的原始 reward 和 episode 统计；补齐行必须带有与原样本一致的训练字段和 mask。

每个联合 mini batch 更新固定执行：

```text
for i in range(K):
    zero_grad()

    backward(0.5 * loss_A(batch_A_i))
    backward(0.5 * loss_W(batch_W_i))

    clip_grad_norm()
    optimizer.step()
    scheduler.step()
```

两个 `backward` 必须位于同一个 `zero_grad()` 和 `optimizer.step()` 之间。不能分别调用两个完整的 `update_actor()`，因为现有 `update_actor()` 会自行清空梯度并执行 optimizer step。

两个 task 的 loss 先各自聚合，再进行 `0.5 / 0.5` 加权：

```text
loss_A_i = ALFWorld 第 i 份数据的 task-level 平均 loss
loss_W_i = WebShop 第 i 份数据的 task-level 平均 loss
loss_i = 0.5 × loss_A_i + 0.5 × loss_W_i
```

这样每一个 optimizer step 都同时包含两个 task，并且不会因为某个 task 的 transition 行更多而自动获得更大的 task 权重。

## 7. 任务 batch 的排列和 loss 权重

每个 task 的 batch 在切分前保持 rollout 后的原始 DataProto 行顺序，不额外打乱。两个 task 的第 `i` 份数据组成第 `i` 个联合 mini batch：

```text
(batch_A_i, batch_W_i)
```

不把两个 task 的行直接混在一个无标识的 batch 中。每份数据保留 `task_id`，以便分别聚合 loss 和记录指标。

每个联合 mini batch 的 loss 固定为：

```text
loss_i = 0.5 × mean_loss(batch_A_i) + 0.5 × mean_loss(batch_W_i)
```

因此 task 权重不由 transition 行数、episode length 或 action token 数量决定。

每个联合 global step 记录两个 task 的：

```text
trajectory_count
transition_count
有效 action token 数
episode reward
episode length
actor loss
```

## 8. 当前代码中 global step 的准确含义

当前代码的 `global_steps` 是外层训练循环的计数：

```text
一次 global step
    = 取出一个训练 prompt batch
    + 完成该 task 的全部环境 rollout
    + 完成 reward / advantage 等处理
    + 调用一次 update_actor
    + update_actor 内部完成该 batch 的所有 PPO mini batch 更新
```

`update_actor()` 内部会遍历所有 mini batch，并对每个 mini batch 执行一次 optimizer step。因此在当前代码中：

```text
global step ≠ PPO mini batch
global step ≠ 单次 forward
global step ≠ 单次 optimizer.step()
```

如果一个 task 的 DataProto 有 `N` 行，配置 `ppo_mini_batch_size=M`，那么该 task 的一次 `update_actor()` 大约包含 `ceil(N / M)` 个 PPO mini batch，也会包含相应次数的 optimizer step。

本文的联合训练定义如下：

```text
联合 global step k
    = ALFWorld rollout 与后处理
    + WebShop rollout 与后处理
    + 两个 task 的 actor 更新全部完成
    + 联合训练周期结束
```

checkpoint 的 `global_step_k` 应该记录这个联合周期完成后的状态。它不表示只执行了一次 optimizer.step()。如果采用梯度累积方案，联合周期内可以最后只执行一次 optimizer.step()；如果保留各 task 的 mini batch 更新，则联合周期内会执行多个 optimizer.step()。

## 9. 联合 checkpoint 的状态语义

一个联合 global step 的边界固定为：

```text
ALFWorld rollout 与后处理完成
WebShop rollout 与后处理完成
K 个联合 mini batch 全部完成
每个联合 mini batch 都完成一次 optimizer.step()
```

其中 `K` 在本次 rollout 完成后根据两个 task 的 transition 行数动态计算。`global_steps` 只在 `K` 个联合 mini batch 全部完成后增加一次：

```text
global_steps += 1
ALFWorld completed_updates += 1
WebShop completed_updates += 1
```

checkpoint 只在联合 global step 完整结束后保存。`trainer.save_freq` 和 `trainer.temp_save_freq` 仍然按照联合 `global_steps` 判断，因此一次 checkpoint 对应两个 task 都已经完成同一个联合周期。

当前代码已经保存以下状态，只是当前 `completed_updates` 的语义是 round-robin task 更新次数：

```text
actor 权重和 optimizer 状态
共享 train_dataloader 状态（data.pt）
每个 task 的环境 reset / trajectory 进度（mixed_state.pt）
Python、NumPy、Torch 随机数状态（mixed_state.pt）
每个 task 的 completed_updates（mixed_state.pt）
```

联合训练改造后，文件结构和保存间隔可以保持不变；需要改变的是 `mixed_state.pt` 中两个 task 的计数语义：每完成一个联合 global step，两个 task 的 `completed_updates` 都增加 1。恢复校验改为：

```text
ALFWorld completed_updates == global_step
WebShop completed_updates == global_step
```

环境进度、共享训练 dataloader 和随机数状态不是联合训练新增的状态。当前 mixed checkpoint 已经保存它们；联合训练只需要把保存边界改成联合周期结束，并更新 task 计数校验。

## 10. SwanLab 指标

当前 `compute_data_metrics()` 已经记录：

```text
episode/length/mean
episode/length/max
episode/length/min
response_length/mean
response_length/max
response_length/min
episode/reward/mean
```

其中：

```text
episode/length/* = trajectory 级别的环境 step 数
response_length/* = DataProto 行级别的 action token 长度统计
```

`episode/length/*` 通过 `traj_uid` 去重，因此同一 trajectory 的多行不会重复计算 episode length。

联合训练记录：

```text
train/alfworld/trajectory_count
train/webshop/trajectory_count
train/alfworld/transition_count
train/webshop/transition_count
train/combined/transition_count
train/alfworld/action_token_count
train/webshop/action_token_count
train/combined/mini_batch_count
train/alfworld/loss
train/webshop/loss
train/combined/loss
```

如果只记录合并后的总体指标，很难判断某个 task 是否因为 episode 更长、token 更多或有效样本更多而占据了主要梯度。

## 11. 确定的实现计划

本计划只采用动态同步 task mini batch 方案，不保留另一种实现分支。

### 阶段一：联合数据采样

1. 每个联合 global step 从两个 task 各取一个 prompt batch。
2. 两个 task 固定使用：

   ```text
   ALFWorld train_data_size = 8
   WebShop train_data_size  = 8
   env.rollout.n = 8
   ```

3. 每个 task 各生成 `8 × 8 = 64` 条 trajectory。
4. 两个 rollout 必须在同一份 actor 参数下完成，rollout 期间不能更新 actor。
5. ALFWorld 和 WebShop 继续使用各自的 environment manager、collector、prompt length、response length 和环境配置。

### 阶段二：task 独立后处理

对两个 task 分别执行：

```text
adjust_batch
response_mask
observation / PAW mask
reward
invalid action penalty
old log probability
reference log probability
GRPO advantage
```

GRPO advantage 必须在 task 内、按照本 task 的 group 独立计算，不能跨 ALFWorld 和 WebShop 混合归一化。

### 阶段三：计算动态 K 并切分

1. 统计两个 task 的 transition 行数 `N_A` 和 `N_W`。
2. 使用固定上限：

   ```text
   M_A = 256
   M_W = 64
   ```

3. 计算：

   ```text
   K_A = ceil(N_A / 256)
   K_W = ceil(N_W / 64)
   K = max(K_A, K_W)
   ```

4. 按照两个 task 的原始 DataProto 行顺序分别切成恰好 `K` 份，不执行额外 shuffle。
5. 每份 ALFWorld 数据不超过 256 行，每份 WebShop 数据不超过 64 行。
6. 切分前后都必须满足 DP 和 micro batch 的整除要求；不足部分按照现有 `adjust_batch` 规则补齐。
7. `batch_A_i` 与 `batch_W_i` 通过索引 `i` 配对，形成第 `i` 个联合 mini batch。

### 阶段四：联合 actor 更新

新增联合 actor 更新入口，不能直接连续调用两个现有的完整 `update_actor()`。每个联合 mini batch 执行：

```text
zero_grad()

对 batch_A_i 按 ALFWorld micro batch 做 forward/backward
对 batch_W_i 按 WebShop micro batch 做 forward/backward

将两个 task 的 task-level loss 分别乘以 0.5
clip_grad_norm()
optimizer.step()
scheduler.step()
```

必须保证：

```text
两个 task 的 backward 位于同一组 zero_grad / optimizer.step 之间
每个联合 mini batch 只执行一次 optimizer.step()
每个联合 mini batch 只执行一次 scheduler.step()
每个联合 mini batch 只执行一次梯度裁剪
```

### 阶段五：联合 global step 和 checkpoint

1. 等待 `K` 个联合 mini batch 全部完成。
2. 两个 task 的 `completed_updates` 都增加 1。
3. 外层 `global_steps` 增加 1。
4. 按现有 `trainer.save_freq` 和 `trainer.temp_save_freq` 判断是否保存 checkpoint。
5. checkpoint 必须位于两个 task 都完成联合周期之后。
6. `mixed_state.pt` 继续保存两个 task 的环境进度、task 计数和随机数状态。
7. 恢复时要求：

   ```text
   ALFWorld completed_updates == global_step
   WebShop completed_updates == global_step
   ```

### 阶段六：日志和验证

每个联合 global step 至少记录：

```text
ALFWorld trajectory_count
WebShop trajectory_count
ALFWorld transition_count
WebShop transition_count
K
ALFWorld loss
WebShop loss
0.5 × ALFWorld loss + 0.5 × WebShop loss
optimizer step count
```

同时保留现有的 episode reward、episode length、response length、rollout timing 和 actor loss 指标，并为两个 task 增加 task 前缀，避免合并后无法区分来源。

该计划的确定性边界是：

```text
一个联合 global step
    = 两个 task 各自 rollout
    + 两个 task 各自 advantage
    + 动态计算 K
    + K 次“ALFWorld backward + WebShop backward + 一次 optimizer.step()”
    + 一次外层 global step 计数
    + 可选的一次 checkpoint
```


## 12. Observation loss 的确定性设计

联合训练只提供一个全局 observation loss 开关，不提供 ALFWorld 和 WebShop 的独立开关。两个 task 始终使用同一组 observation 配置。

### 12.1 全局配置

新联合训练脚本固定提供以下参数：

```bash
OBSERVATION_LOSS_ENABLED=${OBSERVATION_LOSS_ENABLED:-False}
OBSERVATION_LOSS_COEFFICIENT=${OBSERVATION_LOSS_COEFFICIENT:-1.0}
OBSERVATION_TOKEN_SELECTION_RATIO=${OBSERVATION_TOKEN_SELECTION_RATIO:-1.0}
```

并映射到共享 actor 配置：

```text
actor_rollout_ref.actor.observation_prediction.enabled
actor_rollout_ref.actor.observation_prediction.loss_coefficient
actor_rollout_ref.actor.observation_prediction.token_selection_ratio
```

固定语义为：

```text
OBSERVATION_LOSS_ENABLED=False
    ALFWorld 和 WebShop 都不追加 observation prediction，也不计算 observation loss

OBSERVATION_LOSS_ENABLED=True
    ALFWorld 和 WebShop 都追加 observation prediction，并计算 observation loss
```

`loss_coefficient` 只控制 observation loss 的系数，`token_selection_ratio` 只控制普通 observation CE 的监督 token 比例。`enabled=False` 才是完整关闭路径，不能使用 `loss_coefficient=0` 代替关闭。

### 12.2 开启时的 rollout 数据

当全局开关开启时，两个 task 的 collector 都执行 observation prediction 流程：

1. 每个环境 step 后追加 observation prediction request 和环境返回 observation。
2. 在每一行 transition 中生成 `wm_loss_mask_resp` 和 `wm_obs_mask_resp`。
3. trainer 根据 `wm_loss_mask_resp` 构造 `world_model_mask`。
4. 普通 observation CE 按 `token_selection_ratio` 选择监督 token。
5. `world_model_mask`、`wm_obs_mask_resp` 和其他 observation 字段随 transition 一起进入对应 task 的 `batch_A_i` 或 `batch_W_i`。

observation prediction 不增加环境 step 数；它只增加 transition 行内部的 token 和监督字段。

### 12.3 Actor loss 组合

对于第 `i` 个联合 mini batch，两个 task 分别计算 policy loss 和 observation loss：

```text
policy_A_i = ALFWorld policy / entropy / KL loss
obs_A_i    = ALFWorld observation loss
policy_W_i = WebShop policy / entropy / KL loss
obs_W_i    = WebShop observation loss
```

开启 observation loss 时，task loss 固定为：

```text
task_A_loss_i = policy_A_i + OBSERVATION_LOSS_COEFFICIENT × obs_A_i
task_W_loss_i = policy_W_i + OBSERVATION_LOSS_COEFFICIENT × obs_W_i
joint_loss_i  = 0.5 × task_A_loss_i + 0.5 × task_W_loss_i
```

两个 observation loss 必须先在各自 task 内聚合，再进行 `0.5 / 0.5` task 加权。不能把两个 task 的 observation token 直接合并后按 token 数做全局平均。

开启 observation loss 时，policy loss 的 `response_mask` 排除 `wm_obs_mask_resp` 对应的 observation token；observation loss 使用 `world_model_mask`，两者不重复计算同一批 observation token。

### 12.4 关闭时的 no-obs 路径

当全局开关关闭时，两个 task 都必须走现有 GRPO no-obs 路径：

```text
不追加 observation prediction turn
不生成 wm_loss_mask_resp
不生成 wm_obs_mask_resp
不生成 world_model_mask
actor 不读取 observation loss 字段
actor 只计算 policy / entropy / KL loss
```

此时第 `i` 个联合 mini batch 的 loss 固定为：

```text
joint_loss_i = 0.5 × policy_A_i + 0.5 × policy_W_i
```

关闭 observation loss 后，transition 的环境 step 数、trajectory 数量和 `episode_length` 统计保持原有定义。

### 12.5 联合更新接口要求

联合 actor 更新接口必须根据全局 observation 开关选择字段和 loss 分支：

```text
enabled=True:
    两个 task 都读取 observation mask
    两个 task 都计算 observation loss
    两个 task 都计算 policy loss
    按 0.5 / 0.5 合并 task loss

enabled=False:
    两个 task 都只读取 policy loss 字段
    两个 task 都不执行 observation forward / loss
    按 0.5 / 0.5 合并 policy loss
```

不能在同一个联合训练运行中让一个 task 有 observation 字段、另一个 task 没有 observation 字段。该计划不支持 task-level 独立 observation 开关。

### 12.6 Observation 指标

每个联合 global step 记录全局 observation 指标和 task 前缀指标：

```text
train/alfworld/observation/supervised_tokens
train/webshop/observation/supervised_tokens
train/alfworld/actor/observation_loss
train/webshop/actor/observation_loss
train/alfworld/actor/observation_loss_scaled
train/webshop/actor/observation_loss_scaled
```

当 observation loss 关闭时，上述 token 数和 loss 指标记录为 0，或明确标记为 disabled，但两个 task 必须使用相同的记录规则。

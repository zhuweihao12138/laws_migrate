# 混合任务训练与验证环境按阶段切换设计

本文设计一种可选的混合任务环境生命周期模式：训练期间只保留训练环境；验证开始前关闭训练环境并创建验证环境；验证结束后关闭验证环境并恢复训练环境。

目标是降低训练阶段的常驻内存，同时保持现有训练顺序、环境任务顺序、checkpoint 恢复逻辑和验证结果的一致性。

## 1. 当前实现与问题

当前混合任务的环境在 `verl/trainer/main_ppo.py` 中创建。`build_trainer()` 对每个混合任务调用一次 `make_envs(task_config)`，该调用同时创建：

- 训练环境管理器 `task_envs`；
- 验证环境管理器 `task_val_envs`。

这两个管理器随后被保存到 `TaskRuntime.envs` 和 `TaskRuntime.val_envs`，直到训练结束才释放。训练期间验证环境不执行 rollout，但其 Ray actors、WebShop 模拟器、ALFWorld/TextWorld 对象和进程级依赖仍然占用内存。

训练和验证的调用顺序如下：

```text
创建训练环境和验证环境
        |
        v
训练 rollout：multi_turn_loop() -> envs.reset()
        |
        v
策略更新
        |
        v
验证：_validate_once() -> multi_turn_loop() -> val_envs.reset()
        |
        v
保存 checkpoint
```

当前实现已经具备两个有利条件：

1. 每次训练 rollout 开始时都会整体 reset 训练环境；
2. 每次验证 rollout 开始时都会整体 reset 验证环境。

因此，训练 rollout 完成后，训练环境当前 episode 的内部状态不会被下一次训练 rollout 直接使用。下一次使用前会重新 reset。这允许在完整 rollout 边界释放旧的 Ray actors，再根据环境游标恢复下一次 reset 的结果。

## 2. 生命周期模式

增加一个可选配置，建议名称为：

```yaml
env:
  mixed:
    environment_lifecycle: persistent
```

支持两个值：

- `persistent`：保持当前行为，同时创建并保留训练、验证环境；
- `phase_swap`：按训练阶段和验证阶段切换环境，只保留当前阶段的环境。

默认使用 `persistent`，保证旧实验和已有 checkpoint 的行为不变。只有显式设置 `phase_swap` 时才启用新逻辑。

混合任务的阶段状态为：

```text
TRAINING
VALIDATING
```

同一时刻只能有一个阶段的环境处于 active 状态。

## 3. 训练阶段的流程

训练阶段只创建训练环境：

```text
读取配置和 checkpoint 状态
        |
        v
创建每个任务的 train_env
        |
        v
恢复 train_env_state
        |
        v
执行训练 rollout 和策略更新
```

训练期间不创建验证环境。训练环境仍由每个任务独立持有，训练循环继续使用：

```python
task.envs
```

这样不会改变当前任务轮流更新或 joint update 的训练数据流。

## 4. 进入验证阶段

验证开始前必须在一个不可中断的阶段边界执行切换：

```text
当前训练 rollout 完成
策略更新完成
没有待处理的 Ray future
        |
        v
保存 train_env_state
        |
        v
关闭训练环境管理器和 Ray actors
        |
        v
等待 Ray 资源释放
        |
        v
创建验证环境
        |
        v
恢复 val_env_state
        |
        v
执行验证
```

不得在 `multi_turn_loop()` 内部切换环境，也不得在 `actor_rollout_wg.generate_sequences()`、`compute_log_prob()` 或环境 `step()` 仍有未完成的远程调用时关闭 actors。

关闭旧环境时应调用现有管理器的 `close()`，并等待其 Ray actor 释放。不能只删除 Python 引用，因为旧 actor 可能仍然占用内存。

## 5. 验证阶段的流程

验证期间只保留验证环境：

```text
每个任务只保留 val_env
验证 dataloader 和验证 collector 不变
_validate() 按现有顺序运行所有任务和 split
```

`_validate()` 本身不应改变验证逻辑。需要做的只是保证 `_validation_contexts()` 取得的是当前 active 的 `task.val_envs`。

验证结束后应立即切回训练阶段：

```text
验证所有任务和 split 完成
        |
        v
保存 val_env_state
        |
        v
关闭验证环境和 Ray actors
        |
        v
等待 Ray 资源释放
        |
        v
创建训练环境
        |
        v
恢复 train_env_state
        |
        v
进入下一次训练 rollout
```

`val_only=True` 时不需要重新创建训练环境。验证完成后可以直接释放验证环境并结束。

## 6. `TaskRuntime` 改造

当前 `TaskRuntime` 直接保存：

```python
envs
val_envs
```

建议改为保存环境工厂、当前阶段和两套状态：

```python
TaskRuntime(
    name=...,
    config=...,
    train_factory=...,
    val_factory=...,
    train_env=None,
    val_env=None,
    active_phase="training",
    train_env_state=...,
    val_env_state=...,
)
```

建议提供以下方法：

```python
activate_training()
activate_validation()
suspend_active()
capture_state(phase)
restore_state(phase, state)
close()
```

在 `phase_swap` 模式中，`train_env` 或 `val_env` 可以为空，但 `train_env_state` 和 `val_env_state` 必须始终保留在驱动进程中。训练循环不应直接假设两套环境对象都存在。

环境工厂应固定保存以下参数：

- 环境类型；
- 训练或验证标志；
- 基础 seed；
- `env_num`；
- `group_n`；
- `envs_per_worker`；
- `resources_per_worker`；
- WebShop 的 `goal_seed` 和数据文件；
- ALFWorld 的 evaluation split。

工厂每次只能创建同一配置下的环境，不能从当前全局配置重新推导可能已经变化的值。

## 7. 环境状态保存方案

### 7.1 训练和验证的公共状态

每个任务至少保存：

```python
{
    "completed_updates": ...,
    "reset_count": ...,
    "seed": ...,
}
```

`reset_count` 必须由实际的 `reset()` 调用更新。动态过滤导致的额外 rollout 也必须计入，不能只使用 global step 推算。

当前 `CountingEnvironment.reset_count` 可以继续作为计数来源，但在环境被关闭后，计数不能依赖已关闭的 wrapper 对象，应复制到 `TaskRuntime` 的独立状态中。

### 7.2 WebShop 状态

WebShop 的 `WebshopMultiProcessEnv` 在驱动进程中维护 `_rng`，而 Worker 根据 reset 传入的目标索引构造环境。建议增加：

```python
def state_dict(self):
    return {
        "seed": self.seed,
        "rng_state": self._rng.get_state(),
        "goal_idxs": list(self.goal_idxs),
    }

def load_state_dict(self, state):
    self.seed = state["seed"]
    self._rng = np.random.RandomState()
    self._rng.set_state(state["rng_state"])
    self.goal_idxs = list(state["goal_idxs"])
```

实际实现中应保存足够的信息恢复 `goal_idxs`，不要只依赖默认的 train/test 划分。

相比反复调用 `skip()`，保存 NumPy `RandomState` 的完整状态更可靠，也不会因为随机数消耗路径变化而发生偏移。

### 7.3 ALFWorld 状态

ALFWorld 的 Worker 内部持有 TextWorld 环境和游戏迭代器。严格一致需要增加 Worker 级别的状态接口，保存：

- 每个子环境的 seed；
- 游戏迭代器位置；
- Python `random` 状态；
- NumPy 随机状态；
- 底层环境在下一次 reset 时需要的其他状态。

如果底层 TextWorld 环境无法导出这些状态，不能宣称任意时刻的 bit-for-bit 恢复。可以采用受限但适用于当前 rollout 的方案：

1. 只在完整 rollout 结束后切换；
2. 丢弃当前 episode；
3. 用相同 seed 重建环境；
4. 恢复每个环境的 reset 游标；
5. 在下一次 rollout 开始时再调用 reset。

该方案必须通过实际 gamefile 序列对比测试确认。现有 `skip()` 的实现和底层 TextWorld reset 是否严格等价，需要单独验证。

### 7.4 Python 侧环境管理器状态

ALFWorld 和 WebShop 管理器中的 `SimpleMemory`、`tasks`、`pre_text_obs` 等字段会在下一次 `reset()` 时重新初始化。它们不应作为跨阶段恢复状态保存。

如果某个环境未来允许在 episode 中途继续执行，则必须增加完整 episode snapshot，不能使用 phase swap 模式的边界恢复方案。

## 8. Checkpoint 改造

当前 `mixed_state.pt` 保存了任务更新次数、训练和验证 reset 次数、PAW RNG 以及 Python/NumPy/PyTorch RNG。phase swap 模式需要增加：

```python
{
    "environment_lifecycle": "phase_swap",
    "active_phase": "training" or "validation",
    "tasks": {
        "alfworld": {
            "train_env_state": ...,
            "val_env_state": ...,
            ...
        },
        "webshop": {
            "train_env_state": ...,
            "val_env_state": ...,
            ...
        },
    },
}
```

恢复流程应改为：

```text
加载 checkpoint 文件
        |
        v
校验 lifecycle 和 mixed 配置签名
        |
        v
读取 train/val 两套环境状态
        |
        v
根据当前启动阶段只创建一套环境
        |
        v
恢复该阶段环境状态
```

不能在环境尚未创建时无条件执行当前 `TaskRuntime.restore()` 中的：

```python
self.envs.restore_progress(...)
for split, env in self.validation_items():
    env.restore_progress(...)
```

恢复时需要区分：

- 只恢复训练环境状态；
- 只恢复验证环境状态；
- 只读取状态但暂不创建环境。

如果 checkpoint 在验证之后保存，训练状态和验证状态都必须已经记录。下次启动时，即使先执行初始验证，也不能丢失训练环境的游标。

## 9. 资源检查改造

当前 `required_environment_cpus()` 把训练和验证环境的 CPU 需求相加。phase swap 模式下应分别计算：

```python
required_train_cpus(...)
required_validation_cpus(...)
```

最终检查应使用：

```python
max(required_train_cpus, required_validation_cpus)
```

再加上 GPU 对应的 Ray CPU 需求和 `TaskRunner` 所需 CPU。

这样可以避免在实际只创建训练环境时，仍然要求训练环境和验证环境同时存在的 CPU 数量。

`resources_per_worker.num_cpus` 仍然是每个 Ray Worker 的调度资源声明。phase swap 会减少同时存在的 Worker 池，但不会改变单个 Worker 的实际内存需求。

## 10. 失败处理与资源安全

切换操作应具备以下保护：

1. 切换前捕获状态，状态捕获失败时不关闭当前环境；
2. 关闭环境时逐个处理异常，并确保残留 actor 被 `ray.kill`；
3. 新环境创建失败时保留已捕获的状态并立即终止当前训练，不能继续使用不完整环境；
4. 切换完成后检查所有预期 Worker 数量和 Ray CPU 资源；
5. `TaskRunner` 的 finally 清理逻辑只能清理当前 active 环境，不能重复操作已经关闭的旧对象；
6. 环境对象增加 generation 或 closed 标志，禁止旧阶段对象被训练循环继续使用。

由于 Ray actor 退出和操作系统释放内存存在延迟，关闭旧环境后应等待资源释放再创建新环境。否则切换瞬间仍可能出现两套环境同时占用内存。

## 11. 训练一致性要求

要宣称 phase swap 与 persistent 完全一致，必须保持以下顺序不变：

- train dataloader 的取数顺序；
- 每个任务的 task order；
- 每次环境 reset 的次数；
- 每个环境实例的 seed；
- WebShop 的目标选择 RNG 状态；
- ALFWorld 的游戏迭代器位置；
- Python、NumPy、PyTorch 和 PAW RNG 状态；
- 模型更新和验证的先后顺序。

环境关闭和重建不能改变模型参数、dataloader 状态或任务完成计数。

如果启用了 `filter_groups`，每次尝试可能触发额外的环境 reset。必须记录实际 reset 次数，不能用 `global_step` 或预设 batch 数代替。

## 12. 必须增加的测试

### 12.1 环境序列一致性

固定所有 seed，分别运行：

- persistent 模式；
- phase swap 模式。

记录每次 rollout 的：

- ALFWorld `extra.gamefile`；
- WebShop goal/session id；
- reset 次数；
- episode 长度；
- 初始 observation 哈希。

两种模式逐位置比较。只要任一位置不同，就不能启用“完全一致”声明。

### 12.2 训练后验证再训练

覆盖以下序列：

```text
train -> validate -> train
train -> validate -> checkpoint -> resume -> train
checkpoint -> initial validate -> train
```

比较任务序列、dataloader 位置、global step、PAW RNG 和训练 batch 标识。

### 12.3 验证 seed 模式

分别测试：

- `trainer.val_seeds` 未设置；
- `trainer.val_seeds=[]`；
- `trainer.val_seeds` 包含多个 seed。

验证环境的重建不能改变各个 split 和 seed 的验证样本。

### 12.4 资源与失败测试

测试以下情况：

- 新环境创建失败；
- 某个旧 Worker 已经异常退出；
- 关闭后 Ray 资源延迟释放；
- 验证过程中收到异常；
- 训练和验证环境使用不同 `envs_per_worker`。

要求异常退出时不残留 Ray actors，也不产生不完整 checkpoint。

## 13. 推荐实施顺序

1. 先为 WebShop 增加完整 RNG state 的保存和恢复接口；
2. 为 ALFWorld 增加 reset 游标和随机状态的可验证恢复接口；
3. 增加 persistent/phase_swap 两种模式的环境序列对比测试；
4. 抽象 `TaskRuntime` 的环境工厂和 active phase；
5. 改造 `build_trainer()`，按启动阶段只创建一套环境；
6. 在 `_validate()` 外层加入训练到验证、验证到训练的切换；
7. 改造 `mixed_state.pt` 的保存和恢复；
8. 改造 CPU 资源检查为阶段最大值；
9. 完成 checkpoint、异常和内存压力测试；
10. 先在短训练和固定 seed 下启用 `phase_swap`，确认序列一致后再用于正式训练。

## 14. 结论

当前代码可以在 rollout 边界实现“训练时只保留训练环境、验证时只保留验证环境”。对于 ALFWorld 和 WebShop，训练和验证都在下一次 rollout 开始时 reset，因此不需要保存正在执行的 episode。

但是，当前仅保存 reset 计数并调用 `skip()`，还不能直接证明重建后完全一致。必须补充 WebShop RNG 状态、ALFWorld 游戏游标/随机状态，以及 persistent 与 phase_swap 的逐序列对比测试。

在这些条件完成之前，phase swap 只能作为实验性内存优化模式，不能用于要求严格复现实验轨迹的正式训练。

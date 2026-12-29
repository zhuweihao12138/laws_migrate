# ALFWorld + Search GRPO Joint 训练计划

## 1. 目标与参考脚本

使用同一个 Qwen2.5-1.5B-Instruct 模型对 ALFWorld 和 Search 进行 joint GRPO 训练。每个 global step 分别收集两个任务的轨迹，在同一份旧策略参数下计算 reward、log-prob 和 GRPO advantage，再按任务等权累积梯度并更新共享 actor。

参考以下三个启动脚本。

- [ALFWorld + WebShop Joint GRPO](../examples/grpo_trainer/grpo_joint/run_alfworld_webshop_grpo_joint_qwen2.5_1.5b.sh)
- [ALFWorld 单任务 GRPO](../examples/grpo_trainer/grpo/run_alfworld_grpo_qwen2.5_1.5b.sh)
- [Search 单任务 GRPO](../examples/grpo_trainer/grpo/run_search_grpo_qwen2.5_1.5b.sh)

本计划的基线为纯 GRPO，关闭 observation prediction、PAW 和 PAW use-weight，沿用现有 joint 梯度诊断。

## 2. 默认训练参数

推荐两个任务都将单任务的 `train_batch_size` 减半，并保留原来的 GRPO group size。ALFWorld 从 16 降至 8，Search 从 256 降至 128，每步分别生成 64 和 640 条轨迹。这样可以降低联合训练的采样及更新耗时，同时保留每个 GRPO group 内的样本数。

| 参数 | ALFWorld | Search |
| --- | --- | --- |
| 训练数据 | 环境占位 Parquet | SearchR1 真实问答 Parquet |
| `data.train_batch_size` | 8（单任务 16） | 128（单任务 256） |
| `env.rollout.n` | 8 | 5 |
| 每个 global step 的 trajectory 数 | 64 | 640 |
| `data.val_batch_size` | 128 | 512 |
| `data.max_prompt_length` | 2048 | 4096 |
| `data.max_response_length` | 512 | 512 |
| `data.truncation` | `error` | `left` |
| `env.max_steps` | 50 | 4 |
| `env.history_length` | 2 | 4 |
| `ppo_mini_batch_size` | 256 | 512 |
| `ppo_micro_batch_size_per_gpu` | 32 | 1 |
| rollout/ref log-prob micro batch | 32 / 32 | 1 / 1 |
| invalid action penalty 系数 | 0.1 | 0.01 |
| `entropy_coeff` | 0.001 | 0 |
| 验证生成 | 采样，temperature=0.4 | greedy，temperature=0 |
| 任务权重 | 0.5 | 0.5 |

共享配置拟采用以下值。

- `env.mixed.enabled=True`、`env.mixed.update_mode=joint`、`env.mixed.task_order=[alfworld,search]`。
- 两张 GPU，FSDP actor，vLLM 同步 rollout，`actor_rollout_ref.rollout.n=1`，`tensor_model_parallel_size=1`。
- `max_model_len=4608`，`VLLM_GPU_MEMORY_UTILIZATION=0.4`，actor 参数和优化器保留在 GPU，reference 参数开启 offload，给长 Search 序列及检索服务留出显存。
- AdamW 学习率 `1e-6`，共享 warmup 比例取 Search 单任务设置 `0.1`，`ppo_epochs=1`，KL loss 系数 `0.001`，启用 GRPO 组内标准差归一化。
- 拟设置 `trainer.total_epochs=320`、`trainer.total_training_steps=320`，每步取一个 ALFWorld 占位 batch 和一个 Search 问答 batch。ALFWorld 总采样规模与原 joint 脚本及单任务的 `160 × 16 × 8` 一致。Search 将处理 40,960 个题目位置，约为单任务 210 步共 53,760 个位置的 76.2%。训练步数和 Search batch size 均可通过 Hydra 参数调整。
- `trainer.test_freq=60`，两个任务同时验证，结束时再做一次验证。常规 checkpoint 每 60 步保存一次，临时 checkpoint 每 10 步保存一次，`max_actor_ckpt_to_keep=5`。
- `GRADIENT_DIAGNOSTICS_ENABLED=True`，SwanLab 和本地输出目录沿用现有训练脚本的组织方式。

以上是拟定的实验默认值。两任务沿用现有 joint 的固定等权设计，训练步数和采样规模可以通过 Hydra 参数调整。默认显存设置需要实机验证。

### 2.1 Search micro batch 设置

Search 的 1.5B 单任务脚本将 actor、rollout log-prob 和 reference log-prob 的单卡 micro batch 都设为 1。这是面向双卡显存适配的保守设置，Search 最长单行序列为 4608 token，检索文档会增加实际输入长度，本地 FAISS 和 E5 服务也可能占用训练卡显存。现有 7B 八卡 Search 脚本采用 16 / 32 / 32，因此 micro batch 为 1 并非 Search 环境本身的要求。

已有 [Search PaW 双卡测速](search_paw_qwen2.5_1.5b_plan.md) 在 RTX 6000D 上使用 micro batch 1、每步 256 题，GPU 检索方案平均每步 510.3 秒。对应日志的两步平均 old log-prob、reference log-prob、actor update 耗时分别约 66、87、275 秒。这些记录来自 PaW 训练，可作为耗时和显存参考，具体 GRPO 吞吐仍需实测。

本次 joint 训练先沿用单任务的 `1 / 1 / 1`。冒烟运行时用接近真实长度的 Search 轨迹，记录每阶段耗时、有效 token 数和单卡峰值显存，后续根据实测结果决定是否提高微批大小。梯度诊断开启时也需要验证峰值显存。

## 3. 接入任务独立的训练数据

### 3.1 数据来源

ALFWorld 继续使用 `examples.data_preprocess.prepare --mode text --env_placeholder`，生成 8 行训练占位数据和 128 行验证占位数据，放在 `datasets/data/verl-agent-mixed/alfworld/text/`。实际目标和场景由环境 reset 时生成。

Search 使用已有的 `data/searchR1_processed_direct/train.parquet` 和 `data/searchR1_processed_direct/test.parquet`，分别读取训练题目和验证题目。每条记录需要保留 `env_kwargs.question`、`env_kwargs.ground_truth`、`data_source` 等字段。Search 环境根据这些信息 reset，按照题目重复采样 5 条轨迹，终局使用原答案匹配奖励。

### 3.2 数据加载与任务配置改造

现有 [mixed_env.py](../verl/trainer/ppo/mixed_env.py) 的 `resolve_task_configs()` 只允许任务级长度和验证数据覆盖。现有 [main_ppo.py](../verl/trainer/main_ppo.py) 只创建一个训练 dataset，而 [ray_trainer.py](../verl/trainer/ppo/ray_trainer.py) 的 `_fit_joint()` 会将同一输入 batch 交给两个 collector。Search 的真实题目必须来自自己的 dataloader。

实施步骤如下。

1. 扩展 joint 模式的任务级 `data` 配置，支持 `train_files`、`train_batch_size`、`truncation`。继承现有任务级长度和验证设置，分别解析 `env.rollout.n` 和 `history_length`。
2. 保留 ALFWorld 根配置的占位 dataloader，用它推进外层 global step。在 `TaskRuntime` 中为显式设置训练文件的 Search 创建独立的 dataset、sampler 和 `StatefulDataLoader`，复用 `create_rl_dataset()`、`create_rl_sampler()` 和 `collate_fn`。
3. `_fit_joint()` 每步分别取得 ALFWorld batch 和下一组 Search 问答 batch。Search dataloader 使用原单任务的 shuffle、`drop_last=True` 和 worker 设置，维护跨 global step 的迭代器，耗尽后进入下一轮数据遍历。训练开始时检查各 dataloader 非空且实际 batch 大小符合环境容量与 DP 对齐要求。
4. `_prepare_joint_task_batch()` 接收相应任务的 batch，保持 `env_kwargs` 到 collector 的传递，并在任务内部完成重复采样与 GRPO group 标识构造。
5. 共享占位 dataloader 的使用方式继续适用于已有 ALFWorld + WebShop joint 和 round-robin 脚本。

### 3.3 任务级超参数与资源配置

- 延续 task request metadata 传递 prompt/response 长度及 actor、rollout、ref micro batch 参数。
- 支持任务级 `entropy_coeff` 与 `invalid_action_penalty_coef`。invalid action penalty 已在 driver 的任务配置中读取，entropy 则需要通过 `task_runtime` 传入 `dp_actor.py` 的实际 loss 计算，使普通更新和固定参数梯度诊断使用一致的 loss。
- 增加任务级 rollout `val_kwargs` 的必要字段，并在 `_validate_once()`、collector 和 vLLM sampling 参数读取路径中完整传递。ALFWorld 采用采样验证，Search 采用确定性的 greedy 验证。
- `required_environment_cpus()` 目前将 Search 按每个环境一个 Ray worker 估算。Search 实际使用进程内环境和最多 256 线程的线程池，需按实际 Ray 资源占用计算，同时为线程池、检索服务和数据加载保留主机 CPU 内存。ALFWorld 保留 `envs_per_worker=4`、`val_envs_per_worker=4`、每个 worker 0.1 CPU。
- 共享 FSDP/vLLM worker 使用同一份模型、optimizer、scheduler 与 reference 配置，任务相关设置通过各自请求生效。

## 4. Joint 更新流程

复用现有 `_fit_joint()`、`_prepare_joint_task_batch()`、`split_joint_batches()` 和 `joint_update_actor()` 的联合训练方式。

```text
global step k
  ├─ ALFWorld：8 个占位输入 × 8 条轨迹，最多交互 50 步
  └─ Search：128 道真实题目 × 5 条轨迹，最多交互 4 步
       ↓
  各自计算 reward、invalid action penalty、old/ref log-prob、GRPO advantage
       ↓
  按各自 mini batch 上限计算联合 mini batch 数 K
       ↓
  循环 K 次：zero_grad → ALFWorld backward → Search backward
             → gradient clip → optimizer.step
       ↓
  scheduler.step（每 global step 一次）
       ↓
  两个任务 completed_updates 和 global step 各增加 1
```

两个 collector 和两套 log-prob/advantage 后处理均在首次 actor 更新前完成。每组 advantage 使用本任务同一道题或同一个环境目标对应的轨迹。

设经过现有 DP 对齐处理后的 transition 行数为 `N_A`、`N_S`，联合 mini batch 数和每组 loss 为

```text
K = max(ceil(N_A / 256), ceil(N_S / 512))
L_joint_i = 0.5 * L_alfworld_i + 0.5 * L_search_i
```

两个任务分别切成 K 份，每份满足任务 mini batch 上限与 DP 对齐，保留现有 task 内部 loss 聚合规则与 0.5 / 0.5 权重。默认完整采样时，ALFWorld 有 64 至 3200 行、Search 有 640 至 2560 行，K 最大为 13。每份任务数据按自己的 micro batch 大小累积梯度。需覆盖较小 batch 与极短轨迹导致无法划分 K 个非空 mini batch 的边界情况，沿用现有切分校验并给出清晰错误。

## 5. 验证与梯度诊断

- 使用各自验证 dataset、environment manager 和 collector。ALFWorld 保留当前验证环境配置及 128 行占位数据，Search 按 512 题一批遍历真实 test.parquet，包括最后一个不足批次。
- 记录 `val/alfworld/success_rate`、`val/search/success_rate`、Search 各 `data_source` 的成功率和工具调用次数，并复用 `val/success_rate_sum`。检查 Search 验证尾批的总体与各来源成功率统计是否正确处理样本数和缺失来源。
- 当前 `ray_trainer.py`、`fsdp_workers.py` 和 [gradient_diagnostics.py](../verl/utils/gradient_diagnostics.py) 中存在固定的 `alfworld`/`webshop` 指标名和梯度配对。改为根据任务配置顺序、`task_runtime.task_id` 生成名称，原有 ALFWorld/WebShop 的指标路径继续有效。
- 固定参数梯度诊断按照现有频率，在第 1、10、20 等 global step 的实际联合更新前重放当前 mini batch。记录 ALFWorld、Search 和 joint 的 GRPO/total 梯度范数、方差、余弦相似度等指标。
- `gradient_metrics.jsonl` 和 `gradient_update_metrics.jsonl` 中的任务标识、K、mini batch 行数及内部 optimizer step 计数必须对应真实采样和更新。分别输出 `training/alfworld/transition_count` 和 `training/search/transition_count`。

## 6. 检索服务与启动脚本

新增文件。

- `verl/trainer/config/ppo_alfworld_search_joint.yaml`，继承 `ppo_trainer`，设置 `env.mixed.tasks.alfworld` 和 `env.mixed.tasks.search`。
- `examples/grpo_trainer/grpo_joint/run_alfworld_search_grpo_joint_qwen2.5_1.5b.sh`，复用 ALFWorld + WebShop joint 启动器的目录组织、参数覆盖、日志和 checkpoint 逻辑，结合 Search 启动器的检索服务生命周期。

启动器沿用 `TRAIN_DATA`、`VAL_DATA`、`SEARCH_URL`、`SEARCH_PORT`、`SEARCH_ASSETS_DIR`、`RETRIEVER_GPUS`、`CUDA_VISIBLE_DEVICES`、`MODEL_PATH`、`OUTPUT_DIR` 等环境变量，并支持 Hydra 覆盖 `env.mixed.tasks.search.env.search.search_url`。

1. 使用现有 Search 启动器的检索探针确认本地默认 `/retrieve` 服务可用。可用时直接复用，端口空闲时利用 `data/searchR1` 下的 E5 模型、FAISS 索引和语料启动服务。显式指定的远程 URL 或 URL 列表由服务提供方管理。
2. 保留 `topk=3` 和 Search 原有请求超时设置，启动失败时输出检索日志并退出训练。
3. 本地检索进程与训练共享 GPU 时，启动阶段的 GPU 显存预留可能影响检索加载。拟将 `GPU_RESERVE_PERCENT` 默认设为 0，允许通过 `RETRIEVER_GPUS` 或已启动的独立服务调整 GPU 布局，再按实际显存启用预留。
4. `--cfg job` 等配置查看命令直接打印 Hydra 配置。正式运行才准备占位数据、创建日志、启动检索服务。退出时清理本脚本启动的 retriever 与本次任务的临时目录。

## 7. Checkpoint 和断点恢复

沿用当前 joint checkpoint 格式中的 `actor/`、`data.pt`、`mixed_state.pt`。其中 `data.pt` 保留根 ALFWorld dataloader 的状态，`mixed_state.pt` 增加 Search 独立 dataloader 的状态，保存其 sampler 随机状态和迭代位置。

- 只有 K 组联合更新全部完成后才保存 checkpoint。两个任务的 `completed_updates` 必须等于 checkpoint 的 global step。
- 恢复时先校验任务顺序、数据文件、训练 batch size、分组大小和相关任务配置，再恢复两套 dataloader。新增配置和状态需要考虑已有 ALFWorld + WebShop checkpoint 的签名兼容性。
- ALFWorld 继续利用现有 reset count 和 `skip()` 恢复环境进度。Search 的问题由 dataloader 驱动，环境每次根据输入问答重新 reset。目前 `SearchEnvironmentManager` 没有 `skip()`，需按照数据驱动环境的语义恢复计数和 dataloader 位置，避免恢复时重放环境 reset 或重复取题。验证多 seed 时同样检查 Search 的 reset/reseed 兼容性。
- 支持 `RESUME_CKPT=.../global_step_N`，验证恢复后的首个 global step、下一批 Search 题目和训练计数。

### 7.1 常规与临时 checkpoint 的保存和清理

保存条件使用两个独立的频率 `save_freq=60` 和 `temp_save_freq=10`。现有 `_fit_joint()` 已经按取模判断保存时机，末步或常规保存到期时优先保存常规 checkpoint，其余临时保存到期时生成临时 checkpoint。

| global step | 保存类型 | 保存成功后保留的 checkpoint 步数 |
| --- | --- | --- |
| 10 | 临时 | 10 |
| 20 | 临时 | 20 |
| 30 | 临时 | 30 |
| 40 | 临时 | 40 |
| 50 | 临时 | 50 |
| 60 | 常规 | 60 |
| 70 | 临时 | 60、70 |
| 80 | 临时 | 60、80 |
| 120 | 常规 | 60、120 |

- 每次成功保存新临时 checkpoint 后，删除上一份临时 checkpoint 的完整 `global_step_N` 目录。每次成功保存常规 checkpoint 后，删除当前临时 checkpoint。长期保留最近 5 份常规 actor checkpoint，并额外保留至多 1 份临时 checkpoint。
- 沿用 `temporary_checkpoint_step.txt` 标记临时步数，`latest_checkpointed_iteration.txt` 指向最新完整 checkpoint。临时保存使用 `is_temporary=True`，避免占用 FSDP checkpoint manager 的常规保留名额。重启后通过 marker 区分临时与常规 checkpoint。
- 现有 `_save_checkpoint()` 在写入新 checkpoint 前会调用 `_cleanup_temporary_checkpoint()`，保存中途失败可能丢失最近的恢复点。实现时调整保存和清理顺序，在新 checkpoint 的 actor、`data.pt`、`mixed_state.pt` 写入成功后，再完成 marker、latest 指针更新和旧临时目录清理；处理中断留下的目录时，确保常规保留列表和自动恢复仍能识别最近的完整 checkpoint。
- 扩展 `tests/trainer/ppo/test_temporary_checkpoint.py` 和 joint 训练的保存调度测试，覆盖一个常规间隔内连续 5 次临时保存、60 步两种频率同时到期、最终步保存、从临时 checkpoint 恢复、达到常规保留上限以及临时保存中途失败。

## 8. 实施与验收顺序

1. 配置和独立数据加载。增加 ALFWorld + Search YAML，使用小规模本地问答数据检查 task config、两套 batch、不同 group size 和输入字段。
2. 联合更新与指标。接通任务级 loss 参数、验证生成设置和动态任务名，确认两个 rollout 都在 optimizer 更新前完成，每个联合 mini batch 包含两个任务，固定参数梯度诊断使用同一组 loss。
3. Checkpoint。使用 CPU 模拟训练，比较连续训练与中断恢复后的 Search 数据顺序、global step、任务计数和 optimizer/scheduler 调用次数。
4. 启动器。检查 `bash -n`、`--cfg job`、Hydra 参数覆盖、检索服务复用和退出清理，确认预览配置不需要 GPU 或启动检索。
5. 回归测试。扩展现有 `tests/trainer/ppo/test_mixed_env_training.py`、`test_joint_update.py`、`test_gradient_diagnostics.py` 和 `test_mixed_launchers.py`，覆盖 Search 独立 dataloader、两任务不同参数及指标名称，运行 ALFWorld + WebShop 的现有测试。
6. 真实环境冒烟运行。使用两张 GPU 和小规模 Search 题集、验证集，执行至少一个联合 global step，再保存和恢复 checkpoint。检查 ALFWorld 实际交互、Search 实际检索和判分、两任务 GRPO loss、joint 梯度和 SwanLab/JSONL 输出。最后按默认 batch 参数验证吞吐与峰值显存，必要时调整 shared vLLM 显存占用或检索 GPU 布局。

实现后可从仓库根目录运行以下命令。

```bash
launcher=examples/grpo_trainer/grpo_joint/run_alfworld_search_grpo_joint_qwen2.5_1.5b.sh
bash "$launcher" --cfg job
CUDA_VISIBLE_DEVICES=0,1 bash "$launcher"
```

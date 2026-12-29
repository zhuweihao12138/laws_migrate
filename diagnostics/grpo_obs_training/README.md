# 200 step GRPO / GRPO+obs 训练诊断

这个目录只增加观察和保存功能。`build_trainer` 注入继承类，真正的训练仍执行原来的 `RayPPOTrainer.fit()`、Worker `update_actor()` 和 Actor `update_policy()`。不复制训练算法，不改原脚本、原配置默认值或已有指标。

## 运行

在仓库根目录、原有训练环境中运行。默认关闭诊断；只有 `--diagnostics` 才启用新增 Worker、Trainer、评分和保存。默认依次运行两组，各 200 step，ALFWorld / WebShop 交替，每任务 100 次。

推荐使用[启动脚本](../../examples/grpo_trainer/run_grpo_obs_training_diagnosis.sh)。脚本已加上 `--diagnostics`，默认使用物理 GPU **6、7**，也可直接修改脚本中的 `GPUS`。已有 `GPUS` 或 `CUDA_VISIBLE_DEVICES` 设置会覆盖默认值，命令行 `--gpus` 优先级最高。

```bash
# Run in the existing training environment; first check the resolved configuration.
bash examples/grpo_trainer/run_grpo_obs_training_diagnosis.sh --dry-run

# Small integration check, then verify its retained window before full training.
bash examples/grpo_trainer/run_grpo_obs_training_diagnosis.sh --smoke-profile \
  --output-dir outputs/grpo_obs_training_diagnosis/smoke
python -m diagnostics.grpo_obs_training.replay \
  outputs/grpo_obs_training_diagnosis/smoke/grpo_obs --gpus 6,7

# Sequential GRPO and GRPO+obs, 200 steps each, with SwanLab logging.
bash examples/grpo_trainer/run_grpo_obs_training_diagnosis.sh \
  --output-dir outputs/grpo_obs_training_diagnosis/pair_001

# Choose a different physical GPU pair, or resume the same experiment.
GPUS=2,3 bash examples/grpo_trainer/run_grpo_obs_training_diagnosis.sh \
  --output-dir outputs/grpo_obs_training_diagnosis/pair_002
bash examples/grpo_trainer/run_grpo_obs_training_diagnosis.sh --resume \
  --output-dir outputs/grpo_obs_training_diagnosis/pair_001
```

脚本使用当前环境的 `python3`；也可用 `PYTHON=/path/to/python` 指定已有训练环境的解释器。不指定 `--output-dir` 时自动用当前北京时间命名实验目录。下面是直接调用 Python 入口的等价方式：

```bash
python -m diagnostics.grpo_obs_training.run --diagnostics --preflight
python -m diagnostics.grpo_obs_training.run --diagnostics --dry-run

# First run a small real integration check; this is not the scientific experiment.
python -m diagnostics.grpo_obs_training.run --diagnostics --smoke-profile \
  --output-dir outputs/grpo_obs_training_diagnosis/smoke

# Use the existing SwanLab credentials or SWANLAB_API_KEY in the environment.
python -m diagnostics.grpo_obs_training.run --diagnostics \
  --output-dir outputs/grpo_obs_training_diagnosis/pair_001
```

自动选空闲双卡；也可加 `--gpus 2,3`。配置继承 `ppo_alfworld_webshop_mixed`，只覆盖 [config.yaml](config.yaml) 中的实验设置。采样规模、学习率、mini/micro batch、KL 和 entropy 沿用原配置。GRPO 使用原 action-only 路径；GRPO+obs 使用普通 observation CE，系数 1，PAW 和额外加权关闭。

单独运行和恢复：

```bash
python -m diagnostics.grpo_obs_training.run --mode grpo --diagnostics \
  --output-dir outputs/grpo_obs_training_diagnosis/pair_001
python -m diagnostics.grpo_obs_training.run --mode grpo_obs --diagnostics \
  --reference-run outputs/grpo_obs_training_diagnosis/pair_001/grpo \
  --output-dir outputs/grpo_obs_training_diagnosis/pair_001
python -m diagnostics.grpo_obs_training.run --diagnostics --resume \
  --output-dir outputs/grpo_obs_training_diagnosis/pair_001
```

恢复要求配置一致。完成的组会跳过；未完成的组从原 checkpoint 恢复。已有 SwanLab run ID 会复用。新指标按 checkpoint 回退，避免把中断后留下的记录混入重跑结果。

关闭诊断时直接选择原 Trainer/Worker，不运行新增评分、梯度检查、轨迹保存或窗口保存。独立入口仍有自己的配置清单、训练日志、checkpoint 和 SwanLab run。原训练入口完全不受影响。

开启诊断时，每个训练 step 开始采集前打印一次当前 step 和任务；测试也在每个任务开始采集时提示一次，不逐条打印 `collect/step`。原训练进度条和完整轨迹记录继续保留。

## 降低内存占用

启动脚本开头提供三个环境 worker 参数，默认保持原配置。`envs_per_worker` 是**一个 worker 承载多少个环境**，调大才会减少 Ray worker 进程数，降低 CPU 内存中的重复加载和进程开销。它不会减少每次训练的目标数或每个目标的轨迹数，但同一 worker 内的环境依次执行，采集或验证可能变慢。

| 脚本变量 | 原默认值 | 可先尝试 | 控制范围 |
|---|---:|---:|---|
| `ALFWORLD_ENVS_PER_WORKER` | 1 | 4 | ALFWorld 训练环境 |
| `ALFWORLD_VAL_ENVS_PER_WORKER` | 2 | 8 | ALFWorld 验证环境 |
| `WEBSHOP_ENVS_PER_WORKER` | 8 | 16 | WebShop 训练和验证环境 |

可直接修改脚本，或这样运行：

```bash
ALFWORLD_ENVS_PER_WORKER=4 \
ALFWORLD_VAL_ENVS_PER_WORKER=8 \
WEBSHOP_ENVS_PER_WORKER=16 \
bash examples/grpo_trainer/run_grpo_obs_training_diagnosis.sh \
  --output-dir outputs/grpo_obs_training_diagnosis/pair_less_ram
```

按默认 16 个训练目标、每目标 8 条轨迹、每任务 128 个并行验证环境计算，这会将四个环境池的 Ray worker 总数从 **224 降到 64**，环境实例总数保持不变。因此节省的是部分内存，实际节省量需看运行情况。如果只想先降低验证占用，可仅把 `ALFWORLD_VAL_ENVS_PER_WORKER` 改为 8。

`ray_init.num_cpus` 和 `resources_per_worker.num_cpus` 是 CPU 调度配额，调小不能直接限制内存。`data.dataloader_num_workers` 当前已经是 0。两组训练需使用相同的 worker 设置，并在开始这对实验前确定，避免第二组与参考组配置不同。

如果不足的是 **GPU 显存**，需要调整 micro batch。比如将 ALFWorld 训练和 log-prob 的 micro batch 从 32 降到 16：

```bash
bash examples/grpo_trainer/run_grpo_obs_training_diagnosis.sh \
  --output-dir outputs/grpo_obs_training_diagnosis/pair_less_vram \
  env.mixed.tasks.alfworld.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
  env.mixed.tasks.alfworld.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
  env.mixed.tasks.alfworld.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16
```

micro batch 必须能整除每卡 mini batch；这里 ALFWorld 的每卡 mini batch 为 128，16 满足要求。micro batch 会改变原训练的分批计算方式，可能有数值差异，两组要一致。`actor_rollout_ref.rollout.gpu_memory_utilization` 只调整推理引擎的显存预算，不能用来降低训练反传的激活峰值。

## 新增指标

全部使用 `train/<当前任务>/obs_diag/` 前缀。原成功率、loss、总梯度范数、学习率、轨迹长度及 Adam 更新次数等名称和计算方式不变。

| 后缀 | 含义 | 频率 |
|---|---|---|
| `nonzero_advantage_ratio` | 有非零优势的 action token 占比 | 每 step |
| `grpo_grad_norm` | 纯 GRPO 梯度范数 | 每任务第 1、10、20…100 次 |
| `obs_ce_grad_norm` | 原始 obs CE 梯度范数，只在 obs 组计算 | 同上 |
| `obs_to_grpo_norm_ratio` / `grpo_obs_cosine` | obs 是否更强、方向是否冲突 | 同上 |
| `sampled_update_norm` | 第一个真实 minibatch 的实际参数移动长度 | 同上 |
| `clip_factor_mean` / `clip_factor_min` | 本次所有实际 minibatch 的平均/最强裁剪系数 | 每 step |
| `probe/<被测任务>/action_nll` | 固定成功动作的训练后 NLL | 每 step |
| `probe/<被测任务>/delta_action_nll` | 训练后减训练前 NLL；正数表示变差 | 每 step |
| `action_parse_failure_ratio` | 缺失、空白或多个 action 标签的比例 | 每 step |
| `stalled_transition_ratio` | 重复上一步 action，且本步 observation 不变的比例 | 每 step |
| `max_steps_ratio` | 因达到环境上限结束的 episode 比例 | 每 step |

梯度检查复用原 loss hook 和真实 micro batch 累积过程。多卡先汇总平方和与点积；GRPO 为零或非有限时，比值和余弦不会上传伪造的 0，本地写 `null` 和原因。检查后恢复参数、Adam、scheduler、模型模式和全部随机数，再进行原更新。额外评分使用温度 1，不训练。

两组共用健康 GRPO280 的成功轨迹，每任务 64 条有效交互步，原始 token 和 action mask 一起冻结。先过滤补齐行和无有效 action 的行，再轮流从各 episode 选取。两组都评分，才能看出加入 obs 后是否有额外恶化。每个训练目标都检查与 probe 不重叠；两组实际训练目标顺序和各次测试目标 ID 必须一致，否则停止实验。

测试沿用第 19/20、39/40…199/200 step，目标和评估种子固定。评估不消耗训练随机数。NLL 只用于寻找线索，最终表现仍看真实测试成功率。

## 本地记录

```text
outputs/grpo_obs_training_diagnosis/<id>/
  shared/probes/                      # The same frozen 64 rows per task
  shared/evaluation_targets.json
  shared/training_goals/
  grpo/                              # Separate from grpo_obs
    resolved_config.yaml
    run_manifest.json                # Source/config hashes and Git revision
    train.log
    swanlog/
    checkpoints/                     # Original rotation: every 20, latest 5
    observation_diagnostics/
      swanlab.json                   # Run ID and link
      updates/step_000001.json        # Values, rank order, mini/micro layout
      probe_scores/step_000001.json   # Before/after, aggregate and per row
      train/<task>/                  # All episode summaries, at most 4 full episodes
      eval/<task>/                   # All target summaries, at most 4 full episodes
      evaluation/                    # Original success rates for both tasks
  grpo_obs/
    checkpoints/                     # Same production checkpoint policy as grpo
    observation_diagnostics/
      initial/                       # Original model reference, Adam/schedule/RNG
      rolling/                       # Only the latest 20 full batches
      window_state.json
      window/                        # First sustained gap, kept separately
        manifest.json
        checkpoints/global_step_*/
        step_000001/batch.pkl
        step_000001/driver_state.pt
        step_000001/rank_0.pt
        step_000001/rank_1.pt
  analysis/
    onset_timeline.csv
    report.md
    replay_step_*.json
```

完整 episode 优先保留 2 条成功和 2 条失败，不足时补其他，最多 4 条。轨迹含目标和 episode ID、observation、完整回复、action、下一 observation、奖励、成功和结束原因。按 episode/交互步去重后再统计，避免补齐复制行改变结果。

只有 obs 组滚动保存完整训练批次：真实 token、mask、冻结优势、old/ref log-prob、平衡后的行顺序、mini/micro 划分和各卡随机数。不保存全量 logits 或完整梯度。

每到 20 的倍数，比较两组同一任务的原测试成功率。obs 组低至少 10 个百分点时，暂存此前 20 step 和两端状态；下一次同一任务仍满足条件，就固定保留。未持续就释放候选，继续滚动。结束时尚未确认的候选保留并标明。step 0 引用原初始权重，只另存初始化状态。窗口使用独立目录及硬链接/复制，普通 checkpoint 轮转不会删除它。全程不会永久保留所有 checkpoint 或所有批次。更换候选时，旧候选只临时保留到当前 checkpoint 完成，避免中断恢复丢失旧窗口。

**本地会保留 checkpoint，保存位置如下。**

| 内容 | 相对实验目录的位置 | 保留方式 |
|---|---|---|
| GRPO 的普通 checkpoint | `grpo/checkpoints/global_step_<step>/` | 每 20 step 保存，沿用最近 5 份模型/优化器的轮转设置 |
| GRPO+obs 的普通 checkpoint | `grpo_obs/checkpoints/global_step_<step>/` | 同上 |
| 首次持续差距窗口的前后状态 | `grpo_obs/observation_diagnostics/window/checkpoints/global_step_<step>/` | 额外固定保留两端，用于重放；step 0 引用原初始模型 |

普通 checkpoint 包括模型分片、Adam 状态、scheduler、随机数，以及数据加载器和混合任务进度，可用于断点恢复。最近 5 份指完整模型/优化器状态；原框架可能仍留下更早 step 的少量进度文件。

这些文件已经放在各自的 `checkpoints` 目录中。没有使用仓库根目录的公共 `checkpoints/`，是为了让诊断实验与原训练、两组之间和不同实验编号之间保持独立。窗口的两份 checkpoint 单独放在诊断目录中，是为了在普通旧 checkpoint 被轮转删除后，仍能重放首次差距前后的训练。相同文件优先用硬链接保留，支持硬链接时不会重复占用一份模型文件的空间。

## 分析与重放

```bash
python -m diagnostics.grpo_obs_training.analysis outputs/grpo_obs_training_diagnosis/pair_001
python -m diagnostics.grpo_obs_training.replay \
  outputs/grpo_obs_training_diagnosis/pair_001/grpo_obs --step 21
```

`--step` 必须在保留窗口内，省略时选窗口第一步。重放不重采样，不重算优势，使用原模型、Adam、scheduler、各卡随机数和完整批次。先重放整个窗口，逐步核对原固定动作 NLL（默认绝对误差不超过 `1e-6`），并核对窗口终点各卡的参数、Adam 和 scheduler 校验值。不一致就停止，不输出因果比较。核对通过后，从目标更新前的同一状态做：

1. 对第一个真实 minibatch 分别做 CE=0 和 CE=1 的独立原 Adam 更新；KL 和 entropy 保持原设置。
2. 保存这两次真实 Adam 参数改变量，再独立把两者长度调整到 CE=0 的长度，比较两任务固定动作 NLL。

每个分支恢复相同模型与 Adam；等长度比较只研究参数变化的方向和长度，不能解释为继续训练的替代优化器。复用已有一步干预接口，不另写损失或 Adam 算法。

先看首次成功率差距，再看此前的 NLL、梯度、裁剪与参数移动，最后回查失败轨迹：

| 先出现的现象 | 优先检查 |
|---|---|
| GRPO 信号减少，obs 仍有梯度，随后动作 NLL 升高 | obs 偏移缺少 action 信号纠正 |
| 一项任务训练后，另一项 NLL 反复升高 | 跨任务干扰是否比正常 GRPO 更强 |
| 本任务训练也使本任务动作 NLL 升高 | obs 与动作学习是否冲突 |
| 移动长度或裁剪先异常 | 更新量是否放大损害 |
| 成功率先降，轨迹和 Adam 次数随后增加 | 失败后的额外训练是否继续放大问题 |
| 格式错误或停滞先增加 | 查看具体失败动作与 observation |

曲线只定位线索，配对重放验证局部作用。不能仅凭曲线认定 Adam 历史状态是根因。两组各一个种子，结论仅限定于这对运行。

## 验证

```bash
mkdir -p outputs/grpo_obs_training_diagnosis/implementation_checks/tmp
OMP_NUM_THREADS=1 TMPDIR="$PWD/outputs/grpo_obs_training_diagnosis/implementation_checks/tmp" \
python -m pytest tests/diagnostics/test_grpo_obs_training.py -q \
  --basetemp=outputs/grpo_obs_training_diagnosis/implementation_checks/pytest
```

测试使用原 Actor loss 与真实 CPU Adam，核对诊断开关、原指标、参数/Adam/RNG 不变、零梯度、真实 fit 交替、episode 去重和窗口轮转/恢复。正式训练前还要通过双卡短流程及保存批次重放；未通过时不把单元测试当作完整训练验收。

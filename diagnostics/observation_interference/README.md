# Observation 持续学习失败机制：怎么运行、怎么看结果

这个目录实现实验 2（四类梯度）和实验 3（独立一步干预）。不重新训练实验 1，不重新确认你已经提供的成功率现象，不进行完整训练或调参。实验原理、每个实验到底执行多少更新，见 [EXPERIMENTS.md](EXPERIMENTS.md)。

## 1. 运行环境和入口

从仓库根目录运行，使用原混合训练的 Python 环境；例如当前机器上的 `paw310`。WebShop 环境 worker 继续使用混合配置中的 `verl-agent-webshop` conda 环境。需要原训练所需的模型、ALFWorld/WebShop 数据、placeholder parquet 和依赖。诊断额外需要 matplotlib 画图。

```bash
conda activate paw310
bash examples/grpo_trainer/run_observation_interference.sh all --dry-run
bash examples/grpo_trainer/run_observation_interference.sh preflight
```

`--dry-run` 打印将执行的模型、采样数量、更新数量和输出位置，不初始化 GPU/Ray，也不创建输出文件。`preflight` 记录模型文件、Python 依赖、placeholder 数据和 NVIDIA 驱动检查；未满足条件时返回非零状态。环境实际启动由 smoke 检查。

Python 入口在没有显式 GPU 参数或 `CUDA_VISIBLE_DEVICES` 时，从没有计算进程、显存占用≤1 GiB、利用率≤5% 的 GPU 中选两张，优先相同型号、剩余显存较多的组合；下方 shell 入口则默认指定 `0,1`。启动前加本诊断进程的协作锁并重新检查。此锁只能协调本工具的进程，不能阻止其他程序抢卡。物理 GPU 到逻辑 GPU 的对应关系保存在日志和 `gpu_selection.json` 中。

按仓库 `CLAUDE.md` 的文件要求，GPU 协作锁、Ray session、临时文件与运行时缓存均放在工作区 `tmp/` 内。Ray 使用独立本地实例，object store 的临时映射文件也放在工作区；退出时关闭本实例并清理其 session 和本次临时缓存。终端日志保留在结果目录。GPU 锁文件保持为空，关闭文件句柄即释放锁。

手动指定方式：

入口 `examples/grpo_trainer/run_observation_interference.sh` 中的 `GPUS=${GPUS:-0,1}` 设置默认使用的两张物理 GPU，可直接修改。优先级为命令行 `--gpus` > 环境变量 `GPUS` > 脚本默认值；此入口默认显式指定 GPU，不走自动选择。

```bash
bash examples/grpo_trainer/run_observation_interference.sh smoke --gpus 0,3
GPUS=0,3 bash examples/grpo_trainer/run_observation_interference.sh smoke
# To use another interpreter: PYTHON=/path/to/python bash ...
```

不固定用 6、7。现有 checkpoint 是 world_size=2，因此这套实现要求两张 GPU。显存要求取决于原训练的 FSDP/vLLM 分配；CPU 内存还需要容纳一份模型/Adam 快照和当前四个梯度分片。

## 2. 先进行短流程检查

```bash
bash examples/grpo_trainer/run_observation_interference.sh smoke
```

依次加载 initial、GRPO280、OBS280；每任务 2 个目标×8 条轨迹、最多 2 步、1 个采样重复；每次只更新全局 mini=16、每卡 micro=4；执行四类梯度和一步分支。输出默认在 `outputs/observation_interference/main_smoke/`。这是加载、采集、更新、恢复与产出文件的集成检查，**不能作为正式科研结果**，目标太少时也可能没有成功轨迹或非零 GRPO 梯度。

交互终端使用原地更新的单行进度条，显示已完成/总结果单元、运行时长和当前阶段、模型或 microbatch 行数，不再逐行刷屏或每 15 秒打印心跳。结果单元指采集批次、梯度 layout 结果和干预分支；断点续跑时计入已有完整结果，单元数量比例不代表剩余时间比例。初始化等没有内部计数的操作只显示阶段名称，不虚构进度。详细的阶段开始/结束、microbatch 和 Ray 输出仍写入 `logs/<stage>_<time>.log`，终端启动时显示日志位置，失败时显示 traceback。重定向到文件等非交互运行不输出动态进度条，只输出日志位置及最终状态。`preflight` 和 `--dry-run` 保留检查和配置详情。旧配置中的 `heartbeat_seconds` 为保持断点配置兼容而保留，不再触发定时输出。

已有 smoke 缓存时，可以单独检查某一阶段，例如：

```bash
bash examples/grpo_trainer/run_observation_interference.sh interventions \
  --smoke-profile --models grpo280 --resume \
  --output-dir outputs/observation_interference/main_smoke
```

这里 `--smoke-profile` 保持短流程的采样/mini/micro 配置身份。报告会显示已完成与预计单元数，不会把只跑部分阶段的结果标成完整实验。

## 3. 正式运行

先检查 [config.yaml](config.yaml) 中模型位置；默认使用本仓库已有的三个模型：

| 别名 | 来源 | 用途 |
|---|---|---|
| initial | Qwen2.5-1.5B-Instruct | 初始参照，Adam 尚无历史 |
| grpo280 | action-only 混合训练 step 280 actor | 健康训练状态与共享成功轨迹来源 |
| obs280 | observation CE 混合训练 step 280 actor | 失败训练状态 |

```bash
bash examples/grpo_trainer/run_observation_interference.sh all
```

默认顺序：收集全部模型的数据 → 建立健康成功轨迹 probe → 按模型执行四类梯度与一步干预 → CSV、PNG、中文报告。

如果采集中途因 Ray worker 退出而失败，保留原输出目录，用以下命令继续：

```bash
conda activate paw310
bash examples/grpo_trainer/run_observation_interference.sh all --gpus 0,1 --resume
```

`--resume` 跳过已有 `.pkl` 和 `.complete.json` 的采集批次，重做未完成的批次，再继续分析与报告；不需要删除结果或重新训练。诊断中的 ALFWorld 环境每个 worker 至少承载一组轨迹（默认 8 条），默认每批 128 条轨迹使用 16 个环境 actor，以减少进程启动和主机内存压力；每条环境仍使用原来的 seed 和游戏迭代器。此运行时分组不修改实验配置身份，支持继续已有采集。

默认总量：3 模型×2 任务×（5 个计算批次+1 个独立 probe）×16 目标×8 轨迹=4608 条 episode；60 次独立 Adam 更新，另有最多 60 次相同参数移动长度的诊断位移。采集和梯度阶段没有 optimizer 更新；一步分支都恢复到各自 checkpoint，不接续训练、不保存新 checkpoint。

计算批次数可在 `examples/grpo_trainer/run_observation_interference.sh` 中的 `REPLICATES=${REPLICATES:-5}` 设置，默认 5，必须至少为 1。它同时控制梯度和干预的采样重复次数，每个模型、每种任务仍额外采集一批 probe。也可以通过环境变量或命令行临时指定（命令行 `--replicates` 优先于脚本默认值和环境变量）：

```bash
REPLICATES=3 bash examples/grpo_trainer/run_observation_interference.sh all \
  --gpus 0,1 --output-dir outputs/observation_interference/repeats3
# Equivalent explicit override:
bash examples/grpo_trainer/run_observation_interference.sh all --replicates 3 \
  --gpus 0,1 --output-dir outputs/observation_interference/repeats3
```

后续分阶段运行和 `--resume` 必须保持同一批次数；修改批次数时使用新输出目录。`smoke` 和 `--smoke-profile` 仍固定使用 1 个计算批次。

可以分阶段执行：

```bash
bash examples/grpo_trainer/run_observation_interference.sh collect
bash examples/grpo_trainer/run_observation_interference.sh gradients --resume
bash examples/grpo_trainer/run_observation_interference.sh interventions --resume
bash examples/grpo_trainer/run_observation_interference.sh report
```

`gradients`、`interventions` 只读取缓存，不启动环境或 vLLM 引擎，只初始化 FSDP actor/reference worker。`report` 只用 CPU，不加载训练模型、Ray 或环境。

断点继续：

```bash
bash examples/grpo_trainer/run_observation_interference.sh all --resume
```

收集按完整批次、梯度按模型/重复/layout、干预按模型/重复/分支原子写入。只跳过已完成单元。更改采样数、种子或模型配置时必须换输出目录，禁止混用结果。分阶段运行用相同 `--config`、`--output-dir`、`--replicates`、`--seed`。

干预分析中，同一模型的计算批次不同，但更新前的 checkpoint 状态和固定 probe 相同，因此每次模型运行只计算一次基线评分，后续重复复用评分结果。日志中的 `baseline/compute` 和 `baseline/reuse` 分别表示计算和复用；每个干预后的评分仍独立执行。缓存只保留一份评分结果字典，不缓存 probe 张量或模型副本，不增加 GPU 数量或 micro batch。各重复仍保存原格式的 `baseline_XXX.json`，各分支仍保存 `before`/`after`。

`--resume` 会直接跳过八个干预分支均已完成的重复；部分完成的重复只补做缺失分支，不覆盖已完成干预文件。基线不从旧文件读取，每次重启会为仍需执行干预的模型重新计算一次，不跨模型共享。完整新实验最多减少 48 次 probe 评分调用（约占 540 次的 9%，不代表总耗时一定减少 9%）。已启动的 Ray worker 不会自动加载代码修改，需要在受控重启后使用原命令加 `--resume` 才会启用。

```bash
# Missing shared probes are reported explicitly when running a subset.
bash examples/grpo_trainer/run_observation_interference.sh all \
  --models grpo280 --replicates 1 --output-dir outputs/observation_interference/check_grpo
```

支持 `--models initial,grpo280,obs280`、`--replicates`、`--seed`、`--gpus`、`--config`、`--output-dir`、`--resume`、`--dry-run`。正式报告中的 5 个重复是不同 rollout 样本，**不是 5 个训练随机种子**。

## 4. 输出文件

默认目录 `outputs/observation_interference/main/`：

```text
manifest.json                        配置身份；避免断点结果混用
resolved_config.yaml                 实际诊断配置
preflight.json                       preflight 命令检查结果
gpu_selection.json                   实际 GPU
logs/                                详细运行日志（终端仅显示简洁进度）
batches/<model>/<task>/
  compute_000.pkl ... compute_004.pkl 完整采样批次：固定 token、优势、old/ref LP、mask
  probe.pkl                          独立目标的 grouped probe
  *.complete.json                    本批完成标记、种子、实际任务 ID
  selection.json                     训练/独立 probe 任务 ID 与无交集检查
trajectories/<model>/<task>/*.jsonl    回复、当前/下一 observation、奖励、真实成功标记等
common_probe/
  alfworld.pkl, webshop.pkl           健康 GRPO280 的成功 episode 的 step rows
  alfworld.jsonl, webshop.jsonl       可读样本与 action 解析失败原因
  manifest.json                      缺失原因、有效行数、padding 行数
parts/<model>/
  baseline_state.json                原始 LR、Adam state 条目数、参数 dtype、scheduler
  training_config.json               复用的实际训练配置
  selection_*_<task>_<layout>.json    真正使用的 minibatch 索引、uid、traj_uid
  gradients_*_<layout>.json           每个重复的梯度 loss、norm、cosine、恢复检查
  baseline_*.json                    每个重复的一步前 probe 分数
  intervention_*.json                一步前/后分数、更新量、恢复检查、无效原因
tables/
  gradient_norms.csv
  gradient_cosines.csv
  intervention_scores.csv
  observation_effects.csv
  update_checks.csv
  probe_examples.jsonl               每条 probe step 的 action NLL 变化
figures/<model>/*.png                 可直接用于分析的独立 PNG
summary.json                         均值、范围、负值比例、有效重复数
report.md                            自动生成的中文阅读报告
```

`pkl` 是当前仓库 DataProto 格式，请只加载本地可信实验文件。不会把所有完整模型梯度存到磁盘；当前分片留在 worker CPU 内存里，独立运行干预阶段会从 token 缓存重新计算。

## 5. 看结果的顺序

先打开 `report.md`，再按下面的顺序检查原始表：

1. **先排除实验无效。** `update_checks.csv` 中 native 分支必须 attempts=1、updates=1；`restore_before_restored`、`restore_after_restored` 为 True；参数恢复误差为 0，optimizer、scheduler、RNG、mode/config 检查都通过。equal_norm 的 realized_norm 与 requested_norm 相对误差≤1%。失败单元不进入汇总。
2. **看四类梯度。** `gradient_cosines.csv` 的 `layer=all` 看全模型方向；`layer_00...` 看冲突是否集中在某些层，`non_transformer` 是其余参数。正值表示下降方向相近，负值表示冲突。先看同任务 GRPO/CE，再看 CE 与另一任务 GRPO。`native` 保留原 mini/micro；`equal64` 把两任务都设为 mini=64、micro=8，避免把 batch 聚合差异误当成任务差异。
3. **看相对更新量。** `gradient_norms.csv` 对比同任务 obs_ce 与 grpo 的 `norm_left`；再看 native 的 preclip_grad_norm、clip_factor、delta_norm。CE loss 的数值大小不能直接代替梯度大小。
4. **看 observation 是否造成额外损害。** `observation_effects.csv` 的 `extra_effect=action+obs 后的分数−action-only 后的分数`。例如 source_task=webshop、probe=common_success/alfworld、metric=action_nll，正值表示同一 WebShop 更新中，加入 observation 让 ALFWorld 成功动作的 NLL 更高。这里看的是同 checkpoint、同样本、同 Adam 初始状态的成对差值。
5. **再看方向是否独立有害。** `intervention_scores.csv` 中 mode=equal_norm，对比 webshop-obs_ce 与 webshop-grpo 对 ALFWorld probe 的 delta。四个方向的参数移动长度相同，delta=after−before；NLL 为正表示变差。如果仍然有明显跨任务损害，支持方向冲突；如果损害消失，只能说明更新量/优化器过程可能参与，不能直接归因于 Adam 的某一项。

probe 有两种：`own` 是各模型自己生成的独立 grouped rollout，可比较冻结优势/old LP 的 GRPO loss 与 CE；`common_success` 是健康 GRPO280 成功 episode 的固定回复，仅比较 NLL，不把它伪装成其他模型的 on-policy GRPO 数据。`reply_nll` 覆盖原 assistant 回复（含 think/模板结束 token），`action_nll` 只覆盖 `<action>...</action>` 内完整 token，均排除 appended observation turn。标记解析失败、不完整 token 边界和无成功轨迹会显示不可用。

公共 probe 为 DP/micro 对齐可能复制几行，这些复制行的 NLL 权重为 0，不改变有效样本权重。均值和范围只描述当前几份采样，不是统计显著性结论。一步 NLL 变化也不能替代实际成功率。

## 6. 修改范围与验证

正常训练只增加一个默认不存在的诊断 loss hook；未启用时仍执行原 loss 和 backward。训练构造抽为 `build_trainer`，原 `TaskRunner` 继续调用它后 `init_workers()`、`fit()`。WebShop 只对诊断显式开放 grouped eval；普通验证仍要求 group_n=1。rollout 的额外字段只由 diagnostic_capture 启用。

CPU 验证：

```bash
mkdir -p tmp/observation_tests
TMPDIR="$PWD/tmp/observation_tests" python -m pytest -q \
  --basetemp="$PWD/tmp/observation_tests/pytest" \
  tests/diagnostics tests/trainer/ppo/test_grpo_action_only.py \
  tests/trainer/ppo/test_observation_rollout.py \
  tests/trainer/ppo/test_task_worker_runtime.py \
  tests/trainer/ppo/test_mixed_env_training.py \
  tests/trainer/ppo/test_paw.py tests/trainer/ppo/test_paw_use_weight.py
```

CPU 测试不会冒充 FSDP/vLLM/真实环境的 GPU 集成验证。实际执行状态见 [VALIDATION.md](VALIDATION.md)。

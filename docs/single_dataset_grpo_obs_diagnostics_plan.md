# 单数据集 GRPO 与 GRPO+OBS 梯度诊断计划

## 训练入口

以 `examples/grpo_trainer/` 为根目录，计划提供四个入口。

| 改造现有 GRPO 脚本 | 新增 GRPO+OBS 脚本 |
| :----------- | :------------- |
| `grpo/run_alfworld_grpo_qwen2.5_1.5b.sh` | `grpo_obs/run_alfworld_grpo_obs_qwen2.5_1.5b.sh` |
| `grpo/run_webshop_grpo_qwen2.5_1.5b.sh` | `grpo_obs/run_webshop_grpo_obs_qwen2.5_1.5b.sh` |

四个入口均使用现有 `verl.trainer.main_ppo`、普通单环境训练循环和该数据集的 parquet 准备流程。OBS 入口复用单任务脚本的启动逻辑，使用独立实验名。参照 `grpo_joint_obs/run_alfworld_webshop_grpo_joint_obs_qwen2.5_1.5b.sh`，传入 `OBSERVATION_LOSS_ENABLED=True`、`OBSERVATION_LOSS_COEFFICIENT=1`、`OBSERVATION_TOKEN_SELECTION_RATIO=1` 三项默认值，映射到现有 `actor_rollout_ref.actor.observation_prediction` 配置。沿用现有 observation mask、token 选择和 CE 计算。普通 GRPO 默认关闭 OBS，四个入口均关闭 PAW。

## 保留的单任务参数

以下是两个现有脚本的基线，也是各自 OBS 脚本的默认值。mini/micro batch 为启动脚本传入值，诊断使用 worker 实际切出的 minibatch。

| 参数 | ALFWorld | WebShop |
| --- | ---: | ---: |
| 训练数据行数 / train batch / 环境组大小 | 16 / 16 / 8 | 16 / 16 / 8 |
| 验证数据行数 / val batch | 128 / 128 | 256 / 128 |
| prompt / response 上限 | 2048 / 512 | 4096 / 512 |
| PPO mini batch / 每 GPU micro batch | 256 / 32 | 64 / 8 |
| rollout / ref 的 log-prob micro batch | 32 / 32 | 16 / 16 |
| 环境步数上限 / 每 worker CPU | 50 / 0.1 | 15 / 0.5 |
| 默认 GPU / epoch 数 | 0,1 / 160 | 4,5 / 200 |

保留原数据路径、组内优势归一化、KL、无效动作惩罚、优化器和保存/验证频率。ALFWorld 保留 `data.dataloader_num_workers=0` 和现有环境并发默认值（训练 1、验证 2）。WebShop 保留自身 dataloader 设置、`envs_per_worker=8`、`FIX_GOAL_SPLIT=True` 及其 conda 环境。

## 单任务可用的新参数

以 `grpo_joint/run_alfworld_webshop_grpo_joint_qwen2.5_1.5b.sh` 为对照，按下表接入四个入口。脚本末尾保留 Hydra 命令行覆盖能力。

| 参数或行为 | 单数据集处理 |
| --- | --- |
| 梯度诊断 | `GRADIENT_DIAGNOSTICS_ENABLED` 与 joint 一致，默认 `True`。传入 `actor_rollout_ref.actor.gradient_diagnostics.enabled` 和 `output_dir=$OUTPUT_DIR`。全局 YAML 的默认开关沿用原值。 |
| 启动与日志 | 支持 `PROJECT_NAME`、`EXPERIMENT_NAME` 覆盖，保留各自默认命名和 console、SwanLab。配置查看支持 `--cfg`、`--help`、`--info`，跳过占卡、数据准备和训练日志初始化。 |
| 资源 | 接入 `GPU_RESERVE_PERCENT`，建议单任务默认 0，显式设置时复用 joint 的预留和释放流程。`VLLM_GPU_MEMORY_UTILIZATION` 默认沿用 0.6，`RAY_NUM_CPUS` 默认 32。WebShop 支持 `WEBSHOP_CONDA_ENV` 覆盖。 |
| 续训 | 接入 `RESUME_CKPT`，复用普通 trainer 的 `resume_mode`、`resume_from_path` 和 `default_local_dir`。使用单任务 checkpoint 格式和已有加载规则，按恢复的 global step 判断诊断时机。 |

## GRADIENT_DIAGNOSTICS_ENABLED 可记录的指标

下表是单数据集拟实现的范围。ALFWorld 和 WebShop 使用相同规则，指标名中的 `<task>` 取本次训练的数据集。启用开关后，第 1 步及每个 10 的倍数步，在真实更新前固定模型参数，使用该步已有的训练 minibatch 测量梯度。

| 指标 | 普通 GRPO | GRPO+OBS | 记录条件与含义 |
| --- | --- | --- | --- |
| 分量 loss 和梯度范数 | `<task>/grpo`、`<task>/total` | 同左，增加 `<task>/obs` | 每个 minibatch 各记一次。`grpo` 是策略项，`obs` 是乘损失系数后的 CE，`total` 是实际反传的完整损失，包含启用的 entropy、KL 和 OBS 项。 |
| 分量汇总 | 可记录 | 可记录 | `grad_diag/K` 是该步实际 minibatch 数。各分量记录 `loss_mean`、`norm_mean`、`norm_max`、`mean_gradient_norm`。最后一项先平均梯度再取范数。 |
| 梯度方差 | 有条件 | 有条件 | 至少两个真实 minibatch 才计算 `variance_trace`。计算 `relative_variance` 还要求平均梯度范数大于阈值。保留实际切批，条件不足时记录空值和原因。 |
| 同任务 GRPO 与 OBS 梯度余弦 | 省略 | 有条件 | 两个分量的范数均有限且大于阈值时，记录每个 minibatch 的余弦，以及有效值的均值和数量。 |
| 同任务 OBS/GRPO 梯度范数比 | 省略 | 有条件 | `<task>/obs_over_grpo` 使用加权 OBS 梯度范数除以 GRPO 梯度范数。分母需大于阈值，两者均须有限。OBS 梯度为零时比值可为 0，此时余弦无定义。 |
| 监督与批次信息 | 行数、动作 token 数 | 同左，增加 OBS 监督 token 数、监督是否有效、OBS 系数 | 每个 minibatch 记录。OBS 监督 token 为 0 时单独标明，便于解释零梯度。 |
| 真实优化器更新 | 可记录 | 可记录 | 开关开启期间，每次真实更新尝试记录 `grad_norm`、`clipped`、`clip_coef`、`successful`、`skipped`。按步汇总成功和跳过次数，裁剪率和系数统计取成功更新。 |
| 跨任务余弦、`joint/total` 梯度及其方差 | 省略 | 省略 | 这些量依赖同一组参数下两个任务的梯度。单次训练只有一个任务，日志中省略对应字段。 |

固定参数诊断写入 `$OUTPUT_DIR/gradient_metrics.jsonl`，真实更新明细写入 `$OUTPUT_DIR/gradient_update_metrics.jsonl`。两类汇总分别使用 `grad_diag/` 和 `grad_update/<task>/` 前缀。关闭开关时跳过诊断重放和这两类文件的写入。GRPO+OBS 入口显式关闭 OBS 时，使用普通 GRPO 一列的规则。

## 训练代码改动顺序

1. **接通单任务诊断。** `verl/trainer/ppo/ray_trainer.py` 的 `fit()` 当前会拒绝所有非 joint 模式的梯度诊断。为普通单任务 GRPO 和 GRPO+OBS 增加入口，保留 mixed round-robin 的原有限制。复用 `diagnostic_due` 和已有 FSDP 支持条件。第 1 步和每 10 步在首次真实 actor 更新前诊断，输入使用已经完成 rollout、mask 和 advantage 计算的训练 batch。
2. **复用真实切批和损失。** 在 `verl/workers/fsdp_workers.py` 和 `verl/workers/actor/dp_actor.py` 复用普通 `update_actor` 的分发、每 rank 批量换算、mini/micro batch 边界和尾批缩放。固定当前参数，逐个真实 minibatch 利用已有 loss hook 和 `optimizer_step=False` 重放。所有 rank 按一致顺序完成归约，再沿原路径执行真实更新。诊断结束或异常时清理梯度及 hook，恢复 RNG、模型模式和 buffer。诊断关闭时直接走原更新路径。
3. **按任务实际可测的量输出。** 在 `verl/utils/gradient_diagnostics.py` 复用梯度分片、点积、`Moments` 与 JSONL 写入。单任务普通 GRPO 记录本任务的 `grpo`（策略项）和 `total`（含实际启用的 entropy/KL 项）。GRPO+OBS 增加 `obs`（乘系数后的 CE）、监督 token 数、同任务 GRPO/OBS 余弦。各分量记录 loss、梯度范数、实际 minibatch 数及可计算的方差。仅一个 minibatch 时方差为空并注明原因；空监督、零范数或非有限值按指标标记有效性。省略跨任务余弦、joint 合成梯度及其他任务字段。
4. **区分诊断与真实更新记录。** 由 driver 向 `$OUTPUT_DIR/gradient_metrics.jsonl` 写每个 minibatch 的明细和每步诊断汇总，并把有效标量交给现有 logger。真实 optimizer step 的成功、跳过、裁剪统计从原更新记录读取，按本任务命名，避免按 rank 重复计数。沿用 joint 的指标含义和 joint 现有输出格式。

## 验收

1. 对四个入口运行 `bash -n` 和 `--cfg job --resolve`，以各数据集原 GRPO 脚本为基线核对 batch、环境、数据路径、worker 数和验证频率。对已有默认值只做核对，包括 `actor.entropy_coeff=0.001`、`rollout.n=1`、`trainer.test_before_interval=False` 和 `trainer.total_training_steps=null`。确认 `rollout.max_model_len=null` 仍按本任务的 prompt 与 response 长度推导，ALFWorld 为 2560，WebShop 为 4608。检查 OBS 三个参数和诊断开关均能覆盖。
2. 扩展 `tests/trainer/ppo/test_gradient_diagnostics.py` 和现有分布式诊断测试。按指标表检查两种模式的输出键。用已知梯度校验范数、方差、同任务余弦和范数比，覆盖零监督、零分母、单个/多个 minibatch 及短尾批。核对真实更新记录条数与优化器尝试次数，检查诊断关闭时的文件行为，并回归原 joint 测试。
3. 以相同初始模型、随机状态和固定 rollout batch 分别运行诊断开/关。比较真实更新次数、loss、更新后的参数、optimizer 和学习率调度状态。将 OBS 入口的 OBS 关闭后，同样与对应普通 GRPO 入口对照。
4. 使用两卡 FSDP 对四个入口做短训练。检查第 1 步指标、普通步骤跳过诊断，以及单任务 checkpoint 恢复后跨第 10 步的日志。产物放在工作区 `outputs/`，记录运行环境与实际通过的检查。

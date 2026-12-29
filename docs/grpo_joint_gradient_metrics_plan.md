# GRPO 与 GRPO+Obs 梯度记录：确定执行方案

目标脚本：

- `examples/grpo_trainer/run_alfworld_webshop_grpo_joint_qwen2.5_1.5b.sh`
- `examples/grpo_trainer/run_alfworld_webshop_grpo_joint_obs_qwen2.5_1.5b.sh`

**确定方案：真实联合更新的范数和裁剪统计每个 global step 记录；固定参数检测由 `actor_rollout_ref.actor.gradient_diagnostics.enabled` 开关控制，默认关闭。启用后，在 global step=1、10、20、30……的正常更新开始前，使用原本划分的全部 mini batch 检测，期间不裁剪、不更新参数；结束后清零梯度、恢复状态，再正常训练。检测只统计全模型 all；joint 记录 total 和 GRPO，各任务保留 total、GRPO、Obs。K 和 batch 大小由训练实际结果决定，不额外抽样。**

联合范数修复、每步真实裁剪统计和固定参数检测均已接入代码。检测默认关闭；开启后按本方案执行并上报。

## 1. 每个 global step 的真实更新日志

`joint_update_actor()` 先累积 ALFWorld 的半权重梯度，再累积 WebShop 的半权重梯度，最后做一次裁剪和 optimizer 更新。

- 原来的 `joint/webshop/actor/grad_norm` 已改为 **`joint/actor/grad_norm`**，明确它属于联合更新。
- 主字段按每个 global step 内所有真实联合更新的裁剪前范数求算术平均，同时记录 `_min`、`_max`、`_last`、`_count`。
- 这些已有范数继续每个 global step 上报，不增加 backward；下面新增的固定参数检测在 step 1 及每 10 step 执行。

例：一个 global step 内范数依次为 1、3、8，原来循环覆盖后只留下 8。修复后主字段为均值 4，并保留最小值 1、最大值 8、最后值 8 和次数 3。

已补充真实联合更新的裁剪标志、裁剪系数、成功/跳过标志，同样每个 global step 记录，不受检测开关影响。复用原 `_optimizer_step()` 已有范数及有限性判断，只增加标量统计，不增加 forward/backward 或梯度分片复制。

每 step 汇总裁剪比例、裁剪系数均值/最小值、成功次数及跳过次数；每次内部更新的原始标量也保留到明细日志。这些字段均已实现。`pg_clipfrac` 是 PPO 概率比裁剪比例，不能代替梯度裁剪比例。

## 2. 固定参数下定义联合梯度和任务分量

令 k 表示本 global step 原本划分的第 k 对 mini batch，theta_0 为本 step 第一次正常 optimizer 更新前的参数。全部检测都使用同一个 theta_0：

```text
g[A,k] = ALFWorld 第 k 个 mini batch 的梯度，在 theta_0 上计算
g[W,k] = WebShop 第 k 个 mini batch 的梯度，在 theta_0 上计算
j[k]   = 0.5*g[A,k] + 0.5*g[W,k]
```

**j[k] 是两个任务按原训练目标及 0.5/0.5 权重合成的总梯度，是主统计对象。** 检测梯度在统计后丢弃，不交给 optimizer。后续正常训练重新计算梯度并更新参数，第二对及之后的训练梯度不要求与固定参数检测结果相同。

损失分量统一定义为：

```text
g[t,grpo,k]  = gradient(GRPO policy loss)
g[t,obs,k]   = observation_loss_coefficient * gradient(observation CE)
g[t,reg,k]   = gradient(KL penalty - entropy bonus)
g[t,total,k] = g[t,grpo,k] + g[t,obs,k] + g[t,reg,k]
j[k]        = 0.5*g[A,total,k] + 0.5*g[W,total,k]
```

t 为 A 或 W，全部分量都在 theta_0 上计算。joint 记录 total（即 j[k]）和 GRPO（两个任务 GRPO 梯度的等权和）；各任务分别记录 total、grpo、obs。GRPO 专指 policy loss，不混入 KL/entropy；Obs 梯度包含实际配置系数。无 Obs 的基线将 Obs标记为不适用。

联合方差用 `j[1],...,j[K]` 计算：先按原 mini batch 配对及权重合并，再统计固定参数下联合梯度之间的差异。任务自身的方差也保留。联合方差不由两个任务方差直接平均得到，因为它还包含任务梯度的交叉项。

## 3. step 1 及每 10 step 检测的指标与存放位置

检测条件固定为 `gradient_diagnostics.enabled=True` 且 `(global_step == 1 or global_step % 10 == 0)`；恢复训练继续按绝对 global step 判断，不额外检测恢复后的第一个 step。关闭开关或处于非检测 step 时，不做新增的梯度分片复制、分量 backward、方差计算。第 1 节的真实更新标量日志始终每 step 记录。

指标记录到两个位置：

- **SwanLab：**使用原训练的同一个 project/experiment，将本轮检测的汇总指标并入 `step_metrics`，由现有 logger 按对应 global step 上报。字段统一使用 `grad_diag/` 前缀，例如 `grad_diag/joint/total/variance_trace`、`grad_diag/alfworld/grpo/relative_variance`、`grad_diag/joint/grpo/variance_trace`。曲线在 step 1、10、20……出现检测值；非检测 step 不填零、不重复上次结果。
- **本地 JSONL：**`$OUTPUT_DIR/gradient_metrics.jsonl` 保存每个 mini batch 的诊断统计、整轮汇总及元数据，便于复查。只保存统计值，不保存梯度向量。真实训练的每 step 标量明细另写入同目录的 `gradient_update_metrics.jsonl`。

| 统计对象 | 检测内容 |
| --- | --- |
| 固定参数下的 joint total 和 joint grpo | 每对 mini batch 的未裁剪范数、梯度均值的范数、mini batch 范数均值/最大值、方差迹、相对方差、对应 loss 均值 |
| ALFWorld、WebShop 各自的 total | 每个 mini batch 的范数 |
| ALFWorld、WebShop 各自的 grpo/obs/total | 梯度均值的范数、mini batch 范数均值/最大值、方差迹、相对方差、对应 loss 均值 |

每个任务保留 Obs/GRPO 范数比。单任务和联合梯度检测均跳过余弦计算，JSONL 明细保留空的 `cosines` 字典。全部指标只按全模型 all 统计。

## 4. 检测流程：固定参数检测完毕，再正常训练

### 数据和训练设置

- 直接使用 `split_joint_batches()` 产生的全部 `(chunk_A[k], chunk_W[k])`，K 等于这一轮实际联合 mini batch 对数。
- 使用训练实际产生的 mini batch、每卡 micro batch 设置、loss 聚合、mask、优势、PPO epochs、token 选择和 joint 权重。检测不重新划分、去重或抽样。
- 联合训练按数据并行卡数对齐，不再按 micro batch 大小补齐。两个任务的配对数 K 保持原计算方式，各自均分为 K 批；批次长度允许相差一个卡数单位，只在总行数不能均分给各卡时补最少的行。数据太少、无法组成 K 个非空批次时明确报错，不复制出整批重复数据。
- 例如两卡时，384 行 WebShop 数据分为 11 批，得到 5 批 36 行、6 批 34 行，不再补为 11 批 48 行。36 行的全局 micro batch 为 16、16、4 行；每卡为 8、8、2 行，loss 权重分别为 `8/18、8/18、2/18`。34 行同理为全局 `16、16、2` 行。每个任务的总 loss 权重仍为 0.5。
- actor 接受小于配置上限的尾部 micro batch，按 `实际 micro 行数 / 当前实际 mini 行数` 累积 loss。检测和真实更新复用这一路径。JSONL 记录整轮的 `mini_batch_sizes`、每对实际 `chunk_sizes` 和累计 `chunk_offsets`，不能再用“序号×固定批长”计算行位置。
- 每个 k 记录实际全局行数 b_A[k]、b_W[k]、每卡行数、micro 大小、有效监督 token 数和原流程的 padding 信息。
- 保持参数需要梯度的设置和原训练模式。“固定参数”指不执行 optimizer 更新，不是设置 `requires_grad=False` 或关闭 autograd。

### 固定参数检测阶段

1. Driver 在 `split_joint_batches()` 之后、原训练更新循环之前同时判断启用开关与检测周期。仅在开关开启且到达检测 step 时，先遍历全部 K 对原 chunk，调用新增 Worker 诊断入口；这期间不调用原联合训练更新入口，参数始终为 theta_0。
2. 诊断开始前保存 Python、NumPy、CPU/CUDA RNG、模型模式、模型必要 buffer、hook 和 actor 临时状态，确认没有待累积的训练梯度。复用原 Worker 的分发及 task runtime 处理，每卡 mini batch 大小使用实际本地 chunk 长度，micro 大小沿用各任务配置。
3. Obs 组对每个任务原 chunk 分别计算 `grpo`、`obs`、`total`；基线计算 `grpo`、`total`。每个分量使用独立 forward/backward，调用原 `update_policy(..., optimizer_step=False, zero_grad=True, loss_scale=1.0)`，完成原 micro batch 累积及分布式同步后读取梯度，再清零。不同 mini batch 或分量的梯度不直接累积在 `.grad` 中。
4. 复用 `_diagnostic_loss_hook` 选择损失：`grpo` 使用纯 policy loss，`obs_ce` 补乘真实 Obs 系数，`total` 使用原完整 loss。每个 `(task,k)` 的各分量复用相同的前向 RNG 状态，数据、mask 和前向随机性配对一致。检测期间参数、优势、old/ref log-prob、mask、系数均保持不变。
5. 对每对 mini batch，分别按 0.5/0.5 合成两个任务的 GRPO、total 梯度并在线累计其方差。各任务分量的运行均值可用于重建对应联合均值，无需新增 backward 或常驻模型大小的缓冲。
6. 在 finally 中清零诊断梯度，恢复 RNG、模型模式、必要 buffer、hook 和 actor 临时状态，释放全部新增分片缓冲。参数、optimizer、scheduler 均未更新，不需要回滚参数或复制完整 Adam 状态。异常时清理状态并报错，不携带诊断梯度继续训练。

### 检测结束后的正常训练

Driver 完成上述整轮检测后，再进入原 `joint_update_actor()` 循环，重新计算真实训练梯度、裁剪并逐批更新参数。检测结果只用于日志，不复用为 optimizer 输入。

每个 global step 都从正常 `_optimizer_step()` 已有的裁剪前范数计算实际裁剪系数、裁剪比例和跳过次数，不受检测开关或周期影响，不复制训练梯度向量、不计算训练路径方差。裁剪比例为有限梯度更新中发生裁剪的次数/有限梯度更新次数，非有限梯度跳过次数单列。检测本身不执行裁剪，因此这组训练指标与固定参数检测分开命名。

**固定参数检测的 total 也需要额外 backward。** 每个检测 step，Obs 组额外执行 `2任务×K对×3分量=6K` 次任务 mini batch 梯度计算，基线为 `2任务×K对×2分量=4K` 次，每次仍按原 micro batch 累积。原本的正常训练计算之后照常执行。本方案不新增单独计时或耗时日志字段。

## 5. 方差含义、计算和内存

统计范围为 joint grpo、joint total，以及两个任务各自的 grpo、obs、total。每一组使用固定 theta_0 下全部原 mini batch 的梯度向量 x[k]：

```text
mean_gradient = sum(x[k]) / K
variance_trace = sum(L2(x[k] - mean_gradient)^2) / (K - 1)
relative_variance = variance_trace / L2(mean_gradient)^2
```

相对方差表示“梯度波动的平方量，相对于平均梯度方向的平方量有多大”。例如方差迹为 4、平均梯度范数平方为 100，相对方差为 0.04。它有助于区分梯度整体较大与相对波动较大；数值越大表示相对于平均方向的波动越强，不直接表示方法更差。这里分母使用平均梯度向量的范数平方，不是各 mini batch 梯度范数平方的平均。平均梯度接近零时比值标记无效，不用任意极小分母制造巨大数值。

这是**固定参数下，原训练 mini batch 之间的经验梯度方差迹**，不包含检测期间参数更新造成的变化。它仍受原数据分块、batch 大小、轨迹/GRPO 分组相关性和 loss 聚合影响，不直接称为经典 gradient noise scale。

每对 mini batch 等权参与统计，不额外按行数加权；这衡量同一模型对原训练分块的梯度差异，不等于把所有行合成超大 batch 再计算一次梯度。记录 K、b 和 token 数，辅助解释检测点之间的变化。

每个 rank 使用 Welford 流式均值和 M2：FP32 保存本地均值分片，FP64 累计标量。在本地有效 shard 范围内计算平方和、点积，再跨 shard group 求和；按配对的合成梯度计算方差。共享参数去重，排除 flat parameter 存储 padding。

均值只保存两个任务×三个分量的六份本地分片；joint grpo 和 joint total 均值分别由两任务的对应均值组合，M2 分别按合成梯度累计。不保存 K 份梯度，不 all-gather 完整模型梯度。均值放 CPU、按块运算；1.5B 参数、两卡时，六份 FP32 均值约占 CPU 18 GB/rank，另计当前 mini batch 的分量及临时缓冲，不再保存相邻 mini batch 梯度。基线只有四份均值分片。检测结束释放新增缓冲。

K<2 的方差标记 `insufficient_minibatches`。范数比的范数阈值固定为 `1e-12`。无监督分量、非有限值和近零范数分别记录原因，不静默丢弃子批次。

## 6. 后续实现、日志与验收

1. 增加统一布尔开关 `actor_rollout_ref.actor.gradient_diagnostics.enabled`，默认 `False`，两个目标脚本不覆盖这个默认值。其余配置固定为 `interval=10`、`log_first_step=True`、`groups=[all]`、`batch_source=training_minibatches`、`gradient_source=fixed_parameters`；首步指绝对 global step=1。同一个参数取 True 启用、False 关闭。不设置固定 K、probe batch 大小或诊断 micro 大小。
2. 在 `_fit_joint()` 原更新循环之前加入独立的诊断遍历。新增 Worker 固定参数诊断入口，复用原 loss hook 和 `update_policy`，不在正常 optimizer 更新内部执行检测。第 1 节已修复的真实范数日志继续保留。
3. Driver 收集每个检测 step 全部原 mini batch 的诊断明细并汇总，沿用 SwanLab，完整明细写入 `$OUTPUT_DIR/gradient_metrics.jsonl`；每 step 的真实更新标量明细另写 `gradient_update_metrics.jsonl`。正常训练的裁剪统计单独归类。
4. 小模型验证梯度分量及联合权重、已知方差、累积归一化；验证整轮检测前后参数、optimizer、scheduler、RNG 和必要 buffer 不变。验证检测开关前后的后续正常训练结果在数值容差内一致，两卡分片统计与单卡参考结果一致。
5. 冒烟覆盖开关关闭/开启及 step 1、2、9、10、11、20：关闭时始终不检测；开启后在 1、10、20 检测，全部诊断调用完成后才能发生本 step 第一次真实 optimizer 更新。两种开关状态下真实范数、裁剪统计均每 step 记录。检测阶段 optimizer/scheduler 更新次数均为零，正常训练更新次数维持原值。覆盖 K=1、变长 batch、无 Obs、零梯度及非有限梯度；核查 SwanLab 汇总和本地 JSONL 明细的 step 与数值一致。临时产物放工作区并在任务结束清理。

已接入的开关用法如下：

```bash
bash examples/grpo_trainer/run_alfworld_webshop_grpo_joint_obs_qwen2.5_1.5b.sh actor_rollout_ref.actor.gradient_diagnostics.enabled=True
bash examples/grpo_trainer/run_alfworld_webshop_grpo_joint_obs_qwen2.5_1.5b.sh actor_rollout_ref.actor.gradient_diagnostics.enabled=False
```

GRPO 基线脚本使用相同参数。

新增日志命名：

```text
grad_diag/joint/{grpo,total}/{norm_mean,norm_max,mean_gradient_norm,variance_trace,relative_variance,loss_mean}
grad_diag/{alfworld,webshop}/{total,grpo,obs}/{norm_mean,norm_max,mean_gradient_norm,variance_trace,relative_variance,loss_mean}
grad_update/joint/clip_rate
grad_update/joint/clip_coef_mean
grad_update/joint/{successful_updates,skipped_updates}
```

检测日志附 method、seed、global step、mini batch 序号、检测前累计 optimizer 更新数、`gradient_source=fixed_parameters`、K、实际 b_A/b_W、micro 大小、token 数、loss 系数和有效标志。真实更新日志每 step 上报，标记 `gradient_source=training_update`。norm_mean 是子批次范数的平均，mean_gradient_norm 是平均梯度的范数，二者与方差迹分开命名。

比较时展示两任务成功率、固定参数下的 joint total、joint grpo 和各任务分量。横轴提供 global step、累计 optimizer 更新数、累计环境 transition 数，保存最终解析配置，不改变两个脚本已有训练设置。

## 7. 参考内容，不进入本轮执行

- 边更新边收集梯度：会混入参数变化，测的是训练路径波动，本轮不用于方差检测。
- 固定 K/b 的重采样 probe：便于统一测量条件，但不使用原训练分块，本轮不执行。
- 经典 gradient noise scale：简化定义为 `trace(Sigma)/L2(G)^2`，还需明确采样分布与样本独立性；原训练分块的经验方差不直接替代它。参考[原始论文](https://arxiv.org/html/1812.06162v1)。本轮不输出经典 GNS。
- Attention/MLP、逐层统计、更多训练 seed：下一阶段参考，本轮只做全模型 all。


## 代码实现与验证

- 配置：`verl/trainer/config/ppo_trainer.yaml` 的 `actor.gradient_diagnostics`，默认关闭。
- Driver：`verl/trainer/ppo/ray_trainer.py` 在原 mini batch 划分后完成全部检测，再执行真实更新；沿用原 logger，每个 global step 上报一次。
- Worker：`verl/workers/fsdp_workers.py` 的 `diagnose_joint_gradients()` 和 `clear_gradient_diagnostics()`，使用原 actor loss/backward 路径。
- 统计和状态保护：`verl/utils/gradient_diagnostics.py`；本地 FP32 分片运行均值、FP64 标量归约，不聚合完整梯度。
- 真实裁剪标量：`verl/workers/actor/dp_actor.py` 的 `_optimizer_step()`；返回接口不变，不增加 backward。

当前检测支持至少两卡的 FSDP1 全分片（包括四卡；fsdp_size<0 或 fsdp_size>=world_size）、SP=1、PPO epochs=1、静态 micro batch，不支持混合分片、PAW、LoRA、FSDP2 或非 joint 模式。开启时检查并明确报错；关闭时不限制原训练配置。

两个目标启动脚本把诊断目录接到现有 `OUTPUT_DIR`，与 `train.log` 同目录。其他调用入口未传目录时使用 `outputs/<project_name>/<experiment_name>/`。本地明细只保存标量，不保存梯度。JSONL 无效值写 `null`，SwanLab 省略无效数值并记录有效标志；范数比字段记录跨有效配对的均值，`/valid_count` 记录有效配对数。

新 checkpoint 保存累计成功的 optimizer 更新次数。旧 checkpoint 缺少这个字段时，总累计次数记为 `null`，另记录恢复后成功次数，不用 global step 猜测历史更新数。恢复后的检测时点仍为绝对 step 1、10、20……。

已完成验证：

- 相关单元和集成测试：27 项通过，覆盖解析方差与交叉项、七组余弦、原 actor/Worker 路径、检测顺序、开关、断点恢复时点、裁剪和跳过统计、JSONL/SwanLab 汇总一致性。
- 状态测试覆盖已有 Adam 状态不变、RNG、模型模式和 buffer 恢复，以及检测后的正常更新一致。
- 两卡 FSDP 小 Qwen：对照未分片参考梯度，验证范数、方差、padding 排除、参数和 RNG 不变，以及检测后的真实联合更新。
- 两卡本地 Qwen2.5-1.5B-Instruct：使用合成短序列完成 K=2 的固定参数检测及一次真实联合更新。该冒烟验证使用小批次，不代表已执行完整环境 rollout 或生产 batch 的训练。

尾部 micro batch 改动验证：相关四个测试文件共 132 项通过，覆盖不等长分批、最小补齐、实际行数权重和检测后更新一致性。另有 10 项已有测试预期不匹配（临时保存次数、历史 checkpoint 签名），恢复旧校验后仍复现。两卡小 Qwen 的 `--short-micro-batches` 检查通过，对照整批参考计算验证了尾部梯度、方差、状态恢复及后续联合更新。

可复现的两卡检查命令：

```bash
# Set CUDA_VISIBLE_DEVICES to two available GPUs before running.
python -m torch.distributed.run --standalone --nproc_per_node=2 tests/trainer/ppo/gradient_diagnostics_distributed.py
python -m torch.distributed.run --standalone --nproc_per_node=2 tests/trainer/ppo/gradient_diagnostics_distributed.py --short-micro-batches
python -m torch.distributed.run --standalone --nproc_per_node=2 tests/trainer/ppo/gradient_diagnostics_distributed.py --model-path /mnt/Datasets/Opensource_pretrained_models/Qwen2.5-1.5B-Instruct
```

四卡可使用同一个小模型验证脚本，将可见 GPU 数量和 `--nproc_per_node` 同时设为 4：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.run --standalone --nproc_per_node=4 tests/trainer/ppo/gradient_diagnostics_distributed.py
```

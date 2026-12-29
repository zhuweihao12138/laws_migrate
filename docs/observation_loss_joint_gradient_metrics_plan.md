# 观测预测联合训练的梯度指标记录计划

## 目标与入口

为 ALFWorld + WebShop、ALFWorld + Search 两种联合训练分别记录三种范数比。分子均为联合 WM 梯度范数，分母分别为任务 A 的 Agent 贡献范数、任务 B 的 Agent 贡献范数和联合 Agent 梯度范数。每种比值均报告中位数和严格大于 1 的有效批次占比。覆盖 GRPO、GiGPO 的普通观测预测和 `use_v4`，同时补回论文中的 Agent 方向投影保留比例。

`OBSERVATION_LOSS_ENABLED` 在普通观测预测脚本中传给 `actor.observation_prediction.enabled`。实际是否计算 WM 梯度，按任务调用 `observation_prediction_enabled()`，兼容单侧开关和 PaW 的隐式启用。梯度诊断由 `GRADIENT_DIAGNOSTICS_ENABLED` 独立控制。两个开关各自生效，关闭诊断时跳过诊断回放。逐一检查两种任务组合的启动和续训脚本是否传入相同配置。[训练模式解析](../verl/trainer/ppo/training_modes.py) · [普通观测预测脚本](../examples/grpo_trainer/grpo_joint_obs/run_alfworld_webshop_grpo_joint_obs_qwen2.5_1.5b.sh) · [use_v4 脚本](../examples/grpo_trainer/paw_use_weight_v4_joint/run_alfworld_webshop_paw_use_weight_v4_joint_qwen2.5_1.5b.sh)

复现论文时显式设置诊断间隔为 10，并启用 `log_first_step`。320 步共检测 33 个时点。部分脚本默认间隔为 20，启动时输出实际间隔和首步设置。统计单位为每个检测时点固定模型参数、执行真实更新前的原始配对 mini batch。[诊断调度与记录](../verl/trainer/ppo/ray_trainer.py) · [论文口径](llm_agent_world_model_paper_narrative.md)

## 原口径与计算

记两任务为 A 和 B。第 i 个任务的策略梯度为 $p_i$，已乘实际损失系数和 token 权重的观测预测梯度为 $m_i$。两任务的训练权重均为 0.5，取自联合更新。定义

$$
P=0.5p_A+0.5p_B,\qquad M=0.5m_A+0.5m_B,\qquad
R_i=\frac{\lVert M\rVert_2}{0.5\lVert p_i\rVert_2}.
$$

逐批算出 $R_A$ 和 $R_B$。每个任务分别收集有效值，取中位数，并用严格大于 1 的个数除以有效个数。用原始精度判断，恰好等于 1 只计入分母。已有 `obs_over_grpo` 和 `obs_over_gigpo` 衡量本任务的 $\lVert m_i\rVert/\lVert p_i\rVert$，保留原名及均值汇总方式，另设联合指标。

- 本任务策略梯度范数须有限且大于现有阈值 `1e-12`。若仅一个任务分母无效，另一个任务仍独立统计。联合 WM 梯度非有限时两项均无效。
- 单侧开启时，关闭侧的 WM 梯度按零处理，仍计算两个任务的比值。两侧都关闭时标为不适用。已启用的 WM 梯度为零或两侧恰好抵消时，分母有效的比值为 0。缺失或计算失败的梯度不能当作零。
- 没有有效批次时写明计数和原因，JSONL 数值置空，SwanLab 跳过该数值。偶数个样本的中位数取中间两项的平均。

### 当前任务内比值

单任务训练和联合训练的每个任务都调用 [GradientSession._record_ratio](../verl/utils/gradient_diagnostics.py)。它读取同一批次的 `components[<task>/obs].norm` 和 `components[<task>/<策略名>].norm`，直接相除。分子来自 `obs_scaled`，两项均在梯度裁剪前测量。只需各自的范数，无需跨任务夹角。单任务时它就是该任务的 WM / Agent 比值。联合训练时，它只衡量本任务的观测监督。现有 summary 报告有效比值的算术平均，论文中位数和超过 1 的占比需从逐批记录汇总。

## 新增联合 WM / 联合 Agent 范数比

当前 `JointGradientSession` 记录了 `joint/grpo` 或 `joint/gigpo` 和 `joint/total`。后者包含策略、观测预测、KL 和熵项。现有日志缺少联合 WM 范数及两任务 WM 内积，无法从这些标量恢复联合比值。诊断回放时两任务的 WM 分片同时可用，可以当场计算。

$$
R_{\mathrm{joint}}=\frac{\lVert 0.5m_A+0.5m_B\rVert_2}{\lVert 0.5p_A+0.5p_B\rVert_2}
=\frac{\sqrt{y}}{\sqrt{x}},\qquad x=P^\top P,\quad y=M^\top M.
$$

逐批先合成向量再求范数。联合策略梯度可能因两任务方向相反而抵消。此时若 $\sqrt{x}\le 10^{-12}$，联合比值和投影均无效，两项分任务比值仍独立判断。若仅一个任务的策略梯度为零，联合比值仍可有效。若 $M$ 抵消为零且分母有效，联合比值为 0。按原始精度比较 $y>x$，汇总有效批次的中位数和超过 1 的占比。

## 统一计算与资源控制

1. 在 [JointGradientSession.update_components](../verl/utils/gradient_diagnostics.py) 中复用 `_measure_minibatch` 已回放的策略和 `obs_scaled` 分量。按 `self.tasks` 和 `self.policy_component` 取值。沿用现有 CPU FP32 梯度分片、FSDP 去填充和分块 FP64 累加，保留先统计 total 再释放、随后处理分量的顺序。避免额外前向、反向、全量梯度拼接和常驻的联合 WM 向量。
2. 在现有联合策略梯度分块循环中同步构造当前块的 $M$，累计 $y=M^\top M$ 和 $z=P^\top M$。把两个标量并入该轮已有的 `reduce_scalars`，各 rank 顺序一致。复用已有 $x=P^\top P$ 及两任务策略范数。全局求和完成后再开方、做除法。直接累加合成向量的平方能处理近乎反向的梯度，也省去逐对余弦计算。完整目标和策略分量原有的 Welford 方差统计继续独立计算。[分片与归约](../verl/utils/gradient_diagnostics.py) · [联合更新](../verl/workers/fsdp_workers.py)
3. 把已有统计也纳入同一遍分块扫描。第一阶段处理两个 total，第二阶段处理策略和启用的 WM。每阶段先读取各任务旧均值，计算原有单项和联合项的范数平方、Welford 偏差平方，再更新对应均值。沿用现有有效性检查和首批处理，确保无效分量不会污染其他统计。将同阶段的统计量按固定顺序打包归约，复用单项范数计算原有任务内比值。检测点结束时同样合并各均值范数的归约。保留真实更新的梯度、裁剪、优化器和日志路径。
4. 第二阶段按块复用 CPU 临时缓冲，算完 $x,y,z$ 即释放当前块。联合 WM 只需范数和内积，无需为它分配跨批均值。三个比值、严格大于 1 的判断和两种投影共享归约结果。新增联合比值只涉及标量运算，无需再次遍历分片或发起通信。单任务同样把投影内积并入分量统计。诊断关闭时跳过以上开销。

## 必改项：Agent 方向投影保留比例

### 历史核查与裁剪口径

提交 `6cd4e4a` 停用了单任务和联合诊断中的余弦计算与上报。其父版本记录分量余弦，可供离线还原投影。当前代码保留 `cosine()` 工具函数，诊断路径已经移除调用。旧版与当前版诊断回放均传入 `optimizer_step=False`，跳过 [actor 优化器步骤](../verl/workers/actor/dp_actor.py)中的梯度裁剪。真实训练更新另行执行裁剪。

论文投影在这些裁剪前的分量上模拟两次独立的全局范数裁剪，分别针对 $P$ 和 $P+tM$。诊断中只计算缩放系数，保持原始梯度不变。禁止逐任务预裁剪或套用真实更新的 `clip_coef`，后者还受到 KL、熵项和模型参数更新的影响。

用旧版 GRPO w/ WM 同一组 296 对有效批次复算，下面两列都先逐批计算再取中位数。左列用于检查漏裁剪，右列用作论文验收值。

| 同批次 WM 权重 | 无裁剪 | 分别裁剪至范数上限 1 |
|---|---:|---:|
| 1 | 99.79% | 62.09% |
| 0.2 | 99.96% | 98.75% |

### 在线计算

当前诊断缺少逐批的联合 WM 范数和 Agent 与 WM 的内积。完整目标还包含 KL 和熵项，仅凭现有范数无法精确恢复投影。联合训练每对批次按合成后的 Agent 方向计算一个投影值，单任务训练按本任务的 Agent 方向计算。

复用上述三个标量。论文按范数上限 1 分别裁剪 $P$ 和 $P+tM$，忽略 KL、熵项和 Adam。设 $c(s)=1/\max(1,\sqrt{\max(0,s)})$，逐批保留比例为

$$
Q(t)=\frac{(x+t z)\,c(x+2t z+t^2y)}{x\,c(x)}.
$$

   $t=1$ 对应实际监督，权重 1 的运行再用 $t=0.2$ 重算相同参数和样本下的结果。独立训练的权重 0.2 运行取 $t=1$。按联合策略范数有效的批次取中位数，保留负值及大于 1 的值。单任务投影复用相同公式，取 $P=p_i,M=m_i$，在单任务分量仍可用时补一个分块内积。范数比本身取裁剪前的梯度。

### 投影记录与验收

- 在 JSONL 的每条有效批次记录中保存 $x,y,z$ 和实际投影比例 `projection_retention/actual`。权重 1 的运行同时记录 `projection_retention/rescaled_0_2`。两项均保存原始比值，展示时乘以 100%。
- 当 $\lVert P\rVert\le 10^{-12}$ 或输入非有限时，投影置空并记录原因。按投影自身的有效批次统计，即使一个任务策略梯度为零，联合策略梯度仍可能有效。
- 检测点 summary 与 SwanLab 分别输出 `grad_diag/projection_retention/<variant>/{median,valid_count,total_count}`，全程汇总使用 `grad_diag/cumulative/projection_retention/` 前缀。续训按下文规则去重。验收时用直接裁剪后的向量点积逐批核对，再验证全程中位数能复现 62.1% 和 98.8%。

## 记录与续训

| 位置 | 新增内容 |
|---|---|
| `gradient_metrics.jsonl` 的 `minibatch` | 保留 `global_step`、`pair_index`、`K` 和任务名。在 `ratios` 下增加 `joint_obs_over_policy/<scope>` 的值、有效标记和原因。三个 scope 分别为两个实际任务名和 `joint`。另存 $x,y,z$ 及上述投影值。 |
| 每个检测点的 `summary` 与 SwanLab | 以 `grad_diag/joint_obs_over_policy/<scope>/` 为前缀分别输出 `median`、`gt1_fraction`、`gt1_count`、`valid_count`、`total_count`。占比范围为 0 到 1。投影单独汇总。 |
| 全程汇总 | 每个完整检测点更新 `grad_diag/cumulative/joint_obs_over_policy/<scope>/` 下的同名指标。只保存逐批标量和计数，最后一个完整检测点可读出三种比值的六个汇总值。 |

由 trainer 只消费一次 rank 0 返回的全局结果。每个检测点先收齐从 0 到 K−1 的配对记录，收到完整 summary 后才计入全程统计。所有有效批次等权，不能平均各步的中位数或占比。续训时恢复检查点对应的逐批标量，或按[运行索引](llm_agent_world_model_swanlab_runs.md)从前段 JSONL 重建，截断回滚步之后的数据。同一训练链按绝对步数和批次编号去重，重试以最后一次完整检测为准。若历史缺少必要字段，注明实际覆盖区间和缺失步，避免把续训段标成全程结果。

## 论文指标核查

| 论文指标 | 当前可得性与处理 |
|---|---|
| 联合 WM / 分任务 Agent 范数比和超过 1 的占比 | 旧版逐批 `alfworld_obs__webshop_obs` 余弦配合两个 WM 范数可以还原。已核查的 WebShop 三组新日志缺少该余弦和合成范数，无法精确补算。今后直接记录两项比值。 |
| Agent 方向投影保留比例、固定样本改权重后的投影 | 旧版分量余弦可恢复内积。现有联合策略和完整目标的范数缺少 $P^\top M$，且完整目标含 KL 与熵。单任务也需策略与 WM 的内积。按上式补录。 |
| 单任务或任务内范数比、超过 1 的占比 | 逐批 `ratios` 仍可计算。SwanLab 现有检测点均值不足以还原全程中位数与超过 1 的个数。 |
| 只计 Agent 和完整目标的联合梯度方差迹 | 现有 `joint/<策略名>`、`joint/total` 的 `variance_trace` 可直接取检测点中位数。旧版仅有区间的联合 Agent 方差如今可直接读取。旧版跨任务策略余弦消失后，原附录的逐批余弦分析受限。 |
| 成功率、任务分类、QA 分数据集结果、WebShop 得分、回合奖励和长度 | 沿用验证与训练日志。按论文对应步数或窗口汇总，成功率求和可由两项原值计算。QA 按数据源核对覆盖及平均方式。[训练指标](swanlab_training_metrics.md) · [回合统计](../verl/trainer/ppo/metric_utils.py) |
| use_v4 的平均权重、非零占比和非零均值 | 同任务同一步可由 `weight_mean` 和 `weight_positive_ratio` 相除得到非零均值，要求占比大于零。跨步按 token 合并时还需有效 token 总数、正权重数与权重和。消融表各变体需要各自运行。[权重统计](../verl/trainer/ppo/paw_use_weight.py) |

## 验收

联合比值已用下述旧日志的跨任务策略余弦和 WM 余弦独立复算。296 对有效批次的中位数为 **2.035519**，严格大于 1 的占比为 **246/296（83.1%）**。以此检查 `joint` 的统计范围。另测 $p_A=-p_B\ne 0$ 和 $m_A=-m_B\ne 0$ 两种抵消情况，核对三个分母各自的有效计数。

1. 以 [GRPO w/ WM 旧日志](../outputs/verl_agent_alfworld_webshop_qwen2.5_1.5b/grpo_joint_obs_alfworld_webshop_obscoef1_obsratio1_fixsplitTrue_20261118_002731/20261118_002731/gradient_metrics.jsonl) 的 33 个检测点、349 对批次做回归。已用旧余弦复算，ALFWorld 应为 **3.27、234/235（99.6%）**，WebShop 应为 **1.82、149/194（76.8%）**。联合投影有效批次为 296，对应 **62.1%** 和同批次改权重后的 **98.8%**。完整目标方差迹中位数为 **4.36**。
2. 在[单元测试](../tests/trainer/ppo/test_gradient_diagnostics.py)和[分布式测试](../tests/trainer/ppo/gradient_diagnostics_distributed.py)中用显式向量相加做参考，覆盖同向、正交、抵消、恰好为 1、零分母、非有限、单侧开启、不同任务系数、不同 K、空有效集和跨段重试。验证分片归约与完整向量一致。
3. 对两种任务组合分别做短跑，覆盖 GRPO、GiGPO、普通 WM 和 use_v4。核对 JSONL、SwanLab 与独立汇总一致。固定输入与随机状态，对比改动前后的模型更新、已有方差、梯度裁剪和优化器步数。
4. 以现有诊断开启的实现为基线，同硬件、相同 K 和批次，预热后同步计时。分别报告诊断耗时中位数、完整训练步耗时、各 rank 峰值显存和 CPU 内存、前反向次数及标量归约次数。要求前反向次数和梯度搬运量不增加，显存无模型规模的新增副本。比较分块大小和合并归约前后的实测结果，在数值通过验收且峰值显存相当或更低的方案中选耗时较短者。

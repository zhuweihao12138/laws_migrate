# Joint 梯度诊断的主机内存优化方案

适用范围是 ALFWorld + WebShop 双任务 joint 训练，Qwen2.5-1.5B、FSDP1 全分片、双侧开启 Obs 或 PAW。目标是保留全部诊断指标和六次分项反向，将同时存活的完整 FP32 梯度和均值从 12 份降到 10 份。

## 训练中的梯度精度

| 正常 actor 更新的一步 | 当前默认行为 |
|---|---|
| 前向与反向 | actor 主参数为 FP32。FSDP 用 BF16 参数参与前向和反向，前向也启用了 BF16 autocast。各算子的计算和内部累加精度由具体实现决定。 |
| 跨卡同步 | FSDP 将梯度转到配置的 FP32 做 reduce-scatter，各 rank 得到归约后的本地分片。 |
| 梯度累积 | 各 micro-batch 调用 backward。ALFWorld 的 loss 乘 0.5，WebShop 的 loss 也乘 0.5，并累加到已有梯度。默认 FP32 主参数、FP32 归约下，最终交给优化器的本地梯度分片为 FP32。 |
| 参数更新 | 对两任务累积后的梯度做全局范数裁剪，然后执行一次优化器更新。 |

诊断重放同一条反向路径，以固定参数分别选取 GRPO、已乘系数的 Obs 和总 loss。每次使用单任务权重 1.0，取裁剪前的梯度分片，再在统计时以 0.5 合成 joint 梯度。这也是比较两个任务各自方向所需的观测点。[模型与 FSDP 设置](../verl/workers/fsdp_workers.py) · [正常 joint 更新](../verl/workers/fsdp_workers.py#L709) · [反向与裁剪](../verl/workers/actor/dp_actor.py)

**本方案保留 FP32 梯度副本和 FP32 运行均值。** 归约和多次累加可以得到 BF16 无法精确表示的值。此时再转回 BF16 会引入第二次舍入。范数很接近时、正负点积相互抵消时，或跨批方差很小时，这次舍入可能影响指标。FP32 无法恢复 BF16 算子已经丢掉的信息，但可以保留训练在归约和累积后实际得到的信息。诊断指标在数学上也可用低精度近似；若要与当前实验按同一口径比较，保留 FP32 有直接依据。点积和 Welford 更新沿用现有的分块 FP64 中间计算。[梯度复制与统计](../verl/utils/gradient_diagnostics.py)

## 从六份当前梯度降到四份

当前的 `measure_pair()` 依次收集两个任务的三个分量，最后一次性调用 `JointGradientSession.update()`。每份当前梯度一直存活到余弦计算结束。与此同时，六个 `Moments.mean` 要跨 mini-batch 保存，用于计算平均梯度范数和方差。内存优化可以利用现有七个余弦指标的依赖关系：两个 total 之间有一个余弦，四个 GRPO/Obs 分量两两之间有六个余弦，两组之间没有点积。[指标清单和计算顺序](../verl/utils/gradient_diagnostics.py)

每次处理一对 ALFWorld、WebShop mini-batch，按以下顺序执行。

1. 在同一个 `preserve_actor` 范围内，先重放 ALFWorld total、WebShop total 两次反向。每次都用原有的 `reset_forward()` 恢复 RNG、模型 buffer 和模式，复制本地分片后清空模型梯度。保留原有 total loss 的独立反向。
2. 用两个当前 total 算余弦。**先读取两个 total 的旧均值和有效标记，再更新 joint 统计**，沿用现有 joint 的 Welford 公式。随后各更新一次 total 的均值、方差和范数。只把标量写入本对结果，释放整个 total 梯度容器及其局部引用。
3. 再重放 ALFWorld GRPO、ALFWorld Obs、WebShop GRPO、WebShop Obs。对实际启用的分量各更新一次 `Moments`，计算其余六个适用的余弦，并从已保存的标量范数求两个 Obs/GRPO 比值。沿用单侧或两侧关闭 Obs 时的 `not_applicable` 记录。完成后释放本组分片。
4. 合并两组的标量结果，沿用当前 JSONL 字段、任务元数据、有效性判定和汇总规则。每对 mini-batch 只推进一次 joint 计数。各 rank 按相同顺序执行 collective。保留原有异常清理和训练状态恢复。

主要改动位于 `measure_pair()` 的重放顺序和 `JointGradientSession.update()` 的消费顺序。两组可以共用现有的分项反向、`Moments.update()` 和 `cosine()`。两组之间传递标量即可；若外层字典或循环变量仍引用上一组张量，就无法达到目标峰值。

## 内存预算和验收

本模型有 1,543,714,304 个参数，一份全模型 FP32 张量约 5.75 GiB。各 rank 只持有自己的分片。以下为同机各 rank 合计的活跃张量体积。

| 稳定阶段 | 均值 + 当前梯度 | 合计 |
|---|---:|---:|
| 现有实现 | 6 + 6 | 69.0 GiB |
| 方案第一组 | 6 + 2 | 46.0 GiB |
| 方案第二组 | 6 + 4 | 57.5 GiB |

预期节省 **11.5 GiB**，双卡平均每个 rank 节省 **5.75 GiB**。数字只计入主机上的梯度副本和运行均值。训练 batch、Ray 进程、分块临时量和分配器保留页会影响进程 PSS 与整机峰值。

- **指标一致性**。用相同权重、RNG 和固定输入，至少连续跑两对 mini-batch，对照原实现逐项比较每对记录和最终 summary。覆盖六个分量、joint 方差、七个余弦和两个比值，以及单批、零梯度、非有限值、单侧 Obs 和纯 GRPO。结构、计数和原因字符串逐项相同，浮点结果沿用现有测试容差。
- **训练一致性**。在双 rank FSDP 下记录裁剪前本地 `.grad.dtype`；核对每对六次诊断反向、零次优化器更新、训练状态和 RNG 恢复，以及随后同一批正式更新的结果。[诊断单测](../tests/trainer/ppo/test_gradient_diagnostics.py) · [分布式诊断验证](../tests/trainer/ppo/gradient_diagnostics_distributed.py)
- **峰值验证**。从第二对 mini-batch 起，分别在收齐 total、释放 total、收齐四个分量时按活跃张量的底层存储去重计数。同时记录两个模型 worker 的 PSS 和 SwapPSS。验收时应观察到最多六份均值、四份当前分量，且第二组开始时没有存活的当前 total 副本。表中数值是设计预算，实施后再填入对照实测。

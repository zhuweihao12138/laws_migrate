# 实验 2、3：具体做什么，能说明什么

已知现象作为前提：交替训练仅 action GRPO 正常；加普通 observation CE 会失败；单任务 CE 相对 action-only 没有明显退化。这里不再开展实验 1。

## 共同数据准备：只采样，不训练

对 initial、健康 GRPO280、失败 OBS280 分别加载模型。训练过的模型同时加载原 actor 参数、Adam 的一阶/二阶矩和 step、学习率状态；reference 始终是 initial。不会恢复训练 dataloader 或向原 checkpoint 写文件。

每模型每任务采集 5 个计算批次、1 个独立 probe。每批 16 个目标，每目标采 8 条 episode；ALFWorld 最多 50 步，WebShop 最多 15 步，温度 1。计算批次取 train split，probe 取原验证 split；为计算 grouped GRPO，验证目标也采 8 条。WebShop 固定 goal split，ALFWorld 使用 eval_in_distribution。保存实际任务 ID，代码拒绝计算集与 probe 重叠。

全部轨迹用原观察预测模板：接上真实下一 observation，包括 active transition 中导致 episode 结束的动作。PAW 关闭，不做 PAW 挑选、加权、CMAE，也不对失败后额外采样。保存真实 episode 成功标签，不能把 batch 平均成功率误当成每条样本的成功。

用原训练代码完成 adjust_batch、mask、负载平衡、奖励/无效动作惩罚、actor old LP、initial ref LP、完整分组的 GRPO 优势。到这里 **optimizer 更新数=0**。后续从保存的 token 和固定优势读取，不重新生成 observation、不重新计算子集优势。

每个计算重复取一次完整的真实 optimizer minibatch。原训练先将整批均衡后按 rank 分发，每个 rank 独立分 mini，所以这里取每个 rank 的第一个完整 mini 再按 rank 顺序拼接：ALFWorld 全局 mini=256、每卡 micro=32；WebShop 全局 mini=64、每卡 micro=8。并非直接取均衡后全局数组的前 256 行。数据不足时停止，不能把不完整 mini 偷换成完整更新。

## 实验 2：四类梯度，反向传播但不更新

每模型每计算重复，依次执行：

| 输入 | 使用的 loss | 执行什么 | optimizer 更新 |
|---|---|---|---:|
| ALFWorld mini | 仅 GRPO action loss | forward + backward，保存本 rank 梯度分片，清梯度、恢复状态 | 0 |
| 同一 ALFWorld mini | 仅普通 observation CE | 同上，CE 系数为 1 | 0 |
| WebShop mini | 仅 GRPO action loss | 同上 | 0 |
| 同一 WebShop mini | 仅普通 observation CE | 同上，CE 系数为 1 | 0 |

四项都是通过原 actor.update_policy 的同一套 loss/mask/microbatch 聚合代码计算。KL 和 entropy 不混入四个主方向，另外分别反传并报告 norm。总训练梯度应是 GRPO + CE + scaled KL + negative entropy；不是 loss 数值直接相加来猜梯度。

计算四个向量的长度，以及两两六种余弦；按全模型、每个 decoder layer、non_transformer 分组。FSDP 先跨 rank 汇总平方和/点积，再计算 norm/cosine，不能平均每张卡上的 cosine。零梯度或空监督记无效，不设 cosine=0。梯度长度/方向都只在当前模型和当前样本附近成立。

再用同样保存的批次，两个任务均取 mini=64、每卡 micro=8，重复四类梯度和 KL/entropy 检查；不会进行更新。这个检查用于区分任务差异与原 mini/micro 归一化差异。保持原训练“每 micro token-mean，再按行数累积”的方式；不改为整批 token 的全局均值。

最终得到 `gradient_norms.csv`、`gradient_cosines.csv`、热图、分层曲线，以及 5 个不同采样重复的均值/范围/负值比例。单任务正常的一个可能解释是：CE 能帮助当前任务，却把另一个任务需要的方向推坏。只有观察到“本任务相容、跨任务冲突”的具体对照，才有相应证据；仅仅四个方向中存在负值不够。

## 实验 3A：原 Adam 下的独立一步干预

不进行完整训练。每模型每重复保存一份 CPU 快照，包含本 rank 参数/缓冲区、Adam m/v/step/param_groups、scheduler、Python/NumPy/Torch CPU/CUDA RNG、actor config 和模型 train/eval 模式。

对固定 probe 先算 baseline。然后独立执行四个分支：

| 分支 | 用哪个计算批次 | 本分支执行的训练 | 分支结束 |
|---|---|---|---|
| ALFWorld-action | 本重复 ALFWorld mini | 恢复快照，原 GRPO+KL−entropy，CE 系数 0，原 AdamW 更新一次 | 测 probe，再恢复并核对 |
| ALFWorld-action+obs | 完全相同的 ALFWorld mini | 恢复同一快照，上述 loss 加 CE×1，AdamW 更新一次 | 同上 |
| WebShop-action | 本重复 WebShop mini | 恢复快照，CE 系数 0，AdamW 更新一次 | 同上 |
| WebShop-action+obs | 完全相同的 WebShop mini | 恢复同一快照，加 CE×1，AdamW 更新一次 | 同上 |

学习率、梯度裁剪、KL、entropy 和 AdamW 的 decay 使用原训练配置及 checkpoint 优化器状态；默认 LR=1e-6、clip=1、KL=.001、entropy=.001。每个分支记录实际 LR、裁剪前梯度长度、clip_factor、真实参数移动长度。attempts=1、successful updates=1 才算有效一步；非有限梯度被跳过不算“更新没有损害”。

所有 action-only 分支也保留完全相同的 observation token/template，只把其 loss 系数置零。这样两分支的区别就是这次更新是否使用 CE，而非输入内容不同。每分支更新后，分别测 ALFWorld、WebShop 的 own probe：冻结原优势和 old/ref LP，计算 GRPO loss 和 observation CE。

另固定健康 GRPO280 的成功 episode，将其回复 token 和 action 内容 token 作为公共 probe；每模型每分支只计算 NLL，不用它训练。为什么额外需要它：失败模型自己生成的 action 可能已经很差，只看失败动作概率不能代表正确动作能力；成功 episode 的动作也只是成功轨迹上的动作，不是假定每步都是唯一最优动作。

核心差值：同一 checkpoint、同一重复、同一目标 probe，比较 action+obs 更新后分数减去 action-only 更新后分数。比如 WebShop+obs 对 ALFWorld 成功 action NLL 的额外提高，说明这一步 observation 监督增加了跨任务损害。还需并排看自身任务是否受益，判断是否出现“当前任务更好、另一任务更坏”。

共 3×5×4=60 次独立 Adam 更新。每次更新后均还原，不会形成连续 60 步训练。不在每步后在线重新测成功率。

## 实验 3B：把参数移动长度固定，只比较四个原始方向

不进行完整训练，也不用 Adam。每模型每重复，用实验 3A 两个 action-only 分支的实际参数移动长度取平均，得到一个共同半径 ρ。若两次更新有无效/零移动，整个重复的 3B 标为不可用。

对四个原始梯度分别恢复 baseline，做一次 `θ_new = θ_old − ρ × g / ||g||`，然后测完全相同的 probe，再恢复。四个分支不累加。实际 FP32 参数移动长度与 ρ 的相对误差超过 1% 就标无效。这里没有 optimizer 更新、没有 Adam 动量、没有 weight decay；只是一次局部参数位移。

共最多 60 次独立参数位移。若 observation 方向在等长条件下仍损害另一任务，就支持方向本身存在问题；若只有 3A 损害较大，说明梯度量级、裁剪、Adam 预条件或 decay 的共同过程值得继续拆解。它不能单独证明“Adam 共享动量就是原因”。

## 证据边界与后续方法设计

这两项实验提供从相关性（梯度夹角）到局部因果干预（同状态仅加 CE 一步）的证据链。不能仅凭 step 280 两模型不同就声称发现根因，因为二者已经经历不同历史且 rollout 分布不同；主要结论应来自同 checkpoint 内成对干预，并比较 initial/healthy/failed 的变化。

本实现未检验“失败后更长轨迹带来更多 CE → 更快失败”的反馈链，也未分别重置/交换 Adam 的 m 和 v，更未在多个任务切换点重演训练。若结果指向这些方向，可以在保存的局部干预框架上另设计后续因果实验；当前报告必须区分这些猜想与已经测得的影响。

评分仍使用原训练的 BF16 forward。如果一次很小的 FP32 参数更新没有造成可见的 NLL 变化，可能是局部效应或数值分辨率不足；不能直接下结论“没有干扰”。先结合实际 delta_norm、梯度投影、有效样本数与重复范围判断。

后续解决方法应针对测得机制提出：方向冲突、过大更新、优化器历史或数据反馈，需要不同干预。本次实验不提前把降低 CE 系数、换学习率、重置 Adam 当作解决方案。

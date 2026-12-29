# PaW 训练显存分析：以 ALFWorld + Qwen2.5-1.5B 为例

对应脚本：[examples/grpo_trainer/run_alfworld_paw_qwen2.5_1.5b.sh](../examples/grpo_trainer/run_alfworld_paw_qwen2.5_1.5b.sh)
相关文档：[paw_training_pipeline.md](paw_training_pipeline.md)（一个训练 step 的完整流程，本文的阶段划分沿用它）

> **版本说明**：本文基于 `verl-agent-wm` 分支 `0fa11d1`（工作区里未提交的改动与显存无关），环境为 vLLM 0.11.0、PyTorch 2.8.0、flash-attn 2.8.1、transformers 4.55.2。代码按文件和函数名引用，不引用行号。
>
> **数字从哪来**：显存数字都是按代码推算的估计值，不是逐项实测。序列长度取自本地 wandb 记录（`wandb/run-*/files/wandb-summary.json`）里几次 ALFWorld PaW 训练最后一步的统计；update 阶段的峰值用同一批记录里的 `perf/max_memory_allocated_gb` 校准过（§7）。这几次训练跑在 RTX PRO 6000 Blackwell 上（每卡 95.6 GiB）。换卡时只有 vLLM 那一块会变（§8）。
>
> 除特别说明外，数字都是**每张卡**的显存，单位 GiB。

---

## 1. 结论

- **峰值在 `update_actor` 的反向开始时**，大头是 logits。词表有 151,936 个词，每 1k 个 token 的 logits 占 0.283 GiB，反向时最多同时存在约 4 份。峰值 ≈ 14 + 1.22 × T，T 是最长那组 micro-batch 的 token 数（以千计）。按现在的数据 T ≈ 25k，峰值约 44 GiB。
- **第二高是 rollout**：≈ 0.4·M + 7.6，M 是单卡显存；96 GB 卡上约 46 GiB。训练各阶段 vLLM 都在睡眠，不占物理显存。
- **ref 模型几乎不占显存**：参数放在 CPU 内存，用的时候逐层搬进来。
- **wandb 的显存指标偏高**：`perf/max_memory_allocated_gb` 和 `perf/max_memory_reserved_gb` 把 vLLM 睡眠时并不占用的显存也算了进去，96 GB 卡上多算约 35 GiB（§7）。
- **两个配置项不按字面起作用**：`rollout.free_cache_engine=False` 和 `ref.fsdp_config.param_offload=False`（§6）。

---

## 2. 基本概念

### 2.1 显存里有哪几类东西

模型是 Qwen2.5-1.5B-Instruct：28 层，隐藏维度 1,536，MLP 中间维度 8,960，12 个注意力头、2 个 KV 头，词表 151,936，输入输出词嵌入共享。参数共 1,543,714,304 个（约 15.4 亿）。

一个数用 fp32 存占 4 字节，精度高；用 bf16 存占 2 字节，精度低一些但算得快。整个模型存一份，bf16 是 2.9 GiB，fp32 是 5.8 GiB。

| 名称 | 是什么 | 这个模型多大 |
|---|---|---|
| 参数（权重） | 模型本身，那 15.4 亿个数 | bf16 一份 2.9，fp32 一份 5.8 |
| 梯度 | 每个参数对应一个数，表示这个参数该往哪个方向改、改多少 | 和参数一样多 |
| 优化器状态 | AdamW 给每个参数多记两个数：m 是梯度的滑动平均（类似惯性），v 是梯度平方的滑动平均（用来自动调步长） | 参数的 2 倍 |
| 激活 | 带梯度的前向时，每一层算出的中间结果；反向要用到 | 随 token 数增长 |
| logits | 模型最后一层给词表里每个词打的分，每个 token 位置 151,936 个数 | 每个 token 0.29 MiB（bf16） |
| KV cache | 生成文本时，把已处理过的每个 token 在每层的 K、V 向量存下来，避免重算 | 每个 token 28 KiB |

前向：输入 → 模型 → 输出。反向：从 loss 往回推，算出每个参数的梯度。

**logits 是理解显存的关键。** 2.5 万个 token 的 logits 一共约 38 亿个数，是整个模型参数量的 2.5 倍，bf16 下 7.1 GiB。

### 2.2 两张卡怎么分工："2 卡 FSDP，vLLM TP=1"

同一个模型，训练和生成用两套程序，分卡方式也不同。

**训练用 FSDP（全分片数据并行）**，相当于 ZeRO-3（§9.2）。它包含两件事：

- **数据并行**：一个 batch 的样本，两张卡各处理一半。
- **全分片**：参数、梯度、Adam 状态都切成两半，每张卡只存一半。切法是把**每一层**的参数都切成两半，不是前 14 层放一张卡、后 14 层放另一张卡。

| | GPU 0 | GPU 1 | 每卡 |
|---|---|---|---|
| actor 参数（fp32） | 每层参数的前一半 | 每层参数的后一半 | 2.9 |
| Adam m、v（fp32） | 对应的前一半 | 对应的后一半 | 5.8 |
| 处理的样本 | batch 的前一半 | batch 的后一半 | |

算到第 k 层时，两张卡互相交换各自那一半（all-gather），各自临时拼出完整的第 k 层参数（bf16），算完就把借来的那一半丢掉。这样参数加 Adam 状态每卡只占 8.6 GiB，不切的话要 17.3 GiB。

**生成用 vLLM，TP=1。** vLLM 是专门做推理的引擎，生成比用训练代码快得多。TP（张量并行）指把每个权重矩阵切到多张卡上一起算；TP=1 就是不切：两张卡上各有一个 vLLM，各自持有一份完整的模型，各负责 128 个环境中的 64 个，生成时两张卡互不通信。1.5B 的模型单卡完全放得下，不切最快。

### 2.3 每张卡上的三份模型

| | 用途 | 格式 | 放在哪 |
|---|---|---|---|
| actor | 被训练的那份，参数只在这里更新 | fp32，每卡一半，2.9 | 一直在显存 |
| vLLM 权重 | 生成文本 | bf16，完整一份，2.9 | 只在生成时在显存，其余时间备份在 CPU 内存 |
| ref | 冻结的初始模型，用来算 KL（防止策略离初始模型太远） | bf16，每卡一半 | CPU 内存，计算时逐层搬进显存 |

vLLM 权重就是这个模型的权重，只是 vLLM 自己持有的另一份拷贝。vLLM 有自己的模型实现和显存管理，不能直接用 FSDP 切开的 fp32 参数，所以每次生成前都要把 actor 的最新参数转成 bf16 拷进 vLLM（§4.2）。

actor 用 fp32 保存，是因为学习率是 1e-6，每次更新的改动很小，而 bf16 只有 2~3 位有效数字，会把这么小的改动舍入掉。真正计算时，FSDP 再临时转成 bf16。

---

## 3. 常驻部分（基线 ≈ 10.3）

整个训练期间一直在显存里、不随阶段变化的部分：

| 项 | 大小 | 说明 |
|---|---|---|
| actor 参数（fp32，本卡一半） | 2.9 | 脚本里 `param_offload=False` |
| Adam m、v（fp32，本卡一半） | 5.8 | 脚本里 `optimizer_offload=False`。第一次 `optimizer.step` 之后才有，所以第 1 个 step 的前半段少这一块 |
| CUDA 运行环境、NCCL 通信缓冲区等 | ~1.2 | 估计值 |
| vLLM 录制的 CUDA graph | ~0.5 | 估计值。vLLM 把生成时的 GPU 计算流程录下来反复回放，减少 CPU 开销（`enforce_eager=False`）；睡眠时不释放。实际大小见 vLLM 启动日志里的 "Graph capturing finished … took X GiB" |

---

## 4. 一个训练 step 的显存变化

### 4.1 启动（只发生一次）

1. 建 actor：fp32 参数切片放进显存（2.9）。
2. 建 vLLM：权重先随机初始化（`load_format=dummy_dtensor`，真实权重在第一次生成前同步进来）。vLLM 做一次显存测试，按 `gpu_memory_utilization` 分配 KV cache、录制 CUDA graph，然后立刻进入睡眠。vLLM 0.11 要求此时空闲显存不少于 0.4·M；这时卡上主要只有 actor 的 2.9 GiB，没有问题。
3. 建 ref：参数留在 CPU 内存。

### 4.2 rollout（≈ 46）

128 个环境最多玩 50 步。每一步两张卡各拿 64 个环境的 prompt，用 vLLM 生成回答，再交给环境执行。`TrajectoryCollector.vanilla_multi_turn_loop` **每个环境步都调用一次 `generate_sequences`**，每次调用由 `FSDPVLLMShardingManager` 包着，经过 4 个小步骤：

1. **唤醒 vLLM 权重**：从 CPU 内存拷回显存，+2.9。
2. **同步权重**（这一刻约 17）：
   - `state_dict()`：FSDP 把 actor 参数整理成"参数名 → 本卡那一半"的字典，即**分片 fp32 state_dict**。整理时会新复制一份数据，而不是引用原来的数，所以 +2.9。
   - `update_params`：逐个参数，两张卡把各自那一半拼成完整的 fp32 参数，vLLM 再转成 bf16 覆盖到自己的权重上。一次只拼一个参数，最大的是词嵌入矩阵（151,936 × 1,536），fp32 下 0.9。
   - 全部拷完后删掉那个字典，−2.9。
3. **唤醒 KV cache，开始生成**：
   - **KV cache**：实际最多只需要约 64 条 × 1,700 token × 28 KiB ≈ 3 GiB。但 vLLM 启动时按 `gpu_memory_utilization=0.4` 一次性占好了整卡的 40%（96 GB 卡上 38.2 GiB），扣掉权重 2.9 和启动测试时预留的约 3.3（估计值），剩下约 32 GiB 全给了 KV cache，大部分用不上。
   - **生成激活**（估计约 0.6）：vLLM 每做一次前向的临时中间结果。生成分两步：prefill 把 prompt 整体过一遍（每次最多 8,192 个 token）；decode 每次给 64 条序列各生成 1 个 token，直到回答写完。中间结果包括各层的隐藏状态、MLP 中间值、下一个 token 的 logits 等，每次前向算完就复用。
4. **vLLM 睡眠**（`sleep(level=1)`）：权重备份到 CPU 内存，KV cache 直接丢弃，物理显存还给训练用。

所以 rollout 阶段的显存是锯齿形的：约 10 → 17 → 46 → 10，最多重复 50 次。rollout 期间 actor 参数并没有变，后面 49 次同步都是重复的；这浪费时间，但不影响显存峰值。

### 4.3 old log-prob（≈ 17）

**log-prob 是什么。** 模型给回答里每个 token 的概率，取对数。PPO 用"新概率 ÷ 旧概率"限制每次更新的幅度，比值超出 0.8–1.2 就截断；这一步算的是"旧概率"。vLLM 生成时其实给过这个数，但 vLLM 和训练代码的数值有细微差异，所以要用 actor 重算一遍。

- **整个 batch（0.15–0.4）。** `compute_log_prob` 一开始就把分给本卡的全部样本一次性搬进显存。每条样本都补齐到固定长度：prompt 左侧补齐到 2048，回答补齐到 512 + 预测轮长度，共约 2,700 个位置；input_ids、attention_mask 等几个张量合计约 0.12 MB/条。本卡约 1,150–3,200 条：训练前期每局都跑满 50 步，样本多；后期成功得早，样本少。
- **micro-batch 与"1 份 logits"。** 样本太多不能一次全算，每 32 条一组（`log_prob_micro_batch_size_per_gpu=32`）依次过模型。因为 `use_remove_padding=True`，送进去之前先删掉补齐的位置，把 32 条的真实 token 首尾拼成一条长序列，约 2 万个 token。模型输出 2 万 × 151,936 × 2 字节 ≈ 6 GiB 的 logits，取出 log-prob 和熵后就释放，再算下一组。
- **剥掉预测轮。** PaW 在回答后面拼了一轮"预测下一个观测"的对话，但 PPO 的比值只需要动作 token 的概率。`_strip_wm_for_logprob` 把预测轮位置的 attention_mask 设成 0，前向时模型直接跳过这些 token（保留预测轮第一个 token，原因见 [paw_training_pipeline.md](paw_training_pipeline.md) §4.5）。每条从约 668 个 token 降到约 627 个。
- **不算梯度。** 在 `torch.no_grad()` 下运行，只算数值，不做反向，每层的中间结果算完就释放。显存里大的东西只有那 1 份 logits。

合计：基线 10.3 + batch 0.3 + FSDP 临时拼出的完整层参数（主要是词嵌入层）0.5 + logits 6 ≈ 17。

### 4.4 ref log-prob（≈ 17）

计算方式和 §4.3 完全一样，换成 ref 模型，结果用于 KL 损失。ref 参数平时在 CPU 内存，前向时由 FSDP 逐层搬进显存、两卡交换拼成完整的一层、算完丢掉，同一时刻显存里只有约 0.5 GiB 的 ref 参数。

### 4.5 奖励与优势（基线 ≈ 10）

在 CPU 上的主控进程里计算，显存回到基线。

### 4.6 update_actor（峰值 ≈ 44）

**为什么要再前向一次。** 更新参数需要梯度，梯度要从 loss 反向推出来。loss（PPO + KL + 熵 + 世界模型损失）是**当前模型输出**的函数，必须带着梯度跟踪重新前向一次，PyTorch 才能沿着计算过程往回算。§4.3 的 old log-prob 只是一组常数，没法求导；而且每更新一次参数，模型就变了，新的 log-prob 也跟着变。这次前向要包含预测轮，因为世界模型损失就算在观测 token 上：每条约 668 个 token，一组 32 条平均约 2.1 万；按日志反推，最长的一组约 2.5 万（§7）。

**节奏。** 每个 micro-batch（32 条）做一次前向和反向，梯度先累加。累加满 4 组，也就是本卡 128 条、两卡合计 256 条（一个 mini-batch），再用 AdamW 更新一次参数。

**激活检查点**（原理见 §9.1）。28 层的中间结果全部留着要约 72 GiB；开了 `enable_gradient_checkpointing` 后每层只留输入，约 2.2 GiB。

**约 4 份 logits。** 峰值出现在反向刚开始时。每份是 2.5 万 × 151,936 × 2 字节 = 7.1 GiB：

| 时刻 | 显存里 logits 大小的张量 | 份数 |
|---|---|---|
| 前向结束 | logits | 1 |
| 反向：算出熵项对 logits 的梯度 | logits + 熵梯度 | 2 |
| 算出 log-prob 项对 logits 的梯度 | logits + 熵梯度 + log-prob 梯度 | 3 |
| 两份梯度相加，logits 用完释放 | 合并后的梯度 | 1 |
| 经过 `div_(temperature)` 的反向 | 合并梯度 + 结果缓冲 + 临时复制 + 除法结果 | **4（峰值）** |
| 交给 lm_head 继续往回传 | 结果缓冲 | 1 |

- **为什么 logits 要留到反向：** log-prob（flash-attn 的交叉熵）和熵的反向都要用原始 logits 重算 softmax。因为同时要算熵和完整序列的 log-prob，`_forward_micro_batch` 关掉了交叉熵的原地反向（`inplace_backward=False`），所以梯度要另开一份。
- **为什么梯度和 logits 一样大：** loss 对每一个 logit 都有一个梯度。
- **为什么会冒出第 4 份：** `_forward_micro_batch` 里有一句 `logits_rmpad.div_(temperature)`，把 logits 除以采样温度。温度是 1.0，数值不变，但 PyTorch 照样记录这一步。它是在模型输出的一个视图上做原地修改，反向经过时 PyTorch（CopySlices 节点）会临时复制两份。
- "4 份"是按 PyTorch 反向执行顺序推出来的，和 §7 用 wandb 日志反推的结果吻合，但没有单独实测。

**梯度。** 每张卡存自己那一半参数的 fp32 梯度，2.9，整个 update_actor 期间一直在，结束时 `zero_grad` 释放。

**峰值合计：** 基线 10.3 + 梯度 2.9 + batch 0.3 + 拼出的整层参数 0.5 + 激活检查点 2.2 + 4 份 logits 28.3 ≈ 44。

**optimizer.step（≈ 16）。** 每个 mini-batch 结束时更新一次参数。这时激活和 logits 都已释放，只多出梯度 2.9 和 AdamW 计算 √v 时的一个临时张量 2.9。

### 4.7 每 10 个 step 额外做

- **验证**：和 §4.2 一样用 vLLM 生成（每卡 64 个验证环境，不拼预测轮），≈ 46。
- **存档**：参数和 Adam 状态逐块搬到 CPU 再写盘（`offload_to_cpu=True`），显存只有很小的临时占用。

### 4.8 汇总

每个 `#` 或 `=` 代表 1 GiB，`#` 是基线：

```
            0         10        20        30        40
baseline    ##########                                      10   actor 参数 2.9 + Adam 5.8 + 系统开销 1.7
rollout     ##########====================================  46   + vLLM 权重 2.9 + KV cache 32 + 生成激活 0.6
sync        ##########=======                               17   + state_dict 拷贝 2.9 + vLLM 权重 2.9 + 单个完整参数 0.9
old/ref     ##########=======                               17   + batch 0.3 + 拼出的整层参数 0.5 + 1 份 logits 6
update      ##########==================================    44   + 梯度 2.9 + batch 等 0.8 + 激活检查点 2.2 + 4 份 logits 28
opt.step    ##########======                                16   + 梯度 2.9 + AdamW 临时张量 2.9
```

---

## 5. 峰值公式与风险

记 M 为单卡显存（GiB），T 为最长那组 micro-batch 的 token 数（以千计），以下都含系统开销：

- rollout ≈ 0.4·M + 7.6
- update ≈ 14 + 1.22 × T。其中 1.22 = 4 份 logits 1.13 + 激活检查点 0.09，都按每千 token 计。

| 最长那组的 token 数 | 20k | 25k | 30k | 40k |
|---|---|---|---|---|
| update 峰值 | ≈ 38 | ≈ 44 | ≈ 51 | ≈ 63 |

T 取决于数据长度。下面是 wandb 记录里几次 ALFWorld PaW 训练最后一步的统计（单位 token；"回答"只算动作部分，不含预测轮）：

| run | prompt 平均 / 最长 | 回答 平均 / 最长 | 预测轮 平均 | 每条合计 |
|---|---|---|---|---|
| `vpa5hpft` | 525 / 1,169 | 101 / 244 | 41 | ≈ 668 |
| `tlekmogo` | 554 / 1,178 | 77 / 269 | 50 | ≈ 681 |
| `kpvf9z23`（开了 use_weight） | 548 / 1,169 | 79 / 289 | 36 | ≈ 664 |

**风险：峰值随数据长度变化。** micro-batch 按条数（32）切，不是按 token 数切。理论最坏情况是 32 × (2048 + 512 + 预测轮) ≈ 85k token，峰值超过 110 GiB，任何单卡都放不下。现在没出问题，只是因为实际 prompt 最长约 1.2k、回答最长 250–380（wandb 记录）。

---

## 6. 不按字面起作用的配置

- **`rollout.free_cache_engine=False`**：在 vLLM ≥ 0.7 的代码路径上没有作用。`FSDPVLLMShardingManager.__exit__` 每次生成结束都会 `sleep(level=1)`。这个参数只是为了通过 `vLLMRollout.__init__` 里的断言："`enforce_eager=False`（录 CUDA graph）时不能开 `free_cache_engine`"。
- **`ref.fsdp_config.param_offload=False`**：`_build_model_optimizer` 对 ref 强制使用 `CPUOffload(offload_params=True)`，这个参数改了也没用。

---

## 7. 怎么读 wandb 的显存指标

`update_actor` 会记录 `perf/max_memory_allocated_gb` 和 `perf/max_memory_reserved_gb`。它们是 PyTorch 计数器从进程启动以来的最大值（vLLM 初始化时重置过一次），不是当前 step 的值，而且偏高：

- **为什么偏高。** vLLM 的权重和 KV cache 是在 PyTorch 的 MemPool 里分配的。`CuMemAllocator.sleep` 只释放物理显存（`unmap_and_release`），张量对象没删，所以 PyTorch 计数器始终把这一块算在内。这块"睡眠池"约 0.4·M − 3.3，96 GB 卡上约 35 GiB，但它不占物理显存。
- **证据：**

  | run | `gpu_memory_utilization` | `max_memory_allocated_gb` | `max_memory_reserved_gb` |
  |---|---|---|---|
  | `vpa5hpft` | 0.4 | 78.5 | 109.7 |
  | `tlekmogo` | 0.3 | 70.0 | 101.4 |

  reserved 超过了卡的物理容量 95.6 GiB。util 从 0.4 降到 0.3，两个指标都下降 8.3–8.6，接近 0.1 × 95.6。
- **怎么换算成真实值：**
  - update 阶段 PyTorch 实际分配的峰值 ≈ `max_memory_allocated` − 睡眠池：78.5 − 34.9 ≈ 44（util 0.3 那次：70.0 − 25.4 ≈ 45）。再加上约 1.2 的非 PyTorch 开销，和 §4.6 的估算一致。按 §5 的公式反推，最长那组约 2.5 万 token。
  - `max_memory_reserved` − 睡眠池 ≈ 75：PyTorch 缓存分配器在训练阶段占着的物理显存。每组 logits 尺寸都不同，碎片多，释放的块先留在缓存里，所以 update 阶段 nvidia-smi 可能显示 70 多 GiB，其中约 30 GiB 是可以复用的缓存，不是真实需求。

---

## 8. 换卡时怎么估

update 峰值和卡型、vLLM 设置都无关；rollout 只受 `gpu_memory_utilization` 影响。

| 卡 | rollout | update（micro 32，T ≈ 25k） | 判断 |
|---|---|---|---|
| 48 GB | ≈ 27 | ≈ 44 | 很紧，遇到长 batch 容易 OOM |
| 80 GB | ≈ 39 | ≈ 44 | 够用 |
| 96 GB（现在用的） | ≈ 46 | ≈ 44 | 够用 |

降峰值的办法：

- **`ppo_micro_batch_size_per_gpu=16`**：update 峰值降到约 30，梯度累积从 4 步变成 8 步。
- **`use_dynamic_bsz=True` 加 `ppo_max_token_len_per_gpu=16384`**：每组按 token 数封顶，峰值约 34，而且不再随数据长度波动。
- 上面两种都会轻微改变 loss 在 micro-batch 之间的聚合权重。
- **改代码**：温度为 1.0 时跳过 `_forward_micro_batch` 里的 `div_`，峰值从 4 份 logits 降到 3 份，约少 7 GiB。这一点按代码推断，没有实测。
- **`gpu_memory_utilization` 只影响 rollout。** 每卡 KV cache 最多需要约 4.4 GiB（64 条 × 2,560 token × 28 KiB），大卡上 0.4 很富余；调它不影响 update 峰值。

---

## 9. 相关概念

### 9.1 激活检查点（= 重计算）

激活检查点（activation checkpointing）、梯度检查点（gradient checkpointing，HuggingFace 的叫法）、激活重计算（activation recomputation，Megatron 的叫法）是同一个技术。"检查点"说的是前向时只存少数几个点，"重计算"说的是反向时把没存的重新算出来。它和每 10 步保存的模型存档（checkpoint）不是一回事。

**为什么要存激活。** 反向求梯度时要用到前向的中间结果：一层线性变换 y = Wx，求 W 的梯度要用到输入 x；SiLU、softmax、RMSNorm 这类非线性运算，求导也要用到它们前向时的输入或输出。所以带梯度的前向默认会把每一层的中间结果都留着，等反向用完再释放。

**怎么做：**

```
不开检查点：
  前向  第1层 → 第2层 → … → 第28层     每层的中间结果全部留着
  反向  第28层 → … → 第1层             直接用留着的结果算梯度

开检查点（本代码：每个 decoder 层设一个检查点）：
  前向  第1层 → 第2层 → … → 第28层     每层只留"进入这一层的输入"，中间结果算完就扔
  反向  走到第 k 层时：
          ① 用留下的输入把第 k 层重新前向一遍（这次保留中间结果）
          ② 用这些中间结果算第 k 层的梯度
          ③ 扔掉第 k 层的中间结果，继续算第 k-1 层
```

**效果**（以 2.5 万 token 为例）：

| | 每层、每个 token 存多少 | 28 层合计 |
|---|---|---|
| 不开 | 全部中间结果约 110 KB。大头是 MLP，中间维度 8,960 是隐藏维度 1,536 的 5.8 倍 | 约 72 GiB，放不下 |
| 开 | 只存这一层的输入：1,536 × 2 字节 = 3 KB | 约 2 GiB；重算某一层时临时再多 3–4 GiB |

代价是计算量多约 1/3：原来是前向 1 份加反向约 2 份，共 3 份；现在多一次重算前向，变成 4 份。在 FSDP 下，重算某一层时还要再把这一层的参数从两张卡上拼一次。

**在这份代码里：**

- `enable_gradient_checkpointing=True` 让 `_build_model_optimizer` 调用 HuggingFace 的 `gradient_checkpointing_enable(use_reentrant=False)`，粒度是每个 decoder 层，共 28 个。`use_reentrant=False` 是 PyTorch 目前推荐的实现方式。
- 只在 update_actor 里起作用：HuggingFace 只在训练模式下做检查点；old/ref log-prob 跑在 `no_grad` 下，本来就不存中间结果；vLLM 生成不做反向。
- 管不到 logits：logits 是 28 层之后由 lm_head 算出来的，不在任何检查点范围内，所以 §4.6 的"4 份 logits"不受它影响。

**相关做法（这里都没用）：** Megatron 的选择性重计算只重算"占显存多、计算便宜"的部分；激活 offload 把中间结果搬到 CPU 内存，反向时再搬回来（`enable_activation_offload`，默认关闭）。

### 9.2 ZeRO 的各级

ZeRO 不是一种独立的并行方式，而是**数据并行**的省显存版本。

**普通数据并行（DDP）的浪费。** 每张卡处理不同的数据，但都存一份完整的"模型状态"：参数、梯度、优化器状态。反向后把各卡的梯度求和（all-reduce），每张卡再做一模一样的参数更新。N 张卡就存了 N 份相同的东西。

**ZeRO**（Zero Redundancy Optimizer，零冗余优化器，微软 DeepSpeed 团队提出）把这些模型状态切成 N 份，每张卡只存一份，按切分的内容分三级：

| 级别 | 参数 | 梯度 | 优化器状态 |
|---|---|---|---|
| DDP | 每卡全部 | 每卡全部 | 每卡全部 |
| ZeRO-1 | 每卡全部 | 每卡全部 | **每卡 1/N** |
| ZeRO-2 | 每卡全部 | **每卡 1/N** | **每卡 1/N** |
| ZeRO-3 | **每卡 1/N** | **每卡 1/N** | **每卡 1/N** |

- **ZeRO-1（切优化器状态）**：反向后照常汇总梯度。每张卡只用自己那份优化器状态，更新自己负责的那 1/N 参数，更新完再互相收集（all-gather），让每张卡重新拿到完整的新参数。
- **ZeRO-2（再切梯度）**：汇总梯度改用 reduce-scatter，每张卡只收到自己负责那部分参数的梯度总和，其他部分的梯度发出去就扔掉。其余同 ZeRO-1。
- **ZeRO-3（再切参数）**：平时每张卡只存 1/N 参数。前向算到某一层时先把这一层的参数拼完整（all-gather），算完立刻丢掉借来的部分；反向时再拼一次。每张卡只更新自己那部分，最后也不需要再广播。§2.2 说的"算到第 k 层时两张卡互相交换"就是 ZeRO-3。

**每卡要存多少。** 按 ZeRO 论文的标准算法：混合精度 + Adam 时每个参数占 16 字节，即 bf16 参数 2 + bf16 梯度 2 + fp32 主参数和 m、v 共 12。Ψ 表示参数个数：

| 级别 | 每卡模型状态 | 本模型（Ψ = 15.4 亿，N = 2） | 通信量（DDP 记为 1） |
|---|---|---|---|
| DDP | 16Ψ | 23.0 GiB | 1 |
| ZeRO-1 | 4Ψ + 12Ψ/N | 14.4 | 1 |
| ZeRO-2 | 2Ψ + 14Ψ/N | 12.9 | 1 |
| ZeRO-3 | 16Ψ/N | 11.5 | 约 1.5 |

- 卡越多省得越多：N = 64 时，ZeRO-3 每卡只要 0.25Ψ 字节；只有 2 张卡时最多省一半。
- ZeRO-3 的代价是每次前向、反向都要重新拼参数，通信量约为 DDP 的 1.5 倍；这里每个 micro-batch 都要拼一遍。
- 后续扩展：ZeRO-Offload、ZeRO-Infinity 把优化器状态甚至参数放到 CPU 内存或 NVMe 上，用传输时间换显存；ZeRO++ 压缩通信量。

**FSDP 就是 PyTorch 自己实现的 ZeRO：**

| FSDP 策略 | 相当于 |
|---|---|
| `FULL_SHARD` | ZeRO-3 |
| `SHARD_GRAD_OP` | ZeRO-2 |
| `NO_SHARD` | DDP |
| `HYBRID_SHARD` | 节点内 ZeRO-3，节点间 DDP |

### 9.3 这里用的是哪种

| 组件 | 方式 | 相当于 |
|---|---|---|
| actor（训练） | FSDP `FULL_SHARD`，2 张卡，不 offload | **ZeRO-3** |
| ref | FSDP `FULL_SHARD`，参数放 CPU，用时逐层搬进显存 | ZeRO-3 + 参数 offload |
| vLLM（生成） | 每卡一份完整模型，TP=1 | 不是 ZeRO，就是两个独立的推理副本 |

- `create_device_mesh` 在 `fsdp_size=-1` 时建一维 device mesh，`get_sharding_strategy` 据此选 `FULL_SHARD`；`_build_model_optimizer` 里创建 FSDP 那一行的注释直接写着 `# zero3`。
- 这里 FSDP 存的是 fp32 参数、fp32 梯度、fp32 的 m 和 v，每个参数同样是 16 字节，只是组成为 4 + 4 + 8，而不是论文里的 2 + 2 + 12。全部除以 2，就是每卡 2.9 + 2.9 + 5.8 = 11.5 GiB。
- 如果打开 actor 的 `param_offload` / `optimizer_offload`，verl 会在阶段之间把整份参数或 Adam 状态搬到 CPU、用的时候再搬回来；这和 ZeRO-Offload（把优化器计算本身放到 CPU 上做）不完全一样。
- `strategy=fsdp` 指 FSDP1；换成新版 API `fsdp2`，默认也是 ZeRO-3 语义。

其他并行方式在这里都没用：

| 并行方式 | 切的是什么 | 这里 |
|---|---|---|
| 数据并行（含 ZeRO/FSDP） | 切数据；ZeRO 还切模型状态 | 用了，2 路 |
| 张量并行（TP） | 切每个权重矩阵 | 训练没用；vLLM 的 TP=1 |
| 流水线并行（PP） | 按层切成几段 | 没用 |
| 序列并行（Ulysses） | 切序列长度 | `ulysses_sequence_parallel_size=1`，没用 |

---

## 10. 代码索引

| 内容 | 位置 |
|---|---|
| 分片策略（`FULL_SHARD` = ZeRO-3） | [fsdp_workers.py](../verl/workers/fsdp_workers.py)：`create_device_mesh`、`get_sharding_strategy` |
| actor 以 fp32 加载；ref 以 bf16 加载并强制 `CPUOffload`；开启激活检查点 | 同上：`ActorRolloutRefWorker._build_model_optimizer` |
| 整个 batch 搬进显存；`perf/max_memory_*` 指标 | 同上：`update_actor`、`compute_log_prob`、`compute_ref_log_prob` |
| vLLM 引擎创建（sleep mode、`gpu_memory_utilization`、`free_cache_engine` 断言） | [vllm_rollout_spmd.py](../verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py)：`vLLMRollout.__init__` |
| 每次生成前后的唤醒、权重同步、睡眠 | [fsdp_vllm.py](../verl/workers/sharding_manager/fsdp_vllm.py)：`FSDPVLLMShardingManager.__enter__`、`__exit__`、`update_params` |
| 每个环境步调用一次生成；拼接预测轮；prompt 补齐到 2048 | [rollout_loop.py](../agent_system/multi_turn_rollout/rollout_loop.py)：`TrajectoryCollector.vanilla_multi_turn_loop`、`_append_observation_prediction`、`preprocess_single_sample` |
| 算 old/ref log-prob 前剥掉预测轮；各阶段的顺序 | [ray_trainer.py](../verl/trainer/ppo/ray_trainer.py)：`_strip_wm_for_logprob`、`RayPPOTrainer.fit` |
| 去 padding、logits、`div_(temperature)`；`no_grad`；micro-batch 循环 | [dp_actor.py](../verl/workers/actor/dp_actor.py)：`DataParallelPPOActor._forward_micro_batch`、`compute_log_prob`、`update_policy` |
| flash-attn 交叉熵、熵 | [torch_functional.py](../verl/utils/torch_functional.py)：`logprobs_from_logits`、`entropy_from_logits` |
| `response_length/*` 指标（动作部分与预测轮分开统计） | [metric_utils.py](../verl/trainer/ppo/metric_utils.py)：`compute_data_metrics` |
| 存档时 offload 到 CPU | [fsdp_checkpoint_manager.py](../verl/utils/checkpoint/fsdp_checkpoint_manager.py)：`FSDPCheckpointManager.save_checkpoint` |
| vLLM 的 KV cache 预算 | vLLM 安装包：`vllm/v1/worker/gpu_worker.py` 的 `Worker.determine_available_memory` |
| vLLM 睡眠只释放物理显存 | vLLM 安装包：`vllm/device_allocator/cumem.py` 的 `CuMemAllocator.sleep` |

---

## 11. 问题索引

| 问题 | 见 |
|---|---|
| 显存峰值在哪个阶段、有多大？ | §1、§4.6、§5 |
| "2 卡 FSDP，vLLM TP=1"是什么意思？ | §2.2 |
| vLLM 权重是模型的权重吗？每张卡上有几份模型？ | §2.3 |
| 常驻里有什么？ | §3 |
| 分片 fp32 state_dict 拷贝、KV cache、生成激活是什么？ | §4.2 |
| old log-prob 为什么要剥掉预测轮、为什么不算梯度？"整个 batch + 1 份 logits"指什么？ | §4.3 |
| update_actor 为什么要再前向一次？"激活检查点 + 4 份 logits"是什么？ | §4.6 |
| 激活检查点就是重计算吗？ | §9.1 |
| ZeRO 各级是什么？这里用的是哪个？ | §9.2、§9.3 |
| wandb 的显存指标为什么比卡的容量还大？ | §7 |
| 换成 48 GB 或 80 GB 的卡能跑吗？怎么降峰值？ | §8 |

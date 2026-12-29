# PAW_USE_WEIGHT 通俗讲解：按“下一步用了多少”来分配世界模型损失（V2）

对应脚本：[examples/grpo_trainer/run_alfworld_paw_use_weight_qwen2.5_1.5b.sh](../examples/grpo_trainer/run_alfworld_paw_use_weight_qwen2.5_1.5b.sh)
（不开此开关的对照脚本：[run_alfworld_paw_qwen2.5_1.5b.sh](../examples/grpo_trainer/run_alfworld_paw_qwen2.5_1.5b.sh)）
WebShop 脚本：[run_webshop_fix_goal_split_paw_use_weight_v1_qwen2.5_1.5b.sh](../examples/grpo_trainer/run_webshop_fix_goal_split_paw_use_weight_v1_qwen2.5_1.5b.sh)（默认 V1；对照脚本 [run_webshop_fix_goal_split_paw_qwen2.5_1.5b.sh](../examples/grpo_trainer/run_webshop_fix_goal_split_paw_qwen2.5_1.5b.sh)），与 ALFWorld 的差异见[第 13 节](#13-webshop-适配)。

> **版本说明**：当前默认是 **V2**（`loss_form=mult`：乘性权重 + 梯度预算归一化 + 按 token 平均的注意力）。
> 第一版 **V1**（`loss_form=gce`：用 GCE 指数 q 加权）在 ALFWorld 上效果不如原 PaW，原因分析和复现方法见[第 11 节](#11-v1gce做法实验结果与问题)。

---

## 1. 一句话版本

> 在 PaW 里，模型除了学做动作，还要学“预测下一步会看到什么”（o<sub>t+1</sub>）。
> **PAW_USE_WEIGHT 做的事：看看策略在下一步真正“读”了 o<sub>t+1</sub> 的哪几句话，把世界模型损失的梯度更多地分给这几句话、少分给没人读的句子——而梯度总量和原 PaW 保持一样。**

它只改世界模型（WM）损失里**每个 token 的权重**：不改哪些样本参与 WM 训练，不改 CMAE 的门槛（`p ≤ 0.2`），不改策略损失，也不改奖励。

---

## 2. 先回顾：普通 PaW 在做什么

在 ALFWorld 的每一步 t，策略看到 prompt（任务 + 最近 2 步历史 + 当前观测 o<sub>t</sub>），输出 `<think>…</think><action>…</action>`。PaW 会在这个回复后面**追加一轮对话**：

```
[prompt: 任务 + 历史 + 当前观测 o_t]
[assistant: <think>…</think><action>go to countertop 2</action>]   ← 策略损失 (GRPO)
[user: 请预测执行该动作后的观测]                                      ← 不算损失
[assistant: You arrive at countertop 2. On the countertop 2, …]      ← 世界模型损失 (预测 o_{t+1})
```

- 只有**不确定性高的前 75% 的步**（`selection_ratio=0.75`，按回复 token 的平均负对数概率排序，并去重）才追加这一轮。
- WM 损失用的是 **CMAE**：对每个目标 token，若模型给它的概率 `p ≤ 0.2`，损失为 `1 − p`；若 `p > 0.2`，就认为“已经学得够好了”，损失为 0。
- 再乘一个随组平均奖励自适应的系数 `c`（`reward_adaptive=True`，任务越成功，WM 损失越轻）。

CMAE 对“完全猜不中”的 token 很宽容：`p` 很小时，它对该 token logit 的梯度 `p·(1−p)` 也很小，相当于“学不会就先放一放”。这对噪声、不可预测的内容是好事。V1 曾尝试改变这种宽容（换成 GCE），结果把噪声 token 的梯度也放大了；**V2 保留 CMAE 的形状不动，只调整各 token 分到的权重。**

---

## 3. 核心想法（打个比方）

把 o<sub>t+1</sub> 想象成一份会议纪要，里面有好几句话；你的**复习时间是固定的**（= 原 PaW 的 WM 梯度总量）。
你不知道哪句话重要——但你可以**偷看同事（下一步的策略）读纪要时视线停在哪里**：

- 同事读得多的那句（比如 “you see a apple 1”，因为下一步要 `take apple 1`），多分一些复习时间；
- 同事几乎没看的那句（比如 “a bowl 2”），少分一些；
- **总时间不变**，只是重新分配。

这里的“视线”就是**注意力**，而且按“这句话里**平均每个词**被看了多少”来算，而不是“整句一共被看了多少”——否则长句子只因为词多就会占便宜。

---

## 4. 完整流程

```
 rollout 阶段                         训练阶段 (driver)                        训练阶段 (actor)
┌───────────────────────┐   ┌───────────────────────────────┐   ┌───────────────────────────┐
│① 把观测切成“片段”，    │   │② 算 old_log_prob 时顺便       │   │④ WM 损失：CMAE × w_eff     │
│  给 prompt 里的观测    │──▶│  测：回复对每个片段的注意力    │──▶│  w 先按梯度预算归一化      │
│  token 和 WM 目标 token │   │③ 搬回第 t 行，按 token 平均， │   │⑥ 额外记录梯度诊断指标      │
│  打上片段编号          │   │  排名 → 算出每个片段的权重 w   │   │                           │
└───────────────────────┘   └───────────────────────────────┘   └───────────────────────────┘
```

### ① 切片与打标签（rollout 阶段）

**切片**（[paw_obs_segments.py](../agent_system/multi_turn_rollout/paw_obs_segments.py) 的 `split_obs_segments`）：按 `. , ; : ! ? 换行` 把观测切成若干片段，最多 64 段（`max_segments`，多出的并入最后一段）。例如（括号里是 Qwen2.5 分词后的 token 数）：

```
"You arrive at countertop 2. On the countertop 2, you see a apple 1, a bowl 2, and a spoon 1."
 → [0] "You arrive at countertop 2."   (8)
   [1] " On the countertop 2,"         (7)
   [2] " you see a apple 1,"           (7)
   [3] " a bowl 2,"                    (5)
   [4] " and a spoon 1."               (6)
```

ALFWorld 的观测天然是“一个物体一个逗号”，所以一段往往就对应一个物体或一个事实。WebShop 改为按 `[SEP]` 切、搜索结果中的一个商品（ASIN、标题、价格）合为一段，见[第 13 节](#13-webshop-适配)。

**打两种标签**（同一套切法，保证编号能对上）：

- **读取端**：每一步 s 的 prompt 中，给**当前观测 o<sub>s</sub>** 的 token 标 `1..64`，给**最近一条历史观测 o<sub>s−1</sub>** 的 token 标 `65..128`，其余 token 标 0 → `wm_use_seg_ids`。
- **预测端**：在追加的 WM 回答里，给 o<sub>t+1</sub> 的每个 token 标上它属于第几段 → `wm_tgt_seg_resp`。

同时记下每步 `<action>` 里的动作文本（仅用于诊断，见 ⑥）。

### ② 测注意力（算 old_log_prob 时顺带完成）

PPO/GRPO 本来就要做一次无梯度前向来算 `old_log_prob`。开启本功能后，这次前向会挂上一个“探针”（[paw_obs_use_probe.py](../verl/workers/actor/paw_obs_use_probe.py)）：

- 只看**最后 25% 的层**（`layer_frac=0.25`；Qwen2.5-1.5B 共 28 层，即最后 7 层）；
- **查询方**：该步回复的全部 token（think + action），不含追加的 WM 轮；
- **被看方**：prompt 和回复里它之前的所有 token；
- 对各层、各头、各查询 token 的注意力分布取平均，再把落在每个片段上的概率**加起来**（片段总量）。

结果是每行一个 128 维向量：前 64 维是“对当前观测各片段的注意力”，后 64 维是“对上一条历史观测各片段的注意力”。

> 为什么要“探针”？训练用的是 flash-attention，它不会输出注意力矩阵。探针在注意力层入口处用 hook 拿到输入，自己重算一遍 Q、K（含 RoPE）和 softmax，**不改变模型的正常前向结果**。它的开销记在 `timing_s/paw_use_probe`。

### ③ 搬回第 t 行，按 token 平均，排名，算出权重 w

关键的对齐关系：**第 t 行要预测的 o<sub>t+1</sub>，会在后面被读两次**：

| 谁在读 o<sub>t+1</sub> | 在它的 prompt 里扮演什么 | 取哪部分注意力 |
|---|---|---|
| 第 t+1 步的回复 | 当前观测 | 前 64 维 → `u1` |
| 第 t+2 步的回复 | 最近一条历史观测 | 后 64 维 → `u2` |

于是（[paw_use_weight.py](../verl/trainer/ppo/paw_use_weight.py) 的 `compute_paw_use_token_q`）：

1. 通过 `(traj_uid, step_idx)` 找到同一条轨迹的第 t+1、t+2 行；
2. **按 token 平均**（`mass_norm=token`）：把每个片段的注意力总量除以该片段在读取行 prompt 里的 token 数（由 `wm_use_seg_ids` 统计），得到“平均每个 token 被看了多少”；
3. 每个片段的“使用量”：`use = u1/n + γ·u2/n`（`γ = gamma = 0.5`，历史里的读取打个折）；
4. **片段太少就不加权**：如果这条观测少于 `min_segments = 2` 段（比如 “Nothing happens.” 只有 1 段），没有可比较的对象，整行保持 `w = 1`；
5. **在这一条观测内部排名**，把名次缩放到 `r ∈ [0, 1]`：最受关注的片段 `r = 1`，最不受关注的 `r = 0`（并列取平均名次）。只用排名、不用绝对值，是因为不同步之间注意力总量差别很大；
6. 片段的权重：

   ```
   w = 1 + β · w_amp · (2r − 1)
   ```

   `w_amp = 0.5`、`β = 1` 时：最受关注的片段 `w = 1.5`，最不受关注的 `w = 0.5`，中间线性插值，**各片段平均为 1**；
7. 片段内的每个 token 都用该片段的 w。不属于任何片段的 token（如结尾的 `<|im_end|>`）`w = 1`。

**以下情况这一行全部退回 `w = 1`（即原 PaW）**：该步是轨迹最后一步（没有第 t+1 行）；WM 目标的分词与片段对不齐；第 t+1、t+2 步都没测到这条观测的注意力（例如在 prompt 中定位失败）；片段数少于 `min_segments`。

### ④ 损失：CMAE × 归一化后的权重

[core_algos.py](../verl/trainer/ppo/core_algos.py) 的 `compute_world_model_loss` 新增了 `token_weight` 参数：

```
原 PaW (CMAE):  loss = c · (1 − p)         · 1[p ≤ 0.2]
V2:             loss = c · w_eff · (1 − p) · 1[p ≤ 0.2]

w_eff = w · Σ(c·g·m) / Σ(c·g·w·m)       g = p·(1−p)，m = 1[p ≤ 0.2]
                                         求和范围：当前 micro-batch 的全部 WM 目标 token
```

- `w ≡ 1` 时 `w_eff ≡ 1`，与原 PaW **完全相同**。
- 门槛 `1[p ≤ 0.2]` 不变：已经学会（`p > 0.2`）的 token 仍然不产生损失。
- w、w_eff 都是常数（detach），注意力本身不接收梯度；奖励自适应系数 c、按 token 平均的聚合方式都保持不变。
- 归一化的含义和作用见[第 6 节](#6-梯度预算归一化是什么为什么需要)。

### ⑤ β 预热

`β` 从 0 线性升到 `beta_max`，用时 `warmup_ratio × 总步数`。本脚本训练集 16 条、batch 16，每个 epoch 1 步，共 160 步，所以预热 16 步：

| global step | 1 | 5 | 9 | ≥17 |
|---|---|---|---|---|
| β | 0（等同原 PaW） | 0.25 | 0.5 | 1.0 |

预热的原因：训练初期模型的注意力模式还不稳定，先让它按原 PaW 跑一段。

### ⑥ 诊断

actor 端用解析公式（不额外反向传播）计算“加权前后梯度分给了谁”，driver 端统计注意力信号本身的质量，指标见[第 9 节](#9-看哪些指标)。

---

## 5. 一个完整的小例子

第 t 步动作是 `go to countertop 2`，WM 目标 o<sub>t+1</sub> 被切成 5 段；第 t+1 步动作是 `take apple 1 from countertop 2`。假设测到的注意力如下（**注意力数值为示意**，token 数是真实分词结果）：

| 片段 | token 数 | use 总和 | use / token | r（V1：按总和） | r（V2：按 token 平均） | w（β = 1） |
|---|---|---|---|---|---|---|
| You arrive at countertop 2. | 8 | 0.0400 | 0.0050 | 0.75 | 0.50 | 1.00 |
| On the countertop 2, | 7 | 0.0385 | 0.0055 | 0.50 | 0.75 | 1.25 |
| **you see a apple 1,** | 7 | 0.0700 | **0.0100** | 1.00 | **1.00** | **1.50** |
| a bowl 2, | 5 | 0.0150 | 0.0030 | 0.00 | 0.25 | 0.75 |
| and a spoon 1. | 6 | 0.0168 | 0.0028 | 0.25 | 0.00 | 0.50 |

- `apple 1` 那一段权重最高（1.5），`and a spoon 1.` 最低（0.5）。
- 注意第 1、2 行和第 4、5 行：按**总和**排名时，更长的片段（8 个 token 的 “You arrive…”、6 个 token 的 “and a spoon 1.”）排在前面；按**每 token 平均**排名后顺序反过来。V1 实测中，排名和片段长度的相关系数高达 0.62，这就是 V2 改成按 token 平均的原因。
- 前三段都提到了下一步动作里的 `countertop 2` 或 `apple 1`，会被标成“关键片段”。这个标记只用于统计注意力是否真的偏向动作相关内容，不参与计算 w。
- 这里的 w 还不是最终权重，还要经过第 6 节的归一化。

---

## 6. 梯度预算归一化：是什么，为什么需要

### 是什么

CMAE 只对 `p ≤ 0.2` 的 token（下称 **active token**）产生梯度，这类 token 大约只占 WM token 的 3%。一个 micro-batch 里的 active token 恰好落在哪些片段上是随机的：如果碰巧大多落在高权重片段上，直接乘 w 会让这一批的 WM 梯度比原 PaW 大；落在低权重片段上则会变小。

归一化就是：**在每个 micro-batch 里给所有 w 乘同一个系数，使 active token 上“按梯度大小加权”的平均权重等于 1**。这样 target logit 上的梯度总和与原 PaW 完全相同，变的只是分配。

接着第 5 节的例子，假设某个 micro-batch 里有 4 个 active token（c = 1）：

| active token | 所在片段 | p | g = p(1−p) | w | w_eff = w × 1.113 | 梯度 g·w_eff |
|---|---|---|---|---|---|---|
| apple | you see a apple 1, | 0.10 | 0.0900 | 1.50 | 1.669 | 0.1502 |
| 1 | you see a apple 1, | 0.05 | 0.0475 | 1.50 | 1.669 | 0.0793 |
| bowl | a bowl 2, | 0.15 | 0.1275 | 0.75 | 0.835 | 0.1064 |
| spoon | and a spoon 1. | 0.20 | 0.1600 | 0.50 | 0.556 | 0.0890 |
| **合计** | | | **0.4250** | | | **0.4250** |

- 系数 = Σg / Σ(g·w) = 0.4250 / 0.3819 ≈ 1.113；归一化后梯度总和仍是 0.4250，与原 PaW 相同。
- `apple 1` 片段在 WM 梯度中的占比：原 PaW 为 (0.0900 + 0.0475) / 0.425 ≈ **32%**，V2 为 (0.1502 + 0.0793) / 0.425 ≈ **54%**。

### 为什么需要

1. **只改一个变量**：V1 同时改了“梯度分给谁”和“梯度总量”（平均放大约 3 倍），无法判断效果来自哪一个。归一化后总量与 PaW 相同，V2 与 PaW 的差别只来自分配——效果变好就说明 use 信号挑对了 token，变差就是这个信号本身的问题。
2. **避免 V1 的失败方式**：WM 相对策略损失的强度不变，不会出现几十到几百倍的梯度尖峰，也不会因此抬高 policy entropy。
3. **参数职责清楚**：`loss_coefficient` 管 WM 整体有多强，`w_amp` 只管分配有多集中。

**副作用**：如果某个 micro-batch 的 active token 全在低权重片段上（比如 w 都是 0.5），系数就是 2，结果正好退回原 PaW。这是有意为之：没有高 use 的 token 可以倾斜时就不做改变。系数记为 `actor/paw_use_w_norm`。

---

## 7. 参数一览

| 脚本变量 | 配置项 `actor_rollout_ref.actor.paw.use_weight.*` | 本脚本取值 | 含义 |
|---|---|---|---|
| `PAW_USE_WEIGHT` | `enabled` | `True` | 总开关；关掉就是原 PaW |
| `PAW_WEIGHT_MODE` | `weight_mode` | `attention` | 名次 r 怎么来，见第 8 节 |
| `PAW_LOSS_FORM` | `loss_form` | `mult` | `mult`：V2 乘性权重；`gce`：V1 |
| `PAW_W_AMP` | `w_amp` | `0.5` | 权重幅度，归一化前 `w ∈ [1 − w_amp, 1 + w_amp]`，范围 [0, 1)；仅 `mult` |
| `PAW_MASS_NORM` | `mass_norm` | `token` | `token`：按每 token 平均；`sum`：按片段总和（V1，有长度偏差） |
| `PAW_MIN_SEGMENTS` | `min_segments` | `2` | 片段数少于此值的观测不加权 |
| `PAW_Q_MIN` | `q_min` | `0.3` | 仅 `gce`：最受关注片段的 q |
| `PAW_BETA_MAX` | `beta_max` | `1.0` | 强度上限，范围 [0, 1]；0 = 只记录诊断、不改损失 |
| `PAW_USE_WARMUP` | `warmup_ratio` | `0.1` | β 预热占总步数的比例 |
| （脚本未暴露） | `gamma` | `0.5` | t+2 步（历史读取）的权重 |
| （脚本未暴露） | `layer_frac` | `0.25` | 取最后多少比例的层测注意力 |
| （脚本未暴露） | `max_segments` | `64` | 每条观测最多切几段 |
| （脚本未暴露） | `log_examples_n` / `log_examples_freq` | `4` / `10` | 每 10 步记录 4 条样例 |

除 `PAW_USE_WEIGHT`（脚本里写死为 `True`）外，脚本变量都可在命令行前覆盖，例如 `PAW_WEIGHT_MODE=shuffle bash examples/grpo_trainer/run_alfworld_paw_use_weight_qwen2.5_1.5b.sh`。
未暴露的参数，在脚本的 `python3 -m verl.trainer.main_ppo` 命令中加一行即可，如 `actor_rollout_ref.actor.paw.use_weight.gamma=0.3 \`。

实验名会自动带上后缀（含 `mass_norm` 与 `min_segments`）：V2 为 `…_useattention_mult_token_ms2_a0.5_b1.0_<时间戳>`，V1 为 `…_useattention_gce_token_ms1_q0.3_b1.0_<时间戳>`（webshop 脚本另有 `_fixsplit` 段，gigpo 脚本前缀为 `gigpo_paw_`）。

**启用前提**（不满足会在启动时报错）：`paw.loss_type=cmae`、`use_remove_padding=True`、`ulysses_sequence_parallel_size=1`、环境为 ALFWorld 或 WebShop（即 `paw_obs_segments.OBS_PROFILES` 中有配置的环境）。

---

## 8. 对照实验怎么做

`weight_mode` 的后三个选项都是对照组，只改变“名次 r 从哪来”，其他一切不变：

| 模式 | r 的来源 | 在 V2 下的含义 / 用来回答的问题 |
|---|---|---|
| `attention` | 真实的注意力名次 | 主方法 |
| `shuffle` | 把名次随机打乱 | 同样的权重分布，但分给随机片段 → **按注意力“挑对”重点是否重要？（最关键的对照）** |
| `reverse` | `r → 1 − r` | 故意偏向最不受关注的片段 → 方向反了会不会变差？ |
| `uniform` | 所有片段 r = 0.5 | V2 下 `w ≡ 1`，损失与原 PaW **完全一致**（探针照常运行）→ 代码一致性检查 |

另外 `PAW_BETA_MAX=0` 时同样 `w ≡ 1`，效果与 `uniform` 相同，是“只观察、不干预”的基线。

推荐的一组实验：

```bash
# V2 主方法
bash examples/grpo_trainer/run_alfworld_paw_use_weight_qwen2.5_1.5b.sh
# 随机重分配对照
PAW_WEIGHT_MODE=shuffle bash examples/grpo_trainer/run_alfworld_paw_use_weight_qwen2.5_1.5b.sh
# （可选）一致性检查：曲线应与原 PaW 重合
PAW_WEIGHT_MODE=uniform bash examples/grpo_trainer/run_alfworld_paw_use_weight_qwen2.5_1.5b.sh
```

---

## 9. 看哪些指标

**driver 端 `paw_use/*`**（每步一次，整个 batch）：

| 指标 | 含义 / 期望 |
|---|---|
| `beta` | 当前 β |
| `signal_row_ratio` | 有 WM 目标的行中，拿到有效注意力信号的比例（**包含**因片段太少而不加权的行） |
| `neutral_row_ratio` | 拿到信号但片段数少于 `min_segments`、保持 `w = 1` 的比例。真正被加权的比例 = `signal_row_ratio − neutral_row_ratio` |
| `t2_row_ratio` | 拿到了 t+2 信号的比例 |
| `segments_per_obs` | WM 目标平均片段数 |
| `w_token_mean` / `w_token_std` | 目标 token 上（归一化前）w 的均值 / 标准差；仅 `mult` |
| `q_token_mean` / `lowq_token_ratio` | 目标 token 的平均 q / q < 0.99 的比例；仅 `gce` |
| `rank_ntok_spearman` | 观测内部“名次 vs 片段 token 数”的平均相关系数。**V1 约 +0.6（长度偏差），V2 期望接近 0**；若明显为负，说明短片段（标点占比高）反过来占了便宜 |
| `rank_pos_spearman` | “名次 vs 片段位置”的相关系数。V1 约 −0.5（越靠前越受关注）；按 token 平均**不能**消除位置偏差，需要关注 |
| `usage_top1_share` | 最受关注片段占整条观测 use 的比例，越大说明注意力越集中 |
| `t1_t2_spearman` | t+1 与 t+2 两次读取的排名相关性 |
| `key_seg_ratio` | 被下一步动作提到的实体所在片段（“关键片段”）的占比 |
| `key_seg_rank` | 关键片段的平均名次；**明显 > 0.5 说明注意力确实偏向动作相关内容** |
| `key_top1_hit` | 注意力第一名恰好是关键片段的比例 |
| `obs_attn_mass_cur` / `obs_attn_mass_hist` | 回复对当前观测 / 最近历史观测的注意力总量（未按 token 平均） |
| `locate_fail_ratio` / `tgt_align_fail_ratio` / `seg_truncated_ratio` | 健康检查，应接近 0 |

> 注意：V2 的 `key_seg_rank`、`key_top1_hit`、`usage_top1_share`、`t1_t2_spearman` 只统计被加权的行（片段数 ≥ `min_segments`），和 V1 的数值不能直接比较。

**actor 端 `actor/paw_use_*`**（解析计算，无额外反向传播）：

| 指标 | 含义 / 期望 |
|---|---|
| `grad_ratio_vs_cmae` | 加权后梯度总量 ÷ CMAE 梯度总量。**V2 按构造恒等于 1**，是自检项；V1 约 3，且有尖峰 |
| `key_grad_share` vs `key_grad_share_cmae` | 关键 token 在 WM 梯度中的占比，加权后 vs 原 PaW；两者之差就是重新分配的实际效果 |
| `w_norm` | 归一化系数；> 1 说明这批 active token 多在低权重片段上 |
| `w_active_mean` | 归一化前 active token 上的平均 w；> 1 说明难 token 集中在高 use 片段上 |
| `q_active_mean` | 仅 `gce`：active token 上的平均 q |
| `key_logprob` / `nonkey_logprob` | 关键 / 非关键 token 的平均 log p |
| `key_active_ratio` | 关键 token 中仍未学会（p ≤ 0.2）的比例 |

**训练健康度**：`actor/entropy_loss` 应和原 PaW 同步下降（V1 在 β 升满后 entropy 不降反升）。

**耗时**：`timing_s/paw_use_probe`（探针）、`timing_s/paw_use_map`（对齐与排名）。

**样例**：每 10 步随机抽 4 条，写入 `checkpoints/<project>/<experiment>/paw_use_examples.jsonl`，同时作为 wandb 表格 `paw_use/examples`。每行形如：

```
[r=1.00 w=1.50 *] you see a apple 1,
[r=0.00 w=0.50]   and a spoon 1.
```

`*` 表示关键片段；`gce` 模式下显示 `q=` 而不是 `w=`。可以直接肉眼检查“注意力挑的重点”是否合理。

---

## 10. 限制与注意事项

- **只支持 ALFWorld 和 WebShop**：两者的 prompt 都用 `"current observation is: "` 标出当前观测，历史都写成 `[Observation k: '…', Action k: …]`；其他环境需要在 `OBS_PROFILES` 里补上切片、定位和实体抽取。
- **只统计两次读取**：t+1 的当前观测和 t+2 的最近一条历史；更早的历史读取不计入。
- **注意力来自当前（更新前的）策略**，每步重新测，因此“谁重要”会随训练变化。
- **注意力只是“使用量”的代理**：高注意力不一定等于因果上重要。`key_seg_rank`、`key_top1_hit` 和 `shuffle` 对照就是用来检验这一点的。
- **V2 只在“难 token”之间重新分配**：门槛仍是 `p ≤ 0.2`。V1 数据显示关键 token 99% 以上已经 `p > 0.2`（它们多是对动作的复述，很容易预测），所以 V2 不会让模型对已学会的关键 token 继续学，而是让“下一步会读的片段里的难 token”分到更多梯度。
- **按 token 平均只去掉了长度偏差**：位置偏差（越靠前越受关注）仍在，看 `rank_pos_spearman`。每个片段结尾都有 1 个标点 token，短片段中标点占比更高，可能带来反向偏差，看 `rank_ntok_spearman` 是否明显为负。
- **大量观测不参与加权**：V1 抽样中约 59% 的 WM 目标只有 1 个片段（多为 “Nothing happens.”），V2 对这些行保持 `w = 1`，看 `neutral_row_ratio`。
- **归一化在每个 micro-batch 内进行**，不同 micro-batch 的系数不同；每个 micro-batch 的 WM 梯度总量都等于原 PaW。
- 探针会在最后 7 层上额外算一次 Q·K，增加 old_log_prob 阶段的耗时和显存。

---

## 11. V1（GCE）：做法、实验结果与问题

### 做法

V1 用广义交叉熵（GCE）的指数 q 代替权重：

```
q    = 1 − (1 − q_min) · β · r          （q_min = 0.3：最受关注片段 q = 0.3，最不受关注 q = 1）
loss = (1 − p^q) / q · 1[p ≤ 0.2]       （q = 1 即 CMAE，q → 0 趋近交叉熵）
```

对目标 token logit 的梯度从 CMAE 的 `p·(1−p)` 变成 `p^q·(1−p)`，放大倍数为 `p^(q−1)`——**只由 p 决定**，p 越小放大越多：

| 模型给目标 token 的概率 p | q = 1（CMAE） | q = 0.65 | q = 0.3 |
|---|---|---|---|
| 0.80 | 1× | 1.08× | 1.17× |
| 0.20 | 1× | 1.8× | 3.1× |
| 0.05 | 1× | 2.9× | 8.1× |
| 0.01 | 1× | 5.0× | 25× |
| 0.0001 | 1× | 25× | 631× |

### 实验结果（ALFWorld，Qwen2.5-1.5B，除 use_weight 外配置相同）

wandb 项目 `verl_agent_alfworld_qwen2.5_1.5b`：V1 为 run `yf9n099x`，原 PaW 为 run `tlekmogo`（另一个 PaW seed `bc5n1qhf` 跑到 step 23，前期曲线与 `tlekmogo` 一致）。

| | V1（GCE） | 原 PaW |
|---|---|---|
| val success @20 / @80 / 最终 | 0.055 / 0.49 / 0.766 | 0.234 / 0.66 / 0.844 |
| 训练 success，step 20–25 | 0 – 0.016 | 0.06 – 0.24 |
| policy entropy @25 | 1.16（不降反升） | 0.71 |
| 回复长度（不含 WM 轮） | ≈ 100 | ≈ 80 |

step 1–10（β 很小）两者基本一致；β 升满（step 17）后 entropy 差距迅速拉大，step 20–32 训练成功率几乎归零，之后虽然恢复，但始终落后。

### 为什么变差

1. **WM 梯度整体变大，且集中在最难预测的 token 上**：85% 的目标 token q < 1，平均 q ≈ 0.63，相当于把整个 WM 损失推向交叉熵；`grad_ratio_vs_cmae` 常态约 3–3.7，并出现 202×（step 24）、62×（step 37）等尖峰，正好落在训练崩溃的区间。按交叉熵去拟合不可预测的目标，会让模型的输出分布变平，策略 entropy 随之降不下来。
2. **关键 token 基本不参与**：`key_active_ratio` 从 0.15 很快降到 < 0.01——关键片段多是对动作的复述，早已 `p > 0.2`，被 CMAE 门槛挡掉，调低它们的 q 不起作用；`key_grad_share` 只比 CMAE 高 1–2 个百分点。
3. **单片段观测也被修改**：约 59% 的 WM 目标只有 1 个片段，名次固定为 0.5，q 固定为 0.65，与注意力无关。
4. **排名主要反映长度和位置**：按片段总和排名时，名次与片段长度的 Spearman 相关约 0.62，与位置约 −0.49。

### V2 的对应修改

| V1 的问题 | V2 的做法 |
|---|---|
| GCE 放大由 p 决定，WM 梯度总量变大、有尖峰 | 乘性权重 + 梯度预算归一化（`loss_form=mult`） |
| 单片段观测也被修改 | `min_segments=2`，片段太少的行保持 `w = 1` |
| 按片段总和排名，长度偏差 | 按每 token 平均（`mass_norm=token`） |
| — | CMAE 门槛保持 0.2，原 PaW 不变 |

### 复现 V1

```bash
PAW_LOSS_FORM=gce PAW_MASS_NORM=sum PAW_MIN_SEGMENTS=1 \
    bash examples/grpo_trainer/run_alfworld_paw_use_weight_qwen2.5_1.5b.sh
```

或直接用 V1 专用脚本 [run_alfworld_paw_use_weight_v1_qwen2.5_1.5b.sh](../examples/grpo_trainer/run_alfworld_paw_use_weight_v1_qwen2.5_1.5b.sh)。该脚本写死 `gce` 与 `min_segments = 1`，当前版本把 `mass_norm` 改为 `token`（实验名含 `_<mass_norm>_ms<min_segments>` 便于区分 run），需要复现原始 sum 版 V1 时把脚本里的 `PAW_MASS_NORM` 改回 `sum` 即可。该脚本默认从中断的 V1 run 的 `global_step_130` 续训；`RESUME_CKPT=none` 为从头训练，`RESUME_CKPT=<.../global_step_N>` 可续训其他 checkpoint。续训时 ALFWorld 的训练 / 验证游戏顺序会快进到断点（`ray_trainer._fast_forward_envs`），与不中断训练看到的游戏一致。

---

## 12. 代码索引

| 步骤 | 位置 |
|---|---|
| 配置默认值 | [ppo_trainer.yaml](../verl/trainer/config/ppo_trainer.yaml) 中 `paw.use_weight` |
| 启动时参数检查 | [ray_trainer.py:598](../verl/trainer/ppo/ray_trainer.py#L598) `use_config` 校验 |
| ① 各环境的切片、定位、实体抽取 | [paw_obs_segments.py:185](../agent_system/multi_turn_rollout/paw_obs_segments.py#L185) `OBS_PROFILES` |
| ① WebShop 切片 | [paw_obs_segments.py:74](../agent_system/multi_turn_rollout/paw_obs_segments.py#L74) `split_webshop_obs_segments` |
| ① prompt 打标签 | [rollout_loop.py:99](../agent_system/multi_turn_rollout/rollout_loop.py#L99) `_add_use_source_seg_ids` |
| ① WM 目标打标签 | [rollout_loop.py:205](../agent_system/multi_turn_rollout/rollout_loop.py#L205) `_append_observation_prediction` |
| ② 触发探针 | [ray_trainer.py:1761](../verl/trainer/ppo/ray_trainer.py#L1761) → [dp_actor.py:297](../verl/workers/actor/dp_actor.py#L297) `compute_log_prob` |
| ② 注意力探针 | [paw_obs_use_probe.py](../verl/workers/actor/paw_obs_use_probe.py) |
| ③ 统计片段 token 数、对齐、排名、算 w | [ray_trainer.py:1456](../verl/trainer/ppo/ray_trainer.py#L1456) `_apply_paw_use_weight` → [paw_use_weight.py:72](../verl/trainer/ppo/paw_use_weight.py#L72) `compute_paw_use_token_q` |
| ④ 梯度预算归一化 | [core_algos.py:743](../verl/trainer/ppo/core_algos.py#L743) `normalize_wm_token_weight` |
| ④ 加权 CMAE / GCE 损失 | [core_algos.py:765](../verl/trainer/ppo/core_algos.py#L765) `compute_world_model_loss` |
| ④ actor 端接入 | [dp_actor.py:549](../verl/workers/actor/dp_actor.py#L549) |
| ⑤ β 预热 | [paw_use_weight.py:41](../verl/trainer/ppo/paw_use_weight.py#L41) `paw_use_beta` |
| ⑥ 梯度诊断 | [paw_use_weight.py:278](../verl/trainer/ppo/paw_use_weight.py#L278) `compute_paw_use_actor_metrics` |
| 单元测试 | [tests/trainer/ppo/test_paw_use_weight.py](../tests/trainer/ppo/test_paw_use_weight.py) |

---

## 13. WebShop 适配

对应脚本：[run_webshop_fix_goal_split_paw_use_weight_v1_qwen2.5_1.5b.sh](../examples/grpo_trainer/run_webshop_fix_goal_split_paw_use_weight_v1_qwen2.5_1.5b.sh)（不开此开关的对照脚本：[run_webshop_fix_goal_split_paw_qwen2.5_1.5b.sh](../examples/grpo_trainer/run_webshop_fix_goal_split_paw_qwen2.5_1.5b.sh)）。

探针、对齐、排名、损失、预热、诊断与 ALFWorld 完全相同。按环境区分的只有三处，都在 [paw_obs_segments.py](../agent_system/multi_turn_rollout/paw_obs_segments.py) 的 `OBS_PROFILES` 里：

| | ALFWorld | WebShop |
|---|---|---|
| 切片 | 按标点切（`split_obs_segments`） | 按 `[SEP]` 切，商品整行合为一段（`split_webshop_obs_segments`） |
| 在 prompt 中定位 | `locate_marked_obs`：两个环境的模板都写作 `…current observation is: {obs}`，历史都写成 `[Observation k: '{obs}', Action k: …]` | 同左 |
| 关键片段（只用于诊断） | 下一步动作和片段中都出现的 `apple 1` 类实体 | 下一步 `click[X]` 点中的元素所在的段 |

### 切片规则

WebShop 的观测（`WebshopEnvironmentManager.format_obs` 的输出）是用 ` [SEP] ` 连起来的一串带单引号的条目。按标点切会把 `'$15.99'` 从小数点处切开，把带逗号的商品标题切成好几段，所以 WebShop 的切法是：

1. 按 ` [SEP] ` 切成条目；
2. 条目是 ASIN（`B` 加 9 位大写字母或数字，如 `'B09KP78G37'`）时，它和后面最多两个条目（标题、价格）合成一个**商品行**；遇到下一个 ASIN 时提前结束；
3. 其余条目各成一段；
4. **段与段之间的 ` [SEP] ` 不属于任何段**：这些 token（Qwen2.5 分成 ` [`、`SEP`、`]` 三个）的片段编号为 0，权重保持 1，也不计入注意力量；商品行内部的 `[SEP]` 算在这一行里。

搜索结果页的例子：

```
'Back to Search' [SEP] 'Page 1 (Total results: 50)' [SEP] 'Next >' [SEP] 'B09KP78G37' [SEP] 'Women's Long Sleeve Shirt, Blue, X-Large' [SEP] '$15.99' [SEP] 'B07XYZ1234' [SEP] …
 → [0] 'Back to Search'
   [1] 'Page 1 (Total results: 50)'
   [2] 'Next >'
   [3] 'B09KP78G37' [SEP] 'Women's Long Sleeve Shirt, Blue, X-Large' [SEP] '$15.99'
   [4] 'B07XYZ1234' [SEP] 'Men's Shirt' [SEP] '$10.0 to $12.5'
   …（一页 10 个商品，共 13 段）
```

商品页每个条目一段（`'size'`、`'small'`、`'medium'`、标题、`'Price: $15.99'`、`'Rating: N.A.'`、`'Description'`、…、`'Buy Now'`）。搜索页 `'Search'` 只有 1 段。

**为什么按商品整行切**：动作 `click[b09kp78g37]` 会逐字抄写 ASIN。如果 ASIN 单独成段，它会因为“被抄”而拿到很高的注意力，真正用来做决定的标题和价格却不一定跟着受益。整行合并后，被读的是“这件商品”，标题和价格随整行一起加权。

### 关键片段

`click[X]` 中的 X（转小写）等于某一段中的某个条目（去掉引号、转小写），这一段就是关键片段：点击 ASIN 时是整个商品行，点击选项、`Next >`、`Buy Now` 等时是对应的条目。`search[…]` 的关键词来自任务指令，不对应观测中的任何段。和 ALFWorld 一样，关键片段只用于 `key_seg_rank`、`key_grad_share` 等诊断，不参与计算权重。

### 脚本默认值与实验

WebShop 脚本默认用 **V1（GCE）**：`PAW_LOSS_FORM=gce`、`PAW_MASS_NORM=sum`、`PAW_MIN_SEGMENTS=1`、`PAW_Q_MIN=0.3`。其余参数与 ALFWorld 脚本相同（β 用前 10% 的步数预热，共 160 步）。

```bash
# V1 主方法（默认）
bash examples/grpo_trainer/run_webshop_fix_goal_split_paw_use_weight_v1_qwen2.5_1.5b.sh
# 随机重分配对照
PAW_WEIGHT_MODE=shuffle bash examples/grpo_trainer/run_webshop_fix_goal_split_paw_use_weight_v1_qwen2.5_1.5b.sh
# 一致性检查：q ≡ 1，损失与原 PaW 相同（探针和诊断照常运行）
PAW_BETA_MAX=0 bash examples/grpo_trainer/run_webshop_fix_goal_split_paw_use_weight_v1_qwen2.5_1.5b.sh
# 换成 V2
PAW_LOSS_FORM=mult PAW_MASS_NORM=token PAW_MIN_SEGMENTS=2 bash examples/grpo_trainer/run_webshop_fix_goal_split_paw_use_weight_v1_qwen2.5_1.5b.sh
```

- gce 下 `uniform` **不等于**原 PaW（所有片段 r = 0.5，q = 0.65），一致性检查要用 `PAW_BETA_MAX=0`。
- V1 在 ALFWorld 上出现的问题（第 11 节：WM 梯度平均放大约 3 倍且有尖峰，entropy 不降反升）在 WebShop 上可能重现。重点看 `actor/paw_use_grad_ratio_vs_cmae` 和 `actor/entropy_loss`，必要时换 V2。

### 注意事项

- **V1 的另外两个已知问题在 WebShop 上同样存在**：一是按片段总和排名（`mass_norm=sum`）偏向长片段。商品行通常有 40 个以上 token，导航按钮只有 5 个左右，所以名次会明显偏向商品行，看 `rank_ntok_spearman`。二是 `min_segments=1` 时，只有 1 段的观测（如 `'Search'` 页）也会被统一改成 q = 0.65。
- **有时拿不到 t+2 信号**：prompt 超过 13000 字符时，`build_text_obs` 会退回不带历史的 `WEBSHOP_TEMPLATE_NO_HIS`。这一步读不到上一条观测，会计入 `locate_fail_ratio`；当前观测仍正常打标签。
- **拷贝偏差只靠整行合并来缓解**：查询方仍是整个回复（think + action）。动作逐字抄写 ASIN 时，看的多半是 prompt 末尾可选动作列表里的 `'click[b09…]'`（这部分不打标签），而且 think token 占了查询的大部分。如果样例表显示注意力仍集中在被点击的商品行上、与 think 的内容无关，再考虑把 `<action>` 内的 token 从查询中去掉。
- **片段可能被截断**：选项特别多的商品页，`max_segments=64` 可能不够，看 `seg_truncated_ratio`。
- 第 9 节的指标在 WebShop 上同样适用；`segments_per_obs` 通常比 ALFWorld 大（搜索结果页有 13 段）。

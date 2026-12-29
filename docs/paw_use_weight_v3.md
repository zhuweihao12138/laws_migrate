# PAW_USE_WEIGHT v3：用未来 action 的 token 注意力分配 observation 学习强度

本文定义 **PAW_USE_WEIGHT v3**。v3 的目标是解决 observation CE 在持续学习中产生过大、过杂梯度的问题：只让后续 action 真正使用过的 observation 内容产生较强的世界模型学习信号。

v3 是对当前 v1/v2 片段方法的重新设计。它不再把 observation 切成句子或片段，也不再使用 `mass_norm=sum/token`、`cmae_threshold`、`PAW_SELECTION_RATIO`、`reward_adaptive` 或 `gamma` 来决定 observation 的使用权重。v3 使用每个 observation token 的 attention，并用一个使用强度感知的鲁棒损失替代普通 observation CE。所有候选 WM 目标都保留，是否产生有效学习信号由 $u$ 连续决定。

本文是方法设计和实现计划。它不表示现有代码已经自动支持这些配置。

## 1. 直观解释

在第 $t$ 步，策略生成 action $a_t$ 时可以看到：

```text
当前 observation：o_t
前一个 observation：o_(t-1)
前两个 observation：o_(t-2)
```

因此，正常情况下：

- action $a_t$ 可以读取 $o_t$；
- action $a_{t+1}$ 可以读取 $o_t$（作为上一条 observation）；
- action $a_{t+2}$ 可以读取 $o_t$（作为前两条 observation）。

所以，一个 observation 最多可以被后面的三个 action 读取。v3 默认使用这三个 action 的 attention 证据。

如果某个 observation 中的 token 在后续 action 的 query 中得到较多 attention，就说明策略可能使用了这个 token。这样的 token 应该得到较强的 observation 学习信号。

如果一个 token 没有得到额外 attention，就不应该仅因为普通 CE 而产生很大的更新。

## 2. v3 的配置

建议把配置放在：

```text
actor_rollout_ref.actor.paw.use_weight
```

核心配置如下：

| 配置名 | 默认值 | 允许值 | 含义 |
|---|---:|---|---|
| `enabled` | `False` | `True/False` | 是否启用 v3 |
| `method` | `v3` | `v3` | 使用 token 级 v3 方法 |
| `future_action_count` | `3` | `1/2/3` | 一个 observation 使用后面多少个 action 的 attention |
| `attention_layers` | `[9, 11, 14, 16, 18]` | 非空整数列表 | Qwen2.5-1.5B 用来测 attention 的层 |
| `include_think_in_query` | `False` | `True/False` | query 是否包含 action 的 think 部分 |

### 2.1 `future_action_count`

这个参数只允许取 1、2 或 3。

对要预测的 observation $o_{t+1}$ 而言：

| `future_action_count` | 使用哪些 action 的 attention |
|---:|---|
| `1` | $a_{t+1}$ |
| `2` | $a_{t+1}, a_{t+2}$ |
| `3` | $a_{t+1}, a_{t+2}, a_{t+3}$ |

这里的“后面”包含 observation 第一次出现后的第一个 action。对于 $o_t$，三个 action 是 $a_t,a_{t+1},a_{t+2}$。

如果轨迹在中间结束，或者某个后续 action 不存在，就只使用实际存在的 action。不会为了凑够 3 个 action 而补零样本。

### 2.2 `attention_layers`

当前 Qwen2.5-1.5B 使用：

```text
[9, 11, 14, 16, 18]
```

这些编号应沿用模型 attention 模块的 `layer_idx` 编号。v3 不再使用当前的：

```text
layer_frac=0.25
```

也就是不再自动取最后 25% 的层。

探针只在这五层上重新计算 attention，然后对五层的结果取平均。这样做的理由是：当前已有的中间层分析表明，观测信息的读取不一定只发生在最后几层。固定五层也能减少不同实验因为模型层数或 `layer_frac` 改变而产生的差异。

如果以后换模型，应重新指定对应的层列表，不应直接照搬这五个编号。

### 2.3 `include_think_in_query`

默认值为：

```text
include_think_in_query=False
```


默认只把 action 文本的 token 当作 query：

```text
<think> ... </think> <action>go to countertop 2</action>
                                      ^^^^^^^^^^^^^^^^^^^
                                      query
```

设置为 `True` 时，think 和 action 都作为 query：

```text
<think> ... </think> <action>go to countertop 2</action>
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                         query
```

默认排除 think 的原因是：think 可能包含较长的内部推理文本，attention 质量容易受长度和措辞影响。action 是最终执行信号，更直接地反映模型实际使用了哪些 observation 内容。

这个设置只改变 attention 探针的 query，不改变策略损失的训练范围。

## 3. v3 不再切分 observation

当前 v1/v2 的流程是：

```text
observation → 切成若干片段 → 统计每个片段的 attention → 片段内 token 共用一个权重
```

v3 改为：

```text
observation → 直接统计每个 token 的 attention → 每个 token 得到自己的使用强度
```

这样不需要：

- 标点切分规则；
- `max_segments`；
- `min_segments`；
- 片段编号对齐；
- `mass_norm=sum/token`；
- 片段排名；
- `gamma`。

token 级 attention 本身已经是“每个 token 平均获得多少 attention”，因此不需要再除以片段 token 数。

## 4. attention 的计算

对于第 $q$ 个 action，设它的 query token 集合为 $Q_q$。

- 默认情况下，$Q_q$ 只包含 action token；
- `include_think_in_query=True` 时，$Q_q$ 包含 think 和 action token。

对 observation 中第 $i$ 个 token，定义：


$$
a_{q,i}
=
\operatorname{Mean}_{l\in L,\ h,\ r\in Q_q}
 A^{(l,h)}_{r,i}
$$

其中：

- $L=[9,11,14,16,18]$；
- $h$ 是 attention head；
- $r$ 是 query 位置；
- $A^{(l,h)}_{r,i}$ 是 query $r$ 对 observation token $i$ 的 attention。

这里必须使用因果 attention 的真实可见范围。不能让 query 看到它后面的 token，也不能把 padding 位置算进平均值。

## 5. v3 的使用强度

先收集 observation 被读取的后续 action 集合：

$$
\mathcal Q_s=\{q_1,\ldots,q_K\}
$$

其中 $K$ 是实际存在、并且能看到 observation $o_s$ 的 action 数量。它由 `future_action_count` 决定，轨迹末尾不足时只使用实际存在的 action。

对每个 observation token $i$，先平均这些 action 的 attention：

$$
\bar a_{s,i}
=
\frac{1}{K}
\sum_{q\in\mathcal Q_s}a_{q,i}
$$

这一步必须在过滤之前完成。也就是说，不能先对每个 action 使用 $[x]_+$，再取平均。

设 observation $o_s$ 有 $N_s$ 个 token。平均 attention 在整个 observation 上的总量为：

$$
\bar M_s=\sum_{i=1}^{N_s}\bar a_{s,i}
=
\frac{1}{K}\sum_{q\in\mathcal Q_s}M_q
$$

其中 $M_q=\sum_i a_{q,i}$ 是第 $q$ 个 action 对整个 observation 的 attention 总量。

平均 attention 的 observation 内基线为：

$$
\bar a_s=\frac{\bar M_s}{N_s}
$$

只保留高于这个基线的 token：

$$
e_{s,i}=[\bar a_{s,i}-\bar a_s]_+
$$

其中：

$$
[x]_+=\max(x,0)
$$

最后定义 v3 的 token 使用强度：

$$
\boxed{
u_{s,i}=\bar M_sN_s[\bar a_{s,i}-\bar a_s]_+
}
$$

这个公式包含两部分：

$$
u_{s,i}
=
\underbrace{\bar M_s}_{\text{未来 action 整体读取 observation 的程度}}
\times
\underbrace{N_s[\bar a_{s,i}-\bar a_s]_+}_{\text{token 在平均 attention 中是否突出}}
$$

### 5.1 为什么要乘 $N_s$

attention 是概率分布。observation 越长，分到每个 token 的 attention 通常越小。

假设两个 observation 中某个 token 都是平均 attention 的两倍：

| observation | token 数 | 总 attention | 平均 attention | 重要 token attention |
|---|---:|---:|---:|---:|
| A | 100 | 0.4 | 0.004 | 0.008 |
| B | 1000 | 0.4 | 0.0004 | 0.0008 |

两者的相对突出程度相同，但没有 $N_s$ 时：

$$
e_A=0.004,\qquad e_B=0.0004
$$

长 observation 的信号小了十倍。

乘上 $N_s$ 后：

$$
N_Ae_A=0.4,\qquad N_Be_B=0.4
$$

两者得到相同的 token 突出程度。

### 5.2 为什么要乘 $\bar M_s$

只使用 $N_se_{s,i}$ 会有一个问题：即使未来 action 几乎没有读取整个 observation，只要 observation 内某个 token 稍微高于平均值，它仍然会产生较大的相对信号。

乘上 $\bar M_s$ 后：

- 未来 action 大量读取 observation，$\bar M_s$ 较大，使用强度保留；
- 未来 action 几乎没有读取 observation，$\bar M_s$ 较小，所有 token 的使用强度自动减弱；
- observation 完全没有得到平均 attention，所有 $u_{s,i}=0$。

因此 $\bar M_s$ 是一个自然的“整体读取门控”，不是人为设置的阈值。

### 5.3 一个数值例子

假设三个 action 的 attention 已经先平均，得到：

$$
N_s=100,\qquad \bar M_s=0.4
$$

因此：

$$
\bar a_s=0.4/100=0.004
$$

某个 token 的平均 attention 为 $0.008$，则：

$$
e_{s,i}=0.008-0.004=0.004
$$

$$
u_{s,i}=0.4\times100\times0.004=0.16
$$

另一个 token 的平均 attention 为 $0.003$，则：

$$
e_{s,i}=0,\qquad u_{s,i}=0
$$

它不会得到额外的使用信号。

## 6. 多个未来 action 的合并

设 observation $o_s$ 被后续 action 集合 $\mathcal Q_s$ 读取。

当 `future_action_count=3` 时，

$$
\mathcal Q_s=\{a_s,a_{s+1},a_{s+2}\}
$$

v3 先对每个 action 得到的 token attention map 求平均：

$$
\bar a_{s,i}
=
\frac{1}{|\mathcal Q_s|}
\sum_{q\in\mathcal Q_s}a_{q,i}
$$

然后再用平均后的 attention 计算 $\bar M_s,\bar a_s,e_{s,i}$ 和 $u_{s,i}$。过滤操作发生在平均之后：

$$
u_{s,i}=\bar M_sN_s[\bar a_{s,i}-\bar a_s]_+
$$

这和“先分别过滤、再平均”的方案不同。由于正部函数是非线性的：

$$
\frac{1}{K}\sum_q[x_q]_+
\geq
\left[\frac{1}{K}\sum_qx_q\right]_+
$$

因此，先平均再过滤得到的正 token 数量不会多于先过滤再平均，通常会更少。它保留的是多个 action 的综合 attention 仍然高于 observation 平均值的 token。

例如，一个 observation 有 10 个 token，三个 action 分别关注不同的 3 个 token：

```text
action 1: token 1, 2, 3
action 2: token 4, 5, 6
action 3: token 7, 8, 9
```

先平均 attention 后，token 1 到 9 的突出程度会被其他两个 action 稀释。如果稀释后不再高于 observation 平均值，这 9 个 token 都会被过滤；只有综合 attention 仍然高于平均值时才保留。

所以，先平均再过滤是“共识”规则：某个 token 只被一个 action 突出关注时，可能不会参与；多个 action 都关注它时，更容易保留下来。

平均时只计算真实存在、并且确实能看到该 observation 的 action。这样不需要为不同未来 action 设置不同的人工权重。

例如，当前 observation $o_t$ 的读取关系是：

| action | observation 中的位置 | 是否默认使用 |
|---|---|---|
| $a_t$ | 当前 observation | 是 |
| $a_{t+1}$ | 上一条 observation | 是 |
| $a_{t+2}$ | 前两条 observation | 是 |
| $a_{t+3}$ | 不再位于最近两条历史中 | 否 |

对预测目标 $o_{t+1}$ 也是同样的关系：默认使用 $a_{t+1},a_{t+2},a_{t+3}$。

如果设置：

```text
future_action_count=1
```

则只使用 $a_{t+1}$ 的 attention；设置为 2 时使用 $a_{t+1},a_{t+2}$；设置为 3 时使用三个 action。

## 7. 使用强度如何进入损失

设模型对真实目标 token 的预测概率为 $p$，对应 observation token 的使用强度为 $u$。v3 使用：

$$
\boxed{
\ell(p,u)=
\frac{
(1+u)\log(1+u)
-(p+u)\log(p+u)
+p\log p
}{2\log2}
}
$$

它有三个重要性质。

### 7.1 $u=0$ 时不训练

$$
\ell(p,0)=0
$$

如果后续 action 没有使用某个 observation token，这个 token 不会因为普通 CE 被强行更新。

### 7.2 中等概率的 token 得到主要学习信号

当 $p$ 处于中间范围，且 $u$ 较大时，损失对模型参数的影响较明显。这样的 token 既有使用证据，又还没有被模型完全学会。

### 7.3 极端概率时梯度更稳定

对真实 token 的 logit $z_y$，梯度大小为：

$$
\left|\frac{\partial\ell}{\partial z_y}\right|
=
\frac{p(1-p)\log(1+u/p)}{2\log2}
$$

因此：

- $p$ 接近 1 时，$p(1-p)$ 接近 0，已经学会的 token 不会被反复大幅修改；
- $p$ 接近 0 时，梯度也不会像普通 CE 一样产生失控的极端更新；
- $u=0$ 时，梯度为 0。

v3 的目标不是单纯把 CE 乘一个更大的系数，而是让 attention 使用证据同时决定“是否学习”和“损失曲线的形状”。

## 8. v3 如何替代旧的筛选和加权

v3 不先根据不确定性或奖励删掉一部分 WM 样本，而是把所有候选 WM 目标送入同一个损失。这样筛选和加权合并成了一个连续过程：

1. 后续 action 没有读取某个 observation token 时，$u=0$，该 token 的 v3 损失为 0；
2. 读取证据较弱时，$u$ 较小，只有较温和的更新；
3. 读取证据较强时，$u$ 较大，模型重点学习这个 token；
4. 模型已经给出高概率或完全无法预测的 token，鲁棒损失的梯度自动变小。

因此 v3 的默认设计是：

```text
PAW_SELECTION_RATIO = 1.0
不使用 cmae_threshold
不使用 reward_adaptive
不使用 gamma
```

这里的 `PAW_SELECTION_RATIO=1.0` 表示保留全部候选 WM 目标，并不是 v3 的一个需要调节的研究参数。实际实现中可以直接取消旧的样本选择分支，避免把这个兼容写法暴露成新的超参数。

`cmae_threshold` 被移除后，不再使用 `p <= threshold` 的硬截断；`reward_adaptive` 被移除后，也不再用轨迹奖励乘一个额外系数。过滤和降低权重全部由 $u$ 与 $\ell(p,u)$ 完成。

## 9. v3 中 $p$ 对应哪个 token

v3 需要根据当前训练数据的对齐方式选择使用强度的落点。

### 9.1 世界模型目标是 observation token

这是最直接的情况。对于世界模型目标 observation 中的第 $i$ 个 token，直接使用：

$$
\ell(p_i,u_i)
$$

也就是说，后续 action 关注了哪个 observation token，就调整哪个 observation token 的世界模型损失。

### 9.2 世界模型损失按 action 目标 token 计算

如果一个 action 的所有目标 token 共用一个损失强度，则先把对应 observation 的最终 token 使用强度取平均：

$$
u_s^{\mathrm{action}}
=
\frac{1}{N_s}\sum_i u_{s,i}
$$

然后对该 action 的目标 token 使用：

$$
\ell(p_{s,j},u_s^{\mathrm{action}})
$$

实现时应优先使用 observation token 与 WM 目标 token 的精确对齐；只有现有数据结构无法对齐时，才使用 action 级平均。

## 10. v3 的完整流程

```text
rollout 阶段
    ↓
记录每个 observation token 的位置，以及后续 action 的 action/think token 位置
    ↓
old_log_prob 的无梯度前向
    ↓
在 [9, 11, 14, 16, 18] 五层重算 attention
    ↓
根据 future_action_count 取 1、2 或 3 个可见的后续 action
    ↓
先平均后续 action 的 token attention map
    ↓
对平均 attention 计算 M、N、平均值、过滤和 u
    ↓
世界模型损失使用 ell(p, u)
```

伪代码如下：

```python
for observation in trajectory:
    reads = visible_future_actions(
        observation,
        count=future_action_count,
    )

    attention_maps = []

    for action in reads:
        query_positions = action.action_token_positions
        if include_think_in_query:
            query_positions = action.think_and_action_token_positions

        attention_per_token = probe_attention(
            query_positions=query_positions,
            observation_token_positions=observation.token_positions,
            layers=[9, 11, 14, 16, 18],
        )
        attention_maps.append(attention_per_token)

    if attention_maps:
        mean_attention = stack(attention_maps).mean(dim=0)
        n_tokens = len(mean_attention)
        total_mass = mean_attention.sum()
        mean_mass = total_mass / n_tokens
        excess = maximum(mean_attention - mean_mass, 0.0)
        token_use = total_mass * n_tokens * excess
    else:
        token_use = zeros(observation.num_tokens)
```

代码中的 `total_mass`、`n_tokens` 和 `mean_mass` 都来自当前 observation，不需要手动设置新的幅度参数。

## 11. 边界情况

以下情况应返回 $u=0$，或者退回原 PaW 的世界模型损失：

- 当前 observation 后面没有可见 action；
- `future_action_count` 超过轨迹剩余步数；
- query 中没有有效 action token；
- attention 探针没有成功定位 observation token；
- observation 没有 token；
- attention 总量为 0；
- 目标 token 与 observation token 对齐失败。

这里的“退回原 PaW”只表示没有 v3 的额外使用信号，不引入一个新的人工筛选阈值。

## 12. 与现有 v1/v2 的区别

| 项目 | v1/v2 | v3 |
|---|---|---|
| attention 单位 | observation 片段 | observation token |
| observation 切分 | 需要 | 不需要 |
| `mass_norm` | `sum` 或 `token` | 不使用 |
| attention 层 | 最后 25% 或配置比例 | `[9,11,14,16,18]` |
| query | 当前实现默认全部回复 token | 默认只 action，可选 think+action |
| 未来 action | 当前主要使用后面两步，并有 `gamma` | 1/2/3 可选，默认 3，先平均再过滤 |
| 片段阈值 | `min_segments` | 不需要 |
| 片段排名 | 需要 | 不需要 |
| GCE 的 `q_min` | 需要 | 不需要 |
| 权重幅度 | `w_amp`、`beta_max` | 不需要人工设置 |
| 损失 | CMAE 或 GCE/乘性权重 | 使用强度感知的鲁棒损失 |

v3 中保留的只有两个自然的选择：未来 action 数量和 query 是否包含 think。它们直接对应研究问题，而不是为了修补 attention 数值而添加的阈值。

## 13. 实现修改计划

### 13.1 attention probe

修改 `verl/workers/actor/paw_obs_use_probe.py`：

1. 将 `layer_frac` 改成 `attention_layers`；
2. 只注册 `layer_idx` 在 `[9,11,14,16,18]` 中的 attention 模块；
3. 输出每个 observation token 的 attention，而不是片段 attention；
4. query mask 默认只标记 action token；
5. `include_think_in_query=True` 时再标记 think token；
6. 保留因果 mask、padding mask 和多 query 平均。

### 13.2 rollout 标签

修改 `agent_system/multi_turn_rollout/rollout_loop.py` 及相关数据结构：

1. 记录每个 observation token 在 prompt 中的精确位置；
2. 记录每一步 response 中 think 和 action 的 token 区间；
3. 保证同一个 observation 在当前 prompt、下一步历史 prompt、再下一步历史 prompt 中能被定位；
4. 不再生成 `wm_use_seg_ids` 片段编号，或者为 v3 单独生成 token 位置标签。

### 13.3 future action 对齐

修改 `verl/trainer/ppo/paw_use_weight.py`：

1. 读取 `future_action_count`；
2. 对每个 observation 收集后面的 1、2 或 3 个 action；
3. 收集每个 action 的 token attention map，并先求平均；
4. 对平均 attention 计算 $\bar M_s,N_s,e_{s,i},u_{s,i}$；
5. 删除 v3 对 `gamma`、片段排名和 `mass_norm` 的依赖。

### 13.4 损失

在 `verl/trainer/ppo/core_algos.py` 中增加 v3 损失形式：

```text
loss_form = robust_use_v3
```

损失计算使用：

```text
loss = ell(p, u)
```

attention 计算必须 `detach`，不能通过 attention 探针反向传播。策略损失仍然只训练 action，v3 只改变 observation/世界模型损失。

## 14. 推荐实验顺序

先固定其他训练设置，只比较 `future_action_count`，并把过滤顺序作为一个对照：

```text
v3_future1: future_action_count=1
v3_future2: future_action_count=2
v3_future3: future_action_count=3
v3_filter_then_average: 先过滤再平均（对照）
v3_average_then_filter: 先平均再过滤（推荐）
```

默认推荐：

```text
attention_layers=[9,11,14,16,18]
future_action_count=3
include_think_in_query=False
```

过滤顺序的预期差异是：

| 方法 | 选择逻辑 | 预期参与 token 数量 |
|---|---|---:|
| 先过滤再平均 | 任意一个未来 action 突出关注即可保留 | 较多 |
| 先平均再过滤 | 多个未来 action 的综合 attention 仍高于平均值才保留 | 较少 |

v3 的正式版本采用“先平均再过滤”。如果实验发现某些只对单个 action 有用的 token 被过度过滤，再把“先过滤再平均”作为诊断对照，而不是直接增加阈值。

然后只做一个 query 对照：

```text
v3_action_only: include_think_in_query=False
v3_think_action: include_think_in_query=True
```

实验中应同时记录：

- 每个 observation 的 $\bar M_s$；
- 正使用强度 token 的比例；
- $u$ 的均值、最大值和分位数；
- action-only 与 think+action 的 attention 总量；
- observation CE/鲁棒损失；
- action GRPO 损失；
- ALFWorld 和 WebShop 的持续学习成功率；
- observation 梯度与 action 梯度的范数。

如果 `future_action_count=3` 的性能变好，同时 observation 梯度没有明显尖峰，说明较远的 action 确实提供了有用的使用证据。如果性能下降，应先检查第三个 action 的 attention 是否主要来自历史格式 token，而不是重新增加人工阈值。


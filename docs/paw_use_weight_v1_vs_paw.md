# PAW_USE_WEIGHT v1 与 PaW 对比

**PaW 学习预测下一步观测；PAW_USE_WEIGHT v1 进一步根据后续策略对观测各片段的注意力，让被更多关注的内容学得更用力。** 本文的 v1 固定使用 `PAW_LOSS_FORM=gce`，`PAW_MASS_NORM` 可以是 `sum` 或 `token`。

## 1. 两种方法的区别

两者共用策略模型：模型先生成动作，再在回复后追加一轮“预测执行动作后的观测”的监督训练。策略损失只作用于原始回复，世界模型（WM）损失只作用于追加的观测答案。

| 对比项 | PaW | PAW_USE_WEIGHT v1 |
|---|---|---|
| WM 训练样本 | 去重后，按回复平均负 log-prob 选择不确定性最高的前 75% | 相同 |
| WM 目标 | 真实的下一步观测 `o_(t+1)` | 相同 |
| token 损失 | CMAE：`(1 − p) × I(p ≤ 0.2)` | 带相同截断门槛的 GCE：`(1 − p^q) / q × I(p ≤ 0.2)` |
| 片段区别 | 所有目标 token 使用相同损失形式 | 按片段被关注程度分配 `q`；越被关注，`q` 越小 |
| 奖励自适应、WM 总体系数 | 保留 | 保留 |
| 额外计算 | — | 算 old log-prob 时，通过无梯度注意力探针统计片段被关注程度 |

这里 `p` 是模型赋给真实目标 token 的概率，`I` 是条件满足时为 1、否则为 0 的指示函数。两者联合目标均为：

```text
总损失 = 策略训练损失 + λ × WM损失
WM损失 = 对全部有效观测目标token取平均 [c × token损失]
c = max(0, (R_max − 组平均奖励) / R_max)
```

默认 `λ=1.0`。平均的分母包含被 `p>0.2` 截断的目标 token；组平均奖励越高，WM 系数越小。组平均奖励沿用对应 GRPO/GiGPO 实现的统计口径。

## 2. v1 怎样得到每个片段的 q

1. **切分观测**：ALFWorld 按标点、换行切分；WebShop 按 `[SEP]` 项切分，搜索结果中的一个商品（ASIN、标题、价格）合为一段。最多 64 段，超出的合入最后一段。
2. **统计后续使用情况**：第 `t` 步预测 `o_(t+1)`。注意力统计针对的观测片段均来自环境返回的真实观测 `o_(t+1)`，而非模型生成的预测观测。沿同一条轨迹，读取第 `t+1` 步回复对该观测的注意力，以及第 `t+2` 步回复对历史中该观测的注意力。查询 token 包含策略回复的 think 和 action，不含追加的预测轮；默认对最后 25% 层、各头和各查询 token 取平均。
3. **合并并排名**：`use_s = u_(t+1,s) + γ × u_(t+2,s)`，默认 `γ=0.5`。在同一观测内将各片段的 `use` 排名并缩放到 `[0,1]`，得到 `r_s`；并列取平均名次，单片段取 `0.5`。
4. **映射到目标 token**：片段内的 token 共用 `q_s = 1 − (1 − q_min) × β × r_s`。`q` 由无梯度统计得到，更新模型时视为常量。

`PAW_MASS_NORM` 决定第 3 步中每次读取的 `u`：

| 设置 | 含义 | 特点 |
|---|---|---|
| `sum` | 落在片段所有 token 上的注意力总和 | 衡量整段被关注多少；长片段可能因为 token 多而占优 |
| `token` | 上述总和 ÷ 该片段在读取端 prompt 中的 token 数 | 衡量平均每个 token 被关注多少，减轻长度影响；两次读取分别归一化后再合并 |

默认 `q_min=0.3`、预热结束后 `β=1`，效果如下：

| 片段排名 r | q | 含义 |
|---|---|---|
| 0（最低） | 1.0 | 与 PaW 的 CMAE 相同 |
| 0.5（中间或单片段） | 0.65 | 增强学习信号 |
| 1（最高） | 0.3 | 增强幅度最大 |

**为什么 q 越小，学得越用力？** 对通过截断门槛的 token，真实 token logit 的梯度幅值由 PaW 的 `p(1−p)` 变为 `p^q(1−p)`，相对放大 `p^(q−1)` 倍。例如 `p=0.01、q=0.3` 时约为 25 倍。因此 v1 可能同时增大 WM 的整体梯度，低概率 token 的增强尤其明显。注意力是“使用程度”的代理信号，也可能关注到噪声内容。

缺少下一步读取、合并使用量为零、目标未分配到片段，或片段数少于 `PAW_MIN_SEGMENTS` 时，对应目标保持 `q=1`；缺少第 `t+2` 步时只用第 `t+1` 步。

## 3. 默认参数

以下以当前 **WebShop v1 启动脚本**为基准；表中的配置键均位于 `actor_rollout_ref.actor.paw.use_weight` 下。

| 脚本参数 / 配置键 | 默认值 | 作用 |
|---|---|---|
| `PAW_USE_WEIGHT` / `enabled` | `True` | 启用 v1；普通 PaW 的 `use_weight.enabled=False` |
| `PAW_LOSS_FORM` / `loss_form` | `gce` | 使用逐 token 的 GCE 指数 |
| `PAW_WEIGHT_MODE` / `weight_mode` | `attention` | 按注意力排名分配 q |
| `PAW_MASS_NORM` / `mass_norm` | `sum`，也支持 `token` | 片段总注意力或每 token 平均注意力 |
| `PAW_MIN_SEGMENTS` / `min_segments` | `1` | 单片段也参与，`r=0.5`；设为 `2` 则单片段保持 CMAE |
| `PAW_Q_MIN` / `q_min` | `0.3` | 最强增强时的 q 下限；越小，低概率 token 的梯度放大越明显 |
| `PAW_BETA_MAX` / `beta_max` | `1.0` | 最大增强强度；设为 `0` 则 WM 损失回到 PaW，仍保留使用情况诊断 |
| `PAW_USE_WARMUP` / `warmup_ratio` | `0.1` | 在总训练步数的前 10% 将 β 从 0 线性升至最大值 |
| `gamma` | `0.5` | 第 `t+2` 步历史读取的合并系数 |
| `layer_frac` | `0.25` | 探针使用最后 `ceil(总层数 × 0.25)` 层 |
| `max_segments` | `64` | 每个观测的最大片段数 |
| `log_examples_n` | `4` | 每次记录的示例数；设为 0 关闭示例记录 |
| `log_examples_freq` | `10` | 每 10 个训练步记录一次示例 |

预热的准确计算为 `W=round(warmup_ratio × 总训练步数)`，`β=beta_max × min(1, max(0, step−1)/W)`；`W≤0` 时直接使用 `beta_max`。设 `q_min=1` 也会让损失退回 PaW。

两种方法共用的 PaW 参数如下（配置键位于 `actor_rollout_ref.actor.paw`）：

| 参数 | 默认值 | 作用 |
|---|---|---|
| `enabled` | 启动脚本设为 `True` | 开启 PaW；基础 YAML 默认关闭 |
| `PAW_SELECTION_RATIO` / `selection_ratio` | `0.75` | 保留不确定性最高的前 75% 转移 |
| `loss_type` | `cmae` | 基础损失入口；v1 在此入口传入 q |
| `cmae_threshold` | `0.2` | `p>0.2` 的 token 不产生 WM 梯度 |
| `loss_coefficient` | `1.0` | 联合目标中的 WM 系数 λ |
| `reward_adaptive` | `True` | 启用奖励自适应系数 c |

**脚本默认值有差异**：当前 GRPO 的 ALFWorld v1 和 ALFWorld/WebShop 混合 v1 脚本默认 `token`；WebShop v1（GRPO/GiGPO）及 GiGPO 的 ALFWorld v1 默认 `sum`。这些脚本的 `min_segments` 均为 `1`。基础 YAML 的 `mass_norm=token、min_segments=2`，复现实验应以实际启动脚本和最终 Hydra 覆盖值为准。

`weight_mode` 的对照选项还有 `uniform`（所有片段取 `r=0.5`）、`shuffle`（随机打乱排名）、`reverse`（反转排名）。其中 `uniform` 在 β>0 且 q_min<1 时仍会增强学习信号。

## 4. 对应代码与脚本

- [v1 的排名、q 映射及预热](../verl/trainer/ppo/paw_use_weight.py)、[CMAE/GCE 损失](../verl/trainer/ppo/core_algos.py)、[基础参数配置](../verl/trainer/config/ppo_trainer.yaml)。
- WebShop GRPO：[PaW 脚本](../examples/grpo_trainer/run_webshop_fix_goal_split_paw_qwen2.5_1.5b.sh)、[v1 脚本](../examples/grpo_trainer/run_webshop_fix_goal_split_paw_use_weight_v1_qwen2.5_1.5b.sh)。
- WebShop GiGPO：[PaW 脚本](../examples/gigpo_trainer/paw/run_webshop_fix_goal_split_paw_qwen2.5_1.5b.sh)、[v1 脚本](../examples/gigpo_trainer/paw_use_weight_v1/run_webshop_fix_goal_split_paw_use_weight_v1_qwen2.5_1.5b.sh)。

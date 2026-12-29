# 多任务语言智能体的世界模型学习：后续动作注意力引导的分层观测监督

## 1 引言

语言智能体可以从回合奖励中学习如何行动，也可以从环境返回的观测中学习动作的后果。一类语言模型后训练方法利用这两种信号，在同一个模型上联合优化策略目标和世界模型预测目标。具体而言，智能体复用强化学习过程中采集的在线轨迹，根据交互历史和当前动作预测下一步环境观测，从而为策略学习提供辅助监督（[Shrivastava 等，2026](https://arxiv.org/abs/2605.24517)、[Lu 等，2026](https://arxiv.org/abs/2606.02388)）。已有方法还会筛选用于预测的环境转移、调整预测损失的权重，或交替进行策略优化和观测预测（[Lu 等，2026](https://arxiv.org/abs/2606.02388)、[Li 等，2026](https://arxiv.org/abs/2607.27973)）。

现有研究主要在单任务训练中评估这类方法。实际应用中，同一个智能体往往需要处理多种任务，而不同任务的观测形式和决策规律各不相同。当多个任务共享一组模型参数时，各任务的学习信号可能相互促进，也可能相互干扰。因此，要评估这类后训练方法在多任务场景中的实际表现，关键在于**让同一个智能体同时学习多种任务**。单任务训练中观测预测带来的收益，能否延续到多任务训练中？我们在 ALFWorld 和 WebShop 上对比了纯 GRPO 与加入观测预测的 GRPO。在单任务训练中，加入观测预测使 ALFWorld 和 WebShop 的平均验证成功率分别提高了 6.8 和 6.6 个百分点。在多任务训练中，相同的监督却使两项验证成功率分别下降了 19.53 和 7.81 个百分点。为解释这一现象，我们进一步分析了观测预测对多任务策略学习的影响。加入观测预测后，**多任务梯度的批次间方差增大**。与单任务训练相比，多任务训练中合并后的观测预测梯度相对于各任务的策略梯度贡献更强。为缓解上述问题，一种直接的做法是降低世界模型预测损失的统一权重。我们发现，观测预测在多任务训练中的收益随权重变化呈非单调趋势。适度降低权重后，多任务梯度的批次间方差减小，辅助梯度与各任务策略梯度之间的尺度失衡有所缓解，两个任务的验证成功率均超过纯 GRPO 基线。继续降低权重后，两项成功率之和又回到基线附近。

然而，**单靠降低统一权重带来的性能提升有限，且任务表现对权重取值敏感**。统一权重只能调节整体监督强度，调低它会同时削弱对关键信息和无关内容的监督。能否利用智能体交互轨迹中已有的信息，在几乎不增加训练开销的前提下，为每个观测 token 分配监督权重，让有限的监督集中在与后续决策密切相关的内容上？智能体在生成后续动作时，对不同观测以及同一观测内不同 token 分配的注意力各不相同。这些差异为判断哪些内容值得重点预测提供了线索。

为此，我们提出**后续动作注意力引导的分层观测监督**。对于轨迹中的每条观测，我们追踪 Agent 生成随后最多三个动作时分配给这条观测的注意力，并据此为观测预测损失加权。在观测之间，我们将每条观测获得的总注意力与同一批次、同一任务下的平均值比较，越受关注的观测获得越高的权重。在观测内部，只有注意力高于该条观测均值的 token 获得预测监督，权重随其相对关注度升高而增大。

在 ALFWorld 和 WebShop 上进行多任务训练时，两种策略优化算法均受益于分层观测监督。采用 GRPO 时，ALFWorld 和 WebShop 的验证成功率分别从 64.8% 和 59.4% 提高到 **81.3%** 和 **75.8%**。采用 GiGPO 时，两项成功率分别从 68.8% 和 60.5% 提高到 **85.9%** 和 **67.2%**。

## 2 Preliminaries

**多任务学习** 本文研究语言智能体的多任务强化学习。在单任务训练中，我们为每个任务分别训练一个智能体。在多任务训练中，同一个智能体同时学习多个任务，每次更新都使用来自所有任务的交互轨迹。各任务共享同一策略。训练时先在各任务内计算损失，再对各任务损失等权求和。

**On-policy Agentic RL** 智能体根据交互历史生成动作，并接收环境返回的观测。GRPO 比较当前策略在同一初始条件下采集的多条轨迹的回合奖励，估计相对优势并更新策略。

**World Model 监督** 同一模型根据交互历史和当前动作预测下一步观测。训练时，我们将有效观测 token 的平均交叉熵乘以统一权重 $\lambda$，再与策略损失相加。$\lambda=0$ 对应纯 Agent。两种训练设置都可以只优化策略目标，也可以联合优化策略目标和世界模型预测目标。

## 3 实证分析

**从单任务增益到多任务性能下降**

我们以 Qwen2.5-1.5B-Instruct 为初始模型，使用 GRPO 比较两种训练设置。在单任务训练中，我们为 ALFWorld 和 WebShop 各训练一个智能体。在多任务训练中，同一个智能体同时学习这两个任务。每种设置下，我们都比较仅优化策略目标的纯 Agent（$\lambda=0$）与加入统一观测预测监督的 Agent（$\lambda=1$）。

| 验证成功率 | 纯 Agent | Agent + World Model，权重 1 | 加入 World Model 后的变化 |
|---|---:|---:|---:|
| ALFWorld，单任务 | 70.0% | 76.8% | +6.8 个百分点 |
| ALFWorld，多任务 | 64.84% | 45.31% | **−19.53 个百分点** |
| WebShop，单任务 | 60.6% | 67.2% | +6.6 个百分点 |
| WebShop，多任务 | 59.37% | 51.56% | **−7.81 个百分点** |

加入 World Model 后，ALFWorld 和 WebShop 的验证成功率在单任务训练中均上升，在多任务训练中均下降。

![单任务与多任务训练中加入观测预测的验证成功率变化（新版矢量图）](assets/fig_reversal_v2.svg)

矢量文件：[SVG](assets/fig_reversal_v2.svg) · [PDF](assets/fig_reversal_v2.pdf) · [TikZ 源码](assets/fig_reversal_v2.tex)

**训练期平均回合奖励（多任务基线均取第一次训练，2026-12-23）**

| 训练设置 | 纯 GRPO | +WM（权重 1） | Δ（+WM 减纯 GRPO） |
|---|---:|---:|---:|
| ALFWorld，单任务 | 4.60 | 4.78 | +0.18 |
| WebShop，单任务 | 3.96 | 4.30 | +0.34 |
| ALFWorld，多任务 | 4.31 | 3.01 | −1.30 |
| WebShop，多任务 | 4.22 | 4.44 | +0.21 |

**ALFWorld 单任务数据说明**　表中 +WM 奖励 4.78 沿用论文表 1，差值为 4.78 − 4.60 = +0.18。该值的实验来源待核实。SwanLab 运行 `rxc7zhmh` 前 160 步的平均奖励为 3.59，对应差值为 −1.01。

其余数据按 [SwanLab 运行索引](llm_agent_world_model_swanlab_runs.md) 合并续训，同一步保留后一次运行的记录。对每个训练步的平均回合奖励等权取算术平均。先用未舍入的均值计算差值，再将各项保留两位小数。多任务 WebShop 的差值为 4.43701171875 − 4.224609375 = 0.21240234375。

- 单任务使用第 1–160 步的 `episode/reward/mean`，各组均有 160 步。ALFWorld 纯 GRPO 取 `6vcicqxg` 第 1–110 步和 `1dt1p9p8` 第 111–160 步。WebShop 纯 GRPO 取 `cdj0vkwf` 第 1–30 步和 `5j4gg8if` 第 31–160 步，+WM 取 `i35y40f4`。
- 多任务使用第 1–320 步的 `train/alfworld/episode/reward/mean` 和 `train/webshop/episode/reward/mean`。纯 GRPO 取第一次训练 `r9f180la`，+WM 取 `3igywvg0`。

**论文表 1 和第 6.3.1 节采用的奖励数据**　多任务纯 GRPO 的 ALFWorld 奖励取第一次训练 `r9f180la`，WebShop 奖励沿用第二次训练 `cjfs4kxl`。加入 WM 后，ALFWorld 的平均回合奖励从 4.31 降至 3.01（−1.30），WebShop 从 4.67 降至 4.44（−0.23）。原记录中的平均回合长度分别为 34.33 → 41.16 步和 7.77 → 7.53 步。

为解释这一现象，我们分别考察多任务梯度的批次间波动，以及辅助梯度相对于各任务策略梯度的大小。

### 3.1 批次间波动：梯度方差迹

在每个检测时点固定模型参数，逐批将梯度裁剪到范数上限 1。多任务先等权合并两项任务的梯度，再裁剪。后两列使用 World Model 权重为 1 的同一运行和同一批数据，分别对 Agent 分量和完整目标独立裁剪。表中报告**裁剪后梯度方差迹中位数**。单任务覆盖 17 个检测点，多任务覆盖 33 个检测点。[运行与检测记录](llm_agent_world_model_swanlab_runs.md)


| 训练任务 | 纯 GRPO 训练：只计 Agent | Agent + World Model 训练：只计 Agent | Agent + World Model 训练：完整目标 |
|---|---:|---:|---:|
| ALFWorld 单任务 | 0.682 | 0.475 | 0.750 |
| WebShop 单任务 | 0.719 | 0.660 | 0.790 |
| ALFWorld + WebShop 多任务 | 0.555 | 0.504 | 0.833 |

### 3.2 合并后的观测预测梯度与各任务策略梯度的范数比

单任务中，我们用本任务的 World Model 梯度范数除以 Agent 梯度范数。多任务中，两项任务各占一半权重。以 ALFWorld 为例，分子是两个任务的 World Model 梯度按训练权重相加后的范数，分母是 ALFWorld 的 Agent 梯度对多任务参数更新的实际贡献。

| 训练设置 | ALFWorld 范数比中位数 | ALFWorld 比值 > 1 的批次占比 | WebShop 范数比中位数 | WebShop 比值 > 1 的批次占比 |
|---|---:|---:|---:|---:|
| 单任务，权重 1 | 2.24 | 92.6% | 1.05 | 53.8% |
| 多任务，权重 1 | **3.27** | **99.6%** | **1.82** | **76.8%** |
| 多任务，权重 0.2 | **0.83** | **37.3%** | **0.44** | **21.8%** |

权重为 1 时，两个任务的 Agent 梯度在多任务更新中都面对相对更强的 World Model 梯度。对 WebShop，两者在单任务训练中通常大小接近；多任务训练中，约四分之三的有效批次里，全部 World Model 梯度都超过了 WebShop 的 Agent 贡献。

### 3.3 监督权重的影响

为缓解上述问题，一种直接的做法是降低世界模型预测损失的统一权重 $\lambda$。我们比较纯 GRPO 与两种监督权重下的多任务训练结果，考察降低权重后，多任务梯度的批次间方差、两类梯度的相对尺度和两个任务的验证成功率如何变化。

| 多任务训练设置 | ALFWorld 验证成功率 | WebShop 验证成功率 | 多任务梯度方差迹中位数 |
|---|---:|---:|---:|
| Agent | 64.84% | 59.37% | 0.562 |
| Agent + World Model，权重 1 | 45.31% | 51.56% | 0.833 |
| Agent + World Model，权重 0.2 | **71.87%** | **67.18%** | 0.670 |

表中各行分别汇总独立训练 320 步的梯度诊断结果。方差迹按第 3.1 节的方法计算，三组均使用完整训练目标的梯度。

将 World Model 权重从 1 降至 0.2 后，裁剪后多任务梯度方差迹中位数的估计值从 0.833 降至 0.670。按表中数值，权重 0.2 的 ALFWorld 和 WebShop 成功率比权重 1 分别高 **26.56** 和 **15.62** 个百分点，比纯 Agent 基线分别高 **7.03** 和 **7.81** 个百分点。

### 3.4 多任务表现对监督权重的敏感性

为考察上述收益对监督强度的敏感性，我们在 ALFWorld 和 WebShop 上设置了七档 World Model 权重，以两项验证成功率的百分数之和衡量整体表现。纯 GRPO 的基线为 124.21。以下列出已有的六档结果，权重为 0.001 的结果尚未报告。

| World Model 权重 | 成功率之和 |
|---:|---:|
| 0.001 | 120.41 |
| 0.01 | 128.12 |
| 0.05 | 125.38 |
| 0.1 | 122.25 |
| 0.2 | 139.05 |
| 0.3 | 128.60 |
| 0.4 | 113.81 |
| 0.5 | 76.55 |
| 1 | 96.87 |

![不同 World Model 权重下 ALFWorld 和 WebShop 的验证成功率之和，虚线为纯 GRPO 基线](assets/wm_weight_success_sum.png)

![不同统一监督权重下 ALFWorld 与 WebShop 的验证成功率之和（新版矢量图，含 9 档权重）](assets/wm_weight_sensitivity_v2.png)

矢量文件：[PDF](assets/wm_weight_sensitivity_v2.pdf) · [PNG 预览](assets/wm_weight_sensitivity_v2.png) · [绘图脚本](assets/plot_wm_weight_sensitivity_v2.py)

**结论** 多任务训练中观测预测的收益随统一权重变化呈非单调趋势。将 $\lambda$ 从 1 降至 0.5 时，成功率之和从 96.87 降至 76.55。降至 0.2 时，成功率之和升至 139.05，在已报告的设置中最高。继续降低权重后，该指标回落至纯 GRPO 基线附近。

这些结果表明，适度降低统一权重可以减小多任务梯度的批次间方差，缓解辅助梯度与各任务策略梯度之间的尺度失衡，使两个任务重新从观测预测中获益。但这一做法带来的性能提升有限，且任务表现对权重取值敏感。统一权重只能调节整体监督强度。降低权重时，与后续决策密切相关的关键信息和无关内容受到的监督会按相同比例减弱。

能否利用智能体交互轨迹中已有的信息，在几乎不增加训练开销的前提下，为每个观测 token 分配监督权重，将有限的监督集中到与后续决策密切相关的内容上？智能体生成后续动作时，对不同观测的关注程度有所差异，即使在同一观测内，各个 token 获得的注意力也不同。下一节我们利用这两类注意力差异，在观测级和 token 级分别调整预测损失的权重。

## 4 后续动作注意力引导的分层观测监督

### 4.1 后续动作对观测 token 的注意力

同一条轨迹提供了两个时刻的信息：Agent 执行动作后，环境给出下一条观测；随后，Agent 生成新动作时，对这条观测中的不同 token 分配了不同的注意力。我们用后者为前者的预测交叉熵加权。对观测 \(o\)，追踪随后最多三个动作，只对能够看到该观测且 token 对齐成功的读取取平均。记第 \(i\) 个 token 得到的注意力为 \(a_{oi}\)。

### 4.2 观测级加权：不同观测的相对重要性

不同观测在后续决策中受到的关注程度不同。将观测 \(o\) 中各 token 的注意力相加，得到总关注 \(M_o=\sum_i a_{oi}\)。在同任务的原始 mini batch 中，对有有效读取的观测计算平均总关注 \(\bar M\)，得到观测重要性权重

$$
w_o^{\mathrm{obs}}=
\begin{cases}
\dfrac{M_o}{\bar M}, & \bar M>0\ \text{且有有效读取},\\
0, & \text{其他情况。}
\end{cases}
$$

观测级权重用于表示不同 observation 的相对关注程度。仅观测级消融另行使用高于平均关注度的正部分快速筛选。

### 4.3 Token 级加权：同一观测内的相对关注度

同一条观测中，不同 token 对后续决策的作用也有差异。设观测 \(o\) 包含 \(n_o\) 个有效目标 token，观测内平均注意力为 \(\bar a_o=M_o/n_o\)。我们用超出平均水平的注意力占该 token 自身注意力的比例，作为 token 关注权重

$$
w_{oi}^{\mathrm{tok}}=
\begin{cases}
1-\dfrac{\bar a_o}{a_{oi}}, & a_{oi}>\bar a_o,\\
0, & \text{其他情况。}
\end{cases}
$$

注意力高于观测内平均水平的 token 获得正权重，受到的相对关注越强，权重越接近 1。

### 4.4 分层权重与世界模型的预测损失

将观测级权重与 token 关注权重相乘，得到每个 token 的交叉熵权重 \(w_{oi}=w_o^{\mathrm{obs}}w_{oi}^{\mathrm{tok}}\)。

$$
w_{oi} =
\begin{cases}
 \dfrac{M_o}{\bar M}\left(1-\dfrac{\bar a_o}{a_{oi}}\right),
& \bar M>0,\ a_{oi}>\bar a_o\ \text{且有有效读取},\\
0, & \text{其他情况。}
\end{cases}
\qquad
L_{\mathrm{WM}}=\frac{1}{N}\sum_{o,i}w_{oi}(-\log p_{oi}).
$$

\(p_{oi}\) 是真实目标 token 的预测概率。\(N\) 包含该任务 mini batch 的全部有效观测目标 token，包括权重为零的 token。ALFWorld 和 WebShop 分别计算权重，外层系数均为 1。这样，观测之间的关注差异决定同样突出的 token 可以学多强，观测内部的关注差异决定具体学哪些 token。[use_v4 方法与计算示例](paw_use_weight_v4.md)

## 5 多任务训练的主要结果

### 5.1 ALFWorld 与 WebShop 上的多任务表现

RL Training 各行用于报告 ALFWorld 和 WebShop 多任务训练的结果。WM 表示统一权重为 1 的观测预测监督，ours 表示后续动作注意力引导的分层监督。

| Type | Method | ALFWorld Pick | Look | Clean | Heat | Cool | Pick2 | Avg.Succ. | WebShop Score | Succ. | Succ. Sum |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Closed-Source Model** | | | | | | | | | | | |
| Prompting | GPT-4o | 75.3 | 60.8 | 31.2 | 56.7 | 21.6 | 49.8 | 48.0 | 31.8 | 23.7 | 71.7 |
| Prompting | Gemini-2.5-Pro | 92.8 | 63.3 | 62.1 | 69.0 | 26.6 | 58.7 | 60.3 | 42.5 | 35.9 | 96.2 |
| **Qwen2.5-1.5B-Instruct** | | | | | | | | | | | |
| Prompting | Qwen2.5 | 5.9 | 5.5 | 3.3 | 9.7 | 4.2 | 0.0 | 4.1 | 23.1 | 5.2 | 9.3 |
| Prompting | ReAct | 17.4 | 20.5 | 15.7 | 6.2 | 7.7 | 2.0 | 12.8 | 40.1 | 11.3 | 24.1 |
| Prompting | Reflexion | 35.3 | 22.2 | 21.7 | 13.6 | 19.4 | 3.7 | 21.8 | 55.8 | 21.9 | 43.7 |
| RL Training | GRPO | 79.4 | 23.5 | 77.3 | 91.7 | 69.2 | 35.3 | 64.8 | 70.0 | 59.4 | 124.2 |
| RL Training | GRPO w/ WM | 66.7 | 46.2 | 53.3 | 35.7 | 27.8 | 20.0 | 45.3 | 71.9 | 51.6 | 96.9 |
| RL Training | GRPO w/ WM (λ = 0.2) | 72.7 | 42.9 | 100.0 | 61.5 | 80.8 | 40.9 | 71.9 | 81.3 | 67.2 | 139.1 |
| RL Training | **GRPO w/ ours** | 93.9 | 75.0 | 86.4 | 58.3 | 80.8 | 73.7 | 81.3 | 86.3 | 75.8 | 157.1 |
| RL Training | GiGPO | 81.8 | 62.5 | 77.3 | 66.7 | 53.8 | 63.2 | 68.8 | 72.3 | 60.5 | 129.3 |
| RL Training | GiGPO w/ WM | 81.1 | 66.7 | 59.1 | 72.7 | 55.6 | 28.6 | 60.2 | 78.2 | 54.3 | 114.5 |
| RL Training | GiGPO w/ WM (λ = 0.2) | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| RL Training | **GiGPO w/ ours** | 97.0 | 69.2 | 86.7 | 85.7 | 77.8 | 85.0 | 85.9 | 79.6 | 67.2 | 153.1 |

GRPO w/ WM（λ = 0.2）的结果取自 [SwanLab 运行 `qiu61tud`](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/qiu61tud)。ALFWorld 取第 170 步，WebShop 取第 200 步。成功率和由这两个检查点的成功率相加得到。

### 5.2 WebShop 与 Search 上的多任务表现

模型为 **Qwen2.5-1.5B-Instruct**。Single-Hop QA 包括 NQ、TriviaQA 和 PopQA，Multi-Hop QA 包括 HotpotQA、2Wiki、MuSiQue 和 Bamboogle。† 和 ⋆ 分别表示域内和域外评测数据集。

| Type | Method | NQ<sup>†</sup> | TriviaQA<sup>⋆</sup> | PopQA<sup>⋆</sup> | HotpotQA<sup>†</sup> | 2Wiki<sup>⋆</sup> | MuSiQue<sup>⋆</sup> | Bamboogle<sup>⋆</sup> | Search Avg.Succ. | WebShop Score | WebShop Succ. | Succ. Sum |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RL Training | GRPO | 16.8 | 33.4 | 14.1 | 16.4 | 22.9 | 2.7 | 8.0 | 20.4 | 71.4 | 46.1 | 66.5 |
| RL Training | GRPO w/ WM | 16.8 | 34.9 | 14.2 | 16.7 | 23.7 | 3.7 | 10.4 | 21.1 | 65.0 | 32.8 | 53.9 |
| RL Training | GRPO w/ WM (λ = 0.2) | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| RL Training | **GRPO w/ ours** | 16.3 | 35.6 | 14.5 | 16.7 | 22.5 | 3.3 | 12.0 | 21.0 | 80.0 | 53.1 | 74.1 |
| RL Training | GiGPO | 35.0 | 53.2 | 41.2 | 25.4 | 21.7 | 5.1 | 14.4 | 34.6 | 70.5 | 45.3 | 79.9 |
| RL Training | GiGPO w/ WM | 35.4 | 51.2 | 40.7 | 23.2 | 24.9 | 4.7 | 9.6 | 34.5 | 0.0 | 0.0 | 34.5 |
| RL Training | GiGPO w/ WM (λ = 0.2) | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| RL Training | **GiGPO w/ ours** | 39.3 | 55.1 | 41.0 | 26.0 | 23.1 | 6.2 | 16.0 | 35.8 | 81.2 | 61.7 | 97.5 |

GRPO、GRPO w/ WM 和 GRPO w/ ours 分别取 `eaztqcct` 第 280 步、`jr8ts2j8` 第 260 步和 `3kcczutm` 第 320 步。GiGPO w/ WM 取 `m6tdl1nl` 第 140 步，此时 WebShop 分数和成功率均为 0。[SwanLab 运行索引](llm_agent_world_model_swanlab_runs.md)

表中 GiGPO 和 GiGPO w/ ours 两行对调了 Search 结果。GiGPO 行的 WebShop 结果取自 `ebilxzp2` 第 220 步，Search 结果取自 `1zg3jfoo` 第 280 步。GiGPO w/ ours 行的 WebShop 结果取自 `1zg3jfoo` 第 280 步，Search 结果取自 `ebilxzp2` 第 220 步。两行的成功率和分别为 79.9 和 97.5，均由两个检查点的结果相加得到。

### 5.3 ALFWorld、WebShop 与 Search 的联合训练表现

三个数据集的总体成功率均以百分数表示，各自保留一位小数后相加得到 Succ. Sum。

| Type | Method | ALFWorld Avg.Succ. | WebShop Succ. | Search Avg.Succ. | Succ. Sum |
|---|---|---:|---:|---:|---:|
| RL Training | GRPO | 待填 | 待填 | 待填 | 待填 |
| RL Training | GRPO w/ WM | 待填 | 待填 | 待填 | 待填 |
| RL Training | GRPO w/ WM (λ = 0.2) | 待填 | 待填 | 待填 | 待填 |
| RL Training | **GRPO w/ ours** | 待填 | 待填 | 待填 | 待填 |
| RL Training | GiGPO | 待填 | 待填 | 待填 | 待填 |
| RL Training | GiGPO w/ WM | 待填 | 待填 | 待填 | 待填 |
| RL Training | GiGPO w/ WM (λ = 0.2) | 待填 | 待填 | 待填 | 待填 |
| RL Training | **GiGPO w/ ours** | 待填 | 待填 | 待填 | 待填 |

## 6 训练过程分析与消融实验

### 6.1 不同监督方法下的多任务梯度方差迹与范数比

范数比使用裁剪前的梯度，以所有参与联合训练的任务合成后的 World Model 梯度范数为分子、对应任务对策略梯度的实际贡献范数为分母，逐批计算后取中位数。

#### 6.1.1 ALFWorld + WebShop

| 方法 | 裁剪后的多任务梯度方差迹 | ALFWorld 范数比中位数 | WebShop 范数比中位数 |
|---|---:|---:|---:|
| GRPO w/ WM | 0.833 | 3.27 | 1.82 |
| GRPO w/ WM (λ = 0.2) | 0.670 | 0.83 | 0.44 |
| **GRPO w/ ours** | 0.691 | 0.96 | 0.65 |
| GiGPO w/ WM | 0.871 | 0.97 | 10.41 |
| GiGPO w/ WM (λ = 0.2) | 待填 | 待填 | 待填 |
| **GiGPO w/ ours** | 0.850 | 0.18 | 0.15 |

GRPO w/ WM（λ = 0.2）取自 `qiu61tud`。裁剪后的方差迹沿用第 3.3 节的估计值，取 33 个诊断点的下界中位数与上界中位数的平均值。ALFWorld 和 WebShop 的范数比分别统计了 201 和 193 个策略梯度非零的批次。

#### 6.1.2 WebShop + Search

| 方法 | 裁剪后的多任务梯度方差迹 | WebShop 范数比中位数 | Search 范数比中位数 |
|---|---:|---:|---:|
| GRPO w/ WM | 0.837 | 1.02 | 1.15 |
| GRPO w/ WM (λ = 0.2) | 待填 | 待填 | 待填 |
| **GRPO w/ ours** | 0.796 | 0.46 | 0.78 |
| GiGPO w/ WM | 0.889 | 5.23 | 3.60 |
| GiGPO w/ WM (λ = 0.2) | 待填 | 待填 | 待填 |
| **GiGPO w/ ours** | 0.802 | 0.13 | 2.43 |

已有数据的四组在第 1 步和此后每个 20 的倍数步记录梯度。方差迹取各诊断点的样本协方差迹中位数。GiGPO w/ WM 统计至第 240 步，共 13 个诊断点。其余三组统计至第 320 步，各有 17 个诊断点。

计算范数比时，仅保留对应任务策略梯度非零的批次。按 WebShop、Search 的顺序，GRPO w/ WM 的有效批次数为 111 和 134，GRPO w/ ours 为 93 和 112，GiGPO w/ WM 为 164 和 181，GiGPO w/ ours 为 139 和 152。

#### 6.1.3 ALFWorld + WebShop + Search

| 方法 | 裁剪后的多任务梯度方差迹 | ALFWorld 范数比中位数 | WebShop 范数比中位数 | Search 范数比中位数 |
|---|---:|---:|---:|---:|
| GRPO w/ WM | 待填 | 待填 | 待填 | 待填 |
| GRPO w/ WM (λ = 0.2) | 待填 | 待填 | 待填 | 待填 |
| **GRPO w/ ours** | 待填 | 待填 | 待填 | 待填 |
| GiGPO w/ WM | 待填 | 待填 | 待填 | 待填 |
| GiGPO w/ WM (λ = 0.2) | 待填 | 待填 | 待填 | 待填 |
| **GiGPO w/ ours** | 待填 | 待填 | 待填 | 待填 |

### 6.2 各任务的观测 token 平均权重

Token 平均权重按每步的有效观测目标 token 数加权，计入零权重。续训步数重叠时，取后一次运行的记录。[SwanLab 运行索引](llm_agent_world_model_swanlab_runs.md)

#### 6.2.1 ALFWorld + WebShop

| 方法 | ALFWorld token 平均权重 | WebShop token 平均权重 |
|---|---:|---:|
| **GRPO w/ ours** | 0.162 | 0.111 |
| **GiGPO w/ ours** | 0.161 | 0.104 |

#### 6.2.2 WebShop + Search

| 方法 | WebShop token 平均权重 | Search token 平均权重 |
|---|---:|---:|
| **GRPO w/ ours** | 0.110 | 0.104 |
| **GiGPO w/ ours** | 0.111 | 0.109 |

#### 6.2.3 ALFWorld + WebShop + Search

| 方法 | ALFWorld token 平均权重 | WebShop token 平均权重 | Search token 平均权重 |
|---|---:|---:|---:|
| **GRPO w/ ours** | 待填 | 待填 | 待填 |
| **GiGPO w/ ours** | 待填 | 待填 | 待填 |

### 6.3 训练期间的平均回合奖励与变化趋势

平均回合奖励取各训练步的 `episode/reward/mean` 的算术平均。w/ WM 默认使用权重 1，w/ WM (λ = 0.2) 使用权重 0.2。现有曲线未包含权重 0.2 的实验。

#### 6.3.1 ALFWorld + WebShop

| 方法 | ALFWorld 平均回合奖励 | WebShop 平均回合奖励 |
|---|---:|---:|
| GRPO | 4.31 | 4.67 |
| GRPO w/ WM | 3.01 | 4.44 |
| GRPO w/ WM (λ = 0.2) | 5.75 | 4.95 |
| **GRPO w/ LAWS** | 5.69 | 4.92 |
| GiGPO | 4.92 | 3.83 |
| GiGPO w/ WM | 4.33 | 4.50 |
| GiGPO w/ WM (λ = 0.2) | 待填 | 待填 |
| **GiGPO w/ LAWS** | 5.69 | 4.61 |

下图对全部 320 步的原始回合奖励进行高斯平滑（σ = 10 步）。浅绿色区域标出最后 40 步（第 281–320 步）。

![GRPO 和 GiGPO 在 ALFWorld 与 WebShop 多任务训练中的回合奖励曲线](assets/episode_reward_alfworld_webshop.png)

[矢量 PDF](assets/episode_reward_alfworld_webshop.pdf)

#### 6.3.2 WebShop + Search

| 方法 | WebShop 平均回合奖励 | Search 平均回合奖励 |
|---|---:|---:|
| GRPO | 2.23 | 0.14 |
| GRPO w/ WM | 1.78 | 0.14 |
| GRPO w/ WM (λ = 0.2) | 待填 | 待填 |
| **GRPO w/ LAWS** | 2.75 | 0.14 |
| GiGPO | 2.36 | 0.32 |
| GiGPO w/ WM | 0.04 | 0.27 |
| GiGPO w/ WM (λ = 0.2) | 待填 | 待填 |
| **GiGPO w/ LAWS** | 2.80 | 0.29 |

GiGPO w/ WM 的回合奖励统计覆盖第 1–245 步。其余已有数据的五组均覆盖第 1–320 步。

下图对各组的逐步平均回合奖励进行高斯平滑（σ = 10 步）。圆点标出各组最后一个有记录的训练步，浅绿色区域标出第 281–320 步。两列采用不同的纵轴范围，绘图方法见附录 A。

![GRPO 和 GiGPO 在 WebShop 与 Search 多任务训练中的回合奖励曲线](assets/episode_reward_webshop_search.png)

[矢量 PDF](assets/episode_reward_webshop_search.pdf)

#### 6.3.3 ALFWorld + WebShop + Search

| 方法 | ALFWorld 平均回合奖励 | WebShop 平均回合奖励 | Search 平均回合奖励 |
|---|---:|---:|---:|
| GRPO | 待填 | 待填 | 待填 |
| GRPO w/ WM | 待填 | 待填 | 待填 |
| GRPO w/ WM (λ = 0.2) | 待填 | 待填 | 待填 |
| **GRPO w/ LAWS** | 待填 | 待填 | 待填 |
| GiGPO | 待填 | 待填 | 待填 |
| GiGPO w/ WM | 待填 | 待填 | 待填 |
| GiGPO w/ WM (λ = 0.2) | 待填 | 待填 | 待填 |
| **GiGPO w/ LAWS** | 待填 | 待填 | 待填 |

### 6.4 分层观测监督的训练耗时与显存开销

#### 6.4.1 ALFWorld + WebShop

在同一算法下，三种方法使用相同的两张 GPU 和相同的批次设置。每组运行 5 步，第 1 步用于预热，取第 2 至 5 步的平均单步耗时乘以 320，估算完整训练耗时。计时覆盖采样和模型更新。实验期间关闭验证、检查点保存和梯度诊断。我们每 0.1 秒采集一次两张 GPU 的显存占用，取第 2 至 5 步内观测到的单卡最大值。

最后两列分别报告 w/ LAWS 相对纯 Agent 和 w/ WM 的绝对增量，括号内为相对增幅。增量和增幅均用四舍五入前的数值计算。

| 算法 | 指标 | 纯 Agent | w/ WM | **w/ LAWS** | 相对纯 Agent 增量（%） | 相对 w/ WM 增量（%） |
|---|---|---:|---:|---:|---:|---:|
| GRPO | 平均单步耗时（秒） | 378.00 | 402.83 | **424.33** | +46.33（+12.3%） | +21.50（+5.3%） |
| GRPO | 320 步估算耗时（小时） | 33.60 | 35.81 | **37.72** | +4.12（+12.3%） | +1.91（+5.3%） |
| GRPO | 单卡峰值显存（GiB） | 93.47 | 93.76 | **94.37** | +0.90（+1.0%） | +0.61（+0.7%） |
| GiGPO | 平均单步耗时（秒） | 379.93 | 400.56 | **420.47** | +40.54（+10.7%） | +19.91（+5.0%） |
| GiGPO | 320 步估算耗时（小时） | 33.77 | 35.60 | **37.37** | +3.60（+10.7%） | +1.77（+5.0%） |
| GiGPO | 单卡峰值显存（GiB） | 92.73 | 92.95 | **94.25** | +1.51（+1.6%） | +1.30（+1.4%） |

与 w/ WM 相比，分层观测监督在 GRPO 和 GiGPO 下的平均单步耗时分别增加 5.3% 和 5.0%，单卡峰值显存分别增加 0.61 GiB 和 1.30 GiB。

#### 6.4.2 ALFWorld + WebShop + Search

| 算法 | 指标 | 纯 Agent | w/ WM | **w/ LAWS** | 相对纯 Agent 增量（%） | 相对 w/ WM 增量（%） |
|---|---|---:|---:|---:|---:|---:|
| GRPO | 平均单步耗时（秒） | 待填 | 待填 | 待填 | 待填 | 待填 |
| GRPO | 320 步估算耗时（小时） | 待填 | 待填 | 待填 | 待填 | 待填 |
| GRPO | 单卡峰值显存（GiB） | 待填 | 待填 | 待填 | 待填 | 待填 |
| GiGPO | 平均单步耗时（秒） | 待填 | 待填 | 待填 | 待填 | 待填 |
| GiGPO | 320 步估算耗时（小时） | 待填 | 待填 | 待填 | 待填 | 待填 |
| GiGPO | 单卡峰值显存（GiB） | 待填 | 待填 | 待填 | 待填 | 待填 |

### 6.5 消融实验：观测级权重、token 级权重与注意力统计范围

各组采用相同的 GRPO 多任务训练和评估设置。两种单层变体分别检验观测级和 token 级加权的作用。全局观测 token 加权检验计算 token 因子时，平均注意力的统计范围是否影响效果。

#### 6.5.1 ALFWorld + WebShop

| 变体 | World Model 监督权重 | 验证数据来源 | ALFWorld 平均成功率 | WebShop 成功率 | 成功率和 |
|---|---|---|---:|---:|---:|
| GRPO w/ LAWS | 同时使用观测级和 token 级权重 | `uvfjnpoc` 第 300 步 | 81.3 | 75.8 | 157.1 |
| 仅观测级加权 | 使用 \(\max(M_o/\bar M-1,0)\)，对同一条观测内的有效 token 使用相同权重 | `i53l952k` 第 300 步 | 81.3 | 69.9 | 151.2 |
| 仅 token 级加权（代用数据） | 保留观测内的 token 权重，将有有效读取的观测的观测级因子统一设为 1 | 全局观测 token 加权 `89a5gp5u` 第 280 步 | 72.7 | 61.7 | 134.4 |
| 全局观测 token 加权 | 不使用观测级因子，以同任务 mini batch 内各可读观测 token 均值的平均作为基准计算 token 因子 | `89a5gp5u` 第 320 步 | 74.2 | 59.0 | 133.2 |

成功率以百分数表示，先四舍五入到一位小数，再将两项相加。仅 token 级加权一行采用全局观测 token 加权的第 280 步结果，因此这两行的差异反映同一运行在不同步数的表现。[SwanLab 运行索引](llm_agent_world_model_swanlab_runs.md)

全局观测 token 组对每个 observation token 先按有效读取聚合得到 \(a_{oi}\)，再在当前任务 mini batch 的全部可读观测上计算各观测内平均注意力的均值：

$$
\bar a^{\mathrm{all-obs}}
=
\frac{1}{|\mathcal O|}
\sum_{o\in\mathcal O}
\left(\frac{1}{n_o}\sum_{i=1}^{n_o}a_{oi}\right).
$$

将 token 因子公式中的观测内均值 \(\bar a_o\) 替换为 \(\bar a^{\mathrm{all-obs}}\)，且不再乘观测级因子：

$$
w_{oi}^{\mathrm{global}}
=
\max\left(1-\frac{\bar a^{\mathrm{all-obs}}}{a_{oi}},0\right).
$$

这里不包含 prompt、历史 action 或 padding token。World Model 的交叉熵仍只在有效观测目标 token 上计算。

#### 6.5.2 ALFWorld + WebShop + Search

| 变体 | 验证数据来源 | ALFWorld 平均成功率 | WebShop 成功率 | Search 平均成功率 | 成功率和 |
|---|---|---:|---:|---:|---:|
| GRPO w/ LAWS | 待填 | 待填 | 待填 | 待填 | 待填 |
| 仅观测级加权 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 仅 token 级加权 | 待填 | 待填 | 待填 | 待填 | 待填 |
| 全局观测 token 加权 | 待填 | 待填 | 待填 | 待填 | 待填 |

### 6.6 联合训练中的世界模型损失与策略梯度损失

#### 6.6.1 ALFWorld + WebShop

两图分别展示 GRPO 和 GiGPO 在第 1–320 步的损失。每步对 ALFWorld 和 WebShop 的损失等权取平均，直接连接各步的原始均值。取数与绘图方法见附录 A。

**世界模型损失（World modeling loss）。** 每个子图比较统一权重的观测预测（w/ WM）和分层观测监督（w/ LAWS）。前者对有效观测 token 的交叉熵取平均，后者按第 4.4 节的权重计算。两种方法赋予各 token 的权重不同，曲线反映各自训练目标的变化。

![ALFWorld + WebShop 上 GRPO 和 GiGPO 的世界模型损失](assets/world_model_loss_alfworld_webshop.png)

[矢量 PDF](assets/world_model_loss_alfworld_webshop.pdf)

**策略梯度损失（Policy-gradient loss）。** 每个子图比较纯 Agent、w/ WM 和 w/ LAWS。图中保留策略梯度损失的正负号，灰色横线标出零点。GRPO 和 GiGPO 的纵轴范围分别为 −2.5 至 2.5 和 −15 至 15。

![ALFWorld + WebShop 上 GRPO 和 GiGPO 的策略梯度损失](assets/pg_loss_alfworld_webshop.png)

[矢量 PDF](assets/pg_loss_alfworld_webshop.pdf)

#### 6.6.2 ALFWorld + WebShop + Search

| 方法 | 统计步数范围 | 平均世界模型损失 | 平均策略梯度损失 |
|---|---|---:|---:|
| GRPO | 待填 | 不适用 | 待填 |
| GRPO w/ WM | 待填 | 待填 | 待填 |
| **GRPO w/ LAWS** | 待填 | 待填 | 待填 |
| GiGPO | 待填 | 待填 | 待填 |
| GiGPO w/ WM | 待填 | 待填 | 待填 |
| **GiGPO w/ LAWS** | 待填 | 待填 | 待填 |

## 附录 A 实验设置、指标计算与结论边界

### 第 6.3 节的回合奖励取数与绘图

**读取逐步奖励。** 从 SwanLab 的训练记录中读取全局训练步和对应环境的平均回合奖励。ALFWorld、WebShop 和 Search 分别使用 `train/alfworld/episode/reward/mean`、`train/webshop/episode/reward/mean` 和 `train/search/episode/reward/mean`。训练代码在每步按轨迹 ID 去重，每条轨迹取一次回合奖励，再对同一环境的轨迹求平均。[指标计算](../verl/trainer/ppo/metric_utils.py#L131) · [按任务记录指标](../verl/trainer/ppo/ray_trainer.py#L2346)

**合并续训记录。** 按下表的步数范围截取各次运行，再按全局训练步从小到大拼接。同一步重复出现时保留后一次运行的记录。表中括号内为包含首尾的训练步范围。第 6.3.1 节的纯 GRPO 使用两次独立训练，ALFWorld 取第一次，WebShop 取第二次。[SwanLab 运行索引](llm_agent_world_model_swanlab_runs.md)

| 方法 | ALFWorld + WebShop（第 6.3.1 节） | WebShop + Search（第 6.3.2 节） |
|---|---|---|
| GRPO | ALFWorld `r9f180la`（1–320），WebShop `cjfs4kxl`（1–320） | `eaztqcct`（1–320） |
| GRPO w/ WM | `3igywvg0`（1–320） | `qpz94kg2`（1–120）+ `jr8ts2j8`（121–320） |
| GRPO w/ WM (λ = 0.2) | `qiu61tud`（1–320） | 待填 |
| GRPO w/ LAWS | `dyzavmhv`（1–25）+ `rmrlg6qo`（26–35）+ `569580v7`（36–295）+ `uvfjnpoc`（296–320） | `ep2gpbt3`（1–180）+ `3kcczutm`（181–320） |
| GiGPO | `f1vr2ebc`（1–285）+ `jjjhv8ka`（286–320） | `ebilxzp2`（1–320） |
| GiGPO w/ WM | `446m2p9p`（1–115）+ `8d99nxjh`（116–320） | `8pv2pu4l`（1–20）+ `akbaeg1d`（21–40）+ `m6tdl1nl`（41–245） |
| GiGPO w/ LAWS | `cx4wchkh`（1–35）+ `w05c6vcv`（36–180）+ `ub4ydukv`（181–320） | `94lt9djb`（1–20）+ `1zg3jfoo`（21–320） |

**计算表中均值。** 检查每组每个环境在统计区间内每步恰有一个值。设第 $t$ 步的原始平均回合奖励为 $r_t$，表中数值为 $\frac{1}{T}\sum_{t=1}^{T}r_t$，每步等权，最后保留两位小数。WebShop + Search 的 GiGPO w/ WM 取 $T=245$，其余各组取 $T=320$。

**绘制第 6.3.1 节的曲线。** 对每种方法在每个环境中的 320 个原始值分别做一维高斯平滑，标准差为 10 个训练步。先拼接续训记录，再对整条序列平滑。横轴为训练步，纵轴为平滑后的平均回合奖励。四个子图按行排列 GRPO、GiGPO，按列排列 ALFWorld、WebShop。四张图均使用 DejaVu Sans 字体。蓝色虚线表示 Agent，粉色点划线表示 + WM，青绿色实线表示 + LAWS。圆点标出第 320 步的平滑值，浅绿色背景标出第 281–320 步。[原图](assets/episode_reward_alfworld_webshop.png)

[矢量 PDF](assets/episode_reward_alfworld_webshop.pdf)

**绘制第 6.3.2 节的曲线。** 用 SwanLab 的 `run.metrics(keys=["train/webshop/episode/reward/mean", "train/search/episode/reward/mean"], all=True)` 读取完整记录。按上表截取各次运行的 `step` 和 `value`，拼接后按步数排序。将每种方法在每个环境中的原始奖励组成浮点数组 `rewards`，分别调用 `scipy.ndimage.gaussian_filter1d(rewards, sigma=10, mode="reflect", truncate=4.0)`。高斯核覆盖当前步及左右各 40 步，序列两端采用镜像延拓。

用 Matplotlib 绘制四个子图，行顺序和线型沿用第 6.3.1 节。左列为 WebShop，纵轴范围为 0–6。右列为 Search，纵轴范围为 0–0.4。横轴统一为 0–320，数据从第 1 步开始。用浅绿色标出第 281–320 步，圆点标出每条曲线的最后一个平滑值。GiGPO w/ WM 在两个环境中都只平滑和绘制第 1–245 步，终点标注 `Step 245`。其余曲线画到第 320 步。[WebShop + Search 奖励曲线](assets/episode_reward_webshop_search.png)

[矢量 PDF](assets/episode_reward_webshop_search.pdf)

**奖励曲线的边界处理。** 两张奖励图均使用上述镜像延拓设置。

### 第 6.6 节的训练损失取数与绘图

**读取损失。** 用 SwanLab 的 `run.metrics(keys=keys, all=True)` 读取完整记录。将下列字段中的 `{task}` 分别替换为 `alfworld` 和 `webshop`，从每条记录提取 `step` 和 `value`。

- `joint/{task}/actor/world_model_loss` 记录乘以外层系数前的世界模型损失。w/ WM 和 w/ LAWS 的外层系数均为 1。纯 Agent 关闭观测预测，图中只画两种观测监督方法。
- `joint/{task}/actor/pg_loss` 记录策略梯度损失，计算时尚未加入熵、KL 和世界模型项。三种方法均使用此字段。[损失计算与记录](../verl/workers/actor/dp_actor.py#L568)

**拼接与合并。** 纯 GRPO 的两个任务均取第一次训练 `r9f180la` 的第 1–320 步。其余五组沿用附录 A 中第 6.3.1 节的运行编号和截取范围。按全局步数拼接后，检查每个字段在第 1–320 步均有唯一的有限值。训练代码在每轮联合更新中取各任务最后一条损失记录，再跨进程求平均。同一训练步有多轮联合更新时，日志保留最后一轮的损失。按联合更新的任务权重计算每步损失 $L_t=(L_{t,\mathrm{ALFWorld}}+L_{t,\mathrm{WebShop}})/2$。[联合更新](../verl/workers/fsdp_workers.py#L747) · [逐步记录](../verl/trainer/ppo/ray_trainer.py#L2302)

**绘图。** 用 Matplotlib 按训练步连接每步的 $L_t$，保留原始波动。左侧为 GRPO，右侧为 GiGPO。横轴范围为 0–320，每 40 步标一个刻度。世界模型损失的纵轴统一为 0–1.5。策略梯度损失的纵轴按优化器分别设置，灰色横线标出零点。两张损失图沿用奖励图的配色和线型，背景为白色。

### 梯度诊断与其他实验说明

- **多任务 Agent 分量的方差迹区间。** 两次运行都记录了每对 mini batch 的两任务 Agent 梯度范数和夹角余弦，因此可以算出等权合并后每批梯度的平方范数。计算方差迹还需要两个任务各自平均梯度的内积，日志仅记录了这两个平均梯度的范数。用范数之积约束内积的绝对值，再分别取 33 个检测点下界和上界的中位数。纯 GRPO 的 314 对 mini batch 给出约 1.089–1.293；World Model 权重 1 的运行给出约 0.998–1.194。两者都是全程中位数的界限。[纯 GRPO 逐批诊断](../outputs/verl_agent_alfworld_webshop_qwen2.5_1.5b/grpo_joint_alfworld_webshop_fixsplitTrue_20261120_164200/20261120_164200/gradient_metrics.jsonl)

- **单任务与多任务的对照。** 梯度诊断均在 step 1 和此后每个 10 的倍数步检测，直到各自训练结束。各范数比均使用已乘损失权重的梯度，逐批计算。按任务统计时，只在该任务 Agent 梯度非零的批次上计算中位数和超过 1 的占比。权重 1 的 ALFWorld 单任务、WebShop 单任务和多任务分别有 298、221、296 个 Agent 梯度非零的检测批次。三组的批次大小和采样轨迹取自各自训练。[单任务 ALFWorld（rxc7zhmh）](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_qwen2.5_1.5b/runs/rxc7zhmh) · [单任务 WebShop（i35y40f4）](https://swanlab.cn/@zhuweihao12138/verl_agent_webshop_qwen2.5_1.5b/runs/i35y40f4)
- **成功率与方差。** 单任务成功率取 160 步内 16 个验证点的算术平均，分段的纯 GRPO 日志按绝对步数接续。多任务的前 160 步对照以纯 GRPO 诊断运行 `cjfs4kxl` 为基线。对这 160 步内的 16 个验证点取算术平均，加入权重 1 的 World Model 后，ALFWorld 和 WebShop 的成功率分别下降 18.70 和 1.61 个百分点。两个任务在这 160 步内的范数比中位数分别为 3.33 和 1.71，均高于各自单任务。[纯 GRPO 诊断运行](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/cjfs4kxl) · [运行索引与接续步数](llm_agent_world_model_swanlab_runs.md)
- **多任务方差迹。** 第 3.3 节在 33 个检测点分别计算裁剪后完整目标梯度方差迹的上下界，再分别取中位数并求两者均值。纯 GRPO 的完整目标包含 KL 和熵项，因此估计值为 0.562，第 3.1 节只计策略梯度时为 0.555。[纯 GRPO](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/cjfs4kxl) · [权重 1](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/3igywvg0) · [权重 0.2](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/qiu61tud)
- **早期方案 use_v3。** 注意力是决策使用程度的代理。系数 0.5 的 `use_v3` 运行取得 54.35% 和 44.17% 的平均成功率，均低于统一权重 0.2。该运行的 World Model / Agent 梯度范数比中位数仅为 0.00170。use_v4 沿用后续动作的读取信息，改用相对关注度直接加权交叉熵。[use_v3 实验](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/88q8yc1m) · [使用强度计算](../verl/trainer/ppo/paw_use_weight.py) · [World Model 损失](../verl/trainer/ppo/core_algos.py)
- **use_v4 的证据范围。** 第 30–39 步报告的是各步平均 token 权重的算术平均。交叉熵权重和模型梯度范数是两个量。阶段性权重记录说明监督如何分配；检验这种分配是否改善成功率，需比较同程验证结果。还可在同一观测内打乱 token 权重，保留该观测的权重分布，单独检验读取位置提供的信息。[初始运行](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/dyzavmhv) · [后续运行](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/rmrlg6qo)

## 附录 B ALFWorld 与 Search 的联合训练结果

### B.1 多任务表现

模型为 **Qwen2.5-1.5B-Instruct**。Single-Hop QA 包括 NQ、TriviaQA 和 PopQA，Multi-Hop QA 包括 HotpotQA、2Wiki、MuSiQue 和 Bamboogle。† and ⋆ indicate in-domain and out-of-domain evaluation datasets, respectively.

| Type | Method | ALFWorld Avg.Succ | NQ<sup>†</sup> | TriviaQA<sup>⋆</sup> | PopQA<sup>⋆</sup> | HotpotQA<sup>†</sup> | 2Wiki<sup>⋆</sup> | MuSiQue<sup>⋆</sup> | Bamboogle<sup>⋆</sup> | Avg.Succ | Succ. Sum |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RL Training | GRPO | 70.3 | 16.9 | 35.4 | 14.0 | 17.2 | 25.3 | 3.2 | 8.0 | 21.6 | 91.9 |
| RL Training | GRPO w/ WM | 60.9 | 16.7 | 35.2 | 15.0 | 16.3 | 21.3 | 2.7 | 11.2 | 20.7 | 81.6 |
| RL Training | GRPO w/ WM (λ = 0.2) | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| RL Training | **GRPO w/ ours** | | | | | | | | | | |
| RL Training | GiGPO | | | | | | | | | | |
| RL Training | GiGPO w/ WM | | | | | | | | | | |
| RL Training | GiGPO w/ WM (λ = 0.2) | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 | 待填 |
| RL Training | **GiGPO w/ ours** | | | | | | | | | | |

### B.2 多任务梯度方差迹与范数比

| 方法 | 裁剪后的多任务梯度方差迹 | ALFWorld 范数比中位数 | Search 范数比中位数 |
|---|---:|---:|---:|
| GRPO w/ WM | 0.833 | 3.07 | 2.72 |
| GRPO w/ WM (λ = 0.2) | 待填 | 待填 | 待填 |
| **GRPO w/ ours** | | | |
| GiGPO w/ WM | | | |
| GiGPO w/ WM (λ = 0.2) | 待填 | 待填 | 待填 |
| **GiGPO w/ ours** | | | |

在 GRPO w/ WM 的 317 对诊断批次中，Search 有 289 批（91.2%）的有效观测目标 token 数为零。此时合并后的 World Model 梯度完全来自 ALFWorld。计入 Search 范数比的 284 批中，有 256 批属于这种情况，因此 2.72 主要反映 ALFWorld 的观测预测梯度相对于 Search 策略梯度贡献的大小。

### B.3 观测 token 平均权重

| 方法 | ALFWorld token 平均权重 | Search token 平均权重 |
|---|---:|---:|
| **GRPO w/ ours** | | |
| **GiGPO w/ ours** | | |

### B.4 训练期间的平均回合奖励

| 方法 | ALFWorld 平均回合奖励 | Search 平均回合奖励 |
|---|---:|---:|
| GRPO | 4.51 | 0.1496 |
| GRPO w/ WM | 3.93 | 0.1444 |
| GRPO w/ WM (λ = 0.2) | 待填 | 待填 |
| **GRPO w/ ours** | | |
| GiGPO | | |
| GiGPO w/ WM | | |
| GiGPO w/ WM (λ = 0.2) | 待填 | 待填 |
| **GiGPO w/ ours** | | |

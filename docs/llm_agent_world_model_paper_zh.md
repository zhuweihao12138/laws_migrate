# 让未来动作引导多任务智能体强化学习中的世界模型学习

ACL 匿名投稿 · 中文译稿 · [英文原稿](../paper/main.pdf)

## 摘要

通过下一步观测预测提供世界模型监督能提升单任务智能体强化学习（RL），但在多任务在线 RL 中反而会损害性能。在 ALFWorld + WebShop 上的梯度分析表明，这一下降源于更高的批次间梯度波动以及更强的辅助-策略梯度范数失衡，而降低统一监督权重仅能带来有限且对权重敏感的收益。为在不增加额外生成的前提下将监督集中到与决策相关的内容，我们提出后续动作加权观测监督（Later-Action Weighted Supervision，LAWS）。借助后续动作的因果注意力，LAWS 按任务均值对观测加权，并在每条观测内门控高于均值的 token，且推理开销为零。我们证明，这一分层加权机制具有两级尺度不变性，并将每条观测的平均门控权重严格限制在 $1/4$ 以内，从而无需手动调节权重系数即可自动控制辅助梯度尺度。在 Qwen2.5-1.5B-Instruct 上基于 GRPO 和 GiGPO 的实验表明，LAWS 以较小的训练开销缓解了两类梯度问题，并稳定优于纯策略与统一监督基线：在 ALFWorld + WebShop 上将成功率之和在 GRPO 下从 124.2 提至 157.1、在 GiGPO 下从 129.3 提至 153.1；在 WebShop + Search 上则分别从 66.5 提至 74.1 和从 79.9 提至 97.5。

## 1 引言

训练大语言模型（LLM）智能体在多轮交互中做出准确决策，是语言模型后训练的核心目标（[Nakano 等，2022](https://arxiv.org/abs/2112.09332)、[Jin 等，2025](https://arxiv.org/abs/2503.09516)、[Feng 等，2025](https://arxiv.org/abs/2505.10978)）。近期研究引入世界模型，使智能体能够预判动作后果并改进策略（[Chae 等，2025](https://arxiv.org/abs/2410.13232)、[Yu 等，2026a](https://arxiv.org/abs/2602.05842)、[Liu 等，2026a](https://aclanthology.org/2026.emnlp-main.1200/)）。其中，在线强化学习（RL）方法在同策略采样轨迹上增加基于交互历史和动作的下一步观测预测损失（[Shrivastava 等，2026](https://arxiv.org/abs/2605.24517)、[Li 等，2026a](https://arxiv.org/abs/2607.27973)、[Lu 等，2026](https://aclanthology.org/2026.emnlp-main.1885/)）。然而，现有研究大多在单任务设置下评估这一目标，而实际应用中的智能体往往需要同时学习观测格式与决策规则各不相同的多种任务。

![统一观测预测造成的收益反转](../paper/figures/fig_reversal.png)

**图 1**　使用 GRPO 在 ALFWorld 和 WebShop 上进行（a）单任务与（b）多任务训练的验证成功率。GRPO 表示纯策略训练，+WM 在此基础上加入用于世界模型学习的观测预测辅助损失。

下一步观测预测在单任务中的收益能否延续到多任务在线 RL？如图 1 所示，统一观测预测在 ALFWorld 和 WebShop 的单任务训练中均有提升，但在多任务训练中反而同时降低了两个任务的验证成功率——即便已经采用与 EPPO（[Hu 等，2026](https://arxiv.org/abs/2607.07178)）并列为标准平衡策略的 AgentRL 任务优势归一化与等权任务权重（[Zhang 等，2025](https://arxiv.org/abs/2510.04206)）。现有改进手段也存在明显局限：多任务梯度方法（[Liu 等，2021](https://arxiv.org/abs/2110.14048)、[Wu 等，2025](https://arxiv.org/abs/2510.19178)）仅在任务层级起作用，且需要高昂的分任务梯度计算开销；而依赖额外采样、额外生成或外部模型来构造环境动态监督的方法（[Zhang 等，2026b](https://arxiv.org/abs/2510.08558)、[Cai 等，2026](https://aclanthology.org/2026.emnlp-main.599/)）在在线 RL 中开销过高。

对比单任务与多任务训练的梯度诊断，我们将这一下降归因于两个被显著放大的瓶颈。第一，观测预测在多任务训练中引起更剧烈的批次间梯度波动，使参数更新变得不稳定。第二，它加剧了辅助梯度与策略梯度之间的范数失衡，使合并后的预测梯度压倒单个任务的策略更新。降低预测损失的统一权重只能部分缓解这两个问题，带来的收益有限且对权重敏感，权重进一步减小时又会回落至基线附近。由于统一系数对所有 token 一视同仁，它在削弱模板文本监督的同时，也同等削弱了对决策关键线索的监督。

我们的核心观点是：观测监督应当随其与后续决策的相关程度变化，而非保持统一权重。在自回归生成过程中，后续动作对先前观测及其中各 token 的注意力天然分布不均，这无需额外生成即可提供相关性信号。据此，我们提出**后续动作加权观测监督（LAWS）**，一种面向多任务在线 RL 的分层加权方法。LAWS 先用所属任务的平均注意力总量对每条观测进行归一化以消除跨任务尺度偏差，再在每条观测内部门控过滤低于均值的 token。我们进一步证明，这种加权机制保证了两级尺度不变性，并将每条观测的平均门控权重限制在 $1/4$ 以内，从而在单位损失权重下无需额外推理开销即可自动调节辅助梯度尺度。基于 Qwen2.5-1.5B-Instruct，LAWS 将 ALFWorld + WebShop 的验证成功率之和在 GRPO 下从 124.2 提至 157.1、在 GiGPO 下从 129.3 提至 153.1；在 WebShop + Search 上分别从 66.5 提至 74.1 和从 79.9 提至 97.5。

本文的主要贡献总结如下：

- 我们发现统一观测预测能提升单任务 RL，却会损害多任务在线 RL，并将这一反转归因于放大的批次间梯度波动、加剧的辅助-策略梯度范数失衡以及统一加权的局限。
- 我们提出由后续动作注意力驱动、推理零开销的分层加权方法 LAWS，并证明其满足两级尺度不变性以及紧致的单条观测 $1/4$ 平均门控上界。
- 我们在 ALFWorld + WebShop 和 WebShop + Search 上基于 GRPO 和 GiGPO 验证了 LAWS，在缓解两类梯度问题的同时稳定优于纯策略与统一监督基线。

## 2 预备知识

我们考虑在交互式任务集合 $\mathcal D=\{d_1,\ldots,d_K\}$ 上训练共享智能体策略 $\pi_\theta$，每个任务由环境、指令分布和奖励函数定义。下文依次形式化多任务目标、同策略智能体强化学习与世界模型监督。

**多任务学习**

我们在 $\mathcal D$ 上采用标准的等权目标（[Zhang 等，2025](https://arxiv.org/abs/2510.04206)、[Liu 等，2021](https://arxiv.org/abs/2110.14048)）：

$$
\mathcal L_{\mathrm{MT}}(\theta)
=\frac{1}{|\mathcal D|}\sum_{d\in\mathcal D}\mathcal L^d(\theta),
\tag{1}
$$

其中每个任务结合策略损失与权重为 $\lambda$ 的世界模型损失，$\lambda=0$ 时退化为纯策略训练：

$$
\mathcal L^d(\theta)=
\mathcal L^d_{\mathrm{pol}}(\theta)+\lambda\mathcal L^d_{\mathrm{WM}}(\theta).
\tag{2}
$$

**智能体强化学习**

对于任务 $d$，给定第 $t$ 步之前的指令与交互历史 $h_t$，$\pi_\theta$ 采样动作 $u_t\sim\pi_\theta(\cdot\mid h_t)$ 并获得观测 $o_{t+1}$，形成同策略轨迹 $\tau=(h_0,u_0,o_1,\ldots,u_{T-1},o_T)$。轨迹回报 $r(\tau)$ 用于估计每个动作的优势 $A_t$，策略目标为

$$
\mathcal L^d_{\mathrm{pol}}(\theta)=
-\mathbb E_{\tau}
\left[\sum_{t=0}^{T-1} A_t\log\pi_\theta(u_t\mid h_t)\right].
\tag{3}
$$

我们采用在轨迹组内比较回报的组相对策略优化（GRPO，[Shao 等，2024](https://arxiv.org/abs/2402.03300)），以及同时比较到达相似状态步骤的组内组策略优化（GiGPO，[Feng 等，2025](https://arxiv.org/abs/2505.10978)）来优化式（3），实现细节见附录 A。

**世界模型监督**

在相同的同策略轨迹上，$\pi_\theta$ 预测每次动作后环境返回的观测（[Shrivastava 等，2026](https://arxiv.org/abs/2605.24517)、[Lu 等，2026](https://aclanthology.org/2026.emnlp-main.1885/)）。对一次转移 $(h_t,u_t,o_{t+1})$，令 $o=o_{t+1}$ 包含 $n_o$ 个有效目标 token，其第 $i$ 个 token 记为 $o_i$，对应的 token 损失为 $\ell_{oi}=-\log\pi_\theta(o_i\mid h_t,u_t,o_{<i})$。对于包含 $N_d=\sum_{o\in d}n_o$ 个有效目标 token 的任务 $d$ 小批次，若 $N_d=0$ 则统一观测损失 $\mathcal L^d_{\mathrm{WM}}(\theta)=0$，否则为

$$
\mathcal L^d_{\mathrm{WM}}(\theta)=
\frac{1}{N_d}\sum_{o\in d}\sum_{i=1}^{n_o}\ell_{oi}.
\tag{4}
$$

## 3 实证分析

我们基于 Qwen2.5-1.5B-Instruct（[Qwen 等，2025](https://arxiv.org/abs/2412.15115)），在 ALFWorld 和 WebShop 上对比统一观测预测（+WM，$\lambda=1$）与纯策略 GRPO（$\lambda=0$）。分析表明，观测预测能提升单任务性能，却会损害多任务训练。梯度诊断将这一下降归因于多任务训练中被放大的两个问题：更高的批次间梯度波动以及更强的辅助-策略梯度范数失衡。降低统一监督权重 $\lambda$ 能缓解这两个问题，但仅带来有限且对权重敏感的收益。

**从单任务增益到多任务损失**

表 1 与图 1 比较了单任务和多任务训练。在单任务训练中，观测预测同时提高了 ALFWorld 和 WebShop 的验证成功率与平均回合奖励。但在多任务训练中，同一目标使 ALFWorld 的验证成功率下降 19.5 个百分点、WebShop 下降 7.8 个百分点，两项任务的平均回合奖励也均下降。

| 任务 | 成功率（%）：GRPO | 成功率（%）：+WM | 成功率（%）：$\Delta$ | 奖励：GRPO | 奖励：+WM | 奖励：$\Delta$ |
|---|---:|---:|---:|---:|---:|---:|
| *单任务* | | | | | | |
| ALF | 70.0 | 76.8 | $+6.8$ | 4.60 | 4.78 | $+0.18$ |
| Web | 60.6 | 67.2 | $+6.6$ | 3.96 | 4.30 | $+0.34$ |
| *多任务* | | | | | | |
| ALF | 64.8 | 45.3 | $-19.5$ | 4.31 | 3.01 | $-1.30$ |
| Web | 59.4 | 51.6 | $-7.8$ | 4.67 | 4.44 | $-0.23$ |

**表 1**　在 ALFWorld（ALF）和 WebShop（Web）上纯策略 GRPO（$\lambda=0$）与加入观测预测（+WM，$\lambda=1$）的验证成功率（%）和平均回合奖励。在每组指标中，$\Delta$ 表示从 GRPO 到 +WM 的变化（成功率以百分点计，奖励以绝对差值计）。

**更高的批次间梯度波动**

我们首先在每个检查点固定 $\theta$，计算小批次梯度 $g_b$ 的协方差迹来衡量批次间梯度波动：

$$
V=\mathbb E_b\|g_b\|_2^2-
\left\|\mathbb E_b g_b\right\|_2^2.
\tag{5}
$$

表 2 报告了各检查点上的中位数估计（测量细节见附录 A）。在多任务训练中，加入观测预测（+WM）使完整梯度的协方差迹从 0.555 升至 0.833（相对 GRPO 增加 $+0.278$），而仅计策略分量时仍低于 GRPO，说明额外波动来自预测项。相比之下，单任务训练的增幅小得多（ALFWorld 为 $+0.068$，WebShop 为 $+0.071$），且最终数值也更低。因此，观测预测在多任务训练中引起更剧烈的梯度波动，使优化过程更不稳定。

| 任务 | GRPO：策略 | +WM：策略 | +WM：策略+WM | +WM（$\lambda=0.2$）：策略+WM |
|---|---:|---:|---:|---:|
| *单任务* | | | | |
| ALF | 0.682 | 0.475 | 0.750 | — |
| Web | 0.719 | 0.660 | 0.790 | — |
| *多任务* | | | | |
| ALF + Web | 0.555 | 0.504 | 0.833 | 0.670 |

**表 2**　ALFWorld（ALF）和 WebShop（Web）上梯度协方差迹 $V$ 的中位数估计。*策略*仅衡量策略梯度，*策略+WM*衡量完整训练目标的梯度。

**更强的辅助-策略梯度范数失衡**

梯度尺度失衡会让某一目标主导共享参数的更新（[Chen 等，2018](https://proceedings.mlr.press/v80/chen18a.html)）。对任务 $d\in\mathcal D$，令 $p_d=\nabla_\theta\mathcal L^d_{\mathrm{pol}}(\theta)$ 和 $m_d=\nabla_\theta(\lambda\mathcal L^d_{\mathrm{WM}}(\theta))$ 分别表示其策略梯度和加权预测梯度。在式（1）下，我们在满足 $\|p_d\|_2>0$ 的批次上比较合并后的预测梯度与任务 $d$ 的策略贡献：

$$
R_d=\frac{\left\|\frac{1}{|\mathcal D|}\sum_{j\in\mathcal D} m_j\right\|_2}
{\left\|\frac{1}{|\mathcal D|}p_d\right\|_2}
=\frac{\left\|\sum_{j\in\mathcal D} m_j\right\|_2}{\|p_d\|_2}.
\tag{6}
$$

如表 3 所示（细节见附录 A），在 +WM（$\lambda=1$）下，从单任务转为多任务训练后，ALFWorld 的范数比中位数从 2.24 升至 3.27（99.6% 的批次满足 $R>1$）。在 WebShop 上，单任务训练中辅助梯度与策略梯度范数相近（$R=1.05$），但在多任务训练中，合并后的预测梯度达到其策略贡献的 1.82 倍（76.8% 的批次满足 $R>1$）。可见，多任务训练中观测预测对各任务策略更新的主导作用明显更强。

| 方法 | ALFWorld $R$ | ALFWorld $R>1$ | WebShop $R$ | WebShop $R>1$ |
|---|---:|---:|---:|---:|
| *单任务* | | | | |
| +WM | 2.24 | 92.6% | 1.05 | 53.8% |
| *多任务* | | | | |
| +WM | 3.27 | 99.6% | 1.82 | 76.8% |
| +WM（$\lambda=0.2$） | 0.83 | 37.3% | 0.44 | 21.8% |

**表 3**　ALFWorld 和 WebShop 上的梯度范数比中位数 $R$（式（6））及满足 $R>1$ 的有效批次比例。

**统一监督加权的局限**

缓解上述问题的一种朴素做法是降低式（2）中的统一权重 $\lambda$。我们在 ALFWorld 和 WebShop 上评估九档 $\lambda$，并以两项验证成功率之和为指标（图 2），结果呈现非单调趋势：大权重（$\lambda\ge 0.4$）低于未舍入的 GRPO 基线（124.21，在 $\lambda=0.5$ 处降至最低 76.55），中等权重（$\lambda\in\{0.2,0.3\}$）高于基线，小权重（$\lambda\le 0.1$）则保持在基线附近。在最优权重（$\lambda=0.2$）处，成功率之和达到 139.05，在 ALFWorld（71.87%）和 WebShop（67.18%）上分别比 GRPO 高 7.03 和 7.81 个百分点。与 $\lambda=1$ 相比，这一设置将完整梯度的协方差迹 $V$ 降至 0.670（表 2），并使两项任务的范数比中位数均降至 1 以下（ALFWorld 为 0.83，WebShop 为 0.44，见表 3）。这些结果表明，适度降低 $\lambda$ 可以缓解两类梯度问题，但收益有限且对权重取值敏感。因为统一系数对所有观测 token 同等缩放，它在削弱无关文本监督的同时也同等削弱了与决策相关内容的监督。因此，有效的多任务世界模型监督既需要将辅助梯度尺度控制在有界范围内，又需要按与后续决策的相关性分配监督，而不是统一缩放。

![不同统一监督权重下 ALFWorld 和 WebShop 的验证成功率之和](../paper/figures/fig_sweep.png)

**图 2**　九档统一权重 $\lambda$ 下 ALFWorld 和 WebShop 的验证成功率之和。虚线标出 GRPO 基线（124.21），峰值出现在 $\lambda=0.2$（139.05），最低点出现在 $\lambda=0.5$（76.55）。

## 4 方法

![后续动作加权观测监督（LAWS）方法示意图](../paper/figures/fig_method_v6.png)

**图 3**　后续动作加权观测监督（LAWS）示意图。（a）后续动作 $u_{t+1}, u_{t+2}, \ldots$ 关注观测 $o_{t+1}$ 中的 token，并汇总得到 token 注意力 $a_{oi}$。（b）分层加权先用同任务均值 $\overline{M}_d$（青绿虚线）归一化观测注意力总量 $M_o$ 得到 $b_o$，再对高于观测均值 $\bar{a}_o$（玫瑰红虚线）的 token 进行门控得到 $s_{oi}$。（c）经 stop-gradient 处理的权重 $b_o s_{oi}$ 缩放 $\mathcal{L}_{\mathrm{WM}}$，与策略损失 $\mathcal{L}_{\mathrm{pol}}$ 跨任务共同更新共享策略 $\pi_\theta$。

为克服第 3 节指出的梯度瓶颈与统一加权局限，观测监督应当在无需额外生成的前提下体现其对未来决策的相关性。我们提出**后续动作加权观测监督（LAWS）**（如图 3 所示），将后续动作的跨轮注意力转化为面向多任务在线 RL 的结构化 token 权重。下文首先将后续动作注意力汇总为在线 token 相关性分数，接着将权重分解为按任务归一化的观测级加权与凹形 token 级选择性门控，然后将经 stop-gradient 处理的权重嵌入多任务目标并保持推理完全纯策略化，最后建立 LAWS 在权重约束与梯度控制方面的理论性质。

### 4.1 后续动作注意力聚合

令 $L$ 表示动作窗口长度。对于包含 $T$ 个动作的轨迹，针对观测 $o=o_{t+1}$，我们考察窗口 $\mathcal W_o(L)=\{r\in\mathbb Z : t<r\leq\min(t+L,T-1)\}$ 内的后续动作，并令 $\mathcal R_o\subseteq\mathcal W_o(L)$ 为上下文中包含 $o$ 的动作子集（对齐细节见附录 A）。对每个 $r\in\mathcal R_o$，令 $Q_r$ 为其动作 token 位置集合，$k_r(o,i)$ 为观测 $o$ 第 $i$ 个 token 的键位置，$A^{r,l,h}_{q,k}$ 为第 $l$ 层第 $h$ 个注意力头中从查询 $q$ 到键 $k$ 的因果注意力权重。当 $\mathcal R_o$ 非空时，我们在选定层集合 $\mathcal S$、全部 $H$ 个注意力头以及查询 $Q_r$ 上取平均，再对 $\mathcal R_o$ 中的动作求平均：

$$
\begin{gathered}
a_{oi}^{r} =
\frac{1}{|\mathcal S|\,H\,|Q_r|}
\sum_{l\in\mathcal S}\sum_{h=1}^{H}
\sum_{q\in Q_r}A^{r,l,h}_{q,k_r(o,i)}, \\
a_{oi} = \frac{1}{|\mathcal R_o|}
\sum_{r\in\mathcal R_o}a_{oi}^{r}.
\end{gathered}
\tag{7}
$$

由于每个注意力分布都在全部因果可见 token 上归一化，而不仅仅在 $o$ 内部归一化，总注意力质量 $M_o=\sum_{i=1}^{n_o} a_{oi}\in[0,1]$ 能够反映后续动作在整个上下文中对 $o$ 的依赖程度，且可直接从选定的 Transformer 层中提取，无需额外环境交互。对于 $\mathcal R_o=\emptyset$ 的观测（包括轨迹末尾观测），其权重为零。

### 4.2 分层权重分解

多任务监督同时面临两种正交的异质性：跨任务在观测相关性与注意力尺度上的差异，以及单条观测内部的 token 稀疏性。LAWS 将每个 token 的权重分解为 $w_{oi}=b_o s_{oi}$。

**观测级相对加权**

对任务 $d$ 的一个小批次，令 $D_d$ 表示满足 $\mathcal R_o\neq\emptyset$ 的观测集合，令 $\overline M_d=\frac{1}{|D_d|}\sum_{o\in D_d} M_o$ 表示它们的平均注意力质量。我们为每条观测分配相对权重：

$$
b_o =
\begin{cases}
M_o/\overline M_d, & o\in D_d,\ \overline M_d>0,\\
0, & \text{其他情况}.
\end{cases}
\tag{8}
$$

注意力高于平均值的观测获得大于 1 的权重，同时在任务层级强制满足约束 $\frac{1}{|D_d|}\sum_{o\in D_d} b_o=1$，避免跨任务的观测长度或注意力尺度差异扭曲更新。

**Token 级选择性门控**

即便一条观测与决策高度相关，其中也常混杂模板文本。在包含 $n_o$ 个有效 token、平均注意力为 $\bar a_o=M_o/n_o$ 的观测 $o$ 内，我们按每个 token 超出均值的注意力占比对其进行门控：

$$
s_{oi} =
\begin{cases}
1-\bar a_o/a_{oi}, & a_{oi}>\bar a_o,\\
0, & \text{其他情况}.
\end{cases}
\tag{9}
$$

用相对注意力 $z_{oi}=a_{oi}/\bar a_o$ 表示时，该门控相当于施加凹形饱和映射 $\phi(z)=\max(0, 1-1/z)\in[0,1)$。满足 $z_{oi}\le 1$ 的 token 被置零屏蔽；而当 $z_{oi}>1$ 时，有 $\phi'(z)=z^{-2}>0$ 且 $\phi''(z)=-2z^{-3}<0$，因而 $s_{oi}$ 随相对注意力平滑趋近于 $1$、边际增益递减，有效抑制注意力汇聚（attention-sink）离群点。按构造，$b_o$ 对任务级正尺度缩放 $a_{oi}\mapsto c_d a_{oi}$ 不变，而 $s_{oi}$ 对观测级正尺度缩放 $a_{oi}\mapsto c_o a_{oi}$ 不变，从而隔离跨任务和跨观测的尺度偏移（证明见附录 B）。

### 4.3 加权目标与推理

我们用 $b_o s_{oi}$ 替代式（4）中的统一权重。对于包含 $N_d$ 个有效目标 token 的任务 $d$ 小批次，若 $N_d=0$ 则 $\mathcal L^d_{\mathrm{WM}}=0$，否则为

$$
\mathcal L^d_{\mathrm{WM}} =
\frac{1}{N_d}\sum_{o\in d}\sum_{i=1}^{n_o}
\operatorname{stopgrad}(b_o s_{oi})\,\ell_{oi},
\tag{10}
$$

其中 $\operatorname{stopgrad}$ 在反向传播时将 $b_o s_{oi}$ 视为常数。截断梯度确保 $\nabla_\theta\mathcal L^d_{\mathrm{WM}}(\theta)$ 是激活 token 梯度的精确非负组合，并防止模型通过压低注意力走捷径（attention-collapse shortcuts）。在分母中保留全部 $N_d$ 个有效目标 token 会将门控稀疏性自然转化为自动损失缩放，使我们可以直接以 $\lambda=1$ 将式（10）代入式（2），并按式（1）更新 $\pi_\theta$。

**纯策略推理**

LAWS 仅在训练阶段运行。测试时，$\pi_\theta$ 直接根据 $h_t$ 生成动作 $u_t$，无需观测预测、注意力提取或任何额外推理开销。

### 4.4 LAWS 的理论性质

对每条包含 $n_o\ge 1$ 个 token 的观测 $o$，定义激活 token 比例 $\eta_o=|\{i:a_{oi}>\bar a_o\}|/n_o$ 与平均门控值 $\bar s_o=\frac{1}{n_o}\sum_{i=1}^{n_o}s_{oi}$，并定义任务平均有效权重 $\bar w_d=\frac{1}{N_d}\sum_{o\in d}\sum_{i=1}^{n_o}b_o s_{oi}$。在 $D_d$ 上，令 $\alpha_d=\frac{1}{N_d}\sum_{o\in D_d}n_o$，$\bar n_d=\frac{1}{|D_d|}\sum_{o\in D_d}n_o$，以及经验协方差 $\operatorname{Cov}_{D_d}(n_o,b_o)=\frac{1}{|D_d|}\sum_{o\in D_d}(n_o-\bar n_d)(b_o-1)$。

> **定理 1（自界加权与梯度控制）**　在式（8）–（10）、固定参数 $\theta$ 且 $\lambda=1$ 的条件下，若 $D_d$ 非空且 $\overline M_d>0, N_d>0$，则：
>
> **(i) 单观测门控界。** 每条满足 $n_o\ge 1$ 的观测 $o$ 均满足 $0\le\bar s_o\le\eta_o(1-\eta_o)\le 1/4$；其中 $\bar s_o=0$ 当且仅当 $o$ 内注意力完全均匀，且当 $n_o$ 为偶数时上界 $\bar s_o=1/4$ 可达到。
>
> **(ii) 任务监督预算界。** 任务平均有效权重 $\bar w_d$ 满足
>
> $$
> \bar w_d \le \frac{\alpha_d}{4}\left(1+\frac{\operatorname{Cov}_{D_d}(n_o,b_o)}{\bar n_d}\right),
> $$
>
> 特别地，只要 $\operatorname{Cov}_{D_d}(n_o,b_o)\le 0$，就有 $\bar w_d\le\alpha_d/4\le 1/4$。
>
> **(iii) 未裁剪梯度控制。** 若对每个任务 $j\in\mathcal D$，所有激活 token（$w_{oi}>0$）满足 $\|\nabla_\theta\ell_{oi}(\theta)\|_2\le G_j$，记 $p_b=\frac{1}{|\mathcal D|}\sum_j p_{b,j}$、$m_b=\frac{1}{|\mathcal D|}\sum_j m_{b,j}$、$g_b=p_b+m_b$ 以及 $V(X)=\mathbb E_b\|X\|_2^2-\|\mathbb E_b X\|_2^2$，则对任意满足 $\|p_d\|_2>0$ 的批次有
>
> $$
> \begin{gathered}
> R_d \le \frac{1}{\|p_d\|_2}\sum_{j\in\mathcal D}\bar w_j G_j, \\
> \sqrt{V(g_b)}-\sqrt{V(p_b)} \le \sqrt{\mathbb E_b[\|m_b\|_2^2]},
> \end{gathered}
> $$
>
> 且对每个批次 $b$ 均有 $\|m_b\|_2\le\frac{1}{|\mathcal D|}\sum_{j\in\mathcal D}\bar w_{b,j}G_{b,j}$，其中 $\bar w_{b,j}$ 和 $G_{b,j}$ 分别表示批次 $b$ 上 $\bar w_j$ 和 $G_j$ 的取值。

定理 1 的完整证明见附录 B，其三部分从理论上解释了 LAWS 的有效机制。由（i）可知，包络 $\eta_o(1-\eta_o)$ 会抑制注意力均匀、缺乏信息量的观测（$\eta_o=0$），并将监督预算集中到高注意力观测（$b_o>1$）和关键 token（$s_{oi}\to 1$）上；这既解释了为何 LAWS 在 GRPO 下比调优后的 $\lambda=0.2$ 仍高出 18.05 个百分点，也解释了为何第 5.4 节中的全局阈值变体会因破坏观测级不变性与 $1/4$ 上界而明显掉点。由（ii）可知，与统一监督（$\bar w_d=1$）不同，当 $\operatorname{Cov}_{D_d}(n_o,b_o)\le 0$ 时，LAWS 无需调节 $\lambda$ 即可自动将 $\bar w_d$ 收缩至 $1/4$ 以下，这与实测平均权重落在 $[0.104,0.162]$（附录 C 表 10）以及图 2 中的 $\lambda\approx 0.2$ 区间高度一致。由（iii）可知，这一收缩在裁剪前同时压低了 $R_d$ 与 $\sqrt{V(g_b)}-\sqrt{V(p_b)}$，与表 6 的实证结果吻合。定理 1 并非声称 RL 收敛性，而是阐明了 LAWS 如何在聚焦关键监督的同时稳定优化更新。

## 5 实验

我们在两组多任务组合（ALFWorld + WebShop 与 WebShop + Search）上，使用 GRPO 和 GiGPO 评估 LAWS。下文依次介绍实验设置、验证结果、梯度诊断、组件消融与训练开销。在两组任务对和两种优化器上，LAWS 均优于纯策略和统一监督基线，并有效缓解了第 3 节指出的两类梯度问题。

### 5.1 实验设置

**基准环境**

我们在三个基准上进行评估：面向具身家庭任务的 ALFWorld（[Shridhar 等，2021](https://openreview.net/forum?id=Lk-wQa13Uk)）、面向在线购物的 WebShop（[Yao 等，2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/82ad15fcefa0143896582a7f53cf851c-Abstract-Conference.html)），以及涵盖七个域内与域外检索增强问答（QA）数据集的 Search（[Jin 等，2025](https://arxiv.org/abs/2503.09516)），详见附录 A。

**基线方法**

在 ALFWorld 和 WebShop 上，我们报告 GPT-4o、Gemini-2.5-Pro 以及 Qwen2.5-1.5B（包括直接提示、ReAct（[Yao 等，2023](https://openreview.net/forum?id=WE_vluYUL-X)）与 Reflexion（[Shinn 等，2023](https://arxiv.org/abs/2303.11366)））的提示基线作为参考。在基于 GRPO（[Shao 等，2024](https://arxiv.org/abs/2402.03300)）和 GiGPO（[Feng 等，2025](https://arxiv.org/abs/2505.10978)）的多任务 RL 中，我们将 LAWS 与**纯策略训练**以及**世界模型监督（+WM）**进行对比，后者参照 [Shrivastava 等（2026）](https://arxiv.org/abs/2605.24517) 和 [Li 等（2026a）](https://arxiv.org/abs/2607.27973) 加入式（4）中的统一观测预测损失。

**实现细节**

所有 RL 实验均从 Qwen2.5-1.5B-Instruct（[Qwen 等，2025](https://arxiv.org/abs/2412.15115)）初始化，在两组任务对上均训练 320 步，上下文中保留三轮历史交互（$L=3$）。我们报告各任务的验证成功率及其总和，完整细节见附录 A。

### 5.2 主实验结果

| 方法 | Pick | Look | Clean | Heat | Cool | Pick2 | ALFWorld 全部 | WebShop 得分 | WebShop 成功率 | 总和 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **提示基线** | | | | | | | | | | |
| GPT-4o | 75.3 | 60.8 | 31.2 | 56.7 | 21.6 | 49.8 | 48.0 | 31.8 | 23.7 | 71.7 |
| Gemini-2.5-Pro | 92.8 | 63.3 | 62.1 | 69.0 | 26.6 | 58.7 | 60.3 | 42.5 | 35.9 | 96.2 |
| Qwen2.5-1.5B | 5.9 | 5.5 | 3.3 | 9.7 | 4.2 | 0.0 | 4.1 | 23.1 | 5.2 | 9.3 |
| + ReAct | 17.4 | 20.5 | 15.7 | 6.2 | 7.7 | 2.0 | 12.8 | 40.1 | 11.3 | 24.1 |
| + Reflexion | 35.3 | 22.2 | 21.7 | 13.6 | 19.4 | 3.7 | 21.8 | 55.8 | 21.9 | 43.7 |
| **多任务强化学习（Qwen2.5-1.5B-Instruct）** | | | | | | | | | | |
| GRPO | 79.4 | 23.5 | 77.3 | **91.7** | 69.2 | 35.3 | 64.8 | 70.0 | 59.4 | 124.2 |
| + WM | 66.7 | 46.2 | 53.3 | 35.7 | 27.8 | 20.0 | 45.3 | 71.9 | 51.6 | 96.9 |
| + **LAWS** | **93.9** | **75.0** | **86.4** | 58.3 | **80.8** | **73.7** | **81.3** | **86.3** | **75.8** | **157.1** |
| GiGPO | 81.8 | 62.5 | 77.3 | 66.7 | 53.8 | 63.2 | 68.8 | 72.3 | 60.5 | 129.3 |
| + WM | 81.1 | 66.7 | 59.1 | 72.7 | 55.6 | 28.6 | 60.2 | 78.2 | 54.3 | 114.5 |
| + **LAWS** | **97.0** | **69.2** | **86.7** | **85.7** | **77.8** | **85.0** | **85.9** | **79.6** | **67.2** | **153.1** |

**表 4**　ALFWorld + WebShop 的验证结果。总和为 ALFWorld 全部与 WebShop 成功率之和。粗体表示每种算法内每列的最佳结果。

**ALFWorld + WebShop**

如表 4 所示，LAWS 在 GRPO 和 GiGPO 下均优于纯策略训练与 +WM，并显著超越全部提示基线。与第 3 节一致，+WM 同样损害 GiGPO，使 ALFWorld 从 68.8% 降至 60.2%，WebShop 从 60.5% 降至 54.3%。相比之下，LAWS 将 GRPO 在 ALFWorld 上的成功率从 64.8% 提至 81.3%（$+16.5$），WebShop 从 59.4% 提至 75.8%（$+16.4$），总和从 124.2 升至 157.1；在 GiGPO 下将 ALFWorld 提至 85.9%（$+17.1$），WebShop 提至 67.2%（$+6.7$），总和达到 153.1。即便与最优调参后的统一权重（$\lambda=0.2$，图 2 中总和为 139.05）相比，LAWS 仍在 GRPO 下将总和再提高 18.05 个百分点。从子任务看，LAWS 在 GRPO 下提升了六个 ALFWorld 类别中的五个，在 GiGPO 下提升了全部六个类别，并将 GRPO 下 Heat 类别的局部下降转化为 GiGPO 下 $+19.0$ 个百分点的提升。

| 方法 | NQ† | TriviaQA | PopQA | HotpotQA† | 2Wiki | MuSiQue | Bamboogle | Search 全部 | WebShop 得分 | WebShop 成功率 | 总和 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GRPO | **16.8** | 33.4 | 14.1 | 16.4 | 22.9 | 2.7 | 8.0 | 20.4 | 71.4 | 46.1 | 66.5 |
| + WM | **16.8** | 34.9 | 14.2 | **16.7** | **23.7** | **3.7** | 10.4 | **21.1** | 65.0 | 32.8 | 53.9 |
| + **LAWS** | 16.3 | **35.6** | **14.5** | **16.7** | 22.5 | 3.3 | **12.0** | 21.0 | **80.0** | **53.1** | **74.1** |
| GiGPO | 35.0 | 53.2 | **41.2** | 25.4 | 21.7 | 5.1 | 14.4 | 34.6 | 70.5 | 45.3 | 79.9 |
| + WM | 35.4 | 51.2 | 40.7 | 23.2 | **24.9** | 4.7 | 9.6 | 34.5 | 0.0 | 0.0 | 34.5 |
| + **LAWS** | **39.3** | **55.1** | 41.0 | **26.0** | 23.1 | **6.2** | **16.0** | **35.8** | **81.2** | **61.7** | **97.5** |

**表 5**　WebShop + Search 的验证结果（† 表示域内问答数据集）。总和为 Search 全部与 WebShop 成功率之和。粗体表示每种算法内每列的最佳结果。

**WebShop + Search**

在 WebShop 和 Search 上（表 5），+WM 在 GRPO 下将总和从 66.5 降至 53.9（以 Search 仅提高 0.7 个百分点为代价换取 WebShop 暴跌 13.3 个百分点），在 GiGPO 下更导致 WebShop 成功率坍塌至 0.0%（总和 34.5 对比 79.9）。LAWS 避免了这种跨任务退化，并在两个任务上同时取得提升。在 GRPO 下，LAWS 将 WebShop 从 46.1% 提至 53.1%（$+7.0$），Search 从 20.4% 提至 21.0%（$+0.6$），总和达到 74.1。在 GiGPO 下，LAWS 将 WebShop 从 45.3% 提至 61.7%（$+16.4$），Search 从 34.6% 提至 35.8%（$+1.2$），总和达到 97.5，且在域内与域外多跳问答上均实现提升。

### 5.3 梯度分析

| 方法 | $V$ | $R_1$ | $R_2$ |
|---|---:|---:|---:|
| *ALFWorld（$R_1$）+ WebShop（$R_2$）* | | | |
| GRPO + WM | 0.833 | 3.27 | 1.82 |
| GRPO + **LAWS** | 0.691 | 0.96 | 0.65 |
| GiGPO + WM | 0.871 | 0.97 | 10.41 |
| GiGPO + **LAWS** | 0.850 | 0.18 | 0.15 |
| *WebShop（$R_1$）+ Search（$R_2$）* | | | |
| GRPO + WM | 0.837 | 1.02 | 1.15 |
| GRPO + **LAWS** | 0.796 | 0.46 | 0.78 |
| GiGPO + WM | 0.889 | 5.23 | 3.60 |
| GiGPO + **LAWS** | 0.802 | 0.13 | 2.43 |

**表 6**　多任务训练下的梯度协方差迹中位数 $V$（式（5））与梯度范数比中位数 $R_1, R_2$（式（6））。

表 6 表明，在两组任务对和两种优化器下，LAWS 相比 +WM 均降低了 $V$ 和 $R_d$，与定理 1 的结论一致。在 GRPO 下，LAWS 将 ALFWorld + WebShop 的 $V$ 从 0.833 降至 0.691、将 WebShop + Search 的 $V$ 从 0.837 降至 0.796，并将全部范数比降至 1 以下。在 GiGPO 下，LAWS 同样适度降低了 $V$ 并大幅缓解了严重失衡：将 WebShop 范数比在 ALFWorld + WebShop 上从 10.41 降至 0.15、在 WebShop + Search 上从 5.23 降至 0.13，同时将 Search 从 3.60 明显压低至 2.43，从而避免了 WebShop 的性能坍塌。

### 5.4 消融实验

我们在 ALFWorld + WebShop 的 GRPO 设置下对 LAWS 进行组件消融（表 7，细节见附录 C）。对 $o\in D_d$，**仅观测级加权**（Observation-only）去掉 $s_{oi}$，将 $\max(b_o - 1, 0)$ 均匀应用到观测 $o$ 的所有有效 token；**仅 token 级加权**（Token-only）保留 $s_{oi}$ 并设 $b_o=1$；**全局观测 token 加权**（Global-obs. token）设 $b_o=1$，并将式（9）中的 $\bar a_o$ 替换为 $\bar a_o$ 的任务小批次均值。

| 变体（GRPO） | ALF | Web | 总和 | $\Delta$ |
|---|---:|---:|---:|---:|
| **LAWS** | **81.3** | **75.8** | **157.1** | — |
| 仅观测级加权 | **81.3** | 69.9 | 151.2 | $-5.9$ |
| 仅 token 级加权 | 72.7 | 61.7 | 134.4 | $-22.7$ |
| 全局观测 token 加权 | 74.2 | 59.0 | 133.2 | $-23.9$ |

**表 7**　GRPO 在 ALFWorld（ALF）+ WebShop（Web）上的消融实验，报告验证成功率（%）、总和以及相对 LAWS 的总和变化（$\Delta$）。粗体表示每列最佳结果。

三个变体均不如完整的 LAWS。去掉 token 门控（仅观测级加权）在 ALFWorld 上与 LAWS 持平（81.3%），但在 WebShop 上下降 5.9 个百分点（$\Delta=-5.9$），反映出 WebShop 观测中存在大量模板文本。去掉观测级加权（仅 token 级加权）导致大得多的跌幅（$\Delta=-22.7$），说明观测级加权贡献了主要收益。用全局阈值替代 $\bar a_o$（全局观测 token 加权）造成最大跌幅（$\Delta=-23.9$），这与定理 1 一致，因为全局阈值破坏了观测级尺度不变性与 $1/4$ 上界。

### 5.5 训练开销

| 方法 | 单步耗时（秒） | $\Delta$ | 峰值显存（GiB） | $\Delta$ |
|---|---:|---:|---:|---:|
| GRPO | 378.00 | — | 93.47 | — |
| + WM | 402.83 | $+6.6\%$ | 93.76 | $+0.3\%$ |
| + **LAWS** | 424.33 | $+12.3\%$ | 94.37 | $+1.0\%$ |
| GiGPO | 379.93 | — | 92.73 | — |
| + WM | 400.56 | $+5.4\%$ | 92.95 | $+0.2\%$ |
| + **LAWS** | 420.47 | $+10.7\%$ | 94.25 | $+1.6\%$ |

**表 8**　ALFWorld + WebShop 上 320 步训练的平均单步耗时与单卡峰值显存。$\Delta$ 表示同一算法内相对纯策略训练的相对变化。

表 8 报告了 ALFWorld + WebShop 上的单步耗时与峰值显存（详见附录 C）。相对纯策略训练，LAWS 在 GRPO 和 GiGPO 下分别增加 12.3% 和 10.7% 的单步耗时以及 1.0% 和 1.6% 的显存占用；相对 +WM 则仅增加 5.3% 和 5.0% 的耗时以及 0.7% 和 1.4% 的显存，以较小的训练开销获得了显著的性能增益。

## 6 相关工作

**面向智能体的多任务学习**

RL 已广泛用于多轮语言智能体的后训练（[Nakano 等，2022](https://arxiv.org/abs/2112.09332)、[Jin 等，2025](https://arxiv.org/abs/2503.09516)、[Shao 等，2024](https://arxiv.org/abs/2402.03300)、[Feng 等，2025](https://arxiv.org/abs/2505.10978)），近期研究致力于在跨任务场景中平衡多任务训练（[Zhang 等，2025](https://arxiv.org/abs/2510.04206)、[Hu 等，2026](https://arxiv.org/abs/2607.07178)）。在多任务学习中，梯度尺度失衡（[Chen 等，2018](https://proceedings.mlr.press/v80/chen18a.html)、[Wu 等，2025](https://arxiv.org/abs/2510.19178)）与更新冲突（[Yu 等，2020](https://proceedings.neurips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf)、[Liu 等，2021](https://arxiv.org/abs/2110.14048)）催生了任务级梯度调整方法，但这类方法需要高昂的分任务梯度计算开销。我们表明，即使采用按任务优势归一化，统一观测预测仍会引发更高的批次间梯度波动与辅助-策略梯度范数失衡，而 LAWS 无需梯度投影，仅通过任务归一化与 token 门控即可有效缓解。

**结合世界模型的智能体训练**

世界模型能帮助智能体预判动作后果。一类研究构建学习或合成的世界模型用于规划与模拟（[Chae 等，2025](https://arxiv.org/abs/2410.13232)、[Li 等，2026b](https://aclanthology.org/2026.findings-emnlp.2401/)、Hamidi 等，2026、[Liu 等，2026b](https://aclanthology.org/2026.emnlp-main.1198/)、[Zhang 等，2026c](https://aclanthology.org/2026.findings-emnlp.2221/)、[Wang 等，2026a](https://arxiv.org/abs/2602.10090)、Yu 等，2026b、[Huang 等，2026](https://aclanthology.org/2026.emnlp-main.233/)、[Liu 等，2026a](https://aclanthology.org/2026.emnlp-main.1200/)）。另一类研究将环境动态作为训练监督，通过早期交互（[Zhang 等，2026b](https://arxiv.org/abs/2510.08558)）、语义反馈（[Yu 等，2026a](https://arxiv.org/abs/2602.05842)）、状态转移推理（[Wang 等，2025](https://arxiv.org/abs/2510.16907)）、SFT 观测监督（[Zhang 等，2026a](https://arxiv.org/abs/2609.20715)）或校准自蒸馏（[Yang 等，2026](https://arxiv.org/abs/2608.04788)）实现。与本文最密切相关的在线 RL 方法将策略优化与观测预测相结合（[Shrivastava 等，2026](https://arxiv.org/abs/2605.24517)、[Li 等，2026a](https://arxiv.org/abs/2607.27973)、[Wang 等，2026b](https://arxiv.org/abs/2606.17680)）或对世界模型目标进行加权（[Lu 等，2026](https://aclanthology.org/2026.emnlp-main.1885/)、[Cai 等，2026](https://aclanthology.org/2026.emnlp-main.599/)、[Ran 等，2026](https://arxiv.org/abs/2610.19642)、[Sun 等，2026](https://arxiv.org/abs/2609.28416)）。不同于聚焦单任务或依赖额外生成的先前工作，本文面向多任务 RL，借助后续动作注意力构建尺度不变且有界的世界模型监督。

## 7 结论

本文表明，统一观测预测虽然能提升 ALFWorld 和 WebShop 的单任务训练，却会通过更高的批次间梯度波动与辅助-策略梯度范数失衡损害多任务在线 RL，而降低统一权重仅能带来有限且对权重敏感的收益。为在零推理开销下解决这些问题，我们提出后续动作加权观测监督（LAWS），利用后续动作注意力按任务归一化观测并在观测内门控 token。我们证明，这一分层结构保证了两级尺度不变性，并将每条观测的平均门控权重限定在 $1/4$ 以内，无需调参即可自动调节辅助梯度尺度。在 GRPO 和 GiGPO 下，LAWS 均缓解了两类梯度问题并优于纯策略与统一基线。总体而言，有效的多任务世界模型监督应当将有界更新聚焦于与决策相关的内容，而非采用统一缩放。

## 8 局限性

本文评估仅考察单一模型规模（Qwen2.5-1.5B-Instruct），且聚焦于双任务组合；将 LAWS 扩展到更大骨干模型或更多并行任务仍留待未来工作。由于不同环境在回合长度、批次大小和观测长度上存在差异，相同的训练步数并不意味着各任务获得等量的训练数据。在方法层面，后续动作注意力只是训练期的启发式相关性信号而非严格的因果归因，且轨迹末尾观测因缺乏后续动作而权重为零。此外，我们的理论梯度界适用于未裁剪梯度，并依赖于观测长度与相对注意力质量之间的协方差，而实证梯度波动测量则遵循标准的梯度范数裁剪流程。最后，尽管推理阶段保持纯策略化、无额外开销，跨轮注意力提取仍会带来一定的训练期计算开销。

## 附录 A　实现与测量

### A.1 基准与评估

在 ALFWorld 中，智能体执行一系列家庭操作，如寻找、加热和放置物体。在 WebShop 中，智能体浏览商品、比较属性并购买满足用户要求的商品；除二值成功率外，表 4 还报告给予部分得分的 WebShop 得分。在 Search 中，智能体查询本地 E5 + FAISS 维基百科检索器（每次查询返回前 3 段），在三个单跳数据集——Natural Questions（[Kwiatkowski 等，2019](https://aclanthology.org/Q19-1026/)）、TriviaQA（[Joshi 等，2017](https://aclanthology.org/P17-1147/)）和 PopQA（[Mallen 等，2023](https://aclanthology.org/2023.acl-long.546/)）——以及四个多跳数据集——HotpotQA（[Yang 等，2018](https://aclanthology.org/D18-1259/)）、2WikiMultiHopQA（[Ho 等，2020](https://aclanthology.org/2020.coling-main.580/)）、MuSiQue（[Trivedi 等，2022](https://aclanthology.org/2022.tacl-1.31/)）和 Bamboogle（[Press 等，2023](https://aclanthology.org/2023.findings-emnlp.378/)）——上回答问题。其中 Natural Questions 和 HotpotQA 为域内评测集，其余五个为域外评测集。为计算 Search 总体成功率，我们对问答轨迹去重，并对剩余轨迹等权平均。三个环境的提示词模板见附录 D。

### A.2 策略优化细节

对于由旧策略 $\pi_{\theta_{\mathrm{old}}}$ 生成、长度为 $|u_t|$ 的动作 $u_t$，令 $\rho_{t,j}(\theta)=\pi_\theta(u_{t,j}\mid h_t,u_{t,<j})/\pi_{\theta_{\mathrm{old}}}(u_{t,j}\mid h_t,u_{t,<j})$ 表示 token 级重要性比率。实际实现中，式（3）中的策略目标采用 PPO 风格裁剪、相对参考策略 $\pi_{\mathrm{ref}}$ 的 KL 正则以及熵正则：

$$
\mathcal L^d_{\mathrm{pol}}(\theta) = -\mathbb E_{\tau}\!\Bigg[\sum_{t=0}^{T-1}\sum_{j=1}^{|u_t|}\min\!\Big(\rho_{t,j}A_t,\operatorname{clip}(\rho_{t,j},1{-}\epsilon,1{+}\epsilon)A_t\Big)\Bigg] + \beta_{\mathrm{KL}}\,D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}}) - \beta_{\mathrm{ent}}\,\mathcal H(\pi_\theta).
\tag{11}
$$

在 **GRPO**（[Shao 等，2024](https://arxiv.org/abs/2402.03300)）中，$A_t$ 为同一初始任务采样出的轨迹组内归一化的回合回报。在 **GiGPO**（[Feng 等，2025](https://arxiv.org/abs/2505.10978)）中，$A_t$ 将这一回合级组优势与在到达匹配状态的步骤间计算的步骤级组优势相结合。

### A.3 训练配置与算法流程

表 9 总结了共享及各环境的训练超参数。算法 1 概述了 LAWS 的单步多任务更新流程。

| 超参数 | ALFWorld | WebShop | Search |
|---|---:|---:|---:|
| 基础模型 | Qwen2.5-1.5B-Instruct | Qwen2.5-1.5B-Instruct | Qwen2.5-1.5B-Instruct |
| 训练步数 | 320 | 320 | 320 |
| 学习率 | $10^{-6}$ | $10^{-6}$ | $10^{-6}$ |
| 最大响应长度 | 512 tokens | 512 tokens | 512 tokens |
| KL 系数 $\beta_{\mathrm{KL}}$ | 0.001 | 0.001 | 0.001 |
| 验证温度 | 0.4 | 0.4 | 0.4 |
| LAWS 动作窗口 $L$ | 3 | 3 | 3 |
| 组大小（Group size） | 8 | 8 | 5 |
| 最大环境步数 | 50 | 15 | 4 |
| 策略小批次大小 | 256 | 64 | 512 |

**表 9**　共享与各环境的训练超参数。

**算法 1：基于 LAWS 的多任务训练步骤**
```text
输入：共享策略 pi_theta，任务集合 D，动作窗口 L。
1: for 每个任务 d in D do
2:     在 pi_theta 下采集同策略轨迹 B_d，并计算策略损失 L_pol^d(theta)（式（11））。
3:     for B_d 中的每条观测 o = o_{t+1} do
4:         在有效读取 r in R_o <= W_o(L) 上汇总 token 注意力 a_{oi}（式（7））及总量 M_o = sum_i a_{oi}。
5:         按式（9）计算 token 门控 s_{oi}，当 a_{oi} <= \bar{a}_o 时置 s_{oi} = 0。
6:     end for
7:     在 o in D_d 上计算任务平均总量 \bar{M}_d 与权重 b_o = M_o / \bar{M}_d（式（8））。
8:     计算加权预测损失 L_WM^d(theta) = (1/N_d) sum_{o,i} stopgrad(b_o s_{oi}) l_{oi}（式（10））。
9:     令 L^d(theta) = L_pol^d(theta) + L_WM^d(theta)。
10: end for
11: 通过最小化 L_MT(theta) = (1/|D|) sum_{d in D} L^d(theta)（式（1））更新 theta。
```

### A.4 注意力提取

当动作 $u_r \in \mathcal W_o(L)$ 的上下文中包含观测 $o$ 且与目标观测 token 对齐时，将其计为对 $o$ 的一次有效读取，并通过追踪轮次与 token 位置区分重复字符串。我们在 Transformer 中间三分之一的层上汇总动作 token（不含推理文本）对观测 token 的因果注意力权重，该过程不需要额外的环境调用。

### A.5 梯度分析细节

我们在第 1 步及此后每 10 步记录一次梯度。式（6）中的范数比（表 3 与表 6）在未裁剪梯度上计算，其中 $p_d$ 为策略代理梯度，剔除 $\|p_d\|_2=0$ 的批次，并在有效批次上取中位数。

为计算式（5）中的梯度协方差迹 $V$（表 2 与表 6），我们先将每个小批次梯度裁剪至最大范数为 1（零梯度保持不变），再在每个检查点跨批次直接计算 $V$，并报告各检查点上的中位数。在多任务训练中，我们在裁剪前直接为每对批次计算等权合并梯度 $g_b=\frac{1}{|\mathcal D|}\sum_{d\in\mathcal D} g_{b,d}$。表 2 中，对于 +WM，我们在同一检查点的相同批次上分别评估*策略*与*策略+WM*梯度。其中，*策略*列包含策略代理损失以及 KL 正则和熵正则，而*策略+WM*列额外包含观测预测损失。

## 附录 B　定理 1 的证明

我们先验证第 4.2 节所述的两级尺度不变性，随后逐步证明定理 1 的第（i）–（iii）部分。

**尺度不变性**

考虑任意任务级正缩放因子 $c_d>0$，对所有观测 $o\in d$ 及全部有效 token $i$ 定义缩放后的分数 $\tilde a_{oi}=c_d a_{oi}$。由求和线性性，每条观测的注意力总量缩放为 $\tilde M_o=\sum_{i=1}^{n_o} c_d a_{oi}=c_d M_o$。由于有效读取集合 $D_d=\{o:\mathcal R_o\neq\emptyset\}$ 仅取决于上下文对齐而与注意力幅值无关，任务均值缩放为 $\overline{\tilde M}_d=\frac{1}{|D_d|}\sum_{o\in D_d} c_d M_o=c_d\overline M_d>0$。由式（8），对每个 $o\in D_d$ 均有 $\tilde b_o=\tilde M_o/\overline{\tilde M}_d=(c_d M_o)/(c_d\overline M_d)=b_o$，而对 $o\notin D_d$ 仍保持 $\tilde b_o=0=b_o$。

接下来，固定任意包含 $n_o\ge 1$ 个有效 token 的观测 $o$ 及任意缩放因子 $c_o>0$，令 $\hat a_{oi}=c_o a_{oi}$。观测均值相应缩放为 $\bar{\hat a}_o=\frac{1}{n_o}\sum_{i=1}^{n_o} c_o a_{oi}=c_o\bar a_o$。由于 $c_o>0$ 保持严格序关系，门控条件 $\hat a_{oi}>\bar{\hat a}_o$ 成立当且仅当 $a_{oi}>\bar a_o$。当该条件成立时，有 $a_{oi}>\bar a_o\ge 0$，分母严格为正，且 $c_o$ 在式（9）中消去：

$$
\hat s_{oi}
= 1-\frac{\bar{\hat a}_o}{\hat a_{oi}}
= 1-\frac{c_o\bar a_o}{c_o a_{oi}}
= 1-\frac{\bar a_o}{a_{oi}}
= s_{oi}.
\tag{12}
$$

当 $a_{oi}\le\bar a_o$ 时，等式两边均为零，故对每个 token $i$ 均有 $\hat s_{oi}=s_{oi}$。在整个任务 $d$ 上取 $c_o=c_d$，即证实乘积权重 $w_{oi}=b_o s_{oi}$ 同样对任务级缩放保持不变。

**第（i）部分（单观测门控界）**

固定一条包含 $n_o\ge 1$ 个有效 token 的观测 $o$。由于式（7）对非负因果 softmax 权重求平均，每个 token 均满足 $a_{oi}\ge 0$，因此总量 $M_o=\sum_{i=1}^{n_o}a_{oi}$ 与均值 $\bar a_o=M_o/n_o$ 均非负。定义激活 token 索引集合 $I_o^+=\{i\in\{1,\ldots,n_o\}: a_{oi}>\bar a_o\}$ 及其基数 $k_o=|I_o^+|$，则激活比例为 $\eta_o=k_o/n_o\in[0,1]$。

我们先验证下界 $0\le\bar s_o$ 及其等号成立条件。对每个 $i\notin I_o^+$，式（9）令 $s_{oi}=0$。只要 $I_o^+$ 非空，$\bar a_o$ 必严格为正；否则若 $\bar a_o=0$，结合 $a_{oi}\ge 0$ 会迫使所有 $i$ 满足 $a_{oi}=0=\bar a_o$，从而 $I_o^+=\emptyset$。因此每个 $i\in I_o^+$ 均满足 $a_{oi}>\bar a_o>0$，保证 $0<\bar a_o/a_{oi}<1$，进而 $0<s_{oi}=1-\bar a_o/a_{oi}<1$。对这些非负项求平均即得 $\bar s_o=\frac{1}{n_o}\sum_{i=1}^{n_o}s_{oi}\ge 0$。若 $o$ 内注意力均匀（即对所有 $i$ 有 $a_{oi}=\bar a_o$，包含退化情形 $M_o=0$），则 $I_o^+=\emptyset$，故 $\bar s_o=0$。反之，若 $o$ 内注意力非恒定，由于中心化偏差之和满足 $\sum_{i=1}^{n_o}(a_{oi}-\bar a_o)=M_o-n_o\bar a_o=0$ 且不全为零，必存在至少一个索引 $v\in\{1,\ldots,n_o\}$ 满足 $a_{ov}>\bar a_o>0$。该索引贡献 $s_{ov}=1-\bar a_o/a_{ov}>0$，由其余项的非负性可知 $\bar s_o\ge s_{ov}/n_o>0$。因此，$\bar s_o=0$ 当且仅当 $o$ 内注意力均匀。

接下来证明上界 $\bar s_o\le\eta_o(1-\eta_o)\le 1/4$。在退化情形 $k_o=0$ 下，有 $\eta_o=0$ 且 $\bar s_o=0=\eta_o(1-\eta_o)\le 1/4$，结论显然成立。现设 $k_o\ge 1$。如前所述，$k_o\ge 1$ 推出 $\bar a_o>0$，因此每个 $i\in I_o^+$ 满足 $a_{oi}>\bar a_o>0$，$\sqrt{a_{oi}}$ 与 $1/\sqrt{a_{oi}}$ 均为良定义的正实数。记激活 token 上的注意力总量为 $M_o^+=\sum_{i\in I_o^+}a_{oi}$。由 $a_{oi}\ge 0$ 及 $I_o^+\subseteq\{1,\ldots,n_o\}$，有 $0<M_o^+\le\sum_{i=1}^{n_o}a_{oi}=M_o=n_o\bar a_o$。对 $k_o$ 维正向量 $(\sqrt{a_{oi}})_{i\in I_o^+}$ 与 $(1/\sqrt{a_{oi}})_{i\in I_o^+}$ 应用柯西–施瓦茨不等式，得

$$
\begin{aligned}
k_o^2
&= \left(\sum_{i\in I_o^+}\sqrt{a_{oi}}\,\frac{1}{\sqrt{a_{oi}}}\right)^2 \\
&\le \left(\sum_{i\in I_o^+}a_{oi}\right)\left(\sum_{i\in I_o^+}\frac{1}{a_{oi}}\right)
= M_o^+\sum_{i\in I_o^+}\frac{1}{a_{oi}}.
\end{aligned}
\tag{13}
$$

将式（13）两边同除以 $M_o^+>0$，再利用 $M_o^+\le n_o\bar a_o$ 放大分母，得到倒数和的下界：

$$
\sum_{i\in I_o^+}\frac{1}{a_{oi}}
\ge \frac{k_o^2}{M_o^+}
\ge \frac{k_o^2}{n_o\bar a_o}.
\tag{14}
$$

由于在 $I_o^+$ 之外有 $s_{oi}=0$，可将 $\bar s_o$ 的求和限制到 $I_o^+$ 并拆分为两项。将式（14）两边同乘以负因子 $-\bar a_o/n_o$（不等号反向），代入 $\eta_o=k_o/n_o$ 并配方，即得

$$
\begin{aligned}
\bar s_o
&= \frac{1}{n_o}\sum_{i\in I_o^+}\left(1-\frac{\bar a_o}{a_{oi}}\right)
= \frac{k_o}{n_o}-\frac{\bar a_o}{n_o}\sum_{i\in I_o^+}\frac{1}{a_{oi}} \\
&\le \frac{k_o}{n_o}-\frac{\bar a_o}{n_o}\cdot\frac{k_o^2}{n_o\bar a_o}
= \eta_o-\eta_o^2 \\
&= \eta_o(1-\eta_o)
= \frac{1}{4}-\left(\eta_o-\frac{1}{2}\right)^2
\le \frac{1}{4}.
\end{aligned}
\tag{15}
$$

最后验证当 $n_o=2c$ 为偶数（$c\ge 1$）时上界 $1/4$ 的紧致性：任取 $\bar a_o>0$，令其中 $c$ 个 token 取 $a_{oi}=2\bar a_o$，其余 $c$ 个 token 取 $a_{oi}=0$。它们的算术平均值为 $(c\cdot 2\bar a_o+c\cdot 0)/(2c)=\bar a_o$，故恰好这 $c$ 个非零 token 落入 $I_o^+$，且门控值为 $s_{oi}=1-\bar a_o/(2\bar a_o)=1/2$，其余 $c$ 个 token 的门控值为 $s_{oi}=0$，于是 $\bar s_o=(c\cdot\frac{1}{2}+c\cdot 0)/(2c)=1/4$。

**第（ii）部分（任务监督预算界）**

在前提 $D_d\neq\emptyset$ 与 $\overline M_d=\frac{1}{|D_d|}\sum_{o\in D_d}M_o>0$ 下，式（8）对所有 $o\in D_d$ 赋予 $b_o=M_o/\overline M_d\ge 0$。在 $D_d$ 上求和得 $\sum_{o\in D_d}b_o=\frac{1}{\overline M_d}\sum_{o\in D_d}M_o=|D_d|$，即被读取观测上的平均权重恒为 1：$\frac{1}{|D_d|}\sum_{o\in D_d}b_o=1$。

为将加权 token 总数 $\sum_{o\in D_d}n_o b_o$ 与经验协方差联系起来，展开乘积 $(n_o-\bar n_d)(b_o-1)=n_o b_o-n_o-\bar n_d b_o+\bar n_d$，并应用均值恒等式 $\frac{1}{|D_d|}\sum_{o\in D_d}n_o=\bar n_d$ 与 $\frac{1}{|D_d|}\sum_{o\in D_d}b_o=1$：

$$
\begin{aligned}
\operatorname{Cov}_{D_d}(n_o,b_o)
&= \frac{1}{|D_d|}\sum_{o\in D_d}(n_o b_o-n_o-\bar n_d b_o+\bar n_d) \\
&= \frac{1}{|D_d|}\sum_{o\in D_d}n_o b_o-\bar n_d-\bar n_d\cdot 1+\bar n_d \\
&= \frac{1}{|D_d|}\sum_{o\in D_d}n_o b_o-\bar n_d.
\end{aligned}
\tag{16}
$$

由于 $D_d$ 非空且每条有效观测均有 $n_o\ge 1$，平均长度 $\bar n_d$ 严格为正。移项整理式（16），两边同乘以 $|D_d|$，提取公因子 $\bar n_d$ 并代入 $|D_d|\bar n_d=\sum_{o\in D_d}n_o=\alpha_d N_d$，得

$$
\begin{aligned}
\sum_{o\in D_d}n_o b_o
&= |D_d|\big(\bar n_d+\operatorname{Cov}_{D_d}(n_o,b_o)\big) \\
&= \alpha_d N_d\left(1+\frac{\operatorname{Cov}_{D_d}(n_o,b_o)}{\bar n_d}\right).
\end{aligned}
\tag{17}
$$

现在考察任务平均有效权重 $\bar w_d=\frac{1}{N_d}\sum_{o\in d}\sum_{i=1}^{n_o}b_o s_{oi}$。由式（8），$D_d$ 之外的观测满足 $b_o=0$，自动从求和中消去。对每个 $o\in D_d$，内层求和等于 $\sum_{i=1}^{n_o}s_{oi}=n_o\bar s_o$。因为 $n_o b_o\ge 0$ 且由式（15）有 $\bar s_o\le 1/4$，代入式（17）即得

$$
\begin{aligned}
\bar w_d
&= \frac{1}{N_d}\sum_{o\in D_d}b_o\sum_{i=1}^{n_o}s_{oi}
= \frac{1}{N_d}\sum_{o\in D_d}n_o b_o\bar s_o \\
&\le \frac{1}{4N_d}\sum_{o\in D_d}n_o b_o \\
&= \frac{\alpha_d}{4}\left(1+\frac{\operatorname{Cov}_{D_d}(n_o,b_o)}{\bar n_d}\right).
\end{aligned}
\tag{18}
$$

当 $\operatorname{Cov}_{D_d}(n_o,b_o)\le 0$ 时，式（18）括号内的因子不超过 1。又因为 $D_d$ 是任务 $d$ 中全部观测的子集，token 覆盖率满足 $\alpha_d=\frac{1}{N_d}\sum_{o\in D_d}n_o\in[0,1]$，从而直接得到 $\bar w_d\le\alpha_d/4\le 1/4$。

**第（iii）部分（未裁剪梯度控制）**

我们首先在 $\lambda=1$ 下界定每个任务 $j\in\mathcal D$ 的辅助梯度范数 $\|m_j\|_2$。若某任务 $j$ 在当前批次上有 $N_j=0$ 个有效目标 token，则由式（10）有 $\mathcal L^j_{\mathrm{WM}}(\theta)=0$，故 $m_j=0$ 且 $\|m_j\|_2=0\le\bar w_j G_j$（取 $\bar w_j=0$）平凡成立。现设 $N_j>0$，并记任务 $j$ 的激活 token 集合为 $\mathcal A_j=\{(o,i): o\in j,\ w_{oi}>0\}$。由于式（10）中的 $\operatorname{stopgrad}$ 将每个标量 $w_{oi}=b_o s_{oi}\ge 0$ 视为相对 $\theta$ 的常数，求导仅作用于 $\ell_{oi}(\theta)$，且 $w_{oi}=0$ 的项全部消去：

$$
m_j
= \nabla_\theta\mathcal L^j_{\mathrm{WM}}(\theta)
= \frac{1}{N_j}\sum_{(o,i)\in\mathcal A_j}w_{oi}\,\nabla_\theta\ell_{oi}(\theta).
\tag{19}
$$

对式（19）两边取欧几里得范数，应用三角不等式与正齐次性（$w_{oi}>0$），并代入假设 $\|\nabla_\theta\ell_{oi}(\theta)\|_2\le G_j$（对全部 $(o,i)\in\mathcal A_j$），得

$$
\begin{aligned}
\|m_j\|_2
&\le \frac{1}{N_j}\sum_{(o,i)\in\mathcal A_j}w_{oi}\,\|\nabla_\theta\ell_{oi}(\theta)\|_2 \\
&\le \left(\frac{1}{N_j}\sum_{(o,i)\in\mathcal A_j}w_{oi}\right)G_j
= \bar w_j G_j,
\end{aligned}
\tag{20}
$$

其中最后一个等号成立是因为 $\mathcal A_j$ 之外的 token 均满足 $w_{oi}=0$，故 $\sum_{(o,i)\in\mathcal A_j}w_{oi}=\sum_{o\in j}\sum_{i=1}^{n_o}w_{oi}=N_j\bar w_j$。

为界定任意 $\|p_d\|_2>0$ 的批次上式（6）中的辅助-策略范数比 $R_d$，对分子中的任务求和 $\sum_{j\in\mathcal D}m_j$ 应用三角不等式，并对每个 $j\in\mathcal D$ 代入式（20）：

$$
\begin{aligned}
R_d
&= \frac{\left\|\sum_{j\in\mathcal D}m_j\right\|_2}{\|p_d\|_2}
\le \frac{\sum_{j\in\mathcal D}\|m_j\|_2}{\|p_d\|_2} \\
&\le \frac{1}{\|p_d\|_2}\sum_{j\in\mathcal D}\bar w_j G_j.
\end{aligned}
\tag{21}
$$

同理，对每个批次 $b$，多任务平均辅助梯度 $m_b=\frac{1}{|\mathcal D|}\sum_{j\in\mathcal D}m_{b,j}$ 满足

$$
\begin{aligned}
\|m_b\|_2
&\le \frac{1}{|\mathcal D|}\sum_{j\in\mathcal D}\|m_{b,j}\|_2 \\
&\le \frac{1}{|\mathcal D|}\sum_{j\in\mathcal D}\bar w_{b,j}G_{b,j}.
\end{aligned}
\tag{22}
$$

最后，我们在固定 $\theta$ 下界定未裁剪梯度的协方差迹 $V(g_b)$。对任意跨小批次 $b$ 且具有有限二阶矩的随机梯度向量 $X$，展开 $\|X-\mathbb E_b X\|_2^2=\|X\|_2^2-2\langle X,\mathbb E_b X\rangle+\|\mathbb E_b X\|_2^2$ 并取期望，由 $\mathbb E_b\langle X,\mathbb E_b X\rangle=\|\mathbb E_b X\|_2^2$ 将式（5）写为中心二阶矩形式：

$$
V(X)
= \mathbb E_b\|X\|_2^2-\|\mathbb E_b X\|_2^2
= \mathbb E_b\|X-\mathbb E_b X\|_2^2.
\tag{23}
$$

定义中心化向量 $\tilde p_b=p_b-\mathbb E_b p_b$ 与 $\tilde m_b=m_b-\mathbb E_b m_b$，由式（23）有 $\mathbb E_b\|\tilde p_b\|_2^2=V(p_b)$ 与 $\mathbb E_b\|\tilde m_b\|_2^2=V(m_b)$。由期望线性性，$g_b=p_b+m_b$ 满足 $g_b-\mathbb E_b g_b=\tilde p_b+\tilde m_b$。在每个批次 $b$ 上应用欧几里得三角不等式 $\|\tilde p_b+\tilde m_b\|_2\le\|\tilde p_b\|_2+\|\tilde m_b\|_2$，展开平方并应用柯西–施瓦茨不等式 $\mathbb E_b[\|\tilde p_b\|_2\|\tilde m_b\|_2]\le\sqrt{\mathbb E_b\|\tilde p_b\|_2^2}\sqrt{\mathbb E_b\|\tilde m_b\|_2^2}=\sqrt{V(p_b)\,V(m_b)}$，得

$$
\begin{aligned}
V(g_b)
&= \mathbb E_b\|\tilde p_b+\tilde m_b\|_2^2 \\
&\le \mathbb E_b\!\left[(\|\tilde p_b\|_2+\|\tilde m_b\|_2)^2\right] \\
&= V(p_b)+V(m_b)+2\,\mathbb E_b[\|\tilde p_b\|_2\|\tilde m_b\|_2] \\
&\le V(p_b)+V(m_b)+2\sqrt{V(p_b)\,V(m_b)} \\
&= \left(\sqrt{V(p_b)}+\sqrt{V(m_b)}\right)^2.
\end{aligned}
\tag{24}
$$

对式（24）两边取非负平方根并减去 $\sqrt{V(p_b)}$，得 $\sqrt{V(g_b)}-\sqrt{V(p_b)}\le\sqrt{V(m_b)}$。此外，将 $X=m_b$ 代入式（23）并舍去非负项 $\|\mathbb E_b m_b\|_2^2\ge 0$，即得 $V(m_b)\le\mathbb E_b[\|m_b\|_2^2]$。由平方根在 $[0,\infty)$ 上的单调性，推出

$$
\sqrt{V(g_b)}-\sqrt{V(p_b)}
\le \sqrt{V(m_b)}
\le \sqrt{\mathbb E_b[\|m_b\|_2^2]},
\tag{25}
$$

结合式（22）即完成证明。$\square$

## 附录 C　额外评估

### C.1 训练汇总

对每个环境，我们用第 1 到第 320 步的权重总和除以有效目标 token 总数，计算平均 token 权重。平均奖励为 320 个训练步各自的平均回合奖励的算术平均。图 4 展示了 ALFWorld 和 WebShop 上的平滑回合奖励曲线，表 10 汇总了未平滑的平均奖励和 LAWS 平均 token 权重。

![ALFWorld 与 WebShop 多任务训练奖励曲线](../paper/figures/episode_reward_alfworld_webshop.png)

**图 4**　ALFWorld 和 WebShop 多任务训练期间的回合奖励。曲线采用标准差为 10 个训练步的高斯平滑，阴影区域标出第 281–320 步。图例标签 `Agent only`、`w/ WM` 和 `w/ ours` 分别对应纯策略训练、+WM 和 +LAWS。表 10 报告未平滑的均值。

| 方法 | ALF + Web：ALF | ALF + Web：Web | Web + Search：Web | Web + Search：Search |
|---|---:|---:|---:|---:|
| **平均回合奖励** | | | | |
| GRPO | 4.31 | 4.67 | 2.23 | **0.14** |
| + WM | 3.01 | 4.44 | 1.78 | **0.14** |
| + **LAWS** | **5.69** | **4.92** | **2.75** | **0.14** |
| GiGPO | 4.92 | 3.83 | 2.36 | 0.29 |
| + WM | 4.33 | 4.50 | 0.04 | 0.29 |
| + **LAWS** | **5.69** | **4.61** | **2.80** | **0.32** |
| **LAWS 平均 token 权重** | | | | |
| GRPO | 0.162 | 0.111 | 0.110 | 0.104 |
| GiGPO | 0.161 | 0.104 | 0.111 | 0.109 |

**表 10**　ALFWorld（ALF）+ WebShop（Web）与 WebShop + Search 上 320 步训练的汇总。奖励尺度随环境而异，粗体标出每种优化器下的最高平均奖励。

### C.2 消融细节

第 5.4 节中的三个消融变体均采用与 LAWS 相同的后续动作注意力分数 $a_{oi}$ 和任务小批次设置。没有有效读取的观测（即 $o \notin D_d$）权重为零，加权预测损失按式（10）以 $N_d$ 归一化，不作额外缩放。对每条观测 $o \in D_d$ 及其有效 token $i$，**仅观测级加权**将 $w_{oi} = \max(b_o - 1, 0)$ 均匀分配给 $o$ 内所有有效 token，其中 $b_o = M_o / \overline M_d$ 来自式（8）。**仅 token 级加权**将观测级因子固定为 1，并取 $w_{oi} = s_{oi}$（式（9））。**全局观测 token 加权**同样将观测级因子固定为 1，但将式（9）中的 $\bar a_o$ 替换为 $\bar a_d = \frac{1}{|D_d|}\sum_{o\in D_d}\bar a_o$，即任务小批次内各观测 token 均值的平均（仅在 $D_d$ 的有效观测 token 上计算，不含提示词、历史动作与填充 token），得到

$$
w_{oi} =
\begin{cases}
1 - \bar a_d / a_{oi}, & a_{oi} > \bar a_d,\ \bar a_d > 0,\\
0, & \text{其他情况}.
\end{cases}
\tag{26}
$$

### C.3 资源统计

表 8 在同一优化器内使用相同的两张 GPU 和相同的批次设置评估 ALFWorld + WebShop 多任务训练。单步耗时覆盖采样与模型更新，期间关闭验证、检查点保存和梯度诊断。我们每 0.1 秒采样一次两张 GPU 的显存占用以记录单卡峰值，所有相对变化（$\Delta$）均基于未舍入数值计算。

## 附录 D　提示词模板

图 5（以下三个模板）列出了 ALFWorld、WebShop 和 Search 在训练与评估中采用的提示词模板。每条模板均套入模型的对话模板作为用户消息；在初始步（尚无交互历史时），省略历史部分。花括号内为每轮动态填充的字段。

### ALFWorld 提示词模板

```text
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
```

### WebShop 提示词模板

```text
You are an expert autonomous agent operating in the WebShop e-commerce environment.
Your task is to: {task_description}.
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}.
Your admissible actions of the current situation are: [ {available_actions} ].

Now it's your turn to take one action for the current step.
You should first reason step-by-step about the current situation, then think carefully which admissible action best advances the shopping goal. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
```

### Search 提示词模板

```text
You are an expert agent tasked with answering the given question step-by-step.
Your question: {task_description}

Prior to this step, you have already taken {step_count} step(s). Below are the interaction history where <search> </search> wrapped your past search queries and <information> </information> wrapped the corresponding search results returned by the external search engine. History: {memory_context}

Now it's your turn to respond for the current step.
You should first conduct reasoning process. This process MUST be enclosed within <think> </think> tags.
After completing your reasoning, choose only one of the following actions (do not perform both):
(1) If you find you lack some knowledge, you can call a search engine to get more external information using format: <search> your query </search>.
(2) If you have enough knowledge to answer the question confidently, provide your final answer within <answer> </answer> tags, without detailed illustrations. For example, <answer>Beijing</answer>.
```

## 参考文献

Guangfeng Cai, Kaibing Yang, Shuo He, Yu Li, Shengtian Yang, Jiaqi Lv, Lei Feng. 2026. [Beyond Next-Observation Prediction: Agent-Authored World Modeling for Sequential Decision Making](https://aclanthology.org/2026.emnlp-main.599/). EMNLP 2026.

Hyungjoo Chae, Namyoung Kim, Kai Tzu-iunn Ong, Minju Gwak, Gwanwoo Song, Jihoon Kim, Sunghwan Kim, Dongha Lee, Jinyoung Yeo. 2025. [Web Agents with World Models: Learning and Leveraging Environment Dynamics in Web Navigation](https://arxiv.org/abs/2410.13232). ICLR 2025.

Zhao Chen, Vijay Badrinarayanan, Chen-Yu Lee, Andrew Rabinovich. 2018. [GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks](https://proceedings.mlr.press/v80/chen18a.html). ICML 2018.

Lang Feng, Zhenghai Xue, Tingcong Liu, Bo An. 2025. [Group-in-Group Policy Optimization for LLM Agent Training](https://arxiv.org/abs/2505.10978). NeurIPS 2025.

Shayan Mohajer Hamidi, Linfeng Ye, Konstantinos N. Plataniotis. 2026. DreamPhase: Offline Imagination and Uncertainty-Guided Planning for Large Language-Model Agents. ICLR 2026.

Xanh Ho, Anh-Khoa Duong Nguyen, Saku Sugawara, Akiko Aizawa. 2020. [Constructing A Multi-hop QA Dataset for Comprehensive Evaluation of Reasoning Steps](https://aclanthology.org/2020.coling-main.580/). COLING 2020.

Zetian Hu, Shunyu Liu, Junjie Zhang, Yongcheng Jing, Ting-En Lin, Yongbin Li, Dacheng Tao. 2026. [Entropy Pacing Policy Optimization for Multi-Task Agentic Reinforcement Learning](https://arxiv.org/abs/2607.07178). arXiv 2607.07178.

Youling Huang, Guanqiao Chen, Junchi Yao, Lu Wang, Fangkai Yang, Chao Du, ChenZhuo Zhao, Pu Zhao, Qingwei Lin, Saravan Rajmohan, Dongmei Zhang. 2026. [Beyond State Consistency: Behavior Consistency in Text-Based World Models](https://aclanthology.org/2026.emnlp-main.233/). EMNLP 2026.

Bowen Jin, Hansi Zeng, Zhenrui Yue, Jinsung Yoon, Sercan Arik, Dong Wang, Hamed Zamani, Jiawei Han. 2025. [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516). COLM 2025.

Mandar Joshi, Eunsol Choi, Daniel S. Weld, Luke Zettlemoyer. 2017. [TriviaQA: A Large Scale Distantly Supervised Challenge Dataset for Reading Comprehension](https://aclanthology.org/P17-1147/). ACL 2017.

Tom Kwiatkowski, Jennimaria Palomaki, Olivia Redfield, Michael Collins, Ankur Parikh, Chris Alberti, Danielle Epstein, Illia Polosukhin, Jacob Devlin, Kenton Lee, Kristina Toutanova, Llion Jones, Matthew Kelcey, Ming-Wei Chang, Andrew M. Dai, Jakob Uszkoreit, Quoc Le, Slav Petrov. 2019. [Natural Questions: A Benchmark for Question Answering Research](https://aclanthology.org/Q19-1026/). *Transactions of the Association for Computational Linguistics*, 7, 452–466.

Cong Li, Peixi Peng, Yisen Zhao, Xinyu Hu, Shudong Liu, Zhan Su, Zhuojian Li. 2026a. [TAPO: Transition-Aware Policy Optimization for LLM Agents](https://arxiv.org/abs/2607.27973). arXiv 2607.27973.

Kelvin Li, Dhruv Pendharkar, Anish Pahilajani, Chuyi Shang, Leon Oks, Leonid Karlinsky, Rogerio Feris, Trevor Darrell, Roei Herzig. 2026b. [Discriminative World Models for Web Agents](https://aclanthology.org/2026.findings-emnlp.2401/). Findings of EMNLP 2026.

Bo Liu, Xingchao Liu, Xiaojie Jin, Peter Stone, Qiang Liu. 2021. [Conflict-Averse Gradient Descent for Multi-task Learning](https://arxiv.org/abs/2110.14048). NeurIPS 2021.

Youwei Liu, Jian Wang, Hanlin Wang, Wenjie Li. 2026a. [CoMAP: Co-Evolving World Models and Agent Policies for LLM Agents](https://aclanthology.org/2026.emnlp-main.1200/). EMNLP 2026.

Youwei Liu, Jian Wang, Hanlin Wang, Beichen Guo, Wenjie Li. 2026b. [Imagine-then-Plan: Agent Learning from Adaptive Lookahead with World Models](https://aclanthology.org/2026.emnlp-main.1198/). EMNLP 2026.

Ning Lu, Baijiong Lin, Shengcai Liu, Jiahao Wu, Haoze Lv, Yanbin Wei, Lingting Zhu, Shengju Qian, Xin Wang, Ying-Cong Chen, Qi Wang, Ke Tang. 2026. [Policy and World Modeling Co-Training for Language Agents](https://aclanthology.org/2026.emnlp-main.1885/). EMNLP 2026.

Alex Mallen, Akari Asai, Victor Zhong, Rajarshi Das, Daniel Khashabi, Hannaneh Hajishirzi. 2023. [When Not to Trust Language Models: Investigating Effectiveness of Parametric and Non-Parametric Memories](https://aclanthology.org/2023.acl-long.546/). ACL 2023.

Reiichiro Nakano, Jacob Hilton, Suchir Balaji, Jeff Wu, Long Ouyang, Christina Kim, Christopher Hesse, Shantanu Jain, Vineet Kosaraju, William Saunders, Xu Jiang, Karl Cobbe, Tyna Eloundou, Gretchen Krueger, Kevin Button, Matthew Knight, Benjamin Chess, John Schulman. 2022. [WebGPT: Browser-assisted question-answering with human feedback](https://arxiv.org/abs/2112.09332). arXiv 2112.09332.

Ofir Press, Muru Zhang, Sewon Min, Ludwig Schmidt, Noah A. Smith, Mike Lewis. 2023. [Measuring and Narrowing the Compositionality Gap in Language Models](https://aclanthology.org/2023.findings-emnlp.378/). Findings of EMNLP 2023.

Qwen, An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, Huan Lin, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jingren Zhou, Junyang Lin, Kai Dang, Keming Lu, Keqin Bao, Kexin Yang, Le Yu, Mei Li, Mingfeng Xue, Pei Zhang, Qin Zhu, Rui Men, Runji Lin, Tianhao Li, Tianyi Tang, Tingyu Xia, Xingzhang Ren, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yu Wan, Yuqiong Liu, Zeyu Cui, Zhenru Zhang, Zihan Qiu. 2025. [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115). arXiv 2412.15115.

Maolin Ran, Minda Chen, Di Huang, Wei Xiong, Fei Huang, Weiwen Liu. 2026. [Model What Matters: Decision-Guided Selective World Modeling for Language Agents](https://arxiv.org/abs/2610.19642). arXiv 2610.19642.

Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, Daya Guo. 2024. [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300). arXiv 2402.03300.

Noah Shinn, Federico Cassano, Edward Berman, Ashwin Gopinath, Karthik Narasimhan, Shunyu Yao. 2023. [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366). NeurIPS 2023.

Mohit Shridhar, Xingdi Yuan, Marc-Alexandre Côté, Yonatan Bisk, Adam Trischler, Matthew Hausknecht. 2021. [ALFWorld: Aligning Text and Embodied Environments for Interactive Learning](https://openreview.net/forum?id=Lk-wQa13Uk). ICLR 2021.

Vaishnavi Shrivastava, Piero Kauffmann, Ahmed Awadallah, Dimitris Papailiopoulos. 2026. [ECHO: Terminal Agents Learn World Models for Free](https://arxiv.org/abs/2605.24517). NeurIPS 2026.

Shuang Sun, Guoxin Chen, Fanzhe Meng, Jia Deng, Huatong Song, Jinhao Jiang, Wayne Xin Zhao, Hongteng Xu, Ji-Rong Wen. 2026. [Agent-Editing World Model: Rethinking World Modeling for LLM Agents](https://arxiv.org/abs/2609.28416). arXiv 2609.28416.

Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, Ashish Sabharwal. 2022. [MuSiQue: Multihop Questions via Single-hop Question Composition](https://aclanthology.org/2022.tacl-1.31/). *Transactions of the Association for Computational Linguistics*, 10, 539–554.

Kangrui Wang, Pingyue Zhang, Zihan Wang, Yaning Gao, Linjie Li, Qineng Wang, Hanyang Chen, Chi Wan, Yiping Lu, Zhengyuan Yang, Lijuan Wang, Ranjay Krishna, Jiajun Wu, Li Fei-Fei, Yejin Choi, Manling Li. 2025. [VAGEN: Reinforcing World Model Reasoning for Multi-Turn VLM Agents](https://arxiv.org/abs/2510.16907). NeurIPS 2025.

Zhaoyang Wang, Canwen Xu, Boyi Liu, Yite Wang, Siwei Han, Zhewei Yao, Huaxiu Yao, Yuxiong He. 2026a. [Agent World Model: Infinity Synthetic Environments for Agentic Reinforcement Learning](https://arxiv.org/abs/2602.10090). ICML 2026.

Zhitong Wang, Songze Li, Hao Peng, Shuzheng Si, Yi Wang, Maosong Sun, Juanzi Li. 2026b. [EnvRL: Learn from Environment Dynamics in Agentic Reinforcement Learning](https://arxiv.org/abs/2606.17680). arXiv 2606.17680.

Runzhe Wu, Ankur Samanta, Ayush Jain, Scott Fujimoto, Jeongyeol Kwon, Ben Kretzu, Youliang Yu, Kaveh Hassani, Boris Vidolov, Yonathan Efroni. 2025. [Imbalanced Gradients in RL Post-Training of Multi-Task LLMs](https://arxiv.org/abs/2510.19178). arXiv 2510.19178.

Yi Yang, Cong Qin, Xiaodan Liu, Chishui Chen, Qing Dong, Yan Zhang, Cao Liu, Zhao Yang, Lu Pan, Jiaye Lin, Yi Feng. 2026. [Agentic Reinforcement Learning with Observation-Calibrated Self-Distillation](https://arxiv.org/abs/2608.04788). arXiv 2608.04788.

Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William W. Cohen, Ruslan Salakhutdinov, Christopher D. Manning. 2018. [HotpotQA: A Dataset for Diverse, Explainable Multi-hop Question Answering](https://aclanthology.org/D18-1259/). EMNLP 2018.

Shunyu Yao, Howard Chen, John Yang, Karthik Narasimhan. 2022. [WebShop: Towards Scalable Real-World Web Interaction with Grounded Language Agents](https://proceedings.neurips.cc/paper_files/paper/2022/hash/82ad15fcefa0143896582a7f53cf851c-Abstract-Conference.html). NeurIPS 2022.

Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, Yuan Cao. 2023. [ReAct: Synergizing Reasoning and Acting in Language Models](https://openreview.net/forum?id=WE_vluYUL-X). ICLR 2023.

Tianhe Yu, Saurabh Kumar, Abhishek Gupta, Sergey Levine, Karol Hausman, Chelsea Finn. 2020. [Gradient Surgery for Multi-Task Learning](https://proceedings.neurips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf). NeurIPS 2020.

Xiao Yu, Baolin Peng, Ruize Xu, Yelong Shen, Pengcheng He, Suman Nath, Nikhil Singh, Jiangfeng Gao, Zhou Yu. 2026a. [Reinforcement World Model Learning for LLM-based Agents](https://arxiv.org/abs/2602.05842). NeurIPS 2026.

Xiao Yu, Baolin Peng, Michel Galley, Hao Cheng, Qianhui Wu, Janardhan Kulkarni, Suman Nath, Zhou Yu, Jianfeng Gao. 2026b. Dyna-Mind: Learning to Simulate from Experience for Better AI Agents. ICLR 2026.

Hanchen Zhang, Xiao Liu, Bowen Lv, Xueqiao Sun, Bohao Jing, Iat Long Iong, Zhenyu Hou, Zehan Qi, Hanyu Lai, Yifan Xu, Rui Lu, Hongning Wang, Jie Tang, Yuxiao Dong. 2025. [AgentRL: Scaling Agentic Reinforcement Learning with a Multi-Turn, Multi-Task Framework](https://arxiv.org/abs/2510.04206). arXiv 2510.04206.

Juzheng Zhang, Disha Makhija, Manoj Ghuhan Arivazhagan, Vinayshekhar Bannihatti Kumar, Rashmi Gangadharaiah. 2026a. [Don't Mask the Environment: Observation Supervision Changes How Agents Explore Under RL](https://arxiv.org/abs/2609.20715). arXiv 2609.20715.

Kai Zhang, Xiangchao Chen, Bo Liu, Tianci Xue, Zeyi Liao, Zhihan Liu, Xiyao Wang, Yuting Ning, Zhaorun Chen, Xiaohan Fu, Jian Xie, Yuxuan Sun, Boyu Gou, Qi Qi, Zihang Meng, Jianwei Yang, Ning Zhang, Xian Li, Ashish Shah, Dat Huynh, Hengduo Li, Zi Yang, Sara Cao, Lawrence Jang, Shuyan Zhou, Jiacheng Zhu, Huan Sun, Jason Weston, Yu Su, Yifan Wu. 2026b. [Agent Learning via Early Experience](https://arxiv.org/abs/2510.08558). ICML 2026.

Xuan Zhang, Wenxuan Zhang, See-Kiong Ng, Yang Deng. 2026c. [Self-Evolving World Models for LLM Agent Planning](https://aclanthology.org/2026.findings-emnlp.2221/). Findings of EMNLP 2026.

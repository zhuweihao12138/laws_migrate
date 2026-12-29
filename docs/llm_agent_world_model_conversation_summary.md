# 论文协作总结

## 论文目标

本文研究语言智能体的多任务学习，核心问题是世界模型观测预测监督在单任务和多任务训练中的作用是否一致，以及如何让有限监督集中到与后续决策相关的内容。目标投稿 ACL。

维护三个文件：

- docs/llm_agent_world_model_paper_zh.md
- paper/，英文 ACL LaTeX 项目
- docs/llm_agent_world_model_paper_narrative.md，完整研究记录

## 核心结论

- 观测预测在单任务训练中提升 ALFWorld 和 WebShop 表现。
- 相同监督在多任务训练中可能导致性能下降。
- 机制包括梯度批次间波动增大，以及观测预测梯度相对各任务策略梯度的尺度失衡。
- 适度降低统一权重可以缓解问题，但提升有限且对权重敏感。
- 后续动作注意力可以指导观测级和 token 级监督分配。
- 分层观测监督在 GRPO 和 GiGPO 下改善多任务表现。

## 章节要求

### Introduction

第一段从语言智能体训练成为重要的语言模型后训练方向写起，再引出 World Model 进入智能体训练。重点介绍环境下一步观测预测。ECHO、TAPO、PaW 可以合并引用，不需要逐篇展开细节。可以用 Web Agents with World Models、RWML、CoMAP 说明世界模型用于帮助智能体学习动作后果和环境动态。

第二段强调已有方法主要在单任务训练中评估。推荐使用 Yet 引出局限。核心问题使用加粗：

**Do the gains from observation prediction carry over from single-task to multi-task training?**

梯度分析只用两句话概括。说明观测预测使单任务和多任务中的梯度批次间波动都增大，多任务中的梯度尺度失衡更明显。统一降低权重称为 a naïve way。小幅提升使用 modest gains。不要写 sum of the two success rates。

贡献引导句单独成段，使用：

We summarize our contributions as follows.

### Preliminaries

包含三个模块：

- Multi-task learning
- Agentic RL
- World model supervision

整体采用“连续解释段落、公式、连续解释”的排版。避免公式后出现孤立的短句。

#### Multi-task learning

任务集合为 D，单任务训练为每个任务使用一个策略，多任务训练让同一个语言智能体共享策略。只引用 AgentRL 和 CAGrad，并在一句中合并引用，不要引用 PCGrad。

多任务目标：

L_MT(theta) = 1 / |D| * sum_d L^d(theta)

任务目标：

L^d(theta) = L_pol^d(theta) + lambda L_WM^d(theta)

lambda 等于 0 表示纯策略训练。不要称 lambda 为 world model coefficient，除非前文明确如此定义。

#### Agentic RL

先定义历史、动作、观测和轨迹，再给出策略目标：

L_pol^d = - E_tau [ sum_t A_t log pi_theta(u_t | h_t) ]

需要说明轨迹回报 r(tau) 用于估计动作优势 A_t。正文只简述两种优化器：

本文使用 GRPO 和 GiGPO 两种策略优化器。GRPO 在轨迹组内比较回报，GiGPO 进一步比较到达相似状态的步骤。两个引用要分别放在各自出现的位置。

不要在正文展开重要性比率、裁剪、KL 正则和熵正则等实现细节，放附录。

不要写“两种优化器使用同一批轨迹提供 observation supervision”，这句话在 Preliminaries 中多余。

#### World model supervision

说明模型预测动作后环境返回的观测。目标观测来自同策略轨迹。token 损失：

ell_oi = - log pi_theta(o_i | h_t, u_t, o_<i)

代码使用 token-mean。世界模型基础损失是所有有效观测目标 token 的损失总和除以有效 token 数 N_d，不再按观测数量取平均：

L_WM^d(theta) =
  1/N_d * sum_{o in d} sum_i ell_oi, if N_d > 0
  0, if N_d = 0

lambda 放在任务总目标中，不要再次放进这个基础损失公式。

### Empirical Analysis

分析单任务、多任务、梯度批次间波动、梯度范数比和统一监督权重敏感性。

统一权重部分的顺序：

1. 说明比较多个权重。
2. 概括大权重、中等权重和小权重的总体规律。
3. 单独介绍 lambda 等于 0.2 的结果。
4. 保留“这些结果表明”的机制总结。
5. 图表不要重复表达同一信息。
6. 每节结尾不要预告下一节。

### Methodology

英文和中文标题使用 Methodology。内部不使用三级编号标题。使用无编号的加粗小标题或 LaTeX paragraph。

核心模块：

- Cross-turn attention aggregation
- Task-normalized observation weighting
- Token gating by relative salience
- Weighted observation prediction
- Policy-only inference

后续动作窗口用一般符号 L 形式化。不要在方法正文直接写后续三个动作。实验设置中说明本实验 L 等于 3。

方法需要说明观测级权重、token 级门控、加权损失和仅使用策略推理。stopgrad 表示前向保留权重数值，反向将权重视为常数，梯度不沿权重计算路径传播。

方法图需要展示后续动作注意力、观测级权重、token 级门控、加权观测预测损失和共享策略更新。优先使用可编辑的矢量图，适合 ACL 双栏。

### Experiments

第 5 节结构：

- 5.1 Experimental Setup
  - Benchmarks
  - Baselines
  - Implementation details
- 5.2 Main Results
- 5.3 Multi-Task Gradient Analysis
- 5.4 Training Cost

Main Results 和 Multi-Task Gradient Analysis 都包含 ALFWorld + WebShop 与 ALFWorld + Search 表格。缺失结果留空，不虚构数据和解释。

Training Cost 包含训练耗时与显存表。没有结果时只放表格，不写分析。

### Ablation Study

第 6 节先放消融表，不写分析文本。缺失数据留空。

## 写作与排版偏好

- 不限制英文正文页数。不要为满足页数擅自删减或改写其他章节。
- 只修改用户指定章节及必要的交叉引用和编号。
- 使用普通、直接的英文。避免复杂词，例如 alleviates，优先使用 eases、reduces、helps with。
- 小幅提升使用 modest gains，不要轻易使用 marginal gains。
- 转折可用 Yet 或 However，避免重复。
- 每节结尾不写下一节预告。
- 公式后避免单独一行短句，应把条件并入前文或公式。
- 多任务学习优先使用 multi-task training 或 multi-task learning，少用 joint training。
- 观测预测使用 observation prediction。
- 统一权重使用 uniform weight 或 uniform supervision weight。
- “收益反转”不作为默认英文标题。可使用 from single-task gains to multi-task performance drops 或 multi-task performance degradation。
- 不限制页数阶段优先保证内容完整。

## 中英文同步

中文稿和英文稿的论证顺序、公式含义、实验数字要一致。中文引用链接和英文 BibTeX 分开维护。修改一侧涉及对应内容时，另一侧同步修改。

## 研究记录保护

除非用户明确要求，不要修改 docs/llm_agent_world_model_paper_narrative.md。该文件是完整研究记录，含有论文未采用的信息。可以阅读，但不能因修改论文而自动同步修改。

## 代表性引用

WebGPT、ReAct、Search-R1、AgentRL、CAGrad、GRPO、GiGPO、ECHO、TAPO、PaW、EnvRL、Web Agents with World Models、RWML、CoMAP。

引用必须使用已核对的论文条目，不要凭记忆编造 BibTeX。


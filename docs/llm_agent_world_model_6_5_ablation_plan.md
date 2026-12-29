# 6.5 消融实验实现计划

## 目标

实现 `docs/llm_agent_world_model_paper_narrative.md` 第 6.5 节的三个消融变体，并将完整方法作为对照，提供一致的训练、评估、日志和续训入口。

实验固定为 ALFWorld + WebShop 的 GRPO 联合训练，模型、数据划分、随机种子、batch、学习率、训练步数和验证频率沿用现有 `paw_use_weight_v4_joint` 基线。每个变体都使用同一套后续动作注意力读取结果。

## 实验变体

1. **完整方法**
   - 观测级因子和观测内 token 因子都启用。
   - 作为 6.5 的主基线，行为与现有 v4 保持一致。

2. **仅观测级加权**
   - 使用原始观测因子 `max(M_o / mean(M) - 1, 0)`。
   - 只有关注度高于同批平均水平的 observation 获得非零原始权重。
   - 同一观测的所有有效目标 token 使用相同原始权重，没有有效读取的观测权重为零。
   - 该变体不再乘 token 级因子，也不做额外的监督强度校准。

3. **仅 token 级加权**
   - 保留观测内 token 因子 `1 - mean(a_o) / a_oi`。
   - 对有有效读取的观测将观测级因子设为 1。
   - 没有有效读取的观测仍全部为零，避免把没有使用证据的观测当作普通监督。

4. **全局输入 token 加权**
   - 不使用观测级因子。
   - 用全部 observation token 的平均注意力作为 token 因子的全局基准。该均值按有效读取聚合，不包含提示 token、历史动作 token 或 padding token。
   - World Model 损失仍只作用于有效观测目标 token。

   全局基准为

   $$
   \bar a_{\mathrm{all-obs}}
   =
   \frac{1}{|\mathcal O|}
   \sum_{o\in\mathcal O}
   \left(\frac{1}{n_o}\sum_{i=1}^{n_o} a_{oi}\right).
   $$

   最终 token 权重为

   $$
   w_{oi}^{\mathrm{global}}
   =
   \max\left(1-\frac{\bar a_{\mathrm{all-obs}}}{a_{oi}},0\right).
   $$

所有变体先在同一个任务 mini batch 上生成 attention 中间量，再生成各自的最终权重。仅观测级变体不使用 token 因子，也不做额外缩放。各变体继续兼容 DP padding、micro batch 拆分和现有 `rows_per_token` 归一化。

## 代码修改计划

### 1. 权重计算与配置

- 在 `verl/trainer/ppo/paw_use_weight.py` 增加 v4 消融模式枚举和统一的权重构造函数。
- 增加全局 observation token 平均注意力的统计路径，并确保只统计有效 observation token。
- 在 `verl/trainer/ppo/ppo_trainer.yaml` 及相关联合配置中增加消融模式配置，默认值保持完整方法。
- 在配置校验中拒绝未知模式，检查 v4 仍只用于 joint training，并保留现有模型层号、`future_action_count` 和环境限制。

### 2. 训练脚本

新建目录 `examples/grpo_trainer/paw_use_weight_v4_ablation/`，包含：

- 三个完整启动脚本，分别对应仅观测级、仅 token 级和全局输入 token 加权，脚本内固定消融模式。
- 三个对应的完整续训脚本，支持 `RESUME_CKPT`，检查 `global_step_*`、`actor/`、`data.pt` 和 `mixed_state.pt`，并复用检查点所在目录。
- 一个 2 步测试脚本，覆盖四种模式的 Hydra 配置解析和最小训练流程。

脚本默认复用现有 v4 的 vLLM、GPU 保留、WebShop CPU runtime、SwanLab、数据预处理和输出目录约定。实验名必须包含消融模式和关键注意力配置，避免续训及结果汇总时混淆。

### 3. 日志与可复现性

每步记录模式名、有效观测数、有效目标 token 数、正权重 token 比例、权重均值、权重总和和最大权重。全局输入模式额外记录 observation token 全局基准和有效读取比例。

同一批次的完整方法与变体应复用相同的 attention probe 结果。若实现需要缓存中间量，应在 batch 生命周期内完成，不能改变 rollout 或策略损失的随机性。

## 验证步骤

1. 对 Python 修改运行格式检查和现有 PAW/use-weight 单元测试。
2. 对三个直接入口运行 `--cfg`，确认配置值和实验名正确。
3. 运行三个模式的 2 步 joint smoke test，检查 loss、验证、checkpoint 和日志字段。
4. 从 smoke checkpoint 各续训 1 步，确认混合 checkpoint 恢复、global step 接续和模式保持一致。
5. 对一个固定 batch 比较三个模式，验证各变体的权重定义和损失只读取有效观测目标 token。

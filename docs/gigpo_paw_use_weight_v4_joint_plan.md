# GiGPO PaW v4 联合训练计划

目标是在同一套 ALFWorld 和 WebShop 联合训练流程中比较 GRPO 与 GiGPO。训练参数、PaW v4 监督、联合更新和梯度测量都以[当前 GRPO 启动脚本](../examples/grpo_trainer/paw_use_weight_v4_joint/run_alfworld_webshop_paw_use_weight_v4_joint_qwen2.5_1.5b.sh)为准。两组实验的训练差异应限于策略优势的计算。

## 1. 从当前联合训练入口派生 GiGPO 入口

在 `examples/gigpo_trainer/paw_use_weight_v4_joint/run_alfworld_webshop_paw_use_weight_v4_joint_qwen2.5_1.5b.sh` 中保留完整启动流程。以当前 GRPO 脚本为模板，GiGPO 入口使用 `algorithm.adv_estimator=gigpo` 和 `gigpo_paw_use_weight_v4_joint_` 实验前缀。核对从任意工作目录启动、GPU 预留后重新执行、Hydra 参数透传和 `RESUME_CKPT` 续训时选中的算法。

| 项目 | 两个入口共用的默认设置 |
| --- | --- |
| 联合更新 | 每个全局步都采集 ALFWorld 和 WebShop，共享一个模型和优化器。沿用配对小批次、梯度合并和调度器步进顺序 |
| 采样和批次 | 训练占位数据 8 条，环境分组 8，vLLM 的 rollout.n 为 1。两个任务的 PPO mini/micro batch 分别为 256/32 和 64/8 |
| 任务设置 | 提示长度 2048/4096，回复长度均为 512，最大环境步数 50/15，验证数据量 128/256，保留 WebShop 的固定目标划分 |
| 模型和优化 | Qwen2.5-1.5B-Instruct，双 GPU，学习率 1e-6，KL 系数 0.001，熵系数 0.001，无效动作惩罚 0.1 |
| PaW v4 | 使用未来 3 个动作，注意力层为 9、11、14、16、18，默认只用动作作为查询。保留观测掩码、权重计算和损失系数 1 |
| 训练周期与运行环境 | 320 个 epoch，保存和验证间隔均为 10，临时保存间隔为 5。沿用数据准备、GPU 预留、WebShop 运行环境、日志和混合任务断点恢复 |

GiGPO 使用当前配置中的步骤优势权重 1.0、组内模式 `mean_norm`、相似度分组关闭。折扣因子沿用联合配置继承的 `gamma=1.0`。早期 GiGPO 脚本使用的 0.95 会改变步骤回报，本次对照采用 1.0。[联合配置](../verl/trainer/config/ppo_alfworld_webshop_joint.yaml) · [基础配置](../verl/trainer/config/ppo_trainer.yaml)

## 2. 接通联合训练的 GiGPO 优势计算

1. 调整 `resolve_task_configs` 的算法检查。当前混合训练入口只接受 GRPO。为本次 joint 模式加入 GiGPO，保留原有轮转训练和运行环境的校验。验证两个任务解析后均使用 GiGPO。[混合任务配置](../verl/trainer/ppo/mixed_env.py)
2. 在 `_prepare_joint_task_batch` 中，每个任务完成 rollout 后，按原始轨迹调用 `compute_step_discounted_returns`。它按 `traj_uid` 和步骤顺序处理环境奖励，生成 `step_rewards`。单任务 GiGPO 已有这一步，当前联合路径缺少它。[训练器](../verl/trainer/ppo/ray_trainer.py) · [GiGPO 实现](../gigpo/core_gigpo.py)
3. 在真实样本上完成 GiGPO 分组。保留原始行数，在补齐前计算步骤回报；计算优势时只取真实行，再按同一补齐规则对齐结果。确保复制行不会改变同一锚点观测的组均值。分别使用两个任务自身的 `uid`、`traj_uid`、`anchor_obs`、`episode_rewards` 和动作掩码，调用现有 GiGPO 函数计算轨迹优势与步骤优势之和。
4. 保留原有 PaW v4 顺序：在完整任务批次上计算未来动作的注意力权重，拆分联合小批次后完成权重处理，再用同一批次做梯度诊断和真实更新。策略损失读取 GiGPO 的 `advantages`。

## 3. 让梯度记录能区分 GiGPO

`GRADIENT_DIAGNOSTICS_ENABLED` 沿用参考入口的默认值 `True`。当前联合诊断的方法名、策略梯度分量、分量比值和部分余弦比较都写有 `grpo`。实现时从实际优势算法生成输出标签，沿用现有策略损失和梯度测量代码。[联合训练器](../verl/trainer/ppo/ray_trainer.py) · [梯度计算与汇总](../verl/utils/gradient_diagnostics.py) · [策略损失分量](../verl/workers/actor/dp_actor.py)

- 固定参数测量沿用第 1 步和每 10 步的默认频率。将每对小批次及汇总写入 `$OUTPUT_DIR/gradient_metrics.jsonl`。GiGPO 方法名为 `gigpo_paw_use_weight_v4`，记录两个任务与联合策略梯度、观测梯度、总梯度及对应比较。SwanLab 的 `grad_diag/` 指标使用同一命名。
- 真实优化步骤继续向同目录的 `gradient_update_metrics.jsonl` 写入每对小批次的更新记录，保留裁剪和成功更新计数，并能识别 GiGPO。GRPO 继续使用原有指标键，便于与历史实验对照。
- 关闭开关后跳过诊断回放和专用记录。开启时诊断使用本步算好的 GiGPO 优势和 PaW v4 权重，并保持真实优化步数、参数和随机数状态与关闭时一致。

## 4. 实现后的验收

1. 用两个入口分别执行 `--cfg job --resolve`，固定时间相关输出设置，逐项比较最终配置。预期差异为优势算法及派生的实验名、输出路径。另查诊断开关覆盖、GPU 预留后的入口和混合断点恢复参数。
2. 构造含多步轨迹、重复锚点和奇数行的两个小任务。以原始未补齐样本直接调用 GiGPO 的结果为基准，逐行核对联合路径的步骤回报和优势。确认观测 token 的策略优势被掩码，两个任务各自分组。
3. 在同一小批次上对照诊断开关。核对开启时两份 JSONL 的方法、指标键、配对数和优化步数，检查关闭时的真实更新与开启时一致。回归现有 GRPO 的诊断字段与数值。
4. 在双 GPU 环境做短程验证：从新 GiGPO 入口完成一次双任务联合更新、一次验证和一次保存，再从该混合断点继续一步。核对两个任务的指标、梯度记录和恢复后的全局步。

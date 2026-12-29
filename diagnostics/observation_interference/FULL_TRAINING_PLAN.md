# 独立目录中的 200 step 训练诊断计划

实现和使用说明见 [diagnostics/grpo_obs_training/README.md](../grpo_obs_training/README.md)。本文件替代旧版 320 step、保留全部 checkpoint 的方案。

选择独立目录，不新建 Git branch，不复制训练算法。通过 `build_trainer` 注入继承类，实际训练继续调用原 `fit()`、`update_actor()`、`update_policy()`。原入口、默认配置和已有 SwanLab 指标保持不变。新增诊断统一由 `trainer.observation_diagnostics.enabled` 控制，默认关闭，独立入口通过 `--diagnostics` 打开。

1. 从同一 Qwen2.5-1.5B-Instruct 开始，先运行 GRPO，再运行 GRPO+obs，各 200 step，ALFWorld / WebShop 交替，每任务 100 次。GRPO 使用原 action-only 路径，obs 组使用普通 CE，系数 1；关闭 PAW 和额外加权。采样、学习率、batch、KL、entropy 沿用原混合配置。
2. 两组共用健康 GRPO280 成功轨迹中每任务 64 条有效交互步。每次训练前后只评分，不训练；检查目标不与训练重叠。两组都测，用于区分正常 GRPO 波动和 obs 的额外损害。
3. 只增加 `train/<任务>/obs_diag/` 指标：非零优势 action token 比例、GRPO/CE 梯度范数及其比值/余弦、采样 minibatch 参数移动长度、裁剪系数、两个任务固定动作 NLL 及变化、action 解析失败率、停滞比例、最大步数终止比例。梯度和参数移动检查在每任务第 1、10、20…100 次，其他每 step。已有指标继续使用，不改名、不重复添加。
4. 测试沿用 19/20、39/40…199/200 step；固定目标和独立评估随机数，记录实际目标 ID。两组日志、SwanLab run、缓存、checkpoint 分开保存。
5. 本地保存配置/代码校验、原始新增指标、probe 逐样本评分、全部 episode 摘要；每 step 最多 4 条完整训练 episode，每次测试最多 4 条完整 episode。按真实 episode/交互步去重。
6. 只在 obs 组滚动保存最近 20 step 完整训练批次及重放随机数，不保存全量 logits 或完整梯度。checkpoint 沿用每 20 step、最近 5 份。首次出现至少 10 个百分点差距时暂存此前 20 step 和两端状态；下次同一任务仍有差距就固定保留。未持续则释放，训练结束时未确认的候选保留并注明。初始状态引用原模型，单独保存 Adam、scheduler 和随机数。
7. 根据原成功率定位首次差距，再检查此前 NLL、梯度、更新长度和失败行为。保留窗口先核对原批次重放的分数和端点参数/Adam，再从同模型、Adam、批次比较有无 CE，以及相同参数移动长度的两种更新。曲线定位线索，重放验证局部作用，不仅凭曲线认定 Adam 历史为根因。
8. 正式训练前通过原 loss/Adam 一致性、开关、零梯度、多卡汇总、episode 去重、probe 一致、窗口轮转/恢复及真实双卡短流程。最后交付两组 SwanLab 链接、差距时间线、关键轨迹和窗口重放结果。结论先限定于这一对种子运行。

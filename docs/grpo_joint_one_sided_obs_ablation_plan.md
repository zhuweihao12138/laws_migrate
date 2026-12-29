# ALFWorld / WebShop 单侧 Obs 消融实现计划

## 1. 实验问题与对照

两个任务始终一起做 GRPO；改变的因素只有哪些任务启用下一条 observation 的预测监督。要测的是：在本任务的 Obs 设置固定时，开启另一任务的 Obs，会怎样改变本任务的奖励、成功率和梯度。

| 组别 | ALFWorld Obs | WebShop Obs | 执行方式 |
|---|---|---|---|
| 00 | 关 | 关 | 复用纯 GRPO，SwanLab `cjfs4kxl` |
| 10 | 开 | 关 | 新跑，只开 ALFWorld Obs |
| 01 | 关 | 开 | 新跑，只开 WebShop Obs |
| 11 | 开 | 开 | 复用双侧 Obs，SwanLab `3igywvg0` |

10、01 均从同一初始 Qwen2.5-1.5B-Instruct 权重开始。沿用 11 的 seed 0、固定任务划分、两卡、320 global step、每 10 步验证、KL/熵配置、每任务 mini/micro batch、全局裁剪阈值 1。启用侧使用普通 CE，系数 1、监督 token 采样比例 1。每对 mini batch 的目标仍为两个任务完整 loss 的等权平均；只启用一侧时也保留 0.5/0.5 权重。已有系数 0.2 的运行单列为强度对照。

## 2. 配置与启动入口

1. 在 `verl/trainer/config/ppo_alfworld_webshop_joint.yaml` 的两个 `env.mixed.tasks.<task>.actor_rollout_ref.actor` 下预声明 `observation_prediction.enabled: null`。在 `verl/trainer/ppo/mixed_env.py` 中只放行这个任务级 Obs 字段。合并前去掉值为 null 的任务覆盖，让任务继承全局有效值；显式布尔值只覆盖本任务。沿用全局系数和 token 比例。单侧模式仅用于 joint、普通 GRPO、PAW 关闭的组合。
2. 在现有 `run_alfworld_webshop_grpo_joint_obs_qwen2.5_1.5b.sh` 顶部增加 `OBS_TASK_SCOPE`，允许 `inherit`（默认）、`alfworld`、`webshop`。`inherit` 沿用现有全局开关和实验名。两个单侧取值要求全局 Obs 为 True，分别传入 True/False、False/True 两个 Hydra 任务覆盖；拼错或冲突时立即报错。单侧实验名增加 `obs_only_alfworld` 或 `obs_only_webshop`，分别保存日志和 checkpoint。
3. 在 `task_request_parameters()` 把解析好的 `observation_prediction_enabled` 布尔值随 `task_runtime` 发送给共享 worker。checkpoint 的任务签名保留各任务解析后的 Obs 设置；生成签名时去掉 runtime 中这份重复字段，保持历史 00、11 签名兼容。10 和 01 的 checkpoint 只能恢复到相同组合。

实现后从仓库根目录运行。将 `--cfg job` 加在命令末尾可先检查配置。

```bash
OBS_TASK_SCOPE=alfworld GRADIENT_DIAGNOSTICS_ENABLED=True bash examples/grpo_trainer/run_alfworld_webshop_grpo_joint_obs_qwen2.5_1.5b.sh
OBS_TASK_SCOPE=webshop GRADIENT_DIAGNOSTICS_ENABLED=True bash examples/grpo_trainer/run_alfworld_webshop_grpo_joint_obs_qwen2.5_1.5b.sh
```

## 3. 从 rollout 到梯度日志

| 位置 | 具体修改和预期行为 |
|---|---|
| 任务数据准备 | `main_ppo.py` 已按任务创建 `TrajectoryCollector(config=task_config)`。沿用 `rollout_loop.py` 的训练态分支及 `ray_trainer.py` 的任务级 mask 准备。启用侧追加预测请求和目标，策略 loss 排除预测 token；关闭侧走原纯 GRPO 路径，不追加预测回合、不创建或读取 Obs mask。两侧验证都沿用原动作评估。 |
| 真实 actor 更新 | 在 `training_modes.py` 集中解析 batch 的有效开关；在 `dp_actor.py::update_policy()` 优先读取本批 `task_runtime`，缺失时沿用原配置。用同一布尔值控制输入字段选择、动作 mask 和 CE 分支。避免在两次任务调用之间修改共享 actor 配置。原 `joint_update_actor()` 仍先累积 ALFWorld，再累积 WebShop，合并后裁剪和更新。 |
| 固定参数检测 | `fsdp_workers.py::diagnose_joint_gradients()` 从两个 batch 分别解析开关。`gradient_diagnostics.py` 将会话内分量列表改为按任务选择：启用侧计算 GRPO、Obs、total，关闭侧计算 GRPO、total。单侧每对共 5 次分量梯度计算。joint 只统计 total。原始梯度、均值分片和比较项都按实际存在的分量访问。 |
| 日志与无效值 | `ray_trainer.py::_diagnose_joint_batches()` 用两侧开关生成方法标签和每任务 Obs 状态，并写入本地明细及 SwanLab 配置。step 1、10、20……仍上报 `grad_diag/`。涉及关闭侧 Obs 的余弦和范数比标为 `not_applicable`，有效配对数为 0；启用侧恰好没有监督 token 或 GRPO 梯度为零，按原数值规则记录。每步真实裁剪率、系数和成功/跳过次数照常记录。 |

## 4. 验收顺序

1. **配置和恢复。** 扩展 `tests/trainer/ppo/` 下现有 mixed launcher/config 测试。检查四格最终配置、两个单侧实验名与输出目录；旧 checkpoint 在原组合可恢复，跨组合恢复被拒绝。
2. **数据和更新。** 用同一初始 actor、同一对固定 batch，分别跑 10 和 01。关闭侧输入完全不含 Obs 字段也能训练；启用侧使用预定 mask，CE 与独立参考计算一致。将两侧参考 loss 等权相加，对照真实联合裁剪前范数和一步更新后的参数。两个任务均有 GRPO 动作监督，各自的 micro batch 生效。
3. **检测与冒烟。** 使用两卡小模型逐组检查：每个检测点单侧执行 5K 次分量梯度计算；关闭侧 Obs 无数值，启用侧的 Obs 与另一侧 GRPO 的余弦可以记录。检测开关前后正常更新结果一致。再用两个实际入口各跑一个短训练，核对 step 1 的任务元数据、监督 token 数、SwanLab 和两份 JSONL；通过后执行两组正式训练。

## 5. 四组结果怎样判读

每个任务分别出一张四组对照表。主指标为 step 10–320 共 32 个共同验证点的成功率算术平均；同时给出最后 8 个验证点均值。行为指标取 320 步训练平均回合奖励、回合长度和有效动作率。梯度指标取有效配对的同任务及跨任务 GRPO↔Obs 余弦、Obs/GRPO 范数比和有效数量；真实裁剪率按内部更新总数加权。列出各任务累计 transition 和实际 optimizer 更新数，便于解释相同 global step 下的训练量差异。

令 `Y10` 等表示某一任务在相应组的主指标。优先比较同一任务、只改变一个开关的两组：

- **对 ALFWorld**，`Y10 − Y00` 衡量混合训练中仅开启自身 Obs 的变化；`Y11 − Y10` 衡量在此基础上再开 WebShop Obs 的变化。`Y01 − Y00` 给出自身 Obs 关闭时，WebShop Obs 的影响。
- **对 WebShop**，对应比较为 `Y01 − Y00`、`Y11 − Y01` 和 `Y10 − Y00`。
- **两侧共同作用**用 `Y11 − Y10 − Y01 + Y00` 描述。以成功率百分点报告；负值表示双侧同时启用的收益低于两个单侧变化之和。结合裁剪率和动作表现判断是否与梯度解释一致。四格都是双任务训练，该差值只回答混合训练内两个 Obs 开关的关系。单数据集收益另用相同口径的单任务结果报告；单 seed 对比只描述这组运行。

# PAW_USE_WEIGHT 训练轨迹记录方案

状态：已接入训练代码及 GRPO/GiGPO 的 paw_use_weight 启动脚本；以下描述当前实现。

## 使用方式

直接运行现有 `*paw_use_weight*.sh` 即默认开启，无需额外参数。基础 YAML 默认关闭，普通 PaW/GRPO/obs-only 脚本不默认开启；验证阶段不采集这套训练日志。

```bash
# 以当前 WebShop 3B 启动脚本为例：默认首次训练轮及每 10 轮采样最多 4 条。
bash examples/grpo_trainer/run_webshop_fix_goal_split_paw_use_weight_v1_qwen2.5_3b.sh

# 调整采样频率和条数：
PAW_TRAJ_LOG_FREQ=5 PAW_TRAJ_LOG_N=2 bash examples/grpo_trainer/run_webshop_fix_goal_split_paw_use_weight_v1_qwen2.5_3b.sh

# 关闭新增轨迹记录（不关闭原有 paw_use_examples.jsonl）：
PAW_TRAJ_LOG_ENABLED=False bash examples/grpo_trainer/run_webshop_fix_goal_split_paw_use_weight_v1_qwen2.5_3b.sh
```

不增加模型前向或生成。更新后的文件位于 `<trainer.default_local_dir>/<task>/paw_trajectory_samples/`，JSON 使用两空格缩进并保留中文。代码入口为 `paw_trajectory_logging.py`、`ray_trainer.py::_apply_paw_use_weight/_flush_paw_trajectory_samples` 和 rollout 的采样轮元数据采集。

## 1. 目标与现状

只在 `paw_use_weight` 系列启动脚本默认开启，保存少量完整训练轨迹，并能查看每一步真实下一观测的各片段 `r/q` 和 WM 训练状态。按用户要求，不输出乘法模式的 w_raw。

原有示例记录的局限与接入位置：

- `verl/trainer/ppo/paw_use_weight.py::compute_paw_use_token_q` 从有有效使用信号且满足最小片段数的行中随机采样。它记录单步而非完整轨迹；`segments` 是只保留两位小数的展示字符串。
- `verl/trainer/ppo/ray_trainer.py::_log_paw_use_examples` 按任务追加 `paw_use_examples.jsonl`，并尝试向 WandB/SwanLab 写展示内容；没有 `traj_uid`，无法可靠串联轨迹。
- 当前示例中的 `r` 是原始注意力排名；在 `reverse/shuffle/uniform` 对照中，它可能不同于实际映射到损失的排名。
- `_apply_paw_use_weight` 会 pop 注意力质量、片段映射、文本和失败标志。应在此处提取诊断，不能等训练结束后再恢复。
- 通用 `trainer.rollout_data_dir` 保存解码后的行数据，不能直接提供完整的片段诊断，也没有本方案所需的轨迹级采样。

## 2. 文件与记录粒度

建议沿用 checkpoint 根目录，新增独立子目录，保留原有示例文件：

```text
<trainer.default_local_dir>/
  <task>/                         # 混合训练：alfworld / webshop；单任务用规范化任务名
    paw_use_examples.jsonl        # 原有展示记录
    paw_trajectory_samples/
      manifest_<session_id>.json
      samples_<session_id>_g000020.json
      samples_<session_id>_g000040.json
```

每次采样写一个标准 JSON 文件，顶层为对象，`trajectories` 数组包含本次采样的完整轨迹，内部 `steps` 按 `step_idx` 排序。采用 `indent=2, ensure_ascii=False`，保留缩进和换行，不把整个对象压成一行。文件名只保留全局训练步 g，不记录任务更新序号 u，也不输出 task_update_step。`session_id` 每次启动唯一，避免 resume 后覆盖旧记录；同一步重新运行也可区分。先写临时文件再原子替换，避免半条 JSON。旧 `paw_use_examples.jsonl` 格式不变。

不在样本文件中输出 `traj_uid`：一条轨迹的全部步骤已放在同一对象内。程序内部仍使用现有 traj_uid 拼接轨迹和匹配后续读取，不能删除训练 batch 中的该字段。

任务更新计数仅在程序内部用于执行已有的按任务采样频率，不写进文件名或 JSON。删除日志字段不改变 trainer 已有的任务调度和 checkpoint 计数。

这里“更新一次”指 trainer 外层处理一个 dataloader batch 的完整训练轮次（采集 rollout、计算优势、调用 actor 更新），不是一次底层 optimizer.step。ray_trainer.py 每处理完一个 batch 将 global_steps 加 1；混合模式还把当前任务 completed_updates 加 1。epoch 则由 `(global_steps-1)//len(train_dataloader)` 计算，从 0 开始。当前单任务 WebShop 3B 脚本设置 train_data_size=16、train_batch_size=16，默认每 epoch 只有一个 batch，所以第 10 个训练 epoch 对应 global_step=10（training/epoch=9）。这种配置下，“每 10 轮训练”与“每 10 个 epoch”一致；如果以后一个 epoch 有多个 batch，两者就不再等价。混合训练的任务计数只统计该任务实际执行的轮次，两个任务交替时每个任务 10 轮对应约 20 个全局轮次。

轨迹完整性以环境 rollout 为准：终止和达到最大步数都保留最后一步；若源数据存在缺步，显式标注 `complete=false` 和缺失步骤，不能静默当成完整轨迹。候选池是本次 rollout 最终进入训练 batch 的轨迹；如果以后要审计被整组过滤掉的轨迹，需要另加过滤前采集点。

## 3. 记录字段

### 3.1 运行与轨迹

| 字段 | 内容 |
|---|---|
| `schema_version` | 首版为 1 |
| `run_id/session_id` | 实验标识与本次进程启动标识 |
| `task/global_step` | 任务名称与全局训练步；不记录 task_update_step |
| `instruction` | 环境任务目标原文 |
| `episode_reward/success/length` | 环境奖励、环境成功标志、实际轨迹长度；成功不能简单用 reward>0 推断 |
| `termination_reason/complete` | 环境终止、最大步数或未知，以及轨迹完整性 |
| `sampling` | 候选池大小、抽样种子、随机/成功/未成功/异常类别、实际抽样数 |
| `steps` | 全部真实交互步骤 |

manifest 只保存 schema_version、run_id、session_id 和 resume 来源。按用户偏好，不在新增记录（含 manifest）中输出 loss_form、weight_mode、mass_norm、beta；样本直接保存实际算出的排名和 q。算法配置仍由原训练配置管理，这套精简样本不承诺独立复算 q。不转存环境变量或包含访问凭据的完整配置。

### 3.2 每一步

| 字段 | 内容 |
|---|---|
| `step_idx/observation/next_observation` | 当前观测、执行动作后的真实观测；直接取 rollout 原文 |
| `policy_response/action` | 原始策略回复（含已有 think）与解析出的动作；排除后来追加的 WM 轮 |
| `done/action_valid` | 环境结束标志与动作有效性；无可用来源时为 null。不记录每步 training_reward 或 env_reward，奖励只在轨迹层保存 episode_reward |
| `wm.target_source` | 目标来源为真实下一观测；文本直接查看 next_observation，不重复保存 |
| `wm.selection` | eligible、selector score/threshold/kept、rollout 去重、trainer 去重、append keep |
| `wm.training` | mask_token_count、实际奖励自适应系数、总损失系数；不输出 exclusion_reasons |
| `paw_use.read_t1/read_t2` | 下一步/下两步动作及读取状态；不重复输出其 step_idx |
| `paw_use.status` | 片段信号有效或中性等状态；不输出排除原因列表，已有定位/对齐失败等原始标志可保留 |
| `paw_use.segments` | 下述结构化片段数组 |

`wm.training` 表示进入 WM 损失的资格，不能仅根据 q<1 宣称产生了梯度。CMAE/GCE 还会按更新时的 token 概率截断，概率大于门槛时没有该项梯度。首版不新增 actor 前向计算，因此不声称记录每个 token 实际梯度。

当前 GRPO 路径并不是将环境单步奖励直接作为该动作的独立训练分数：rollout 累加单步 rewards 得到 episode_rewards，EpisodeRewardManager 再据此构造各行奖励（可按 episode_lengths 归一化），之后 trainer 还可施加无效动作惩罚。按用户要求，日志只保留轨迹层的 episode_reward，不记录每步 training_reward 或 env_reward；这只是精简记录，不改变训练中的奖励与惩罚计算。GiGPO 另有根据环境 rewards 计算折扣回报的路径，不能与当前 GRPO 混淆。

当前 main_ppo 创建 EpisodeRewardManager 时明确传入 normalize_by_length=False，因此当前路径实际不按轨迹长度除：同一轨迹各行的基础分数均为该轨迹的总奖励。环境奖励取得位置是 rollout_loop.py 的 `next_obs, rewards, dones, infos = envs.step(text_actions)`；随后在 active_masks 上累加，并将单步 rewards 保存在 batch 中。训练分数经过可选无效动作惩罚后用于 GRPO 优势计算，组平均分还用于 PaW 奖励自适应系数；不是直接把奖励当作 loss 反向传播。

当前 WM 轮是在策略回复后追加真实观测作为监督答案；不能将其记录为模型自主生成的“预测观测”。首版不额外生成预测。若以后需要预测质量评估，另设低频、可关闭的生成诊断。

### 3.3 每个片段

| 字段 | 含义 |
|---|---|
| `segment_id/text` | 与目标 token 映射一致的片段编号及原文 |
| `target_token_count` | 该片段成功映射的监督 token 数 |
| `mass_t1/mass_t2` | 保留：两次读取的原始片段注意力总量；读取不存在为 null |
| `read_token_count_t1/read_token_count_t2` | 在对应读取端 prompt 中的片段 token 数 |
| `use_t1/use_t2` | 采用当前 mass_norm 后的两次使用量；不输出 use_combined |
| `rank_attention/rank_applied` | 原始注意力排名、经 weight_mode 对照变换后的实际排名 |
| `q` | GCE 模式实际分配的指数；不输出 w_raw，mult 模式不把乘法权重冒充 q |
| `key_t1/key_t2/is_key` | 与后续动作实体匹配的诊断标签；不代表真实因果重要性 |
| `mapping_status` | 片段对齐、合并或缺失状态 |

数值以计算结果精度写 JSON，不先四舍五入。没有有效排名时两个 rank 为 null，GCE 的实际中性 q 为 1；不能伪造 rank=0。缺失数值使用 null，禁止 NaN/Infinity。保留 locate_fail、align_fail、seg_truncated 等原始标志，不输出 exclusion_reasons。

GCE：`q = 1 - (1-q_min) * beta * rank_applied`。例如 q_min=0.3、beta=0.5、rank_applied=1 时，q=0.65。按用户偏好不输出 β，只记录实际计算的 q；q 没达到 q_min 也可能是正常预热结果。

按用户要求不输出 w_raw，mult 模式仅保留片段与注意力排名等诊断。其他不适用字段也可以省略，实际应该有值但来源缺失时才用 null。

### 3.4 字段的直观含义与精简决定

| 字段 | 直观含义与处理 |
|---|---|
| `traj_uid` | 内部用来判断哪些步骤属于同一条轨迹，避免串错；样本已按轨迹组织，不输出 |
| `env_reward` | 原始环境单步奖励；当前 GRPO 先累计为轨迹奖励再构造训练分数，首版不输出此字段 |
| `done` | 这一步后环境是否结束；true 不代表成功，达到 rollout 最大步数也不一定使环境 done=true |
| `selector_score` | 当前策略回复的平均负 log-prob，即不确定性分数；越大通常越不确定，用于选择 WM 样本，不是成功率或奖励 |
| `mask_token_count` | 保留：最终 WM mask 中有效 token 数，不等同于实际通过概率截断产生梯度的 token 数 |
| `reward_adaptive_coefficient` | 根据组平均奖励调整的 WM 系数：max(0, (R_max-组平均奖励)/R_max)；组表现越好，WM 强度越小，关闭自适应时为 1 |
| `exclusion_reasons` | 按用户要求删除，不记录此列表 |
| `loss_form/weight_mode/mass_norm/beta` | 算法设置和预热强度，按用户要求不输出 |
| `read_t1.step_idx/read_t2.step_idx` | 对应 t+1/t+2，本来就能从当前步骤推导，不输出 |
| `mass_t1` | 保留：下一步策略回复对这个真实观测片段的注意力总量，经探针对所选层、头及回复查询 token 平均后的值，不是奖励 |
| `use_combined` | 合并后的使用量，按用户要求不输出 |
| `w_raw` | mult 模式的原始乘法权重，按用户要求不输出 |
| `is_key` | 保留：片段是否与后续动作提及的实体匹配，例如片段 royal blue 对应 click[royal blue]；只是规则诊断，不是真实重要性标签 |

除明确删除的字段外，其余字段保留在候选设计中，用于说明作用；是否进一步精简可根据阅读需要决定。

片段数量应区分“原始切分段数”和“目标可映射段数”。未追加 WM 目标的步骤仍保留交互，但允许 segments=[]，标注未追加；若希望这些步骤也展示原始切分，可在已采样轨迹上调用同一环境切分函数，明确标为仅展示、未映射到训练目标。

## 4. 默认采样策略

这是轨迹抽样记录，不是保存所有训练轨迹。触发采样时，从当前任务本轮 rollout 最终进入训练 batch 的数据中，按内部 traj_uid 分组得到候选轨迹，再按下述策略挑选。对选中的轨迹，保留其全部实际交互步骤；未选中的轨迹不写入本套样本日志。终止和达到最大步数的轨迹都可进入候选池。被整组过滤掉、未进入最终训练 batch 的轨迹不在首版记录范围内。

- 每个任务每 10 次更新记录一次，并在该任务第一次更新记录一次。
- 每次最多 4 条完整轨迹：先均匀随机选 2 条，再从剩余轨迹补 1 条成功、1 条未成功；某类不足时从剩余池随机补齐，轨迹不重复。
- 抽样只依赖轨迹及结果，不能先要求存在有效 attention/q。这样能看到终止步、被筛掉的步骤和中性退化情形。
- 如需专门排障，可配置额外最多 1 条有定位/对齐异常的轨迹；默认关闭，并与正常样本区分。
- 使用独立记录 RNG，由 seed、任务和更新序号派生，不消费 `_paw_use_rng`、torch 或环境的随机状态。原有 examples 抽样也应与算法 shuffle RNG 分离，保证开关日志不会改变训练权重。
- 全轨迹保存，默认不截断文本、不存完整注意力矩阵、不重复保存每一步累计的完整 prompt。输入 prompt/token IDs 可设为额外调试选项，默认关闭；只有观测历史不足以精确重建实际 prompt 时，明确不承诺 token 级重放。

成功/未成功补样会影响分布，因此成功率、平均奖励等整体指标继续从全 batch 计算，不从样本日志估计。日志记录各采样类别供后续分析筛选。

## 5. 开关范围

配置键如下，均已支持：

```yaml
actor_rollout_ref.actor.paw.use_weight.trajectory_logging:
  enabled: false
  every_n_task_updates: 10
  log_first_update: true
  num_trajectories: 4
  num_random: 2
  extra_anomaly_trajectories: 0
  seed: 0
  include_prompt: false
  include_token_ids: false
```

基础 YAML 默认关闭。只在 GRPO/GiGPO 的 `*paw_use_weight*.sh` 实际训练入口中设 enabled=True，涵盖 v1/mult、不同模型尺寸以及 resume；包装脚本继承入口配置。提供 `PAW_TRAJ_LOG_ENABLED/PAW_TRAJ_LOG_FREQ/PAW_TRAJ_LOG_N` 环境变量，末尾 Hydra overrides 仍可覆盖。

运行时同时要求 paw.enabled、use_weight.enabled、trajectory_logging.enabled。普通 PaW、纯 GRPO、obs-only、验证阶段不写这套训练记录。混合训练按当前任务配置和独立 task update 计数执行，不只检查 global_step 的整除关系。

## 6. 接入点与开销

1. rollout 阶段在日志开启时保留 observation、next_observation、instruction、纯策略回复边界和终止原因，供训练 batch 关联；不得把全部轨迹的累计 prompt 复制保存。
2. trainer 获得 rollout 后，以 traj_uid 选定本次轨迹，后续所有诊断按 `(traj_uid, step_idx)` 关联。去重/筛选导致 WM mask 为零时保留交互行。
3. `_prepare_observation_masks` 保留采样行的实际去重和 selector 决策；仅有汇总数量不足以解释单行。
4. `_apply_paw_use_weight` 调用计算函数时按选定 ID 返回结构化诊断。沿用已有注意力探针，复用 use/rank/q 中间结果；必须在 pop 前保存需要的片段数据，只构造采样行的文本记录。
5. reward-adaptive 处理完成后根据最终 WM mask 补齐 mask_token_count、实际系数，不输出 exclusion_reasons。一次更新成功后由 trainer 主进程统一落盘，避免多 GPU 重复写。不可将旧 log-prob 冒充 actor 更新时的 WM 目标概率。
6. 本地带缩进的 JSON 为主数据。在线 logger 可继续保留原示例表，或从本次已采样轨迹生成少量摘要；新增摘要用文件名及轨迹数组下标定位，不输出 traj_uid，不上传整批长轨迹。
7. 记录失败时输出 warning 和失败计数，训练继续；写入严格 JSON，使用 `allow_nan=False`。按采样触发统计条数、文件字节数和耗时，先用短跑测量开销。

## 7. 实现验收

- 普通 PaW/GRPO/obs-only 脚本不产生新增目录；use_weight 脚本可开启与关闭，关闭后不走额外采集路径。
- 混合训练按任务每 10 次更新采样；resume 有独立 session_id，历史文件保留。
- 同轨迹步骤排序正确，最后一步真实观测和终止原因存在；中性/失败/筛选未保留的步骤仍能查看。
- 用现有计算结果核对 attention/reverse/shuffle/uniform 的 rank_applied 与 q/w；覆盖单片段、并列、缺 t+1/t+2、零使用量、对齐失败和截断。
- 开关轨迹记录及改变采样数不改变 shuffle 权重、训练随机状态或损失输入。
- 每步 mask_token_count/系数与实际最终 mask 一致；保留 mass_t1 和 is_key，不输出 exclusion_reasons、use_combined、w_raw。
- 奖励仅在轨迹层输出 episode_reward，不输出每步 training_reward 或 env_reward；每次最多采样 4 条，选中轨迹保留全部实际交互步骤。
- 文件可用严格 JSON 解析，采用两空格缩进和换行，缺失值为 null；不输出 traj_uid、loss_form、weight_mode、mass_norm、beta 和 read_t1/read_t2 的 step_idx；写盘失败不会中断训练。

首版实现完整轨迹、结构化片段、训练状态和独立采样；未实现逐 token 概率、实际梯度或额外 WM 预测生成。日志配置从 mixed checkpoint 的训练配置签名中排除，兼容引入本功能前的签名；更改日志开关、频率和条数不影响配置兼容性检查。

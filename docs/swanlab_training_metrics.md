当前[混合训练脚本](../examples/grpo_trainer/run_alfworld_webshop_paw_use_weight_v1_qwen2.5_1.5b.sh)使用 **SwanLab**，配置为 `trainer.logger='["console","swanlab"]'`、`SWANLAB_MODE=cloud`。它会上传实验配置、指标曲线、少量文本示例，以及 SDK 自动采集的运行信息。

本文按该脚本的默认设置说明：ALFWorld 和 WebShop 交替进行 GRPO + PaW use weight v1 训练。命令行覆盖参数后，应以实际配置为准。WM 指“世界模型”，在这里就是让同一个模型学习预测执行动作后的真实观测。

上传内容和记录频率如下。

| 内容 | 包含什么 | 记录时机 |
| --- | --- | --- |
| 实验信息、配置 | 项目名、实验名、`FRAMEWORK=verl`，以及解析后的完整训练配置：模型和数据路径、学习率、batch、环境、PaW 参数等 | 初始化时 |
| 训练指标 | 奖励、成功率、损失、长度、耗时、显存等数值 | 每个全局训练步结束时 |
| 验证指标 | 两个环境的成功率、评分等 | 第 19、20、39、40……步及最后一步；默认不在训练前验证 |
| PaW 文本示例 | 后续动作、观测片段、片段排名和 q 值 | 每个任务每完成 10 次更新，最多 4 条；有合适样本才记录 |
| SDK 环境信息 | 操作系统、Python 和依赖版本、主机名、工作目录、启动命令、Git 分支/提交/远端地址、硬件型号等 | 初始化时采集 |
| SDK 系统监控 | CPU/GPU 利用率、内存、显存等资源使用情况 | 独立于训练步，当前 SDK 默认每 10 秒采集 |
| SDK 终端日志 | 初始化 SwanLab 的进程后续输出的 stdout/stderr，包括其中打印的样本内容 | 运行过程中 |

SDK 自动采集项核对自训练环境 `paw310` 中的 SwanLab **0.10.1** 默认设置；实际内容还取决于 SDK 版本、设置及硬件支持。SDK 捕获的终端输出与启动脚本保存的整份 `train.log` 范围不同。

**判断训练有没有进步，先看两个环境的验证成功率。** 再结合训练成功率、观测预测概率、梯度和耗时，理解变化原因。单看 loss 下降不足以判断效果。

指标名中，`train/alfworld/`、`train/webshop/` 表示当前更新的任务，`val/` 表示验证。下面的训练指标表省略 `train/<任务>/` 前缀，例如 `actor/pg_loss` 的完整名称是 `train/alfworld/actor/pg_loss`。`mean/max/min/std` 分别表示平均值、最大值、最小值、标准差；token 可以理解成模型处理文本的基本单位。

全局进度单独记录，不加任务前缀。

| 指标 | 含义 |
| --- | --- |
| `training/global_step` | 已进行到第几个全局训练步；每步只更新一个任务 |
| `training/epoch` | 占位数据遍历轮数，从 0 开始；当前每轮只有一个 batch，因此基本随全局步递增 |
| `training/task_index` | 本步任务：0 为 ALFWorld，1 为 WebShop |
| `training/alfworld/steps`、`training/webshop/steps` | 对应任务累计完成的更新轮数，不是内部优化器步数 |

默认共训练 400 个全局步，两个任务各更新 200 次。新训练中奇数步更新 ALFWorld，偶数步更新 WebShop；两个任务的曲线因此交错出现。

验证指标最直接反映任务完成能力。

| 指标（完整名称） | 含义与读法 |
| --- | --- |
| `val/alfworld/success_rate`、`val/webshop/success_rate` | 验证任务成功率，范围 0～1；例如 0.7 表示 70%，越高越好 |
| `val/success_rate_sum` | 两个成功率直接相加，范围 **0～2**；例如 0.7 + 0.4 = 1.1 |
| `val/alfworld/<子任务>_success_rate` | ALFWorld 不同任务类型的成功率；只在有对应样本时出现 |
| `val/webshop/webshop_task_score (not success_rate)` | WebShop 原始购物匹配分，范围 0～1，反映商品满足需求的程度；部分匹配也可能有分 |
| `val/<任务>/text/test_score` | 验证奖励按展开后的交互步行取平均；当前成功奖励为 10、失败为 0，长轨迹占比更大 |
| `val/<任务>/text/tool_call_count/mean` | 每条轨迹平均调用环境/工具的次数 |

这里的 `text` 是占位数据的来源标签。`test_score` 与按轨迹计算的成功率统计口径不同，不能直接当成功率使用。

ALFWorld 的六种子任务为 `pick_and_place`（拿取并放置）、`pick_two_obj_and_place`（拿取两个物体并放置）、`look_at_obj_in_light`（在灯光下查看）、`pick_heat_then_place_in_recep`（加热后放置）、`pick_cool_then_place_in_recep`（冷却后放置）、`pick_clean_then_place_in_recep`（清洁后放置）。

训练奖励和成功率用来观察当前采样批次的表现。

| 训练指标后缀 | 含义与读法 |
| --- | --- |
| `episode/success_rate`、`episode/<子任务>_success_rate` | 本批轨迹的整体/分类成功率；训练采样会带来波动 |
| `episode/webshop_task_score (not success_rate)` | WebShop 本批轨迹的原始购物匹配分 |
| `episode/reward/{mean,max,min}` | 每条轨迹的环境总奖励，按轨迹去重统计；不含后加的无效动作惩罚 |
| `episode/length/{mean,max,min}` | 每条轨迹的交互步数；应结合成功率看，失败提前结束也可能使它变短 |
| `episode/tool_call_count/mean` | 每条轨迹平均调用环境/工具的次数 |
| `episode/valid_action_ratio` | 有效动作占比，越接近 1 越好 |
| `critic/score/{mean,max,min}`、`critic/rewards/{mean,max,min}` | 交互步训练行上的评分/最终学习奖励；当前包含无效动作每次扣 0.1，且未向奖励加入 KL，因此两组数值相同 |
| `critic/advantages/{mean,max,min}` | 动作相对同组其他轨迹的好坏信号，正值鼓励、负值抑制；平均接近 0 可能来自组内归一化 |
| `critic/returns/{mean,max,min}` | 算法内部使用的回报目标 |

**当前使用 GRPO，没有单独训练 critic。** `critic/score` 等名称沿用通用日志接口，仍然会出现；`critic/values`、`critic/vf_loss` 等价值网络指标在此配置下不产生。

策略损失描述“模型怎样调整动作生成方式”，不能直接当任务成绩。

| 训练指标后缀 | 含义与读法 |
| --- | --- |
| `actor/pg_loss` | GRPO 策略优化损失；受优势值和裁剪影响，不能简单认为越低越好 |
| `actor/entropy_loss` | 动作回复的平均熵；越大表示输出选择更分散，并非预测错误率 |
| `actor/entropy_bonus` | 训练时的熵奖励项，按熵系数 0.001 缩放后从损失中减去 |
| `actor/kl_loss`、`actor/kl_coef`、`actor/kl_penalty_scaled` | 当前策略偏离参考模型的程度、惩罚系数、缩放后的惩罚；默认系数 0.001 |
| `actor/policy_loss` | 策略侧合并损失：`pg_loss − 熵奖励 + KL惩罚` |
| `actor/ppo_kl` | 更新中策略相对本轮采样旧策略的近似偏移；与上面的参考模型 KL 含义不同 |
| `actor/pg_clipfrac`、`actor/pg_clipfrac_lower` | 常规策略裁剪、负优势双重裁剪生效的比例；用于检查更新幅度 |
| `actor/grad_norm` | 优化器步骤的梯度范数，用于观察梯度大小及异常 |
| `actor/lr` | 当前学习率 |
| `actor/optimizer_step_attempts`、`actor/optimizer_updates` | 本轮尝试/实际完成的优化器步数；梯度非有限时可能跳过更新 |
| `actor/ppo_mini_batch_size_per_rank`、`actor/ppo_micro_batch_size_per_gpu` | 每个并行进程的 mini batch、每张卡的 micro batch 大小 |
| `training/rollout_probs_diff_{mean,max,std}` | 推理引擎与 actor 重算的动作 token 概率差异；用于检查两种计算是否一致 |

观测预测相关指标说明“有多少内容在学、学得怎样”。这里的真实观测来自环境；模型在训练时学习给这些目标 token 更高的概率。

| 训练指标后缀 | 含义与读法 |
| --- | --- |
| `actor/world_model_loss` | WM 辅助损失；默认是带概率截断、q 调节和奖励自适应的 GCE，不能当普通交叉熵理解 |
| `actor/paw_loss_coefficient`、`actor/world_model_loss_scaled` | WM 总系数 λ（默认 1）及乘上 λ 后的辅助损失 |
| `actor/total_loss` | 最终优化目标：`policy_loss + world_model_loss_scaled` |
| `actor/paw_reward_coef_{mean,min,max}` | 奖励自适应系数：`max(0, (10 − 组平均奖励) / 10)`；组表现越好，WM 训练力度越小 |
| `actor/wm_obs_mean_log_prob`、`actor/wm_obs_mean_prob` | 真实观测 token 的平均 log 概率及其指数；后者是概率的几何平均，越高表示越容易预测这些目标 |
| `actor/wm_cmae_clip_ratio` | 目标概率 `p > 0.2`、因而不再贡献 WM 梯度的监督 token 比例 |
| `actor/wm_active_tokens`、`actor/wm_token_ratio` | WM 监督掩码选中的 token 数、占训练输入矩阵总位置数的比例（分母含 padding） |
| `observation/supervised_tokens` | 整批数据经筛选/去重后的 WM 监督 token 数；统计时尚未应用后续满奖励关闭处理 |
| `observation/missing_observation_rows`、`observation/action_no_eos_rows` | 缺少有效下一观测、动作回复未正常输出结束符的行数 |
| `observation/aux_empty_rows` | 没有追加有效观测监督的行数；也可能来自正常筛选，并不都表示错误 |
| `paw_filter/dedup_rows`、`paw_filter/dedup_ratio` | 去除的重复样本行数及比例 |
| `paw_filter/selector_kept`、`paw_filter/selector_ratio` | 不确定性筛选保留的行数、占可选行的比例；目标比例默认 0.75 |
| `paw_filter/selector_score_mean`、`paw_filter/selector_threshold` | 回复不确定性分数的均值、入选门槛；分数越高越优先选入 WM 训练 |
| `paw_filter/reward_zero_rows` | 因组奖励已满分而关闭 WM 监督的行数；触发时才出现 |

`wm_active_tokens` 包含之后被概率门槛截断的 token，名称中的 active 不代表每个 token 都产生梯度。`actor/*` 指标通常汇总各 micro batch 和 GPU 的结果，不能把其中的 token 数直接当整批总数。

**WM loss 下降可能来自预测变好，也可能来自监督减少、更多 token 被截断、奖励自适应系数降低。** 应同时看 `wm_obs_mean_prob`、`supervised_tokens`、`wm_cmae_clip_ratio` 和验证成功率。q 在预热中变化也会改变 loss 的尺度。

PaW use weight v1 根据后续动作对观测片段的注意力调整训练力度。`r` 是片段被关注程度的排名，范围 0～1；默认 `q = 1 − (1 − 0.3) × beta × r`。**q 不是概率：q 越小，对未被截断的目标 token 学得越用力；q=1 时回到普通 PaW 的 CMAE。**

| 训练指标后缀 | 含义与读法 |
| --- | --- |
| `paw_use/beta` | 使用加权的预热强度，默认从 0 逐渐升到 1 |
| `paw_use/q_token_mean`、`paw_use/lowq_token_ratio` | 已映射观测目标 token 的平均 q、其中 `q < 0.99` 的比例 |
| `paw_use/signal_row_ratio` | 已映射观测行中，有下一步读取且合并注意力非零的比例；不等于最终参与 WM 训练的比例 |
| `paw_use/neutral_row_ratio` | 有读取信号，但片段数不足而保持中性值的行比例；不包含所有 q=1 的情况 |
| `paw_use/t2_row_ratio` | 已映射观测行中，还能获得后两步历史读取信号的比例 |
| `paw_use/segments_per_obs` | 每个已映射观测平均有多少个片段 |
| `paw_use/obs_attn_mass_cur`、`paw_use/obs_attn_mass_hist` | 回复分配给当前观测、历史观测的注意力总量 |
| `paw_use/usage_top1_share` | 使用量最大片段占该观测总使用量的比例；越大表示注意力越集中 |
| `paw_use/t1_t2_spearman` | 后一步、后两步对片段的关注排名是否一致；越接近 1 越一致 |
| `paw_use/rank_ntok_spearman`、`paw_use/rank_pos_spearman` | 关注排名与片段 token 数、位置的相关程度，用于检查长度/位置偏向 |
| `paw_use/key_seg_ratio`、`paw_use/key_seg_rank` | 关键片段占比、关键片段的平均关注排名 |
| `paw_use/key_top1_hit` | 在包含关键片段的合格观测中，关注度第一名是关键片段的比例 |
| `paw_use/locate_fail_ratio`、`paw_use/tgt_align_fail_ratio` | 读取端片段定位失败、目标端 token 对齐失败的比例 |
| `paw_use/seg_truncated_ratio` | 尝试追加监督的行中，片段映射发生截断的比例 |
| `actor/paw_use_q_active_mean` | 通过概率门槛、仍参与 WM 学习的 token 的平均 q |
| `actor/paw_use_grad_ratio_vs_cmae` | 当前 WM 目标 token 的估计梯度总量相对普通 CMAE 的倍数；用于观察加权增强幅度 |
| `actor/paw_use_key_token_share`、`actor/paw_use_key_active_ratio` | 关键 token 占监督 token 的比例、关键 token 中通过概率门槛的比例 |
| `actor/paw_use_key_grad_share`、`actor/paw_use_key_grad_share_cmae` | 关键 token 在当前加权、普通 CMAE 下的估计梯度份额，可对比训练力度是否向关键内容倾斜 |
| `actor/paw_use_key_logprob`、`actor/paw_use_nonkey_logprob` | 关键/非关键观测 token 的平均 log 概率；越接近 0，目标概率越高 |

“关键片段”通过后续动作提及的实体与观测片段匹配得到，是诊断规则识别的内容。相关系数通常在 −1～1 之间；没有足够有效样本时，部分诊断指标不会记录。梯度诊断使用公式估计目标 token logit 的梯度，并非整个模型的参数梯度范数。

切换到 `PAW_LOSS_FORM=mult` 后，q 指标会换成 `paw_use/w_token_mean`、`paw_use/w_token_std`（原始权重均值/波动）、`actor/paw_use_w_active_mean`（通过门槛的 token 的原始平均权重）和 `actor/paw_use_w_norm`（梯度总量归一化因子）。默认 GCE 模式不记录这些 w 指标。

长度和性能指标主要用来排查回复过长、显存压力及速度变化。

| 训练指标后缀 | 含义与读法 |
| --- | --- |
| `prompt_length/{mean,max,min}`、`response_length/{mean,max,min}` | 输入、动作回复的 token 长度；动作回复含思考等原始回复内容，不含追加的 WM 预测轮 |
| `response_length/total_mean`、`response_length/wm_obs_mean` | 加入 WM 预测轮后的平均总回复长度、其中追加部分的平均长度 |
| `prompt_length/clip_ratio`、`response_length/clip_ratio` | 长度等于当前张量宽度的行比例；是粗略长度信号，不能当作准确的截断率 |
| `timing_s/<阶段>` | 阶段耗时，单位秒；`gen` 为生成及环境交互，`old_log_prob` 为旧策略概率重算，`ref` 为参考模型计算，`adv` 为奖励整理和优势计算，`update_actor` 为训练更新 |
| `timing_s/paw_use_probe`、`timing_s/paw_use_map` | 注意力探针、片段使用量映射的耗时；探针耗时包含在 `old_log_prob` 中 |
| `timing_s/{reward,testing,save_checkpoint,paw_trajectory_write}` | 奖励计算、验证、保存模型、写本地轨迹的耗时；对应操作执行时才出现 |
| `timing_s/step`、`perf/time_per_step` | 本步总耗时，包含本步发生的验证和保存，因此这些步会明显变慢 |
| `timing_per_token_ms/<阶段>` | 按代码中的 token 数折算的阶段耗时，单位毫秒/token；不是独立测量的模型延迟 |
| `perf/total_num_tokens`、`perf/throughput` | 本批输入与回复的有效 token 总数，以及 `总token数 / 总秒数 / GPU数`；不是纯生成吞吐 |
| `perf/mfu/actor` | 根据估计计算量得到的算力利用率，与系统监控中的 GPU 利用率口径不同 |
| `perf/max_memory_allocated_gb`、`perf/max_memory_reserved_gb` | PyTorch 已分配、已预留的显存峰值 |
| `perf/cpu_memory_used_gb` | 整台机器已使用的内存，不是单个训练进程的内存 |
| `global_seqlen/{min,max,minmax_diff,mean}`、`global_seqlen/{balanced_min,balanced_max}` | 各并行进程分配到的 token 总量，以及均衡后的最小/最大值；差距小有助于减少等待 |

文本示例记录在 `paw_use/alfworld/examples`、`paw_use/webshop/examples`，这里不加 `train/`。它们以 SwanLab 文本卡片展示：`step` 是轨迹内的交互步，`action_t1/action_t2` 是后一步/后两步动作，`key_seg_rank` 是关键片段排名，`segments` 包含真实观测片段及其 `r/q`，`*` 标记关键片段。**这些示例会把实际观测和动作文本上传。**

默认 `trainer.log_val_generations=0`，所以不记录验证文本卡片。设为正数后，会额外向 `val/generations` 写入少量 input、output 和 score。

完整训练轨迹样本保存在 `<trainer.default_local_dir>/<任务>/paw_trajectory_samples/`：默认每个任务首次更新、之后每 10 次更新保存最多 4 条。云端记录 `paw_trajectory/trajectories`（条数）、`paw_trajectory/file_bytes`（文件大小）和 `paw_trajectory/write_failures`（0 正常、1 失败），文件正文由仓库代码保存在本地。同样，本地 `paw_use_examples.jsonl` 保存文本示例副本，checkpoint 保存模型状态；训练代码没有把这些完整文件作为附件上传到 SwanLab。

以上依据[日志接口](../verl/utils/tracking.py)、[训练与验证循环](../verl/trainer/ppo/ray_trainer.py)、[通用指标计算](../verl/trainer/ppo/metric_utils.py)、[actor 损失与统计](../verl/workers/actor/dp_actor.py)和[PaW 使用权重诊断](../verl/trainer/ppo/paw_use_weight.py)整理，并与现有混合训练日志核对。完整轨迹格式另见[轨迹记录说明](paw_use_weight_trajectory_logging.md)。
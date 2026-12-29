# PaW 训练流程详解：以 ALFWorld + Qwen2.5-1.5B 为例

对应脚本：[examples/grpo_trainer/run_alfworld_paw_qwen2.5_1.5b.sh](../examples/grpo_trainer/run_alfworld_paw_qwen2.5_1.5b.sh)
相关文档：[paw_use_weight.md](paw_use_weight.md)（在本流程之上按注意力给世界模型损失加权，本脚本未开启）

> **版本说明**：本文基于 `verl-agent-wm` 分支 `a920f0c`（含 2026-10-01 的未提交改动）。代码按文件和函数名引用，不引用行号；代码继续修改后，个别细节可能变化。
> 文中的真实样本来自一次 PaW 模型的 rollout 导出（`outputs/e1/pilot/raw/steps_paw.jsonl`，由 `analysis/e1_token_map/step1_rollout.py` 生成，两者都只在本地，未纳入版本库）。

---

## 1. 一句话版本

用 **GRPO + PaW** 在纯文本版 ALFWorld 上训练 Qwen2.5-1.5B-Instruct 智能体。PaW 让同一个模型同时学两件事：

- **学做动作**：强化学习的策略损失；
- **学预测环境**：在动作之后预测环境返回的下一个观测 o<sub>t+1</sub>（世界模型辅助损失）。

两个损失在同一次前向里联合优化。

---

## 2. 脚本启动阶段

| 步骤 | 作用 |
|---|---|
| `ulimit -u/-n` | 放宽进程数和文件句柄上限：Ray 会拉起约 190 个环境 actor 进程 |
| `EXPERIMENT_NAME` | `grpo_paw_alfworld_cmae0.2_selector{比例}_{时间戳}`，比例由环境变量 `PAW_SELECTION_RATIO` 控制，默认 0.75 |
| `source setup_tmpdir.sh` | 把 `TMPDIR` 指到 `/dev/shm/${USER}_${TIMESTAMP}`（/home 是 JuiceFS，mmap 的文件可能触发 SIGBUS）；启动时清理以前残留的目录，退出时用 `trap` 删除 |
| `prepare.py` | 生成 16 条训练、128 条测试的**占位** parquet（借用本地 `/mnt/Datasets/geometry3k` 的条目，prompt 内容为空）。它只决定 batch 大小，真正的任务全部来自 ALFWorld 环境 |
| `CUDA_VISIBLE_DEVICES=6,7` | 使用 2 张卡 |
| `python3 -m verl.trainer.main_ppo ...` | 用 Hydra override 覆盖 [ppo_trainer.yaml](../verl/trainer/config/ppo_trainer.yaml) 的默认值 |

---

## 3. 初始化

入口：[main_ppo.py](../verl/trainer/main_ppo.py) 的 `TaskRunner.run`。

1. **Ray**：初始化时给 32 个 CPU（`RAY_NUM_CPUS`）。整个控制流（包括优势计算）在 `TaskRunner` 这个 actor 里运行。
2. **环境**（[env_manager.py](../agent_system/environments/env_manager.py) 的 `make_envs`）：
   - 训练：16 × 8 = **128 个并行环境**，每个是一个 0.1 CPU 的 Ray actor。种子为 `seed + i // 8`（[alfworld/envs.py](../agent_system/environments/env_package/alfworld/envs.py) 的 `_env_seeds`），所以**每 8 个环境同种子、玩同一局游戏，这 8 个就是一个 GRPO 组**。每个训练 step reset 一次，各组按自己的种子顺序取下一局。
   - 验证：128 个环境，数据为 `valid_seen`（同分布），种子为 1000+i；每个 actor 托管 2 个环境以节省内存。
3. **Worker**（两张卡上共置）：
   - `ActorRollout`：FSDP 训练与 vLLM 推理共用一张卡，TP=1，vLLM 占 40% 显存；
   - `RefPolicy`：冻结的初始模型，因为 `use_kl_loss=True` 才需要；
   - GRPO 不需要 Critic。
4. **步数**：16 条占位数据配 batch 16，每个 epoch 只有 1 个 global step，`total_epochs=160` 即**共 160 个训练 step**；一个 global step 内可以有多次参数更新，见 §3.1。

### 3.1 采样 batch、PPO batch 与 step 的关系

以下对比本文的 ALFWorld PaW 脚本与 [WebShop PaW 脚本](../examples/grpo_trainer/run_webshop_fix_goal_split_paw_qwen2.5_1.5b.sh)，按默认配置、2 张 GPU、`use_dynamic_bsz=False` 说明：

| 参数 | ALFWorld | WebShop | 作用 |
|---|---:|---:|---|
| `train_data_size` | 16 | 16 | 占位数据条数；脚本同时设 `data.train_batch_size=16`，每轮采样 16 个任务组 |
| `group_size` | 8 | 8 | 传给 `env.rollout.n`，同一任务组采样 8 条轨迹，用于 GRPO 组内比较 |
| `ppo_mini_batch_size` | 256 | 64 | 一个完整 mini-batch 在所有 GPU 上合计的样本数，处理完后更新一次参数 |
| `ppo_micro_batch_size_per_gpu` | 32 | 8 | 每张 GPU 一次前向、反向处理的样本数，通过梯度累积组成 mini-batch |

**128 条轨迹不等于 128 条训练样本**：每轮采样 `16 × 8 = 128` 条轨迹，随后把每条轨迹的有效环境步展开成样本。因此样本数约为 `128 × 平均轨迹步数`，再经 `adjust_batch` 补齐。ALFWorld 的 mini-batch 为 256，超过轨迹数 128，并不矛盾。

完整 mini-batch 的梯度累积次数为 `mini_batch_size / (GPU 数 × micro_batch_size_per_gpu)`：ALFWorld 是 `256 / (2 × 32) = 4`，WebShop 是 `64 / (2 × 8) = 4`。这里无需再乘 `group_size`，组扩展已经在环境采样时完成，模型侧 `actor_rollout_ref.rollout.n=1`。

采样规模相同不要求 PPO batch 相同。WebShop 的 prompt 上限为 4096，ALFWorld 为 2048，更长的输入通常需要更小的 micro-batch 以控制显存；两者最大轨迹步数也不同（15 / 50），展开后的样本量会不同。这是配置差异的合理解释，脚本未注明选择这些数值的确切原因。micro-batch 主要影响显存和吞吐；mini-batch 还影响每次更新聚合的样本数，以及同一批样本上的更新次数。

**epoch 和 step 要区分计数层级**：

- **训练 epoch**：遍历一次占位数据。两个脚本都是 16 条数据、batch 16，所以每个 epoch 只有 **1 个 global step**，160 epoch 对应 160 个 global step。
- **global step**：日志中的 `global_steps`，表示一次完整的“采样 → 奖励和优势计算 → PPO 更新”流程，不等于一次参数更新。
- **optimizer step**：一个 mini-batch 处理完后的参数更新。默认 `ppo_epochs=1`，设补齐后的样本数为 `N`，每轮 ALFWorld 更新 `⌈N / 256⌉` 次，WebShop 更新 `⌈N / 64⌉` 次；最后不足一个 mini-batch 时也会更新。
- **micro-batch**：一次前向、反向计算，累积梯度，不单独增加 optimizer step。

例如两者某轮都得到 1280 条样本，则各自仍是 1 个 global step，但 ALFWorld 内部更新 5 次，WebShop 更新 20 次。普通监督训练中 `global_step` 常按 optimizer 更新计数，本项目按采样训练轮次计数，不能直接用日志 step 数代替参数更新次数。

---

## 4. 一个训练 step 的完整流程

入口：[ray_trainer.py](../verl/trainer/ppo/ray_trainer.py) 的 `RayPPOTrainer.fit`。

```
16 条占位 prompt ─repeat×8─▶ 128 个环境 reset
 ├─① 多轮交互（≤50 步）：构造 prompt → vLLM 采样 → 解析 <action> → env.step     §4.1
 │     [PaW] 去重 + 不确定性 top 75% 筛选 → 在回答后拼接"预测下一观测"轮        §4.2–4.3
 ├─② 每个有效环境步 = 1 条训练样本，补齐到 64 的倍数                              §4.4
 ├─③ [PaW] 构造 world_model_mask                                                   §4.4
 ├─④ 重算 old_log_prob / ref_log_prob（预测轮 token 不参与前向）                    §4.5
 ├─⑤ 奖励 + GRPO 优势                                                              §4.6
 ├─⑥ Actor 更新：PPO-clip + KL + 熵 + CMAE 世界模型损失                            §4.7
 └─⑦ 每 10 step：验证 + 存 checkpoint                                              §4.8
```

### 4.1 多轮 rollout

实现：[rollout_loop.py](../agent_system/multi_turn_rollout/rollout_loop.py) 的 `TrajectoryCollector.vanilla_multi_turn_loop`。每一步对 128 个环境同时：

- **构造 prompt**（[prompts/alfworld.py](../agent_system/environments/prompts/alfworld.py)）：任务描述、最近 2 步的（观测, 动作）历史（t=0 时没有）、当前观测、可执行动作列表；要求先写 `<think>…</think>`，再写 `<action>…</action>`。prompt 上限 2048 token，`truncation='error'`，超长会直接报错。
- **生成**：vLLM 采样，temperature=1.0，回答最多 512 token；同时返回每个 token 的采样 log-prob（`rollout_log_probs`，PaW 筛选要用）。
- **解析动作**（[alfworld/projection.py](../agent_system/environments/env_package/alfworld/projection.py) 的 `alfworld_projection`）：取 `<action>` 里的内容。缺 `<think>` 或 `<action>` 标签、或者含中文字符，记为**格式非法**（`is_action_valid=0`，之后扣 0.1 分）。格式合法但不在可执行列表里的动作不扣分，环境会返回 "Nothing happens."。
- **奖励**：`10 × won`（`alfworld/envs.py` 的 `compute_reward`），只有完成任务的那一步是 10。奖励如何分到训练样本上见 §4.6。
- **整批同步推进**：每一步都对全部 128 个环境构造 prompt、生成、`envs.step`，**已结束的环境也不跳过**：
  - 环境接口要求一次给齐 128 个动作（`AlfworldEnvs.step` 中的 assert），每一行也固定对应一个环境；
  - 对已结束的游戏，TextWorld 只是把上一步的结果原样复制回来（`textworld/envs/batch/batch_env.py` 中的 "Copy last state over"），不会真正执行；
  - 每步开头记录 `active_masks`，收集数据时（`gather_rollout_data`）只保留还在进行的行。

  这种写法继承自上游 verl-agent，好处是 batch 大小固定、下标始终与环境对应，代价见 §6.7。128 个环境全部结束或到 50 步时退出循环。

### 4.2 PaW 筛选：哪些转移要做世界模型监督

实现：`TrajectoryCollector._compute_wm_append_keep_mask`（仅训练时）。

**转移是什么。** 轨迹的每一步产生一个 (prompt+回答, 下一观测)。下面是一条成功轨迹（任务 *put a bread in microwave*）。NLL 是整段回答 token 的平均负 log-prob，越大说明模型越拿不准：

| t | 回答（截断） | 下一观测 o<sub>t+1</sub> | NLL |
|---|---|---|---|
| 0 | `<think>…bread is likely in the countertop 1 or the coffeemachine 1…</think><action>go to countertop 1</action>` | You arrive at countertop 1. On the countertop 1, you see a bread 2, a lettuce 1, a mug 1, and a plate 1. | 0.196 |
| 1 | `…<action>take bread 2 from countertop 1</action>` | You pick up the bread 2 from the countertop 1. | 0.031 |
| 2 | `…<action>go to microwave 1</action>` | You arrive at microwave 1. The microwave 1 is closed. | 0.061 |
| 3 | `…<action>heat bread 2 with microwave 1</action>` | You heat the bread 2 using the microwave 1. | 0.065 |
| 4 | `…<action>open microwave 1</action>` | You open the microwave 1. The microwave 1 is open. In it, you see nothing. | 0.192 |
| 5 | `…<action>move bread 2 to microwave 1</action>` | You move the bread 2 to the microwave 1.（任务完成） | 0.129 |

**筛选在"同一步、跨环境"的范围内进行**，不是沿一条轨迹挑，也不是在整个 batch 上全局挑。该函数在 rollout 循环的**每一步内部**调用：第 t 步时 128 个环境各产出一个转移，只在这 128 个里：

1. **去重**：对（prompt+回答的 token, 下一观测文本）做 SHA1，完全相同的只留一个。同组 8 个环境在 t=0 时 prompt 完全一样，偶尔会采到一模一样的回答。
2. **打分**：`score = 整段回答（think + action + EOS）的平均负 log-prob`，用的是 vLLM 采样时返回的 log-prob，不只看 `<action>` 里的几个 token。
3. **取前 75%**：保留 `int(去重后行数 × selection_ratio)` 个分数最高的（128 行时为 96 个），立刻给它们拼接预测轮（§4.3），再进入第 t+1 步。

示例：导出中 10 个环境在 t=1 时的排序（10 × 0.75，保留 7 个）：

| NLL | 动作 → 下一观测 | 结果 |
|---|---|---|
| 0.251 | go to armchair 1 → You arrive at armchair 1. On the armchair 1, you see a pillow 1. | 保留 |
| 0.125 | go to sidetable 1 → You arrive at sidetable 1. On the sidetable 1, you see a box 2, … | 保留 |
| 0.117 | go to sidetable 3 → You arrive at sidetable 3. On the sidetable 3, you see a newspaper 3, … | 保留 |
| 0.095 | go to countertop 1 → You arrive at countertop 1. On the countertop 1, you see a dishsponge … | 保留 |
| 0.072 | go to diningtable 1 → You arrive at diningtable 1. On the diningtable 1, you see a apple 3, … | 保留 |
| 0.065 | go to countertop 1 → You arrive at countertop 1. On the countertop 1, you see a candle 3, … | 保留 |
| 0.061 | go to toilet 1 → You arrive at toilet 1. On the toilet 1, you see a cloth 1. | 保留 |
| 0.060 | take spraybottle 1 from dresser 1 → You pick up the spraybottle 1 from the dresser 1. | 丢弃 |
| 0.044 | open fridge 1 → You open the fridge 1. The fridge 1 is open. In it, you see a lettuce … | 丢弃 |
| 0.031 | take bread 2 from countertop 1 → You pick up the bread 2 from the countertop 1. | 丢弃 |

被丢弃的多是模型很笃定的步（东西就在眼前，直接拿起来），保留的是模型在犹豫的步（该去哪找东西）。设计意图是把世界模型的学习集中在策略不确定的地方。

> **已知问题**：已结束环境的行也会参与这一步的排序，导致实际保留率不严格等于 75%，见 §6.6。

### 4.3 拼接预测轮与两个 mask

实现：`TrajectoryCollector._append_observation_prediction`（预测轮的 token 由 `_build_llm_predict_turn_ids` 按 tokenizer 自身的 chat template 构造）。

对被选中、且回答以 EOS 正常结束的样本（被截断到 512 token 的跳过），在动作后面追加一轮对话：user 从 20 种问法中随机选一种，并附上 "Do not think. Directly output the observation."；assistant 回答环境返回的**原始观测**（anchor，不含模板和历史）。

下面是在 §4.2 表中 t=0 那条样本上实际运行该函数（Qwen2.5 tokenizer）得到的回答区，共 140 个位置：

```
pos        attn wm_obs wm_loss  content
[0,67)       1    0      0      <think>…</think>\n\n<action>go to countertop 1</action><|im_end|>
[67,96)      1    1      0      \n<|im_start|>user\nFrom this context and action, predict the result.\n
                                Do not think. Directly output the observation.<|im_end|>\n<|im_start|>assistant\n
[96,136)     1    1      1      You arrive at countertop 1. On the countertop 1, you see a bread 2,
                                a lettuce 1, a mug 1, and a plate 1.<|im_end|>\n
[136,140)    0    0      0      <|endoftext|> x4 (padding)
```

（wm_obs 即 `wm_obs_mask_resp`，wm_loss 即 `wm_loss_mask_resp`，形状都与 `responses` 相同）

**`wm_obs_mask_resp`：标出"不是策略自己生成的 token"**

- 覆盖整个追加轮 [67,136)：提问模板 + 环境的真实观测。
- 作用：把这些 token 排除在策略那一侧之外。PPO 损失、KL 损失、熵奖励都乘了 `1 − wm_obs_mask_resp`（[dp_actor.py](../verl/workers/actor/dp_actor.py) 的 `DataParallelPPOActor.update_policy`），最后只剩 [0,67) 的 67 个 token；训练端的熵指标和 rollout/actor 概率差指标同样排除它们。
- 为什么：这些文字是拼上去的，不是模型采样出来的动作。如果不排除，在一个优势 A=+3.87 的成功步里（§4.6），PPO 会去提高提问模板和环境观测这些文字的概率，把强化学习信号用错了地方。
- `_strip_wm_for_logprob` 也按这个 mask 决定算 old/ref log-prob 时剥掉哪些 token（§4.5）。

**`wm_loss_mask_resp`：标出"世界模型要学着预测的 token"**

- 只覆盖观测答案 [96,136)，包括结尾的 `<|im_end|>\n`。
- 作用：trainer 在它前面补上 prompt 长度的 0，得到 `world_model_mask`；再经过去重、筛选、全成功组清零（§4.4、§4.7），交给 [core_algos.py](../verl/trainer/ppo/core_algos.py) 的 `compute_world_model_loss`，决定哪些位置计算 CMAE 损失。
- 提问部分不当作目标：它是固定模板，不需要模型学会说出这个问题。这和 SFT 只训练 assistant 回复、不训练 user 提问是同一个道理。

**三段各自参与的损失：**

| 段 | 策略损失（PPO/KL/熵） | 世界模型损失 |
|---|---|---|
| 动作 [0,67) | ✓ | ✗ |
| 提问 [67,96) | ✗ | ✗（只作为上下文） |
| 观测 [96,136) | ✗ | ✓ |

补充：

- 两段追加内容的 attention 都是 1：更新模型时，观测 token 要能看到前面的 prompt、动作和提问，才能据此预测。
- 因为是因果注意力，追加轮在动作之后，不影响动作 token 的 log-prob，所以一次前向就能同时算两种损失。
- 位置对齐：位置 t 的输出预测的是第 t+1 个 token，所以损失里用 `world_model_mask[:, 1:]` 对齐 `full_log_prob[:, :-1]`。观测的第一个词 "You" 由提问末尾 `assistant\n` 那个位置预测。

### 4.4 Trainer 端整理

- `gather_rollout_data`：**每个有效的环境步是一条训练样本**，最多 128 × 50 = 6400 条，每条都带着整局的 episode 奖励（§4.6）。
- `adjust_batch`（[multi_turn_rollout/utils.py](../agent_system/multi_turn_rollout/utils.py)）：随机复制一些样本，把总数补到 64（= 32 micro-batch × 2 卡）的倍数。
- `fit` 中构造 `world_model_mask = [prompt 全 0, wm_loss_mask_resp]`，再按完整 token 序列去重一次，并应用 §4.2 的筛选结果。
- `balance_batch=True`：按 token 数在两张卡之间重排样本。

### 4.5 重算 old/ref log-prob：剥离预测轮

实现：[ray_trainer.py](../verl/trainer/ppo/ray_trainer.py) 的 `_strip_wm_for_logprob` / `_restore_attention`。

**old/ref log-prob 是什么，只用在哪：**

- `old_log_prob`：本轮更新前的策略给每个回答 token 的 log-prob，PPO 用它算比值 π<sub>θ</sub>/π<sub>old</sub>。vLLM 采样时其实给过一次，但 vLLM 和训练侧 FSDP 的数值有细微差异，所以 verl 用训练侧模型重算一遍。
- `ref_log_prob`：冻结的初始模型给的 log-prob，用于 KL 损失。
- 两者**只在动作 token 上用**（PPO 和 KL 都乘了 §4.3 的 mask）。世界模型损失是监督损失，只需要更新时当前模型的 log-prob，用不到 old/ref。§4.3 的例子里预测轮有 69 个 token，和动作 token（67 个）差不多，算它们的 old/ref log-prob 完全是浪费。

**把 attention 置 0 为什么能省计算：** 脚本开了 `use_remove_padding=True`。前向之前，`unpad_input` 会**直接删掉** attention=0 的位置，再把所有行首尾相接拼成一条长序列（flash-attn varlen，见 `dp_actor.py` 的 `_forward_micro_batch`）。所以临时把预测轮的 attention 置 0，这些 token 就根本不进入前向；算完立刻恢复原来的 mask，后面更新模型时照常看到完整序列。一个 step 有几千行，old 和 ref 各算一遍，省下的计算量很可观。

**"逐位一致"：** 因果注意力下，每个 token 只看自己和前面的 token。预测轮全在动作之后，有没有它，动作 token 的计算过程完全一样，得到的是**完全相同的数**（每一位都一样，不是近似相等）。代码注释说在 Qwen2.5-1.5B + bf16 + flash-attn varlen 上验证过。也就是说，这一步只省算力，不影响训练结果。

更新模型时不能这样剥：世界模型损失要在观测 token 上求梯度，必须完整前向。只有全成功的组（系数 c<sub>g</sub>=0，§4.7）会在更新时剥掉，因为这些行的世界模型损失本来就是 0。

**保留预测轮第一个 token 的细节：** 剥离时会保留预测轮的第一个 token（`\n`）。拼成长序列后，每个位置的"标签"是序列里的下一个 token（`torch.roll(-1)`），所以每行最后一个 token 的标签会变成下一行的第一个 token。代码注释说，保留一个 token 是为了让这个跨行错位落在预测轮里，而不是落在动作的最后一个 token 上。不过按对齐关系推算：位置 p 的输出对应的是第 p+1 个 token 的 log-prob，即使全部剥掉，错位的也只是"预测轮第一个 token"那一格，而那一格本来就被 mask 掉了，动作的 `<|im_end|>` 不受影响。所以这是一个偏保守的做法，每行多算 1 个 token，不影响结果。

### 4.6 奖励与 GRPO 优势

奖励要分三层看。以 §4.2 的成功轨迹为例：

| t | 动作 | 环境返回的这一步奖励 | 训练实际用的分数 |
|---|---|---|---|
| 0 | go to countertop 1 | 0 | 10 |
| 1 | take bread 2 from countertop 1 | 0 | 10 |
| 2 | go to microwave 1 | 0 | 10 |
| 3 | heat bread 2 with microwave 1 | 0 | 10 |
| 4 | open microwave 1 | 0 | 10 |
| 5 | move bread 2 to microwave 1 | **10**（任务完成） | 10 |

1. **环境层**：环境每步返回 `10 × won`，只有完成任务的 t=5 是 10，其余都是 0。
2. **样本层**：rollout 把每步奖励累加成整局奖励（成功 10、失败 0），再**复制给这条轨迹的每一步**（`gather_rollout_data`）。所以成功轨迹的**每一步**都拿到 10，包括 t=0 的 "go to countertop 1"，不只是最后一步。每一步再单独扣自己的格式分：`score = 整局奖励 − 0.1 × 本步格式非法`（[reward_manager/episode.py](../agent_system/reward_manager/episode.py) 的 `EpisodeRewardManager`，以及 `ray_trainer.py` 的 `apply_invalid_action_penalty`）。
3. **token 层**：GRPO 先把每步的分数在组内归一化成一个优势值 A，再**广播到这一步回答的所有 token**（`core_algos.py` 的 `compute_grpo_outcome_advantage`）。`<think>` 里的推理、`<action>` 里的动作、结尾的 `<|im_end|>` 用的是同一个 A，**think 和 action 没有区别**。预测轮 token 在张量里也带着 A，但会被 §4.3 的 mask 排除。

**GRPO 的分组与归一化：**

- 按 `uid` 分组，即同一局游戏的 8 条轨迹。
- `compute_mean_std_cross_steps=True`：在组内**所有 step 样本**上算均值和标准差，`A = (score − mean) / (std + 1e-6)`。

数值例子：同一局的 8 条轨迹，2 条成功（8 步、12 步），6 条失败（各 50 步），共 320 个 step 样本，组均值 0.625，标准差 2.42：

- 成功轨迹的 20 个 step：A = (10 − 0.625) / 2.42 ≈ **+3.87**，回答里每个 token（包括 think）都被加强；
- 失败轨迹的 300 个 step：A ≈ **−0.26**，每个 token 都被轻微压低。

如果 8 条轨迹结果完全相同（全成功或全失败），A 只剩格式惩罚带来的差异，而且因为 std 很小会被放大。所以训练初期，格式是策略的主要学习信号。

每行的组均值同时输出为 `wm_ep_group_mean`，给 §4.7 的奖励自适应系数使用。注意它是按 step 加权的均值，不等于组内成功率，见 §6.5。

### 4.7 Actor 更新：联合损失

实现：`dp_actor.py` 的 `DataParallelPPOActor.update_policy`。

```
L = PPO-clip(ε=0.2, dual-clip 3) − 0.001·熵 + 0.001·KL_low_var(π‖π_ref)    ← 仅动作 token
  + 1.0 · L_WM

L_WM = token-mean_{观测 token}[ c_g · (1 − p) · 1(p ≤ 0.2) ]                ← compute_world_model_loss
c_g  = max(0, (R_max − 组均值) / R_max),  R_max = 10（ALFWorld）            ← reward_adaptive
```

- **CMAE**（clipped MAE）：`1 − p` 的梯度等于交叉熵梯度乘以 p，再加上 p>0.2 的截断。效果是：已经学会的 token（p>0.2）不再推；完全猜不到的 token（p≈0）梯度也很小；主要学"有点把握但还不够"的 token。它比交叉熵温和得多，对策略的干扰更小。token-mean 的分母包括全部观测 token（含被截断、不产生梯度的）。
- **奖励自适应**：组内全失败时 c≈1，世界模型损失满权重；全成功时 c=0，这些行的观测 token 在更新时直接从前向中剥离（`fit` 中的 `zero_wm_coef_rows`）。c 只截断下界，组均值因格式惩罚略小于 0 时，c 会略大于 1。`R_max` 按环境登记在 `ray_trainer.py` 的 `ENV_MAX_REWARDS` 中。
- **批次与优化器**：全局 mini-batch 256（每卡 128），micro-batch 32，梯度累积 4，`ppo_epochs=1`，所以一个训练 step 内大约做 `样本数 / 256` 次参数更新。lr 固定 1e-6（无 warmup），梯度裁剪 1.0，weight decay 0.01。

### 4.8 验证与保存

- **验证**：每 10 step 一次，以及最后一步；训练前不验证。128 个验证环境，T=0.4 采样，**不拼接预测轮**。主要看 `val/success_rate` 以及 6 类任务各自的成功率（`val/pick_and_place_success_rate` 等）。
- **Checkpoint**：每 10 step 存到 `checkpoints/verl_agent_alfworld_qwen2.5_1.5b/<EXPERIMENT_NAME>/global_step_N`，保留最近 5 个。
- **PaW 相关指标**：

| 指标 | 含义 |
|---|---|
| `actor/world_model_loss` | 世界模型损失（乘 `loss_coefficient` 之前） |
| `actor/wm_obs_mean_prob` | 观测 token 的几何平均预测概率（exp(平均 log-prob)） |
| `actor/wm_cmae_clip_ratio` | p>0.2、已不产生梯度的观测 token 比例 |
| `actor/paw_reward_coef_mean` | 奖励自适应系数 c 的均值 |
| `paw_filter/selector_ratio` | 有效样本中实际被选中的比例（见 §6.6） |
| `paw_filter/dedup_ratio` | 因去重被排除的比例 |
| `paw_filter/reward_zero_rows` | 因 c=0 被剥离的行数 |
| `episode/valid_action_ratio` | 格式合法的步数比例 |

---

## 5. 关键数字一览

| 项 | 值 |
|---|---|
| 训练并行环境 | 16 组 × 8 = 128 |
| 每局最大步数 | 50 |
| 训练 step 总数 | 1 × 160 epoch = 160 |
| 每个 step 的样本数 | 有效环境步数之和（≤ 6400），补齐到 64 的倍数 |
| 参数更新 | 全局 mini-batch 256，micro-batch 32/卡，1 个 PPO epoch |
| 生成长度 | prompt ≤ 2048，回答 ≤ 512 |
| 采样温度 | 训练 1.0，验证 0.4 |
| PaW | `selection_ratio` 0.75，CMAE 阈值 0.2，`loss_coefficient` 1.0，`reward_adaptive` 开 |
| 验证 / 存档频率 | 每 10 step |

---

## 6. 已知问题与注意事项

1. **WANDB_API_KEY 硬编码在脚本里**（同目录下其他 PaW 脚本也有）。建议改为从环境变量读取；推送到公开仓库前，需要从提交历史中清除并更换 key。
2. **脚本不能带参数运行**：`ENGINE=${1:-vllm}` 和末尾的 `$@` 会把同一个参数既当成 ENGINE、又当成 Hydra override 传进去。例如 `bash run.sh vllm` 时，Hydra 会解析 `vllm` 失败。要改配置需直接修改脚本。
3. **自动续训不生效**：实验名带时间戳，每次运行的 checkpoint 目录都不同，`resume_mode=auto` 永远找不到旧的 checkpoint。续训需要固定实验名，或改用 `trainer.resume_mode=resume_path` 加 `trainer.resume_from_path=...`。
4. **`train.log` 不会写入**：脚本创建了 `OUTPUT_DIR` 和 `LOG_FILE`，但 nohup 那段被注释，日志实际只在终端和 wandb 里。
5. **组均值按 step 加权**：GRPO 的组统计跨 step 计算，长轨迹（通常是失败的）样本更多、权重更大，所以 `wm_ep_group_mean` 不等于组内成功率。例如 4 条成功各 10 步、4 条失败各 50 步：step 加权均值为 400 / 240 ≈ 1.67（c ≈ 0.83），而按轨迹算的均值是 5（c 应为 0.5）。这同时影响优势归一化和 PaW 系数 c。
6. **筛选时已结束环境也参与排序**：§4.2 的筛选函数拿到的是完整的 128 行，没有收到 `active_masks`，分不清哪些行已经结束。这些行最后都会被丢掉，参与排序没有好处，只会挤占名额。
   - 名额按全部行算：K = int(0.75 × 去重后行数)。例如某一步 100 个环境已结束、28 个还在进行，K = 96：若已结束行的 NLL 普遍更低，28 个进行中的行全部入选（100%）；若普遍更高，96 个名额全被已结束的行占满，进行中的行一个都没选上（0%）。
   - 偏差随训练漂移：训练初期大多数环境跑满 50 步，影响小；后期成功的环境早早结束，偏差越来越大。所以 `selection_ratio=0.75` 实际执行的比例并不固定，真实值看 `paw_filter/selector_ratio`。
   - 修复思路（尚未实施）：把 `active_masks` 传进 `_compute_wm_append_keep_mask`，排序和去重前排除已结束的行：

     ```python
     # vanilla_multi_turn_loop 中
     wm_append_keep = self._compute_wm_append_keep_mask(batch, next_obs, active_masks)

     # _compute_wm_append_keep_mask 中
     keep = torch.as_tensor(active_masks, dtype=torch.bool, device=device)  # 原来是 torch.ones(...)
     for i in range(batch_size):
         if not keep[i]:
             continue  # 已结束的行不参与去重和排序
         ...
     ```

     改完后，保留比例严格等于进行中的行（去重后）的 75%，已结束的行也不再拼接预测轮。注意这会改变训练行为，改动前后的实验不能严格对比。
7. **已结束环境的生成是白算的**：在 §4.1 的整批同步推进下，只要还有一个环境没成功，循环就会跑满 50 步，所以每个训练 step 都要生成 128 × 50 = 6400 次，不管多少环境早已结束。训练后期成功率高时，大部分生成都是浪费。可以优化为只对进行中的环境生成、再按下标放回原位，但改动比第 6 条大。

---

## 7. 问题索引

| 问题 | 见 |
|---|---|
| 训练一共多少步？每步多少样本？ | §3、§4.4、§5 |
| 四个 batch 参数有什么关系？为什么 ALFWorld 和 WebShop 配置不同？ | §3.1 |
| 每个 epoch 有几个 step？global step 是否等于参数更新次数？ | §3.1 |
| "只有成功那一步得分"是什么意思？成功轨迹的哪些 token 拿到奖励？think 也算吗？ | §4.6 |
| 前 75% 是在什么范围内选的？转移长什么样？ | §4.2 |
| `wm_obs_mask_resp` 和 `wm_loss_mask_resp` 分别 mask 什么、有什么用？ | §4.3 |
| 为什么算 old/ref log-prob 时可以剥掉预测轮？"逐位一致"是什么意思？ | §4.5 |
| 为什么已结束的环境还在生成、还参与排序？ | §4.1、§6.6、§6.7 |

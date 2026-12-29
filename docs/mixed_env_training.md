# ALFWorld / WebShop 交替混合训练

混合训练共用模型、optimizer、参考模型和学习率调度器，每个全局训练 step 只运行一个任务：ALFWorld → WebShop → ALFWorld → WebShop。每次验证都评估两个环境，验证不推进任务顺序。

## 四个入口

从项目根目录运行以下任一脚本：

| 脚本（位于 `examples/grpo_trainer/`） | Observation 辅助训练 |
| --- | --- |
| `run_alfworld_webshop_grpo_qwen2.5_1.5b.sh` | 无；策略照常读取真实 observation |
| `run_alfworld_webshop_grpo_obs_qwen2.5_1.5b.sh` | 所有有效转移的 CE，默认系数 1.0 |
| `run_alfworld_webshop_paw_qwen2.5_1.5b.sh` | 现有 PAW 筛选、CMAE 和奖励自适应 |
| `run_alfworld_webshop_paw_use_weight_v1_qwen2.5_1.5b.sh` | 默认 PAW + V1 GCE，两个任务都使用 token 归一化；可设置加权参数 |

四个脚本各自包含完整的启动逻辑，不依赖 common 启动脚本。与单数据集脚本一样，每个脚本都明确列出数据、模型、optimizer、rollout、环境及 trainer 参数，可以直接编辑脚本。底层仍使用 mixed Hydra 配置提供配置结构，保留逐 step 交替训练及各任务独立的环境、batch 和长度设置。

```bash
bash examples/grpo_trainer/run_alfworld_webshop_paw_use_weight_v1_qwen2.5_1.5b.sh
```

默认使用 Qwen2.5-1.5B-Instruct、GPU `6,7`、Ray CPU 配额 64，日志输出到控制台、SwanLab 及独立实验目录中的 `train.log`。可用 `trainer.logger='["console"]'` 仅保留控制台日志。

## 预算与任务参数

训练占位文件只有 16 行，`train_batch_size=16`，因此每个 epoch 一个训练 step。默认 `total_epochs=320`，每个环境各训练 160 步；`test_freq=20`、`save_freq=20`。两个训练文件不会拼接。命令行提供的预算和频率作为最终值使用，不额外乘 2；`trainer.total_training_steps` 优先于 epochs。

| 参数 | ALFWorld | WebShop |
| --- | ---: | ---: |
| Actor mini batch | 256 | 64 |
| 每卡 actor micro batch | 32 | 8 |
| Rollout / ref log-prob micro batch | 32 / 32 | 16 / 16 |
| Prompt / action response 上限 | 2048 / 512 | 4096 / 512 |
| 最大交互步数 | 50 | 15 |
| 每步任务数 / 每任务轨迹数 | 16 / 8 | 16 / 8 |
| 验证行数 / 验证 batch | 128 / 128 | 256 / 128 |

两卡、SP=1 时，actor mini batch 按现有 FSDP 规则分别换算为每卡 128、32。同一全局 step 可能产生多次 optimizer 更新，继续保持任务自身的分批行为。混合训练中，最后一个不足完整 mini batch 的分批按实际行数归一化各 micro batch 的梯度，避免固定梯度累积次数导致尾批梯度缩小；单环境训练保持历史归一化方式。

共用推理引擎的内部 `max_model_len=4608` 用于覆盖两个任务；实际请求及 collector 仍分别限制为 `2048/512` 和 `4096/512`。ALFWorld prompt 不补齐到 WebShop 的上限。辅助 observation 问答加入 actor 训练序列后，其长度还会增长。

加权入口中，两个任务默认统一使用 V1 配置：`loss_form=gce`、`mass_norm=token`、`min_segments=1`、`q_min=0.3`、`beta_max=1.0`、`warmup_ratio=0.1`。Warmup 按全局训练步数计算，默认跨度 32 步。预测问答不参与策略、KL 或熵损失，仅 observation 回答参与辅助损失。

## 配置与参数覆盖

共用 Hydra 配置为 `ppo_alfworld_webshop_mixed`。`env.mixed.tasks` 为每个任务保存 `data`、`env`、`actor_rollout_ref` 的部分覆盖。新增任务时按此结构配置，并将任务名加入 `env.mixed.task_order`。

四个脚本中的常用参数均已显式写出，修改启动参数无需编辑 YAML。同名配置的优先级为：末尾追加的命令行 overrides > 脚本中的显式参数 > YAML 默认值。

- 数据与分组：`train_data_size`、`group_size`，以及分别以 `alfworld_`、`webshop_` 开头的验证数据量、验证 batch、prompt/response 长度和 actor / log-prob batch 变量。`train_data_size` 同时控制占位训练文件行数和训练 batch，保持每 epoch 一个训练 step。
- 共用模型与优化器：命令中的 `actor_rollout_ref.actor.optim.lr`、KL / entropy 系数、梯度检查点、FSDP offload、推理显存占比、采样温度等。
- 任务环境：命令中的 `env.mixed.tasks.alfworld.*` 与 `env.mixed.tasks.webshop.*` 分别设置最大交互步数、CPU 配额和每个 worker 的环境数量。两套任务的 batch 和长度也显式传到这些任务配置中；全局初始化 batch 引用 ALFWorld 的同一组变量。
- 训练预算与保存：命令末尾直接设置 `trainer.total_epochs=320`、`trainer.total_training_steps=null`、`trainer.save_freq=20`、`trainer.test_freq=20`、checkpoint 保留数量、GPU / 节点数及训练前验证开关。

例如将脚本中的 `trainer.total_epochs=320` 改成 `trainer.total_epochs=400`，总共训练 400 个交替 step，默认两个任务各训练 200 步。修改任务长度时，共用引擎的 `actor_rollout_ref.rollout.max_model_len` 需要覆盖两套任务中最大的 prompt + response 长度。模式和加权参数仍按下文方式生成实验名。

```bash
MODEL_PATH=/mnt/models/Qwen2.5-1.5B-Instruct \
CUDA_VISIBLE_DEVICES=0,1 DATA_HOME=./datasets OUTPUT_DIR=./outputs/mixed_paw \
bash examples/grpo_trainer/run_alfworld_webshop_paw_qwen2.5_1.5b.sh \
  env.mixed.tasks.alfworld.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
  env.mixed.tasks.webshop.data.max_prompt_length=4096
```

可通过环境变量设置 `MODEL_HUB`、`MODEL_PATH`、`CUDA_VISIBLE_DEVICES`、`DATA_HOME`、`OUTPUT_DIR`、`RAY_NUM_CPUS`、`VLLM_GPU_MEMORY_UTILIZATION`、`WEBSHOP_CONDA_ENV`。第一个可选位置参数选择 engine，其后的 Hydra overrides 原样传递；当前混合训练支持同步 vLLM 和 FSDP/FSDP2。任务 prompt/response 长度以任务 `data` 字段为准，运行时自动对齐对应 `rollout` 字段。

实验参数可直接修改脚本顶部的默认值，或通过环境变量设置；训练配置和自动生成的 `EXPERIMENT_NAME` 使用相同的变量：

| 入口 | 参数及默认值 |
| --- | --- |
| 四个入口 | `FIX_GOAL_SPLIT=True`，名称记录 `fixsplit` |
| GRPO + observation | `OBSERVATION_LOSS_COEFFICIENT=1.0`，名称记录 `obscoef` |
| PaW / PaW use weight | `PAW_SELECTION_RATIO=0.75`、`PAW_CMAE_THRESHOLD=0.2`，名称记录 `selector`、`cmae` |
| PaW use weight | `PAW_WEIGHT_MODE=attention`、`PAW_LOSS_FORM=gce`、`PAW_MASS_NORM=token`、`PAW_MIN_SEGMENTS=1`、`PAW_BETA_MAX=1.0`、`PAW_USE_WARMUP=0.1` |
| GCE 加权 | `PAW_Q_MIN=0.3`，名称记录 `q` |
| mult 加权 | `PAW_W_AMP=0.5`，名称记录 `a` |

例如使用总 attention mass 和 GCE：

```bash
PAW_MASS_NORM=sum PAW_MIN_SEGMENTS=2 PAW_Q_MIN=0.2 PAW_USE_WARMUP=0.05 \
bash examples/grpo_trainer/run_alfworld_webshop_paw_use_weight_v1_qwen2.5_1.5b.sh
```

默认名称为 `grpo_paw_alfworld_webshop_cmae0.2_selector0.75_fixsplitTrue_useattention_gce_sum_ms2_q0.2_b1.0_warmup0.05_<时间戳>`。改为 `PAW_LOSS_FORM=mult PAW_W_AMP=0.8` 时，加权部分变为 `useattention_mult_sum_ms2_a0.8_b1.0`。这些设置同时作用于两个任务。为了让名称同步记录这些参数，请使用上述变量；末尾的任意 Hydra overrides 仍然最后生效，不会反向修改脚本生成的名称。显式设置 `EXPERIMENT_NAME` 则使用自定义名称。

查看配置不会准备数据、创建临时目录或初始化环境：

```bash
bash examples/grpo_trainer/run_alfworld_webshop_grpo_obs_qwen2.5_1.5b.sh --cfg job
```

### PaW 有效候选筛选开关

`actor_rollout_ref.actor.paw.selector_valid_only` 默认 `False`，保持历史筛选行为。
设为 `True` 后，在去重和 top-k 排名前排除动作前已经结束的轨迹、下一观察缺失或为空的行、有效动作回复内没有 EOS 的行。
本次动作刚导致 episode 结束的转移仍参与筛选。比例按剩余去重候选数计算，没有有效候选时不追加观察监督。

普通混合 PaW、混合加权 v1 及其专用 resume 脚本支持同一个环境变量，两个任务共用此设置：

```bash
PAW_SELECTOR_VALID_ONLY=True \
bash examples/grpo_trainer/run_alfworld_webshop_paw_qwen2.5_1.5b.sh
```

也可在任一 PaW 启动器末尾传入 `actor_rollout_ref.actor.paw.selector_valid_only=True`，包括单任务训练。
Hydra 参数最后生效；最终配置会记录开关值，实验名不自动增加此字段。

脚本分别生成 16/128、16/256 行纯文本占位 parquet，无需 Geometry3k。训练加载 ALFWorld 的 16 行文件，验证各自加载对应文件；实际任务和 observation 来自环境 reset。

## 资源与续训

两套训练和验证环境同时常驻，默认环境 CPU 配额合计约 35.2；Ray 配额默认 64，为模型和控制 worker 留出空间。ALFWorld 每个训练/验证 worker 托管 1/2 个环境，WebShop 每个 worker 托管 8 个环境；WebShop 使用 `verl-agent-webshop` conda 环境和固定 goal 划分。确保这个 conda 环境及环境依赖已安装。启动脚本的 vLLM 显存占比默认 0.5，可以用 `VLLM_GPU_MEMORY_UTILIZATION` 调整。

Ray 的 AF_UNIX socket 路径最多容纳 107 字节。如果 `TMP_BASE` 很长导致启动时出现 socket 路径过长错误，可使用短临时路径，并单独覆盖 Ray session 根目录：

```bash
TMP_BASE=/tmp \
bash examples/grpo_trainer/run_alfworld_webshop_grpo_qwen2.5_1.5b.sh \
  +ray_init._temp_dir=/tmp/mixed_ray
```

Checkpoint 默认位于项目根目录的 `checkpoints/<PROJECT_NAME>/<EXPERIMENT_NAME>/global_step_<step>`，日志位于 `OUTPUT_DIR/train.log`。四个入口都支持环境变量 `RESUME_CKPT`，指向要恢复的 `global_step_<step>` 目录（不是 `actor/` 或实验根目录）。相对路径按项目根目录解析，也可以指定绝对路径；此前保存在 `outputs/.../checkpoints/` 下的 checkpoint 同样支持。

```bash
RESUME_CKPT=checkpoints/verl_agent_alfworld_webshop_qwen2.5_1.5b/paw_use_weight_v1_token_alfworld_webshop_20261012_201612/global_step_20 \
bash examples/grpo_trainer/run_alfworld_webshop_paw_use_weight_v1_qwen2.5_1.5b.sh \
  trainer.val_before_train=False
```

替换示例中的实验名和步数，使用与原训练相同的模式入口、模型、GPU 数量及任务参数覆盖。脚本会检查 `actor/`、`data.pt`、`mixed_state.pt`，自动设置 `trainer.resume_mode=resume_path`、`trainer.resume_from_path`，并将 `trainer.default_local_dir` 设为该 checkpoint 的父目录。新 checkpoint 继续存入原实验目录；默认实验名为 `<当前模式和参数>_resume<step>_<时间戳>`，记录本次启动的参数，日志写入新的 `outputs` 目录。无需将 `MODEL_PATH` 改为 checkpoint；模型结构仍从原基础模型加载，训练状态由恢复逻辑加载。命令行 Hydra overrides 最后生效，可显式覆盖这些默认值。

`trainer.total_epochs` / `trainer.total_training_steps` 是包含已完成步数的总预算，例如从第 20 步恢复、总预算为 320 时继续执行余下 300 步；不是额外再训练 320 步。正常中断续训应保持原总预算，以延续原有学习率和 warmup 设置。若原预算已经完成，需要设置更大的总预算才有后续训练步。

也可以不设置 `RESUME_CKPT`，直接用 Hydra 参数恢复：指定 `trainer.resume_mode=resume_path`、`trainer.resume_from_path=<global_step目录>`、`trainer.default_local_dir=<原实验目录>`。自动恢复则指定 `trainer.resume_mode=auto` 和 `trainer.default_local_dir=<原实验目录>`，训练器读取该目录的 `latest_checkpointed_iteration.txt`；只复用 `OUTPUT_DIR` 不会自动恢复。

`mixed_state.pt` 保存任务顺序、任务训练/验证/reset 计数、各任务随机数状态及 driver RNG；actor checkpoint 目录另有原子写入的各 rank rollout RNG sidecar，恢复时一并加载。完成第 `s` 步后，下个任务是 `task_order[s % 2]`。训练指标、验证指标和导出样本记录所属任务。缺少 `mixed_state.pt` 的单任务或旧 checkpoint 不能完整恢复混合训练。

恢复时先严格校验配置签名。加权关闭时，额外兼容两组未生效的历史默认值：`use_weight.loss_form=gce、min_segments=1`（`d6403d6`）和 `loss_form=mult、min_segments=2`（当前前三种入口）。兼容匹配会输出说明，不修改实际配置；其他签名字段和已启用的加权参数仍严格校验。

`selector_valid_only` 缺失和 `False` 等价，可继续恢复旧筛选 checkpoint。PaW 开启时，`True` 属于训练行为变化，只有同样开启修正的 checkpoint 才能恢复；不能用该开关直接改变旧实验的筛选行为后完整续训。PaW 关闭时，该开关不影响签名。

## 验证

CPU 测试覆盖任务参数、四种模式、脚本参数透传、配置查看无副作用、失败退出码、纯文本 parquet，以及调度、损失和断点恢复。真实 GPU 冒烟建议每种模式运行以下四步配置：

```bash
bash examples/grpo_trainer/run_alfworld_webshop_grpo_obs_qwen2.5_1.5b.sh \
  trainer.total_training_steps=4 trainer.test_freq=4 trainer.save_freq=4 \
  env.mixed.tasks.alfworld.env.max_steps=2 \
  env.mixed.tasks.webshop.env.max_steps=2
```

这会各更新两个环境两步，每次 rollout 最多交互两步，在第 4 步评估两个任务并保存。将脚本换成另外三个入口即可检查对应模式。随后从 `global_step_4` 恢复到更大的预算，保留相同的任务参数覆盖，验证任务顺序、LR 和 warmup 连续。测试完成不代表在所有 GPU、驱动和环境依赖组合中已验证显存及吞吐。

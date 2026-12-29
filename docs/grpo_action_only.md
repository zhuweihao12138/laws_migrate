# ALFWorld / WebShop 普通 GRPO 训练

模型读取真实环境的 observation，输出 `<think>...</think><action>...</action>`，环境执行 action 并返回真实反馈。每个训练任务采样 8 条轨迹，使用现有 GRPO 算法更新模型。

两个新脚本显式关闭 `actor_rollout_ref.actor.paw.enabled` 和 `actor_rollout_ref.actor.paw.use_weight.enabled`。训练不会追加 observation 预测问答，也不会计算 world model 损失、PAW 筛选或注意力权重。推理和动作都参与策略训练，保留环境成功奖励、非法动作惩罚（0.1）、KL 正则（0.001）和原有熵设置（0.001）。

## 启动

先激活已安装本仓库训练依赖的环境，例如 `conda activate paw310`。在仓库根目录执行以下任一命令：

```bash
bash examples/grpo_trainer/run_alfworld_grpo_qwen2.5_1.5b.sh
bash examples/grpo_trainer/run_webshop_grpo_qwen2.5_1.5b.sh
```

默认 Qwen2.5-1.5B-Instruct，GPU 为 `6,7`，vLLM 的 tensor parallel 为 1，单机使用 2 张 GPU。训练前台运行，终端输出同步保存到 `outputs/<project>/<experiment>/<timestamp>/train.log`。训练失败时，脚本返回失败退出码。

checkpoint 默认写入 `checkpoints/<project>/<experiment>/`。普通 GRPO 的 experiment 名与 PAW 不同，每次启动带时间戳。默认训练 160 个 epoch，每 10 步验证和保存，最多保留 5 个 actor checkpoint。

## 换服务器和覆盖参数

```bash
CUDA_VISIBLE_DEVICES=0,1 \
MODEL_PATH=/your/models/Qwen2.5-1.5B-Instruct \
bash examples/grpo_trainer/run_alfworld_grpo_qwen2.5_1.5b.sh \
    trainer.total_epochs=20 trainer.test_freq=5
```

也可以设置 `MODEL_HUB=/your/models`，脚本会在下面寻找 `Qwen2.5-1.5B-Instruct`。设置 `DATA_HOME` 可更换 parquet 存放目录。GPU 数量改变时，需要同时覆盖 `trainer.n_gpus_per_node` 并调整 batch 参数。

可选的第一个位置参数用于指定推理引擎；其余参数原样传给 Hydra：

```bash
bash examples/grpo_trainer/run_webshop_grpo_qwen2.5_1.5b.sh vllm \
    trainer.total_epochs=20
```

默认只使用 console 日志。开启 SwanLab 时，从外部设置密钥：

```bash
# 先在当前 shell 中设置 SWANLAB_API_KEY。
SWANLAB_MODE=cloud \
bash examples/grpo_trainer/run_alfworld_grpo_qwen2.5_1.5b.sh \
    'trainer.logger=["console","swanlab"]'
```

不启动训练即可检查最终配置（也不准备数据或创建临时训练目录）：

```bash
bash examples/grpo_trainer/run_alfworld_grpo_qwen2.5_1.5b.sh --cfg job
bash examples/grpo_trainer/run_webshop_grpo_qwen2.5_1.5b.sh --cfg job
```

实际训练日志中的 `[training_mode]` 应显示 `adv_estimator=grpo`，`paw_enabled=False`、`observation_prediction=False`、`paw_use_weight=False`；不应出现 world model 或 PAW 损失指标。

## 数据和环境

| 参数 | ALFWorld | WebShop |
|---|---:|---:|
| 每批训练任务 / 每个任务轨迹数 | 16 / 8 | 16 / 8 |
| 最大交互步数 | 50 | 15 |
| 最大 prompt / 回复 token 数 | 2048 / 512 | 4096 / 512 |
| 验证样本数 | 128 | 256，分两批 |
| 学习率 | 1e-6 | 1e-6 |

parquet 只是指定模态和 batch 大小的占位数据，真实任务来自环境。继续使用现有 `examples.data_preprocess.prepare`，它依赖 `/mnt/Datasets/geometry3k`；在新服务器上需要准备这份本地数据。两个脚本分别写入 `datasets/data/verl-agent-alfworld-grpo/text/` 和 `datasets/data/verl-agent-webshop-grpo/text/`。

ALFWorld 需要已安装的 TextWorld/ALFWorld 依赖和正确的 `ALFWORLD_DATA`。WebShop 需要商品数据、搜索索引，以及现有的 `verl-agent-webshop` conda 环境；如果环境名称不同，可追加 `env.resources_per_worker.runtime_env.conda=你的环境名`。

WebShop 默认使用 1000 商品的合成任务，`fix_goal_split=True`，训练和验证 goal 不重叠，每个 worker 承载 8 个环境。需要复现旧划分时可设置 `FIX_GOAL_SPLIT=False`。

脚本复用 `setup_tmpdir.sh`，默认临时目录位于 `/dev/shm`。需要更换到本地磁盘时设置 `TMP_BASE=/your/local/tmp`。

## CPU 检查

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q \
    tests/trainer/ppo/test_grpo_action_only.py \
    tests/trainer/ppo/test_grpo_action_scripts.py \
    tests/trainer/ppo/test_paw.py \
    tests/trainer/ppo/test_paw_use_weight.py
```

新增测试使用模拟环境完成两个环境的多步采样，并用小型 CPU 模型验证普通 actor 更新、KL 和 token mask。启动脚本测试检查 Hydra 配置、参数传递及失败退出码。测试不启动真实 GPU 训练。

# Qwen2.5-1.5B Search GRPO + PaW 训练计划

在 `paw310` 中新建 `examples/grpo_trainer/paw/run_search_paw_qwen2.5_1.5b.sh`。以 [Search 7B 脚本](../examples/grpo_trainer/paw/run_search_paw.sh) 为训练基线，参考 [ALFWorld 1.5B 脚本](../examples/grpo_trainer/paw/run_alfworld_paw_qwen2.5_1.5b.sh) 配置本机资源和实验记录。本阶段交付计划，实施阶段再启动检索和训练。

## 1. 保留 Search 训练逻辑

| 部分 | 新脚本的正式训练配置 |
| --- | --- |
| 模型与数据 | 从 `MODEL_HUB` 加载 `Qwen2.5-1.5B-Instruct`，默认模型根目录为 `/mnt/Datasets/Opensource_pretrained_models`。直接复用 `data/searchR1_processed_direct/{train,test}.parquet`。 |
| 多轮搜索 | 使用 `env.env_name=search`、种子 0、每题 5 条 rollout、最多 4 轮、历史长度 4。检索地址默认为 `http://127.0.0.1:5050/retrieve`。保留问题、标准答案、检索观察和原有奖励计算。 |
| 序列与优化 | prompt 上限 4096、回复上限 512、左截断。保留 GRPO、学习率 `1e-6`、warmup 比例 0.1、低方差 KL 损失及系数 0.001、无效动作惩罚 0.01。显式传入原脚本声明的 `algorithm.norm_adv_by_std_in_grpo=True`。 |
| PaW | 启用奖励自适应 CMAE，阈值 0.2，损失系数 1.0。`PAW_SELECTION_RATIO` 默认 0.75，可从环境覆盖。 |
| 训练周期 | 保留基线的 1 个 epoch、总步数配置 210、每 50 步验证和保存、每 25 步临时保存，训练前验证默认关闭。 |

## 2. 迁移 1.5B 的运行设置

- 默认双卡训练、张量并行度 1。训练卡和检索卡分别指定，按实际设备设置 `CUDA_VISIBLE_DEVICES` 和 `trainer.n_gpus_per_node`。本机全量 E5 服务已验证可用两张 GPU 分片加载。
- 迁移进程和文件句柄上限、`setup_tmpdir.sh`、FlashAttention、`data.dataloader_num_workers=0`。参考值为每个环境 worker 使用 0.1 CPU、`RAY_NUM_CPUS=32`、Ray 注册等待 1800 秒。实施时用最终 Hydra 配置核对生效值。
- 正式训练先沿用 Search 的训练批量 256、验证批量 512 和分组大小 5。双卡显存适配优先调整单卡微批和 vLLM 显存比例，初始参考比例为 0.4。核对 PPO mini-batch、微批、实际 rollout 数和 GPU 数的整除关系，跑过一次 actor 更新后再确定默认值。保留 Search 的 reference 参数卸载设置。
- 启用控制台和 SwanLab 云端日志，沿用参考脚本的 `SWANLAB_MODE`、`SWANLAB_LOG_DIR` 和带时间戳的实验名。按要求，将参考脚本中生效的 `SWANLAB_API_KEY` 原值直接复制到新脚本；赋值时关闭 shell xtrace，避免密钥进入训练日志。本计划不记录密钥值。
- 对验证采样和 checkpoint 保留数提供参考脚本的覆盖方式。验证采样温度 0.4、开启采样会影响评测可比性，正式默认沿用 Search 的采样配置。checkpoint 保留数可采用参考值 5。
- 默认前台运行，训练输出实时显示在终端并写入 `train.log`。运行目录保存脚本 PID。可用 Ctrl+C 中止。可选的引擎位置参数之后，Hydra 覆盖参数原样传给训练器。

## 3. 跑通检索到训练

1. **准备运行环境。** 在仓库根目录激活 `paw310`，检查模型权重、tokenizer、两份 Parquet 和当时的空闲显卡。运行 `bash -n`，再解析 Hydra 配置，核对模型、Search 参数、日志后端和 GPU 数。
2. **启动检索。** 先探测 `5050/retrieve`，可用时复用。需要启动时，使用已有的 `outputs/search-setup/start-retriever.sh` 和独立的检索卡。待真实查询返回 3 段文档，再运行 `outputs/search-setup/verify.py` 检查 SearchEnv 的搜索和评分。记录本次启动的服务 PID，供退出时清理。
3. **做一次真实训练冒烟。** 通过新脚本覆盖为小批量、1 个训练步，保留每题 5 条 rollout。使用少量真实测试样本验证，并将验证和保存间隔临时调为 1。核对多轮采样、检索调用、GRPO 优势计算、PaW 损失、actor 更新、验证输出和 checkpoint，确认 SwanLab 收到该步指标。
4. **运行正式配置。** 使用相同入口恢复 Search 的批量、步数及保存间隔。记录实际启动命令、GPU 分配、训练 PID、日志、SwanLab 实验和 checkpoint 路径。按训练器的最终步数及退出状态判断正式运行结果。训练完成或异常退出时，仅清理本次启动的检索进程。

## 4. 验收依据

- 原有 Search 7B 和 ALFWorld 1.5B 脚本可继续独立使用。新脚本的最终配置能区分模型、资源适配和 Search 算法参数，批量调整有实测记录。
- 单步验收须看到真实训练 rollout 对应的检索请求、有限的训练指标和一次完成的 actor 更新。独立检索测试、服务启动成功或训练 PID 均不足以证明训练跑通。
- 验证指标可读，checkpoint 可定位，控制台与 SwanLab 的实验名和步数能对应。分别记录冒烟结果和正式训练结果。

## 双卡运行与测速

在仓库根目录激活 `paw310`，选择以下一条命令。默认端口为 5050，可用 `SEARCH_PORT` 指定其他空闲端口。两种模式都由脚本启动和回收本次检索服务。

```bash
conda activate paw310
script=examples/grpo_trainer/paw/run_search_paw_qwen2.5_1.5b.sh

CUDA_VISIBLE_DEVICES=2,3 bash "$script"
# Alternatively, keep the FAISS index in host memory.
CUDA_VISIBLE_DEVICES=2,3 SEARCH_INDEX_MODE=cpu bash "$script"
```

- 默认使用 `shared_gpu`，将全量 FP16 索引分到两张训练卡。取消脚本中 `cpu` 配置行的注释即可切换到主机内存，也可通过环境变量显式选择模式。
- `cpu` 在主机内存中保存原始 FP32 索引，第一张训练卡运行 E5 编码器。服务合并同时到达的查询，调用 FAISS 批量搜索。实测使用 `paw310` 内的 OpenBLAS 0.3.34 和 32 个线程，可用 `SEARCH_CPU_THREADS` 修改线程数。
- 测速使用同一对 RTX 6000D，全量索引包含 21,015,324 条向量。每步 256 题，每题 5 条 rollout，最多 4 轮，单卡微批 1，vLLM 显存比例 0.4。复现短测时，在任一命令末尾追加 `trainer.total_training_steps=2 trainer.test_freq=-1 trainer.save_freq=-1 trainer.temp_save_freq=-1`。取训练日志的 `timing_s/step`，不计启动、验证和存盘。

| FAISS 位置 | 第一步 | 第二步 | 平均每步 | 训练搜索成功数 | 单卡最高显存（15 秒采样） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 两张训练 GPU | 536.1 秒 | 484.5 秒 | 510.3 秒 | 694 | 68.9 GiB |
| 主机内存，批量检索 | 529.8 秒 | 480.9 秒 | 505.4 秒 | 700 | 54.5 GiB |

2026-12-03 实测，成功数扣除了启动探测。CPU 逐请求扫描时，首轮 210 个并发请求全部超过 60 秒；启用批量搜索后，两步训练均未记录检索超时。CPU 检索服务常驻主机内存约 63 GiB。两种方案平均耗时相差约 1%，两步样本无法判定长期速度差异。[GPU 训练日志](../outputs/search_two_gpu_bench/shared_gpu_20261203_171101/train.log) · [CPU 训练日志](../outputs/search_two_gpu_bench/cpu_batch_20261203_181153/train.log)

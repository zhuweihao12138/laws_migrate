# ALFWorld、WebShop、Search 跨服务器迁移计划

安装入口和三任务脚本已放在 [examples/three_datasets](../examples/three_datasets/README.md)。克隆后运行 `bash examples/three_datasets/setup.sh all`。默认在线重建，打包恢复作为可选路径。源机器已通过两套环境的版本对比、数据检查和 GPU 检索测试，新机器全量安装及训练尚未实测。以下保留设计与验收清单。

## 1. 先准备 GitHub 发布副本

按迁移要求，现有脚本里的明文 API Key 随源码上传 GitHub。新三任务脚本也采用这一方式。当前检查发现 examples 下有 16 个已跟踪文件匹配长字符串形式的 SWANLAB_API_KEY 或 WANDB_API_KEY 赋值，尚未验证有效性。

1. 保留原工作区和旧脚本。单独生成完整源码发布副本，核对未提交代码、子模块、软链接和依赖文件，尤其是本地改过的 ALFWorld 环境。记录来源提交及必要的差异，避免新服务器少文件。
2. 新目录的 6 个训练脚本直接写入并导出明文 SWANLAB_API_KEY，6 个续训脚本调用对应的训练脚本，沿用同一 Key。新服务器克隆后无需单独传输密钥文件。赋值前关闭命令回显，避免把 Key 写入日志和配置快照。
3. 建议使用私有仓库并限制读取权限。任何能读取仓库的人都能复制并使用有效的 Key。删除当前文件中的 Key 后，历史提交仍可能保留旧值。发生泄露时先撤销或轮换密钥，参见 [GitHub 敏感数据处理说明](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository)。
4. 新目录内用 .gitignore 排除 var/。发布完整源码、环境清单、补丁、下载脚本和测试。检查授权、大文件和历史对象，环境包、模型、数据、日志和检查点单独存放。发布前用全新克隆验收。

## 2. 新目录和启动方式

新增 examples/three_datasets/，下文以 D 表示其绝对路径。所有脚本从自身位置推导项目根目录，不依赖当前目录、用户名和挂载点。

| 目录或文件 | 用途 |
|---|---|
| export_env.sh、locks/、patches/ | 在源机器导出环境清单、构建信息、补丁和校验值 |
| setup.sh、paths.sh、verify.sh | 安装、统一设置路径、检查环境和数据 |
| grpo_trainer/、gigpo_trainer/ | 按原方法目录复制 6 个训练和 6 个续训脚本，沿用原文件名 |
| var/envs/、var/tools/ | 两个 Conda 环境和项目内安装工具 |
| var/data/、var/models/、var/cache/ | 数据、模型和缓存 |
| var/runs/、var/checkpoints/、var/tmp/ | 实验记录、检查点、每次运行独立的临时目录 |

只改新副本。保留基础版、观测监督、PAW V4 三种方法，不增加 5880 版。各训练脚本独立启动，只共享路径设置。检查 GPU 预留后的二次启动、续训调用、数据准备和退出清理均使用新目录。保持原任务顺序、等权更新、验证和保存频率。

| 任务 | Train batch | PPO mini batch | Rollout N |
|---|---:|---:|---:|
| ALFWorld | 2 | 64 | 8 |
| WebShop | 2 | 16 | 8 |
| Search | 32 | 128 | 5 |

### WebShop GPU 检索已实现

新目录的 12 个入口默认启用单机 GPU 检索。首次启动从默认 Lucene 索引导出词与商品的 BM25 分数，缓存到 var/webshop/。运行时由 paw310 的独立 CUDA 进程加载矩阵并完成打分和排序。训练和验证 worker 共享服务。WebShop 环境初始化和设置随机种子使用 verl-agent-webshop 自带的 Torch，分词仍使用 Pyserini。Search 的 FAISS 服务独立运行。

当前支持默认的 1000 件商品，12074 个词对应约 46 MiB 的 FP32 矩阵，另需 CUDA 上下文和临时显存。特殊筛选命令仍使用原有逻辑。单词分数由 Lucene 导出，多词相加可能受舍入和同分排序影响。每次启动验证五组查询，不匹配则停止。不能据此推断所有查询完全等价或训练提速。

激活 paw310 后，在项目根目录运行 `WEBSHOP_GPU=0 bash examples/three_datasets/test_webshop_gpu.sh`。默认使用 CUDA_VISIBLE_DEVICES 列出的第一张卡，WEBSHOP_GPU 使用物理卡号。可通过 WEBSHOP_PYTHON 指定 WebShop 解释器。查看每次运行目录中的 webshop_gpu.log 确认设备和矩阵形状。

## 3. 还原 paw310

默认从显式 Conda 清单、固定版本的 pip 包和本地 FAISS wheel 恢复。已对比 fast_downward_textworld 20.6.4 源码，加载共享库的函数与本机一致。新机器需准备 Linux、NVIDIA 驱动、编译工具及基础下载和解包工具，具体以 README 为准。

1. 在源机器分别导出 paw310 和 verl-agent-webshop 的 Conda 显式清单、pip 包和来源、Python 补丁版本、Java、CUDA、驱动、动态库和可编辑安装路径。去掉下载凭据。记录项目代码版本、site-packages 本地修改及文件校验值，特别检查 fast_downward 加载 libdownward.so 的临时目录补丁。
2. 在副本中处理可编辑安装和绝对路径，再用 conda-pack 或等效方式打包两个环境。私有存储提供带校验值的归档，支持预先传到项目内。目标机解包、修正前缀、重新指向当前项目并核对实际 import 路径。不能打包时用锁文件、固定构建的 wheel 和补丁重建。差异列入报告，禁止静默升级。
3. 当前主环境基线为 Python 3.10、torch 2.8.0+cu129、vLLM 0.11.0+cu129、FlashAttention 2.8.3、Ray 2.50.0、Transformers 4.55.2、SwanLab 0.10.1、ALFWorld 0.4.2、TextWorld 1.7.0。WebShop 使用独立 Python 3.10、Ray 2.50.0、Pyserini 0.17.0 和 Transformers 4.51.1。实施时重新导出完整清单。
4. 默认不下载或迁移 `.runtime/webshop-torch-cpu`。保留 verl-agent-webshop 自带的 `torch 2.6.0+cu124`。本机在 GPU 不可见时已验证线程设置、随机种子和 CPU 张量操作。迁移验收时确认 Ray worker 实际加载的 Torch 路径，并测试 WebShop 重置、搜索和点击。
5. Search 直接加载 paw310 中的 FAISS。在线安装使用 locks 中的 1.14.1 wheel，打包时只迁移两个环境。新服务器执行 `CUDA_VISIBLE_DEVICES=0,1 bash examples/three_datasets/verify.sh faiss`，核对模块路径，并在检索卡上将 1024 条 768 维向量按 FP16 分片，验证查询结果和分数。该检查也在完整验收和训练冒烟测试中执行。源机器两张 RTX 6000D 已通过，其他架构需在目标机器验证。
5. 比较两机包版本、构建、补丁及关键文件哈希，实际跑 GPU 算子和检索。只有通过这些检查后才标记环境匹配。硬件、驱动及系统库差异单独报告，不能承诺训练数值逐位一致。

## 4. 下载并校验资源

源机器先生成资源清单，记录来源、固定版本、大小、SHA-256 和生成命令。安装器支持断点续传、失败重试、临时文件校验后改名、跳过已验证文件、离线导入。下载和解压都在 var/ 中进行。不要从当前机器外部路径隐式取数据。

| 资源 | 获取与验收 |
|---|---|
| 策略模型 | 从 Qwen/Qwen2.5-1.5B-Instruct 固定版本下载到 var/models/，与本机实际权重、分词器和模板比对，设置 MODEL_PATH |
| ALFWorld | 先设 ALFWORLD_DATA，再用匹配版本的 alfworld-download 下载。核对 json_2.1.1 下 train、valid_seen、valid_unseen 及 logic 下 alfred.pddl、alfred.twl2，实际 reset 和 step |
| WebShop | 对齐本机 items_shuffle_1000.json、items_ins_v2_1000.json、items_human_ins.json。核对仓库已有文件，缺失时使用项目 WebShop setup.sh 中的来源。其下载段已注释，需在新目录显式实现。恢复相同 spaCy 模型和 Java，复用校验通过的索引或按 run_indexing.sh 重建。验证固定目标划分、搜索和点击 |
| 占位数据 | 在新脚本调用 examples.data_preprocess.prepare，指定 DATA_HOME，分别生成两个任务的训练和验证 Parquet。占位数据无法替代上面的真实环境资源 |
| Search 问答 | 先核对 examples/data_preprocess/preprocess_search_r1_dataset.py 和 PeterJinGo/nq_hotpotqa_train 的版本。显式传入项目内输出路径。比对本机 data/searchR1_processed_direct 下 train.parquet、test.parquet 的行数、字段、来源分布和内容，无法复现时直接导入原文件 |
| Search 检索 | 核对 PeterJinGo/wiki-18-e5-index 的 part_aa、part_ab，按顺序合并为 e5_Flat.index。核对 PeterJinGo/wiki-18-corpus、intfloat/e5-base-v2 与本机版本。按实际压缩格式还原 wiki-18.jsonl，检查索引向量数与语料行数、固定查询的前三条结果 |

本机 examples/search/searchr1_download.py 写死了仓库和文件名，当前磁盘上还有 wiki-18.verified.tar.gz。实施前先核实远端文件清单，避免混用版本。核对现有 /data1 索引和项目内索引，目标机只保留一份验证过的索引。设置 SEARCH_INDEX_PATH、SEARCH_ASSETS_DIR、SEARCH_TRAIN_DATA 和 SEARCH_VAL_DATA。

本机索引约 61 GiB，语料约 14 GiB，问答文件约 414 MiB。分片合并时可能额外占用约 61 GiB。建议先预留 250 GiB 起，再按环境归档、Arrow 缓存和保留的检查点数量计算峰值。训练前单独检查检索与 vLLM 共享 GPU 的显存余量，支持指定 RETRIEVER_GPUS 或已有 SEARCH_URL。

## 5. 控制写入范围

在任何下载、Python 导入和服务启动前加载 paths.sh。所有目录都在 D/var/ 下，子进程和 Ray worker 也要检查实际生效值。

- 安装和缓存统一设置 HOME、XDG_CACHE_HOME、XDG_CONFIG_HOME、XDG_DATA_HOME、CONDA_PKGS_DIRS、CONDA_ENVS_PATH、PIP_CACHE_DIR、HF_HOME、HF_DATASETS_CACHE、TORCH_HOME、TRITON_CACHE_DIR、CUDA_CACHE_PATH、VLLM_CACHE_ROOT、PYTHONPYCACHEPREFIX。仅影响当前进程树，不修改用户登录配置。私有下载凭据单独传入。
- 每次运行建立 runs/<实验名>/<运行编号>/，集中保存 train.log、retriever.log、梯度 JSONL、Hydra 输出和 SwanLab 文件。设置 OUTPUT_DIR、SWANLAB_LOG_DIR、hydra.run.dir 和梯度输出目录，验证 SDK 的实际缓存和配置位置。云端同步仍会发送实验指标。
- 首训显式设置 trainer.default_local_dir，续训从 RESUME_CKPT 的父目录继续保存。跨机续训复制完整 global_step_*，检查 actor 分片、优化器、调度器、data.pt 和 mixed_state.pt。核对旧路径、任务签名、GPU 数和数据顺序，缺项时停止并报告。
- 使用短路径和本地 SSD，项目优先放在短路径下。每次运行独立设置 TMPDIR、TMP、TEMP、Ray 临时目录、Java 临时目录和 GPU 预留套接字。检查路径长度、mmap 和动态库加载。避开旧 setup_tmpdir.sh 的跨任务清理逻辑，只清理本次创建的资源。
- Ray 共享内存、系统驱动和系统日志可能使用项目外路径。预检列出例外，项目路径过长或网络盘不兼容时给出明确提示。不得静默回退到旧机器路径。通过文件访问跟踪核查实际写入。

## 6. 拟定命令与验收

新机器克隆项目后执行以下命令。setup.sh all 默认执行预检、环境恢复、资源准备和轻量自检，不自动开始长训练。

```bash
D=examples/three_datasets
bash "$D/setup.sh" all
CUDA_VISIBLE_DEVICES=0,1 bash "$D/verify.sh" smoke
CUDA_VISIBLE_DEVICES=0,1 bash "$D/grpo_trainer/grpo_joint/run_alfworld_webshop_search_grpo_joint_qwen2.5_1.5b.sh"
```

1. 在没有旧环境、旧挂载和用户缓存的新克隆中安装。重复执行安装，确认不重复下载，不覆盖检查点。模拟中断并恢复一个分片。
2. 对 12 个入口运行配置检查，核对算法、批量、路径及续训参数。默认使用调度器分配的 GPU，双卡示例用 0,1，取消旧机器固定的 6,7。验证端口 5050 可用或可覆盖。
3. 两卡分别抽测 GRPO 和 GiGPO，覆盖观测预测及 PAW V4。每次小跑两步，启用一次验证、诊断和保存，再从检查点恢复一步。检查三任务都有指标、更新次数一致、Search 迭代器连续、SwanLab 文件位置正确。
4. 核查项目外写入、残留服务、敏感信息和 Git 状态。提交验收报告，列明环境差异、实际磁盘峰值和允许的系统写入。原有脚本和研究记录保持不变。

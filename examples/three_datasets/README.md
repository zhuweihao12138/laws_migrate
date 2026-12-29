# 三任务训练迁移

在 Linux x86_64 服务器上，把完整项目克隆到可执行的本地 SSD，路径尽量短，不含空格。需要 NVIDIA 驱动、两张显存充足的 GPU、Bash、curl、tar、bzip2、git、gcc、g++、make 和 cmake。源机器使用驱动 580.173.02、CUDA 12.9 版 PyTorch 和 Python 3.10.21。建议至少留 250 GiB，再单独预留检查点空间。

仓库中含明文 SwanLab Key。请限制仓库读取权限，不要公开仓库或安装日志。上传时包含 locks 下的 34 MiB FAISS wheel、整个项目源码和 WebShop engine.py 的修改，排除 var/。没有设置 Git LFS 的仓库建议用 Git 命令行上传。

## 新机器

在项目根目录运行。无需提前安装 Conda，也无需在原服务器执行导出。

```bash
D=examples/three_datasets
CUDA_VISIBLE_DEVICES=0,1 bash "$D/setup.sh" all
```

脚本安装项目内的 micromamba、paw310、verl-agent-webshop，准备数据并验收。需要能访问 Conda、PyPI、PyTorch、GitHub、Google Drive 和 Hugging Face。可在执行前设置 HF_ENDPOINT、PIP_INDEX_URL。下载中断后可重新执行，完成的 Hugging Face 下载会复用缓存。失败时先查看报错的文件和下载地址，避免关闭校验或直接升级包。

| 单独运行 | 用途 |
|---|---|
| `bash "$D/setup.sh" preflight` | 检查平台、工具、GPU 和可用空间 |
| `bash "$D/setup.sh" env` | 从显式构建清单和固定版本恢复环境 |
| `bash "$D/setup.sh" data` | 准备三个任务、策略模型和检索资源 |
| `bash "$D/setup.sh" verify` | 对比环境，检查模型、数据和 GPU 检索 |
| `CUDA_VISIBLE_DEVICES=0,1 bash "$D/verify.sh" faiss` | 单独测试 Search 的 FP16 分片索引和查询，无需下载大索引 |
| `CUDA_VISIBLE_DEVICES=0,1 bash "$D/verify.sh" smoke` | 两组实际训练，各跑两步再恢复一步，有验证和保存开销 |

## 启动与恢复

```bash
D=examples/three_datasets
export CUDA_VISIBLE_DEVICES=0,1
script="$D/grpo_trainer/paw_use_weight_v4_joint/run_alfworld_webshop_search_paw_use_weight_v4_joint_qwen2.5_1.5b"
bash "$script.sh"
```

恢复时替换路径中的项目名、实验名和步数。迁移旧实验时先复制完整的 global_step 目录，保持 GPU 数、模型及数据一致。

```bash
RESUME_CKPT="$D/var/checkpoints/项目名/实验名/global_step_20" bash "${script}_resume.sh"
```

两种算法各有基础、观测预测、PAW V4 三个目录。训练批量按 ALFWorld、WebShop、Search 顺序为 2、2、32，PPO 小批量为 64、16、128。WebShop 默认在第一张可见卡上运行关键词检索。可设置 WEBSHOP_GPU 和 RETRIEVER_GPUS 指定物理卡号。Search 默认在本机启动 GPU FAISS，也可通过 SEARCH_URL 指定现有服务。

## 文件位置与复现范围

- Search 使用 var/envs/paw310 内的 FAISS。在线安装使用 locks 中校验过的 wheel，归档恢复直接使用环境内的版本。旧安装无需删除额外目录，请确认没有在 PYTHONPATH 中手动加入其他 FAISS。WebShop 使用自身 Torch，不需要单独安装 CPU Torch。
- 检索测试优先使用 RETRIEVER_GPUS，其次使用 CUDA_VISIBLE_DEVICES，默认用 0,1。若出现 CUDA 209，请检查输出的模块路径和目标卡架构，换用支持目标卡的 FAISS 构建后重新验收。小索引测试不验证完整索引的显存容量。
- var/models、var/data、var/cache 存放模型、数据和缓存。WebShop 仍从项目内 agent_system/environments/env_package/webshop/webshop 下的 data 和 search_engine 读取商品数据与索引。
- var/runs 存放训练日志、检索日志、SwanLab、Hydra 和梯度信息。var/checkpoints 存放检查点。var/tmp 和 var/t 用于临时文件。系统共享内存和驱动日志可能在项目外。
- 版本清单按源机器导出。验收会报告包名、版本或构建差异。版本一致不保证本地补丁、驱动或训练数值完全相同。公开源无法提供原构建时，可在原机执行 `bash "$D/export_env.sh" pack`，把生成的 var/bundle 和 locks/env.sha256 私下传至新克隆，空环境目录下执行 `bash "$D/setup.sh" all pack`。环境归档不应上传 GitHub。
- Search 使用 [问答集](https://huggingface.co/datasets/PeterJinGo/nq_hotpotqa_train/tree/main)、[两个索引分片](https://huggingface.co/datasets/PeterJinGo/wiki-18-e5-index/tree/main)和[维基语料](https://huggingface.co/datasets/PeterJinGo/wiki-18-corpus/tree/main)。本机网络无法完成全量远程下载验证，首次安装应保留验收报告。

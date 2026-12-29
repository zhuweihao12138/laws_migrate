# 报错问题
根因已复现：Ray 2.50.0 在这台 320 核机器上使用 ray_init.num_cpus=null，启动时一次性拉起约 224 个 Python worker，导致大量 worker 注册超时，最终出现 socket EOF。不是 ALFWorld 或 vLLM 报错。
examples/grpo_trainer/run_alfworld_paw_qwen2.5_1.5b.sh:
```
ray_init.num_cpus=${RAY_NUM_CPUS:-32} \
```

# fast-downward 的 libdownward.so 被删除后仍被 mmap 使用，在内存压力下触发 SIGBUS
/home/weihao/miniconda3/envs/paw/lib/python3.12/site-packages/fast_downward/interface.py:
```
# with tempfile.TemporaryDirectory() as tmpdir:
# NOTE: previously this used `with tempfile.TemporaryDirectory() as tmpdir`,
# which deletes the directory as soon as load_lib() returns. The .so stays
# mmap'ed in the process, and when its pages are evicted and re-faulted the
# kernel can no longer read the (deleted) backing file -> SIGBUS. This is
# especially fatal on network filesystems (e.g. JuiceFS). We therefore
# (1) keep the TemporaryDirectory object alive for as long as the loaded
# library handle is alive, and (2) prefer a local tmpfs (/dev/shm) for the
# copy so the mmap backing file is never served by a network FS.
_tmpdir_candidates = ['/dev/shm', os.environ.get('TMPDIR'), None]
_tmpdir = None
for _base in _tmpdir_candidates:
    try:
        if _base is not None and not (os.path.isdir(_base) and os.access(_base, os.W_OK)):
            continue
        _tmpdir = tempfile.TemporaryDirectory(dir=_base)
        break
    except OSError:
        continue
tmpdir = _tmpdir.name
if True:
```

```
# Keep the temp directory alive as long as the loaded library lives,
# otherwise the mmap'ed .so file is deleted while still mapped -> SIGBUS.
downward_lib._tmpdir_keepalive = _tmpdir
```


agent_system/environments/env_package/alfworld/envs.py:
```
# Lazy import: text-only envs (e.g. AlfredTWEnv) never call this, and
# importing torch/torchvision in every env worker wastes ~1-2GB RAM each.
import torch
import torchvision.transforms as T
```

examples/grpo_trainer/run_alfworld_paw_qwen2.5_1.5b.sh:
```
# /home is a JuiceFS network FS; mmap'ed files served from it can SIGBUS.
# Put all temp files (incl. libdownward.so copies) on local tmpfs instead.
export TMPDIR=/dev/shm/${USER}_tmp
mkdir -p "$TMPDIR"
```

查看使用的文件夹:
```
df -hT /home/weihao/.tmp /tmp /dev/shm
```
# ALFWorld数据集
ALFWorld dataset contains 3,553 training games, 140 seen and 134 unseen validation games.

paw论文写
> ALFWorld ... with 3,827 household task instances across six household task categories

这个数字来自 ALFWorld/ALFRED 原始任务统计，而不是最终 ALFWorld TextWorld train game 数量。

每步抽取16个不同任务，同一步16个不会重复，但是不同step之间可能重复，这个其实是目前 LLM Agent RL 训练 ALFWorld 的标准做法。所以 ALFWorld 在这里更像一个在线交互环境（online environment），而不是传统静态训练集。
# Webshop数据集
存在明确的 train/test task leakage
* 训练环境使用 seed 0，验证环境使用 seed 1000。[env_manager.py (line 696)](.../agent_system/environments/env_manager.py:696)
* WebAgentTextEnv/SimServer 每次初始化都会对同一份 goals 做随机 shuffle。[web_agent_text_env.py (line 320)](.../agent_system/environments/env_package/webshop/webshop/web_agent_site/envs/web_agent_text_env.py:320)
* 随后代码仅按位置切分：验证使用 goal_idxs = range(500)，训练使用 range(500, len(goals))。[envs.py (line 152)](.../agent_system/environments/env_package/webshop/envs.py:152)

因此，训练和验证使用的是“不同随机排列中的前/后 位置”，而不是同一个固定排列中的不相交任务集合。相同 task 会同时出现在两边。以独立随机排列模拟，若 goals 数量为 6910，500 个验证位置中预期约 457 个也属于训练集合；即使只有 1000 个 goals，也约有 239 个重叠。
此外，训练 worker 之间也使用不同 seed，任务位置到任务内容的映射并不一致。

建议修复：先基于稳定的 goal ID（例如 asin + goal_options + price 或显式 goal index）建立固定 train/validation 集合，再分别传入环境；不要在切分之后依赖每个环境实例自己的随机 shuffle。
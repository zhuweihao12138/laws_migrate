# ALFWorld 训练数据样本解析

对应脚本：[run_alfworld_paw_qwen2.5_1.5b.sh](../examples/grpo_trainer/run_alfworld_paw_qwen2.5_1.5b.sh)
（姊妹篇：WebShop 版本见 [webshop_data_sample.md](webshop_data_sample.md)）

> 回答两个常见问题：**训练数据是纯文本的吗？** —— 是，100% 纯文本，无任何图像（`AlfredTWEnv` 是 TextWorld 文本环境）。
> **真实样本长什么样？** —— 见下文逐步还原。

---

## 数据总量与每轮用量（2026-10-10 本机核对）

以下按上述脚本及 `ppo_trainer.yaml` 的默认配置统计；命令行覆盖会改变结果。本机数据目录为 `/home/weihao/.cache/alfworld/json_2.1.1/`（未设置 `ALFWORLD_DATA` 时的默认位置）。

| 数据划分 | 原始 `traj_data.json` 数量 | 环境实际可加载的任务数 | 默认用途 |
|---|---:|---:|---|
| `train` | 6,374 | 3,553 | 训练候选任务池 |
| `valid_seen` | 251 | 140 | 测试 / 分布内验证候选任务池 |
| `valid_unseen` | 255 | 134 | 分布外验证；当前脚本默认不使用 |
| 上述三个划分合计 | 6,880 | 3,827 | 不含 `valid_train` 目录 |

可加载数量按 `AlfredTWEnv.collect_game_files` 的同一规则实测：排除路径含 `movable` / `Sliced` 的轨迹，仅保留配置启用的六类任务，要求 `game.tw-pddl` 存在且 `solvable` 为真。`num_train_games=-1`、`num_eval_games=-1`，不额外截断候选池。原始文件数不能直接当作实际训练任务数。

| 用量项 | 默认值 |
|---|---:|
| 磁盘 `train.parquet` 占位行数 | 16 |
| 磁盘 `test.parquet` 占位行数 | 128 |
| 每轮训练（一个 epoch = 一个训练 batch） | 16 个任务 × 8 条 rollout = 128 条 episode 轨迹 |
| 每次测试（验证） | 1 批 × 128 条 = 128 条 episode 轨迹 |
| 测试频率 | 每 10 个训练 step；训练前不测试，最后一步也会测试 |
| 默认完整训练 | 160 个 epoch / step，共 20,480 条训练轨迹；16 次测试，共 2,048 条测试轨迹 |

默认 `env.alfworld.eval_dataset=eval_in_distribution`、`eval_datasets=null`，所以测试来自 `valid_seen` 的 140 个可用任务，每次评估 128 条 episode，**并非每次遍历全部 140 个任务**。训练的 8 条 rollout 属于同一任务的 GRPO 分组；测试 `group_n=1`、`val_kwargs.n=1`，不乘 8。跨环境、跨轮可能重复任务，累计轨迹数不是去重任务数。每条轨迹最多 50 个环境 step，实际交互样本数取决于 episode 长度。

统计依据：本地游戏 JSON、parquet 元数据、[训练脚本](../examples/grpo_trainer/run_alfworld_paw_qwen2.5_1.5b.sh)、[环境配置](../verl/trainer/config/ppo_trainer.yaml)、[游戏过滤逻辑](../agent_system/environments/env_package/alfworld/alfworld/agents/environment/alfred_tw_env.py) 和 [训练器](../verl/trainer/ppo/ray_trainer.py)。

---

## 1. 先说结论：parquet 文件里没有真实数据

与 WebShop 完全一样，脚本开头的 `examples.data_preprocess.prepare --mode text` 生成的 `datasets/data/verl-agent/text/*.parquet` **不是真实的训练样本**：

- parquet 里每条数据的 `prompt` 是**空字符串**，只起两个作用：告诉框架这是**纯文本模态**，以及提供 **batch 大小**（train 16 条 / val 128 条）。
- **真实数据 100% 来自 ALFWorld 环境在 rollout 时的交互**：`env.env_name=alfworld/AlfredTWEnv`，每轮 `env.reset()` / `env.step()` 动态生成，obs 是 TextWorld 引擎渲染的纯文本。

## 2. 真实数据来源：`$ALFWORLD_DATA` 游戏文件

数据路径由 [config_tw.yaml](../agent_system/environments/env_package/alfworld/configs/config_tw.yaml) 指定：

```yaml
dataset:
  data_path: '$ALFWORLD_DATA/json_2.1.1/train'          # 训练游戏
  eval_id_data_path: '$ALFWORLD_DATA/json_2.1.1/valid_seen'    # 分布内验证
  eval_ood_data_path: '$ALFWORLD_DATA/json_2.1.1/valid_unseen' # 分布外验证

logic:
  domain: '$ALFWORLD_DATA/logic/alfred.pddl'   # PDDL 域文件：世界动力学
  grammar: '$ALFWORLD_DATA/logic/alfred.twl2'  # 语法文件：动作的文本反馈措辞

env:
  type: 'AlfredTWEnv'
  task_types: [1, 2, 3, 4, 5, 6]               # 全部 6 种任务类型
  goal_desc_human_anns_prob: 0.0               # 用模板化 goal，不用人类标注语言
```

每个"游戏"是磁盘上的一个目录，包含：

| 文件 | 内容 |
|---|---|
| `traj_data.json` | ALFRED 数据集的原始轨迹：`task_type`、`pddl_params`（object/parent/toggle/mrecep 目标）、人类标注 `turk_annotations` 等 |
| `game.tw-pddl` | 由 traj 编译出的 TextWorld 游戏文件（带 `solvable` 标记） |

`AlfredTWEnv.collect_game_files`（`alfred_tw_env.py`）遍历数据目录构建游戏列表：跳过 `movable`/`Sliced` 轨迹、跳过 `solvable` 缺失或为 false 的游戏，训练集（json_2.1.1/train）本机实测 3,553 个可加载游戏。游戏顺序由 seed 决定，TextWorld 逐个加载。

### 6 种任务类型（goal 模板）

goal 文本由 `alfworld/gen/goal_library.py` 的模板 + `traj_data.json` 的 `pddl_params` 填充（`get_templated_task_desc`，`goal_desc_human_anns_prob=0.0` 时全部走模板）：

| 任务类型 | 模板示例 |
|---|---|
| 1 pick_and_place_simple | `put a {obj} in {recep}` / `put some {obj} on {recep}` |
| 2 look_at_obj_in_light | `look at {obj} under the {toggle}` / `examine the {obj} with the {toggle}` |
| 3 pick_clean_then_place_in_recep | `put a clean {obj} in {recep}` / `clean some {obj} and put it in {recep}` |
| 4 pick_heat_then_place_in_recep | `put a hot {obj} in {recep}` / `heat some {obj} and put it in {recep}` |
| 5 pick_cool_then_place_in_recep | `put a cool {obj} in {recep}` / `cool some {obj} and put it in {recep}` |
| 6 pick_two_obj_and_place | `put two {obj} in {recep}` / `find two {obj} and put them in {recep}` |

所以真实 goal 长这样：`put a hot egg in fridge`、`clean some lettuce and put it in countertop`、`examine the pillow with the desklamp`、`find two apples and put them in sinkbasin`。

## 3. 一条真实样本的完整还原

### ① 环境观测 obs（TextWorld 渲染，纯文本）

**初始 obs**（`env.reset()` 后）：由 TextWorld 渲染，欢迎语 + 房间内所有容器的清单 + 任务行。任务行格式 `Your task is to: <goal>` 是确定的——`AlfWorldEnvironmentManager.extract_task` 正是靠这个字符串提取任务的：

```python
# agent_system/environments/env_manager.py
def extract_task(self, text_obs: List[str]):
    for obs in text_obs:
        task_start = obs.find('Your task is to: ')
        if task_start != -1:
            self.tasks.append(obs[task_start + len('Your task is to: '):].strip())
        else:
            raise ValueError("Task description not found in text observation.")
```

**步进 obs**（`env.step()` 后）的真实格式（仓库测试常量，按引擎输出原样构造）：

```python
# tests/trainer/ppo/test_paw_use_weight.py
OBS = "You arrive at countertop 2. On the countertop 2, you see a apple 1, a bowl 2, and a spoon 1."
PREV_OBS = "You open the fridge 1. The fridge 1 is open. In it, you see a egg 1."
```

对象名的编号规则来自 `Demangler`（`agents/utils/misc.py`）：把 ALFRED 的 mangled id（如 `sinkbasin_12_bar_2`）还原为 `sinkbasin 2` 这种 "名字 + 序号" 形式。

### ② 可用动作 admissible actions

由 TextWorld 从 `alfred.twl2` 语法生成，每步是当前状态下的合法命令列表。动词集合（`handcoded_expert_tw.py` 的解析逻辑可反推）：

```text
go to <recep>            take <obj> from <recep>     move <obj> to <recep>
open <recep>             close <recep>               use <toggleable>
heat <obj> with microwave 1        cool <obj> with fridge 1
clean <obj> with sinkbasin 1       slice <obj> with knife 1
inventory                look
```

拼 prompt 时排除 `help`，每行一个：

```python
# agent_system/environments/env_manager.py
reformatted_admissible_actions = "\n ".join(
    f"'{action}'" for action in admissible_actions[i] if action != "help"
)
```

### ③ 最终送入 Qwen2.5 的 prompt

由 `agent_system/environments/prompts/alfworld.py` 的 `ALFWORLD_TEMPLATE`（带历史）填充，第 3 步的样子：

```text
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: put a hot egg in fridge
Prior to this step, you have already taken 2 step(s). Below are the most recent 2 observations and the corresponding actions you took: [Observation 1: 'You open the fridge 1. The fridge 1 is open. In it, you see a egg 1.', Action 1: 'go to fridge 1'][Observation 2: 'You arrive at countertop 2. On the countertop 2, you see a apple 1, a bowl 2, and a spoon 1.', Action 2: 'go to countertop 2']
You are now at step 3 and your current observation is: You arrive at fridge 1. The fridge 1 is open. In it, you see a egg 1, a lettuce 2, and a tomato 1.
Your admissible actions of the current situation are: [
 'close fridge 1'
 'cool egg 1 with fridge 1'
 'examine fridge 1'
 'go to garbagecan 1'
 'go to microwave 1'
 'go to sinkbasin 1'
 'take egg 1 from fridge 1'
].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags.
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
```

### ④ 模型的回复（策略要学的动作）

```text
<think>The task is to put a hot egg in fridge. The fridge is open and I can see egg 1.
I need to take it, heat it in the microwave, then put it back...</think>
<action>take egg 1 from fridge 1</action>
```

`alfworld_projection`（`env_package/alfworld/projection.py`）抽取 `<action>` 标签内容；同时要求 `<think>` 标签存在、不含中文字符，否则该步 `valid=0`（脚本里 `use_invalid_action_penalty=True` 会对非法动作加惩罚）。

### ⑤ 奖励

与 WebShop 一样稀疏：`compute_reward` 只看 `won`：

```python
# agent_system/environments/env_package/alfworld/envs.py
def compute_reward(info, multi_modal=False):
    if multi_modal:
        reward = 10.0 * float(info['won']) + float(info['goal_condition_success_rate'])
    else:
        reward = 10.0 * float(info['won'])   # AlfredTWEnv 走这里：win=10，否则 0
    return reward
```

脚本里 `env.max_steps=50`：一个 episode 最多 50 步，超时未完成则 0 分收场。

## 4. 与 WebShop 样本的关键差异

| | ALFWorld | WebShop |
|---|---|---|
| 数据本体 | `$ALFWORLD_DATA` 下 3,553 个可加载训练 TextWorld 游戏（PDDL 编译） | 1000 个真实 Amazon 商品 + 默认合成指令（可切换人类指令） |
| 观测措辞 | 自然句子（`You arrive at ... you see ...`），由 `alfred.twl2` 语法生成 | `[SEP]` 连接的带引号条目 |
| 可用动作 | TextWorld 每步生成的合法命令（几十个，含导航） | `search[...]` + `click[...]` |
| goal 来源 | PDDL 模板（`goal_library.py`） | 人类指令 + 价格上限 |
| 切段（PaW） | 按标点切：一段 ≈ 一个物体/事实 | 按 `[SEP]` 切：一个商品行一段 |

两者 prompt 模板都写作 `...current observation is: {obs}`，历史都是 `[Observation k: '...', Action k: '...']`，所以 PaW 的探针/切段/定位逻辑在两个环境间通用（见 [paw_use_weight.md](paw_use_weight.md)）。

## 5. 亲眼看磁盘里的原始数据

前提：`$ALFWORLD_DATA` 已配置、TextWorld 可用（训练用的 conda 环境里即可）。只读命令：

```bash
# ① 数据在哪、有多少游戏
echo $ALFWORLD_DATA
ls $ALFWORLD_DATA/json_2.1.1/train | head
find $ALFWORLD_DATA/json_2.1.1/train -name "game.tw-pddl" | wc -l

# ② dump 一个真实游戏的 traj 元数据 + 初始 obs + 可用动作
python3 -c "
import os, json, yaml
from agent_system.environments.env_package.alfworld.alfworld.agents.environment import get_environment

config = yaml.safe_load(open('agent_system/environments/env_package/alfworld/configs/config_tw.yaml'))
base = get_environment('AlfredTWEnv')(config, train_eval='train')
print('游戏总数:', base.num_games)

gf = base.game_files[0]
root = os.path.dirname(gf)
traj = json.load(open(os.path.join(root, 'traj_data.json')))
print('task_type:', traj['task_type'])
print('pddl_params:', traj['pddl_params'])

env = base.init_env(batch_size=1)
obs, infos = env.reset()
print('=== 初始 obs ===')
print(obs[0])
print('=== 可用动作（前 15 条）===')
print(infos['admissible_commands'][:15])
"
```

## 总结

> 训练数据 = **纯文本**；parquet 只是壳；真正的样本是 rollout 时由 `$ALFWORLD_DATA` 的 TextWorld 游戏（PDDL 世界 + 文本语法）动态拼出来的 **"任务 goal + 最近历史 + 当前 obs + 可用动作"** prompt，模型输出 `<think>/<action>`，奖励只在任务完成（`won`）时给 10 分，一个 episode 最多 50 步。

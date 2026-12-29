# WebShop 训练数据样本解析

对应脚本：[run_webshop_fix_goal_split_paw_qwen2.5_1.5b.sh](../examples/grpo_trainer/run_webshop_fix_goal_split_paw_qwen2.5_1.5b.sh)

> 回答两个常见问题：**训练数据是纯文本的吗？** —— 是，100% 纯文本，无任何图像。
> **真实样本长什么样？** —— 见下文逐步还原。

---

## 数据总量与每轮用量（2026-10-10 本机核对）

以下按上述脚本及 `ppo_trainer.yaml` 的默认配置统计；启动时的环境变量和命令行覆盖会改变结果。

| 统计项 | 条数 / 用量 |
|---|---:|
| 商品总数（`items_shuffle_1000.json`） | 1,000 |
| 有合成指令的商品数 | 415 |
| 合成指令按商品选项组合展开后的任务总数 | 6,910 |
| 训练任务池（所有环境一致，索引 `[500, 6910)`） | 6,410 |
| 测试任务池（所有环境一致，索引 `[0, 500)`） | 500 |
| 磁盘 `train.parquet` 占位行数 | 16 |
| 磁盘 `test.parquet` 占位行数 | 256 |
| 每轮训练（一个 epoch = 一个训练 batch） | 16 个任务 × 8 条 rollout = 128 条 episode 轨迹 |
| 每次测试（验证） | 2 批 × 128 条 = 256 条 episode 轨迹 |
| 测试频率 | 每 10 个训练 step；训练前不测试，最后一步也会测试 |
| 默认完整训练 | 160 个 epoch / step，共 20,480 条训练轨迹；16 次测试，共 4,096 条测试轨迹 |

**任务数不等于商品数，也不等于 parquet 行数。** 默认 `use_small=True`、`human_goals=False`，使用 `items_ins_v2_1000.json` 的合成指令；按 `load_products` 规则过滤商品，并对非空 `customization_options` 的选项列表求笛卡尔积，与 `get_synthetic_goals` 一致，得到 6,910 个任务。价格上限随机生成，不另计任务条数。

本文件以 `run_webshop_fix_goal_split_paw_qwen2.5_1.5b.sh` 为准，脚本默认 `FIX_GOAL_SPLIT=True`。所有训练和测试环境共享 `goal_seed=env.seed`，统一商品价格、目标生成及打乱顺序，因此 **6,410 个训练任务与 500 个测试任务不重叠**。这里按 goal 划分，不表示商品 ASIN 必然互斥；同一商品的不同选项任务可能分属两个任务池。

训练的 8 条 rollout 属于同一任务的 GRPO 分组；测试 `group_n=1`、`val_kwargs.n=1`，不乘 8。WebShop 的测试 parquet 由 `val_data_size * 2` 生成，但 `data.val_batch_size=128`，所以一次测试完整遍历两批。跨批和跨轮可重复采样，以上累计数不是去重任务数。每条轨迹最多 15 个环境 step，实际交互样本数取决于 episode 长度。

统计依据：本地 JSON、parquet 元数据、[训练脚本](../examples/grpo_trainer/run_webshop_fix_goal_split_paw_qwen2.5_1.5b.sh)、[环境配置](../verl/trainer/config/ppo_trainer.yaml)、[goal 生成](../agent_system/environments/env_package/webshop/webshop/web_agent_site/engine/goal.py) 和 [训练器](../verl/trainer/ppo/ray_trainer.py)。

---

## 1. 先说结论：parquet 文件里没有真实数据

脚本开头的 `examples.data_preprocess.prepare --mode text` 生成的 `train.parquet` / `test.parquet` **不是真实的训练样本**。`prepare.py` 中的官方注释：

```python
# examples/data_preprocess/prepare.py
"""
**NOTE**: This is a frequently asked question.
We do NOT use the data in 'hiyouga/geometry3k', instead we only use it to indicate
the modality and the data size.
"""
```

- parquet 里每条数据的 `prompt` 是**空字符串**（`--mode text` 时 `instruction_following` 为 `""`）。
- 它只起两个作用：告诉框架这是**纯文本模态**（无 `images` 字段），以及提供 **batch 大小**（train 16 条 / val 256 条）。
- **真实数据 100% 来自 WebShop 环境在 rollout 时的交互**：每轮 `env.reset()` / `env.step()` 动态生成，观测模式为 `observation_mode='text'`（见 `WebshopMultiProcessEnv.__init__` 的默认 `env_kwargs`）。

## 2. 真实数据来源：磁盘上的 3 个文件

环境加载的真实数据位于 `agent_system/environments/env_package/webshop/webshop/data/`：

| 文件 | 大小 | 内容 |
|---|---|---|
| `items_shuffle_1000.json` | 4.3MB | 1000 个真实 Amazon 商品（ASIN、标题、价格、选项、描述、评论等） |
| `items_ins_v2_1000.json` | 144KB | 合成指令的属性 |
| `items_human_ins.json` | 4.9MB | 人类标注的购物指令（每条商品多条） |

文件路径由 `web_agent_site/utils.py` 的 `DEFAULT_FILE_PATH` / `DEFAULT_ATTR_PATH` 指定；检索用的是 pyserini Lucene 索引（`search_engine/`）。

**默认训练目标（goal）** 由 `get_synthetic_goals` 动态生成：合成指令 + 商品选项组合 + 随机价格上限。仅在覆盖 `env.webshop.human_goals=True` 时使用 `get_human_goals`；下面代码展示人类指令模式：

```python
goals.append({
    'asin': asin,
    'category': item['category'],
    'query': item['query'],
    ...
    'instruction_text': product['instruction'].strip('.') + price_text,  # "..., and price lower than X.XX dollars"
    'attributes': attributes,
    'price_upper': price_upper,
    'goal_options': product['instruction_options'],
})
```

goal 索引始终按以下范围切分；`fix_goal_split=True` 使所有环境共享同一目标顺序（`envs.py` 的 `WebshopMultiProcessEnv`）：

- test：goal index `[0, 500)`（0–499）；
- train：goal index 500 之后（`self.goal_idxs = range(500, len(goals))`）。

启用 `fix_goal_split=True` 后，所有训练和测试 env 共享 `goal_seed`，保证 train/test 的 goal 不重叠且处处一致。

## 3. 一条真实样本的完整还原

### ① 任务指令

以下是人类指令模式的格式示例；默认训练使用上述合成指令（`webshop/transfer/app.py` 中存有官方示例，均为真实格式）：

```text
i need a blue long sleeve shirt for women, and price lower than 30.00 dollars
```

### ② 环境观测 obs

HTML 页面被 `convert_html_to_text` 剥掉标签（` [SEP] ` 连接可见文本），再由 `WebshopEnvironmentManager.format_obs` 去掉指令前缀，变成带引号条目：

```python
# tests/trainer/ppo/test_paw_use_weight.py（按 format_obs 真实输出格式构造）
WEBSHOP_RESULTS = (
    "'Back to Search' [SEP] 'Page 1 (Total results: 50)' [SEP] 'Next >' [SEP] "
    "'B09KP78G37' [SEP] 'Women's Long Sleeve Shirt, Blue, X-Large' [SEP] '$15.99' [SEP] "
    "'B07XYZ1234' [SEP] 'Men's Shirt' [SEP] '$10.0 to $12.5'"
)
WEBSHOP_ITEM = (
    "'Back to Search' [SEP] '< Prev' [SEP] 'size' [SEP] 'small' [SEP] 'medium' [SEP] "
    "'Women's Long Sleeve Shirt, Blue, X-Large' [SEP] 'Price: $15.99' [SEP] 'Rating: N.A.' [SEP] "
    "'Description' [SEP] 'Features' [SEP] 'Reviews' [SEP] 'Buy Now'"
)
```

搜索结果页一页 10 个商品，每个商品一行（ASIN + 标题 + 价格）。

### ③ 最终送入 Qwen2.5 的 prompt

由 `agent_system/environments/prompts/webshop.py` 的 `WEBSHOP_TEMPLATE`（带历史）或 `WEBSHOP_TEMPLATE_NO_HIS`（无历史）填充，第二步带历史的样子：

```text
You are an expert autonomous agent operating in the WebShop e?commerce environment.
Your task is to: i need a blue long sleeve shirt for women, and price lower than 30.00 dollars.
Prior to this step, you have already taken 2 step(s). Below are the most recent 1 observations
and the corresponding actions you took: [Observation 2: ''Back to Search' [SEP] ...', Action 2: 'click[< prev]']
You are now at step 3 and your current observation is: 'Back to Search' [SEP] '< Prev' [SEP] 'size' [SEP] ...
Your admissible actions of the current situation are: 
[
'click[back to search]',
'click[< prev]',
'click[size]',
'click[small]',
'click[Buy Now]',
].

Now it's your turn to take one action for the current step.
You should first reason step-by-step ... This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, ... present it within <action> </action> tags.
```

- 可用动作由 `format_avail_actions` 生成：有搜索栏时为 `search[<your query>]`，其余为 `click[<可点击元素>]`。
- prompt 超过 **13000 字符**时自动退化为无历史模板（`build_text_obs` 中的保护逻辑）。

### ④ 模型的回复（策略要学的动作）

```text
<think>The task requires a blue long sleeve shirt under $30. The current page shows
a blue X-Large women's shirt at $15.99, which matches size and budget...</think>
<action>click[b09kp78g37]</action>
```

回复被 `projection_f` 解析为环境动作 `search[...]` / `click[...]` 后执行 `env.step`。

### ⑤ 奖励

纯规则、稀疏——只有买对商品（`done` 且 WebShop 原始 reward=1.0）得 **10 分**，其余步全为 0：

```python
# agent_system/environments/env_package/webshop/envs.py
# Redefine reward. We only use rule-based reward - win for 10, lose for 0.
if done and reward == 1.0:
    info['won'] = True
    reward = 10.0
else:
    info['won'] = False
    reward = 0
```

## 4. 关键代码位置索引

| 环节 | 位置 |
|---|---|
| parquet 占位符生成 | `examples/data_preprocess/prepare.py` |
| goal 生成（人类指令 + 价格上限） | `.../webshop/web_agent_site/engine/goal.py` |
| HTML → `[SEP]` 纯文本观测 | `.../webshop/web_agent_site/envs/web_agent_text_env.py`（`convert_html_to_text`） |
| 观测后处理 / prompt 拼接 | `agent_system/environments/env_manager.py`（`WebshopEnvironmentManager.format_obs` / `build_text_obs`） |
| prompt 模板 | `agent_system/environments/prompts/webshop.py` |
| Ray 环境封装 / 奖励重定义 | `agent_system/environments/env_package/webshop/envs.py` |
| PaW use-weight 按 `[SEP]` 切段 | `agent_system/multi_turn_rollout/paw_obs_segments.py`，说明见 [paw_use_weight.md](paw_use_weight.md) 第 13 节 |

## 5. 亲眼看磁盘里的原始数据

两条只读命令：

```bash
# ① 确认 parquet 里确实是空占位符
python3 -c "
import pandas as pd
df = pd.read_parquet('datasets/data/verl-agent-webshop/text/train.parquet')
print(df.columns.tolist())
print(df.iloc[0].to_dict())
"

# ② dump 出真实的商品 + 人类指令样本
python3 -c "
import json
base = 'agent_system/environments/env_package/webshop/webshop/data/'
items = json.load(open(base + 'items_shuffle_1000.json'))
print(json.dumps(items[0], indent=2, ensure_ascii=False)[:2000])
ins = json.load(open(base + 'items_human_ins.json'))
print(json.dumps(ins[0], indent=2, ensure_ascii=False)[:1000])
"
```

## 总结

> 训练数据 = **纯文本**；parquet 只是壳；真正的样本是 rollout 时由 1000 个真实 Amazon 商品 + 人类指令动态拼出来的 **"任务指令 + `[SEP]` 观测 + 可选动作"** prompt，模型输出 `<think>/<action>`，奖励只在成功购买时给 10 分。

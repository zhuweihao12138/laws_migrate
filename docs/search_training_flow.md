# Search 训练流程：从一道问题到一次 GRPO 更新

Search 训练 Agent 决定三件事：什么时候搜索、用什么词搜索、什么时候提交答案。题库提供问题和可接受答案，检索服务提供可查的维基百科段落。每条搜索路径由当前 Agent 在训练时生成。下面以仓库的 [Search GRPO 启动脚本](../examples/grpo_trainer/grpo/run_search.sh) 为准。

## 1. 题目、答案和检索文档从哪里来？

| 本地数据 | 内容 | 在训练中的作用 |
| --- | --- | --- |
| `data/searchR1_processed_direct/train.parquet` | NQ 和 HotpotQA 问答样本 | 每行给出一道题，重置环境时读取问题、答案和来源 |
| `data/searchR1_processed_direct/test.parquet` | 七个来源的问答样本 | 启动脚本将它用作验证集，可以统计总体和各来源的成功率 |
| `wiki-18.jsonl`、`e5_Flat.index` | 维基百科段落和对应的向量索引 | 检索服务用 E5 编码 Agent 写出的查询，用 FAISS 找到相关段落 |

两个 Parquet 文件共 **221,328 行问答样本**。下表按本地文件的 `data_source` 字段计数，每行计一次，同一题在训练时生成的多条轨迹不重复计入。

| 数据来源 | 训练集（行） | 验证集（行） |
| --- | ---: | ---: |
| NQ | 79,168 | 3,610 |
| HotpotQA | 90,447 | 7,405 |
| PopQA | 0 | 14,267 |
| 2WikiMultiHopQA | 0 | 12,576 |
| TriviaQA | 0 | 11,313 |
| MuSiQue | 0 | 2,417 |
| Bamboogle | 0 | 125 |
| **合计** | **169,615** | **51,713** |

例如，训练集里一行的 `env_kwargs` 包含 `question="who sang waiting for a girl like you?"`、`ground_truth.target=["Foreigner"]`、`data_source="nq"`。环境用问题构造第一轮提示，把标准答案留到终局评分。检索服务收到的是 Agent 写出的查询。[数据预处理](../examples/data_preprocess/preprocess_search_r1_dataset.py) · [检索服务](../examples/search/retriever/retrieval_server.py)

## 2. 一道题在环境中怎样运行？

1. **读题。** 第一轮提示提供问题，并要求 Agent 在 `<think>…</think>` 后选择一个动作：搜索或提交答案。
2. **搜索。** Agent 输出 `<search>查询词</search>`。环境从输出中提取动作，向配置的 `/retrieve` 服务发请求，默认取前 3 个段落。搜索这一步的环境奖励为 0。
3. **读结果，再决定。** 环境把返回的文本包在 `<information>…</information>` 中。下一轮提示包含原题、之前搜过的词和对应结果。脚本保留最近 4 步历史。Agent 可以据此改写查询，也可以提交答案。
4. **结束并判分。** 提交 `<answer>答案</answer>` 立即结束。评分器取历史中最后一个完整答案，统一大小写、去除英文标点和冠词、合并多余空格，再和任一参考答案做精确匹配。命中得 1，否则得 0。每条轨迹最多 4 步，**第 4 步先判定终止**。因此，想利用检索结果作答，最迟要在第 3 步发出最后一次搜索。

环境单独记录动作格式是否有效。GRPO 脚本对无效动作所在训练行扣 0.01；任务成功率仍按环境的终局答案得分统计。[提示模板](../agent_system/environments/prompts/search.py) · [动作解析](../agent_system/environments/env_package/search/projection.py) · [环境步进](../agent_system/environments/env_package/search/third_party/skyrl_gym/envs/search/env.py) · [答案评分](../agent_system/environments/env_package/search/third_party/skyrl_gym/envs/search/utils.py)

## 3. 轨迹怎样变成训练样本？

| 一个训练批次 | 脚本设置及含义 |
| --- | --- |
| 取题 | 默认取 256 道题，每题生成 5 条轨迹。同题共享组标识 `uid`，每条轨迹有自己的 `traj_uid` |
| 并发交互 | 满批共 1,280 个环境实例。Search 在管理器内用最多 256 个线程处理环境操作；配置多个检索 URL 时，按环境序号轮流分配。Search 不读取 `envs_per_worker` 或 `val_envs_per_worker` |
| 拆成训练行 | 每条轨迹的每个有效动作产生一行，已经结束的轨迹不再贡献后续行。一次搜索后答对产生两行，两行都拿到整条轨迹的回报 1 |
| 算优势并更新 Agent | 默认在同题的所有有效步上计算分数均值和标准差，再用相对组均值的优势更新模型生成的动作。较长轨迹贡献更多行。检索段落进入下一轮输入；脚本同时对策略使用 KL 约束 |
| 验证 | 验证环境按每批 512 道题、每题 1 个环境创建。记录最后一个有效动作对应的成功标志，按总体和 `data_source` 分别汇总 |

例如，同题的 5 条轨迹都只作答一次，得分依次为 `[1, 1, 0, 0, 0]`，且格式均有效。组均值为 0.4，前两条获得正优势，后三条获得负优势。如果第一条是“搜索后答对”，它会贡献两行得分 1，组均值变为 3/6。这样，成功轨迹中帮助作答的搜索动作也能收到学习信号。[环境创建](../agent_system/environments/env_manager.py) · [并发实现](../agent_system/environments/env_package/search/envs.py) · [轨迹收集](../agent_system/multi_turn_rollout/rollout_loop.py) · [回合奖励](../agent_system/reward_manager/episode.py) · [GRPO 优势计算](../verl/trainer/ppo/core_algos.py)

## 4. 三个案例

以下问题和参考答案均取自本地训练集。动作与检索结果摘要用于演示代码的行为，未引用实际模型轨迹。表中只列发送给环境的动作。

**案例一：NQ，可直接作答。** 题目是 `who sang waiting for a girl like you?`，参考答案是 `Foreigner`。

| 步 | Agent 动作 | 环境结果 |
| --- | --- | --- |
| 1 | `<answer>foreigner.</answer>` | 归一化后匹配 `Foreigner`，立即结束，得 1 |

**案例二：HotpotQA，两次检索后比较。** 题目是 `Which magazine was started first Arthur's Magazine or First for Women?`，参考答案是 `Arthur's Magazine`。

| 步 | Agent 动作 | 本轮结果 | 环境奖励 |
| --- | --- | --- | ---: |
| 1 | `<search>Arthur's Magazine first publication year</search>` | 取得第一本杂志的创刊时间线索 | 0 |
| 2 | `<search>First for Women magazine first publication year</search>` | 取得第二本杂志的时间线索，下一轮可同时看到两次查询和结果 | 0 |
| 3 | `<answer>Arthur's Magazine</answer>` | 匹配参考答案，结束 | 1 |

这条轨迹贡献 3 行训练样本。环境只在提交答案时给 1，训练时三个动作都使用回合回报 1。

**案例三：NQ，精确匹配和步数上限怎样影响得分。** 题目是 `big little lies season 2 how many episodes?`，该行唯一参考答案是 `seven`。

| Agent 的选择 | 结果 |
| --- | --- |
| 提交 `<answer>Seven.</answer>` | 匹配，得 1 |
| 提交 `<answer>7</answer>` | 数字和英文数字词不会互转，得 0 |
| 前三步都搜索，第 4 步又输出 `<search>Big Little Lies episode count</search>` | 到达步数上限，本次查询不会发出，未提交答案，得 0 |

## 5. 在 Search 上加入 World Model 时，预测什么？

仓库的 1.5B PaW 脚本沿用上述搜索、回答和判分流程，并加入观测预测辅助损失。以案例二的第 1 步为例，Agent 生成杂志名查询，环境返回的检索段落就是这一步的下一观测。PaW 从符合条件的观测 token 中选择监督位置。第 3 步提交答案后环境返回空观测，因此该步没有检索文本可用于辅助监督。这个脚本使用 `cmae`，默认选择比例为 0.75。[1.5B PaW 启动脚本](../examples/grpo_trainer/paw/run_search_paw_qwen2.5_1.5b.sh) · [下一观测的训练样本构造](../agent_system/multi_turn_rollout/rollout_loop.py)

## 6. 运行两卡 Qwen2.5-1.5B GRPO 基线

在项目的训练环境中，从仓库根目录执行下列命令。第一条预览配置，第二条前台启动训练。SwanLab 使用当前登录状态或环境中的 `SWANLAB_API_KEY`。[1.5B GRPO 启动脚本](../examples/grpo_trainer/grpo/run_search_grpo_qwen2.5_1.5b.sh)

```bash
launcher=examples/grpo_trainer/grpo/run_search_grpo_qwen2.5_1.5b.sh
bash "$launcher" --cfg job
CUDA_VISIBLE_DEVICES=0,1 bash "$launcher"
```

- **检索。** 默认先向 `http://127.0.0.1:5050/retrieve` 发一次查询。服务可用就复用，端口空闲就用本地 `data/searchR1` 的 E5、FAISS 索引和语料启动服务。自动启动的服务默认和训练共享 GPU，可用 `RETRIEVER_GPUS` 指定其他卡。训练退出时清理本次启动的服务。已有独立服务可直接设置 `SEARCH_URL`。
- **训练和验证。** 默认 210 个 global step，每步 256 道题，每题 5 条轨迹；训练和验证均最多 4 步。每 50 步验证一次，验证集按固定顺序遍历，每批最多 512 题。可在命令末尾传 Hydra 覆盖参数，例如 `trainer.test_freq=10`。
- **梯度诊断。** `GRADIENT_DIAGNOSTICS_ENABLED=True` 为默认值。绝对 step 1、10、20……在参数更新前用原 mini batch 做检测。SwanLab 汇总以 `grad_diag/search/grpo/`、`grad_diag/search/total/` 为前缀，逐批检测写入 `gradient_metrics.jsonl`，真实内部更新写入 `gradient_update_metrics.jsonl`。两份明细和 `train.log` 同在 `outputs/<项目>/<实验>/<时间>/`，可用 `OUTPUT_DIR` 指定目录。
- **观测损失。** 默认纯 GRPO。运行 `OBSERVATION_LOSS_ENABLED=True OBSERVATION_LOSS_COEFFICIENT=0.2 bash "$launcher"` 可启用下一观测预测，诊断会增加 `search/obs` 分量。用 `OBSERVATION_TOKEN_SELECTION_RATIO` 设置监督 token 比例，默认 1。
- **保存和恢复。** 沿用 ALFWorld 的保存频率设置 `save_freq=10`、`temp_save_freq=5`。将 `RESUME_CKPT` 指向包含 `actor/` 的 `global_step_<步数>` 目录后，按原训练的观测损失设置重新运行脚本；诊断沿用恢复后的绝对步数。脚本也支持 ALFWorld 启动器的 `GPU_RESERVE_PERCENT`，默认 0。

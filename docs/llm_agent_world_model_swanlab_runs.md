# LLM-Agent with World Model 实验的 SwanLab 运行索引

以下运行均使用 Qwen2.5-1.5B。点击 ID 可打开对应的 SwanLab 运行页。

合并续训数据时，按表中顺序接续各次运行。同一个训练步在多次运行中都有记录时，以表中顺序靠后的运行记录为准。

尚未完成的训练在对应行中标注。

## 论文主实验

| 训练设置 | World Model 设置 | SwanLab Run ID |
|---|---|---|
| ALFWorld 单任务，纯Agent（GRPO） | 关闭 World Model | [6vcicqxg](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_qwen2.5_1.5b/runs/6vcicqxg)（第 1–110 步）+ [1dt1p9p8](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_qwen2.5_1.5b/runs/1dt1p9p8)（从第 111 步接续） |
| ALFWorld 单任务，Agent（GRPO） + World Model | 观测预测交叉熵，权重 1 | [rxc7zhmh](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_qwen2.5_1.5b/runs/rxc7zhmh) |
| WebShop 单任务，纯Agent（GRPO） | 关闭 World Model | [cdj0vkwf](https://swanlab.cn/@zhuweihao12138/verl_agent_webshop_qwen2.5_1.5b/runs/cdj0vkwf)（第 1–30 步）+ [5j4gg8if](https://swanlab.cn/@zhuweihao12138/verl_agent_webshop_qwen2.5_1.5b/runs/5j4gg8if)（从第 31 步接续） |
| WebShop 单任务，Agent（GRPO） + World Model | 观测预测交叉熵，权重 1 | [i35y40f4](https://swanlab.cn/@zhuweihao12138/verl_agent_webshop_qwen2.5_1.5b/runs/i35y40f4) |
| ALFWorld + WebShop 联合训练，纯Agent（GRPO） | 关闭 World Model | [r9f180la](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/r9f180la)（第 1 次训练）、[cjfs4kxl](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/cjfs4kxl)（第 2 次训练） |
| ALFWorld + WebShop 联合训练，Agent（GRPO） + World Model | 两任务均使用观测预测交叉熵，权重 1 | [3igywvg0](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/3igywvg0) |
| ALFWorld + WebShop 联合训练，Agent（GRPO） + World Model | 两任务均使用观测预测交叉熵，权重 0.2 | [qiu61tud](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/qiu61tud) |
| ALFWorld + WebShop 联合训练，Agent（GRPO） + `use_v4` | 两任务均按后续动作对观测 token 的关注程度加权观测预测交叉熵 | [dyzavmhv](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/dyzavmhv)（第 1–25 步） + [rmrlg6qo](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/rmrlg6qo)（第 26–35 步） + [569580v7](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/569580v7)（第 36–295 步） + [uvfjnpoc](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/uvfjnpoc)（第 296–320 步） |
| ALFWorld + Search 联合训练，纯Agent（GRPO） | 关闭 World Model | [415pkj0q](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_search_qwen2.5_1.5b/runs/415pkj0q)（第 1–60 步） + [gbsrhoxr](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_search_qwen2.5_1.5b/runs/gbsrhoxr)（第 61–65 步） + [g38p5e6n](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_search_qwen2.5_1.5b/runs/g38p5e6n)（第 66–320 步） |
| ALFWorld + Search 联合训练，Agent（GRPO） + World Model | 观测预测交叉熵，权重 1 | [xz0pjkz5](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_search_qwen2.5_1.5b/runs/xz0pjkz5)（第 1–40 步） + [9ik99mqe](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_search_qwen2.5_1.5b/runs/9ik99mqe)（第 41–240 步） + [ln01btkd](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_search_qwen2.5_1.5b/runs/ln01btkd)（第 241–320 步） |
| ALFWorld + Search 联合训练，Agent（GRPO） + `use_v4` | 按后续动作对观测 token 的关注程度加权观测预测交叉熵 | [db9o5rik](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_search_qwen2.5_1.5b/runs/db9o5rik) + [20u5yu8h](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_search_qwen2.5_1.5b/runs/20u5yu8h)（尚未达到第 320 步） |
| WebShop + Search 联合训练，纯Agent（GRPO） | 关闭 World Model | [eaztqcct](https://swanlab.cn/@zhuweihao12138/verl_agent_webshop_search_qwen2.5_1.5b/runs/eaztqcct)（第 1–320 步） |
| WebShop + Search 联合训练，Agent（GRPO） + World Model | 观测预测交叉熵 | [qpz94kg2](https://swanlab.cn/@zhuweihao12138/verl_agent_webshop_search_qwen2.5_1.5b/runs/qpz94kg2)（记录第 1–139 步，取第 1–120 步） + [jr8ts2j8](https://swanlab.cn/@zhuweihao12138/verl_agent_webshop_search_qwen2.5_1.5b/runs/jr8ts2j8)（第 121–320 步） |
| WebShop + Search 联合训练，Agent（GRPO） + `use_v4` | 按后续动作对观测 token 的关注程度加权观测预测交叉熵 | [ep2gpbt3](https://swanlab.cn/@zhuweihao12138/verl_agent_webshop_search_qwen2.5_1.5b/runs/ep2gpbt3)（记录第 1–199 步，取第 1–180 步） + [3kcczutm](https://swanlab.cn/@zhuweihao12138/verl_agent_webshop_search_qwen2.5_1.5b/runs/3kcczutm)（第 181–320 步） |

## GiGPO 实验

| 训练设置 | World Model 设置 | SwanLab Run ID |
|---|---|---|
| ALFWorld + WebShop 联合训练，纯Agent（GiGPO） | 关闭 World Model | [f1vr2ebc](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/f1vr2ebc)（第 1–285 步） + [jjjhv8ka](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/jjjhv8ka)（第 286–320 步） |
| ALFWorld + WebShop 联合训练，Agent（GiGPO） + World Model | 两任务均使用观测预测交叉熵，权重 1 | [446m2p9p](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/446m2p9p)（取第 1–115 步） + [8d99nxjh](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/8d99nxjh)（从第 115 步的检查点接续，记录第 116–320 步） |
| ALFWorld + WebShop 联合训练，Agent（GiGPO） + `use_v4` | 两任务均按后续动作对观测 token 的关注程度加权观测预测交叉熵 | [cx4wchkh](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/cx4wchkh)（第 1–35 步） + [w05c6vcv](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/w05c6vcv)（第 36–180 步） + [ub4ydukv](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/ub4ydukv)（第 181–320 步） |
| ALFWorld + Search 联合训练，纯Agent（GiGPO） | 关闭 World Model | [b0rrbn8c](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_search_qwen2.5_1.5b/runs/b0rrbn8c) + [zsx48yk6](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_search_qwen2.5_1.5b/runs/zsx48yk6)（尚未达到第 320 步） |
| ALFWorld + Search 联合训练，Agent（GiGPO） + World Model | 观测预测交叉熵，权重 1 | [3vorjqmm](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_search_qwen2.5_1.5b/runs/3vorjqmm) + [pm84sv89](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_search_qwen2.5_1.5b/runs/pm84sv89) + [3htbzpem](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_search_qwen2.5_1.5b/runs/3htbzpem) + [j733odi5](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_search_qwen2.5_1.5b/runs/j733odi5)（尚未达到第 320 步） |
| ALFWorld + Search 联合训练，Agent（GiGPO） + `use_v4` | 按后续动作对观测 token 的关注程度加权观测预测交叉熵 | [yu189qvg](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_search_qwen2.5_1.5b/runs/yu189qvg)（尚未达到第 320 步） |
| WebShop + Search 联合训练，纯Agent（GiGPO） | 关闭 World Model | [ebilxzp2](https://swanlab.cn/@zhuweihao12138/verl_agent_webshop_search_qwen2.5_1.5b/runs/ebilxzp2)（第 1–320 步） |
| WebShop + Search 联合训练，Agent（GiGPO） + World Model | 观测预测交叉熵，权重 1 | [8pv2pu4l](https://swanlab.cn/@zhuweihao12138/verl_agent_webshop_search_qwen2.5_1.5b/runs/8pv2pu4l)（取第 1–20 步） + [akbaeg1d](https://swanlab.cn/@zhuweihao12138/verl_agent_webshop_search_qwen2.5_1.5b/runs/akbaeg1d)（取第 21–40 步） + [m6tdl1nl](https://swanlab.cn/@zhuweihao12138/verl_agent_webshop_search_qwen2.5_1.5b/runs/m6tdl1nl)（记录第 41–245 步，取第 41–240 步） + [u0yp0ufl](https://swanlab.cn/@zhuweihao12138/verl_agent_webshop_search_qwen2.5_1.5b/runs/u0yp0ufl)（第 241–320 步） |
| WebShop + Search 联合训练，Agent（GiGPO） + `use_v4` | 按后续动作对观测 token 的关注程度加权观测预测交叉熵 | [94lt9djb](https://swanlab.cn/@zhuweihao12138/verl_agent_webshop_search_qwen2.5_1.5b/runs/94lt9djb)（记录第 1–39 步，取第 1–20 步） + [1zg3jfoo](https://swanlab.cn/@zhuweihao12138/verl_agent_webshop_search_qwen2.5_1.5b/runs/1zg3jfoo)（第 21–320 步） |

## 消融实验

| 训练设置 | World Model 设置 | SwanLab Run ID |
|---|---|---|
| ALFWorld + WebShop 联合训练，Agent（GRPO） + `use_v4`（仅观测级加权） | 按观测获得的总注意力加权，同一条观测内的有效 token 权重相同 | [i53l952k](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/i53l952k)（第 1–320 步） |
| ALFWorld + WebShop 联合训练，Agent（GRPO） + `use_v4`（仅 token 级加权） | 以每条观测内的平均注意力为基准计算 token 权重，观测级因子设为 1 | [8lw1pyg3](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/8lw1pyg3)（第 1–238 步，已结束，未达到第 320 步） |
| ALFWorld + WebShop 联合训练，Agent（GRPO） + `use_v4`（全局观测 token 加权） | 在同一任务的 mini batch 内，对各条可读观测的平均注意力再取平均，以此为基准计算 token 权重 | [89a5gp5u](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/runs/89a5gp5u)（第 1–320 步） |

对话中分享的 `9qkuza` 是 SwanLab 项目视图 ID。[项目视图](https://swanlab.cn/@zhuweihao12138/verl_agent_alfworld_webshop_qwen2.5_1.5b/v1/9qkuza/runs)

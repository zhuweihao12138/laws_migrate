# 1) 准备两个 API Key
#    - WANDB_API_KEY: https://wandb.ai/authorize 页面获取（或直接 `wandb login`）
#    - SWANLAB_API_KEY: swanlab.ai -> Settings -> API Key
export WANDB_API_KEY="7386d5c0be21dc4af21e76f3a9ea42cc6066401b"
export SWANLAB_API_KEY="yCWdXYGU1cbgYjplDjt9O"

# 2) 只传 --entity 和 --project，不传 --runs 即代表迁移该项目下的所有实验
#    目标 SwanLab 项目默认与 wandb 项目同名，可用 --swanlab-project 覆盖
python scripts/migrate_wandb_to_swanlab.py \
    --entity z746026882-south-china-university-of-technology \
    --project mm-upt \
    --mode cloud

export WANDB_API_KEY="7386d5c0be21dc4af21e76f3a9ea42cc6066401b"
export WANDB_MODE=online
export CUDA_VISIBLE_DEVICES=4,5
/home/weihao/miniconda3/envs/paw/bin/python \
  diagnostics/cmae_defect/run_diagnosis.py \
  --num-tasks 128 \
  --max-steps 50 \
  --batch-size 128 \
  --device cuda:0
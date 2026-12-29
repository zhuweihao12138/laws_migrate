# CMAE defect diagnosis

This folder is independent from the training code. It loads the base model and
the requested PaW checkpoints, runs ALFWorld episodes without updating
parameters, and measures how CMAE distributes token-level learning force.

Run in the same environment used for PaW training:

```bash
python diagnostics/cmae_defect/run_diagnosis.py --num-tasks 128 --max-steps 50 --merge-checkpoints
```

The FSDP checkpoints are merged into `model_cache/` inside this folder. Use
`--skip-rollout` to re-analyze the saved transition files and `--skip-wandb`
when WandB is unavailable.

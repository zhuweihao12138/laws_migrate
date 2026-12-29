"""End-to-end entry point for the standalone CMAE diagnosis."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-tasks", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--merge-checkpoints", dest="merge_checkpoints", action="store_true", default=True)
    parser.add_argument("--no-merge-checkpoints", dest="merge_checkpoints", action="store_false")
    parser.add_argument("--skip-rollout", action="store_true")
    parser.add_argument("--skip-wandb", action="store_true")
    args = parser.parse_args()
    common = ["--num-tasks", str(args.num_tasks), "--max-steps", str(args.max_steps), "--seed", str(args.seed),
              "--device", args.device, "--max-new-tokens", str(args.max_new_tokens),
              "--batch-size", str(args.batch_size)]
    if not args.skip_rollout:
        cmd = [sys.executable, "-m", "diagnostics.cmae_defect.collect_alfworld", *common]
        if args.merge_checkpoints: cmd.append("--merge-checkpoints")
        subprocess.run(cmd, cwd=ROOT, check=True)
    cmd = [sys.executable, "-m", "diagnostics.cmae_defect.make_report", "--device", args.device]
    if args.skip_wandb: cmd.append("--skip-wandb")
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__": main()

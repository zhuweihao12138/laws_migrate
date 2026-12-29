"""Model/checkpoint preparation for the standalone diagnostic."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL = Path("/mnt/Datasets/Opensource_pretrained_models/Qwen2.5-1.5B-Instruct")
RUN_DIR = ROOT / "checkpoints/verl_agent_alfworld_qwen2.5_1.5b/grpo_paw_alfworld_cmae0.2_selector0.75_20260930_200959"
MODEL_CACHE = Path(__file__).resolve().parent / "model_cache"

CHECKPOINTS = {
    "base": BASE_MODEL,
    "step120": RUN_DIR / "global_step_120/actor",
    "step160": RUN_DIR / "global_step_160/actor",
}


def _is_hf_model(path: Path) -> bool:
    return (path / "config.json").exists() and any(
        (path / name).exists() for name in ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")
    )


def merge_checkpoint(name: str, output_dir: Path, python: str = sys.executable) -> Path:
    """Merge one FSDP actor checkpoint into a workspace-local HF directory."""
    source = CHECKPOINTS[name]
    if name == "base":
        return source
    if _is_hf_model(output_dir):
        return output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [python, str(ROOT / "scripts/model_merger.py"), "merge", "--backend", "fsdp",
           "--local_dir", str(source), "--target_dir", str(output_dir)]
    print("[model] merging", name, "->", output_dir)
    subprocess.run(cmd, cwd=ROOT, check=True)
    if not _is_hf_model(output_dir):
        raise RuntimeError(f"model merger finished without a HuggingFace model in {output_dir}")
    return output_dir


def prepare_models(model_cache: Path = MODEL_CACHE, python: str = sys.executable, merge: bool = True):
    model_cache.mkdir(parents=True, exist_ok=True)
    paths = {"base": CHECKPOINTS["base"]}
    cached120 = model_cache / "paw_step120"
    cached160 = model_cache / "paw_step160"
    if _is_hf_model(cached120) and _is_hf_model(cached160):
        paths["step120"] = cached120
        paths["step160"] = cached160
    elif merge:
        paths["step120"] = merge_checkpoint("step120", cached120, python)
        paths["step160"] = merge_checkpoint("step160", cached160, python)
    else:
        paths.update({"step120": CHECKPOINTS["step120"], "step160": CHECKPOINTS["step160"]})
    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-cache", type=Path, default=MODEL_CACHE)
    parser.add_argument("--no-merge", action="store_true")
    args = parser.parse_args()
    for name, path in prepare_models(args.model_cache, merge=not args.no_merge).items():
        print(f"{name}\t{path}")


if __name__ == "__main__":
    main()

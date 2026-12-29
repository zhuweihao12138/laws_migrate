"""Collect full ALFWorld episodes for each diagnostic model.

The collector never calls an optimizer.  It writes one JSON object per
transition so model forward analysis can be rerun without touching ALFWorld.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from functools import partial
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from .load_models import prepare_models

# Size of the ALFWorld eval_in_distribution game pool (valid_seen split).  The
# batched collector staggers workers through the shuffled pool with skip();
# the staggering must stay inside the pool or the iterator wraps around and
# reshuffles, breaking task-set alignment with a sequential run.
_EVAL_POOL_SIZE = 140


def _task_type(gamefile: str, task: str) -> str:
    for name in ("pick_and_place", "pick_two_obj_and_place", "look_at_obj_in_light",
                 "pick_heat_then_place_in_recep", "pick_cool_then_place_in_recep",
                 "pick_clean_then_place_in_recep"):
        if name in str(gamefile) or name in str(task):
            return name
    return "unknown"


def _make_env(num_tasks: int, seed: int, max_steps: int, eval_dataset: str, batch_size: int = 1):
    from agent_system.environments.env_manager import AlfWorldEnvironmentManager
    from agent_system.environments.env_package.alfworld import alfworld_projection, build_alfworld_envs

    config_path = Path(__file__).resolve().parents[2] / "agent_system/environments/env_package/alfworld/configs/config_tw.yaml"
    resources = {"num_cpus": 0.25}
    # env_num=1 with group_n=batch_size: every worker receives the SAME seed,
    # so all workers iterate the same shuffled game sequence as the
    # batch_size=1 run (this mirrors the training-time group sampling).
    raw_env = build_alfworld_envs(
        str(config_path), seed, 1, batch_size, is_train=False,
        env_kwargs={"eval_dataset": eval_dataset}, resources_per_worker=resources, envs_per_worker=1,
    )
    config = OmegaConf.create({
        "env": {"history_length": 2, "max_steps": max_steps, "env_name": "alfworld/AlfredTWEnv"},
    })
    env = AlfWorldEnvironmentManager(raw_env, partial(alfworld_projection), config)

    if batch_size > 1:
        # Stagger worker i to start at position i*games_per_env of the shared
        # sequence.  The union over workers then equals the first num_tasks
        # games -- the exact task set (and task_index numbering) of a
        # sequential batch_size=1 run.
        import ray
        games_per_env = math.ceil(num_tasks / batch_size)
        assert batch_size * games_per_env <= _EVAL_POOL_SIZE, (
            f"batch_size={batch_size} x games_per_env={games_per_env} skips past the eval game "
            f"pool (~{_EVAL_POOL_SIZE} games); the iterator would wrap around and break "
            "task-set alignment. Use a smaller --batch-size or fewer --num-tasks."
        )
        ray.get([worker.skip.remote(i * games_per_env) for i, worker in enumerate(raw_env.workers)])
    return env


def _load_model(path: Path, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16 if device.startswith("cuda") else torch.float32,
                                                 trust_remote_code=True, low_cpu_mem_usage=True)
    model.to(device).eval()
    return model, tokenizer


def _generate_batch(model, tokenizer, prompts: list[str], device: str, max_new_tokens: int) -> list[str]:
    if hasattr(tokenizer, "apply_chat_template"):
        prompts = [tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                 add_generation_prompt=True)
                   for prompt in prompts]
    # Left padding keeps every sequence ending at the same position so the
    # generated continuations line up across the batch.
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    inputs = tokenizer(prompts, return_tensors="pt", add_special_tokens=False, padding=True)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    generated = output[:, inputs["input_ids"].shape[1]:]
    return [text.strip() for text in tokenizer.batch_decode(generated, skip_special_tokens=True)]


def collect_model(model_name: str, model_path: Path, output_path: Path, num_tasks: int,
                  max_steps: int, seed: int, device: str, max_new_tokens: int,
                  eval_dataset: str = "eval_in_distribution", batch_size: int = 1):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model, tokenizer = _load_model(model_path, device)
    env = _make_env(num_tasks, seed + 1000, max_steps, eval_dataset, batch_size)
    # All workers share one seed and iterate the same shuffled game sequence;
    # worker i starts at position i*games_per_env, so task_index equals the
    # sequence position and matches the sequential (batch_size=1) numbering --
    # the task set is identical for any batch size.
    games_per_env = math.ceil(num_tasks / batch_size)
    rows = []
    manifest = []
    won_count = 0
    pbar = tqdm(total=num_tasks, desc=f"[{model_name}] rollout", unit="task")
    for wave in range(games_per_env):
        observations, infos = env.reset({})
        prompts = list(observations["text"])
        raw_obs = list(observations["anchor"])
        tasks = list(env.tasks) if env.tasks else [""] * batch_size
        task_types = [_task_type(infos[i].get("extra.gamefile", ""), tasks[i]) for i in range(batch_size)]
        # Worker i plays sequence position i*games_per_env + wave in this wave.
        # Workers whose whole block lies beyond num_tasks stay masked for the
        # entire run and are only stepped with a no-op to satisfy the env API.
        task_indices = [i * games_per_env + wave for i in range(batch_size)]
        active = [task_indices[i] < num_tasks for i in range(batch_size)]
        counted = [False] * batch_size
        for i in range(batch_size):
            if active[i]:
                manifest.append({"task_index": task_indices[i], "task": tasks[i], "task_type": task_types[i],
                                 "seed": seed + 1000 + task_indices[i], "initial_observation": str(raw_obs[i])})
        for step in range(max_steps):
            active_idx = [i for i in range(batch_size) if active[i]]
            if not active_idx:
                break
            actions = ["look"] * batch_size  # no-op filler for finished workers
            generated = _generate_batch(model, tokenizer, [prompts[i] for i in active_idx],
                                        device, max_new_tokens)
            for i, action_text in zip(active_idx, generated):
                actions[i] = action_text
            next_observations, rewards, dones, next_infos = env.step(actions)
            next_prompts = list(next_observations["text"])
            next_raw_obs = list(next_observations["anchor"])
            for i in active_idx:
                rows.append({
                    "model": model_name, "task_index": task_indices[i], "task": tasks[i], "task_type": task_types[i],
                    "step": step, "prompt": prompts[i], "observation": raw_obs[i], "action": actions[i],
                    "wm_prompt": prompts[i] + "\n" + actions[i] + "\nDo not think. Directly output the observation.",
                    "next_observation": next_raw_obs[i], "next_prompt": next_prompts[i],
                    "reward": float(rewards[i]), "done": bool(dones[i]),
                    "won": float(next_infos[i].get("won", 0.0)),
                })
                if bool(dones[i]):
                    active[i] = False
                    counted[i] = True
                    if float(next_infos[i].get("won", 0.0)) > 0:
                        won_count += 1
                    pbar.update(1)
            prompts, raw_obs = next_prompts, next_raw_obs
            pbar.set_postfix(step=f"{step + 1}/{max_steps}", active=len(active_idx),
                             trans=len(rows), won=won_count)
        for i in range(batch_size):
            if active[i] and not counted[i]:
                pbar.update(1)  # task exhausted max_steps without finishing
    pbar.close()
    # Waves complete interleaved task indices; restore the sequential task
    # order of a batch_size=1 run before writing.
    rows.sort(key=lambda row: (row["task_index"], row["step"]))
    manifest.sort(key=lambda entry: entry["task_index"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output_path.parent / "task_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        import ray
        ray.shutdown()
    except Exception:
        pass
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-tasks", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--model-cache", type=Path, default=Path(__file__).parent / "model_cache")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "outputs")
    parser.add_argument("--merge-checkpoints", dest="merge_checkpoints", action="store_true", default=True)
    parser.add_argument("--no-merge-checkpoints", dest="merge_checkpoints", action="store_false")
    args = parser.parse_args()
    paths = prepare_models(args.model_cache, merge=args.merge_checkpoints)
    for name, path in paths.items():
        if name == "base" or args.merge_checkpoints:
            count = collect_model(name, path, args.output_dir / f"transitions_{name}.jsonl",
                                   args.num_tasks, args.max_steps, args.seed, args.device, args.max_new_tokens,
                                   batch_size=args.batch_size)
            print(f"{name}: wrote {count} transitions")
    combined = args.output_dir / "transitions.jsonl"
    with combined.open("w") as target:
        for name in paths:
            source = args.output_dir / f"transitions_{name}.jsonl"
            if source.exists():
                with source.open() as handle:
                    for line in handle:
                        target.write(line)


if __name__ == "__main__":
    main()

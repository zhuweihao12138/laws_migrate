"""Replay frozen batches, then compare native Adam steps from the same state."""
import argparse
import copy
import json
import math
from pathlib import Path

from .recording import TASKS, clean


def first_native_batch(batch, world_size=2, rollout_n=1):
    """Select the first native minibatch independently within each DP shard."""
    runtime = batch.meta_info["task_runtime"]
    if len(batch) % world_size:
        raise ValueError("Saved batch does not divide into the recorded DP ranks")
    rows = len(batch) // world_size
    mini = int(runtime["actor_ppo_mini_batch_size"]) * int(rollout_n) // world_size
    size = min(rows, mini)
    indices = [rank * rows + i for rank in range(world_size) for i in range(size)]
    selected = copy.deepcopy(batch.select_idxs(indices))
    selected.meta_info["selected_indices"] = indices
    selected.meta_info["obs_diag_sample"] = False
    selected.meta_info.pop("obs_diag_replay_directory", None)
    return selected


def score_probes(group, shared):
    from verl import DataProto
    result = {}
    for task in TASKS:
        data = DataProto.load_from_disk(Path(shared) / "probes" / f"{task}.pkl")
        values = group.training_probe_score(data)
        result[task] = float(values.batch["nll_sum"].double().sum() /
                             values.batch["action_tokens"].double().sum())
        if not math.isfinite(result[task]):
            raise RuntimeError(f"Invalid replay score: {task}")
    return result


def verify_scores(actual, expected, tolerance):
    differences = {task: abs(actual[task] - expected[task]["action_nll"]) for task in TASKS}
    if max(differences.values()) > tolerance:
        raise RuntimeError(f"Replay differs from original training; stop causal comparisons: {differences}")
    return differences


def replay_worker_class():
    from verl.single_controller.base.decorator import Dispatch, register
    from diagnostics.observation_interference.worker import DiagnosticWorker
    from .worker import TrainingDiagnosticWorker

    class ReplayWorker(TrainingDiagnosticWorker, DiagnosticWorker):
        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def replay_control(self, command, **kwargs):
            if command == "remember_initial":
                from diagnostics.observation_interference.state import Snapshot
                self._replay_initial = Snapshot(self.actor_module_fsdp, self.actor_optimizer,
                                                self.actor_lr_scheduler, self.actor)
                return True
            if command == "restore_initial":
                check = self._replay_initial.restore(self.actor_module_fsdp, self.actor_optimizer,
                                                     self.actor_lr_scheduler, self.actor)
                del self._replay_initial
                if not check["restored"]:
                    raise RuntimeError(f"Initial replay state differs: {check}")
                return check
            if command == "capture_delta":
                # move_equal_norm subtracts its direction, so store minus Adam's delta.
                self._diagnostic_gradients[kwargs["key"]] = {
                    name: self._diagnostic_snapshot.parameters[name].float() - param.detach().float().cpu()
                    for name, param in self.actor_module_fsdp.named_parameters()}
                return True
            if command == "finish":
                self._restore()
                self._diagnostic_gradients.clear()
                del self._diagnostic_snapshot
                return True
            raise ValueError(command)

    return ReplayWorker


class ReplayRunner:
    def run(self, config, root, window, target, tolerance):
        import torch
        from verl import DataProto
        from verl.trainer.main_ppo import build_trainer
        from diagnostics.observation_interference.state import restore_rng
        from diagnostics.observation_interference.storage import atomic_json
        root, window = Path(root), Path(window)
        state = json.loads((window / "manifest.json").read_text())
        start, end = state["candidate"]["start"], state["candidate"]["end"]
        target = target or start + 1
        if not start < target <= end:
            raise ValueError(f"--step must be in [{start + 1}, {end}]")
        trainer = build_trainer(config, actor_worker_cls=replay_worker_class(),
                                create_environments=False, show_config=False)
        trainer.init_workers()
        group = trainer.actor_rollout_wg
        shared = root.parent / "shared"
        checkpoint = window / "checkpoints" / f"global_step_{start}"

        def reset():
            if start:
                group.load_checkpoint(str(checkpoint / "actor"), del_local_after_load=False)
            else:
                group.training_diagnostic_state("load_initial", directory=str(checkpoint))

        def update(step):
            directory = window / f"step_{step:06d}"
            driver = torch.load(directory / "driver_state.pt", weights_only=False)
            if driver["world_size"] != group.world_size:
                raise ValueError("Replay requires the original world size")
            restore_rng(driver["rng"])
            group.training_diagnostic_state("load_replay_rng", directory=str(directory))
            batch = DataProto.load_from_disk(directory / "batch.pkl")
            batch.meta_info.pop("obs_diag_replay_directory", None)
            batch.meta_info["obs_diag_sample"] = False
            return batch

        # Verify the complete saved window before interpreting any intervention.
        reset()
        if not start:
            group.replay_control("remember_initial")
        verification = []
        for step in range(start + 1, end + 1):
            group.update_actor(update(step))
            actual = score_probes(group, shared)
            expected = json.loads((root / "observation_diagnostics/probe_scores" / f"step_{step:06d}.json").read_text())["after"]
            verification.append(dict(step=step, scores=actual,
                                     absolute_error=verify_scores(actual, expected, tolerance)))
        fingerprints = group.training_diagnostic_state("fingerprint")
        expected_fingerprints = json.loads((window / "checkpoints" / f"global_step_{end}" /
                                           "observation_diagnostics_fingerprints.json").read_text())
        if fingerprints != expected_fingerprints:
            raise RuntimeError("Replay model/Adam/scheduler fingerprint differs from the retained endpoint")
        # Reload the start state, including populated Adam and its schedule.
        # Step zero has no checkpoint model copy, so restore the initial model shards.
        if not start:
            group.replay_control("restore_initial")
        reset()
        for step in range(start + 1, target):
            group.update_actor(update(step))
        batch = first_native_batch(update(target), group.world_size, config.actor_rollout_ref.rollout.n)
        before = score_probes(group, shared)
        expected_before = json.loads((root / "observation_diagnostics/probe_scores" / f"step_{target:06d}.json").read_text())["before"]
        verify_scores(before, expected_before, tolerance)
        baseline = group.diagnostic_control("begin")
        branches = {}
        try:
            for label, coefficient in (("without_obs", 0.), ("with_obs", 1.)):
                current = copy.deepcopy(batch)
                current.meta_info["diagnostic_obs_coef"] = coefficient
                output = group.diagnostic_step(current)
                result = output.non_tensor_batch["diagnostic_result"][0]
                if not result["valid"]:
                    raise RuntimeError(f"Invalid native intervention: {result}")
                group.replay_control("capture_delta", key=label)
                scores = score_probes(group, shared)
                branches[label] = dict(update=clean(result), scores=scores,
                                       delta_nll={task: scores[task] - before[task] for task in TASKS})
                group.diagnostic_control("restore")
            radius = branches["without_obs"]["update"]["delta_norm"]
            for label in ("without_obs", "with_obs"):
                moves = group.diagnostic_control("move", direction=label, radius=radius)
                if not all(move["valid"] for move in moves):
                    raise RuntimeError(f"Equal-length movement failed: {moves}")
                scores = score_probes(group, shared)
                branches[label + "_equal_length"] = dict(movement=moves, scores=scores,
                    delta_nll={task: scores[task] - before[task] for task in TASKS})
        finally:
            group.replay_control("finish")
        result = dict(step=target, window=state, replay_verification=verification,
                      endpoint_fingerprints=fingerprints, baseline=baseline,
                      before=before, branches=branches,
                      limitation="Local fixed-action scores, not environment success rates or proof of an Adam-history root cause")
        destination = root.parent / "analysis" / f"replay_step_{target:06d}.json"
        atomic_json(destination, clean(result))
        return str(destination)


def main(argv=None):
    import ray
    from omegaconf import OmegaConf
    from diagnostics.observation_interference.resources import ray_options, clean_ray_session
    from diagnostics.observation_interference.gpus import selected_pair
    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
    from .run import ROOT, isolated_runtime, runtime_environment
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path, help="The grpo_obs run directory")
    parser.add_argument("--step", type=int)
    parser.add_argument("--gpus")
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args(argv)
    root = args.run_dir.resolve()
    if not root.is_relative_to(ROOT):
        parser.error("Run directory must be in the workspace")
    window = root / "observation_diagnostics/window"
    if not (window / "manifest.json").exists():
        parser.error("No retained candidate/confirmed window")
    config = OmegaConf.load(root / "resolved_config.yaml")
    OmegaConf.update(config, "actor_rollout_ref.diagnostic_cached_only", True, force_add=True)
    config.trainer.logger = ["console"]
    with isolated_runtime(), selected_pair(args.gpus):
        session = None
        try:
            options = OmegaConf.to_container(config.ray_init, resolve=True)
            options["runtime_env"] = OmegaConf.to_container(OmegaConf.merge(get_ppo_ray_runtime_env(), options.get("runtime_env", {})), resolve=True)
            options["runtime_env"].setdefault("env_vars", {}).update(runtime_environment())
            ray.init(**ray_options(options))
            session = ray._private.worker._global_node.get_session_dir_path()
            runner = ray.remote(num_cpus=1)(ReplayRunner).remote()
            print(ray.get(runner.run.remote(config, str(root), str(window), args.step, args.tolerance)))
        finally:
            ray.shutdown()
            clean_ray_session(session)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

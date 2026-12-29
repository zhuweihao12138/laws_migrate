"""Production fit() with local collector/worker adapters for observation only."""
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch

from diagnostics.observation_interference.batches import save_batch
from diagnostics.observation_interference.state import rng_state, restore_rng
from diagnostics.observation_interference.storage import atomic_json
from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer, _strip_wm_for_logprob

from .recording import TASKS, Recorder, WindowStore, behavior_metrics, digest_file, episode_records


def prepare_probes(source, shared, rows=64):
    source, destination = Path(source), Path(shared) / "probes"
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["rows"] != rows or manifest["source"] != str(source.resolve()):
            raise ValueError("Shared probe configuration changed")
        for task in TASKS:
            if digest_file(source / f"{task}.pkl") != manifest[task]["source_sha256"]:
                raise ValueError("Healthy source probes changed")
            if digest_file(destination / f"{task}.pkl") != manifest[task]["sha256"]:
                raise ValueError("Shared probes changed")
        return manifest
    manifest = dict(rows=rows, source=str(source.resolve()))
    for task in TASKS:
        path = source / f"{task}.pkl"
        batch = DataProto.load_from_disk(path)
        if "diagnostic_action_mask" not in batch.batch:
            raise ValueError("Probe must contain the original-token action mask")
        episodes = {}
        weight = batch.batch.get("diagnostic_nll_weight", torch.ones(len(batch)))
        for i in range(len(batch)):
            if (bool(batch.non_tensor_batch["diagnostic_success"][i]) and float(weight[i]) > 0
                    and float(batch.batch["diagnostic_action_mask"][i].sum()) > 0):
                episodes.setdefault(str(batch.non_tensor_batch["traj_uid"][i]), []).append(i)
        eligible = [index for offset in range(max(map(len, episodes.values()), default=0))
                    for uid in sorted(episodes) for index in episodes[uid][offset:offset + 1]]
        if len(eligible) < rows:
            raise ValueError(f"Need {rows} valid unpadded successful probe rows for {task}; got {len(eligible)}")
        selected = copy.deepcopy(batch.select_idxs(eligible[:rows]))
        _strip_wm_for_logprob(selected)
        selected.meta_info = dict(probe_micro_batch_size=8, temperature=1.)
        save_batch(destination / f"{task}.pkl", selected)
        ids = sorted(set(map(str, selected.non_tensor_batch["diagnostic_task_id"])))
        if not ids or any(i in ("", "None") for i in ids):
            raise ValueError("Probe lacks real environment goal IDs")
        manifest[task] = dict(task_ids=ids, indices=eligible[:rows], source_sha256=digest_file(path),
                              sha256=digest_file(destination / f"{task}.pkl"))
    atomic_json(manifest_path, manifest)
    return manifest


class EnvironmentCapture:
    def __init__(self, env):
        self.env, self.dones = env, []

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, *args, **kwargs):
        return self.env.reset(*args, **kwargs)

    def step(self, *args, **kwargs):
        output = self.env.step(*args, **kwargs)
        self.dones.append(np.asarray(output[2]).reshape(-1).astype(bool))
        return output


class CollectorAdapter:
    def __init__(self, collector, trainer, task):
        self.collector, self.trainer, self.task = collector, trainer, task
        self._last_progress = None

    def __getattr__(self, name):
        return getattr(self.collector, name)

    def multi_turn_loop(self, gen_batch, actor_rollout_wg, envs, is_train=True):
        gen_batch.meta_info["diagnostic_capture"] = True
        gen_batch.meta_info["diagnostic_log_steps"] = False
        progress = (self.trainer.global_steps, is_train)
        if progress != self._last_progress:
            stage = "训练" if is_train else "测试"
            print(f"[{stage} step {self.trainer.global_steps}/{self.trainer.total_training_steps}] "
                  f"task={self.task}：开始采集轨迹", flush=True)
            self._last_progress = progress
        capture = EnvironmentCapture(envs)
        output = self.collector.multi_turn_loop(gen_batch, actor_rollout_wg, capture, is_train=is_train)
        order = {uid: i for i, uid in enumerate(dict.fromkeys(map(str, output.non_tensor_batch["traj_uid"])))}
        output.non_tensor_batch["obs_diag_done"] = np.array([
            capture.dones[int(step)][order[str(uid)]]
            for uid, step in zip(output.non_tensor_batch["traj_uid"], output.non_tensor_batch["step_idx"])])
        episodes = episode_records(output, int(self.collector.config.env.max_steps))
        trainer = self.trainer
        ids = {e["task_id"] for e in episodes}
        if not ids or ids & {"", "None"}:
            raise ValueError("Rollout did not supply actual task IDs")
        if is_train:
            if ids & set(trainer.probe_manifest[self.task]["task_ids"]):
                raise ValueError(f"Training goals overlap the fixed successful probes for {self.task}")
            path = trainer.shared / "training_goals" / f"step_{trainer.global_steps:06d}.json"
            goals = dict(task=self.task, task_ids=[e["task_id"] for e in episodes])
            reference_path = getattr(trainer, "reference_shared", trainer.shared) / "training_goals" / path.name
            if reference_path.exists() and json.loads(reference_path.read_text()) != goals:
                raise ValueError("Training goal order differs between the paired runs")
            atomic_json(path, goals)
            trainer.record.trajectories("train", trainer.global_steps, self.task, episodes)
            trainer._behavior = behavior_metrics(episodes)
        else:
            trainer._evaluation_episodes.setdefault(self.task, []).extend(episodes)
        return output


class ActorGroupAdapter:
    def __init__(self, group, trainer):
        self.group, self.trainer = group, trainer

    def __getattr__(self, name):
        return getattr(self.group, name)

    def update_actor(self, batch):
        return self.trainer.observed_update(self.group, batch)


class TrainingDiagnosticTrainer(RayPPOTrainer):
    def init_workers(self):
        settings = self.config.trainer.observation_diagnostics
        self.diagnostic_root = Path(settings.output_dir)
        self.shared = self.diagnostic_root.parent.parent / "shared"
        self.record = Recorder(self.diagnostic_root)
        self.probe_manifest = prepare_probes(settings.probe_dir, self.shared, int(settings.probe_rows))
        self.probes = {t: DataProto.load_from_disk(self.shared / "probes" / f"{t}.pkl") for t in TASKS}
        reference = None
        if settings.reference_run:
            reference_root = Path(settings.reference_run)
            if (reference_root / "observation_diagnostics").exists():
                reference_root /= "observation_diagnostics"
            completed = reference_root.parent / "completed.json"
            if not completed.exists():
                raise ValueError("Reference GRPO run must have completed successfully")
            self.reference_shared = reference_root.parent.parent / "shared"
            reference_probe = json.loads((self.reference_shared / "probes/manifest.json").read_text())
            for task in TASKS:
                for key in ("source_sha256", "indices", "task_ids"):
                    if reference_probe[task][key] != self.probe_manifest[task][key]:
                        raise ValueError("The two runs must use identical fixed successful probes")
            reference = {}
            for path in (reference_root / "evaluation").glob("step_*.json"):
                item = json.loads(path.read_text())
                reference[str(item["step"])] = item["scores"]
        self.window = WindowStore(self.diagnostic_root, self.config.trainer.default_local_dir, reference,
                                  settings.window_steps, settings.gap_threshold)
        super().init_workers()
        self.actor_rollout_wg = ActorGroupAdapter(self.actor_rollout_wg, self)
        self._behavior, self._evaluation_episodes = {}, {}
        for task in self.task_contexts.values():
            task.collector = CollectorAdapter(task.collector, self, task.name)

    def scores(self):
        random = rng_state()
        try:
            scores = {}
            for task, probe in self.probes.items():
                result = self.actor_rollout_wg.training_probe_score(copy.deepcopy(probe))
                totals = result.batch["nll_sum"].double()
                counts = result.batch["action_tokens"].double()
                value = float(totals.sum() / counts.sum()) if float(counts.sum()) else None
                if value is None or not math.isfinite(value):
                    raise RuntimeError(f"Nonfinite/empty fixed-action score for {task}")
                scores[task] = dict(action_nll=value, per_row_nll=(totals / counts.clamp_min(1)).tolist(),
                                    action_tokens=counts.tolist())
            return scores
        finally:
            restore_rng(random)

    def observed_update(self, group, batch):
        step = self.global_steps
        task = self._current_task
        settings = self.config.trainer.observation_diagnostics
        if not getattr(self, "_swanlab_recorded", False) and "swanlab" in self.config.trainer.logger:
            import swanlab
            run = swanlab.get_run()
            atomic_json(self.diagnostic_root / "swanlab.json", dict(id=run.id, url=run.url))
            self._swanlab_recorded = True
        task_step = task.completed_updates + 1
        batch.meta_info["obs_diag_sample"] = task_step == 1 or task_step % int(settings.gradient_interval) == 0
        before = self.scores()
        random = rng_state()
        self.window.cache_batch(step, batch, dict(rng=random, task=task.name, step=step,
                                                task_step=task_step, world_size=group.world_size))
        if self.window.reference is not None:
            batch.meta_info["obs_diag_replay_directory"] = str(self.diagnostic_root / "rolling" / f"step_{step:06d}")
        mask = batch.batch["loss_mask"][:, -batch.batch["responses"].shape[1]:] if batch.meta_info.get("multi_turn") else batch.batch["response_mask"]
        if "wm_obs_mask_resp" in batch.batch:
            mask = mask * (1 - batch.batch["wm_obs_mask_resp"])
        count = float(mask.sum())
        nonzero = float(((batch.batch["advantages"].abs() > 1e-12) * mask).sum())
        output = group.update_actor(batch)
        after = self.scores()
        metrics = dict(self._behavior, nonzero_advantage_ratio=nonzero / count if count else None)
        for probe_task in TASKS:
            metrics[f"probe/{probe_task}/action_nll"] = after[probe_task]["action_nll"]
            metrics[f"probe/{probe_task}/delta_action_nll"] = after[probe_task]["action_nll"] - before[probe_task]["action_nll"]
        for key, value in metrics.items():
            if value is not None:
                output.meta_info["metrics"]["obs_diag/" + key] = [value]
        details = group.training_diagnostic_state("detail")
        self.record.write("updates", step, dict(step=step, task=task.name, task_step=task_step,
                                               metrics=metrics, ranks=details,
                                               validity={key: dict(valid=value is not None,
                                                   reason="" if value is not None else "empty_action_mask_or_episode_set")
                                                   for key, value in metrics.items()}))
        self.record.write("probe_scores", step, dict(step=step, task=task.name, before=before, after=after))
        return output

    def _validate(self):
        random = rng_state()
        self.actor_rollout_wg.training_diagnostic_state("save")
        self._evaluation_episodes = {}
        try:
            self.actor_rollout_wg.training_diagnostic_state("seed", seed=int(self.config.env.seed))
            metrics = super()._validate()
            scores = {t: float(metrics[f"val/{t}/success_rate"]) for t in TASKS}
            targets = {}
            for task in TASKS:
                episodes = self._evaluation_episodes[task]
                self.record.trajectories("eval", self.global_steps, task, episodes)
                targets[task] = sorted(e["task_id"] for e in episodes)
            path = self.shared / "evaluation_targets.json"
            reference_path = getattr(self, "reference_shared", self.shared) / "evaluation_targets.json"
            if reference_path.exists() and json.loads(reference_path.read_text()) != targets:
                raise ValueError("Evaluation goal IDs differ from the reference GRPO run")
            if path.exists() and json.loads(path.read_text()) != targets:
                raise ValueError("Evaluation goal IDs changed across evaluations/runs")
            atomic_json(path, targets)
            self.record.write("evaluation", self.global_steps, dict(step=self.global_steps, scores=scores))
            self.window.evaluation(self.global_steps, scores)
            return metrics
        finally:
            self.actor_rollout_wg.training_diagnostic_state("restore")
            restore_rng(random)

    def _save_checkpoint(self):
        path = Path(self.config.trainer.default_local_dir) / f"global_step_{self.global_steps}"
        # Write sidecars before the production save publishes its latest-step marker.
        atomic_json(path / "observation_diagnostics.json", self.window.state)
        atomic_json(path / "observation_diagnostics_fingerprints.json",
                    self.actor_rollout_wg.training_diagnostic_state("fingerprint"))
        super()._save_checkpoint()
        self.window.checkpoint_saved(self.global_steps)
        self.window.finish()

    def _load_checkpoint(self):
        result = super()._load_checkpoint()
        step = self.global_steps
        if step:
            path = Path(self.config.trainer.resume_from_path) if self.config.trainer.resume_mode == "resume_path" else Path(self.config.trainer.default_local_dir) / f"global_step_{step}"
            state_path = path / "observation_diagnostics.json"
            if not state_path.exists():
                raise ValueError("Diagnostic resume needs its checkpoint sidecar")
            self.window.restore(step, json.loads(state_path.read_text()))
            self.record.rewind(step)
        else:
            self.window.restore(0, dict(candidate=None, confirmed=False, last_check=None))
            self.record.rewind(0)
            if self.window.reference is not None:
                directory = self.diagnostic_root / "initial"
                directory.mkdir(exist_ok=True)
                atomic_json(directory / "model.json", dict(model=self.config.actor_rollout_ref.model.path))
                torch.save(dict(rng=rng_state()), directory / "driver_state.pt")
                self.actor_rollout_wg.training_diagnostic_state("save_initial", directory=str(directory))
        return result

    def fit(self):
        try:
            # No copy of the production training loop is maintained here.
            return super().fit()
        finally:
            self.window.finish()

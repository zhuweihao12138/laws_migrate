"""Small records and a bounded, resumable replay window; no training math."""
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil

from diagnostics.observation_interference.storage import atomic_json

TASKS = ("alfworld", "webshop")


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if hasattr(value, "tolist"):
        return clean(value.tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    with gzip.open(temporary, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(clean(row), ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def episode_records(batch, max_steps):
    """Deduplicate alignment copies by episode and step, not by goal ID."""
    non = batch.non_tensor_batch
    episodes = {}
    keys = ("diagnostic_task_id", "diagnostic_reply", "diagnostic_action",
            "diagnostic_observation", "diagnostic_next_observation", "diagnostic_success",
            "episode_rewards", "episode_lengths", "rewards", "is_action_valid", "obs_diag_done")
    for i, uid in enumerate(non["traj_uid"]):
        uid, step = str(uid), int(non["step_idx"][i])
        episode = episodes.setdefault(uid, {})
        episode.setdefault(step, dict(episode_id=uid, step=step,
                                     **{key: clean(non[key][i]) for key in keys if key in non}))
    output = []
    for uid, steps in episodes.items():
        rows = [steps[k] for k in sorted(steps)]
        first, last = rows[0], rows[-1]
        success = first.get("diagnostic_success")
        if success is None:
            raise ValueError("Missing per-episode success label; batch success_rate is not a substitute")
        limit = (int(first["episode_lengths"]) >= max_steps
                 and not last.get("obs_diag_done", bool(success)))
        reason = "max_steps" if limit else "environment_done"
        last["termination_reason"] = reason
        output.append(dict(episode_id=uid, task_id=str(first.get("diagnostic_task_id", "")),
                           success=bool(success), reward=first.get("episode_rewards"),
                           length=first["episode_lengths"], termination_reason=reason, rows=rows))
    return output


def behavior_metrics(episodes):
    total = failed = stalled = 0
    for episode in episodes:
        previous = None
        for row in episode["rows"]:
            action, reply = row.get("diagnostic_action"), row.get("diagnostic_reply", "")
            matches = re.findall(r"<action>(.*?)</action>", reply, flags=re.S)
            failed += int(len(matches) != 1 or not matches[0].strip())
            stalled += int(previous is not None and bool(action) and action == previous and
                           row.get("diagnostic_observation") == row.get("diagnostic_next_observation"))
            previous = action
            total += 1
    return dict(action_parse_failure_ratio=failed / total if total else None,
                stalled_transition_ratio=stalled / total if total else None,
                max_steps_ratio=sum(e["termination_reason"] == "max_steps" for e in episodes) / len(episodes)
                if episodes else None)


def selected_episodes(episodes, limit=4):
    chosen = []
    for success in (True, False):
        chosen.extend([e for e in episodes if e["success"] == success][:limit // 2])
    used = {e["episode_id"] for e in chosen}
    chosen.extend(e for e in episodes if e["episode_id"] not in used)
    return chosen[:limit]


def link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


class WindowStore:
    """Keep one candidate/confirmed window outside production checkpoint rotation."""
    def __init__(self, root, checkpoint_root, reference=None, width=20, threshold=.1):
        self.root, self.checkpoints = Path(root), Path(checkpoint_root)
        self.width, self.threshold = int(width), float(threshold)
        self.reference = reference
        self.state = dict(candidate=None, confirmed=False, last_check=None)
        state_path = self.root / "window_state.json"
        if state_path.exists():
            self.state = json.loads(state_path.read_text())

    def persist(self):
        atomic_json(self.root / "window_state.json", self.state)
        if self.state["candidate"]:
            atomic_json(self.root / "window/manifest.json", self.state)

    def cache_batch(self, step, batch, driver_state):
        if self.reference is None:
            return
        import copy
        import torch
        from diagnostics.observation_interference.batches import save_batch
        directory = self.root / "rolling" / f"step_{step:06d}"
        directory.mkdir(parents=True, exist_ok=True)
        # DataProto.to() mutates its receiver: never move the live training batch.
        save_batch(directory / "batch.pkl", copy.deepcopy(batch))
        torch.save(driver_state, directory / "driver_state.pt")
        for old in (self.root / "rolling").glob("step_*"):
            if int(old.name.split("_")[-1]) <= step - self.width:
                shutil.rmtree(old)

    def _pin_checkpoint(self, step):
        destination = self.root / "window" / "checkpoints" / f"global_step_{step}"
        if destination.exists():
            return
        source = self.checkpoints / f"global_step_{step}"
        if step == 0:
            source = self.root / "initial"
        if source.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".partial")
            if temporary.exists():
                shutil.rmtree(temporary)
            shutil.copytree(source, temporary, copy_function=link_or_copy)
            temporary.replace(destination)

    def _pin_candidate(self, step, tasks):
        start = max(0, step - self.width)
        window = self.root / "window"
        window.mkdir(parents=True, exist_ok=True)
        for number in range(start + 1, step + 1):
            source = self.root / "rolling" / f"step_{number:06d}"
            if not source.exists():
                raise RuntimeError(f"Replay window is incomplete: {source}")
            shutil.copytree(source, window / source.name, copy_function=link_or_copy)
        self.state.update(candidate=dict(start=start, end=step, tasks=tasks), confirmed=False)
        self._pin_checkpoint(start)
        if not (window / "checkpoints" / f"global_step_{start}").exists():
            raise RuntimeError(f"Window start state is missing at step {start}")

    def evaluation(self, step, scores):
        if self.reference is None or step % self.width or self.state["confirmed"]:
            return
        reference = self.reference.get(str(step))
        if reference is None:
            raise ValueError(f"Reference GRPO evaluation is missing at step {step}")
        tasks = [t for t in TASKS if reference[t] - scores[t] >= self.threshold - 1e-12]
        candidate = self.state["candidate"]
        if candidate:
            if step == candidate["end"] + self.width and set(tasks) & set(candidate["tasks"]):
                self.state.update(confirmed=True, confirmed_at=step)
                self.persist()
                return
            # Keep the old candidate until the next production checkpoint commits.
            # A crash before that checkpoint must still be able to resume it.
            (self.root / "window").replace(self.root / "window_previous")
            self.state.update(candidate=None, confirmed=False)
        if tasks:
            self._pin_candidate(step, tasks)
        self.state["last_check"] = step
        self.persist()

    def checkpoint_saved(self, step):
        candidate = self.state["candidate"]
        if candidate and candidate["end"] == step:
            self._pin_checkpoint(step)
            if not (self.root / "window/checkpoints" / f"global_step_{step}").exists():
                raise RuntimeError(f"Window end checkpoint is missing at step {step}")
        self.persist()
        previous = self.root / "window_previous"
        if previous.exists():
            shutil.rmtree(previous)

    def restore(self, step, state):
        self.state = state
        for path in (self.root / "rolling").glob("step_*"):
            if int(path.name.split("_")[-1]) > step:
                shutil.rmtree(path)
        window, previous = self.root / "window", self.root / "window_previous"
        wanted = state.get("candidate")
        for path in (window, previous):
            manifest = path / "manifest.json"
            on_disk = json.loads(manifest.read_text()) if manifest.exists() else {}
            if wanted and on_disk.get("candidate") == wanted:
                if path == previous:
                    if window.exists():
                        shutil.rmtree(window)
                    previous.replace(window)
                break
        else:
            if wanted:
                raise RuntimeError("Cannot restore the candidate window associated with this checkpoint")
            if window.exists():
                shutil.rmtree(window)
        if previous.exists():
            shutil.rmtree(previous)
        if wanted:
            self._pin_checkpoint(wanted["start"])
            self._pin_checkpoint(wanted["end"])
            for endpoint in (wanted["start"], wanted["end"]):
                if not (window / "checkpoints" / f"global_step_{endpoint}").exists():
                    raise RuntimeError(f"Cannot restore window endpoint {endpoint}")
        self.persist()

    def finish(self):
        if self.state["candidate"]:
            atomic_json(self.root / "window" / "manifest.json", self.state)


class Recorder:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def write(self, kind, step, value):
        atomic_json(self.root / kind / f"step_{step:06d}.json", clean(value))

    def trajectories(self, kind, step, task, episodes):
        self.write(f"{kind}/{task}/episodes", step,
                   [{k: v for k, v in e.items() if k != "rows"} for e in episodes])
        rows = [r for e in selected_episodes(episodes) for r in e["rows"]]
        write_rows(self.root / kind / task / f"step_{step:06d}.jsonl.gz", rows)

    def rewind(self, step):
        # Only remove records generated by this observer after the loaded checkpoint.
        for path in self.root.rglob("step_*.*"):
            if "window" in path.parts or "rolling" in path.parts:
                continue
            match = re.fullmatch(r"step_(\d+)\.(json|jsonl.gz)", path.name)
            if match and int(match[1]) > step:
                path.unlink()

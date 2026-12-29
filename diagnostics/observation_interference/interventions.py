"""Independent one-step branches; never chain a branch onto a previous branch."""
import math

from .progress import emit
from .storage import atomic_json


def run_interventions(runtime):
    from .runtime import COMPONENTS, TASKS
    r = runtime
    prefix = r.out / "parts" / r.model
    branches = [("native", f"{task}-action" + suffix) for task in TASKS for suffix in ("", "+obs")]
    branches += [("equal_norm", key.replace("/", "-")) for key in COMPONENTS]
    # Scope the read-only score cache to this model invocation, never to disk.
    baseline = None
    for repeat in range(r.spec["replicates"]):
        if r.spec["resume"] and all(
            (prefix / f"intervention_{repeat:03d}_{mode}_{branch}.json").exists()
            for mode, branch in branches
        ):
            emit("intervention/resume", model=r.model, repeat=repeat, status="all_branches_complete")
            continue
        r.control("restore")
        baseline_path = prefix / f"baseline_{repeat:03d}.json"
        if baseline is None:
            emit("baseline/compute", model=r.model, repeat=repeat)
            baseline = r.scores(f"{r.model}/repeat{repeat}/baseline")
        else:
            emit("baseline/reuse", model=r.model, repeat=repeat)
        atomic_json(baseline_path, baseline)
        native = {}
        for task in TASKS:
            for obs in (False, True):
                branch = f"{task}-action" + ("+obs" if obs else "")
                path = prefix / f"intervention_{repeat:03d}_native_{branch}.json"
                if r.spec["resume"] and path.exists():
                    import json
                    native[branch] = json.loads(path.read_text())
                    emit("intervention/resume", model=r.model, repeat=repeat, branch=branch)
                    continue
                emit("intervention/branch", model=r.model, repeat=repeat, branch=branch, mode="native_adam_one_step")
                before_check = r.control("restore")
                result = {}
                try:
                    batch = r.load_compute(task, repeat)
                    batch.meta_info.update(diagnostic_obs_coef=int(obs), diagnostic_label=f"{r.model}/repeat{repeat}/{branch}")
                    update = r.call("diagnostic_step", batch)
                    after = r.scores(f"{r.model}/repeat{repeat}/{branch}") if update["valid"] else {}
                    result = dict(model=r.model, repeat=repeat, mode="native", branch=branch, task=task,
                                  with_observation=obs, before=baseline, after=after, update=update,
                                  restore_before=before_check, valid=update["valid"], reason=update["reason"])
                finally:
                    after_check = r.control("restore")
                result["restore_after"] = after_check
                atomic_json(path, result)
                native[branch] = result
        norms = [native[f"{task}-action"]["update"].get("delta_norm")
                 for task in TASKS if native[f"{task}-action"]["valid"]]
        radius = sum(norms) / 2 if len(norms) == 2 and all(x is not None and math.isfinite(x) and x > 0 for x in norms) else None
        r.control("clear_gradients")
        for key in COMPONENTS:
            task, component = key.split("/")
            branch = key.replace("/", "-")
            path = prefix / f"intervention_{repeat:03d}_equal_norm_{branch}.json"
            if r.spec["resume"] and path.exists():
                continue
            if radius is None:
                atomic_json(path, dict(model=r.model, repeat=repeat, mode="equal_norm", branch=branch,
                                       task=task, valid=False, reason="two_valid_nonzero_action_only_updates_required"))
                continue
            r.measure(task, component, repeat)
            result = {}
            before_check = r.control("restore")
            try:
                update = r.control("move", direction=key, radius=radius, tolerance=r.spec["equal_norm_tolerance"])
                after = r.scores(f"{r.model}/repeat{repeat}/equal_norm/{branch}") if update["valid"] else {}
                result = dict(model=r.model, repeat=repeat, mode="equal_norm", branch=branch, task=task,
                              component=component, before=baseline, after=after, update=update,
                              restore_before=before_check, valid=update["valid"], reason=update["reason"])
            finally:
                after_check = r.control("restore")
                r.control("drop_gradient", key=key)
            result["restore_after"] = after_check
            atomic_json(path, result)

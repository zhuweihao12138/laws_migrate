"""Baseline caching, independent branches and atomic resume without GPUs."""
import json
from types import SimpleNamespace

import pytest

from diagnostics.observation_interference.interventions import run_interventions
from diagnostics.observation_interference.report import collect_rows


class FakeRuntime:
    def __init__(self, out, model="initial", resume=False, baseline_value=2.0):
        self.out, self.model = out, model
        self.spec = {"replicates": 5, "resume": resume, "equal_norm_tolerance": .01}
        self.baseline_value = baseline_value
        self.score_labels, self.commands, self.steps, self.measures = [], [], [], []
        self.state = 0

    def control(self, command, **kwargs):
        self.commands.append(command)
        if command == "restore":
            self.state = 0
            return {"restored": True}
        if command == "move":
            assert self.state == 0
            self.state = 1
            return {"valid": True, "reason": ""}

    def scores(self, label):
        if label.endswith("/baseline"):
            assert self.state == 0
        else:
            assert self.state == 1
        self.score_labels.append(label)
        value = self.baseline_value + self.state
        return {"own/alfworld": {
            "available": True, "grpo": value, "obs_ce": value,
            "reply_nll": value, "action_nll": value,
            "examples": [{"rank": 0, "row_per_rank": 0, "action_nll": value}],
        }}

    def load_compute(self, task, repeat):
        return SimpleNamespace(meta_info={"task": task, "repeat": repeat})

    def call(self, method, batch):
        assert method == "diagnostic_step" and self.state == 0
        self.steps.append(batch.meta_info.copy())
        self.state = 1
        return {"valid": True, "reason": "", "delta_norm": .1,
                "optimizer_updates": 1, "optimizer_step_attempts": 1}

    def measure(self, task, component, repeat):
        self.measures.append((task, component, repeat))


def test_five_repeats_share_only_baseline_and_keep_report_schema(tmp_path, capsys):
    runtime = FakeRuntime(tmp_path)
    run_interventions(runtime)
    assert sum(label.endswith("/baseline") for label in runtime.score_labels) == 1
    assert len(runtime.score_labels) == 1 + 5 * 8
    assert len(runtime.steps) == 20 and len(runtime.measures) == 20
    assert runtime.state == 0
    prefix = tmp_path / "parts/initial"
    baselines = [json.loads((prefix / f"baseline_{i:03d}.json").read_text()) for i in range(5)]
    assert all(value == baselines[0] for value in baselines)
    for path in prefix.glob("intervention_*.json"):
        unit = json.loads(path.read_text())
        assert unit["before"] == baselines[0]
        assert unit["after"]["own/alfworld"]["action_nll"] == 3
        assert unit["restore_before"]["restored"] and unit["restore_after"]["restored"]
    _, _, scores, checks, effects, examples = collect_rows(tmp_path)
    assert len(checks) == 40 and len(scores) == 160 and len(examples) == 40
    assert all(row["delta"] == 1 for row in scores)
    assert len(effects) == 40
    output = capsys.readouterr().out
    assert output.count("baseline/compute") == 1
    assert output.count("baseline/reuse") == 4


def test_complete_resume_does_no_work_or_rewrite_results(tmp_path):
    run_interventions(FakeRuntime(tmp_path))
    originals = {path: path.read_bytes() for path in tmp_path.rglob("*.json")}
    runtime = FakeRuntime(tmp_path, resume=True)
    run_interventions(runtime)
    assert not runtime.score_labels and not runtime.commands and not runtime.steps and not runtime.measures
    assert all(path.read_bytes() == data for path, data in originals.items())


@pytest.mark.parametrize("mode,branch", [("native", "webshop-action"), ("equal_norm", "alfworld-grpo")])
def test_partial_resume_preserves_completed_branches_and_refreshes_baseline(tmp_path, mode, branch):
    run_interventions(FakeRuntime(tmp_path))
    prefix = tmp_path / "parts/initial"
    (prefix / f"intervention_002_{mode}_{branch}.json").unlink()
    originals = {path: path.read_bytes() for path in prefix.glob("intervention_*.json")}
    runtime = FakeRuntime(tmp_path, resume=True, baseline_value=7)
    run_interventions(runtime)
    assert len(runtime.score_labels) == 2
    assert runtime.score_labels[0] == "initial/repeat2/baseline"
    unit = json.loads((prefix / f"intervention_002_{mode}_{branch}.json").read_text())
    assert unit["before"]["own/alfworld"]["action_nll"] == 7
    assert unit["after"]["own/alfworld"]["action_nll"] == 8
    assert all(path.read_bytes() == data for path, data in originals.items())
    assert len(runtime.steps) == (mode == "native")
    assert len(runtime.measures) == (mode == "equal_norm")


def test_baseline_cache_is_not_shared_across_models_or_invocations(tmp_path):
    first = FakeRuntime(tmp_path, baseline_value=2)
    other = FakeRuntime(tmp_path, model="grpo280", baseline_value=4)
    run_interventions(first)
    run_interventions(other)
    assert other.score_labels[0] == "grpo280/repeat0/baseline"
    baseline = json.loads((tmp_path / "parts/grpo280/baseline_004.json").read_text())
    assert baseline["own/alfworld"]["action_nll"] == 4
    # Re-enter on the same runtime with one missing branch: never trust its old baseline file.
    (tmp_path / "parts/initial/intervention_004_native_alfworld-action.json").unlink()
    first.spec["resume"] = True
    first.baseline_value = 9
    first.score_labels.clear()
    run_interventions(first)
    assert first.score_labels[0] == "initial/repeat4/baseline"
    baseline = json.loads((tmp_path / "parts/initial/baseline_004.json").read_text())
    assert baseline["own/alfworld"]["action_nll"] == 9

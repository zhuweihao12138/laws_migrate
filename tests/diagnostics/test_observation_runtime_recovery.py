"""CPU regression checks for worker pressure and retained shutdown streams."""
import ast
import io
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from diagnostics.observation_interference.environments import create_pool
from diagnostics.observation_interference.run import Tee, parse_args
from diagnostics.observation_interference.storage import identity


@pytest.mark.parametrize("probe,configured,expected", [(False, 1, 8), (True, 2, 8), (False, 16, 16)])
def test_diagnostic_pool_groups_actors_without_changing_seeds(monkeypatch, probe, configured, expected):
    manager_module = ModuleType("agent_system.environments.env_manager")
    manager_module.AlfWorldEnvironmentManager = Mock()
    manager_module.WebshopEnvironmentManager = Mock()
    package = ModuleType("agent_system.environments.env_package.alfworld")
    package.build_alfworld_envs = Mock()
    package.alfworld_projection = Mock()
    monkeypatch.setitem(sys.modules, manager_module.__name__, manager_module)
    monkeypatch.setitem(sys.modules, package.__name__, package)
    config = OmegaConf.create({"env": {
        "resources_per_worker": {"num_cpus": .1},
        "alfworld": {"envs_per_worker": configured, "val_envs_per_worker": configured},
    }})
    create_pool("alfworld", config, seed=3000, goals=16, group_size=8, probe=probe)
    args, kwargs = package.build_alfworld_envs.call_args
    assert args[1:5] == (3000, 16, 8, {"num_cpus": .1})
    assert kwargs["envs_per_worker"] == expected
    assert kwargs["is_train"] is not probe

    # Execute the production seed function without importing Ray/TextWorld.
    root = Path(__file__).resolve().parents[2]
    tree = ast.parse((root / "agent_system/environments/env_package/alfworld/envs.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AlfworldEnvs")
    function = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_env_seeds")
    namespace = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), "alfworld-seeds", "exec"), namespace)
    owner = type("Pool", (), {"group_n": 8})()
    grouped = [seed for start in range(0, 128, expected)
               for seed in namespace["_env_seeds"](owner, 3000, start, min(start + expected, 128))]
    assert grouped == [3000 + i // 8 for i in range(128)]


def test_retained_tee_can_write_and_flush_after_log_closes():
    terminal, log = io.StringIO(), io.StringIO()
    stream = Tee(terminal, log)
    assert stream.write("running\n") == 8
    assert log.getvalue() == "running\n"
    log.close()
    assert stream.write("shutdown\n") == 9
    stream.flush()
    assert terminal.getvalue() == "running\nshutdown\n"


def test_default_resume_matches_existing_experiment_manifest():
    # Resume is a control flag; runtime grouping must not require editing YAML.
    fresh = parse_args(["all", "--gpus", "0,1"])
    resumed = parse_args(["all", "--gpus", "0,1", "--resume"])
    assert identity(fresh) == identity(resumed)

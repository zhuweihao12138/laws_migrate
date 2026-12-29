"""Execute environment factory/cleanup methods without starting Ray actors."""

import ast
import os
import sys
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[3]


def _factory(kind, ray):
    path = ROOT / f"agent_system/environments/env_package/{kind}/envs.py"
    tree = ast.parse(path.read_text())
    class_name = "AlfworldEnvs" if kind == "alfworld" else "WebshopMultiProcessEnv"
    factory_name = f"build_{kind}_envs"
    original = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    close = next(node for node in original.body if isinstance(node, ast.FunctionDef) and node.name == "close")
    factory = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == factory_name)
    module = ast.Module(body=[
        ast.ClassDef(name=class_name, bases=[], keywords=[], body=[close], decorator_list=[]), factory,
    ], type_ignores=[])
    namespace = {"ray": ray}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[class_name], namespace[factory_name]


@pytest.mark.parametrize("kind", ["alfworld", "webshop"])
@pytest.mark.parametrize("before_workers", [False, True])
def test_failed_environment_constructor_kills_created_workers(kind, before_workers):
    ray = SimpleNamespace(kill=Mock(), get=Mock())
    cls, factory = _factory(kind, ray)
    expected = [] if before_workers else ["actor_1", "actor_2"]
    instances = []

    def constructor(self, *args, **kwargs):
        instances.append(self)
        if not before_workers:
            setattr(self, "workers" if kind == "alfworld" else "_workers", expected)
        raise RuntimeError("constructor failed")

    cls.__init__ = constructor
    common = {"seed": 0, "env_num": 2, "group_n": 1, "resources_per_worker": {}}
    if kind == "alfworld":
        common["alf_config_path"] = "unused"
    with pytest.raises(RuntimeError, match="constructor failed"):
        factory(**common)
    assert [call.args[0] for call in ray.kill.call_args_list] == expected
    assert instances[0]._closed
    ray.get.assert_not_called()  # No graceful RPC to an uninitialized actor.


@pytest.mark.parametrize("kind", ["alfworld", "webshop"])
def test_factory_cleanup_preserves_init_error_and_continues_killing(kind):
    ray = SimpleNamespace(kill=Mock(side_effect=[RuntimeError("actor already dead"), None]), get=Mock())
    cls, factory = _factory(kind, ray)

    def constructor(self, *args, **kwargs):
        setattr(self, "workers" if kind == "alfworld" else "_workers", ["actor_1", "actor_2"])
        raise ValueError("bad environment initialization")

    cls.__init__ = constructor
    common = {"seed": 0, "env_num": 2, "group_n": 1, "resources_per_worker": {}}
    if kind == "alfworld":
        common["alf_config_path"] = "unused"
    with pytest.raises(ValueError, match="bad environment initialization"):
        factory(**common)
    assert ray.kill.call_count == 2


def test_webshop_close_kills_all_workers_when_graceful_close_fails():
    ray = SimpleNamespace(kill=Mock(), get=Mock(side_effect=RuntimeError("close RPC failed")))
    cls, _ = _factory("webshop", ray)
    env = cls()
    env._workers = [SimpleNamespace(close=SimpleNamespace(remote=lambda: "close request")) for _ in range(2)]
    with pytest.raises(RuntimeError, match="close RPC failed"):
        env.close()
    assert ray.kill.call_count == 2
    env.close()
    assert ray.kill.call_count == 2


@pytest.mark.parametrize("kind", ["alfworld", "webshop"])
@pytest.mark.parametrize("failure", ["validation_build", "manager_build"])
def test_make_envs_releases_completed_training_pool_on_later_failure(monkeypatch, kind, failure):
    path = ROOT / "agent_system/environments/env_manager.py"
    tree = ast.parse(path.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in {"make_envs", "_make_envs"}]
    training_pool = SimpleNamespace(close=Mock(side_effect=RuntimeError("cleanup also failed")))
    validation_pool = SimpleNamespace(close=Mock())

    def build(*args, **kwargs):
        if not kwargs["is_train"]:
            if failure == "validation_build":
                raise ValueError("validation build failed")
            return validation_pool
        return training_pool

    def manager(*args):
        if failure == "manager_build":
            raise ValueError("manager build failed")
        return args[0]

    package = ModuleType(f"agent_system.environments.env_package.{kind}")
    setattr(package, f"build_{kind}_envs", build)
    setattr(package, f"{kind}_projection", Mock())
    monkeypatch.setitem(sys.modules, package.__name__, package)
    namespace = {
        "os": os, "OmegaConf": OmegaConf, "partial": partial, "__file__": str(path),
        "AlfWorldEnvironmentManager": manager, "WebshopEnvironmentManager": manager,
    }
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    config = OmegaConf.create({
        "env": {
            "env_name": "alfworld/AlfredTWEnv" if kind == "alfworld" else "Webshop",
            "seed": 0, "rollout": {"n": 2}, "resources_per_worker": {},
            "alfworld": {"eval_dataset": "eval_in_distribution"},
            "webshop": {"use_small": False, "human_goals": False},
        },
        "data": {"train_batch_size": 2, "val_batch_size": 2},
    })
    with pytest.raises(ValueError, match="manager build failed" if failure == "manager_build" else "validation build failed"):
        namespace["make_envs"](config)
    training_pool.close.assert_called_once()

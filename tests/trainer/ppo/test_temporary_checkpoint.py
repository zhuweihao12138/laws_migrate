from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.utils.checkpoint.checkpoint_manager import BaseCheckpointManager
from verl.utils.checkpoint import fsdp_checkpoint_manager


def test_temporary_checkpoint_cleanup_removes_marked_step(tmp_path):
    temporary = tmp_path / "global_step_110"
    (temporary / "actor").mkdir(parents=True)
    marker = tmp_path / "temporary_checkpoint_step.txt"
    marker.write_text("110")

    trainer = object.__new__(RayPPOTrainer)
    trainer.config = SimpleNamespace(trainer=SimpleNamespace(default_local_dir=str(tmp_path)))
    trainer._cleanup_temporary_checkpoint()

    assert not temporary.exists()
    assert not marker.exists()


def test_checkpoint_manager_recovers_regular_paths_and_skips_temporary(tmp_path):
    for step in (20, 40, 60, 80, 100, 110):
        (tmp_path / f"global_step_{step}" / "actor").mkdir(parents=True)
    for step, flag in ((111, ".checkpoint_incomplete"), (112, ".temporary_checkpoint")):
        directory = tmp_path / f"global_step_{step}"
        (directory / "actor").mkdir(parents=True)
        (directory / flag).touch()
    (tmp_path / "temporary_checkpoint_step.txt").write_text("110")

    manager = object.__new__(BaseCheckpointManager)
    manager.previous_saved_paths = []
    manager.initialize_saved_paths(str(tmp_path / "global_step_120" / "actor"))

    assert [Path(path).parent.name for path in manager.previous_saved_paths] == [
        "global_step_20",
        "global_step_40",
        "global_step_60",
        "global_step_80",
        "global_step_100",
    ]


@pytest.mark.parametrize("limit", [1, 5])
@pytest.mark.parametrize("use_critic", [False, True])
def test_temporary_saves_preserve_regular_limit_and_replace_previous(tmp_path, monkeypatch, limit, use_critic):
    monkeypatch.setattr(fsdp_checkpoint_manager, "get_fsdp_state_ctx", lambda *args: nullcontext())
    monkeypatch.setattr(fsdp_checkpoint_manager.torch.distributed, "barrier", lambda: None)

    def make_worker():
        manager = object.__new__(fsdp_checkpoint_manager.FSDPCheckpointManager)
        manager.previous_saved_paths = []
        manager.model = SimpleNamespace(state_dict=lambda: {})
        manager.optimizer = None
        manager.lr_scheduler = None
        manager.rank = 1
        manager.world_size = 2
        manager.checkpoint_contents = []
        manager.get_rng_state = lambda: {}
        return SimpleNamespace(save_checkpoint=manager.save_checkpoint), manager

    trainer = object.__new__(RayPPOTrainer)
    trainer.config = OmegaConf.create({"trainer": {
        "default_local_dir": str(tmp_path),
        "default_hdfs_dir": None,
        "max_actor_ckpt_to_keep": limit,
        "max_critic_ckpt_to_keep": limit,
    }})
    trainer.use_critic = use_critic
    trainer.task_contexts = {}
    trainer.train_dataloader = SimpleNamespace(state_dict=lambda: {})
    trainer.actor_rollout_wg, actor_manager = make_worker()
    managers = {"actor": actor_manager}
    if use_critic:
        trainer.critic_wg, managers["critic"] = make_worker()

    regular_steps = list(range(60, limit * 60 + 1, 60))
    for step in regular_steps:
        trainer.global_steps = step
        trainer._save_checkpoint()

    for step in range(limit * 60 + 10, limit * 60 + 60, 10):
        trainer.global_steps = step
        trainer._save_checkpoint(is_temporary=True)
        for role, manager in managers.items():
            assert len(manager.previous_saved_paths) == limit
            for regular_step in regular_steps:
                assert (tmp_path / f"global_step_{regular_step}" / role).is_dir()
        assert (tmp_path / "temporary_checkpoint_step.txt").read_text() == str(step)
        assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == str(step)
        assert len(list(tmp_path.glob("global_step_*"))) == limit + 1

    trainer.global_steps = limit * 60 + 60
    trainer._save_checkpoint()
    assert not (tmp_path / "temporary_checkpoint_step.txt").exists()
    assert not (tmp_path / f"global_step_{limit * 60 + 50}").exists()
    for role, manager in managers.items():
        assert len(manager.previous_saved_paths) == limit
        assert not (tmp_path / "global_step_60" / role).exists()
        for step in regular_steps[1:] + [trainer.global_steps]:
            assert (tmp_path / f"global_step_{step}" / role).is_dir()


def test_failed_temporary_save_keeps_previous_recovery_point(tmp_path):
    trainer = object.__new__(RayPPOTrainer)
    trainer.config = OmegaConf.create({"trainer": {
        "default_local_dir": str(tmp_path), "default_hdfs_dir": None,
    }})
    trainer.use_critic = False
    trainer.task_contexts = {}
    trainer.train_dataloader = SimpleNamespace(state_dict=lambda: {})

    def save_actor(path, *args, **kwargs):
        Path(path).mkdir(parents=True, exist_ok=True)
        if trainer.global_steps == 20:
            raise RuntimeError("save interrupted")

    trainer.actor_rollout_wg = SimpleNamespace(save_checkpoint=save_actor)
    trainer.global_steps = 10
    trainer._save_checkpoint(is_temporary=True)
    trainer.global_steps = 20
    with pytest.raises(RuntimeError, match="save interrupted"):
        trainer._save_checkpoint(is_temporary=True)
    assert (tmp_path / "global_step_10" / "data.pt").is_file()
    assert (tmp_path / "temporary_checkpoint_step.txt").read_text() == "10"
    assert (tmp_path / "latest_checkpointed_iteration.txt").read_text() == "10"
    assert (tmp_path / "global_step_20" / ".checkpoint_incomplete").exists()
    trainer.global_steps = 30
    trainer._save_checkpoint(is_temporary=True)
    assert not (tmp_path / "global_step_10").exists()
    assert not (tmp_path / "global_step_20").exists()

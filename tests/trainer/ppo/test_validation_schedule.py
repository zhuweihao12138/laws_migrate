"""Validation scheduling and single-task resume progress, without GPU workers."""

from types import SimpleNamespace

from omegaconf import OmegaConf
import pytest

from verl.trainer.ppo.ray_trainer import RayPPOTrainer, _count_periodic_validations, _validation_due


@pytest.mark.parametrize("enabled, expected", [
    (True, [19, 20, 39, 40, 59, 60]),
    (False, [20, 40, 60]),
])
def test_periodic_validation_steps(enabled, expected):
    assert [step for step in range(1, 61) if _validation_due(step, 20, enabled)] == expected


@pytest.mark.parametrize("freq", [-1, 0, 1, 2, 20])
@pytest.mark.parametrize("enabled", [False, True])
def test_validation_count_matches_schedule(freq, enabled):
    for step in range(61):
        expected = sum(_validation_due(s, freq, enabled) for s in range(1, step + 1))
        assert _count_periodic_validations(step, freq, enabled) == expected
    assert not _validation_due(0, freq, enabled)


@pytest.mark.parametrize("freq, step, expected", [
    (-1, 17, False), (0, 17, False), (1, 17, True),
    (20, 17, True), (20, 19, True), (20, 20, True),
])
@pytest.mark.parametrize("enabled", [False, True])
def test_final_step_validation(freq, step, expected, enabled):
    assert _validation_due(step, freq, enabled, is_last_step=True) is expected


@pytest.mark.parametrize("freq, enabled, step, expected", [
    (20, True, 18, 0), (20, True, 19, 1), (20, True, 20, 2),
    (20, True, 39, 3), (20, True, 40, 4), (20, False, 40, 2),
    (1, True, 20, 20), (0, True, 20, 0), (-1, True, 20, 0),
])
@pytest.mark.parametrize("initial", [False, True])
def test_single_task_fast_forward_counts_validations(freq, enabled, step, expected, initial):
    skipped = []
    val_skipped = []
    trainer = SimpleNamespace(
        task_contexts={}, global_steps=step,
        config=OmegaConf.create({
            "algorithm": {"filter_groups": {"enable": False}},
            "trainer": {"test_freq": freq, "test_before_interval": enabled, "val_before_train": initial},
        }),
        envs=SimpleNamespace(skip=skipped.append),
        val_envs=SimpleNamespace(skip=val_skipped.append),
        val_dataloader=[None, None],
    )
    RayPPOTrainer._fast_forward_envs(trainer)
    assert skipped == [step]
    assert val_skipped == [(expected + int(initial)) * 2]

"""One pool at a time; held-out goals still have 8 samples per GRPO group."""
from functools import partial
from pathlib import Path

from omegaconf import OmegaConf

from .progress import emit


def create_pool(task, config, *, seed, goals, group_size, probe=False):
    from agent_system.environments.env_manager import AlfWorldEnvironmentManager, WebshopEnvironmentManager
    root = Path(__file__).resolve().parents[2] / "agent_system/environments/env_package"
    resources = OmegaConf.to_container(config.env.resources_per_worker, resolve=True)
    if task == "alfworld":
        from agent_system.environments.env_package.alfworld import build_alfworld_envs, alfworld_projection
        # Training defaults to one Ray actor per trajectory. A diagnostic batch
        # has 128 trajectories, so repeated pool startup can exhaust host
        # processes/threads. Share each GRPO group's actor while retaining the
        # existing per-environment seeds, game iterators and result ordering.
        configured = config.env.alfworld.val_envs_per_worker if probe else config.env.alfworld.envs_per_worker
        envs_per_worker = max(int(configured), int(group_size))
        emit("environment/pool", task=task, trajectories=goals * group_size,
             envs_per_worker=envs_per_worker,
             workers=(goals * group_size + envs_per_worker - 1) // envs_per_worker)
        raw = build_alfworld_envs(str(root / "alfworld/configs/config_tw.yaml"), seed, goals, group_size,
                                 resources, is_train=not probe,
                                 env_kwargs={"eval_dataset": "eval_in_distribution"},
                                 envs_per_worker=envs_per_worker)
        return AlfWorldEnvironmentManager(raw, partial(alfworld_projection), config)
    if task == "webshop":
        from agent_system.environments.env_package.webshop import build_webshop_envs, webshop_projection
        small = "_1000" if config.env.webshop.use_small else ""
        kwargs = dict(observation_mode="text", num_products=None, human_goals=config.env.webshop.human_goals,
                      file_path=str(root / f"webshop/webshop/data/items_shuffle{small}.json"),
                      attr_path=str(root / f"webshop/webshop/data/items_ins_v2{small}.json"),
                      goal_seed=int(config.env.seed))
        if not config.env.webshop.fix_goal_split:
            raise ValueError("WebShop diagnostics require fix_goal_split=True to keep train/probe goals disjoint")
        raw = build_webshop_envs(seed, goals, group_size, resources, is_train=not probe,
                                env_kwargs=kwargs, envs_per_worker=config.env.webshop.envs_per_worker,
                                allow_grouped_eval=probe)
        return WebshopEnvironmentManager(raw, partial(webshop_projection), config)
    raise ValueError(task)

# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Note that we don't combine the main with ray_trainer as ray_trainer is used by other main.
"""

import os

import hydra
import ray
from omegaconf import OmegaConf

from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.trainer.ppo.reward import load_reward_manager
from verl.trainer.constants_ppo import get_ppo_ray_runtime_env
from verl.utils.gpu_reservation import SOCKET_ENV


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    run_ppo(config)


def run_ppo(config) -> None:
    gpu_reservation_socket = os.environ.get(SOCKET_ENV)
    if gpu_reservation_socket:
        ray_config = config.get("ray_init", {})
        ray_address = ray_config.get("address") or os.environ.get("RAY_ADDRESS") or None
        if ray.is_initialized() or ray_config.get("local_mode") or ray_address not in (None, "local") or config.trainer.nnodes != 1 or config.trainer.device != "cuda":
            raise ValueError("Startup GPU reservation requires a local, single-node CUDA Ray job; set GPU_RESERVE_PERCENT=0 to disable it")
        if config.trainer.n_gpus_per_node != len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")):
            raise ValueError("Startup GPU reservation requires trainer.n_gpus_per_node to match CUDA_VISIBLE_DEVICES")

    # Check if Ray is not initialized
    if not ray.is_initialized():
        # Initialize Ray with a local cluster configuration
        # Set environment variables in the runtime environment to control tokenizer parallelism,
        # NCCL debug level, VLLM logging level, and allow runtime LoRA updating
        # `num_cpus` specifies the number of CPU cores Ray can use, obtained from the configuration
        default_runtime_env = get_ppo_ray_runtime_env()
        ray_init_kwargs = config.get("ray_init", {})
        runtime_env_kwargs = ray_init_kwargs.get("runtime_env", {})

        runtime_env = OmegaConf.merge(default_runtime_env, runtime_env_kwargs)
        ray_init_kwargs = OmegaConf.create({**ray_init_kwargs, "runtime_env": runtime_env})
        if gpu_reservation_socket:
            ray_init_kwargs["address"] = "local"
        print(f"ray init kwargs: {ray_init_kwargs}")
        ray.init(**OmegaConf.to_container(ray_init_kwargs))

    runner = TaskRunner.remote()
    ray.get(runner.run.remote(config, gpu_reservation_socket))


@ray.remote(num_cpus=1)  # please make sure main_task is not scheduled on head
class TaskRunner:
    def run(self, config, gpu_reservation_socket=None):
        self._active_envs = []
        try:
            self._run(config, gpu_reservation_socket)
        finally:
            # Ray environment actors remain alive between steps, including validation.
            # Release every successfully initialized manager even if training fails.
            for env in reversed(self._active_envs):
                try:
                    env.close()
                except Exception as error:
                    print(f"[environment_cleanup] {error!r}")

    def _run(self, config, gpu_reservation_socket=None):
        trainer = build_trainer(config, active_envs=self._active_envs)
        trainer.init_workers(gpu_reservation_socket=gpu_reservation_socket)
        trainer.fit()


def build_trainer(config, *, trainer_cls=RayPPOTrainer, actor_worker_cls=None,
                  create_environments=True, active_envs=None, show_config=True):
    """Shared worker construction; diagnostics can omit resident training environments."""
    active_envs = active_envs if active_envs is not None else []
    envs = val_envs = None
    # print initial config
    from pprint import pprint

    from omegaconf import OmegaConf

    from verl.utils.fs import copy_to_local

    if show_config:
        pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
    OmegaConf.resolve(config)

    from verl.trainer.ppo.mixed_env import (
        CountingEnvironment, TaskRuntime, required_environment_cpus,
        resolve_task_configs, wrap_validation_envs,
    )
    task_configs = resolve_task_configs(config)
    if task_configs:
        required_cpus = required_environment_cpus(task_configs) + config.trainer.n_gpus_per_node * config.trainer.nnodes + 1
        available_cpus = ray.cluster_resources().get("CPU", 0)
        if create_environments and available_cpus < required_cpus:
            raise ValueError(f"Mixed training requires at least {required_cpus:g} Ray CPUs including resident environments; cluster has {available_cpus:g}.")
        capacity = max(task.data.max_prompt_length + task.data.max_response_length for task in task_configs.values())
        if config.actor_rollout_ref.rollout.max_model_len is None:
            config.actor_rollout_ref.rollout.max_model_len = capacity
        elif config.actor_rollout_ref.rollout.max_model_len < capacity:
            raise ValueError(f"Shared vLLM max_model_len must be at least {capacity} for all mixed tasks.")

    # download the checkpoint from hdfs
    local_path = copy_to_local(config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get("use_shm", False))

    from agent_system.environments import make_envs
    if create_environments and not task_configs:
        envs, val_envs = make_envs(config)
        active_envs.extend([envs, *val_envs.values()] if isinstance(val_envs, dict) else [envs, val_envs])

    # instantiate tokenizer
    from verl.utils import hf_processor, hf_tokenizer

    trust_remote_code = config.data.get("trust_remote_code", False)
    tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
    processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)  # used for multimodal LLM, could be none

    # vllm early verify
    if config.actor_rollout_ref.rollout.name in ["vllm"]:
        from verl.utils.vllm_utils import is_version_ge

        if config.actor_rollout_ref.model.get("lora_rank", 0) > 0:
            if not is_version_ge(pkg="vllm", minver="0.7.3"):
                raise NotImplementedError("PPO LoRA is not supported before vllm 0.7.3")

    # define worker classes
    if config.actor_rollout_ref.actor.strategy in ["fsdp", "fsdp2"]:
        assert config.critic.strategy in ["fsdp", "fsdp2"]
        from verl.single_controller.ray import RayWorkerGroup
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, AsyncActorRolloutRefWorker, CriticWorker

        actor_rollout_cls = AsyncActorRolloutRefWorker if config.actor_rollout_ref.rollout.mode == "async" else ActorRolloutRefWorker
        ray_worker_group_cls = RayWorkerGroup

    elif config.actor_rollout_ref.actor.strategy == "megatron":
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
        from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker

        actor_rollout_cls = ActorRolloutRefWorker
        ray_worker_group_cls = NVMegatronRayWorkerGroup

    else:
        raise NotImplementedError

    from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

    if actor_worker_cls is not None:
        actor_rollout_cls = actor_worker_cls

    role_worker_mapping = {
        Role.ActorRollout: ray.remote(actor_rollout_cls),
        Role.Critic: ray.remote(CriticWorker),
    }

    global_pool_id = "global_pool"
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.Critic: global_pool_id,
    }

    # we should adopt a multi-source reward function here
    # - for rule-based rm, we directly call a reward score
    # - for model-based rm, we call a model
    # - for code related prompt, we send to a sandbox if there are test cases
    # - finally, we combine all the rewards together
    # - The reward type depends on the tag of the data
    if config.reward_model.enable:
        if config.reward_model.strategy in ["fsdp", "fsdp2"]:
            from verl.workers.fsdp_workers import RewardModelWorker
        elif config.reward_model.strategy == "megatron":
            from verl.workers.megatron_workers import RewardModelWorker
        else:
            raise NotImplementedError
        role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
        mapping[Role.RewardModel] = global_pool_id

    # use reference model
    if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
        role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
        mapping[Role.RefPolicy] = global_pool_id

    reward_manager_name = config.reward_model.get("reward_manager", "episode")
    if reward_manager_name == 'episode':
        from agent_system.reward_manager import EpisodeRewardManager
        reward_manager_cls = EpisodeRewardManager
    else:
        raise NotImplementedError

    reward_fn = reward_manager_cls(tokenizer=tokenizer, num_examine=0, normalize_by_length=False)

    # Note that we always use function-based RM for validation
    val_reward_fn = reward_manager_cls(tokenizer=tokenizer, num_examine=0, normalize_by_length=False)

    resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)

    assert config.actor_rollout_ref.rollout.n == 1, "In verl, actor_rollout_ref.rollout.n>1 is for GRPO. In verl+env, we keep n=1, and achieve GRPO by env.rollout.n"

    from agent_system.multi_turn_rollout import TrajectoryCollector
    traj_collector = TrajectoryCollector(config=config, tokenizer=tokenizer, processor=processor)

    from verl.utils.dataset.rl_dataset import collate_fn

    train_dataset = create_rl_dataset(config.data.train_files, config.data, tokenizer, processor)
    tasks = {}
    if task_configs and create_environments:
        from transformers import AutoConfig
        model_config = AutoConfig.from_pretrained(local_path, trust_remote_code=trust_remote_code)
        model_max_length = config.actor_rollout_ref.model.override_config.get(
            "max_position_embeddings", getattr(model_config, "max_position_embeddings", None)
        )
        for name, task_config in task_configs.items():
            overrides = config.env.mixed.tasks[name]
            independent_train = "train_files" in overrides.get("data", {})
            task_envs, task_val_envs = make_envs(task_config)
            active_envs.extend([task_envs, *task_val_envs.values()] if isinstance(task_val_envs, dict) else [task_envs, task_val_envs])
            tasks[name] = TaskRuntime(
                name=name, config=task_config, envs=CountingEnvironment(task_envs),
                val_envs=wrap_validation_envs(task_val_envs),
                collector=TrajectoryCollector(config=task_config, tokenizer=tokenizer, processor=processor),
                val_dataset=create_rl_dataset(task_config.data.val_files, task_config.data, tokenizer, processor),
                model_max_length=model_max_length,
                train_dataset=create_rl_dataset(task_config.data.train_files, task_config.data, tokenizer, processor)
                if independent_train else None,
                actor_entropy_override="entropy_coeff" in overrides.get("actor_rollout_ref", {}).get("actor", {}),
                validation_sampling_override="val_kwargs" in overrides.get("actor_rollout_ref", {}).get("rollout", {}),
            )
        first_task = next(iter(tasks.values()))
        envs, val_envs, val_dataset = first_task.envs, first_task.val_envs, first_task.val_dataset
    else:
        val_dataset = create_rl_dataset(config.data.val_files, config.data, tokenizer, processor)
    train_sampler = create_rl_sampler(config.data, train_dataset)
    trainer = trainer_cls(
        config=config,
        tokenizer=tokenizer,
        processor=processor,
        role_worker_mapping=role_worker_mapping,
        resource_pool_manager=resource_pool_manager,
        ray_worker_group_cls=ray_worker_group_cls,
        reward_fn=reward_fn,
        val_reward_fn=val_reward_fn,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        collate_fn=collate_fn,
        train_sampler=train_sampler,
        device_name=config.trainer.device,
        traj_collector=traj_collector,
        envs=envs,
        val_envs=val_envs,
        task_contexts=tasks,
    )
    return trainer

def create_rl_dataset(data_paths, data_config, tokenizer, processor):
    """Create a dataset.

    Arguments:
        data_config: The data config.
        tokenizer (Tokenizer): The tokenizer.
        processor (Processor): The processor.

    Returns:
        dataset (Dataset): The dataset.
    """
    from torch.utils.data import Dataset

    from verl.utils.dataset.rl_dataset import RLHFDataset

    if "custom_cls" in data_config and data_config.custom_cls.get("path", None) is not None:
        from verl.utils.import_utils import load_extern_type

        dataset_cls = load_extern_type(data_config.custom_cls.path, data_config.custom_cls.name)
        if not issubclass(dataset_cls, Dataset):
            raise TypeError(f"The custom dataset class '{data_config.custom_cls.name}' from '{data_config.custom_cls.path}' must inherit from torch.utils.data.Dataset")
    else:
        dataset_cls = RLHFDataset
    print(f"Using dataset class: {dataset_cls.__name__}")

    dataset = dataset_cls(
        data_files=data_paths,
        tokenizer=tokenizer,
        processor=processor,
        config=data_config,
    )

    return dataset


def create_rl_sampler(data_config, dataset):
    """Create a sampler for the dataset.

    Arguments:
        data_config: The data config.
        dataset (Dataset): The dataset.

    Returns:
        sampler (Sampler): The sampler.
    """
    import torch
    from torch.utils.data import RandomSampler, SequentialSampler

    # use sampler for better ckpt resume
    if data_config.shuffle:
        train_dataloader_generator = torch.Generator()
        train_dataloader_generator.manual_seed(data_config.get("seed", 1))
        sampler = RandomSampler(data_source=dataset, generator=train_dataloader_generator)
    else:
        sampler = SequentialSampler(data_source=dataset)

    return sampler


if __name__ == "__main__":
    main()

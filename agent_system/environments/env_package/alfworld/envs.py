# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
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

import os
import yaml
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import ray

from agent_system.environments.env_package.alfworld.alfworld.agents.environment import get_environment

ALF_ACTION_LIST=["pass", "goto", "pick", "put", "open", "close", "toggle", "heat", "clean", "cool", "slice", "inventory", "examine", "look"]
# ALF_ITEM_LIST =

def load_config_file(path):
    assert os.path.exists(path), "Invalid config file"
    with open(path) as reader:
        config = yaml.safe_load(reader)
    return config

def get_obs_image(env):
    # Lazy import: text-only envs (e.g. AlfredTWEnv) never call this, and
    # importing torch/torchvision in every env worker wastes ~1-2GB RAM each.
    import torch
    import torchvision.transforms as T
    transform = T.Compose([T.ToTensor()])
    current_frames = env.get_frames()
    image_tensors = [transform(i).cuda() for i in current_frames]
    for i in range(len(image_tensors)):
        image_tensors[i] = image_tensors[i].permute(1, 2, 0)
        image_tensors[i]*= 255
        image_tensors[i] = image_tensors[i].int()
        image_tensors[i] = image_tensors[i][:,:,[2,1,0]]
    image_tensors = torch.stack(image_tensors, dim=0)
    return image_tensors

def compute_reward(info, multi_modal=False):
    if multi_modal:
        reward = 10.0 * float(info['won']) + float(info['goal_condition_success_rate'])
    else:
        reward = 10.0 * float(info['won'])
    return reward

class AlfworldWorker:
    """
    Ray remote actor that hosts several single-game environments.

    Each env keeps its own seed and game iterator, so the game order is the same
    as with one env per actor; only the per-process overhead (~120MB) is shared.
    """

    def __init__(self, config, seeds, base_env):
        self.envs = []
        for seed in seeds:
            env = base_env.init_env(batch_size=1)  # Each env holds only one sub-environment
            env.seed(seed)
            self.envs.append(env)

    @staticmethod
    def _step_one(env, action):
        obs, scores, dones, infos = env.step([action])
        infos['observation_text'] = obs
        return obs, scores, dones, infos

    @staticmethod
    def _reset_one(env):
        obs, infos = env.reset()
        infos['observation_text'] = obs
        return obs, infos

    def step(self, actions):
        """Execute one step in every hosted environment"""
        return [self._step_one(env, action) for env, action in zip(self.envs, actions)]

    def reset(self):
        """Reset every hosted environment"""
        return [self._reset_one(env) for env in self.envs]

    def reseed(self, seeds):
        """Re-seed the environments for a new evaluation run"""
        for env, seed in zip(self.envs, seeds):
            env.seed(seed)

    def skip(self, nb_games):
        """Advance the game order without loading games (same as `nb_games` resets)"""
        for env in self.envs:
            env.skip(nb_games)

    def getobs(self):
        """Get current observation images"""
        return [get_obs_image(env).cpu() for env in self.envs]

class AlfworldEnvs(gym.Env):
    """``envs_per_worker`` consecutive envs share one Ray actor (process)."""
    def __init__(self, alf_config_path, seed, env_num, group_n, resources_per_worker, is_train=True, env_kwargs={}, envs_per_worker=1):
        super().__init__()
        
        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init()
            
        eval_dataset = env_kwargs.get('eval_dataset', 'eval_in_distribution')
        config = load_config_file(alf_config_path)
        env_type = config['env']['type']
        base_env = get_environment(env_type)(config, train_eval='train' if is_train else eval_dataset)
        self.multi_modal = (env_type == 'AlfredThorEnv')
        self.num_processes = env_num * group_n
        self.group_n = group_n

        # Create Ray remote actors instead of processes
        envs_per_worker = max(1, int(envs_per_worker))
        self._chunks = [
            (start, min(start + envs_per_worker, self.num_processes))
            for start in range(0, self.num_processes, envs_per_worker)
        ]
        env_worker = ray.remote(**resources_per_worker)(AlfworldWorker)
        self.workers = []
        for start, end in self._chunks:
            worker = env_worker.remote(config, self._env_seeds(seed, start, end), base_env)
            self.workers.append(worker)

        self.prev_admissible_commands = [None for _ in range(self.num_processes)]

    def _env_seeds(self, seed, start, end):
        return [seed + (i // self.group_n) for i in range(start, end)]

    @staticmethod
    def _gather(futures):
        """Wait for per-worker result lists and flatten them into one per-env list."""
        return [item for chunk in ray.get(futures) for item in chunk]

    def reseed(self, seed):
        """Re-seed all workers for a new evaluation run"""
        futures = [
            worker.reseed.remote(self._env_seeds(seed, start, end))
            for worker, (start, end) in zip(self.workers, self._chunks)
        ]
        ray.get(futures)

    def skip(self, nb_games):
        """Advance every worker's game order by `nb_games` resets (used when resuming a checkpoint)"""
        ray.get([worker.skip.remote(nb_games) for worker in self.workers])

    def step(self, actions):
        assert len(actions) == self.num_processes, \
            "The num of actions must be equal to the num of processes"

        # Send step commands to all workers
        futures = [
            worker.step.remote(list(actions[start:end]))
            for worker, (start, end) in zip(self.workers, self._chunks)
        ]

        # Collect results
        text_obs_list = []
        image_obs_list = []
        rewards_list = []
        dones_list = []
        info_list = []

        results = self._gather(futures)
        for i, (obs, scores, dones, info) in enumerate(results):
            for k in info.keys():
                info[k] = info[k][0]

            text_obs_list.append(obs[0])
            dones_list.append(dones[0])
            info_list.append(info)

            self.prev_admissible_commands[i] = info['admissible_commands']
            rewards_list.append(compute_reward(info, self.multi_modal))

        if self.multi_modal:
            image_obs_list = self.getobs()
        else:
            image_obs_list = None

        return text_obs_list, image_obs_list, rewards_list, dones_list, info_list

    def reset(self):
        """
        Send the reset command to all workers at once and collect initial obs/info from each environment.
        """
        text_obs_list = []
        image_obs_list = []
        info_list = []

        # Send reset commands to all workers and collect results
        results = self._gather([worker.reset.remote() for worker in self.workers])
        for i, (obs, info) in enumerate(results):
            for k in info.keys():
                info[k] = info[k][0] 
            text_obs_list.append(obs[0])
            self.prev_admissible_commands[i] = info['admissible_commands']
            info_list.append(info)

        if self.multi_modal:
            image_obs_list = self.getobs()
        else:
            image_obs_list = None

        return text_obs_list, image_obs_list, info_list

    def getobs(self):
        """
        Ask each worker to return its current frame image.
        Usually needed only for multi-modal environments; otherwise can return None.
        """
        return self._gather([worker.getobs.remote() for worker in self.workers])

    @property
    def get_admissible_commands(self):
        """
        Simply return the prev_admissible_commands stored by the main process.
        You could also design it to fetch after each step or another method.
        """
        return self.prev_admissible_commands

    def close(self):
        """
        Close all workers
        """
        if getattr(self, '_closed', False):
            return
        self._closed = True
        # Also safe for a constructor that created only some of its workers.
        for worker in getattr(self, 'workers', []):
            try:
                ray.kill(worker)
            except Exception as error:
                print(f"[alfworld_cleanup] {error!r}")

def build_alfworld_envs(alf_config_path, seed, env_num, group_n, resources_per_worker, is_train=True, env_kwargs={}, envs_per_worker=1):
    env = AlfworldEnvs.__new__(AlfworldEnvs)
    try:
        env.__init__(alf_config_path, seed, env_num, group_n, resources_per_worker, is_train, env_kwargs, envs_per_worker)
    except BaseException:
        env.close()
        raise
    return env

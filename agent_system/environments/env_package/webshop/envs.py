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

import ray
import numpy as np

# -----------------------------------------------------------------------------
# Ray remote worker actor -----------------------------------------------------
# -----------------------------------------------------------------------------

class WebshopWorker:
    """Ray remote actor that hosts several *WebAgentTextEnv* instances.

    Each env keeps its own ``SimServer`` (session ids are goal indices, so envs
    in the same group must not share one), but torch / spaCy / the pyserini JVM
    are loaded only once per process.
    """
    
    def __init__(self, seeds, env_kwargs):
        # Must be set before pyserini starts the JVM (on first import).
        # Without -Xmx every JVM may grow its heap up to 1/4 of host RAM.
        os.environ.setdefault('JAVA_TOOL_OPTIONS', '-Xms64m -Xmx1g -XX:+UseSerialGC -XX:ActiveProcessorCount=1')
        os.environ.setdefault('MALLOC_ARENA_MAX', '2')
        os.environ.setdefault('OMP_NUM_THREADS', '1')
        self.env_kwargs = dict(env_kwargs)
        self.envs = [self._build_env(seed) for seed in seeds]

    def _build_env(self, seed):
        # Lazy import avoids CUDA initialisation issues
        import sys
        import random
        import gym
        import torch
        torch.set_num_threads(1)
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), 'webshop'))
        if project_root not in sys.path:
            sys.path.append(project_root)
        from web_agent_site.envs import WebAgentTextEnv  # noqa: WPS433 (runtime import)

        env_kwargs = dict(self.env_kwargs)
        goal_seed = env_kwargs.pop('goal_seed', None)
        # A shared goal_seed fixes product prices, goal generation and goal shuffling across
        # all envs, so the index-based train/test split selects the same goals everywhere.
        env_kwargs['seed'] = seed if goal_seed is None else goal_seed
        env = gym.make('WebAgentTextEnv-v0', **env_kwargs)
        if goal_seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
        return env
    
    @staticmethod
    def _step_one(env, action):
        obs, reward, done, info = env.step(action)
        info = dict(info or {})  # make a *copy* so we can mutate safely
        info['available_actions'] = env.get_available_actions()
        info['task_score'] = reward

        # Redefine reward. We only use rule-based reward - win for 10, lose for 0.
        if done and reward == 1.0:
            info['won'] = True
            reward = 10.0
        else:
            info['won'] = False
            reward = 0

        return obs, reward, done, info

    @staticmethod
    def _reset_one(env, idx):
        obs, info = env.reset(session=idx)
        info = dict(info or {})
        info['available_actions'] = env.get_available_actions()
        info['won'] = False
        info['diagnostic_task_id'] = int(idx)
        return obs, info

    def step(self, actions):
        """Execute one step in every hosted environment"""
        return [self._step_one(env, action) for env, action in zip(self.envs, actions)]
    
    def reset(self, idxs):
        """Reset every hosted environment with the given session indices"""
        return [self._reset_one(env, idx) for env, idx in zip(self.envs, idxs)]
    
    def render(self, mode_for_render, offset=None):
        """Render one (``offset``) or all hosted environments"""
        if offset is not None:
            return self.envs[offset].render(mode=mode_for_render)
        return [env.render(mode=mode_for_render) for env in self.envs]
    
    def get_available_actions(self):
        """Get available actions"""
        return [env.get_available_actions() for env in self.envs]
    
    def get_goals(self):
        """Get environment goals"""
        return self.envs[0].server.goals

    def reseed(self, seeds):
        """Recreate the environments with new seeds."""
        self.close()
        self.envs = [self._build_env(seed) for seed in seeds]
    
    def close(self):
        """Close the environments"""
        for env in self.envs:
            env.close()


# -----------------------------------------------------------------------------
# Vectorised Ray environment --------------------------------------------------
# -----------------------------------------------------------------------------

class WebshopMultiProcessEnv:
    """A vectorised, Ray-based wrapper around *WebAgentTextEnv*.

    ``info`` dictionaries returned by :py:meth:`step` **and** :py:meth:`reset`
    automatically contain the key ``'available_actions'`` so downstream RL code
    can obtain the *legal* action set without extra IPC overhead.

    ``envs_per_worker`` consecutive envs share one Ray actor (process).
    """
    def __init__(
        self,
        seed: int,
        env_num: int,
        group_n: int,
        resources_per_worker: dict,
        is_train: bool = True,
        env_kwargs: dict = None,
        envs_per_worker: int = 8,
        allow_grouped_eval: bool = False,
    ) -> None:
        super().__init__()

        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init()

        self.group_n = group_n
        self.env_num = env_num
        self.num_processes = env_num * group_n
        self.is_train = is_train
        if not is_train and not allow_grouped_eval: assert group_n == 1

        self.seed = seed
        self._rng = np.random.RandomState(seed)

        self._env_kwargs = env_kwargs if env_kwargs is not None else {'observation_mode': 'text', 'num_products': None}

        # -------------------------- Ray actors setup --------------------------
        envs_per_worker = max(1, int(envs_per_worker))
        self._chunks = [
            (start, min(start + envs_per_worker, self.num_processes))
            for start in range(0, self.num_processes, envs_per_worker)
        ]
        env_worker = ray.remote(**resources_per_worker)(WebshopWorker)
        self._workers = []
        for start, end in self._chunks:
            worker = env_worker.remote(self._env_seeds(seed, start, end), self._env_kwargs)
            self._workers.append(worker)

        # Get goals from the first worker
        goals_future = self._workers[0].get_goals.remote()
        goals = ray.get(goals_future)

        # ------- original ----------#
        # if args.num is None:
        #     if split == 'test':
        #         self.goal_idxs = range(500)
        #     elif split == 'eval':
        #         self.goal_idxs = range(500, 1500)
        #     elif split == 'train':
        #         self.goal_idxs = range(1500, len(self.env.server.goals))
        # else:
        #     self.goal_idxs = range(len(self.env.server.goals))

        if not self.is_train:
            self.goal_idxs = range(500)
        else:
            self.goal_idxs = range(500, len(goals))
            
        print(self.goal_idxs)

    def _env_seeds(self, seed, start, end):
        return [seed + (i // self.group_n) for i in range(start, end)]

    def _call_chunked(self, method, per_env_args):
        """Dispatch a per-env argument list to the workers and flatten the results."""
        futures = [
            getattr(worker, method).remote(per_env_args[start:end])
            for worker, (start, end) in zip(self._workers, self._chunks)
        ]
        return [item for chunk in ray.get(futures) for item in chunk]

    def reseed(self, seed):
        """Re-seed validation sampling and worker environments."""
        self.seed = seed
        self._rng = np.random.RandomState(seed)
        futures = [
            worker.reseed.remote(self._env_seeds(seed, start, end))
            for worker, (start, end) in zip(self._workers, self._chunks)
        ]
        ray.get(futures)

    def skip(self, nb_games):
        """Advance the goal sampler by `nb_games` resets (used when resuming a checkpoint)."""
        for _ in range(nb_games):
            self._rng.choice(self.goal_idxs, size=self.env_num, replace=False)

    # ------------------------------------------------------------------
    # Base API ----------------------------------------------------------
    # ------------------------------------------------------------------

    def step(self, actions: list[str]):
        if len(actions) != self.num_processes:
            raise ValueError(
                f'Expected {self.num_processes} actions, got {len(actions)}',
            )

        # Send step commands to all workers and collect results
        results = self._call_chunked('step', list(actions))
        obs_list, reward_list, done_list, info_list = [], [], [], []
        for obs, reward, done, info in results:
            obs_list.append(obs)
            reward_list.append(reward)
            done_list.append(done)
            info_list.append(info)

        return obs_list, reward_list, done_list, info_list

    def reset(self):
        idx = self._rng.choice(self.goal_idxs, size=self.env_num, replace=False)
        idx = np.repeat(idx, self.group_n).tolist()

        results = self._call_chunked('reset', idx)
        obs_list, info_list = [], []
        for obs, info in results:
            obs_list.append(obs)
            info_list.append(info)
        return obs_list, info_list
    # ------------------------------------------------------------------
    # Convenience helpers ----------------------------------------------
    # ------------------------------------------------------------------

    def render(self, mode: str = 'text', env_idx: int = None):
        if env_idx is not None:
            for worker, (start, end) in zip(self._workers, self._chunks):
                if start <= env_idx < end:
                    return ray.get(worker.render.remote(mode, env_idx - start))
            raise IndexError(f'env_idx {env_idx} out of range')

        futures = [worker.render.remote(mode) for worker in self._workers]
        return [item for chunk in ray.get(futures) for item in chunk]

    # ------------------------------------------------------------------
    # Clean‑up ----------------------------------------------------------
    # ------------------------------------------------------------------

    def close(self):
        if getattr(self, '_closed', False):
            return
        self._closed = True
        workers = getattr(self, '_workers', [])
        try:
            ray.get([worker.close.remote() for worker in workers])
        finally:
            # A failed actor's close request must not leave its siblings alive.
            for worker in workers:
                try:
                    ray.kill(worker)
                except Exception as error:
                    print(f"[webshop_cleanup] {error!r}")

    def __del__(self):  # noqa: D401
        self.close()


# -----------------------------------------------------------------------------
# Factory helper --------------------------------------------------------------
# -----------------------------------------------------------------------------

def build_webshop_envs(
    seed: int,
    env_num: int,
    group_n: int,
    resources_per_worker: dict,
    is_train: bool = True,
    env_kwargs: dict = None,
    envs_per_worker: int = 8,
    allow_grouped_eval: bool = False,
):
    """Mirror *build_sokoban_envs* so higher‑level code can swap seamlessly."""
    env = WebshopMultiProcessEnv.__new__(WebshopMultiProcessEnv)
    try:
        env.__init__(
            seed=seed,
            env_num=env_num,
            group_n=group_n,
            resources_per_worker=resources_per_worker,
            is_train=is_train,
            env_kwargs=env_kwargs,
            envs_per_worker=envs_per_worker,
            allow_grouped_eval=allow_grouped_eval,
        )
    except BaseException:
        # A pending or failed constructor cannot process a graceful close RPC.
        # Kill the handles already returned by Ray and preserve the init error.
        env._closed = True
        for worker in getattr(env, '_workers', []):
            try:
                ray.kill(worker)
            except Exception as error:
                print(f"[webshop_cleanup] {error!r}")
        raise
    return env

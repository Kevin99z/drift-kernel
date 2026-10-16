"""Stable-Baselines3 VecEnv over the batched C++ corner environment.

Drop-in replacement for DummyVecEnv([Monitor(FrozenCornerEnv(...)), ...]) in corner training: same spaces,
float32 rewards, `dones = terminated or truncated`, `TimeLimit.truncated`, `terminal_observation`, Monitor's
`episode` record, automatic reset without a seed (each environment's Gymnasium generator continues) and
`seed()` applying to the next reset. The frozen countersteer actor runs batched between the 60Hz ticks.
"""
from __future__ import annotations

import time

import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from .batch_env import BatchCornerEnv


class BatchCornerVecEnv(VecEnv):
    """`full_infos=False` builds the full FrozenCornerEnv info only for finished episodes (the only ones training
    callbacks read); running environments get `{'TimeLimit.truncated': False}`. `full_infos=True` mirrors
    DummyVecEnv exactly and is used by the parity check."""

    def __init__(self, config, skill, num_envs, *, track=None, reward_preset='gather', milestones=False, objective='countersteer_exit',
                 shaping_weight=1., require_exit=True, precision='float64', skill_inference='torch', full_infos=False, monitor=True):
        self.env = BatchCornerEnv(config, skill, num_envs, track=track, reward_preset=reward_preset, milestones=milestones,
                                  objective=objective, shaping_weight=shaping_weight, require_exit=require_exit, precision=precision,
                                  skill_inference=skill_inference)
        self.full_infos, self.monitor = bool(full_infos), bool(monitor)
        self.render_mode = None
        super().__init__(num_envs, self.env.observation_space, self.env.action_space)
        self._actions = None
        self._episode_rewards = [[] for _ in range(num_envs)]
        self._episode_starts = [time.time()] * num_envs
        self.env_seconds = 0.

    def _start_episode(self, index):
        self._episode_rewards[index] = []; self._episode_starts[index] = time.time()

    def reset(self):
        start = time.perf_counter()
        for i in range(self.num_envs):
            self.env.reset_env(i, self._seeds[i], self._options[i] or None)
            self._start_episode(i)
        self.env.finish_reset(range(self.num_envs))
        self.reset_infos = [{} for _ in range(self.num_envs)]
        self._reset_seeds(); self._reset_options()
        self.env_seconds += time.perf_counter() - start
        return self.env.core.obs.copy()

    def step_async(self, actions):
        self._actions = np.asarray(actions)

    def step_wait(self):
        start = time.perf_counter()
        obs, reward, terminated, truncated = self.env.step(self._actions)
        dones = terminated | truncated
        infos = []
        for i in range(self.num_envs):
            info = self.env.info(i) if (self.full_infos or dones[i]) else {}
            info['TimeLimit.truncated'] = bool(truncated[i] and not terminated[i])
            if self.monitor:
                self._episode_rewards[i].append(float(reward[i]))
            if dones[i]:
                if self.monitor:
                    rewards = self._episode_rewards[i]
                    info['episode'] = {'r': round(sum(rewards), 6), 'l': len(rewards), 't': round(time.time() - self._episode_starts[i], 6)}
                info['terminal_observation'] = obs[i].copy()
            infos.append(info)
        finished = np.flatnonzero(dones)
        for i in finished:
            self.env.reset_env(int(i)); self._start_episode(int(i))
        if finished.size:
            self.env.finish_reset(finished)
        self.env_seconds += time.perf_counter() - start
        return self.env.core.obs.copy(), reward.astype(np.float32), dones, infos

    def close(self):
        self.env = None

    def _indices(self, indices):
        if indices is None: return range(self.num_envs)
        if isinstance(indices, int): return [indices]
        return indices

    def get_attr(self, attr_name, indices=None):
        value = getattr(self, attr_name) if attr_name == 'render_mode' else getattr(self.env, attr_name)
        return [value for _ in self._indices(indices)]

    def set_attr(self, attr_name, value, indices=None):
        setattr(self.env, attr_name, value)

    def env_method(self, method_name, *method_args, indices=None, **method_kwargs):
        if method_name != 'set_required_exit':
            raise AttributeError(f'BatchCornerVecEnv does not forward {method_name}')
        for i in self._indices(indices):
            self.env.set_required_exit(*method_args, index=i, **method_kwargs)
        return [None for _ in self._indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [self.monitor and issubclass(Monitor, wrapper_class) for _ in self._indices(indices)]

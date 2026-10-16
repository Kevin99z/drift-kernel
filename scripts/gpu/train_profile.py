#!/usr/bin/env python3
"""End-to-end PPO throughput with train_corner's hyperparameters: Python DummyVecEnv vs the batched C++ VecEnv.

Wall time is split into environment (reset/step_wait, including frozen-skill inference) and everything else
(policy inference during rollouts, PPO updates, SB3 bookkeeping). Run with OMP_NUM_THREADS=1 and nice.
"""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'python'))

import torch  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.vec_env import VecEnvWrapper  # noqa: E402

from drift_kernel.config import load_config  # noqa: E402
from drift_kernel.frozen_countersteer import FrozenCountersteer  # noqa: E402
from drift_kernel.train_corner import training_vec_env  # noqa: E402


class Timed(VecEnvWrapper):
    def __init__(self, venv):
        super().__init__(venv); self.seconds = 0.

    def reset(self):
        start = time.perf_counter(); obs = self.venv.reset(); self.seconds += time.perf_counter() - start; return obs

    def step_async(self, actions):
        start = time.perf_counter(); self.venv.step_async(actions); self.seconds += time.perf_counter() - start

    def step_wait(self):
        start = time.perf_counter(); out = self.venv.step_wait(); self.seconds += time.perf_counter() - start; return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True); parser.add_argument('--skill', type=Path, required=True)
    parser.add_argument('--track', type=Path); parser.add_argument('--vec-env', choices=('dummy', 'batch'), default='batch')
    parser.add_argument('--envs', type=int, default=4); parser.add_argument('--steps', type=int, default=16384)
    parser.add_argument('--batch-precision', default='float64'); parser.add_argument('--skill-inference', default='torch')
    parser.add_argument('--seed', type=int, default=42); parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = load_config(args.config); skill = FrozenCountersteer.load(args.skill, config)
    track = None
    if args.track:
        from drift_kernel.track import CornerTrack
        track = CornerTrack.load(args.track)
    options = SimpleNamespace(vec_env=args.vec_env, envs=args.envs, reward_preset='gather', batch_precision=args.batch_precision,
                              skill_inference=args.skill_inference)
    vec = training_vec_env(options, config, skill, track, False, 'race', 1.); vec.seed(args.seed)
    timed = Timed(vec)
    model = PPO('MlpPolicy', timed, device='cpu', seed=args.seed, n_steps=128, batch_size=128, n_epochs=4, gamma=.995, learning_rate=1e-4,
                ent_coef=.001, policy_kwargs={'net_arch': {'pi': [64, 64], 'vf': [64, 64]}}, verbose=0)
    start = time.perf_counter(); model.learn(args.steps); wall = time.perf_counter() - start
    report = {'vec_env': args.vec_env, 'envs': args.envs, 'precision': args.batch_precision if args.vec_env == 'batch' else 'float64 (Python env)',
              'skill_inference': args.skill_inference if args.vec_env == 'batch' else 'exact (Python env)', 'timesteps': model.num_timesteps,
              'wall_seconds': wall, 'env_steps_per_s': model.num_timesteps / wall, 'env_seconds': timed.seconds,
              'env_fraction': timed.seconds / wall, 'policy_and_sb3_fraction': 1 - timed.seconds / wall}
    print(json.dumps(report, indent=1))
    if args.json: args.json.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()

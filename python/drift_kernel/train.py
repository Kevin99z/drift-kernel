"""CPU PPO training/evaluation CLI. Short runs verify plumbing, not convergence."""
from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import hashlib
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .config import load_config, synthetic_config
from .curriculum import Curriculum
from .env import ACTION_SCHEMA, OBSERVATION_SCHEMA_VERSION, REWARD_VERSION, STAGES, DriftEnv, configuration_hash
from .native_identity import REFACTORED_SOURCES, recorded
from .replay import frame, save_replay
from .rewards import REWARD_PRESETS


class TrainingCallback(BaseCallback):
    def __init__(self, curriculum=None):
        super().__init__()
        self.curriculum = curriculum
        self.episodes = []

    def _on_step(self):
        for done, info in zip(self.locals['dones'], self.locals['infos']):
            if done:
                self.episodes.append({k: info.get(k) for k in ('stage', 'is_success', 'reason', 'elapsed_seconds',
                                                              'progress_metres', 'lap_seconds', 'segment_seconds', 'finish_speed_kmh', 'nitro_used', 'small_boost_used', 'nitro_active_seconds', 'nitro_inactive_seconds', 'reward_totals')})
                if self.curriculum:
                    new = self.curriculum.record(info['stage'], info['is_success'])
                    if new:
                        self.training_env.env_method('set_stage', new)
        return True


def implementation_hash():
    root = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    paths = ['include/driftkernel/kernel.hpp', 'src/kernel.cpp', 'src/dynamics.cpp',
             'src/boost.cpp', 'src/contact.cpp', 'bindings/python/module.cpp',
             'python/drift_kernel/env.py', 'python/drift_kernel/course.py', 'python/drift_kernel/rewards.py',
             *REFACTORED_SOURCES]
    for name in paths:
        path = root / name
        if not path.is_file():
            raise RuntimeError('Training currently requires a source checkout for versioned checkpoints')
        digest.update(name.encode())
        digest.update(path.read_bytes())
    return recorded(digest.hexdigest())


def evaluate(model, config, stage, episodes, seed, output, reward_preset='gather'):
    env = DriftEnv(config, stage=stage, reward_preset=reward_preset)
    results, first_frames = [], []
    for episode in range(episodes):
        obs, info = env.reset(seed=seed + episode, options={'randomize': False,
                              'corner_index': episode % max(1, len(env.course.right_angle_corners))})
        frames = [frame(env.state, info)]
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            recorded = frame(env.state, info, env.previous_action.copy())
            recorded['requested_action'] = np.asarray(action).tolist()
            frames.append(recorded)
            if terminated or truncated:
                results.append(info)
                break
        if episode == 0:
            first_frames = frames
    summary = {'stage': stage, 'episodes': episodes,
               'success_rate': sum(r['is_success'] for r in results) / max(1, episodes),
               'formal_full_lap_evaluation': stage == 'full', 'results': results}
    save_replay(output / 'replay.html', env.course, first_frames, summary,collider=env.config['collider'])
    env.close()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='Private source export; omitted uses an authored synthetic vehicle')
    parser.add_argument('--output', type=Path, default=Path('.local/runs/smoke'))
    parser.add_argument('--steps', type=int, default=16384)
    parser.add_argument('--envs', type=int, default=4)
    parser.add_argument('--stage', choices=['auto', 'straight', 'corner', 'right_angle', 'full'], default='auto')
    parser.add_argument('--vec-env', choices=['dummy', 'subproc'], default='dummy')
    parser.add_argument('--reward-preset', choices=REWARD_PRESETS, default='gather')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--eval-episodes', type=int, default=2)
    parser.add_argument('--eval-stage', choices=['straight', 'corner', 'right_angle', 'full'])
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--eval-only', action='store_true')
    args = parser.parse_args()
    if args.steps <= 0 or args.envs <= 0 or args.envs > 32 or args.threads <= 0 or args.eval_episodes <= 0:
        parser.error('Positive steps/envs/threads/evaluation count required; at most 32 envs')
    if args.eval_only and not args.resume:
        parser.error('--eval-only requires --resume')
    torch.set_num_threads(args.threads)
    config = load_config(args.config) if args.config else synthetic_config()
    stage = 'straight' if args.stage == 'auto' else args.stage
    probe = DriftEnv(config, stage=stage, reward_preset=args.reward_preset)
    check_env(probe, warn=True)
    schema = list(probe.observation_names)
    course_hash = probe.course_hash
    code_hash = implementation_hash()
    probe.close()
    args.output.mkdir(parents=True, exist_ok=True)
    fingerprint = configuration_hash({**config, 'dt': 1 / 60})
    if args.resume:
        metadata = json.loads(args.resume.with_suffix('.json').read_text())
        if (metadata['config_hash'] != fingerprint or metadata['observation_names'] != schema
                or metadata.get('implementation_hash') != code_hash
                or metadata.get('course_hash') != course_hash
                or metadata.get('observation_schema') != OBSERVATION_SCHEMA_VERSION
                or metadata.get('reward_version') != REWARD_VERSION
                or metadata.get('reward_preset', 'gather') != args.reward_preset
                or metadata.get('physics_hz') != 60 or metadata.get('decision_hz') != 20):
            raise ValueError('Checkpoint physics or observation schema does not match')
        if args.stage == 'auto':
            stage = metadata['final_stage']
    env_class = DummyVecEnv if args.vec_env == 'dummy' else SubprocVecEnv
    def factory():
        return Monitor(DriftEnv(config, stage=stage, reward_preset=args.reward_preset), info_keywords=('is_success', 'stage'))
    vec = env_class([factory for _ in range(args.envs)])
    vec.seed(args.seed)
    policy = {'net_arch': {'pi': [64, 64], 'vf': [64, 64]}}
    model = PPO.load(args.resume, env=vec, device='cpu') if args.resume else PPO(
        'MlpPolicy', vec, device='cpu', seed=args.seed, n_steps=128, batch_size=128,
        n_epochs=4, gamma=.995, ent_coef=.01, learning_rate=3e-4,
        policy_kwargs=policy, verbose=1, stats_window_size=32)
    curriculum = None
    if args.stage == 'auto':
        curriculum = Curriculum.from_dict(metadata['curriculum']) if args.resume and metadata.get('curriculum') else Curriculum(stage=stage)
    callback = TrainingCallback(curriculum)
    started = time.perf_counter()
    if not args.eval_only:
        model.learn(total_timesteps=args.steps, callback=callback, reset_num_timesteps=not bool(args.resume))
    wall_seconds = time.perf_counter() - started
    final_stage = curriculum.stage if curriculum else stage
    checkpoint = args.output / 'ppo.zip'
    model.save(checkpoint)
    manifest = {'schema': 2, 'config_hash': fingerprint, 'implementation_hash': code_hash,
                'course_hash': course_hash, 'reward_preset': args.reward_preset, 'observation_schema': OBSERVATION_SCHEMA_VERSION, 'reward_version': REWARD_VERSION, 'observation_names': schema,
                'action_schema': ACTION_SCHEMA, 'physics_hz': 60, 'decision_hz': 20,
                'course': 'authored_canal_rectangle_v1', 'stage_spec': STAGES[final_stage], 'seed': args.seed, 'final_stage': final_stage,
                'curriculum_history': curriculum.history if curriculum else [],
                'curriculum': curriculum.to_dict() if curriculum else None,
                'model_timesteps': model.num_timesteps, 'requested_timesteps': args.steps,
                'training_wall_seconds': wall_seconds, 'versions': {p: version(p) for p in
                 ('torch', 'gymnasium', 'stable-baselines3', 'numpy', 'pybind11')}}
    checkpoint.with_suffix('.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    evaluation = evaluate(model, config, args.eval_stage or final_stage, args.eval_episodes,
                          args.seed + 10000, args.output, args.reward_preset)
    summary = {'training': manifest, 'completed_training_episodes': callback.episodes, 'evaluation': evaluation}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    vec.close()
    print(json.dumps({'output': str(args.output.resolve()), 'stage': final_stage,
                      'training_wall_seconds': wall_seconds, 'evaluation': evaluation}, indent=2))


if __name__ == '__main__':
    main()

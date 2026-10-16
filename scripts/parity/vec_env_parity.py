#!/usr/bin/env python3
"""BatchCornerVecEnv vs DummyVecEnv([Monitor(FrozenCornerEnv)]) step for step, as train_corner.train() drives them.

Both are seeded with vec.seed(seed), reset, stepped with identical actions (sticky random or a PPO checkpoint on the
shared observations), switched to required exits with env_method('set_required_exit', True) and reset halfway, like
the constrained phase of training. Every step compares observations, float32 rewards, dones, TimeLimit.truncated,
terminal observations, Monitor episode records (except wall time) and every info key both sides provide. Also counts
how often batched torch skill inference picks a different duration than the exact per-row NumPy actor.
Non-test seeds only (never 71000-71063).
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'python'))
sys.path.insert(0, str(ROOT / 'scripts' / 'parity'))

from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv  # noqa: E402

from batch_parity import canon, synthetic_fixture  # noqa: E402
from drift_kernel.batch_env import SkillInference  # noqa: E402
from drift_kernel.batch_vec_env import BatchCornerVecEnv  # noqa: E402
from drift_kernel.corner_env import FrozenCornerEnv  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path); parser.add_argument('--skill', type=Path); parser.add_argument('--track', type=Path)
    parser.add_argument('--checkpoint', type=Path); parser.add_argument('--envs', type=int, default=4)
    parser.add_argument('--steps', type=int, default=2000); parser.add_argument('--seed', type=int, default=59500)
    parser.add_argument('--objective', default='race'); parser.add_argument('--preset', default='gather')
    parser.add_argument('--milestones', action='store_true'); parser.add_argument('--shaping-weight', type=float, default=1.)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    if 71000 - args.envs <= args.seed <= 71063:
        raise SystemExit('Seeds overlap the reserved test range 71000-71063')
    if args.config:
        from drift_kernel.config import load_config
        from drift_kernel.frozen_countersteer import FrozenCountersteer
        config = load_config(args.config); skill = FrozenCountersteer.load(args.skill, config)
    else:
        config, skill = synthetic_fixture()
    track = None
    if args.track:
        from drift_kernel.track import CornerTrack
        track = CornerTrack.load(args.track)
    kwargs = dict(reward_preset=args.preset, milestones=args.milestones, objective=args.objective, track=track, shaping_weight=args.shaping_weight)
    python = DummyVecEnv([lambda: Monitor(FrozenCornerEnv(config, skill, require_exit=False, **kwargs)) for _ in range(args.envs)])
    batch = BatchCornerVecEnv(config, skill, args.envs, require_exit=False, skill_inference='exact', full_infos=True, **kwargs)
    torch_skill = SkillInference(skill, 'torch')
    model = None
    if args.checkpoint:
        from stable_baselines3 import PPO
        model = PPO.load(args.checkpoint, device='cpu')
    report = {'envs': args.envs, 'steps': 0, 'episodes': 0, 'truncated_episodes': 0, 'successes': 0, 'mismatch': None,
              'skill_rows': 0, 'torch_vs_exact_tick_mismatches': 0, 'controls': 'PPO checkpoint' if model else 'sticky random'}
    for vec in (python, batch): vec.seed(args.seed)
    obs_p, obs_b = python.reset(), batch.reset()
    rng = np.random.default_rng(args.seed); left = np.zeros(args.envs, int); current = np.tile([1, 0, 0, 0, 0], (args.envs, 1))
    original_resolve = batch.env._resolve_skill

    def resolve():
        need = np.flatnonzero(batch.env.core.need)
        if need.size:
            rows = batch.env.core.skill_obs[need].copy(); exact = batch.env.infer(rows)
            report['skill_rows'] += int(need.size); report['torch_vs_exact_tick_mismatches'] += int(np.sum(torch_skill(rows) != exact))
        original_resolve()
    batch.env._resolve_skill = resolve

    def mismatch(step, text):
        report['mismatch'] = f'step {step}: {text}'
    for step in range(args.steps):
        if step == args.steps // 2:
            for vec in (python, batch): vec.env_method('set_required_exit', True)
            obs_p, obs_b = python.reset(), batch.reset()
            if obs_p.tobytes() != obs_b.tobytes(): mismatch(step, 'observations after the constrained-phase reset'); break
        if not np.array_equal(obs_p, obs_b): mismatch(step, 'observations'); break
        if model is not None:
            actions = model.predict(obs_p, deterministic=True)[0]
        else:
            renew = left <= 0; k = int(renew.sum())
            current[renew] = np.stack([rng.integers(0, 3, k), rng.random(k) < .03, rng.random(k) < .55, rng.random(k) < .6, rng.random(k) < .5], 1)
            left[renew] = rng.integers(1, 6, k); left -= 1; actions = current.copy()
        obs_p, rew_p, done_p, info_p = python.step(actions)
        obs_b, rew_b, done_b, info_b = batch.step(actions)
        report['steps'] += args.envs
        if obs_p.dtype != obs_b.dtype or obs_p.tobytes() != obs_b.tobytes(): mismatch(step, 'observations'); break
        if rew_p.dtype != rew_b.dtype or rew_p.tobytes() != rew_b.tobytes(): mismatch(step, f'rewards {rew_p} vs {rew_b}'); break
        if not np.array_equal(done_p, done_b): mismatch(step, f'dones {done_p} vs {done_b}'); break
        for i in range(args.envs):
            a, b = info_p[i], info_b[i]
            for key in ('TimeLimit.truncated',):
                if a[key] != b[key]: mismatch(step, f'env {i} {key}')
            if done_p[i]:
                if a['terminal_observation'].tobytes() != b['terminal_observation'].tobytes(): mismatch(step, f'env {i} terminal observation')
                ea, eb = dict(a['episode']), dict(b['episode']); ea.pop('t'); eb.pop('t')
                if ea != eb: mismatch(step, f'env {i} episode {ea} vs {eb}')
                report['episodes'] += 1; report['truncated_episodes'] += int(a['TimeLimit.truncated']); report['successes'] += int(a['is_success'])
            common = [k for k in b if k in a and k not in ('terminal_observation', 'episode')]
            bad = [k for k in common if canon(a[k]) != canon(b[k])]
            if bad: mismatch(step, f'env {i} info {bad[:5]}')
            missing = [k for k in ('is_success', 'reason', 'segment_seconds', 'elapsed_seconds', 'require_countersteer_exit', 'countersteer_calls',
                                   'countersteer_rejected', 'countersteer_qualified_exits', 'nitro_used', 'small_boost_used', 'collisions',
                                   'transition_stage', 'window_ticks', 'milestones_paid', 'equivalent_seconds', 'exit_continuation_seconds',
                                   'nitro_gathered_bottles', 'rapid_retriggers', 'shaping_weight') if k not in b]
            if missing: mismatch(step, f'callback keys missing {missing}')
        if report['mismatch']: break
    print(json.dumps(report, indent=1))
    if args.json: args.json.write_text(json.dumps(report, indent=1) + '\n')
    raise SystemExit(1 if report['mismatch'] else 0)


if __name__ == '__main__':
    main()

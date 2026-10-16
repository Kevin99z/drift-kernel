#!/usr/bin/env python3
"""Step-by-step comparison of BatchCornerEnv against N Python FrozenCornerEnv instances, plus throughput.

Both sides receive identical actions and reset seeds. Observations are compared as float32 bytes, rewards and info
floats as float.hex(), the native state as a canonical dict. Use non-test seeds only (never 71000-71063).

  batch_parity.py [--config P --skill P [--track P]] [--envs 8 --decisions 600 --seed 52000] [--json out.json]
Without --config/--skill an authored synthetic vehicle and random-weight synthetic skill are used.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'python'))

from drift_kernel.batch_env import BatchCornerEnv  # noqa: E402
from drift_kernel.config import load_config, synthetic_config  # noqa: E402
from drift_kernel.corner_env import FrozenCornerEnv  # noqa: E402
from drift_kernel.env import configuration_hash  # noqa: E402
from drift_kernel.frozen_countersteer import FrozenCountersteer  # noqa: E402


def synthetic_fixture(seed=5):
    config = synthetic_config(); config['parameters'].update(kartId=700723, boostDuration=3., driftReturnProtect=0)
    config['metadata'] = {'kart': 'orbit', 'source': 'authored synthetic fixture'}
    rng = np.random.default_rng(seed)
    arrays = {'w0': rng.normal(0, 1, (16, 7)).astype(np.float32), 'b0': rng.normal(0, .1, 16).astype(np.float32),
              'w1': rng.normal(0, .5, (16, 16)).astype(np.float32), 'b1': rng.normal(0, .1, 16).astype(np.float32),
              'w2': rng.normal(0, 1, (90, 16)).astype(np.float32), 'b2': rng.normal(0, .1, 90).astype(np.float32)}
    skill = FrozenCountersteer({'actor_sha256': 'synthetic', 'config_hash': configuration_hash({**config, 'dt': 1 / 60})}, arrays)
    return config, skill


def canon(value):
    if isinstance(value, dict):
        return {k: canon(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [canon(v) for v in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return float(value).hex()
    if isinstance(value, (float, np.floating)):
        return float(value).hex()
    return value


class Policy:
    """Sticky random controls biased towards drifting, holding nitro and requesting the countersteer skill."""
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed); self.left = 0; self.action = [1, 0, 0, 0, 0]

    def __call__(self):
        if self.left <= 0:
            self.left = int(self.rng.integers(1, 6))
            self.action = [int(self.rng.integers(0, 3)), int(self.rng.random() < .03), int(self.rng.random() < .55),
                           int(self.rng.random() < .6), int(self.rng.random() < .5)]
        self.left -= 1
        return list(self.action)


def compare_run(config, skill, track, args, objective, preset, milestones, shaping, require_exit, label):
    n = args.envs
    envs = [FrozenCornerEnv(config, skill, require_exit=require_exit, reward_preset=preset, milestones=milestones,
                            objective=objective, track=track, shaping_weight=shaping) for _ in range(n)]
    batch = BatchCornerEnv(config, skill, n, track=track, reward_preset=preset, milestones=milestones, objective=objective,
                           shaping_weight=shaping, require_exit=require_exit)
    policies = [Policy(args.seed + 1000 + i) for i in range(n)]
    if args.policy == 'teacher':
        from drift_kernel.corner_teacher import CornerTeacher, TeacherParams
        params = TeacherParams(exit_style='two_drift', initiate_metres=90, nitro_metres=-150) if track is not None else TeacherParams()
        teacher = CornerTeacher(params); policies = [(lambda env=env: teacher.act(env)) for env in envs]
    elif args.policy == 'checkpoint':
        from stable_baselines3 import PPO
        model = PPO.load(args.checkpoint, device='cpu')
        policies = [(lambda env=env: model.predict(env._observation(), deterministic=True)[0].tolist()) for env in envs]
    options = (lambda i: {'randomize': True, 'entry_index': track.indices('validation')[i % len(track.indices('validation'))]}) \
        if args.policy == 'checkpoint' and track is not None else (lambda i: None)
    for i, env in enumerate(envs):
        env.reset(seed=args.seed + i, options=options(i)); batch.reset_env(i, args.seed + i, options(i))
    batch.finish_reset(range(n))
    stats = {'label': label, 'decisions': 0, 'episodes': 0, 'successes': 0, 'skill_calls': 0, 'mismatch': None,
             'reasons': {}, 'countersteer_calls': 0, 'physics_steps': 0}
    for i, env in enumerate(envs):
        if env._observation().tobytes() != batch.core.obs[i].tobytes():
            stats['mismatch'] = f'reset obs env {i}'; return stats
    for decision in range(args.decisions):
        actions = [p() for p in policies]
        obs, reward, term, trunc = batch.step(np.array(actions))
        resets = []
        for i, env in enumerate(envs):
            o, r, te, tr, info = env.step(actions[i])
            binfo = batch.info(i)
            problems = []
            if o.tobytes() != obs[i].tobytes():
                bad = np.flatnonzero(o != obs[i]); problems.append(f'obs {bad.tolist()[:6]} {o[bad][:3]} vs {obs[i][bad][:3]}')
            if float(r).hex() != float(reward[i]).hex(): problems.append(f'reward {r!r} vs {float(reward[i])!r}')
            if te != bool(term[i]) or tr != bool(trunc[i]): problems.append(f'done {te},{tr} vs {term[i]},{trunc[i]}')
            for key, value in binfo.items():
                if key in info and canon(info[key]) != canon(value):
                    problems.append(f'info {key} {info[key]!r} vs {value!r}')
            if canon(env.state) != canon(batch.state(i)):
                diff = [k for k in env.state if canon(env.state.get(k)) != canon(batch.state(i).get(k))]
                problems.append(f'state {diff[:6]}')
            if problems:
                stats['mismatch'] = f'decision {decision} env {i}: ' + '; '.join(problems[:4]); return stats
            if te or tr:
                stats['episodes'] += 1; stats['successes'] += int(info['is_success'])
                stats['reasons'][info['reason']] = stats['reasons'].get(info['reason'], 0) + 1
                stats['countersteer_calls'] += info['countersteer_calls']
                stats['qualified_exits'] = stats.get('qualified_exits', 0) + info['countersteer_qualified_exits']
                stats['exit_valued'] = stats.get('exit_valued', 0) + int(info['exit_continuation_seconds'] is not None)
                stats['physics_steps'] += info['physics_steps']
                env.reset(options=options(i + stats['episodes'])); batch.reset_env(i, None, options(i + stats['episodes'])); resets.append(i)
        if resets:
            batch.finish_reset(resets)
            for i in resets:
                if envs[i]._observation().tobytes() != batch.core.obs[i].tobytes():
                    stats['mismatch'] = f'decision {decision} reset obs env {i}'; return stats
        stats['decisions'] += n
    stats['skill_calls'] = batch.skill_calls
    return stats


def throughput(config, skill, track, args, objective, envs_list, precision):
    """Single-thread decisions/s: Python FrozenCornerEnv vs the batch (skill inference included, exact mode)."""
    result = {}
    env = FrozenCornerEnv(config, skill, require_exit=False, objective=objective, track=track)
    policy = Policy(args.seed + 99); env.reset(seed=args.seed); count = 0; start = time.perf_counter()
    while time.perf_counter() - start < args.seconds:
        _, _, te, tr, _ = env.step(policy()); count += 1
        if te or tr: env.reset()
    result['python_decisions_per_s'] = count / (time.perf_counter() - start)
    for n in envs_list:
        batch = BatchCornerEnv(config, skill, n, track=track, objective=objective, require_exit=False, precision=precision,
                               skill_inference='numpy')
        policies = [Policy(args.seed + 5000 + i) for i in range(n)]
        batch.reset(seeds=range(args.seed, args.seed + n)); count = 0; start = time.perf_counter()
        while time.perf_counter() - start < args.seconds:
            _, _, te, tr = batch.step(np.array([p() for p in policies])); count += n
            done = np.flatnonzero(te | tr)
            for i in done: batch.reset_env(int(i))
            if done.size: batch.finish_reset(done)
        result[f'batch_{precision}_{n}_decisions_per_s'] = count / (time.perf_counter() - start)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path); parser.add_argument('--skill', type=Path); parser.add_argument('--track', type=Path)
    parser.add_argument('--envs', type=int, default=8); parser.add_argument('--decisions', type=int, default=600)
    parser.add_argument('--seed', type=int, default=52000); parser.add_argument('--json', type=Path)
    parser.add_argument('--throughput', action='store_true'); parser.add_argument('--seconds', type=float, default=20.)
    parser.add_argument('--quick', action='store_true', help='one configuration only')
    parser.add_argument('--policy', choices=('random', 'teacher', 'checkpoint'), default='random')
    parser.add_argument('--checkpoint', type=Path)
    args = parser.parse_args()
    if 71000 <= args.seed <= 71063 + 1000 + args.envs or args.seed <= 71063 < args.seed + args.envs + 1000:
        raise SystemExit('Seeds overlap the reserved test range 71000-71063')
    if args.config:
        config = load_config(args.config); skill = FrozenCountersteer.load(args.skill, config)
    else:
        config, skill = synthetic_fixture()
    track = None
    if args.track:
        from drift_kernel.track import CornerTrack
        track = CornerTrack.load(args.track)
    runs = [('race', 'gather', False, .5, False), ('countersteer_exit', 'dense_wall', True, 1., True), ('race', 'dense', True, 0., False)]
    if args.quick: runs = runs[:1]
    report = {'runs': []}
    for objective, preset, milestones, shaping, require_exit in runs:
        label = f'{objective}/{preset}/milestones={milestones}/shaping={shaping}/require_exit={require_exit}'
        stats = compare_run(config, skill, track, args, objective, preset, milestones, shaping, require_exit, label)
        print(json.dumps(stats), flush=True); report['runs'].append(stats)
    if args.throughput:
        for precision in ('float64', 'float32'):
            report.setdefault('throughput', {}).update(throughput(config, skill, track, args, 'race', [1, 16, 256], precision))
        print(json.dumps(report['throughput'], indent=1))
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + '\n')
    raise SystemExit(1 if any(r['mismatch'] for r in report['runs']) else 0)


if __name__ == '__main__':
    main()

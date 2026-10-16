#!/usr/bin/env python3
"""Where do float and double trajectories first part ways? CPU double vs CPU float under identical controls.

The controls are chosen on the double environment (a PPO checkpoint, or sticky random) and replayed unchanged on the
float environment. Every decision compares the discrete native state (phase, trigger type, nitro/boost counters,
contacts, small-boost flags) and records the first field to differ, plus the continuous pose error at that moment.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'python'))

from drift_kernel.batch_env import BatchCornerEnv  # noqa: E402

DISCRETE = ('phase', 'triggerType', 'grounded', 'forceSlip', 'ahead', 'nitroStock', 'nitroCollected', 'nitroUsed', 'nitroWasted',
            'smallBoostUsed', 'smallBoostChain', 'smallBoostQualified', 'smallBoostNitroQueued', 'retriggers', 'lastDriftSteer',
            'returnSteer', 'returnDirection', 'hasTriggerCuttingOper', 'previousTrigger', 'lastDriftWasBroken', 'returnProtectLatched')


def boolean_clocks(s):
    return {'boost_active': s['boostRemaining'] > 0, 'small_boost_active': s['smallBoostRemaining'] > 0,
            'small_ready': s['smallBoostReadyRemaining'] > 0, 'contacts': (s.get('groundContact') or {}).get('count')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True); parser.add_argument('--skill', type=Path, required=True)
    parser.add_argument('--track', type=Path); parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--envs', type=int, default=64); parser.add_argument('--seed', type=int, default=58400)
    parser.add_argument('--decisions', type=int, default=200); parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    from drift_kernel.config import load_config
    from drift_kernel.frozen_countersteer import FrozenCountersteer
    config = load_config(args.config); skill = FrozenCountersteer.load(args.skill, config)
    track = None
    if args.track:
        from drift_kernel.track import CornerTrack
        track = CornerTrack.load(args.track)
    n = args.envs
    double = BatchCornerEnv(config, skill, n, track=track, objective='race', require_exit=False, precision='float64', skill_inference='exact')
    single = BatchCornerEnv(config, skill, n, track=track, objective='race', require_exit=False, precision='float32', skill_inference='numpy')
    seeds = range(args.seed, args.seed + n)
    double.reset(seeds=seeds); single.reset(seeds=seeds)
    model = None
    if args.checkpoint:
        from stable_baselines3 import PPO
        model = PPO.load(args.checkpoint, device='cpu')
    rng = np.random.default_rng(args.seed); first = [None] * n; active = np.ones(n, bool)
    for decision in range(args.decisions):
        if model is not None:
            actions = model.predict(double.core.obs.copy(), deterministic=True)[0]
        else:
            actions = np.stack([rng.integers(0, 3, n), rng.random(n) < .03, rng.random(n) < .55, rng.random(n) < .6, rng.random(n) < .5], 1).astype(int)
        _, _, t64, r64 = double.step(actions); _, _, t32, r32 = single.step(actions)
        for i in np.flatnonzero(active):
            a, b = double.state(i), single.state(i)
            fields = [k for k in DISCRETE if a[k] != b[k]]
            ca, cb = boolean_clocks(a), boolean_clocks(b)
            fields += [k for k in ca if ca[k] != cb[k]]
            if (t64[i] or r64[i]) != (t32[i] or r32[i]): fields.append('episode_end')
            if fields:
                first[i] = {'decision': decision, 'fields': fields, 'pose_error_m': math.hypot(a['position']['x'] - b['position']['x'], a['position']['z'] - b['position']['z']),
                            'speed_mps': math.hypot(a['velocity']['x'], a['velocity']['z']), 'phase_double': a['phase'], 'phase_float': b['phase']}
                active[i] = False
        done = np.flatnonzero((t64 | r64) | (t32 | r32))
        for env in (double, single):
            for i in done: env.reset_env(int(i), args.seed + 1000 + int(i) + decision)
            if done.size: env.finish_reset(done)
        active[done] = False
        if not active.any(): break
    found = [f for f in first if f]
    counts = Counter(f['fields'][0] for f in found)
    report = {'controls': 'PPO checkpoint chosen on double' if model else 'sticky random', 'envs': n, 'with_discrete_divergence': len(found),
              'first_field_counts': dict(counts.most_common()),
              'decision_quantiles': {q: float(np.quantile([f['decision'] for f in found], p)) for q, p in (('p10', .1), ('p50', .5), ('p90', .9))} if found else None,
              'pose_error_at_first_discrete_m': {q: float(np.quantile([f['pose_error_m'] for f in found], p)) for q, p in (('p50', .5), ('p90', .9), ('max', 1.))} if found else None,
              'examples': found[:8]}
    print(json.dumps(report, indent=1))
    if args.json: args.json.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()

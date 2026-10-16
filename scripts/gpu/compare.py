#!/usr/bin/env python3
"""Compare batched-environment backends: lockstep trajectory divergence and outcome distributions.

Backends: cpu64 (_batch; bit-identical to the Python environment), cpu32 (_batch_f32; float, no FMA) and cuda32
(_batch_cuda; float on the GPU, -fmad=false). Locally: --backends cpu64 cpu32. On the RTX 4090: cpu32 cuda32 (the
transcendental-function difference only) and cpu64 cuda32 (everything float changes).

  lockstep  same resets and the same open-loop controls (sticky random, or --replay: the user's recorded inputs
            from each training entry); reports per-decision pose divergence and whether episode outcomes change.
  outcomes  every backend runs its own closed loop (sticky random, or --checkpoint: a PPO corner policy) over the
            same reset schedule; reports outcome distributions and two-sample KS statistics.
Seeds must not overlap the reserved test range 71000-71063.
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
sys.path.insert(0, str(ROOT / 'scripts' / 'parity'))

from drift_kernel.batch_env import BatchCornerEnv  # noqa: E402

OUTCOME_KEYS = ('is_success', 'segment_seconds', 'finish_speed_kmh', 'collisions', 'equivalent_seconds', 'countersteer_calls', 'elapsed_seconds')
CUDA_INFO = {'is_success': 0, 'reason': 1, 'segment_seconds': 2, 'elapsed_seconds': 3, 'countersteer_calls': 4, 'collisions': 9,
             'equivalent_seconds': 12, 'finish_speed_kmh': 15, 'x': 16, 'z': 17, 'speed': 18, 'heading': 19}
REASONS = {None: 0, 'escaped_track': 1, 'invalid_route_jump': 2, 'lap_complete': 3, 'segment_complete': 4, 'time_limit': 5,
           'missing_countersteer_exit': 6}


class Backend:
    def __init__(self, kind, config, skill, n, track, objective, preset):
        self.kind, self.n, self.track = kind, n, track
        if kind == 'cuda32':
            from drift_kernel.batch_env import CudaBatchCornerEnv
            self.env = CudaBatchCornerEnv(config, skill, n, track=track, objective=objective, reward_preset=preset, require_exit=False)
            self.torch = self.env.torch
        else:
            mode = 'exact' if kind == 'cpu64' else 'numpy'
            self.env = BatchCornerEnv(config, skill, n, track=track, objective=objective, reward_preset=preset, require_exit=False,
                                      precision='float64' if kind == 'cpu64' else 'float32', skill_inference=mode)

    def reset(self, indices, targets, randomize, draws):
        if self.kind == 'cuda32':
            mask = np.zeros(self.n, bool); mask[indices] = True
            index = np.zeros(self.n, np.int32); index[indices] = targets
            d = np.zeros((self.n, 4), np.float32)
            if self.track is not None:
                d[indices, 0] = randomize; d[indices, 1] = draws[:, 0]; d[indices, 2] = draws[:, 1]
            else:
                d[indices, :3] = draws
            self.env.reset_explicit(mask, index, d)
        else:
            for k, i in enumerate(indices):
                self.env.reset_explicit(int(i), int(targets[k]), bool(randomize[k]), *draws[k])
            self.env.finish_reset(indices)

    def step(self, actions):
        obs, reward, term, trunc = self.env.step(actions)
        if self.kind == 'cuda32':
            self.env.check()
            return obs.cpu().numpy(), reward.cpu().numpy(), term.cpu().numpy().astype(bool), trunc.cpu().numpy().astype(bool)
        return obs, reward, term, trunc

    def poses(self):
        if self.kind == 'cuda32':
            info = self.env.infos(); return np.stack([info[k].cpu().numpy() for k in ('x', 'z', 'speed', 'heading')], axis=1).astype(np.float64)
        rows = []
        for i in range(self.n):
            s = self.env.state(i); rows.append((s['position']['x'], s['position']['z'], math.hypot(s['velocity']['x'], s['velocity']['z']), s['heading']))
        return np.array(rows)

    def outcomes(self, indices):
        if self.kind == 'cuda32':
            info = {k: v.cpu().numpy() for k, v in self.env.infos().items()}
            rows = []
            for i in indices:
                row = {k: float(info[k][i]) for k in ('segment_seconds', 'finish_speed_kmh', 'collisions', 'equivalent_seconds', 'countersteer_calls', 'elapsed_seconds')}
                row['is_success'] = bool(info['is_success'][i]); row['reason'] = int(info['reason'][i])
                for k in ('segment_seconds', 'finish_speed_kmh'):
                    if row[k] < 0: row[k] = None
                rows.append(row)
            return rows
        rows = []
        for i in indices:
            info = self.env.info(int(i)); row = {k: info[k] for k in OUTCOME_KEYS}; row['reason'] = REASONS[info['reason']]; rows.append(row)
        return rows


class Schedule:
    """Deterministic reset draws shared by all backends: (target, randomize, draws) for episode k of env i."""
    def __init__(self, seed, track, course):
        self.seed, self.track, self.course = seed, track, course

    def __call__(self, env, episode):
        rng = np.random.default_rng([self.seed, env, episode])
        if self.track is not None:
            train = self.track.indices('train')
            return train[int(rng.integers(len(train)))], True, np.array([rng.uniform(-1, 1), rng.uniform(-.5, .5), 0.])
        return int(rng.integers(len(self.course.right_angle_corners))), True, np.array([rng.uniform(0, 15), rng.uniform(-.5, .5), rng.uniform(-.02, .02)])


def sticky_actions(seed, n, decisions):
    rng = np.random.default_rng(seed); out = np.zeros((decisions, n, 5), np.int64); current = np.tile([1, 0, 0, 0, 0], (n, 1)); left = np.zeros(n, int)
    for d in range(decisions):
        renew = left <= 0
        current[renew] = np.stack([rng.integers(0, 3, renew.sum()), rng.random(renew.sum()) < .03, rng.random(renew.sum()) < .55,
                                   rng.random(renew.sum()) < .6, rng.random(renew.sum()) < .5], axis=1)
        left[renew] = rng.integers(1, 6, renew.sum()); left -= 1; out[d] = current
    return out


def lockstep(backends, args, schedule, replay):
    n = args.envs; a, b = backends
    if replay is not None:
        ticks, entries = replay
        targets = np.array([entries[i % len(entries)] for i in range(n)]); randomize = np.zeros(n, bool); draws = np.zeros((n, 3))
        starts = np.array([args.track_obj.entries[t]['source_tick'] for t in targets])
        actions = np.zeros((args.decisions, n, 5), np.int64)
        for d in range(args.decisions):
            for i in range(n):
                tick = starts[i] + 1 + 3 * d; actions[d, i] = ticks[tick] if tick < len(ticks) and ticks[tick] is not None else [1, 0, 0, 0, 0]
    else:
        rows = [schedule(i, 0) for i in range(n)]
        targets = np.array([r[0] for r in rows]); randomize = np.array([r[1] for r in rows]); draws = np.stack([r[2] for r in rows])
        actions = sticky_actions(args.seed + 7, n, args.decisions)
        if args.controls == 'neutral':
            actions[:] = [1, 0, 0, 0, 0]
    for backend in backends: backend.reset(np.arange(n), targets, randomize, draws)
    active = np.ones(n, bool); errors = np.full((args.decisions, n), np.nan); outcome = [None] * n
    for d in range(args.decisions):
        results = [backend.step(actions[d]) for backend in backends]
        pa, pb = a.poses(), b.poses()
        errors[d, active] = np.hypot(pa[active, 0] - pb[active, 0], pa[active, 1] - pb[active, 1])
        done_a = results[0][2] | results[0][3]; done_b = results[1][2] | results[1][3]
        finished = active & (done_a | done_b)
        for i in np.flatnonzero(finished):
            if done_a[i] and done_b[i]:
                outcome[i] = (a.outcomes([i])[0], b.outcomes([i])[0], d, d)
            else:
                outcome[i] = ('desynchronised', int(done_a[i]), int(done_b[i]), d)
        active &= ~finished
        if not active.any(): break
        # Environments finished in only one backend cannot keep stepping in lockstep; restart both from their draws.
        restart = np.flatnonzero(done_a | done_b)
        if restart.size:
            for backend in backends: backend.reset(restart, targets[restart], randomize[restart], draws[restart])
    report = {'envs': n, 'decisions': args.decisions}
    seconds = {f'{t:g}s': int(round(t * 20)) - 1 for t in (.25, 1, 3, 6, 10, 15)}
    report['pose_error_m_quantiles'] = {}
    for label, d in seconds.items():
        if d < len(errors):
            row = errors[d][np.isfinite(errors[d])]
            if row.size: report['pose_error_m_quantiles'][label] = {q: float(np.quantile(row, p)) for q, p in (('p50', .5), ('p90', .9), ('max', 1.))}
    report['first_decision_exceeding'] = {}
    for threshold in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.):
        first = []
        for i in range(n):
            column = errors[:, i]; hit = np.flatnonzero(np.isfinite(column) & (column > threshold))
            first.append(int(hit[0]) if hit.size else None)
        hits = [f for f in first if f is not None]
        report['first_decision_exceeding'][f'{threshold:g}m'] = {'fraction': len(hits) / n, 'median_decision': float(np.median(hits)) if hits else None}
    both = [o for o in outcome if o is not None and o[0] != 'desynchronised']
    report['episodes_compared'] = len(both)
    report['desynchronised_endings'] = sum(1 for o in outcome if o is not None and o[0] == 'desynchronised')
    if both:
        report['same_reason'] = sum(x['reason'] == y['reason'] for x, y, _, _ in both) / len(both)
        report['same_success'] = sum(x['is_success'] == y['is_success'] for x, y, _, _ in both) / len(both)
        for key in ('segment_seconds', 'finish_speed_kmh', 'equivalent_seconds', 'collisions'):
            diffs = [abs(x[key] - y[key]) for x, y, _, _ in both if x[key] is not None and y[key] is not None]
            if diffs: report[f'abs_diff_{key}'] = {'mean': float(np.mean(diffs)), 'p90': float(np.quantile(diffs, .9)), 'max': float(np.max(diffs))}
    return report


def ks(x, y):
    x, y = np.sort(np.asarray(x, float)), np.sort(np.asarray(y, float))
    if not len(x) or not len(y): return None
    grid = np.concatenate([x, y]); d = float(np.max(np.abs(np.searchsorted(x, grid, 'right') / len(x) - np.searchsorted(y, grid, 'right') / len(y))))
    ne = len(x) * len(y) / (len(x) + len(y)); lam = (math.sqrt(ne) + .12 + .11 / math.sqrt(ne)) * d
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101)) if lam > 0 else 1.
    return {'statistic': d, 'p_value': float(min(1., max(0., p)))}


def outcomes(backends, args, schedule, policy_factory):
    rows = {}
    for backend in backends:
        n = backend.n; episode = np.zeros(n, int); policy = policy_factory(backend)
        first = [schedule(i, 0) for i in range(n)]
        backend.reset(np.arange(n), np.array([f[0] for f in first]), np.array([f[1] for f in first]), np.stack([f[2] for f in first]))
        obs = None; collected = []; start = time.perf_counter()
        actions_rng = np.random.default_rng(args.seed + 11)
        while len(collected) < args.episodes:
            actions = policy(obs, actions_rng)
            obs, _, term, trunc = backend.step(actions)
            done = np.flatnonzero(term | trunc)
            if done.size:
                collected.extend(backend.outcomes(done)); episode[done] += 1
                sched = [schedule(int(i), int(episode[i])) for i in done]
                backend.reset(done, np.array([s[0] for s in sched]), np.array([s[1] for s in sched]), np.stack([s[2] for s in sched]))
                if backend.kind == 'cuda32': obs = backend.env.obs.cpu().numpy()
                else: obs = backend.env.core.obs.copy()
        rows[backend.kind] = {'episodes': collected[:args.episodes], 'wall_seconds': time.perf_counter() - start}
    report = {}
    for kind, data in rows.items():
        eps = data['episodes']; summary = {'episodes': len(eps), 'success_rate': float(np.mean([e['is_success'] for e in eps]))}
        for key in ('segment_seconds', 'finish_speed_kmh', 'equivalent_seconds', 'collisions'):
            values = [e[key] for e in eps if e[key] is not None]
            if values: summary[key] = {'mean': float(np.mean(values)), 'stderr': float(np.std(values) / math.sqrt(len(values))),
                                       'p10': float(np.quantile(values, .1)), 'p50': float(np.quantile(values, .5)), 'p90': float(np.quantile(values, .9))}
        report[kind] = summary
    kinds = list(rows)
    for key in ('segment_seconds', 'finish_speed_kmh', 'equivalent_seconds', 'collisions'):
        a = [e[key] for e in rows[kinds[0]]['episodes'] if e[key] is not None]; b = [e[key] for e in rows[kinds[1]]['episodes'] if e[key] is not None]
        report.setdefault('ks', {})[key] = ks(a, b)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backends', nargs=2, default=['cpu64', 'cpu32'], choices=('cpu64', 'cpu32', 'cuda32'))
    parser.add_argument('--mode', choices=('lockstep', 'outcomes'), default='lockstep')
    parser.add_argument('--config', type=Path); parser.add_argument('--skill', type=Path); parser.add_argument('--track', type=Path)
    parser.add_argument('--replay', type=Path, help='user replay; lockstep starts each env at a training entry with those inputs')
    parser.add_argument('--checkpoint', type=Path, help='PPO corner policy for closed-loop outcomes (deterministic)')
    parser.add_argument('--objective', default='race'); parser.add_argument('--preset', default='gather')
    parser.add_argument('--envs', type=int, default=64); parser.add_argument('--decisions', type=int, default=400)
    parser.add_argument('--episodes', type=int, default=256); parser.add_argument('--seed', type=int, default=58000)
    parser.add_argument('--controls', choices=('random', 'neutral'), default='random',
                        help='lockstep without --replay: sticky random, or throttle only (no drift/boost events)')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    if 71000 - 20 <= args.seed <= 71063:
        raise SystemExit('Seeds overlap the reserved test range 71000-71063')
    from batch_parity import synthetic_fixture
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
    args.track_obj = track
    backends = [Backend(kind, config, skill, args.envs, track, args.objective, args.preset) for kind in args.backends]
    schedule = Schedule(args.seed, track, backends[0].env.course)
    report = {'backends': args.backends, 'mode': args.mode, 'seed': args.seed, 'track': track.name if track else 'canal_rectangle',
              'vehicle': 'private config' if args.config else 'synthetic'}
    if args.mode == 'lockstep':
        replay = None
        if args.replay:
            from drift_kernel import human_demo
            ticks, digest = human_demo.load_replay(args.replay); replay = (ticks, list(track.indices('train'))); report['replay_sha256'] = digest
        report['controls'] = 'user replay inputs (training entries)' if replay else ('throttle only' if args.controls == 'neutral' else 'sticky random')
        report.update(lockstep(backends, args, schedule, replay))
    else:
        if args.checkpoint:
            from stable_baselines3 import PPO
            model = PPO.load(args.checkpoint, device='cpu')
            def factory(backend):
                def act(obs, rng):
                    if obs is None: obs = backend.env.obs.cpu().numpy() if backend.kind == 'cuda32' else backend.env.core.obs.copy()
                    return model.predict(obs, deterministic=True)[0]
                return act
            report['controls'] = 'PPO checkpoint (deterministic)'
        else:
            def factory(backend):
                state = {'left': np.zeros(backend.n, int), 'current': np.tile([1, 0, 0, 0, 0], (backend.n, 1))}
                def act(obs, rng):
                    renew = state['left'] <= 0; k = int(renew.sum())
                    state['current'][renew] = np.stack([rng.integers(0, 3, k), rng.random(k) < .03, rng.random(k) < .55, rng.random(k) < .6, rng.random(k) < .5], axis=1)
                    state['left'][renew] = rng.integers(1, 6, k); state['left'] -= 1
                    return state['current'].copy()
                return act
            report['controls'] = 'sticky random'
        report.update(outcomes(backends, args, schedule, factory))
    print(json.dumps(report, indent=1))
    if args.json: args.json.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()

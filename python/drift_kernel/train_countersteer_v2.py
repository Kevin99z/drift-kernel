"""Train and freeze countersteer v2 from exhaustive native duration rollouts.

Every start is labelled by trying all 60 holds in the real kernel. The actor is fitted to a
soft target over candidate regret (km/h below the best straightened outcome), selected on
controlled validation seeds only; real held-out states (human lap 3) are reported, never selected on.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np
import torch

from . import countersteer_v2 as v2
from .config import load_config
from .countersteer import require_orbit, slip_angle
from .env import configuration_hash
from .frozen_countersteer import FrozenCountersteer, native_fingerprint_v2, write_actor
from .native import Simulation

TEMPERATURE_KMH = 1.


def label(sim, params, starts):
    """Observation and per-candidate score vectors for (state, turn) starts."""
    x, scores, outcomes = [], [], []
    for state, turn in starts:
        rows = v2.oracle(sim, state, turn)
        x.append(v2.observation(state, turn, params)); scores.append([r['score'] for r in rows]); outcomes.append(rows)
    return np.asarray(x, np.float32), np.asarray(scores, np.float64), outcomes


def summarize(choices, scores, outcomes):
    """Regret and outcome statistics for chosen hold indices."""
    best = scores.max(1); picked = scores[np.arange(len(choices)), choices]
    rows = [outcomes[i][c] for i, c in enumerate(choices)]
    feasible = [any(r['aligned'] for r in o) for o in outcomes]
    return {'episodes': len(choices), 'mean_regret_kmh': float(np.mean(best - picked)),
            'median_regret_kmh': float(np.median(best - picked)),
            'aligned': int(sum(r['aligned'] for r in rows)), 'oracle_aligned_feasible': int(sum(feasible)),
            'mean_speed_kmh': float(np.mean([r['speed_kmh'] for r in rows])),
            'mean_abs_slip_degrees': float(np.mean([abs(r['slip_degrees']) for r in rows])),
            'mean_hold_ticks': float(np.mean([r['hold_ticks'] for r in rows]))}


def network(inputs, outputs, seed):
    torch.manual_seed(seed)
    return torch.nn.Sequential(torch.nn.Linear(inputs, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(),
                               torch.nn.Linear(64, outputs))


def fit(x, scores, validation, epochs, seed):
    """Soft-target cross entropy; keep the epoch with the lowest controlled-validation regret."""
    net = network(x.shape[1], scores.shape[1], seed)
    target = torch.softmax(torch.as_tensor((scores - scores.max(1, keepdims=True)) / TEMPERATURE_KMH, dtype=torch.float32), 1)
    data = torch.as_tensor(x); optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)
    generator = torch.Generator().manual_seed(seed); best = (math.inf, None, -1); history = []
    vx, vscores, voutcomes = validation
    for epoch in range(epochs):
        for batch in torch.randperm(len(data), generator=generator).split(256):
            loss = -(target[batch] * torch.log_softmax(net(data[batch]), 1)).sum(1).mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        if epoch % 10 == 9 or epoch == epochs - 1:
            with torch.no_grad(): choices = net(torch.as_tensor(vx)).argmax(1).numpy()
            regret = summarize(choices, vscores, voutcomes)['mean_regret_kmh']; history.append({'epoch': epoch, 'validation_regret_kmh': regret})
            if regret < best[0]: best = (regret, {k: v.clone() for k, v in net.state_dict().items()}, epoch)
    net.load_state_dict(best[1])
    return net, best[2], history


def arrays_of(net):
    layers = [m for m in net if isinstance(m, torch.nn.Linear)]
    return {**{f'w{i}': l.weight.detach().numpy() for i, l in enumerate(layers)},
            **{f'b{i}': l.bias.detach().numpy() for i, l in enumerate(layers)}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True); p.add_argument('--pool', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='New run directory (reports, datasets)')
    p.add_argument('--skill-output', type=Path, help='New frozen skill directory; never overwritten')
    p.add_argument('--seed', type=int, default=42); p.add_argument('--train-real', type=int, default=2048)
    p.add_argument('--train-controlled', type=int, default=2048); p.add_argument('--validation-controlled', type=int, default=256)
    p.add_argument('--validation-seed', type=int, default=32000); p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--threads', type=int, default=1)
    args = p.parse_args()
    torch.set_num_threads(args.threads); config = load_config(args.config); require_orbit(config)
    if args.output.exists() and any(args.output.iterdir()): p.error('Output directory must be new or empty')
    if args.skill_output and args.skill_output.exists(): p.error('Skill output already exists; frozen skills are never overwritten')
    args.output.mkdir(parents=True, exist_ok=True)
    pool_bytes = args.pool.read_bytes(); pool = json.loads(pool_bytes)['entries']
    train_pool = [e for e in pool if e['split'] == 'train']; held_out = [e for e in pool if e['split'] == 'validation']
    native = {**config, 'dt': 1 / 60}; sim = Simulation(native); blank = sim.snapshot()
    params = native['parameters']
    for entry in pool:
        if not v2.mature(entry['state'], params) or entry['turn'] != entry['state']['lastDriftSteer']:
            raise ValueError('Pool entry is not a mature drift on its recorded side')
    started = time.perf_counter(); rng = np.random.default_rng(args.seed)
    starts = [v2.perturbed_state(train_pool[int(rng.integers(len(train_pool)))], rng) for _ in range(args.train_real)]
    starts += [v2.controlled_state(blank, rng, params) for _ in range(args.train_controlled)]
    x, scores, outcomes = label(sim, params, starts)
    vrng = np.random.default_rng(args.validation_seed)
    validation = label(sim, params, [v2.controlled_state(blank, vrng, params) for _ in range(args.validation_controlled)])
    real = label(sim, params, [(e['state'], e['turn']) for e in held_out])
    labelled = time.perf_counter() - started
    net, epoch, history = fit(x, scores, validation, args.epochs, args.seed)
    with torch.no_grad():
        choose = lambda data: net(torch.as_tensor(data)).argmax(1).numpy()
        report = {'train': summarize(choose(x), scores, outcomes), 'validation_controlled': summarize(choose(validation[0]), *validation[1:]),
                  'held_out_real_lap3': summarize(choose(real[0]), *real[1:])}
    # One fixed hold chosen on the training labels, as a non-learned baseline.
    fixed = int(np.argmax(scores.mean(0)))
    report['fixed_hold_baseline'] = {'hold_ticks': fixed + 1,
        'validation_controlled': summarize(np.full(len(validation[0]), fixed), *validation[1:]),
        'held_out_real_lap3': summarize(np.full(len(real[0]), fixed), *real[1:])}
    real_slip = [-e['turn'] * math.degrees(slip_angle(e['state'])) for e in pool]
    real_speed = [math.hypot(e['state']['velocity']['x'], e['state']['velocity']['z']) for e in pool]
    real_yaw = [e['turn'] * math.degrees(e['state']['yawRate']) for e in pool]
    availability = {'slip_degrees': [min(v2.CONTROLLED['angle_degrees'][0], min(real_slip)), max(v2.CONTROLLED['angle_degrees'][1], max(real_slip))],
                    'speed_mps': [min(v2.CONTROLLED['speed_mps'][0], min(real_speed) * .94), max(v2.CONTROLLED['speed_mps'][1], max(real_speed) * 1.06)],
                    'relative_yaw_degrees': [min(v2.CONTROLLED['relative_yaw_degrees'][0], min(real_yaw) - 20),
                                             max(v2.CONTROLLED['relative_yaw_degrees'][1], max(real_yaw) + 20)]}
    summary = {'task': 'orbit_countersteer_straighten_v2', 'seed': args.seed, 'config_hash': configuration_hash(native),
               'native_fingerprint': native_fingerprint_v2(), 'pool_sha256': hashlib.sha256(pool_bytes).hexdigest(),
               'pool_entries': {'train': len(train_pool), 'held_out_real_lap3': len(held_out)},
               'starts': {'train_real_perturbed': args.train_real, 'train_controlled': args.train_controlled,
                          'validation_controlled': args.validation_controlled, 'validation_seed': args.validation_seed},
               'selected_epoch': epoch, 'fit_history': history, 'labelling_seconds': labelled,
               'objective': 'Speed %d ticks after release (neutral steering, no I) among straightened outcomes (grip, |slip|<=%g deg, '
                            '|yaw|<=%g deg/s); unstraightened outcomes score %g km/h lower minus |slip|. Control returns %d ticks after release.'
                            % (v2.SCORE_TICKS, v2.ALIGN_SLIP_DEGREES, v2.ALIGN_YAW_DEGREES, v2.UNALIGNED_PENALTY_KMH, v2.NEUTRAL_TICKS),
               'availability': availability, 'report': report}
    (args.output / 'report.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: summary[k] for k in ('selected_epoch', 'labelling_seconds', 'availability', 'report')}, indent=2))
    if args.skill_output:
        manifest = {'schema': 2, 'skill': 'orbit-countersteer-v2', 'native_fingerprint': native_fingerprint_v2(),
                    'config_hash': configuration_hash(native), 'observations': list(v2.OBSERVATION_NAMES),
                    'durations_ticks': list(v2.DURATIONS_TICKS), 'post_release_ticks': v2.NEUTRAL_TICKS, 'score_ticks': v2.SCORE_TICKS, 'physics_hz': 60,
                    'activation': 'tanh', 'dtype': 'float32', 'availability': availability, 'objective': summary['objective'],
                    'provenance': {k: summary[k] for k in ('task', 'seed', 'pool_sha256', 'pool_entries', 'starts', 'selected_epoch')}}
        manifest = write_actor(arrays_of(net), args.skill_output, manifest)
        frozen = FrozenCountersteer.load(args.skill_output, config)
        with torch.no_grad(): expected = choose(real[0])
        if [frozen.action(o) for o in real[0]] != expected.tolist(): raise RuntimeError('Frozen actor disagrees with the fitted network')
        print(json.dumps({'skill_output': str(args.skill_output), 'actor_sha256': manifest['actor_sha256'], 'frozen': True}))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Capture bit-exact fingerprints of native/env outputs, to compare two builds of the kernel.

Every float is serialized with float.hex(), so two captures compare equal only if every
state, telemetry, observation, reward and info value is bit-identical. Private inputs are
passed by path and never written next to the outputs; only digests are stored.

  capture.py --output build/parity/before [--interop P] [--orbit P] [--wing P] [--track P]
  capture.py --compare build/parity/before build/parity/after
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'python'))


def canon(value):
    if isinstance(value, dict):
        return {str(k): canon(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [canon(v) for v in value]
    if isinstance(value, np.ndarray):
        return {'dtype': str(value.dtype), 'shape': list(value.shape), 'hex': value.tobytes().hex()}
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value).hex()
    return value


def digest(value):
    return hashlib.sha256(json.dumps(canon(value), sort_keys=True).encode()).hexdigest()[:20]


class Recorder:
    def __init__(self):
        self.groups = {}

    def add(self, group, value):
        self.groups.setdefault(group, []).append(digest(value))

    def save(self, path):
        path.mkdir(parents=True, exist_ok=True)
        summary = {g: {'count': len(v), 'digest': hashlib.sha256(''.join(v).encode()).hexdigest()} for g, v in self.groups.items()}
        (path / 'steps.json').write_text(json.dumps(self.groups) + '\n')
        (path / 'summary.json').write_text(json.dumps(summary, indent=1, sort_keys=True) + '\n')
        return summary


def interop_traces(rec, path):
    from drift_kernel.native import Simulation
    fixtures = json.loads(Path(path).read_text())['fixtures']
    steps = 0
    for fixture in fixtures:
        config = fixture['config']
        sim = Simulation(config, triangles=config.get('triangles'), layers=config.get('layers', []),
                         assist_ranges=config.get('assistRanges', []), smart_assist=config.get('smartAssist', False))
        for action in config['inputs']:
            rec.add('interop/' + fixture['name'], sim.step(action)); steps += 1
    return steps


def random_command(rng, sticky):
    if sticky['left'] <= 0:
        sticky['left'] = int(rng.integers(1, 12))
        sticky['command'] = {'throttle': bool(rng.random() < .9), 'brake': bool(rng.random() < .08),
                             'steer': int(rng.integers(-1, 2)), 'drift': bool(rng.random() < .4),
                             'boost': bool(rng.random() < .3), 'smallBoost': bool(rng.random() < .3)}
    sticky['left'] -= 1
    return sticky['command']


def fuzz_traces(rec, name, config, course, seeds, steps):
    """Random held inputs, including wall contact and occasional snapshot/restore round trips."""
    from drift_kernel.native import Simulation
    total = 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        if course is None:
            sim = Simulation(config)
            state = sim.snapshot(); state.update(velocity={'x': 0., 'z': float(rng.uniform(0, 40))})
        else:
            sim = Simulation(config, course.triangles, course.layers)
            state = sim.snapshot(); state.pop('groundContact', None)
            point = course.sample(float(rng.uniform(0, course.length)))
            speed = float(rng.uniform(10, 60)); lateral = float(rng.uniform(-.6, .6)) * course.half_width
            state.update(position={'x': point.x + math.cos(point.heading) * lateral, 'z': point.z - math.sin(point.heading) * lateral},
                         heading=point.heading + float(rng.uniform(-.3, .3)),
                         velocity={'x': math.sin(point.heading) * speed, 'z': math.cos(point.heading) * speed},
                         trackHeight=0., height=0., verticalVelocity=0., grounded=True, nitroStock=float(rng.integers(0, 3)))
        sim.restore(state)
        sticky = {'left': 0}
        for index in range(steps):
            try:
                result = sim.step(random_command(rng, sticky))
            except Exception as error:  # noqa: BLE001 - the error text is part of the fingerprint
                rec.add(f'fuzz/{name}', {'error': str(error), 'step': index}); break
            rec.add(f'fuzz/{name}', result); total += 1
            if index % 397 == 396:
                sim.restore(sim.snapshot())
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--compare', nargs=2, type=Path)
    parser.add_argument('--interop', type=Path)
    parser.add_argument('--orbit', type=Path)
    parser.add_argument('--wing', type=Path)
    parser.add_argument('--track', type=Path)
    parser.add_argument('--fuzz-steps', type=int, default=1200)
    parser.add_argument('--episodes', type=int, default=8)
    args = parser.parse_args()
    if args.compare:
        a, b = (json.loads((p / 'steps.json').read_text()) for p in args.compare)
        ok = True
        for group in sorted(set(a) | set(b)):
            x, y = a.get(group), b.get(group)
            if x == y:
                print(f'IDENTICAL {group}: {len(x)} records'); continue
            ok = False
            if x is None or y is None:
                print(f'MISSING   {group}'); continue
            first = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
            print(f'DIFFERENT {group}: first mismatch at record {first} of {len(x)}/{len(y)}')
        raise SystemExit(0 if ok else 1)

    from drift_kernel.config import load_config, synthetic_config
    from drift_kernel.course import Course
    rec = Recorder(); counts = {}
    if args.interop:
        counts['interop_steps'] = interop_traces(rec, args.interop)
    canal = Course.canal_rectangle()
    track = None
    if args.track:
        from drift_kernel.track import CornerTrack
        track = CornerTrack.load(args.track)
    configs = {'synthetic': synthetic_config()}
    if args.orbit: configs['orbit'] = load_config(args.orbit)
    if args.wing: configs['wing'] = load_config(args.wing)
    fuzz = 0
    for name, config in configs.items():
        for world, course in (('terrain', None), ('canal', canal), ('track', track.course if track else None)):
            if world == 'track' and course is None:
                continue
            seeds = range(50000, 50000 + args.episodes)
            fuzz += fuzz_traces(rec, f'{name}/{world}', config, course, seeds, args.fuzz_steps)
            if world == 'terrain':
                ramp = {**config, 'parameters': {**config['parameters'], 'terrainMode': 1}}
                fuzz += fuzz_traces(rec, f'{name}/ramp', ramp, None, seeds, args.fuzz_steps)
    counts['fuzz_steps'] = fuzz
    summary = rec.save(args.output)
    (args.output / 'counts.json').write_text(json.dumps(counts, indent=1) + '\n')
    print(json.dumps(counts))
    for group, item in sorted(summary.items()):
        print(f"{group}: {item['count']} {item['digest'][:16]}")


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Throughput of the batched corner environment: decisions/s (x3 physics ticks) including frozen-skill inference.

  benchmark.py --backend cuda32 --envs 1024 4096 16384 [--interleaved both] [--policy mlp] [config options]
  benchmark.py --backend cpu64 --envs 1 16 256     (single thread: run with OMP_NUM_THREADS=1, nice)
CUDA runs keep everything on the device: random actions (or a 64x64 MLP policy) come from torch, finished
environments are reset on the device with reset_random, and the host only synchronises at the end of a timing.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'python'))
sys.path.insert(0, str(ROOT / 'scripts' / 'parity'))


def cuda_run(config, skill, track, n, interleaved, seconds, policy, objective):
    import torch
    from drift_kernel.batch_env import CudaBatchCornerEnv
    env = CudaBatchCornerEnv(config, skill, n, track=track, objective=objective, require_exit=False, interleaved=interleaved, seed=59000)
    device = env.device
    net = None
    if policy == 'mlp':
        net = torch.nn.Sequential(torch.nn.Linear(101, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, 9)).to(device)
    env.reset_random(torch.ones(n, dtype=torch.uint8, device=device))
    generator = torch.Generator(device=device).manual_seed(59000)
    high = torch.tensor([3, 2, 2, 2, 2], device=device)
    def actions():
        if net is None:
            return (torch.rand((n, 5), device=device, generator=generator) * high).to(torch.int32)
        with torch.no_grad():
            logits = net(env.obs)
            steer = logits[:, :3].argmax(1, keepdim=True); rest = (logits[:, 3:7] > 0).to(torch.int64)
            return torch.cat([steer, rest], 1).to(torch.int32)
    for _ in range(20):  # warm-up
        env.step(actions()); env.reset_random()
    torch.cuda.synchronize(device)
    decisions = 0; start = time.perf_counter()
    while True:
        for _ in range(50):
            env.step(actions()); env.reset_random(); decisions += n
        torch.cuda.synchronize(device)
        if time.perf_counter() - start >= seconds: break
    elapsed = time.perf_counter() - start
    env.check()
    return {'envs': n, 'interleaved': interleaved, 'policy': policy, 'decisions_per_s': decisions / elapsed, 'physics_ticks_per_s': 3 * decisions / elapsed,
            'slot_bytes': env.core.slot_bytes, 'gpu': torch.cuda.get_device_name(device)}


def cpu_run(config, skill, track, n, precision, seconds, objective):
    from drift_kernel.batch_env import BatchCornerEnv
    env = BatchCornerEnv(config, skill, n, track=track, objective=objective, require_exit=False, precision=precision, skill_inference='numpy')
    env.reset(seeds=range(59000, 59000 + n)); rng = np.random.default_rng(59000); decisions = 0; start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        actions = np.stack([rng.integers(0, 3, n), rng.integers(0, 2, n), rng.integers(0, 2, n), rng.integers(0, 2, n), rng.integers(0, 2, n)], axis=1)
        _, _, term, trunc = env.step(actions); decisions += n
        done = np.flatnonzero(term | trunc)
        for i in done: env.reset_env(int(i))
        if done.size: env.finish_reset(done)
    elapsed = time.perf_counter() - start
    return {'envs': n, 'precision': precision, 'decisions_per_s': decisions / elapsed, 'physics_ticks_per_s': 3 * decisions / elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cuda32', 'cpu64', 'cpu32'), default='cuda32')
    parser.add_argument('--envs', type=int, nargs='+', default=[1024, 4096, 16384])
    parser.add_argument('--interleaved', choices=('no', 'yes', 'both'), default='both')
    parser.add_argument('--policy', choices=('random', 'mlp'), default='random')
    parser.add_argument('--seconds', type=float, default=10.)
    parser.add_argument('--config', type=Path); parser.add_argument('--skill', type=Path); parser.add_argument('--track', type=Path)
    parser.add_argument('--objective', default='race'); parser.add_argument('--json', type=Path)
    args = parser.parse_args()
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
    results = []
    for n in args.envs:
        if args.backend == 'cuda32':
            for interleaved in ([False, True] if args.interleaved == 'both' else [args.interleaved == 'yes']):
                results.append(cuda_run(config, skill, track, n, interleaved, args.seconds, args.policy, args.objective)); print(json.dumps(results[-1]), flush=True)
        else:
            results.append(cpu_run(config, skill, track, n, 'float64' if args.backend == 'cpu64' else 'float32', args.seconds, args.objective))
            print(json.dumps(results[-1]), flush=True)
    if args.json: args.json.write_text(json.dumps({'backend': args.backend, 'vehicle': 'private config' if args.config else 'synthetic',
                                                    'track': track.name if track else 'canal_rectangle', 'results': results}, indent=1) + '\n')


if __name__ == '__main__':
    main()

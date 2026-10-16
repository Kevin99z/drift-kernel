"""Scripted diagnostic driver: demonstrates the course, not a learned policy."""
import argparse
import json
import math
from pathlib import Path

from .config import load_config, synthetic_config
from .env import DriftEnv
from .replay import frame, save_replay


def control(env):
    state, course, projection = env.state, env.course, env.projection
    speed = math.hypot(state['velocity']['x'], state['velocity']['z'])
    target = course.sample(projection.s + max(8, speed * .45))
    angle = math.atan2(target.x - state['position']['x'], target.z - state['position']['z'])
    error = math.atan2(math.sin(angle - state['heading']), math.cos(angle - state['heading']))
    steer = 0 if abs(error) < .025 else (1 if error > 0 else -1)
    future = [course.sample(projection.s + d).heading for d in (15, 30, 50, 80)]
    bend = max(abs(math.atan2(math.sin(a - projection.heading), math.cos(a - projection.heading))) for a in future)
    desired = 17 if bend > .5 else 28 if bend > .15 else 55
    brake = speed > desired + 2
    nitro = not brake and bend < .08 and abs(error) < .05 and speed > 25
    small = state['smallBoostReadyRemaining'] > 0 and not state['previousSmallBoost'] and not brake
    return [steer + 1, int(brake), 0, int(nitro), int(small)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path, default=Path('.local/runs/scripted-course'))
    args = parser.parse_args()
    config = load_config(args.config) if args.config else synthetic_config()
    env = DriftEnv(config, stage='full')
    _, info = env.reset(seed=0, options={'randomize': False})
    frames = [frame(env.state, info)]
    while True:
        action = control(env)
        _, _, terminated, truncated, info = env.step(action)
        frames.append(frame(env.state, info, action))
        if terminated or truncated:
            break
    summary = {'driver': 'scripted diagnostic, not PPO', **info}
    save_replay(args.output / 'replay.html', env.course, frames, summary,collider=env.config['collider'])
    print(json.dumps(summary, indent=2))
    env.close()


if __name__ == '__main__':
    main()

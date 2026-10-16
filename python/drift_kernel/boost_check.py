"""Replay private TS boost exercises against the authored course's real walls."""
import argparse
import copy
import json
from pathlib import Path

from .course import Course
from .native import Simulation
from .replay import frame, save_replay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('fixtures', type=Path, help='Ignored private python-interop.json from Drift Lab')
    parser.add_argument('--output', type=Path, default=Path('.local/runs/boost-check'))
    args = parser.parse_args()
    course = Course.canal_rectangle()
    results = []
    for fixture in json.loads(args.fixtures.read_text())['fixtures']:
        if fixture['name'] not in ('two delayed manual boosts', 'automatic first and manual second boost'):
            continue
        config = copy.deepcopy(fixture['config'])
        # A legal straight on the authored ring, with the same heading as TS.
        config['state'].update(position={'x': 150.0, 'z': -200.0}, heading=0.0, trackHeight=0.0)
        sim = Simulation(config, course.triangles, course.layers)
        frames = []
        escaped = False
        for i, action in enumerate(config['inputs']):
            state = sim.step(action)['state']
            if not course.contains(state['position']['x'], state['position']['z']):
                escaped = True
            if i % 3 == 0:
                frames.append(frame(state, {'elapsed_seconds': (i + 1) * config['dt']}, action))
        result = {'exercise': fixture['name'], 'driver': 'recorded digital input exercise, not PPO',
                  'small_boost_used': state['smallBoostUsed'], 'nitro_collected': state['nitroCollected'],
                  'escaped_track': escaped, 'passed': state['smallBoostUsed'] == 2 and not escaped}
        save_replay(args.output / ('manual.html' if fixture['name'].startswith('two') else 'automatic.html'), course, frames, result,collider=config['collider'])
        results.append(result)
    if len(results) != 2 or not all(r['passed'] for r in results):
        raise RuntimeError(f'Boost-on-course validation failed: {results}')
    (args.output / 'summary.json').write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()

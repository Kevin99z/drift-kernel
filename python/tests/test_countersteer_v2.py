import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drift_kernel import countersteer_v2 as v2
from drift_kernel.config import synthetic_config
from drift_kernel.env import configuration_hash
from drift_kernel.frozen_countersteer import FrozenCountersteer, native_fingerprint_v2, write_actor
from drift_kernel.native import Simulation


def manifest(config):
    return {'schema': 2, 'skill': 'orbit-countersteer-v2', 'native_fingerprint': native_fingerprint_v2(),
            'config_hash': configuration_hash({**config, 'dt': 1 / 60}), 'observations': list(v2.OBSERVATION_NAMES),
            'durations_ticks': list(v2.DURATIONS_TICKS), 'post_release_ticks': v2.NEUTRAL_TICKS, 'score_ticks': v2.SCORE_TICKS,
            'physics_hz': 60, 'activation': 'tanh', 'dtype': 'float32',
            'availability': {'slip_degrees': [8., 70.], 'speed_mps': [45., 95.], 'relative_yaw_degrees': [-90., 170.]}}


def arrays(seed=0):
    rng = np.random.default_rng(seed); widths = [len(v2.OBSERVATION_NAMES), 8, 8, len(v2.DURATIONS_TICKS)]
    return {**{f'w{i}': rng.normal(size=(widths[i + 1], widths[i])) for i in range(3)},
            **{f'b{i}': rng.normal(size=widths[i + 1]) for i in range(3)}}


class CountersteerV2Tests(unittest.TestCase):
    def test_schema2_skill_loads_with_its_own_protocol(self):
        config = synthetic_config(); config['parameters']['boostDuration'] = 3.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'skill'; write_actor(arrays(), path, manifest(config))
            skill = FrozenCountersteer.load(path, config)
            self.assertEqual((skill.version, skill.neutral_ticks, skill.max_hold_ticks, skill.requires_nitro), (2, 12, 60, False))
            sim = Simulation({**config, 'dt': 1 / 60}); state, turn = v2.controlled_state(sim.snapshot(), np.random.default_rng(1), config['parameters'])
            self.assertIn(skill.ticks(state, turn, config['parameters']), v2.DURATIONS_TICKS)
            data = json.loads((path / 'manifest.json').read_text()); data['score_ticks'] = 31
            (path / 'manifest.json').write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'schema'):FrozenCountersteer.load(path, config)

    def test_unstraightened_outcomes_pay_the_penalty(self):
        config = synthetic_config(); sim = Simulation({**config, 'dt': 1 / 60})
        state, turn = v2.controlled_state(sim.snapshot(), np.random.default_rng(3), config['parameters'])
        for row in v2.oracle(sim, state, turn):
            expected = row['speed_kmh'] if row['aligned'] else row['speed_kmh'] - v2.UNALIGNED_PENALTY_KMH - abs(row['slip_degrees'])
            self.assertAlmostEqual(row['score'], expected)


if __name__ == '__main__':
    unittest.main()

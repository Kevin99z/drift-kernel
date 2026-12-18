import unittest

import numpy as np

from drift_kernel import countersteer_v2 as v2
from drift_kernel.config import synthetic_config
from drift_kernel.native import Simulation

class CountersteerV2Tests(unittest.TestCase):
    def test_unstraightened_outcomes_pay_the_penalty(self):
        config = synthetic_config(); sim = Simulation({**config, 'dt': 1 / 60})
        state, turn = v2.controlled_state(sim.snapshot(), np.random.default_rng(3), config['parameters'])
        for row in v2.oracle(sim, state, turn):
            expected = row['speed_kmh'] if row['aligned'] else row['speed_kmh'] - v2.UNALIGNED_PENALTY_KMH - abs(row['slip_degrees'])
            self.assertAlmostEqual(row['score'], expected)


if __name__ == '__main__':
    unittest.main()

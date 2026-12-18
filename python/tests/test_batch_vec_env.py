import unittest

import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from drift_kernel.batch_vec_env import BatchCornerVecEnv
from drift_kernel.env import DriftEnv

from test_batch_env import fixture


class BatchCornerVecEnvTests(unittest.TestCase):
    def test_matches_dummy_vec_env_of_monitored_python_environments(self):
        config = fixture(); n = 3
        python = DummyVecEnv([lambda: Monitor(DriftEnv(config, legacy=True, stage='right_angle')) for _ in range(n)])
        batch = BatchCornerVecEnv(config, n, full_infos=True)
        for vec in (python, batch): vec.seed(77)
        self.assertEqual(python.reset().tobytes(), batch.reset().tobytes())
        rng = np.random.default_rng(4); episodes = 0
        for step in range(700):
            actions = np.stack([rng.integers(0, 3, n), rng.random(n) < .03, rng.random(n) < .5, rng.random(n) < .5, rng.random(n) < .5], 1)
            o1, r1, d1, i1 = python.step(actions); o2, r2, d2, i2 = batch.step(actions)
            self.assertEqual(o1.tobytes(), o2.tobytes()); self.assertEqual(r1.tobytes(), r2.tobytes()); self.assertTrue(np.array_equal(d1, d2))
            for a, b in zip(i1, i2):
                self.assertEqual(a['TimeLimit.truncated'], b['TimeLimit.truncated'])
                if 'terminal_observation' in a:
                    episodes += 1
                    self.assertEqual(a['terminal_observation'].tobytes(), b['terminal_observation'].tobytes())
                    self.assertEqual((a['episode']['r'], a['episode']['l']), (b['episode']['r'], b['episode']['l']))
                    for key in ('is_success', 'reason', 'elapsed_seconds', 'collisions'):
                        self.assertEqual(a[key], b[key], key)
        self.assertGreater(episodes, 0)
        self.assertEqual(batch.env_is_wrapped(Monitor), [True] * n)


if __name__ == '__main__':
    unittest.main()

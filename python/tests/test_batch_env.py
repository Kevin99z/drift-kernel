import unittest

import numpy as np

from drift_kernel.batch_env import BatchCornerEnv
from drift_kernel.config import synthetic_config


def fixture():
    config = synthetic_config(); config['parameters'].update(kartId=700723, boostDuration=3., driftReturnProtect=0)
    config['metadata'] = {'kart': 'orbit', 'source': 'authored synthetic fixture'}
    return config


class BatchCornerEnvTests(unittest.TestCase):
    def actions(self, rng, n):
        return np.stack([rng.integers(0, 3, n), rng.random(n) < .03, rng.random(n) < .5, rng.random(n) < .5, rng.random(n) < .5], axis=1).astype(np.int64)

    def test_double_batch_matches_python_environment_bit_for_bit(self):
        from drift_kernel.env import DriftEnv
        config = fixture()
        n = 3
        for preset in ("gather", "dense_wall"):
            envs = [DriftEnv(config, legacy=True, stage="right_angle", reward_preset=preset) for _ in range(n)]
            batch = BatchCornerEnv(config, n, reward_preset=preset)
            for i, env in enumerate(envs):
                env.reset(seed=900 + i)
                batch.reset_env(i, 900 + i)
            batch.finish_reset(range(n))
            rng = np.random.default_rng(3)
            for _ in range(150):
                actions = self.actions(rng, n)
                obs, reward, term, trunc = batch.step(actions)
                resets = []
                for i, env in enumerate(envs):
                    o, r, te, tr, info = env.step(actions[i])
                    self.assertEqual(o.tobytes(), obs[i].tobytes())
                    self.assertEqual(float(r).hex(), float(reward[i]).hex())
                    self.assertEqual((te, tr), (bool(term[i]), bool(trunc[i])))
                    self.assertEqual(env.state, batch.state(i))
                    self.assertEqual(info['reason'], batch.info(i)['reason'])
                    if te or tr:
                        env.reset()
                        batch.reset_env(i)
                        resets.append(i)
                if resets:
                    batch.finish_reset(resets)

    def test_float_batch_runs_and_stays_finite(self):
        config = fixture(); n = 4
        batch = BatchCornerEnv(config, n, precision='float32')
        obs, infos = batch.reset(seeds=range(n))
        self.assertEqual(obs.shape, (n, 95)); self.assertEqual(len(infos), n)
        rng = np.random.default_rng(1)
        for _ in range(60):
            obs, reward, term, trunc = batch.step(self.actions(rng, n))
            self.assertTrue(np.all(np.isfinite(obs)) and np.all(np.isfinite(reward)))
            done = np.flatnonzero(term | trunc)
            for i in done: batch.reset_env(int(i))
            if done.size: batch.finish_reset(done)

    def test_stepping_a_finished_environment_is_rejected(self):
        config = fixture()
        batch = BatchCornerEnv(config, 1)
        with self.assertRaises(RuntimeError):
            batch.step(np.array([[1, 0, 0, 0, 0]]))


if __name__ == '__main__':
    unittest.main()

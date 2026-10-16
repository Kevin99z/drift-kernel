import unittest

import numpy as np

from drift_kernel.batch_env import BatchCornerEnv
from drift_kernel.config import synthetic_config
from drift_kernel.corner_env import FrozenCornerEnv
from drift_kernel.env import configuration_hash
from drift_kernel.frozen_countersteer import FrozenCountersteer


def fixture():
    config = synthetic_config(); config['parameters'].update(kartId=700723, boostDuration=3., driftReturnProtect=0)
    config['metadata'] = {'kart': 'orbit', 'source': 'authored synthetic fixture'}
    rng = np.random.default_rng(5)
    arrays = {'w0': rng.normal(0, 1, (8, 7)).astype(np.float32), 'b0': np.zeros(8, np.float32),
              'w1': rng.normal(0, .5, (8, 8)).astype(np.float32), 'b1': np.zeros(8, np.float32),
              'w2': rng.normal(0, 1, (90, 8)).astype(np.float32), 'b2': np.zeros(90, np.float32)}
    skill = FrozenCountersteer({'actor_sha256': 'fixture', 'config_hash': configuration_hash({**config, 'dt': 1 / 60})}, arrays)
    return config, skill


class BatchCornerEnvTests(unittest.TestCase):
    def actions(self, rng, n):
        return np.stack([rng.integers(0, 3, n), rng.random(n) < .03, rng.random(n) < .5, rng.random(n) < .5, rng.random(n) < .5], axis=1).astype(np.int64)

    def test_double_batch_matches_python_environment_bit_for_bit(self):
        config, skill = fixture(); n = 3
        for objective, preset in (('race', 'gather'), ('countersteer_exit', 'dense_wall')):
            envs = [FrozenCornerEnv(config, skill, reward_preset=preset, objective=objective, milestones=True, shaping_weight=.5) for _ in range(n)]
            batch = BatchCornerEnv(config, skill, n, reward_preset=preset, objective=objective, milestones=True, shaping_weight=.5)
            for i, env in enumerate(envs):
                env.reset(seed=900 + i); batch.reset_env(i, 900 + i)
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
                    batch_info = batch.info(i)
                    for key in ('reason', 'is_success', 'elapsed_seconds', 'progress_metres', 'reward_totals', 'equivalent_seconds',
                                'countersteer_calls', 'collisions', 'transition_stage', 'milestones_paid'):
                        self.assertEqual(info[key], batch_info[key], key)
                    self.assertEqual(env.state, batch.state(i))
                    if te or tr:
                        env.reset(); batch.reset_env(i); resets.append(i)
                if resets:
                    batch.finish_reset(resets)

    def test_float_batch_runs_and_stays_finite(self):
        config, skill = fixture(); n = 4
        batch = BatchCornerEnv(config, skill, n, precision='float32', skill_inference='numpy')
        obs, infos = batch.reset(seeds=range(n))
        self.assertEqual(obs.shape, (n, 101)); self.assertEqual(len(infos), n)
        rng = np.random.default_rng(1)
        for _ in range(60):
            obs, reward, term, trunc = batch.step(self.actions(rng, n))
            self.assertTrue(np.all(np.isfinite(obs)) and np.all(np.isfinite(reward)))
            done = np.flatnonzero(term | trunc)
            for i in done: batch.reset_env(int(i))
            if done.size: batch.finish_reset(done)

    def test_stepping_a_finished_environment_is_rejected(self):
        config, skill = fixture()
        batch = BatchCornerEnv(config, skill, 1)
        with self.assertRaises(RuntimeError):
            batch.step(np.array([[1, 0, 0, 0, 0]]))


if __name__ == '__main__':
    unittest.main()

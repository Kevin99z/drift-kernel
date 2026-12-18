import unittest
import numpy as np
from drift_kernel.env import DriftEnv, ProgressLedger
from drift_kernel.config import synthetic_config

class EnvironmentTests(unittest.TestCase):
    def test_progress_credit_cannot_be_farmed_by_reversing(self):
        ledger = ProgressLedger()
        self.assertEqual(ledger.advance(10), 10)
        self.assertEqual(ledger.advance(-10), 0)
        self.assertEqual(ledger.advance(10), 0)
        self.assertEqual(ledger.advance(2), 2)

    def test_racing_and_corner_batch_snapshots_are_distinct(self):
        config = synthetic_config()
        racing = DriftEnv(config, stage="right_angle")
        corner = DriftEnv(config, stage="right_angle", legacy=True)
        for env in (racing, corner):
            self.addCleanup(env.close)
            env.reset(seed=42)
            env.step(np.array([1, 0, 0, 0, 0]))
        self.assertIn("motionSamples", racing.state)
        self.assertNotIn("motionSamples", corner.state)
        for env, other in ((racing, corner), (corner, racing)):
            with self.assertRaisesRegex(ValueError, "Snapshot physics"):
                env.restore(other.snapshot())

    def test_reset_and_input_space_are_deterministic(self):
        env = DriftEnv(synthetic_config(), stage='straight')
        a, _ = env.reset(seed=42)
        b, _ = env.reset(seed=42)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(env.observation_space.contains(a))
        np.testing.assert_array_equal(env.action_space.nvec, [3, 2, 2, 2, 2])
        env.close()

    def test_time_limit_is_truncation_and_one_decision_is_three_physics_steps(self):
        env = DriftEnv(synthetic_config(), stage='full', max_seconds=.1)
        env.reset(seed=1)
        _, _, terminated, truncated, info = env.step(np.array([1, 0, 0, 0, 0]))
        self.assertFalse(terminated or truncated)
        self.assertEqual(info['physics_steps'], 3)
        _, _, terminated, truncated, info = env.step(np.array([1, 0, 0, 0, 0]))
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertAlmostEqual(info['elapsed_seconds'], .1)
        with self.assertRaises(RuntimeError):
            env.step(np.array([1, 0, 0, 0, 0]))
        env.close()

    def test_invalid_actions_do_not_advance_simulation(self):
        env = DriftEnv(synthetic_config(), stage='full')
        env.reset(seed=0)
        before = env.snapshot()
        with self.assertRaises(ValueError):
            env.step([.5, 0, 0, 0, 0])
        self.assertEqual(env.snapshot(), before)
        env.close()

    def test_stage_changes_apply_only_on_reset(self):
        env = DriftEnv(synthetic_config(), stage='straight')
        env.reset(seed=3)
        env.set_stage('full')
        self.assertEqual(env.stage, 'straight')
        env.reset(seed=3)
        self.assertEqual(env.stage, 'full')
        env.close()

    def test_snapshot_restores_physics_and_reward_ledger(self):
        env = DriftEnv(synthetic_config(), stage='full')
        env.reset(seed=4)
        for _ in range(10):
            env.step([1, 0, 0, 0, 0])
        saved = env.snapshot()
        first = env.step([2, 0, 1, 0, 0])
        env.restore(saved)
        second = env.step([2, 0, 1, 0, 0])
        np.testing.assert_array_equal(first[0], second[0])
        self.assertEqual(first[1:], second[1:])
        env.close()

if __name__ == '__main__':
    unittest.main()

class ActionWiringTests(unittest.TestCase):
    def test_full_stage_routes_nitro_and_small_boost_button_edges(self):
        env = DriftEnv(synthetic_config(), stage='full')
        env.reset(seed=0)
        state = env.sim.snapshot()
        state.update(nitroStock=2, startBoostRemaining=0, smallBoostReadyRemaining=.8)
        env.sim.restore(state)
        env.state = env.sim.snapshot()
        env.step([1, 0, 0, 1, 1])
        self.assertEqual(env.state['nitroUsed'], 1)
        self.assertEqual(env.state['smallBoostUsed'], 1)
        env.step([1, 0, 0, 1, 1])
        self.assertEqual(env.state['smallBoostUsed'], 1)
        env.step([1, 0, 0, 0, 0])
        state = env.sim.snapshot()
        state['smallBoostReadyRemaining'] = .8
        env.sim.restore(state)
        env.state = env.sim.snapshot()
        env.step([1, 0, 0, 1, 1])
        self.assertEqual(env.state['smallBoostUsed'], 2)
        env.step([1, 1, 0, 1, 1])
        self.assertEqual(env.state['boostRemaining'], 0)
        self.assertEqual(env.state['smallBoostRemaining'], 0)
        env.close()

class EnvironmentRegressionTests(unittest.TestCase):
    def test_outer_corner_start_keeps_the_same_fraction_of_calibrated_lane(self):
        env=DriftEnv(synthetic_config(),stage='right_angle');self.addCleanup(env.close)
        env.reset(seed=0,options={'randomize':False,'corner_index':0})
        self.assertAlmostEqual(env.projection.lateral,.4*env.course.half_width)

    def test_calibrated_lane_uses_its_actual_walls_and_rejects_old_course_snapshots(self):
        import math
        from drift_kernel.course import Course
        env=DriftEnv(synthetic_config(),stage='full')
        old=DriftEnv(synthetic_config(),course=Course.canal_rectangle(width=20.),stage='full')
        self.addCleanup(env.close);self.addCleanup(old.close)
        env.reset(seed=0);old.reset(seed=0)
        with self.assertRaises(ValueError):env.restore(old.snapshot())
        saved=env.snapshot()
        saved['state'].update(position={'x':166.,'z':0.},velocity={'x':30.,'z':0.},
            heading=math.pi/2,startBoostRemaining=0.,boostRemaining=0.)
        saved['state'].pop('groundContact',None)
        saved['projection']=vars(env.course.project(166.,0.));env.restore(saved)
        for _ in range(20):
            _,_,term,trunc,info=env.step([1,0,0,0,0])
            self.assertFalse(term or trunc,info)
            self.assertLess(env.state['position']['x'],168.)

    def test_both_sharp_inside_lines_remain_legal(self):
        for x, z, vx, vz, heading in ((143.05, 243., -10., 10., -np.pi/4),
                                     (-143.05, -243., 10., -10., 3*np.pi/4)):
            env = DriftEnv(synthetic_config(), stage='full')
            env.reset(seed=0)
            saved = env.snapshot()
            saved['state'].update(position={'x': x, 'z': z}, velocity={'x': vx, 'z': vz},
                                  heading=heading, startBoostRemaining=0.)
            saved['state'].pop('groundContact', None)
            saved['projection'] = vars(env.course.project(x, z))
            env.restore(saved)
            _, _, terminated, _, info = env.step([1, 0, 0, 0, 0])
            self.assertFalse(terminated, info)
            self.assertNotEqual(info['reason'], 'invalid_route_jump')
            env.close()

    def test_snapshot_rejects_different_decision_cadence(self):
        source = DriftEnv(synthetic_config(), decision_hz=20)
        target = DriftEnv(synthetic_config(), decision_hz=30)
        source.reset(seed=0)
        target.reset(seed=0)
        with self.assertRaises(ValueError):
            target.restore(source.snapshot())
        source.close()
        target.close()

    def test_failed_restore_preserves_environment_state(self):
        env = DriftEnv(synthetic_config())
        env.reset(seed=0)
        saved = env.snapshot()
        env.step([1, 0, 0, 0, 0])
        before = env.snapshot()
        saved['rng'] = {'invalid': 'rng'}
        with self.assertRaises((ValueError, TypeError)):
            env.restore(saved)
        self.assertEqual(env.snapshot(), before)
        env.close()

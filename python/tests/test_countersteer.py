import math
import unittest
import numpy as np
from drift_kernel.config import synthetic_config


class CountersteerTests(unittest.TestCase):
    def make_env(self):
        from drift_kernel.countersteer import CountersteerEnv
        config=synthetic_config();config['parameters']['boostDuration']=3.
        config['parameters']['driftReturnProtect']=0
        env=CountersteerEnv(config,record=True);self.addCleanup(env.close)
        return env

    def test_duration_runs_real_countersteer_then_releases_both_keys(self):
        env=self.make_env()
        env.reset(seed=42,options={'angle_degrees':25.,'angular_velocity_degrees':0.,'speed':30.,'turn':-1})
        _,_,terminated,truncated,info=env.step(8)
        self.assertTrue(terminated);self.assertFalse(truncated)
        self.assertEqual(info['hold_ticks'],9)
        self.assertEqual(info['post_release_ticks'],30)
        self.assertTrue(info['nitro_active_all'])
        self.assertGreater(info['native_return_ticks'],0)
        self.assertTrue(all(f['steer']==1 and f['drift'] for f in env.frames[1:10]))
        self.assertTrue(all(f['steer']==0 and not f['drift'] for f in env.frames[10:]))
        if info['is_aligned']:
            self.assertEqual(env.state['phase'],'grip')
            self.assertLessEqual(abs(info['final_slip_degrees']),3.)
            self.assertLessEqual(abs(info['final_yaw_degrees']),10.)
            self.assertGreaterEqual(info['stable_ticks'],6)

    def test_same_state_and_duration_are_deterministic_and_mirror_consistent(self):
        env=self.make_env();options={'turn':-1,'angle_degrees':25.,'angular_velocity_degrees':20.,'speed':30.}
        initial,_=env.reset(seed=2,options=options);out=env.step(8);frames=env.frames.copy()
        again,_=env.reset(seed=2,options=options);actual=env.step(8)
        np.testing.assert_array_equal(initial,again)
        self.assertEqual(actual[1:],out[1:]);self.assertEqual(env.frames,frames)
        mirrored,_=env.reset(seed=2,options={**options,'turn':1})
        np.testing.assert_allclose(initial,mirrored,atol=1e-7)
        other=env.step(8)
        self.assertAlmostEqual(other[1],out[1],places=9)
        self.assertAlmostEqual(other[4]['finish_speed_kmh'],out[4]['finish_speed_kmh'],places=9)

    def test_invalid_actions_do_not_advance_physics_and_episode_requires_reset(self):
        env=self.make_env();env.reset(seed=1);before=env.state.copy()
        for action in (-1,90,1.5,True,float('nan')):
            with self.assertRaises(ValueError):env.step(action)
            self.assertEqual(env.state,before)
        env.step(0)
        with self.assertRaises(RuntimeError):env.step(0)

    def test_initial_state_validation_and_orbit_requirement(self):
        from drift_kernel.countersteer import require_orbit
        with self.assertRaises(ValueError):require_orbit(synthetic_config())
        env=self.make_env()
        for options in ({'angle_degrees':0.},{'speed':0.},{'turn':0},{'angular_velocity_degrees':float('nan')},{'nitro_seconds':-1.}):
            with self.assertRaises(ValueError):env.reset(seed=0,options=options)

    def test_speed_is_the_only_graded_objective_and_minimum_duration_is_one_tick(self):
        env=self.make_env();seen_unaligned=False
        options={'angle_degrees':8.,'angular_velocity_degrees':-30.,'speed':30.,'turn':-1}
        for action in range(30):
            env.reset(seed=0,options=options)
            _,reward,_,_,info=env.step(action)
            self.assertEqual(info['hold_ticks'],action+1)
            self.assertEqual(len(env.frames),action+1+30+1)
            self.assertTrue(info['is_success'])
            self.assertAlmostEqual(reward,info['finish_speed_kmh']/36.)
            if not info['is_aligned']:seen_unaligned=True;self.assertGreater(reward,0.)
        self.assertTrue(seen_unaligned)

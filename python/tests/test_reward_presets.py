import math
import unittest

from drift_kernel.config import synthetic_config
from drift_kernel.course import Course
from drift_kernel.env import DriftEnv


class RewardPresetTests(unittest.TestCase):
    def test_dense_line_feedback_does_not_require_successful_drag_drift(self):
        from drift_kernel.rewards import exploration_bonuses
        c = Course.canal_rectangle()
        s = {'position': {'x': 145., 'z': 240.}, 'velocity': {'x': 0., 'z': 30.},
             'heading': 0., 'grounded': True, 'phase': 'grip', 'driftTime': 0., 'forceSlip': False}
        p = c.project(145., 240.)
        self.assertEqual(exploration_bonuses('gather', c, p, s, 1., 1., .5, 10., False, .12), (0., 0.))
        line, drift = exploration_bonuses('dense', c, p, s, 1., 1., .5, 10., False, .12)
        self.assertAlmostEqual(line, .025)
        self.assertEqual(drift, 0.)
        s['position'] = {'x': 155., 'z': 240.}
        self.assertEqual(exploration_bonuses('dense', c, c.project(155.,240.), s, 1., 1., .5, 10., False, .12)[0], 0.)

    def test_real_drift_gets_a_gradient_before_the_strict_target_is_met(self):
        from drift_kernel.rewards import exploration_bonuses
        c = Course.canal_rectangle()
        s = {'position': {'x': 145., 'z': 240.}, 'velocity': {'x': 0., 'z': 30.},
             'heading': -math.radians(40), 'grounded': True, 'phase': 'held', 'driftTime': .2, 'forceSlip': False}
        p = c.project(145.,240.)
        held = exploration_bonuses('dense',c,p,s,1.,1.,.5,10.,False,.12)[1]
        self.assertGreater(held, 0.)
        s.update(phase='released',forceSlip=True,driftTime=1.)
        released = exploration_bonuses('dense',c,p,s,1.,1.,.5,10.,False,.12)[1]
        self.assertGreater(released, held)
        s['heading'] = -math.radians(9)
        small = exploration_bonuses('dense',c,p,s,1.,1.,.5,10.,False,.12)[1]
        self.assertGreater(small, released)
        s['heading'] = 0.
        self.assertEqual(exploration_bonuses('dense',c,p,s,1.,1.,.5,10.,False,.12)[1],0.)
        for credit,moved in ((0.,1.),(1.,0.),(-1.,1.)):
            self.assertEqual(exploration_bonuses('dense',c,p,s,credit,moved,.5,10.,False,.12),(0.,0.))

    def test_wall_proximity_cost_uses_rotated_original_box_and_elapsed_time(self):
        from drift_kernel.rewards import wall_proximity_cost
        c=Course.canal_rectangle();cfg=synthetic_config()
        s={'position':{'x':159.,'z':0.},'heading':0.,'grounded':True}
        self.assertEqual(wall_proximity_cost('dense',c,s,cfg['collider'],.1),0.)
        self.assertAlmostEqual(wall_proximity_cost('dense_wall',c,s,cfg['collider'],.1),-1/15)
        s['heading']=math.pi/2
        self.assertAlmostEqual(wall_proximity_cost('dense_wall',c,s,cfg['collider'],.1),-.2)
        s['position']['x']=150.
        self.assertEqual(wall_proximity_cost('dense_wall',c,s,cfg['collider'],.1),0.)

    def test_reward_preset_is_validated_and_part_of_snapshot_identity(self):
        with self.assertRaises(ValueError):
            DriftEnv(synthetic_config(),reward_preset='unknown')
        base=DriftEnv(synthetic_config(),reward_preset='gather');dense=DriftEnv(synthetic_config(),reward_preset='dense')
        self.addCleanup(base.close);self.addCleanup(dense.close)
        base.reset(seed=1);dense.reset(seed=1)
        with self.assertRaises(ValueError):dense.restore(base.snapshot())
        self.assertEqual(base.observation_names,dense.observation_names)

    def test_native_dense_reward_and_accounting_are_visible(self):
        env=DriftEnv(synthetic_config(),stage='full',reward_preset='dense');self.addCleanup(env.close)
        env.reset(seed=0);saved=env.snapshot()
        saved['state'].update(position={'x':145.,'z':240.},velocity={'x':0.,'z':30.},heading=0.,startBoostRemaining=0.)
        saved['state'].pop('groundContact',None);saved['projection']=vars(env.course.project(145.,240.))
        env.restore(saved)
        _,reward,term,_,info=env.step([1,0,0,0,0])
        self.assertFalse(term)
        self.assertGreater(info['reward_components']['racing_line'],0.)
        self.assertEqual(info['reward_components']['corner_drift'],0.)
        self.assertAlmostEqual(sum(info['reward_components'].values()),reward)
        self.assertEqual(info['reward_preset'],'dense')


class DriftInputSemanticsTests(unittest.TestCase):
    def test_native_ahead_phase_does_not_award_mature_control_with_drift_held(self):
        env=DriftEnv(synthetic_config(),stage='right_angle',reward_preset='dense')
        self.addCleanup(env.close);env.reset(seed=0)
        saved=env.snapshot()
        saved['state'].update(position={'x':145.,'z':220.},heading=-math.radians(5),
            velocity={'x':0.,'z':35.},nitroStock=0.,startBoostRemaining=0.)
        saved['state'].pop('groundContact',None)
        saved['projection']=vars(env.course.project(145.,220.));env.restore(saved)
        actions=[[0,0,1,0,0]]*2+[[0,0,0,0,0]]+[[0,0,1,0,0]]*7
        for action in actions:_,_,_,_,info=env.step(action)
        self.assertEqual(env.state['phase'],'released')
        self.assertTrue(env.state['ahead']);self.assertTrue(env.state['forceSlip'])
        self.assertGreater(env.state['driftTime'],.43)
        self.assertEqual(info['reward_components']['drift_control'],0.)

    def test_hold_cost_starts_only_after_native_protection_and_does_not_ban_repress(self):
        from drift_kernel.rewards import drift_hold_cost
        course=Course.canal_rectangle();p=course.project(145.,240.)
        s={'phase':'held','grounded':True,'driftTime':.2}
        self.assertEqual(drift_hold_cost('dense',course,p,s,True,.5,.1),0.)
        s['driftTime']=1.
        self.assertAlmostEqual(drift_hold_cost('dense',course,p,s,True,.5,.1),-.05)
        self.assertEqual(drift_hold_cost('dense',course,p,s,False,.5,.1),0.)
        self.assertEqual(drift_hold_cost('gather',course,p,s,True,.5,.1),0.)

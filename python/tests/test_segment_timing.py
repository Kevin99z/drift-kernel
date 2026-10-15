import math
import unittest
from drift_kernel.env import DriftEnv
from drift_kernel.config import synthetic_config


class SegmentTimingTests(unittest.TestCase):
    def test_randomized_starts_share_a_fixed_finish_180m_after_the_corner(self):
        env=DriftEnv(synthetic_config(),stage='right_angle');self.addCleanup(env.close)
        for index in (0,1):
            _,info=env.reset(seed=42,options={'randomize':False,'corner_index':index})
            self.assertAlmostEqual(env.segment_goal,250.)
            corner_s=env.course.right_angle_corners[index][0]
            endpoint=env.course.sample(env.start_s+env.segment_goal)
            target=env.course.sample(corner_s+180.)
            self.assertAlmostEqual(endpoint.x,target.x);self.assertAlmostEqual(endpoint.z,target.z)
        for seed in range(10):
            _,info=env.reset(seed=seed)
            index=info['target_corner_index']
            endpoint=env.course.sample(env.start_s+env.segment_goal)
            target=env.course.sample(env.course.right_angle_corners[index][0]+180.)
            self.assertAlmostEqual(endpoint.x,target.x);self.assertAlmostEqual(endpoint.z,target.z)
            self.assertGreaterEqual(env.segment_goal,235.)
            self.assertLessEqual(env.segment_goal,250.)

    def test_finish_uses_interpolated_crossing_time_and_saves_it_in_snapshots(self):
        env=DriftEnv(synthetic_config(),stage='right_angle');self.addCleanup(env.close)
        env.reset(seed=0,options={'randomize':False})
        finish=env.course.sample(env.start_s+env.segment_goal)
        before=env.course.sample(env.start_s+env.segment_goal-.1)
        saved=env.snapshot()
        saved['state'].update(position={'x':before.x,'z':before.z},heading=finish.heading,
            velocity={'x':math.sin(finish.heading)*30,'z':math.cos(finish.heading)*30},nitroStock=0.,startBoostRemaining=0.)
        saved['state'].pop('groundContact',None)
        saved['projection']=vars(env.course.project(before.x,before.z))
        saved['ledger']={'position':env.segment_goal-.1,'high_water':env.segment_goal-.1}
        env.restore(saved)
        _,_,terminated,_,info=env.step([1,0,0,0,0])
        self.assertTrue(terminated,info)
        self.assertGreater(info['segment_seconds'],0.)
        self.assertLess(info['segment_seconds'],1/60)
        self.assertGreater(info['finish_speed_kmh'],100.)
        checkpoint=env.snapshot();env.reset(seed=4);env.restore(checkpoint)
        self.assertEqual(env._info()['segment_seconds'],info['segment_seconds'])

    def test_fixed_finish_cannot_be_replaced_by_a_jump_in_progress_bookkeeping(self):
        env=DriftEnv(synthetic_config(),stage='right_angle');self.addCleanup(env.close)
        env.reset(seed=0,options={'randomize':False});saved=env.snapshot()
        saved['ledger']={'position':env.segment_goal+1,'high_water':env.segment_goal+1}
        env.restore(saved)
        _,_,term,_,info=env.step([1,0,0,0,0])
        self.assertFalse(term)
        self.assertIsNone(info['segment_seconds'])

    def test_crossing_the_parallel_straight_is_not_crossing_the_finish_gate(self):
        env=DriftEnv(synthetic_config(),stage='right_angle');self.addCleanup(env.close)
        env.reset(seed=0,options={'randomize':False,'corner_index':0})
        finish=env.course.sample(env.start_s+env.segment_goal)
        saved=env.snapshot()
        saved['state'].update(position={'x':finish.x+.1,'z':-250.},heading=-math.pi/2,
                              velocity={'x':-30.,'z':0.},nitroStock=0.,startBoostRemaining=0.)
        saved['state'].pop('groundContact',None)
        saved['projection']=vars(env.course.project(finish.x+.1,-250.))
        saved['ledger']={'position':env.segment_goal+1,'high_water':env.segment_goal+1}
        env.restore(saved)
        _,_,term,_,info=env.step([1,0,0,0,0])
        self.assertFalse(term)
        self.assertIsNone(info['segment_seconds'])

import math
import unittest
from drift_kernel.course import Course
from drift_kernel.config import synthetic_config


class StudyMetricTests(unittest.TestCase):
    def test_three_physical_ticks_match_one_training_decision(self):
        import numpy as np
        from drift_kernel.env import DriftEnv
        config=synthetic_config()
        training=DriftEnv(config,stage='right_angle',reward_preset='dense_wall')
        measured=DriftEnv(config,stage='right_angle',decision_hz=60,reward_preset='dense_wall')
        self.addCleanup(training.close);self.addCleanup(measured.close)
        for seed in (42,43):
            expected,_=training.reset(seed=seed)
            actual,_=measured.reset(seed=seed)
            np.testing.assert_array_equal(actual,expected)
            actions=([[0,0,1,1,0]]*5 + [[0,0,0,1,1]]*12 + [[2,0,0,1,1]]*10 +
                     [[1,0,0,1,1]]*10 + [[1,1,0,0,0]]*4)*3
            for action in actions:
                expected,reward,term,trunc,info=training.step(action)
                measured_reward=0.
                for _ in range(3):
                    actual,part,actual_term,actual_trunc,actual_info=measured.step(action)
                    measured_reward+=part
                    if actual_term or actual_trunc:break
                np.testing.assert_array_equal(actual,expected)
                self.assertAlmostEqual(measured_reward,reward,places=12)
                self.assertEqual((actual_term,actual_trunc),(term,trunc))
                self.assertEqual(actual_info['reason'],info['reason'])
                self.assertEqual(actual_info['segment_seconds'],info['segment_seconds'])
                self.assertEqual(measured.state,training.state)
                if term or trunc:break

    def test_failed_early_episode_cannot_look_like_a_fast_completion(self):
        from drift_kernel.study import aggregate_trials
        report=aggregate_trials([{'is_success':True,'segment_seconds':5.,'elapsed_seconds':5.01,'finish_speed_kmh':200.},
                                 {'is_success':False,'segment_seconds':None,'elapsed_seconds':1.,'finish_speed_kmh':None}],20.)
        self.assertEqual(report['completion_rate'],.5)
        self.assertEqual(report['mean_capped_seconds'],12.5)
        self.assertEqual(report['mean_success_seconds'],5.)
        self.assertEqual(report['mean_finish_speed_kmh'],200.)

    def test_input_metrics_distinguish_initiation_held_and_released_control(self):
        from drift_kernel.study import measure_state
        c=Course.canal_rectangle();p=c.project(145.,240.);params=synthetic_config()['parameters']
        s={'position':{'x':145.,'z':240.},'velocity':{'x':0.,'z':30.},'heading':-math.radians(9),
           'grounded':True,'driftTime':1.,'triggerType':1,'phase':'held','forceSlip':False}
        held=measure_state(c,p,s,s,[0,0,1,0,0],params,synthetic_config()['collider'],.1)
        self.assertEqual(held['held_after_protection_seconds'],.1)
        self.assertEqual(held['drag_drift_seconds'],0.)
        old=s.copy();s.update(phase='released',forceSlip=True)
        released=measure_state(c,p,old,s,[0,0,0,0,0],params,synthetic_config()['collider'],.1)
        self.assertEqual(released['drag_drift_seconds'],.1)
        self.assertEqual(released['small_angle_drag_seconds'],.1)
        old=s.copy();old['phase']='grip';s.update(phase='trigger',forceSlip=False,driftTime=.1)
        entry=measure_state(c,p,old,s,[0,0,1,0,0],params,synthetic_config()['collider'],.1)
        self.assertEqual(entry['initiation_events'],1)
        self.assertEqual(entry['held_after_protection_seconds'],0.)


class StudySamplingTests(unittest.TestCase):
    def test_temperature_one_preserves_native_ppo_stochastic_actions(self):
        import numpy as np
        import torch
        from stable_baselines3 import PPO
        from drift_kernel.env import DriftEnv
        from drift_kernel.study import choose_action
        env=DriftEnv(synthetic_config());self.addCleanup(env.close)
        model=PPO('MlpPolicy',env,n_steps=8,batch_size=8,seed=3,device='cpu')
        obs,_=env.reset(seed=1)
        torch.manual_seed(12)
        expected=np.array([model.predict(obs,deterministic=False)[0] for _ in range(16)])
        torch.manual_seed(12)
        actual=np.array([choose_action(model,obs,False,1.) for _ in range(16)])
        np.testing.assert_array_equal(actual,expected)
        for invalid in (0.,-1.,float('inf'),float('nan')):
            with self.assertRaises(ValueError):choose_action(model,obs,False,invalid)

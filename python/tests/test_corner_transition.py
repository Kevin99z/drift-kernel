import unittest

import numpy as np

from test_corner_skill import fixture


class CornerTransitionTests(unittest.TestCase):
    def make_env(self,**kwargs):
        from drift_kernel.corner_env import FrozenCornerEnv
        config,skill=fixture();env=FrozenCornerEnv(config,skill,**kwargs);self.addCleanup(env.close)
        env.reset(seed=0,options={'randomize':False});return env

    def test_milestones_are_disabled_by_default_and_pay_once(self):
        from drift_kernel.corner_env import MILESTONES
        plain=self.make_env();shaped=self.make_env(milestones=True)
        self.assertEqual(plain._milestone('apex_drag'),0.)
        self.assertEqual(shaped._milestone('apex_drag'),MILESTONES['apex_drag'])
        self.assertEqual(shaped._milestone('apex_drag'),0.)
        self.assertEqual(shaped.milestone_reward,MILESTONES['apex_drag'])
        self.assertNotEqual(plain.fingerprint,shaped.fingerprint)

    def test_milestones_never_change_physics_or_unshaped_rewards(self):
        plain=self.make_env();shaped=self.make_env(milestones=True)
        for i in range(60):
            action=[0 if 10<=i<20 else 1,0,int(10<=i<14),1,0]
            paid=shaped.milestone_reward
            a=plain.step(action);b=shaped.step(action)
            np.testing.assert_array_equal(a[0],b[0]);self.assertEqual(plain.state,shaped.state)
            self.assertAlmostEqual(a[1],b[1]-(shaped.milestone_reward-paid),places=9)
            if a[2] or a[3]:break
        self.assertEqual(plain.milestone_reward,0.)

    def test_transition_stage_reports_the_furthest_reached_link(self):
        env=self.make_env()
        self.assertEqual(env.transition_stage(False),'no_zone_drift')
        env.zone_drift_seen=True;self.assertEqual(env.transition_stage(False),'no_apex_drag')
        env.drag_seen_ever=True;self.assertEqual(env.transition_stage(False),'never_available')
        env.window_ticks=1;self.assertEqual(env.transition_stage(False),'available_not_called')
        env.controller.calls=1;self.assertEqual(env.transition_stage(False),'called_not_qualified')
        env.qualified_exits=1;self.assertEqual(env.transition_stage(False),'qualified_not_finished')
        self.assertEqual(env.transition_stage(True),'complete')

    def test_snapshot_round_trips_and_rejects_forged_milestones(self):
        env=self.make_env(milestones=True);env._milestone('zone_drift');env.window_ticks=3;env.zone_drift_seen=True
        saved=env.snapshot()
        env._milestone('window');env.window_ticks=9
        env.restore(saved)
        self.assertEqual((env.milestones_paid,env.window_ticks,env.zone_drift_seen),(['zone_drift'],3,True))
        forged=env.snapshot();forged['milestone_reward']+=50
        with self.assertRaises(ValueError):env.restore(forged)
        forged=env.snapshot();forged['milestones_paid']=['zone_drift','zone_drift']
        with self.assertRaises(ValueError):env.restore(forged)
        plain=self.make_env();paid=plain.snapshot();paid['milestones_paid']=['window'];paid['milestone_reward']=2.
        paid['fingerprint']=plain.fingerprint
        with self.assertRaises(ValueError):plain.restore(paid)

    def test_teacher_warmstart_records_scripted_provenance(self):
        from stable_baselines3 import PPO
        from drift_kernel.corner_env import FrozenCornerEnv
        from drift_kernel.corner_teacher import TeacherParams
        from drift_kernel.train_corner import teacher_warmstart
        config,skill=fixture();env=FrozenCornerEnv(config,skill);self.addCleanup(env.close)
        model=PPO('MlpPolicy',env,device='cpu',n_steps=8,batch_size=8,seed=1)
        before=[p.detach().clone() for p in model.policy.parameters()]
        result=teacher_warmstart(model,config,skill,TeacherParams(),range(300,302),1,'gather',False,.995)
        self.assertEqual(result['controller'],'scripted reference driver (not PPO)')
        self.assertEqual(result['episodes'],2);self.assertGreater(result['decisions'],0)
        self.assertTrue(0<=result['greedy_action_agreement']<=1)
        self.assertTrue(any(not np.array_equal(a.numpy(),b.detach().numpy()) for a,b in zip(before,model.policy.parameters())))
        dagger=teacher_warmstart(model,config,skill,TeacherParams(),range(300,302),1,'gather',False,.995,dagger_rounds=1)
        self.assertEqual([r['teacher_probability'] for r in dagger['rounds']],[1.,.5])
        self.assertEqual(dagger['rounds'][1]['seeds'],[302,303]);self.assertEqual(dagger['seeds'],[300,303])
        self.assertEqual(dagger['decisions'],dagger['rounds'][1]['decisions_total'])

    def test_stateless_teacher_labels_any_state_without_memory(self):
        from drift_kernel.corner_teacher import CornerTeacher
        env=self.make_env();teacher=CornerTeacher()
        for _ in range(15):env.step([1,0,0,1,0])
        saved=env.snapshot();first=teacher.act(env)
        for _ in range(10):teacher.act(env)
        env.restore(saved);self.assertEqual(CornerTeacher().act(env),first)


if __name__=='__main__':unittest.main()

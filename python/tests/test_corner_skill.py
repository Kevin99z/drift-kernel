import copy
import math
import unittest
import numpy as np

from drift_kernel.config import synthetic_config
from drift_kernel.env import configuration_hash
from drift_kernel.frozen_countersteer import FrozenCountersteer


def fixture():
    config=synthetic_config();config['parameters'].update(kartId=700723,boostDuration=3.,driftReturnProtect=0)
    config['metadata']={'kart':'orbit','source':'authored synthetic fixture'}
    arrays={'w0':np.zeros((1,7),np.float32),'b0':np.zeros(1,np.float32),
            'w1':np.zeros((1,1),np.float32),'b1':np.zeros(1,np.float32),
            'w2':np.zeros((90,1),np.float32),'b2':np.zeros(90,np.float32)}
    arrays['b2'][6]=1. # Seven native ticks deliberately cross 20Hz decision boundaries.
    skill=FrozenCountersteer({'actor_sha256':'fixture','config_hash':configuration_hash({**config,'dt':1/60})},arrays)
    return config,skill


class CornerSkillTests(unittest.TestCase):
    def make_env(self):
        from drift_kernel.corner_env import FrozenCornerEnv
        config,skill=fixture();env=FrozenCornerEnv(config,skill,record=True);self.addCleanup(env.close)
        env.reset(seed=0,options={'randomize':False});return env

    def mature(self,env):
        from drift_kernel.countersteer import CountersteerEnv
        controlled=CountersteerEnv(env.config)
        controlled.reset(seed=0,options={'turn':-1,'angle_degrees':25.,'angular_velocity_degrees':0.,'speed':50.})
        state=controlled.state;controlled.close()
        saved=env.snapshot();road=env.course.sample(env.base.start_s)
        state['position']=copy.deepcopy(saved['base']['state']['position'])
        state['heading']+=road.heading
        state['velocity']={'x':50*math.sin(road.heading),'z':50*math.cos(road.heading)}
        saved['base']['state']=state;env.restore(saved)

    def test_fixed_hold_then_simultaneous_release_uses_native_ticks(self):
        env=self.make_env();self.mature(env);start=env.base.physics_steps
        for _ in range(13):env.step([2,0,1,1,0])
        frames=env.frames[1:]
        self.assertEqual(env.controller.calls,1)
        self.assertEqual(env.controller.completed,1)
        self.assertGreater(env.controller.native_return_ticks,0)
        self.assertTrue(all(f['action'][0]==2 and f['action'][2]==1 for f in frames[:7]))
        self.assertTrue(all(f['action'][0]==1 and f['action'][2]==0 for f in frames[7:37]))
        self.assertEqual(env.base.physics_steps-start,39)
        self.assertAlmostEqual(env.base.elapsed,39/60)
        self.assertEqual(env.base.state['nitroUsed'],0) # Clock was already active; no artificial refill.

    def test_snapshot_restores_an_in_progress_return_exactly(self):
        env=self.make_env();self.mature(env);env.step([2,0,1,1,0]);saved=env.snapshot()
        first=[env.step([0,0,0,1,0]) for _ in range(4)];state=env.snapshot()
        env.restore(saved);second=[env.step([0,0,0,1,0]) for _ in range(4)]
        self.assertEqual(env.snapshot(),state)
        for a,b in zip(first,second):np.testing.assert_array_equal(a[0],b[0]);self.assertEqual(a[1:],b[1:])

    def test_out_of_range_request_does_not_refill_nitro_or_start_a_return(self):
        env=self.make_env();self.mature(env);saved=env.snapshot();saved['base']['state']['boostRemaining']=.1
        env.restore(saved);stock=env.state['nitroStock'];env.step([2,0,1,0,0])
        self.assertEqual(env.controller.calls,0);self.assertGreater(env.controller.rejected,0)
        self.assertLess(env.state['boostRemaining'],.1);self.assertEqual(env.state['nitroStock'],stock)

    def test_held_or_unprotected_return_cannot_bypass_the_frozen_actor(self):
        env=self.make_env();self.mature(env)
        for phase,age in (('held',2.),('slip',.3)):
            state=copy.deepcopy(env.state)
            state.update(phase=phase,forceSlip=False,driftTime=age,previousDrift=True)
            effective=env.controller.command(state,[2,0,1,1,0])
            self.assertEqual(effective[2],0)
            self.assertFalse(env.controller.active)
        self.assertEqual(env.controller.rejected,2)

    def test_a_new_exit_straight_drift_cannot_reuse_apex_credit(self):
        env=self.make_env();saved=env.snapshot();saved['drag_seen']=True;env.restore(saved)
        # A real grip interval separates the old apex drift from this new drift.
        env.step([1,0,0,1,0]);self.assertFalse(env.drag_seen)
        self.mature(env)
        for _ in range(13):env.step([2,0,1,1,0])
        self.assertEqual(env.controller.completed,1)
        self.assertEqual(env.qualified_exits,0)

    def test_inherited_return_history_cannot_choose_a_native_hold_duration(self):
        env=self.make_env();self.mature(env)
        state=copy.deepcopy(env.state)
        state.update(lastDriftSteer=1.,returnSteer=-1.,returnDirection=-1.,forceSlip=False,phase='held')
        # Its right steer matches lastDriftSteer, but native stale-history branch returns.
        state['heading']=-state['heading']
        effective=env.controller.command(state,[2,0,1,1,0])
        self.assertEqual(effective[2],0);self.assertEqual(env.controller.rejected,1)
        # Native force evaluation also sees the transition across this next tick.
        state.update(phase='trigger',triggerType=2.,driftTime=10/60)
        effective=env.controller.command(state,[2,0,1,1,0])
        self.assertEqual(effective[2],0);self.assertEqual(env.controller.rejected,2)

    def test_a_native_retrigger_clears_previous_apex_drift_credit(self):
        env=self.make_env();self.mature(env);saved=env.snapshot();saved['drag_seen']=True;env.restore(saved)
        retriggers=env.state['retriggers'];env.step([0,0,1,1,0])
        self.assertGreater(env.state['retriggers'],retriggers)
        self.assertFalse(env.drag_seen)

    def test_crossing_finish_without_the_required_exit_is_a_failed_trial(self):
        env=self.make_env();saved=env.snapshot();finish=env.course.sample(env.base.start_s+env.base.segment_goal)
        before=env.course.sample(env.base.start_s+env.base.segment_goal-.1)
        saved['base']['state'].update(position={'x':before.x,'z':before.z},heading=finish.heading,
            velocity={'x':math.sin(finish.heading)*30,'z':math.cos(finish.heading)*30},nitroStock=0.)
        saved['base']['state'].pop('groundContact',None)
        saved['base']['projection']=vars(env.course.project(before.x,before.z))
        saved['base']['ledger']={'position':env.base.segment_goal-.1,'high_water':env.base.segment_goal-.1}
        env.restore(saved);_,reward,term,_,info=env.step([1,0,0,0,0])
        self.assertTrue(term);self.assertFalse(info['is_success']);self.assertEqual(info['reason'],'missing_countersteer_exit')
        self.assertLess(reward,0.)

    def test_malformed_action_or_controller_snapshot_is_atomic(self):
        env=self.make_env();before=env.snapshot()
        with self.assertRaises(ValueError):env.step([1,0,.5,0,0])
        self.assertEqual(env.snapshot(),before)
        invalid=copy.deepcopy(before);invalid['controller']['hold_left']=-1
        with self.assertRaises(ValueError):env.restore(invalid)
        self.assertEqual(env.snapshot(),before)

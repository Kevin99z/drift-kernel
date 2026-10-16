import copy
import math
import unittest

import numpy as np

from test_corner_skill import fixture


class CornerRaceObjectiveTests(unittest.TestCase):
    def make_env(self,**kwargs):
        from drift_kernel.corner_env import FrozenCornerEnv
        config,skill=fixture();env=FrozenCornerEnv(config,skill,**kwargs);self.addCleanup(env.close)
        env.reset(seed=0,options={'randomize':False});return env

    def drive(self,env,style='single'):
        from drift_kernel.corner_teacher import CornerTeacher,TeacherParams,run_episode
        return run_episode(env,CornerTeacher(TeacherParams(exit_style=style)),0,0,randomize=False)

    def test_default_objective_keeps_the_mandatory_countersteer_exit(self):
        strict=self.make_env();race=self.make_env(objective='race')
        self.assertEqual(strict.objective,'countersteer_exit');self.assertNotEqual(strict.fingerprint,race.fingerprint)
        info,_=self.drive(strict)
        self.assertEqual(info['reason'],'missing_countersteer_exit')
        self.assertEqual(info['equivalent_seconds'],strict.failure_equivalent_seconds)
        race.set_required_exit(True);race.reset(seed=0,options={'randomize':False})
        self.assertFalse(race.require_exit)
        with self.assertRaises(ValueError):self.make_env(objective='lap')

    def test_race_objective_never_changes_physics(self):
        strict=self.make_env(require_exit=False);race=self.make_env(objective='race')
        for i in range(80):
            action=[0 if 10<=i<20 else 1,0,int(10<=i<14),1,0]
            a=strict.step(action);b=race.step(action)
            np.testing.assert_array_equal(a[0],b[0]);self.assertEqual(strict.state,race.state)
            if a[2] or a[3]:break

    def test_race_finish_pays_the_real_kernel_exit_value(self):
        env=self.make_env(objective='race')
        info,rewards=self.drive(env)
        self.assertEqual(info['reason'],'segment_complete');self.assertEqual(info['reward_totals']['exit_constraint'],0.)
        self.assertAlmostEqual(info['reward_totals']['exit_value'],env.exit_value.reference_seconds-info['exit_continuation_seconds'])
        self.assertAlmostEqual(info['equivalent_seconds'],info['segment_seconds']+info['exit_continuation_seconds'])
        self.assertGreaterEqual(info['nitro_gathered_bottles'],0.);self.assertGreaterEqual(info['exit_inventory_bottles'],0.)
        self.assertAlmostEqual(env.exit_value.seconds(env.state,env.course.sample(env.base.start_s+env.base.segment_goal).heading),
                               info['exit_continuation_seconds'])

    def test_exit_value_prices_speed_and_stored_nitro(self):
        env=self.make_env(objective='race');state=copy.deepcopy(env.state)
        heading=state['heading'];value=env.exit_value
        slow=value.seconds(state,heading)
        fast=copy.deepcopy(state);fast['velocity']={k:v*1.5 for k,v in state['velocity'].items()}
        stocked=copy.deepcopy(state);stocked['nitroStock']=2.
        self.assertLess(value.seconds(fast,heading),slow);self.assertLess(value.seconds(stocked,heading),slow)
        self.assertTrue(math.isfinite(value.reference_seconds))

    def test_snapshot_round_trips_and_rejects_forged_exit_value(self):
        env=self.make_env(objective='race');self.drive(env,'two_drift')
        saved=env.snapshot();env.restore(saved);self.assertEqual(env.snapshot(),saved)
        forged=copy.deepcopy(saved);forged['exit_value_reward']+=5
        with self.assertRaises(ValueError):env.restore(forged)
        forged=copy.deepcopy(saved);forged['require_exit']=True
        with self.assertRaises(ValueError):env.restore(forged)
        forged=copy.deepcopy(saved);forged['done']=False
        with self.assertRaises(ValueError):env.restore(forged)
        strict=self.make_env();paid=strict.snapshot();paid['exit_value_reward']=1.;paid['exit_continuation']=5.;paid['done']=True
        with self.assertRaises(ValueError):strict.restore(paid)

    def test_two_drift_teacher_uses_a_rapid_retrigger(self):
        env=self.make_env(objective='race')
        info,_=self.drive(env,'two_drift')
        self.assertGreater(info['rapid_retriggers'],0)

    def test_checkpoint_metadata_separates_objectives(self):
        from drift_kernel.train_corner import TASKS,checkpoint_metadata
        config,skill=fixture()
        strict=checkpoint_metadata(config,skill,['x'],1);race=checkpoint_metadata(config,skill,['x'],1,objective='race')
        self.assertEqual((strict['task'],strict['require_countersteer_exit']),(TASKS['countersteer_exit']+'/shaping=1.0',True))
        self.assertEqual((race['task'],race['require_countersteer_exit'],race['objective']),(TASKS['race']+'/shaping=1.0',False,'race'))


if __name__=='__main__':unittest.main()

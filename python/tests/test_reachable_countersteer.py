import unittest

from test_corner_skill import fixture
from drift_kernel.countersteer import CountersteerEnv


class ReachableCountersteerTests(unittest.TestCase):
    def test_audit_keeps_actual_clocks_and_matches_the_native_trial(self):
        from drift_kernel.audit_countersteer import audit_entries, rollout
        config,skill=fixture();env=CountersteerEnv(config);self.addCleanup(env.close)
        env.reset(seed=4,options={'turn':-1,'speed':50.,'angle_degrees':25.})
        start=env.state.copy();ticks=skill.ticks(start,-1,config['parameters'])
        _,_,_,_,expected=env.step(ticks-1)
        actual=rollout(config,start,-1,ticks)
        self.assertAlmostEqual(actual['speed_kmh'],expected['finish_speed_kmh'])
        report=audit_entries(config,skill,[{'seed':4,'turn':-1,'hold_ticks':ticks,'state':start}])
        self.assertEqual(report['samples'],1)
        self.assertGreaterEqual(report['trials'][0]['speed_regret_kmh'],0)
        self.assertEqual(start['boostRemaining'],config['parameters']['boostDuration'])
        expired={**start,'boostRemaining':.1}
        with self.assertRaises(ValueError):rollout(config,expired,-1,ticks)

    def test_empty_reachable_sample_set_is_explicit(self):
        from drift_kernel.audit_countersteer import audit_entries
        config,skill=fixture();report=audit_entries(config,skill,[])
        self.assertEqual(report['samples'],0)
        self.assertIsNone(report['mean_speed_regret_kmh'])

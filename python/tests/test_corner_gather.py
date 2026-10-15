"""Usable corner gathering, including partial progress and no settlement double pay."""
import copy
import math
import unittest

from drift_kernel.config import synthetic_config
from drift_kernel.course import Course
from drift_kernel.env import DriftEnv


class CornerGatherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.course = Course.canal_rectangle()

    def state(self, **changes):
        s = {'position': {'x': 145., 'z': 240.}, 'velocity': {'x': 0., 'z': 30.},
             'heading': 0., 'grounded': True, 'nitroStock': 1., 'nitroCollected': 2.,
             'nitroUsed': 1., 'nitroWasted': 0., 'nitroGauge': 20., 'nitroPending': 10.}
        s.update(changes)
        return s

    def gather(self, previous=None, state=None, credit=10., moved=10., paid=None):
        from drift_kernel.rewards import sharp_corner_gather_credit
        previous = previous or self.state()
        state = state or self.state(nitroGauge=40.)
        p = self.course.project(state['position']['x'], state['position']['z'])
        params = {'driftMaxGauge': 100., 'driftGaugeMinus': 0., 'nitroSlots': 2.}
        return sharp_corner_gather_credit(self.course, p, previous, state, params, credit, moved, paid or [0., 0.])

    def test_pays_new_partial_gauge_without_rewarding_start_stock_or_spending(self):
        index, tanks = self.gather()
        self.assertEqual(index, 0)
        self.assertAlmostEqual(tanks, .2)
        self.assertEqual(self.gather(state=self.state())[1], 0.)
        self.assertEqual(self.gather(state=self.state(nitroStock=0., nitroUsed=2.))[1], 0.)

    def test_pending_settlement_and_whole_bottle_conversion_are_not_paid_twice(self):
        self.assertEqual(self.gather(previous=self.state(nitroGauge=0., nitroPending=50.),
                                     state=self.state(nitroGauge=50., nitroPending=0.))[1], 0.)
        self.assertEqual(self.gather(previous=self.state(nitroGauge=100., nitroPending=0.),
                                     state=self.state(nitroGauge=0., nitroPending=0., nitroCollected=3., nitroStock=2.))[1], 0.)
        self.assertEqual(self.gather(previous=self.state(nitroGauge=0., nitroPending=150.),
                                     state=self.state(nitroGauge=0., nitroPending=0., nitroCollected=3., nitroStock=2.))[1], 0.)
        # True newly earned bottle with no pre-existing gauge still earns, capped by travel.
        self.assertAlmostEqual(self.gather(previous=self.state(nitroGauge=0., nitroPending=0.),
                                          state=self.state(nitroGauge=0., nitroPending=0., nitroCollected=3.),
                                          credit=30., moved=30.)[1], 1.)

    def test_full_inventory_waste_is_not_rewarded_but_used_slot_can_collect(self):
        self.assertEqual(self.gather(previous=self.state(nitroStock=2.), state=self.state(nitroStock=2., nitroGauge=40.))[1], 0.)
        self.assertEqual(self.gather(state=self.state(nitroGauge=40., nitroWasted=1.))[1], 0.)
        self.assertAlmostEqual(self.gather(previous=self.state(nitroStock=2.),
                                          state=self.state(nitroStock=1., nitroUsed=2., nitroGauge=40.))[1], .2)

    def test_corner_zone_forward_new_progress_and_per_corner_budget_limit_reward(self):
        self.assertEqual(self.gather(credit=0.)[1], 0.)
        self.assertEqual(self.gather(moved=0.)[1], 0.)
        self.assertEqual(self.gather(state=self.state(velocity={'x': 0., 'z': -30.}))[1], 0.)
        self.assertEqual(self.gather(state=self.state(grounded=False))[1], 0.)
        self.assertEqual(self.gather(state=self.state(position={'x': 150., 'z': 0.}))[1], 0.)
        self.assertAlmostEqual(self.gather(credit=10., moved=.1)[1], .004)
        self.assertAlmostEqual(self.gather(paid=[1.9, 0.])[1], .1)
        self.assertEqual(self.gather(paid=[2., 0.])[1], 0.)
        state = self.state(position={'x': -145., 'z': -240.}, velocity={'x': 0., 'z': -30.}, heading=math.pi, nitroGauge=40.)
        self.assertEqual(self.gather(state=state, paid=[2., 0.])[0], 1)
        self.assertAlmostEqual(self.gather(state=state, paid=[2., 0.])[1], .2)


class CornerGatherIntegrationTests(unittest.TestCase):
    def test_native_gather_is_visible_and_restores_its_budget_exactly(self):
        env = DriftEnv(synthetic_config(), stage='right_angle')
        self.addCleanup(env.close)
        _, info = env.reset(seed=0, options={'randomize': False})
        self.assertEqual(info['reward_totals']['corner_gather'], 0.)
        saved = env.snapshot()
        saved['state'].update(position={'x': 145., 'z': 240.}, heading=-math.radians(5),
                              velocity={'x': 0., 'z': 30.}, phase='released', forceSlip=True,
                              driftTime=1., totalDriftTime=1., previousSideSlip=3., previousVelocityRatio=3.,
                              yawRate=-.4, startBoostRemaining=0.)
        saved['state'].pop('groundContact', None)
        saved['projection'] = vars(env.course.project(145., 240.))
        env.restore(saved)
        checkpoint = env.snapshot()
        first = env.step([1, 0, 0, 0, 0])
        self.assertGreater(first[4]['reward_components']['corner_gather'], 0.)
        self.assertAlmostEqual(sum(first[4]['reward_components'].values()), first[1])
        self.assertGreater(first[4]['corner_gather_tanks_rewarded'][0], 0.)
        env.restore(checkpoint)
        second = env.step([1, 0, 0, 0, 0])
        self.assertEqual(first[1:], second[1:])
        self.assertIn('corner_gather_budget_remaining', env.observation_names)
        self.assertTrue(env.observation_space.contains(first[0]))
        env.reset(seed=0)
        self.assertEqual(env.snapshot()['corner_gather_paid'], [0., 0.])

    def test_invalid_budget_restore_is_atomic(self):
        env = DriftEnv(synthetic_config(), stage='right_angle')
        self.addCleanup(env.close)
        env.reset(seed=0)
        before = env.snapshot()
        for bad in ([3., 0.], [0.], [float('nan'), 0.]):
            saved = copy.deepcopy(before)
            saved['corner_gather_paid'] = bad
            with self.assertRaises(ValueError):
                env.restore(saved)
            self.assertEqual(env.snapshot(), before)

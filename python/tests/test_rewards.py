"""Reward contracts: active nitro, real sharp bends and non-farmable progress."""
import copy
import math
import unittest

from drift_kernel.course import Course
from drift_kernel.env import DriftEnv
from drift_kernel.config import synthetic_config


class RewardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.course = Course.canal_rectangle()

    def state(self, **updates):
        state = {'position': {'x': 145., 'z': 240.}, 'heading': -math.radians(4.576572),
                 'velocity': {'x': 0., 'z': 30.}, 'phase': 'released',
                 'grounded': True, 'forceSlip': True, 'driftTime': 1., 'yawRate': -.4, 'boostRemaining': 0.,
                 'nitroStock': 0., 'startBoostRemaining': 0., 'smallBoostRemaining': 0.}
        state.update(updates)
        return state

    def test_nitro_penalty_checks_actual_force_tick_not_button_or_inventory(self):
        from drift_kernel.rewards import nitro_inactive_penalty
        command = {'boost': True, 'brake': False}
        self.assertAlmostEqual(nitro_inactive_penalty(self.state(), command, .2, .4), -.05)
        self.assertEqual(nitro_inactive_penalty(self.state(nitroStock=1), command, .2, .4), 0.)
        self.assertAlmostEqual(nitro_inactive_penalty(self.state(nitroStock=1), {'boost': False, 'brake': False}, .2, .4), -.05)
        # Nitro covers the entire native force-integration tick, even if it expires at the end.
        self.assertEqual(nitro_inactive_penalty(self.state(boostRemaining=.001), command, .2, .4), 0.)
        self.assertAlmostEqual(nitro_inactive_penalty(self.state(boostRemaining=.5), {'boost': True, 'brake': True}, .2, .4), -.05)
        self.assertAlmostEqual(nitro_inactive_penalty(self.state(startBoostRemaining=1, smallBoostRemaining=1), command, .2, .4), -.05)

    def bonus(self, state=None, credit=1., moved=1., previous=None, drift_pressed=False):
        from drift_kernel.rewards import sharp_corner_drift_bonus
        state = state or self.state()
        previous = previous or copy.deepcopy(state)
        p = self.course.project(state['position']['x'], state['position']['z'])
        return sharp_corner_drift_bonus(self.course, p, previous, state, credit, moved, drift_pressed, .5, 10.)

    def test_small_angle_inside_apex_is_preferred_to_outside_or_large_angle(self):
        best = self.bonus()
        self.assertAlmostEqual(best, .02)
        self.assertGreater(best, self.bonus(self.state(heading=-math.radians(24))))
        self.assertEqual(self.bonus(self.state(heading=-math.radians(45))), 0.)
        self.assertEqual(self.bonus(self.state(heading=0.)), 0.)
        self.assertEqual(self.bonus(self.state(position={'x': 155., 'z': 240.})), 0.)
        self.assertGreater(best, self.bonus(self.state(position={'x': 141., 'z': 240.})))

    def test_out_in_out_rewards_outer_entry_and_exit_but_inside_apex(self):
        entry = self.state(position={'x': 155., 'z': 215.})
        exit = self.state(position={'x': 115., 'z': 255.}, heading=-math.pi/2-math.radians(4.576572), velocity={'x': -30., 'z': 0.})
        self.assertAlmostEqual(self.bonus(entry), .02)
        self.assertAlmostEqual(self.bonus(exit), .02)
        self.assertEqual(self.bonus(self.state(position={'x': 145., 'z': 215.})), 0.)
        self.assertEqual(self.bonus(self.state(position={'x': 115., 'z': 245.}, heading=-math.pi/2-math.radians(4.576572), velocity={'x': -30., 'z': 0.})), 0.)
        self.assertEqual(self.bonus(self.state(position={'x': 155., 'z': 240.})), 0.)

    def test_preferred_angle_follows_actual_speed_dependent_sustain_limit(self):
        from drift_kernel.native import drift_sustain_ratio
        from drift_kernel.rewards import minimum_sustain_angle
        self.assertAlmostEqual(math.degrees(minimum_sustain_angle(20)), 3.861608, places=5)
        self.assertAlmostEqual(math.degrees(minimum_sustain_angle(60)), 1.288938, places=5)
        self.assertGreater(self.bonus(self.state(heading=-math.radians(2), velocity={'x': 0., 'z': 60.})), 0.)
        self.assertEqual(self.bonus(self.state(heading=-math.radians(2), velocity={'x': 0., 'z': 20.})), 0.)
        # Validate both sides of the derived cutoff with actual mature native drift.
        env = DriftEnv(synthetic_config(), stage='full')
        self.addCleanup(env.close)
        env.reset(seed=0)
        base = env.sim.snapshot()
        for speed in (15., 30., 60.):
            for factor, phase in ((.99, 'grip'), (1.01, 'released')):
                angle = math.atan(drift_sustain_ratio / speed) * factor
                state = copy.deepcopy(base)
                state.update(position={'x': 150., 'z': 0.}, velocity={'x': 0., 'z': speed},
                             heading=-angle, phase='released', forceSlip=True,
                             driftTime=1., totalDriftTime=1., yawRate=0.,
                             previousSideSlip=speed*math.sin(angle), previousVelocityRatio=speed*math.tan(angle),
                             previousSlipAngle=angle, startBoostRemaining=0., boostRemaining=.2)
                state.pop('groundContact', None)
                env.sim.restore(state)
                result = env.sim.step({'throttle': True, 'steer': 0, 'brake': False, 'drift': False, 'boost': False, 'smallBoost': False})['state']
                self.assertEqual(result['phase'], phase, (speed, factor))

    def test_only_genuine_forward_drag_drift_in_sharp_turn_scores(self):
        cases = [self.state(phase='grip'), self.state(phase='trigger'),
                 self.state(phase='held'), self.state(grounded=False), self.state(forceSlip=False), self.state(driftTime=.01),
                 self.state(yawRate=.4), self.state(velocity={'x': 0., 'z': -30.}),
                 self.state(velocity={'x': 0., 'z': 1.}),
                 self.state(position={'x': 155., 'z': 100.}),
                 self.state(position={'x': 155., 'z': -215.})]
        for state in cases:
            with self.subTest(state=state):
                self.assertEqual(self.bonus(state), 0.)
        self.assertEqual(self.bonus(drift_pressed=True), 0.)
        self.assertEqual(self.bonus(credit=0.), 0.)
        self.assertEqual(self.bonus(credit=-1.), 0.)
        # A route-coordinate jump at the miter cannot pay out more than physical travel.
        self.assertAlmostEqual(self.bonus(credit=15., moved=.1), .002)
        self.assertEqual(self.bonus(previous=self.state(phase='grip')), 0.)

    def test_identifies_both_sharp_bends_and_rewards_second_bend(self):
        self.assertEqual(len(self.course.right_angle_corners), 2)
        state = self.state(position={'x': -145., 'z': -240.},
                           heading=math.pi-math.radians(4.576572), velocity={'x': 0., 'z': -30.})
        self.assertAlmostEqual(self.bonus(state), .02)


class RewardIntegrationTests(unittest.TestCase):
    def test_all_stages_charge_inactive_time_and_restore_reward_totals(self):
        for stage in ('straight', 'corner', 'full'):
            env = DriftEnv(synthetic_config(), stage=stage)
            self.addCleanup(env.close)
            env.reset(seed=0, options={'randomize': False})
            _, reward, _, _, info = env.step([1, 0, 0, 1, 0])
            self.assertAlmostEqual(info['reward_components']['no_nitro'], -.0125)
            self.assertAlmostEqual(sum(info['reward_components'].values()), reward)
            self.assertAlmostEqual(info['nitro_inactive_seconds'], .05)
            saved = env.snapshot()
            first = env.step([1, 0, 0, 0, 0])
            env.restore(saved)
            second = env.step([1, 0, 0, 0, 0])
            self.assertEqual(first[1:], second[1:])
            self.assertAlmostEqual(second[4]['reward_totals']['no_nitro'], -.025)

    def test_nitro_activation_and_braking_change_penalty_without_waiting_a_decision(self):
        env = DriftEnv(synthetic_config(), stage='full')
        self.addCleanup(env.close)
        env.reset(seed=0)
        state = env.sim.snapshot()
        state.update(nitroStock=1, startBoostRemaining=0.)
        env.sim.restore(state)
        env.state = env.sim.snapshot()
        _, _, _, _, info = env.step([1, 0, 0, 1, 0])
        self.assertEqual(info['reward_components']['no_nitro'], 0.)
        self.assertAlmostEqual(info['nitro_active_seconds'], .05)
        _, _, _, _, info = env.step([1, 1, 0, 1, 0])
        self.assertAlmostEqual(info['reward_components']['no_nitro'], -.0125)
        self.assertAlmostEqual(info['nitro_active_seconds'], .05)
        self.assertAlmostEqual(info['nitro_inactive_seconds'], .05)

    def test_sharp_bend_native_drag_drift_adds_visible_bounded_reward(self):
        env = DriftEnv(synthetic_config(), stage='full')
        self.addCleanup(env.close)
        env.reset(seed=0)
        saved = env.snapshot()
        saved['state'].update(position={'x': 145., 'z': 240.}, heading=-math.radians(4.576572),
                              velocity={'x': 0., 'z': 30.}, phase='released', forceSlip=True,
                              previousDrift=False, driftTime=1., totalDriftTime=1.,
                              previousSideSlip=8., previousVelocityRatio=8., yawRate=-.4,
                              startBoostRemaining=0.)
        saved['state'].pop('groundContact', None)
        saved['projection'] = vars(env.course.project(145., 240.))
        env.restore(saved)
        _, reward, terminated, _, info = env.step([1, 0, 0, 0, 0])
        self.assertFalse(terminated, info)
        self.assertGreater(info['reward_components']['corner_drift'], 0.)
        self.assertLessEqual(info['reward_components']['corner_drift'], info['reward_components']['progress'] * .2)
        self.assertAlmostEqual(sum(info['reward_components'].values()), reward)


class RightAngleCurriculumTests(unittest.TestCase):
    def test_right_angle_stage_targets_sharp_corner_with_training_only_nitro(self):
        for randomize in (False, True):
            env = DriftEnv(synthetic_config(), stage='right_angle')
            self.addCleanup(env.close)
            _, info = env.reset(seed=2, options={'randomize': randomize})
            self.assertEqual(env.state['nitroStock'], 1.)
            self.assertEqual(env.state['startBoostRemaining'], 0.)
            self.assertGreaterEqual(env.projection.lateral, 3.5)
            self.assertLessEqual(env.projection.lateral, 4.5)
            distance = min((s-env.projection.s) % env.course.length for s, _ in env.course.right_angle_corners)
            self.assertGreater(distance, 45.)
            self.assertLess(distance, 80.)
            _, _, _, _, info = env.step([1, 0, 0, 1, 0])
            self.assertEqual(info['nitro_used'], 1.)
        full = DriftEnv(synthetic_config(), stage='full')
        self.addCleanup(full.close)
        full.reset(seed=2)
        self.assertEqual(full.state['nitroStock'], 0.)

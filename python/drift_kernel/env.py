"""Gymnasium time-attack environment backed by the unchanged 3D C++ kernel."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from .course import Course
from .native import Simulation
from .rewards import (REWARD_KEYS, NO_NITRO_PER_SECOND, CORNER_GATHER_PER_TANK, CORNER_GATHER_MAX_TANKS,
                      nitro_inactive_penalty, sharp_corner_drift_bonus, sharp_corner_gather_credit, REWARD_PRESETS,
                      exploration_bonuses, drift_hold_cost, wall_proximity_cost)


@dataclass
class ProgressLedger:
    position: float = 0.0
    high_water: float = 0.0

    def advance(self, delta: float) -> float:
        self.position += delta
        credit = max(0.0, self.position - self.high_water)
        self.high_water = max(self.high_water, self.position)
        return credit


STAGES = {
    'straight': {'goal': 60.0, 'start_s': 0.0, 'speed': 0.0, 'seconds': 12.0},
    'corner': {'goal': 180.0, 'start_s': 50.0, 'speed': 20.0, 'seconds': 30.0},
    'right_angle': {'goal': 250.0, 'start_s': None, 'speed': 35.0, 'seconds': 20.0, 'exit_distance': 180.0},
    'full': {'goal': None, 'start_s': 0.0, 'speed': 0.0, 'seconds': 120.0},
}
PHASES = ('grip', 'trigger', 'slip', 'held', 'released')
OBSERVATION_SCHEMA_VERSION = 4
REWARD_VERSION = 7
ACTION_SCHEMA = ('steer_left_neutral_right', 'brake', 'drift', 'nitrogen', 'small_boost')


def configuration_hash(config: dict) -> str:
    # Export metadata paths/revisions do not change actual simulation parameters.
    physics = {k: v for k, v in config.items() if k != 'metadata'}
    return hashlib.sha256(json.dumps(physics, sort_keys=True, allow_nan=False).encode()).hexdigest()


class DriftEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, config: dict, course: Course | None = None, stage: str = 'full',
                 physics_hz: int = 60, decision_hz: int = 20, max_seconds: float | None = None, reward_preset: str = 'gather',
                 track=None, *, legacy: bool = False):
        super().__init__()
        if track is not None and course is not None:
            raise ValueError('A corner track already defines its course')
        self.track = track
        if stage not in STAGES:
            raise ValueError(f'Unknown curriculum stage: {stage}')
        if physics_hz < 30 or decision_hz <= 0 or physics_hz % decision_hz:
            raise ValueError('Physics rate must be >=30 and an integer multiple of decision rate')
        if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
            raise ValueError('Episode duration must be positive and finite')
        if reward_preset not in REWARD_PRESETS:
            raise ValueError('Unknown reward preset')
        self.reward_preset = reward_preset
        self.config = copy.deepcopy(config)
        self.config['dt'] = 1.0 / physics_hz
        self.course = track.course if track is not None else course or Course.canal_rectangle()
        self.config_hash = configuration_hash(self.config)
        self.dt = 1.0 / physics_hz
        self.substeps = physics_hz // decision_hz
        course_hash = hashlib.sha256()
        for geometry in (self.course.centerline, self.course.inner, self.course.outer, self.course.gate_s):
            course_hash.update(geometry.tobytes())
        self.course_hash = course_hash.hexdigest()
        identity = {'solver': 'templated' if legacy else 'race', 'physics': self.config_hash, 'course': self.course_hash,
                    'physics_hz': physics_hz, 'decision_hz': decision_hz,
                    'max_seconds': max_seconds, 'observation_schema': OBSERVATION_SCHEMA_VERSION,
                    'reward_version': REWARD_VERSION, 'reward_preset': reward_preset, 'curriculum_stages': STAGES}
        if track is not None:
            identity['track'] = track.digest
        self.environment_hash = configuration_hash(identity)
        self.entry_index = None
        self.stage = self._next_stage = stage
        self.max_seconds = max_seconds
        self.action_space = gym.spaces.MultiDiscrete([3, 2, 2, 2, 2])
        self.sim = Simulation(self.config, self.course.triangles, self.course.layers,
                              legacy=legacy)
        self._initial = copy.deepcopy(self.sim.snapshot())
        self.state = copy.deepcopy(self._initial)
        self._closed = False
        self._done = True
        self.elapsed = 0.0
        self.physics_steps = 0
        self.ledger = ProgressLedger()
        self.previous_action = [1, 0, 0, 0, 0]
        self.projection = self.course.project(*self.course.start_pose[:2])
        self.start_s = self.projection.s
        self.next_gate = 1
        self.gates_passed = 0
        self.lap_seconds = None
        self.segment_seconds = None
        self.finish_speed_kmh = None
        self.segment_goal = STAGES[self.stage]['goal']
        self.collisions = 0
        self.reward_totals = dict.fromkeys(REWARD_KEYS, 0.)
        self.reward_components = dict.fromkeys(REWARD_KEYS, 0.)
        self.corner_gather_paid = [0.] * len(self.course.right_angle_corners)
        self._stage_limit = STAGES[stage]['seconds']
        features = self._features()
        self.observation_names = tuple(features)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, shape=(len(features),), dtype=np.float32)

    def set_stage(self, stage: str) -> None:
        if stage not in STAGES:
            raise ValueError(f'Unknown curriculum stage: {stage}')
        self._next_stage = stage

    def reset(self, *, seed=None, options=None):
        if self._closed:
            raise RuntimeError('Environment is closed')
        super().reset(seed=seed)
        options = options or {}
        self.stage = self._next_stage
        settings = STAGES[self.stage]
        self.segment_goal = settings['goal']
        self._stage_limit = self.max_seconds or settings['seconds']
        start_s = settings['start_s']
        self.entry_index = None
        if self.stage == 'right_angle' and self.track is not None:
            index = self._restore_entry(options)
        elif self.stage == 'right_angle':
            corners = self.course.right_angle_corners
            if not corners:
                raise ValueError('Right-angle curriculum needs a sharp corner')
            index = int(self.np_random.integers(len(corners))) if options.get('randomize', True) else int(options.get('corner_index', 0))
            if index < 0 or index >= len(corners):
                raise ValueError('Invalid right-angle corner index')
            start_s = corners[index][0] - 70.
        if self.entry_index is None:
            lateral = .4*self.course.half_width if self.stage == 'right_angle' else 0.0
            heading_jitter = 0.0
            if options.get('randomize', self.stage != 'full'):
                start_s += float(self.np_random.uniform(0, 15))
                lateral += float(self.np_random.uniform(-.5, .5))
                heading_jitter = float(self.np_random.uniform(-.02, .02))
            self._restore_start(settings, start_s, lateral, heading_jitter)
        self.state = self.sim.snapshot()
        self.projection = self.course.project(self.state['position']['x'], self.state['position']['z'])
        self.start_s = self.projection.s
        if self.stage == 'right_angle':
            exit_distance = self.track.exit_metres if self.track is not None else settings['exit_distance']
            self.segment_goal = (self.course.right_angle_corners[index][0] + exit_distance - self.start_s) % self.course.length
        self.next_gate = int(np.searchsorted(self.course.gate_s, self.start_s + 1e-7)) % len(self.course.gate_s)
        self.gates_passed = 0
        self.ledger = ProgressLedger()
        self.previous_action = [1, 0, 0, 0, 0]
        self.elapsed = 0.0
        self.physics_steps = 0
        self.collisions = 0
        self.reward_totals = dict.fromkeys(REWARD_KEYS, 0.)
        self.reward_components = dict.fromkeys(REWARD_KEYS, 0.)
        self.corner_gather_paid = [0.] * len(self.course.right_angle_corners)
        self.lap_seconds = None
        self.segment_seconds = None
        self.finish_speed_kmh = None
        self._done = False
        return self._observation(), self._info()

    def _restore_entry(self, options) -> int:
        """Restore a recorded real entry state; randomized resets add a small rigid pose offset."""
        entries = self.track.entries
        randomize = options.get('randomize', True)
        if 'entry_index' in options:
            choice = options['entry_index']
            if isinstance(choice, bool) or not isinstance(choice, (int, np.integer)):
                raise ValueError('Invalid corner-track entry index')
            choice = int(choice)
        else:
            train = self.track.indices('train')
            choice = train[int(self.np_random.integers(len(train)))] if randomize else train[0]
        if not 0 <= choice < len(entries):
            raise ValueError('Invalid corner-track entry index')
        entry = entries[choice]
        initial = copy.deepcopy(self._initial)
        initial.pop('groundContact', None)
        initial.update({k: copy.deepcopy(v) for k, v in entry['state'].items() if k in initial})
        initial['position'] = {**self._initial['position'], **{k: v for k, v in entry['state']['position'].items() if k in self._initial['position']}}
        if randomize:
            # Shift across the lane and rotate body and velocity together: slip, yaw and drift history stay real.
            heading = self.course.project(initial['position']['x'], initial['position']['z']).heading
            shift = float(self.np_random.uniform(-1., 1.)); turn = float(self.np_random.uniform(-.5, .5)) * math.pi / 180
            initial['position']['x'] += math.cos(heading) * shift
            initial['position']['z'] -= math.sin(heading) * shift
            vx, vz = initial['velocity']['x'], initial['velocity']['z']
            initial['velocity'] = {**initial['velocity'], 'x': vx * math.cos(turn) + vz * math.sin(turn),
                                   'z': -vx * math.sin(turn) + vz * math.cos(turn)}
            initial['heading'] += turn
        self.sim.restore(initial)
        self.entry_index = choice
        return entry['corner_index']

    def _restore_start(self, settings, start_s, lateral, heading_jitter) -> None:
        point = self.course.sample(start_s)
        initial = copy.deepcopy(self._initial)
        initial.pop('groundContact', None)
        initial.update(position={'x': point.x + math.cos(point.heading) * lateral,
                                 'z': point.z - math.sin(point.heading) * lateral},
                       heading=point.heading + heading_jitter,
                       velocity={'x': math.sin(point.heading) * settings['speed'],
                                 'z': math.cos(point.heading) * settings['speed']},
                       trackHeight=0.0, height=0.0, verticalVelocity=0.0, grounded=True,
                       pitch=0.0, targetPitch=0.0, roll=0.0, yawRate=0.0, nitroStock=0.0,
                       nitroGauge=0.0, nitroPending=0.0)
        if self.stage == 'right_angle':
            initial['nitroStock'] = 1.
        self.sim.restore(initial)
        if self.stage != 'right_angle':
            self.sim.start_boost()

    def step(self, action):
        if self._closed or self._done:
            raise RuntimeError('Reset before stepping a closed or finished episode')
        if (type(action) is list and len(action) == 5 and all(type(v) is int for v in action)
                and 0 <= action[0] <= 2 and all(0 <= v <= 1 for v in action[1:])):
            # Already valid Python ints (the corner wrapper's per-tick commands).
            requested = action.copy()
        else:
            action = np.asarray(action)
            if action.shape != (5,) or not np.all(np.isfinite(action)) or not np.all(action == np.floor(action)):
                raise ValueError('Expected five integer actions')
            action = action.astype(np.int64)
            if not self.action_space.contains(action):
                raise ValueError('Action outside MultiDiscrete space')
            requested = action.tolist()
        effective = requested.copy()
        if self.stage == 'straight':
            effective[1:] = [0, 0, 0, 0]
        command = {'throttle': True, 'steer': effective[0] - 1, 'brake': bool(effective[1]),
                   'drift': bool(effective[2]), 'boost': bool(effective[3]), 'smallBoost': bool(effective[4])}
        components = dict.fromkeys(REWARD_KEYS, 0.)
        terminated = truncated = False
        reason = None
        for _ in range(self.substeps):
            old = self.state
            old_point = (old['position']['x'], old['position']['z'])
            result = self.sim.step(command, 1)
            self.state = result['state']
            self.elapsed += self.dt
            self.physics_steps += 1
            point = (self.state['position']['x'], self.state['position']['z'])
            components['time'] -= (1.0 if self.stage == 'right_angle' else .2) * self.dt
            components['no_nitro'] += nitro_inactive_penalty(old, command, self.dt, self.config['parameters']['boostDuration'])
            if not self.course.contains(*point) or self.state['height'] < -2 or self.state['height'] > 10:
                terminated, reason = True, 'escaped_track'
                components['failure'] -= 20.0
                break
            projected = self.course.project(*point, hint=self.projection.segment)
            delta = (projected.s - self.projection.s + self.course.length / 2) % self.course.length - self.course.length / 2
            moved = math.dist(point, old_point)
            # Nearest-centerline projections can switch by twice the lateral
            # clearance at a sharp miter even for a tiny, legal physical move.
            corner_allowance = 2 * math.sqrt(2) * self.course.half_width
            if (projected.distance > math.sqrt(2) * self.course.half_width + 1e-6
                    or abs(delta) > corner_allowance + 3.0 * moved + 1.0):
                terminated, reason = True, 'invalid_route_jump'
                components['failure'] -= 20.0
                break
            self.projection = projected
            credit = self.ledger.advance(delta)
            components['progress'] += credit / 10.0
            params = self.config['parameters']
            trigger = .17000000178813934 if self.state['triggerType'] in (2, 4) else params['triggerDuration']
            components['corner_drift'] += sharp_corner_drift_bonus(
                self.course, projected, old, self.state, credit, moved, command['drift'],
                trigger + params['minDriftDuration'], params['exitDriftSpeed'], params['exitAngle'])
            corner, tanks = sharp_corner_gather_credit(
                self.course, projected, old, self.state, params, credit, moved, self.corner_gather_paid)
            if corner is not None:
                self.corner_gather_paid[corner] += tanks
                components['corner_gather'] += CORNER_GATHER_PER_TANK * tanks
            line, control = exploration_bonuses(self.reward_preset, self.course, projected, self.state,
                                               credit, moved, trigger + params['minDriftDuration'], params['exitDriftSpeed'], command['drift'], params['exitAngle'])
            components['racing_line'] += line
            components['drift_control'] += control
            components['drift_hold'] += drift_hold_cost(self.reward_preset, self.course, projected, self.state,
                                                       command['drift'], trigger + params['minDriftDuration'], self.dt)
            components['wall_near'] += wall_proximity_cost(self.reward_preset, self.course, self.state,
                                                          self.config['collider'], self.dt)
            # Repeated reversing cannot regain progress credit; it still consumes time.
            components['reverse'] -= max(0.0, -delta) / 20.0
            speed_old = math.hypot(old['velocity']['x'], old['velocity']['z'])
            speed_new = math.hypot(self.state['velocity']['x'], self.state['velocity']['z'])
            if speed_old - speed_new > 4 and min(self.course.distance_to_edges(*point)) < 1.5:
                self.collisions += 1
                components['collision'] -= min(2.0, (speed_old - speed_new) / 20.0)
            # At most the next finite forward gate can advance at one physical step.
            if self.course.crosses_gate(old_point, point, self.next_gate):
                crossed = self.next_gate
                self.next_gate = (self.next_gate + 1) % len(self.course.gate_s)
                self.gates_passed += 1
                if crossed == 0 and self.gates_passed >= len(self.course.gate_s) and self.ledger.position > .8 * self.course.length:
                    gate = self.course.sample(0)
                    direction = (math.sin(gate.heading), math.cos(gate.heading))
                    before = (old_point[0] - gate.x) * direction[0] + (old_point[1] - gate.z) * direction[1]
                    after = (point[0] - gate.x) * direction[0] + (point[1] - gate.z) * direction[1]
                    fraction = max(0.0, min(1.0, -before / (after - before)))
                    self.lap_seconds = self.elapsed - self.dt + fraction * self.dt
                    terminated, reason = True, 'lap_complete'
                    components['finish'] += 100.0
            goal = self.segment_goal
            if goal is not None and self.ledger.position >= goal:
                finish = self.course.sample(self.start_s + goal)
                direction = (math.sin(finish.heading), math.cos(finish.heading))
                before = (old_point[0]-finish.x)*direction[0] + (old_point[1]-finish.z)*direction[1]
                after = (point[0]-finish.x)*direction[0] + (point[1]-finish.z)*direction[1]
                if before <= 0 < after:
                    fraction = max(0., min(1., -before / (after-before)))
                    hit = (old_point[0] + fraction*(point[0]-old_point[0]),
                           old_point[1] + fraction*(point[1]-old_point[1]))
                    lateral = (hit[0]-finish.x)*direction[1] - (hit[1]-finish.z)*direction[0]
                    if abs(lateral) <= self.course.half_width and self.course.contains(*hit):
                        self.segment_seconds = self.elapsed - self.dt + fraction*self.dt
                        self.finish_speed_kmh = (speed_old + fraction*(speed_new-speed_old))*3.6
                        terminated, reason = True, 'segment_complete'
                        components['finish'] += 100.0 if self.stage == 'right_angle' else 20.0
            if terminated:
                break
            if self.elapsed + 1e-9 >= self._stage_limit:
                truncated, reason = True, 'time_limit'
                break
        self.reward_components = components
        for key, value in components.items():
            self.reward_totals[key] += value
        self.previous_action = effective
        self._done = terminated or truncated
        return self._observation(), float(sum(components.values())), terminated, truncated, self._info(reason)

    def _features(self) -> dict[str, float]:
        s, p = self.state, self.config['parameters']
        heading = s['heading']
        sin, cos = math.sin(heading), math.cos(heading)
        vx, vz = s['velocity']['x'], s['velocity']['z']
        forward, lateral = vx * sin + vz * cos, vx * cos - vz * sin
        speed = math.hypot(vx, vz)
        slip = math.atan2(lateral, forward) if speed > 1e-9 else 0
        error = self.projection.heading - heading
        x, z = s['position']['x'], s['position']['z']
        inner, outer = self.course.distance_to_edges(x, z)
        capacity = p['driftMaxGauge'] - p['driftGaugeMinus']
        f = {'forward_speed': forward / 100, 'side_speed': lateral / 100,
             'vertical_speed': s['verticalVelocity'] / 50, 'yaw_rate': s['yawRate'] / 10,
             'slip_sin': math.sin(slip), 'slip_cos': math.cos(slip),
             'heading_error_sin': math.sin(error), 'heading_error_cos': math.cos(error),
             'lane_lateral': self.projection.lateral / self.course.half_width,
             'inner_edge_distance': inner / 30, 'outer_edge_distance': outer / 30,
             'height': s['height'] / 10, 'pitch': s['pitch'] / math.pi,
             'roll': s.get('roll', 0) / math.pi, 'target_pitch': s['targetPitch'] / math.pi,
             'grounded': float(s['grounded']), 'air_time': s['airTime'] / 5,
             'nitro_gauge': s['nitroGauge'] / capacity, 'nitro_pending': s['nitroPending'] / capacity,
             'nitro_stock': s['nitroStock'] / p['nitroSlots'],
             'nitro_remaining': s['boostRemaining'] / max(.001, p['boostDuration']),
             'small_remaining': s['smallBoostRemaining'], 'small_ready': s['smallBoostReadyRemaining'] / max(.001, p['smallBoostWindow']),
             'small_ready_age': s['smallBoostReadyAge'] / 5, 'small_delay': s['smallBoostDoubleDelay'],
             'launch_remaining': s.get('startBoostRemaining', 0) / 5,
             'progress_debt': (self.ledger.high_water - self.ledger.position) / 100,
             'route_sin': math.sin(self.projection.s / self.course.length * 2 * math.pi),
             'route_cos': math.cos(self.projection.s / self.course.length * 2 * math.pi)}
        corners = self.course.right_angle_corners
        nearest = min(range(len(corners)), key=lambda i: abs(
            (self.projection.s - corners[i][0] + self.course.length / 2) % self.course.length - self.course.length / 2)) if corners else None
        f['corner_gather_budget_remaining'] = ((CORNER_GATHER_MAX_TANKS - self.corner_gather_paid[nearest])
                                                / CORNER_GATHER_MAX_TANKS if nearest is not None else 0.)
        goal = self.segment_goal or self.course.length
        f['goal_remaining'] = (goal - self.ledger.position) / self.course.length
        f['episode_seconds'] = self.elapsed / 120
        f['gate_count'] = self.gates_passed / len(self.course.gate_s)
        f['next_gate_distance'] = ((float(self.course.gate_s[self.next_gate]) - self.projection.s) % self.course.length) / 100
        for stage in STAGES:
            f[f'stage_{stage}'] = float(self.stage == stage)
        for name in PHASES:
            f[f'phase_{name}'] = float(s['phase'] == name)
        for name in ('smallBoostQualified', 'smallBoostNitroQueued', 'smallBoostIsDouble', 'smallBoostDoubleCached',
                     'ahead', 'forceSlip', 'hasTriggerCuttingOper', 'previousTrigger', 'steerCurveHighAngle',
                     'lastDriftWasBroken', 'returnProtectLatched', 'previousDrift', 'previousBoost', 'previousSmallBoost'):
            f[name] = float(s[name])
        scales = {'driftTime': 5, 'totalDriftTime': 10, 'nitroDriftTime': 10, 'nitroDirectionTime': 5,
                  'nitroFullTime': 1, 'steerTime': 5, 'timeSinceDriftEnd': 5, 'postDriftDragTime': 1,
                  'smallBoostReleaseAge': 2, 'previousSideSlip': 1, 'previousVelocityRatio': 10,
                  'triggerType': 5, 'startBoostStep': 3, 'smallBoostChain': 2, 'previousSteer': 1,
                  'lastDriftSteer': 1, 'returnSteer': 1, 'returnDirection': 1, 'lastReleaseDriftDirection': 1,
                  'smallBoostReleaseSteer': 1, 'nitroLastDirection': 1}
        for name, scale in scales.items():
            f[name] = s.get(name, 0) / scale
        f['previous_slip_sin'] = math.sin(s['previousSlipAngle'])
        f['previous_slip_cos'] = math.cos(s['previousSlipAngle'])
        for distance in (5, 15, 30, 60, 100):
            target = self.course.sample(self.projection.s + distance)
            dx, dz = target.x - x, target.z - z
            f[f'look_{distance}_right'] = (dx * cos - dz * sin) / 100
            f[f'look_{distance}_forward'] = (dx * sin + dz * cos) / 100
            f[f'look_{distance}_height'] = -s['height'] / 50
        return f

    def _observation(self) -> np.ndarray:
        f = self._features()
        values = np.asarray(list(f.values()), dtype=np.float64)
        if tuple(f) != self.observation_names or not np.all(np.isfinite(values)):
            raise RuntimeError('Observation schema changed or became nonfinite')
        return np.clip(values, -10, 10).astype(np.float32)

    def _info(self, reason=None) -> dict:
        return {'stage': self.stage, 'reward_preset': self.reward_preset,
                'target_corner_index': (min(range(len(self.course.right_angle_corners)),
                    key=lambda i: (self.course.right_angle_corners[i][0] - self.start_s) % self.course.length)
                    if self.stage == 'right_angle' else None),
                'elapsed_seconds': self.elapsed, 'physics_steps': self.physics_steps,
                'progress_metres': self.ledger.position, 'credited_metres': self.ledger.high_water,
                'gates_passed': self.gates_passed, 'next_gate': self.next_gate, 'lap_seconds': self.lap_seconds, 'segment_seconds': self.segment_seconds,
                'finish_speed_kmh': self.finish_speed_kmh, 'segment_goal_metres': self.segment_goal,
                'is_success': reason in ('segment_complete', 'lap_complete'), 'reason': reason, 'entry_index': self.entry_index,
                'collisions': self.collisions, 'nitro_used': self.state['nitroUsed'],
                'small_boost_used': self.state['smallBoostUsed'],
                'reward_components': self.reward_components.copy(), 'reward_totals': self.reward_totals.copy(),
                'corner_gather_tanks_rewarded': self.corner_gather_paid.copy(),
                'nitro_inactive_seconds': -self.reward_totals['no_nitro'] / NO_NITRO_PER_SECOND,
                'nitro_active_seconds': max(0., self.elapsed + self.reward_totals['no_nitro'] / NO_NITRO_PER_SECOND)}

    def snapshot(self) -> dict:
        return copy.deepcopy({'config_hash': self.config_hash, 'environment_hash': self.environment_hash, 'state': self.sim.snapshot(),
                              'stage': self.stage, 'next_stage': self._next_stage,
                              'elapsed': self.elapsed, 'physics_steps': self.physics_steps,
                              'ledger': vars(self.ledger), 'previous_action': self.previous_action,
                              'projection': vars(self.projection), 'start_s': self.start_s,
                              'next_gate': self.next_gate, 'gates_passed': self.gates_passed,
                              'lap_seconds': self.lap_seconds, 'collisions': self.collisions,
                              'segment_seconds': self.segment_seconds, 'finish_speed_kmh': self.finish_speed_kmh,
                              'segment_goal': self.segment_goal,
                              'done': self._done, 'stage_limit': self._stage_limit,
                              'reward_components': self.reward_components, 'reward_totals': self.reward_totals,
                              'corner_gather_paid': self.corner_gather_paid, 'entry_index': self.entry_index,
                              'rng': self.np_random.bit_generator.state})

    def restore(self, saved: dict) -> None:
        if self._closed:
            raise RuntimeError('Environment is closed')
        if saved.get('environment_hash') != self.environment_hash:
            raise ValueError('Snapshot physics, course or decision cadence does not match')
        data = copy.deepcopy(saved)
        if data['stage'] not in STAGES or data['next_stage'] not in STAGES:
            raise ValueError('Invalid snapshot stage')
        rng = np.random.default_rng()
        rng.bit_generator.state = data['rng']
        projection = self.course.project(data['state']['position']['x'], data['state']['position']['z'],
                                         hint=data['projection']['segment'])
        ledger = ProgressLedger(**data['ledger'])
        if not all(math.isfinite(v) for v in (ledger.position, ledger.high_water, data['elapsed'], data['stage_limit'])):
            raise ValueError('Nonfinite snapshot bookkeeping')
        if ledger.high_water < max(0, ledger.position) or data['stage_limit'] <= 0 or data['elapsed'] < 0:
            raise ValueError('Invalid snapshot bookkeeping')
        if not self.action_space.contains(np.asarray(data['previous_action'])):
            raise ValueError('Invalid saved action')
        if not 0 <= data['next_gate'] < len(self.course.gate_s):
            raise ValueError('Invalid saved gate')
        for name in ('physics_steps', 'gates_passed', 'collisions'):
            if not isinstance(data[name], int) or data[name] < 0:
                raise ValueError('Invalid saved counter')
        for field in ('reward_components', 'reward_totals'):
            if set(data[field]) != set(REWARD_KEYS) or not all(math.isfinite(v) for v in data[field].values()):
                raise ValueError('Invalid saved reward bookkeeping')
        paid = data['corner_gather_paid']
        if (not isinstance(paid, list) or len(paid) != len(self.course.right_angle_corners)
                or not all(math.isfinite(v) and 0 <= v <= CORNER_GATHER_MAX_TANKS for v in paid)):
            raise ValueError('Invalid saved corner gathering budget')
        goal = data['segment_goal']
        if ((goal is None) != (data['stage'] == 'full')
                or (goal is not None and (not math.isfinite(goal) or not 0 < goal < self.course.length))):
            raise ValueError('Invalid saved segment goal')
        for name in ('segment_seconds','finish_speed_kmh'):
            value = data[name]
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError('Invalid saved segment timing')
        if data['segment_seconds'] is not None and data['segment_seconds'] > data['elapsed'] + 1e-9:
            raise ValueError('Invalid saved finish time')
        entry = data.get('entry_index')
        if entry is not None and (self.track is None or isinstance(entry, bool) or not isinstance(entry, int)
                                  or not 0 <= entry < len(self.track.entries)):
            raise ValueError('Invalid saved corner-track entry')
        # All Python-side data is checked before the native atomic restore.
        self.sim.restore(data['state'])
        self.state = self.sim.snapshot()
        self.stage, self._next_stage = data['stage'], data['next_stage']
        self.elapsed, self.physics_steps = data['elapsed'], data['physics_steps']
        self.ledger, self.projection = ledger, projection
        self.previous_action = data['previous_action']
        self.start_s, self.next_gate = data['start_s'], data['next_gate']
        self.gates_passed, self.lap_seconds, self.collisions = data['gates_passed'], data['lap_seconds'], data['collisions']
        self._done, self._stage_limit = data['done'], data['stage_limit']
        self.reward_components, self.reward_totals = data['reward_components'], data['reward_totals']
        self.corner_gather_paid = paid
        self.entry_index = entry
        self.segment_goal, self.segment_seconds, self.finish_speed_kmh = goal, data['segment_seconds'], data['finish_speed_kmh']
        self.np_random = rng

    def close(self):
        self._closed = True
        self.sim = None

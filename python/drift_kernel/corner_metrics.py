"""Per-tick corner evaluation metrics; never part of any reward.

Measured at the native 60Hz tick so human 60Hz replays and 20Hz actors are compared on the same clock.
Overshoot is the velocity heading turned past the exit-straight heading (vertex + 60m) toward the inside.
"""
import math

from .rewards import nitro_inactive_penalty

APEX_CLEARANCE_METRES = 30.
EXIT_HEADING_METRES = 60.
OVERSHOOT_LIMIT_DEGREES = 10.
LINE_METRIC_KEYS = ('nitro_coverage', 'nitro_wasted_bottles', 'drift_starts', 'drift_ends', 'max_overshoot_degrees',
                    'overshoot_over_10_seconds', 'min_speed_kmh', 'apex_min_inner_clearance_metres')


class CornerLineMetrics:
    def __init__(self, course, corner_index, initial, boost_duration, dt=1/60):
        self.course = course; self.vertex, turn = course.right_angle_corners[corner_index]
        self.sign = 1 if turn > 0 else -1
        self.exit_heading = course.sample(self.vertex + EXIT_HEADING_METRES).heading
        self.boost_duration = boost_duration; self.dt = dt
        self.wasted_start = initial['nitroWasted']; self.wasted = 0.
        self.ticks = self.active_ticks = self.starts = self.ends = self.over_ticks = 0
        self.max_overshoot = -math.inf; self.min_speed = math.inf; self.clearance = math.inf; self.segment = None
        self._visit(initial)

    def _visit(self, state):
        vx, vz = state['velocity']['x'], state['velocity']['z']
        over = self.sign * math.degrees((math.atan2(vx, vz) - self.exit_heading + math.pi) % (2 * math.pi) - math.pi)
        self.max_overshoot = max(self.max_overshoot, over); self.min_speed = min(self.min_speed, math.hypot(vx, vz) * 3.6)
        x, z = state['position']['x'], state['position']['z']
        projection = self.course.project(x, z, hint=self.segment); self.segment = projection.segment
        offset = (projection.s - self.vertex + self.course.length / 2) % self.course.length - self.course.length / 2
        if abs(offset) <= APEX_CLEARANCE_METRES:
            self.clearance = min(self.clearance, self.course.distance_to_edges(x, z)[0])
        return over

    def update(self, previous, state, command):
        """`command` is the effective native input of this tick: [steer+1, brake, drift, nitrogen, small_boost]."""
        native = {'brake': bool(command[1]), 'boost': bool(command[3])}
        self.ticks += 1; self.active_ticks += nitro_inactive_penalty(previous, native, self.dt, self.boost_duration) == 0
        self.starts += previous['phase'] == 'grip' and state['phase'] != 'grip'
        self.ends += previous['phase'] != 'grip' and state['phase'] == 'grip'
        self.wasted = state['nitroWasted'] - self.wasted_start
        self.over_ticks += self._visit(state) > OVERSHOOT_LIMIT_DEGREES

    COUNTERS = ('ticks', 'active_ticks', 'starts', 'ends', 'over_ticks')

    def snapshot(self):
        return {k: v for k, v in vars(self).items() if k != 'course'}

    def restore(self, saved):
        if not isinstance(saved, dict) or set(saved) != set(self.snapshot()):
            raise ValueError('Invalid line-metric snapshot fields')
        if (any(isinstance(saved[k], bool) or not isinstance(saved[k], int) or saved[k] < 0 for k in self.COUNTERS)
                or saved['active_ticks'] > saved['ticks'] or saved['over_ticks'] > saved['ticks']
                or not all(math.isfinite(saved[k]) for k in ('max_overshoot', 'min_speed', 'wasted', 'wasted_start'))
                or saved['wasted'] < 0 or not (math.isinf(saved['clearance']) or math.isfinite(saved['clearance']))
                or (saved['vertex'], saved['sign'], saved['exit_heading']) != (self.vertex, self.sign, self.exit_heading)):
            raise ValueError('Invalid line-metric snapshot values')
        for k, v in saved.items():
            setattr(self, k, v)

    def summary(self):
        return {'nitro_coverage': self.active_ticks / self.ticks if self.ticks else None, 'nitro_wasted_bottles': self.wasted,
                'drift_starts': self.starts, 'drift_ends': self.ends, 'max_overshoot_degrees': self.max_overshoot,
                'overshoot_over_10_seconds': self.over_ticks * self.dt, 'min_speed_kmh': self.min_speed,
                'apex_min_inner_clearance_metres': self.clearance if math.isfinite(self.clearance) else None}

"""Training objectives only; these values never change vehicle physics."""
import math

from .native import drift_sustain_ratio

NO_NITRO_PER_SECOND = .25
CORNER_DRIFT_PER_METRE = .02
CORNER_GATHER_PER_TANK = 2.
CORNER_GATHER_MAX_TANKS = 2.
CORNER_GATHER_TANKS_PER_METRE = .04
CORNER_ZONE_METRES = 35.
APEX_ZONE_METRES = 10.
SLIP_MARGIN_RADIANS = math.radians(2)
SLIP_WINDOW_RADIANS = math.radians(12)
REWARD_KEYS = ('progress', 'time', 'no_nitro', 'corner_drift', 'corner_gather', 'reverse', 'collision', 'finish', 'failure')


def sharp_corner_gather_credit(course, projection, previous, state, params, credit, moved, paid):
    """New usable tank-equivalents at a legal, forward, first-visited corner step.

    Caller validates route movement before this query and owns per-corner budgets.
    Pending/gauge/collected potential avoids paying twice on native settlement.
    Stock/usage are deliberately excluded from the potential: gifts/spending
    never count as earning. Full-slot and wasted gathering earns nothing.
    """
    if credit <= 0 or moved <= 0 or not previous['grounded'] or not state['grounded']:
        return None, 0.
    vx, vz = state['velocity']['x'], state['velocity']['z']
    if vx * math.sin(projection.heading) + vz * math.cos(projection.heading) <= 0:
        return None, 0.
    used = state['nitroUsed'] - previous['nitroUsed']
    if ((previous['nitroStock'] >= params['nitroSlots'] and used <= 0)
            or state['nitroWasted'] > previous['nitroWasted']):
        return None, 0.
    capacity = params['driftMaxGauge'] - params['driftGaugeMinus']

    def carried(s):
        return min(capacity, max(0., s['nitroGauge'] + max(0., s['nitroPending']))) / capacity

    earned = state['nitroCollected'] - previous['nitroCollected'] + carried(state) - carried(previous)
    if earned <= 0:
        return None, 0.
    for i, (s, _) in enumerate(course.right_angle_corners):
        offset = (projection.s - s + course.length / 2) % course.length - course.length / 2
        if abs(offset) <= CORNER_ZONE_METRES:
            tanks = min(earned, CORNER_GATHER_TANKS_PER_METRE * min(credit, moved),
                        max(0., CORNER_GATHER_MAX_TANKS - paid[i]))
            return i, tanks
    return None, 0.


def minimum_sustain_angle(speed):
    """Mature low-angle, released-I drift: |side * speed / forward| > native cutoff.

    This is the instantaneous keep-drift boundary, not a guarantee that an
    uncontrolled vehicle will hold the same angle over subsequent steps.
    """
    return math.atan2(drift_sustain_ratio, max(0., speed))


def nitro_inactive_penalty(previous, command, dt, boost_duration):
    # The native force step consumes pre-step clocks. Newly gathered nitro at
    # the END of this tick must not count as propulsion during this tick.
    active = not command['brake'] and (previous['boostRemaining'] > 0 or
             (command['boost'] and previous['nitroStock'] > 0 and boost_duration > 0))
    return 0. if active else -NO_NITRO_PER_SECOND * dt


def sharp_corner_drift_bonus(course, projection, previous, state, credit, moved,
                             drift_pressed, protected_seconds, minimum_speed):
    """Pay bounded NEW progress on a small-angle out-in-out drag-drift line."""
    if (credit <= 0 or moved <= 0 or drift_pressed or not state['grounded']
            or not previous['grounded'] or state['phase'] not in ('slip', 'released')
            or previous['phase'] not in ('slip', 'released') or not state['forceSlip']
            or state['driftTime'] <= protected_seconds):
        return 0.
    vx, vz = state['velocity']['x'], state['velocity']['z']
    sine, cosine = math.sin(state['heading']), math.cos(state['heading'])
    forward, lateral = vx * sine + vz * cosine, vx * cosine - vz * sine
    speed = math.hypot(vx, vz)
    if forward <= 0 or speed <= minimum_speed:
        return 0.
    slip = abs(math.atan2(lateral, forward))
    lower = minimum_sustain_angle(speed)
    excess = slip - lower
    if excess <= 0 or excess >= SLIP_WINDOW_RADIANS:
        return 0.
    angle_score = min(excess / SLIP_MARGIN_RADIANS,
                      (SLIP_WINDOW_RADIANS - excess) / (SLIP_WINDOW_RADIANS - SLIP_MARGIN_RADIANS))
    best_line_score = 0.
    for s, turn in course.right_angle_corners:
        offset = (projection.s - s + course.length / 2) % course.length - course.length / 2
        if abs(offset) > CORNER_ZONE_METRES or state['yawRate'] * turn <= 0:
            continue
        fraction = max(0., (abs(offset) - APEX_ZONE_METRES) / (CORNER_ZONE_METRES - APEX_ZONE_METRES))
        smooth = fraction * fraction * (3 - 2 * fraction)
        # Incoming/outgoing outer lane -> inside apex -> outer lane.
        target = (-.5 + smooth) * course.half_width
        # Positive native heading turn is right; outside is left in this case.
        outside_lateral = projection.lateral * (-1 if turn > 0 else 1)
        score = max(0., 1 - abs(outside_lateral - target) / (.45 * course.half_width))
        best_line_score = max(best_line_score, score)
    # Projection can jump at a sharp miter; never treat that as physical distance.
    return CORNER_DRIFT_PER_METRE * min(credit, moved) * angle_score * best_line_score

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
REWARD_KEYS = ('progress', 'time', 'no_nitro', 'corner_drift', 'corner_gather', 'reverse', 'collision', 'finish', 'failure', 'racing_line', 'drift_control', 'drift_hold', 'wall_near')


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


def minimum_sustain_angle(exit_angle):
    """Necessary lower bound for mature drift, not a sufficient keep condition.

    Native sideSlip is normalized: ratio=abs(tan(slip)), independent of speed.
    Above exitAngle the conditional branch still needs appropriate steering/yaw
    and prior slip. Above atan(ratio cutoff) a separate unconditional branch
    applies. Actual native phase/history must confirm every rewarded step.
    """
    return min(exit_angle,math.atan(drift_sustain_ratio))


def nitro_inactive_penalty(previous, command, dt, boost_duration):
    # The native force step consumes pre-step clocks. Newly gathered nitro at
    # the END of this tick must not count as propulsion during this tick.
    active = not command['brake'] and (previous['boostRemaining'] > 0 or
             (command['boost'] and previous['nitroStock'] > 0 and boost_duration > 0))
    return 0. if active else -NO_NITRO_PER_SECOND * dt


def sharp_corner_drift_bonus(course, projection, previous, state, credit, moved,
                             drift_pressed, protected_seconds, minimum_speed, exit_angle):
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
    lower = minimum_sustain_angle(exit_angle)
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


REWARD_PRESETS = ('gather', 'dense', 'dense_wall')


def corner_line_score(course, projection):
    """Out-in-out quality and nearest sharp corner offset, independent of drift."""
    for s, turn in course.right_angle_corners:
        offset = (projection.s - s + course.length / 2) % course.length - course.length / 2
        if abs(offset) <= CORNER_ZONE_METRES:
            fraction = max(0., (abs(offset) - APEX_ZONE_METRES) / (CORNER_ZONE_METRES - APEX_ZONE_METRES))
            smooth = fraction * fraction * (3 - 2 * fraction)
            target = (-.5 + smooth) * course.half_width
            lateral = projection.lateral * (-1 if turn > 0 else 1)
            return max(0., 1 - abs(lateral - target) / (.45 * course.half_width)), offset, lateral-target
    return 0., None, None


def exploration_bonuses(preset, course, projection, state, credit, moved, protected_seconds, minimum_speed, drift_pressed, exit_angle):
    if preset == 'gather' or credit <= 0 or moved <= 0 or not state['grounded']:
        return 0., 0.
    line, offset, _ = corner_line_score(course, projection)
    if offset is None:
        return 0., 0.
    vx, vz = state['velocity']['x'], state['velocity']['z']
    if vx * math.sin(projection.heading) + vz * math.cos(projection.heading) <= 0:
        return 0., 0.
    distance = min(credit, moved)
    line_bonus = .025 * distance * line
    if state['phase'] == 'grip' or math.hypot(vx,vz) <= minimum_speed:
        return line_bonus, 0.
    sine, cosine = math.sin(state['heading']), math.cos(state['heading'])
    forward, side = vx*sine + vz*cosine, vx*cosine-vz*sine
    if forward <= 0:
        return line_bonus, 0.
    angle = abs(math.atan2(side,forward))
    lower = minimum_sustain_angle(exit_angle)
    protected = state['driftTime'] <= protected_seconds
    if protected:
        # Native slip must actually develop; pressing I alone never pays.
        phase_score = .25 if angle > math.radians(.5) else 0.
    else:
        phase_score = 1. if not drift_pressed and state['phase'] in ('slip','released') and state['forceSlip'] and angle > lower else 0.
    angle_score = math.exp(-(max(0.,angle-lower-SLIP_MARGIN_RADIANS)/math.radians(30))**2)
    return line_bonus, .025 * distance * phase_score * angle_score


def drift_hold_cost(preset, course, projection, state, drift_pressed, protected_seconds, dt):
    if (preset != 'gather' and drift_pressed and state['grounded'] and state['phase']=='held'
            and state['driftTime'] > protected_seconds and corner_line_score(course,projection)[1] is not None):
        return -.5 * dt
    return 0.


def wall_clearance(course, state, collider):
    """Planar yaw-box clearance proxy, not an impact detector or physics solver."""
    import numpy as np
    point=np.array((state['position']['x'],state['position']['z']))
    front=np.array((math.sin(state['heading']),math.cos(state['heading'])))
    right=np.array((front[1],-front[0]))
    hx,hz=collider['size'][0]/2,collider['size'][2]/2
    gaps=[]
    for ring in (course.inner,course.outer):
        edges=np.roll(ring,-1,axis=0)-ring
        t=np.clip(np.sum((point-ring)*edges,axis=1)/np.sum(edges*edges,axis=1),0,1)
        residual=point-ring-t[:,None]*edges
        distances=np.linalg.norm(residual,axis=1);index=int(np.argmin(distances));distance=float(distances[index])
        if distance < 1e-9:
            gaps.append(-max(hx,hz));continue
        normal=residual[index]/distance
        extent=abs(float(np.dot(normal,right)))*hx + abs(float(np.dot(normal,front)))*hz
        gaps.append(distance-extent)
    return min(gaps)


def wall_proximity_cost(preset, course, state, collider, dt):
    if preset != 'dense_wall' or not state['grounded']:
        return 0.
    gap=wall_clearance(course,state,collider)
    return -2. * dt * min(1.,max(0.,(.3-gap)/.3))

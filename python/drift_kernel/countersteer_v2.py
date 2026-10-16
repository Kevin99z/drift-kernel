"""Countersteer straightening skill v2: one open-loop opposite+I hold, then a short neutral.

v1 graded terminal speed only, from synthetic first drifts under continuous nitro (45-80 m/s).
Speed alone is gameable at canal speeds: a 1-3 tick tap flips the drift to the other side and
keeps more speed without straightening anything. v2 grades speed only among straightened
outcomes and covers real canal speeds, nitro on or off and rapid-retrigger drifts.

Control returns after NEUTRAL_TICKS (the human re-steers ~0.2s after release), but candidates
are scored SCORE_TICKS after release with neutral steering continued: the counter-yaw left by a
long hold swings the body past straight and costs speed after the hand-back. Native forces unchanged.
"""
import copy
import math

import numpy as np

from .countersteer import slip_angle

DURATIONS_TICKS = tuple(range(1, 61))
NEUTRAL_TICKS = 12
SCORE_TICKS = 30
ALIGN_SLIP_DEGREES = 5.
ALIGN_YAW_DEGREES = 20.
UNALIGNED_PENALTY_KMH = 50.
OBSERVATION_NAMES = ('slip_sin', 'slip_cos', 'yaw_rate', 'speed', 'nitro_remaining', 'drift_time',
                     'total_drift_time', 'rapid_trigger')
# Controlled starts; the real-state pool may lie outside, availability is the union recorded at export.
CONTROLLED = {'angle_degrees': (8., 65.), 'relative_yaw_degrees': (-90., 150.), 'speed_mps': (45., 95.)}


def protected_seconds(state, params):
    trigger = .17000000178813934 if state['triggerType'] in (2, 4) else params['triggerDuration']
    return trigger + params['minDriftDuration']


def mature(state, params):
    """Same eligibility as the corner wrapper: a protected, native force-slip drift with a known side."""
    return bool(state['grounded'] and state['phase'] in ('slip', 'released', 'held') and state['forceSlip']
                and state['driftTime'] > protected_seconds(state, params) and state.get('lastDriftSteer', 0) in (-1, 1))


def observation(state, turn, params):
    angle = slip_angle(state)
    return np.asarray([math.sin(-turn * angle), math.cos(angle), turn * state['yawRate'] / 3.,
                       math.hypot(state['velocity']['x'], state['velocity']['z']) / 100.,
                       state['boostRemaining'] / params['boostDuration'], state['driftTime'] / 3.,
                       state['totalDriftTime'] / 3., float(state['triggerType'] in (3, 4))], dtype=np.float32)


def trial(sim, state, turn, hold_ticks, frames=None):
    """Native rollout of one candidate: opposite+I for hold_ticks, then SCORE_TICKS of neutral without I."""
    if turn not in (-1, 1) or hold_ticks not in DURATIONS_TICKS:
        raise ValueError('Invalid countersteer trial')
    sim.restore(copy.deepcopy(state)); s = state; returning = 0
    for tick in range(hold_ticks + SCORE_TICKS):
        held = tick < hold_ticks
        result = sim.step({'throttle': True, 'brake': False, 'steer': -turn if held else 0, 'drift': held,
                           'boost': False, 'smallBoost': False}, 1)
        s = result['state']; returning += int(held and result['telemetry']['driftReturning'])
        if frames is not None: frames.append(copy.deepcopy(s))
    slip = math.degrees(slip_angle(s)); yaw = math.degrees(s['yawRate'])
    aligned = bool(s['grounded'] and s['phase'] == 'grip' and abs(slip) <= ALIGN_SLIP_DEGREES and abs(yaw) <= ALIGN_YAW_DEGREES)
    speed = math.hypot(s['velocity']['x'], s['velocity']['z']) * 3.6
    return {'hold_ticks': hold_ticks, 'speed_kmh': speed, 'slip_degrees': slip, 'yaw_degrees': yaw, 'phase': s['phase'],
            'aligned': aligned, 'native_return_ticks': returning,
            'score': speed if aligned else speed - UNALIGNED_PENALTY_KMH - abs(slip)}


def oracle(sim, state, turn):
    """All candidate outcomes; scores rank straightened outcomes by speed, the rest far below by slip."""
    return [trial(sim, state, turn, hold) for hold in DURATIONS_TICKS]


def controlled_state(blank, rng, params):
    """Synthetic mature drift on flat ground: first drift or rapid retrigger, nitro on or off."""
    angle = math.radians(rng.uniform(*CONTROLLED['angle_degrees'])); speed = rng.uniform(*CONTROLLED['speed_mps'])
    turn = int(rng.choice((-1, 1))); yaw = turn * math.radians(rng.uniform(*CONTROLLED['relative_yaw_degrees']))
    rapid = rng.random() < .5
    state = copy.deepcopy(blank)
    state.update(triggerType=3. if rapid else 1.)
    drift_time = protected_seconds(state, params) + rng.uniform(.05, .8 if rapid else 1.2)
    boost = rng.uniform(0, params['boostDuration']) if rng.random() < .5 else 0.
    state.update(heading=turn * angle, velocity={'x': 0., 'z': float(speed)}, yawRate=yaw, phase='released',
                 driftTime=drift_time, totalDriftTime=drift_time if rapid else max(drift_time, rng.uniform(drift_time, 2.5)),
                 forceSlip=True, ahead=False, previousTrigger=False, lastDriftSteer=float(turn), driftDirection=float(turn),
                 returnDirection=float(turn), previousSteer=float(turn), previousDrift=False, returnProtectLatched=False,
                 hasTriggerCuttingOper=False, previousSlipAngle=-turn * angle, previousSideSlip=-turn * math.sin(angle),
                 previousVelocityRatio=abs(math.tan(angle)), nitroStock=0., boostRemaining=boost, startBoostRemaining=0.,
                 timeSinceDriftEnd=.2 if rapid else 1000000., lastDriftWasBroken=False)
    return state, turn


def perturbed_state(entry, rng):
    """Real mature drift with a small speed scale and yaw offset; slip and drift history stay the human's."""
    state = copy.deepcopy(entry['state']); turn = entry['turn']; scale = rng.uniform(.94, 1.06)
    state['velocity'] = {k: v * scale for k, v in state['velocity'].items()}
    state['yawRate'] += turn * math.radians(rng.uniform(-20, 20))
    return state, turn

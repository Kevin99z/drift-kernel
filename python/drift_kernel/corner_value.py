"""Real-kernel value of a corner exit: seconds to cover a fixed straight afterwards.

The continuation runs the unchanged kernel on flat ground: throttle, nitrogen held,
no drift, heading steered onto the exit straight. Exit speed, remaining boost, stored
bottles, unsettled gauge (via native grip auto-gather) and exit attitude are all priced
by physics rather than hand-set weights. Walls are absent, so exit position is not priced.
"""
import copy
import math

from .native import Simulation

CONTINUATION_METRES = 600.
CONTINUATION_LIMIT_TICKS = 3600
REFERENCE_SPEED = 35.  # right-angle start speed; the reference carries no nitro


class ExitValue:
    def __init__(self, config, initial):
        self.sim = Simulation({**config, 'dt': 1/60}, legacy=True)
        reference = copy.deepcopy(initial)
        reference.pop('groundContact', None)
        reference.update(position={'x': 0., 'z': 0.}, heading=0., velocity={'x': 0., 'z': REFERENCE_SPEED},
                         trackHeight=0., height=0., verticalVelocity=0., grounded=True, pitch=0., targetPitch=0.,
                         roll=0., yawRate=0., nitroStock=0., nitroGauge=0., nitroPending=0.)
        self.reference_seconds = self.seconds(reference, 0.)

    def seconds(self, state, heading):
        """Seconds until the car has advanced CONTINUATION_METRES along `heading`."""
        sim = self.sim
        sim.restore(state)
        s = sim.snapshot()
        x0, z0 = s['position']['x'], s['position']['z']
        dx, dz = math.sin(heading), math.cos(heading)
        before = 0.
        for tick in range(1, CONTINUATION_LIMIT_TICKS + 1):
            error = (heading - s['heading'] + math.pi) % (2 * math.pi) - math.pi - .15 * s['yawRate']
            steer = 1 if error > .03 else -1 if error < -.03 else 0
            s = sim.step({'throttle': True, 'steer': steer, 'brake': False, 'drift': False,
                          'boost': True, 'smallBoost': True}, 1)['state']
            after = (s['position']['x'] - x0) * dx + (s['position']['z'] - z0) * dz
            if after >= CONTINUATION_METRES:
                return (tick - 1 + (CONTINUATION_METRES - before) / (after - before)) / 60
            before = after
        return CONTINUATION_LIMIT_TICKS / 60

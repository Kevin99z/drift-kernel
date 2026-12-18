import copy
import math
import unittest

from drift_kernel.corner_value import ExitValue
from drift_kernel.env import DriftEnv
from test_batch_env import fixture


class CornerRaceObjectiveTests(unittest.TestCase):
    def test_exit_value_prices_speed_and_stored_nitro(self):
        config = fixture()
        env = DriftEnv(config, stage="right_angle")
        self.addCleanup(env.close)
        env.reset(seed=0, options={"randomize": False})
        state = env.state
        heading = state["heading"]
        value = ExitValue(config, state)
        slow=value.seconds(state,heading)
        fast=copy.deepcopy(state);fast['velocity']={k:v*1.5 for k,v in state['velocity'].items()}
        stocked=copy.deepcopy(state);stocked['nitroStock']=2.
        self.assertLess(value.seconds(fast,heading),slow);self.assertLess(value.seconds(stocked,heading),slow)
        self.assertTrue(math.isfinite(value.reference_seconds))

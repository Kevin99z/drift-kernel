"""Optional differential checks from an ignored, locally exported TS trace."""
import json
import math
import os
from pathlib import Path
import unittest

from drift_kernel.native import Simulation


EXACT_NUMBERS = {
    "tick", "landings", "retriggers", "nitroStock", "nitroCollected", "nitroUsed",
    "nitroWasted", "smallBoostUsed", "nitroReverseBonuses", "startBoostUsed",
    "smallBoostChain", "startBoostStep", "triggerType", "trackMechanismCount",
    "forcePathRevision", "count", "nitroLastDirection", "previousSteer",
    "driftDirection", "lastDriftSteer", "returnSteer", "returnDirection",
    "lastReleaseDriftDirection", "smallBoostReleaseSteer",
}


class PrivateInteropTests(unittest.TestCase):
    def test_exported_typescript_trace(self):
        configured = os.environ.get("DRIFT_INTEROP_PATH")
        path = Path(configured) if configured is not None else (
            Path(__file__).resolve().parents[2] / ".local" / "python-interop.json")
        if not path.is_file() and configured is None:
            self.skipTest("No local private TS fixture; export .local/python-interop.json")
        # An explicitly configured missing or malformed file is a real failure.
        with path.open(encoding="utf-8") as source:
            fixtures = json.load(source)["fixtures"]
        self.assertTrue(fixtures, "Interop fixture must contain traces")
        total_steps = 0
        max_position_error = 0.0

        def compare(actual, expected, location, name=""):
            if isinstance(expected, dict):
                self.assertIsInstance(actual, dict, location)
                # TS omits these optional state values until used; native full
                # snapshots carry their zero defaults for restoration.
                optional_defaults = {"y", "forcePathRevision", "trackMechanismCount"} if location.endswith(".state") else set()
                extras = set(actual).difference(expected)
                self.assertFalse(extras.difference(optional_defaults), location)
                self.assertTrue(set(expected).issubset(actual), location)
                for key in extras:
                    self.assertEqual(actual[key], 0, f"{location}.{key}")
                for key in expected:
                    compare(actual[key], expected[key], f"{location}.{key}", key)
            elif isinstance(expected, list):
                self.assertIsInstance(actual, list, location)
                self.assertEqual(len(actual), len(expected), location)
                for i, value in enumerate(expected):
                    compare(actual[i], value, f"{location}[{i}]")
            elif isinstance(expected, bool):
                self.assertIs(type(actual), bool, location)
                self.assertEqual(actual, expected, location)
            elif isinstance(expected, (int, float)):
                self.assertIsInstance(actual, (int, float), location)
                self.assertTrue(math.isfinite(actual) and math.isfinite(expected), location)
                if name in EXACT_NUMBERS:
                    self.assertEqual(actual, expected, location)
                else:
                    error = actual - expected
                    if name in {"heading", "slipAngle", "previousSlipAngle"}:
                        error = math.remainder(error, 2 * math.pi)
                    self.assertLessEqual(abs(error), 1e-7 + 1e-8 * abs(expected), location)
            else:
                self.assertEqual(actual, expected, location)

        for fixture in fixtures:
            config = fixture["config"]
            expected = fixture["expected"]
            sim = Simulation(config, triangles=config.get("triangles"),
                             layers=config.get("layers", []),
                             assist_ranges=config.get("assistRanges", []),
                             smart_assist=config.get("smartAssist", False))
            self.assertEqual(len(config["inputs"]), len(expected["states"]), fixture["name"])
            self.assertEqual(len(config["inputs"]), len(expected["telemetry"]), fixture["name"])
            for index, action in enumerate(config["inputs"]):
                result = sim.step(action)
                label = f"{fixture['name']} step {index + 1}"
                compare(result["state"], expected["states"][index], label + ".state")
                compare(result["telemetry"], expected["telemetry"][index], label + ".telemetry")
                p, q = result["state"]["position"], expected["states"][index]["position"]
                max_position_error = max(max_position_error, math.hypot(p["x"] - q["x"], p["z"] - q["z"]))
                total_steps += 1
        print(f"TS/Python parity: {len(fixtures)} traces, {total_steps} steps, "
              f"max position error {max_position_error:.3g}")


if __name__ == "__main__":
    unittest.main()

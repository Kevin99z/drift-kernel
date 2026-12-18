"""Binding contract tests against the real persistent C++ simulation."""
import copy
import importlib.util
import math
import tempfile
import threading
import unittest
from pathlib import Path


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("drift_kernel"), "Python binding is missing")
        from drift_kernel.native import Simulation
        from drift_kernel.config import synthetic_config
        self.Simulation = Simulation
        self.config = synthetic_config()

    def action(self, **changes):
        return {"throttle": True, "brake": False, "steer": 0, "drift": False,
                "boost": False, "smallBoost": False, **changes}

    def test_step_persists_and_restore_replays_exactly(self):
        sim = self.Simulation(self.config)
        initial = sim.snapshot()
        first = sim.step(self.action(), 12)
        self.assertEqual(first["state"]["tick"], 12)
        self.assertGreater(first["state"]["position"]["z"], 0)
        self.assertGreater(first["telemetry"]["speed"], 0)
        saved = sim.snapshot()
        continuation = sim.step(self.action(steer=1, drift=True), 20)
        sim.restore(saved)
        self.assertEqual(sim.step(self.action(steer=1, drift=True), 20), continuation)
        sim.restore(initial)
        self.assertEqual(sim.snapshot(), initial)

    def test_equipment_and_motion_survive_50hz_restore(self):
        self.config["dt"] = 1 / 50
        self.config["parameters"].update(kartExceed=3, petExceed=2)
        sim = self.Simulation(self.config)
        sim.restore({**sim.snapshot(), "kartExceedGauge": .4, "petExceedStock": 6})
        sim.step(self.action(boostCommands=["kartExceed", "petExceed"]))
        saved = sim.snapshot()
        self.assertAlmostEqual(saved["kartExceedRemaining"], .38)
        self.assertEqual(saved["petExceedStock"], 6)
        self.assertIn("motionSamples", saved)
        continuation = sim.step(self.action(steer=-1, drift=True), 23)
        sim.restore(saved)
        self.assertEqual(sim.step(self.action(steer=-1, drift=True), 23), continuation)
        released = sim.step(self.action(boostCommands=["petExceed"]))["state"]
        self.assertEqual(released["petExceedStock"], 5)
        self.assertAlmostEqual(released["petExceedRemaining"], .48)
        self.assertEqual(sim.step(self.action(brake=True))["state"]["petExceedRemaining"], 0)

    def test_explicit_empty_world_falls_while_no_world_has_analytic_ground(self):
        analytic = self.Simulation(self.config)
        empty = self.Simulation(self.config, triangles=[])
        analytic_state = analytic.step(self.action(), 10)["state"]
        empty_state = empty.step(self.action(), 10)["state"]
        self.assertTrue(analytic_state["grounded"])
        self.assertEqual(analytic_state["height"], 0)
        self.assertFalse(empty_state["grounded"])
        self.assertLess(empty_state["height"], 0)
        self.assertLess(empty_state["verticalVelocity"], 0)

    def test_instances_own_configuration_state_and_snapshots(self):
        first = self.Simulation(self.config)
        second = self.Simulation(self.config)
        self.config["parameters"]["driveForce"] = 0
        saved = first.snapshot()
        saved["position"]["z"] = 999
        first.step(self.action(), 5)
        self.assertGreater(first.snapshot()["position"]["z"], 0)
        self.assertEqual(second.snapshot()["position"]["z"], 0)

    def test_brake_changes_physics_and_held_nitro_reuses_after_expiry(self):
        sim = self.Simulation(self.config)
        sim.restore({"velocity": {"x": 0, "z": 10}, "nitroStock": 2})
        braking = sim.step(self.action(brake=True))
        self.assertLess(braking["state"]["velocity"]["z"], 10)
        sim.restore({"nitroStock": 2})
        first = sim.step(self.action(boost=True))["state"]
        self.assertEqual((first["nitroStock"], first["nitroUsed"]), (1, 1))
        held = sim.step(self.action(boost=True), 60)["state"]
        self.assertEqual((held["nitroStock"], held["nitroUsed"]), (0, 2))

    def test_small_boost_requires_a_new_press(self):
        sim = self.Simulation(self.config)
        sim.restore({"smallBoostReadyRemaining": 1, "previousSmallBoost": True})
        self.assertEqual(sim.step(self.action(smallBoost=True))["state"]["smallBoostUsed"], 0)
        sim.step(self.action(smallBoost=False))
        self.assertEqual(sim.step(self.action(smallBoost=True))["state"]["smallBoostUsed"], 1)

    def test_start_boost_and_full_contact_snapshot(self):
        floor = [-20, 0, -20, -20, 0, 20, 20, 0, 20,
                 -20, 0, -20, 20, 0, 20, 20, 0, -20]
        sim = self.Simulation(self.config, triangles=floor,
                              layers=[{"offset": 0, "count": 18, "layer": 13}])
        sim.start_boost(2)
        self.assertEqual(sim.snapshot()["startBoostUsed"], 1)
        sim.step(self.action())
        saved = sim.snapshot()
        self.assertEqual(saved["groundContact"]["count"], 4)
        self.assertEqual(len(saved["groundContact"]["points"]), 4)
        self.assertEqual(saved["groundContact"]["normal"], [0, 1, 0])
        self.assertEqual(saved["pitch"], 0)
        sim.restore(saved)
        self.assertEqual(sim.snapshot(), saved)
        hit = sim.raycast([0, 2, 0], [0, -1, 0], 3, 1 << 13)
        self.assertEqual(hit["point"], [0, 0, 0])
        self.assertEqual(hit["distance"], 2)
        self.assertIsNone(sim.raycast([0, 2, 0], [0, 1, 0], 3, 1 << 13))

    def test_rejects_invalid_inputs_before_mutating(self):
        sim = self.Simulation(self.config)
        initial = sim.snapshot()
        for action in [self.action(steer=2), self.action(steer=float("nan")),
                       self.action(brake=1), {"steer": 0}]:
            with self.subTest(action=action), self.assertRaises((ValueError, TypeError)):
                sim.step(action)
        for steps in [0, -1, 65537, 1.5, True]:
            with self.subTest(steps=steps), self.assertRaises((ValueError, TypeError)):
                sim.step(self.action(), steps)
        for state in [{"velocity": {"x": float("inf"), "z": 0}},
                      {"phase": "bad"}, {"previousSteer": 2}, {"nitroStock": -1},
                      {"groundContact": {}}, {"forcePath": None}]:
            with self.subTest(state=state), self.assertRaises((ValueError, TypeError)):
                sim.restore(state)
        self.assertEqual(sim.snapshot(), initial)

    def test_rejects_bad_config_and_geometry(self):
        for field, value in [("mass", 0), ("driveForce", float("nan")), ("nitroSlots", 1.5)]:
            config = copy.deepcopy(self.config)
            config["parameters"][field] = value
            with self.subTest(field=field), self.assertRaises((ValueError, TypeError)):
                self.Simulation(config)
        with self.assertRaises((ValueError, TypeError)):
            self.Simulation(self.config, [0] * 8)
        with self.assertRaises((ValueError, TypeError)):
            self.Simulation(self.config, [0] * 9, [{"offset": 1, "count": 9, "layer": 13}])
        config = copy.deepcopy(self.config)
        config["profile"]["curves"]["example"] = [
            {"time": 1, "value": 0, "inSlope": 0, "outSlope": 0},
            {"time": 0, "value": 0, "inSlope": 0, "outSlope": 0}]
        with self.assertRaises(ValueError):
            self.Simulation(config)

    def test_long_trace_stays_finite(self):
        sim = self.Simulation(self.config)
        for i in range(300):
            result = sim.step(self.action(steer=(i // 40) % 3 - 1, drift=i % 80 < 50,
                                          boost=i % 100 < 30, smallBoost=i % 29 == 0), 3)
        def finite(value):
            if isinstance(value, dict):
                return all(finite(v) for v in value.values())
            if isinstance(value, list):
                return all(finite(v) for v in value)
            return not isinstance(value, float) or math.isfinite(value)
        self.assertTrue(finite(result))
        self.assertEqual(result["state"]["tick"], 900)

    def test_same_simulation_serializes_concurrent_steps(self):
        sim = self.Simulation(self.config)
        errors = []
        def worker():
            try:
                for _ in range(30):
                    sim.step(self.action(), 5)
                    sim.snapshot()
            except Exception as error:
                errors.append(error)
        threads = [threading.Thread(target=worker) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
            self.assertFalse(thread.is_alive(), "Native GIL/mutex deadlock")
        self.assertEqual(errors, [])
        self.assertEqual(sim.snapshot()["tick"], 600)

    def test_load_private_config_file(self):
        import json
        from drift_kernel.config import load_config
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text(json.dumps(self.config))
            self.assertEqual(load_config(path), self.config)


if __name__ == "__main__":
    unittest.main()

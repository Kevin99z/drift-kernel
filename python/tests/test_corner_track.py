import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from drift_kernel.config import synthetic_config
from drift_kernel.course import Course
from drift_kernel.env import DriftEnv
from drift_kernel.native import Simulation
from drift_kernel.track import CornerTrack


def write_bundle(folder, splits=('train', 'train', 'validation')):
    """Authored rectangle rings with grip entries 100m before its first corner, moving along the lane."""
    course = Course.canal_rectangle()
    vertex, _ = course.right_angle_corners[0]
    blank = Simulation({**synthetic_config(), 'dt': 1 / 60}).snapshot()
    entries = []
    for k, split in enumerate(splits):
        point = course.sample(vertex - 100 - 5 * k)
        state = copy.deepcopy(blank); state.pop('groundContact', None)
        state.update(position={**state['position'], 'x': point.x, 'z': point.z}, heading=point.heading,
                     velocity={**state['velocity'], 'x': 30 * math.sin(point.heading), 'z': 30 * math.cos(point.heading)},
                     nitroStock=1., nitroGauge=1000. * k)
        entries.append({'corner_index': 0, 'source_tick': k, 'split': split, 'state': state})
    bundle = {'schema': 1, 'name': 'fixture_rectangle', 'centerline': course.centerline.tolist(), 'inner': course.inner.tolist(),
              'outer': course.outer.tolist(), 'corners': [list(c) for c in course.right_angle_corners],
              'start_pose': list(course.start_pose), 'exit_metres': 120., 'entries': entries}
    path = Path(folder) / 'track.json'; path.write_text(json.dumps(bundle))
    return path


class CornerTrackTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(); self.addCleanup(self.folder.cleanup)
        self.track = CornerTrack.load(write_bundle(self.folder.name))

    def test_rings_rebuild_the_authored_mesh_exactly(self):
        course = Course.canal_rectangle()
        rebuilt = Course.from_rings(course.centerline, course.inner, course.outer, course.right_angle_corners, course.start_pose)
        self.assertEqual(rebuilt.triangles, course.triangles)
        self.assertEqual(rebuilt.layers, course.layers)
        reversed_rings = Course.from_rings(course.centerline[::-1], course.outer[::-1], course.inner[::-1],
                                           [(0., math.pi / 2)], course.start_pose)
        floor = np.asarray(reversed_rings.triangles[:reversed_rings.layers[0]['count']]).reshape(-1, 3, 3)
        normals = np.cross(floor[:, 1] - floor[:, 0], floor[:, 2] - floor[:, 0])
        self.assertTrue((normals[:, 1] > 0).all(), 'clockwise rings still get upward floor normals')

    def test_fixed_reset_restores_the_recorded_entry(self):
        env = DriftEnv(synthetic_config(), stage='right_angle', track=self.track); self.addCleanup(env.close)
        _, info = env.reset(seed=1, options={'randomize': False, 'entry_index': 2})
        entry = self.track.entries[2]['state']
        self.assertEqual(info['entry_index'], 2)
        self.assertAlmostEqual(env.state['position']['x'], entry['position']['x'])
        self.assertAlmostEqual(env.state['nitroGauge'], entry['nitroGauge'])
        vertex = self.track.course.right_angle_corners[0][0]
        self.assertAlmostEqual((env.start_s + env.segment_goal) % env.course.length, vertex + 120., places=6)

    def test_randomized_resets_draw_training_entries_only(self):
        env = DriftEnv(synthetic_config(), stage='right_angle', track=self.track); self.addCleanup(env.close)
        seen = {env.reset(seed=seed)[1]['entry_index'] for seed in range(40)}
        self.assertEqual(seen, set(self.track.indices('train')))

    def test_track_identity_and_entry_survive_snapshots(self):
        plain = DriftEnv(synthetic_config(), stage='right_angle'); self.addCleanup(plain.close)
        env = DriftEnv(synthetic_config(), stage='right_angle', track=self.track); self.addCleanup(env.close)
        self.assertNotEqual(plain.environment_hash, env.environment_hash)
        env.reset(seed=3, options={'entry_index': 1}); saved = env.snapshot()
        env.reset(seed=4, options={'entry_index': 0}); env.restore(saved)
        self.assertEqual(env.entry_index, 1)
        saved['entry_index'] = 99
        with self.assertRaisesRegex(ValueError, 'entry'):env.restore(saved)
        with self.assertRaisesRegex(ValueError, 'course'):DriftEnv(synthetic_config(), course=Course.canal_rectangle(), track=self.track)


if __name__ == '__main__':
    unittest.main()

"""Geometric contracts for the authored course, independent of vehicle physics."""
import math
import unittest
from dataclasses import FrozenInstanceError

import numpy as np

from drift_kernel.course import Course


class CourseTests(unittest.TestCase):
    def setUp(self):
        self.course = Course.canal_rectangle()

    def test_default_lane_matches_the_canal_reference_and_legacy_is_explicit(self):
        self.assertEqual(self.course.half_width,18.)
        self.assertAlmostEqual(self.course.distance_to_edges(0.,-250.)[0],18.)
        legacy=Course.canal_rectangle(width=20.)
        self.assertEqual(legacy.half_width,10.)
        np.testing.assert_array_equal(legacy.centerline,self.course.centerline)
        for width in (0.,-1.,64.,float('nan'),float('inf'),True):
            with self.assertRaises(ValueError):Course.canal_rectangle(width=width)

    def test_two_sharp_corners_and_two_rounded_corners(self):
        points = self.course.centerline
        edges = np.roll(points, -1, axis=0) - points
        lengths = np.linalg.norm(edges, axis=1)
        self.assertLessEqual(float(lengths.max()), 4.000001)
        directions = edges / lengths[:, None]
        turns = np.arccos(np.clip(np.sum(directions * np.roll(directions, 1, axis=0), axis=1), -1, 1))
        self.assertEqual(int(np.sum(turns > 1.5)), 2)
        self.assertGreater(int(np.sum((turns > .01) & (turns < .2))), 20)
        self.assertTrue(self.course.contains(118 + 32 / math.sqrt(2), -218 - 32 / math.sqrt(2)))
        self.assertTrue(self.course.contains(-118 - 32 / math.sqrt(2), 218 + 32 / math.sqrt(2)))
        self.assertGreater(self.course.length, 1500)

    def test_start_and_sample_wrap_face_native_positive_x(self):
        self.assertEqual(self.course.start_pose, (0.0, -250.0, math.pi / 2))
        point = self.course.sample(20)
        self.assertAlmostEqual(point.x, 20)
        self.assertAlmostEqual(point.z, -250)
        self.assertAlmostEqual(point.heading, math.pi / 2)
        wrapped = self.course.sample(self.course.length + 20)
        self.assertAlmostEqual(wrapped.x, point.x)
        self.assertAlmostEqual(wrapped.z, point.z)

    def test_polygon_containment_rejects_hole_and_outside(self):
        for point in [(0, -250), (150, 0), (0, 250), (-150, 0), (-156, -256), (156, 256)]:
            self.assertTrue(self.course.contains(*point), point)
        for point in [(0, 0), (0, -231), (0, -269), (200, 0), (175, -245)]:
            self.assertFalse(self.course.contains(*point), point)
        self.assertTrue(self.course.contains(0, -233, margin=.9))
        self.assertFalse(self.course.contains(0, -233, margin=1.1))
        self.assertFalse(self.course.contains(float('nan'), 0))

    def test_projections_keep_topology_and_wrap(self):
        start = self.course.project(3, -253)
        self.assertAlmostEqual(start.s, 3)
        self.assertAlmostEqual(start.lateral, 3)
        self.assertAlmostEqual(start.distance, 3)
        self.assertAlmostEqual(start.heading, math.pi / 2)
        before = self.course.project(-2, -250, hint=start.segment)
        self.assertAlmostEqual(before.s, self.course.length - 2)
        after = self.course.project(2, -250, hint=before.segment)
        self.assertAlmostEqual(after.s, 2)
        # A local hint must not jump to the opposite straight across the hole.
        local = self.course.project(0, 250, hint=start.segment)
        self.assertLess(local.s, 100)
        global_result = self.course.project(0, 250)
        self.assertLess(global_result.distance, 1e-8)

    def test_distances_are_to_actual_polygon_edges(self):
        inner, outer = self.course.distance_to_edges(0, -253)
        self.assertAlmostEqual(inner, self.course.half_width+3)
        self.assertAlmostEqual(outer, self.course.half_width-3)
        inner, outer = self.course.distance_to_edges(-150, -250)
        self.assertAlmostEqual(inner, math.sqrt(2)*self.course.half_width)
        self.assertAlmostEqual(outer, self.course.half_width)

    def test_gates_reject_reverse_and_outside_crossings(self):
        c = self.course
        self.assertEqual(c.gate_s[0], 0)
        self.assertTrue(np.all(np.diff(c.gate_s) > 0))
        self.assertLess(c.gate_s[-1], c.length)
        self.assertTrue(c.crosses_gate((-2, -250), (2, -250), 0))
        self.assertFalse(c.crosses_gate((2, -250), (-2, -250), 0))
        self.assertFalse(c.crosses_gate((-2, -280), (2, -280), 0))
        self.assertFalse(c.crosses_gate((-2, 250), (2, 250), 0))
        self.assertFalse(c.crosses_gate((-2, -250), (-1, -250), 0))
        self.assertFalse(c.crosses_gate((0, -250), (2, -250), 0))
        for index, s in enumerate(c.gate_s[1:], 1):
            point = c.sample(float(s))
            dx, dz = math.sin(point.heading), math.cos(point.heading)
            self.assertTrue(c.crosses_gate((point.x-dx, point.z-dz), (point.x+dx, point.z+dz), index))

    def test_mesh_is_closed_continuous_and_normals_face_driveable_space(self):
        c = self.course
        tris = np.asarray(c.triangles).reshape(-1, 3, 3)
        road_range, wall_range = c.layers
        self.assertEqual(road_range['offset'], 0)
        self.assertEqual(road_range['count'] + wall_range['count'], len(c.triangles))
        self.assertEqual(road_range['count'], wall_range['offset'])
        self.assertEqual([r['layer'] for r in c.layers], [13, 14])
        self.assertTrue(all(r['normalSign'] == 1 for r in c.layers))
        floor_count = road_range['count'] // 9
        normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        self.assertTrue(np.all(normals[:floor_count, 1] > 0))
        self.assertTrue(np.all(np.linalg.norm(normals, axis=1) > 1e-6))
        wall_normals = normals[floor_count:]
        self.assertTrue(np.all(np.abs(wall_normals[:, 1]) < 1e-8))
        centers = tris[floor_count:].mean(axis=1)
        inward = wall_normals / np.linalg.norm(wall_normals, axis=1)[:, None]
        for center, normal in zip(centers, inward):
            self.assertTrue(c.contains(center[0] + .01 * normal[0], center[2] + .01 * normal[2]))
            self.assertFalse(c.contains(center[0] - .01 * normal[0], center[2] - .01 * normal[2]))
        # Every floor edge belongs to two triangles or exactly matches one wall base.
        def key(a, b):
            return tuple(sorted((tuple(a), tuple(b))))
        counts = {}
        for tri in tris[:floor_count]:
            for a, b in zip(tri, np.roll(tri, -1, axis=0)):
                edge = key(a, b)
                counts[edge] = counts.get(edge, 0) + 1
        bases = set()
        for tri in tris[floor_count:]:
            bottom = tri[np.abs(tri[:, 1]) < 1e-8]
            if len(bottom) == 2:
                bases.add(key(*bottom))
        self.assertEqual({edge for edge, count in counts.items() if count == 1}, bases)
        self.assertTrue(all(count in (1, 2) for count in counts.values()))

    def test_frozen_geometry_cannot_be_changed_by_consumer(self):
        c = self.course
        with self.assertRaises(FrozenInstanceError):
            c.length = 1
        with self.assertRaises(ValueError):
            c.centerline[0, 0] = 100
        coordinates = c.triangles
        coordinates[0] = 999
        self.assertNotEqual(c.triangles[0], 999)
        ranges = c.layers
        ranges[0]['layer'] = 0
        self.assertEqual(c.layers[0]['layer'], 13)


if __name__ == '__main__':
    unittest.main()

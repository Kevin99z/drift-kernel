"""An authored flat training course; native vehicle/contact physics remains 3D.

Coordinates are metres in native X/Z, with heading ``atan2(dx, dz)``.
The route runs from the middle of its bottom straight towards +X. The
bottom-right and top-left corners are rounded; the other two are mitred.
This module contains geometry only. Progress and lap state belong to the env.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
import math
from functools import cached_property

import numpy as np


def _readonly(values) -> np.ndarray:
    """Use immutable backing bytes, so callers cannot re-enable writes."""
    array = np.asarray(values, dtype=np.float64)
    return np.frombuffer(array.tobytes(), dtype=np.float64).reshape(array.shape)


def _edge_distances(point: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    edges = np.roll(polygon, -1, axis=0) - polygon
    fraction = np.clip(np.sum((point - polygon) * edges, axis=1) /
                       np.sum(edges * edges, axis=1), 0, 1)
    return np.linalg.norm(point - polygon - fraction[:, None] * edges, axis=1)


def _inside(point: np.ndarray, polygon: np.ndarray) -> bool:
    following = np.roll(polygon, -1, axis=0)
    active = (polygon[:, 1] > point[1]) != (following[:, 1] > point[1])
    a, b = polygon[active], following[active]
    intersections = a[:, 0] + ((point[1] - a[:, 1]) *
                              (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1]))
    return bool(np.count_nonzero(intersections > point[0]) % 2)


def _coordinates(x, z) -> tuple[float, float]:
    """The floats np.array((x, z), dtype=float) holds, without building the array for floats."""
    if isinstance(x, float) and isinstance(z, float):
        return float(x), float(z)
    point = np.array((x, z), dtype=float)
    return float(point[0]), float(point[1])


# Powers of two keep floor(x / size) exact, so a point always lies inside its cell.
_CELL_METRES = 2.0
_BAND_METRES = 2.0


class _SegmentIndex:
    """Lazy grid of nearest-segment candidates for one closed polyline.

    Every point of a cell (centre c, half-diagonal h) has a segment within min_i d(c, i) + h,
    while segment j is never closer than d(c, j) - h, so segments with
    d(c, j) > min_i d(c, i) + 2h cannot be nearest anywhere in the cell. Candidates are
    evaluated with the unchanged per-segment arithmetic; the minimum is bit-identical.
    """

    def __init__(self, start: np.ndarray, edges: np.ndarray, squared: np.ndarray):
        self._start, self._edges, self._squared = start, edges, squared
        self._rows = tuple(zip(range(len(start)), start[:, 0].tolist(), start[:, 1].tolist(),
                               edges[:, 0].tolist(), edges[:, 1].tolist(), squared.tolist()))
        self._cells: dict[tuple[int, int], tuple] = {}
        self._reach = 2 * math.sqrt(2) * (_CELL_METRES / 2 + 1e-3) + 1e-6

    def candidates(self, x: float, z: float) -> tuple:
        key = (math.floor(x / _CELL_METRES), math.floor(z / _CELL_METRES))
        found = self._cells.get(key)
        if found is None:
            cx, cz = (key[0] + .5) * _CELL_METRES, (key[1] + .5) * _CELL_METRES
            dx, dz = cx - self._start[:, 0], cz - self._start[:, 1]
            t = np.clip((dx * self._edges[:, 0] + dz * self._edges[:, 1]) / self._squared, 0, 1)
            d = np.hypot(dx - t * self._edges[:, 0], dz - t * self._edges[:, 1])
            found = self._cells[key] = tuple(self._rows[i] for i in np.flatnonzero(d <= d.min() + self._reach))
        return found

    def min_squared(self, x: float, z: float) -> float:
        """Smallest squared distance, as _edge_distances computes it (sqrt is monotone)."""
        best = math.inf
        for _, ax, az, ex, ez, den in self.candidates(x, z):
            dx, dz = x - ax, z - az
            t = (dx * ex + dz * ez) / den
            if t < 0.:
                t = 0.
            elif t > 1.:
                t = 1.
            rx, rz = dx - t * ex, dz - t * ez
            squared = rx * rx + rz * rz
            if squared < best:
                best = squared
        return best


class _RayIndex:
    """Horizontal bands of polygon edges whose z-range can straddle a query; _inside's arithmetic."""

    def __init__(self, polygon: np.ndarray):
        following = np.roll(polygon, -1, axis=0)
        self._low = np.minimum(polygon[:, 1], following[:, 1])
        self._high = np.maximum(polygon[:, 1], following[:, 1])
        self._rows = tuple(zip(polygon[:, 0].tolist(), polygon[:, 1].tolist(), following[:, 1].tolist(),
                               (following[:, 0] - polygon[:, 0]).tolist(), (following[:, 1] - polygon[:, 1]).tolist()))
        self._bands: dict[int, tuple] = {}

    def inside(self, x: float, z: float) -> bool:
        key = math.floor(z / _BAND_METRES)
        band = self._bands.get(key)
        if band is None:
            low, high = key * _BAND_METRES - 1e-3, (key + 1) * _BAND_METRES + 1e-3
            band = self._bands[key] = tuple(self._rows[i] for i in np.flatnonzero((self._low <= high) & (self._high >= low)))
        count = 0
        for ax, az, bz, ex, ez in band:
            if (az > z) != (bz > z) and ax + (z - az) * ex / ez > x:
                count += 1
        return bool(count % 2)


@dataclass(frozen=True)
class CoursePoint:
    x: float
    z: float
    heading: float
    segment: int


@dataclass(frozen=True)
class Projection:
    s: float
    lateral: float
    distance: float
    segment: int
    heading: float


@dataclass(frozen=True, eq=False)
class Course:
    """Closed immutable road/wall mesh and matched navigation geometry.

    ``inner`` and ``outer`` are closed implicitly, without repeated endpoints.
    ``triangles`` is a fresh flat list of XYZ doubles; ``layers`` ranges use
    coordinate offsets/counts, matching native World input. Returned lists
    may be edited without changing this course. Arrays have read-only backing.
    A projection hint limits nearest search to 24 segments either side of the
    previous segment (about 96m each way), including cyclic wrap. It never
    silently falls back across the course; the environment must reject large
    movements rather than treating local projections as permission to teleport.
    """
    centerline: np.ndarray
    inner: np.ndarray
    outer: np.ndarray
    length: float
    half_width: float
    gate_s: np.ndarray
    start_pose: tuple[float, float, float]
    _s: np.ndarray = field(repr=False)
    _edges: np.ndarray = field(repr=False)
    _lengths: np.ndarray = field(repr=False)
    _triangles: tuple[float, ...] = field(repr=False)
    _floor_count: int = field(repr=False)
    _corners: tuple[tuple[float, float], ...] | None = field(default=None, repr=False)

    @classmethod
    def from_rings(cls, centerline, inner, outer, corners, start_pose, *, gate_spacing: float = 40.0) -> Course:
        """Variable-width closed lane from matched rings (one inner/outer point per centreline point).

        ``corners`` are (arclength, signed native heading change) of right-angle bends; smooth
        rings have no single 80-100 degree vertex, so they cannot be detected from edges.
        ``half_width`` is the widest half-lane, a conservative bound for route-jump and gate checks.
        Floor normals face up and wall normals face the lane for either loop direction.
        """
        centerline, inner, outer = (np.asarray(a, dtype=float) for a in (centerline, inner, outer))
        if centerline.ndim != 2 or centerline.shape[1] != 2 or len(centerline) < 8 or inner.shape != centerline.shape or outer.shape != centerline.shape:
            raise ValueError('Rings must match the centreline shape')
        if not all(np.isfinite(a).all() for a in (centerline, inner, outer)):
            raise ValueError('Ring coordinates must be finite')
        edges = np.roll(centerline, -1, axis=0) - centerline
        lengths = np.linalg.norm(edges, axis=1)
        if lengths.min() <= 1e-6 or lengths.max() > 4.0 + 1e-6:
            raise ValueError('Centreline edges must be between 0 and 4m')
        for ring in (inner, outer):
            if np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1).min() <= 1e-6:
                raise ValueError('Rings must not repeat points')
        cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
        length = float(cumulative[-1])
        corners = tuple((float(s) % length, float(turn)) for s, turn in corners)
        if not corners or not all(math.isfinite(t) and math.radians(60) <= abs(t) <= math.radians(120) for _, t in corners):
            raise ValueError('Corners need finite 60-120 degree heading changes')
        triangles = []

        def vertex(point, height=0.0):
            return (float(point[0]), height, float(point[1]))

        def triangle(a, b, c, facing=None):
            # Native vertices are (x, y, z); orient so the normal faces up (floor) or towards ``facing`` (walls).
            ab = np.subtract(b, a); ac = np.subtract(c, a); normal = np.cross(ab, ac)
            flip = normal[1] < 0 if facing is None else np.dot(normal[[0, 2]], facing) < 0
            triangles.extend((*a, *(c if flip else b), *(b if flip else c)))

        for i in range(len(centerline)):
            j = (i + 1) % len(centerline)
            a, b, c, d = vertex(inner[i]), vertex(inner[j]), vertex(outer[j]), vertex(outer[i])
            triangle(a, b, c)
            triangle(a, c, d)
        floor_count = len(triangles)
        for ring in (inner, outer):
            for i in range(len(ring)):
                j = (i + 1) % len(ring)
                lane = (centerline[i] + centerline[j]) / 2 - (ring[i] + ring[j]) / 2
                a, b = vertex(ring[i]), vertex(ring[j])
                top_a, top_b = vertex(ring[i], 5.0), vertex(ring[j], 5.0)
                triangle(a, b, top_b, lane)
                triangle(a, top_b, top_a, lane)
        half_width = float(max(np.linalg.norm(inner - centerline, axis=1).max(), np.linalg.norm(outer - centerline, axis=1).max()))
        gate_count = max(1, math.ceil(length / gate_spacing))
        x, z, heading = (float(v) for v in start_pose)
        return cls(_readonly(centerline), _readonly(inner), _readonly(outer), length, half_width,
                   _readonly(np.arange(gate_count) * length / gate_count), (x, z, heading), _readonly(cumulative),
                   _readonly(edges), _readonly(lengths), tuple(triangles), floor_count, corners)

    @classmethod
    def canal_rectangle(cls, *, width: float = 36.0) -> Course:
        """Build the 300 x 500m loop, with a calibrated 36m lane and 32m rounds.

        36m is the median horizontal span of the 96 original canal route
        cross-sections; its start straight is 40m. This remains an authored
        constant-width course, not the original variable-width track.
        Explicit width=20 reproduces the previous training geometry.

        Maximum navigation/floor edge length is 4m. Walls are 5m tall and
        share exact base vertices with the road, including both sharp mitres.
        All road normals face up and both wall normals face the lane.
        """
        if isinstance(width,bool) or not isinstance(width,(int,float)) or not math.isfinite(width) or not 0<width<64:
            raise ValueError('Lane width must be finite, positive and smaller than twice the round radius')
        half_width=width/2
        points = [np.array((0.0, -250.0))]

        def line(end):
            points.append(np.asarray(end, dtype=float))

        def arc(center, start_angle):
            center = np.asarray(center, dtype=float)
            count = math.ceil(32 * math.pi / 2 / 4)
            for i in range(1, count + 1):
                angle = start_angle + (math.pi / 2) * i / count
                points.append(center + 32 * np.array((math.cos(angle), math.sin(angle))))

        line((118, -250))
        arc((118, -218), -math.pi / 2)
        line((150, 250))
        line((-118, 250))
        arc((-118, 218), math.pi / 2)
        line((-150, -250))
        line((0, -250))
        centerline = np.asarray(points[:-1])
        edges = np.roll(centerline, -1, axis=0) - centerline
        lengths = np.linalg.norm(edges, axis=1)
        tangent = edges / lengths[:, None]
        left = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        previous_left = np.roll(left, 1, axis=0)
        # Intersection of adjacent offset lines, including exact right angles.
        mitres = (previous_left + left) / (1 + np.sum(previous_left * left, axis=1))[:, None]
        inner = centerline + half_width * mitres
        outer = centerline - half_width * mitres
        # Offset the authored corners BEFORE subdivision. Offsetting short
        # dense edges individually would backtrack the inner ring at mitres.
        dense_center, dense_inner, dense_outer = [], [], []
        for i, segment_length in enumerate(lengths):
            j = (i + 1) % len(centerline)
            count = math.ceil(float(segment_length) / 4)
            for k in range(count):
                fraction = k / count
                for destination, polygon in ((dense_center, centerline),
                                             (dense_inner, inner), (dense_outer, outer)):
                    destination.append(polygon[i] + fraction * (polygon[j] - polygon[i]))
        centerline, inner, outer = map(np.asarray, (dense_center, dense_inner, dense_outer))
        edges = np.roll(centerline, -1, axis=0) - centerline
        lengths = np.linalg.norm(edges, axis=1)
        cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
        length = float(cumulative[-1])
        triangles = []

        def vertex(point, height=0.0):
            return (float(point[0]), height, float(point[1]))

        def triangle(a, b, c):
            triangles.extend((*a, *b, *c))

        for i in range(len(centerline)):
            j = (i + 1) % len(centerline)
            a, b, c, d = vertex(inner[i]), vertex(inner[j]), vertex(outer[j]), vertex(outer[i])
            triangle(a, b, c)
            triangle(a, c, d)
        floor_count = len(triangles)
        for polygon, reverse in ((inner, True), (outer, False)):
            for i in range(len(polygon)):
                j = (i + 1) % len(polygon)
                a, b = vertex(polygon[i]), vertex(polygon[j])
                top_a, top_b = vertex(polygon[i], 5.0), vertex(polygon[j], 5.0)
                if reverse:
                    triangle(a, top_b, b)
                    triangle(a, top_a, top_b)
                else:
                    triangle(a, b, top_b)
                    triangle(a, top_b, top_a)
        gate_count = math.ceil(length / 40)
        return cls(_readonly(centerline), _readonly(inner), _readonly(outer),
                   length, half_width, _readonly(np.arange(gate_count) * length / gate_count),
                   (0.0, -250.0, math.pi / 2), _readonly(cumulative),
                   _readonly(edges), _readonly(lengths), tuple(triangles), floor_count)

    @cached_property
    def right_angle_corners(self) -> tuple[tuple[float, float], ...]:
        """Arclength/native signed heading change at geometric 80–100° corners."""
        if self._corners is not None:
            return self._corners
        headings = np.arctan2(self._edges[:, 0], self._edges[:, 1])
        changes = headings - np.roll(headings, 1)
        turns = np.arctan2(np.sin(changes), np.cos(changes))
        indices = np.flatnonzero((np.abs(turns) >= math.radians(80)) &
                                 (np.abs(turns) <= math.radians(100)))
        return tuple((float(self._s[i]), float(turns[i])) for i in indices)

    @property
    def triangles(self) -> list[float]:
        return list(self._triangles)

    @property
    def layers(self) -> list[dict]:
        return [dict(offset=0, count=self._floor_count, layer=13, normalSign=1),
                dict(offset=self._floor_count, count=len(self._triangles) - self._floor_count,
                     layer=14, normalSign=1)]

    @cached_property
    def _route(self) -> tuple[list[float], ...]:
        """Navigation arrays as Python floats for scalar queries (same values)."""
        return (self._s.tolist(), self._lengths.tolist(), self.centerline[:, 0].tolist(), self.centerline[:, 1].tolist(),
                self._edges[:, 0].tolist(), self._edges[:, 1].tolist())

    @cached_property
    def _center_index(self) -> _SegmentIndex:
        return _SegmentIndex(self.centerline, self._edges, self._lengths ** 2)

    @cached_property
    def _wall_indices(self) -> tuple[_SegmentIndex, _SegmentIndex]:
        return tuple(_SegmentIndex(ring, edges, np.sum(edges * edges, axis=1))
                     for ring in (self.inner, self.outer) for edges in (np.roll(ring, -1, axis=0) - ring,))

    @cached_property
    def _ray_indices(self) -> tuple[_RayIndex, _RayIndex]:
        return _RayIndex(self.outer), _RayIndex(self.inner)

    @cached_property
    def _gates(self) -> dict[int, tuple]:
        return {}

    def sample(self, s: float) -> CoursePoint:
        """Sample the polyline by wrapped arclength; segment indices are hints."""
        if not math.isfinite(s):
            raise ValueError('arclength must be finite')
        distance = s % self.length
        starts, lengths, xs, zs, exs, ezs = self._route
        index = bisect.bisect_right(starts, distance) - 1
        if index < len(lengths):
            fraction = (distance - starts[index]) / lengths[index]
            return CoursePoint(float(xs[index] + fraction * exs[index]), float(zs[index] + fraction * ezs[index]),
                               math.atan2(exs[index], ezs[index]), index)
        # A tiny negative s can round to s % length == length; keep the original failure.
        index = int(np.searchsorted(self._s, distance, side='right') - 1)
        fraction = (distance - self._s[index]) / self._lengths[index]
        point = self.centerline[index] + fraction * self._edges[index]
        edge = self._edges[index]
        return CoursePoint(float(point[0]), float(point[1]),
                           math.atan2(float(edge[0]), float(edge[1])), index)

    def project(self, x: float, z: float, hint: int | None = None) -> Projection:
        """Nearest polyline point, with positive lateral distance to the right."""
        x, z = _coordinates(x, z)
        if not (math.isfinite(x) and math.isfinite(z)):
            raise ValueError('position must be finite')
        count = len(self.centerline)
        if hint is not None and count < 49:
            return self._project_scan(np.array((x, z)), hint)
        # Window order and first-minimum ties follow the full scan below. A candidate outside the
        # window means the grid minimum may not be the window minimum, so that case rescans.
        start = 0 if hint is None else int(hint) - 24
        best = nearest = None
        lowest = math.inf
        for index, cx, cz, ex, ez, den in self._center_index.candidates(x, z):
            dx, dz = x - cx, z - cz
            t = (dx * ex + dz * ez) / den
            if t < 0.:
                t = 0.
            elif t > 1.:
                t = 1.
            rx, rz = dx - t * ex, dz - t * ez
            squared = rx * rx + rz * rz
            lowest = min(lowest, squared)
            order = (index - start) % count
            if order <= 48 or hint is None:
                if best is None or squared < best[0] or (squared == best[0] and order < best[1]):
                    best = (squared, order)
                    nearest = (index, t, rx, rz)
        if best is None or best[0] != lowest:
            return self._project_scan(np.array((x, z)), hint)
        index, t, rx, rz = nearest
        starts, lengths, _, _, exs, ezs = self._route
        tx, tz = exs[index] / lengths[index], ezs[index] / lengths[index]
        return Projection((starts[index] + t * lengths[index]) % self.length, rx * tz - rz * tx,
                          math.sqrt(best[0]), index, math.atan2(tx, tz))

    def _project_scan(self, point: np.ndarray, hint: int | None) -> Projection:
        if hint is None:
            indices = np.arange(len(self.centerline))
        else:
            indices = (int(hint) + np.arange(-24, 25)) % len(self.centerline)
        edges = self._edges[indices]
        fractions = np.clip(np.sum((point - self.centerline[indices]) * edges, axis=1) /
                            self._lengths[indices] ** 2, 0, 1)
        residual = point - self.centerline[indices] - fractions[:, None] * edges
        squared = np.sum(residual * residual, axis=1)
        nearest = int(np.argmin(squared))
        index = int(indices[nearest])
        tangent = edges[nearest] / self._lengths[index]
        lateral = float(residual[nearest, 0] * tangent[1] - residual[nearest, 1] * tangent[0])
        s = float((self._s[index] + fractions[nearest] * self._lengths[index]) % self.length)
        return Projection(s, lateral, math.sqrt(float(squared[nearest])), index,
                          math.atan2(float(tangent[0]), float(tangent[1])))

    def distance_to_edges(self, x: float, z: float) -> tuple[float, float]:
        """Unsigned distances to actual inner and outer wall base segments."""
        x, z = _coordinates(x, z)
        if not (math.isfinite(x) and math.isfinite(z)):
            raise ValueError('position must be finite')
        # The environment queries the same position for termination, collisions and observations.
        last = self.__dict__.get('_last_edge_query')
        if last is not None and last[0] == x and last[1] == z:
            return last[2]
        inner, outer = self._wall_indices
        distances = (math.sqrt(inner.min_squared(x, z)), math.sqrt(outer.min_squared(x, z)))
        self.__dict__['_last_edge_query'] = (x, z, distances)
        return distances

    def contains(self, x: float, z: float, margin: float = 0) -> bool:
        """Strict polygon lane membership with optional wall clearance in metres.

        Margin is a query clearance, not a replacement for the native vehicle
        collider. The unmodified collider must still contact the solid walls.
        """
        if not math.isfinite(margin) or margin < 0:
            raise ValueError('margin must be finite and nonnegative')
        x, z = _coordinates(x, z)
        if not (math.isfinite(x) and math.isfinite(z)):
            return False
        # Same conjunction as the polygon tests followed by the clearance test, cheapest first.
        inner, outer = self.distance_to_edges(x, z)
        if not min(inner, outer) > max(margin, 1e-9):
            return False
        outside, hole = self._ray_indices
        return outside.inside(x, z) and not hole.inside(x, z)

    def crosses_gate(self, old: tuple[float, float], new: tuple[float, float],
                     gate_index: int) -> bool:
        """Forward crossing of this finite lane cross-section only.

        Gates have no ordering/lap state here. The caller requests its next
        gate, validates every physics movement and owns wrap/completion.
        """
        if not 0 <= gate_index < len(self.gate_s):
            raise IndexError('gate index outside course')
        gate = self._gates.get(gate_index)
        if gate is None:
            point = self.sample(float(self.gate_s[gate_index]))
            tangent = np.array((math.sin(point.heading), math.cos(point.heading)))
            gate = self._gates[gate_index] = (np.array((point.x, point.z)), tangent, np.array((tangent[1], -tangent[0])),
                                              point.x, point.z, math.sin(point.heading), math.cos(point.heading))
        center, tangent, right, cx, cz, tx, tz = gate
        if type(old) is tuple and type(new) is tuple and len(old) == len(new) == 2 and all(isinstance(v, float) for v in (*old, *new)):
            if not all(math.isfinite(v) for v in (*old, *new)):
                return False
            # Any two-term dot product (BLAS summation order or FMA) is within 4.5e-16 * sum|u_i v_i| of
            # the scalar one, and |tangent| <= 1, so this margin settles the early exit exactly as below.
            u0, u1, v0, v1 = old[0] - cx, old[1] - cz, new[0] - cx, new[1] - cz
            if (u0 * tx + u1 * tz >= -1e-9 + 1e-9 * (abs(u0) + abs(u1)) + 1e-300
                    or v0 * tx + v1 * tz < -1e-9 * (abs(v0) + abs(v1)) - 1e-300):
                return False
        a, b = np.asarray(old, dtype=float), np.asarray(new, dtype=float)
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            return False
        before, after = float(np.dot(a - center, tangent)), float(np.dot(b - center, tangent))
        if before >= -1e-9 or after < 0:
            return False
        hit = a + (b - a) * (-before / (after - before))
        # Polygon membership clips the gate to the real mitered/rounded lane.
        # The finite width check excludes the opposite side of the same ring.
        return (abs(float(np.dot(hit - center, right))) <= self.half_width * math.sqrt(2) + 1e-8
                and self.contains(float(hit[0]), float(hit[1])))

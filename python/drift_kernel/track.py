"""Corner-track bundles: a variable-width course plus recorded real corner-entry states.

A bundle is local JSON (it is derived from game data and replays, so it stays out of the repo):
centerline/inner/outer rings, right-angle corners, exit distance and entries, each a native
kernel state with the corner it approaches and its split. Randomized resets draw training entries
only; validation entries are reached by explicit index. The bundle digest is part of every environment hash.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from .course import Course


@dataclass(frozen=True, eq=False)
class CornerTrack:
    name: str
    course: Course
    entries: tuple[dict, ...]
    exit_metres: float
    digest: str

    def indices(self, split: str) -> tuple[int, ...]:
        return tuple(i for i, entry in enumerate(self.entries) if entry['split'] == split)

    @classmethod
    def load(cls, path) -> CornerTrack:
        data = Path(path).read_bytes(); bundle = json.loads(data)
        if bundle.get('schema') != 1 or not isinstance(bundle.get('name'), str):
            raise ValueError('Unknown corner-track bundle schema')
        course = Course.from_rings(bundle['centerline'], bundle['inner'], bundle['outer'], bundle['corners'], bundle['start_pose'])
        exit_metres = float(bundle['exit_metres'])
        if not 0 < exit_metres < course.length / 2:
            raise ValueError('Exit distance must be positive and shorter than half the course')
        entries = []
        for entry in bundle['entries']:
            index = entry['corner_index']; state = entry['state']
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(course.right_angle_corners):
                raise ValueError('Entry corner outside the course')
            point = state['position']
            if not course.contains(point['x'], point['z']) or state.get('phase') != 'grip':
                raise ValueError('Entries must be grip states inside the lane')
            projection = course.project(point['x'], point['z'])
            vertex = course.right_angle_corners[index][0]
            ahead = (vertex - projection.s) % course.length
            if not 0 < ahead < course.length / 2 or not all(math.isfinite(v) for v in (point['x'], point['z'])):
                raise ValueError('Entries must lie before their corner')
            split = entry.get('split', 'train')
            if split not in ('train', 'validation'):
                raise ValueError('Entry split must be train or validation')
            entries.append({'corner_index': index, 'state': state, 'source_tick': entry.get('source_tick'), 'split': split})
        if not any(e['split'] == 'train' for e in entries):
            raise ValueError('A corner track needs training entry states')
        return cls(bundle['name'], course, tuple(entries), exit_metres, hashlib.sha256(data).hexdigest())

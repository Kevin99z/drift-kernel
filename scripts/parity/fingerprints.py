#!/usr/bin/env python3
"""Print raw source digests (working tree vs a base commit) for python/drift_kernel/native_identity.py.

Only add the printed working-tree -> base mapping after scripts/parity/capture.py --compare reports every group
IDENTICAL against a capture made on the base commit.
"""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'python'))
from drift_kernel.native_identity import REFACTORED_SOURCES  # noqa: E402

NATIVE = ('include/driftkernel/kernel.hpp', 'src/kernel.cpp', 'src/dynamics.cpp', 'src/boost.cpp', 'src/contact.cpp',
          'bindings/python/module.cpp', 'python/drift_kernel/countersteer.py')
TRAINING = ('include/driftkernel/kernel.hpp', 'src/kernel.cpp', 'src/dynamics.cpp', 'src/boost.cpp', 'src/contact.cpp',
            'bindings/python/module.cpp', 'python/drift_kernel/env.py', 'python/drift_kernel/course.py',
            'python/drift_kernel/rewards.py')
CORNER = ('corner_env.py', 'frozen_countersteer.py', 'train_corner.py', 'corner_teacher.py', 'corner_value.py', 'track.py',
          'countersteer_v2.py', 'corner_metrics.py', 'human_demo.py')
COMPOSITES = {'skill_v1_native': NATIVE, 'skill_v2_native': NATIVE + ('python/drift_kernel/countersteer_v2.py',),
              'implementation': TRAINING}


def digest(names, read):
    h = hashlib.sha256()
    for name in names:
        h.update(name.encode()); h.update(read(name))
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='c1fd08b')
    args = parser.parse_args()
    work = lambda name: (ROOT / name).read_bytes()
    base = lambda name: subprocess.run(['git', 'show', f'{args.base}:{name}'], cwd=ROOT, capture_output=True, check=True).stdout
    recorded = {}
    for label, names in COMPOSITES.items():
        current = digest(names[:7] + REFACTORED_SOURCES + names[7:] if label == 'skill_v2_native' else
                         (names + REFACTORED_SOURCES), work)
        recorded[label] = digest(names, base)
        print(f"    '{current}': '{recorded[label]}',  # {label}")
    # train_corner.corner_hash: sha256(recorded implementation digest) + corner sources
    def corner(read):
        h = hashlib.sha256(recorded['implementation'].encode())
        for name in CORNER:
            h.update(read('python/drift_kernel/' + name))
        return h.hexdigest()
    print(f"    '{corner(work)}': '{corner(base)}',  # corner")


if __name__ == '__main__':
    main()

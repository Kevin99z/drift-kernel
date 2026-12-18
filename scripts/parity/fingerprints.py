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

TRAINING = ('include/driftkernel/kernel.hpp', 'src/kernel.cpp', 'src/dynamics.cpp', 'src/boost.cpp', 'src/contact.cpp',
            'bindings/python/module.cpp', 'python/drift_kernel/env.py', 'python/drift_kernel/course.py',
            'python/drift_kernel/rewards.py')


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
    current = digest(TRAINING + REFACTORED_SOURCES, work)
    print(f"    '{current}': '{digest(TRAINING, base)}',  # implementation")


if __name__ == '__main__':
    main()

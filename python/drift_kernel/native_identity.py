"""Audited source-fingerprint equivalences for refactors that leave the double-precision kernel bit-identical.

Frozen skills and checkpoints bind to a SHA-256 over native/training source files. The single-source CUDA
refactor (branch gpu/cuda-kernel) moved the physics into include/driftkernel/core/ without changing any
double-precision result. Each entry below maps the digest of the refactored sources to the digest recorded on
the original sources; it was added only after scripts/parity/capture.py reported every interop trace, fuzzed
kernel trace, frozen-skill output and corner-environment rollout as bit-identical (docs/gpu.md). Any further
edit to a hashed file produces an unknown digest again, so the guard keeps rejecting unaudited changes.
"""

CORE_SOURCES = tuple(f'include/driftkernel/core/{name}.hpp' for name in ('base', 'types', 'dynamics', 'boost', 'contact', 'step'))

# refactored digest -> digest recorded on commit c1fd08b
EQUIVALENT_DIGESTS = {
    'e2382c89e5d07918206fe40fa4c895f208aa97da6729f7b5caf11afc205d97e0': '60ff90fc35e08254b82b9589e70f98409a4aa9d03fb9304ba9a3838bbaca8ea8',  # skill_v1_native
    '0c379994333f8b528b6f754ceefd2593c7a0f20e4baaa0bde5c93d305b847bdb': '9dafe61ee7a1c8c7b5cb42246e207239ab4f259f2c55876c8d45a24af5524691',  # skill_v2_native
    'b9e52b6534088bf793bb49b597efb73dcec1d5065d464d12e9b4db8028ce2ccd': '9837a75af04f9c44b6b4e5a476a69f5788152a12860966dd4257b57f669fe53f',  # implementation
    '94a7645a580d38ee43bb5823c6471979490f69edc4cf35084f7bebbcdadb195b': '52ad5794c39bd0472f53a9327c167600846393cb2ed687897bbac5344dda0140',  # corner
}


def recorded(digest):
    return EQUIVALENT_DIGESTS.get(digest, digest)

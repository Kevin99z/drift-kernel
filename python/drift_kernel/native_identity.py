"""Audited source-fingerprint equivalences for refactors that leave the double-precision kernel bit-identical.

Frozen skills and checkpoints bind to a SHA-256 over native/training source files. The single-source CUDA
refactor (branch gpu/cuda-kernel) moved the physics into include/driftkernel/core/ without changing any
double-precision result. Each entry below maps the digest of the refactored sources to the digest recorded on
the original sources; it was added only after scripts/parity/capture.py reported every interop trace, fuzzed
kernel trace, frozen-skill output and corner-environment rollout as bit-identical (docs/gpu.md). Any further
edit to a hashed file produces an unknown digest again, so the guard keeps rejecting unaudited changes.
"""

# Files that took over code from the originally hashed sources; they are hashed after them.
REFACTORED_SOURCES = tuple(f'include/driftkernel/core/{name}.hpp' for name in ('base', 'types', 'dynamics', 'boost', 'contact', 'step')) + (
    'bindings/python/convert.hpp',)

# refactored digest -> digest recorded on commit c1fd08b
EQUIVALENT_DIGESTS = {
    '2483df57fa0f4f9b6bb777ccf4983bc44b133650c98fe241a14124f7852446cb': '60ff90fc35e08254b82b9589e70f98409a4aa9d03fb9304ba9a3838bbaca8ea8',  # skill_v1_native
    '1700d7ee9d52a78d578eb40bf5d84b9069989431dcb280a0139ac90305de24ea': '9dafe61ee7a1c8c7b5cb42246e207239ab4f259f2c55876c8d45a24af5524691',  # skill_v2_native
    'adbd050367b96c5218a9591964656f6b8694d7d06692c05b0545926113132b77': '9837a75af04f9c44b6b4e5a476a69f5788152a12860966dd4257b57f669fe53f',  # implementation
    '900ff9988f3e46c55219e1163fd7f009d79adc7090670541703795b8e7e8786b': '52ad5794c39bd0472f53a9327c167600846393cb2ed687897bbac5344dda0140',  # corner
}


def recorded(digest):
    return EQUIVALENT_DIGESTS.get(digest, digest)

"""Audited source-fingerprint equivalences for refactors that leave the double-precision kernel bit-identical.

Frozen skills and checkpoints bind to a SHA-256 over native/training source files. The single-source CUDA
refactor (branch gpu/cuda-kernel) moved the physics into include/driftkernel/core/ and later typed the time clocks
as double for float builds, without changing any double-precision result. Each entry below maps the digest of the refactored sources to the digest recorded on
the original sources; it was added only after scripts/parity/capture.py reported every interop trace, fuzzed
kernel trace, frozen-skill output and corner-environment rollout as bit-identical (docs/gpu.md). Any further
edit to a hashed file produces an unknown digest again, so the guard keeps rejecting unaudited changes.
"""

# Files that took over code from the originally hashed sources; they are hashed after them.
REFACTORED_SOURCES = tuple(f'include/driftkernel/core/{name}.hpp' for name in ('base', 'types', 'dynamics', 'boost', 'contact', 'step')) + (
    'bindings/python/convert.hpp', 'bindings/race_io.hpp', 'bindings/python/race_io.hpp',
    'include/driftkernel/race.hpp', 'src/race.cpp')

# refactored digest -> digest recorded on commit c1fd08b
EQUIVALENT_DIGESTS = {
    'a16d6d88667551e4c1acab75ab77abeeeabaa9121739d6d574c045ac9958df4d': '60ff90fc35e08254b82b9589e70f98409a4aa9d03fb9304ba9a3838bbaca8ea8',  # skill_v1_native
    '3d0fa6c5e8d2bf09a0ea5440aea431d808adc24ecac84f64e85fce81092f7a4b': '9dafe61ee7a1c8c7b5cb42246e207239ab4f259f2c55876c8d45a24af5524691',  # skill_v2_native
    'a1511e8106403fa6dfff77d1c10b9ba4901abf0924991f13a629ae429b61e429': '9837a75af04f9c44b6b4e5a476a69f5788152a12860966dd4257b57f669fe53f',  # implementation
    '78fac28e7e27fd183ee2903964e8809409bc3ea6699cdcd484eb9a42b66ff682': '52ad5794c39bd0472f53a9327c167600846393cb2ed687897bbac5344dda0140',  # corner
    # feat/canal-envelope-real-entry after merging gpu/cuda-kernel with the exact geometry index (perf/env-wrapper)
    '60e8af6cd2080c65a773984a5ca3ebc5c94cf5a1e8a15810279d5b2ecfce5327': '9837a75af04f9c44b6b4e5a476a69f5788152a12860966dd4257b57f669fe53f',  # implementation
    '612b33e997e6e341891b7ba765c1038c654ef05ad695dabf1118224aab06e242': '52ad5794c39bd0472f53a9327c167600846393cb2ed687897bbac5344dda0140',  # corner
}


def recorded(digest):
    return EQUIVALENT_DIGESTS.get(digest, digest)

"""Audited source-fingerprint equivalences for bit-identical double kernel refactors.

Only map a training digest after a bit-exact comparison with the recorded revision.
An unknown digest must continue to fail checkpoint validation.
"""

# Files that took over code from the originally hashed sources; they are hashed after them.
REFACTORED_SOURCES = tuple(f'include/driftkernel/core/{name}.hpp' for name in ('base', 'types', 'dynamics', 'boost', 'contact', 'step')) + (
    'bindings/python/convert.hpp', 'bindings/race_io.hpp', 'bindings/python/race_io.hpp',
    'include/driftkernel/race.hpp', 'src/race.cpp')

# refactored digest -> digest recorded on commit c1fd08b
EQUIVALENT_DIGESTS = {
    'a1511e8106403fa6dfff77d1c10b9ba4901abf0924991f13a629ae429b61e429': '9837a75af04f9c44b6b4e5a476a69f5788152a12860966dd4257b57f669fe53f',  # implementation
    # feat/canal-envelope-real-entry after merging gpu/cuda-kernel with the exact geometry index (perf/env-wrapper)
    '60e8af6cd2080c65a773984a5ca3ebc5c94cf5a1e8a15810279d5b2ecfce5327': '9837a75af04f9c44b6b4e5a476a69f5788152a12860966dd4257b57f669fe53f',  # implementation
}


def recorded(digest):
    return EQUIVALENT_DIGESTS.get(digest, digest)

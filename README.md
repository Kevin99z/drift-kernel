# DriftKernel

A C++ arcade racing physics kernel for games and reinforcement learning.

DriftKernel simulates a vehicle in **three dimensions**. Flat tracks are the first training curriculum, not a restriction of the physics model. This initial port includes traction/steering/drift state machines, nitrogen and small boosts, braking/reverse, launch boosts, gravity/flight, persistent four-ray ground contact, pitch/roll alignment, eight-ray wall response and continuous static-triangle collision.

The core has no rendering, Python, Node or third-party runtime dependency. The caller supplies vehicle parameters, curve keys, collider geometry and collision configuration. No game models, textures, audio, extracted presets or track binaries are distributed here. The port reproduces the behavior of a TypeScript research implementation; it does not establish parity with a complete commercial engine.

## Build and test

Requires C++17 and CMake 3.18+:

```sh
cmake -S . -B build/cmake -DCMAKE_BUILD_TYPE=Debug
cmake --build build/cmake -j 2
ctest --test-dir build/cmake --output-on-failure
```

On this development Mac, Xcode's default Clang 14 mismatches the installed SDK headers. Configure with `CXX=/Library/Developer/CommandLineTools/usr/bin/clang++` (Clang 16). No compiler download is required.

## TypeScript / Node validation

Requires Node and its C headers:

```sh
node scripts/build-node.mjs
```

Set `CXX` or `NODE_INCLUDE_DIR` when automatic detection does not match your toolchain. The build creates `build/drift_kernel.node`. Load it from Node with `createRequire()`; it exports `simulate(config) -> {states, telemetry}`. Configuration contains `parameters`, `profile` (curves/scalars), `contact`, `wall`, `collider`, a complete initial `state`, an `inputs` array and `dt`; optional `triangles` and `layers` enable a static 3D world. Coordinate units are metres, seconds and kilograms; +Y is up, yaw zero faces +Z and positive yaw turns right. State `height` is relative to `trackHeight`; the model origin adds the supplied collider `rootHeight`.

`simulate` is a trace/debug API, not the final vectorized RL API. Native C++ callers can retain an immutable World and call `step` without rebuilding it. Keep each environment's State separate. Build artifacts are ignored and platform-specific.

Source-data differential checks against the separate Drift Lab TypeScript physics live in `scripts/drift-lab/`. They read Drift Lab's sources and private profiles at runtime from a sibling `../drift-lab` checkout with installed `node_modules` (`DRIFT_LAB_ROOT` overrides the path):

```sh
node scripts/drift-lab/run.mjs validate   # differential and adapter tests
node scripts/drift-lab/run.mjs compare    # writes docs/evidence/drift-lab-parity.json
```

See [architecture](SUMMARY.md), [design](docs/design.md), [implementation plan](docs/implementation-plan.md) and [validation](docs/validation.md).

## Python training

A persistent pybind11 binding, Gymnasium environment, staged curriculum and CPU PPO training are now available. The first authored planar course has two sharp/two rounded corners and real inner/outer collision walls. Drift, nitrogen and manual small-boost actions use the existing C++ state machines.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python scripts/build-python.py
.venv/bin/python -m unittest discover -s python/tests -v
.venv/bin/python -m drift_kernel.train --stage straight --steps 8192 --envs 4
```

See [training, private profiles and replay](docs/python-training.md). Public synthetic configuration and authored geometry are included; original presets remain private runtime inputs.

The right-angle study times a fixed finish 180m beyond the bend. A separate [Orbit countersteer-duration task](docs/countersteer-training.md) learns opposite-steering + drift hold time, releases both, and maximizes speed after 0.5s under continuous nitro. It uses native duration teachers and PPO, with deterministic inference and alignment diagnostics. Original Orbit parameters are required for this task and are not distributed.

[Frozen countersteer corner training](docs/frozen-corner-training.md) exports that actor to checksummed NumPy weights, then trains a separate 20Hz driving PPO around it. The subpolicy executes at 60Hz and never receives optimizer updates. Whole-corner checkpoints are selected by failure-capped elapsed time, with disjoint validation/test starts and optional native duration audits on reached states.

## Batched environment and CUDA

The kernel is a single Real-templated source: the host `double` build stays the judge (bit-identical to the pre-refactor kernel), and the same code compiles as `float` on the CPU and as CUDA device code (one thread per environment). The right-angle `FrozenCornerEnv` runs as a batched C++ loop; in double it reproduces the Python environment bit for bit, about 22x faster on one CPU thread. The frozen countersteer actor still runs in NumPy/PyTorch between the 60Hz ticks.

```sh
.venv/bin/python scripts/build-python.py            # _native, _batch (double), _batch_f32 (float)
cmake -S . -B build/cuda -DDK_PYTHON=ON -DDK_CUDA=ON  # adds _batch_cuda for sm_89 (needs nvcc)
PYTHON=.venv/bin/python scripts/gpu/run_4090.sh      # build, parity and benchmarks on an RTX 4090
```

See [GPU design, gate results, float-vs-double findings and risks](docs/gpu.md).

## Scope and next work

Static 3D contact is implemented. Track animation, moving obstacles, forced paths/teleports, changing gravity frames, original-game route gates and lap timing are not yet ported. The Python layer implements gates/timing for the authored training course. Standalone physics uses chassis-local wheel forces on inclines, samples incoming motion for landing eligibility, and advances the steering hold timer after force evaluation. These behavior changes produce a new native fingerprint. Existing training checkpoints can be reproduced with the kernel revision they record. The Node adapter rejects unsupported takeover/trigger state; it never quietly substitutes a flat solver. A packed native batch (CPU, and CUDA prepared but not yet run on a GPU) now exists for the corner environment; browser WebAssembly bindings and advanced-course curricula remain subsequent work. Python PPO now uses persistent native instances through Gymnasium. The browser game still uses its TypeScript reference while this kernel is validated.

Manual wall contact discards the unsettled drift gauge and pauses drift gathering for the vehicle profile's cooldown (0.25 seconds by default). Settled gauge, inventory, and active boosts are preserved. Set `parameters.wallClearsDriftNitro` to `0` when running a legacy configuration that used the previous wall rule. Reproducing an older training checkpoint still requires its recorded kernel revision.

No public remote has been created. An open-source license has not yet been selected.

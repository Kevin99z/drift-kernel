# DriftKernel

A C++ arcade racing physics kernel for games and reinforcement learning.

DriftKernel simulates a vehicle in **three dimensions**. Flat tracks are the first training curriculum, not a restriction of the physics model. This initial port includes traction/steering/drift state machines, nitrogen and small boosts, braking/reverse, launch boosts, gravity/flight, persistent four-ray ground contact, pitch/roll alignment, eight-ray wall response and continuous static-triangle collision.

The core has no rendering, Python, Node or third-party runtime dependency. The caller supplies vehicle parameters, curve keys, collider geometry and collision configuration. No game models, textures, audio, extracted presets or track binaries are distributed here. The port reproduces the behavior of a TypeScript research implementation; it does not establish parity with a complete commercial engine.

## Build and test

Requires C++17 and CMake 3.16+:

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

The separate Drift Lab project runs the source-data differential checks:

```sh
cd /path/to/drift-lab
DRIFT_KERNEL_ROOT=/path/to/drift-kernel npm run test:kernel
DRIFT_KERNEL_ROOT=/path/to/drift-kernel npm run compare:kernel
```

See [architecture](SUMMARY.md), [design](docs/design.md), [implementation plan](docs/implementation-plan.md) and [validation](docs/validation.md).

## Scope and next work

Static 3D contact is implemented. Track animation, moving obstacles, forced paths/teleports, changing gravity frames, race gates and lap timing are not yet ported. The Node adapter rejects unsupported takeover/trigger state; it never quietly substitutes a flat solver. Python batch bindings, browser WebAssembly bindings and PPO are subsequent work. The browser game still uses its TypeScript reference while this kernel is validated.

No public remote has been created. An open-source license has not yet been selected.

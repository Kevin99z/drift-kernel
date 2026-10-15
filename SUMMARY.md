# DriftKernel architecture

DriftKernel is a standalone C++17 static-world, three-dimensional arcade vehicle simulation library. It accepts data from its caller and produces deterministic fixed-step state transitions without graphics or wall-clock time. The first learning curriculum uses planar courses; this is a course choice, not a 2D kernel. Persistent Python bindings now connect Gymnasium/curriculum/PPO training to the same C++ core.

## Project map

- `include/driftkernel/kernel.hpp`: public state, input, parameters, curve, collider and world interfaces.
- `src/kernel.cpp`: curve interpolation, force evaluation, integration and step ordering; analytic lab terrain adapter.
- `src/dynamics.cpp`: drift transitions, countersteer return, wheel forces and yaw integration.
- `src/boost.cpp`: nitrogen gathering/inventory, small-boost opportunities and launch boosts.
- `src/contact.cpp`: 3D quaternion pose, finite triangle rays, ground support, wall response and continuous collision.
- `bindings/node/addon.cpp`: validated Node-API trace wrapper with owned snapshots.
- `scripts/build-node.mjs`: local native addon build with Node header/compiler discovery.
- `bindings/python/module.cpp`: persistent pybind11 simulations with owned world/state and GIL-safe stepping.
- `python/drift_kernel/course.py`: immutable authored rectangle with sharp/rounded corners, road/wall triangles and finite gates.
- `python/drift_kernel/env.py`: Gymnasium inputs, structured observations, anti-farming progress rewards, time/lap logic and snapshots.
- `python/drift_kernel/rewards.py`: actual nitro-time cost, non-duplicated corner gathering and speed-feasible small-angle out-in-out shaping at sharp bends.
- `python/drift_kernel/curriculum.py`: episode-boundary advancement and resumable success windows.
- `python/drift_kernel/train.py`: CPU PPO train/resume/evaluate, versioned checkpoint manifests and run reports.
- `python/drift_kernel/replay.py`: standalone top-down native-state replay.
- `python/tests/`: native, geometry, environment and optional private TS parity tests.
- `tests/`: synthetic native C++ tests without third-party game data.
- `docs/`: design, plan and validation boundaries.

```mermaid
flowchart LR
 Caller[Parameters / geometry / input] --> Core[C++ dynamics + contact]
 Core --> State[State + telemetry]
 Python[Gymnasium / PPO] --> Bind[Persistent Python binding]
 Bind --> Core
 TS[TS differential harness] --> Node[Node-API adapter]
 Node --> Core
 State --> Node
 Node --> TS
```

## Workflow

The caller constructs a parameter/profile configuration and an immutable static World, initializes a full State, then advances `step` at a fixed dt. The returned state owns its contact history and boost/drift clocks. A Node trace invokes the same step repeatedly and serializes states for TS comparison. Restoring a snapshot and the same geometry/configuration must reproduce subsequent states.

## Important terms

### State
All implemented vehicle history needed to continue simulation: 3D position/velocity represented by planar x/z plus height/vertical velocity, pose, contact history, drift and boost lifecycle.

### World
Original-size 3D triangles with layer/winding metadata and a spatial index; smart-assistance selection changes query eligibility, not vehicle shape.

### Profile
Caller-supplied scalar values and unweighted Hermite curve keys. Proprietary presets remain outside this repository.

### Trace
The Node debugging API's complete per-step state/telemetry output. Trace serialization cost is not representative of a future packed RL batch API.

### Curriculum
Episode-boundary tasks: 60m straight, 180m rounded-corner segment, 140m targeted right angle, then a full ordered-gate lap. The right-angle exercise warm-starts with one training-only bottle; formal full laps retain a zero-bottle legal start. The first stage masks boost/brake/drift actions; later stages expose all controls. Saved scheduler state preserves the success window across training sessions.

### Small-angle drag drift
The car remains in native released-drift state after the protection period. Its instantaneous minimum sustainable slip depends on speed through the native velocity-ratio cutoff. Reward favors a small safety margin above that boundary and an outer-entry/inner-apex/outer-exit line; time without nitro incurs a separate cost.

### Corner gathering
New useful gauge, pending gauge and collected bottles form a continuous earned-tank potential. Its increase earns bounded credit during new forward corner progress. Settlement and bottle spending do not pay twice. A per-corner episode budget prevents indefinite gathering rewards and is included in observations and snapshots.

### Progress ledger
An unwrapped legal route coordinate and high-water mark; traversing credited sections again does not earn positive progress reward. Full-lap completion additionally requires ordered forward gates.

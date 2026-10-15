# DriftKernel architecture

DriftKernel is a standalone C++17 static-world, three-dimensional arcade vehicle simulation library. It accepts data from its caller and produces deterministic fixed-step state transitions without graphics or wall-clock time. The first learning curriculum will use planar courses; this is a course choice, not a 2D kernel.

## Project map

- `include/driftkernel/kernel.hpp`: public state, input, parameters, curve, collider and world interfaces.
- `src/kernel.cpp`: curve interpolation, force evaluation, integration and step ordering; analytic lab terrain adapter.
- `src/dynamics.cpp`: drift transitions, countersteer return, wheel forces and yaw integration.
- `src/boost.cpp`: nitrogen gathering/inventory, small-boost opportunities and launch boosts.
- `src/contact.cpp`: 3D quaternion pose, finite triangle rays, ground support, wall response and continuous collision.
- `bindings/node/addon.cpp`: validated Node-API trace wrapper with owned snapshots.
- `scripts/build-node.mjs`: local native addon build with Node header/compiler discovery.
- `tests/`: synthetic native tests without third-party game data.
- `docs/`: design, plan and validation boundaries.

```mermaid
flowchart LR
 Caller[Parameters / geometry / input] --> Core[C++ dynamics + contact]
 Core --> State[State + telemetry]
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

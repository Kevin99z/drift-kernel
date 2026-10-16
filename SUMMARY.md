# DriftKernel architecture

DriftKernel is a standalone C++17 static-world, three-dimensional arcade vehicle simulation library. It accepts data from its caller and produces deterministic fixed-step state transitions without graphics or wall-clock time. The first learning curriculum uses planar courses; this is a course choice, not a 2D kernel. Persistent Python bindings now connect Gymnasium/curriculum/PPO training to the same C++ core.

## Project map

- `include/driftkernel/kernel.hpp`: public double state, input, parameters, curve, collider and world interfaces.
- `include/driftkernel/core/`: the kernel as single-source Real-templated `DK_HD` code (host double judge, host float, CUDA float): curves/drift/wheel forces (`dynamics.hpp`), nitrogen and boosts (`boost.hpp`), pose, rays, ground/wall contact and continuous collision over a flat cell index (`contact.hpp`), forces and step ordering (`step.hpp`).
- `src/*.cpp`: host adapters: profile resolution into flat tables, configuration/state validation, world flattening and the public double API.
- `include/driftkernel/env/`: batched right-angle corner environment (Python-exact double semantics, course geometry, rewards, countersteer controller timers) and its CPU container.
- `cuda/`: CUDA kernels and host class of the batched environment; `clang_syntax_stub.h` for local device syntax checks.
- `bindings/python/batch_module.cpp`, `batch_cuda_module.cpp`: numpy (CPU double/float) and `__cuda_array_interface__` (GPU) batch extensions.
- `python/drift_kernel/batch_env.py`: batch wrappers with frozen-skill inference between 60Hz ticks; `native_identity.py`: audited source-fingerprint equivalences.
- `scripts/parity/`, `scripts/gpu/`: bit-exact capture/compare, batch-vs-Python parity, backend divergence, benchmarks and the RTX 4090 runner.
- `bindings/node/addon.cpp`: validated Node-API trace wrapper with owned snapshots.
- `scripts/build-node.mjs`: local native addon build with Node header/compiler discovery.
- `bindings/python/module.cpp`: persistent pybind11 simulations with owned world/state and GIL-safe stepping.
- `python/drift_kernel/course.py`: immutable authored rectangle with sharp/rounded corners, road/wall triangles and finite gates.
- `python/drift_kernel/env.py`: Gymnasium inputs, structured observations, anti-farming progress rewards, time/lap logic and snapshots.
- `python/drift_kernel/rewards.py`: actual nitro-time cost, non-duplicated corner gathering and native-phase-checked out-in-out shaping at sharp bends.
- `python/drift_kernel/curriculum.py`: episode-boundary advancement and resumable success windows.
- `python/drift_kernel/train.py`: CPU PPO train/resume/evaluate, versioned checkpoint manifests and run reports.
- `python/drift_kernel/countersteer.py`: isolated Orbit countersteer-duration environment with .5s post-release terminal-speed objective.
- `python/drift_kernel/train_countersteer.py`: native exhaustive duration teachers, actor warm-start, PPO and deterministic held-out skill evaluation.
- `python/drift_kernel/frozen_countersteer.py`: checksummed actor-only NumPy export and immutable inference, independent of whole-corner gradients.
- `python/drift_kernel/corner_env.py`: wrapper with exact 60Hz countersteer timers, native input accounting and 20Hz driving decisions.
- `python/drift_kernel/train_corner.py`: whole-corner warmup, constrained PPO, validation-time model selection and separate held-out evaluation.
- `python/drift_kernel/audit_countersteer.py`: exhaustive duration comparisons from reached native states, retaining actual boost clocks.
- `python/drift_kernel/study.py`: paired start/finish timing, failed-episode penalties, native drift-input diagnostics and controlled action sampling.
- `python/drift_kernel/replay.py`: standalone native-state replay with actual collider/road metre scale and follow/overview zoom.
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
Episode-boundary tasks: 60m straight, 180m rounded-corner segment, 250m fixed-start targeted right angle, then a full ordered-gate lap. Its fixed finish is 180m beyond the corner, so randomized starts cover 235–250m. The right-angle exercise warm-starts with one training-only bottle; formal full laps retain a zero-bottle legal start. The first stage masks boost/brake/drift actions; later stages expose all controls. Saved scheduler state preserves the success window across training sessions.

The authored planar road is 36m wide, calibrated to the median original canal route span; the start straight reference is 40m. This remains a simplified constant-width layout. Recorded vehicle and road dimensions share world metres in replay. The earlier 20m geometry is available explicitly for historical checks, and its PPO results are not directly comparable with the calibrated course.

### Small-angle drag drift
The car remains in native released-drift state after the protection period. The normalized velocity-ratio cutoff is independent of speed; a lower conditional exit-angle branch also depends on steering, yaw and prior slip. Reward favors a small safety margin above the necessary bound and an outer-entry/inner-apex/outer-exit line; time without nitro incurs a separate cost.

### Corner gathering
New useful gauge, pending gauge and collected bottles form a continuous earned-tank potential. Its increase earns bounded credit during new forward corner progress. Settlement and bottle spending do not pay twice. A per-corner episode budget prevents indefinite gathering rewards and is included in observations and snapshots.

### Progress ledger
An unwrapped legal route coordinate and high-water mark; traversing credited sections again does not earn positive progress reward. Full-lap completion additionally requires ordered forward gates.


### Timed reward studies
The right-angle task scores a finite physical finish gate rather than only route progress. Crossing time is interpolated within the final 60Hz step. Experiments rank mean start-to-finish time with each failure charged the 20s cap. Technique scores are diagnostics and bounded learning aids. Separate validation and test start seeds prevent selecting and reporting on the same episodes.

### Countersteer duration skill
A separate one-decision task chooses how long to hold opposite steering plus drift, then releases both for exactly 0.5s. It maximizes terminal speed under uninterrupted native nitro, with alignment reported only as diagnostics. Controlled mature-drift warm starts isolate the subskill; they do not establish reachable driving states or full-corner competence.

### Frozen corner controller
The duration actor is exported once to a private versioned directory with checksums and source/configuration fingerprints. The driving actor keeps the five existing controls and requests the skill with opposite steering plus drift. Its hold and 30 neutral ticks run without changing C++ equations or gifting nitro. Real nitro/small-boost buttons remain available. Observations/snapshots include timers. A constrained finish requires released drift around the apex and an actual native return from that same uninterrupted drift, completed after the bend. The original standalone environment stays unchanged.

# Validation

The public kernel tests use synthetic parameters and geometry. Run CMake/CTest as described in README; assertions remain enabled in release test executables.

`node scripts/drift-lab/run.mjs validate` and `compare` perform step-by-step differential checks against the private Drift Lab TypeScript physics, using its existing source profiles at runtime; see README. The comparison tolerance is `1e-7 + 1e-8 * abs(reference)` per numeric field. Yaw and slip angles are compared modulo 2π, because ±π represent the same direction at an exactly reversed heading. Discrete drift states, buttons and event counters must agree. Full snapshots include persistent contacts; saved/restored runs must reproduce the uninterrupted C++ trajectory.

The cases cover acceleration, reverse, trigger/release/countersteer, held nitrogen, manual and automatic double small boosts, launch boost, flight, analytic ramps, original-sized four-ray ground support, slope crests and landing, inclined pose/partial support, eight-ray walls, a real canal collision mesh and seeded inputs. This does not prove every possible native branch or every source map is restored.

Node trace timings include marshaling, world construction and full output serialization; they are not a training throughput benchmark. No speedup claim is made before a persistent packed batch API is measured.

The spatial index rejects nonfinite coordinates, coordinates beyond ±10,000,000 metres, more than 1,000,000 cell references for one triangle or 10,000,000 references in one world. Ray queries reject traversal rectangles larger than 1,000,000 cells. Contact integration rejects workloads requiring more than 100,000 substeps in one tick. These are explicit resource guards that throw, not physical clipping or enlarged collision surfaces. The Node trace API is limited to 65,536 steps per call.

## First validation run — 2026-10-15

On the development arm64 macOS host with Node 24.20.0 and AppleClang 16, Debug and Release CTest both passed (two executables). The private TS suite passed 28 differential/adapter tests and the complete app suite passed 137 files / 1506 tests. The app TypeScript/Worker type checks and Vite build passed; the existing bundle-size warning remains.

Eighteen trajectory reports covered 12,366 physical steps; all fields/events met the documented comparison rules. The largest positional discrepancy in that set was approximately 2.50e-9 metres on the original canal collision fixture. These are finite test scenarios, not proof of identical behavior on every map or arbitrarily long trajectories.

2026-10-16: the checks moved from Drift Lab into `scripts/drift-lab/` unchanged in substance (vitest assertions became `node:test`). Against Drift Lab master, `validate` passed 29/29 (28 differential/adapter tests plus the export check), `compare` reproduced the 18 reports with a largest positional discrepancy of 2.50e-9 metres, the re-exported Orbit configuration matched the training preset's `physicsSha256`, and Python/TS parity passed 11 traces / 8074 steps.

An independent review identified and resolved three issues: exceptional Node handle-scope cleanup, unbounded ray-grid traversal, and incomplete native input/result validation. Child-process, query-budget, nonfinite-result, direct C++ validation and assistance/normal-sign regression cases pass. Release tests explicitly undefine NDEBUG so checks remain active.

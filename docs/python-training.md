# Python curriculum/PPO training

This framework uses the same three-dimensional C++ core already checked against the TypeScript reference. Python owns observations, time-attack progress, rewards and curriculum; it does not reimplement vehicle forces. The first course is authored planar geometry inspired by a canal overhead layout: 300×500m rectangular centerline, a calibrated 36m lane, two sharp and two 32m rounded corners, approximately 1572.47m long. Inner and outer walls are real layer-14 collision triangles. Out-of-course states terminate as failures; there is no position clamp or teleport to keep an agent on the road.

The 36m width is the median horizontal span of 96 original canal route cross-sections; the start straight spans 40m. This is a representative constant width, not a reconstruction of every variable-width road segment. The prior authored lane was 20m. `Course.canal_rectangle(width=20.)` explicitly reproduces that historical geometry. See [calibration evidence](evidence/canal-scale-calibration.json). Vehicle dimensions and native dynamics are unchanged.

## Install and build

Requires Python 3.10+ (this run used 3.12), C++17 and pybind11. From the standalone repository:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python scripts/build-python.py
.venv/bin/python -m unittest discover -s python/tests -v
```

Use a Python 3.10+ interpreter for the first command. This development checkout already has a Python 3.12 `.venv`; its system `python3` is older, so run the prepared `.venv/bin/python` directly.

Editable installation is currently the supported Python packaging workflow; binary wheels are not published. Source-checkout fingerprints are required when saving/loading training checkpoints. On the development Mac the build script selects installed Command Line Tools Clang 16; `CXX` overrides it.

Public examples/tests use an independently authored synthetic vehicle. Private game profiles are optional runtime inputs and remain outside Git. The integration exporter in the separate Drift Lab project writes composed Orbit data once:

```sh
cd /path/to/drift-lab
node scripts/export-kernel-training-config.mjs /path/to/drift-kernel/.local/orbit-training.json --interop
```

`--interop` also writes ignored reference traces for Python/TS parity tests. `DRIFT_INTEROP_PATH` overrides the test fixture path; an explicit invalid path fails, while an absent default private file skips those checks. Do not commit these private exports to the standalone repository.

## Run PPO

```sh
# Independent synthetic preset, without the private game project:
.venv/bin/python -m drift_kernel.train --stage straight --steps 8192 --envs 4

# Local private preset, curriculum from straight through corner to full lap:
.venv/bin/python -m drift_kernel.train --config .local/orbit-training.json \
  --stage auto --steps 32768 --envs 4 --output .local/runs/experiment

# Continue weights and the saved curriculum success window/history:
.venv/bin/python -m drift_kernel.train --config .local/orbit-training.json \
  --stage auto --resume .local/runs/experiment/ppo.zip --steps 8192 \
  --output .local/runs/continued

# Fixed-start full-lap evaluation (does not change weights):
.venv/bin/python -m drift_kernel.train --config .local/orbit-training.json \
  --resume .local/runs/experiment/ppo.zip --eval-only --eval-stage full \
  --output .local/runs/full-evaluation
```

A short smoke run demonstrates real rollout collection, PPO updates, saving/loading and evaluation. It does not establish full-lap mastery or competitive times. PPO uses a small 64×64 MLP on CPU. Default four `DummyVecEnv` environments are persistent native simulations but run sequentially; `--vec-env subproc` selects SB3 subprocess workers with independent instances. There is no claim of a native packed batch implementation yet. Policy decisions run at 20Hz over 60Hz physics; every executed physical step checks validity, gates and termination. Time is simulated time, independent of machine speed.

## Inputs and observations

The action space is `MultiDiscrete([3,2,2,2,2])`: steer left/neutral/right, brake, drift, nitrogen, small boost. Forward throttle stays on. Input levels are passed directly to C++, preserving held-nitrogen chaining and manual-small-boost rising edges. Braking interrupts all acceleration boosts. The straight stage masks brake/drift/nitrogen/small-boost controls until later tasks; rounded-corner, right-angle and full stages expose all five controls. Automatic small boost follows the supplied vehicle configuration; manual control remains available for the second opportunity and other eligible windows.

Observation schema version 4 contains body-local velocity/slip/yaw, lane position/heading, distances to actual walls, vehicle/drift/boost history and eligibility clocks, previous control state, goal/stage/gate progress, and local 3D lookahead features (zero course height in this authored planar course). Fixed scaling/feature names, reward version, course geometry, physics settings and implementation hashes travel with checkpoints; incompatible models are rejected. This initial schema is for flat-course training, and will need deliberate extension/evaluation for advanced three-dimensional courses.

Rewards credit new legal forward progress, charge simulation time, discourage reversing/collisions and award goal completion. Reward version 7 also charges every second without actual nitro propulsion and shapes mature small-angle drag drift on an out-in-out line through geometric right-angle bends. Nitrogen stock, drift duration and button presses alone do not earn reward. A high-water ledger prevents repeated reversing over the same section from farming progress. Local route projection checks reject disconnected paths while allowing the legitimate discontinuity of nearest projection through a sharp miter. Ordered finite forward gates are required for a full lap. The initial collision penalty/count is a proxy from abrupt speed loss near a wall, not an exact native impact-event count.

Straight, rounded-corner and right-angle tasks are explicitly training segments, with warm/randomized initial conditions where configured. Formal full-lap evaluation uses a fixed legal start, zero bottles and the actual launch boost. Segment success is never reported as a formal lap. Actual lap time interpolates the final physical-step gate crossing. Goal/failure is `terminated`; an artificial time cap is `truncated`, preserving Gym/SB3 terminal-observation semantics.

## Nitro and right-angle rewards (version 7)

- The long-exit right-angle task primarily rewards completion (100 points) and charges 1 point per simulated second, plus the separate non-nitro cost below. Other curriculum stages retain their earlier time/completion scales. Final experiment ranking uses actual start-to-finish time, not training reward.
- Each non-nitro second costs an additional **0.25**, including empty stock, launch boost and small boost. A held button without a usable bottle does not avoid the cost. Native pre-step clocks and bottle activation determine whether nitro propels the actual force tick; a bottle collected at tick end counts from the next tick. Braking applies the penalty immediately.
- The course derives its two actual 90-degree vertices from geometry. The drag-drift zone is 35m before/after each vertex. Its target is **outer entry → inner apex → outer exit**: target lateral position moves smoothly from +half-lane/2 to −half-lane/2 within 10m of the apex, then back out. The sign is mirrored for right turns.
- The necessary mature-drift angle bound comes from the **normalized** native `sideSlip = lateral_speed / speed`: the ratio branch tests `abs(tan(slip)) > drift_sustain_ratio`, independent of speed. Its unconditional cutoff is about 53.471°. A separate conditional branch above the vehicle's `exitAngle` depends on steering, yaw and previous slip. The shaping lower bound is the smaller of these two angles, with a 2° preferred margin and 12° window; it is necessary, never sufficient for sustained drift. In the current original Orbit export `exitAngle` is 40°.
- Both endpoints must actually remain in grounded native drag drift, beyond trigger/protection time, with `forceSlip` true, actual I input released and yaw into the bend. Native phase alone does not prove I release (`ahead` can retain released phase with I held). The earlier `atan(cutoff / speed)` formula and its improperly scaled history fixture were incorrect; reward version 7 corrects them. No vehicle force or drift-transition parameter is changed.
- The maximum bonus is **0.02 per metre** (20% of the base 0.1/m progress reward), multiplied by angle and line quality. It uses only new high-water progress, capped by actual physical movement at a projection discontinuity. Stationary drift, reverse/repeated traversal, held-I drift, round corners and large slip angles earn none.

- **Corner gathering:** add 2 points per newly earned usable tank-equivalent, including partial gauge and pending drift gauge. The earning potential is `nitroCollected + clamp(nitroGauge + max(0, nitroPending), 0, capacity) / capacity`, where `capacity = driftMaxGauge - driftGaugeMinus`. Differences pay only new gathering; pending settlement, bottle conversion, using a bottle and the training gift cannot independently pay again. Wasted/full-inventory gathering is excluded; using a slot can make new gathering useful again. This is a training score, not a change to native collection speed.
- Gathering must occur in the same ±35m sharp-corner zone, with legal new forward progress and ground contact. Credit is capped at 0.04 tank-equivalents per NEW metre of physical forward traversal and 2 tank-equivalents per corner per episode (maximum 4 points). Waiting, reversing or revisiting credited route does not pay. The bonus is separate from the harder small-angle/line-quality bonus, so early policies can first discover useful gathering; both drift collection and genuine native automatic gathering qualify.

`info.reward_components`, episode `reward_totals`, `nitro_active_seconds` and `nitro_inactive_seconds` expose the objective. Snapshots preserve reward totals and per-corner gathering budgets. Observation version 4 also exposes the nearest sharp corner’s remaining gathering budget. Checkpoint fingerprints include reward code/version; earlier reward/observation checkpoints are incompatible with this objective.

## Targeted right-angle training

```sh
.venv/bin/python -m drift_kernel.train --config .local/orbit-training.json \
  --stage right_angle --steps 65536 --envs 4 --eval-episodes 4 \
  --output .local/runs/ppo-right-angle-v5
```

This segment begins 55–70m before either sharp bend at 35m/s, on the outer approach. Its fixed physical finish gate lies 180m past that bend, making the fixed-start segment 250m and randomized segments 235–250m, with a 20s cap. Gate width and road membership are checked; progress bookkeeping alone cannot complete the segment. `segment_seconds` interpolates the actual gate crossing and `finish_speed_kmh` records interpolated finish speed. It supplies one training-only bottle and no launch boost; all actions remain available. Fixed evaluations alternate both bends; training randomizes bend/start position/heading. Full-lap starts still have zero bottles and the original launch boost. Automatic curriculum order is straight → rounded corner → right angle → full lap. Segment success alone does not prove optimal laps or learned out-in-out drag drift: inspect replay and separate nitro/line reward totals.

## Reward exploration and timing-first evaluation

`--reward-preset gather` is the existing gather/strict-drift baseline and remains the default. `dense` adds independent out-in-out line feedback and actual drift-control feedback, rather than requiring every target condition simultaneously. Protected initiation gets a small physical-slip signal; mature drag drift scores more, with a soft preference for the conditionally feasible angle. Mature held-I states receive no new drift-control bonus and cost 0.5 points/sec in the corner, without disabling valid re-presses. All positive shaping remains capped by new progress and physical travel.

`dense_wall` also charges up to 2 points/sec when the yaw-projected original collider footprint is within 0.3m of a wall. This is a planar proximity proxy for sustained wall rubbing, not a new collision solver or exact impact event. The vehicle's native forces, collision geometry, boost and gathering logic are unchanged.

```sh
.venv/bin/python -m drift_kernel.train --config .local/orbit-training.json \
  --stage right_angle --reward-preset dense_wall --steps 65536 --seed 42 \
  --output .local/runs/timed-wall

.venv/bin/python -m drift_kernel.study --config .local/orbit-training.json \
  --checkpoint .local/runs/timed-wall/ppo.zip --temperature 0.5 \
  --start-seed 22000 --episodes 40 --output .local/studies/timed-wall-test
```

The training CLI's existing end-of-run smoke uses greedy actions; `study` measures the explicitly selected deployment controller. Plain stochastic, greedy and temperature-0.5 actions are separately labeled. Temperature changes action probabilities only; it does not alter key meanings, decision frequency or car parameters. The policy decides at 20Hz; study holds each decision for three 60Hz physics steps and measures every step.

Study reports actual segment crossing times, finish speed, completion, native collection/small-boost counters, mature held-I time, released drag-drift time, small-angle time, line error and box-wall proximity. Failures count as 20s for the primary mean; means over successes alone are secondary and labeled. See [protocol and results](reward-exploration.md).

The next subskill is trained separately: [Orbit countersteer duration](countersteer-training.md). Its only graded objective is speed after opposite steering + drift are released together and the car runs straight for 0.5s under uninterrupted nitro. Whole-corner driving integration remains subsequent work.

## Replays and diagnostics

Every run saves `ppo.zip`, compatible `ppo.json`, `summary.json`, `replay.json` and standalone `replay.html`. The HTML displays recorded C++ states with play/pause, scrub, playback speed, phase, nitrogen and small-boost telemetry. Displayed controls are the effective curriculum-filtered actions; JSON also retains requested policy actions. It is a replay viewer, not a browser/WASM implementation of the kernel.

Vehicle rectangles now use the replay's actual native collider width/length in metres, with exactly the same scale as road geometry. The former fixed 10×18 pixel marker exaggerated the car at full-map scale. Follow/Full map and 1×/4×/8×/16× zoom change the shared view transform, not physical dimensions. For original Orbit, the box is approximately 1.28×2m and 36m corresponds to 28.1 car widths. The viewer prints both dimensions and their ratio.

`save_replay(..., collider=config['collider'])` requires explicit vehicle dimensions. To redraw a pre-calibration JSON file, call `render_replay(path, saved_payload, collider=original_config['collider'], road_width=20.)`; it preserves every recorded geometry array, frame and summary. Never stretch an old trajectory onto the new road. The currently opened `ppo-v2-straight` replay has been redrawn this way; its 20m geometry is retained. `.local/runs/canal-scale-check/replay.html` is a separate new 36m diagnostic.

Changing the lane updates course/environment and implementation fingerprints, so old 20m PPO checkpoints and snapshots are rejected by current training loaders. Start new whole-corner training on the calibrated course; old metrics below remain historical. The frozen standalone countersteer actor still loads unchanged because its task uses an unbounded flat surface and its native/configuration fingerprint is independent of course geometry.

```sh
# Clearly labeled scripted driver for checking the complete course geometry:
.venv/bin/python -m drift_kernel.demo --config .local/orbit-training.json

# Real private TS drift-input exercises against this course's actual walls:
.venv/bin/python -m drift_kernel.boost_check .local/python-interop.json

# Optional local replay server (bind only to localhost):
.venv/bin/python -m http.server 5202 --bind 127.0.0.1 --directory .local/runs
```

Native snapshots own all implemented drift/boost/contact history. Environment snapshots also own reward ledger, ordered-gate cursor, curriculum phase, cadence compatibility and RNG state; failed restores preserve the existing state. Training checkpoint resume restores policy/optimizer and curriculum scheduling, then starts fresh episodes; it is not a bit-exact resume of in-flight rollout buffers.

## Earlier reward-v1 verified local run — 2026-10-15

- Python unittest: 33 passed, including private TS parity (11 traces / 8074 steps, maximum position error 2.56e-13m). Native CTest: 2/2 passed. Complete TS app suite: 138 files / 1507 tests passed.
- Current observation-v2 Orbit PPO: 32,768 straight-stage decisions, about 31.97 seconds of training wall time, two fixed-start evaluations both completed the 60m segment without collision. These are two smoke episodes, not a generalization claim.
- A further 8,192 decisions restored the saved model, advanced curriculum to corner, and saved scheduling state. Both fixed-start corner evaluations timed out: corner/full-lap policy competence remains unproven.
- Separate scripted geometry driver completed a valid 40-gate full lap in 43.151 seconds and collected/used nitrogen. Two real drift-input exercises on the same solid-walled course each used two small boosts without leaving the track. These diagnostic runs are explicitly not PPO performance.
- A two-process, 256-decision synthetic PPO smoke passed after allowing local Unix sockets required by Python forkserver.

See [machine-readable evidence](evidence/python-training-smoke.json) and [replay screenshot](images/planar-training-replay.png). Training weights, full traces and private profiles remain under ignored `.local/`; only aggregate reports and authored source/tests are committed.


## Reward-v2 targeted run — 2026-10-15

Python tests: 43 passed; native CTest: 2 passed; private TS/Python parity: 11 traces / 8074 steps. The then-reported speed-dependent mature-drift probe was later found to seed incorrectly scaled previous side-slip and ratio values. Its derived angle claim is invalid; version 7 replaces that fixture with consistent normalized history and conditional native probes.

After a disk-full interruption before saving, a clean 65,536-decision right-angle run completed in about 80.4 seconds and saved weights/manifests/replay. Both corners passed four alternating fixed-start evaluations; each took 8.883 seconds with three collision-proxy events and 2.933 seconds of actual nitro propulsion. The last 32 randomized training episodes completed, but deterministic evaluation on 20 unseen randomized starts passed only 3/20 (mean 14.105s including timeouts). Every fixed evaluation had zero shaped corner-drift reward: the policy still uses wall-contact braking and has **not** learned the intended small-angle out-in-out line. This is initial turn completion, not competitive or full-lap competence.

See [aggregate evidence](evidence/right-angle-reward-v2.json). Local weights/replay remain in ignored `.local/runs/ppo-right-angle-r2/`.


## Reward-v3 corner-gather run — 2026-10-15

49 Python tests and 2 native CTest executables passed, including actual native gathering, settlement/no-double-pay cases, inventory waste, progress/distance caps and budget snapshot/reset/atomic-restore checks. Private TS/Python parity remains 11 traces / 8074 steps; the vehicle core and collection rates are unchanged.

A fresh 65,536-decision Orbit right-angle run completed in about 77.5 seconds. Four alternating fixed-start evaluations passed 2/4: one bend took 6.317s, the other timed out. On the same 20 held-out randomized seeds used for the earlier reward-v2 probe, 13/20 completed and 8/20 earned at least one new bottle. This is one seeded short run, not evidence of robust or optimal driving; the target small-angle out-in-out technique remains unproven. A saved-model CLI reload/evaluation also completed successfully.

See [aggregate reward-v3 evidence](evidence/corner-gather-reward-v3.json). Local weights, replay and detailed reports are under ignored `.local/runs/ppo-right-angle-r3/`.

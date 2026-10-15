# Python curriculum/PPO training

This framework uses the same three-dimensional C++ core already checked against the TypeScript reference. Python owns observations, time-attack progress, rewards and curriculum; it does not reimplement vehicle forces. The first course is authored planar geometry inspired by a canal overhead layout: 300×500m rectangular centerline, 20m lane, two sharp and two 32m rounded corners, approximately 1572.47m long. Inner and outer walls are real layer-14 collision triangles. Out-of-course states terminate as failures; there is no position clamp or teleport to keep an agent on the road.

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

The action space is `MultiDiscrete([3,2,2,2,2])`: steer left/neutral/right, brake, drift, nitrogen, small boost. Forward throttle stays on. Input levels are passed directly to C++, preserving held-nitrogen chaining and manual-small-boost rising edges. Braking interrupts all acceleration boosts. The straight stage masks brake/drift/nitrogen/small-boost controls until later tasks; corner and full stages expose all five controls. Automatic small boost follows the supplied vehicle configuration; manual control remains available for the second opportunity and other eligible windows.

Observation schema version 2 contains body-local velocity/slip/yaw, lane position/heading, distances to actual walls, vehicle/drift/boost history and eligibility clocks, previous control state, goal/stage/gate progress, and local 3D lookahead features (zero course height in this authored planar course). Fixed scaling/feature names, reward version, course geometry, physics settings and implementation hashes travel with checkpoints; incompatible models are rejected. This initial schema is for flat-course training, and will need deliberate extension/evaluation for advanced three-dimensional courses.

Rewards credit new legal forward progress, charge simulation time, discourage reversing/collisions and award goal completion. Nitrogen stock, drift time and boost presses do not directly earn reward. A high-water ledger prevents repeated reversing over the same section from farming progress. Local route projection checks reject disconnected paths while allowing the legitimate discontinuity of nearest projection through a sharp miter. Ordered finite forward gates are required for a full lap. The initial collision penalty/count is a proxy from abrupt speed loss near a wall, not an exact native impact-event count.

Straight and corner tasks are explicitly training segments, with warm/randomized initial conditions where configured. Formal full-lap evaluation uses a fixed legal start, zero bottles and the actual launch boost. Segment success is never reported as a formal lap. Actual lap time interpolates the final physical-step gate crossing. Goal/failure is `terminated`; an artificial time cap is `truncated`, preserving Gym/SB3 terminal-observation semantics.

## Replays and diagnostics

Every run saves `ppo.zip`, compatible `ppo.json`, `summary.json`, `replay.json` and standalone `replay.html`. The HTML displays recorded C++ states with play/pause, scrub, playback speed, phase, nitrogen and small-boost telemetry. Displayed controls are the effective curriculum-filtered actions; JSON also retains requested policy actions. It is a replay viewer, not a browser/WASM implementation of the kernel.

```sh
# Clearly labeled scripted driver for checking the complete course geometry:
.venv/bin/python -m drift_kernel.demo --config .local/orbit-training.json

# Real private TS drift-input exercises against this course's actual walls:
.venv/bin/python -m drift_kernel.boost_check .local/python-interop.json

# Optional local replay server (bind only to localhost):
.venv/bin/python -m http.server 5202 --bind 127.0.0.1 --directory .local/runs
```

Native snapshots own all implemented drift/boost/contact history. Environment snapshots also own reward ledger, ordered-gate cursor, curriculum phase, cadence compatibility and RNG state; failed restores preserve the existing state. Training checkpoint resume restores policy/optimizer and curriculum scheduling, then starts fresh episodes; it is not a bit-exact resume of in-flight rollout buffers.

## Verified local run — 2026-10-15

- Python unittest: 33 passed, including private TS parity (11 traces / 8074 steps, maximum position error 2.56e-13m). Native CTest: 2/2 passed. Complete TS app suite: 138 files / 1507 tests passed.
- Current observation-v2 Orbit PPO: 32,768 straight-stage decisions, about 31.97 seconds of training wall time, two fixed-start evaluations both completed the 60m segment without collision. These are two smoke episodes, not a generalization claim.
- A further 8,192 decisions restored the saved model, advanced curriculum to corner, and saved scheduling state. Both fixed-start corner evaluations timed out: corner/full-lap policy competence remains unproven.
- Separate scripted geometry driver completed a valid 40-gate full lap in 43.151 seconds and collected/used nitrogen. Two real drift-input exercises on the same solid-walled course each used two small boosts without leaving the track. These diagnostic runs are explicitly not PPO performance.
- A two-process, 256-decision synthetic PPO smoke passed after allowing local Unix sockets required by Python forkserver.

See [machine-readable evidence](evidence/python-training-smoke.json) and [replay screenshot](images/planar-training-replay.png). Training weights, full traces and private profiles remain under ignored `.local/`; only aggregate reports and authored source/tests are committed.

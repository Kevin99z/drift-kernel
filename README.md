# DriftKernel

DriftKernel is a headless C++17 simulator for arcade kart racing. Give it a car, a control input and a time step. It returns the next vehicle state and telemetry. You can run one car from C++, branch a maneuver from a saved state in Python, or train a driving policy and watch its replay in a browser.

The physics covers steering and braking, drift initiation and recovery, nitro collection and use, launch and small boosts, flight, suspension, landings and wall contact on static 3D triangle meshes. The core has no rendering or third-party runtime dependencies.

| Goal | Start here | Data needed |
| --- | --- | --- |
| Run a 50 Hz simulation and repeat the same inputs | [Python simulation](#python-simulation) | Included synthetic kart |
| Run full-track races | [Race batches](#race-batches) | A local Pirate Bay or Space race configuration |
| Train PPO and inspect a lap or segment | [Training and replay](#training-and-replay) | Included kart and walled course |
| Embed the physics in an application | [C++ integration](#c-integration) | Your vehicle parameters and optional track geometry |
| Train a cornering skill or batch many cars | [Corner experiments and CUDA](#corner-experiments-and-cuda) | Synthetic kart for batches, private Orbit profile for the duration study |
| Compare traces against Drift Lab | [Node and Drift Lab](#node-and-drift-lab) | A compatible Drift Lab checkout for the comparison |

## Physics and decision rates

**Physics rate** controls how often the car moves. **Decision rate** controls how often the policy can change inputs. The two rates are independent settings subject to the constraints of each interface.

| Interface | Physics | Decisions |
| --- | --- | --- |
| C++ `race::step` and Python `Simulation` | Caller supplies `dt` in seconds, with `0 < dt <= 1/30` | Supply an input per tick or hold it across ticks |
| Python `RaceBatch` | 50 Hz | Hold an action for one to three ticks |
| Gymnasium `DriftEnv` | Defaults to 60 Hz | Defaults to 20 Hz. The number of ticks per decision must be an integer |
| Bundled `drift-train` CLI | 60 Hz | 20 Hz, three ticks per decision |

The Node addon, Python `Simulation` and `RaceBatch` use [the same C++ racing step](src/race.cpp). The goal is to reproduce Drift Lab given matching parameters, geometry, initial state, ordered input events and tick rate. The race snapshot includes motion samples, steering and release history, wall rotation, and equipped kart and pet Exceed timers. Use a complete snapshot when branching mid-drift.

## Python simulation

Run the commands from the DriftKernel repository root. Use Python 3.10+ with development headers and a C++17 compiler. These examples use a POSIX shell.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e .
python scripts/build-python.py _native
```

The editable install provides the Python package and dependencies. The build script compiles the extension into `build/python` for the active interpreter. Run it again after changing the C++ sources or Python version. Set `CXX` to select a compiler.

Run this in Python to accelerate for one simulated second, restore the starting state and reproduce the result.

```python
from drift_kernel import Simulation, synthetic_config

cfg = synthetic_config()
cfg["dt"] = 1 / 50
sim = Simulation(cfg)
start = sim.snapshot()
keys = dict(throttle=True, steer=0, brake=False, drift=False,
            boost=False, smallBoost=False)
result = sim.step(keys, 50)
print(result["state"]["tick"], result["telemetry"]["speed"])

sim.restore(start)
assert sim.step(keys, 50) == result
```

`step(keys, 50)` holds the controls for 50 ticks and returns the final state and telemetry. Call `step(keys)` once per tick to capture a trace. With no mesh, the car drives on an analytic plane. Passing `triangles=[]` creates an empty world with no supporting ground.

## Race batches

Build both extensions with `python scripts/build-python.py _native _web50`. The public name is `RaceBatch`. The binary name `_web50` and the alias `PirateBatch` are retained for existing scripts.

The example below uses a local Space race export. It needs an entire race configuration, including a supported web revision (`masterCommit`), composed vehicle profile, spawn, geometry, timing gates and route. Space also needs its mechanisms and preview data. The single-car Orbit export described below has no course. No private track data or policy weights are distributed here.

```python
import json
from pathlib import Path
from drift_kernel import RaceBatch

config = json.loads(Path(".local/space.json").read_text())
batch = RaceBatch(config, slots=1)
initial = batch.reset([0], ["standard"])
print(initial["obs"].shape[-1])
start = batch.snapshot([0])
# Slot 0, straight ahead without boost (action 5), two physics ticks.
result = batch.step([0], [5], [2])
print(result["rows"][0]["elapsed_s"], result["obs"].shape)
batch.restore([0], start)
assert batch.step([0], [5], [2])["rows"] == result["rows"]
```

Use the last dimension of `obs` for the policy input width. Older Space metadata reports the 186 base features even when the returned tensor includes the preview and has 530 entries.

Each slot has an independent state. Use the returned action mask for policy decisions. Alternate holds of two and three ticks for an average of 20 decisions per second, or use one tick for 50 Hz. The [course implementation](src/race_batch.cpp) supports the two-lap Pirate Bay and single-run Space course formats. Recorded revisions retain their original wall rules and numerical rounding. The 20-action race controller does not add buttons for Exceed. Use ordered `boostCommands` with `Simulation` to test equipped cars.

## Training and replay

The bundled course is a flat, walled circuit with two rounded corners and two right-angle turns. The first example trains on its 60 m start straight. No external game files or GPU are required.

```sh
python -m drift_kernel.train --stage straight --steps 16384 --envs 4 \
  --output .local/runs/first
```

Open `.local/runs/first/replay.html` in a browser to watch the first deterministic evaluation episode from above. The page is self-contained. The run directory also contains the following files.

| File | Contents |
| --- | --- |
| `replay.json` | Recorded trajectory and course for analysis |
| `summary.json` | Training history, evaluation results, finish or failure reasons and times |
| `ppo.zip` and `ppo.json` | Stable-Baselines3 checkpoint and matching configuration, schema and curriculum metadata. Keep them together |

Continue the policy with the automatic curriculum, or evaluate the original checkpoint without training. Use separate output directories because evaluation also writes a checkpoint and replay.

```sh
python -m drift_kernel.train --stage auto --resume .local/runs/first/ppo.zip \
  --steps 8192 --envs 4 --output .local/runs/continued

python -m drift_kernel.train --resume .local/runs/first/ppo.zip \
  --eval-only --eval-episodes 3 --output .local/runs/eval
```

The curriculum advances from `straight` to `corner`, `right_angle` and `full` after at least 80% success over the last 32 episodes of each stage. Only `full` measures a complete lap of the included circuit. Use `--eval-stage full` to test a checkpoint on that lap. A short run checks the pipeline and may still time out.

### Use your own policy

The Gymnasium action is `[steering, brake, drift, nitro, small_boost]`. Steering uses `0/1/2` for left/straight/right, while raw physics commands use `-1/0/1`. The other four controls are binary. Throttle stays on. Only steering is active in the straight stage.

```python
from drift_kernel import synthetic_config
from drift_kernel.env import DriftEnv

env = DriftEnv(synthetic_config(), stage="straight", physics_hz=50, decision_hz=50)
obs, info = env.reset(seed=42, options={"randomize": False})
while True:
    obs, reward, terminated, truncated, info = env.step([1, 0, 0, 0, 0])
    if terminated or truncated:
        print(info["reason"], info["elapsed_seconds"])
        break
env.close()
```

See [training and reward details](docs/python-training.md) for observations, course geometry and evaluation. To run the CPU test suite, build all three Python extensions first.

```sh
python scripts/build-python.py
python -m unittest discover -s python/tests
```

## C++ integration

Build and test the core independently of Python and Node with CMake 3.18+.

```sh
cmake -S . -B build/cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build/cmake -j 2
(cd build/cmake && ctest --output-on-failure)
```

Link the `driftkernel` CMake target. The caller supplies vehicle parameters, curves, collider dimensions and initial state. Build a [`World`](include/driftkernel/kernel.hpp) once for a static mesh, share it across cars and keep each car's state separate.

```cpp
#include <driftkernel/race.hpp>

driftkernel::Telemetry advance(driftkernel::race::Vehicle& car,
                               const driftkernel::race::Frame& input,
                               const driftkernel::Parameters& params,
                               const driftkernel::World& world) {
    auto resolved = driftkernel::resolveParameters<double>(params);
    driftkernel::race::ProfileValues profile(params);
    auto result = driftkernel::race::step(car, input, *resolved, profile, world);
    car = result.state;
    return result.telemetry;
}
```

Units are metres, seconds and kilograms. +Y points up, yaw zero faces +Z, and positive yaw turns right. The overload above advances one 50 Hz tick. Cache the resolved parameters and profile outside a hot loop. Pass a world pointer and an explicit `dt` to use another tick rate. A null pointer selects analytic terrain.

Manual wall contact clears unsettled drift gauge and pauses gathering for the profile cooldown (default 0.25 s). Settled gauge, stocked nitro and active boosts survive. Legacy profiles can set `parameters.wallClearsDriftNitro` to `0`.

## Corner experiments and CUDA

The right-angle batch uses the templated `driftkernel::step` solver. Its policy receives 95 driving features and controls steering, braking, drift, nitro and small boost directly. Each 20 Hz action spans up to three 60 Hz ticks. Use `DriftEnv(config, stage="right_angle", legacy=True)` for the single-car reference to this batch. The default `DriftEnv` uses the racing solver. Snapshots cannot be exchanged between solvers. Keep the matching source revision with each checkpoint.

- [Countersteer training](docs/countersteer-training.md) learns how long to hold opposite steering and drift. It measures speed half a second after release and requires a private Orbit profile.
- [Batched simulation](docs/gpu.md) uses the same templated physics in CPU double precision (`_batch`), CPU single precision (`_batch_f32`) and CUDA single precision (`_batch_cuda`). Precision changes can alter a trajectory. Compare results with the same backend and profile.

On a Linux RTX 4090 host with CUDA 12, nvcc and CUDA-enabled PyTorch, run the synthetic build, parity checks and benchmarks with `PYTHON=.venv/bin/python scripts/gpu/run_4090.sh`. Reports go to `build/gpu-report/`. The CUDA target accelerates the corner environment. The introductory PPO command runs on CPU.

## Node and Drift Lab

With Node.js and its C headers installed, run `node scripts/build-node.mjs`. Set `NODE_INCLUDE_DIR` to the directory containing `node_api.h` if detection fails. The addon exports `simulate(config)` for traces of up to 65,536 ticks. Each input produces one state and one telemetry record. This example uses the Python setup above to supply a complete initial state.

```sh
python - <<'PY' > build/trace.json
import json
from drift_kernel import Simulation, synthetic_config

cfg = synthetic_config()
keys = dict(throttle=True, steer=0, brake=False, drift=False,
            boost=False, smallBoost=False)
print(json.dumps(dict(cfg, state=Simulation(cfg).snapshot(), inputs=[keys] * 12)))
PY
node -e 'const dk = require("./build/drift_kernel.node"); console.log(dk.simulate(require("./build/trace.json")).states.length)'
```

The optional [differential checks](docs/validation.md) read TypeScript sources, installed Node dependencies and private assets from `../drift-lab`. Set `DRIFT_LAB_ROOT` for a different location. Keep exported vehicle profiles and traces local.

```sh
node scripts/drift-lab/run.mjs export .local/orbit-training.json --interop
node scripts/drift-lab/run.mjs validate
node scripts/drift-lab/run.mjs compare .local/drift-lab-parity.json
python -m unittest discover -s python/tests -p test_interop.py
```

Pass the exported profile to the trainer with `--config .local/orbit-training.json`. The differential suite exercises 50 and 60 Hz, including drift transitions, wall and ground contact, airborne motion and boost timing. The report records both Git revisions and the first mismatch per trace. Repeat the comparison after changing either physics implementation. Passing these scenarios does not establish parity for every course or arbitrary recording. Forced paths, changing gravity frames and animated obstacles are outside the static-world adapter.

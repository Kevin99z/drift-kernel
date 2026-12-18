# DriftKernel

DriftKernel is a headless C++17 simulator for arcade kart racing. Give it a car, a control input and a time step. It returns the next vehicle state and telemetry. You can run one car from C++, branch a maneuver from a saved state in Python, or train a driving policy and watch its replay in a browser.

The physics covers steering and braking, drift initiation and recovery, nitro collection and use, launch and small boosts, flight, suspension, landings and wall contact on static 3D triangle meshes. The core has no rendering or third-party runtime dependencies.

The examples use the synthetic kart and walled practice circuit included in this repository. You can train a policy on CPU and watch the replay without downloading any game assets.

| To do this | Start here |
| --- | --- |
| Advance one kart and restore a snapshot | [Python simulation](#python-simulation) |
| Train PPO or try your own policy | [Training and replay](#training-and-replay) |
| Embed the simulator or run the native tests | [C++ integration](#c-integration) |
| Simulate multiple karts in parallel | [Batch simulation](#batch-simulation) |
| Generate a per-tick trace from JavaScript | [Node.js addon](#nodejs-addon) |

## Physics and decision rates

**Physics rate** controls how often the car moves. **Decision rate** controls how often the policy can change inputs. The two rates are independent settings subject to the constraints of each interface.

| Interface | Physics | Decisions |
| --- | --- | --- |
| C++ `race::step` and Python `Simulation` | Caller supplies `dt` in seconds, with `0 < dt <= 1/30` | Supply an input per tick or hold it across ticks |
| Python `RaceBatch` | 50 Hz | Hold an action for one to three ticks |
| Gymnasium `DriftEnv` | Defaults to 60 Hz | Defaults to 20 Hz. The number of ticks per decision must be an integer |
| Bundled `drift-train` CLI | 60 Hz | 20 Hz, three ticks per decision |

The Node.js addon, Python `Simulation` and `RaceBatch` share [the C++ racing step](src/race.cpp). To reproduce a maneuver, keep the vehicle parameters, track geometry, input order and tick rate fixed. Restore a complete snapshot when starting mid-drift. It includes motion samples, steering and release history, wall rotation and equipment timers.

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

For a custom kart, start with [`synthetic_config()`](python/drift_kernel/config.py). Each call returns a fresh dictionary. You can also load a JSON file with `drift_kernel.load_config(path)`. It must contain `parameters`, `profile`, `contact`, `wall` and `collider` sections.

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

### Run the Python tests

Build all Python extensions before running the CPU suite. The test suite skips one optional trace comparison if you have no reference fixture.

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

## Batch simulation

### Run two karts on the included course

After the [Python setup](#python-simulation), run `python scripts/build-python.py _batch`. The example below sends separate controls to two karts approaching a right-angle corner. The first drives straight and the second steers left with drift held.

```python
import numpy as np
from drift_kernel import synthetic_config
from drift_kernel.batch_env import BatchCornerEnv

batch = BatchCornerEnv(synthetic_config(), 2)
obs, infos = batch.reset(seeds=[100, 101])
actions = np.array([[1, 0, 0, 0, 0], [0, 0, 1, 0, 0]])
obs, rewards, terminated, truncated = batch.step(actions)
print(obs.shape)  # (2, 95)
```

Each 20 Hz action spans up to three 60 Hz ticks. Reset finished slots before the next step. For automatic resets with Stable-Baselines3, use `BatchCornerVecEnv` from `drift_kernel.batch_vec_env`.

The corner batch uses the templated `driftkernel::step` solver. Use `DriftEnv(config, stage="right_angle", legacy=True)` for the matching single-car environment. The default `DriftEnv` uses the racing solver. Snapshots cannot be exchanged between solvers.

The [batch simulation guide](docs/gpu.md) covers CPU double precision (`_batch`), CPU single precision (`_batch_f32`) and CUDA single precision (`_batch_cuda`). Precision changes can alter a trajectory. Compare results using the same backend and vehicle profile.

### Full-track races with external course data

`RaceBatch` runs independent 50 Hz races with timing gates, action masks and restorable snapshots. It supports the Pirate Bay and Space course formats. **These course files are not included.** To try parallel simulation with the bundled course, use `BatchCornerEnv` above.

Build with `python scripts/build-python.py _native _web50` and import `RaceBatch` from `drift_kernel`. The [configuration reader](bindings/python/race_module.cpp) expects a supported physics revision, vehicle profile, spawn point, collision geometry, gates and route. Space also requires track mechanisms and road preview data. Read the policy input width from `obs.shape[-1]` to include preview features.

## Node.js addon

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

The command prints `12`, one state per input. The simulator supports static track geometry. Forced paths, changing gravity frames and animated obstacles are outside the static-world adapter.

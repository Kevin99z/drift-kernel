# Single-source CUDA kernel and batched corner environment

Branch `gpu/cuda-kernel`, based on `c1fd08b`. The C++ kernel is one Real-templated source. On the host it compiles as `double` (still the judge, bit-identical to `c1fd08b`) and as `float` (CPU reference). Under nvcc it compiles as `float` device code with one thread per environment. The per-step corner environment, previously in Python, now runs in the same source. Final evaluation should keep using the CPU double kernel.

## Layout

- `include/driftkernel/core/`: the kernel as `DK_HD` templates (`__host__ __device__` under nvcc). `base.hpp` holds the math wrappers, POD `Arr`/`Opt`, the `Phase` enum and `Err`. `types.hpp` holds `StateT<R>`, the POD `ParamsT<R>` (named profile entries resolved at configuration time into scalar and curve tables) and the flat `WorldView<R>`. `dynamics.hpp`, `boost.hpp`, `contact.hpp` and `step.hpp` hold the former `src/*.cpp` bodies. The per-step path has no allocation, STL containers, exceptions or virtual calls. Failures set `Err`, and the host adapter rethrows them as the historical `std::invalid_argument` messages.
- Collision: the triangle index is two sorted cell-key tables (all triangles, and non-assist triangles) with offsets and indices, searched by binary search. Candidates are visited in exactly the old order (cells x-major then z, insertion order, first occurrence). Deduplication needs no hash set: a triangle covers a full cell rectangle, so its first visited cell is `(max(qx0, tx0), max(qz0, tz0))`. Ray and ground callbacks are template parameters. Sweep and wall buffers are fixed arrays (32 normals, 64 simultaneous hits). Overflowing them fails explicitly as a new resource guard.
- `include/driftkernel/kernel.hpp` and `src/*.cpp`: the unchanged public double API as adapters (string phase interface, `std::optional`/`std::function` overloads, `World`). The Node and Python bindings keep their interfaces.
- `include/driftkernel/env/` implements batched right-angle driving in `CornerBatch` on CPU and the kernels under `cuda/` on GPU.

Bit-exactness notes. FP contraction is decided per source expression, so every kernel expression kept its text. Literals are wrapped as `R(...)`, which is a no-op for double. To match Python bit for bit, the double environment:

- turns off contraction;
- calls libm through opaque pointers, because clang would merge `sin`/`cos` into `__sincos_stret` (whose sin differs in about 0.1% of inputs) and fold `pow(x, 2)` into `x*x`;
- ports CPython's compensated `math.hypot` and `sum()` (Neumaier);
- reproduces NumPy's `clip`/`argmin`/`remainder` and the 2-element `np.dot` order (plain `a0*b0+a1*b1`, verified on Accelerate).

## Batched environment

One 20 Hz decision supplies the five driving controls for up to three 60 Hz physics ticks. A terminal event ends the decision early. The policy receives the same 95 features as `DriftEnv`. The default `segment` objective measures the right-angle segment directly. The optional `race` objective adds the value of continuing along a straight after the exit.

```python
import numpy as np
from drift_kernel import synthetic_config
from drift_kernel.batch_env import BatchCornerEnv

env = BatchCornerEnv(synthetic_config(), 2)
obs, infos = env.reset(seeds=[100, 101])
actions = np.array([[1, 0, 0, 0, 0], [0, 0, 1, 0, 0]])
obs, rewards, terminated, truncated = env.step(actions)
assert obs.shape == (2, 95)
```

Use `reset_env(i)` on each finished slot and call `finish_reset(indices)` before the next step. `BatchCornerVecEnv` handles resets automatically for Stable-Baselines3. On CUDA, `CudaBatchCornerEnv` exposes PyTorch tensors on the current stream. Call `reset_random()` to reset completed slots or `reset_explicit` to replay known draws.

## Checking a build

`python -m unittest discover -s python/tests` checks the CPU double batch against `DriftEnv(..., legacy=True)` on the same seeds and actions. It also compares monitored vector environments, including episode boundaries. For cross-precision comparisons, use `scripts/gpu/compare.py --backends cpu64 cpu32` in `lockstep` and `outcomes` modes.

The numerical results below describe historical builds. Use fresh benchmarks and a policy trained on the current observations when evaluating a new build.

## Float vs double (CPU float build, local)

### Float clocks (first build)

`scripts/gpu/compare.py`, `scripts/gpu/first_divergence.py`, non-test seeds 58000+; aggregates in `docs/evidence/gpu-float-divergence.json`.

- **Throttle only (no drift/boost events):** 0.3 mm median, 2.8 mm max pose error after 15 s. Plain rounding drift is negligible.
- **User replay inputs from the 30 training entries:** 0.15 mm at 0.25 s, 0.12 m median at 1 s (0.44 m max), 1.6 m median at 3 s. In the 15 episodes that ended on the same decision, reason and success agreed, with |Δ segment time| 7 ms mean (12 ms max) and |Δ finish speed| 0.7 km/h mean (2.0 max). The other 15 ended on different decisions.
- **Random controls:** 0.1 m by about 0.7 s and 1 m by about 2 s; trajectories are unrelated after about 5 s.
- **Closed loop with the double-trained checkpoint (512 episodes each):** success was 100% in both.

  | Metric | double | float |
  |---|---|---|
  | Segment time | 3.910 ± 0.007 s | 3.953 ± 0.009 s |
  | Finish speed | 275.6 ± 0.6 km/h | 267.4 ± 0.9 km/h |
  | Equivalent seconds | 11.720 | 11.813 |
  | Collisions per episode | 0.24 | 0.41 |

  KS p-values: finish speed 9e-19, equivalent seconds 2e-7, segment time 0.014, collisions 0.30.
- **Mechanism:** in all 64 checkpoint episodes the first discrete difference is the drift trigger ending one tick earlier in float. `triggerDuration` is the float32 constant 0.2f (12 ticks + 1.8e-7 s). Twelve accumulated `1/60` steps give 0.19999999999999998 in double (the trigger ends at tick 13) but exactly 0.2f in float (it ends at tick 12). `minDriftDuration` (0.3f) and the 0.5 s protection window sit on the same kind of boundary. A precise `foldedAngle` (atan2 form) changed nothing measurable.

### Double clocks

Time clocks (`driftTime`, `totalDriftTime`, `nitroDriftTime`, `nitroDirectionTime`, `nitroFullTime`, `steerTime`, `timeSinceDriftEnd`, `postDriftDragTime`, `airTime`, `smallBoostReadyAge`, `smallBoostReleaseAge`), countdowns (`boostRemaining`, `startBoostRemaining`, `smallBoostRemaining`, `smallBoostReadyRemaining`, `smallBoostDoubleDelay`), the durations they are compared with (`ParamsT::time`), `dt` and the environment's `elapsed`/segment time are `Time` = double in every build. Physics stays `R`.

Integer ticks were rejected. The judge's semantics are repeated double additions starting from whatever the state holds: restored entry or snapshot values, `1e6` defaults, and countdowns from non-tick durations such as `boostDuration` 3.595 s. A tick table would reproduce only clocks started at exactly zero. Double clocks are the judge's own arithmetic, so threshold ticks match by construction. On the GPU this adds about 140 FP64 add/compare instructions per tick. The double build is unchanged (45/45 capture groups bit-identical).

| Study (seeds as before) | Float clocks | Double clocks |
|---|---|---|
| Checkpoint, first discrete divergence (64 episodes) | 64/64, trigger one tick early | 0/64 within 200 decisions |
| Checkpoint outcomes, 512 episodes: finish speed | 275.6 vs 267.4 km/h (KS p 9e-19) | 275.57 vs 275.59 km/h (KS p 1.0) |
| equivalent seconds | 11.720 vs 11.813 (p 2e-7) | 11.7198 vs 11.7197 (p 1.0) |
| segment time | 3.910 vs 3.953 s (p 0.014) | 3.9099 vs 3.9099 s (p 1.0) |
| collisions / episode | 0.24 vs 0.41 (p 0.30) | 0.242 vs 0.242 (p 1.0) |
| Replay anchors, pose error at 3 s (median / max) | 1.6 m / 2.7 m | 0.47 mm / 1.9 mm; 30/30 same ending, Δ segment ≤ 35 µs |
| Random controls, pose error at 15 s (median / p90) | 59 m / 224 m | 0.75 mm / 0.24 m |
| Throttle only, 15 s max | 2.8 mm | 2.8 mm |

Residual: under random controls 8 of 64 episodes still part ways within 400 decisions (11% exceed 1 m by about 14 s). In half of them the first discrete difference is the ground-contact count, at low speed (5–15 m/s, wall scraping) with poses still 0.3–3 mm apart. The others are drift-state flips after earlier continuous drift. The next source is therefore ray/contact tolerances near triangle edges (absolute epsilons such as 1e-6–1e-7 that are below float spacing at track coordinates). It is not fixed; the checkpoint never reaches it.

## Training with the batched environment

```python
from stable_baselines3 import PPO
from drift_kernel import synthetic_config
from drift_kernel.batch_vec_env import BatchCornerVecEnv

env = BatchCornerVecEnv(synthetic_config(), 8)
model = PPO("MlpPolicy", env, device="cpu", n_steps=128)
model.learn(total_timesteps=8192)
env.close()
```

## Running on the RTX 4090

```sh
python3 -m venv .venv && .venv/bin/pip install -e .   # pulls torch; needs a CUDA-enabled torch wheel
PYTHON=.venv/bin/python scripts/gpu/run_4090.sh                          # public synthetic vehicle
PRIVATE=/path/to/copied/private PYTHON=.venv/bin/python scripts/gpu/run_4090.sh   # Orbit wing and envelope track
```

The script runs these steps and writes `build/gpu-report/*.json`:

1. Configures CMake with `-DDK_PYTHON=ON -DDK_CUDA=ON -DDK_CUDA_ARCHITECTURES=89` (Release, `-fmad=false -prec-div=true -prec-sqrt=true -ftz=false`, `ptxas -v`).
2. Runs CTest and the Python tests.
3. Runs lockstep and outcome comparisons for GPU float vs CPU float and GPU float vs CPU double (256 envs, 1,024 episodes, plus replay anchors when present).
4. Benchmarks 1k/4k/16k environments with AoS and interleaved slots, plus a 64×64 MLP policy at 16k.

Expect GPU float vs CPU float to diverge like float vs double, but with outcome distributions that agree (both share the tick-boundary behaviour). A significant KS result there would point at a device-specific issue.

## Risks

- **Residual float divergence.** Contact/ray tolerances near triangle edges (see above) still split some random-control trajectories after seconds.
- **Transcendentals.** CUDA `sinf`/`cosf`/`acosf`/`expf` (2 ulp), `atan2f`/`hypotf`/`norm3df` (3 ulp) differ from host libm. Divergence then grows through the same discrete transitions.
- **Warp divergence.** The drift and boost state machine branches per environment. Wall contact has variable sweep passes, substeps and candidate counts. Resets and the exit continuation are separate kernels, but long continuations still add up to about 600 sequential ticks of latency per decision in which any environment finishes a race.
- **Memory.** Use `env.core.slot_bytes` to check the compiled slot size. Benchmark the interleaved layout for coalesced loads. Clang's device IR shows several KB of per-thread stack: whole-`State` copies in `step` and 1.4 KB of sweep buffers. `ParamsT<float>` is 17 KB of curve tables in global memory with divergent key lookups.
- **Collision grid.** 32 m cells with 2 m padding, binary-searched sorted keys, 64 B float triangles shared by all threads. Candidate loops cost tens to hundreds of triangles per ray.
- **Course queries.** `contains` and edge distances scan every ring edge each tick, exactly as NumPy does. This is probably the dominant environment cost on the GPU. Exact-preserving acceleration is possible later.
- **Untested toolchains.** The CUDA code was never built with nvcc; the first build may need small fixes. On Linux, GCC contracts host code by default. The double judge differs across platforms (the Mac remains the reference), `_batch_f32` is forced to `-ffp-contract=off`, and Python-exact double env parity is only verified on this Mac.
- **Fingerprint map.** Any edit to a hashed source makes the checkpoint loader reject until a new audited capture refreshes `native_identity.py` (`scripts/parity/fingerprints.py`).

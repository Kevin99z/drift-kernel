# Single-source CUDA kernel and batched corner environment

Branch `gpu/cuda-kernel`, based on `c1fd08b`. The C++ kernel is one Real-templated source. On the host it compiles as `double` (still the judge, bit-identical to `c1fd08b`) and as `float` (CPU reference). Under nvcc it compiles as `float` device code with one thread per environment. The per-step corner environment, previously in Python, now runs in the same source. Final evaluation should keep using the CPU double kernel.

## Layout

- `include/driftkernel/core/`: the kernel as `DK_HD` templates (`__host__ __device__` under nvcc). `base.hpp` holds the math wrappers, POD `Arr`/`Opt`, the `Phase` enum and `Err`. `types.hpp` holds `StateT<R>`, the POD `ParamsT<R>` (named profile entries resolved at configuration time into scalar and curve tables) and the flat `WorldView<R>`. `dynamics.hpp`, `boost.hpp`, `contact.hpp` and `step.hpp` hold the former `src/*.cpp` bodies. The per-step path has no allocation, STL containers, exceptions or virtual calls. Failures set `Err`, and the host adapter rethrows them as the historical `std::invalid_argument` messages.
- Collision: the triangle index is two sorted cell-key tables (all triangles, and non-assist triangles) with offsets and indices, searched by binary search. Candidates are visited in exactly the old order (cells x-major then z, insertion order, first occurrence). Deduplication needs no hash set: a triangle covers a full cell rectangle, so its first visited cell is `(max(qx0, tx0), max(qz0, tz0))`. Ray and ground callbacks are template parameters. Sweep and wall buffers are fixed arrays (32 normals, 64 simultaneous hits). Overflowing them fails explicitly as a new resource guard.
- `include/driftkernel/kernel.hpp` and `src/*.cpp`: the unchanged public double API as adapters (string phase interface, `std::optional`/`std::function` overloads, `World`). The Node and Python bindings keep their interfaces.
- `include/driftkernel/env/`: the batched `FrozenCornerEnv` (`right_angle` stage), `CornerBatch` (CPU) and `cuda/` (GPU).

Bit-exactness notes. FP contraction is decided per source expression, so every kernel expression kept its text. Literals are wrapped as `R(...)`, which is a no-op for double. To match Python bit for bit, the double environment:

- turns off contraction;
- calls libm through opaque pointers, because clang would merge `sin`/`cos` into `__sincos_stret` (whose sin differs in about 0.1% of inputs) and fold `pow(x, 2)` into `x*x`;
- ports CPython's compensated `math.hypot` and `sum()` (Neumaier);
- reproduces NumPy's `clip`/`argmin`/`remainder` and the 2-element `np.dot` order (plain `a0*b0+a1*b1`, verified on Accelerate).

## Batched environment

AoS slots (`EnvSlot<R>`, 792 bytes in float). The kernel operates on whole `State` structs passed by value, so SoA would mean rewriting every kernel function against strided fields and losing the shared source with the CPU judge. CUDA can instead store the same slots word-interleaved (`interleaved=True`: word *w* of env *i* at `w*N+i`), which gives coalesced loads with no change to the env code.

A 20 Hz decision is three 60 Hz ticks. Each tick is split around the frozen countersteer skill, which stays in PyTorch/NumPy:

- `tickA`: controller command, native step, rewards, termination, zone/apex milestones. Then it requests skill durations for the new state if that state is mature and inside availability.
- `tickB`: window milestone, controller advance, qualified exit, exit constraint.

The exit-value continuation (an up to 3600-tick straight rollout after a race success) is the last reward term of that decision. On the GPU it runs as a separate kernel so it never stalls other warps.

```python
from drift_kernel.batch_env import BatchCornerEnv, CudaBatchCornerEnv
env = BatchCornerEnv(config, skill, 256, track=track, objective='race', precision='float64')  # or 'float32'
obs, infos = env.reset(seeds=range(256)); obs, reward, terminated, truncated = env.step(actions)  # actions (N, 5)
gpu = CudaBatchCornerEnv(config, skill, 16384, track=track, objective='race')  # torch tensors on cuda
gpu.reset_random(); obs, reward, term, trunc = gpu.step(torch_actions); gpu.reset_random()  # resets finished envs
```

The CPU backend draws reset jitter from per-environment Gymnasium generators, exactly as `DriftEnv.reset` does. The GPU uses `reset_random` (an on-device counter RNG) or `reset_explicit` (given draws). GPU buffers are exposed through `__cuda_array_interface__`, and every kernel runs on torch's current stream, so the skill MLP, policy and env never sync with the host.

## Gate results (development Mac, arm64, Clang 16)

1. **Refactor (double).** CTest passed 3/3 (plus the new float instantiation test). Python passed 126 tests, including the private TS parity (11 traces / 8,074 steps, max position error 2.56e-13 m, unchanged). `scripts/parity/capture.py` against `c1fd08b` was bit-identical in 45/45 groups:
   - 8,074 interop steps;
   - 115,200 fuzzed steps (synthetic, Orbit and wing vehicles on analytic terrain, ramp, canal mesh and envelope-track mesh, with snapshot/restore);
   - frozen v1 and v2 skill observations, durations and native trials;
   - corner rollouts (teacher, random, and the `phaseout2-C-w0-s42` checkpoint on validation seeds 61000–61015).

   The Node addon is identical to a `c1fd08b` build on all fixtures, and the CMake-built extensions are identical too. Frozen skills (`3bbe1606…`, `1388e3c0…`) and existing checkpoints still load through the audited digest map in `python/drift_kernel/native_identity.py`.
2. **Batch (double) vs the Python environment.** `scripts/parity/batch_parity.py` compares obs bytes, reward bits, done flags, info and the full native state at every decision. It found no mismatch in 50,400 decisions:
   - private configurations: v1 skill on the authored canal and v2 skill on the envelope track, covering race and countersteer-exit objectives, the gather/dense/dense_wall presets and milestones on/off;
   - controls: random, scripted teacher and the PPO checkpoint, plus the synthetic public fixture;
   - coverage: about 5,800 skill inferences, 93 countersteer calls, 36 qualified exits, 108 exit-value continuations, 40 exit-constraint failures, segment completions and time limits.

   Escape, route-jump and lap endings are ported but did not occur in these runs. Throughput (single thread, `nice 19`, on a loaded machine): the Python env ran about 1,110 decisions/s and the batch about 24,300 decisions/s (≈73k physics ticks/s, ≈22×). Float on the CPU is no faster.
3. **CUDA (not executed; no GPU or nvcc here).** Clang's CUDA frontend compiles `cuda/batch_kernels.cu` for sm_89 (host and device passes, `-Wdouble-promotion` clean, using `cuda/clang_syntax_stub.h`). Device LLVM IR for all 7 kernels uses FP32 for physics; since the clock change it contains 140 FP64 add/compare instructions (the time clocks) next to about 2,400 FP32 ones, and no double-precision transcendentals. `bindings/python/batch_cuda_module.cpp` compiles with the host compiler. Apple clang has no NVPTX backend, so registers, stack and spills are first visible through `ptxas -v` in the 4090 build log.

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

### Double clocks (current build)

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

`train_corner` takes `--vec-env batch` (default `dummy` keeps the Python `DummyVecEnv`). `BatchCornerVecEnv` mirrors `DummyVecEnv([Monitor(FrozenCornerEnv)])`: float32 rewards, `TimeLimit.truncated`, `terminal_observation`, Monitor `episode`, seeded first reset and unseeded auto-resets, and `env_method('set_required_exit')`. Full infos are built only for finished episodes. Validation, evaluation, warm starts and critic refits keep the Python environment. `--batch-precision float32` trains on the CPU float reference; `--skill-inference` selects torch (default), exact or numpy.

- Step parity against `DummyVecEnv` (`scripts/parity/vec_env_parity.py`) found no difference in 28,000 env steps and 147 episodes (36 truncated, 107 successful). It covered race and countersteer-exit objectives, random and checkpoint controls, auto-reset boundaries and the constrained-phase switch. Batched torch skill inference chose the same duration as the exact actor in 8,172/8,172 queries.
- A 32,768-step `train_corner` smoke run (4 envs, 1 thread) produced bit-identical final policy weights with either vector environment. SB3 reported 3,355 vs 783 env-steps/s.
- `scripts/gpu/train_profile.py` (PPO with train_corner's hyperparameters):

| Vector env | env-steps/s | environment share of wall time |
|---|---|---|
| Python DummyVecEnv, 4 envs | 818 | 78% |
| batch, 4 envs | 4,081 (5.0×) | 18% |
| batch, 32 envs | 8,086 (9.9×) | 32% |
| batch, 32 envs, float32 | 6,864 | 34% |

Policy inference, PPO updates and SB3 bookkeeping now dominate the wall time.

```sh
.venv/bin/python -m drift_kernel.train_corner <usual arguments> --vec-env batch [--envs 32] [--batch-precision float64]
```

## Running on the RTX 4090

```sh
python3 -m venv .venv && .venv/bin/pip install -e .   # pulls torch; needs a CUDA-enabled torch wheel
PYTHON=.venv/bin/python scripts/gpu/run_4090.sh                          # public synthetic vehicle
PRIVATE=/path/to/copied/private PYTHON=.venv/bin/python scripts/gpu/run_4090.sh   # Orbit wing, v2 skill, envelope track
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
- **Memory.** Slots are 792 B (AoS loads are uncoalesced; benchmark the interleaved layout). Clang's device IR shows several KB of per-thread stack: whole-`State` copies in `step` and 1.4 KB of sweep buffers. `ParamsT<float>` is 17 KB of curve tables in global memory with divergent key lookups.
- **Collision grid.** 32 m cells with 2 m padding, binary-searched sorted keys, 64 B float triangles shared by all threads. Candidate loops cost tens to hundreds of triangles per ray.
- **Course queries.** `contains` and edge distances scan every ring edge each tick, exactly as NumPy does. This is probably the dominant environment cost on the GPU. Exact-preserving acceleration is possible later.
- **Untested toolchains.** The CUDA code was never built with nvcc; the first build may need small fixes. On Linux, GCC contracts host code by default. The double judge differs across platforms (the Mac remains the reference), `_batch_f32` is forced to `-ffp-contract=off`, and Python-exact double env parity is only verified on this Mac.
- **Fingerprint map.** Any edit to a hashed source makes the frozen-skill and checkpoint loaders reject until a new audited capture refreshes `native_identity.py` (`scripts/parity/fingerprints.py`).

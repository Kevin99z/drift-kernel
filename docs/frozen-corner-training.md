# Frozen countersteer and whole-corner PPO

The user requested freezing the existing best countersteer policy and resuming right-angle training. Keep the original 0.5s-after-release speed objective, Orbit parameters, out-in-out line and feasible drift-angle checks. Whole-corner selection minimizes start-to-fixed-finish time; the finish remains 180m beyond the bend and failures cost 20s.

Implementation plan:

1. Freeze seed42 (best original validation mean,235.6676km/h versus235.5867 for seed43). Validate its original checkpoint before exporting immutable actor-only NumPy weights, checksums, configuration/native/observation fingerprints and source provenance. Keep private weights/configuration under .local; do not publish game presets. Verify deterministic predictions against the original PPO actor.
2. Compose a new right-angle Gym wrapper around unchanged DriftEnv at60Hz. The driving policy retains the five existing controls at20Hz. Opposite steering+I in a mature drift requests the frozen duration. Execute the held controls at60Hz, then simultaneously release steer/I for30ticks; preserve real nitro/small-boost inputs and count every physical tick. Never gift nitro or change native state/forces. Publish macro timers/eligibility in observations and include controller state/fingerprints in snapshots.
3. A qualified exit requires a real native return and completed neutral phase after passing the target bend. Reject a finish without that technique as failure. Unsafe or out-of-training-range initiation is unavailable; record rejected requests and reachable start states. Existing DriftEnv and old standalone skill hashes stay unchanged.
4. Test actor integrity/parity, exact hold/release across20Hz boundaries, snapshot replay, rejection without state edits, finish constraints and actual resource usage. Run canonical unittest and CTest suites.
5. Train fresh Orbit right-angle PPO pilots, evaluate on new validation seeds41000+, select by failure-capped time, then report held-out seeds42000+. Audit frozen durations against exhaustive native rollouts from actually reached invocation states. Preserve checkpoint/replay/metrics and document limits rather than claim general convergence.

No changes to the C++ kernel, original vehicle parameters or existing reward coefficients are planned. Default reward remains gather; old full-corner checkpoints used obsolete angle/reward implementations and are not resumed as current-policy benchmarks.

## Run locally

Use the existing Python environment and private Orbit export. The following commands do not include proprietary presets or checkpoint weights in Git:

```sh
.venv/bin/python -m drift_kernel.frozen_countersteer \
  --config .local/orbit-training.json \
  --checkpoint .local/runs/orbit-countersteer-speed-42/duration.zip \
  --output .local/skills/orbit-countersteer-v1

.venv/bin/python -m drift_kernel.train_corner \
  --config .local/orbit-training.json --skill .local/skills/orbit-countersteer-v1 \
  --seed 42 --reward-preset dense --warmup-steps 131072 --steps 131072 \
  --checkpoint-period 32768 --validation-episodes 8 \
  --output .local/runs/frozen-corner-v4-42
```

Export refuses to overwrite an existing skill directory. The driving actor chooses its usual steering, brake, drift, nitrogen and small-boost buttons. A permitted return request calls the frozen actor exactly once. Steering/drift/brake are locked throughout the selected hold plus 30 neutral ticks; nitrogen and small boost remain real driver inputs. Available actions never refill clocks, stocks or gauges. Eligibility checks the original angle/speed/yaw envelope and requires enough actual remaining nitro for the selected duration and neutral phase.

Native opposite steering returns, inherited `returnSteer`/`returnDirection` branches and the trigger-to-held boundary are intercepted. Unavailable return requests suppress I. Apex credit belongs to the current native drift, is cleared on grip or retrigger, and is latched when the macro begins. A later unrelated drift cannot satisfy the required exit.

The first warmup phase does not require the exit technique; the constrained phase does. `--reward-preset dense` selects an existing exploration preset; it does not change the reward coefficients or native equations. The initial shorter `gather` pilots had no qualified exits and are not evidence of corner competence. Warmup alone is also not a passing result.

`best.zip` is selected on validation seeds 41000+ using mean elapsed time with every failure charged 20s. Greedy and temperature .5 inference are compared on those validation seeds; the chosen mode is saved in metadata. `final.zip` is the last optimizer state and need not be the best. Resume explicitly with `--resume .../final.zip --reward-preset dense`; an existing incumbent and validation history are retained, and the resumed policy is evaluated before updates. Use a new output directory if changing the validation protocol. Training aborts checkpoint validation if its hashed source changes during a run.

Evaluate the selected model once on the separate test seeds and record native 60Hz replay:

```sh
.venv/bin/python -m drift_kernel.train_corner --eval-only \
  --config .local/orbit-training.json --skill .local/skills/orbit-countersteer-v1 \
  --resume .local/runs/frozen-corner-v4-42/best.zip \
  --episodes 64 --evaluation-seed 42000 \
  --output .local/runs/frozen-corner-test

.venv/bin/python -m drift_kernel.audit_countersteer \
  --config .local/orbit-training.json --skill .local/skills/orbit-countersteer-v1 \
  --report .local/runs/frozen-corner-test/report.json \
  --output .local/runs/frozen-corner-test/duration-audit.json
```

The duration audit retains each reached native vehicle state and actual nitro clock, drops the world-specific contact cache and evaluates on a flat unbounded surface. It compares every duration that the remaining clock permits against the frozen choice at .5s after release. This isolates duration transfer; wall clearance, full-corner timing and optional manual small-boost inputs are assessed by the original course evaluation. Empty invocation samples are reported explicitly, not treated as zero regret.

## Frozen artifact

The local `orbit-countersteer-v1/actor.npz` SHA256 is `3bbe1606f181940e135f6e677dfd07ac16d434daf90e9315edfbc4649d569663`. Its deterministic duration choices matched the original PPO actor on all 2048 sampled standalone states. The manifest records the selected source checkpoint, original objective, native/configuration fingerprints and observation/duration schema. Neither this parity check nor the original controlled-state score establishes whole-corner competence.

## Current pilot result

These pilots used the historical 20m authored lane. The default is now calibrated to 36m; current loaders reject these old whole-corner checkpoints. Their results below remain historical. The standalone frozen countersteer actor remains compatible and unchanged. See [scale calibration](evidence/canal-scale-calibration.json).

Two fresh PPO seeds each ran 131,072 loose-exit warmup steps plus 131,072 constrained steps with the existing `dense` preset. The immutable actor checksum was identical before and after both runs. The 85 Python tests, 2 CTest cases and 8,074-step TypeScript/Python differential check pass.

| Driving seed | Constrained training episodes | Qualified full-task completions during stochastic training | Held-out completion | Mean failure-capped time |
| --- | --- | --- | --- | --- |
| 42 | 628 | 0 | 0/64 | 20.0s |
| 43 | 651 | 1 | 0/64 | 20.0s |

The same 64 paired held-out starts were used for both policies. All validation checkpoints also failed the required technique; consequently `best.zip` is merely the first checkpoint in a tie, not evidence of a good driver. Selected deterministic test runs never call the frozen actor. Their empty reachable-duration audits report null regret, not zero regret. The one successful seed43 training episode proves the constrained path is reachable, but the policy has not learned to reproduce it reliably. These runs do **not** establish faster corner times or convergence. See [sanitized evidence](evidence/frozen-corner-pilot-v1.json).

A separate feedback-controller probe found real native apex-drift states with yaw rates outside the standalone ±90°/s training envelope. Applying the frozen actor directly to 32 sampled reached states gave a mean 8.17km/h loss to exhaustive duration choice, with a 31.21km/h maximum. These are exploratory, correlated feedback-trajectory samples, not PPO invocations or a formal test set. The result is a reason to retain the eligibility guard and audit actual calls, rather than claim the isolated policy generalizes to arbitrary corner states.

Next curriculum work should make initiation and released-drift maintenance reliably reach a usable return state, while keeping this artifact unchanged. If a wider return envelope is later trained, preserve v1 and compare a separately versioned artifact on fresh held-out starts. Seeds42000–42063 are now consumed evaluation data and should not become a tuning set.

Private checkpoints and native replay files are under `.local/runs/frozen-corner-v4-{42,43}/` and `.local/runs/frozen-corner-v4-{42,43}-test/`. Interrupted v2/v3 runs and the earlier gather pilot are historical and excluded from the table.

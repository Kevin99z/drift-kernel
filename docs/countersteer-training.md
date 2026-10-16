# Independent Orbit countersteer duration

The first subskill chooses one duration from an initial vehicle state. It holds **opposite steering + drift**, releases both together, and then runs **exactly 0.5 seconds with neutral steering and drift released**. Throttle stays on and native nitro remains active through every physical tick. The sole graded objective is the final speed; there is no time, angle, gathering or technique bonus.

This task is independent of the whole-corner driving policy. When integrated later, the driving policy will decide when to call it, while the duration policy selects how long to hold the controls. Whole-corner selection must still minimize approach-to-long-exit elapsed time; a fast isolated return is not proof of a faster lap.

The selected seed42 actor is now exported unchanged as `orbit-countersteer-v1` for [whole-corner integration](frozen-corner-training.md). That separate report distinguishes the verified subskill from the currently unsuccessful driving-policy pilots.

## Physics and initial states

Training requires the original private Orbit export (`metadata.kart = orbit`, `kartId = 700723`). The CLI has no synthetic fallback. All vehicle parameters, curves, drift transitions and boost forces go directly to the existing C++ core. Synthetic tests use separately authored fixtures only.

The subskill uses a native flat analytic surface without a track boundary. Initial states are **controlled mature-drift warm starts**, with angle 8–55°, angular velocity −90…90°/s relative to the original drift turn, speed 45–80m/s, and either mirrored direction. Other history fields are fixed consistently, including normalized previous side slip and velocity ratio. Nitro starts active with the original full remaining duration. This isolates the effect of angle, angular velocity and speed; these state combinations have not been established as reachable during normal driving. A later training phase must use snapshots from actual corner trajectories before integration.

The policy observes mirrored slip sine/cosine, angular velocity, speed, nitro clock and drift clocks. A given complete initial observation always selects the same duration in deterministic inference. Angle and angular velocity alone are insufficient when speed, boost or history differs.

Durations span **one to 90 native 60Hz ticks** (16.7ms–1.5s). The action is a timer, not a change to steering force. Every trial then advances 30 additional physical ticks with both controls released. Nitro is checked before each force tick and the original boost duration covers the maximum 2s rollout.

## Speed-only objective

Every completed rollout contributes its terminal speed, regardless of slip angle, angular velocity or native phase. Reward is exactly `final_speed_mps / 10`, a scaled version of the requested terminal speed. There is no time, angle, gathering, return-event or phase reward/penalty, and no alignment filter on teacher labels. Expired nitro is a task invariant violation, not a lower-scoring alternative; the native boost clock covers all candidate durations.

For diagnostics only, `is_aligned` means the last six released ticks (0.1s) are grounded and in native grip phase, with absolute slip ≤3° and absolute angular velocity ≤10°/s, after exercising the native return branch. This marker cannot affect rewards, model selection, mean speeds, or oracle regret. `is_success` means the speed trial completed under uninterrupted nitro; it is not an alignment or driving-skill claim.

An earlier pilot enforced these thresholds and discarded possible duration choices. The user clarified that maximum post-release speed should itself encourage a small angle, so version 3 removes those hard gates. [The constrained v2 evidence](evidence/orbit-countersteer-duration-v2.json) is historical and must not be pooled with current results. Current evaluation reports all terminal speeds and angles to test that hypothesis directly.

## Training and evaluation

1. For 1,024 training initial states, enumerate all 90 native duration rollouts offline. Keep the maximum-speed action as a teacher label, without angle/phase filtering.
2. Warm-start the actor using 2,000 classification updates, then run 32,768 one-decision PPO episodes. No simulated episode shares state with another.
3. Select the teacher or PPO checkpoint using only validation seeds 30000–30015. Select a single fixed-duration baseline on those same validation starts.
4. Evaluate deterministic actions on untouched seeds **36000–36063**. Enumerate every duration again to measure per-state maximum speed and regret. No random action sampling is used at inference.

Earlier coarse 50ms pilots used separate test ranges 31000 and 32000; the constrained 60Hz pilot used 34000. Current speed-only runs use the same configuration, hyperparameters and 64 fresh test states for both training seeds.

| Training seed / controller | Completed trials | Mean terminal speed | Mean gap to exhaustive best speed | Mean absolute terminal slip |
| --- | --- | --- | --- | --- |
| 42 · Warm-start + PPO | 64/64 | 238.13km/h | 0.21km/h | 9.67° |
| 43 · Warm-start + PPO | 64/64 | 238.07km/h | 0.27km/h | 9.57° |
| Fixed 0.3667s baseline | 64/64 | 234.28km/h | 4.07km/h | 10.22° |
| Exhaustive per-state duration | 64/64 | 238.34km/h | 0 | 10.15° |

All speeds and regrets include **all 64 paired test states**, with no alignment filtering. Mean paired gains over the validation-selected fixed baseline are **3.86km/h** (seed 42) and **3.79km/h** (seed 43). Every learned rollout finishes in native grip phase. The speed-only optimum still leaves roughly 10° residual slip: it reduces angle substantially from the initial 8–55° range but does not imply exact geometric alignment. No trial satisfies the earlier strict stable 3°/10° marker; that marker has no effect on the result.

Only two short training seeds were tested. This is evidence for a useful isolated duration policy, not convergence, full-corner driving or optimal lap times. See [current aggregate evidence](evidence/orbit-countersteer-duration-v3.json). Detailed reports, weights, initial conditions and replay JSON remain private under ignored `.local/runs/orbit-countersteer-speed-{42,43}/`.

## One-second release-horizon audit

Without retraining, extend every candidate by another 30 neutral physical ticks. The measurement is exactly **1s after both controls are released**, not 1s after a native phase transition. Compare the existing policies against all 90 durations on the same 64 states, retaining original Orbit and uninterrupted nitro.

| Controller | Mean speed at release +1s | Mean gap to +1s best | Maximum gap | Mean absolute slip |
| --- | --- | --- | --- | --- |
| Existing seed 42 policy | 263.095km/h | 0.656km/h | 2.773km/h | 4.24° |
| Existing seed 43 policy | 263.100km/h | 0.651km/h | 2.773km/h | 4.20° |
| Per-state exhaustive +1s optimum | 263.751km/h | 0 | 0 | 2.86° |

The 0.5s optimum is **not generally the 1s optimum**: 54/64 states prefer a shorter hold at +1s, with 10 unchanged and none longer. The average optimal hold shortens by 76.3ms across all states. Even the exhaustive 0.5s-optimal actions lose a mean 0.723km/h (maximum 3.030km/h) to the +1s optimum. Existing learned policies exactly match the +1s best in only 2/64 and 3/64 cases; they remain close, not strictly maximal.

This audit reproduces all 128 previous 0.5s endpoints and independently checks three extended endpoints with individual native ticks. It uses existing evaluation states for a new horizon diagnostic; it is not new held-out validation or a 1s-trained policy. See [audit evidence](evidence/countersteer-one-second-audit.json). The training objective remains 0.5s pending a requested change.

## Reproduce and use

```sh
.venv/bin/python -m drift_kernel.train_countersteer \
  --config .local/orbit-training.json --seed 42 --steps 32768 \
  --teacher-cases 1024 --test-seed 36000 --episodes 64 \
  --output .local/runs/orbit-countersteer-speed-42
```

Repeat with seed 43 for the second run. Repeated runs on these seeds reproduce the experiment; use new test seeds for future tuning. Manifest checks cover native/source hashes, configuration, observation names, duration choices and model spaces.

```python
from drift_kernel.config import load_config
from drift_kernel.train_countersteer import load_duration_policy, predict_duration

config = load_config('.local/orbit-training.json')
model = load_duration_policy('.local/runs/orbit-countersteer-speed-43/duration.zip', config)
seconds = predict_duration(model, native_state, original_drift_direction, config['parameters'])
# Caller holds steer=-original_drift_direction and drift=True for round(seconds*60) ticks,
# then releases BOTH. Other native inputs and physics remain the caller's responsibility.
```

This interface does not yet automate exit selection or constrain the whole driving policy to use this maneuver. That integration follows subskill validation on reachable trajectory snapshots.

Verification: 69 Python tests and two native CTest executables pass. Private TS/Python parity remains 11 traces / 8,074 steps, maximum position error 2.56e−13m. Tests cover exact hold/release timing, uninterrupted nitro, the speed-only reward, mirrored deterministic rollouts, invalid inputs, corrected normalized drift history, and physical finish timing. Both saved final checkpoints passed strict loading and repeated deterministic duration selection.

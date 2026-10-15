# Timing-first right-angle experiments and corrections — 2026-10-15

The tested dense shaping did **not** improve mean held-out start-to-finish time across the two training seeds. Keep `gather` as the default. **The whole-corner runs below are historical diagnostics, not current-policy benchmarks:** a subsequent audit found the sustain-angle derivation was wrong. Reward version 7 corrects it; the current independent countersteer task is documented separately in [countersteer-training.md](countersteer-training.md). No sustained small-angle driving competence is established.

## Objective and finish placement

The right-angle exercise starts 55–70m before one of two sharp bends. The finish is fixed **180m after the geometric bend**, so each episode covers 235–250m. Randomizing the start never moves the finish. This includes the long exit acceleration where nitro, small boosts and retained exit speed affect the result.

A finite road-width gate must be crossed forward on the road after sufficient legal route progress. A ledger jump or crossing the same plane on the parallel straight cannot finish. Crossing time is interpolated within the last 60Hz physical step; finish speed is also interpolated and reported as a secondary diagnostic. Snapshots preserve these fields.

The primary experiment score is mean start-to-finish seconds. **Every failed episode costs the full 20s cap**, including an early escape; ending an episode early cannot improve the timing score. Means over successful episodes alone are labeled secondary. Training reward still contains bounded progress and technique feedback, so it is not mathematically identical to the timing objective. Model selection uses actual time, never summed reward.

## Why examine the rewards?

An earlier diagnostic examined 3,830 sharp-corner steps with new forward progress from the short-exit reward-v3 policy. Only 101 also met mature released-drift conditions; the then-used, incorrect speed-dependent angle band retained just three, and none also met the desired racing line. These angle counts describe the erroneous scoring rule, not native feasibility. Requiring all conditions together offered practically no useful technique feedback.

Native `sideSlip` is normalized, so its ratio branch is `abs(tan(slip))`, independent of speed. A lower conditional exit-angle branch also depends on steering, yaw and history. There is no universal angle that guarantees long-term stability. The intended sequence is direction + drift to initiate, release drift, then steer to adjust and maintain slip. Native phases and actual slip must confirm this; merely pressing a button earns nothing. Countersteer returns and legitimate repeated initiations remain available.

## Compared reward presets

All presets retain completion/time, progress, no-nitro time, bounded useful gathering, the strict small-angle out-in-out bonus, reverse cost and the existing collision proxy.

| Preset | Additional feedback |
| --- | --- |
| `gather` | None; existing baseline, still the default. |
| `dense` | Independent out-in-out line feedback; small physical-slip initiation feedback during protection; stronger mature released-drift feedback with a soft small-angle preference; 0.5/sec cost for mature held-I in the corner. |
| `dense_wall` | `dense`, plus up to 2/sec for a yaw-projected original collider footprint within 0.3m of a wall. |

Positive additions require new forward progress and are capped by actual physical distance. Waiting or revisiting cannot farm them. Native boost/gathering rates, vehicle parameters and collision solver are unchanged. Wall clearance is a planar proximity proxy; collision counts are the existing wall-adjacent speed-loss proxy, not exact contact events.

## Protocol

- Physics 60Hz, policy 20Hz; each action held for three physical ticks. Diagnostics measure every physical tick.
- PPO: four environments, 65,536 decisions per run, training seeds 42 and 43, unchanged 64×64 actor/critic.
- Original locally exported Orbit configuration, 35m/s warm start, one training-only bottle, no launch boost. These are training segments, not formal lap records.
- Pre-screen: validation start seeds 21000–21039, training seed 42. Compare greedy actions, ordinary PPO sampling and temperature-0.5 sampling.
- Freeze before final testing: `gather` baseline versus `dense_wall` candidate, both temperature 0.5. Temperature scales action logits; it changes no controls or physics. Episode sampler seed is start seed + 987654.
- Retrain both presets under the final finite-gate implementation. Test once on untouched start seeds 22000–22039 for each training seed.

The preliminary validation preferred `dense_wall` with temperature 0.5: all three presets completed 40/40, with mean times 7.240s (`gather`), 7.154s (`dense`), and 6.793s (`dense_wall`). Greedy actions sometimes collapsed to constant left steering or held drift. Validation used the earlier finish-plane implementation before the finite-width guard; those runs are diagnostic only and are not pooled with the final test. The selection was frozen before final test outcomes were known.

## Historical reward-v5 held-out results

These runs predate both the actual-input guard and the corrected angle derivation. Failures count as 20s in the primary time column. Each row evaluates the same 40 randomized test seeds.

| Training seed | Preset | Completed | Primary mean time | Successful mean time | Mean finish speed |
| --- | --- | --- | --- | --- | --- |
| 42 | `gather` | 40/40 | 6.840s | 6.840s | 156.5km/h |
| 42 | `dense_wall` | 40/40 | 7.297s | 7.297s | 155.3km/h |
| 43 | `gather` | 39/40 | 6.971s | 6.637s | 159.9km/h |
| 43 | `dense_wall` | 36/40 | 10.026s | 8.917s | 154.5km/h |

Across the two equally weighted training seeds, baseline mean time is **6.905s**, versus **8.661s** for the candidate. Completion is 79/80 versus 76/80. These are 40 paired starts repeated across two trained models per arm, not 80 independent training seeds. The candidate is slower in both seeds (+0.457s and +3.054s).

| Seed | Preset | Mature held-I time | Released drag time | Small-angle drag time | New bottles | Small boosts used | Line RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | `gather` | 0.115s | 0.045s | 0.0013s | 0.400 | 2.800 | 7.23m |
| 42 | `dense_wall` | 0.079s | 0.068s | 0.0008s | 0.175 | 2.875 | 6.47m |
| 43 | `gather` | 0.133s | 0.026s | 0.0000s | 0.250 | 2.400 | 7.09m |
| 43 | `dense_wall` | 0.003s | 0.121s | 0.0004s | 0.025 | 1.450 | 6.40m |

Technique counters include the full final physical tick (at most 1/60s beyond the interpolated finish); the primary time does not. All values are per-episode means; line RMSE is weighted by newly traversed physical distance in the corner zone. Strict combined small-angle/out-in-out credit is zero for every final group. The candidate reduces held-I time and line error, but collects less nitro and loses time. These measurements do not prove causation or sustained drift competence. Two short training seeds are insufficient to estimate training variance reliably.

## Native audit and current reward-v7 correction

Two material issues were found during review. Native `ahead` can preserve a released phase while I is held; dense mature credit now additionally checks actual I release. The prior native sustain probe also seeded `previousSideSlip = speed*sin(angle)` and `previousVelocityRatio = speed*tan(angle)`, although the core stores normalized `sin(angle)` and `abs(tan(angle))`. That manufactured a passing one-tick prior-ratio condition.

With consistent history, the unconditional ratio cutoff is 53.471°. The original Orbit export's conditional `exitAngle` is 40°. In native probes, 3° immediately returned to grip at both 20 and 60m/s. At 60m/s, 54° with same-direction steering retained released drift for 0.5s; neutral steering lost it after 0.05s. A necessary lower angle is not sufficient to sustain drift. Current shaping uses the smaller native angle bound and still requires actual mature native drag phases, forceSlip, released I and appropriate yaw. The C++ engine remains unchanged.

After the I-input fix, reward-v6 was retrained and tested on fresh seeds 23000–23039, before the angle audit. Its actual gate-time measurements are valid, but its angle shaping was still wrong:

| Seed | `gather` completion / mean time | `dense_wall` completion / mean time |
| --- | --- | --- |
| 42 | 40/40 · 7.334s | 39/40 · 6.804s |
| 43 | 40/40 · 7.130s | 39/40 · 8.858s |

See [v6 historical evidence](evidence/reward-exploration-v6.json). These models are not compatible with reward-v7; **no v7 whole-corner performance claim is made**. The user's next priority is training countersteer duration independently with original Orbit and a terminal-speed-only objective, then integrating it into whole-corner timing.

## Follow-up interpretation

Do not promote the candidate or retune against these test seeds. A next study should use new held-out seeds, teach a brief physical initiation followed by released-I steering control in an easier curve curriculum, and compare that curriculum against a time-focused baseline with equal training budgets. Technique rewards remain aids; any candidate must improve the complete approach-to-long-exit time. Longer training, reward scales and curriculum are separate hypotheses, not conclusions of this experiment.

## Reproduce and inspect

See [current training commands and reward definitions](python-training.md) and [historical v5 aggregate evidence](evidence/reward-exploration-v5.json). The manifest records implementation/config/course hashes, schema versions, training seed and dependency versions. `study` rejects incompatible checkpoints.

```sh
.venv/bin/python -m drift_kernel.train --config .local/orbit-training.json \
  --stage right_angle --reward-preset gather --steps 65536 --envs 4 \
  --seed 42 --output .local/runs/study-gather-42-v7

.venv/bin/python -m drift_kernel.study --config .local/orbit-training.json \
  --checkpoint .local/runs/study-gather-42-v7/ppo.zip --temperature 0.5 \
  --start-seed 35000 --episodes 40 --output .local/studies/test-gather-42-v7
```

Repeat with seed 43 and preset `dense_wall`. Reports include detailed trials and a first-episode standalone replay. Private profiles, checkpoints and full traces remain ignored under `.local/`. The aggregate evidence contains no original profile or model weights.

Verification at the end of the v5 study: 63 Python tests, two native CTest executables, and private TS/Python parity over 11 traces / 8,074 steps (maximum position error 2.56e−13m). Tests cover shared fixed finishes, crossing interpolation, snapshot timing, rejecting unrelated-plane crossings, native initiation/release gating, held-I cost, rotated-box wall clearance, no farming, failure timing temperature-1 equivalence to PPO sampling, and exact 20Hz decision versus three 60Hz-tick state/observation/reward equivalence.

The current v7 regression uses normalized native history, tests the conditional threshold at multiple speeds, and rejects actual held-I mature credit even when native phase is released. Later countersteer verification is recorded in its own evidence.

#pragma once
// Batched FrozenCornerEnv (python/drift_kernel/corner_env.py over DriftEnv stage 'right_angle'), one environment per
// slot/thread. A 20Hz decision is three 60Hz ticks. Each tick is split around the frozen countersteer skill, whose
// inference stays in PyTorch/NumPy on the Python side:
//   tickA: controller command (uses the skill ticks of the current state), native step, rewards, termination,
//          zone/apex milestones; then requests skill ticks for the new state if it is mature and inside availability.
//   tickB: window milestone, controller advance, qualified exit, exit constraint, exit valuation request.
// Diagnostics-only paths (line metrics, study metrics, recorded frames) are not ported: evaluation keeps using the
// Python environment on the CPU double kernel.
#include "driftkernel/core/step.hpp"
#include "driftkernel/env/course.hpp"

DK_ENV_BEGIN
namespace driftkernel {
namespace env {

constexpr int kMaxCorners = 8;
constexpr int kTicksPerDecision = 3;
constexpr int kSkillObs = 8;
constexpr int kObservations = 101;
constexpr double kCornerZone = 35., kApexZone = 10.;

enum Component { CProgress, CTime, CNoNitro, CCornerDrift, CCornerGather, CReverse, CCollision, CFinish, CFailure,
                 CRacingLine, CDriftControl, CDriftHold, CWallNear, CCount };
enum Reason { ReasonNone, ReasonEscaped, ReasonRouteJump, ReasonLap, ReasonSegment, ReasonTimeLimit, ReasonMissingExit };
enum Preset { PresetGather, PresetDense, PresetDenseWall };
enum Objective { ObjectiveCountersteerExit, ObjectiveRace };
enum MilestoneId { MZoneDrift, MApexDrag, MWindow, MQualifiedCall, MQualifiedExit, MCount };
enum Transition { TNoZoneDrift, TNoApexDrag, TNeverAvailable, TAvailableNotCalled, TCalledNotQualified, TQualifiedNotFinished, TComplete };
DK_HD inline double milestoneValue(int id) { const double v[MCount] = {1., 2., 2., 3., 5.}; return v[id]; }

template <class R> struct EnvConfig {
 Time dt = 1. / 60;
 Time stageLimit = 20;
 R exitMetres = 180;
 R startSpeed = 35;
 int preset = PresetGather, objective = ObjectiveCountersteerExit;
 bool milestones = false;
 R shapingWeight = 1;
 R colliderHalfX = 0, colliderHalfZ = 0;
 // frozen skill
 int skillVersion = 2, neutralTicks = 12, maxHoldTicks = 60;
 bool requiresNitro = false;
 R slipMin = 0, slipMax = 0, speedMin = 0, speedMax = 0, yawMin = 0, yawMax = 0;
 R referenceSeconds = 0, failureEquivalentSeconds = 0;
};

struct Controller {
 int holdLeft = 0, neutralLeft = 0, turn = 0, calls = 0, completed = 0, rejected = 0, nativeReturnTicks = 0, currentReturnTicks = 0, durationTicks = 0;
 DK_HD bool active() const { return holdLeft > 0 || neutralLeft > 0; }
};

template <class R> struct EnvSlot {
 StateT<R> s;
 // DriftEnv bookkeeping
 Time elapsed = 0, segmentSeconds = 0, lapSeconds = 0; int physicsSteps = 0; R ledgerPosition = 0, ledgerHigh = 0;
 Projection<R> projection; R startS = 0, segmentGoal = 0, finishSpeedKmh = 0;
 bool hasSegmentSeconds = false, hasLapSeconds = false, hasFinishSpeed = false;
 int nextGate = 0, gatesPassed = 0, collisions = 0, targetCorner = 0, entryIndex = -1, cornerIndex = 0;
 R components[CCount] = {}, totals[CCount] = {}, paid[kMaxCorners] = {};
 // FrozenCornerEnv bookkeeping
 Controller ctrl;
 bool requireExit = false, nextRequireExit = false, dragSeen = false, returnDragQualified = false, zoneDriftSeen = false, dragSeenEver = false, done = true;
 int qualifiedExits = 0, windowTicks = 0, rapidRetriggers = 0, milestoneCount = 0, milestones[MCount] = {};
 R constraintCost = 0, milestoneReward = 0, exitValueReward = 0, exitContinuation = 0; bool hasExitContinuation = false;
 bool driftReturning = false;
 // decision/tick scratch
 int action[5] = {1, 0, 0, 0, 0}, tick = 0, reason = ReasonNone, skillTicks = 0;
 R reward = 0, tickTargetOffset = 0, exitHeading = 0;
 bool terminated = false, truncated = false, success = false, inDecision = false, needSkill = false, exitPending = false;
 int err = 0;
};

template <class R> struct Shared {
 const ParamsT<R>* params = nullptr;
 WorldView<R> world;
 CourseView<R> course;
 EnvConfig<R> cfg;
};

template <class R> DK_HD R slipAngle(const StateT<R>& s) {
 const R sine = pysin(s.heading), cosine = pycos(s.heading);
 return pyatan2(s.velocity.x * cosine - s.velocity.z * sine, s.velocity.x * sine + s.velocity.z * cosine);
}
template <class R> DK_HD R speedOf(const StateT<R>& s) { return pyhypot(s.velocity.x, s.velocity.z); }
template <class R> DK_HD Time triggerOf(const StateT<R>& s, const ParamsT<R>& p) {
 return s.triggerType == 2 || s.triggerType == 4 ? Time(.17000000178813934) : p.time.triggerDuration;
}
template <class R> DK_HD int driftTurn(const StateT<R>& s) { return s.lastDriftSteer == -1 || s.lastDriftSteer == 1 ? static_cast<int>(s.lastDriftSteer) : 0; }
template <class R> DK_HD bool matureDrift(const StateT<R>& s, const ParamsT<R>& p) {
 return s.grounded && (s.phase == PhaseId::slip || s.phase == PhaseId::released || s.phase == PhaseId::held) && s.forceSlip
   && s.driftTime > triggerOf(s, p) + p.time.minDriftDuration && driftTurn(s) != 0;
}
// Availability bounds of the frozen skill (without the active/nitro conditions).
template <class R> DK_HD bool skillInBounds(const StateT<R>& s, const EnvConfig<R>& c) {
 const int turn = driftTurn(s);
 const R angle = -turn * (slipAngle(s) * R(kRadToDeg)), speed = speedOf(s), yaw = turn * (s.yawRate * R(kRadToDeg));
 return c.slipMin <= angle && angle <= c.slipMax && c.speedMin <= speed && speed <= c.speedMax && c.yawMin <= yaw && yaw <= c.yawMax;
}
// countersteer.duration_observation (v1) / countersteer_v2.observation (v2), as float32.
template <class R> DK_HD void skillObservation(const StateT<R>& s, int turn, const ParamsT<R>& p, int version, float* out) {
 const R angle = slipAngle(s);
 out[0] = static_cast<float>(pysin(-turn * angle)); out[1] = static_cast<float>(pycos(angle));
 out[2] = static_cast<float>(turn * s.yawRate / R(3.)); out[3] = static_cast<float>(speedOf(s) / R(100.));
 out[4] = static_cast<float>(s.boostRemaining / p.time.boostDuration); out[5] = static_cast<float>(s.driftTime / Time(3.));
 out[6] = static_cast<float>(s.totalDriftTime / Time(3.));
 out[7] = version == 2 ? static_cast<float>(s.triggerType == 3 || s.triggerType == 4 ? 1. : 0.) : 0.f;
}
template <class R> DK_HD int availableTicks(const EnvSlot<R>& e, const Shared<R>& g) {
 if (e.ctrl.active() || !matureDrift(e.s, *g.params) || !skillInBounds(e.s, g.cfg)) return 0;
 const int ticks = e.skillTicks;
 if (!g.cfg.requiresNitro) return ticks;
 return e.s.boostRemaining >= Time(ticks + g.cfg.neutralTicks + 1) / Time(60) ? ticks : 0;
}
// Request inference for the current state when any availability query could reach the skill.
template <class R> DK_HD void requestSkill(EnvSlot<R>& e, const Shared<R>& g, float* obs) {
 e.needSkill = matureDrift(e.s, *g.params) && skillInBounds(e.s, g.cfg);
 e.skillTicks = 0;
 if (e.needSkill) skillObservation(e.s, driftTurn(e.s), *g.params, g.cfg.skillVersion, obs);
}

template <class R> DK_HD bool returnAttempt(const StateT<R>& s, const int* action, const ParamsT<R>& p) {
 const Time trigger = triggerOf(s, p);
 const int steer = action[0] - 1;
 if (s.phase == PhaseId::grip || s.driftTime + Time(1.) / Time(60) < trigger || !action[2] || !steer) return false;
 const int turn = driftTurn(s);
 const bool opposite = turn != 0 && steer == -turn;
 const R angle = slipAngle(s), rs = s.returnSteer, rd = s.returnDirection;
 const bool inherited = angle < 0 ? ((steer == -1 && rs > 0) || (steer == 1 && rd == -1 && rs < 0))
                                  : ((steer == 1 && rs < 0) || (steer == -1 && rd == 1 && rs > 0));
 return opposite || inherited;
}

template <class R> DK_HD R milestone(EnvSlot<R>& e, const Shared<R>& g, int id) {
 if (!g.cfg.milestones) return 0;
 for (int i = 0; i < e.milestoneCount; i++) if (e.milestones[i] == id) return 0;
 e.milestones[e.milestoneCount++] = id; e.milestoneReward += R(milestoneValue(id));
 return g.cfg.shapingWeight * R(milestoneValue(id));
}
// CPython 3.12 sum() over floats started from int 0: Neumaier compensated summation.
template <class R> DK_HD R pysum(const R* values, int count) {
 R f = R(0) + values[0], c = 0;
 for (int i = 1; i < count; i++) {
  const R x = values[i], t = f + x;
  if (m::abs(f) >= m::abs(x)) c += (f - t) + x; else c += (x - t) + f;
  f = t;
 }
 if (c != 0 && m::isfinite(c)) f += c;
 return f;
}
template <class R> DK_HD R weightedReward(const R* c, R shapingWeight) {
 const R objective[3] = {c[CTime], c[CFinish], c[CFailure]};
 const R shaping[10] = {c[CProgress], c[CNoNitro], c[CCornerDrift], c[CCornerGather], c[CReverse], c[CCollision],
                        c[CRacingLine], c[CDriftControl], c[CDriftHold], c[CWallNear]};
 return pysum(objective, 3) + shapingWeight * pysum(shaping, 10);
}

// ---- rewards.py ----
template <class R> DK_HD R minimumSustainAngle(R exitAngle) { return pymin(exitAngle, R(pyatan(R(core::driftSustainRatioValue)))); }
template <class R> DK_HD R nitroInactivePenalty(const StateT<R>& previous, const Input& command, Time dt, Time boostDuration) {
 const bool active = !command.brake && (previous.boostRemaining > 0 || (command.boost && previous.nitroStock > 0 && boostDuration > 0));
 return active ? R(0.) : R(-.25) * R(dt);
}
template <class R> DK_HD R lineTarget(const CourseView<R>& c, R offset) {
 const R fraction = pymax(R(0.), (m::abs(offset) - R(kApexZone)) / (R(kCornerZone) - R(kApexZone)));
 const R smooth = fraction * fraction * (3 - 2 * fraction);
 return (R(-.5) + smooth) * c.halfWidth;
}
template <class R> DK_HD R sharpCornerDriftBonus(const CourseView<R>& c, const Projection<R>& projection, const StateT<R>& previous, const StateT<R>& s,
                                                R credit, R moved, bool driftPressed, Time protectedSeconds, R minimumSpeed, R exitAngle) {
 const auto slipOrReleased = [](const StateT<R>& x) { return x.phase == PhaseId::slip || x.phase == PhaseId::released; };
 if (credit <= 0 || moved <= 0 || driftPressed || !s.grounded || !previous.grounded || !slipOrReleased(s) || !slipOrReleased(previous)
     || !s.forceSlip || s.driftTime <= protectedSeconds) return 0.;
 const R vx = s.velocity.x, vz = s.velocity.z, sine = pysin(s.heading), cosine = pycos(s.heading);
 const R forward = vx * sine + vz * cosine, lateral = vx * cosine - vz * sine, speed = pyhypot(vx, vz);
 if (forward <= 0 || speed <= minimumSpeed) return 0.;
 const R slip = m::abs(pyatan2(lateral, forward)), lower = minimumSustainAngle(exitAngle), excess = slip - lower;
 const R margin = R(2 * kDegToRad), window = R(12 * kDegToRad);
 if (excess <= 0 || excess >= window) return 0.;
 const R angleScore = pymin(excess / margin, (window - excess) / (window - margin));
 R best = 0.;
 for (int i = 0; i < c.cornerCount; i++) {
  const R offset = routeOffset(c, projection.s, c.cornerS[i]), turn = c.cornerTurn[i];
  if (m::abs(offset) > R(kCornerZone) || s.yawRate * turn <= 0) continue;
  const R target = lineTarget(c, offset);
  const R outside = projection.lateral * (turn > 0 ? -1 : 1);
  const R score = pymax(R(0.), 1 - m::abs(outside - target) / (R(.45) * c.halfWidth));
  best = pymax(best, score);
 }
 return R(.02) * pymin(credit, moved) * angleScore * best;
}
// corner_line_score: returns false when no sharp corner zone contains the projection.
template <class R> DK_HD bool cornerLineScore(const CourseView<R>& c, const Projection<R>& projection, R& score) {
 for (int i = 0; i < c.cornerCount; i++) {
  const R offset = routeOffset(c, projection.s, c.cornerS[i]);
  if (m::abs(offset) <= R(kCornerZone)) {
   const R target = lineTarget(c, offset), lateral = projection.lateral * (c.cornerTurn[i] > 0 ? -1 : 1);
   score = pymax(R(0.), 1 - m::abs(lateral - target) / (R(.45) * c.halfWidth));
   return true;
  }
 }
 score = 0.;
 return false;
}
template <class R> DK_HD R carriedTanks(const StateT<R>& s, R capacity) {
 return pymin(capacity, pymax(R(0.), s.nitroGauge + pymax(R(0.), s.nitroPending))) / capacity;
}
template <class R> DK_HD int sharpCornerGather(const CourseView<R>& c, const Projection<R>& projection, const StateT<R>& previous, const StateT<R>& s,
                                              const ParamsT<R>& p, R credit, R moved, const R* paid, R& tanks) {
 tanks = 0.;
 if (credit <= 0 || moved <= 0 || !previous.grounded || !s.grounded) return -1;
 if (s.velocity.x * pysin(projection.heading) + s.velocity.z * pycos(projection.heading) <= 0) return -1;
 const R used = s.nitroUsed - previous.nitroUsed;
 if ((previous.nitroStock >= p.nitroSlots && used <= 0) || s.nitroWasted > previous.nitroWasted) return -1;
 const R capacity = p.driftMaxGauge - p.driftGaugeMinus;
 const R earned = s.nitroCollected - previous.nitroCollected + carriedTanks(s, capacity) - carriedTanks(previous, capacity);
 if (earned <= 0) return -1;
 for (int i = 0; i < c.cornerCount; i++) {
  if (m::abs(routeOffset(c, projection.s, c.cornerS[i])) <= R(kCornerZone)) {
   tanks = pymin(pymin(earned, R(.04) * pymin(credit, moved)), pymax(R(0.), R(2.) - paid[i]));
   return i;
  }
 }
 return -1;
}
template <class R> DK_HD void explorationBonuses(int preset, const CourseView<R>& c, const Projection<R>& projection, const StateT<R>& s, R credit, R moved,
                                                Time protectedSeconds, R minimumSpeed, bool driftPressed, R exitAngle, R& line, R& control) {
 line = 0.; control = 0.;
 if (preset == PresetGather || credit <= 0 || moved <= 0 || !s.grounded) return;
 R score; if (!cornerLineScore(c, projection, score)) return;
 const R vx = s.velocity.x, vz = s.velocity.z;
 if (vx * pysin(projection.heading) + vz * pycos(projection.heading) <= 0) return;
 const R distance = pymin(credit, moved);
 line = R(.025) * distance * score;
 if (s.phase == PhaseId::grip || pyhypot(vx, vz) <= minimumSpeed) return;
 const R sine = pysin(s.heading), cosine = pycos(s.heading);
 const R forward = vx * sine + vz * cosine, side = vx * cosine - vz * sine;
 if (forward <= 0) return;
 const R angle = m::abs(pyatan2(side, forward)), lower = minimumSustainAngle(exitAngle);
 R phaseScore;
 if (s.driftTime <= protectedSeconds) phaseScore = angle > R(.5 * kDegToRad) ? R(.25) : R(0.);
 else phaseScore = !driftPressed && (s.phase == PhaseId::slip || s.phase == PhaseId::released) && s.forceSlip && angle > lower ? R(1.) : R(0.);
 const R angleScore = pyexp(-pysquare(pymax(R(0.), angle - lower - R(2 * kDegToRad)) / R(30 * kDegToRad)));
 control = R(.025) * distance * phaseScore * angleScore;
}
template <class R> DK_HD R driftHoldCost(int preset, const CourseView<R>& c, const Projection<R>& projection, const StateT<R>& s, bool driftPressed,
                                        Time protectedSeconds, Time dt) {
 R score;
 if (preset != PresetGather && driftPressed && s.grounded && s.phase == PhaseId::held && s.driftTime > protectedSeconds && cornerLineScore(c, projection, score))
  return R(-.5) * R(dt);
 return 0.;
}
template <class R> DK_HD R ringClearance(const R* ring, const R* edges, const R* edgeSq, int n, R x, R z, R fx, R fz, R hx, R hz) {
 int index = 0; R distance = 0, rxBest = 0, rzBest = 0;
 for (int i = 0; i < n; i++) {
  const R dx = x - ring[2*i], dz = z - ring[2*i+1], ex = edges[2*i], ez = edges[2*i+1];
  const R t = npclip((dx * ex + dz * ez) / edgeSq[i], R(0), R(1));
  const R rx = dx - t * ex, rz = dz - t * ez, d = m::sqrt(rx * rx + rz * rz);
  if (i == 0 || d < distance) { index = i; distance = d; rxBest = rx; rzBest = rz; }
 }
 (void)index;
 if (distance < R(1e-9)) return -pymax(hx, hz);
 const R nx = rxBest / distance, nz = rzBest / distance, rightX = fz, rightZ = -fx;
 const R extent = m::abs(nx * rightX + nz * rightZ) * hx + m::abs(nx * fx + nz * fz) * hz;
 return distance - extent;
}
template <class R> DK_HD R wallProximityCost(int preset, const CourseView<R>& c, const StateT<R>& s, R hx, R hz, Time dt) {
 if (preset != PresetDenseWall || !s.grounded) return 0.;
 const R fx = pysin(s.heading), fz = pycos(s.heading), x = s.position.x, z = s.position.z;
 const R inner = ringClearance(c.inner, c.innerEdges, c.innerEdgeSq, c.n, x, z, fx, fz, hx, hz);
 const R outer = ringClearance(c.outer, c.outerEdges, c.outerEdgeSq, c.n, x, z, fx, fz, hx, hz);
 const R gap = pymin(inner, outer);
 return R(-2.) * R(dt) * pymin(R(1.), pymax(R(0.), (R(.3) - gap) / R(.3)));
}

// ---- corner_value.ExitValue.seconds: unchanged kernel on flat ground, steering onto the exit straight ----
template <class R> DK_HD R exitSeconds(StateT<R> s, R heading, const ParamsT<R>& p, int& err) {
 const R x0 = s.position.x, z0 = s.position.z, dx = pysin(heading), dz = pycos(heading);
 R before = 0.;
 Input input; input.throttle = true; input.boost = true; input.smallBoost = true;
 for (int tick = 1; tick <= 3600; tick++) {
  const R error = pymod(heading - s.heading + R(kPi), R(2 * kPi)) - R(kPi) - R(.15) * s.yawRate;
  input.steer = error > R(.03) ? 1 : error < R(-.03) ? -1 : 0;
  Err e; s = core::step(s, input, p, Time(1. / 60), static_cast<const WorldView<R>*>(nullptr), e).state;
  if (e) { err = e.code; return R(3600) / R(60); }
  const R after = (s.position.x - x0) * dx + (s.position.z - z0) * dz;
  if (after >= R(600.)) return (R(tick - 1) + (R(600.) - before) / (after - before)) / R(60);
  before = after;
 }
 return R(3600) / R(60);
}

// ---- reset (DriftEnv.reset right_angle + FrozenCornerEnv.reset) ----
template <class R> DK_HD void resetBookkeeping(EnvSlot<R>& e, const Shared<R>& g, int corner) {
 const CourseView<R>& c = g.course;
 e.projection = project(c, e.s.position.x, e.s.position.z);
 e.startS = e.projection.s;
 e.cornerIndex = corner;
 e.segmentGoal = pymod(c.cornerS[corner] + g.cfg.exitMetres - e.startS, c.length);
 int lo = 0, hi = c.gateCount;  // searchsorted(side='left')
 const R key = e.startS + R(1e-7);
 while (lo < hi) { const int mid = (lo + hi) / 2; if (c.gateS[mid] < key) lo = mid + 1; else hi = mid; }
 e.nextGate = lo % c.gateCount;
 e.gatesPassed = 0; e.ledgerPosition = 0.; e.ledgerHigh = 0.; e.elapsed = 0.; e.physicsSteps = 0; e.collisions = 0;
 for (int k = 0; k < CCount; k++) { e.totals[k] = 0.; e.components[k] = 0.; }
 for (int k = 0; k < kMaxCorners; k++) e.paid[k] = 0.;
 e.hasLapSeconds = e.hasSegmentSeconds = e.hasFinishSpeed = false; e.lapSeconds = e.segmentSeconds = 0; e.finishSpeedKmh = 0;
 int target = 0; R bestOffset = 0;
 for (int i = 0; i < c.cornerCount; i++) { const R o = pymod(c.cornerS[i] - e.startS, c.length); if (i == 0 || o < bestOffset) { target = i; bestOffset = o; } }
 e.targetCorner = target;
 e.requireExit = e.nextRequireExit; e.ctrl = Controller{};
 e.dragSeen = e.returnDragQualified = false; e.qualifiedExits = 0; e.constraintCost = 0.;
 e.zoneDriftSeen = e.dragSeenEver = false; e.windowTicks = 0; e.milestoneCount = 0; e.milestoneReward = 0.;
 e.rapidRetriggers = 0; e.hasExitContinuation = false; e.exitContinuation = 0; e.exitValueReward = 0.;
 e.done = false; e.reason = ReasonNone; e.success = false; e.terminated = e.truncated = false; e.reward = 0; e.err = 0;
 e.inDecision = false; e.exitPending = false; e.driftReturning = false;
}
// DriftEnv._restore_entry: a recorded entry state (already overlaid on the initial state) shifted across the lane by
// `shift` metres and rotated with its velocity by `turnDegrees`; slip, yaw and drift history stay real.
template <class R> DK_HD void resetFromEntry(EnvSlot<R>& e, const Shared<R>& g, const StateT<R>& entry, int corner, int entryIndex,
                                            bool randomize, R shift, R turnDegrees) {
 e.s = entry;
 if (randomize) {
  const R heading = project(g.course, e.s.position.x, e.s.position.z).heading;
  const R turn = turnDegrees * R(kPi) / R(180);
  e.s.position.x += pycos(heading) * shift;
  e.s.position.z -= pysin(heading) * shift;
  const R vx = e.s.velocity.x, vz = e.s.velocity.z;
  e.s.velocity.x = vx * pycos(turn) + vz * pysin(turn);
  e.s.velocity.z = -vx * pysin(turn) + vz * pycos(turn);
  e.s.heading += turn;
 }
 resetBookkeeping(e, g, corner);
 e.entryIndex = entryIndex;
}
// DriftEnv._restore_start for the authored course: 70m before the corner (+offset), outer lane, 35m/s, one bottle.
template <class R> DK_HD void resetAuthored(EnvSlot<R>& e, const Shared<R>& g, const StateT<R>& initial, int corner, R startOffset, R lateralJitter,
                                           R headingJitter) {
 const CourseView<R>& c = g.course;
 const R startS = c.cornerS[corner] - R(70.) + startOffset;
 const R lateral = R(.4) * c.halfWidth + lateralJitter;
 const CoursePoint<R> point = sample(c, startS);
 e.s = initial; e.s.groundContact.reset();
 e.s.position = {point.x + pycos(point.heading) * lateral, point.z - pysin(point.heading) * lateral};
 e.s.heading = point.heading + headingJitter;
 e.s.velocity = {pysin(point.heading) * g.cfg.startSpeed, pycos(point.heading) * g.cfg.startSpeed};
 e.s.trackHeight = 0.; e.s.hasTrackHeight = true; e.s.height = 0.; e.s.verticalVelocity = 0.; e.s.grounded = true; e.s.pitch = 0.;
 e.s.targetPitch = 0.; e.s.roll = 0.; e.s.hasRoll = true; e.s.yawRate = 0.; e.s.nitroStock = 1.; e.s.nitroGauge = 0.; e.s.nitroPending = 0.;
 resetBookkeeping(e, g, corner);
 e.entryIndex = -1;
}

// ---- DriftEnv.step with one 60Hz substep ----
template <class R> DK_HD void baseStep(EnvSlot<R>& e, const Shared<R>& g, const int* effective) {
 const CourseView<R>& c = g.course; const ParamsT<R>& p = *g.params; const Time dt = g.cfg.dt;
 Input command; command.throttle = true; command.steer = effective[0] - 1; command.brake = effective[1] != 0;
 command.drift = effective[2] != 0; command.boost = effective[3] != 0; command.smallBoost = effective[4] != 0;
 R* components = e.components;
 for (int k = 0; k < CCount; k++) components[k] = 0.;
 bool terminated = false, truncated = false; int reason = ReasonNone;
 const StateT<R> old = e.s;
 const R oldX = old.position.x, oldZ = old.position.z;
 Err err; const auto result = core::step(e.s, command, p, dt, &g.world, err);
 if (err) { e.err = err.code; e.terminated = true; return; }
 e.s = result.state; e.driftReturning = result.telemetry.driftReturning;
 e.elapsed += dt; e.physicsSteps += 1;
 const R x = e.s.position.x, z = e.s.position.z;
 components[CTime] -= R(1.0) * R(dt);
 components[CNoNitro] += nitroInactivePenalty(old, command, dt, p.time.boostDuration);
 do {
  if (!contains(c, x, z) || e.s.height < -2 || e.s.height > 10) {
   terminated = true; reason = ReasonEscaped; components[CFailure] -= R(20.0); break;
  }
  const Projection<R> projected = project(c, x, z, e.projection.segment);
  const R delta = pymod(projected.s - e.projection.s + c.length / 2, c.length) - c.length / 2;
  const R moved = pydist(x, z, oldX, oldZ);
  const R cornerAllowance = 2 * m::sqrt(R(2)) * c.halfWidth;
  if (projected.distance > m::sqrt(R(2)) * c.halfWidth + R(1e-6) || m::abs(delta) > cornerAllowance + R(3.0) * moved + R(1.0)) {
   terminated = true; reason = ReasonRouteJump; components[CFailure] -= R(20.0); break;
  }
  e.projection = projected;
  e.ledgerPosition += delta;
  const R credit = pymax(R(0.0), e.ledgerPosition - e.ledgerHigh);
  e.ledgerHigh = pymax(e.ledgerHigh, e.ledgerPosition);
  components[CProgress] += credit / R(10.0);
  const Time trigger = triggerOf(e.s, p), protectedSeconds = trigger + p.time.minDriftDuration;
  components[CCornerDrift] += sharpCornerDriftBonus(c, projected, old, e.s, credit, moved, command.drift, protectedSeconds, p.exitDriftSpeed, p.exitAngle);
  R tanks; const int corner = sharpCornerGather(c, projected, old, e.s, p, credit, moved, e.paid, tanks);
  if (corner >= 0) { e.paid[corner] += tanks; components[CCornerGather] += R(2.) * tanks; }
  R line, control; explorationBonuses(g.cfg.preset, c, projected, e.s, credit, moved, protectedSeconds, p.exitDriftSpeed, command.drift, p.exitAngle, line, control);
  components[CRacingLine] += line; components[CDriftControl] += control;
  components[CDriftHold] += driftHoldCost(g.cfg.preset, c, projected, e.s, command.drift, protectedSeconds, dt);
  components[CWallNear] += wallProximityCost(g.cfg.preset, c, e.s, g.cfg.colliderHalfX, g.cfg.colliderHalfZ, dt);
  components[CReverse] -= pymax(R(0.0), -delta) / R(20.0);
  const R speedOld = pyhypot(old.velocity.x, old.velocity.z), speedNew = pyhypot(e.s.velocity.x, e.s.velocity.z);
  if (speedOld - speedNew > 4) {
   R inner, outer; distanceToEdges(c, x, z, inner, outer);
   if (pymin(inner, outer) < R(1.5)) { e.collisions += 1; components[CCollision] -= pymin(R(2.0), (speedOld - speedNew) / R(20.0)); }
  }
  if (crossesGate(c, oldX, oldZ, x, z, e.nextGate)) {
   const int crossed = e.nextGate;
   e.nextGate = (e.nextGate + 1) % c.gateCount; e.gatesPassed += 1;
   if (crossed == 0 && e.gatesPassed >= c.gateCount && e.ledgerPosition > R(.8) * c.length) {
    const CoursePoint<R> gate = sample(c, R(0));
    const R dirX = pysin(gate.heading), dirZ = pycos(gate.heading);
    const R before = (oldX - gate.x) * dirX + (oldZ - gate.z) * dirZ, after = (x - gate.x) * dirX + (z - gate.z) * dirZ;
    const R fraction = pymax(R(0.0), pymin(R(1.0), -before / (after - before)));
    e.lapSeconds = e.elapsed - dt + Time(fraction) * dt; e.hasLapSeconds = true;
    terminated = true; reason = ReasonLap; components[CFinish] += R(100.0);
   }
  }
  if (e.ledgerPosition >= e.segmentGoal) {
   const CoursePoint<R> finish = sample(c, e.startS + e.segmentGoal);
   const R dirX = pysin(finish.heading), dirZ = pycos(finish.heading);
   const R before = (oldX - finish.x) * dirX + (oldZ - finish.z) * dirZ, after = (x - finish.x) * dirX + (z - finish.z) * dirZ;
   if (before <= 0 && 0 < after) {
    const R fraction = pymax(R(0.), pymin(R(1.), -before / (after - before)));
    const R hitX = oldX + fraction * (x - oldX), hitZ = oldZ + fraction * (z - oldZ);
    const R lateral = (hitX - finish.x) * dirZ - (hitZ - finish.z) * dirX;
    if (m::abs(lateral) <= c.halfWidth && contains(c, hitX, hitZ)) {
     e.segmentSeconds = e.elapsed - dt + Time(fraction) * dt; e.hasSegmentSeconds = true;
     e.finishSpeedKmh = (speedOld + fraction * (speedNew - speedOld)) * R(3.6); e.hasFinishSpeed = true;
     terminated = true; reason = ReasonSegment; components[CFinish] += R(100.0);
    }
   }
  }
  if (terminated) break;
  if (e.elapsed + Time(1e-9) >= g.cfg.stageLimit) { truncated = true; reason = ReasonTimeLimit; break; }
 } while (false);
 for (int k = 0; k < CCount; k++) e.totals[k] += components[k];
 e.terminated = terminated; e.truncated = truncated; e.reason = reason;
 e.success = reason == ReasonSegment || reason == ReasonLap;
}

template <class R> DK_HD void tickA(EnvSlot<R>& e, const Shared<R>& g, float* skillObs) {
 const ParamsT<R>& p = *g.params; const CourseView<R>& c = g.course;
 const StateT<R> previous = e.s;
 const R water = e.ledgerHigh;
 if (previous.phase == PhaseId::grip && !e.ctrl.active()) e.dragSeen = false;
 const int calls = e.ctrl.calls;
 int effective[5]; for (int k = 0; k < 5; k++) effective[k] = e.action[k];
 if (!e.ctrl.active() && returnAttempt(previous, effective, p)) {
  const int ticks = availableTicks(e, g);
  if (ticks) {
   e.ctrl.holdLeft = ticks; e.ctrl.neutralLeft = g.cfg.neutralTicks; e.ctrl.turn = driftTurn(previous);
   e.ctrl.durationTicks = ticks; e.ctrl.currentReturnTicks = 0; e.ctrl.calls += 1;
  } else { effective[2] = 0; e.ctrl.rejected += 1; }
 }
 if (e.ctrl.active()) { effective[0] = e.ctrl.holdLeft ? 1 - e.ctrl.turn : 1; effective[1] = 0; effective[2] = e.ctrl.holdLeft > 0 ? 1 : 0; }
 if (e.ctrl.calls > calls) { e.returnDragQualified = e.dragSeen; if (e.dragSeen) e.reward += milestone(e, g, MQualifiedCall); }
 baseStep(e, g, effective);
 e.tick += 1;
 if (e.err) { e.needSkill = false; return; }
 e.reward += weightedReward(e.components, g.cfg.shapingWeight);
 if (previous.phase == PhaseId::grip && e.s.phase == PhaseId::trigger && (e.s.triggerType == 3 || e.s.triggerType == 4)) e.rapidRetriggers += 1;
 if (!e.ctrl.active() && e.s.retriggers > previous.retriggers) e.dragSeen = false;
 const R moved = pyhypot(e.s.position.x - previous.position.x, e.s.position.z - previous.position.z);
 const R credit = pymin(moved, pymax(R(0.), e.ledgerHigh - water));
 const R target = c.cornerS[e.targetCorner];
 const R targetOffset = pymod(e.projection.s - target + c.length / 2, c.length) - c.length / 2;
 e.tickTargetOffset = targetOffset;
 const bool releasedDrift = !effective[2] && matureDrift(e.s, p) && (e.s.phase == PhaseId::slip || e.s.phase == PhaseId::released);
 if (releasedDrift && m::abs(targetOffset) <= R(kCornerZone) && !e.ctrl.active()) { e.zoneDriftSeen = true; e.reward += milestone(e, g, MZoneDrift); }
 if (m::abs(targetOffset) <= 10 && credit > 0 && releasedDrift) { e.dragSeen = e.dragSeenEver = true; e.reward += milestone(e, g, MApexDrag); }
 requestSkill(e, g, skillObs);
}

template <class R> DK_HD void tickB(EnvSlot<R>& e, const Shared<R>& g) {
 if (e.dragSeen && !e.ctrl.active() && availableTicks(e, g)) { e.windowTicks += 1; e.reward += milestone(e, g, MWindow); }
 bool completed = false;
 if (e.ctrl.holdLeft) {
  const int count = e.driftReturning ? 1 : 0;
  e.ctrl.nativeReturnTicks += count; e.ctrl.currentReturnTicks += count; e.ctrl.holdLeft -= 1;
 } else if (e.ctrl.neutralLeft) {
  e.ctrl.neutralLeft -= 1;
  if (e.ctrl.neutralLeft == 0) { e.ctrl.completed += 1; completed = true; }
 }
 if (completed && e.ctrl.currentReturnTicks > 0 && e.returnDragQualified && e.tickTargetOffset >= 0) { e.qualifiedExits += 1; e.reward += milestone(e, g, MQualifiedExit); }
 if (e.success && e.requireExit && !e.qualifiedExits) {
  e.constraintCost -= R(120.); e.reward -= R(120.); e.success = false; e.reason = ReasonMissingExit;
 }
 if (e.success && g.cfg.objective == ObjectiveRace) {
  // Valued after the tick loop (exitPass); the loop ends here because a success terminates the episode.
  e.exitPending = true; e.exitHeading = sample(g.course, e.startS + e.segmentGoal).heading;
 }
}

template <class R> DK_HD void exitPass(EnvSlot<R>& e, const Shared<R>& g) {
 if (!e.exitPending) return;
 int err = 0;
 e.exitContinuation = exitSeconds(e.s, e.exitHeading, *g.params, err); e.hasExitContinuation = true;
 if (err) e.err = err;
 e.exitValueReward = g.cfg.referenceSeconds - e.exitContinuation; e.reward += e.exitValueReward;
 e.exitPending = false;
}

// DriftEnv._features + FrozenCornerEnv extras (101 float32 values).
template <class R> DK_HD bool observe(const EnvSlot<R>& e, const Shared<R>& g, float* out) {
 const StateT<R>& s = e.s; const ParamsT<R>& p = *g.params; const CourseView<R>& c = g.course; const Projection<R>& proj = e.projection;
 R f[95]; int k = 0;
 const R heading = s.heading, sine = pysin(heading), cosine = pycos(heading), vx = s.velocity.x, vz = s.velocity.z;
 const R forward = vx * sine + vz * cosine, lateral = vx * cosine - vz * sine, speed = pyhypot(vx, vz);
 const R slip = speed > R(1e-9) ? pyatan2(lateral, forward) : R(0);
 const R error = proj.heading - heading, x = s.position.x, z = s.position.z;
 R inner, outer; distanceToEdges(c, x, z, inner, outer);
 const R capacity = p.driftMaxGauge - p.driftGaugeMinus, pi = R(kPi);
 f[k++] = forward / 100; f[k++] = lateral / 100; f[k++] = s.verticalVelocity / 50; f[k++] = s.yawRate / 10;
 f[k++] = pysin(slip); f[k++] = pycos(slip); f[k++] = pysin(error); f[k++] = pycos(error);
 f[k++] = proj.lateral / c.halfWidth; f[k++] = inner / 30; f[k++] = outer / 30; f[k++] = s.height / 10; f[k++] = s.pitch / pi;
 f[k++] = (s.hasRoll ? s.roll : R(0)) / pi; f[k++] = s.targetPitch / pi; f[k++] = s.grounded ? R(1) : R(0); f[k++] = R(s.airTime / 5);
 f[k++] = s.nitroGauge / capacity; f[k++] = s.nitroPending / capacity; f[k++] = s.nitroStock / p.nitroSlots;
 f[k++] = R(s.boostRemaining / pymax(Time(.001), p.time.boostDuration)); f[k++] = R(s.smallBoostRemaining);
 f[k++] = R(s.smallBoostReadyRemaining / pymax(Time(.001), p.time.smallBoostWindow)); f[k++] = R(s.smallBoostReadyAge / 5); f[k++] = R(s.smallBoostDoubleDelay);
 f[k++] = R(s.startBoostRemaining / 5); f[k++] = (e.ledgerHigh - e.ledgerPosition) / 100;
 f[k++] = pysin(proj.s / c.length * 2 * pi); f[k++] = pycos(proj.s / c.length * 2 * pi);
 int nearest = 0; R nearestOffset = 0;
 for (int i = 0; i < c.cornerCount; i++) { const R o = m::abs(routeOffset(c, proj.s, c.cornerS[i])); if (i == 0 || o < nearestOffset) { nearest = i; nearestOffset = o; } }
 f[k++] = c.cornerCount ? (R(2.) - e.paid[nearest]) / R(2.) : R(0.);
 const R goal = e.segmentGoal != 0 ? e.segmentGoal : c.length;
 f[k++] = (goal - e.ledgerPosition) / c.length; f[k++] = R(e.elapsed / 120); f[k++] = R(e.gatesPassed) / R(c.gateCount);
 f[k++] = pymod(c.gateS[e.nextGate] - proj.s, c.length) / 100;
 f[k++] = 0; f[k++] = 0; f[k++] = 1; f[k++] = 0;  // stage one-hot: straight, corner, right_angle, full
 const PhaseId phases[5] = {PhaseId::grip, PhaseId::trigger, PhaseId::slip, PhaseId::held, PhaseId::released};
 for (int i = 0; i < 5; i++) f[k++] = s.phase == phases[i] ? R(1) : R(0);
 const bool flags[14] = {s.smallBoostQualified, s.smallBoostNitroQueued, s.smallBoostIsDouble, s.smallBoostDoubleCached, s.ahead, s.forceSlip,
                         s.hasTriggerCuttingOper, s.previousTrigger, s.steerCurveHighAngle, s.lastDriftWasBroken, s.returnProtectLatched,
                         s.previousDrift, s.previousBoost, s.previousSmallBoost};
 for (int i = 0; i < 14; i++) f[k++] = flags[i] ? R(1) : R(0);
 f[k++] = R(s.driftTime / 5); f[k++] = R(s.totalDriftTime / 10); f[k++] = R(s.nitroDriftTime / 10); f[k++] = R(s.nitroDirectionTime / 5);
 f[k++] = R(s.nitroFullTime / 1); f[k++] = R(s.steerTime / 5); f[k++] = R(s.timeSinceDriftEnd / 5); f[k++] = R(s.postDriftDragTime / 1);
 f[k++] = R(s.smallBoostReleaseAge / 2); f[k++] = s.previousSideSlip / 1; f[k++] = s.previousVelocityRatio / 10; f[k++] = s.triggerType / 5;
 f[k++] = s.startBoostStep / 3; f[k++] = s.smallBoostChain / 2; f[k++] = s.previousSteer / 1; f[k++] = s.lastDriftSteer / 1;
 f[k++] = s.returnSteer / 1; f[k++] = s.returnDirection / 1; f[k++] = s.lastReleaseDriftDirection / 1; f[k++] = s.smallBoostReleaseSteer / 1;
 f[k++] = s.nitroLastDirection / 1;
 f[k++] = pysin(s.previousSlipAngle); f[k++] = pycos(s.previousSlipAngle);
 const int distances[5] = {5, 15, 30, 60, 100};
 for (int i = 0; i < 5; i++) {
  const CoursePoint<R> target = sample(c, proj.s + distances[i]);
  const R dx = target.x - x, dz = target.z - z;
  f[k++] = (dx * cosine - dz * sine) / 100; f[k++] = (dx * sine + dz * cosine) / 100; f[k++] = -s.height / 50;
 }
 bool finite = true;
 for (int i = 0; i < 95; i++) { if (!m::isfinite(f[i])) finite = false; out[i] = static_cast<float>(npclip(f[i], R(-10), R(10))); }
 out[95] = static_cast<float>(R(e.ctrl.holdLeft) / R(g.cfg.maxHoldTicks));
 out[96] = static_cast<float>(R(e.ctrl.neutralLeft) / R(g.cfg.neutralTicks));
 out[97] = availableTicks(e, g) > 0 ? 1.f : 0.f;
 out[98] = e.qualifiedExits > 0 ? 1.f : 0.f; out[99] = e.dragSeen ? 1.f : 0.f; out[100] = e.requireExit ? 1.f : 0.f;
 return finite;
}

template <class R> DK_HD int transitionStage(const EnvSlot<R>& e, bool success) {
 if (success) return TComplete;
 if (e.qualifiedExits) return TQualifiedNotFinished;
 if (e.ctrl.calls) return TCalledNotQualified;
 if (e.windowTicks) return TAvailableNotCalled;
 if (e.dragSeenEver) return TNeverAvailable;
 return e.zoneDriftSeen ? TNoApexDrag : TNoZoneDrift;
}

}  // namespace env
}  // namespace driftkernel
DK_ENV_END

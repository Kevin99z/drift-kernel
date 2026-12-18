#include "driftkernel/race.hpp"

namespace driftkernel::race {
namespace {

using namespace core;
using namespace curve;

struct Motion {
 V3 front, right;
 double longitudinal, lateral, speed, worldSpeed, angle;
};

V3 velocityOf(const State& s) {
 return {{s.velocity.x, s.verticalVelocity, s.velocity.z}};
}

double yOf(const State& s) {
 return s.trackHeight + s.height;
}

V3 mechanismPoint(const Mechanism& mechanism, const State& s) {
 const auto& [qx, qy, qz, qw] = mechanism.quaternion.v;
 const auto& c = mechanism.center;
 const double x = s.position.x - c[0], y = yOf(s) + .4 - c[1], z = s.position.z - c[2];
 // Rotate into the trigger frame with the inverse quaternion.
 const double tx = 2 * (-qy * z + qz * y), ty = 2 * (-qz * x + qx * z), tz = 2 * (-qx * y + qy * x);
 return {{x + qw * tx - qy * tz + qz * ty,
          y + qw * ty - qz * tx + qx * tz,
          z + qw * tz - qx * ty + qy * tx}};
}

bool insideMechanism(const Mechanism& mechanism, const V3& point) {
 for (int i = 0; i < 3; ++i) {
  if (std::abs(point[i]) > mechanism.halfSize[i] + .4) return false;
 }
 return true;
}

Opt<double> mechanismEntry(const Mechanism& mechanism, const V3& a, const V3& b) {
 double lo = 0, hi = 1;
 for (int i = 0; i < 3; ++i) {
  const double delta = b[i] - a[i], radius = mechanism.halfSize[i] + .4;
  if (std::abs(delta) < 1e-10) {
   if (std::abs(a[i]) > radius) return {};
   continue;
  }
  const double t0 = (-radius - a[i]) / delta, t1 = (radius - a[i]) / delta;
  lo = std::max(lo, std::min(t0, t1));
  hi = std::min(hi, std::max(t0, t1));
  if (lo > hi) return {};
 }
 return Opt<double>::some(lo);
}

V3 directionForce(const State& s, const std::vector<Mechanism>& mechanisms) {
 V3 force{};
 for (const auto& mechanism : mechanisms) {
  if (mechanism.type == MechanismType::directionForce && insideMechanism(mechanism, mechanismPoint(mechanism, s)))
   force = add(force, mechanism.force);
 }
 return force;
}

void applyMechanisms(const Vehicle& before, Vehicle& next, const std::vector<Mechanism>& mechanisms,
                     const ParamsT<double>& p, const WorldView<double>& world, Err& error, double dt) {
 if (mechanisms.empty()) return;

 struct Entry { std::size_t index; double time; };
 std::vector<Entry> hits;
 auto& s = next.physics;
 next.mechanismTriggers.clear();
 for (std::size_t i = 0; i < mechanisms.size(); ++i) {
  const auto& mechanism = mechanisms[i];
  const V3 end = mechanismPoint(mechanism, s);
  if (insideMechanism(mechanism, end)) next.mechanismTriggers.push_back(i);
  if (std::find(before.mechanismTriggers.begin(), before.mechanismTriggers.end(), i) != before.mechanismTriggers.end())
   continue;
  const auto entry = mechanismEntry(mechanism, mechanismPoint(mechanism, before.physics), end);
  if (entry) hits.push_back({i, *entry});
 }
 if (hits.empty()) return;

 std::sort(hits.begin(), hits.end(), [&](const Entry& a, const Entry& b) {
  if (a.time != b.time) return a.time < b.time;
  return mechanisms[a.index].id < mechanisms[b.index].id;
 });
 // JavaScript samples the candidate position's surface before applying any of the trigger hits.
 const Surface surface = s.groundContact ? Surface{} : worldSample(world, s, error);
 const auto setVelocity = [&](const V3& velocity) {
  s.velocity = {velocity[0], velocity[2]};
  s.verticalVelocity = velocity[1];
  s.yawRate = 0;
 };
 for (const auto& hit : hits) {
  const auto& mechanism = mechanisms[hit.index];
  ++s.trackMechanismCount;
  if (mechanism.type == MechanismType::directionForce) continue;
  next.lastMechanism = mechanism.type;
  if (mechanism.type == MechanismType::directionBoost) {
   s.boostRemaining = s.smallBoostRemaining = s.startBoostRemaining = 0;
   setVelocity(mechanism.velocity);
   const double normalSpeed = s.verticalVelocity - surface.slopeX * s.velocity.x - surface.slopeZ * s.velocity.z;
   if (normalSpeed > 1e-5 && !s.groundContact) {
    s.grounded = false;
    s.airTime = 0;
   }
   continue;
  }
  ++next.springEntryCount;
  if (mechanism.velocity[0] != 0 || mechanism.velocity[1] != 0 || mechanism.velocity[2] != 0) {
   next.springJump = true;
   setVelocity(mechanism.velocity);
  } else {
   const auto& force = mechanism.force;
   if (!s.grounded && (force[0] != 0 || force[1] != 0 || force[2] != 0)) next.springJump = true;
   s.velocity.x += force[0] / p.mass * dt;
   s.verticalVelocity += force[1] / p.mass * dt;
   s.velocity.z += force[2] / p.mass * dt;
  }
  if (!s.groundContact) {
   s.grounded = false;
   s.airTime = 0;
  }
 }
}

Motion bodyMotion(const State& s) {
 const double sh = std::sin(s.heading), ch = std::cos(s.heading);
 const double sp = std::sin(s.pitch), cp = std::cos(s.pitch);
 const double sr = std::sin(s.roll), cr = std::cos(s.roll);
 const V3 front{{sh * cp, sp, ch * cp}};
 const V3 right{{ch * cr - sh * sp * sr, cp * sr, -sh * cr - ch * sp * sr}};
 const auto velocity = velocityOf(s);
 const double longitudinal = dot(velocity, front), lateral = dot(velocity, right);
 const double speed = webHypot(Arr<double,2>{{longitudinal,lateral}}), worldSpeed = webHypot(velocity);
 const double angle = worldSpeed > 1e-9 ? std::acos(std::min(1.0, std::abs(longitudinal) / worldSpeed)) : 0;
 return {front, right, longitudinal, lateral, speed, worldSpeed, angle};
}

MotionSamples sampleMovement(const Vehicle& previous, const State& next, const Motion& before, double dt) {
 const State& old = previous.physics;
 V3 velocity{{(next.position.x - old.position.x) / dt,
              (yOf(next) - yOf(old)) / dt,
              (next.position.z - old.position.z) / dt}};
 const double magnitudeSquared = dot(velocity, velocity);
 if (!std::isfinite(magnitudeSquared) || magnitudeSquared > 250000) velocity = {};
 const auto tangent = add(scale(before.front, before.longitudinal), before.right, before.lateral);
 return {tangent, webHypot(Arr<double,2>{{dot(velocity,before.front),dot(velocity,before.right)}}) * 3.6,
         previous.motion ? previous.motion->speed : before.speed * 3.6, 3.6 * velocity[1],
         previous.motion ? previous.motion->vertical : 3.6 * old.verticalVelocity, webHypot(velocity)};
}

float stage(const Vehicle& v, const ParamsT<double>& p) {
 if (v.driftStage) return *v.driftStage;
 const auto& s = v.physics;
 return s.phase == PhaseId::trigger ? static_cast<float>(s.driftTime - triggerSeconds(s, p)) : 0;
}

bool isSlipTime(const Vehicle& v, const ParamsT<double>& p) {
 const auto& s = v.physics;
 return s.phase != PhaseId::grip && stage(v, p) >= 0 && !s.forceSlip &&
  s.driftTime > triggerSeconds(s, p) && s.driftTime <= protectedSeconds(s, p);
}

bool keepDrift(const Vehicle& v, const Input& input, const ParamsT<double>& p,
               const Telemetry& k, double angle, double dt, bool previousRatios = false) {
 const auto& s = v.physics;
 const double b = previousRatios ? s.previousSideSlip : k.sideSlip;
 const double ratio = previousRatios ? s.previousVelocityRatio : core::velocityRatio(k);
 if (ratio > driftSustainRatio) return true;
 bool keep = false;
 if (angle > p.exitAngle) {
  keep = input.steer != 0 ? input.steer * b <= 0 && s.yawRate != 0
   : angle >= core::foldedAngle(s.previousSlipAngle) && b * s.yawRate <= 0 && s.yawRate != 0;
 }
 const double trigger = triggerSeconds(s, p), last = s.driftTime - dt;
 const bool lastSlipTime = last >= trigger && last <= protectedSeconds(s, p);
 if ((lastSlipTime && input.drift && !s.previousDrift) || s.ahead || s.driftTime <= trigger || isSlipTime(v, p))
  return keep;
 return (input.steer != 0 && input.drift) || keep;
}

Phase activeDrift(const State& s, const Input& input) {
 return s.forceSlip ? PhaseId::released : input.drift ? PhaseId::held : PhaseId::slip;
}

void landingDrift(Vehicle& v, const Motion& incident, const Input& input, const ParamsT<double>& p) {
 auto& s = v.physics;
 if (!s.grounded || s.ahead || s.returnProtectLatched || !input.drift ||
     input.steer == 0 || incident.speed < p.minDriftSpeed) return;
 const int direction = core::approximatelyZero(incident.lateral) ? 0 : incident.lateral > 0 ? -1 : 1;
 s.phase = PhaseId::trigger;
 s.triggerType = input.steer == direction ? 5 : 4;
 v.driftStage.reset();
 s.driftTime = s.totalDriftTime = s.nitroDriftTime = 0;
 s.driftDirection = s.lastDriftSteer = input.steer;
 s.returnDirection = direction;
 s.forceSlip = s.ahead = false;
 s.previousTrigger = true;
 s.hasTriggerCuttingOper = s.smallBoostQualified = false;
}

void updatePhase(Vehicle& v, const Frame& frame, const ParamsT<double>& p, const Telemetry& k, double angle, double dt) {
 const auto old = v;
 const auto& s = old.physics;
 auto& next = v.physics;
 const Input& input = frame.held;
 const bool pressed = input.drift && !s.previousDrift;
 const int lateral = k.sideSlip < 0 ? 1 : k.sideSlip > 0 ? -1 : 0;
 if (!frame.driftReleaseSteer && s.previousDrift && !input.drift) next.lastReleaseDriftDirection = lateral;
 next.forceSlip = (!input.drift || s.ahead) && k.speed > p.exitDriftSpeed && keepDrift(old, input, p, k, angle, dt, true);
 if (s.phase != PhaseId::grip && stage(old, p) >= 0 && !next.forceSlip && input.drift &&
     input.steer != 0 && s.lastDriftSteer != 0 && input.steer != s.lastDriftSteer) {
  next.hasTriggerCuttingOper = true;
  next.returnSteer = s.lastDriftSteer;
  next.returnDirection = lateral;
 }
 if (!input.drift) next.returnProtectLatched = false;
 const auto begin = [&](int type) {
  next.phase = PhaseId::trigger;
  next.triggerType = type;
  next.driftTime = 0;
  next.driftDirection = input.steer;
  next.returnDirection = lateral;
  v.driftStage.reset();
  if (s.phase == PhaseId::grip) next.nitroDriftTime = next.totalDriftTime = 0;
  else ++next.retriggers;
 };
 const auto end = [&](bool broken) {
  next.phase = PhaseId::grip;
  next.driftDirection = 0;
  next.timeSinceDriftEnd = 0;
  v.driftStage.reset();
  if (broken) next.lastReleaseDriftDirection = lateral;
  next.lastDriftWasBroken = broken;
  if (!broken && s.totalDriftTime > 0.8999999761581421) next.postDriftDragTime = 0;
  next.driftTime = next.totalDriftTime = next.lastDriftSteer = 0;
 };
 if (s.phase == PhaseId::grip) {
  if (input.drift && input.steer != 0 && k.speed >= p.minDriftSpeed && !next.returnProtectLatched && !next.ahead) {
   const bool rapid = s.timeSinceDriftEnd < 0.5 && !s.lastDriftWasBroken;
   begin(rapid ? (input.steer * s.lastReleaseDriftDirection < 0 ? 4 : 3) : 1);
  }
 } else {
  const bool mature = s.driftTime > protectedSeconds(s, p);
  const bool keep = keepDrift(v, input, p, k, angle, dt);
  if (!mature && pressed && input.steer != 0 && input.steer == s.lastDriftSteer) next.ahead = true;
  if (mature) {
   if (k.speed < p.exitDriftSpeed) {
    end(false);
    next.returnSteer = next.returnDirection = 0;
   } else if (!next.forceSlip && input.drift && input.steer == 0 && !keep) end(true);
   else if (!next.forceSlip && !(keep && input.drift)) end(false);
   else if (!next.forceSlip && p.driftReturnProtect && (next.returnProtectLatched ||
             (next.hasTriggerCuttingOper && angle < pi / 6))) {
    next.returnProtectLatched = true;
    end(true);
   } else if (!next.forceSlip && pressed && input.steer != 0 && input.steer == s.lastDriftSteer) begin(2);
  }
 }
 if (next.phase != PhaseId::grip) next.phase = stage(v, p) < 0 ? Phase(PhaseId::trigger) : activeDrift(next, input);
 const bool isTrigger = next.phase != PhaseId::grip && next.driftTime <= triggerSeconds(next, p);
 if (next.ahead && !isTrigger && !isSlipTime(v, p) && (!input.drift || input.steer == 0)) next.ahead = false;
 if (next.phase != PhaseId::grip && !next.forceSlip && input.drift && input.steer != 0) next.lastDriftSteer = input.steer;
 if (s.previousTrigger && next.phase != PhaseId::trigger) next.hasTriggerCuttingOper = false;
 next.previousTrigger = next.phase == PhaseId::trigger;
}

// Equipment revisions are part of the replay. Commands are rising edges,
// processed in recorded order before the continuous throttle/brake input.
void requestExceed(Vehicle& v, const ProfileValues& p, BoostCommand command, bool brake) {
 auto& e = v.exceed;
 const bool kart = command == BoostCommand::kartExceed;
 const int version = kart ? p.kartExceed : p.petExceed;
 if (!version || !v.physics.grounded || v.springJump || e.active() || (brake && version != 1)) return;
 if (kart) {
  const double charge = e.kartExceedGauge.value_or(0);
  if (version == 3) {
   if (charge <= 0 || e.kartExceedCooldown.value_or(0) > 0) return;
   e.kartExceedReleaseCharge = charge;
   e.kartExceedRemaining = charge;
   e.kartExceedCooldown = .7;
  } else {
   if (charge < .5) return;
   if (version == 2) e.kartExceedFull = charge >= 1;
   e.kartExceedRemaining = version == 2 ? (charge >= 1 ? 1. : .6) : (charge >= 1 ? 1.6 : .8);
  }
  e.kartExceedGauge = 0.;
 } else {
  if (e.petExceedStock.value_or(0) <= 0 || e.petExceedLock.value_or(0) > 0 || e.petExceedCooldown.value_or(0) > 0) return;
  e.petExceedStock = *e.petExceedStock - 1.;
  e.petExceedRemaining = version == 2 ? .5 : .8;
  if (version == 2) e.petExceedCooldown = 1.5;
 }
}

double exceedBonus(const ExceedState& e, const ProfileValues& p) {
 if (e.kartExceedRemaining.value_or(0) > 0) {
  if (p.kartExceed == 3) return .3 * e.kartExceedReleaseCharge.value_or(0);
  if (p.kartExceed == 2) return e.kartExceedFull.value_or(false) ? .3 : .15;
  return .35;
 }
 return e.petExceedRemaining.value_or(0) > 0 ? (p.petExceed == 2 ? .15 : .35) : 0.;
}

void advanceExceed(const Vehicle& before, Vehicle& after, const ProfileValues& p,
                   const Input& input, double speed, double minDriftSpeed, double dt) {
 auto& e = after.exceed;
 if (p.kartExceed && before.physics.grounded && after.physics.grounded && after.physics.phase != PhaseId::grip) {
  const bool legacy = p.kartExceed == 1;
  if (!legacy || (input.throttle && !input.brake && speed >= minDriftSpeed && !e.kartExceedRemaining.value_or(0)))
   e.kartExceedGauge = std::min(1., e.kartExceedGauge.value_or(0) + speed * dt / (legacy ? 280. : 1100.));
 }
 for (auto* timer : {&e.petExceedLock,&e.petExceedCooldown,&e.kartExceedCooldown,&e.kartExceedRemaining,&e.petExceedRemaining}) {
  if (!*timer) continue;
  const double left = **timer - dt;
  *timer = left > dt * 1e-9 ? left : 0.;
 }
}

Telemetry forces(const Vehicle& v, Input input, const ParamsT<double>& p,
                 const ProfileValues& profile, const State& resistance, const Motion& pipeline, bool analytic) {
 const auto& s = v.physics;
 if (profile.revision != Revision::frozen && v.springJump) input.throttle = input.brake = false;
 Telemetry t;
 t.speed = pipeline.speed;
 t.longitudinalSpeed = pipeline.longitudinal;
 t.sideSlip = core::approximatelyZero(t.speed) ? 0 : pipeline.lateral / t.speed;
 t.slipAngle = t.speed > 1e-9 ? std::atan2(pipeline.lateral, t.longitudinalSpeed) : 0;
 if (!s.grounded) {
  t.driveForce = (input.throttle || input.brake) ? p.airDriveForce * (input.brake ? -1 : 1) : 0;
  const double horizontal = t.driveForce * std::cos(s.pitch);
  t.totalForce = {horizontal * std::sin(s.heading) - p.airDrag * s.velocity.x,
                  horizontal * std::cos(s.heading) - p.airDrag * s.velocity.z};
  t.acceleration = {t.totalForce.x / p.mass, t.totalForce.z / p.mass};
  t.verticalAcceleration = (t.driveForce * std::sin(s.pitch) - p.airDrag * s.verticalVelocity - p.mass * 49 * p.airGravityFactor) / p.mass;
  t.dragForce = p.airDrag * t.speed;
  t.yawTorque = -p.airYawDamping * s.yawRate;
  t.yawDamping = p.airYawDamping;
  return t;
 }

 const bool drifting = s.phase != PhaseId::grip, released = s.phase == PhaseId::released;
 const double kmh = v.motion ? v.motion->speed : t.speed * 3.6, angle = pipeline.angle * 180 / pi;
 const auto returning = core::driftReturn(s, input, t.slipAngle, Opt<double>::some(angle));
 t.driftReturning = returning.driftReturning;
 t.returnAngleDegrees = returning.returnAngleDegrees;
 const auto curve = [&](int id, double x) { return curveAt(p, id, x); };
 double base;
 if (released) {
  base = p.releasedDriveForce * (1 + curve(forceDriftForwardForceBySpeedCurve, kmh)) * (1 + curve(forceDriftForceFactorCurve, angle))
   + curve(forceDriftForceFactorCurveAdd, angle) * curve(forceDriftForceFactorBySpeedCurveAdd, kmh);
 } else if (drifting) {
  base = p.driftDriveForce * (1 + curve(driftForceFactorCurve, angle));
  if (s.phase == PhaseId::trigger) {
   if (s.triggerType == 2) base *= 1 + scalarAt(p, scalar::profile_newDrift_1_TriggerForceFactor) * (1 + curve(newDrift_1_TriggerForceFactorFixCurve, angle));
   else if (s.triggerType == 3) base *= 1 + scalarAt(p, scalar::profile_newDrift_2_TriggerForceFactor);
   else if (s.triggerType == 4) base *= 1 + scalarAt(p, scalar::profile_newDrift_2_Reverse_TriggerForceFactor);
   else if (s.triggerType == 5) base *= 1 + scalarAt(p, scalar::profile_airTrigger_TriggerForceFactor);
  }
 } else base = p.driveForce * (1 + curve(forwardForceCurve, kmh));
 const double pet = s.startBoostRemaining > 0 && s.boostRemaining <= 0 ? profile.petStartPower : 0;
 t.driveForce = input.brake ? (drifting ? 0 : -base * core::tractionBoost(s, p))
                           : (input.throttle ? base * (core::tractionBoost(s, p) + exceedBonus(v.exceed, profile)) + pet : 0);

 const bool resistanceReleased = resistance.phase == PhaseId::released;
 const auto returnResistance = core::driftReturn(resistance, input, t.slipAngle, Opt<double>::some(angle));
 double groundDrag = resistanceReleased ? p.driftQuadraticDrag : p.quadraticDrag * (drifting ? p.heldDragMultiplier : 1);
 if (resistance.phase == PhaseId::trigger) {
  double factor = curve(driftGroundResistFactorCurve, angle);
  if (s.triggerType == 3 || s.triggerType == 4 || s.triggerType == 5) factor *= 1 + curve(driftGroundResistFactorFixTrig2Curve, angle);
  groundDrag = (s.triggerType == 4 ? .30000001192092896 : s.triggerType == 5 ? .5 : .4000000059604645) * (1 + factor);
 } else if (resistance.phase == PhaseId::held || resistance.phase == PhaseId::slip) {
  const double multiplier = 1 + curve(driftGroundResistFactorCurve, angle);
  if (s.driftTime < protectedSeconds(s, p))
   groundDrag = p.quadraticDrag * (input.drift && !s.ahead ? .800000011920929 : .6000000238418579) * multiplier;
  else if (returnResistance.driftReturning && returnResistance.returnAngleDegrees > 0)
   groundDrag = p.quadraticDrag * .550000011920929 * multiplier;
 } else if (s.phase == PhaseId::grip && s.postDriftDragTime <= .5) {
  groundDrag *= curve(normalStateGroundResistFactorCurve, s.postDriftDragTime)
   * (1 + curve(normalStateGroundResistFactorFixCurve, angle));
 }
 const double sine = std::sin(std::min(std::abs(t.slipAngle), pi / 2));
 const double angleDrag = drifting ? p.driftAngleDrag * (sine * sine) : 0;
 const double steerDrag = resistanceReleased && input.steer * t.sideSlip > 0 ? p.counterSteerDrag : 0;
 const double speedDrag = resistanceReleased ? curve(forceDriftGroundResistByFactorCurve, kmh) : 0;
 const auto velocity = velocityOf(s);
 const double worldSpeed = webHypot(velocity);
 const double drag = p.linearDrag + groundDrag * (1 + angleDrag + speedDrag + steerDrag) * worldSpeed;
 t.dragForce = drag * worldSpeed;
 const auto wheels = core::wheelForces(s, input, p, t, returning, resistance.phase, Opt<double>::some(kmh), Opt<double>::some(angle), profile.cornerDrawFactor);
 t.frontForce = wheels.frontForce;
 t.rearForce = wheels.rearForce;
 t.yawDamping = wheels.yawDamping;
 t.wheelScale = wheels.wheelScale;
 t.yawTorque = 0.5 * (t.frontForce - t.rearForce) - t.yawDamping * s.yawRate;
 const auto traction = s.groundContact ? cross(pipeline.right, s.groundContact->normal) : pipeline.front;
 V3 f;
 for (int axis = 0; axis < 3; ++axis) {
  f[axis] = traction[axis] * t.driveForce - pipeline.front[axis] * wheels.tireDragForce
   + pipeline.right[axis] * wheels.lateralForce - velocity[axis] * drag;
 }
 const bool suppress = input.brake && dot(velocity, velocity) <= scalarAt(p, scalar::contact_brakeNoGravitySpeed);
 if (!suppress) f[1] -= p.mass * 49 * .800000011920929;
 if (analytic) f = projectToSurface(f, sampleTerrain(s.position, p.terrainMode));
 t.totalForce = {f[0], f[2]};
 t.acceleration = {f[0] / p.mass, f[2] / p.mass};
 t.verticalAcceleration = f[1] / p.mass;
 return t;
}

// Match the browser's quadrant reduction. A one-ULP yaw difference near
// +/-pi/2 can move a nearly parallel pair across the slerp cutoff.
double eulerAtan2(double y, double x) {
 if (x == 0 || y == 0) return std::atan2(y, x);
 const double angle = std::atan(std::abs(y / x));
 constexpr double piLow = 1.2246467991473532e-16;
 return std::copysign(x > 0 ? angle : pi - (angle - piLow), y);
}

void align(State& s, double yaw, double dt, bool browserAngles) {
 if (!s.groundContact) {
  s.heading += yaw;
  return;
 }
 const auto targetUp = s.groundContact->targetUp;
 if (s.pitch == 0 && s.roll == 0 && targetUp[0] == 0 && targetUp[1] > 0 && targetUp[2] == 0) {
  s.heading += yaw;
  s.targetPitch = 0;
  return;
 }
 const auto axes = core::bodyAxes(s,true,browserAngles);
 const auto normalize = [](V3 v) {
  const double length = std::sqrt(dot(v,v));
  return scale(v,length == 0 ? 1 : 1 / length);
 };
 const auto up = normalize(targetUp);
 const auto front = normalize(cross(axes.right, up));
 const auto right = normalize(cross(up, front));
 const auto a = slerp(axes.q, basisQuaternion(right, up, front), 10 * dt, browserAngles);
 const double sy = std::sin(yaw / 2), cy = std::cos(yaw / 2);
 const QT<double> q{{a[0] * cy - a[2] * sy, a[1] * cy + a[3] * sy, a[0] * sy + a[2] * cy, a[3] * cy - a[1] * sy}};
 const double x2 = 2 * q[0], y2 = 2 * q[1], z2 = 2 * q[2];
 const double xx = q[0] * x2, xy = q[0] * y2, xz = q[0] * z2;
 const double yy = q[1] * y2, yz = q[1] * z2, zz = q[2] * z2;
 const double wx = q[3] * x2, wy = q[3] * y2, wz = q[3] * z2;
 const double m23 = yz - wx;
 const bool regular = std::abs(m23) < .9999999;
 const auto angle = browserAngles ? eulerAtan2 : static_cast<double(*)(double,double)>(std::atan2);
 const double heading = regular ? angle(xz + wy, 1 - (xx + yy)) : angle(-(xz - wy), 1 - (yy + zz));
 s.heading += std::atan2(std::sin(heading - s.heading), std::cos(heading - s.heading));
 s.pitch = std::asin(clamp(m23));
 s.roll = regular ? angle(xy + wz, 1 - (xx + zz)) : 0;
 s.hasRoll = true;
 s.targetPitch = std::asin(clamp(front[1]));
}

void updateWallRotation(Vehicle& v, const Opt<V3>& normal, const BodyAxes& axes, bool driftPressed,
                        bool smartAssist, const ProfileValues& profile, double dt) {
 if (normal) {
  const double x = (*normal)[0], z = (*normal)[2];
  const double angle = std::acos(clamp(x * axes.front[0] + z * axes.front[2])) * 57.295780181884766;
  const bool drift = (v.physics.grounded && v.physics.phase != PhaseId::grip) || driftPressed;
  const double side = x * axes.right[0] + z * axes.right[2];
  const double sign = side > 0 ? 1 : side < 0 ? -1 : 0;
  const auto& curve = smartAssist ? (drift ? profile.smartDriftTorque : profile.smartGripTorque)
                                  : (drift ? profile.driftTorque : profile.gripTorque);
  const double duration = smartAssist ? (drift ? profile.smartDriftDuration : profile.smartGripDuration)
                                      : (drift ? profile.driftDuration : profile.gripDuration);
  const double torque = sampleCurve(curve, angle)
   * sampleCurve(profile.carTorque, v.motion ? v.motion->worldSpeed : 0) * sign;
  v.wallRotation = WallRotation{torque, duration, x, z};
 }
 if (v.wallRotation) {
  auto& r = *v.wallRotation;
  r.remaining -= dt;
  if (r.remaining < 0 || r.normalX * axes.front[0] + r.normalZ * axes.front[2] >= profile.rotationEnd)
   v.wallRotation.reset();
 }
}

void cutBoosts(Vehicle& v) {
 auto& s = v.physics;
 if (v.exceed.kartExceedRemaining) v.exceed.kartExceedRemaining = 0.;
 if (v.exceed.petExceedRemaining) v.exceed.petExceedRemaining = 0.;
 s.boostRemaining = s.smallBoostRemaining = s.startBoostRemaining = 0;
 s.smallBoostNitroQueued = false;
}

}  // namespace

ProfileValues::ProfileValues(const Parameters& p, Revision version)
 : petStartPower(p.petStartPower),
   cornerDrawFactor(p.scalar("cornerDrawFactor", 0)),
   steerHighAngle(p.scalar("noramlStatesSteerFactorByTimeCurve2Angle", 52)), revision(version),
   carTorque(p.wall.keys("carColTorque")), gripTorque(p.wall.keys("kartWallColTorqueByAngle")),
   driftTorque(p.wall.keys("driftKartWallColTorqueByAngle")), rotationEnd(p.wall.scalar("carColRotMax", 0)),
   gripDuration(p.wall.scalar("kartWallColRotTime", .5)), driftDuration(p.wall.scalar("driftKartWallColRotTime", .5)),
   smartGripTorque(p.wall.keys("smartKartWallColTorqueByAngle")), smartDriftTorque(p.wall.keys("smartDriftKartWallColTorqueByAngle")),
   smartGripDuration(p.wall.scalar("smartKartWallColRotTime", .5)), smartDriftDuration(p.wall.scalar("smartDriftKartWallColRotTime", .5)) {
 if (!core::integral(p.kartExceed,0.,3.) || !core::integral(p.petExceed,0.,2.) ||
     !std::isfinite(petStartPower) || petStartPower < 0) throw std::invalid_argument("Invalid kart or pet equipment");
 kartExceed = int(p.kartExceed);
 petExceed = int(p.petExceed);
 if (revision != Revision::current && revision != Revision::frozen && (carTorque.empty() || gripTorque.empty() || driftTorque.empty()))
  throw std::invalid_argument("Expected native wall rotation curves");
}

double frontAngle(const State& s) {
 return bodyMotion(s).angle;
}

Result step(const Vehicle& before, const Frame& frame, const ParamsT<double>& p, const ProfileValues& profile, const World* world, double dt) {
 if (!std::isfinite(dt) || dt <= 0 || dt > 1./30) throw std::invalid_argument("Invalid physics timestep");
 if (frame.held.steer < -1 || frame.held.steer > 1) throw std::invalid_argument("Invalid steer");
 validateState(before.physics);
 if (frame.commandCount < 0 || frame.commandCount > static_cast<int>(frame.commands.size())) throw std::invalid_argument("Invalid boost command count");
 // Archived training tapes include the rounding behaviour of their original solver.
 const bool browserAngles = profile.revision == Revision::current;
 const auto geometry = world ? world->view() : WorldView<double>{};
 const auto incident = bodyMotion(before.physics);
 Err error;
 Vehicle prepared = before;
 auto& old = prepared.physics;
 if (world) old = worldPrepare(geometry, old, p, dt, error,true,browserAngles);
 if (error) throw std::invalid_argument(errorMessage(error.code));
 if (world && !before.physics.grounded) landingDrift(prepared, incident, frame.held, p);
 const Input& input = frame.held;
 for (int i = 0; i < frame.commandCount; ++i) {
  switch (frame.commands[i]) {
   case BoostCommand::brake: cutBoosts(prepared); break;
   case BoostCommand::nitro:
    old = core::requestNitro(old, true, p);
    if (old.boostRemaining > 0) old.startBoostRemaining = 0;
    break;
   case BoostCommand::kartExceed:
   case BoostCommand::petExceed:
    requestExceed(prepared, profile, frame.commands[i], input.brake);
    break;
   case BoostCommand::smallBoost:
    if (old.smallBoostReadyRemaining > 0) core::triggerSmallBoost(old, p);
    break;
  }
 }
 if (input.brake) cutBoosts(prepared);
 const bool nitroRequested = input.boost && !input.brake;
 const auto initial = forces(prepared, input, p, profile, old, incident, !world);
 Vehicle next = prepared;
 auto& s = next.physics;
 s = core::requestNitro(old, nitroRequested, p);
 const bool steerChanged = input.steer != old.previousSteer;
 const int previousSetter = frame.lastRealSteer.value_or(steerChanged ? (input.steer == 0 ? int(old.previousSteer) : 0) : before.lastSetterSteer);
 next.lastSetterSteer = previousSetter;
 if (previousSetter != input.steer)
  s.steerCurveHighAngle = static_cast<float>(core::foldedAngle(old.previousSlipAngle) * 180 / pi) >= profile.steerHighAngle;
 if (frame.driftReleaseSteer)
  s.lastReleaseDriftDirection = before.physics.previousSideSlip < 0 ? 1 : before.physics.previousSideSlip > 0 ? -1 : 0;
 if (s.boostRemaining > 0) s.startBoostRemaining = 0;
 if (old.grounded) updatePhase(next, frame, p, initial, incident.angle, dt);
 const bool wallYaw = profile.revision != Revision::frozen;
 if (wallYaw && s.grounded && next.springJump) {
  const V3 up = s.groundContact ? s.groundContact->normal : V3{{0,1,0}};
  if (!before.physics.grounded || dot(velocityOf(s),up) <= 0) next.springJump = false;
 }
 core::updateSmallBoost(old, s, input, p, initial, dt, frame.driftReleaseSteer, frame.lastRealSteer, frame.commandsSampled || frame.commandCount != 0);
 const bool autoBlocked = s.boostRemaining > 0 || s.smallBoostRemaining > 0 || s.startBoostRemaining > 0 || next.exceed.active();

 State resistance = s;
 if (s.grounded && s.phase == PhaseId::trigger) {
  next.driftStage = stage(next, p) + static_cast<float>(dt);
  if (*next.driftStage >= 0) resistance.phase = activeDrift(s, input);
 }
 const auto acceleration = forces(next, input, p, profile, resistance, incident, !world);
 s.phase = resistance.phase;
 const auto trackForce = directionForce(old, profile.mechanisms);
 auto vx = old.velocity.x + (acceleration.acceleration.x + trackForce[0] / p.mass) * dt;
 auto vz = old.velocity.z + (acceleration.acceleration.z + trackForce[2] / p.mass) * dt;
 const double candidate = webHypot(Arr<double,2>{{vx,vz}});
 const double limit = s.phase != PhaseId::grip ? p.driftMaxSpeed : s.boostRemaining > 0 ? p.boostMaxSpeed : p.maxSpeed;
 const double growthLimit = std::max(webHypot(Arr<double,2>{{old.velocity.x,old.velocity.z}}), limit);
 if (old.grounded && candidate > growthLimit && candidate > 0) {
  vx *= growthLimit / candidate;
  vz *= growthLimit / candidate;
 }
 s.yawRate = core::integrateYaw(old.yawRate, 0.5 * (acceleration.frontForce - acceleration.rearForce), acceleration.yawDamping, p.mass, dt);
 s.velocity = {vx, vz};
 s.verticalVelocity = old.verticalVelocity + (acceleration.verticalAcceleration + trackForce[1] / p.mass) * dt;
 s.position = {old.position.x + vx * dt, old.position.z + vz * dt};
 double impact = 0;
 if (world) {
 applyMechanisms(prepared, next, profile.mechanisms, p, geometry, error, dt);
 if (error) throw std::runtime_error("Web50 mechanism surface query failed");
 const double torque = wallYaw && next.wallRotation ? next.wallRotation->torque : 0;
 align(s, (s.yawRate + torque * dt / 6) * dt, dt, browserAngles);
 s.position = {old.position.x + s.velocity.x * dt, old.position.z + s.velocity.z * dt};
 Opt<V3> normal;
 s = worldConstrain(geometry, old, s, (s.verticalVelocity - old.verticalVelocity) / dt, dt, p, input.drift, true, error, &impact, wallYaw ? &normal : nullptr,true,browserAngles);
 if (wallYaw) updateWallRotation(next, normal, core::bodyAxes(old,true,browserAngles), input.drift,
                                 profile.revision >= Revision::wallGauge && world->smartAssist, profile, dt);
 if (error) throw std::invalid_argument(errorMessage(error.code));
 } else {
  s.heading = old.heading + s.yawRate * dt;
  core::advanceContact(old, s, p.terrainMode, acceleration.verticalAcceleration, dt, p, input.drift);
  if (!s.grounded && old.pitch > 0) s.targetPitch -= p.airPitchSpeed * dt;
  s.pitch = old.pitch + (s.targetPitch - old.pitch) * std::min(1., 10 * dt);
  if (!before.physics.grounded) landingDrift(next, incident, input, p);
 }

 s.previousSlipAngle = incident.angle;
 s.steerTime = steerChanged ? 0 : old.steerTime + dt;
 s.previousSteer = input.steer;
 s.previousSideSlip = initial.sideSlip;
 s.previousVelocityRatio = core::velocityRatio(initial);
 s.timeSinceDriftEnd += dt;
 s.postDriftDragTime += dt;
 const auto remaining = [dt](double value) { return value - dt > dt * 1e-9 ? value - dt : 0; };
 s.boostRemaining = remaining(s.boostRemaining);
 s.startBoostRemaining = remaining(s.startBoostRemaining);
 s.smallBoostRemaining = remaining(s.smallBoostRemaining);
 s.previousDrift = input.drift;
 s.previousBoost = input.boost;
 ++s.tick;
 s = core::requestNitro(s, nitroRequested, p);
 const NitroMotion<double> gather{incident.lateral, incident.longitudinal, incident.angle * 180 / pi,
  next.motion ? next.motion->speed : incident.speed * 3.6,
  webHypot(V3{{before.physics.velocity.x,before.physics.velocity.z,before.physics.verticalVelocity}})};
 const bool grounded = s.grounded;
 s.grounded = old.grounded && grounded;
 core::collectNitro(s, p, dt, !autoBlocked, &gather);
 s.grounded = grounded;
 s = core::requestNitro(s, nitroRequested, p);
 if (s.boostRemaining > 0) s.startBoostRemaining = 0;
 if (!input.brake) core::finishNitroSmallBoost(s, p);
 advanceExceed(before, next, profile, input, initial.speed, p.minDriftSpeed, dt);
 if (old.grounded && s.grounded) {
  s.driftTime = s.phase == PhaseId::grip ? 0 : s.driftTime + dt;
  s.totalDriftTime = s.phase == PhaseId::grip ? 0 : s.totalDriftTime + dt;
 }
 if (dt >= double(.0001f)) next.motion = sampleMovement(before, s, incident, dt);
 validateState(s);
 const auto motion = bodyMotion(s);
 auto telemetry = forces(next, input, p, profile, s, motion, !world);
 if (auto code = core::telemetryError(telemetry)) throw std::invalid_argument(errorMessage(code));
 return {next, telemetry, motion.angle, impact};
}

}  // namespace driftkernel::race

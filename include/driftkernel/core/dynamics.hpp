#pragma once
// Curves, analytic terrain, drift transitions, wheel forces and yaw (formerly src/kernel.cpp + src/dynamics.cpp).
// Arithmetic expressions are kept textually identical to the double reference: FP contraction is decided per
// source expression, so rewriting an expression could change the double judge's bits.
#include "driftkernel/core/types.hpp"

namespace driftkernel {
namespace core {

template <class T> struct Same { using type = T; };
template <class T> using NoDeduce = typename Same<T>::type;

constexpr double piValue = 3.141592653589793238462643383279502884;
constexpr double driftSustainRatioValue = 1.350000023841858;

template <class R> DK_HD R sampleCurveKeys(const CurveKeyT<R>* keys, int count, R input) {
 if (count == 0) return 0;
 if (input <= keys[0].time) return keys[0].value;
 if (input >= keys[count - 1].time) return keys[count - 1].value;
 for (int n = 1; n < count; ++n) {
  const auto& right = keys[n]; if (input > right.time) continue;
  const auto& left = keys[n - 1]; const R width = right.time - left.time; if (width <= 0) return right.value;
  const R t = (input - left.time) / width, t2 = t * t, t3 = t2 * t;
  return (2*t3-3*t2+1)*left.value+(t3-2*t2+t)*width*left.outSlope+(-2*t3+3*t2)*right.value+(t3-t2)*width*right.inSlope;
 }
 return keys[count - 1].value;
}
template <class R> DK_HD R curveAt(const ParamsT<R>& p, int id, R x) {
 const CurveRef r = p.curves[id];
 return sampleCurveKeys(p.keys + r.offset, r.count, x);
}
template <class R> DK_HD R scalarAt(const ParamsT<R>& p, int id) { return p.scalars[id]; }

template <class R> DK_HD R foldedAngle(R angle) {
 const R cosine = m::abs(m::cos(angle));
 return m::acos(m::isnan(cosine) ? cosine : m::min(R(1), cosine));
}
template <class R> DK_HD bool approximatelyZero(R value) { return m::abs(value) < R(9.4039548065783e-38); }
template <class R> DK_HD Time triggerSeconds(const StateT<R>& state, const ParamsT<R>& p) {
 return state.triggerType == 2 || state.triggerType == 4 ? Time(0.17000000178813934) : p.time.triggerDuration;
}
template <class R> DK_HD Time protectedSeconds(const StateT<R>& state, const ParamsT<R>& p) {
 return triggerSeconds(state, p) + p.time.minDriftDuration;
}
template <class R> DK_HD R velocityRatio(const TelemetryT<R>& k) {
 return approximatelyZero(k.longitudinalSpeed) ? R(0) : m::abs(k.sideSlip * k.speed / k.longitudinalSpeed);
}

template <class R> DK_HD SurfaceT<R> sampleTerrain(Vec2T<R> position, R mode) {
 const bool onRamp = mode == 1 && m::abs(position.x) <= 10 && position.z >= 60 && position.z < 90;
 return {onRamp ? (position.z - 60) * R(.2) : R(0), R(0), onRamp ? R(.2) : R(0), false};
}
template <class R> DK_HD V3T<R> projectToSurface(V3T<R> v, const SurfaceT<R>& s) {
 const R d = (-s.slopeX*v[0]+v[1]-s.slopeZ*v[2])/(1+s.slopeX*s.slopeX+s.slopeZ*s.slopeZ);
 return {{v[0]+s.slopeX*d, v[1]-d, v[2]+s.slopeZ*d}};
}

template <class R> DK_HD bool keepDrift(const StateT<R>& s, const Input& input, const ParamsT<R>& p, const TelemetryT<R>& k,
                                        Time dt, bool previousRatios = false) {
 const R b = previousRatios ? s.previousSideSlip : k.sideSlip;
 const R ratio = previousRatios ? s.previousVelocityRatio : velocityRatio(k);
 if (ratio > R(driftSustainRatioValue)) return true;
 const R angle = foldedAngle(k.slipAngle);
 bool keep = false;
 if (angle > p.exitAngle) keep = input.steer != 0
   ? input.steer*b <= 0 && s.yawRate != 0
   : angle >= foldedAngle(s.previousSlipAngle) && b*s.yawRate <= 0 && s.yawRate != 0;
 const Time trigger = triggerSeconds(s, p), protectedEnd = protectedSeconds(s, p);
 const bool lastSlipTime = s.driftTime-dt >= trigger && s.driftTime-dt <= protectedEnd;
 const bool slipTime = !s.forceSlip && s.driftTime >= trigger && s.driftTime <= protectedEnd;
 if ((lastSlipTime && input.drift && !s.previousDrift) || s.ahead || s.driftTime <= trigger || slipTime) return keep;
 if (input.steer != 0 && input.drift) keep = true;
 return keep;
}

template <class R> DK_HD StateT<R> updateDriftPhase(const StateT<R>& state, const Input& input, const ParamsT<R>& p,
                                                   const TelemetryT<R>& k, Time dt) {
 StateT<R> s = state;
 const bool pressed = input.drift && !state.previousDrift;
 const R lateralDirection = k.sideSlip < 0 ? R(1) : k.sideSlip > 0 ? R(-1) : R(0);
 if (state.previousDrift && !input.drift) s.lastReleaseDriftDirection = lateralDirection;
 s.forceSlip = (!input.drift || state.ahead) && k.speed > p.exitDriftSpeed
   && keepDrift(state, input, p, k, dt, true);
 if (state.phase != PhaseId::grip && state.driftTime >= triggerSeconds(state, p) && !s.forceSlip
     && input.drift && input.steer != 0 && state.lastDriftSteer != 0 && input.steer != state.lastDriftSteer) {
  s.hasTriggerCuttingOper = true;
  s.returnSteer = state.lastDriftSteer;
  s.returnDirection = lateralDirection;
 }
 if (!input.drift) s.returnProtectLatched = false;
 const auto begin = [&](R type) {
  s.phase = PhaseId::trigger; s.triggerType = type; s.driftTime = 0; s.driftDirection = input.steer;
  s.returnDirection = lateralDirection;
  if (state.phase == PhaseId::grip) { s.nitroDriftTime = 0; s.totalDriftTime = 0; }
  else s.retriggers++;
 };
 const auto end = [&](bool broken) {
  s.phase = PhaseId::grip; s.driftDirection = 0; s.timeSinceDriftEnd = 0;
  if (broken) s.lastReleaseDriftDirection = lateralDirection;
  s.lastDriftWasBroken = broken;
  if (!broken && state.totalDriftTime > Time(0.8999999761581421)) s.postDriftDragTime = 0;
  s.driftTime = 0; s.totalDriftTime = 0; s.lastDriftSteer = 0;
 };
 if (state.phase == PhaseId::grip) {
  if (input.drift && input.steer != 0 && k.speed >= p.minDriftSpeed && !s.returnProtectLatched && !s.ahead) {
   const bool rapid = state.timeSinceDriftEnd < Time(.5) && !state.lastDriftWasBroken;
   begin(rapid ? (input.steer*state.lastReleaseDriftDirection < 0 ? R(4) : R(3)) : R(1));
  }
 } else {
  const bool mature = state.driftTime > protectedSeconds(state, p);
  const bool forceSlip = s.forceSlip;
  const bool keep = keepDrift(s, input, p, k, dt);
  if (state.driftTime < triggerSeconds(state, p)) s.phase = PhaseId::trigger;
  else s.phase = forceSlip ? PhaseId::released : input.drift ? PhaseId::held : PhaseId::slip;
  if (!mature && pressed && input.steer != 0 && input.steer == state.lastDriftSteer) s.ahead = true;
  if (mature) {
   if (k.speed < p.exitDriftSpeed) { end(false); s.returnSteer = 0; s.returnDirection = 0; }
   else if (!forceSlip && input.drift && input.steer == 0 && !keep) end(true);
   else if (!forceSlip && !(keep && input.drift)) end(false);
   else if (!forceSlip && p.driftReturnProtect && (s.returnProtectLatched
     || (s.hasTriggerCuttingOper && foldedAngle(k.slipAngle) < R(piValue)/6))) {
    s.returnProtectLatched = true; end(true);
   }
   else if (!forceSlip && pressed && input.steer != 0 && input.steer == state.lastDriftSteer) begin(2);
  }
 }
 const bool isTrigger = s.phase != PhaseId::grip && s.driftTime <= triggerSeconds(s, p);
 const bool isSlip = s.phase != PhaseId::grip && !s.forceSlip && s.driftTime >= triggerSeconds(s, p) && s.driftTime <= protectedSeconds(s, p);
 if (s.ahead && !isTrigger && !isSlip && (!input.drift || input.steer == 0)) s.ahead = false;
 if (s.phase != PhaseId::grip && !s.forceSlip && input.drift && input.steer != 0) s.lastDriftSteer = input.steer;
 if (state.previousTrigger && s.phase != PhaseId::trigger) s.hasTriggerCuttingOper = false;
 s.previousTrigger = s.phase == PhaseId::trigger;
 return s;
}

template <class R> DK_HD ReturnInfoT<R> driftReturn(const StateT<R>& state, const Input& input, R slipAngle, Opt<R> frontAngle = {}) {
 const R angle = frontAngle.value_or(foldedAngle(slipAngle)*180/R(piValue));
 bool active = false;
 R signedAngle = angle;
 if (state.phase == PhaseId::held && input.drift && input.steer != 0) {
  if (slipAngle < 0) {
   if (input.steer == -1) active = state.returnSteer > 0;
   else if (state.returnDirection == -1 && state.returnSteer < 0) { active = true; signedAngle = -angle; }
  } else {
   if (input.steer == 1) active = state.returnSteer < 0;
   else if (state.returnDirection == 1 && state.returnSteer > 0) { active = true; signedAngle = -angle; }
  }
 }
 return {active, active ? signedAngle : R(0)};
}

template <class R> DK_HD WheelForcesT<R> wheelForces(const StateT<R>& state, const Input& input, const ParamsT<R>& p,
                                                     const TelemetryT<R>& k, ReturnInfoT<R> returning, Phase resistancePhase,
                                                     Opt<R> sampledSpeed = {}, Opt<R> frontAngle = {}, R cornerDrawFactor = 0) {
 using namespace curve;
 const auto curve = [&](int id, R x) { return curveAt(p, id, x); };
 const R speedKmh = sampledSpeed.value_or(k.speed*R(3.6));
 const R angle = frontAngle.value_or(foldedAngle(k.slipAngle)*180/R(piValue));
 const R b = k.sideSlip;
 const bool sameDirection = input.steer*b < 0;
 const bool backward = input.brake && k.longitudinalSpeed <= 0;
 const R direction = backward ? R(-1) : R(1);
 const R rawDelta = input.steer*p.maxSteer;
 const R attenuatedDelta = rawDelta*m::exp(-m::abs(k.longitudinalSpeed/p.steerFalloff));
 const R frontGrip = p.mass*R(9.8)*p.frontGrip;
 const R rearGrip = p.mass*R(9.8)*p.rearGrip;
 R frontForce = 0, rearForce = 0, wheelScale = 1;
 bool translate = false;
 if (k.speed <= 5) {
  const R lowSlip = b*k.speed/5;
  const R delta = k.speed < R(.5) ? R(0) : direction*attenuatedDelta;
  frontForce = frontGrip*(delta-lowSlip);
  rearForce = -rearGrip*lowSlip;
  translate = true;
 } else if (state.phase == PhaseId::grip) {
  R angleCoef = 0;
  if (!input.brake && k.longitudinalSpeed > 0) {
   angleCoef = curve(angle < foldedAngle(state.previousSlipAngle)*180/R(piValue)
     ? normalStatesRecoverSteerCoefBySpeedCurve : normalStatesSteerCoefBySpeedCurve, speedKmh);
  }
  frontForce = frontGrip*(direction*attenuatedDelta*(1+angleCoef)-b);
  rearForce = -rearGrip*b;
  wheelScale = 1+curve(state.steerCurveHighAngle
    ? noramlStatesSteerFactorByTimeCurve2 : noramlStatesSteerFactorByTimeCurve, R(state.steerTime));
  translate = true;
 } else if (state.phase == PhaseId::trigger) {
  rearForce = -frontGrip*rawDelta;
  wheelScale = state.triggerType == 2 ? R(.1850000023841858)*(1+curve(newDrift_1_TrigFactorCurve, angle))
    : state.triggerType == 3 ? R(.1899999976158142) : state.triggerType == 4 ? R(.23000000417232513)
    : state.triggerType == 5 ? R(.2199999988079071) : scalarAt(p, scalar::profile_driftTrigFactor);
  if ((!input.drift || state.ahead) && state.triggerType != 2) {
   wheelScale *= 1+curve(sameDirection ? sameDir_driftTrigFactorWhenNoInputDriftBySpeed
     : diffDir_driftTrigFactorWhenNoInputDriftBySpeed, speedKmh);
  }
  if (backward) m::swap(frontForce, rearForce);
  translate = true;
 } else if (state.phase == PhaseId::released) {
  const R bias = p.slipBack*(b >= 0 ? 1 : -1);
  frontForce = frontGrip*(direction*attenuatedDelta-b+bias);
  rearForce = rearGrip*(-b-bias);
  if (input.steer == 0) {
   wheelScale = curve(forceDriftSlipFactorCurve, speedKmh)
     *(1+curve(forceDriftLateralForceFactorCurve, angle));
  } else if (sameDirection) {
   wheelScale = scalarAt(p, scalar::profile_manualForceDriftSlipFactor_SameDir)*(1+curve(sameDir_forceDriftForceFactorCurve, speedKmh))
     *(1+curve(sameDir_forceDriftForceAngleFactorCurve, angle));
   const R extraAngle = curve(forceSamDriftLateralFactorByAngCurveX, angle);
   const R extraSpeed = curve(forceSamDriftLateralFactorBySpCurveX, speedKmh);
   if (extraAngle > R(.05) && extraSpeed > R(.05)) wheelScale *= 1+extraAngle+extraSpeed;
  } else {
   wheelScale = scalarAt(p, scalar::profile_manualForceDriftSlipFactor)*(1+curve(diffDir_forceDriftForceFactorCurve, speedKmh))
     *(1+curve(diffDir_forceDriftForceAngleFactorCurve, angle));
  }
 } else {
  frontForce = frontGrip*(direction*rawDelta-b);
  rearForce = -rearGrip*b;
  const CurveRef returnRef = p.curves[returnDriftByAngleFactorCurve];
  const CurveKeyT<R>* returnKeys = p.keys + returnRef.offset;
  if (!input.drift || state.ahead) {
   wheelScale = R(.1599999964237213)*(1+curve(sameDirection ? sameDir_normalDriftFactorWhenNoInputDriftBySpeed
     : diffDir_normalDriftFactorWhenNoInputDriftBySpeed, speedKmh));
  } else if (returnRef.count != 0 && input.steer != 0 && returning.driftReturning
    && returning.returnAngleDegrees >= returnKeys[0].time
    && returning.returnAngleDegrees <= returnKeys[returnRef.count - 1].time) {
   wheelScale = scalarAt(p, state.boostRemaining > 0 ? scalar::profile_returnDriftSlipFactor_WhenBoost : scalar::profile_returnDriftSlipFactor)*(1+curve(returnDriftSlipFactorCurve, speedKmh))
     *(1+curve(returnDriftByAngleFactorCurve, returning.returnAngleDegrees));
  } else {
   R lateral = curve(driftLateralForceFactorCurve, angle);
   const R extraSpeed = curve(driftLateralFactorBySpCurveX, speedKmh);
   const R extraAngle = curve(driftLateralFactorByAngCurveX, angle);
   if (extraSpeed > R(.05) && extraAngle > R(.05)) lateral += extraSpeed+extraAngle;
   wheelScale = R(.1599999964237213)*(1+lateral)*(1+curve(driftLateralForceFactorBySpeedCurve, speedKmh)
     *curve(driftLateralForceFactorByAngelCurve, angle));
  }
 }
 if (k.speed > 5 && state.phase != PhaseId::grip && input.brake) {
  if (backward) wheelScale *= 1+curve(driftBackTorsionCurve, angle);
  else if ((b > 0 && input.steer <= 0) || (b < 0 && input.steer >= 0))
   wheelScale *= 1+curve(driftTorsionCurve, angle);
 }
 frontForce *= wheelScale;
 rearForce *= wheelScale;
 R groundDamping = p.mass*R(9.8)*p.torqueResistFactor/m::max(k.speed, R(5.));
 if (resistancePhase == PhaseId::trigger) groundDamping = 0;
 else if (resistancePhase == PhaseId::released) groundDamping *= p.forceDriftTorqueResistFactor
   *(1+curve(forceDriftTorqueResistFactorCurve, angle));
 else if (resistancePhase == PhaseId::held || resistancePhase == PhaseId::slip) groundDamping *= p.normalDriftTorqueResistFactor
   *(1+curve(torqueResistFactorCurve, speedKmh));
 const R lateralForce = translate ? frontForce+rearForce : R(0);
 const R tireDrag = translate && k.speed > 5 && cornerDrawFactor != 0 ? m::abs(lateralForce)*cornerDrawFactor : R(0);
 return {frontForce, rearForce, lateralForce, tireDrag, wheelScale, p.linearDrag+groundDamping};
}

template <class R> DK_HD R integrateYaw(R yawRate, R appliedTorque, R damping, R mass, R dt) {
 const R inverseInertia = 12/mass;
 const R resistanceDelta = -yawRate*damping*dt*inverseInertia;
 const R sign = resistanceDelta == 0 || m::isnan(resistanceDelta)
   ? resistanceDelta : resistanceDelta > 0 ? R(1) : R(-1);
 const R limitedDelta = sign*m::min(m::abs(resistanceDelta), m::abs(yawRate));
 return yawRate+limitedDelta+appliedTorque*dt*inverseInertia;
}

}  // namespace core
}  // namespace driftkernel

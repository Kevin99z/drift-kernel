#pragma once
// Nitrogen gathering/inventory, small boosts and launch boosts (formerly src/boost.cpp).
#include "driftkernel/core/dynamics.hpp"

namespace driftkernel {
namespace core {

template <class R> DK_HD void finishGauge(StateT<R>& s, const ParamsT<R>& p) {
 if (s.nitroStock < p.nitroSlots) { s.nitroStock++; s.nitroCollected++; }
 else s.nitroWasted++;
 s.nitroGauge = 0; s.nitroPending = 0; s.nitroFullTime = 0;
}
template <class R> DK_HD void generateSmallBoost(StateT<R>& s, const ParamsT<R>& p, bool isDouble) {
 s.smallBoostReadyAge = 0; s.smallBoostReadyRemaining = p.time.smallBoostWindow; s.smallBoostIsDouble = isDouble;
}
template <class R> DK_HD void triggerSmallBoost(StateT<R>& s, const ParamsT<R>& p) {
 const Time duration = s.smallBoostIsDouble ? p.time.smallBoostDoubleDuration : p.time.smallBoostDuration;
 if (s.startBoostRemaining >= duration) return;
 s.startBoostRemaining = 0;
 s.smallBoostChain = s.smallBoostRemaining > 0 && s.boostRemaining <= 0 ? m::fmod(s.smallBoostChain+1, R(3)) : R(0);
 s.smallBoostRemaining = m::max(s.smallBoostRemaining, duration);
 if (s.boostRemaining > 0) s.boostRemaining = m::max(s.boostRemaining, duration);
 s.smallBoostReadyRemaining = 0; s.smallBoostIsDouble = false; s.smallBoostUsed++;
 s.smallBoostNitroQueued = false;
 if (s.smallBoostDoubleCached) {
  s.smallBoostDoubleCached = false; s.smallBoostDoubleDelay = p.time.smallBoostDoubleDelay;
  if (s.smallBoostDoubleDelay == 0) generateSmallBoost(s, p, true);
 }
}
template <class R> DK_HD Time startBoostDuration(const ParamsT<R>& p) {
 const Time source = p.time.startBoostTimeMs/1000;
 return p.time.startBoostDuration > 0 ? m::max(source, m::min(Time(5.0), p.time.startBoostDuration)) : source;
}
template <class R> DK_HD R startBoostFactor(const ParamsT<R>& p, R step) {
 const R factor = step == 1 ? R(1) : step == 2 ? R(.95) : step == 3 ? R(.9) : m::nan<R>();
 return scalarAt(p, scalar::profile_startBoostForceFactor)*factor;
}

template <class R> DK_HD StateT<R> requestNitro(const StateT<R>& state, bool requested, const ParamsT<R>& p) {
 StateT<R> next = state;
 if (requested && next.boostRemaining <= Time(1e-9) && next.nitroStock > 0 && p.time.boostDuration > 0) {
  next.nitroStock--; next.nitroUsed++; next.boostRemaining = p.time.boostDuration;
 }
 return next;
}

// KartWallCol.ChangeGauge 0x14e3388 -> KartN2OMgr.HanleCollisionGauge 0x145fabc after a manual ChangeVel:
// mGaugeInProgress=-driftGaugeColCD (the unsettled drift gauge is lost), full-gauge timer 0; settled gauge and bottles
// stay. Smart-assist pushes (ChangeVelByAssist) skip it.
template <class R> DK_HD void wallHitGauge(StateT<R>& s, const ParamsT<R>& p) {
 if (p.wallClearsDriftNitro == 0) return;
 s.nitroPending = 0; s.nitroFullTime = 0; s.nitroCollisionCooldown = p.time.driftGaugeColCD;
}

// Only NitroState fields are changed; all kinematics and boost opportunities remain owned by the caller.
template <class R> struct NitroMotion {
 R lateral, forward, angleDegrees, speedKmh, worldSpeedForAutoGather;
};

template <class R> DK_HD void collectNitro(StateT<R>& state, const ParamsT<R>& p, Time dt, bool allowAutoGather = true,
                                           const NitroMotion<R>* motion = nullptr) {
 using namespace curve;
 const R capacity = p.driftMaxGauge-p.driftGaugeMinus;
 if (!state.grounded) {
  if (state.nitroGauge+m::max(R(0.0), state.nitroPending)+1 >= capacity) finishGauge(state, p);
  return;
 }
 if (state.phase != PhaseId::grip) {
  const R sine = m::sin(state.heading), cosine = m::cos(state.heading);
  const R lateral = motion ? motion->lateral : state.velocity.x*cosine-state.velocity.z*sine;
  const R forward = motion ? motion->forward : state.velocity.x*sine+state.velocity.z*cosine;
  const R direction = m::abs(lateral) <= m::ldexp(R(1.0), -149) ? R(0) : lateral > 0 ? R(-1) : R(1);
  state.nitroDirectionTime += dt;
  if (direction != state.nitroLastDirection) {
   if (state.nitroLastDirection != 0 && state.boostRemaining > 0
     && state.nitroDirectionTime >= p.time.reverseGatherMinTime && p.reverseGatherNitro > 0) {
    state.nitroGauge += p.reverseGatherNitro; state.nitroReverseBonuses++;
   }
   state.nitroDirectionTime = 0;
  }
  state.nitroLastDirection = direction;
  // DriftAddN2O first advances a negative (post-wall) gauge by dt and returns while it stays negative; the crossing
  // tick gathers normally. The residual guard matches the boost countdowns.
  bool blocked = false;
  if (state.nitroCollisionCooldown > 0) {
   const Time left = state.nitroCollisionCooldown-dt;
   if (left > dt*Time(1e-9)) { state.nitroCollisionCooldown = left; blocked = true; }
   else state.nitroCollisionCooldown = 0;
  }
  if (blocked) state.nitroDriftTime += dt;
  else {
   const R angle = motion ? motion->angleDegrees : m::atan2(m::abs(lateral), m::abs(forward))*180/R(piValue);
   const R speedKmh = motion ? motion->speedKmh : m::hypot(lateral, forward)*R(3.6);
   const R angleFactor = state.phase == PhaseId::released ? 1+curveAt(p, forceDriftGaugeByAngleCurve, angle) : R(1);
   R triggerFactor = 1;
   if (state.phase == PhaseId::trigger) {
    if (state.triggerType == 2) triggerFactor = 1+scalarAt(p, scalar::profile_newDrift_1_TriggerGaugeFactor);
    else if (state.triggerType == 3 && !state.hasTriggerCuttingOper)
     triggerFactor = (1+scalarAt(p, scalar::profile_newDrift_2_TriggerGaugeFactor))
       *(1+curveAt(p, newDrift_2_TriggerGaugeCurve, speedKmh));
    else if (state.triggerType == 5)
     triggerFactor = (1+scalarAt(p, scalar::profile_airTrigger_TriggerGaugeFactor))
       *(1+curveAt(p, airTrigger_TriggerGaugeCurve, speedKmh));
   }
   const R subtypeFactor = state.triggerType == 2 ? R(.75) : R(1);
   const R decay = 1-curveAt(p, driftGaugeDecayCurve, angle);
   const R ageFactor = 1+curveAt(p, driftGaugeDecayCurveByDriftTime, R(state.nitroDriftTime));
   const R speedFactor = 1+curveAt(p, driftGaugeFactorBySpeedCurve, speedKmh);
   const R pressFactor = state.previousDrift && state.driftTime > triggerSeconds(state, p)
     && (state.phase == PhaseId::released || state.driftTime > protectedSeconds(state, p)) ? R(1.25) : R(1);
   state.nitroPending += R(5.4)*R(dt)*(R(.9)*lateral*lateral+R(.1)*forward*forward)*p.driftGaugeFactor
     *angleFactor*triggerFactor*subtypeFactor*decay*ageFactor*speedFactor*pressFactor;
   state.nitroDriftTime += dt;
   if (p.autoChangeGather && state.nitroGauge+state.nitroPending >= capacity) {
    // Compare the previous accumulated age before advancing the settlement timer.
    if (state.nitroFullTime+Time(1e-9) >= Time(.01)) {
     state.nitroGauge = capacity+1; state.nitroPending = 0; state.nitroFullTime = 0;
    } else state.nitroFullTime += dt;
   } else state.nitroFullTime = 0;
  }
 } else {
  state.nitroGauge += m::max(R(0.0), state.nitroPending); state.nitroPending = 0; state.nitroFullTime = 0;
  state.nitroDriftTime = 0; state.nitroLastDirection = 0; state.nitroDirectionTime = 0;
 }
 const R speed = motion ? motion->worldSpeedForAutoGather : m::hypot(state.velocity.x, state.velocity.z, state.verticalVelocity);
 if (allowAutoGather && state.phase == PhaseId::grip && state.boostRemaining <= 0 && state.smallBoostRemaining <= 0
   && state.startBoostRemaining <= 0 && speed > scalarAt(p, scalar::profile_normalGaugeMinSpeed)) {
  state.nitroGauge += speed*R(dt)*scalarAt(p, scalar::profile_normalGaugeFactor)*p.autoGatherFactor;
 }
 if ((state.phase == PhaseId::grip || p.autoChangeGather) && state.nitroGauge+1 >= capacity) finishGauge(state, p);
}

template <class R> DK_HD void finishNitroSmallBoost(StateT<R>& s, const ParamsT<R>& p) {
 if (!s.smallBoostNitroQueued || s.boostRemaining > 0 || !s.grounded || s.phase != PhaseId::grip) return;
 s.smallBoostNitroQueued = false;
 if (s.smallBoostReadyRemaining <= 0) return;
 generateSmallBoost(s, p, s.smallBoostIsDouble);
 if (p.autoSmallBoost) triggerSmallBoost(s, p);
}

template <class R> DK_HD void updateSmallBoost(const StateT<R>& old, StateT<R>& next, const Input& input, const ParamsT<R>& p,
                                               const TelemetryT<R>& k, Time dt, Opt<int> driftReleaseSteer = {},
                                               Opt<int> lastSetterSteer = {}, bool commandsSampled = false) {
 const bool normal = next.grounded && next.phase == PhaseId::grip;
 next.smallBoostReleaseAge += dt;
 if (driftReleaseSteer) {
  next.smallBoostReleaseSteer = *driftReleaseSteer ? R(*driftReleaseSteer) : old.smallBoostReleaseSteer;
  next.smallBoostReleaseAge = 0;
 }
 if ((!driftReleaseSteer && old.previousDrift && !input.drift)
     || (old.grounded && old.phase != PhaseId::grip && normal && next.lastDriftWasBroken)) {
  const R previous = lastSetterSteer ? R(*lastSetterSteer) : old.previousSteer;
  next.smallBoostReleaseSteer = input.steer ? R(input.steer) : previous ? previous : driftReleaseSteer ? next.smallBoostReleaseSteer : old.smallBoostReleaseSteer;
  next.smallBoostReleaseAge = 0;
 }
 if (next.boostRemaining > 0 && next.smallBoostReadyRemaining > 0) next.smallBoostNitroQueued = true;
 if (next.smallBoostReadyRemaining > 0 && !next.smallBoostNitroQueued) {
  next.smallBoostReadyAge += dt;
  next.smallBoostReadyRemaining = normal && next.smallBoostReadyAge > p.time.smallBoostWindow
    ? Time(0) : m::max(m::epsilon<Time>(), p.time.smallBoostWindow-next.smallBoostReadyAge);
  if (next.smallBoostReadyRemaining == 0) next.smallBoostIsDouble = false;
 }
 if (old.grounded && old.phase != PhaseId::grip) {
  if (velocityRatio(k) > p.smallBoostMinRatio) next.smallBoostQualified = true;
  if (next.phase == PhaseId::grip) {
   if (next.smallBoostQualified && old.totalDriftTime >= p.time.smallBoostMinDriftTime
       && velocityRatio(k) < p.smallBoostMinRatio) {
    const R lateral = k.sideSlip*k.speed;
    const R direction = approximatelyZero(lateral) ? R(0) : lateral > 0 ? R(-1) : R(1);
    next.smallBoostDoubleDelay = 0;
    const bool alreadySaved = next.smallBoostNitroQueued && next.smallBoostReadyRemaining > 0;
    next.smallBoostDoubleCached = alreadySaved || (direction != next.smallBoostReleaseSteer
      && next.smallBoostReleaseAge <= p.time.smallBoostDoubleCheckTime+dt*Time(1e-9));
    generateSmallBoost(next, p, false);
   }
   next.smallBoostQualified = false;
  }
 } else if (old.grounded && next.phase != PhaseId::grip) next.smallBoostQualified = false;
 if (normal && next.smallBoostDoubleDelay > 0) {
  next.smallBoostDoubleDelay = m::max(Time(0.0), next.smallBoostDoubleDelay-dt);
  if (next.smallBoostDoubleDelay == 0) {
   generateSmallBoost(next, p, true); next.smallBoostDoubleCached = false;
  }
 }
 const bool manual = !commandsSampled && input.smallBoost && !old.previousSmallBoost;
 if (next.boostRemaining > 0 && next.smallBoostReadyRemaining > 0) next.smallBoostNitroQueued = true;
 const bool automatic = p.autoSmallBoost && normal && !next.smallBoostIsDouble
   && next.boostRemaining <= 0 && !next.smallBoostNitroQueued;
 if (!input.brake && next.smallBoostReadyRemaining > 0 && (manual || automatic)) triggerSmallBoost(next, p);
 if (next.boostRemaining > 0 && next.smallBoostReadyRemaining > 0) next.smallBoostNitroQueued = true;
 next.previousSmallBoost = input.smallBoost;
}

template <class R> DK_HD R tractionBoost(const StateT<R>& s, const ParamsT<R>& p) {
 if (s.boostRemaining > 0) return p.boostMultiplier;
 if (s.startBoostRemaining > 0) return startBoostFactor(p, s.startBoostStep);
 if (!(s.smallBoostRemaining > 0)) return 1;
 if (s.smallBoostChain == 0) return s.smallBoostIsDouble ? p.smallBoostDoubleMultiplier : p.smallBoostMultiplier;
 if (s.smallBoostChain == 1) return R(1.9199999570846558);
 if (s.smallBoostChain == 2) return R(1.940000057220459);
 return m::nan<R>();
}

template <class R> DK_HD void triggerStartBoost(StateT<R>& s, const ParamsT<R>& p, int step = 1) {
 if (s.boostRemaining > 0) return;
 s.startBoostRemaining = startBoostDuration(p); s.startBoostStep = step;
 s.startBoostUsed++; s.smallBoostRemaining = 0;
}

}  // namespace core
}  // namespace driftkernel

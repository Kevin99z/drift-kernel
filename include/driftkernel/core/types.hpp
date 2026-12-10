#pragma once
#include "driftkernel/core/base.hpp"

#define DK_PARAMETER_FIELDS(X) \
 X(kartId) \
 X(physicsKartId) \
 X(autoGatherFactor) \
 X(startBoostDuration) \
 X(mass) \
 X(driveForce) \
 X(driftDriveForce) \
 X(releasedDriveForce) \
 X(boostMultiplier) \
 X(boostDuration) \
 X(autoSmallBoost) \
 X(smallBoostMultiplier) \
 X(smallBoostDuration) \
 X(smallBoostMinDriftTime) \
 X(smallBoostMinRatio) \
 X(smallBoostWindow) \
 X(smallBoostDoubleCheckTime) \
 X(smallBoostDoubleDelay) \
 X(smallBoostDoubleDuration) \
 X(smallBoostDoubleMultiplier) \
 X(terrainMode) \
 X(airDriveForce) \
 X(airDrag) \
 X(airGravityFactor) \
 X(airYawDamping) \
 X(airPitchSpeed) \
 X(driftGaugeFactor) \
 X(driftMaxGauge) \
 X(driftGaugeMinus) \
 X(fullGaugeTime) \
 X(nitroSlots) \
 X(autoChangeGather) \
 X(reverseGatherNitro) \
 X(reverseGatherMinTime) \
 X(driftReturnProtect) \
 X(linearDrag) \
 X(quadraticDrag) \
 X(heldDragMultiplier) \
 X(driftAngleDrag) \
 X(counterSteerDrag) \
 X(driftQuadraticDrag) \
 X(frontGrip) \
 X(rearGrip) \
 X(maxSteer) \
 X(steerFalloff) \
 X(torqueResistFactor) \
 X(normalDriftTorqueResistFactor) \
 X(forceDriftTorqueResistFactor) \
 X(triggerDuration) \
 X(slipBack) \
 X(minDriftSpeed) \
 X(exitDriftSpeed) \
 X(exitAngle) \
 X(minDriftDuration) \
 X(maxSpeed) \
 X(boostMaxSpeed) \
 X(driftMaxSpeed)
#define DK_STATE_NUMBERS(X) \
 X(boostRemaining) \
 X(nitroGauge) \
 X(nitroPending) \
 X(nitroFullTime) \
 X(nitroStock) \
 X(nitroCollected) \
 X(nitroUsed) \
 X(nitroWasted) \
 X(nitroDriftTime) \
 X(nitroLastDirection) \
 X(nitroDirectionTime) \
 X(nitroReverseBonuses) \
 X(forcePathRevision) \
 X(y) \
 X(roll) \
 X(heading) \
 X(yawRate) \
 X(height) \
 X(verticalVelocity) \
 X(airTime) \
 X(landings) \
 X(pitch) \
 X(targetPitch) \
 X(startBoostRemaining) \
 X(startBoostStep) \
 X(startBoostUsed) \
 X(smallBoostRemaining) \
 X(smallBoostReadyRemaining) \
 X(smallBoostReadyAge) \
 X(smallBoostUsed) \
 X(smallBoostChain) \
 X(smallBoostDoubleDelay) \
 X(smallBoostReleaseSteer) \
 X(smallBoostReleaseAge) \
 X(trackHeight) \
 X(trackMechanismCount) \
 X(driftTime) \
 X(driftDirection) \
 X(totalDriftTime) \
 X(previousSlipAngle) \
 X(previousSideSlip) \
 X(previousVelocityRatio) \
 X(previousSteer) \
 X(steerTime) \
 X(timeSinceDriftEnd) \
 X(lastReleaseDriftDirection) \
 X(postDriftDragTime) \
 X(lastDriftSteer) \
 X(returnSteer) \
 X(returnDirection) \
 X(tick) \
 X(retriggers)
#define DK_STATE_BOOLS(X) \
 X(grounded) \
 X(smallBoostQualified) \
 X(smallBoostNitroQueued) \
 X(smallBoostIsDouble) \
 X(smallBoostDoubleCached) \
 X(previousSmallBoost) \
 X(ahead) \
 X(forceSlip) \
 X(hasTriggerCuttingOper) \
 X(previousTrigger) \
 X(steerCurveHighAngle) \
 X(lastDriftWasBroken) \
 X(returnProtectLatched) \
 X(previousDrift) \
 X(previousBoost)

// Every profile/contact/wall curve the kernel samples, resolved to an index at configuration time.
#define DK_PROFILE_CURVES(X) \
 X(forceDriftForwardForceBySpeedCurve) X(forceDriftForceFactorCurve) X(forceDriftForceFactorCurveAdd) \
 X(forceDriftForceFactorBySpeedCurveAdd) X(driftForceFactorCurve) X(newDrift_1_TriggerForceFactorFixCurve) \
 X(forwardForceCurve) X(driftGroundResistFactorCurve) X(driftGroundResistFactorFixTrig2Curve) \
 X(normalStateGroundResistFactorCurve) X(normalStateGroundResistFactorFixCurve) X(forceDriftGroundResistByFactorCurve) \
 X(normalStatesRecoverSteerCoefBySpeedCurve) X(normalStatesSteerCoefBySpeedCurve) X(noramlStatesSteerFactorByTimeCurve2) \
 X(noramlStatesSteerFactorByTimeCurve) X(newDrift_1_TrigFactorCurve) X(sameDir_driftTrigFactorWhenNoInputDriftBySpeed) \
 X(diffDir_driftTrigFactorWhenNoInputDriftBySpeed) X(forceDriftSlipFactorCurve) X(forceDriftLateralForceFactorCurve) \
 X(sameDir_forceDriftForceFactorCurve) X(sameDir_forceDriftForceAngleFactorCurve) X(forceSamDriftLateralFactorByAngCurveX) \
 X(forceSamDriftLateralFactorBySpCurveX) X(diffDir_forceDriftForceFactorCurve) X(diffDir_forceDriftForceAngleFactorCurve) \
 X(returnDriftByAngleFactorCurve) X(sameDir_normalDriftFactorWhenNoInputDriftBySpeed) \
 X(diffDir_normalDriftFactorWhenNoInputDriftBySpeed) X(returnDriftSlipFactorCurve) X(driftLateralForceFactorCurve) \
 X(driftLateralFactorBySpCurveX) X(driftLateralFactorByAngCurveX) X(driftLateralForceFactorBySpeedCurve) \
 X(driftLateralForceFactorByAngelCurve) X(driftBackTorsionCurve) X(driftTorsionCurve) X(forceDriftTorqueResistFactorCurve) \
 X(torqueResistFactorCurve) X(forceDriftGaugeByAngleCurve) X(newDrift_2_TriggerGaugeCurve) X(airTrigger_TriggerGaugeCurve) \
 X(driftGaugeDecayCurve) X(driftGaugeDecayCurveByDriftTime) X(driftGaugeFactorBySpeedCurve)
#define DK_CONTACT_CURVES(X) X(fallToJumpLevelVelCurve) X(fallToJumpCurve)
#define DK_WALL_CURVES(X) \
 X(driftKartWallColNormalPushByAngle) X(driftKartWallColNormalPushBySpeed) X(driftKartWallColParallelVelCoefByAngle) \
 X(kartWallColNormalPushByAngle) X(kartWallColNormalPushBySpeed) X(kartWallColParallelVelCoefByAngle)
// (source profile, name, fallback when absent). Fallbacks are the historical literals.
#define DK_SCALARS(X) \
 X(profile, newDrift_1_TriggerForceFactor, .10000000149011612) X(profile, newDrift_2_TriggerForceFactor, .600000023841858) \
 X(profile, newDrift_2_Reverse_TriggerForceFactor, 0) X(profile, airTrigger_TriggerForceFactor, 0) \
 X(profile, driftTrigFactor, .2150000035762787) X(profile, manualForceDriftSlipFactor_SameDir, .18000000715255737) \
 X(profile, manualForceDriftSlipFactor, .24500000476837158) X(profile, returnDriftSlipFactor_WhenBoost, .22200000286102295) \
 X(profile, returnDriftSlipFactor, .22200000286102295) X(profile, startBoostTime, 1350) \
 X(profile, startBoostForceFactor, 1.659999966621399) X(profile, newDrift_1_TriggerGaugeFactor, -.8999999761581421) \
 X(profile, newDrift_2_TriggerGaugeFactor, .800000011920929) X(profile, airTrigger_TriggerGaugeFactor, .699999988079071) \
 X(profile, normalGaugeMinSpeed, 30) X(profile, normalGaugeFactor, 17) X(profile, goundChangeLevelVelCoef, 1) \
 X(profile, goundRotSpeedCoef, 1) X(profile, airRotSpeedCoef, 1) X(profile, driftCarHeadColNormalCoef, 1) \
 X(contact, brakeNoGravitySpeed, 5) X(contact, wallNormalCutoff, 0) X(contact, goundChangeLevelAngle, 0) \
 X(contact, goundChangeLevelVelCoef, 0) X(contact, goundChangeDownVelCoef, 0) X(contact, goundChangeUpVelCoef, 0) \
 X(contact, maxTravel, 0) X(contact, contactExDis, 0) X(contact, trigFallToJumpVel, 0) X(contact, newOnGroundChangeVel, 0) \
 X(contact, goundRotSpeed, 0) X(contact, limitCanRotateZAngle, 0) X(contact, rotateResetCoef, 0) \
 X(contact, airRotMaxAngle, 0) X(contact, airRotSpeed, 0)

namespace driftkernel {

namespace curve {
enum Id : int {
#define DK_ENUM(name) name,
 DK_PROFILE_CURVES(DK_ENUM)
#undef DK_ENUM
#define DK_ENUM(name) contact_##name,
 DK_CONTACT_CURVES(DK_ENUM)
#undef DK_ENUM
#define DK_ENUM(name) wall_##name,
 DK_WALL_CURVES(DK_ENUM)
#undef DK_ENUM
 Count
};
}
namespace scalar {
enum Id : int {
#define DK_ENUM(source, name, fallback) source##_##name,
 DK_SCALARS(DK_ENUM)
#undef DK_ENUM
 Count
};
}
constexpr int kMaxCurveKeys = 1024;

// Elapsed-time clocks, countdowns and the durations they are compared with are double in every build. The double
// judge accumulates dt in double and compares against float32-derived durations that sit on tick boundaries
// (0.2f = 12 ticks + 1.8e-7 s); float accumulation flips such comparisons a tick early. Double clocks replay the
// judge's tick by construction, also for restored states with arbitrary clock values and non-tick countdowns.
using Time = double;
struct Durations {
 Time triggerDuration = 0, minDriftDuration = 0, boostDuration = 0, startBoostDuration = 0, smallBoostDuration = 0,
      smallBoostMinDriftTime = 0, smallBoostWindow = 0, smallBoostDoubleCheckTime = 0, smallBoostDoubleDelay = 0,
      smallBoostDoubleDuration = 0, reverseGatherMinTime = 0, startBoostTimeMs = 0, driftGaugeColCD = 0;
};

template <class R> struct Vec2T { R x = 0, z = 0; };
template <class R> using V3T = Arr<R, 3>;
template <class R> struct CurveKeyT { R time = 0, value = 0, inSlope = 0, outSlope = 0; };
struct CurveRef { int offset = 0, count = 0; };
template <class R> struct ColliderT {
 V3T<R> size{{1, 1, 1}};
 R rootHeight = 0;
 Arr<V3T<R>, 4> contactOffsets{};
};

// Immutable, POD vehicle configuration: named profile entries resolved into flat tables.
template <class R> struct ParamsT {
#define DK_FIELD(k) R k = 0;
 DK_PARAMETER_FIELDS(DK_FIELD)
#undef DK_FIELD
 R wallClearsDriftNitro = 1;  // 1: a manual wall push discards unsettled drift gauge (boost.hpp wallHitGauge)
 ColliderT<R> collider;
 Durations time;  // the time parameters above, kept in Time for clock comparisons
 R scalars[scalar::Count];
 CurveRef curves[curve::Count];
 int keyCount = 0;
 CurveKeyT<R> keys[kMaxCurveKeys];
};

struct Input { bool throttle = false, brake = false; int steer = 0; bool drift = false, boost = false, smallBoost = false; };

template <class R> struct GroundContactT {
 V3T<R> normal{{0, 1, 0}}, targetUp{{0, 1, 0}}, lastGroundUp{{0, 1, 0}};
 Arr<R, 4> travel{}, deltaTravel{};
 R count = 0;
 Arr<Opt<V3T<R>>, 4> points{};
 bool pendingLanding = false;
};

template <class R> struct StateT {
 Vec2T<R> position{}, velocity{}; Phase phase{}; R triggerType = 1;
 bool hasTrackHeight = false, hasRoll = false; Opt<GroundContactT<R>> groundContact;
 Time boostRemaining = 0;
 R nitroGauge = 0;
 R nitroPending = 0;
 Time nitroFullTime = 0;
 R nitroStock = 0;
 R nitroCollected = 0;
 R nitroUsed = 0;
 R nitroWasted = 0;
 Time nitroDriftTime = 0;
 R nitroLastDirection = 0;
 Time nitroDirectionTime = 0;
 R nitroReverseBonuses = 0;
 Time nitroCollisionCooldown = 0;  // native negative mGaugeInProgress: drift time left before gathering resumes
 R forcePathRevision = 0;
 R y = 0;
 R roll = 0;
 R heading = 0;
 R yawRate = 0;
 R height = 0;
 R verticalVelocity = 0;
 bool grounded = true;
 Time airTime = 0;
 R landings = 0;
 R pitch = 0;
 R targetPitch = 0;
 Time startBoostRemaining = 0;
 R startBoostStep = 1;
 R startBoostUsed = 0;
 Time smallBoostRemaining = 0;
 Time smallBoostReadyRemaining = 0;
 Time smallBoostReadyAge = 0;
 bool smallBoostQualified = false;
 R smallBoostUsed = 0;
 R smallBoostChain = 0;
 bool smallBoostNitroQueued = false;
 bool smallBoostIsDouble = false;
 bool smallBoostDoubleCached = false;
 Time smallBoostDoubleDelay = 0;
 R smallBoostReleaseSteer = 0;
 Time smallBoostReleaseAge = 1e6;
 bool previousSmallBoost = false;
 R trackHeight = 0;
 R trackMechanismCount = 0;
 Time driftTime = 0;
 R driftDirection = 0;
 Time totalDriftTime = 0;
 bool ahead = false;
 bool forceSlip = false;
 bool hasTriggerCuttingOper = false;
 bool previousTrigger = false;
 R previousSlipAngle = 0;
 R previousSideSlip = 0;
 R previousVelocityRatio = 0;
 R previousSteer = 0;
 Time steerTime = 0;
 bool steerCurveHighAngle = false;
 Time timeSinceDriftEnd = 1e6;
 R lastReleaseDriftDirection = 0;
 bool lastDriftWasBroken = false;
 Time postDriftDragTime = 1e6;
 bool returnProtectLatched = false;
 R lastDriftSteer = 0;
 R returnSteer = 0;
 R returnDirection = 0;
 bool previousDrift = false;
 bool previousBoost = false;
 R tick = 0;
 R retriggers = 0;
};

template <class R> struct SurfaceT { R height = 0, slopeX = 0, slopeZ = 0; bool nativeContact = false; };
template <class R> struct TelemetryT {
 bool driftReturning = false;
 R returnAngleDegrees = 0, wheelScale = 0, yawDamping = 0, speed = 0, slipAngle = 0, sideSlip = 0, longitudinalSpeed = 0,
   driveForce = 0, dragForce = 0, frontForce = 0, rearForce = 0, yawTorque = 0, verticalAcceleration = 0;
 Vec2T<R> acceleration{}, totalForce{};
};
template <class R> struct ReturnInfoT { bool driftReturning = false; R returnAngleDegrees = 0; };
template <class R> struct WheelForcesT { R frontForce = 0, rearForce = 0, lateralForce = 0, tireDragForce = 0, wheelScale = 1, yawDamping = 0; };
template <class R> struct HitT { V3T<R> point{}, normal{}; R distance = 0; int layer = 0; };
template <class R> struct BodyAxesT { Arr<R, 4> q{}; V3T<R> right{}, up{}, front{}; };
template <class R> struct StepResultT { StateT<R> state; TelemetryT<R> telemetry; };

// Flattened static world: triangles plus two sparse cell grids (all triangles / non-assist triangles).
enum TriangleFlags : int { TriInferred = 1, TriAssist = 2, TriFloor = 4 };
template <class R> struct TriangleT {
 Arr<R, 9> p;
 V3T<R> n;
 int layer;
 int flags;
 int cellX0, cellZ0;  // first covered index cell, used for order-preserving candidate deduplication
};
struct CellKey { int x, z; };
struct CellGrid {
 const CellKey* keys = nullptr;    // sorted lexicographically by (x, z)
 const int* offsets = nullptr;     // count + 1 entries
 const int* indices = nullptr;     // triangle indices, insertion order within each cell
 int count = 0;
};
template <class R> struct WorldView {
 const TriangleT<R>* triangles = nullptr;
 int triangleCount = 0;
 CellGrid all, solid;
 bool smartAssist = false;
};

}  // namespace driftkernel

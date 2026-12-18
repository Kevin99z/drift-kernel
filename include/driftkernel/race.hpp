#pragma once

#include "driftkernel/kernel.hpp"

namespace driftkernel::race {

inline constexpr double dt = 1.0 / 50;

enum class BoostCommand { brake, nitro, smallBoost, kartExceed, petExceed };

struct Frame {
 Input held;
 Opt<int> lastRealSteer, driftReleaseSteer;
 Arr<BoostCommand, 5> commands{};
 int commandCount = 0;
 bool commandsSampled = false;
};

struct MotionSamples {
 V3 tangent;
 double speed, previousSpeed, vertical, previousVertical, worldSpeed;
};

struct WallRotation {
 double torque, remaining, normalX, normalZ;
};

enum class MechanismType { directionBoost, spring, directionForce };

struct Mechanism {
 std::string id;
 MechanismType type = MechanismType::directionBoost;
 V3 center{}, halfSize{};
 Arr<double, 4> quaternion{{0, 0, 0, 1}};
 V3 velocity{}, force{};
};

struct ExceedState {
 Opt<double> kartExceedGauge, kartExceedRemaining, kartExceedReleaseCharge, kartExceedCooldown;
 Opt<double> petExceedStock, petExceedLock, petExceedRemaining, petExceedCooldown;
 Opt<bool> kartExceedFull;
 bool active() const { return kartExceedRemaining.value_or(0)>0 || petExceedRemaining.value_or(0)>0; }
};

struct Vehicle {
 ExceedState exceed;
 State physics;
 Opt<float> driftStage;
 Opt<MotionSamples> motion;
 int lastSetterSteer = 0;
 bool springJump = false;
 Opt<WallRotation> wallRotation;
 std::vector<std::size_t> mechanismTriggers;  // Indices into ProfileValues::mechanisms.
 int springEntryCount = 0;
 Opt<MechanismType> lastMechanism;
};

struct Result {
 Vehicle state;
 Telemetry telemetry;
 double frontAngle, impact;
};

enum class Revision { frozen, wallYaw, wallGauge, current };

struct ProfileValues {
 explicit ProfileValues(const Parameters&, Revision = Revision::current);

 int kartExceed = 0, petExceed = 0;
 double petStartPower = 0;
 double cornerDrawFactor, steerHighAngle;
 Revision revision;
 Curve carTorque, gripTorque, driftTorque;
 double rotationEnd, gripDuration, driftDuration;
 Curve smartGripTorque, smartDriftTorque;
 double smartGripDuration, smartDriftDuration;
 std::vector<Mechanism> mechanisms;
};

// The single-car and batch adapters both advance the same racing state.
// A null world selects analytic terrain. An explicit empty mesh has no floor.
Result step(const Vehicle&, const Frame&, const ParamsT<double>&,
            const ProfileValues&, const World*, double tickSeconds);
inline Result step(const Vehicle& v, const Frame& input, const ParamsT<double>& p,
                   const ProfileValues& profile, const World& world) {
 return step(v, input, p, profile, &world, dt);
}
double frontAngle(const State&);

}  // namespace driftkernel::race

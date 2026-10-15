#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
namespace driftkernel {
constexpr double pi=3.141592653589793238462643383279502884;
// Existing mature-drift velocity-ratio cutoff, shared with RL feasibility checks.
constexpr double driftSustainRatio=1.350000023841858;
struct Vec2 { double x=0,z=0; };
using V3=std::array<double,3>;
struct CurveKey { double time=0,value=0,inSlope=0,outSlope=0; };
using Curve=std::vector<CurveKey>;
double sampleCurve(const Curve&,double);
struct Profile {
 std::unordered_map<std::string,Curve> curves;
 std::unordered_map<std::string,double> scalars;
 const Curve& keys(const std::string& name) const {static const Curve empty;auto i=curves.find(name);return i==curves.end()?empty:i->second;}
 double curve(const std::string& name,double x) const {return sampleCurve(keys(name),x);}
 double scalar(const std::string& name,double fallback) const {auto i=scalars.find(name);return i==scalars.end()?fallback:i->second;}
};
struct Collider {V3 size{1,1,1};double rootHeight=0;std::array<V3,4> contactOffsets{};};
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
struct Parameters {
 double kartId=0;
 double physicsKartId=0;
 double autoGatherFactor=0;
 double startBoostDuration=0;
 double mass=0;
 double driveForce=0;
 double driftDriveForce=0;
 double releasedDriveForce=0;
 double boostMultiplier=0;
 double boostDuration=0;
 double autoSmallBoost=0;
 double smallBoostMultiplier=0;
 double smallBoostDuration=0;
 double smallBoostMinDriftTime=0;
 double smallBoostMinRatio=0;
 double smallBoostWindow=0;
 double smallBoostDoubleCheckTime=0;
 double smallBoostDoubleDelay=0;
 double smallBoostDoubleDuration=0;
 double smallBoostDoubleMultiplier=0;
 double terrainMode=0;
 double airDriveForce=0;
 double airDrag=0;
 double airGravityFactor=0;
 double airYawDamping=0;
 double airPitchSpeed=0;
 double driftGaugeFactor=0;
 double driftMaxGauge=0;
 double driftGaugeMinus=0;
 double fullGaugeTime=0;
 double nitroSlots=0;
 double autoChangeGather=0;
 double reverseGatherNitro=0;
 double reverseGatherMinTime=0;
 double driftReturnProtect=0;
 double linearDrag=0;
 double quadraticDrag=0;
 double heldDragMultiplier=0;
 double driftAngleDrag=0;
 double counterSteerDrag=0;
 double driftQuadraticDrag=0;
 double frontGrip=0;
 double rearGrip=0;
 double maxSteer=0;
 double steerFalloff=0;
 double torqueResistFactor=0;
 double normalDriftTorqueResistFactor=0;
 double forceDriftTorqueResistFactor=0;
 double triggerDuration=0;
 double slipBack=0;
 double minDriftSpeed=0;
 double exitDriftSpeed=0;
 double exitAngle=0;
 double minDriftDuration=0;
 double maxSpeed=0;
 double boostMaxSpeed=0;
 double driftMaxSpeed=0;
 Profile profile,contact,wall;Collider collider;
 double scalar(const std::string& n,double f) const {return profile.scalar(n,f);}
 double curve(const std::string& n,double x) const {return profile.curve(n,x);}
};
struct Input {bool throttle=false,brake=false;int steer=0;bool drift=false,boost=false,smallBoost=false;};
struct GroundContact {V3 normal{0,1,0},targetUp{0,1,0},lastGroundUp{0,1,0};std::array<double,4> travel{},deltaTravel{};double count=0;std::array<std::optional<V3>,4> points{};bool pendingLanding=false;};
struct State {
 Vec2 position{},velocity{};std::string phase="grip";double triggerType=1;
 bool hasTrackHeight=false,hasRoll=false;std::optional<GroundContact> groundContact;
 double boostRemaining=0;
 double nitroGauge=0;
 double nitroPending=0;
 double nitroFullTime=0;
 double nitroStock=0;
 double nitroCollected=0;
 double nitroUsed=0;
 double nitroWasted=0;
 double nitroDriftTime=0;
 double nitroLastDirection=0;
 double nitroDirectionTime=0;
 double nitroReverseBonuses=0;
 double forcePathRevision=0;
 double y=0;
 double roll=0;
 double heading=0;
 double yawRate=0;
 double height=0;
 double verticalVelocity=0;
 bool grounded=true;
 double airTime=0;
 double landings=0;
 double pitch=0;
 double targetPitch=0;
 double startBoostRemaining=0;
 double startBoostStep=1;
 double startBoostUsed=0;
 double smallBoostRemaining=0;
 double smallBoostReadyRemaining=0;
 double smallBoostReadyAge=0;
 bool smallBoostQualified=false;
 double smallBoostUsed=0;
 double smallBoostChain=0;
 bool smallBoostNitroQueued=false;
 bool smallBoostIsDouble=false;
 bool smallBoostDoubleCached=false;
 double smallBoostDoubleDelay=0;
 double smallBoostReleaseSteer=0;
 double smallBoostReleaseAge=1e6;
 bool previousSmallBoost=false;
 double trackHeight=0;
 double trackMechanismCount=0;
 double driftTime=0;
 double driftDirection=0;
 double totalDriftTime=0;
 bool ahead=false;
 bool forceSlip=false;
 bool hasTriggerCuttingOper=false;
 bool previousTrigger=false;
 double previousSlipAngle=0;
 double previousSideSlip=0;
 double previousVelocityRatio=0;
 double previousSteer=0;
 double steerTime=0;
 bool steerCurveHighAngle=false;
 double timeSinceDriftEnd=1e6;
 double lastReleaseDriftDirection=0;
 bool lastDriftWasBroken=false;
 double postDriftDragTime=1e6;
 bool returnProtectLatched=false;
 double lastDriftSteer=0;
 double returnSteer=0;
 double returnDirection=0;
 bool previousDrift=false;
 bool previousBoost=false;
 double tick=0;
 double retriggers=0;
};
struct Surface {double height=0,slopeX=0,slopeZ=0;bool nativeContact=false;};
struct Telemetry {bool driftReturning=false;double returnAngleDegrees=0,wheelScale=0,yawDamping=0,speed=0,slipAngle=0,sideSlip=0,longitudinalSpeed=0,driveForce=0,dragForce=0,frontForce=0,rearForce=0,yawTorque=0,verticalAcceleration=0;Vec2 acceleration{},totalForce{};};
struct ReturnInfo {bool driftReturning=false;double returnAngleDegrees=0;};
struct WheelForces {double frontForce=0,rearForce=0,lateralForce=0,tireDragForce=0,wheelScale=1,yawDamping=0;};
struct Triangle {std::array<double,9> p{};V3 n{};int layer=-1;bool inferred=false,assist=false,floor=false;};
struct Hit {V3 point{},normal{};double distance=0;int layer=0;};
struct BodyAxes {std::array<double,4> q{};V3 right{},up{},front{};};
using GroundRay=std::function<std::optional<Hit>(V3,V3,double,bool)>;
using WallRay=std::function<std::optional<Hit>(V3,V3,double,std::uint32_t)>;
BodyAxes bodyAxes(const State&);
V3 groundVelocity(V3,V3,const Parameters&);
State prepareGround(State,const Parameters&,double,const GroundRay&);
void alignGround(State&,double);
V3 wallVelocity(V3,V3,const State&,const Parameters&,bool=false,bool=false,const V3* =nullptr);
State resolveWallContact(State,const Parameters&,const WallRay&,V3,bool,const BodyAxes&,bool=false);
class World {
public:
 bool smartAssist=false;
 const std::vector<Triangle>& geometry() const {return triangles_;}
 explicit World(std::vector<Triangle> triangles={},bool smartAssist=false);
 std::optional<Hit> raycast(V3,V3,double,std::uint32_t) const;
 std::optional<Hit> raycastRoad(V3,V3,double,bool=false) const;
 State prepare(State,const Parameters&,double) const;
 Surface sample(const State&) const;
 State constrain(const State&,State,double,double,const Parameters&,bool,bool=true) const;
private:
 std::vector<Triangle> triangles_;
 std::unordered_map<std::string,std::vector<std::size_t>> cells_,solidCells_;
};
ReturnInfo driftReturn(const State&,const Input&,double);
double foldedAngle(double);
bool approximatelyZero(double);
double velocityRatio(const Telemetry&);
double triggerSeconds(const State&,const Parameters&);
double protectedSeconds(const State&,const Parameters&);
State updateDriftPhase(const State&,const Input&,const Parameters&,const Telemetry&,double);
WheelForces wheelForces(const State&,const Input&,const Parameters&,const Telemetry&,ReturnInfo,const std::string&);
double integrateYaw(double,double,double,double,double);
State requestNitro(const State&,bool,const Parameters&);
void collectNitro(State&,const Parameters&,double,bool=true);
void updateSmallBoost(const State&,State&,const Input&,const Parameters&,const Telemetry&,double);
void finishNitroSmallBoost(State&,const Parameters&);
double tractionBoost(const State&,const Parameters&);
void triggerStartBoost(State&,const Parameters&,int=1);
Telemetry telemetry(const State&,const Input&,const Parameters&,const State&,const Surface* =nullptr);
struct StepResult {State state;Telemetry telemetry;};
StepResult step(State,const Input&,const Parameters&,double,const World* =nullptr);
void validate(const Parameters&,double);
Surface sampleTerrain(Vec2,double);
V3 projectToSurface(V3,const Surface&);
void advanceContact(const State&,State&,double,double,double,const Parameters&,bool);
}

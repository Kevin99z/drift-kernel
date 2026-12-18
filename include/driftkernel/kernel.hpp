#pragma once
// Public host API (double precision). The per-step physics is the single-source core in driftkernel/core/,
// instantiated here for double; the same templates compile as float host code and CUDA device code.
#include "driftkernel/core/step.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
namespace driftkernel {
constexpr double pi=3.141592653589793238462643383279502884;
// Existing mature-drift velocity-ratio cutoff, shared with RL feasibility checks.
constexpr double driftSustainRatio=1.350000023841858;
using Vec2=Vec2T<double>;
using V3=V3T<double>;
using CurveKey=CurveKeyT<double>;
using Curve=std::vector<CurveKey>;
double sampleCurve(const Curve&,double);
struct Profile {
 std::unordered_map<std::string,Curve> curves;
 std::unordered_map<std::string,double> scalars;
 const Curve& keys(const std::string& name) const {static const Curve empty;auto i=curves.find(name);return i==curves.end()?empty:i->second;}
 double curve(const std::string& name,double x) const {return sampleCurve(keys(name),x);}
 double scalar(const std::string& name,double fallback) const {auto i=scalars.find(name);return i==scalars.end()?fallback:i->second;}
};
using Collider=ColliderT<double>;
struct Parameters {
#define DK_FIELD(k) double k=0;
 DK_PARAMETER_FIELDS(DK_FIELD)
#undef DK_FIELD
 double kartExceed=0, petExceed=0, petStartPower=0;
 double wallClearsDriftNitro=1;  // optional in configurations; absent means on
 Profile profile,contact,wall;Collider collider;
 double scalar(const std::string& n,double f) const {return profile.scalar(n,f);}
 double curve(const std::string& n,double x) const {return profile.curve(n,x);}
};
// Resolve named profile entries into the flat POD table used by the core (host only; throws if too large).
template <class R> void resolveParameters(const Parameters&,ParamsT<R>&);
template <class R> std::unique_ptr<ParamsT<R>> resolveParameters(const Parameters& p){auto r=std::make_unique<ParamsT<R>>();resolveParameters(p,*r);return r;}
using GroundContact=GroundContactT<double>;
using State=StateT<double>;
using Surface=SurfaceT<double>;
using Telemetry=TelemetryT<double>;
using ReturnInfo=ReturnInfoT<double>;
using WheelForces=WheelForcesT<double>;
using Hit=HitT<double>;
using BodyAxes=BodyAxesT<double>;
using StepResult=StepResultT<double>;
struct Triangle {std::array<double,9> p{};V3 n{};int layer=-1;bool inferred=false,assist=false,floor=false;};
using GroundRay=std::function<std::optional<Hit>(V3,V3,double,bool)>;
using WallRay=std::function<std::optional<Hit>(V3,V3,double,std::uint32_t)>;
BodyAxes bodyAxes(const State&);
V3 groundVelocity(V3,V3,const Parameters&);
State prepareGround(State,const Parameters&,double,const GroundRay&);
void alignGround(State&,double);
V3 wallVelocity(V3,V3,const State&,const Parameters&,bool=false,bool=false,const V3* =nullptr);
State resolveWallContact(State,const Parameters&,const WallRay&,V3,bool,const BodyAxes&,bool=false);
// Owning flattened world. view() is the POD form used by the core; WorldData<R> converts it for float/device builds.
template <class R> struct WorldData {
 std::vector<TriangleT<R>> triangles;
 std::vector<CellKey> allKeys,solidKeys;
 std::vector<int> allOffsets,solidOffsets,allIndices,solidIndices;
 WorldView<R> view(bool smartAssist) const {
  WorldView<R> v;v.triangles=triangles.data();v.triangleCount=static_cast<int>(triangles.size());
  v.all={allKeys.data(),allOffsets.data(),allIndices.data(),static_cast<int>(allKeys.size())};
  v.solid={solidKeys.data(),solidOffsets.data(),solidIndices.data(),static_cast<int>(solidKeys.size())};
  v.smartAssist=smartAssist;return v;
 }
 template <class S> WorldData<S> convert() const {
  WorldData<S> o;o.allKeys=allKeys;o.solidKeys=solidKeys;o.allOffsets=allOffsets;o.solidOffsets=solidOffsets;o.allIndices=allIndices;o.solidIndices=solidIndices;
  o.triangles.reserve(triangles.size());
  for(const auto& t:triangles){TriangleT<S> c;for(int i=0;i<9;i++)c.p[i]=static_cast<S>(t.p[i]);for(int i=0;i<3;i++)c.n[i]=static_cast<S>(t.n[i]);c.layer=t.layer;c.flags=t.flags;c.cellX0=t.cellX0;c.cellZ0=t.cellZ0;o.triangles.push_back(c);}
  return o;
 }
};
class World {
public:
 bool smartAssist=false;
 const std::vector<Triangle>& geometry() const {return source_;}
 explicit World(std::vector<Triangle> triangles={},bool smartAssist=false);
 std::optional<Hit> raycast(V3,V3,double,std::uint32_t) const;
 std::optional<Hit> raycastRoad(V3,V3,double,bool=false) const;
 State prepare(State,const Parameters&,double) const;
 Surface sample(const State&) const;
 State constrain(const State&,State,double,double,const Parameters&,bool,bool=true) const;
 const WorldData<double>& data() const {return data_;}
 WorldView<double> view() const {return data_.view(smartAssist);}
private:
 std::vector<Triangle> source_;
 WorldData<double> data_;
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
StepResult step(State,const Input&,const Parameters&,double,const World* =nullptr);
// Pre-resolved variant for persistent simulations; identical results to step(State,Input,Parameters,...).
StepResult step(State,const Input&,const ParamsT<double>&,double,const World* =nullptr);
void validate(const Parameters&,double);
void validateState(const State&);
Surface sampleTerrain(Vec2,double);
V3 projectToSurface(V3,const Surface&);
void advanceContact(const State&,State&,double,double,double,const Parameters&,bool);
}

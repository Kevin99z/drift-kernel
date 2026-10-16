#include <pybind11/pybind11.h>
#include "driftkernel/kernel.hpp"
#include <memory>
#include <mutex>

namespace py = pybind11;
using namespace driftkernel;
namespace {
py::dict object(py::handle value) {
 if (!py::isinstance<py::dict>(value)) throw py::type_error("Expected dictionary");
 return py::reinterpret_borrow<py::dict>(value);
}
py::sequence array(py::handle value) {
 if (!py::isinstance<py::list>(value) && !py::isinstance<py::tuple>(value))
  throw py::type_error("Expected list or tuple");
 return py::reinterpret_borrow<py::sequence>(value);
}
py::handle get(const py::dict& value, const char* key) {
 if (!value.contains(key)) throw py::value_error(std::string("Missing field: ") + key);
 return value[key];
}
double number(py::handle value) {
 if (py::isinstance<py::bool_>(value) ||
     (!py::isinstance<py::int_>(value) && !py::isinstance<py::float_>(value)))
  throw py::type_error("Expected number");
 double result = py::cast<double>(value);
 if (!std::isfinite(result)) throw py::value_error("Expected finite number");
 return result;
}
double field(const py::dict& value, const char* key) { return number(get(value, key)); }
bool boolean(py::handle value) {
 if (!py::isinstance<py::bool_>(value)) throw py::type_error("Expected boolean");
 return py::cast<bool>(value);
}
std::string string(py::handle value) {
 if (!py::isinstance<py::str>(value)) throw py::type_error("Expected string");
 return py::cast<std::string>(value);
}
bool integer(double value, double lo, double hi) {
 return value >= lo && value <= hi && std::floor(value) == value;
}
V3 vec(py::handle value) {
 auto a = array(value);
 if (a.size() != 3) throw py::value_error("Expected 3D vector");
 return {number(a[0]), number(a[1]), number(a[2])};
}
Vec2 vec2(py::handle value) {
 auto d = object(value); return {field(d, "x"), field(d, "z")};
}
py::list vector(const V3& value) {
 py::list a; for (double v : value) a.append(v); return a;
}
py::dict vector2(Vec2 value) {
 py::dict d; d["x"] = value.x; d["z"] = value.z; return d;
}
Profile parseProfile(py::handle value) {
 auto d = object(value); Profile p;
 if (d.contains("scalars")) {
  for (auto item : object(d["scalars"])) p.scalars[string(item.first)] = number(item.second);
 }
 if (d.contains("curves")) {
  for (auto item : object(d["curves"])) {
   Curve curve;
   for (auto value : array(item.second)) {
    auto k = object(value);
    CurveKey key{field(k,"time"),field(k,"value"),field(k,"inSlope"),field(k,"outSlope")};
    if (!curve.empty() && key.time < curve.back().time) throw py::value_error("Curve keys must be ordered");
    if (k.contains("weightedMode") && field(k,"weightedMode") != 0)
     throw py::value_error("Weighted curves are not implemented");
    curve.push_back(key);
   }
   p.curves[string(item.first)] = std::move(curve);
  }
 }
 return p;
}
Parameters parseParameters(const py::dict& config) {
 auto d = object(get(config,"parameters")); Parameters p;
#define READ_PARAM(k) if(d.contains(#k))p.k=field(d,#k);else if(std::string(#k)!="kartId"&&std::string(#k)!="physicsKartId"&&std::string(#k)!="autoGatherFactor"&&std::string(#k)!="startBoostDuration")throw py::value_error("Missing parameter: " #k);
 DK_PARAMETER_FIELDS(READ_PARAM)
#undef READ_PARAM
 p.profile=parseProfile(get(config,"profile"));
 p.contact=parseProfile(get(config,"contact"));
 p.wall=parseProfile(get(config,"wall"));
 auto c=object(get(config,"collider"));
 p.collider.size=vec(get(c,"size"));p.collider.rootHeight=field(c,"rootHeight");
 auto offsets=array(get(c,"contactOffsets"));
 if(offsets.size()!=4)throw py::value_error("Expected four contact offsets");
 for(int i=0;i<4;i++)p.collider.contactOffsets[i]=vec(offsets[i]);
 return p;
}
State parseState(py::handle value) {
 auto d=object(value); State s;
 for(const auto* unsupported:{"gravityWarp","forcePath","pathJump","sceneAnimationStarts","trackTriggers","trackTakeovers"})
  if(d.contains(unsupported))throw py::value_error(std::string("Unsupported state: ")+unsupported);
#define READ_NUM(k) if(d.contains(#k))s.k=field(d,#k);
 DK_STATE_NUMBERS(READ_NUM)
#undef READ_NUM
#define READ_BOOL(k) if(d.contains(#k))s.k=boolean(d[#k]);
 DK_STATE_BOOLS(READ_BOOL)
#undef READ_BOOL
 if(d.contains("position"))s.position=vec2(d["position"]);
 if(d.contains("velocity"))s.velocity=vec2(d["velocity"]);
 if(d.contains("phase"))s.phase=string(d["phase"]);
 if(s.phase!="grip"&&s.phase!="trigger"&&s.phase!="slip"&&s.phase!="held"&&s.phase!="released")throw py::value_error("Invalid drift phase");
 if(d.contains("triggerType"))s.triggerType=field(d,"triggerType");
 if(!integer(s.triggerType,1,5))throw py::value_error("Invalid trigger type");
 s.hasTrackHeight=d.contains("trackHeight");s.hasRoll=d.contains("roll");
 if(!integer(s.smallBoostChain,0,2)||!integer(s.startBoostStep,1,3))throw py::value_error("Invalid boost state");
 for(double direction:{s.previousSteer,s.driftDirection,s.lastDriftSteer,s.returnSteer,s.returnDirection,s.lastReleaseDriftDirection,s.smallBoostReleaseSteer,s.nitroLastDirection})
  if(!integer(direction,-1,1))throw py::value_error("Invalid state direction");
 for(double count:{s.tick,s.landings,s.retriggers,s.nitroStock,s.nitroCollected,s.nitroUsed,s.nitroWasted,s.smallBoostUsed,s.nitroReverseBonuses,s.startBoostUsed})
  if(!integer(count,0,9007199254740991.))throw py::value_error("Invalid state count");
 if(d.contains("groundContact")) {
  auto c=object(d["groundContact"]);GroundContact g;
  g.normal=vec(get(c,"normal"));g.targetUp=vec(get(c,"targetUp"));g.lastGroundUp=vec(get(c,"lastGroundUp"));g.count=field(c,"count");
  if(!integer(g.count,0,4))throw py::value_error("Invalid contact count");
  auto travel=array(get(c,"travel")),delta=array(get(c,"deltaTravel")),points=array(get(c,"points"));
  if(travel.size()!=4||delta.size()!=4||points.size()!=4)throw py::value_error("Expected four contacts");
  for(int i=0;i<4;i++) {
   g.travel[i]=number(travel[i]);g.deltaTravel[i]=number(delta[i]);
   if(!points[i].is_none())g.points[i]=vec(points[i]);
  }
  if(c.contains("pendingLanding"))g.pendingLanding=boolean(c["pendingLanding"]);
  s.groundContact=g;
 }
 return s;
}
py::dict serializeState(const State& s) {
 py::dict d;
#define WRITE_NUM(k) d[#k]=s.k;
 DK_STATE_NUMBERS(WRITE_NUM)
#undef WRITE_NUM
#define WRITE_BOOL(k) d[#k]=s.k;
 DK_STATE_BOOLS(WRITE_BOOL)
#undef WRITE_BOOL
 if(!s.hasTrackHeight)d.attr("pop")("trackHeight");
 if(!s.hasRoll)d.attr("pop")("roll");
 d["phase"]=s.phase.name();d["triggerType"]=s.triggerType;
 d["position"]=vector2(s.position);d["velocity"]=vector2(s.velocity);
 if(s.groundContact) {
  const auto& g=*s.groundContact;py::dict c;
  c["normal"]=vector(g.normal);c["targetUp"]=vector(g.targetUp);c["lastGroundUp"]=vector(g.lastGroundUp);
  c["count"]=g.count;c["pendingLanding"]=g.pendingLanding;
  py::list travel,delta,points;
  for(int i=0;i<4;i++) {
   travel.append(g.travel[i]);delta.append(g.deltaTravel[i]);
   if(g.points[i])points.append(vector(*g.points[i]));else points.append(py::none());
  }
  c["travel"]=travel;c["deltaTravel"]=delta;c["points"]=points;d["groundContact"]=c;
 }
 return d;
}
py::dict serializeTelemetry(const Telemetry& t) {
 py::dict d;
#define T(k) d[#k]=t.k;
 T(returnAngleDegrees) T(wheelScale) T(yawDamping) T(speed) T(slipAngle) T(sideSlip)
 T(longitudinalSpeed) T(driveForce) T(dragForce) T(frontForce) T(rearForce) T(yawTorque) T(verticalAcceleration)
#undef T
 d["driftReturning"]=t.driftReturning;d["acceleration"]=vector2(t.acceleration);d["totalForce"]=vector2(t.totalForce);
 return d;
}
Input parseInput(py::handle value) {
 auto d=object(value);double steer=field(d,"steer");
 if(!integer(steer,-1,1))throw py::value_error("Steer must be -1, 0 or 1");
 return {boolean(get(d,"throttle")),boolean(get(d,"brake")),static_cast<int>(steer),
         boolean(get(d,"drift")),boolean(get(d,"boost")),boolean(get(d,"smallBoost"))};
}
std::unique_ptr<World> parseWorld(py::handle dataValue,py::handle layersValue,py::handle assistValue,bool smart) {
 if(dataValue.is_none())return nullptr;
 auto data=array(dataValue),layers=array(layersValue),assists=array(assistValue);
 const auto count=data.size();
 if(count%9)throw py::value_error("Triangle coordinates must be multiples of nine");
 std::vector<Triangle> triangles(static_cast<std::size_t>(count)/9);
 for(std::size_t i=0;i<count;i++)triangles[i/9].p[i%9]=number(data[i]);
 auto range=[count](const py::dict& d) {
  double offset=field(d,"offset"),size=field(d,"count");
  if(!integer(offset,0,static_cast<double>(count))||!integer(size,0,static_cast<double>(count))||
     offset+size>count||std::fmod(offset,9)||std::fmod(size,9))throw py::value_error("Invalid triangle range");
  return std::pair<std::size_t,std::size_t>{static_cast<std::size_t>(offset)/9,static_cast<std::size_t>(offset+size)/9};
 };
 for(auto value:layers) {
  auto d=object(value);auto bounds=range(d);double layer=field(d,"layer");
  double sign=d.contains("normalSign")?field(d,"normalSign"):1;
  if(!integer(layer,0,31)||(sign!=1&&sign!=-1))throw py::value_error("Invalid layer range");
  bool inferred=d.contains("inferred")?boolean(d["inferred"]):false;
  for(auto i=bounds.first;i<bounds.second;i++) {
   auto& t=triangles[i];t.layer=static_cast<int>(layer);t.inferred=inferred;
   const auto& p=t.p;V3 u{p[3]-p[0],p[4]-p[1],p[5]-p[2]},v{p[6]-p[0],p[7]-p[1],p[8]-p[2]};
   t.n={sign*(u[1]*v[2]-u[2]*v[1]),sign*(u[2]*v[0]-u[0]*v[2]),sign*(u[0]*v[1]-u[1]*v[0])};
  }
 }
 for(auto value:assists) {
  auto bounds=range(object(value));
  for(auto i=bounds.first;i<bounds.second;i++)triangles[i].assist=true;
 }
 // An explicit empty world has no support surfaces; only None selects terrain.
 return std::make_unique<World>(std::move(triangles),smart);
}
class Simulation {
 Parameters parameters_;
 std::unique_ptr<ParamsT<double>> resolved_;
 std::unique_ptr<World> world_;
 State state_;
 double dt_;
 std::mutex mutex_;
public:
 Simulation(py::dict config,py::handle triangles,py::handle layers,py::handle assists,py::handle smart)
  : parameters_(parseParameters(config)),
    resolved_(resolveParameters<double>(parameters_)),
    world_(parseWorld(triangles,layers,assists,boolean(smart))),
    state_(config.contains("state")?parseState(config["state"]):State{}),
    dt_(config.contains("dt")?field(config,"dt"):1./60) {
  validate(parameters_,dt_);
 }
 py::dict step(py::handle value,py::handle substeps) {
  const Input input=parseInput(value);const double n=number(substeps);
  if(!integer(n,1,65536))throw py::value_error("Substeps must be an integer in [1,65536]");
  StepResult result;
  {
   // Release before locking: another Python thread must never hold the GIL
   // while waiting for a native call that needs it to return.
   py::gil_scoped_release release;
   std::lock_guard<std::mutex> guard(mutex_);
   State candidate=state_;
   for(int i=0;i<static_cast<int>(n);i++) {
    result=driftkernel::step(candidate,input,*resolved_,dt_,world_.get());
    candidate=result.state;
   }
   state_=std::move(candidate);
  }
  py::dict d;d["state"]=serializeState(result.state);d["telemetry"]=serializeTelemetry(result.telemetry);return d;
 }
 py::dict snapshot() {
  State copy;
  {py::gil_scoped_release release;std::lock_guard<std::mutex> guard(mutex_);copy=state_;}
  return serializeState(copy);
 }
 void restore(py::handle value) {
  auto candidate=parseState(value);
  py::gil_scoped_release release;std::lock_guard<std::mutex> guard(mutex_);state_=std::move(candidate);
 }
 void startBoost(py::handle value) {
  double step=number(value);
  if(!integer(step,1,3))throw py::value_error("Start boost step must be 1, 2 or 3");
  py::gil_scoped_release release;std::lock_guard<std::mutex> guard(mutex_);
  triggerStartBoost(state_,parameters_,static_cast<int>(step));
 }
 py::object raycast(py::handle originValue,py::handle directionValue,py::handle lengthValue,py::handle maskValue) {
  auto origin=vec(originValue),direction=vec(directionValue);
  double length=number(lengthValue),mask=number(maskValue);
  if(length<0||!integer(mask,0,4294967295.))throw py::value_error("Invalid ray length or mask");
  if(std::hypot(direction[0],direction[1],direction[2])<=1e-12)throw py::value_error("Ray direction must be nonzero");
  std::optional<Hit> hit;
  {py::gil_scoped_release release;std::lock_guard<std::mutex> guard(mutex_);
   if(world_)hit=world_->raycast(origin,direction,length,static_cast<std::uint32_t>(mask));}
  if(!hit)return py::none();
  py::dict d;d["point"]=vector(hit->point);d["normal"]=vector(hit->normal);d["distance"]=hit->distance;d["layer"]=hit->layer;return std::move(d);
 }
};
}
PYBIND11_MODULE(_native,m) {
 m.doc()="Persistent owned DriftKernel simulation; double precision C++ physics";
 m.attr("drift_sustain_ratio")=driftSustainRatio;
 py::class_<Simulation>(m,"Simulation")
  .def(py::init<py::dict,py::handle,py::handle,py::handle,py::handle>(),
       py::arg("config"),py::arg("triangles")=py::none(),py::arg("layers")=py::list(),
       py::arg("assist_ranges")=py::list(),py::arg("smart_assist")=false)
  .def("step",&Simulation::step,py::arg("input"),py::arg("substeps")=1)
  .def("snapshot",&Simulation::snapshot)
  .def("restore",&Simulation::restore,py::arg("state"))
  .def("start_boost",&Simulation::startBoost,py::arg("step")=1)
  .def("raycast",&Simulation::raycast,py::arg("origin3"),py::arg("direction3"),py::arg("length"),py::arg("mask")=4294967295u);
}

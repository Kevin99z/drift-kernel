#include "race_io.hpp"
#include <mutex>

namespace {
class Simulation {
 Parameters parameters_;
 std::unique_ptr<ParamsT<double>> resolved_;
 std::unique_ptr<World> world_;
 web::ProfileValues profile_;
 web::Vehicle state_;
 double dt_;
 bool legacy_;
 std::mutex mutex_;
public:
 Simulation(py::dict config,py::handle triangles,py::handle layers,py::handle assists,py::handle smart, bool legacy)
  : parameters_(parseParameters(config)),
    resolved_(resolveParameters<double>(parameters_)),
    world_(parseWorld(triangles,layers,assists,boolean(smart))),
    profile_(parameters_),
    state_(config.contains("state")?readVehicle(object(config["state"])):web::Vehicle{}),
    dt_(config.contains("dt")?field(config,"dt"):1./60), legacy_(legacy) {
  validate(parameters_,dt_);
 }
 py::dict step(py::handle value,py::handle substeps) {
  const auto input=readFrame(object(value));const double n=number(substeps);
  if(!integer(n,1,65536))throw py::value_error("Substeps must be an integer in [1,65536]");
  web::Result result;
  {
   // Release before locking: another Python thread must never hold the GIL
   // while waiting for a native call that needs it to return.
   py::gil_scoped_release release;
   std::lock_guard<std::mutex> guard(mutex_);
   auto candidate=state_;
   for(int i=0;i<static_cast<int>(n);i++) {
    if (legacy_) {
     // The original frozen-corner CPU/CUDA batch uses the templated solver.
     auto tick=driftkernel::step(candidate.physics,input.held,*resolved_,dt_,world_.get());
     result.state.physics=tick.state;
     result.telemetry=tick.telemetry;
    } else {
     result=web::step(candidate,input,*resolved_,profile_,world_.get(),dt_);
    }
    candidate=result.state;
   }
   state_=std::move(candidate);
  }
  auto telemetry=serializeTelemetry(result.telemetry);
  if (!legacy_) telemetry["frontAngle"]=result.frontAngle;
  py::dict d;d["state"]=legacy_ ? serializeState(result.state.physics) : writeVehicle(result.state);d["telemetry"]=telemetry;return d;
 }
 py::dict snapshot() {
  web::Vehicle copy;
  {py::gil_scoped_release release;std::lock_guard<std::mutex> guard(mutex_);copy=state_;}
  return legacy_ ? serializeState(copy.physics) : writeVehicle(copy);
 }
 void restore(py::handle value) {
  auto candidate=readVehicle(object(value));
  py::gil_scoped_release release;std::lock_guard<std::mutex> guard(mutex_);state_=std::move(candidate);
 }
 void startBoost(py::handle value) {
  double step=number(value);
  if(!integer(step,1,3))throw py::value_error("Start boost step must be 1, 2 or 3");
  py::gil_scoped_release release;std::lock_guard<std::mutex> guard(mutex_);
  triggerStartBoost(state_.physics,parameters_,static_cast<int>(step));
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
  .def(py::init<py::dict,py::handle,py::handle,py::handle,py::handle,bool>(),
       py::arg("config"),py::arg("triangles")=py::none(),py::arg("layers")=py::list(),
       py::arg("assist_ranges")=py::list(),py::arg("smart_assist")=false,py::kw_only(),py::arg("legacy")=false)
  .def("step",&Simulation::step,py::arg("input"),py::arg("substeps")=1)
  .def("snapshot",&Simulation::snapshot)
  .def("restore",&Simulation::restore,py::arg("state"))
  .def("start_boost",&Simulation::startBoost,py::arg("step")=1)
  .def("raycast",&Simulation::raycast,py::arg("origin3"),py::arg("direction3"),py::arg("length"),py::arg("mask")=4294967295u);
}

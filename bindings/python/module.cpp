#include "convert.hpp"
#include <mutex>

namespace {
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

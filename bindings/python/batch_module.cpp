// Batched FrozenCornerEnv over numpy buffers. Built twice from this source: _batch (double, Python-env parity) and
// _batch_f32 (float CPU reference for the CUDA build). Skill inference happens in Python between stages.
#include "batch_config.hpp"

#ifndef DK_BATCH_REAL
#define DK_BATCH_REAL double
#endif
#ifndef DK_BATCH_MODULE
#define DK_BATCH_MODULE _batch
#endif

using Real = DK_BATCH_REAL;
using namespace driftkernel::env;

namespace {
class Batch {
 std::unique_ptr<CornerBatch<Real>> batch_;
 template <class T> py::array view(T* data, std::vector<py::ssize_t> shape) {
  return py::array_t<T>(shape, data, py::cast(this, py::return_value_policy::reference));
 }
public:
 Batch(py::dict config, py::handle triangles, py::handle layers, py::dict course, py::dict options, py::list entries, py::list entryCorners, int count) {
  if (count < 1 || count > (1 << 24)) throw py::value_error("Environment count must be in [1, 2^24]");
  auto in = batchcfg::build<Real>(config, triangles, layers, course, options, entries, entryCorners);
  batch_ = std::make_unique<CornerBatch<Real>>(std::move(in.params), std::move(in.world), std::move(in.course), in.cfg, in.initial,
                                               std::move(in.entries), std::move(in.corners), count);
  for (int i = 0; i < count; i++) batch_->setRequireExit(i, in.requireExit);
 }
 int size() const { return batch_->size(); }
 double referenceSeconds() const { return static_cast<double>(batch_->g().cfg.referenceSeconds); }
 void setRequireExit(int i, bool value) { batch_->setRequireExit(i, value); }
 void resetEntry(int i, int entry, bool randomize, double shift, double turn) { batch_->resetEntry(i, entry, randomize, static_cast<Real>(shift), static_cast<Real>(turn)); }
 void resetCorner(int i, int corner, double offset, double lateral, double jitter) {
  batch_->resetCorner(i, corner, static_cast<Real>(offset), static_cast<Real>(lateral), static_cast<Real>(jitter));
 }
 void resetFinish(int i) { batch_->resetFinish(i); }
 void stepBegin(py::array_t<int, py::array::c_style | py::array::forcecast> actions) {
  if (actions.ndim() != 2 || actions.shape(0) != size() || actions.shape(1) != 5) throw py::value_error("Expected (N, 5) integer actions");
  const int* a = actions.data();
  for (int i = 0; i < 5 * size(); i++) { const int limit = i % 5 == 0 ? 2 : 1; if (a[i] < 0 || a[i] > limit) throw py::value_error("Action outside MultiDiscrete([3,2,2,2,2])"); }
  py::gil_scoped_release release; batch_->stepBegin(a);
 }
 bool stepContinue() { py::gil_scoped_release release; return batch_->stepContinue(); }
 py::dict state(int i) const { return serializeState(batchcfg::convertState<double>(batch_->slot(i).s)); }
 py::dict info(int i) const { return batchcfg::info(batch_->slot(i), batch_->g()); }
 py::array obs() { return view(batch_->obs(), {size(), kObservations}); }
 py::array reward() { return view(batch_->reward(), {size()}); }
 py::array terminated() { return view(batch_->terminated(), {size()}); }
 py::array truncated() { return view(batch_->truncated(), {size()}); }
 py::array need() { return view(batch_->need(), {size()}); }
 py::array skillObs() { return view(batch_->skillObs(), {size(), kSkillObs}); }
 py::array ticks() { return view(batch_->ticks(), {size()}); }
};
}

PYBIND11_MODULE(DK_BATCH_MODULE, m) {
 m.doc() = "Batched FrozenCornerEnv on the single-source DriftKernel core";
 m.attr("precision") = sizeof(Real) == 8 ? "float64" : "float32";
 m.attr("observation_size") = kObservations;
 m.attr("skill_observation_size") = kSkillObs;
 py::class_<Batch>(m, "CornerBatch", py::module_local())
  .def(py::init<py::dict, py::handle, py::handle, py::dict, py::dict, py::list, py::list, int>(), py::arg("config"), py::arg("triangles"),
       py::arg("layers"), py::arg("course"), py::arg("options"), py::arg("entries"), py::arg("entry_corners"), py::arg("count"))
  .def_property_readonly("size", &Batch::size)
  .def_property_readonly("reference_seconds", &Batch::referenceSeconds)
  .def("set_require_exit", &Batch::setRequireExit)
  .def("reset_entry", &Batch::resetEntry, py::arg("index"), py::arg("entry"), py::arg("randomize"), py::arg("shift"), py::arg("turn_degrees"))
  .def("reset_corner", &Batch::resetCorner, py::arg("index"), py::arg("corner"), py::arg("start_offset"), py::arg("lateral"), py::arg("heading_jitter"))
  .def("reset_finish", &Batch::resetFinish)
  .def("step_begin", &Batch::stepBegin)
  .def("step_continue", &Batch::stepContinue)
  .def("state", &Batch::state)
  .def("info", &Batch::info)
  .def_property_readonly("obs", &Batch::obs)
  .def_property_readonly("reward", &Batch::reward)
  .def_property_readonly("terminated", &Batch::terminated)
  .def_property_readonly("truncated", &Batch::truncated)
  .def_property_readonly("need", &Batch::need)
  .def_property_readonly("skill_obs", &Batch::skillObs)
  .def_property_readonly("ticks", &Batch::ticks);
}

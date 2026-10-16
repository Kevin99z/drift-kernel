// _batch_cuda: the batched corner environment on the GPU (Real=float). Compiled by the host compiler; kernels live in
// cuda/batch_kernels.cu. Device buffers are exposed through __cuda_array_interface__, so torch.as_tensor(view,
// device='cuda') aliases them without a copy. Every call takes the CUDA stream to run on (torch's current stream).
#include "batch_config.hpp"
#include <pybind11/stl.h>
#include "../../cuda/gpu_batch.hpp"

using namespace driftkernel;
using namespace driftkernel::env;

namespace {
struct CudaArray {
 std::uintptr_t pointer; std::vector<py::ssize_t> shape; std::string typestr;
 py::dict interface() const {
  py::dict d; py::tuple s(shape.size());
  for (std::size_t i = 0; i < shape.size(); i++) s[i] = shape[i];
  d["shape"] = s; d["typestr"] = typestr; d["data"] = py::make_tuple(pointer, false); d["version"] = 2;
  return d;
 }
};

class BatchCuda {
 std::unique_ptr<gpu::CornerBatchGpu> batch_;
 std::unique_ptr<ParamsT<float>> params_;
 Shared<float> hostShared_;  // host-side copy of configuration for info()
public:
 BatchCuda(py::dict config, py::handle triangles, py::handle layers, py::dict course, py::dict options, py::list entries, py::list entryCorners,
           std::vector<int> trainEntries, int count, bool interleaved) {
  if (count < 1 || count > (1 << 24)) throw py::value_error("Environment count must be in [1, 2^24]");
  auto in = batchcfg::build<float>(config, triangles, layers, course, options, entries, entryCorners);
  for (int e : trainEntries) if (e < 0 || static_cast<std::size_t>(e) >= in.entries.size()) throw py::value_error("Invalid training entry");
  if (!in.entries.empty() && trainEntries.empty()) throw py::value_error("Corner tracks need training entries");
  // The exit-value reference continuation is computed once on the host in float (the CPU float build does the same).
  CornerBatch<float> reference(resolveParametersCopy(*in.params), in.world, in.course, in.cfg, in.initial, {}, {}, 1);
  in.cfg.referenceSeconds = reference.g().cfg.referenceSeconds; in.cfg.failureEquivalentSeconds = reference.g().cfg.failureEquivalentSeconds;
  batch_ = std::make_unique<gpu::CornerBatchGpu>(*in.params, in.world, in.course, in.cfg, in.initial, in.entries, in.corners, trainEntries, count,
                                                 interleaved, in.requireExit);
  params_ = std::move(in.params); hostShared_.params = params_.get(); hostShared_.cfg = in.cfg; hostShared_.course.cornerCount = static_cast<int>(in.course.cornerS.size());
 }
 static std::unique_ptr<ParamsT<float>> resolveParametersCopy(const ParamsT<float>& p) { return std::make_unique<ParamsT<float>>(p); }
 int size() const { return batch_->size(); }
 double referenceSeconds() const { return batch_->referenceSeconds(); }
 std::size_t slotBytes() const { return batch_->slotBytes(); }
 void resetExplicit(std::uintptr_t stream) { batch_->resetExplicit(stream); }
 void resetRandom(std::uint64_t seed, std::uint64_t counter, std::uintptr_t stream) { batch_->resetRandom(seed, counter, stream); }
 void resetFinish(std::uintptr_t stream) { batch_->resetFinish(stream); }
 void stepBegin(std::uintptr_t stream) { batch_->stepBegin(stream); }
 void stepContinue(bool last, std::uintptr_t stream) { batch_->stepContinue(last, stream); }
 void writeInfo(std::uintptr_t stream) { batch_->writeInfo(stream); }
 void synchronize(std::uintptr_t stream) const { py::gil_scoped_release release; batch_->synchronize(stream); }
 py::dict state(int i) const { return serializeState(batchcfg::convertState<double>(batch_->slot(i).s)); }
 py::dict info(int i) const { return batchcfg::info(batch_->slot(i), hostShared_); }
 CudaArray array(const void* p, std::vector<py::ssize_t> shape, const char* type) const { return {reinterpret_cast<std::uintptr_t>(p), shape, type}; }
 CudaArray actions() const { return array(batch_->buffers().actions, {size(), 5}, "<i4"); }
 CudaArray ticks() const { return array(batch_->buffers().ticks, {size()}, "<i4"); }
 CudaArray need() const { return array(batch_->buffers().need, {size()}, "|u1"); }
 CudaArray skillObs() const { return array(batch_->buffers().skillObs, {size(), kSkillObs}, "<f4"); }
 CudaArray obs() const { return array(batch_->buffers().obs, {size(), kObservations}, "<f4"); }
 CudaArray reward() const { return array(batch_->buffers().reward, {size()}, "<f4"); }
 CudaArray terminated() const { return array(batch_->buffers().terminated, {size()}, "|u1"); }
 CudaArray truncated() const { return array(batch_->buffers().truncated, {size()}, "|u1"); }
 CudaArray done() const { return array(batch_->buffers().done, {size()}, "|u1"); }
 CudaArray mask() const { return array(batch_->buffers().mask, {size()}, "|u1"); }
 CudaArray resetIndex() const { return array(batch_->buffers().resetIndex, {size()}, "<i4"); }
 CudaArray resetDraws() const { return array(batch_->buffers().resetDraws, {size(), 4}, "<f4"); }
 CudaArray errors() const { return array(batch_->buffers().errors, {size()}, "<i4"); }
 CudaArray infoArray() const { return array(batch_->buffers().info, {size(), gpu::kInfoFields}, "<f4"); }
};
}

PYBIND11_MODULE(_batch_cuda, m) {
 m.doc() = "Batched FrozenCornerEnv on CUDA (float32), sharing the single-source DriftKernel core";
 m.attr("precision") = "float32";
 m.attr("observation_size") = kObservations;
 m.attr("skill_observation_size") = kSkillObs;
 m.attr("info_fields") = py::make_tuple("is_success", "reason", "segment_seconds", "elapsed_seconds", "countersteer_calls", "countersteer_rejected",
                                        "countersteer_qualified_exits", "nitro_used", "small_boost_used", "collisions", "transition_stage",
                                        "window_ticks", "equivalent_seconds", "exit_continuation_seconds", "nitro_gathered_bottles", "finish_speed_kmh",
                                        "x", "z", "speed", "heading");
 py::class_<CudaArray>(m, "CudaArray", py::module_local()).def_property_readonly("__cuda_array_interface__", &CudaArray::interface);
 py::class_<BatchCuda>(m, "CornerBatchCuda", py::module_local())
  .def(py::init<py::dict, py::handle, py::handle, py::dict, py::dict, py::list, py::list, std::vector<int>, int, bool>(), py::arg("config"),
       py::arg("triangles"), py::arg("layers"), py::arg("course"), py::arg("options"), py::arg("entries"), py::arg("entry_corners"),
       py::arg("train_entries"), py::arg("count"), py::arg("interleaved") = false)
  .def_property_readonly("size", &BatchCuda::size)
  .def_property_readonly("reference_seconds", &BatchCuda::referenceSeconds)
  .def_property_readonly("slot_bytes", &BatchCuda::slotBytes)
  .def("reset_explicit", &BatchCuda::resetExplicit, py::arg("stream") = 0)
  .def("reset_random", &BatchCuda::resetRandom, py::arg("seed"), py::arg("counter"), py::arg("stream") = 0)
  .def("reset_finish", &BatchCuda::resetFinish, py::arg("stream") = 0)
  .def("step_begin", &BatchCuda::stepBegin, py::arg("stream") = 0)
  .def("step_continue", &BatchCuda::stepContinue, py::arg("last"), py::arg("stream") = 0)
  .def("write_info", &BatchCuda::writeInfo, py::arg("stream") = 0)
  .def("synchronize", &BatchCuda::synchronize, py::arg("stream") = 0)
  .def("state", &BatchCuda::state)
  .def("info", &BatchCuda::info)
  .def_property_readonly("actions", &BatchCuda::actions)
  .def_property_readonly("ticks", &BatchCuda::ticks)
  .def_property_readonly("need", &BatchCuda::need)
  .def_property_readonly("skill_obs", &BatchCuda::skillObs)
  .def_property_readonly("obs", &BatchCuda::obs)
  .def_property_readonly("reward", &BatchCuda::reward)
  .def_property_readonly("terminated", &BatchCuda::terminated)
  .def_property_readonly("truncated", &BatchCuda::truncated)
  .def_property_readonly("done", &BatchCuda::done)
  .def_property_readonly("mask", &BatchCuda::mask)
  .def_property_readonly("reset_index", &BatchCuda::resetIndex)
  .def_property_readonly("reset_draws", &BatchCuda::resetDraws)
  .def_property_readonly("errors", &BatchCuda::errors)
  .def_property_readonly("info_array", &BatchCuda::infoArray);
}

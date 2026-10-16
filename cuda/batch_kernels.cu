// CUDA kernels of the batched corner environment: one thread per environment running the same single-source
// DK_HD code as the CPU builds, Real=float, compiled with -fmad=false (see CMakeLists.txt, option DK_CUDA).
#include "gpu_batch.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace driftkernel {
namespace gpu {
namespace {
using Slot = env::EnvSlot<float>;
using SharedF = env::Shared<float>;
static_assert(std::is_trivially_copyable<Slot>::value, "slots are copied as raw words");
static_assert(sizeof(Slot) % 4 == 0, "slots are stored as 32-bit words");
constexpr int kWords = static_cast<int>(sizeof(Slot) / 4);
constexpr int kBlock = 128;

void check(cudaError_t status, const char* what) {
 if (status != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}
template <class T> T* upload(const T* data, std::size_t count) {
 T* device = nullptr; if (count == 0) return nullptr;
 check(cudaMalloc(&device, count * sizeof(T)), "cudaMalloc"); check(cudaMemcpy(device, data, count * sizeof(T), cudaMemcpyHostToDevice), "upload");
 return device;
}
template <class T> T* upload(const std::vector<T>& v) { return upload(v.data(), v.size()); }
template <class T> T* zeros(std::size_t count) {
 T* device = nullptr; check(cudaMalloc(&device, count * sizeof(T)), "cudaMalloc"); check(cudaMemset(device, 0, count * sizeof(T)), "cudaMemset");
 return device;
}
cudaStream_t asStream(std::uintptr_t s) { return reinterpret_cast<cudaStream_t>(s); }

struct Slots {
 Slot* aos; unsigned* words; int n; bool interleaved;
 // AoS works on global memory in place; the interleaved layout loads a local copy word by word (coalesced).
 template <class F> __device__ void with(int i, F&& f) const {
  if (!interleaved) { f(aos[i]); return; }
  Slot e; unsigned* w = reinterpret_cast<unsigned*>(&e);
  for (int k = 0; k < kWords; k++) w[k] = words[static_cast<std::size_t>(k) * n + i];
  f(e);
  for (int k = 0; k < kWords; k++) words[static_cast<std::size_t>(k) * n + i] = w[k];
 }
};
struct Pool { const StateT<float>* entries; const int* corners; int count; const int* train; int trainCount; const StateT<float>* initial; };

// splitmix64-based counter RNG: independent of launch geometry, reproducible from (seed, counter, env, draw).
__device__ float uniform01(std::uint64_t seed, std::uint64_t counter, int env, int draw) {
 std::uint64_t z = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ (static_cast<std::uint64_t>(env) << 20) ^ static_cast<std::uint64_t>(draw);
 z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31;
 return static_cast<float>(z >> 40) * (1.f / 16777216.f);
}

__device__ void resetOne(Slot& e, const SharedF& g, const Pool& pool, int index, bool randomize, float a, float b, float c, int& err) {
 if (pool.count > 0) {
  if (index < 0 || index >= pool.count) { err = 1000; return; }
  env::resetFromEntry(e, g, pool.entries[index], pool.corners[index], index, randomize, a, b);
 } else {
  if (index < 0 || index >= g.course.cornerCount) { err = 1001; return; }
  env::resetAuthored(e, g, *pool.initial, index, a, b, c);
 }
}
__global__ void __launch_bounds__(kBlock) resetExplicitKernel(Slots slots, SharedF g, Pool pool, DeviceBuffers b) {
 const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= slots.n || !b.mask[i]) return;
 slots.with(i, [&](Slot& e) {
  const float* d = b.resetDraws + 4 * i; int err = 0;
  if (pool.count > 0) resetOne(e, g, pool, b.resetIndex[i], d[0] != 0.f, d[1], d[2], 0.f, err);
  else resetOne(e, g, pool, b.resetIndex[i], true, d[0], d[1], d[2], err);
  if (err) { b.errors[i] = err; return; }
  env::requestSkill(e, g, b.skillObs + env::kSkillObs * i); b.need[i] = e.needSkill; b.done[i] = 0; b.errors[i] = 0;
 });
}
__global__ void __launch_bounds__(kBlock) resetRandomKernel(Slots slots, SharedF g, Pool pool, DeviceBuffers b, std::uint64_t seed, std::uint64_t counter) {
 const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= slots.n || !b.mask[i]) return;
 slots.with(i, [&](Slot& e) {
  const float u0 = uniform01(seed, counter, i, 0), u1 = uniform01(seed, counter, i, 1), u2 = uniform01(seed, counter, i, 2), u3 = uniform01(seed, counter, i, 3);
  int err = 0;
  if (pool.count > 0) {
   const int pick = min(pool.trainCount - 1, static_cast<int>(u0 * pool.trainCount));
   resetOne(e, g, pool, pool.train[pick], true, 2.f * u1 - 1.f, u2 - .5f, 0.f, err);
  } else {
   const int corner = min(g.course.cornerCount - 1, static_cast<int>(u0 * g.course.cornerCount));
   resetOne(e, g, pool, corner, true, 15.f * u1, u2 - .5f, .04f * u3 - .02f, err);
  }
  if (err) { b.errors[i] = err; return; }
  env::requestSkill(e, g, b.skillObs + env::kSkillObs * i); b.need[i] = e.needSkill; b.done[i] = 0; b.errors[i] = 0;
 });
}
__global__ void __launch_bounds__(kBlock) resetFinishKernel(Slots slots, SharedF g, DeviceBuffers b) {
 const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= slots.n || !b.mask[i]) return;
 slots.with(i, [&](Slot& e) { env::resetFinish(e, g, b.ticks[i], b.obs + env::kObservations * i); b.need[i] = 0; b.errors[i] = e.err; });
}
__global__ void __launch_bounds__(kBlock) stepBeginKernel(Slots slots, SharedF g, DeviceBuffers b) {
 const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= slots.n) return;
 slots.with(i, [&](Slot& e) { env::decisionBegin(e, g, b.actions + 5 * i, b.skillObs + env::kSkillObs * i); b.need[i] = e.needSkill; b.errors[i] = e.err; });
}
__global__ void __launch_bounds__(kBlock) stepContinueKernel(Slots slots, SharedF g, DeviceBuffers b) {
 const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= slots.n) return;
 slots.with(i, [&](Slot& e) {
  env::decisionContinue(e, g, b.ticks[i], b.skillObs + env::kSkillObs * i, b.obs + env::kObservations * i, true);
  b.need[i] = e.needSkill; b.reward[i] = e.reward; b.terminated[i] = e.terminated; b.truncated[i] = e.truncated;
  b.done[i] = e.done; b.errors[i] = e.err;
 });
}
// Exit valuation (a sequential ~600-tick straight continuation) runs after the decision kernels so its long loop
// never holds back the warps of environments that did not just finish.
__global__ void __launch_bounds__(kBlock) exitKernel(Slots slots, SharedF g, DeviceBuffers b) {
 const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= slots.n) return;
 slots.with(i, [&](Slot& e) { if (e.exitPending) { env::exitPass(e, g); b.reward[i] = e.reward; b.errors[i] = e.err; } });
}
__global__ void __launch_bounds__(kBlock) infoKernel(Slots slots, SharedF g, DeviceBuffers b) {
 const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= slots.n) return;
 slots.with(i, [&](Slot& e) {
  float* o = b.info + kInfoFields * i; const auto& p = *g.params;
  const float capacity = p.driftMaxGauge - p.driftGaugeMinus, carried = env::carriedTanks(e.s, capacity);
  o[0] = e.success; o[1] = static_cast<float>(e.reason); o[2] = e.hasSegmentSeconds ? static_cast<float>(e.segmentSeconds) : -1.f; o[3] = static_cast<float>(e.elapsed);
  o[4] = e.ctrl.calls; o[5] = e.ctrl.rejected; o[6] = e.qualifiedExits; o[7] = e.s.nitroUsed; o[8] = e.s.smallBoostUsed; o[9] = e.collisions;
  o[10] = static_cast<float>(env::transitionStage(e, e.success)); o[11] = e.windowTicks;
  o[12] = !e.success || !e.hasExitContinuation ? g.cfg.failureEquivalentSeconds : static_cast<float>(e.segmentSeconds + static_cast<double>(e.exitContinuation));
  o[13] = e.hasExitContinuation ? e.exitContinuation : -1.f; o[14] = e.s.nitroCollected + carried; o[15] = e.hasFinishSpeed ? e.finishSpeedKmh : -1.f;
  o[16] = e.s.position.x; o[17] = e.s.position.z; o[18] = m::hypot(e.s.velocity.x, e.s.velocity.z); o[19] = e.s.heading;
 });
}
}  // namespace

struct CornerBatchGpu::Device {
 ParamsT<float>* params = nullptr;
 TriangleT<float>* triangles = nullptr;
 CellKey *allKeys = nullptr, *solidKeys = nullptr;
 int *allOffsets = nullptr, *solidOffsets = nullptr, *allIndices = nullptr, *solidIndices = nullptr;
 std::vector<float*> courseArrays;
 StateT<float>* entries = nullptr; int* corners = nullptr; int* train = nullptr; StateT<float>* initial = nullptr;
 void* slots = nullptr;
 SharedF shared;
 Pool pool;
 Slots view;
};

CornerBatchGpu::CornerBatchGpu(const ParamsT<float>& params, const WorldData<float>& world, const env::CourseData<float>& course,
                               const env::EnvConfig<float>& cfg, const StateT<float>& initial, const std::vector<StateT<float>>& entries,
                               const std::vector<int>& entryCorners, const std::vector<int>& trainEntries, int count, bool interleaved, bool requireExit)
 : count_(count), interleaved_(interleaved), cfg_(cfg), device_(new Device) {
 Device& d = *device_;
 d.params = upload(&params, 1);
 d.triangles = upload(world.triangles);
 d.allKeys = upload(world.allKeys); d.solidKeys = upload(world.solidKeys);
 d.allOffsets = upload(world.allOffsets); d.solidOffsets = upload(world.solidOffsets);
 d.allIndices = upload(world.allIndices); d.solidIndices = upload(world.solidIndices);
 env::CourseView<float> c = course.view();
 const auto put = [&](const std::vector<float>& v) { float* p = upload(v); d.courseArrays.push_back(p); return p; };
 c.center = put(course.center); c.inner = put(course.inner); c.outer = put(course.outer); c.s = put(course.s); c.edges = put(course.edges);
 c.lengths = put(course.lengths); c.innerEdges = put(course.innerEdges); c.innerEdgeSq = put(course.innerEdgeSq);
 c.outerEdges = put(course.outerEdges); c.outerEdgeSq = put(course.outerEdgeSq); c.gateS = put(course.gateS);
 c.cornerS = put(course.cornerS); c.cornerTurn = put(course.cornerTurn);
 d.shared.params = d.params;
 d.shared.world.triangles = d.triangles; d.shared.world.triangleCount = static_cast<int>(world.triangles.size());
 d.shared.world.all = {d.allKeys, d.allOffsets, d.allIndices, static_cast<int>(world.allKeys.size())};
 d.shared.world.solid = {d.solidKeys, d.solidOffsets, d.solidIndices, static_cast<int>(world.solidKeys.size())};
 d.shared.world.smartAssist = false;
 d.shared.course = c; d.shared.cfg = cfg;
 d.entries = upload(entries); d.corners = upload(entryCorners); d.train = upload(trainEntries); d.initial = upload(&initial, 1);
 d.pool = {d.entries, d.corners, static_cast<int>(entries.size()), d.train, static_cast<int>(trainEntries.size()), d.initial};
 // Fresh slots match the CPU container: done until reset, requireExit only for the countersteer_exit objective.
 std::vector<Slot> host(static_cast<std::size_t>(count));
 for (auto& e : host) e.nextRequireExit = requireExit && cfg.objective == env::ObjectiveCountersteerExit;
 if (interleaved) {
  std::vector<unsigned> words(static_cast<std::size_t>(kWords) * count);
  for (int i = 0; i < count; i++) { const unsigned* w = reinterpret_cast<const unsigned*>(&host[i]); for (int k = 0; k < kWords; k++) words[static_cast<std::size_t>(k) * count + i] = w[k]; }
  d.slots = upload(words);
 } else d.slots = upload(host);
 d.view = {interleaved ? nullptr : static_cast<Slot*>(d.slots), interleaved ? static_cast<unsigned*>(d.slots) : nullptr, count, interleaved};
 const std::size_t n = static_cast<std::size_t>(count);
 buffers_.actions = zeros<int>(5 * n); buffers_.ticks = zeros<int>(n); buffers_.need = zeros<std::uint8_t>(n);
 buffers_.skillObs = zeros<float>(env::kSkillObs * n); buffers_.obs = zeros<float>(env::kObservations * n); buffers_.reward = zeros<float>(n);
 buffers_.terminated = zeros<std::uint8_t>(n); buffers_.truncated = zeros<std::uint8_t>(n); buffers_.done = zeros<std::uint8_t>(n);
 buffers_.mask = zeros<std::uint8_t>(n); buffers_.resetIndex = zeros<int>(n); buffers_.resetDraws = zeros<float>(4 * n);
 buffers_.errors = zeros<int>(n); buffers_.info = zeros<float>(kInfoFields * n);
 check(cudaMemset(buffers_.done, 1, n), "cudaMemset");
}
CornerBatchGpu::~CornerBatchGpu() {
 Device& d = *device_;
 void* owned[] = {d.params, d.triangles, d.allKeys, d.solidKeys, d.allOffsets, d.solidOffsets, d.allIndices, d.solidIndices, d.entries, d.corners,
                  d.train, d.initial, d.slots, buffers_.actions, buffers_.ticks, buffers_.need, buffers_.skillObs, buffers_.obs, buffers_.reward,
                  buffers_.terminated, buffers_.truncated, buffers_.done, buffers_.mask, buffers_.resetIndex, buffers_.resetDraws, buffers_.errors, buffers_.info};
 for (void* p : owned) if (p) cudaFree(p);
 for (float* p : d.courseArrays) if (p) cudaFree(p);
}
std::size_t CornerBatchGpu::slotBytes() const { return sizeof(Slot); }
static unsigned blocks(int n) { return static_cast<unsigned>((n + kBlock - 1) / kBlock); }
void CornerBatchGpu::resetExplicit(std::uintptr_t s) {
 resetExplicitKernel<<<blocks(count_), kBlock, 0, asStream(s)>>>(device_->view, device_->shared, device_->pool, buffers_); check(cudaGetLastError(), "resetExplicit");
}
void CornerBatchGpu::resetRandom(std::uint64_t seed, std::uint64_t counter, std::uintptr_t s) {
 resetRandomKernel<<<blocks(count_), kBlock, 0, asStream(s)>>>(device_->view, device_->shared, device_->pool, buffers_, seed, counter);
 check(cudaGetLastError(), "resetRandom");
}
void CornerBatchGpu::resetFinish(std::uintptr_t s) {
 resetFinishKernel<<<blocks(count_), kBlock, 0, asStream(s)>>>(device_->view, device_->shared, buffers_); check(cudaGetLastError(), "resetFinish");
}
void CornerBatchGpu::stepBegin(std::uintptr_t s) {
 stepBeginKernel<<<blocks(count_), kBlock, 0, asStream(s)>>>(device_->view, device_->shared, buffers_); check(cudaGetLastError(), "stepBegin");
}
void CornerBatchGpu::stepContinue(bool last, std::uintptr_t s) {
 stepContinueKernel<<<blocks(count_), kBlock, 0, asStream(s)>>>(device_->view, device_->shared, buffers_); check(cudaGetLastError(), "stepContinue");
 if (last) { exitKernel<<<blocks(count_), kBlock, 0, asStream(s)>>>(device_->view, device_->shared, buffers_); check(cudaGetLastError(), "exit"); }
}
void CornerBatchGpu::writeInfo(std::uintptr_t s) {
 infoKernel<<<blocks(count_), kBlock, 0, asStream(s)>>>(device_->view, device_->shared, buffers_); check(cudaGetLastError(), "info");
}
void CornerBatchGpu::synchronize(std::uintptr_t s) const { check(cudaStreamSynchronize(asStream(s)), "synchronize"); }
env::EnvSlot<float> CornerBatchGpu::slot(int index) const {
 if (index < 0 || index >= count_) throw std::out_of_range("slot index");
 Slot e;
 if (!interleaved_) check(cudaMemcpy(&e, static_cast<const Slot*>(device_->slots) + index, sizeof(Slot), cudaMemcpyDeviceToHost), "slot");
 else {
  unsigned* w = reinterpret_cast<unsigned*>(&e);
  for (int k = 0; k < kWords; k++)
   check(cudaMemcpy(w + k, static_cast<const unsigned*>(device_->slots) + static_cast<std::size_t>(k) * count_ + index, 4, cudaMemcpyDeviceToHost), "slot");
 }
 return e;
}

}  // namespace gpu
}  // namespace driftkernel

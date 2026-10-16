#pragma once
// Host interface of the CUDA batched corner environment (Real=float). No CUDA headers here, so the pybind11 module
// is compiled by the ordinary host compiler and only cuda/batch_kernels.cu goes through nvcc.
//
// Every call is asynchronous on the given CUDA stream (pass torch.cuda.current_stream().cuda_stream so environment
// kernels and the PyTorch skill/policy networks are ordered without host synchronisation). Buffers are owned by the
// batch and exposed as device pointers; the Python module wraps them with __cuda_array_interface__ (zero copy).
#include "driftkernel/env/batch.hpp"
#include <cstdint>
#include <memory>
#include <vector>

namespace driftkernel {
namespace gpu {

constexpr int kInfoFields = 20;  // see infoKernel in batch_kernels.cu and _batch_cuda.info_fields

struct DeviceBuffers {
 int* actions = nullptr;          // N x 5 (written by the caller)
 int* ticks = nullptr;            // N (skill durations written by the caller between stages)
 std::uint8_t* need = nullptr;    // N
 float* skillObs = nullptr;       // N x 8
 float* obs = nullptr;            // N x 101
 float* reward = nullptr;         // N
 std::uint8_t* terminated = nullptr, * truncated = nullptr, * done = nullptr;
 std::uint8_t* mask = nullptr;    // N reset mask (written by the caller)
 int* resetIndex = nullptr;       // N entry or corner index for explicit resets
 float* resetDraws = nullptr;     // N x 4 explicit reset draws (shift/turn or offset/lateral/jitter)
 int* errors = nullptr;           // N
 float* info = nullptr;           // N x kInfoFields
};

class CornerBatchGpu {
public:
 // `interleaved`: store slot words as [word][env] for coalesced loads (else plain array of structs).
 CornerBatchGpu(const ParamsT<float>& params, const WorldData<float>& world, const env::CourseData<float>& course,
                const env::EnvConfig<float>& cfg, const StateT<float>& initial, const std::vector<StateT<float>>& entries,
                const std::vector<int>& entryCorners, const std::vector<int>& trainEntries, int count, bool interleaved, bool requireExit);
 ~CornerBatchGpu();
 CornerBatchGpu(const CornerBatchGpu&) = delete;
 CornerBatchGpu& operator=(const CornerBatchGpu&) = delete;
 int size() const { return count_; }
 const DeviceBuffers& buffers() const { return buffers_; }
 float referenceSeconds() const { return cfg_.referenceSeconds; }
 std::size_t slotBytes() const;
 // Explicit resets of masked environments (entries: resetIndex=entry, draws=[randomize, shift, turnDegrees];
 // authored course: resetIndex=corner, draws=[startOffset, lateral, headingJitter]). Then resetFinish().
 void resetExplicit(std::uintptr_t stream);
 // Masked resets with on-device counter-based random draws: uniform training entry (or corner) and jitter.
 void resetRandom(std::uint64_t seed, std::uint64_t counter, std::uintptr_t stream);
 void resetFinish(std::uintptr_t stream);
 void stepBegin(std::uintptr_t stream);
 // Returns nothing; after the third call every environment's decision is final (obs/reward/done are valid).
 void stepContinue(bool last, std::uintptr_t stream);
 void writeInfo(std::uintptr_t stream);
 void synchronize(std::uintptr_t stream) const;
 // Debug/parity: copy one environment slot to the host.
 env::EnvSlot<float> slot(int index) const;
private:
 int count_;
 bool interleaved_;
 env::EnvConfig<float> cfg_;
 DeviceBuffers buffers_;
 struct Device;
 std::unique_ptr<Device> device_;
};

}  // namespace gpu
}  // namespace driftkernel

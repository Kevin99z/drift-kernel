// Local syntax check without the CUDA toolkit:
//   clang++ -x cuda --cuda-gpu-arch=sm_89 -nocudainc -nocudalib -include cuda/clang_syntax_stub.h ...
// Supplies the CUDA attribute macros, builtin thread indices and declarations of the device math functions the
// kernel calls. Declarations only: this checks parsing, templates and host/device call rules, it does not link.
// Never used by real nvcc builds.
#pragma once
#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))
#include <stddef.h>
#include <stdint.h>
#include "__clang_cuda_builtin_vars.h"
#define DK_STUB_UNARY(name) __device__ float name##f(float); __device__ double name(double);
DK_STUB_UNARY(sin) DK_STUB_UNARY(cos) DK_STUB_UNARY(acos) DK_STUB_UNARY(asin) DK_STUB_UNARY(atan) DK_STUB_UNARY(exp)
DK_STUB_UNARY(sqrt) DK_STUB_UNARY(floor) DK_STUB_UNARY(ceil) DK_STUB_UNARY(fabs) DK_STUB_UNARY(tanh)
#undef DK_STUB_UNARY
__device__ float atan2f(float, float); __device__ double atan2(double, double);
__device__ float hypotf(float, float); __device__ double hypot(double, double);
__device__ float norm3df(float, float, float); __device__ double norm3d(double, double, double);
__device__ float fmodf(float, float); __device__ double fmod(double, double);
__device__ float ldexpf(float, int); __device__ double ldexp(double, int);
__device__ bool isnan(float); __device__ bool isnan(double);
__device__ double fma(double, double, double); __device__ double frexp(double, int*);
__device__ bool isfinite(float); __device__ bool isfinite(double);
__device__ int atomicAdd(int*, int);
__device__ void __syncthreads();

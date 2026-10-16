#pragma once
// Python/NumPy-exact scalar semantics for the double-precision batched environment, so its observations, rewards
// and termination match python/drift_kernel/{env,corner_env,course,rewards}.py bit-for-bit. Float builds (CPU-float
// reference and CUDA) use the plain libm/CUDA equivalents; only the double judge needs exact Python rounding.
#include "driftkernel/core/base.hpp"

#if defined(__CUDACC__) || defined(__CUDA__)
// Device code is compiled with -fmad=false (nvcc) instead.
#define DK_ENV_BEGIN
#define DK_ENV_END
#elif defined(__clang__)
// Python evaluates every operation separately; environment code must never fuse a*b+c.
#define DK_ENV_BEGIN _Pragma("float_control(push)") _Pragma("clang fp contract(off)")
#define DK_ENV_END _Pragma("float_control(pop)")
#elif defined(__GNUC__)
#define DK_ENV_BEGIN _Pragma("GCC push_options") _Pragma("GCC optimize(\"fp-contract=off\")")
#define DK_ENV_END _Pragma("GCC pop_options")
#else
#define DK_ENV_BEGIN
#define DK_ENV_END
#endif

DK_ENV_BEGIN
namespace driftkernel {
namespace env {

constexpr double kPi = 3.141592653589793;           // math.pi
constexpr double kDegToRad = kPi / 180.0;           // math.radians
constexpr double kRadToDeg = 180.0 / kPi;           // math.degrees

// Python two-argument max()/min(): the first argument wins ties.
template <class R> DK_HD inline R pymax(R a, R b) { return b > a ? b : a; }
template <class R> DK_HD inline R pymin(R a, R b) { return b < a ? b : a; }
// Python float % (also numpy.remainder): the result takes the divisor's sign.
template <class R> DK_HD inline R pymod(R a, R b) {
 R mod = m::fmod(a, b);
 if (mod != 0) { if ((b < 0) != (mod < 0)) mod += b; }
 else mod = (b < 0) ? -R(0) : R(0);
 return mod;
}
// numpy.clip with scalar bounds: min(max(x, lo), hi) using strict comparisons.
template <class R> DK_HD inline R npclip(R x, R lo, R hi) { const R t = x > lo ? x : lo; return t < hi ? t : hi; }

#if defined(__CUDA_ARCH__)
DK_HD inline double fmaD(double a, double b, double c) { return ::fma(a, b, c); }
DK_HD inline double frexpD(double x, int* e) { return ::frexp(x, e); }
#else
inline double fmaD(double a, double b, double c) { return std::fma(a, b, c); }
inline double frexpD(double x, int* e) { return std::frexp(x, e); }
#endif

// Python's math module calls libm once per function. Clang would merge sin(x)/cos(x) into __sincos_stret (whose sin
// differs from libm sin in ~0.1% of inputs on macOS) and fold pow(x, 2.0) into x*x (Apple pow differs there too), so
// the double environment calls libm through opaque pointers. The kernel core keeps its historical codegen.
#if !defined(__CUDA_ARCH__)
namespace libm {
inline double (*volatile sin)(double) = static_cast<double (*)(double)>(std::sin);
inline double (*volatile cos)(double) = static_cast<double (*)(double)>(std::cos);
inline double (*volatile exp)(double) = static_cast<double (*)(double)>(std::exp);
inline double (*volatile atan)(double) = static_cast<double (*)(double)>(std::atan);
inline double (*volatile atan2)(double, double) = static_cast<double (*)(double, double)>(std::atan2);
inline double (*volatile pow)(double, double) = static_cast<double (*)(double, double)>(std::pow);
}
#endif
#if defined(__CUDA_ARCH__)
#define DK_PY_LIBM(call, fallback) return fallback;
#else
#define DK_PY_LIBM(call, fallback) return call;
#endif
DK_HD inline double pysin(double x) { DK_PY_LIBM(libm::sin(x), m::sin(x)) }
DK_HD inline double pycos(double x) { DK_PY_LIBM(libm::cos(x), m::cos(x)) }
DK_HD inline double pyexp(double x) { DK_PY_LIBM(libm::exp(x), m::exp(x)) }
DK_HD inline double pyatan(double x) { DK_PY_LIBM(libm::atan(x), m::atan(x)) }
DK_HD inline double pyatan2(double y, double x) { DK_PY_LIBM(libm::atan2(y, x), m::atan2(y, x)) }
DK_HD inline double pysquare(double x) { DK_PY_LIBM(libm::pow(x, 2.0), x * x) }
#undef DK_PY_LIBM
DK_HD inline float pysin(float x) { return m::sin(x); }
DK_HD inline float pycos(float x) { return m::cos(x); }
DK_HD inline float pyexp(float x) { return m::exp(x); }
DK_HD inline float pyatan(float x) { return m::atan(x); }
DK_HD inline float pyatan2(float y, float x) { return m::atan2(y, x); }
DK_HD inline float pysquare(float x) { return x * x; }

// CPython 3.12 vector_norm(): math.hypot and math.dist use compensated summation, not libm hypot.
template <int N> DK_HD inline double vectorNormScaled(const double* vec, double max) {
 int maxE; frexpD(max, &maxE);
 const double scale = m::ldexp(1.0, -maxE);
 double csum = 1.0, frac1 = 0.0, frac2 = 0.0;
 for (int i = 0; i < N; i++) {
  const double x = vec[i] * scale;
  const double hi = x * x, lo = fmaD(x, x, -hi);
  const double sum = csum + hi, sumLo = (csum - sum) + hi;
  csum = sum; frac1 += lo; frac2 += sumLo;
 }
 double h = m::sqrt(csum - 1.0 + (frac1 + frac2));
 const double hi = -h * h, lo = fmaD(-h, h, -hi);
 const double sum = csum + hi, sumLo = (csum - sum) + hi;
 csum = sum; frac1 += lo; frac2 += sumLo;
 const double x = csum - 1.0 + (frac1 + frac2);
 h += x / (2.0 * h);
 return h / scale;
}
template <int N> DK_HD inline double vectorNorm(double* vec) {
 double max = 0.0; bool nan = false;
 for (int i = 0; i < N; i++) { vec[i] = m::abs(vec[i]); nan = nan || m::isnan(vec[i]); if (vec[i] > max) max = vec[i]; }
 if (max == m::infinity<double>()) return max;
 if (nan) return m::nan<double>();
 if (max == 0.0 || N <= 1) return max;
 int maxE; frexpD(max, &maxE);
 if (maxE < -1023) {
  const double dblMin = 2.2250738585072014e-308;
  for (int i = 0; i < N; i++) vec[i] /= dblMin;
  return dblMin * vectorNormScaled<N>(vec, max / dblMin);
 }
 return vectorNormScaled<N>(vec, max);
}
DK_HD inline double pyhypot(double x, double y) { double v[2] = {x, y}; return vectorNorm<2>(v); }
DK_HD inline float pyhypot(float x, float y) { return m::hypot(x, y); }
// math.dist(p, q) on 2D points
template <class R> DK_HD inline R pydist(R px, R pz, R qx, R qz) { return pyhypot(px - qx, pz - qz); }

}  // namespace env
}  // namespace driftkernel
DK_ENV_END

#pragma once
// Single-source foundation: compiles as host C++17 (Real=double judge, or float) and as CUDA device code.
// Per-step code uses only these PODs; no allocation, STL containers, exceptions or virtual calls.
#include <cstdint>
#include <limits>
#if !defined(__CUDA_ARCH__)
#include <cmath>
#endif

#if defined(__CUDACC__) || defined(__CUDA__)
#define DK_HD __host__ __device__
#else
#define DK_HD
#endif

namespace driftkernel {

namespace m {
#if defined(__CUDA_ARCH__)
// Device: CUDA math library. Single precision uses the IEEE-rounded sqrt/div defaults; transcendentals differ
// from host libm by a few ulp (see docs/gpu.md).
#define DK_UNARY(name, fname) \
 DK_HD inline float name(float x) { return ::fname(x); } \
 DK_HD inline double name(double x) { return ::name(x); }
DK_UNARY(sin, sinf) DK_UNARY(cos, cosf) DK_UNARY(acos, acosf) DK_UNARY(asin, asinf) DK_UNARY(atan, atanf)
DK_UNARY(exp, expf) DK_UNARY(sqrt, sqrtf) DK_UNARY(floor, floorf) DK_UNARY(ceil, ceilf)
#undef DK_UNARY
DK_HD inline float abs(float x) { return ::fabsf(x); }
DK_HD inline double abs(double x) { return ::fabs(x); }
DK_HD inline float atan2(float y, float x) { return ::atan2f(y, x); }
DK_HD inline double atan2(double y, double x) { return ::atan2(y, x); }
DK_HD inline float hypot(float x, float y) { return ::hypotf(x, y); }
DK_HD inline double hypot(double x, double y) { return ::hypot(x, y); }
DK_HD inline float hypot(float x, float y, float z) { return ::norm3df(x, y, z); }
DK_HD inline double hypot(double x, double y, double z) { return ::norm3d(x, y, z); }
DK_HD inline float fmod(float x, float y) { return ::fmodf(x, y); }
DK_HD inline double fmod(double x, double y) { return ::fmod(x, y); }
DK_HD inline float ldexp(float x, int e) { return ::ldexpf(x, e); }
DK_HD inline double ldexp(double x, int e) { return ::ldexp(x, e); }
template <class R> DK_HD inline bool isnan(R x) { return ::isnan(x); }
template <class R> DK_HD inline bool isfinite(R x) { return ::isfinite(x); }
#else
using std::sin; using std::cos; using std::acos; using std::asin; using std::atan; using std::exp; using std::sqrt;
using std::floor; using std::ceil; using std::abs; using std::atan2; using std::hypot; using std::fmod; using std::ldexp;
template <class R> inline bool isnan(R x) { return std::isnan(x); }
template <class R> inline bool isfinite(R x) { return std::isfinite(x); }
#endif
// std::min/std::max argument order and NaN behaviour.
template <class R> DK_HD inline R min(R a, R b) { return (b < a) ? b : a; }
template <class R> DK_HD inline R max(R a, R b) { return (a < b) ? b : a; }
template <class T> DK_HD inline void swap(T& a, T& b) { T t = a; a = b; b = t; }
template <class R> DK_HD inline R infinity() { return R(1e300) * R(1e300); }
template <class R> DK_HD inline R nan() { return infinity<R>() - infinity<R>(); }
template <class R> DK_HD inline R epsilon();
template <> DK_HD inline double epsilon<double>() { return 2.220446049250313080847263336181640625e-16; }
template <> DK_HD inline float epsilon<float>() { return 1.1920928955078125e-7f; }
}  // namespace m

// Fixed-size POD array (std::array is not device-annotated).
template <class T, int N> struct Arr {
 T v[N];
 DK_HD T& operator[](int i) { return v[i]; }
 DK_HD const T& operator[](int i) const { return v[i]; }
 DK_HD T* begin() { return v; }
 DK_HD T* end() { return v + N; }
 DK_HD const T* begin() const { return v; }
 DK_HD const T* end() const { return v + N; }
 DK_HD T* data() { return v; }
 DK_HD const T* data() const { return v; }
 DK_HD static constexpr int size() { return N; }
 DK_HD void fill(const T& x) { for (int i = 0; i < N; i++) v[i] = x; }
};

// Device-usable optional with the subset of the std::optional interface used by the kernel and bindings.
template <class T> struct Opt {
 T value_{};
 bool has_ = false;
 DK_HD bool has_value() const { return has_; }
 DK_HD explicit operator bool() const { return has_; }
 DK_HD T& operator*() { return value_; }
 DK_HD const T& operator*() const { return value_; }
 DK_HD T* operator->() { return &value_; }
 DK_HD const T* operator->() const { return &value_; }
 DK_HD T value_or(const T& fallback) const { return has_ ? value_ : fallback; }
 DK_HD void reset() { has_ = false; value_ = T{}; }
 DK_HD Opt& operator=(const T& x) { value_ = x; has_ = true; return *this; }
 DK_HD static Opt some(const T& x) { Opt o; o.value_ = x; o.has_ = true; return o; }
};

enum class PhaseId : std::uint8_t { grip, trigger, slip, held, released, invalid };

// Drift phase. Device code compares against PhaseId; host adapters keep the former string interface.
struct Phase {
 PhaseId id = PhaseId::grip;
 Phase() = default;
 DK_HD constexpr Phase(PhaseId value) : id(value) {}
 DK_HD constexpr bool operator==(PhaseId value) const { return id == value; }
 DK_HD constexpr bool operator!=(PhaseId value) const { return id != value; }
 DK_HD constexpr bool operator==(const Phase& other) const { return id == other.id; }
 DK_HD constexpr bool operator!=(const Phase& other) const { return id != other.id; }
 // Host-only string interface (implicitly __host__ under CUDA).
 static PhaseId parse(const char* name) {
  const char* names[] = {"grip", "trigger", "slip", "held", "released"};
  for (int i = 0; i < 5; i++) {
   const char *a = names[i], *b = name;
   while (*a && *a == *b) { ++a; ++b; }
   if (!*a && !*b) return static_cast<PhaseId>(i);
  }
  return PhaseId::invalid;
 }
 Phase(const char* name) : id(parse(name)) {}
 template <class S, class = decltype(static_cast<const S*>(nullptr)->c_str())>
 Phase(const S& name) : id(parse(name.c_str())) {}
 const char* name() const {
  switch (id) {
   case PhaseId::grip: return "grip"; case PhaseId::trigger: return "trigger"; case PhaseId::slip: return "slip";
   case PhaseId::held: return "held"; case PhaseId::released: return "released"; default: return "invalid";
  }
 }
 bool operator==(const char* name) const { return id != PhaseId::invalid && id == parse(name); }
 bool operator!=(const char* name) const { return !(*this == name); }
};

// First failure wins; the host adapter rethrows it as std::invalid_argument with the historical message.
enum ErrCode : int {
 ErrNone = 0, ErrNonfinite, ErrSubtype, ErrPhase, ErrDirection, ErrCounter, ErrContactCount, ErrSpatial,
 ErrRayBudget, ErrRayLength, ErrRayDirection, ErrSubsteps, ErrCapacity
};
struct Err {
 int code = ErrNone;
 DK_HD void fail(int c) { if (code == ErrNone) code = c; }
 DK_HD explicit operator bool() const { return code != ErrNone; }
};
inline const char* errorMessage(int code) {
 switch (code) {
  case ErrNonfinite: return "Nonfinite simulation value";
  case ErrSubtype: return "Invalid boost or drift subtype";
  case ErrPhase: return "Invalid drift phase";
  case ErrDirection: return "Invalid state direction";
  case ErrCounter: return "Invalid state counter";
  case ErrContactCount: return "Invalid contact count";
  case ErrSpatial: return "Spatial coordinate outside supported bounds";
  case ErrRayBudget: return "Ray traversal budget exceeded";
  case ErrRayLength: return "Invalid ray length";
  case ErrRayDirection: return "Invalid ray direction";
  case ErrSubsteps: return "Contact substep budget exceeded";
  case ErrCapacity: return "Contact candidate capacity exceeded";
  default: return "No error";
 }
}

}  // namespace driftkernel

#pragma once
// Batched decision loop. Per-environment functions are DK_HD (one CUDA thread per environment); CornerBatch is the
// host container for the CPU builds (double judge-compatible, or float reference for the GPU).
//
// Layout: array of EnvSlot structs (AoS). The single-source kernel operates on whole State structs passed by value,
// so a thread loads its slot once per tick stage and writes it back; SoA would mean rewriting every kernel function
// against strided fields and losing the shared source with the CPU judge. The CUDA build can store the same slots
// word-interleaved (word w of env i at w*N+i) for coalesced loads without changing this code (see cuda/batch_env.cu).
#include "driftkernel/env/corner_env.hpp"
#include "driftkernel/kernel.hpp"
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

DK_ENV_BEGIN
namespace driftkernel {
namespace env {

template <class R> DK_HD void decisionBegin(EnvSlot<R>& e, const Shared<R>& g, const int* action, float* skillObs) {
 if (e.done || e.err) { e.err = e.err ? e.err : -1; e.inDecision = false; e.needSkill = false; return; }
 for (int k = 0; k < 5; k++) e.action[k] = action[k];
 e.reward = 0.; e.terminated = e.truncated = false; e.tick = 0; e.inDecision = true;
 tickA(e, g, skillObs);
}
// Consumes skill ticks for the state requested by the previous stage; returns true once the decision is final.
// deferExit leaves a pending exit valuation to a later exitPass (the CUDA build runs it as a separate kernel); the
// exit reward is the last addition of a successful decision either way.
template <class R> DK_HD bool decisionContinue(EnvSlot<R>& e, const Shared<R>& g, int ticks, float* skillObs, float* obs, bool deferExit = false) {
 if (!e.inDecision) return true;
 if (e.needSkill) { e.skillTicks = ticks; e.needSkill = false; }
 if (e.err) { e.inDecision = false; e.done = true; return true; }
 tickB(e, g);
 if (!e.terminated && !e.truncated && e.tick < kTicksPerDecision) { tickA(e, g, skillObs); return false; }
 e.inDecision = false;
 if (!deferExit) exitPass(e, g);
 e.done = e.terminated || e.truncated;
 if (!observe(e, g, obs) && !e.err) e.err = ErrNonfinite;
 return true;
}
template <class R> DK_HD void resetFinish(EnvSlot<R>& e, const Shared<R>& g, int ticks, float* obs) {
 if (e.needSkill) { e.skillTicks = ticks; e.needSkill = false; }
 if (!observe(e, g, obs) && !e.err) e.err = ErrNonfinite;
}

// Host containers (parsed in CUDA device passes too, never called from device code).
template <class R> struct CourseData {
 std::vector<R> center, inner, outer, s, edges, lengths, innerEdges, innerEdgeSq, outerEdges, outerEdgeSq, gateS, cornerS, cornerTurn;
 R length = 0, halfWidth = 0;
 CourseView<R> view() const {
  CourseView<R> v; v.n = static_cast<int>(lengths.size()); v.center = center.data(); v.inner = inner.data(); v.outer = outer.data();
  v.s = s.data(); v.edges = edges.data(); v.lengths = lengths.data(); v.innerEdges = innerEdges.data(); v.innerEdgeSq = innerEdgeSq.data();
  v.outerEdges = outerEdges.data(); v.outerEdgeSq = outerEdgeSq.data(); v.length = length; v.halfWidth = halfWidth;
  v.gateCount = static_cast<int>(gateS.size()); v.gateS = gateS.data(); v.cornerCount = static_cast<int>(cornerS.size());
  v.cornerS = cornerS.data(); v.cornerTurn = cornerTurn.data(); return v;
 }
};

template <class R> class CornerBatch {
public:
 CornerBatch(std::unique_ptr<ParamsT<R>> params, WorldData<R> world, CourseData<R> course, EnvConfig<R> cfg, StateT<R> initial,
             std::vector<StateT<R>> entries, std::vector<int> entryCorners, int count)
  : params_(std::move(params)), world_(std::move(world)), course_(std::move(course)), initial_(initial), entries_(std::move(entries)),
    entryCorners_(std::move(entryCorners)), slots_(count), obs_(static_cast<std::size_t>(count) * kObservations), reward_(count),
    terminated_(count), truncated_(count), need_(count), skillObs_(static_cast<std::size_t>(count) * kSkillObs), ticks_(count) {
  if (course_.cornerS.empty() || course_.cornerS.size() > static_cast<std::size_t>(kMaxCorners)) throw std::invalid_argument("Course needs 1-8 sharp corners");
  shared_.params = params_.get(); shared_.world = world_.view(false); shared_.course = course_.view(); shared_.cfg = cfg;
  // corner_value.ExitValue reference: flat straight from the initial state at the right-angle start speed, no nitro.
  StateT<R> reference = initial_; reference.groundContact.reset();
  reference.position = {0., 0.}; reference.heading = 0.; reference.velocity = {0., g().cfg.startSpeed};
  reference.trackHeight = 0.; reference.hasTrackHeight = true; reference.height = 0.; reference.verticalVelocity = 0.; reference.grounded = true;
  reference.pitch = 0.; reference.targetPitch = 0.; reference.roll = 0.; reference.hasRoll = true; reference.yawRate = 0.;
  reference.nitroStock = 0.; reference.nitroGauge = 0.; reference.nitroPending = 0.;
  int err = 0; shared_.cfg.referenceSeconds = exitSeconds(reference, R(0.), *params_, err);
  if (err) throw std::invalid_argument(errorMessage(err));
  shared_.cfg.failureEquivalentSeconds = R(20.) + shared_.cfg.referenceSeconds;
 }
 int size() const { return static_cast<int>(slots_.size()); }
 const Shared<R>& g() const { return shared_; }
 EnvSlot<R>& slot(int i) { return slots_.at(i); }
 const EnvSlot<R>& slot(int i) const { return slots_.at(i); }
 const StateT<R>& initial() const { return initial_; }
 int entryCount() const { return static_cast<int>(entries_.size()); }
 int entryCorner(int i) const { return entryCorners_.at(i); }
 void setRequireExit(int i, bool value) { slot(i).nextRequireExit = value && shared_.cfg.objective == ObjectiveCountersteerExit; }

 void resetEntry(int i, int entry, bool randomize, R shift, R turnDegrees) {
  if (entry < 0 || entry >= entryCount()) throw std::invalid_argument("Invalid corner-track entry index");
  resetFromEntry(slot(i), shared_, entries_[entry], entryCorners_[entry], entry, randomize, shift, turnDegrees);
  requestSkill(slots_[i], shared_, &skillObs_[static_cast<std::size_t>(i) * kSkillObs]); need_[i] = slots_[i].needSkill;
 }
 void resetCorner(int i, int corner, R startOffset, R lateral, R headingJitter) {
  if (corner < 0 || corner >= shared_.course.cornerCount) throw std::invalid_argument("Invalid right-angle corner index");
  resetAuthored(slot(i), shared_, initial_, corner, startOffset, lateral, headingJitter);
  requestSkill(slots_[i], shared_, &skillObs_[static_cast<std::size_t>(i) * kSkillObs]); need_[i] = slots_[i].needSkill;
 }
 void resetFinish(int i) {
  env::resetFinish(slot(i), shared_, ticks_[i], &obs_[static_cast<std::size_t>(i) * kObservations]); need_[i] = 0;
  check(i);
 }
 void stepBegin(const int* actions) {
  for (int i = 0; i < size(); i++) {
   decisionBegin(slots_[i], shared_, actions + 5 * i, &skillObs_[static_cast<std::size_t>(i) * kSkillObs]);
   need_[i] = slots_[i].needSkill; check(i);
  }
 }
 bool stepContinue() {
  bool all = true;
  for (int i = 0; i < size(); i++) {
   const bool final = decisionContinue(slots_[i], shared_, ticks_[i], &skillObs_[static_cast<std::size_t>(i) * kSkillObs],
                                       &obs_[static_cast<std::size_t>(i) * kObservations]);
   need_[i] = slots_[i].needSkill; all = all && final;
   reward_[i] = slots_[i].reward; terminated_[i] = slots_[i].terminated; truncated_[i] = slots_[i].truncated; check(i);
  }
  return all;
 }
 float* obs() { return obs_.data(); }
 R* reward() { return reward_.data(); }
 std::uint8_t* terminated() { return terminated_.data(); }
 std::uint8_t* truncated() { return truncated_.data(); }
 std::uint8_t* need() { return need_.data(); }
 float* skillObs() { return skillObs_.data(); }
 int* ticks() { return ticks_.data(); }
private:
 void check(int i) const {
  const int code = slots_[i].err;
  if (code > 0) throw std::runtime_error(std::string("Environment ") + std::to_string(i) + ": " + errorMessage(code));
  if (code < 0) throw std::runtime_error(std::string("Environment ") + std::to_string(i) + ": reset before stepping a finished corner");
 }
 std::unique_ptr<ParamsT<R>> params_;
 WorldData<R> world_;
 CourseData<R> course_;
 Shared<R> shared_;
 StateT<R> initial_;
 std::vector<StateT<R>> entries_;
 std::vector<int> entryCorners_;
 std::vector<EnvSlot<R>> slots_;
 std::vector<float> obs_;
 std::vector<R> reward_;
 std::vector<std::uint8_t> terminated_, truncated_, need_;
 std::vector<float> skillObs_;
 std::vector<int> ticks_;
};

}  // namespace env
}  // namespace driftkernel
DK_ENV_END

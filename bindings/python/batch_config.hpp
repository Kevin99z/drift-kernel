#pragma once
// Python dictionaries -> batched-environment inputs, shared by the CPU (_batch, _batch_f32) and CUDA (_batch_cuda)
// extensions so every backend starts from identical parameters, world, course, options and entry states.
#include "convert.hpp"
#include "driftkernel/env/batch.hpp"
#include <pybind11/numpy.h>

namespace batchcfg {
using namespace driftkernel::env;

template <class To, class From> StateT<To> convertState(const StateT<From>& s) {
 StateT<To> o;
 o.position = {static_cast<To>(s.position.x), static_cast<To>(s.position.z)};
 o.velocity = {static_cast<To>(s.velocity.x), static_cast<To>(s.velocity.z)};
 o.phase = s.phase; o.triggerType = static_cast<To>(s.triggerType); o.hasTrackHeight = s.hasTrackHeight; o.hasRoll = s.hasRoll;
#define DK_NUM(k) o.k = static_cast<decltype(o.k)>(s.k);  // Time clocks stay double
 DK_STATE_NUMBERS(DK_NUM)
#undef DK_NUM
 o.nitroCollisionCooldown = s.nitroCollisionCooldown;
#define DK_BOOL(k) o.k = s.k;
 DK_STATE_BOOLS(DK_BOOL)
#undef DK_BOOL
 if (s.groundContact) {
  const auto& g = *s.groundContact; GroundContactT<To> c;
  for (int i = 0; i < 3; i++) { c.normal[i] = static_cast<To>(g.normal[i]); c.targetUp[i] = static_cast<To>(g.targetUp[i]); c.lastGroundUp[i] = static_cast<To>(g.lastGroundUp[i]); }
  for (int i = 0; i < 4; i++) {
   c.travel[i] = static_cast<To>(g.travel[i]); c.deltaTravel[i] = static_cast<To>(g.deltaTravel[i]);
   if (g.points[i]) { V3T<To> p; for (int k = 0; k < 3; k++) p[k] = static_cast<To>((*g.points[i])[k]); c.points[i] = p; }
  }
  c.count = static_cast<To>(g.count); c.pendingLanding = g.pendingLanding; o.groundContact = c;
 }
 return o;
}

template <class R> std::vector<R> flat(py::handle value, std::size_t columns) {
 auto a = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(value);
 if (!a || (columns > 1 && (a.ndim() != 2 || static_cast<std::size_t>(a.shape(1)) != columns)) || (columns == 1 && a.ndim() != 1))
  throw py::value_error("Invalid course array shape");
 std::vector<R> out(static_cast<std::size_t>(a.size()));
 for (py::ssize_t i = 0; i < a.size(); i++) { const double x = a.data()[i]; if (!std::isfinite(x)) throw py::value_error("Course arrays must be finite"); out[i] = static_cast<R>(x); }
 return out;
}

template <class R> struct Inputs {
 std::unique_ptr<ParamsT<R>> params;
 WorldData<R> world;
 CourseData<R> course;
 EnvConfig<R> cfg;
 StateT<R> initial;
 std::vector<StateT<R>> entries;
 std::vector<int> corners;
 bool requireExit = false;
};

template <class R> Inputs<R> build(py::dict config, py::handle triangles, py::handle layers, py::dict course, py::dict options, py::list entries,
                                   py::list entryCorners) {
 Inputs<R> in;
 const Parameters parameters = parseParameters(config);
 const double dt = config.contains("dt") ? field(config, "dt") : 1. / 60;
 if (dt != 1. / 60) throw py::value_error("The corner environment runs physics at 60Hz");
 validate(parameters, dt);
 auto world = parseWorld(triangles, layers, py::list(), false);
 if (!world) throw py::value_error("The corner environment needs course triangles");
 State initial = config.contains("state") ? parseState(config["state"]) : State{};
 validateState(initial);
 CourseData<R>& c = in.course;
 c.center = flat<R>(course["center"], 2); c.inner = flat<R>(course["inner"], 2); c.outer = flat<R>(course["outer"], 2);
 c.s = flat<R>(course["s"], 1); c.edges = flat<R>(course["edges"], 2); c.lengths = flat<R>(course["lengths"], 1);
 c.innerEdges = flat<R>(course["inner_edges"], 2); c.innerEdgeSq = flat<R>(course["inner_edge_sq"], 1);
 c.outerEdges = flat<R>(course["outer_edges"], 2); c.outerEdgeSq = flat<R>(course["outer_edge_sq"], 1);
 c.gateS = flat<R>(course["gate_s"], 1); c.cornerS = flat<R>(course["corner_s"], 1); c.cornerTurn = flat<R>(course["corner_turn"], 1);
 c.length = static_cast<R>(number(course["length"])); c.halfWidth = static_cast<R>(number(course["half_width"]));
 const std::size_t n = c.lengths.size();
 if (n < 8 || c.center.size() != 2 * n || c.inner.size() != 2 * n || c.outer.size() != 2 * n || c.s.size() != n + 1 || c.edges.size() != 2 * n
     || c.innerEdges.size() != 2 * n || c.outerEdges.size() != 2 * n || c.innerEdgeSq.size() != n || c.outerEdgeSq.size() != n
     || c.gateS.empty() || c.cornerS.size() != c.cornerTurn.size() || c.cornerS.empty() || c.cornerS.size() > static_cast<std::size_t>(kMaxCorners))
  throw py::value_error("Inconsistent course arrays");
 EnvConfig<R>& cfg = in.cfg;
 const auto real = [&](const char* key) { return static_cast<R>(number(options[key])); };
 const auto integer = [&](const char* key) { return static_cast<int>(number(options[key])); };
 cfg.preset = integer("preset"); cfg.objective = integer("objective"); cfg.milestones = boolean(options["milestones"]);
 cfg.shapingWeight = real("shaping_weight"); cfg.exitMetres = real("exit_metres");
 cfg.colliderHalfX = real("collider_half_x"); cfg.colliderHalfZ = real("collider_half_z");
 cfg.skillVersion = integer("skill_version"); cfg.neutralTicks = integer("neutral_ticks"); cfg.maxHoldTicks = integer("max_hold_ticks");
 cfg.requiresNitro = boolean(options["requires_nitro"]);
 cfg.slipMin = real("slip_min"); cfg.slipMax = real("slip_max"); cfg.speedMin = real("speed_min"); cfg.speedMax = real("speed_max");
 cfg.yawMin = real("yaw_min"); cfg.yawMax = real("yaw_max");
 if (cfg.preset < 0 || cfg.preset > 2 || cfg.objective < 0 || cfg.objective > 1 || (cfg.skillVersion != 1 && cfg.skillVersion != 2)
     || cfg.neutralTicks < 1 || cfg.maxHoldTicks < 1)
  throw py::value_error("Invalid corner environment options");
 in.requireExit = boolean(options["require_exit"]);
 if (entries.size() != entryCorners.size()) throw py::value_error("Entry states and corners differ in length");
 for (std::size_t i = 0; i < entries.size(); i++) {
  State s = parseState(entries[i]); validateState(s); in.entries.push_back(convertState<R>(s));
  const int corner = static_cast<int>(number(entryCorners[i]));
  if (corner < 0 || static_cast<std::size_t>(corner) >= c.cornerS.size()) throw py::value_error("Entry corner outside the course");
  in.corners.push_back(corner);
 }
 in.params = resolveParameters<R>(parameters);
 in.world = world->data().template convert<R>();
 in.initial = convertState<R>(initial);
 return in;
}

inline const char* reasonName(int r) {
 switch (r) {
  case ReasonEscaped: return "escaped_track"; case ReasonRouteJump: return "invalid_route_jump"; case ReasonLap: return "lap_complete";
  case ReasonSegment: return "segment_complete"; case ReasonTimeLimit: return "time_limit"; case ReasonMissingExit: return "missing_countersteer_exit";
  default: return nullptr;
 }
}
inline py::object optional(bool has, double value) { return has ? py::object(py::float_(value)) : py::object(py::none()); }

// The keys of FrozenCornerEnv info that training reads, from one slot (values widened to Python floats).
template <class R> py::dict info(const EnvSlot<R>& e, const Shared<R>& g) {
 static const char* const components[CCount] = {"progress", "time", "no_nitro", "corner_drift", "corner_gather", "reverse", "collision", "finish",
                                                "failure", "racing_line", "drift_control", "drift_hold", "wall_near"};
 static const char* const milestones[MCount] = {"zone_drift", "apex_drag", "window", "qualified_call", "qualified_exit"};
 static const char* const stages[] = {"no_zone_drift", "no_apex_drag", "never_available", "available_not_called", "called_not_qualified",
                                      "qualified_not_finished", "complete"};
 const auto& p = *g.params; const auto& c = g.course;
 py::dict d;
 const char* reason = reasonName(e.reason);
 d["reason"] = reason ? py::object(py::str(reason)) : py::object(py::none());
 d["is_success"] = e.success; d["elapsed_seconds"] = static_cast<double>(e.elapsed); d["physics_steps"] = e.physicsSteps;
 d["progress_metres"] = static_cast<double>(e.ledgerPosition); d["credited_metres"] = static_cast<double>(e.ledgerHigh);
 d["gates_passed"] = e.gatesPassed; d["next_gate"] = e.nextGate;
 d["lap_seconds"] = optional(e.hasLapSeconds, e.lapSeconds); d["segment_seconds"] = optional(e.hasSegmentSeconds, e.segmentSeconds);
 d["finish_speed_kmh"] = optional(e.hasFinishSpeed, static_cast<double>(e.finishSpeedKmh)); d["segment_goal_metres"] = static_cast<double>(e.segmentGoal);
 d["target_corner_index"] = e.targetCorner; d["entry_index"] = e.entryIndex >= 0 ? py::object(py::int_(e.entryIndex)) : py::object(py::none());
 d["collisions"] = e.collisions; d["nitro_used"] = static_cast<double>(e.s.nitroUsed); d["small_boost_used"] = static_cast<double>(e.s.smallBoostUsed);
 py::dict comp, totals;
 for (int k = 0; k < CCount; k++) { comp[components[k]] = static_cast<double>(e.components[k]); totals[components[k]] = static_cast<double>(e.totals[k]); }
 totals["exit_constraint"] = static_cast<double>(e.constraintCost); totals["milestones"] = static_cast<double>(e.milestoneReward);
 totals["exit_value"] = static_cast<double>(e.exitValueReward);
 d["reward_components"] = comp; d["reward_totals"] = totals;
 py::list paid; for (int k = 0; k < c.cornerCount; k++) paid.append(static_cast<double>(e.paid[k]));
 d["corner_gather_tanks_rewarded"] = paid;
 d["nitro_inactive_seconds"] = -static_cast<double>(e.totals[CNoNitro]) / .25;
 d["nitro_active_seconds"] = pymax(0., static_cast<double>(e.elapsed) + static_cast<double>(e.totals[CNoNitro]) / .25);
 d["countersteer_calls"] = e.ctrl.calls; d["countersteer_completed"] = e.ctrl.completed; d["countersteer_qualified_exits"] = e.qualifiedExits;
 d["countersteer_rejected"] = e.ctrl.rejected; d["native_return_ticks"] = e.ctrl.nativeReturnTicks; d["require_countersteer_exit"] = e.requireExit;
 d["drag_seen_at_apex"] = e.dragSeen; d["nitro_collected"] = static_cast<double>(e.s.nitroCollected); d["zone_drift_seen"] = e.zoneDriftSeen;
 d["drag_seen_ever"] = e.dragSeenEver; d["window_ticks"] = e.windowTicks;
 py::list paidMilestones; for (int k = 0; k < e.milestoneCount; k++) paidMilestones.append(milestones[e.milestones[k]]);
 d["milestones_paid"] = paidMilestones; d["transition_stage"] = stages[transitionStage(e, e.success)];
 d["objective"] = g.cfg.objective == ObjectiveRace ? "race" : "countersteer_exit"; d["rapid_retriggers"] = e.rapidRetriggers;
 const R capacity = p.driftMaxGauge - p.driftGaugeMinus, carried = carriedTanks(e.s, capacity);
 d["nitro_gathered_bottles"] = static_cast<double>(e.s.nitroCollected + carried);
 d["exit_inventory_bottles"] = static_cast<double>(e.s.nitroStock + carried) + e.s.boostRemaining / p.time.boostDuration;
 d["exit_continuation_seconds"] = optional(e.hasExitContinuation, static_cast<double>(e.exitContinuation));
 d["equivalent_seconds"] = !e.success || !e.hasExitContinuation ? static_cast<double>(g.cfg.failureEquivalentSeconds)
                                                                : e.segmentSeconds + static_cast<double>(e.exitContinuation);
 d["shaping_weight"] = static_cast<double>(g.cfg.shapingWeight);
 d["countersteer_hold"] = e.ctrl.holdLeft; d["countersteer_neutral"] = e.ctrl.neutralLeft;
 return d;
}

}  // namespace batchcfg

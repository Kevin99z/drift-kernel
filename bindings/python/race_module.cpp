#include "race_io.hpp"
#include "driftkernel/race_batch.hpp"
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <chrono>

namespace {
using namespace pybind11::literals;

web::Revision revisionOf(const py::dict& config) {
 const auto commit = string(get(config,"masterCommit"));
 if (commit == "0b6686c45bf5ce70c17a236ad50cfe8ff3ef9b76") return web::Revision::current;
 if (commit == "92287712178716769e89496222a38461f7a7e51e") return web::Revision::wallGauge;
 if (commit == "7a246c8") return web::Revision::frozen;
 if (commit == "b9f7575") return web::Revision::wallYaw;
 throw py::value_error("Unknown race physics revision");
}

struct Scenario {
 Parameters parameters;
 std::unique_ptr<ParamsT<double>> resolved;
 web::ProfileValues profile;
 std::unique_ptr<World> world;
 explicit Scenario(const py::dict& config)
  : parameters(parseParameters(config)), profile(parameters,revisionOf(config)),
    world(parseWorld(get(config,"triangles"),get(config,"layers"),get(config,"assistRanges"),false)) {
  if (field(config,"dt") != web::dt || !world || world->geometry().empty()) throw py::value_error("Expected a 50 Hz static world");
  if (profile.revision != web::Revision::current) parameters.wallClearsDriftNitro = profile.revision==web::Revision::wallGauge;
  if(profile.revision==web::Revision::wallGauge || (profile.revision==web::Revision::current && config.contains("mechanisms"))) {
   for(const auto item:array(get(config,"mechanisms"))) {
    const auto m=object(item);
    const auto t=string(get(m,"type"));
    if(t!="spring" && t!="directionBoost" && t!="directionForce") throw py::value_error("Unsupported device");
    web::Mechanism data{};
    data.id=string(get(m,"id"));
    data.type=t=="spring"?web::MechanismType::spring:t=="directionBoost"?web::MechanismType::directionBoost:web::MechanismType::directionForce;
    data.center=vec(get(m,"center")); data.halfSize=vec(get(m,"halfSize"));
    auto q=array(get(m,"quaternion"));
    if (q.size()!=4) throw py::value_error("Expected 4 device quaternion components");
    for(int j=0;j<4;++j) data.quaternion[j]=number(q[j]);
    if(m.contains("velocity")) data.velocity=vec(get(m,"velocity"));
    if(m.contains("force")) data.force=vec(get(m,"force"));
    profile.mechanisms.push_back(data);
   }
  }
  validate(parameters,web::dt);
  resolved = resolveParameters<double>(parameters);
 }

 web::Result step(const web::Vehicle& initial, const web::Frame& frame) const {
  return web::step(initial, frame, *resolved, profile, *world);
 }
};

py::list trace(const py::dict& config, const py::dict& initial, const py::sequence& inputs, const py::object& anchors) {
 Scenario scenario(config);
 auto vehicle = readVehicle(initial);
 py::list result;
 const auto before = anchors.is_none() ? py::sequence{} : array(anchors);
 if (before && before.size() != inputs.size()) throw py::value_error("One anchor is required per input");
 for (py::size_t i = 0; i < inputs.size(); ++i) {
  if (before) vehicle = readVehicle(object(before[i]));
  auto r = scenario.step(vehicle, readFrame(object(inputs[i])));
  vehicle = r.state;
  auto telemetry = serializeTelemetry(r.telemetry);
  telemetry["frontAngle"] = r.frontAngle;
  using namespace pybind11::literals;
  result.append(py::dict("state"_a=writeVehicle(vehicle,scenario.profile.revision),"telemetry"_a=telemetry,"impact"_a=r.impact));
 }
 return result;
}
py::dict benchmark(const py::dict& config, const py::dict& initial, const py::sequence& inputs, int slots, int repeats) {
 if (slots < 1 || slots > 32 || repeats < 1) throw py::value_error("Invalid benchmark dimensions");
 Scenario scenario(config);
 const auto seed = readVehicle(initial);
 std::vector<web::Frame> frames;
 for (auto input : inputs) frames.push_back(readFrame(object(input)));
 std::vector<web::Vehicle> states(slots);
 py::list elapsed;
 double finalPosition = 0;
 for (int i = 0; i < repeats; ++i) {
  std::fill(states.begin(),states.end(),seed);
  const auto start = std::chrono::steady_clock::now();
  for (const auto& frame : frames) for (auto& state : states) state = scenario.step(state,frame).state;
  const auto end = std::chrono::steady_clock::now();
  elapsed.append(std::chrono::duration<double,std::milli>(end-start).count());
  finalPosition += states.back().physics.position.x;
 }
 using namespace pybind11::literals;
 return py::dict("milliseconds"_a=elapsed,"frames"_a=frames.size()*slots,"final_checksum"_a=finalPosition);
}

constexpr std::array<std::pair<const char*, web::Start>,8> standardStarts{{
 {"standard",{0,0}},{"lat+1.5",{1.5,0}},{"lat-1.5",{-1.5,0}},{"lat+3",{3,0}},{"lat-3",{-3,0}},
 {"head+0.03",{0,.03}},{"head-0.03",{0,-.03}},{"lat+1.5_head+0.03",{1.5,.03}}
}};

web::Start decodeStart(py::handle value) {
 if (py::isinstance<py::str>(value)) {
  const auto name = string(value);
  for (const auto& entry : standardStarts) if (name == entry.first) return entry.second;
 } else if (py::isinstance<py::dict>(value)) {
  const auto d = object(value);
  if (d.size() == 2 && d.contains("lateral_m") && d.contains("heading_rad")) {
   const web::Start start{field(d,"lateral_m"),field(d,"heading_rad")};
   if (std::abs(start.lateral) <= 2.8 && std::abs(start.heading) <= .028) return start;
  }
 }
 throw py::value_error("Unknown Bay start or invalid bounded training-grid perturbation");
}

V3 point(py::handle value) {
 const auto d = object(value);
 return {{field(d,"x"),field(d,"y"),field(d,"z")}};
}

web::Gate readGate(py::handle value) {
 const auto d = object(value);
 web::Gate g{point(get(d,"a")),point(get(d,"b")),vec2(get(d,"forward")),{}};
 if (d.contains("heightReference")) g.heightReference = field(d,"heightReference");
 return g;
}

std::vector<double> numbers(py::handle value) {
 std::vector<double> result;
 for (auto x : array(value)) result.push_back(number(x));
 return result;
}

web::Bay readBay(const py::dict& config) {
 const auto spawn = object(get(config,"spawn"));
 const auto course = object(get(config,"course"));
 const auto route = object(get(config,"route"));
 web::Course c;
 for (auto g : array(get(course,"gates"))) c.gates.push_back(readGate(g));
 for (auto g : array(get(course,"finishes"))) c.finishes.push_back(readGate(g));
 c.finish = readGate(get(course,"finish"));
 const double lapCount = field(course,"lapCount");
 const bool space=revisionOf(config)==web::Revision::wallGauge ||
                  (revisionOf(config)==web::Revision::current && config.contains("previewData"));
 if (lapCount != (space?1:2)) throw py::value_error("Unexpected lap count");
 c.lapCount = int(lapCount);

 web::Route r;
 for (auto entry : array(get(route,"sections"))) {
  const auto q = object(entry);
  r.sections.push_back({point(get(q,"center")),point(get(q,"left")),point(get(q,"right"))});
 }
 for (auto entry : array(get(route,"bends"))) {
  const auto q = object(entry);
  r.bends.push_back({field(q,"entry"),field(q,"exit"),field(q,"turn")});
 }
 if(space) {
  auto section=[](py::handle item){
   auto q=object(item);
   return web::Section{point(get(q,"center")),point(get(q,"left")),point(get(q,"right"))};
  };
  for(const auto item:array(get(route,"arms"))) {
   auto a=object(item);
   web::Arm arm{string(get(a,"id")),field(a,"start"),field(a,"end"),field(a,"length"),boolean(get(a,"hint")),{}};
   for(auto v:array(get(a,"bends"))){
    auto b=object(v);arm.bends.push_back({field(b,"entry"),field(b,"exit"),field(b,"turn")});
   }
   r.arms.push_back(std::move(arm));
  }
  for(const auto item:array(get(route,"segments"))) {
   auto a=object(item);
   r.arcs.push_back({section(get(a,"a")),section(get(a,"b")),field(a,"start"),field(a,"end"),field(a,"heading"),field(a,"nextHeading"),
                     a.contains("branch")?string(get(a,"branch")):"",boolean(get(a,"preferred"))});
  }
 }
 r.distances = numbers(get(route,"distances"));
 r.headings = numbers(get(route,"headings"));
 r.gateS = numbers(get(route,"gateS"));
 r.origin = field(config,"origin");
 const auto collider = object(get(config,"collider"));
 return web::Bay({point(spawn),field(spawn,"heading")},std::move(c),std::move(r),vec(get(collider,"effectiveCenter")));
}

py::dict row(const web::Race& r, unsigned cap) {
 const auto& s = r.car.physics;
 auto pose = py::dict("x"_a=s.position.x,"y"_a=s.trackHeight+s.height,"z"_a=s.position.z,"heading"_a=s.heading,
  "velocity_x"_a=s.velocity.x,"velocity_z"_a=s.velocity.z,"velocity_y"_a=s.verticalVelocity,"yaw_rate"_a=s.yawRate,
  "speed_mps"_a=std::hypot(s.velocity.x,s.velocity.z),"slip_rad"_a=r.telemetry.slipAngle,
  "phase"_a=s.phase.name(),"drift_direction"_a=s.driftDirection,"drift_time_s"_a=s.driftTime,
  "total_drift_time_s"_a=s.totalDriftTime,"drift_drag_time_s"_a=s.postDriftDragTime,"grounded"_a=s.grounded,
  "force_path"_a=false,"pitch"_a=s.pitch,"roll"_a=s.roll,"nitro_stock"_a=s.nitroStock,"nitro_used"_a=s.nitroUsed,
  "nitro_collected"_a=s.nitroCollected,"nitro_gauge"_a=s.nitroGauge,"nitro_pending"_a=s.nitroPending,
  "boost_s"_a=s.boostRemaining,"small_boost_s"_a=s.smallBoostRemaining,"small_boost_used"_a=s.smallBoostUsed,
  "small_boost_chain"_a=s.smallBoostChain,"small_boost_ready_s"_a=s.smallBoostReadyRemaining,
  "start_boost_s"_a=s.startBoostRemaining,"start_boost_used"_a=s.startBoostUsed);
 const bool capped = !r.finished && r.ticks >= cap;
 py::object reason = py::none();
 if (r.finished || capped) reason = py::str(r.finished ? "finish" : "cap");
 return py::dict("dt"_a=web::dt,"progress_m"_a=r.progress,"elapsed_s"_a=r.elapsed,"wall_contacts"_a=r.wallContacts,
  "laps"_a=r.laps.size(),"lap_times_s"_a=r.laps,"gate"_a=r.gate,"checkpoints_skipped"_a=r.skipped,
  "race_ticks"_a=r.ticks,"terminated"_a=r.finished,"truncated"_a=capped,"finished"_a=r.finished,"reason"_a=reason,
  "route_s"_a=r.projection.s,"lateral_m"_a=r.projection.lateral,"route_window"_a=r.window,"pose"_a=pose);
}

py::dict frameDict(const web::Frame& f) {
 const auto& i = f.held;
 auto result = py::dict("throttle"_a=i.throttle,"brake"_a=i.brake,"steer"_a=i.steer,"drift"_a=i.drift,
  "boost"_a=i.boost,"smallBoost"_a=i.smallBoost);
 if (f.driftReleaseSteer) result["driftReleaseSteer"] = *f.driftReleaseSteer;
 if (f.lastRealSteer) result["lastRealSteer"] = *f.lastRealSteer;
 if (f.commandsSampled) {
  py::list commands;
  for (int j=0;j<f.commandCount;++j) {
   const auto command=f.commands[j];
   commands.append(command==web::BoostCommand::brake ? "brake" : command==web::BoostCommand::nitro ? "boost" : "smallBoost");
  }
  result["boostCommands"] = commands;
 }
 return result;
}

struct Slot {
 web::Race race;
 py::object start;
};

struct SnapshotIdentity {
 std::string configHash;
 unsigned cap;

 bool operator==(const SnapshotIdentity& other) const {
  return configHash == other.configHash && cap == other.cap;
 }
};

std::string snapshotConfigHash(const py::dict& config) {
 const auto canonical = py::module_::import("json").attr("dumps")(
  config,"sort_keys"_a=true,"separators"_a=py::make_tuple(",",":"),"allow_nan"_a=false);
 return py::cast<std::string>(py::module_::import("hashlib").attr("sha256")(
  canonical.attr("encode")("utf-8")).attr("hexdigest")());
}

class PirateSnapshot {
 friend class PirateBatch;
 std::shared_ptr<const SnapshotIdentity> identity_;
 Slot slot_;

 PirateSnapshot(std::shared_ptr<const SnapshotIdentity> identity,const Slot& slot)
  : identity_(std::move(identity)),slot_(slot) {}
};

#include "space_preview.hpp"

class PirateBatch {
 std::unique_ptr<SpacePreview> preview_;
 int width() const {return preview_?530:web::observationSize;}
 void observe(const web::Race& race, float* data) {
  bay_.observe(race,*scenario_.resolved,data,scenario_.world.get());
  if(preview_) preview_->fill(race,*scenario_.world,data+web::observationSize);
 }
 Scenario scenario_;
 web::Bay bay_;
 std::vector<Slot> slots_;
 unsigned cap_;
 std::shared_ptr<const SnapshotIdentity> snapshotIdentity_;
 py::dict hello_;

 std::vector<unsigned> ids(const py::sequence& requested) const {
  if (requested.empty() || requested.size() > slots_.size()) throw py::value_error("Invalid slot IDs");
  std::vector<unsigned> result;
  std::uint32_t seen = 0;
  for (auto value : requested) {
   const auto n = number(value);
   if (!integer(n,0,slots_.size()-1)) throw py::value_error("Invalid slot ID");
   const unsigned id = static_cast<unsigned>(n);
   if (seen & (1u << id)) throw py::value_error("Duplicate slot ID");
   seen |= 1u << id;
   result.push_back(id);
  }
  return result;
 }

 py::dict slotRow(const Slot& slot, unsigned id, int ticks) const {
  auto result = row(slot.race,cap_);
  if(preview_) {
   const auto& race=slot.race;
   const auto& car=race.car;
   const auto& s=car.physics;
   if(!race.projection.branch.empty()) result["route_branch"]=race.projection.branch;
   result["mechanism_count"]=int(s.trackMechanismCount);
   result["spring_entry_count"]=car.springEntryCount;
   result["last_mechanism"]=py::none();
   if(car.lastMechanism) result["last_mechanism"]=*car.lastMechanism==web::MechanismType::spring?"spring":
      *car.lastMechanism==web::MechanismType::directionBoost?"directionBoost":"directionForce";
   auto pose=object(result["pose"]);
   pose["nitro_used"]=int(s.nitroUsed);pose["nitro_collected"]=int(s.nitroCollected);
   pose["surface_height"]=s.height;pose["air_time"]=s.airTime;
   pose["wheel_contacts"]=s.groundContact?s.groundContact->count:0;
   pose["last_drift_was_broken"]=s.lastDriftWasBroken;pose["trigger_type"]=int(s.triggerType);
  }
  result["id"] = id;
  result["start"] = py::isinstance<py::dict>(slot.start) ? slot.start.attr("copy")() : slot.start;
  result["mask"] = web::Bay::actionMask(slot.race);
  result["physical_ticks"] = ticks;
  return result;
 }

 py::dict publishRestored(const std::vector<unsigned>& selected,std::vector<Slot>& next) {
  py::list rows;
  py::array_t<float> output({static_cast<py::ssize_t>(selected.size()),py::ssize_t(width())});
  for (std::size_t i=0;i<selected.size();++i) {
   observe(next[i].race,output.mutable_data(i));
   rows.append(slotRow(next[i],selected[i],0));
  }
  auto reply = py::dict("rows"_a=rows,"obs"_a=output);
  for (std::size_t i=0;i<selected.size();++i) slots_[selected[i]] = std::move(next[i]);
  return reply;
 }

public:
 PirateBatch(const py::dict& config,int slots,unsigned maxTicks)
  : scenario_(config), bay_(readBay(config)), cap_(maxTicks) {
  if (slots < 1 || slots > 32 || maxTicks == 0) throw py::value_error("Invalid slot count or cap");
  snapshotIdentity_ = std::make_shared<const SnapshotIdentity>(SnapshotIdentity{snapshotConfigHash(config),cap_});
  slots_.resize(slots);
  if(scenario_.profile.revision==web::Revision::wallGauge ||
     (scenario_.profile.revision==web::Revision::current && config.contains("previewData"))){
   preview_=std::make_unique<SpacePreview>(object(get(config,"previewData")),scenario_.profile);
   hello_=py::module_::import("copy").attr("deepcopy")(get(config,"hello"));
   hello_["slots"]=slots;hello_["max_race_ticks"]=maxTicks;
   hello_["backend"]="cpp-space-web50-v1";
   return;
  }
  py::list starts;
  for (const auto& entry : standardStarts) starts.append(entry.first);
  const auto route = object(get(config,"route"));
  const auto distances = array(get(route,"distances"));
  hello_ = py::dict(
   "protocol"_a="pirate-web50-v1","master_commit"_a=get(config,"masterCommit"),"physics_revision"_a=get(config,"physicsRevision"),
   "track"_a="pirate-r01-bn","laps"_a=2,"gates"_a=31,"physics_hz"_a=50,"dt"_a=web::dt,"slots"_a=slots,
   "max_race_ticks"_a=maxTicks,"observation_size"_a=web::observationSize,"mask_actions"_a=web::actionCount,
   "finish_progress_m"_a=bay_.total(),"route_length_m"_a=distances[distances.size()-1],"spawn_route_s"_a=get(config,"origin"),
   "bends"_a=get(route,"bends"),"gate_route_s"_a=get(route,"gateS"),"start_ids"_a=starts,
   "training_perturbation_bounds"_a=py::dict("lateral_m"_a=2.8,"heading_rad"_a=.028),
   "asset_sha256"_a=get(config,"assetHashes"),"kart"_a="orbit","kart_id"_a=scenario_.parameters.kartId,
   "rear_wing"_a=true,"use_orbit_override"_a=false,"smart_assist"_a=false,
   "flying_pet"_a=py::dict("enabled"_a=true,"duration"_a=4),"auto_forward"_a=true,"normal_nitro"_a=true,
   "parameters"_a=get(config,"parameters"),"observation_contract"_a="legacy186-web50-adapter-v1",
   "wall_counter"_a="one positive Experiment.lastImpact contact per native tick");
  hello_ = py::module_::import("copy").attr("deepcopy")(hello_);
 }

 py::dict describe() const { return py::module_::import("copy").attr("deepcopy")(hello_); }

 py::dict reset(const py::sequence& idsInput,const py::sequence& starts) {
  const auto selected = ids(idsInput);
  if (selected.size() != starts.size()) throw py::value_error("Invalid Bay starts");
  std::vector<Slot> next;
  next.reserve(selected.size());
  for (std::size_t i=0;i<selected.size();++i) {
   const auto start = starts[i];
   auto race = bay_.reset(decodeStart(start),*scenario_.world,*scenario_.resolved);
   auto stored = py::isinstance<py::dict>(start) ? start.attr("copy")() : py::reinterpret_borrow<py::object>(start);
   next.push_back({std::move(race),std::move(stored)});
  }
  return publishRestored(selected,next);
 }

 std::vector<PirateSnapshot> snapshot(const py::sequence& idsInput) const {
  const auto selected = ids(idsInput);
  std::vector<PirateSnapshot> result;
  result.reserve(selected.size());
  for (const auto id : selected) {
   const auto& slot = slots_[id];
   if (!slot.start) throw py::value_error("Cannot capture an unused Bay slot");
   result.push_back(PirateSnapshot(snapshotIdentity_,slot));
  }
  return result;
 }

 py::dict restore(const py::sequence& idsInput,const py::sequence& snapshots) {
  const auto selected = ids(idsInput);
  if (selected.size() != snapshots.size()) throw py::value_error("One snapshot is required per Bay slot");
  std::vector<Slot> next;
  next.reserve(selected.size());
  for (auto value : snapshots) {
   if (!py::isinstance<PirateSnapshot>(value)) throw py::type_error("Expected an opaque PirateSnapshot");
   const auto& image = py::cast<const PirateSnapshot&>(value);
   if (!(*snapshotIdentity_ == *image.identity_))
    throw py::value_error("Incompatible Bay snapshot configuration or tick cap");
   next.push_back(image.slot_);
  }
  return publishRestored(selected,next);
 }

 py::dict step(const py::sequence& idsInput,const py::sequence& actions,const py::sequence& holds,bool trace,bool strict,py::object assist,py::object realized) {
  const auto selected = ids(idsInput);
  if (selected.size() != actions.size() || selected.size() != holds.size()) throw py::value_error("Invalid Bay actions or holds");
  std::vector<bool> enabled(selected.size(),false);
  const bool assay = !assist.is_none();
  const bool replay = !realized.is_none();
  if (replay && assay) throw py::value_error("Use either macro assist or realized frame replay");
  if (assay || replay) {
   const auto bits = py::cast<py::sequence>(assay ? assist : realized);
   if (bits.size()!=selected.size()) throw py::value_error("One release assist bit per slot required");
   for (std::size_t i=0;i<selected.size();++i) {
    if (!py::isinstance<py::bool_>(bits[i])) throw py::value_error("Release assist must be boolean");
    enabled[i]=py::cast<bool>(bits[i]);
   }
  }
  std::vector<int> codes, ticks;
  std::vector<Slot> next;
  next.reserve(selected.size());
  for (std::size_t i=0;i<selected.size();++i) {
   const auto action = number(actions[i]), hold = number(holds[i]);
   if (!integer(action,0,web::actionCount-1) || !integer(hold,1,3)) throw py::value_error("Invalid Bay action or hold");
   if (replay && hold!=1) throw py::value_error("One physical frame per realized input");
   const auto& slot = slots_[selected[i]];
   if (!slot.start || slot.race.finished || slot.race.ticks >= cap_) throw py::value_error("Reset terminal or unused Bay slot");
   if (strict && !(web::Bay::actionMask(slot.race) & (1u << int(action)))) throw py::value_error("Requested class is masked");
   codes.push_back(int(action));
   ticks.push_back(int(hold));
   next.push_back(slot);
  }
  py::list rows, traces, opportunities, applications, packed;
  py::array_t<float> output({static_cast<py::ssize_t>(selected.size()),py::ssize_t(width())});
  for (std::size_t i=0;i<selected.size();++i) {
   auto& race = next[i].race;
   py::list frames;
   int count = 0, eligible = 0, applied = 0;
   std::string tape;
   for (;count<ticks[i]&&!race.finished&&race.ticks<cap_;++count) {
    bool opportunity = false;
    if (replay) bay_.tickRealized(race,codes[i],enabled[i],*scenario_.world,*scenario_.resolved,scenario_.profile);
    else opportunity = bay_.tickWithReleaseAssist(race,codes[i],enabled[i],*scenario_.world,*scenario_.resolved,scenario_.profile);
    const bool used = enabled[i] && opportunity;
    eligible += opportunity;
    applied += used;
    if (assay) tape.push_back(static_cast<char>(codes[i] | (enabled[i]?32:0) | (opportunity?64:0) | (used?128:0)));
    if (trace) {
     auto event = row(race,cap_);
     event["requested_action"] = codes[i];
     {
      event["last_drift_was_broken"]=static_cast<bool>(race.car.physics.lastDriftWasBroken);
      event["trigger_type"]=static_cast<int>(race.car.physics.triggerType);
      event["assist_enabled"]=assay && enabled[i]; event["assist_available"]=opportunity; event["assist_applied"]=used;
     }
     event["native_input"] = frameDict(race.frame);
     event["wall_impact_mps"] = race.impact;
     frames.append(event);
    }
   }
   observe(race,output.mutable_data(i));
   rows.append(slotRow(next[i],selected[i],count));
   if (trace) traces.append(frames);
   if (assay) { opportunities.append(eligible); applications.append(applied); packed.append(py::bytes(tape)); }
  }
  for (std::size_t i=0;i<selected.size();++i) slots_[selected[i]] = std::move(next[i]);
  auto result = py::dict("rows"_a=rows,"obs"_a=output);
  if (trace) result["traces"] = traces;
  if (assay) {
   result["opportunity_frames"]=opportunities; result["applied_frames"]=applications; result["packed_frames"]=packed;
  }
  return result;
 }
};

}

PYBIND11_MODULE(_web50, m) {
 m.def("trace", &trace, "config"_a,"initial"_a,"inputs"_a,"anchors"_a=py::none());
 m.def("benchmark_physics", &benchmark);
 py::class_<PirateSnapshot>(m, "PirateSnapshot");
 py::class_<PirateBatch>(m, "RaceBatch")
  .def(py::init<const py::dict&,int,unsigned>(), "config"_a,"slots"_a=16,"max_ticks"_a=12000)
  .def("describe", &PirateBatch::describe)
  .def("reset", &PirateBatch::reset)
  .def("snapshot", &PirateBatch::snapshot, "ids"_a)
  .def("restore", &PirateBatch::restore, "ids"_a, "snapshots"_a)
  .def("step", &PirateBatch::step, "ids"_a,"actions"_a,"holds"_a,"trace"_a=false,"strict"_a=true,"assist"_a=py::none(),"realized"_a=py::none());
 m.attr("PirateBatch") = m.attr("RaceBatch");  // Older training scripts.
}

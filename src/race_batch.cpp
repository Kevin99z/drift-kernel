#include "driftkernel/race_batch.hpp"

namespace driftkernel::race {
namespace {

constexpr std::array<int, 5> actionSteer{{-1, 0, 1, -1, 1}};

V3 position(const State& s) {
 return {{s.position.x, s.trackHeight + s.height, s.position.z}};
}

double wrap(double angle) {
 return std::fmod(std::fmod(angle, 2 * pi) + 3 * pi, 2 * pi) - pi;
}

V3 lerp(V3 a, V3 b, double fraction) {
 for (unsigned i = 0; i < a.size(); ++i) a[i] += (b[i] - a[i]) * fraction;
 return a;
}

Opt<double> crossing(const Gate& g, const V3& a, const V3& b, const World& world) {
 const double cx = (g.a[0] + g.b[0]) / 2, cz = (g.a[2] + g.b[2]) / 2;
 const double prev = (a[0] - cx) * g.forward.x + (a[2] - cz) * g.forward.z;
 const double next = (b[0] - cx) * g.forward.x + (b[2] - cz) * g.forward.z;
 if (!(prev < 0 && next >= 0)) return {};
 const double fraction = -prev / (next - prev);
 const auto point = lerp(a, b, fraction);
 const double dx = g.b[0] - g.a[0], dz = g.b[2] - g.a[2], length = dx * dx + dz * dz;
 if (length < 1e-8) return {};
 const double u = ((point[0] - g.a[0]) * dx + (point[2] - g.a[2]) * dz) / length;
 if (u < 0 || u > 1) return {};
 const double y = g.a[1] + (g.b[1] - g.a[1]) * u, reference = g.heightReference.value_or(y);
 const double low = std::min(y, reference), high = std::max(y, reference);
 if (point[1] < low - 3) return {};
 if (point[1] > high + 3) {
  const auto road = world.raycastRoad({{point[0],point[1] + .1,point[2]}}, {{0,-1,0}}, std::max(0.0, point[1] - low) + 3.1, true);
  if (!road || road->point[1] < low - 3 || road->point[1] > high + 3) return {};
 }
 return Opt<double>::some(fraction);
}

struct Keys {
 int steer, lastRealSteer;
 bool drift, brake, boost;
 void publish(Race& r) const {
  r.steer=steer; r.lastRealSteer=lastRealSteer; r.drift=drift; r.brake=brake; r.boost=boost;
 }
};

Frame controls(Keys& r, int action, bool neutralDrift) {
 Frame frame;
 const int steer = neutralDrift ? 0 : actionSteer[action / 4];
 const bool steerChanged = steer != r.steer;
 const bool drift = neutralDrift || action >= 12, brake = (action & 2) != 0, boost = !(action & 1);
 // The bridge releases A/D before I. The I-up event sees the last
 // setter on a steering release, before the opposite key is pressed.
 if (steerChanged && r.steer != 0) {
  r.lastRealSteer = r.steer;
  r.steer = 0;
 }
 if (r.drift && !drift) frame.driftReleaseSteer = r.steer != 0 ? r.steer : r.lastRealSteer;
 if (steerChanged && steer != 0) {
  r.lastRealSteer = r.steer;
  r.steer = steer;
 }
 if (brake && !r.brake) {
  frame.commandsSampled = true;
  frame.commands[frame.commandCount++] = BoostCommand::brake;
 }
 if (boost && !r.boost) {
  frame.commandsSampled = true;
  if (!brake) frame.commands[frame.commandCount++] = BoostCommand::nitro;
 }
 frame.held = {true, brake, steer, drift, boost, false};
 frame.lastRealSteer = r.lastRealSteer;
 r.drift = drift;
 r.brake = brake;
 r.boost = boost;
 return frame;
}

}  // namespace

Bay::Bay(TrackStart start, Course course, Route route, V3 effectiveCenter)
 : start_(start), course_(std::move(course)), route_(std::move(route)), effectiveCenter_(effectiveCenter) {
 const auto size = route_.sections.size();
 const bool open=!route_.arcs.empty();
 if (course_.lapCount != (open?1:2) || course_.gates.size() != (open?56:31) || course_.finishes.empty() ||
     size < 8 || route_.headings.size() != size-open || route_.distances.size() != size + 1-open ||
     route_.gateS.size() != course_.gates.size() || route_.distances.front() != 0 ||
     route_.origin < 0 || route_.origin >= route_.length())
  throw std::invalid_argument("Invalid sealed Bay race geometry");
 for (std::size_t i = 0; i < size-open; ++i)
  if (route_.distances[i + 1] - route_.distances[i] < 1e-6) throw std::invalid_argument("Degenerate route segment");
 double previous = 0;
 for (const double s : route_.gateS) {
  if (s <= previous || s >= route_.length()) throw std::invalid_argument("Unordered route gate distances");
  previous = s;
 }
}

int Bay::segment(double s) const {
 return static_cast<int>(std::upper_bound(route_.distances.begin() + 1, route_.distances.end() - 1, s) - route_.distances.begin() - 1);
}

Bay::Sample Bay::sample(double s,const std::string& arm) const {
 if (!arm.empty()) {
  for (const auto& a:route_.arcs) {
   if (a.branch!=arm || s<a.start || s>a.end) continue;
   const double t=(s-a.start)/(a.end-a.start);
   return {{lerp(a.a.center,a.b.center,t),lerp(a.a.left,a.b.left,t),lerp(a.a.right,a.b.right,t)},
           a.heading+wrap(a.nextHeading-a.heading)*t};
  }
 }
 const double length = route_.length(), phase = !route_.arcs.empty() ? std::clamp(s,0.,length) : std::fmod(std::fmod(s, length) + length, length);
 const int i = segment(phase), j = (i + 1) % route_.sections.size();
 const double t = (phase - route_.distances[i]) / (route_.distances[i + 1] - route_.distances[i]);
 const auto& a = route_.sections[i];
 const auto& b = route_.sections[j];
 return {{lerp(a.center,b.center,t),lerp(a.left,b.left,t),lerp(a.right,b.right,t)},
         route_.headings[i] + wrap((j<int(route_.headings.size())?route_.headings[j]:route_.headings[i]) - route_.headings[i]) * t};
}

Projection Bay::project(const Race& race, int previousSection) const {
 const V3 s = position(race.car.physics);
 const double length = route_.length();
 const double lo = race.gate ? route_.gateS[race.gate - 1] : 0;
 const double hi = race.gate < static_cast<int>(route_.gateS.size()) ? route_.gateS[race.gate] : length;
 const bool open=!route_.arcs.empty();
 if (open) {
  for(const auto& a:route_.arms) if(a.end>=lo-90 && a.start<=hi+90) {
   const V3 d = race.lastPoint ? V3{{s[0]-(*race.lastPoint)[0],s[1]-(*race.lastPoint)[1],s[2]-(*race.lastPoint)[2]}} : V3{};
   return graphProject(s,race.car.physics.heading,lo,hi,previousSection<0?nullptr:&race.projection,
                       std::hypot(d[0],d[1],d[2]));
  }
 }
 const int start = previousSection < 0 ? segment(lo) : previousSection;
 const int n = static_cast<int>(route_.headings.size());
 double bestCost = std::numeric_limits<double>::infinity();
 Projection best{};
 for (int off = -7; off <= n - 8; ++off) {
  const int i = (start + off + n) % n;
  const double routeS = route_.distances[i];
  if (!(routeS >= lo - 90 && routeS <= hi + 90) && !(!open && race.gate == 0 && routeS >= length - 65)) continue;
  const int j = (i + 1) % int(route_.sections.size());
  const auto& a = route_.sections[i].center;
  const auto& b = route_.sections[j].center;
  const double dx = b[0] - a[0], dz = b[2] - a[2], segmentLength = route_.distances[i + 1] - routeS;
  const double t = std::clamp(((s[0] - a[0]) * dx + (s[2] - a[2]) * dz) / (segmentLength * segmentLength), 0.0, 1.0);
  const V3 q = lerp(a,b,t);
  const double ex = s[0] - q[0], ey = s[1] - q[1], ez = s[2] - q[2];
  const double cost = ex * ex + ez * ez + std::min(ey * ey * 2, 3600.0);
  if (cost >= bestCost) continue;
  const double heading = route_.headings[i] + wrap((j<int(route_.headings.size())?route_.headings[j]:route_.headings[i]) - route_.headings[i]) * t;
  best = {routeS + t * segmentLength, heading, ex * std::cos(heading) - ez * std::sin(heading), q[1], i};
  bestCost = cost;
 }
 if (!std::isfinite(bestCost)) throw std::runtime_error("No in-range Bay projection candidates");
 return best;
}

#include "race_space.inc"
void Bay::updateRoute(Race& r, const World& world) const {
 if(!route_.arcs.empty()){ updateOpen(r,world); return; }
 r.projection = project(r, r.projection.section);
 const double lapLength = route_.length(), phase = r.projection.s;
 const double section = r.gate == 0 && phase > lapLength - 65 ? phase - lapLength : phase;
 const double distance = r.laps.size() * lapLength + section;
 r.progress = r.finished ? total() : std::clamp(distance - route_.origin, -90.0, total());
 const int window = static_cast<int>(std::max(0.0, distance) / 400);
 if (window != r.window) {
  r.window = window;
  r.windowStart = r.elapsed;
 }
}

Race Bay::reset(Start start, const World& world, const ParamsT<double>& p) const {
 Race r;
 auto& s = r.car.physics;
 s.position = {start_.position[0] + std::cos(start_.heading) * start.lateral,
               start_.position[2] - std::sin(start_.heading) * start.lateral};
 s.heading = start_.heading + start.heading;
 s.trackHeight = start_.position[1];
 s.hasTrackHeight = true;
 Err error;
 const auto surface = core::worldSurfaceAt(world.view(), s, error);
 if (error || (start.lateral != 0 && (!surface || std::abs(surface->height - s.trackHeight) > 2)))
  throw std::invalid_argument("Perturbed grid start is not on its legitimate surface");
 if (surface) s.trackHeight = surface->height;
 const double capacity = p.driftMaxGauge - p.driftGaugeMinus;
 s.nitroGauge = std::min(capacity, .7 * capacity);
 core::triggerStartBoost(s, p);
 r.projection = project(r, -1);
 r.window = static_cast<int>(r.projection.s / 400);
 updateRoute(r,world);
 return r;
}

void Bay::advanceTime(Race& r, const V3& before, const World& world) const {
 const V3 after = position(r.car.physics);
 struct Event { double fraction; int index; };
 std::vector<Event> events;
 const int finish = static_cast<int>(course_.gates.size());
 for (int i = r.gate; i < finish; ++i) {
  if (const auto t = crossing(course_.gates[i],before,after,world)) events.push_back({*t,i});
 }
 for (const auto& gate : course_.finishes) {
  if (const auto t = crossing(gate,before,after,world)) events.push_back({*t,finish});
 }
 std::sort(events.begin(),events.end(),[](const Event& a,const Event& b) {
  return a.fraction == b.fraction ? a.index < b.index : a.fraction < b.fraction;
 });
 const double oldElapsed = r.elapsed;
 r.elapsed += dt;
 for (const auto& event : events) {
  if (event.index < r.gate || (event.index == finish && r.gate == 0)) continue;
  r.skipped += event.index - r.gate;
  if (event.index != finish) {
   r.gate = event.index + 1;
   continue;
  }
  const double crossingTime = oldElapsed + event.fraction * (r.elapsed - oldElapsed);
  r.laps.push_back(crossingTime - r.lapStart);
  r.lapStart = crossingTime;
  r.gate = 0;
  if (r.laps.size() == static_cast<unsigned>(course_.lapCount)) {
   r.finished = true;
   if(!route_.arcs.empty()) r.gate=finish;
   r.elapsed = crossingTime;
  }
  break;
 }
}

void Bay::tick(Race& r, int action, const World& world, const ParamsT<double>& p, const ProfileValues& profile) const {
 tickWithReleaseAssist(r, action, false, world, p, profile);
}

bool Bay::tickWithReleaseAssist(Race& r, int action, bool enabled, const World& world,
                               const ParamsT<double>& p, const ProfileValues& profile) const {
 if (action < 0 || action >= actionCount || r.finished) throw std::invalid_argument("Invalid Bay race tick");
 const auto previous = position(r.car.physics);
 const Keys initial{r.steer,r.lastRealSteer,r.drift,r.brake,r.boost};
 Keys chosen = initial;
 r.frame = controls(chosen,action,false);
 auto next = race::step(r.car,r.frame,p,profile,world);
 bool available = false;
 const auto& old = r.car.physics;
 const auto& normal = next.state.physics;
 if (old.phase != PhaseId::grip && old.totalDriftTime > 0.8999999761581421
     && normal.grounded && normal.phase == PhaseId::grip && !normal.lastDriftWasBroken && normal.postDriftDragTime == dt) {
  Keys alternate = initial;
  const Frame candidate = controls(alternate,action,true);
  auto other = race::step(r.car,candidate,p,profile,world);
  available = other.state.physics.grounded && other.state.physics.phase == PhaseId::grip && other.state.physics.lastDriftWasBroken;
  if (enabled && available) {
   chosen = alternate;
   r.frame = candidate;
   next = std::move(other);
  }
 }
 chosen.publish(r);
 finishTick(r,previous,std::move(next),world);
 return available;
}

void Bay::tickRealized(Race& r, int action, bool neutralDrift, const World& world,
                       const ParamsT<double>& p, const ProfileValues& profile) const {
 if (action < 0 || action >= actionCount || r.finished) throw std::invalid_argument("Invalid realized control");
 const auto previous=position(r.car.physics);
 Keys keys{r.steer,r.lastRealSteer,r.drift,r.brake,r.boost};
 r.frame=controls(keys,action,neutralDrift);
 keys.publish(r);
 finishTick(r,previous,race::step(r.car,r.frame,p,profile,world),world);
}

void Bay::finishTick(Race& r,const V3& previous,Result&& next,const World& world) const {
 r.car = std::move(next.state);
 r.telemetry = next.telemetry;
 r.impact = next.impact;
 ++r.ticks;
 if (r.impact > 0) ++r.wallContacts;
 advanceTime(r,previous,world);
 updateRoute(r,world);
}

unsigned Bay::actionMask(const Race& r) {
 const bool active = r.car.physics.boostRemaining > 3 * dt + 1e-9;
 return active ? 0xaaaaau : 0xbbbbbu;
}

void Bay::observe(const Race& r, const ParamsT<double>& p, float* output, const World* world) const {
 const auto& s = r.car.physics;
 const bool open=!route_.arcs.empty();
 const auto& proj = open?r.preview:r.projection;
 const bool sense=world && open && corridor(proj.s,proj.branch);
 const auto ahead=[&](double at) {
  const double end=route_.length();
  if(!open) return sample(at);
  if(at>end) {
   auto q=sample(end);
   const double d=std::min(240.,at-end);
   for(auto* v:{&q.section.center,&q.section.left,&q.section.right}){
    (*v)[0]+=d*std::sin(q.heading); (*v)[2]+=d*std::cos(q.heading);
   }
   return q;
  }
  if(proj.branch.empty()) for(const auto& a:route_.arms)
   if(a.hint && proj.s<a.start && at>=a.start && at<=a.end) return bounded(at,a.id,world);
  return bounded(at,proj.branch,world);
 };
 const double sin = std::sin(s.heading), cos = std::cos(s.heading);
 const double front = s.velocity.x * sin + s.velocity.z * cos, lateral = s.velocity.x * cos - s.velocity.z * sin;
 const double slip = std::hypot(lateral,front) > 1e-9 ? std::atan2(lateral,front) : 0;
 const double error = proj.heading - s.heading, capacity = p.driftMaxGauge - p.driftGaugeMinus;
 int column = 0;
 const auto push = [&](std::initializer_list<double> values) {
  for (const double v : values) {
   if (column >= observationSize || !std::isfinite(v)) throw std::runtime_error("Invalid Bay observation");
   output[column++] = static_cast<float>(std::clamp(v,-10.0,10.0));
  }
 };
 push({front/100,lateral/100,s.verticalVelocity/50,s.yawRate/10,std::sin(slip),std::cos(slip),
       std::sin(error),std::cos(error),proj.lateral/18,(s.trackHeight+s.height-proj.height)/10,
       s.pitch/pi,s.roll/pi,s.targetPitch/pi,double(s.grounded),s.airTime/5,s.nitroGauge/capacity,s.nitroPending/capacity,
       s.nitroStock/p.nitroSlots,s.boostRemaining/std::max(.001,p.time.boostDuration),s.smallBoostRemaining,
       s.smallBoostReadyRemaining/std::max(.001,p.time.smallBoostWindow),s.smallBoostReadyAge/5,s.smallBoostDoubleDelay,
       s.startBoostRemaining/5});
 for (const auto phase : {PhaseId::grip,PhaseId::trigger,PhaseId::slip,PhaseId::held,PhaseId::released})
  push({double(s.phase == phase)});
 push({double(s.smallBoostQualified),double(s.smallBoostNitroQueued),double(s.smallBoostIsDouble),double(s.smallBoostDoubleCached),
       double(s.ahead),double(s.forceSlip),double(s.hasTriggerCuttingOper),double(s.previousTrigger),double(s.steerCurveHighAngle),
       double(s.lastDriftWasBroken),double(s.returnProtectLatched),double(s.previousDrift),double(s.previousBoost),
       double(s.previousSmallBoost)});
 push({s.driftTime/5,s.totalDriftTime/10,s.nitroDriftTime/10,s.nitroDirectionTime/5,s.nitroFullTime,s.steerTime/5,
       s.timeSinceDriftEnd/5,s.postDriftDragTime,s.smallBoostReleaseAge/2,s.previousSideSlip,s.previousVelocityRatio/10,
       s.triggerType/5,s.startBoostStep/3,s.smallBoostChain/2,s.previousSteer,s.lastDriftSteer,s.returnSteer,s.returnDirection,
       s.lastReleaseDriftDirection,s.smallBoostReleaseSteer,s.nitroLastDirection,std::sin(s.previousSlipAngle),
       std::cos(s.previousSlipAngle),0,0,0});
 const auto local = bounded(proj.s,proj.branch,world).section;
 const auto ray=[&](double h,double u,double v,double distance) {
  return world->raycast({{s.position.x,s.trackHeight+s.height+h,s.position.z}},{{u,0,v}},distance,1u<<14);
 };
 const double speed=std::hypot(s.velocity.x,s.velocity.z), horizon=std::min(40.,.6*speed);
 if(sense && s.grounded && horizon>2) {
  auto hit=ray(p.collider.rootHeight,s.velocity.x/speed,s.velocity.z/speed,horizon);
  if(!hit && proj.branch!="334/0") hit=ray(1.2,s.velocity.x/speed,s.velocity.z/speed,horizon);
  if(hit){output[column-3]=1;output[column-2]=hit->distance/horizon;output[column-1]=hit->normal[0]*cos-hit->normal[2]*sin;}
 }
 const double rx = std::cos(proj.heading), rz = -std::sin(proj.heading), x = s.position.x, z = s.position.z;
 const auto across = [&](double px,double pz) {return (px-local.center[0])*rx+(pz-local.center[2])*rz;};
 std::array<double,4> body{};
 std::size_t i = 0;
 for (const int sx : {-1,1}) for (const int sz : {-1,1}) {
  const double bx = effectiveCenter_[0] + sx * p.collider.size[0] / 2, bz = effectiveCenter_[2] + sz * p.collider.size[2] / 2;
  body[i++] = across(x + bx*cos + bz*sin,z - bx*sin + bz*cos);
 }
 const double length = route_.length(), distanceLeft = std::max(0.0,total()-r.progress);
 const double absolute = open?r.continuousS:r.laps.size() * length + proj.s;
 const auto clearance=[&](double side,const V3& edge,double corner){
  const double mapped=side*(across(edge[0],edge[2])-corner);
  if(!sense) return mapped;
  const auto hit=ray(p.collider.rootHeight,side*rx,side*rz,24);
  if(!hit) return mapped;
  const double actual=hit->distance-side*(corner-across(x,z));
  return actual<=mapped+3?actual:mapped;
 };
 const auto extremes = std::minmax_element(body.begin(),body.end());
 push({std::min(distanceLeft,std::max(0.0,(r.window+1)*400-absolute))/1000,
       std::max(0.0,60-(r.elapsed-r.windowStart))/60,clearance(-1,local.left,*extremes.first)/36,
       clearance(1,local.right,*extremes.second)/36});
 for (const int d : {0,5,15,30,60,100,160,240}) {
  const auto q = ahead(proj.s+d);
  for (const auto& v : {q.section.center,q.section.left,q.section.right}) {
   const double dx=v[0]-x,dz=v[2]-z;
   push({(dx*cos-dz*sin)/240,(dx*sin+dz*cos)/240});
  }
  push({std::sin(q.heading-s.heading),std::cos(q.heading-s.heading),1});
 }
 const bool finalGate = r.gate == static_cast<int>(course_.gates.size());
 const auto& gate = finalGate ? course_.finish : course_.gates[r.gate];
 const double gatePhase = finalGate ? length : route_.gateS[r.gate];
 const double dx = gate.b[0]-gate.a[0], dz = gate.b[2]-gate.a[2];
 push({double(r.laps.size())/course_.lapCount,r.progress/total(),distanceLeft/1000,
       r.finished ? 1 : !r.laps.empty() ? proj.s/length : (proj.s-route_.origin)/(length-route_.origin),
       r.finished ? 0 : (gatePhase-proj.s)/100,
       r.finished ? 0 : 2*((x-gate.a[0])*dx+(z-gate.a[2])*dz)/(dx*dx+dz*dz)-1,
       double(!r.finished && finalGate)});
 int found = 0;
 const Arm* arm=findArm(proj.branch);
 for (const double offset : {0.0,length}) for (const auto& bend : (arm?arm->bends:route_.bends)) {
  if(open && offset) break;
  if (found == 2 || bend.exit+offset <= proj.s || total()-r.progress < bend.entry+offset-proj.s) continue;
  push({(bend.entry+offset-proj.s)/500,(bend.exit+offset-proj.s)/500,bend.turn/pi});
  ++found;
 }
 while (found++ < 2) push({0,0,0});
 const auto grade = [&](double d) {return 5 * (sample(proj.s+d+20,proj.branch).section.center[1]-sample(proj.s+d,proj.branch).section.center[1])/20;};
 for (const int d : {300,400,500,600,700,850,1000}) {
  const auto q = sample(proj.s+d,proj.branch), next = sample(proj.s+d+20,proj.branch);
  push({wrap(next.heading-q.heading)/(pi/4),
        std::hypot(q.section.left[0]-q.section.right[0],q.section.left[2]-q.section.right[2])/40,grade(d)});
 }
 for (const int d : {0,30,60,120,240}) push({5*(ahead(proj.s+d+20).section.center[1]-ahead(proj.s+d).section.center[1])/20});
 push({0,(s.nitroStock*p.time.boostDuration+s.boostRemaining+s.smallBoostRemaining)/10});
 if (column != observationSize) throw std::logic_error("Incomplete Bay observation");
}

}  // namespace driftkernel::race

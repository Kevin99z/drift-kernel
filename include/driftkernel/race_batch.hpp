#pragma once

#include "driftkernel/race.hpp"

namespace driftkernel::race {

inline constexpr int observationSize = 186;
inline constexpr int actionCount = 20;

struct Start {
 double lateral, heading;
};

struct TrackStart {
 V3 position;
 double heading;
};

struct Gate {
 V3 a, b;
 Vec2 forward;
 Opt<double> heightReference;
};

struct Course {
 std::vector<Gate> gates, finishes;
 Gate finish;
 int lapCount;
};

struct Section {
 V3 center, left, right;
};

struct Bend {
 double entry, exit, turn;
};

struct Arm {
 std::string id;
 double start, end, length;
 bool hint;
 std::vector<Bend> bends;
};
struct Arc {
 Section a,b;
 double start,end,heading,nextHeading;
 std::string branch;
 bool preferred;
};
struct Route {
 std::vector<Arc> arcs;
 std::vector<Arm> arms;
 std::vector<Section> sections;
 std::vector<double> distances, headings, gateS;
 std::vector<Bend> bends;
 double origin;

 double length() const { return distances.back(); }
};

struct Projection {
 double s, heading, lateral, height;
 int section;
 std::string branch{};
};

struct Race {
 Vehicle car;
 Telemetry telemetry;
 Projection projection{}, preview{};
 Opt<V3> lastPoint;
 double continuousS=0;
 struct Handoff {double at,start,end,offset;};
 Opt<Handoff> handoff;
 std::vector<double> laps;
 double elapsed = 0, lapStart = 0, progress = 0, windowStart = 0;
 unsigned ticks = 0, wallContacts = 0, skipped = 0;
 int gate = 0, window = 0;
 int steer = 0, lastRealSteer = 0;
 bool drift = false, boost = false, brake = false, finished = false;
 double impact = 0;
 Frame frame;
};

class Bay {
public:
 Bay(TrackStart, Course, Route, V3 effectiveCenter);
 Race reset(Start, const World&, const ParamsT<double>&) const;
 void tick(Race&, int action, const World&, const ParamsT<double>&, const ProfileValues&) const;
 bool tickWithReleaseAssist(Race&, int action, bool enabled, const World&, const ParamsT<double>&, const ProfileValues&) const;
 void tickRealized(Race&, int action, bool neutralDrift, const World&, const ParamsT<double>&, const ProfileValues&) const;
 void observe(const Race&, const ParamsT<double>&, float* output, const World* world=nullptr) const;
 double total() const { return route_.length() * course_.lapCount - route_.origin; }
 static unsigned actionMask(const Race&);

private:
 TrackStart start_;
 Course course_;
 Route route_;
 V3 effectiveCenter_;

 void finishTick(Race&, const V3&, Result&&, const World&) const;

 struct Sample {
  Section section;
  double heading;
 };

 int segment(double s) const;
 Sample sample(double s, const std::string& arm={}) const;
 bool corridor(double s, const std::string& arm) const;
 Sample bounded(double s, const std::string& arm, const World* world) const;
 const Arm* findArm(const std::string& id) const;
 Projection graphProject(V3 pos, double yaw, double lo, double hi, const Projection* prior,
                         double moved, const std::string& arm={}) const;
 void updateOpen(Race& r, const World& world) const;
 Projection project(const Race&, int previousSection) const;
 void updateRoute(Race&, const World&) const;
 void advanceTime(Race&, const V3& previous, const World&) const;
};

}  // namespace driftkernel::race

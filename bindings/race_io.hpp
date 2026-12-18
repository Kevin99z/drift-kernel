#pragma once
#include "driftkernel/race.hpp"

// Both adapters serialize every piece of history that influences the next tick.
// The original state, held keys and profile curves use their existing converters.
namespace driftkernel::race {
template<class Object>
int direction(const Object& obj, const char* name) {
 const double value = obj.number(name);
 if (value != -1 && value != 0 && value != 1) throw std::invalid_argument("Invalid steering direction");
 return int(value);
}

template<class Object>
Vehicle readHistory(const Object& obj, State state) {
 Vehicle v;
 v.physics = std::move(state);
 if (obj.has("springJump")) v.springJump = obj.boolean("springJump");
 if (obj.has("wallRotation")) {
  const auto r = obj.child("wallRotation");
  v.wallRotation = WallRotation{r.number("torque"), r.number("remaining"), r.number("normalX"), r.number("normalZ")};
 }
 if (obj.has("driftStage")) {
  v.driftStage = float(obj.number("driftStage"));
  if (!std::isfinite(*v.driftStage)) throw std::invalid_argument("Invalid drift stage");
 }
 if (obj.has("lastSetterSteer")) v.lastSetterSteer = direction(obj, "lastSetterSteer");
 if (obj.has("motionSamples")) {
  const auto m = obj.child("motionSamples");
  v.motion = MotionSamples{{{m.number("tangentX"),m.number("tangentY"),m.number("tangentZ")}},
   m.number("speed"),m.number("previousSpeed"),m.number("vertical"),m.number("previousVertical"),
   m.has("worldSpeed") ? m.number("worldSpeed") : 0};
 }
 auto& e = v.exceed;
 auto read = [&](Opt<double>& out, const char* key, double limit) {
  if (!obj.has(key)) return;
  const double value = obj.number(key);
  if (value < 0 || value > limit) throw std::invalid_argument("Invalid Exceed state");
  out = value;
 };
 read(e.kartExceedGauge,"kartExceedGauge",1);
 read(e.kartExceedRemaining,"kartExceedRemaining",1e6);
 read(e.kartExceedReleaseCharge,"kartExceedReleaseCharge",1);
 read(e.kartExceedCooldown,"kartExceedCooldown",1e6);
 read(e.petExceedStock,"petExceedStock",6);
 read(e.petExceedLock,"petExceedLock",1e6);
 read(e.petExceedRemaining,"petExceedRemaining",1e6);
 read(e.petExceedCooldown,"petExceedCooldown",1e6);
 if (e.petExceedStock && std::floor(*e.petExceedStock) != *e.petExceedStock)
  throw std::invalid_argument("Invalid Exceed stock");
 if (obj.has("kartExceedFull")) e.kartExceedFull = obj.boolean("kartExceedFull");
 return v;
}

template<class Object>
void writeHistory(Object obj, const Vehicle& v, Revision revision = Revision::current) {
 obj.set("nitroCollisionCooldown",v.physics.nitroCollisionCooldown);
 obj.set("lastSetterSteer",double(v.lastSetterSteer));
 const auto& e = v.exceed;
 if (e.kartExceedGauge) obj.set("kartExceedGauge",*e.kartExceedGauge);
 if (e.kartExceedRemaining) obj.set("kartExceedRemaining",*e.kartExceedRemaining);
 if (e.kartExceedReleaseCharge) obj.set("kartExceedReleaseCharge",*e.kartExceedReleaseCharge);
 if (e.kartExceedCooldown) obj.set("kartExceedCooldown",*e.kartExceedCooldown);
 if (e.petExceedStock) obj.set("petExceedStock",*e.petExceedStock);
 if (e.petExceedLock) obj.set("petExceedLock",*e.petExceedLock);
 if (e.petExceedRemaining) obj.set("petExceedRemaining",*e.petExceedRemaining);
 if (e.petExceedCooldown) obj.set("petExceedCooldown",*e.petExceedCooldown);
 if (e.kartExceedFull) obj.set("kartExceedFull",*e.kartExceedFull);
 if (v.driftStage) obj.set("driftStage",double(*v.driftStage));
 if (v.springJump) obj.set("springJump",true);
 if (v.wallRotation) {
  auto out = obj.create("wallRotation");
  const auto& r = *v.wallRotation;
  out.set("torque",r.torque); out.set("remaining",r.remaining);
  out.set("normalX",r.normalX); out.set("normalZ",r.normalZ);
 }
 if (v.motion) {
  auto out = obj.create("motionSamples");
  const auto& m = *v.motion;
  out.set("tangentX",m.tangent[0]); out.set("tangentY",m.tangent[1]); out.set("tangentZ",m.tangent[2]);
  out.set("speed",m.speed); out.set("previousSpeed",m.previousSpeed);
  out.set("vertical",m.vertical); out.set("previousVertical",m.previousVertical);
  if (revision != Revision::frozen) out.set("worldSpeed",m.worldSpeed);
 }
}

template<class Object>
Frame readFrame(const Object& obj, Input input) {
 Frame f;
 f.held = input;
 if (obj.has("lastRealSteer")) f.lastRealSteer = direction(obj,"lastRealSteer");
 if (obj.has("driftReleaseSteer")) f.driftReleaseSteer = direction(obj,"driftReleaseSteer");
 if (obj.has("boostCommands")) {
  f.commandsSampled = true;
  obj.commands([&](const std::string& key) {
   if (f.commandCount >= int(f.commands.size())) throw std::invalid_argument("Too many boost commands");
   auto& command = f.commands[f.commandCount++];
   if (key == "brake") command = BoostCommand::brake;
   else if (key == "boost") command = BoostCommand::nitro;
   else if (key == "smallBoost") command = BoostCommand::smallBoost;
   else if (key == "kartExceed") command = BoostCommand::kartExceed;
   else if (key == "petExceed") command = BoostCommand::petExceed;
   else throw std::invalid_argument("Unknown boost command");
  });
 }
 return f;
}
}

// Real=float instantiation of the single-source core, compiled with -Wdouble-promotion so a stray double literal
// or call cannot silently turn device/float code into mixed precision. Runs a short synthetic trajectory.
#include "driftkernel/kernel.hpp"
#include <cassert>
#include <cstdio>
using namespace driftkernel;

int main() {
 Parameters p;
 p.mass = 160; p.steerFalloff = 24; p.driveForce = 2600; p.driftDriveForce = 2300; p.releasedDriveForce = 2100;
 p.driftGaugeFactor = .15; p.driftMaxGauge = 120; p.driftGaugeMinus = 2; p.nitroSlots = 2; p.maxSpeed = 35; p.boostMaxSpeed = 45; p.driftMaxSpeed = 32;
 p.frontGrip = 1.2; p.rearGrip = 1.3; p.maxSteer = .45; p.linearDrag = 7; p.quadraticDrag = 1.1; p.triggerDuration = .18;
 p.minDriftSpeed = 5; p.exitDriftSpeed = 2; p.minDriftDuration = .25; p.boostDuration = .4; p.boostMultiplier = 1.65;
 p.collider.size = {{1.6, 1.0, 2.4}}; p.collider.rootHeight = .5;
 p.collider.contactOffsets = {{V3{{-.6, -.5, .9}}, V3{{.6, -.5, .9}}, V3{{-.6, -.5, -.9}}, V3{{.6, -.5, -.9}}}};
 p.contact.scalars = {{"maxTravel", .3}, {"contactExDis", .8}, {"wallNormalCutoff", .6}};
 validate(p, 1. / 60);
 auto pf = resolveParameters<float>(p);
 std::vector<Triangle> triangles;
 const auto quad = [&](double x0, double z0, double x1, double z1, double y) {
  Triangle a; a.p = {x0, y, z0, x0, y, z1, x1, y, z0}; a.layer = 13; triangles.push_back(a);
  Triangle b; b.p = {x1, y, z0, x0, y, z1, x1, y, z1}; b.layer = 13; triangles.push_back(b);
 };
 for (int i = 0; i < 20; i++) quad(-20, i * 20., 20, i * 20. + 20, 0);
 Triangle wall; wall.p = {20, 0, 0, 20, 5, 0, 20, 0, 400}; wall.layer = 14; triangles.push_back(wall);
 World world(triangles);
 const auto data = world.data().convert<float>();
 const auto view = data.view(false);
 StateT<float> s; s.position = {0, 5}; s.velocity = {0, 20}; s.groundContact.reset();
 Input input; input.throttle = true;
 for (int i = 0; i < 600; i++) {
  input.steer = i > 120 && i < 200 ? 1 : 0; input.drift = i > 130 && i < 170;
  Err e; auto r = core::step(s, input, *pf, 1. / 60, &view, e);
  assert(!e); s = r.state;
 }
 Err e; auto r = core::step(s, input, *pf, 1. / 60, static_cast<const WorldView<float>*>(nullptr), e);
 assert(!e && r.state.tick == 601);
 // Wall gauge rule in float: same clear on the ramp side wall, same double-clock cooldown ticks as the judge.
 StateT<float> old; old.phase = PhaseId::held; old.position = {10.2f, 80}; old.velocity = {-30, 0}; old.nitroPending = 50; old.nitroGauge = 20;
 StateT<float> hit = old; hit.position = {9.7f, 80};
 core::advanceContact(old, hit, 1.f, 0.f, 1. / 60, *pf, true);
 assert(hit.position.x >= 10 && hit.nitroPending == 0 && hit.nitroGauge == 20 && hit.nitroCollisionCooldown == .25);
 // The synthetic wall has no outward-push curves. Supply motion for the next drift.
 hit.velocity = {12, 20};
 for (int i = 1; i < 15; i++) { core::collectNitro(hit, *pf, 1. / 60); assert(hit.nitroPending == 0); }
 core::collectNitro(hit, *pf, 1. / 60); assert(hit.nitroCollisionCooldown == 0 && hit.nitroPending > 0);
 std::printf("float core: x=%.3f z=%.3f speed=%.3f\n", double(s.position.x), double(s.position.z), double(r.telemetry.speed));
}

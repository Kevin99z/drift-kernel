#include "driftkernel/kernel.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
using namespace driftkernel;

int main() {
  // Catch un-folded backward angles and epsilon comparisons using <=.
  assert(std::abs(foldedAngle(pi)-0)<1e-12);
  assert(approximatelyZero(0));
  assert(!approximatelyZero(9.4039548065783e-38));
  Telemetry k;
  k.speed=20;k.sideSlip=.25;k.longitudinalSpeed=10;
  assert(velocityRatio(k)==.5);
  k.longitudinalSpeed=0;
  assert(velocityRatio(k)==0);

  Parameters p;
  p.triggerDuration=.2;p.minDriftDuration=.3;p.minDriftSpeed=10;p.exitDriftSpeed=5;
  p.exitAngle=.1;
  State s;
  s.triggerType=2;
  assert(triggerSeconds(s,p)==0.17000000178813934);
  assert(std::abs(protectedSeconds(s,p)-.47000000178813934)<1e-15);
  Input input;
  input.drift=true;input.steer=1;
  k.speed=20;k.longitudinalSpeed=20;k.sideSlip=-.2;k.slipAngle=-.2;
  auto next=updateDriftPhase(s,input,p,k,1./120);
  assert(next.phase=="trigger" && next.triggerType==1 && next.driftDirection==1);
  s.timeSinceDriftEnd=.1;s.lastReleaseDriftDirection=-1;
  next=updateDriftPhase(s,input,p,k,1./120);
  assert(next.triggerType==4 && next.returnDirection==1);

  // Catch return-angle sign being lost for steering against the stored direction.
  s.phase="held";s.returnSteer=1;s.returnDirection=1;
  input.steer=-1;
  auto returning=driftReturn(s,input,.5);
  assert(returning.driftReturning && returning.returnAngleDegrees<0);
  input.drift=false;
  assert(!driftReturn(s,input,.5).driftReturning);

  // The <=5 path must bypass drift modifiers, including trigger rear impulses.
  p.mass=100;p.frontGrip=2;p.rearGrip=3;p.maxSteer=.5;p.steerFalloff=20;
  p.linearDrag=.1;p.torqueResistFactor=.25;
  s.phase="trigger";input.steer=0;k.speed=5;k.sideSlip=.2;k.longitudinalSpeed=5;
  auto wheels=wheelForces(s,input,p,k,{},"trigger");
  assert(std::abs(wheels.frontForce+392)<1e-10);
  assert(std::abs(wheels.rearForce+588)<1e-10);
  assert(std::abs(wheels.lateralForce+980)<1e-10);
  assert(wheels.wheelScale==1 && wheels.yawDamping==.1);

  // Damping alone cannot reverse omega; independent applied torque still can.
  assert(integrateYaw(2,0,100,12,1)==0);
  assert(integrateYaw(2,-3,100,12,1)==-3);
  assert(integrateYaw(-2,0,100,12,1)==0);
  // Motion along a pitched kart's forward axis should read its full local speed.
  State slope;
  slope.pitch=pi/6;
  slope.velocity.z=20*std::cos(slope.pitch);
  slope.verticalVelocity=20*std::sin(slope.pitch);
  Surface contact{0,0,0,true};
  const auto slopeTelemetry=telemetry(slope,Input{},p,slope,&contact);
  assert(std::abs(slopeTelemetry.speed-20)<1e-12);
  assert(std::abs(slopeTelemetry.longitudinalSpeed-20)<1e-12);
  assert(std::abs(slopeTelemetry.sideSlip)<1e-12);

  // A banked chassis applies the lateral tire force along its local right axis.
  State bank;
  bank.roll=pi/6;
  bank.velocity={20*std::cos(bank.roll),0};
  bank.verticalVelocity=20*std::sin(bank.roll);
  Parameters bankParams=p;
  bankParams.linearDrag=bankParams.quadraticDrag=0;
  const auto bankTelemetry=telemetry(bank,Input{},bankParams,bank,&contact);
  const double lateralForce=bankTelemetry.frontForce+bankTelemetry.rearForce;
  const double gravity=bankParams.mass*49*.800000011920929;
  assert(std::abs(bankTelemetry.sideSlip-1)<1e-12);
  assert(std::abs(bankTelemetry.verticalAcceleration*bankParams.mass+gravity-lateralForce*std::sin(bank.roll))<1e-10);

  // A direction change uses the preceding hold duration for its force step.
  Parameters timed=p;
  timed.driftMaxGauge=10;
  timed.nitroSlots=1;
  timed.maxSpeed=100;
  timed.profile.curves["noramlStatesSteerFactorByTimeCurve"]={{0,0,0,0},{.1,1,0,0}};
  State steering;
  steering.velocity.z=20;
  steering.previousSteer=-1;
  steering.steerTime=.1;
  Input turn;
  turn.steer=1;
  const auto changed=step(steering,turn,timed,.02);
  State reset=steering;
  reset.steerTime=0;
  const auto earlyReset=step(reset,turn,timed,.02);
  assert(changed.state.steerTime==0);
  assert(std::abs(changed.state.yawRate-2*earlyReset.state.yawRate)<1e-12);
  assert(changed.state.yawRate>0);
  assert(step(changed.state,turn,timed,.02).state.steerTime==.02);

  // The landing impulse can alter heading-relative motion. Classify from approach.
  State incoming;
  incoming.grounded=false;
  incoming.velocity={-12,3};
  State landed;
  landed.velocity={0,3};
  turn.drift=true;
  core::landingDrift(landed,incoming,turn,*resolveParameters<double>(timed));
  assert(landed.phase=="trigger" && landed.returnDirection==1);

  std::cout << "dynamics checks passed\n";
}

#pragma once
// Force evaluation, integration and step ordering (formerly src/kernel.cpp). Host-only configuration checks live in
// src/kernel.cpp; per-step finiteness/integrity checks report through Err instead of throwing.
#include "driftkernel/core/contact.hpp"

namespace driftkernel {
namespace core {

template <class R> DK_HD void advanceContact(const StateT<R>& old, StateT<R>& s, R mode, R ay, Time dt, const ParamsT<R>& p, bool drift) {
 const R rdt=R(dt);
 const auto os=sampleTerrain(old.position,mode);
 s.verticalVelocity=old.verticalVelocity+ay*rdt;
 if(old.grounded)s.verticalVelocity=os.slopeX*s.velocity.x+os.slopeZ*s.velocity.z;
 s.height=old.height+s.verticalVelocity*rdt;
 if(mode==1){
  const R dx=s.position.x-old.position.x,dz=s.position.z-old.position.z;
  R first=m::infinity<R>(),coordinate=0;int axis=-1;V3T<R> normal{};
  if(old.position.z>=90&&s.position.z<90){
   const R t=(90-old.position.z)/dz,x=old.position.x+dx*t;
   if(m::abs(x)<=10&&old.height+(s.height-old.height)*t<6-R(1e-7)){first=t;axis=2;coordinate=90;normal={{0,0,1}};}
  }
  for(int k=0;k<2;k++){const R side=k?R(1.):R(-1.);if(side*old.position.x>10&&side*s.position.x<=10){
   const R edge=side*10,t=(edge-old.position.x)/dx,z=old.position.z+dz*t,h=(z-60)*R(.2);
   if(z>60&&z<90&&old.height+(s.height-old.height)*t<h-R(1e-7)&&t<first){first=t;axis=0;coordinate=edge+side*R(1e-7);normal={{side,0,0}};}
  }}
  if(axis>=0){if(axis==0)s.position.x=coordinate;else s.position.z=coordinate;
   bool pushed=false;const V3T<R> v=wallVelocity(V3T<R>{{s.velocity.x,s.verticalVelocity,s.velocity.z}},normal,s,p,drift,false,static_cast<const V3T<R>*>(nullptr),&pushed);s.velocity={v[0],v[2]};s.verticalVelocity=v[1];
   if(pushed)wallHitGauge(s,p);}
 }
 const auto surface=sampleTerrain(s.position,mode);
 if(old.grounded&&surface.height<s.height-R(1e-6)){s.grounded=false;s.airTime=dt;}
 else if(old.grounded||s.height<=surface.height){const auto v=projectToSurface(V3T<R>{{s.velocity.x,s.verticalVelocity,s.velocity.z}},surface);
  s.velocity={v[0],v[2]};s.verticalVelocity=v[1];s.height=surface.height;s.grounded=true;if(!old.grounded)++s.landings;s.airTime=0;
 }else{s.grounded=false;s.airTime=old.airTime+dt;}
 if(s.grounded)s.targetPitch=m::atan(surface.slopeX*m::sin(s.heading)+surface.slopeZ*m::cos(s.heading));
}

template <class R> DK_HD bool integral(R x, R lo, R hi) { return x >= lo && x <= hi && m::floor(x) == x; }
// Same checks and order as the former validateState(); returns the first failure.
template <class R> DK_HD int stateError(const StateT<R>& s) {
#define DK_CHECK(k) if(!m::isfinite(s.k))return ErrNonfinite;
 DK_STATE_NUMBERS(DK_CHECK)
#undef DK_CHECK
 if(!m::isfinite(s.position.x)||!m::isfinite(s.position.z)||!m::isfinite(s.velocity.x)||!m::isfinite(s.velocity.z)||!m::isfinite(s.triggerType))return ErrNonfinite;
 if(!integral(s.triggerType,R(1),R(5))||!integral(s.startBoostStep,R(1),R(3))||!integral(s.smallBoostChain,R(0),R(2)))return ErrSubtype;
 if(s.phase==PhaseId::invalid)return ErrPhase;
 const R directions[]={s.previousSteer,s.driftDirection,s.lastDriftSteer,s.returnSteer,s.returnDirection,s.lastReleaseDriftDirection,s.smallBoostReleaseSteer,s.nitroLastDirection};
 for(R d:directions)if(!integral(d,R(-1),R(1)))return ErrDirection;
 if(!m::isfinite(s.nitroCollisionCooldown))return ErrNonfinite;
 const R counts[]={s.tick,s.landings,s.retriggers,s.nitroStock,s.nitroCollected,s.nitroUsed,s.nitroWasted,s.smallBoostUsed,s.nitroReverseBonuses,s.startBoostUsed};
 for(R count:counts)if(!integral(count,R(0),R(9007199254740991.)))return ErrCounter;
 if(s.groundContact){const auto& g=*s.groundContact;if(!integral(g.count,R(0),R(4)))return ErrContactCount;
  const V3T<R>* vectors[]={&g.normal,&g.targetUp,&g.lastGroundUp};
  for(const auto* v:vectors)for(R x:*v)if(!m::isfinite(x))return ErrNonfinite;
  for(R x:g.travel)if(!m::isfinite(x))return ErrNonfinite;for(R x:g.deltaTravel)if(!m::isfinite(x))return ErrNonfinite;
  for(const auto& point:g.points)if(point)for(R x:*point)if(!m::isfinite(x))return ErrNonfinite;}
 return ErrNone;
}
template <class R> DK_HD int telemetryError(const TelemetryT<R>& t) {
 const R values[]={t.returnAngleDegrees,t.wheelScale,t.yawDamping,t.speed,t.slipAngle,t.sideSlip,t.longitudinalSpeed,t.driveForce,t.dragForce,t.frontForce,t.rearForce,t.yawTorque,t.verticalAcceleration,t.acceleration.x,t.acceleration.z,t.totalForce.x,t.totalForce.z};
 for(R x:values)if(!m::isfinite(x))return ErrNonfinite;
 return ErrNone;
}

template <class R> DK_HD V3T<R> worldVelocity(const StateT<R>& s) {
 return {{s.velocity.x,s.verticalVelocity,s.velocity.z}};
}

template <class R> DK_HD void landingDrift(StateT<R>& s, const StateT<R>& incoming, const Input& input, const ParamsT<R>& p) {
 if(!s.grounded||s.ahead||s.returnProtectLatched||!input.drift||input.steer==0)return;
 // Use the approach velocity projected onto the kart's plane. The contact
 // response may already have removed a component or slowed the kart.
 const auto axes=bodyAxes(incoming);
 const auto velocity=worldVelocity(incoming);
 const R side=dot(velocity,axes.right),forward=dot(velocity,axes.front);
 if(m::hypot(side,forward)<p.minDriftSpeed)return;
 const int direction=approximatelyZero(side)?0:side>0?-1:1;
 s.phase=PhaseId::trigger;s.triggerType=input.steer==direction?5:4;s.driftTime=0;s.totalDriftTime=0;s.nitroDriftTime=0;
 s.driftDirection=input.steer;s.lastDriftSteer=input.steer;s.returnDirection=direction;s.forceSlip=false;s.ahead=false;s.previousTrigger=true;s.hasTriggerCuttingOper=false;s.smallBoostQualified=false;
}

template <class R> DK_HD TelemetryT<R> telemetry(const StateT<R>& s, const Input& input, const ParamsT<R>& p, const StateT<R>& resistance,
                                                 const SurfaceT<R>* surface = nullptr) {
 using namespace curve;
 const R fx=m::sin(s.heading),fz=m::cos(s.heading),rx=fz,rz=-fx;
 const bool tilted=s.pitch!=0||s.roll!=0;
 const bool slopedContact=surface&&surface->nativeContact&&s.groundContact
  &&(s.groundContact->normal[0]!=0||s.groundContact->normal[2]!=0);
 const auto velocity=worldVelocity(s);
 const auto axes=tilted?bodyAxes(s):BodyAxesT<R>{{},{{rx,0,rz}},{{0,1,0}},{{fx,0,fz}}};
 TelemetryT<R> t;
 const R lateral=tilted?dot(velocity,axes.right):s.velocity.x*rx+s.velocity.z*rz;
 t.longitudinalSpeed=tilted?dot(velocity,axes.front):s.velocity.x*fx+s.velocity.z*fz;
 t.speed=tilted?m::hypot(lateral,t.longitudinalSpeed):m::hypot(s.velocity.x,s.velocity.z);
 t.sideSlip=approximatelyZero(t.speed)?R(0):lateral/t.speed;t.slipAngle=t.speed>R(1e-9)?m::atan2(lateral,t.longitudinalSpeed):R(0);
 if(!s.grounded){
  t.driveForce=(input.throttle||input.brake)?p.airDriveForce*(input.brake?-1:1):R(0);
  const R horizontal=t.driveForce*m::cos(s.pitch);
  t.totalForce={horizontal*fx-p.airDrag*s.velocity.x,horizontal*fz-p.airDrag*s.velocity.z};
  t.acceleration={t.totalForce.x/p.mass,t.totalForce.z/p.mass};t.verticalAcceleration=(t.driveForce*m::sin(s.pitch)-p.airDrag*s.verticalVelocity-p.mass*49*p.airGravityFactor)/p.mass;
  t.dragForce=p.airDrag*t.speed;t.yawTorque=-p.airYawDamping*s.yawRate;t.yawDamping=p.airYawDamping;return t;
 }
 const bool drifting=s.phase!=PhaseId::grip,released=s.phase==PhaseId::released;const R kmh=t.speed*R(3.6),angle=foldedAngle(t.slipAngle)*180/R(piValue);
 const auto returning=driftReturn(s,input,t.slipAngle);t.driftReturning=returning.driftReturning;t.returnAngleDegrees=returning.returnAngleDegrees;
 R base;
 if(released)base=p.releasedDriveForce*(1+curveAt(p,forceDriftForwardForceBySpeedCurve,kmh))*(1+curveAt(p,forceDriftForceFactorCurve,angle))
  +curveAt(p,forceDriftForceFactorCurveAdd,angle)*curveAt(p,forceDriftForceFactorBySpeedCurveAdd,kmh);
 else if(drifting){base=p.driftDriveForce*(1+curveAt(p,driftForceFactorCurve,angle));
  if(s.phase==PhaseId::trigger){
   if(s.triggerType==2)base*=1+scalarAt(p,scalar::profile_newDrift_1_TriggerForceFactor)*(1+curveAt(p,newDrift_1_TriggerForceFactorFixCurve,angle));
   else if(s.triggerType==3)base*=1+scalarAt(p,scalar::profile_newDrift_2_TriggerForceFactor);
   else if(s.triggerType==4)base*=1+scalarAt(p,scalar::profile_newDrift_2_Reverse_TriggerForceFactor);
   else if(s.triggerType==5)base*=1+scalarAt(p,scalar::profile_airTrigger_TriggerForceFactor);
  }
 }else base=p.driveForce*(1+curveAt(p,forwardForceCurve,kmh));
 t.driveForce=input.brake?(drifting?R(0):-base*tractionBoost(s,p)):input.throttle?base*tractionBoost(s,p):R(0);
 const bool rr=resistance.phase==PhaseId::released;const auto returnResistance=driftReturn(resistance,input,t.slipAngle);
 R groundDrag=rr?p.driftQuadraticDrag:p.quadraticDrag*(drifting?p.heldDragMultiplier:1);
 if(resistance.phase==PhaseId::trigger){
  R factor=curveAt(p,driftGroundResistFactorCurve,angle);if(s.triggerType==3||s.triggerType==4||s.triggerType==5)factor*=1+curveAt(p,driftGroundResistFactorFixTrig2Curve,angle);
  groundDrag=(s.triggerType==4?R(.30000001192092896):s.triggerType==5?R(.5):R(.4000000059604645))*(1+factor);
 }else if(resistance.phase==PhaseId::held||resistance.phase==PhaseId::slip){
  const R af=1+curveAt(p,driftGroundResistFactorCurve,angle);
  if(s.driftTime<protectedSeconds(s,p))groundDrag=p.quadraticDrag*(input.drift&&!s.ahead?R(.800000011920929):R(.6000000238418579))*af;
  else if(returnResistance.driftReturning&&returnResistance.returnAngleDegrees>0)groundDrag=p.quadraticDrag*R(.550000011920929)*af;
 }else if(s.phase==PhaseId::grip&&s.postDriftDragTime<=Time(.5))groundDrag*=curveAt(p,normalStateGroundResistFactorCurve,R(s.postDriftDragTime))*(1+curveAt(p,normalStateGroundResistFactorFixCurve,angle));
 const R limitedAngle=m::min(m::abs(t.slipAngle),R(piValue)/2),sn=m::sin(limitedAngle);
 const R angleDrag=drifting?p.driftAngleDrag*sn*sn:R(0),steerDrag=rr&&input.steer*t.sideSlip>0?p.counterSteerDrag:R(0);
 const R speedDrag=rr?curveAt(p,forceDriftGroundResistByFactorCurve,kmh):R(0);
 const R dragFactor=groundDrag*(1+angleDrag+speedDrag+steerDrag);
 const bool verticalMotion=tilted||s.verticalVelocity!=0;
 const R worldSpeed=verticalMotion?length(velocity):t.speed;
 t.dragForce=p.linearDrag*worldSpeed+dragFactor*worldSpeed*worldSpeed;
 const auto wheels=wheelForces(s,input,p,t,returning,resistance.phase);
 t.frontForce=wheels.frontForce;t.rearForce=wheels.rearForce;t.yawDamping=wheels.yawDamping;t.wheelScale=wheels.wheelScale;
 t.yawTorque=R(.5)*(t.frontForce-t.rearForce)-t.yawDamping*s.yawRate;
 const R resistanceScale=worldSpeed>R(1e-9)?t.dragForce/worldSpeed:R(0);
 const bool suppress=input.brake&&s.velocity.x*s.velocity.x+s.verticalVelocity*s.verticalVelocity+s.velocity.z*s.velocity.z<=scalarAt(p,scalar::contact_brakeNoGravitySpeed);
 const R gravity=suppress?R(0):p.mass*49*R(.800000011920929);
 V3T<R> force;
 if(tilted||slopedContact){
  auto traction=axes.front;
  if(surface&&surface->nativeContact&&s.groundContact){
   const auto tangent=cross(axes.right,s.groundContact->normal);
   const R magnitude=length(tangent);
   if(magnitude>R(1e-9))traction=scale(tangent,R(1)/magnitude);
  }
  force=scale(traction,t.driveForce);
  force=add(force,axes.front,-wheels.tireDragForce);
  force=add(force,axes.right,wheels.lateralForce);
  force=add(force,velocity,-resistanceScale);
  force[1]-=gravity;
 }else{
  const R horizontal=t.driveForce-wheels.tireDragForce;
  force={{fx*horizontal+rx*wheels.lateralForce-s.velocity.x*resistanceScale,
   -s.verticalVelocity*resistanceScale-gravity,
   fz*horizontal+rz*wheels.lateralForce-s.velocity.z*resistanceScale}};
 }
 if(!surface||!surface->nativeContact)force=projectToSurface(force,surface?*surface:sampleTerrain(s.position,p.terrainMode));
 t.totalForce={force[0],force[2]};t.acceleration={force[0]/p.mass,force[2]/p.mass};t.verticalAcceleration=force[1]/p.mass;return t;
}

// One fixed step. The caller has validated parameters, dt, the incoming state and steering (host: driftkernel::step).
// dt drives the double clocks; physics uses it rounded to R.
template <class R> DK_HD StepResultT<R> step(StateT<R> state, const Input& input, const ParamsT<R>& p, Time dt, const WorldView<R>* world, Err& e) {
 const R rdt=R(dt);
 const StateT<R> incoming=state;
 const bool wasGrounded=incoming.grounded;
 if(world){state=worldPrepare(*world,state,p,rdt,e);if(e)return {state,{}};}
 if(world&&!wasGrounded)landingDrift(state,incoming,input,p);
 if(input.brake){state.boostRemaining=0;state.smallBoostRemaining=0;state.startBoostRemaining=0;state.smallBoostNitroQueued=false;}
 const bool requested=input.boost&&!input.brake;
 SurfaceT<R> surface;const SurfaceT<R>* sp=nullptr;if(world){surface=worldSample(*world,state,e);sp=&surface;if(e)return {state,{}};}
 const auto initial=telemetry(state,input,p,state,sp);if(int c=telemetryError(initial)){e.fail(c);return {state,initial};}
 StateT<R> boosted=requestNitro(state,requested,p);if(boosted.boostRemaining>0)boosted.startBoostRemaining=0;
 const bool changedSteer=input.steer!=state.previousSteer;
 if(changedSteer)boosted.steerCurveHighAngle=foldedAngle(state.previousSlipAngle)>52*R(piValue)/180;
 StateT<R> next=state.grounded?updateDriftPhase(boosted,input,p,initial,dt):boosted;
 updateSmallBoost(state,next,input,p,initial,dt);
 const bool autoBlocked=next.boostRemaining>0||next.smallBoostRemaining>0||next.startBoostRemaining>0;
 StateT<R> resistance=next;if(next.grounded&&next.phase==PhaseId::trigger&&next.driftTime+dt>=triggerSeconds(next,p))resistance.phase=next.forceSlip?PhaseId::released:input.drift?PhaseId::held:PhaseId::slip;
 if(world){surface=worldSample(*world,next,e);sp=&surface;if(e)return {next,initial};}
 const auto forces=telemetry(next,input,p,resistance,sp);if(int c=telemetryError(forces)){e.fail(c);return {next,forces};}next.phase=resistance.phase;
 Vec2T<R> velocity{state.velocity.x+forces.acceleration.x*rdt,state.velocity.z+forces.acceleration.z*rdt};
 const R speed=m::hypot(velocity.x,velocity.z),limit=next.phase!=PhaseId::grip?p.driftMaxSpeed:next.boostRemaining>0?p.boostMaxSpeed:p.maxSpeed,growth=m::max(m::hypot(state.velocity.x,state.velocity.z),limit);
 if(state.grounded&&speed>growth&&speed>0){const R scale=growth/speed;velocity.x*=scale;velocity.z*=scale;}
 next.yawRate=integrateYaw(state.yawRate,R(.5)*(forces.frontForce-forces.rearForce),forces.yawDamping,p.mass,rdt);
 next.velocity=velocity;next.position={state.position.x+velocity.x*rdt,state.position.z+velocity.z*rdt};
 next.heading=state.heading+next.yawRate*rdt;
 if(world){next.verticalVelocity=state.verticalVelocity+forces.verticalAcceleration*rdt;alignGround(next,rdt);
  next.position={state.position.x+next.velocity.x*rdt,state.position.z+next.velocity.z*rdt};
  next=worldConstrain(*world,state,next,(next.verticalVelocity-state.verticalVelocity)/rdt,dt,p,input.drift,true,e);if(e)return {next,forces};
 }else advanceContact(state,next,p.terrainMode,forces.verticalAcceleration,dt,p,input.drift);
 if(!world){if(!next.grounded&&state.pitch>0)next.targetPitch-=p.airPitchSpeed*rdt;
  next.pitch=state.pitch+(next.targetPitch-state.pitch)*m::min(R(1.),10*rdt);if(!wasGrounded)landingDrift(next,incoming,input,p);}
 next.previousSlipAngle=initial.slipAngle;next.previousSteer=input.steer;
 // Forces consume the elapsed time from the last completed step.
 next.steerTime=changedSteer?Time(0):state.steerTime+dt;
 next.previousSideSlip=initial.sideSlip;next.previousVelocityRatio=velocityRatio(initial);
 next.timeSinceDriftEnd+=dt;next.postDriftDragTime+=dt;
 const auto remaining=[dt](Time value){const Time v=value-dt;return v>dt*Time(1e-9)?v:Time(0);};
 next.boostRemaining=remaining(next.boostRemaining);next.startBoostRemaining=remaining(next.startBoostRemaining);next.smallBoostRemaining=remaining(next.smallBoostRemaining);
 next.previousDrift=input.drift;next.previousBoost=input.boost;++next.tick;
 next=requestNitro(next,requested,p);
 StateT<R> gather=next;gather.grounded=state.grounded&&next.grounded;gather.velocity=incoming.velocity;gather.verticalVelocity=incoming.verticalVelocity;gather.heading=incoming.heading;
 collectNitro(gather,p,dt,!autoBlocked);
 // Copy only the nitrogen manager's fields; PipeValues above deliberately use the old pose.
 next.boostRemaining=gather.boostRemaining;next.nitroGauge=gather.nitroGauge;next.nitroPending=gather.nitroPending;next.nitroFullTime=gather.nitroFullTime;
 next.nitroStock=gather.nitroStock;next.nitroCollected=gather.nitroCollected;next.nitroUsed=gather.nitroUsed;next.nitroWasted=gather.nitroWasted;
 next.nitroDriftTime=gather.nitroDriftTime;next.nitroLastDirection=gather.nitroLastDirection;next.nitroDirectionTime=gather.nitroDirectionTime;next.nitroReverseBonuses=gather.nitroReverseBonuses;next.nitroCollisionCooldown=gather.nitroCollisionCooldown;
 next=requestNitro(next,requested,p);if(next.boostRemaining>0)next.startBoostRemaining=0;
 if(!input.brake)finishNitroSmallBoost(next,p);
 if(state.grounded&&next.grounded){next.driftTime=next.phase==PhaseId::grip?Time(0):next.driftTime+dt;next.totalDriftTime=next.phase==PhaseId::grip?Time(0):next.totalDriftTime+dt;}
 if(world){surface=worldSample(*world,next,e);sp=&surface;if(e)return {next,forces};}
 if(int c=stateError(next)){e.fail(c);return {next,forces};}
 const auto resultTelemetry=telemetry(next,input,p,next,sp);if(int c=telemetryError(resultTelemetry)){e.fail(c);}return {next,resultTelemetry};
}

}  // namespace core
}  // namespace driftkernel

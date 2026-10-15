#include "driftkernel/kernel.hpp"
#include <limits>
namespace driftkernel {
double sampleCurve(const Curve& keys,double input){
 if(keys.empty())return 0;
 if(input<=keys.front().time)return keys.front().value;
 if(input>=keys.back().time)return keys.back().value;
 for(std::size_t n=1;n<keys.size();++n){
  const auto& right=keys[n];if(input>right.time)continue;
  const auto& left=keys[n-1];const double width=right.time-left.time;if(width<=0)return right.value;
  const double t=(input-left.time)/width,t2=t*t,t3=t2*t;
  return (2*t3-3*t2+1)*left.value+(t3-2*t2+t)*width*left.outSlope+(-2*t3+3*t2)*right.value+(t3-t2)*width*right.inSlope;
 }
 return keys.back().value;
}
Surface sampleTerrain(Vec2 position,double mode){
 const bool onRamp=mode==1&&std::abs(position.x)<=10&&position.z>=60&&position.z<90;
 return {onRamp?(position.z-60)*.2:0,0,onRamp?.2:0,false};
}
V3 projectToSurface(V3 v,const Surface& s){
 const double d=(-s.slopeX*v[0]+v[1]-s.slopeZ*v[2])/(1+s.slopeX*s.slopeX+s.slopeZ*s.slopeZ);
 return {v[0]+s.slopeX*d,v[1]-d,v[2]+s.slopeZ*d};
}
void advanceContact(const State& old,State& s,double mode,double ay,double dt,const Parameters& p,bool drift){
 const auto os=sampleTerrain(old.position,mode);
 s.verticalVelocity=old.verticalVelocity+ay*dt;
 if(old.grounded)s.verticalVelocity=os.slopeX*s.velocity.x+os.slopeZ*s.velocity.z;
 s.height=old.height+s.verticalVelocity*dt;
 if(mode==1){
  const double dx=s.position.x-old.position.x,dz=s.position.z-old.position.z;
  double first=std::numeric_limits<double>::infinity(),coordinate=0;int axis=-1;V3 normal{};
  if(old.position.z>=90&&s.position.z<90){
   const double t=(90-old.position.z)/dz,x=old.position.x+dx*t;
   if(std::abs(x)<=10&&old.height+(s.height-old.height)*t<6-1e-7){first=t;axis=2;coordinate=90;normal={0,0,1};}
  }
  for(double side:{-1.,1.})if(side*old.position.x>10&&side*s.position.x<=10){
   const double edge=side*10,t=(edge-old.position.x)/dx,z=old.position.z+dz*t,h=(z-60)*.2;
   if(z>60&&z<90&&old.height+(s.height-old.height)*t<h-1e-7&&t<first){first=t;axis=0;coordinate=edge+side*1e-7;normal={side,0,0};}
  }
  if(axis>=0){if(axis==0)s.position.x=coordinate;else s.position.z=coordinate;
   const V3 v=wallVelocity({s.velocity.x,s.verticalVelocity,s.velocity.z},normal,s,p,drift);s.velocity={v[0],v[2]};s.verticalVelocity=v[1];}
 }
 const auto surface=sampleTerrain(s.position,mode);
 if(old.grounded&&surface.height<s.height-1e-6){s.grounded=false;s.airTime=dt;}
 else if(old.grounded||s.height<=surface.height){const auto v=projectToSurface({s.velocity.x,s.verticalVelocity,s.velocity.z},surface);
  s.velocity={v[0],v[2]};s.verticalVelocity=v[1];s.height=surface.height;s.grounded=true;if(!old.grounded)++s.landings;s.airTime=0;
 }else{s.grounded=false;s.airTime=old.airTime+dt;}
 if(s.grounded)s.targetPitch=std::atan(surface.slopeX*std::sin(s.heading)+surface.slopeZ*std::cos(s.heading));
}
static void finite(double value){if(!std::isfinite(value))throw std::invalid_argument("Nonfinite simulation value");}
static void validateProfile(const Profile& profile){
 for(const auto& entry:profile.scalars)finite(entry.second);
 for(const auto& entry:profile.curves){double previous=-std::numeric_limits<double>::infinity();for(const auto& key:entry.second){finite(key.time);finite(key.value);finite(key.inSlope);finite(key.outSlope);if(key.time<previous)throw std::invalid_argument("Curve keys must be ordered");previous=key.time;}}
}
static void validateState(const State& s){
#define CHECK_STATE(k) finite(s.k);
 DK_STATE_NUMBERS(CHECK_STATE)
#undef CHECK_STATE
 for(double value:{s.position.x,s.position.z,s.velocity.x,s.velocity.z,s.triggerType})finite(value);
 auto integer=[](double x,double lo,double hi){return x>=lo&&x<=hi&&std::floor(x)==x;};
 if(!integer(s.triggerType,1,5)||!integer(s.startBoostStep,1,3)||!integer(s.smallBoostChain,0,2))throw std::invalid_argument("Invalid boost or drift subtype");
 if(s.phase!="grip"&&s.phase!="trigger"&&s.phase!="slip"&&s.phase!="held"&&s.phase!="released")throw std::invalid_argument("Invalid drift phase");
 for(double d:{s.previousSteer,s.driftDirection,s.lastDriftSteer,s.returnSteer,s.returnDirection,s.lastReleaseDriftDirection,s.smallBoostReleaseSteer,s.nitroLastDirection})if(!integer(d,-1,1))throw std::invalid_argument("Invalid state direction");
 for(double count:{s.tick,s.landings,s.retriggers,s.nitroStock,s.nitroCollected,s.nitroUsed,s.nitroWasted,s.smallBoostUsed,s.nitroReverseBonuses,s.startBoostUsed})if(!integer(count,0,9007199254740991.))throw std::invalid_argument("Invalid state counter");
 if(s.groundContact){auto& g=*s.groundContact;if(!integer(g.count,0,4))throw std::invalid_argument("Invalid contact count");for(auto v:{g.normal,g.targetUp,g.lastGroundUp})for(double x:v)finite(x);for(double x:g.travel)finite(x);for(double x:g.deltaTravel)finite(x);for(const auto& point:g.points)if(point)for(double x:*point)finite(x);}
}
static void validateTelemetry(const Telemetry& t){
 for(double x:{t.returnAngleDegrees,t.wheelScale,t.yawDamping,t.speed,t.slipAngle,t.sideSlip,t.longitudinalSpeed,t.driveForce,t.dragForce,t.frontForce,t.rearForce,t.yawTorque,t.verticalAcceleration,t.acceleration.x,t.acceleration.z,t.totalForce.x,t.totalForce.z})finite(x);
}
void validate(const Parameters& p,double dt){
 if(!std::isfinite(dt)||dt<=0||dt>1./30)throw std::invalid_argument("Physics dt must be finite and in (0, 1/30].");
#define DK_CHECK(k) if(!std::isfinite(p.k)||p.k<0)throw std::invalid_argument("Invalid parameter: " #k);
 DK_PARAMETER_FIELDS(DK_CHECK)
#undef DK_CHECK
 if(!(p.mass>0)||!(p.steerFalloff>0))throw std::invalid_argument("Mass and steering falloff must be positive.");
 if(p.driftMaxGauge-p.driftGaugeMinus<=1||std::floor(p.nitroSlots)!=p.nitroSlots||p.nitroSlots<1)throw std::invalid_argument("Invalid nitrogen capacity.");
 validateProfile(p.profile);validateProfile(p.contact);validateProfile(p.wall);
 finite(p.collider.rootHeight);if(p.collider.rootHeight<0)throw std::invalid_argument("Invalid root height");for(double size:p.collider.size)if(!std::isfinite(size)||size<=0)throw std::invalid_argument("Invalid collider size");for(auto offset:p.collider.contactOffsets)for(double x:offset)finite(x);
 if((p.autoChangeGather!=0&&p.autoChangeGather!=1)||(p.driftReturnProtect!=0&&p.driftReturnProtect!=1)||(p.autoSmallBoost!=0&&p.autoSmallBoost!=1)||(p.terrainMode!=0&&p.terrainMode!=1))throw std::invalid_argument("Invalid boolean option.");
}
static void landingDrift(State& s,const Input& input,const Parameters& p){
 if(!s.grounded||s.ahead||s.returnProtectLatched||!input.drift||input.steer==0||std::hypot(s.velocity.x,s.velocity.z)<p.minDriftSpeed)return;
 const double side=s.velocity.x*std::cos(s.heading)-s.velocity.z*std::sin(s.heading);
 const int direction=approximatelyZero(side)?0:side>0?-1:1;
 s.phase="trigger";s.triggerType=input.steer==direction?5:4;s.driftTime=0;s.totalDriftTime=0;s.nitroDriftTime=0;
 s.driftDirection=input.steer;s.lastDriftSteer=input.steer;s.returnDirection=direction;s.forceSlip=false;s.ahead=false;s.previousTrigger=true;s.hasTriggerCuttingOper=false;s.smallBoostQualified=false;
}
Telemetry telemetry(const State& s,const Input& input,const Parameters& p,const State& resistance,const Surface* surface){
 const double fx=std::sin(s.heading),fz=std::cos(s.heading),rx=fz,rz=-fx;
 Telemetry t;t.speed=std::hypot(s.velocity.x,s.velocity.z);t.longitudinalSpeed=s.velocity.x*fx+s.velocity.z*fz;
 const double lateral=s.velocity.x*rx+s.velocity.z*rz;
 t.sideSlip=approximatelyZero(t.speed)?0:lateral/t.speed;t.slipAngle=t.speed>1e-9?std::atan2(lateral,t.longitudinalSpeed):0;
 if(!s.grounded){
  t.driveForce=(input.throttle||input.brake)?p.airDriveForce*(input.brake?-1:1):0;
  const double horizontal=t.driveForce*std::cos(s.pitch);
  t.totalForce={horizontal*fx-p.airDrag*s.velocity.x,horizontal*fz-p.airDrag*s.velocity.z};
  t.acceleration={t.totalForce.x/p.mass,t.totalForce.z/p.mass};t.verticalAcceleration=(t.driveForce*std::sin(s.pitch)-p.airDrag*s.verticalVelocity-p.mass*49*p.airGravityFactor)/p.mass;
  t.dragForce=p.airDrag*t.speed;t.yawTorque=-p.airYawDamping*s.yawRate;t.yawDamping=p.airYawDamping;return t;
 }
 const bool drifting=s.phase!="grip",released=s.phase=="released";const double kmh=t.speed*3.6,angle=foldedAngle(t.slipAngle)*180/pi;
 const auto returning=driftReturn(s,input,t.slipAngle);t.driftReturning=returning.driftReturning;t.returnAngleDegrees=returning.returnAngleDegrees;
 double base;
 if(released)base=p.releasedDriveForce*(1+p.curve("forceDriftForwardForceBySpeedCurve",kmh))*(1+p.curve("forceDriftForceFactorCurve",angle))
  +p.curve("forceDriftForceFactorCurveAdd",angle)*p.curve("forceDriftForceFactorBySpeedCurveAdd",kmh);
 else if(drifting){base=p.driftDriveForce*(1+p.curve("driftForceFactorCurve",angle));
  if(s.phase=="trigger"){
   if(s.triggerType==2)base*=1+p.scalar("newDrift_1_TriggerForceFactor",.10000000149011612)*(1+p.curve("newDrift_1_TriggerForceFactorFixCurve",angle));
   else if(s.triggerType==3)base*=1+p.scalar("newDrift_2_TriggerForceFactor",.600000023841858);
   else if(s.triggerType==4)base*=1+p.scalar("newDrift_2_Reverse_TriggerForceFactor",0);
   else if(s.triggerType==5)base*=1+p.scalar("airTrigger_TriggerForceFactor",0);
  }
 }else base=p.driveForce*(1+p.curve("forwardForceCurve",kmh));
 t.driveForce=input.brake?(drifting?0:-base*tractionBoost(s,p)):input.throttle?base*tractionBoost(s,p):0;
 const bool rr=resistance.phase=="released";const auto returnResistance=driftReturn(resistance,input,t.slipAngle);
 double groundDrag=rr?p.driftQuadraticDrag:p.quadraticDrag*(drifting?p.heldDragMultiplier:1);
 if(resistance.phase=="trigger"){
  double factor=p.curve("driftGroundResistFactorCurve",angle);if(s.triggerType==3||s.triggerType==4||s.triggerType==5)factor*=1+p.curve("driftGroundResistFactorFixTrig2Curve",angle);
  groundDrag=(s.triggerType==4?.30000001192092896:s.triggerType==5?.5:.4000000059604645)*(1+factor);
 }else if(resistance.phase=="held"||resistance.phase=="slip"){
  const double af=1+p.curve("driftGroundResistFactorCurve",angle);
  if(s.driftTime<protectedSeconds(s,p))groundDrag=p.quadraticDrag*(input.drift&&!s.ahead?.800000011920929:.6000000238418579)*af;
  else if(returnResistance.driftReturning&&returnResistance.returnAngleDegrees>0)groundDrag=p.quadraticDrag*.550000011920929*af;
 }else if(s.phase=="grip"&&s.postDriftDragTime<=.5)groundDrag*=p.curve("normalStateGroundResistFactorCurve",s.postDriftDragTime)*(1+p.curve("normalStateGroundResistFactorFixCurve",angle));
 const double limitedAngle=std::min(std::abs(t.slipAngle),pi/2),sn=std::sin(limitedAngle);
 const double angleDrag=drifting?p.driftAngleDrag*sn*sn:0,steerDrag=rr&&input.steer*t.sideSlip>0?p.counterSteerDrag:0;
 const double speedDrag=rr?p.curve("forceDriftGroundResistByFactorCurve",kmh):0;
 t.dragForce=p.linearDrag*t.speed+groundDrag*(1+angleDrag+speedDrag+steerDrag)*t.speed*t.speed;
 const auto wheels=wheelForces(s,input,p,t,returning,resistance.phase);
 t.frontForce=wheels.frontForce;t.rearForce=wheels.rearForce;t.yawDamping=wheels.yawDamping;t.wheelScale=wheels.wheelScale;
 t.yawTorque=.5*(t.frontForce-t.rearForce)-t.yawDamping*s.yawRate;
 const double resistanceScale=t.speed>1e-9?t.dragForce/t.speed:0,horizontal=t.driveForce*std::cos(s.pitch)-wheels.tireDragForce;
 V3 force{fx*horizontal+rx*wheels.lateralForce-s.velocity.x*resistanceScale,0,fz*horizontal+rz*wheels.lateralForce-s.velocity.z*resistanceScale};
 const bool suppress=input.brake&&s.velocity.x*s.velocity.x+s.verticalVelocity*s.verticalVelocity+s.velocity.z*s.velocity.z<=p.contact.scalar("brakeNoGravitySpeed",5);
 force[1]=t.driveForce*std::sin(s.pitch)-p.linearDrag*s.verticalVelocity-(suppress?0:p.mass*49*.800000011920929);
 if(!surface||!surface->nativeContact)force=projectToSurface(force,surface?*surface:sampleTerrain(s.position,p.terrainMode));
 t.totalForce={force[0],force[2]};t.acceleration={force[0]/p.mass,force[2]/p.mass};t.verticalAcceleration=force[1]/p.mass;return t;
}
StepResult step(State state,const Input& input,const Parameters& p,double dt,const World* world){
 validate(p,dt);validateState(state);if(input.steer< -1||input.steer>1)throw std::invalid_argument("Invalid steering input");const bool wasGrounded=state.grounded;
 if(world)state=world->prepare(state,p,dt);
 if(world&&!wasGrounded)landingDrift(state,input,p);
 if(input.brake){state.boostRemaining=0;state.smallBoostRemaining=0;state.startBoostRemaining=0;state.smallBoostNitroQueued=false;}
 const bool requested=input.boost&&!input.brake;
 Surface surface;const Surface* sp=nullptr;if(world){surface=world->sample(state);sp=&surface;}
 const auto initial=telemetry(state,input,p,state,sp);validateTelemetry(initial);
 State boosted=requestNitro(state,requested,p);if(boosted.boostRemaining>0)boosted.startBoostRemaining=0;
 State next=state.grounded?updateDriftPhase(boosted,input,p,initial,dt):boosted;
 updateSmallBoost(state,next,input,p,initial,dt);
 const bool autoBlocked=next.boostRemaining>0||next.smallBoostRemaining>0||next.startBoostRemaining>0;
 State resistance=next;if(next.grounded&&next.phase=="trigger"&&next.driftTime+dt>=triggerSeconds(next,p))resistance.phase=next.forceSlip?"released":input.drift?"held":"slip";
 if(world){surface=world->sample(next);sp=&surface;}
 const auto forces=telemetry(next,input,p,resistance,sp);validateTelemetry(forces);next.phase=resistance.phase;
 Vec2 velocity{state.velocity.x+forces.acceleration.x*dt,state.velocity.z+forces.acceleration.z*dt};
 const double speed=std::hypot(velocity.x,velocity.z),limit=next.phase!="grip"?p.driftMaxSpeed:next.boostRemaining>0?p.boostMaxSpeed:p.maxSpeed,growth=std::max(initial.speed,limit);
 if(state.grounded&&speed>growth&&speed>0){const double scale=growth/speed;velocity.x*=scale;velocity.z*=scale;}
 next.yawRate=integrateYaw(state.yawRate,.5*(forces.frontForce-forces.rearForce),forces.yawDamping,p.mass,dt);
 next.velocity=velocity;next.position={state.position.x+velocity.x*dt,state.position.z+velocity.z*dt};
 next.heading=state.heading+next.yawRate*dt;
 if(world){next.verticalVelocity=state.verticalVelocity+forces.verticalAcceleration*dt;alignGround(next,dt);
  next.position={state.position.x+next.velocity.x*dt,state.position.z+next.velocity.z*dt};
  next=world->constrain(state,next,(next.verticalVelocity-state.verticalVelocity)/dt,dt,p,input.drift,true);
 }else advanceContact(state,next,p.terrainMode,forces.verticalAcceleration,dt,p,input.drift);
 if(!world){if(!next.grounded&&state.pitch>0)next.targetPitch-=p.airPitchSpeed*dt;
  next.pitch=state.pitch+(next.targetPitch-state.pitch)*std::min(1.,10*dt);if(!wasGrounded)landingDrift(next,input,p);}
 next.previousSlipAngle=initial.slipAngle;next.previousSteer=input.steer;next.steerTime+=dt;
 next.previousSideSlip=initial.sideSlip;next.previousVelocityRatio=velocityRatio(initial);
 next.timeSinceDriftEnd+=dt;next.postDriftDragTime+=dt;
 const auto remaining=[dt](double value){const double v=value-dt;return v>dt*1e-9?v:0;};
 next.boostRemaining=remaining(next.boostRemaining);next.startBoostRemaining=remaining(next.startBoostRemaining);next.smallBoostRemaining=remaining(next.smallBoostRemaining);
 next.previousDrift=input.drift;next.previousBoost=input.boost;++next.tick;
 next=requestNitro(next,requested,p);
 State gather=next;gather.grounded=state.grounded&&next.grounded;gather.velocity=state.velocity;gather.verticalVelocity=state.verticalVelocity;gather.heading=state.heading;
 collectNitro(gather,p,dt,!autoBlocked);
 // Copy only the nitrogen manager's fields; PipeValues above deliberately use the old pose.
 next.boostRemaining=gather.boostRemaining;next.nitroGauge=gather.nitroGauge;next.nitroPending=gather.nitroPending;next.nitroFullTime=gather.nitroFullTime;
 next.nitroStock=gather.nitroStock;next.nitroCollected=gather.nitroCollected;next.nitroUsed=gather.nitroUsed;next.nitroWasted=gather.nitroWasted;
 next.nitroDriftTime=gather.nitroDriftTime;next.nitroLastDirection=gather.nitroLastDirection;next.nitroDirectionTime=gather.nitroDirectionTime;next.nitroReverseBonuses=gather.nitroReverseBonuses;
 next=requestNitro(next,requested,p);if(next.boostRemaining>0)next.startBoostRemaining=0;
 if(!input.brake)finishNitroSmallBoost(next,p);
 if(state.grounded&&next.grounded){next.driftTime=next.phase=="grip"?0:next.driftTime+dt;next.totalDriftTime=next.phase=="grip"?0:next.totalDriftTime+dt;}
 if(world){surface=world->sample(next);sp=&surface;}
 validateState(next);const auto resultTelemetry=telemetry(next,input,p,next,sp);validateTelemetry(resultTelemetry);return {next,resultTelemetry};
}
}

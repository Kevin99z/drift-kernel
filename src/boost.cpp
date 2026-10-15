#include "driftkernel/kernel.hpp"
#include <limits>

namespace driftkernel {
namespace {
void finishGauge(State& s,const Parameters& p) {
 if(s.nitroStock<p.nitroSlots) {s.nitroStock++;s.nitroCollected++;}
 else s.nitroWasted++;
 s.nitroGauge=0;s.nitroPending=0;s.nitroFullTime=0;
}
void generateSmallBoost(State& s,const Parameters& p,bool isDouble) {
 s.smallBoostReadyAge=0;s.smallBoostReadyRemaining=p.smallBoostWindow;s.smallBoostIsDouble=isDouble;
}
void triggerSmallBoost(State& s,const Parameters& p) {
 const double duration=s.smallBoostIsDouble?p.smallBoostDoubleDuration:p.smallBoostDuration;
 if(s.startBoostRemaining>=duration)return;
 s.startBoostRemaining=0;
 s.smallBoostChain=s.smallBoostRemaining>0 && s.boostRemaining<=0?std::fmod(s.smallBoostChain+1,3):0;
 s.smallBoostRemaining=std::max(s.smallBoostRemaining,duration);
 if(s.boostRemaining>0)s.boostRemaining=std::max(s.boostRemaining,duration);
 s.smallBoostReadyRemaining=0;s.smallBoostIsDouble=false;s.smallBoostUsed++;
 s.smallBoostNitroQueued=false;
 if(s.smallBoostDoubleCached) {
  s.smallBoostDoubleCached=false;s.smallBoostDoubleDelay=p.smallBoostDoubleDelay;
  if(s.smallBoostDoubleDelay==0)generateSmallBoost(s,p,true);
 }
}
double startBoostDuration(const Parameters& p) {
 const double source=p.scalar("startBoostTime",1350)/1000;
 return p.startBoostDuration>0?std::max(source,std::min(5.0,p.startBoostDuration)):source;
}
double startBoostFactor(const Parameters& p,double step) {
 const double factor=step==1?1:step==2?.95:step==3?.9:std::numeric_limits<double>::quiet_NaN();
 return p.scalar("startBoostForceFactor",1.659999966621399)*factor;
}
}

State requestNitro(const State& state,bool requested,const Parameters& p) {
 State next=state;
 if(requested && next.boostRemaining<=1e-9 && next.nitroStock>0 && p.boostDuration>0) {
  next.nitroStock--;next.nitroUsed++;next.boostRemaining=p.boostDuration;
 }
 return next;
}

// Only NitroState fields are changed; all kinematics and boost opportunities remain owned by the caller.
void collectNitro(State& state,const Parameters& p,double dt,bool allowAutoGather) {
 const double capacity=p.driftMaxGauge-p.driftGaugeMinus;
 if(!state.grounded) {
  if(state.nitroGauge+std::max(0.0,state.nitroPending)+1>=capacity)finishGauge(state,p);
  return;
 }
 if(state.phase!="grip") {
  const double sine=std::sin(state.heading),cosine=std::cos(state.heading);
  const double lateral=state.velocity.x*cosine-state.velocity.z*sine;
  const double forward=state.velocity.x*sine+state.velocity.z*cosine;
  const double direction=std::abs(lateral)<=std::ldexp(1.0,-149)?0:lateral>0?-1:1;
  state.nitroDirectionTime+=dt;
  if(direction!=state.nitroLastDirection) {
   if(state.nitroLastDirection!=0 && state.boostRemaining>0
      && state.nitroDirectionTime>=p.reverseGatherMinTime && p.reverseGatherNitro>0) {
    state.nitroGauge+=p.reverseGatherNitro;state.nitroReverseBonuses++;
   }
   state.nitroDirectionTime=0;
  }
  state.nitroLastDirection=direction;
  const double angle=std::atan2(std::abs(lateral),std::abs(forward))*180/pi;
  const double speedKmh=std::hypot(lateral,forward)*3.6;
  const double angleFactor=state.phase=="released"?1+p.curve("forceDriftGaugeByAngleCurve",angle):1;
  double triggerFactor=1;
  if(state.phase=="trigger") {
   if(state.triggerType==2)triggerFactor=1+p.scalar("newDrift_1_TriggerGaugeFactor",-.8999999761581421);
   else if(state.triggerType==3 && !state.hasTriggerCuttingOper)
    triggerFactor=(1+p.scalar("newDrift_2_TriggerGaugeFactor",.800000011920929))
      *(1+p.curve("newDrift_2_TriggerGaugeCurve",speedKmh));
   else if(state.triggerType==5)
    triggerFactor=(1+p.scalar("airTrigger_TriggerGaugeFactor",.699999988079071))
      *(1+p.curve("airTrigger_TriggerGaugeCurve",speedKmh));
  }
  const double subtypeFactor=state.triggerType==2?.75:1;
  const double decay=1-p.curve("driftGaugeDecayCurve",angle);
  const double ageFactor=1+p.curve("driftGaugeDecayCurveByDriftTime",state.nitroDriftTime);
  const double speedFactor=1+p.curve("driftGaugeFactorBySpeedCurve",speedKmh);
  const double pressFactor=state.previousDrift && state.driftTime>triggerSeconds(state,p)
    && (state.phase=="released" || state.driftTime>protectedSeconds(state,p))?1.25:1;
  state.nitroPending+=5.4*dt*(.9*lateral*lateral+.1*forward*forward)*p.driftGaugeFactor
    *angleFactor*triggerFactor*subtypeFactor*decay*ageFactor*speedFactor*pressFactor;
  state.nitroDriftTime+=dt;
  if(p.autoChangeGather && state.nitroGauge+state.nitroPending>=capacity) {
   // Compare the previous accumulated age before advancing the settlement timer.
   if(state.nitroFullTime+1e-9>=.01) {
    state.nitroGauge=capacity+1;state.nitroPending=0;state.nitroFullTime=0;
   } else state.nitroFullTime+=dt;
  } else state.nitroFullTime=0;
 } else {
  state.nitroGauge+=std::max(0.0,state.nitroPending);state.nitroPending=0;state.nitroFullTime=0;
  state.nitroDriftTime=0;state.nitroLastDirection=0;state.nitroDirectionTime=0;
 }
 const double speed=std::hypot(state.velocity.x,state.velocity.z,state.verticalVelocity);
 if(allowAutoGather && state.phase=="grip" && state.boostRemaining<=0 && state.smallBoostRemaining<=0
    && state.startBoostRemaining<=0 && speed>p.scalar("normalGaugeMinSpeed",30)) {
  state.nitroGauge+=speed*dt*p.scalar("normalGaugeFactor",17)*p.autoGatherFactor;
 }
 if((state.phase=="grip" || p.autoChangeGather) && state.nitroGauge+1>=capacity)finishGauge(state,p);
}

void finishNitroSmallBoost(State& s,const Parameters& p) {
 if(!s.smallBoostNitroQueued || s.boostRemaining>0 || !s.grounded || s.phase!="grip")return;
 s.smallBoostNitroQueued=false;
 if(s.smallBoostReadyRemaining<=0)return;
 generateSmallBoost(s,p,s.smallBoostIsDouble);
 if(p.autoSmallBoost)triggerSmallBoost(s,p);
}

void updateSmallBoost(const State& old,State& next,const Input& input,const Parameters& p,
                      const Telemetry& k,double dt) {
 const bool normal=next.grounded && next.phase=="grip";
 next.smallBoostReleaseAge+=dt;
 if((old.previousDrift && !input.drift)
    || (old.grounded && old.phase!="grip" && normal && next.lastDriftWasBroken)) {
  next.smallBoostReleaseSteer=input.steer?input.steer:old.previousSteer?old.previousSteer:old.smallBoostReleaseSteer;
  next.smallBoostReleaseAge=0;
 }
 if(next.boostRemaining>0 && next.smallBoostReadyRemaining>0)next.smallBoostNitroQueued=true;
 if(next.smallBoostReadyRemaining>0 && !next.smallBoostNitroQueued) {
  next.smallBoostReadyAge+=dt;
  next.smallBoostReadyRemaining=normal && next.smallBoostReadyAge>p.smallBoostWindow
    ?0:std::max(std::numeric_limits<double>::epsilon(),p.smallBoostWindow-next.smallBoostReadyAge);
  if(next.smallBoostReadyRemaining==0)next.smallBoostIsDouble=false;
 }
 if(old.grounded && old.phase!="grip") {
  if(velocityRatio(k)>p.smallBoostMinRatio)next.smallBoostQualified=true;
  if(next.phase=="grip") {
   if(next.smallBoostQualified && old.totalDriftTime>=p.smallBoostMinDriftTime
      && velocityRatio(k)<p.smallBoostMinRatio) {
    const double lateral=k.sideSlip*k.speed;
    const double direction=approximatelyZero(lateral)?0:lateral>0?-1:1;
    next.smallBoostDoubleDelay=0;
    const bool alreadySaved=next.smallBoostNitroQueued && next.smallBoostReadyRemaining>0;
    next.smallBoostDoubleCached=alreadySaved || (direction!=next.smallBoostReleaseSteer
      && next.smallBoostReleaseAge<=p.smallBoostDoubleCheckTime+dt*1e-9);
    generateSmallBoost(next,p,false);
   }
   next.smallBoostQualified=false;
  }
 } else if(old.grounded && next.phase!="grip")next.smallBoostQualified=false;
 if(normal && next.smallBoostDoubleDelay>0) {
  next.smallBoostDoubleDelay=std::max(0.0,next.smallBoostDoubleDelay-dt);
  if(next.smallBoostDoubleDelay==0) {
   generateSmallBoost(next,p,true);next.smallBoostDoubleCached=false;
  }
 }
 const bool manual=input.smallBoost && !old.previousSmallBoost;
 if(next.boostRemaining>0 && next.smallBoostReadyRemaining>0)next.smallBoostNitroQueued=true;
 const bool automatic=p.autoSmallBoost && normal && !next.smallBoostIsDouble
   && next.boostRemaining<=0 && !next.smallBoostNitroQueued;
 if(!input.brake && next.smallBoostReadyRemaining>0 && (manual || automatic))triggerSmallBoost(next,p);
 if(next.boostRemaining>0 && next.smallBoostReadyRemaining>0)next.smallBoostNitroQueued=true;
 next.previousSmallBoost=input.smallBoost;
}

double tractionBoost(const State& s,const Parameters& p) {
 if(s.boostRemaining>0)return p.boostMultiplier;
 if(s.startBoostRemaining>0)return startBoostFactor(p,s.startBoostStep);
 if(!(s.smallBoostRemaining>0))return 1;
 if(s.smallBoostChain==0)return s.smallBoostIsDouble?p.smallBoostDoubleMultiplier:p.smallBoostMultiplier;
 if(s.smallBoostChain==1)return 1.9199999570846558;
 if(s.smallBoostChain==2)return 1.940000057220459;
 return std::numeric_limits<double>::quiet_NaN();
}

void triggerStartBoost(State& s,const Parameters& p,int step) {
 if(s.boostRemaining>0)return;
 s.startBoostRemaining=startBoostDuration(p);s.startBoostStep=step;
 s.startBoostUsed++;s.smallBoostRemaining=0;
}
}

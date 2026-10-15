#include "driftkernel/kernel.hpp"

namespace driftkernel {

double foldedAngle(double angle) {
  const double cosine=std::abs(std::cos(angle));
  return std::acos(std::isnan(cosine)?cosine:std::min(1.,cosine));
}

bool approximatelyZero(double value) {
  return std::abs(value)<9.4039548065783e-38;
}

double triggerSeconds(const State& state,const Parameters& p) {
  return state.triggerType==2 || state.triggerType==4
    ?0.17000000178813934:p.triggerDuration;
}

double protectedSeconds(const State& state,const Parameters& p) {
  return triggerSeconds(state,p)+p.minDriftDuration;
}

double velocityRatio(const Telemetry& k) {
  return approximatelyZero(k.longitudinalSpeed)?0
    :std::abs(k.sideSlip*k.speed/k.longitudinalSpeed);
}

namespace {
bool keepDrift(const State& s,const Input& input,const Parameters& p,
               const Telemetry& k,double dt,bool previousRatios=false) {
  const double b=previousRatios?s.previousSideSlip:k.sideSlip;
  const double ratio=previousRatios?s.previousVelocityRatio:velocityRatio(k);
  if(ratio>driftSustainRatio)return true;
  const double angle=foldedAngle(k.slipAngle);
  bool keep=false;
  if(angle>p.exitAngle)keep=input.steer!=0
    ?input.steer*b<=0 && s.yawRate!=0
    :angle>=foldedAngle(s.previousSlipAngle) && b*s.yawRate<=0 && s.yawRate!=0;
  const double trigger=triggerSeconds(s,p),protectedEnd=protectedSeconds(s,p);
  const bool lastSlipTime=s.driftTime-dt>=trigger && s.driftTime-dt<=protectedEnd;
  const bool slipTime=!s.forceSlip && s.driftTime>=trigger && s.driftTime<=protectedEnd;
  if((lastSlipTime && input.drift && !s.previousDrift) || s.ahead || s.driftTime<=trigger || slipTime)return keep;
  if(input.steer!=0 && input.drift)keep=true;
  return keep;
}
}

State updateDriftPhase(const State& state,const Input& input,const Parameters& p,
                       const Telemetry& k,double dt) {
  State s=state;
  const bool pressed=input.drift && !state.previousDrift;
  const double lateralDirection=k.sideSlip<0?1:k.sideSlip>0?-1:0;
  if(state.previousDrift && !input.drift)s.lastReleaseDriftDirection=lateralDirection;
  s.forceSlip=(!input.drift || state.ahead) && k.speed>p.exitDriftSpeed
    && keepDrift(state,input,p,k,dt,true);
  if(state.phase!="grip" && state.driftTime>=triggerSeconds(state,p) && !s.forceSlip
      && input.drift && input.steer!=0 && state.lastDriftSteer!=0 && input.steer!=state.lastDriftSteer) {
    s.hasTriggerCuttingOper=true;
    s.returnSteer=state.lastDriftSteer;
    s.returnDirection=lateralDirection;
  }
  if(!input.drift)s.returnProtectLatched=false;
  if(input.steer!=state.previousSteer) {
    s.steerTime=0;s.steerCurveHighAngle=foldedAngle(k.slipAngle)>52*pi/180;
  }
  const auto begin=[&](double type) {
    s.phase="trigger";s.triggerType=type;s.driftTime=0;s.driftDirection=input.steer;
    s.returnDirection=lateralDirection;
    if(state.phase=="grip") {s.nitroDriftTime=0;s.totalDriftTime=0;}
    else s.retriggers++;
  };
  const auto end=[&](bool broken) {
    s.phase="grip";s.driftDirection=0;s.timeSinceDriftEnd=0;
    if(broken)s.lastReleaseDriftDirection=lateralDirection;
    s.lastDriftWasBroken=broken;
    if(!broken && state.totalDriftTime>0.8999999761581421)s.postDriftDragTime=0;
    s.driftTime=0;s.totalDriftTime=0;s.lastDriftSteer=0;
  };
  if(state.phase=="grip") {
    if(input.drift && input.steer!=0 && k.speed>=p.minDriftSpeed && !s.returnProtectLatched && !s.ahead) {
      const bool rapid=state.timeSinceDriftEnd<.5 && !state.lastDriftWasBroken;
      begin(rapid?(input.steer*state.lastReleaseDriftDirection<0?4:3):1);
    }
  } else {
    const bool mature=state.driftTime>protectedSeconds(state,p);
    const bool forceSlip=s.forceSlip;
    const bool keep=keepDrift(s,input,p,k,dt);
    if(state.driftTime<triggerSeconds(state,p))s.phase="trigger";
    else s.phase=forceSlip?"released":input.drift?"held":"slip";
    if(!mature && pressed && input.steer!=0 && input.steer==state.lastDriftSteer)s.ahead=true;
    if(mature) {
      if(k.speed<p.exitDriftSpeed) {end(false);s.returnSteer=0;s.returnDirection=0;}
      else if(!forceSlip && input.drift && input.steer==0 && !keep)end(true);
      else if(!forceSlip && !(keep && input.drift))end(false);
      else if(!forceSlip && p.driftReturnProtect && (s.returnProtectLatched
        || (s.hasTriggerCuttingOper && foldedAngle(k.slipAngle)<pi/6))) {
        s.returnProtectLatched=true;end(true);
      }
      else if(!forceSlip && pressed && input.steer!=0 && input.steer==state.lastDriftSteer)begin(2);
    }
  }
  const bool isTrigger=s.phase!="grip" && s.driftTime<=triggerSeconds(s,p);
  const bool isSlip=s.phase!="grip" && !s.forceSlip && s.driftTime>=triggerSeconds(s,p) && s.driftTime<=protectedSeconds(s,p);
  if(s.ahead && !isTrigger && !isSlip && (!input.drift || input.steer==0))s.ahead=false;
  if(s.phase!="grip" && !s.forceSlip && input.drift && input.steer!=0)s.lastDriftSteer=input.steer;
  if(state.previousTrigger && s.phase!="trigger")s.hasTriggerCuttingOper=false;
  s.previousTrigger=s.phase=="trigger";
  return s;
}

ReturnInfo driftReturn(const State& state,const Input& input,double slipAngle) {
  const double angle=foldedAngle(slipAngle)*180/pi;
  bool active=false;
  double signedAngle=angle;
  if(state.phase=="held" && input.drift && input.steer!=0) {
    if(slipAngle<0) {
      if(input.steer==-1)active=state.returnSteer>0;
      else if(state.returnDirection==-1 && state.returnSteer<0) {active=true;signedAngle=-angle;}
    } else {
      if(input.steer==1)active=state.returnSteer<0;
      else if(state.returnDirection==1 && state.returnSteer>0) {active=true;signedAngle=-angle;}
    }
  }
  return {active,active?signedAngle:0};
}

WheelForces wheelForces(const State& state,const Input& input,const Parameters& p,
                        const Telemetry& k,ReturnInfo returning,const std::string& resistancePhase) {
  const auto curve=[&](const std::string& name,double x) {return p.curve(name,x);};
  const double speedKmh=k.speed*3.6;
  const double angle=foldedAngle(k.slipAngle)*180/pi;
  const double b=k.sideSlip;
  const bool sameDirection=input.steer*b<0;
  const bool backward=input.brake && k.longitudinalSpeed<=0;
  const double direction=backward?-1:1;
  const double rawDelta=input.steer*p.maxSteer;
  const double attenuatedDelta=rawDelta*std::exp(-std::abs(k.longitudinalSpeed/p.steerFalloff));
  const double frontGrip=p.mass*9.8*p.frontGrip;
  const double rearGrip=p.mass*9.8*p.rearGrip;
  double frontForce=0,rearForce=0,wheelScale=1;
  bool translate=false;
  if(k.speed<=5) {
    const double lowSlip=b*k.speed/5;
    const double delta=k.speed<.5?0:direction*attenuatedDelta;
    frontForce=frontGrip*(delta-lowSlip);
    rearForce=-rearGrip*lowSlip;
    translate=true;
  } else if(state.phase=="grip") {
    double angleCoef=0;
    if(!input.brake && k.longitudinalSpeed>0) {
      angleCoef=curve(angle<foldedAngle(state.previousSlipAngle)*180/pi
        ?"normalStatesRecoverSteerCoefBySpeedCurve":"normalStatesSteerCoefBySpeedCurve",speedKmh);
    }
    frontForce=frontGrip*(direction*attenuatedDelta*(1+angleCoef)-b);
    rearForce=-rearGrip*b;
    wheelScale=1+curve(state.steerCurveHighAngle
      ?"noramlStatesSteerFactorByTimeCurve2":"noramlStatesSteerFactorByTimeCurve",state.steerTime);
    translate=true;
  } else if(state.phase=="trigger") {
    rearForce=-frontGrip*rawDelta;
    wheelScale=state.triggerType==2?.1850000023841858*(1+curve("newDrift_1_TrigFactorCurve",angle))
      :state.triggerType==3?.1899999976158142:state.triggerType==4?.23000000417232513
      :state.triggerType==5?.2199999988079071:p.scalar("driftTrigFactor",.2150000035762787);
    if((!input.drift || state.ahead) && state.triggerType!=2) {
      wheelScale*=1+curve(sameDirection?"sameDir_driftTrigFactorWhenNoInputDriftBySpeed"
        :"diffDir_driftTrigFactorWhenNoInputDriftBySpeed",speedKmh);
    }
    if(backward)std::swap(frontForce,rearForce);
    translate=true;
  } else if(state.phase=="released") {
    const double bias=p.slipBack*(b>=0?1:-1);
    frontForce=frontGrip*(direction*attenuatedDelta-b+bias);
    rearForce=rearGrip*(-b-bias);
    if(input.steer==0) {
      wheelScale=curve("forceDriftSlipFactorCurve",speedKmh)
        *(1+curve("forceDriftLateralForceFactorCurve",angle));
    } else if(sameDirection) {
      wheelScale=p.scalar("manualForceDriftSlipFactor_SameDir",.18000000715255737)*(1+curve("sameDir_forceDriftForceFactorCurve",speedKmh))
        *(1+curve("sameDir_forceDriftForceAngleFactorCurve",angle));
      const double extraAngle=curve("forceSamDriftLateralFactorByAngCurveX",angle);
      const double extraSpeed=curve("forceSamDriftLateralFactorBySpCurveX",speedKmh);
      if(extraAngle>.05 && extraSpeed>.05)wheelScale*=1+extraAngle+extraSpeed;
    } else {
      wheelScale=p.scalar("manualForceDriftSlipFactor",.24500000476837158)*(1+curve("diffDir_forceDriftForceFactorCurve",speedKmh))
        *(1+curve("diffDir_forceDriftForceAngleFactorCurve",angle));
    }
  } else {
    frontForce=frontGrip*(direction*rawDelta-b);
    rearForce=-rearGrip*b;
    const auto& returnKeys=p.profile.keys("returnDriftByAngleFactorCurve");
    if(!input.drift || state.ahead) {
      wheelScale=.1599999964237213*(1+curve(sameDirection?"sameDir_normalDriftFactorWhenNoInputDriftBySpeed"
        :"diffDir_normalDriftFactorWhenNoInputDriftBySpeed",speedKmh));
    } else if(!returnKeys.empty() && input.steer!=0 && returning.driftReturning
      && returning.returnAngleDegrees>=returnKeys.front().time
      && returning.returnAngleDegrees<=returnKeys.back().time) {
      wheelScale=p.scalar(state.boostRemaining>0?"returnDriftSlipFactor_WhenBoost":"returnDriftSlipFactor",.22200000286102295)*(1+curve("returnDriftSlipFactorCurve",speedKmh))
        *(1+curve("returnDriftByAngleFactorCurve",returning.returnAngleDegrees));
    } else {
      double lateral=curve("driftLateralForceFactorCurve",angle);
      const double extraSpeed=curve("driftLateralFactorBySpCurveX",speedKmh);
      const double extraAngle=curve("driftLateralFactorByAngCurveX",angle);
      if(extraSpeed>.05 && extraAngle>.05)lateral+=extraSpeed+extraAngle;
      wheelScale=.1599999964237213*(1+lateral)*(1+curve("driftLateralForceFactorBySpeedCurve",speedKmh)
        *curve("driftLateralForceFactorByAngelCurve",angle));
    }
  }
  if(k.speed>5 && state.phase!="grip" && input.brake) {
    if(backward)wheelScale*=1+curve("driftBackTorsionCurve",angle);
    else if((b>0 && input.steer<=0) || (b<0 && input.steer>=0))
      wheelScale*=1+curve("driftTorsionCurve",angle);
  }
  frontForce*=wheelScale;
  rearForce*=wheelScale;
  double groundDamping=p.mass*9.8*p.torqueResistFactor/std::max(k.speed,5.);
  if(resistancePhase=="trigger")groundDamping=0;
  else if(resistancePhase=="released")groundDamping*=p.forceDriftTorqueResistFactor
    *(1+curve("forceDriftTorqueResistFactorCurve",angle));
  else if(resistancePhase=="held" || resistancePhase=="slip")groundDamping*=p.normalDriftTorqueResistFactor
    *(1+curve("torqueResistFactorCurve",speedKmh));
  return {frontForce,rearForce,translate?frontForce+rearForce:0,0,wheelScale,p.linearDrag+groundDamping};
}

double integrateYaw(double yawRate,double appliedTorque,double damping,double mass,double dt) {
  const double inverseInertia=12/mass;
  const double resistanceDelta=-yawRate*damping*dt*inverseInertia;
  const double sign=resistanceDelta==0 || std::isnan(resistanceDelta)
    ?resistanceDelta:resistanceDelta>0?1:-1;
  const double limitedDelta=sign*std::min(std::abs(resistanceDelta),std::abs(yawRate));
  return yawRate+limitedDelta+appliedTorque*dt*inverseInertia;
}
}

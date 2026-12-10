#include "driftkernel/kernel.hpp"
#include <cassert>
#include <cmath>
#include <limits>
using namespace driftkernel;
namespace {
void near(double a,double b) { assert(std::abs(a-b)<1e-10); }
Parameters boostParameters() {
 Parameters p;
 p.boostDuration=2;p.boostMultiplier=3;p.nitroSlots=2;
 p.driftMaxGauge=100;p.driftGaugeFactor=1;p.reverseGatherMinTime=.1;p.reverseGatherNitro=5;
 p.smallBoostDuration=.4;p.smallBoostDoubleDuration=.6;p.smallBoostDoubleDelay=.1;
 p.smallBoostWindow=2;p.smallBoostMinRatio=1;p.smallBoostMinDriftTime=.3;
 p.smallBoostDoubleCheckTime=.5;p.smallBoostMultiplier=1.5;p.smallBoostDoubleMultiplier=1.6;
 p.profile.scalars["startBoostForceFactor"]=2;p.profile.scalars["startBoostTime"]=1200;
 return p;
}
void nitroRequestExpiresBeforeReuse() {
 const auto p=boostParameters();State s;s.nitroStock=2;s.boostRemaining=2e-9;s.position.x=123;
 auto n=requestNitro(s,true,p);assert(n.nitroStock==2 && n.nitroUsed==0);
 s.boostRemaining=1e-9;n=requestNitro(s,true,p);
 assert(n.nitroStock==1 && n.nitroUsed==1 && n.boostRemaining==2 && n.position.x==123);
 assert(s.nitroStock==2);assert(requestNitro(s,false,p).nitroStock==2);
}
void airborneFilledGaugeConvertsOnlyOnce() {
 auto p=boostParameters();State s;s.grounded=false;s.phase="held";s.nitroGauge=40;s.nitroPending=59;
 s.smallBoostRemaining=.7;s.verticalVelocity=100;
 collectNitro(s,p,.1);assert(s.nitroStock==1 && s.nitroCollected==1);
 assert(s.nitroGauge==0 && s.nitroPending==0 && s.smallBoostRemaining==.7 && s.verticalVelocity==100);
 collectNitro(s,p,.1);assert(s.nitroStock==1);
 s.nitroStock=2;s.nitroGauge=100;collectNitro(s,p,.1);assert(s.nitroWasted==1 && s.nitroGauge==0);
}
void driftGaugeSettlesAfterTimerComparison() {
 auto p=boostParameters();p.autoChangeGather=1;State s;s.phase="held";s.velocity={10,0};
 collectNitro(s,p,.1);near(s.nitroPending,48.6);assert(s.nitroDriftTime==.1 && s.nitroFullTime==0);
 collectNitro(s,p,.1);near(s.nitroPending,97.2);assert(s.nitroStock==0);
 collectNitro(s,p,.1);assert(s.nitroStock==0);near(s.nitroFullTime,.1);
 collectNitro(s,p,.1);assert(s.nitroStock==1 && s.nitroFullTime==0 && s.nitroPending==0);
 p.autoChangeGather=0;s.phase="grip";s.nitroPending=40;collectNitro(s,p,.1,false);
 assert(s.nitroGauge==40 && s.nitroDriftTime==0 && s.nitroDirectionTime==0);
}
void reversalAndFull3dAutoGather() {
 auto p=boostParameters();State s;s.phase="held";s.velocity={-2,0};s.nitroLastDirection=-1;
 s.nitroDirectionTime=.1;s.boostRemaining=1;
 collectNitro(s,p,.01);assert(s.nitroGauge==5 && s.nitroReverseBonuses==1 && s.nitroLastDirection==1);
 near(s.nitroPending,.1944);assert(s.nitroDirectionTime==0);
 s=State{};s.verticalVelocity=40;p.autoGatherFactor=.5;p.profile.scalars["normalGaugeFactor"]=2;
 collectNitro(s,p,.25);assert(s.nitroGauge==10 && s.verticalVelocity==40);
 s.startBoostRemaining=.1;collectNitro(s,p,.25);assert(s.nitroGauge==10);
}
void profileCurvesAndTriggerSubtypePrecedence() {
 auto p=boostParameters();p.driftMaxGauge=1000;
 p.profile.curves["forceDriftGaugeByAngleCurve"]={{0,3,0,0}};
 p.profile.curves["newDrift_2_TriggerGaugeCurve"]={{0,.5,0,0}};
 p.profile.curves["airTrigger_TriggerGaugeCurve"]={{0,1,0,0}};
 p.profile.scalars["newDrift_1_TriggerGaugeFactor"]=-.5;
 p.profile.scalars["newDrift_2_TriggerGaugeFactor"]=2;
 p.profile.scalars["airTrigger_TriggerGaugeFactor"]=1;
 State s;s.phase="trigger";s.triggerType=3;s.velocity={10,0};s.forceSlip=true;
 collectNitro(s,p,.01);near(s.nitroPending,21.87);
 s.nitroPending=0;s.hasTriggerCuttingOper=true;collectNitro(s,p,.01);near(s.nitroPending,4.86);
 s.nitroPending=0;s.triggerType=2;collectNitro(s,p,.01);near(s.nitroPending,1.8225);
 s.nitroPending=0;s.triggerType=5;collectNitro(s,p,.01);near(s.nitroPending,19.44);
 s.nitroPending=0;s.triggerType=1;s.phase="released";s.previousDrift=true;s.driftTime=1;s.nitroDriftTime=1;
 p.triggerDuration=.2;p.minDriftDuration=.4;
 p.profile.curves["driftGaugeDecayCurve"]={{0,.25,0,0}};
 p.profile.curves["driftGaugeDecayCurveByDriftTime"]={{0,0,1,1},{1,1,1,1}};
 p.profile.curves["driftGaugeFactorBySpeedCurve"]={{0,.5,0,0}};
 collectNitro(s,p,.01);near(s.nitroPending,54.675);near(s.nitroDriftTime,1.01);
}
void releasedDriftQueuesThenReleasesDoubleSmallBoost() {
 auto p=boostParameters();p.autoSmallBoost=1;State old;old.phase="held";old.previousDrift=true;
 old.totalDriftTime=.4;old.previousSteer=1;State next=old;next.phase="grip";next.smallBoostQualified=true;
 next.boostRemaining=.2;Input input;input.steer=1;Telemetry k;k.speed=10;k.longitudinalSpeed=10;k.sideSlip=.1;
 updateSmallBoost(old,next,input,p,k,.01);
 assert(next.smallBoostReadyRemaining==2 && next.smallBoostNitroQueued && next.smallBoostDoubleCached);
 assert(next.smallBoostUsed==0 && next.smallBoostReleaseAge==0 && next.smallBoostReleaseSteer==1);
 next.boostRemaining=0;finishNitroSmallBoost(next,p);
 assert(next.smallBoostUsed==1 && next.smallBoostRemaining==.4 && next.smallBoostReadyRemaining==0);
 assert(!next.smallBoostNitroQueued && !next.smallBoostDoubleCached);near(next.smallBoostDoubleDelay,.1);
 old=next;updateSmallBoost(old,next,input,p,k,.1);
 assert(next.smallBoostIsDouble && next.smallBoostReadyRemaining==2 && next.smallBoostUsed==1);
 near(tractionBoost(next,p),1.6);
 old=next;input.smallBoost=true;updateSmallBoost(old,next,input,p,k,.01);
 assert(next.smallBoostUsed==2 && !next.smallBoostIsDouble && next.smallBoostChain==1);
 near(next.smallBoostRemaining,.6);near(tractionBoost(next,p),1.9199999570846558);
}
void readyWindowPausesBehindNitroAndSurvivesFlight() {
 auto p=boostParameters();State old;old.smallBoostReadyRemaining=1;old.smallBoostReadyAge=1;
 old.boostRemaining=1;State next=old;Telemetry k;Input input;
 updateSmallBoost(old,next,input,p,k,10);
 assert(next.smallBoostNitroQueued && next.smallBoostReadyAge==1 && next.smallBoostReadyRemaining==1);
 next.boostRemaining=0;next.grounded=false;finishNitroSmallBoost(next,p);assert(next.smallBoostNitroQueued);
 next.smallBoostNitroQueued=false;old=next;updateSmallBoost(old,next,input,p,k,10);
 assert(next.smallBoostReadyRemaining==std::numeric_limits<double>::epsilon());
 next.grounded=true;old=next;updateSmallBoost(old,next,input,p,k,.01);
 assert(next.smallBoostReadyRemaining==0 && !next.smallBoostIsDouble);
}
void startBoostPriorityAndDurationGuard() {
 auto p=boostParameters();State s;s.smallBoostRemaining=1;triggerStartBoost(s,p,2);
 near(s.startBoostRemaining,1.2);assert(s.startBoostStep==2 && s.startBoostUsed==1 && s.smallBoostRemaining==0);
 near(tractionBoost(s,p),1.9);
 s.boostRemaining=.1;triggerStartBoost(s,p,3);assert(s.startBoostStep==2 && s.startBoostUsed==1);
 near(tractionBoost(s,p),3);
 s.boostRemaining=0;p.startBoostDuration=9;triggerStartBoost(s,p,3);near(s.startBoostRemaining,5);near(tractionBoost(s,p),1.8);
 s.smallBoostReadyRemaining=1;State old=s;Input input;input.smallBoost=true;Telemetry k;
 updateSmallBoost(old,s,input,p,k,.01);assert(s.smallBoostUsed==0 && s.smallBoostReadyRemaining>0 && s.startBoostRemaining==5);
 s.startBoostRemaining=.2;old=s;old.previousSmallBoost=false;updateSmallBoost(old,s,input,p,k,.01);
 assert(s.smallBoostUsed==1 && s.startBoostRemaining==0);near(tractionBoost(s,p),1.5);
}
void wallPushClearsUnsettledGauge() {
 auto p=boostParameters();p.driftMaxGauge=100000;p.collider.size={1.6,1,2.4};
 State old;old.phase="held";old.position={10.2,80};old.velocity={-30,0};old.nitroGauge=700;old.nitroPending=2500;old.nitroFullTime=.3;old.nitroStock=1;
 State s=old;s.position={9.7,80};
 advanceContact(old,s,1,0,1./60,p,true);
 assert(s.position.x>10 && s.nitroPending==0 && s.nitroFullTime==0 && s.nitroGauge==700 && s.nitroStock==1 && s.nitroCollisionCooldown==.25);
 p.wallClearsDriftNitro=0;s=old;s.position={9.7,80};
 advanceContact(old,s,1,0,1./60,p,true);assert(s.position.x>10 && s.nitroPending==2500 && s.nitroCollisionCooldown==0);
 // Manual native response fires; smart-assist ChangeVelByAssist does not.
 p.wallClearsDriftNitro=1;p.profile.scalars["driftGaugeColCD"]=.5;State touching;touching.nitroPending=9;touching.velocity={0,10};
 const auto ray=[](V3,V3 direction,double,std::uint32_t)->std::optional<Hit>{if(direction[2]>.99)return Hit{{0,1,1},{0,0,-1},1,14};return {};};
 auto manual=resolveWallContact(touching,p,ray,{0,1,0},false,bodyAxes(touching),false);assert(manual.nitroPending==0 && manual.nitroCollisionCooldown==.5);
 auto assisted=resolveWallContact(touching,p,ray,{0,1,0},false,bodyAxes(touching),true);assert(assisted.nitroPending==9 && assisted.nitroCollisionCooldown==0);
}
void collisionCooldownBlocksDriftGathering() {
 auto p=boostParameters();p.driftMaxGauge=100000;State s;s.phase="held";s.velocity={10,0};s.nitroCollisionCooldown=.25;
 for(int i=1;i<15;i++){collectNitro(s,p,1./60);assert(s.nitroPending==0);near(s.nitroDriftTime,i/60.);}
 collectNitro(s,p,1./60);assert(s.nitroCollisionCooldown==0 && s.nitroPending>0);
 s.nitroCollisionCooldown=.25;s.phase="grip";const double pending=s.nitroPending;collectNitro(s,p,1./60,false);
 assert(s.nitroCollisionCooldown==.25 && s.nitroGauge==pending && s.nitroPending==0);
}
}
void runBoostTests() {
 nitroRequestExpiresBeforeReuse();airborneFilledGaugeConvertsOnlyOnce();driftGaugeSettlesAfterTimerComparison();
 reversalAndFull3dAutoGather();releasedDriftQueuesThenReleasesDoubleSmallBoost();
 profileCurvesAndTriggerSubtypePrecedence();
 readyWindowPausesBehindNitroAndSurvivesFlight();startBoostPriorityAndDurationGuard();
 wallPushClearsUnsettledGauge();collisionCooldownBlocksDriftGathering();
}

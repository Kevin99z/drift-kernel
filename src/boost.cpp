#include "driftkernel/kernel.hpp"

namespace driftkernel {
State requestNitro(const State& state,bool requested,const Parameters& p) {return core::requestNitro(state,requested,*resolveParameters<double>(p));}
void collectNitro(State& state,const Parameters& p,double dt,bool allowAutoGather) {core::collectNitro(state,*resolveParameters<double>(p),dt,allowAutoGather);}
void finishNitroSmallBoost(State& s,const Parameters& p) {core::finishNitroSmallBoost(s,*resolveParameters<double>(p));}
void updateSmallBoost(const State& old,State& next,const Input& input,const Parameters& p,const Telemetry& k,double dt) {
 core::updateSmallBoost(old,next,input,*resolveParameters<double>(p),k,dt);
}
double tractionBoost(const State& s,const Parameters& p) {return core::tractionBoost(s,*resolveParameters<double>(p));}
void triggerStartBoost(State& s,const Parameters& p,int step) {core::triggerStartBoost(s,*resolveParameters<double>(p),step);}
}

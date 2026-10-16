#include "driftkernel/kernel.hpp"

namespace driftkernel {

double foldedAngle(double angle) {return core::foldedAngle(angle);}
bool approximatelyZero(double value) {return core::approximatelyZero(value);}
double triggerSeconds(const State& state,const Parameters& p) {return core::triggerSeconds(state,*resolveParameters<double>(p));}
double protectedSeconds(const State& state,const Parameters& p) {return core::protectedSeconds(state,*resolveParameters<double>(p));}
double velocityRatio(const Telemetry& k) {return core::velocityRatio(k);}
State updateDriftPhase(const State& state,const Input& input,const Parameters& p,const Telemetry& k,double dt) {
  return core::updateDriftPhase(state,input,*resolveParameters<double>(p),k,dt);
}
ReturnInfo driftReturn(const State& state,const Input& input,double slipAngle) {return core::driftReturn(state,input,slipAngle);}
WheelForces wheelForces(const State& state,const Input& input,const Parameters& p,
                        const Telemetry& k,ReturnInfo returning,const std::string& resistancePhase) {
  return core::wheelForces(state,input,*resolveParameters<double>(p),k,returning,Phase(resistancePhase));
}
double integrateYaw(double yawRate,double appliedTorque,double damping,double mass,double dt) {
  return core::integrateYaw(yawRate,appliedTorque,damping,mass,dt);
}
}

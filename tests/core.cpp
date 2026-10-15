#include "driftkernel/kernel.hpp"
#include <cassert>
#include <iostream>
#include <limits>
using namespace driftkernel;
void runBoostTests();void runContactTests();
int main(){
 Curve keys{{0,0,0,2},{1,1,-1,0}};
 assert(sampleCurve(keys,-1)==0);assert(sampleCurve(keys,2)==1);
 assert(std::abs(sampleCurve(keys,.5)-.875)<1e-15);
 Parameters p;p.mass=1;p.steerFalloff=1;p.driftMaxGauge=10;p.nitroSlots=1;
 State invalid;invalid.position.x=std::numeric_limits<double>::quiet_NaN();bool rejected=false;
 try{step(invalid,Input{},p,.01);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 Input badInput;badInput.steer=2;rejected=false;
 try{step(State{},badInput,p,.01);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 State invalidPhase;invalidPhase.phase="missing";rejected=false;
 try{step(invalidPhase,Input{},p,.01);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 auto broken=p;broken.profile.curves["custom"]={{2,1,0,0},{1,1,0,0}};rejected=false;
 try{step(State{},Input{},broken,.01);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 broken=p;broken.collider.size[1]=-1;rejected=false;
 try{step(State{},Input{},broken,.01);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 broken=p;broken.mass=std::numeric_limits<double>::denorm_min();broken.driveForce=2;Input forward;forward.throttle=true;rejected=false;
 try{step(State{},forward,broken,.01);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);
 runBoostTests();runContactTests();std::cout<<"Core, boost and 3D contact tests passed\n";
}

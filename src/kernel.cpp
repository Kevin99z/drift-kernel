#include "driftkernel/kernel.hpp"
#include <limits>
namespace driftkernel {
double sampleCurve(const Curve& keys,double input){return core::sampleCurveKeys(keys.data(),static_cast<int>(keys.size()),input);}
template <class R> void resolveParameters(const Parameters& p,ParamsT<R>& r){
#define DK_COPY(k) r.k=static_cast<R>(p.k);
 DK_PARAMETER_FIELDS(DK_COPY)
#undef DK_COPY
 r.wallClearsDriftNitro=static_cast<R>(p.wallClearsDriftNitro);
 for(int i=0;i<3;i++)r.collider.size[i]=static_cast<R>(p.collider.size[i]);
 r.collider.rootHeight=static_cast<R>(p.collider.rootHeight);
 for(int c=0;c<4;c++)for(int i=0;i<3;i++)r.collider.contactOffsets[c][i]=static_cast<R>(p.collider.contactOffsets[c][i]);
#define DK_TIME(k) r.time.k=p.k;
 DK_TIME(triggerDuration) DK_TIME(minDriftDuration) DK_TIME(boostDuration) DK_TIME(startBoostDuration) DK_TIME(smallBoostDuration)
 DK_TIME(smallBoostMinDriftTime) DK_TIME(smallBoostWindow) DK_TIME(smallBoostDoubleCheckTime) DK_TIME(smallBoostDoubleDelay)
 DK_TIME(smallBoostDoubleDuration) DK_TIME(reverseGatherMinTime)
#undef DK_TIME
 r.time.startBoostTimeMs=p.profile.scalar("startBoostTime",1350);
 r.time.driftGaugeColCD=p.profile.scalar("driftGaugeColCD",.25);
#define DK_SCALAR(source,name,fallback) r.scalars[scalar::source##_##name]=static_cast<R>(p.source.scalar(#name,fallback));
 DK_SCALARS(DK_SCALAR)
#undef DK_SCALAR
 int offset=0;
 const auto put=[&](const Profile& profile,int id,const char* name){
  const Curve& keys=profile.keys(name);
  if(keys.size()>static_cast<std::size_t>(kMaxCurveKeys-offset))throw std::invalid_argument("Profile curves exceed the flat curve table");
  r.curves[id]={offset,static_cast<int>(keys.size())};
  for(const auto& key:keys){r.keys[offset++]={static_cast<R>(key.time),static_cast<R>(key.value),static_cast<R>(key.inSlope),static_cast<R>(key.outSlope)};}
 };
#define DK_PUT(name) put(p.profile,curve::name,#name);
 DK_PROFILE_CURVES(DK_PUT)
#undef DK_PUT
#define DK_PUT(name) put(p.contact,curve::contact_##name,#name);
 DK_CONTACT_CURVES(DK_PUT)
#undef DK_PUT
#define DK_PUT(name) put(p.wall,curve::wall_##name,#name);
 DK_WALL_CURVES(DK_PUT)
#undef DK_PUT
 r.keyCount=offset;
}
template void resolveParameters<double>(const Parameters&,ParamsT<double>&);
template void resolveParameters<float>(const Parameters&,ParamsT<float>&);
Surface sampleTerrain(Vec2 position,double mode){return core::sampleTerrain(position,mode);}
V3 projectToSurface(V3 v,const Surface& s){return core::projectToSurface(v,s);}
void advanceContact(const State& old,State& s,double mode,double ay,double dt,const Parameters& p,bool drift){
 core::advanceContact(old,s,mode,ay,dt,*resolveParameters<double>(p),drift);
}
static void finite(double value){if(!std::isfinite(value))throw std::invalid_argument("Nonfinite simulation value");}
static void validateProfile(const Profile& profile){
 for(const auto& entry:profile.scalars)finite(entry.second);
 for(const auto& entry:profile.curves){double previous=-std::numeric_limits<double>::infinity();for(const auto& key:entry.second){finite(key.time);finite(key.value);finite(key.inSlope);finite(key.outSlope);if(key.time<previous)throw std::invalid_argument("Curve keys must be ordered");previous=key.time;}}
}
void validateState(const State& s){if(int code=core::stateError(s))throw std::invalid_argument(errorMessage(code));}
void validate(const Parameters& p,double dt){
 if(!std::isfinite(dt)||dt<=0||dt>1./30)throw std::invalid_argument("Physics dt must be finite and in (0, 1/30].");
#define DK_CHECK(k) if(!std::isfinite(p.k)||p.k<0)throw std::invalid_argument("Invalid parameter: " #k);
 DK_PARAMETER_FIELDS(DK_CHECK)
#undef DK_CHECK
 if(!(p.mass>0)||!(p.steerFalloff>0))throw std::invalid_argument("Mass and steering falloff must be positive.");
 if(p.driftMaxGauge-p.driftGaugeMinus<=1||std::floor(p.nitroSlots)!=p.nitroSlots||p.nitroSlots<1)throw std::invalid_argument("Invalid nitrogen capacity.");
 if(!core::integral(p.kartExceed,0.,3.) || !core::integral(p.petExceed,0.,2.) ||
    !std::isfinite(p.petStartPower) || p.petStartPower<0)throw std::invalid_argument("Invalid kart or pet equipment");
 validateProfile(p.profile);validateProfile(p.contact);validateProfile(p.wall);
 finite(p.collider.rootHeight);if(p.collider.rootHeight<0)throw std::invalid_argument("Invalid root height");for(double size:p.collider.size)if(!std::isfinite(size)||size<=0)throw std::invalid_argument("Invalid collider size");for(auto offset:p.collider.contactOffsets)for(double x:offset)finite(x);
 if((p.autoChangeGather!=0&&p.autoChangeGather!=1)||(p.driftReturnProtect!=0&&p.driftReturnProtect!=1)||(p.autoSmallBoost!=0&&p.autoSmallBoost!=1)||(p.terrainMode!=0&&p.terrainMode!=1)||(p.wallClearsDriftNitro!=0&&p.wallClearsDriftNitro!=1))throw std::invalid_argument("Invalid boolean option.");
 if(!(p.profile.scalar("driftGaugeColCD",.25)>=0))throw std::invalid_argument("Invalid parameter: driftGaugeColCD");
}
Telemetry telemetry(const State& s,const Input& input,const Parameters& p,const State& resistance,const Surface* surface){
 return core::telemetry(s,input,*resolveParameters<double>(p),resistance,surface);
}
static StepResult run(State state,const Input& input,const ParamsT<double>& p,double dt,const World* world){
 validateState(state);if(input.steer< -1||input.steer>1)throw std::invalid_argument("Invalid steering input");
 WorldView<double> view;if(world)view=world->view();
 Err e;auto result=core::step(state,input,p,dt,world?&view:nullptr,e);
 if(e)throw std::invalid_argument(errorMessage(e.code));
 return result;
}
StepResult step(State state,const Input& input,const Parameters& p,double dt,const World* world){
 validate(p,dt);return run(state,input,*resolveParameters<double>(p),dt,world);
}
StepResult step(State state,const Input& input,const ParamsT<double>& p,double dt,const World* world){
 if(!std::isfinite(dt)||dt<=0||dt>1./30)throw std::invalid_argument("Physics dt must be finite and in (0, 1/30].");
 return run(state,input,p,dt,world);
}
}

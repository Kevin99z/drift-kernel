#include <node_api.h>
#include "driftkernel/kernel.hpp"
#include <limits>
#include "../race_io.hpp"
using namespace driftkernel;
namespace {
void check(napi_status s){if(s!=napi_ok)throw std::invalid_argument("Invalid Node-API value");}
struct HandleScope {napi_env env;napi_handle_scope scope;explicit HandleScope(napi_env e):env(e){check(napi_open_handle_scope(env,&scope));}~HandleScope(){napi_close_handle_scope(env,scope);}};
bool has(napi_env e,napi_value o,const char* k){bool b;check(napi_has_named_property(e,o,k,&b));return b;}
napi_value get(napi_env e,napi_value o,const char* k){napi_value v;check(napi_get_named_property(e,o,k,&v));return v;}
napi_valuetype type(napi_env e,napi_value v){napi_valuetype t;check(napi_typeof(e,v,&t));return t;}
void object(napi_env e,napi_value v){if(type(e,v)!=napi_object)throw std::invalid_argument("Expected object");napi_value nil;check(napi_get_null(e,&nil));bool eq;check(napi_strict_equals(e,v,nil,&eq));if(eq)throw std::invalid_argument("Expected non-null object");}
double number(napi_env e,napi_value v){if(type(e,v)!=napi_number)throw std::invalid_argument("Expected number");double x;check(napi_get_value_double(e,v,&x));if(!std::isfinite(x))throw std::invalid_argument("Expected finite number");return x;}
bool boolean(napi_env e,napi_value v){if(type(e,v)!=napi_boolean)throw std::invalid_argument("Expected boolean");bool b;check(napi_get_value_bool(e,v,&b));return b;}
std::string string(napi_env e,napi_value v){if(type(e,v)!=napi_string)throw std::invalid_argument("Expected string");std::size_t n;check(napi_get_value_string_utf8(e,v,nullptr,0,&n));std::string s(n+1,'\0');check(napi_get_value_string_utf8(e,v,s.data(),s.size(),&n));s.resize(n);return s;}
std::uint32_t length(napi_env e,napi_value v){bool array;check(napi_is_array(e,v,&array));if(!array)throw std::invalid_argument("Expected array");std::uint32_t n;check(napi_get_array_length(e,v,&n));return n;}
napi_value at(napi_env e,napi_value v,std::uint32_t i){napi_value r;check(napi_get_element(e,v,i,&r));return r;}
double field(napi_env e,napi_value o,const char* k){return number(e,get(e,o,k));}
V3 vec(napi_env e,napi_value v){if(length(e,v)!=3)throw std::invalid_argument("Expected 3D vector");return {number(e,at(e,v,0)),number(e,at(e,v,1)),number(e,at(e,v,2))};}
Vec2 vec2(napi_env e,napi_value v){object(e,v);return {field(e,v,"x"),field(e,v,"z")};}
napi_value obj(napi_env e){napi_value v;check(napi_create_object(e,&v));return v;}
napi_value arr(napi_env e,std::size_t n){napi_value v;check(napi_create_array_with_length(e,n,&v));return v;}
napi_value num(napi_env e,double x){napi_value v;check(napi_create_double(e,x,&v));return v;}
napi_value bit(napi_env e,bool x){napi_value v;check(napi_get_boolean(e,x,&v));return v;}
napi_value str(napi_env e,const std::string& s){napi_value v;check(napi_create_string_utf8(e,s.c_str(),s.size(),&v));return v;}
void set(napi_env e,napi_value o,const char* k,napi_value v){check(napi_set_named_property(e,o,k,v));}
void put(napi_env e,napi_value a,std::size_t i,napi_value v){check(napi_set_element(e,a,static_cast<std::uint32_t>(i),v));}
napi_value vector(napi_env e,V3 x){auto a=arr(e,3);for(std::size_t i=0;i<3;i++)put(e,a,i,num(e,x[i]));return a;}
napi_value vector2(napi_env e,Vec2 x){auto a=obj(e);set(e,a,"x",num(e,x.x));set(e,a,"z",num(e,x.z));return a;}
Profile profile(napi_env e,napi_value v){
 object(e,v);Profile p;
 if(has(e,v,"scalars")){auto values=get(e,v,"scalars");object(e,values);napi_value keys;check(napi_get_property_names(e,values,&keys));for(std::uint32_t i=0;i<length(e,keys);i++){auto k=string(e,at(e,keys,i));p.scalars[k]=field(e,values,k.c_str());}}
 if(has(e,v,"curves")){auto values=get(e,v,"curves");object(e,values);napi_value keys;check(napi_get_property_names(e,values,&keys));for(std::uint32_t i=0;i<length(e,keys);i++){
  auto k=string(e,at(e,keys,i));auto a=get(e,values,k.c_str());Curve c;
  for(std::uint32_t j=0;j<length(e,a);j++){auto x=at(e,a,j);object(e,x);CurveKey key{field(e,x,"time"),field(e,x,"value"),field(e,x,"inSlope"),field(e,x,"outSlope")};if(!c.empty()&&key.time<c.back().time)throw std::invalid_argument("Curve keys must be ordered");
   if(has(e,x,"weightedMode")&&field(e,x,"weightedMode")!=0)throw std::invalid_argument("Weighted curves are not implemented");c.push_back(key);
  }p.curves[k]=std::move(c);
 }}return p;
}
Parameters parameters(napi_env e,napi_value config){
 auto v=get(e,config,"parameters");object(e,v);Parameters p;
#define READ_PARAM(k) if(has(e,v,#k))p.k=field(e,v,#k);else if(std::string(#k)!="kartId"&&std::string(#k)!="physicsKartId"&&std::string(#k)!="autoGatherFactor"&&std::string(#k)!="startBoostDuration")throw std::invalid_argument("Missing parameter: " #k);
 DK_PARAMETER_FIELDS(READ_PARAM)
#undef READ_PARAM
 if(has(e,v,"kartExceed")&&type(e,get(e,v,"kartExceed"))!=napi_undefined)p.kartExceed=field(e,v,"kartExceed");
 if(has(e,v,"petExceed")&&type(e,get(e,v,"petExceed"))!=napi_undefined)p.petExceed=field(e,v,"petExceed");
 if(has(e,v,"petStartPower")&&type(e,get(e,v,"petStartPower"))!=napi_undefined)p.petStartPower=field(e,v,"petStartPower");
 if(has(e,v,"wallClearsDriftNitro")&&type(e,get(e,v,"wallClearsDriftNitro"))!=napi_undefined)p.wallClearsDriftNitro=field(e,v,"wallClearsDriftNitro");
 p.profile=profile(e,get(e,config,"profile"));p.contact=profile(e,get(e,config,"contact"));p.wall=profile(e,get(e,config,"wall"));
 auto c=get(e,config,"collider");object(e,c);p.collider.size=vec(e,get(e,c,"size"));p.collider.rootHeight=field(e,c,"rootHeight");
 if(p.collider.rootHeight<0)throw std::invalid_argument("Invalid root height");for(auto s:p.collider.size)if(s<=0)throw std::invalid_argument("Invalid collider dimensions");
 auto offsets=get(e,c,"contactOffsets");if(length(e,offsets)!=4)throw std::invalid_argument("Expected four contact offsets");for(int i=0;i<4;i++)p.collider.contactOffsets[i]=vec(e,at(e,offsets,i));
 return p;
}
State state(napi_env e,napi_value v){
 object(e,v);State s;
 for(const auto* unsupported:{"gravityWarp","forcePath","pathJump","sceneAnimationStarts","trackTriggers","trackTakeovers"})if(has(e,v,unsupported)&&type(e,get(e,v,unsupported))!=napi_undefined)throw std::invalid_argument(std::string("Unsupported state: ")+unsupported);
#define READ_NUM(k) if(has(e,v,#k)&&type(e,get(e,v,#k))!=napi_undefined)s.k=field(e,v,#k);
 DK_STATE_NUMBERS(READ_NUM)
#undef READ_NUM
 if(has(e,v,"nitroCollisionCooldown")&&type(e,get(e,v,"nitroCollisionCooldown"))!=napi_undefined)s.nitroCollisionCooldown=field(e,v,"nitroCollisionCooldown");
 if(!(s.nitroCollisionCooldown>=0))throw std::invalid_argument("Invalid nitro collision cooldown");
#define READ_BOOL(k) if(has(e,v,#k))s.k=boolean(e,get(e,v,#k));
 DK_STATE_BOOLS(READ_BOOL)
#undef READ_BOOL
 if(has(e,v,"position"))s.position=vec2(e,get(e,v,"position"));if(has(e,v,"velocity"))s.velocity=vec2(e,get(e,v,"velocity"));
 if(has(e,v,"phase"))s.phase=string(e,get(e,v,"phase"));
 if(s.phase!="grip"&&s.phase!="trigger"&&s.phase!="slip"&&s.phase!="held"&&s.phase!="released")throw std::invalid_argument("Invalid drift phase");
 if(has(e,v,"triggerType"))s.triggerType=field(e,v,"triggerType");if(s.triggerType<1||s.triggerType>5||std::floor(s.triggerType)!=s.triggerType)throw std::invalid_argument("Invalid trigger type");
 s.hasTrackHeight=has(e,v,"trackHeight")&&type(e,get(e,v,"trackHeight"))!=napi_undefined;s.hasRoll=has(e,v,"roll")&&type(e,get(e,v,"roll"))!=napi_undefined;
 auto discrete=[](double x,double lo,double hi){return x>=lo&&x<=hi&&std::floor(x)==x;};
 if(!discrete(s.smallBoostChain,0,2)||!discrete(s.startBoostStep,1,3))throw std::invalid_argument("Invalid boost state");
 for(double direction:{s.previousSteer,s.driftDirection,s.lastDriftSteer,s.returnSteer,s.returnDirection,s.lastReleaseDriftDirection,s.smallBoostReleaseSteer,s.nitroLastDirection})if(!discrete(direction,-1,1))throw std::invalid_argument("Invalid state direction");
 for(double count:{s.tick,s.landings,s.retriggers,s.nitroStock,s.nitroCollected,s.nitroUsed,s.nitroWasted,s.smallBoostUsed,s.nitroReverseBonuses,s.startBoostUsed})if(!discrete(count,0,9007199254740991.))throw std::invalid_argument("Invalid state count");
 if(has(e,v,"groundContact")&&type(e,get(e,v,"groundContact"))!=napi_undefined){
  auto c=get(e,v,"groundContact");object(e,c);GroundContact g;g.normal=vec(e,get(e,c,"normal"));g.targetUp=vec(e,get(e,c,"targetUp"));g.lastGroundUp=vec(e,get(e,c,"lastGroundUp"));g.count=field(e,c,"count");
  if(g.count<0||g.count>4||std::floor(g.count)!=g.count)throw std::invalid_argument("Invalid contact count");
  for(const auto* k:{"travel","deltaTravel","points"})if(length(e,get(e,c,k))!=4)throw std::invalid_argument("Expected four contacts");
  auto travel=get(e,c,"travel"),delta=get(e,c,"deltaTravel"),points=get(e,c,"points");
  for(int i=0;i<4;i++){g.travel[i]=number(e,at(e,travel,i));g.deltaTravel[i]=number(e,at(e,delta,i));auto point=at(e,points,i);napi_value nil;check(napi_get_null(e,&nil));bool eq;check(napi_strict_equals(e,point,nil,&eq));if(!eq)g.points[i]=vec(e,point);}
  if(has(e,c,"pendingLanding"))g.pendingLanding=boolean(e,get(e,c,"pendingLanding"));s.groundContact=g;
 }return s;
}
napi_value state(napi_env e,const State& s){
 auto v=obj(e);
#define WRITE_NUM(k) set(e,v,#k,num(e,s.k));
 DK_STATE_NUMBERS(WRITE_NUM)
#undef WRITE_NUM
 if(s.nitroCollisionCooldown!=0)set(e,v,"nitroCollisionCooldown",num(e,s.nitroCollisionCooldown));  // absent before any wall push
#define WRITE_BOOL(k) set(e,v,#k,bit(e,s.k));
 DK_STATE_BOOLS(WRITE_BOOL)
#undef WRITE_BOOL
 if(!s.hasTrackHeight)check(napi_delete_property(e,v,str(e,"trackHeight"),nullptr));
 if(!s.hasRoll)check(napi_delete_property(e,v,str(e,"roll"),nullptr));
 set(e,v,"phase",str(e,s.phase.name()));set(e,v,"triggerType",num(e,s.triggerType));set(e,v,"position",vector2(e,s.position));set(e,v,"velocity",vector2(e,s.velocity));
 if(s.groundContact){const auto& g=*s.groundContact;auto c=obj(e);set(e,c,"normal",vector(e,g.normal));set(e,c,"targetUp",vector(e,g.targetUp));set(e,c,"lastGroundUp",vector(e,g.lastGroundUp));set(e,c,"count",num(e,g.count));set(e,c,"pendingLanding",bit(e,g.pendingLanding));
  auto travel=arr(e,4),delta=arr(e,4),points=arr(e,4);for(int i=0;i<4;i++){put(e,travel,i,num(e,g.travel[i]));put(e,delta,i,num(e,g.deltaTravel[i]));napi_value nil;check(napi_get_null(e,&nil));put(e,points,i,g.points[i]?vector(e,*g.points[i]):nil);}set(e,c,"travel",travel);set(e,c,"deltaTravel",delta);set(e,c,"points",points);set(e,v,"groundContact",c);
 }return v;
}
napi_value telemetry(napi_env e,const Telemetry& t){
 auto v=obj(e);
#define T(k) set(e,v,#k,num(e,t.k));
 T(returnAngleDegrees)T(wheelScale)T(yawDamping)T(speed)T(slipAngle)T(sideSlip)T(longitudinalSpeed)T(driveForce)T(dragForce)T(frontForce)T(rearForce)T(yawTorque)T(verticalAcceleration)
#undef T
 set(e,v,"driftReturning",bit(e,t.driftReturning));set(e,v,"acceleration",vector2(e,t.acceleration));set(e,v,"totalForce",vector2(e,t.totalForce));return v;
}
Input input(napi_env e,napi_value v){
 object(e,v);const double steer=field(e,v,"steer");if(steer!=0&&steer!=1&&steer!=-1)throw std::invalid_argument("Steer must be -1, 0 or 1");
 return {boolean(e,get(e,v,"throttle")),boolean(e,get(e,v,"brake")),static_cast<int>(steer),boolean(e,get(e,v,"drift")),boolean(e,get(e,v,"boost")),boolean(e,get(e,v,"smallBoost"))};
}
std::optional<World> world(napi_env e,napi_value config){
 if(!has(e,config,"triangles"))return std::nullopt;
 auto data=get(e,config,"triangles");const auto count=length(e,data);if(count%9)throw std::invalid_argument("Triangle coordinates must be multiples of nine");
 std::vector<Triangle> triangles(count/9);for(std::uint32_t i=0;i<count;i++)triangles[i/9].p[i%9]=number(e,at(e,data,i));
 if(has(e,config,"layers")){auto layers=get(e,config,"layers");for(std::uint32_t i=0;i<length(e,layers);i++){
  auto layer=at(e,layers,i);double o=field(e,layer,"offset"),n=field(e,layer,"count"),l=field(e,layer,"layer"),sign=has(e,layer,"normalSign")?field(e,layer,"normalSign"):1;
  if(o<0||n<0||o+n>count||std::fmod(o,9)||std::fmod(n,9)||l<0||l>31||std::floor(l)!=l||(sign!=1&&sign!=-1))throw std::invalid_argument("Invalid layer range");
  for(std::size_t j=static_cast<std::size_t>(o)/9;j<static_cast<std::size_t>(o+n)/9;j++){auto& t=triangles[j];t.layer=static_cast<int>(l);t.inferred=has(e,layer,"inferred")?boolean(e,get(e,layer,"inferred")):false;
   const auto& p=t.p;V3 u{p[3]-p[0],p[4]-p[1],p[5]-p[2]},v{p[6]-p[0],p[7]-p[1],p[8]-p[2]};t.n={sign*(u[1]*v[2]-u[2]*v[1]),sign*(u[2]*v[0]-u[0]*v[2]),sign*(u[0]*v[1]-u[1]*v[0])};
  }
 }}
 if(has(e,config,"assistRanges")){auto ranges=get(e,config,"assistRanges");for(std::uint32_t i=0;i<length(e,ranges);i++){
  auto r=at(e,ranges,i);const double offset=field(e,r,"offset"),n=field(e,r,"count");
  if(offset<0||n<0||offset+n>count||std::fmod(offset,9)||std::fmod(n,9))throw std::invalid_argument("Invalid assistance range");
  for(std::size_t j=static_cast<std::size_t>(offset)/9;j<static_cast<std::size_t>(offset+n)/9;j++)triangles[j].assist=true;
 }}return World(std::move(triangles),has(e,config,"smartAssist")?boolean(e,get(e,config,"smartAssist")):false);
}
struct JsObject {
 napi_env e;
 napi_value v;
 bool has(const char* k) const {return ::has(e,v,k) && type(e,get(e,v,k))!=napi_undefined;}
 double number(const char* k) const {return field(e,v,k);}
 bool boolean(const char* k) const {return ::boolean(e,get(e,v,k));}
 JsObject child(const char* k) const {auto c=get(e,v,k);object(e,c);return {e,c};}
 void set(const char* k,double x){::set(e,v,k,num(e,x));}
 void set(const char* k,bool x){::set(e,v,k,bit(e,x));}
 JsObject create(const char* k){auto c=obj(e);::set(e,v,k,c);return {e,c};}
 template<class F> void commands(F accept) const {
  auto values=get(e,v,"boostCommands");
  const auto count=length(e,values);
  for(std::uint32_t i=0;i<count;++i)accept(string(e,at(e,values,i)));
 }
};
napi_value simulate(napi_env e,napi_callback_info info){
 try{std::size_t argc=1;napi_value config;check(napi_get_cb_info(e,info,&argc,&config,nullptr,nullptr));if(argc!=1)throw std::invalid_argument("Expected run configuration");object(e,config);
  auto p=parameters(e,config);double dt=field(e,config,"dt");validate(p,dt);auto initial=get(e,config,"state");
  auto s=race::readHistory(JsObject{e,initial},state(e,initial));
  const auto params=resolveParameters<double>(p);
  const race::ProfileValues profile(p);
  auto w=world(e,config);
  auto actions=get(e,config,"inputs");const auto count=length(e,actions);if(count>65536)throw std::invalid_argument("Trace is limited to 65536 steps");
  // Validate all actions before executing any steps.
  std::vector<race::Frame> parsed;
  parsed.reserve(count);
  for(std::uint32_t i=0;i<count;i++){
   auto a=at(e,actions,i);
   parsed.push_back(race::readFrame(JsObject{e,a},input(e,a)));
  }
  auto states=arr(e,count),telemetries=arr(e,count);
  for(std::uint32_t i=0;i<count;i++){
   HandleScope scope(e);
   auto r=race::step(s,parsed[i],*params,profile,w?&*w:nullptr,dt);
   s=std::move(r.state);
   auto car=state(e,s.physics);
   race::writeHistory(JsObject{e,car},s);
   auto data=telemetry(e,r.telemetry);
   set(e,data,"frontAngle",num(e,r.frontAngle));
   put(e,states,i,car);
   put(e,telemetries,i,data);
  }
  auto result=obj(e);set(e,result,"states",states);set(e,result,"telemetry",telemetries);return result;
 }catch(const std::exception& x){napi_throw_error(e,nullptr,x.what());return nullptr;}
}
napi_value init(napi_env e,napi_value exports){napi_value f;check(napi_create_function(e,"simulate",NAPI_AUTO_LENGTH,simulate,nullptr,&f));set(e,exports,"simulate",f);return exports;}
}
NAPI_MODULE(NODE_GYP_MODULE_NAME,init)

#include "driftkernel/kernel.hpp"
#include <limits>
#include <unordered_set>
#include <utility>
namespace driftkernel {
namespace {
constexpr double cellSize=32, indexPadding=2, floorCutoff=.6427876063037709;
using Q=std::array<double,4>;
using CellMap=std::unordered_map<std::string,std::vector<std::size_t>>;
V3 add(V3 a,const V3& b,double scale=1){for(int i=0;i<3;i++)a[i]+=b[i]*scale;return a;}
V3 scale(V3 a,double f){for(auto& x:a)x*=f;return a;}
double dot(const V3& a,const V3& b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
V3 cross(const V3& a,const V3& b){return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};}
double length(const V3& a){return std::hypot(a[0],a[1],a[2]);}
V3 norm(const V3& a){const auto l=length(a);return l>1e-9?scale(a,1/l):V3{0,1,0};}
V3 vectorNormalize(const V3& a){const auto l=length(a);return scale(a,1/(l==0?1:l));}
double clamp(double v,double lo=-1,double hi=1){return std::max(lo,std::min(hi,v));}
double cfg(const Parameters& p,const std::string& name){return p.contact.scalar(name,0);}
V3 rotate(V3 v,const Q& q){V3 xyz{q[0],q[1],q[2]},t=scale(cross(xyz,v),2);return add(add(v,t,q[3]),cross(xyz,t));}
V3 axisRotate(V3 v,V3 axis,double angle){double s=std::sin(angle*.5);return rotate(v,{axis[0]*s,axis[1]*s,axis[2]*s,std::cos(angle*.5)});}
Q basisQuaternion(V3 right,V3 up,V3 front){
 const double m11=right[0],m12=up[0],m13=front[0],m21=right[1],m22=up[1],m23=front[1],m31=right[2],m32=up[2],m33=front[2],trace=m11+m22+m33;
 if(trace>0){double s=.5/std::sqrt(trace+1);return {(m32-m23)*s,(m13-m31)*s,(m21-m12)*s,.25/s};}
 if(m11>m22&&m11>m33){double s=2*std::sqrt(1+m11-m22-m33);return {.25*s,(m12+m21)/s,(m13+m31)/s,(m32-m23)/s};}
 if(m22>m33){double s=2*std::sqrt(1+m22-m11-m33);return {(m12+m21)/s,.25*s,(m23+m32)/s,(m13-m31)/s};}
 double s=2*std::sqrt(1+m33-m11-m22);return {(m13+m31)/s,(m23+m32)/s,.25*s,(m21-m12)/s};
}
Q slerp(const Q& a,Q b,double t){
 if(t==0)return a;if(t==1)return b;
 double cosHalf=a[3]*b[3]+a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
 if(cosHalf<0){for(auto& v:b)v=-v;cosHalf=-cosHalf;}if(cosHalf>=1)return a;
 double sq=1-cosHalf*cosHalf;Q q{};
 if(sq<=std::numeric_limits<double>::epsilon()){double l=0;for(int i=0;i<4;i++){q[i]=(1-t)*a[i]+t*b[i];l+=q[i]*q[i];}l=std::sqrt(l);if(l==0)return {0,0,0,1};for(auto& v:q)v/=l;return q;}
 double sinHalf=std::sqrt(sq),half=std::atan2(sinHalf,cosHalf),ra=std::sin((1-t)*half)/sinHalf,rb=std::sin(t*half)/sinHalf;for(int i=0;i<4;i++)q[i]=a[i]*ra+b[i]*rb;return q;
}
std::string key(int x,int z){return std::to_string(x)+","+std::to_string(z);}
int cell(double v){if(!std::isfinite(v)||std::abs(v)>1e7)throw std::invalid_argument("Spatial coordinate outside supported bounds");return static_cast<int>(std::floor(v/cellSize));}
V3 vertex(const Triangle& t,int i){return {t.p[i],t.p[i+1],t.p[i+2]};}
bool inside(const Triangle& t,V3 point){const auto u=add(vertex(t,3),vertex(t,0),-1),v=add(vertex(t,6),vertex(t,0),-1),q=add(point,vertex(t,0),-1);double uu=dot(u,u),uv=dot(u,v),vv=dot(v,v),qu=dot(q,u),qv=dot(q,v),d=uu*vv-uv*uv,a=(qu*vv-qv*uv)/d,b=(qv*uu-qu*uv)/d;return a>=-1e-6&&b>=-1e-6&&a+b<=1.000001;}
std::vector<std::size_t> candidates(const CellMap& map,V3 a,V3 b){
 const auto nx=static_cast<std::uint64_t>(cell(std::max(a[0],b[0]))-cell(std::min(a[0],b[0]))+1),nz=static_cast<std::uint64_t>(cell(std::max(a[2],b[2]))-cell(std::min(a[2],b[2]))+1);
 if(nx*nz>1000000)throw std::invalid_argument("Ray traversal budget exceeded");
 std::vector<std::size_t> result;std::unordered_set<std::size_t> seen;for(int x=cell(std::min(a[0],b[0]));x<=cell(std::max(a[0],b[0]));x++)for(int z=cell(std::min(a[2],b[2]));z<=cell(std::max(a[2],b[2]));z++){auto i=map.find(key(x,z));if(i!=map.end())for(auto t:i->second)if(seen.insert(t).second)result.push_back(t);}return result;}
bool nativeWallNormal(int layer,V3 normal,bool smart,const Parameters& p){return (layer==17&&smart)||layer==14||(layer==13&&std::abs(normal[1])<cfg(p,"wallNormalCutoff"));}
V3 clipMotion(V3 v,const std::vector<V3>& normals){
 auto valid=[&](V3 q){for(auto n:normals)if(dot(q,n)<-1e-9)return false;return true;};if(valid(v))return v;
 V3 best{0,0,0};double error=dot(v,v);auto consider=[&](V3 q){if(!valid(q))return;auto d=add(q,v,-1);double e=dot(d,d);if(e<error){best=q;error=e;}};
 for(std::size_t i=0;i<normals.size();i++){auto n=normals[i];consider(add(v,n,-dot(v,n)));for(std::size_t j=0;j<i;j++){auto c=cross(n,normals[j]);double l=dot(c,c);if(l>1e-12)consider(scale(c,dot(v,c)/l));}}
 return best;
}
struct Sweep {V3 end,velocity;bool landed=false;};
Sweep sweepAir(const World& world,const CellMap& map,V3 start,V3 end,V3 velocity,const Parameters& parameters){
 bool landed=false;std::vector<V3> normals;
 for(int pass=0;pass<4;pass++){
  auto delta=add(end,start,-1);double time=std::numeric_limits<double>::infinity();struct Contact{V3 normal;bool wall;};std::vector<Contact> hits;
  for(auto index:candidates(map,start,end)){
   const auto& t=world.geometry()[index];int layer=t.layer<0?(t.floor?13:14):t.layer;
   if(t.inferred||((0x206000u|(world.smartAssist?1u<<17:0))&(1u<<layer))==0||(t.assist&&!world.smartAssist))continue;
   double signedDistance=dot(t.n,add(start,vertex(t,0),-1)),normalMotion=dot(t.n,delta);
   auto sign=[](double v){return v>0?1.:v<0?-1.:0.;};double side=t.layer>=0?1:t.floor?sign(t.n[1]):std::abs(signedDistance)>1e-7?sign(signedDistance):-sign(normalMotion);
   if(signedDistance*side<-1e-7)continue;double before=signedDistance*side,travel=normalMotion*side;
   if(travel>=-1e-10||before+travel>1e-7)continue;double tHit=std::max(0.,before/-travel);
   if(tHit>1||tHit>time+1e-6||!inside(t,add(start,delta,tHit)))continue;
   if(tHit<time-1e-6)hits.clear();time=std::min(time,tHit);hits.push_back({scale(t.n,side),layer==14||layer==17||(layer==13&&!t.floor)});
  }
  if(hits.empty())return {end,velocity,landed};auto hit=add(start,delta,time);
  for(const auto& h:hits){landed=landed||!h.wall;bool seen=false;for(auto n:normals)if(dot(n,h.normal)>1-1e-8)seen=true;if(!seen)normals.push_back(h.normal);if(!h.wall)velocity=groundVelocity(velocity,h.normal,parameters);}
  auto remaining=clipMotion(scale(delta,1-time),normals);V3 sum{};for(auto n:normals)sum=add(sum,n);auto separation=clipMotion(sum,normals);
  start=add(hit,separation,1e-6);end=add(start,remaining);
 }
 return {start,velocity,landed};
}
}
BodyAxes bodyAxes(const State& s){
 double c1=std::cos(-s.pitch/2),c2=std::cos(s.heading/2),c3=std::cos(s.roll/2),s1=std::sin(-s.pitch/2),s2=std::sin(s.heading/2),s3=std::sin(s.roll/2);
 Q q{s1*c2*c3+c1*s2*s3,c1*s2*c3-s1*c2*s3,c1*c2*s3-s1*s2*c3,c1*c2*c3+s1*s2*s3};return {q,rotate({1,0,0},q),rotate({0,1,0},q),rotate({0,0,1},q)};
}
V3 groundVelocity(V3 v,V3 n,const Parameters& p){double normal=dot(v,n);double c=n[1]>std::cos(cfg(p,"goundChangeLevelAngle"))?clamp(cfg(p,"goundChangeLevelVelCoef"),0,1)*p.scalar("goundChangeLevelVelCoef",1):clamp(cfg(p,normal>0?"goundChangeDownVelCoef":"goundChangeUpVelCoef"),0,1);return add(v,n,normal*(c-1));}
State prepareGround(State s,const Parameters& p,double dt,const GroundRay& ray){
 const auto& profile=p.collider;const auto axes=bodyAxes(s);GroundContact old=s.groundContact.value_or(GroundContact{});if(!s.groundContact)old.travel.fill(cfg(p,"maxTravel"));
 const V3 pos{s.position.x,s.trackHeight+s.height+profile.rootHeight,s.position.z};auto contact=old;contact.travel.fill(0);contact.deltaTravel.fill(0);contact.points.fill({});contact.count=0;
 std::array<std::optional<V3>,4> normals{};std::array<V3,4>bases{};double deepest=0;V3 deepNormal{0,1,0};
 for(int i=0;i<4;i++){
  const auto offset=profile.contactOffsets[i];auto base=add(add(add(pos,axes.right,offset[0]),axes.up,offset[1]),axes.front,offset[2]);if(dt>.021)base[1]-=.18000000715255737;bases[i]=base;
  const auto hit=ray(add(base,axes.up),scale(axes.up,-1),1+cfg(p,"contactExDis"),false);if(!hit)continue;
  contact.points[i]=hit->point;normals[i]=hit->normal;contact.count++;double delta=hit->distance-1;if(delta<deepest){deepest=delta;deepNormal=hit->normal;}
  contact.travel[i]=clamp(dot(hit->point,axes.up)-(dot(pos,axes.up)-cfg(p,"maxTravel")),0,2*cfg(p,"maxTravel"));contact.deltaTravel[i]=contact.travel[i]-old.travel[i];
 }
 const bool grounded=contact.count>0;contact.pendingLanding=old.pendingLanding||(!s.grounded&&grounded);V3 velocity{s.velocity.x,s.verticalVelocity,s.velocity.z},corrected=pos;
 if(deepest<0){
  corrected=add(pos,deepNormal,-deepest);double normalSpeed=dot(velocity,deepNormal),jumpSpeed=std::min(std::abs(velocity[1]),std::abs(normalSpeed));
  if(contact.pendingLanding&&s.phase=="grip"&&jumpSpeed>cfg(p,"trigFallToJumpVel")){auto tangent=add(velocity,deepNormal,-normalSpeed);double angle=std::acos(clamp(deepNormal[1]))*180/pi;if(tangent[1]<0)angle=-angle;velocity=add(scale(tangent,p.contact.curve("fallToJumpLevelVelCurve",angle)),deepNormal,jumpSpeed*p.contact.curve("fallToJumpCurve",jumpSpeed));}
  else velocity=groundVelocity(velocity,cfg(p,"newOnGroundChangeVel")&&velocity[1]>0&&normalSpeed>0?old.lastGroundUp:deepNormal,p);
  contact.pendingLanding=false;
 }
 const auto& points=contact.points;
 if(contact.count>=3){int a,b,c;if(!points[2]){a=0;b=1;c=3;}else if(!points[0]){a=3;b=2;c=1;}else if(!points[3]){a=0;b=1;c=2;}else{a=0;b=3;c=2;}contact.normal=norm(cross(add(*points[a],*points[c],-1),add(*points[b],*points[c],-1)));}
 else if(contact.count==2&&((points[0]&&points[3])||(points[1]&&points[2]))){V3 sum=old.normal;for(auto n:normals)if(n)sum=add(sum,*n);contact.normal=scale(sum,.5);}
 contact.lastGroundUp=deepNormal;auto target=old.targetUp;
 if(contact.count>=3)target=contact.normal;
 else if(grounded){std::vector<int> indices;for(int i=0;i<4;i++)if(points[i])indices.push_back(i);bool adjacent=indices.size()==1||(indices.size()==2&&indices[0]+indices[1]!=3);
  if(adjacent&&!ray(pos,scale(axes.up,-1),profile.size[1]*.5,true)){V3 pivot{};for(auto i:indices)pivot=add(pivot,bases[i],1./indices.size());auto axis=norm(cross(add(pos,pivot,-1),{0,-1,0}));double angle=cfg(p,"goundRotSpeed")*p.scalar("goundRotSpeedCoef",1)*dt*pi/180;if(std::abs(axes.right[1])<std::sin(cfg(p,"limitCanRotateZAngle")*pi/180))target=axisRotate(target,axis,angle);else target=add(target,add({0,1,0},target,-1),cfg(p,"rotateResetCoef"));}
 }else if(axes.front[1]>std::cos(cfg(p,"airRotMaxAngle")*pi/180))target=axisRotate(target,axes.right,cfg(p,"airRotSpeed")*p.scalar("airRotSpeedCoef",1)*dt*pi/180);
 contact.targetUp=target;s.position={corrected[0],corrected[2]};s.height=corrected[1]-s.trackHeight-profile.rootHeight;s.velocity={velocity[0],velocity[2]};s.verticalVelocity=velocity[1];s.landings+=!s.grounded&&grounded?1:0;s.grounded=grounded;s.groundContact=contact;if(grounded)s.airTime=0;return s;
}
void alignGround(State& s,double dt){if(!s.groundContact)return;auto axes=bodyAxes(s);auto up=vectorNormalize(s.groundContact->targetUp),front=vectorNormalize(cross(axes.right,up)),right=vectorNormalize(cross(up,front));auto q=slerp(axes.q,basisQuaternion(right,up,front),std::min(1.,10*dt));auto qr=rotate({1,0,0},q),qu=rotate({0,1,0},q),qf=rotate({0,0,1},q);s.pitch=std::asin(clamp(qf[1]));s.roll=std::abs(qf[1])<.9999999?std::atan2(qr[1],qu[1]):0;s.hasRoll=true;s.targetPitch=std::asin(clamp(front[1]));}
V3 wallVelocity(V3 v,V3 normal,const State& state,const Parameters& p,bool driftPressed,bool nativeContact,const V3* nativeFront){
 constexpr double kph=3.5999999046325684,radToDeg=57.295780181884766;const V3 n{normal[0],0,normal[2]};double lengthSq=dot(n,n),d=dot(v,n);if(!nativeContact&&(lengthSq<1e-12||d>=-1e-8))return v;
 double projection=lengthSq<1.401298464324817e-45?0:d/lengthSq;auto tangent=add(v,n,-projection);double forwardDot=nativeFront?(*nativeFront)[0]*n[0]+(*nativeFront)[2]*n[2]:std::cos(state.pitch)*(n[0]*std::sin(state.heading)+n[2]*std::cos(state.heading));double angle=std::acos(clamp(forwardDot))*radToDeg;
 bool drifting=(state.grounded&&state.phase!="grip")||driftPressed;std::string prefix=drifting?"driftKartWallCol":"kartWallCol";
 double pushAngle=p.wall.curve(prefix+"NormalPushByAngle",angle),normalSpeed=std::abs(projection)*std::sqrt(lengthSq),pushSpeed=p.wall.curve(prefix+"NormalPushBySpeed",normalSpeed*kph),push=pushAngle/kph*(1+pushSpeed/kph)*p.scalar("driftCarHeadColNormalCoef",1),tangentFactor=1+p.wall.curve(prefix+"ParallelVelCoefByAngle",angle);return add(scale(tangent,tangentFactor),n,push);
}
State resolveWallContact(State state,const Parameters& p,const WallRay& ray,V3 lastNativePosition,bool driftPressed,const BodyAxes& axes,bool smartAssist){
 auto origin=V3{state.position.x,state.trackHeight+state.height+p.collider.rootHeight,state.position.z};double hx=p.collider.size[0]*.5,hy=p.collider.size[1]*.5,hz=p.collider.size[2]*.5,diagonal=std::hypot(hx,hy,hz);auto corner=[&](double x,double z){return scale(add(add(scale(axes.front,z*hz),axes.right,x*hx),axes.up,hy),1/diagonal);};
 std::array<V3,8> directions{axes.front,corner(-1,1),corner(1,1),scale(axes.right,-1),axes.right,scale(axes.front,-1),corner(-1,-1),corner(1,-1)};std::array<double,8> lengths{hz,diagonal,diagonal,hx,hx,hz,diagonal,diagonal};std::uint32_t mask=0x6000u|(smartAssist?1u<<17:0);
 struct WallContact{V3 normal;double delta;int layer;};std::vector<WallContact> hits;
 for(int i=0;i<8;i++){auto hit=ray(origin,directions[i],lengths[i],mask);if(!hit||!std::isfinite(hit->distance)||hit->distance<0||hit->distance>=lengths[i]||(mask&(1u<<hit->layer))==0||!nativeWallNormal(hit->layer,hit->normal,smartAssist,p))continue;bool ignored=dot(lastNativePosition,lastNativePosition)>=1e-10&&dot(add(hit->point,lastNativePosition,-1),hit->normal)>0;hits.push_back({hit->normal,lengths[i]-hit->distance,ignored?-1:hit->layer});}
 if(hits.empty())return state;auto normal=hits[0].normal;
 if(hits.size()>=2){std::vector<V3> clusters;for(const auto& hit:hits){if(hit.layer<0)continue;bool matched=false;for(auto& cluster:clusters)if(dot(cluster,hit.normal)>.94){cluster=scale(add(cluster,hit.normal),.5);matched=true;}if(!matched)clusters.push_back(hit.normal);}if(!clusters.empty()){normal={0,0,0};for(auto c:clusters)normal=add(normal,c);normal=scale(normal,1./clusters.size());}}
 auto corrected=add(origin,normal,hits[0].delta);V3 velocity{state.velocity.x,state.verticalVelocity,state.velocity.z};
 if(nativeWallNormal(hits[0].layer,normal,smartAssist,p)){if(smartAssist){V3 flat{normal[0],0,normal[2]};double squared=dot(flat,flat);velocity=add(velocity,flat,squared<1.401298464324817e-45?0:-dot(velocity,flat)/squared);}else velocity=wallVelocity(velocity,normal,state,p,driftPressed,true,&axes.front);}
 state.position={corrected[0],corrected[2]};state.height=corrected[1]-state.trackHeight-p.collider.rootHeight;state.velocity={velocity[0],velocity[2]};state.verticalVelocity=velocity[1];return state;
}
World::World(std::vector<Triangle> source,bool assist):smartAssist(assist){
 triangles_.reserve(source.size());std::size_t references=0;for(auto t:source){
  for(double coordinate:t.p)if(!std::isfinite(coordinate)||std::abs(coordinate)>1e7)throw std::invalid_argument("Invalid triangle coordinate");
  if(t.layer< -1||t.layer>31)throw std::invalid_argument("Invalid triangle layer");
  for(double normal:t.n)if(!std::isfinite(normal))throw std::invalid_argument("Invalid triangle normal");
  const auto nx=static_cast<std::size_t>(cell(std::max({t.p[0],t.p[3],t.p[6]})+indexPadding)-cell(std::min({t.p[0],t.p[3],t.p[6]})-indexPadding)+1);
  const auto nz=static_cast<std::size_t>(cell(std::max({t.p[2],t.p[5],t.p[8]})+indexPadding)-cell(std::min({t.p[2],t.p[5],t.p[8]})-indexPadding)+1);
  if(nx*nz>1000000||references+nx*nz>10000000)throw std::invalid_argument("Collision index budget exceeded");references+=nx*nz;auto n=cross(add(vertex(t,3),vertex(t,0),-1),add(vertex(t,6),vertex(t,0),-1));double l=length(n);if(l<1e-7)continue;if(length(t.n)==0)t.n=scale(n,1/l);else t.n=scale(t.n,1/length(t.n));t.floor=std::abs(n[1])/l>=floorCutoff;triangles_.push_back(t);std::size_t index=triangles_.size()-1;
  for(int x=cell(std::min({t.p[0],t.p[3],t.p[6]})-indexPadding);x<=cell(std::max({t.p[0],t.p[3],t.p[6]})+indexPadding);x++)for(int z=cell(std::min({t.p[2],t.p[5],t.p[8]})-indexPadding);z<=cell(std::max({t.p[2],t.p[5],t.p[8]})+indexPadding);z++){cells_[key(x,z)].push_back(index);if(!t.assist)solidCells_[key(x,z)].push_back(index);}
 }
}
std::optional<Hit> World::raycast(V3 origin,V3 direction,double length,std::uint32_t mask)const{
 if(!std::isfinite(length)||length<0)throw std::invalid_argument("Invalid ray length");
 for(double value:direction)if(!std::isfinite(value))throw std::invalid_argument("Invalid ray direction");
 std::optional<Hit> best;auto end=add(origin,direction,length);for(auto index:candidates(smartAssist?cells_:solidCells_,origin,end)){const auto& t=triangles_[index];int layer=t.layer<0?(t.floor?13:14):t.layer;if(t.inferred||(mask&(1u<<layer))==0)continue;double side=t.layer<0?(t.floor?(t.n[1]<0?-1:1):(dot(t.n,direction)>0?-1:1)):1;auto n=scale(t.n,side);double den=dot(n,direction);if(den>=-1e-10)continue;double distance=dot(n,add(vertex(t,0),origin,-1))/den;if(distance<0||distance>length||(best&&distance>=best->distance))continue;auto point=add(origin,direction,distance);if(inside(t,point))best=Hit{point,n,distance,layer};}return best;
}
std::optional<Hit> World::raycastRoad(V3 origin,V3 direction,double length,bool center)const{auto hit=raycast(origin,direction,length,0x202000u);if(hit&&!center&&hit->layer==13&&std::abs(hit->normal[1])<floorCutoff)return {};return hit;}
State World::prepare(State state,const Parameters& p,double dt)const{return prepareGround(std::move(state),p,dt,[&](V3 o,V3 d,double l,bool center){return raycastRoad(o,d,l,center);});}
Surface World::sample(const State& state)const{
 if(state.groundContact&&std::abs(state.groundContact->normal[1])>1e-6){auto n=state.groundContact->normal;return {state.trackHeight+state.height,-n[0]/n[1],-n[2]/n[1],true};}
 std::optional<Surface> best;double hint=state.trackHeight+state.height;auto& map=smartAssist?cells_:solidCells_;auto found=map.find(key(cell(state.position.x),cell(state.position.z)));
 if(found!=map.end())for(auto index:found->second){auto& t=triangles_[index];if(!t.floor)continue;auto& p=t.p;double ax=p[3]-p[0],az=p[5]-p[2],bx=p[6]-p[0],bz=p[8]-p[2],den=ax*bz-az*bx;if(std::abs(den)<1e-8)continue;double u=((state.position.x-p[0])*bz-(state.position.z-p[2])*bx)/den,v=(ax*(state.position.z-p[2])-az*(state.position.x-p[0]))/den;if(u< -1e-5||v< -1e-5||u+v>1.00001)continue;Surface surface{p[1]+u*(p[4]-p[1])+v*(p[7]-p[1]),((p[4]-p[1])*bz-az*(p[7]-p[1]))/den,(ax*(p[7]-p[1])-(p[4]-p[1])*bx)/den,true};if(!best||std::abs(surface.height-hint)<std::abs(best->height-hint))best=surface;}
 return best.value_or(Surface{state.trackHeight,0,0,true});
}
State World::constrain(const State& previous,State next,double ay,double dt,const Parameters& p,bool driftPressed,bool prepared)const{
 double x=previous.position.x,z=previous.position.z,h=previous.trackHeight,vx=next.velocity.x,vz=next.velocity.z,oldY=h+previous.height,vv=previous.verticalVelocity+ay*dt,y=oldY,dx=next.position.x-x,dz=next.position.z-z;bool landed=false;const double required=std::ceil(std::hypot(dx,dz,vv*dt)/.4);if(!std::isfinite(required)||required>100000)throw std::invalid_argument("Contact substep budget exceeded");int steps=std::max(1,static_cast<int>(required));
 for(int i=0;i<steps;i++){double nx=x+dx/steps,nz=z+dz/steps,py=y;y+=vv*dt/steps;double root=p.collider.rootHeight;auto result=sweepAir(*this,smartAssist?cells_:solidCells_,{x,py+root,z},{nx,y+root,nz},{vx,vv,vz},p);nx=result.end[0];y=result.end[1]-root;nz=result.end[2];if(result.velocity[0]!=vx||result.velocity[1]!=vv||result.velocity[2]!=vz){vx=result.velocity[0];vv=result.velocity[1];vz=result.velocity[2];dx=vx*dt;dz=vz*dt;}landed=landed||result.landed;x=nx;z=nz;}
 next.position={x,z};next.velocity={vx,vz};next.trackHeight=h;next.hasTrackHeight=true;next.height=y-h;next.verticalVelocity=vv;
 auto moved=resolveWallContact(std::move(next),p,[&](V3 o,V3 d,double l,std::uint32_t mask){return raycast(o,d,l,mask);},{previous.position.x,oldY+p.collider.rootHeight,previous.position.z},driftPressed,bodyAxes(previous),smartAssist);auto resolved=prepared?moved:prepare(moved,p,dt);resolved.airTime=resolved.grounded?0:previous.airTime+dt;resolved.landings=previous.landings+(!prepared&&!previous.grounded&&(landed||resolved.grounded)?1:0);return resolved;
}
}

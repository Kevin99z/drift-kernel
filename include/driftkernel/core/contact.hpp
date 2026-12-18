#pragma once
// 3D pose, finite triangle rays, ground support, wall response and continuous collision (formerly src/contact.cpp).
// Ray/ground callbacks are template parameters (static dispatch); collision candidates come from flat sorted cell
// tables and are visited in exactly the historical order (cells x-major then z, insertion order, first occurrence).
#include "driftkernel/core/boost.hpp"
#include <type_traits>

namespace driftkernel {
namespace core {

constexpr double cellSize = 32, indexPadding = 2, floorCutoff = .6427876063037709;
constexpr int kMaxSweepNormals = 32, kMaxSweepHits = 64;

template <class R> using QT = Arr<R, 4>;
template <class R> DK_HD V3T<R> add(V3T<R> a, const V3T<R>& b, NoDeduce<R> scale = 1) { for (int i = 0; i < 3; i++) a[i] += b[i]*scale; return a; }
template <class R> DK_HD V3T<R> scale(V3T<R> a, NoDeduce<R> f) { for (auto& x : a) x *= f; return a; }
template <class R> DK_HD R dot(const V3T<R>& a, const V3T<R>& b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
template <class R> DK_HD V3T<R> cross(const V3T<R>& a, const V3T<R>& b) { return {{a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]}}; }
template <class R> DK_HD R length(const V3T<R>& a) { return m::hypot(a[0], a[1], a[2]); }
template <class R> DK_HD V3T<R> norm(const V3T<R>& a) { const auto l = length(a); return l > R(1e-9) ? scale(a, 1/l) : V3T<R>{{0, 1, 0}}; }
template <class R> DK_HD V3T<R> vectorNormalize(const V3T<R>& a) { const auto l = length(a); return scale(a, 1/(l == 0 ? 1 : l)); }
// The browser's scaled, compensated norm avoids rounding a different contact
// normal when a road is almost flat. Keep it opt-in for Web50 double steps.
template <class R, int N> DK_HD R webHypot(const Arr<R,N>& a) {
 R maximum = 0;
 for (R v : a) maximum = m::max(maximum, m::abs(v));
 if (maximum == 0) return 0;
 R sum = 0, compensation = 0;
 for (R v : a) {
  const R scaled = v/maximum, term = scaled*scaled-compensation, next = sum+term;
  compensation = (next-sum)-term;
  sum = next;
 }
 return maximum*m::sqrt(sum);
}
template <class R> DK_HD V3T<R> webNorm(V3T<R> a) {
 const R d = webHypot(a);
 if (d <= R(1e-9)) return {{0,1,0}};
 for (R& x : a) x /= d;
 return a;
}
template <class R> DK_HD V3T<R> webRotate(V3T<R> v, const QT<R>& q) {
 const V3T<R> xyz{{q[0],q[1],q[2]}};
 const auto t = scale(cross(xyz,v),2);
 return {{v[0]+q[3]*t[0]+q[1]*t[2]-q[2]*t[1],
          v[1]+q[3]*t[1]+q[2]*t[0]-q[0]*t[2],
          v[2]+q[3]*t[2]+q[0]*t[1]-q[1]*t[0]}};
}
template <class R> DK_HD R clamp(R v, NoDeduce<R> lo = -1, NoDeduce<R> hi = 1) { return m::max(lo, m::min(hi, v)); }
template <class R> DK_HD V3T<R> rotate(V3T<R> v, const QT<R>& q) { V3T<R> xyz{{q[0], q[1], q[2]}}, t = scale(cross(xyz, v), 2); return add(add(v, t, q[3]), cross(xyz, t)); }
template <class R> DK_HD V3T<R> axisRotate(V3T<R> v, V3T<R> axis, R angle) { R s = m::sin(angle*R(.5)); return rotate(v, QT<R>{{axis[0]*s, axis[1]*s, axis[2]*s, m::cos(angle*R(.5))}}); }
template <class R> DK_HD QT<R> basisQuaternion(V3T<R> right, V3T<R> up, V3T<R> front) {
 const R m11=right[0],m12=up[0],m13=front[0],m21=right[1],m22=up[1],m23=front[1],m31=right[2],m32=up[2],m33=front[2],trace=m11+m22+m33;
 if(trace>0){R s=R(.5)/m::sqrt(trace+1);return {{(m32-m23)*s,(m13-m31)*s,(m21-m12)*s,R(.25)/s}};}
 if(m11>m22&&m11>m33){R s=2*m::sqrt(1+m11-m22-m33);return {{R(.25)*s,(m12+m21)/s,(m13+m31)/s,(m32-m23)/s}};}
 if(m22>m33){R s=2*m::sqrt(1+m22-m11-m33);return {{(m12+m21)/s,R(.25)*s,(m23+m32)/s,(m13-m31)/s}};}
 R s=2*m::sqrt(1+m33-m11-m22);return {{(m13+m31)/s,(m23+m32)/s,R(.25)*s,(m21-m12)/s}};
}
template <class R> DK_HD QT<R> slerp(const QT<R>& a, QT<R> b, R t, bool webMath = false) {
 if(t==0)return a;if(t==1)return b;
 R cosHalf=a[3]*b[3]+a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
 if(cosHalf<0){for(auto& v:b)v=-v;cosHalf=-cosHalf;}if(cosHalf>=1)return a;
 R sq=1-cosHalf*cosHalf;QT<R> q{};
 if(sq<=m::epsilon<R>()){R l=0;for(int i=0;i<4;i++){q[i]=(1-t)*a[i]+t*b[i];l+=q[i]*q[i];}l=m::sqrt(l);if(l==0)return {{0,0,0,1}};if(webMath){const R inverse=1/l;for(auto& v:q)v*=inverse;}else for(auto& v:q)v/=l;return q;}
 R sinHalf=m::sqrt(sq),half=m::atan2(sinHalf,cosHalf),ra=m::sin((1-t)*half)/sinHalf,rb=m::sin(t*half)/sinHalf;for(int i=0;i<4;i++)q[i]=a[i]*ra+b[i]*rb;return q;
}
template <class R> DK_HD int cell(R v, Err& e) {
 if (!m::isfinite(v) || m::abs(v) > R(1e7)) { e.fail(ErrSpatial); return 0; }
 return static_cast<int>(m::floor(v/R(cellSize)));
}
template <class R> DK_HD V3T<R> vertex(const TriangleT<R>& t, int i) { return {{t.p[i], t.p[i+1], t.p[i+2]}}; }
template <class R> DK_HD bool inside(const TriangleT<R>& t, V3T<R> point) {
 const auto u=add(vertex(t,3),vertex(t,0),-1),v=add(vertex(t,6),vertex(t,0),-1),q=add(point,vertex(t,0),-1);R uu=dot(u,u),uv=dot(u,v),vv=dot(v,v),qu=dot(q,u),qv=dot(q,v),d=uu*vv-uv*uv,a=(qu*vv-qv*uv)/d,b=(qv*uu-qu*uv)/d;return a>=R(-1e-6)&&b>=R(-1e-6)&&a+b<=R(1.000001);
}

DK_HD inline int findCell(const CellGrid& grid, int x, int z) {
 int lo = 0, hi = grid.count;
 while (lo < hi) {
  const int mid = lo + (hi - lo) / 2; const CellKey k = grid.keys[mid];
  if (k.x < x || (k.x == x && k.z < z)) lo = mid + 1; else hi = mid;
 }
 return lo < grid.count && grid.keys[lo].x == x && grid.keys[lo].z == z ? lo : -1;
}
// Visits each triangle once, in the order the former vector+hash-set candidate list produced.
// A triangle covers a full cell rectangle, so its first visited cell is (max(qx0,tx0), max(qz0,tz0)).
template <class R, class F> DK_HD void forEachCandidate(const WorldView<R>& world, const CellGrid& grid, V3T<R> a, V3T<R> b, Err& e, F&& visit) {
 const int maxX = cell(m::max(a[0], b[0]), e), minX = cell(m::min(a[0], b[0]), e);
 const int maxZ = cell(m::max(a[2], b[2]), e), minZ = cell(m::min(a[2], b[2]), e);
 if (e) return;
 const auto nx = static_cast<std::uint64_t>(maxX - minX + 1), nz = static_cast<std::uint64_t>(maxZ - minZ + 1);
 if (nx*nz > 1000000) { e.fail(ErrRayBudget); return; }
 for (int x = minX; x <= maxX; x++) for (int z = minZ; z <= maxZ; z++) {
  const int c = findCell(grid, x, z); if (c < 0) continue;
  for (int i = grid.offsets[c]; i < grid.offsets[c+1]; i++) {
   const int index = grid.indices[i]; const TriangleT<R>& t = world.triangles[index];
   if (x == (minX > t.cellX0 ? minX : t.cellX0) && z == (minZ > t.cellZ0 ? minZ : t.cellZ0)) visit(index);
  }
 }
}
template <class R> DK_HD const CellGrid& activeGrid(const WorldView<R>& world) { return world.smartAssist ? world.all : world.solid; }
template <class R> DK_HD bool nativeWallNormal(int layer, V3T<R> normal, bool smart, const ParamsT<R>& p) {
 return (layer==17&&smart)||layer==14||(layer==13&&m::abs(normal[1])<scalarAt(p,scalar::contact_wallNormalCutoff));
}
template <class R> DK_HD V3T<R> clipMotion(V3T<R> v, const V3T<R>* normals, int count) {
 auto valid=[&](V3T<R> q){for(int i=0;i<count;i++)if(dot(q,normals[i])<R(-1e-9))return false;return true;};if(valid(v))return v;
 V3T<R> best{{0,0,0}};R error=dot(v,v);auto consider=[&](V3T<R> q){if(!valid(q))return;auto d=add(q,v,-1);R e=dot(d,d);if(e<error){best=q;error=e;}};
 for(int i=0;i<count;i++){auto n=normals[i];consider(add(v,n,-dot(v,n)));for(int j=0;j<i;j++){auto c=cross(n,normals[j]);R l=dot(c,c);if(l>R(1e-12))consider(scale(c,dot(v,c)/l));}}
 return best;
}

template <class R> DK_HD V3T<R> groundVelocity(V3T<R> v, V3T<R> n, const ParamsT<R>& p) {
 using namespace scalar;
 R normal=dot(v,n);R c=n[1]>m::cos(scalarAt(p,contact_goundChangeLevelAngle))?clamp(scalarAt(p,contact_goundChangeLevelVelCoef),0,1)*scalarAt(p,profile_goundChangeLevelVelCoef):clamp(scalarAt(p,normal>0?contact_goundChangeDownVelCoef:contact_goundChangeUpVelCoef),0,1);return add(v,n,normal*(c-1));
}

template <class R> struct SweepT { V3T<R> end, velocity; bool landed = false; };
template <class R> DK_HD SweepT<R> sweepAir(const WorldView<R>& world, const CellGrid& grid, V3T<R> start, V3T<R> end, V3T<R> velocity,
                                            const ParamsT<R>& parameters, Err& e, R* impact = nullptr) {
 bool landed=false;V3T<R> normals[kMaxSweepNormals];int normalCount=0;
 struct Contact{V3T<R> normal;bool wall;};
 for(int pass=0;pass<4;pass++){
  auto delta=add(end,start,-1);R time=m::infinity<R>();Contact hits[kMaxSweepHits];int hitCount=0;
  forEachCandidate(world,grid,start,end,e,[&](int index){
   const auto& t=world.triangles[index];const bool tFloor=(t.flags&TriFloor)!=0;int layer=t.layer<0?(tFloor?13:14):t.layer;
   if((t.flags&TriInferred)||((0x206000u|(world.smartAssist?1u<<17:0))&(1u<<layer))==0||((t.flags&TriAssist)&&!world.smartAssist))return;
   R signedDistance=dot(t.n,add(start,vertex(t,0),-1)),normalMotion=dot(t.n,delta);
   auto sign=[](R v){return v>0?R(1.):v<0?R(-1.):R(0.);};R side=t.layer>=0?R(1):tFloor?sign(t.n[1]):m::abs(signedDistance)>R(1e-7)?sign(signedDistance):-sign(normalMotion);
   if(signedDistance*side<R(-1e-7))return;R before=signedDistance*side,travel=normalMotion*side;
   if(travel>=R(-1e-10)||before+travel>R(1e-7))return;R tHit=m::max(R(0.),before/-travel);
   if(tHit>1||tHit>time+R(1e-6)||!inside(t,add(start,delta,tHit)))return;
   if(tHit<time-R(1e-6))hitCount=0;time=m::min(time,tHit);
   if(hitCount==kMaxSweepHits){e.fail(ErrCapacity);return;}
   hits[hitCount++]={scale(t.n,side),layer==14||layer==17||(layer==13&&!tFloor)};
  });
  if(e)return {end,velocity,landed};
  if(hitCount==0)return {end,velocity,landed};auto hit=add(start,delta,time);
  for(int h=0;h<hitCount;h++){if(impact&&hits[h].wall)*impact=m::max(*impact,-dot(velocity,hits[h].normal));landed=landed||!hits[h].wall;bool seen=false;for(int i=0;i<normalCount;i++)if(dot(normals[i],hits[h].normal)>1-R(1e-8))seen=true;
   if(!seen){if(normalCount==kMaxSweepNormals){e.fail(ErrCapacity);return {end,velocity,landed};}normals[normalCount++]=hits[h].normal;}
   if(!hits[h].wall)velocity=groundVelocity(velocity,hits[h].normal,parameters);}
  auto remaining=clipMotion(scale(delta,1-time),normals,normalCount);V3T<R> sum{};for(int i=0;i<normalCount;i++)sum=add(sum,normals[i]);auto separation=clipMotion(sum,normals,normalCount);
  start=add(hit,separation,R(1e-6));end=add(start,remaining);
 }
 return {start,velocity,landed};
}

// Reduced-range cosine for the browser's YXZ quaternion. Compute the
// leading quadratic and the smaller remainder separately to retain the
// rounding of Math.cos around a quarter turn of the chassis.
DK_HD inline double webSin(double x) {
 if(m::abs(x)>0x1.921fbffffffffp-1) return m::sin(x);
 const double z=x*x;
 return x+x*z*(-1.66666666666666324348e-01+z*(8.33333333332248946124e-03
    +z*(-1.98412698298579493134e-04+z*(2.75573137070700676789e-06
    +z*(-2.50507602534068634195e-08+z*1.58969099521155010221e-10)))));
}
DK_HD inline double webCos(double x) {
 const double ax = m::abs(x);
 if (ax > 0x1.921fbffffffffp-1 || ax < 0.3) return m::cos(x);
 const double z=x*x;
 const double correction=z*z*(4.16666666666666019037e-02+z*(-1.38888888888741095749e-03
     +z*(2.48015872894767294178e-05+z*(-2.75573143513906633035e-07
     +z*(2.08757232129817482790e-09-z*1.13596475577881948265e-11)))));
 const double q=ax>0.78125 ? 0.28125 : m::floor(ax*2097152.)/8388608.;
 return (1.-q)-((0.5*z-q)-correction);
}
template <class R> DK_HD BodyAxesT<R> bodyAxes(const StateT<R>& s, bool webMath = false, bool browserAngles = false) {
 R c1=m::cos(-s.pitch/2),c2=m::cos(s.heading/2),c3=m::cos(s.roll/2),s1=m::sin(-s.pitch/2),s2=m::sin(s.heading/2),s3=m::sin(s.roll/2);
 if constexpr (std::is_same<R,double>::value) { if(browserAngles){c2=webCos(s.heading/2);s2=webSin(s.heading/2);} }
 QT<R> q{{s1*c2*c3+c1*s2*s3,c1*s2*c3-s1*c2*s3,c1*c2*s3-s1*s2*c3,c1*c2*c3+s1*s2*s3}};
 if(webMath)return {q,webRotate(V3T<R>{{1,0,0}},q),webRotate(V3T<R>{{0,1,0}},q),webRotate(V3T<R>{{0,0,1}},q)};
 return {q,rotate(V3T<R>{{1,0,0}},q),rotate(V3T<R>{{0,1,0}},q),rotate(V3T<R>{{0,0,1}},q)};
}

// GroundRay: callable (V3 origin, V3 direction, R length, bool center) -> optional-like Hit.
template <class R, class GroundRay> DK_HD StateT<R> prepareGround(StateT<R> s, const ParamsT<R>& p, R dt, const GroundRay& ray, bool webMath = false, bool browserAngles = false) {
 using namespace scalar;
 const auto& profile=p.collider;const auto axes=bodyAxes(s,webMath,browserAngles);GroundContactT<R> old=s.groundContact.value_or(GroundContactT<R>{});if(!s.groundContact)old.travel.fill(scalarAt(p,contact_maxTravel));
 const V3T<R> pos{{s.position.x,s.trackHeight+s.height+profile.rootHeight,s.position.z}};auto contact=old;contact.travel.fill(0);contact.deltaTravel.fill(0);contact.points.fill({});contact.count=0;
 Arr<Opt<V3T<R>>,4> normals{};Arr<V3T<R>,4>bases{};R deepest=0;V3T<R> deepNormal{{0,1,0}};
 for(int i=0;i<4;i++){
  const auto offset=profile.contactOffsets[i];auto base=add(add(add(pos,axes.right,offset[0]),axes.up,offset[1]),axes.front,offset[2]);if(dt>R(.021))base[1]-=R(.18000000715255737);bases[i]=base;
  const auto hit=ray(add(base,axes.up),scale(axes.up,-1),1+scalarAt(p,contact_contactExDis),false);if(!hit)continue;
  contact.points[i]=hit->point;normals[i]=hit->normal;contact.count++;R delta=hit->distance-1;if(delta<deepest){deepest=delta;deepNormal=hit->normal;}
  contact.travel[i]=clamp(dot(hit->point,axes.up)-(dot(pos,axes.up)-scalarAt(p,contact_maxTravel)),0,2*scalarAt(p,contact_maxTravel));contact.deltaTravel[i]=contact.travel[i]-old.travel[i];
 }
 const bool grounded=contact.count>0;contact.pendingLanding=old.pendingLanding||(!s.grounded&&grounded);V3T<R> velocity{{s.velocity.x,s.verticalVelocity,s.velocity.z}},corrected=pos;
 if(deepest<0){
  corrected=add(pos,deepNormal,-deepest);R normalSpeed=dot(velocity,deepNormal),jumpSpeed=m::min(m::abs(velocity[1]),m::abs(normalSpeed));
  if(contact.pendingLanding&&s.phase==PhaseId::grip&&jumpSpeed>scalarAt(p,contact_trigFallToJumpVel)){auto tangent=add(velocity,deepNormal,-normalSpeed);R angle=m::acos(clamp(deepNormal[1]))*180/R(piValue);if(tangent[1]<0)angle=-angle;velocity=add(scale(tangent,curveAt(p,curve::contact_fallToJumpLevelVelCurve,angle)),deepNormal,jumpSpeed*curveAt(p,curve::contact_fallToJumpCurve,jumpSpeed));}
  else velocity=groundVelocity(velocity,scalarAt(p,contact_newOnGroundChangeVel)&&velocity[1]>0&&normalSpeed>0?old.lastGroundUp:deepNormal,p);
  contact.pendingLanding=false;
 }
 const auto& points=contact.points;
 if(contact.count>=3){int a,b,c;if(!points[2]){a=0;b=1;c=3;}else if(!points[0]){a=3;b=2;c=1;}else if(!points[3]){a=0;b=1;c=2;}else{a=0;b=3;c=2;}auto n=cross(add(*points[a],*points[c],-1),add(*points[b],*points[c],-1));contact.normal=webMath?webNorm(n):norm(n);}
 else if(contact.count==2&&((points[0]&&points[3])||(points[1]&&points[2]))){V3T<R> sum=old.normal;for(const auto& n:normals)if(n)sum=add(sum,*n);contact.normal=scale(sum,R(.5));}
 contact.lastGroundUp=deepNormal;auto target=old.targetUp;
 if(contact.count>=3)target=contact.normal;
 else if(grounded){int indices[4];int indexCount=0;for(int i=0;i<4;i++)if(points[i])indices[indexCount++]=i;bool adjacent=indexCount==1||(indexCount==2&&indices[0]+indices[1]!=3);
  if(adjacent&&!ray(pos,scale(axes.up,-1),profile.size[1]*R(.5),true)){V3T<R> pivot{};for(int k=0;k<indexCount;k++)pivot=add(pivot,bases[indices[k]],R(1.)/R(indexCount));auto axis=norm(cross(add(pos,pivot,-1),{{0,-1,0}}));R angle=scalarAt(p,contact_goundRotSpeed)*scalarAt(p,profile_goundRotSpeedCoef)*dt*R(piValue)/180;if(m::abs(axes.right[1])<m::sin(scalarAt(p,contact_limitCanRotateZAngle)*R(piValue)/180))target=axisRotate(target,axis,angle);else target=add(target,add({{0,1,0}},target,-1),scalarAt(p,contact_rotateResetCoef));}
 }else if(axes.front[1]>m::cos(scalarAt(p,contact_airRotMaxAngle)*R(piValue)/180))target=axisRotate(target,axes.right,scalarAt(p,contact_airRotSpeed)*scalarAt(p,profile_airRotSpeedCoef)*dt*R(piValue)/180);
 contact.targetUp=target;s.position={corrected[0],corrected[2]};s.height=corrected[1]-s.trackHeight-profile.rootHeight;s.velocity={velocity[0],velocity[2]};s.verticalVelocity=velocity[1];s.landings+=!s.grounded&&grounded?1:0;s.grounded=grounded;s.groundContact=contact;if(grounded)s.airTime=0;return s;
}
template <class R> DK_HD void alignGround(StateT<R>& s, R dt) {
 if(!s.groundContact)return;auto axes=bodyAxes(s);auto up=vectorNormalize(s.groundContact->targetUp),front=vectorNormalize(cross(axes.right,up)),right=vectorNormalize(cross(up,front));auto q=slerp(axes.q,basisQuaternion(right,up,front),m::min(R(1.),10*dt));auto qr=rotate(V3T<R>{{1,0,0}},q),qu=rotate(V3T<R>{{0,1,0}},q),qf=rotate(V3T<R>{{0,0,1}},q);s.pitch=m::asin(clamp(qf[1]));s.roll=m::abs(qf[1])<R(.9999999)?m::atan2(qr[1],qu[1]):R(0);s.hasRoll=true;s.targetPitch=m::asin(clamp(front[1]));
}
template <class R> DK_HD V3T<R> wallVelocity(V3T<R> v, V3T<R> normal, const StateT<R>& state, const ParamsT<R>& p, bool driftPressed = false,
                                             bool nativeContact = false, const V3T<R>* nativeFront = nullptr, bool* pushed = nullptr) {
 using namespace curve;
 const R kph=R(3.5999999046325684),radToDeg=R(57.295780181884766);const V3T<R> n{{normal[0],0,normal[2]}};R lengthSq=dot(n,n),d=dot(v,n);if(!nativeContact&&(lengthSq<R(1e-12)||d>=R(-1e-8)))return v;
 if(pushed)*pushed=true;
 R projection=lengthSq<R(1.401298464324817e-45)?R(0):d/lengthSq;auto tangent=add(v,n,-projection);R forwardDot=nativeFront?(*nativeFront)[0]*n[0]+(*nativeFront)[2]*n[2]:m::cos(state.pitch)*(n[0]*m::sin(state.heading)+n[2]*m::cos(state.heading));R angle=m::acos(clamp(forwardDot))*radToDeg;
 bool drifting=(state.grounded&&state.phase!=PhaseId::grip)||driftPressed;
 const int byAngle=drifting?wall_driftKartWallColNormalPushByAngle:wall_kartWallColNormalPushByAngle,bySpeed=drifting?wall_driftKartWallColNormalPushBySpeed:wall_kartWallColNormalPushBySpeed,parallel=drifting?wall_driftKartWallColParallelVelCoefByAngle:wall_kartWallColParallelVelCoefByAngle;
 R pushAngle=curveAt(p,byAngle,angle),normalSpeed=m::abs(projection)*m::sqrt(lengthSq),pushSpeed=curveAt(p,bySpeed,normalSpeed*kph),push=pushAngle/kph*(1+pushSpeed/kph)*scalarAt(p,scalar::profile_driftCarHeadColNormalCoef),tangentFactor=1+curveAt(p,parallel,angle);return add(scale(tangent,tangentFactor),n,push);
}
// WallRay: callable (V3 origin, V3 direction, R length, uint32 mask) -> optional-like Hit.
template <class R, class WallRay> DK_HD StateT<R> resolveWallContact(StateT<R> state, const ParamsT<R>& p, const WallRay& ray, V3T<R> lastNativePosition,
                                                                     bool driftPressed, const BodyAxesT<R>& axes, bool smartAssist = false,
                                                                     R* impact = nullptr, Opt<V3T<R>>* nativeNormal = nullptr, bool webMath = false) {
 auto origin=V3T<R>{{state.position.x,state.trackHeight+state.height+p.collider.rootHeight,state.position.z}};R hx=p.collider.size[0]*R(.5),hy=p.collider.size[1]*R(.5),hz=p.collider.size[2]*R(.5),diagonal=webMath?webHypot(V3T<R>{{hx,hy,hz}}):m::hypot(hx,hy,hz);auto corner=[&](R x,R z){return scale(add(add(scale(axes.front,z*hz),axes.right,x*hx),axes.up,hy),1/diagonal);};
 Arr<V3T<R>,8> directions{{axes.front,corner(-1,1),corner(1,1),scale(axes.right,-1),axes.right,scale(axes.front,-1),corner(-1,-1),corner(1,-1)}};Arr<R,8> lengths{{hz,diagonal,diagonal,hx,hx,hz,diagonal,diagonal}};std::uint32_t mask=0x6000u|(smartAssist?1u<<17:0);
 struct WallContact{V3T<R> normal;R delta;int layer;};WallContact hits[8];int hitCount=0;
 for(int i=0;i<8;i++){auto hit=ray(origin,directions[i],lengths[i],mask);if(!hit||!m::isfinite(hit->distance)||hit->distance<0||hit->distance>=lengths[i]||(mask&(1u<<hit->layer))==0||!nativeWallNormal(hit->layer,hit->normal,smartAssist,p))continue;bool ignored=dot(lastNativePosition,lastNativePosition)>=R(1e-10)&&dot(add(hit->point,lastNativePosition,-1),hit->normal)>0;hits[hitCount++]={hit->normal,lengths[i]-hit->distance,ignored?-1:hit->layer};}
 if(hitCount==0)return state;auto normal=hits[0].normal;
 if(hitCount>=2){V3T<R> clusters[8];int clusterCount=0;for(int h=0;h<hitCount;h++){const auto& hit=hits[h];if(hit.layer<0)continue;bool matched=false;for(int c=0;c<clusterCount;c++)if(dot(clusters[c],hit.normal)>R(.94)){clusters[c]=scale(add(clusters[c],hit.normal),R(.5));matched=true;}if(!matched)clusters[clusterCount++]=hit.normal;}if(clusterCount!=0){normal={{0,0,0}};for(int c=0;c<clusterCount;c++)normal=add(normal,clusters[c]);normal=scale(normal,R(1.)/R(clusterCount));}}
 auto corrected=add(origin,normal,hits[0].delta);V3T<R> velocity{{state.velocity.x,state.verticalVelocity,state.velocity.z}};
 if(impact)*impact=m::max(*impact,-dot(velocity,normal));
 if(nativeWallNormal(hits[0].layer,normal,smartAssist,p)){if(nativeNormal)*nativeNormal=normal;if(smartAssist){V3T<R> flat{{normal[0],0,normal[2]}};R squared=dot(flat,flat);velocity=add(velocity,flat,squared<R(1.401298464324817e-45)?R(0):-dot(velocity,flat)/squared);}else{velocity=wallVelocity(velocity,normal,state,p,driftPressed,true,&axes.front);wallHitGauge(state,p);}}
 state.position={corrected[0],corrected[2]};state.height=corrected[1]-state.trackHeight-p.collider.rootHeight;state.velocity={velocity[0],velocity[2]};state.verticalVelocity=velocity[1];return state;
}

template <class R> DK_HD Opt<HitT<R>> raycast(const WorldView<R>& world, V3T<R> origin, V3T<R> direction, R length, std::uint32_t mask, Err& e) {
 if(!m::isfinite(length)||length<0){e.fail(ErrRayLength);return {};}
 for(R value:direction)if(!m::isfinite(value)){e.fail(ErrRayDirection);return {};}
 Opt<HitT<R>> best;auto end=add(origin,direction,length);
 forEachCandidate(world,activeGrid(world),origin,end,e,[&](int index){const auto& t=world.triangles[index];const bool tFloor=(t.flags&TriFloor)!=0;int layer=t.layer<0?(tFloor?13:14):t.layer;if((t.flags&TriInferred)||(mask&(1u<<layer))==0)return;R side=t.layer<0?(tFloor?(t.n[1]<0?R(-1):R(1)):(dot(t.n,direction)>0?R(-1):R(1))):R(1);auto n=scale(t.n,side);R den=dot(n,direction);if(den>=R(-1e-10))return;R distance=dot(n,add(vertex(t,0),origin,-1))/den;if(distance<0||distance>length||(best&&distance>=best->distance))return;auto point=add(origin,direction,distance);if(inside(t,point))best=HitT<R>{point,n,distance,layer};});
 return best;
}
template <class R> DK_HD Opt<HitT<R>> raycastRoad(const WorldView<R>& world, V3T<R> origin, V3T<R> direction, R length, bool center, Err& e) {
 auto hit=raycast(world,origin,direction,length,0x202000u,e);if(hit&&!center&&hit->layer==13&&m::abs(hit->normal[1])<R(floorCutoff))return {};return hit;
}
template <class R> DK_HD StateT<R> worldPrepare(const WorldView<R>& world, StateT<R> state, const ParamsT<R>& p, R dt, Err& e, bool webMath = false, bool browserAngles = false) {
 return prepareGround(state,p,dt,[&](V3T<R> o,V3T<R> d,R l,bool center){return raycastRoad(world,o,d,l,center,e);},webMath,browserAngles);
}
template <class R> DK_HD Opt<SurfaceT<R>> worldSurfaceAt(const WorldView<R>& world, const StateT<R>& state, Err& e) {
 Opt<SurfaceT<R>> best;R hint=state.trackHeight+state.height;const CellGrid& grid=activeGrid(world);const int cx=cell(state.position.x,e),cz=cell(state.position.z,e);if(e)return {};const int found=findCell(grid,cx,cz);
 if(found>=0)for(int i=grid.offsets[found];i<grid.offsets[found+1];i++){const auto& t=world.triangles[grid.indices[i]];if(!(t.flags&TriFloor))continue;const auto& p=t.p;R ax=p[3]-p[0],az=p[5]-p[2],bx=p[6]-p[0],bz=p[8]-p[2],den=ax*bz-az*bx;if(m::abs(den)<R(1e-8))continue;R u=((state.position.x-p[0])*bz-(state.position.z-p[2])*bx)/den,v=(ax*(state.position.z-p[2])-az*(state.position.x-p[0]))/den;if(u< R(-1e-5)||v< R(-1e-5)||u+v>R(1.00001))continue;SurfaceT<R> surface{p[1]+u*(p[4]-p[1])+v*(p[7]-p[1]),((p[4]-p[1])*bz-az*(p[7]-p[1]))/den,(ax*(p[7]-p[1])-(p[4]-p[1])*bx)/den,true};if(!best||m::abs(surface.height-hint)<m::abs(best->height-hint))best=surface;}
 return best;
}
template <class R> DK_HD SurfaceT<R> worldSample(const WorldView<R>& world, const StateT<R>& state, Err& e) {
 if(state.groundContact&&m::abs(state.groundContact->normal[1])>R(1e-6)){auto n=state.groundContact->normal;return {state.trackHeight+state.height,-n[0]/n[1],-n[2]/n[1],true};}
 const auto surface=worldSurfaceAt(world,state,e);if(e)return {};
 return surface.value_or(SurfaceT<R>{state.trackHeight,0,0,true});
}
template <class R> DK_HD StateT<R> worldConstrain(const WorldView<R>& world, const StateT<R>& previous, StateT<R> next, R ay, Time dt, const ParamsT<R>& p,
                                                 bool driftPressed, bool prepared, Err& e, R* impact = nullptr, Opt<V3T<R>>* nativeNormal = nullptr, bool webMath = false, bool browserAngles = false) {
 const R rdt=R(dt);
 R x=previous.position.x,z=previous.position.z,h=previous.trackHeight,vx=next.velocity.x,vz=next.velocity.z,oldY=h+previous.height,vv=previous.verticalVelocity+ay*rdt,y=oldY,dx=next.position.x-x,dz=next.position.z-z;bool landed=false;const R required=m::ceil((webMath?webHypot(V3T<R>{{dx,dz,vv*rdt}}):m::hypot(dx,dz,vv*rdt))/R(.4));if(!m::isfinite(required)||required>100000){e.fail(ErrSubsteps);return next;}int steps=m::max(1,static_cast<int>(required));
 const CellGrid& grid=activeGrid(world);
 for(int i=0;i<steps;i++){R nx=x+dx/steps,nz=z+dz/steps,py=y;y+=vv*rdt/steps;R root=p.collider.rootHeight;auto result=sweepAir(world,grid,V3T<R>{{x,py+root,z}},V3T<R>{{nx,y+root,nz}},V3T<R>{{vx,vv,vz}},p,e,impact);if(e)return next;nx=result.end[0];y=result.end[1]-root;nz=result.end[2];if(result.velocity[0]!=vx||result.velocity[1]!=vv||result.velocity[2]!=vz){vx=result.velocity[0];vv=result.velocity[1];vz=result.velocity[2];dx=vx*rdt;dz=vz*rdt;}landed=landed||result.landed;x=nx;z=nz;}
 next.position={x,z};next.velocity={vx,vz};next.trackHeight=h;next.hasTrackHeight=true;next.height=y-h;next.verticalVelocity=vv;
 auto moved=resolveWallContact(next,p,[&](V3T<R> o,V3T<R> d,R l,std::uint32_t mask){return raycast(world,o,d,l,mask,e);},V3T<R>{{previous.position.x,oldY+p.collider.rootHeight,previous.position.z}},driftPressed,bodyAxes(previous,webMath,browserAngles),world.smartAssist,impact,nativeNormal,webMath);if(e)return moved;auto resolved=prepared?moved:worldPrepare(world,moved,p,rdt,e);resolved.airTime=resolved.grounded?Time(0):previous.airTime+dt;resolved.landings=previous.landings+(!prepared&&!previous.grounded&&(landed||resolved.grounded)?1:0);return resolved;
}

}  // namespace core
}  // namespace driftkernel

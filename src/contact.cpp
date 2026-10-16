#include "driftkernel/kernel.hpp"
#include <algorithm>
#include <map>
#include <utility>
namespace driftkernel {
namespace {
constexpr double indexPadding=core::indexPadding,floorCutoff=core::floorCutoff;
int cell(double v){Err e;const int c=core::cell(v,e);if(e)throw std::invalid_argument(errorMessage(e.code));return c;}
std::optional<Hit> standard(const Opt<Hit>& hit){return hit?std::optional<Hit>(*hit):std::nullopt;}
void flatten(const std::map<std::pair<int,int>,std::vector<int>>& cells,std::vector<CellKey>& keys,std::vector<int>& offsets,std::vector<int>& indices){
 keys.clear();offsets.assign(1,0);indices.clear();
 for(const auto& entry:cells){keys.push_back({entry.first.first,entry.first.second});indices.insert(indices.end(),entry.second.begin(),entry.second.end());offsets.push_back(static_cast<int>(indices.size()));}
}
}
BodyAxes bodyAxes(const State& s){return core::bodyAxes(s);}
V3 groundVelocity(V3 v,V3 n,const Parameters& p){return core::groundVelocity(v,n,*resolveParameters<double>(p));}
State prepareGround(State s,const Parameters& p,double dt,const GroundRay& ray){return core::prepareGround(s,*resolveParameters<double>(p),dt,ray);}
void alignGround(State& s,double dt){core::alignGround(s,dt);}
V3 wallVelocity(V3 v,V3 normal,const State& state,const Parameters& p,bool driftPressed,bool nativeContact,const V3* nativeFront){
 return core::wallVelocity(v,normal,state,*resolveParameters<double>(p),driftPressed,nativeContact,nativeFront);
}
State resolveWallContact(State state,const Parameters& p,const WallRay& ray,V3 lastNativePosition,bool driftPressed,const BodyAxes& axes,bool smartAssist){
 return core::resolveWallContact(state,*resolveParameters<double>(p),ray,lastNativePosition,driftPressed,axes,smartAssist);
}
World::World(std::vector<Triangle> source,bool assist):smartAssist(assist){
 using core::add;using core::cross;using core::length;using core::scale;
 source_.reserve(source.size());std::size_t references=0;
 // Cell lists keep triangle insertion order; std::map orders cells for the flat binary-searched tables.
 std::map<std::pair<int,int>,std::vector<int>> cells,solidCells;
 const auto vertex=[](const Triangle& t,int i){return V3{{t.p[i],t.p[i+1],t.p[i+2]}};};
 for(auto t:source){
  for(double coordinate:t.p)if(!std::isfinite(coordinate)||std::abs(coordinate)>1e7)throw std::invalid_argument("Invalid triangle coordinate");
  if(t.layer< -1||t.layer>31)throw std::invalid_argument("Invalid triangle layer");
  for(double normal:t.n)if(!std::isfinite(normal))throw std::invalid_argument("Invalid triangle normal");
  const auto nx=static_cast<std::size_t>(cell(std::max({t.p[0],t.p[3],t.p[6]})+indexPadding)-cell(std::min({t.p[0],t.p[3],t.p[6]})-indexPadding)+1);
  const auto nz=static_cast<std::size_t>(cell(std::max({t.p[2],t.p[5],t.p[8]})+indexPadding)-cell(std::min({t.p[2],t.p[5],t.p[8]})-indexPadding)+1);
  if(nx*nz>1000000||references+nx*nz>10000000)throw std::invalid_argument("Collision index budget exceeded");references+=nx*nz;auto n=cross(add(vertex(t,3),vertex(t,0),-1),add(vertex(t,6),vertex(t,0),-1));double l=length(n);if(l<1e-7)continue;if(length(t.n)==0)t.n=scale(n,1/l);else t.n=scale(t.n,1/length(t.n));t.floor=std::abs(n[1])/l>=floorCutoff;source_.push_back(t);const int index=static_cast<int>(source_.size()-1);
  const int x0=cell(std::min({t.p[0],t.p[3],t.p[6]})-indexPadding),x1=cell(std::max({t.p[0],t.p[3],t.p[6]})+indexPadding);
  const int z0=cell(std::min({t.p[2],t.p[5],t.p[8]})-indexPadding),z1=cell(std::max({t.p[2],t.p[5],t.p[8]})+indexPadding);
  TriangleT<double> flat;for(int i=0;i<9;i++)flat.p[i]=t.p[i];flat.n=t.n;flat.layer=t.layer;
  flat.flags=(t.inferred?TriInferred:0)|(t.assist?TriAssist:0)|(t.floor?TriFloor:0);flat.cellX0=x0;flat.cellZ0=z0;data_.triangles.push_back(flat);
  for(int x=x0;x<=x1;x++)for(int z=z0;z<=z1;z++){cells[{x,z}].push_back(index);if(!t.assist)solidCells[{x,z}].push_back(index);}
 }
 flatten(cells,data_.allKeys,data_.allOffsets,data_.allIndices);
 flatten(solidCells,data_.solidKeys,data_.solidOffsets,data_.solidIndices);
}
std::optional<Hit> World::raycast(V3 origin,V3 direction,double length,std::uint32_t mask)const{
 Err e;auto hit=core::raycast(view(),origin,direction,length,mask,e);if(e)throw std::invalid_argument(errorMessage(e.code));return standard(hit);
}
std::optional<Hit> World::raycastRoad(V3 origin,V3 direction,double length,bool center)const{
 Err e;auto hit=core::raycastRoad(view(),origin,direction,length,center,e);if(e)throw std::invalid_argument(errorMessage(e.code));return standard(hit);
}
State World::prepare(State state,const Parameters& p,double dt)const{
 Err e;auto result=core::worldPrepare(view(),state,*resolveParameters<double>(p),dt,e);if(e)throw std::invalid_argument(errorMessage(e.code));return result;
}
Surface World::sample(const State& state)const{
 Err e;auto result=core::worldSample(view(),state,e);if(e)throw std::invalid_argument(errorMessage(e.code));return result;
}
State World::constrain(const State& previous,State next,double ay,double dt,const Parameters& p,bool driftPressed,bool prepared)const{
 Err e;auto result=core::worldConstrain(view(),previous,next,ay,dt,*resolveParameters<double>(p),driftPressed,prepared,e);if(e)throw std::invalid_argument(errorMessage(e.code));return result;
}
}

#include "driftkernel/kernel.hpp"
#include <cassert>
#include <iostream>
using namespace driftkernel;
namespace {
bool near(double a,double b,double e=1e-10){return std::abs(a-b)<e;}
Parameters parameters(){Parameters p;p.collider.size={2,2,4};p.collider.rootHeight=1;p.collider.contactOffsets={V3{-1,-1,1},V3{1,-1,1},V3{-1,-1,-1},V3{1,-1,-1}};p.contact.scalars={{"maxTravel",.2},{"contactExDis",.4},{"goundChangeLevelAngle",15},{"goundChangeLevelVelCoef",.7},{"goundChangeUpVelCoef",.9},{"goundChangeDownVelCoef",.7},{"trigFallToJumpVel",35},{"wallNormalCutoff",.6427876063037709}};return p;}
Triangle tri(std::array<double,9> points,int layer=-1){Triangle t;t.p=points;t.layer=layer;return t;}
}
void runContactTests(){
 auto p=parameters();
 State pose;pose.pitch=.3;pose.heading=.7;pose.roll=.2;auto axes=bodyAxes(pose);
 assert(near(axes.front[1],std::sin(.3)));
 assert(near(axes.front[0],std::sin(.7)*std::cos(.3)));
 World floor({tri({-10,0,-10, -10,0,10, 10,0,-10}),tri({10,0,-10, -10,0,10, 10,0,10})});
 auto hit=floor.raycastRoad({0,2,0},{0,-1,0},3);assert(hit&&near(hit->distance,2)&&near(hit->normal[1],1));
 assert(!floor.raycastRoad({0,-2,0},{0,1,0},3));
 State state;state.height=-.1;state.verticalVelocity=-10;auto contact=floor.prepare(state,p,.01);
 assert(contact.grounded&&contact.groundContact&&contact.groundContact->count==4);
 assert(near(contact.height,0)&&near(contact.verticalVelocity,-7));
 for(double travel:contact.groundContact->travel)assert(near(travel,0));
 for(double delta:contact.groundContact->deltaTravel)assert(near(delta,-.2));
 auto surface=floor.sample(contact);assert(surface.nativeContact&&near(surface.slopeX,0));
 Triangle assist=tri({-10,1,-10, -10,1,10, 10,1,-10},13);assist.assist=true;
 World assisted({assist});assert(!assisted.raycastRoad({0,2,0},{0,-1,0},3));assisted.smartAssist=true;
 assert(assisted.raycastRoad({0,2,0},{0,-1,0},3));
 assist.inferred=true;World inferred({assist},true);assert(!inferred.raycastRoad({0,2,0},{0,-1,0},3));
 World ramp({tri({-10,-5,-10, -10,-5,10, 10,5,-10},13)});
 auto slope=ramp.sample(State{});assert(near(slope.slopeX,.5)&&near(slope.height,0));
 auto rampHit=ramp.raycastRoad({0,2,0},{0,-1,0},3);assert(rampHit&&near(rampHit->distance,2));
 auto landing=state;landing.grounded=false;auto landed=floor.prepare(landing,p,.01);
 assert(landed.landings==1&&landed.grounded&&!landed.groundContact->pendingLanding);
 World wall({tri({-10,-10,2, 10,-10,2, -10,10,2},14),tri({10,-10,2, 10,10,2, -10,10,2},14)});
 // These native faces point +Z, so only a ray from their front can hit.
 assert(!wall.raycast({0,0,0},{0,0,1},3,1u<<14));
 assert(wall.raycast({0,0,3},{0,0,-1},3,1u<<14));
 int rays=0;State touching;touching.velocity.z=10;
 auto stopped=resolveWallContact(touching,p,[&](V3,V3 direction,double,std::uint32_t)->std::optional<Hit>{++rays;if(direction[2]>.99)return Hit{{0,1,1},{0,0,-1},1,14};return {};},{0,1,0},false,bodyAxes(touching),true);
 assert(rays==8&&near(stopped.position.z,-1)&&near(stopped.velocity.z,0));
 World ceiling({tri({-10,2,-10, 10,2,-10, -10,2,10},13)});
 State below;below.verticalVelocity=10;State next=below;auto constrained=ceiling.constrain(below,next,0,.3,p,false,true);
 assert(near(constrained.height,1-1e-6,1e-8));
 State airborne;airborne.height=2;airborne.verticalVelocity=1;State advanced=airborne;advanced.position.x=1;
 auto moved=floor.constrain(airborne,advanced,0,.1,p,false,true);
 assert(near(moved.height,2.1)); // Receding support must never snap down.
 // A nearest-hit tie retains source insertion order, including layer identity.
 auto tieA=tri({-10,0,-10,-10,0,10,10,0,-10},13),tieB=tieA;tieB.layer=14;
 World tied({tieA,tieB});auto tie=tied.raycast({0,1,0},{0,-1,0},2,(1u<<13)|(1u<<14));assert(tie&&tie->layer==13);
 // IgnoreWall marks the first hit's layer -1 but preserves its depenetration.
 State ignored;ignored.velocity.z=10;
 auto ignoredState=resolveWallContact(ignored,p,[](V3,V3 direction,double,std::uint32_t)->std::optional<Hit>{if(direction[2]>.99)return Hit{{0,1,1},{0,0,-1},1,14};return {};},{0,1,2},false,bodyAxes(ignored),false);
 assert(near(ignoredState.position.z,-1)&&near(ignoredState.velocity.z,10));
 // Distinct normals use a raw average, rather than a normalized bisector.
 int index=0;auto clustered=resolveWallContact(ignored,p,[&](V3,V3,double,std::uint32_t)->std::optional<Hit>{const int ray=index++;if(ray==0)return Hit{{0,1,0},{0,0,-1},1,14};if(ray==1)return Hit{{0,1,0},{-1,0,0},1,14};return {};},{0,0,0},false,bodyAxes(ignored),true);
 assert(near(clustered.position.x,-.5)&&near(clustered.position.z,-.5));
 std::cout<<"contact tests passed\n";
}

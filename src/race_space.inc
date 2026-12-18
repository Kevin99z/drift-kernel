// Open course progress is independent of the corridor supplied to the policy.
const Arm* Bay::findArm(const std::string& id) const {
 for(const auto& arm:route_.arms) if(arm.id==id) return &arm;
 return nullptr;
}
static bool sameFork(const std::string& a,const std::string& b) {
 return !a.empty() && !b.empty() && a.substr(0,a.find('/'))==b.substr(0,b.find('/'));
}
Projection Bay::graphProject(V3 pos,double yaw,double lo,double hi,const Projection* prior,
                            double moved,const std::string& arm) const {
 double best=std::numeric_limits<double>::infinity();
 Projection out{};
 for(const auto& a:route_.arcs) {
  if(a.end<lo-90 || a.start>hi+90 || (!arm.empty() && a.branch!=arm)) continue;
  auto& q=a.a.center; auto& v=a.b.center;
  const double dx=v[0]-q[0],dy=v[1]-q[1],dz=v[2]-q[2];
  const double t=std::clamp(((pos[0]-q[0])*dx+(pos[1]-q[1])*dy*2+(pos[2]-q[2])*dz)/(dx*dx+dy*dy*2+dz*dz),0.,1.);
  const double x=pos[0]-(q[0]+dx*t), y=pos[1]-(q[1]+dy*t), z=pos[2]-(q[2]+dz*t);
  const double s=a.start+(a.end-a.start)*t,h=a.heading+wrap(a.nextHeading-a.heading)*t;
  const double excess=prior?std::max(0.,std::abs(s-prior->s)-(8+2*moved)):0.;
  const bool switched=prior && prior->branch!=a.branch && sameFork(prior->branch,a.branch);
  const double cost=x*x+2*y*y+z*z+.09*excess*excess+(switched?16:0)+4*(1-std::abs(std::cos(yaw-h)))+(a.preferred?0:.001);
  if(cost>=best) continue;
  best=cost;
  out={s,h,x*std::cos(h)-z*std::sin(h),q[1]+dy*t,segment(s),a.branch};
 }
 if(!std::isfinite(best)) throw std::runtime_error("No open projection");
 return out;
}
bool Bay::corridor(double s,const std::string& branch) const {
 for(const auto& arm:route_.arms) {
  if(arm.id=="334/0" && branch==arm.id && s>=arm.start && s<=arm.end) return true;
  if(arm.id=="450/1" && (branch==arm.id || (branch.empty() && s>=arm.end)) && s>=arm.start && s<=arm.end+65) return true;
 }
 return false;
}
Bay::Sample Bay::bounded(double s,const std::string& arm,const World* world) const {
 auto p=sample(s,arm);
 if(!world || !corridor(s,arm)) return p;
 const auto ref=sample(std::round(s),arm);
 auto adjust=[&](V3& edge, const V3& old,double side){
  const auto& a=ref.section.center;
  const double u=std::cos(ref.heading),v=-std::sin(ref.heading);
  const double width=side*((old[0]-a[0])*u+(old[2]-a[2])*v);
  if(width<1) return;
  const auto hit=world->raycast({{a[0],a[1]+1.2,a[2]}},{{side*u,0,side*v}},width,1u<<14);
  if(!hit || hit->distance<1) return;
  const auto& c=p.section.center;
  const double rx=std::cos(p.heading),rz=-std::sin(p.heading);
  const double w=(edge[0]-c[0])*rx+(edge[2]-c[2])*rz;
  const double shift=side*std::min(side*w,hit->distance)-w;
  edge[0]+=shift*rx; edge[2]+=shift*rz;
 };
 adjust(p.section.left,ref.section.left,-1);
 adjust(p.section.right,ref.section.right,1);
 return p;
}
void Bay::updateOpen(Race& r,const World& world) const {
 const auto point=position(r.car.physics);
 const double yaw=r.car.physics.heading;
 const auto prev=r.projection;
 const auto prior=r.lastPoint?r.preview:prev;
 const auto raw=project(r,prev.section);
 r.projection=raw;
 auto next=raw;
 const double moved=r.lastPoint?std::hypot(point[0]-(*r.lastPoint)[0],point[1]-(*r.lastPoint)[1],point[2]-(*r.lastPoint)[2]):0;
 auto across=[&](const Sample& q,const V3& p) {
  return (p[0]-q.section.center[0])*std::cos(q.heading)-(p[2]-q.section.center[2])*std::sin(q.heading);
 };
 auto covers=[&](const Projection& a) {
  if(std::abs(point[1]-a.height)>4) return false;
  const auto q=bounded(a.s,a.branch,&world);
  const double x=across(q,point);
  if(x<across(q,q.section.left) || x>across(q,q.section.right)) return false;
  return std::abs((point[0]-q.section.center[0])*std::sin(q.heading)+(point[2]-q.section.center[2])*std::cos(q.heading))<=8;
 };
 if(!raw.branch.empty() && raw.branch!=prior.branch) for(const auto& a:route_.arms) {
  if(!a.hint || a.id==raw.branch || !sameFork(a.id,raw.branch)) continue;
  const auto target=graphProject(point,yaw,a.start,a.end,&prior,0,a.id);
  if(covers(target)) next=target;
  else if(prior.branch==a.id && std::abs(target.s-prior.s)>8 && covers(prior)){
   next=prior; next.lateral=across(sample(prior.s,a.id),point);
  }
 }
 if(r.lastPoint && next.branch=="334/0" && prior.branch==next.branch) {
  const auto& a=*findArm(next.branch);
  const double limit=(2*moved+1)*(a.end-a.start)/a.length;
  if(std::abs(next.s-prior.s)>limit) {
   const double s=prior.s+std::copysign(limit,next.s-prior.s);
   const auto q=sample(s,a.id);
   next={s,q.heading,across(q,point),q.section.center[1],segment(s),a.id};
  }
 }
 r.preview=next;
 if(raw.branch!=prev.branch) {
  r.handoff.reset();
  if(r.lastPoint && sameFork(raw.branch,prev.branch)) {
   const auto& a=*findArm(raw.branch);
   const double margin=std::min(raw.s-a.start,a.end-raw.s);
   if(margin>1e-6) {
    const auto old=graphProject(*r.lastPoint,yaw,a.start,a.end,&raw,moved,a.id);
    const double step=std::clamp(raw.s-old.s,-2*moved-1,2*moved+1);
    r.handoff=Race::Handoff{raw.s,a.start,a.end,std::clamp(r.continuousS+step-raw.s,-.45*margin,.45*margin)};
   }
  }
 }
 r.continuousS=raw.s;
 if(r.handoff) {
  const auto& h=*r.handoff;
  r.continuousS+=std::max(0.,std::min((raw.s-h.start)/(h.at-h.start),(h.end-raw.s)/(h.end-h.at)))*h.offset;
 }
 r.lastPoint=point;
 r.progress=r.finished?total():std::clamp(r.continuousS-route_.origin,-90.,total());
 const int window=static_cast<int>(std::max(0.,r.continuousS)/400);
 if(window!=r.window){r.window=window;r.windowStart=r.elapsed;}
}

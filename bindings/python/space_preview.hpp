// Included inside race_module.cpp's anonymous namespace.
class SpacePreview {
public:
 explicit SpacePreview(const py::dict& data, const web::ProfileValues& profile)
  : length_(field(data, "length")), hints_(boolean(get(data, "hints"))) {
  main_.roads = readRoads(get(data, "roads"));
  main_.supports = readSupports(get(data, "supports"));
  for (const auto value : array(get(data, "route"))) mainSections_.push_back(readSection(value));
  for (const auto value : array(get(data, "stations"))) stations_.push_back(number(value));
  for (const auto value : array(get(data, "headings"))) headings_.push_back(number(value));
  if (headings_.empty() || mainSections_.size() != headings_.size() + 1 ||
      stations_.size() != mainSections_.size() || stations_.back() != length_ ||
      main_.roads.size() != static_cast<std::size_t>(roundBin(length_) + 1) ||
      main_.supports.size() != static_cast<std::size_t>(std::floor(length_ / 3) + 1))
   throw py::value_error("Invalid Space preview reference route");
  for (const auto value : array(get(data, "arms"))) {
   const auto row = object(value);
   auto& arm = arms_[string(get(row, "id"))];
   arm.roadFirst = int(field(row, "roadFirst"));
   arm.supportFirst = int(field(row, "supportFirst"));
   arm.roads = readRoads(get(row, "roads"));
   arm.supports = readSupports(get(row, "supports"));
   for (const auto s : array(get(row, "segments"))) {
    const auto seg = array(s);
    arm.segments.push_back({number(seg[0]), number(seg[1]), number(seg[2]), number(seg[3]),
                            readSection(seg[4]), readSection(seg[5])});
   }
   if (arm.segments.empty()) throw py::value_error("Empty Space preview arm");
  }
  for (const auto value : array(get(data, "forks"))) {
   const auto row = array(value);
   auto hint = string(row[2]);
   const double start = number(row[0]), end = number(row[1]);
   forks_.push_back({start, end, std::move(hint), int(number(row[3]))});
  }
  for (const auto value : array(get(data, "corridor"))) {
   const auto row = array(value), distances = array(row[2]);
   auto& walls = branch(string(row[0])).walls[int(number(row[1]))];
   for (int i = 0; i < 2; ++i) if (!distances[i].is_none()) walls[i] = number(distances[i]);
  }
  for (const auto value : array(get(data, "mechanisms"))) {
   const auto row = array(value), axes = array(row[5]);
   const auto id = string(row[0]);
   const auto found = std::find_if(profile.mechanisms.begin(), profile.mechanisms.end(),
                                   [&](const auto& m) { return m.id == id; });
   if (found == profile.mechanisms.end()) throw py::value_error("Unknown Space preview mechanism: " + id);
   mechanisms_.push_back({std::size_t(found - profile.mechanisms.begin()), boolean(row[1]),
                           vec(row[2]), vec(row[3]), vec(row[4]),
                           {vec(axes[0]), vec(axes[1]), vec(axes[2])}});
  }
  for (auto item : object(get(data, "sites"))) {
   auto& sites = branch(string(item.first)).sites;
   for (const auto value : array(item.second)) {
    const auto row = array(value);
    const auto index = std::size_t(number(row[0]));
    if (index >= mechanisms_.size()) throw py::value_error("Invalid Space preview mechanism index");
    sites.push_back({index, number(row[1]), number(row[2])});
   }
  }
  const auto finish = object(get(data, "finish"));
  const auto forward = array(get(finish, "forward"));
  finishForward_ = {number(forward[0]), number(forward[1])};
  finishCenter_ = vec(get(finish, "center"));
  finishRoad_ = readRoad(get(finish, "road"));
  finishSupportWidth_ = field(finish, "supportWidth");
  layouts_.resize(main_.roads.size());
 }

 void fill(const web::Race& race, const World& world, float* out) {
  std::fill_n(out, 344, 0.f);
  if (race.finished) return;
  const auto& state = race.car.physics;
  const Pose pose{state.position.x, state.trackHeight + state.height, state.position.z,
                  std::sin(state.heading), std::cos(state.heading)};
  routePreview(race, world, pose, out);
  roadPreview(race, world, pose, out + 100);
 }

private:
 struct Pose { double x, y, z, sin, cos; };
 struct Road {
  std::optional<std::array<V3, 2>> strip;
  std::array<double, 2> kind{};
  std::array<Vec2, 2> edge{};
  double height = 0;
 };
 struct Support { V3 point; double width, coverage; };
 struct Sample { web::Section section; double heading; };
 struct Segment { double start, end, heading, nextHeading; web::Section a, b; };
 struct Mechanism {
  std::size_t trigger;
  bool spring;
  V3 center, velocity, halfSize;
  std::array<V3, 3> axes;
 };
 struct Site { std::size_t mechanism; double s, along; };
 struct Branch {
  std::vector<Segment> segments;
  std::vector<Road> roads;
  std::vector<std::optional<Support>> supports;
  std::vector<Site> sites;
  std::unordered_map<int, std::array<std::optional<double>, 2>> walls;
  int roadFirst = 0, supportFirst = 0;
 };
 struct Fork { double start, end; std::string hint; int split; };

 using Grid = std::array<const Road*, 121>;
 using Layout = std::array<int, 31>;

 static constexpr std::uint32_t wallMask = 1u << 14;
 static constexpr double pi = 3.14159265358979323846;
 static constexpr double landing = 6605.34;

 double length_;
 bool hints_;
 Branch main_;
 std::unordered_map<std::string, Branch> arms_;
 std::vector<Fork> forks_;
 std::vector<web::Section> mainSections_;
 std::vector<double> stations_, headings_;
 std::vector<Mechanism> mechanisms_;
 Vec2 finishForward_;
 V3 finishCenter_;
 Road finishRoad_;
 double finishSupportWidth_;
 std::vector<std::optional<Layout>> layouts_;

 static int roundBin(double s) {
  const double integral = std::floor(s);
  return int(integral) + (s - integral >= .5);
 }

 static web::Section readSection(py::handle value) {
  const auto row = array(value);
  return {vec(row[0]), vec(row[1]), vec(row[2])};
 }

 static Road readRoad(py::handle value) {
  Road out;
  if (value.is_none()) return out;
  const auto row = array(value);
  if (!row[0].is_none()) {
   const auto strip = array(row[0]);
   out.strip = std::array<V3, 2>{
    V3{{number(strip[0]), number(strip[1]), number(strip[2])}},
    V3{{number(strip[3]), number(strip[4]), number(strip[5])}}};
   out.height = number(strip[6]);
  }
  for (int i = 0; i < 2; ++i) {
   if (row[i + 1].is_none()) continue;
   const auto edge = array(row[i + 1]);
   out.kind[i] = number(edge[0]);
   if (out.kind[i] == .5 && out.strip) {
    const auto& p = (*out.strip)[i];
    out.edge[i] = {p[0], p[2]};
   } else {
    out.edge[i] = {number(edge[1]), number(edge[2])};
   }
  }
  return out;
 }

 static std::vector<Road> readRoads(py::handle value) {
  std::vector<Road> result;
  const auto rows = array(value);
  result.reserve(rows.size());
  for (const auto row : rows) result.push_back(readRoad(row));
  return result;
 }

 static std::vector<std::optional<Support>> readSupports(py::handle value) {
  std::vector<std::optional<Support>> result;
  const auto rows = array(value);
  result.reserve(rows.size());
  for (const auto value : rows) {
   if (value.is_none()) {
    result.emplace_back();
   } else {
    const auto row = array(value);
    result.push_back(Support{{number(row[0]), number(row[1]), number(row[2])},
                             number(row[3]), number(row[4])});
   }
  }
  return result;
 }

 Branch& branch(const std::string& id) { return id.empty() ? main_ : arms_.at(id); }
 const Branch& branch(const std::string& id) const { return id.empty() ? main_ : arms_.at(id); }

 const std::string& lookahead(double s, const std::string& id, double range, double origin) const {
  if (hints_ && id.empty())
   for (const auto& f : forks_)
    if (!f.hint.empty() && origin < f.start && s <= f.end && s + range >= f.start) return f.hint;
  return id;
 }

 const Branch& activeBranch(double s, const std::string& id) const {
  const auto& selected = branch(id);
  if (selected.segments.empty() || s < selected.segments.front().start ||
      s > selected.segments.back().end) return main_;
  return selected;
 }

 static V3 blend(const V3& a, const V3& b, double t) {
  return {{a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t}};
 }

 static web::Section blend(const web::Section& a, const web::Section& b, double t) {
  return {blend(a.center, b.center, t), blend(a.left, b.left, t), blend(a.right, b.right, t)};
 }

 Sample sample(double s, const Branch& active) const {
  if (!active.segments.empty()) {
   const auto& seg = *std::lower_bound(active.segments.begin(), active.segments.end(), s,
                                        [](const auto& a, double b) { return a.end < b; });
   const double t = (s - seg.start) / (seg.end - seg.start);
   const double turn = seg.nextHeading - seg.heading;
   return {blend(seg.a, seg.b, t), seg.heading + std::atan2(std::sin(turn), std::cos(turn)) * t};
  }
  s = std::clamp(s, 0., length_);
  const auto i = std::min(std::size_t(std::upper_bound(stations_.begin(), stations_.end(), s) -
                                     stations_.begin() - 1), headings_.size() - 1);
  const double t = (s - stations_[i]) / (stations_[i + 1] - stations_[i]);
  const double turn = i + 1 < headings_.size() ? headings_[i + 1] - headings_[i] : 0;
  const double wrapped = std::fmod(std::fmod(turn, 2 * pi) + 3 * pi, 2 * pi) - pi;
  return {blend(mainSections_[i], mainSections_[i + 1], t), headings_[i] + wrapped * t};
 }

 bool usesCorridor(double s, const std::string& id) const {
  if (!hints_) return false;
  for (const auto& f : forks_) {
   if (f.split == 334 && id == f.hint && s >= f.start && s <= f.end) return true;
   if (f.split == 450 && (id == f.hint || (id.empty() && s >= f.end)) &&
       s >= f.start && s <= f.end + 65) return true;
  }
  return false;
 }

 Support finishSupport(double s) const {
  const double d = s - length_;
  return {{{finishCenter_[0] + d * finishForward_.x, finishCenter_[1],
            finishCenter_[2] + d * finishForward_.z}}, finishSupportWidth_, 1};
 }

 std::optional<Support> support(double s, const std::string& id, const World& world) const {
  const auto& active = activeBranch(s, id);
  const int grid = roundBin(s / 3);
  if (3 * grid == s && grid >= active.supportFirst &&
      std::size_t(grid - active.supportFirst) < active.supports.size())
   return active.supports[grid - active.supportFirst];

  auto q = sample(s, active);
  const std::string noBranch;
  const auto& activeId = &active == &main_ ? noBranch : id;
  const auto walls = active.walls.find(roundBin(s));
  if (walls != active.walls.end() && usesCorridor(s, activeId)) {
   const double rx = std::cos(q.heading), rz = -std::sin(q.heading);
   for (int i = 0; i < 2; ++i) {
    if (!walls->second[i]) continue;
    auto& edge = i == 0 ? q.section.left : q.section.right;
    const double side = i == 0 ? -1 : 1;
    const double width = (edge[0] - q.section.center[0]) * rx + (edge[2] - q.section.center[2]) * rz;
    const double shift = side * std::min(side * width, *walls->second[i]) - width;
    edge[0] += shift * rx;
    edge[2] += shift * rz;
   }
  }

  const auto& center = q.section.center;
  constexpr std::array<double, 5> probes{-.8, -.4, 0, .4, .8};
  std::array<std::optional<Hit>, 5> hits;
  int bestStart = 0, bestLength = 0, run = 0;
  for (int i = 0; i < 5; ++i) {
   const auto& edge = probes[i] < 0 ? q.section.left : q.section.right;
   const auto point = blend(center, edge, std::abs(probes[i]));
   auto hit = world.raycastRoad({{point[0], center[1] + 6, point[2]}}, {{0, -1, 0}}, 16);
   if (hit && std::abs(hit->point[1] - center[1]) <= 4) {
    hits[i] = hit;
    run = i > 0 && hits[i - 1] && std::abs(hit->point[1] - hits[i - 1]->point[1]) <= 4 ? run + 1 : 1;
   } else {
    run = 0;
   }
   if (run > bestLength) {
    bestStart = i + 1 - run;
    bestLength = run;
   }
  }
  if (!bestLength) return std::nullopt;
  const auto& a = hits[bestStart]->point;
  const auto& b = hits[bestStart + bestLength - 1]->point;
  return Support{hits[bestStart + (bestLength - 1) / 2]->point,
                 std::hypot(a[0] - b[0], a[2] - b[2]), bestLength / 5.};
 }

 static double extent(const Mechanism& m, const V3& axis) {
  return std::abs(core::dot(m.axes[0], axis)) * m.halfSize[0] +
         std::abs(core::dot(m.axes[1], axis)) * m.halfSize[1] +
         std::abs(core::dot(m.axes[2], axis)) * m.halfSize[2];
 }

 static void relativeXZ(const Pose& pose, const V3& p, double scale, float* out) {
  const double dx = p[0] - pose.x, dz = p[2] - pose.z;
  out[0] = (dx * pose.cos - dz * pose.sin) / scale;
  out[1] = (dx * pose.sin + dz * pose.cos) / scale;
 }

 void routePreview(const web::Race& race, const World& world, const Pose& pose, float* out) const {
  const auto& p = race.preview;
  const auto& state = race.car.physics;
  if (std::cos(state.heading - p.heading) <= 0 ||
      state.velocity.x * std::sin(p.heading) + state.velocity.z * std::cos(p.heading) < -2 ||
      std::abs(pose.y - p.height) > 35) return;

  const auto& upcoming = lookahead(p.s, p.branch, 165, p.s);
  const double horizon = hints_ && upcoming == "205/1" ? 240 : 165;
  const auto& sites = branch(upcoming).sites;
  const V3 right{{pose.cos, 0, -pose.sin}}, forward{{pose.sin, 0, pose.cos}};
  int pads = 0, springs = 0;
  for (const auto& site : sites) {
   const auto& m = mechanisms_[site.mechanism];
   const double d = site.s - p.s;
   if (d > horizon) break;
   if (d < -site.along || (m.spring && d > 165)) continue;
   const auto& occupied = race.car.mechanismTriggers;
   if (std::find(occupied.begin(), occupied.end(), m.trigger) != occupied.end()) continue;
   int i;
   if (m.spring) {
    if (springs == 2) continue;
    i = 48 + 12 * springs++;
   } else {
    if (pads == 4) continue;
    i = 12 * pads++;
   }
   out[i] = 1;
   out[i + 1] = d / 165;
   relativeXZ(pose, m.center, 165, out + i + 2);
   out[i + 4] = (m.center[1] - pose.y) / 35;
   out[i + 5] = extent(m, right) / 12;
   out[i + 6] = extent(m, forward) / 12;
   out[i + 7] = extent(m, {{0, 1, 0}}) / 12;
   out[i + 8] = core::dot(m.velocity, right) / 100;
   out[i + 9] = core::dot(m.velocity, forward) / 100;
   out[i + 10] = m.velocity[1] / 100;
   out[i + 11] = site.along / 12;
  }

  constexpr std::array<double, 4> offsets{24, 48, 84, 132};
  std::array<double, 4> targets{p.s + 24, p.s + 48, p.s + 84, p.s + 132};
  const bool finishPreview = hints_ && p.s < length_ && targets.back() >= length_;
  if (hints_ && targets.back() < length_ && (p.branch.empty() || p.branch == "450/1") &&
      p.s < landing - 12 && landing - p.s <= 150) {
   for (const auto& f : forks_) if (f.split == 450 && p.s >= f.start - 80) {
    auto i = std::min_element(targets.begin(), targets.end(), [](double a, double b) {
     return std::abs(a - landing) < std::abs(b - landing);
    });
    *i = landing;
    break;
   }
  }
  for (int i = 0; i < 4; ++i) {
   const double target = targets[i], rounded = 3. * roundBin(target / 3);
   const double next = i < 3 ? targets[i + 1] : length_;
   const bool exact = finishPreview && (target != p.s + offsets[i] || rounded <= p.s || rounded >= next);
   const bool past = target > length_;
   const double s = past || exact || rounded >= length_ ? target : rounded;
   if (s <= p.s) continue;
   const auto patch = past ? std::optional<Support>(finishSupport(s)) :
                            support(s, lookahead(s, p.branch, 0, p.s), world);
   if (!patch) continue;
   auto* slot = out + 72 + 7 * i;
   slot[0] = 1;
   slot[1] = (s - p.s) / 165;
   relativeXZ(pose, patch->point, 165, slot + 2);
   slot[4] = (patch->point[1] - pose.y) / 35;
   slot[5] = patch->width / 40;
   slot[6] = patch->coverage;
  }
 }

 const Road& roadAt(double s, const std::string& id) const {
  const auto& selected = branch(id);
  const int bin = std::clamp(roundBin(s), 0, roundBin(length_));
  if (bin >= selected.roadFirst && std::size_t(bin - selected.roadFirst) < selected.roads.size())
   return selected.roads[bin - selected.roadFirst];
  return main_.roads[bin];
 }

 Road finishRoad(double s) const {
  Road road = finishRoad_;
  const double delta = s - length_;
  const double dx = delta * finishForward_.x, dz = delta * finishForward_.z;
  for (int i = 0; i < 2; ++i) {
   if (road.strip) {
    (*road.strip)[i][0] += dx;
    (*road.strip)[i][2] += dz;
   }
   road.edge[i].x += dx;
   road.edge[i].z += dz;
  }
  return road;
 }

 static double squaredError(const V3& p, const V3& a, const V3& b, double t) {
  const double x = p[0] - (a[0] * (1 - t) + b[0] * t);
  const double y = p[1] - (a[1] * (1 - t) + b[1] * t);
  const double z = p[2] - (a[2] * (1 - t) + b[2] * t);
  return x * x + y * y + z * z;
 }

 struct Split { int a, b, k; double gain; };

 static Layout select(const Grid& grid) {
  // All intervals considered by the greedy split are sub-intervals of an
  // eight-step anchor interval. Reuse the same interpolation costs.
  std::array<std::array<double, 9>, 121> costs{};
  const auto split = [&costs](int a, int b) {
   Split best{a, b, -1, -INFINITY};
   for (int j = a + 1; j < b; ++j) {
    const double gain = costs[a][b - a] - costs[a][j - a] - costs[j][b - j] +
                        1e-6 * std::min(j - a, b - j);
    if (gain > best.gain) best = {a, b, j, gain};
   }
   return best;
  };
  std::array<Split, 30> candidates;
  Layout layout{};
  for (int a = 0; a < 120; ++a) {
   const int end = (a / 8 + 1) * 8;
   for (int b = a + 2; b <= end; ++b) {
    const auto& start = grid[a]->strip;
    const auto& finish = grid[b]->strip;
    for (int j = a + 1; j < b; ++j) {
     const auto& p = grid[j]->strip;
     if (!start || !finish) {
      if (p) costs[a][b - a] += 25;
     } else if (!p) {
      costs[a][b - a] += 25;
     } else {
      const double t = double(j - a) / (b - a);
      costs[a][b - a] += std::min(25., std::sqrt(std::max(
       squaredError((*p)[0], (*start)[0], (*finish)[0], t),
       squaredError((*p)[1], (*start)[1], (*finish)[1], t))));
     }
    }
   }
  }
  for (int n = 0; n < 15; ++n) candidates[n] = split(n * 8, (n + 1) * 8);
  for (int n = 0; n < 16; ++n) layout[n] = n * 8;
  for (int n = 0; n < 15; ++n) {
   const auto end = candidates.begin() + 15 + n;
   const auto it = std::max_element(candidates.begin(), end,
                                    [](const auto& a, const auto& b) { return a.gain < b.gain; });
   const auto [a, b, k, gain] = *it;
   layout[16 + n] = k;
   std::move_backward(it + 1, end, end + 1);
   *it = split(a, k);
   *(it + 1) = split(k, b);
  }
  std::sort(layout.begin() + 16, layout.end());
  return layout;
 }

 void beams(const web::Race& race, const World& world, const Pose& pose, float* out) const {
  const auto& p = race.preview;
  const auto& state = race.car.physics;
  const double speed = std::hypot(state.velocity.x, state.velocity.z);
  const double horizon = std::min(64., speed * .9);
  if (horizon < 2) {
   std::fill_n(out, 12, -1.f);
   return;
  }
  const double yaw = std::atan2(state.velocity.x, state.velocity.z);
  const double base = state.grounded ? pose.y : p.height;
  constexpr std::array<int, 12> angles{-90, -45, -18, 0, 18, 45, 90, -45, -18, 0, 18, 45};
  for (int i = 0; i < 12; ++i) {
   const double h = yaw + angles[i] * pi / 180;
   const bool low = i >= 7;
   const double height = low ? .18 : .65;
   const double advance = std::max(0., std::cos(h - p.heading)) * horizon;
   const double at = p.s + advance;
   double rise = 0;
   if (low && advance > 1) {
    const auto& id = lookahead(at, p.branch, 0, p.s);
    rise = sample(at, activeBranch(at, id)).section.center[1] - p.height;
   }
   const double scale = std::hypot(horizon, rise);
   const V3 direction{{std::sin(h) * horizon / scale, rise / scale, std::cos(h) * horizon / scale}};
   auto hit = world.raycast({{pose.x, base + height, pose.z}}, direction, scale, wallMask);
   if (!hit && !low) hit = world.raycast({{pose.x, base + 1.2, pose.z}}, direction, scale, wallMask);
   if (!hit) continue;
   if (p.s + 64 >= length_ &&
       (hit->point[0] - finishCenter_[0]) * finishForward_.x +
       (hit->point[2] - finishCenter_[2]) * finishForward_.z > 0) continue;
   out[i] = 1 - hit->distance / scale;
  }
 }

 void roadPreview(const web::Race& race, const World& world, const Pose& pose, float* out) {
  const auto& p = race.preview;
  beams(race, world, pose, out);
  int i = 12;
  const int key = roundBin(p.s);
  const bool cacheable = p.s >= 0 && std::abs(p.s - key) < .4999999 && p.branch.empty() &&
   p.s + 241 < length_ && std::none_of(forks_.begin(), forks_.end(), [&](const auto& fork) {
    return p.s + 241 >= fork.start && p.s - 1 <= fork.end;
   });
  Grid grid;
  std::array<Road, 121> extension;
  if (cacheable) {
   for (int j = 0; j < 121; ++j) grid[j] = &main_.roads[key + 2 * j];
  } else {
   for (int j = 0; j < 121; ++j) {
    const double at = p.s + 2 * j;
    if (at > length_) {
     extension[j] = finishRoad(at);
     grid[j] = &extension[j];
    } else {
     grid[j] = &roadAt(at, lookahead(at, p.branch, 0, p.s));
    }
   }
  }
  Layout layout;
  if (cacheable) {
   if (!layouts_[key]) layouts_[key] = select(grid);
   layout = *layouts_[key];
  } else {
   layout = select(grid);
  }
  for (int n = 0; n < 31; ++n) {
   const int j = layout[n];
   const auto& road = *grid[j];
   if (n >= 16) out[i++] = j / 120.;
   out[i++] = road.strip ? (road.height - pose.y) / 60 : 0;
   for (int k = 0; k < 2; ++k) {
    if (road.kind[k] != 0) {
     out[i] = road.kind[k];
     relativeXZ(pose, {{road.edge[k].x, 0, road.edge[k].z}}, 240, out + i + 1);
    }
    i += 3;
   }
  }
 }
};

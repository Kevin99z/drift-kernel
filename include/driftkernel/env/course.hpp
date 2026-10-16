#pragma once
// Course geometry queries of python/drift_kernel/course.py on flat POD arrays (2D points stored x,z interleaved).
// Expression order follows the NumPy code so the double build reproduces its results exactly.
#include "driftkernel/env/pyexact.hpp"

DK_ENV_BEGIN
namespace driftkernel {
namespace env {

template <class R> struct CourseView {
 int n = 0;                       // centreline/ring points
 const R* center = nullptr;       // 2n
 const R* inner = nullptr;        // 2n
 const R* outer = nullptr;        // 2n
 const R* s = nullptr;            // n + 1 cumulative arclength
 const R* edges = nullptr;        // 2n centreline edges (roll(-1) - centre)
 const R* lengths = nullptr;      // n
 const R* innerEdges = nullptr;   // 2n ring edges
 const R* innerEdgeSq = nullptr;  // n
 const R* outerEdges = nullptr;
 const R* outerEdgeSq = nullptr;
 R length = 0, halfWidth = 0;
 int gateCount = 0;
 const R* gateS = nullptr;
 int cornerCount = 0;
 const R* cornerS = nullptr;
 const R* cornerTurn = nullptr;
};
template <class R> struct Projection { R s = 0, lateral = 0, distance = 0; int segment = 0; R heading = 0; };
template <class R> struct CoursePoint { R x = 0, z = 0, heading = 0; int segment = 0; };

template <class R> DK_HD inline R routeOffset(const CourseView<R>& c, R s, R target) {
 return pymod(s - target + c.length / 2, c.length) - c.length / 2;
}

// Course.sample: wrapped arclength -> polyline point and edge heading.
template <class R> DK_HD CoursePoint<R> sample(const CourseView<R>& c, R s) {
 const R distance = pymod(s, c.length);
 int lo = 0, hi = c.n + 1;  // searchsorted(side='right'): first index with s[i] > distance
 while (lo < hi) { const int mid = (lo + hi) / 2; if (c.s[mid] <= distance) lo = mid + 1; else hi = mid; }
 int index = lo - 1;
 if (index > c.n - 1) index = c.n - 1;  // distance == length only after a tiny negative wrap
 if (index < 0) index = 0;
 const R fraction = (distance - c.s[index]) / c.lengths[index];
 const R ex = c.edges[2*index], ez = c.edges[2*index+1];
 return {c.center[2*index] + fraction * ex, c.center[2*index+1] + fraction * ez, pyatan2(ex, ez), index};
}

// Course.project: nearest polyline point over all segments, or 24 either side of a hint (argmin keeps the first).
template <class R> DK_HD Projection<R> project(const CourseView<R>& c, R x, R z, int hint = -1) {
 const int count = hint < 0 ? c.n : 49;
 int best = -1; R bestSquared = 0, bestFraction = 0, bestRx = 0, bestRz = 0;
 for (int k = 0; k < count; k++) {
  int index = hint < 0 ? k : hint - 24 + k;
  index %= c.n; if (index < 0) index += c.n;
  const R ex = c.edges[2*index], ez = c.edges[2*index+1], length = c.lengths[index];
  const R dx = x - c.center[2*index], dz = z - c.center[2*index+1];
  const R fraction = npclip((dx * ex + dz * ez) / (length * length), R(0), R(1));
  const R rx = dx - fraction * ex, rz = dz - fraction * ez;
  const R squared = rx * rx + rz * rz;
  if (best < 0 || squared < bestSquared) { best = index; bestSquared = squared; bestFraction = fraction; bestRx = rx; bestRz = rz; }
 }
 const R tx = c.edges[2*best] / c.lengths[best], tz = c.edges[2*best+1] / c.lengths[best];
 const R lateral = bestRx * tz - bestRz * tx;
 const R s = pymod(c.s[best] + bestFraction * c.lengths[best], c.length);
 return {s, lateral, m::sqrt(bestSquared), best, pyatan2(tx, tz)};
}

template <class R> DK_HD R ringDistance(const R* ring, const R* edges, const R* edgeSq, int n, R x, R z) {
 R best = 0;
 for (int i = 0; i < n; i++) {
  const R dx = x - ring[2*i], dz = z - ring[2*i+1], ex = edges[2*i], ez = edges[2*i+1];
  const R fraction = npclip((dx * ex + dz * ez) / edgeSq[i], R(0), R(1));
  const R rx = dx - fraction * ex, rz = dz - fraction * ez;
  const R d = m::sqrt(rx * rx + rz * rz);
  if (i == 0 || d < best) best = d;
 }
 return best;
}
// Course.distance_to_edges: (inner, outer) wall-base distances.
template <class R> DK_HD void distanceToEdges(const CourseView<R>& c, R x, R z, R& inner, R& outer) {
 inner = ringDistance(c.inner, c.innerEdges, c.innerEdgeSq, c.n, x, z);
 outer = ringDistance(c.outer, c.outerEdges, c.outerEdgeSq, c.n, x, z);
}
template <class R> DK_HD bool insidePolygon(const R* poly, int n, R x, R z) {
 int crossings = 0;
 for (int i = 0; i < n; i++) {
  const int j = i + 1 == n ? 0 : i + 1;
  const R ax = poly[2*i], az = poly[2*i+1], bx = poly[2*j], bz = poly[2*j+1];
  if ((az > z) != (bz > z)) { const R hit = ax + ((z - az) * (bx - ax) / (bz - az)); if (hit > x) crossings++; }
 }
 return crossings % 2 != 0;
}
// Course.contains(x, z, margin=0)
template <class R> DK_HD bool contains(const CourseView<R>& c, R x, R z) {
 if (!m::isfinite(x) || !m::isfinite(z)) return false;
 if (!insidePolygon(c.outer, c.n, x, z) || insidePolygon(c.inner, c.n, x, z)) return false;
 R inner, outer; distanceToEdges(c, x, z, inner, outer);
 return pymin(inner, outer) > R(1e-9);
}
// Course.crosses_gate: forward crossing of one finite lane cross-section.
template <class R> DK_HD bool crossesGate(const CourseView<R>& c, R ox, R oz, R nx, R nz, int gate) {
 const CoursePoint<R> point = sample(c, c.gateS[gate]);
 const R tx = pysin(point.heading), tz = pycos(point.heading);
 if (!m::isfinite(ox) || !m::isfinite(oz) || !m::isfinite(nx) || !m::isfinite(nz)) return false;
 const R before = (ox - point.x) * tx + (oz - point.z) * tz, after = (nx - point.x) * tx + (nz - point.z) * tz;
 if (before >= R(-1e-9) || after < 0) return false;
 const R t = -before / (after - before);
 const R hx = ox + (nx - ox) * t, hz = oz + (nz - oz) * t;
 return m::abs((hx - point.x) * tz + (hz - point.z) * -tx) <= c.halfWidth * m::sqrt(R(2)) + R(1e-8) && contains(c, hx, hz);
}

}  // namespace env
}  // namespace driftkernel
DK_ENV_END

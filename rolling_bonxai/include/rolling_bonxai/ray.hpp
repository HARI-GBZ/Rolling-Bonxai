#pragma once

// Ray traversal in key space. Both walks include the origin voxel and exclude the end voxel, and every voxel they
// visit lies inside the axis-aligned box spanned by the two keys (the window coverage argument relies on that).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "rolling_bonxai/voxel_key.hpp"

namespace RollingBonxai
{

enum class RayMode : uint8_t
{
  Exact,        ///< Amanatides & Woo: every voxel the segment crosses (default)
  Approximate,  ///< integer Bresenham, as the original Bonxai OccupancyMap: faster, skips part of the crossed voxels
};

/// "exact" or "approximate"; anything else throws std::invalid_argument (a typo must not pick a mode silently).
inline RayMode rayModeFromName(const std::string& name)
{
  if (name == "exact") return RayMode::Exact;
  if (name == "approximate") return RayMode::Approximate;
  throw std::invalid_argument("ray_mode '" + name + "' is not supported; use 'exact' or 'approximate'");
}

/// Integer Bresenham from key `from` to key `to` (the original Bonxai RayIterator, with the error doubled by a
/// multiplication instead of a left shift of a possibly negative int).
template <class F>
inline void bresenhamRay(const Key& from, const Key& to, F&& visit)
{
  if (from == to) return;
  visit(from);
  Key error{0, 0, 0};
  Key c = from;
  Key delta = to - from;
  const Key step{delta.x < 0 ? -1 : 1, delta.y < 0 ? -1 : 1, delta.z < 0 ? -1 : 1};
  delta = {std::abs(delta.x), std::abs(delta.y), std::abs(delta.z)};
  const int32_t max = std::max({delta.x, delta.y, delta.z});
  for (int32_t i = 0; i < max - 1; ++i) {
    error = error + delta;
    if (2 * error.x >= max) { c.x += step.x; error.x -= max; }
    if (2 * error.y >= max) { c.y += step.y; error.y -= max; }
    if (2 * error.z >= max) { c.z += step.z; error.z -= max; }
    visit(c);
  }
}

/// Amanatides & Woo ("A Fast Voxel Traversal Algorithm for Ray Tracing", 1987) from the continuous point `origin`
/// (inside voxel `from`) to the CENTRE of voxel `to` (same walk as upstream Bonxai's ExactRayIterator).
/// Tracing to the centre makes the ray a function of the end key only, so all points that fall in one voxel share
/// one ray and the per-scan endpoint dedup does not change the result.
template <class F>
inline void exactRay(double ox, double oy, double oz, const Key& from, const Key& to, double res, F&& visit)
{
  if (from == to) return;
  visit(from);
  constexpr double kInf = std::numeric_limits<double>::infinity();
  int32_t c[3] = {from.x, from.y, from.z};
  const int32_t e[3] = {to.x, to.y, to.z};
  const double o[3] = {ox, oy, oz};
  int32_t step[3];
  double t_max[3], t_delta[3];
  for (int a = 0; a < 3; ++a) {
    const double delta = (e[a] + 0.5) * res - o[a];
    if (delta != 0.0) {
      const double inv = 1.0 / delta;
      step[a] = delta > 0.0 ? 1 : -1;
      t_max[a] = ((c[a] + (delta > 0.0 ? 1 : 0)) * res - o[a]) * inv;
      t_delta[a] = res * std::abs(inv);
    } else {
      step[a] = 0;
      t_max[a] = kInf;
      t_delta[a] = kInf;
    }
  }
  while (true) {
    int a = (t_max[0] < t_max[1]) ? (t_max[0] < t_max[2] ? 0 : 2) : (t_max[1] < t_max[2] ? 1 : 2);
    if (t_max[a] > 1.0) return;  // no boundary left before the end of the segment
    c[a] += step[a];
    t_max[a] += t_delta[a];
    if (c[0] == e[0] && c[1] == e[1] && c[2] == e[2]) return;  // the end voxel is excluded
    visit(Key{c[0], c[1], c[2]});
  }
}

}  // namespace RollingBonxai

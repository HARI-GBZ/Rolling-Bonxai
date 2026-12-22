// Property tests of the integer key space: ownership, rays, window movement and coverage.
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <random>
#include <set>
#include <tuple>
#include <vector>

#include "bonxai_map/occupancy_map.hpp"
#include "rolling_bonxai/ray.hpp"
#include "rolling_bonxai/voxel_key.hpp"
#include "rolling_bonxai/window.hpp"

using namespace RollingBonxai;

namespace
{
std::tuple<int, int, int> t(const Key& k) { return {k.x, k.y, k.z}; }
}  // namespace

TEST(Keys, FloorDivMatchesMathematicalFloor)
{
  for (int32_t b : {1, 2, 3, 7, 50, 64, 333}) {
    for (int32_t a = -2000; a <= 2000; ++a) {
      ASSERT_EQ(floorDiv(a, b), int32_t(std::floor(double(a) / b))) << a << " / " << b;
    }
  }
}

// Every voxel key belongs to exactly one chunk, and it lies inside that chunk's key box.
TEST(Keys, EveryVoxelHasExactlyOneOwner)
{
  size_t checked = 0;
  for (double res : {0.05, 0.1, 0.15, 0.3}) {
    for (double size : {2.5, 5.0, 4.95}) {
      ChunkGeometry g(res, size);
      for (int32_t v = -3 * g.dim() - 2; v <= 3 * g.dim() + 2; ++v) {
        const Key k{v, -v, v / 2};
        const ChunkCoord c = g.chunkOf(k);
        const Key o = g.chunkOrigin(c);
        ASSERT_TRUE(k.x >= o.x && k.x < o.x + g.dim() && k.y >= o.y && k.y < o.y + g.dim() && k.z >= o.z &&
                    k.z < o.z + g.dim());
        // and no neighbour box claims it
        int owners = 0;
        for (int dx = -1; dx <= 1; ++dx) {
          const Key n = g.chunkOrigin(ChunkCoord(c.x + dx, c.y, c.z));
          owners += (k.x >= n.x && k.x < n.x + g.dim());
        }
        ASSERT_EQ(owners, 1);
        ++checked;
      }
    }
  }
  std::cout << "[ info ] " << checked << " keys checked" << std::endl;
}

TEST(Keys, ChunkSizeIsRoundedToWholeVoxels)
{
  EXPECT_EQ(ChunkGeometry(0.1, 5.0).dim(), 50);
  EXPECT_EQ(ChunkGeometry(0.15, 5.0).dim(), 33);
  EXPECT_DOUBLE_EQ(ChunkGeometry(0.15, 5.0).chunkSizeMeters(), 33 * 0.15);
  EXPECT_THROW(ChunkGeometry(0.0, 5.0), std::invalid_argument);
  EXPECT_THROW(ChunkGeometry(0.1, 0.01), std::invalid_argument);
}

// The Bresenham walk is the one of the original Bonxai OccupancyMap (so the approximate mode equals plain Bonxai).
TEST(Rays, BresenhamEqualsOriginalBonxai)
{
  std::mt19937 rng(3);
  std::uniform_int_distribution<int> u(-60, 60);
  for (int i = 0; i < 20000; ++i) {
    const Key a{u(rng), u(rng), u(rng)}, b{u(rng), u(rng), u(rng)};
    std::vector<Key> mine, theirs;
    bresenhamRay(a, b, [&](const Key& k) { mine.push_back(k); });
    Bonxai::Occupancy::ComputeRay(a, b, theirs);
    ASSERT_EQ(mine.size(), theirs.size());
    for (size_t j = 0; j < mine.size(); ++j) ASSERT_EQ(t(mine[j]), t(theirs[j]));
  }
}

// Both walks: start at the origin voxel, never visit the end voxel, stay inside the box of the two keys, never
// repeat a voxel. The exact walk is 6-connected and contains every voxel the segment crosses (checked by sampling
// the segment densely, away from voxel faces where a sample cannot decide).
TEST(Rays, ExactWalkIsConservativeAndBounded)
{
  std::mt19937 rng(5);
  std::uniform_real_distribution<double> u(-6.0, 6.0);
  const double res = 0.1;
  ChunkGeometry g(res, 5.0);
  size_t rays = 0, samples = 0;
  for (int i = 0; i < 3000; ++i) {
    const Eigen::Vector3d o(u(rng), u(rng), u(rng)), p(u(rng), u(rng), u(rng));
    const Key ko = g.voxelOf(o.x(), o.y(), o.z()), ke = g.voxelOf(p.x(), p.y(), p.z());
    for (int mode = 0; mode < 2; ++mode) {
      std::vector<Key> walk;
      auto visit = [&](const Key& k) { walk.push_back(k); };
      if (mode == 0) {
        exactRay(o.x(), o.y(), o.z(), ko, ke, res, visit);
      } else {
        bresenhamRay(ko, ke, visit);
      }
      if (ko == ke) { ASSERT_TRUE(walk.empty()); continue; }
      ASSERT_FALSE(walk.empty());
      ASSERT_EQ(t(walk.front()), t(ko));
      std::set<std::tuple<int, int, int>> seen;
      for (size_t j = 0; j < walk.size(); ++j) {
        const Key& k = walk[j];
        ASSERT_FALSE(k == ke);
        ASSERT_TRUE(seen.insert(t(k)).second) << "voxel visited twice";
        ASSERT_GE(k.x, std::min(ko.x, ke.x)); ASSERT_LE(k.x, std::max(ko.x, ke.x));
        ASSERT_GE(k.y, std::min(ko.y, ke.y)); ASSERT_LE(k.y, std::max(ko.y, ke.y));
        ASSERT_GE(k.z, std::min(ko.z, ke.z)); ASSERT_LE(k.z, std::max(ko.z, ke.z));
        if (mode == 0 && j > 0) {
          const Key& q = walk[j - 1];
          ASSERT_EQ(std::abs(k.x - q.x) + std::abs(k.y - q.y) + std::abs(k.z - q.z), 1) << "exact walk must be 6-connected";
        }
      }
      if (mode == 1) continue;
      // the segment the exact walk follows ends at the centre of the end voxel
      const Eigen::Vector3d c((ke.x + 0.5) * res, (ke.y + 0.5) * res, (ke.z + 0.5) * res);
      const int n = 4000;
      for (int s = 0; s <= n; ++s) {
        const Eigen::Vector3d x = o + (c - o) * (double(s) / n);
        const Eigen::Vector3d f = x / res;
        const double frac = std::min({std::abs(f.x() - std::round(f.x())), std::abs(f.y() - std::round(f.y())),
                                      std::abs(f.z() - std::round(f.z()))});
        if (frac < 1e-6) continue;  // on a face: either side is right
        const Key k = g.voxelOf(x.x(), x.y(), x.z());
        if (k == ke) continue;
        ASSERT_TRUE(seen.count(t(k))) << "exact walk missed a crossed voxel";
        ++samples;
      }
      ++rays;
    }
  }
  std::cout << "[ info ] " << rays << " exact rays, " << samples << " segment samples all inside visited voxels" << std::endl;
}

// Window invariant: after every update, on each axis the sensor key is within `margin` voxels of the reference
// chunk; and the reference never moves while the sensor stays inside that band (no back-and-forth near faces).
TEST(Window, LagIsBoundedPerAxisOnRandomDrives)
{
  ChunkGeometry g(0.1, 5.0);
  WindowShape shape;
  Window w(g, shape, 0.2);
  const int32_t m = w.marginVoxels(), d = g.dim();
  ASSERT_EQ(m, 10);
  std::mt19937 rng(11);
  std::normal_distribution<double> step(0.0, 0.3);
  size_t samples = 0, moves = 0;
  for (int drive = 0; drive < 200; ++drive) {
    Eigen::Vector3d p(0, 0, 0);
    Eigen::Vector3d v(step(rng), step(rng), 0.2 * step(rng));
    for (int i = 0; i < 2000; ++i) {
      v += Eigen::Vector3d(step(rng), step(rng), step(rng)) * 0.05;
      p += v * 0.1;
      const Key s = g.voxelOf(p.x(), p.y(), p.z());
      const ChunkCoord before = w.reference();
      const bool inside_before = s.x >= before.x * d - m && s.x < (before.x + 1) * d + m && s.y >= before.y * d - m &&
                                 s.y < (before.y + 1) * d + m && s.z >= before.z * d - m && s.z < (before.z + 1) * d + m;
      const bool moved = w.update(s);
      moves += moved;
      if (inside_before && i > 0) {
        ASSERT_TRUE(before == w.reference()) << "moved while inside the hysteresis band";
      }
      const ChunkCoord r = w.reference();
      ASSERT_TRUE(s.x >= r.x * d - m && s.x < (r.x + 1) * d + m);
      ASSERT_TRUE(s.y >= r.y * d - m && s.y < (r.y + 1) * d + m);
      ASSERT_TRUE(s.z >= r.z * d - m && s.z < (r.z + 1) * d + m);
      ++samples;
    }
  }
  std::cout << "[ info ] " << samples << " positions, " << moves << " reference moves, lag always <= " << m
            << " voxels per axis" << std::endl;
}

// Coverage: when guaranteedRange() >= r, every endpoint within r of the sensor and every voxel of its ray (both
// walks) is inside the window. Checked for sensors on and near chunk faces, edges and corners.
TEST(Window, GuaranteedRangeCoversEveryRayVoxel)
{
  std::mt19937 rng(17);
  std::normal_distribution<double> gauss(0.0, 1.0);
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  size_t checked = 0;
  for (auto [res, size, radius, hyst] : {std::tuple{0.1, 5.0, 3, 0.2}, std::tuple{0.1, 5.0, 2, 0.0},
                                         std::tuple{0.2, 4.0, 2, 0.3}, std::tuple{0.05, 2.5, 4, 0.1}}) {
    ChunkGeometry g(res, size);
    WindowShape shape;
    shape.x_radius = shape.y_radius = shape.z_below = shape.z_above = radius;
    Window w(g, shape, hyst);
    const double r = w.guaranteedRange();
    ASSERT_GT(r, 0.0);
    Eigen::Vector3d p(0.01, 0.02, 0.03);
    for (int i = 0; i < 3000; ++i) {
      // wander, with frequent stops exactly on faces
      p += Eigen::Vector3d(gauss(rng), gauss(rng), gauss(rng)) * 0.4;
      if (i % 3 == 0) p.x() = std::round(p.x() / g.chunkSizeMeters()) * g.chunkSizeMeters();
      if (i % 5 == 0) p.z() = std::round(p.z() / g.chunkSizeMeters()) * g.chunkSizeMeters();
      w.update(g.voxelOf(p.x(), p.y(), p.z()));
      const Key ks = g.voxelOf(p.x(), p.y(), p.z());
      for (int k = 0; k < 40; ++k) {
        Eigen::Vector3d dir(gauss(rng), gauss(rng), gauss(rng));
        dir.normalize();
        const Eigen::Vector3d e = p + dir * (k == 0 ? r : r * u01(rng));
        const Key ke = g.voxelOf(e.x(), e.y(), e.z());
        ASSERT_TRUE(w.contains(g.chunkOf(ke))) << "endpoint outside the window";
        auto in = [&](const Key& v) { ASSERT_TRUE(w.contains(g.chunkOf(v))) << "ray voxel outside the window"; };
        exactRay(p.x(), p.y(), p.z(), ks, ke, res, in);
        bresenhamRay(ks, ke, in);
        ++checked;
      }
    }
  }
  std::cout << "[ info ] " << checked << " rays inside the window" << std::endl;
}

// The guarantee is tight enough to be useful and matches the documented reach rule up to two voxels.
TEST(Window, GuaranteedRangeFormula)
{
  ChunkGeometry g(0.1, 5.0);
  WindowShape shape;
  shape.x_radius = shape.y_radius = shape.z_below = shape.z_above = 2;
  EXPECT_NEAR(Window(g, shape, 0.2).guaranteedRange(), (2 * 50 - 10 - 1) * 0.1, 1e-12);  // 8.9 m < 9 m: warn
  shape.x_radius = shape.y_radius = shape.z_below = shape.z_above = 3;
  EXPECT_NEAR(Window(g, shape, 0.2).guaranteedRange(), (3 * 50 - 10 - 1) * 0.1, 1e-12);  // 13.9 m
  EXPECT_FALSE(Window(g, WindowShape{2, 2, 2, 2}, 0.2).coversRange(9.0));
  EXPECT_TRUE(Window(g, WindowShape{3, 3, 3, 3}, 0.2).coversRange(9.0));
}

// The old rule moved the reference only when every changed axis was deep enough. A slope that makes z cross a face
// while x advances must still move x on time.
TEST(Window, SlowAxisDoesNotHoldBackFastAxis)
{
  ChunkGeometry g(0.1, 5.0);
  Window w(g, WindowShape{}, 0.2);
  w.update(g.voxelOf(2.5, 2.5, 4.99));
  ASSERT_EQ(w.reference().x, 0);
  // x deep into chunk 1, z just across its face (inside the margin): x must move, z must not
  w.update(g.voxelOf(6.5, 2.5, 5.05));
  EXPECT_EQ(w.reference().x, 1);
  EXPECT_EQ(w.reference().z, 0);
}

TEST(Rays, RayModeNamesAreChecked)
{
  EXPECT_EQ(rayModeFromName("exact"), RayMode::Exact);
  EXPECT_EQ(rayModeFromName("approximate"), RayMode::Approximate);
  for (const char* typo : {"exakt", "Exact", "approx", ""}) {
    EXPECT_THROW(rayModeFromName(typo), std::invalid_argument) << typo;
  }
}

// Why the reach rule has "+ 1": mathematically floor(a) - floor(b) <= ceil(r / res) when a - b <= r / res, but a
// max-range endpoint is clipped in floating point (source + d * (max_range / |d|)), and with the source just below a
// voxel boundary it lands one voxel further. The rule keeps that voxel inside the window.
TEST(Window, ClippedEndpointCanNeedTheExtraVoxel)
{
  ChunkGeometry g(0.1, 5.0);
  const double range = 9.0;
  const int32_t need = int32_t(std::ceil(range / g.resolution()));
  std::mt19937 rng(1);
  std::uniform_real_distribution<double> u(-50.0, 50.0);
  int32_t worst = 0;
  for (int i = 0; i < 200000; ++i) {
    const double b = std::floor(u(rng) / g.resolution()) * g.resolution();
    const double s = std::nextafter(b, -1e300);                                    // just below a boundary
    const double d = 30.0;                                                         // a point beyond max range
    const double e = s + d * (range / std::sqrt(d * d));
    worst = std::max(worst, std::abs(g.voxelOf(e, 0, 0).x - g.voxelOf(s, 0, 0).x));
  }
  EXPECT_EQ(worst, need + 1);
}

#ifdef SHIPPED_PARAMS
// The configuration we ship must satisfy the reach rule (else the node warns at every start and drops rays).
TEST(Window, ShippedParametersCoverTheRange)
{
  std::ifstream in(SHIPPED_PARAMS);
  ASSERT_TRUE(in.good()) << SHIPPED_PARAMS;
  std::map<std::string, std::string> v;
  for (std::string line; std::getline(in, line);) {
    line = line.substr(0, line.find('#'));
    const auto colon = line.find(':');
    if (colon == std::string::npos) continue;
    std::string key = line.substr(0, colon), val = line.substr(colon + 1);
    key.erase(0, key.find_first_not_of(' '));
    std::istringstream(val) >> val;
    if (!val.empty()) v[key] = val;
  }
  for (const char* k : {"resolution", "max_range", "chunk_size", "hysteresis_ratio", "radius"}) {
    ASSERT_TRUE(v.count(k)) << k;
  }
  ChunkGeometry g(std::stod(v["resolution"]), std::stod(v["chunk_size"]));
  const int32_t r = std::stoi(v["radius"]);
  const Window w(g, WindowShape{r, r, r, r}, std::stod(v["hysteresis_ratio"]));
  EXPECT_TRUE(w.coversRange(std::stod(v["max_range"])))
      << "covers " << w.guaranteedRange() << " m, max_range " << v["max_range"] << " m";
}
#endif

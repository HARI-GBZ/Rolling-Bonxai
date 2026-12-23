// The rolling map against two references:
//  - a reference model written straight from the scan semantics (std::map, no chunks, no Bonxai), for both ray modes;
//  - the plain Bonxai OccupancyMap of this repository (approximate rays).
// With and without eviction (the evicted part is read back from the chunk files), plus order independence,
// determinism across I/O thread counts (map and file bytes), and the no-drop guarantee of the window.
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <new>
#include <random>
#include <set>
#include <sstream>
#include <thread>

#include "bonxai_map/occupancy_map.hpp"
#include "rolling_bonxai/rolling_occupancy_map.hpp"

using namespace RollingBonxai;
namespace fs = std::filesystem;
using Vec = Eigen::Vector3d;
using Cells = std::map<std::tuple<int, int, int>, int32_t>;

namespace
{

struct NullLogger : Logger
{
  void log_debug(const std::string&) override {}
  void log_info(const std::string&) override {}
  void log_warn(const std::string&) override {}
  void log_error(const std::string&) override {}
  void log_fatal(const std::string&) override {}
};

struct CountLogger : Logger
{
  int warns{0}, errors{0};
  void log_debug(const std::string&) override {}
  void log_info(const std::string&) override {}
  void log_warn(const std::string&) override { ++warns; }
  void log_error(const std::string&) override { ++errors; }
  void log_fatal(const std::string&) override {}
};

struct TmpDir
{
  std::string path;
  explicit TmpDir(const std::string& tag)
  {
    static int n = 0;
    path = (fs::temp_directory_path() / ("rbr_" + tag + "_" + std::to_string(::getpid()) + "_" + std::to_string(n++))).string();
    fs::remove_all(path);
  }
  ~TmpDir() { fs::remove_all(path); }
};

RollingOccupancyMap::AllParameters params(const std::string& dir, int radius = 3, RayMode mode = RayMode::Exact)
{
  RollingOccupancyMap::AllParameters p;
  p.map_params.resolution = 0.1;
  p.map_params.occupancy_threshold = 0.5;
  p.map_params.sensor_max_range = 9.0;
  p.map_params.sensor_hit = 0.7;
  p.map_params.sensor_miss = 0.4;
  p.map_params.sensor_min = 0.12;
  p.map_params.sensor_max = 0.97;
  p.chunk_size = 5.0;
  p.hysteresis_ratio = 0.2;
  p.nb_radius = radius;
  p.full_save_folder_path = dir;
  p.ray_mode = mode;
  p.wait_for_window = true;
  return p;
}

Bonxai::Occupancy::OccupancyOptions options()
{
  using Bonxai::Occupancy::logods;
  Bonxai::Occupancy::OccupancyOptions o;
  o.prob_hit_log = logods(0.7f);
  o.prob_miss_log = logods(0.4f);
  o.clamp_min_log = logods(0.12f);
  o.clamp_max_log = logods(0.97f);
  o.occupancy_threshold_log = logods(0.5f);
  return o;
}

/// The scan semantics, written as plainly as possible: each scan, every endpoint voxel gets one update (hit if any
/// point of the scan hit it, else miss), every other voxel on a ray gets one miss.
struct Reference
{
  RayMode mode;
  double res{0.1};
  Bonxai::Occupancy::OccupancyOptions o = options();
  Cells cells{};

  void insert(const std::vector<Vec>& pts, const Vec& src, double max_range)
  {
    ChunkGeometry g(res, 5.0);
    std::map<std::tuple<int, int, int>, bool> ends;  // key -> hit
    for (const auto& p : pts) {
      const Vec d = p - src;
      const double sq = d.squaredNorm();
      if (!std::isfinite(sq)) continue;
      const bool hit = sq < max_range * max_range;
      const Vec e = hit ? p : Vec(src + d * (max_range / std::sqrt(sq)));
      const Key k = g.voxelOf(e.x(), e.y(), e.z());
      ends[{k.x, k.y, k.z}] |= hit;
    }
    std::set<std::tuple<int, int, int>> free;
    const Key ko = g.voxelOf(src.x(), src.y(), src.z());
    for (auto& [t, hit] : ends) {
      const Key k{std::get<0>(t), std::get<1>(t), std::get<2>(t)};
      auto add = [&](const Key& v) { free.insert({v.x, v.y, v.z}); };
      if (mode == RayMode::Exact) {
        exactRay(src.x(), src.y(), src.z(), ko, k, res, add);
      } else {
        bresenhamRay(ko, k, add);
      }
    }
    for (auto& t : free) {
      if (ends.count(t)) continue;
      auto& v = cells.try_emplace(t, kUnknownLogOdds).first->second;
      v = std::max(v + o.prob_miss_log, o.clamp_min_log);
    }
    for (auto& [t, hit] : ends) {
      auto& v = cells.try_emplace(t, kUnknownLogOdds).first->second;
      v = hit ? std::min(v + o.prob_hit_log, o.clamp_max_log) : std::max(v + o.prob_miss_log, o.clamp_min_log);
    }
  }
};

/// Synthetic scene: walls on and off chunk faces, rays in all directions, some beyond max range.
struct Scene
{
  std::mt19937 rng{12345};
  std::vector<double> xs{-7.5, -2.5, 0.0, 5.0, 6.0, 15.0}, ys{-7.5, -5.0, 2.5, 4.4}, zs{-3.0, -2.5, 2.5, 5.0};
  std::vector<Vec> scan(const Vec& o, int n, double far = 11.0)
  {
    std::normal_distribution<double> g(0, 1);
    std::vector<Vec> pts;
    for (int i = 0; i < n; ++i) {
      Vec d(g(rng), g(rng), g(rng));
      d.normalize();
      double best = far;
      auto test = [&](const std::vector<double>& planes, int ax) {
        for (double p : planes) {
          if (std::abs(d[ax]) < 1e-9) continue;
          const double t = (p - o[ax]) / d[ax];
          if (t > 0.05 && t < best) best = t;
        }
      };
      test(xs, 0); test(ys, 1); test(zs, 2);
      pts.push_back(o + d * best);
    }
    return pts;
  }
};

Cells cellsOf(const RollingOccupancyMap& m)
{
  Cells c;
  m.forEachCell([&](const Key& k, int32_t v) { c[{k.x, k.y, k.z}] = v; });
  return c;
}

/// Everything the map holds: resident cells plus the chunk files of the chunks that are not resident.
Cells everything(RollingOccupancyMap& m, const std::string& dir)
{
  EXPECT_TRUE(m.flush());
  Cells c = cellsOf(m);
  std::set<std::tuple<int, int, int>> resident;
  for (auto& [t, v] : c) {
    const ChunkCoord ch = m.getGeometry().chunkOf(Key{std::get<0>(t), std::get<1>(t), std::get<2>(t)});
    resident.insert({ch.x, ch.y, ch.z});
  }
  ChunkFiles files(dir, m.getGeometry());
  for (auto& e : fs::directory_iterator(dir)) {
    const std::string name = e.path().filename().string();
    if (name.rfind("c_", 0) != 0 || e.path().extension() != ".rbc") continue;
    int x, y, z;
    char sep;
    std::istringstream in(name.substr(2));
    in >> x >> sep >> y >> sep >> z;
    if (m.getWindow().contains(ChunkCoord(x, y, z))) continue;  // resident: memory is the newest version
    auto r = files.load(ChunkCoord(x, y, z));
    EXPECT_EQ(r.status, LoadStatus::Loaded) << name;
    r.grid->forEachCell([&](const Cell& cell, const Key& k) {
      EXPECT_TRUE(c.emplace(std::make_tuple(k.x, k.y, k.z), cell.log_odds).second) << "voxel in two places";
    });
  }
  return c;
}

struct Diff
{
  size_t only_a{0}, only_b{0}, value{0};
  size_t total() const { return only_a + only_b + value; }
};
Diff compare(const Cells& a, const Cells& b)
{
  Diff d;
  for (auto& [k, v] : a) {
    auto it = b.find(k);
    if (it == b.end()) ++d.only_a; else if (it->second != v) ++d.value;
  }
  for (auto& [k, v] : b) d.only_b += !a.count(k);
  return d;
}

}  // namespace

// Differential test: a drive through many chunks (with eviction to disk and reload when it comes back), both ray
// modes. The whole map (memory + files) must be bit-identical to the reference, and nothing may be dropped.
class Differential : public ::testing::TestWithParam<RayMode> {};
TEST_P(Differential, EqualsReferenceWithEviction)
{
  TmpDir dir("diff");
  auto log = std::make_shared<NullLogger>();
  RollingOccupancyMap m(params(dir.path, 3, GetParam()), log);
  Reference ref{GetParam(), 0.1, options(), {}};
  Scene sc;
  Vec o(0.3, -0.2, 0.1);
  // out 40 m along x with a slope, back again: chunks are evicted, saved, reloaded and updated again
  for (int i = 0; i < 160; ++i) {
    const double s = i < 80 ? i : 160 - i;
    o = Vec(0.3 + 0.5 * s, -0.2 + 0.05 * s, 0.1 + 0.03 * s);
    const auto pts = sc.scan(o, 1500);
    m.insertPointCloud(pts, o, Vec(0, 0, 0), 9.0);
    ref.insert(pts, o, 9.0);
  }
  const Cells all = everything(m, dir.path);
  const Diff d = compare(all, ref.cells);
  std::cout << "[ info ] " << (GetParam() == RayMode::Exact ? "exact" : "approximate") << ": " << all.size()
            << " voxels, only rolling " << d.only_a << ", only reference " << d.only_b << ", values differ " << d.value
            << "; saves " << m.getStoreCounters().saves << ", loads " << m.getStoreCounters().loads << std::endl;
  EXPECT_GT(m.getStoreCounters().saves, 0u);
  EXPECT_EQ(m.getCounters().dropped_endpoints, 0u);
  EXPECT_EQ(m.getCounters().skipped_ray_voxels, 0u);
  EXPECT_EQ(d.total(), 0u);
}
INSTANTIATE_TEST_SUITE_P(Rays, Differential, ::testing::Values(RayMode::Exact, RayMode::Approximate));

// Same scans into the plain Bonxai OccupancyMap of this repository (no eviction: plain Bonxai keeps everything).
// Only difference allowed by design: in a voxel that holds both a hit and a max-range miss of the same scan, the
// rolling map applies the hit (plain Bonxai applies whichever point came first). The scan below avoids that case
// (no max-range points), so the maps must be identical.
TEST(Rolling, EqualsPlainBonxaiApproximate)
{
  TmpDir dir("plain");
  auto log = std::make_shared<NullLogger>();
  RollingOccupancyMap m(params(dir.path, 3, RayMode::Approximate), log);
  Bonxai::OccupancyMap plain(0.1, options());
  Scene sc;
  for (int i = 0; i < 80; ++i) {
    const Vec o(0.3 + 0.1 * i, -0.2 + 0.02 * i, 0.1);
    auto pts = sc.scan(o, 2000, 8.5);
    m.insertPointCloud(pts, o, Vec(0, 0, 0), 9.0);
    plain.insertPointCloud(pts, o, 9.0);
  }
  Cells b;
  plain.getGrid().forEachCell([&](const Bonxai::Occupancy::CellOcc& c, const Key& k) { b[{k.x, k.y, k.z}] = c.probability_log; });
  const Cells a = everything(m, dir.path);
  const Diff d = compare(a, b);
  std::cout << "[ info ] " << a.size() << " voxels, only rolling " << d.only_a << ", only plain " << d.only_b
            << ", values differ " << d.value << std::endl;
  EXPECT_EQ(d.total(), 0u);
}

// The scan is a set: shuffling the points does not change a single bit.
TEST(Rolling, PointOrderDoesNotMatter)
{
  TmpDir d1("order1"), d2("order2");
  auto log = std::make_shared<NullLogger>();
  RollingOccupancyMap a(params(d1.path), log), b(params(d2.path), log);
  Scene sc;
  std::mt19937 rng(1);
  for (int i = 0; i < 30; ++i) {
    const Vec o(0.2 * i, 0.1, 0.3);
    auto pts = sc.scan(o, 2000);
    a.insertPointCloud(pts, o, Vec(0, 0, 0), 9.0);
    std::shuffle(pts.begin(), pts.end(), rng);
    b.insertPointCloud(pts, o, Vec(0, 0, 0), 9.0);
  }
  EXPECT_EQ(compare(cellsOf(a), cellsOf(b)).total(), 0u);
}

// Determinism: same input, 0 / 1 / 6 I/O threads -> identical map and byte-identical chunk files.
TEST(Rolling, ThreadCountDoesNotChangeTheResult)
{
  std::vector<Cells> maps;
  std::vector<std::map<std::string, std::string>> folders;
  for (size_t threads : {0u, 1u, 6u}) {
    TmpDir dir("det" + std::to_string(threads));
    auto log = std::make_shared<NullLogger>();
    auto p = params(dir.path);
    p.asyncio.num_load_threads = threads;
    p.asyncio.num_save_threads = 0;
    {
      RollingOccupancyMap m(p, log);
      Scene sc;
      for (int i = 0; i < 120; ++i) {
        const double s = i < 60 ? i : 120 - i;
        const Vec o(0.4 * s, 0.1 * s, 0.0);
        m.insertPointCloud(sc.scan(o, 1000), o, Vec(0, 0, 0), 9.0);
      }
      maps.push_back(cellsOf(m));
    }
    std::map<std::string, std::string> files;
    for (auto& e : fs::directory_iterator(dir.path)) {
      std::ifstream in(e.path(), std::ios::binary);
      files[e.path().filename().string()] = std::string(std::istreambuf_iterator<char>(in), {});
    }
    folders.push_back(files);
  }
  for (size_t i = 1; i < maps.size(); ++i) {
    EXPECT_EQ(compare(maps[0], maps[i]).total(), 0u);
    EXPECT_EQ(folders[0].size(), folders[i].size());
    EXPECT_TRUE(folders[0] == folders[i]) << "chunk files differ between thread counts";
  }
  std::cout << "[ info ] " << maps[0].size() << " resident voxels and " << folders[0].size()
            << " files identical for 0, 1 and 6 I/O threads" << std::endl;
}

// With the window resident and the range covered, nothing is dropped even when the drive crosses faces, edges and
// corners on a slope (the old all-axes rule stalled here). Without waiting, drops are only counted, never silent.
TEST(Rolling, NoDropsWhenTheRangeIsCovered)
{
  for (auto dir_v : {Vec(1, 0, 0), Vec(-1, 0.3, 0), Vec(1, 1, 0.5), Vec(0, 0, -1)}) {
    TmpDir dir("nodrop");
    auto log = std::make_shared<NullLogger>();
    RollingOccupancyMap m(params(dir.path, 3), log);
    std::mt19937 rng(7);
    std::normal_distribution<double> g(0, 1);
    Vec o(0, 0, 0);
    for (int i = 0; i < 300; ++i) {
      o += dir_v.normalized() * 0.25;
      std::vector<Vec> pts;
      for (int k = 0; k < 600; ++k) {
        Vec d(g(rng), g(rng), g(rng));
        d.normalize();
        pts.push_back(o + d * (k % 2 ? 8.99 : 12.0));
      }
      m.insertPointCloud(pts, o, Vec(0, 0, 0), 9.0);
    }
    EXPECT_EQ(m.getCounters().dropped_endpoints, 0u);
    EXPECT_EQ(m.getCounters().skipped_ray_voxels, 0u);
  }
}

// Restart: a new map on the same folder sees exactly what the old one had (the destructor saves everything).
TEST(Rolling, RestartKeepsEverything)
{
  TmpDir dir("restart");
  auto log = std::make_shared<NullLogger>();
  Cells before;
  const Vec o(0.3, -0.2, 0.1);
  {
    RollingOccupancyMap m(params(dir.path), log);
    Scene sc;
    for (int i = 0; i < 10; ++i) m.insertPointCloud(sc.scan(o, 1000), o, Vec(0, 0, 0), 9.0);
    before = cellsOf(m);
  }
  RollingOccupancyMap again(params(dir.path), log);
  ASSERT_TRUE(again.waitForWindow(o, std::chrono::seconds(30)));
  EXPECT_EQ(compare(before, cellsOf(again)).total(), 0u);
  EXPECT_GT(before.size(), 1000u);
}

// Bad input never changes the map: non-finite points are skipped, an unusable origin or range skips the scan.
TEST(Rolling, UnusableInputIsSkipped)
{
  TmpDir dir("bad");
  auto log = std::make_shared<NullLogger>();
  RollingOccupancyMap m(params(dir.path), log);
  Scene sc;
  const Vec o(0.3, -0.2, 0.1);
  auto pts = sc.scan(o, 1000);
  m.insertPointCloud(pts, o, Vec(0, 0, 0), 9.0);
  const Cells before = cellsOf(m);
  const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
  m.insertPointCloud(pts, Vec(nan, 0, 0), Vec(0, 0, 0), 9.0);
  m.insertPointCloud(pts, Vec(0, -inf, 0), Vec(0, 0, 0), 9.0);
  m.insertPointCloud(pts, o, Vec(nan, 0, 0), 9.0);
  m.insertPointCloud(pts, o, Vec(0, 0, 0), nan);
  m.insertPointCloud(pts, o, Vec(0, 0, 0), -1.0);
  m.insertPointCloud(pts, Vec(1e12, 0, 0), Vec(0, 0, 0), 9.0);
  EXPECT_EQ(m.getCounters().skipped_scans, 6u);
  EXPECT_EQ(compare(before, cellsOf(m)).total(), 0u);
  std::vector<Vec> junk{Vec(nan, 0, 0), Vec(0, inf, 0), Vec(1e300, 0, 0)};
  m.insertPointCloud(junk, o, Vec(0, 0, 0), 9.0);
  EXPECT_EQ(m.getCounters().non_finite_points, 3u);  // 1e300 squared is inf
  EXPECT_EQ(compare(before, cellsOf(m)).total(), 0u);
}

// A scan that throws half way (here a test fault; in real use bad_alloc) must not leave per-scan marks behind:
// the next scan has to update every cell it touches by exactly one step, as on a fresh map.
TEST(Rolling, ThrowingScanLeavesNoMarks)
{
  for (int pass : {1, 2}) {
    SCOPED_TRACE(pass);
    TmpDir da("throw_a"), dr("throw_r");
    auto log = std::make_shared<NullLogger>();
    auto pa = params(da.path);
    int calls = 0;
    bool armed = true;
    pa.testing.scan_fault = [&](int p) {
      if (armed && p == pass && ++calls == 50) throw std::bad_alloc();
    };
    RollingOccupancyMap a(pa, log), ref(params(dr.path), log);
    Scene sc;
    const Vec o(0.2, 0.1, 0.3);
    const auto pts = sc.scan(o, 2000);
    EXPECT_THROW(a.insertPointCloud(pts, o, Vec(0, 0, 0), 9.0), std::bad_alloc);
    armed = false;
    const Cells before = cellsOf(a);
    a.insertPointCloud(pts, o, Vec(0, 0, 0), 9.0);
    ref.insertPointCloud(pts, o, Vec(0, 0, 0), 9.0);
    const Cells after = cellsOf(a), one = cellsOf(ref);
    const int32_t unknown = Cell{}.log_odds;
    size_t wrong = 0;
    for (const auto& [k, v] : one) {
      const auto b = before.find(k);
      const auto f = after.find(k);
      const int32_t start = b == before.end() ? unknown : b->second;
      if (f == after.end() || f->second - start != v - unknown) ++wrong;
    }
    EXPECT_GT(one.size(), 1000u);
    EXPECT_EQ(wrong, 0u);
  }
}

// hysteresis_ratio is checked before the window uses it: a huge or NaN ratio must not reach the integer margin.
TEST(Rolling, BadHysteresisIsRejected)
{
  TmpDir dir("hyst");
  auto log = std::make_shared<NullLogger>();
  for (double h : {-0.1, 1.5, 1e12, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
    auto p = params(dir.path);
    p.hysteresis_ratio = h;
    EXPECT_THROW(RollingOccupancyMap(p, log), std::invalid_argument) << h;
  }
  for (double h : {0.0, 0.2, 1.0}) {
    auto p = params(dir.path);
    p.hysteresis_ratio = h;
    EXPECT_NO_THROW(RollingOccupancyMap(p, log)) << h;
  }
}

// A hit and a clipped max-range miss that end in the same voxel in one scan: the voxel gets the hit, once,
// whichever point comes first.
TEST(Rolling, HitBeatsMaxRangeMissInTheSameVoxel)
{
  const Vec o(0.05, 0.05, 0.05);
  const Vec hit(0.05 + 8.97, 0.05, 0.05);   // 8.97 m: a hit in voxel x = 90
  const Vec far(0.05 + 20.0, 0.05, 0.05);   // clipped to 9.0 m: a miss in the same voxel
  for (bool hit_first : {true, false}) {
    SCOPED_TRACE(hit_first);
    TmpDir dir("hitmiss");
    auto log = std::make_shared<NullLogger>();
    RollingOccupancyMap m(params(dir.path), log);
    const auto& g = m.getGeometry();
    ASSERT_EQ(g.voxelOf(hit.x(), hit.y(), hit.z()), g.voxelOf(o.x() + 9.0, o.y(), o.z()));
    std::vector<Vec> pts = hit_first ? std::vector<Vec>{hit, far} : std::vector<Vec>{far, hit};
    m.insertPointCloud(pts, o, Vec(0, 0, 0), 9.0);
    const Cells c = cellsOf(m);
    const Key k = g.voxelOf(hit.x(), hit.y(), hit.z());
    ASSERT_EQ(c.count({k.x, k.y, k.z}), 1u);
    EXPECT_EQ(c.at({k.x, k.y, k.z}), kUnknownLogOdds + options().prob_hit_log);
    EXPECT_TRUE(m.isOccupied(hit));
  }
}

// An endpoint in a chunk that is not resident is dropped, but its ray still clears the resident voxels it crosses
// (planar policy, one row of chunks; the point ends above it). Several points ending in the same non-resident voxel
// trace one ray, like resident endpoints.
TEST(Rolling, RayToNonResidentEndpointClearsResidentVoxels)
{
  const Vec o(0.25, 0.25, 1.05);
  const Vec end(0.25 + 6.0, 0.25, 6.5);  // ~8.2 m away, chunk row z = 1 (not resident)
  const Vec mid = o + (end - o) * 0.5;   // z = 3.8: inside the resident row
  size_t skipped_one = 0;
  for (int copies : {1, 3}) {
    TmpDir dir("planar");
    auto log = std::make_shared<NullLogger>();
    auto p = params(dir.path);
    p.loading_policy_name = "planar";
    p.planar_use_relative = false;
    p.planar_z_min = p.planar_z_max = 0;  // only the chunk row z in [0, 5) m is resident
    RollingOccupancyMap m(p, log);
    m.insertPointCloud(std::vector<Vec>(copies, end), o, Vec(0, 0, 0), 9.0);
    EXPECT_EQ(m.getCounters().dropped_endpoints, size_t(copies));
    EXPECT_GT(m.getCounters().skipped_ray_voxels, 0u);
    EXPECT_TRUE(m.isFree(mid)) << "a ray voxel inside the resident row got no miss";
    EXPECT_FALSE(m.isOccupied(end));
    if (copies == 1) skipped_one = m.getCounters().skipped_ray_voxels;
    else EXPECT_EQ(m.getCounters().skipped_ray_voxels, skipped_one) << "the ray was traced more than once";
  }
}

// The reviewer's scenario: a chunk file the process may not read (left by another user) with wait_for_window. Each
// scan used to wait out the whole timeout, re-reading the file in a loop and logging every attempt.
TEST(Rolling, UnreadableChunkDoesNotStallScans)
{
  if (::geteuid() == 0) GTEST_SKIP() << "root reads any file";
  TmpDir dir("eacces");
  auto log = std::make_shared<CountLogger>();
  const Vec o(0.5, 0.5, 0.5);
  {
    RollingOccupancyMap m(params(dir.path), log);
    m.insertPointCloud(std::vector<Vec>{Vec(1.0, 1.0, 1.0)}, o, Vec(0, 0, 0), 9.0);
  }
  const std::string f = dir.path + "/c_0_0_0.rbc";
  ASSERT_TRUE(fs::exists(f));
  ::chmod(f.c_str(), 0);
  auto p = params(dir.path);
  p.window_wait_timeout = std::chrono::milliseconds(1000);
  {
    RollingOccupancyMap m(p, log);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 3; ++i) m.insertPointCloud(std::vector<Vec>{Vec(2.0, 1.0, 1.0)}, o, Vec(0, 0, 0), 9.0);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_LT(s, 1.0) << "each scan waited out window_wait_timeout";
    EXPECT_EQ(m.getStoreCounters().load_io_errors, 1u);
    EXPECT_EQ(log->errors, 1);
  }
  ::chmod(f.c_str(), 0644);
}

// The reviewer's scenario: every save fails while driving 200 m. Failed saves are retried after a delay, not on
// every scan, the map says how many chunks wait to be saved, and all of them are written once saving works.
TEST(Rolling, FailingSavesAreVisibleAndNotRetriedEveryScan)
{
  TmpDir dir("enospc");
  auto log = std::make_shared<CountLogger>();
  auto p = params(dir.path, 1);
  p.map_params.sensor_max_range = 3.0;
  bool failing = true;
  p.testing.io_fault = [&](const char* op) { return failing && std::string(op) == "write"; };
  RollingOccupancyMap m(p, log);
  for (int i = 0; i < 200; ++i) {
    const Vec o(0.3 + 1.0 * i, 0.2, 0.2);
    m.insertPointCloud(std::vector<Vec>{o + Vec(1, 0, 0), o + Vec(0, 1, 0)}, o, Vec(0, 0, 0), 3.0);
  }
  const size_t pending = m.getPendingSaveCount();
  std::cout << "[ info ] " << pending << " chunks wait to be saved, " << m.getStoreCounters().save_failures
            << " failed saves, " << log->errors << " errors logged" << std::endl;
  EXPECT_GE(pending, 30u);  // a 200 m drive leaves ~40 chunks of 5 m behind
  EXPECT_LE(m.getStoreCounters().save_failures, pending + 4) << "failed saves were retried on every scan";
  EXPECT_LE(log->errors, 2);
  failing = false;
  EXPECT_TRUE(m.flush());
  EXPECT_EQ(m.getPendingSaveCount(), 0u);
}

// Once scans stop, failed saves are still retried by serviceChunks() (the server calls it from a timer).
TEST(Rolling, FailedSavesAreRetriedWithoutScans)
{
  TmpDir dir("retry_idle");
  auto p = params(dir.path, 1);
  p.map_params.sensor_max_range = 3.0;
  bool failing = true;
  p.testing.io_fault = [&](const char* op) { return failing && std::string(op) == "write"; };
  RollingOccupancyMap m(p, std::make_shared<NullLogger>());
  m.serviceChunks();  // before any scan: nothing to do, must not throw
  for (int i = 0; i < 50; ++i) {
    const Vec o(0.3 + 1.0 * i, 0.2, 0.2);
    m.insertPointCloud(std::vector<Vec>{o + Vec(1, 0, 0)}, o, Vec(0, 0, 0), 3.0);
  }
  ASSERT_GT(m.getPendingSaveCount(), 0u);
  failing = false;
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (m.getPendingSaveCount() > 0 && std::chrono::steady_clock::now() < until) {
    m.serviceChunks();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  EXPECT_EQ(m.getPendingSaveCount(), 0u);
}

namespace
{
/// Maps for 0.6 s with flush_interval `interval_ms`, then dies without saving (as on SIGKILL or a power cut; the
/// process had already handed its writes to the kernel). Returns what the map held, and what a restart finds.
std::pair<Cells, Cells> crashAfterMapping(int interval_ms)
{
  TmpDir dir("crash");
  const std::string held = dir.path + ".held";
  const Vec o(0.3, -0.2, 0.1);
  const pid_t pid = ::fork();
  if (pid == 0) {
    ::alarm(30);
    auto p = params(dir.path);
    p.flush_interval = std::chrono::milliseconds(interval_ms);
    auto* m = new RollingOccupancyMap(p, std::make_shared<NullLogger>());  // never destroyed: no final save
    Scene sc;
    for (int i = 0; i < 6; ++i) {
      m->insertPointCloud(sc.scan(o, 1000), o, Vec(0, 0, 0), 9.0);
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    for (int i = 0; i < 5; ++i) {  // scans with no points: the periodic save still runs (a few chunks per scan)
      m->insertPointCloud(std::vector<Vec>{}, o, Vec(0, 0, 0), 9.0);
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(300));  // the writes reach the kernel
    std::ofstream out(held);
    m->forEachCell([&](const Key& k, int32_t v) { out << k.x << ' ' << k.y << ' ' << k.z << ' ' << v << '\n'; });
    out.close();
    ::_exit(0);
  }
  int status = 0;
  ::waitpid(pid, &status, 0);
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  Cells before, after;
  std::ifstream in(held);
  for (int x, y, z, v; in >> x >> y >> z >> v;) before[{x, y, z}] = v;
  fs::remove(held);
  {
    RollingOccupancyMap again(params(dir.path), std::make_shared<NullLogger>());
    EXPECT_TRUE(again.waitForWindow(o, std::chrono::seconds(30)));
    after = cellsOf(again);
  }
  return {before, after};
}
}  // namespace

// Periodic flush: with flush_interval set, a crash loses at most the last interval of mapping. Without it (the old
// behaviour, and still the library default) everything since the chunks were loaded is lost.
TEST(Rolling, PeriodicFlushBoundsWhatACrashLoses)
{
  const auto [held, found] = crashAfterMapping(200);
  EXPECT_GT(held.size(), 1000u);
  EXPECT_EQ(compare(held, found).total(), 0u) << "the restart did not find the map held when the process died";
  const auto [held0, found0] = crashAfterMapping(0);
  EXPECT_GT(held0.size(), 1000u);
  EXPECT_EQ(found0.size(), 0u) << "control: without periodic flush a crash loses everything";
}

// Periodic saves run beside eviction, reload and the final saves: with a save after nearly every scan, the whole
// map must still equal the reference (a periodic write never lands after a newer save, nor a load before it).
TEST(Rolling, PeriodicFlushKeepsTheMapExact)
{
  TmpDir dir("diffflush");
  auto log = std::make_shared<NullLogger>();
  auto p = params(dir.path, 3, RayMode::Exact);
  p.flush_interval = std::chrono::milliseconds(1);
  RollingOccupancyMap m(p, log);
  Reference ref{RayMode::Exact, 0.1, options(), {}};
  Scene sc;
  for (int i = 0; i < 120; ++i) {
    const double s = i < 60 ? i : 120 - i;
    const Vec o(0.3 + 0.6 * s, -0.2 + 0.05 * s, 0.1 + 0.03 * s);
    const auto pts = sc.scan(o, 1000);
    m.insertPointCloud(pts, o, Vec(0, 0, 0), 9.0);
    ref.insert(pts, o, 9.0);
  }
  const uint64_t periodic = m.getStoreCounters().periodic_saves;
  const Cells all = everything(m, dir.path);
  std::cout << "[ info ] " << periodic << " periodic saves, " << all.size() << " voxels" << std::endl;
  EXPECT_GT(periodic, 100u);
  EXPECT_EQ(compare(all, ref.cells).total(), 0u);
}

// flush_interval_sec comes from a ROS parameter: a huge value must not overflow the conversion to milliseconds.
TEST(Rolling, FlushIntervalFromSecondsIsClamped)
{
  using std::chrono::milliseconds;
  EXPECT_EQ(flushIntervalFromSeconds(60.0), milliseconds(60000));
  EXPECT_EQ(flushIntervalFromSeconds(0.5), milliseconds(500));
  EXPECT_EQ(flushIntervalFromSeconds(1e300), milliseconds(int64_t(1e12)));
  EXPECT_EQ(flushIntervalFromSeconds(std::numeric_limits<double>::infinity()), milliseconds(int64_t(1e12)));
  EXPECT_EQ(flushIntervalFromSeconds(std::nan("")), milliseconds(0));
  EXPECT_EQ(flushIntervalFromSeconds(0.0), milliseconds(0));
  EXPECT_EQ(flushIntervalFromSeconds(-5.0), milliseconds(0));
}

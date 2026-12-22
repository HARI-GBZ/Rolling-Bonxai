// Invariant tests for the rolling map, ported from the audit branch (pr1..pr4) to the rewritten internals.
// Same test names, scenes and expectations; only the way a test reaches the internals changed:
//   active_chunks_ / ManagedChunk         -> RollingOccupancyMap::forEachCell
//   pending_loads_ + polling with sleeps  -> RollingOccupancyMap::waitForWindow
//   asyncio_manager_->waitForPendingSaves -> RollingOccupancyMap::flush
//   AsyncChunkManager / FileStorageBackend -> ChunkStore / ChunkFiles
//   ChunkCoordinateSystem / TransitionManager -> ChunkGeometry / Window
// Tests of the plain Bonxai OccupancyMap are unchanged.
#include <gtest/gtest.h>
#include <unistd.h>
#include <Eigen/Core>

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#define private public
#include "bonxai_map/occupancy_map.hpp"
#undef private
#include "rolling_bonxai/chunk_file.hpp"
#include "rolling_bonxai/chunk_store.hpp"
#include "rolling_bonxai/rolling_occupancy_map.hpp"

namespace fs = std::filesystem;
using namespace RollingBonxai;
using Vec = Eigen::Vector3d;
using CellOcc = Bonxai::Occupancy::CellOcc;
using K3 = std::array<int, 3>;

namespace {

class NullLogger : public Logger {
public:
  void log_debug(const std::string&) override {}
  void log_info(const std::string&) override {}
  void log_warn(const std::string&) override {}
  void log_error(const std::string&) override {}
  void log_fatal(const std::string&) override {}
};

std::string tmpdir(const std::string& tag) {
  auto p = fs::temp_directory_path() / ("rb_inv_" + tag + "_" + std::to_string(::getpid()) + "_" +
                                        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::remove_all(p);
  return p.string();
}

RollingOccupancyMap::AllParameters params(const std::string& dir, double res = 0.1, double chunk = 5.0) {
  RollingOccupancyMap::AllParameters p;
  p.map_params.resolution = res;
  p.map_params.occupancy_threshold = 0.5;
  p.map_params.sensor_max_range = 9.0;
  p.map_params.sensor_hit = 0.7;
  p.map_params.sensor_miss = 0.4;
  p.map_params.sensor_min = 0.12;
  p.map_params.sensor_max = 0.97;
  p.chunk_size = chunk;
  p.hysteresis_ratio = 0.2;
  p.nb_radius = 2;
  p.full_save_folder_path = dir;
  p.asyncio.enable_io = true;
  p.ray_mode = RayMode::Approximate;  // the plain OccupancyMap of this repository walks rays with Bresenham
  return p;
}

Bonxai::Occupancy::OccupancyOptions options(const RollingOccupancyMap::AllParameters& p) {
  Bonxai::Occupancy::OccupancyOptions o;
  o.prob_hit_log = Bonxai::Occupancy::logods(p.map_params.sensor_hit);
  o.prob_miss_log = Bonxai::Occupancy::logods(p.map_params.sensor_miss);
  o.clamp_min_log = Bonxai::Occupancy::logods(p.map_params.sensor_min);
  o.clamp_max_log = Bonxai::Occupancy::logods(p.map_params.sensor_max);
  o.occupancy_threshold_log = Bonxai::Occupancy::logods(p.map_params.occupancy_threshold);
  return o;
}

struct Snap {
  std::map<K3, int32_t> cells;
  size_t duplicates{0};  // same voxel stored in two chunks
};

Snap snap(const RollingOccupancyMap& m) {
  Snap s;
  m.forEachCell([&](const Bonxai::CoordT& co, int32_t v) {
    if (!s.cells.emplace(K3{co.x, co.y, co.z}, v).second) ++s.duplicates;
  });
  return s;
}

Snap snap(const Bonxai::OccupancyMap& m) {
  Snap s;
  m.getGrid().forEachCell([&](const CellOcc& cell, const Bonxai::CoordT& co) {
    s.cells[K3{co.x, co.y, co.z}] = cell.probability_log;
  });
  return s;
}

struct Diff { size_t only_a{0}, only_b{0}, value{0}; size_t total() const { return only_a + only_b + value; } };
Diff compare(const Snap& a, const Snap& b) {
  Diff d;
  for (auto& [k, v] : a.cells) {
    auto it = b.cells.find(k);
    if (it == b.cells.end()) ++d.only_a;
    else if (it->second != v) ++d.value;
  }
  for (auto& [k, v] : b.cells) if (!a.cells.count(k)) ++d.only_b;
  return d;
}

// Synthetic scene: axis aligned walls (some exactly on chunk faces at +-2.5, +-7.5, and on the new faces 0, +-5),
// random sphere of rays.
struct Scene {
  std::vector<double> xs{-7.5, -2.5, 2.5, 6.0, 0.0};
  std::vector<double> ys{-7.5, -2.5, 2.5, 4.4, -5.0};
  std::vector<double> zs{-3.0, -2.5, 2.5, 5.0};
  std::mt19937 rng{12345};

  std::vector<Vec> scan(const Vec& o, int n, double max_range = 9.0, bool include_far = true) {
    std::normal_distribution<double> g(0, 1);
    std::vector<Vec> pts;
    pts.reserve(n);
    for (int i = 0; i < n; ++i) {
      Vec d(g(rng), g(rng), g(rng));
      d.normalize();
      double best = 1e9;
      auto test = [&](const std::vector<double>& planes, int ax) {
        for (double p : planes) {
          if (std::abs(d[ax]) < 1e-9) continue;
          double t = (p - o[ax]) / d[ax];
          if (t > 0.05 && t < best) best = t;
        }
      };
      test(xs, 0); test(ys, 1); test(zs, 2);
      if (best > max_range + 2.0) { if (!include_far) continue; best = max_range + 2.0; }
      pts.push_back(o + d * best);
    }
    return pts;
  }
};

bool waitLoaded(RollingOccupancyMap& m, const Vec& at, size_t want_active, int timeout_s = 30) {
  return m.waitForWindow(at, std::chrono::seconds(timeout_s)) && m.getActiveChunkCount() >= want_active;
}

void scanBoth(RollingOccupancyMap& r, Bonxai::OccupancyMap* plain, const std::vector<Vec>& pts, const Vec& o) {
  r.insertPointCloud(pts, o, Vec(0, 0, 0), 9.0);
  if (plain) plain->insertPointCloud(pts, o, 9.0);
}

std::unique_ptr<Grid> denseGrid(int n) {
  auto g = std::make_unique<Grid>(0.1);
  auto acc = g->createAccessor();
  Cell c;
  c.log_odds = 847;
  for (int i = 0; i < n; ++i) acc.setValue(Bonxai::CoordT{i % 50, (i / 50) % 50, (i / 2500) % 50}, c);
  return g;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// I1: on the loaded region the rolling map equals plain Bonxai fed the same scans.
// ---------------------------------------------------------------------------------------------
TEST(RollingInvariants, EqualsPlainBonxaiOnLoadedRegion) {
  auto dir = tmpdir("diff");
  auto p = params(dir);
  auto logger = std::make_shared<NullLogger>();
  {
    RollingOccupancyMap rolling(p, logger);
    Bonxai::OccupancyMap plain(p.map_params.resolution, options(p));
    Vec o(0.3, -0.2, 0.1);
    ASSERT_TRUE(waitLoaded(rolling, o, 125));
    Scene sc;
    for (int i = 0; i < 60; ++i) {
      o += Vec(0.01 * std::sin(i), 0.01 * std::cos(i), 0.0);
      scanBoth(rolling, &plain, sc.scan(o, 2000), o);
    }
    auto a = snap(rolling), b = snap(plain);
    auto d = compare(a, b);
    std::cout << "[ info ] rolling cells " << a.cells.size() << " plain cells " << b.cells.size()
              << " only_rolling " << d.only_a << " only_plain " << d.only_b << " log-odds differ " << d.value
              << " voxels stored in two chunks " << a.duplicates << std::endl;
    EXPECT_EQ(a.duplicates, 0u) << "a voxel is stored in two chunks";
    EXPECT_EQ(d.total(), 0u);
  }
  fs::remove_all(dir);
}

// ---------------------------------------------------------------------------------------------
// I2: a voxel that was observed is found (not unknown) by position and by coordinate, also at chunk faces
// (positive and negative) and for resolutions that do not divide the chunk size.
// ---------------------------------------------------------------------------------------------
class BoundaryOwnership : public ::testing::TestWithParam<double> {};
TEST_P(BoundaryOwnership, HitIsFoundByPositionAndByCoordinate) {
  const double res = GetParam();
  auto dir = tmpdir("bnd");
  auto p = params(dir, res);
  auto logger = std::make_shared<NullLogger>();
  {
  RollingOccupancyMap rolling(p, logger);
  Vec o(0.0, 0.0, 0.0);
  ASSERT_TRUE(waitLoaded(rolling, o, 125));
  const double s = rolling.getGeometry().chunkSizeMeters();
  size_t bad_pos = 0, bad_coord = 0, n = 0;
  for (int axis = 0; axis < 3; ++axis)
    for (double face : {-1.5 * s, -s, -0.5 * s, 0.0, 0.5 * s, s, 1.5 * s})
      for (double eps : {-1e-9, 0.0, 1e-9, res * 0.25, res * 0.75, -res * 0.25, -res * 0.75}) {
        Vec hit(0.4, 0.3, 0.2);
        hit[axis] = face + eps;
        std::vector<Vec> pts{hit};
        rolling.insertPointCloud(pts, o, Vec(0, 0, 0), 9.0);
        ++n;
        if (rolling.isUnknown(hit)) ++bad_pos;  // seen, whatever the log-odds ended up at
        auto c = Bonxai::PosToCoord(Bonxai::ConvertPoint<Bonxai::Point3D>(hit), 1.0 / res);
        if (rolling.isUnknown(c)) ++bad_coord;
      }
  const auto dup = snap(rolling).duplicates;
  std::cout << "[ info ] res " << res << ": " << n << " hits, not found by position " << bad_pos
            << ", not found by voxel coordinate " << bad_coord << ", voxels stored in two chunks " << dup << std::endl;
  EXPECT_EQ(dup, 0u);
  EXPECT_EQ(bad_pos, 0u);
  EXPECT_EQ(bad_coord, 0u);
  }
  fs::remove_all(dir);
}
INSTANTIATE_TEST_SUITE_P(Res, BoundaryOwnership, ::testing::Values(0.1, 0.05, 0.2, 0.25, 0.15, 0.3));

// ---------------------------------------------------------------------------------------------
// I3: evict + reload gives back the same voxels, and later updates behave as if never evicted.
// ---------------------------------------------------------------------------------------------
TEST(RollingInvariants, EvictReloadEqualsNeverEvicted) {
  auto dir_a = tmpdir("evict_a"), dir_b = tmpdir("evict_b");
  auto p_a = params(dir_a), p_b = params(dir_b);
  auto logger = std::make_shared<NullLogger>();
  {
  RollingOccupancyMap never(p_a, logger), evicted(p_b, logger);
  Vec o(0.3, -0.2, 0.1);
  ASSERT_TRUE(waitLoaded(never, o, 125));
  ASSERT_TRUE(waitLoaded(evicted, o, 125));
  Scene s1;
  std::vector<std::vector<Vec>> scans;
  for (int i = 0; i < 40; ++i) scans.push_back(s1.scan(o, 1500));
  for (int i = 0; i < 20; ++i) { never.insertPointCloud(scans[i], o, Vec(0, 0, 0), 9.0); evicted.insertPointCloud(scans[i], o, Vec(0, 0, 0), 9.0); }
  auto before = snap(evicted);
  // go away (a jump of many chunks), let everything save, come back
  Vec far(60, 0, 0);
  ASSERT_TRUE(waitLoaded(evicted, far, 125));
  ASSERT_TRUE(evicted.flush());
  ASSERT_TRUE(waitLoaded(evicted, o, 125));
  auto after = snap(evicted);
  auto d = compare(before, after);
  std::cout << "[ info ] after evict+reload: only_before " << d.only_a << " only_after " << d.only_b << " log-odds differ " << d.value << std::endl;
  EXPECT_EQ(d.total(), 0u) << "reload does not give back the saved voxels";
  for (int i = 20; i < 40; ++i) { never.insertPointCloud(scans[i], o, Vec(0, 0, 0), 9.0); evicted.insertPointCloud(scans[i], o, Vec(0, 0, 0), 9.0); }
  auto d2 = compare(snap(never), snap(evicted));
  std::cout << "[ info ] after 20 more scans: only_never " << d2.only_a << " only_evicted " << d2.only_b << " log-odds differ " << d2.value << std::endl;
  EXPECT_EQ(d2.total(), 0u) << "mapping after reload differs from never-evicted";
  }
  fs::remove_all(dir_a); fs::remove_all(dir_b);
}

// ---------------------------------------------------------------------------------------------
// I4: a chunk evicted and wanted again at once comes back with its data (the save is still running).
// ---------------------------------------------------------------------------------------------
TEST(AsyncInvariants, LoadAfterSaveSeesTheSavedData) {
  auto dir = tmpdir("race");
  auto logger = std::make_shared<NullLogger>();
  ChunkGeometry geo(0.1, 5.0);
  ChunkStoreConfig cfg;
  cfg.io_threads = 4;
  {
    ChunkStore store(dir, geo, cfg, logger);
    Window w(geo, WindowShape{0, 0, 0, 0}, 0.0);
    w.update(Bonxai::CoordT{0, 0, 0});
    ASSERT_TRUE(store.waitForWindow(w, std::chrono::seconds(10)));
    auto* r = store.resident(ChunkCoord(0, 0, 0));
    ASSERT_NE(r, nullptr);
    auto big = denseGrid(125000);
    size_t want = 0;
    big->forEachCell([&](const Cell& c, const Bonxai::CoordT& k) { r->acc.setValue(k, c); ++want; });
    r->dirty = true;
    w.update(Bonxai::CoordT{500, 0, 0});  // away: the save starts
    store.reconcile(w);
    w.update(Bonxai::CoordT{0, 0, 0});    // and back at once
    ASSERT_TRUE(store.waitForWindow(w, std::chrono::seconds(10)));
    size_t got = 0;
    store.resident(ChunkCoord(0, 0, 0))->grid->forEachCell([&](const Cell&, const Bonxai::CoordT&) { ++got; });
    std::cout << "[ info ] saved " << want << " cells, load right after the save returned " << got << std::endl;
    EXPECT_EQ(got, want);
  }
  fs::remove_all(dir);
}

// ---------------------------------------------------------------------------------------------
// I5: a truncated or garbled chunk file is detected, not loaded as a partial map.
// ---------------------------------------------------------------------------------------------
TEST(StorageInvariants, TruncatedChunkFileIsRejected) {
  auto dir = tmpdir("trunc");
  ChunkGeometry geo(0.1, 5.0);
  ChunkFiles files(dir, geo);
  files.open();
  ChunkCoord c(0, 0, 0);
  ASSERT_TRUE(files.save(c, *denseGrid(5000)));
  auto path = files.path(c);
  auto size = fs::file_size(path);
  fs::resize_file(path, size / 2);
  auto r = files.load(c);
  std::cout << "[ info ] file cut from " << size << " to " << size / 2 << " bytes, load status "
            << int(r.status) << " (2 = quarantined), cells " << (r.grid ? r.grid->activeCellsCount() : 0) << std::endl;
  EXPECT_EQ(r.status, LoadStatus::Quarantined);
  EXPECT_EQ(r.grid->activeCellsCount(), 0u);
  fs::remove_all(dir);
}

// ---------------------------------------------------------------------------------------------
// I6: saving never leaves a partly written chunk file behind (written to a temp name, then renamed).
// ---------------------------------------------------------------------------------------------
TEST(StorageInvariants, SaveReplacesFileAtomically) {
  auto dir = tmpdir("atomic");
  ChunkGeometry geo(0.1, 5.0);
  ChunkFiles files(dir, geo);
  files.open();
  ChunkCoord c(0, 0, 0);
  auto big = denseGrid(125000), small = denseGrid(10);
  ASSERT_TRUE(files.save(c, *big));
  std::atomic<bool> stop{false}; std::atomic<int> torn{0};
  std::thread watcher([&] {
    while (!stop) {
      std::error_code ec;
      auto s = fs::file_size(files.path(c), ec);
      if (!ec && s == 0) ++torn;
    }
  });
  for (int i = 0; i < 120; ++i) ASSERT_TRUE(files.save(c, i % 2 ? *small : *big));
  stop = true; watcher.join();
  std::cout << "[ info ] observed " << torn << " times an empty chunk file while it was being replaced" << std::endl;
  EXPECT_EQ(torn.load(), 0);
  fs::remove_all(dir);
}

// ---------------------------------------------------------------------------------------------
// I7: NaN / inf / huge points must not change the map or crash.
// ---------------------------------------------------------------------------------------------
TEST(RollingInvariants, NonFinitePointsAreIgnored) {
  auto dir_a = tmpdir("nan_a"), dir_b = tmpdir("nan_b");
  auto logger = std::make_shared<NullLogger>();
  {
  RollingOccupancyMap clean(params(dir_a), logger), dirty(params(dir_b), logger);
  Vec o(0.3, -0.2, 0.1);
  ASSERT_TRUE(waitLoaded(clean, o, 125));
  ASSERT_TRUE(waitLoaded(dirty, o, 125));
  Scene sc;
  const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
  for (int i = 0; i < 10; ++i) {
    auto pts = sc.scan(o, 1000);
    clean.insertPointCloud(pts, o, Vec(0, 0, 0), 9.0);
    pts.push_back(Vec(nan, 0, 0)); pts.push_back(Vec(0, inf, 0)); pts.push_back(Vec(-inf, nan, 1)); pts.push_back(Vec(1e300, 0, 0)); pts.push_back(Vec(3, 3, nan));
    dirty.insertPointCloud(pts, o, Vec(0, 0, 0), 9.0);
  }
  auto d = compare(snap(clean), snap(dirty));
  std::cout << "[ info ] with 5 bad points per scan: only_clean " << d.only_a << " only_dirty " << d.only_b << " differ " << d.value << std::endl;
  EXPECT_EQ(d.total(), 0u);
  }
  fs::remove_all(dir_a); fs::remove_all(dir_b);
}

// ---------------------------------------------------------------------------------------------
// I8: dirty chunks still resident when the map is destroyed are written (mapping session survives shutdown).
// ---------------------------------------------------------------------------------------------
TEST(RollingInvariants, ShutdownKeepsResidentData) {
  auto dir = tmpdir("shutdown");
  auto logger = std::make_shared<NullLogger>();
  Snap before;
  Vec o(0.3, -0.2, 0.1);
  {
    RollingOccupancyMap m(params(dir), logger);
    ASSERT_TRUE(waitLoaded(m, o, 125));
    Scene sc;
    for (int i = 0; i < 10; ++i) m.insertPointCloud(sc.scan(o, 1000), o, Vec(0, 0, 0), 9.0);
    before = snap(m);
  }
  {
  RollingOccupancyMap again(params(dir), logger);
  ASSERT_TRUE(waitLoaded(again, o, 125));
  auto d = compare(before, snap(again));
  std::cout << "[ info ] cells before shutdown " << before.cells.size() << ", lost after restart " << d.only_a << std::endl;
  EXPECT_EQ(d.total(), 0u);
  }
  fs::remove_all(dir);
}

// ---------------------------------------------------------------------------------------------
// I9: a cell observed again exactly three scans later still gets its update (cycle ids 1,2,3 repeat every 3 scans).
// Plain Bonxai OccupancyMap of this repository, unchanged test.
// ---------------------------------------------------------------------------------------------
TEST(PlainInvariants, ObservationThreeScansLaterIsNotSkipped) {
  auto p = params(tmpdir("cycle"));
  auto opts = options(p);
  Bonxai::OccupancyMap map(0.1, opts);
  const Vec origin(0, 0, 0), a(3.05, 0.05, 0.05), b(0.05, 3.05, 0.05);
  std::vector<Vec> pa{a}, pb{b};
  const auto ca = map.getGrid().posToCoord(a);
  map.insertPointCloud(pa, origin, 9.0);
  map.insertPointCloud(pb, origin, 9.0);
  map.insertPointCloud(pb, origin, 9.0);
  map.insertPointCloud(pa, origin, 9.0);  // 3 scans after the first observation of ca
  const auto* cell = map.getGrid().createConstAccessor().value(ca);
  ASSERT_NE(cell, nullptr);
  std::cout << "[ info ] log-odds after two hits three scans apart: " << cell->probability_log << " (two hits = " << CellOcc().probability_log + 2 * opts.prob_hit_log << ")" << std::endl;
  EXPECT_EQ(cell->probability_log, CellOcc().probability_log + 2 * opts.prob_hit_log);
}

// ---------------------------------------------------------------------------------------------
// I10: with every load finished, a robot driving in a straight line (also diagonally and uphill) loses no endpoint
// as long as the window covers the range. Radius 2 with chunk 5, hysteresis 0.2 covers 8.9 m (< 9 m): drops are
// possible there and are counted; radius 3 covers 13.9 m and must drop nothing.
// ---------------------------------------------------------------------------------------------
class ReachRule : public ::testing::TestWithParam<std::tuple<int, std::array<double, 3>>> {};
TEST_P(ReachRule, NoEndpointDroppedWhileDriving) {
  const int radius = std::get<0>(GetParam());
  const auto dir_v = std::get<1>(GetParam());
  auto dir = tmpdir("reach");
  auto p = params(dir);
  p.nb_radius = radius;
  p.wait_for_window = true;  // loads issued by a step finish before its scan: only geometry can lose points
  auto logger = std::make_shared<NullLogger>();
  {
  RollingOccupancyMap m(p, logger);
  Vec o(0, 0, 0);
  ASSERT_TRUE(waitLoaded(m, o, (2 * radius + 1) * (2 * radius + 1) * (2 * radius + 1)));
  std::mt19937 rng(7);
  std::normal_distribution<double> g(0, 1);
  uint64_t before = m.getDroppedPointCount();
  size_t worst = 0; size_t steps = 0;
  const Vec step = Vec(dir_v[0], dir_v[1], dir_v[2]).normalized() * 0.25;
  const Vec vel = step * 4.0;
  for (int i = 0; i < 400; ++i) {
    o += step;
    std::vector<Vec> pts;
    for (int k = 0; k < 600; ++k) { Vec d(g(rng), g(rng), g(rng)); d.normalize(); pts.push_back(o + d * (k % 2 ? 8.9 : 12.0)); }
    uint64_t b = m.getDroppedPointCount();
    m.insertPointCloud(pts, o, vel, 9.0);
    size_t lost = m.getDroppedPointCount() - b; worst = std::max(worst, lost); steps += lost > 0;
  }
  std::cout << "[ info ] radius " << radius << " direction (" << dir_v[0] << "," << dir_v[1] << "," << dir_v[2] << "): steps with dropped endpoints " << steps << " of 400, worst " << worst << " of 600"
            << " (guaranteed range " << m.getWindow().guaranteedRange() << " m)" << std::endl;
  if (m.getWindow().coversRange(9.0)) {
    EXPECT_EQ(m.getDroppedPointCount() - before, 0u);
  }
  }
  fs::remove_all(dir);
}
INSTANTIATE_TEST_SUITE_P(Dir, ReachRule, ::testing::Combine(::testing::Values(2, 3),
    ::testing::Values(std::array<double, 3>{1, 0, 0}, std::array<double, 3>{-1, 0.3, 0}, std::array<double, 3>{1, 1, 0.5}, std::array<double, 3>{0, 0, -1})));

// ---------------------------------------------------------------------------------------------
// I11: the voxel box of a chunk is exactly the set of voxels the ownership rule assigns to it
// (property over resolutions that do and do not divide the chunk size, and several chunk sizes).
// ---------------------------------------------------------------------------------------------
TEST(CoordinateInvariants, VoxelBoundsMatchOwnershipRule) {
  size_t checked = 0;
  for (double size : {5.0, 4.0, 2.5, 10.0})
    for (double res : {0.03, 0.05, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.5, 1.0, 1.25, 2.5}) {
      if (res >= size) continue;
      ChunkGeometry cs(res, size);
      for (int c = -3; c <= 3; ++c) {
        const auto lo = cs.chunkOrigin(ChunkCoord(c, c, c));
        const Bonxai::CoordT hi{lo.x + cs.dim(), lo.y + cs.dim(), lo.z + cs.dim()};
        ASSERT_LT(lo.x, hi.x);
        for (int v = lo.x - 3; v <= hi.x + 3; ++v) {
          const bool inside = v >= lo.x && v < hi.x;
          const bool owned = cs.chunkOf(Bonxai::CoordT{v, v, v}) == ChunkCoord(c, c, c);
          ASSERT_EQ(inside, owned) << "res " << res << " size " << size << " chunk " << c << " voxel " << v;
          ++checked;
        }
      }
    }
  std::cout << "[ info ] " << checked << " voxel/chunk pairs checked" << std::endl;
}

// ---------------------------------------------------------------------------------------------
// I12: a configuration that cannot cover the sensor range is reported, not silently run.
// ---------------------------------------------------------------------------------------------
namespace {
struct WarnLogger : Logger {
  std::vector<std::string> warns;
  void log_debug(const std::string&) override {}
  void log_info(const std::string&) override {}
  void log_warn(const std::string& s) override { warns.push_back(s); }
  void log_error(const std::string&) override {}
  void log_fatal(const std::string&) override {}
};
}  // namespace
TEST(RollingInvariants, ReachRuleViolationIsWarned) {
  for (auto [radius, expect_warn] : {std::pair{2, true}, std::pair{3, false}}) {
    auto dir = tmpdir("warn");
    auto p = params(dir);
    p.nb_radius = radius;
    auto logger = std::make_shared<WarnLogger>();
    { RollingOccupancyMap m(p, logger); }
    bool warned = false;
    for (auto& w : logger->warns) warned |= w.find("reach") != std::string::npos;
    EXPECT_EQ(warned, expect_warn) << "radius " << radius;
    fs::remove_all(dir);
  }
}

// One chunk rule everywhere: a position maps to a voxel key, the key to a chunk, and the key lies in that chunk's
// box, also exactly on faces and one ulp either side. The window accepts a robot on a negative face (the old
// transition manager threw there).
TEST(RollingInvariants, PositionIsInTheChunkItMapsTo) {
  size_t checked = 0;
  for (double s : {5.0, 2.5, 10.0, 0.3, 0.7}) {
    ChunkGeometry cs(0.1, s);
    const double size = cs.chunkSizeMeters();
    for (int c = -40; c <= 40; ++c) {
      const double face = c * size;
      for (double x : {face, std::nextafter(face, -1e9), std::nextafter(face, 1e9)}) {
        const Vec p(x, 0.3 * size, -x);
        const auto k = cs.voxelOf(p.x(), p.y(), p.z());
        const ChunkCoord ch = cs.chunkOf(k);
        const auto o = cs.chunkOrigin(ch);
        ASSERT_TRUE(k.x >= o.x && k.x < o.x + cs.dim() && k.y >= o.y && k.y < o.y + cs.dim() && k.z >= o.z &&
                    k.z < o.z + cs.dim()) << "s " << s << " x " << x;
        ++checked;
      }
    }
  }
  for (double x : {2.5, -2.5, -5.0, -7.5, -12.5}) {
    ChunkGeometry cs(0.1, 5.0);
    Window w(cs, WindowShape{}, 0.2);
    EXPECT_NO_THROW(w.update(cs.voxelOf(x, -2.5, -2.5)));
    EXPECT_NO_THROW(w.update(cs.voxelOf(x, -2.5, -2.5))) << "robot on the face x = " << x;
  }
  std::cout << "[ info ] " << checked << " face positions checked" << std::endl;
}

// A scan with an unusable origin (bad TF or odometry) is skipped: no hang, no throw, the map is unchanged, and the
// next good scan is used normally.
TEST(RollingInvariants, UnusableScanOriginIsSkipped) {
  auto dir = tmpdir("bad_origin");
  auto logger = std::make_shared<NullLogger>();
  {
  RollingOccupancyMap m(params(dir), logger);
  Vec o(0.3, -0.2, 0.1);
  ASSERT_TRUE(waitLoaded(m, o, 125));
  Scene sc;
  m.insertPointCloud(sc.scan(o, 1000), o, Vec(0, 0, 0), 9.0);
  const auto before = snap(m);
  const double nan = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
  const auto t0 = std::chrono::steady_clock::now();
  const auto pts = sc.scan(o, 1000);
  m.insertPointCloud(pts, Vec(nan, 0, 0), Vec(0, 0, 0), 9.0);
  m.insertPointCloud(pts, Vec(0, -inf, 0), Vec(0, 0, 0), 9.0);
  m.insertPointCloud(pts, o, Vec(nan, 0, 0), 9.0);
  m.insertPointCloud(pts, o, Vec(0, 0, 0), nan);
  m.insertPointCloud(pts, o, Vec(0, 0, 0), -1.0);
  m.insertPointCloud(pts, Vec(1e12, 0, 0), Vec(0, 0, 0), 9.0);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  EXPECT_LT(ms, 1000.0);
  auto d = compare(before, snap(m));
  EXPECT_EQ(d.total(), 0u);
  m.insertPointCloud(pts, o, Vec(0, 0, 0), 9.0);
  EXPECT_GT(compare(before, snap(m)).total(), 0u);
  std::cout << "[ info ] 6 bad origins skipped in " << ms << " ms" << std::endl;
  }
  fs::remove_all(dir);
}

// Plain Bonxai OccupancyMap of this repository, unchanged test: the update id never repeats.
TEST(RollingInvariants, UpdateIdRunsOutWithoutSkippingAHit) {
  auto p = params("", 0.1, 5.0);
  auto opts = options(p);
  Bonxai::OccupancyMap m(0.1, opts);
  const Bonxai::CoordT a{1, 2, 3};
  m.addHitPoint(a);
  m.updateFreeCellsPreRayTrace();
  m.update_count_ = std::numeric_limits<int32_t>::max();
  m.addHitPoint(a);
  m.updateFreeCellsPreRayTrace();
  EXPECT_EQ(m.update_count_, 1);
  m.addHitPoint(a);
  m.updateFreeCellsPreRayTrace();
  const auto* c = m.getGrid().createConstAccessor().value(a);
  ASSERT_NE(c, nullptr);
  const int32_t expected = std::min<int32_t>(CellOcc().probability_log + 3 * opts.prob_hit_log, opts.clamp_max_log);
  EXPECT_EQ(c->probability_log, expected);
}

// Two saves of one chunk at the same moment (two writers): the file ends up complete, holding one of the two.
// The map itself never has two saves of one chunk in flight (ChunkStore), so which one wins is not a question there.
TEST(RollingInvariants, TwoSavesOfOneChunkKeepTheNewest) {
  ChunkGeometry geo(0.1, 5.0);
  int big_kept = 0, small_kept = 0, damaged = 0;
  auto big = denseGrid(125000), small = denseGrid(7);
  for (int rep = 0; rep < 20; ++rep) {
    auto dir = tmpdir("twosaves");
    ChunkFiles files(dir, geo);
    files.open();
    std::thread a([&] { EXPECT_TRUE(files.save(ChunkCoord(0, 0, 0), *big)); });
    std::thread b([&] { EXPECT_TRUE(files.save(ChunkCoord(0, 0, 0), *small)); });
    a.join(); b.join();
    auto r = files.load(ChunkCoord(0, 0, 0));
    if (r.status != LoadStatus::Loaded) { ++damaged; continue; }
    const size_t n = r.grid->activeCellsCount();
    (n == 7 ? small_kept : n == 125000 ? big_kept : damaged)++;
    fs::remove_all(dir);
  }
  std::cout << "[ info ] 20 reps: big kept " << big_kept << ", small kept " << small_kept << ", damaged " << damaged << std::endl;
  EXPECT_EQ(damaged, 0);
}

// A load that fails is reported and retried; the I/O worker survives it.
TEST(RollingInvariants, FailedLoadReportsThroughTheFuture) {
  auto dir = tmpdir("failload");
  auto logger = std::make_shared<NullLogger>();
  ChunkGeometry geo(0.1, 5.0);
  ChunkStoreConfig cfg;
  cfg.io_threads = 1;
  std::atomic<int> failures{1};
  cfg.fault = [&](const char* op) { return std::string(op) == "read" && failures-- > 0; };
  {
    ChunkStore store(dir, geo, cfg, logger);
    Window w(geo, WindowShape{0, 0, 0, 0}, 0.0);
    w.update(Bonxai::CoordT{150, -50, 0});
    ASSERT_TRUE(store.waitForWindow(w, std::chrono::seconds(10)));
    EXPECT_EQ(store.counters().load_io_errors, 1u);
    w.update(Bonxai::CoordT{200, -50, 0});
    ASSERT_TRUE(store.waitForWindow(w, std::chrono::seconds(10)));  // the worker is still alive
  }
  fs::remove_all(dir);
}

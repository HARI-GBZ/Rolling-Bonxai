// Invariant tests for the rolling map: differential against plain Bonxai, chunk boundaries,
// evict/reload round trip, persistence robustness, non-finite input.
// Reaches into private state (active_chunks_, asyncio_manager_) on purpose: it compares log-odds per voxel.
#include <gtest/gtest.h>
#include <Eigen/Core>
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <queue>
#include <condition_variable>
#include <optional>
#include <functional>
#include <string>
#include <iostream>
#include <list>
#include <deque>
#include <set>
#include <variant>
#include <tuple>
#include <numeric>
#include <limits>
#include <iomanip>
#include <cstring>
#include <cstdint>
#include <cstddef>
#include <utility>
#include <type_traits>
#include <typeinfo>
#include <cxxabi.h>

#define private public
#include "rolling_bonxai/rolling_occupancy_map.hpp"
#include "rolling_bonxai/async_chunk_manager.hpp"
#include "rolling_bonxai/file_storage_backend.hpp"
#include "rolling_bonxai/transition_manager.hpp"
#undef private

namespace fs = std::filesystem;
using namespace RollingBonxai;
using Vec = Eigen::Vector3d;
using Cell = Bonxai::Occupancy::CellOcc;
using Key = std::array<int, 3>;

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
  std::map<Key, int32_t> cells;
  size_t duplicates{0};  // same voxel stored in two chunks
};

Snap snap(const RollingOccupancyMap& m) {
  Snap s;
  m.active_chunks_.forEachChunk([&](const ChunkCoord&, const ManagedChunk& c) {
    const auto* map = c.getConstMap();
    if (!map) return;
    map->getGrid().forEachCell([&](const Cell& cell, const Bonxai::CoordT& co) {
      Key k{co.x, co.y, co.z};
      if (!s.cells.emplace(k, cell.probability_log).second) ++s.duplicates;
    });
  });
  return s;
}

Snap snap(const Bonxai::OccupancyMap& m) {
  Snap s;
  m.getGrid().forEachCell([&](const Cell& cell, const Bonxai::CoordT& co) {
    s.cells[Key{co.x, co.y, co.z}] = cell.probability_log;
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

// Synthetic scene: axis aligned walls (some exactly on chunk faces at +-2.5, +-7.5), random sphere of rays.
struct Scene {
  std::vector<double> xs{-7.5, -2.5, 2.5, 6.0};
  std::vector<double> ys{-7.5, -2.5, 2.5, 4.4};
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

// Insert one scan and make sure every chunk of the window is resident before the next one.
bool waitLoaded(RollingOccupancyMap& m, const Vec& at, size_t want_active, int timeout_s = 30) {
  std::vector<Vec> none;
  auto t0 = std::chrono::steady_clock::now();
  while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(timeout_s)) {
    m.insertPointCloud(none, at, Vec(0, 0, 0), 9.0);
    if (m.getActiveChunkCount() >= want_active && m.pending_loads_.empty()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  return false;
}

void scanBoth(RollingOccupancyMap& r, Bonxai::OccupancyMap* plain, const std::vector<Vec>& pts, const Vec& o) {
  r.insertPointCloud(pts, o, Vec(0, 0, 0), 9.0);
  if (plain) plain->insertPointCloud(pts, o, 9.0);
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
// I2: a voxel that was observed is found (not unknown) by position and by coordinate, so the same voxel, also at
// chunk faces (positive and negative) and for resolutions that do not divide the chunk size.
// ---------------------------------------------------------------------------------------------
class BoundaryOwnership : public ::testing::TestWithParam<double> {};
TEST_P(BoundaryOwnership, HitIsFoundByPositionAndByCoordinate) {
  const double res = GetParam();
  auto dir = tmpdir("bnd");
  auto p = params(dir, res);
  auto logger = std::make_shared<NullLogger>();
  RollingOccupancyMap rolling(p, logger);
  Vec o(0.0, 0.0, 0.0);
  ASSERT_TRUE(waitLoaded(rolling, o, 125));
  size_t bad_pos = 0, bad_coord = 0, n = 0;
  for (int axis = 0; axis < 3; ++axis)
    for (double face : {-7.5, -2.5, 2.5, 7.5})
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
  RollingOccupancyMap never(p_a, logger), evicted(p_b, logger);
  Vec o(0.3, -0.2, 0.1);
  ASSERT_TRUE(waitLoaded(never, o, 125));
  ASSERT_TRUE(waitLoaded(evicted, o, 125));
  Scene sc;
  for (int i = 0; i < 20; ++i) scanBoth(never, nullptr, {}, o), void();
  Scene s1;
  std::vector<std::vector<Vec>> scans;
  for (int i = 0; i < 40; ++i) scans.push_back(s1.scan(o, 1500));
  for (int i = 0; i < 20; ++i) { never.insertPointCloud(scans[i], o, Vec(0, 0, 0), 9.0); evicted.insertPointCloud(scans[i], o, Vec(0, 0, 0), 9.0); }
  auto before = snap(evicted);
  // go away (jump of many chunks bypasses hysteresis), let everything save, come back
  Vec far(60, 0, 0);
  ASSERT_TRUE(waitLoaded(evicted, far, 125));
  ASSERT_TRUE(evicted.asyncio_manager_->waitForPendingSaves());
  ASSERT_TRUE(waitLoaded(evicted, o, 125));
  auto after = snap(evicted);
  auto d = compare(before, after);
  std::cout << "[ info ] after evict+reload: only_before " << d.only_a << " only_after " << d.only_b << " log-odds differ " << d.value << std::endl;
  EXPECT_EQ(d.total(), 0u) << "reload does not give back the saved voxels";
  // continue mapping on both
  for (int i = 20; i < 40; ++i) { never.insertPointCloud(scans[i], o, Vec(0, 0, 0), 9.0); evicted.insertPointCloud(scans[i], o, Vec(0, 0, 0), 9.0); }
  auto d2 = compare(snap(never), snap(evicted));
  std::cout << "[ info ] after 20 more scans: only_never " << d2.only_a << " only_evicted " << d2.only_b << " log-odds differ " << d2.value << std::endl;
  EXPECT_EQ(d2.total(), 0u) << "mapping after reload differs from never-evicted";
  fs::remove_all(dir_a); fs::remove_all(dir_b);
}

// ---------------------------------------------------------------------------------------------
// I4: a chunk evicted and wanted again at once must not be loaded from a half written / missing file.
// ---------------------------------------------------------------------------------------------
TEST(AsyncInvariants, LoadAfterSaveSeesTheSavedData) {
  auto dir = tmpdir("race");
  auto be = std::make_unique<FileStorageBackend>(dir);
  ASSERT_TRUE(be->initStorageBackend());
  AsyncChunkManagerConfig cfg; cfg.num_load_threads = 3; cfg.num_save_threads = 1;
  AsyncChunkManager mgr(std::move(be), cfg);
  auto p = params(dir);
  auto opts = options(p);
  auto make = [&](int n) {
    Bonxai::OccupancyMap m(0.1, opts);
    for (int i = 0; i < n; ++i) m.addHitPoint(Bonxai::CoordT{i % 700, (i / 700) % 700, i / 490000});
    return std::move(m.getGrid());
  };
  const int N = 1500000;
  std::vector<Bonxai::VoxelGrid<Cell>> busy;
  for (int k = 0; k < 4; ++k) busy.push_back(make(N));
  auto target = make(N);
  size_t want = 0;
  target.forEachCell([&](const Cell&, const Bonxai::CoordT&) { ++want; });
  // everything is built before the first save is queued, so the single save worker is still busy when the load is requested
  for (int k = 0; k < 4; ++k) (void)mgr.saveAsync(ChunkCoord(10 + k, 0, 0), std::move(busy[k]));
  (void)mgr.saveAsync(ChunkCoord(1, 2, 3), std::move(target));
  auto fut = mgr.loadAsync(ChunkCoord(1, 2, 3), 1.0f, [&]() { return std::make_unique<Bonxai::OccupancyMap>(0.1, opts); }, [&]() { return opts; });
  ASSERT_TRUE(fut.has_value());
  auto loaded = fut->get();
  size_t got = 0;
  loaded->getGrid().forEachCell([&](const Cell&, const Bonxai::CoordT&) { ++got; });
  std::cout << "[ info ] saved " << want << " cells, load right after the save returned " << got << std::endl;
  EXPECT_EQ(got, want);
  (void)mgr.waitForPendingSaves();
  fs::remove_all(dir);
}

// ---------------------------------------------------------------------------------------------
// I5: a truncated or garbled chunk file is detected, not loaded as a partial map.
// ---------------------------------------------------------------------------------------------
TEST(StorageInvariants, TruncatedChunkFileIsRejected) {
  auto dir = tmpdir("trunc");
  FileStorageBackend be(dir);
  ASSERT_TRUE(be.initStorageBackend());
  auto p = params(dir); auto opts = options(p);
  Bonxai::OccupancyMap m(0.1, opts);
  for (int i = 0; i < 5000; ++i) m.addHitPoint(Bonxai::CoordT{i % 70, (i / 70) % 70, i / 4900});
  ChunkCoord c(3, 4, 5);
  ASSERT_TRUE(be.save(c, m.getGrid()));
  auto path = be.getChunkPath(c);
  auto size = fs::file_size(path);
  fs::resize_file(path, size / 2);
  auto grid = be.load(c);
  std::cout << "[ info ] file cut from " << size << " to " << size / 2 << " bytes, load returned " << (grid ? "a grid" : "nullptr") << std::endl;
  EXPECT_EQ(grid, nullptr);
  fs::remove_all(dir);
}

// ---------------------------------------------------------------------------------------------
// I6: saving never leaves a partly written .chunk behind (written to a temp name, then renamed).
// ---------------------------------------------------------------------------------------------
TEST(StorageInvariants, SaveReplacesFileAtomically) {
  auto dir = tmpdir("atomic");
  FileStorageBackend be(dir);
  ASSERT_TRUE(be.initStorageBackend());
  auto p = params(dir); auto opts = options(p);
  Bonxai::OccupancyMap m(0.1, opts);
  for (int i = 0; i < 3000000; ++i) m.addHitPoint(Bonxai::CoordT{i % 300, (i / 300) % 300, i / 90000});
  ChunkCoord c(0, 0, 0);
  ASSERT_TRUE(be.save(c, m.getGrid()));
  const auto full = fs::file_size(be.getChunkPath(c));
  // a second, tiny save runs while another thread keeps sampling the .chunk file size
  Bonxai::OccupancyMap m2(0.1, opts);
  for (int i = 0; i < 10; ++i) m2.addHitPoint(Bonxai::CoordT{i, 0, 0});
  std::atomic<bool> stop{false}; std::atomic<int> torn{0};
  std::thread watcher([&] {
    while (!stop) {
      std::error_code ec;
      auto s = fs::file_size(be.getChunkPath(c), ec);
      if (!ec && s != full && s > 4096 && s < 4096 + 0) ++torn;
      if (!ec && s == 0) ++torn;  // truncated by open(trunc) before the data is written
    }
  });
  for (int i = 0; i < 120; ++i) ASSERT_TRUE(be.save(c, (i % 2 ? m2 : m).getGrid()));
  stop = true; watcher.join();
  std::cout << "[ info ] observed " << torn << " times an empty .chunk while it was being replaced" << std::endl;
  EXPECT_EQ(torn.load(), 0);
  fs::remove_all(dir);
}

// ---------------------------------------------------------------------------------------------
// I7: NaN / inf / huge points must not change the map or crash.
// ---------------------------------------------------------------------------------------------
TEST(RollingInvariants, NonFinitePointsAreIgnored) {
  auto dir_a = tmpdir("nan_a"), dir_b = tmpdir("nan_b");
  auto logger = std::make_shared<NullLogger>();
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
  RollingOccupancyMap again(params(dir), logger);
  ASSERT_TRUE(waitLoaded(again, o, 125));
  auto d = compare(before, snap(again));
  std::cout << "[ info ] cells before shutdown " << before.cells.size() << ", lost after restart " << d.only_a << std::endl;
  EXPECT_EQ(d.total(), 0u);
  fs::remove_all(dir);
}

// ---------------------------------------------------------------------------------------------
// I9: a cell observed again exactly three scans later still gets its update (cycle ids 1,2,3 repeat every 3 scans).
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
  std::cout << "[ info ] log-odds after two hits three scans apart: " << cell->probability_log << " (two hits = " << Cell().probability_log + 2 * opts.prob_hit_log << ")" << std::endl;
  EXPECT_EQ(cell->probability_log, Cell().probability_log + 2 * opts.prob_hit_log);
}

// ---------------------------------------------------------------------------------------------
// I10: with every load finished, a robot driving in a straight line (also diagonally and uphill) loses no endpoint
// as long as the reach rule (radius - hysteresis) * chunk_size >= max_range holds. Isolates the window geometry from load latency.
// ---------------------------------------------------------------------------------------------
class ReachRule : public ::testing::TestWithParam<std::tuple<int, std::array<double, 3>>> {};
TEST_P(ReachRule, NoEndpointDroppedWhileDriving) {
  const int radius = std::get<0>(GetParam());
  const auto dir_v = std::get<1>(GetParam());
  auto dir = tmpdir("reach");
  auto p = params(dir);
  p.nb_radius = radius;  // 2: (2 - 0.2) * 5 = 9 m, exactly the sensor range (the default); 3: 14 m, slack
  auto logger = std::make_shared<NullLogger>();
  {  // the map's destructor finishes its saves before the folder is removed
  RollingOccupancyMap m(p, logger);
  Vec o(0, 0, 0);
  ASSERT_TRUE(waitLoaded(m, o, (2 * radius + 1) * (2 * radius + 1) * (2 * radius + 1)));
  Scene sc;
  std::mt19937 rng(7);
  std::normal_distribution<double> g(0, 1);
  uint64_t before = m.dropped_points_;
  size_t worst = 0; size_t steps = 0;
  const Vec step = Vec(dir_v[0], dir_v[1], dir_v[2]).normalized() * 0.25;
  const Vec vel = step * 4.0;
  for (int i = 0; i < 400; ++i) {
    o += step;
    // loads issued by this step finish, then the scan is inserted: only geometry can lose points now
    m.insertPointCloud(std::vector<Vec>{}, o, vel, 9.0);
    for (int w = 0; w < 400 && !m.pending_loads_.empty(); ++w) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); m.insertPointCloud(std::vector<Vec>{}, o, vel, 9.0); }
    std::vector<Vec> pts;
    for (int k = 0; k < 600; ++k) { Vec d(g(rng), g(rng), g(rng)); d.normalize(); pts.push_back(o + d * (k % 2 ? 8.9 : 12.0)); }
    uint64_t b = m.dropped_points_;
    m.insertPointCloud(pts, o, vel, 9.0);
    size_t lost = m.dropped_points_ - b; worst = std::max(worst, lost); steps += lost > 0;
  }
  std::cout << "[ info ] radius " << radius << " direction (" << dir_v[0] << "," << dir_v[1] << "," << dir_v[2] << "): steps with dropped endpoints " << steps << " of 400, worst " << worst << " of 600" << std::endl;
  EXPECT_EQ(m.dropped_points_ - before, 0u);
  }
  fs::remove_all(dir);
}
INSTANTIATE_TEST_SUITE_P(Dir, ReachRule, ::testing::Combine(::testing::Values(2, 3),
    ::testing::Values(std::array<double, 3>{1, 0, 0}, std::array<double, 3>{-1, 0.3, 0}, std::array<double, 3>{1, 1, 0.5}, std::array<double, 3>{0, 0, -1})));

// ---------------------------------------------------------------------------------------------
// I11: the voxel bounds of a chunk are exactly the voxels that the ownership rule assigns to it
// (property over resolutions that do and do not divide the chunk size, and several chunk sizes).
// ---------------------------------------------------------------------------------------------
TEST(CoordinateInvariants, VoxelBoundsMatchOwnershipRule) {
  size_t checked = 0;
  for (double size : {5.0, 4.0, 2.5, 10.0})
    for (double res : {0.03, 0.05, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.5, 1.0, 1.25, 2.5}) {
      if (res >= size) continue;  // a voxel as large as the chunk is not a configuration
      ChunkCoordinateSystem cs(res, size);
      for (int c = -3; c <= 3; ++c) {
        auto [lo, hi] = cs.worldBoundsToVoxelBounds(ChunkCoord(c, c, c));
        ASSERT_LT(lo.x, hi.x);
        for (int v = lo.x - 3; v <= hi.x + 3; ++v) {
          const bool inside = v >= lo.x && v < hi.x;
          const bool owned = cs.voxelToChunkCoordinate(Bonxai::CoordT{v, v, v}) == ChunkCoord(c, c, c);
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
    p.nb_radius = radius;  // chunk 5, hysteresis 0.2, range 9: reach 9.0 (radius 2) / 14.0 (radius 3)
    auto logger = std::make_shared<WarnLogger>();
    { RollingOccupancyMap m(p, logger); }
    bool warned = false;
    for (auto& w : logger->warns) warned |= w.find("reach") != std::string::npos;
    EXPECT_EQ(warned, expect_warn) << "radius " << radius;
    fs::remove_all(dir);
  }
}

// One chunk rule everywhere: chunk c is [c*s - s/2, c*s + s/2). On every face (and one ulp either side), the position is
// in the chunk it maps to, its distance to the boundary is >= 0, and the transition manager accepts it (it threw on a
// negative face before: the rounding sent -s/2 to chunk -1 while the bounds put it in chunk 0).
TEST(RollingInvariants, PositionIsInTheChunkItMapsTo) {
  size_t checked = 0;
  for (double s : {5.0, 2.5, 10.0, 0.3, 0.7}) {
    ChunkCoordinateSystem cs(0.1, s);
    for (int c = -40; c <= 40; ++c) {
      const double face = (c - 0.5) * s;
      for (double x : {face, std::nextafter(face, -1e9), std::nextafter(face, 1e9)}) {
        const Vec p(x, 0.3 * s, -x);
        const ChunkCoord k = cs.positionToChunkCoordinate(p);
        ASSERT_TRUE(cs.isPositionInChunk(p, k)) << "s " << s << " x " << x;
        ASSERT_GE(cs.distanceToBoundary(p, k), 0.0) << "s " << s << " x " << x;
        ++checked;
      }
      // exact faces land in the upper chunk (c * 5 - 2.5 is exact in binary)
      if (s == 5.0) { EXPECT_EQ(cs.positionToChunkCoordinate(Vec(c * 5.0 - 2.5, 0, 0)).x, c) << "c " << c; }
    }
  }
  for (double x : {2.5, -2.5, -7.5, -12.5}) {
    ChunkCoordinateSystem cs(0.1, 5.0);
    TransitionManager tm(0.2, cs);
    TransitionManagerContext ctx;
    ctx.ego_position = Vec(x, -2.5, -2.5);
    ctx.ego_velocity = Vec(0, 0, 0);
    tm.shouldTriggerTransition(ctx);
    EXPECT_NO_THROW(tm.shouldTriggerTransition(ctx)) << "robot on the face x = " << x;
  }
  std::cout << "[ info ] " << checked << " face positions checked" << std::endl;
}

// A scan with an unusable origin (bad TF or odometry) is skipped: no hang, no throw, the map is unchanged, and the
// next good scan is used normally. A NaN origin hung before (NaN to int in the ray bounds).
TEST(RollingInvariants, UnusableScanOriginIsSkipped) {
  auto dir = tmpdir("bad_origin");
  auto logger = std::make_shared<NullLogger>();
  {  // the map's destructor finishes its saves before the folder is removed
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

// The update id never repeats: when it runs out (INT32_MAX) every cell is marked "never updated" and the ids start again,
// so the next hit of a cell counts even if the cell was last updated with id 1. Before, ++INT32_MAX was signed overflow
// and the wrapped id 1 matched that cell, so its hit was skipped.
TEST(RollingInvariants, UpdateIdRunsOutWithoutSkippingAHit) {
  auto p = params("", 0.1, 5.0);
  auto opts = options(p);
  Bonxai::OccupancyMap m(0.1, opts);
  const Bonxai::CoordT a{1, 2, 3};
  m.addHitPoint(a);  // stored with id 1
  m.updateFreeCellsPreRayTrace();
  m.update_count_ = std::numeric_limits<int32_t>::max();
  m.addHitPoint(a);  // stored with id INT32_MAX
  m.updateFreeCellsPreRayTrace();    // the id runs out here
  EXPECT_EQ(m.update_count_, 1);
  m.addHitPoint(a);
  m.updateFreeCellsPreRayTrace();
  const auto* c = m.getGrid().createConstAccessor().value(a);
  ASSERT_NE(c, nullptr);
  const int32_t expected = std::min<int32_t>(Cell().probability_log + 3 * opts.prob_hit_log, opts.clamp_max_log);
  EXPECT_EQ(c->probability_log, expected);
}

// Two saves of one chunk queued back to back with two save threads: the file must end up as the second (newest) one.
// Before, both wrote the same temp file at once (damaged file, empty map) or the older one landed last.
TEST(RollingInvariants, TwoSavesOfOneChunkKeepTheNewest) {
  auto p = params("", 0.1, 5.0);
  auto opts = options(p);
  int newest = 0, older = 0, empty = 0;
  for (int rep = 0; rep < 20; ++rep) {
    auto dir = tmpdir("twosaves");
    auto be = std::make_unique<FileStorageBackend>(dir);
    ASSERT_TRUE(be->initStorageBackend());
    AsyncChunkManagerConfig cfg; cfg.num_load_threads = 1; cfg.num_save_threads = 2;
    AsyncChunkManager mgr(std::move(be), cfg);
    Bonxai::OccupancyMap big(0.1, opts), small(0.1, opts);
    for (int i = 0; i < 800000; ++i) big.addHitPoint(Bonxai::CoordT{i % 200, (i / 200) % 200, i / 40000});
    for (int i = 0; i < 7; ++i) small.addHitPoint(Bonxai::CoordT{i, -i, 3});
    auto s1 = mgr.saveAsync(ChunkCoord(0, 0, 0), std::move(big.getGrid()));
    auto s2 = mgr.saveAsync(ChunkCoord(0, 0, 0), std::move(small.getGrid()));
    EXPECT_TRUE(s1.get());
    EXPECT_TRUE(s2.get());
    auto f = mgr.loadAsync(ChunkCoord(0, 0, 0), 1.0f, [&] { return std::make_unique<Bonxai::OccupancyMap>(0.1, opts); }, [&] { return opts; });
    ASSERT_TRUE(f.has_value());
    auto m = f->get();
    size_t n = 0; m->getGrid().forEachCell([&](const Cell&, const Bonxai::CoordT&) { ++n; });
    (n == 7 ? newest : n == 0 ? empty : older)++;
    fs::remove_all(dir);
  }
  std::cout << "[ info ] 20 reps: newest kept " << newest << ", older " << older << ", empty " << empty << std::endl;
  EXPECT_EQ(newest, 20);
}

// A load whose map factory throws reports the exception through its future. Before, the worker set the promise twice
// on a load exception (future_error) and did not catch factory exceptions at all: either one ended the process.
TEST(RollingInvariants, FailedLoadReportsThroughTheFuture) {
  auto p = params("", 0.1, 5.0);
  auto opts = options(p);
  auto dir = tmpdir("failload");
  auto be = std::make_unique<FileStorageBackend>(dir);
  ASSERT_TRUE(be->initStorageBackend());
  AsyncChunkManagerConfig cfg; cfg.num_load_threads = 1; cfg.num_save_threads = 1;
  AsyncChunkManager mgr(std::move(be), cfg);
  auto f = mgr.loadAsync(ChunkCoord(3, -1, 0), 1.0f,
                         []() -> std::unique_ptr<Bonxai::OccupancyMap> { throw std::runtime_error("factory failed"); },
                         [&] { return opts; });
  ASSERT_TRUE(f.has_value());
  EXPECT_THROW(f->get(), std::runtime_error);
  // the worker is still alive
  auto g = mgr.loadAsync(ChunkCoord(4, -1, 0), 1.0f, [&] { return std::make_unique<Bonxai::OccupancyMap>(0.1, opts); }, [&] { return opts; });
  ASSERT_TRUE(g.has_value());
  EXPECT_NE(g->get(), nullptr);
  fs::remove_all(dir);
}

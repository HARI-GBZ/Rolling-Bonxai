// Adversarial review tests for the audit/invariants branch: transition manager properties, storage truncation,
// concurrent saves of one chunk, randomised differential vs plain Bonxai with eviction, evict/reload storms,
// update-id wrap. Compiles against 2991a65 too with -DREVIEW_BASE (branch-only parts left out).
#include <gtest/gtest.h>
#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <thread>
#include <vector>

#define private public
#define protected public
#include "rolling_bonxai/rolling_occupancy_map.hpp"
#include "rolling_bonxai/async_chunk_manager.hpp"
#include "rolling_bonxai/file_storage_backend.hpp"
#include "rolling_bonxai/transition_manager.hpp"
#undef private
#undef protected

namespace fs = std::filesystem;
using namespace RollingBonxai;
using Vec = Eigen::Vector3d;
using Cell = Bonxai::Occupancy::CellOcc;
using Key = std::array<int, 3>;

namespace {

struct NullLogger : Logger {
  void log_debug(const std::string&) override {}
  void log_info(const std::string&) override {}
  void log_warn(const std::string&) override {}
  void log_error(const std::string&) override {}
  void log_fatal(const std::string&) override {}
};

std::string tmpdir(const std::string& tag) {
  auto p = fs::temp_directory_path() / ("rb_rev_" + tag + "_" + std::to_string(::getpid()) + "_" +
                                        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::remove_all(p);
  return p.string();
}

RollingOccupancyMap::AllParameters params(const std::string& dir, double res, double chunk, int radius, double range) {
  RollingOccupancyMap::AllParameters p;
  p.map_params.resolution = res;
  p.map_params.occupancy_threshold = 0.5;
  p.map_params.sensor_max_range = range;
  p.map_params.sensor_hit = 0.7;
  p.map_params.sensor_miss = 0.4;
  p.map_params.sensor_min = 0.12;
  p.map_params.sensor_max = 0.97;
  p.chunk_size = chunk;
  p.hysteresis_ratio = 0.2;
  p.nb_radius = radius;
  p.full_save_folder_path = dir;
  p.asyncio.enable_io = true;
  return p;
}

// same float path as RollingOccupancyMap::buildFactories
Bonxai::Occupancy::OccupancyOptions options(const RollingOccupancyMap::AllParameters& p) {
  Bonxai::Occupancy::OccupancyOptions o;
  o.prob_hit_log = Bonxai::Occupancy::logods(static_cast<float>(p.map_params.sensor_hit));
  o.prob_miss_log = Bonxai::Occupancy::logods(static_cast<float>(p.map_params.sensor_miss));
  o.clamp_min_log = Bonxai::Occupancy::logods(static_cast<float>(p.map_params.sensor_min));
  o.clamp_max_log = Bonxai::Occupancy::logods(static_cast<float>(p.map_params.sensor_max));
  o.occupancy_threshold_log = Bonxai::Occupancy::logods(static_cast<float>(p.map_params.occupancy_threshold));
  return o;
}

struct Snap { std::map<Key, int32_t> cells; size_t duplicates{0}; };
void add(Snap& s, const Bonxai::VoxelGrid<Cell>& g) {
  g.forEachCell([&](const Cell& c, const Bonxai::CoordT& co) {
    if (!s.cells.emplace(Key{co.x, co.y, co.z}, c.probability_log).second) ++s.duplicates;
  });
}
Snap snap(const RollingOccupancyMap& m) {
  Snap s;
  m.active_chunks_.forEachChunk([&](const ChunkCoord&, const ManagedChunk& c) { if (c.getConstMap()) add(s, c.getConstMap()->getGrid()); });
  return s;
}
// every .chunk file in a save folder
Snap snapDisk(const std::string& dir) {
  Snap s;
  FileStorageBackend be(dir);
  for (auto& e : fs::directory_iterator(dir)) {
    if (!e.is_directory()) continue;
    int x, y, z;
    if (std::sscanf(e.path().filename().c_str(), "%d_%d_%d", &x, &y, &z) != 3) continue;
    auto g = be.load(ChunkCoord(x, y, z));
    if (g) add(s, *g);
  }
  return s;
}
struct Diff { size_t only_a{0}, only_b{0}, value{0}; size_t total() const { return only_a + only_b + value; } };
Diff compare(const Snap& a, const Snap& b) {
  Diff d;
  for (auto& [k, v] : a.cells) { auto it = b.cells.find(k); if (it == b.cells.end()) ++d.only_a; else if (it->second != v) ++d.value; }
  for (auto& [k, v] : b.cells) if (!a.cells.count(k)) ++d.only_b;
  return d;
}

// feed empty scans until no load is pending
bool settle(RollingOccupancyMap& m, const Vec& at, double range, int timeout_s = 60) {
  auto t0 = std::chrono::steady_clock::now();
  std::vector<Vec> none;
  do {
    m.insertPointCloud(none, at, Vec(0, 0, 0), range);
    if (m.pending_loads_.empty()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  } while (std::chrono::steady_clock::now() - t0 < std::chrono::seconds(timeout_s));
  return false;
}

double refCentre(const TransitionManager& tm, int axis, double chunk) {
  auto r = tm.getRefChunkCoord();
  return (axis == 0 ? r.x : axis == 1 ? r.y : r.z) * chunk;
}

}  // namespace

// ------------------------------------------------------------------------------------------------
// TM1: jitter whose spread is smaller than the hysteresis zone, anywhere (faces, edges, corners),
// moves the reference at most once per axis: no load/evict thrash.
// ------------------------------------------------------------------------------------------------
TEST(ReviewTransition, JitterBelowZoneMovesEachAxisAtMostOnce) {
  const double chunk = 10.0, hyst = 0.2, zone = chunk * hyst;
  std::mt19937 rng(1);
  std::uniform_real_distribution<double> u(-1, 1);
  int worst = 0; size_t triggers = 0, trials_moved = 0;
  for (int trial = 0; trial < 3000; ++trial) {
    ChunkCoordinateSystem cs(0.1, chunk);
    TransitionManager tm(hyst, cs);
    // centre on a face/edge/corner of chunk (0,0,0) (or a negative one), offset by up to 3 m per axis
    Vec c;
    for (int a = 0; a < 3; ++a) c[a] = (u(rng) > 0 ? 5.0 : -5.0) * (u(rng) > -0.3 ? 1 : 3) + 3.0 * u(rng);
    std::array<int, 3> moves{0, 0, 0};
    ChunkCoord prev(0, 0, 0); bool first = true;
    // drive there from the origin in 0.25 m steps (no jump), then jitter; only the jitter is counted
    for (int i = 0; i <= 200; ++i) {
      TransitionManagerContext ctx; ctx.ego_position = c * (i / 200.0); ctx.ego_velocity = Vec(0, 0, 0);
      tm.shouldTriggerTransition(ctx);
    }
    for (int i = 0; i < 400; ++i) {
      Vec p = c + Vec(u(rng), u(rng), u(rng)) * (0.49 * zone);
      TransitionManagerContext ctx; ctx.ego_position = p; ctx.ego_velocity = Vec(0, 0, 0);
      bool t = tm.shouldTriggerTransition(ctx);
      auto r = tm.getRefChunkCoord();
      if (!first) { moves[0] += r.x != prev.x; moves[1] += r.y != prev.y; moves[2] += r.z != prev.z; triggers += t; }
      prev = r; first = false;
    }
    if (moves[0] + moves[1] + moves[2] > 0) ++trials_moved;
    worst = std::max({worst, moves[0], moves[1], moves[2]});
  }
  std::cout << "[ info ] 3000 jitter trials: max reference moves on one axis " << worst << ", triggers during jitter " << triggers << ", trials where the reference moved during jitter " << trials_moved << std::endl;
  EXPECT_LE(worst, 1);
}

// ------------------------------------------------------------------------------------------------
// TM2: while driving (small steps, any direction), the reference chunk centre stays within
// (0.5 + hysteresis) * chunk + one step of the robot on every axis. This is what the documented reach rule
// (radius - hysteresis) * chunk >= max_range assumes.
// ------------------------------------------------------------------------------------------------
TEST(ReviewTransition, ReferenceLagIsBoundedPerAxis) {
  const double chunk = 5.0, hyst = 0.2, step = 0.25;
  const double bound = (0.5 + hyst) * chunk + step + 1e-9;
  std::mt19937 rng(2);
  std::normal_distribution<double> g(0, 1);
  double worst = 0; size_t bad = 0, n = 0;
  for (int trial = 0; trial < 200; ++trial) {
    ChunkCoordinateSystem cs(0.1, chunk);
    TransitionManager tm(hyst, cs);
    Vec p(g(rng) * 20, g(rng) * 20, g(rng) * 5), dir(g(rng), g(rng), 0.3 * g(rng));
    dir.normalize();
    for (int i = 0; i < 2000; ++i) {
      dir += 0.05 * Vec(g(rng), g(rng), 0.3 * g(rng)); dir.normalize();
      p += dir * step;
      TransitionManagerContext ctx; ctx.ego_position = p; ctx.ego_velocity = dir;
      tm.shouldTriggerTransition(ctx);
      for (int a = 0; a < 3; ++a) {
        double lag = std::abs(p[a] - refCentre(tm, a, chunk));
        worst = std::max(worst, lag); bad += lag > bound; ++n;
      }
    }
  }
  std::cout << "[ info ] " << n << " axis samples: worst lag " << worst << " m (bound " << bound << "), over bound " << bad << std::endl;
  EXPECT_EQ(bad, 0u);
}

// ------------------------------------------------------------------------------------------------
// TM3: driving 200 m along x on a y face with lateral noise below the zone: one transition per x chunk, no extra.
// ------------------------------------------------------------------------------------------------
TEST(ReviewTransition, DriveAlongFaceOneTransitionPerChunk) {
  const double chunk = 5.0, hyst = 0.2;
  for (double face_off : {0.0, 0.5, -0.5}) {
    ChunkCoordinateSystem cs(0.1, chunk);
    TransitionManager tm(hyst, cs);
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> u(-0.45, 0.45);
    int triggers = 0, xmoves = 0, ymoves = 0;
    ChunkCoord prev(0, 0, 0); bool first = true;
    for (int i = 0; i <= 2000; ++i) {
      Vec p(0.1 * i, 2.5 + face_off + u(rng) * chunk * hyst, 0.0);
      TransitionManagerContext ctx; ctx.ego_position = p; ctx.ego_velocity = Vec(1, 0, 0);
      bool t = tm.shouldTriggerTransition(ctx);
      auto r = tm.getRefChunkCoord();
      if (!first) { triggers += t; xmoves += r.x != prev.x; ymoves += r.y != prev.y; }
      prev = r; first = false;
    }
    std::cout << "[ info ] y face offset " << face_off << ": triggers " << triggers << ", x moves " << xmoves << ", y moves " << ymoves
              << " (40 x chunks crossed)" << std::endl;
    EXPECT_LE(triggers, 41);
    EXPECT_LE(ymoves, 1);
    EXPECT_GE(xmoves, 39);
  }
}

// ------------------------------------------------------------------------------------------------
// S1: a chunk file cut at ANY length is rejected; the full file and only the full file loads.
// ------------------------------------------------------------------------------------------------
TEST(ReviewStorage, EveryTruncationIsRejected) {
  auto dir = tmpdir("trunc_all");
  FileStorageBackend be(dir);
  ASSERT_TRUE(be.initStorageBackend());
  auto p = params(dir, 0.1, 5.0, 2, 9.0);
  Bonxai::OccupancyMap m(0.1, options(p));
  // three leaves in two root blocks, one with a single cell, also negative coordinates
  for (auto c : {Bonxai::CoordT{0, 0, 0}, Bonxai::CoordT{1, 2, 3}, Bonxai::CoordT{-9, 0, 4}, Bonxai::CoordT{-300, 5, -70}}) m.addHitPoint(c);
  ChunkCoord cc(-1, 2, -3);
  ASSERT_TRUE(be.save(cc, m.getGrid()));
  const auto path = be.getChunkPath(cc);
  std::string full;
  { std::ifstream f(path, std::ios::binary); std::stringstream ss; ss << f.rdbuf(); full = ss.str(); }
  size_t accepted = 0, partial_cells = 0;
  for (size_t len = 0; len < full.size(); ++len) {
    { std::ofstream f(path, std::ios::binary | std::ios::trunc); f.write(full.data(), static_cast<std::streamsize>(len)); }
    auto g = be.load(cc);
    if (g) { ++accepted; size_t n = 0; g->forEachCell([&](const Cell&, const Bonxai::CoordT&) { ++n; }); partial_cells += n; }
  }
  { std::ofstream f(path, std::ios::binary | std::ios::trunc); f.write(full.data(), static_cast<std::streamsize>(full.size())); }
  auto g = be.load(cc);
  size_t n = 0; if (g) g->forEachCell([&](const Cell&, const Bonxai::CoordT&) { ++n; });
  std::cout << "[ info ] file " << full.size() << " bytes: truncated lengths accepted " << accepted << " of " << full.size()
            << " (cells in accepted partial grids " << partial_cells << "), full file cells " << n << std::endl;
  EXPECT_EQ(accepted, 0u);
  EXPECT_EQ(n, 4u);
  fs::remove_all(dir);
}

// ------------------------------------------------------------------------------------------------
// S2 (API contract): two saves of the same chunk queued back to back with 2 save threads; a later load must
// return the second one. The map itself never queues two saves of one chunk (a reload waits for the save), so this
// is the AsyncChunkManager contract only.
// ------------------------------------------------------------------------------------------------
TEST(ReviewAsync, TwoSavesOfOneChunkKeepTheLatest) {
  auto p = params("", 0.1, 5.0, 2, 9.0);
  auto opts = options(p);
  int ok = 0, wrong = 0, empty = 0;
  for (int rep = 0; rep < 5; ++rep) {
    auto dir = tmpdir("twosaves");
    auto be = std::make_unique<FileStorageBackend>(dir);
    ASSERT_TRUE(be->initStorageBackend());
    AsyncChunkManagerConfig cfg; cfg.num_load_threads = 1; cfg.num_save_threads = 2;
    AsyncChunkManager mgr(std::move(be), cfg);
    Bonxai::OccupancyMap big(0.1, opts), small(0.1, opts);
    for (int i = 0; i < 800000; ++i) big.addHitPoint(Bonxai::CoordT{i % 200, (i / 200) % 200, i / 40000});
    for (int i = 0; i < 7; ++i) small.addHitPoint(Bonxai::CoordT{i, -i, 3});
    (void)mgr.saveAsync(ChunkCoord(0, 0, 0), std::move(big.getGrid()));
    (void)mgr.saveAsync(ChunkCoord(0, 0, 0), std::move(small.getGrid()));
    auto f = mgr.loadAsync(ChunkCoord(0, 0, 0), 1.0f, [&] { return std::make_unique<Bonxai::OccupancyMap>(0.1, opts); }, [&] { return opts; });
    ASSERT_TRUE(f.has_value());
    auto m = f->get();
    size_t n = 0; m->getGrid().forEachCell([&](const Cell&, const Bonxai::CoordT&) { ++n; });
    (n == 7 ? ok : n == 0 ? empty : wrong)++;
    (void)mgr.waitForPendingSaves();
    fs::remove_all(dir);
  }
  std::cout << "[ info ] 5 reps: latest kept " << ok << ", older/mixed " << wrong << ", empty (file damaged) " << empty << std::endl;
  EXPECT_EQ(ok, 5);
}

// ------------------------------------------------------------------------------------------------
// D1: randomised differential vs plain Bonxai over a trajectory that crosses chunks (evict + reload),
// negative coordinates, sources and endpoints on exact chunk faces, resolutions that do / do not divide the chunk.
// All loads are finished before each scan, and the window covers the range (radius 3), so nothing may be dropped.
// Result = every .chunk on disk after the map is destroyed (the shutdown drain) must equal plain Bonxai.
// ------------------------------------------------------------------------------------------------
class ReviewDiff : public ::testing::TestWithParam<double> {};
TEST_P(ReviewDiff, RandomTrajectoryEqualsPlainBonxai) {
  const double res = GetParam(), chunk = 2.5, range = 4.0;
  auto dir = tmpdir("rdiff");
  auto p = params(dir, res, chunk, 3, range);  // reach (3 - 0.2) * 2.5 = 7 m > 4 m
  auto logger = std::make_shared<NullLogger>();
  Bonxai::OccupancyMap plain(res, options(p));
  std::mt19937 rng(static_cast<unsigned>(res * 1000));
  std::normal_distribution<double> g(0, 1);
  std::uniform_real_distribution<double> u(0, 1);
  uint64_t dropped = 0; size_t transitions_far = 0;
  {
    RollingOccupancyMap rolling(p, logger);
    Vec o(-6.2, -3.7, -1.2);  // near negative chunk faces (exactly on them throws, see F1)
    Vec heading(-1, -0.4, 0.1); heading.normalize();
    for (int s = 0; s < 80; ++s) {
      ASSERT_TRUE(settle(rolling, o, range));
      std::vector<Vec> pts;
      for (int k = 0; k < 600; ++k) {
        Vec d(g(rng), g(rng), g(rng)); d.normalize();
        double r = u(rng) < 0.2 ? range * (1.0 + u(rng)) : 0.05 + (range - 0.1) * u(rng);
        Vec q = o + d * r;
        if (k % 7 == 0) q[k % 3] = std::round((q[k % 3] - 1.25) / chunk) * chunk + 1.25;  // exactly on a face
        if (k % 11 == 0) q[(k + 1) % 3] = std::round(q[(k + 1) % 3] / res) * res;            // exactly on a voxel edge
        pts.push_back(q);
      }
      uint64_t b = rolling.dropped_points_;
      rolling.insertPointCloud(pts, o, Vec(0, 0, 0), range);
      plain.insertPointCloud(pts, o, range);
      dropped += rolling.dropped_points_ - b;
      heading += 0.3 * Vec(g(rng), g(rng), 0.2 * g(rng)); heading.normalize();
      o += heading * 0.7;
      if (s % 20 == 19) { o = Vec(-6.2, -3.7, -1.2) + Vec(g(rng), g(rng), g(rng)) * 4; ++transitions_far; }  // jumps: evict, reload old area
      if (s % 13 == 0) for (int a = 0; a < 3; ++a) o[a] = std::round(o[a] / res) * res;                       // source on a voxel corner
    }
  }  // destructor saves dirty resident chunks
  auto disk = snapDisk(dir);
  Snap pl; add(pl, plain.getGrid());
  auto d = compare(disk, pl);
  std::cout << "[ info ] res " << res << ": dropped endpoints " << dropped << ", disk cells " << disk.cells.size() << " plain cells " << pl.cells.size()
            << " only_disk " << d.only_a << " only_plain " << d.only_b << " log-odds differ " << d.value << " duplicates " << disk.duplicates << std::endl;
  EXPECT_EQ(dropped, 0u);
  EXPECT_EQ(disk.duplicates, 0u);
  EXPECT_EQ(d.total(), 0u);
  fs::remove_all(dir);
}
INSTANTIATE_TEST_SUITE_P(Res, ReviewDiff, ::testing::Values(0.1, 0.15, 0.3, 0.07));

// ------------------------------------------------------------------------------------------------
// C1: ping-pong between two places 4 chunks apart, without waiting for saves: each visit evicts the other place
// (save) and reloads it right away. Cells are never deleted, so the number of cells seen around A must never shrink.
// ------------------------------------------------------------------------------------------------
TEST(ReviewAsync, PingPongNeverLosesCells) {
  auto dir = tmpdir("pingpong");
  auto p = params(dir, 0.1, 1.0, 1, 0.9);  // 27 chunks, tiny so I/O is quick
  p.asyncio.num_load_threads = 3; p.asyncio.num_save_threads = 1;
  auto logger = std::make_shared<NullLogger>();
  std::mt19937 rng(5);
  std::normal_distribution<double> g(0, 1);
  const Vec A(0.1, 0.2, 0.3), B(4.1, 0.2, 0.3);
  size_t last_a = 0, shrink = 0;
  {
    RollingOccupancyMap m(p, logger);
    for (int it = 0; it < 60; ++it) {
      for (int w = 0; w < 2; ++w) {
        const Vec at = w == 0 ? A : B;
        ASSERT_TRUE(settle(m, at, 0.9));
        std::vector<Vec> pts;
        for (int k = 0; k < 4000; ++k) { Vec d(g(rng), g(rng), g(rng)); d.normalize(); pts.push_back(at + d * (0.1 + 0.7 * std::abs(g(rng)) / 3)); }
        m.insertPointCloud(pts, at, Vec(0, 0, 0), 0.9);
        if (w == 0) {
          size_t n = snap(m).cells.size();
          if (n < last_a) { ++shrink; std::cout << "[ info ] iteration " << it << ": cells at A " << last_a << " -> " << n << std::endl; }
          last_a = std::max(last_a, n);
        }
      }
    }
  }
  std::cout << "[ info ] 60 ping-pongs: visits where A had fewer cells than before " << shrink << ", last " << last_a << std::endl;
  EXPECT_EQ(shrink, 0u);
  fs::remove_all(dir);
}

#ifndef REVIEW_BASE
// ------------------------------------------------------------------------------------------------
// U1: update id at INT32_MAX: the next increment is signed overflow (UB); after the wrap a cell last updated
// with id 1 is skipped. Shows the limit, not a practical risk (2^31 scans of one resident chunk).
// ------------------------------------------------------------------------------------------------
TEST(ReviewUpdateId, WrapAtInt32Max) {
  auto p = params("", 0.1, 5.0, 2, 9.0);
  auto opts = options(p);
  Bonxai::OccupancyMap m(0.1, opts);
  const Bonxai::CoordT a{1, 2, 3};
  m.addHitPoint(a);           // id 1
  m.commitScan();
  m.update_count_ = INT32_MAX;
  m.commitScan();             // ++INT32_MAX
  std::cout << "[ info ] update id after INT32_MAX: " << m.update_count_ << std::endl;
  m.addHitPoint(a);
  const auto* c = m.getGrid().createConstAccessor().value(a);
  std::cout << "[ info ] log-odds after 2 hits: " << c->probability_log << " expected " << Cell().probability_log + 2 * opts.prob_hit_log << std::endl;
  EXPECT_GE(m.update_count_, 1);
}
#endif

// ------------------------------------------------------------------------------------------------
// N1: a non-finite or huge source pose (bad TF / odometry) must not crash. Run separately under UBSan.
// ------------------------------------------------------------------------------------------------
TEST(ReviewInput, NonFiniteOrHugeSource) {
  auto dir = tmpdir("nansrc");
  auto p = params(dir, 0.1, 5.0, 1, 4.0);
  auto logger = std::make_shared<NullLogger>();
  RollingOccupancyMap m(p, logger);
  std::vector<Vec> pts{Vec(1, 1, 1), Vec(2, 0, 0)};
  ASSERT_TRUE(settle(m, Vec(0, 0, 0), 4.0));
  m.insertPointCloud(pts, Vec(0, 0, 0), Vec(0, 0, 0), 4.0);
  m.insertPointCloud(pts, Vec(std::nan(""), 0, 0), Vec(0, 0, 0), 4.0);
  std::cout << "[ info ] NaN source survived" << std::endl;
  m.insertPointCloud(pts, Vec(1e12, 0, 0), Vec(0, 0, 0), 4.0);
  std::cout << "[ info ] 1e12 m source survived" << std::endl;
  fs::remove_all(dir);
}

// ------------------------------------------------------------------------------------------------
// F1: a robot standing exactly on a NEGATIVE chunk face. positionToChunkCoordinate rounds -k.5 away from zero,
// isPositionInChunk is [min, max): the robot is "not in its own chunk", distanceToBoundary returns -1 and the
// transition manager throws out of insertPointCloud on the second scan. Positive faces are fine.
// ------------------------------------------------------------------------------------------------
TEST(ReviewTransition, RobotOnNegativeChunkFaceDoesNotThrow) {
  for (double x : {2.5, -2.5, -7.5}) {
    ChunkCoordinateSystem cs(0.1, 5.0);
    TransitionManager tm(0.2, cs);
    TransitionManagerContext ctx; ctx.ego_position = Vec(x, 0.3, 0.2); ctx.ego_velocity = Vec(0, 0, 0);
    tm.shouldTriggerTransition(ctx);
    bool threw = false;
    try { tm.shouldTriggerTransition(ctx); } catch (const std::exception&) { threw = true; }
    std::cout << "[ info ] robot at x = " << x << " (chunk face), second update threw: " << (threw ? "yes" : "no") << std::endl;
    EXPECT_FALSE(threw) << "x = " << x;
  }
}

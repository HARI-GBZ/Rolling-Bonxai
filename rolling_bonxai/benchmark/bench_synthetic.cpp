// Synthetic drive benchmark: no data files needed. Builds against the rolling map of this tree, and (copied) against
// older trees with the same RollingOccupancyMap constructor and insertPointCloud signature.
//
//   bench_synthetic <rolling|plain> <out_dir> [scans=300] [points=30000] [radius=2] [exact|approximate]
//
// A 32-beam spinning sensor drives 0.3 m per scan through a scene of a ground plane, a slope and random boxes,
// crossing chunk faces on all axes. Only the insert is timed; the scan is generated before the clock starts.
// Prints one line: mode, scans, mean/p95/max ms per scan, peak RSS MB, dropped endpoints, voxel count, map hash.
#include <sys/resource.h>

#include <algorithm>
#include <array>
#include <memory>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "bonxai_map/occupancy_map.hpp"
#include "rolling_bonxai/rolling_occupancy_map.hpp"

#if __has_include("rolling_bonxai/window.hpp")
#define REWRITE 1
#endif

using Vec = Eigen::Vector3d;

namespace
{

struct NullLogger : RollingBonxai::Logger
{
  void log_debug(const std::string&) override {}
  void log_info(const std::string&) override {}
  void log_warn(const std::string&) override {}
  void log_error(const std::string&) override {}
  void log_fatal(const std::string&) override {}
};

struct Box { Vec lo, hi; };

struct Scene
{
  std::vector<Box> boxes;
  explicit Scene(uint32_t seed)
  {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> x(-20, 120), y(-25, 25), s(0.3, 4.0), h(0.5, 8.0);
    for (int i = 0; i < 400; ++i) {
      const Vec c(x(rng), y(rng), 0.0);
      const double sx = s(rng), sy = s(rng);
      boxes.push_back({Vec(c.x() - sx, c.y() - sy, ground(c.x()) - 0.2), Vec(c.x() + sx, c.y() + sy, ground(c.x()) + h(rng))});
    }
  }
  // flat, then a 6 % slope from x = 30 to x = 80, then flat again
  static double ground(double x) { return 0.06 * std::clamp(x - 30.0, 0.0, 50.0); }

  // nearest hit along o + t d, t in (0, tmax]
  double cast(const Vec& o, const Vec& d, double tmax) const
  {
    double best = tmax;
    // ground: march in coarse steps then bisect (piecewise linear, so this is exact enough)
    double prev = 0.0;
    for (double t = 0.5; t <= best; t += 0.5) {
      const Vec p = o + d * t;
      if (p.z() < ground(p.x())) {
        double a = prev, b = t;
        for (int k = 0; k < 20; ++k) {
          const double m = 0.5 * (a + b);
          const Vec q = o + d * m;
          (q.z() < ground(q.x()) ? b : a) = m;
        }
        best = b;
        break;
      }
      prev = t;
    }
    for (const auto& bx : boxes) {
      double t0 = 0.0, t1 = best;
      bool hit = true;
      for (int a = 0; a < 3 && hit; ++a) {
        if (std::abs(d[a]) < 1e-12) {
          hit = o[a] >= bx.lo[a] && o[a] <= bx.hi[a];
          continue;
        }
        double ta = (bx.lo[a] - o[a]) / d[a], tb = (bx.hi[a] - o[a]) / d[a];
        if (ta > tb) std::swap(ta, tb);
        t0 = std::max(t0, ta);
        t1 = std::min(t1, tb);
        hit = t0 <= t1;
      }
      if (hit && t0 > 1e-6 && t0 < best) best = t0;
    }
    return best;
  }
};

std::vector<Vec> makeScan(const Scene& sc, const Vec& o, int n, double yaw0, std::mt19937& rng)
{
  std::vector<Vec> pts;
  pts.reserve(n);
  const int beams = 32, cols = std::max(1, n / beams);
  std::normal_distribution<double> noise(0.0, 0.01);
  for (int c = 0; c < cols; ++c) {
    const double yaw = yaw0 + 2.0 * M_PI * c / cols;
    for (int b = 0; b < beams; ++b) {
      const double pitch = (-25.0 + 40.0 * b / (beams - 1)) * M_PI / 180.0;
      const Vec d(std::cos(pitch) * std::cos(yaw), std::cos(pitch) * std::sin(yaw), std::sin(pitch));
      const double t = sc.cast(o, d, 30.0);
      pts.push_back(o + d * (t + noise(rng)));
    }
  }
  return pts;
}

double peakRssMb()
{
  rusage u{};
  getrusage(RUSAGE_SELF, &u);
  return u.ru_maxrss / 1024.0;
}

}  // namespace

int main(int argc, char** argv)
{
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <rolling|plain> <out_dir> [scans] [points] [radius] [exact|approximate]\n", argv[0]);
    return 2;
  }
  const std::string what = argv[1];
  const std::string dir = argv[2];
  const int scans = argc > 3 ? std::atoi(argv[3]) : 300;
  const int points = argc > 4 ? std::atoi(argv[4]) : 30000;
  const int radius = argc > 5 ? std::atoi(argv[5]) : 2;
  const std::string rays = argc > 6 ? argv[6] : "approximate";
  const double max_range = 9.0, res = 0.1;

  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);

  RollingBonxai::RollingOccupancyMap::AllParameters p;
  p.map_params.resolution = res;
  p.map_params.occupancy_threshold = 0.5;
  p.map_params.sensor_max_range = max_range;
  p.map_params.sensor_hit = 0.7;
  p.map_params.sensor_miss = 0.4;
  p.map_params.sensor_min = 0.12;
  p.map_params.sensor_max = 0.97;
  p.chunk_size = 5.0;
  p.hysteresis_ratio = 0.2;
  p.nb_radius = radius;
  p.full_save_folder_path = dir;
#ifdef REWRITE
  p.ray_mode = rays == "exact" ? RollingBonxai::RayMode::Exact : RollingBonxai::RayMode::Approximate;
#endif

  Bonxai::Occupancy::OccupancyOptions o;
  o.prob_hit_log = Bonxai::Occupancy::logods(0.7f);
  o.prob_miss_log = Bonxai::Occupancy::logods(0.4f);
  o.clamp_min_log = Bonxai::Occupancy::logods(0.12f);
  o.clamp_max_log = Bonxai::Occupancy::logods(0.97f);
  o.occupancy_threshold_log = Bonxai::Occupancy::logods(0.5f);

  std::unique_ptr<RollingBonxai::RollingOccupancyMap> rolling;
  std::unique_ptr<Bonxai::OccupancyMap> plain;
  if (what == "plain") plain = std::make_unique<Bonxai::OccupancyMap>(res, o);
  else rolling = std::make_unique<RollingBonxai::RollingOccupancyMap>(p, std::make_shared<NullLogger>());

  Scene sc(42);
  std::mt19937 rng(1);
  std::vector<double> ms;
  const Vec v(0.3, 0.02, 0.0);
  Vec pos(-15.0, 0.3, 1.0);
  for (int i = 0; i < scans; ++i) {
    pos += v;
    pos.z() = Scene::ground(pos.x()) + 1.0 + 0.2 * std::sin(i * 0.05);
    const auto pts = makeScan(sc, pos, points, 0.01 * i, rng);
    const auto t0 = std::chrono::steady_clock::now();
    if (plain) plain->insertPointCloud(pts, pos, max_range);
    else rolling->insertPointCloud(pts, pos, Vec(v * 10.0), max_range);
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }

  // map content of what is in memory now (a hash, to compare runs)
  uint64_t hash = 1469598103934665603ull, voxels = 0;
  auto mix = [&](int32_t a) { hash = (hash ^ uint32_t(a)) * 1099511628211ull; };
  std::vector<std::array<int32_t, 4>> cells;
  if (plain) {
    plain->getGrid().forEachCell([&](const Bonxai::Occupancy::CellOcc& c, const Bonxai::CoordT& k) { cells.push_back({k.x, k.y, k.z, c.probability_log}); });
  } else {
#ifdef REWRITE
    rolling->forEachCell([&](const Bonxai::CoordT& k, int32_t val) { cells.push_back({k.x, k.y, k.z, val}); });
#else
    rolling->getActiveChunks().forEachChunk([&](const RollingBonxai::ChunkCoord&, const RollingBonxai::ManagedChunk& ch) {
      if (const auto* m = ch.getConstMap()) {
        m->getGrid().forEachCell([&](const Bonxai::Occupancy::CellOcc& c, const Bonxai::CoordT& k) { cells.push_back({k.x, k.y, k.z, c.probability_log}); });
      }
    });
#endif
  }
  std::sort(cells.begin(), cells.end());
  for (auto& c : cells) { mix(c[0]); mix(c[1]); mix(c[2]); mix(c[3]); }
  voxels = cells.size();

  std::vector<double> sorted = ms;
  std::sort(sorted.begin(), sorted.end());
  double mean = 0;
  for (double x : ms) mean += x;
  mean /= ms.size();
  const uint64_t dropped = rolling ? rolling->getDroppedPointCount() : 0;
  std::printf("%s scans %d points %d radius %d rays %s | mean %.2f ms p95 %.2f max %.2f | peak RSS %.0f MB | dropped %llu | voxels in memory %llu | hash %016llx\n",
              what.c_str(), scans, points, radius, rays.c_str(), mean, sorted[size_t(0.95 * (sorted.size() - 1))],
              sorted.back(), peakRssMb(), (unsigned long long)dropped, (unsigned long long)voxels, (unsigned long long)hash);
  rolling.reset();  // saves
  std::filesystem::remove_all(dir);
  return 0;
}

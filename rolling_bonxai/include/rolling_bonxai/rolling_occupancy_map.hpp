#pragma once

// Rolling occupancy map: Bonxai log-odds occupancy over a window of resident chunks that follows the sensor, with
// chunks outside the window kept on disk.
//
// What it guarantees (and the tests check):
//  - Ownership: a voxel key k belongs to chunk floor_div(k, chunk_dim). Only integer keys decide it.
//  - Scan semantics: one scan updates each touched voxel exactly once. Endpoint voxels get a hit (a hit wins over a
//    max-range miss in the same voxel), every other voxel crossed by a ray gets a miss. The result does not depend
//    on the order of the points. Inside the window this equals plain Bonxai fed the same scans.
//  - Window: moves one axis at a time with hysteresis; if guaranteedRange() >= max range, every endpoint and ray
//    voxel within range is inside the window (no silent drops once its chunks are resident).
//  - Persistence: a chunk is never loaded before its last save finished; files are replaced atomically and checked
//    (length, CRC) on load; the destructor saves everything; with flush_interval, changed chunks are also saved
//    in the background, so a crash loses at most about one interval.
//  - Determinism: the map is a function of the input and of which chunks were resident at each scan. With
//    wait_for_window = true the latter is fixed too, so the result does not depend on thread timing.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "bonxai_map/occupancy_map.hpp"
#include "rolling_bonxai/chunk_store.hpp"
#include "rolling_bonxai/common.hpp"
#include "rolling_bonxai/logger.hpp"
#include "rolling_bonxai/ray.hpp"
#include "rolling_bonxai/voxel_key.hpp"
#include "rolling_bonxai/window.hpp"

namespace RollingBonxai
{

/// Kept for compatibility with existing parameter code: load and save threads now share one pool of
/// num_load_threads + num_save_threads workers. shutdown_timeout is not used (shutdown saves everything).
struct AsyncChunkManagerConfig
{
  bool enable_io{true};
  size_t num_load_threads{3};
  size_t num_save_threads{1};
  std::chrono::seconds shutdown_timeout{30};
  size_t max_pending_saves{0};  ///< see ChunkStoreConfig
};

/// Fault injection for tests; leave empty in production. Kept out of the other parameters so that no
/// configuration path (YAML, ROS parameters) can set it by accident.
struct TestHooks
{
  FaultHook io_fault;  ///< see chunk_file.hpp
  /// called with the pass (1 = endpoints, 2 = rays) before each endpoint or ray of a scan; may throw
  std::function<void(int pass)> scan_fault;
};

/// Per-map counters (monotonic).
struct RollingCounters
{
  uint64_t scans{0};
  uint64_t skipped_scans{0};         ///< unusable sensor origin or range
  uint64_t dropped_endpoints{0};     ///< endpoint voxel in a chunk that was not resident (its ray is still traced)
  uint64_t skipped_ray_voxels{0};    ///< ray voxel in a chunk that was not resident
  uint64_t non_finite_points{0};
  uint64_t window_moves{0};
};

class RollingOccupancyMap
{
  using Vector3D = Eigen::Vector3d;
  using CoordT = Bonxai::CoordT;

public:
  struct AllParameters
  {
    MapParams map_params;
    double chunk_size{5.0};          ///< rounded to a whole number of voxels
    double hysteresis_ratio{0.20};
    std::string loading_policy_name{"neighbourhood"};  ///< "neighbourhood" or "planar"
    int nb_radius{2};
    int planar_z_min{1};
    int planar_z_max{3};
    bool planar_use_relative{false};
    double temporal_age_weightage{0.3};  ///< unused (the temporal policy is not supported)
    int temporal_max_age_s{300};         ///< unused
    std::string full_save_folder_path;
    AsyncChunkManagerConfig asyncio;
    RayMode ray_mode{RayMode::Exact};
    /// true: before each scan, wait until every chunk of the window is resident (deterministic, may block)
    bool wait_for_window{false};
    std::chrono::milliseconds window_wait_timeout{10000};
    /// > 0: a chunk changed since its last save is written again in the background once that save is this old, so a
    /// crash loses at most about this much mapping. 0 (default): chunks are written only when they leave the window,
    /// by flush() and by the destructor. Cost: each changed chunk is rewritten once per interval.
    std::chrono::milliseconds flush_interval{0};
    TestHooks testing;
  };

  RollingOccupancyMap(const AllParameters& all_params, std::shared_ptr<Logger> logger);
  /// Saves every dirty chunk before returning.
  ~RollingOccupancyMap();

  RollingOccupancyMap(const RollingOccupancyMap&) = delete;
  RollingOccupancyMap& operator=(const RollingOccupancyMap&) = delete;
  RollingOccupancyMap(RollingOccupancyMap&&) = delete;
  RollingOccupancyMap& operator=(RollingOccupancyMap&&) = delete;

  /// Moves the window to the source, then integrates the scan. source_lin_vel is only validated.
  template <typename PointT, typename Allocator = std::allocator<PointT>>
  void insertPointCloud(const std::vector<PointT, Allocator>& points, const PointT& source,
                        const PointT& source_lin_vel, double max_range)
  {
    points_.clear();
    points_.reserve(points.size());
    for (const auto& pt : points) points_.emplace_back(Bonxai::ConvertPoint<Vector3D>(pt));
    insertScan(points_, Bonxai::ConvertPoint<Vector3D>(source), Bonxai::ConvertPoint<Vector3D>(source_lin_vel),
               max_range);
  }

  void insertScan(const std::vector<Vector3D>& points, const Vector3D& source, const Vector3D& source_lin_vel,
                  double max_range);

  /// Writes every dirty chunk to disk now (they stay resident). False if a save failed.
  bool flush();
  /// Retries due loads and saves and runs the periodic save without a scan. Call it from the mapping thread
  /// (e.g. a timer on the same executor) so chunks that failed to save are written once scans stop.
  void serviceChunks();
  /// Moves the window to `position` and waits until all of its chunks are resident.
  bool waitForWindow(const Vector3D& position, std::chrono::milliseconds timeout);
  /// True when no load or save is in flight.
  [[nodiscard]] bool isStatsStable() const noexcept;

  [[nodiscard]] size_t getActiveCellCount() const noexcept;
  [[nodiscard]] size_t getActiveChunkCount() const;
  [[nodiscard]] size_t getDirtyChunkCount() const;
  [[nodiscard]] size_t getCleanChunkCount() const;
  [[nodiscard]] std::string getTransitionState() const;
  /// (chunk centre, dirty) of every resident chunk
  [[nodiscard]] std::vector<std::pair<Vector3D, bool>> getChunkStates() const;
  /// centres of the chunks being loaded
  [[nodiscard]] std::vector<Vector3D> getPendingChunks() const;
  [[nodiscard]] size_t getMemoryUsage() const noexcept;
  [[nodiscard]] Bonxai::Occupancy::OccupancyMapStats getStats(bool compute_expensive = false) const;
  [[nodiscard]] Bonxai::Occupancy::OccupancyMapStats getQuickStats() const noexcept;
  void releaseUnusedMemory();
  void shrinkToFit();

  /// Queries see resident chunks only; a voxel in a chunk on disk reads as unknown.
  [[nodiscard]] bool isOccupied(const Vector3D& position) const;
  [[nodiscard]] bool isOccupied(const CoordT& coord) const;
  [[nodiscard]] bool isFree(const Vector3D& position) const;
  [[nodiscard]] bool isFree(const CoordT& coord) const;
  [[nodiscard]] bool isUnknown(const Vector3D& position) const;
  [[nodiscard]] bool isUnknown(const CoordT& coord) const;

  void getOccupiedVoxels(std::vector<CoordT>& coords) const;
  void getFreeVoxels(std::vector<CoordT>& coords) const;

  /// Voxel centres.
  template <typename PointT>
  void getOccupiedVoxels(std::vector<PointT>& points) const
  {
    std::vector<CoordT> coords;
    getOccupiedVoxels(coords);
    toCentres(coords, points);
  }
  template <typename PointT>
  void getFreeVoxels(std::vector<PointT>& points) const
  {
    std::vector<CoordT> coords;
    getFreeVoxels(coords);
    toCentres(coords, points);
  }

  /// f(key, log_odds) for every cell of every resident chunk (no order guarantee).
  template <class F>
  void forEachCell(F&& f) const
  {
    store_->forEachResident([&](const ChunkCoord&, const ChunkStore::Resident& r) {
      r.grid->forEachCell([&](const Cell& c, const CoordT& k) { f(k, int32_t(c.log_odds)); });
    });
  }

  [[nodiscard]] const ChunkGeometry& getGeometry() const { return geo_; }
  [[nodiscard]] const Window& getWindow() const { return window_; }
  [[nodiscard]] ChunkCoord getCurrentChunk() const { return window_.reference(); }
  [[nodiscard]] uint64_t getDroppedPointCount() const noexcept { return counters_.dropped_endpoints; }
  [[nodiscard]] const RollingCounters& getCounters() const noexcept { return counters_; }
  [[nodiscard]] const ChunkStoreCounters& getStoreCounters() const noexcept { return store_->counters(); }
  /// Chunks that left the window and are not on disk yet. Grows without bound only while saves fail (the map keeps
  /// the data rather than drop it); watch it to detect a failing disk.
  [[nodiscard]] size_t getPendingSaveCount() const { return store_->pendingSaveCount(); }
  /// Chunks that could not be loaded (scans skip them; loads are retried with a growing delay).
  [[nodiscard]] size_t getFailedChunkCount() const { return store_->failedCount(); }
  [[nodiscard]] const AllParameters& getParams() const noexcept { return params_; }

private:
  template <typename PointT>
  void toCentres(const std::vector<CoordT>& coords, std::vector<PointT>& points) const
  {
    points.clear();
    points.reserve(coords.size());
    const double r = geo_.resolution();
    for (const auto& k : coords) {
      points.push_back(Bonxai::ConvertPoint<PointT>(Vector3D((k.x + 0.5) * r, (k.y + 0.5) * r, (k.z + 0.5) * r)));
    }
  }
  const Cell* cellAt(const CoordT& k) const;
  void periodicSave();
  void integrate(const std::vector<Vector3D>& points, const Vector3D& source, double max_range);

  AllParameters params_;
  Logger::SharedPtr logger_;
  ChunkGeometry geo_;
  Window window_;
  std::unique_ptr<ChunkStore> store_;
  Bonxai::Occupancy::OccupancyOptions options_;
  RollingCounters counters_;

  // per-scan scratch, kept to reuse its memory
  std::vector<Vector3D> points_;
  std::vector<std::pair<CoordT, Cell*>> targets_;
  std::vector<Cell*> traversed_;
  std::vector<CoordT> far_targets_;  // endpoint voxels in chunks that are not resident
};

/// flush_interval from a parameter in seconds: NaN or <= 0 gives 0 (off); clamped to 1e9 s before the conversion,
/// since a double too large for int64 milliseconds is undefined behaviour.
inline std::chrono::milliseconds flushIntervalFromSeconds(double seconds)
{
  if (!(seconds > 0.0)) return std::chrono::milliseconds(0);
  return std::chrono::milliseconds(static_cast<int64_t>(1000.0 * std::min(seconds, 1e9)));
}

}  // namespace RollingBonxai

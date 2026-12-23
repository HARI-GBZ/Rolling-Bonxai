#include "rolling_bonxai/rolling_occupancy_map.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace RollingBonxai
{

namespace
{

WindowShape shapeFrom(const RollingOccupancyMap::AllParameters& p)
{
  if (p.nb_radius < 0) throw std::invalid_argument("nb_radius must be >= 0");
  WindowShape s;
  s.x_radius = s.y_radius = s.z_below = s.z_above = p.nb_radius;
  if (p.loading_policy_name == "planar") {
    if (p.planar_use_relative) {
      if (p.planar_z_min < 0 || p.planar_z_max < 0) {
        throw std::invalid_argument("planar policy (relative): z_min and z_max must be >= 0");
      }
      s.z_below = p.planar_z_min;
      s.z_above = p.planar_z_max;
    } else {
      if (p.planar_z_min > p.planar_z_max) throw std::invalid_argument("planar policy: z_min must be <= z_max");
      s.z_absolute = true;
      s.z_min = p.planar_z_min;
      s.z_max = p.planar_z_max;
    }
  } else if (p.loading_policy_name != "neighbourhood" && p.loading_policy_name != "neighborhood") {
    throw std::invalid_argument("loading policy '" + p.loading_policy_name +
                                "' is not supported; use 'neighbourhood' or 'planar'");
  }
  return s;
}

/// Checked here, before Window turns it into an integer margin (a huge or NaN ratio would overflow that).
double checkedHysteresis(double h)
{
  if (!(h >= 0.0 && h <= 1.0)) throw std::invalid_argument("hysteresis_ratio must be in [0, 1]");
  return h;
}

ChunkStoreConfig storeConfig(const RollingOccupancyMap::AllParameters& p)
{
  ChunkStoreConfig c;
  c.enable_io = p.asyncio.enable_io;
  c.io_threads = p.asyncio.num_load_threads + p.asyncio.num_save_threads;
  c.max_pending_saves = p.asyncio.max_pending_saves;
  c.fault = p.testing.io_fault;
  return c;
}

Bonxai::Occupancy::OccupancyOptions optionsFrom(const MapParams& m)
{
  using Bonxai::Occupancy::logods;
  Bonxai::Occupancy::OccupancyOptions o;
  o.prob_hit_log = logods(float(m.sensor_hit));
  o.prob_miss_log = logods(float(m.sensor_miss));
  o.clamp_min_log = logods(float(m.sensor_min));
  o.clamp_max_log = logods(float(m.sensor_max));
  o.occupancy_threshold_log = logods(float(m.occupancy_threshold));
  for (int32_t v : {o.prob_hit_log, o.prob_miss_log, o.clamp_min_log, o.clamp_max_log}) {
    if (v > kMaxCellLogOdds || v < -kMaxCellLogOdds) {
      throw std::invalid_argument("sensor model probabilities are too close to 0 or 1 for the cell format");
    }
  }
  if (!(o.clamp_min_log <= 0 && o.clamp_max_log >= 0 && o.prob_hit_log > 0 && o.prob_miss_log < 0)) {
    throw std::invalid_argument("sensor model needs sensor_min <= 0.5 <= sensor_max, sensor_hit > 0.5 > sensor_miss");
  }
  return o;
}

}  // namespace

RollingOccupancyMap::RollingOccupancyMap(const AllParameters& all_params, std::shared_ptr<Logger> logger)
    : params_(all_params),
      logger_(std::move(logger)),
      geo_(all_params.map_params.resolution, all_params.chunk_size),
      window_(geo_, shapeFrom(all_params), checkedHysteresis(all_params.hysteresis_ratio)),
      options_(optionsFrom(all_params.map_params))
{
  if (std::abs(geo_.chunkSizeMeters() - params_.chunk_size) > 1e-9) {
    logger_->log_warn("[RollingBonxai]: chunk_size " + std::to_string(params_.chunk_size) +
                      " m is not a whole number of voxels; using " + std::to_string(geo_.chunkSizeMeters()) + " m (" +
                      std::to_string(geo_.dim()) + " voxels)");
  }
  const double range = params_.map_params.sensor_max_range;
  if (!window_.coversRange(range)) {
    logger_->log_warn("[RollingBonxai]: the window cannot cover the sensor range (reach rule): it covers " +
                      std::to_string(window_.guaranteedRange()) + " m around the sensor, max_range is " +
                      std::to_string(range) + " m. Points and rays beyond the window are dropped; raise the radius "
                      "or the chunk size, or lower the hysteresis.");
  }
  store_ = std::make_unique<ChunkStore>(params_.full_save_folder_path, geo_, storeConfig(params_), logger_);
}

RollingOccupancyMap::~RollingOccupancyMap() = default;  // the store saves everything in its destructor

bool RollingOccupancyMap::flush()
{
  return store_->flush();
}

void RollingOccupancyMap::periodicSave()
{
  if (params_.flush_interval.count() > 0) {
    // a few chunks per call: the encoding runs on this thread, so a large window is spread over several calls
    constexpr size_t kPeriodicSavesPerCall = 4;
    store_->saveOlderThan(params_.flush_interval, kPeriodicSavesPerCall);
  }
}

void RollingOccupancyMap::serviceChunks()
{
  if (counters_.scans == counters_.skipped_scans) return;  // no usable scan yet: the window was never placed
  store_->reconcile(window_);
  periodicSave();
}

bool RollingOccupancyMap::waitForWindow(const Vector3D& position, std::chrono::milliseconds timeout)
{
  if (!position.allFinite() || !geo_.isRepresentable(position.x(), position.y(), position.z())) return false;
  if (window_.update(geo_.voxelOf(position.x(), position.y(), position.z()))) ++counters_.window_moves;
  return store_->waitForWindow(window_, timeout);
}

void RollingOccupancyMap::insertScan(const std::vector<Vector3D>& points, const Vector3D& source,
                                     const Vector3D& source_lin_vel, double max_range)
{
  ++counters_.scans;
  const bool usable = source.allFinite() && source_lin_vel.allFinite() && std::isfinite(max_range) &&
                      max_range > 0.0 && max_range / geo_.resolution() < double(1 << 28) &&
                      geo_.isRepresentable(source.x(), source.y(), source.z());
  if (!usable) {
    ++counters_.skipped_scans;
    logger_->log_warn("[RollingBonxai]: scan skipped: sensor origin, velocity or range is not usable");
    return;
  }
  const Key s = geo_.voxelOf(source.x(), source.y(), source.z());
  if (window_.update(s)) {
    ++counters_.window_moves;
    const ChunkCoord r = window_.reference();
    logger_->log_info("[RollingBonxai]: window reference moved to chunk (" + std::to_string(r.x) + "," +
                      std::to_string(r.y) + "," + std::to_string(r.z) + ")");
  }
  if (params_.wait_for_window) {
    if (!store_->waitForWindow(window_, params_.window_wait_timeout)) {
      logger_->log_warn("[RollingBonxai]: window not resident after the timeout; inserting anyway");
    }
  } else {
    store_->reconcile(window_);
  }
  periodicSave();
  if (!points.empty()) integrate(points, source, max_range);
}

// One scan, in three passes (the semantics of upstream Bonxai's ProbabilisticMap):
//  1. endpoints: mark each endpoint voxel kHit or kFree (a hit wins), remember each distinct one once;
//  2. rays: walk from the sensor to every distinct endpoint voxel, resident or not; a voxel still kUnseen is not an endpoint, so it
//     gets its miss now and is marked kFree (later rays skip it);
//  3. apply one hit or miss to every endpoint voxel and clear all marks.
// Every touched voxel is updated exactly once, whatever the order of the points.
void RollingOccupancyMap::integrate(const std::vector<Vector3D>& points, const Vector3D& source, double max_range)
{
  struct Cursor
  {
    ChunkStore::Resident* chunk{nullptr};
    Key lo{1, 1, 1}, hi{0, 0, 0};  // empty box: first lookup always misses
  };
  auto lookup = [this](Cursor& cur, const Key& k) -> ChunkStore::Resident* {
    if (k.x < cur.lo.x || k.x >= cur.hi.x || k.y < cur.lo.y || k.y >= cur.hi.y || k.z < cur.lo.z ||
        k.z >= cur.hi.z) {
      const ChunkCoord c = geo_.chunkOf(k);
      cur.chunk = store_->resident(c);
      cur.lo = geo_.chunkOrigin(c);
      cur.hi = Key{cur.lo.x + geo_.dim(), cur.lo.y + geo_.dim(), cur.lo.z + geo_.dim()};
    }
    return cur.chunk;
  };

  const auto& opt = options_;
  auto applyMiss = [&opt](Cell* c) { c->log_odds = std::max<int32_t>(c->log_odds + opt.prob_miss_log, opt.clamp_min_log); };
  auto applyHit = [&opt](Cell* c) { c->log_odds = std::min<int32_t>(c->log_odds + opt.prob_hit_log, opt.clamp_max_log); };

  // 1. endpoints
  const double max_sq = max_range * max_range;
  Cursor cur;
  targets_.clear();
  traversed_.clear();
  far_targets_.clear();
  // If anything below throws (bad_alloc, a test fault), clear every mark set so far, so the next scan updates
  // those cells normally. The updates already applied stay: the map is valid but holds part of this scan.
  struct MarkGuard
  {
    std::vector<std::pair<CoordT, Cell*>>& targets;
    std::vector<Cell*>& traversed;
    bool done{false};
    ~MarkGuard()
    {
      if (done) return;
      for (auto& t : targets) t.second->flags = Cell::kUnseen;
      for (Cell* c : traversed) c->flags = Cell::kUnseen;
    }
  } guard{targets_, traversed_};
  const auto& fault = params_.testing.scan_fault;
  for (const auto& p : points) {
    if (fault) fault(1);
    const Vector3D d = p - source;
    const double sq = d.squaredNorm();
    if (!std::isfinite(sq)) {
      ++counters_.non_finite_points;
      continue;
    }
    const bool hit = sq < max_sq;
    const Vector3D end = hit ? p : Vector3D(source + d * (max_range / std::sqrt(sq)));
    const Key k = geo_.voxelOf(end.x(), end.y(), end.z());
    ChunkStore::Resident* chunk = lookup(cur, k);
    if (!chunk) {
      ++counters_.dropped_endpoints;
      far_targets_.push_back(k);  // no cell to update, but its ray still crosses resident voxels
      continue;
    }
    chunk->dirty = true;
    Cell* cell = chunk->acc.value(k, true);
    if (cell->flags == Cell::kUnseen) {
      targets_.emplace_back(k, cell);
      cell->flags = hit ? Cell::kHit : Cell::kFree;
    } else if (hit) {
      cell->flags = Cell::kHit;
    }
  }

  // non-resident endpoints carry no mark, so they are de-duplicated here: one ray per distinct voxel
  auto less = [](const Key& a, const Key& b) { return std::tie(a.x, a.y, a.z) < std::tie(b.x, b.y, b.z); };
  std::sort(far_targets_.begin(), far_targets_.end(), less);
  far_targets_.erase(std::unique(far_targets_.begin(), far_targets_.end()), far_targets_.end());

  // 2. rays (visit() skips, and counts, the voxels of chunks that are not resident)
  const Key origin = geo_.voxelOf(source.x(), source.y(), source.z());
  Cursor ray_cur;
  auto visit = [&](const Key& k) {
    ChunkStore::Resident* chunk = lookup(ray_cur, k);
    if (!chunk) {
      ++counters_.skipped_ray_voxels;
      return;
    }
    Cell* cell = chunk->acc.value(k, true);
    if (cell->flags == Cell::kUnseen) {
      traversed_.push_back(cell);  // record first: a throwing push_back must not leave an unrecorded mark
      chunk->dirty = true;
      cell->flags = Cell::kFree;
      applyMiss(cell);
    }
  };
  const double res = geo_.resolution();
  // two plain loops, not one shared lambda: the lambda stopped GCC inlining the ray walk (+13 % per scan)
  for (const auto& [k, cell] : targets_) {
    if (fault) fault(2);
    if (params_.ray_mode == RayMode::Exact) {
      exactRay(source.x(), source.y(), source.z(), origin, k, res, visit);
    } else {
      bresenhamRay(origin, k, visit);
    }
  }
  for (const Key& k : far_targets_) {
    if (fault) fault(2);
    if (params_.ray_mode == RayMode::Exact) {
      exactRay(source.x(), source.y(), source.z(), origin, k, res, visit);
    } else {
      bresenhamRay(origin, k, visit);
    }
  }

  // 3. apply endpoints, clear marks
  for (const auto& [k, cell] : targets_) {
    if (cell->flags == Cell::kHit) {
      applyHit(cell);
    } else {
      applyMiss(cell);
    }
    cell->flags = Cell::kUnseen;
  }
  for (Cell* cell : traversed_) cell->flags = Cell::kUnseen;
  guard.done = true;
}

const Cell* RollingOccupancyMap::cellAt(const CoordT& k) const
{
  const ChunkStore::Resident* r = store_->resident(geo_.chunkOf(k));
  if (!r) return nullptr;
  return r->grid->createConstAccessor().value(k);
}

bool RollingOccupancyMap::isOccupied(const CoordT& coord) const
{
  const Cell* c = cellAt(coord);
  return c && c->log_odds > options_.occupancy_threshold_log;
}
bool RollingOccupancyMap::isFree(const CoordT& coord) const
{
  const Cell* c = cellAt(coord);
  return c && c->log_odds < options_.occupancy_threshold_log;
}
bool RollingOccupancyMap::isUnknown(const CoordT& coord) const
{
  const Cell* c = cellAt(coord);
  return !c || c->log_odds == options_.occupancy_threshold_log;
}
bool RollingOccupancyMap::isOccupied(const Vector3D& p) const { return isOccupied(geo_.voxelOf(p.x(), p.y(), p.z())); }
bool RollingOccupancyMap::isFree(const Vector3D& p) const { return isFree(geo_.voxelOf(p.x(), p.y(), p.z())); }
bool RollingOccupancyMap::isUnknown(const Vector3D& p) const { return isUnknown(geo_.voxelOf(p.x(), p.y(), p.z())); }

void RollingOccupancyMap::getOccupiedVoxels(std::vector<CoordT>& coords) const
{
  coords.clear();
  const int32_t thr = options_.occupancy_threshold_log;
  forEachCell([&](const CoordT& k, int32_t v) { if (v > thr) coords.push_back(k); });
}

void RollingOccupancyMap::getFreeVoxels(std::vector<CoordT>& coords) const
{
  coords.clear();
  const int32_t thr = options_.occupancy_threshold_log;
  forEachCell([&](const CoordT& k, int32_t v) { if (v < thr) coords.push_back(k); });
}

bool RollingOccupancyMap::isStatsStable() const noexcept
{
  return store_->loadingCount() == 0 && store_->savingCount() == 0;
}

size_t RollingOccupancyMap::getActiveCellCount() const noexcept
{
  size_t n = 0;
  store_->forEachResident([&](const ChunkCoord&, const ChunkStore::Resident& r) { n += r.grid->activeCellsCount(); });
  return n;
}

size_t RollingOccupancyMap::getActiveChunkCount() const { return store_->residentCount(); }

size_t RollingOccupancyMap::getDirtyChunkCount() const
{
  size_t n = 0;
  store_->forEachResident([&](const ChunkCoord&, const ChunkStore::Resident& r) { n += r.dirty; });
  return n;
}

size_t RollingOccupancyMap::getCleanChunkCount() const { return getActiveChunkCount() - getDirtyChunkCount(); }

std::string RollingOccupancyMap::getTransitionState() const
{
  if (!window_.initialized()) return "UNINITIALIZED";
  return store_->loadingCount() > 0 ? "LOADING" : "STABLE";
}

std::vector<std::pair<Eigen::Vector3d, bool>> RollingOccupancyMap::getChunkStates() const
{
  std::vector<std::pair<Vector3D, bool>> out;
  store_->forEachResident([&](const ChunkCoord& c, const ChunkStore::Resident& r) {
    out.emplace_back(geo_.chunkCenter(c), r.dirty);
  });
  return out;
}

std::vector<Eigen::Vector3d> RollingOccupancyMap::getPendingChunks() const
{
  std::vector<Vector3D> out;
  store_->forEachLoading([&](const ChunkCoord& c) { out.push_back(geo_.chunkCenter(c)); });
  return out;
}

size_t RollingOccupancyMap::getMemoryUsage() const noexcept
{
  size_t n = 0;
  store_->forEachResident([&](const ChunkCoord&, const ChunkStore::Resident& r) { n += r.grid->memUsage(); });
  return n;
}

Bonxai::Occupancy::OccupancyMapStats RollingOccupancyMap::getQuickStats() const noexcept
{
  Bonxai::Occupancy::OccupancyMapStats s;
  s.grid_memory_bytes = getMemoryUsage();
  s.total_memory_bytes = s.grid_memory_bytes;
  s.total_active_cells = getActiveCellCount();
  s.has_data = s.total_active_cells > 0;
  return s;
}

Bonxai::Occupancy::OccupancyMapStats RollingOccupancyMap::getStats(bool compute_expensive) const
{
  auto s = getQuickStats();
  if (!compute_expensive || !s.has_data) return s;
  const int32_t thr = options_.occupancy_threshold_log;
  int64_t sum = 0;
  bool first = true;
  forEachCell([&](const CoordT& k, int32_t v) {
    if (v > thr) ++s.occupied_cells;
    else if (v < thr) ++s.free_cells;
    else ++s.unknown_cells;
    sum += v;
    if (first) {
      s.min_coord = s.max_coord = k;
      s.min_probability_log = s.max_probability_log = v;
      first = false;
    }
    s.min_coord = {std::min(s.min_coord.x, k.x), std::min(s.min_coord.y, k.y), std::min(s.min_coord.z, k.z)};
    s.max_coord = {std::max(s.max_coord.x, k.x), std::max(s.max_coord.y, k.y), std::max(s.max_coord.z, k.z)};
    s.min_probability_log = std::min(s.min_probability_log, v);
    s.max_probability_log = std::max(s.max_probability_log, v);
  });
  s.mean_probability_log = int32_t(sum / int64_t(s.total_active_cells));
  const size_t known = s.occupied_cells + s.free_cells;
  s.occupancy_ratio = known ? float(s.occupied_cells) / float(known) : 0.0f;
  s.exploration_ratio = float(known) / float(s.total_active_cells);
  return s;
}

void RollingOccupancyMap::releaseUnusedMemory()
{
  // pool memory only: the cells do not change, so the chunks stay clean
  store_->forEachResident([](const ChunkCoord&, const ChunkStore::Resident& r) { r.grid->releaseUnusedMemory(); });
}

void RollingOccupancyMap::shrinkToFit()
{
  releaseUnusedMemory();
}

}  // namespace RollingBonxai

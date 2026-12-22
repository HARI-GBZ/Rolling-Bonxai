#pragma once

// Integer keys: the one definition of "which voxel" and "which chunk" used everywhere.
//
// A point p becomes the voxel key k = floor(p / resolution) (Bonxai::PosToCoord, computed once per point).
// Everything after that is integer arithmetic on keys: the chunk that owns a voxel is floor_div(k, chunk_dim),
// so a voxel can never belong to two chunks and no floating-point comparison decides ownership.

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "bonxai_core/bonxai.hpp"
#include "bonxai_map/occupancy_map.hpp"
#include "rolling_bonxai/common.hpp"

namespace RollingBonxai
{

/// Log-odds of a cell before its first update. The plain OccupancyMap of this repository uses 28 (upstream Bonxai
/// uses logods(0.5) = 0); the same value is used here so that both maps give identical numbers.
constexpr int32_t kUnknownLogOdds = Bonxai::Occupancy::UnknownProbability;

/// Occupancy cell: 4 bytes. `flags` is per-scan scratch state and is always kUnseen between scans,
/// so nothing scan-related is ever stored, saved or reloaded (no update ids that can go stale or wrap).
struct Cell
{
  enum : int32_t { kUnseen = 0, kFree = 1, kHit = 2 };
  int32_t flags : 4;
  int32_t log_odds : 28;
  Cell() : flags(kUnseen), log_odds(kUnknownLogOdds) {}
};

using Grid = Bonxai::VoxelGrid<Cell>;
using Key = Bonxai::CoordT;

/// Largest |log-odds| (fixed point, 1e-6) a Cell can hold.
constexpr int32_t kMaxCellLogOdds = (1 << 27) - 1;

/// floor(a / b) for b > 0, also for negative a (C++ '/' truncates toward zero).
constexpr int32_t floorDiv(int32_t a, int32_t b)
{
  const int32_t q = a / b;
  return (a % b != 0 && a < 0) ? q - 1 : q;
}

class ChunkGeometry
{
public:
  /// chunk_size_m is rounded to a whole number of voxels; chunkSizeMeters() returns the size actually used.
  ChunkGeometry(double resolution, double chunk_size_m)
      : res_(resolution), inv_res_(1.0 / resolution)
  {
    if (!(resolution > 0.0) || !std::isfinite(resolution)) {
      throw std::invalid_argument("resolution must be positive and finite");
    }
    const double dim = std::round(chunk_size_m / resolution);
    if (!(dim >= 1.0) || dim > 65535.0) {
      throw std::invalid_argument("chunk size must be between 1 and 65535 voxels");
    }
    dim_ = static_cast<int32_t>(dim);
  }

  double resolution() const { return res_; }
  int32_t dim() const { return dim_; }
  double chunkSizeMeters() const { return dim_ * res_; }

  /// Keys are limited to +-2^30 so that key arithmetic (key +- range, chunk * dim) cannot overflow int32.
  bool isRepresentable(double x, double y, double z) const
  {
    constexpr double kLimit = double(1 << 30);
    return std::abs(x * inv_res_) < kLimit && std::abs(y * inv_res_) < kLimit && std::abs(z * inv_res_) < kLimit;
  }

  Key voxelOf(double x, double y, double z) const
  {
    return Bonxai::PosToCoord(Bonxai::Point3D(x, y, z), inv_res_);
  }

  ChunkCoord chunkOf(const Key& k) const
  {
    return ChunkCoord(floorDiv(k.x, dim_), floorDiv(k.y, dim_), floorDiv(k.z, dim_));
  }

  /// First voxel key of a chunk; the chunk owns [origin, origin + dim) on every axis.
  Key chunkOrigin(const ChunkCoord& c) const { return Key{c.x * dim_, c.y * dim_, c.z * dim_}; }

  /// World position of the chunk's centre (for display).
  Position3D chunkCenter(const ChunkCoord& c) const
  {
    const double s = chunkSizeMeters();
    return Position3D((c.x + 0.5) * s, (c.y + 0.5) * s, (c.z + 0.5) * s);
  }

private:
  double res_;
  double inv_res_;
  int32_t dim_{1};
};

}  // namespace RollingBonxai

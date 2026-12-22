#pragma once

// The window of resident chunks: a box of chunks around a reference chunk, moved one axis at a time.
//
// Invariant kept by update(): on every axis a, the sensor's voxel key s_a lies in
//   [ref_a * dim - margin, (ref_a + 1) * dim + margin)
// i.e. the sensor is inside the reference chunk or at most `margin` voxels outside it (hysteresis).
// When an axis leaves that band, only that axis moves: ref_a = floor_div(s_a, dim). The other axes keep
// their reference, so a slow axis can never hold back a fast one and no axis can lag more than `margin`.
//
// Coverage: the window spans [(ref_a - lo_a) * dim, (ref_a + hi_a + 1) * dim) on axis a. A point within
// range r of the sensor has a voxel key within ceil(r / res) of s_a (floor(a) - floor(b) < a - b + 1), and every
// voxel of the ray to it lies between the two keys. So all of them are inside the window when, on every axis and
// side, radius_side * dim >= margin + ceil(r / res). coversRange() asks for one voxel more:
//   radius_side * dim >= margin + ceil(r / res) + 1,
// because a max-range endpoint is clipped in floating point and can land one voxel beyond ceil(r / res)
// (test Window.ClippedEndpointCanNeedTheExtraVoxel). With it, no endpoint or ray voxel within range is ever
// outside the window.

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "rolling_bonxai/voxel_key.hpp"

namespace RollingBonxai
{

struct WindowShape
{
  int32_t x_radius{2};
  int32_t y_radius{2};
  int32_t z_below{2};   ///< chunks below the reference (relative z)
  int32_t z_above{2};   ///< chunks above the reference (relative z)
  bool z_absolute{false};  ///< if true, z spans the fixed chunk rows [z_min, z_max] whatever the sensor height
  int32_t z_min{0};
  int32_t z_max{0};
};

class Window
{
public:
  Window(const ChunkGeometry& geo, const WindowShape& shape, double hysteresis_ratio)
      : geo_(geo), shape_(shape),
        margin_(static_cast<int32_t>(std::lround(hysteresis_ratio * geo.dim())))
  {
    if (margin_ < 0) margin_ = 0;
  }

  /// Moves the reference for the sensor key s. Returns true when the reference changed.
  bool update(const Key& s)
  {
    if (!initialized_) {
      ref_ = geo_.chunkOf(s);
      initialized_ = true;
      return true;
    }
    const int32_t d = geo_.dim();
    auto axis = [&](int32_t key, int32_t& ref) {
      if (key < ref * d - margin_ || key >= (ref + 1) * d + margin_) {
        ref = floorDiv(key, d);
        return true;
      }
      return false;
    };
    bool moved = axis(s.x, ref_.x);
    moved |= axis(s.y, ref_.y);
    moved |= axis(s.z, ref_.z);
    return moved;
  }

  bool initialized() const { return initialized_; }
  const ChunkCoord& reference() const { return ref_; }
  int32_t marginVoxels() const { return margin_; }

  ChunkCoord lo() const
  {
    return ChunkCoord(ref_.x - shape_.x_radius, ref_.y - shape_.y_radius,
                      shape_.z_absolute ? shape_.z_min : ref_.z - shape_.z_below);
  }
  ChunkCoord hi() const
  {
    return ChunkCoord(ref_.x + shape_.x_radius, ref_.y + shape_.y_radius,
                      shape_.z_absolute ? shape_.z_max : ref_.z + shape_.z_above);
  }

  bool contains(const ChunkCoord& c) const
  {
    const ChunkCoord a = lo(), b = hi();
    return c.x >= a.x && c.x <= b.x && c.y >= a.y && c.y <= b.y && c.z >= a.z && c.z <= b.z;
  }

  size_t chunkCount() const
  {
    const ChunkCoord a = lo(), b = hi();
    if (b.z < a.z) return 0;
    return size_t(b.x - a.x + 1) * size_t(b.y - a.y + 1) * size_t(b.z - a.z + 1);
  }

  template <class F>
  void forEachChunk(F&& f) const
  {
    const ChunkCoord a = lo(), b = hi();
    for (int32_t x = a.x; x <= b.x; ++x)
      for (int32_t y = a.y; y <= b.y; ++y)
        for (int32_t z = a.z; z <= b.z; ++z) f(ChunkCoord(x, y, z));
  }

  /// Largest range r (meters) that the window is guaranteed to cover (see the header comment).
  /// Absolute z rows give no guarantee in z, so they are left out of the bound.
  double guaranteedRange() const
  {
    int32_t r = std::min(shape_.x_radius, shape_.y_radius);
    if (!shape_.z_absolute) r = std::min(r, std::min(shape_.z_below, shape_.z_above));
    const int32_t slack_voxels = r * geo_.dim() - margin_ - 1;  // >= ceil(range / res) needed
    return slack_voxels > 0 ? slack_voxels * geo_.resolution() : 0.0;
  }

  bool coversRange(double range) const
  {
    return guaranteedRange() >= range;
  }

private:
  ChunkGeometry geo_;
  WindowShape shape_;
  int32_t margin_{0};
  ChunkCoord ref_{0, 0, 0};
  bool initialized_{false};
};

}  // namespace RollingBonxai

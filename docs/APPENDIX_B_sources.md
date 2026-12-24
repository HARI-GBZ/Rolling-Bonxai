# Appendix B: how established systems solve the same problems

All entries were read from the public repositories on 2026-12-22 (GitHub master/main, via the API). Line numbers are
approximate. **V** means we read the code or the doc. **R** means recalled, not verified.

## Update semantics, clamping, rays

**OctoMap** (`octomap/include/octomap/OccupancyOcTreeBase.hxx`, `OcTreeBaseImpl.hxx`, `src/AbstractOccupancyOcTree.cpp`)

- **V: per-scan key sets.** `insertPointCloud` builds `KeySet free_cells, occupied_cells`. `computeUpdate` ends with
  "prefer occupied cells over free ones (and make sets disjunct)": every key is updated at most once per scan, and a hit
  wins. This is the semantics we adopt, the same as Bonxai #61.
- **V: ray keys.** `computeRayKeys` uses Amanatides & Woo ("A Faster Voxel Traversal Algorithm..."). The origin key is
  included and the end key excluded. It traces to the exact endpoint coordinate and stops at `dist_from_origin > length`
  against float drift. Bonxai traces to the voxel centre (see DESIGN §3.2 for why).
- **V: max range.** Beyond `maxrange`, only the ray keys go to `free_cells`. The clipped end voxel gets no update, whereas
  Bonxai gives it a miss.
- **V: default sensor model.** hit 0.7 (+0.85), miss 0.4 (-0.4), clamps 0.1192 / 0.971 (-2 / +3.5). `updateNodeLogOdds`
  clamps on every update, and `updateNode` returns early when a voxel is already at the clamp.
- **V: discretisation.** `coordToKey` is `floor(coord * resolution_factor) + tree_max_val` (32768): an integer key, and it is
  floor-based.

**Bonxai** (facontidavide/Bonxai)

- **V: #61, July 2026.** Its description measured the 1-2-3 `update_id` aliasing (9.2 M lost updates on 3,381 indoor scans)
  and the order dependence ("addMissPoint then addHitPoint let the miss win"). The fix is transient per-scan flags plus exact
  rays.
- **V: core structure.** The README: "strongly influenced by OpenVDB", a hash of root nodes (`CoordMap<InnerGrid>`) over
  dense inner/leaf grids (defaults 4^3 and 8^3), with accessors that cache the last nodes visited.

**UFOMap** (`ufomap/include/ufo/map/occupancy_map_base.h`)

- **V:** explicit unknown/free/occupied states.
- **V:** `insertPointCloudDiscrete` deduplicates endpoints by map code before casting rays (`indices_.insert(...)`). This is
  the same idea as one ray per distinct endpoint voxel.

**voxblox** (`voxblox/include/voxblox/core/common.h`, `integrator/tsdf_integrator.h`)

- **V: index computation.** `getGridIndexFromPoint` is `floor(p * inv + kEpsilon)` with `kEpsilon = 1e-6`, and a comment
  warns that it "doesn't always compute the correct grid index" near borders. `getBlockIndexFromGlobalVoxelIndex` uses the
  floor of a float multiply. These are the float ownership questions the rewrite avoids with `floor_div` on integers.
- **V: integrators.** `MergedTsdfIntegrator` merges points in one voxel before ray casting. `FastTsdfIntegrator` stops a ray
  at voxels already updated in this cloud.
- **V: storage.** Layers are saved as protobuf block messages.

**wavemap** (`docs/pages/parameters/map.rst`, `hashed_wavelet_octree.h`)

- **V: map type.** The recommended map is `hashed_chunked_wavelet_octree`: hashed blocks, each a small wavelet octree.
- **V: clamps.** Defaults are `min_log_odds -2`, `max_log_odds 4`.
- **V: cropping.** A `crop_map` operation crops the map to a radius around the robot for local mapping.

## Indexing and access

**OpenVDB** (`openvdb/math/Transform.h`, `tree/ValueAccessor.h`)

- **V:** `worldToIndexCellCentered` rounds and `worldToIndexNodeCentered` floors. A cell-centred convention is a deliberate
  choice, not an accident of rounding.
- **V:** `ValueAccessor` caches the nodes it visited last. The rewrite's chunk cursor (key box plus resident pointer) is the
  same idea one level up.

## Rolling / streaming maps

**grid_map** (`grid_map_core/src/GridMap.cpp`)

- **V:** `GridMap::move()` is a circular buffer. It shifts `startIndex_`, and cells that leave are set to NaN (`clearRows`,
  `clearCols`, or `clearAll` when the shift is at least the map size). There is no copy and no persistence: what leaves is
  forgotten.
- **NOT READ:** elevation_mapping on top of it.

**nvblox** (`mapper/mapper.cpp`, `serialization/layer_streamer.h`, `map_saving/internal/sqlite_database.h`)

- **V:** `Mapper::clearOutsideRadius(center, radius)` drops blocks outside a radius, asynchronously. This is a
  memory-bounded local map without paging back.
- **V:** `LayerStreamer` prioritises which blocks to stream (bandwidth-bounded).
- **V:** maps are saved to SQLite with blob blocks.
- **NOT READ:** the bodies of `getBlockIndexFromPositionInLayer`.

**GPU-Voxels:** no rolling map found in the README. **NOT VERIFIED** beyond that.

## What Rolling-Bonxai adds that none of the above has

Paging chunks back from disk while mapping, rather than only dropping them (grid_map, nvblox `clearOutsideRadius`, wavemap
`crop_map`). That is exactly where the lifecycle and persistence rules of DESIGN §3.4–3.5 are needed.

## Not used as sources

Our recollections of voxblox block streaming and of GPU-Voxels were not verified and are not relied on in DESIGN.md.

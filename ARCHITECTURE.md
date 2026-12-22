# Rolling Bonxai Architecture

How Rolling Bonxai is built: the packages, the rolling engine's subsystems, and the path a point cloud takes from the sensor to disk. See [README.md](README.md) for an overview and [USAGE.md](USAGE.md) for building and running it.

## Contents

1. [Architecture Overview](#architecture-overview)
2. [Data Flow Diagram](#data-flow-diagram)
3. [Known Limitations](#known-limitations)

---

## Architecture Overview

Rolling Bonxai is organized into a layered package hierarchy. `bonxai_core` (external, by Davide Faconti) provides the fundamental sparse voxel grid data structure — refer to the [Bonxai repository](https://github.com/facontidavide/Bonxai) for its internals. The packages described here build on top of it.

### `bonxai_map` — Probabilistic Occupancy Map

`bonxai_map` wraps a `Bonxai::VoxelGrid<CellOcc>` to implement a **probabilistic 3D occupancy map** using log-odds representation. Each voxel stores an integer log-odds value (scaled by 1×10⁶ for fixed-point arithmetic) and an `update_id` that prevents multiple updates to the same cell within a single sensor sweep. The `OccupancyMap` class exposes `insertPointCloud()` as the primary update interface: for each incoming point it classifies the endpoint as a hit or miss (based on `max_range`), records the endpoint in a staging buffer, then calls `updateFreeCells()` to ray-trace from the sensor origin through all buffered endpoints, marking intermediate voxels as free. An `Accessor` cache is maintained internally to amortize lookup costs across bulk insertions. The class is move-only; copying is disabled because of its potentially large memory footprint.

### `rolling_bonxai` — The Rolling Engine

`rolling_bonxai` keeps a window of chunks around the sensor in memory and the rest on disk. Its rules are chosen so that the
known failure classes cannot happen by construction (design notes: `voxel_key.hpp`, `window.hpp`, `chunk_store.hpp`,
`chunk_file.hpp` headers):

**Keys (`voxel_key.hpp`).** A point becomes the voxel key `floor(p / res)` once. The chunk that owns a key is
`floor_div(key, D)` with `D = round(chunk_size / res)` voxels; chunk `c` owns keys `[c*D, (c+1)*D)` (corner aligned).
Only integers decide ownership. A `Cell` is 4 bytes: 28 bits of log-odds and 4 bits of per-scan marks that are always zero
between scans.

**Scan integration (`RollingOccupancyMap::integrate`).** The semantics of upstream Bonxai's `ProbabilisticMap`: mark every
endpoint voxel (a hit wins over a max-range miss), walk one ray per distinct endpoint voxel and give each unmarked voxel one
miss, then apply one hit or miss per endpoint voxel and clear the marks. Every touched voxel gets exactly one update per
scan, whatever the order of the points. Rays: exact Amanatides & Woo (default) or the original Bresenham walk (`ray.hpp`).

**Window (`window.hpp`).** A box of chunks around a reference chunk. Each axis moves on its own when the sensor leaves the
reference chunk widened by `hysteresis_ratio * D` voxels. `guaranteedRange()` is the range the window always covers:
`radius * D >= margin + ceil(range / res) + 1` (mathematically `ceil(range / res)` suffices; the `+ 1` absorbs the floating-point rounding of endpoints clipped at max range); the constructor warns when it is below `sensor_max_range`.

**Chunk lifecycle (`chunk_store.hpp`).** Chunks are Loading, Resident, Saving or Failed, changed only by the mapping
thread; I/O threads run self-contained load and save jobs. A load is issued only for an absent chunk and a chunk becomes
absent only after its save finished, so a load never reads an outdated file. A failed load leaves the file alone and
puts the chunk in Failed (scans skip it, `waitForWindow` does not wait for it); a failed save keeps the data in memory.
Both are retried after a delay that doubles per failure (1 s up to 60 s) and are logged once per failure streak (a
Failed chunk that leaves the window is remembered, up to the window's chunk count, so re-entering keeps its delay); while
saves fail the save cap cannot hold, which is logged and visible in `getPendingSaveCount()`; the server publishes it with the failure counters in
`/rolling_bonxai/chunk_stats`. With `flush_interval`,
changed chunks are also saved in the background (the chunk stays resident; it is not evicted or saved again until that
write is done). The destructor saves everything.

**Chunk files (`chunk_file.hpp`).** `<folder>/c_<x>_<y>_<z>.rbc`: a header (magic, version, voxel size, chunk size, key,
cell count, CRCs) and the sorted cells. Written to a temp file, fsynced, renamed, folder fsynced. Damaged files are moved
aside as `.corrupt`, and a file larger than any chunk is quarantined without reading it. `MAP_INFO` (written the same
way, compared field by field, rewritten if a crash left it empty, unless a chunk file there shows another map) refuses
a folder of another voxel or chunk size. A folder of the old engine (`<coord>/<coord>.chunk`) is refused untouched, as
is one whose subfolders cannot be read to check for it. `flock` on `<folder>/LOCK` keeps a second map
out of a folder that is in use.

**`RollingOccupancyMap`** ties these together: each `insertPointCloud()` moves the window, reconciles the store (or waits
for the window with `wait_for_window`), then integrates the scan.

## Data Flow Diagram

> The diagram below shows the engine before the rewrite (TransitionManager, policies, AsyncChunkManager); the data flow
> through the ROS server is unchanged.

The diagram below traces data from the incoming point cloud all the way to disk. Each node states the method and source file where that step lives.

```mermaid
flowchart TD

  A["📡 PointCloud2 subscriber<br/>/your/pointcloud/topic<br/>rolling_bonxai_server.cpp · pointcloudCallback()"]:::ros

  subgraph ROS["rolling_bonxai_ros · RollingBonxaiServer"]
    A --> B["TF lookup<br/>lookupTransform: sensor frame → map frame<br/>rolling_bonxai_server.cpp · pointcloudCallback()"]:::ros
    B --> C["PCL decode + Z-filter<br/>pcl::fromROSMsg → filter by occupancy_min/max_z<br/>rolling_bonxai_server.cpp · pointcloudCallback()"]:::ros
    C --> D["Transform points to map frame<br/>Eigen::Quaterniond rotation + translation<br/>rolling_bonxai_server.cpp · pointcloudCallback()"]:::ros
  end

  D -->|"std::vector&lt;Eigen::Vector3d&gt; + origin"| E

  subgraph ENGINE["rolling_bonxai · RollingOccupancyMap"]
    direction TB

    E["insertPointCloud()<br/>rolling_occupancy_map.cpp"]:::core

    E --> OCC["updateOccupancy()<br/>rolling_occupancy_map.cpp"]:::core
    E --> ROLL["updateRolling()<br/>rolling_occupancy_map.cpp"]:::core

    subgraph OCCBLOCK["Occupancy update — per point"]
      OCC --> CLS["Classify: hit or miss<br/>dist² ≥ max_range² → clip to max_range<br/>rolling_occupancy_map.cpp"]:::detail
      CLS --> DISP["Dispatch endpoint to active chunk<br/>active_chunks_.find(chunk_coord)<br/>rolling_occupancy_map.cpp"]:::detail
      DISP --> RAY["RayIterator: walk voxels source→endpoint<br/>Boundary-check: 6 int comparisons per voxel<br/>occupancy_map.hpp · RayIterator()"]:::detail
      RAY --> MISS["addMissPoint() on each intermediate voxel<br/>occupancy_map.cpp · addMissPoint()"]:::detail
      MISS --> FIN["updateFreeCellsPreRayTrace()<br/>per touched chunk after all points<br/>occupancy_map.cpp"]:::detail
    end

    subgraph ROLLBLOCK["Rolling update — per frame"]
      ROLL --> POLL["pollPendingLoads()<br/>Check futures → promote ready chunks<br/>rolling_occupancy_map.cpp"]:::detail
      POLL --> TM["TransitionManager::shouldTriggerTransition()<br/>5-state hysteresis machine<br/>transition_manager.cpp"]:::detail
      TM -->|"transition triggered"| PERF["performTransition()<br/>rolling_occupancy_map.cpp"]:::detail
      TM -->|"no transition"| NOOP["No I/O — update metadata only<br/>rolling_occupancy_map.cpp"]:::skip
      PERF --> BUILD["Build PolicyContext<br/>robot pos, current chunk, metadata<br/>chunk_loading_policy_interface.hpp"]:::detail
      BUILD --> LOAD["ChunkLoadingPolicy::shouldLoad()<br/>NeighborhoodPolicy / PlanarNeighborhoodPolicy<br/>/ TemporalNeighborhoodPolicy<br/>chunk_loading_policies.cpp"]:::detail
      LOAD --> ASYNC["AsyncChunkManager::loadAsync()<br/>Enqueue to priority load queue<br/>async_chunk_manager.cpp"]:::detail
      PERF --> EVICT["ChunkLoadingPolicy::shouldEvict()<br/>chunk_loading_policies.cpp"]:::detail
      EVICT -->|"dirty chunk"| SAVE["AsyncChunkManager::saveAsync()<br/>Move VoxelGrid → FIFO save queue<br/>async_chunk_manager.cpp"]:::detail
      EVICT -->|"clean chunk"| DROP["Lazy drop — erase from active_chunks_<br/>rolling_occupancy_map.cpp"]:::skip
    end
  end

  subgraph IO["AsyncChunkManager · worker threads<br/>async_chunk_manager.cpp"]
    ASYNC -->|"priority queue"| LW["loadWorkerLoop() × N threads<br/>FileStorageBackend::load()<br/>Deserialize .chunk → OccupancyMap<br/>async_chunk_manager.cpp"]:::io
    SAVE -->|"FIFO queue"| SW["saveWorkerLoop() × M threads<br/>Bonxai::Serialize() → .chunk file<br/>YAML → .timestamp file<br/>async_chunk_manager.cpp"]:::io
    LW -->|"std::future resolved"| POLL
  end

  subgraph DISK["FileStorageBackend · disk<br/>file_storage_backend.cpp"]
    SW --> DF["&lt;base_dir&gt;/x_y_z/<br/>  x_y_z.chunk  (binary)<br/>  x_y_z.timestamp  (YAML)"]:::disk
    DF -->|"on load request"| LW
  end

  subgraph ACTIVE["Active chunks in memory<br/>chunk_storage.cpp / common.cpp"]
    DISP --> MC["ManagedChunk<br/>addHitPoint() / addMissPoint()<br/>markDirty() on every write (getMutableMap)<br/>common.cpp / occupancy_map.cpp"]:::chunk
  end

  subgraph PUB["Stats timer · rolling_bonxai_server.cpp · publishStats()"]
    MC -->|"stats_timer_ fires"| V1["/rolling_bonxai/occupied_voxels<br/>sensor_msgs/PointCloud2"]:::pub
    MC -->|"stats_timer_ fires"| V2["/rolling_bonxai/chunk_stats<br/>rolling_bonxai_msgs/ChunkStats"]:::pub
    MC -->|"stats_timer_ fires"| V3["/rolling_bonxai/quick_occupancy_stats<br/>rolling_bonxai_msgs/QuickOccupancyStats"]:::pub
    MC -->|"chunk_vis_timer_ fires"| V4["/rolling_bonxai/chunk_markers<br/>visualization_msgs/MarkerArray"]:::pub
  end

  classDef ros fill:#E6F1FB,stroke:#185FA5,color:#0C447C
  classDef core fill:#EAF3DE,stroke:#3B6D11,color:#27500A
  classDef detail fill:#F1EFE8,stroke:#5F5E5A,color:#2C2C2A
  classDef io fill:#FAEEDA,stroke:#854F0B,color:#633806
  classDef disk fill:#EEEDFE,stroke:#534AB7,color:#26215C
  classDef chunk fill:#E1F5EE,stroke:#0F6E56,color:#04342C
  classDef pub fill:#FAECE7,stroke:#993C1D,color:#4A1B0C
  classDef skip fill:#F1EFE8,stroke:#B4B2A9,color:#5F5E5A
```

### Node colour key

| Colour | Layer |
|--------|-------|
| Blue | `rolling_bonxai_ros` — ROS 2 entry point |
| Green | `RollingOccupancyMap` — core orchestrator |
| Gray | Per-step detail inside update phases |
| Amber | `AsyncChunkManager` — I/O worker threads |
| Purple | `FileStorageBackend` — disk storage |
| Teal | `ManagedChunk` — active in-memory chunks |
| Coral | Published ROS 2 topics |

### Source file quick-reference

| Method(s) in diagram | File |
|----------------------|------|
| `pointcloudCallback()` | `rolling_bonxai_ros/src/rolling_bonxai_server.cpp` |
| `insertScan()`, `integrate()` | `rolling_bonxai/src/rolling_occupancy_map.cpp` |
| `exactRay()`, `bresenhamRay()` | `rolling_bonxai/include/rolling_bonxai/ray.hpp` |
| `ChunkGeometry`, `floorDiv()` | `rolling_bonxai/include/rolling_bonxai/voxel_key.hpp` |
| `Window::update()`, `guaranteedRange()` | `rolling_bonxai/include/rolling_bonxai/window.hpp` |
| `ChunkStore::reconcile()`, `flush()` | `rolling_bonxai/src/chunk_store.cpp` |
| `ChunkFiles::save()`, `load()` | `rolling_bonxai/src/chunk_file.cpp` |
| `publishStats()`, `publishChunkVisualization()` | `rolling_bonxai_ros/src/rolling_bonxai_server.cpp` |

---

## Known Limitations

Behaviour the code has today that users and contributors should know about. Performance hotspots and their proposed fixes are in [devlogs/2026-10-10/](devlogs/2026-10-10/).

- **Endpoints outside the resident window are dropped (counted in `getCounters()`), and so are the ray voxels outside it.** Their rays are still traced through the resident chunks. With `guaranteedRange() >= max_range` this happens only while chunks are still loading; `wait_for_window` removes that too, at the cost of blocking.
- **The on-disk map is not a snapshot.** A crash loses the updates of resident chunks since their last save: at most about `flush_interval` (server default 60 s; library default 0 = until the chunk leaves the window).
- **While saves fail, memory grows.** Unsaved chunks are kept rather than dropped; the store logs the failure and the cap overrun once, and `getPendingSaveCount()` shows how many chunks wait.
- **Chunk files are not compressed and the folder grows with the distance driven** (10 bytes per stored cell).
- **Old `.chunk` folders are not read** (new format `.rbc`): such a folder is refused with an error, not converted. The temporal policy is not supported.
- **Ignored parameters:** Rolling Bonxai reads `stats.quick_stats` and `server.cleanup_interval_sec` but doesn't use them. It always publishes quick stats, has no periodic cleanup, and has no verbose stats message. `base_frame_id` is unused by both mappers.
- **Bonxai's 1 Hz stats walk the whole map** on the mapping thread, costing ~14–21% of its CPU on large maps, made worse by a software popcount (the build lacks `-mpopcnt`).
- **`rolling_bonxai_ros/launch/zed2i_wrapper.launch.py` is a copy of the `bonxai_ros` one.** It loads `zed2i.yaml` from `bonxai_ros`, and its usage text names a launch file that doesn't exist. Untested.

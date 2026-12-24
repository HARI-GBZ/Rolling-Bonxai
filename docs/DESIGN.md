# Rolling-Bonxai: making the known bugs impossible by construction

A design note for a rewrite, with a working implementation to look at. Draft, 2026-12-22.

This follows up issue #44. The maintainer plans a major rewrite next year and expects that recent fixes in Bonxai core might
solve some of the correctness problems. This note:

1. checks precisely which ones core solves;
2. separates our earlier fixes into root-cause fixes and patches;
3. proposes a structure in which each bug class cannot happen.

Everything below is implemented on branch `rewrite-2027`: commits on upstream `main` 2991a65, ported tests included.
It is meant to be read, not merged as is. Evidence is in `APPENDIX_A_evidence.md`, sources in `APPENDIX_B_sources.md`, and
benchmark commands in `BENCH.md`.

## 1. What upstream Bonxai core fixes, and what it does not

Bonxai `main` (ba87a80, read 2026-12-22) has these changes. Rolling-Bonxai vendors a copy from before February 2026, so it
has none of them.

| Upstream change | Effect on plain Bonxai | Effect on the Rolling-Bonxai bugs |
|---|---|---|
| #61 (Jul 2026): per-scan `flags` instead of the cyclic `update_id`; exact Amanatides-Woo rays (the new default); "a hit always wins" | Fixes the 1-2-3 id aliasing and the order dependence. The PR itself measured 9.2 M lost updates on a real dataset. | **None directly.** Each chunk is its own map, and `ProbabilisticMap::updateFreeCells(origin)` traces rays inside its own grid only, so it cannot carve rays that cross chunks. Rolling must copy the *idea* (transient marks), not call the function. |
| #84: serialization rejects truncated streams and bad headers | Partial files throw instead of loading as garbage. | Helps the "partial file accepted" bug only after re-vendoring and catching the exception. It does not help with in-place truncating writes, load-before-save, the lack of fsync, or bit flips (no checksum). |
| #81, #78, #80, #82: voxel size check, move semantics, pool alignment | Memory safety in plain use. | Useful when re-vendoring. Unrelated to the #44 bugs. |
| #79/#85: `getOccupiedVoxels(points)` returns voxel centres | Fixes the off-by-half-voxel output. | The vendored copy and the rolling map still return corners. |
| #83: reject non-finite points | **Declined** upstream ("the caller's job"). | Rolling-Bonxai has to filter them itself. |

These are still broken in Rolling-Bonxai `main` (2991a65), and core changes do not touch them:

- voxels owned by two chunks;
- per-point endpoint/ray interleaving;
- the 1-2-3 id cycle in the vendored `OccupancyMap` (also in the plain server);
- the destructor not saving;
- load-before-pending-save;
- truncating writes;
- partial files accepted;
- stale ids after reload;
- the window stalling on slopes;
- the robot throwing on a negative chunk face;
- a NaN origin hanging the ray loop.

All of these are proven by failing tests on `main` (issue #44 and our audit).

Two divergences of the vendored copy from upstream need a decision:

- `UnknownProbability` is hard-coded to 28 (upstream: `logods(0.5) = 0`), so every cell starts slightly "occupied".
- `isUnknown` means "log-odds equals the threshold" rather than "never observed".

The rewrite keeps 28, so it stays bit-identical with the plain map of this repository. This is a one-line change if the
maintainer wants upstream's 0.

## 2. Our earlier fixes: which are root-cause fixes and which are patches

| Fork branch fix | Verdict | Why |
|---|---|---|
| pr1 ownership: ties round up, `isPositionInChunk` via the same float expression | **Patch** | Floats still decide ownership. It is correct only because two float expressions were made identical and monotone. A chunk size that is not a multiple of the voxel size keeps it fragile. |
| pr1 endpoints first, then rays | **Proper** (semantics) | Same order as plain Bonxai and OctoMap. Kept. |
| pr1 ids count up, reset at INT32_MAX, reset on load (pr2) | **Patch** | Scan state stays stored in cells, so it needs resetting on load and at wrap, and it costs 4 bytes per cell on disk. Upstream #61's transient marks remove the whole class. |
| pr2 load waits for a queued save (per-chunk wait in the I/O pool) | **Patch** | Correct under TSan, but a load thread blocks, and ordering depends on locks in two places. |
| pr2 temp file + rename, reject truncation, destructor drain (30 s timeout) | **Half** | Atomic against crashes, but no fsync, so not against power loss. A fixed temp name was shared by writers. No checksum, so bit flips load. Data is lost after the timeout. |
| pr3 per-axis reference move + start-up reach warning | **Proper** rule, approximate bound | The rule is the right one. The float reach rule `(R - h) * size >= range` is off by up to two voxels: the shipped config passes with equality yet leaves a 0.1 m gap. |
| pr4 one ray per distinct endpoint voxel, chunk lookup per crossing | **Proper** | Kept as is in the rewrite. |

## 3. The design

### 3.1 One integer key defines everything

A point becomes `k = floor(p / res)` exactly once (`Bonxai::PosToCoord`). From then on, everything is integer arithmetic:

- `chunk(k) = floor_div(k, D)`, where `D = round(chunk_size / res)` voxels;
- chunk `c` owns the keys `[c*D, (c+1)*D)`.

**Root cause removed.** Ownership no longer depends on two float paths agreeing, so a voxel has exactly one owner.

**Chunk alignment.** Chunks are corner-aligned. Centred chunks would need odd `D`, or a half-voxel offset that brings floats back.

**Cost.** One integer division per chunk crossing. The cursor caches the chunk's key box, so most voxels cost six compares.

**Alternatives rejected.**

- Epsilon-biased `floor` (voxblox adds `1e-6` before `floor`, and its own comment warns it "doesn't always compute the correct
  grid index"): still float.
- Keeping metric chunk bounds: that is the current design.

**Uncertainty.** `floor(p * inv_res)` can differ from `floor(p / res)` in the last ulp. This is harmless, because only one
function is ever used. Bit-identity across compilers needs `-ffp-contract=off` and no `-ffast-math`.

### 3.2 A scan is a set

The semantics are the same as upstream #61. For each scan:

1. **Endpoints.** Clip each point at `max_range`. Mark its voxel `Hit`, or `Free` for a clipped point; a hit wins. Remember
   each distinct voxel once.
2. **Rays.** Walk from the sensor to each distinct endpoint voxel. A voxel that is still unmarked gets its miss now and is
   marked. An endpoint in a chunk that is not resident is not updated (and is counted), but its ray is still walked
   through the resident chunks; these keys have no cell to mark, so they are deduplicated by sort + unique.
3. **Apply.** Give every endpoint voxel exactly one hit or miss, then clear all marks.

The marks are 4 bits of a 4-byte cell (log-odds in 28 bits). They are zero between scans, so nothing scan-related is stored,
saved or reloaded.

**Root causes removed.**

- A later ray can no longer erase an earlier hit (interleaving).
- The id cycle and stale ids after reload are gone.
- The result is independent of point order; this is tested by shuffling.

**Why the ray goes to the voxel centre.** OctoMap traces to the exact endpoint. Tracing to the centre makes the ray a function
of the end key alone, so deduplicating endpoints per voxel is exact (no approximation). That deduplication was one of the main
savings in pr4.

**Rays.** Exact Amanatides-Woo is the default (as upstream). The old Bresenham walk is kept as `RayMode::Approximate`: it is
cheaper (the exact walk costs about 30 % more in the synthetic benchmark) but skips part of the crossed voxels.

**Cost.** Same work as plain Bonxai, plus one chunk lookup per crossing. Memory is 4 B/cell, half of the vendored 8 B
`CellOcc`.

**Alternatives rejected.**

- A 32/64-bit scan epoch per cell: +4 to 8 B/cell, and it must be reset or ignored on load.
- A per-scan hash set of touched keys: allocations and hashing on the hot path.
- Upstream's bitmap per leaf (Bonxai #89) is faster still and compatible with this design. It is left for later.

**The occupancy maths, so that the parameters are chosen knowingly.**

With hit 0.7 (+0.847), miss 0.4 (-0.405), and clamps 0.12/0.97 (-1.992/+3.476):

- a free voxel becomes occupied after **3** hit scans;
- a saturated occupied voxel needs **9** see-through scans to read free again.

One update per voxel per scan means the speed depends on the scan rate, not on the point density, as in OctoMap. Two semantic
differences from OctoMap remain and are deliberate:

- the clipped max-range voxel gets a miss (OctoMap leaves it alone);
- the ray ends at the voxel centre.

### 3.3 Window: a key-space box, one axis at a time, with a provable reach

The reference chunk `ref` moves per axis. An axis moves only when the sensor key leaves `[ref*D - m, (ref+1)*D + m)`, where
`m = round(h*D)`, and then it jumps straight to `floor_div(key, D)`. So after every update, the sensor is at most `m` voxels
outside `ref` on each axis. A slow axis can never hold back a fast one, which was the slope stall.

**Coverage theorem.** A point within range `r` of the sensor has a key within `ceil(r/res)` of the sensor key, because
`floor(a) - floor(b) < a - b + 1`. Both ray walks stay inside the key box of their two ends. So every endpoint and every ray
voxel is inside the window `[ref - R, ref + R]` when `R*D >= m + ceil(r/res)`. The code asks for one voxel more:

```
R*D >= m + ceil(r/res) + 1
```

The extra voxel is a floating-point guard, not part of the maths: a max-range endpoint is clipped as
`source + d * (r / |d|)`, and with the source just below a voxel boundary it lands one voxel beyond `ceil(r/res)` (test
`Window.ClippedEndpointCanNeedTheExtraVoxel`: 91 voxels for 9.0 m at 0.1 m).

`guaranteedRange()` returns the largest such `r`, and the constructor warns when it is below `max_range`. The config that
shipped (R 2, 5 m, h 0.2) gave **8.9 m < 9 m**, which explains the residual drops measured on NCLT. The YAML now uses h 0.15
(margin 8 voxels, 9.1 m), and a test reads the shipped YAML and checks the rule. Radius 3 gives 14.1 m. `hysteresis_ratio`
must lie in [0, 1] and is checked before the margin is computed.

**Tests.** 480,000 random rays from sensors on faces, edges and corners stayed inside the window, and lag stayed within `m`
over 400,000 random-drive positions.

**Shapes and hysteresis.** Planar windows are a per-axis radius, either relative or with absolute z rows; the latter gives no
z guarantee and says so. A move back needs `2m` of travel, so there is no back-and-forth at a face.

**Alternatives rejected.**

- A ball of chunks: about 52 % of the memory for large R, but harder to reason about. It is possible later.
- Velocity-based prefetch (the temporal policy): dropped. It cannot improve the guarantee, only load latency.

### 3.4 Chunk lifecycle with one owner

```
(absent) -want-> Loading -done-> Resident -unwant, dirty-> Saving -done-> (absent)
              unwant: cancel/drop     unwant, clean: drop     wanted again: Resident (same grid, no I/O)
                 |   ^                                        save failed: data kept, retried after a delay
         failed  v   | retry due
                 Failed  (unwant: drop; the file is never touched)
```

Only the mapping thread reads or changes chunk state. I/O threads get self-contained jobs and return results through one
queue.

**Why load-before-save cannot happen.** A load is issued only for an absent chunk, and a chunk becomes absent only after its
save completed. While a chunk is Saving, its grid is shared read-only with the writer and the map does not touch it, so no lock
protects cells.

**Failures.**

- A failed load (EIO, EACCES, an incompatible file) leaves the file alone; nothing is created in its place, so nothing can
  be saved over it. The chunk is `Failed`: scans skip it, `waitForWindow` does not wait for it, and it is retried after a
  delay that doubles per failure (1 s up to 60 s). It is logged once per failure streak and once when it loads. (Before
  the review, the slot was erased and the next reconcile read the file again: one unreadable file cost every scan its
  whole `window_wait_timeout` and logged tens of thousands of lines.)
- A failed save keeps the data in memory and is retried after the same growing delay (`flush()` retries at once). A chunk
  the window wants back first becomes Resident again, still dirty. A failing disk is logged once when saving starts to
  fail and once when it works again.
- Queued loads of chunks that left the window are cancelled.
- Any exception inside an I/O job becomes a failed result; a job is counted in flight only once queued, and the
  destructor catches whatever `flush()` throws, so shutdown can neither hang nor throw.
- An exception in the middle of a scan clears the per-scan marks (scope guard); the updates already applied stay.

**Memory bound.**

- Resident chunks are at most `W = (2R+1)^3`, the window.
- Chunks waiting to be written are capped; the default is `W`, and `reconcile` waits beyond it.
- Loading and Failed slots hold no grid.

So grids in memory are at most `2W`, and each is at most `D^3 * 4 B` of cells plus Bonxai leaf overhead. For R 2, D 50 that is
62 MB of cells per W in the dense worst case; real scenes are sparse.

**This bound holds only while saves succeed.** When the disk fails, dropping unsaved chunks would lose map data, so they
are kept and memory grows. The store logs an error when the cap is exceeded, and `getPendingSaveCount()` shows how many
chunks wait; a supervisor can act on it.

**Periodic save.** With `flush_interval` (server default 60 s, library default 0), before each scan up to 4 dirty resident
chunks whose last save or load is at least that old are encoded on the mapping thread and written by an I/O thread. The
chunk stays resident and becomes clean. Until that write is done the chunk is neither saved again nor evicted, so no write
lands after a newer one and no load reads the file before it. A change is therefore on disk within about one interval
(plus a few scans when many chunks are dirty). Cost: each changed chunk is rewritten at most once per interval.

**Leaf alignment.** `D` not being a multiple of the 8-voxel leaf leaves partial leaves at every chunk face. `D = 48` or `64`
would avoid that. Not yet done.

**Determinism.** The map is a function of the input and of which chunks were resident at each scan. With `wait_for_window`
the latter is fixed too. Tested: 0, 1 and 6 I/O threads give an identical map and byte-identical files. Without
`wait_for_window`, timing changes only which endpoints are dropped, and those are counted.

**Alternatives rejected.** Per-chunk mutexes and condition variables (pr2), because waits sit in load threads and the lock
order spans two classes.

### 3.5 Persistence: one file per chunk, replaced atomically, verified on load

**Writing.** Write a unique temp file → `fsync(file)` → `rename` over the chunk → `fsync(dir)`.

**Format.** A 56-byte header carries:

- magic, version and an endian mark;
- voxel size, `D` and the chunk key;
- the cell count, a payload CRC-32 and a header CRC-32.

The payload is cells sorted by key, as `{u16 x,y,z; i32 log-odds}`, so equal maps give equal bytes. Temp files left by a
crash are deleted at start.

**The folder.**

- `MAP_INFO` is written like a chunk (temp, fsync, rename, directory fsync), parsed into its fields and compared by value;
  it refuses a folder of another format, voxel size or chunk size. An empty or incomplete `MAP_INFO` (a crash of a writer
  that did not sync) is rewritten with a warning, since every chunk file checks its own voxel and chunk size anyway.
- One map per folder: `open()` takes `flock(LOCK_EX | LOCK_NB)` on `<folder>/LOCK` before touching anything and holds it
  for the map's lifetime. A second map fails at start and deletes nothing; the kernel drops the lock if the process dies.
- **A folder of the old engine (`<coord>/<coord>.chunk`, no `MAP_INFO`) is refused** with an error, before anything is
  written. Alternatives: warn and take it over, or convert it. Taking it over hides the old map without a word (the
  reviewer saw 0 warnings), and a warning in a log is easy to miss while the new `MAP_INFO` commits the folder. Refusing
  loses nothing and is reversible: the user picks a new folder or moves the old map. A converter is possible later
  (open question 4).

**Loading.**

- The exact length and both CRCs must match. Anything else is renamed to `.corrupt` and the chunk starts empty, with a
  counter and a log line.
- A valid file of another format is left alone.
- A file larger than any chunk can be (`56 + D^3 * 10` bytes) is quarantined from its size, without reading it.

**Crash reasoning.** At every instant, the name points to a complete old or a complete new inode. The data is on disk before
the rename, so after a power loss a chunk is its last or its previous version, never a mix. This assumes a POSIX file system
with atomic rename (ext4, xfs); it is not tested on network file systems.

The map is not a global snapshot. Chunks are independent, and a crash loses the updates of resident chunks since their last
save: at most about one `flush_interval` (§3.4).

**Tests.**

- Every truncation length, padding, and bit flips sampled across the whole file are rejected: 3,294 of 3,294.
- Fault injection on open, write (torn), fsync, rename and dirsync each leaves the previous file loadable.
- A concurrent reader never saw a partial file in 300,000 reads.

**Not done.**

- Compression. Earlier, zlib cut chunk files 30x; the version field allows adding it.
- A bound on disk growth.
- A converter for old `.chunk` folders.

### 3.6 API

The constructor, `insertPointCloud`, the queries, `getStats`, `getChunkStates`, `getPendingChunks` and the counters are kept,
so the ROS server builds unchanged apart from two new parameters.

New:

- `forEachCell`;
- `flush()`;
- `waitForWindow(pos, timeout)`;
- `getCounters()`, which reports dropped endpoints, skipped ray voxels, skipped scans and non-finite points;
- `getStoreCounters()`;
- `getGeometry()` and `getWindow()`;
- `getPendingSaveCount()`;
- `AllParameters::ray_mode`, `wait_for_window`, `window_wait_timeout` and `flush_interval`;
- `AllParameters::testing` (`TestHooks`: I/O fault hook, scan fault hook). The hooks are kept so the failure paths stay
  tested, but grouped under one clearly named member that no configuration path sets;
- `rayModeFromName()`, which rejects unknown names;
- `ChunkStoreConfig::retry_backoff`, `ChunkStore::saveOlderThan()`, `failedCount()`, `pendingSaveCount()`;
  `ChunkFiles::open()` returns a warning text, `ChunkFiles::write()` writes encoded bytes, and `ChunkFiles` is not
  copyable (it holds the folder lock).

**Thread model.** The map object is single-threaded: inserts and queries come from one thread. The ROS node's
single-threaded executor already ensures that. Only the store's I/O pool runs in parallel.

**Breaks:**

- removed `getCoordinateSystem`, `getActiveChunks`, `getMapFactory` and `getOptionsFactory`;
- the temporal policy is rejected;
- chunks are corner-aligned, and `chunk_size` is rounded to whole voxels (with a warning);
- voxel points are centres;
- the default ray walk is exact;
- the file format is new (`.rbc`); an old folder is refused with an error;
- a second map on a folder in use is refused (`LOCK`);
- `hysteresis_ratio` must lie in [0, 1];
- an unknown `rolling.ray_mode` is an error (it fell back to exact before);
- the server saves changed chunks every 60 s by default (`rolling.flush_interval_sec`);
- load and save threads are one pool;
- `shutdown_timeout` is unused, because shutdown saves everything;
- the `.timestamp` files are gone.

The vendored `OccupancyMap` keeps only our id fixes, cherry-picked, plus one more: a map built from a saved grid marks
every cell "never updated", because its counter starts again (review M7).

## 4. Migration path

1. **Optional:** the maintainer merges the fork branches pr1 to pr4 as they are. They fix `main` now, inside the current
   structure.
2. The first two rewrite commits add only new files: keys, window and rays, then files and lifecycle. Each builds on `main`
   without changing behaviour, so they can land and be reviewed alone.
3. Commit 3 switches `RollingOccupancyMap` to the new core and deletes what it replaces. If pr1 to pr4 landed first, the
   conflicts are in files this commit deletes or rewrites, and the ported `test_invariants.cpp` supersedes theirs.
4. Then re-vendor upstream Bonxai and choose the unknown prior (28 or 0).

## 5. Test plan, and status on the branch

| Property | Test | Status |
|---|---|---|
| Whole map (memory + files) equals a reference model of §3.2, with eviction and reload, both ray modes | `test_rolling` Differential | **pass**, 1.31 M / 1.15 M voxels, 0 differ, 0 dropped |
| Equals this repository's plain `OccupancyMap` | `test_rolling`, `test_invariants` I1 | **pass**, 0 differ |
| Order independence, determinism over thread counts (files byte-identical) | `test_rolling` | **pass** |
| Ownership, exact rays conservative, window lag and coverage | `test_core` | **pass** |
| Persistence: damage, faults, torn reads, stale reload under churn, failed I/O keeps data, memory bound | `test_persistence` | **pass** |
| The audit's 24+ invariant tests, ported (same names and scenes) | `test_invariants` | **pass**, 29/29 |
| Failure handling: load/save backoff, failing disk reported once, oversized file, torn or reformatted `MAP_INFO`, old folder refused, folder lock, a throwing I/O job at shutdown (child process) | `test_persistence` | **pass** |
| Rays to non-resident endpoints, hit beats miss, unreadable chunk does not stall scans, failing saves visible, periodic save after a crash (child process) and beside eviction, bad hysteresis | `test_rolling` | **pass** |
| Shipped YAML keeps the reach rule; why the rule has `+ 1`; `ray_mode` names | `test_core` | **pass** |
| Sanitizers | ASan/UBSan on all 5 binaries, TSan on the 3 threaded ones | **pass**, 0 reports (on 073c47d) |
| Real data (NCLT, Koide), compared with the plain map | `BENCH.md` | **run**: no voxel missing on either side; value differences only where a hit and a clipped max-range miss share a voxel (NCLT, diagnosed) |
| Running ROS node: failed saves shown in `ChunkStats`, retried by the 1 s timer once scans stop | `test_chunk_stats_save_failures.py` | **pass** |

Every finding of an independent review of the branch (I1–I5, M1–M7 and two nits) is fixed, each with a test that failed
before its fix (or, for the M1 test, against a mutant); APPENDIX_A §5 lists them.

**Performance** (synthetic drive, developer machine, same source compiled against each tree; APPENDIX_A §3):

| Tree | ms per scan | Peak RSS |
|---|---|---|
| upstream `main` | 18.3 | 89 MB |
| our `pr4-speed` | 5.2 | 34 MB |
| rewrite, Bresenham | **4.3** | 33 MB |
| rewrite, exact | 5.6 | 34 MB |
| plain map (keeps everything) | 3.3 | 66 MB, growing |

Real-data results (NCLT, Koide) are in `BENCH.md`.

## 6. Open questions for the maintainer

1. Unknown prior: keep 28 (bit-compatible with the vendored map) or move to upstream's 0?
2. Default radius: the shipped radius 2 covered 8.9 m for a 9 m range; the branch now ships hysteresis 0.15 (9.1 m). Is that
   the preferred fix, or radius 3 (14.1 m, about 2.7 times the chunks)?
3. Should the default ray walk be exact? It carves more free space and costs about 30 % more CPU (synthetic benchmark).
4. Is a converter for old `.chunk` folders needed, or is a fresh folder acceptable?
5. The server now saves changed chunks every 60 s (`flush_interval_sec`). Is that a good default for the target disks, or
   should it be off by default like the library?
6. Should the clipped max-range voxel get a miss (Bonxai) or be left alone (OctoMap)?
7. Is a better Bonxai core API worth proposing upstream? This would be a scan integrator templated on a cell accessor, so that
   chunked maps reuse it instead of copying the three passes.

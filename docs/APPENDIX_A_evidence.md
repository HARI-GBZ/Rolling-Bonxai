# Appendix A: evidence for branch `rewrite-2027`

Branch `rewrite-2027` of the fork. The base is upstream `main` 2991a65. The first ten commits, oldest first (later ones in
§5 and §6):

| Commit | Change |
|---|---|
| 1fb896d, 69d9fdc | Cherry-picks of our id fixes into the vendored plain `OccupancyMap`. This is the reference of the differential tests. |
| cb607f6 | Integer keys, the window and the ray walks, plus `test_core`. Adds new files only. |
| d9057b7 | Chunk files and the chunk lifecycle, plus `test_persistence`. Adds new files only. |
| 530e46a | `RollingOccupancyMap` on the new core. Removes the replaced parts. Adds `test_rolling` and the ported `test_invariants`. |
| 79d8528 | `bench_synthetic`. |
| cea71ea | ROS server: the `ray_mode` and `wait_for_window` parameters. |
| 7bb2728 | Vendored `RayIterator`: multiply instead of a left shift of a negative int. UBSan flagged it. |
| c49a97a | ARCHITECTURE.md, USAGE.md and the repository's CLAUDE.md. |

Sections 1-5 ran on a developer machine (i7, 4 cores, `-j2`, other load present), ROS 2 Jazzy, gcc 13, no public
datasets. Section 6 has the runs on public data.

## 1. Tests (Release)


| Binary | Tests | Key numbers |
|---|---|---|
| `test_core` | 9/9 | 3,054 keys, each with exactly one owner. 3,000 exact rays checked against 11.9 M samples of their segments: no crossed voxel missed. Bresenham is identical to the original `RayIterator` on 20,000 random rays. Lag at most 10 voxels per axis over 400,000 random-drive positions (9,416 reference moves). 480,000 rays within `guaranteedRange()`, all inside the window. |
| `test_persistence` | 10/10 | 3,294 of 3,294 damaged files rejected. Fault injection on open, write (torn), fsync, rename and dirsync: the previous file stays complete. 0 partial files in about 300,000 concurrent reads during 200 replacements. Churn with 0, 1, 4 and 8 I/O threads: 8,019, 4,995, 5,108 and 5,131 reloads, 0 stale. Failed saves keep the data and land after recovery. A failed load leaves the file byte-identical. At most 2 grids in memory with a save cap of 30. |
| `test_rolling` | 8/8 | Whole map (memory plus files) against the reference model, after a 40 m drive out and back with eviction and reload. Exact: 1,314,751 voxels, 0 differ. Approximate: 1,148,713 voxels, 0 differ. 82 saves, 1,078 loads, 0 dropped. Against the plain `OccupancyMap`: 0 differ. Shuffled points: 0 differ. 0, 1 and 6 I/O threads: 712,694 voxels and 48 files identical byte for byte. Restart keeps everything. Bad input is skipped. |
| `test_invariants` (ported) | 29/29 | I1 against plain Bonxai: 67,618 voxels, 0 differ, 0 duplicates. I3 evict and reload: 0 differ, and 0 after 20 more scans. I4 load right after save: 125,000 of 125,000 cells. I5: a truncated file is quarantined. I6: 0 empty files seen. I8 shutdown: 0 lost of 44,601. I9: 1,694,622 = two hits. ReachRule radius 2 and 3, 4 directions: 0 drops. |
| `test_common` | 76/76 | Unchanged upstream tests of `common.hpp`. |

**Porting `test_invariants`.** The same test names, scenes and expectations were kept. Internals are now reached through the
public API: `forEachCell`, `waitForWindow`, `flush`, `ChunkStore` and `ChunkFiles`. Two tests changed meaning:

- `TwoSavesOfOneChunkKeepTheNewest` now checks that two concurrent writers leave one complete file. The map never issues two
  saves of one chunk, so "newest" is guaranteed by the store, not by the file layer.
- `FailedLoadReportsThroughTheFuture` now injects a read fault and checks that the chunk is retried and the worker survives.
  There are no futures and no factories any more.

## 2. Sanitizers

- **ASan + UBSan** (`-fno-sanitize-recover=undefined`, leaks on): all 5 binaries pass, with 0 reports. The first run aborted in the vendored `RayIterator` (a left shift of a negative value, already known
  from the audit), which commit 7bb2728 fixed.
- **TSan** (run with `setarch -R`): test_persistence 10/10, test_rolling 8/8, test_invariants 29/29, 0 warnings.

## 3. Synthetic benchmark

300 scans x 30,000 points; the same `bench_synthetic.cpp` compiled with `g++ -O3` against each tree.

The setup:

- 300 scans of 30,000 points (32 beams);
- 0.3 m per scan over a slope and 400 boxes;
- 0.1 m voxels, 5 m chunks, hysteresis 0.2, range 9 m;
- the same source compiled against each tree;
- two interleaved runs on core 2, means over both.

| Tree | Radius | Rays | ms/scan mean | p95 | Peak RSS | Dropped endpoints |
|---|---|---|---|---|---|---|
| upstream `main` | 2 | Bresenham | 18.3 | 41.8 | 89 MB | 79,105 |
| `pr4-speed` (our fixes) | 2 | Bresenham | 5.2 | 15.3 | 34 MB | 61,172 |
| rewrite | 2 | Bresenham | **4.3** | 12.6 | 33 MB | 449 |
| rewrite | 2 | exact | 5.6 | 16.5 | 34 MB | 449 |
| `pr4-speed` | 3 | Bresenham | 5.2 | 15.2 | 40 MB | 59,968 |
| rewrite | 3 | Bresenham | **4.2** | 12.3 | 35 MB | 0 |
| rewrite | 3 | exact | 5.7 | 18.0 | 35 MB | 0 |
| plain `OccupancyMap` (keeps everything) | – | Bresenham | 3.3 | 10.6 | 66 MB, growing | 0 |

**How to read the table.**

- **Speed.** The rewrite is 4.2x faster than `main` and 17 % faster than `pr4-speed`, at the same or lower memory. Exact rays
  cost about 30 % more than Bresenham.
- **Dropped endpoints of `main` and `pr4`.** These are mostly the first two scans: the old code integrates a scan before it
  updates the window, so the cold-start scans find no chunks.
- **Dropped endpoints of the rewrite.** The rewrite updates the window first. Here the loads of absent files finished within
  the first `reconcile`, so nothing was dropped at radius 3. That is timing on this machine, not a guarantee; use
  `wait_for_window` for one. The 449 drops at radius 2 are the 0.1 m gap between the 8.9 m guarantee and the 9 m range.
- **Determinism.** Map hashes were identical across the repeats of every configuration, for every tree.
- **Comparability.** The voxel counts in memory differ between trees, because chunk alignment, and therefore the resident
  region, changed. That is why the hashes are not compared across trees.
- **Timings.** Two repeats on a shared developer machine. Ratios are meaningful; absolute times are not comparable with the earlier
  desktop runs on public data (148 → 26 ms on NCLT, in issue #44).

## 4. Not done at that point (12-22; see §6 for what was done since)

- Real data (NCLT, Koide): done later, §6 and `BENCH.md`.
- The ROS node has not run. It was only built.
- Power loss has not been tested; the reasoning is in DESIGN §3.5.
- Multi-hour memory flatness is not tested.
- Disk growth is not measured with the new format.
- The vendored plain server (`bonxai_ros`) is untouched apart from the shift fix.

## 5. Review fixes (independent review of the branch, after 16fe096)

Each fix is one commit with a test that failed before it, checked by running the test before the fix was written (or, where
the fix adds the API the test needs, against a mutant that restores the old behaviour).

| Finding | Commit | Test | Before the fix |
|---|---|---|---|
| M7 loaded grid keeps update ids | d38951d | `OccupancyMapTest.ConstructionFromGridUpdatesEveryScan` (bonxai_map) | failed: scan 0 after loading skipped the cell |
| Nit: test hooks in public params | 78a3cde | refactor (moved to `AllParameters::testing`) | n/a |
| M6 hysteresis checked late | 55ef21a | `Rolling.BadHysteresisIsRejected` | failed for 1.5, 1e12, inf (no error) |
| Nit: ray_mode typo | 2552269 | `Rays.RayModeNamesAreChecked` | failed against the old mapping (4 failures) |
| M1 hit beats miss untested | d8172f0 | `Rolling.HitBeatsMaxRangeMissInTheSameVoxel` | test only: fails with the "hit wins" branch removed |
| M2 shipped config 8.9 m < 9 m; the +1 | 4e34320 | `Window.ShippedParametersCoverTheRange` (reads the YAML); `Window.ClippedEndpointCanNeedTheExtraVoxel` | failed: covers 8.9 m, max_range 9.0; the second shows 91 = ceil + 1 voxels |
| I1 ray of a non-resident endpoint dropped | 44a0015 | `Rolling.RayToNonResidentEndpointClearsResidentVoxels` | failed: mid-ray voxel not free, 0 skipped ray voxels |
| I4 MAP_INFO not crash-safe | b7e2be4 | `ChunkFile.TornMapInfoIsRewritten`, `ChunkFile.MapInfoIsComparedByValue` | failed: open() threw on empty, partial and reformatted MAP_INFO |
| I5 old folder taken over | 1a1fd42 | `ChunkFile.OldFormatFolderIsRefused` | failed: no error, MAP_INFO written into the old folder |
| M5 no folder lock | f010dcd | `ChunkFile.SecondUserOfAFolderIsRefused` | failed: no error, the live temp file deleted |
| I2 load retry storm | 86c853e | `ChunkStore.PermanentLoadFailureIsBackedOff`, `ChunkFile.OversizedFileIsQuarantinedWithoutReadingIt`, `Rolling.UnreadableChunkDoesNotStallScans` | failed: 5 scans 1.5 s, 229,632 error lines; bad_alloc on a 1 TiB sparse file; the third is the reviewer's scenario (3.0 s at c49a97a per the review, not rerun) |
| I3 save retry storm, cap | 362770d | `ChunkStore.FailingDiskIsReportedNotHammered`, `Rolling.FailingSavesAreVisibleAndNotRetriedEveryScan` | failed: 42,482 failed saves and error lines for 531 chunks (after: 531 and 2) |
| M3 throw in an I/O job at shutdown | 2db6c40 | `ChunkStore.ThrowingIoJobNeitherHangsNorThrowsAtShutdown` (child process) | failed: inline I/O hung (SIGALRM), one I/O thread aborted (SIGABRT) |
| M4 no periodic flush | 55f4657 | `Rolling.PeriodicFlushBoundsWhatACrashLoses` (child process dies without saving), `Rolling.PeriodicFlushKeepsTheMapExact` | control with interval 0 (old behaviour): the restart finds 0 cells; both fail with `saveOlderThan()` disabled |
| docs | 073c47d | – | – |

**Final run on 073c47d:**

- Release: test_core 12/12, test_persistence 18/18, test_rolling 16/16, test_invariants 29/29, test_common 76/76,
  bonxai_map test_occupancy_map 60/60.
- ASan + UBSan: the same 5 suites and bonxai_map all pass, 0 reports.
- TSan (`setarch -R`): test_persistence 18/18, test_rolling 16/16, test_invariants 29/29, 0 warnings.
- `rolling_bonxai_ros` builds against it; the node was not run.

**Checked by reading only, or only partly.**

- M3: counting a job in flight only after it is queued matters for `bad_alloc` while queuing, which the test cannot
  provoke.
- I4: the fsync of MAP_INFO uses the same `writeAtomic` as the chunks, whose fault tests cover every step; a real power
  loss was not tested.
- M5: the lock was tested with two open file descriptions in one process; flock behaves the same across processes, which
  was not run.
- M4: a mutant that evicts a chunk while its periodic write is in flight was caught in 1 of 3 runs (it is a race).
- The synthetic benchmark was not rerun after these fixes. Expected effect: I1 adds rays only for dropped endpoints, and
  periodic saves are off in the library.

**Deliberately left out.** The other review nits: duplicate cell records in a payload with a valid CRC are still accepted
(last one wins); `isOccupied(NaN)` is still undefined in `PosToCoord` (as upstream); the self-move warning in
`test_common.cpp` predates the rewrite. The server's code defaults (resolution 0.05, max_range 30) still break the reach
rule when it runs without the YAML; the node warns at start.

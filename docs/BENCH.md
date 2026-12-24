# Benchmarks: branch rewrite-2027 against upstream main

All numbers are from public data (NCLT, Koide) or the synthetic drive in `rolling_bonxai/benchmark/bench_synthetic.cpp`.
Machine: i7-12700H, Ubuntu, everything in a ROS 2 Jazzy container, g++ 13.3 `-O3`, each benchmark pinned to one core.
Trees are exported with `git archive` and the same benchmark source is compiled against each tree's sources.

Commits named below: upstream `main` 2991a65; `c49a97a` = first complete rewrite; `519691d` = after the review fixes;
`head` = e4dcc65 (two plain ray loops 6248b29, timer retry of failed saves 711aa8d, ROS test, stats tools).

## 1. Synthetic drive (300 scans x 30,000 points, mean ms per scan, median of 9 runs, quiet machine)

| Tree | radius 2, approximate rays | radius 2, exact rays | radius 3, approximate | plain map |
|---|---|---|---|---|
| upstream main | 17.98 | (no exact mode) | 17.76 | 2.98 |
| c49a97a | 4.03 | 5.35 | 4.02 | 3.00 |
| 519691d | 4.69 | 5.39 | 4.70 | 3.07 |

The +13 % of 519691d in approximate mode came from one review fix (rays to non-resident endpoints) that wrapped the ray loop
in a lambda; cachegrind showed the same voxel lookups with ~14 % more instructions. 6248b29 went back to two plain loops.
Same-run A/B (9 runs each, median [IQR]):

| Tree | r2 approximate | r2 exact | r3 approximate |
|---|---|---|---|
| c49a97a | 3.72 [3.66-3.79] | 4.94 [4.82-5.03] | 3.75 [3.69-3.83] |
| 519691d | 4.30 [4.21-4.39] | 4.97 [4.88-5.07] | 4.33 [4.24-4.41] |
| 711aa8d | 3.77 [3.69-3.83] | 5.08 [4.94-5.15] | 3.81 [3.71-3.86] |

The map hash is identical for every rewrite commit per configuration.

## 2. NCLT 2012-01-08 (Velodyne HDL-32E), 0.1 m voxels, 5 m chunks, max range 9 m

Scans in a replay format (per scan: stamp, points in the sensor frame, ground-truth pose); `bench_nclt` reads them, inserts
each scan at its true pose and logs time, memory and dropped endpoints per scan.

**3,000 scans (2000-4999), ms per scan.** Quiet machine on 12-23 (median of 3):

| Set | c49a97a | 519691d |
|---|---|---|
| radius 2, approximate | 19.71 | 22.29 (+13 %) |
| radius 3, approximate | 19.80 | 22.30 |
| radius 3, exact | 26.38 | 26.54 |

12-24, `head` against c49a97a, interleaved, 3 runs each, machine shared with other jobs (absolute times higher; compare
within the row): radius 2 approximate 25.29 vs 25.22; radius 3 approximate 25.96 vs 26.18; radius 3 exact 29.49 vs 30.15
(c49a97a vs head, medians; runs differ by up to 20 % with the load, pairs by 0-7 %). The approximate-mode regression is gone.
Peak RSS 75-93 MB in all runs. For reference, the issue #44 audit measured upstream main at 148.1 ms / 310 MB on a similar set.

**Comparison with a plain `Bonxai::OccupancyMap` fed the same scans** (60 scans radius 4 without eviction; 800 scans radius 3
with eviction): `only_rolling` 0, `only_plain_in_resident` 0, duplicates 0; 2,298 and 1,750 voxels differ in value, all at
8.94-9.03 m from the sensor and all rolling = hit vs plain = miss: voxels holding both a real return and a clipped max-range
point. The rewrite applies "a hit wins" (as Bonxai #61 does); the vendored plain map is order dependent there.

**Whole session, 40,874 scans (1 h 34 min of driving), radius 2, approximate rays** (12-24, both trees side by side on the
shared machine):

| Tree | ms per scan mean / median / p95 / p99 / max | RSS at 10 % / 50 % / end, peak | Disk after shutdown |
|---|---|---|---|
| c49a97a | 18.4 / 18.1 / 29.9 / 40.2 / 73.7 | 76 / 87 / 86 MB, 88 MB | 3,215 MB, 8,447 chunk files |
| head | 18.5 / 18.2 / 30.2 / 41.6 / 77.7 | 76 / 84 / 84 MB, 86 MB | 3,216 MB, 8,447 chunk files |

Memory stays flat after the first minutes. Endpoints dropped: 5.7 M / 5.3 M (radius 2 with hysteresis 0.2 covers 8.9 m, less
than the 9 m range; the number depends on load timing). The format is not compressed (10 bytes per cell).

## 3. Koide localization dataset, 300 scans spread over each sequence

The scans are ~2 m apart (outdoor) so asynchronous loads cannot keep up; without waiting, most endpoints are dropped and
the comparison means little. With `wait_for_window` and radius 3 (covers the 9 m range):

| Sequence | voxels compared | differ | only rolling / only plain | dropped | c49a97a and head |
|---|---|---|---|---|---|
| indoor_hard_01 | 641,361 | 25 | 0 / 0 | 0 | identical |
| outdoor_hard_01a | 1,554,191 | 94 | 0 / 0 | 0 | identical |
| outdoor_hard_02b | 1,292,239 | 20 | 0 / 0 | 0 | identical |

Peak RSS is ~2.7 GB in the outdoor sets: that is the plain map that keeps everything; the rolling map holds 343 chunks.

## 4. ROS node (519691d; NCLT bag, exact rays, radius 2, hysteresis 0.15, 60 s flush)

- 30 min of driving at 2x: no crash, clean exit; 34 ms CPU per scan; all failure counters 0; RSS flat in the middle of the
  drive; 3,650 chunk files, 1.4 GB.
- Restart on the same folder loads the saved chunks; no errors.
- Chunk folder made read-only for a while: `save_failures` 0 -> 4,186, `pending_save_count` up to 614, RSS grows (unsaved
  chunks are kept); once writable, everything is written. Since 711aa8d a 1 s timer retries failed saves when no scans arrive;
  `rolling_bonxai_ros/test/test_chunk_stats_save_failures.py` checks this on the running node.

## 5. Reproduce

```bash
# synthetic (any machine)
colcon build --packages-select rolling_bonxai --cmake-args -DBUILD_BENCHMARKS=ON
build/rolling_bonxai/bench_synthetic rolling /tmp/chunks 300 30000 2 approximate

# NCLT / Koide: bench_nclt.cpp (not in the branch; available on request)
bench_nclt SESSION_DIR|scans.bin OUT_PREFIX first count stride rolling|plain|both res chunk radius [max_dir_gb]
#   RB_RAYS=exact for exact rays, RB_WAIT=1 to wait for the window
```

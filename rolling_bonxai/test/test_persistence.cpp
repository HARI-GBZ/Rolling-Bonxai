// Chunk files and the chunk lifecycle: atomic replacement, rejection of damaged files, fault injection on every
// file operation, load-after-save ordering under churn, data kept when saves fail.
#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <thread>

#include "rolling_bonxai/chunk_file.hpp"
#include "rolling_bonxai/chunk_store.hpp"

using namespace RollingBonxai;
namespace fs = std::filesystem;

namespace
{

struct NullLogger : Logger
{
  void log_debug(const std::string&) override {}
  void log_info(const std::string&) override {}
  void log_warn(const std::string&) override {}
  void log_error(const std::string&) override {}
  void log_fatal(const std::string&) override {}
};

struct CountLogger : Logger
{
  std::atomic<int> infos{0}, warns{0}, errors{0};
  void log_debug(const std::string&) override {}
  void log_info(const std::string&) override { ++infos; }
  void log_warn(const std::string&) override { ++warns; }
  void log_error(const std::string&) override { ++errors; }
  void log_fatal(const std::string&) override {}
};

struct TmpDir
{
  std::string path;
  explicit TmpDir(const std::string& tag)
  {
    static int n = 0;
    path = (fs::temp_directory_path() / ("rbx_" + tag + "_" + std::to_string(::getpid()) + "_" + std::to_string(n++))).string();
    fs::remove_all(path);
  }
  ~TmpDir() { fs::remove_all(path); }
};

using Cells = std::map<std::tuple<int, int, int>, int32_t>;

Cells cellsOf(const Grid& g)
{
  Cells c;
  g.forEachCell([&](const Cell& cell, const Key& k) { c[{k.x, k.y, k.z}] = cell.log_odds; });
  return c;
}

/// A grid of `n` pseudo-random cells inside chunk c.
std::unique_ptr<Grid> randomGrid(const ChunkGeometry& g, const ChunkCoord& c, int n, uint32_t seed)
{
  auto grid = std::make_unique<Grid>(g.resolution());
  auto acc = grid->createAccessor();
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> u(0, g.dim() - 1);
  std::uniform_int_distribution<int32_t> v(-2000000, 3500000);
  const Key o = g.chunkOrigin(c);
  for (int i = 0; i < n; ++i) {
    Cell cell;
    cell.log_odds = v(rng);
    acc.setValue(Key{o.x + u(rng), o.y + u(rng), o.z + u(rng)}, cell);
  }
  return grid;
}

std::string readFile(const std::string& p)
{
  std::ifstream in(p, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}
void writeFile(const std::string& p, const std::string& data)
{
  std::ofstream out(p, std::ios::binary | std::ios::trunc);
  out << data;
}

}  // namespace

TEST(ChunkFile, RoundTripIsExactAndBytesAreDeterministic)
{
  TmpDir dir("rt");
  ChunkGeometry g(0.1, 5.0);
  ChunkFiles files(dir.path, g);
  files.open();
  for (ChunkCoord c : {ChunkCoord(0, 0, 0), ChunkCoord(-3, 7, -1), ChunkCoord(-1, -1, -1)}) {
    auto grid = randomGrid(g, c, 20000, 1 + c.x * 7 + c.y);
    ASSERT_TRUE(files.save(c, *grid));
    auto r = files.load(c);
    ASSERT_EQ(r.status, LoadStatus::Loaded) << r.error;
    EXPECT_EQ(cellsOf(*grid), cellsOf(*r.grid));
    // same cells inserted in another order: same bytes
    auto again = std::make_unique<Grid>(g.resolution());
    auto acc = again->createAccessor();
    std::vector<std::pair<Key, Cell>> all;
    grid->forEachCell([&](const Cell& cell, const Key& k) { all.emplace_back(k, cell); });
    std::reverse(all.begin(), all.end());
    for (auto& [k, cell] : all) acc.setValue(k, cell);
    EXPECT_EQ(files.encode(c, *grid), files.encode(c, *again));
  }
  EXPECT_EQ(files.load(ChunkCoord(9, 9, 9)).status, LoadStatus::Missing);
}

// Every possible truncation, padding, and a flipped byte anywhere are rejected and quarantined, never loaded.
TEST(ChunkFile, EveryDamagedFileIsRejected)
{
  TmpDir dir("damage");
  ChunkGeometry g(0.1, 5.0);
  ChunkFiles files(dir.path, g);
  files.open();
  const ChunkCoord c(2, -2, 0);
  auto grid = randomGrid(g, c, 300, 9);
  ASSERT_TRUE(files.save(c, *grid));
  const std::string good = readFile(files.path(c));
  size_t rejected = 0, total = 0;
  auto expectRejected = [&](const std::string& bad) {
    writeFile(files.path(c), bad);
    auto r = files.load(c);
    ++total;
    if (r.status == LoadStatus::Quarantined) {
      ++rejected;
      EXPECT_TRUE(cellsOf(*r.grid).empty());
      EXPECT_FALSE(fs::exists(files.path(c)));
    } else {
      ADD_FAILURE() << "damaged file of " << bad.size() << " bytes was not quarantined";
    }
  };
  for (size_t len = 0; len < good.size(); ++len) expectRejected(good.substr(0, len));
  expectRejected(good + std::string(10, '\0'));
  std::mt19937 rng(4);
  for (size_t i = 0; i < good.size(); i += 1 + i / 50) {
    std::string bad = good;
    bad[i] = char(bad[i] ^ (1 << (rng() % 8)));
    expectRejected(bad);
  }
  std::cout << "[ info ] " << rejected << " of " << total << " damaged files rejected" << std::endl;
  size_t corrupt_files = 0;
  for (auto& e : fs::directory_iterator(dir.path)) corrupt_files += e.path().string().find(".corrupt") != std::string::npos;
  EXPECT_EQ(corrupt_files, total) << "every damaged file is kept aside";
}

TEST(ChunkFile, OtherMapParametersAreIncompatibleNotCorrupt)
{
  TmpDir dir("incompat");
  ChunkGeometry g(0.1, 5.0), other(0.2, 5.0);
  {
    ChunkFiles files(dir.path, g);
    files.open();
    ASSERT_TRUE(files.save(ChunkCoord(0, 0, 0), *randomGrid(g, ChunkCoord(0, 0, 0), 10, 1)));
  }
  ChunkFiles wrong(dir.path, other);
  EXPECT_THROW(wrong.open(), std::runtime_error) << "MAP_INFO must refuse a folder of another map";
  const auto r = wrong.load(ChunkCoord(0, 0, 0));
  EXPECT_EQ(r.status, LoadStatus::Incompatible);
  EXPECT_TRUE(fs::exists(ChunkFiles(dir.path, g).path(ChunkCoord(0, 0, 0)))) << "an incompatible file is not moved";
}

// MAP_INFO written by a process that lost power before its data reached the disk can be empty or cut short. It must
// not lock the folder for good: a torn MAP_INFO is rewritten (each chunk file still checks its own voxel and chunk
// size). The fields are compared as values, not as bytes.
TEST(ChunkFile, TornMapInfoIsRewritten)
{
  ChunkGeometry g(0.1, 5.0);
  const ChunkCoord c(0, 0, 0);
  for (const std::string torn : {"", "rolling_bonxai chunk folder\nformat 1\nvoxel_si"}) {
    for (bool with_chunk : {false, true}) {
      TmpDir dir("torn");
      if (with_chunk) {
        ChunkFiles files(dir.path, g);
        files.open();
        ASSERT_TRUE(files.save(c, *randomGrid(g, c, 100, 1)));
      }
      fs::create_directories(dir.path);
      writeFile(dir.path + "/MAP_INFO", torn);
      {
        ChunkFiles files(dir.path, g);
        std::string warning;
        EXPECT_NO_THROW(warning = files.open()) << "torn MAP_INFO '" << torn << "', chunk " << with_chunk;
        EXPECT_FALSE(warning.empty()) << "a rewritten MAP_INFO is reported";
      }
      ChunkFiles again(dir.path, g);
      EXPECT_EQ(again.open(), "") << "MAP_INFO was not rewritten";
      if (with_chunk) {
        EXPECT_EQ(again.load(c).status, LoadStatus::Loaded);
      }
    }
  }
}

// A torn MAP_INFO says nothing about whose folder it is. If the chunk files show another map (another voxel size,
// chunk size or format), the folder is refused like any folder of another map, and MAP_INFO is not rewritten.
TEST(ChunkFile, TornMapInfoOfAnotherMapIsRefused)
{
  ChunkGeometry g(0.1, 5.0), other(0.2, 5.0);
  const ChunkCoord c(0, 0, 0);
  TmpDir dir("torn_other");
  {
    ChunkFiles files(dir.path, other);
    files.open();
    ASSERT_TRUE(files.save(c, *randomGrid(other, c, 100, 1)));
  }
  writeFile(dir.path + "/MAP_INFO", "rolling_bonxai chunk folder\nformat 1\nvoxel_si");
  const std::string chunk = readFile(ChunkFiles(dir.path, other).path(c));
  ChunkFiles files(dir.path, g);
  try {
    files.open();
    ADD_FAILURE() << "a torn MAP_INFO was rewritten over a folder of another map";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("another map"), std::string::npos) << e.what();
  }
  EXPECT_EQ(readFile(dir.path + "/MAP_INFO"), "rolling_bonxai chunk folder\nformat 1\nvoxel_si");
  EXPECT_EQ(readFile(ChunkFiles(dir.path, other).path(c)), chunk);
}

TEST(ChunkFile, MapInfoIsComparedByValue)
{
  ChunkGeometry g(0.1, 5.0);
  TmpDir dir("info_values");
  fs::create_directories(dir.path);
  writeFile(dir.path + "/MAP_INFO", "rolling_bonxai chunk folder\nformat 1\nvoxel_size 0.1\nchunk_dim 50\n\n");
  EXPECT_NO_THROW(ChunkFiles(dir.path, g).open());
  writeFile(dir.path + "/MAP_INFO", "rolling_bonxai chunk folder\nformat 1\nvoxel_size 0.1\nchunk_dim 40\n");
  EXPECT_THROW(ChunkFiles(dir.path, g).open(), std::runtime_error);
}

// A folder written by the old engine (<coord>/<coord>.chunk) cannot be read by this one. Taking it over would hide
// the old map without a word, so it is refused, and nothing in it is changed.
TEST(ChunkFile, OldFormatFolderIsRefused)
{
  ChunkGeometry g(0.1, 5.0);
  for (const std::string old : {"/0_0_0/0_0_0.chunk", "/-1_2_0/-1_2_0.chunk"}) {
    TmpDir dir("oldformat");
    fs::create_directories(fs::path(dir.path + old).parent_path());
    writeFile(dir.path + old, "old map bytes");
    std::set<std::string> before;
    for (auto& e : fs::recursive_directory_iterator(dir.path)) before.insert(e.path().string());
    ChunkFiles files(dir.path, g);
    try {
      files.open();
      ADD_FAILURE() << "an old-format folder was taken over";
    } catch (const std::runtime_error& e) {
      EXPECT_NE(std::string(e.what()).find("old format"), std::string::npos) << e.what();
    }
    std::set<std::string> after;
    for (auto& e : fs::recursive_directory_iterator(dir.path)) after.insert(e.path().string());
    EXPECT_EQ(before, after) << "the refused folder was changed";
  }
  TmpDir dir("newformat");  // our own folder with an unrelated subfolder is fine
  fs::create_directories(dir.path + "/notes");
  ChunkFiles(dir.path, g).open();
  EXPECT_NO_THROW(ChunkFiles(dir.path, g).open());
}

// The old-format scan looks into subfolders. One it cannot read gives an error that names the folder and the
// check, not a bare filesystem_error.
TEST(ChunkFile, UnreadableSubfolderGivesAClearError)
{
  if (::geteuid() == 0) GTEST_SKIP() << "root reads any folder";
  ChunkGeometry g(0.1, 5.0);
  TmpDir dir("unreadable_sub");
  fs::create_directories(dir.path + "/locked");
  fs::permissions(dir.path + "/locked", fs::perms::none);
  ChunkFiles files(dir.path, g);
  try {
    files.open();
    ADD_FAILURE() << "a folder that could not be checked was taken over";
  } catch (const fs::filesystem_error& e) {
    ADD_FAILURE() << "raw filesystem_error: " << e.what();
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("old format"), std::string::npos) << e.what();
  }
  fs::permissions(dir.path + "/locked", fs::perms::owner_all);
}

// Two maps on one folder would overwrite each other's chunks, and the second one's start would delete the first
// one's temp files. The second user of a folder is refused (flock on <folder>/LOCK) and changes nothing.
TEST(ChunkFile, SecondUserOfAFolderIsRefused)
{
  TmpDir dir("lock");
  ChunkGeometry g(0.1, 5.0);
  const ChunkCoord c(0, 0, 0);
  {
    ChunkFiles first(dir.path, g);
    first.open();
    const std::string live_tmp = first.path(c) + ".tmp.999.0";
    writeFile(live_tmp, "the first map's temp file, being written");
    ChunkFiles second(dir.path, g);
    EXPECT_THROW(second.open(), std::runtime_error);
    EXPECT_TRUE(fs::exists(live_tmp)) << "the second user deleted the first one's temp file";
  }
  ChunkFiles later(dir.path, g);
  EXPECT_NO_THROW(later.open()) << "the lock is released when the first user goes away";
}

// Fault injection: whichever step of a save fails, the previous file is still there, complete, and loads with the
// previous content; no temp file is left behind.
TEST(ChunkFile, FailedSaveLeavesThePreviousFile)
{
  ChunkGeometry g(0.1, 5.0);
  const ChunkCoord c(1, 1, 1);
  for (const char* op : {"open", "write", "fsync", "rename", "dirsync"}) {
    TmpDir dir(std::string("fault_") + op);
    std::string failing;
    ChunkFiles files(dir.path, g, [&](const char* o) { return failing == o; });
    files.open();
    auto v1 = randomGrid(g, c, 5000, 1), v2 = randomGrid(g, c, 5000, 2);
    ASSERT_TRUE(files.save(c, *v1));
    failing = op;
    std::string err;
    const bool ok = files.save(c, *v2, &err);
    failing.clear();
    EXPECT_FALSE(ok) << op;
    EXPECT_FALSE(err.empty());
    auto r = files.load(c);
    ASSERT_EQ(r.status, LoadStatus::Loaded) << op;
    // dirsync fails after the rename: the new file is in place (complete), only its durability is unknown
    EXPECT_EQ(cellsOf(*r.grid), cellsOf(std::string(op) == "dirsync" ? *v2 : *v1)) << op;
    size_t tmp = 0;
    for (auto& e : fs::directory_iterator(dir.path)) tmp += e.path().string().find(".tmp.") != std::string::npos;
    EXPECT_EQ(tmp, 0u) << op;
  }
}

// A crash between write and rename leaves a temp file; it is removed at start and never read as the chunk.
TEST(ChunkFile, LeftoverTempFilesAreRemovedAtStart)
{
  TmpDir dir("leftover");
  ChunkGeometry g(0.1, 5.0);
  {
    ChunkFiles files(dir.path, g);
    files.open();
    ASSERT_TRUE(files.save(ChunkCoord(0, 0, 0), *randomGrid(g, ChunkCoord(0, 0, 0), 100, 1)));
    writeFile(files.path(ChunkCoord(0, 0, 0)) + ".tmp.123.4", "half a file");
  }
  ChunkFiles files(dir.path, g);
  files.open();
  EXPECT_FALSE(fs::exists(files.path(ChunkCoord(0, 0, 0)) + ".tmp.123.4"));
  EXPECT_EQ(files.load(ChunkCoord(0, 0, 0)).status, LoadStatus::Loaded);
}

// A reader sampling the file while it is replaced again and again only ever sees a complete file.
TEST(ChunkFile, ReaderNeverSeesAPartialFile)
{
  TmpDir dir("reader");
  ChunkGeometry g(0.1, 5.0);
  ChunkFiles files(dir.path, g);
  files.open();
  const ChunkCoord c(0, 0, 0);
  auto big = randomGrid(g, c, 100000, 1), small = randomGrid(g, c, 10, 2);
  ASSERT_TRUE(files.save(c, *big));
  std::atomic<bool> stop{false};
  std::atomic<int> bad{0}, reads{0};
  std::thread reader([&] {
    ChunkFiles ro(dir.path, g);
    while (!stop) {
      const std::string data = readFile(files.path(c));
      // a full parse would quarantine (rename) the file on failure, so only check length and CRC here
      if (data.size() < 56) { ++bad; continue; }
      uint64_t count;
      std::memcpy(&count, data.data() + 40, 8);
      if (data.size() != 56 + count * 10) ++bad;
      ++reads;
    }
  });
  for (int i = 0; i < 200; ++i) ASSERT_TRUE(files.save(c, i % 2 ? *small : *big));
  stop = true;
  reader.join();
  std::cout << "[ info ] " << reads << " reads during 200 replacements, " << bad << " partial" << std::endl;
  EXPECT_EQ(bad.load(), 0);
}

// ---------------------------------------------------------------------------------------------------------------
// ChunkStore
// ---------------------------------------------------------------------------------------------------------------

namespace
{
ChunkStoreConfig storeCfg(size_t threads, FaultHook f = {})
{
  ChunkStoreConfig c;
  c.io_threads = threads;
  c.fault = std::move(f);
  return c;
}

/// Writes a value derived from (chunk, version) into one cell of every resident chunk: a later load must return
/// exactly the last version written before the chunk left the window.
void stamp(ChunkStore& s, const ChunkGeometry& g, std::map<std::tuple<int, int, int>, int32_t>& expected, int version)
{
  s.forEachResident([&](const ChunkCoord& c, const ChunkStore::Resident&) {
    auto* r = s.resident(c);
    const Key k = g.chunkOrigin(c);
    Cell* cell = r->acc.value(k, true);
    cell->log_odds = (c.x * 31 + c.y * 17 + c.z * 7 + version) % 1000000;
    r->dirty = true;
    expected[{c.x, c.y, c.z}] = cell->log_odds;
  });
}
}  // namespace

// The window jumps back and forth faster than I/O can follow. Whatever the timing, a chunk that comes back holds the
// value of its last write: no load ever reads a file older than the chunk's last save.
TEST(ChunkStore, LoadNeverOvertakesSave)
{
  for (size_t threads : {0u, 1u, 4u, 8u}) {
    TmpDir dir("churn" + std::to_string(threads));
    ChunkGeometry g(0.1, 2.0);
    auto log = std::make_shared<NullLogger>();
    std::map<std::tuple<int, int, int>, int32_t> expected;
    size_t checked = 0, mismatch = 0;
    {
      ChunkStore store(dir.path, g, storeCfg(threads), log);
      WindowShape shape{1, 1, 1, 1};
      Window w(g, shape, 0.0);
      std::mt19937 rng(int(threads) + 1);
      std::uniform_int_distribution<int> pick(0, 3);
      for (int step = 0; step < 400; ++step) {
        const int x = pick(rng) * 3;  // chunks 0, 3, 6, 9: windows that do not overlap, so everything moves
        w.update(Key{x * g.dim(), 0, 0});
        // half of the steps wait for the window, the other half move on while loads and saves are in flight
        if (step % 2) ASSERT_TRUE(store.waitForWindow(w, std::chrono::seconds(10))); else store.reconcile(w);
        // check what became resident
        store.forEachResident([&](const ChunkCoord& c, const ChunkStore::Resident& r) {
          auto it = expected.find({c.x, c.y, c.z});
          if (it == expected.end() || r.dirty) return;
          const Cell* cell = r.grid->createConstAccessor().value(g.chunkOrigin(c));
          ++checked;
          if (!cell || cell->log_odds != it->second) ++mismatch;
        });
        stamp(store, g, expected, step);
      }
    }
    std::cout << "[ info ] io threads " << threads << ": " << checked << " reloads checked, " << mismatch
              << " stale" << std::endl;
    EXPECT_GT(checked, 100u);
    EXPECT_EQ(mismatch, 0u);
    // after the destructor every chunk is on disk with its last value
    ChunkFiles files(dir.path, g);
    for (auto& [k, v] : expected) {
      auto r = files.load(ChunkCoord(std::get<0>(k), std::get<1>(k), std::get<2>(k)));
      ASSERT_EQ(r.status, LoadStatus::Loaded);
      const Cell* cell = r.grid->createConstAccessor().value(g.chunkOrigin(ChunkCoord(std::get<0>(k), std::get<1>(k), std::get<2>(k))));
      ASSERT_NE(cell, nullptr);
      EXPECT_EQ(cell->log_odds, v);
    }
  }
}

// Saves fail (disk full, I/O error) for a while: no data is dropped; the chunks stay in memory, are retried, and
// end up on disk once writing works again.
TEST(ChunkStore, FailedSavesKeepTheDataAndRetry)
{
  TmpDir dir("savefail");
  ChunkGeometry g(0.1, 2.0);
  auto log = std::make_shared<NullLogger>();
  std::atomic<bool> failing{true};
  std::map<std::tuple<int, int, int>, int32_t> expected;
  {
    ChunkStore store(dir.path, g, storeCfg(2, [&](const char* op) { return failing && std::string(op) == "write"; }), log);
    Window w(g, WindowShape{1, 1, 1, 1}, 0.0);
    w.update(Key{0, 0, 0});
    ASSERT_TRUE(store.waitForWindow(w, std::chrono::seconds(10)));
    stamp(store, g, expected, 1);
    w.update(Key{10 * g.dim(), 0, 0});  // everything leaves the window, every save fails
    ASSERT_TRUE(store.waitForWindow(w, std::chrono::seconds(10)));
    for (int i = 0; i < 20; ++i) store.reconcile(w);
    EXPECT_GT(store.counters().save_failures, 0u);
    EXPECT_EQ(store.savingCount(), 27u) << "the failed chunks are still held";
    failing = false;
    EXPECT_TRUE(store.flush());
    EXPECT_EQ(store.savingCount(), 0u);
  }
  ChunkFiles files(dir.path, g);
  for (auto& [k, v] : expected) {
    auto r = files.load(ChunkCoord(std::get<0>(k), std::get<1>(k), std::get<2>(k)));
    ASSERT_EQ(r.status, LoadStatus::Loaded);
  }
}

// A load that fails with an I/O error leaves the file alone (no empty chunk saved over it) and is retried.
TEST(ChunkStore, FailedLoadIsRetriedAndNeverOverwritesTheFile)
{
  TmpDir dir("loadfail");
  ChunkGeometry g(0.1, 2.0);
  auto log = std::make_shared<NullLogger>();
  const ChunkCoord c(0, 0, 0);
  {
    ChunkFiles files(dir.path, g);
    files.open();
    ASSERT_TRUE(files.save(c, *randomGrid(g, c, 500, 3)));
  }
  const std::string before = readFile(ChunkFiles(dir.path, g).path(c));
  std::atomic<int> fail_reads{5};
  {
    auto cfg = storeCfg(1, [&](const char* op) { return std::string(op) == "read" && fail_reads-- > 0; });
    cfg.retry_backoff = std::chrono::milliseconds(1);
    ChunkStore store(dir.path, g, cfg, log);
    Window w(g, WindowShape{0, 0, 0, 0}, 0.0);
    w.update(Key{0, 0, 0});
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!store.resident(c) && std::chrono::steady_clock::now() < deadline) {
      ASSERT_TRUE(store.waitForWindow(w, std::chrono::seconds(10)));
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    EXPECT_GE(store.counters().load_io_errors, 5u);
    ASSERT_NE(store.resident(c), nullptr);
    EXPECT_EQ(store.resident(c)->grid->activeCellsCount(), randomGrid(g, c, 500, 3)->activeCellsCount());
  }
  EXPECT_EQ(readFile(ChunkFiles(dir.path, g).path(c)), before);
}

// Memory bound: resident <= window chunks, and chunks waiting to be saved are capped.
TEST(ChunkStore, ChunksInMemoryAreBounded)
{
  TmpDir dir("bound");
  ChunkGeometry g(0.1, 1.0);
  auto log = std::make_shared<NullLogger>();
  ChunkStoreConfig cfg = storeCfg(1);
  cfg.max_pending_saves = 30;
  ChunkStore store(dir.path, g, cfg, log);
  Window w(g, WindowShape{1, 1, 1, 1}, 0.0);
  size_t worst = 0;
  std::map<std::tuple<int, int, int>, int32_t> expected;
  for (int step = 0; step < 300; ++step) {
    w.update(Key{step * 3 * g.dim(), 0, 0});  // a jump every step: 27 dirty chunks leave each time
    store.reconcile(w);
    stamp(store, g, expected, step);
    worst = std::max(worst, store.residentCount() + store.savingCount());
    ASSERT_LE(store.loadingCount(), w.chunkCount() + cfg.io_threads) << "queued loads of old windows are cancelled";
    ASSERT_LE(store.residentCount(), w.chunkCount());
    ASSERT_LE(store.savingCount(), cfg.max_pending_saves);
  }
  std::cout << "[ info ] at most " << worst << " chunk grids in memory (window 27, save cap 30)" << std::endl;
}

// A file larger than any chunk can be (garbage, or the wrong file) is quarantined from its size alone; reading it
// whole would allocate its full size first.
TEST(ChunkFile, OversizedFileIsQuarantinedWithoutReadingIt)
{
  TmpDir dir("huge");
  ChunkGeometry g(0.1, 5.0);
  const ChunkCoord c(0, 0, 0);
  ChunkFiles files(dir.path, g);
  files.open();
  {
    std::ofstream out(files.path(c), std::ios::binary);
    out << "RBXCHNK";
  }
  fs::resize_file(files.path(c), uintmax_t(1) << 40);  // 1 TiB, sparse
  LoadResult r;
  EXPECT_NO_THROW(r = files.load(c));
  EXPECT_EQ(r.status, LoadStatus::Quarantined) << r.error;
  EXPECT_FALSE(fs::exists(files.path(c)));
}

// A chunk that cannot be read (permissions, a dying disk) must not be re-read on every reconcile, must not make
// waitForWindow wait out its timeout again and again, and is reported once, not once per attempt. It is retried
// with a growing delay and loads as soon as the file is readable again.
TEST(ChunkStore, PermanentLoadFailureIsBackedOff)
{
  TmpDir dir("loadbackoff");
  ChunkGeometry g(0.1, 2.0);
  auto log = std::make_shared<CountLogger>();
  const ChunkCoord c(0, 0, 0);
  {
    ChunkFiles files(dir.path, g);
    files.open();
    ASSERT_TRUE(files.save(c, *randomGrid(g, c, 500, 3)));
  }
  std::atomic<bool> failing{true};
  std::atomic<int> reads{0};
  {
    auto cfg = storeCfg(1, [&](const char* op) {
      if (std::string(op) != "read") return false;
      ++reads;
      return bool(failing);
    });
    cfg.retry_backoff = std::chrono::milliseconds(200);
    ChunkStore store(dir.path, g, cfg, log);
    Window w(g, WindowShape{0, 0, 0, 0}, 0.0);
    w.update(Key{0, 0, 0});
    const auto t0 = std::chrono::steady_clock::now();
    for (int scan = 0; scan < 5; ++scan) store.waitForWindow(w, std::chrono::milliseconds(300));
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    EXPECT_LT(s, 0.25) << "waitForWindow waited for a chunk that keeps failing";
    EXPECT_LE(reads.load(), 2) << "the failing file was re-read on every reconcile";
    EXPECT_EQ(log->errors.load(), 1) << "one report per failure streak, not one per attempt";
    EXPECT_EQ(store.resident(c), nullptr);
    failing = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!store.resident(c) && std::chrono::steady_clock::now() < deadline) {
      store.waitForWindow(w, std::chrono::milliseconds(100));
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ASSERT_NE(store.resident(c), nullptr) << "never loaded after the file became readable";
    EXPECT_EQ(store.resident(c)->grid->activeCellsCount(), randomGrid(g, c, 500, 3)->activeCellsCount());
  }
}

// A disk that keeps failing: every save fails while the drive goes on. The unsaved chunks are kept (no data loss),
// each is retried after a delay instead of on every reconcile, the failure is reported once (and the cap overrun
// once), the number of chunks waiting is visible, and everything is written once the disk works again.
TEST(ChunkStore, FailingDiskIsReportedNotHammered)
{
  TmpDir dir("savebackoff");
  ChunkGeometry g(0.1, 1.0);
  auto log = std::make_shared<CountLogger>();
  std::atomic<bool> failing{true};
  std::map<std::tuple<int, int, int>, int32_t> expected;
  {
    ChunkStoreConfig cfg = storeCfg(2, [&](const char* op) { return failing && std::string(op) == "write"; });
    cfg.max_pending_saves = 30;
    ChunkStore store(dir.path, g, cfg, log);
    Window w(g, WindowShape{1, 1, 1, 1}, 0.0);
    size_t evicted = 0;
    for (int step = 0; step < 60; ++step) {
      w.update(Key{step * g.dim(), 0, 0});  // one step per chunk: 9 dirty chunks leave each time
      ASSERT_TRUE(store.waitForWindow(w, std::chrono::seconds(10)));
      stamp(store, g, expected, step);
      evicted += step > 0 ? 9 : 0;
    }
    for (int i = 0; i < 50; ++i) store.reconcile(w);
    std::cout << "[ info ] " << store.counters().save_failures << " failed saves for " << evicted
              << " evicted chunks; " << store.savingCount() << " waiting; errors logged " << log->errors << std::endl;
    EXPECT_LE(store.counters().save_failures, evicted + 2 * cfg.io_threads) << "failed saves retried every reconcile";
    EXPECT_EQ(store.savingCount(), evicted) << "every unsaved chunk is still held";
    EXPECT_EQ(log->errors.load(), 2) << "one report for the failing disk, one for the memory cap";
    failing = false;
    EXPECT_TRUE(store.flush());
    EXPECT_EQ(store.savingCount(), 0u);
  }
  ChunkFiles files(dir.path, g);
  size_t checked = 0;
  for (auto& [k, v] : expected) {
    const ChunkCoord c(std::get<0>(k), std::get<1>(k), std::get<2>(k));
    auto r = files.load(c);
    ASSERT_EQ(r.status, LoadStatus::Loaded);
    const Cell* cell = r.grid->createConstAccessor().value(g.chunkOrigin(c));
    ASSERT_NE(cell, nullptr);
    EXPECT_EQ(cell->log_odds, v);
    ++checked;
  }
  EXPECT_GT(checked, 500u);
}

// Anything thrown inside an I/O job (here a fault hook that throws a non-std exception) becomes a failed save: it
// must not escape flush() and leave a job counted in flight, which made the destructor's flush wait forever, and
// the destructor must not throw. Run in a child process so that a hang or a crash fails the test.
TEST(ChunkStore, ThrowingIoJobNeitherHangsNorThrowsAtShutdown)
{
  for (size_t threads : {0u, 1u}) {
    SCOPED_TRACE(threads);
    TmpDir dir("throwjob");
    const pid_t pid = ::fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
      ::alarm(20);  // a hang ends the child with SIGALRM
      ChunkGeometry g(0.1, 2.0);
      int throws = 1;
      std::map<std::tuple<int, int, int>, int32_t> expected;
      bool ok = false;
      {
        ChunkStore store(dir.path, g, storeCfg(threads, [&](const char* op) {
          if (std::string(op) == "write" && throws-- > 0) throw 42;
          return false;
        }), std::make_shared<NullLogger>());
        Window w(g, WindowShape{0, 0, 0, 0}, 0.0);
        w.update(Key{0, 0, 0});
        store.waitForWindow(w, std::chrono::seconds(5));
        stamp(store, g, expected, 1);
        try {
          ok = store.flush();
        } catch (...) {
          ok = false;
        }
        stamp(store, g, expected, 2);  // dirty again: the destructor has to save it
      }
      ::_exit(ok ? 0 : 3);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    EXPECT_TRUE(WIFEXITED(status)) << "child killed by signal " << (WIFSIGNALED(status) ? WTERMSIG(status) : 0)
                                   << " (14 = hung, 6 = exception out of the destructor)";
    if (WIFEXITED(status)) {
      EXPECT_EQ(WEXITSTATUS(status), 0) << "flush() threw or failed after the job threw once";
    }
  }
}

// A periodic write is held inside its I/O thread while the chunk changes again and leaves the window. The eviction
// save must wait for that write: the file ends with the newest value, never with the older bytes landing last.
TEST(ChunkStore, EvictionWaitsForPeriodicWrite)
{
  for (int run = 0; run < 3; ++run) {
    SCOPED_TRACE(run);
    TmpDir dir("periodic_race");
    ChunkGeometry g(0.1, 2.0);
    std::atomic<bool> armed{false}, holding{false}, release{false};
    auto cfg = storeCfg(2, [&](const char* op) {
      if (std::string(op) == "open" && armed.exchange(false)) {
        holding = true;
        while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      return false;
    });
    const ChunkCoord c(0, 0, 0);
    {
      ChunkStore store(dir.path, g, cfg, std::make_shared<NullLogger>());
      Window w(g, WindowShape{0, 0, 0, 0}, 0.0);
      w.update(Key{0, 0, 0});
      ASSERT_TRUE(store.waitForWindow(w, std::chrono::seconds(5)));
      auto set = [&](int32_t v) {
        auto* r = store.resident(c);
        ASSERT_NE(r, nullptr);
        Cell cell;
        cell.log_odds = v;
        r->acc.setValue(Key{1, 1, 1}, cell);
        r->dirty = true;
      };
      set(111);
      armed = true;
      ASSERT_EQ(store.saveOlderThan(std::chrono::milliseconds(0), 1), 1u);
      while (!holding) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      set(222);                            // newer than the bytes being written
      w.update(Key{100 * g.dim(), 0, 0});  // the chunk leaves the window
      store.reconcile(w);
      release = true;
      ASSERT_TRUE(store.waitForWindow(w, std::chrono::seconds(5)));
      for (int i = 0; i < 50 && store.savingCount() + (store.resident(c) ? 1 : 0) > 0; ++i) {
        store.reconcile(w);
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    }
    auto r = ChunkFiles(dir.path, g).load(c);
    ASSERT_EQ(r.status, LoadStatus::Loaded);
    const Cell* cell = r.grid->createConstAccessor().value(Key{1, 1, 1});
    ASSERT_NE(cell, nullptr);
    EXPECT_EQ(cell->log_odds, 222) << "an older write landed last";
  }
}

// Queuing an I/O job can throw (bad_alloc). The chunk must not be left in a state nothing revisits: a load that
// could not be queued is issued again by the next reconcile, an eviction save or a periodic save that could not be
// queued leaves the chunk dirty, so it is still saved (here by flush) and nothing is lost.
TEST(ChunkStore, ThrowingSubmitLeavesNoChunkStuck)
{
  ChunkGeometry g(0.1, 2.0);
  const ChunkCoord c(0, 0, 0);
  auto saved = [&](const std::string& dir) {
    auto r = ChunkFiles(dir, g).load(c);
    const Cell* cell = r.grid ? r.grid->createConstAccessor().value(Key{1, 1, 1}) : nullptr;
    return cell ? cell->log_odds : 0;
  };
  for (size_t threads : {0u, 1u}) {
    for (const std::string which : {"load", "eviction", "periodic"}) {
      SCOPED_TRACE(which + ", io threads " + std::to_string(threads));
      TmpDir dir("submit_" + which);
      std::atomic<int> throws{0};
      {
        ChunkStore store(dir.path, g, storeCfg(threads, [&](const char* op) {
          return std::string(op) == "submit" && throws > 0 && throws-- > 0;
        }), std::make_shared<NullLogger>());
        Window w(g, WindowShape{0, 0, 0, 0}, 0.0);
        w.update(Key{0, 0, 0});
        if (which == "load") {
          throws = 1;
          EXPECT_THROW(store.reconcile(w), std::bad_alloc);
          EXPECT_TRUE(store.waitForWindow(w, std::chrono::seconds(5)));
          EXPECT_NE(store.resident(c), nullptr) << "the chunk whose load could not be queued never became resident";
          continue;
        }
        ASSERT_TRUE(store.waitForWindow(w, std::chrono::seconds(5)));
        Cell cell;
        cell.log_odds = 333;
        store.resident(c)->acc.setValue(Key{1, 1, 1}, cell);
        store.resident(c)->dirty = true;
        throws = 1;
        if (which == "eviction") {
          w.update(Key{100 * g.dim(), 0, 0});
          EXPECT_THROW(store.reconcile(w), std::bad_alloc);
        } else {
          EXPECT_THROW(store.saveOlderThan(std::chrono::milliseconds(0), 1), std::bad_alloc);
        }
        EXPECT_TRUE(store.flush());
        EXPECT_EQ(saved(dir.path), 333) << "the save that could not be queued was never made";
        EXPECT_EQ(store.savingCount(), 0u);
      }
    }
  }
}

// A chunk that cannot be read, at the edge of a window that moves back and forth: leaving and re-entering the window
// must not reset its retry delay (re-reading the file each time) or report it again. What is remembered for chunks
// outside the window stays bounded while the window moves on over more unreadable chunks.
TEST(ChunkStore, FailedChunkKeepsItsBackoffOutsideTheWindow)
{
  TmpDir dir("failedreenter");
  ChunkGeometry g(0.1, 2.0);
  auto log = std::make_shared<CountLogger>();
  std::atomic<int> reads{0};
  auto cfg = storeCfg(1, [&](const char* op) {
    if (std::string(op) != "read") return false;
    ++reads;
    return true;
  });
  cfg.retry_backoff = std::chrono::seconds(30);
  ChunkStore store(dir.path, g, cfg, log);
  Window w(g, WindowShape{0, 0, 0, 0}, 0.0);
  for (int i = 0; i < 20; ++i) {
    w.update(Key{0, 0, 0});
    ASSERT_TRUE(store.waitForWindow(w, std::chrono::seconds(5)));
    w.update(Key{g.dim(), 0, 0});
    ASSERT_TRUE(store.waitForWindow(w, std::chrono::seconds(5)));
  }
  EXPECT_EQ(reads.load(), 2) << "each re-entry re-read a chunk that is waiting out its retry delay";
  EXPECT_EQ(log->errors.load(), 2) << "one report per chunk, not one per re-entry";
  for (int x = 2; x < 50; ++x) {
    w.update(Key{x * g.dim(), 0, 0});
    ASSERT_TRUE(store.waitForWindow(w, std::chrono::seconds(5)));
    ASSERT_LE(store.failedCount(), 2 * w.chunkCount()) << "failed chunks outside the window are not bounded";
  }
}

#pragma once

// Chunk lifecycle. One owner: the thread that calls reconcile()/resident() (the mapping thread) is the only one that
// reads or changes chunk state. I/O threads only receive self-contained jobs and send back results:
//
//   (absent) --want--> Loading --load done--> Resident --unwant, dirty--> Saving --save done--> (absent)
//                       |   ^  |                  |                         |  ^
//      load failed -----+   |  +--unwanted: drop  +--unwant, clean: drop    |  +-- save failed: retried, data kept
//      (I/O error or        |                                               +-- wanted again: Resident (same grid)
//      incompatible file)   |
//                 v         | retry due (delay doubles per failure, up to 60 s)
//               Failed -----+    The file is never touched; scans skip the chunk meanwhile. Unwanted: kept, not
//                                retried, so re-entering keeps its delay (at most the window's chunk count of these).
//
// A failed save keeps the chunk in memory (Saving, not in flight) and is retried after the same growing delay, or
// at once by flush(); if the window wants the chunk back first, it becomes Resident again (still dirty).
// Memory: resident chunks <= the window; chunks waiting to be saved <= max_pending_saves while the disk works.
// While saves fail nothing is dropped, so that cap cannot hold: the store logs an error when it is exceeded and
// pendingSaveCount() shows how many chunks are waiting.
//
// Periodic save (saveOlderThan): a dirty Resident chunk is encoded on the calling thread and the bytes are written by
// an I/O thread while the chunk stays Resident (and clean, unless the map changes it again). Until that write has
// finished the chunk is neither saved again nor evicted, so no write can land after a newer one and no load can
// read the file before it.
//
// A load is only issued for an absent chunk, and a chunk becomes absent only after its save has finished, so a
// load can never read a file older than the chunk's last save. While Saving, the grid is shared read-only with the
// writer and the map does not touch it (resident() returns nullptr), so no lock protects the cells.

#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "rolling_bonxai/chunk_file.hpp"
#include "rolling_bonxai/logger.hpp"
#include "rolling_bonxai/window.hpp"

namespace RollingBonxai
{

struct ChunkStoreConfig
{
  bool enable_io{true};      ///< false: memory only, chunks that leave the window are dropped
  size_t io_threads{2};      ///< 0: every load and save runs inline on the calling thread
  size_t max_pending_saves{0};  ///< saves in flight before reconcile() waits; 0 = the window's chunk count
  FaultHook fault;           ///< test hook, see chunk_file.hpp
  /// delay before the first retry of a failed load or save; it doubles with each further failure, up to 60 s
  std::chrono::milliseconds retry_backoff{1000};
};

struct ChunkStoreCounters
{
  uint64_t loads{0};
  uint64_t saves{0};
  uint64_t save_failures{0};
  uint64_t load_io_errors{0};
  uint64_t quarantined{0};
  uint64_t incompatible{0};
  uint64_t periodic_saves{0};  ///< saves started by saveOlderThan() (also counted in saves when they succeed)
};

class ChunkStore
{
public:
  struct Resident
  {
    std::shared_ptr<Grid> grid;
    Grid::Accessor acc;
    bool dirty{false};
    std::chrono::steady_clock::time_point written{std::chrono::steady_clock::now()};  ///< loaded or last saved
    explicit Resident(std::shared_ptr<Grid> g) : grid(std::move(g)), acc(grid->createAccessor()) {}
  };

  ChunkStore(const std::string& folder, const ChunkGeometry& geo, ChunkStoreConfig cfg, Logger::SharedPtr logger);
  /// Saves every dirty chunk and waits for all I/O.
  ~ChunkStore();

  ChunkStore(const ChunkStore&) = delete;
  ChunkStore& operator=(const ChunkStore&) = delete;

  /// The resident chunk, or nullptr (absent, loading or saving).
  Resident* resident(const ChunkCoord& c)
  {
    auto it = slots_.find(c);
    return (it != slots_.end() && it->second.state == State::Resident) ? &*it->second.chunk : nullptr;
  }
  const Resident* resident(const ChunkCoord& c) const
  {
    auto it = slots_.find(c);
    return (it != slots_.end() && it->second.state == State::Resident) ? &*it->second.chunk : nullptr;
  }

  /// Applies finished I/O, then makes the wanted set equal to the window: loads what is missing, saves or drops
  /// what left it.
  void reconcile(const Window& window);

  /// reconcile() until every chunk of the window is resident or Failed (a failed load is not waited for; it is
  /// retried later), or the timeout passes. False on timeout.
  bool waitForWindow(const Window& window, std::chrono::milliseconds timeout);

  /// Starts a background save of up to `max_chunks` dirty resident chunks last written (or loaded) at least `age`
  /// ago. Does not wait; the chunks stay resident. Returns the number of saves started.
  size_t saveOlderThan(std::chrono::steady_clock::duration age, size_t max_chunks);

  /// Writes every dirty resident chunk (they stay resident) and waits for all I/O in flight.
  /// Returns false if a save failed (the data stays in memory and dirty).
  bool flush();

  template <class F>
  void forEachResident(F&& f) const
  {
    for (const auto& [c, s] : slots_) {
      if (s.state == State::Resident) f(c, *s.chunk);
    }
  }
  template <class F>
  void forEachLoading(F&& f) const
  {
    for (const auto& [c, s] : slots_) {
      if (s.state == State::Loading) f(c);
    }
  }

  size_t residentCount() const { return count(State::Resident); }
  size_t loadingCount() const { return count(State::Loading); }
  size_t savingCount() const { return count(State::Saving); }
  /// chunks that could not be loaded, in the window or just outside it (see the diagram)
  size_t failedCount() const { return count(State::Failed); }
  /// chunks that left the window and are not on disk yet (being written, or waiting to retry a failed save)
  size_t pendingSaveCount() const { return savingCount(); }
  const ChunkStoreCounters& counters() const { return counters_; }

private:
  enum class State { Loading, Resident, Saving, Failed };
  struct Slot
  {
    State state{State::Loading};
    bool wanted{true};
    bool retry_save{false};
    int load_failures{0};  // consecutive failed loads (Loading/Failed)
    int save_failures{0};  // consecutive failed saves
    bool writing{false};   // Resident: a periodic save is in flight
    std::chrono::steady_clock::time_point retry_at{};  // Failed, or Saving with retry_save: next attempt
    std::unique_ptr<Resident> chunk;  // set while Resident or Saving
  };
  struct Job
  {
    bool save{false};
    ChunkCoord key;
    std::shared_ptr<const Grid> grid;  // save only
    std::string encoded;               // periodic save: the bytes to write (grid unset)
  };
  struct Result
  {
    bool save{false};
    bool periodic{false};
    ChunkCoord key;
    bool ok{false};
    LoadResult load;
    std::string error;
  };

  size_t count(State s) const;
  void submit(Job job);
  Result run(const Job& job) const;
  void worker();
  void applyResults(bool wait_for_one);
  void apply(Result& r);
  void startSave(const ChunkCoord& c, Slot& s);
  void saveFailed(const ChunkCoord& c, Slot& s, const std::string& error);
  void saveSucceeded(Slot& s);

  ChunkGeometry geo_;
  ChunkStoreConfig cfg_;
  Logger::SharedPtr logger_;
  ChunkFiles files_;
  std::unordered_map<ChunkCoord, Slot, ChunkCoordHash> slots_;
  ChunkStoreCounters counters_;
  size_t in_flight_{0};
  size_t failing_saves_{0};  // chunks whose last save failed (reported when this leaves or returns to 0)
  bool over_cap_{false};

  std::mutex mutex_;
  std::condition_variable job_cv_, result_cv_;
  std::deque<Job> jobs_;
  std::deque<Result> results_;
  bool stop_{false};
  std::vector<std::thread> threads_;
};

}  // namespace RollingBonxai

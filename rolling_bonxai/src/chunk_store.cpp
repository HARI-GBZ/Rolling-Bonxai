#include "rolling_bonxai/chunk_store.hpp"

#include <algorithm>
#include <new>
#include <stdexcept>

namespace RollingBonxai
{

namespace
{
std::string name(const ChunkCoord& c)
{
  return "(" + std::to_string(c.x) + "," + std::to_string(c.y) + "," + std::to_string(c.z) + ")";
}

/// first * 2^(failures - 1), at most 60 s (but never below `first`)
std::chrono::milliseconds retryDelay(std::chrono::milliseconds first, int failures)
{
  const std::chrono::milliseconds cap = std::max(first, std::chrono::milliseconds(60000));
  std::chrono::milliseconds d = first;
  for (int i = 1; i < failures && d < cap; ++i) d *= 2;
  return std::min(d, cap);
}
}  // namespace

ChunkStore::ChunkStore(const std::string& folder, const ChunkGeometry& geo, ChunkStoreConfig cfg,
                       Logger::SharedPtr logger)
    : geo_(geo), cfg_(std::move(cfg)), logger_(std::move(logger)), files_(folder, geo, cfg_.fault)
{
  if (cfg_.enable_io) {
    const std::string warning = files_.open();
    if (!warning.empty()) logger_->log_warn("[RollingBonxai]: " + warning);
    for (size_t i = 0; i < cfg_.io_threads; ++i) threads_.emplace_back([this] { worker(); });
  }
}

ChunkStore::~ChunkStore()
{
  try {
    if (cfg_.enable_io && !flush()) {
      logger_->log_error("[RollingBonxai]: some chunks could not be saved at shutdown; their data is lost");
    }
  } catch (const std::exception& e) {  // a destructor must not throw; the threads below still have to be joined
    logger_->log_error(std::string("[RollingBonxai]: saving at shutdown failed: ") + e.what());
  } catch (...) {
    logger_->log_error("[RollingBonxai]: saving at shutdown failed");
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  job_cv_.notify_all();
  for (auto& t : threads_) t.join();
}

size_t ChunkStore::count(State st) const
{
  return size_t(std::count_if(slots_.begin(), slots_.end(), [st](const auto& kv) { return kv.second.state == st; }));
}

void ChunkStore::submit(Job job)
{
  // counted only once queued: if queuing throws, nothing waits for a result that will never come
  if (cfg_.fault && cfg_.fault("submit")) throw std::bad_alloc();
  if (threads_.empty()) {
    Result r = run(job);
    job.grid.reset();
    std::lock_guard<std::mutex> lock(mutex_);
    results_.push_back(std::move(r));
    ++in_flight_;
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    jobs_.push_back(std::move(job));
    ++in_flight_;
  }
  job_cv_.notify_one();
}

ChunkStore::Result ChunkStore::run(const Job& job) const
{
  Result r;
  r.save = job.save;
  r.periodic = job.save && !job.grid;
  r.key = job.key;
  try {
    if (r.periodic) {
      r.ok = files_.write(job.key, job.encoded, &r.error);
    } else if (job.save) {
      r.ok = files_.save(job.key, *job.grid, &r.error);
    } else {
      r.load = files_.load(job.key);
      r.ok = true;
    }
  } catch (const std::exception& e) {  // bad_alloc and the like: report, never kill the worker
    r.ok = false;
    r.error = e.what();
    r.load.status = LoadStatus::IoError;
  } catch (...) {
    r.ok = false;
    r.error = "unknown exception";
    r.load.status = LoadStatus::IoError;
  }
  return r;
}

void ChunkStore::worker()
{
  while (true) {
    Job job;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      job_cv_.wait(lock, [this] { return stop_ || !jobs_.empty(); });
      if (jobs_.empty()) return;  // stop_ and nothing left
      job = std::move(jobs_.front());
      jobs_.pop_front();
    }
    Result r = run(job);
    job.grid.reset();  // the map may reuse the grid as soon as it sees the result
    job.encoded = std::string();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      results_.push_back(std::move(r));
    }
    result_cv_.notify_all();
  }
}

void ChunkStore::applyResults(bool wait_for_one)
{
  std::deque<Result> batch;
  {
    std::unique_lock<std::mutex> lock(mutex_);
    if (wait_for_one) result_cv_.wait(lock, [this] { return !results_.empty(); });
    batch.swap(results_);
  }
  for (auto& r : batch) {
    --in_flight_;
    apply(r);
  }
}

void ChunkStore::apply(Result& r)
{
  auto it = slots_.find(r.key);
  if (it == slots_.end()) {
    throw std::logic_error("ChunkStore: result for an unknown chunk " + name(r.key));
  }
  Slot& s = it->second;
  if (r.periodic) {
    if (s.state != State::Resident || !s.writing) {
      throw std::logic_error("ChunkStore: periodic save result for a chunk that is not being written");
    }
    s.writing = false;
    if (r.ok) {
      saveSucceeded(s);
    } else {
      saveFailed(r.key, s, r.error);
      s.chunk->dirty = true;  // saved again later (periodically, when it leaves the window, or by flush)
    }
    return;
  }
  if (r.save) {
    if (s.state != State::Saving) throw std::logic_error("ChunkStore: save result for a chunk that is not saving");
    if (r.ok) {
      saveSucceeded(s);
      if (s.wanted) {
        s.state = State::Resident;
        s.chunk->dirty = false;
        s.chunk->written = std::chrono::steady_clock::now();
      } else {
        slots_.erase(it);
      }
      return;
    }
    saveFailed(r.key, s, r.error);
    if (s.wanted) {
      s.state = State::Resident;
      s.chunk->dirty = true;
    } else {
      s.retry_save = true;
      s.retry_at = std::chrono::steady_clock::now() + retryDelay(cfg_.retry_backoff, s.save_failures);
    }
    return;
  }

  if (s.state != State::Loading) throw std::logic_error("ChunkStore: load result for a chunk that is not loading");
  switch (r.load.status) {
    case LoadStatus::Loaded:
    case LoadStatus::Missing:
      ++counters_.loads;
      break;
    case LoadStatus::Quarantined:
      ++counters_.loads;
      ++counters_.quarantined;
      logger_->log_error("[RollingBonxai]: chunk " + name(r.key) + " was damaged: " + r.load.error +
                         "; it starts empty");
      break;
    case LoadStatus::Incompatible:
    case LoadStatus::IoError:
      (r.load.status == LoadStatus::Incompatible ? counters_.incompatible : counters_.load_io_errors)++;
      if (s.load_failures++ == 0) {  // reported once per failure streak, not per attempt
        logger_->log_error("[RollingBonxai]: chunk " + name(r.key) + " could not be loaded: " + r.load.error +
                           (r.error.empty() ? "" : " " + r.error) +
                           "; the file is left alone, scans skip the chunk, retrying with a growing delay");
      }
      s.state = State::Failed;  // nothing is created in its place, so nothing can be saved over the file
      s.retry_at = std::chrono::steady_clock::now() + retryDelay(cfg_.retry_backoff, s.load_failures);
      return;
  }
  if (s.load_failures > 0) {
    logger_->log_info("[RollingBonxai]: chunk " + name(r.key) + " loaded after " + std::to_string(s.load_failures) +
                      " failed attempts");
    s.load_failures = 0;
  }
  if (!s.wanted) {
    slots_.erase(it);
    return;
  }
  s.state = State::Resident;
  s.chunk = std::make_unique<Resident>(std::shared_ptr<Grid>(std::move(r.load.grid)));
}

void ChunkStore::saveSucceeded(Slot& s)
{
  ++counters_.saves;
  if (s.save_failures > 0) {
    s.save_failures = 0;
    if (--failing_saves_ == 0) logger_->log_info("[RollingBonxai]: saving works again; every failed chunk is written");
  }
}

void ChunkStore::saveFailed(const ChunkCoord& c, Slot& s, const std::string& error)
{
  ++counters_.save_failures;
  // a failing disk fails every chunk: report the change from working to failing once, each chunk only at debug
  if (s.save_failures++ == 0 && failing_saves_++ == 0) {
    logger_->log_error("[RollingBonxai]: saving chunk " + name(c) + " failed: " + error +
                       "; unsaved chunks stay in memory and are retried with a growing delay");
  }
  logger_->log_debug("[RollingBonxai]: saving chunk " + name(c) + " failed: " + error);
}

size_t ChunkStore::saveOlderThan(std::chrono::steady_clock::duration age, size_t max_chunks)
{
  if (!cfg_.enable_io) return 0;
  const auto now = std::chrono::steady_clock::now();
  size_t started = 0;
  for (auto& [c, s] : slots_) {
    if (started >= max_chunks) break;
    if (s.state != State::Resident || !s.wanted || s.writing || !s.chunk->dirty || now - s.chunk->written < age) {
      continue;
    }
    // encoded here: the map goes on changing the grid. The state changes only once the job is queued, so a submit
    // that throws leaves the chunk dirty and saved later.
    submit(Job{true, c, nullptr, files_.encode(c, *s.chunk->grid)});
    s.writing = true;
    s.chunk->dirty = false;
    s.chunk->written = now;
    ++counters_.periodic_saves;
    ++started;
  }
  return started;
}

void ChunkStore::startSave(const ChunkCoord& c, Slot& s)
{
  submit(Job{true, c, s.chunk->grid, {}});  // first: if it throws, the chunk keeps its state and is saved later
  s.state = State::Saving;
  s.retry_save = false;
}

void ChunkStore::reconcile(const Window& window)
{
  applyResults(false);

  const auto now = std::chrono::steady_clock::now();
  for (auto it = slots_.begin(); it != slots_.end();) {
    Slot& s = it->second;
    s.wanted = window.contains(it->first);
    if (s.state == State::Failed) {
      // kept (not retried) outside the window, so coming back neither resets its delay nor reports it again
      if (s.wanted && now >= s.retry_at) {
        submit(Job{false, it->first, nullptr, {}});
        s.state = State::Loading;
      }
    } else if (!s.wanted && s.state == State::Resident && !s.writing) {  // writing: evicted once it is written
      if (s.chunk->dirty && cfg_.enable_io) {
        startSave(it->first, s);
      } else {
        it = slots_.erase(it);
        continue;
      }
    } else if (s.state == State::Saving && s.retry_save) {
      if (s.wanted) {  // back in the window before the retry: resident again, still dirty
        s.state = State::Resident;
        s.retry_save = false;
      } else if (now >= s.retry_at) {
        startSave(it->first, s);
      }
    }
    ++it;
  }

  // failed chunks remembered outside the window: at most the window's chunk count, the ones due soonest are forgotten
  std::vector<decltype(slots_)::iterator> outside;
  for (auto it = slots_.begin(); it != slots_.end(); ++it) {
    if (it->second.state == State::Failed && !it->second.wanted) outside.push_back(it);
  }
  if (outside.size() > window.chunkCount()) {
    const auto forget = outside.end() - long(window.chunkCount());
    std::nth_element(outside.begin(), forget, outside.end(),
                     [](auto a, auto b) { return a->second.retry_at < b->second.retry_at; });
    for (auto it = outside.begin(); it != forget; ++it) slots_.erase(*it);
  }

  // loads still queued for chunks that left the window are cancelled, so a fast drive does not build a backlog
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto j = jobs_.begin(); j != jobs_.end();) {
      auto it = j->save ? slots_.end() : slots_.find(j->key);
      if (it != slots_.end() && !it->second.wanted) {
        slots_.erase(it);
        --in_flight_;
        j = jobs_.erase(j);
      } else {
        ++j;
      }
    }
  }

  window.forEachChunk([&](const ChunkCoord& c) {
    if (slots_.count(c)) return;
    Slot& s = slots_[c];
    if (!cfg_.enable_io) {
      s.state = State::Resident;
      s.chunk = std::make_unique<Resident>(std::make_shared<Grid>(geo_.resolution()));
      return;
    }
    s.state = State::Loading;
    try {
      submit(Job{false, c, nullptr, {}});
    } catch (...) {  // no load queued: drop the slot, the next reconcile asks again
      slots_.erase(c);
      throw;
    }
  });

  // memory bound: chunks waiting to be written are not resident but still in memory
  const size_t cap = cfg_.max_pending_saves ? cfg_.max_pending_saves : std::max<size_t>(1, window.chunkCount());
  while (cfg_.enable_io && !threads_.empty() && savingCount() > cap && in_flight_ > 0) applyResults(true);
  applyResults(false);
  const size_t pending = savingCount();
  if (pending > cap && !over_cap_) {
    logger_->log_error("[RollingBonxai]: " + std::to_string(pending) + " chunks wait to be saved (cap " +
                       std::to_string(cap) + "): saves are failing, so memory grows until they succeed");
  } else if (pending <= cap && over_cap_) {
    logger_->log_info("[RollingBonxai]: chunks waiting to be saved are back under the cap");
  }
  over_cap_ = pending > cap;
}

bool ChunkStore::waitForWindow(const Window& window, std::chrono::milliseconds timeout)
{
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (true) {
    reconcile(window);
    bool all = true;
    window.forEachChunk([&](const ChunkCoord& c) {
      auto it = slots_.find(c);
      all = all && it != slots_.end() && (it->second.state == State::Resident || it->second.state == State::Failed);
    });
    if (all) return true;
    if (std::chrono::steady_clock::now() >= deadline) return false;
    if (in_flight_ == 0) return false;  // nothing in flight could change the answer
    {
      std::unique_lock<std::mutex> lock(mutex_);
      result_cv_.wait_until(lock, deadline, [this] { return !results_.empty(); });
    }
  }
}

bool ChunkStore::flush()
{
  if (!cfg_.enable_io) return true;
  // a save that was already running when the caller asked may fail late: give every chunk a few attempts
  for (int attempt = 0; attempt < 3; ++attempt) {
    applyResults(false);
    for (auto& [c, s] : slots_) {
      if ((s.state == State::Resident && s.chunk->dirty && !s.writing) || (s.state == State::Saving && s.retry_save)) {
        startSave(c, s);
      }
    }
    while (in_flight_ > 0) applyResults(!threads_.empty());
    bool ok = true;
    for (auto& [c, s] : slots_) {
      ok = ok && !(s.state == State::Resident && s.chunk->dirty) && s.state != State::Saving;
    }
    if (ok) return true;
  }
  return false;
}

}  // namespace RollingBonxai

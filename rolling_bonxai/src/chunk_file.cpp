#include "rolling_bonxai/chunk_file.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;

namespace RollingBonxai
{

namespace
{

constexpr char kMagic[8] = {'R', 'B', 'X', 'C', 'H', 'N', 'K', '\0'};
constexpr uint32_t kVersion = 1;
constexpr uint32_t kEndianMark = 0x01020304;
constexpr size_t kHeaderSize = 56;
constexpr size_t kCellSize = 10;
constexpr const char* kSuffix = ".rbc";

template <class T>
void put(std::string& out, size_t& at, T v)
{
  std::memcpy(&out[at], &v, sizeof(T));
  at += sizeof(T);
}

template <class T>
T get(const std::string& in, size_t& at)
{
  T v;
  std::memcpy(&v, &in[at], sizeof(T));
  at += sizeof(T);
  return v;
}

std::string errnoText(const char* what)
{
  return std::string(what) + ": " + std::strerror(errno);
}

/// False if the chunk file's header is intact (magic, header CRC) and names another format, byte order, voxel size or
/// chunk size. A file too damaged to tell is not counted: its load quarantines it.
bool sameMap(const std::string& p, const ChunkGeometry& geo)
{
  std::string h(kHeaderSize, '\0');
  std::ifstream in(p, std::ios::binary);
  if (!in.read(&h[0], std::streamsize(kHeaderSize)) || std::memcmp(h.data(), kMagic, sizeof(kMagic)) != 0) return true;
  size_t at = kHeaderSize - 4;
  if (get<uint32_t>(h, at) != crc32(h.data(), kHeaderSize - 4)) return true;
  at = sizeof(kMagic);
  const auto version = get<uint32_t>(h, at);
  const auto endian = get<uint32_t>(h, at);
  const auto voxel = get<double>(h, at);
  const auto dim = get<int32_t>(h, at);
  return version == kVersion && endian == kEndianMark && voxel == geo.resolution() && dim == geo.dim();
}

/// write(2) until done; the fault hook makes it stop half way and fail.
bool writeAll(int fd, const std::string& data, bool inject_fault)
{
  size_t done = 0;
  const size_t limit = inject_fault ? data.size() / 2 : data.size();
  while (done < limit) {
    const ssize_t n = ::write(fd, data.data() + done, limit - done);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    done += size_t(n);
  }
  if (inject_fault) {
    errno = EIO;
    return false;
  }
  return true;
}

bool syncDirectory(const std::string& dir)
{
  const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (fd < 0) return false;
  const bool ok = ::fsync(fd) == 0;
  ::close(fd);
  return ok;
}

/// write <final>.tmp.<pid>.<n>  ->  fsync(file)  ->  rename over <final>  ->  fsync(directory).
/// `fail(op)` is the fault hook. On failure the temp file is removed and the previous <final> is untouched, except
/// after a failed directory sync: then the new file is in place and only its durability is unknown.
bool writeAtomic(const std::string& dir, const std::string& final_path, const std::string& data,
                 const std::function<bool(const char*)>& fail, std::string* error)
{
  static std::atomic<uint64_t> counter{0};
  const std::string tmp = final_path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(counter++);

  auto failWith = [&](const std::string& what, int fd) {
    if (error) *error = what;
    if (fd >= 0) ::close(fd);
    ::unlink(tmp.c_str());
    return false;
  };

  if (fail("open")) { errno = EIO; return failWith(errnoText("open"), -1); }
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
  if (fd < 0) return failWith(errnoText("open"), -1);
  if (!writeAll(fd, data, fail("write"))) return failWith(errnoText("write"), fd);
  if (fail("fsync")) { errno = EIO; return failWith(errnoText("fsync"), fd); }
  if (::fsync(fd) != 0) return failWith(errnoText("fsync"), fd);
  if (::close(fd) != 0) return failWith(errnoText("close"), -1);
  if (fail("rename")) { errno = EIO; return failWith(errnoText("rename"), -1); }
  if (::rename(tmp.c_str(), final_path.c_str()) != 0) return failWith(errnoText("rename"), -1);
  if (fail("dirsync") ? (errno = EIO, true) : !syncDirectory(dir)) {
    if (error) *error = errnoText("fsync(directory)");
    return false;
  }
  return true;
}

/// MAP_INFO fields; false if the text is empty or cut short (a crash of a writer that did not sync).
struct MapInfo
{
  long format{-1};
  double voxel_size{0.0};
  long chunk_dim{-1};
};
bool parseMapInfo(const std::string& text, MapInfo& info)
{
  std::istringstream in(text);
  bool f = false, v = false, d = false;
  for (std::string line; std::getline(in, line);) {
    std::istringstream l(line);
    std::string key;
    l >> key;
    if (key == "format") f = bool(l >> info.format);
    else if (key == "voxel_size") v = bool(l >> info.voxel_size);
    else if (key == "chunk_dim") d = bool(l >> info.chunk_dim);
  }
  return f && v && d;
}

}  // namespace

uint32_t crc32(const void* data, size_t size, uint32_t crc)
{
  static const std::array<uint32_t, 256> table = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      t[i] = c;
    }
    return t;
  }();
  const auto* p = static_cast<const uint8_t*>(data);
  crc = ~crc;
  for (size_t i = 0; i < size; ++i) crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
  return ~crc;
}

ChunkFiles::ChunkFiles(std::string folder, const ChunkGeometry& geo, FaultHook fault)
    : folder_(std::move(folder)), geo_(geo), fault_(std::move(fault))
{}

ChunkFiles::~ChunkFiles()
{
  if (lock_fd_ >= 0) ::close(lock_fd_);  // releases the folder lock
}

std::string ChunkFiles::open()
{
  // A folder of the old engine (<coord>/<coord>.chunk, no MAP_INFO) is refused before anything is written into it:
  // this version cannot read it, and taking it over would hide the old map without a word.
  if (fs::is_directory(folder_) && !fs::exists(fs::path(folder_) / "MAP_INFO")) {
    try {
      for (const auto& e : fs::directory_iterator(folder_)) {
        bool old = e.path().extension() == ".chunk";
        if (!old && e.is_directory()) {
          for (const auto& f : fs::directory_iterator(e.path())) old = old || f.path().extension() == ".chunk";
        }
        if (old) {
          throw std::runtime_error("chunk folder " + folder_ + " holds a map in the old format (" +
                                   e.path().filename().string() + ": <coord>/<coord>.chunk files) that this version "
                                   "cannot read; nothing was changed. Use another folder, or move the old map away.");
        }
      }
    } catch (const fs::filesystem_error& e) {
      throw std::runtime_error("chunk folder " + folder_ + " could not be checked for a map in the old format: " +
                               e.what() + ". Make it readable, or use another folder.");
    }
  }
  fs::create_directories(folder_);
  // one map per folder: a second one would overwrite our chunks and delete our live temp files below
  if (lock_fd_ < 0) {
    const std::string lock_path = folder_ + "/LOCK";
    lock_fd_ = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (lock_fd_ < 0) throw std::runtime_error("cannot open " + lock_path + ": " + std::strerror(errno));
    if (::flock(lock_fd_, LOCK_EX | LOCK_NB) != 0) {
      const int e = errno;
      ::close(lock_fd_);
      lock_fd_ = -1;
      throw std::runtime_error("chunk folder " + folder_ + " is in use by another map (" + lock_path + " is locked: " +
                               std::strerror(e) + ")");
    }
  }
  for (const auto& entry : fs::directory_iterator(folder_)) {
    // a temp file is never the current version of a chunk: it is what a crash left before its rename
    if (entry.path().filename().string().find(".tmp.") != std::string::npos) {
      std::error_code ec;
      fs::remove(entry.path(), ec);
    }
  }
  std::ostringstream info;
  info.precision(17);
  info << "rolling_bonxai chunk folder\nformat " << kVersion << "\nvoxel_size " << geo_.resolution()
       << "\nchunk_dim " << geo_.dim() << "\n";
  const std::string info_path = (fs::path(folder_) / "MAP_INFO").string();
  std::string warning;
  if (fs::exists(info_path)) {
    std::ifstream in(info_path);
    std::stringstream have;
    have << in.rdbuf();
    MapInfo m;
    if (parseMapInfo(have.str(), m)) {
      if (m.format != long(kVersion) || m.voxel_size != geo_.resolution() || m.chunk_dim != long(geo_.dim())) {
        throw std::runtime_error("chunk folder " + folder_ + " holds another map:\n" + have.str() +
                                 "this map is:\n" + info.str());
      }
      return warning;
    }
    // torn by a crash: rewrite it, unless a chunk file shows that the folder belongs to another map
    for (const auto& e : fs::directory_iterator(folder_)) {
      if (e.path().extension() == kSuffix && !sameMap(e.path().string(), geo_)) {
        throw std::runtime_error("chunk folder " + folder_ + " has a damaged MAP_INFO and holds another map (" +
                                 e.path().filename().string() + " has another format, voxel size or chunk size); "
                                 "MAP_INFO was not rewritten. Use another folder, or move the old map away.");
      }
    }
    warning = "chunk folder " + folder_ + ": MAP_INFO was empty or incomplete (a crash while it was written?); rewritten";
  }
  std::string error;
  if (!writeAtomic(folder_, info_path, info.str(), [](const char*) { return false; }, &error)) {
    throw std::runtime_error("cannot write " + info_path + ": " + error);
  }
  return warning;
}

std::string ChunkFiles::path(const ChunkCoord& c) const
{
  return folder_ + "/c_" + std::to_string(c.x) + "_" + std::to_string(c.y) + "_" + std::to_string(c.z) + kSuffix;
}

std::string ChunkFiles::encode(const ChunkCoord& c, const Grid& grid) const
{
  struct Rec { uint16_t x, y, z; int32_t v; };
  std::vector<Rec> cells;
  const Key o = geo_.chunkOrigin(c);
  grid.forEachCell([&](const Cell& cell, const Key& k) {
    cells.push_back(Rec{uint16_t(k.x - o.x), uint16_t(k.y - o.y), uint16_t(k.z - o.z), cell.log_odds});
  });
  std::sort(cells.begin(), cells.end(), [](const Rec& a, const Rec& b) {
    return std::tie(a.z, a.y, a.x) < std::tie(b.z, b.y, b.x);
  });

  std::string out(kHeaderSize + cells.size() * kCellSize, '\0');
  size_t at = kHeaderSize;
  for (const auto& r : cells) {
    put(out, at, r.x);
    put(out, at, r.y);
    put(out, at, r.z);
    put(out, at, r.v);
  }
  at = 0;
  std::memcpy(&out[0], kMagic, sizeof(kMagic));
  at += sizeof(kMagic);
  put(out, at, kVersion);
  put(out, at, kEndianMark);
  put(out, at, geo_.resolution());
  put(out, at, geo_.dim());
  put(out, at, c.x);
  put(out, at, c.y);
  put(out, at, c.z);
  put(out, at, uint64_t(cells.size()));
  put(out, at, crc32(out.data() + kHeaderSize, out.size() - kHeaderSize));
  put(out, at, crc32(out.data(), at));
  return out;
}

bool ChunkFiles::save(const ChunkCoord& c, const Grid& grid, std::string* error) const
{
  return write(c, encode(c, grid), error);
}

bool ChunkFiles::write(const ChunkCoord& c, const std::string& encoded, std::string* error) const
{
  return writeAtomic(folder_, path(c), encoded, [this](const char* op) { return fail(op); }, error);
}

LoadResult ChunkFiles::load(const ChunkCoord& c) const
{
  LoadResult r;
  const std::string p = path(c);

  std::string data;
  bool oversized = false;
  {
    if (fail("read")) {
      r.status = LoadStatus::IoError;
      r.error = "read: injected fault";
      return r;
    }
    const int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
      if (errno == ENOENT) {
        r.status = LoadStatus::Missing;
        r.grid = std::make_unique<Grid>(geo_.resolution());
        return r;
      }
      r.status = LoadStatus::IoError;
      r.error = errnoText("open");
      return r;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
      r.status = LoadStatus::IoError;
      r.error = errnoText("fstat");
      ::close(fd);
      return r;
    }
    // checked before allocating: a garbage file of any size must not be read whole
    const uint64_t dim = uint64_t(geo_.dim());
    oversized = uint64_t(st.st_size) > kHeaderSize + dim * dim * dim * kCellSize;
    if (!oversized) data.resize(size_t(st.st_size));
    size_t done = 0;
    while (done < data.size()) {
      const ssize_t n = ::read(fd, &data[done], data.size() - done);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) break;
      done += size_t(n);
    }
    const bool read_ok = done == data.size();
    const int read_errno = errno;
    ::close(fd);
    if (!read_ok) {
      errno = read_errno;
      r.status = LoadStatus::IoError;
      r.error = errnoText("read");
      return r;
    }
  }

  auto quarantine = [&](const std::string& why) {
    std::string dst = p + ".corrupt";
    for (int n = 1; fs::exists(dst); ++n) dst = p + ".corrupt." + std::to_string(n);
    std::error_code ec;
    fs::rename(p, dst, ec);
    r.status = LoadStatus::Quarantined;
    r.error = why + (ec ? " (could not rename: " + ec.message() + ")" : " (moved to " + dst + ")");
    r.grid = std::make_unique<Grid>(geo_.resolution());
    return std::move(r);
  };

  if (oversized) return quarantine("larger than any chunk file can be");
  if (data.size() < kHeaderSize || std::memcmp(data.data(), kMagic, sizeof(kMagic)) != 0) {
    return quarantine("not a chunk file or truncated header");
  }
  size_t at = sizeof(kMagic);
  const auto version = get<uint32_t>(data, at);
  const auto endian = get<uint32_t>(data, at);
  const auto voxel = get<double>(data, at);
  const auto dim = get<int32_t>(data, at);
  const auto kx = get<int32_t>(data, at);
  const auto ky = get<int32_t>(data, at);
  const auto kz = get<int32_t>(data, at);
  const auto count = get<uint64_t>(data, at);
  const auto payload_crc = get<uint32_t>(data, at);
  const auto header_crc = get<uint32_t>(data, at);
  if (header_crc != crc32(data.data(), kHeaderSize - 4)) return quarantine("header CRC mismatch");
  if (version != kVersion || endian != kEndianMark || voxel != geo_.resolution() || dim != geo_.dim()) {
    r.status = LoadStatus::Incompatible;
    r.error = "format " + std::to_string(version) + ", voxel " + std::to_string(voxel) + ", chunk_dim " +
              std::to_string(dim);
    return r;
  }
  if (kx != c.x || ky != c.y || kz != c.z) return quarantine("file holds another chunk");
  if (count > (data.size() - kHeaderSize) / kCellSize || data.size() != kHeaderSize + count * kCellSize) {
    return quarantine("length does not match the cell count (truncated or padded)");
  }
  if (payload_crc != crc32(data.data() + kHeaderSize, data.size() - kHeaderSize)) {
    return quarantine("payload CRC mismatch");
  }

  auto grid = std::make_unique<Grid>(geo_.resolution());
  auto acc = grid->createAccessor();
  const Key o = geo_.chunkOrigin(c);
  for (uint64_t i = 0; i < count; ++i) {
    const auto x = get<uint16_t>(data, at), y = get<uint16_t>(data, at), z = get<uint16_t>(data, at);
    const auto v = get<int32_t>(data, at);
    if (x >= dim || y >= dim || z >= dim || v > kMaxCellLogOdds || v < -kMaxCellLogOdds) {
      return quarantine("cell outside the chunk or value out of range");
    }
    Cell cell;
    cell.log_odds = v;
    acc.setValue(Key{o.x + x, o.y + y, o.z + z}, cell);
  }
  r.status = LoadStatus::Loaded;
  r.grid = std::move(grid);
  return r;
}

}  // namespace RollingBonxai

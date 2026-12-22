#pragma once

// One chunk = one file, written so that a reader (or a restart after a crash or power loss) only ever sees the old
// complete file or the new complete file:
//   write <name>.tmp.<unique>  ->  fsync(file)  ->  rename over <name>  ->  fsync(directory)
// and read back only if the header, the exact length and a CRC-32 of the payload all match.
//
// Layout (little-endian; the endian mark rejects a file written on a big-endian host):
//   char[8]  magic "RBXCHNK\0"     u32 version (1)   u32 endian mark 0x01020304
//   f64      voxel size            i32 chunk_dim     i32 chunk key x, y, z
//   u64      cell count            u32 payload CRC   u32 header CRC (of the 52 bytes before it)
//   payload: cell count x { u16 local x, y, z ; i32 log-odds }, sorted by (z, y, x)
// The sort makes the file a pure function of the chunk's cells: same map, same bytes.

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "rolling_bonxai/voxel_key.hpp"

namespace RollingBonxai
{

/// Called before each file operation with its name ("open", "write", "fsync", "rename", "dirsync", "read");
/// returning true makes that operation fail with EIO ("write" first writes half of the buffer). For tests.
/// ChunkStore also calls it with "submit" before queuing a job; true makes the queuing throw std::bad_alloc.
using FaultHook = std::function<bool(const char* op)>;

enum class LoadStatus
{
  Loaded,        ///< file read and verified
  Missing,       ///< no file: the chunk was never saved
  Quarantined,   ///< damaged file (bad magic, length or CRC): renamed to <name>.corrupt[.n]; chunk starts empty
  Incompatible,  ///< valid file of another format version, voxel size or chunk size: left untouched
  IoError,       ///< the file could not be read (EIO, EACCES, ...): left untouched, try again later
};

struct LoadResult
{
  LoadStatus status{LoadStatus::Missing};
  std::unique_ptr<Grid> grid;  ///< set for Loaded, Missing and Quarantined
  std::string error;
};

class ChunkFiles
{
public:
  ChunkFiles(std::string folder, const ChunkGeometry& geo, FaultHook fault = {});
  ~ChunkFiles();
  ChunkFiles(const ChunkFiles&) = delete;
  ChunkFiles& operator=(const ChunkFiles&) = delete;

  /// Locks the folder (flock on <folder>/LOCK, held until destruction; a second user gets std::runtime_error),
  /// creates the folder, removes temp files left by a crash, and checks (or writes, like a chunk: temp file, fsync,
  /// rename) the folder's MAP_INFO. Throws std::runtime_error if the folder belongs to a map with another format,
  /// voxel size or chunk size (by MAP_INFO, or by its chunk files if MAP_INFO is torn), that holds a map of the old
  /// engine (<coord>/<coord>.chunk), or that cannot be checked for one. Returns a warning to log ("" if none), e.g.
  /// when a torn MAP_INFO was rewritten.
  std::string open();

  std::string path(const ChunkCoord& c) const;

  /// Thread-safe for different chunks; the caller never saves and loads one chunk at the same time.
  bool save(const ChunkCoord& c, const Grid& grid, std::string* error = nullptr) const;
  /// save() of bytes made by encode() earlier (the grid may have changed since).
  bool write(const ChunkCoord& c, const std::string& encoded, std::string* error = nullptr) const;
  LoadResult load(const ChunkCoord& c) const;

  /// Encoding used by save() (exposed for tests).
  std::string encode(const ChunkCoord& c, const Grid& grid) const;

private:
  bool fail(const char* op) const { return fault_ && fault_(op); }

  std::string folder_;
  ChunkGeometry geo_;
  FaultHook fault_;
  int lock_fd_{-1};
};

uint32_t crc32(const void* data, size_t size, uint32_t crc = 0);

}  // namespace RollingBonxai

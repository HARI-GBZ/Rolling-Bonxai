# Header
std_msgs/Header header

uint32 active_chunk_count
uint32 dirty_chunk_count
uint32 clean_chunk_count
# Storage health. A failing disk shows here: pending_save_count and save_failures grow while saves fail.
uint32 pending_save_count  # chunks that left the window and are not on disk yet (kept in memory while saves fail)
uint32 failed_chunk_count  # chunks that could not be loaded; scans skip them, loads are retried with a growing delay
uint64 save_failures       # failed chunk saves since start
uint64 load_io_errors      # chunk loads that failed with an I/O error since start
uint64 quarantined         # damaged chunk files moved aside (the chunk started empty) since start
uint64 incompatible        # chunk files of another format, voxel size or chunk size (left alone) since start

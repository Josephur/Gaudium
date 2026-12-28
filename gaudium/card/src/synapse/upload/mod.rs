//! Pipelined host-to-device weight upload.
//!
//! The link moves pinned host memory faster than one thread can copy a checkpoint into it, and a
//! copy-then-wait loop leaves the DMA idle during every copy and the host idle during every
//! transfer. [`H2dStreamer`] keeps both busy: the bytes are copied into a small ring of pinned
//! buffers by several threads, each filled piece is handed to the DMA at once without waiting for
//! it, and the only waits are for a ring buffer that is about to be reused while its last transfer
//! is still in flight (one device event per buffer).
//!
//! Bytes that are not in the page cache take a second path. Faulting a mapped checkpoint in
//! through the page cache reads the drive at roughly half of what it delivers to direct I/O, so a
//! large piece whose pages are mostly absent is read from its file with `O_DIRECT`, block-aligned,
//! by the same threads, straight into the pinned ring: no page cache, no second copy. Whether a
//! piece is in memory is asked of the kernel (`mincore`), and its file and offset come from this
//! process's own mapping table; anything that does not fit (no file behind the bytes, an
//! unsupported file system, a failed read) falls back to the copy from the mapping.

mod direct_io;
mod streamer;
#[cfg(test)]
mod tests;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use direct_io::cold_mapping;
pub use direct_io::{copy_parallel, mapped_file_region, read_file_parallel, resident_fraction};
pub use streamer::{ChunkHeads, H2dStreamer, UploadStats};

/// Default ring: four buffers of 64 MiB.
pub const RING_BUFS: usize = 4;
pub const RING_BUF_BYTES: usize = 64 * 1024 * 1024;
/// Pieces below this are copied on the calling thread.
pub(super) const PAR_MIN_BYTES: usize = 4 * 1024 * 1024;
/// Pieces at least this large are candidates for a direct read.
pub(super) const DIRECT_MIN_BYTES: usize = 8 * 1024 * 1024;
/// A piece is read directly when less than this share of its pages is in memory.
pub(super) const DIRECT_RESIDENT_MAX: f64 = 0.5;
/// Alignment direct I/O needs for buffer address, file offset and length.
pub(super) const BLOCK: usize = 4096;
/// Environment variable: `0` disables the direct-read path.
pub const DIRECT_ENV: &str = "GAUDIUM_UPLOAD_DIRECT";

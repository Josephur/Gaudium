//! Reads of weight files past the page cache, and samples of a slice taken on its way to the card.
//!
//! Faulting a mapped checkpoint in through the page cache reads the drive at roughly half of what it
//! delivers to direct I/O. So a large piece whose pages are mostly absent is read from its file with
//! `O_DIRECT`, block-aligned, by several threads. Whether a piece is in memory is asked of the kernel
//! (`mincore`), and its file and offset come from this process's own mapping table; anything that
//! does not fit (no file behind the bytes, an unsupported file system, a failed read) is copied from
//! the mapping instead.

mod direct_io;
mod heads;
#[cfg(test)]
mod tests;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use direct_io::cold_mapping;
pub use direct_io::{read_file_parallel, resident_fraction};
pub use heads::ChunkHeads;

/// Pieces below this are read on the calling thread.
pub(super) const PAR_MIN_BYTES: usize = 4 * 1024 * 1024;
/// Pieces at least this large are candidates for a direct read.
pub(super) const DIRECT_MIN_BYTES: usize = 8 * 1024 * 1024;
/// A piece is read directly when less than this share of its pages is in memory.
pub(super) const DIRECT_RESIDENT_MAX: f64 = 0.5;
/// Alignment direct I/O needs for buffer address, file offset and length.
pub(super) const BLOCK: usize = 4096;
/// Environment variable: `0` disables the direct-read path.
pub const DIRECT_ENV: &str = "GAUDIUM_UPLOAD_DIRECT";

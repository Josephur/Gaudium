//! GGUF checkpoint reader (versions 2 and 3) over a read-only memory map.
//!
//! ```text
//! let g = Gguf::open("model.gguf" | "model-00001-of-00003.gguf" | "dir/")?;
//! g.arch()                                   general.architecture
//! g.kv("qwen35.block_count")                 typed metadata (arrays stay in the mapping)
//! g.tensor("blk.0.attn_q.weight")            name, dims (GGUF order), ggml type, byte range
//! dequant::rows_bf16(&g, t, r0, r1, &mut out) rows [r0, r1) decoded on the host
//! ```
//!
//! Format facts (GGUF specification and the reference reader, read for facts only):
//! - little-endian; header = magic `GGUF`, u32 version (2 or 3), u64 tensor count, u64
//!   key/value count; a string is a u64 length and that many UTF-8 bytes;
//! - a key/value is key, u32 value type, value; an array is u32 element type, u64 count, then
//!   the elements packed (string elements each with their own length);
//! - a tensor info is name, u32 rank, rank u64 dims (innermost first: a row-major `[out, in]`
//!   matrix is listed as `{in, out}`), u32 ggml type, u64 offset from the data section;
//! - the data section starts at the first multiple of `general.alignment` (default 32) after
//!   the tensor infos; every offset is a multiple of the alignment;
//! - a split model `<stem>-NNNNN-of-NNNNN.gguf` keeps the metadata in shard 0 and the keys
//!   `split.no` / `split.count` / `split.tensors.count` in every shard, each tensor in exactly
//!   one shard, with offsets relative to its own shard's data section.
//!
//! Every length, count, size and offset read from a file goes through the verified functions
//! of `gaudium/decisions/src/gguf_bounds.rs` before it is used, so a truncated or hostile file gives an
//! error naming the file and the key or tensor, never a panic or a read outside the mapping.

pub mod adapter;
mod cursor;
pub mod dequant;
pub mod dflash2;
mod file;
pub mod inspect;
pub mod qwen3;
pub mod qwen35;
pub mod qwen35_vision;
#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
pub mod rattle;
pub mod types;
mod values;

use std::fmt;

pub use file::{looks_like_gguf, Gguf, GgufFile, TensorInfo};
pub use types::{GgmlType, TypeInfo, ValueType};
pub use values::{ArrayView, ByteStrIter, StrIter, Value};

#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
use cursor::{bad_alignment, bad_version, parse_in_rust, Parsed};
#[cfg(test)]
use cursor::parse;
#[cfg(test)]
use file::split_name;
use file::list_gguf;
#[cfg(test)]
use std::fs;
#[cfg(test)]
use std::path::{Path, PathBuf};
#[cfg(test)]
use crate::decisions as v;
#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
use values::{Span, Stored};

/// Largest element count a tensor may have (the reference keeps counts in a signed 64-bit int).
pub const MAX_ELEMS: u64 = i64::MAX as u64;
/// Largest `general.alignment` accepted (a power of two; any power of two up to it is valid).
pub const MAX_ALIGNMENT: u64 = 1 << 30;
/// Default alignment of the data section.
pub const DEFAULT_ALIGNMENT: u64 = 32;
/// Largest tensor rank (the reference's limit).
pub const MAX_RANK: u64 = 4;
/// Deepest array-of-array nesting accepted.
pub const MAX_NESTING: u64 = 4;

/// A refused or unreadable GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufError {
    pub file: String,
    pub msg: String,
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.file.is_empty() {
            write!(f, "gguf: {}", self.msg)
        } else {
            write!(f, "gguf: {}: {}", self.file, self.msg)
        }
    }
}

impl std::error::Error for GgufError {}

fn err(file: &str, msg: impl Into<String>) -> GgufError {
    GgufError {
        file: file.to_owned(),
        msg: msg.into(),
    }
}

#[cfg(test)]
pub(crate) mod tests;

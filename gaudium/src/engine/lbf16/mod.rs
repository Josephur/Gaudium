//! Shared, model-agnostic Lossless BF16 (`LBF16-4E` v7) weight compression and
//! Gaudi 2 SRAM-streaming decompression for Direct-SCAL engines.
//!
//! # Format overview (`LBF16-4E` v7)
//!
//! Each group of two 512-element rows has one cyclic TPC owner. Each tile has a
//! 16-entry dictionary of BF16 high bytes (sign and upper seven exponent bits).
//! The low byte holds the remaining exponent bit and all seven mantissa bits.
//! - `t_e4` (`[256, rows]`, u8) stores two dictionary indices per byte.
//! - `t_low` (`[512, rows]`, u8) stores literal low bytes in channel order.
//! - `t_lut` (`[256]`, u8) repeats the dictionary across a full vector.
//! - Only the combination (index 15, low byte 255) needs a patch. The literal
//!   with this encoding also takes the escape path, preserving all bit patterns.
//! - `esc_meta` (host only) holds 25 prefix offsets passed as scalar words.
//!   Worker `w` owns two-row groups `w, w + 24, ...` and their escape pairs.
//! - `t_esc_data` (`[2, max(1, n_esc)]` `u32`): deduplicated 32-bit aligned
//!   BF16 escape pairs `(rc, val32)` where `rc = (row << 12) | col_even` and
//!   `val32 = w[row, col_even] | (w[row, col_even + 1] << 16)`.
//!
//! Reconstruction is bit-exact for all 65,536 BF16 bit patterns (`±0.0`,
//! subnormals, normals, infinities, and all NaN payloads). Typical BF16 LLM
//! weights compress from `16.0` to `~12.05` bits/weight (`~24.7%` HBM savings)
//! and decompress on the 24 TPC cores directly into 2-bank ping-pong device
//! SRAM (`<= 24 MiB` per bank) overlapped with MME matrix multiplication.

pub mod cache;
pub mod codec;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod kernel;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod stream;

pub use cache::{
    cache_file_path, checkpoint_fingerprint, default_cache_dir, entry_fingerprint,
    load_mapped_tiled, load_or_encode_checked_tiled, load_or_encode_tiled, load_tiled,
    peek_tiled_escape_counts, store_tiled, usable_host_budget, BudgetPermit, CacheError, CacheKey,
    EvictingShard, Lbf16HostBudget, MappedLbf16Tile, MappedLbf16Tiled, CACHE_CONTAINER_VERSION,
    CACHE_EXT, CACHE_MAGIC,
};
pub use codec::{
    check_nk_escape_budget_le_bytes, check_tile_escape_budget_slices, choose_tile_rows,
    decode_4e_bf16_ref, decode_tiled_4e_bf16_ref, decode_tiled_to_nk_ref, encode_4e_bf16,
    encode_4e_bf16_bounded, encode_4e_bf16_bytes, encode_tiled_4e_bf16,
    encode_tiled_4e_bf16_bounded, encode_tiled_4e_bf16_le_bytes,
    encode_tiled_4e_bf16_le_bytes_with, encode_tiled_4e_bf16_parallel,
    encode_tiled_kn_from_nk_4e_bf16, encode_tiled_kn_from_nk_4e_bf16_parallel, Lbf16Encoded,
    Lbf16Tile, Lbf16Tiled, TileLayout,
};

/// ABI version of the `LBF16-4E` v7 tensor layout and `lbf16_4e_asm_pf` kernel contract.
pub const LBF16_ABI_VERSION: u32 = 7;

/// Number of cyclic owners fixed by the Gaudi 2 kernel's stride and scalar ABI.
pub const LBF16_WORKERS: usize = 24;

/// BF16 elements per LBF16 logical row (`512` BF16 = `1,024` bytes output).
pub const ROW_ELEMS: usize = 512;

/// LBF16 logical rows processed per TPC grid unit (`2` rows = `1,024` BF16 = `2,048` bytes).
pub const ROWS_PER_GRID: usize = 2;

/// BF16 elements per TPC grid unit (`ROW_ELEMS * ROWS_PER_GRID = 1,024`).
pub const GRID_ELEMS: usize = ROW_ELEMS * ROWS_PER_GRID;

/// Size in bytes of the 16x-tiled 16-entry high-byte LUT (`256` bytes = 1 TPC vector).
pub const LBF16_LUT_BYTES: usize = 256;

/// Number of high bytes in the per-tile dictionary.
pub const LBF16_LITERAL_CODES: usize = 16;

/// This dictionary index together with low byte 0xff marks a patched element.
pub const LBF16_ESCAPE_INDEX: u8 = 15;

/// Maximum LBF16 rows in a single encoded block (`524,288` rows = `512 MiB` BF16).
///
/// Bounded so `(row << 12) | col_even` stays strictly non-negative as signed 32-bit
/// (`< 2^31`) and `ROW_ELEMS * rows <= i32::MAX` for TPC 32-bit tensor descriptors.
pub const LBF16_MAX_ROWS: usize = 1 << 19;

/// Device cache-line alignment in bytes required for every LBF16 tensor base.
pub const LBF16_CACHE_LINE: u64 = 128;

/// Aggregate compression and HBM footprint statistics for one or more LBF16 blocks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Lbf16Stats {
    /// Original uncompressed BF16 byte count (`weight_count * 2`).
    pub raw_bytes: u64,
    /// Unpadded HBM payload bytes (`e4 + low + lut + esc_data`), excluding host prefixes.
    pub compressed_bytes: u64,
    /// Total HBM bytes required when each sub-tensor is 128-byte aligned.
    pub aligned_hbm_bytes: u64,
    /// Number of BF16 elements encoded.
    pub weight_count: u64,
    /// Number of deduplicated 32-bit aligned escape pairs stored in `t_esc_data`.
    pub escape_pairs: u64,
    /// Number of individual BF16 elements requiring a patch.
    pub escape_raw: u64,
    /// Number of independently encoded LBF16 tiles represented by these stats.
    pub tile_count: usize,
}

impl Lbf16Stats {
    /// Unpadded effective bits per weight (`compressed_bytes * 8 / weight_count`).
    pub fn bits_per_weight(&self) -> f64 {
        if self.weight_count == 0 {
            0.0
        } else {
            (self.compressed_bytes as f64 * 8.0) / self.weight_count as f64
        }
    }

    /// 128-byte-aligned HBM effective bits per weight (`aligned_hbm_bytes * 8 / weight_count`).
    pub fn aligned_bits_per_weight(&self) -> f64 {
        if self.weight_count == 0 {
            0.0
        } else {
            (self.aligned_hbm_bytes as f64 * 8.0) / self.weight_count as f64
        }
    }

    /// Fractional byte savings relative to raw BF16 (`1.0 - compressed_bytes / raw_bytes`).
    pub fn savings_fraction(&self) -> f64 {
        if self.raw_bytes == 0 {
            0.0
        } else {
            1.0 - (self.compressed_bytes as f64 / self.raw_bytes as f64)
        }
    }

    /// Fraction of individual BF16 elements requiring a patch.
    pub fn escape_rate(&self) -> f64 {
        if self.weight_count == 0 {
            0.0
        } else {
            self.escape_raw as f64 / self.weight_count as f64
        }
    }

    /// Fold another block or matrix's statistics into `self`.
    pub fn accumulate(&mut self, other: Self) {
        self.raw_bytes = self.raw_bytes.saturating_add(other.raw_bytes);
        self.compressed_bytes = self.compressed_bytes.saturating_add(other.compressed_bytes);
        self.aligned_hbm_bytes = self
            .aligned_hbm_bytes
            .saturating_add(other.aligned_hbm_bytes);
        self.weight_count = self.weight_count.saturating_add(other.weight_count);
        self.escape_pairs = self.escape_pairs.saturating_add(other.escape_pairs);
        self.escape_raw = self.escape_raw.saturating_add(other.escape_raw);
        self.tile_count = self.tile_count.saturating_add(other.tile_count);
    }
}

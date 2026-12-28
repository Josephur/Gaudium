//! Reusable Direct-SCAL SRAM ping-pong streaming helper for `LBF16-4E` v7 projections.
//!
//! Uploads compressed tiles into HBM, plans two alternating `<= 24 MiB` SRAM banks, and emits
//! overlapped `TPC(lbf16_4e_asm_pf -> bank[i % 2]) || MME(bank[(i - 1) % 2])` nodes into any
//! Direct-SCAL DAG builder compatible with `g2cf-exec`'s `prepare_tiled_windows_reusing` /
//! `with_tiled_reuse`.
//!
//! The pinned SDK supports SRAM B for KN through K=8192 and short NK through K=1024.
//! For long NK reductions in SRAM choose [`Lbf16Output::TransposedPanel`] explicitly. This computes
//! W × Xᵀ with the weights in SRAM A, keeping the full reduction in one matrix product.
//! Direct long NK with HBM banks is also available. The requested placement and output
//! layout are never changed implicitly.

use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagSession, ResidentBuffer, StagedKernel},
    tpc::{Authenticated, Cache, Tensor},
};
use g2cf_mme_desc::{Bf16Matrix, Error as MmeError, Gemm, LayoutError};
use g2cf_proto::mem_map::{SRAM_BASE_ADDR, SRAM_SIZE};

use std::sync::Arc;

use crate::engine::direct_load::{self, Pool};

use super::cache::{EvictingShard, MappedLbf16Tile, MappedLbf16Tiled};
use super::codec::{Lbf16Encoded, Lbf16Tile, Lbf16Tiled, TileLayout};
use super::kernel::{launch_scalars, lbf16_index_space, LBF16_4E_SCALARS};
use super::{LBF16_CACHE_LINE, ROW_ELEMS};

type Error = Box<dyn std::error::Error>;
type Result<T> = std::result::Result<T, Error>;

/// Maximum per-bank capacity for 2-bank ping-pong in Gaudi 2's 48 MiB SRAM (`24 MiB`).
pub const MAX_SRAM_BANK_BYTES: u64 = 24 << 20;

/// Default tile byte ceiling for SRAM ping-pong planning (`24 MiB`).
pub const LBF16_DEFAULT_TILE_BYTES: usize = MAX_SRAM_BANK_BYTES as usize;

/// Checked alignment rounding to `align` (must be a non-zero power of two).
#[inline]
fn checked_align_up(value: u64, align: u64) -> std::result::Result<u64, String> {
    value
        .checked_next_multiple_of(align)
        .ok_or_else(|| format!("LBF16 alignment overflow for value {value} (align {align})"))
}

/// True when the entire `span` resides inside Gaudi 2's 48 MiB device SRAM aperture.
#[inline]
pub fn is_sram_span(span: Span) -> bool {
    let start = span.address();
    let Some(end) = start.checked_add(span.bytes()) else {
        return false;
    };
    start >= SRAM_BASE_ADDR && end <= SRAM_BASE_ADDR + SRAM_SIZE
}

/// 2-bank ping-pong staging plan (`<= 24 MiB` per bank in SRAM, or HBM fallback).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lbf16SramPlan {
    banks: [Span; 2],
    bank_bytes: u64,
}

impl Lbf16SramPlan {
    /// Carve two disjoint, 128-byte-aligned ping-pong banks of `bank_bytes` each from `sram`.
    // TODO(rusty-bends-overhaul): banks[0] and banks[1] are disjoint, 128-byte aligned,
    // contained within `sram`, and each <= MAX_SRAM_BANK_BYTES.
    pub fn from_sram_span(sram: Span, bank_bytes: u64) -> std::result::Result<Self, String> {
        if bank_bytes == 0 || bank_bytes > MAX_SRAM_BANK_BYTES {
            return Err(format!(
                "LBF16 SRAM bank_bytes ({bank_bytes}) must be in 1..={MAX_SRAM_BANK_BYTES}"
            ));
        }
        if !sram.address().is_multiple_of(CACHE_LINE) {
            return Err("LBF16 SRAM base span must be 128-byte aligned".into());
        }
        let stride = checked_align_up(bank_bytes, CACHE_LINE)?;
        let needed = stride
            .checked_add(bank_bytes)
            .ok_or("LBF16 SRAM bank size overflow")?;
        if needed > sram.bytes() {
            return Err(format!(
                "LBF16 2-bank plan requires {needed} B (2 x {bank_bytes} B), but span has {} B",
                sram.bytes()
            ));
        }
        let b0 = sram
            .subspan(0, bank_bytes)
            .map_err(|e| format!("bank 0: {e}"))?;
        let b1 = sram
            .subspan(stride, bank_bytes)
            .map_err(|e| format!("bank 1: {e}"))?;
        Self::from_banks([b0, b1])
    }

    /// Construct a ping-pong plan from two pre-allocated disjoint, 128-byte-aligned banks
    /// (device SRAM or HBM fallback).
    // TODO(rusty-bends-overhaul): banks are non-empty, disjoint, 128-byte aligned, and if
    // SRAM-backed each bank is <= MAX_SRAM_BANK_BYTES.
    pub fn from_banks(banks: [Span; 2]) -> std::result::Result<Self, String> {
        for (i, b) in banks.iter().enumerate() {
            if b.bytes() == 0 || !b.address().is_multiple_of(CACHE_LINE) {
                return Err(format!(
                    "LBF16 bank {i} must be non-empty and 128-byte aligned"
                ));
            }
            if is_sram_span(*b) && b.bytes() > MAX_SRAM_BANK_BYTES {
                return Err(format!(
                    "LBF16 SRAM bank {i} ({} B) exceeds MAX_SRAM_BANK_BYTES ({MAX_SRAM_BANK_BYTES})",
                    b.bytes()
                ));
            }
        }
        if banks[0].overlaps(banks[1]) {
            return Err("LBF16 ping-pong banks must be disjoint".into());
        }
        let bank_bytes = banks[0].bytes().min(banks[1].bytes());
        Ok(Self { banks, bank_bytes })
    }

    /// Both ping-pong staging spans `[bank0, bank1]`.
    pub const fn banks(&self) -> [Span; 2] {
        self.banks
    }

    /// Reuse spans to pass to `DagSession::prepare_tiled_windows_reusing` / `with_tiled_reuse`.
    pub const fn reuse_spans(&self) -> [Span; 2] {
        self.banks
    }

    /// Usable byte capacity of each ping-pong bank.
    pub const fn bank_bytes(&self) -> u64 {
        self.bank_bytes
    }

    /// True if both ping-pong banks reside in Gaudi 2 device SRAM.
    pub fn is_sram(&self) -> bool {
        is_sram_span(self.banks[0]) && is_sram_span(self.banks[1])
    }
}

/// Device HBM spans of one compressed `LBF16-4E` v7 tile (immutable once reserved).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lbf16TileSpans {
    tile_offset: u32,
    tile_rows: u32,
    tile_cols: u32,
    lbf16_rows: u32,
    n_esc: u32,
    esc_slots: u32,
    e4: Span,
    low: Span,
    lut: Span,
    scalars: [u32; LBF16_4E_SCALARS],
    esc_data: Span,
}

impl Lbf16TileSpans {
    /// Starting channel index along the tiled axis (`N`) in the parent matrix.
    pub const fn tile_offset(&self) -> u32 {
        self.tile_offset
    }
    /// Stored 2D row count of this tile (`cur_n` for `Nk`, `K` for `Kn`).
    pub const fn tile_rows(&self) -> u32 {
        self.tile_rows
    }
    /// Stored 2D column count of this tile (`K` for `Nk`, `cur_n` for `Kn`).
    pub const fn tile_cols(&self) -> u32 {
        self.tile_cols
    }
    /// Number of flattened 512-element LBF16 rows in this tile.
    pub const fn lbf16_rows(&self) -> u32 {
        self.lbf16_rows
    }
    /// Number of active escape pairs in this tile.
    pub const fn n_esc(&self) -> u32 {
        self.n_esc
    }
    /// Allocated pair slots in `esc_data` (`max(1, n_esc)`).
    pub const fn esc_slots(&self) -> u32 {
        self.esc_slots
    }
    pub const fn e4(&self) -> Span {
        self.e4
    }
    pub const fn low(&self) -> Span {
        self.low
    }
    pub const fn lut(&self) -> Span {
        self.lut
    }
    /// Immutable worker counts and pair prefixes captured at reservation.
    pub const fn scalars(&self) -> &[u32; LBF16_4E_SCALARS] {
        &self.scalars
    }
    pub const fn esc_data(&self) -> Span {
        self.esc_data
    }

    /// Exact 128-byte-aligned HBM bytes required for one encoded tile.
    pub fn aligned_hbm_bytes(encoded: &Lbf16Encoded) -> u64 {
        encoded.aligned_hbm_bytes()
    }

    /// Uncompressed BF16 output footprint in bytes (`lbf16_rows * 512 * 2`).
    pub const fn decompressed_bytes(&self) -> u64 {
        self.lbf16_rows as u64 * ROW_ELEMS as u64 * 2
    }

    fn all_spans(&self) -> [Span; 4] {
        [self.e4, self.low, self.lut, self.esc_data]
    }

    fn matches_tile(&self, idx: usize, tile: &Lbf16Tile) -> std::result::Result<(), String> {
        let enc = &tile.encoded;
        if self.tile_offset != tile.tile_offset
            || self.tile_rows != tile.tile_rows
            || self.tile_cols != tile.tile_cols
            || self.lbf16_rows != enc.rows
            || self.n_esc != enc.n_esc
            || self.esc_slots != enc.esc_slots()
            || self.scalars != launch_scalars(enc.grid1(), &enc.esc_meta)
        {
            return Err(format!(
                "LBF16 tile {idx} reserved metadata differs from encoded tile"
            ));
        }
        if self.e4.bytes() != enc.e4.len() as u64
            || self.low.bytes() != enc.low.len() as u64
            || self.lut.bytes() != enc.lut.len() as u64
            || self.esc_data.bytes() != (enc.esc_data.len() as u64) * 4
        {
            return Err(format!(
                "LBF16 tile {idx} reserved span byte lengths differ from encoded payload"
            ));
        }
        Ok(())
    }

    /// Reserve all 4 compressed buffers persistently in `arena` at 128-byte alignment.
    // TODO(rusty-bends-overhaul): allocated spans are disjoint, 128-byte aligned, and exact
    // byte matches for every LBF16-4E kernel operand.
    pub fn reserve(arena: &mut Arena, tile: &Lbf16Tile) -> std::result::Result<Self, String> {
        tile.validate()?;
        let enc = &tile.encoded;
        let alloc = |a: &mut Arena, bytes: u64, what: &str| {
            a.persistent(bytes, CACHE_LINE)
                .map_err(|e| format!("LBF16 reserve {what} ({bytes} B): {e}"))
        };
        let e4 = alloc(arena, enc.e4.len() as u64, "t_e4")?;
        let low = alloc(arena, enc.low.len() as u64, "t_low")?;
        let lut = alloc(arena, enc.lut.len() as u64, "t_lut")?;
        let esc_data = alloc(arena, (enc.esc_data.len() as u64) * 4, "t_esc_data")?;
        Ok(Self {
            tile_offset: tile.tile_offset,
            tile_rows: tile.tile_rows,
            tile_cols: tile.tile_cols,
            lbf16_rows: enc.rows,
            n_esc: enc.n_esc,
            esc_slots: enc.esc_slots(),
            e4,
            low,
            lut,
            scalars: launch_scalars(enc.grid1(), &enc.esc_meta),
            esc_data,
        })
    }

    /// Carve all 4 compressed buffers inside a pre-allocated HBM `base` span starting at
    /// `offset`, returning `(spans, next_aligned_offset)`.
    // TODO(rusty-bends-overhaul): next_offset - offset.next_multiple_of(128) == aligned_hbm_bytes
    // and every carved subspan is disjoint and contained in `base`.
    pub fn subspan_from(
        base: Span,
        offset: u64,
        tile: &Lbf16Tile,
    ) -> std::result::Result<(Self, u64), String> {
        tile.validate()?;
        if !base.address().is_multiple_of(CACHE_LINE) {
            return Err("LBF16 base span must be 128-byte aligned".into());
        }
        let enc = &tile.encoded;
        let mut cur = checked_align_up(offset, LBF16_CACHE_LINE)?;
        let mut take = |bytes: u64, what: &str| -> std::result::Result<Span, String> {
            let sp = base
                .subspan(cur, bytes)
                .map_err(|e| format!("LBF16 subspan {what} ({bytes} B @ {cur}): {e}"))?;
            let padded = checked_align_up(bytes, LBF16_CACHE_LINE)?;
            cur = cur
                .checked_add(padded)
                .ok_or("LBF16 span offset overflow")?;
            Ok(sp)
        };
        let e4 = take(enc.e4.len() as u64, "t_e4")?;
        let low = take(enc.low.len() as u64, "t_low")?;
        let lut = take(enc.lut.len() as u64, "t_lut")?;
        let esc_data = take((enc.esc_data.len() as u64) * 4, "t_esc_data")?;
        if cur > base.bytes() {
            return Err(format!(
                "LBF16 aligned tile end ({cur} B) exceeds base span ({} B)",
                base.bytes()
            ));
        }
        Ok((
            Self {
                tile_offset: tile.tile_offset,
                tile_rows: tile.tile_rows,
                tile_cols: tile.tile_cols,
                lbf16_rows: enc.rows,
                n_esc: enc.n_esc,
                esc_slots: enc.esc_slots(),
                e4,
                low,
                lut,
                scalars: launch_scalars(enc.grid1(), &enc.esc_meta),
                esc_data,
            },
            cur,
        ))
    }

    /// Carve all 4 compressed buffers inside `base` for a zero-copy validated [`MappedLbf16Tile`].
    pub fn subspan_from_mapped(
        base: Span,
        offset: u64,
        tile: &MappedLbf16Tile,
    ) -> std::result::Result<(Self, u64), String> {
        if !base.address().is_multiple_of(CACHE_LINE) {
            return Err("LBF16 base span must be 128-byte aligned".into());
        }
        let mut cur = checked_align_up(offset, LBF16_CACHE_LINE)?;
        let mut take = |bytes: u64, what: &str| -> std::result::Result<Span, String> {
            let sp = base
                .subspan(cur, bytes)
                .map_err(|e| format!("LBF16 subspan {what} ({bytes} B @ {cur}): {e}"))?;
            let padded = checked_align_up(bytes, LBF16_CACHE_LINE)?;
            cur = cur
                .checked_add(padded)
                .ok_or("LBF16 span offset overflow")?;
            Ok(sp)
        };
        let e4 = take(tile.e4_range.len() as u64, "t_e4")?;
        let low = take(tile.low_range.len() as u64, "t_low")?;
        let lut = take(tile.lut_range.len() as u64, "t_lut")?;
        let esc_data = take(tile.esc_data_range.len() as u64, "t_esc_data")?;
        if cur > base.bytes() {
            return Err(format!(
                "LBF16 aligned tile end ({cur} B) exceeds base span ({} B)",
                base.bytes()
            ));
        }
        Ok((
            Self {
                tile_offset: tile.tile_offset,
                tile_rows: tile.tile_rows,
                tile_cols: tile.tile_cols,
                lbf16_rows: tile.rows,
                n_esc: tile.n_esc,
                esc_slots: tile.esc_slots(),
                e4,
                low,
                lut,
                scalars: launch_scalars(tile.grid1(), &tile.esc_meta),
                esc_data,
            },
            cur,
        ))
    }

    /// Build the 5 checked `g2cf-exec` tensor descriptors targeting decompressed output `out`.
    pub fn tensors(
        &self,
        out: Span,
    ) -> std::result::Result<[Tensor; 5], g2cf_exec::packets::PacketError> {
        Ok([
            Tensor::dense(self.e4, &[256, self.lbf16_rows])?,
            Tensor::dense(self.low, &[512, self.lbf16_rows])?,
            Tensor::dense(self.lut, &[256])?,
            Tensor::dense(self.esc_data, &[2, self.esc_slots])?,
            Tensor::dense(out, &[ROW_ELEMS as u32, self.lbf16_rows])?,
        ])
    }
}

/// Reserved (pre-upload) device HBM spans of all compressed tiles belonging to one matrix.
///
/// Must be validated and uploaded via [`Lbf16MatrixSpans::upload_to_session`] (or
/// [`Lbf16MatrixSpans::pack_into_pool`]) to obtain an [`Lbf16UploadedMatrix`] handle before
/// binding any TPC decompression launches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lbf16MatrixSpans {
    rows: u32,
    cols: u32,
    layout: TileLayout,
    tiles: Vec<Lbf16TileSpans>,
    hbm_bytes: u64,
}

/// Validated, uploaded handle to a compressed `LBF16-4E` matrix residing in device HBM.
///
/// Construction requires canonical [`Lbf16Tiled::validate`] verification (exact LUT replication,
/// monotonic CSR offsets, and exact escape marker correspondence) plus exact geometry and span
/// matching immediately prior to upload, closing the host-to-device CSR trust boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lbf16UploadedMatrix(Lbf16MatrixSpans);

impl Lbf16UploadedMatrix {
    pub const fn rows(&self) -> u32 {
        self.0.rows
    }
    pub const fn cols(&self) -> u32 {
        self.0.cols
    }
    pub const fn layout(&self) -> TileLayout {
        self.0.layout
    }
    pub fn tiles(&self) -> &[Lbf16TileSpans] {
        &self.0.tiles
    }
    pub const fn hbm_bytes(&self) -> u64 {
        self.0.hbm_bytes
    }
}

/// Bytes per escape pair `(rc, val32)` in `t_esc_data` (`2 x u32`).
pub const LBF16_ESC_PAIR_BYTES: u64 = 8;
/// Minimum per-tile escape reserve in bytes (`64 KiB` = `8,192` escape pairs).
pub const LBF16_MIN_ESC_RESERVE_BYTES: u64 = 64 << 10;
/// Maximum escape-pair fraction reserved per tile (`1 / 128` of all aligned pairs).
pub const LBF16_MAX_ESC_PAIR_DIVISOR: u64 = 128;

/// Maximum escape pairs reserved for a single tile of `tile_elems` BF16 elements:
/// `max(8192, (tile_elems / 2).div_ceil(128))` pairs (`>= 1/128` of pairs = `0.78125%`,
/// up to `1.5625%` of individual weights), occupying `pairs * 8` bytes in `t_esc_data`.
// TODO(rusty-bends-overhaul): tile_max_esc_pairs(elems) * 8 <= aligned escape reserve in
// slab_bytes_for_nk for every valid tile element count.
pub fn tile_max_esc_pairs(tile_elems: u64) -> u64 {
    let pairs = tile_elems / 2;
    let by_rate = pairs.div_ceil(LBF16_MAX_ESC_PAIR_DIVISOR);
    let by_floor = LBF16_MIN_ESC_RESERVE_BYTES / LBF16_ESC_PAIR_BYTES;
    by_rate.max(by_floor)
}

impl Lbf16MatrixSpans {
    pub const fn rows(&self) -> u32 {
        self.rows
    }
    pub const fn cols(&self) -> u32 {
        self.cols
    }
    pub const fn layout(&self) -> TileLayout {
        self.layout
    }
    pub fn tiles(&self) -> &[Lbf16TileSpans] {
        &self.tiles
    }
    pub const fn hbm_bytes(&self) -> u64 {
        self.hbm_bytes
    }

    /// Exact 128-byte-aligned HBM bytes required for `tiled`.
    pub fn required_hbm_bytes(tiled: &Lbf16Tiled) -> u64 {
        tiled.total_aligned_hbm_bytes()
    }

    /// Deterministic upper-bound HBM slab size for an `[n, k]` `TileLayout::Nk` matrix tiled
    /// with nominal width `tile_n` (without reading the checkpoint from disk).
    ///
    /// Accounts for the exact 128-byte-aligned `e4`, `low`, and `lut` planes of every tile plus
    /// an escape-pair budget of [`tile_max_esc_pairs`]`(elems) * 8` bytes (`max(64 KiB,
    /// ceil(pairs / 128) * 8)` per tile, covering up to `1/128` escape pairs = `0.78%` pairs /
    /// `1.56%` individual weight escapes). [`Self::check_tiled_fits_slab`] and [`Self::subspan_from`]
    /// enforce this bound fail-closed before upload.
    // TODO(rusty-bends-overhaul): slab_bytes_for_nk is cache-line aligned and strictly >= the
    // exact aligned_hbm_bytes for every tile whose escape-pair count is <= tile_max_esc_pairs.
    pub fn slab_bytes_for_nk(n: u32, k: u32, tile_n: u32) -> std::result::Result<u64, String> {
        if n == 0 || k == 0 || tile_n == 0 {
            return Err("LBF16 slab dimensions must be non-zero".into());
        }
        let mut rem = u64::from(n);
        let mut total = 0u64;
        while rem > 0 {
            let tn = rem.min(u64::from(tile_n));
            let elems = tn
                .checked_mul(u64::from(k))
                .ok_or("LBF16 slab element count overflow")?;
            if !elems.is_multiple_of(ROW_ELEMS as u64) {
                return Err(format!(
                    "LBF16 tile [{tn}, {k}] element count {elems} is not a multiple of {ROW_ELEMS}"
                ));
            }
            let e4 = checked_align_up(elems / 2, LBF16_CACHE_LINE)?;
            let low = checked_align_up(elems, LBF16_CACHE_LINE)?;
            let lut = checked_align_up(super::LBF16_LUT_BYTES as u64, LBF16_CACHE_LINE)?;
            let esc_bytes = tile_max_esc_pairs(elems)
                .checked_mul(LBF16_ESC_PAIR_BYTES)
                .ok_or("LBF16 escape reserve byte overflow")?;
            let esc = checked_align_up(esc_bytes, LBF16_CACHE_LINE)?;
            total = total
                .checked_add(e4)
                .and_then(|v| v.checked_add(low))
                .and_then(|v| v.checked_add(lut))
                .and_then(|v| v.checked_add(esc))
                .ok_or("LBF16 slab byte sum overflow")?;
            rem -= tn;
        }
        Ok(total)
    }

    /// Verify that `tiled` matches `[n, k, tile_n]` `TileLayout::Nk`, every tile satisfies
    /// `n_esc <= tile_max_esc_pairs(elems)`, and total aligned HBM bytes fit inside
    /// [`Self::slab_bytes_for_nk`].
    // TODO(rusty-bends-overhaul): a tiled matrix accepted by check_tiled_fits_slab always succeeds
    // in Lbf16MatrixSpans::subspan_from on a slab of size slab_bytes_for_nk(n, k, tile_n).
    pub fn check_tiled_fits_slab(
        tiled: &Lbf16Tiled,
        n: u32,
        k: u32,
        tile_n: u32,
    ) -> std::result::Result<(), String> {
        tiled.validate()?;
        if tiled.rows != n
            || tiled.cols != k
            || tiled.tile_extent != tile_n
            || tiled.layout != TileLayout::Nk
        {
            return Err(format!(
                "LBF16 tiled geometry [{}, {}, tile={}, {:?}] != expected [{n}, {k}, tile={tile_n}, Nk]",
                tiled.rows, tiled.cols, tiled.tile_extent, tiled.layout
            ));
        }
        for (idx, tile) in tiled.tiles.iter().enumerate() {
            let elems = tile.encoded.weight_count();
            let max_pairs = tile_max_esc_pairs(elems);
            let n_esc = u64::from(tile.encoded.n_esc);
            if n_esc > max_pairs {
                return Err(format!(
                    "LBF16 tile {idx} requires {n_esc} escape pairs ({} B), exceeding reserve of {max_pairs} pairs ({} B)",
                    n_esc.saturating_mul(LBF16_ESC_PAIR_BYTES),
                    max_pairs.saturating_mul(LBF16_ESC_PAIR_BYTES)
                ));
            }
        }
        let slab = Self::slab_bytes_for_nk(n, k, tile_n)?;
        let need = tiled.total_aligned_hbm_bytes();
        if need > slab {
            return Err(format!(
                "LBF16 matrix [{n}, {k}] needs {need} B, exceeding reserved slab {slab} B"
            ));
        }
        Ok(())
    }

    /// Verify that a zero-copy validated [`MappedLbf16Tiled`] fits inside [`Self::slab_bytes_for_nk`].
    pub fn check_mapped_fits_slab(
        mapped: &MappedLbf16Tiled,
        n: u32,
        k: u32,
        tile_n: u32,
    ) -> std::result::Result<(), String> {
        if mapped.rows != n
            || mapped.cols != k
            || mapped.tile_extent != tile_n
            || mapped.layout != TileLayout::Nk
        {
            return Err(format!(
                "LBF16 mapped geometry [{}, {}, tile={}, {:?}] != expected [{n}, {k}, tile={tile_n}, Nk]",
                mapped.rows, mapped.cols, mapped.tile_extent, mapped.layout
            ));
        }
        for (idx, tile) in mapped.tiles.iter().enumerate() {
            let max_pairs = tile_max_esc_pairs(tile.weight_count());
            let n_esc = u64::from(tile.n_esc);
            if n_esc > max_pairs {
                return Err(format!(
                    "LBF16 mapped tile {idx} requires {n_esc} escape pairs ({} B), exceeding reserve of {max_pairs} pairs ({} B)",
                    n_esc.saturating_mul(LBF16_ESC_PAIR_BYTES),
                    max_pairs.saturating_mul(LBF16_ESC_PAIR_BYTES)
                ));
            }
        }
        let slab = Self::slab_bytes_for_nk(n, k, tile_n)?;
        let need = mapped.total_aligned_hbm_bytes();
        if need > slab {
            return Err(format!(
                "LBF16 mapped matrix [{n}, {k}] needs {need} B, exceeding reserved slab {slab} B"
            ));
        }
        Ok(())
    }

    /// Revalidate `tiled` canonically and verify every reserved tile span matches it exactly.
    // TODO(rusty-bends-overhaul): every scalar prefix, LUT entry, and tensor payload
    // matches the reserved device spans and satisfies Lbf16Tiled::validate before any TPC launch.
    pub fn verify_matches_encoded(&self, tiled: &Lbf16Tiled) -> std::result::Result<(), String> {
        tiled.validate()?;
        if self.rows != tiled.rows || self.cols != tiled.cols || self.layout != tiled.layout {
            return Err(format!(
                "LBF16 reserved matrix [{}, {}, {:?}] != encoded [{}, {}, {:?}]",
                self.rows, self.cols, self.layout, tiled.rows, tiled.cols, tiled.layout
            ));
        }
        if self.tiles.len() != tiled.tiles.len() {
            return Err(format!(
                "LBF16 tile count mismatch: reserved {}, encoded {}",
                self.tiles.len(),
                tiled.tiles.len()
            ));
        }
        for (idx, (sp, tile)) in self.tiles.iter().zip(&tiled.tiles).enumerate() {
            sp.matches_tile(idx, tile)?;
        }
        Ok(())
    }

    /// Reserve HBM spans for every tile of `tiled` in `arena`.
    // TODO(rusty-bends-overhaul): hbm_bytes equals the sum of aligned tile reservations and
    // arena consumption does not exceed required_hbm_bytes (modulo initial alignment).
    pub fn reserve(arena: &mut Arena, tiled: &Lbf16Tiled) -> std::result::Result<Self, String> {
        tiled.validate()?;
        let mut tiles = Vec::with_capacity(tiled.tiles.len());
        let mut total = 0u64;
        for tile in &tiled.tiles {
            let sp = Lbf16TileSpans::reserve(arena, tile)?;
            total = total
                .checked_add(tile.encoded.aligned_hbm_bytes())
                .ok_or("LBF16 HBM byte sum overflow")?;
            tiles.push(sp);
        }
        Ok(Self {
            rows: tiled.rows,
            cols: tiled.cols,
            layout: tiled.layout,
            tiles,
            hbm_bytes: total,
        })
    }

    /// Carve HBM spans for every tile of `tiled` from a pre-allocated HBM `base` span.
    pub fn subspan_from(
        base: Span,
        offset: u64,
        tiled: &Lbf16Tiled,
    ) -> std::result::Result<(Self, u64), String> {
        tiled.validate()?;
        let start = checked_align_up(offset, LBF16_CACHE_LINE)?;
        let mut cur = start;
        let mut tiles = Vec::with_capacity(tiled.tiles.len());
        for tile in &tiled.tiles {
            let (sp, next) = Lbf16TileSpans::subspan_from(base, cur, tile)?;
            tiles.push(sp);
            cur = next;
        }
        Ok((
            Self {
                rows: tiled.rows,
                cols: tiled.cols,
                layout: tiled.layout,
                tiles,
                hbm_bytes: cur - start,
            },
            cur,
        ))
    }

    /// Validate `tiled` canonically, verify all spans lie inside `buffer`, upload every
    /// compressed buffer to `session`, and return an immutable [`Lbf16UploadedMatrix`] handle.
    ///
    /// Consumes `self` so any partial upload failure invalidates the reservation handle.
    pub fn upload_to_session(
        self,
        tiled: &Lbf16Tiled,
        session: &mut DagSession,
        buffer: ResidentBuffer,
    ) -> Result<Lbf16UploadedMatrix> {
        self.verify_matches_encoded(tiled)?;
        let buf_span = buffer.span();
        let buffer_base = buffer.address();
        for (idx, sp) in self.tiles.iter().enumerate() {
            for sub in sp.all_spans() {
                if !buf_span.contains(sub) {
                    return Err(format!(
                        "LBF16 tile {idx} span [0x{:x}, +{}) lies outside resident buffer [0x{:x}, +{})",
                        sub.address(),
                        sub.bytes(),
                        buf_span.address(),
                        buf_span.bytes()
                    )
                    .into());
                }
            }
        }
        let put = |session: &mut DagSession, span: Span, bytes: &[u8]| -> Result<()> {
            let rel = span
                .address()
                .checked_sub(buffer_base)
                .ok_or("LBF16 span lies before resident buffer base")?;
            if span.bytes() != bytes.len() as u64 {
                return Err("LBF16 upload byte length mismatch".into());
            }
            direct_load::upload(session, buffer, rel, bytes)
        };
        for (sp, tile) in self.tiles.iter().zip(&tiled.tiles) {
            let enc = &tile.encoded;
            put(session, sp.e4, &enc.e4)?;
            put(session, sp.low, &enc.low)?;
            put(session, sp.lut, &enc.lut)?;
            let mut data_bytes = Vec::with_capacity(enc.esc_data.len() * 4);
            for &d in &enc.esc_data {
                data_bytes.extend_from_slice(&d.to_le_bytes());
            }
            put(session, sp.esc_data, &data_bytes)?;
        }
        Ok(Lbf16UploadedMatrix(self))
    }

    /// Carve and validate HBM spans for every tile of `tiled` from `base`, sealing the
    /// validated payload and reserved spans together for zero-rescan upload via
    /// [`ValidatedLbf16Matrix::pack_into_pool`].
    pub(crate) fn subspan_validated(
        base: Span,
        offset: u64,
        tiled: Lbf16Tiled,
    ) -> std::result::Result<(ValidatedLbf16Matrix, u64), String> {
        let (spans, next) = Self::subspan_from(base, offset, &tiled)?;
        Ok((
            ValidatedLbf16Matrix {
                spans,
                payload: ValidatedLbf16Payload::Owned(tiled),
            },
            next,
        ))
    }

    /// Carve HBM spans for every tile of a zero-copy validated [`MappedLbf16Tiled`] from `base`,
    /// keeping zero heap copies of `e4`, `low`, `lut`, or `esc_data`.
    pub(crate) fn subspan_validated_mapped(
        base: Span,
        offset: u64,
        mapped: MappedLbf16Tiled,
    ) -> std::result::Result<(ValidatedLbf16Matrix, u64), String> {
        let (spans, cur) = Self::mapped_layout(base, offset, &mapped)?;
        Ok((ValidatedLbf16Matrix { spans, payload: ValidatedLbf16Payload::Mapped(mapped) }, cur))
    }

    /// Descriptor-only view for the offline page check. No device buffer or launch is returned.
    pub(crate) fn mapped_for_page_check(base: Span, mapped: &MappedLbf16Tiled) -> std::result::Result<Lbf16UploadedMatrix, String> {
        Self::mapped_layout(base, 0, mapped).map(|(spans, _)| Lbf16UploadedMatrix(spans))
    }

    fn mapped_layout(base: Span, offset: u64, mapped: &MappedLbf16Tiled) -> std::result::Result<(Self, u64), String> {
        let start = checked_align_up(offset, LBF16_CACHE_LINE)?;
        let mut cur = start;
        let mut tiles = Vec::with_capacity(mapped.tiles.len());
        for tile in &mapped.tiles {
            let (sp, next) = Lbf16TileSpans::subspan_from_mapped(base, cur, tile)?;
            tiles.push(sp);
            cur = next;
        }
        let spans = Self {
            rows: mapped.rows,
            cols: mapped.cols,
            layout: mapped.layout,
            tiles,
            hbm_bytes: cur - start,
        };
        Ok((spans, cur))
    }

    /// Validate `tiled` canonically and queue all compressed tile buffers onto Gaudium's
    /// parallel weight-upload [`Pool`], returning an [`Lbf16UploadedMatrix`] handle once queued.
    #[allow(dead_code)]
    pub(crate) fn pack_into_pool(
        self,
        tiled: Lbf16Tiled,
        name: &str,
        pool: &Pool<'_, '_>,
    ) -> Result<Lbf16UploadedMatrix> {
        self.verify_matches_encoded(&tiled)?;
        ValidatedLbf16Matrix {
            spans: self,
            payload: ValidatedLbf16Payload::Owned(tiled),
        }
        .pack_into_pool(name, pool)
    }

    /// Offline host-test constructor: enforces full canonical validation and span matching
    /// without touching a device session.
    #[cfg(test)]
    pub(crate) fn validate_for_offline_test(
        self,
        tiled: &Lbf16Tiled,
    ) -> std::result::Result<Lbf16UploadedMatrix, String> {
        self.verify_matches_encoded(tiled)?;
        Ok(Lbf16UploadedMatrix(self))
    }
}

enum ValidatedLbf16Payload {
    Owned(Lbf16Tiled),
    Mapped(MappedLbf16Tiled),
}

/// Sealed pair of canonically validated LBF16 payload (owned or zero-copy `mmap`) and exact
/// carved [`Lbf16MatrixSpans`], constructed on worker threads so upload needs no second serial scan.
pub(crate) struct ValidatedLbf16Matrix {
    spans: Lbf16MatrixSpans,
    payload: ValidatedLbf16Payload,
}

impl ValidatedLbf16Matrix {
    pub(crate) const fn hbm_bytes(&self) -> u64 {
        self.spans.hbm_bytes
    }

    pub(crate) fn esc_pairs(&self) -> u64 {
        match &self.payload {
            ValidatedLbf16Payload::Owned(t) => t.tiles.iter().map(|t| u64::from(t.encoded.n_esc)).sum(),
            ValidatedLbf16Payload::Mapped(m) => m.tiles.iter().map(|t| u64::from(t.n_esc)).sum(),
        }
    }

    /// Host bytes retained by this payload while waiting to be fed into the upload pool
    /// (owned compressed planes or mapped cache file working set).
    pub(crate) fn retained_host_bytes(&self) -> u64 {
        match &self.payload {
            ValidatedLbf16Payload::Owned(t) => t.stats().compressed_bytes,
            ValidatedLbf16Payload::Mapped(m) => m.file_bytes(),
        }
    }

    pub(crate) fn pack_into_pool(
        self,
        name: &str,
        pool: &Pool<'_, '_>,
    ) -> Result<Lbf16UploadedMatrix> {
        match self.payload {
            ValidatedLbf16Payload::Owned(tiled) => {
                for (idx, (sp, tile)) in self.spans.tiles.iter().zip(tiled.tiles).enumerate() {
                    let enc = tile.encoded;
                    pool.copy(&format!("{name}.t{idx}.e4"), sp.e4, enc.e4)?;
                    pool.copy(&format!("{name}.t{idx}.low"), sp.low, enc.low)?;
                    pool.copy(&format!("{name}.t{idx}.lut"), sp.lut, enc.lut.to_vec())?;
                    let mut data_bytes = Vec::with_capacity(enc.esc_data.len() * 4);
                    for d in enc.esc_data {
                        data_bytes.extend_from_slice(&d.to_le_bytes());
                    }
                    pool.copy(&format!("{name}.t{idx}.esc_data"), sp.esc_data, data_bytes)?;
                }
            }
            ValidatedLbf16Payload::Mapped(mapped) => {
                let pack_slice = |label: String,
                                  dst: Span,
                                  shard: Arc<EvictingShard>,
                                  range: std::ops::Range<usize>|
                 -> Result<()> {
                    if dst.bytes() != range.len() as u64 {
                        return Err(format!(
                            "{label}: mapped slice {} B != span {} B",
                            range.len(),
                            dst.bytes()
                        )
                        .into());
                    }
                    pool.pack(&label, dst, 1, move |at, out| {
                        let start = range.start + at;
                        out.copy_from_slice(&shard.as_bytes()[start..start + out.len()]);
                        Ok(())
                    })
                };
                for (idx, (sp, tile)) in self.spans.tiles.iter().zip(mapped.tiles).enumerate() {
                    pack_slice(
                        format!("{name}.t{idx}.e4"),
                        sp.e4,
                        Arc::clone(&mapped.shard),
                        tile.e4_range,
                    )?;
                    pack_slice(
                        format!("{name}.t{idx}.low"),
                        sp.low,
                        Arc::clone(&mapped.shard),
                        tile.low_range,
                    )?;
                    pack_slice(
                        format!("{name}.t{idx}.lut"),
                        sp.lut,
                        Arc::clone(&mapped.shard),
                        tile.lut_range,
                    )?;
                    pack_slice(
                        format!("{name}.t{idx}.esc_data"),
                        sp.esc_data,
                        Arc::clone(&mapped.shard),
                        tile.esc_data_range,
                    )?;
                }
            }
        }
        Ok(Lbf16UploadedMatrix(self.spans))
    }
}

/// Output buffer layout for a streamed tiled projection.
#[derive(Clone, Copy, Debug)]
pub enum Lbf16Output<'a> {
    /// Single contiguous `[M, N]` BF16 buffer.
    ///
    /// Valid when `M == 1` (each tile writes disjoint slice `C[0, offset..offset + tile_n]`)
    /// or when `tiles.len() == 1` (single tile writes all of `C[M, N]`).
    Contiguous(Span),
    /// One disjoint dense `[M, tile_n]` BF16 span per tile, in logical tile order `0..tiles.len()`.
    ///
    /// For ordinary multi-tile output with `M > 1`, keep the DAG spans pairwise
    /// disjoint (matching `direct_dense::f32_tiles`).
    PerTile(&'a [Span]),
    /// Store a full-K NK product as `[N, P]` BF16 in HBM where P is M rounded up
    /// to 128. Supply `[P, K]` activations in HBM, with the unused rows initialized
    /// to zero. Each output channel has M valid values followed by P-M padding.
    /// A compact `[M, N]` consumer needs a separate transpose or a strided read.
    /// The SDK checks panel geometry, including a multiple of 256 weight rows.
    TransposedPanel(Span),
}

/// Tracks ping-pong bank reuse edges across tiles and across multiple projections within one DAG.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Lbf16BankTracker {
    last_reader: [Option<usize>; 2],
    high_water_bytes: [u64; 2],
    next_slot: usize,
}

impl Lbf16BankTracker {
    pub const fn new() -> Self {
        Self {
            last_reader: [None, None],
            high_water_bytes: [0, 0],
            next_slot: 0,
        }
    }

    /// Last MME consumer node index that read each ping-pong bank, if any.
    pub const fn last_readers(&self) -> [Option<usize>; 2] {
        self.last_reader
    }
}

/// Binds validated `lbf16_4e_asm_pf` TPC launches either on a live `DagBinder` or offline.
pub enum Lbf16Binder<'a, 'b> {
    /// A model's authenticated kernel bank, also used for its offline discovery pass.
    Pinned(
        &'a dyn Fn(
            &[Tensor],
            &[u32],
            g2cf_exec::tpc::IndexSpace,
        ) -> std::result::Result<g2cf_exec::tpc::Launch, String>,
    ),
    Card {
        binder: &'a DagBinder<'b>,
        staged: StagedKernel,
        kernel: &'a Authenticated<'a>,
    },
    Offline {
        owned: &'a [Span],
        code: Span,
        kernel: &'a Authenticated<'a>,
    },
}

impl<'a, 'b> Lbf16Binder<'a, 'b> {
    /// Bind the same staged kernel for all tiles in this projection.
    pub const fn card(
        binder: &'a DagBinder<'b>,
        staged: StagedKernel,
        kernel: &'a Authenticated<'a>,
    ) -> Self {
        Self::Card {
            binder,
            staged,
            kernel,
        }
    }

    /// Bind the same immutable code for offline DAG validation.
    pub const fn offline(owned: &'a [Span], code: Span, kernel: &'a Authenticated<'a>) -> Self {
        Self::Offline {
            owned,
            code,
            kernel,
        }
    }

    // TODO(rusty-bends-overhaul): resident launches reuse identical code on a covered worker prefix.
    fn tile_launcher(
        &self,
    ) -> impl FnMut(&Lbf16TileSpans, Span) -> Result<Operation> + use<'_, 'a, 'b> {
        // No other TPC program intervenes within a projection group. Reset across calls because
        // the caller may append arbitrary work or start a different DAG between them.
        let mut covered = 0;
        move |tile, out| {
            let tensors = tile.tensors(out)?;
            let space = lbf16_index_space(tile.lbf16_rows)?;
            let cache = tile_cache(covered, space.grid[1]);
            let launch = match *self {
                Self::Pinned(bind) => bind(&tensors, tile.scalars(), space)?,
                Self::Card {
                    binder,
                    staged,
                    kernel,
                } => binder.tpc_launch(staged, kernel, &tensors, tile.scalars(), space, cache)?,
                Self::Offline {
                    owned,
                    code,
                    kernel,
                } => kernel.launch(owned, code, &tensors, tile.scalars(), space, cache)?,
            };
            covered = space.grid[1];
            Ok(Operation::Tpc(launch))
        }
    }
}

fn tile_cache(covered: u32, workers: u32) -> Cache {
    if workers > covered {
        Cache::Prefetch
    } else {
        Cache::Resident
    }
}

/// Node indices emitted by a streamed LBF16 projection call.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamedProjection {
    /// Node indices of all emitted `lbf16_4e_asm_pf` TPC decompress launches (in execution order).
    pub tpc_nodes: Vec<usize>,
    /// Node indices of all emitted MME GEMM nodes (in execution order).
    pub mme_nodes: Vec<usize>,
    /// Logical tile index executed at each step (`0..tiles.len()`).
    pub execution_order: Vec<usize>,
}

/// An independent product. All activation producers must precede this group.
/// Products may share read-only inputs. Outputs must be disjoint from every other view.
#[derive(Clone, Copy)]
pub struct Lbf16Projection<'a> {
    pub m: u32,
    pub a: Span,
    pub matrix: &'a Lbf16UploadedMatrix,
    pub output: Lbf16Output<'a>,
    pub after_a: &'a [usize],
}

impl Lbf16Projection<'_> {
    fn dimensions(&self) -> (u32, u32) {
        let matrix = self.matrix;
        match matrix.layout() {
            TileLayout::Nk => (matrix.cols(), matrix.rows()),
            TileLayout::Kn => (matrix.rows(), matrix.cols()),
        }
    }
}

fn bf(span: Span, pitch: u32) -> Bf16Matrix {
    Bf16Matrix::new(span.address(), span.bytes(), pitch)
}

fn checked_bf16_bytes(rows: u32, cols: u32) -> Result<u64> {
    u64::from(rows)
        .checked_mul(u64::from(cols))
        .and_then(|v| v.checked_mul(2))
        .ok_or_else(|| format!("LBF16 BF16 byte count overflow for [{rows}, {cols}]").into())
}

// TODO(rusty-bends-overhaul): P >= M, P is a multiple of 128 and all dimensions fit u32.
fn panel_pitch(m: u32) -> Result<u32> {
    m.checked_next_multiple_of(128)
        .filter(|&p| p != 0)
        .ok_or_else(|| "LBF16 invalid padded panel height".into())
}

fn preflight_output(output: Lbf16Output<'_>, tile_count: usize) -> Result<()> {
    if let Lbf16Output::PerTile(spans) = output {
        if spans.len() != tile_count {
            return Err(format!(
                "LBF16 PerTile output count {} != tile count {tile_count}",
                spans.len()
            )
            .into());
        }
        for i in 0..spans.len() {
            if !spans[i].address().is_multiple_of(CACHE_LINE) {
                return Err(format!(
                    "LBF16 PerTile[{i}] output span base 0x{:x} is not 128-byte aligned",
                    spans[i].address()
                )
                .into());
            }
            for j in (i + 1)..spans.len() {
                if spans[i].overlaps(spans[j]) {
                    return Err(format!(
                        "LBF16 PerTile output spans [{i}] and [{j}] overlap; outputs must be pairwise disjoint"
                    )
                    .into());
                }
            }
        }
    }
    Ok(())
}

fn resolve_c_tile(
    output: Lbf16Output<'_>,
    m: u32,
    n_total: u32,
    tile_idx: usize,
    tile_count: usize,
    tile_offset: u32,
    tile_n: u32,
) -> Result<Span> {
    let expected_bytes = checked_bf16_bytes(m, tile_n)?;
    match output {
        Lbf16Output::TransposedPanel(c) => {
            let pitch = panel_pitch(m)?;
            if c.bytes() != checked_bf16_bytes(n_total, pitch)? {
                return Err("LBF16 transposed output must cover exactly [N, P]".into());
            }
            // TODO(rusty-bends-overhaul): disjoint N ranges select disjoint whole panel rows.
            Ok(c.subspan(
                checked_bf16_bytes(tile_offset, pitch)?,
                checked_bf16_bytes(tile_n, pitch)?,
            )?)
        }
        Lbf16Output::Contiguous(c) => {
            if tile_count == 1 {
                if c.bytes() != expected_bytes {
                    return Err(format!(
                        "LBF16 output span {} B != expected {expected_bytes} B for [{m}, {tile_n}]",
                        c.bytes()
                    )
                    .into());
                }
                Ok(c)
            } else if m == 1 {
                let total_bytes = checked_bf16_bytes(1, n_total)?;
                if c.bytes() != total_bytes {
                    return Err(format!(
                        "LBF16 contiguous M=1 output span {} B != expected {total_bytes} B",
                        c.bytes(),
                    )
                    .into());
                }
                let off_bytes = u64::from(tile_offset)
                    .checked_mul(2)
                    .ok_or("LBF16 output offset overflow")?;
                Ok(c.subspan(off_bytes, expected_bytes)?)
            } else {
                Err(format!(
                    "LBF16 multi-tile projection ({tile_count} tiles) with M={m} > 1 requires Lbf16Output::PerTile so DAG output spans stay disjoint"
                )
                .into())
            }
        }
        Lbf16Output::PerTile(spans) => {
            if spans.len() != tile_count {
                return Err(format!(
                    "LBF16 PerTile output count {} != tile count {tile_count}",
                    spans.len()
                )
                .into());
            }
            let sp = spans[tile_idx];
            if sp.bytes() != expected_bytes {
                return Err(format!(
                    "LBF16 PerTile[{tile_idx}] span {} B != expected {expected_bytes} B",
                    sp.bytes()
                )
                .into());
            }
            Ok(sp)
        }
    }
}

/// Build the checked `BLayout::Kn` MME GEMM descriptor for one decompressed tile
/// (`C[M, tile_n] = A[M, K] x B[K, tile_n]`), supporting SRAM B natively for `K <= 8192`.
pub fn build_kn_gemm(
    m: u32,
    k: u32,
    tile_n: u32,
    a: Span,
    b_tile: Span,
    c_tile: Span,
) -> Result<Gemm> {
    Ok(Gemm::bf16(
        m,
        k,
        tile_n,
        bf(a, k),
        bf(b_tile, tile_n),
        bf(c_tile, tile_n),
    )
    .map_err(|e| format!("LBF16 KN Gemm::bf16({m}, {k}, {tile_n}): {e}"))?)
}

/// Build the checked `BLayout::Nk` MME GEMM descriptor for one decompressed tile
/// (`C[M, tile_n] = A[M, K] x B[tile_n, K]^T`).
///
/// Uses `Gemm::bf16_nk` (SRAM-native) when `K <= 1024` and `tile_n` matches the short-K NK
/// widths, `Gemm::bf16_long_nk` (SRAM-native on `G2CFirm-SDK >= 75b9dea8` for all `M in 1..=256`
/// and `K <= 32768`, applying `with_repeated_nk(32768)` whenever `tile_n >= 2048`), or
/// `Gemm::bf16_panel_nk` for taller HBM panels (`M in {512, 768, 1024}`, or `M == 256` in HBM).
pub fn build_nk_gemm(
    m: u32,
    k: u32,
    tile_n: u32,
    a: Span,
    b_tile: Span,
    c_tile: Span,
) -> Result<Gemm> {
    let short_ok = k <= 1024
        && k.is_multiple_of(128)
        && (matches!(tile_n, 128 | 256) || (tile_n <= 4096 && tile_n.is_multiple_of(512)));
    if short_ok {
        return Ok(
            Gemm::bf16_nk(m, k, tile_n, bf(a, k), bf(b_tile, k), bf(c_tile, tile_n))
                .map_err(|e| format!("LBF16 NK Gemm::bf16_nk({m}, {k}, {tile_n}): {e}"))?,
        );
    }

    // `bf16_long_nk` accepts BF16 SRAM B natively for M in 1..=256 (including M=256 prefill
    // chunks!), while `bf16_panel_nk` requires HBM B (used for M in {512, 768, 1024} or
    // HBM-staged M=256 panels).
    let use_panel =
        (m == 256 && !is_sram_span(b_tile)) || matches!(m, 512 | 768 | 1024);
    let res = if use_panel {
        Gemm::bf16_panel_nk(m, k, tile_n, bf(a, k), bf(b_tile, k), bf(c_tile, tile_n)).map(|g| {
            let h = if m.is_multiple_of(512) { 512 } else { 256 };
            g.with_panel_walk(h, tile_n.next_multiple_of(512).min(32768), false)
                .unwrap_or(g)
        })
    } else {
        Gemm::bf16_long_nk(m, k, tile_n, bf(a, k), bf(b_tile, k), bf(c_tile, tile_n))
            .map(|g| g.with_repeated_nk(32768).unwrap_or(g))
    };

    match res {
        Ok(g) => Ok(g),
        Err(LayoutError::Matrix(MmeError::Address)) if is_sram_span(b_tile) => Err(format!(
            "LBF16 NK GEMM ({m}x{k}x{tile_n}) with SRAM B rejected: bf16_panel_nk (M > 256) \
             requires HBM B on G2CFirm-SDK 75b9dea8 (split prefill to M <= 256 for SRAM-native \
             bf16_long_nk, use KN for K <= 8192, or use explicit HBM banks)"
        )
        .into()),
        Err(e) => Err(format!("LBF16 NK GEMM ({m}x{k}x{tile_n}): {e}").into()),
    }
}

/// Emit overlapped `TPC(lbf16_4e_asm_pf -> bank[slot]) || MME(bank[prev_slot])` nodes for a
/// `TileLayout::Kn` matrix (`C[M, N] = A[M, K] x B[K, N]`), SRAM-native for `K <= 8192`.
///
/// # DAG edges emitted
/// - `TPC(step)` waits only for the previous MME that read `bank[slot]` (WAR reuse edge), so
///   tile 0's decompression can overlap with upstream activation kernels and tile `i` overlaps
///   with tile `i - 1`'s MME execution.
/// - `MME(step)` waits for `TPC(step)` plus any caller-supplied `after_a` edges.
#[allow(clippy::too_many_arguments)]
pub fn append_streamed_kn_projection(
    nodes: &mut Vec<Node>,
    launcher: &Lbf16Binder<'_, '_>,
    sram: &Lbf16SramPlan,
    tracker: &mut Lbf16BankTracker,
    m: u32,
    a: Span,
    matrix: &Lbf16UploadedMatrix,
    output: Lbf16Output<'_>,
    after_a: &[usize],
) -> Result<StreamedProjection> {
    if matrix.layout() != TileLayout::Kn {
        return Err("append_streamed_kn_projection requires a TileLayout::Kn matrix".into());
    }
    let [result] = append_streamed_group(
        nodes,
        launcher,
        sram,
        tracker,
        &[Lbf16Projection {
            m,
            a,
            matrix,
            output,
            after_a,
        }],
    )?;
    Ok(result)
}

/// Emit overlapped `TPC(lbf16_4e_asm_pf -> bank[slot]) || MME(bank[prev_slot])` nodes for a
/// `TileLayout::Nk` matrix (`C[M, N] = A[M, K] x B[N, K]^T`, checkpoint native order).
#[allow(clippy::too_many_arguments)]
pub fn append_streamed_nk_projection(
    nodes: &mut Vec<Node>,
    launcher: &Lbf16Binder<'_, '_>,
    sram: &Lbf16SramPlan,
    tracker: &mut Lbf16BankTracker,
    m: u32,
    a: Span,
    matrix: &Lbf16UploadedMatrix,
    output: Lbf16Output<'_>,
    after_a: &[usize],
) -> Result<StreamedProjection> {
    if matrix.layout() != TileLayout::Nk {
        return Err("append_streamed_nk_projection requires a TileLayout::Nk matrix".into());
    }
    let [result] = append_streamed_group(
        nodes,
        launcher,
        sram,
        tracker,
        &[Lbf16Projection {
            m,
            a,
            matrix,
            output,
            after_a,
        }],
    )?;
    Ok(result)
}

/// Emit one DAG for independent projections, preserving the caller's result and tile indices.
/// Sorting across the group allows tails from different matrices to share the same two banks.
/// Start a new group for any projection that consumes a preceding projection's output.
/// As with the single-product calls, submit with `Dag::with_tiled_reuse` for view validation.
pub fn append_streamed_group<const N: usize>(
    nodes: &mut Vec<Node>,
    launcher: &Lbf16Binder<'_, '_>,
    sram: &Lbf16SramPlan,
    tracker: &mut Lbf16BankTracker,
    projections: &[Lbf16Projection<'_>; N],
) -> Result<[StreamedProjection; N]> {
    append_streamed_impl(nodes, sram, tracker, projections, launcher.tile_launcher())
}

// TODO(rusty-bends-overhaul): emit every tile exactly once, with non-shrinking writes after
// each bank's last reader, and leave the graph and bank tracker unchanged on failure.
fn append_streamed_impl<const N: usize>(
    nodes: &mut Vec<Node>,
    sram: &Lbf16SramPlan,
    tracker: &mut Lbf16BankTracker,
    projections: &[Lbf16Projection<'_>; N],
    mut emit_tpc: impl FnMut(&Lbf16TileSpans, Span) -> Result<Operation>,
) -> Result<[StreamedProjection; N]> {
    let mut results: [StreamedProjection; N] =
        std::array::from_fn(|_| StreamedProjection::default());
    let mut order = Vec::new();
    for (idx, product) in projections.iter().enumerate() {
        let (k, _) = product.dimensions();
        let tiles = product.matrix.tiles();
        if product.m == 0 || tiles.is_empty() {
            return Err("LBF16 streamed projection requires M >= 1 and at least one tile".into());
        }
        let input_rows = if matches!(product.output, Lbf16Output::TransposedPanel(_)) {
            if product.matrix.layout() != TileLayout::Nk {
                return Err("LBF16 transposed panels require NK weights".into());
            }
            panel_pitch(product.m)?
        } else {
            product.m
        };
        if product.a.bytes() != checked_bf16_bytes(input_rows, k)? {
            return Err(format!(
                "LBF16 projection {idx} has wrong activation size for [{input_rows}, {k}]"
            )
            .into());
        }
        if product.after_a.iter().any(|&dep| dep >= nodes.len()) {
            return Err(format!(
                "LBF16 projection {idx} requires activation producers before this group"
            )
            .into());
        }
        preflight_output(product.output, tiles.len())?;
        order.extend((0..tiles.len()).map(|tile| (idx, tile)));
        let result = &mut results[idx];
        result.tpc_nodes.reserve(tiles.len());
        result.mme_nodes.reserve(tiles.len());
        result.execution_order.reserve(tiles.len());
    }
    // Stable order keeps equally sized tiles in projection order. A rewrite must contain
    // all preceding views on its bank, including views of other matrices.
    order.sort_by_key(|&(i, t)| projections[i].matrix.tiles()[t].decompressed_bytes());
    let base_id = nodes.len();
    let mut staged_nodes = Vec::with_capacity(order.len() * 2);
    let mut next_tracker = *tracker;

    for (idx, tile_idx) in order {
        let Lbf16Projection {
            m,
            a,
            matrix,
            output,
            after_a,
        } = projections[idx];
        let (k, n_total) = projections[idx].dimensions();
        let tile_count = matrix.tiles().len();
        let tile = &matrix.tiles()[tile_idx];
        let result = &mut results[idx];
        let tile_bytes = tile.decompressed_bytes();
        if tile_bytes > sram.bank_bytes() {
            return Err(format!(
                "LBF16 tile {tile_idx} decompressed size {tile_bytes} B exceeds bank capacity {} B",
                sram.bank_bytes()
            )
            .into());
        }
        let slot = next_tracker.next_slot;
        next_tracker.next_slot ^= 1;

        if tile_bytes < next_tracker.high_water_bytes[slot] {
            return Err(format!(
                "LBF16 tile {tile_idx} ({tile_bytes} B) cannot shrink reused bank {slot} \
                 below prior write ({} B) inside the same DAG (g2cf-exec with_tiled_reuse \
                 requires non-decreasing bank spans); match tile sizes across projections \
                 or emit this projection in a new drained DAG",
                next_tracker.high_water_bytes[slot]
            )
            .into());
        }

        let bank_out = sram.banks()[slot].subspan(0, tile_bytes)?;
        let tile_n = match matrix.layout() {
            TileLayout::Nk => tile.tile_rows,
            TileLayout::Kn => tile.tile_cols,
        };
        let c_tile = resolve_c_tile(
            output,
            m,
            n_total,
            tile_idx,
            tile_count,
            tile.tile_offset,
            tile_n,
        )?;

        let tpc_op = emit_tpc(tile, bank_out)?;
        let tpc_id = base_id + staged_nodes.len();
        let tpc_after: Vec<usize> = next_tracker.last_reader[slot].into_iter().collect();
        staged_nodes.push(Node {
            op: tpc_op,
            after: tpc_after,
        });
        result.tpc_nodes.push(tpc_id);
        result.execution_order.push(tile_idx);

        let gemm = match matrix.layout() {
            TileLayout::Kn => build_kn_gemm(m, k, tile_n, a, bank_out, c_tile)?,
            TileLayout::Nk if matches!(output, Lbf16Output::TransposedPanel(_)) => {
                // No partial sums. The bank is operand A and its last reader still owns
                // the reuse edge. The padded activations and the result stay in HBM.
                let pitch = panel_pitch(m)?;
                let height = if tile_n.is_multiple_of(512) { 512 } else { 256 };
                Gemm::bf16_panel_nk(
                    tile_n,
                    k,
                    pitch,
                    bf(bank_out, k),
                    bf(a, k),
                    bf(c_tile, pitch),
                )?
                .with_panel_walk(height, 512, false)
                .ok_or("LBF16 unsupported transposed panel walk")?
            }
            TileLayout::Nk => build_nk_gemm(m, k, tile_n, a, bank_out, c_tile)?,
        };
        let mme_id = base_id + staged_nodes.len();
        let mut mme_after = Vec::with_capacity(1 + after_a.len());
        mme_after.push(tpc_id);
        for &dep in after_a {
            if !mme_after.contains(&dep) {
                mme_after.push(dep);
            }
        }
        staged_nodes.push(Node {
            op: Operation::Gemm(gemm),
            after: mme_after,
        });
        result.mme_nodes.push(mme_id);

        next_tracker.last_reader[slot] = Some(mme_id);
        next_tracker.high_water_bytes[slot] = tile_bytes;
    }

    // Commit transactionally only after all tiles succeed.
    nodes.extend(staged_nodes);
    *tracker = next_tracker;

    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::lbf16::codec::{
        choose_tile_rows, encode_tiled_4e_bf16, encode_tiled_kn_from_nk_4e_bf16,
    };
    use g2cf_exec::arena::SRAM_BYTES;
    use g2cf_exec::packets::dag::{Dag, EdmaTransfer};
    use g2cf_exec::tpc::Element;

    #[test]
    fn transposed_panel_subspans_use_physical_pitch() {
        assert!(panel_pitch(0).is_err());
        assert!(panel_pitch(u32::MAX).is_err());
        assert_eq!(panel_pitch(128).unwrap(), 128);
        assert_eq!(panel_pitch(129).unwrap(), 256);
        let out = Arena::hbm(0x1001_6000_8000_0000, 1024 * 128 * 2)
            .unwrap()
            .backing();
        let layout = Lbf16Output::TransposedPanel(out);
        let left = resolve_c_tile(layout, 1, 1024, 0, 2, 0, 512).unwrap();
        let right = resolve_c_tile(layout, 16, 1024, 1, 2, 512, 512).unwrap();
        assert!(!left.overlaps(right));
        assert_eq!(left.bytes() + right.bytes(), out.bytes());
        assert_eq!(right.address(), out.address() + left.bytes());
        assert!(resolve_c_tile(layout, 129, 1024, 0, 2, 0, 512).is_err());
        assert!(resolve_c_tile(layout, 16, 1024, 1, 2, 768, 512).is_err());
    }

    #[test]
    fn prefetches_on_first_launch_and_worker_growth() {
        assert_eq!(tile_cache(0, 1), Cache::Prefetch);
        assert_eq!(tile_cache(1, 24), Cache::Prefetch);
        assert_eq!(tile_cache(24, 24), Cache::Resident);
        assert_eq!(tile_cache(24, 1), Cache::Resident);
    }

    #[test]
    fn sram_plan_enforces_24mib_cap_alignment_and_disjointness() {
        let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
        let plan = Lbf16SramPlan::from_sram_span(sram, MAX_SRAM_BANK_BYTES).unwrap();
        assert!(plan.is_sram());
        assert_eq!(plan.bank_bytes(), MAX_SRAM_BANK_BYTES);
        assert_eq!(plan.banks()[0].address(), SRAM_BASE_ADDR);
        assert_eq!(
            plan.banks()[1].address(),
            SRAM_BASE_ADDR + MAX_SRAM_BANK_BYTES
        );
        assert!(!plan.banks()[0].overlaps(plan.banks()[1]));

        // Reject > 24 MiB per bank or insufficient SRAM span.
        assert!(Lbf16SramPlan::from_sram_span(sram, MAX_SRAM_BANK_BYTES + 128).is_err());
        let small = sram.subspan(0, 16 << 20).unwrap();
        assert!(Lbf16SramPlan::from_sram_span(small, 12 << 20).is_err());
        assert!(Lbf16SramPlan::from_banks([plan.banks()[0], plan.banks()[0]]).is_err());
    }

    #[test]
    fn hbm_reservation_conserves_exact_aligned_bytes() {
        let w = vec![0x3F80u16; 512 * 6656];
        let tiled_kn = encode_tiled_kn_from_nk_4e_bf16(&w, 512, 6656, 256).unwrap();
        let tiled_nk = encode_tiled_4e_bf16(&w, 512, 6656, 256).unwrap();
        let req_kn = Lbf16MatrixSpans::required_hbm_bytes(&tiled_kn);
        let req_nk = Lbf16MatrixSpans::required_hbm_bytes(&tiled_nk);

        let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 64 << 20).unwrap();
        let before = hbm.remaining();
        let spans_kn = Lbf16MatrixSpans::reserve(&mut hbm, &tiled_kn).unwrap();
        let consumed1 = before - hbm.remaining();
        assert_eq!(spans_kn.hbm_bytes, req_kn);
        assert!(consumed1 <= req_kn);
        assert_eq!(consumed1.next_multiple_of(CACHE_LINE), req_kn);

        // Reserving a second matrix immediately after aligns the tail of the first, proving
        // exact additive HBM accounting across consecutive matrices.
        let spans_nk = Lbf16MatrixSpans::reserve(&mut hbm, &tiled_nk).unwrap();
        let consumed_both = before - hbm.remaining();
        assert_eq!(spans_nk.hbm_bytes, req_nk);
        assert_eq!(consumed_both.next_multiple_of(CACHE_LINE), req_kn + req_nk);

        // Subspan carving matches reservation accounting byte for byte.
        let slab = hbm.persistent(req_kn, CACHE_LINE).unwrap();
        let (carved, end) = Lbf16MatrixSpans::subspan_from(slab, 0, &tiled_kn).unwrap();
        assert_eq!(carved.hbm_bytes, req_kn);
        assert_eq!(end, req_kn);
    }

    #[test]
    fn kn_sram_gemm_and_nk_hbm_or_short_sram_gemm_plan_cleanly() {
        let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 256 << 20).unwrap();
        let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
        let sram_plan = Lbf16SramPlan::from_sram_span(sram, MAX_SRAM_BANK_BYTES).unwrap();

        // Muse Glimmer KN shapes with SRAM B (K <= 8192) succeed natively on pinned b5dbe941!
        for (m, k, tile_n) in [
            (1, 6656, 512),   // kv_proj
            (1, 6656, 1024),  // q_proj / gate_proj tile (13 MiB)
            (1, 4096, 1664),  // o_proj tile (13 MiB)
            (1, 6656, 1664),  // mlp.gate/up tile (21.125 MiB)
            (16, 6656, 1536), // DFlash2 block verify tile (19.5 MiB)
        ] {
            let a = hbm
                .persistent(u64::from(m) * u64::from(k) * 2, CACHE_LINE)
                .unwrap();
            let c = hbm
                .persistent(u64::from(m) * u64::from(tile_n) * 2, CACHE_LINE)
                .unwrap();
            let b = sram_plan.banks()[0]
                .subspan(0, u64::from(k) * u64::from(tile_n) * 2)
                .unwrap();
            let g = build_kn_gemm(m, k, tile_n, a, b, c)
                .unwrap_or_else(|e| panic!("KN {m}x{k}x{tile_n}: {e}"));
            assert_eq!(g.dimensions(), [m, k, tile_n]);
        }

        // Short-K NK (K <= 1024) succeeds with SRAM B natively on pinned b5dbe941.
        let a_s = hbm.persistent(16 * 1024 * 2, CACHE_LINE).unwrap();
        let c_s = hbm.persistent(16 * 512 * 2, CACHE_LINE).unwrap();
        let b_s = sram_plan.banks()[0].subspan(0, 512 * 1024 * 2).unwrap();
        assert!(build_nk_gemm(16, 1024, 512, a_s, b_s, c_s).is_ok());

        // Long-K NK (Muse Glimmer mlp.down_proj K=19968, tile_n=512 = 19.5 MiB):
        // - Succeeds natively with BOTH HBM and SRAM B on G2CFirm-SDK 75b9dea8 (M = 1..=256)!
        let a_dn = hbm.persistent(16 * 19968 * 2, CACHE_LINE).unwrap();
        let c_dn = hbm.persistent(16 * 512 * 2, CACHE_LINE).unwrap();
        let b_dn_hbm = hbm.persistent(512 * 19968 * 2, CACHE_LINE).unwrap();
        let g_dn = build_nk_gemm(16, 19968, 512, a_dn, b_dn_hbm, c_dn).unwrap();
        assert_eq!(g_dn.dimensions(), [16, 19968, 512]);

        let b_dn_sram = sram_plan.banks()[0].subspan(0, 512 * 19968 * 2).unwrap();
        let g_dn_sram = build_nk_gemm(16, 19968, 512, a_dn, b_dn_sram, c_dn).unwrap();
        assert_eq!(g_dn_sram.dimensions(), [16, 19968, 512]);

        // Prefill M=256 chunk also succeeds natively with SRAM B via bf16_long_nk!
        let a_256 = hbm.persistent(256 * 19968 * 2, CACHE_LINE).unwrap();
        let c_256 = hbm.persistent(256 * 512 * 2, CACHE_LINE).unwrap();
        let g_256_sram = build_nk_gemm(256, 19968, 512, a_256, b_dn_sram, c_256).unwrap();
        assert_eq!(g_256_sram.dimensions(), [256, 19968, 512]);

        // M=512 panel with SRAM B still fails closed with explicit guidance.
        let a_512 = hbm.persistent(512 * 19968 * 2, CACHE_LINE).unwrap();
        let c_512 = hbm.persistent(512 * 512 * 2, CACHE_LINE).unwrap();
        let err = build_nk_gemm(512, 19968, 512, a_512, b_dn_sram, c_512)
            .unwrap_err()
            .to_string();
        assert!(err.contains("bf16_panel_nk"), "unexpected error: {err}");
    }

    #[test]
    fn overlapped_ping_pong_dag_handles_equal_and_uneven_tails_through_with_tiled_reuse() {
        // Test 3 tiles with an uneven tail: N = 640, K = 512, tile_n = 256 -> [256, 256, 128].
        // The scheduler must move tile 2 (128 cols) first so bank 0 grows (128 -> 256).
        let w = vec![0x3F80u16; 640 * 512];
        let tiled = encode_tiled_kn_from_nk_4e_bf16(&w, 640, 512, 256).unwrap();
        assert_eq!(tiled.tiles.len(), 3);

        let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 64 << 20).unwrap();
        let matrix = Lbf16MatrixSpans::reserve(&mut hbm, &tiled)
            .unwrap()
            .validate_for_offline_test(&tiled)
            .unwrap();
        let a = hbm.persistent(512 * 2, CACHE_LINE).unwrap();
        let c = hbm.persistent(640 * 2, CACHE_LINE).unwrap();
        let dummy_src = hbm.persistent(256 * 512 * 2, CACHE_LINE).unwrap();

        let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
        let sram_plan = Lbf16SramPlan::from_sram_span(sram, MAX_SRAM_BANK_BYTES).unwrap();

        let mut nodes = Vec::new();
        let mut tracker = Lbf16BankTracker::new();
        let [proj] = append_streamed_impl(
            &mut nodes,
            &sram_plan,
            &mut tracker,
            &[Lbf16Projection {
                m: 1,
                a: a,
                matrix: &matrix,
                output: Lbf16Output::Contiguous(c),
                after_a: &[],
            }],
            // Stand-in write of exact bank_out span so Dag::with_tiled_reuse validates the
            // exact bank ping-pong + WAR reuse topology without requiring a compiled ELF on host.
            |_tile, bank_out| {
                let src = dummy_src.subspan(0, bank_out.bytes())?;
                Ok(Operation::Edma(EdmaTransfer::linear(
                    src,
                    bank_out,
                    u32::try_from(bank_out.bytes())?,
                    Element::Bf16,
                )?))
            },
        )
        .unwrap();

        // Tail tile (index 2, 128 cols) ran first on bank 0; tiles 0 and 1 (256 cols) followed.
        assert_eq!(proj.execution_order, vec![2, 0, 1]);
        assert_eq!(proj.tpc_nodes, vec![0, 2, 4]);
        assert_eq!(proj.mme_nodes, vec![1, 3, 5]);
        // Tile 0 (step 1 on bank 1) has zero dependency on step 0's MME -> full overlap!
        assert!(nodes[2].after.is_empty());
        // Tile 1 (step 2 reusing bank 0) waits ONLY for step 0's MME -> overlaps step 1's MME!
        assert_eq!(nodes[4].after, vec![1]);

        // Run g2cf-exec's real DAG verifier (`with_tiled_reuse`)!
        let buffers = [hbm.backing(), sram];
        let checked = Dag::with_tiled_reuse(nodes, &buffers, &sram_plan.reuse_spans())
            .expect("emitted ping-pong DAG must pass g2cf-exec with_tiled_reuse");
        assert_eq!(checked.len(), 6);
    }

    #[test]
    fn independent_projections_order_tails_globally_and_keep_output_indices() {
        let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 16 << 20).unwrap();
        let mut reserve = |n, width| {
            let tiled =
                encode_tiled_kn_from_nk_4e_bf16(&vec![0x3f80; n * 512], n, 512, width).unwrap();
            Lbf16MatrixSpans::reserve(&mut hbm, &tiled)
                .unwrap()
                .validate_for_offline_test(&tiled)
                .unwrap()
        };
        let first = reserve(640, 384);
        let second = reserve(384, 256);
        let a = hbm.persistent(1024, CACHE_LINE).unwrap();
        let c1 = hbm.persistent(640 * 2, CACHE_LINE).unwrap();
        let c2 = hbm.persistent(384 * 2, CACHE_LINE).unwrap();
        let dummy_src = hbm.persistent(384 * 1024, CACHE_LINE).unwrap();
        let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
        let plan = Lbf16SramPlan::from_sram_span(sram, MAX_SRAM_BANK_BYTES).unwrap();
        let mut nodes = vec![];
        let mut tracker = Lbf16BankTracker::new();
        let group = [
            Lbf16Projection {
                m: 1,
                a,
                matrix: &first,
                output: Lbf16Output::Contiguous(c1),
                after_a: &[],
            },
            Lbf16Projection {
                m: 1,
                a,
                matrix: &second,
                output: Lbf16Output::Contiguous(c2),
                after_a: &[],
            },
        ];
        let [p, q] = append_streamed_impl(&mut nodes, &plan, &mut tracker, &group, |_, bank| {
            Ok(Operation::Edma(EdmaTransfer::linear(
                dummy_src.subspan(0, bank.bytes())?,
                bank,
                u32::try_from(bank.bytes())?,
                Element::Bf16,
            )?))
        })
        .unwrap();
        assert_eq!(p.execution_order, [1, 0]);
        assert_eq!(q.execution_order, [1, 0]);
        assert_eq!(p.tpc_nodes, [2, 6]);
        assert_eq!(q.tpc_nodes, [0, 4]);
        assert_eq!(nodes[4].after, [1]);
        assert_eq!(nodes[6].after, [3]);
        let mut bad = group;
        bad[1].after_a = &[8];
        let old = tracker;
        assert!(
            append_streamed_impl(&mut nodes, &plan, &mut tracker, &bad, |_, _| unreachable!())
                .is_err()
        );
        assert_eq!(tracker, old);
        assert_eq!(nodes.len(), 8);
        Dag::with_tiled_reuse(nodes, &[hbm.backing(), sram], &plan.reuse_spans()).unwrap();
    }

    #[test]
    fn multi_projection_bank_tracker_chains_two_projections_in_one_dag() {
        // Two consecutive equal-tile projections sharing the same 2-bank SRAM plan in one DAG
        // (e.g., mlp.gate_proj followed by mlp.up_proj).
        let w = vec![0x3F80u16; 512 * 1024];
        let tiled = encode_tiled_4e_bf16(&w, 512, 1024, 256).unwrap();

        let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 64 << 20).unwrap();
        let m1 = Lbf16MatrixSpans::reserve(&mut hbm, &tiled)
            .unwrap()
            .validate_for_offline_test(&tiled)
            .unwrap();
        let m2 = Lbf16MatrixSpans::reserve(&mut hbm, &tiled)
            .unwrap()
            .validate_for_offline_test(&tiled)
            .unwrap();
        let a = hbm.persistent(1024 * 2, CACHE_LINE).unwrap();
        let c1 = hbm.persistent(512 * 2, CACHE_LINE).unwrap();
        let c2 = hbm.persistent(512 * 2, CACHE_LINE).unwrap();
        let dummy_src = hbm.persistent(256 * 1024 * 2, CACHE_LINE).unwrap();

        let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
        let sram_plan = Lbf16SramPlan::from_sram_span(sram, MAX_SRAM_BANK_BYTES).unwrap();

        let mut nodes = Vec::new();
        let mut tracker = Lbf16BankTracker::new();
        let mut run_one = |mat: &Lbf16UploadedMatrix, c: Span| {
            append_streamed_impl(
                &mut nodes,
                &sram_plan,
                &mut tracker,
                &[Lbf16Projection {
                    m: 1,
                    a: a,
                    matrix: mat,
                    output: Lbf16Output::Contiguous(c),
                    after_a: &[],
                }],
                |_tile, bank_out| {
                    let src = dummy_src.subspan(0, bank_out.bytes())?;
                    Ok(Operation::Edma(EdmaTransfer::linear(
                        src,
                        bank_out,
                        u32::try_from(bank_out.bytes())?,
                        Element::Bf16,
                    )?))
                },
            )
            .unwrap()
        };
        let [p1] = run_one(&m1, c1);
        let [p2] = run_one(&m2, c2);
        assert_eq!(p1.mme_nodes, vec![1, 3]);
        assert_eq!(p2.tpc_nodes, vec![4, 6]);
        // Second projection's tiles wait on first projection's matching banks (WAR edges!).
        assert_eq!(nodes[4].after, vec![1]);
        assert_eq!(nodes[6].after, vec![3]);

        let buffers = [hbm.backing(), sram];
        let checked = Dag::with_tiled_reuse(nodes, &buffers, &sram_plan.reuse_spans())
            .expect("multi-projection NK SRAM DAG must pass with_tiled_reuse");
        assert_eq!(checked.len(), 8);
    }

    #[test]
    fn mixed_size_sequential_projections_transactional_failure_and_csr_trust_boundary() {
        // 1. C2 trust boundary: corrupted CSR offset in Lbf16Tiled MUST be rejected before upload!
        let mut w_esc = vec![0x3F80u16; 256 * 1024];
        for i in 0..16 {
            w_esc[i * 2] = ((100 + i) as u16) << 8; // 16 distinct high bytes in addition to the fill value.
        }
        let mut tiled_small = encode_tiled_4e_bf16(&w_esc, 256, 1024, 128).unwrap();
        let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 128 << 20).unwrap();
        let reserved = Lbf16MatrixSpans::reserve(&mut hbm, &tiled_small).unwrap();
        assert!(reserved.verify_matches_encoded(&tiled_small).is_ok());

        // Tamper CSR offset without changing buffer length (exact C2 attack scenario).
        let mut tampered = tiled_small.clone();
        let last_idx = tampered.tiles[0].encoded.esc_meta.len() - 1;
        tampered.tiles[0].encoded.esc_meta[last_idx] = 17;
        assert!(reserved.verify_matches_encoded(&tampered).is_err());

        // A different valid tile can keep all tensor lengths but shift patches to a
        // different worker. Reusing the original scalar prefixes would race its stores.
        w_esc[..2048].rotate_left(1024);
        let shifted = encode_tiled_4e_bf16(&w_esc, 256, 1024, 128).unwrap();
        assert_eq!(shifted.stats(), tiled_small.stats());
        shifted.validate().unwrap();
        assert!(reserved.verify_matches_encoded(&shifted).is_err());

        // Valid upload-equivalent validation succeeds.
        let uploaded_small = reserved.validate_for_offline_test(&tiled_small).unwrap();
        assert_eq!(uploaded_small.rows(), 256);

        // 2. H1 mixed-size sequential projections in one DAG:
        //    Small (128x1024 = 256 KiB/tile) -> Large (256x1024 = 512 KiB/tile) MUST PASS with_tiled_reuse.
        //    Large -> Small MUST BE REJECTED AND leave nodes & tracker completely unchanged (H2)!
        let w_big = vec![0x3F80u16; 512 * 1024];
        let tiled_big = encode_tiled_4e_bf16(&w_big, 512, 1024, 256).unwrap();
        let uploaded_big = Lbf16MatrixSpans::reserve(&mut hbm, &tiled_big)
            .unwrap()
            .validate_for_offline_test(&tiled_big)
            .unwrap();

        let a = hbm.persistent(1024 * 2, CACHE_LINE).unwrap();
        let c_small = hbm.persistent(256 * 2, CACHE_LINE).unwrap();
        let c_big = hbm.persistent(512 * 2, CACHE_LINE).unwrap();
        let dummy_src = hbm.persistent(256 * 1024 * 2, CACHE_LINE).unwrap();
        let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
        let sram_plan = Lbf16SramPlan::from_sram_span(sram, MAX_SRAM_BANK_BYTES).unwrap();

        let mut nodes = Vec::new();
        let mut tracker = Lbf16BankTracker::new();
        let emit_proj = |nodes: &mut Vec<Node>,
                         tracker: &mut Lbf16BankTracker,
                         mat: &Lbf16UploadedMatrix,
                         c: Span| {
            append_streamed_impl(
                nodes,
                &sram_plan,
                tracker,
                &[Lbf16Projection {
                    m: 1,
                    a: a,
                    matrix: mat,
                    output: Lbf16Output::Contiguous(c),
                    after_a: &[],
                }],
                |_tile, bank_out| {
                    let src = dummy_src.subspan(0, bank_out.bytes())?;
                    Ok(Operation::Edma(EdmaTransfer::linear(
                        src,
                        bank_out,
                        u32::try_from(bank_out.bytes())?,
                        Element::Bf16,
                    )?))
                },
            )
        };

        // Growing sequence succeeds (256 KiB -> 512 KiB).
        emit_proj(&mut nodes, &mut tracker, &uploaded_small, c_small).unwrap();
        emit_proj(&mut nodes, &mut tracker, &uploaded_big, c_big).unwrap();
        let snapshot_len = nodes.len();
        let snapshot_tracker = tracker;

        // Shrinking sequence (512 KiB -> 256 KiB) MUST fail AND mutate neither nodes nor tracker!
        let shrink_err = emit_proj(&mut nodes, &mut tracker, &uploaded_small, c_small)
            .unwrap_err()
            .to_string();
        assert!(
            shrink_err.contains("cannot shrink reused bank"),
            "{shrink_err}"
        );
        assert_eq!(
            nodes.len(),
            snapshot_len,
            "failed append must not push nodes"
        );
        assert_eq!(
            tracker, snapshot_tracker,
            "failed append must not mutate tracker"
        );

        // 3. M3 overlapping PerTile output spans rejected transactionally.
        let c_tile0 = hbm.persistent(16 * 256 * 2, CACHE_LINE).unwrap();
        let bad_out = [c_tile0, c_tile0];
        let a16 = hbm.persistent(16 * 1024 * 2, CACHE_LINE).unwrap();
        let overlap_err = append_streamed_impl(
            &mut nodes,
            &sram_plan,
            &mut tracker,
            &[Lbf16Projection {
                m: 16,
                a: a16,
                matrix: &uploaded_big,
                output: Lbf16Output::PerTile(&bad_out),
                after_a: &[],
            }],
            |_, _| unreachable!("preflight must reject overlapping outputs before emitting"),
        )
        .unwrap_err()
        .to_string();
        assert!(overlap_err.contains("overlap"), "{overlap_err}");
        assert_eq!(nodes.len(), snapshot_len);
        assert_eq!(tracker, snapshot_tracker);

        // 4. H2 failure mid-tile (M=512 panel GEMM with SRAM B rejected after TPC stage)
        //    leaves both nodes and tracker completely unchanged.
        let w_dn = vec![0x3F80u16; 512 * 19968];
        let tiled_dn = encode_tiled_4e_bf16(&w_dn, 512, 19968, 512).unwrap();
        let uploaded_dn = Lbf16MatrixSpans::reserve(&mut hbm, &tiled_dn)
            .unwrap()
            .validate_for_offline_test(&tiled_dn)
            .unwrap();
        let a_dn = hbm.persistent(512 * 19968 * 2, CACHE_LINE).unwrap();
        let c_dn = hbm.persistent(512 * 512 * 2, CACHE_LINE).unwrap();
        let dummy_dn = hbm.persistent(512 * 19968 * 2, CACHE_LINE).unwrap();
        assert!(append_streamed_impl(
            &mut nodes,
            &sram_plan,
            &mut tracker,
            &[Lbf16Projection {
                m: 512,
                a: a_dn,
                matrix: &uploaded_dn,
                output: Lbf16Output::Contiguous(c_dn),
                after_a: &[]
            }],
            |_tile, bank_out| {
                let src = dummy_dn.subspan(0, bank_out.bytes())?;
                Ok(Operation::Edma(EdmaTransfer::linear(
                    src,
                    bank_out,
                    u32::try_from(bank_out.bytes())?,
                    Element::Bf16,
                )?))
            },
        )
        .is_err());
        assert_eq!(
            nodes.len(),
            snapshot_len,
            "GEMM failure must roll back TPC node"
        );
        assert_eq!(
            tracker, snapshot_tracker,
            "GEMM failure must roll back tracker"
        );

        // Real g2cf-exec verifier confirms the committed growing DAG is 100% valid!
        let buffers = [hbm.backing(), sram];
        let checked = Dag::with_tiled_reuse(nodes, &buffers, &sram_plan.reuse_spans())
            .expect("growing mixed-size DAG must pass with_tiled_reuse");
        assert_eq!(checked.len(), snapshot_len);

        // Silence unused mut warning if tiled_small wasn't mutated directly.
        let _ = &mut tiled_small;
    }

    /// End-to-end host test authenticating the real `lbf16_4e_asm_pf_gaudi2.o` ELF from
    /// `GAUDIUM_KERNELS`, binding real TPC `Launch` nodes + SRAM-native `Gemm::bf16` nodes
    /// for a Muse Glimmer `q_proj` `[4096, 6656]` (4 x 13 MiB SRAM tiles), and verifying the
    /// complete overlapped `TPC || MME` DAG through `g2cf_exec::packets::dag::Dag::with_tiled_reuse`.
    /// Run via `.agents/tools/g2r test lbf16-glimmer --lib lbf16 -- --ignored`.
    #[test]
    #[ignore]
    fn authenticated_elf_overlapped_kn_dag_passes_g2cf_exec_verifier() {
        use crate::engine::lbf16::kernel::{authenticate_lbf16_4e, load_lbf16_4e_elf};
        use g2cf_exec::tpc::KERNEL_BYTES;
        use std::path::Path;

        let kdir = std::env::var_os("GAUDIUM_KERNELS")
            .expect("GAUDIUM_KERNELS must point to the built kernel directory");
        let elf = load_lbf16_4e_elf(Path::new(&kdir)).unwrap();
        let auth = authenticate_lbf16_4e(&elf).unwrap();

        let (n, k) = (4096usize, 6656usize);
        let tile_n = choose_tile_rows(n, k, LBF16_DEFAULT_TILE_BYTES, 128).unwrap();
        assert_eq!(tile_n, 1792);
        let w = vec![0x3F80u16; n * k];
        let tiled = encode_tiled_kn_from_nk_4e_bf16(&w, n, k, tile_n).unwrap();

        let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 128 << 20).unwrap();
        let code = hbm.persistent(KERNEL_BYTES, KERNEL_BYTES).unwrap();
        let matrix = Lbf16MatrixSpans::reserve(&mut hbm, &tiled)
            .unwrap()
            .validate_for_offline_test(&tiled)
            .unwrap();
        let a = hbm.persistent((k * 2) as u64, CACHE_LINE).unwrap();
        let c = hbm.persistent((n * 2) as u64, CACHE_LINE).unwrap();

        let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
        let sram_plan = Lbf16SramPlan::from_sram_span(sram, MAX_SRAM_BANK_BYTES).unwrap();
        let owned = [hbm.backing(), sram];

        let launcher = Lbf16Binder::offline(&owned, code, &auth);
        let mut nodes = Vec::new();
        let mut tracker = Lbf16BankTracker::new();
        let proj = append_streamed_kn_projection(
            &mut nodes,
            &launcher,
            &sram_plan,
            &mut tracker,
            1,
            a,
            &matrix,
            Lbf16Output::Contiguous(c),
            &[],
        )
        .unwrap();

        assert_eq!(proj.tpc_nodes.len(), 3);
        assert_eq!(proj.mme_nodes.len(), 3);
        let checked = Dag::with_tiled_reuse(nodes, &owned, &sram_plan.reuse_spans())
            .expect("authenticated TPC + SRAM-B MME DAG must pass Dag::with_tiled_reuse");
        assert_eq!(checked.len(), 6);

        // Also exercise append_streamed_nk_projection with the real authenticated ELF on
        // Muse Glimmer mlp.down_proj shape slice ([1024, 19968] -> 2 x 512-row HBM ping-pong
        // banks, proving NK long-K streaming passes Dag::with_tiled_reuse end-to-end).
        let (dn_n, dn_k) = (1024usize, 19968usize);
        let dn_w = vec![0x3F80u16; dn_n * dn_k];
        let dn_tiled = encode_tiled_4e_bf16(&dn_w, dn_n, dn_k, 512).unwrap();
        let mut hbm2 = Arena::hbm(0x1001_6000_9000_0000, 256 << 20).unwrap();
        let code2 = hbm2.persistent(KERNEL_BYTES, KERNEL_BYTES).unwrap();
        let dn_mat = Lbf16MatrixSpans::reserve(&mut hbm2, &dn_tiled)
            .unwrap()
            .validate_for_offline_test(&dn_tiled)
            .unwrap();
        let dn_a = hbm2.persistent((dn_k * 2) as u64, CACHE_LINE).unwrap();
        let dn_c = hbm2.persistent((dn_n * 2) as u64, CACHE_LINE).unwrap();
        let b0 = hbm2.persistent(MAX_SRAM_BANK_BYTES, CACHE_LINE).unwrap();
        let b1 = hbm2.persistent(MAX_SRAM_BANK_BYTES, CACHE_LINE).unwrap();
        let hbm_plan = Lbf16SramPlan::from_banks([b0, b1]).unwrap();
        let owned2 = [hbm2.backing()];
        let launcher2 = Lbf16Binder::offline(&owned2, code2, &auth);
        let mut nodes2 = Vec::new();
        let mut tracker2 = Lbf16BankTracker::new();
        let proj2 = append_streamed_nk_projection(
            &mut nodes2,
            &launcher2,
            &hbm_plan,
            &mut tracker2,
            1,
            dn_a,
            &dn_mat,
            Lbf16Output::Contiguous(dn_c),
            &[],
        )
        .unwrap();
        assert_eq!(proj2.tpc_nodes.len(), 2);
        assert_eq!(proj2.mme_nodes.len(), 2);
        let checked2 = Dag::with_tiled_reuse(nodes2, &owned2, &hbm_plan.reuse_spans())
            .expect("authenticated TPC + NK long-K MME DAG must pass Dag::with_tiled_reuse");
        assert_eq!(checked2.len(), 4);

        // Same compressed weights, different explicit activation and output layouts.
        let padded = hbm2
            .persistent((dn_k * 128 * 2) as u64, CACHE_LINE)
            .unwrap();
        let panel = hbm2
            .persistent((dn_n * 128 * 2) as u64, CACHE_LINE)
            .unwrap();
        let owned3 = [hbm2.backing(), sram];
        let binder = Lbf16Binder::offline(&owned3, code2, &auth);
        let mut nodes = Vec::new();
        let mut tracker = Lbf16BankTracker::new();
        for (a, c) in [(dn_a, panel), (padded, dn_c)] {
            assert!(append_streamed_nk_projection(
                &mut nodes,
                &binder,
                &sram_plan,
                &mut tracker,
                16,
                a,
                &dn_mat,
                Lbf16Output::TransposedPanel(c),
                &[]
            )
            .is_err());
            assert!(nodes.is_empty());
            assert_eq!(tracker, Lbf16BankTracker::new());
        }
        let result = append_streamed_nk_projection(
            &mut nodes,
            &binder,
            &sram_plan,
            &mut tracker,
            16,
            padded,
            &dn_mat,
            Lbf16Output::TransposedPanel(panel),
            &[],
        )
        .unwrap();
        assert_eq!(result.mme_nodes.len(), 2);
        for &id in &result.mme_nodes {
            let Operation::Gemm(g) = &nodes[id].op else {
                panic!("expected MME panel")
            };
            assert_eq!(g.dimensions(), [512, 19968, 128]);
            assert!(g.is_panel());
            assert_eq!(g.matrix_spans()[1].0, padded.address());
        }
        assert_eq!(
            Dag::with_tiled_reuse(nodes, &owned3, &sram_plan.reuse_spans())
                .unwrap()
                .len(),
            4
        );
    }

    #[test]
    fn slab_reserve_accounts_for_eight_bytes_per_escape_pair_and_refuses_over_budget_tiles() {
        use crate::engine::lbf16::cache::{
            cache_file_path, load_or_encode_checked_tiled, CacheKey,
        };
        use crate::engine::lbf16::codec::{
            check_nk_escape_budget_le_bytes, encode_4e_bf16, encode_tiled_4e_bf16, Lbf16Tile,
            Lbf16Tiled,
        };

        // X1's exact pattern: one 1536 x 6656 MLP tile with 1 rare 17th high byte per 512 weights.
        // That produces 19,968 escape pairs = 159,744 bytes (previously overflowed 79,872 B).
        let (tile_n, k) = (1536usize, 6656usize);
        let elems = tile_n * k;
        let mut tile_words = vec![0u16; elems];
        let mut tile_bytes = vec![0u8; elems * 2];
        for (i, w) in tile_words.iter_mut().enumerate() {
            let hi: u8 = if i % 512 == 0 {
                0x70 // 17th rare high byte
            } else {
                0x38 + (i % 16) as u8 // 16 common high bytes
            };
            let lo: u8 = (i % 251) as u8; // never 255 so literal hi15 does not collide
            let val = u16::from_le_bytes([lo, hi]);
            *w = val;
            tile_bytes[2 * i] = lo;
            tile_bytes[2 * i + 1] = hi;
        }
        let enc = encode_4e_bf16(&tile_words).unwrap();
        assert_eq!(enc.n_esc, 19_968);
        assert_eq!(enc.esc_data.len() * 4, 159_744);
        assert_eq!(tile_max_esc_pairs(elems as u64), 39_936);

        // Zero-alloc preflight matches and accepts X1's pattern.
        check_nk_escape_budget_le_bytes(
            "mlp_tile",
            &tile_bytes,
            tile_n,
            k,
            tile_n,
            tile_max_esc_pairs,
        )
        .unwrap();

        // Repeat that single tile across all 13 tiles of a full 19968 x 6656 MLP matrix:
        // check_tiled_fits_slab and subspan_validated must both succeed inside slab_bytes_for_nk.
        let full_n = 13 * tile_n;
        let tiled = Lbf16Tiled {
            rows: full_n as u32,
            cols: k as u32,
            tile_extent: tile_n as u32,
            layout: TileLayout::Nk,
            tiles: (0..13)
                .map(|t| Lbf16Tile {
                    tile_offset: (t * tile_n) as u32,
                    tile_rows: tile_n as u32,
                    tile_cols: k as u32,
                    encoded: enc.clone(),
                })
                .collect(),
        };
        Lbf16MatrixSpans::check_tiled_fits_slab(&tiled, full_n as u32, k as u32, tile_n as u32)
            .unwrap();
        let slab = Lbf16MatrixSpans::slab_bytes_for_nk(full_n as u32, k as u32, tile_n as u32)
            .unwrap();
        let mut hbm = Arena::hbm(0x1001_6000_8000_0000, slab + 4096).unwrap();
        let base = hbm.persistent(slab, CACHE_LINE).unwrap();
        Lbf16MatrixSpans::subspan_validated(base, 0, tiled).unwrap();

        // Exact 1/128 escape-pair boundary on a compact [256, 1024] tile (131,072 pairs,
        // floor 8,192 pairs -> test 8,192 pairs fits and 8,193 pairs is refused before caching).
        let (sn, sk) = (256usize, 1024usize);
        let max_small = tile_max_esc_pairs((sn * sk) as u64) as usize;
        assert_eq!(max_small, 8_192);
        let make_small = |esc_pairs: usize| -> (Vec<u16>, Vec<u8>) {
            let mut w = vec![0u16; sn * sk];
            let mut b = vec![0u8; sn * sk * 2];
            for i in 0..sn * sk {
                let is_esc = (i % 2 == 0) && (i / 2 < esc_pairs);
                let hi: u8 = if is_esc { 0x70 } else { 0x38 + (i % 16) as u8 };
                let lo: u8 = (i % 251) as u8;
                let val = u16::from_le_bytes([lo, hi]);
                w[i] = val;
                b[2 * i] = lo;
                b[2 * i + 1] = hi;
            }
            (w, b)
        };
        let (ok_w, ok_b) = make_small(max_small);
        check_nk_escape_budget_le_bytes("ok", &ok_b, sn, sk, sn, tile_max_esc_pairs).unwrap();
        let ok_tiled = encode_tiled_4e_bf16(&ok_w, sn, sk, sn).unwrap();
        assert_eq!(ok_tiled.tiles[0].encoded.n_esc as usize, max_small);
        Lbf16MatrixSpans::check_tiled_fits_slab(&ok_tiled, sn as u32, sk as u32, sn as u32).unwrap();

        let (bad_w, bad_b) = make_small(max_small + 1);
        assert!(
            check_nk_escape_budget_le_bytes("bad", &bad_b, sn, sk, sn, tile_max_esc_pairs).is_err()
        );
        let bad_tiled = encode_tiled_4e_bf16(&bad_w, sn, sk, sn).unwrap();
        assert_eq!(bad_tiled.tiles[0].encoded.n_esc as usize, max_small + 1);
        assert!(
            Lbf16MatrixSpans::check_tiled_fits_slab(&bad_tiled, sn as u32, sk as u32, sn as u32)
                .is_err()
        );

        // Over-budget tile must be refused BEFORE writing any cache file.
        let tmp = std::env::temp_dir().join(format!(
            "gaudium-lbf16-slab-refuse-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let key = CacheKey {
            checkpoint_fingerprint: [0x5A; 32],
            tensor_name: "bad_tile".into(),
            rows: sn as u32,
            cols: sk as u32,
            tile_extent: sn as u32,
            layout: TileLayout::Nk,
        };
        let path = cache_file_path(&tmp, &key);
        let res = load_or_encode_checked_tiled(
            &path,
            &key,
            || encode_tiled_4e_bf16(&bad_w, sn, sk, sn),
            |t| Lbf16MatrixSpans::check_tiled_fits_slab(t, sn as u32, sk as u32, sn as u32),
        );
        assert!(res.is_err());
        assert!(!path.exists(), "over-budget matrix must not write cache file");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn mapped_subspan_matches_owned_subspan_spans_and_scalars() {
        use crate::engine::lbf16::cache::{
            cache_file_path, load_mapped_tiled, store_tiled, CacheKey,
        };
        use crate::engine::lbf16::codec::encode_tiled_4e_bf16;

        let (n, k, tn) = (256usize, 1024usize, 128usize);
        let w: Vec<u16> = (0..n * k)
            .map(|i| {
                let hi = if i % 97 == 0 {
                    0x7Au8
                } else {
                    0x38 + (i % 15) as u8
                };
                u16::from_le_bytes([(i & 0xFF) as u8, hi])
            })
            .collect();
        let tiled = encode_tiled_4e_bf16(&w, n, k, tn).unwrap();
        let tmp = std::env::temp_dir().join(format!(
            "gaudium-lbf16-mapped-subspan-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let key = CacheKey {
            checkpoint_fingerprint: [0x99; 32],
            tensor_name: "L0_q".into(),
            rows: n as u32,
            cols: k as u32,
            tile_extent: tn as u32,
            layout: TileLayout::Nk,
        };
        let path = cache_file_path(&tmp, &key);
        store_tiled(&path, &key, &tiled).unwrap();
        let mapped = load_mapped_tiled(&path, &key).unwrap().unwrap();
        Lbf16MatrixSpans::check_mapped_fits_slab(&mapped, n as u32, k as u32, tn as u32).unwrap();

        let slab = Lbf16MatrixSpans::slab_bytes_for_nk(n as u32, k as u32, tn as u32).unwrap();
        let mut hbm = Arena::hbm(0x1001_6000_8000_0000, slab + 4096).unwrap();
        let base = hbm.persistent(slab, CACHE_LINE).unwrap();
        let (owned_v, owned_end) = Lbf16MatrixSpans::subspan_validated(base, 0, tiled).unwrap();
        let (mapped_v, mapped_end) =
            Lbf16MatrixSpans::subspan_validated_mapped(base, 0, mapped).unwrap();
        assert_eq!(owned_end, mapped_end);
        assert_eq!(owned_v.spans, mapped_v.spans);
        assert_eq!(owned_v.esc_pairs(), mapped_v.esc_pairs());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

#[cfg(test)]
impl Lbf16UploadedMatrix {
    /// Descriptor-only fixture for binding full checkpoint shapes without allocating gigabytes.
    pub(crate) fn zero_escape_fixture(base: Span, rows: u32, cols: u32, width: u32) -> Self {
        let mut pos = 0;
        let mut take = |bytes| {
            let s = base.subspan(pos, bytes).unwrap();
            pos += bytes.next_multiple_of(LBF16_CACHE_LINE);
            s
        };
        let tiles = (0..rows)
            .step_by(width as usize)
            .map(|tile_offset| {
                let width = width.min(rows - tile_offset);
                let count = u64::from(width) * u64::from(cols);
                let lbf16_rows = u32::try_from(count / ROW_ELEMS as u64).unwrap();
                Lbf16TileSpans {
                    tile_offset,
                    tile_rows: width,
                    tile_cols: cols,
                    lbf16_rows,
                    n_esc: 0,
                    esc_slots: 1,
                    e4: take(count / 2),
                    low: take(count),
                    lut: take(256),
                    scalars: launch_scalars(lbf16_rows / 2, &[0; 25]),
                    esc_data: take(8),
                }
            })
            .collect();
        Self(Lbf16MatrixSpans {
            rows,
            cols,
            layout: TileLayout::Nk,
            tiles,
            hbm_bytes: pos,
        })
    }
}

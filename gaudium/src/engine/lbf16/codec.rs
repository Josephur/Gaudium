//! Pure-Rust bit-exact `LBF16-4E` v7 encoder, reference decoder, and SRAM tile slicer.
//!
//! Zero external dependencies. Matches the Gaudi 2 `lbf16_4e_asm_pf` TPC kernel ABI bit for bit.

use std::cmp::Reverse;

use super::{
    Lbf16Stats, GRID_ELEMS, LBF16_CACHE_LINE, LBF16_ESCAPE_INDEX, LBF16_LITERAL_CODES,
    LBF16_LUT_BYTES, LBF16_MAX_ROWS, LBF16_WORKERS, ROWS_PER_GRID, ROW_ELEMS,
};

/// Stored 2D orientation of each tile inside an [`Lbf16Tiled`] matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileLayout {
    /// Checkpoint row-major `[N, K]` sliced along axis 0 (`N`) into `[tile_n, K]` tiles.
    Nk,
    /// Transposed `[K, N]` sliced along axis 1 (`N`) into contiguous `[K, tile_n]` tiles
    /// for MME `BLayout::Kn` (`Gemm::bf16`).
    Kn,
}

impl TileLayout {
    pub const fn to_tag(self) -> u32 {
        match self {
            Self::Nk => 0,
            Self::Kn => 1,
        }
    }

    pub const fn from_tag(tag: u32) -> Option<Self> {
        match tag {
            0 => Some(Self::Nk),
            1 => Some(Self::Kn),
            _ => None,
        }
    }

    pub const fn suffix(self) -> &'static str {
        match self {
            Self::Nk => "nk",
            Self::Kn => "kn",
        }
    }
}

/// One encoded `LBF16-4E` v7 block representing `rows * 512` BF16 elements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lbf16Encoded {
    /// Number of 512-element rows (`rows >= 2`, `rows % 2 == 0`, `rows <= LBF16_MAX_ROWS`).
    pub rows: u32,
    /// Packed 4-bit high-byte indices: `[256, rows]` `u8`.
    pub e4: Vec<u8>,
    /// Literal BF16 low bytes in logical channel order, one byte per weight.
    pub low: Vec<u8>,
    /// 16-entry high-byte LUT tiled 16x into `256` bytes.
    pub lut: [u8; LBF16_LUT_BYTES],
    /// Worker w patches pairs in esc_meta[w]..esc_meta[w + 1] after its vector stores.
    pub esc_meta: [u32; LBF16_WORKERS + 1],
    /// Deduplicated 32-bit aligned escape pairs `[2, max(1, n_esc)]` `u32` (`rc`, `val32`).
    pub esc_data: Vec<u32>,
    /// Number of active escape pairs (`esc_meta[LBF16_WORKERS]`).
    pub n_esc: u32,
    /// Number of individual BF16 elements requiring a patch.
    pub n_esc_raw: u64,
}

// A nibble selects a high byte. Adjacent nibbles in the byte feed columns 256 apart.
// TODO(rusty-bends-overhaul): for col below 512 the index is below 256 and the result below 16.
#[inline]
fn e4_nibble(e4_row: &[u8], col: usize) -> u8 {
    let q = col >> 7;
    let i = col & 0x7F;
    let b = e4_row[(i << 1) | (q & 1)];
    if q < 2 {
        b & 0x0F
    } else {
        (b >> 4) & 0x0F
    }
}

impl Lbf16Encoded {
    /// Number of 2-row TPC grid units (`rows / 2`).
    pub const fn grid1(&self) -> u32 {
        self.rows / ROWS_PER_GRID as u32
    }

    /// Physical pair slots allocated in `esc_data` (`max(1, n_esc)`).
    pub const fn esc_slots(&self) -> u32 {
        if self.n_esc == 0 {
            1
        } else {
            self.n_esc
        }
    }

    /// Total number of BF16 elements encoded (`rows * 512`).
    pub const fn weight_count(&self) -> u64 {
        self.rows as u64 * ROW_ELEMS as u64
    }

    /// Uncompressed BF16 byte size (`rows * 512 * 2`).
    pub const fn raw_bytes(&self) -> u64 {
        self.weight_count() * 2
    }

    /// Unpadded byte size of all 4 device buffers (`e4 + low + lut + esc_data`).
    pub fn compressed_bytes(&self) -> u64 {
        self.e4.len() as u64
            + self.low.len() as u64
            + LBF16_LUT_BYTES as u64
            + (self.esc_data.len() as u64) * 4
    }

    /// Exact HBM byte footprint when placing all 4 sub-tensors back-to-back at 128 B alignment.
    // TODO(rusty-bends-overhaul): aligned_hbm_bytes equals the exact Arena consumption of
    // Lbf16TileSpans::reserve and is always >= compressed_bytes.
    pub fn aligned_hbm_bytes(&self) -> u64 {
        let a = |n: u64| {
            n.checked_next_multiple_of(LBF16_CACHE_LINE)
                .unwrap_or(u64::MAX)
        };
        a(self.e4.len() as u64)
            .saturating_add(a(self.low.len() as u64))
            .saturating_add(a(LBF16_LUT_BYTES as u64))
            .saturating_add(a((self.esc_data.len() as u64).saturating_mul(4)))
    }

    /// Summary statistics for this encoded block.
    pub fn stats(&self) -> Lbf16Stats {
        Lbf16Stats {
            raw_bytes: self.raw_bytes(),
            compressed_bytes: self.compressed_bytes(),
            aligned_hbm_bytes: self.aligned_hbm_bytes(),
            weight_count: self.weight_count(),
            escape_pairs: u64::from(self.n_esc),
            escape_raw: self.n_esc_raw,
            tile_count: 1,
        }
    }

    /// Verify all canonical structural, LUT-replication, shape, alignment, and CSR escape
    /// invariants of this block (one CSR pair for each aligned pair containing an escape marker).
    // TODO(rusty-bends-overhaul): valid blocks satisfy exact tensor dimensions, 16x replicated LUT,
    // monotonic CSR offsets in 0..=n_esc, increasing canonical escape coordinates per worker, and
    // one patch per aligned pair containing at least one (15, 255) marker.
    pub fn validate(&self) -> Result<(), String> {
        validate_lbf16_slices(
            self.rows,
            &self.e4,
            &self.low,
            &self.lut,
            &self.esc_meta,
            &self.esc_data,
            self.n_esc,
            self.n_esc_raw,
        )
    }
}

/// Shared canonical structural, LUT-replication, shape, alignment, and CSR escape validator
/// operating over either owned `u32` escape records or little-endian `&[u8]` mapped slices.
pub trait EscDataView {
    fn word_len(&self) -> usize;
    fn word(&self, idx: usize) -> u32;
}

impl EscDataView for [u32] {
    #[inline]
    fn word_len(&self) -> usize {
        self.len()
    }
    #[inline]
    fn word(&self, idx: usize) -> u32 {
        self[idx]
    }
}

impl EscDataView for Vec<u32> {
    #[inline]
    fn word_len(&self) -> usize {
        self.as_slice().word_len()
    }
    #[inline]
    fn word(&self, idx: usize) -> u32 {
        self.as_slice().word(idx)
    }
}

/// Read-only little-endian byte view of `t_esc_data` (`[u32]`) for zero-copy mmap validation.
pub struct EscDataLeBytes<'a>(pub &'a [u8]);

impl EscDataView for EscDataLeBytes<'_> {
    #[inline]
    fn word_len(&self) -> usize {
        self.0.len() / 4
    }
    #[inline]
    fn word(&self, idx: usize) -> u32 {
        let off = idx * 4;
        u32::from_le_bytes([
            self.0[off],
            self.0[off + 1],
            self.0[off + 2],
            self.0[off + 3],
        ])
    }
}

/// Verify all canonical structural, LUT-replication, shape, alignment, and CSR escape invariants
/// over borrowed slices (shared by [`Lbf16Encoded::validate`] and zero-copy mapped cache loads).
// TODO(rusty-bends-overhaul): valid blocks satisfy exact tensor dimensions, 16x replicated LUT,
// monotonic CSR offsets in 0..=n_esc, increasing canonical escape coordinates per worker, and
// one patch per aligned pair containing at least one (15, 255) marker.
#[allow(clippy::too_many_arguments)]
pub fn validate_lbf16_slices<E: EscDataView + ?Sized>(
    rows_u32: u32,
    e4: &[u8],
    low: &[u8],
    lut: &[u8],
    esc_meta: &[u32; LBF16_WORKERS + 1],
    esc_data: &E,
    n_esc_u32: u32,
    n_esc_raw: u64,
) -> Result<(), String> {
    let rows = rows_u32 as usize;
    if rows < ROWS_PER_GRID || rows % ROWS_PER_GRID != 0 || rows > LBF16_MAX_ROWS {
        return Err(format!(
            "invalid LBF16 row count {rows} (must be even in {ROWS_PER_GRID}..={LBF16_MAX_ROWS})"
        ));
    }
    let grid1 = rows / ROWS_PER_GRID;
    let expected_vec_len = rows
        .checked_mul(ROW_ELEMS / 2)
        .ok_or("LBF16 row count overflow")?;
    if e4.len() != expected_vec_len {
        return Err(format!(
            "LBF16 e4 length {} != expected {expected_vec_len}",
            e4.len()
        ));
    }
    if low.len() != rows * ROW_ELEMS {
        return Err(format!(
            "LBF16 low plane length {} != expected {}",
            low.len(),
            rows * ROW_ELEMS
        ));
    }
    if lut.len() != LBF16_LUT_BYTES {
        return Err(format!(
            "LBF16 lut length {} != expected {LBF16_LUT_BYTES}",
            lut.len()
        ));
    }
    // All 16 replicated copies of the 16-entry LUT must agree identically so CPU and
    // 256-byte TPC vector shuffle produce identical high bytes.
    let lut0 = &lut[..16];
    for (copy_idx, chunk) in lut.chunks_exact(16).enumerate().skip(1) {
        if chunk != lut0 {
            return Err(format!("LBF16 lut copy {copy_idx} differs from lut[0..16]"));
        }
    }
    let max_pairs = rows * (ROW_ELEMS / 2);
    let n_esc = n_esc_u32 as usize;
    if n_esc > max_pairs {
        return Err(format!(
            "LBF16 escape pair count {n_esc} exceeds maximum {max_pairs}"
        ));
    }
    let expected_data_len = n_esc.max(1) * 2;
    if esc_data.word_len() != expected_data_len {
        return Err(format!(
            "LBF16 esc_data length {} != expected {expected_data_len}",
            esc_data.word_len()
        ));
    }
    if n_esc == 0 && (esc_data.word(0) != 0 || esc_data.word(1) != 0) {
        return Err(
            "LBF16 zero-escape block must use canonical [0, 0] sentinel esc_data".into(),
        );
    }
    if esc_meta[0] != 0 {
        return Err(format!("LBF16 esc_meta[0] = {} != 0", esc_meta[0]));
    }
    let last = esc_meta[LBF16_WORKERS];
    if last as usize != n_esc {
        return Err(format!(
            "LBF16 esc_meta[{LBF16_WORKERS}] = {last} != n_esc ({n_esc})"
        ));
    }
    let mut counted_raw: u64 = 0;
    // TODO(rusty-bends-overhaul): every patch belongs to the unique worker that stored its row.
    for (owner, range) in esc_meta.windows(2).enumerate() {
        let mut p = range[0] as usize;
        let p_end = range[1] as usize;
        if p > p_end || p_end > n_esc {
            return Err(format!(
                "LBF16 invalid escape range {p}..{p_end} for worker {owner}"
            ));
        }
        for g in (owner..grid1).step_by(LBF16_WORKERS) {
            for sub in 0..ROWS_PER_GRID {
                let r = g * ROWS_PER_GRID + sub;
                let low_row = &low[r * ROW_ELEMS..(r + 1) * ROW_ELEMS];
                let e4_row = &e4[r * 256..(r + 1) * 256];
                // SWAR fast-path: an escape marker requires `low == 0xFF`. Check 8 bytes
                // at a time using `(!w).wrapping_sub(0x01..) & w & 0x80.. != 0`, which is
                // exact for all 2^64 words and skips >96% of 8-element chunks.
                for (blk, chunk) in low_row.as_chunks::<8>().0.iter().enumerate() {
                    let w = u64::from_le_bytes(*chunk);
                    if ((!w).wrapping_sub(0x0101_0101_0101_0101) & w & 0x8080_8080_8080_8080) == 0 {
                        continue;
                    }
                    let c0 = blk * 8;
                    for ce in (c0..c0 + 8).step_by(2) {
                        let marked = |c| {
                            low_row[c] == 255 && e4_nibble(e4_row, c) == LBF16_ESCAPE_INDEX
                        };
                        let esc_lo = marked(ce);
                        let esc_hi = marked(ce + 1);
                        if esc_lo || esc_hi {
                            counted_raw += u64::from(esc_lo) + u64::from(esc_hi);
                            if p >= p_end {
                                return Err(format!(
                                    "LBF16 missing escape record at (row={r}, col={ce}) in grid {g}"
                                ));
                            }
                            let expected_rc = ((r as u32) << 12) | (ce as u32);
                            let actual_rc = esc_data.word(2 * p);
                            if actual_rc != expected_rc {
                                return Err(format!(
                                    "LBF16 escape pair {p} in grid {g} has rc=0x{actual_rc:08x}, expected 0x{expected_rc:08x} (row={r}, col={ce})"
                                ));
                            }
                            p += 1;
                        }
                    }
                }
            }
        }
        if p != p_end {
            return Err(format!(
                "LBF16 worker {owner} has {} extra/duplicate escape record(s) without escape markers",
                p_end - p
            ));
        }
    }
    if counted_raw != n_esc_raw {
        return Err(format!(
            "LBF16 n_esc_raw ({n_esc_raw}) != actual marker count ({counted_raw})"
        ));
    }
    Ok(())
}

/// One SRAM-sized tile of a larger 2D matrix encoded in `LBF16-4E` v7.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lbf16Tile {
    /// Starting channel index along the tiled axis (`N`) in the parent matrix.
    pub tile_offset: u32,
    /// Stored 2D row count of this tile (`cur_n` for `Nk`, `K` for `Kn`).
    pub tile_rows: u32,
    /// Stored 2D column count of this tile (`K` for `Nk`, `cur_n` for `Kn`).
    pub tile_cols: u32,
    /// Compressed `LBF16-4E` payload for this tile's contiguous BF16 elements.
    pub encoded: Lbf16Encoded,
}

impl Lbf16Tile {
    /// Validate this tile's 2D dimensions against its flattened LBF16 row count.
    // TODO(rusty-bends-overhaul): tile_rows * tile_cols == encoded.rows * ROW_ELEMS with no overflow.
    pub fn validate(&self) -> Result<(), String> {
        let elems = u64::from(self.tile_rows)
            .checked_mul(u64::from(self.tile_cols))
            .ok_or("LBF16 tile element count overflow")?;
        if elems == 0 || elems != self.encoded.weight_count() {
            return Err(format!(
                "LBF16 tile shape [{}x{}] ({elems} elems) != encoded {} elems",
                self.tile_rows,
                self.tile_cols,
                self.encoded.weight_count()
            ));
        }
        self.encoded.validate()
    }
}

/// Complete 2D weight matrix sliced into `<= 24 MiB`-friendly `LBF16-4E` tiles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Lbf16Tiled {
    /// Stored 2D rows of the full matrix (`N` for `Nk`, `K` for `Kn`).
    pub rows: u32,
    /// Stored 2D columns of the full matrix (`K` for `Nk`, `N` for `Kn`).
    pub cols: u32,
    /// Nominal extent along the tiled axis (`tile_rows` for `Nk`, `tile_n` for `Kn`).
    pub tile_extent: u32,
    /// Storage layout of each tile.
    pub layout: TileLayout,
    /// Ordered tiles partitioning the matrix along `N` with zero overlap or gaps.
    pub tiles: Vec<Lbf16Tile>,
}

impl Lbf16Tiled {
    /// Validate tile conservation: tiles partition the full matrix with zero gaps or overlap.
    // TODO(rusty-bends-overhaul): tiles partition the tiled axis [0, axis_len) exactly once,
    // preserving total weight count rows * cols and every tile's CSR/shape invariants.
    pub fn validate(&self) -> Result<(), String> {
        if self.rows == 0 || self.cols == 0 || self.tile_extent == 0 || self.tiles.is_empty() {
            return Err("LBF16 tiled matrix has empty dimensions or zero tiles".into());
        }
        let mut cursor: u64 = 0;
        let axis_len = match self.layout {
            TileLayout::Nk => u64::from(self.rows),
            TileLayout::Kn => u64::from(self.cols),
        };
        for (idx, tile) in self.tiles.iter().enumerate() {
            tile.validate()
                .map_err(|e| format!("tile {idx} (offset {}): {e}", tile.tile_offset))?;
            if u64::from(tile.tile_offset) != cursor {
                return Err(format!(
                    "tile {idx} offset {} != expected cursor {cursor}",
                    tile.tile_offset
                ));
            }
            let span = match self.layout {
                TileLayout::Nk => {
                    if tile.tile_cols != self.cols {
                        return Err(format!(
                            "NK tile {idx} cols {} != matrix cols {}",
                            tile.tile_cols, self.cols
                        ));
                    }
                    u64::from(tile.tile_rows)
                }
                TileLayout::Kn => {
                    if tile.tile_rows != self.rows {
                        return Err(format!(
                            "KN tile {idx} rows {} != matrix rows {}",
                            tile.tile_rows, self.rows
                        ));
                    }
                    u64::from(tile.tile_cols)
                }
            };
            if span == 0 || span > u64::from(self.tile_extent) {
                return Err(format!(
                    "tile {idx} span {span} outside 1..={}",
                    self.tile_extent
                ));
            }
            cursor = cursor
                .checked_add(span)
                .ok_or("LBF16 tile cursor overflow")?;
        }
        if cursor != axis_len {
            return Err(format!(
                "LBF16 tiles cover {cursor} along tiled axis, expected {axis_len}"
            ));
        }
        Ok(())
    }

    /// Aggregate compression and alignment statistics across all tiles.
    pub fn stats(&self) -> Lbf16Stats {
        let mut total = Lbf16Stats::default();
        for tile in &self.tiles {
            total.accumulate(tile.encoded.stats());
        }
        total
    }

    /// Total 128-byte-aligned HBM bytes required to hold all compressed tiles.
    pub fn total_aligned_hbm_bytes(&self) -> u64 {
        self.tiles
            .iter()
            .map(|t| t.encoded.aligned_hbm_bytes())
            .sum()
    }

    /// Largest uncompressed BF16 tile footprint in bytes (sets the required SRAM bank capacity).
    pub fn max_tile_raw_bytes(&self) -> u64 {
        self.tiles
            .iter()
            .map(|t| t.encoded.raw_bytes())
            .max()
            .unwrap_or(0)
    }
}

/// Encode a contiguous BF16 slice (`len` a positive multiple of `1,024` elements) into `LBF16-4E` v7.
///
/// Bit-exact for all 65,536 BF16 values (`±0.0`, subnormals, normals, `±Inf`, all NaN payloads).
// TODO(rusty-bends-overhaul): decode_4e_bf16_ref(encode_4e_bf16(w)) == w for every valid BF16 slice w,
// and all output buffers and CSR offsets stay strictly within bounds.
pub fn encode_4e_bf16(weights: &[u16]) -> Result<Lbf16Encoded, String> {
    encode_4e_bf16_bounded(weights, None)
}

/// Like [`encode_4e_bf16`], aborting with `Err` if the block would exceed `max_esc_pairs` escape
/// pairs — checking the Pass-1 lower bound before allocating output planes and enforcing the
/// exact pair cap while populating `esc_data` so adversarial inputs cannot bloat host memory.
// TODO(rusty-bends-overhaul): when max_esc_pairs == Some(cap), esc_data never exceeds cap * 2 u32s
// and returns Err iff encode_4e_bf16(weights) would yield n_esc > cap.
pub fn encode_4e_bf16_bounded(
    weights: &[u16],
    max_esc_pairs: Option<u64>,
) -> Result<Lbf16Encoded, String> {
    if weights.is_empty() || weights.len() % GRID_ELEMS != 0 {
        return Err(format!(
            "LBF16-4E requires a non-empty multiple of {GRID_ELEMS} BF16 elements (2 rows x {ROW_ELEMS}), got {}",
            weights.len()
        ));
    }
    let rows = weights.len() / ROW_ELEMS;
    if rows > LBF16_MAX_ROWS {
        return Err(format!(
            "LBF16-4E block has {rows} rows, exceeding LBF16_MAX_ROWS ({LBF16_MAX_ROWS}); slice with encode_tiled_4e_bf16"
        ));
    }
    let grid1 = rows / ROWS_PER_GRID;

    // Rank high bytes by frequency, with ties broken by unsigned byte value.
    let mut counts = [0u32; 256];
    for &w in weights {
        counts[(w >> 8) as usize] += 1;
    }
    let mut order: [u8; 256] = std::array::from_fn(|i| i as u8);
    order.sort_unstable_by_key(|&e| (Reverse(counts[e as usize]), e));
    if let Some(cap) = max_esc_pairs {
        let top16: u64 = order[..LBF16_LITERAL_CODES]
            .iter()
            .map(|&e| u64::from(counts[e as usize]))
            .sum();
        let non_top16 = (weights.len() as u64).saturating_sub(top16);
        let min_pairs = non_top16.div_ceil(2);
        if min_pairs > cap {
            return Err(format!(
                "LBF16-4E tile requires at least {min_pairs} escape pairs ({} B), exceeding cap of {cap} pairs ({} B)",
                min_pairs.saturating_mul(8),
                cap.saturating_mul(8)
            ));
        }
    }
    let mut lut = [0u8; LBF16_LUT_BYTES];
    let mut inv = [LBF16_ESCAPE_INDEX; 256];
    for chunk in lut.chunks_exact_mut(LBF16_LITERAL_CODES) {
        chunk.copy_from_slice(&order[..LBF16_LITERAL_CODES]);
    }
    for (idx, &high) in order[..LBF16_LITERAL_CODES].iter().enumerate() {
        inv[high as usize] = idx as u8;
    }
    let mut e4 = vec![0u8; weights.len() / 2];
    let mut low = vec![0u8; weights.len()];
    let mut esc_meta = [0; LBF16_WORKERS + 1];
    let mut esc_data = Vec::<u32>::new();
    let mut n_esc: usize = 0;
    let mut n_esc_raw: u64 = 0;

    // The vector planes stay in logical row order. Only the sparse pairs are grouped by owner.
    for (owner, end) in esc_meta[1..].iter_mut().enumerate() {
        for g in (owner..grid1).step_by(LBF16_WORKERS) {
            for sub in 0..ROWS_PER_GRID {
                let r = g * ROWS_PER_GRID + sub;
                let row = &weights[r * ROW_ELEMS..(r + 1) * ROW_ELEMS];
                let e4_row = &mut e4[r * 256..(r + 1) * 256];
                let low_row = &mut low[r * ROW_ELEMS..(r + 1) * ROW_ELEMS];
                let mut codes = [0u8; ROW_ELEMS];
                // TODO(rusty-bends-overhaul): a dictionary miss or the literal marker is
                // repaired exactly once, with the original aligned pair preserved verbatim.
                for (c, &w) in row.iter().enumerate() {
                    let [lo, hi] = w.to_le_bytes();
                    let idx = inv[hi as usize];
                    codes[c] = idx;
                    low_row[c] = if lut[idx as usize] == hi { lo } else { 255 };
                }
                for i in 0..128 {
                    e4_row[2 * i] = codes[i] | (codes[256 + i] << 4);
                    e4_row[2 * i + 1] = codes[128 + i] | (codes[384 + i] << 4);
                }
                for ce in (0..ROW_ELEMS).step_by(2) {
                    let marked = |c| codes[c] == LBF16_ESCAPE_INDEX && low_row[c] == 255;
                    let esc_lo = marked(ce);
                    let esc_hi = marked(ce + 1);
                    let [w_lo, w_hi] = [row[ce], row[ce + 1]];
                    if esc_lo || esc_hi {
                        if let Some(cap) = max_esc_pairs {
                            if (n_esc as u64) >= cap {
                                return Err(format!(
                                    "LBF16-4E tile exceeded escape pair cap of {cap} pairs ({} B) during encoding",
                                    cap.saturating_mul(8)
                                ));
                            }
                        }
                        n_esc_raw += u64::from(esc_lo) + u64::from(esc_hi);
                        let rc = ((r as u32) << 12) | (ce as u32);
                        let val32 = u32::from(w_lo) | (u32::from(w_hi) << 16);
                        esc_data.push(rc);
                        esc_data.push(val32);
                        n_esc += 1;
                    }
                }
            }
        }
        *end = u32::try_from(n_esc).map_err(|_| "LBF16 escape pair count overflow")?;
    }

    // Hardware descriptor requires non-empty t_esc_data [2, max(1, n_esc)].
    if esc_data.is_empty() {
        esc_data.push(0);
        esc_data.push(0);
    }

    Ok(Lbf16Encoded {
        rows: rows as u32,
        e4,
        low,
        lut,
        esc_meta,
        esc_data,
        n_esc: n_esc as u32,
        n_esc_raw,
    })
}

/// Convenience wrapper for encoding little-endian BF16 byte slices (e.g., safetensors views).
pub fn encode_4e_bf16_bytes(weights_le: &[u8]) -> Result<Lbf16Encoded, String> {
    if weights_le.len() % 2 != 0 {
        return Err(format!(
            "BF16 byte slice has odd length {}",
            weights_le.len()
        ));
    }
    let words: Vec<u16> = weights_le
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    encode_4e_bf16(&words)
}

/// Verify that a single tile of little-endian BF16 `slices` (concatenated, each slice an even
/// number of BF16 elements = multiple of 4 bytes) fits within `max_esc_pairs` escape pairs,
/// using zero heap allocations.
///
/// Pass 1 computes the exact 256-bin high-byte histogram and fast-paths whenever
/// `non_top16 + counts[lut[15]] <= max_esc_pairs`. Otherwise Pass 2 counts the exact
/// escape-pair total identical to [`encode_4e_bf16`].
// TODO(rusty-bends-overhaul): returns Err iff encode_4e_bf16 over the concatenated slices would
// produce n_esc > max_esc_pairs.
pub fn check_tile_escape_budget_slices(
    name: &str,
    tile_idx: usize,
    slices: &[&[u8]],
    max_esc_pairs: u64,
) -> Result<(), String> {
    if let Some(n_esc) = tile_excess(name, tile_idx, slices, max_esc_pairs)? {
        return Err(format!(
            "{name} tile {tile_idx} requires {n_esc} escape pairs ({} B), exceeding LBF16 reserve of {max_esc_pairs} pairs ({} B)",
            n_esc.saturating_mul(8),
            max_esc_pairs.saturating_mul(8)
        ));
    }
    Ok(())
}

/// Only a valid tile over its declared reserve may be classified as a raw exception.
pub(crate) fn tile_excess(name:&str, tile_idx:usize, slices:&[&[u8]], max_esc_pairs:u64) -> Result<Option<u64>,String> {
    let mut total_bytes: usize = 0;
    for s in slices {
        if !s.len().is_multiple_of(4) {
            return Err(format!(
                "{name} tile {tile_idx}: BF16 slice byte length {} is not a multiple of 4",
                s.len()
            ));
        }
        total_bytes = total_bytes
            .checked_add(s.len())
            .ok_or("LBF16 tile byte length overflow")?;
    }
    let total_elems = total_bytes / 2;
    if total_elems == 0 || !total_elems.is_multiple_of(GRID_ELEMS) {
        return Err(format!(
            "{name} tile {tile_idx}: element count {total_elems} is not a positive multiple of {GRID_ELEMS}"
        ));
    }
    let rows = total_elems / ROW_ELEMS;
    if rows > LBF16_MAX_ROWS {
        return Err(format!(
            "{name} tile {tile_idx}: {rows} rows exceeds LBF16_MAX_ROWS ({LBF16_MAX_ROWS})"
        ));
    }

    let mut counts = [0u32; 256];
    for s in slices {
        for c in s.as_chunks::<2>().0 {
            counts[c[1] as usize] += 1;
        }
    }
    let mut order: [u8; 256] = std::array::from_fn(|i| i as u8);
    order.sort_unstable_by_key(|&e| (Reverse(counts[e as usize]), e));
    let top16: u64 = order[..LBF16_LITERAL_CODES]
        .iter()
        .map(|&e| u64::from(counts[e as usize]))
        .sum();
    let hi15 = order[LBF16_ESCAPE_INDEX as usize];
    let non_top16 = (total_elems as u64).saturating_sub(top16);
    let upper = non_top16.saturating_add(u64::from(counts[hi15 as usize]));
    if upper <= max_esc_pairs {
        return Ok(None);
    }

    let mut in_lut = [false; 256];
    for &e in &order[..LBF16_LITERAL_CODES] {
        in_lut[e as usize] = true;
    }
    let mut n_esc: u64 = 0;
    for s in slices {
        for p in s.as_chunks::<4>().0 {
            let e0 = !in_lut[p[1] as usize] || (p[1] == hi15 && p[0] == 255);
            let e1 = !in_lut[p[3] as usize] || (p[3] == hi15 && p[2] == 255);
            if e0 || e1 {
                n_esc += 1;
            }
        }
    }
    Ok((n_esc > max_esc_pairs).then_some(n_esc))
}

/// Verify that every `[cur_n, k]` tile of a row-major little-endian BF16 `[n, k]` matrix
/// fits within `max_esc_for_elems(cur_n * k)` escape pairs, with zero heap allocations.
pub fn check_nk_escape_budget_le_bytes(
    name: &str,
    bytes: &[u8],
    n: usize,
    k: usize,
    tile_n: usize,
    max_esc_for_elems: impl Fn(u64) -> u64,
) -> Result<(), String> {
    let expected_bytes = n
        .checked_mul(k)
        .and_then(|v| v.checked_mul(2))
        .ok_or("LBF16 matrix byte length overflow")?;
    if n == 0 || k == 0 || tile_n == 0 || bytes.len() != expected_bytes {
        return Err(format!(
            "{name}: expected {expected_bytes} BF16 bytes for [{n}, {k}], got {}",
            bytes.len()
        ));
    }
    let mut row = 0usize;
    let mut tile_idx = 0usize;
    while row < n {
        let cur_n = tile_n.min(n - row);
        let beg = row * k * 2;
        let end = (row + cur_n) * k * 2;
        let max_esc = max_esc_for_elems((cur_n as u64) * (k as u64));
        check_tile_escape_budget_slices(name, tile_idx, &[&bytes[beg..end]], max_esc)?;
        row += cur_n;
        tile_idx += 1;
    }
    Ok(())
}

/// Software reference decoder mirroring the exact Gaudi 2 `lbf16_4e_asm_pf` kernel semantics
/// (low-byte unpack + high-byte shuffle + CSR `st_tnsr_s` escape patching).
// TODO(rusty-bends-overhaul): every memory read and write in decode_4e_bf16_ref stays within
// [0, rows * ROW_ELEMS) after encoded.validate() succeeds.
pub fn decode_4e_bf16_ref(encoded: &Lbf16Encoded) -> Result<Vec<u16>, String> {
    encoded.validate()?;
    let rows = encoded.rows as usize;
    let mut out = vec![0u16; rows * ROW_ELEMS];

    for (r, row) in out.chunks_exact_mut(ROW_ELEMS).enumerate() {
        let codes = &encoded.e4[r * 256..(r + 1) * 256];
        for (col, word) in row.iter_mut().enumerate() {
            let high = encoded.lut[e4_nibble(codes, col) as usize];
            *word = u16::from_le_bytes([encoded.low[r * ROW_ELEMS + col], high]);
        }
    }

    // Validation established disjoint, in-bounds patch locations and excluded the sentinel.
    for pair in encoded
        .esc_data
        .chunks_exact(2)
        .take(encoded.n_esc as usize)
    {
        let col = (pair[0] & 0xFFF) as usize;
        let row = (pair[0] >> 12) as usize;
        out[row * ROW_ELEMS + col] = pair[1] as u16;
        out[row * ROW_ELEMS + col + 1] = (pair[1] >> 16) as u16;
    }

    Ok(out)
}

/// Choose an SRAM-friendly `tile_rows` (or `tile_n`) for a `[rows, cols]` BF16 matrix.
///
/// Use the widest aligned tile that fits, allowing a smaller grid-aligned tail. The
/// stream schedules that tail first so both reused banks grow monotonically.
// TODO(rusty-bends-overhaul): chosen tile_rows satisfies 1 <= tile_rows <= rows,
// tile_rows * cols * 2 <= max_tile_bytes, and every tile (including tail) has a positive
// multiple of GRID_ELEMS elements and <= LBF16_MAX_ROWS LBF16 rows.
pub fn choose_tile_rows(
    rows: usize,
    cols: usize,
    max_tile_bytes: usize,
    row_align: usize,
) -> Result<usize, String> {
    if rows == 0 || cols == 0 || row_align == 0 {
        return Err(format!(
            "invalid tile planning arguments: rows={rows}, cols={cols}, row_align={row_align}"
        ));
    }
    let row_bytes = cols.checked_mul(2).ok_or("BF16 row byte size overflow")?;
    let max_by_sram = max_tile_bytes / row_bytes;
    let max_by_abi = (LBF16_MAX_ROWS * ROW_ELEMS) / cols;
    let cap = rows.min(max_by_sram).min(max_by_abi);
    if cap == 0 {
        return Err(format!(
            "single row of {cols} BF16 elements ({row_bytes} B) exceeds max_tile_bytes={max_tile_bytes}"
        ));
    }

    let valid_chunk = |r: usize| -> bool {
        r > 0
            && r <= cap
            && r.checked_mul(cols)
                .is_some_and(|e| e % GRID_ELEMS == 0 && e / ROW_ELEMS <= LBF16_MAX_ROWS)
    };

    // Largest `row_align`-aligned tile whose tail (if any) is also valid.
    let mut candidate = (cap / row_align) * row_align;
    while candidate > 0 {
        let tail = rows % candidate;
        if valid_chunk(candidate) && (tail == 0 || valid_chunk(tail)) {
            return Ok(candidate);
        }
        candidate = candidate.saturating_sub(row_align);
    }

    Err(format!(
        "cannot tile [{rows}, {cols}] with max_tile_bytes={max_tile_bytes} and row_align={row_align}"
    ))
}

/// Slice a row-major `[rows, cols]` BF16 matrix along axis 0 into `[cur_rows, cols]` tiles
/// (`TileLayout::Nk`) and encode each tile independently in `LBF16-4E` v7.
///
/// Suitable for checkpoint `[N, K]` matrices (zero transpose on host). Each tile's element
/// count `cur_rows * cols` must be a positive multiple of `1,024` (`2 * 512`) and at most
/// `LBF16_MAX_ROWS * 512`.
// TODO(rusty-bends-overhaul): returned tiles cover every row in 0..rows exactly once with zero overlap.
pub fn encode_tiled_4e_bf16(
    weights: &[u16],
    rows: usize,
    cols: usize,
    tile_rows: usize,
) -> Result<Lbf16Tiled, String> {
    encode_tiled_4e_bf16_bounded(weights, rows, cols, tile_rows, None)
}

/// Like [`encode_tiled_4e_bf16`], enforcing an optional per-tile escape-pair cap during encoding.
pub fn encode_tiled_4e_bf16_bounded(
    weights: &[u16],
    rows: usize,
    cols: usize,
    tile_rows: usize,
    max_esc_for_elems: Option<&dyn Fn(u64) -> u64>,
) -> Result<Lbf16Tiled, String> {
    let expected = rows
        .checked_mul(cols)
        .ok_or("matrix element count overflow")?;
    if rows == 0 || cols == 0 || tile_rows == 0 {
        return Err(format!(
            "invalid matrix or tile geometry: rows={rows}, cols={cols}, tile_rows={tile_rows}"
        ));
    }
    if weights.len() != expected {
        return Err(format!(
            "weight slice length {} != rows*cols ({rows}*{cols} = {expected})",
            weights.len()
        ));
    }
    let tile_rows = tile_rows.min(rows);
    let n_tiles = rows.div_ceil(tile_rows);
    let mut tiles = Vec::with_capacity(n_tiles);

    let mut r0 = 0usize;
    while r0 < rows {
        let cur = tile_rows.min(rows - r0);
        let slice = &weights[r0 * cols..(r0 + cur) * cols];
        let cap = max_esc_for_elems.map(|f| f((cur as u64) * (cols as u64)));
        let encoded = encode_4e_bf16_bounded(slice, cap)
            .map_err(|e| format!("NK tile rows {r0}..{} x {cols}: {e}", r0 + cur))?;
        tiles.push(Lbf16Tile {
            tile_offset: u32::try_from(r0).map_err(|_| "tile offset overflow")?,
            tile_rows: u32::try_from(cur).map_err(|_| "tile rows overflow")?,
            tile_cols: u32::try_from(cols).map_err(|_| "tile cols overflow")?,
            encoded,
        });
        r0 += cur;
    }

    let tiled = Lbf16Tiled {
        rows: u32::try_from(rows).map_err(|_| "matrix rows overflow")?,
        cols: u32::try_from(cols).map_err(|_| "matrix cols overflow")?,
        tile_extent: u32::try_from(tile_rows).map_err(|_| "tile_rows overflow")?,
        layout: TileLayout::Nk,
        tiles,
    };
    tiled.validate()?;
    Ok(tiled)
}

/// Stream-encode a row-major little-endian BF16 `[rows, cols]` byte slice into `[cur_rows, cols]`
/// `TileLayout::Nk` tiles using a single reusable tile buffer (`<= tile_rows * cols * 2` B instead
/// of allocating a full-matrix `Vec<u16>`).
// TODO(rusty-bends-overhaul): produces a tiled matrix bit-identical to encode_tiled_4e_bf16 while
// holding at most one tile of decoded u16 weights in host memory.
pub fn encode_tiled_4e_bf16_le_bytes(
    weights_le: &[u8],
    rows: usize,
    cols: usize,
    tile_rows: usize,
) -> Result<Lbf16Tiled, String> {
    encode_tiled_4e_bf16_le_bytes_with(weights_le, rows, cols, tile_rows, None, |_| {})
}

/// Like [`encode_tiled_4e_bf16_le_bytes`], enforcing an optional per-tile escape-pair cap during
/// encoding and invoking `on_tile_done(tile_src_bytes)` after each tile finishes (e.g.
/// `advise_dontneed` when `weights_le` is backed by a read-only file mapping).
pub fn encode_tiled_4e_bf16_le_bytes_with(
    weights_le: &[u8],
    rows: usize,
    cols: usize,
    tile_rows: usize,
    max_esc_for_elems: Option<&dyn Fn(u64) -> u64>,
    mut on_tile_done: impl FnMut(&[u8]),
) -> Result<Lbf16Tiled, String> {
    let expected_elems = rows
        .checked_mul(cols)
        .ok_or("matrix element count overflow")?;
    let expected_bytes = expected_elems
        .checked_mul(2)
        .ok_or("matrix byte count overflow")?;
    if rows == 0 || cols == 0 || tile_rows == 0 {
        return Err(format!(
            "invalid matrix or tile geometry: rows={rows}, cols={cols}, tile_rows={tile_rows}"
        ));
    }
    if weights_le.len() != expected_bytes {
        return Err(format!(
            "weight byte length {} != rows*cols*2 ({rows}*{cols}*2 = {expected_bytes})",
            weights_le.len()
        ));
    }
    let tile_rows = tile_rows.min(rows);
    let n_tiles = rows.div_ceil(tile_rows);
    let mut tiles = Vec::with_capacity(n_tiles);
    let mut tile_buf = vec![0u16; tile_rows * cols];

    let mut r0 = 0usize;
    while r0 < rows {
        let cur = tile_rows.min(rows - r0);
        let cur_elems = cur * cols;
        let byte_beg = r0 * cols * 2;
        let byte_end = (r0 + cur) * cols * 2;
        let src = &weights_le[byte_beg..byte_end];
        for (dst, pair) in tile_buf[..cur_elems].iter_mut().zip(src.as_chunks::<2>().0) {
            *dst = u16::from_le_bytes(*pair);
        }
        let cap = max_esc_for_elems.map(|f| f(cur_elems as u64));
        let encoded = encode_4e_bf16_bounded(&tile_buf[..cur_elems], cap)
            .map_err(|e| format!("NK tile rows {r0}..{} x {cols}: {e}", r0 + cur))?;
        on_tile_done(src);
        tiles.push(Lbf16Tile {
            tile_offset: u32::try_from(r0).map_err(|_| "tile offset overflow")?,
            tile_rows: u32::try_from(cur).map_err(|_| "tile rows overflow")?,
            tile_cols: u32::try_from(cols).map_err(|_| "tile cols overflow")?,
            encoded,
        });
        r0 += cur;
    }

    let tiled = Lbf16Tiled {
        rows: u32::try_from(rows).map_err(|_| "matrix rows overflow")?,
        cols: u32::try_from(cols).map_err(|_| "matrix cols overflow")?,
        tile_extent: u32::try_from(tile_rows).map_err(|_| "tile_rows overflow")?,
        layout: TileLayout::Nk,
        tiles,
    };
    tiled.validate()?;
    Ok(tiled)
}

/// Slice a checkpoint row-major `[N, K]` BF16 matrix along `N` into tiles of width `tile_n`,
/// transpose each tile into contiguous `[K, cur_n]` (`TileLayout::Kn`) for SRAM-native
/// `Gemm::bf16`, and encode each tile in `LBF16-4E` v7.
// TODO(rusty-bends-overhaul): every element (n, k) of weights_nk moves once into (k, n - n0)
// of the unique tile owning column n.
pub fn encode_tiled_kn_from_nk_4e_bf16(
    weights_nk: &[u16],
    n: usize,
    k: usize,
    tile_n: usize,
) -> Result<Lbf16Tiled, String> {
    let expected = n.checked_mul(k).ok_or("matrix element count overflow")?;
    if n == 0 || k == 0 || tile_n == 0 {
        return Err(format!(
            "invalid KN matrix or tile geometry: n={n}, k={k}, tile_n={tile_n}"
        ));
    }
    if weights_nk.len() != expected {
        return Err(format!(
            "weight slice length {} != n*k ({n}*{k} = {expected})",
            weights_nk.len()
        ));
    }
    let tile_n = tile_n.min(n);
    let n_tiles = n.div_ceil(tile_n);
    let mut tiles = Vec::with_capacity(n_tiles);
    let mut scratch = vec![0u16; k.checked_mul(tile_n).ok_or("KN tile scratch overflow")?];

    let mut n0 = 0usize;
    while n0 < n {
        let cur_n = tile_n.min(n - n0);
        let tile_buf = &mut scratch[..k * cur_n];
        // Blocked transpose [cur_n, k] -> [k, cur_n] for cache locality.
        const BLK: usize = 64;
        for nb in (0..cur_n).step_by(BLK) {
            let n_end = (nb + BLK).min(cur_n);
            for kb in (0..k).step_by(BLK) {
                let k_end = (kb + BLK).min(k);
                for ni in nb..n_end {
                    let src_row = &weights_nk[(n0 + ni) * k..];
                    for ki in kb..k_end {
                        tile_buf[ki * cur_n + ni] = src_row[ki];
                    }
                }
            }
        }
        let encoded = encode_4e_bf16(tile_buf)
            .map_err(|e| format!("KN tile cols {n0}..{} x {k}: {e}", n0 + cur_n))?;
        tiles.push(Lbf16Tile {
            tile_offset: u32::try_from(n0).map_err(|_| "tile offset overflow")?,
            tile_rows: u32::try_from(k).map_err(|_| "tile rows overflow")?,
            tile_cols: u32::try_from(cur_n).map_err(|_| "tile cols overflow")?,
            encoded,
        });
        n0 += cur_n;
    }

    let tiled = Lbf16Tiled {
        rows: u32::try_from(k).map_err(|_| "matrix rows overflow")?,
        cols: u32::try_from(n).map_err(|_| "matrix cols overflow")?,
        tile_extent: u32::try_from(tile_n).map_err(|_| "tile_n overflow")?,
        layout: TileLayout::Kn,
        tiles,
    };
    tiled.validate()?;
    Ok(tiled)
}

/// Multi-threaded variant of [`encode_tiled_4e_bf16`] encoding independent NK tiles across
/// `threads` stdlib scoped worker threads (bounded by tile count and available CPUs).
pub fn encode_tiled_4e_bf16_parallel(
    weights: &[u16],
    rows: usize,
    cols: usize,
    tile_rows: usize,
    threads: usize,
) -> Result<Lbf16Tiled, String> {
    let expected = rows
        .checked_mul(cols)
        .ok_or("matrix element count overflow")?;
    if rows == 0 || cols == 0 || tile_rows == 0 {
        return Err(format!(
            "invalid matrix or tile geometry: rows={rows}, cols={cols}, tile_rows={tile_rows}"
        ));
    }
    if weights.len() != expected {
        return Err(format!(
            "weight slice length {} != rows*cols ({rows}*{cols} = {expected})",
            weights.len()
        ));
    }
    let tile_rows = tile_rows.min(rows);
    let mut specs = Vec::with_capacity(rows.div_ceil(tile_rows));
    let mut r0 = 0usize;
    while r0 < rows {
        let cur = tile_rows.min(rows - r0);
        specs.push((r0, cur));
        r0 += cur;
    }
    let workers = threads.max(1).min(specs.len());
    if workers <= 1 {
        return encode_tiled_4e_bf16(weights, rows, cols, tile_rows);
    }
    let chunk_len = specs.len().div_ceil(workers);
    let results: Vec<Result<Vec<Lbf16Tile>, String>> = crate::threads::scope(|sc| {
        let handles: Vec<_> = specs
            .chunks(chunk_len)
            .map(|chunk| {
                sc.spawn(move || -> Result<Vec<Lbf16Tile>, String> {
                    let mut out = Vec::with_capacity(chunk.len());
                    for &(r_start, cur) in chunk {
                        let slice = &weights[r_start * cols..(r_start + cur) * cols];
                        let encoded = encode_4e_bf16(slice).map_err(|e| {
                            format!("NK tile rows {r_start}..{} x {cols}: {e}", r_start + cur)
                        })?;
                        out.push(Lbf16Tile {
                            tile_offset: u32::try_from(r_start)
                                .map_err(|_| "tile offset overflow")?,
                            tile_rows: u32::try_from(cur).map_err(|_| "tile rows overflow")?,
                            tile_cols: u32::try_from(cols).map_err(|_| "tile cols overflow")?,
                            encoded,
                        });
                    }
                    Ok(out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                crate::threads::wait(h)
                    .unwrap_or_else(|_| Err("LBF16 worker thread panicked".into()))
            })
            .collect()
    })?;
    let mut tiles = Vec::with_capacity(specs.len());
    for part in results {
        tiles.extend(part?);
    }
    let tiled = Lbf16Tiled {
        rows: u32::try_from(rows).map_err(|_| "matrix rows overflow")?,
        cols: u32::try_from(cols).map_err(|_| "matrix cols overflow")?,
        tile_extent: u32::try_from(tile_rows).map_err(|_| "tile_rows overflow")?,
        layout: TileLayout::Nk,
        tiles,
    };
    tiled.validate()?;
    Ok(tiled)
}

/// Multi-threaded variant of [`encode_tiled_kn_from_nk_4e_bf16`] transposing and encoding
/// independent KN tiles across `threads` stdlib scoped worker threads.
pub fn encode_tiled_kn_from_nk_4e_bf16_parallel(
    weights_nk: &[u16],
    n: usize,
    k: usize,
    tile_n: usize,
    threads: usize,
) -> Result<Lbf16Tiled, String> {
    let expected = n.checked_mul(k).ok_or("matrix element count overflow")?;
    if n == 0 || k == 0 || tile_n == 0 {
        return Err(format!(
            "invalid KN matrix or tile geometry: n={n}, k={k}, tile_n={tile_n}"
        ));
    }
    if weights_nk.len() != expected {
        return Err(format!(
            "weight slice length {} != n*k ({n}*{k} = {expected})",
            weights_nk.len()
        ));
    }
    let tile_n = tile_n.min(n);
    let mut specs = Vec::with_capacity(n.div_ceil(tile_n));
    let mut n0 = 0usize;
    while n0 < n {
        let cur_n = tile_n.min(n - n0);
        specs.push((n0, cur_n));
        n0 += cur_n;
    }
    let workers = threads.max(1).min(specs.len());
    if workers <= 1 {
        return encode_tiled_kn_from_nk_4e_bf16(weights_nk, n, k, tile_n);
    }
    let chunk_len = specs.len().div_ceil(workers);
    let results: Vec<Result<Vec<Lbf16Tile>, String>> = crate::threads::scope(|sc| {
        let handles: Vec<_> = specs
            .chunks(chunk_len)
            .map(|chunk| {
                sc.spawn(move || -> Result<Vec<Lbf16Tile>, String> {
                    let max_cur = chunk.iter().map(|&(_, c)| c).max().unwrap_or(0);
                    let mut scratch =
                        vec![0u16; k.checked_mul(max_cur).ok_or("KN scratch overflow")?];
                    let mut out = Vec::with_capacity(chunk.len());
                    const BLK: usize = 64;
                    for &(n_start, cur_n) in chunk {
                        let tile_buf = &mut scratch[..k * cur_n];
                        for nb in (0..cur_n).step_by(BLK) {
                            let n_end = (nb + BLK).min(cur_n);
                            for kb in (0..k).step_by(BLK) {
                                let k_end = (kb + BLK).min(k);
                                for ni in nb..n_end {
                                    let src_row = &weights_nk[(n_start + ni) * k..];
                                    for ki in kb..k_end {
                                        tile_buf[ki * cur_n + ni] = src_row[ki];
                                    }
                                }
                            }
                        }
                        let encoded = encode_4e_bf16(tile_buf).map_err(|e| {
                            format!("KN tile cols {n_start}..{} x {k}: {e}", n_start + cur_n)
                        })?;
                        out.push(Lbf16Tile {
                            tile_offset: u32::try_from(n_start)
                                .map_err(|_| "tile offset overflow")?,
                            tile_rows: u32::try_from(k).map_err(|_| "tile rows overflow")?,
                            tile_cols: u32::try_from(cur_n).map_err(|_| "tile cols overflow")?,
                            encoded,
                        });
                    }
                    Ok(out)
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                crate::threads::wait(h)
                    .unwrap_or_else(|_| Err("LBF16 worker thread panicked".into()))
            })
            .collect()
    })?;
    let mut tiles = Vec::with_capacity(specs.len());
    for part in results {
        tiles.extend(part?);
    }
    let tiled = Lbf16Tiled {
        rows: u32::try_from(k).map_err(|_| "matrix rows overflow")?,
        cols: u32::try_from(n).map_err(|_| "matrix cols overflow")?,
        tile_extent: u32::try_from(tile_n).map_err(|_| "tile_n overflow")?,
        layout: TileLayout::Kn,
        tiles,
    };
    tiled.validate()?;
    Ok(tiled)
}

/// Software reference decode of an [`Lbf16Tiled`] matrix into its stored `[rows, cols]` layout
/// (`[N, K]` for `TileLayout::Nk`, `[K, N]` for `TileLayout::Kn`).
pub fn decode_tiled_4e_bf16_ref(tiled: &Lbf16Tiled) -> Result<Vec<u16>, String> {
    tiled.validate()?;
    let rows = tiled.rows as usize;
    let cols = tiled.cols as usize;
    let mut out = vec![0u16; rows * cols];

    match tiled.layout {
        TileLayout::Nk => {
            for tile in &tiled.tiles {
                let decoded = decode_4e_bf16_ref(&tile.encoded)?;
                let r0 = tile.tile_offset as usize;
                let cur_r = tile.tile_rows as usize;
                out[r0 * cols..(r0 + cur_r) * cols].copy_from_slice(&decoded);
            }
        }
        TileLayout::Kn => {
            for tile in &tiled.tiles {
                let decoded = decode_4e_bf16_ref(&tile.encoded)?;
                let c0 = tile.tile_offset as usize;
                let cur_c = tile.tile_cols as usize;
                for r in 0..rows {
                    out[r * cols + c0..r * cols + c0 + cur_c]
                        .copy_from_slice(&decoded[r * cur_c..(r + 1) * cur_c]);
                }
            }
        }
    }
    Ok(out)
}

/// Software reference decode of either an `Nk` or `Kn` [`Lbf16Tiled`] back into checkpoint
/// `[N, K]` row-major order.
pub fn decode_tiled_to_nk_ref(tiled: &Lbf16Tiled) -> Result<Vec<u16>, String> {
    let stored = decode_tiled_4e_bf16_ref(tiled)?;
    match tiled.layout {
        TileLayout::Nk => Ok(stored),
        TileLayout::Kn => {
            let k = tiled.rows as usize;
            let n = tiled.cols as usize;
            let mut nk = vec![0u16; n * k];
            for r in 0..k {
                for c in 0..n {
                    nk[c * k + r] = stored[r * n + c];
                }
            }
            Ok(nk)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic PRNG (xorshift64*) for reproducible synthetic weight distributions.
    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn next_u32(&mut self) -> u32 {
            (self.next_u64() >> 32) as u32
        }
    }

    /// Generate realistic LLM-like BF16 weights (~99.9% inside 15 exponents + ~0.1% sparse outliers).
    fn synthetic_llm_weights(len: usize, seed: u64) -> Vec<u16> {
        let mut rng = Rng(seed);
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            let r = rng.next_u32();
            let sign = ((r >> 31) & 1) as u16;
            let mant = (r & 0x7F) as u16;
            let bucket = (r >> 8) & 0xFFF; // 0..4095 (~0.1% outlier rate)
            let exp: u16 = if bucket < 4092 {
                // Concentrated around exponents 116..130 (15 exponents, realistic BF16 weights).
                116 + ((bucket as u16) % 15)
            } else if bucket == 4095 {
                0 // zero / subnormal outlier
            } else {
                // Rare outlier exponents outside top-15.
                100 + ((bucket as u16) % 16)
            };
            out.push((sign << 15) | (exp << 7) | mant);
        }
        out
    }

    #[test]
    fn cyclic_prefixes_cover_partial_and_full_worker_rounds() {
        for groups in [1, 23, 24, 25, 47, 48, 49] {
            let w: Vec<_> = (0..groups * GRID_ELEMS)
                .map(|i| ((i % 256) << 7) as u16)
                .collect();
            let mut e = encode_4e_bf16(&w).unwrap();
            assert_eq!(decode_4e_bf16_ref(&e).unwrap(), w);
            for (owner, span) in e.esc_meta.windows(2).enumerate() {
                assert_eq!(span[0] == span[1], owner >= groups);
                for i in span[0]..span[1] {
                    let row = e.esc_data[2 * i as usize] >> 12;
                    assert_eq!(row as usize / ROWS_PER_GRID % LBF16_WORKERS, owner);
                }
            }
            // A monotone prefix can still transfer an in-bounds pair to the wrong worker.
            e.esc_meta[1] -= 1;
            assert!(e.validate().is_err());
        }
    }

    #[test]
    fn all_65536_bf16_bit_patterns_round_trip_bit_exact() {
        // 65,536 = 128 rows * 512 cols (exact multiple of 1,024).
        // Covers +0.0, -0.0, every positive/negative subnormal, every normal,
        // +Inf, -Inf, and every signaling/quiet NaN payload!
        let all_patterns: Vec<u16> = (0u16..=u16::MAX).collect();
        assert_eq!(all_patterns.len(), 65_536);

        let enc = encode_4e_bf16(&all_patterns).expect("encode all 65536 BF16 bit patterns");
        enc.validate().expect("encoded invariants");
        assert_eq!(enc.rows, 128);
        assert!(
            enc.n_esc > 0,
            "256 distinct high bytes must trigger escapes"
        );
        assert_eq!(enc.n_esc_raw, (256 - 16) * 256 + 1);

        let dec = decode_4e_bf16_ref(&enc).expect("decode all 65536 BF16 bit patterns");
        assert_eq!(
            dec, all_patterns,
            "0 bit diffs required across all 65,536 BF16 patterns"
        );

        // Also test shuffled order so escape pairs mix escaped + non-escaped neighbors.
        let mut shuffled = all_patterns.clone();
        let mut rng = Rng(0xDEAD_BEEF_CAFE_1234);
        for i in (1..shuffled.len()).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            shuffled.swap(i, j);
        }
        let enc_s = encode_4e_bf16(&shuffled).unwrap();
        enc_s.validate().unwrap();
        let dec_s = decode_4e_bf16_ref(&enc_s).unwrap();
        assert_eq!(
            dec_s, shuffled,
            "shuffled 65,536 patterns must match bit-exact"
        );
    }

    #[test]
    fn last_dictionary_entry_and_marker_collision_are_distinct() {
        let mut w: Vec<u16> = (0..GRID_ELEMS).map(|c| ((c % 16) << 8) as u16).collect();
        w[15] |= 255;
        w[31] |= 254;
        w[14] |= 255;
        let mut enc = encode_4e_bf16(&w).unwrap();
        assert_eq!((enc.n_esc, enc.n_esc_raw), (1, 1));
        assert_eq!(enc.esc_data[0], 14);
        assert_eq!(decode_4e_bf16_ref(&enc).unwrap(), w);
        enc.low[15] = 254;
        assert!(enc.validate().is_err());
    }

    #[test]
    fn zero_escapes_and_single_grid_unit_fast_path() {
        // Minimal size: 2 rows * 512 = 1,024 elements, avoiding the reserved marker.
        let mut w = Vec::with_capacity(GRID_ELEMS);
        for i in 0..GRID_ELEMS {
            let sign = ((i & 1) as u16) << 15;
            let exp = (120 + (i % 15)) as u16;
            let mant = (i & 0x3F) as u16;
            w.push(sign | (exp << 7) | mant);
        }
        let enc = encode_4e_bf16(&w).unwrap();
        enc.validate().unwrap();
        assert_eq!(enc.rows, 2);
        assert_eq!(enc.n_esc, 0);
        assert_eq!(enc.n_esc_raw, 0);
        assert_eq!(enc.esc_slots(), 1);
        assert_eq!(enc.esc_data, vec![0, 0]);
        assert_eq!(enc.esc_meta, [0; LBF16_WORKERS + 1]);
        assert_eq!(decode_4e_bf16_ref(&enc).unwrap(), w);

        // All-zero weights (1 distinct exponent).
        let zeros = vec![0u16; GRID_ELEMS];
        let ez = encode_4e_bf16(&zeros).unwrap();
        assert_eq!(ez.n_esc, 0);
        assert_eq!(decode_4e_bf16_ref(&ez).unwrap(), zeros);
    }

    #[test]
    fn high_escape_density_and_neighbor_deduplication() {
        // Every single BF16 element in rows 0..4 has a distinct/high-escape exponent distribution.
        let mut w = vec![0u16; 8 * ROW_ELEMS];
        for (idx, slot) in w.iter_mut().enumerate() {
            let exp = (idx % 256) as u16;
            let sign = ((idx >> 8) & 1) as u16;
            let mant = ((idx * 13) & 0x7F) as u16;
            *slot = (sign << 15) | (exp << 7) | mant;
        }
        let enc = encode_4e_bf16(&w).unwrap();
        enc.validate().unwrap();
        // Adjacent escaped columns must deduplicate into one pair (n_esc <= n_esc_raw).
        assert!(enc.n_esc > 0 && u64::from(enc.n_esc) < enc.n_esc_raw);
        assert_eq!(decode_4e_bf16_ref(&enc).unwrap(), w);
    }

    #[test]
    fn encode_rejects_bad_lengths_and_corrupt_csr() {
        assert!(encode_4e_bf16(&[]).is_err());
        assert!(encode_4e_bf16(&[0u16; 512]).is_err());
        assert!(encode_4e_bf16(&[0u16; 1025]).is_err());
        assert!(encode_4e_bf16_bytes(&[0u8; 3]).is_err());

        let w = synthetic_llm_weights(4 * ROW_ELEMS, 7);
        let enc = encode_4e_bf16(&w).unwrap();
        assert!(enc.validate().is_ok());

        // Non-monotonic CSR offset rejected.
        let mut bad_csr = enc.clone();
        bad_csr.esc_meta[1] = bad_csr.esc_meta[2] + 1;
        assert!(bad_csr.validate().is_err());

        // Escape pair pointing outside its owning 2-row grid unit rejected.
        assert!(enc.n_esc > 0, "synthetic weights should contain escapes");
        let mut bad_rc = enc.clone();
        bad_rc.esc_data[0] = (999u32 << 12) | 0;
        assert!(bad_rc.validate().is_err());

        // Mismatched replicated LUT copy rejected (prevents CPU vs TPC vector divergence).
        let mut bad_lut = enc.clone();
        bad_lut.lut[16] ^= 0xFF;
        assert!(bad_lut.validate().is_err());

        // Wrong n_esc_raw rejected.
        let mut bad_raw = enc.clone();
        bad_raw.n_esc_raw += 1;
        assert!(bad_raw.validate().is_err());

        // A marker with no corresponding repair must fail even when the prefix is empty.
        let mut missing = encode_4e_bf16(&vec![0; GRID_ELEMS]).unwrap();
        missing.e4[0] |= 15;
        missing.low[0] = 255;
        assert!(missing.validate().is_err());
        let mut short = enc.clone();
        short.low.pop();
        assert!(short.validate().is_err());

        // Duplicate/spurious escape record in a zero-escape block rejected.
        let zeros = vec![0u16; GRID_ELEMS];
        let mut dup_esc = encode_4e_bf16(&zeros).unwrap();
        dup_esc.n_esc = 1;
        dup_esc.esc_meta[1..].fill(1);
        dup_esc.esc_data = vec![0, 0];
        assert!(dup_esc.validate().is_err());

        // Non-canonical sentinel in zero-escape block rejected.
        let mut bad_sentinel = encode_4e_bf16(&zeros).unwrap();
        bad_sentinel.esc_data[0] = 1;
        assert!(bad_sentinel.validate().is_err());

        // Parallel NK and KN encoders produce bit-identical results to single-threaded encoders.
        let big = synthetic_llm_weights(512 * 1024, 0xCAFE_BABE);
        assert_eq!(
            encode_tiled_4e_bf16_parallel(&big, 512, 1024, 128, 4).unwrap(),
            encode_tiled_4e_bf16(&big, 512, 1024, 128).unwrap()
        );
        assert_eq!(
            encode_tiled_kn_from_nk_4e_bf16_parallel(&big, 512, 1024, 128, 4).unwrap(),
            encode_tiled_kn_from_nk_4e_bf16(&big, 512, 1024, 128).unwrap()
        );
    }

    #[test]
    fn muse_glimmer_sram_tile_math_and_compression_conservation() {
        const MAX_SRAM_BANK: usize = 24 << 20;
        // All real Muse Glimmer dense matrix shapes [N, K]:
        let cases: &[(&str, usize, usize, usize)] = &[
            ("kv_proj", 512, 6656, 1),
            ("q_proj", 4096, 6656, 3),
            ("o_proj", 6656, 4096, 3),
            ("mlp_gate", 19968, 6656, 12),
            ("mlp_gate_up", 39936, 6656, 23),
            ("q_kv_gate", 8704, 6656, 5),
            ("mlp_down", 6656, 19968, 13),
            ("lm_head", 202240, 6656, 113),
        ];
        for &(name, rows, cols, expected_tiles) in cases {
            let tr = choose_tile_rows(rows, cols, MAX_SRAM_BANK, 128)
                .unwrap_or_else(|e| panic!("{name} [{rows}, {cols}]: {e}"));
            assert_eq!(rows.div_ceil(tr), expected_tiles, "{name} tile count");
            assert_eq!((rows % tr * cols) % GRID_ELEMS, 0, "{name} tail");
            let tile_bytes = tr * cols * 2;
            assert!(
                tile_bytes <= MAX_SRAM_BANK,
                "{name}: tile {tile_bytes} B > 24 MiB"
            );
            assert_eq!((tr * cols) % GRID_ELEMS, 0, "{name}: LBF16 grid alignment");
            assert!(
                (tr * cols) / ROW_ELEMS <= LBF16_MAX_ROWS,
                "{name}: LBF16_MAX_ROWS"
            );
        }

        // Real-dimension end-to-end encode/decode for kv_proj [512, 6656] (6.5 MiB)
        // in BOTH NK and KN tiled layouts + stats/HBM conservation check.
        let kv = synthetic_llm_weights(512 * 6656, 0x1234_5678);
        let tiled_nk = encode_tiled_4e_bf16(&kv, 512, 6656, 512).unwrap();
        assert_eq!(tiled_nk.tiles.len(), 1);
        assert_eq!(decode_tiled_4e_bf16_ref(&tiled_nk).unwrap(), kv);
        let st = tiled_nk.stats();
        assert_eq!(st.raw_bytes, 512 * 6656 * 2);
        assert!(st.aligned_hbm_bytes >= st.compressed_bytes);
        assert!(
            st.bits_per_weight() < 12.25,
            "got {:.3} bpw",
            st.bits_per_weight()
        );
        assert!(st.savings_fraction() > 0.23);

        // Multi-tile NK and KN round-trip on [512, 6656] sliced into 4 x 128-row tiles.
        let tiled_nk4 = encode_tiled_4e_bf16(&kv, 512, 6656, 128).unwrap();
        assert_eq!(tiled_nk4.tiles.len(), 4);
        assert_eq!(decode_tiled_to_nk_ref(&tiled_nk4).unwrap(), kv);

        let tiled_kn4 = encode_tiled_kn_from_nk_4e_bf16(&kv, 512, 6656, 128).unwrap();
        assert_eq!(tiled_kn4.tiles.len(), 4);
        assert_eq!(tiled_kn4.rows, 6656);
        assert_eq!(tiled_kn4.cols, 512);
        assert_eq!(decode_tiled_to_nk_ref(&tiled_kn4).unwrap(), kv);
    }

    #[test]
    fn uneven_tail_tiling_round_trips_bit_exact() {
        // 384 rows of width 1024 split with tile_rows=256 -> [256, 128] uneven tail.
        let w = synthetic_llm_weights(384 * 1024, 0x9988_7766);
        let nk = encode_tiled_4e_bf16(&w, 384, 1024, 256).unwrap();
        assert_eq!(nk.tiles.len(), 2);
        assert_eq!(nk.tiles[0].tile_rows, 256);
        assert_eq!(nk.tiles[1].tile_rows, 128);
        assert_eq!(nk.tiles[1].tile_offset, 256);
        assert_eq!(decode_tiled_to_nk_ref(&nk).unwrap(), w);

        let kn = encode_tiled_kn_from_nk_4e_bf16(&w, 384, 1024, 256).unwrap();
        assert_eq!(kn.tiles.len(), 2);
        assert_eq!(kn.tiles[0].tile_cols, 256);
        assert_eq!(kn.tiles[1].tile_cols, 128);
        assert_eq!(kn.tiles[1].tile_offset, 256);
        assert_eq!(decode_tiled_to_nk_ref(&kn).unwrap(), w);
    }

    #[test]
    fn swar_0xff_byte_detects_every_position_without_false_negatives() {
        let has_ff = |w: u64| {
            ((!w).wrapping_sub(0x0101_0101_0101_0101) & w & 0x8080_8080_8080_8080) != 0
        };
        for b in 0u8..=254 {
            let all = u64::from_le_bytes([b; 8]);
            assert!(!has_ff(all), "false positive on uniform 0x{b:02x}");
            for lane in 0..8 {
                let mut bytes = [b; 8];
                bytes[lane] = 0xFF;
                assert!(has_ff(u64::from_le_bytes(bytes)), "missed 0xFF at lane {lane} over 0x{b:02x}");
            }
        }
        // Adjacent 0xFE / 0x00 / 0x80 boundary patterns with and without 0xFF.
        assert!(!has_ff(u64::from_le_bytes([0xFE, 0x00, 0x7F, 0x80, 0xFE, 0x01, 0xFD, 0x00])));
        assert!(has_ff(u64::from_le_bytes([0xFE, 0x00, 0x7F, 0x80, 0xFF, 0x01, 0xFD, 0x00])));
    }
}

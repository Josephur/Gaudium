//! The grouped draft head: a draft step scores only the output rows that can win.
//!
//! At load the output rows are sorted into groups of similar rows ([`group_rows`]) and stored group by group in tiles of
//! 16 FP8 rows ([`pack`]). A step scores the group centres, lists the tiles of the best groups and scores those rows,
//! a fixed set of common tokens and the rare tokens the text used last ([`RecentTiles`]: a rare word that came once tends to
//! come again, and its row can fit no group well) ([`emit`], kernels in `draft_groups_gaudi2.c`). The groups come from the
//! rows alone and the rare tokens from the request: no word list, no language list. Drafts only: the target model keeps its full head, so a missed winner costs an accepted
//! token and never changes the text.

use super::*;
use crate::engine::{direct_dense, direct_vit::rows::par_rows_with_threads};
use crate::vision::host_vit::host_vision_threads;
use crate::wide::wide;

pub(crate) mod cache;

/// Rows of a tile.
pub const TILE: usize = 16;
/// Columns of the sketch of a row that the grouping works on.
const SKETCH: usize = 256;
/// Rounds of the grouping, and the share of the rows it learns the groups from.
const ROUNDS: usize = 4;
const LEARN_FROM: usize = 2;
/// Rounds that follow on the whole rows: the sketch names this many near groups for a row once, and the angle to their real
/// centres decides. The sketch alone puts rows of rare words into groups a step does not look at.
const EXACT_ROUNDS: usize = 3;
const NEAR: usize = 32;
/// Centres that are scored together, one lane each: enough sums at once that no addition waits for the one before it.
const LANES: usize = 64;
/// A table entry is `first tile << COUNT_BITS | tiles`.
const COUNT_BITS: u32 = 12;

/// Shape of a grouped head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupShape {
    /// Groups, a multiple of 256 up to 4,096.
    pub groups: usize,
    /// Rows that every step scores: the first ones of the token order.
    pub fixed: usize,
    /// Rows for the rare tokens the text used last, a tile each.
    pub recent: usize,
    /// Rows of the best groups that a step scores.
    pub listed: usize,
}

impl GroupShape {
    pub const DEFAULT: Self = Self { groups: 4096, fixed: 2048, recent: 2048, listed: 8192 };

    /// Rows a step scores.
    pub const fn scored(&self) -> usize {
        self.fixed + self.recent + self.listed
    }

    /// Tiles that hold any grouping of `vocab` rows: a group leaves at most 15 rows of its last tile empty.
    // TODO(rusty-bends-overhaul): sum over groups of ceil(rows / 16) + fixed / 16 <= max_tiles(vocab).
    pub fn max_tiles(&self, vocab: usize) -> Result<usize, String> {
        let list = TILE * 64;
        if !self.groups.is_multiple_of(256)
            || self.groups == 0
            || self.groups > 4096
            || !self.fixed.is_multiple_of(128)
            || !self.recent.is_multiple_of(list)
            || self.recent == 0
            || !self.listed.is_multiple_of(list)
            || self.listed == 0
            || self.listed > 8 * list
            || !self.scored().is_multiple_of(DRAFT_SAMP_BLK as usize)
            || vocab < 2 * self.scored()
        {
            return Err(format!("grouped draft head: {self:?} does not fit a vocabulary of {vocab}"));
        }
        let tiles = self.fixed / TILE + (vocab - self.fixed + self.groups * (TILE - 1)) / TILE;
        if tiles >= 1 << (31 - COUNT_BITS) {
            return Err(format!("grouped draft head: {tiles} tiles are more than a table entry can name"));
        }
        Ok(tiles)
    }
}

/// Byte ranges of the head's tables on the card, from the start of its own area.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupsPlan {
    pub shape: GroupShape,
    pub dim: u32,
    pub tiles: u32,
    pub total_bytes: u64,
}

/// The head's tables on the card.
#[derive(Clone, Copy, Debug)]
pub struct GroupsSpans {
    pub shape: GroupShape,
    pub dim: u32,
    pub tiles: u32,
    /// `[groups][dim]` FP8 centres, their BF16 scales, the BF16 tiles of every group, and the tile table.
    centres: Span,
    centre_scale: Span,
    counts: Span,
    table: Span,
    /// `[16 tiles][dim]` FP8 rows, and `[tiles][2][64]` tokens and scales.
    rows: Span,
    meta: Span,
}

impl GroupsPlan {
    pub fn new(shape: GroupShape, dim: u64, vocab: usize) -> Result<Self, String> {
        if dim == 0 || !dim.is_multiple_of(256) || dim > 8192 {
            return Err(format!("grouped draft head: width {dim} is not a multiple of 256 up to 8192"));
        }
        let mut plan = Self { shape, dim: dim as u32, tiles: shape.max_tiles(vocab)? as u32, total_bytes: 0 };
        plan.total_bytes = plan.parts().iter().map(|&(_, bytes)| bytes.next_multiple_of(4096)).sum();
        Ok(plan)
    }

    /// `(offset, bytes)` of every table, in the order of [`PackedGroups::parts`].
    // TODO(rusty-bends-overhaul): the parts are disjoint, 4 KiB aligned and end at or before `total_bytes`.
    pub fn parts(&self) -> [(u64, u64); 6] {
        let (k, d, t) = (self.shape.groups as u64, u64::from(self.dim), u64::from(self.tiles));
        let mut at = 0;
        [k * d, 2 * k, 2 * k, 4 * k, t * TILE as u64 * d, t * 512].map(|bytes| {
            let part = (at, bytes);
            at += bytes.next_multiple_of(4096);
            part
        })
    }

    pub fn bind(&self, base: Span) -> Result<GroupsSpans, String> {
        let [centres, centre_scale, counts, table, rows, meta] = self.parts().map(|(at, bytes)| base.subspan(at, bytes).map_err(|e| format!("grouped draft head: {e}")));
        Ok(GroupsSpans {
            shape: self.shape,
            dim: self.dim,
            tiles: self.tiles,
            centres: centres?,
            centre_scale: centre_scale?,
            counts: counts?,
            table: table?,
            rows: rows?,
            meta: meta?,
        })
    }
}

wide! {
    /// Adds `x` times every centre of a block to the block's sums: `block[p][lane]`.
    score_block(x: &[f32], block: &[[f32; LANES]]) -> [f32; LANES] {
        let mut sums = [0.0f32; LANES];
        for (&x, row) in x.iter().zip(block) {
            for (sum, &c) in sums.iter_mut().zip(row) {
                *sum += x * c;
            }
        }
        sums
    }
}

fn normalize(row: &mut [f32]) {
    let size = row.iter().map(|x| x * x).sum::<f32>().sqrt();
    if size > 0.0 {
        row.iter_mut().for_each(|x| *x /= size);
    }
}

/// The `N` nearest centres (by angle) of every row of `rows`, the nearest first; the lower number wins a tie.
fn nearest<const N: usize>(rows: &[f32], centres: &[f32], threads: usize) -> Result<Vec<[u32; N]>, String> {
    let blocks: Vec<Vec<[f32; LANES]>> = centres
        .chunks(SKETCH * LANES)
        .map(|part| (0..SKETCH).map(|p| std::array::from_fn(|lane| part.get(lane * SKETCH + p).copied().unwrap_or(0.0))).collect())
        .collect();
    let mut out = vec![[0u32; N]; rows.len() / SKETCH];
    // A block of 64 centres is 64 KiB. Reuse it for several rows
    // before moving on, without changing accumulation or tie order.
    const BATCH: usize = 16;
    par_rows_with_threads(&mut out, BATCH, threads, |i, to| {
        let mut best = [[(f32::NEG_INFINITY, 0); N]; BATCH];
        let batch = &rows[i * BATCH * SKETCH..][..to.len() * SKETCH];
        for (b, block) in blocks.iter().enumerate() {
            for (row, best) in batch.chunks_exact(SKETCH).zip(&mut best) {
                for (lane, &s) in score_block(row, block).iter().enumerate() {
                    let c = b * LANES + lane;
                    if s > best[N - 1].0 && c * SKETCH < centres.len() {
                        let at = best.partition_point(|b| b.0 >= s);
                        best.copy_within(at..N - 1, at + 1);
                        best[at] = (s, c as u32);
                    }
                }
            }
        }
        for (dst, scores) in to.iter_mut().zip(best) {
            *dst = scores.map(|b| b.1);
        }
    })?;
    Ok(out)
}

wide! {
    /// The product of two rows, in lanes that are added up at the end.
    dot(a: &[f32], b: &[f32]) -> f32 {
        let mut sums = [0.0f32; 32];
        for (a, b) in a.as_chunks::<32>().0.iter().zip(b.as_chunks::<32>().0) {
            for ((sum, a), b) in sums.iter_mut().zip(a).zip(b) {
                *sum += a * b;
            }
        }
        sums.iter().sum()
    }
}

/// Adds up every [`SKETCH`]-th column with fixed signs: it keeps the angles between rows roughly.
fn sketch(row: &[f32], sign: &[f32], to: &mut [f32]) {
    to.fill(0.0);
    row.iter().zip(sign).enumerate().for_each(|(c, (x, sign))| to[c % SKETCH] += x * sign);
    normalize(to);
}

/// The members of every group, in row order.
fn members(of: &[u32], groups: usize) -> Vec<Vec<u32>> {
    let mut out = vec![Vec::new(); groups];
    of.iter().enumerate().for_each(|(row, &g)| out[g as usize].push(row as u32));
    out
}

fn bf16_row(raw: &[u8], dim: usize, row: usize) -> impl Iterator<Item = f32> + '_ {
    raw[row * dim * 2..][..dim * 2].as_chunks::<2>().0.iter().map(|&b| bf16_to_f32(u16::from_le_bytes(b)))
}

/// The mean of the rows of a BF16 matrix, the same for any number of threads.
fn mean_row(raw: &[u8], dim: usize, threads: usize) -> Result<Vec<f32>, String> {
    let vocab = raw.len() / (dim * 2);
    let part = 1024;
    let mut sums = vec![0.0f64; vocab.div_ceil(part) * dim];
    par_rows_with_threads(&mut sums, dim, threads, |i, to| {
        for row in i * part..vocab.min((i + 1) * part) {
            bf16_row(raw, dim, row).zip(to.iter_mut()).for_each(|(x, to)| *to += f64::from(x));
        }
    })?;
    Ok((0..dim).map(|c| (sums.iter().skip(c).step_by(dim).sum::<f64>() / vocab as f64) as f32).collect())
}

/// Sorts the rows of a BF16 matrix into `groups` groups of similar direction (away from the mean row). The same matrix gives
/// the same groups on every host.
// TODO(rusty-bends-overhaul): every row gets one group below `groups`; the result depends on `raw` and `groups` alone.
#[cfg(test)]
fn group_rows(raw: &[u8], dim: usize, mean: &[f32], groups: usize) -> Result<Vec<u32>, String> {
    group_rows_with_threads(raw, dim, mean, groups, host_vision_threads().min(16))
}

/// Like [`group_rows`], bounded to at most `threads.clamp(1, 16)` simultaneous worker threads
/// (`threads == 1` executes strictly inline on the caller thread).
pub fn group_rows_with_threads(
    raw: &[u8],
    dim: usize,
    mean: &[f32],
    groups: usize,
    threads: usize,
) -> Result<Vec<u32>, String> {
    let vocab = raw.len() / (dim * 2);
    let sign: Vec<f32> = (0..dim as u32).map(|c| if crate::sampler::row_key(0x6772, 0x6f75, c) & 1 == 0 { 1.0 } else { -1.0 }).collect();
    let whole = |row: usize| -> Vec<f32> { bf16_row(raw, dim, row).zip(mean).map(|(x, mean)| x - mean).collect() };
    let mut rows = vec![0.0f32; vocab * SKETCH];
    par_rows_with_threads(&mut rows, SKETCH, threads, |row, to| sketch(&whole(row), &sign, to))?;
    let learn: Vec<f32> = if vocab / LEARN_FROM >= 8 * groups {
        rows.chunks(SKETCH).step_by(LEARN_FROM).flatten().copied().collect()
    } else {
        rows.clone()
    };
    let count = learn.len() / SKETCH;
    let mut centres: Vec<f32> = (0..groups).flat_map(|g| learn[g * count / groups * SKETCH..][..SKETCH].iter().copied()).collect();
    for _ in 0..ROUNDS {
        let of = members(nearest::<1>(&learn, &centres, threads)?.as_flattened(), groups);
        par_rows_with_threads(&mut centres, SKETCH, threads, |g, to| {
            if !of[g].is_empty() {
                to.fill(0.0);
                for &row in &of[g] {
                    learn[row as usize * SKETCH..][..SKETCH].iter().zip(to.iter_mut()).for_each(|(x, to)| *to += x);
                }
                normalize(to);
            }
        })?;
    }
    let mut of = nearest::<1>(&rows, &centres, threads)?.into_flattened();
    let mut real = vec![0.0f32; groups * dim];
    let mut near = Vec::new();
    for _ in 0..EXACT_ROUNDS {
        // (a group that lost its last row keeps its centre)
        let inside = members(&of, groups);
        par_rows_with_threads(&mut real, dim, threads, |g, to| {
            if !inside[g].is_empty() {
                to.fill(0.0);
                for &row in &inside[g] {
                    bf16_row(raw, dim, row as usize).zip(mean).zip(to.iter_mut()).for_each(|((x, mean), to)| *to += x - mean);
                }
                normalize(to);
            }
        })?;
        if near.is_empty() {
            par_rows_with_threads(&mut centres, SKETCH, threads, |g, to| sketch(&real[g * dim..][..dim], &sign, to))?;
            near = nearest::<NEAR>(&rows, &centres, threads)?;
        }
        par_rows_with_threads(&mut of, 1, threads, |row, to| {
            let x = whole(row);
            let mut best = f32::NEG_INFINITY;
            for &g in &near[row] {
                let s = dot(&x, &real[g as usize * dim..][..dim]);
                if s > best {
                    (best, to[0]) = (s, g);
                }
            }
        })?;
    }
    Ok(of)
}

/// The head's tables as the card reads them.
#[derive(Clone, Debug, PartialEq)]
pub struct PackedGroups {
    parts: [Vec<u8>; 6],
    /// The tile of every token's row.
    pub tile_of: Vec<u32>,
    /// Tiles in use; the plan holds room for any grouping.
    pub used_tiles: usize,
    /// Rows of the largest group.
    pub largest: usize,
}

impl PackedGroups {
    /// `(offset, bytes)` of every table in the head's area.
    pub fn parts(&self, plan: &GroupsPlan) -> impl Iterator<Item = (u64, &[u8])> {
        plan.parts().into_iter().zip(&self.parts).map(|((at, _), bytes)| (at, bytes.as_slice()))
    }
}

/// The FP8 scale of a row: a power of two.
fn row_scale(row: &[f32]) -> f32 {
    pow2_ceil(weight_scale_quotient(row.iter().fold(0.0f32, |m, x| m.max(x.abs()))).unwrap_or(MIN_WEIGHT_SCALE))
}

/// The FP8 code of every BF16 value.
fn code_table() -> Vec<u8> {
    (0..=u16::MAX).map(|b| f32_to_e4m3(bf16_to_f32(b))).collect()
}

/// The tiles of the rare tokens a text used last, the latest first.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecentTiles(Vec<u32>);

impl RecentTiles {
    /// Adds the next tokens of the text. Tokens of the fixed tiles are scored anyway and take no place.
    // TODO(rusty-bends-overhaul): at most `shape.recent / 16` tiles, each once, none of them fixed and all of them in `tile_of`.
    pub fn record(&mut self, tokens: &[i32], tile_of: &[u32], shape: GroupShape) {
        let (room, fixed) = (shape.recent / TILE, (shape.fixed / TILE) as u32);
        let mut seen = std::collections::HashSet::with_capacity(room);
        let new = tokens.iter().rev().filter_map(|&t| usize::try_from(t).ok().and_then(|t| tile_of.get(t)).copied());
        let tiles = new.chain(self.0.iter().copied()).filter(|&t| t >= fixed && seen.insert(t)).take(room).collect();
        self.0 = tiles;
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }

    /// The words the card reads: a tile each, -1 for an empty place.
    pub fn words(&self, shape: GroupShape) -> impl Iterator<Item = i32> + '_ {
        self.0.iter().map(|&t| t as i32).chain(std::iter::repeat(-1)).take(shape.recent / TILE)
    }
}

/// Lane of the scales and tokens of a tile's row, and of its sum in the score kernel; the three lanes after it repeat it.
const fn lane(row: usize) -> usize {
    16 * (row & 3) + 8 * ((row >> 2) & 1) + 4 * (row >> 3)
}

/// Place of group `g` in the tile table: the order of a converted BF16 vector.
const fn entry(g: usize) -> usize {
    64 * (2 * (g / 128) + (g & 1)) + (g % 128) / 2
}

/// Conservative checked upper bound on host RAM required while running [`pack_with_threads`]
/// (covering sketch/exact grouping scratch and final [`PackedGroups`] output buffers).
// TODO(rusty-bends-overhaul): never below peak anonymous host allocations inside `groups::pack_with_threads`.
pub fn pack_host_scratch_bytes(vocab: usize, plan: &GroupsPlan) -> Result<u64, String> {
    let v = vocab as u64;
    let d = u64::from(plan.dim);
    let g = plan.shape.groups as u64;
    let sketch = v
        .checked_mul(SKETCH as u64)
        .and_then(|x| x.checked_mul(4))
        .ok_or("grouped draft head scratch overflow (sketch)")?;
    let near = v
        .checked_mul(NEAR as u64)
        .and_then(|x| x.checked_mul(4))
        .ok_or("grouped draft head scratch overflow (near)")?;
    let real = g
        .checked_mul(d)
        .and_then(|x| x.checked_mul(4))
        .ok_or("grouped draft head scratch overflow (real)")?;
    let grouping_peak = sketch
        .checked_mul(2)
        .and_then(|x| x.checked_add(near))
        .and_then(|x| x.checked_add(real))
        .ok_or("grouped draft head scratch overflow (grouping)")?;
    let out_bytes = plan
        .total_bytes
        .checked_add(
            u64::from(plan.tiles)
                .checked_mul(TILE as u64)
                .and_then(|x| x.checked_mul(8))
                .ok_or("grouped draft head scratch overflow (scales)")?,
        )
        .and_then(|x| x.checked_add(v.checked_mul(8)?))
        .ok_or("grouped draft head scratch overflow (output)")?;
    Ok(grouping_peak.max(out_bytes))
}

/// Sorts and packs the rows of a BF16 output matrix `[vocab][dim]`. `order` names every token once, the most common first;
/// its first rows are the fixed ones.
// TODO(rusty-bends-overhaul): every token of `order` is stored in exactly one row, and that row's tile lies in the fixed part
// or in the table entry of its group.
pub fn pack(raw: &[u8], plan: &GroupsPlan, order: &[i32]) -> Result<PackedGroups, String> {
    pack_with_threads(raw, plan, order, host_vision_threads().min(16))
}

/// Like [`pack`], strictly bounded to at most `threads.clamp(1, 16)` simultaneous worker threads
/// (`threads == 1` executes inline with zero spawned OS threads).
pub fn pack_with_threads(
    raw: &[u8],
    plan: &GroupsPlan,
    order: &[i32],
    threads: usize,
) -> Result<PackedGroups, String> {
    pack_measured(raw, plan, order, threads, || {})
}

fn pack_measured(
    raw: &[u8],
    plan: &GroupsPlan,
    order: &[i32],
    threads: usize,
    grouped: impl FnOnce(),
) -> Result<PackedGroups, String> {
    let (dim, vocab, shape) = (plan.dim as usize, order.len(), plan.shape);
    let mut seen = vec![false; vocab];
    for &id in order {
        let slot = usize::try_from(id).ok().and_then(|id| seen.get_mut(id)).ok_or_else(|| format!("grouped draft head: token {id} of {vocab}"))?;
        if std::mem::replace(slot, true) {
            return Err(format!("grouped draft head: token {id} twice"));
        }
    }
    if raw.len() != vocab * dim * 2 || shape.max_tiles(vocab)? != plan.tiles as usize {
        return Err(format!("grouped draft head: {} bytes for {vocab} rows of {dim}", raw.len()));
    }
    let mean = mean_row(raw, dim, threads)?;
    let of = group_rows_with_threads(raw, dim, &mean, shape.groups, threads)?;
    grouped();
    let mut groups = vec![Vec::new(); shape.groups];
    order[shape.fixed..].iter().for_each(|&id| groups[of[id as usize] as usize].push(id));

    // The token of every stored row, and the tiles of every group.
    let mut ids = order[..shape.fixed].to_vec();
    let mut table = vec![0u8; shape.groups * 4];
    let mut counts = Vec::with_capacity(shape.groups * 2);
    for (g, rows) in groups.iter().enumerate() {
        let (first, tiles) = (ids.len() / TILE, rows.len().div_ceil(TILE));
        if tiles >= 1 << COUNT_BITS {
            return Err(format!("grouped draft head: a group of {} rows", rows.len()));
        }
        table[entry(g) * 4..][..4].copy_from_slice(&((first as u32) << COUNT_BITS | tiles as u32).to_le_bytes());
        counts.extend_from_slice(&f32_to_bf16_rne(tiles as f32).to_le_bytes());
        ids.extend_from_slice(rows);
        ids.resize((first + tiles) * TILE, -1);
    }
    let used_tiles = ids.len() / TILE;
    let mut tile_of = vec![0u32; vocab];
    ids.iter().enumerate().filter(|(_, id)| **id >= 0).for_each(|(row, &id)| tile_of[id as usize] = (row / TILE) as u32);
    if used_tiles > plan.tiles as usize {
        return Err(format!("grouped draft head: {used_tiles} tiles in room for {}", plan.tiles));
    }

    // (the scales come first: a row over a power of two is a BF16 value again, so its codes come from a table)
    let table_of = code_table();
    let coded = |rows: usize, row_of: &(dyn Fn(usize, &mut [f32]) + Sync), exact: bool| -> Result<(Vec<u8>, Vec<f32>), String> {
        let mut scale = vec![0.0f32; rows];
        par_rows_with_threads(&mut scale, 1, threads, |i, to| {
            let mut row = vec![0.0f32; dim];
            row_of(i, &mut row);
            to[0] = row_scale(&row);
        })?;
        let mut out = vec![0u8; rows * dim];
        par_rows_with_threads(&mut out, dim, threads, |i, to| {
            let mut row = vec![0.0f32; dim];
            row_of(i, &mut row);
            let share = 1.0 / scale[i];
            for (x, to) in row.iter().zip(to) {
                *to = if exact { table_of[((x * share).to_bits() >> 16) as usize] } else { f32_to_e4m3(x * share) };
            }
        })?;
        Ok((out, scale))
    };
    let (centres, centre_scale) = coded(shape.groups, &|g, to| {
        for &id in &groups[g] {
            bf16_row(raw, dim, id as usize).zip(&mean).zip(to.iter_mut()).for_each(|((x, mean), to)| *to += x - mean);
        }
        let share = 1.0 / groups[g].len().max(1) as f32;
        to.iter_mut().for_each(|x| *x *= share);
    }, false)?;

    let (rows, scale) = coded(ids.len(), &|i, to| {
        if ids[i] >= 0 {
            bf16_row(raw, dim, ids[i] as usize).zip(to).for_each(|(x, to)| *to = x);
        }
    }, true)?;
    let mut meta = vec![0u8; used_tiles * 512];
    par_rows_with_threads(&mut meta, 512, threads, |t, to| {
        for row in 0..TILE {
            for at in lane(row)..lane(row) + 4 {
                to[4 * at..][..4].copy_from_slice(&ids[t * TILE + row].to_le_bytes());
                to[256 + 4 * at..][..4].copy_from_slice(&scale[t * TILE + row].to_le_bytes());
            }
        }
    })?;
    Ok(PackedGroups {
        parts: [centres, centre_scale.iter().flat_map(|&s| f32_to_bf16_rne(s).to_le_bytes()).collect(), counts, table, rows, meta],
        tile_of,
        used_tiles,
        largest: groups.iter().map(Vec::len).max().unwrap_or(0),
    })
}

const PICK_PIN: [u8; 48] = pin("51cfe63eb020128e7ff228f9b434c1a44a7b08381b7e3182c42e08a9f4ac326c8bf76520dccb2353ade92a6f4173af21");
const LIST_PIN: [u8; 48] = pin("848e5aec4f088090bee33f742b10923f6896329f7e87a59999ac9aa1992e65ad2b8d1ead41e8d8037597cc885ae14cc3");
const SCORE_PIN: [u8; 48] = pin("9069bd840ab67c018605cd476b507e3f3fd61872800d3cb6094fa2f83e77f190087f1b44541168eab4006d6a3505be8b");

/// Whether no output (from operand `inputs` on) lies on another operand.
fn outputs_apart(t: &[Tensor], inputs: usize) -> bool {
    (inputs..t.len()).all(|o| (0..o).all(|i| !t[o].buffer.overlaps(t[i].buffer)))
}

// TODO(rusty-bends-overhaul): the three validators accept exactly the shapes the kernels index: bits [1][4][64], a list of
// 64 n <= 512 tiles, V = 16 (fixed + recent + listed) scores, and no output on another operand.
fn validate_pick(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let ([raw, scale, counts, bits], &[budget]) = (t, scalars) else { return Err(PacketError::Job) };
    let k = raw.size[0];
    let ok = k > 0 && k <= 4096 && k.is_multiple_of(128)
        && raw.size == [k, 1, 1, 1, 1] && scale.size == raw.size && counts.size == raw.size
        && bits.size == [64, 4, 1, 1, 1] && budget > 0 && budget <= 512
        && space.base == [0; 5] && space.grid == [1; 5] && outputs_apart(t, 3);
    if ok { Ok(()) } else { Err(PacketError::Job) }
}

fn validate_list(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let ([bits, table, list], []) = (t, scalars) else { return Err(PacketError::Job) };
    let (k, n) = (table.size[0], list.size[0]);
    let ok = bits.size == [64, 4, 1, 1, 1] && k > 0 && k <= 4096 && k.is_multiple_of(128) && table.size == [k, 1, 1, 1, 1]
        && n > 0 && n <= 512 && n.is_multiple_of(64) && list.size == [n, 1, 1, 1, 1]
        && space.base == [0; 5] && space.grid == [1; 5] && outputs_apart(t, 2);
    if ok { Ok(()) } else { Err(PacketError::Job) }
}

fn validate_score(t: &[Tensor], scalars: &[u32], space: &IndexSpace) -> Result<(), PacketError> {
    let ([h, act, w, meta, recent, list, logits, ids], &[fixed]) = (t, scalars) else { return Err(PacketError::Job) };
    let (c, tiles, r, n, v) = (h.size[0], meta.size[2], recent.size[0], list.size[0], logits.size[0]);
    let ok = c > 0 && c <= 8192 && c.is_multiple_of(256) && h.size == [c, 1, 1, 1, 1] && act.size == [64, 1, 1, 1, 1]
        && tiles > 0 && w.size == [c, tiles.saturating_mul(TILE as u32), 1, 1, 1] && meta.size == [64, 2, tiles, 1, 1]
        && n > 0 && list.size == [n, 1, 1, 1, 1] && r > 0 && recent.size == [r, 1, 1, 1, 1] && fixed <= tiles && fixed.is_multiple_of(8)
        && Some(v) == fixed.checked_add(r).and_then(|p| p.checked_add(n)).and_then(|p| p.checked_mul(TILE as u32)) && v.is_multiple_of(128)
        && logits.size == [v, 1, 1, 1, 1] && ids.size == logits.size
        && space.base == [0; 5] && space.grid == [v / 128, 1, 1, 1, 1] && outputs_apart(t, 6);
    if ok { Ok(()) } else { Err(PacketError::Job) }
}

fn pinned_pick() -> Result<Pinned, String> {
    Ok(Pinned {
        file: "draft_group_pick_gaudi2.o",
        spec: KernelSpec {
            text_sha384: PICK_PIN,
            operands: &[Operand::Input(Element::Bf16), Operand::Input(Element::Bf16), Operand::Input(Element::Bf16), Operand::Output(Element::I32)],
            scalar_words: 1,
            validate: validate_pick,
        },
        scalars: &[],
        space: space_1d(1)?,
    })
}

fn pinned_list() -> Result<Pinned, String> {
    Ok(Pinned {
        file: "draft_group_list_gaudi2.o",
        spec: KernelSpec {
            text_sha384: LIST_PIN,
            operands: &[Operand::Input(Element::I32), Operand::Input(Element::I32), Operand::Output(Element::I32)],
            scalar_words: 0,
            validate: validate_list,
        },
        scalars: &[],
        space: space_1d(1)?,
    })
}

fn pinned_score(scored: u32) -> Result<Pinned, String> {
    Ok(Pinned {
        file: "draft_group_score_gaudi2.o",
        spec: KernelSpec {
            text_sha384: SCORE_PIN,
            operands: &[
                Operand::Input(Element::Fp8_143),
                Operand::Input(Element::F32),
                Operand::Input(Element::Fp8_143),
                Operand::Input(Element::I32),
                Operand::Input(Element::I32),
                Operand::Input(Element::I32),
                Operand::Output(Element::Bf16),
                Operand::Output(Element::I32),
            ],
            scalar_words: 1,
            validate: validate_score,
        },
        scalars: &[],
        space: space_1d(scored / 128)?,
    })
}

const PICKED_BYTES: u64 = 4 * 256;

/// Scratch bytes of one step's head and sampler.
pub fn scratch_bytes(shape: GroupShape, searched: bool) -> Result<u64, String> {
    let v = shape.scored() as u64;
    let own = [2 * shape.groups as u64, PICKED_BYTES, 4 * (shape.listed / TILE) as u64, 2 * v, 4 * v];
    Ok(own.iter().map(|b| b.next_multiple_of(CACHE_LINE)).sum::<u64>() + draft_sampler_scratch_bytes(v as u32, 1, false, searched)?)
}

/// Emits the grouped head and the shared sampler of one row: from the normalized FP8 state `h` and its scale to the token in
/// `token`. `recent` holds the words of [`RecentTiles`]. Returns the last node.
#[allow(clippy::too_many_arguments)]
pub fn emit(
    head: &GroupsSpans,
    [h, act_scale]: [Span; 2],
    recent: Span,
    ctrl: Span,
    token: Span,
    scratch: Span,
    step_off: u32,
    role: u32,
    searched: bool,
    after: &[usize],
    nodes: &mut Vec<Node>,
    reuse: &mut Vec<Span>,
    mut launch: impl FnMut(&Pinned, &[Tensor], &[u32]) -> Result<Launch, String>,
) -> Result<usize, String> {
    let (k, n, v) = (head.shape.groups as u32, (head.shape.listed / TILE) as u32, head.shape.scored() as u32);
    if scratch.bytes() < scratch_bytes(head.shape, searched)? {
        return Err(format!("grouped draft head: {} scratch bytes", scratch.bytes()));
    }
    let mut at = 0;
    let mut take = |bytes: u64| {
        let span = scratch.subspan(at, bytes).map_err(|e| format!("grouped draft head: {e}"));
        at += bytes.next_multiple_of(CACHE_LINE);
        span
    };
    let (raw, bits, list) = (take(2 * u64::from(k))?, take(PICKED_BYTES)?, take(4 * u64::from(n))?);
    let (logits, ids) = (take(2 * u64::from(v))?, take(4 * u64::from(v))?);
    let sampler = scratch.subspan(at, draft_sampler_scratch_bytes(v, 1, false, searched)?).map_err(|e| format!("grouped draft head: {e}"))?;
    let dense = |span: Span, size: &[u32]| Tensor::dense(span, size).map_err(|e| format!("grouped draft head {size:?}: {e}"));

    let g = direct_dense::fp8_nk_by(direct_dense::ROUTED_COLUMNS, 1, head.dim, k, [h, head.centres, raw]).map_err(|e| format!("grouped draft head: centres: {e:?}"))?;
    nodes.push(Node { op: Operation::Gemm(g), after: after.to_vec() });
    let then = |op: Launch, nodes: &mut Vec<Node>| {
        let after = vec![nodes.len() - 1];
        nodes.push(Node { op: Operation::Tpc(op), after });
    };
    let pick = launch(&pinned_pick()?, &[dense(raw, &[k])?, dense(head.centre_scale, &[k])?, dense(head.counts, &[k])?, dense(bits, &[64, 4])?], &[n])?;
    then(pick, nodes);
    let listed = launch(&pinned_list()?, &[dense(bits, &[64, 4])?, dense(head.table, &[k])?, dense(list, &[n])?], &[])?;
    then(listed, nodes);
    let score = launch(
        &pinned_score(v)?,
        &[
            dense(h, &[head.dim])?,
            dense(act_scale, &[64])?,
            dense(head.rows, &[head.dim, head.tiles * TILE as u32])?,
            dense(head.meta, &[64, 2, head.tiles])?,
            dense(recent, &[(head.shape.recent / TILE) as u32])?,
            dense(list, &[n])?,
            dense(logits, &[v])?,
            dense(ids, &[v])?,
        ],
        &[(head.shape.fixed / TILE) as u32],
    )?;
    then(score, nodes);
    let scored = nodes.len() - 1;
    emit_draft_sample_nodes(v, 1, logits, None, Some(ids), ctrl, token, sampler, step_off, role, searched, &[scored], nodes, reuse, launch)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows around a few directions, so that there is something to group.
    fn matrix(vocab: usize, dim: usize) -> Vec<u8> {
        let noise = |a: usize, b: usize| (crate::sampler::row_key(7, a as u32, b as u32) % 2001) as f32 / 1000.0 - 1.0;
        (0..vocab)
            .flat_map(|r| (0..dim).map(move |c| (r, c)))
            .flat_map(|(r, c)| f32_to_bf16_rne(noise(1 + r % 97, c) + 0.3 * noise(1000 + r, c)).to_le_bytes())
            .collect()
    }

    #[test]
    fn every_token_has_one_row_and_its_group_names_that_row() {
        let (vocab, dim) = (8192, 256);
        let shape = GroupShape { groups: 256, fixed: 1024, recent: 1024, listed: 1024 };
        let plan = GroupsPlan::new(shape, dim as u64, vocab).unwrap();
        let raw = matrix(vocab, dim);
        let order: Vec<i32> = (0..vocab as i32).map(|i| i ^ 1).collect();
        let packed = pack(&raw, &plan, &order).unwrap();
        assert!(packed == pack(&raw, &plan, &order).unwrap(), "two packs of one matrix");
        assert!(packed.used_tiles <= plan.tiles as usize);
        let word = |part: usize, at: usize| i32::from_le_bytes(packed.parts[part][4 * at..][..4].try_into().unwrap());
        let id = |row: usize| word(5, 128 * (row / TILE) + lane(row % TILE));
        let scale = |row: usize| f32::from_bits(word(5, 128 * (row / TILE) + 64 + lane(row % TILE)) as u32);
        let mut row_of = vec![None; vocab];
        for row in 0..packed.used_tiles * TILE {
            if id(row) < 0 {
                continue;
            }
            assert!(row_of[id(row) as usize].replace(row).is_none(), "token {} twice", id(row));
            // the stored codes are the row's values
            let want: Vec<f32> = bf16_row(&raw, dim, id(row) as usize).collect();
            for (c, want) in want.iter().enumerate() {
                let got = crate::fp8::e4m3_to_f32(packed.parts[4][row * dim + c]) * scale(row);
                assert!((got - want).abs() <= want.abs() / 16.0 + scale(row) * 0.02, "token {} column {c}: {got} for {want}", id(row));
            }
        }
        assert!(row_of.iter().all(Option::is_some));
        assert_eq!((0..shape.fixed).map(id).collect::<Vec<_>>(), order[..shape.fixed]);
        assert!(row_of.iter().zip(&packed.tile_of).all(|(row, &tile)| row.unwrap() / TILE == tile as usize));
        // the table entries cover the tiles behind the fixed ones once, in order
        let mut next = shape.fixed / TILE;
        for g in 0..shape.groups {
            let e = word(3, entry(g)) as usize;
            assert_eq!(e >> COUNT_BITS, next);
            next += e & ((1 << COUNT_BITS) - 1);
        }
        assert_eq!(next, packed.used_tiles);
        // tokens of one direction share groups: far fewer groups per direction than with random groups
        let of = group_rows(&raw, dim, &mean_row(&raw, dim, host_vision_threads().min(16)).unwrap(), shape.groups).unwrap();
        let mut pairs: Vec<_> = of.iter().enumerate().map(|(r, &g)| (r % 97, g)).collect();
        pairs.sort_unstable();
        pairs.dedup();
        assert!(pairs.len() < 4 * 256, "{} pairs of a direction and a group", pairs.len());
    }

    #[test]
    fn a_bf16_value_over_a_power_of_two_has_the_code_of_the_table() {
        let table = code_table();
        for scale in [1.0f32, 0.5, 2.0f32.powi(-9), 8.0] {
            for x in (0..=u16::MAX).map(bf16_to_f32).filter(|x| x.is_normal() && (x / scale).is_normal()) {
                assert_eq!(table[((x * (1.0 / scale)).to_bits() >> 16) as usize], f32_to_e4m3(x * (1.0 / scale)), "{x} over {scale}");
            }
        }
    }

    /// Load time of a head of real size (made-up rows): `cargo test --release -- --ignored grouping_time --nocapture`.
    #[test]
    #[ignore = "takes seconds in a release build and minutes in a debug one"]
    fn grouping_time() {
        let (vocab, dim) = (262_144, 3072);
        let raw: Vec<u8> = (0..vocab * dim).flat_map(|i| f32_to_bf16_rne(((i as u32).wrapping_mul(2_654_435_761) >> 20) as f32 / 4096.0 - 0.5).to_le_bytes()).collect();
        let plan = GroupsPlan::new(GroupShape::DEFAULT, dim as u64, vocab).unwrap();
        let start = std::time::Instant::now();
        let mean = mean_row(&raw, dim, host_vision_threads().min(16)).unwrap();
        eprintln!("mean {:.2} s", start.elapsed().as_secs_f32());
        group_rows(&raw, dim, &mean, plan.shape.groups).unwrap();
        eprintln!("mean and groups {:.2} s", start.elapsed().as_secs_f32());
        pack(&raw, &plan, &(0..vocab as i32).collect::<Vec<_>>()).unwrap();
        eprintln!("and a whole pack {:.2} s", start.elapsed().as_secs_f32());
    }

    #[test]
    fn the_latest_rare_tokens_of_a_text_keep_a_place() {
        let shape = GroupShape { groups: 256, fixed: 1024, recent: 1024, listed: 1024 };
        let tile_of: Vec<u32> = (0..8192).map(|t| t / 16).collect();
        let row = |tile: i32| tile * 16 + 5;
        let words = |r: &RecentTiles| r.words(shape).collect::<Vec<_>>();
        let mut one = RecentTiles::default();
        assert_eq!(words(&one), vec![-1; 64]);
        // fixed tokens, a repeated token and tokens outside the vocabulary take no place
        one.record(&[3, row(100), row(63), row(200), row(100), row(201), -1, 9000], &tile_of, shape);
        assert_eq!(words(&one)[..4], [201, 100, 200, -1]);
        // tokens in parts or at once: the same places, the oldest leave first
        let text: Vec<i32> = (0..300).map(|i| row(64 + (i * 37) % 90)).collect();
        let (mut all, mut parts) = (RecentTiles::default(), RecentTiles::default());
        all.record(&text, &tile_of, shape);
        text.chunks(7).for_each(|t| parts.record(t, &tile_of, shape));
        assert_eq!(all, parts);
        assert_eq!(words(&all)[0], text[299] / 16);
        assert!(words(&all).iter().all(|&t| t >= 64) && words(&all).iter().collect::<std::collections::BTreeSet<_>>().len() == 64);
        all.clear();
        assert_eq!(words(&all), vec![-1; 64]);
    }

    #[test]
    fn plans_refuse_shapes_the_kernels_cannot_index() {
        let ok = GroupShape::DEFAULT;
        let plan = GroupsPlan::new(ok, 5632, 262_144).unwrap();
        assert!(plan.parts().windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0 && w[1].0 % 4096 == 0));
        assert!(plan.parts()[5].0 + plan.parts()[5].1 <= plan.total_bytes);
        assert!(plan.total_bytes < 1_900_000_000);
        for bad in [GroupShape { groups: 4100, ..ok }, GroupShape { groups: 8192, ..ok }, GroupShape { listed: 16384, ..ok }, GroupShape { fixed: 100, ..ok }, GroupShape { recent: 0, ..ok }, GroupShape { recent: 512, ..ok }] {
            assert!(GroupsPlan::new(bad, 5632, 262_144).is_err(), "{bad:?}");
        }
        assert!(GroupsPlan::new(ok, 5632, 20_000).is_err());
        assert!(GroupsPlan::new(ok, 5600, 262_144).is_err());
        assert!((0..4096).map(entry).collect::<std::collections::BTreeSet<_>>().into_iter().eq(0..4096));
    }

    #[test]
    fn batched_nearest_preserves_scores_ties_and_partial_blocks() {
        let input = |n| (0..n * SKETCH).map(|i| ((i * 17 % 37) as f32 - 18.0) / 31.0).collect::<Vec<_>>();
        let mut rows = input(35);
        rows[..SKETCH].fill(0.0);
        let centres = input(135);
        let mut expected = Vec::new();
        for row in rows.chunks_exact(SKETCH) {
            let mut scores: Vec<_> = centres.chunks_exact(SKETCH).enumerate().map(|(i, centre)| {
                let dot = row.iter().zip(centre).fold(0.0f32, |s, (x, c)| s + x * c);
                (dot, i as u32)
            }).collect();
            scores.sort_by(|a,b| b.0.partial_cmp(&a.0).unwrap());
            expected.push(std::array::from_fn(|i| scores[i].1));
        }
        assert_eq!(nearest::<NEAR>(&rows, &centres, 3).unwrap(), expected);
        assert_eq!(nearest::<1>(&rows, &centres, 1).unwrap(), expected.iter().map(|r| [r[0]]).collect::<Vec<_>>());
    }

    #[test]
    fn pack_with_threads_matches_across_budgets_and_bounds_scratch() {
        let shape = GroupShape { groups: 256, fixed: 1024, recent: 1024, listed: 1024 };
        let vocab = 6144usize;
        let dim = 256usize;
        let plan = GroupsPlan::new(shape, dim as u64, vocab).unwrap();
        let raw: Vec<u8> = (0..vocab * dim)
            .flat_map(|i| {
                let v = (((i as u32).wrapping_mul(2_654_435_761) >> 20) as f32 / 4096.0) - 0.5;
                f32_to_bf16_rne(v).to_le_bytes()
            })
            .collect();
        let order: Vec<i32> = (0..vocab as i32).collect();
        let p1 = pack_with_threads(&raw, &plan, &order, 1).unwrap();
        let p2 = pack_with_threads(&raw, &plan, &order, 2).unwrap();
        let p10 = pack_with_threads(&raw, &plan, &order, 10).unwrap();
        assert_eq!(p1, p2);
        assert_eq!(p1, p10);
        let scratch = pack_host_scratch_bytes(vocab, &plan).unwrap();
        let out_total: u64 = p1.parts.iter().map(|v| v.len() as u64).sum();
        assert!(scratch >= out_total, "scratch {scratch} < packed output {out_total}");
    }
}

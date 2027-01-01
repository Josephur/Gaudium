//! SRAM-resident half-split gathered sparse attention core for wide Qwen4 prompt tiles (`#687`).
//!
//! Replaces the single-shot HBM `qsa_gatherp` (1.06 GiB kg + 1.06 GiB vg per layer at `T = 512`)
//! with a pipelined `B = 8`-row loop whose gathered keys, gathered values, selected-block index
//! scratch, packed queries and softmax probabilities stay inside on-chip SRAM via the shared
//! [`crate::engine::direct_pages::joint::Places`] carver (`35.14 MiB` total, 0 B co-resident during
//! prompt core launches).
//!
//! Half-split pipeline per tile `i = 0 .. T / 8` (`p = i % 2`, 24 TPC cores = `B * NS = 8 * 3`):
//!   - `gather_k(i)`: writes SRAM `q2`, `kg`, `sel_idx` (uses `ranks` from `qsa_selectr`/`rs`);
//!     overlaps `pv(i - 1)` reading `vg`.
//!   - `qk(i)` (16 MME products): reads SRAM `q2`, `kg`; writes single-assignment HBM `scores[i]`.
//!   - `gather_v(i)`: reads SRAM `sel_idx`; writes SRAM `vg`; overlaps `qk(i)` reading `kg`.
//!   - `soft(i)` (`qsa_sp_softmaxp`, `T = 8`, `coff = 8 * i`): reads HBM `scores[i]`; writes
//!     double-buffered SRAM `P[p]` and HBM `stats[i]`.
//!   - `pv(i)` (8 MME products): reads SRAM `P[p]`, `vg`; writes single-assignment HBM `ao_part[i]`;
//!     overlaps `gather_k(i + 1)` writing `kg`.
//! After all tiles finish, a single `qsa_sp_outp` launch normalizes HBM `ao_part` + `stats` -> `ao`.
//!
//! Every arithmetic operation, reduction order, mask and VPERM slot matches the HBM gathered path
//! bit for bit across dense/sparse rows, BF16/FP8 weights, BF16/FP8 values, and 1..=256 4K chunks.
use super::super::{
    planner::{BUDGET, RATIO},
    values, wide_prompt,
};
use super::*;
use crate::engine::direct_pages::joint::Places;
use g2cf_exec::{
    packets::PacketError,
    tpc::{
        Element::{Bf16, Fp8_143, F32, I32},
        IndexSpace, KernelSpec,
        Operand::{self, Input, Output},
    },
};
use g2cf_mme_desc::BLayout;

/// Off-switch for SRAM-resident split QSA gather (`1` or unset = on, `0` = HBM gather fallback).
pub(super) const ENV: &str = "GAUDIUM_Q4_DIRECT_SRAM_GATHER";

/// Query rows per SRAM tile (`B = 8`, `NS = 3` -> 24 TPC cores).
pub(in super::super) const TILE_ROWS: u64 = 8;
/// Minimum wide prompt tile width that uses SRAM-resident split gather (`T >= 256`).
/// Tail tiles (`T = 128`) run at most once per prompt (< 0.3% of long-context prefill) and keeping
/// them on HBM gather saves ~522 shared command pages so all in-place reply fronts fit in 128 MiB.
pub(in super::super) const MIN_ROWS: u64 = 256;

/// Maximum reach depth (positions) that uses SRAM-resident split gather: `SHORT_CTX` (`262,144`,
/// matching the bit-plane `qsa_selectrs` ceiling and covering every context through 256K plus the
/// `256K` front of 1M loads). Longer reaches (`> 262,144`, e.g. `256K..1M` in 1M loads) stay on
/// HBM gather so per-group bitmap scanning never slows down beyond 256K.
const SHORT_CTX: u64 = 65_536 * RATIO;

/// Pure plan-time admission check by tile geometry and reach depth.
// TODO(proof #1217): admits_reach holds only for prompt-only non-in-place wide tiles with
// rows >= MIN_ROWS, rows % TILE_ROWS == 0, and until <= SHORT_CTX.
pub(in super::super) const fn admits_reach(rows: u64, prompt_only: bool, in_place: bool, until: u64) -> bool {
    prompt_only && !in_place && rows >= MIN_ROWS && rows.is_multiple_of(TILE_ROWS) && until <= SHORT_CTX
}

/// Whether `p` is an eligible wide prompt plan for SRAM-resident split gather.
pub(in super::super) fn admits(p: &RowsPlan) -> bool {
    p.prompt_only && p.rows >= MIN_ROWS && p.rows.is_multiple_of(TILE_ROWS)
}
const SLICES: u64 = 3;
const SLOTS: u64 = ((BUDGET / RATIO + 1) * RATIO).next_multiple_of(128);
const WIDTH: u64 = 256;
const QUERIES: u64 = 8;
const HEADS: u64 = 2;
/// Cache-line-padded `i32` stride per `(slice, row)` in `sel_idx` (`192 * 4 = 768 B = 3 * 256 B`,
/// covering `RS = ceil(513 / 3) = 171` exact ranks with zero L1D false sharing across 24 cores).
const SEL_IDX_STRIDE: u64 = 192;

const KG_BYTES: u64 = WIDTH * SLOTS * HEADS * TILE_ROWS * 2;
const VG_BYTES: u64 = (HEADS * WIDTH) * SLOTS * TILE_ROWS * 2;
const SEL_IDX_BYTES: u64 = SEL_IDX_STRIDE * SLICES * TILE_ROWS * 4;
const Q2_BYTES: u64 = WIDTH * QUERIES * HEADS * TILE_ROWS * 2;
const P_BYTES: u64 = SLOTS * QUERIES * HEADS * TILE_ROWS * 2;

const SINGLE_PARTS: [u64; 4] = [KG_BYTES, VG_BYTES, SEL_IDX_BYTES, Q2_BYTES];
const PING_PARTS: [u64; 1] = [P_BYTES];
const PING_PLACES: u64 = 2;

const PART_KG: usize = 0;
const PART_VG: usize = 1;
const PART_SEL_IDX: usize = 2;
const PART_Q2: usize = 3;
const PART_P: usize = 0;

type Check = fn(&[Tensor], &[u32], &IndexSpace) -> std::result::Result<(), PacketError>;

const SELECT: (&str, [u8; 48]) = (
    "qsa_selectr_gaudi2.o",
    abi::pin("bb34a4dc38052b3b21b64e74cd75c610b24ff0da1ea73c527022d8c80323367ccaffe88babdfbdfaee3144b5a89c8180"),
);
const SELECT_SHORT: (&str, [u8; 48]) = (
    "qsa_selectrs_gaudi2.o",
    abi::pin("f647cc3fb9d2efa52d29c869fec8b36ada928c70c5b5d38f222cbdf460c0dc14f8ab25cea730316b060d715488747057"),
);

const GATHER_K: (&str, [u8; 48]) = (
    "qsa_gatherk_gaudi2.o",
    abi::pin("28c38c945ac91602ee4ccf83b9bdf818f9c707b9f92bdf225ef2bc70e438394039cbc523f2016e3b7660eec39e0c683a"),
);
const GATHER_V: (&str, [u8; 48]) = (
    "qsa_gatherv_gaudi2.o",
    abi::pin("2755c360135f3c703595188adcf7de667b932691b74b7f9c3b6cb4aacb2e565649f3d8cf33150c0bca10a14853a0023b"),
);

const SELECT_OPS: &[Operand] = &[Input(F32), Input(I32), Input(I32), Output(I32), Output(I32), Output(I32)];
const GATHER_K_OPS: &[Operand] = &[
    Input(Bf16), Input(Bf16), Input(I32), Input(I32), Input(I32),
    Output(Bf16), Output(Bf16), Output(I32),
];
const GATHER_V_OPS: &[Operand] = &[Input(Bf16), Input(I32), Input(I32), Output(Bf16)];
const GATHER_V8_OPS: &[Operand] = &[Input(Fp8_143), Input(I32), Input(I32), Output(Bf16)];

/// Whether SRAM-resident split QSA gather is enabled by environment (`1` or unset = true, `0` = false).
pub(super) fn enabled() -> Result<bool> {
    match std::env::var(ENV) {
        Err(std::env::VarError::NotPresent) => Ok(true),
        Ok(v) if v.trim() == "1" => Ok(true),
        Ok(v) if v.trim() == "0" => Ok(false),
        Ok(v) => Err(format!("{ENV} expects 0 or 1, got {v:?}").into()),
        Err(e) => Err(format!("{ENV}: {e}").into()),
    }
}

/// Exact SRAM bytes required by the split gather core (`35.14 MiB`), or `None` if `free - co_resident`
/// cannot fit both the single-buffered `[kg, vg, sel_idx, q2]` place and the 2-place ping-pong `P`.
///
/// Callers pass `co_resident = 0` for standalone prompt core launches (narrow decode steps never run
/// concurrently with wide prompt cores) and refuse/fall back at plan time when `None` is returned.
// TODO(proof #1217): when Some(bytes) is returned, bytes <= free - co_resident and every
// carved SRAM buffer is cache-line aligned, pairwise disjoint, and inside bytes.
pub(in super::super) fn budget(free: u64, co_resident: u64) -> Option<u64> {
    let avail = free.checked_sub(co_resident)?;
    let single = Places::bytes(SINGLE_PARTS, 1)?;
    let rest = avail.checked_sub(single)?;
    let n = Places::fit(rest, PING_PARTS, PING_PLACES, PING_PLACES)?;
    single.checked_add(Places::bytes(PING_PARTS, n)?)
}

/// Total SRAM bytes required by this pipeline (`36,849,664 B` = `35.14 MiB`).
pub(super) fn required_bytes() -> u64 {
    budget(u64::MAX, 0).expect("constant SRAM gather sizes fit u64")
}

/// Whether `file` is one of the split SRAM gather kernels.
#[cfg(test)]
pub(super) fn is_kernel(file: &str) -> bool {
    [SELECT.0, SELECT_SHORT.0, GATHER_K.0, GATHER_V.0, values::GATHER_V8.0].contains(&file)
}

fn select_space(rows: u32) -> IndexSpace {
    replay::split([rows, 1], [replay::row_box(rows), 1])
}

fn tile_gather_space() -> IndexSpace {
    replay::boxes([TILE_ROWS as u32, SLICES as u32], [1, 1])
}

fn tile_softmax_space() -> IndexSpace {
    let rows = (HEADS * QUERIES * TILE_ROWS) as u32;
    replay::split([rows, 1], [rows.div_ceil(replay::CORES), 1])
}

/// Pure scalar/shape decision for `qsa_selectr` / `qsa_selectrs`: verifies block budget,
/// score-group/word counts, and (when `short_only`) `all * RATIO <= SHORT_CTX`.
// TODO(proof #1217): when true, blocks == BUDGET / RATIO, groups == ceil(all / 512),
// words == ceil(all / 2048), and short_only => all * RATIO <= SHORT_CTX.
pub(in super::super) const fn select_bounds_valid(
    blocks: u32,
    all: u32,
    groups: u32,
    words: u32,
    short_only: bool,
) -> bool {
    if (blocks as u64) != BUDGET / RATIO || all == 0 || !all.is_multiple_of(1024) {
        return false;
    }
    if groups != all.div_ceil(512) || words != all.div_ceil(2048) {
        return false;
    }
    if short_only && (all as u64) * RATIO > SHORT_CTX {
        return false;
    }
    true
}

/// Pure scalar/shape decision for `qsa_gatherk`: verifies tile slice `[coff, coff + b) ⊆ [0, t_qb)`,
/// cache chunk geometry `[0, nch * KV_CHUNK)`, bitmap word count `nbw`, and `sel_idx` stride
/// `SEL_IDX_STRIDE >= ceil((nblk + 1) / ns)`.
// TODO(proof #1217): when true, coff % b == 0, coff + b <= t_qb, 1 <= nch <= 256,
// planes == HEADS * nch, chunk == 1 << lc == KV_CHUNK, nbw == ceil(nch * KV_CHUNK / 8192),
// and (nblk + 1).div_ceil(ns) <= SEL_IDX_STRIDE.
#[allow(clippy::too_many_arguments)]
pub(in super::super) const fn gather_k_bounds_valid(
    t_qb: u32,
    b: u32,
    coff: u32,
    nblk: u32,
    ns: u32,
    lc: u32,
    width: u32,
    chunk: u32,
    planes: u32,
    nbw: u32,
) -> bool {
    if (b as u64) != TILE_ROWS || (ns as u64) != SLICES || (nblk as u64) != BUDGET / RATIO {
        return false;
    }
    if (nblk as u64 + 1).div_ceil(ns as u64) > SEL_IDX_STRIDE {
        return false;
    }
    let Some(shifted) = 1u32.checked_shl(lc) else {
        return false;
    };
    if shifted != chunk || (chunk as u64) != KV_CHUNK || (width as u64) != WIDTH {
        return false;
    }
    let nch = planes / HEADS as u32;
    if nch == 0 || nch > 256 || planes != (HEADS as u32) * nch {
        return false;
    }
    if !coff.is_multiple_of(b) {
        return false;
    }
    let Some(end) = coff.checked_add(b) else {
        return false;
    };
    if end > t_qb {
        return false;
    }
    (nbw as u64) == ((nch as u64) * KV_CHUNK).div_ceil(8192)
}

/// Maximum wide prompt tile rows admitted by SRAM split gather (`WIDE_ROWS` max = 512).
const MAX_WIDE_ROWS: u32 = 512;

/// Pure scalar/shape decision for `qsa_gatherv` / `qsa_gathervv8`: verifies tile geometry,
/// aligned tile row offset `[coff, coff + b) ⊆ [0, min(MAX_WIDE_ROWS, nch * KV_CHUNK)]`, and
/// V-cache chunk bounds `[0, nch * KV_CHUNK)` so every V row read stays in bounds and every VPERM
/// store stays inside `vg {512, SLOTS, B}`.
// TODO(proof #1217): when true, b == TILE_ROWS, coff % b == 0, coff + b <= MAX_WIDE_ROWS,
// coff + b <= nch * KV_CHUNK, ns == SLICES, nblk == BUDGET / RATIO, 1 <= nch <= 256,
// planes == HEADS * nch, chunk == 1 << lc == KV_CHUNK, width == WIDTH,
// and (nblk + 1).div_ceil(ns) <= SEL_IDX_STRIDE.
#[allow(clippy::too_many_arguments)]
pub(in super::super) const fn gather_v_bounds_valid(
    b: u32,
    coff: u32,
    nblk: u32,
    ns: u32,
    lc: u32,
    width: u32,
    chunk: u32,
    planes: u32,
) -> bool {
    if (b as u64) != TILE_ROWS || (ns as u64) != SLICES || (nblk as u64) != BUDGET / RATIO {
        return false;
    }
    if (nblk as u64 + 1).div_ceil(ns as u64) > SEL_IDX_STRIDE {
        return false;
    }
    let Some(shifted) = 1u32.checked_shl(lc) else {
        return false;
    };
    if shifted != chunk || (chunk as u64) != KV_CHUNK || (width as u64) != WIDTH {
        return false;
    }
    let nch = planes / HEADS as u32;
    if nch == 0 || nch > 256 || planes != (HEADS as u32) * nch {
        return false;
    }
    if !coff.is_multiple_of(b) {
        return false;
    }
    let Some(end) = coff.checked_add(b) else {
        return false;
    };
    end <= MAX_WIDE_ROWS && (end as u64) <= (nch as u64) * KV_CHUNK
}

/// Pure byte-slice decision for a single-assignment tile partition `[tile * step, (tile + 1) * step) ⊆ [0, total]`.
// TODO(proof #1217): when Some((off, len)) is returned, len == step, off == tile * step,
// off + len <= total, and distinct tile indices produce disjoint ranges.
pub(in super::super) const fn tile_byte_slice(tile: u64, tiles: u64, step: u64, total: u64) -> Option<(u64, u64)> {
    if tile >= tiles || step == 0 {
        return None;
    }
    let Some(off) = tile.checked_mul(step) else {
        return None;
    };
    let Some(end) = off.checked_add(step) else {
        return None;
    };
    if end > total {
        return None;
    }
    Some((off, step))
}

fn select_fits(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([scores, cur, cur_big, mask, bits, _], &[0, 0, blocks]) = (a, s) else { return Err(PacketError::Job) };
    let ([all, rows, ..], [_, groups, ..], [_, words, ..]) = (scores.size, mask.size, bits.size);
    let whole = select_bounds_valid(blocks, all, groups, words, false) && cur.buffer == cur_big.buffer;
    if !whole || !wide_prompt::is_wide_rows(u64::from(rows)) || *g != select_space(rows) {
        return Err(PacketError::Job);
    }
    abi::check_views(a, SELECT_OPS, &[&[all, rows], &[1], &[1], &[64, groups, rows], &[64, words, rows], &[64, words, rows]])
}

fn short_select_fits(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([scores, cur, cur_big, mask, bits, _], &[0, 0, blocks]) = (a, s) else { return Err(PacketError::Job) };
    let ([all, rows, ..], [_, groups, ..], [_, words, ..]) = (scores.size, mask.size, bits.size);
    let whole = select_bounds_valid(blocks, all, groups, words, true) && cur.buffer == cur_big.buffer;
    if !whole || !wide_prompt::is_wide_rows(u64::from(rows)) || *g != select_space(rows) {
        return Err(PacketError::Job);
    }
    abi::check_views(a, SELECT_OPS, &[&[all, rows], &[1], &[1], &[64, groups, rows], &[64, words, rows], &[64, words, rows]])
}

fn gather_k_fits(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([_, kcache, qbm, _, _, _, _, _], &[t_qb, b, coff, nblk, ns, lc]) = (a, s) else {
        return Err(PacketError::Job);
    };
    let [width, chunk, planes, ..] = kcache.size;
    let nbw = qbm.size[1];
    let whole = gather_k_bounds_valid(t_qb, b, coff, nblk, ns, lc, width, chunk, planes, nbw)
        && wide_prompt::is_wide_rows(u64::from(t_qb))
        && *g == tile_gather_space();
    if !whole {
        return Err(PacketError::Job);
    }
    abi::check_views(a, GATHER_K_OPS, &[
        &[WIDTH as u32, QUERIES as u32 * t_qb, HEADS as u32],
        &[WIDTH as u32, chunk, planes],
        &[64, nbw, b],
        &[64, nbw, b],
        &[1],
        &[WIDTH as u32, QUERIES as u32, HEADS as u32 * b],
        &[WIDTH as u32, SLOTS as u32, HEADS as u32 * b],
        &[SEL_IDX_STRIDE as u32, ns, b],
    ])
}

fn gather_v_fits<const CODES: bool>(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([vcache, ..], &[b, coff, nblk, ns, lc]) = (a, s) else {
        return Err(PacketError::Job);
    };
    let [width, chunk, planes, ..] = vcache.size;
    let whole = gather_v_bounds_valid(b, coff, nblk, ns, lc, width, chunk, planes)
        && *g == tile_gather_space();
    if !whole {
        return Err(PacketError::Job);
    }
    let ops = if CODES { GATHER_V8_OPS } else { GATHER_V_OPS };
    abi::check_views(a, ops, &[
        &[WIDTH as u32, chunk, planes],
        &[SEL_IDX_STRIDE as u32, ns, b],
        &[1],
        &[(HEADS * WIDTH) as u32, SLOTS as u32, b],
    ])
}

/// What a graph node inside an attention core means for SRAM-resident split gather.
pub(super) enum Node {
    Select,
    Gather,
    Product,
    Skip,
}

/// Classifies `n` when SRAM-resident split gather handles the wide prompt tile's attention core.
pub(super) fn node<'n>(n: &NodeIoView<'n>) -> Option<(&'n str, Node)> {
    [
        ("_qsa_select", Node::Select),
        ("_qsa_gather", Node::Gather),
        ("_qk", Node::Product),
        ("_qsa_soft", Node::Skip),
        ("_pv", Node::Product),
        ("_qsa_out", Node::Skip),
    ]
    .into_iter()
    .find_map(|(end, kind)| Some((n.name.strip_suffix(end)?, kind)))
}

/// Outputs of lowering one attention layer's SRAM-resident split gather core.
pub(super) struct Lowered {
    pub(super) ops: Vec<Work>,
    pub(super) labels: Vec<String>,
    /// Explicit WAR/WAW edges `(from, to)` indexed relative to `ops[0]`.
    pub(super) edges: Vec<(usize, usize)>,
    /// Disjoint SRAM spans rewritten across tiles.
    pub(super) reuse: Vec<Span>,
}

/// Adds the split SRAM gather kernels (`qsa_selectr`/`rs`, `qsa_gatherk`, `qsa_gatherv`/`vv8`) to
/// `lib` during host planning so `Pair` staging has every authenticated object ready.
pub(super) fn add_kernels(lib: &mut Library, p: &RowsPlan, dir: &Path) -> Result<()> {
    if !admits(p) {
        return Ok(());
    }
    let [model, scratch, id_lines, storage] = step_spans(p, ROUTE_ARENA)?;
    let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?.backing();
    let b = p.bind_on_chip(model, scratch, Some(sram))?;
    let bound = Bound { p, b, odd: false, id_lines, prefill_commit: false };
    let reach = Reach { until: p.max_ctx.min(SHORT_CTX), in_place: false, behind: false };
    let seq = bound.lower_reach(storage, reach)?;
    for core in seq.split(p, true)?.iter().filter(|part| part.core) {
        lib.add(core.ops, dir)?;
    }
    lib.authenticate(rows::Rows::new(p.rows.min(8).try_into()?)?)?;
    Ok(())
}

impl Bound<'_> {
    /// Whether this lowering should use SRAM-resident split gather for non-in-place wide prompt cores.
    pub(super) fn uses_sram_gather(&self, reach: Reach) -> Result<bool> {
        if !admits_reach(self.p.rows, self.p.prompt_only, reach.in_place, reach.until) {
            return Ok(false);
        }
        let Some(sram) = self.b.sram() else {
            return Ok(false);
        };
        if budget(sram.bytes(), 0).is_none() {
            return Ok(false);
        }
        enabled()
    }

    /// Lowers `L{l}_qsa_select` with `-DRANKS` into `L{l}_qbm#raw` for the SRAM split gather core.
    pub(super) fn sram_select(&self, n: &NodeIoView<'_>, layer: &str) -> Result<Work> {
        let Work::Kernel(p, own, scalars) = self.kernel(n)? else {
            return Err("qsa_select is not a TPC kernel".into());
        };
        let rows = u32::try_from(self.p.rows)?;
        let nbw = u32::try_from(self.p.max_ctx.div_ceil(8192))?;
        let ranks_span = self.t(&RowsPlan::fp8_raw(&format!("{layer}_qbm")))?;
        let ranks = Tensor::dense(ranks_span, &[64, nbw, rows])?;
        let mut args = own;
        args.push(ranks);
        let ((file, text_sha384), validate): (_, Check) = if self.p.max_ctx <= SHORT_CTX {
            (SELECT_SHORT, short_select_fits)
        } else {
            (SELECT, select_fits)
        };
        let spec = KernelSpec { text_sha384, operands: SELECT_OPS, scalar_words: scalars.len(), validate };
        in_place::launch(Program { file, spec, scalars: &[], space: p.space }, args, scalars)
    }

    /// Lowers the entire gathered sparse attention body (`gather_k`, `qk`, `gather_v`, `soft`, `pv`
    /// over `T / 8` SRAM-pipelined tiles, followed by one HBM `qsa_sp_outp`) for `layer`.
    // TODO(proof #1217): every tile covers B=8 disjoint rows of [0, T), every SRAM buffer
    // is carved via Places with explicit WAR/WAW edges from all prior users, and single-assignment
    // HBM scores/stats/ao_part slices partition the full tensors disjointly.
    pub(super) fn sram_gather_core(&self, n: &NodeIoView<'_>, layer: &str) -> Result<Lowered> {
        let sram = self.b.sram().ok_or("sram_gather_core without SRAM span")?;
        let need = budget(sram.bytes(), 0).ok_or("insufficient SRAM for split QSA gather")?;
        let single_bytes = Places::bytes(SINGLE_PARTS, 1).ok_or("single SRAM parts overflow")?;
        let ping_bytes = Places::bytes(PING_PARTS, PING_PLACES).ok_or("ping-pong SRAM parts overflow")?;
        if single_bytes + ping_bytes != need {
            return Err("inconsistent SRAM gather layout".into());
        }
        let mut single = Places::cut(sram.subspan(0, single_bytes)?, SINGLE_PARTS, 1)?;
        let mut ping = Places::cut(sram.subspan(single_bytes, ping_bytes)?, PING_PARTS, PING_PLACES)?;
        let reuse: Vec<Span> = single.reuse().chain(ping.reuse()).collect();

        let t = self.p.rows;
        let tiles = t / TILE_ROWS;
        let [t_u32, b_u32, nblk_u32, ns_u32, lc_u32] =
            [t, TILE_ROWS, BUDGET / RATIO, SLICES, KV_CHUNK.ilog2() as u64].map(|v| v as u32);
        let nch = u32::try_from(self.p.max_ctx / KV_CHUNK)?;
        let nbw = u32::try_from(self.p.max_ctx.div_ceil(8192))?;
        let fp8_v = codes(n);

        let at = |field: &str| self.t(&format!("{layer}_{field}"));
        let qb_span = at("qb")?;
        let kcache_span = at("kcache")?;
        let vcache_span = at("vcache")?;
        let qbm_span = at("qbm")?;
        let ranks_span = self.t(&RowsPlan::fp8_raw(&format!("{layer}_qbm")))?;
        let cursor_span = self.t("cursor")?;
        let scores_span = at("scores")?;
        let stats_span = at("stats")?;
        let ao_part_span = self.t(&RowsPlan::fp8_raw(&format!("{layer}_ao_part")))?;
        let ao_span = at("ao")?;

        let qb = Tensor::dense(qb_span, &[WIDTH as u32, QUERIES as u32 * t_u32, HEADS as u32])?;
        let kcache = Tensor::dense(kcache_span, &[WIDTH as u32, KV_CHUNK as u32, HEADS as u32 * nch])?;
        let vcache = Tensor::dense(vcache_span, &[WIDTH as u32, KV_CHUNK as u32, HEADS as u32 * nch])?;
        let cursor = Tensor::dense(cursor_span, &[1])?;

        let kg_span = single.span(0, PART_KG);
        let vg_span = single.span(0, PART_VG);
        let sel_idx_span = single.span(0, PART_SEL_IDX);
        let q2_span = single.span(0, PART_Q2);

        let kg_tensor = Tensor::dense(kg_span, &[WIDTH as u32, SLOTS as u32, HEADS as u32 * b_u32])?;
        let vg_tensor = Tensor::dense(vg_span, &[(HEADS * WIDTH) as u32, SLOTS as u32, b_u32])?;
        let sel_idx_tensor = Tensor::dense(sel_idx_span, &[SEL_IDX_STRIDE as u32, ns_u32, b_u32])?;
        let q2_tensor = Tensor::dense(q2_span, &[WIDTH as u32, QUERIES as u32, HEADS as u32 * b_u32])?;

        let gather_k_prog = Program {
            file: GATHER_K.0,
            spec: KernelSpec {
                text_sha384: GATHER_K.1,
                operands: GATHER_K_OPS,
                scalar_words: 6,
                validate: gather_k_fits,
            },
            scalars: &[],
            space: tile_gather_space(),
        };
        let (v_file, v_hash, v_ops, v_val): (&'static str, [u8; 48], &'static [Operand], Check) = if fp8_v {
            (values::GATHER_V8.0, values::GATHER_V8.1, GATHER_V8_OPS, gather_v_fits::<true>)
        } else {
            (GATHER_V.0, GATHER_V.1, GATHER_V_OPS, gather_v_fits::<false>)
        };
        let gather_v_prog = Program {
            file: v_file,
            spec: KernelSpec { text_sha384: v_hash, operands: v_ops, scalar_words: 5, validate: v_val },
            scalars: &[],
            space: tile_gather_space(),
        };
        let soft_base = wide_prompt::contract("gaudium_qsa_sp_softmax", t, self.p.max_ctx)
            .ok_or("no wide_prompt contract for gaudium_qsa_sp_softmax")?;
        let soft_prog = Program { scalars: &[], space: tile_softmax_space(), ..soft_base };
        let out_prog = wide_prompt::contract("gaudium_qsa_sp_out", t, self.p.max_ctx)
            .ok_or("no wide_prompt contract for gaudium_qsa_sp_out")?;

        let qbm_row_bytes = 64 * u64::from(nbw) * 4;
        let q2_batch_bytes = WIDTH * QUERIES * 2;
        let kg_batch_bytes = WIDTH * SLOTS * 2;
        let score_batch_bytes = SLOTS * QUERIES * 4;
        let stat_batch_bytes = 64 * 2 * QUERIES * 4;
        let p_row_bytes = SLOTS * (HEADS * QUERIES) * 2;
        let vg_row_bytes = (HEADS * WIDTH) * SLOTS * 2;
        let ao_row_bytes = (HEADS * WIDTH) * (HEADS * QUERIES) * 4;

        let mut ops = Vec::with_capacity(tiles as usize * 27 + 1);
        let mut labels = Vec::with_capacity(tiles as usize * 27 + 1);
        let mut edges = Vec::new();
        let (mut gk_n, mut qk_n, mut gv_n, mut sf_n, mut pv_n) = (0usize, 0usize, 0usize, 0usize, 0usize);

        for tile in 0..tiles {
            let coff = (tile * TILE_ROWS) as u32;
            let p_place = (tile % PING_PLACES) as usize;
            let p_span = ping.span(p_place, PART_P);
            let p_tensor = Tensor::dense(p_span, &[SLOTS as u32, QUERIES as u32, HEADS as u32 * b_u32])?;

            let (qbm_off, qbm_len) = tile_byte_slice(tile, tiles, TILE_ROWS * qbm_row_bytes, qbm_span.bytes())
                .ok_or("qbm tile out of range")?;
            let (ranks_off, ranks_len) = tile_byte_slice(tile, tiles, TILE_ROWS * qbm_row_bytes, ranks_span.bytes())
                .ok_or("ranks tile out of range")?;
            let (scores_off, scores_len) = tile_byte_slice(tile, tiles, HEADS * TILE_ROWS * score_batch_bytes, scores_span.bytes())
                .ok_or("scores tile out of range")?;
            let (stats_off, stats_len) = tile_byte_slice(tile, tiles, HEADS * TILE_ROWS * stat_batch_bytes, stats_span.bytes())
                .ok_or("stats tile out of range")?;
            let qbm_tile = Tensor::dense(qbm_span.subspan(qbm_off, qbm_len)?, &[64, nbw, b_u32])?;
            let ranks_tile = Tensor::dense(ranks_span.subspan(ranks_off, ranks_len)?, &[64, nbw, b_u32])?;
            let scores_tile_span = scores_span.subspan(scores_off, scores_len)?;
            let stats_tile_span = stats_span.subspan(stats_off, stats_len)?;

            // 1. gather_k(tile): writes q2, kg, sel_idx (overlaps pv(tile - 1) reading vg).
            let gk_idx = ops.len();
            single.write(0, PART_Q2, gk_idx, &mut edges);
            single.write(0, PART_KG, gk_idx, &mut edges);
            single.write(0, PART_SEL_IDX, gk_idx, &mut edges);
            ops.push(in_place::launch(
                gather_k_prog,
                vec![qb, kcache, qbm_tile, ranks_tile, cursor, q2_tensor, kg_tensor, sel_idx_tensor],
                vec![t_u32, b_u32, coff, nblk_u32, ns_u32, lc_u32],
            )?);
            labels.push(format!("{layer}_qsa_gather_{gk_n}"));
            gk_n += 1;

            // 2. qk(tile): 16 MME products reading SRAM q2 + kg, writing HBM scores_tile.
            for bt in 0..HEADS * TILE_ROWS {
                let q2_sub = q2_span.subspan(bt * q2_batch_bytes, q2_batch_bytes)?;
                let kg_sub = kg_span.subspan(bt * kg_batch_bytes, kg_batch_bytes)?;
                let sc_sub = scores_tile_span.subspan(bt * score_batch_bytes, score_batch_bytes)?;
                let g = Fp32Gemm::new(
                    QUERIES as u32,
                    WIDTH as u32,
                    SLOTS as u32,
                    BLayout::Nk,
                    Bf16Matrix::new(q2_sub.address(), q2_sub.bytes(), WIDTH as u32),
                    Bf16Matrix::new(kg_sub.address(), kg_sub.bytes(), WIDTH as u32),
                    Fp32Matrix::new(sc_sub.address(), sc_sub.bytes(), SLOTS as u32),
                )
                .map_err(|e| format!("{layer}_qk_{qk_n}: {e}"))?;
                let qk_idx = ops.len();
                single.read(0, PART_Q2, qk_idx);
                single.read(0, PART_KG, qk_idx);
                ops.push(Work::Matrix(Operation::Fp32(g)));
                labels.push(format!("{layer}_qk_{qk_n}"));
                qk_n += 1;
            }

            // 3. gather_v(tile): reads SRAM sel_idx, writes SRAM vg (overlaps qk(tile)).
            let gv_idx = ops.len();
            single.read(0, PART_SEL_IDX, gv_idx);
            single.write(0, PART_VG, gv_idx, &mut edges);
            ops.push(in_place::launch(
                gather_v_prog,
                vec![vcache, sel_idx_tensor, cursor, vg_tensor],
                vec![b_u32, coff, nblk_u32, ns_u32, lc_u32],
            )?);
            labels.push(format!("{layer}_qsa_gather_{}", tiles as usize + gv_n));
            gv_n += 1;

            // 4. soft(tile): reads HBM scores_tile, writes SRAM P[p_place] + HBM stats_tile.
            let sf_idx = ops.len();
            ping.write(p_place, PART_P, sf_idx, &mut edges);
            let scores_tile = Tensor::dense(scores_tile_span, &[SLOTS as u32, QUERIES as u32, HEADS as u32 * b_u32])?;
            let stats_tile = Tensor::dense(stats_tile_span, &[64, 2, QUERIES as u32, HEADS as u32 * b_u32])?;
            ops.push(in_place::launch(
                soft_prog,
                vec![scores_tile, cursor, p_tensor, stats_tile],
                vec![b_u32, coff, nblk_u32],
            )?);
            labels.push(format!("{layer}_qsa_soft_{sf_n}"));
            sf_n += 1;

            // 5. pv(tile): 8 MME products reading SRAM P[p_place] + vg, writing HBM ao_part.
            for r in 0..TILE_ROWS {
                let p_sub = p_span.subspan(r * p_row_bytes, p_row_bytes)?;
                let vg_sub = vg_span.subspan(r * vg_row_bytes, vg_row_bytes)?;
                let (ao_off, ao_len) = tile_byte_slice(tile * TILE_ROWS + r, t, ao_row_bytes, ao_part_span.bytes())
                    .ok_or("ao_part row out of range")?;
                let ao_sub = ao_part_span.subspan(ao_off, ao_len)?;
                let g = Fp32Gemm::new(
                    (HEADS * QUERIES) as u32,
                    SLOTS as u32,
                    (HEADS * WIDTH) as u32,
                    BLayout::Kn,
                    Bf16Matrix::new(p_sub.address(), p_sub.bytes(), SLOTS as u32),
                    Bf16Matrix::new(vg_sub.address(), vg_sub.bytes(), (HEADS * WIDTH) as u32),
                    Fp32Matrix::new(ao_sub.address(), ao_sub.bytes(), (HEADS * WIDTH) as u32),
                )
                .map_err(|e| format!("{layer}_pv_{pv_n}: {e}"))?;
                let pv_idx = ops.len();
                ping.read(p_place, PART_P, pv_idx);
                single.read(0, PART_VG, pv_idx);
                ops.push(Work::Matrix(Operation::Fp32(g)));
                labels.push(format!("{layer}_pv_{pv_n}"));
                pv_n += 1;
            }
        }

        // 6. One final qsa_sp_outp over all T rows (identical to HBM gather).
        let out_args = vec![
            Tensor::dense(ao_part_span, &[(HEADS * WIDTH) as u32, (HEADS * QUERIES) as u32, t_u32])?,
            Tensor::dense(stats_span, &[64, 2, QUERIES as u32, HEADS as u32 * t_u32])?,
            cursor,
            Tensor::dense(ao_span, &[WIDTH as u32, QUERIES as u32 * t_u32, HEADS as u32])?,
        ];
        ops.push(Work::kernel(out_prog, out_args)?);
        labels.push(format!("{layer}_qsa_out"));

        Ok(Lowered { ops, labels, edges, reuse })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_fits_stock_and_full_sram_and_refuses_short_sram() {
        let need = required_bytes();
        // 17 MiB kg + 17 MiB vg + 18 KiB sel_idx + 64 KiB q2 + 2 * 544 KiB P = 36,849,664 B (~35.14 MiB)
        assert_eq!(need, 36_849_664);
        assert!(need < (41 << 20));
        // Fits both stock (~41.9 MiB) and full (48 MiB) SRAM with 0 co-resident bytes.
        assert_eq!(budget(41_900_000, 0), Some(need));
        assert_eq!(budget(48 << 20, 0), Some(need));
        // Refuses at plan time when free - co_resident < need.
        assert_eq!(budget(need - 1, 0), None);
        assert_eq!(budget(48 << 20, (48 << 20) - need + 1), None);
        assert_eq!(budget(48 << 20, 49 << 20), None);
    }

    #[test]
    fn plain_number_bounds_decisions_accept_valid_and_reject_out_of_range() {
        // select_bounds_valid
        assert!(select_bounds_valid(512, 65_536, 128, 32, true));
        assert!(!select_bounds_valid(512, 65_536 + 1024, 130, 33, true));
        assert!(select_bounds_valid(512, 262_144, 512, 128, false));
        assert!(!select_bounds_valid(256, 65_536, 128, 32, true));
        assert!(!select_bounds_valid(512, 0, 0, 0, false));

        // gather_k_bounds_valid
        assert!(gather_k_bounds_valid(512, 8, 0, 512, 3, 12, 256, 4096, 128, 32));
        assert!(gather_k_bounds_valid(512, 8, 504, 512, 3, 12, 256, 4096, 128, 32));
        assert!(!gather_k_bounds_valid(512, 8, 512, 512, 3, 12, 256, 4096, 128, 32));
        assert!(!gather_k_bounds_valid(512, 8, 4, 512, 3, 12, 256, 4096, 128, 32));
        assert!(!gather_k_bounds_valid(512, 8, u32::MAX, 512, 3, 12, 256, 4096, 128, 32));
        assert!(!gather_k_bounds_valid(512, 8, 0, 512, 3, 12, 256, 4096, 0, 0));
        assert!(!gather_k_bounds_valid(512, 8, 0, 512, 3, 12, 256, 4096, 514, 129));
        assert!(!gather_k_bounds_valid(512, 8, 0, 512, 3, 12, 256, 4096, 128, 31));

        // gather_v_bounds_valid (including #1395 coff validation across BF16 and V8)
        assert!(gather_v_bounds_valid(8, 0, 512, 3, 12, 256, 4096, 2));
        assert!(gather_v_bounds_valid(8, 504, 512, 3, 12, 256, 4096, 2));
        assert!(gather_v_bounds_valid(8, 0, 512, 3, 12, 256, 4096, 128));
        assert!(gather_v_bounds_valid(8, 504, 512, 3, 12, 256, 4096, 512));
        assert!(!gather_v_bounds_valid(8, 4096, 512, 3, 12, 256, 4096, 2));
        assert!(!gather_v_bounds_valid(8, 512, 512, 3, 12, 256, 4096, 2));
        assert!(!gather_v_bounds_valid(8, 4, 512, 3, 12, 256, 4096, 2));
        assert!(!gather_v_bounds_valid(8, u32::MAX, 512, 3, 12, 256, 4096, 2));
        assert!(!gather_v_bounds_valid(8, 0, 512, 3, 12, 256, 4096, 0));
        assert!(!gather_v_bounds_valid(8, 0, 512, 3, 12, 256, 4096, 514));
        assert!(!gather_v_bounds_valid(8, 0, 512, 3, 12, 256, 4096, 127));
        assert!(!gather_v_bounds_valid(8, 0, 512, 3, 13, 256, 4096, 128));

        // tile_byte_slice
        assert_eq!(tile_byte_slice(0, 64, 4096, 64 * 4096), Some((0, 4096)));
        assert_eq!(tile_byte_slice(63, 64, 4096, 64 * 4096), Some((63 * 4096, 4096)));
        assert_eq!(tile_byte_slice(64, 64, 4096, 64 * 4096), None);
        assert_eq!(tile_byte_slice(63, 64, 4096, 64 * 4096 - 1), None);
        assert_eq!(tile_byte_slice(1, 2, u64::MAX, u64::MAX), None);

        // wide_softmax_slice_valid
        assert!(wide_prompt::wide_softmax_slice_valid(512, 0, 512, 512, 8));
        assert!(wide_prompt::wide_softmax_slice_valid(8, 0, 512, 512, 8));
        assert!(wide_prompt::wide_softmax_slice_valid(8, 504, 512, 512, 8));
        assert!(!wide_prompt::wide_softmax_slice_valid(8, 512, 512, 512, 8));
        assert!(!wide_prompt::wide_softmax_slice_valid(8, 4, 512, 512, 8));
        assert!(!wide_prompt::wide_softmax_slice_valid(512, 8, 512, 512, 8));
        assert!(!wide_prompt::wide_softmax_slice_valid(8, u32::MAX, 512, 512, 8));
        // admits_reach: depth gate at SHORT_CTX (262,144)
        assert!(admits_reach(512, true, false, 65_536));
        assert!(admits_reach(512, true, false, SHORT_CTX));
        assert!(!admits_reach(512, true, false, SHORT_CTX + 1));
        assert!(!admits_reach(512, true, false, 1 << 20));
        assert!(!admits_reach(512, true, true, 32_768));
        assert!(!admits_reach(128, true, false, 65_536));
        assert!(!admits_reach(512, false, false, 65_536));
    }

    #[test]
    fn gather_v_validator_rejects_out_of_range_coff_for_bf16_and_fp8v() -> Result<()> {
        // Regression test for #1395: 4,096-position V cache (planes=2, nch=1), B=8, nblk=512,
        // NS=3, lc=12 must reject coff=4096 (and misaligned / >=512 / overflowing coff) for both
        // BF16 and FP8 V8 builds while accepting aligned in-range offsets [0, 504].
        let mut hbm = Arena::hbm(0x1001_6000_0000_0000, 64 << 20)?;
        let vcache_bf16 = Tensor::dense(hbm.persistent(256 * 4096 * 2 * 2, CACHE_LINE)?, &[256, 4096, 2])?;
        let vcache_v8 = Tensor::dense(hbm.persistent(256 * 4096 * 2, CACHE_LINE)?, &[256, 4096, 2])?;
        let sel_idx = Tensor::dense(hbm.persistent(SEL_IDX_BYTES, CACHE_LINE)?, &[SEL_IDX_STRIDE as u32, 3, 8])?;
        let cursor = Tensor::dense(hbm.persistent(CACHE_LINE, CACHE_LINE)?.subspan(0, 4)?, &[1])?;
        let vg = Tensor::dense(hbm.persistent(VG_BYTES, CACHE_LINE)?, &[512, SLOTS as u32, 8])?;
        let space = tile_gather_space();
        let bf16_args = [vcache_bf16, sel_idx, cursor, vg];
        let v8_args = [vcache_v8, sel_idx, cursor, vg];
        for ok_coff in [0u32, 8, 504] {
            assert!(gather_v_fits::<false>(&bf16_args, &[8, ok_coff, 512, 3, 12], &space).is_ok());
            assert!(gather_v_fits::<true>(&v8_args, &[8, ok_coff, 512, 3, 12], &space).is_ok());
        }
        for bad_coff in [4u32, 512, 4096, u32::MAX] {
            assert!(gather_v_fits::<false>(&bf16_args, &[8, bad_coff, 512, 3, 12], &space).is_err());
            assert!(gather_v_fits::<true>(&v8_args, &[8, bad_coff, 512, 3, 12], &space).is_err());
        }
        Ok(())
    }

    #[test]
    fn sram_gather_lowers_cleanly_with_valid_war_waw_edges_across_widths_and_contexts() -> Result<()> {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let fp8_v = crate::model_spec::ModelSpec { fp8_values: true, ..spec.clone() };
        for (label, s) in [("bf16", &spec), ("bf16_fp8v", &fp8_v)] {
            // T=128 stays on HBM gather to preserve shared command pages for in-place reply fronts.
            let p128 = RowsPlan::build_wide_prompt_ctx(s, 128, 65_536)?;
            assert!(!admits(&p128));
            let [model, scratch, id_lines, storage] = step_spans(&p128, ROUTE_ARENA)?;
            let sram = Arena::sram(48 << 20)?.backing();
            let b128 = p128.bind_on_chip(model, scratch, Some(sram))?;
            assert!(b128.sram().is_none());
            let seq128 = Bound { p: &p128, b: b128, odd: false, id_lines, prefill_commit: false }
                .lower_reach(storage, Reach::whole(&p128))?;
            assert!(seq128.core_reuse.is_empty());

            for (t, ctx, packed) in [(256, 65_536, false), (512, 262_144, false), (512, 1 << 20, true)] {
                let p = if packed {
                    RowsPlan::build_wide_prompt_packed(s, t, ctx)?
                } else {
                    RowsPlan::build_wide_prompt_ctx(s, t, ctx)?
                };
                let [model, scratch, id_lines, storage] = step_spans(&p, ROUTE_ARENA)?;
                let sram = Arena::sram(48 << 20)?.backing();
                let b = p.bind_on_chip(model, scratch, Some(sram))?;
                assert_eq!(b.sram().map(Span::bytes), Some(required_bytes()));
                // Beyond SHORT_CTX (1M whole reach), plan falls back to HBM gather cleanly.
                if ctx > SHORT_CTX {
                    let whole_seq = Bound { p: &p, b, odd: false, id_lines, prefill_commit: false }
                        .lower_reach(storage, Reach::whole(&p))?;
                    assert!(whole_seq.core_reuse.is_empty(), "{label} 1M whole reach uses HBM gather");
                }
                let reach = Reach { until: ctx.min(SHORT_CTX), in_place: false, behind: false };
                let seq = Bound { p: &p, b, odd: false, id_lines, prefill_commit: false }
                    .lower_reach(storage, reach)?;
                // Check exact stock WDs match the HBM fallback path!
                let hbm_seq = Bound { p: &p, b: p.bind(model, scratch)?, odd: false, id_lines, prefill_commit: false }
                    .lower_reach(storage, reach)?;
                assert_eq!(seq.stock, hbm_seq.stock, "{label} T{t} ctx={ctx}");
                assert_eq!(seq.published, hbm_seq.published, "{label} T{t} ctx={ctx}");

                let sections = seq.split(&p, true)?;
                let cores: Vec<_> = sections.iter().filter(|sec| sec.core).collect();
                assert_eq!(cores.len(), 9, "9 attention cores in wide prompt ({label} T{t})");
                for core in cores {
                    assert_eq!(core.reuse.len(), 6, "kg, vg, sel_idx, q2, P0, P1");
                    let pieces = core.pieces(PIECE_TILES);
                    if packed {
                        // Indexer/select runs first (no reuse), then SRAM gather core (with reuse).
                        assert!(pieces.len() >= 2, "packed 1M splits cleanly before SRAM loop");
                        let last = pieces.last().unwrap();
                        assert_eq!(last.reuse.len(), 6);
                        assert!(!last.explicit.is_empty());
                        assert!(pieces[..pieces.len() - 1].iter().all(|pc| pc.reuse.is_empty() && pc.explicit.is_empty()));
                    } else {
                        assert_eq!(pieces.len(), 1, "non-packed SRAM core stays in 1 PreparedDag");
                    }
                    // Verify every piece's controls have no backward edges and stay <= 64 direct edges.
                    for piece in &pieces {
                        let ctrl = piece.controls();
                        assert_eq!(ctrl.len(), piece.ops.len());
                        for (i, deps) in ctrl.iter().enumerate() {
                            assert!(deps.iter().all(|&d| d < i), "backward edge at {i}");
                            assert!(deps.len() <= 64, "too many direct edges {} at {i}", deps.len());
                        }
                    }
                    // Verify expected kernel files ran.
                    let want_select = if ctx <= SHORT_CTX { SELECT_SHORT.0 } else { SELECT.0 };
                    let want_v = if s.fp8_values { values::GATHER_V8.0 } else { GATHER_V.0 };
                    let count = |file: &str| {
                        core.ops.iter().filter(|op| matches!(op, Work::Kernel(k, ..) if k.file == file)).count()
                    };
                    let tiles = (t / TILE_ROWS) as usize;
                    assert!(is_kernel(want_select) && is_kernel(GATHER_K.0) && is_kernel(want_v));
                    assert_eq!(count(want_select), 1);
                    assert_eq!(count(GATHER_K.0), tiles);
                    assert_eq!(count(want_v), tiles);
                    assert_eq!(count("qsa_sp_softmaxp_gaudi2.o"), tiles);
                    assert_eq!(count("qsa_sp_outp_gaudi2.o"), 1);
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn sdk_accepts_sram_gather_cores_and_counts_command_pages() -> Result<()> {
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        let fp8 = super::super::super::decode::resolved_fp8_spec(true);
        let bf16 = crate::engine::qwen4::tests::spec_35b();
        let fp8_v = crate::model_spec::ModelSpec { fp8_values: true, ..fp8.clone() };
        for (name, spec, ctx, packed) in [
            ("fp8_256k", &fp8, 262_144, false),
            ("bf16_256k", &bf16, 262_144, false),
            ("fp8_v8_256k", &fp8_v, 262_144, false),
            ("fp8_1m_packed", &fp8, 1 << 20, true),
        ] {
            let p = if packed {
                RowsPlan::build_wide_prompt_packed(spec, 512, ctx)?
            } else {
                RowsPlan::build_wide_prompt_ctx(spec, 512, ctx)?
            };
            let mut lib = proof(&p, Path::new(&dir), false)?;
            add_kernels(&mut lib, &p, Path::new(&dir))?;
            let mut desk = offline::Desk::new(&p, p.scratch_bytes)?;
            let b = p.bind_on_chip(desk.model, desk.scratch, Some(desk.sram))?;
            for reach in [Reach::whole(&p), Reach { until: front(ctx).unwrap(), in_place: false, behind: false }] {
                let seq = Bound { p: &p, b, odd: false, id_lines: desk.id_lines, prefill_commit: false }
                    .lower_reach(desk.routes, reach)?;
                let taken = desk.count(&seq.split(&p, true)?, &lib, p.rows)?;
                let cores: Vec<_> = taken.iter().filter(|t| t.core).collect();
                let pages: usize = cores.iter().map(|t| t.pages).sum();
                eprintln!("{name} reach={}: {} cores, {pages} total pages, {} ops, {} programs/core", reach.until, cores.len(), cores[0].ops, cores[0].programs);
                assert_eq!(cores.len(), 9);
                assert!(pages > 0);
            }
        }
        Ok(())
    }
}

//! Clean-room shared Gaudi 2 FP8-143 linear projection helpers (`quant -> FP8 MME GEMM -> descale`).
//!
//! Replaces the 3-launch + zeroed-span `NcWresWriteS` workaround with a 1-launch
//! [`K::NcFp8DescaleBf16`] pass paired with dynamic per-row [`K::NcBf16ToFp8Row`] quantization,
//! requiring zero persistent HBM zero-spans and preserving exact wide-residual fusion across
//! prefill (`prefill_cache/`) and decode (`decode_stage_join/`, `decode_cache/`, `direct_stage/`).

use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::{
        dag::{Node, Operation},
        PacketError,
    },
    tpc::{
        Element::{Bf16, F32},
        IndexSpace, KernelSpec, Operand,
        Operand::{Input, Output},
        Tensor,
    },
};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::engine::nemochonk::cards::decode_cache::PinnedLauncher;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::{
    direct_abi::{pin, Pinned},
    direct_dense,
    direct_graph::exact,
};
use crate::engine::nemochonk::experts::dense::emit_fp8_nk_rows;
use crate::engine::nemochonk::experts::direct_kernels::{space_1d, space_2d, KernelLauncher, K};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use crate::engine::nemochonk::experts::{moe::emit_bf16_nk_rows, weights::DensePrecision};

pub(crate) const PAIR_FILE: &str = "nc_fp8_descale_bf16_pair_gaudi2.o";
pub(crate) const TRIPLE_FILE: &str = "nc_fp8_descale_bf16_triple_gaudi2.o";

const PAIR_OPERANDS: &[Operand] = &[
    Input(Bf16),
    Input(Bf16),
    Input(Bf16),
    Input(Bf16),
    Input(F32),
    Output(Bf16),
    Output(Bf16),
];

const TRIPLE_OPERANDS: &[Operand] = &[
    Input(Bf16),
    Input(Bf16),
    Input(Bf16),
    Input(Bf16),
    Input(Bf16),
    Input(Bf16),
    Input(F32),
    Output(Bf16),
    Output(Bf16),
    Output(Bf16),
];

const PAIR_SPEC: KernelSpec<'static> = KernelSpec {
    text_sha384: pin("ea1f585e7c254a25bc72198e5d2515d61f4127197ae467059f5a04092e1ce37f4d7d2cb10860eb5e964726f328fe1d93"),
    operands: PAIR_OPERANDS,
    scalar_words: 0,
    validate: validate_descale_pair,
};

const TRIPLE_SPEC: KernelSpec<'static> = KernelSpec {
    text_sha384: pin("8bde6007efbbccad238b5158ea70a13145963810efcdf57ee8649492d075c5fdc400b7ceb63b967d4a655f6bd679f180"),
    operands: TRIPLE_OPERANDS,
    scalar_words: 0,
    validate: validate_descale_triple,
};

// TODO(rusty-bends-overhaul): prove `n0, n1 > 0`, `n0 % 128 == 0`, `n1 % 128 == 0`, `rows > 0`,
// 0 scalars, disjoint outputs, and 2D grid `[(n0 + n1) / 128, rows]` for `nc_fp8_descale_bf16_pair`.
fn validate_descale_pair(
    t: &[Tensor],
    s_words: &[u32],
    sp: &IndexSpace,
) -> std::result::Result<(), PacketError> {
    if !s_words.is_empty() || t.len() != 7 {
        return Err(PacketError::Job);
    }
    let (n0, rows) = (t[0].size[0], t[0].size[1]);
    let n1 = t[2].size[0];
    if rows == 0 || n0 == 0 || n1 == 0 || !n0.is_multiple_of(128) || !n1.is_multiple_of(128) {
        return Err(PacketError::Job);
    }
    let blocks = (n0 / 128).checked_add(n1 / 128).ok_or(PacketError::Job)?;
    exact(
        t,
        &[
            (Bf16, &[n0, rows]),
            (Bf16, &[n0]),
            (Bf16, &[n1, rows]),
            (Bf16, &[n1]),
            (F32, &[64, rows]),
            (Bf16, &[n0, rows]),
            (Bf16, &[n1, rows]),
        ],
        2,
        [blocks, rows],
        sp,
    )
}

// TODO(rusty-bends-overhaul): prove `n0, n1, n2 > 0`, all `% 128 == 0`, `rows > 0`, 0 scalars,
// disjoint outputs, and 2D grid `[(n0 + n1 + n2) / 128, rows]` for `nc_fp8_descale_bf16_triple`.
fn validate_descale_triple(
    t: &[Tensor],
    s_words: &[u32],
    sp: &IndexSpace,
) -> std::result::Result<(), PacketError> {
    if !s_words.is_empty() || t.len() != 10 {
        return Err(PacketError::Job);
    }
    let (n0, rows) = (t[0].size[0], t[0].size[1]);
    let n1 = t[2].size[0];
    let n2 = t[4].size[0];
    if rows == 0
        || n0 == 0
        || n1 == 0
        || n2 == 0
        || !n0.is_multiple_of(128)
        || !n1.is_multiple_of(128)
        || !n2.is_multiple_of(128)
    {
        return Err(PacketError::Job);
    }
    let blocks = (n0 / 128)
        .checked_add(n1 / 128)
        .and_then(|b| b.checked_add(n2 / 128))
        .ok_or(PacketError::Job)?;
    exact(
        t,
        &[
            (Bf16, &[n0, rows]),
            (Bf16, &[n0]),
            (Bf16, &[n1, rows]),
            (Bf16, &[n1]),
            (Bf16, &[n2, rows]),
            (Bf16, &[n2]),
            (F32, &[64, rows]),
            (Bf16, &[n0, rows]),
            (Bf16, &[n1, rows]),
            (Bf16, &[n2, rows]),
        ],
        3,
        [blocks, rows],
        sp,
    )
}

/// Returns `true` iff `(k, n)` satisfies both the Gaudi 2 packed FP8-143 MME walk constraints and
/// the `K::NcBf16ToFp8Row` / `K::NcFp8DescaleBf16` 128-element vector alignment contracts.
// TODO(rusty-bends-overhaul): fits_fp8_linear(k, n) guarantees k % 256 == 0, n % 128 == 0,
// direct_dense::fits(k, n), and valid 1D/2D TPC launch grids for all rows in 1..=1024.
#[inline]
pub(crate) const fn fits_fp8_linear(k: u32, n: u32) -> bool {
    direct_dense::fits(k, n) && k.is_multiple_of(256)
}

#[inline]
const fn cl_up(bytes: u64) -> u64 {
    bytes.next_multiple_of(CACHE_LINE)
}

/// Exact cache-line-aligned transient scratch bytes required to quantize BF16 `[k, rows]` into
/// FP8-143 `[k, rows]` + FP32 `row_scale [64, rows]`.
// TODO(rusty-bends-overhaul): quant_scratch_bytes(rows, k) >= aligned(rows * k) + aligned(rows * 256).
#[inline]
pub(crate) const fn quant_scratch_bytes(rows: u32, k: u32) -> u64 {
    cl_up((rows as u64) * (k as u64)) + cl_up((rows as u64) * 64 * 4)
}

/// Exact cache-line-aligned transient scratch bytes for one standalone BF16 -> FP8-143 linear
/// projection `[rows, k] x [n, k]^T -> [rows, n]` (`x_fp8 + row_scale + raw_tmp`).
// TODO(rusty-bends-overhaul): linear_scratch_bytes covers x_fp8, row_scale, and raw_tmp disjointly.
#[inline]
pub(crate) const fn linear_scratch_bytes(rows: u32, k: u32, n: u32) -> u64 {
    quant_scratch_bytes(rows, k) + cl_up((rows as u64) * (n as u64) * 2)
}

/// Exact cache-line-aligned transient scratch bytes for a fanout of projections sharing one
/// quantized BF16 input `[k, rows]` (`x_fp8 + row_scale + sum(raw_tmp_i)`).
// TODO(rusty-bends-overhaul): fanout_scratch_bytes covers shared x_fp8/row_scale plus every raw_tmp_i.
pub(crate) fn fanout_scratch_bytes(rows: u32, k: u32, out_dims: &[u32]) -> u64 {
    let mut total = quant_scratch_bytes(rows, k);
    for &n in out_dims {
        total = total.saturating_add(cl_up(u64::from(rows) * u64::from(n) * 2));
    }
    total
}

/// Emits `K::NcBf16ToFp8Row`: dynamic per-row BF16 `[k, rows]` -> FP8-143 `[k, rows]` + exact
/// power-of-two FP32 `row_scale [64, rows]`.
// TODO(rusty-bends-overhaul): x_bf16, x_fp8, and row_scale are pairwise disjoint, 128B-aligned,
// and sized for [k, rows] BF16, [k, rows] FP8, and [64, rows] FP32 with k > 0 && k % 128 == 0.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_quant_bf16_row(
    launcher: &dyn KernelLauncher,
    rows: u32,
    k: u32,
    x_bf16: Span,
    x_fp8: Span,
    row_scale: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if rows == 0 || k == 0 || !k.is_multiple_of(128) {
        return Err(format!("emit_quant_bf16_row invalid rows={rows} k={k}"));
    }
    if x_bf16.overlaps(x_fp8) || x_bf16.overlaps(row_scale) || x_fp8.overlaps(row_scale) {
        return Err("emit_quant_bf16_row requires pairwise disjoint x_bf16, x_fp8, row_scale".into());
    }
    let l = launcher.launch(
        K::NcBf16ToFp8Row,
        &[
            (x_bf16, &[k, rows]),
            (x_fp8, &[k, rows]),
            (row_scale, &[64, rows]),
        ],
        &[],
        space_1d(rows)?,
    )?;
    let idx = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l), after: after.to_vec() });
    Ok(idx)
}

/// Emits `K::NcFp8DescaleBf16`: single-pass `out[n, r] = bf16(f32(raw[n, r]) * f32(w_scale[n]) * row_scale[0, r])`.
// TODO(rusty-bends-overhaul): out_bf16 is disjoint from raw_bf16, weight_scale, and row_scale,
// 128B-aligned, and n > 0 && n % 128 == 0.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_descale_bf16(
    launcher: &dyn KernelLauncher,
    rows: u32,
    n: u32,
    raw_bf16: Span,
    weight_scale: Span,
    row_scale: Span,
    out_bf16: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if rows == 0 || n == 0 || !n.is_multiple_of(128) {
        return Err(format!("emit_descale_bf16 invalid rows={rows} n={n}"));
    }
    if raw_bf16.overlaps(out_bf16)
        || weight_scale.overlaps(out_bf16)
        || row_scale.overlaps(out_bf16)
    {
        return Err("emit_descale_bf16 requires out_bf16 disjoint from raw_bf16/scales".into());
    }
    let l = launcher.launch(
        K::NcFp8DescaleBf16,
        &[
            (raw_bf16, &[n, rows]),
            (weight_scale, &[n]),
            (row_scale, &[64, rows]),
            (out_bf16, &[n, rows]),
        ],
        &[],
        space_2d(n / 128, rows)?,
    )?;
    let idx = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l), after: after.to_vec() });
    Ok(idx)
}

/// Emits one FP8-143 MME GEMM (`x_fp8 * w_fp8^T -> raw_tmp`) followed by 1-launch
/// `K::NcFp8DescaleBf16` (`raw_tmp * w_scale * row_scale -> out_bf16`) from an already-quantized
/// `(x_fp8, row_scale)` activation pair.
// TODO(rusty-bends-overhaul): fits_fp8_linear(k, n), raw_tmp is disjoint from x_fp8/w_fp8/out_bf16,
// and the descale node depends on every row-block GEMM node.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fp8_linear_from_quant(
    launcher: &dyn KernelLauncher,
    rows: u32,
    k: u32,
    n: u32,
    x_fp8: Span,
    row_scale: Span,
    w_fp8: Span,
    w_scale: Span,
    raw_tmp: Span,
    out_bf16: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if rows == 0 || !fits_fp8_linear(k, n) {
        return Err(format!("emit_fp8_linear_from_quant unsupported shape rows={rows} k={k} n={n}"));
    }
    if raw_tmp.overlaps(out_bf16) || raw_tmp.overlaps(x_fp8) || raw_tmp.overlaps(w_fp8) {
        return Err("emit_fp8_linear_from_quant requires disjoint raw_tmp".into());
    }
    let gemm_tails = emit_fp8_nk_rows(rows, k, n, [x_fp8, w_fp8, raw_tmp], after, nodes)?;
    emit_descale_bf16(launcher, rows, n, raw_tmp, w_scale, row_scale, out_bf16, &gemm_tails, nodes)
}

/// Emits one standalone BF16-in / BF16-out FP8-143 linear projection using caller-allocated
/// scratch spans `(x_fp8, row_scale, raw_tmp)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fp8_linear_bf16(
    launcher: &dyn KernelLauncher,
    rows: u32,
    k: u32,
    n: u32,
    x_bf16: Span,
    w_fp8: Span,
    w_scale: Span,
    x_fp8: Span,
    row_scale: Span,
    raw_tmp: Span,
    out_bf16: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<Vec<usize>, String> {
    let n_q = emit_quant_bf16_row(launcher, rows, k, x_bf16, x_fp8, row_scale, after, nodes)?;
    let n_d = emit_fp8_linear_from_quant(
        launcher,
        rows,
        k,
        n,
        x_fp8,
        row_scale,
        w_fp8,
        w_scale,
        raw_tmp,
        out_bf16,
        &[n_q],
        nodes,
    )?;
    Ok(vec![n_d])
}

/// Emits an FP8-143 LM-head projection (`h_final [D, rows]` BF16 -> `logits_out [V, rows]` BF16)
/// using caller-allocated scratch spans `(h_fp8, h_scale, raw_tmp)`.
///
/// Splits `rows` into sub-blocks of at most `16` rows so EVERY width `rows >= 1` (including
/// `T = 64` writing/verification steps) uses `direct_dense::fp8_nk_by`'s 32,768-column repeated
/// long walk (`<= 8` MME tiles per sub-block at `V = 262,144` instead of 512 unrepeated tiles),
/// followed by ONE single-pass [`K::NcFp8DescaleBf16`] launch across all `rows`.
// TODO(rusty-bends-overhaul): fits_fp8_linear(dim, vocab), all scratch and output spans are
// pairwise disjoint, sub-blocks partition `0..rows` exactly once, and the single descale node
// depends on every sub-block GEMM node.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fp8_head_projection(
    launcher: &dyn KernelLauncher,
    rows: u32,
    dim: u32,
    vocab: u32,
    h_final: Span,
    w_fp8: Span,
    w_scale: Span,
    h_fp8: Span,
    h_scale: Span,
    raw_tmp: Span,
    logits_out: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if rows == 0 || !fits_fp8_linear(dim, vocab) {
        return Err(format!(
            "emit_fp8_head_projection unsupported shape rows={rows} dim={dim} vocab={vocab}"
        ));
    }
    if raw_tmp.overlaps(logits_out) || raw_tmp.overlaps(h_fp8) || raw_tmp.overlaps(w_fp8) {
        return Err("emit_fp8_head_projection requires disjoint raw_tmp/logits_out/h_fp8/w_fp8".into());
    }
    let n_q = emit_quant_bf16_row(launcher, rows, dim, h_final, h_fp8, h_scale, after, nodes)?;
    let row_a = u64::from(dim);
    let row_c = u64::from(vocab) * 2;
    let mut gemm_tails = Vec::with_capacity(rows.div_ceil(16) as usize);
    let mut r0 = 0u32;
    while r0 < rows {
        let r_blk = (rows - r0).min(16);
        let a_sub = h_fp8
            .subspan(u64::from(r0) * row_a, u64::from(r_blk) * row_a)
            .map_err(|e| format!("fp8 head h_fp8 subspan r0={r0}: {e}"))?;
        let c_sub = raw_tmp
            .subspan(u64::from(r0) * row_c, u64::from(r_blk) * row_c)
            .map_err(|e| format!("fp8 head raw_tmp subspan r0={r0}: {e}"))?;
        gemm_tails.extend(emit_fp8_nk_rows(
            r_blk,
            dim,
            vocab,
            [a_sub, w_fp8, c_sub],
            &[n_q],
            nodes,
        )?);
        r0 += r_blk;
    }
    emit_descale_bf16(
        launcher,
        rows,
        vocab,
        raw_tmp,
        w_scale,
        h_scale,
        logits_out,
        &gemm_tails,
        nodes,
    )
}

/// Convenience wrapper allocating `(x_fp8, row_scale)` from `sc` for one BF16-in FP8-143 linear
/// projection whose raw unscaled BF16 output is written directly into `raw_out` (skipping
/// `K::NcFp8DescaleBf16` and returning `(row_scale, gemm_tails)` so the caller fuses descale into
/// `emit_wres_wrs_rn*` or `K::NcWresWriteS`).
// TODO(rusty-bends-overhaul): `raw_out` is disjoint from `x_bf16`, `w_fp8`, `x_fp8`, and
// `row_scale`; `fits_fp8_linear(k, n)` holds; and `gemm_tails` covers every row-block GEMM node.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn emit_fp8_linear_raw_bump(
    launcher: &dyn KernelLauncher,
    rows: u32,
    k: u32,
    n: u32,
    x_bf16: Span,
    w_fp8: Span,
    raw_out: Span,
    after: &[usize],
    sc: &mut ScratchBump,
    nodes: &mut Vec<Node>,
) -> Result<(Span, Vec<usize>), String> {
    if rows == 0 || !fits_fp8_linear(k, n) {
        return Err(format!("emit_fp8_linear_raw_bump unsupported shape rows={rows} k={k} n={n}"));
    }
    let x_fp8 = sc.take(k, rows, 1)?;
    let row_scale = sc.take(64, rows, 4)?;
    if raw_out.overlaps(x_bf16)
        || raw_out.overlaps(w_fp8)
        || raw_out.overlaps(x_fp8)
        || raw_out.overlaps(row_scale)
    {
        return Err("emit_fp8_linear_raw_bump requires disjoint raw_out".into());
    }
    let n_q = emit_quant_bf16_row(launcher, rows, k, x_bf16, x_fp8, row_scale, after, nodes)?;
    let gemm_tails = emit_fp8_nk_rows(rows, k, n, [x_fp8, w_fp8, raw_out], &[n_q], nodes)?;
    Ok((row_scale, gemm_tails))
}

/// Convenience wrapper allocating `(x_fp8, row_scale, raw_tmp)` from `sc` for one standalone
/// BF16-in / BF16-out FP8-143 linear projection.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(dead_code, clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn emit_fp8_linear_bf16_bump(
    launcher: &dyn KernelLauncher,
    rows: u32,
    k: u32,
    n: u32,
    x_bf16: Span,
    w_fp8: Span,
    w_scale: Span,
    out_bf16: Span,
    after: &[usize],
    sc: &mut ScratchBump,
    nodes: &mut Vec<Node>,
) -> Result<Vec<usize>, String> {
    let x_fp8 = sc.take(k, rows, 1)?;
    let row_scale = sc.take(64, rows, 4)?;
    let raw_tmp = sc.take(n, rows, 2)?;
    emit_fp8_linear_bf16(
        launcher, rows, k, n, x_bf16, w_fp8, w_scale, x_fp8, row_scale, raw_tmp, out_bf16, after,
        nodes,
    )
}

/// Quantizes `x_bf16 [k, rows]` ONCE and emits `projs.len()` FP8-143 linear projections sharing
/// `(x_fp8, row_scale)` with per-projection disjoint `raw_tmp_i` allocated from `sc`.
///
/// Returns one completion node index per projection in the exact order of `projs` (`(n_i, w_fp8_i, w_scale_i, out_i)`).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn emit_fp8_fanout_bf16_bump(
    launcher: &dyn KernelLauncher,
    rows: u32,
    k: u32,
    x_bf16: Span,
    projs: &[(u32, Span, Span, Span)],
    after: &[usize],
    sc: &mut ScratchBump,
    nodes: &mut Vec<Node>,
) -> Result<Vec<usize>, String> {
    if projs.is_empty() {
        return Ok(Vec::new());
    }
    let x_fp8 = sc.take(k, rows, 1)?;
    let row_scale = sc.take(64, rows, 4)?;
    let n_q = emit_quant_bf16_row(launcher, rows, k, x_bf16, x_fp8, row_scale, after, nodes)?;
    emit_fp8_fanout_from_quant_bump(launcher, rows, k, x_fp8, row_scale, projs, &[n_q], sc, nodes)
}

/// Emits `projs.len()` FP8-143 linear projections from an ALREADY-QUANTIZED `(x_fp8, row_scale)`
/// activation pair (e.g. emitted by a dual BF16+FP8 fused wide-residual + RMSNorm kernel),
/// eliminating the standalone `K::NcBf16ToFp8Row` launch and its BF16 HBM read pass.
// TODO(rusty-bends-overhaul): every projection's `raw_tmp` is disjoint from `x_fp8`, `row_scale`,
// and all outputs, and every projection depends on `after` (the dual read+norm producer).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn emit_fp8_fanout_from_quant_bump(
    launcher: &dyn KernelLauncher,
    rows: u32,
    k: u32,
    x_fp8: Span,
    row_scale: Span,
    projs: &[(u32, Span, Span, Span)],
    after: &[usize],
    sc: &mut ScratchBump,
    nodes: &mut Vec<Node>,
) -> Result<Vec<usize>, String> {
    if projs.is_empty() {
        return Ok(Vec::new());
    }
    let mut tails = Vec::with_capacity(projs.len());
    for &(n, w_fp8, w_scale, out_bf16) in projs {
        let raw_tmp = sc.take(n, rows, 2)?;
        let n_d = emit_fp8_linear_from_quant(
            launcher,
            rows,
            k,
            n,
            x_fp8,
            row_scale,
            w_fp8,
            w_scale,
            raw_tmp,
            out_bf16,
            after,
            nodes,
        )?;
        tails.push(n_d);
    }
    Ok(tails)
}

/// One product of a row of a drafter layer: output size, weights, FP8 scales, output.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(in crate::engine::nemochonk::cards) type RowProjection = (u32, Span, Option<Span>, Span);

/// Emits the products of one BF16 input in the loaded format of the weights.
///
/// Returns every node that a reader of the outputs must follow.
// TODO(rusty-bends-overhaul): FP8 weights are read by FP8 products only, together with their scales.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn emit_row_projections_bump(
    launcher: &dyn KernelLauncher,
    precision: DensePrecision,
    rows: u32,
    k: u32,
    x_bf16: Span,
    projs: &[RowProjection],
    after: &[usize],
    sc: &mut ScratchBump,
    nodes: &mut Vec<Node>,
) -> Result<Vec<usize>, String> {
    match precision {
        DensePrecision::Bf16 => {
            let mut tails = Vec::with_capacity(projs.len());
            for &(n, w, _, out) in projs {
                tails.extend(emit_bf16_nk_rows(rows, k, n, [x_bf16, w, out], after, nodes)?);
            }
            Ok(tails)
        }
        DensePrecision::Fp8 => {
            let scaled = projs
                .iter()
                .map(|&(n, w, scale, out)| {
                    let scale = scale.ok_or("FP8 row projection without the scales of its weights")?;
                    Ok((n, w, scale, out))
                })
                .collect::<Result<Vec<_>, String>>()?;
            emit_fp8_fanout_bf16_bump(launcher, rows, k, x_bf16, &scaled, after, sc, nodes)
        }
    }
}

/// Emits `nc_fp8_descale_bf16_pair_gaudi2.o`: fuses 2 sibling FP8 GEMM descalers sharing one
/// `row_scale [64, rows]` into a single 24-TPC balanced Large-VLM launch (`0` bit diffs vs 2×
/// `K::NcFp8DescaleBf16`).
// TODO(rusty-bends-overhaul): `out0` and `out1` are pairwise disjoint from each other and from all
// 5 input spans, 128B-aligned, with `n0, n1 > 0 && % 128 == 0` and `rows > 0`.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn emit_descale_bf16_pair(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    rows: u32,
    p0: (u32, Span, Span, Span),
    p1: (u32, Span, Span, Span),
    row_scale: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    let (n0, raw0, ws0, out0) = p0;
    let (n1, raw1, ws1, out1) = p1;
    if rows == 0 || n0 == 0 || n1 == 0 || !n0.is_multiple_of(128) || !n1.is_multiple_of(128) {
        return Err(format!("emit_descale_bf16_pair invalid rows={rows} n0={n0} n1={n1}"));
    }
    let ins = [raw0, ws0, raw1, ws1, row_scale];
    if out0.overlaps(out1)
        || ins.iter().any(|&s| out0.overlaps(s) || out1.overlaps(s))
    {
        return Err("emit_descale_bf16_pair requires disjoint outputs".into());
    }
    let blocks = (n0 / 128)
        .checked_add(n1 / 128)
        .ok_or("emit_descale_bf16_pair block overflow")?;
    let space = space_2d(blocks, rows)?;
    let tensors = [
        Tensor::dense(raw0, &[n0, rows]),
        Tensor::dense(ws0, &[n0]),
        Tensor::dense(raw1, &[n1, rows]),
        Tensor::dense(ws1, &[n1]),
        Tensor::dense(row_scale, &[64, rows]),
        Tensor::dense(out0, &[n0, rows]),
        Tensor::dense(out1, &[n1, rows]),
    ]
    .into_iter()
    .collect::<Result<Vec<_>, _>>()
    .map_err(|e| format!("{PAIR_FILE}: {e:?}"))?;
    validate_descale_pair(&tensors, &[], &space)
        .map_err(|e| format!("{PAIR_FILE} invalid shape n0={n0} n1={n1} rows={rows}: {e:?}"))?;
    let pinned = Pinned { file: PAIR_FILE, spec: PAIR_SPEC, scalars: &[], space };
    on_pinned(&pinned)?;
    let launch = launcher.launch_pinned(&pinned, &tensors, &[])?;
    let idx = nodes.len();
    nodes.push(Node { op: Operation::Tpc(launch), after: after.to_vec() });
    Ok(idx)
}

/// Emits `nc_fp8_descale_bf16_triple_gaudi2.o`: fuses 3 sibling FP8 GEMM descalers sharing one
/// `row_scale [64, rows]` into a single 24-TPC balanced Large-VLM launch (`0` bit diffs vs 3×
/// `K::NcFp8DescaleBf16`).
// TODO(rusty-bends-overhaul): `out0`, `out1`, `out2` are pairwise disjoint from each other and
// from all 7 input spans, 128B-aligned, with `n0, n1, n2 > 0 && % 128 == 0` and `rows > 0`.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn emit_descale_bf16_triple(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    rows: u32,
    p0: (u32, Span, Span, Span),
    p1: (u32, Span, Span, Span),
    p2: (u32, Span, Span, Span),
    row_scale: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    let (n0, raw0, ws0, out0) = p0;
    let (n1, raw1, ws1, out1) = p1;
    let (n2, raw2, ws2, out2) = p2;
    if rows == 0
        || n0 == 0
        || n1 == 0
        || n2 == 0
        || !n0.is_multiple_of(128)
        || !n1.is_multiple_of(128)
        || !n2.is_multiple_of(128)
    {
        return Err(format!(
            "emit_descale_bf16_triple invalid rows={rows} n0={n0} n1={n1} n2={n2}"
        ));
    }
    let ins = [raw0, ws0, raw1, ws1, raw2, ws2, row_scale];
    if out0.overlaps(out1)
        || out0.overlaps(out2)
        || out1.overlaps(out2)
        || ins
            .iter()
            .any(|&s| out0.overlaps(s) || out1.overlaps(s) || out2.overlaps(s))
    {
        return Err("emit_descale_bf16_triple requires disjoint outputs".into());
    }
    let blocks = (n0 / 128)
        .checked_add(n1 / 128)
        .and_then(|b| b.checked_add(n2 / 128))
        .ok_or("emit_descale_bf16_triple block overflow")?;
    let space = space_2d(blocks, rows)?;
    let tensors = [
        Tensor::dense(raw0, &[n0, rows]),
        Tensor::dense(ws0, &[n0]),
        Tensor::dense(raw1, &[n1, rows]),
        Tensor::dense(ws1, &[n1]),
        Tensor::dense(raw2, &[n2, rows]),
        Tensor::dense(ws2, &[n2]),
        Tensor::dense(row_scale, &[64, rows]),
        Tensor::dense(out0, &[n0, rows]),
        Tensor::dense(out1, &[n1, rows]),
        Tensor::dense(out2, &[n2, rows]),
    ]
    .into_iter()
    .collect::<Result<Vec<_>, _>>()
    .map_err(|e| format!("{TRIPLE_FILE}: {e:?}"))?;
    validate_descale_triple(&tensors, &[], &space).map_err(|e| {
        format!("{TRIPLE_FILE} invalid shape n0={n0} n1={n1} n2={n2} rows={rows}: {e:?}")
    })?;
    let pinned = Pinned { file: TRIPLE_FILE, spec: TRIPLE_SPEC, scalars: &[], space };
    on_pinned(&pinned)?;
    let launch = launcher.launch_pinned(&pinned, &tensors, &[])?;
    let idx = nodes.len();
    nodes.push(Node { op: Operation::Tpc(launch), after: after.to_vec() });
    Ok(idx)
}

/// Emits `projs.len()` FP8-143 linear projections from an ALREADY-QUANTIZED `(x_fp8, row_scale)`
/// activation pair and fuses the trailing BF16 descalers into a single `pair` (`projs.len() == 2`)
/// or `triple` (`projs.len() == 3`) TPC launch.
///
/// Use on decode (where sibling projections share a downstream barrier and small widths underutilize
/// 24 TPCs) and on prefill ONLY for sibling tails where MME||TPC overlap is preserved (e.g. DSA
/// `[wk, wv]` after `wq`).
// TODO(rusty-bends-overhaul): every projection's `raw_tmp` is disjoint from `x_fp8`, `row_scale`,
// and all outputs, and the fused descale node depends on every projection's MME GEMM node(s).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn emit_fp8_fanout_fused_from_quant_bump(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    rows: u32,
    k: u32,
    x_fp8: Span,
    row_scale: Span,
    projs: &[(u32, Span, Span, Span)],
    after: &[usize],
    sc: &mut ScratchBump,
    nodes: &mut Vec<Node>,
) -> Result<Vec<usize>, String> {
    if projs.is_empty() {
        return Ok(Vec::new());
    }
    if projs.len() != 2 && projs.len() != 3 {
        return emit_fp8_fanout_from_quant_bump(
            launcher, rows, k, x_fp8, row_scale, projs, after, sc, nodes,
        );
    }
    let mut gemm_tails = Vec::with_capacity(projs.len());
    let mut raws = Vec::with_capacity(projs.len());
    for &(n, w_fp8, _, out_bf16) in projs {
        if rows == 0 || !fits_fp8_linear(k, n) {
            return Err(format!(
                "emit_fp8_fanout_fused_from_quant_bump unsupported shape rows={rows} k={k} n={n}"
            ));
        }
        let raw_tmp = sc.take(n, rows, 2)?;
        if raw_tmp.overlaps(out_bf16) || raw_tmp.overlaps(x_fp8) || raw_tmp.overlaps(w_fp8) {
            return Err("emit_fp8_fanout_fused_from_quant_bump requires disjoint raw_tmp".into());
        }
        gemm_tails.extend(emit_fp8_nk_rows(rows, k, n, [x_fp8, w_fp8, raw_tmp], after, nodes)?);
        raws.push(raw_tmp);
    }
    let n_d = if projs.len() == 2 {
        let (n0, _, ws0, out0) = projs[0];
        let (n1, _, ws1, out1) = projs[1];
        emit_descale_bf16_pair(
            launcher,
            on_pinned,
            rows,
            (n0, raws[0], ws0, out0),
            (n1, raws[1], ws1, out1),
            row_scale,
            &gemm_tails,
            nodes,
        )?
    } else {
        let (n0, _, ws0, out0) = projs[0];
        let (n1, _, ws1, out1) = projs[1];
        let (n2, _, ws2, out2) = projs[2];
        emit_descale_bf16_triple(
            launcher,
            on_pinned,
            rows,
            (n0, raws[0], ws0, out0),
            (n1, raws[1], ws1, out1),
            (n2, raws[2], ws2, out2),
            row_scale,
            &gemm_tails,
            nodes,
        )?
    };
    Ok(vec![n_d])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::direct_abi::{host_table, TableTexts};
    use crate::engine::nemochonk::experts::direct_kernels::{HostLauncher, DEFS};
    use g2cf_exec::{
        arena::Arena,
        packets::{dag::Dag, SyncPool},
        tpc::KERNEL_BYTES,
    };

    #[test]
    fn fp8_linear_emits_valid_dags_for_every_nano_and_flash_projection_shape() {
        let dir = std::env::var_os("GAUDIUM_KERNELS").map(std::path::PathBuf::from);
        let texts = dir.as_ref().map(|d| TableTexts::load(&DEFS, d).expect("load real kernels"));
        let auth = host_table(&DEFS, texts.as_ref()).expect("host_table");
        let code = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES)
            .unwrap()
            .backing();
        let commands = Arena::hbm(0x1001_60fc_5000_0000, 64 << 20).unwrap().backing();
        let staged: Vec<_> = auth
            .iter()
            .enumerate()
            .map(|(i, k)| (code.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES).unwrap(), k))
            .collect();

        let mut arena = Arena::hbm(0x1001_6008_0000_0000, 2 << 30).unwrap();
        let data_bufs = [arena.backing()];
        let launch_bufs = [arena.backing(), code];
        let launcher = HostLauncher { buffers: &launch_bufs, code_base: code, auth: &auth };

        // All Nano-95B & Flash-422B target linear shapes: GDP wqkv/wo_gate/wo, Attn wq/wk/wv/wo, MoE down/up.
        let shapes: &[(u32, u32)] = &[
            // Nano
            (3072, 16896),
            (3072, 1536),
            (1536, 3072),
            (3072, 4096),
            (3072, 256),
            (4096, 3072),
            (3072, 768),
            (768, 3072),
            // Flash
            (5632, 28160),
            (5632, 2560),
            (2560, 5632),
            (5632, 8192),
            (5632, 256),
            (8192, 5632),
            (5632, 1536),
            (1536, 5632),
        ];

        let max_x = arena.persistent(1024 * 8192 * 2, 4096).unwrap();
        let max_w = arena.persistent(28160 * 5632, 4096).unwrap();
        let max_ws = arena.persistent(28160 * 2, 4096).unwrap();
        let max_out = arena.persistent(1024 * 28160 * 2, 4096).unwrap();
        let work_slab = arena.persistent(256 << 20, 4096).unwrap();

        for &(k, n) in shapes {
            assert!(fits_fp8_linear(k, n), "expected fits_fp8_linear({k}, {n})");
            for &rows in &[1u32, 4, 16, 64, 256, 1024] {
                let x = max_x.subspan(0, u64::from(rows) * u64::from(k) * 2).unwrap();
                let w = max_w.subspan(0, u64::from(n) * u64::from(k)).unwrap();
                let ws = max_ws.subspan(0, u64::from(n) * 2).unwrap();
                let out = max_out.subspan(0, u64::from(rows) * u64::from(n) * 2).unwrap();

                let mut sc = ScratchBump::new(work_slab);
                let mut nodes = Vec::new();
                let tails = emit_fp8_linear_bf16_bump(
                    &launcher, rows, k, n, x, w, ws, out, &[], &mut sc, &mut nodes,
                )
                .unwrap_or_else(|e| panic!("shape ({rows}, {k}, {n}): {e}"));
                assert_eq!(tails.len(), 1);
                assert_eq!(nodes.len(), 3, "expected exactly quant + gemm + descale for ({rows}, {k}, {n})");
                let used = work_slab.bytes() - sc.remaining_span().unwrap().bytes();
                assert!(used <= linear_scratch_bytes(rows, k, n));

                let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24).unwrap();
                let dag = Dag::new_tiled_mixed_pipeline(&nodes, &data_bufs, commands, &staged, &pool)
                    .unwrap_or_else(|e| panic!("DAG ({rows}, {k}, {n}): {e:?}"));
                assert!(dag.increments() < 128);
            }
        }

        // Shared-input fanout test (3 projections: Attn wq/wk/wv on Flash at T=1024 -> 1 quant + 3 gemm + 3 descale = 7 nodes).
        let x = max_x.subspan(0, 1024 * 5632 * 2).unwrap();
        let wq = max_w.subspan(0, 8192 * 5632).unwrap();
        let wk = max_w.subspan(0, 256 * 5632).unwrap();
        let wv = max_w.subspan(0, 256 * 5632).unwrap();
        let sq = max_ws.subspan(0, 8192 * 2).unwrap();
        let sk = max_ws.subspan(0, 256 * 2).unwrap();
        let sv = max_ws.subspan(0, 256 * 2).unwrap();
        let mut sc = ScratchBump::new(work_slab);
        let oq = sc.take(8192, 1024, 2).unwrap();
        let ok = sc.take(256, 1024, 2).unwrap();
        let ov = sc.take(256, 1024, 2).unwrap();
        let before = work_slab.bytes() - sc.remaining_span().unwrap().bytes();
        let mut nodes = Vec::new();
        let tails = emit_fp8_fanout_bf16_bump(
            &launcher,
            1024,
            5632,
            x,
            &[(8192, wq, sq, oq), (256, wk, sk, ok), (256, wv, sv, ov)],
            &[],
            &mut sc,
            &mut nodes,
        )
        .unwrap();
        assert_eq!(tails.len(), 3);
        assert_eq!(nodes.len(), 7);
        let after = work_slab.bytes() - sc.remaining_span().unwrap().bytes();
        assert_eq!(after - before, fanout_scratch_bytes(1024, 5632, &[8192, 256, 256]));
        let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24).unwrap();
        Dag::new_tiled_mixed_pipeline(&nodes, &data_bufs, commands, &staged, &pool).unwrap();

        // Fail-closed checks: odd width, non-256 K, overlapping output.
        assert!(!fits_fp8_linear(128, 256));
        assert!(!fits_fp8_linear(384, 256));
        assert!(!fits_fp8_linear(256, 192));
        let mut bad_nodes = Vec::new();
        assert!(emit_descale_bf16(&launcher, 1, 256, ok, sk, ok, ok, &[], &mut bad_nodes).is_err());
    }

    #[test]
    fn fp8_descale_pair_and_triple_validate_all_nano_and_flash_shapes_and_reject_bad_inputs() {
        let mut arena = Arena::hbm(0x1001_6008_0000_0000, 2 << 30).unwrap();
        let slab = arena.persistent(512 << 20, 4096).unwrap();

        // Pair shapes: Nano GDP, Flash GDP, DSA KV pair, Indexer pair.
        for &(n0, n1) in &[(16896u32, 1536u32), (28160, 2560), (256, 256), (1024, 128)] {
            for &rows in &[1u32, 4, 16, 64, 256, 1024] {
                let mut sc = ScratchBump::new(slab);
                let raw0 = sc.take(n0, rows, 2).unwrap();
                let ws0 = sc.take(n0, 1, 2).unwrap();
                let raw1 = sc.take(n1, rows, 2).unwrap();
                let ws1 = sc.take(n1, 1, 2).unwrap();
                let rsc = sc.take(64, rows, 4).unwrap();
                let out0 = sc.take(n0, rows, 2).unwrap();
                let out1 = sc.take(n1, rows, 2).unwrap();
                let sp = space_2d((n0 + n1) / 128, rows).unwrap();
                let ts = [
                    Tensor::dense(raw0, &[n0, rows]).unwrap(),
                    Tensor::dense(ws0, &[n0]).unwrap(),
                    Tensor::dense(raw1, &[n1, rows]).unwrap(),
                    Tensor::dense(ws1, &[n1]).unwrap(),
                    Tensor::dense(rsc, &[64, rows]).unwrap(),
                    Tensor::dense(out0, &[n0, rows]).unwrap(),
                    Tensor::dense(out1, &[n1, rows]).unwrap(),
                ];
                validate_descale_pair(&ts, &[], &sp).unwrap();
                // Reject non-zero scalars, overlapping outputs, bad grid.
                assert!(validate_descale_pair(&ts, &[0], &sp).is_err());
                let bad_sp = space_2d((n0 + n1) / 128 - 1, rows).unwrap();
                assert!(validate_descale_pair(&ts, &[], &bad_sp).is_err());
                let mut bad_ts = ts;
                bad_ts[6] = Tensor::dense(out0.subspan(0, u64::from(n1) * u64::from(rows) * 2).unwrap(), &[n1, rows]).unwrap();
                assert!(validate_descale_pair(&bad_ts, &[], &sp).is_err());
            }
        }

        // Triple shapes: Nano DSA, Flash DSA, tiny 3x128.
        for &(n0, n1, n2) in &[(4096u32, 256u32, 256u32), (8192, 256, 256), (128, 128, 128)] {
            for &rows in &[1u32, 4, 16, 64, 256, 1024] {
                let mut sc = ScratchBump::new(slab);
                let raw0 = sc.take(n0, rows, 2).unwrap();
                let ws0 = sc.take(n0, 1, 2).unwrap();
                let raw1 = sc.take(n1, rows, 2).unwrap();
                let ws1 = sc.take(n1, 1, 2).unwrap();
                let raw2 = sc.take(n2, rows, 2).unwrap();
                let ws2 = sc.take(n2, 1, 2).unwrap();
                let rsc = sc.take(64, rows, 4).unwrap();
                let out0 = sc.take(n0, rows, 2).unwrap();
                let out1 = sc.take(n1, rows, 2).unwrap();
                let out2 = sc.take(n2, rows, 2).unwrap();
                let sp = space_2d((n0 + n1 + n2) / 128, rows).unwrap();
                let ts = [
                    Tensor::dense(raw0, &[n0, rows]).unwrap(),
                    Tensor::dense(ws0, &[n0]).unwrap(),
                    Tensor::dense(raw1, &[n1, rows]).unwrap(),
                    Tensor::dense(ws1, &[n1]).unwrap(),
                    Tensor::dense(raw2, &[n2, rows]).unwrap(),
                    Tensor::dense(ws2, &[n2]).unwrap(),
                    Tensor::dense(rsc, &[64, rows]).unwrap(),
                    Tensor::dense(out0, &[n0, rows]).unwrap(),
                    Tensor::dense(out1, &[n1, rows]).unwrap(),
                    Tensor::dense(out2, &[n2, rows]).unwrap(),
                ];
                validate_descale_triple(&ts, &[], &sp).unwrap();
                assert!(validate_descale_triple(&ts, &[1], &sp).is_err());
                let bad_sp = space_2d((n0 + n1 + n2) / 128 - 1, rows).unwrap();
                assert!(validate_descale_triple(&ts, &[], &bad_sp).is_err());
                let mut bad_ts = ts;
                bad_ts[9] = Tensor::dense(out1, &[n2, rows]).unwrap();
                assert!(validate_descale_triple(&bad_ts, &[], &sp).is_err());
            }
        }
    }
}

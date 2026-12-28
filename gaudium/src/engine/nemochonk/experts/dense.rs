//! Dense clamped squared-ReLU FFN blocks (`-`, in BF16 or Gaudi 2 FP8-143), S-stream
//! wide-residual primitives (init, read+norm, write), token embedding initialization, and
//! final readout + RMSNorm + FP32/BF16 LM head on the Direct-SCAL engine.
//!
//! All dimensions come strictly from [`NemoChonkSpec`].

use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix};

use super::direct_kernels::{space_1d, space_2d, KernelLauncher, DEFS, K};
use super::moe::emit_bf16_nk_rows;
use super::weights::{
    aligned_cl, DenseFfnWeightSpans, DenseFfnWeightsPlan, DensePrecision, HeadWeightSpans,
    HeadWeightsPlan, LayoutCursor, SpanSlice,
};
use crate::engine::{
    direct_dense,
    nemochonk::{
        block::{
            BlockBytes, BlockExecCtx, BlockKind, BlockKindImpl, BlockPlanRequest, DagEmitter,
            ProgramRole, ProgramSpec, StateBufferDesc, StepArgs, SublayerKind, TileArgs,
        },
        cards::fp8_linear::emit_fp8_head_projection,
        spec::{BlockSpec, NemoChonkSpec},
    },
};

/// Maximum MME tiles per single FP32 LM-head op so every DAG stays strictly below the 128-slot
/// completion window (`16,384` columns = 32..64 FP32 tiles max).
const HEAD_F32_COLS_BLOCK: u32 = 16_384;

/// Emits Gaudi 2 FP8-143 `[M, K] x [N, K]^T -> [M, N]` BF16 dense GEMM nodes over
/// `direct_dense::row_blocks(m)`, using `direct_dense::ROUTED_COLUMNS` panels so every shape
/// compiles inside `Dag::new_tiled_mixed_pipeline` with exact per-row consistency.
pub(crate) fn emit_fp8_nk_rows(
    m: u32,
    k: u32,
    n: u32,
    [a, b, c]: [Span; 3],
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<Vec<usize>, String> {
    let row_a = u64::from(k);
    let row_c = u64::from(n) * 2;
    let mut emitted = Vec::new();
    for (first, rows) in direct_dense::row_blocks(m) {
        let a_sub = a
            .subspan(u64::from(first) * row_a, u64::from(rows) * row_a)
            .map_err(|e| format!("fp8_nk A subspan: {e}"))?;
        let c_sub = c
            .subspan(u64::from(first) * row_c, u64::from(rows) * row_c)
            .map_err(|e| format!("fp8_nk C subspan: {e}"))?;
        let g = direct_dense::fp8_nk_by(
            direct_dense::ROUTED_COLUMNS,
            rows,
            k,
            n,
            [a_sub, b, c_sub],
        )
        .map_err(|e| format!("direct_dense::fp8_nk_by({rows}, {k}, {n}): {e:?}"))?;
        let idx = nodes.len();
        nodes.push(Node { op: Operation::Gemm(g), after: after.to_vec() });
        emitted.push(idx);
    }
    Ok(emitted)
}

/// Static geometry and numerical parameters of one Dense FFN block (`-`).
#[derive(Clone, Debug, PartialEq)]
pub struct DenseFfnConfig {
    pub block_idx: usize,
    pub block_kind: BlockKind,
    pub dim: u32,
    pub hidden_dim: u32,
    pub num_streams: u32,
    pub dense_precision: DensePrecision,
    pub clamp_scale: f32,
    pub norm_eps: f32,
    pub max_forget: f32,
    pub weights_plan: DenseFfnWeightsPlan,
}

impl DenseFfnConfig {
    pub fn from_block(spec: &NemoChonkSpec, block: &BlockSpec) -> Result<Self, String> {
        Self::from_block_with_precision(spec, block, DensePrecision::Bf16)
    }

    pub fn from_block_with_precision(
        spec: &NemoChonkSpec,
        block: &BlockSpec,
        dense_precision: DensePrecision,
    ) -> Result<Self, String> {
        let weights_plan =
            DenseFfnWeightsPlan::from_block_with_precision(spec, block, dense_precision)?;
        Ok(Self {
            block_idx: block.block_idx,
            block_kind: block.kind,
            dim: weights_plan.dim,
            hidden_dim: weights_plan.hidden_dim,
            num_streams: weights_plan.num_streams,
            dense_precision,
            clamp_scale: spec.squared_relu_tanh_clamp_scale as f32,
            norm_eps: spec.norm_eps as f32,
            max_forget: spec.wide_residual.max_forget as f32,
            weights_plan,
        })
    }
}

/// Exact transient HBM scratch layout for one Dense FFN block pass of `rows` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseFfnScratchLayout {
    pub rows: u32,
    pub dense_precision: DensePrecision,
    pub h_in: SpanSlice,
    pub s_x: Option<SpanSlice>,
    pub ff_h: SpanSlice,
    pub ff_a: SpanSlice,
    pub s_a: Option<SpanSlice>,
    pub u_out: SpanSlice,
    pub total_bytes: u64,
}

impl DenseFfnScratchLayout {
    // TODO(rusty-bends-overhaul): slices are pairwise disjoint, 128-byte aligned, and fit in total_bytes.
    pub fn plan(cfg: &DenseFfnConfig, rows: u32) -> Result<Self, String> {
        if rows == 0 {
            return Err("DenseFfnScratchLayout requires rows > 0".into());
        }
        let r = u64::from(rows);
        let d = u64::from(cfg.dim);
        let h = u64::from(cfg.hidden_dim);
        let mut cur = LayoutCursor::new();
        let mut take = |bytes: u64| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };
        let (h_in, s_x, ff_h, ff_a, s_a, u_out) = match cfg.dense_precision {
            DensePrecision::Bf16 => (
                take(d * r * 2)?,
                None,
                take(h * r * 2)?,
                take(h * r * 2)?,
                None,
                take(d * r * 2)?,
            ),
            DensePrecision::Fp8 => (
                take(d * r)?,
                Some(take(64 * r * 4)?),
                take(h * r * 2)?,
                take(h * r)?,
                Some(take(64 * r * 4)?),
                take(d * r * 2)?,
            ),
        };
        Ok(Self {
            rows,
            dense_precision: cfg.dense_precision,
            h_in,
            s_x,
            ff_h,
            ff_a,
            s_a,
            u_out,
            total_bytes: cur.total_bytes(),
        })
    }
}

/// Emits token embedding gather + broadcast into `S` wide residual streams (`{D, T} -> {D, S, T}`).
#[allow(clippy::too_many_arguments)]
pub fn emit_embed_and_wres_init(
    launcher: &dyn KernelLauncher,
    vocab_size: u32,
    dim: u32,
    num_streams: u32,
    rows: u32,
    tok_embeddings: Span,
    token_ids: Span,
    embed_scratch: Span,
    streams_out: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    let l_emb = launcher.launch(
        K::Embed,
        &[
            (tok_embeddings, &[dim, vocab_size]),
            (token_ids, &[rows]),
            (embed_scratch, &[dim, rows]),
        ],
        &[],
        space_1d(rows)?,
    )?;
    let n_emb = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_emb), after: after.to_vec() });

    emit_wres_init(launcher, dim, num_streams, rows, embed_scratch, streams_out, &[n_emb], nodes)
}

/// Emits `nc_wres_init`: broadcasts `embed [D, rows]` BF16 to all `S` wide residual streams
/// `streams_out [D, S, rows]` BF16.
#[allow(clippy::too_many_arguments)]
pub fn emit_wres_init(
    launcher: &dyn KernelLauncher,
    dim: u32,
    num_streams: u32,
    rows: u32,
    embed: Span,
    streams_out: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    let l = launcher.launch(
        K::NcWresInit,
        &[(embed, &[dim, rows]), (streams_out, &[dim, num_streams, rows])],
        &[],
        space_2d(dim / 128, rows)?,
    )?;
    let idx = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l), after: after.to_vec() });
    Ok(idx)
}

/// Reusable wide-residual read + RMSNorm primitive (also callable by GDP / Sparse MQA mixers).
#[allow(clippy::too_many_arguments)]
pub fn emit_wres_read_norm(
    launcher: &dyn KernelLauncher,
    dim: u32,
    num_streams: u32,
    rows: u32,
    norm_eps: f32,
    streams_in: Span,
    read_logit: Span,
    norm_w: Span,
    out: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    let l = launcher.launch(
        K::NcWresReadNorm,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (read_logit, &[num_streams]),
            (norm_w, &[dim]),
            (out, &[dim, rows]),
        ],
        &[norm_eps.to_bits()],
        space_1d(rows)?,
    )?;
    let idx = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l), after: after.to_vec() });
    Ok(idx)
}

/// Reusable wide-residual write primitive with learned per-stream write & retention factors.
/// `streams_in` and `streams_out` must be disjoint.
#[allow(clippy::too_many_arguments)]
pub fn emit_wres_write(
    launcher: &dyn KernelLauncher,
    dim: u32,
    num_streams: u32,
    rows: u32,
    max_forget: f32,
    streams_in: Span,
    update: Span,
    write_logit: Span,
    retention_logit: Span,
    streams_out: Span,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if streams_in.overlaps(streams_out) {
        return Err("emit_wres_write requires disjoint streams_in and streams_out".into());
    }
    let l = launcher.launch(
        K::NcWresWrite,
        &[
            (streams_in, &[dim, num_streams, rows]),
            (update, &[dim, rows]),
            (write_logit, &[num_streams]),
            (retention_logit, &[num_streams]),
            (streams_out, &[dim, num_streams, rows]),
        ],
        &[max_forget.to_bits()],
        space_2d(dim / 128, rows)?,
    )?;
    let idx = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l), after: after.to_vec() });
    Ok(idx)
}

/// Precomputed wide-residual read+RMSNorm input produced by a fused `nc_wres_wr_rn[_fp8]` launch
/// on the preceding mixer boundary, avoiding a duplicate `NcWresReadNorm[Fp8]` pass in Dense FFN.
#[derive(Clone, Debug)]
pub enum PrecomputedDenseInput {
    Bf16 {
        h_in: Span,
        deps: Vec<usize>,
    },
    Fp8 {
        h_in_fp8: Span,
        s_x: Span,
        deps: Vec<usize>,
    },
}

/// Emits one complete Dense clamped squared-ReLU FFN block (`-`) over `rows` tokens, in either
/// BF16 or Gaudi 2 FP8-143 according to `cfg.dense_precision`.
#[allow(clippy::too_many_arguments)]
pub fn emit_dense_ffn(
    launcher: &dyn KernelLauncher,
    cfg: &DenseFfnConfig,
    w: &DenseFfnWeightSpans,
    streams_in: Span,
    streams_out: Span,
    scratch: Span,
    rows: u32,
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    emit_dense_ffn_precomputed(
        launcher,
        cfg,
        w,
        streams_in,
        streams_out,
        scratch,
        rows,
        after,
        None,
        nodes,
    )
}

/// Like [`emit_dense_ffn`], optionally consuming a precomputed `(h_in[, s_x], deps)` produced by a
/// fused `nc_wres_wr_rn[_fp8]` on the preceding mixer boundary.
#[allow(clippy::too_many_arguments)]
pub fn emit_dense_ffn_precomputed(
    launcher: &dyn KernelLauncher,
    cfg: &DenseFfnConfig,
    w: &DenseFfnWeightSpans,
    streams_in: Span,
    streams_out: Span,
    scratch: Span,
    rows: u32,
    after: &[usize],
    precomputed: Option<PrecomputedDenseInput>,
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if rows == 0 {
        return Err("emit_dense_ffn requires rows > 0".into());
    }
    if streams_in.overlaps(streams_out) {
        return Err("emit_dense_ffn requires disjoint streams_in and streams_out".into());
    }
    let sc = DenseFfnScratchLayout::plan(cfg, rows)?;
    if scratch.bytes() < sc.total_bytes {
        return Err(format!(
            "Dense FFN block {} scratch {} < required {} for {rows} rows",
            cfg.block_idx,
            scratch.bytes(),
            sc.total_bytes
        ));
    }
    let ff_h = sc.ff_h.bind(scratch)?;
    let ff_a = sc.ff_a.bind(scratch)?;
    let u_out = sc.u_out.bind(scratch)?;

    match cfg.dense_precision {
        DensePrecision::Bf16 => {
            // 1. Wide-read + RMSNorm (or consume fused mixer boundary output).
            let (h_in, h_deps) = match precomputed {
                Some(PrecomputedDenseInput::Bf16 { h_in, deps }) => (h_in, deps),
                Some(PrecomputedDenseInput::Fp8 { .. }) => {
                    return Err("BF16 Dense FFN cannot consume FP8 precomputed input".into());
                }
                None => {
                    let h_in = sc.h_in.bind(scratch)?;
                    let n_rn = emit_wres_read_norm(
                        launcher,
                        cfg.dim,
                        cfg.num_streams,
                        rows,
                        cfg.norm_eps,
                        streams_in,
                        w.ffn_read_logit,
                        w.ffn_norm_w,
                        h_in,
                        after,
                        nodes,
                    )?;
                    (h_in, vec![n_rn])
                }
            };

            // 2. w1: [rows, D] x [D_ff, D]^T -> [rows, D_ff] BF16.
            let n_w1 =
                emit_bf16_nk_rows(rows, cfg.dim, cfg.hidden_dim, [h_in, w.w1, ff_h], &h_deps, nodes)?;

            // 3. Clamped squared-ReLU activation.
            let l_act = launcher.launch(
                K::NcRelu2,
                &[(ff_h, &[cfg.hidden_dim, rows]), (ff_a, &[cfg.hidden_dim, rows])],
                &[cfg.clamp_scale.to_bits()],
                space_2d(cfg.hidden_dim / 128, rows)?,
            )?;
            let n_act = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_act), after: n_w1 });

            // 4. w2: [rows, D_ff] x [D, D_ff]^T -> [rows, D] BF16.
            let n_w2 = emit_bf16_nk_rows(
                rows,
                cfg.hidden_dim,
                cfg.dim,
                [ff_a, w.w2, u_out],
                &[n_act],
                nodes,
            )?;

            // 5. Wide-residual write.
            emit_wres_write(
                launcher,
                cfg.dim,
                cfg.num_streams,
                rows,
                cfg.max_forget,
                streams_in,
                u_out,
                w.ffn_write_logit,
                w.ffn_retention_logit,
                streams_out,
                &n_w2,
                nodes,
            )
        }
        DensePrecision::Fp8 => {
            let s_a = sc.s_a.ok_or("FP8 DenseFfnScratchLayout missing s_a")?.bind(scratch)?;
            let w1_sc = w.w1_scale.ok_or("FP8 Dense FFN missing w1_scale weight span")?;
            let w2_sc = w.w2_scale.ok_or("FP8 Dense FFN missing w2_scale weight span")?;

            // 1. Wide-read + RMSNorm + FP8 quant (or consume fused mixer boundary output).
            let (h_in, s_x, h_deps) = match precomputed {
                Some(PrecomputedDenseInput::Fp8 { h_in_fp8, s_x, deps }) => (h_in_fp8, s_x, deps),
                Some(PrecomputedDenseInput::Bf16 { .. }) => {
                    return Err("FP8 Dense FFN cannot consume BF16 precomputed input".into());
                }
                None => {
                    let h_in = sc.h_in.bind(scratch)?;
                    let s_x = sc.s_x.ok_or("FP8 DenseFfnScratchLayout missing s_x")?.bind(scratch)?;
                    let l_rn = launcher.launch(
                        K::NcWresReadNormFp8,
                        &[
                            (streams_in, &[cfg.dim, cfg.num_streams, rows]),
                            (w.ffn_read_logit, &[cfg.num_streams]),
                            (w.ffn_norm_w, &[cfg.dim]),
                            (h_in, &[cfg.dim, rows]),
                            (s_x, &[64, rows]),
                        ],
                        &[cfg.norm_eps.to_bits()],
                        space_1d(rows)?,
                    )?;
                    let n_rn = nodes.len();
                    nodes.push(Node { op: Operation::Tpc(l_rn), after: after.to_vec() });
                    (h_in, s_x, vec![n_rn])
                }
            };

            // 2. FP8 w1 GEMM -> raw unscaled BF16 ff_h.
            let n_w1 =
                emit_fp8_nk_rows(rows, cfg.dim, cfg.hidden_dim, [h_in, w.w1, ff_h], &h_deps, nodes)?;

            // 3. Descale (s_w1 * s_x) + clamped ReLU^2 + dynamic per-row FP8-143 quantization.
            let l_act = launcher.launch(
                K::NcRelu2Fp8,
                &[
                    (ff_h, &[cfg.hidden_dim, rows]),
                    (w1_sc, &[cfg.hidden_dim]),
                    (s_x, &[64, rows]),
                    (ff_a, &[cfg.hidden_dim, rows]),
                    (s_a, &[64, rows]),
                ],
                &[cfg.clamp_scale.to_bits()],
                space_1d(rows)?,
            )?;
            let n_act = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_act), after: n_w1 });

            // 4. FP8 w2 GEMM -> raw unscaled BF16 u_out.
            let n_w2 = emit_fp8_nk_rows(
                rows,
                cfg.hidden_dim,
                cfg.dim,
                [ff_a, w.w2, u_out],
                &[n_act],
                nodes,
            )?;

            // 5. Fused descale (s_w2 * s_a) + wide-residual write.
            let l_wr = launcher.launch(
                K::NcWresWriteS,
                &[
                    (streams_in, &[cfg.dim, cfg.num_streams, rows]),
                    (u_out, &[cfg.dim, rows]),
                    (w2_sc, &[cfg.dim]),
                    (s_a, &[64, rows]),
                    (w.ffn_write_logit, &[cfg.num_streams]),
                    (w.ffn_retention_logit, &[cfg.num_streams]),
                    (streams_out, &[cfg.dim, cfg.num_streams, rows]),
                ],
                &[cfg.max_forget.to_bits()],
                space_2d(cfg.dim / 128, rows)?,
            )?;
            let n_wr = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_wr), after: n_w2 });
            Ok(n_wr)
        }
    }
}

/// Emits the final wide-residual readout + RMSNorm (`streams_final -> h_final`) and LM head
/// projection (`h_final * output_w^T -> logits`) split into completion-window-safe DAG chunks
/// (`<= 64` MME tiles per chunk).
///
/// When `plan.logits_in_fp32()` is `true` (BF16 head on Nano and Flash), each chunk writes exact
/// FP32 logits directly into row-major `logits_out [rows, vocab_size]` (`F32`, pitch = `vocab_size`).
/// When `plan.precision == DensePrecision::Fp8` (requires `fp8_scratch = Some([h_fp8, h_scale, raw_tmp])`)
/// or `unemb_logits_in_fp32 == false`, writes BF16 logits into `logits_out [rows, vocab_size]` (`BF16`).
#[allow(clippy::too_many_arguments)]
pub fn emit_final_head_chunks(
    launcher: &dyn KernelLauncher,
    plan: &HeadWeightsPlan,
    w: &HeadWeightSpans,
    norm_eps: f32,
    streams_final: Span,
    h_final_scratch: Span,
    logits_out: Span,
    rows: u32,
) -> Result<Vec<Vec<Node>>, String> {
    emit_final_head_chunks_with_scratch(
        launcher,
        plan,
        w,
        norm_eps,
        streams_final,
        h_final_scratch,
        logits_out,
        None,
        rows,
    )
}

/// Like [`emit_final_head_chunks`], accepting caller-allocated FP8 transient scratch spans
/// `[h_fp8, h_scale, raw_tmp]` when `plan.precision == DensePrecision::Fp8`.
#[allow(clippy::too_many_arguments)]
pub fn emit_final_head_chunks_with_scratch(
    launcher: &dyn KernelLauncher,
    plan: &HeadWeightsPlan,
    w: &HeadWeightSpans,
    norm_eps: f32,
    streams_final: Span,
    h_final_scratch: Span,
    logits_out: Span,
    fp8_scratch: Option<[Span; 3]>,
    rows: u32,
) -> Result<Vec<Vec<Node>>, String> {
    if rows == 0 {
        return Err("emit_final_head_chunks requires rows > 0".into());
    }
    let elem_bytes = plan.logit_elem_bytes();
    let need_logits = u64::from(rows) * u64::from(plan.vocab_size) * elem_bytes;
    if logits_out.bytes() != need_logits {
        return Err(format!(
            "LM head logits_out bytes {} != expected {need_logits}",
            logits_out.bytes()
        ));
    }
    let need_h = u64::from(rows) * u64::from(plan.dim) * 2;
    if h_final_scratch.bytes() < need_h {
        return Err(format!(
            "LM head h_final_scratch bytes {} < expected {need_h}",
            h_final_scratch.bytes()
        ));
    }
    let h_final = h_final_scratch.subspan(0, need_h).map_err(|e| e.to_string())?;

    if plan.precision == DensePrecision::Fp8 {
        let [h_fp8, h_scale, raw_tmp] =
            fp8_scratch.ok_or("FP8 target LM head requires [h_fp8, h_scale, raw_tmp] scratch")?;
        let w_scale = w
            .output_w_scale
            .ok_or("FP8 target LM head missing output_w_scale weight span")?;
        let mut nodes = Vec::new();
        let n_rn = emit_wres_read_norm(
            launcher,
            plan.dim,
            plan.num_streams,
            rows,
            norm_eps,
            streams_final,
            w.final_read_logit,
            w.final_norm_w,
            h_final,
            &[],
            &mut nodes,
        )?;
        let _ = emit_fp8_head_projection(
            launcher,
            rows,
            plan.dim,
            plan.vocab_size,
            h_final,
            w.output_w,
            w_scale,
            h_fp8,
            h_scale,
            raw_tmp,
            logits_out,
            &[n_rn],
            &mut nodes,
        )?;
        return Ok(vec![nodes]);
    }

    // Chunk 0: final wide-residual readout + RMSNorm.
    let mut norm_nodes = Vec::new();
    let _ = emit_wres_read_norm(
        launcher,
        plan.dim,
        plan.num_streams,
        rows,
        norm_eps,
        streams_final,
        w.final_read_logit,
        w.final_norm_w,
        h_final,
        &[],
        &mut norm_nodes,
    )?;

    let mut chunks = vec![norm_nodes];
    if plan.logits_in_fp32() {
        let v = plan.vocab_size;
        let d = plan.dim;
        let mut col0 = 0u32;
        let mut cur_nodes: Vec<Node> = Vec::new();
        let mut cur_tiles = 0u32;
        while col0 < v {
            let cols = (v - col0).min(HEAD_F32_COLS_BLOCK);
            let w_off = u64::from(col0) * u64::from(d) * 2;
            let w_len = u64::from(cols) * u64::from(d) * 2;
            let w_sub = w.output_w.subspan(w_off, w_len).map_err(|e| e.to_string())?;
            let c_off = u64::from(col0) * 4;
            let c_sub = logits_out
                .subspan(c_off, logits_out.bytes() - c_off)
                .map_err(|e| e.to_string())?;

            let mut r0 = 0u32;
            while r0 < rows {
                let r_blk = (rows - r0).min(64);
                let a_sub = h_final
                    .subspan(u64::from(r0) * u64::from(d) * 2, u64::from(r_blk) * u64::from(d) * 2)
                    .map_err(|e| e.to_string())?;
                let c_row_off = u64::from(r0) * u64::from(v) * 4;
                let c_row = c_sub
                    .subspan(c_row_off, c_sub.bytes() - c_row_off)
                    .map_err(|e| e.to_string())?;
                let g = Fp32Gemm::new(
                    r_blk,
                    d,
                    cols,
                    BLayout::Nk,
                    Bf16Matrix::new(a_sub.address(), a_sub.bytes(), d),
                    Bf16Matrix::new(w_sub.address(), w_sub.bytes(), d),
                    Fp32Matrix::new(c_row.address(), c_row.bytes(), v),
                )
                .map_err(|e| format!("LM head Fp32Gemm({r_blk}, {d}, {cols}): {e:?}"))?;
                let tc = g.tile_count();
                if tc > 64 {
                    return Err(format!(
                        "LM head Fp32Gemm({r_blk}, {d}, {cols}) tile_count {tc} exceeds 64"
                    ));
                }
                if ((rows > 1) || (cur_tiles + tc > 64)) && !cur_nodes.is_empty() {
                    chunks.push(std::mem::take(&mut cur_nodes));
                    cur_tiles = 0;
                }
                cur_nodes.push(Node { op: Operation::Fp32(g), after: vec![] });
                cur_tiles += tc;
                r0 += r_blk;
            }
            col0 += cols;
        }
        if !cur_nodes.is_empty() {
            chunks.push(cur_nodes);
        }
    } else {
        let mut gemm_nodes = Vec::new();
        let _ = emit_bf16_nk_rows(
            rows,
            plan.dim,
            plan.vocab_size,
            [h_final, w.output_w, logits_out],
            &[],
            &mut gemm_nodes,
        )?;
        chunks.push(gemm_nodes);
    }
    Ok(chunks)
}

/// Required TPC kernel files for one BF16 Dense FFN block (`-`).
pub const DENSE_FFN_REQUIRED_KERNELS: &[&str] = &[
    DEFS[K::NcRelu2.idx()].file,
    DEFS[K::NcWresReadNorm.idx()].file,
    DEFS[K::NcWresWrite.idx()].file,
];

/// Required TPC kernel files for one FP8 Dense FFN block (`-`).
pub const DENSE_FFN_FP8_REQUIRED_KERNELS: &[&str] = &[
    DEFS[K::NcWresReadNormFp8.idx()].file,
    DEFS[K::NcRelu2Fp8.idx()].file,
    DEFS[K::NcWresWriteS.idx()].file,
];

/// [`BlockKindImpl`] adapter for one Dense FFN block (`-`).
pub struct NemoChonkDenseFfnBlock {
    pub cfg: DenseFfnConfig,
}

impl NemoChonkDenseFfnBlock {
    pub fn new(spec: &NemoChonkSpec, block: &BlockSpec) -> Result<Self, String> {
        Self::new_with_precision(spec, block, DensePrecision::Bf16)
    }

    pub fn new_with_precision(
        spec: &NemoChonkSpec,
        block: &BlockSpec,
        dense_precision: DensePrecision,
    ) -> Result<Self, String> {
        Ok(Self {
            cfg: DenseFfnConfig::from_block_with_precision(spec, block, dense_precision)?,
        })
    }
}

impl BlockKindImpl for NemoChonkDenseFfnBlock {
    fn kind(&self) -> SublayerKind {
        SublayerKind::DenseFfn
    }

    fn plan_bytes(&self, req: &BlockPlanRequest) -> Result<BlockBytes, String> {
        req.validate()?;
        if req.kind != SublayerKind::DenseFfn {
            return Err(format!("NemoChonkDenseFfnBlock got non-Dense kind {:?}", req.kind));
        }
        let step_scratch = DenseFfnScratchLayout::plan(&self.cfg, req.max_step_rows)?.total_bytes;
        let tile_scratch = DenseFfnScratchLayout::plan(&self.cfg, req.tile_rows)?.total_bytes;
        let command_bytes = aligned_cl(64 * 1024)?;
        Ok(BlockBytes {
            weights: self.cfg.weights_plan.total_bytes,
            kv_cache_per_lane: 0,
            state_per_lane: 0,
            prefix_state_per_slot: 0,
            step_scratch,
            tile_scratch,
            command_bytes,
            route_bytes: 0,
            host_upload_scratch: self.cfg.weights_plan.host_upload_scratch,
            shared_resident: 0,
        })
    }

    fn state_layout(&self, req: &BlockPlanRequest) -> Result<Vec<StateBufferDesc>, String> {
        req.validate()?;
        Ok(Vec::new())
    }

    fn required_kernels(&self) -> &'static [&'static str] {
        match self.cfg.dense_precision {
            DensePrecision::Bf16 => DENSE_FFN_REQUIRED_KERNELS,
            DensePrecision::Fp8 => DENSE_FFN_FP8_REQUIRED_KERNELS,
        }
    }

    fn program_specs(&self, req: &BlockPlanRequest) -> Result<Vec<ProgramSpec>, String> {
        req.validate()?;
        Ok(vec![
            ProgramSpec {
                name: format!("dense_b{}_step_r{}", self.cfg.block_idx, req.max_step_rows),
                role: ProgramRole::DecodeStep { rows: req.max_step_rows },
                max_nodes: 8,
                command_bytes: 32 * 1024,
            },
            ProgramSpec {
                name: format!("dense_b{}_tile_r{}", self.cfg.block_idx, req.tile_rows),
                role: ProgramRole::PrefillTile { tile_rows: req.tile_rows },
                max_nodes: 8,
                command_bytes: 32 * 1024,
            },
        ])
    }

    fn emit_step(
        &self,
        ctx: &BlockExecCtx<'_>,
        step: &StepArgs<'_>,
        out: &mut dyn DagEmitter,
    ) -> Result<(), String> {
        for &kname in self.required_kernels() {
            out.require_kernel(kname)?;
        }
        let _w = DenseFfnWeightSpans::from_map(ctx.weights, self.cfg.block_idx)?;
        let need_scratch = DenseFfnScratchLayout::plan(&self.cfg, step.total_rows)?.total_bytes;
        if ctx.scratch.bytes() < need_scratch {
            return Err(format!(
                "Dense FFN block {} scratch {} < required {} for {} rows",
                self.cfg.block_idx,
                ctx.scratch.bytes(),
                need_scratch,
                step.total_rows
            ));
        }
        Ok(())
    }

    fn emit_tile(
        &self,
        ctx: &BlockExecCtx<'_>,
        tile: &TileArgs,
        out: &mut dyn DagEmitter,
    ) -> Result<(), String> {
        for &kname in self.required_kernels() {
            out.require_kernel(kname)?;
        }
        let _w = DenseFfnWeightSpans::from_map(ctx.weights, self.cfg.block_idx)?;
        let need_scratch = DenseFfnScratchLayout::plan(&self.cfg, tile.tile_rows)?.total_bytes;
        if ctx.scratch.bytes() < need_scratch {
            return Err(format!(
                "Dense FFN block {} scratch {} < required {} for tile_rows={}",
                self.cfg.block_idx,
                ctx.scratch.bytes(),
                need_scratch,
                tile.tile_rows
            ));
        }
        Ok(())
    }
}

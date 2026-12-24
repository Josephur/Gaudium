//! DFlash2 speculative decoding for Muse Glimmer 1.5 30B Direct-SCAL.
//!
//! The drafter is the official `Muse-Glimmer-1.5-30B-assistant` checkpoint
//! (`DFlash2DraftModel`): a 5-layer Qwen3-style model that drafts a 15-token
//! continuation from a 16-row block (`[anchor, MASK x 15]`) in one parallel
//! pass. It conditions on the target's residual-stream outputs at layers
//! `[1, 13, 25, 37, 49]` (concatenated, projected by `fc`, RMS-normalized by
//! `hidden_norm`), injected into per-layer SWA ring context K/V caches; the
//! block itself is embedded from the target's raw `embed_tokens`. Each layer
//! applies two-tap dynamic grouped convolutions (group size 16, coefficients
//! from `kernel_projection`) around its attention and MLP sublayers. The card
//! scores the per-position top-16 candidates with the pairwise selector
//! `S_s(a, b) = U_{s+1}(b) + <A(a) * H(h_{s+1}), B(b)>` (rank-256 codebooks),
//! anchored at the last verified token, and [`Rows::grow`] spends the 15 rows
//! of a block on the likeliest continuations.
//!
//! Verification is the 16-row target block pass. Only drafts of the block's
//! chain are accepted, each if it is the target's own token after the row
//! before it, and the target's token behind the last of them follows, so the
//! output is token-identical to the K=0 stream at the same precision.
use super::{
    abi::{Bound, Texts},
    catalog::Slots,
    layout::{ModelLayout, DRAFT_SELECT_GEOM},
    product::Dense,
    runtime::{append_head_nodes, append_part, DraftDags, ResidentModel},
    Result, DG_FC_IN, DG_KP, DG_KV_DIM, DG_LAYERS, DG_MASK_TOKEN, DG_Q_DIM, HEAD_DIM,
    HEAD_BLOCKS, HIDDEN, INTER, PREFILL_ROWS, ROWS, SELECTOR_RANK, SWA_RING, VOCAB,
};
use crate::engine::direct_load::{self, check_stop};
use crate::engine::direct_select::{self, SelectKernels};
use crate::engine::direct_trace;
use crate::engine::draft_rows::{Lattice, Rows, Verdict};
use crate::engine::fp8_onescale::{self, sidx};
use crate::live_profile::{part, Phase};
use crate::safetensors::SafetensorsStore;
use crate::sampler::DevSampleParams;
use g2cf_exec::{
    arena::{Arena, Span},
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagSession},
};
use std::path::Path;

/// Sentinel cap passed to `mg_logit_softcap` when a drafter checkpoint sets no
/// `final_logit_softcapping`: `1/65536 = 2^-16` is exact in IEEE-754 and keeps
/// `|x / cap| <= 0.015625` (the kernel's small-value branch) for all normal BF16
/// logits `|x| <= 1024`, so `bf16(bf16(tanh(bf16(x / cap))) * cap) == x` bit-for-bit
/// while padded columns `>= VOCAB` are still masked to `-1000.0`.
pub(super) const NO_SOFTCAP: f32 = 65536.0;

/// Output logit scaling parsed from a drafter checkpoint's `config.json`.
/// Defaults to `(mult = 1.0, cap = NO_SOFTCAP)` when absent (as in Muse Glimmer 1.5's
/// assistant); older assistants that set `output_multiplier` / `final_logit_softcapping`
/// get their configured values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct DraftLogitScale {
    pub(super) mult: f32,
    pub(super) cap: f32,
    pub(super) capped: bool,
}

impl Default for DraftLogitScale {
    fn default() -> Self {
        Self {
            mult: 1.0,
            cap: NO_SOFTCAP,
            capped: false,
        }
    }
}

fn parse_draft_logit_scale_json(text: &str) -> Result<DraftLogitScale> {
    let root = crate::json::parse_json(text).map_err(|e| format!("drafter config.json: {e}"))?;
    let tc = root.get("text_config");
    let lookup = |key: &str| -> Result<Option<f64>> {
        let val = root.get(key).or_else(|| tc.and_then(|t| t.get(key)));
        match val {
            None | Some(crate::json::JsonValue::Null) => Ok(None),
            Some(v) => {
                let n = v.as_f64().ok_or_else(|| format!("drafter config.json: {key} is not a number"))?;
                if !n.is_finite() || n <= 0.0 {
                    return Err(format!("drafter config.json: {key} must be finite and > 0, got {n}").into());
                }
                Ok(Some(n))
            }
        }
    };
    let mult = lookup("output_multiplier")?.unwrap_or(1.0) as f32;
    let cap_opt = lookup("final_logit_softcapping")?;
    let (cap, capped) = match cap_opt {
        Some(c) => (c as f32, true),
        None => (NO_SOFTCAP, false),
    };
    if !mult.is_finite() || mult <= 0.0 || !cap.is_finite() || cap <= 0.0 {
        return Err(format!("drafter config.json: invalid logit scale mult={mult} cap={cap}").into());
    }
    Ok(DraftLogitScale { mult, cap, capped })
}

pub(super) fn read_draft_logit_scale(draft_dir: &Path) -> Result<DraftLogitScale> {
    let path = draft_dir.join("config.json");
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("read drafter config {}: {e}", path.display()))?;
    parse_draft_logit_scale_json(&text)
}

type Nodes = Vec<Node>;

fn push(nodes: &mut Nodes, op: Operation, after: Vec<usize>) -> usize {
    let id = nodes.len();
    nodes.push(Node { op, after });
    id
}

fn gemms(
    nodes: &mut Nodes,
    d: Dense,
    bufs: [g2cf_exec::arena::Span; 3],
    after: Vec<usize>,
) -> Result<Vec<usize>> {
    let ops = d.products(bufs)?;
    let mut ids = Vec::with_capacity(ops.len());
    for op in ops {
        ids.push(push(nodes, op, after.clone()));
    }
    Ok(ids)
}

fn gemm1(
    nodes: &mut Nodes,
    d: Dense,
    bufs: [g2cf_exec::arena::Span; 3],
    after: Vec<usize>,
) -> Result<usize> {
    let ids = gemms(nodes, d, bufs, after)?;
    if ids.len() != 1 {
        return Err(format!("expected 1 GEMM op for {d:?}, got {}", ids.len()).into());
    }
    Ok(ids[0])
}

/// Conservative power-of-two FP8 activation exponents for the 5-layer drafter and its
/// drafter-only `lm_head`: zero saturation up to `+-120` (`ka = 1`) / `+-240` (`ka = 0`) and
/// `ka + kb <= 10` so BF16 MME outputs never overflow.
// TODO(rusty-bends-overhaul): every drafter FP8 output factor `2^(ka + kb)` is cancelled
// bit-exactly by power-of-two scaling in `dl.scale`, `conv_base_out`+out-half `conv_proj`,
// or the head's caps (`append_head_nodes`), leaving the target BF16 `lm_head` untouched.
const DRAFT_KA_AO: i32 = 1;
const DRAFT_KA_MLP: i32 = 1;
const DRAFT_KA_ACT: i32 = 0;
const DRAFT_KA_LM: i32 = 1;

fn tpc_scalars(
    nodes: &mut Nodes,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slot: usize,
    texts: &Texts,
    views: &[g2cf_exec::arena::Span],
    scalars: &[u32],
    after: Vec<usize>,
) -> Result<usize> {
    let args = texts.programs[slot].args_with_scalars(views, scalars)?;
    Ok(push(
        nodes,
        Operation::Tpc(bound.launch_with_scalars(b, slot, &args, scalars)?),
        after,
    ))
}

fn tpc(
    nodes: &mut Nodes,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slot: usize,
    texts: &Texts,
    views: &[g2cf_exec::arena::Span],
    after: Vec<usize>,
) -> Result<usize> {
    let args = texts.programs[slot].args(views)?;
    Ok(push(nodes, Operation::Tpc(bound.launch(b, slot, &args)?), after))
}

// ---------------------------------------------------------------------------
// DAG builders (single-assignment, packed via prepare_tiled_mixed_pipeline)
// ---------------------------------------------------------------------------

fn build_fc_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<Nodes> {
    let d = &layout.draft;
    let mut n = Vec::with_capacity(10);
    // Five contiguous per-tap packed NK GEMMs + binary add tree + hidden_norm.
    let ops = super::product::fc_products(
        layout.block.taps_cat,
        d.fc,
        [d.ctx_p1, d.ctx_p2, d.ctx_p3, d.ctx_p4, d.ctx_p5],
    )?;
    let mut g = Vec::with_capacity(ops.len());
    for op in ops {
        g.push(push(&mut n, op, vec![]));
    }
    let s1 = tpc(
        &mut n,
        b,
        bound,
        slots.dg_add,
        texts,
        &[d.ctx_p1, d.ctx_p2, d.ctx_s1],
        vec![g[0], g[1]],
    )?;
    let s2 = tpc(
        &mut n,
        b,
        bound,
        slots.dg_add,
        texts,
        &[d.ctx_p3, d.ctx_p4, d.ctx_s2],
        vec![g[2], g[3]],
    )?;
    let s3 = tpc(
        &mut n,
        b,
        bound,
        slots.dg_add,
        texts,
        &[d.ctx_s1, d.ctx_s2, d.ctx_s3],
        vec![s1, s2],
    )?;
    let s4 = tpc(
        &mut n,
        b,
        bound,
        slots.dg_add,
        texts,
        &[d.ctx_s3, d.ctx_p5, d.ctx_fc],
        vec![s3, g[4]],
    )?;
    tpc(
        &mut n,
        b,
        bound,
        slots.rmsnorm_plain_rows,
        texts,
        &[d.ctx_fc, d.hidden_norm, d.ctx_nrm],
        vec![s4],
    )?;
    Ok(n)
}

fn build_ctx_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
) -> Result<Nodes> {
    let d = &layout.draft;
    let dl = &d.layers[layer];
    let mut n = Vec::with_capacity(3);
    let nk = gemm1(
        &mut n,
        Dense::draft_nk(ROWS, HIDDEN, DG_KV_DIM),
        [d.ctx_nrm, dl.k_proj, d.ctx_k],
        vec![],
    )?;
    let nv = gemm1(
        &mut n,
        Dense::draft_nk(ROWS, HIDDEN, DG_KV_DIM),
        [d.ctx_nrm, dl.v_proj, d.ctx_v],
        vec![],
    )?;
    tpc(
        &mut n,
        b,
        bound,
        slots.dg_ctx_prep,
        texts,
        &[
            d.ctx_k,
            d.ctx_v,
            layout.block.cursor,
            layout.rope_cos,
            layout.rope_sin,
            dl.k_norm,
            dl.k_cache,
            dl.v_cache,
        ],
        vec![nk, nv],
    )?;
    Ok(n)
}

fn build_dg_embed_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<Nodes> {
    let d = &layout.draft;
    let mut n = Vec::with_capacity(1);
    tpc(
        &mut n,
        b,
        bound,
        slots.dg_embed,
        texts,
        &[layout.embed_tokens, d.ids, d.str_a],
        vec![],
    )?;
    Ok(n)
}

/// Complete single-DAG drafter layer (attention + dynamic convs + SwiGLU MLP)
/// over the 2560-slot SWA ring. Ping-pongs residual stream `str_a <-> str_b`
/// by layer parity so every span inside the DAG is single-assignment.
fn build_dg_layer_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
) -> Result<Nodes> {
    let d = &layout.draft;
    let dl = &d.layers[layer];
    let (inp, out) = if layer % 2 == 0 {
        (d.str_a, d.str_b)
    } else {
        (d.str_b, d.str_a)
    };
    let mut n = Vec::with_capacity(42);

    // Attention branch: norm -> conv coefficients -> conv_in -> QKV -> SWA ring attn -> o_proj -> conv_out -> residual add.
    let n_norm = tpc(
        &mut n,
        b,
        bound,
        slots.rmsnorm_plain_rows,
        texts,
        &[inp, dl.in_norm, d.nrm],
        vec![],
    )?;
    let n_coef = gemm1(
        &mut n,
        Dense::draft_nk(ROWS, HIDDEN, DG_KP),
        [d.nrm, dl.attn_conv_proj, d.coef_bf],
        vec![n_norm],
    )?;
    let n_cast = tpc(
        &mut n,
        b,
        bound,
        slots.dg_cast,
        texts,
        &[d.coef_bf, d.coef_f32],
        vec![n_coef],
    )?;
    let n_convin = tpc(
        &mut n,
        b,
        bound,
        slots.dg_conv_in,
        texts,
        &[d.nrm, d.coef_f32, dl.attn_conv_base_in, d.aux_a],
        vec![n_norm, n_cast],
    )?;
    let n_q = gemm1(
        &mut n,
        Dense::draft_nk(ROWS, HIDDEN, DG_Q_DIM),
        [d.aux_a, dl.q_proj, d.q_buf],
        vec![n_convin],
    )?;
    let n_k = gemm1(
        &mut n,
        Dense::draft_nk(ROWS, HIDDEN, DG_KV_DIM),
        [d.aux_a, dl.k_proj, d.kv_k],
        vec![n_convin],
    )?;
    let n_v = gemm1(
        &mut n,
        Dense::draft_nk(ROWS, HIDDEN, DG_KV_DIM),
        [d.aux_a, dl.v_proj, d.kv_v],
        vec![n_convin],
    )?;
    let n_prep = tpc(
        &mut n,
        b,
        bound,
        slots.dg_attn_prep,
        texts,
        &[
            d.q_buf,
            d.kv_k,
            d.kv_v,
            d.cursor,
            layout.rope_cos,
            layout.rope_sin,
            dl.q_norm,
            dl.k_norm,
            d.q_grouped,
            dl.k_cache,
            dl.v_cache,
        ],
        vec![n_q, n_k, n_v],
    )?;
    let n_qk = gemms(
        &mut n,
        Dense::dg_attn_scores(64, SWA_RING),
        [d.q_grouped, dl.k_cache, d.scores_all[layer]],
        vec![n_prep],
    )?;
    let n_sm = tpc(
        &mut n,
        b,
        bound,
        slots.dg_softmax,
        texts,
        &[d.scores_all[layer], d.cursor, d.probs],
        n_qk,
    )?;
    let n_pv = gemms(
        &mut n,
        Dense::dg_attn_values(64, SWA_RING),
        [d.probs, dl.v_cache, d.ao_grouped_all[layer]],
        vec![n_sm],
    )?;
    let f8 = if d.fp8 {
        Some(slots.fp8.ok_or("missing FP8 drafter kernel slots")?)
    } else {
        None
    };
    let n_o = if let Some(f8) = f8 {
        let cs = 2f32.powi(DRAFT_KA_AO).to_bits();
        let n_ung = tpc_scalars(
            &mut n,
            b,
            bound,
            f8.dg_ungroup,
            texts,
            &[d.ao_grouped_all[layer], d.ao_flat_fp8],
            &[ROWS, cs],
            n_pv,
        )?;
        gemm1(
            &mut n,
            Dense::draft_fp8_nk(ROWS, DG_Q_DIM, HIDDEN),
            [d.ao_flat_fp8, dl.o_proj, d.o_buf],
            vec![n_ung],
        )?
    } else {
        let n_ung = tpc(
            &mut n,
            b,
            bound,
            slots.dg_ungroup,
            texts,
            &[d.ao_grouped_all[layer], d.ao_flat],
            n_pv,
        )?;
        gemm1(
            &mut n,
            Dense::draft_nk(ROWS, DG_Q_DIM, HIDDEN),
            [d.ao_flat, dl.o_proj, d.o_buf],
            vec![n_ung],
        )?
    };
    let n_convout = tpc(
        &mut n,
        b,
        bound,
        slots.dg_conv_out,
        texts,
        &[d.o_buf, d.coef_f32, dl.attn_conv_base_out, d.aux_b],
        vec![n_o, n_cast],
    )?;
    let n_sum = tpc(
        &mut n,
        b,
        bound,
        slots.dg_add,
        texts,
        &[d.aux_b, inp, d.aux_c],
        vec![n_convout],
    )?;

    // MLP branch: post-attention norm -> conv coefficients -> conv_in -> SwiGLU -> conv_out -> residual add.
    let n_norm2 = tpc(
        &mut n,
        b,
        bound,
        slots.rmsnorm_plain_rows,
        texts,
        &[d.aux_c, dl.post_attn_norm, d.nrm2],
        vec![n_sum],
    )?;
    let n_coefm = gemm1(
        &mut n,
        Dense::draft_nk(ROWS, HIDDEN, DG_KP),
        [d.nrm2, dl.mlp_conv_proj, d.coef_m_bf],
        vec![n_norm2],
    )?;
    let n_castm = tpc(
        &mut n,
        b,
        bound,
        slots.dg_cast,
        texts,
        &[d.coef_m_bf, d.coef_m_f32],
        vec![n_coefm],
    )?;
    let n_down = if let Some(f8) = f8 {
        let cs = 2f32.powi(DRAFT_KA_MLP).to_bits();
        let n_convinm = tpc_scalars(
            &mut n,
            b,
            bound,
            f8.dg_conv_in,
            texts,
            &[d.nrm2, d.coef_m_f32, dl.mlp_conv_base_in, d.aux_d_fp8],
            &[ROWS, 0, DG_KP / 4, cs],
            vec![n_norm2, n_castm],
        )?;
        let n_gate = gemm1(
            &mut n,
            Dense::draft_fp8_nk(ROWS, HIDDEN, INTER),
            [d.aux_d_fp8, dl.mlp_gate, d.mlp_gate],
            vec![n_convinm],
        )?;
        let n_up = gemm1(
            &mut n,
            Dense::draft_fp8_nk(ROWS, HIDDEN, INTER),
            [d.aux_d_fp8, dl.mlp_up, d.mlp_up],
            vec![n_convinm],
        )?;
        let n_swi = tpc(
            &mut n,
            b,
            bound,
            f8.swiglu_rows,
            texts,
            &[d.mlp_gate, d.mlp_up, dl.scale, d.mlp_act_fp8],
            vec![n_gate, n_up],
        )?;
        gemm1(
            &mut n,
            Dense::draft_fp8_nk(ROWS, INTER, HIDDEN),
            [d.mlp_act_fp8, dl.mlp_down, d.mlp_down],
            vec![n_swi],
        )?
    } else {
        let n_convinm = tpc(
            &mut n,
            b,
            bound,
            slots.dg_conv_in,
            texts,
            &[d.nrm2, d.coef_m_f32, dl.mlp_conv_base_in, d.aux_d],
            vec![n_norm2, n_castm],
        )?;
        let n_gate = gemm1(
            &mut n,
            Dense::draft_nk(ROWS, HIDDEN, INTER),
            [d.aux_d, dl.mlp_gate, d.mlp_gate],
            vec![n_convinm],
        )?;
        let n_up = gemm1(
            &mut n,
            Dense::draft_nk(ROWS, HIDDEN, INTER),
            [d.aux_d, dl.mlp_up, d.mlp_up],
            vec![n_convinm],
        )?;
        let n_swi = tpc(
            &mut n,
            b,
            bound,
            slots.swiglu_rows,
            texts,
            &[d.mlp_gate, d.mlp_up, d.mlp_act],
            vec![n_gate, n_up],
        )?;
        gemm1(
            &mut n,
            Dense::draft_nk(ROWS, INTER, HIDDEN),
            [d.mlp_act, dl.mlp_down, d.mlp_down],
            vec![n_swi],
        )?
    };
    let n_convoutm = tpc(
        &mut n,
        b,
        bound,
        slots.dg_conv_out,
        texts,
        &[d.mlp_down, d.coef_m_f32, dl.mlp_conv_base_out, d.final_hidden],
        vec![n_down, n_castm],
    )?;
    tpc(
        &mut n,
        b,
        bound,
        slots.dg_add,
        texts,
        &[d.final_hidden, d.aux_c, out],
        vec![n_convoutm],
    )?;
    Ok(n)
}

fn build_dg_readout_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    draft_scale: DraftLogitScale,
    draft_lm_kb: Option<i32>,
) -> Result<Nodes> {
    let d = &layout.draft;
    let sc = &layout.block;
    let final_stream = if DG_LAYERS % 2 == 1 {
        d.str_b
    } else {
        d.str_a
    };
    let mut n = Vec::with_capacity(2 + 2 * HEAD_BLOCKS);
    let (dense, input, weights, factor): (fn(u32) -> Dense, _, _, _) = if d.fp8 {
        let f8 = slots.fp8.ok_or("missing FP8 drafter kernel slots")?;
        let kb_lm = draft_lm_kb.ok_or("missing FP8 draft lm_head scale exponent")?;
        let cs = 2f32.powi(DRAFT_KA_LM).to_bits();
        let views = [final_stream, d.final_norm, d.final_hidden, d.final_hidden_fp8];
        tpc_scalars(&mut n, b, bound, f8.dg_rmsnorm_both, texts, &views, &[super::RMS_EPS.to_bits(), 0, cs], vec![])?;
        let factor = draft_scale.mult * 2f32.powi(-(DRAFT_KA_LM + kb_lm));
        (|n| Dense::draft_fp8_nk(ROWS, HIDDEN, n), d.final_hidden_fp8, d.lm_head_fp8, factor)
    } else {
        tpc(&mut n, b, bound, slots.rmsnorm_plain_rows, texts, &[final_stream, d.final_norm, d.final_hidden], vec![])?;
        (|n| Dense::draft_nk(ROWS, HIDDEN, n), d.final_hidden, layout.lm_head, draft_scale.mult)
    };
    let spans = [input, weights, sc.logits_raw, sc.logits_out];
    append_head_nodes(&mut n, bound.binder(b), &slots.head_cap[1], dense, spans, [factor, draft_scale.cap])?;
    Ok(n)
}

/// The drafter's readout and the selection of the drafted tokens from its logits.
#[allow(clippy::too_many_arguments)]
fn build_draft_end(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    select: &SelectKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    draft_scale: DraftLogitScale,
    draft_lm_kb: Option<i32>,
) -> Result<Nodes> {
    let d = &layout.draft;
    let mut nodes = build_dg_readout_nodes(b, bound, slots, texts, layout, draft_scale, draft_lm_kb)?;
    direct_select::append_select_nodes(
        &mut nodes,
        b,
        select,
        DRAFT_SELECT_GEOM,
        d.select_w,
        d.select_sc,
        layout.block.logits_out,
        d.final_hidden,
        d.ids,
        vec![],
        vec![],
    )?;
    Ok(nodes)
}

fn build_pf_fc_nodes_for(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    taps_cat: g2cf_exec::arena::Span,
) -> Result<Nodes> {
    let d = &layout.draft;
    let mut n = Vec::with_capacity(10);
    let ops = super::product::fc_products_rows(
        PREFILL_ROWS,
        taps_cat,
        d.fc,
        [d.pf_ctx_p1, d.pf_ctx_p2, d.pf_ctx_p3, d.pf_ctx_p4, d.pf_ctx_p5],
    )?;
    let mut g = Vec::with_capacity(ops.len());
    for op in ops {
        g.push(push(&mut n, op, vec![]));
    }
    let s1 = tpc(&mut n, b, bound, slots.pf_dg_add, texts, &[d.pf_ctx_p1, d.pf_ctx_p2, d.pf_ctx_s1], vec![g[0], g[1]])?;
    let s2 = tpc(&mut n, b, bound, slots.pf_dg_add, texts, &[d.pf_ctx_p3, d.pf_ctx_p4, d.pf_ctx_s2], vec![g[2], g[3]])?;
    let s3 = tpc(&mut n, b, bound, slots.pf_dg_add, texts, &[d.pf_ctx_s1, d.pf_ctx_s2, d.pf_ctx_s3], vec![s1, s2])?;
    let s4 = tpc(&mut n, b, bound, slots.pf_dg_add, texts, &[d.pf_ctx_s3, d.pf_ctx_p5, d.pf_ctx_fc], vec![s3, g[4]])?;
    tpc(&mut n, b, bound, slots.pf_rmsnorm_plain, texts, &[d.pf_ctx_fc, d.hidden_norm, d.pf_ctx_nrm], vec![s4])?;
    Ok(n)
}

fn build_pf_ctx_nodes_for(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    cursor: g2cf_exec::arena::Span,
    layer: usize,
) -> Result<Nodes> {
    let d = &layout.draft;
    let dl = &d.layers[layer];
    let mut n = Vec::with_capacity(3);
    let nk = gemm1(&mut n, Dense::draft_nk(PREFILL_ROWS, HIDDEN, DG_KV_DIM), [d.pf_ctx_nrm, dl.k_proj, d.pf_ctx_k], vec![])?;
    let nv = gemm1(&mut n, Dense::draft_nk(PREFILL_ROWS, HIDDEN, DG_KV_DIM), [d.pf_ctx_nrm, dl.v_proj, d.pf_ctx_v], vec![])?;
    tpc(
        &mut n,
        b,
        bound,
        slots.pf_dg_ctx_prep,
        texts,
        &[
            d.pf_ctx_k,
            d.pf_ctx_v,
            cursor,
            layout.rope_cos,
            layout.rope_sin,
            dl.k_norm,
            dl.k_cache,
            dl.v_cache,
        ],
        vec![nk, nv],
    )?;
    Ok(n)
}

pub(super) fn prepare_draft_dags(
    session: &mut DagSession,
    bound: &Bound<'_>,
    select: &SelectKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    draft_scale: DraftLogitScale,
    draft_lm_kb: Option<i32>,
) -> Result<DraftDags> {
    let d = &layout.draft;
    let ctx_reuse = [d.ctx_k, d.ctx_v];
    let ctx_whole = session.prepare_tiled_windows_reusing(&ctx_reuse, |b| {
        let mut all = build_fc_nodes(b, bound, slots, texts, layout)?;
        for n in &mut all { n.after.clear(); }
        let mut prev_prep: Option<usize> = None;
        for l in 0..DG_LAYERS {
            let start = all.len();
            all.extend(build_ctx_nodes(b, bound, slots, texts, layout, l)?);
            for n in &mut all[start..] { n.after.clear(); }
            if let Some(p) = prev_prep {
                all[start].after.push(p);
                if start + 1 < all.len() { all[start + 1].after.push(p); }
            }
            prev_prep = Some(all.len() - 1);
        }
        Ok(b.with_tiled_reuse(all, &ctx_reuse).map_err(|e| format!("ctx_whole edges: {e}"))?)
    }).map_err(|e| format!("ctx_whole prep: {e}"))?;

    let pf_ctx_reuse = [d.pf_ctx_k, d.pf_ctx_v];
    let mut build_pf_ctx_dag = |taps_cat: g2cf_exec::arena::Span, cursor: g2cf_exec::arena::Span, label: &str| -> Result<_> {
        Ok(session.prepare_tiled_windows_reusing(&pf_ctx_reuse, |b| {
            let mut all = build_pf_fc_nodes_for(b, bound, slots, texts, layout, taps_cat)?;
            for n in &mut all { n.after.clear(); }
            let mut prev_prep: Option<usize> = None;
            for l in 0..DG_LAYERS {
                let start = all.len();
                all.extend(build_pf_ctx_nodes_for(b, bound, slots, texts, layout, cursor, l)?);
                for n in &mut all[start..] { n.after.clear(); }
                if let Some(p) = prev_prep {
                    all[start].after.push(p);
                    if start + 1 < all.len() { all[start + 1].after.push(p); }
                }
                prev_prep = Some(all.len() - 1);
            }
            Ok(b.with_tiled_reuse(all, &pf_ctx_reuse).map_err(|e| format!("{label} edges: {e}"))?)
        }).map_err(|e| format!("{label} prep: {e}"))?)
    };
    let pf_ctx_whole = build_pf_ctx_dag(layout.prefill.taps_cat, layout.prefill.cursors[0], "pf_ctx_whole")?;
    let pf_ctx_whole_b = build_pf_ctx_dag(layout.prefill_b.taps_cat, layout.prefill_b.cursors[0], "pf_ctx_whole_b")?;

    let mut draft_reuse = vec![
        d.str_a, d.str_b, d.aux_a, d.aux_b, d.aux_c, d.aux_d, d.nrm, d.nrm2,
        d.coef_bf, d.coef_f32, d.coef_m_bf, d.coef_m_f32, d.q_buf, d.kv_k, d.kv_v,
        d.q_grouped, d.probs, d.ao_flat, d.o_buf,
        d.mlp_gate, d.mlp_up, d.mlp_act, d.mlp_down, d.final_hidden, layout.block.logits_out,
    ];
    if d.fp8 {
        draft_reuse.extend([d.aux_d_fp8, d.ao_flat_fp8, d.mlp_act_fp8, d.final_hidden_fp8]);
    }
    let draft_whole = session.prepare_tiled_windows_reusing(&draft_reuse, |b| {
        let mut all = build_dg_embed_nodes(b, bound, slots, texts, layout)?;
        for n in &mut all { n.after.clear(); }
        let mut prev_tail = all.len() - 1;
        for l in 0..DG_LAYERS {
            let start = all.len();
            all.extend(build_dg_layer_nodes(b, bound, slots, texts, layout, l)?);
            for n in &mut all[start..] { n.after.clear(); }
            all[start].after.push(prev_tail);
            prev_tail = all.len() - 1;
        }
        let r_start = all.len();
        append_part(&mut all, build_draft_end(b, bound, select, slots, texts, layout, draft_scale, draft_lm_kb)?);
        all[r_start].after.push(prev_tail);
        Ok(b.with_tiled_reuse(all, &draft_reuse).map_err(|e| format!("draft_whole edges: {e}"))?)
    }).map_err(|e| format!("draft_whole prep: {e}"))?;

    Ok(DraftDags {
        ctx_whole,
        pf_ctx_whole,
        pf_ctx_whole_b,
        draft_whole,
    })
}

/// Times the operations of the drafter's block by themselves and together (`direct_trace::solo`, `group`): one of its
/// layers, and the readout with the selection.
#[allow(clippy::too_many_arguments)]
pub(super) fn time_draft_ops(
    session: &mut DagSession,
    bound: &Bound<'_>,
    select: &SelectKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    draft_scale: DraftLogitScale,
    draft_lm_kb: Option<i32>,
    sram: Span,
) -> Result<()> {
    let buffers = [Arena::hbm(layout.base, layout.total_bytes)?.backing(), sram];
    for layer in [true, false] {
        let mut seen = Vec::new();
        let dag = session.prepare_tiled_windows_reusing(&buffers, |b| {
            seen = if layer {
                build_dg_layer_nodes(b, bound, slots, texts, layout, 0)?
            } else {
                build_draft_end(b, bound, select, slots, texts, layout, draft_scale, draft_lm_kb)?
            };
            Ok(vec![Node { op: seen[0].op.clone(), after: vec![] }])
        })?;
        session.release(dag)?;
        let what = if layer { "draft layer" } else { "draft readout" };
        direct_trace::solo(session, what, &seen, &[], &buffers)?;
        direct_trace::group(session, what, seen, &buffers)?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Weight upload (all drafter & candidate-selector weights live on the card)
// ---------------------------------------------------------------------------

/// Marker proving the device drafter and on-card selector weights are uploaded.
pub(super) struct DraftHost;

/// Repack checkpoint `fc.weight` `[HIDDEN, 5 * HIDDEN]` BF16 into five
/// contiguous `[HIDDEN, HIDDEN]` `[N, K]` slabs matching `taps_cat`'s
/// five contiguous `[ROWS, HIDDEN]` slabs.
fn repack_fc_slabs(raw: &[u8], h: usize, taps: usize) -> Result<Vec<u8>> {
    let expected = h * taps * h * 2;
    if raw.len() != expected {
        return Err(format!("fc weight size mismatch: {} != {expected}", raw.len()).into());
    }
    let mut out = vec![0u8; expected];
    let row_bytes = h * 2;
    let src_stride = taps * row_bytes;
    let slab_bytes = h * row_bytes;
    for tap in 0..taps {
        let dst_slab = &mut out[tap * slab_bytes..(tap + 1) * slab_bytes];
        for n in 0..h {
            let src_off = n * src_stride + tap * row_bytes;
            let dst_off = n * row_bytes;
            dst_slab[dst_off..dst_off + row_bytes]
                .copy_from_slice(&raw[src_off..src_off + row_bytes]);
        }
    }
    Ok(out)
}

/// Transpose a BF16 `[n, k]` matrix into `[k, n]` bytes on the host so the
/// short GEMM form (`BLayout::Kn`) uploads once without a device round-trip.
fn transpose_bf16(raw: &[u8], n: usize, k: usize) -> Result<Vec<u8>> {
    if raw.len() != n * k * 2 {
        return Err(format!("transpose size mismatch: {} != {}", raw.len(), n * k * 2).into());
    }
    let mut out = vec![0u8; raw.len()];
    for nn in 0..n {
        for kk in 0..k {
            let src = (nn * k + kk) * 2;
            let dst = (kk * n + nn) * 2;
            out[dst] = raw[src];
            out[dst + 1] = raw[src + 1];
        }
    }
    Ok(out)
}

fn bf16_slice(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .collect()
}

fn require<'a>(store: &'a SafetensorsStore, key: &str, shape: &[u64]) -> Result<&'a [u8]> {
    let t = store.get(key)?;
    if t.dtype != "BF16" || t.shape.as_slice() != shape {
        return Err(format!(
            "drafter {key}: expected BF16 {shape:?}, found {} {:?}",
            t.dtype, t.shape
        )
        .into());
    }
    store
        .tensor_bytes(key)?
        .ok_or_else(|| format!("drafter {key}: unmapped tensor").into())
}

/// Convert one conv `base_kernel` side (`[2 taps, 6656]` BF16) into the F32
/// `[HIDDEN, 2]` deinterleaved layout `df_conv` loads: per 128-channel block,
/// tap-major with even channels before odd channels, scaled by `scale` (`1.0` or `2^-k`).
fn conv_base_side_scaled(base_kernel: &[u8], side: usize, scale: f32) -> Vec<u8> {
    let h = HIDDEN as usize;
    let vals = bf16_slice(base_kernel);
    let mut out = vec![0u8; h * 2 * 4];
    for tap in 0..2 {
        for block in 0..h / 128 {
            for i in 0..64 {
                for (half, chan) in [(0usize, block * 128 + 2 * i), (1, block * 128 + 2 * i + 1)] {
                    let v = super::runtime::bf16_bits_to_f32(vals[(side * 2 + tap) * h + chan]) * scale;
                    let off = (tap * h + block * 128 + half * 64 + i) * 4;
                    out[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
    }
    out
}

/// Transpose a BF16 `[n, k]` conv `kernel_projection` matrix into `[k, n]`, scaling only
/// the out-side output columns (`n/2 .. n`) by `out_scale` (`1.0` or an exact power of two
/// `2^-(ka + kb)` to cancel an upstream FP8 projection with zero extra kernel).
fn transpose_conv_proj_scaled(raw: &[u8], n: usize, k: usize, out_scale: f32) -> Result<Vec<u8>> {
    if raw.len() != n * k * 2 {
        return Err(format!("transpose size mismatch: {} != {}", raw.len(), n * k * 2).into());
    }
    if out_scale == 1.0 {
        return transpose_bf16(raw, n, k);
    }
    let half = n / 2;
    let mut out = vec![0u8; raw.len()];
    for nn in 0..n {
        let scale = if nn >= half { out_scale } else { 1.0 };
        for kk in 0..k {
            let src = (nn * k + kk) * 2;
            let dst = (kk * n + nn) * 2;
            if scale == 1.0 {
                out[dst] = raw[src];
                out[dst + 1] = raw[src + 1];
            } else {
                let bits = u16::from_le_bytes([raw[src], raw[src + 1]]);
                let v = super::runtime::bf16_bits_to_f32(bits) * scale;
                let sb = super::runtime::f32_to_bf16_bits(v).to_le_bytes();
                out[dst] = sb[0];
                out[dst + 1] = sb[1];
            }
        }
    }
    Ok(out)
}

pub(super) fn upload_draft_weights(
    resident: &mut ResidentModel,
    draft_dir: &Path,
) -> Result<DraftHost> {
    if !resident.layout.draft.present {
        return Err("drafter layout not allocated (spec mode off)".into());
    }
    let store = SafetensorsStore::open(draft_dir)?;
    let layout = resident.layout.clone();
    let base = layout.base;
    let up =
        |resident: &mut ResidentModel, span: g2cf_exec::arena::Span, bytes: &[u8]| -> Result<()> {
            if bytes.len() as u64 != span.bytes() {
                return Err(format!(
                    "drafter upload size mismatch: {} bytes for span {}",
                    bytes.len(),
                    span.bytes()
                )
                .into());
            }
            direct_load::upload(&mut resident.session, resident.hbm, span.address() - base, bytes)
        };

    let d = &layout.draft;
    let fc_raw = require(&store, "fc.weight", &[u64::from(HIDDEN), u64::from(DG_FC_IN)])?;
    let fc_repacked = repack_fc_slabs(fc_raw, HIDDEN as usize, 5)?;
    up(resident, d.fc, &fc_repacked)?;
    drop(fc_repacked);

    up(
        resident,
        d.hidden_norm,
        require(&store, "hidden_norm.weight", &[u64::from(HIDDEN)])?,
    )?;
    up(
        resident,
        d.final_norm,
        require(&store, "norm.weight", &[u64::from(HIDDEN)])?,
    )?;

    for (l, dl) in d.layers.iter().enumerate() {
        check_stop()?;
        let p = format!("layers.{l}.");
        let h = u64::from(HIDDEN);
        for (suffix, span, shape) in [
            ("input_layernorm.weight", dl.in_norm, &[h][..]),
            ("post_attention_layernorm.weight", dl.post_attn_norm, &[h][..]),
            ("self_attn.q_proj.weight", dl.q_proj, &[u64::from(DG_Q_DIM), h][..]),
            ("self_attn.k_proj.weight", dl.k_proj, &[u64::from(DG_KV_DIM), h][..]),
            ("self_attn.v_proj.weight", dl.v_proj, &[u64::from(DG_KV_DIM), h][..]),
            ("self_attn.q_norm.weight", dl.q_norm, &[u64::from(HEAD_DIM)][..]),
            ("self_attn.k_norm.weight", dl.k_norm, &[u64::from(HEAD_DIM)][..]),
        ] {
            let bytes = require(&store, &format!("{p}{suffix}"), shape)?;
            up(resident, span, bytes)?;
        }
        let (attn_out_scale, mlp_out_scale) = if d.fp8 {
            let mut up_fp8 = |suffix: &str, span: g2cf_exec::arena::Span, shape: &[u64]| -> Result<i32> {
                let raw = require(&store, &format!("{p}{suffix}"), shape)?;
                let (w8, kb) = fp8_onescale::quantize_pow2(raw)?;
                up(resident, span, &w8)?;
                Ok(kb)
            };
            let kb_o = up_fp8("self_attn.o_proj.weight", dl.o_proj, &[h, u64::from(DG_Q_DIM)])?;
            let kb_mg = up_fp8("mlp.gate_proj.weight", dl.mlp_gate, &[u64::from(INTER), h])?;
            let kb_mu = up_fp8("mlp.up_proj.weight", dl.mlp_up, &[u64::from(INTER), h])?;
            let kb_md = up_fp8("mlp.down_proj.weight", dl.mlp_down, &[h, u64::from(INTER)])?;
            let mut table = [0f32; 64];
            table[sidx::MLP_GATE as usize] = 2f32.powi(-(DRAFT_KA_MLP + kb_mg));
            table[sidx::ACT as usize] = 2f32.powi(DRAFT_KA_ACT - DRAFT_KA_MLP - kb_mu);
            let tbytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
            up(resident, dl.scale, &tbytes)?;
            (2f32.powi(-(DRAFT_KA_AO + kb_o)), 2f32.powi(-(DRAFT_KA_ACT + kb_md)))
        } else {
            for (suffix, span, shape) in [
                ("self_attn.o_proj.weight", dl.o_proj, &[h, u64::from(DG_Q_DIM)][..]),
                ("mlp.gate_proj.weight", dl.mlp_gate, &[u64::from(INTER), h][..]),
                ("mlp.up_proj.weight", dl.mlp_up, &[u64::from(INTER), h][..]),
                ("mlp.down_proj.weight", dl.mlp_down, &[h, u64::from(INTER)][..]),
            ] {
                let bytes = require(&store, &format!("{p}{suffix}"), shape)?;
                up(resident, span, bytes)?;
            }
            (1.0f32, 1.0f32)
        };
        // Conv projections run through the short GEMM form (`BLayout::Kn`):
        // transpose `[DG_KP, HIDDEN]` -> `[HIDDEN, DG_KP]` on host before upload,
        // folding the FP8 out-projection scale into the out-side half (`DG_KP/2..DG_KP`).
        for (suffix, span, out_scale) in [
            ("attention_conv.kernel_projection.weight", dl.attn_conv_proj, attn_out_scale),
            ("mlp_conv.kernel_projection.weight", dl.mlp_conv_proj, mlp_out_scale),
        ] {
            let raw = require(&store, &format!("{p}{suffix}"), &[u64::from(DG_KP), h])?;
            let trans = transpose_conv_proj_scaled(raw, DG_KP as usize, HIDDEN as usize, out_scale)?;
            up(resident, span, &trans)?;
        }
        for (suffix, in_span, out_span, out_scale) in [
            (
                "attention_conv.base_kernel",
                dl.attn_conv_base_in,
                dl.attn_conv_base_out,
                attn_out_scale,
            ),
            (
                "mlp_conv.base_kernel",
                dl.mlp_conv_base_in,
                dl.mlp_conv_base_out,
                mlp_out_scale,
            ),
        ] {
            let bytes = require(&store, &format!("{p}{suffix}"), &[2, 2, h])?;
            up(resident, in_span, &conv_base_side_scaled(bytes, 0, 1.0))?;
            up(resident, out_span, &conv_base_side_scaled(bytes, 1, out_scale))?;
        }
    }

    let hp = require(
        &store,
        "candidate_selector.hidden_projection.weight",
        &[u64::from(SELECTOR_RANK), u64::from(HIDDEN)],
    )?;
    let hp_t = transpose_bf16(hp, SELECTOR_RANK as usize, HIDDEN as usize)?;
    up(resident, d.select_w.hidden_proj_t, &hp_t)?;
    drop(hp_t);

    let pred = require(
        &store,
        "candidate_selector.predecessor_codebook",
        &[VOCAB as u64, u64::from(SELECTOR_RANK)],
    )?;
    up(resident, d.select_w.pred, pred)?;

    let succ = require(
        &store,
        "candidate_selector.successor_codebook",
        &[VOCAB as u64, u64::from(SELECTOR_RANK)],
    )?;
    up(resident, d.select_w.succ, succ)?;

    Ok(DraftHost)
}

// ---------------------------------------------------------------------------
// Draft execution (draft forward + on-card top-16 + selector score + walk)
// ---------------------------------------------------------------------------

/// Every tensor the drafter upload reads, with the shape it must have.
fn draft_tensor_shapes() -> Vec<(String, Vec<u64>)> {
    let h = u64::from(HIDDEN);
    let mut out = vec![
        ("fc.weight".to_string(), vec![h, u64::from(DG_FC_IN)]),
        ("hidden_norm.weight".to_string(), vec![h]),
        ("norm.weight".to_string(), vec![h]),
        (
            "candidate_selector.hidden_projection.weight".to_string(),
            vec![u64::from(SELECTOR_RANK), h],
        ),
        (
            "candidate_selector.predecessor_codebook".to_string(),
            vec![VOCAB as u64, u64::from(SELECTOR_RANK)],
        ),
        (
            "candidate_selector.successor_codebook".to_string(),
            vec![VOCAB as u64, u64::from(SELECTOR_RANK)],
        ),
    ];
    for l in 0..DG_LAYERS {
        for (suffix, shape) in [
            ("input_layernorm.weight", vec![h]),
            ("post_attention_layernorm.weight", vec![h]),
            ("self_attn.q_proj.weight", vec![u64::from(DG_Q_DIM), h]),
            ("self_attn.k_proj.weight", vec![u64::from(DG_KV_DIM), h]),
            ("self_attn.v_proj.weight", vec![u64::from(DG_KV_DIM), h]),
            ("self_attn.o_proj.weight", vec![h, u64::from(DG_Q_DIM)]),
            ("self_attn.q_norm.weight", vec![u64::from(HEAD_DIM)]),
            ("self_attn.k_norm.weight", vec![u64::from(HEAD_DIM)]),
            ("mlp.gate_proj.weight", vec![u64::from(INTER), h]),
            ("mlp.up_proj.weight", vec![u64::from(INTER), h]),
            ("mlp.down_proj.weight", vec![h, u64::from(INTER)]),
            ("attention_conv.kernel_projection.weight", vec![u64::from(DG_KP), h]),
            ("mlp_conv.kernel_projection.weight", vec![u64::from(DG_KP), h]),
            ("attention_conv.base_kernel", vec![2, 2, h]),
            ("mlp_conv.base_kernel", vec![2, 2, h]),
        ] {
            out.push((format!("layers.{l}.{suffix}"), shape));
        }
    }
    out
}

/// Check an assistant checkpoint's tensor headers without a device, so a
/// wrong directory is refused before the target weights are uploaded.
pub(super) fn check_draft_checkpoint(draft_dir: &Path) -> std::result::Result<(), String> {
    if !draft_dir.is_dir() {
        return Err(format!(
            "DFlash2 drafter directory {} does not exist",
            draft_dir.display()
        ));
    }
    let store = SafetensorsStore::open(draft_dir)
        .map_err(|e| format!("DFlash2 drafter {}: {e}", draft_dir.display()))?;
    for (key, shape) in draft_tensor_shapes() {
        let t = store
            .get(&key)
            .map_err(|e| format!("DFlash2 drafter {}: {e}", draft_dir.display()))?;
        if t.dtype != "BF16" || t.shape != shape {
            return Err(format!(
                "DFlash2 drafter {key}: expected BF16 {shape:?}, found {} {:?}",
                t.dtype, t.shape
            ));
        }
    }
    Ok(())
}

/// Run the fc + per-layer context-KV DAGs over the taps of the last block pass.
pub(super) fn context_update(resident: &mut ResidentModel) -> Result<()> {
    let dd = resident
        .draft_dags
        .as_ref()
        .ok_or("drafter DAGs not prepared")?;
    crate::engine::direct_trace::run_drafter(&mut resident.session, &[&dd.ctx_whole], "drafter context")?;
    Ok(())
}

pub(super) fn pf_context_update(resident: &mut ResidentModel) -> Result<()> {
    let dd = resident
        .draft_dags
        .as_ref()
        .ok_or("drafter DAGs not prepared")?;
    crate::engine::direct_trace::run_drafter(&mut resident.session, &[&dd.pf_ctx_whole], "drafter prompt context")?;
    Ok(())
}

pub(super) fn pf_context_update_b(resident: &mut ResidentModel) -> Result<()> {
    let dd = resident
        .draft_dags
        .as_ref()
        .ok_or("drafter DAGs not prepared")?;
    crate::engine::direct_trace::run_drafter(&mut resident.session, &[&dd.pf_ctx_whole_b], "drafter prompt context B")?;
    Ok(())
}

/// Draft the block behind `anchor` (position `base`): one pass of the drafter over `[anchor, MASK x 15]`, whose candidates and pair
/// scores [`Rows::grow`] turns into rows. `sure`: tokens known to follow the anchor. `side`: rows beside the chain are of use.
/// `sampled`: the sampler whose noise the target draws with at the request's temperature.
pub(super) fn draft_block(
    resident: &mut ResidentModel,
    _host: &DraftHost,
    (anchor, base): (u32, u32),
    sure: &[u32],
    side: bool,
    sampled: Option<&DevSampleParams>,
) -> Result<Rows> {
    if anchor as usize >= VOCAB {
        return Err("DFlash2 draft anchor outside vocabulary".into());
    }
    let layout = resident.layout.clone();
    let d = &layout.draft;
    let mut ids = [0u8; ROWS as usize * 4];
    ids[0..4].copy_from_slice(&(anchor as i32).to_le_bytes());
    let t = std::time::Instant::now();
    let mask_le = (DG_MASK_TOKEN as i32).to_le_bytes();
    for r in 1..ROWS as usize {
        ids[r * 4..(r + 1) * 4].copy_from_slice(&mask_le);
    }
    resident
        .session
        .upload_range(resident.hbm, layout.offset(d.ids), &ids)?;
    resident.session.upload_range(
        resident.hbm,
        layout.offset(d.cursor),
        &(base as i32).to_le_bytes(),
    )?;
    {
        let dd = resident
            .draft_dags
            .as_ref()
            .ok_or("drafter DAGs not prepared")?;
        let t = crate::engine::direct_trace::host_part("draft inputs", t);
        crate::engine::direct_trace::run_drafter(&mut resident.session, &[&dd.draft_whole], "draft block")?;
        crate::engine::direct_trace::host_part("draft block run", t);
    }
    let t = std::time::Instant::now();
    resident.session.audit_sobs()?;
    // the pair scores lie behind the candidates: one read takes both
    let (cand, scores) = (d.select_sc.cand, d.select_sc.scores);
    let from = layout.offset(cand);
    let behind = layout.offset(scores).checked_sub(from).filter(|&n| n >= cand.bytes()).ok_or("the drafter's scores lie before its candidates")?;
    let raw = resident.session.download_range(resident.hbm, from, behind + scores.bytes())?;
    let lattice = Lattice::new(&raw[..cand.bytes() as usize], &raw[behind as usize..], VOCAB, sampled.map(|s| (s, base)))?;
    let rows = Rows::grow(anchor, sure, &lattice, side);
    crate::engine::direct_trace::host_part("draft tables read and rows chosen", t);
    Ok(rows)
}

// ---------------------------------------------------------------------------
// Block-verified generation (greedy, lossless vs the K=0 target stream)
// ---------------------------------------------------------------------------

/// The resident model as the device side of block-verified decoding. With
/// `host` the DFlash2 drafter proposes; without it the proposals come from
/// the request's DFusion seed and the drafter calls are never made.
pub(super) struct BlockTarget<'a> {
    pub(super) resident: &'a mut ResidentModel,
    pub(super) host: Option<&'a DraftHost>,
    pub(super) pick: &'a super::sample::Choice,
    /// Told the rows of each drained step that became final.
    pub(super) tapped: &'a dyn Fn(usize),
    /// Called before each target verify/step launch, which writes from this row on (applies live steering
    /// dose updates).
    pub(super) before_step: &'a mut dyn FnMut(&mut ResidentModel, u32) -> Result<()>,
}

impl super::fusion::Target for BlockTarget<'_> {
    fn draft(&mut self, anchor: u32, pos: u32, sure: &[u32], side: bool) -> Result<Rows> {
        let host = self.host.ok_or("no device drafter is loaded")?;
        // rows beside the chain are of use to a request whose picker keeps no state: it may read them
        draft_block(self.resident, host, (anchor, pos), sure, side && self.pick.stateless(), self.pick.guesses())
    }

    fn verify(&mut self, block: &Rows, pos: u32) -> Result<Verdict> {
        // TODO(rusty-bends-overhaul): the 16 rows land at pos..pos+16 <= max_kv and
        // every token indexes inside the embedding table.
        let max_kv = self.resident.layout.max_kv_tokens();
        if pos > max_kv - ROWS || block.tokens.iter().any(|&t| t as usize >= VOCAB) {
            return Err("block outside the context or the vocabulary".into());
        }
        (self.before_step)(self.resident, pos)?;
        let t = std::time::Instant::now();
        self.resident.block_pass(block, pos, true)?;
        self.resident.verify_steer_step(ROWS as usize, true)?;
        part(Phase::Readout);
        let t = crate::engine::direct_trace::host_part("block pass with its inputs", t);
        // A mismatch ends the verified prefix. Later rows condition on
        // rejected inputs and must never be sampled or learned from.
        let (resident, pick) = (&mut *self.resident, self.pick);
        let lists = resident.block_lists(pick)?;
        let said = block.read(pick.stateless(), |row, place| resident.block_token(pick, lists.as_deref(), row, pos + place as u32));
        crate::engine::direct_trace::host_part("block picks read", t);
        said
    }

    fn absorb(&mut self) -> Result<()> {
        match self.host {
            Some(_) => context_update(self.resident),
            None => Ok(()),
        }
    }

    fn step(&mut self, token: u32, pos: u32) -> Result<u32> {
        let max_kv = self.resident.layout.max_kv_tokens();
        if pos >= max_kv || token as usize >= VOCAB {
            return Err("step outside the context or the vocabulary".into());
        }
        (self.before_step)(self.resident, pos)?;
        self.resident.step_token(token, pos, true)?;
        self.resident.verify_steer_step(1, false)?;
        part(Phase::Readout);
        self.resident.pick_logits(self.pick, pos)
    }

    fn context(&self) -> u32 {
        self.resident.layout.max_kv_tokens()
    }

    fn committed(&mut self, pos: u32, width: u32, rows: usize) -> Result<()> {
        self.resident.tap_step(pos, width, rows)?;
        (self.tapped)(rows);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::muse_glimmer::direct::runtime::{bf16_bits_to_f32, f32_to_bf16_bits};

    #[test]
    fn repack_fc_slabs_matches_per_tap_slices() {
        let h = 4usize;
        let taps = 5usize;
        let mut raw = Vec::with_capacity(h * taps * h * 2);
        for n in 0..h {
            for t in 0..taps {
                for k in 0..h {
                    let val = (t * 100 + n * 10 + k) as u16;
                    raw.extend_from_slice(&val.to_le_bytes());
                }
            }
        }
        let packed = repack_fc_slabs(&raw, h, taps).unwrap();
        for t in 0..taps {
            for n in 0..h {
                for k in 0..h {
                    let off = ((t * h + n) * h + k) * 2;
                    let got = u16::from_le_bytes([packed[off], packed[off + 1]]);
                    assert_eq!(got, (t * 100 + n * 10 + k) as u16);
                }
            }
        }
    }

    #[test]
    fn draft_checkpoint_check_lists_every_uploaded_tensor_once() {
        let shapes = draft_tensor_shapes();
        assert_eq!(shapes.len(), 6 + DG_LAYERS * 15);
        let mut names: Vec<&str> = shapes.iter().map(|(k, _)| k.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), shapes.len());
        assert!(shapes.iter().all(|(_, s)| !s.is_empty() && s.iter().all(|&d| d > 0)));
        let missing = std::env::temp_dir().join("gaudium-mg-no-such-drafter");
        assert!(check_draft_checkpoint(&missing).unwrap_err().contains("does not exist"));
    }

    #[test]
    fn draft_logit_scale_reads_optional_fields_and_rejects_bad_values() {
        // Glimmer 1.5 assistant: neither key present -> mult 1.0, uncapped (NO_SOFTCAP).
        let d15 = parse_draft_logit_scale_json(r#"{"architectures":["DFlash2DraftModel"],"vocab_size":202048}"#).unwrap();
        assert_eq!(d15, DraftLogitScale { mult: 1.0, cap: NO_SOFTCAP, capped: false });

        // Explicit nulls -> same default.
        let nulls = parse_draft_logit_scale_json(r#"{"output_multiplier":null,"final_logit_softcapping":null}"#).unwrap();
        assert_eq!(nulls, DraftLogitScale::default());

        // Older assistant setting both at top level.
        let d10 = parse_draft_logit_scale_json(
            r#"{"output_multiplier":0.19611613513818404,"final_logit_softcapping":20.0}"#,
        ).unwrap();
        assert!(d10.capped);
        assert!((d10.mult - 0.19611614).abs() < 1e-6);
        assert_eq!(d10.cap, 20.0);

        // Nested under text_config.
        let nested = parse_draft_logit_scale_json(
            r#"{"text_config":{"output_multiplier":0.5,"final_logit_softcapping":30.0}}"#,
        ).unwrap();
        assert_eq!(nested, DraftLogitScale { mult: 0.5, cap: 30.0, capped: true });

        // Invalid values rejected.
        assert!(parse_draft_logit_scale_json(r#"{"output_multiplier":0.0}"#).is_err());
        assert!(parse_draft_logit_scale_json(r#"{"final_logit_softcapping":-5.0}"#).is_err());
        assert!(parse_draft_logit_scale_json(r#"{"output_multiplier":"bad"}"#).is_err());
    }

    #[test]
    fn conv_proj_out_half_scaling_is_exact_and_preserves_in_half() {
        let (n, k) = (8usize, 4usize);
        let mut raw = Vec::with_capacity(n * k * 2);
        for nn in 0..n {
            for kk in 0..k {
                let v = (nn as f32 + 1.0) * 0.25 + kk as f32 * 0.125;
                raw.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        let scale = 2f32.powi(-9);
        let plain = transpose_bf16(&raw, n, k).unwrap();
        let scaled = transpose_conv_proj_scaled(&raw, n, k, scale).unwrap();
        for kk in 0..k {
            for nn in 0..n {
                let off = (kk * n + nn) * 2;
                let a = bf16_bits_to_f32(u16::from_le_bytes([plain[off], plain[off + 1]]));
                let b = bf16_bits_to_f32(u16::from_le_bytes([scaled[off], scaled[off + 1]]));
                if nn < n / 2 {
                    assert_eq!(a.to_bits(), b.to_bits());
                } else {
                    assert_eq!(b, a * scale);
                }
            }
        }
    }

    #[test]
    fn swa_ring_wrap_never_aliases_window_under_partial_spec_rewind() {
        // Verify the exact mg_softmax ring-position reconstruction across wrap boundaries
        // and partial speculative acceptance rewinds.
        let ring = SWA_RING as i32;
        let win = super::super::SLIDING_WINDOW as i32;
        let t_blk = ROWS as i32;
        assert!(ring % 128 == 0);
        assert!(ring >= win + 256 + t_blk);

        // Simulate writing a 16-row verify block at p0, accepting `a` tokens,
        // and checking every slot inside the active window of the next block.
        for p0 in [0, 15, 2047, 2048, 2544, 2550, 2559, 2560, 5110, 32700] {
            let end_pos = p0 + t_blk;
            let base_epoch = (end_pos / ring) * ring;
            let rem = end_pos - base_epoch;
            let prev_base = base_epoch - ring;
            for t in 0..t_blk {
                let pos = p0 + t;
                let lo = if pos >= win { pos - win + 1 } else { 0 };
                let hi = pos + 1;
                let mut seen = Vec::new();
                for s in 0..ring {
                    let jpos = if s < rem {
                        s + base_epoch
                    } else {
                        s + prev_base
                    };
                    if jpos >= lo && jpos < hi {
                        assert_eq!(jpos.rem_euclid(ring), s);
                        seen.push(jpos);
                    }
                }
                seen.sort();
                let expected: Vec<i32> = (lo..hi).collect();
                assert_eq!(seen, expected, "ring mismatch at p0={p0} t={t}");
            }
        }
    }
}

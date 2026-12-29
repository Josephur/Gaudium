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
    layout::{DraftLayout, ModelLayout, PrefillScratch, DRAFT_SELECT_GEOM},
    product::Dense,
    runtime::{append_head_nodes, append_part, DraftDags, ResidentModel},
    Result, DG_FC_IN, DG_KP, DG_KV_DIM, DG_LAYERS, DG_MASK_TOKEN, DG_Q_DIM, HEAD_DIM,
    HIDDEN, INTER, PREFILL_ROWS, ROWS, SELECTOR_RANK, SWA_RING, VOCAB,
};
use crate::engine::direct_load::{self, check_stop};
use crate::engine::direct_select::{self, SelectKernels};
use crate::engine::direct_trace;
use crate::engine::draft_rows::{Lattice, Rows, Verdict};
use crate::engine::fp8_onescale::{self, sidx};
use crate::engine::shared::weight_pack::transpose_bf16;
use crate::live_profile::{part, Phase};
use crate::safetensors::SafetensorsStore;
use crate::sampler::DevSampleParams;
use g2cf_exec::{
    arena::{Arena, Span},
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagSession, PreparedDag, ResidentBuffer},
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

/// The rows of the drafter's programs, as [`super::runtime::StepViews`] has them: what takes each row by
/// itself runs once over the rows of every lane; the convolutions, which read the row before, and the
/// attention run for each lane.
pub(super) struct DraftViews<'a> {
    /// The kernels over the rows of one lane, and of all.
    one: Slots,
    wide: Slots,
    all: &'a ModelLayout,
    lanes: &'a [ModelLayout],
}

impl<'a> DraftViews<'a> {
    pub(super) fn one(slots: Slots, layout: &'a ModelLayout) -> Self {
        Self { one: slots, wide: slots, all: layout, lanes: std::slice::from_ref(layout) }
    }

    pub(super) fn joint([one, wide]: [Slots; 2], all: &'a ModelLayout, lanes: &'a [ModelLayout]) -> Self {
        Self { one, wide, all, lanes }
    }

    fn rows(&self) -> u32 {
        ROWS * self.lanes.len() as u32
    }
}

/// The operations of a drafter's program. Their edges follow from what they read and write.
struct Emit<'a, 'b, 'k> {
    nodes: Vec<Node>,
    b: &'a DagBinder<'b>,
    bound: &'a Bound<'k>,
    texts: &'a Texts,
}

impl<'a, 'b, 'k> Emit<'a, 'b, 'k> {
    fn new(b: &'a DagBinder<'b>, bound: &'a Bound<'k>, texts: &'a Texts) -> Self {
        Self { nodes: Vec::new(), b, bound, texts }
    }

    fn products(&mut self, ops: Vec<Operation>) {
        self.nodes.extend(ops.into_iter().map(|op| Node { op, after: vec![] }));
    }

    fn product(&mut self, d: Dense, views: [Span; 3]) -> Result<()> {
        self.products(d.products(views)?);
        Ok(())
    }

    fn tpc(&mut self, slot: usize, views: &[Span]) -> Result<()> {
        let args = self.texts.programs[slot].args(views)?;
        self.products(vec![Operation::Tpc(self.bound.launch(self.b, slot, &args)?)]);
        Ok(())
    }

    /// A launch with scalars of its own.
    fn scaled(&mut self, slot: usize, views: &[Span], scalars: &[u32]) -> Result<()> {
        let args = self.texts.programs[slot].args_with_scalars(views, scalars)?;
        self.products(vec![Operation::Tpc(self.bound.launch_with_scalars(self.b, slot, &args, scalars)?)]);
        Ok(())
    }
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

/// What the taps `taps` give the drafter: five products over them, their sum, and its norm. `p`: the products,
/// the sums and the norm.
fn fc_nodes(e: &mut Emit<'_, '_, '_>, d: &DraftLayout, rows: u32, taps: Span, p: [Span; 10], [add, norm]: [usize; 2]) -> Result<()> {
    let [p1, p2, p3, p4, p5, s1, s2, s3, sum, out] = p;
    e.products(super::product::fc_products_rows(rows, taps, d.fc, [p1, p2, p3, p4, p5])?);
    for [a, b, to] in [[p1, p2, s1], [p3, p4, s2], [s1, s2, s3], [s3, p5, sum]] {
        e.tpc(add, &[a, b, to])?;
    }
    e.tpc(norm, &[sum, d.hidden_norm, out])
}

/// The keys and values of the rows `normed` in drafter layer `layer`, and by lane their way into its ring at
/// its position.
fn ctx_nodes(e: &mut Emit<'_, '_, '_>, l: &ModelLayout, rows: u32, [normed, k, v]: [Span; 3], lanes: &[([Span; 3], &ModelLayout)], layer: usize, prep: usize) -> Result<()> {
    let dl = &l.draft.layers[layer];
    e.product(Dense::draft_nk(rows, HIDDEN, DG_KV_DIM), [normed, dl.k_proj, k])?;
    e.product(Dense::draft_nk(rows, HIDDEN, DG_KV_DIM), [normed, dl.v_proj, v])?;
    for &([k, v, cursor], own) in lanes {
        let ring = &own.draft.layers[layer];
        e.tpc(prep, &[k, v, cursor, l.rope_cos, l.rope_sin, dl.k_norm, ring.k_cache, ring.v_cache])?;
    }
    Ok(())
}

/// Complete drafter layer (attention + dynamic convs + SwiGLU MLP) over the 2560-slot SWA ring. Ping-pongs
/// the residual stream `str_a <-> str_b` by layer parity so every span inside the DAG is single-assignment.
fn layer_nodes(e: &mut Emit<'_, '_, '_>, v: &DraftViews<'_>, layer: usize) -> Result<()> {
    let (d, l, rows, wide, one) = (&v.all.draft, v.all, v.rows(), v.wide, v.one);
    let dl = &d.layers[layer];
    let (inp, out) = if layer.is_multiple_of(2) { (d.str_a, d.str_b) } else { (d.str_b, d.str_a) };
    let f8 = if d.fp8 { Some((one.fp8.ok_or("missing FP8 drafter kernel slots")?, wide.fp8.ok_or("missing FP8 drafter kernel slots")?)) } else { None };
    let dense = |k, n| if d.fp8 { Dense::draft_fp8_nk(rows, k, n) } else { Dense::draft_nk(rows, k, n) };

    // Attention branch: norm -> conv coefficients -> conv_in -> QKV -> SWA ring attn -> o_proj -> conv_out -> residual add.
    e.tpc(wide.rmsnorm_plain_rows, &[inp, dl.in_norm, d.nrm])?;
    e.product(Dense::draft_nk(rows, HIDDEN, DG_KP), [d.nrm, dl.attn_conv_proj, d.coef_bf])?;
    e.tpc(wide.dg_cast, &[d.coef_bf, d.coef_f32])?;
    for own in v.lanes {
        let d = &own.draft;
        e.tpc(one.dg_conv_in, &[d.nrm, d.coef_f32, dl.attn_conv_base_in, d.aux_a])?;
    }
    e.product(Dense::draft_nk(rows, HIDDEN, DG_Q_DIM), [d.aux_a, dl.q_proj, d.q_buf])?;
    e.product(Dense::draft_nk(rows, HIDDEN, DG_KV_DIM), [d.aux_a, dl.k_proj, d.kv_k])?;
    e.product(Dense::draft_nk(rows, HIDDEN, DG_KV_DIM), [d.aux_a, dl.v_proj, d.kv_v])?;
    for own in v.lanes {
        let (d, ring) = (&own.draft, &own.draft.layers[layer]);
        let (scores, ao) = (d.scores_all[layer], d.ao_grouped_all[layer]);
        e.tpc(one.dg_attn_prep, &[
            d.q_buf, d.kv_k, d.kv_v, d.cursor, l.rope_cos, l.rope_sin, dl.q_norm, dl.k_norm, d.q_grouped, ring.k_cache, ring.v_cache,
        ])?;
        e.product(Dense::dg_attn_scores(64, SWA_RING), [d.q_grouped, ring.k_cache, scores])?;
        e.tpc(one.dg_softmax, &[scores, d.cursor, d.probs])?;
        e.product(Dense::dg_attn_values(64, SWA_RING), [d.probs, ring.v_cache, ao])?;
        match f8 {
            Some((f8, _)) => e.scaled(f8.dg_ungroup, &[ao, d.ao_flat_fp8], &[ROWS, 2f32.powi(DRAFT_KA_AO).to_bits()])?,
            None => e.tpc(one.dg_ungroup, &[ao, d.ao_flat])?,
        }
    }
    e.product(dense(DG_Q_DIM, HIDDEN), [if d.fp8 { d.ao_flat_fp8 } else { d.ao_flat }, dl.o_proj, d.o_buf])?;
    for own in v.lanes {
        let d = &own.draft;
        e.tpc(one.dg_conv_out, &[d.o_buf, d.coef_f32, dl.attn_conv_base_out, d.aux_b])?;
    }
    e.tpc(wide.dg_add, &[d.aux_b, inp, d.aux_c])?;

    // MLP branch: post-attention norm -> conv coefficients -> conv_in -> SwiGLU -> conv_out -> residual add.
    e.tpc(wide.rmsnorm_plain_rows, &[d.aux_c, dl.post_attn_norm, d.nrm2])?;
    e.product(Dense::draft_nk(rows, HIDDEN, DG_KP), [d.nrm2, dl.mlp_conv_proj, d.coef_m_bf])?;
    e.tpc(wide.dg_cast, &[d.coef_m_bf, d.coef_m_f32])?;
    for own in v.lanes {
        let d = &own.draft;
        match f8 {
            Some((f8, _)) => {
                let scalars = [ROWS, 0, DG_KP / 4, 2f32.powi(DRAFT_KA_MLP).to_bits()];
                e.scaled(f8.dg_conv_in, &[d.nrm2, d.coef_m_f32, dl.mlp_conv_base_in, d.aux_d_fp8], &scalars)?;
            }
            None => e.tpc(one.dg_conv_in, &[d.nrm2, d.coef_m_f32, dl.mlp_conv_base_in, d.aux_d])?,
        }
    }
    let input = if d.fp8 { d.aux_d_fp8 } else { d.aux_d };
    e.product(dense(HIDDEN, INTER), [input, dl.mlp_gate, d.mlp_gate])?;
    e.product(dense(HIDDEN, INTER), [input, dl.mlp_up, d.mlp_up])?;
    let act = match f8 {
        Some((_, f8)) => {
            e.tpc(f8.swiglu_rows, &[d.mlp_gate, d.mlp_up, dl.scale, d.mlp_act_fp8])?;
            d.mlp_act_fp8
        }
        None => {
            e.tpc(wide.swiglu_rows, &[d.mlp_gate, d.mlp_up, d.mlp_act])?;
            d.mlp_act
        }
    };
    e.product(dense(INTER, HIDDEN), [act, dl.mlp_down, d.mlp_down])?;
    for own in v.lanes {
        let d = &own.draft;
        e.tpc(one.dg_conv_out, &[d.mlp_down, d.coef_m_f32, dl.mlp_conv_base_out, d.final_hidden])?;
    }
    e.tpc(wide.dg_add, &[d.final_hidden, d.aux_c, out])
}

/// How the drafter's readout scales its logits: as its checkpoint says, and the exponent of its FP8 head.
#[derive(Clone, Copy)]
pub(super) struct DraftHead {
    pub(super) scale: DraftLogitScale,
    pub(super) lm_kb: Option<i32>,
}

/// The drafter's readout, and by lane the selection of the drafted tokens from its logits.
fn end_nodes(e: &mut Emit<'_, '_, '_>, select: &SelectKernels<'_>, v: &DraftViews<'_>, head: DraftHead) -> Result<()> {
    let (d, sc, rows, wide) = (&v.all.draft, &v.all.block, v.rows(), v.wide);
    let final_stream = if DG_LAYERS % 2 == 1 { d.str_b } else { d.str_a };
    let first = e.nodes.len();
    let (fp8, input, weights, factor) = if d.fp8 {
        let f8 = wide.fp8.ok_or("missing FP8 drafter kernel slots")?;
        let kb_lm = head.lm_kb.ok_or("missing FP8 draft lm_head scale exponent")?;
        let cs = 2f32.powi(DRAFT_KA_LM).to_bits();
        let views = [final_stream, d.final_norm, d.final_hidden, d.final_hidden_fp8];
        e.scaled(f8.dg_rmsnorm_both, &views, &[super::RMS_EPS.to_bits(), 0, cs])?;
        (true, d.final_hidden_fp8, d.lm_head_fp8, head.scale.mult * 2f32.powi(-(DRAFT_KA_LM + kb_lm)))
    } else {
        e.tpc(wide.rmsnorm_plain_rows, &[final_stream, d.final_norm, d.final_hidden])?;
        (false, d.final_hidden, v.all.lm_head, head.scale.mult)
    };
    let dense = |n| if fp8 { Dense::draft_fp8_nk(rows, HIDDEN, n) } else { Dense::draft_nk(rows, HIDDEN, n) };
    // (the order of the readout's caps is stated from its own first operation on)
    let mut end = e.nodes.split_off(first);
    let spans = [input, weights, sc.logits_raw, sc.logits_out];
    append_head_nodes(&mut end, e.bound.binder(e.b), &wide.head_cap[1], dense, spans, [factor, head.scale.cap])?;
    for own in v.lanes {
        let d = &own.draft;
        direct_select::append_select_nodes(
            &mut end, e.b, select, DRAFT_SELECT_GEOM, d.select_w, d.select_sc, own.block.logits_out, d.final_hidden, d.ids, vec![], vec![],
        )?;
    }
    append_part(&mut e.nodes, end);
    Ok(())
}

/// How the rows of a step get into the drafter's rings: the step's `each` rows of every lane, by lane
/// its position and its layout; the taps of all rows; and the kernels: the sum and the norm over all rows,
/// and the way into a ring.
pub(super) struct Context<'a> {
    pub(super) what: &'a str,
    pub(super) each: u32,
    pub(super) taps: Span,
    pub(super) lanes: Vec<(Span, &'a ModelLayout)>,
    pub(super) kernels: [usize; 3],
}

/// The program of `c`, in the scratch of `all`.
// TODO(rusty-bends-overhaul): each row's keys and values go to its lane's ring at its own position.
pub(super) fn prepare_context<'a>(session: &mut DagSession, bound: &Bound<'_>, texts: &Texts, all: &ModelLayout, c: &Context<'a>) -> Result<PreparedDag> {
    let (d, rows, [add, norm, prep]) = (&all.draft, c.each * c.lanes.len() as u32, c.kernels);
    let first = |s: Span, columns: u32| s.subspan(0, u64::from(rows) * u64::from(columns) * 2);
    let mut taps = [d.ctx_p1, d.ctx_p2, d.ctx_p3, d.ctx_p4, d.ctx_p5, d.ctx_s1, d.ctx_s2, d.ctx_s3, d.ctx_fc, d.ctx_nrm];
    for s in &mut taps {
        *s = first(*s, HIDDEN)?;
    }
    let reuse = [first(d.ctx_k, DG_KV_DIM)?, first(d.ctx_v, DG_KV_DIM)?];
    let [k, v] = reuse;
    let bytes = k.bytes() / c.lanes.len() as u64;
    let own = |(i, &(cursor, l)): (usize, &(Span, &'a ModelLayout))| -> Result<([Span; 3], &'a ModelLayout)> {
        Ok(([k.subspan(i as u64 * bytes, bytes)?, v.subspan(i as u64 * bytes, bytes)?, cursor], l))
    };
    let lanes = c.lanes.iter().enumerate().map(own).collect::<Result<Vec<_>>>()?;
    context_program(session, &reuse, c.what, |b| {
        let mut e = Emit::new(b, bound, texts);
        fc_nodes(&mut e, d, rows, c.taps, taps, [add, norm])?;
        let mut firsts = Vec::new();
        for layer in 0..DG_LAYERS {
            firsts.push(e.nodes.len());
            ctx_nodes(&mut e, all, rows, [taps[9], k, v], &lanes, layer, prep)?;
        }
        Ok((e.nodes, firsts))
    })
}

/// The program that puts the rows of a prompt tile, whose taps are `taps` and whose first position is in
/// `cursor`, into the drafter's rings.
pub(super) fn prepare_prompt_context(session: &mut DagSession, bound: &Bound<'_>, slots: Slots, texts: &Texts, l: &ModelLayout, [taps, cursor]: [Span; 2], what: &str) -> Result<PreparedDag> {
    let d = &l.draft;
    let reuse = [d.pf_ctx_k, d.pf_ctx_v];
    let to = [d.pf_ctx_p1, d.pf_ctx_p2, d.pf_ctx_p3, d.pf_ctx_p4, d.pf_ctx_p5, d.pf_ctx_s1, d.pf_ctx_s2, d.pf_ctx_s3, d.pf_ctx_fc, d.pf_ctx_nrm];
    context_program(session, &reuse, what, |b| {
        let mut e = Emit::new(b, bound, texts);
        fc_nodes(&mut e, d, PREFILL_ROWS, taps, to, [slots.pf_dg_add, slots.pf_rmsnorm_plain])?;
        let mut firsts = Vec::new();
        for layer in 0..DG_LAYERS {
            firsts.push(e.nodes.len());
            ctx_nodes(&mut e, l, PREFILL_ROWS, [d.pf_ctx_nrm, d.pf_ctx_k, d.pf_ctx_v], &[([d.pf_ctx_k, d.pf_ctx_v, cursor], l)], layer, slots.pf_dg_ctx_prep)?;
        }
        Ok((e.nodes, firsts))
    })
}

/// A program whose layers begin at the operations `nodes` names: the two products of a layer write what
/// the kernels of the layer before read.
fn context_program(session: &mut DagSession, reuse: &[Span], what: &str, nodes: impl Fn(&DagBinder<'_>) -> Result<(Vec<Node>, Vec<usize>)>) -> Result<PreparedDag> {
    Ok(session.prepare_tiled_windows_reusing(reuse, |b| {
        let (mut all, firsts) = nodes(b)?;
        for pair in firsts.windows(2) {
            let before: Vec<usize> = (pair[0] + 2..pair[1]).collect();
            all[pair[1]].after.clone_from(&before);
            all[pair[1] + 1].after = before;
        }
        Ok(direct_trace::edges(b, all, reuse, &[], what)?)
    }).map_err(|e| format!("{what} prep: {e}"))?)
}

/// The programs that draft a block behind each lane's anchor: one for a lane, and for several one a layer,
/// since a program may write a buffer again only as a whole, and the lanes write their own parts of some.
pub(super) fn prepare_block(session: &mut DagSession, bound: &Bound<'_>, select: &SelectKernels<'_>, texts: &Texts, v: &DraftViews<'_>, head: DraftHead) -> Result<Vec<PreparedDag>> {
    let d = &v.all.draft;
    let mut reuse = vec![
        d.str_a, d.str_b, d.aux_a, d.aux_b, d.aux_c, d.aux_d, d.nrm, d.nrm2,
        d.coef_bf, d.coef_f32, d.coef_m_bf, d.coef_m_f32, d.q_buf, d.kv_k, d.kv_v,
        d.q_grouped, d.probs, d.ao_flat, d.o_buf,
        d.mlp_gate, d.mlp_up, d.mlp_act, d.mlp_down, d.final_hidden, v.all.block.logits_out,
    ];
    if d.fp8 {
        reuse.extend([d.aux_d_fp8, d.ao_flat_fp8, d.mlp_act_fp8, d.final_hidden_fp8]);
    }
    let each = if v.lanes.len() == 1 { DG_LAYERS + 1 } else { 1 };
    (0..=DG_LAYERS).step_by(each).map(|from| {
        let what = format!("draft block of {} lanes from layer {from}", v.lanes.len());
        Ok(session.prepare_tiled_windows_reusing(&reuse, |b| {
            let mut e = Emit::new(b, bound, texts);
            if from == 0 {
                e.tpc(v.wide.dg_embed, &[v.all.embed_tokens, d.ids, d.str_a])?;
            }
            for layer in from..from + each {
                let first = e.nodes.len();
                if layer < DG_LAYERS {
                    layer_nodes(&mut e, v, layer)?;
                } else {
                    end_nodes(&mut e, select, v, head)?;
                }
                e.nodes[first].after.extend(first.checked_sub(1));
            }
            Ok(direct_trace::edges(b, e.nodes, &reuse, &[], &what)?)
        }).map_err(|e| format!("{what} prep: {e}"))?)
    }).collect()
}

pub(super) fn prepare_draft_dags(
    session: &mut DagSession,
    bound: &Bound<'_>,
    select: &SelectKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    head: DraftHead,
) -> Result<DraftDags> {
    let mut prompt = |pf: &PrefillScratch, what| prepare_prompt_context(session, bound, slots, texts, layout, [pf.taps_cat, pf.cursors[0]], what);
    let (pf_ctx_whole, pf_ctx_whole_b) = (prompt(&layout.prefill, "pf_ctx_whole")?, prompt(&layout.prefill_b, "pf_ctx_whole_b")?);
    Ok(DraftDags {
        ctx_whole: prepare_context(session, bound, texts, layout, &Context {
            what: "ctx_whole",
            each: ROWS,
            taps: layout.block.taps_cat,
            lanes: vec![(layout.block.cursor, layout)],
            kernels: [slots.dg_add, slots.rmsnorm_plain_rows, slots.dg_ctx_prep],
        })?,
        pf_ctx_whole,
        pf_ctx_whole_b,
        draft_whole: prepare_block(session, bound, select, texts, &DraftViews::one(slots, layout), head)?.pop().ok_or("no program that drafts")?,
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
    head: DraftHead,
    sram: Span,
) -> Result<()> {
    let buffers = [Arena::hbm(layout.base, layout.total_bytes)?.backing(), sram];
    let v = DraftViews::one(slots, layout);
    for layer in [true, false] {
        let mut seen = Vec::new();
        let dag = session.prepare_tiled_windows_reusing(&buffers, |b| {
            let mut e = Emit::new(b, bound, texts);
            if layer {
                layer_nodes(&mut e, &v, 0)?;
            } else {
                end_nodes(&mut e, select, &v, head)?;
            }
            seen = e.nodes;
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

fn check_transpose_size(raw: &[u8], n: usize, k: usize) -> Result<()> {
    let expected = n * k * 2;
    if raw.len() != expected {
        return Err(format!("transpose size mismatch: {} != {expected}", raw.len()).into());
    }
    Ok(())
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
    check_transpose_size(raw, n, k)?;
    if out_scale == 1.0 {
        return Ok(transpose_bf16(raw, n, k));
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
    session: &mut DagSession,
    hbm: ResidentBuffer,
    layout: &ModelLayout,
    store: &SafetensorsStore,
) -> Result<DraftHost> {
    if !layout.draft.present {
        return Err("drafter layout not allocated (spec mode off)".into());
    }
    let base = layout.base;
    let up =
        |session: &mut DagSession, span: g2cf_exec::arena::Span, bytes: &[u8]| -> Result<()> {
            if bytes.len() as u64 != span.bytes() {
                return Err(format!(
                    "drafter upload size mismatch: {} bytes for span {}",
                    bytes.len(),
                    span.bytes()
                )
                .into());
            }
            direct_load::upload(session, hbm, span.address() - base, bytes)
        };

    let d = &layout.draft;
    let fc_raw = require(store, "fc.weight", &[u64::from(HIDDEN), u64::from(DG_FC_IN)])?;
    let fc_repacked = repack_fc_slabs(fc_raw, HIDDEN as usize, 5)?;
    up(session, d.fc, &fc_repacked)?;
    drop(fc_repacked);

    up(
        session,
        d.hidden_norm,
        require(store, "hidden_norm.weight", &[u64::from(HIDDEN)])?,
    )?;
    up(
        session,
        d.final_norm,
        require(store, "norm.weight", &[u64::from(HIDDEN)])?,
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
            let bytes = require(store, &format!("{p}{suffix}"), shape)?;
            up(session, span, bytes)?;
        }
        let (attn_out_scale, mlp_out_scale) = if d.fp8 {
            let mut up_fp8 = |suffix: &str, span: g2cf_exec::arena::Span, shape: &[u64]| -> Result<i32> {
                let raw = require(store, &format!("{p}{suffix}"), shape)?;
                let (w8, kb) = fp8_onescale::quantize_pow2(raw)?;
                up(session, span, &w8)?;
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
            up(session, dl.scale, &tbytes)?;
            (2f32.powi(-(DRAFT_KA_AO + kb_o)), 2f32.powi(-(DRAFT_KA_ACT + kb_md)))
        } else {
            for (suffix, span, shape) in [
                ("self_attn.o_proj.weight", dl.o_proj, &[h, u64::from(DG_Q_DIM)][..]),
                ("mlp.gate_proj.weight", dl.mlp_gate, &[u64::from(INTER), h][..]),
                ("mlp.up_proj.weight", dl.mlp_up, &[u64::from(INTER), h][..]),
                ("mlp.down_proj.weight", dl.mlp_down, &[h, u64::from(INTER)][..]),
            ] {
                let bytes = require(store, &format!("{p}{suffix}"), shape)?;
                up(session, span, bytes)?;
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
            let raw = require(store, &format!("{p}{suffix}"), &[u64::from(DG_KP), h])?;
            let trans = transpose_conv_proj_scaled(raw, DG_KP as usize, HIDDEN as usize, out_scale)?;
            up(session, span, &trans)?;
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
            let bytes = require(store, &format!("{p}{suffix}"), &[2, 2, h])?;
            up(session, in_span, &conv_base_side_scaled(bytes, 0, 1.0))?;
            up(session, out_span, &conv_base_side_scaled(bytes, 1, out_scale))?;
        }
    }

    let hp = require(
        store,
        "candidate_selector.hidden_projection.weight",
        &[u64::from(SELECTOR_RANK), u64::from(HIDDEN)],
    )?;
    let (n, k) = (SELECTOR_RANK as usize, HIDDEN as usize);
    check_transpose_size(hp, n, k)?;
    let hp_t = transpose_bf16(hp, n, k);
    up(session, d.select_w.hidden_proj_t, &hp_t)?;
    drop(hp_t);

    let pred = require(
        store,
        "candidate_selector.predecessor_codebook",
        &[VOCAB as u64, u64::from(SELECTOR_RANK)],
    )?;
    up(session, d.select_w.pred, pred)?;

    let succ = require(
        store,
        "candidate_selector.successor_codebook",
        &[VOCAB as u64, u64::from(SELECTOR_RANK)],
    )?;
    up(session, d.select_w.succ, succ)?;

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

/// A drafter checkpoint in `dir` that is all headers: its tensors are a hole in the file.
#[cfg(test)]
pub(crate) fn draft_headers(dir: &Path) {
    use std::io::Write;
    let mut at = 0;
    let rows: Vec<String> = draft_tensor_shapes().into_iter().map(|(key, shape)| {
        let from = at;
        at += 2 * shape.iter().product::<u64>();
        format!(r#""{key}":{{"dtype":"BF16","shape":{shape:?},"data_offsets":[{from},{at}]}}"#)
    }).collect();
    let header = format!("{{{}}}", rows.join(","));
    let mut file = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    file.write_all(header.as_bytes()).unwrap();
    file.set_len(8 + header.len() as u64 + at).unwrap();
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
        crate::engine::shared::drafts::dflash2::check_bf16_meta(&store, &key, &shape)
            .map_err(|e| format!("DFlash2 drafter {}: {e}", draft_dir.display()))?;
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

/// What the drafter reads for a block behind `anchor`: the token, then a mask for each draft.
pub(super) fn asked(anchor: u32) -> [u8; ROWS as usize * 4] {
    let mut ids = [0u8; ROWS as usize * 4];
    for (row, id) in ids.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        *id = (if row == 0 { anchor } else { DG_MASK_TOKEN } as i32).to_le_bytes();
    }
    ids
}

/// The candidates and the pair scores of a drafted block as one span: the scores lie behind the candidates.
pub(super) fn tables(sc: &direct_select::SelectScratch) -> Result<(u64, u64)> {
    let behind = sc.scores.address().checked_sub(sc.cand.address()).filter(|&n| n >= sc.cand.bytes()).ok_or("the drafter's scores lie before its candidates")?;
    Ok((behind, behind + sc.scores.bytes()))
}

/// The rows that verify a block drafted behind `anchor` at `base`, from its tables ([`tables`]).
pub(super) fn chosen(raw: &[u8], sc: &direct_select::SelectScratch, (anchor, base): (u32, u32), sure: &[u32], side: bool, sampled: Option<&DevSampleParams>) -> Result<Rows> {
    let (behind, end) = tables(sc)?;
    let raw = raw.get(..end as usize).ok_or("short drafter tables")?;
    let lattice = Lattice::new(&raw[..sc.cand.bytes() as usize], &raw[behind as usize..], VOCAB, sampled.map(|s| (s, base)))?;
    Ok(Rows::grow(anchor, sure, &lattice, side))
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
    let t = std::time::Instant::now();
    let ids = asked(anchor);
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
    // (one read takes both tables)
    let (sc, (_, bytes)) = (&d.select_sc, tables(&d.select_sc)?);
    let raw = resident.session.download_range(resident.hbm, layout.offset(sc.cand), bytes)?;
    let rows = chosen(&raw, sc, (anchor, base), sure, side, sampled)?;
    crate::engine::direct_trace::host_part("draft tables read and rows chosen", t);
    Ok(rows)
}

// ---------------------------------------------------------------------------
// Block-verified generation (greedy, lossless vs the K=0 target stream)
// ---------------------------------------------------------------------------

/// The resident model as the device side of block-verified decoding. With
/// `host` the DFlash2 drafter proposes; without it the proposals come from
/// the request's DFusion seed and the drafter calls are never made.
pub(super) struct BlockTarget<'a, const CAPTURE: bool> {
    pub(super) resident: &'a mut ResidentModel,
    pub(super) host: Option<&'a DraftHost>,
    pub(super) pick: &'a super::sample::Choice,
    /// Told the rows of each drained step that became final.
    pub(super) tapped: &'a dyn Fn(usize),
    /// Called before each target verify/step launch, which writes from this row on (applies live steering
    /// dose updates).
    pub(super) before_step: &'a mut dyn FnMut(&mut ResidentModel, u32) -> Result<()>,
    pub(super) capture: Option<&'a mut crate::engine::insight::direct::decode_capture::Capture>,
}

impl<const CAPTURE: bool> super::fusion::Target for BlockTarget<'_, CAPTURE> {
    const CAPTURE: bool = CAPTURE;
    fn draft(&mut self, anchor: u32, pos: u32, sure: &[u32], side: bool) -> Result<Rows> {
        let host = self.host.ok_or("no device drafter is loaded")?;
        draft_block(self.resident, host, (anchor, pos), sure, side && self.pick.hints(), self.pick.guesses())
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
        // (a picker that keeps state is asked about the rows of the chain alone)
        let said = block.read(pick.hints(), |_| pick.passed_over(), |row, place| match lists.as_deref() {
            Some(lists) if row > block.chain && !pick.stateless() => pick.hint(crate::engine::direct_row_list::of_row(lists, row)?, pos + place as u32),
            lists => resident.block_token(pick, lists, row, pos + place as u32),
        });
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

    fn capture(&mut self, pos: u32, width: u32, input: &[i32], output: &[i32]) -> Result<()> {
        if let Some(capture) = self.capture.as_deref_mut() {
            let hr = self.resident.host_rows.as_mut().ok_or("missing shared HostRows")?;
            let step = crate::engine::insight::direct::Step { lane: 0, pos: pos as usize, width, committed: input.len(), odd: false };
            let session = &mut self.resident.session;
            capture.step_on_rows(hr, step, input, output, &[], |buf, off, len| {
                session.download_range(buf, off, len).map_err(|e| e.to_string())
            })?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::muse_glimmer::direct::runtime::f32_to_bf16_bits;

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
    fn conv_proj_identity_keeps_special_bits_and_rejects_the_wrong_extent() {
        let source = [0x8000u16, 0x0001, 0x7f81, 0xff80, 0xffc1, 0x0000].map(u16::to_le_bytes);
        let expected = [0x8000u16, 0x7f81, 0xffc1, 0x0001, 0xff80, 0x0000].map(u16::to_le_bytes);
        let raw = source.as_flattened();
        assert_eq!(transpose_conv_proj_scaled(raw, 3, 2, 1.0).unwrap(), expected.as_flattened());
        for scale in [1.0, 0.5] {
            assert_eq!(
                transpose_conv_proj_scaled(&raw[..10], 3, 2, scale).unwrap_err().to_string(),
                "transpose size mismatch: 10 != 12"
            );
        }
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
        raw[..2].copy_from_slice(&0x8000u16.to_le_bytes());
        raw[2..4].copy_from_slice(&0x7f81u16.to_le_bytes());
        let scaled = transpose_conv_proj_scaled(&raw, n, k, scale).unwrap();
        for kk in 0..k {
            for nn in 0..n {
                let src = (nn * k + kk) * 2;
                let dst = (kk * n + nn) * 2;
                let bits = u16::from_le_bytes([raw[src], raw[src + 1]]);
                let expected = if nn < n / 2 {
                    bits
                } else {
                    // All scaled inputs are normal, so the exact change is nine exponent steps.
                    bits - (9 << 7)
                };
                assert_eq!(scaled[dst..dst + 2], expected.to_le_bytes());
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

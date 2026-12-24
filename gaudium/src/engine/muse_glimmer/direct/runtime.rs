//! Direct-SCAL session lifecycle, weight upload, DAG compilation, and single-token / block execution
//! for Muse Glimmer 1.5 30B (up to 1,048,576 context via 16,384-key online-softmax chunks).
use super::{
    abi::{Bound, Slot, Texts},
    catalog::{Fp8Slots, Slots},
    layout::{
        Drafter,
        Fp8Acts, Fp8Layout, Kept, ModelLayout, PagesScratch, PrefillScratch, BLOCK_Q_ROWS,
        PF_PAGE, PF_PAGES, PF_SLOTS, PF_SWA_FUSED, PF_UNITS, T1_Q_ROWS,
    },
    product::Dense,
    is_full_layer, Result, HEAD_DIM, HIDDEN, INTER, KV_CHUNK, KV_DIM, MAX_CTX,
    N_KV_HEADS, N_LAYERS, PF_M_ATTN, PF_SUB, PF_SUBS, PREFILL_ROWS, Q_DIM,
    ROPE_THETA, ROWS, SLIDING_WINDOW, SWA_RING,
    TAP_LAYERS, VOCAB, VOCAB_PAD,
};
use crate::engine::direct_pages::{
    grid::PageGrid,
    row_pipe::{self, RowMask, RowPageKernels, RowPageTexts, RowPipeline, RowUnit},
};
use crate::engine::direct_select::SelectTexts;
use crate::engine::direct_steer::{self, SteerKernel, SteerPlan, SteerRuntime, SteerSpans, SteerText};
use crate::engine::insight::direct::{stock, DirectPlan, Step, Taps, VerifiedArcs};
use crate::engine::qwen4::direct::device::Lease;
use crate::model_spec::ModelSpec;
use crate::nic::insight::InsightTap;
use crate::safetensors::{advise_dontneed, advise_sequential, SafetensorsStore};
use crate::engine::{
    direct_trace,
    direct_calibrate::{Calibration, Site},
    fp8_graph::site_widths,
    fp8_onescale::{self, Fp8Files}, fp8_pack,
};
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagSession, PreparedDag, ResidentBuffer},
    tpc::{Coefficients, H6_VERSION},
};
pub(super) use crate::engine::direct_load::{load_h6, zero_spans, ZERO_TILE};
use crate::engine::direct_load::{check_stop, Card, Pool, Source};
use std::path::Path;

/// Shared paging grid for Muse Glimmer full-attention layers (4,096 keys/page, 4 pages/chunk, 1M max).
const MG_GRID: PageGrid = PageGrid {
    page_keys: PF_PAGE as u64,
    pages_per_group: PF_PAGES as u64,
    max_context: MAX_CTX as u64,
};

/// Maximum chunks (up to 327,680 tokens) compiled as direct in-place per-layer DAGs (zero eDMA staging).
/// Contexts beyond this (up to 1,048,576) stream chunks >= INPLACE_CHUNKS via 3-node eDMA stage + shared DAGs.
const INPLACE_CHUNKS: usize = 20;

pub(super) fn f32_to_bf16_bits(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7fc0;
    }
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

pub(super) fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

#[inline]
pub(super) fn bf16_order_key(bits: u16) -> i16 {
    if (bits & 0x7fff) > 0x7f80 {
        return i16::MIN;
    }
    let s = bits as i16;
    if s < 0 {
        ((!bits) & 0x7fff) as i16 ^ i16::MIN
    } else {
        s
    }
}

pub(super) fn argmax_bf16_row(bytes: &[u8]) -> u32 {
    argmax_bf16(bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)))
}

pub(super) fn argmax_bf16(row: impl Iterator<Item = u16>) -> u32 {
    let mut best_id = 0u32;
    let mut best_key = i16::MIN;
    for (i, bits) in row.enumerate() {
        let key = bf16_order_key(bits);
        if key > best_key {
            best_key = key;
            best_id = i as u32;
        }
    }
    best_id
}

/// Bytes of one position's row of a RoPE table.
pub(super) const ROPE_ROW: usize = HEAD_DIM as usize * 2;

/// The rows of the cosine or the sine table from position `first` on.
pub(super) fn rope_rows(first: usize, sine: bool, out: &mut [u8]) {
    let half = (HEAD_DIM / 2) as usize;
    let inv_freq: Vec<f64> = (0..half).map(|i| 1.0 / ROPE_THETA.powf((2 * i) as f64 / f64::from(HEAD_DIM))).collect();
    for (i, row) in out.chunks_exact_mut(ROPE_ROW).enumerate() {
        let (low, high) = row.split_at_mut(half * 2);
        for ((l, h), f) in low.chunks_exact_mut(2).zip(high.chunks_exact_mut(2)).zip(&inv_freq) {
            let angle = (first + i) as f64 * f;
            let v = f32_to_bf16_bits(if sine { angle.sin() } else { angle.cos() } as f32).to_le_bytes();
            l.copy_from_slice(&v);
            h.copy_from_slice(&v);
        }
    }
}

/// The vocabulary matrix `src` at `dst`, zeros in the rows beyond it.
fn upload_padded_vocab<'env>(pool: &Pool<'_, 'env>, name: &str, dst: Span, src: &'env [u8]) -> Result<()> {
    let expected_src = VOCAB * HIDDEN as usize * 2;
    let expected_dst = VOCAB_PAD as usize * HIDDEN as usize * 2;
    if src.len() != expected_src || dst.bytes() as usize != expected_dst {
        return Err(format!(
            "vocab matrix size mismatch: src {} (expected {}), dst {} (expected {})",
            src.len(),
            expected_src,
            dst.bytes(),
            expected_dst
        )
        .into());
    }
    pool.copy(name, dst.subspan(0, expected_src as u64)?, Source::mapped(src))?;
    pool.zeros(name, dst.subspan(expected_src as u64, (expected_dst - expected_src) as u64)?)
}

/// What every layout stores beside its layers: the vocabulary matrices, the final norm and the
/// RoPE tables, whose rows the threads compute.
// TODO(rusty-bends-overhaul): a RoPE table holds one row per position its span has room for.
pub(super) fn upload_shared<'env>(
    pool: &Pool<'_, 'env>,
    store: &'env SafetensorsStore,
    prefix: &str,
    [embed_tokens, lm_head, final_norm, rope_cos, rope_sin]: [Span; 5],
) -> Result<()> {
    let (h, v) = (u64::from(HIDDEN), VOCAB as u64);
    upload_padded_vocab(pool, "embed_tokens", embed_tokens, require_bf16(store, &format!("{prefix}embed_tokens.weight"), &[v, h])?)?;
    upload_padded_vocab(pool, "lm_head", lm_head, require_bf16(store, "lm_head.weight", &[v, h])?)?;
    pool.copy("norm", final_norm, require_bf16(store, &format!("{prefix}norm.weight"), &[h])?)?;
    for (name, dst, sine) in [("rope_cos", rope_cos, false), ("rope_sin", rope_sin, true)] {
        pool.pack(name, dst, ROPE_ROW, move |at, out| {
            rope_rows(at / ROPE_ROW, sine, out);
            Ok(())
        })?;
    }
    Ok(())
}

pub(super) fn require_bf16<'a>(store: &'a SafetensorsStore, key: &str, expected_shape: &[u64]) -> Result<&'a [u8]> {
    let t = store.get(key)?;
    if t.dtype != "BF16" || t.shape.as_slice() != expected_shape {
        return Err(format!(
            "{key}: expected BF16 {expected_shape:?}, found {} {:?}",
            t.dtype, t.shape
        )
        .into());
    }
    let bytes = store
        .tensor_bytes(key)?
        .ok_or_else(|| format!("{key}: unmapped safetensors tensor"))?;
    Ok(bytes)
}

pub(super) fn load_fp8_files(
    cfg: &crate::engine::EngineConfig,
    spec: &ModelSpec,
) -> std::result::Result<Option<Fp8Files>, String> {
    Fp8Files::of(cfg, spec, "Direct Muse Glimmer: `gaudium --fp8-calibrate --model <dir> --prompt-file <f> --mg-direct <h6>`")
}

/// The `v_proj` row that row `r` of its lane-ordered copy holds: each KV head's 128 output rows
/// (`[N_KV_HEADS * 128, K]`) go into `[even 0..63, odd 64..127]` lane order, so
/// `PV256 -> combine_vp* -> mg_attn_gate_f32*` feeds `v_convert_f32_to_bf16_all_b` directly with
/// zero extra deinterleave kernel.
// TODO(rusty-bends-overhaul): prove v_lane_row is a bijection on rows within each
// 128-row KV head that maps row i -> 2*i and row 64+i -> 2*i+1 for i in 0..64.
fn v_lane_row(r: usize) -> usize {
    let head = HEAD_DIM as usize;
    let i = r % head;
    r - i + if i < head / 2 { 2 * i } else { 2 * (i - head / 2) + 1 }
}

/// `v_proj` in lane order ([`v_lane_row`]), from its rows of `row` bytes.
fn upload_v_lanes<'env>(pool: &Pool<'_, 'env>, name: &str, dst: Span, src: impl Into<Source<'env>>, row: usize) -> Result<()> {
    let src = src.into();
    let expected = KV_DIM as usize * row;
    if src.bytes().len() != expected || dst.bytes() != expected as u64 {
        return Err(format!("v_proj byte size {} != expected {expected}", src.bytes().len()).into());
    }
    pool.pack(name, dst, row, move |at, out| {
        for (i, out) in out.chunks_exact_mut(row).enumerate() {
            out.copy_from_slice(&src.bytes()[v_lane_row(at / row + i) * row..][..row]);
        }
        Ok(())
    })
}

// Single and batched attention use different KV layouts but store the same weights;
// single-lane paired-V sets `permute_v_lanes = true` after quantization (preserving `--fp8-cache`).
// TODO(rusty-bends-overhaul): K and V partition the projection span at the resolved element size.
#[allow(clippy::too_many_arguments)]
pub(super) fn upload_layer<'env, S>(
    pool: &Pool<'_, 'env>,
    store: &'env SafetensorsStore,
    l: usize,
    lp: &str,
    ls: &super::layout::LayerSpans<S>,
    fp8: Option<(&Fp8Files, Span)>,
    permute_v_lanes: bool,
    values8: bool,
) -> Result<()> {
    let h = u64::from(HIDDEN);
    let q = u64::from(Q_DIM);
    let kv = u64::from(KV_DIM);
    let inter = u64::from(INTER);
    for (suffix, dst) in [
        ("input_layernorm.weight", ls.in_norm),
        ("post_attention_layernorm.weight", ls.post_attn_norm),
        ("pre_feedforward_layernorm.weight", ls.pre_ff_norm),
        ("post_feedforward_layernorm.weight", ls.post_ff_norm),
    ] {
        let name = format!("{lp}{suffix}");
        pool.copy(&name, dst, require_bf16(store, &name, &[h])?)?;
    }
    let kv_part = |part: u64, code: u64| ls.kv_proj.subspan(part * kv * h * code, kv * h * code);
    if let Some((files, scale)) = fp8 {
        let ka = fp8_pack::layer_act(&files.act, l)?;
        let mut stored = None;
        let mut dense = |suffix: &str, dst: Span, shape: [u64; 2], permute_v: bool| -> Result<i32> {
            check_stop()?;
            let bytes = require_bf16(store, &format!("{lp}{suffix}"), &shape)?;
            let name = format!("L{l}_{}", suffix.trim_end_matches(".weight"));
            let (n, k) = (shape[0] as usize, shape[1] as usize);
            let (w8, kb) = fp8_onescale::load_matrix(files.cache.as_deref(), &name, n, k, || {
                advise_sequential(bytes);
                Ok(bytes.into())
            })?;
            advise_dontneed(bytes);
            if permute_v && values8 {
                let norm = require_bf16(store, &format!("{lp}input_layernorm.weight"), &[h])?;
                let gain: Vec<f32> = norm.as_chunks::<2>().0.iter().map(|&b| 1.0 + bf16_bits_to_f32(u16::from_le_bytes(b))).collect();
                stored = Some(fp8_onescale::value_exponent(w8.as_bytes(), &gain, ka[0]).map_err(|e| format!("{name}: {e}"))?);
            }
            if permute_v {
                upload_v_lanes(pool, &name, dst, w8, k)?;
            } else {
                pool.copy(&name, dst, w8)?;
            }
            Ok(kb)
        };
        let kb = fp8_onescale::LayerKb {
            q: dense("self_attn.q_proj.weight", ls.q_proj, [q, h], false)?,
            k: dense("self_attn.k_proj.weight", kv_part(0, 1)?, [kv, h], false)?,
            v: dense("self_attn.v_proj.weight", kv_part(1, 1)?, [kv, h], permute_v_lanes)?,
            gate: dense("self_attn.gate_proj.weight", ls.gate_proj, [q, h], false)?,
            o: dense("self_attn.o_proj.weight", ls.o_proj, [h, q], false)?,
            mlp_gate: dense("mlp.gate_proj.weight", ls.mlp_gate, [inter, h], false)?,
            mlp_up: dense("mlp.up_proj.weight", ls.mlp_up, [inter, h], false)?,
            mlp_down: dense("mlp.down_proj.weight", ls.mlp_down, [h, inter], false)?,
        };
        let mut table = fp8_onescale::layer_table(l, ka, kb)?;
        if let Some(vs) = stored {
            fp8_onescale::store_values(l, &mut table, vs)?;
        }
        let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
        pool.copy(&format!("L{l} scales"), scale, bytes)?;
        if std::env::var_os("GAUDIUM_MG_FP8_TRACE").is_some() {
            eprintln!("[mg-direct] fp8 L{l} kb={kb:?} table={:?}", &table[..7]);
        }
        return Ok(());
    }

    for (suffix, dst, shape) in [
        ("self_attn.q_proj.weight", ls.q_proj, [q, h]),
        ("self_attn.gate_proj.weight", ls.gate_proj, [q, h]),
        ("self_attn.o_proj.weight", ls.o_proj, [h, q]),
        ("mlp.gate_proj.weight", ls.mlp_gate, [inter, h]),
        ("mlp.up_proj.weight", ls.mlp_up, [inter, h]),
        ("mlp.down_proj.weight", ls.mlp_down, [h, inter]),
        ("self_attn.k_proj.weight", kv_part(0, 2)?, [kv, h]),
    ] {
        let name = format!("{lp}{suffix}");
        pool.copy(&name, dst, Source::mapped(require_bf16(store, &name, &shape)?))?;
    }
    let name = format!("{lp}self_attn.v_proj.weight");
    let v_proj = Source::mapped(require_bf16(store, &name, &[kv, h])?);
    if permute_v_lanes {
        upload_v_lanes(pool, &name, kv_part(1, 2)?, v_proj, HIDDEN as usize * 2)
    } else {
        pool.copy(&name, kv_part(1, 2)?, v_proj)
    }
}

pub(super) fn upload_all_weights(
    card: Card<'_>,
    layout: &ModelLayout,
    store: &SafetensorsStore,
    spec: &ModelSpec,
    fp8: Option<&Fp8Files>,
) -> Result<Option<i32>> {
    if fp8.is_some() != layout.fp8.is_some() {
        return Err("FP8 weight upload needs the FP8 layout and its activation table".into());
    }
    let p = &spec.text_prefix;
    card.load(|link| {
        link.pool(|pool| {
            upload_shared(pool, store, p, [layout.embed_tokens, layout.lm_head, layout.final_norm, layout.rope_cos, layout.rope_sin])?;
            let mut draft_lm_kb = None;
            if layout.draft.present && layout.draft.fp8 {
                check_stop()?;
                let lm = require_bf16(store, "lm_head.weight", &[VOCAB as u64, u64::from(HIDDEN)])?;
                let (w8, kb) = fp8_onescale::load_matrix(
                    fp8.and_then(|f| f.cache.as_deref()),
                    "draft_lm_head",
                    VOCAB,
                    HIDDEN as usize,
                    || Ok(lm.into()),
                )?;
                let (name, dst, raw) = ("draft_lm_head", layout.draft.lm_head_fp8, w8.as_bytes().len() as u64);
                pool.copy(name, dst.subspan(0, raw)?, w8)?;
                if dst.bytes() > raw {
                    pool.zeros(name, dst.subspan(raw, dst.bytes() - raw)?)?;
                }
                draft_lm_kb = Some(kb);
            }
            for (l, ls) in layout.layers.iter().enumerate().take(N_LAYERS) {
                upload_layer(pool, store, l, &format!("{p}layers.{l}."), ls, fp8.map(|files| (files, ls.scale)), true, layout.values8)?;
            }
            Ok(draft_lm_kb)
        })
    })
}

/// Number of consecutive full 16K KV chunks fused into one pipelined decode DAG (`quad_chunks`).
const DECODE_QUAD_CHUNKS: usize = 4;

/// Fused decode plan for one tile height (`T = 1` or `T = 16`), using shared
/// `direct_pages::row_pipe` queries-as-rows attention (paired-V `PV256`, SRAM ping-pong,
/// zero dead query padding, zero K/V re-staging up to `INPLACE_CHUNKS` = 327K tokens).
pub(super) struct DecodePlan {
    pub(super) embed: PreparedDag,
    /// 13 fused groups (group 0 starts at L0; groups 1..13 start with `combine_finish` +
    /// `full_post(4g - 1)`), followed by 3 SWA layers (`4g..4g+3`) and `full_pre(4g + 3)`.
    pub(super) groups: Vec<PreparedDag>,
    /// Final full layer `combine_finish` + post (`L51_post`), without or with final readout.
    pub(super) tail_no_readout: PreparedDag,
    pub(super) tail_readout: PreparedDag,
    /// Direct in-place chunk-0 page DAGs per full layer (`chunk0[g][pages - 1]`, `first = true`).
    pub(super) chunk0: Vec<[PreparedDag; PF_PAGES]>,
    /// Direct in-place 4-chunk pipelined DAGs per full layer (`quad_chunks[g][q]`, chunks `4q..4q+4`,
    /// with `first = true` on `c = 0` when `q == 0`).
    pub(super) quad_chunks: Vec<Vec<PreparedDag>>,
    /// Direct in-place single-chunk (4-page) DAGs per full layer (`single_chunks[g][c - 1]`, `c in 1..inplace`).
    pub(super) single_chunks: Vec<Vec<PreparedDag>>,
    /// Shared eDMA-staged page DAGs (`pages = 1..=4`, `first = false`), prepared only for >327K contexts.
    pub(super) staged_pages: Option<[PreparedDag; PF_PAGES]>,
}

impl DecodePlan {
    pub(super) fn append_full_layer<'a>(
        &'a self,
        g: usize,
        end: u32,
        edma_stage: &'a [Vec<PreparedDag>],
        seq: &mut Vec<&'a PreparedDag>,
    ) {
        let inplace = 1 + self.single_chunks[g].len();
        let mut c = 0usize;
        while c + DECODE_QUAD_CHUNKS <= inplace
            && MG_GRID.group_pages(end, c + DECODE_QUAD_CHUNKS - 1) > 0
        {
            let q = c / DECODE_QUAD_CHUNKS;
            seq.push(&self.quad_chunks[g][q]);
            c += DECODE_QUAD_CHUNKS;
        }
        if c == 0 {
            let p0 = MG_GRID.group_pages(end, 0);
            seq.push(&self.chunk0[g][p0 - 1]);
            c = 1;
        }
        while c < inplace {
            if MG_GRID.group_pages(end, c) == 0 {
                break;
            }
            seq.push(&self.single_chunks[g][c - 1]);
            c += 1;
        }
        if let Some(staged) = &self.staged_pages {
            while c <= edma_stage[g].len() {
                let pc = MG_GRID.group_pages(end, c);
                if pc == 0 {
                    break;
                }
                seq.push(&edma_stage[g][c - 1]);
                seq.push(&staged[pc - 1]);
                c += 1;
            }
        }
    }

    pub(super) fn append<'a>(
        &'a self,
        end: u32,
        include_embed: bool,
        readout: bool,
        edma_stage: &'a [Vec<PreparedDag>],
        seq: &mut Vec<&'a PreparedDag>,
    ) {
        if include_embed {
            seq.push(&self.embed);
        }
        for g in 0..self.groups.len() {
            seq.push(&self.groups[g]);
            self.append_full_layer(g, end, edma_stage, seq);
        }
        seq.push(if readout {
            &self.tail_readout
        } else {
            &self.tail_no_readout
        });
    }

    pub(super) fn release(self, session: &mut DagSession) {
        let _ = session.release(self.embed);
        let _ = session.release(self.tail_no_readout);
        let _ = session.release(self.tail_readout);
        for d in self.groups {
            let _ = session.release(d);
        }
        for arr in self.chunk0 {
            for d in arr {
                let _ = session.release(d);
            }
        }
        for layer_quads in self.quad_chunks {
            for d in layer_quads {
                let _ = session.release(d);
            }
        }
        for layer_singles in self.single_chunks {
            for d in layer_singles {
                let _ = session.release(d);
            }
        }
        if let Some(arr) = self.staged_pages {
            for d in arr {
                let _ = session.release(d);
            }
        }
    }
}

/// Per-layer block DAGs prepared ONLY for `--calibrate-fp8` (never allocated in normal runs).
pub(super) enum CalibLayer {
    Swa(PreparedDag),
    Full {
        group: usize,
        pre: PreparedDag,
        post: PreparedDag,
    },
}

pub(super) struct CalibDags {
    pub(super) layers: Vec<CalibLayer>,
}

impl CalibDags {
    pub(super) fn release(self, session: &mut DagSession) {
        for l in self.layers {
            match l {
                CalibLayer::Swa(d) => {
                    let _ = session.release(d);
                }
                CalibLayer::Full { pre, post, .. } => {
                    let _ = session.release(pre);
                    let _ = session.release(post);
                }
            }
        }
    }
}

/// Common view of T=1 or T=16 scratch and kernel slots for shared decode DAG builders.
struct DecodeView {
    block: bool,
    t: u32,
    q_rows: u32,
    cursor: Span,
    res: [Span; 3],
    kept: Option<Kept>,
    nrm_a: Span,
    nrm_b: Span,
    q_buf: Span,
    kv_buf: Span,
    gate_buf: Span,
    q_grouped: Span,
    ao_flat: Span,
    o_buf: Span,
    mlp_gate: Span,
    mlp_up: Span,
    mlp_act: Span,
    mlp_down: Span,
    taps_cat: Option<Span>,
    f8: F8,
    s_rmsnorm: Slot,
    s_post_norm_add: Slot,
    s_attn_prep_rope: Slot,
    s_attn_prep_nope: Slot,
    s_attn_gate_f32: Slot,
    s_swiglu: Slot,
    s_copy: Option<Slot>,
    s_copy_q: Slot,
    f8_norm_in: Option<Slot>,
    f8_norm_mlp: Option<Slot>,
    f8_attn_gate_f32: Option<Slot>,
    f8_swiglu: Option<Slot>,
}

impl DecodeView {
    fn new(block: bool, slots: Slots, layout: &ModelLayout) -> Self {
        if block {
            let sc = &layout.block;
            let f8 = fp8_ctx(slots, layout, |l| l.block);
            Self {
                block: true,
                t: ROWS,
                q_rows: BLOCK_Q_ROWS,
                cursor: sc.cursor,
                res: [sc.res_a, sc.res_b, sc.res_c],
                kept: sc.kept,
                nrm_a: sc.nrm_a,
                nrm_b: sc.nrm_b,
                q_buf: sc.q_buf,
                kv_buf: sc.kv_buf,
                gate_buf: sc.gate_buf,
                q_grouped: sc.q_grouped,
                ao_flat: sc.ao_flat,
                o_buf: sc.o_buf,
                mlp_gate: sc.mlp_gate,
                mlp_up: sc.mlp_up,
                mlp_act: sc.mlp_act,
                mlp_down: sc.mlp_down,
                taps_cat: Some(sc.taps_cat),
                f8,
                s_rmsnorm: slots.rmsnorm_rows,
                s_post_norm_add: slots.post_norm_add_rows,
                s_attn_prep_rope: slots.attn_prep_vp_rope_rows,
                s_attn_prep_nope: slots.attn_prep_vp_nope_rows,
                s_attn_gate_f32: slots.attn_gate_f32_rows,
                s_swiglu: slots.swiglu_rows,
                s_copy: Some(slots.copy_rows),
                s_copy_q: slots.copy_q_rows,
                f8_norm_in: f8.map(|f| f.0.norm_in_rows),
                f8_norm_mlp: f8.map(|f| f.0.norm_mlp_rows),
                f8_attn_gate_f32: f8.map(|f| f.0.attn_gate_f32_rows),
                f8_swiglu: f8.map(|f| f.0.swiglu_rows),
            }
        } else {
            let sc = &layout.scratch;
            let f8 = fp8_ctx(slots, layout, |l| l.t1);
            Self {
                block: false,
                t: 1,
                q_rows: T1_Q_ROWS,
                cursor: sc.cursor,
                res: [sc.res_a, sc.res_b, sc.res_c],
                kept: sc.kept,
                nrm_a: sc.nrm_a,
                nrm_b: sc.nrm_b,
                q_buf: sc.q_buf,
                kv_buf: sc.kv_buf,
                gate_buf: sc.gate_buf,
                q_grouped: sc.q_grouped,
                ao_flat: sc.ao_flat,
                o_buf: sc.o_buf,
                mlp_gate: sc.mlp_gate,
                mlp_up: sc.mlp_up,
                mlp_act: sc.mlp_act,
                mlp_down: sc.mlp_down,
                taps_cat: None,
                f8,
                s_rmsnorm: slots.rmsnorm_layer,
                s_post_norm_add: slots.post_norm_add,
                s_attn_prep_rope: slots.attn_prep_vp_rope_t1,
                s_attn_prep_nope: slots.attn_prep_vp_nope_t1,
                s_attn_gate_f32: slots.attn_gate_f32,
                s_swiglu: slots.swiglu,
                s_copy: None,
                s_copy_q: slots.copy_q_t1,
                f8_norm_in: f8.map(|f| f.0.norm_in),
                f8_norm_mlp: f8.map(|f| f.0.norm_mlp),
                f8_attn_gate_f32: f8.map(|f| f.0.attn_gate_f32_pages),
                f8_swiglu: f8.map(|f| f.0.swiglu),
            }
        }
    }

    fn layer_io(&self, layout: &ModelLayout, layer: usize) -> (Span, Span, Span) {
        if self.block {
            layout.block.layer_io(layer)
        } else {
            layout.scratch.layer_io(layer)
        }
    }

    fn reuse(&self, layout: &ModelLayout) -> Vec<Span> {
        let pg = &layout.pages;
        let mut r = vec![
            self.res[0], self.res[1], self.res[2],
            self.nrm_a, self.nrm_b,
            self.q_buf, self.kv_buf, self.gate_buf, self.q_grouped,
            self.ao_flat, self.o_buf,
            self.mlp_gate, self.mlp_up, self.mlp_act, self.mlp_down,
        ];
        if let Some((_, a)) = self.f8 {
            r.extend([a.nrm_a, a.nrm_b, a.ao, a.act]);
        }
        r.extend(pg.decode_scores);
        r.extend(pg.decode_probs);
        r
    }
}

// TODO(rusty-bends-overhaul): the last verified position is inside the allocated KV cache.
fn verifier_end(base: u32, max_kv: u32) -> Result<u32> {
    let end = base.checked_add(ROWS).filter(|&e| e <= max_kv)
        .ok_or("verifier block exceeds target context")?;
    Ok(end)
}

pub(super) fn build_embed_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<Vec<Node>> {
    let sc = &layout.scratch;
    let args = texts.programs[slots.embed].args(&[layout.embed_tokens, sc.tok_id, sc.res_a])?;
    let cur_lines = layout.pages.group_cursors_view(layout.kv_chunks)?;
    Ok(vec![
        Node {
            op: Operation::Tpc(bound.launch(b, slots.embed, &args)?),
            after: vec![],
        },
        Node {
            op: row_pipe::cursors(b, rk, sc.cursor, cur_lines, layout.kv_chunks, KV_CHUNK)?,
            after: vec![],
        },
    ])
}

pub(super) fn build_readout_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<Vec<Node>> {
    let sc = &layout.scratch;
    let n_fn = Node {
        op: Operation::Tpc(bound.launch(
            b,
            slots.rmsnorm_final,
            &texts.programs[slots.rmsnorm_final].args(&[sc.final_residual(), layout.final_norm, sc.nrm_a])?,
        )?),
        after: vec![],
    };
    let lm_op = Dense::bf16_nk(1, HIDDEN, VOCAB_PAD)
        .products([sc.nrm_a, layout.lm_head, sc.logits_raw])?
        .into_iter()
        .next()
        .unwrap();
    let n_lm = Node {
        op: lm_op,
        after: vec![0],
    };
    let n_cap = Node {
        op: Operation::Tpc(bound.launch(
            b,
            slots.logit_softcap,
            &texts.programs[slots.logit_softcap].args(&[sc.logits_raw, sc.logits_out])?,
        )?),
        after: vec![1],
    };
    Ok(vec![n_fn, n_lm, n_cap])
}

pub(super) fn build_block_embed_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<Vec<Node>> {
    let sc = &layout.block;
    let args = texts.programs[slots.embed_rows].args(&[layout.embed_tokens, sc.tok_ids, sc.res_a])?;
    let cur_lines = layout.pages.group_cursors_view(layout.kv_chunks)?;
    Ok(vec![
        Node {
            op: Operation::Tpc(bound.launch(b, slots.embed_rows, &args)?),
            after: vec![],
        },
        Node {
            op: row_pipe::cursors(b, rk, sc.cursor, cur_lines, layout.kv_chunks, KV_CHUNK)?,
            after: vec![],
        },
    ])
}

pub(super) fn build_block_readout_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<Vec<Node>> {
    let sc = &layout.block;
    let n_fn = Node {
        op: Operation::Tpc(bound.launch(
            b,
            slots.rmsnorm_plain_rows,
            &texts.programs[slots.rmsnorm_plain_rows].args(&[sc.final_residual(), layout.final_norm, sc.nrm_a])?,
        )?),
        after: vec![],
    };
    let lm_op = Dense::bf16_nk(ROWS, HIDDEN, VOCAB_PAD)
        .products([sc.nrm_a, layout.lm_head, sc.logits_raw])?
        .into_iter()
        .next()
        .unwrap();
    let n_lm = Node {
        op: lm_op,
        after: vec![0],
    };
    let n_cap = Node {
        op: Operation::Tpc(bound.launch(
            b,
            slots.logit_softcap_rows,
            &texts.programs[slots.logit_softcap_rows].args(&[sc.logits_raw, sc.logits_out])?,
        )?),
        after: vec![1],
    };
    let n_arg = Node {
        op: Operation::Tpc(bound.launch(
            b,
            slots.argmax_rows,
            &texts.programs[slots.argmax_rows].args(&[sc.logits_out, sc.argmax_out])?,
        )?),
        after: vec![2],
    };
    Ok(vec![n_fn, n_lm, n_cap, n_arg])
}

/// Build validated tensor args for `mg_attn_prep_vp_gaudi2.o` on a full-attention layer with
/// dynamic `kv_chunks` (`k_cache [128, 16384, 2, kv_chunks]`, `v_cache [256, 4096, kv_chunks*4]`).
#[allow(clippy::too_many_arguments)]
pub(super) fn attn_prep_vp_nope_args(
    prog: super::abi::Program,
    t: u32,
    q_dims: &[u32],
    layout: &ModelLayout,
    q_buf: Span,
    kv_buf: Span,
    cursor: Span,
    scale: Span,
    q_grouped: Span,
    k_cache: Span,
    v_cache: Span,
) -> Result<Vec<g2cf_exec::tpc::Tensor>> {
    let kc = layout.kv_chunks;
    let vp = kc * PF_PAGES as u32;
    let k_dims = [HEAD_DIM, KV_CHUNK, N_KV_HEADS, kc];
    let v_dims = [2 * HEAD_DIM, PF_PAGE, vp];
    let q_in = [Q_DIM, t];
    let kv_in = [2 * KV_DIM, t];
    let rope_dims = [HEAD_DIM, MAX_CTX];
    let table = [64];
    let mut args: Vec<(Span, &[u32])> = vec![
        (q_buf, &q_in),
        (kv_buf, &kv_in),
        (cursor, &[1]),
        (layout.rope_cos, &rope_dims),
        (layout.rope_sin, &rope_dims),
    ];
    if layout.values8 {
        args.push((scale, &table));
    }
    args.extend([(q_grouped, q_dims), (k_cache, &k_dims[..]), (v_cache, &v_dims)]);
    prog.args_with_dims(&args, prog.sig.scalars)
}

/// Operands of a paired-KV prep of a sliding-window layer: `inputs` (Q, KV, cursor, RoPE cos and
/// sin), the layer's scale table when the values are stored as FP8, `outputs` (Q rows, K and V caches).
pub(super) fn attn_prep_vp_rope_views(values8: bool, inputs: [Span; 5], scale: Span, outputs: [Span; 3]) -> Vec<Span> {
    inputs.into_iter().chain(values8.then_some(scale)).chain(outputs).collect()
}

/// Append input norm, Q/KV/gate projections, and Q/K norm + RoPE + paired-KV scatter for one decode layer.
#[allow(clippy::too_many_arguments)]
fn append_decode_pre_nodes(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    v: &DecodeView,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
) -> Result<()> {
    let ls = &layout.layers[layer];
    let fp8 = v.f8.is_some();
    let (inp, _, _) = v.layer_io(layout, layer);
    let nrm_in = f8_in(v.f8, |a| a.nrm_a, v.nrm_a);
    let op_norm = scaled_op(b, bound, texts, v.s_rmsnorm, v.f8_norm_in, [inp, ls.in_norm], ls.scale, nrm_in)?;
    nodes.push(Node { op: op_norm, after: vec![] });
    for op in Dense::proj(fp8, v.t, HIDDEN, Q_DIM).products([nrm_in, ls.q_proj, v.q_buf])? {
        nodes.push(Node { op, after: vec![] });
    }
    for op in Dense::proj(fp8, v.t, HIDDEN, 512).products([nrm_in, ls.kv_proj, v.kv_buf])? {
        nodes.push(Node { op, after: vec![] });
    }
    for op in Dense::proj(fp8, v.t, HIDDEN, Q_DIM).products([nrm_in, ls.gate_proj, v.gate_buf])? {
        nodes.push(Node { op, after: vec![] });
    }
    let full = is_full_layer(layer);
    let prep_slot = if full { v.s_attn_prep_nope } else { v.s_attn_prep_rope };
    let args = if full {
        attn_prep_vp_nope_args(
            texts.programs[prep_slot],
            v.t,
            &[HEAD_DIM, v.q_rows, N_KV_HEADS],
            layout,
            v.q_buf,
            v.kv_buf,
            v.cursor,
            ls.scale,
            v.q_grouped,
            ls.k_cache,
            ls.v_cache,
        )?
    } else {
        texts.programs[prep_slot].args(&attn_prep_vp_rope_views(
            layout.values8,
            [v.q_buf, v.kv_buf, v.cursor, layout.rope_cos, layout.rope_sin],
            ls.scale,
            [v.q_grouped, ls.k_cache, ls.v_cache],
        ))?
    };
    nodes.push(Node { op: Operation::Tpc(bound.launch(b, prep_slot, &args)?), after: vec![] });

    // For Context Radar, copy the kept layer's dense [128, 16*T, 2] query planes before the next layer overwrites q_grouped.
    if full {
        if let Some(kq) = v.kept.and_then(|k| k.query(layer)) {
            let active = u64::from(HEAD_DIM) * u64::from(v.q_rows) * 2;
            for head in 0..u64::from(N_KV_HEADS) {
                let src = v.q_grouped.subspan(head * active, active)?;
                let dst = kq.subspan(head * active, active)?;
                let cargs = texts.programs[v.s_copy_q].args(&[src, dst])?;
                nodes.push(Node { op: Operation::Tpc(bound.launch(b, v.s_copy_q, &cargs)?), after: vec![] });
            }
        }
    }
    Ok(())
}

/// Append sliding-window attention of one decode layer over its ring using `direct_pages::row_pipe`
/// (zero K/V staging, zero query padding, SRAM score/prob/partial ping-pong).
#[allow(clippy::too_many_arguments)]
fn append_decode_swa_nodes(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    rk: &RowPageKernels<'_>,
    v: &DecodeView,
    layout: &ModelLayout,
    layer: usize,
    idx_in_group: usize,
) -> Result<()> {
    let ls = &layout.layers[layer];
    let pg = &layout.pages;
    let q_head_bytes = u64::from(v.q_rows) * u64::from(HEAD_DIM) * 2;
    let mut pipe = RowPipeline::new(rk, v.q_rows, HEAD_DIM, pg.decode_scores, pg.decode_probs)?;
    for head in 0..N_KV_HEADS as usize {
        pipe.unit(b, nodes, &RowUnit {
            queries: v.q_grouped.subspan(head as u64 * q_head_bytes, q_head_bytes)?,
            keys: ls.k_swa_head(head)?,
            key_rows: SWA_RING,
            values_pair: ls.v_cache,
            partial: pg.decode_swa_part_unit(idx_in_group, v.q_rows, head)?,
            stats: pg.decode_swa_stats_unit(idx_in_group, v.q_rows, head)?,
            mask: RowMask::Ring {
                cursor: v.cursor,
                block_t: v.t,
                t0: 0,
                window: SLIDING_WINDOW,
                ring: SWA_RING,
            },
        }, None, None)?;
    }
    pipe.finish(nodes);
    nodes.push(Node {
        op: row_pipe::combine_vp(
            b,
            rk,
            v.q_rows,
            N_KV_HEADS,
            1,
            pg.decode_swa_part_view(idx_in_group, v.q_rows)?,
            pg.decode_swa_stats_view(idx_in_group, v.q_rows)?,
            pg.decode_swa_out_view(idx_in_group, v.q_rows)?,
        )?,
        after: vec![],
    });
    Ok(())
}

/// Append attention gate (from lane-permuted F32 `row_pipe` output), o_proj, post-attn norm,
/// MLP, post-ff norm, optional activation steering, and optional DFlash2 residual tap copy.
#[allow(clippy::too_many_arguments)]
fn append_decode_post_nodes(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    v: &DecodeView,
    texts: &Texts,
    layout: &ModelLayout,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
    layer: usize,
    attn_out_f32: Span,
) -> Result<()> {
    let ls = &layout.layers[layer];
    let fp8 = v.f8.is_some();
    let (inp, mid, out) = v.layer_io(layout, layer);
    let ao_dst = f8_in(v.f8, |a| a.ao, v.ao_flat);
    let op_gate = scaled_op(
        b,
        bound,
        texts,
        v.s_attn_gate_f32,
        v.f8_attn_gate_f32,
        [attn_out_f32, v.gate_buf],
        ls.scale,
        ao_dst,
    )?;
    nodes.push(Node { op: op_gate, after: vec![] });
    for op in Dense::proj(fp8, v.t, Q_DIM, HIDDEN).products([ao_dst, ls.o_proj, v.o_buf])? {
        nodes.push(Node { op, after: vec![] });
    }
    let a1 = texts.programs[v.s_post_norm_add].args(&[v.o_buf, ls.post_attn_norm, inp, mid])?;
    nodes.push(Node { op: Operation::Tpc(bound.launch(b, v.s_post_norm_add, &a1)?), after: vec![] });
    let nrm_mlp = f8_in(v.f8, |a| a.nrm_b, v.nrm_b);
    let op_nrm2 = scaled_op(b, bound, texts, v.s_rmsnorm, v.f8_norm_mlp, [mid, ls.pre_ff_norm], ls.scale, nrm_mlp)?;
    nodes.push(Node { op: op_nrm2, after: vec![] });
    for op in Dense::proj(fp8, v.t, HIDDEN, INTER).products([nrm_mlp, ls.mlp_gate, v.mlp_gate])? {
        nodes.push(Node { op, after: vec![] });
    }
    for op in Dense::proj(fp8, v.t, HIDDEN, INTER).products([nrm_mlp, ls.mlp_up, v.mlp_up])? {
        nodes.push(Node { op, after: vec![] });
    }
    let act_dst = f8_in(v.f8, |a| a.act, v.mlp_act);
    let op_swi = scaled_op(b, bound, texts, v.s_swiglu, v.f8_swiglu, [v.mlp_gate, v.mlp_up], ls.scale, act_dst)?;
    nodes.push(Node { op: op_swi, after: vec![] });
    for op in Dense::proj(fp8, v.t, INTER, HIDDEN).products([act_dst, ls.mlp_down, v.mlp_down])? {
        nodes.push(Node { op, after: vec![] });
    }
    let a4 = texts.programs[v.s_post_norm_add].args(&[v.mlp_down, ls.post_ff_norm, mid, out])?;
    nodes.push(Node { op: Operation::Tpc(bound.launch(b, v.s_post_norm_add, &a4)?), after: vec![] });
    let final_out = match steer {
        Some((sk, sl, st)) if sl == layer => {
            let steer_out = if v.block {
                layout.block.steer.ok_or("missing block steer span")?.2
            } else {
                layout.scratch.steer.ok_or("missing t1 steer span")?.2
            };
            nodes.push(Node {
                op: sk.launch(b, [out, st.r, st.doses, steer_out], HIDDEN, v.t, 1)?,
                after: vec![],
            });
            steer_out
        }
        _ => out,
    };
    if let (Some(taps_cat), Some(s_copy)) = (v.taps_cat, v.s_copy) {
        if let Some(tap_idx) = TAP_LAYERS.iter().position(|&l| l == layer) {
            let slice_bytes = u64::from(HIDDEN) * u64::from(v.t) * 2;
            let dst = taps_cat.subspan(tap_idx as u64 * slice_bytes, slice_bytes)?;
            let a5 = texts.programs[s_copy].args(&[final_out, dst])?;
            nodes.push(Node { op: Operation::Tpc(bound.launch(b, s_copy, &a5)?), after: vec![] });
        }
    }
    Ok(())
}

/// One decode chunk program (`pages` pages, `1..=4`, of 2 KV heads each) reading either directly
/// from `layout.layers[layer]` (`src = Some((layer, chunk))`) or from the eDMA staging buffer
/// (`src = None`), and folding online into `(decode_ao_acc, decode_stats_acc)`.
#[allow(clippy::too_many_arguments)]
fn prepare_decode_chunk_dag(
    session: &mut DagSession,
    rk: &RowPageKernels<'_>,
    v: &DecodeView,
    layout: &ModelLayout,
    src: Option<(usize, usize)>,
    pages: usize,
    first: bool,
) -> Result<PreparedDag> {
    let pg = &layout.pages;
    let reuse = vec![
        pg.decode_scores[0],
        pg.decode_scores[1],
        pg.decode_probs[0],
        pg.decode_probs[1],
    ];
    let q_head_bytes = u64::from(v.q_rows) * u64::from(HEAD_DIM) * 2;
    let what = match src {
        Some((l, c)) => format!("decode_chunk(t={},l={},c={},pages={},first={})", v.t, l, c, pages, first),
        None => format!("decode_staged(t={},pages={},first={})", v.t, pages, first),
    };
    Ok(session.prepare_tiled_windows_reusing(&reuse, |b| {
        let mut pipe = RowPipeline::new(rk, v.q_rows, HEAD_DIM, pg.decode_scores, pg.decode_probs)?;
        let mut nodes = Vec::with_capacity(pages * N_KV_HEADS as usize * 3 + 1);
        let cur_span = match src {
            Some((_, c)) => pg.group_cursor(c)?,
            None => pg.stage_cursor_scalar()?,
        };
        for page in 0..pages {
            let v_page = match src {
                Some((l, c)) => layout.layers[l].v_page(c, page)?,
                None => pg.stage_v_page(page)?,
            };
            for head in 0..N_KV_HEADS as usize {
                let k_page = match src {
                    Some((l, c)) => layout.layers[l].k_page(c, head, page)?,
                    None => pg.stage_k_page(head, page)?,
                };
                pipe.unit(b, &mut nodes, &RowUnit {
                    queries: v.q_grouped.subspan(head as u64 * q_head_bytes, q_head_bytes)?,
                    keys: k_page,
                    key_rows: PF_PAGE,
                    values_pair: v_page,
                    partial: pg.decode_part_unit(0, v.q_rows, page, head)?,
                    stats: pg.decode_stats_unit(0, v.q_rows, page, head)?,
                    mask: RowMask::Causal {
                        cursor: cur_span,
                        block_t: v.t,
                        coff: 0,
                        pbase: page as u32 * PF_PAGE,
                    },
                }, None, None)?;
            }
        }
        pipe.finish(&mut nodes);
        nodes.push(Node {
            op: row_pipe::combine_vp_acc(
                b,
                rk,
                v.q_rows,
                N_KV_HEADS,
                pages as u32,
                first,
                pg.decode_part_view(0, v.q_rows, pages)?,
                pg.decode_stats_view(0, v.q_rows, pages)?,
                pg.decode_ao_acc_view(v.q_rows)?,
                pg.decode_stats_acc_view(v.q_rows)?,
            )?,
            after: vec![],
        });
        Ok(direct_trace::thin(direct_trace::edges(b, nodes, &reuse, &[], &what)?, direct_trace::skip()?))
    }).map_err(|e| format!("{what} prep: {e}"))?)
}

/// One direct in-place 4-chunk decode DAG for full layer `layer`, chunks `c0..c0 + DECODE_QUAD_CHUNKS`:
/// zero K/V staging, alternates two SRAM `(ao_part, stats)` chunk buffers so chunk `i`'s
/// `combine_vp_acc` runs completely in parallel with chunk `i + 1`'s `Q K^T`, `softmax`, and `P V`.
/// Each chunk folds identically via `combine_vp_acc(nch = 4, first = false)` for exact bit-identity
/// with 4 standalone chunk programs.
#[allow(clippy::too_many_arguments)]
fn prepare_decode_quad_dag(
    session: &mut DagSession,
    rk: &RowPageKernels<'_>,
    v: &DecodeView,
    layout: &ModelLayout,
    layer: usize,
    c0: usize,
) -> Result<PreparedDag> {
    let pg = &layout.pages;
    let ls = &layout.layers[layer];
    let ao_acc = pg.decode_ao_acc_view(v.q_rows)?;
    let st_acc = pg.decode_stats_acc_view(v.q_rows)?;
    let reuse = vec![
        pg.decode_scores[0],
        pg.decode_scores[1],
        pg.decode_probs[0],
        pg.decode_probs[1],
        ao_acc,
        st_acc,
    ];
    let q_head_bytes = u64::from(v.q_rows) * u64::from(HEAD_DIM) * 2;
    let what = format!("decode_quad(t={},l={},c0={})", v.t, layer, c0);
    Ok(session.prepare_tiled_windows_reusing(&reuse, |b| {
        let mut pipe = RowPipeline::new(rk, v.q_rows, HEAD_DIM, pg.decode_scores, pg.decode_probs)?;
        let mut nodes = Vec::with_capacity(DECODE_QUAD_CHUNKS * (PF_PAGES * N_KV_HEADS as usize * 3 + 1));
        let mut prev_combine: Option<usize> = None;
        let emit_combine = |nodes: &mut Vec<Node>, prev: &mut Option<usize>, slot_i: usize| -> Result<()> {
            let comb_id = nodes.len();
            let first = c0 == 0 && slot_i == 0;
            nodes.push(Node {
                op: row_pipe::combine_vp_acc(
                    b,
                    rk,
                    v.q_rows,
                    N_KV_HEADS,
                    PF_PAGES as u32,
                    first,
                    pg.decode_part_view(slot_i, v.q_rows, PF_PAGES)?,
                    pg.decode_stats_view(slot_i, v.q_rows, PF_PAGES)?,
                    ao_acc,
                    st_acc,
                )?,
                after: (*prev).into_iter().collect(),
            });
            *prev = Some(comb_id);
            Ok(())
        };
        for i in 0..DECODE_QUAD_CHUNKS {
            let chunk = c0 + i;
            let cur_span = pg.group_cursor(chunk)?;
            for page in 0..PF_PAGES {
                let v_page = ls.v_page(chunk, page)?;
                for head in 0..N_KV_HEADS as usize {
                    pipe.unit(b, &mut nodes, &RowUnit {
                        queries: v.q_grouped.subspan(head as u64 * q_head_bytes, q_head_bytes)?,
                        keys: ls.k_page(chunk, head, page)?,
                        key_rows: PF_PAGE,
                        values_pair: v_page,
                        partial: pg.decode_part_unit(i, v.q_rows, page, head)?,
                        stats: pg.decode_stats_unit(i, v.q_rows, page, head)?,
                        mask: RowMask::Causal {
                            cursor: cur_span,
                            block_t: v.t,
                            coff: 0,
                            pbase: page as u32 * PF_PAGE,
                        },
                    }, None, None)?;
                    // Chunk `i`'s first unit releases chunk `i - 1`'s final P V without an MME
                    // bubble; emit chunk `i - 1`'s combine immediately so it overlaps chunk `i`.
                    if i > 0 && page == 0 && head == 0 {
                        emit_combine(&mut nodes, &mut prev_combine, i - 1)?;
                    }
                }
            }
        }
        pipe.finish(&mut nodes);
        emit_combine(&mut nodes, &mut prev_combine, DECODE_QUAD_CHUNKS - 1)?;
        Ok(direct_trace::thin(direct_trace::edges(b, nodes, &reuse, &[], &what)?, direct_trace::skip()?))
    }).map_err(|e| format!("{what} prep: {e}"))?)
}

#[allow(clippy::too_many_arguments)]
fn prepare_decode_plan(
    session: &mut DagSession,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
    block: bool,
) -> Result<DecodePlan> {
    let v = DecodeView::new(block, slots, layout);
    let skip = direct_trace::skip()?;
    let reuse = v.reuse(layout);
    let pg = &layout.pages;
    let n_groups = N_LAYERS / 4;
    let inplace = (layout.kv_chunks as usize).min(INPLACE_CHUNKS);

    let embed = session.prepare(|b| {
        if block {
            build_block_embed_nodes(b, bound, rk, slots, texts, layout)
        } else {
            build_embed_nodes(b, bound, rk, slots, texts, layout)
        }
    })?;

    let mut groups = Vec::with_capacity(n_groups);
    for g in 0..n_groups {
        check_stop()?;
        let base_l = 4 * g;
        let full_l = base_l + PF_SWA_FUSED;
        let what = format!("decode_group(t={},g={})", v.t, g);
        groups.push(session.prepare_tiled_windows_reusing(&reuse, |b| {
            let mut nodes = Vec::with_capacity(192);
            let mut marks = Vec::new();
            let mut prev_tail: Option<usize> = None;
            if g > 0 {
                let prev_full = base_l - 1;
                marks.push((0, format!("layer {prev_full} full post")));
                nodes.push(Node {
                    op: row_pipe::combine_finish(
                        b,
                        rk,
                        v.q_rows,
                        N_KV_HEADS,
                        pg.decode_ao_acc_view(v.q_rows)?,
                        pg.decode_stats_acc_view(v.q_rows)?,
                        pg.decode_out_view(v.q_rows)?,
                    )?,
                    after: vec![],
                });
                append_decode_post_nodes(&mut nodes, b, bound, &v, texts, layout, steer, prev_full, pg.decode_out_view(v.q_rows)?)?;
                prev_tail = Some(nodes.len() - 1);
            }
            for (idx, l) in (base_l..full_l).enumerate() {
                let start = nodes.len();
                marks.push((start, format!("layer {l} swa pre")));
                append_decode_pre_nodes(&mut nodes, b, bound, &v, texts, layout, l)?;
                if let Some(t) = prev_tail {
                    nodes[start].after.push(t);
                }
                marks.push((nodes.len(), format!("layer {l} swa attn")));
                append_decode_swa_nodes(&mut nodes, b, rk, &v, layout, l, idx)?;
                marks.push((nodes.len(), format!("layer {l} swa post")));
                append_decode_post_nodes(&mut nodes, b, bound, &v, texts, layout, steer, l, pg.decode_swa_out_view(idx, v.q_rows)?)?;
                prev_tail = Some(nodes.len() - 1);
            }
            let start = nodes.len();
            marks.push((start, format!("layer {full_l} full pre")));
            append_decode_pre_nodes(&mut nodes, b, bound, &v, texts, layout, full_l)?;
            if let Some(t) = prev_tail {
                nodes[start].after.push(t);
            }
            Ok(direct_trace::thin(direct_trace::edges(b, nodes, &reuse, &marks, &what)?, skip))
        }).map_err(|e| format!("{what} prep: {e}"))?);
    }

    let last_l = N_LAYERS - 1;
    let tail_no_readout = session.prepare_tiled_windows_reusing(&reuse, |b| {
        let mut nodes = Vec::with_capacity(24);
        nodes.push(Node {
            op: row_pipe::combine_finish(
                b,
                rk,
                v.q_rows,
                N_KV_HEADS,
                pg.decode_ao_acc_view(v.q_rows)?,
                pg.decode_stats_acc_view(v.q_rows)?,
                pg.decode_out_view(v.q_rows)?,
            )?,
            after: vec![],
        });
        append_decode_post_nodes(&mut nodes, b, bound, &v, texts, layout, steer, last_l, pg.decode_out_view(v.q_rows)?)?;
        let what = format!("decode_tail(t={})", v.t);
        Ok(direct_trace::thin(direct_trace::edges(b, nodes, &reuse, &[], &what)?, skip))
    })?;

    let tail_readout = session.prepare_tiled_windows_reusing(&reuse, |b| {
        let mut nodes = Vec::with_capacity(32);
        nodes.push(Node {
            op: row_pipe::combine_finish(
                b,
                rk,
                v.q_rows,
                N_KV_HEADS,
                pg.decode_ao_acc_view(v.q_rows)?,
                pg.decode_stats_acc_view(v.q_rows)?,
                pg.decode_out_view(v.q_rows)?,
            )?,
            after: vec![],
        });
        append_decode_post_nodes(&mut nodes, b, bound, &v, texts, layout, steer, last_l, pg.decode_out_view(v.q_rows)?)?;
        let r_start = nodes.len();
        let prev_tail = r_start - 1;
        let ro = if block {
            build_block_readout_nodes(b, bound, slots, texts, layout)?
        } else {
            build_readout_nodes(b, bound, slots, texts, layout)?
        };
        for mut n in ro {
            n.after.clear();
            nodes.push(n);
        }
        nodes[r_start].after.push(prev_tail);
        let what = format!("decode_tail_readout(t={})", v.t);
        Ok(direct_trace::thin(direct_trace::edges(b, nodes, &reuse, &[], &what)?, skip))
    })?;

    let mut chunk0 = Vec::with_capacity(n_groups);
    let n_quads = inplace / DECODE_QUAD_CHUNKS;
    let mut quad_chunks = Vec::with_capacity(n_groups);
    let mut single_chunks = Vec::with_capacity(n_groups);
    for g in 0..n_groups {
        check_stop()?;
        let full_l = 4 * g + PF_SWA_FUSED;
        let mut c0_vec = Vec::with_capacity(PF_PAGES);
        for pages in 1..=PF_PAGES {
            c0_vec.push(prepare_decode_chunk_dag(session, rk, &v, layout, Some((full_l, 0)), pages, true)?);
        }
        chunk0.push(c0_vec.try_into().map_err(|_| "chunk0 count mismatch")?);

        let mut layer_quads = Vec::with_capacity(n_quads);
        for q in 0..n_quads {
            let c0 = q * DECODE_QUAD_CHUNKS;
            layer_quads.push(prepare_decode_quad_dag(session, rk, &v, layout, full_l, c0)?);
        }
        quad_chunks.push(layer_quads);

        let mut layer_singles = Vec::with_capacity(inplace.saturating_sub(1));
        for c in 1..inplace {
            layer_singles.push(prepare_decode_chunk_dag(session, rk, &v, layout, Some((full_l, c)), PF_PAGES, false)?);
        }
        single_chunks.push(layer_singles);
    }

    let staged_pages = if layout.kv_chunks as usize > INPLACE_CHUNKS {
        let mut sp = Vec::with_capacity(PF_PAGES);
        for pages in 1..=PF_PAGES {
            sp.push(prepare_decode_chunk_dag(session, rk, &v, layout, None, pages, false)?);
        }
        Some(sp.try_into().map_err(|_| "staged_pages count mismatch")?)
    } else {
        None
    };

    Ok(DecodePlan {
        embed,
        groups,
        tail_no_readout,
        tail_readout,
        chunk0,
        quad_chunks,
        single_chunks,
        staged_pages,
    })
}

fn prepare_calib_dags(
    session: &mut DagSession,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<CalibDags> {
    let v = DecodeView::new(true, slots, layout);
    let reuse = v.reuse(layout);
    let pg = &layout.pages;
    let mut layers = Vec::with_capacity(N_LAYERS);
    for l in 0..N_LAYERS {
        check_stop()?;
        if is_full_layer(l) {
            let pre = session.prepare_tiled_windows_reusing(&reuse, |b| {
                let mut nodes = Vec::with_capacity(24);
                append_decode_pre_nodes(&mut nodes, b, bound, &v, texts, layout, l)?;
                Ok(direct_trace::edges(b, nodes, &reuse, &[], &format!("calib_pre[{l}]"))?)
            })?;
            let post = session.prepare_tiled_windows_reusing(&reuse, |b| {
                let mut nodes = Vec::with_capacity(24);
                nodes.push(Node {
                    op: row_pipe::combine_finish(
                        b,
                        rk,
                        v.q_rows,
                        N_KV_HEADS,
                        pg.decode_ao_acc_view(v.q_rows)?,
                        pg.decode_stats_acc_view(v.q_rows)?,
                        pg.decode_out_view(v.q_rows)?,
                    )?,
                    after: vec![],
                });
                append_decode_post_nodes(&mut nodes, b, bound, &v, texts, layout, None, l, pg.decode_out_view(v.q_rows)?)?;
                Ok(direct_trace::edges(b, nodes, &reuse, &[], &format!("calib_post[{l}]"))?)
            })?;
            layers.push(CalibLayer::Full { group: l / 4, pre, post });
        } else {
            let dag = session.prepare_tiled_windows_reusing(&reuse, |b| {
                let mut nodes = Vec::with_capacity(48);
                append_decode_pre_nodes(&mut nodes, b, bound, &v, texts, layout, l)?;
                append_decode_swa_nodes(&mut nodes, b, rk, &v, layout, l, 0)?;
                append_decode_post_nodes(&mut nodes, b, bound, &v, texts, layout, None, l, pg.decode_swa_out_view(0, v.q_rows)?)?;
                Ok(direct_trace::edges(b, nodes, &reuse, &[], &format!("calib_swa[{l}]"))?)
            })?;
            layers.push(CalibLayer::Swa(dag));
        }
    }
    Ok(CalibDags { layers })
}


/// Two-tile staggered half-layer 512-row prefill DAGs (`Tile A` at `base`, `Tile B` at `base + 512`),
/// reusing `PrefillDags`'s full-attention page programs while pairing one tile's MME-heavy dense
/// post+pre (`SRAM [0..16.25 MiB)`) with the other tile's TPC-heavy SWA attention (`SRAM [16.25..36.25 MiB)`)
/// via shared `engine::direct_list::merge_pair`.
pub(super) struct PrefillPairDags {
    pub(super) embed_pair: PreparedDag,
    /// Leading solo `PRE(0)` of Tile A.
    pub(super) lead_a: PreparedDag,
    /// Seven paired programs per group `g in 0..13`:
    /// - `[0]`: `SWA_ATTN(4g)(A) || (PRE(0) or FULL_POST(4g-1)+PRE(4g))(B)`
    /// - `[1]`: `(POST(4g)+PRE(4g+1))(A) || SWA_ATTN(4g)(B)`
    /// - `[2]`: `SWA_ATTN(4g+1)(A) || (POST(4g)+PRE(4g+1))(B)`
    /// - `[3]`: `(POST(4g+1)+PRE(4g+2))(A) || SWA_ATTN(4g+1)(B)`
    /// - `[4]`: `SWA_ATTN(4g+2)(A) || (POST(4g+1)+PRE(4g+2))(B)`
    /// - `[5]`: `(POST(4g+2)+PRE(4g+3)+FULL_PREP(4g+3)+cursors)(A) || SWA_ATTN(4g+2)(B)`
    ///   (followed by solo `PAGES(4g+3)(A)`)
    /// - `[6]`: `(FULL_POST(4g+3)[+PRE(4g+4)])(A) || (POST(4g+2)+PRE(4g+3)+FULL_PREP(4g+3)+cursors)(B)`
    ///   (followed by solo `PAGES(4g+3)(B)`)
    pub(super) groups: Vec<[PreparedDag; 7]>,
    /// Trailing solo `FULL_POST(51)` of Tile B.
    pub(super) tail_b: PreparedDag,
}

impl PrefillPairDags {
    pub(super) fn release(self, session: &mut DagSession) {
        let _ = session.release(self.embed_pair);
        let _ = session.release(self.lead_a);
        let _ = session.release(self.tail_b);
        for grp in self.groups {
            for d in grp {
                let _ = session.release(d);
            }
        }
    }
}

fn pf_pair_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GAUDIUM_MG_PF_PAIR").map_or(true, |v| v.trim() != "0"))
}

/// Scratch view of one 512-row prefill tile (used by both single-tile and two-tile paired prefill).
#[derive(Clone, Copy)]
struct PfTileView {
    pf: PrefillScratch,
    f8: F8,
    swa_scores: [Span; PF_SLOTS],
    swa_probs: [Span; PF_SLOTS],
    swa_part: Span,
    swa_stats: Span,
    swa_out: Span,
    full_q_grouped: Span,
}

impl PfTileView {
    fn dense_reuse(&self) -> Vec<Span> {
        let pf = &self.pf;
        let mut r = vec![
            pf.res_a, pf.res_b, pf.res_c, pf.nrm_a, pf.nrm_b,
            pf.q_buf, pf.kv_buf, pf.gate_buf, pf.ao_flat, pf.o_buf,
            pf.mlp_gate, pf.mlp_up, pf.mlp_act, pf.mlp_down,
        ];
        if let Some((_, a)) = self.f8 {
            r.extend([a.nrm_a, a.nrm_b, a.ao, a.act]);
        }
        r
    }

    fn swa_reuse(&self) -> Vec<Span> {
        let mut r = Vec::with_capacity(5);
        r.push(self.pf.q_grouped);
        r.extend(self.swa_scores);
        r.extend(self.swa_probs);
        r
    }

    fn ao_sub(&self, s: usize) -> Result<Span> {
        match self.f8 {
            Some((_, a)) => Fp8Layout::ao_sub(a.ao, s),
            None => self.pf.ao_sub(s),
        }
    }

    fn ao_in(&self) -> Span {
        self.f8.map_or(self.pf.ao_flat, |(_, a)| a.ao)
    }
}

/// Push a node and its estimated duration (tenths of a microsecond) for `direct_list` merging.
fn push_est(nodes: &mut Vec<Node>, est: &mut Vec<u32>, op: Operation, tenths_us: u32) {
    nodes.push(Node { op, after: vec![] });
    est.push(tenths_us.max(1));
}

fn push_prods_est(
    nodes: &mut Vec<Node>,
    est: &mut Vec<u32>,
    ops: Vec<Operation>,
    total_tenths_us: u32,
) {
    let each = (total_tenths_us / (ops.len().max(1) as u32)).max(1);
    for op in ops {
        push_est(nodes, est, op, each);
    }
}

/// Fused windowed-streaming DAGs for 512-row prefill on `direct_pages::row_pipe`.
pub(super) struct PrefillDags {
    pub(super) embed_dag: PreparedDag,
    /// 13 groups: each fuses 3 SWA layers (4g..4g+3) and the pre half of full layer 4g+3.
    pub(super) pf_group_pre: Vec<PreparedDag>,
    /// Direct in-place chunk-0 page DAGs per full layer (`pf_chunk0[g][pages - 1]`, `first = true`).
    pub(super) pf_chunk0: Vec<[PreparedDag; PF_PAGES]>,
    /// Direct in-place full-chunk (4-page) DAGs per full layer (`pf_full_chunk[g][c - 1]`, `c in 1..inplace`).
    pub(super) pf_full_chunk: Vec<Vec<PreparedDag>>,
    /// 3-node eDMA stage DAGs (`pf_edma_stage[g][c - 1]`, `c in 1..kv_chunks`), used only for
    /// partial tail chunks (`pages in 1..=3`) in prefill and `c >= INPLACE_CHUNKS` (>327K).
    pub(super) pf_edma_stage: Vec<Vec<PreparedDag>>,
    /// Shared eDMA-staged page DAGs (`pages = 1..=4`, `first = false`).
    pub(super) pf_pages_staged: [PreparedDag; PF_PAGES],
    /// 13 programs: `combine_finish`, attention gates, and post half of each full layer.
    pub(super) pf_post: Vec<PreparedDag>,
}

impl PrefillDags {
    pub(super) fn release(self, session: &mut DagSession) {
        let _ = session.release(self.embed_dag);
        for d in self.pf_group_pre.into_iter().chain(self.pf_post) {
            let _ = session.release(d);
        }
        for arr in self.pf_chunk0 {
            for d in arr {
                let _ = session.release(d);
            }
        }
        for v in self.pf_full_chunk.into_iter().chain(self.pf_edma_stage) {
            for d in v {
                let _ = session.release(d);
            }
        }
        for d in self.pf_pages_staged {
            let _ = session.release(d);
        }
    }
}

fn pf_scratch_reuse(layout: &ModelLayout) -> Vec<Span> {
    let pf = &layout.prefill;
    let pg = &layout.pages;
    let mut reuse = vec![
        pf.res_a, pf.res_b, pf.res_c, pf.nrm_a, pf.nrm_b,
        pf.q_buf, pf.kv_buf, pf.gate_buf, pf.q_grouped,
        pf.o_buf, pf.mlp_gate, pf.mlp_up, pf.mlp_act, pf.mlp_down,
    ];
    if let Some(f) = &layout.fp8 {
        reuse.extend([f.prefill.nrm_a, f.prefill.nrm_b, f.prefill.act]);
    }
    reuse.extend(pg.pf_swa_scores);
    reuse.extend(pg.pf_swa_probs);
    reuse
}

/// FP8 producer programs and A-operand buffers of one tile height, `Some` exactly with FP8 weights.
type F8 = Option<(Fp8Slots, Fp8Acts)>;

fn fp8_ctx(slots: Slots, layout: &ModelLayout, pick: impl Fn(&Fp8Layout) -> Fp8Acts) -> F8 {
    Some((slots.fp8?, pick(layout.fp8.as_ref()?)))
}

/// The FP8 twin of a BF16 MME A-operand buffer when the weights are FP8.
fn f8_in(f8: F8, pick: impl Fn(&Fp8Acts) -> Span, bf16: Span) -> Span {
    f8.map_or(bf16, |(_, a)| pick(&a))
}

/// A `(x, y) -> out` TPC launch: the BF16 program, or (FP8 weights) its twin that also reads the
/// layer's scale table and writes the FP8 A operand of the next projection.
#[allow(clippy::too_many_arguments)]
fn scaled_op(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    texts: &Texts,
    bf16: Slot,
    fp8: Option<Slot>,
    ins: [Span; 2],
    scale: Span,
    out: Span,
) -> Result<Operation> {
    let (slot, args) = match fp8 {
        Some(s) => (s, texts.programs[s].args(&[ins[0], ins[1], scale, out])?),
        None => (bf16, texts.programs[bf16].args(&[ins[0], ins[1], out])?),
    };
    Ok(Operation::Tpc(bound.launch(b, slot, &args)?))
}

fn build_pf_embed_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<Vec<Node>> {
    let pf = &layout.prefill;
    let args = texts.programs[slots.pf_embed].args(&[layout.embed_tokens, pf.tok_ids, pf.res_a])?;
    let cur_lines = layout.pages.group_cursors_view(layout.kv_chunks)?;
    Ok(vec![
        Node {
            op: Operation::Tpc(bound.launch(b, slots.pf_embed, &args)?),
            after: vec![],
        },
        Node {
            op: row_pipe::cursors(b, rk, pf.cursors[0], cur_lines, layout.kv_chunks, KV_CHUNK)?,
            after: vec![],
        },
    ])
}

#[allow(clippy::too_many_arguments)]
fn append_pf_pre_gemms_tv(
    nodes: &mut Vec<Node>,
    est: &mut Vec<u32>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    tv: &PfTileView,
    layer: usize,
) -> Result<()> {
    let ls = &layout.layers[layer];
    let f8 = tv.f8;
    let fp8 = f8.is_some();
    let pf = &tv.pf;
    let unit = if fp8 { 1 } else { 2 };
    let (inp, _, _) = pf.layer_io(layer);
    let args = scaled_op(
        b,
        bound,
        texts,
        slots.pf_rmsnorm,
        f8.map(|f| f.0.pf_norm_in),
        [inp, ls.in_norm],
        ls.scale,
        f8_in(f8, |a| a.nrm_a, pf.nrm_a),
    )?;
    push_est(nodes, est, args, 500);
    push_prods_est(
        nodes,
        est,
        Dense::proj(fp8, PREFILL_ROWS, HIDDEN, Q_DIM)
            .products([f8_in(f8, |a| a.nrm_a, pf.nrm_a), ls.q_proj, pf.q_buf])?,
        400 * unit,
    );
    push_prods_est(
        nodes,
        est,
        Dense::proj(fp8, PREFILL_ROWS, HIDDEN, 512)
            .products([f8_in(f8, |a| a.nrm_a, pf.nrm_a), ls.kv_proj, pf.kv_buf])?,
        100 * unit,
    );
    push_prods_est(
        nodes,
        est,
        Dense::proj(fp8, PREFILL_ROWS, HIDDEN, Q_DIM)
            .products([f8_in(f8, |a| a.nrm_a, pf.nrm_a), ls.gate_proj, pf.gate_buf])?,
        400 * unit,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn append_pf_attn_prep_tv(
    nodes: &mut Vec<Node>,
    est: &mut Vec<u32>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    tv: &PfTileView,
    layer: usize,
) -> Result<()> {
    let ls = &layout.layers[layer];
    let pf = &tv.pf;
    let full = is_full_layer(layer);
    let prep_slot = if full {
        slots.pf_attn_prep_vp_nope
    } else {
        slots.pf_attn_prep_vp_rope
    };
    let args = if full {
        attn_prep_vp_nope_args(
            texts.programs[prep_slot],
            PREFILL_ROWS,
            &[HEAD_DIM, PF_M_ATTN, N_KV_HEADS, PF_SUBS as u32],
            layout,
            pf.q_buf,
            pf.kv_buf,
            pf.cursors[0],
            ls.scale,
            tv.full_q_grouped,
            ls.k_cache,
            ls.v_cache,
        )?
    } else {
        texts.programs[prep_slot].args(&attn_prep_vp_rope_views(
            layout.values8,
            [pf.q_buf, pf.kv_buf, pf.cursors[0], layout.rope_cos, layout.rope_sin],
            ls.scale,
            [pf.q_grouped, ls.k_cache, ls.v_cache],
        ))?
    };
    push_est(nodes, est, Operation::Tpc(bound.launch(b, prep_slot, &args)?), 550);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn append_pf_pre_nodes_tv(
    nodes: &mut Vec<Node>,
    est: &mut Vec<u32>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    tv: &PfTileView,
    layer: usize,
) -> Result<()> {
    append_pf_pre_gemms_tv(nodes, est, b, bound, slots, texts, layout, tv, layer)?;
    append_pf_attn_prep_tv(nodes, est, b, bound, slots, texts, layout, tv, layer)
}

fn append_pf_pre_nodes(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
) -> Result<()> {
    let pg = &layout.pages;
    let tv = PfTileView {
        pf: layout.prefill,
        f8: fp8_ctx(slots, layout, |l| l.prefill),
        swa_scores: pg.pf_swa_scores,
        swa_probs: pg.pf_swa_probs,
        swa_part: pg.pf_swa_part[0],
        swa_stats: pg.pf_swa_stats[0],
        swa_out: pg.pf_swa_out[0],
        full_q_grouped: layout.prefill.q_grouped,
    };
    let mut est = Vec::new();
    append_pf_pre_nodes_tv(nodes, &mut est, b, bound, slots, texts, layout, &tv, layer)
}

/// Query rows of sub-block `s` for KV head `head`: `[PF_M_ATTN x HEAD_DIM]` bf16.
fn pf_unit_queries(pf: &PrefillScratch, s: usize, head: usize) -> Result<Span> {
    let bytes = u64::from(PF_M_ATTN) * u64::from(HEAD_DIM) * 2;
    Ok(pf.q_sub(s)?.subspan(head as u64 * bytes, bytes)?)
}

/// The eight F32 gates of a layer's normalised attention output.
#[allow(clippy::too_many_arguments)]
fn append_pf_gate_nodes_tv(
    nodes: &mut Vec<Node>,
    est: &mut Vec<u32>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    tv: &PfTileView,
    layer: usize,
    out: Span,
    gated: impl Fn(usize) -> Result<Span>,
) -> Result<()> {
    for s in 0..PF_SUBS {
        let op = scaled_op(
            b,
            bound,
            texts,
            slots.pf_attn_gate_f32,
            tv.f8.map(|f| f.0.pf_attn_gate_f32),
            [PagesScratch::gate_in(out, s)?, tv.pf.gate_sub(s)?],
            layout.layers[layer].scale,
            gated(s)?,
        )?;
        push_est(nodes, est, op, 100);
    }
    Ok(())
}

/// The eight F32 gates of a layer's normalised attention output (single-tile wrapper).
#[allow(clippy::too_many_arguments)]
fn append_pf_gate_nodes(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
    out: Span,
    gated: impl Fn(usize) -> Result<Span>,
) -> Result<()> {
    let pg = &layout.pages;
    let tv = PfTileView {
        pf: layout.prefill,
        f8: fp8_ctx(slots, layout, |l| l.prefill),
        swa_scores: pg.pf_swa_scores,
        swa_probs: pg.pf_swa_probs,
        swa_part: pg.pf_swa_part[0],
        swa_stats: pg.pf_swa_stats[0],
        swa_out: pg.pf_swa_out[0],
        full_q_grouped: layout.prefill.q_grouped,
    };
    let mut est = Vec::new();
    append_pf_gate_nodes_tv(nodes, &mut est, b, bound, slots, texts, layout, &tv, layer, out, gated)
}

/// Sliding-window attention of one prefill SWA layer over its ring using `direct_pages::row_pipe`:
/// reads natural `k_cache` and paired `v_cache` directly in place (zero staging/transpose).
#[allow(clippy::too_many_arguments)]
fn append_pf_swa_nodes_tv(
    nodes: &mut Vec<Node>,
    est: &mut Vec<u32>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    tv: &PfTileView,
    layer: usize,
    gated: impl Fn(usize) -> Result<Span>,
) -> Result<()> {
    let ls = &layout.layers[layer];
    let pf = &tv.pf;
    let mut pipe = RowPipeline::new(rk, PF_M_ATTN, HEAD_DIM, tv.swa_scores, tv.swa_probs)?;
    let part_unit = |unit: u32| -> Result<Span> {
        let bytes = u64::from(PF_M_ATTN) * 256 * 4;
        Ok(tv.swa_part.subspan(u64::from(unit) * bytes, bytes)?)
    };
    let stats_unit = |unit: u32| -> Result<Span> {
        let bytes = u64::from(PF_M_ATTN) * 128 * 4;
        Ok(tv.swa_stats.subspan(u64::from(unit) * bytes, bytes)?)
    };
    for s in 0..PF_SUBS {
        for head in 0..N_KV_HEADS as usize {
            let unit = s as u32 * N_KV_HEADS + head as u32;
            let before = nodes.len();
            pipe.unit(
                b,
                nodes,
                &RowUnit {
                    queries: pf_unit_queries(pf, s, head)?,
                    keys: ls.k_swa_head(head)?,
                    key_rows: SWA_RING,
                    values_pair: ls.v_cache,
                    partial: part_unit(unit)?,
                    stats: stats_unit(unit)?,
                    mask: RowMask::Ring {
                        cursor: pf.cursors[0],
                        block_t: PF_SUB,
                        t0: s as u32 * PF_SUB,
                        window: SLIDING_WINDOW,
                        ring: SWA_RING,
                    },
                },
                None,
                None,
            )?;
            for n in &nodes[before..] {
                est.push(match n.op {
                    Operation::Tpc(_) => 170,
                    Operation::Fp32(_) => 90,
                    _ => 60,
                });
            }
        }
    }
    let before = nodes.len();
    pipe.finish(nodes);
    for _ in before..nodes.len() {
        est.push(90);
    }
    push_est(
        nodes,
        est,
        row_pipe::combine_vp(b, rk, PF_M_ATTN, PF_UNITS, 1, tv.swa_part, tv.swa_stats, tv.swa_out)?,
        450,
    );
    append_pf_gate_nodes_tv(nodes, est, b, bound, slots, texts, layout, tv, layer, tv.swa_out, gated)
}

#[allow(clippy::too_many_arguments)]
fn append_pf_swa_nodes(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
    layer_in_group: usize,
) -> Result<()> {
    let pg = &layout.pages;
    let pf = &layout.prefill;
    let tv = PfTileView {
        pf: *pf,
        f8: fp8_ctx(slots, layout, |l| l.prefill),
        swa_scores: pg.pf_swa_scores,
        swa_probs: pg.pf_swa_probs,
        swa_part: pg.pf_swa_part[layer_in_group],
        swa_stats: pg.pf_swa_stats[layer_in_group],
        swa_out: pg.pf_swa_out[layer_in_group],
        full_q_grouped: pf.q_grouped,
    };
    let mut est = Vec::new();
    append_pf_swa_nodes_tv(nodes, &mut est, b, bound, rk, slots, texts, layout, &tv, layer, |s| {
        match &layout.fp8 {
            Some(f) => f.pf_ao_swa_sub_slot(layer_in_group, s),
            None => pf.ao_swa_sub_slot(layer_in_group, s),
        }
    })
}

#[allow(clippy::too_many_arguments)]
fn append_pf_post_nodes_tv(
    nodes: &mut Vec<Node>,
    est: &mut Vec<u32>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
    tv: &PfTileView,
    layer: usize,
    ao_in: Span,
) -> Result<()> {
    let ls = &layout.layers[layer];
    let f8 = tv.f8;
    let fp8 = f8.is_some();
    let unit = if fp8 { 1 } else { 2 };
    let pf = &tv.pf;
    let (inp, mid, out) = pf.layer_io(layer);
    push_prods_est(
        nodes,
        est,
        Dense::proj(fp8, PREFILL_ROWS, Q_DIM, HIDDEN).products([ao_in, ls.o_proj, pf.o_buf])?,
        400 * unit,
    );
    let a1 = texts.programs[slots.pf_post_norm_add].args(&[pf.o_buf, ls.post_attn_norm, inp, mid])?;
    push_est(nodes, est, Operation::Tpc(bound.launch(b, slots.pf_post_norm_add, &a1)?), 600);
    let a2 = scaled_op(
        b,
        bound,
        texts,
        slots.pf_rmsnorm,
        f8.map(|f| f.0.pf_norm_mlp),
        [mid, ls.pre_ff_norm],
        ls.scale,
        f8_in(f8, |a| a.nrm_b, pf.nrm_b),
    )?;
    push_est(nodes, est, a2, 500);
    push_prods_est(
        nodes,
        est,
        Dense::proj(fp8, PREFILL_ROWS, HIDDEN, INTER)
            .products([f8_in(f8, |a| a.nrm_b, pf.nrm_b), ls.mlp_gate, pf.mlp_gate])?,
        1400 * unit,
    );
    push_prods_est(
        nodes,
        est,
        Dense::proj(fp8, PREFILL_ROWS, HIDDEN, INTER)
            .products([f8_in(f8, |a| a.nrm_b, pf.nrm_b), ls.mlp_up, pf.mlp_up])?,
        1400 * unit,
    );
    let a3 = scaled_op(
        b,
        bound,
        texts,
        slots.pf_swiglu,
        f8.map(|f| f.0.pf_swiglu),
        [pf.mlp_gate, pf.mlp_up],
        ls.scale,
        f8_in(f8, |a| a.act, pf.mlp_act),
    )?;
    push_est(nodes, est, a3, 1000);
    push_prods_est(
        nodes,
        est,
        Dense::proj(fp8, PREFILL_ROWS, INTER, HIDDEN)
            .products([f8_in(f8, |a| a.act, pf.mlp_act), ls.mlp_down, pf.mlp_down])?,
        1400 * unit,
    );
    let a4 = texts.programs[slots.pf_post_norm_add].args(&[pf.mlp_down, ls.post_ff_norm, mid, out])?;
    push_est(nodes, est, Operation::Tpc(bound.launch(b, slots.pf_post_norm_add, &a4)?), 600);
    let final_out = match steer {
        Some((sk, sl, st)) if sl == layer => {
            let steer_out = pf.steer.ok_or("missing prefill steer span")?.1;
            push_est(
                nodes,
                est,
                sk.launch(b, [out, st.r, st.doses, steer_out], HIDDEN, PREFILL_ROWS, 1)?,
                150,
            );
            steer_out
        }
        _ => out,
    };
    if let Some(tap_idx) = TAP_LAYERS.iter().position(|&l| l == layer) {
        let slice_bytes = u64::from(HIDDEN) * u64::from(PREFILL_ROWS) * 2;
        let dst = pf.taps_cat.subspan(tap_idx as u64 * slice_bytes, slice_bytes)?;
        let a5 = texts.programs[slots.pf_copy].args(&[final_out, dst])?;
        push_est(nodes, est, Operation::Tpc(bound.launch(b, slots.pf_copy, &a5)?), 200);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn append_pf_post_nodes(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
    layer: usize,
    ao_in: Span,
) -> Result<()> {
    let pg = &layout.pages;
    let tv = PfTileView {
        pf: layout.prefill,
        f8: fp8_ctx(slots, layout, |l| l.prefill),
        swa_scores: pg.pf_swa_scores,
        swa_probs: pg.pf_swa_probs,
        swa_part: pg.pf_swa_part[0],
        swa_stats: pg.pf_swa_stats[0],
        swa_out: pg.pf_swa_out[0],
        full_q_grouped: layout.prefill.q_grouped,
    };
    let mut est = Vec::new();
    append_pf_post_nodes_tv(nodes, &mut est, b, bound, slots, texts, layout, steer, &tv, layer, ao_in)
}

/// One 512-row prefill page program (`pages` pages, `1..=4`, of 16 units each) using 32 MiB SRAM
/// score/prob ping-pong slots, reading directly in place (`src = Some((layer, chunk))`) or from
/// eDMA staging (`src = None`), and folding online into `(pf_ao_acc, pf_stats_acc)`.
fn prepare_pf_pages_dag(
    session: &mut DagSession,
    rk: &RowPageKernels<'_>,
    layout: &ModelLayout,
    src: Option<(usize, usize)>,
    pages: usize,
    first: bool,
) -> Result<PreparedDag> {
    let pf = &layout.prefill;
    let pg = &layout.pages;
    let reuse = vec![
        pg.pf_scores[0],
        pg.pf_scores[1],
        pg.pf_probs[0],
        pg.pf_probs[1],
    ];
    let what = match src {
        Some((l, c)) => format!("pf_pages(l={l},c={c},p={pages},first={first})"),
        None => format!("pf_pages_staged(p={pages},first={first})"),
    };
    Ok(session.prepare_tiled_windows_reusing(&reuse, |b| {
        let mut pipe = RowPipeline::new(rk, PF_M_ATTN, HEAD_DIM, pg.pf_scores, pg.pf_probs)?;
        let mut nodes = Vec::with_capacity(pages * (PF_UNITS as usize * 3 + 1) + 1);
        let cur_span = match src {
            Some((_, c)) => pg.group_cursor(c)?,
            None => pg.stage_cursor_scalar()?,
        };
        for page in 0..pages {
            let v_page = match src {
                Some((l, c)) => layout.layers[l].v_page(c, page)?,
                None => pg.stage_v_page(page)?,
            };
            for s in 0..PF_SUBS {
                for head in 0..N_KV_HEADS as usize {
                    let k_page = match src {
                        Some((l, c)) => layout.layers[l].k_page(c, head, page)?,
                        None => pg.stage_k_page(head, page)?,
                    };
                    let unit = s as u32 * N_KV_HEADS + head as u32;
                    pipe.unit(b, &mut nodes, &RowUnit {
                        queries: pf_unit_queries(pf, s, head)?,
                        keys: k_page,
                        key_rows: PF_PAGE,
                        values_pair: v_page,
                        partial: pg.pf_part_unit(page, unit)?,
                        stats: pg.pf_stats_unit(page, unit)?,
                        mask: RowMask::Causal {
                            cursor: cur_span,
                            block_t: PF_SUB,
                            coff: s as u32 * PF_SUB,
                            pbase: page as u32 * PF_PAGE,
                        },
                    }, None, None)?;
                }
            }
        }
        pipe.finish(&mut nodes);
        nodes.push(Node {
            op: row_pipe::combine_vp_acc(
                b,
                rk,
                PF_M_ATTN,
                PF_UNITS,
                pages as u32,
                first,
                pg.pf_part_view(pages)?,
                pg.pf_stats_view(pages)?,
                pg.pf_ao_acc,
                pg.pf_stats_acc,
            )?,
            after: vec![],
        });
        Ok(direct_trace::thin(direct_trace::edges(b, nodes, &reuse, &[], &what)?, direct_trace::skip()?))
    }).map_err(|e| format!("{what} prep: {e}"))?)
}

/// 3-node eDMA stage DAGs for chunks `1..kv_chunks` of every full layer (copies K chunk,
/// paired-V chunk, and the chunk's 128-byte cursor line into `pg.stage_*`).
fn prepare_pf_edma_stage_dags(session: &mut DagSession, layout: &ModelLayout) -> Result<Vec<Vec<PreparedDag>>> {
    let pg = &layout.pages;
    let mut all = Vec::with_capacity(N_LAYERS / 4);
    for l in (0..N_LAYERS).filter(|&l| is_full_layer(l)) {
        check_stop()?;
        let ls = &layout.layers[l];
        let mut stages = Vec::with_capacity((layout.kv_chunks as usize).saturating_sub(1));
        for c in 1..layout.kv_chunks as usize {
            let k_src = ls.k_chunk(c)?;
            let v_src = ls.v_chunk(c)?;
            let cur_src = pg.group_cursor_line(c)?;
            stages.push(session.prepare(|_| {
                let ops = row_pipe::stage_chunk_edma(
                    k_src,
                    pg.stage_k,
                    v_src,
                    pg.stage_v,
                    cur_src,
                    pg.stage_cursor,
                )?;
                Ok(ops.into_iter().map(|op| Node { op, after: vec![] }).collect())
            }).map_err(|e| format!("pf_edma_stage[{l},{c}] prep: {e}"))?);
        }
        all.push(stages);
    }
    Ok(all)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn prepare_prefill_dags_with(
    session: &mut DagSession,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
) -> Result<PrefillDags> {
    let embed_dag = session.prepare(|b| build_pf_embed_nodes(b, bound, rk, slots, texts, layout))?;
    let skip = direct_trace::skip()?;
    let pf_reuse = pf_scratch_reuse(layout);
    let n_groups = N_LAYERS / 4;
    let inplace = (layout.kv_chunks as usize).min(INPLACE_CHUNKS);
    let pf = &layout.prefill;
    let pg = &layout.pages;

    let mut pf_group_pre = Vec::with_capacity(n_groups);
    let mut pf_post = Vec::with_capacity(n_groups);
    let mut pf_chunk0 = Vec::with_capacity(n_groups);
    let mut pf_full_chunk = Vec::with_capacity(n_groups);
    for g in 0..n_groups {
        check_stop()?;
        let base_l = 4 * g;
        let full_l = base_l + PF_SWA_FUSED;
        pf_group_pre.push(session.prepare_tiled_windows_reusing(&pf_reuse, |b| {
            let mut nodes = Vec::with_capacity(256);
            let mut marks = Vec::new();
            let mut prev_tail: Option<usize> = None;
            for (idx, l) in (base_l..full_l).enumerate() {
                let start = nodes.len();
                marks.push((start, format!("layer {l} projections")));
                append_pf_pre_nodes(&mut nodes, b, bound, slots, texts, layout, l)?;
                if let Some(t) = prev_tail { nodes[start].after.push(t); }
                marks.push((nodes.len(), format!("layer {l} window attention")));
                append_pf_swa_nodes(&mut nodes, b, bound, rk, slots, texts, layout, l, idx)?;
                let ao_in = layout.fp8.map_or(pf.ao_flat_swa[idx], |f| f.pf_ao_swa[idx]);
                marks.push((nodes.len(), format!("layer {l} output and MLP")));
                append_pf_post_nodes(&mut nodes, b, bound, slots, texts, layout, steer, l, ao_in)?;
                prev_tail = Some(nodes.len() - 1);
            }
            let start = nodes.len();
            marks.push((start, format!("layer {full_l} projections")));
            append_pf_pre_nodes(&mut nodes, b, bound, slots, texts, layout, full_l)?;
            if let Some(t) = prev_tail { nodes[start].after.push(t); }
            Ok(direct_trace::thin(direct_trace::edges(b, nodes, &pf_reuse, &marks, &format!("pf_group_pre[{g}]"))?, skip))
        }).map_err(|e| format!("pf_group_pre[{g}] prep: {e}"))?);

        let f8 = fp8_ctx(slots, layout, |l| l.prefill);
        let pf_ao_in = f8_in(f8, |a| a.ao, pf.ao_flat);
        pf_post.push(session.prepare_tiled_windows_reusing(&pf_reuse, |b| {
            let mut nodes = Vec::with_capacity(32);
            nodes.push(Node {
                op: row_pipe::combine_finish(b, rk, PF_M_ATTN, PF_UNITS, pg.pf_ao_acc, pg.pf_stats_acc, pg.pf_out)?,
                after: vec![],
            });
            let mut marks = vec![(0, "the attention finish".to_string()), (1, "the attention gate".to_string())];
            append_pf_gate_nodes(&mut nodes, b, bound, slots, texts, layout, full_l, pg.pf_out, |s| match &layout.fp8 {
                Some(f) => f.pf_ao_sub(s),
                None => pf.ao_sub(s),
            })?;
            marks.push((nodes.len(), "the output and MLP".to_string()));
            append_pf_post_nodes(&mut nodes, b, bound, slots, texts, layout, steer, full_l, pf_ao_in)?;
            Ok(direct_trace::thin(direct_trace::edges(b, nodes, &pf_reuse, &marks, &format!("pf_post[{g}]"))?, skip))
        }).map_err(|e| format!("pf_post[{g}] prep: {e}"))?);

        let mut c0_vec = Vec::with_capacity(PF_PAGES);
        for pages in 1..=PF_PAGES {
            c0_vec.push(prepare_pf_pages_dag(session, rk, layout, Some((full_l, 0)), pages, true)?);
        }
        pf_chunk0.push(c0_vec.try_into().map_err(|_| "pf_chunk0 count mismatch")?);

        let mut full_vec = Vec::with_capacity(inplace.saturating_sub(1));
        for c in 1..inplace {
            full_vec.push(prepare_pf_pages_dag(session, rk, layout, Some((full_l, c)), PF_PAGES, false)?);
        }
        pf_full_chunk.push(full_vec);
    }

    let pf_edma_stage = prepare_pf_edma_stage_dags(session, layout)?;
    let mut staged_vec = Vec::with_capacity(PF_PAGES);
    for pages in 1..=PF_PAGES {
        staged_vec.push(prepare_pf_pages_dag(session, rk, layout, None, pages, false)?);
    }
    let pf_pages_staged = staged_vec.try_into().map_err(|_| "pf_pages_staged count mismatch")?;

    Ok(PrefillDags {
        embed_dag,
        pf_group_pre,
        pf_chunk0,
        pf_full_chunk,
        pf_edma_stage,
        pf_pages_staged,
        pf_post,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_pf_pre_only_stream(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    tv: &PfTileView,
    layer: usize,
) -> Result<(Vec<Node>, Vec<u32>)> {
    let mut nodes = Vec::with_capacity(16);
    let mut est = Vec::with_capacity(16);
    append_pf_pre_gemms_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, tv, layer)?;
    let reuse = tv.dense_reuse();
    let nodes = b
        .with_tiled_reuse(nodes, &reuse)
        .map_err(|e| format!("pf_pair_pre_only[{layer}] edges: {e}"))?;
    Ok((nodes, est))
}

#[allow(clippy::too_many_arguments)]
fn build_pf_swa_attn_stream(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    tv: &PfTileView,
    layer: usize,
) -> Result<(Vec<Node>, Vec<u32>)> {
    let mut nodes = Vec::with_capacity(64);
    let mut est = Vec::with_capacity(64);
    append_pf_attn_prep_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, tv, layer)?;
    append_pf_swa_nodes_tv(&mut nodes, &mut est, b, bound, rk, slots, texts, layout, tv, layer, |s| tv.ao_sub(s))?;
    let reuse = tv.swa_reuse();
    let nodes = b
        .with_tiled_reuse(nodes, &reuse)
        .map_err(|e| format!("pf_pair_swa_attn[{layer}] edges: {e}"))?;
    Ok((nodes, est))
}

#[allow(clippy::too_many_arguments)]
fn build_pf_post_next_pre_stream(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
    tv: &PfTileView,
    post_l: usize,
    is_full_post: bool,
    next_pre_l: Option<usize>,
    full_prep_l: Option<usize>,
) -> Result<(Vec<Node>, Vec<u32>)> {
    let pg = &layout.pages;
    let mut nodes = Vec::with_capacity(48);
    let mut est = Vec::with_capacity(48);
    if is_full_post {
        push_est(
            &mut nodes,
            &mut est,
            row_pipe::combine_finish(b, rk, PF_M_ATTN, PF_UNITS, pg.pf_ao_acc, pg.pf_stats_acc, pg.pf_out)?,
            300,
        );
        append_pf_gate_nodes_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, tv, post_l, pg.pf_out, |s| tv.ao_sub(s))?;
    }
    append_pf_post_nodes_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, steer, tv, post_l, tv.ao_in())?;
    if let Some(next_l) = next_pre_l {
        let post_tail = nodes.len() - 1;
        let pre_start = nodes.len();
        append_pf_pre_gemms_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, tv, next_l)?;
        nodes[pre_start].after.push(post_tail);
    }
    if let Some(fl) = full_prep_l {
        append_pf_attn_prep_tv(&mut nodes, &mut est, b, bound, slots, texts, layout, tv, fl)?;
        let cur_lines = layout.pages.group_cursors_view(layout.kv_chunks)?;
        push_est(
            &mut nodes,
            &mut est,
            row_pipe::cursors(b, rk, tv.pf.cursors[0], cur_lines, layout.kv_chunks, KV_CHUNK)?,
            20,
        );
    }
    let reuse = tv.dense_reuse();
    let nodes = b
        .with_tiled_reuse(nodes, &reuse)
        .map_err(|e| format!("pf_pair_dense[{post_l}] edges: {e}"))?;
    Ok((nodes, est))
}

fn pf_pair_score(op: &Operation, t: u32) -> u32 {
    let pct = match op {
        Operation::Gemm(_) | Operation::DenseF32(_) | Operation::Fp32(_) => 130,
        Operation::Tpc(_) => 112,
        _ => 100,
    };
    (u64::from(t) * pct / 100).max(1) as u32
}

/// Prepare half-layer staggered two-tile paired 512-row prefill DAGs (Tile A at `base`,
/// Tile B at `base + 512`), keeping both dense A-operands (`nrm_a`, `nrm_b`, FP8 `act`)
/// AND SWA ping-pong scores/probs 100% resident in the 44.5 MiB SRAM pool while overlapping
/// one tile's MME-heavy dense post+pre against the other tile's TPC-heavy SWA attention.
#[allow(clippy::too_many_arguments)]
fn prepare_prefill_pair_dags(
    session: &mut DagSession,
    bound: &Bound<'_>,
    rk: &RowPageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    steer: Option<(&SteerKernel, usize, &SteerSpans)>,
    sram_span: Span,
    pf_a_hbm: PrefillScratch,
    fp8_a_hbm: Option<Fp8Acts>,
) -> Result<PrefillPairDags> {
    let pg = &layout.pages;
    let skip = direct_trace::skip()?;
    let swa_sz = PagesScratch::PF_SWA_SLOT_BYTES;
    let (dense0_pf, dense1_pf, dense0_f8, dense1_f8, swa_sram_off) = if let Some(fa) = fp8_a_hbm {
        let fb = layout.fp8.ok_or("missing fp8 layout")?.prefill_b;
        let sz_nrm = fa.nrm_a.bytes();
        let sz_act = fa.act.bytes();
        let mut off = 0u64;
        let mut take = |len: u64| -> Result<Span> {
            let sp = sram_span.subspan(off, len)?;
            off += len;
            Ok(sp)
        };
        // Slot 0 [0..16.25 MiB): dense A-operands (`ao` stays in HBM across program boundaries).
        let d0 = Fp8Acts { nrm_a: take(sz_nrm)?, nrm_b: take(sz_nrm)?, ao: fa.ao, act: take(sz_act)? };
        // Slot 1 [16.25..32.5 MiB): second tile's dense A-operands for `s6` (no SWA in `s6`).
        let d1 = Fp8Acts { nrm_a: take(sz_nrm)?, nrm_b: take(sz_nrm)?, ao: fb.ao, act: take(sz_act)? };
        (pf_a_hbm, layout.prefill_b, Some(d0), Some(d1), sz_nrm * 2 + sz_act)
    } else {
        let sz_nrm = pf_a_hbm.nrm_a.bytes();
        let mut off = 0u64;
        let mut take = |len: u64| -> Result<Span> {
            let sp = sram_span.subspan(off, len)?;
            off += len;
            Ok(sp)
        };
        // BF16: `nrm_a + nrm_b` = 13 MiB per slot; `mlp_act` (19.5 MiB) stays in HBM.
        let mut p0 = pf_a_hbm;
        p0.nrm_a = take(sz_nrm)?;
        p0.nrm_b = take(sz_nrm)?;
        let mut p1 = layout.prefill_b;
        p1.nrm_a = take(sz_nrm)?;
        p1.nrm_b = take(sz_nrm)?;
        (p0, p1, None, None, sz_nrm * 2)
    };
    let swa_scores_sram = [
        sram_span.subspan(swa_sram_off, swa_sz)?,
        sram_span.subspan(swa_sram_off + swa_sz, swa_sz)?,
    ];
    let swa_probs_sram = [
        sram_span.subspan(swa_sram_off + 2 * swa_sz, swa_sz)?,
        sram_span.subspan(swa_sram_off + 3 * swa_sz, swa_sz)?,
    ];

    let make_dense_tv = |is_b: bool, slot1: bool| -> PfTileView {
        let (base_pf, base_f8, swa_part, swa_stats, swa_out) = if !is_b {
            (pf_a_hbm, fp8_a_hbm, pg.pf_swa_part[0], pg.pf_swa_stats[0], pg.pf_swa_out[0])
        } else {
            (layout.prefill_b, layout.fp8.map(|f| f.prefill_b), pg.pf_swa_part_b, pg.pf_swa_stats_b, pg.pf_swa_out_b)
        };
        let mut pf = base_pf;
        let f8 = match (slots.fp8, base_f8) {
            (Some(fs), Some(bf)) => {
                let s = if slot1 { dense1_f8.unwrap() } else { dense0_f8.unwrap() };
                Some((fs, Fp8Acts { nrm_a: s.nrm_a, nrm_b: s.nrm_b, ao: bf.ao, act: s.act }))
            }
            _ => {
                let src = if slot1 { dense1_pf } else { dense0_pf };
                pf.nrm_a = src.nrm_a;
                pf.nrm_b = src.nrm_b;
                None
            }
        };
        PfTileView {
            pf,
            f8,
            swa_scores: pg.pf_swa_scores,
            swa_probs: pg.pf_swa_probs,
            swa_part,
            swa_stats,
            swa_out,
            full_q_grouped: layout.prefill.q_grouped,
        }
    };
    let make_swa_tv = |is_b: bool| -> PfTileView {
        if !is_b {
            PfTileView {
                pf: pf_a_hbm,
                f8: slots.fp8.zip(fp8_a_hbm),
                swa_scores: swa_scores_sram,
                swa_probs: swa_probs_sram,
                swa_part: pg.pf_swa_part[0],
                swa_stats: pg.pf_swa_stats[0],
                swa_out: pg.pf_swa_out[0],
                full_q_grouped: layout.prefill.q_grouped,
            }
        } else {
            PfTileView {
                pf: layout.prefill_b,
                f8: fp8_ctx(slots, layout, |l| l.prefill_b),
                swa_scores: swa_scores_sram,
                swa_probs: swa_probs_sram,
                swa_part: pg.pf_swa_part_b,
                swa_stats: pg.pf_swa_stats_b,
                swa_out: pg.pf_swa_out_b,
                full_q_grouped: layout.prefill.q_grouped,
            }
        }
    };

    let tv_a_d0 = make_dense_tv(false, false);
    let tv_b_d0 = make_dense_tv(true, false);
    let tv_b_d1 = make_dense_tv(true, true);
    let tv_a_swa = make_swa_tv(false);
    let tv_b_swa = make_swa_tv(true);

    let join_reuse = |a: &[Span], b: &[Span]| -> Vec<Span> {
        let mut r = Vec::with_capacity(a.len() + b.len());
        r.extend_from_slice(a);
        r.extend_from_slice(b);
        r
    };
    let r_a_d0 = tv_a_d0.dense_reuse();
    let r_b_d0 = tv_b_d0.dense_reuse();
    let r_b_d1 = tv_b_d1.dense_reuse();
    let r_a_swa = tv_a_swa.swa_reuse();
    let r_b_swa = tv_b_swa.swa_reuse();
    let r_aswa_bd0 = join_reuse(&r_a_swa, &r_b_d0);
    let r_ad0_bswa = join_reuse(&r_a_d0, &r_b_swa);
    let r_ad0_bd1 = join_reuse(&r_a_d0, &r_b_d1);

    // (the streams of one tile's window layer and of the other's MLP and projections, for the timing run)
    let streams = [("window", 0), ("post and pre", 0), ("page finish", 3)];
    for (what, layer) in streams.into_iter().filter(|_| direct_trace::op_prof()) {
        let mut seen = (Vec::new(), Vec::new());
        let dag = session.prepare(|b| {
            seen = match (what, layer) {
                ("window", l) => build_pf_swa_attn_stream(b, bound, rk, slots, texts, layout, &tv_a_swa, l)?,
                (_, l) => build_pf_post_next_pre_stream(b, bound, rk, slots, texts, layout, steer, &tv_b_d0, l, l == 3, Some(l + 1), None)?,
            };
            Ok(seen.0[..1].to_vec())
        })?;
        session.release(dag)?;
        direct_trace::solo(session, what, &seen.0, &seen.1)?;
    }

    let embed_pair = session.prepare(|b| {
        let a_args = texts.programs[slots.pf_embed]
            .args(&[layout.embed_tokens, pf_a_hbm.tok_ids, pf_a_hbm.res_a])?;
        let b_args = texts.programs[slots.pf_embed]
            .args(&[layout.embed_tokens, layout.prefill_b.tok_ids, layout.prefill_b.res_a])?;
        Ok(vec![
            Node { op: Operation::Tpc(bound.launch(b, slots.pf_embed, &a_args)?), after: vec![] },
            Node { op: Operation::Tpc(bound.launch(b, slots.pf_embed, &b_args)?), after: vec![] },
        ])
    })?;

    let lead_a = session.prepare_tiled_windows_reusing(&r_a_d0, |b| {
        let (nodes, _) = build_pf_pre_only_stream(b, bound, slots, texts, layout, &tv_a_d0, 0)?;
        Ok(direct_trace::thin(nodes, skip))
    })?;

    let n_groups = N_LAYERS / 4;
    let mut groups = Vec::with_capacity(n_groups);
    let score_fn: Option<&dyn Fn(&Operation, u32) -> u32> = Some(&pf_pair_score);

    for g in 0..n_groups {
        check_stop()?;
        let l0 = 4 * g;
        let l1 = l0 + 1;
        let l2 = l0 + 2;
        let l3 = l0 + 3;

        let s0 = session
            .prepare_tiled_windows_reusing(&r_aswa_bd0, |b| {
                let sa = build_pf_swa_attn_stream(b, bound, rk, slots, texts, layout, &tv_a_swa, l0)?;
                let sb = if g == 0 {
                    build_pf_pre_only_stream(b, bound, slots, texts, layout, &tv_b_d0, 0)?
                } else {
                    build_pf_post_next_pre_stream(b, bound, rk, slots, texts, layout, steer, &tv_b_d0, l0 - 1, true, Some(l0), None)?
                };
                let merged = crate::engine::direct_list::merge_pair(b, [sa, sb], &r_aswa_bd0, score_fn)?;
                Ok(direct_trace::thin(merged, skip))
            })
            .map_err(|e| format!("pf_pair s0[{g}] prep: {e}"))?;

        let s1 = session
            .prepare_tiled_windows_reusing(&r_ad0_bswa, |b| {
                let sa = build_pf_post_next_pre_stream(b, bound, rk, slots, texts, layout, steer, &tv_a_d0, l0, false, Some(l1), None)?;
                let sb = build_pf_swa_attn_stream(b, bound, rk, slots, texts, layout, &tv_b_swa, l0)?;
                let merged = crate::engine::direct_list::merge_pair(b, [sa, sb], &r_ad0_bswa, score_fn)?;
                Ok(direct_trace::thin(merged, skip))
            })
            .map_err(|e| format!("pf_pair s1[{g}] prep: {e}"))?;

        let s2 = session
            .prepare_tiled_windows_reusing(&r_aswa_bd0, |b| {
                let sa = build_pf_swa_attn_stream(b, bound, rk, slots, texts, layout, &tv_a_swa, l1)?;
                let sb = build_pf_post_next_pre_stream(b, bound, rk, slots, texts, layout, steer, &tv_b_d0, l0, false, Some(l1), None)?;
                let merged = crate::engine::direct_list::merge_pair(b, [sa, sb], &r_aswa_bd0, score_fn)?;
                Ok(direct_trace::thin(merged, skip))
            })
            .map_err(|e| format!("pf_pair s2[{g}] prep: {e}"))?;

        let s3 = session
            .prepare_tiled_windows_reusing(&r_ad0_bswa, |b| {
                let sa = build_pf_post_next_pre_stream(b, bound, rk, slots, texts, layout, steer, &tv_a_d0, l1, false, Some(l2), None)?;
                let sb = build_pf_swa_attn_stream(b, bound, rk, slots, texts, layout, &tv_b_swa, l1)?;
                let merged = crate::engine::direct_list::merge_pair(b, [sa, sb], &r_ad0_bswa, score_fn)?;
                Ok(direct_trace::thin(merged, skip))
            })
            .map_err(|e| format!("pf_pair s3[{g}] prep: {e}"))?;

        let s4 = session
            .prepare_tiled_windows_reusing(&r_aswa_bd0, |b| {
                let sa = build_pf_swa_attn_stream(b, bound, rk, slots, texts, layout, &tv_a_swa, l2)?;
                let sb = build_pf_post_next_pre_stream(b, bound, rk, slots, texts, layout, steer, &tv_b_d0, l1, false, Some(l2), None)?;
                let merged = crate::engine::direct_list::merge_pair(b, [sa, sb], &r_aswa_bd0, score_fn)?;
                Ok(direct_trace::thin(merged, skip))
            })
            .map_err(|e| format!("pf_pair s4[{g}] prep: {e}"))?;

        let s5 = session
            .prepare_tiled_windows_reusing(&r_ad0_bswa, |b| {
                let sa = build_pf_post_next_pre_stream(b, bound, rk, slots, texts, layout, steer, &tv_a_d0, l2, false, Some(l3), Some(l3))?;
                let sb = build_pf_swa_attn_stream(b, bound, rk, slots, texts, layout, &tv_b_swa, l2)?;
                let merged = crate::engine::direct_list::merge_pair(b, [sa, sb], &r_ad0_bswa, score_fn)?;
                Ok(direct_trace::thin(merged, skip))
            })
            .map_err(|e| format!("pf_pair s5[{g}] prep: {e}"))?;

        let next_g_l0 = (g + 1 < n_groups).then_some(l3 + 1);
        let s6 = session
            .prepare_tiled_windows_reusing(&r_ad0_bd1, |b| {
                let sa = build_pf_post_next_pre_stream(b, bound, rk, slots, texts, layout, steer, &tv_a_d0, l3, true, next_g_l0, None)?;
                let sb = build_pf_post_next_pre_stream(b, bound, rk, slots, texts, layout, steer, &tv_b_d1, l2, false, Some(l3), Some(l3))?;
                let merged = crate::engine::direct_list::merge_pair(b, [sa, sb], &r_ad0_bd1, score_fn)?;
                Ok(direct_trace::thin(merged, skip))
            })
            .map_err(|e| format!("pf_pair s6[{g}] prep: {e}"))?;

        groups.push([s0, s1, s2, s3, s4, s5, s6]);
    }

    let tail_b = session.prepare_tiled_windows_reusing(&r_b_d0, |b| {
        let (nodes, _) = build_pf_post_next_pre_stream(b, bound, rk, slots, texts, layout, steer, &tv_b_d0, N_LAYERS - 1, true, None, None)?;
        Ok(direct_trace::thin(nodes, skip))
    })?;

    Ok(PrefillPairDags {
        embed_pair,
        lead_a,
        groups,
        tail_b,
    })
}

/// One 44.5 MiB SRAM pool aliased across disjoint program classes, and `layout`'s prefill dense
/// A-operands and attention slots repointed into it:
/// - single-tile prefill dense A-operands (pf_group_pre / pf_post): BF16 44.5 MiB, FP8 22.25 MiB + 20 MiB SWA;
/// - paired prefill SWA attention (disjoint PrefillPairDags, BF16 & FP8): 40 MiB [0..40M) (20 MiB per tile);
/// - prefill full attention (disjoint pf_pages DAGs, BF16 & FP8): 32 MiB [0..32M) scores/probs;
/// - decode attention (all decode DAGs, disjoint from prefill): 22.25 MiB [0..22.25M) scores/probs/partials/stats.
/// Every class runs alone, so a batched layout's decode slots may alias the pool's start as well.
pub(super) fn place_sram(session: &mut DagSession, layout: &mut ModelLayout) -> Result<ResidentBuffer> {
    let (sz_nrm, sz_act, sz_ao) = match &layout.fp8 {
        Some(f) => (f.prefill.nrm_a.bytes(), f.prefill.act.bytes(), f.prefill.ao.bytes()),
        None => (
            layout.prefill.nrm_a.bytes(),
            layout.prefill.mlp_act.bytes(),
            layout.prefill.ao_flat.bytes(),
        ),
    };
    let dense_sram = sz_nrm * 2 + sz_act + sz_ao * 3;
    let total_sram = (44 * (1u64 << 20) + 512 * (1u64 << 10)).max(dense_sram);
    let sram = session.alloc_sram_aligned(total_sram, 128)?;
    let mut off = 0u64;
    let mut take = |len: u64| -> Result<Span> {
        let sp = sram.span().subspan(off, len)?;
        off += len;
        Ok(sp)
    };
    if let Some(f) = layout.fp8.as_mut() {
        f.prefill.nrm_a = take(sz_nrm)?;
        f.prefill.nrm_b = take(sz_nrm)?;
        f.prefill.act = take(sz_act)?;
        f.pf_ao_swa = [take(sz_ao)?, take(sz_ao)?, take(sz_ao)?];
        f.prefill.ao = f.pf_ao_swa[0];
        // FP8 leaves [22.25..44.5 MiB) free during pf_group_pre -> put SWA scores/probs in SRAM!
        let swa_sz = PagesScratch::PF_SWA_SLOT_BYTES;
        layout.pages.pf_swa_scores = [take(swa_sz)?, take(swa_sz)?];
        layout.pages.pf_swa_probs = [take(swa_sz)?, take(swa_sz)?];
    } else {
        layout.prefill.nrm_a = take(sz_nrm)?;
        layout.prefill.nrm_b = take(sz_nrm)?;
        layout.prefill.mlp_act = take(sz_act)?;
        layout.prefill.ao_flat_swa[0] = take(sz_ao)?;
        layout.prefill.ao_flat_swa[1] = take(sz_ao)?;
        layout.prefill.ao_flat_swa[2] = take(sz_ao)?;
        layout.prefill.ao_flat = layout.prefill.ao_flat_swa[0];
    }
    // Alias [0..32 MiB) for disjoint prefill full-attention page DAGs (both BF16 & FP8).
    let mut pf_off = 0u64;
    let mut take_pf = |len: u64| -> Result<Span> {
        let sp = sram.span().subspan(pf_off, len)?;
        pf_off += len;
        Ok(sp)
    };
    let pf_sz = PagesScratch::PF_SLOT_BYTES;
    layout.pages.pf_scores = [take_pf(pf_sz)?, take_pf(pf_sz)?];
    layout.pages.pf_probs = [take_pf(pf_sz)?, take_pf(pf_sz)?];

    // Alias [0..22.25 MiB) for decode attention (scores, probs, 4-chunk partials/stats, 3-layer SWA partials/stats).
    let mut dec_off = 0u64;
    let mut take_dec = |len: u64| -> Result<Span> {
        let sp = sram.span().subspan(dec_off, len)?;
        dec_off += len;
        Ok(sp)
    };
    let ds = PagesScratch::DECODE_SLOT_BYTES;
    let dp = layout.pages.decode_ao_part[0].bytes();
    let dst = layout.pages.decode_stats[0].bytes();
    let swp = layout.pages.decode_swa_part[0].bytes();
    let sws = layout.pages.decode_swa_stats[0].bytes();
    layout.pages.decode_scores = [take_dec(ds)?, take_dec(ds)?];
    layout.pages.decode_probs = [take_dec(ds)?, take_dec(ds)?];
    layout.pages.decode_ao_part = [take_dec(dp)?, take_dec(dp)?, take_dec(dp)?, take_dec(dp)?];
    layout.pages.decode_stats = [take_dec(dst)?, take_dec(dst)?, take_dec(dst)?, take_dec(dst)?];
    layout.pages.decode_swa_part = [take_dec(swp)?, take_dec(swp)?, take_dec(swp)?];
    layout.pages.decode_swa_stats = [take_dec(sws)?, take_dec(sws)?, take_dec(sws)?];
    Ok(sram)
}

/// Zero all K/V cache spans once at startup using an 8 MiB zero tile in SRAM via stock eDMA
/// so masked future positions in any page never hold stale NaN/Inf patterns (`0.0 * NaN`).
fn zero_kv_cache(session: &mut DagSession, sram: ResidentBuffer, layout: &ModelLayout) -> Result<()> {
    zero_spans(session, sram, layout.layers.iter().flat_map(|ls| [ls.k_cache, ls.v_cache]))
}

fn append_pf_page_programs<'a>(
    pfd: &'a PrefillDags,
    g: usize,
    end: u32,
    v: &mut Vec<(&'static str, &'a PreparedDag)>,
) {
    let p0 = MG_GRID.group_pages(end, 0);
    v.push(("pages", &pfd.pf_chunk0[g][p0 - 1]));
    let inplace = 1 + pfd.pf_full_chunk[g].len();
    let total_chunks = 1 + pfd.pf_edma_stage[g].len();
    for c in 1..total_chunks {
        let pages = MG_GRID.group_pages(end, c);
        if pages == 0 {
            break;
        }
        if c < inplace && pages == PF_PAGES {
            v.push(("pages", &pfd.pf_full_chunk[g][c - 1]));
        } else {
            v.push(("stage", &pfd.pf_edma_stage[g][c - 1]));
            v.push(("pages", &pfd.pf_pages_staged[pages - 1]));
        }
    }
}

/// The programs of one 512-row prefill tile at `base`, in order, with a short kind name.
fn pf_programs<'a>(pfd: &'a PrefillDags, base: u32) -> Vec<(&'static str, &'a PreparedDag)> {
    let mut v = vec![("embed", &pfd.embed_dag)];
    let end = base + PREFILL_ROWS;
    for g in 0..pfd.pf_group_pre.len() {
        v.push(("pre", &pfd.pf_group_pre[g]));
        append_pf_page_programs(pfd, g, end, &mut v);
        v.push(("post", &pfd.pf_post[g]));
    }
    v
}

/// The programs of two consecutive 512-row prefill tiles (`base` and `base + 512`).
fn pf_pair_programs<'a>(
    pfd: &'a PrefillDags,
    pair: &'a PrefillPairDags,
    base: u32,
) -> Vec<(&'static str, &'a PreparedDag)> {
    let end_a = base + PREFILL_ROWS;
    let end_b = base + 2 * PREFILL_ROWS;
    let mut v = Vec::with_capacity(140);
    v.push(("embed", &pair.embed_pair));
    v.push(("lead", &pair.lead_a));
    for (g, grp) in pair.groups.iter().enumerate() {
        v.push(("swa_dense", &grp[0]));
        v.push(("swa_dense", &grp[1]));
        v.push(("swa_dense", &grp[2]));
        v.push(("swa_dense", &grp[3]));
        v.push(("swa_dense", &grp[4]));
        v.push(("swa_dense", &grp[5]));
        append_pf_page_programs(pfd, g, end_a, &mut v);
        v.push(("dense_dense", &grp[6]));
        append_pf_page_programs(pfd, g, end_b, &mut v);
    }
    v.push(("tail", &pair.tail_b));
    v
}

/// Puts `embeds` in the place of rows of the tile at `at`, which has `most`: `(row, values)`, in order.
/// Rows that follow each other go up in one piece.
// TODO(rusty-bends-overhaul): every row lands at its own place in the tile, and none outside it.
fn upload_rows(session: &mut DagSession, hbm: ResidentBuffer, at: u64, most: u32, embeds: &[(u32, &[u16])]) -> Result<()> {
    for (first, bytes) in row_pieces(most, embeds)? {
        session.upload_range(hbm, at + u64::from(first) * u64::from(HIDDEN) * 2, &bytes)?;
    }
    Ok(())
}

/// The pieces of [`upload_rows`]: the first row of each and its bytes.
fn row_pieces(most: u32, embeds: &[(u32, &[u16])]) -> Result<Vec<(u32, Vec<u8>)>> {
    if embeds.iter().any(|&(row, values)| row >= most || values.len() != HIDDEN as usize) {
        return Err("vision embedding rows do not match the tile".into());
    }
    let piece = |run: &[(u32, &[u16])]| {
        let mut bytes = Vec::with_capacity(run.len() * HIDDEN as usize * 2);
        run.iter().for_each(|(_, values)| bytes.extend_from_slice(crate::logit_row::as_bytes(values)));
        (run[0].0, bytes)
    };
    Ok(embeds.chunk_by(|a, b| a.0 + 1 == b.0).map(piece).collect())
}

/// One 512-row prompt tile at `base` on `layout`'s caches: the single-lane prefill programs,
/// which a batched layout also runs for its lanes (one lane's caches at a time).
pub(super) fn run_prefill_tile(
    session: &mut DagSession,
    hbm: ResidentBuffer,
    layout: &ModelLayout,
    dags: &PrefillDags,
    tokens: &[u32; PREFILL_ROWS as usize],
    base: u32,
    embeds: &[(u32, &[u16])],
) -> Result<()> {
    let pf = &layout.prefill;
    let mut ids = [0u8; PREFILL_ROWS as usize * 4];
    for (i, &t) in tokens.iter().enumerate() {
        ids[i * 4..(i + 1) * 4].copy_from_slice(&(t as i32).to_le_bytes());
    }
    session.upload_range(hbm, layout.offset(pf.tok_ids), &ids)?;
    // Every prompt kernel takes the tile's first position and its own offset in the tile.
    session.upload_range(hbm, layout.offset(pf.cursors[0]), &(base as i32).to_le_bytes())?;
    if !embeds.is_empty() {
        session.run_sequence(&[&dags.embed_dag])?;
        upload_rows(session, hbm, layout.offset(pf.res_a), PREFILL_ROWS, embeds)?;
    }
    let skip = usize::from(!embeds.is_empty());
    let programs: Vec<&PreparedDag> = pf_programs(dags, base)
        .into_iter()
        .skip(skip)
        .map(|(_, dag)| dag)
        .collect();
    if !programs.is_empty() {
        session.run_sequence_streamed(&programs)?;
    }
    Ok(())
}

pub(super) struct DraftDags {
    pub(super) ctx_whole: PreparedDag,
    pub(super) pf_ctx_whole: PreparedDag,
    pub(super) pf_ctx_whole_b: PreparedDag,
    pub(super) draft_whole: PreparedDag,
}

pub(super) struct ResidentModel {
    pub(super) session: DagSession,
    pub(super) hbm: ResidentBuffer,
    pub(super) layout: ModelLayout,
    pub(super) t1_plan: DecodePlan,
    pub(super) readout_dag: PreparedDag,
    pub(super) block_plan: Option<DecodePlan>,
    pub(super) calib_dags: Option<CalibDags>,
    pub(super) prefill_dags: PrefillDags,
    pub(super) prefill_pair_dags: Option<PrefillPairDags>,
    pub(super) draft_dags: Option<DraftDags>,
    /// The shared readers of this owner's steps, when the load asked for any.
    taps: Option<Taps>,
    /// Optional activation steering runtime (`--steer`).
    steer: Option<SteerRuntime>,
}

/// How a load opens its session for the shared taps.
pub(super) struct Tapping<'a> {
    /// What the readers take. Needs `profile`.
    pub(super) plan: Option<DirectPlan>,
    /// A staged NIC profile on the stock compute firmware.
    pub(super) profile: Option<&'a Path>,
    pub(super) lease: Option<&'a Lease>,
}

impl Tapping<'_> {
    pub(super) fn none() -> Self {
        Tapping {
            plan: None,
            profile: None,
            lease: None,
        }
    }
}

pub(super) struct EmbedRows {
    pub(super) positions: Vec<u32>,
    pub(super) rows: Vec<u16>,
    /// Which image each run of rows shows.
    pub(super) images: Vec<crate::engine::qwen3::prefix_cache::ImageId>,
}

impl EmbedRows {
    pub(super) fn at(&self, pos: u32) -> Option<&[u16]> {
        let i = self.positions.binary_search(&pos).ok()?;
        let h = HIDDEN as usize;
        Some(&self.rows[i * h..(i + 1) * h])
    }

    pub(super) fn has_any_in(&self, start: u32, end: u32) -> bool {
        let idx = self.positions.partition_point(|&p| p < start);
        self.positions.get(idx).is_some_and(|&p| p < end)
    }
}

impl ResidentModel {
    pub(super) fn open_and_load(
        model_dir: &Path,
        kernels_dir: &Path,
        h6_path: &Path,
        spec: &ModelSpec,
        live: &crate::live_report::LiveReporter,
    ) -> Result<Self> {
        Self::open_and_load_inner(
            model_dir,
            kernels_dir,
            h6_path,
            spec,
            MAX_CTX,
            false,
            Drafter::Absent,
            false,
            true,
            super::spec::DraftLogitScale::default(),
            None,
            None,
            Tapping::none(),
            0,
            live,
        )
    }

    /// `with_block`: prepare the 16-row block verifier (its scratch is part of
    /// every layout). `drafter`: the DFlash2 drafter to lay out and prepare, if any.
    /// `for_calibrate`: also prepare per-layer block DAGs for FP8 calibration.
    /// `beside`: HBM bytes the caller allocates from the session after the load.
    // TODO(rusty-bends-overhaul): prove a drafter is never prepared without the block
    // verifier, and that the block programs touch no drafter span.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn open_and_load_mode(
        model_dir: &Path,
        kernels_dir: &Path,
        h6_path: &Path,
        spec: &ModelSpec,
        max_ctx: u32,
        with_block: bool,
        drafter: Drafter,
        for_calibrate: bool,
        draft_scale: super::spec::DraftLogitScale,
        fp8_files: Option<&Fp8Files>,
        steer: Option<&SteerPlan>,
        tapping: Tapping<'_>,
        beside: u64,
        live: &crate::live_report::LiveReporter,
    ) -> Result<Self> {
        Self::open_and_load_inner(
            model_dir,
            kernels_dir,
            h6_path,
            spec,
            max_ctx,
            with_block,
            drafter,
            for_calibrate,
            false,
            draft_scale,
            fp8_files,
            steer,
            tapping,
            beside,
            live,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_and_load_inner(
        model_dir: &Path,
        kernels_dir: &Path,
        h6_path: &Path,
        spec: &ModelSpec,
        max_ctx: u32,
        with_block: bool,
        drafter: Drafter,
        for_calibrate: bool,
        retain_for_verify: bool,
        draft_scale: super::spec::DraftLogitScale,
        fp8_files: Option<&Fp8Files>,
        steer: Option<&SteerPlan>,
        tapping: Tapping<'_>,
        beside: u64,
        live: &crate::live_report::LiveReporter,
    ) -> Result<Self> {
        let with_draft = drafter.present();
        if with_draft && !with_block {
            return Err("the DFlash2 drafter needs the block verifier".into());
        }
        if tapping.plan.is_some() && tapping.profile.is_none() {
            return Err("Direct taps need a staged NIC profile".into());
        }
        let fp8 = fp8_files.is_some();
        let h6_bytes = load_h6(h6_path)?;
        let coeffs = Coefficients::verify(H6_VERSION, &h6_bytes)?;

        let mut texts = Texts::new();
        let mut slots = Slots::load_all(&mut texts, kernels_dir, super::layout::values8(fp8))?;
        let row_texts = RowPageTexts::load(kernels_dir)?;
        let select_texts = if with_draft {
            Some(SelectTexts::load(kernels_dir)?)
        } else {
            None
        };
        if fp8 || drafter.fp8() {
            slots.fp8 = Some(super::catalog::Fp8Slots::load_all(&mut texts, kernels_dir)?);
        }
        let steer_text = match steer {
            Some(_) => Some(SteerText::load(kernels_dir)?),
            None => None,
        };

        // TODO(rusty-bends-overhaul): the arena is the tapped layout plus the
        // readers' workspace, and the layout is allocated first, in one piece.
        let retain = tapping
            .plan
            .as_ref()
            .map(super::taps::retain)
            .or_else(|| retain_for_verify.then_some(super::layout::Retain { query: None }));
        let steer_layer = steer.map(|s| s.layer);
        let req_hbm = ModelLayout::required_hbm_bytes_for_ctx_steer(drafter, fp8, retain, max_ctx, steer_layer);
        let tap_bytes = super::taps::workspace_bytes(tapping.plan.as_ref())?;
        let config = crate::engine::direct_owner::stock_config(req_hbm + tap_bytes + beside)?;
        let arcs = VerifiedArcs::default();
        let mut session = match (tapping.profile, tapping.lease) {
            (Some(root), Some(lease)) => {
                stock::open(root, config.hbm_bytes, &[stock::whole_arena()?], lease, &arcs)?
            }
            (Some(_), None) => return Err("a Direct NIC profile needs the owner's lease".into()),
            (None, _) => DagSession::open_stock_sram(config)?,
        };
        if std::thread::available_parallelism().map_or(false, |n| n.get() >= 3) {
            let _ = session.set_completion_spin_limit(std::time::Duration::from_millis(10));
        }
        crate::engine::direct_trace::configure_sob_audit(&mut session)?;
        session.install_h6(&coeffs)?;
        if std::env::var_os("GAUDIUM_PAGES_BENCH").is_some() {
            // Scratch-only timing of attention building blocks: no weights are loaded.
            let run = crate::engine::direct_pages::bench::run(&mut session, kernels_dir);
            session.close()?;
            run?;
            return Err("GAUDIUM_PAGES_BENCH finished: no model was loaded".into());
        }

        let hbm = session.alloc_hbm_aligned(req_hbm, 4096)?;
        let mut layout =
            ModelLayout::build_for_ctx_steer(hbm.address(), hbm.bytes(), drafter, fp8, retain, max_ctx, steer_layer)?;
        // Save Tile A's HBM dense A-operands before repointing single-tile prefill into SRAM, so
        // two-tile paired prefill can give both tiles 20 MiB + 20 MiB = 40 MiB of SWA SRAM.
        let pf_a_hbm = layout.prefill;
        let fp8_a_hbm = layout.fp8.map(|f| f.prefill);
        // The shared SRAM pool (see `place_sram`).
        let sram = place_sram(&mut session, &mut layout)?;

        check_stop()?;
        // Zero K/V caches once via SRAM eDMA so unwritten trailing slots never hold NaN/Inf.
        zero_kv_cache(&mut session, sram, &layout)?;

        texts.pack_windows(&[])?;
        let bound = texts.stage_packed(&mut session)?;
        let row_kernels = row_texts.stage(&mut session)?.with_fp8_values(layout.values8);
        let select_kernels = match select_texts.as_ref() {
            Some(st) => Some(st.stage(&mut session)?),
            None => None,
        };
        let steer_kernel = match steer_text.as_ref() {
            Some(st) => Some(st.stage(&mut session)?),
            None => None,
        };
        let steer_rt = match (steer, layout.steer) {
            (Some(plan), Some(st)) => Some(SteerRuntime::new(&mut session, hbm, plan.clone(), st.spans)?),
            _ => None,
        };
        let steer_bind = steer_kernel
            .as_ref()
            .zip(layout.steer.as_ref())
            .map(|(k, st)| (k, st.layer, &st.spans));

        live.set_phase("loading", "preparing Direct-SCAL programs");
        let readout_dag = session
            .prepare_tiled_mixed_pipeline(|b| build_readout_nodes(b, &bound, slots, &texts, &layout))?;
        let t1_plan = prepare_decode_plan(&mut session, &bound, &row_kernels, slots, &texts, &layout, steer_bind, false)?;
        let fp_t1 = session.command_footprint();
        eprintln!(
            "[mg-direct] T=1 fused DAGs ready (kv_chunks={}, cmd_pages={}, free_pages={}, kernels={}, packed_windows={})",
            layout.kv_chunks,
            fp_t1.command_pages,
            session.free_command_pages(),
            fp_t1.kernel_windows,
            texts.packed_window_count()
        );
        let block_plan = if with_block {
            Some(prepare_decode_plan(&mut session, &bound, &row_kernels, slots, &texts, &layout, steer_bind, true)?)
        } else {
            None
        };
        let calib_dags = if for_calibrate {
            Some(prepare_calib_dags(&mut session, &bound, &row_kernels, slots, &texts, &layout)?)
        } else {
            None
        };
        let fp_blk = session.command_footprint();
        eprintln!(
            "[mg-direct] block fused DAGs ready (present={}, cmd_pages={}, free_pages={})",
            block_plan.is_some(),
            fp_blk.command_pages,
            session.free_command_pages()
        );
        let prefill_dags = prepare_prefill_dags_with(&mut session, &bound, &row_kernels, slots, &texts, &layout, steer_bind)?;
        let fp_pf = session.command_footprint();
        eprintln!(
            "[mg-direct] prefill-512 DAGs ready (cmd_pages={}, free_pages={})",
            fp_pf.command_pages,
            session.free_command_pages()
        );
        let prefill_pair_dags = if pf_pair_enabled() {
            let pp = prepare_prefill_pair_dags(
                &mut session,
                &bound,
                &row_kernels,
                slots,
                &texts,
                &layout,
                steer_bind,
                sram.span(),
                pf_a_hbm,
                fp8_a_hbm,
            )?;
            let fp_pp = session.command_footprint();
            eprintln!(
                "[mg-direct] prefill-512 paired DAGs ready (cmd_pages={}, free_pages={})",
                fp_pp.command_pages,
                session.free_command_pages()
            );
            Some(pp)
        } else {
            None
        };
        // The readers are authenticated and configured before a weight is
        // uploaded, so a refused tap costs no load.
        let taps = match tapping.plan {
            Some(plan) => {
                if let Some(lease) = tapping.lease {
                    lease.before_program()?;
                }
                Some(super::taps::bind(plan, &layout, hbm, &mut session, &arcs, with_block, model_dir)?)
            }
            None => None,
        };
        eprintln!("[mg-direct] uploading weights...");
        live.set_phase("loading", "uploading Muse Glimmer weights");

        // A timing run with an engine class left out computes nothing: it needs no weights.
        let timing_only = direct_trace::skip()?.is_some();
        let store = SafetensorsStore::open(model_dir)?;
        let t_up = std::time::Instant::now();
        let draft_lm_kb = if !timing_only {
            upload_all_weights(Card { session: &mut session, buffers: &[hbm], lease: tapping.lease, live }, &layout, &store, spec, fp8_files)?
        } else if drafter.fp8() {
            Some(6)
        } else {
            None
        };
        if fp8 {
            eprintln!(
                "[mg-direct] FP8 dense weights quantised and uploaded in {:.1} s",
                t_up.elapsed().as_secs_f64()
            );
        }
        eprintln!("[mg-direct] weights uploaded");

        let draft_dags = if with_draft {
            let sk = select_kernels.as_ref().ok_or("missing on-card selector kernels")?;
            Some(super::spec::prepare_draft_dags(
                &mut session,
                &bound,
                sk,
                slots,
                &texts,
                &layout,
                draft_scale,
                draft_lm_kb,
            )?)
        } else {
            None
        };
        let fp_all = session.command_footprint();
        eprintln!(
            "[mg-direct] all DAGs ready (cmd_pages={}, kernels={}, free_pages={})",
            fp_all.command_pages,
            fp_all.kernel_windows,
            session.free_command_pages()
        );

        let mut model = Self {
            session,
            hbm,
            layout,
            t1_plan,
            readout_dag,
            block_plan,
            calib_dags,
            prefill_dags,
            prefill_pair_dags,
            draft_dags,
            taps,
            steer: steer_rt,
        };
        if let Some(v) = std::env::var_os("GAUDIUM_MG_PF_PROF") {
            let bases = crate::engine::direct_trace::bases(&v.to_string_lossy());
            model.profile_prefill(&bases)?;
        }
        if timing_only {
            model.close()?;
            return Err("GAUDIUM_DIRECT_SKIP timing run finished: no weights were loaded".into());
        }
        Ok(model)
    }

    /// A request starts: `tap` receives its readouts, if it asked for any.
    pub(super) fn tap_begin(&mut self, tap: Option<InsightTap>, prompt: usize) -> Result<()> {
        if let Some(taps) = &mut self.taps {
            taps.begin(0, tap, 0)?;
            taps.run(prompt);
        }
        Ok(())
    }

    /// The prompt is in the cache and its first reply token is chosen.
    pub(super) fn tap_prefilled(&mut self, prompt: usize) {
        if let Some(taps) = &mut self.taps {
            taps.prefilled(prompt, 0);
        }
    }

    /// The step hook: the `width`-row program at `pos` has drained and its
    /// first `rows` rows are final. Call before the next program. The rows
    /// are copied to the readers here; their readouts are published while
    /// the next decode program runs ([`Self::run_beside`]) or when the
    /// request ends.
    pub(super) fn tap_step(&mut self, pos: u32, width: u32, rows: usize) -> Result<()> {
        if let Some(taps) = &mut self.taps {
            let step = Step {
                lane: 0,
                pos: pos as usize,
                width,
                committed: rows,
                odd: false,
            };
            taps.step(&mut self.session, step)?;
        }
        Ok(())
    }

    /// The request ended, however it ended.
    pub(super) fn tap_end(&mut self) -> Result<()> {
        match &mut self.taps {
            Some(taps) => Ok(taps.end()?),
            None => Ok(()),
        }
    }

    pub(super) fn steer_begin(&mut self, dose: f32, has_media: bool) -> Result<()> {
        if let Some(st) = &mut self.steer {
            st.begin_request(&mut self.session, 0, dose, has_media)?;
        }
        Ok(())
    }

    /// Update the live manual dose before the next drained launch. Returns `true` if the dose
    /// changed mid-reply (so prefix-cache state written during this request must not be reused).
    pub(super) fn steer_update(&mut self, dose: f32) -> Result<bool> {
        match &mut self.steer {
            Some(st) => Ok(st.update_dose(&mut self.session, 0, dose)?),
            None => Ok(false),
        }
    }

    pub(super) fn steer_is_dirty(&self) -> bool {
        self.steer.as_ref().is_some_and(|s| s.is_dirty(0))
    }

    /// When `GAUDIUM_STEER_VERIFY=1`, read back the unsteered input and steered output at the
    /// steering layer after a drained step and check every BF16 element against host arithmetic.
    pub(super) fn verify_steer_step(&mut self, rows: usize, block: bool) -> Result<()> {
        if !direct_steer::verify_enabled() {
            return Ok(());
        }
        let (Some(rt), Some(st)) = (&self.steer, self.layout.steer) else {
            return Ok(());
        };
        let (raw_span, out_span) = if block { (st.block_raw, st.block_out) } else { (st.t1_raw, st.t1_out) };
        let dose = rt.current_dose(0);
        let dir = rt.plan.steering.patch.layers[rt.plan.steering.patch.trigger].dir.direction.clone();
        let bytes = rows as u64 * u64::from(HIDDEN) * 2;
        let raw = self.session.download_range(self.hbm, self.layout.offset(raw_span), bytes)?;
        let out = self.session.download_range(self.hbm, self.layout.offset(out_span), bytes)?;
        let row_bytes = HIDDEN as usize * 2;
        let mut mismatches = 0usize;
        for r in 0..rows {
            let x_u16: Vec<u16> = raw[r * row_bytes..(r + 1) * row_bytes]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let got_u16: Vec<u16> = out[r * row_bytes..(r + 1) * row_bytes]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let expected = direct_steer::reference_bf16_row(&x_u16, &dir, dose);
            for (i, (&a, &b)) in expected.iter().zip(got_u16.iter()).enumerate() {
                if a != b {
                    if mismatches < 4 {
                        eprintln!(
                            "[mg-direct] STEER VERIFY MISMATCH layer={} row={r} col={i} dose={dose}: host=0x{a:04x} card=0x{b:04x}",
                            st.layer,
                        );
                    }
                    mismatches += 1;
                }
            }
        }
        if mismatches > 0 {
            return Err(format!("Muse Glimmer steering arithmetic mismatch: {mismatches} BF16 elements (dose={dose})").into());
        }
        eprintln!("[mg-direct] STEER VERIFY OK layer={} rows={rows} dose={dose:.4} (0 mismatches)", st.layer);
        Ok(())
    }

    /// Run a decode program. The previous step's readouts are published
    /// meanwhile: their readers work on copies, so the program may write the
    /// tapped planes. `what` names the submission in a marked step profile.
    fn run_beside(
        taps: Option<&mut Taps>,
        session: &mut DagSession,
        seq: &[&PreparedDag],
        what: &str,
    ) -> Result<()> {
        match taps {
            Some(taps) => taps.beside(|| direct_trace::run_marked(session, seq, true, what))??,
            None => direct_trace::run_marked(session, seq, true, what)?,
        }
        Ok(())
    }

    fn tap_rewrite(&self) {
        if let Some(taps) = &self.taps {
            taps.rewrite();
        }
    }

    pub(super) fn block_pass(
        &mut self,
        tokens: &[u32; ROWS as usize],
        base: u32,
        readout: bool,
    ) -> Result<()> {
        self.block_pass_embed(tokens, base, readout, &[])
    }

    pub(super) fn block_pass_embed(
        &mut self,
        tokens: &[u32; ROWS as usize],
        base: u32,
        readout: bool,
        embeds: &[(u32, &[u16])],
    ) -> Result<()> {
        let end = verifier_end(base, self.layout.max_kv_tokens())?;
        self.tap_rewrite();
        let sc = &self.layout.block;
        let mut ids = [0u8; ROWS as usize * 4];
        for (i, &t) in tokens.iter().enumerate() {
            ids[i * 4..(i + 1) * 4].copy_from_slice(&(t as i32).to_le_bytes());
        }
        self.session
            .upload_range(self.hbm, self.layout.offset(sc.tok_ids), &ids)?;
        self.session.upload_range(
            self.hbm,
            self.layout.offset(sc.cursor),
            &(base as i32).to_le_bytes(),
        )?;
        let plan = self
            .block_plan
            .as_ref()
            .ok_or("block DAGs not prepared (spec mode off)")?;
        if !embeds.is_empty() {
            self.session.run_sequence(&[&plan.embed])?;
            upload_rows(&mut self.session, self.hbm, self.layout.offset(sc.res_a), ROWS, embeds)?;
        }
        let mut seq = Vec::with_capacity(64);
        plan.append(end, embeds.is_empty(), readout, &self.prefill_dags.pf_edma_stage, &mut seq);
        Self::run_beside(self.taps.as_mut(), &mut self.session, &seq, "block pass")
    }

    /// FP8 calibration pass (BF16 weights): one 16-row block forward over `tokens` at `base`,
    /// layer by layer, folding the first `valid` rows of every layer's four MME A operands
    /// (attention input, gated attention output, MLP input, SwiGLU output) into `cal`.
    pub(super) fn block_pass_calibrate(
        &mut self,
        tokens: &[u32; ROWS as usize],
        base: u32,
        valid: usize,
        embeds: &[(u32, &[u16])],
        spec: &ModelSpec,
        cal: &Calibration,
    ) -> Result<()> {
        if self.layout.fp8.is_some() {
            return Err("FP8 calibration measures the BF16 weights".into());
        }
        let end = verifier_end(base, self.layout.max_kv_tokens())?;
        let sc = self.layout.block.clone();
        let mut ids = [0u8; ROWS as usize * 4];
        for (i, &t) in tokens.iter().enumerate() {
            ids[i * 4..(i + 1) * 4].copy_from_slice(&(t as i32).to_le_bytes());
        }
        self.session.upload_range(self.hbm, self.layout.offset(sc.tok_ids), &ids)?;
        self.session
            .upload_range(self.hbm, self.layout.offset(sc.cursor), &(base as i32).to_le_bytes())?;
        let plan = self.block_plan.as_ref().ok_or("block DAGs not prepared")?;
        self.session.run_sequence(&[&plan.embed])?;
        upload_rows(&mut self.session, self.hbm, self.layout.offset(sc.res_a), ROWS, embeds)?;
        let calib = self.calib_dags.as_ref().ok_or("calibration DAGs not prepared")?;
        let valid = valid.min(ROWS as usize);
        // The layer's GEMM inputs, in `LAYER_SITES` order.
        let sites = [sc.nrm_a, sc.ao_flat, sc.nrm_b, sc.mlp_act];
        for (l, layer) in calib.layers.iter().enumerate() {
            let mut seq = Vec::with_capacity(16);
            match layer {
                CalibLayer::Swa(dag) => seq.push(dag),
                CalibLayer::Full { group, pre, post } => {
                    seq.push(pre);
                    plan.append_full_layer(*group, end, &self.prefill_dags.pf_edma_stage, &mut seq);
                    seq.push(post);
                }
            }
            self.session.run_sequence(&seq)?;
            self.session.audit_sobs()?;
            let sites = site_widths(spec, l).into_iter().zip(sites).map(|((site, width), span)| {
                if span.bytes() != width * u64::from(ROWS) * 2 {
                    return Err(format!("calibration site {site} is not {width} features wide"));
                }
                Ok(Site { name: format!("L{l}_{site}"), width, span })
            });
            cal.fold(&mut self.session, self.hbm, &sites.collect::<std::result::Result<Vec<_>, _>>()?, valid)?;
        }
        Ok(())
    }

    pub(super) fn block_argmax(&mut self) -> Result<[u32; ROWS as usize]> {
        self.session.audit_sobs()?;
        let sc = &self.layout.block;
        let bytes = self.session.download_range(
            self.hbm,
            self.layout.offset(sc.argmax_out),
            (ROWS as usize * 4) as u64,
        )?;
        let mut out = [0u32; ROWS as usize];
        for r in 0..ROWS as usize {
            out[r] = i32::from_le_bytes([
                bytes[r * 4],
                bytes[r * 4 + 1],
                bytes[r * 4 + 2],
                bytes[r * 4 + 3],
            ]) as u32;
        }
        Ok(out)
    }

    pub(super) fn has_prefill_pair(&self) -> bool {
        self.prefill_pair_dags.is_some()
    }

    /// Two consecutive 512-row prompt tiles (`base` and `base + 512`), overlapped on MME/TPC.
    pub(super) fn prefill_pair_512(
        &mut self,
        tokens_a: &[u32; PREFILL_ROWS as usize],
        tokens_b: &[u32; PREFILL_ROWS as usize],
        base: u32,
    ) -> Result<()> {
        let mut taps = self.taps.take();
        let ran = self.prefill_pair_beside(taps.as_mut(), tokens_a, tokens_b, base);
        self.taps = taps;
        ran
    }

    fn prefill_pair_beside(
        &mut self,
        taps: Option<&mut Taps>,
        tokens_a: &[u32; PREFILL_ROWS as usize],
        tokens_b: &[u32; PREFILL_ROWS as usize],
        base: u32,
    ) -> Result<()> {
        let reader = match taps {
            Some(t) => t.previous(&mut self.session, 0, u64::from(base))?,
            None => None,
        };
        let Some(read) = reader else {
            return self.prefill_pair_tiles(tokens_a, tokens_b, base);
        };
        std::thread::scope(|scope| {
            let read = scope.spawn(read);
            let ran = self.prefill_pair_tiles(tokens_a, tokens_b, base);
            let read = read
                .join()
                .unwrap_or_else(|_| Err("the tap key reader panicked".into()));
            ran.and_then(|()| Ok(read?))
        })
    }

    fn prefill_pair_tiles(
        &mut self,
        tokens_a: &[u32; PREFILL_ROWS as usize],
        tokens_b: &[u32; PREFILL_ROWS as usize],
        base: u32,
    ) -> Result<()> {
        let pair = self
            .prefill_pair_dags
            .as_ref()
            .ok_or("paired prefill DAGs not prepared")?;
        let pf_a = &self.layout.prefill;
        let pf_b = &self.layout.prefill_b;
        let mut ids_a = [0u8; PREFILL_ROWS as usize * 4];
        let mut ids_b = [0u8; PREFILL_ROWS as usize * 4];
        for (i, (&ta, &tb)) in tokens_a.iter().zip(tokens_b).enumerate() {
            ids_a[i * 4..(i + 1) * 4].copy_from_slice(&(ta as i32).to_le_bytes());
            ids_b[i * 4..(i + 1) * 4].copy_from_slice(&(tb as i32).to_le_bytes());
        }
        self.session
            .upload_range(self.hbm, self.layout.offset(pf_a.tok_ids), &ids_a)?;
        self.session
            .upload_range(self.hbm, self.layout.offset(pf_b.tok_ids), &ids_b)?;
        self.session.upload_range(
            self.hbm,
            self.layout.offset(pf_a.cursors[0]),
            &(base as i32).to_le_bytes(),
        )?;
        self.session.upload_range(
            self.hbm,
            self.layout.offset(pf_b.cursors[0]),
            &((base + PREFILL_ROWS) as i32).to_le_bytes(),
        )?;
        let dags: Vec<&PreparedDag> = pf_pair_programs(&self.prefill_dags, pair, base)
            .into_iter()
            .map(|(_, dag)| dag)
            .collect();
        self.session.run_sequence_streamed(&dags)?;
        Ok(())
    }

    /// One prompt tile at `base`. The rows below `base` are final, so the
    /// taps' reader summarises their completed key chunks while this tile
    /// writes the disjoint suffix.
    pub(super) fn prefill_chunk_256(
        &mut self,
        tokens: &[u32; PREFILL_ROWS as usize],
        base: u32,
        embeds: &[(u32, &[u16])],
    ) -> Result<()> {
        let mut taps = self.taps.take();
        let ran = self.prefill_beside(taps.as_mut(), tokens, base, embeds);
        self.taps = taps;
        ran
    }

    fn prefill_beside(
        &mut self,
        taps: Option<&mut Taps>,
        tokens: &[u32; PREFILL_ROWS as usize],
        base: u32,
        embeds: &[(u32, &[u16])],
    ) -> Result<()> {
        let reader = match taps {
            Some(t) => t.previous(&mut self.session, 0, u64::from(base))?,
            None => None,
        };
        let Some(read) = reader else {
            return self.prefill_tile(tokens, base, embeds);
        };
        std::thread::scope(|scope| {
            let read = scope.spawn(read);
            let ran = self.prefill_tile(tokens, base, embeds);
            let read = read
                .join()
                .unwrap_or_else(|_| Err("the tap key reader panicked".into()));
            ran.and_then(|()| Ok(read?))
        })
    }

    fn prefill_tile(
        &mut self,
        tokens: &[u32; PREFILL_ROWS as usize],
        base: u32,
        embeds: &[(u32, &[u16])],
    ) -> Result<()> {
        run_prefill_tile(&mut self.session, self.hbm, &self.layout, &self.prefill_dags, tokens, base, embeds)
    }

    /// Time breakdown of single prefill tiles at the given bases (`GAUDIUM_MG_PF_PROF`).
    /// Runs before any request: every tile executes on whatever the caches hold, which does
    /// not change the timing, and a prompt overwrites the rows it leaves behind.
    pub(super) fn profile_prefill(&mut self, bases: &[u32]) -> Result<()> {
        use crate::engine::direct_trace::{capture, Split};
        use std::collections::BTreeMap;
        let tokens = [1u32; PREFILL_ROWS as usize];
        let max_kv = self.layout.max_kv_tokens();
        for &base in bases {
            if !base.is_multiple_of(PREFILL_ROWS) || base > max_kv - PREFILL_ROWS {
                return Err(format!("prefill profile base {base} is not a tile start").into());
            }
            let mut wall = Vec::new();
            for _ in 0..5 {
                let t = std::time::Instant::now();
                self.prefill_chunk_256(&tokens, base, &[])?;
                wall.push(t.elapsed().as_secs_f64() * 1e3);
            }
            wall.sort_by(f64::total_cmp);
            let programs = pf_programs(&self.prefill_dags, base);
            // Device start and end of every program and the gaps between them (50 MHz ticks),
            // with the host's own time around each: [count, span, gap to the one before, host].
            let mut host: BTreeMap<&str, (u32, f64, f64, f64)> = BTreeMap::new();
            let dags: Vec<&PreparedDag> = programs.iter().map(|p| p.1).collect();
            match self.session.run_sequence_traced(&dags) {
                Ok(seq) => {
                    for (&(kind, _), run) in programs.iter().zip(&seq.runs) {
                        let e = host.entry(kind).or_default();
                        let h = &run.host;
                        let spent = h.validation + h.mme_setup + h.mme_apply + h.mme_reset + h.encoding + h.submission
                            + h.counters + h.clear_readback + h.mme_check + h.mme_readback;
                        e.0 += 1;
                        if let Some(m) = run.device {
                            e.1 += m.span_ticks as f64 / 50.0;
                            e.2 += m.gap_ticks.unwrap_or(0) as f64 / 50.0;
                        }
                        e.3 += spent.as_secs_f64() * 1e6;
                    }
                    eprintln!("[mg-pf-prof] base={base} marked sequence wall_ms={:.2}", seq.wall.as_secs_f64() * 1e3);
                }
                Err(e) => eprintln!("[mg-pf-prof] base={base} no program markers: {e}"),
            }
            // Each distinct program is captured once; repeats are scaled by their count.
            let mut unique: Vec<(&str, &PreparedDag, u64)> = Vec::new();
            for &(kind, dag) in &programs {
                match unique.iter_mut().find(|u| std::ptr::eq(u.1, dag)) {
                    Some(u) => u.2 += 1,
                    None => unique.push((kind, dag, 1)),
                }
            }
            eprintln!(
                "[mg-pf-prof] base={base} programs={} tile_ms median={:.2} min={:.2}",
                programs.len(),
                wall[wall.len() / 2],
                wall[0]
            );
            let mut dev: BTreeMap<&str, Split> = BTreeMap::new();
            let mut shown = std::collections::BTreeSet::new();
            for (kind, dag, times) in unique {
                // Not every program can be traced; the host times above still stand.
                let (split, steps) = match capture(&mut self.session, dag) {
                    Ok(t) => t,
                    Err(e) => {
                        eprintln!("[mg-pf-prof] base={base} {kind}: no device trace: {e}");
                        continue;
                    }
                };
                dev.entry(kind).or_default().add(&split, times);
                if shown.insert(kind) {
                    for s in steps {
                        eprintln!(
                            "[mg-pf-step] base={base} {kind} {} {:?} {:.2} {:.2}",
                            s.engine,
                            s.nodes,
                            s.start as f64 / 50.0,
                            s.end as f64 / 50.0
                        );
                    }
                }
            }
            for (kind, (n, span, gap, us)) in &host {
                let line = format!("[mg-pf-prof] base={base} {kind}: programs={n} device_ms={:.2} gap_ms={:.2} host_ms={:.2}", span / 1e3, gap / 1e3, us / 1e3);
                match dev.get(kind) {
                    Some(split) => eprintln!("{line} {split}"),
                    None => eprintln!("{line}"),
                }
            }
            if self.prefill_pair_dags.is_some() && base + 2 * PREFILL_ROWS <= max_kv {
                let mut pair_wall = Vec::new();
                for _ in 0..5 {
                    let t = std::time::Instant::now();
                    self.prefill_pair_512(&tokens, &tokens, base)?;
                    pair_wall.push(t.elapsed().as_secs_f64() * 1e3);
                }
                pair_wall.sort_by(f64::total_cmp);
                let pair = self.prefill_pair_dags.as_ref().unwrap();
                let programs = pf_pair_programs(&self.prefill_dags, pair, base);
                eprintln!(
                    "[mg-pf-prof] pair base={base} programs={} pair_ms median={:.2} (per_tile={:.2}, min_per_tile={:.2})",
                    programs.len(),
                    pair_wall[pair_wall.len() / 2],
                    pair_wall[pair_wall.len() / 2] * 0.5,
                    pair_wall[0] * 0.5,
                );
                let dags: Vec<&PreparedDag> = programs.iter().map(|p| p.1).collect();
                if let Ok(seq) = self.session.run_sequence_traced(&dags) {
                    let mut phost: BTreeMap<&str, (u32, f64, f64)> = BTreeMap::new();
                    for (&(kind, _), run) in programs.iter().zip(&seq.runs) {
                        let e = phost.entry(kind).or_default();
                        e.0 += 1;
                        if let Some(m) = run.device {
                            e.1 += m.span_ticks as f64 / 50.0;
                            e.2 += m.gap_ticks.unwrap_or(0) as f64 / 50.0;
                        }
                    }
                    for (kind, (n, span, gap)) in &phost {
                        eprintln!(
                            "[mg-pf-prof] pair base={base} {kind}: programs={n} device_ms={:.2} gap_ms={:.2}",
                            span / 1e3,
                            gap / 1e3
                        );
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn prefill_readout_row(&mut self, row: usize, pick: &super::sample::Choice, pos: u32) -> Result<u32> {
        self.prefill_readout_row_from(self.layout.prefill.final_residual(), row, pick, pos)
    }

    pub(super) fn prefill_readout_row_b(&mut self, row: usize, pick: &super::sample::Choice, pos: u32) -> Result<u32> {
        self.prefill_readout_row_from(self.layout.prefill_b.final_residual(), row, pick, pos)
    }

    fn prefill_readout_row_from(
        &mut self,
        final_res: Span,
        row: usize,
        pick: &super::sample::Choice,
        pos: u32,
    ) -> Result<u32> {
        self.session.audit_sobs()?;
        let row_bytes = (HIDDEN as usize * 2) as u64;
        let src_off = self.layout.offset(final_res) + row as u64 * row_bytes;
        let hidden = self.session.download_range(self.hbm, src_off, row_bytes)?;
        let dst_off = self.layout.offset(self.layout.scratch.final_residual());
        self.tap_rewrite();
        self.session.upload_range(self.hbm, dst_off, &hidden)?;
        self.session.run_sequence(&[&self.readout_dag])?;
        self.pick_logits(pick, pos)
    }

    pub(super) fn pick_logits(&mut self, pick: &super::sample::Choice, pos: u32) -> Result<u32> {
        if !pick.reads_rows() {
            return Ok(self.argmax_logits()?.0);
        }
        self.session.audit_sobs()?;
        let off = self.layout.offset(self.layout.scratch.logits_out);
        let raw = self.session.download_range(self.hbm, off, (VOCAB * 2) as u64)?;
        pick.draw(&raw, pos)
    }

    // TODO(rusty-bends-overhaul): stride over whole padded rows, but
    // only expose the vocabulary to the target sampler.
    pub(super) fn pick_block_row(&mut self, row: usize, pick: &super::sample::Choice, pos: u32) -> Result<u32> {
        if row >= ROWS as usize {
            return Err("Muse Glimmer target row exceeds block".into());
        }
        self.session.audit_sobs()?;
        let off = self.layout.offset(self.layout.block.logits_out)
            + row as u64 * u64::from(VOCAB_PAD) * 2;
        let raw = self.session.download_range(self.hbm, off, (VOCAB * 2) as u64)?;
        pick.draw(&raw, pos)
    }

    pub(super) fn step_token(&mut self, token_id: u32, pos: u32, need_logits: bool) -> Result<()> {
        self.step_token_embed(token_id, pos, need_logits, None)
    }

    pub(super) fn step_token_embed(
        &mut self,
        token_id: u32,
        pos: u32,
        need_logits: bool,
        embed: Option<&[u16]>,
    ) -> Result<()> {
        let end = pos.checked_add(1).filter(|&e| e <= self.layout.max_kv_tokens())
            .ok_or("one-row step exceeds target context")?;
        self.tap_rewrite();
        let sc = &self.layout.scratch;
        self.session.upload_range(
            self.hbm,
            self.layout.offset(sc.tok_id),
            &(token_id as i32).to_le_bytes(),
        )?;
        self.session.upload_range(
            self.hbm,
            self.layout.offset(sc.cursor),
            &(pos as i32).to_le_bytes(),
        )?;
        if let Some(row) = embed {
            if row.len() != HIDDEN as usize {
                return Err("vision embedding row does not match the hidden size".into());
            }
            self.session.run_sequence(&[&self.t1_plan.embed])?;
            let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.session
                .upload_range(self.hbm, self.layout.offset(sc.res_a), &bytes)?;
        }
        let mut seq: Vec<&PreparedDag> = Vec::with_capacity(64);
        self.t1_plan.append(end, embed.is_none(), need_logits, &self.prefill_dags.pf_edma_stage, &mut seq);
        Self::run_beside(self.taps.as_mut(), &mut self.session, &seq, "one-row step")
    }

    pub(super) fn read_layer_output_bf16(&mut self, layer: usize) -> Result<Vec<u8>> {
        self.session.audit_sobs()?;
        let span = self
            .layout
            .scratch
            .kept
            .and_then(|k| k.output(layer))
            .ok_or_else(|| format!("layer {layer} output was not retained"))?;
        Ok(self
            .session
            .download_range(self.hbm, self.layout.offset(span), span.bytes())?)
    }

    pub(super) fn read_logits_f32(&mut self) -> Result<Vec<f32>> {
        self.session.audit_sobs()?;
        let sc = &self.layout.scratch;
        let bytes = self.session.download_range(
            self.hbm,
            self.layout.offset(sc.logits_out),
            (VOCAB * 2) as u64,
        )?;
        let mut out = Vec::with_capacity(VOCAB);
        for pair in bytes.chunks_exact(2) {
            out.push(bf16_bits_to_f32(u16::from_le_bytes([pair[0], pair[1]])));
        }
        Ok(out)
    }

    /// The T=1 readout row as BF16 words.
    pub(super) fn read_logits_u16(&mut self) -> Result<Vec<u16>> {
        self.session.audit_sobs()?;
        let bytes = self.session.download_range(
            self.hbm,
            self.layout.offset(self.layout.scratch.logits_out),
            (VOCAB * 2) as u64,
        )?;
        Ok(bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect())
    }

    pub(super) fn argmax_logits(&mut self) -> Result<(u32, f32)> {
        self.session.audit_sobs()?;
        let sc = &self.layout.scratch;
        let bytes = self.session.download_range(
            self.hbm,
            self.layout.offset(sc.logits_out),
            (VOCAB * 2) as u64,
        )?;
        let best_id = argmax_bf16_row(&bytes);
        let off = best_id as usize * 2;
        let best_val = bf16_bits_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        Ok((best_id, best_val))
    }

    pub(super) fn close(mut self) -> Result<()> {
        // Every reader settles before a program or the session is released.
        let taps = self.taps.take().map(|t| t.close(None));
        self.t1_plan.release(&mut self.session);
        let _ = self.session.release(self.readout_dag);
        if let Some(bp) = self.block_plan.take() {
            bp.release(&mut self.session);
        }
        if let Some(cd) = self.calib_dags.take() {
            cd.release(&mut self.session);
        }
        self.prefill_dags.release(&mut self.session);
        if let Some(pp) = self.prefill_pair_dags.take() {
            pp.release(&mut self.session);
        }
        if let Some(dd) = self.draft_dags.take() {
            let _ = self.session.release(dd.ctx_whole);
            let _ = self.session.release(dd.pf_ctx_whole);
            let _ = self.session.release(dd.pf_ctx_whole_b);
            let _ = self.session.release(dd.draft_whole);
        }
        self.session.close()?;
        Ok(taps.transpose()?.map_or((), |_| ()))
    }
}

#[cfg(test)]
mod exact_tests {
    use super::*;
    use super::super::MAX_CHUNKS;

    #[test]
    fn page_programs_cover_every_key_of_a_tile_once() {
        let chunks = MAX_CHUNKS as usize;
        // tile starts on and off the 512 grid, around page and chunk edges, and at the end
        let mut bases: Vec<u32> = (0..80).map(|t| t * PREFILL_ROWS).collect();
        bases.extend([1, 100, 3583, 3585, 4095, 16383, 16385, 65535, 500_000, MAX_CTX - PREFILL_ROWS]);
        for base in bases {
            let end = base + PREFILL_ROWS;
            let pages: Vec<usize> = (0..chunks).map(|c| MG_GRID.group_pages(end, c)).collect();
            let used = pages.iter().take_while(|&&p| p > 0).count();
            // chunks in order with no gap, every used chunk but the last one whole
            assert!(pages[used..].iter().all(|&p| p == 0), "base {base}");
            assert!(pages[..used - 1].iter().all(|&p| p == PF_PAGES), "base {base}");
            // the pages reach the tile's last row and stop within a page of it
            let keys = pages.iter().sum::<usize>() as u64 * u64::from(PF_PAGE);
            assert!(keys >= u64::from(end) && keys < u64::from(end) + u64::from(PF_PAGE), "base {base}");
            // every chunk holds at most PF_PAGES pages
            assert!(pages.iter().all(|&p| p * PF_PAGE as usize <= KV_CHUNK as usize));
        }
    }

    #[test]
    fn v_proj_lanes_split_even_and_odd_per_kv_head() {
        for g in 0..N_KV_HEADS as usize {
            for i in 0..64 {
                assert_eq!(v_lane_row(g * 128 + i), g * 128 + 2 * i);
                assert_eq!(v_lane_row(g * 128 + 64 + i), g * 128 + 2 * i + 1);
            }
        }
    }

    /// The rows of images in a tile go up in one piece for each run of them.
    #[test]
    fn rows_that_follow_each_other_are_one_piece() {
        let values: Vec<Vec<u16>> = (0..6).map(|i| vec![i as u16 + 1; HIDDEN as usize]).collect();
        let at = |rows: &[u32]| rows.iter().zip(&values).map(|(&row, v)| (row, &v[..])).collect::<Vec<_>>();
        let bytes = |n: std::ops::Range<usize>| values[n].iter().flatten().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
        let got = row_pieces(512, &at(&[3, 4, 5, 9, 510, 511])).unwrap();
        assert_eq!(got, [(3, bytes(0..3)), (9, bytes(3..4)), (510, bytes(4..6))]);
        assert!(row_pieces(512, &[]).unwrap().is_empty());
        assert!(row_pieces(16, &at(&[15])).is_ok() && row_pieces(16, &at(&[15, 16])).is_err());
        assert!(row_pieces(512, &[(0, &values[0][1..])]).is_err(), "a row of another width");
    }

    #[test]
    fn page_scratch_matches_the_units_it_serves() {
        let l = ModelLayout::build_mode(0x1001_6000_8000_0000, 256 << 30, false, false).unwrap();
        let pg = &l.pages;
        let units = u64::from(PF_UNITS);
        assert_eq!(PF_UNITS, 16);
        assert_eq!(pg.pf_out.bytes(), units * u64::from(PF_M_ATTN) * u64::from(HEAD_DIM) * 4);
        assert_eq!(pg.stage_k.bytes(), l.layers[3].k_chunk(0).unwrap().bytes());
        assert_eq!(pg.stage_v.bytes(), l.layers[3].v_chunk(0).unwrap().bytes());
        let last = pg.pf_part_unit(PF_PAGES - 1, PF_UNITS - 1).unwrap();
        assert_eq!(last.address() + last.bytes(), pg.pf_ao_part.address() + pg.pf_ao_part.bytes());
        assert!(pg.pf_part_unit(PF_PAGES, 0).is_err());
        let g = PagesScratch::gate_in(pg.pf_out, PF_SUBS - 1).unwrap();
        assert_eq!(g.address() + g.bytes(), pg.pf_out.address() + pg.pf_out.bytes());
        for (i, s) in pg.pf_scores.iter().enumerate() {
            assert_eq!(s.bytes(), PagesScratch::PF_SLOT_BYTES);
            assert!(pg.pf_scores[..i].iter().all(|o| !o.overlaps(*s)));
            assert!(pg.pf_probs.iter().all(|o| !o.overlaps(*s)));
        }
    }

    #[test]
    fn verifier_never_skips_a_visible_page_or_reads_beyond_the_target() {
        for end in (PF_PAGE..=MAX_CTX).step_by(PF_PAGE as usize) {
            let chunk = ((end - 1) / KV_CHUNK) as usize;
            let pages = MG_GRID.group_pages(verifier_end(end - ROWS, MAX_CTX).unwrap(), chunk);
            assert_eq!(pages, (((end - 1) % KV_CHUNK) / PF_PAGE) as usize + 1);
            if end < MAX_CTX {
                let next_end = verifier_end(end - ROWS + 1, MAX_CTX).unwrap();
                let next_chunk = ((next_end - 1) / KV_CHUNK) as usize;
                assert!(MG_GRID.group_pages(next_end, next_chunk) >= 1);
            }
        }
        assert!(verifier_end(MAX_CTX - ROWS + 1, MAX_CTX).is_err());
        assert!(verifier_end(u32::MAX, MAX_CTX).is_err());
    }

    #[test]
    fn embed_rows_has_any_in_matches_range_bounds() {
        let e = EmbedRows {
            positions: vec![10, 512, 1023],
            rows: vec![],
            images: vec![],
        };
        assert!(!e.has_any_in(0, 10));
        assert!(e.has_any_in(0, 11));
        assert!(e.has_any_in(10, 11));
        assert!(!e.has_any_in(11, 512));
        assert!(e.has_any_in(512, 1024));
        assert!(e.has_any_in(1000, 1024));
        assert!(!e.has_any_in(1024, 2048));
    }

    #[test]
    fn paired_prefill_tile_b_scratch_is_disjoint_from_tile_a() {
        let l = ModelLayout::build_mode(0x1001_6000_8000_0000, 256 << 30, true, true).unwrap();
        let a = &l.prefill;
        let b = &l.prefill_b;
        let pg = &l.pages;
        let a_spans = [
            a.tok_ids, a.cursors[0], a.res_a, a.res_b, a.res_c, a.nrm_a, a.nrm_b,
            a.q_buf, a.kv_buf, a.gate_buf, a.q_grouped, a.ao_flat, a.o_buf,
            a.mlp_gate, a.mlp_up, a.mlp_act, a.mlp_down, a.taps_cat,
            pg.pf_swa_part[0], pg.pf_swa_stats[0], pg.pf_swa_out[0],
        ];
        let b_spans = [
            b.tok_ids, b.cursors[0], b.res_a, b.res_b, b.res_c, b.nrm_a, b.nrm_b,
            b.q_buf, b.kv_buf, b.gate_buf, b.q_grouped, b.ao_flat, b.o_buf,
            b.mlp_gate, b.mlp_up, b.mlp_act, b.mlp_down, b.taps_cat,
            pg.pf_swa_part_b, pg.pf_swa_stats_b, pg.pf_swa_out_b,
        ];
        for sa in a_spans {
            for sb in b_spans {
                assert!(!sa.overlaps(sb), "paired prefill A/B scratch overlap");
            }
        }
        let f = l.fp8.unwrap();
        for sa in [f.prefill.nrm_a, f.prefill.nrm_b, f.prefill.ao, f.prefill.act] {
            for sb in [f.prefill_b.nrm_a, f.prefill_b.nrm_b, f.prefill_b.ao, f.prefill_b.act] {
                assert!(!sa.overlaps(sb), "paired prefill FP8 A/B scratch overlap");
            }
        }
    }
}

//! Direct-SCAL session lifecycle, weight upload, DAG compilation, and single-token / block execution
//! for Muse Glimmer 1.5 30B (up to 1,048,576 context via 16,384-key online-softmax chunks).
use super::{
    abi::{Bound, Slot, Texts},
    catalog::{Fp8Slots, Slots},
    layout::{
        Fp8Acts, Fp8Layout, Kept, ModelLayout, PagesScratch, PrefillScratch, BLOCK_LIVE_ROWS,
        DECODE_Q_ROWS, PF_PAGE, PF_PAGES, PF_SWA_FUSED, PF_UNITS, T1_LIVE_ROWS,
    },
    product::Dense,
    is_full_layer, Result, HEAD_DIM, HIDDEN, INTER, KV_CHUNK, KV_DIM, MAX_CHUNKS, MAX_CTX,
    N_KV_HEADS, N_LAYERS, PF_M_ATTN, PF_SUB, PF_SUBS, PREFILL_ROWS, PV_CHUNK, Q_DIM,
    ROPE_THETA, ROWS, SLIDING_WINDOW, SWA_RING,
    TAP_LAYERS, VOCAB, VOCAB_PAD,
};
use crate::engine::direct_pages::{
    kernels::{ExpArgs, PageKernels, PageTexts},
    program::{self, Geometry, Pipeline, Unit},
};
use crate::engine::direct_select::SelectTexts;
use crate::engine::insight::direct::{stock, DirectPlan, Step, Taps, VerifiedArcs};
use crate::engine::qwen4::direct::device::Lease;
use crate::model_spec::ModelSpec;
use crate::nic::insight::InsightTap;
use crate::safetensors::{advise_dontneed, advise_sequential, SafetensorsStore};
use crate::engine::{
    direct_trace,
    fp8_graph::{site_widths, ActCalibrator},
    fp8_onescale, fp8_pack,
};
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagSession, PreparedDag, ResidentBuffer},
    tpc::{Coefficients, H6_VERSION},
};
use std::path::Path;

/// What an FP8 weight upload needs beyond the checkpoint.
pub(super) struct Fp8Files {
    /// The model's activation-scale table (`L<l>_{h, core, h2, m}`).
    pub(super) act: std::collections::BTreeMap<String, crate::fp8::ActScale>,
    /// Optional directory of quantised matrices (`--fp8-cache`).
    pub(super) cache: Option<std::path::PathBuf>,
}

const UPLOAD_CHUNK: usize = 16 << 20;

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

pub(super) fn build_rope_tables() -> (Vec<u8>, Vec<u8>) {
    build_rope_tables_len(MAX_CTX)
}

pub(super) fn build_rope_tables_len(max_ctx: u32) -> (Vec<u8>, Vec<u8>) {
    let half = (HEAD_DIM / 2) as usize;
    let ctx = max_ctx as usize;
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        inv_freq.push(1.0_f64 / ROPE_THETA.powf((2 * i) as f64 / f64::from(HEAD_DIM)));
    }
    let mut cos_bytes = Vec::with_capacity(ctx * HEAD_DIM as usize * 2);
    let mut sin_bytes = Vec::with_capacity(ctx * HEAD_DIM as usize * 2);
    for pos in 0..ctx {
        let mut c_row = [0u16; HEAD_DIM as usize];
        let mut s_row = [0u16; HEAD_DIM as usize];
        for i in 0..half {
            let angle = (pos as f64) * inv_freq[i];
            let c = f32_to_bf16_bits(angle.cos() as f32);
            let s = f32_to_bf16_bits(angle.sin() as f32);
            c_row[i] = c;
            c_row[i + half] = c;
            s_row[i] = s;
            s_row[i + half] = s;
        }
        for v in c_row {
            cos_bytes.extend_from_slice(&v.to_le_bytes());
        }
        for v in s_row {
            sin_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    (cos_bytes, sin_bytes)
}

pub(super) fn load_h6(path: &Path) -> Result<Vec<u8>> {
    let bytes = std::fs::read(path).map_err(|e| format!("read H6 {}: {e}", path.display()))?;
    let _ = Coefficients::verify(H6_VERSION, &bytes)
        .map_err(|e| format!("verify H6 {}: {e}", path.display()))?;
    Ok(bytes)
}

pub(super) fn upload_chunked(
    session: &mut DagSession,
    hbm: ResidentBuffer,
    base: u64,
    dst: Span,
    src: &[u8],
) -> Result<()> {
    if src.len() as u64 != dst.bytes() {
        return Err(format!(
            "upload size mismatch: src {} bytes != dst {} bytes",
            src.len(),
            dst.bytes()
        )
        .into());
    }
    let start_off = dst.address() - base;
    let from = crate::synapse::upload::cold_mapping(src);
    if let Some((file, file_base)) = from.as_ref() {
        let threads = crate::synapse::upload::H2dStreamer::default_threads();
        let mut buf = vec![0u8; UPLOAD_CHUNK + 4095];
        let start = buf.as_ptr().align_offset(4096);
        let mut at = 0usize;
        while at < src.len() {
            let mut len = UPLOAD_CHUNK.min(src.len() - at);
            let off = file_base + at as u64;
            let lead = (4096 - (off as usize % 4096)) % 4096;
            if lead != 0 {
                len = len.min(lead);
                session.upload_range(hbm, start_off + at as u64, &src[at..at + len])?;
            } else if len >= 4096 {
                len = (len / 4096) * 4096;
                let slice = &mut buf[start..start + len];
                if crate::synapse::upload::read_file_parallel(file, off, slice, threads) {
                    session.upload_range(hbm, start_off + at as u64, slice)?;
                } else {
                    session.upload_range(hbm, start_off + at as u64, &src[at..at + len])?;
                }
            } else {
                session.upload_range(hbm, start_off + at as u64, &src[at..at + len])?;
            }
            at += len;
        }
        return Ok(());
    }
    for (i, chunk) in src.chunks(UPLOAD_CHUNK).enumerate() {
        session.upload_range(hbm, start_off + (i * UPLOAD_CHUNK) as u64, chunk)?;
    }
    Ok(())
}

pub(super) fn upload_padded_vocab(
    session: &mut DagSession,
    hbm: ResidentBuffer,
    base: u64,
    dst: Span,
    src: &[u8],
) -> Result<()> {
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
    advise_sequential(src);
    let start_off = dst.address() - base;
    for (i, chunk) in src.chunks(UPLOAD_CHUNK).enumerate() {
        session.upload_range(hbm, start_off + (i * UPLOAD_CHUNK) as u64, chunk)?;
        advise_dontneed(chunk);
    }
    let pad_bytes = expected_dst - expected_src;
    if pad_bytes > 0 {
        let zeros = vec![0u8; pad_bytes];
        session.upload_range(hbm, start_off + expected_src as u64, &zeros)?;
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
    if !spec.fp8_weights {
        return Ok(None);
    }
    let path = fp8_pack::act_path_of(cfg);
    let act = fp8_pack::load_act_table(&path, spec).map_err(|e| {
        format!("{e} (Direct Muse Glimmer: `gaudium --fp8-calibrate --model <dir> --prompt-file <f> --mg-direct <h6>`)")
    })?;
    if cfg.verbose {
        eprintln!(
            "[gaudium] precision: FP8 dense projections (one power-of-two scale per matrix), {} activation sites from {}",
            act.len(),
            path.display()
        );
    }
    Ok(Some(Fp8Files {
        act,
        cache: fp8_pack::cache_dir_of(cfg),
    }))
}

// Single and batched attention use different KV layouts but store exactly the same weights.
// TODO(rusty-bends-overhaul): K and V partition the projection span at the resolved element size.
pub(super) fn upload_layer<S>(
    session: &mut DagSession,
    hbm: ResidentBuffer,
    base: u64,
    store: &SafetensorsStore,
    l: usize,
    lp: &str,
    ls: &super::layout::LayerSpans<S>,
    fp8: Option<(&Fp8Files, Span)>,
) -> Result<()> {
    let h = u64::from(HIDDEN);
    let q = u64::from(Q_DIM);
    let kv = u64::from(KV_DIM);
    let inter = u64::from(INTER);
    if let Some((files, scale)) = fp8 {
        for (suffix, dst) in [
            ("input_layernorm.weight", ls.in_norm),
            ("post_attention_layernorm.weight", ls.post_attn_norm),
            ("pre_feedforward_layernorm.weight", ls.pre_ff_norm),
            ("post_feedforward_layernorm.weight", ls.post_ff_norm),
        ] {
            let bytes = require_bf16(store, &format!("{lp}{suffix}"), &[h])?;
            upload_chunked(session, hbm, base, dst, bytes)?;
        }
        let mut dense = |suffix: &str, dst: Span, shape: [u64; 2]| -> Result<i32> {
            let bytes = require_bf16(store, &format!("{lp}{suffix}"), &shape)?;
            advise_sequential(bytes);
            let name = format!("L{l}_{}", suffix.trim_end_matches(".weight"));
            let (n, k) = (shape[0] as usize, shape[1] as usize);
            let (w8, kb) = fp8_onescale::load_matrix(files.cache.as_deref(), &name, n, k, bytes)?;
            advise_dontneed(bytes);
            upload_chunked(session, hbm, base, dst, w8.as_bytes())?;
            Ok(kb)
        };
        let k_len = kv * h;
        let kb = fp8_onescale::LayerKb {
            q: dense("self_attn.q_proj.weight", ls.q_proj, [q, h])?,
            k: dense("self_attn.k_proj.weight", ls.kv_proj.subspan(0, k_len)?, [kv, h])?,
            v: dense("self_attn.v_proj.weight", ls.kv_proj.subspan(k_len, k_len)?, [kv, h])?,
            gate: dense("self_attn.gate_proj.weight", ls.gate_proj, [q, h])?,
            o: dense("self_attn.o_proj.weight", ls.o_proj, [h, q])?,
            mlp_gate: dense("mlp.gate_proj.weight", ls.mlp_gate, [inter, h])?,
            mlp_up: dense("mlp.up_proj.weight", ls.mlp_up, [inter, h])?,
            mlp_down: dense("mlp.down_proj.weight", ls.mlp_down, [h, inter])?,
        };
        let table = fp8_onescale::layer_table(l, fp8_pack::layer_act(&files.act, l)?, kb)?;
        let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
        upload_chunked(session, hbm, base, scale, &bytes)?;
        if std::env::var_os("GAUDIUM_MG_FP8_TRACE").is_some() {
            eprintln!("[mg-direct] fp8 L{l} kb={kb:?} table={:?}", &table[..6]);
        }
            return Ok(());
    }

    for (suffix, dst, shape) in [
        ("input_layernorm.weight", ls.in_norm, &[h][..]),
        ("post_attention_layernorm.weight", ls.post_attn_norm, &[h][..]),
        ("pre_feedforward_layernorm.weight", ls.pre_ff_norm, &[h][..]),
        ("post_feedforward_layernorm.weight", ls.post_ff_norm, &[h][..]),
        ("self_attn.q_proj.weight", ls.q_proj, &[q, h][..]),
        ("self_attn.gate_proj.weight", ls.gate_proj, &[q, h][..]),
        ("self_attn.o_proj.weight", ls.o_proj, &[h, q][..]),
        ("mlp.gate_proj.weight", ls.mlp_gate, &[inter, h][..]),
        ("mlp.up_proj.weight", ls.mlp_up, &[inter, h][..]),
        ("mlp.down_proj.weight", ls.mlp_down, &[h, inter][..]),
    ] {
        let bytes = require_bf16(store, &format!("{lp}{suffix}"), shape)?;
        advise_sequential(bytes);
        upload_chunked(session, hbm, base, dst, bytes)?;
        advise_dontneed(bytes);
    }

    let k_bytes = require_bf16(store, &format!("{lp}self_attn.k_proj.weight"), &[kv, h])?;
    let v_bytes = require_bf16(store, &format!("{lp}self_attn.v_proj.weight"), &[kv, h])?;
    let k_span = ls.kv_proj.subspan(0, k_bytes.len() as u64)?;
    let v_span = ls.kv_proj.subspan(k_bytes.len() as u64, v_bytes.len() as u64)?;
    upload_chunked(session, hbm, base, k_span, k_bytes)?;
    upload_chunked(session, hbm, base, v_span, v_bytes)?;
    advise_dontneed(k_bytes);
    advise_dontneed(v_bytes);
    Ok(())
}

pub(super) fn upload_all_weights(
    session: &mut DagSession,
    hbm: ResidentBuffer,
    layout: &ModelLayout,
    store: &SafetensorsStore,
    spec: &ModelSpec,
    fp8: Option<&Fp8Files>,
    live: &crate::live_report::LiveReporter,
) -> Result<()> {
    if fp8.is_some() != layout.fp8.is_some() {
        return Err("FP8 weight upload needs the FP8 layout and its activation table".into());
    }
    let mut progress = live.weight_upload();
    let mut uploaded = 0u64;
    let p = &spec.text_prefix;
    let base = layout.base;
    let h = u64::from(HIDDEN);
    let v = VOCAB as u64;

    let emb = require_bf16(store, &format!("{p}embed_tokens.weight"), &[v, h])?;
    upload_padded_vocab(session, hbm, base, layout.embed_tokens, emb)?;
    uploaded += layout.embed_tokens.bytes();
    progress.completed_through(uploaded);

    let lm = require_bf16(store, "lm_head.weight", &[v, h])?;
    upload_padded_vocab(session, hbm, base, layout.lm_head, lm)?;
    uploaded += layout.lm_head.bytes();
    progress.completed_through(uploaded);

    let fnorm = require_bf16(store, &format!("{p}norm.weight"), &[h])?;
    upload_chunked(session, hbm, base, layout.final_norm, fnorm)?;
    uploaded += layout.final_norm.bytes();
    progress.completed_through(uploaded);

    let (cos_b, sin_b) = build_rope_tables();
    upload_chunked(session, hbm, base, layout.rope_cos, &cos_b)?;
    upload_chunked(session, hbm, base, layout.rope_sin, &sin_b)?;
    uploaded += layout.rope_cos.bytes() + layout.rope_sin.bytes();
    progress.completed_through(uploaded);

    for (c, &span) in layout.chunk_starts.iter().enumerate() {
        let cs = (c as u32 * KV_CHUNK) as i32;
        let mut buf = [0u8; 256];
        buf[0..4].copy_from_slice(&cs.to_le_bytes());
        session.upload_range(hbm, layout.offset(span), &buf)?;
    }
    // The constant of paged prompt attention: the identity that transposes values.
    session.upload_range(hbm, layout.offset(layout.pages.identity), &program::identity_bf16(HEAD_DIM))?;

    for l in 0..N_LAYERS {
        let lp = format!("{p}layers.{l}.");
        let ls = &layout.layers[l];

        upload_layer(session, hbm, base, store, l, &lp, ls, fp8.map(|files| (files, ls.scale)))?;
        uploaded += ls.q_proj.bytes()
            + ls.kv_proj.bytes()
            + ls.gate_proj.bytes()
            + ls.o_proj.bytes()
            + ls.mlp_gate.bytes()
            + ls.mlp_up.bytes()
            + ls.mlp_down.bytes();
        progress.completed_through(uploaded);
    }

    Ok(())
}

/// Number of consecutive full 16K KV chunks fused into one pipelined decode DAG (`quad_chunks`).
const DECODE_QUAD_CHUNKS: usize = 4;

/// Fused decode plan for one tile height (`T = 1` or `T = 16`), using shared `direct_pages`
/// attention for both sliding-window and full-attention layers.
///
/// Layer groups fuse `full_post(4g-1)` + 3 SWA layers (`4g..4g+3`) + `full_pre(4g+3)` +
/// chunk-0 staging (`stage[g][0]`), cutting a <=16K decode pass from 93 programs to 28.
/// For long contexts, `quad_chunks[g][q]` fuses 4 consecutive full chunks (`c0 = 1 + 4*q`)
/// with double-buffered staging and one combined 16-page fold.
pub(super) struct DecodePlan {
    pub(super) embed: PreparedDag,
    /// 13 fused groups (group 0 starts at L0; groups 1..13 start at `full_post(4g - 1)`).
    /// Each ends with `full_pre(4g + 3)` and chunk-0 key/value staging.
    pub(super) groups: Vec<PreparedDag>,
    /// Final full layer post (`L51_post`), without or with final readout.
    pub(super) tail_no_readout: PreparedDag,
    pub(super) tail_readout: PreparedDag,
    /// Shared page programs over the staged chunk, `[later_chunk, first_chunk][pages - 1]`.
    pub(super) pages: [Vec<PreparedDag>; 2],
    /// Pipelined 4-chunk programs per full layer (`quad_chunks[g][q]` runs chunks `1+4q..5+4q`).
    pub(super) quad_chunks: Vec<Vec<PreparedDag>>,
}

impl DecodePlan {
    pub(super) fn append<'a>(
        &'a self,
        end: u32,
        include_embed: bool,
        readout: bool,
        pf_stage: &'a [Vec<PreparedDag>],
        seq: &mut Vec<&'a PreparedDag>,
    ) {
        if include_embed {
            seq.push(&self.embed);
        }
        for g in 0..self.groups.len() {
            seq.push(&self.groups[g]);
            // Chunk 0 is staged at the end of `self.groups[g]`.
            let p0 = pf_chunk_pages(end, 0);
            seq.push(&self.pages[1][p0 - 1]);
            let mut c = 1usize;
            while c + DECODE_QUAD_CHUNKS <= pf_stage[g].len()
                && pf_chunk_pages(end, c + DECODE_QUAD_CHUNKS - 1) == PF_PAGES
            {
                let q = (c - 1) / DECODE_QUAD_CHUNKS;
                seq.push(&self.quad_chunks[g][q]);
                c += DECODE_QUAD_CHUNKS;
            }
            while c < pf_stage[g].len() {
                let pc = pf_chunk_pages(end, c);
                if pc == 0 {
                    break;
                }
                seq.push(&pf_stage[g][c]);
                seq.push(&self.pages[0][pc - 1]);
                c += 1;
            }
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
        let [later, first] = self.pages;
        for d in later.into_iter().chain(first) {
            let _ = session.release(d);
        }
        for layer_quads in self.quad_chunks {
            for d in layer_quads {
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
    live_rows: u32,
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
                q_rows: DECODE_Q_ROWS,
                live_rows: BLOCK_LIVE_ROWS,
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
                s_attn_prep_rope: slots.attn_prep_rope_rows,
                s_attn_prep_nope: slots.attn_prep_nope_rows,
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
                q_rows: DECODE_Q_ROWS,
                live_rows: T1_LIVE_ROWS,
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
                s_attn_prep_rope: slots.attn_prep_rope_pages,
                s_attn_prep_nope: slots.attn_prep_nope_pages,
                s_attn_gate_f32: slots.attn_gate_f32_pages,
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
        r.extend(layout.pages.slots);
        r
    }
}

// TODO(rusty-bends-overhaul): the last verified position is inside the cache.
fn verifier_end(base: u32) -> Result<u32> {
    let end = base.checked_add(ROWS).filter(|&e| e <= MAX_CTX)
        .ok_or("verifier block exceeds target context")?;
    Ok(end)
}

pub(super) fn build_embed_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<Vec<Node>> {
    let sc = &layout.scratch;
    let args = texts.programs[slots.embed].args(&[layout.embed_tokens, sc.tok_id, sc.res_a])?;
    Ok(vec![Node {
        op: Operation::Tpc(bound.launch(b, slots.embed, &args)?),
        after: vec![],
    }])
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
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<Vec<Node>> {
    let sc = &layout.block;
    let args = texts.programs[slots.embed_rows].args(&[layout.embed_tokens, sc.tok_ids, sc.res_a])?;
    Ok(vec![Node {
        op: Operation::Tpc(bound.launch(b, slots.embed_rows, &args)?),
        after: vec![],
    }])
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

/// Append input norm, Q/KV/gate projections, and Q/K norm + RoPE + KV scatter for one decode layer.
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
    let args = texts.programs[prep_slot].args(&[
        v.q_buf,
        v.kv_buf,
        v.cursor,
        layout.rope_cos,
        layout.rope_sin,
        v.q_grouped,
        ls.k_cache,
        ls.v_cache,
    ])?;
    nodes.push(Node { op: Operation::Tpc(bound.launch(b, prep_slot, &args)?), after: vec![] });

    // For Context Radar, compact the two active query planes out of [128, 512, 2] into [128, 16*T, 2].
    if full {
        if let Some(kq) = v.kept.and_then(|k| k.query(layer)) {
            let active = u64::from(HEAD_DIM) * 16 * u64::from(v.t) * 2;
            let padded = u64::from(HEAD_DIM) * u64::from(v.q_rows) * 2;
            for head in 0..u64::from(N_KV_HEADS) {
                let src = v.q_grouped.subspan(head * padded, active)?;
                let dst = kq.subspan(head * active, active)?;
                let cargs = texts.programs[v.s_copy_q].args(&[src, dst])?;
                nodes.push(Node { op: Operation::Tpc(bound.launch(b, v.s_copy_q, &cargs)?), after: vec![] });
            }
        }
    }
    Ok(())
}

/// Append sliding-window attention of one decode layer over its ring using `direct_pages`.
#[allow(clippy::too_many_arguments)]
fn append_decode_swa_nodes(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    pk: &PageKernels<'_>,
    v: &DecodeView,
    layout: &ModelLayout,
    layer: usize,
    idx_in_group: usize,
) -> Result<()> {
    let ls = &layout.layers[layer];
    let pg = &layout.pages;
    let k_head_bytes = u64::from(SWA_RING) * u64::from(HEAD_DIM) * 2;
    let q_head_bytes = u64::from(v.q_rows) * u64::from(HEAD_DIM) * 2;
    let staged = pg.swa_k[idx_in_group];
    nodes.push(Node {
        op: program::stage_keys(
            b,
            pk,
            [HEAD_DIM, SWA_RING, N_KV_HEADS],
            ls.k_cache,
            layout.chunk_starts[0],
            staged,
            pg.swa_org[idx_in_group],
        )?,
        after: vec![],
    });
    for head in 0..N_KV_HEADS as usize {
        let values = ls.v_cache.subspan(head as u64 * k_head_bytes, k_head_bytes)?;
        let op = program::transpose_values(HEAD_DIM, SWA_RING, pg.identity, values, pg.swa_vt(idx_in_group, head)?)?;
        nodes.push(Node { op, after: vec![] });
    }
    let geometry = Geometry {
        rows: v.q_rows,
        live_rows: v.live_rows,
        dim: HEAD_DIM,
        cursor: (v.cursor, 1),
        origin: (v.cursor, 1),
    };
    let mut pipe = Pipeline::new(pk, geometry, &pg.slots)?;
    for head in 0..N_KV_HEADS as usize {
        pipe.unit(b, nodes, &Unit {
            keys: staged.subspan(head as u64 * k_head_bytes, k_head_bytes)?,
            key_rows: SWA_RING,
            queries: v.q_grouped.subspan(head as u64 * q_head_bytes, q_head_bytes)?,
            values_t: pg.swa_vt(idx_in_group, head)?,
            partial: pg.decode_swa_partial(idx_in_group, v.live_rows, head)?,
            mask: ExpArgs {
                block: v.t,
                first_token: 0,
                key_offset: 0,
                window: SLIDING_WINDOW,
                ring: SWA_RING,
                tile: v.t,
                interleaved: true,
            },
        })?;
    }
    pipe.finish(nodes);
    nodes.push(Node {
        op: program::finish(
            b,
            pk,
            [v.live_rows, PagesScratch::RING_CHANNELS, N_KV_HEADS],
            HEAD_DIM,
            pg.decode_swa_sums(idx_in_group, v.live_rows)?,
            pg.decode_swa_out(idx_in_group, v.live_rows)?,
        )?,
        after: vec![],
    });
    Ok(())
}

/// Append attention gate (from deinterleaved F32 `direct_pages` output), o_proj, post-attn norm,
/// MLP, post-ff norm, and optional DFlash2 residual tap copy for one decode layer.
#[allow(clippy::too_many_arguments)]
fn append_decode_post_nodes(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    v: &DecodeView,
    texts: &Texts,
    layout: &ModelLayout,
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
    if let (Some(taps_cat), Some(s_copy)) = (v.taps_cat, v.s_copy) {
        if let Some(tap_idx) = TAP_LAYERS.iter().position(|&l| l == layer) {
            let slice_bytes = u64::from(HIDDEN) * u64::from(v.t) * 2;
            let dst = taps_cat.subspan(tap_idx as u64 * slice_bytes, slice_bytes)?;
            let a5 = texts.programs[s_copy].args(&[out, dst])?;
            nodes.push(Node { op: Operation::Tpc(bound.launch(b, s_copy, &a5)?), after: vec![] });
        }
    }
    Ok(())
}

/// Append key interleaving + value page transposes for full layer `layer`, chunk `chunk`
/// into staging slot `slot` (0 = primary `stage_*`, 1 = secondary inside `partials`).
/// When reusing a slot within a multi-chunk DAG, `key_after` covers prior readers of `stage_k`/
/// `stage_org`, and `vt_after[head][page]` covers the prior `V^T P^T` reader of each page.
#[allow(clippy::too_many_arguments)]
fn append_stage_chunk_nodes_slot(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    pk: &PageKernels<'_>,
    layout: &ModelLayout,
    layer: usize,
    chunk: usize,
    slot: usize,
    key_after: Vec<usize>,
    vt_after: Option<&[[usize; PF_PAGES]; N_KV_HEADS as usize]>,
) -> Result<()> {
    let ls = &layout.layers[layer];
    let pg = &layout.pages;
    let page_bytes = u64::from(PF_PAGE) * u64::from(HEAD_DIM) * 2;
    let half_head_bytes = u64::from(PV_CHUNK) * u64::from(HEAD_DIM) * 2;
    let pages_per_half = (PV_CHUNK / PF_PAGE) as usize;
    let keys = ls.k_chunk(chunk)?;
    nodes.push(Node {
        op: program::stage_keys(
            b,
            pk,
            [HEAD_DIM, KV_CHUNK, N_KV_HEADS],
            keys,
            layout.chunk_starts[chunk],
            pg.decode_stage_k(slot)?,
            pg.decode_stage_org(slot)?,
        )?,
        after: key_after,
    });
    for head in 0..N_KV_HEADS as usize {
        for page in 0..PF_PAGES {
            let half = ls.v_half_chunk(chunk * (PF_PAGES / pages_per_half) + page / pages_per_half)?;
            let values = half.subspan(
                head as u64 * half_head_bytes + (page % pages_per_half) as u64 * page_bytes,
                page_bytes,
            )?;
            let op = program::transpose_values(HEAD_DIM, PF_PAGE, pg.identity, values, pg.decode_stage_vt(slot, head, page)?)?;
            let after = vt_after.map_or_else(Vec::new, |t| vec![t[head][page]]);
            nodes.push(Node { op, after });
        }
    }
    Ok(())
}

/// Append key interleaving + value page transposes for full layer `layer`, chunk `chunk` (slot 0).
fn append_stage_chunk_nodes(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    pk: &PageKernels<'_>,
    layout: &ModelLayout,
    layer: usize,
    chunk: usize,
) -> Result<()> {
    append_stage_chunk_nodes_slot(nodes, b, pk, layout, layer, chunk, 0, vec![], None)
}

/// One decode page program over the staged chunk (`DECODE_Q_ROWS = 512` scores, `v.live_rows`
/// = 128 for `T=1` or 256 for `T=16` for `exp`/`V^T P^T`/`fold`): `pages` pages of 2 KV-head
/// units each, folded into `pg.decode_sums(v.live_rows)`.
#[allow(clippy::too_many_arguments)]
fn prepare_decode_pages_dag(
    session: &mut DagSession,
    pk: &PageKernels<'_>,
    v: &DecodeView,
    layout: &ModelLayout,
    q_span: Span,
    pages: usize,
    first: bool,
) -> Result<PreparedDag> {
    let pg = &layout.pages;
    let reuse = pg.slots.to_vec();
    let page_bytes = u64::from(PF_PAGE) * u64::from(HEAD_DIM) * 2;
    let head_bytes = u64::from(KV_CHUNK) * u64::from(HEAD_DIM) * 2;
    let q_head_bytes = u64::from(v.q_rows) * u64::from(HEAD_DIM) * 2;
    let what = format!("decode_pages(t={},pages={},first={})", v.t, pages, first);
    Ok(session.prepare_tiled_windows_reusing(&reuse, |b| {
        let geometry = Geometry {
            rows: v.q_rows,
            live_rows: v.live_rows,
            dim: HEAD_DIM,
            cursor: (v.cursor, 1),
            origin: (pg.stage_org, 64),
        };
        let mut pipe = Pipeline::new(pk, geometry, &pg.slots)?;
        let mut nodes = Vec::with_capacity(pages * N_KV_HEADS as usize * 3 + 1);
        for page in 0..pages {
            for head in 0..N_KV_HEADS as usize {
                pipe.unit(b, &mut nodes, &Unit {
                    keys: pg.stage_k.subspan(head as u64 * head_bytes + page as u64 * page_bytes, page_bytes)?,
                    key_rows: PF_PAGE,
                    queries: q_span.subspan(head as u64 * q_head_bytes, q_head_bytes)?,
                    values_t: pg.stage_vt(head, page)?,
                    partial: pg.decode_partial(v.live_rows, page, head)?,
                    mask: ExpArgs {
                        block: v.t,
                        first_token: 0,
                        key_offset: page as u32 * PF_PAGE,
                        window: 0,
                        ring: 0,
                        tile: v.t,
                        interleaved: true,
                    },
                })?;
            }
        }
        pipe.finish(&mut nodes);
        let parts = pg.decode_parts(v.live_rows, pages)?;
        let sums = pg.decode_sums(v.live_rows)?;
        let fold = program::fold(b, pk, [v.live_rows, PagesScratch::PAGE_CHANNELS, N_KV_HEADS], pages as u32, parts, sums, first)?;
        nodes.push(Node { op: fold, after: vec![] });
        Ok(direct_trace::thin(direct_trace::edges(b, nodes, &reuse, &[], &what)?, direct_trace::skip()?))
    }).map_err(|e| format!("{what} prep: {e}"))?)
}

/// One pipelined 4-chunk decode DAG for full layer `layer`, chunks `c0..c0 + DECODE_QUAD_CHUNKS`:
/// alternates primary/secondary stage buffers (`slot 0 / 1`), streams 16 pages into contiguous
/// `partials[0..16]`, and executes one combined 16-page `fold(first = false)` into `decode_sums`.
/// Produces bit-identical F32 sums to 4 separate 4-page folds (left-to-right sequential add).
#[allow(clippy::too_many_arguments)]
fn prepare_decode_quad_dag(
    session: &mut DagSession,
    pk: &PageKernels<'_>,
    v: &DecodeView,
    layout: &ModelLayout,
    q_span: Span,
    layer: usize,
    c0: usize,
) -> Result<PreparedDag> {
    let pg = &layout.pages;
    let reuse = vec![
        pg.slots[0],
        pg.slots[1],
        pg.decode_stage_k(0)?,
        pg.decode_stage_vt_all(0)?,
        pg.decode_stage_org(0)?,
        pg.decode_stage_k(1)?,
        pg.decode_stage_vt_all(1)?,
        pg.decode_stage_org(1)?,
    ];
    let page_bytes = u64::from(PF_PAGE) * u64::from(HEAD_DIM) * 2;
    let head_bytes = u64::from(KV_CHUNK) * u64::from(HEAD_DIM) * 2;
    let q_head_bytes = u64::from(v.q_rows) * u64::from(HEAD_DIM) * 2;
    let total_pages = DECODE_QUAD_CHUNKS * PF_PAGES;
    let what = format!("decode_quad(t={},l={},c0={})", v.t, layer, c0);
    Ok(session.prepare_tiled_windows_reusing(&reuse, |b| {
        let geometry = Geometry {
            rows: v.q_rows,
            live_rows: v.live_rows,
            dim: HEAD_DIM,
            cursor: (v.cursor, 1),
            origin: (pg.decode_stage_org(0)?, 64),
        };
        let mut pipe = Pipeline::new(pk, geometry, &pg.slots)?;
        let mut nodes = Vec::with_capacity(DECODE_QUAD_CHUNKS * (1 + PF_PAGES * N_KV_HEADS as usize * 4) + 1);
        let mut slot_key_readers: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        let mut slot_vt_readers: [Option<[[usize; PF_PAGES]; N_KV_HEADS as usize]>; 2] = [None, None];
        for i in 0..DECODE_QUAD_CHUNKS {
            let chunk = c0 + i;
            let slot = i % 2;
            let key_after = std::mem::take(&mut slot_key_readers[slot]);
            let vt_after = slot_vt_readers[slot].take();
            append_stage_chunk_nodes_slot(
                &mut nodes,
                b,
                pk,
                layout,
                layer,
                chunk,
                slot,
                key_after,
                vt_after.as_ref(),
            )?;
            let stage_k = pg.decode_stage_k(slot)?;
            pipe.set_origin((pg.decode_stage_org(slot)?, 64));
            let mut vt_rd = [[0usize; PF_PAGES]; N_KV_HEADS as usize];
            let mut last_two_exp = Vec::with_capacity(2);
            let mut prev_ph: Option<(usize, usize)> = None;
            for page in 0..PF_PAGES {
                for head in 0..N_KV_HEADS as usize {
                    let before = nodes.len();
                    pipe.unit(b, &mut nodes, &Unit {
                        keys: stage_k.subspan(head as u64 * head_bytes + page as u64 * page_bytes, page_bytes)?,
                        key_rows: PF_PAGE,
                        queries: q_span.subspan(head as u64 * q_head_bytes, q_head_bytes)?,
                        values_t: pg.decode_stage_vt(slot, head, page)?,
                        partial: pg.decode_partial(v.live_rows, i * PF_PAGES + page, head)?,
                        mask: ExpArgs {
                            block: v.t,
                            first_token: 0,
                            key_offset: page as u32 * PF_PAGE,
                            window: 0,
                            ring: 0,
                            tile: v.t,
                            interleaved: true,
                        },
                    })?;
                    let exp_id = nodes.len() - 1;
                    if let Some((pp, ph)) = prev_ph {
                        debug_assert_eq!(nodes.len() - before, 3);
                        vt_rd[ph][pp] = exp_id - 1;
                    }
                    if page == PF_PAGES - 1 {
                        last_two_exp.push(exp_id);
                    }
                    prev_ph = Some((page, head));
                }
            }
            if let Some((pp, ph)) = prev_ph {
                let last_pv = pipe.flush(&mut nodes).ok_or("missing final value product in quad chunk")?;
                vt_rd[ph][pp] = last_pv;
            }
            slot_key_readers[slot] = last_two_exp;
            slot_vt_readers[slot] = Some(vt_rd);
        }
        pipe.finish(&mut nodes);
        let parts = pg.decode_parts(v.live_rows, total_pages)?;
        let sums = pg.decode_sums(v.live_rows)?;
        let fold = program::fold(
            b,
            pk,
            [v.live_rows, PagesScratch::PAGE_CHANNELS, N_KV_HEADS],
            total_pages as u32,
            parts,
            sums,
            false,
        )?;
        nodes.push(Node { op: fold, after: vec![] });
        Ok(direct_trace::thin(direct_trace::edges(b, nodes, &reuse, &[], &what)?, direct_trace::skip()?))
    }).map_err(|e| format!("{what} prep: {e}"))?)
}

fn prepare_decode_pages_set(
    session: &mut DagSession,
    pk: &PageKernels<'_>,
    v: &DecodeView,
    layout: &ModelLayout,
    q_span: Span,
) -> Result<[Vec<PreparedDag>; 2]> {
    let mut sets = [Vec::with_capacity(PF_PAGES), Vec::with_capacity(PF_PAGES)];
    for (first, progs) in sets.iter_mut().enumerate() {
        for pages in 1..=PF_PAGES {
            progs.push(prepare_decode_pages_dag(session, pk, v, layout, q_span, pages, first == 1)?);
        }
    }
    Ok(sets)
}

fn prepare_decode_plan(
    session: &mut DagSession,
    bound: &Bound<'_>,
    pk: &PageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    block: bool,
) -> Result<DecodePlan> {
    let v = DecodeView::new(block, slots, layout);
    let skip = direct_trace::skip()?;
    let reuse = v.reuse(layout);
    let pg = &layout.pages;
    let n_groups = N_LAYERS / 4;

    let embed = session.prepare(|b| {
        if block {
            build_block_embed_nodes(b, bound, slots, texts, layout)
        } else {
            build_embed_nodes(b, bound, slots, texts, layout)
        }
    })?;

    let mut groups = Vec::with_capacity(n_groups);
    for g in 0..n_groups {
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
                    op: program::finish(
                        b,
                        pk,
                        [v.live_rows, PagesScratch::PAGE_CHANNELS, N_KV_HEADS],
                        HEAD_DIM,
                        pg.decode_sums(v.live_rows)?,
                        pg.decode_out(v.live_rows)?,
                    )?,
                    after: vec![],
                });
                append_decode_post_nodes(&mut nodes, b, bound, &v, texts, layout, prev_full, pg.decode_out(v.live_rows)?)?;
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
                append_decode_swa_nodes(&mut nodes, b, pk, &v, layout, l, idx)?;
                marks.push((nodes.len(), format!("layer {l} swa post")));
                append_decode_post_nodes(&mut nodes, b, bound, &v, texts, layout, l, pg.decode_swa_out(idx, v.live_rows)?)?;
                prev_tail = Some(nodes.len() - 1);
            }
            let start = nodes.len();
            marks.push((start, format!("layer {full_l} full pre")));
            append_decode_pre_nodes(&mut nodes, b, bound, &v, texts, layout, full_l)?;
            if let Some(t) = prev_tail {
                nodes[start].after.push(t);
            }
            marks.push((nodes.len(), format!("layer {full_l} chunk 0 stage")));
            append_stage_chunk_nodes(&mut nodes, b, pk, layout, full_l, 0)?;
            Ok(direct_trace::thin(direct_trace::edges(b, nodes, &reuse, &marks, &what)?, skip))
        }).map_err(|e| format!("{what} prep: {e}"))?);
    }

    let last_l = N_LAYERS - 1;
    let tail_no_readout = session.prepare_tiled_windows_reusing(&reuse, |b| {
        let mut nodes = Vec::with_capacity(24);
        nodes.push(Node {
            op: program::finish(
                b,
                pk,
                [v.live_rows, PagesScratch::PAGE_CHANNELS, N_KV_HEADS],
                HEAD_DIM,
                pg.decode_sums(v.live_rows)?,
                pg.decode_out(v.live_rows)?,
            )?,
            after: vec![],
        });
        append_decode_post_nodes(&mut nodes, b, bound, &v, texts, layout, last_l, pg.decode_out(v.live_rows)?)?;
        let what = format!("decode_tail(t={})", v.t);
        Ok(direct_trace::thin(direct_trace::edges(b, nodes, &reuse, &[], &what)?, skip))
    })?;

    let tail_readout = session.prepare_tiled_windows_reusing(&reuse, |b| {
        let mut nodes = Vec::with_capacity(32);
        nodes.push(Node {
            op: program::finish(
                b,
                pk,
                [v.live_rows, PagesScratch::PAGE_CHANNELS, N_KV_HEADS],
                HEAD_DIM,
                pg.decode_sums(v.live_rows)?,
                pg.decode_out(v.live_rows)?,
            )?,
            after: vec![],
        });
        append_decode_post_nodes(&mut nodes, b, bound, &v, texts, layout, last_l, pg.decode_out(v.live_rows)?)?;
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

    let pages = prepare_decode_pages_set(session, pk, &v, layout, v.q_grouped)?;
    let n_quads = (MAX_CHUNKS as usize - 1) / DECODE_QUAD_CHUNKS;
    let mut quad_chunks = Vec::with_capacity(n_groups);
    for g in 0..n_groups {
        let full_l = 4 * g + PF_SWA_FUSED;
        let mut layer_quads = Vec::with_capacity(n_quads);
        for q in 0..n_quads {
            let c0 = 1 + q * DECODE_QUAD_CHUNKS;
            layer_quads.push(prepare_decode_quad_dag(session, pk, &v, layout, v.q_grouped, full_l, c0)?);
        }
        quad_chunks.push(layer_quads);
    }

    Ok(DecodePlan {
        embed,
        groups,
        tail_no_readout,
        tail_readout,
        pages,
        quad_chunks,
    })
}

fn prepare_calib_dags(
    session: &mut DagSession,
    bound: &Bound<'_>,
    pk: &PageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<CalibDags> {
    let v = DecodeView::new(true, slots, layout);
    let reuse = v.reuse(layout);
    let pg = &layout.pages;
    let mut layers = Vec::with_capacity(N_LAYERS);
    for l in 0..N_LAYERS {
        if is_full_layer(l) {
            let pre = session.prepare_tiled_windows_reusing(&reuse, |b| {
                let mut nodes = Vec::with_capacity(24);
                append_decode_pre_nodes(&mut nodes, b, bound, &v, texts, layout, l)?;
                Ok(direct_trace::edges(b, nodes, &reuse, &[], &format!("calib_pre[{l}]"))?)
            })?;
            let post = session.prepare_tiled_windows_reusing(&reuse, |b| {
                let mut nodes = Vec::with_capacity(24);
                nodes.push(Node {
                    op: program::finish(
                        b,
                        pk,
                        [v.live_rows, PagesScratch::PAGE_CHANNELS, N_KV_HEADS],
                        HEAD_DIM,
                        pg.decode_sums(v.live_rows)?,
                        pg.decode_out(v.live_rows)?,
                    )?,
                    after: vec![],
                });
                append_decode_post_nodes(&mut nodes, b, bound, &v, texts, layout, l, pg.decode_out(v.live_rows)?)?;
                Ok(direct_trace::edges(b, nodes, &reuse, &[], &format!("calib_post[{l}]"))?)
            })?;
            layers.push(CalibLayer::Full { group: l / 4, pre, post });
        } else {
            let dag = session.prepare_tiled_windows_reusing(&reuse, |b| {
                let mut nodes = Vec::with_capacity(48);
                append_decode_pre_nodes(&mut nodes, b, bound, &v, texts, layout, l)?;
                append_decode_swa_nodes(&mut nodes, b, pk, &v, layout, l, 0)?;
                append_decode_post_nodes(&mut nodes, b, bound, &v, texts, layout, l, pg.decode_swa_out(0, v.live_rows)?)?;
                Ok(direct_trace::edges(b, nodes, &reuse, &[], &format!("calib_swa[{l}]"))?)
            })?;
            layers.push(CalibLayer::Swa(dag));
        }
    }
    Ok(CalibDags { layers })
}


/// Fused windowed-streaming DAGs for 512-row prefill.
pub(super) struct PrefillDags {
    pub(super) embed_dag: PreparedDag,
    /// 13 groups: each fuses 3 SWA layers (4g..4g+3) and the pre half of full layer 4g+3.
    pub(super) pf_group_pre: Vec<PreparedDag>,
    /// Per full layer and 16K cache chunk: the chunk's keys and transposed values, staged.
    pub(super) pf_stage: Vec<Vec<PreparedDag>>,
    /// Page programs over the staged chunk, `[later chunk, first chunk][pages - 1]`: the
    /// first chunk's program starts the layer's running sums, a later one adds to them.
    pub(super) pf_pages: [Vec<PreparedDag>; 2],
    /// 13 programs: the full layer's normalised output, gates and post half.
    pub(super) pf_post: Vec<PreparedDag>,
}

impl PrefillDags {
    pub(super) fn release(self, session: &mut DagSession) {
        let _ = session.release(self.embed_dag);
        let [later, first] = self.pf_pages;
        let stages = self.pf_stage.into_iter().flatten();
        for d in self.pf_group_pre.into_iter().chain(stages).chain(later).chain(first).chain(self.pf_post) {
            let _ = session.release(d);
        }
    }
}

fn pf_scratch_reuse(layout: &ModelLayout) -> Vec<Span> {
    let pf = &layout.prefill;
    let mut reuse = vec![
        pf.res_a, pf.res_b, pf.res_c, pf.nrm_a, pf.nrm_b,
        pf.q_buf, pf.kv_buf, pf.gate_buf, pf.q_grouped,
        pf.o_buf, pf.mlp_gate, pf.mlp_up, pf.mlp_act, pf.mlp_down,
    ];
    if let Some(f) = &layout.fp8 {
        reuse.extend([f.prefill.nrm_a, f.prefill.nrm_b, f.prefill.act]);
    }
    reuse.extend(layout.pages.slots);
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
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<Vec<Node>> {
    let pf = &layout.prefill;
    let args = texts.programs[slots.pf_embed].args(&[layout.embed_tokens, pf.tok_ids, pf.res_a])?;
    Ok(vec![Node {
        op: Operation::Tpc(bound.launch(b, slots.pf_embed, &args)?),
        after: vec![],
    }])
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
    let ls = &layout.layers[layer];
    let f8 = fp8_ctx(slots, layout, |l| l.prefill);
    let fp8 = f8.is_some();
    let pf = &layout.prefill;
    let (inp, _, _) = pf.layer_io(layer);
    let args = scaled_op(b, bound, texts, slots.pf_rmsnorm, f8.map(|f| f.0.pf_norm_in), [inp, ls.in_norm], ls.scale, f8_in(f8, |a| a.nrm_a, pf.nrm_a))?;
    nodes.push(Node { op: args, after: vec![] });
    for op in Dense::proj(fp8, PREFILL_ROWS, HIDDEN, Q_DIM).products([f8_in(f8, |a| a.nrm_a, pf.nrm_a), ls.q_proj, pf.q_buf])? {
        nodes.push(Node { op, after: vec![] });
    }
    for op in Dense::proj(fp8, PREFILL_ROWS, HIDDEN, 512).products([f8_in(f8, |a| a.nrm_a, pf.nrm_a), ls.kv_proj, pf.kv_buf])? {
        nodes.push(Node { op, after: vec![] });
    }
    for op in Dense::proj(fp8, PREFILL_ROWS, HIDDEN, Q_DIM).products([f8_in(f8, |a| a.nrm_a, pf.nrm_a), ls.gate_proj, pf.gate_buf])? {
        nodes.push(Node { op, after: vec![] });
    }
    let prep_slot = if is_full_layer(layer) { slots.pf_attn_prep_nope } else { slots.pf_attn_prep_rope };
    let args = texts.programs[prep_slot].args(&[
        pf.q_buf, pf.kv_buf, pf.cursors[0], layout.rope_cos, layout.rope_sin,
        pf.q_grouped, ls.k_cache, ls.v_cache,
    ])?;
    nodes.push(Node { op: Operation::Tpc(bound.launch(b, prep_slot, &args)?), after: vec![] });
    Ok(())
}

/// Query rows of sub-block `s` for KV head `head`: `[PF_M_ATTN x HEAD_DIM]` bf16.
fn pf_unit_queries(pf: &PrefillScratch, s: usize, head: usize) -> Result<Span> {
    let bytes = u64::from(PF_M_ATTN) * u64::from(HEAD_DIM) * 2;
    Ok(pf.q_sub(s)?.subspan(head as u64 * bytes, bytes)?)
}

/// The eight F32 gates of a layer's normalised attention output.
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
    let f8 = fp8_ctx(slots, layout, |l| l.prefill);
    for s in 0..PF_SUBS {
        let op = scaled_op(
            b,
            bound,
            texts,
            slots.pf_attn_gate_f32,
            f8.map(|f| f.0.pf_attn_gate_f32),
            [PagesScratch::gate_in(out, s)?, layout.prefill.gate_sub(s)?],
            layout.layers[layer].scale,
            gated(s)?,
        )?;
        nodes.push(Node { op, after: vec![] });
    }
    Ok(())
}

/// Sliding-window attention of one SWA layer over its ring: the ring's keys in the value
/// cache's row order, the transposed values, sixteen units, the normalised output and gates.
#[allow(clippy::too_many_arguments)]
fn append_pf_swa_nodes(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    pk: &PageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
    layer_in_group: usize,
) -> Result<()> {
    let ls = &layout.layers[layer];
    let pf = &layout.prefill;
    let pg = &layout.pages;
    let head_bytes = u64::from(SWA_RING) * u64::from(HEAD_DIM) * 2;
    let staged = pg.swa_k[layer_in_group];
    let sums = pg.swa_sums[layer_in_group];
    let out = pg.swa_out[layer_in_group];
    nodes.push(Node {
        op: program::stage_keys(
            b,
            pk,
            [HEAD_DIM, SWA_RING, N_KV_HEADS],
            ls.k_cache,
            layout.chunk_starts[0],
            staged,
            pg.swa_org[layer_in_group],
        )?,
        after: vec![],
    });
    for head in 0..N_KV_HEADS as usize {
        let values = ls.v_cache.subspan(head as u64 * head_bytes, head_bytes)?;
        let op = program::transpose_values(HEAD_DIM, SWA_RING, pg.identity, values, pg.swa_vt(layer_in_group, head)?)?;
        nodes.push(Node { op, after: vec![] });
    }
    // A ring unit reads no origin: its rows are ring slots.
    let geometry = Geometry {
        rows: PF_M_ATTN,
        live_rows: PF_M_ATTN,
        dim: HEAD_DIM,
        cursor: (pf.cursors[0], 1),
        origin: (pf.cursors[0], 1),
    };
    let mut pipe = Pipeline::new(pk, geometry, &pg.slots)?;
    for s in 0..PF_SUBS {
        for head in 0..N_KV_HEADS as usize {
            let unit = s as u64 * u64::from(N_KV_HEADS) + head as u64;
            pipe.unit(b, nodes, &Unit {
                keys: staged.subspan(head as u64 * head_bytes, head_bytes)?,
                key_rows: SWA_RING,
                queries: pf_unit_queries(pf, s, head)?,
                values_t: pg.swa_vt(layer_in_group, head)?,
                partial: sums.subspan(unit * PagesScratch::RING_PARTIAL_BYTES, PagesScratch::RING_PARTIAL_BYTES)?,
                mask: ExpArgs {
                    block: PF_SUB,
                    first_token: s as u32 * PF_SUB,
                    key_offset: 0,
                    window: SLIDING_WINDOW,
                    ring: SWA_RING,
                    tile: PREFILL_ROWS,
                    interleaved: true,
                },
            })?;
        }
    }
    pipe.finish(nodes);
    nodes.push(Node { op: program::finish(b, pk, [PF_M_ATTN, PagesScratch::RING_CHANNELS, PF_UNITS], HEAD_DIM, sums, out)?, after: vec![] });
    append_pf_gate_nodes(nodes, b, bound, slots, texts, layout, layer, out, |s| match &layout.fp8 {
        Some(f) => f.pf_ao_swa_sub_slot(layer_in_group, s),
        None => pf.ao_swa_sub_slot(layer_in_group, s),
    })
}

fn append_pf_post_nodes(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
    ao_in: Span,
) -> Result<()> {
    let ls = &layout.layers[layer];
    let f8 = fp8_ctx(slots, layout, |l| l.prefill);
    let fp8 = f8.is_some();
    let pf = &layout.prefill;
    let (inp, mid, out) = pf.layer_io(layer);
    for op in Dense::proj(fp8, PREFILL_ROWS, Q_DIM, HIDDEN).products([ao_in, ls.o_proj, pf.o_buf])? {
        nodes.push(Node { op, after: vec![] });
    }
    let a1 = texts.programs[slots.pf_post_norm_add].args(&[pf.o_buf, ls.post_attn_norm, inp, mid])?;
    nodes.push(Node { op: Operation::Tpc(bound.launch(b, slots.pf_post_norm_add, &a1)?), after: vec![] });
    let a2 = scaled_op(b, bound, texts, slots.pf_rmsnorm, f8.map(|f| f.0.pf_norm_mlp), [mid, ls.pre_ff_norm], ls.scale, f8_in(f8, |a| a.nrm_b, pf.nrm_b))?;
    nodes.push(Node { op: a2, after: vec![] });
    for op in Dense::proj(fp8, PREFILL_ROWS, HIDDEN, INTER).products([f8_in(f8, |a| a.nrm_b, pf.nrm_b), ls.mlp_gate, pf.mlp_gate])? {
        nodes.push(Node { op, after: vec![] });
    }
    for op in Dense::proj(fp8, PREFILL_ROWS, HIDDEN, INTER).products([f8_in(f8, |a| a.nrm_b, pf.nrm_b), ls.mlp_up, pf.mlp_up])? {
        nodes.push(Node { op, after: vec![] });
    }
    let a3 = scaled_op(b, bound, texts, slots.pf_swiglu, f8.map(|f| f.0.pf_swiglu), [pf.mlp_gate, pf.mlp_up], ls.scale, f8_in(f8, |a| a.act, pf.mlp_act))?;
    nodes.push(Node { op: a3, after: vec![] });
    for op in Dense::proj(fp8, PREFILL_ROWS, INTER, HIDDEN).products([f8_in(f8, |a| a.act, pf.mlp_act), ls.mlp_down, pf.mlp_down])? {
        nodes.push(Node { op, after: vec![] });
    }
    let a4 = texts.programs[slots.pf_post_norm_add].args(&[pf.mlp_down, ls.post_ff_norm, mid, out])?;
    nodes.push(Node { op: Operation::Tpc(bound.launch(b, slots.pf_post_norm_add, &a4)?), after: vec![] });
    if let Some(tap_idx) = TAP_LAYERS.iter().position(|&l| l == layer) {
        let slice_bytes = u64::from(HIDDEN) * u64::from(PREFILL_ROWS) * 2;
        let dst = pf.taps_cat.subspan(tap_idx as u64 * slice_bytes, slice_bytes)?;
        let a5 = texts.programs[slots.pf_copy].args(&[out, dst])?;
        nodes.push(Node { op: Operation::Tpc(bound.launch(b, slots.pf_copy, &a5)?), after: vec![] });
    }
    Ok(())
}

/// One page program over the staged chunk: `pages` pages of sixteen units each, then their
/// partial products added to the layer's running sums (`first`: the sums start here).
fn prepare_pf_pages_dag(
    session: &mut DagSession,
    pk: &PageKernels<'_>,
    layout: &ModelLayout,
    pages: usize,
    first: bool,
) -> Result<PreparedDag> {
    let pf = &layout.prefill;
    let pg = &layout.pages;
    let reuse = pg.slots.to_vec();
    let page_bytes = u64::from(PF_PAGE) * u64::from(HEAD_DIM) * 2;
    let head_bytes = u64::from(KV_CHUNK) * u64::from(HEAD_DIM) * 2;
    let what = format!("pf_pages({pages},{first})");
    Ok(session.prepare_tiled_windows_reusing(&reuse, |b| {
        let geometry = Geometry {
            rows: PF_M_ATTN,
            live_rows: PF_M_ATTN,
            dim: HEAD_DIM,
            cursor: (pf.cursors[0], 1),
            origin: (pg.stage_org, 64),
        };
        let mut pipe = Pipeline::new(pk, geometry, &pg.slots)?;
        let mut nodes = Vec::with_capacity(pages * PF_UNITS as usize * 3 + 1);
        for page in 0..pages {
            for s in 0..PF_SUBS {
                for head in 0..N_KV_HEADS as usize {
                    pipe.unit(b, &mut nodes, &Unit {
                        keys: pg.stage_k.subspan(head as u64 * head_bytes + page as u64 * page_bytes, page_bytes)?,
                        key_rows: PF_PAGE,
                        queries: pf_unit_queries(pf, s, head)?,
                        values_t: pg.stage_vt(head, page)?,
                        partial: pg.partial(page, s as u32 * N_KV_HEADS + head as u32)?,
                        mask: ExpArgs {
                            block: PF_SUB,
                            first_token: s as u32 * PF_SUB,
                            key_offset: page as u32 * PF_PAGE,
                            window: 0,
                            ring: 0,
                            tile: PREFILL_ROWS,
                            interleaved: true,
                        },
                    })?;
                }
            }
        }
        pipe.finish(&mut nodes);
        let parts = pg.partials.subspan(0, pages as u64 * u64::from(PF_UNITS) * PagesScratch::PARTIAL_BYTES)?;
        let fold = program::fold(b, pk, [PF_M_ATTN, PagesScratch::PAGE_CHANNELS, PF_UNITS], pages as u32, parts, pg.sums, first)?;
        nodes.push(Node { op: fold, after: vec![] });
        Ok(direct_trace::thin(direct_trace::edges(b, nodes, &reuse, &[], &what)?, direct_trace::skip()?))
    }).map_err(|e| format!("{what} prep: {e}"))?)
}

/// Per full layer and cache chunk: the chunk's keys in the value cache's row order and the
/// transposed values of its pages, written to the shared staging buffers of the page programs.
fn prepare_pf_stage_dags(session: &mut DagSession, pk: &PageKernels<'_>, layout: &ModelLayout) -> Result<Vec<Vec<PreparedDag>>> {
    let mut all = Vec::with_capacity(N_LAYERS / 4);
    for l in (0..N_LAYERS).filter(|&l| is_full_layer(l)) {
        let mut stages = Vec::with_capacity(MAX_CHUNKS as usize);
        for c in 0..MAX_CHUNKS as usize {
            stages.push(session.prepare_tiled_windows_reusing(&[], |b| {
                let mut nodes = Vec::with_capacity(1 + N_KV_HEADS as usize * PF_PAGES);
                append_stage_chunk_nodes(&mut nodes, b, pk, layout, l, c)?;
                Ok(direct_trace::thin(direct_trace::edges(b, nodes, &[], &[], &format!("pf_stage[{l},{c}]"))?, direct_trace::skip()?))
            }).map_err(|e| format!("pf_stage[{l},{c}] prep: {e}"))?);
        }
        all.push(stages);
    }
    Ok(all)
}

fn prepare_prefill_dags(
    session: &mut DagSession,
    bound: &Bound<'_>,
    pk: &PageKernels<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<PrefillDags> {
    let embed_dag = session.prepare(|b| build_pf_embed_nodes(b, bound, slots, texts, layout))?;
    let skip = direct_trace::skip()?;
    let pf_reuse = pf_scratch_reuse(layout);
    let n_groups = N_LAYERS / 4;
    let pf = &layout.prefill;
    let pg = &layout.pages;

    let mut pf_group_pre = Vec::with_capacity(n_groups);
    let mut pf_post = Vec::with_capacity(n_groups);
    for g in 0..n_groups {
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
                append_pf_swa_nodes(&mut nodes, b, bound, pk, slots, texts, layout, l, idx)?;
                let ao_in = layout.fp8.map_or(pf.ao_flat_swa[idx], |f| f.pf_ao_swa[idx]);
                marks.push((nodes.len(), format!("layer {l} output and MLP")));
                append_pf_post_nodes(&mut nodes, b, bound, slots, texts, layout, l, ao_in)?;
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
            nodes.push(Node { op: program::finish(b, pk, [PF_M_ATTN, PagesScratch::PAGE_CHANNELS, PF_UNITS], HEAD_DIM, pg.sums, pg.out)?, after: vec![] });
            let mut marks = vec![(0, "the attention finish".to_string()), (1, "the attention gate".to_string())];
            append_pf_gate_nodes(&mut nodes, b, bound, slots, texts, layout, full_l, pg.out, |s| match &layout.fp8 {
                Some(f) => f.pf_ao_sub(s),
                None => pf.ao_sub(s),
            })?;
            marks.push((nodes.len(), "the output and MLP".to_string()));
            append_pf_post_nodes(&mut nodes, b, bound, slots, texts, layout, full_l, pf_ao_in)?;
            Ok(direct_trace::thin(direct_trace::edges(b, nodes, &pf_reuse, &marks, &format!("pf_post[{g}]"))?, skip))
        }).map_err(|e| format!("pf_post[{g}] prep: {e}"))?);
    }

    let pf_stage = prepare_pf_stage_dags(session, pk, layout)?;
    let mut pf_pages = [Vec::with_capacity(PF_PAGES), Vec::with_capacity(PF_PAGES)];
    for (first, programs) in pf_pages.iter_mut().enumerate() {
        for pages in 1..=PF_PAGES {
            programs.push(prepare_pf_pages_dag(session, pk, layout, pages, first == 1)?);
        }
    }

    Ok(PrefillDags { embed_dag, pf_group_pre, pf_stage, pf_pages, pf_post })
}

/// Pages of chunk `chunk` that a tile ending at position `end` (exclusive) attends.
// TODO(rusty-bends-overhaul): prove the page programs of a tile cover every key up to the
// tile's end exactly once: chunk c takes pages min(PF_PAGES, ceil(end / PF_PAGE) - c * PF_PAGES).
fn pf_chunk_pages(end: u32, chunk: usize) -> usize {
    (end.div_ceil(PF_PAGE) as usize).saturating_sub(chunk * PF_PAGES).min(PF_PAGES)
}

/// The programs of one 512-row prefill tile at `base`, in order, with a short kind name.
fn pf_programs<'a>(pfd: &'a PrefillDags, base: u32) -> Vec<(&'static str, &'a PreparedDag)> {
    let mut v = vec![("embed", &pfd.embed_dag)];
    let end = base + PREFILL_ROWS;
    for g in 0..pfd.pf_group_pre.len() {
        v.push(("pre", &pfd.pf_group_pre[g]));
        for (c, stage) in pfd.pf_stage[g].iter().enumerate() {
            let pages = pf_chunk_pages(end, c);
            if pages == 0 {
                break;
            }
            v.push(("stage", stage));
            v.push(("pages", &pfd.pf_pages[usize::from(c == 0)][pages - 1]));
        }
        v.push(("post", &pfd.pf_post[g]));
    }
    v
}

pub(super) struct DraftDags {
    pub(super) ctx_whole: PreparedDag,
    pub(super) pf_ctx_whole: PreparedDag,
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
    pub(super) draft_dags: Option<DraftDags>,
    /// The shared readers of this owner's steps, when the load asked for any.
    taps: Option<Taps>,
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
}

impl EmbedRows {
    pub(super) fn at(&self, pos: u32) -> Option<&[u16]> {
        let i = self.positions.binary_search(&pos).ok()?;
        let h = HIDDEN as usize;
        Some(&self.rows[i * h..(i + 1) * h])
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
            false,
            false,
            false,
            true,
            super::spec::DraftLogitScale::default(),
            None,
            Tapping::none(),
            live,
        )
    }

    /// `with_block`: prepare the 16-row block verifier (its scratch is part of
    /// every layout). `with_draft`: also lay out and prepare the DFlash2 drafter.
    /// `for_calibrate`: also prepare per-layer block DAGs for FP8 calibration.
    // TODO(rusty-bends-overhaul): prove a drafter is never prepared without the block
    // verifier, and that the block programs touch no drafter span.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn open_and_load_mode(
        model_dir: &Path,
        kernels_dir: &Path,
        h6_path: &Path,
        spec: &ModelSpec,
        with_block: bool,
        with_draft: bool,
        for_calibrate: bool,
        draft_scale: super::spec::DraftLogitScale,
        fp8_files: Option<&Fp8Files>,
        tapping: Tapping<'_>,
        live: &crate::live_report::LiveReporter,
    ) -> Result<Self> {
        Self::open_and_load_inner(
            model_dir,
            kernels_dir,
            h6_path,
            spec,
            with_block,
            with_draft,
            for_calibrate,
            false,
            draft_scale,
            fp8_files,
            tapping,
            live,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_and_load_inner(
        model_dir: &Path,
        kernels_dir: &Path,
        h6_path: &Path,
        spec: &ModelSpec,
        with_block: bool,
        with_draft: bool,
        for_calibrate: bool,
        retain_for_verify: bool,
        draft_scale: super::spec::DraftLogitScale,
        fp8_files: Option<&Fp8Files>,
        tapping: Tapping<'_>,
        live: &crate::live_report::LiveReporter,
    ) -> Result<Self> {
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
        let mut slots = Slots::load_all(&mut texts, kernels_dir)?;
        let page_texts = PageTexts::load(kernels_dir)?;
        let select_texts = if with_draft {
            Some(SelectTexts::load(kernels_dir)?)
        } else {
            None
        };
        if fp8 {
            slots.fp8 = Some(super::catalog::Fp8Slots::load_all(&mut texts, kernels_dir)?);
        }

        // TODO(rusty-bends-overhaul): the arena is the tapped layout plus the
        // readers' workspace, and the layout is allocated first, in one piece.
        let retain = tapping
            .plan
            .as_ref()
            .map(super::taps::retain)
            .or_else(|| retain_for_verify.then_some(super::layout::Retain { query: None }));
        let req_hbm = ModelLayout::required_hbm_bytes_with(with_draft, fp8, retain);
        let tap_bytes = super::taps::workspace_bytes(tapping.plan.as_ref())?;
        let config = crate::engine::direct_owner::stock_config(req_hbm + tap_bytes)?;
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
            ModelLayout::build_with(hbm.address(), hbm.bytes(), with_draft, fp8, retain)?;
        // Single 44.5 MiB SRAM pool aliased across disjoint DAGs:
        // - Dense T=512 A-operands: nrm_a (6.5M) + nrm_b (6.5M) + mlp_act (19.5M) + ao_flat_swa[0..3] (12.0M) = 44.5 MiB.
        // - Prefill 4K SRAM FA2 (disjoint DAG): BF16 scores (16M) + probs (16M) + pv (0.5M) = 32.5 MiB.
        // With FP8 weights the dense A operands are the FP8 buffers (half the bytes: 22.25 MiB).
        {
            let (sz_nrm, sz_act, sz_ao) = match &layout.fp8 {
                Some(f) => (f.prefill.nrm_a.bytes(), f.prefill.act.bytes(), f.prefill.ao.bytes()),
                None => (
                    layout.prefill.nrm_a.bytes(),
                    layout.prefill.mlp_act.bytes(),
                    layout.prefill.ao_flat.bytes(),
                ),
            };
            let dense_sram = sz_nrm * 2 + sz_act + sz_ao * 3;
            let total_sram = dense_sram;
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
            } else {
                layout.prefill.nrm_a = take(sz_nrm)?;
                layout.prefill.nrm_b = take(sz_nrm)?;
                layout.prefill.mlp_act = take(sz_act)?;
                layout.prefill.ao_flat_swa[0] = take(sz_ao)?;
                layout.prefill.ao_flat_swa[1] = take(sz_ao)?;
                layout.prefill.ao_flat_swa[2] = take(sz_ao)?;
                layout.prefill.ao_flat = layout.prefill.ao_flat_swa[0];
            }
        }

        let bound = texts.stage(|_, k| {
            let h = session.stage_kernel(&k)?;
            Ok((h, k))
        })?;
        let page_kernels = page_texts.stage(&mut session)?;
        let select_kernels = match select_texts.as_ref() {
            Some(st) => Some(st.stage(&mut session)?),
            None => None,
        };

        // Zero T=1 and T=16 padded query buffers once so inactive rows (16..512 / 256..512) stay 0.0.
        let q_zeros = vec![0u8; layout.scratch.q_grouped.bytes() as usize];
        session.upload_range(hbm, layout.offset(layout.scratch.q_grouped), &q_zeros)?;
        session.upload_range(hbm, layout.offset(layout.block.q_grouped), &q_zeros)?;

        live.set_phase("loading", "preparing Direct-SCAL programs");
        let readout_dag = session
            .prepare_tiled_mixed_pipeline(|b| build_readout_nodes(b, &bound, slots, &texts, &layout))?;
        let t1_plan = prepare_decode_plan(&mut session, &bound, &page_kernels, slots, &texts, &layout, false)?;
        let fp_t1 = session.command_footprint();
        eprintln!(
            "[mg-direct] T=1 fused DAGs ready (cmd_pages={}, free_pages={}, kernels={})",
            fp_t1.command_pages,
            session.free_command_pages(),
            fp_t1.kernel_windows
        );
        let block_plan = if with_block {
            Some(prepare_decode_plan(&mut session, &bound, &page_kernels, slots, &texts, &layout, true)?)
        } else {
            None
        };
        let calib_dags = if for_calibrate {
            Some(prepare_calib_dags(&mut session, &bound, &page_kernels, slots, &texts, &layout)?)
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
        let prefill_dags = prepare_prefill_dags(&mut session, &bound, &page_kernels, slots, &texts, &layout)?;
        let fp_pf = session.command_footprint();
        eprintln!(
            "[mg-direct] prefill-512 DAGs ready (cmd_pages={}, free_pages={})",
            fp_pf.command_pages,
            session.free_command_pages()
        );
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
        // The readers are authenticated and configured before a weight is
        // uploaded, so a refused tap costs no load.
        let taps = match tapping.plan {
            Some(plan) => {
                if let Some(lease) = tapping.lease {
                    lease.before_program()?;
                }
                Some(super::taps::bind(plan, &layout, hbm, &mut session, &arcs, with_block)?)
            }
            None => None,
        };
        eprintln!("[mg-direct] uploading weights...");
        live.set_phase("loading", "uploading Muse Glimmer weights");

        // A timing run with an engine class left out computes nothing: it needs no weights.
        let timing_only = direct_trace::skip()?.is_some();
        let store = SafetensorsStore::open(model_dir)?;
        let t_up = std::time::Instant::now();
        if !timing_only {
            upload_all_weights(&mut session, hbm, &layout, &store, spec, fp8_files, live)?;
        }
        if fp8 {
            eprintln!(
                "[mg-direct] FP8 dense weights quantised and uploaded in {:.1} s",
                t_up.elapsed().as_secs_f64()
            );
        }
        eprintln!("[mg-direct] weights uploaded");

        let mut model = Self {
            session,
            hbm,
            layout,
            t1_plan,
            readout_dag,
            block_plan,
            calib_dags,
            prefill_dags,
            draft_dags,
            taps,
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
            Some(taps) => taps.beside(|| direct_trace::run_marked(session, seq, false, what))??,
            None => direct_trace::run_marked(session, seq, false, what)?,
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
        let end = verifier_end(base)?;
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
            for &(row, row_data) in embeds {
                if row as usize >= ROWS as usize || row_data.len() != HIDDEN as usize {
                    return Err("vision embedding row does not match the block layout".into());
                }
                let bytes: Vec<u8> = row_data.iter().flat_map(|v| v.to_le_bytes()).collect();
                let off = self.layout.offset(sc.res_a) + u64::from(row) * u64::from(HIDDEN) * 2;
                self.session.upload_range(self.hbm, off, &bytes)?;
            }
        }
        let mut seq = Vec::with_capacity(64);
        plan.append(end, embeds.is_empty(), readout, &self.prefill_dags.pf_stage, &mut seq);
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
        cal: &mut ActCalibrator,
    ) -> Result<()> {
        if self.layout.fp8.is_some() {
            return Err("FP8 calibration measures the BF16 weights".into());
        }
        let end = verifier_end(base)?;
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
        for &(row, row_data) in embeds {
            if row as usize >= ROWS as usize || row_data.len() != HIDDEN as usize {
                return Err("vision embedding row does not match the block layout".into());
            }
            let bytes: Vec<u8> = row_data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let off = self.layout.offset(sc.res_a) + u64::from(row) * u64::from(HIDDEN) * 2;
            self.session.upload_range(self.hbm, off, &bytes)?;
        }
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
                    for (c, stage) in self.prefill_dags.pf_stage[*group].iter().enumerate() {
                        let pc = pf_chunk_pages(end, c);
                        if pc == 0 {
                            break;
                        }
                        seq.push(stage);
                        seq.push(&plan.pages[usize::from(c == 0)][pc - 1]);
                    }
                    seq.push(post);
                }
            }
            self.session.run_sequence(&seq)?;
            for ((site, width), span) in site_widths(spec, l).into_iter().zip(sites) {
                if span.bytes() != width * u64::from(ROWS) * 2 {
                    return Err(format!("calibration site {site} is not {width} features wide").into());
                }
                let bytes = self.session.download_range(
                    self.hbm,
                    self.layout.offset(span),
                    width * valid as u64 * 2,
                )?;
                cal.observe_bytes(&format!("L{l}_{site}"), &bytes);
            }
        }
        if let Some(site) = cal.non_finite_site() {
            return Err(format!("the BF16 pass left a NaN or infinite activation at site {site}").into());
        }
        cal.add_rows(valid as u64);
        Ok(())
    }

    pub(super) fn block_argmax(&mut self) -> Result<[u32; ROWS as usize]> {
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
        let pf = &self.layout.prefill;
        let mut ids = [0u8; PREFILL_ROWS as usize * 4];
        for (i, &t) in tokens.iter().enumerate() {
            ids[i * 4..(i + 1) * 4].copy_from_slice(&(t as i32).to_le_bytes());
        }
        self.session
            .upload_range(self.hbm, self.layout.offset(pf.tok_ids), &ids)?;
        // Every prompt kernel takes the tile's first position and its own offset in the tile.
        self.session.upload_range(self.hbm, self.layout.offset(pf.cursors[0]), &(base as i32).to_le_bytes())?;
        if !embeds.is_empty() {
            self.session.run_sequence(&[&self.prefill_dags.embed_dag])?;
            for &(row, row_data) in embeds {
                if row as usize >= PREFILL_ROWS as usize || row_data.len() != HIDDEN as usize {
                    return Err("vision embedding row does not match prefill-256 layout".into());
                }
                let bytes: Vec<u8> = row_data.iter().flat_map(|v| v.to_le_bytes()).collect();
                let off = self.layout.offset(pf.res_a) + u64::from(row) * u64::from(HIDDEN) * 2;
                self.session.upload_range(self.hbm, off, &bytes)?;
            }
        }
        let skip = usize::from(!embeds.is_empty());
        for (_, dag) in pf_programs(&self.prefill_dags, base).into_iter().skip(skip) {
            self.session.run_streamed(dag)?;
        }
        Ok(())
    }

    /// Time breakdown of single prefill tiles at the given bases (`GAUDIUM_MG_PF_PROF`).
    /// Runs before any request: every tile executes on whatever the caches hold, which does
    /// not change the timing, and a prompt overwrites the rows it leaves behind.
    pub(super) fn profile_prefill(&mut self, bases: &[u32]) -> Result<()> {
        use crate::engine::direct_trace::{capture, Split};
        use std::collections::BTreeMap;
        let tokens = [1u32; PREFILL_ROWS as usize];
        for &base in bases {
            if !base.is_multiple_of(PREFILL_ROWS) || base > MAX_CTX - PREFILL_ROWS {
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
        }
        Ok(())
    }

    pub(super) fn prefill_readout_row(&mut self, row: usize, pick: super::sample::Choice, pos: u32) -> Result<u32> {
        let row_bytes = (HIDDEN as usize * 2) as u64;
        let src_off = self.layout.offset(self.layout.prefill.final_residual()) + row as u64 * row_bytes;
        let hidden = self.session.download_range(self.hbm, src_off, row_bytes)?;
        let dst_off = self.layout.offset(self.layout.scratch.final_residual());
        self.tap_rewrite();
        self.session.upload_range(self.hbm, dst_off, &hidden)?;
        self.session.run_sequence(&[&self.readout_dag])?;
        self.pick_logits(pick, pos)
    }

    pub(super) fn pick_logits(&mut self, pick: super::sample::Choice, pos: u32) -> Result<u32> {
        if !pick.sampled() {
            return Ok(self.argmax_logits()?.0);
        }
        let off = self.layout.offset(self.layout.scratch.logits_out);
        let raw = self.session.download_range(self.hbm, off, (VOCAB * 2) as u64)?;
        pick.draw(&raw, pos)
    }

    // TODO(rusty-bends-overhaul): stride over whole padded rows, but
    // only expose the vocabulary to the target sampler.
    pub(super) fn pick_block_row(&mut self, row: usize, pick: super::sample::Choice, pos: u32) -> Result<u32> {
        if row >= ROWS as usize {
            return Err("Muse Glimmer target row exceeds block".into());
        }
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
        let end = pos.checked_add(1).filter(|&e| e <= MAX_CTX)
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
        self.t1_plan.append(end, embed.is_none(), need_logits, &self.prefill_dags.pf_stage, &mut seq);
        Self::run_beside(self.taps.as_mut(), &mut self.session, &seq, "one-row step")
    }

    pub(super) fn read_layer_output_bf16(&mut self, layer: usize) -> Result<Vec<u8>> {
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
        let bytes = self.session.download_range(
            self.hbm,
            self.layout.offset(self.layout.scratch.logits_out),
            (VOCAB * 2) as u64,
        )?;
        Ok(bytes.as_chunks::<2>().0.iter().map(|b| u16::from_le_bytes(*b)).collect())
    }

    pub(super) fn argmax_logits(&mut self) -> Result<(u32, f32)> {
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
        if let Some(dd) = self.draft_dags.take() {
            let _ = self.session.release(dd.ctx_whole);
            let _ = self.session.release(dd.pf_ctx_whole);
            let _ = self.session.release(dd.draft_whole);
        }
        self.session.close()?;
        Ok(taps.transpose()?.map_or((), |_| ()))
    }
}

#[cfg(test)]
mod exact_tests {
    use super::*;

    #[test]
    fn page_programs_cover_every_key_of_a_tile_once() {
        let chunks = MAX_CHUNKS as usize;
        // tile starts on and off the 512 grid, around page and chunk edges, and at the end
        let mut bases: Vec<u32> = (0..80).map(|t| t * PREFILL_ROWS).collect();
        bases.extend([1, 100, 3583, 3585, 4095, 16383, 16385, 65535, 500_000, MAX_CTX - PREFILL_ROWS]);
        for base in bases {
            let end = base + PREFILL_ROWS;
            let pages: Vec<usize> = (0..chunks).map(|c| pf_chunk_pages(end, c)).collect();
            let used = pages.iter().take_while(|&&p| p > 0).count();
            // chunks in order with no gap, every used chunk but the last one whole
            assert!(pages[used..].iter().all(|&p| p == 0), "base {base}");
            assert!(pages[..used - 1].iter().all(|&p| p == PF_PAGES), "base {base}");
            // the pages reach the tile's last row and stop within a page of it
            let keys = pages.iter().sum::<usize>() as u64 * u64::from(PF_PAGE);
            assert!(keys >= u64::from(end) && keys < u64::from(end) + u64::from(PF_PAGE), "base {base}");
            // the staged chunk holds every page a program reads
            assert!(pages.iter().all(|&p| p * PF_PAGE as usize <= KV_CHUNK as usize));
        }
    }

    #[test]
    fn page_scratch_matches_the_units_it_serves() {
        let l = ModelLayout::build_mode(0x1001_6000_8000_0000, 256 << 30, false, false).unwrap();
        let pg = &l.pages;
        let units = u64::from(PF_UNITS);
        assert_eq!(PF_UNITS, 16);
        assert_eq!(pg.sums.bytes(), units * PagesScratch::PARTIAL_BYTES);
        assert_eq!(pg.partials.bytes(), PF_PAGES as u64 * pg.sums.bytes());
        assert_eq!(pg.out.bytes(), units * u64::from(PF_M_ATTN) * u64::from(HEAD_DIM) * 4);
        assert_eq!(pg.stage_k.bytes(), l.layers[3].k_chunk(0).unwrap().bytes());
        // the last partial of the last page ends the buffer; gate inputs tile the output
        let last = pg.partial(PF_PAGES - 1, PF_UNITS - 1).unwrap();
        assert_eq!(last.address() + last.bytes(), pg.partials.address() + pg.partials.bytes());
        assert!(pg.partial(PF_PAGES, 0).is_err());
        let g = PagesScratch::gate_in(pg.out, PF_SUBS - 1).unwrap();
        assert_eq!(g.address() + g.bytes(), pg.out.address() + pg.out.bytes());
        // a partial is the head's channels and one row of sums for each box of its weights
        assert_eq!(PagesScratch::PAGE_CHANNELS, HEAD_DIM + crate::engine::direct_pages::kernels::sum_rows(PF_PAGE));
        assert_eq!(PagesScratch::RING_CHANNELS, HEAD_DIM + crate::engine::direct_pages::kernels::sum_rows(SWA_RING));
        for s in pg.swa_sums {
            assert_eq!(s.bytes(), units * PagesScratch::RING_PARTIAL_BYTES);
        }
        // every transposed value block is distinct and exactly its values
        let ops = pg.value_operands().unwrap();
        assert_eq!(ops.len(), 2 * (PF_PAGES + PF_SWA_FUSED));
        for (i, (a, keys)) in ops.iter().enumerate() {
            assert_eq!(a.bytes(), u64::from(HEAD_DIM) * u64::from(*keys) * 2);
            assert!(ops[..i].iter().all(|(b, _)| !a.overlaps(*b)));
        }
        assert!(pg.stage_vt(2, 0).is_err() && pg.stage_vt(0, PF_PAGES).is_err() && pg.swa_vt(0, 2).is_err());
        for (i, s) in pg.slots.iter().enumerate() {
            assert_eq!(s.bytes(), PagesScratch::PAGE_SLOT_BYTES);
            assert!(s.bytes() >= u64::from(SWA_RING) * u64::from(PF_M_ATTN) * 2);
            assert!(pg.slots[..i].iter().all(|o| !o.overlaps(*s)));
        }
    }

    #[test]
    fn verifier_never_skips_a_visible_page_or_reads_beyond_the_target() {
        for end in (PF_PAGE..=MAX_CTX).step_by(PF_PAGE as usize) {
            let chunk = ((end - 1) / KV_CHUNK) as usize;
            let pages = pf_chunk_pages(verifier_end(end - ROWS).unwrap(), chunk);
            assert_eq!(pages, (((end - 1) % KV_CHUNK) / PF_PAGE) as usize + 1);
            if end < MAX_CTX {
                let next_end = verifier_end(end - ROWS + 1).unwrap();
                let next_chunk = ((next_end - 1) / KV_CHUNK) as usize;
                assert!(pf_chunk_pages(next_end, next_chunk) >= 1);
            }
        }
        assert!(verifier_end(MAX_CTX - ROWS + 1).is_err());
        assert!(verifier_end(u32::MAX).is_err());
    }
}

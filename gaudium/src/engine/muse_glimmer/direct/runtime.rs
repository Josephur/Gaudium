//! Direct-SCAL session lifecycle, weight upload, DAG compilation, and single-token / block execution
//! for Muse Glimmer 1.5 30B (up to 1,048,576 context via 16,384-key online-softmax chunks).
use super::{
    abi::{Bound, Slot, Texts},
    catalog::{Fp8Slots, Slots},
    layout::{
        ChunkScratch, Fp8Acts, Fp8Layout, ModelLayout, OnlineAccums, PagesScratch, PrefillScratch, PAIR_SLOTS, PF_PAGE,
        PF_PAGES, PF_SWA_FUSED, PF_UNITS,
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

/// Three shared online-softmax compute DAGs operating on `layout.stage_{k,v0,v1,cs}`:
/// reused across all 13 global layers x 64 chunks (1,048,576 context), keeping total
/// command memory under ~20 MiB for both T=1 and T=16 simultaneously.
pub(super) struct SharedChunkDags {
    /// Chunk 0 (`first=1`, dummy C(2) -> A(0)).
    pub(super) first: PreparedDag,
    /// Odd chunks `1, 3, ..., 63` (`first=0`, A(0) -> B(1)).
    pub(super) merge_ab: PreparedDag,
    /// Even chunks `2, 4, ..., 62` (`first=0`, B(1) -> A(0)).
    pub(super) merge_ba: PreparedDag,
}

impl SharedChunkDags {
    pub(super) fn release(self, session: &mut DagSession) {
        let _ = session.release(self.first);
        let _ = session.release(self.merge_ab);
        let _ = session.release(self.merge_ba);
    }
}

/// Prepared DAG schedule for one transformer layer (T=1 or T=16).
pub(super) enum LayerPlan {
    Swa(PreparedDag),
    Full {
        /// Index into `ResidentModel::stage_dags` (`0..13`).
        full_idx: usize,
        pre: PreparedDag,
        /// Post-attention + MLP reading final accumulator `A` (`accum.o[0]`).
        post_a: PreparedDag,
        /// Post-attention + MLP reading final accumulator `B` (`accum.o[1]`).
        post_b: PreparedDag,
        /// Chunk programs reading this layer's kept query block, when it
        /// keeps one for the taps. Otherwise the layer uses the shared ones.
        own: Option<SharedChunkDags>,
    },
}

impl LayerPlan {
    /// Append only the prepared DAGs needed for `active_chunks` (`1..=64`).
    pub(super) fn append<'a>(
        &'a self,
        active_chunks: usize,
        shared: &'a SharedChunkDags,
        stage_dags: &'a [Vec<PreparedDag>],
        seq: &mut Vec<&'a PreparedDag>,
    ) {
        match self {
            LayerPlan::Swa(dag) => seq.push(dag),
            LayerPlan::Full {
                full_idx,
                pre,
                post_a,
                post_b,
                own,
            } => {
                let shared = own.as_ref().unwrap_or(shared);
                let stages = &stage_dags[*full_idx];
                let n = active_chunks.clamp(1, stages.len());
                seq.push(pre);
                for (c, stage) in stages[..n].iter().enumerate() {
                    seq.push(stage);
                    if c == 0 {
                        seq.push(&shared.first);
                    } else if c % 2 == 1 {
                        seq.push(&shared.merge_ab);
                    } else {
                        seq.push(&shared.merge_ba);
                    }
                }
                if n % 2 == 1 {
                    seq.push(post_a);
                } else {
                    seq.push(post_b);
                }
            }
        }
    }

    pub(super) fn release(self, session: &mut DagSession) {
        match self {
            LayerPlan::Swa(d) => {
                let _ = session.release(d);
            }
            LayerPlan::Full {
                pre,
                post_a,
                post_b,
                own,
                ..
            } => {
                let _ = session.release(pre);
                let _ = session.release(post_a);
                let _ = session.release(post_b);
                if let Some(own) = own {
                    own.release(session);
                }
            }
        }
    }
}

fn active_chunks_for(max_pos: u32) -> usize {
    ((max_pos / KV_CHUNK) as usize + 1).clamp(1, MAX_CHUNKS as usize)
}

// TODO(rusty-bends-overhaul): the last verified position is inside
// the cache. Across a chunk boundary earlier rows see an empty, masked
// next chunk and preserve their existing accumulator.
fn verifier_chunks(base: u32) -> Result<usize> {
    let last = base.checked_add(ROWS - 1).filter(|&p| p < MAX_CTX)
        .ok_or("verifier block exceeds target context")?;
    Ok(active_chunks_for(last))
}

#[allow(clippy::too_many_arguments)]
fn build_shared_chunk_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    texts: &Texts,
    layout: &ModelLayout,
    m_rows: u32,
    q_grouped: Span,
    cursor: Span,
    chunks: &[ChunkScratch; PAIR_SLOTS],
    accum: &OnlineAccums,
    sm_slot: super::abi::Slot,
    acc_slot: super::abi::Slot,
    in_acc: usize,
    out_acc: usize,
) -> Result<Vec<Node>> {
    let cs = &chunks[0];
    let mut nodes: Vec<Node> = Vec::with_capacity(8);
    let mut push = |op: Operation, after: Vec<usize>| -> usize {
        let id = nodes.len();
        nodes.push(Node { op, after });
        id
    };

    let qk_ops =
        Dense::attn_scores(m_rows, KV_CHUNK).products([q_grouped, layout.stage_k, cs.scores])?;
    let mut n_qk = Vec::with_capacity(qk_ops.len());
    for op in qk_ops {
        n_qk.push(push(op, vec![]));
    }
    let n_sm = {
        let args = texts.programs[sm_slot].args(&[
            cs.scores,
            cursor,
            layout.stage_cs,
            cs.probs0,
            cs.probs1,
            cs.chunk_ml,
        ])?;
        push(Operation::Tpc(bound.launch(b, sm_slot, &args)?), n_qk)
    };
    let pv0_ops =
        Dense::attn_values(m_rows, PV_CHUNK).products([cs.probs0, layout.stage_v0, cs.pv0])?;
    let pv1_ops =
        Dense::attn_values(m_rows, PV_CHUNK).products([cs.probs1, layout.stage_v1, cs.pv1])?;
    let mut deps = Vec::with_capacity(pv0_ops.len() + pv1_ops.len());
    for op in pv0_ops {
        deps.push(push(op, vec![n_sm]));
    }
    for op in pv1_ops {
        deps.push(push(op, vec![n_sm]));
    }
    let args = texts.programs[acc_slot].args(&[
        cs.pv0,
        cs.pv1,
        cs.chunk_ml,
        accum.o[in_acc],
        accum.ml[in_acc],
        accum.o[out_acc],
        accum.ml[out_acc],
    ])?;
    push(Operation::Tpc(bound.launch(b, acc_slot, &args)?), deps);
    Ok(nodes)
}

fn prepare_shared_chunk_dags(
    session: &mut DagSession,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    block_mode: bool,
    // The layer whose own query block the programs read (`None`: the shared one).
    layer: Option<usize>,
) -> Result<SharedChunkDags> {
    let (m_rows, q_grouped, cursor, chunks, accum, sm_slot, acc_first, acc_merge) = if block_mode {
        let sc = &layout.block;
        (
            256u32,
            layer.map_or(sc.q_grouped, |l| sc.query(l)),
            sc.cursor,
            &sc.chunks,
            &sc.accum,
            slots.online_softmax_rows,
            slots.online_accum_first_rows,
            slots.online_accum_merge_rows,
        )
    } else {
        let sc = &layout.scratch;
        (
            16u32,
            layer.map_or(sc.q_grouped, |l| sc.query(l)),
            sc.cursor,
            &sc.chunks,
            &sc.accum,
            slots.online_softmax,
            slots.online_accum_first,
            slots.online_accum_merge,
        )
    };
    let first = session.prepare_tiled_mixed_pipeline(|b| {
        build_shared_chunk_nodes(
            b, bound, texts, layout, m_rows, q_grouped, cursor, chunks, accum, sm_slot, acc_first,
            2, 0,
        )
    })?;
    let merge_ab = session.prepare_tiled_mixed_pipeline(|b| {
        build_shared_chunk_nodes(
            b, bound, texts, layout, m_rows, q_grouped, cursor, chunks, accum, sm_slot, acc_merge,
            0, 1,
        )
    })?;
    let merge_ba = session.prepare_tiled_mixed_pipeline(|b| {
        build_shared_chunk_nodes(
            b, bound, texts, layout, m_rows, q_grouped, cursor, chunks, accum, sm_slot, acc_merge,
            1, 0,
        )
    })?;
    Ok(SharedChunkDags {
        first,
        merge_ab,
        merge_ba,
    })
}

fn prepare_stage_dags(
    session: &mut DagSession,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<Vec<Vec<PreparedDag>>> {
    let mut all = Vec::with_capacity(N_LAYERS / 4);
    for l in 0..N_LAYERS {
        if !is_full_layer(l) {
            continue;
        }
        let ls = &layout.layers[l];
        let mut layer_stages = Vec::with_capacity(MAX_CHUNKS as usize);
        for c in 0..MAX_CHUNKS as usize {
            let k_c = ls.k_chunk(c)?;
            let v_c0 = ls.v_half_chunk(2 * c)?;
            let v_c1 = ls.v_half_chunk(2 * c + 1)?;
            let dag = session.prepare(|b| {
                let args = texts.programs[slots.kv_stage].args(&[
                    k_c,
                    v_c0,
                    v_c1,
                    layout.chunk_starts[c],
                    layout.stage_k,
                    layout.stage_v0,
                    layout.stage_v1,
                    layout.stage_cs,
                ])?;
                Ok(vec![Node {
                    op: Operation::Tpc(bound.launch(b, slots.kv_stage, &args)?),
                    after: vec![],
                }])
            })?;
            layer_stages.push(dag);
        }
        all.push(layer_stages);
    }
    Ok(all)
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

fn push_t1_attention_inputs(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
    prep: Slot,
    query: Span,
    mut push: impl FnMut(Operation, Vec<usize>) -> usize,
) -> Result<(usize, usize)> {
    let ls = &layout.layers[layer];
    let f8 = fp8_ctx(slots, layout, |l| l.t1);
    let fp8 = f8.is_some();
    let sc = &layout.scratch;
    let (inp, _, _) = sc.layer_io(layer);

    let n_in_norm = {
        let args = scaled_op(b, bound, texts, slots.rmsnorm_layer, f8.map(|f| f.0.norm_in), [inp, ls.in_norm], ls.scale, f8_in(f8, |a| a.nrm_a, sc.nrm_a))?;
        push(args, vec![])
    };
    let n_q = {
        let ops = Dense::proj(fp8, 1, HIDDEN, Q_DIM).products([f8_in(f8, |a| a.nrm_a, sc.nrm_a), ls.q_proj, sc.q_buf])?;
        push(ops.into_iter().next().unwrap(), vec![n_in_norm])
    };
    let n_kv = {
        let ops = Dense::proj(fp8, 1, HIDDEN, 512).products([f8_in(f8, |a| a.nrm_a, sc.nrm_a), ls.kv_proj, sc.kv_buf])?;
        push(ops.into_iter().next().unwrap(), vec![n_in_norm])
    };
    let n_gate = {
        let ops = Dense::proj(fp8, 1, HIDDEN, Q_DIM).products([f8_in(f8, |a| a.nrm_a, sc.nrm_a), ls.gate_proj, sc.gate_buf])?;
        push(ops.into_iter().next().unwrap(), vec![n_in_norm])
    };
    let n_prep = {
        let args = texts.programs[prep].args(&[
            sc.q_buf,
            sc.kv_buf,
            sc.cursor,
            layout.rope_cos,
            layout.rope_sin,
            query,
            ls.k_cache,
            ls.v_cache,
        ])?;
        push(Operation::Tpc(bound.launch(b, prep, &args)?), vec![n_q, n_kv])
    };
    Ok((n_gate, n_prep))
}

fn build_t1_swa_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
) -> Result<Vec<Node>> {
    let ls = &layout.layers[layer];
    let f8 = fp8_ctx(slots, layout, |l| l.t1);
    let fp8 = f8.is_some();
    let sc = &layout.scratch;
    let (inp, mid, out) = sc.layer_io(layer);

    let mut nodes: Vec<Node> = Vec::with_capacity(20);
    let mut push = |op: Operation, after: Vec<usize>| -> usize {
        let id = nodes.len();
        nodes.push(Node { op, after });
        id
    };

    let (n_gate, n_prep) = push_t1_attention_inputs(
        b, bound, slots, texts, layout, layer, slots.attn_prep_rope, sc.q_grouped, &mut push,
    )?;
    let qk_ops =
        Dense::attn_scores(16, SWA_RING).products([sc.q_grouped, ls.k_cache, sc.scores_swa])?;
    let mut n_qk = Vec::with_capacity(qk_ops.len());
    for op in qk_ops {
        n_qk.push(push(op, vec![n_prep]));
    }
    let n_sm = {
        let args = texts.programs[slots.softmax_sliding].args(&[
            sc.scores_swa,
            sc.cursor,
            sc.probs_swa,
        ])?;
        push(Operation::Tpc(bound.launch(b, slots.softmax_sliding, &args)?), n_qk)
    };
    let pv_ops =
        Dense::attn_values(16, SWA_RING).products([sc.probs_swa, ls.v_cache, sc.ao_grouped])?;
    let mut deps = Vec::with_capacity(pv_ops.len() + 1);
    for op in pv_ops {
        deps.push(push(op, vec![n_sm]));
    }
    deps.push(n_gate);
    let n_agate = {
        let args = scaled_op(b, bound, texts, slots.attn_gate, f8.map(|f| f.0.attn_gate), [sc.ao_grouped, sc.gate_buf], ls.scale, f8_in(f8, |a| a.ao, sc.ao_flat))?;
        push(args, deps)
    };
    let n_o = {
        let ops = Dense::proj(fp8, 1, Q_DIM, HIDDEN).products([f8_in(f8, |a| a.ao, sc.ao_flat), ls.o_proj, sc.o_buf])?;
        push(ops.into_iter().next().unwrap(), vec![n_agate])
    };
    let n_post_attn = {
        let args = texts.programs[slots.post_norm_add].args(&[
            sc.o_buf,
            ls.post_attn_norm,
            inp,
            mid,
        ])?;
        push(Operation::Tpc(bound.launch(b, slots.post_norm_add, &args)?), vec![n_o])
    };
    let n_pre_ff = {
        let args = scaled_op(b, bound, texts, slots.rmsnorm_layer, f8.map(|f| f.0.norm_mlp), [mid, ls.pre_ff_norm], ls.scale, f8_in(f8, |a| a.nrm_b, sc.nrm_b))?;
        push(args, vec![n_post_attn])
    };
    let n_mgate = {
        let ops = Dense::proj(fp8, 1, HIDDEN, INTER).products([f8_in(f8, |a| a.nrm_b, sc.nrm_b), ls.mlp_gate, sc.mlp_gate])?;
        push(ops.into_iter().next().unwrap(), vec![n_pre_ff])
    };
    let n_mup = {
        let ops = Dense::proj(fp8, 1, HIDDEN, INTER).products([f8_in(f8, |a| a.nrm_b, sc.nrm_b), ls.mlp_up, sc.mlp_up])?;
        push(ops.into_iter().next().unwrap(), vec![n_pre_ff])
    };
    let n_swi = {
        let args = scaled_op(b, bound, texts, slots.swiglu, f8.map(|f| f.0.swiglu), [sc.mlp_gate, sc.mlp_up], ls.scale, f8_in(f8, |a| a.act, sc.mlp_act))?;
        push(args, vec![n_mgate, n_mup])
    };
    let n_mdown = {
        let ops = Dense::proj(fp8, 1, INTER, HIDDEN).products([f8_in(f8, |a| a.act, sc.mlp_act), ls.mlp_down, sc.mlp_down])?;
        push(ops.into_iter().next().unwrap(), vec![n_swi])
    };
    let _n_post_ff = {
        let args = texts.programs[slots.post_norm_add].args(&[
            sc.mlp_down,
            ls.post_ff_norm,
            mid,
            out,
        ])?;
        push(Operation::Tpc(bound.launch(b, slots.post_norm_add, &args)?), vec![n_mdown])
    };
    Ok(nodes)
}

fn build_t1_full_pre_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
) -> Result<Vec<Node>> {
    let mut nodes: Vec<Node> = Vec::with_capacity(6);
    let push = |op: Operation, after: Vec<usize>| -> usize {
        let id = nodes.len();
        nodes.push(Node { op, after });
        id
    };

    push_t1_attention_inputs(
        b, bound, slots, texts, layout, layer, slots.attn_prep_nope, layout.scratch.query(layer), push,
    )?;
    Ok(nodes)
}

fn build_t1_full_post_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
    acc_idx: usize,
) -> Result<Vec<Node>> {
    let ls = &layout.layers[layer];
    let f8 = fp8_ctx(slots, layout, |l| l.t1);
    let fp8 = f8.is_some();
    let sc = &layout.scratch;
    let (inp, mid, out) = sc.layer_io(layer);

    let mut nodes: Vec<Node> = Vec::with_capacity(12);
    let mut push = |op: Operation, after: Vec<usize>| -> usize {
        let id = nodes.len();
        nodes.push(Node { op, after });
        id
    };

    let n_agate = {
        let op = scaled_op(
            b,
            bound,
            texts,
            slots.attn_gate_f32,
            f8.map(|f| f.0.attn_gate_f32),
            [sc.accum.o[acc_idx], sc.gate_buf],
            ls.scale,
            f8_in(f8, |a| a.ao, sc.ao_flat),
        )?;
        push(op, vec![])
    };
    let n_o = {
        let ops = Dense::proj(fp8, 1, Q_DIM, HIDDEN).products([f8_in(f8, |a| a.ao, sc.ao_flat), ls.o_proj, sc.o_buf])?;
        push(ops.into_iter().next().unwrap(), vec![n_agate])
    };
    let n_post_attn = {
        let args = texts.programs[slots.post_norm_add].args(&[
            sc.o_buf,
            ls.post_attn_norm,
            inp,
            mid,
        ])?;
        push(Operation::Tpc(bound.launch(b, slots.post_norm_add, &args)?), vec![n_o])
    };
    let n_pre_ff = {
        let args = scaled_op(b, bound, texts, slots.rmsnorm_layer, f8.map(|f| f.0.norm_mlp), [mid, ls.pre_ff_norm], ls.scale, f8_in(f8, |a| a.nrm_b, sc.nrm_b))?;
        push(args, vec![n_post_attn])
    };
    let n_mgate = {
        let ops = Dense::proj(fp8, 1, HIDDEN, INTER).products([f8_in(f8, |a| a.nrm_b, sc.nrm_b), ls.mlp_gate, sc.mlp_gate])?;
        push(ops.into_iter().next().unwrap(), vec![n_pre_ff])
    };
    let n_mup = {
        let ops = Dense::proj(fp8, 1, HIDDEN, INTER).products([f8_in(f8, |a| a.nrm_b, sc.nrm_b), ls.mlp_up, sc.mlp_up])?;
        push(ops.into_iter().next().unwrap(), vec![n_pre_ff])
    };
    let n_swi = {
        let args = scaled_op(b, bound, texts, slots.swiglu, f8.map(|f| f.0.swiglu), [sc.mlp_gate, sc.mlp_up], ls.scale, f8_in(f8, |a| a.act, sc.mlp_act))?;
        push(args, vec![n_mgate, n_mup])
    };
    let n_mdown = {
        let ops = Dense::proj(fp8, 1, INTER, HIDDEN).products([f8_in(f8, |a| a.act, sc.mlp_act), ls.mlp_down, sc.mlp_down])?;
        push(ops.into_iter().next().unwrap(), vec![n_swi])
    };
    let _n_post_ff = {
        let args = texts.programs[slots.post_norm_add].args(&[
            sc.mlp_down,
            ls.post_ff_norm,
            mid,
            out,
        ])?;
        push(Operation::Tpc(bound.launch(b, slots.post_norm_add, &args)?), vec![n_mdown])
    };
    Ok(nodes)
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

fn build_block_layer_swa_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
) -> Result<Vec<Node>> {
    let ls = &layout.layers[layer];
    let f8 = fp8_ctx(slots, layout, |l| l.block);
    let fp8 = f8.is_some();
    let sc = &layout.block;
    let (inp, mid, out) = sc.layer_io(layer);

    let mut nodes: Vec<Node> = Vec::with_capacity(24);
    let mut push = |op: Operation, after: Vec<usize>| -> usize {
        let id = nodes.len();
        nodes.push(Node { op, after });
        id
    };

    let n_in_norm = {
        let args = scaled_op(b, bound, texts, slots.rmsnorm_rows, f8.map(|f| f.0.norm_in_rows), [inp, ls.in_norm], ls.scale, f8_in(f8, |a| a.nrm_a, sc.nrm_a))?;
        push(args, vec![])
    };
    let n_q = {
        let ops = Dense::proj(fp8, ROWS, HIDDEN, Q_DIM).products([f8_in(f8, |a| a.nrm_a, sc.nrm_a), ls.q_proj, sc.q_buf])?;
        push(ops.into_iter().next().unwrap(), vec![n_in_norm])
    };
    let n_kv = {
        let ops = Dense::proj(fp8, ROWS, HIDDEN, 512).products([f8_in(f8, |a| a.nrm_a, sc.nrm_a), ls.kv_proj, sc.kv_buf])?;
        push(ops.into_iter().next().unwrap(), vec![n_in_norm])
    };
    let n_gate = {
        let ops = Dense::proj(fp8, ROWS, HIDDEN, Q_DIM).products([f8_in(f8, |a| a.nrm_a, sc.nrm_a), ls.gate_proj, sc.gate_buf])?;
        push(ops.into_iter().next().unwrap(), vec![n_in_norm])
    };
    let n_prep = {
        let args = texts.programs[slots.attn_prep_rope_rows].args(&[
            sc.q_buf,
            sc.kv_buf,
            sc.cursor,
            layout.rope_cos,
            layout.rope_sin,
            sc.q_grouped,
            ls.k_cache,
            ls.v_cache,
        ])?;
        push(Operation::Tpc(bound.launch(b, slots.attn_prep_rope_rows, &args)?), vec![n_q, n_kv])
    };
    let qk_ops =
        Dense::attn_scores(256, SWA_RING).products([sc.q_grouped, ls.k_cache, sc.scores_swa_all[layer]])?;
    let mut n_qk = Vec::with_capacity(qk_ops.len());
    for op in qk_ops {
        n_qk.push(push(op, vec![n_prep]));
    }
    let n_sm = {
        let args = texts.programs[slots.softmax_sliding_rows].args(&[
            sc.scores_swa_all[layer],
            sc.cursor,
            sc.probs_swa,
        ])?;
        push(Operation::Tpc(bound.launch(b, slots.softmax_sliding_rows, &args)?), n_qk)
    };
    let pv_ops =
        Dense::attn_values(256, SWA_RING).products([sc.probs_swa, ls.v_cache, sc.ao_grouped_all[layer]])?;
    let mut deps = Vec::with_capacity(pv_ops.len() + 1);
    for op in pv_ops {
        deps.push(push(op, vec![n_sm]));
    }
    deps.push(n_gate);
    let n_agate = {
        let op = scaled_op(
            b,
            bound,
            texts,
            slots.attn_gate_rows,
            f8.map(|f| f.0.attn_gate_rows),
            [sc.ao_grouped_all[layer], sc.gate_buf],
            ls.scale,
            f8_in(f8, |a| a.ao, sc.ao_flat),
        )?;
        push(op, deps)
    };
    let n_o = {
        let ops = Dense::proj(fp8, ROWS, Q_DIM, HIDDEN).products([f8_in(f8, |a| a.ao, sc.ao_flat), ls.o_proj, sc.o_buf])?;
        push(ops.into_iter().next().unwrap(), vec![n_agate])
    };
    let n_post_attn = {
        let args = texts.programs[slots.post_norm_add_rows].args(&[
            sc.o_buf,
            ls.post_attn_norm,
            inp,
            mid,
        ])?;
        push(Operation::Tpc(bound.launch(b, slots.post_norm_add_rows, &args)?), vec![n_o])
    };
    let n_pre_ff = {
        let args = scaled_op(b, bound, texts, slots.rmsnorm_rows, f8.map(|f| f.0.norm_mlp_rows), [mid, ls.pre_ff_norm], ls.scale, f8_in(f8, |a| a.nrm_b, sc.nrm_b))?;
        push(args, vec![n_post_attn])
    };
    let n_mgate = {
        let ops = Dense::proj(fp8, ROWS, HIDDEN, INTER).products([f8_in(f8, |a| a.nrm_b, sc.nrm_b), ls.mlp_gate, sc.mlp_gate])?;
        push(ops.into_iter().next().unwrap(), vec![n_pre_ff])
    };
    let n_mup = {
        let ops = Dense::proj(fp8, ROWS, HIDDEN, INTER).products([f8_in(f8, |a| a.nrm_b, sc.nrm_b), ls.mlp_up, sc.mlp_up])?;
        push(ops.into_iter().next().unwrap(), vec![n_pre_ff])
    };
    let n_swi = {
        let args = scaled_op(b, bound, texts, slots.swiglu_rows, f8.map(|f| f.0.swiglu_rows), [sc.mlp_gate, sc.mlp_up], ls.scale, f8_in(f8, |a| a.act, sc.mlp_act))?;
        push(args, vec![n_mgate, n_mup])
    };
    let n_mdown = {
        let ops = Dense::proj(fp8, ROWS, INTER, HIDDEN).products([f8_in(f8, |a| a.act, sc.mlp_act), ls.mlp_down, sc.mlp_down])?;
        push(ops.into_iter().next().unwrap(), vec![n_swi])
    };
    let n_post_ff = {
        let args = texts.programs[slots.post_norm_add_rows].args(&[
            sc.mlp_down,
            ls.post_ff_norm,
            mid,
            out,
        ])?;
        push(Operation::Tpc(bound.launch(b, slots.post_norm_add_rows, &args)?), vec![n_mdown])
    };
    if let Some(tap_idx) = TAP_LAYERS.iter().position(|&l| l == layer) {
        let slice_bytes = u64::from(HIDDEN) * u64::from(ROWS) * 2;
        let dst = sc
            .taps_cat
            .subspan(tap_idx as u64 * slice_bytes, slice_bytes)?;
        let args = texts.programs[slots.copy_rows].args(&[out, dst])?;
        push(Operation::Tpc(bound.launch(b, slots.copy_rows, &args)?), vec![n_post_ff]);
    }
    Ok(nodes)
}

fn build_block_full_pre_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
) -> Result<Vec<Node>> {
    let ls = &layout.layers[layer];
    let f8 = fp8_ctx(slots, layout, |l| l.block);
    let fp8 = f8.is_some();
    let sc = &layout.block;
    let (inp, _, _) = sc.layer_io(layer);

    let mut nodes: Vec<Node> = Vec::with_capacity(6);
    let mut push = |op: Operation, after: Vec<usize>| -> usize {
        let id = nodes.len();
        nodes.push(Node { op, after });
        id
    };

    let n_in_norm = {
        let args = scaled_op(b, bound, texts, slots.rmsnorm_rows, f8.map(|f| f.0.norm_in_rows), [inp, ls.in_norm], ls.scale, f8_in(f8, |a| a.nrm_a, sc.nrm_a))?;
        push(args, vec![])
    };
    let n_q = {
        let ops = Dense::proj(fp8, ROWS, HIDDEN, Q_DIM).products([f8_in(f8, |a| a.nrm_a, sc.nrm_a), ls.q_proj, sc.q_buf])?;
        push(ops.into_iter().next().unwrap(), vec![n_in_norm])
    };
    let n_kv = {
        let ops = Dense::proj(fp8, ROWS, HIDDEN, 512).products([f8_in(f8, |a| a.nrm_a, sc.nrm_a), ls.kv_proj, sc.kv_buf])?;
        push(ops.into_iter().next().unwrap(), vec![n_in_norm])
    };
    let _n_gate = {
        let ops = Dense::proj(fp8, ROWS, HIDDEN, Q_DIM).products([f8_in(f8, |a| a.nrm_a, sc.nrm_a), ls.gate_proj, sc.gate_buf])?;
        push(ops.into_iter().next().unwrap(), vec![n_in_norm])
    };
    let _n_prep = {
        let args = texts.programs[slots.attn_prep_nope_rows].args(&[
            sc.q_buf,
            sc.kv_buf,
            sc.cursor,
            layout.rope_cos,
            layout.rope_sin,
            sc.query(layer),
            ls.k_cache,
            ls.v_cache,
        ])?;
        push(Operation::Tpc(bound.launch(b, slots.attn_prep_nope_rows, &args)?), vec![n_q, n_kv])
    };
    Ok(nodes)
}

fn build_block_full_post_nodes(
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
    acc_idx: usize,
) -> Result<Vec<Node>> {
    let ls = &layout.layers[layer];
    let f8 = fp8_ctx(slots, layout, |l| l.block);
    let fp8 = f8.is_some();
    let sc = &layout.block;
    let (inp, mid, out) = sc.layer_io(layer);

    let mut nodes: Vec<Node> = Vec::with_capacity(14);
    let mut push = |op: Operation, after: Vec<usize>| -> usize {
        let id = nodes.len();
        nodes.push(Node { op, after });
        id
    };

    let n_agate = {
        let op = scaled_op(
            b,
            bound,
            texts,
            slots.attn_gate_f32_rows,
            f8.map(|f| f.0.attn_gate_f32_rows),
            [sc.accum.o[acc_idx], sc.gate_buf],
            ls.scale,
            f8_in(f8, |a| a.ao, sc.ao_flat),
        )?;
        push(op, vec![])
    };
    let n_o = {
        let ops = Dense::proj(fp8, ROWS, Q_DIM, HIDDEN).products([f8_in(f8, |a| a.ao, sc.ao_flat), ls.o_proj, sc.o_buf])?;
        push(ops.into_iter().next().unwrap(), vec![n_agate])
    };
    let n_post_attn = {
        let args = texts.programs[slots.post_norm_add_rows].args(&[
            sc.o_buf,
            ls.post_attn_norm,
            inp,
            mid,
        ])?;
        push(Operation::Tpc(bound.launch(b, slots.post_norm_add_rows, &args)?), vec![n_o])
    };
    let n_pre_ff = {
        let args = scaled_op(b, bound, texts, slots.rmsnorm_rows, f8.map(|f| f.0.norm_mlp_rows), [mid, ls.pre_ff_norm], ls.scale, f8_in(f8, |a| a.nrm_b, sc.nrm_b))?;
        push(args, vec![n_post_attn])
    };
    let n_mgate = {
        let ops = Dense::proj(fp8, ROWS, HIDDEN, INTER).products([f8_in(f8, |a| a.nrm_b, sc.nrm_b), ls.mlp_gate, sc.mlp_gate])?;
        push(ops.into_iter().next().unwrap(), vec![n_pre_ff])
    };
    let n_mup = {
        let ops = Dense::proj(fp8, ROWS, HIDDEN, INTER).products([f8_in(f8, |a| a.nrm_b, sc.nrm_b), ls.mlp_up, sc.mlp_up])?;
        push(ops.into_iter().next().unwrap(), vec![n_pre_ff])
    };
    let n_swi = {
        let args = scaled_op(b, bound, texts, slots.swiglu_rows, f8.map(|f| f.0.swiglu_rows), [sc.mlp_gate, sc.mlp_up], ls.scale, f8_in(f8, |a| a.act, sc.mlp_act))?;
        push(args, vec![n_mgate, n_mup])
    };
    let n_mdown = {
        let ops = Dense::proj(fp8, ROWS, INTER, HIDDEN).products([f8_in(f8, |a| a.act, sc.mlp_act), ls.mlp_down, sc.mlp_down])?;
        push(ops.into_iter().next().unwrap(), vec![n_swi])
    };
    let n_post_ff = {
        let args = texts.programs[slots.post_norm_add_rows].args(&[
            sc.mlp_down,
            ls.post_ff_norm,
            mid,
            out,
        ])?;
        push(Operation::Tpc(bound.launch(b, slots.post_norm_add_rows, &args)?), vec![n_mdown])
    };
    if let Some(tap_idx) = TAP_LAYERS.iter().position(|&l| l == layer) {
        let slice_bytes = u64::from(HIDDEN) * u64::from(ROWS) * 2;
        let dst = sc
            .taps_cat
            .subspan(tap_idx as u64 * slice_bytes, slice_bytes)?;
        let args = texts.programs[slots.copy_rows].args(&[out, dst])?;
        push(Operation::Tpc(bound.launch(b, slots.copy_rows, &args)?), vec![n_post_ff]);
    }
    Ok(nodes)
}

// A verifier row must use the same global attention arithmetic as
// target-only generation. In particular, reducing unnormalized values and
// then normalizing in FP32 is not interchangeable with a rounded BF16
// probability matrix, even on the very first page.
fn prepare_decode_layers(
    session: &mut DagSession,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    block: bool,
) -> Result<Vec<LayerPlan>> {
    let mut plans = Vec::with_capacity(N_LAYERS);
    let mut full_idx = 0;
    for layer in 0..N_LAYERS {
        if is_full_layer(layer) {
            plans.push(prepare_full_layer_plan(
                session, bound, slots, texts, layout, layer, full_idx, block,
            )?);
            full_idx += 1;
        } else {
            let dag = session.prepare_tiled_mixed_pipeline(|b| {
                if block {
                    build_block_layer_swa_nodes(b, bound, slots, texts, layout, layer)
                } else {
                    build_t1_swa_nodes(b, bound, slots, texts, layout, layer)
                }
            })?;
            plans.push(LayerPlan::Swa(dag));
        }
    }
    Ok(plans)
}

fn prepare_full_layer_plan(
    session: &mut DagSession,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
    full_idx: usize,
    block_mode: bool,
) -> Result<LayerPlan> {
    let pre = session.prepare_tiled_mixed_pipeline(|b| {
        if block_mode {
            build_block_full_pre_nodes(b, bound, slots, texts, layout, layer)
        } else {
            build_t1_full_pre_nodes(b, bound, slots, texts, layout, layer)
        }
    })?;
    let post_a = session.prepare_tiled_mixed_pipeline(|b| {
        if block_mode {
            build_block_full_post_nodes(b, bound, slots, texts, layout, layer, 0)
        } else {
            build_t1_full_post_nodes(b, bound, slots, texts, layout, layer, 0)
        }
    })?;
    let post_b = session.prepare_tiled_mixed_pipeline(|b| {
        if block_mode {
            build_block_full_post_nodes(b, bound, slots, texts, layout, layer, 1)
        } else {
            build_t1_full_post_nodes(b, bound, slots, texts, layout, layer, 1)
        }
    })?;
    let kept = if block_mode {
        layout.block.query(layer) != layout.block.q_grouped
    } else {
        layout.scratch.query(layer) != layout.scratch.q_grouped
    };
    let own = if kept {
        Some(prepare_shared_chunk_dags(session, bound, slots, texts, layout, block_mode, Some(layer))?)
    } else {
        None
    };
    Ok(LayerPlan::Full {
        full_idx,
        pre,
        post_a,
        post_b,
        own,
    })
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
    let geometry = Geometry { rows: PF_M_ATTN, dim: HEAD_DIM, cursor: (pf.cursors[0], 1), origin: (pf.cursors[0], 1) };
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
        let geometry = Geometry { rows: PF_M_ATTN, dim: HEAD_DIM, cursor: (pf.cursors[0], 1), origin: (pg.stage_org, 64) };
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
    let pg = &layout.pages;
    let page_bytes = u64::from(PF_PAGE) * u64::from(HEAD_DIM) * 2;
    let half_head_bytes = u64::from(PV_CHUNK) * u64::from(HEAD_DIM) * 2;
    let pages_per_half = (PV_CHUNK / PF_PAGE) as usize;
    let mut all = Vec::with_capacity(N_LAYERS / 4);
    for l in (0..N_LAYERS).filter(|&l| is_full_layer(l)) {
        let ls = &layout.layers[l];
        let mut stages = Vec::with_capacity(MAX_CHUNKS as usize);
        for c in 0..MAX_CHUNKS as usize {
            let keys = ls.k_chunk(c)?;
            stages.push(session.prepare_tiled_windows_reusing(&[], |b| {
                let mut nodes = vec![Node {
                    op: program::stage_keys(b, pk, [HEAD_DIM, KV_CHUNK, N_KV_HEADS], keys, layout.chunk_starts[c], pg.stage_k, pg.stage_org)?,
                    after: vec![],
                }];
                for head in 0..N_KV_HEADS as usize {
                    for page in 0..PF_PAGES {
                        let half = ls.v_half_chunk(c * (PF_PAGES / pages_per_half) + page / pages_per_half)?;
                        let values = half.subspan(head as u64 * half_head_bytes + (page % pages_per_half) as u64 * page_bytes, page_bytes)?;
                        let op = program::transpose_values(HEAD_DIM, PF_PAGE, pg.identity, values, pg.stage_vt(head, page)?)?;
                        nodes.push(Node { op, after: vec![] });
                    }
                }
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
    pub(super) stage_dags: Vec<Vec<PreparedDag>>,
    pub(super) shared_t1: SharedChunkDags,
    pub(super) embed_dag: PreparedDag,
    pub(super) layer_plans: Vec<LayerPlan>,
    pub(super) readout_dag: PreparedDag,
    pub(super) shared_block: Option<SharedChunkDags>,
    pub(super) block_embed_dag: Option<PreparedDag>,
    pub(super) block_layer_plans: Vec<LayerPlan>,
    pub(super) block_readout_dag: Option<PreparedDag>,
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
        Self::open_and_load_mode(
            model_dir,
            kernels_dir,
            h6_path,
            spec,
            false,
            false,
            None,
            Tapping::none(),
            live,
        )
    }

    /// `with_block`: prepare the 16-row block verifier (its scratch is part of
    /// every layout). `with_draft`: also lay out and prepare the DFlash2 drafter.
    // TODO(rusty-bends-overhaul): prove a drafter is never prepared without the block
    // verifier, and that the block programs touch no drafter span.
    pub(super) fn open_and_load_mode(
        model_dir: &Path,
        kernels_dir: &Path,
        h6_path: &Path,
        spec: &ModelSpec,
        with_block: bool,
        with_draft: bool,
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
        if fp8 {
            slots.fp8 = Some(super::catalog::Fp8Slots::load_all(&mut texts, kernels_dir)?);
        }

        // TODO(rusty-bends-overhaul): the arena is the tapped layout plus the
        // readers' workspace, and the layout is allocated first, in one piece.
        let retain = tapping.plan.as_ref().map(super::taps::retain);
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

        live.set_phase("loading", "preparing Direct-SCAL programs");
        let stage_dags = prepare_stage_dags(&mut session, &bound, slots, &texts, &layout)?;
        let shared_t1 = prepare_shared_chunk_dags(&mut session, &bound, slots, &texts, &layout, false, None)?;
        let embed_dag = session.prepare(|b| build_embed_nodes(b, &bound, slots, &texts, &layout))?;
        let readout_dag = session
            .prepare_tiled_mixed_pipeline(|b| build_readout_nodes(b, &bound, slots, &texts, &layout))?;
        let layer_plans = prepare_decode_layers(&mut session, &bound, slots, &texts, &layout, false)?;
        let fp_t1 = session.command_footprint();
        eprintln!(
            "[mg-direct] T=1 + stage DAGs ready (cmd_pages={}, free_pages={}, kernels={})",
            fp_t1.command_pages,
            session.free_command_pages(),
            fp_t1.kernel_windows
        );
        let (shared_block, block_embed_dag, block_layer_plans, block_readout_dag) = if with_block {
            let be = session
                .prepare(|b| build_block_embed_nodes(b, &bound, slots, &texts, &layout))?;
            let br = session.prepare_tiled_mixed_pipeline(|b| {
                build_block_readout_nodes(b, &bound, slots, &texts, &layout)
            })?;
            let shared = prepare_shared_chunk_dags(&mut session, &bound, slots, &texts, &layout, true, None)?;
            let plans = prepare_decode_layers(&mut session, &bound, slots, &texts, &layout, true)?;
            (Some(shared), Some(be), plans, Some(br))
        } else {
            (None, None, Vec::new(), None)
        };
        let fp_blk = session.command_footprint();
        eprintln!(
            "[mg-direct] block DAGs ready (layers={}, cmd_pages={}, free_pages={})",
            block_layer_plans.len(),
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
            Some(super::spec::prepare_draft_dags(
                &mut session,
                &bound,
                slots,
                &texts,
                &layout,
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
            stage_dags,
            shared_t1,
            embed_dag,
            layer_plans,
            readout_dag,
            shared_block,
            block_embed_dag,
            block_layer_plans,
            block_readout_dag,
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
        let active = verifier_chunks(base)?;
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
        let embed = self
            .block_embed_dag
            .as_ref()
            .ok_or("block DAGs not prepared (spec mode off)")?;
        if !embeds.is_empty() {
            self.session.run_sequence(&[embed])?;
            for &(row, row_data) in embeds {
                if row as usize >= ROWS as usize || row_data.len() != HIDDEN as usize {
                    return Err("vision embedding row does not match the block layout".into());
                }
                let bytes: Vec<u8> = row_data.iter().flat_map(|v| v.to_le_bytes()).collect();
                let off = self.layout.offset(sc.res_a) + u64::from(row) * u64::from(HIDDEN) * 2;
                self.session.upload_range(self.hbm, off, &bytes)?;
            }
        }
        let shared = self.shared_block.as_ref().ok_or("missing block attention plan")?;
        let mut seq = Vec::with_capacity(N_LAYERS + 13 * (2 * active + 2) + 2);
        if embeds.is_empty() {
            seq.push(embed);
        }
        for plan in &self.block_layer_plans {
            plan.append(active, shared, &self.stage_dags, &mut seq);
        }
        if readout {
            seq.push(self.block_readout_dag.as_ref().ok_or("missing block readout plan")?);
        }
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
        let active = verifier_chunks(base)?;
        let sc = self.layout.block.clone();
        let mut ids = [0u8; ROWS as usize * 4];
        for (i, &t) in tokens.iter().enumerate() {
            ids[i * 4..(i + 1) * 4].copy_from_slice(&(t as i32).to_le_bytes());
        }
        self.session.upload_range(self.hbm, self.layout.offset(sc.tok_ids), &ids)?;
        self.session
            .upload_range(self.hbm, self.layout.offset(sc.cursor), &(base as i32).to_le_bytes())?;
        let embed = self.block_embed_dag.as_ref().ok_or("block DAGs not prepared")?;
        self.session.run_sequence(&[embed])?;
        for &(row, row_data) in embeds {
            if row as usize >= ROWS as usize || row_data.len() != HIDDEN as usize {
                return Err("vision embedding row does not match the block layout".into());
            }
            let bytes: Vec<u8> = row_data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let off = self.layout.offset(sc.res_a) + u64::from(row) * u64::from(HIDDEN) * 2;
            self.session.upload_range(self.hbm, off, &bytes)?;
        }
        let shared = self.shared_block.as_ref().ok_or("missing block attention plan")?;
        let valid = valid.min(ROWS as usize);
        // The layer's GEMM inputs, in `LAYER_SITES` order.
        let sites = [sc.nrm_a, sc.ao_flat, sc.nrm_b, sc.mlp_act];
        for (l, plan) in self.block_layer_plans.iter().enumerate() {
            let mut seq = Vec::with_capacity(4 * active + 4);
            plan.append(active, shared, &self.stage_dags, &mut seq);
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

    pub(super) fn block_logits_raw_from(&mut self, start_row: usize) -> Result<Vec<u8>> {
        let sc = &self.layout.block;
        let rows = ROWS as usize - start_row;
        let vpad = VOCAB_PAD as usize;
        let off = self.layout.offset(sc.logits_out) + (start_row * vpad * 2) as u64;
        Ok(self
            .session
            .download_range(self.hbm, off, (rows * vpad * 2) as u64)?)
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
            self.session.run_sequence(&[&self.embed_dag])?;
            let bytes: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.session
                .upload_range(self.hbm, self.layout.offset(sc.res_a), &bytes)?;
        }
        let active = active_chunks_for(pos);
        let mut seq: Vec<&PreparedDag> = Vec::with_capacity(N_LAYERS + 13 * (2 * active + 2) + 2);
        if embed.is_none() {
            seq.push(&self.embed_dag);
        }
        for plan in &self.layer_plans {
            plan.append(active, &self.shared_t1, &self.stage_dags, &mut seq);
        }
        if need_logits {
            seq.push(&self.readout_dag);
        }
        Self::run_beside(self.taps.as_mut(), &mut self.session, &seq, "one-row step")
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
        for layer_stages in self.stage_dags.drain(..) {
            for d in layer_stages {
                let _ = self.session.release(d);
            }
        }
        self.shared_t1.release(&mut self.session);
        let _ = self.session.release(self.embed_dag);
        for plan in self.layer_plans.drain(..) {
            plan.release(&mut self.session);
        }
        let _ = self.session.release(self.readout_dag);
        if let Some(sb) = self.shared_block.take() {
            sb.release(&mut self.session);
        }
        if let Some(d) = self.block_embed_dag.take() {
            let _ = self.session.release(d);
        }
        for plan in self.block_layer_plans.drain(..) {
            plan.release(&mut self.session);
        }
        if let Some(d) = self.block_readout_dag.take() {
            let _ = self.session.release(d);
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
    fn verifier_never_skips_a_visible_chunk_or_reads_beyond_the_target() {
        for end in (KV_CHUNK..=MAX_CTX).step_by(KV_CHUNK as usize) {
            let count = (end / KV_CHUNK) as usize;
            assert_eq!(verifier_chunks(end - ROWS).unwrap(), count);
            if end < MAX_CTX {
                assert_eq!(verifier_chunks(end - ROWS + 1).unwrap(), count + 1);
            }
        }
        assert!(verifier_chunks(MAX_CTX - ROWS + 1).is_err());
        assert!(verifier_chunks(u32::MAX).is_err());
    }
}

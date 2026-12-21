//! Direct-SCAL session lifecycle, weight upload, DAG compilation, and single-token / block execution
//! for Muse Glimmer 1.5 30B (up to 1,048,576 context via 16,384-key online-softmax chunks).
use super::{
    abi::{Bound, Slot, Texts},
    catalog::{Fp8Slots, Slots},
    layout::{ChunkScratch, Fp8Acts, Fp8Layout, ModelLayout, OnlineAccums, PAIR_SLOTS},
    product::Dense,
    is_full_layer, Result, HEAD_DIM, HIDDEN, INTER, KV_CHUNK, KV_DIM, MAX_CHUNKS, MAX_CTX,
    N_LAYERS, PF_M_ATTN, PF_SUBS, PF_SWA_M_ATTN, PF_SWA_SUBS, PREFILL_ROWS, PV_CHUNK, Q_DIM,
    ROPE_THETA, ROWS, SWA_RING,
    TAP_LAYERS, VOCAB, VOCAB_PAD,
};
use crate::engine::insight::direct::{stock, DirectPlan, Step, Taps, VerifiedArcs};
use crate::engine::qwen4::direct::device::Lease;
use crate::model_spec::ModelSpec;
use crate::nic::insight::InsightTap;
use crate::safetensors::{advise_dontneed, advise_sequential, SafetensorsStore};
use g2cf_mme_desc::{Bf16Matrix, Gemm};
use crate::engine::{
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
    let half = (HEAD_DIM / 2) as usize;
    let ctx = MAX_CTX as usize;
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

fn upload_chunked(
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

fn upload_padded_vocab(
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

fn require_bf16<'a>(store: &'a SafetensorsStore, key: &str, expected_shape: &[u64]) -> Result<&'a [u8]> {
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
    let q = u64::from(Q_DIM);
    let kv = u64::from(KV_DIM);
    let inter = u64::from(INTER);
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

    for l in 0..N_LAYERS {
        let lp = format!("{p}layers.{l}.");
        let ls = &layout.layers[l];

        if let Some(files) = fp8 {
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
            upload_chunked(session, hbm, base, ls.scale, &bytes)?;
            if std::env::var_os("GAUDIUM_MG_FP8_TRACE").is_some() {
                eprintln!("[mg-direct] fp8 L{l} kb={kb:?} table={:?}", &table[..6]);
            }
            uploaded += ls.q_proj.bytes()
                + ls.kv_proj.bytes()
                + ls.gate_proj.bytes()
                + ls.o_proj.bytes()
                + ls.mlp_gate.bytes()
                + ls.mlp_up.bytes()
                + ls.mlp_down.bytes();
            progress.completed_through(uploaded);
            continue;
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
        let args = texts.programs[slots.attn_prep_rope].args(&[
            sc.q_buf,
            sc.kv_buf,
            sc.cursor,
            layout.rope_cos,
            layout.rope_sin,
            sc.q_grouped,
            ls.k_cache,
            ls.v_cache,
        ])?;
        push(Operation::Tpc(bound.launch(b, slots.attn_prep_rope, &args)?), vec![n_q, n_kv])
    };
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
    let ls = &layout.layers[layer];
    let f8 = fp8_ctx(slots, layout, |l| l.t1);
    let fp8 = f8.is_some();
    let sc = &layout.scratch;
    let (inp, _, _) = sc.layer_io(layer);

    let mut nodes: Vec<Node> = Vec::with_capacity(6);
    let mut push = |op: Operation, after: Vec<usize>| -> usize {
        let id = nodes.len();
        nodes.push(Node { op, after });
        id
    };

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
    let _n_gate = {
        let ops = Dense::proj(fp8, 1, HIDDEN, Q_DIM).products([f8_in(f8, |a| a.nrm_a, sc.nrm_a), ls.gate_proj, sc.gate_buf])?;
        push(ops.into_iter().next().unwrap(), vec![n_in_norm])
    };
    let _n_prep = {
        let args = texts.programs[slots.attn_prep_nope].args(&[
            sc.q_buf,
            sc.kv_buf,
            sc.cursor,
            layout.rope_cos,
            layout.rope_sin,
            sc.query(layer),
            ls.k_cache,
            ls.v_cache,
        ])?;
        push(Operation::Tpc(bound.launch(b, slots.attn_prep_nope, &args)?), vec![n_q, n_kv])
    };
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
    /// 13 groups: each fuses 3 in-place SWA layers (4g..4g+3, zero swa_stage) + Global layer 4g+3 pre.
    pub(super) pf_group_pre: Vec<PreparedDag>,
    /// 13 short-context Global post DAGs (`base + PREFILL_ROWS <= SWA_RING`): short_stage + 4x short_pair + post.
    pub(super) pf_short_post: Vec<PreparedDag>,
    /// Fused multi-page 4K SRAM FA2 DAGs for chunk 0 (`pages = 1..=4`, 1 call per 16K chunk).
    pub(super) pf_glb_first: [PreparedDag; 4],
    /// Fused 4-page 4K SRAM FA2 DAG for full 16K chunks `c >= 1` (starts in `b`, ends in `b`).
    pub(super) pf_glb_merge4_bb: PreparedDag,
    /// Fused partial-page 4K SRAM FA2 DAGs for tail chunk `c >= 1` (`pages = 1..=3`, starts in `b`).
    pub(super) pf_glb_merge_b: [PreparedDag; 3],
    /// 13 long-context Global post DAGs fusing `gate_f32_{a,b}` + Global layer 4g+3 post.
    pub(super) pf_post_a: Vec<PreparedDag>,
    pub(super) pf_post_b: Vec<PreparedDag>,
}

impl PrefillDags {
    pub(super) fn release(mut self, session: &mut DagSession) {
        let _ = session.release(self.embed_dag);
        for d in self.pf_group_pre.drain(..) {
            let _ = session.release(d);
        }
        for d in self.pf_short_post.drain(..) {
            let _ = session.release(d);
        }
        for d in self.pf_glb_first { let _ = session.release(d); }
        let _ = session.release(self.pf_glb_merge4_bb);
        for d in self.pf_glb_merge_b { let _ = session.release(d); }
        for d in self.pf_post_a.drain(..) {
            let _ = session.release(d);
        }
        for d in self.pf_post_b.drain(..) {
            let _ = session.release(d);
        }
    }
}

fn pf_scratch_reuse(layout: &ModelLayout) -> Vec<Span> {
    let pf = &layout.prefill;
    let mut reuse = vec![
        pf.res_a, pf.res_b, pf.res_c, pf.nrm_a, pf.nrm_b,
        pf.q_buf, pf.kv_buf, pf.gate_buf, pf.q_grouped,
        pf.stage_swa_k, pf.stage_swa_v,
        pf.probs_swa, pf.probs_swa_b, pf.probs_short_a, pf.probs_short_b,
        pf.o_buf, pf.mlp_gate, pf.mlp_up, pf.mlp_act, pf.mlp_down,
    ];
    if let Some(f) = &layout.fp8 {
        reuse.extend([f.prefill.nrm_a, f.prefill.nrm_b, f.prefill.act]);
    }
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

/// Direct in-place SWA-64 attention for one SWA layer (reads `ls.k_cache`/`ls.v_cache` directly; zero copy).
fn append_pf_swa_inplace_nodes(
    nodes: &mut Vec<Node>,
    b: &DagBinder<'_>,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    layer: usize,
    layer_in_group: usize,
) -> Result<()> {
    let ls = &layout.layers[layer];
    let f8 = fp8_ctx(slots, layout, |l| l.prefill);
    let pf = &layout.prefill;
    let probs_slots = [pf.probs_swa, pf.probs_swa_b];
    let mut prev_pv: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    for sub in 0..PF_SWA_SUBS {
        let pp = sub & 1;
        let probs_buf = probs_slots[pp];
        let idx = layer_in_group * PF_SWA_SUBS + sub;
        let q_s = pf.q_swa_sub(sub)?;
        let g_s = pf.gate_swa_sub(sub)?;
        let ao_s = match &layout.fp8 {
            Some(f) => f.pf_ao_swa_sub_slot(layer_in_group, sub)?,
            None => pf.ao_swa_sub_slot(layer_in_group, sub)?,
        };
        let sc_buf = pf.scores_swa_all[idx];
        let ao_buf = pf.ao_grouped_all[idx];
        for op in Dense::attn_scores(PF_SWA_M_ATTN, SWA_RING).products([q_s, ls.k_cache, sc_buf])? {
            nodes.push(Node { op, after: vec![] });
        }
        let sm_args = texts.programs[slots.pf_softmax_sliding].args(&[
            sc_buf, pf.cursors[sub], probs_buf,
        ])?;
        nodes.push(Node { op: Operation::Tpc(bound.launch(b, slots.pf_softmax_sliding, &sm_args)?), after: prev_pv[pp].clone() });
        prev_pv[pp].clear();
        for op in Dense::attn_values(PF_SWA_M_ATTN, SWA_RING).products([probs_buf, ls.v_cache, ao_buf])? {
            let id = nodes.len();
            nodes.push(Node { op, after: vec![] });
            prev_pv[pp].push(id);
        }
        let g_args = scaled_op(b, bound, texts, slots.pf_swa_attn_gate, f8.map(|f| f.0.pf_swa_attn_gate), [ao_buf, g_s], ls.scale, ao_s)?;
        nodes.push(Node { op: g_args, after: vec![] });
    }
    Ok(())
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

fn prepare_pf_glb_4k_multi_dag(
    session: &mut DagSession,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
    num_pages: usize,
    is_chunk0: bool,
) -> Result<PreparedDag> {
    const PAGE: u64 = 4096;
    let pf = &layout.prefill;
    let sc0 = pf.sram_4k_scores[0];
    let sc1 = pf.sram_4k_scores[1];
    let pr0 = pf.sram_4k_probs[0];
    let pr1 = pf.sram_4k_probs[1];
    let pv0 = pf.sram_4k_pv[0];
    let pv1 = pf.sram_4k_pv[1];
    // Reused full spans: SRAM scores/probs/pv + accums (when num_pages > 2, accums cycle a->b->a->b)
    let mut reuse = vec![sc0, sc1, pr0, pr1, pv0, pv1];
    for s in 0..PF_SUBS {
        reuse.push(pf.accums[s].o[0]);
        reuse.push(pf.accums[s].ml[0]);
        reuse.push(pf.accums[s].o[1]);
        reuse.push(pf.accums[s].ml[1]);
    }
    let row_bytes = u64::from(HEAD_DIM) * 2;
    let q_head_bytes = u64::from(PF_M_ATTN) * row_bytes;
    let page_bytes = PAGE * row_bytes;
    let ml_bytes = u64::from(PF_M_ATTN) * u64::from(HEAD_DIM) * 4 * 2; // 0.5 MiB per (page, sub)
    let ml_head_bytes = ml_bytes / 2;
    let bf = |sp: Span, stride: u32| Bf16Matrix::new(sp.address(), sp.bytes(), stride);

    Ok(session.prepare_tiled_windows_reusing(&reuse, |b| {
        let mut nodes: Vec<Node> = Vec::with_capacity(num_pages * PF_SUBS * 7);
        let mut prev_sm: [Option<usize>; 2] = [None, None];
        let mut prev_pv: [Option<usize>; 2] = [None, None];
        let mut prev_ac: Option<usize> = None;
        let mut prev_sub_ac: [Option<usize>; PF_SUBS] = [None; PF_SUBS];
        // Chunk 0 starts with page 0 writing acc[0] (first), page 1 merging 0->1, page 2 merging 1->0, page 3 merging 0->1.
        // Chunks c >= 1 start with live accumulator in acc[1] (b): page 0 merges 1->0, page 1 merges 0->1, page 2 merges 1->0, page 3 merges 0->1.
        for q in 0..num_pages {
            let first_page = is_chunk0 && q == 0;
            let acc_slot = if first_page {
                slots.pf_online_accum_4k_first
            } else {
                slots.pf_online_accum_4k_merge
            };
            let (in_acc, out_acc) = if first_page {
                (2usize, 0usize)
            } else if is_chunk0 {
                // q=1: 0->1, q=2: 1->0, q=3: 0->1
                if q % 2 == 1 { (0, 1) } else { (1, 0) }
            } else {
                // c>=1 starts in 1: q=0: 1->0, q=1: 0->1, q=2: 1->0, q=3: 0->1
                if q % 2 == 0 { (1, 0) } else { (0, 1) }
            };
            let k_h0 = layout.stage_k.subspan((q as u64 * PAGE) * row_bytes, page_bytes)?;
            let k_h1 = layout.stage_k.subspan((u64::from(KV_CHUNK) + q as u64 * PAGE) * row_bytes, page_bytes)?;
            let v_src = if q < 2 { layout.stage_v0 } else { layout.stage_v1 };
            let vq = (q & 1) as u64;
            let v_h0 = v_src.subspan((vq * PAGE) * row_bytes, page_bytes)?;
            let v_h1 = v_src.subspan((u64::from(PV_CHUNK) + vq * PAGE) * row_bytes, page_bytes)?;
            let sm_slot = slots.pf_online_softmax_4k[q];

            for s in 0..PF_SUBS {
                let q_s = pf.q_sub(s)?;
                let q_h0 = q_s.subspan(0, q_head_bytes)?;
                let q_h1 = q_s.subspan(q_head_bytes, q_head_bytes)?;
                let acc_s = &pf.accums[s];
                // Disjoint chunk_ml slice from pf.glb_scores[0] (64 MiB -> 32 x 0.5 MiB = 16 MiB)
                let ml_slot = (q * PF_SUBS + s) as u64;
                let ml_full = pf.glb_ml_pool.subspan(ml_slot * ml_bytes, ml_bytes)?;
                let ml_h0 = ml_full.subspan(0, ml_head_bytes)?;
                let ml_h1 = ml_full.subspan(ml_head_bytes, ml_head_bytes)?;

                // Head 0 Q@K^T -> BF16 sc0 in SRAM (waits only on prev_sm[0])
                let g0 = Gemm::bf16_nk(
                    PF_M_ATTN, HEAD_DIM, PAGE as u32,
                    bf(q_h0, HEAD_DIM), bf(k_h0, HEAD_DIM), bf(sc0, PAGE as u32),
                )?;
                let g0 = g0.with_row_loop().or_else(|| g0.with_row_block(512)).unwrap_or(g0);
                nodes.push(Node { op: Operation::Gemm(g0), after: prev_sm[0].into_iter().collect() });

                // Head 0 branch-free VLM softmax (BF16 sc0 -> pr0, ml_h0) (waits only on prev_pv[0])
                let sm0_args = texts.programs[sm_slot].args(&[
                    sc0, pf.cursors[s], layout.stage_cs, pr0, ml_h0,
                ])?;
                let sm0_id = nodes.len();
                nodes.push(Node { op: Operation::Tpc(bound.launch(b, sm_slot, &sm0_args)?), after: prev_pv[0].into_iter().collect() });
                prev_sm[0] = Some(sm0_id);

                // Head 1 Q@K^T -> BF16 sc1 in SRAM (OVERLAPS WITH sm0!)
                let g1 = Gemm::bf16_nk(
                    PF_M_ATTN, HEAD_DIM, PAGE as u32,
                    bf(q_h1, HEAD_DIM), bf(k_h1, HEAD_DIM), bf(sc1, PAGE as u32),
                )?;
                let g1 = g1.with_row_loop().or_else(|| g1.with_row_block(512)).unwrap_or(g1);
                nodes.push(Node { op: Operation::Gemm(g1), after: prev_sm[1].into_iter().collect() });

                // Head 0 P@V -> pv0 (waits on prev_ac; OVERLAPS WITH sm1!)
                let p0 = Gemm::bf16(
                    PF_M_ATTN, PAGE as u32, HEAD_DIM,
                    bf(pr0, PAGE as u32), bf(v_h0, HEAD_DIM), bf(pv0, HEAD_DIM),
                )?;
                let p0_id = nodes.len();
                nodes.push(Node { op: Operation::Gemm(p0), after: prev_ac.into_iter().collect() });
                prev_pv[0] = Some(p0_id);

                // Head 1 branch-free VLM softmax (sc1 -> pr1, ml_h1)
                let sm1_args = texts.programs[sm_slot].args(&[
                    sc1, pf.cursors[s], layout.stage_cs, pr1, ml_h1,
                ])?;
                let sm1_id = nodes.len();
                nodes.push(Node { op: Operation::Tpc(bound.launch(b, sm_slot, &sm1_args)?), after: prev_pv[1].into_iter().collect() });
                prev_sm[1] = Some(sm1_id);

                // Head 1 P@V -> pv1
                let p1 = Gemm::bf16(
                    PF_M_ATTN, PAGE as u32, HEAD_DIM,
                    bf(pr1, PAGE as u32), bf(v_h1, HEAD_DIM), bf(pv1, HEAD_DIM),
                )?;
                let p1_id = nodes.len();
                nodes.push(Node { op: Operation::Gemm(p1), after: prev_ac.into_iter().collect() });
                prev_pv[1] = Some(p1_id);

                // FA2 online accum merge (waits on prev_sub_ac[s] for WAR on acc_s.o[out_acc] when cycling pages)
                let ac_args = texts.programs[acc_slot].args(&[
                    pv0, pv1, ml_full,
                    acc_s.o[in_acc], acc_s.ml[in_acc],
                    acc_s.o[out_acc], acc_s.ml[out_acc],
                ])?;
                let ac_id = nodes.len();
                nodes.push(Node { op: Operation::Tpc(bound.launch(b, acc_slot, &ac_args)?), after: prev_sub_ac[s].into_iter().collect() });
                prev_ac = Some(ac_id);
                prev_sub_ac[s] = Some(ac_id);
            }
        }
        Ok(b.with_tiled_reuse(nodes, &reuse).map_err(|e| format!("pf_glb_4k_multi({num_pages},{is_chunk0}) edges: {e}"))?)
    }).map_err(|e| format!("pf_glb_4k_multi({num_pages},{is_chunk0}) prep: {e}"))?)
}

fn prepare_prefill_dags(
    session: &mut DagSession,
    bound: &Bound<'_>,
    slots: Slots,
    texts: &Texts,
    layout: &ModelLayout,
) -> Result<PrefillDags> {
    let embed_dag = session.prepare(|b| build_pf_embed_nodes(b, bound, slots, texts, layout))?;
    let pf_reuse = pf_scratch_reuse(layout);
    let n_groups = N_LAYERS / 4;

    // 1. 13 fused prefill groups: 3 in-place SWA layers + Global layer pre
    let mut pf_group_pre = Vec::with_capacity(n_groups);
    let mut pf_short_post = Vec::with_capacity(n_groups);
    let mut pf_post_a = Vec::with_capacity(n_groups);
    let mut pf_post_b = Vec::with_capacity(n_groups);
    for g in 0..n_groups {
        let base_l = 4 * g;
        let full_l = base_l + 3;
        pf_group_pre.push(session.prepare_tiled_windows_reusing(&pf_reuse, |b| {
            let mut nodes = Vec::with_capacity(128);
            let mut prev_tail: Option<usize> = None;
            for (idx, l) in (base_l..full_l).enumerate() {
                let start = nodes.len();
                append_pf_pre_nodes(&mut nodes, b, bound, slots, texts, layout, l)?;
                if let Some(t) = prev_tail { nodes[start].after.push(t); }
                append_pf_swa_inplace_nodes(&mut nodes, b, bound, slots, texts, layout, l, idx)?;
                let ao_in = layout.fp8.map_or(layout.prefill.ao_flat_swa[idx], |f| f.pf_ao_swa[idx]);
                append_pf_post_nodes(&mut nodes, b, bound, slots, texts, layout, l, ao_in)?;
                prev_tail = Some(nodes.len() - 1);
            }
            let start = nodes.len();
            append_pf_pre_nodes(&mut nodes, b, bound, slots, texts, layout, full_l)?;
            if let Some(t) = prev_tail { nodes[start].after.push(t); }
            Ok(b.with_tiled_reuse(nodes, &pf_reuse).map_err(|e| format!("pf_group_pre[{g}] edges: {e}"))?)
        }).map_err(|e| format!("pf_group_pre[{g}] prep: {e}"))?);

        // Short-context Global post (base + PREFILL_ROWS <= SWA_RING): short_stage + 8x 64-token attention + post
        let ls = &layout.layers[full_l];
        let pf = &layout.prefill;
        let f8 = fp8_ctx(slots, layout, |l| l.prefill);
        let pf_ao_in = f8_in(f8, |a| a.ao, pf.ao_flat);
        let pf_ao_sub = |s: usize| -> Result<Span> {
            match &layout.fp8 {
                Some(f) => f.pf_ao_sub(s),
                None => pf.ao_sub(s),
            }
        };
        let k0 = ls.k_chunk(0)?;
        let v0 = ls.v_half_chunk(0)?;
        pf_short_post.push(session.prepare_tiled_windows_reusing(&pf_reuse, |b| {
            let mut nodes = Vec::with_capacity(80);
            let st_args = texts.programs[slots.short_stage].args(&[k0, v0, pf.stage_swa_k, pf.stage_swa_v])?;
            nodes.push(Node { op: Operation::Tpc(bound.launch(b, slots.short_stage, &st_args)?), after: vec![] });
            let probs_slots = [pf.probs_short_a, pf.probs_short_b];
            let mut prev_pv: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
            for sub in 0..PF_SUBS {
                let pp = sub & 1;
                let probs_buf = probs_slots[pp];
                let q_s = pf.q_sub(sub)?;
                let g_s = pf.gate_sub(sub)?;
                let ao_s = pf_ao_sub(sub)?;
                let sc_s = pf.scores_swa_all[sub].subspan(0, pf.scores_short_a.bytes())?;
                let aog_s = pf.ao_grouped_all[sub].subspan(0, pf.ao_short_a.bytes())?;
                for op in Dense::attn_scores(PF_M_ATTN, SWA_RING).products([q_s, pf.stage_swa_k, sc_s])? {
                    nodes.push(Node { op, after: vec![] });
                }
                let sm = texts.programs[slots.pf_softmax_short_full].args(&[sc_s, pf.cursors[sub], probs_buf])?;
                nodes.push(Node { op: Operation::Tpc(bound.launch(b, slots.pf_softmax_short_full, &sm)?), after: prev_pv[pp].clone() });
                prev_pv[pp].clear();
                for op in Dense::attn_values(PF_M_ATTN, SWA_RING).products([probs_buf, pf.stage_swa_v, aog_s])? {
                    let id = nodes.len();
                    nodes.push(Node { op, after: vec![] });
                    prev_pv[pp].push(id);
                }
                let op = scaled_op(b, bound, texts, slots.pf_attn_gate, f8.map(|f| f.0.pf_attn_gate), [aog_s, g_s], ls.scale, ao_s)?;
                nodes.push(Node { op, after: vec![] });
            }
            append_pf_post_nodes(&mut nodes, b, bound, slots, texts, layout, full_l, pf_ao_in)?;
            Ok(b.with_tiled_reuse(nodes, &pf_reuse).map_err(|e| format!("pf_short_post[{g}] edges: {e}"))?)
        }).map_err(|e| format!("pf_short_post[{g}] prep: {e}"))?);

        // Long-context Global post_a / post_b (fusing 8x gate_f32 + post)
        for (acc_idx, dst_vec) in [(0usize, &mut pf_post_a), (1usize, &mut pf_post_b)] {
            dst_vec.push(session.prepare_tiled_windows_reusing(&pf_reuse, |b| {
                let mut nodes = Vec::with_capacity(24);
                for s in 0..PF_SUBS {
                    let op = scaled_op(
                        b,
                        bound,
                        texts,
                        slots.pf_attn_gate_f32,
                        f8.map(|f| f.0.pf_attn_gate_f32),
                        [pf.accums[s].o[acc_idx], pf.gate_sub(s)?],
                        ls.scale,
                        pf_ao_sub(s)?,
                    )?;
                    nodes.push(Node { op, after: vec![] });
                }
                append_pf_post_nodes(&mut nodes, b, bound, slots, texts, layout, full_l, pf_ao_in)?;
                Ok(b.with_tiled_reuse(nodes, &pf_reuse).map_err(|e| format!("pf_post[{g},{acc_idx}] edges: {e}"))?)
            }).map_err(|e| format!("pf_post[{g},{acc_idx}] prep: {e}"))?);
        }
    }

    // 2. 8 shared fused multi-page 4K SRAM FA2 DAGs (1 run_streamed call per 16K chunk!)
    let pf_glb_first = [
        prepare_pf_glb_4k_multi_dag(session, bound, slots, texts, layout, 1, true)?,
        prepare_pf_glb_4k_multi_dag(session, bound, slots, texts, layout, 2, true)?,
        prepare_pf_glb_4k_multi_dag(session, bound, slots, texts, layout, 3, true)?,
        prepare_pf_glb_4k_multi_dag(session, bound, slots, texts, layout, 4, true)?,
    ];
    let pf_glb_merge4_bb = prepare_pf_glb_4k_multi_dag(session, bound, slots, texts, layout, 4, false)?;
    let pf_glb_merge_b = [
        prepare_pf_glb_4k_multi_dag(session, bound, slots, texts, layout, 1, false)?,
        prepare_pf_glb_4k_multi_dag(session, bound, slots, texts, layout, 2, false)?,
        prepare_pf_glb_4k_multi_dag(session, bound, slots, texts, layout, 3, false)?,
    ];

    Ok(PrefillDags {
        embed_dag,
        pf_group_pre,
        pf_short_post,
        pf_glb_first,
        pf_glb_merge4_bb,
        pf_glb_merge_b,
        pf_post_a,
        pf_post_b,
    })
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
            let sz_sc4k = u64::from(PF_M_ATTN) * 4096 * 2;
            let sz_pr4k = u64::from(PF_M_ATTN) * 4096 * 2;
            let sz_pv4k = u64::from(PF_M_ATTN) * u64::from(HEAD_DIM) * 2;
            let fa4k_sram = (sz_sc4k + sz_pr4k + sz_pv4k) * 2;
            let total_sram = dense_sram.max(fa4k_sram);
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

            // Alias SRAM[0..32.5 MiB] for prefill 4K FA2
            let mut poff = 0u64;
            let mut ptake = |len: u64| -> Result<Span> {
                let sp = sram.span().subspan(poff, len)?;
                poff += len;
                Ok(sp)
            };
            layout.prefill.sram_4k_scores = [ptake(sz_sc4k)?, ptake(sz_sc4k)?];
            layout.prefill.sram_4k_probs = [ptake(sz_pr4k)?, ptake(sz_pr4k)?];
            layout.prefill.sram_4k_pv = [ptake(sz_pv4k)?, ptake(sz_pv4k)?];
        }

        let bound = texts.stage(|_, k| {
            let h = session.stage_kernel(&k)?;
            Ok((h, k))
        })?;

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
        let prefill_dags = prepare_prefill_dags(&mut session, &bound, slots, &texts, &layout)?;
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

        let store = SafetensorsStore::open(model_dir)?;
        let t_up = std::time::Instant::now();
        upload_all_weights(&mut session, hbm, &layout, &store, spec, fp8_files, live)?;
        if fp8 {
            eprintln!(
                "[mg-direct] FP8 dense weights quantised and uploaded in {:.1} s",
                t_up.elapsed().as_secs_f64()
            );
        }
        eprintln!("[mg-direct] weights uploaded");

        Ok(Self {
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
        })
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
    /// tapped planes.
    fn run_beside(
        taps: Option<&mut Taps>,
        session: &mut DagSession,
        seq: &[&PreparedDag],
    ) -> Result<()> {
        match taps {
            Some(taps) => taps.beside(|| session.run_sequence(seq))??,
            None => session.run_sequence(seq)?,
        };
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
        Self::run_beside(self.taps.as_mut(), &mut self.session, &seq)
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
        for s in 0..PF_SUBS {
            let c = (base + (s as u32) * super::PF_SUB) as i32;
            self.session.upload_range(
                self.hbm,
                self.layout.offset(pf.cursors[s]),
                &c.to_le_bytes(),
            )?;
        }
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
        let active = active_chunks_for(base + PREFILL_ROWS - 1);
        let use_short_glb = base + PREFILL_ROWS <= SWA_RING;
        let pfd = &self.prefill_dags;
        let prof = base == 0 && std::env::var_os("GAUDIUM_MG_PF_PROF").is_some();
        let t_all = std::time::Instant::now();
        let mut t_pre_swa = 0.0f64;
        let mut t_glb = 0.0f64;
        if embeds.is_empty() {
            self.session.run_streamed(&pfd.embed_dag)?;
        }
        for g in 0..pfd.pf_group_pre.len() {
            let t0 = std::time::Instant::now();
            self.session.run_streamed(&pfd.pf_group_pre[g])?;
            let t1 = std::time::Instant::now();
            t_pre_swa += (t1 - t0).as_secs_f64() * 1e3;
            if use_short_glb {
                self.session.run_streamed(&pfd.pf_short_post[g])?;
            } else {
                let stages = &self.stage_dags[g];
                let n = active.clamp(1, stages.len());
                let total_pages = (base + PREFILL_ROWS).div_ceil(4096) as usize;
                for (c, stage) in stages[..n].iter().enumerate() {
                    self.session.run_streamed(stage)?;
                    let pages_in_chunk = total_pages.saturating_sub(c * 4).clamp(1, 4);
                    if c == 0 {
                        self.session.run_streamed(&pfd.pf_glb_first[pages_in_chunk - 1])?;
                    } else if pages_in_chunk == 4 {
                        self.session.run_streamed(&pfd.pf_glb_merge4_bb)?;
                    } else {
                        self.session.run_streamed(&pfd.pf_glb_merge_b[pages_in_chunk - 1])?;
                    }
                }
                if total_pages % 2 == 1 {
                    self.session.run_streamed(&pfd.pf_post_a[g])?;
                } else {
                    self.session.run_streamed(&pfd.pf_post_b[g])?;
                }
            }
            t_glb += t1.elapsed().as_secs_f64() * 1e3;
        }
        if prof {
            eprintln!(
                "[mg-pf-prof] chunk0 total={:.2}ms: swa39+pre(13)={:.2}ms glb13+post(13)={:.2}ms",
                t_all.elapsed().as_secs_f64() * 1e3,
                t_pre_swa,
                t_glb,
            );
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
        Self::run_beside(self.taps.as_mut(), &mut self.session, &seq)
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

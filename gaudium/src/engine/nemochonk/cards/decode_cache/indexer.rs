//! The attention steps of a stage as nodes, and the scratch memory of a block.

use super::ctrl::DecodeProgramKey;
use super::mixer_input::MixerInput;
use super::stage_plan::PinnedLauncher;
use super::wide_moe::ExpertClass;
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::fp8_linear::{fanout_scratch_bytes, linear_scratch_bytes};
use crate::engine::nemochonk::cards::stage_loader::{
    FfnWeightsPlan, MixerWeightsPlan, SparseMqaWeightSpans, SparseMqaWeightsPlan,
};
use crate::engine::nemochonk::experts::dense::{DenseFfnConfig, DenseFfnScratchLayout};
use crate::engine::nemochonk::experts::moe::{emit_bf16_nk_rows, MoeBlockConfig, MoeScratchLayout};
use crate::engine::nemochonk::experts::weights::DensePrecision;
use crate::engine::nemochonk::recurrent::{GdpGeometry, GDP_DK, GDP_DV, GDP_HOUSEHOLDER};
use crate::engine::nemochonk::sparse::{
    bitmap_groups, dsa_dag_predecessors, dsa_step_access, indexer_two_stage_batches, lower_idx_prep,
    lower_indexer_scan, lower_layernorm, DsaAttnDecodeWork, DsaGeometry, DsaIndexerWork,
    DsaLayerCache, DsaStep, DSA_HEAD_DIM, DSA_IDX_HEAD_DIM, DSA_STAGE1_CHUNK,
};
use crate::engine::nemochonk::spec::{DsaSharing, NemoChonkSpec};
use crate::engine::nemochonk::state::BoundSparseBlock;
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::{Node, Operation};
use std::collections::{BTreeMap, BTreeSet};

pub(in crate::engine::nemochonk::cards) fn push_unique_span(reuse: &mut Vec<Span>, seen: &mut BTreeSet<(u64, u64)>, span: Span) {
    if seen.insert((span.address(), span.bytes())) {
        reuse.push(span);
    }
}

pub(in crate::engine::nemochonk::cards) fn push_dsa_step(
    launcher: &dyn PinnedLauncher,
    step: &DsaStep,
    after: Vec<usize>,
    nodes: &mut Vec<Node>,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<Vec<usize>, String> {
    let op = match step {
        DsaStep::Product(op) => op.clone(),
        DsaStep::Kernel(pin, tensors, scalars) => {
            on_pinned(pin)?;
            Operation::Tpc(launcher.launch_pinned(pin, tensors, scalars)?)
        }
    };
    let idx = nodes.len();
    nodes.push(Node { op, after });
    Ok(vec![idx])
}

/// Appends a slice of [`DsaStep`]s with transitively-reduced dataflow dependencies from
/// [`dsa_dag_predecessors`], attaching `entry_deps` to every root step and returning the
/// sink node indices (nodes with no later consumer inside `steps`).
/// `made` names memory that earlier nodes fill: a step that reads it waits for its node.
// TODO(rusty-bends-overhaul): a step that reads a span of `made` always waits for the node that fills it.
///
/// Unlocks MME/TPC overlap inside two-stage indexer scans (`MME(b+1) || score/sel1/pack1(b)`),
/// parallel indexer projections (`layernorm+wq_b || wk || weights_proj`), and concurrent attention
/// `Q/K/V` projections + `dsa_kv_write` during long-context index selection.
pub(in crate::engine::nemochonk::cards) fn append_dsa_steps_dataflow(
    launcher: &dyn PinnedLauncher,
    steps: &[DsaStep],
    entry_deps: &[usize],
    made: &[(Span, usize)],
    nodes: &mut Vec<Node>,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<Vec<usize>, String> {
    if steps.is_empty() {
        return Ok(entry_deps.to_vec());
    }
    let preds = dsa_dag_predecessors(steps, &[]).map_err(|e| e.to_string())?;
    let base = nodes.len();
    let mut consumed = vec![false; steps.len()];
    for (i, step) in steps.iter().enumerate() {
        let mut after: Vec<usize> = if preds[i].is_empty() {
            entry_deps.to_vec()
        } else {
            for &p in &preds[i] {
                consumed[p] = true;
            }
            preds[i].iter().map(|&p| base + p).collect()
        };
        if !made.is_empty() {
            let reads = dsa_step_access(step).reads;
            for &(span, node) in made {
                let (from, to) = (span.address(), span.address() + span.bytes());
                if reads.iter().any(|r| r.start < to && from < r.end) {
                    after.push(node);
                }
            }
        }
        let op = match step {
            DsaStep::Product(op) => op.clone(),
            DsaStep::Kernel(pin, tensors, scalars) => {
                on_pinned(pin)?;
                Operation::Tpc(launcher.launch_pinned(pin, tensors, scalars)?)
            }
        };
        nodes.push(Node { op, after });
    }
    let mut tails = Vec::new();
    for (i, &is_used) in consumed.iter().enumerate() {
        if !is_used {
            tails.push(base + i);
        }
    }
    if tails.is_empty() {
        tails.push(base + steps.len() - 1);
    }
    Ok(tails)
}

/// The `wq`, `wk` and `wv` products of a Sparse MQA block, in the format of its weights. Gives the
/// nodes that fill `[s_q, s_ki, s_vi]`, in this order. With `q_apart` the queries do not wait for the
/// keys and values: on long tiles they are scaled back on the TPCs while the MMEs go on.
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn emit_sparse_qkv(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    q_apart: bool,
    rows: u32,
    d: u32,
    h_q: u32,
    precision: DensePrecision,
    input: &MixerInput,
    sw: SparseMqaWeightSpans,
    [s_q, s_ki, s_vi]: [Span; 3],
    after: &[usize],
    sc: &mut ScratchBump,
    nodes: &mut Vec<Node>,
) -> Result<Vec<usize>, String> {
    let q_dim = h_q * DSA_HEAD_DIM;
    match precision {
        DensePrecision::Bf16 => {
            let s_h = input.rows()?;
            let mut tails = emit_bf16_nk_rows(rows, d, q_dim, [s_h, sw.wq, s_q], after, nodes)?;
            tails.extend(emit_bf16_nk_rows(rows, d, DSA_HEAD_DIM, [s_h, sw.wk, s_ki], after, nodes)?);
            tails.extend(emit_bf16_nk_rows(rows, d, DSA_HEAD_DIM, [s_h, sw.wv, s_vi], after, nodes)?);
            Ok(tails)
        }
        DensePrecision::Fp8 => {
            let projs = [
                (q_dim, sw.wq, sw.wq_scale.ok_or("FP8 SparseMqa missing wq_scale")?, s_q),
                (DSA_HEAD_DIM, sw.wk, sw.wk_scale.ok_or("FP8 SparseMqa missing wk_scale")?, s_ki),
                (DSA_HEAD_DIM, sw.wv, sw.wv_scale.ok_or("FP8 SparseMqa missing wv_scale")?, s_vi),
            ];
            let groups = [&projs[..1], &projs[1..]];
            let groups = if q_apart { &groups[..] } else { &[&projs[..]][..] };
            input.emit_fp8_products(launcher, on_pinned, rows, d, groups, after, sc, nodes)
        }
    }
}

/// The scan of the index, the Q/K/V products and the attention of a Sparse MQA block. Under
/// `decode_idx_fastpath` they are one dataflow subgraph: the products and `dsa_kv_write` run beside
/// the scan, and its chunks beside their scoring. Otherwise they run in turn. Gives the last nodes.
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn emit_sparse_steps(
    launcher: &dyn PinnedLauncher,
    geom: DsaGeometry,
    rows: u32,
    d: u32,
    precision: DensePrecision,
    input: MixerInput,
    sw: SparseMqaWeightSpans,
    qkv: [Span; 3],
    idx_steps: Vec<DsaStep>,
    attn_steps: Vec<DsaStep>,
    sc: &mut ScratchBump,
    nodes: &mut Vec<Node>,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<Vec<usize>, String> {
    let h_q = geom.q_heads;
    if !geom.decode_idx_fastpath {
        let mut after = input.deps.clone();
        for step in &idx_steps {
            after = push_dsa_step(launcher, step, after, nodes, on_pinned)?;
        }
        after = emit_sparse_qkv(launcher, on_pinned, false, rows, d, h_q, precision, &input, sw, qkv, &after, sc, nodes)?;
        for step in &attn_steps {
            after = push_dsa_step(launcher, step, after, nodes, on_pinned)?;
        }
        return Ok(after);
    }
    let mut steps = idx_steps;
    let mut made = Vec::new();
    match precision {
        DensePrecision::Bf16 => {
            let mut products = Vec::new();
            emit_sparse_qkv(launcher, on_pinned, false, rows, d, h_q, precision, &input, sw, qkv, &[], sc, &mut products)?;
            steps.extend(products.into_iter().map(|n| DsaStep::Product(n.op)));
        }
        // An FP8 product comes with launches of its own, which are no steps: they go ahead of them.
        DensePrecision::Fp8 => {
            let done = emit_sparse_qkv(launcher, on_pinned, false, rows, d, h_q, precision, &input, sw, qkv, &input.deps, sc, nodes)?;
            made.extend(qkv.into_iter().zip(done));
        }
    }
    steps.extend(attn_steps);
    append_dsa_steps_dataflow(launcher, &steps, &input.deps, &made, nodes, on_pinned)
}

/// The trunk and draft share the same scratch layout, key precision and exact
/// top-k order. Only the draft can stop after preparing the cache for priming.
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn decode_indexer_scan(
    geom: DsaGeometry,
    rows: u32,
    active_keys: u32,
    raw_bf16: bool,
    s_iq: Span,
    s_weff: Span,
    cache: DsaLayerCache,
    s_cur_4: Span,
    s_opos: Span,
    sc: &mut ScratchBump,
    mut reuse: impl FnMut(Span),
) -> Result<Vec<DsaStep>, String> {
    let h_idx = geom.idx_heads;
    // The caller takes the score precision from the bucket alone, so a step of several rows selects
    // what single-row steps select. The fast path changes batches and order, never the rounding.
    let use_two_stage = geom.uses_two_stage_scan(active_keys, rows, raw_bf16);
    let raw_el = if raw_bf16 { 2u64 } else { 4u64 };
    let idx_work = if !use_two_stage {
        let s_raw = sc.take(active_keys, h_idx * rows, raw_el)?;
        let s_uk = sc.take(active_keys, rows, 4)?;
        let s_bm = sc.take(64, bitmap_groups(active_keys) * rows, 4)?;
        if active_keys > DSA_STAGE1_CHUNK && (!geom.decode_idx_fastpath || !raw_bf16) {
            reuse(s_raw);
            reuse(s_uk);
        }
        DsaIndexerWork {
            chunks_batch: 1,
            raw: s_raw,
            raw_alt: None,
            ukey: s_uk,
            bm1: s_bm,
            cand_ukey: None,
            cand_pos: None,
            bm2: None,
        }
    } else {
        let n_chunks = active_keys.div_ceil(DSA_STAGE1_CHUNK);
        let batch = geom.step_chunks_batch(rows, n_chunks);
        let n_batches = indexer_two_stage_batches(active_keys, batch);
        let batch_keys = batch * DSA_STAGE1_CHUNK;
        let s_raw = sc.take(batch_keys, h_idx * rows, raw_el)?;
        let s_uk = sc.take(batch_keys, rows, 4)?;
        let ng1 = bitmap_groups(DSA_STAGE1_CHUNK);
        let s_bm1 = sc.take(64, ng1 * batch * rows, 4)?;
        let s_cand_uk = sc.take(geom.topk, n_chunks * rows, 4)?;
        let s_cand_pos = sc.take(geom.topk, n_chunks * rows, 4)?;
        let ng2 = bitmap_groups(n_chunks * geom.topk);
        let s_bm2 = sc.take(64, ng2 * rows, 4)?;
        // TODO(rusty-bends-overhaul): prove `raw_alt` is only allocated when `decode_idx_fastpath`
        // is enabled, `n_batches >= 2`, and `sc.remaining_bytes()` covers `raw_bytes + 4 MiB`
        // downstream headroom so ping-pong never triggers a stage scratch overflow.
        let raw_bytes = u64::from(batch_keys)
            .saturating_mul(u64::from(h_idx * rows))
            .saturating_mul(raw_el);
        let s_raw_alt = if geom.decode_idx_fastpath
            && n_batches >= 2
            && sc.remaining_bytes() >= raw_bytes.saturating_add(4 << 20)
        {
            let alt = sc.take(batch_keys, h_idx * rows, raw_el)?;
            reuse(alt);
            Some(alt)
        } else {
            None
        };
        for sp in [s_raw, s_uk, s_bm1, s_cand_uk, s_cand_pos, s_bm2] {
            reuse(sp);
        }
        DsaIndexerWork {
            chunks_batch: batch,
            raw: s_raw,
            raw_alt: s_raw_alt,
            ukey: s_uk,
            bm1: s_bm1,
            cand_ukey: Some(s_cand_uk),
            cand_pos: Some(s_cand_pos),
            bm2: Some(s_bm2),
        }
    };
    lower_indexer_scan(
        geom,
        rows,
        active_keys,
        0,
        raw_bf16,
        s_iq,
        s_weff,
        &cache,
        s_cur_4,
        &idx_work,
        s_opos,
    )
    .map_err(|e| e.to_string())
}

/// Lower the full indexer for both decode planners. A shared layer consumes
/// its source's positions and leaves the indexer cache untouched.
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::nemochonk::cards) fn lower_decode_indexer(
    dsa_geom: DsaGeometry,
    key: DecodeProgramKey,
    bs: BoundSparseBlock,
    sp: &SparseMqaWeightsPlan,
    sw: SparseMqaWeightSpans,
    s_h: Option<Span>,
    cursor: Span,
    s_out_pos: Span,
    g_sc: &mut ScratchBump,
    mut reuse: impl FnMut(Span),
) -> Result<Vec<DsaStep>, String> {
    reuse(s_out_pos);
    if matches!(bs.sharing, DsaSharing::Shared) {
        return Ok(Vec::new());
    }
    let s_h = s_h.ok_or("Full Sparse MQA without a BF16 input")?;
    let cache = bs.cache;
    let sub_rows = key.sub_rows;
    let d = dsa_geom.dim;
    let h_idx = dsa_geom.idx_heads;
    let idx_p = sp.indexer.as_ref().ok_or("Full Sparse MQA missing IndexerWeightsPlan")?;
    let idx_w = sw.indexer.ok_or("Full Sparse MQA missing IndexerWeightSpans")?;
    let idx_k_cache = cache.idx_k_cache.ok_or("Full Sparse MQA missing idx_k_cache")?;
    let s_qin = g_sc.take(d, sub_rows, 2)?;
    let s_iq_raw = g_sc.take(h_idx * DSA_IDX_HEAD_DIM, sub_rows, 2)?;
    let s_ik_raw = g_sc.take(DSA_IDX_HEAD_DIM, sub_rows, 2)?;
    let s_iw_raw = g_sc.take(idx_p.weights_proj_pad_rows, sub_rows, 2)?;
    let q_el = if dsa_geom.is_fp8_indexer() { 1u64 } else { 2u64 };
    let s_iq = g_sc.take(DSA_IDX_HEAD_DIM, h_idx * sub_rows, q_el)?;
    let s_weff = g_sc.take(64, sub_rows, 4)?;

    let mut idx_prep_steps = vec![lower_layernorm(
        dsa_geom,
        sub_rows,
        s_h,
        idx_w.q_input_norm_w,
        idx_w.q_input_norm_b,
        s_qin,
    )
    .map_err(|e| e.to_string())?];
    let mut mme_nodes = Vec::new();
    let _ = emit_bf16_nk_rows(
        sub_rows,
        d,
        h_idx * DSA_IDX_HEAD_DIM,
        [s_qin, idx_w.wq_b, s_iq_raw],
        &[],
        &mut mme_nodes,
    )?;
    let _ = emit_bf16_nk_rows(
        sub_rows,
        d,
        DSA_IDX_HEAD_DIM,
        [s_h, idx_w.wk, s_ik_raw],
        &[],
        &mut mme_nodes,
    )?;
    let _ = emit_bf16_nk_rows(
        sub_rows,
        d,
        idx_p.weights_proj_pad_rows,
        [s_h, idx_w.weights_proj_pad, s_iw_raw],
        &[],
        &mut mme_nodes,
    )?;
    for n in mme_nodes {
        idx_prep_steps.push(DsaStep::Product(n.op));
    }
    idx_prep_steps.push(
        lower_idx_prep(
            dsa_geom,
            sub_rows,
            idx_p.weights_proj_pad_rows,
            cache.max_len,
            0,
            s_iq_raw,
            s_ik_raw,
            s_iw_raw,
            idx_w.k_norm_w,
            idx_w.k_norm_b,
            cursor,
            s_iq,
            s_weff,
            idx_k_cache,
            cache.idx_k_scale,
        )
        .map_err(|e| e.to_string())?,
    );
    reuse(idx_k_cache);
    if let Some(iks) = cache.idx_k_scale {
        reuse(iks);
    }
    let active_keys = key.ctx_bucket.min(cache.max_len);
    let raw_bf16 = match key.expert_class {
        ExpertClass::Reading => dsa_geom.prompt_raw_bf16(),
        ExpertClass::Writing => dsa_geom.decode_raw_bf16(active_keys),
    };
    idx_prep_steps.extend(decode_indexer_scan(
        dsa_geom, sub_rows, active_keys, raw_bf16, s_iq, s_weff,
        cache, cursor, s_out_pos, g_sc, reuse,
    )?);
    Ok(idx_prep_steps)
}

/// Conservative upper bound on transient scratch bytes consumed by one block at `sub_rows <= 16`.
pub(super) fn estimate_block_scratch_bytes(
    spec: &NemoChonkSpec,
    blk_plan: &crate::engine::nemochonk::cards::stage_loader::StageBlockPlan,
    gdp_geom: GdpGeometry,
    dsa_geom: DsaGeometry,
    dense_cfgs: &BTreeMap<usize, DenseFfnConfig>,
    moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
    sub_rows: u32,
    ctx_bucket: u32,
    use_wide_moe: bool,
) -> u64 {
    let d = u64::from(spec.dim as u32);
    let r = u64::from(sub_rows);
    let mixer_bytes = match &blk_plan.mixer {
        MixerWeightsPlan::Gdp(gp) => {
            let h = u64::from(gdp_geom.heads);
            let conv_dim = u64::from(gdp_geom.conv_channels);
            let out_dim = h * u64::from(GDP_DV);
            let fp8_bytes = if gp.proj_precision == DensePrecision::Fp8 {
                fanout_scratch_bytes(sub_rows, d as u32, &[conv_dim as u32, out_dim as u32])
                    + linear_scratch_bytes(sub_rows, out_dim as u32, d as u32)
            } else {
                0
            };
            (d * r * 2) * 2
                + conv_dim * r * 2
                + out_dim * r * 4
                + u64::from(gp.decay_pad_rows + gp.beta_pad_rows) * r * 2
                + 64 * r * 4 * (1 + u64::from(GDP_HOUSEHOLDER))
                + u64::from(GDP_DK) * h * r * 4 * (1 + u64::from(GDP_HOUSEHOLDER))
                + u64::from(GDP_DV) * h * r * 4 * (1 + u64::from(GDP_HOUSEHOLDER))
                + fp8_bytes
                + (256 << 10)
        }
        MixerWeightsPlan::SparseMqa(sp) => {
            let h_q = u64::from(dsa_geom.q_heads);
            let h_idx = u64::from(dsa_geom.idx_heads);
            let topk = u64::from(dsa_geom.topk);
            let idx_bytes = if sp.indexer.is_some() {
                let raw_bf16 = dsa_geom.decode_raw_bf16(ctx_bucket);
                let raw_el = if raw_bf16 { 2u64 } else { 4u64 };
                if dsa_geom.decode_idx_fastpath {
                    let use_two_stage = dsa_geom.uses_two_stage_scan(ctx_bucket, sub_rows, raw_bf16);
                    let (scan_keys, raw_banks, cand_bm_bytes) = if !use_two_stage {
                        let bm = u64::from(ctx_bucket.div_ceil(8192)) * 1_024 * r;
                        (u64::from(ctx_bucket), 1u64, bm)
                    } else {
                        let n_chunks = ctx_bucket.div_ceil(DSA_STAGE1_CHUNK);
                        let batch = dsa_geom.step_chunks_batch(sub_rows, n_chunks);
                        let banks = if indexer_two_stage_batches(ctx_bucket, batch) >= 2 {
                            2u64
                        } else {
                            1u64
                        };
                        let cand = u64::from(n_chunks) * topk * r * 8;
                        let bm1 = u64::from(batch) * r * 4_096;
                        let bm2 = u64::from((n_chunks * dsa_geom.topk).div_ceil(8192)) * 1_024 * r;
                        (u64::from(batch * DSA_STAGE1_CHUNK), banks, cand + bm1 + bm2)
                    };
                    d * r * 2
                        + h_idx * u64::from(DSA_IDX_HEAD_DIM) * r * 4
                        + scan_keys * (raw_banks * h_idx * raw_el + 4) * r
                        + cand_bm_bytes
                        + (4 << 20)
                } else {
                    let use_two_stage = DsaGeometry::scan_needs_merge(ctx_bucket, sub_rows);
                    let scan_keys = if !use_two_stage {
                        u64::from(ctx_bucket)
                    } else {
                        let n_chunks = ctx_bucket.div_ceil(DSA_STAGE1_CHUNK);
                        u64::from(dsa_geom.step_chunks_batch(sub_rows, n_chunks) * DSA_STAGE1_CHUNK)
                    };
                    d * r * 2
                        + h_idx * u64::from(DSA_IDX_HEAD_DIM) * r * 4
                        + scan_keys * (h_idx * raw_el + 4) * r
                        + (8 << 20)
                }
            } else {
                0
            };
            let fp8_bytes = if sp.proj_precision == DensePrecision::Fp8 {
                let q_dim = (h_q * u64::from(DSA_HEAD_DIM)) as u32;
                fanout_scratch_bytes(sub_rows, d as u32, &[q_dim, DSA_HEAD_DIM, DSA_HEAD_DIM])
                    + linear_scratch_bytes(sub_rows, q_dim, d as u32)
            } else {
                0
            };
            let attn_bytes = (d * r * 2) * 2
                + h_q * u64::from(DSA_HEAD_DIM) * r * 6
                + DsaAttnDecodeWork::bytes_needed(dsa_geom, sub_rows)
                + fp8_bytes
                + (1 << 20);
            idx_bytes + attn_bytes
        }
    };
    let ffn_bytes = match &blk_plan.ffn {
        FfnWeightsPlan::None => 0,
        FfnWeightsPlan::Dense(_) => dense_cfgs
            .get(&blk_plan.block_idx)
            .and_then(|c| DenseFfnScratchLayout::plan(c, sub_rows).ok())
            .map_or(8 << 20, |l| l.total_bytes + (1 << 20)),
        FfnWeightsPlan::ShortcutMoe(_) => {
            if use_wide_moe {
                // WideMoe executes in its own unit with a fresh `group_work_base`.
                0
            } else {
                moe_cfgs
                    .get(&blk_plan.block_idx)
                    .and_then(|c| MoeScratchLayout::plan(c, sub_rows).ok())
                    .map_or(16 << 20, |l| l.total_bytes + (1 << 20))
            }
        }
    };
    mixer_bytes + ffn_bytes + (2 << 20)
}

//! The sparse attention of a prompt tile: its index scan and its attention.

use super::mask::{stage_cache, Control};
use super::compile::{append_dsa_steps, emit_mixer_write_boundary};
use super::layout::{
    push_compute, push_ctx_compute, FullSparseScanSite, NextReadSpec, PlannedPrefillDag, PrefillCtrlLayout,
    PrefillDagKind, PrefillProgramKey,
};
use super::options::PrefillOptions;
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::decode_cache::{emit_sparse_qkv, MixerFormats, MixerInput, PinnedLauncher};
use crate::engine::nemochonk::cards::direct_stage::{
    hbm_scan_chunk_rows, plan_hbm_indexer_scan, ScratchBump, PREFILL_MIXER_CHUNK_ROWS,
};
use crate::engine::nemochonk::cards::fp8_linear::{
    emit_descale_bf16_pair, emit_fp8_linear_from_quant,
    emit_quant_bf16_row,
};
use crate::engine::nemochonk::cards::residual_write::emit_update_product;
use crate::engine::nemochonk::cards::stage_loader::{IndexerWeightSpans, IndexerWeightsPlan, SparseMqaWeightsPlan, StageBlockPlan};
use crate::engine::nemochonk::experts::dense::emit_fp8_nk_rows;
use crate::engine::nemochonk::experts::moe::emit_bf16_nk_rows;
use crate::engine::nemochonk::experts::weights::DensePrecision;
use crate::engine::nemochonk::sparse::{
    bitmap_groups, lower_contig_kv_attention_wave, lower_dense_short_attention_wave, lower_idx_prep,
    lower_indexer_scan, lower_indexer_sram_stream_part, lower_layernorm,
    lower_sparse_attention_tiled_wave, prefer_sram_stream, DsaAttnTiledWork, DsaContigKvWork,
    DsaDenseShortWork, DsaGeometry, DsaIndexerWork, DsaLayerCache, DsaSramStreamPlan, DsaStep, KeyReach, StreamSplit,
    DSA_ATTN_TILE_Q, DSA_ATTN_WAVE_Q, DSA_HEAD_DIM, DSA_IDX_HEAD_DIM, DSA_STAGE1_CHUNK,
    DSA_STREAM_MAX_PANEL_ROWS, DSA_STREAM_TILE_K,
};
use crate::engine::nemochonk::spec::DsaSharing;
use crate::engine::nemochonk::state::BoundLaneState;
use g2cf_exec::{
    arena::Span,
    packets::dag::Node,
};
use std::collections::BTreeMap;

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_sparse_mqa_mixer(
    launcher: &dyn PinnedLauncher,
    blk_plan: &StageBlockPlan,
    sp: &SparseMqaWeightsPlan,
    arena_base: Span,
    sram_arena: Option<Span>,
    bound_lane: &BoundLaneState,
    dsa_geom: DsaGeometry,
    sparse_index_of_block: &BTreeMap<usize, usize>,
    key: PrefillProgramKey,
    options: PrefillOptions,
    ctrl: &PrefillCtrlLayout,
    d: u32,
    s: u32,
    sub_rows: u32,
    norm_eps: f32,
    max_forget: f32,
    row_dim_bytes: u64,
    row_stream_bytes: u64,
    block_in: Span,
    post_mixer: Span,
    block_work: Span,
    s_out_pos: Span,
    s_h_mix_pair: [Span; 2],
    s_h_mix_fp8_pair: Option<[(Span, Span); 2]>,
    mix_parity: usize,
    mixer_write_next: NextReadSpec,
    cur_h_mix: &mut Option<Span>,
    cur_h_mix_fp8: &mut Option<(Span, Span)>,
    dags: &mut Vec<PlannedPrefillDag>,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<(), String> {
    let sw = sp.bind(
        arena_base
            .subspan(blk_plan.mixer_slice.offset, sp.total_bytes)
            .map_err(|e| e.to_string())?,
    )?;
    let sp_idx = *sparse_index_of_block
        .get(&blk_plan.block_idx)
        .ok_or_else(|| format!("missing Sparse MQA state index for block {}", blk_plan.block_idx))?;
    let bs = bound_lane.sparse[sp_idx];
    let cache = bs.cache;
    let reuse_out_pos = matches!(bs.sharing, DsaSharing::Shared);
    let active_keys = key.ctx_bucket.min(cache.max_len);
    let rd_logit = sw.mixer_read_logit.ok_or("trunk Sparse MQA missing mixer_read_logit")?;
    let wr_logit = sw.mixer_write_logit.ok_or("trunk Sparse MQA missing mixer_write_logit")?;
    let ret_logit = sw.mixer_retention_logit.ok_or("trunk Sparse MQA missing mixer_retention_logit")?;
    let h_q = dsa_geom.q_heads;

    // What the write before left, or else the buffers the first program of a chunk fills. An index
    // scan reads BF16 rows, so FP8 rows alone are enough only without one.
    let formats = MixerFormats::of(sp.proj_precision == DensePrecision::Fp8, sp.indexer.is_some());
    let (h_ready, h_fp8_ready) = (cur_h_mix.take(), cur_h_mix_fp8.take());
    let ready = h_ready.is_some() || (formats == MixerFormats::Fp8 && h_fp8_ready.is_some());
    let input = if ready {
        MixerInput { bf16: h_ready, fp8: h_fp8_ready.map(|(x, scale)| [x, scale]), deps: Vec::new() }
    } else {
        let fp8 = if formats == MixerFormats::Bf16 {
            None
        } else {
            let (x, scale) = s_h_mix_fp8_pair.ok_or("internal: missing FP8 mixer handoff spans")?[mix_parity];
            Some([x, scale])
        };
        let bf16 = (formats != MixerFormats::Fp8).then_some(s_h_mix_pair[mix_parity]);
        MixerInput { bf16, fp8, deps: Vec::new() }
    };
    let opos_row_bytes = u64::from(dsa_geom.topk) * 4;

    // Sub-chunk Sparse MQA at <= PREFILL_MIXER_CHUNK_ROWS (1,024) so large-tile MoE prefill
    // (2,048 / 4,096) keeps attention/indexer scratch & DAG sizes identical to T=1,024 while
    // updating idx_k_cache / kv_cache and causal masks sequentially via `coff = c0` (bit-exact).
    // TODO(rusty-bends-overhaul): sub-chunks partition 0..sub_rows contiguously; chunk c writes
    // KV/indexer slots [cursor + c0 .. cursor + c0 + chunk_rows) before attending and before chunk c+1.
    let mut c0 = 0u32;
    while c0 < sub_rows {
        let chunk_rows = (sub_rows - c0).min(PREFILL_MIXER_CHUNK_ROWS);
        let off_st = u64::from(c0) * row_stream_bytes;
        let len_st = u64::from(chunk_rows) * row_stream_bytes;
        let bi_sub = block_in.subspan(off_st, len_st).map_err(|e| e.to_string())?;
        let pm_sub = post_mixer.subspan(off_st, len_st).map_err(|e| e.to_string())?;
        let opos_sub = s_out_pos
            .subspan(u64::from(c0) * opos_row_bytes, u64::from(chunk_rows) * opos_row_bytes)
            .map_err(|e| e.to_string())?;
        let next_sub = mixer_write_next.slice(c0, chunk_rows, d)?;

        emit_sparse_mqa_mixer_chunk(
            launcher,
            sp,
            &sw,
            sram_arena,
            cache,
            reuse_out_pos,
            active_keys,
            dsa_geom,
            options,
            ctrl,
            d,
            s,
            h_q,
            chunk_rows,
            c0,
            norm_eps,
            max_forget,
            row_dim_bytes,
            row_stream_bytes,
            rd_logit,
            wr_logit,
            ret_logit,
            bi_sub,
            pm_sub,
            block_work,
            opos_sub,
            input.slice(d, c0, chunk_rows)?,
            ready,
            next_sub,
            dags,
            on_pinned,
        )?;
        c0 += chunk_rows;
    }
    Ok(())
}

/// The scratch of the way a tile attends.
pub(super) enum AttnWork {
    Dense(DsaDenseShortWork),
    Contig(DsaContigKvWork),
    Tiled(DsaAttnTiledWork),
}

/// The rows a tile attends for and what it attends to.
#[derive(Clone, Copy)]
pub(super) struct AttnRows {
    pub rows: u32,
    /// The first of them, counted from the tile's cursor.
    pub from: u32,
    /// Queries, keys and values.
    pub qkv: [Span; 3],
    pub cache: DsaLayerCache,
    pub cursor: Span,
    pub out_pos: Span,
    pub out: Span,
}

impl AttnWork {
    /// Every key without a selection when all fit (`GAUDIUM_NEMO_DSA_DENSE_SHORT`), else the exact
    /// mask over the stored keys of a short context (`GAUDIUM_NEMO_DSA_CONTIG_KV`), else the
    /// gathered keys, all in waves of [`DSA_ATTN_WAVE_Q`] rows.
    // TODO(rusty-bends-overhaul): exactly one way applies and its scratch fits what the tile leaves;
    // without both settings every tile gathers its keys. The first two clear the cache behind all
    // rows of their tile, so a tile with padded rows, whose commit wrote only the real ones, gathers.
    pub(super) fn plan(geom: DsaGeometry, keys: u32, rows: u32, padded: bool, sc: &mut ScratchBump) -> Result<Self, String> {
        let wave = rows.min(DSA_ATTN_WAVE_Q);
        if !padded && geom.use_dense_short(keys) {
            let scratch = sc.alloc(DsaDenseShortWork::bytes_needed(geom, keys, wave))?;
            return DsaDenseShortWork::bind(scratch, geom, keys, wave).map(Self::Dense).map_err(|e| e.to_string());
        }
        if !padded && geom.use_contig_kv(keys, rows) {
            let scratch = sc.alloc(DsaContigKvWork::bytes_needed(geom, keys, wave))?;
            return DsaContigKvWork::bind(scratch, geom, keys, wave).map(Self::Contig).map_err(|e| e.to_string());
        }
        let tile = rows.min(DSA_ATTN_TILE_Q);
        let scratch = sc.alloc(DsaAttnTiledWork::bytes_needed(geom, tile, wave))?;
        DsaAttnTiledWork::bind(scratch, geom, tile, wave).map(Self::Tiled).map_err(|e| e.to_string())
    }

    /// The steps for the `rows` rows from `off` on. The first wave may write the tile's keys.
    pub(super) fn wave(&self, geom: DsaGeometry, a: &AttnRows, off: u32, rows: u32, write_kv: bool) -> Result<Vec<DsaStep>, String> {
        let [q, k, v] = a.qkv;
        match self {
            Self::Dense(work) => lower_dense_short_attention_wave(
                geom, a.rows, off, rows, write_kv, a.from, q, k, v, &a.cache, a.cursor, work, a.out,
            ),
            Self::Contig(work) => lower_contig_kv_attention_wave(
                geom, a.rows, off, rows, write_kv, a.from, q, k, v, &a.cache, a.cursor, a.out_pos, work, a.out,
            ),
            Self::Tiled(work) => lower_sparse_attention_tiled_wave(
                geom, a.rows, off, rows, write_kv, a.from, q, k, v, &a.cache, a.cursor, a.out_pos, work, a.out,
            ),
        }
        .map_err(|e| e.to_string())
    }

    /// The spans the steps of a wave use in turn, the first one with the keys it writes.
    pub(super) fn reuse_spans(&self, cache: &DsaLayerCache, first: bool) -> Vec<Span> {
        let mut reuse = match self {
            Self::Dense(work) => work.reuse_spans(),
            Self::Contig(work) => work.reuse_spans(),
            Self::Tiled(work) => work.reuse_spans(),
        };
        if first {
            reuse.extend([cache.k_cache, cache.v_cache]);
            reuse.extend(cache.kv_scale);
        }
        reuse
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn emit_sparse_mqa_mixer_chunk(
    launcher: &dyn PinnedLauncher,
    sp: &SparseMqaWeightsPlan,
    sw: &crate::engine::nemochonk::cards::stage_loader::SparseMqaWeightSpans,
    sram_arena: Option<Span>,
    cache: DsaLayerCache,
    reuse_out_pos: bool,
    active_keys: u32,
    dsa_geom: DsaGeometry,
    options: PrefillOptions,
    ctrl: &PrefillCtrlLayout,
    d: u32,
    s: u32,
    h_q: u32,
    sub_rows: u32,
    chunk_row_offset: u32,
    norm_eps: f32,
    max_forget: f32,
    row_dim_bytes: u64,
    row_stream_bytes: u64,
    rd_logit: Span,
    wr_logit: Span,
    ret_logit: Span,
    block_in: Span,
    post_mixer: Span,
    block_work: Span,
    s_out_pos: Span,
    input: MixerInput,
    ready: bool,
    mixer_write_next: NextReadSpec,
    dags: &mut Vec<PlannedPrefillDag>,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<(), String> {
    let mut sc = ScratchBump::new(block_work);
    let s_u = sc.take(d, sub_rows, 2)?;
    let s_q = sc.take(h_q * DSA_HEAD_DIM, sub_rows, 2)?;
    let s_ki = sc.take(DSA_HEAD_DIM, sub_rows, 2)?;
    let s_vi = sc.take(DSA_HEAD_DIM, sub_rows, 2)?;
    let s_ao = sc.take(h_q * DSA_HEAD_DIM, sub_rows, 2)?;
    let (writer, idx_commit, kv_commit, cursor) = if let Some(mask) = ctrl.mask {
        let (staged, idx, kv) = stage_cache(&mut sc, cache, sub_rows, mask.control(Control::Cache)?)?;
        (staged, idx, kv, mask.control(Control::Zero)?)
    } else {
        (cache, vec![], vec![], ctrl.s_cur_4)
    };
    let phase_work = sc.remaining_span()?;
    let use_dense_short = ctrl.mask.is_none() && dsa_geom.use_dense_short(active_keys);

    // 1. Indexer (Full blocks) + QKV projections.
    let mut qkv_already_emitted = false;
    if !reuse_out_pos {
        let idx_p = sp.indexer.as_ref().ok_or("Full Sparse MQA missing IndexerWeightsPlan")?;
        let idx_w = sw.indexer.ok_or("Full Sparse MQA missing IndexerWeightSpans")?;
        let idx_k_cache = cache.idx_k_cache.ok_or("Full Sparse MQA missing idx_k_cache")?;

        let h_span = input.rows()?;
        let fill = |nodes: &mut Vec<Node>, on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>| {
            input
                .clone()
                .fill(launcher, on_pinned, [d, s, sub_rows], norm_eps, [block_in, rd_logit, sw.mixer_norm_w], &[], nodes)
                .map(|done| done.deps)
        };

        let mut idx_sc = ScratchBump::new(phase_work);
        let (s_iq, s_weff, mut prep_steps, prep) = index_prep(
            dsa_geom, idx_p, &idx_w, sub_rows, h_span, chunk_row_offset, &writer, cursor, None, &mut idx_sc,
        )?;
        let mut mme_nodes = Vec::new();
        // Also fuse Attention Q/K/V projections right into this DAG (same input `h_span`!).
        // (FP8 products read the rows the launch before converted, or one conversion of `h_span`)
        let fp8_qkv_spans = if sp.proj_precision == DensePrecision::Fp8 {
            let (x_fp8, row_scale, need_quant) = match input.fp8 {
                Some([x, scale]) => (x, scale, false),
                None => (idx_sc.take(d, sub_rows, 1)?, idx_sc.take(64, sub_rows, 4)?, true),
            };
            let raw_q = idx_sc.take(h_q * DSA_HEAD_DIM, sub_rows, 2)?;
            let raw_k = idx_sc.take(DSA_HEAD_DIM, sub_rows, 2)?;
            let raw_v = idx_sc.take(DSA_HEAD_DIM, sub_rows, 2)?;
            Some((
                x_fp8,
                row_scale,
                need_quant,
                raw_q,
                raw_k,
                raw_v,
                sw.wq_scale.ok_or("FP8 SparseMqa prefill missing wq_scale")?,
                sw.wk_scale.ok_or("FP8 SparseMqa prefill missing wk_scale")?,
                sw.wv_scale.ok_or("FP8 SparseMqa prefill missing wv_scale")?,
            ))
        } else {
            let _ = emit_bf16_nk_rows(sub_rows, d, h_q * DSA_HEAD_DIM, [h_span, sw.wq, s_q], &[], &mut mme_nodes)?;
            let _ = emit_bf16_nk_rows(sub_rows, d, DSA_HEAD_DIM, [h_span, sw.wk, s_ki], &[], &mut mme_nodes)?;
            let _ = emit_bf16_nk_rows(sub_rows, d, DSA_HEAD_DIM, [h_span, sw.wv, s_vi], &[], &mut mme_nodes)?;
            None
        };
        prep_steps.extend(mme_nodes.into_iter().map(|n| DsaStep::Product(n.op)));
        prep_steps.push(prep);
        qkv_already_emitted = true;

        let stream_active_keys = active_keys
            .next_multiple_of(DSA_STREAM_TILE_K)
            .min(cache.max_len);
        let use_sram = prefer_sram_stream(dsa_geom, stream_active_keys, sub_rows)
            && sram_arena.is_some();

        let fuse_scan_into_prep =
            idx_commit.is_empty() && !use_dense_short && !use_sram && scans_together(dsa_geom, active_keys, sub_rows);
        let site = FullSparseScanSite {
            chunk_rows: sub_rows,
            chunk_row_offset,
            in_iq: s_iq,
            in_weff: s_weff,
            opos_sp: s_out_pos,
            work_span: phase_work,
            cache,
            ctrl_s_cur_4: ctrl.s_cur_4,
        };

        let mut prep_reuse = vec![idx_k_cache];
        if let Some(iks) = cache.idx_k_scale {
            prep_reuse.push(iks);
        }

        if fuse_scan_into_prep {
            // Fuse idx_prep + QKV + ALL HBM-fused scan chunks (<= 32K) into ONE DAG!
            let mut scan_sc = idx_sc;
            let (steps, reuse) = scan_together(dsa_geom, active_keys, &site, &mut scan_sc)?;
            prep_steps.extend(steps);
            prep_reuse.extend(reuse);
            let mut nodes = Vec::new();
            let rn_dep = if ready { Vec::new() } else { fill(&mut nodes, on_pinned)? };
            append_dsa_steps(launcher, on_pinned, &prep_steps, &rn_dep, &mut nodes)?;
            if let Some((x_fp8, row_scale, need_quant, raw_q, raw_k, raw_v, wq_sc, wk_sc, wv_sc)) = fp8_qkv_spans {
                let qkv_after = if need_quant {
                    vec![emit_quant_bf16_row(launcher, sub_rows, d, h_span, x_fp8, row_scale, &rn_dep, &mut nodes)?]
                } else {
                    rn_dep
                };
                // Preserve MME||TPC overlap on prefill: wq descales in parallel with wk+wv MME,
                // then tiny 256-wide [wk, wv] fuse into one `nc_fp8_descale_bf16_pair` launch.
                let _ = emit_fp8_linear_from_quant(launcher, sub_rows, d, h_q * DSA_HEAD_DIM, x_fp8, row_scale, sw.wq, wq_sc, raw_q, s_q, &qkv_after, &mut nodes)?;
                let mut kv_gemms = emit_fp8_nk_rows(sub_rows, d, DSA_HEAD_DIM, [x_fp8, sw.wk, raw_k], &qkv_after, &mut nodes)?;
                kv_gemms.extend(emit_fp8_nk_rows(sub_rows, d, DSA_HEAD_DIM, [x_fp8, sw.wv, raw_v], &qkv_after, &mut nodes)?);
                let _ = emit_descale_bf16_pair(
                    launcher,
                    on_pinned,
                    sub_rows,
                    (DSA_HEAD_DIM, raw_k, wk_sc, s_ki),
                    (DSA_HEAD_DIM, raw_v, wv_sc, s_vi),
                    row_scale,
                    &kv_gemms,
                    &mut nodes,
                )?;
            }
            push_compute(dags, nodes, prep_reuse);
        } else {
            // Emit idx_prep + QKV DAG first, then SRAM-stream (or HBM scan) panels.
            let mut nodes = Vec::new();
            let rn_dep = if ready { Vec::new() } else { fill(&mut nodes, on_pinned)? };
            append_dsa_steps(launcher, on_pinned, &prep_steps, &rn_dep, &mut nodes)?;
            if let Some((x_fp8, row_scale, need_quant, raw_q, raw_k, raw_v, wq_sc, wk_sc, wv_sc)) = fp8_qkv_spans {
                let qkv_after = if need_quant {
                    vec![emit_quant_bf16_row(launcher, sub_rows, d, h_span, x_fp8, row_scale, &rn_dep, &mut nodes)?]
                } else {
                    rn_dep
                };
                // Preserve MME||TPC overlap on prefill: wq descales in parallel with wk+wv MME,
                // then tiny 256-wide [wk, wv] fuse into one `nc_fp8_descale_bf16_pair` launch.
                let _ = emit_fp8_linear_from_quant(launcher, sub_rows, d, h_q * DSA_HEAD_DIM, x_fp8, row_scale, sw.wq, wq_sc, raw_q, s_q, &qkv_after, &mut nodes)?;
                let mut kv_gemms = emit_fp8_nk_rows(sub_rows, d, DSA_HEAD_DIM, [x_fp8, sw.wk, raw_k], &qkv_after, &mut nodes)?;
                kv_gemms.extend(emit_fp8_nk_rows(sub_rows, d, DSA_HEAD_DIM, [x_fp8, sw.wv, raw_v], &qkv_after, &mut nodes)?);
                let _ = emit_descale_bf16_pair(
                    launcher,
                    on_pinned,
                    sub_rows,
                    (DSA_HEAD_DIM, raw_k, wk_sc, s_ki),
                    (DSA_HEAD_DIM, raw_v, wv_sc, s_vi),
                    row_scale,
                    &kv_gemms,
                    &mut nodes,
                )?;
            }
            push_compute(dags, nodes, prep_reuse);

            if !idx_commit.is_empty() {
                // Opaque word copies cross a program boundary from the typed cache writer.
                let mut nodes = Vec::new();
                append_dsa_steps(launcher, on_pinned, &idx_commit, &[], &mut nodes)?;
                push_compute(dags, nodes, vec![]);
            }

            // The dense path (`active_keys <= topk`) attends to every key: it has filled the index
            // cache for later, longer tiles, and selects nothing.
            if !use_dense_short {
                let mut kept = vec![idx_k_cache];
                kept.extend(cache.idx_k_scale);
                for part in scan_parts(dsa_geom, sram_arena, options, active_keys, &site, idx_sc, &kept)? {
                    let mut nodes = Vec::new();
                    append_dsa_steps(launcher, on_pinned, &part.steps, &[], &mut nodes)?;
                    dags.push(PlannedPrefillDag {
                        // The masked path just committed the index and scales as opaque words.
                        // TODO(rusty-bends-overhaul): keep that copy separate from the typed SRAM
                        // scan. Only an adjacent index prep may join its first panel.
                        first_sram_panel: part.first_panel && idx_commit.is_empty(),
                        reach: part.reach,
                        ..PlannedPrefillDag::compute(nodes, part.reuse)
                    });
                }
            }
        }
    }

    // 2. Attention waves, with QKV attached to the first one on Shared blocks and `wo` + fused wres
    //    on each.
    let wave_q = sub_rows.min(DSA_ATTN_WAVE_Q);
    let mut attn_sc = ScratchBump::new(phase_work);
    let work = AttnWork::plan(dsa_geom, active_keys, sub_rows, ctrl.mask.is_some(), &mut attn_sc)?;
    let attn_rows = AttnRows {
        rows: sub_rows,
        from: chunk_row_offset,
        qkv: [s_q, s_ki, s_vi],
        cache,
        cursor: ctrl.s_cur_4,
        out_pos: s_out_pos,
        out: s_ao,
    };
    let ao_row_bytes = u64::from(h_q * DSA_HEAD_DIM) * 2;
    let mut wave_q0 = 0u32;
    while wave_q0 < sub_rows {
        let first = wave_q0 == 0;
        let wave_rows = (sub_rows - wave_q0).min(wave_q);
        let mut wave_sc = attn_sc;
        let write_kv = first && ctrl.mask.is_none();
        let attn_steps = work.wave(dsa_geom, &attn_rows, wave_q0, wave_rows, write_kv)?;
        let mut w_nodes = Vec::new();
        let mut entry_deps = Vec::new();
        if first && !qkv_already_emitted {
            let input = if ready {
                input.clone()
            } else {
                input.clone().fill(
                    launcher, on_pinned, [d, s, sub_rows], norm_eps, [block_in, rd_logit, sw.mixer_norm_w], &[],
                    &mut w_nodes,
                )?
            };
            entry_deps = emit_sparse_qkv(
                launcher, on_pinned, true, sub_rows, d, h_q, sp.proj_precision, &input, *sw, [s_q, s_ki, s_vi], &input.deps,
                &mut wave_sc, &mut w_nodes,
            )?;
        }
        if first && ctrl.mask.is_some() {
            let kv = crate::engine::nemochonk::sparse::lower_kv_write(
                dsa_geom, sub_rows, writer.max_len, 0, s_ki, s_vi, cursor,
                writer.k_cache, writer.v_cache, writer.kv_scale,
            ).map_err(|e| e.to_string())?;
            append_dsa_steps(launcher, on_pinned, &[kv], &entry_deps, &mut w_nodes)?;
            push_compute(dags, std::mem::take(&mut w_nodes), vec![]);
            entry_deps.clear();
            append_dsa_steps(launcher, on_pinned, &kv_commit, &[], &mut w_nodes)?;
            push_compute(dags, std::mem::take(&mut w_nodes), vec![]);
        }
        let wave_tails = append_dsa_steps(launcher, on_pinned, &attn_steps, &entry_deps, &mut w_nodes)?;
        // Fuse per-wave `wo` + wide-residual boundary write right onto each attention wave
        // (0 extra DAGs, 100% bit-exact row-wise, and every read stays within this wave's writes).
        let off_st = u64::from(wave_q0) * row_stream_bytes;
        let len_st = u64::from(wave_rows) * row_stream_bytes;
        let off_d = u64::from(wave_q0) * row_dim_bytes;
        let len_d = u64::from(wave_rows) * row_dim_bytes;
        let s_ao_sub = s_ao
            .subspan(u64::from(wave_q0) * ao_row_bytes, u64::from(wave_rows) * ao_row_bytes)
            .map_err(|e| e.to_string())?;
        let s_u_sub = s_u.subspan(off_d, len_d).map_err(|e| e.to_string())?;
        let bi_sub = block_in.subspan(off_st, len_st).map_err(|e| e.to_string())?;
        let pm_sub = post_mixer.subspan(off_st, len_st).map_err(|e| e.to_string())?;
        let sub_next = mixer_write_next.slice(wave_q0, wave_rows, d)?;
        let (wo_scale, n_wo) = emit_update_product(
            launcher, sp.proj_precision, [wave_rows, h_q * DSA_HEAD_DIM, d], [s_ao_sub, sw.wo, s_u_sub], sw.wo_scale, &wave_tails, &mut wave_sc, &mut w_nodes,
        )?;
        let _ = emit_mixer_write_boundary(
            launcher,
            on_pinned,
            d,
            s,
            wave_rows,
            max_forget,
            norm_eps,
            bi_sub,
            s_u_sub,
            wo_scale,
            wr_logit,
            ret_logit,
            pm_sub,
            sub_next,
            &n_wo,
            &mut w_nodes,
        )?;
        dags.push(PlannedPrefillDag::of(PrefillDagKind::AttentionWave, w_nodes, work.reuse_spans(&cache, first)));
        wave_q0 += wave_rows;
    }
    Ok(())
}

/// The queries and weights an index scan reads, the steps that lead up to them and the last one,
/// which also stores the keys of the `rows` rows. `out` holds the queries and weights, or else `sc`.
// TODO(rusty-bends-overhaul): it writes only the index keys of its own rows.
#[allow(clippy::too_many_arguments)]
pub(super) fn index_prep(
    geom: DsaGeometry,
    plan: &IndexerWeightsPlan,
    w: &IndexerWeightSpans,
    rows: u32,
    h: Span,
    from: u32,
    writer: &DsaLayerCache,
    cursor: Span,
    out: Option<[Span; 2]>,
    sc: &mut ScratchBump,
) -> Result<(Span, Span, Vec<DsaStep>, DsaStep), String> {
    let (d, pad) = (geom.dim, plan.weights_proj_pad_rows);
    let q_dim = geom.idx_heads * DSA_IDX_HEAD_DIM;
    let qin = sc.take(d, rows, 2)?;
    let [iq_raw, ik_raw, iw_raw] = [sc.take(q_dim, rows, 2)?, sc.take(DSA_IDX_HEAD_DIM, rows, 2)?, sc.take(pad, rows, 2)?];
    let [iq, weff] = match out {
        Some(out) => out,
        None => {
            let el = if geom.is_fp8_indexer() { 1 } else { 2 };
            [sc.take(DSA_IDX_HEAD_DIM, geom.idx_heads * rows, el)?, sc.take(64, rows, 4)?]
        }
    };
    let mut steps =
        vec![lower_layernorm(geom, rows, h, w.q_input_norm_w, w.q_input_norm_b, qin).map_err(|e| e.to_string())?];
    let mut products = Vec::new();
    emit_bf16_nk_rows(rows, d, q_dim, [qin, w.wq_b, iq_raw], &[], &mut products)?;
    emit_bf16_nk_rows(rows, d, DSA_IDX_HEAD_DIM, [h, w.wk, ik_raw], &[], &mut products)?;
    emit_bf16_nk_rows(rows, d, pad, [h, w.weights_proj_pad, iw_raw], &[], &mut products)?;
    steps.extend(products.into_iter().map(|n| DsaStep::Product(n.op)));
    let keys = writer.idx_k_cache.ok_or("Full Sparse MQA missing idx_k_cache")?;
    let last = lower_idx_prep(
        geom, rows, pad, writer.max_len, from, iq_raw, ik_raw, iw_raw, w.k_norm_w, w.k_norm_b, cursor, iq, weff, keys,
        writer.idx_k_scale,
    )
    .map_err(|e| e.to_string())?;
    Ok((iq, weff, steps, last))
}

/// Whether the scans of a short context fit one program, two sets of buffers in turn.
fn scans_together(geom: DsaGeometry, active_keys: u32, rows: u32) -> bool {
    let fp8 = geom.is_fp8_indexer();
    let scan_rows = hbm_scan_chunk_rows(active_keys, rows, fp8);
    fp8 && rows >= scan_rows
        && rows.is_multiple_of(scan_rows)
        && (512..=DSA_STAGE1_CHUNK).contains(&active_keys)
        && active_keys.is_multiple_of(512)
        && crate::engine::direct_dense::panel(geom.idx_heads * scan_rows)
}

impl FullSparseScanSite {
    /// The queries, their weights and the positions of `rows` rows from `from` on.
    // TODO(rusty-bends-overhaul): every part stays within the rows of its site.
    fn rows(&self, geom: DsaGeometry, from: u32, rows: u32) -> Result<[Span; 3], String> {
        let el = if geom.is_fp8_indexer() { 1 } else { 2 };
        let part = |s: Span, row_bytes: u64| {
            s.subspan(u64::from(from) * row_bytes, u64::from(rows) * row_bytes).map_err(|e| e.to_string())
        };
        Ok([
            part(self.in_iq, u64::from(geom.idx_heads * DSA_IDX_HEAD_DIM) * el)?,
            part(self.in_weff, 64 * 4)?,
            part(self.opos_sp, u64::from(geom.topk) * 4)?,
        ])
    }

    fn scan(&self, geom: DsaGeometry, keys: u32, from: u32, rows: u32, work: &DsaIndexerWork) -> Result<Vec<DsaStep>, String> {
        let [iq, weff, opos] = self.rows(geom, from, rows)?;
        let (raw, offset) = (geom.is_fp8_indexer(), self.chunk_row_offset + from);
        lower_indexer_scan(geom, rows, keys, offset, raw, iq, weff, &self.cache, self.ctrl_s_cur_4, work, opos)
            .map_err(|e| e.to_string())
    }
}

/// All scans of a site as steps of one program, and the buffers they use in turn.
fn scan_together(
    geom: DsaGeometry,
    keys: u32,
    site: &FullSparseScanSite,
    sc: &mut ScratchBump,
) -> Result<(Vec<DsaStep>, Vec<Span>), String> {
    let rows = hbm_scan_chunk_rows(keys, site.chunk_rows, true);
    let scans = site.chunk_rows / rows;
    let raw = [
        Some(sc.take(keys, geom.idx_heads * rows, 2)?),
        (scans > 1).then(|| sc.take(keys, geom.idx_heads * rows, 2)).transpose()?,
    ];
    let ukey = sc.take(keys, rows, 4)?;
    let bm1 = sc.take(64, bitmap_groups(keys) * rows, 4)?;
    let mut steps = Vec::new();
    for i in 0..scans {
        let work = DsaIndexerWork {
            chunks_batch: 1,
            raw: raw[i as usize & 1].ok_or("a second scan needs a second buffer")?,
            raw_alt: None,
            ukey,
            bm1,
            cand_ukey: None,
            cand_pos: None,
            bm2: None,
        };
        steps.extend(site.scan(geom, keys, i * rows, rows, &work)?);
    }
    let mut reuse = Vec::new();
    if let [Some(first), Some(second)] = raw {
        reuse.extend([first, ukey, bm1, second]);
    }
    Ok((steps, reuse))
}

/// One program of an index scan.
struct ScanPart {
    steps: Vec<DsaStep>,
    reuse: Vec<Span>,
    /// It scans the first rows and runs for every tile, so it may join the program before it.
    first_panel: bool,
    reach: Option<KeyReach>,
}

/// The programs of an index scan that does not fit one: panels streamed through SRAM, or scans of
/// the cache in HBM (which list `kept` among their reuse spans).
fn scan_parts(
    geom: DsaGeometry,
    sram: Option<Span>,
    options: PrefillOptions,
    keys: u32,
    site: &FullSparseScanSite,
    sc: ScratchBump,
    kept: &[Span],
) -> Result<Vec<ScanPart>, String> {
    let rows = site.chunk_rows;
    let mut parts = Vec::new();
    let stream_keys = keys.next_multiple_of(DSA_STREAM_TILE_K).min(site.cache.max_len);
    if let Some(sram) = sram.filter(|_| prefer_sram_stream(geom, stream_keys, rows)) {
        let split = options.split_scan.then(|| StreamSplit::of(stream_keys)).flatten();
        let max_panel = DsaSramStreamPlan::max_panel_rows(geom);
        for r0 in (0..rows).step_by(max_panel as usize) {
            let rt = (rows - r0).min(max_panel);
            let [iq, weff, opos] = site.rows(geom, r0, rt)?;
            let plan = DsaSramStreamPlan::bind(sram, geom, rt).map_err(|e| e.to_string())?;
            // The head that holds the tile's newest key, then the tail; or the whole scan. A shorter
            // panel is the end of a prompt: it runs once and takes far more command pages.
            let ranges = match split.clone().filter(|_| rt >= DSA_STREAM_MAX_PANEL_ROWS) {
                Some(s) => {
                    let heads = s.heads.into_iter().map(|(tiles, reach)| (tiles, true, Some(reach)));
                    heads.chain([(s.tail, false, None)]).collect()
                }
                None => vec![(0..stream_keys / DSA_STREAM_TILE_K, true, None)],
            };
            for (tiles, first, reach) in ranges {
                let steps = lower_indexer_sram_stream_part(
                    geom, stream_keys, tiles, first, site.chunk_row_offset + r0, iq, weff, &site.cache,
                    site.ctrl_s_cur_4, &plan, opos,
                )
                .map_err(|e| e.to_string())?;
                // (a part that only some tiles run stays a program of its own)
                let first_panel = r0 == 0 && first && reach.is_none();
                parts.push(ScanPart { steps, reuse: plan.reuse_spans(opos), first_panel, reach });
            }
        }
        return Ok(parts);
    }
    let raw = geom.is_fp8_indexer();
    let scan_rows = hbm_scan_chunk_rows(keys, rows, raw);
    for r0 in (0..rows).step_by(scan_rows as usize) {
        let rt = (rows - r0).min(scan_rows);
        let mut reuse = kept.to_vec();
        let work = plan_hbm_indexer_scan(geom, keys, rt, raw, &mut { sc }, &mut reuse)?;
        let steps = site.scan(geom, keys, r0, rt, &work)?;
        parts.push(ScanPart { steps, reuse, first_panel: false, reach: None });
    }
    Ok(parts)
}

/// The programs of an index scan apart from the program that prepares its queries. They alone
/// depend on the context length, so another length builds them again and shares the rest.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_index_scan(
    launcher: &dyn PinnedLauncher,
    on_pinned: &mut dyn FnMut(&Pinned) -> Result<(), String>,
    geom: DsaGeometry,
    sram: Option<Span>,
    options: PrefillOptions,
    site: FullSparseScanSite,
    ctx_bucket: u32,
    dags: &mut Vec<PlannedPrefillDag>,
) -> Result<(), String> {
    let keys = ctx_bucket.min(site.cache.max_len);
    let stream_keys = keys.next_multiple_of(DSA_STREAM_TILE_K).min(site.cache.max_len);
    let streams = sram.is_some() && prefer_sram_stream(geom, stream_keys, site.chunk_rows);
    let mut sc = ScratchBump::new(site.work_span);
    let parts = if !streams && scans_together(geom, keys, site.chunk_rows) {
        let (steps, reuse) = scan_together(geom, keys, &site, &mut sc)?;
        vec![ScanPart { steps, reuse, first_panel: false, reach: None }]
    } else {
        scan_parts(geom, sram, options, keys, &site, sc, &[])?
    };
    for (i, part) in parts.into_iter().enumerate() {
        let mut nodes = Vec::new();
        append_dsa_steps(launcher, on_pinned, &part.steps, &[], &mut nodes)?;
        push_ctx_compute(dags, nodes, part.reuse, (i == 0).then_some(site), part.reach);
    }
    Ok(())
}

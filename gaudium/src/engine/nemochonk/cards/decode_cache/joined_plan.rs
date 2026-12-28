//! The first joined plan of a stage, one row chunk with one control slab. Serving uses the plans of
//! `decode_stage_join`; the tests compare those with this one.

use super::ctrl::DecodeProgramKey;
use super::stage_plan::{JoinedNodeGroup, PinnedLauncher, StageDecodeUnit};
use super::mixer_input::{MixerFormats, MixerInput};
use super::indexer::{
    emit_sparse_steps, lower_decode_indexer, push_unique_span,
};
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::fp8_linear::{fanout_scratch_bytes, linear_scratch_bytes};
use crate::engine::nemochonk::cards::residual_write::{
    emit_dense_part, emit_update_product, NextRead, ResidualShape, ResidualWrite,
};
use crate::engine::nemochonk::cards::stage_loader::{
    FfnWeightsPlan, MixerWeightsPlan, StageArenaPlan,
};
use crate::engine::nemochonk::experts::dense::{
    emit_embed_and_wres_init, emit_final_head_chunks_with_scratch, DenseFfnConfig, DenseFfnScratchLayout,
};
use crate::engine::nemochonk::experts::moe::{
    emit_bf16_nk_rows, emit_shortcut_moe, MoeBlockConfig, MoeScratchLayout,
};
use crate::engine::nemochonk::experts::weights::DensePrecision;
use crate::engine::nemochonk::recurrent::{
    lower_gate_strided, lower_grid, lower_post, lower_preps, GdpGeometry, GdpStep, GDP_CHUNK_TOKENS,
    GDP_DK, GDP_DV, GDP_HOUSEHOLDER,
};
use crate::engine::nemochonk::sparse::{
    indexer_two_stage_batches, lower_sparse_attention_decode, DsaAttnDecodeWork, DsaGeometry, DSA_HEAD_DIM,
    DSA_IDX_HEAD_DIM, DSA_STAGE1_CHUNK,
};
use crate::engine::nemochonk::spec::NemoChonkSpec;
use crate::engine::nemochonk::state::BoundLaneState;
use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_exec::packets::dag::{Node, Operation};
use std::collections::{BTreeMap, BTreeSet};

/// Maximum consecutive logical blocks joined into one `PreparedDag` (keeps command pages compact
/// under `stock-sram`'s 128-slot completion depth while collapsing ~69 DAGs/stage down to ~4).
pub(crate) const MAX_BLOCKS_PER_JOINED_DAG: usize = 4;

/// Conservative upper bound on transient scratch bytes consumed by one block at `sub_rows <= 16`.
fn estimate_block_scratch_bytes(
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

/// Fixed HBM control slab uploaded once per cached decode step (~128–256 B).
#[derive(Clone, Debug)]
pub(crate) struct DecodeCtrlLayout {
    pub slab: Span,
    pub toks_off: usize,
    pub cur_off: usize,
    pub slots_off: usize,
    pub num_gdp: usize,
    pub sub_rows: u32,
    pub s_toks: Span,
    pub s_cur_4: Span,
    pub s_val_4: Span,
    pub s_gdp_slots: Vec<Span>,
}

impl DecodeCtrlLayout {
    pub(in crate::engine::nemochonk::cards) fn allocate(sc: &mut ScratchBump, sub_rows: u32, num_gdp: usize) -> Result<Self, String> {
        let line = CACHE_LINE as usize;
        let toks_bytes = ((sub_rows as usize) * 4).max(4).next_multiple_of(line);
        let cur_off = toks_bytes;
        let val_off = cur_off + line;
        let slots_off = val_off + line;
        let slab_bytes = (slots_off + num_gdp * line) as u64;
        let slab = sc.alloc(slab_bytes)?;

        let s_toks = slab
            .subspan(0, (sub_rows as u64) * 4)
            .map_err(|e| format!("ctrl s_toks: {e}"))?;
        let s_cur_4 = slab
            .subspan(cur_off as u64, 4)
            .map_err(|e| format!("ctrl s_cur_4: {e}"))?;
        let s_val_4 = slab
            .subspan(val_off as u64, 4)
            .map_err(|e| format!("ctrl s_val_4: {e}"))?;
        let mut s_gdp_slots = Vec::with_capacity(num_gdp);
        for g in 0..num_gdp {
            let off = (slots_off + g * line) as u64;
            s_gdp_slots.push(
                slab.subspan(off, 8)
                    .map_err(|e| format!("ctrl s_gdp_slots[{g}]: {e}"))?,
            );
        }

        Ok(Self {
            slab,
            toks_off: 0,
            cur_off,
            slots_off,
            num_gdp,
            sub_rows,
            s_toks,
            s_cur_4,
            s_val_4,
            s_gdp_slots,
        })
    }

    /// Validates EVERY dynamic per-step control value against static/bucket bounds and packs the
    /// entire control slab into one contiguous host buffer for a single PDMA upload.
    // TODO(rusty-bends-overhaul): every uploaded control word satisfies `cur_pos + sub_rows <= ctx_bucket <= max_ctx`,
    // `tok in 0..vocab` on rank 0, and `conv_slot < 2 * conv_side` for every GDP block.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_and_pack(
        &self,
        cur_pos: u64,
        max_ctx: u64,
        ctx_bucket: u32,
        vocab_size: u64,
        is_first_stage: bool,
        input_tokens: &[i32],
        conv_slots: &[u32],
        conv_side: u32,
    ) -> Result<Vec<u8>, String> {
        let pos_end = cur_pos
            .checked_add(u64::from(self.sub_rows))
            .ok_or("cur_pos + sub_rows overflow")?;
        if pos_end > u64::from(ctx_bucket) {
            return Err(format!(
                "cached decode cur_pos+rows ({pos_end}) exceeds prepared ctx_bucket ({ctx_bucket})"
            ));
        }
        if pos_end > max_ctx {
            return Err(format!(
                "cached decode cur_pos+rows ({pos_end}) exceeds max_ctx ({max_ctx})"
            ));
        }
        if cur_pos > u64::from(u32::MAX) {
            return Err(format!("cur_pos {cur_pos} exceeds u32"));
        }
        if conv_slots.len() != self.num_gdp {
            return Err(format!(
                "conv_slots len {} != stage num_gdp {}",
                conv_slots.len(),
                self.num_gdp
            ));
        }
        let max_slot = conv_side
            .checked_mul(2)
            .ok_or("conv_side * 2 overflow")?;
        if conv_side < self.sub_rows {
            return Err(format!(
                "cached decode requires conv_side ({conv_side}) >= sub_rows ({})",
                self.sub_rows
            ));
        }
        for (g, &slot) in conv_slots.iter().enumerate() {
            if slot >= max_slot {
                return Err(format!(
                    "GDP block {g} conv_slot {slot} out of bounds (2*conv_side={max_slot})"
                ));
            }
        }
        if is_first_stage {
            if input_tokens.len() < self.sub_rows as usize {
                return Err(format!(
                    "rank 0 expected {} tokens, got {}",
                    self.sub_rows,
                    input_tokens.len()
                ));
            }
            for (i, &tok) in input_tokens[..self.sub_rows as usize].iter().enumerate() {
                if tok < 0 || (tok as u64) >= vocab_size {
                    return Err(format!(
                        "input token[{i}]={tok} out of vocab range 0..{vocab_size}"
                    ));
                }
            }
        }

        let mut buf = vec![0u8; self.slab.bytes() as usize];
        if is_first_stage {
            for (i, &tok) in input_tokens[..self.sub_rows as usize].iter().enumerate() {
                let off = self.toks_off + i * 4;
                buf[off..off + 4].copy_from_slice(&tok.to_le_bytes());
            }
        }
        buf[self.cur_off..self.cur_off + 4].copy_from_slice(&(cur_pos as u32).to_le_bytes());
        // val_off stays [0, 0] (all `sub_rows` valid).
        let line = CACHE_LINE as usize;
        for (g, &slot) in conv_slots.iter().enumerate() {
            let off = self.slots_off + g * line;
            buf[off..off + 4].copy_from_slice(&slot.to_le_bytes());
        }
        Ok(buf)
    }
}

/// Pure offline/live stage decode program description produced by [`plan_joined_stage_decode`].
pub(crate) struct PlannedStageDecode {
    pub ctrl: DecodeCtrlLayout,
    pub units: Vec<StageDecodeUnit>,
    pub head_chunks: Vec<Vec<Node>>,
}

/// Builds ALL joined decode/verify DAG groups (+ optional final head chunks) for one stage using
/// fixed HBM control spans (`DecodeCtrlLayout`), ready to be compiled once by `DagSession` or
/// checked offline via `Dag::with_tiled_reuse` + `Dag::tiled_window_pages`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_joined_stage_decode(
    launcher: &dyn PinnedLauncher,
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    arena_base: Span,
    bound_lane: &BoundLaneState,
    gdp_geom: GdpGeometry,
    dsa_geom: DsaGeometry,
    dense_cfgs: &BTreeMap<usize, DenseFfnConfig>,
    moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
    gdp_index_of_block: &BTreeMap<usize, usize>,
    sparse_index_of_block: &BTreeMap<usize, usize>,
    key: DecodeProgramKey,
    use_wide_moe: bool,
    mut on_pinned: impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<PlannedStageDecode, String> {
    let sub_rows = key.sub_rows;
    if sub_rows == 0 || sub_rows > GDP_CHUNK_TOKENS {
        return Err(format!(
            "plan_joined_stage_decode requires 1 <= sub_rows <= {GDP_CHUNK_TOKENS}, got {sub_rows}"
        ));
    }
    let d = spec.dim as u32;
    let s = spec.wide_residual.num_residuals as u32;
    let vocab = spec.vocab_size as u32;
    let norm_eps = spec.norm_eps as f32;
    let max_forget = spec.wide_residual.max_forget as f32;
    let row_stream_bytes = u64::from(d) * u64::from(s) * 2;
    let is_first_stage = arena.rank == 0;
    let is_last_stage = arena.rank + 1 == arena.world_size;

    if (!is_first_stage || !is_last_stage)
        && key.border_row_offset.saturating_add(sub_rows) > arena.border_rows
    {
        return Err(format!(
            "cached decode border rows {}+{} exceed arena.border_rows {}",
            key.border_row_offset, sub_rows, arena.border_rows
        ));
    }

    let scratch_base = arena.scratch.bind(arena_base)?;
    let border_rx_base = arena.border_rx.bind(arena_base)?;
    let border_tx_base = arena.border_tx.bind(arena_base)?;

    let mut fixed_sc = ScratchBump::new(scratch_base);
    let ctrl = DecodeCtrlLayout::allocate(&mut fixed_sc, sub_rows, bound_lane.gdp.len())?;
    let st_a = fixed_sc.take(d * s, sub_rows, 2)?;
    let st_b = fixed_sc.take(d * s, sub_rows, 2)?;
    let st_c = fixed_sc.take(d * s, sub_rows, 2)?;
    let s_out_pos = fixed_sc.take(dsa_geom.topk, sub_rows, 4)?;
    let group_work_base = fixed_sc.remaining_span()?;

    let rx_sub = if !is_first_stage {
        Some(
            border_rx_base
                .subspan(
                    u64::from(key.border_row_offset) * row_stream_bytes,
                    u64::from(sub_rows) * row_stream_bytes,
                )
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let tx_sub = if !is_last_stage {
        Some(
            border_tx_base
                .subspan(
                    u64::from(key.border_row_offset) * row_stream_bytes,
                    u64::from(sub_rows) * row_stream_bytes,
                )
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };

    let mut units: Vec<StageDecodeUnit> = Vec::new();
    let mut g_nodes: Vec<Node> = Vec::new();
    let mut g_reuse: Vec<Span> = Vec::new();
    let mut g_seen: BTreeSet<(u64, u64)> = BTreeSet::new();
    let mut g_sc = ScratchBump::new(group_work_base);
    let mut g_blocks = 0usize;
    let mut prev_tails: Vec<usize> = Vec::new();

    // Stage 0 embeds directly into `st_a` at the start of Group 0.
    let mut cur_streams = if is_first_stage {
        let emb_span = arena
            .tok_embeddings
            .ok_or("rank 0 missing tok_embeddings")?
            .bind(arena_base)?;
        let s_emb_tmp = g_sc.take(d, sub_rows, 2)?;
        let emb_tail = emit_embed_and_wres_init(
            launcher,
            vocab,
            d,
            s,
            sub_rows,
            emb_span,
            ctrl.s_toks,
            s_emb_tmp,
            st_a,
            &[],
            &mut g_nodes,
        )?;
        push_unique_span(&mut g_reuse, &mut g_seen, st_a);
        prev_tails = vec![emb_tail];
        st_a
    } else {
        rx_sub.ok_or("non-first stage missing rx_sub")?
    };

    let mut ping = false;
    let n_blocks = arena.blocks.len();

    for bi in 0..n_blocks {
        let blk_plan = &arena.blocks[bi];
        let needed = estimate_block_scratch_bytes(
            spec,
            blk_plan,
            gdp_geom,
            dsa_geom,
            dense_cfgs,
            moe_cfgs,
            sub_rows,
            key.ctx_bucket,
            use_wide_moe,
        );
        let rem_bytes = g_sc.remaining_span().map_or(0, |sp| sp.bytes());
        if !g_nodes.is_empty()
            && (g_blocks >= MAX_BLOCKS_PER_JOINED_DAG || rem_bytes < needed)
        {
            units.push(StageDecodeUnit::Plain(JoinedNodeGroup {
                nodes: std::mem::take(&mut g_nodes),
                reuse: std::mem::take(&mut g_reuse),
                block_count: g_blocks,
            }));
            g_seen.clear();
            g_sc = ScratchBump::new(group_work_base);
            g_blocks = 0;
            prev_tails.clear();
        }

        let is_last_blk = bi + 1 == n_blocks;
        let has_ffn = !matches!(blk_plan.ffn, FfnWeightsPlan::None);

        let block_in = cur_streams;
        let target_out = if is_last_blk && !is_last_stage {
            tx_sub.ok_or("non-last stage missing tx_sub")?
        } else {
            let candidate = if ping { st_a } else { st_b };
            ping = !ping;
            if candidate.overlaps(block_in) {
                let alt = if ping { st_a } else { st_b };
                ping = !ping;
                alt
            } else {
                candidate
            }
        };
        let post_mixer = if has_ffn { st_c } else { target_out };

        // Record full stream spans in reuse so `with_tiled_reuse` tracks ping-pong buffers cleanly.
        for sp in [block_in, post_mixer, target_out] {
            if sp == st_a || sp == st_b || sp == st_c {
                push_unique_span(&mut g_reuse, &mut g_seen, sp);
            }
        }

        let block_in_tails = prev_tails.clone();

        // ---------------- Sublayer 1: Mixer (GDP or Sparse MQA) ----------------
        let (mixer_u, mixer_u_scale, mixer_wr_logit, mixer_ret_logit, mixer_wo_deps): (
            Span,
            Option<(Span, Span)>,
            Span,
            Span,
            Vec<usize>,
        ) = match &blk_plan.mixer {
            MixerWeightsPlan::Gdp(gp) => {
                let gw = gp.bind(
                    arena_base
                        .subspan(blk_plan.mixer_slice.offset, gp.total_bytes)
                        .map_err(|e| e.to_string())?,
                )?;
                let gdp_idx = *gdp_index_of_block
                    .get(&blk_plan.block_idx)
                    .ok_or_else(|| format!("missing GDP state index for block {}", blk_plan.block_idx))?;
                let bg = bound_lane.gdp[gdp_idx];
                let conv_side = bg.conv_side();
                if conv_side < sub_rows {
                    return Err(format!(
                        "cached decode GDP block {} conv_side {conv_side} < sub_rows {sub_rows}",
                        blk_plan.block_idx
                    ));
                }
                let kp = bg
                    .kp
                    .ok_or_else(|| format!("GDP block {} missing grid kp buffer", blk_plan.block_idx))?;
                let p = bg
                    .p
                    .ok_or_else(|| format!("GDP block {} missing grid p buffer", blk_plan.block_idx))?;

                let h = gdp_geom.heads;
                let conv_dim = gdp_geom.conv_channels;
                let out_dim = h * GDP_DV;

                let s_qkv = g_sc.take(conv_dim, sub_rows, 2)?;
                let s_z = g_sc.take(out_dim, sub_rows, 2)?;
                let s_dec = g_sc.take(gp.decay_pad_rows, sub_rows, 2)?;
                let s_beta_in = g_sc.take(gp.beta_pad_rows, sub_rows, 2)?;
                let s_eg = g_sc.take(64, sub_rows, 4)?;
                let s_beta = g_sc.take(64, GDP_HOUSEHOLDER * sub_rows, 4)?;
                let s_o = g_sc.take(GDP_DV, h * sub_rows, 4)?;
                let s_core = g_sc.take(out_dim, sub_rows, 2)?;
                let s_u = g_sc.take(d, sub_rows, 2)?;
                let s_q = g_sc.take(GDP_DK, h * sub_rows, 4)?;
                let s_k = g_sc.take(GDP_DK, GDP_HOUSEHOLDER * h * sub_rows, 4)?;
                let s_v = g_sc.take(GDP_DV, GDP_HOUSEHOLDER * h * sub_rows, 4)?;

                let input = MixerInput::read(
                    launcher, &mut on_pinned, MixerFormats::of(gp.proj_precision == DensePrecision::Fp8, true),
                    [d, s, sub_rows], norm_eps, [block_in, gw.mixer_read_logit, gw.mixer_norm_w],
                    &block_in_tails, &mut g_sc, &mut g_nodes,
                )?;
                let s_h = input.rows()?;
                let mut proj_tails = Vec::new();
                match gp.proj_precision {
                    DensePrecision::Bf16 => {
                        for (n, w, out) in [(conv_dim, gw.wqkv, s_qkv), (out_dim, gw.wo_gate, s_z)] {
                            proj_tails.extend(emit_bf16_nk_rows(sub_rows, d, n, [s_h, w, out], &input.deps, &mut g_nodes)?);
                        }
                    }
                    DensePrecision::Fp8 => {
                        let wqkv_sc = gw.wqkv_scale.ok_or("FP8 GDP missing wqkv_scale")?;
                        let wog_sc = gw.wo_gate_scale.ok_or("FP8 GDP missing wo_gate_scale")?;
                        proj_tails.extend(input.emit_fp8_products(
                            launcher, &mut on_pinned, sub_rows, d,
                            &[&[(conv_dim, gw.wqkv, wqkv_sc, s_qkv), (out_dim, gw.wo_gate, wog_sc, s_z)]],
                            &input.deps, &mut g_sc, &mut g_nodes,
                        )?);
                    }
                }
                proj_tails.extend(emit_bf16_nk_rows(
                    sub_rows,
                    d,
                    gp.decay_pad_rows,
                    [s_h, gw.w_decay_pad, s_dec],
                    &input.deps,
                    &mut g_nodes,
                )?);
                proj_tails.extend(emit_bf16_nk_rows(
                    sub_rows,
                    d,
                    gp.beta_pad_rows,
                    [s_h, gw.w_beta_pad, s_beta_in],
                    &input.deps,
                    &mut g_nodes,
                )?);

                let s_slot = ctrl.s_gdp_slots[gdp_idx];
                let gdp_steps = vec![
                    lower_gate_strided(
                        gdp_geom,
                        sub_rows,
                        gp.decay_pad_rows,
                        gp.beta_pad_rows,
                        s_dec,
                        s_beta_in,
                        gw.a_log,
                        gw.dt_bias,
                        s_slot,
                        s_eg,
                        s_beta,
                    )
                    .map_err(|e| e.to_string())?,
                    lower_preps(
                        gdp_geom,
                        sub_rows,
                        conv_side,
                        s_qkv,
                        gw.conv_w,
                        s_slot,
                        s_q,
                        s_k,
                        s_v,
                        bg.conv,
                    )
                    .map_err(|e| e.to_string())?,
                    lower_grid(
                        gdp_geom,
                        sub_rows,
                        1,
                        bg.slots,
                        s_q,
                        s_k,
                        s_v,
                        s_eg,
                        s_beta,
                        ctrl.s_cur_4,
                        ctrl.s_val_4,
                        bg.state,
                        kp,
                        p,
                        s_o,
                    )
                    .map_err(|e| e.to_string())?,
                    lower_post(
                        gdp_geom,
                        sub_rows,
                        out_dim,
                        0,
                        s_o,
                        s_z,
                        gw.o_norm,
                        s_core,
                    )
                    .map_err(|e| e.to_string())?,
                ];
                for sp in [bg.conv, bg.state, kp, p] {
                    push_unique_span(&mut g_reuse, &mut g_seen, sp);
                }

                let mut step_after = proj_tails;
                for step in &gdp_steps {
                    let op = match step {
                        GdpStep::Product(op) => op.clone(),
                        GdpStep::Kernel(pin, tensors, scalars) => {
                            on_pinned(pin)?;
                            Operation::Tpc(launcher.launch_pinned(pin, tensors, scalars)?)
                        }
                    };
                    let idx = g_nodes.len();
                    g_nodes.push(Node { op, after: step_after });
                    step_after = vec![idx];
                }

                let (wo_scale, n_wo) = emit_update_product(
                    launcher, gp.proj_precision, [sub_rows, out_dim, d], [s_core, gw.wo, s_u], gw.wo_scale, &step_after, &mut g_sc, &mut g_nodes,
                )?;
                (
                    s_u,
                    wo_scale,
                    gw.mixer_write_logit,
                    gw.mixer_retention_logit,
                    n_wo,
                )
            }
            MixerWeightsPlan::SparseMqa(sp) => {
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

                let rd_logit = sw.mixer_read_logit.ok_or("trunk Sparse MQA missing mixer_read_logit")?;
                let wr_logit = sw.mixer_write_logit.ok_or("trunk Sparse MQA missing mixer_write_logit")?;
                let ret_logit = sw.mixer_retention_logit.ok_or("trunk Sparse MQA missing mixer_retention_logit")?;

                let h_q = dsa_geom.q_heads;
                let s_u = g_sc.take(d, sub_rows, 2)?;
                let input = MixerInput::read(
                    launcher, &mut on_pinned, MixerFormats::of(sp.proj_precision == DensePrecision::Fp8, sp.indexer.is_some()),
                    [d, s, sub_rows], norm_eps, [block_in, rd_logit, sw.mixer_norm_w],
                    &block_in_tails, &mut g_sc, &mut g_nodes,
                )?;
                let idx_steps = lower_decode_indexer(
                    dsa_geom, key, bs, sp, sw, input.bf16, ctrl.s_cur_4, s_out_pos, &mut g_sc,
                    |span| push_unique_span(&mut g_reuse, &mut g_seen, span),
                )?;

                let s_q = g_sc.take(h_q * DSA_HEAD_DIM, sub_rows, 2)?;
                let s_ki = g_sc.take(DSA_HEAD_DIM, sub_rows, 2)?;
                let s_vi = g_sc.take(DSA_HEAD_DIM, sub_rows, 2)?;
                let s_ao = g_sc.take(h_q * DSA_HEAD_DIM, sub_rows, 2)?;

                let need_attn = DsaAttnDecodeWork::bytes_needed(dsa_geom, sub_rows);
                let attn_work = DsaAttnDecodeWork::bind(g_sc.alloc(need_attn)?, dsa_geom, sub_rows)
                    .map_err(|e| e.to_string())?;

                push_unique_span(&mut g_reuse, &mut g_seen, cache.k_cache);
                push_unique_span(&mut g_reuse, &mut g_seen, cache.v_cache);
                if let Some(kvs) = cache.kv_scale {
                    push_unique_span(&mut g_reuse, &mut g_seen, kvs);
                }

                let attn_steps = lower_sparse_attention_decode(
                    dsa_geom,
                    sub_rows,
                    0,
                    s_q,
                    s_ki,
                    s_vi,
                    &cache,
                    ctrl.s_cur_4,
                    s_out_pos,
                    &attn_work,
                    s_ao,
                )
                .map_err(|e| e.to_string())?;
                let attn_after = emit_sparse_steps(
                    launcher, dsa_geom, sub_rows, d, sp.proj_precision, input, sw, [s_q, s_ki, s_vi], idx_steps,
                    attn_steps, &mut g_sc, &mut g_nodes, &mut on_pinned,
                )?;

                let (wo_scale, n_wo) = emit_update_product(
                    launcher, sp.proj_precision, [sub_rows, h_q * DSA_HEAD_DIM, d], [s_ao, sw.wo, s_u], sw.wo_scale, &attn_after, &mut g_sc, &mut g_nodes,
                )?;
                (s_u, wo_scale, wr_logit, ret_logit, n_wo)
            }
        };

        // The write of the mixer, in one launch with the read and norm of a dense block after it.
        let shape = ResidualShape { d, s, rows: sub_rows, max_forget, norm_eps };
        let write = ResidualWrite::one(
            [block_in, post_mixer],
            (mixer_u, mixer_u_scale),
            [mixer_wr_logit, mixer_ret_logit],
            mixer_wo_deps,
        );
        let next = match (&blk_plan.ffn_slice, &blk_plan.ffn) {
            (Some(fsl), FfnWeightsPlan::Dense(dp)) => {
                let dw = dp.bind(fsl.bind(arena_base)?)?;
                let precision = dense_cfgs[&blk_plan.block_idx].dense_precision;
                Some(NextRead::of_part(precision, [dw.ffn_read_logit, dw.ffn_norm_w], shape, &mut g_sc)?)
            }
            _ => None,
        };
        let n_write = write.emit(launcher, &mut on_pinned, shape, next, &mut g_nodes)?;
        let pre_h_dense = next.and_then(|read| read.dense_input(n_write));
        let mixer_tails = vec![n_write];

        // ---------------- Sublayer 2: FFN (None, Dense, or ShortcutMoE) ----------------
        let (block_out, block_tails) = match (&blk_plan.ffn_slice, &blk_plan.ffn) {
            (None, FfnWeightsPlan::None) => (post_mixer, mixer_tails),
            (Some(fsl), FfnWeightsPlan::Dense(dp)) => {
                let d_cfg = &dense_cfgs[&blk_plan.block_idx];
                let dw = dp.bind(fsl.bind(arena_base)?)?;
                let d_sc_layout = DenseFfnScratchLayout::plan(d_cfg, sub_rows)?;
                let s_fsc = g_sc.alloc(d_sc_layout.total_bytes)?;
                let tails = emit_dense_part(
                    launcher, &mut on_pinned, shape, d_cfg, &dw, [post_mixer, target_out], s_fsc, &mixer_tails,
                    pre_h_dense, None, &mut g_nodes,
                )?;
                (target_out, tails)
            }
            (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp)) => {
                if use_wide_moe {
                    // Flush preceding joined plain nodes (ending with this block's mixer writing
                    // `post_mixer`), then hand the entire MoE sublayer cleanly to N2's
                    // `WideMoeSchedule` with a fresh `group_work_base` scratch span (preserving
                    // `ctrl`, `st_a`, `st_b`, `st_c`, and `s_out_pos`).
                    g_blocks += 1;
                    units.push(StageDecodeUnit::Plain(JoinedNodeGroup {
                        nodes: std::mem::take(&mut g_nodes),
                        reuse: std::mem::take(&mut g_reuse),
                        block_count: g_blocks,
                    }));
                    g_seen.clear();
                    g_sc = ScratchBump::new(group_work_base);
                    g_blocks = 0;
                    prev_tails.clear();
                    units.push(StageDecodeUnit::WideMoe {
                        stage_block_idx: bi,
                        block_idx: blk_plan.block_idx,
                        r_block_in: block_in,
                        r_post_mixer: post_mixer,
                        r_out: target_out,
                        scratch: group_work_base,
                    });
                    cur_streams = target_out;
                    continue;
                }
                let m_cfg = &moe_cfgs[&blk_plan.block_idx];
                let mw = mp.bind(fsl.bind(arena_base)?)?;
                let m_sc_layout = MoeScratchLayout::plan(m_cfg, sub_rows)?;
                let s_fsc = g_sc.alloc(m_sc_layout.total_bytes)?;
                let ffn_tails = emit_shortcut_moe(
                    launcher,
                    m_cfg,
                    &mw,
                    block_in,
                    post_mixer,
                    target_out,
                    s_fsc,
                    sub_rows,
                    &block_in_tails,
                    &mixer_tails,
                    &mut g_nodes,
                )?;
                (target_out, ffn_tails)
            }
            _ => return Err(format!("block {} ffn slice mismatch", blk_plan.block_idx)),
        };

        cur_streams = block_out;
        prev_tails = block_tails;
        g_blocks += 1;
    }

    if !g_nodes.is_empty() {
        units.push(StageDecodeUnit::Plain(JoinedNodeGroup {
            nodes: g_nodes,
            reuse: g_reuse,
            block_count: g_blocks,
        }));
    }

    // Optional Final LM Head chunks on the last stage (using fresh group_work_base after blocks).
    let head_chunks = if is_last_stage && key.want_all_logits {
        let (hsl, hp) = arena
            .head
            .as_ref()
            .ok_or("last stage missing HeadWeightsPlan")?;
        let hw = hp.bind(hsl.bind(arena_base)?)?;
        let elem_bytes = hp.logit_elem_bytes();
        let mut h_sc = ScratchBump::new(group_work_base);
        let s_hfinal = h_sc.take(hp.dim, sub_rows, 2)?;
        let s_logits = h_sc.take(hp.vocab_size, sub_rows, elem_bytes)?;
        let fp8_scratch = match hp.precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some([
                h_sc.take(hp.dim, sub_rows, 1)?,
                h_sc.take(64, sub_rows, 4)?,
                h_sc.take(hp.vocab_size, sub_rows, 2)?,
            ]),
        };
        emit_final_head_chunks_with_scratch(
            launcher,
            hp,
            &hw,
            norm_eps,
            cur_streams,
            s_hfinal,
            s_logits,
            fp8_scratch,
            sub_rows,
        )?
    } else {
        Vec::new()
    };

    Ok(PlannedStageDecode {
        ctrl,
        units,
        head_chunks,
    })
}

//! Plans the writing program of a whole stage.

use super::exact::ExactJoin;
use super::helpers::estimate_block_cost;
use super::layout::{
    PlannedUnifiedWriting, UnifiedCtrlLayout, MAX_JOINED_STAGE_NODES, UNIFIED_WRITING_MAX_ROWS,
};
use super::plan_head::{emit_final_head, reserve_head_outputs, HeadOutputs};
use super::plan_mixer::emit_block_mixer;
use super::residual::{open_block, write_mixer};
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::decode_cache::{
    push_unique_span, DecodeProgramKey, ExpertClass, JoinedNodeGroup, PinnedLauncher,
    StageDecodeUnit,
};
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::residual_write::{emit_dense_part, ResidualShape, ResidualWrite};
use crate::engine::nemochonk::cards::stage_loader::{FfnWeightsPlan, StageArenaPlan};
use crate::engine::nemochonk::experts::activation;
use crate::engine::nemochonk::experts::dense::{
    emit_embed_and_wres_init, DenseFfnConfig, DenseFfnScratchLayout,
};
use crate::engine::nemochonk::experts::moe::{
    emit_shortcut_moe, MoeBlockConfig, MoeScratchLayout,
};
use crate::engine::nemochonk::experts::weights::{MoeWeightSpans, V2Fp8WeightSpans};
use crate::engine::nemochonk::experts::wide::{
    BankStorage, ExpertSramMap, ExpertSramUser, SramPhase, V2JoinedInput, V2ScratchLayout,
    V2WidePlan, WideMoeBackend, WideMoeOptions, WideMoeSchedule, V2_SRAM_BANK_MAX_BYTES,
};
use crate::engine::nemochonk::recurrent::GdpGeometry;
use crate::engine::nemochonk::sparse::DsaGeometry;
use crate::engine::nemochonk::spec::NemoChonkSpec;
use crate::engine::nemochonk::state::BoundLaneState;
use g2cf_exec::{
    arena::Span,
    packets::dag::Node,
};
use std::collections::{BTreeMap, BTreeSet};

/// Builds the complete unified whole-stage WRITING program (`T = 1..=64`), joining `Embed`, all
/// `GDP` / `Sparse MQA` / `Dense FFN` / single-chunk `V2 FP8-143 MoE` blocks, fused wide-residual
/// boundaries, and `Final LM Head` into the minimum number of `PreparedDag`s (1 per stage on
/// 4-card Flash for `T = 1..=8` and 1-card Nano for `T = 1..=4`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_unified_stage_writing(
    launcher: &dyn PinnedLauncher,
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    arena_base: Span,
    sram_arena: Option<Span>,
    bound_lane: &BoundLaneState,
    gdp_geom: GdpGeometry,
    dsa_geom: DsaGeometry,
    dense_cfgs: &BTreeMap<usize, DenseFfnConfig>,
    moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
    v2_weights: &BTreeMap<usize, (MoeWeightSpans, V2Fp8WeightSpans)>,
    gdp_index_of_block: &BTreeMap<usize, usize>,
    sparse_index_of_block: &BTreeMap<usize, usize>,
    key: DecodeProgramKey,
    use_wide_moe: bool,
    exact_join: Option<&BTreeMap<usize, [bool; 2]>>,
    mut on_pinned: impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<PlannedUnifiedWriting, String> {
    let sub_rows = key.sub_rows;
    if sub_rows == 0 || sub_rows > UNIFIED_WRITING_MAX_ROWS {
        return Err(format!(
            "plan_unified_stage_writing requires 1 <= sub_rows <= {UNIFIED_WRITING_MAX_ROWS}, got {sub_rows}"
        ));
    }
    let d = spec.dim as u32;
    let s = spec.wide_residual.num_residuals as u32;
    let vocab = spec.vocab_size as u32;
    let norm_eps = spec.norm_eps as f32;
    let max_forget = spec.wide_residual.max_forget as f32;
    let streams = d.checked_mul(s).ok_or("residual width overflow")?;
    let row_stream_bytes = u64::from(streams) * 2;
    let residual_bytes = row_stream_bytes.checked_mul(u64::from(sub_rows)).ok_or("residual size overflow")?;
    let border_offset = row_stream_bytes.checked_mul(u64::from(key.border_row_offset)).ok_or("border offset overflow")?;
    let is_first_stage = arena.rank == 0;
    let is_last_stage = arena.rank + 1 == arena.world_size;

    if (!is_first_stage || !is_last_stage)
        && key.border_row_offset.saturating_add(sub_rows) > arena.border_rows
    {
        return Err(format!(
            "unified writing border rows {}+{} exceed arena.border_rows {}",
            key.border_row_offset, sub_rows, arena.border_rows
        ));
    }

    let conv_side = bound_lane
        .gdp
        .first()
        .map_or(sub_rows, |g| g.conv_side());
    let scratch_base = arena.scratch.bind(arena_base)?;
    let border_rx_base = arena.border_rx.bind(arena_base)?;
    let border_tx_base = arena.border_tx.bind(arena_base)?;

    let mut fixed_sc = ScratchBump::new(scratch_base);
    let ctrl = UnifiedCtrlLayout::allocate(&mut fixed_sc, sub_rows, bound_lane.gdp.len(), conv_side)?;
    let st_a = fixed_sc.take(streams, sub_rows, 2)?;
    let st_b = fixed_sc.take(streams, sub_rows, 2)?;
    let st_c = fixed_sc.take(streams, sub_rows, 2)?;
    let s_out_pos = fixed_sc.take(dsa_geom.topk, sub_rows, 4)?;

    // Resolve stage-uniform rotating V2 FP8-143 bank pair once across all embeddable V2 blocks.
    let wants_sram = sram_arena.is_some();
    let v2_bank_budget = sram_arena
        .map_or(V2_SRAM_BANK_MAX_BYTES, |s| (s.bytes() / 2).min(V2_SRAM_BANK_MAX_BYTES));
    let mut max_v2_bank_bytes = 0u64;
    let mut routed = Vec::new();
    for bp in &arena.blocks {
        if let Some((_, v2s)) = v2_weights.get(&bp.block_idx) {
            if let Some(cfg) = moe_cfgs.get(&bp.block_idx) {
                let vp = V2WidePlan::derive_with_budget(
                    cfg.latent_dim,
                    cfg.expert_hidden_dim,
                    v2s.d_exp_live,
                    cfg.num_experts,
                    cfg.top_k,
                    sub_rows,
                    wants_sram,
                    v2_bank_budget,
                )?;
                if vp.n_chunks() == 1 {
                    max_v2_bank_bytes = max_v2_bank_bytes.max(vp.bank_bytes);
                    if arena.moe_sram && sub_rows <= 8 {
                        routed.push(vp);
                    }
                }
            }
        }
    }
    let stage_v2_banks: Option<[Span; 2]> = if max_v2_bank_bytes > 0 {
        let uniform_bytes = max_v2_bank_bytes.next_multiple_of(256);
        if let Some(sram) = sram_arena {
            // TODO(proof #1217): `uniform_bytes <= sram.bytes() / 2` and V2Bank0/V2Bank1
            // occupy disjoint `[0..uniform_bytes)` and `[uniform_bytes..2*uniform_bytes)` spans.
            let mut map = ExpertSramMap::new(sram)?;
            let b0 = map.reserve(ExpertSramUser::V2Bank0, SramPhase::ExpertMoe, 0, uniform_bytes)?;
            let b1 = map.reserve(
                ExpertSramUser::V2Bank1,
                SramPhase::ExpertMoe,
                uniform_bytes,
                uniform_bytes,
            )?;
            Some([b0, b1])
        } else {
            let b0 = fixed_sc.alloc(uniform_bytes)?;
            let b1 = fixed_sc.alloc(uniform_bytes)?;
            Some([b0, b1])
        }
    } else {
        None
    };

    // The FP8 splits of the experts, in what the two banks leave of the SRAM.
    let activations = match activation::arena(!routed.is_empty(), sram_arena)? {
        Some(sram) => {
            let (free, windows) = activation::joined(sram, &routed, arena.moe_extra)?;
            if stage_v2_banks.iter().flatten().any(|&b| !free.contains(b)) {
                return Err("V2 activation windows overlap the weight banks".into());
            }
            windows
        }
        None => BTreeMap::new(),
    };

    // Only written rows: short prompt pieces keep the programs they were qualified in.
    let exact_join = exact_join.filter(|_| key.expert_class == ExpertClass::Writing && v2_weights.is_empty());
    let mut exact = ExactJoin::open(exact_join, moe_cfgs, sram_arena, sub_rows, &mut fixed_sc)?;

    // The Final Head's fixed output buffers on rank N - 1, so it can join the final DAG without
    // overlapping block scratch.
    let HeadOutputs {
        hfinal: head_hfinal,
        logits: head_logits,
        fp8_scratch: head_fp8_scratch,
        layout: head_layout,
        pick: head_pick,
    } = if is_last_stage && key.want_all_logits {
        reserve_head_outputs(arena, arena_base, Some(key.lane), sub_rows, &mut fixed_sc)?
    } else {
        HeadOutputs::default()
    };

    let rx_sub = if !is_first_stage {
        Some(
            border_rx_base
                .subspan(border_offset, residual_bytes)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let tx_sub = if !is_last_stage {
        Some(
            border_tx_base
                .subspan(border_offset, residual_bytes)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };

    // The capture and the logits live across group boundaries. Resetting g_sc
    // must never reclaim an earlier residual or the radar's projected query.
    let readers = if key.expert_class == ExpertClass::Writing && sub_rows <= arena.reader_rows {
        arena.step_readers.as_ref().map(|read| {
            if read.query.is_some_and(|q| !sparse_index_of_block.contains_key(&q)) {
                return Err("writing reader requires a local sparse block".into());
            }
            let head_bytes = u64::from(crate::engine::nemochonk::sparse::DSA_HEAD_DIM) * 2;
            let query_bytes = u64::from(dsa_geom.q_heads).checked_mul(head_bytes)
                .and_then(|n| n.checked_mul(u64::from(sub_rows))).ok_or("sparse query size overflow")?;
            read.reserve(&mut fixed_sc, arena.block_start..arena.block_end, tx_sub, residual_bytes, query_bytes)
        }).transpose()?
    } else {
        None
    };
    let group_work_base = fixed_sc.remaining_span()?;
    let mut units: Vec<StageDecodeUnit> = Vec::new();
    let mut g_nodes: Vec<Node> = Vec::new();
    let mut g_reuse: Vec<Span> = Vec::new();
    let mut g_seen: BTreeSet<(u64, u64)> = BTreeSet::new();
    let mut g_sc = ScratchBump::new(group_work_base);
    let mut g_blocks = 0usize;
    let mut prev_tails: Vec<usize> = Vec::new();
    let mut prev_bank_readers: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    let shape = ResidualShape { d, s, rows: sub_rows, max_forget, norm_eps };
    let mut deferred_write: Option<ResidualWrite> = None;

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
        let (mut est_nodes, mut est_bytes, embed_v2) = estimate_block_cost(
            spec,
            blk_plan,
            gdp_geom,
            dsa_geom,
            dense_cfgs,
            moe_cfgs,
            v2_weights,
            sub_rows,
            ctrl.gdp_chunks.len(),
            key.ctx_bucket,
            wants_sram,
            use_wide_moe,
        );
        if let (Some(x), FfnWeightsPlan::ShortcutMoe(_)) = (&exact, &blk_plan.ffn) {
            let (nodes, bytes) = x.cost(&moe_cfgs[&blk_plan.block_idx])?;
            est_nodes += nodes;
            est_bytes += bytes;
        }
        let rem_bytes = g_sc.remaining_span().map_or(0, |sp| sp.bytes());
        let must_flush = !g_nodes.is_empty()
            && (g_nodes.len() + est_nodes > MAX_JOINED_STAGE_NODES || rem_bytes < est_bytes);

        if must_flush {
            if let Some(dw) = deferred_write.take() {
                let _ = dw.emit(launcher, &mut on_pinned, shape, None, &mut g_nodes)?;
            }
            units.push(StageDecodeUnit::Plain(JoinedNodeGroup {
                nodes: std::mem::take(&mut g_nodes),
                reuse: std::mem::take(&mut g_reuse),
                block_count: g_blocks,
            }));
            g_seen.clear();
            g_sc = ScratchBump::new(group_work_base);
            g_blocks = 0;
            prev_tails.clear();
            prev_bank_readers = [Vec::new(), Vec::new()];
        }

        let is_last_blk = bi + 1 == n_blocks;
        let has_ffn = !matches!(blk_plan.ffn, FfnWeightsPlan::None);

        let block_in = cur_streams;
        let retained = readers.as_ref().map(|r| r.hidden(blk_plan.block_idx)).transpose()?.flatten();
        let target_out = if let Some(span) = retained {
            span
        } else if is_last_blk && !is_last_stage {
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

        for sp in [block_in, post_mixer, target_out] {
            if sp == st_a || sp == st_b || sp == st_c {
                push_unique_span(&mut g_reuse, &mut g_seen, sp);
            }
        }

        let mut reads = open_block(
            launcher, shape, arena_base, blk_plan, v2_weights, embed_v2, block_in,
            &mut deferred_write, &mut prev_tails, &mut g_sc, &mut g_nodes, &mut on_pinned,
        )?;
        let block_in_tails = prev_tails.clone();

        // ---------------- Sublayer 1: Mixer (GDP or Sparse MQA) ----------------
        let mixer = emit_block_mixer(
            launcher,
            blk_plan,
            arena_base,
            bound_lane,
            gdp_geom,
            dsa_geom,
            gdp_index_of_block,
            sparse_index_of_block,
            key,
            &ctrl,
            d,
            s,
            sub_rows,
            norm_eps,
            block_in,
            &block_in_tails,
            s_out_pos,
            readers.as_ref().and_then(|r| r.query(blk_plan.block_idx)),
            &mut reads.mixer,
            &mut g_sc,
            &mut g_nodes,
            &mut g_reuse,
            &mut g_seen,
            &mut on_pinned,
        )?;
        let mut follow = write_mixer(
            launcher, shape, arena_base, blk_plan, dense_cfgs, moe_cfgs, v2_weights, embed_v2,
            [block_in, post_mixer], mixer, &mut deferred_write, &mut g_sc, &mut g_nodes, &mut on_pinned,
        )?;
        let mixer_tails = std::mem::take(&mut follow.tails);

        // ---------------- Sublayer 2: FFN (None, Dense, V2 Embedded, or WideMoe) ----------------
        let (block_out, block_tails) = match (&blk_plan.ffn_slice, &blk_plan.ffn) {
            (None, FfnWeightsPlan::None) => (post_mixer, Vec::new()),
            (Some(fsl), FfnWeightsPlan::Dense(dp)) => {
                let d_cfg = &dense_cfgs[&blk_plan.block_idx];
                let dw = dp.bind(fsl.bind(arena_base)?)?;
                let d_sc_layout = DenseFfnScratchLayout::plan(d_cfg, sub_rows)?;
                let s_fsc = g_sc.alloc(d_sc_layout.total_bytes)?;
                let open = !is_last_blk || (is_last_stage && key.want_all_logits);
                let tails = emit_dense_part(
                    launcher, &mut on_pinned, shape, d_cfg, &dw, [post_mixer, target_out], s_fsc, &mixer_tails,
                    follow.dense.take(), open.then_some(&mut deferred_write), &mut g_nodes,
                )?;
                (target_out, tails)
            }
            (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp)) => {
                if embed_v2 {
                    let m_cfg = &moe_cfgs[&blk_plan.block_idx];
                    let (mw, v2s) = v2_weights[&blk_plan.block_idx];
                    let stage_banks = stage_v2_banks
                        .ok_or("internal: embed_v2 without stage_v2_banks")?;
                    for &b in &stage_banks {
                        push_unique_span(&mut g_reuse, &mut g_seen, b);
                    }
                    let v2_sc = V2ScratchLayout::plan_with_budget(
                        m_cfg,
                        sub_rows,
                        wants_sram,
                        v2s.d_exp_live,
                        v2_bank_budget,
                    )?;
                    let s_v2sc = g_sc.alloc(v2_sc.total_bytes)?;
                    let storage = if let Some(sram) = sram_arena {
                        BankStorage::SramBDoubleBuffer { sram_arena: sram }
                    } else {
                        BankStorage::HbmDoubleBuffer
                    };
                    let sched = match key.expert_class {
                        ExpertClass::Reading => WideMoeSchedule::for_reading(
                            m_cfg,
                            s_v2sc,
                            None,
                            sub_rows,
                            WideMoeOptions { storage, scales_normal: [true, true] },
                            WideMoeBackend::V2Fp8(v2s),
                        ),
                        ExpertClass::Writing => WideMoeSchedule::for_writing(
                            m_cfg,
                            s_v2sc,
                            None,
                            sub_rows,
                            WideMoeOptions { storage, scales_normal: [true, true] },
                            WideMoeBackend::V2Fp8(v2s),
                        ),
                    }?;
                    let sched = if !activations.is_empty() {
                        let views = [
                            activations.get(&(0, v2_sc.a1_fp8.bytes)).copied(),
                            activations.get(&(1, v2_sc.s_a2.bytes)).copied(),
                        ];
                        for &sp in views.iter().flatten() {
                            push_unique_span(&mut g_reuse, &mut g_seen, sp);
                        }
                        sched.with_routed_activation(views, stage_banks)?
                    } else {
                        sched
                    };
                    let defer_wr2 = !is_last_blk || (is_last_stage && key.want_all_logits);
                    let v2_out = sched.emit_v2_into_stage(
                        launcher,
                        m_cfg,
                        &mw,
                        block_in,
                        post_mixer,
                        target_out,
                        &V2JoinedInput {
                            block_in_tails: block_in_tails.clone(),
                            precomputed_h_shortcut: reads.shortcut.take(),
                            mixer_tails: mixer_tails.clone(),
                            precomputed_h_shared: follow.shared.take(),
                            precomputed_h_shared_fp8: follow.shared_fp8.take(),
                            stage_banks,
                            defer_write2: defer_wr2,
                        },
                        &mut prev_bank_readers,
                        &mut g_nodes,
                    )?;
                    if let Some(d2) = v2_out.deferred_write2 {
                        deferred_write = Some(ResidualWrite {
                            r_in: post_mixer,
                            u0: d2.u_routed,
                            u0_scale: None,
                            u1: Some(d2.u_shared),
                            u1_scale: d2.shared_scale,
                            write_logit: mw.ffn_write_logit,
                            retention_logit: mw.ffn_retention_logit,
                            r_out: target_out,
                            deps: d2.deps,
                        });
                        (target_out, Vec::new())
                    } else {
                        (target_out, v2_out.out_tails)
                    }
                } else if let Some(x) = exact.as_mut() {
                    let (tail, banks) = x.emit(
                        launcher,
                        blk_plan.block_idx,
                        &moe_cfgs[&blk_plan.block_idx],
                        &mp.bind(fsl.bind(arena_base)?)?,
                        [block_in, post_mixer, target_out],
                        &mut g_sc,
                        &mut g_nodes,
                    )?;
                    for b in banks {
                        push_unique_span(&mut g_reuse, &mut g_seen, b);
                    }
                    (target_out, vec![tail])
                } else if use_wide_moe {
                    // Multi-chunk V2 (T=16, 64) or BF16 CompactMme fallback: flush plain prefix,
                    // run WideMoeSchedule unit, then continue joining from block `bi + 1`.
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
                    prev_bank_readers = [Vec::new(), Vec::new()];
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
                } else {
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
            }
            _ => return Err(format!("block {} ffn slice mismatch", blk_plan.block_idx)),
        };

        cur_streams = block_out;
        prev_tails = block_tails;
        g_blocks += 1;
    }

    let head_chunks = emit_final_head(
        launcher,
        arena,
        arena_base,
        key,
        is_last_stage,
        d,
        s,
        sub_rows,
        norm_eps,
        max_forget,
        cur_streams,
        &prev_tails,
        head_hfinal,
        head_logits,
        head_fp8_scratch,
        head_layout,
        &head_pick,
        &mut deferred_write,
        &mut g_nodes,
        &mut g_reuse,
        g_blocks,
        &mut units,
        &mut on_pinned,
    )?;

    if !g_nodes.is_empty() {
        units.push(StageDecodeUnit::Plain(JoinedNodeGroup {
            nodes: g_nodes,
            reuse: g_reuse,
            block_count: g_blocks,
        }));
    }

    Ok(PlannedUnifiedWriting {
        ctrl,
        readers,
        units,
        head_chunks,
        head_hfinal,
        head_logits,
        head_layout,
        head_pick,
        expert_words: exact.map(ExactJoin::into_words).transpose()?,
    })
}

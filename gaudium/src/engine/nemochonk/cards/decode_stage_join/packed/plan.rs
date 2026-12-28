//! Whole-stage packed multi-lane WRITING planner (`M in 2..=4`, `sum(row_count) <= 16`).
//!
//! Runs `Embed`, fused wide-residual boundaries, stateless mixer projections, `Dense FFN`,
//! `V2 FP8-143` / `BF16` `Shortcut MoE`, and `Final LM Head + HeadPick/Lists` **ONCE** across all
//! `sum(row_count)` packed rows, while dispatching stateful GDP recurrence and Sparse MQA
//! indexer+attention independently per slice `m in 0..M` against each lane's own state spans and
//! `ctx_bucket_m`.

use super::super::layout::MAX_JOINED_STAGE_NODES;
use super::super::plan_head::{emit_final_head, reserve_head_outputs, HeadOutputs};
use super::super::residual::{open_block, write_mixer};
use super::layout::{PackedCtrlLayout, PackedProgramKey, PackedSliceKey, PlannedPackedWriting};
use super::mixer::{emit_packed_block_mixer, estimate_packed_block_cost};
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::decode_cache::{
    push_unique_span, DecodeProgramKey, ExpertClass, JoinedNodeGroup, PinnedLauncher,
    StageDecodeUnit,
};
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::residual_write::{emit_dense_part, ResidualShape, ResidualWrite};
use crate::engine::nemochonk::cards::stage_loader::{FfnWeightsPlan, StageArenaPlan};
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
use g2cf_exec::{arena::Span, packets::dag::Node};
use std::collections::{BTreeMap, BTreeSet};

/// Verifies that every pair of packed slices binds strictly disjoint GDP and Sparse MQA state
/// spans in HBM before emitting any DAG node.
// TODO(rusty-bends-overhaul): for all `a < b`, no GDP or Sparse MQA mutable state span of
// `bound_lanes[a]` overlaps any mutable state span of `bound_lanes[b]`.
fn verify_disjoint_lane_states(
    slices: &[PackedSliceKey],
    bound_lanes: &[BoundLaneState],
    n_gdp: usize,
    n_sparse: usize,
) -> Result<(), String> {
    if bound_lanes.len() != slices.len() {
        return Err(format!(
            "packed planner bound_lanes len {} != slice count {}",
            bound_lanes.len(),
            slices.len()
        ));
    }
    let collect_spans = |bl: &BoundLaneState, lane: usize| -> Result<Vec<Span>, String> {
        if bl.gdp.len() != n_gdp || bl.sparse.len() != n_sparse {
            return Err(format!(
                "lane {lane} bound state counts (gdp={}, sparse={}) != stage ({n_gdp}, {n_sparse})",
                bl.gdp.len(),
                bl.sparse.len()
            ));
        }
        let mut out = Vec::with_capacity(n_gdp * 4 + n_sparse * 5);
        for g in &bl.gdp {
            out.push(g.state);
            out.push(g.conv);
            if let Some(kp) = g.kp {
                out.push(kp);
            }
            if let Some(p) = g.p {
                out.push(p);
            }
        }
        for sp in &bl.sparse {
            out.push(sp.cache.k_cache);
            out.push(sp.cache.v_cache);
            if let Some(s) = sp.cache.kv_scale {
                out.push(s);
            }
            if let Some(ik) = sp.cache.idx_k_cache {
                out.push(ik);
            }
            if let Some(is) = sp.cache.idx_k_scale {
                out.push(is);
            }
        }
        Ok(out)
    };

    let mut per_slice = Vec::with_capacity(slices.len());
    for (m, sl) in slices.iter().enumerate() {
        per_slice.push(collect_spans(&bound_lanes[m], sl.lane)?);
    }
    for a in 0..slices.len() {
        for b in (a + 1)..slices.len() {
            for &sa in &per_slice[a] {
                for &sb in &per_slice[b] {
                    if sa.overlaps(sb) {
                        return Err(format!(
                            "packed step state overlap between slice {a} (lane {}) and slice {b} (lane {})",
                            slices[a].lane, slices[b].lane
                        ));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Builds the complete packed multi-lane whole-stage WRITING program (`M in 2..=4`,
/// `sum(row_count) <= 16`) sharing all stateless weight reads ONCE across all `M` lanes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_packed_stage_writing(
    launcher: &dyn PinnedLauncher,
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    arena_base: Span,
    sram_arena: Option<Span>,
    bound_lanes: &[BoundLaneState],
    gdp_geom: GdpGeometry,
    dsa_geom: DsaGeometry,
    dense_cfgs: &BTreeMap<usize, DenseFfnConfig>,
    moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
    v2_weights: &BTreeMap<usize, (MoeWeightSpans, V2Fp8WeightSpans)>,
    gdp_index_of_block: &BTreeMap<usize, usize>,
    sparse_index_of_block: &BTreeMap<usize, usize>,
    key: PackedProgramKey,
    max_step_rows: u32,
    use_wide_moe: bool,
    mut on_pinned: impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<PlannedPackedWriting, String> {
    let total_rows = key.validate(arena, max_step_rows)?;
    let slices = key.slices();
    let n_gdp = gdp_index_of_block.len();
    let n_sparse = sparse_index_of_block.len();
    verify_disjoint_lane_states(slices, bound_lanes, n_gdp, n_sparse)?;

    let d = spec.dim as u32;
    let s = spec.wide_residual.num_residuals as u32;
    let vocab = spec.vocab_size as u32;
    let norm_eps = spec.norm_eps as f32;
    let max_forget = spec.wide_residual.max_forget as f32;
    let row_stream_bytes = u64::from(d) * u64::from(s) * 2;
    let is_first_stage = arena.rank == 0;
    let is_last_stage = arena.rank + 1 == arena.world_size;

    let conv_sides: Vec<u32> = slices
        .iter()
        .enumerate()
        .map(|(m, sl)| {
            bound_lanes[m]
                .gdp
                .first()
                .map_or(sl.row_count, |g| g.conv_side())
        })
        .collect();

    let scratch_base = arena.scratch.bind(arena_base)?;
    let border_rx_base = arena.border_rx.bind(arena_base)?;
    let border_tx_base = arena.border_tx.bind(arena_base)?;

    // TODO(rusty-bends-overhaul): all fixed control, ping-pong stream, top-k, bank, and head
    // spans are allocated contiguously from `arena.scratch` without overlap for `total_rows <= 16`.
    let mut fixed_sc = ScratchBump::new(scratch_base);
    let ctrl =
        PackedCtrlLayout::allocate(&mut fixed_sc, slices, total_rows, n_gdp, &conv_sides)?;
    let st_a = fixed_sc.take(d * s, total_rows, 2)?;
    let st_b = fixed_sc.take(d * s, total_rows, 2)?;
    let st_c = fixed_sc.take(d * s, total_rows, 2)?;
    let s_out_pos = fixed_sc.take(dsa_geom.topk, total_rows, 4)?;

    // Resolve stage-uniform rotating V2 FP8-143 bank pair once across all embeddable V2 blocks.
    let wants_sram = sram_arena.is_some();
    let v2_bank_budget = sram_arena
        .map_or(V2_SRAM_BANK_MAX_BYTES, |s| (s.bytes() / 2).min(V2_SRAM_BANK_MAX_BYTES));
    let mut max_v2_bank_bytes = 0u64;
    for bp in &arena.blocks {
        if let Some((_, v2s)) = v2_weights.get(&bp.block_idx) {
            if let Some(cfg) = moe_cfgs.get(&bp.block_idx) {
                let vp = V2WidePlan::derive_with_budget(
                    cfg.latent_dim,
                    cfg.expert_hidden_dim,
                    v2s.d_exp_live,
                    cfg.num_experts,
                    cfg.top_k,
                    total_rows,
                    wants_sram,
                    v2_bank_budget,
                )?;
                if vp.n_chunks() == 1 {
                    max_v2_bank_bytes = max_v2_bank_bytes.max(vp.bank_bytes);
                }
            }
        }
    }
    let stage_v2_banks: Option<[Span; 2]> = if max_v2_bank_bytes > 0 {
        let uniform_bytes = max_v2_bank_bytes.next_multiple_of(256);
        if let Some(sram) = sram_arena {
            // TODO(rusty-bends-overhaul): `uniform_bytes <= sram.bytes() / 2` and V2Bank0/V2Bank1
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

    // The rows belong to several lanes, so the scores stay in scratch and the live runtime copies
    // each lane's rows to its own kept scores.
    let HeadOutputs {
        hfinal: head_hfinal,
        logits: head_logits,
        fp8_scratch: head_fp8_scratch,
        layout: head_layout,
        pick: head_pick,
    } = if is_last_stage && key.want_all_logits {
        reserve_head_outputs(arena, arena_base, None, total_rows, &mut fixed_sc)?
    } else {
        HeadOutputs::default()
    };

    let group_work_base = fixed_sc.remaining_span()?;

    let rx_sub = if !is_first_stage {
        Some(
            border_rx_base
                .subspan(
                    u64::from(key.border_row_offset) * row_stream_bytes,
                    u64::from(total_rows) * row_stream_bytes,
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
                    u64::from(total_rows) * row_stream_bytes,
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
    let mut prev_bank_readers: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    let shape = ResidualShape { d, s, rows: total_rows, max_forget, norm_eps };
    let mut deferred_write: Option<ResidualWrite> = None;

    // Stage 0 embeds all `total_rows` ONCE into `st_a` at the start of Group 0.
    let mut cur_streams = if is_first_stage {
        let emb_span = arena
            .tok_embeddings
            .ok_or("rank 0 missing tok_embeddings")?
            .bind(arena_base)?;
        let s_emb_tmp = g_sc.take(d, total_rows, 2)?;
        let emb_tail = emit_embed_and_wres_init(
            launcher,
            vocab,
            d,
            s,
            total_rows,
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
        let (est_nodes, est_bytes, embed_v2) = estimate_packed_block_cost(
            spec,
            blk_plan,
            gdp_geom,
            dsa_geom,
            dense_cfgs,
            moe_cfgs,
            v2_weights,
            key,
            &ctrl,
            total_rows,
            wants_sram,
            use_wide_moe,
        );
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

        for sp in [block_in, post_mixer, target_out] {
            if sp == st_a || sp == st_b || sp == st_c {
                push_unique_span(&mut g_reuse, &mut g_seen, sp);
            }
        }

        // One residual launch across `total_rows` between two parts, as in the step of one lane.
        let mut reads = open_block(
            launcher, shape, arena_base, blk_plan, v2_weights, embed_v2, block_in,
            &mut deferred_write, &mut prev_tails, &mut g_sc, &mut g_nodes, &mut on_pinned,
        )?;
        let block_in_tails = prev_tails.clone();
        // ---------------- Sublayer 1: Packed Mixer (Shared projections + per-slice state) ----------------
        let mixer = emit_packed_block_mixer(
            launcher,
            blk_plan,
            arena_base,
            bound_lanes,
            gdp_geom,
            dsa_geom,
            gdp_index_of_block,
            sparse_index_of_block,
            key,
            &ctrl,
            d,
            s,
            total_rows,
            norm_eps,
            block_in,
            &block_in_tails,
            s_out_pos,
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

        // ---------------- Sublayer 2: Shared FFN ONCE across `total_rows` ----------------
        let (block_out, block_tails) = match (&blk_plan.ffn_slice, &blk_plan.ffn) {
            (None, FfnWeightsPlan::None) => (post_mixer, Vec::new()),
            (Some(fsl), FfnWeightsPlan::Dense(dp)) => {
                let d_cfg = &dense_cfgs[&blk_plan.block_idx];
                let dw = dp.bind(fsl.bind(arena_base)?)?;
                let d_sc_layout = DenseFfnScratchLayout::plan(d_cfg, total_rows)?;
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
                        .ok_or("internal: packed embed_v2 without stage_v2_banks")?;
                    for &b in &stage_banks {
                        push_unique_span(&mut g_reuse, &mut g_seen, b);
                    }
                    let v2_sc_need = V2ScratchLayout::plan_with_budget(
                        m_cfg,
                        total_rows,
                        wants_sram,
                        v2s.d_exp_live,
                        v2_bank_budget,
                    )?
                    .total_bytes;
                    let s_v2sc = g_sc.alloc(v2_sc_need)?;
                    let storage = if let Some(sram) = sram_arena {
                        BankStorage::SramBDoubleBuffer { sram_arena: sram }
                    } else {
                        BankStorage::HbmDoubleBuffer
                    };
                    let sched = WideMoeSchedule::for_writing(
                        m_cfg,
                        s_v2sc,
                        None,
                        total_rows,
                        WideMoeOptions { storage, scales_normal: [true, true] },
                        WideMoeBackend::V2Fp8(v2s),
                    )?;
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
                } else if use_wide_moe {
                    // BF16 CompactMme / WideMoeSchedule path: flush plain prefix, emit WideMoe unit
                    // across all `total_rows` ONCE, then continue joining from block `bi + 1`.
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
                    let m_sc_layout = MoeScratchLayout::plan(m_cfg, total_rows)?;
                    let s_fsc = g_sc.alloc(m_sc_layout.total_bytes)?;
                    let ffn_tails = emit_shortcut_moe(
                        launcher,
                        m_cfg,
                        &mw,
                        block_in,
                        post_mixer,
                        target_out,
                        s_fsc,
                        total_rows,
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

    // Shared Final LM Head + HeadPick/Lists ONCE across all `total_rows` on rank N - 1.
    let head_key = DecodeProgramKey {
        lane: 0,
        sub_rows: total_rows,
        border_row_offset: key.border_row_offset,
        ctx_bucket: 0,
        want_all_logits: key.want_all_logits,
        expert_class: ExpertClass::Writing,
    };
    let head_chunks = emit_final_head(
        launcher,
        arena,
        arena_base,
        head_key,
        is_last_stage,
        d,
        s,
        total_rows,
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

    Ok(PlannedPackedWriting {
        ctrl,
        units,
        head_chunks,
        head_hfinal,
        head_logits,
        head_layout,
        head_pick,
    })
}

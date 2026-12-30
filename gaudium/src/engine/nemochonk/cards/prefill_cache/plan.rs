//! Plans the programs of one prompt tile through a stage.

use super::compile::{
    apply_next_handoff, emit_moe_write_boundary, emit_prefill_final_head,
};
use super::layout::{
    block_ffn_read_spans, block_mixer_formats, block_mixer_read_spans, block_shortcut_read_spans,
    push_compute, NextReadSpec, PlannedPrefillDag, PlannedStagePrefill,
    PrefillCtrlLayout, PrefillDagKind, PrefillProgramKey, WideMoeStepSpec,
};
use super::options::PrefillOptions;
use super::page_budget::{direct_offsets, DirectOffsets};
use super::plan_dense::{emit_dense_rows, DenseInput};
use super::plan_dsa::emit_sparse_mqa_mixer;
use super::plan_gdp::emit_gdp_mixer;
use super::split::{emit_gdp_hoisted, emit_gdp_loop, emit_sparse_hoisted, emit_sparse_loop, Staging, Tile};
use super::tile_options::MixerSplit;
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::decode_cache::{MixerFormats, MixerInput, PinnedLauncher};
use crate::engine::nemochonk::cards::direct_stage::{ScratchBump, PREFILL_MIXER_CHUNK_ROWS};
use crate::engine::nemochonk::cards::fp8_ffn_fused::emit_fp8_descale_relu2_fp8;
use crate::engine::nemochonk::cards::residual_write::ResidualShape;
use crate::engine::nemochonk::cards::stage_loader::{
    FfnWeightsPlan, MixerWeightsPlan, StageArenaPlan,
};
use crate::engine::nemochonk::cards::wres_fused::{
    emit_wres_read2_norm, emit_wres_read2_norm_dual,
};
use crate::engine::nemochonk::experts::activation;
use crate::engine::nemochonk::experts::dense::{
    emit_embed_and_wres_init, emit_fp8_nk_rows, emit_wres_read_norm, DenseFfnConfig,
};
use crate::engine::nemochonk::experts::direct_kernels::{space_1d, K};
use crate::engine::nemochonk::experts::moe::{
    emit_routed_moe_core, emit_shared_bf16_core, MoeBlockConfig,
    MoeScratchLayout, RoutedCoreParams, RoutedCoreScratch, RoutedCoreWeights, MAX_MOE_CHUNK_ROWS,
};
use crate::engine::nemochonk::experts::weights::{DensePrecision, SpanSlice};
use crate::engine::nemochonk::experts::wide::MAX_WIDE_MOE_ROWS;
use crate::engine::nemochonk::recurrent::{
    GdpGeometry, GDP_CHUNK_TOKENS,
};
use crate::engine::nemochonk::sparse::DsaGeometry;
use crate::engine::nemochonk::spec::{DsaSharing, NemoChonkSpec};
use crate::engine::nemochonk::state::BoundLaneState;
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
};
use std::collections::BTreeMap;

/// Plans all fused compute/EDMA/WideMoe steps for one cached wide-prefill stage segment.
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_cached_stage_prefill(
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
    gdp_index_of_block: &BTreeMap<usize, usize>,
    sparse_index_of_block: &BTreeMap<usize, usize>,
    key: PrefillProgramKey,
    use_wide_moe: bool,
    options: PrefillOptions,
    mut on_pinned: impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<PlannedStagePrefill, String> {
    let sub_rows = key.sub_rows;
    let on_chip = activation::arena(arena.moe_sram, sram_arena)?;
    if sub_rows < 32 || !sub_rows.is_multiple_of(GDP_CHUNK_TOKENS) {
        return Err(format!(
            "plan_cached_stage_prefill requires sub_rows >= 32 multiple of {GDP_CHUNK_TOKENS}, got {sub_rows}"
        ));
    }
    let pieces = options.tiles.split.pieces(sub_rows);
    let hoisted = pieces.is_some() && matches!(options.tiles.split, MixerSplit::Hoisted(_));
    // TODO(rusty-bends-overhaul): a tile above 4,096 rows never plans a program per piece, whose
    // pages no card holds, nor the experts without wide programs.
    if sub_rows > MAX_WIDE_MOE_ROWS && (pieces.is_none() || !use_wide_moe) {
        return Err(format!("prompt tiles of {sub_rows} rows need mixers in pieces and the wide experts"));
    }
    let d = spec.dim as u32;
    let s = spec.wide_residual.num_residuals as u32;
    let vocab = spec.vocab_size as u32;
    let norm_eps = spec.norm_eps as f32;
    let max_forget = spec.wide_residual.max_forget as f32;
    let row_stream_bytes = u64::from(d) * u64::from(s) * 2;
    let row_dim_bytes = u64::from(d) * 2;
    let is_first_stage = arena.rank == 0;
    let is_last_stage = arena.rank + 1 == arena.world_size;

    if (!is_first_stage || !is_last_stage)
        && key.border_row_offset.saturating_add(sub_rows) > arena.border_rows
    {
        return Err(format!(
            "cached prefill border rows {}+{} exceed arena.border_rows {}",
            key.border_row_offset, sub_rows, arena.border_rows
        ));
    }

    let scratch_base = arena.scratch.bind(arena_base)?;
    let border_rx_base = arena.border_rx.bind(arena_base)?;
    let border_tx_base = arena.border_tx.bind(arena_base)?;

    let mut fixed_sc = ScratchBump::new(scratch_base);
    // (a wider tile runs its mixers in chunks and always has all its rows)
    let mask = key.mask_slab(options);
    // Reserve the same slab in both programs so all wide experts see identical addresses.
    // TODO(rusty-bends-overhaul): without a mask validate_and_pack rejects every short input.
    let mut ctrl = PrefillCtrlLayout::allocate(&mut fixed_sc, sub_rows, mask.then_some(arena.lane_state.slots))?;
    if key.full_only {
        ctrl.mask = None;
    }
    let st_a = fixed_sc.take(d * s, sub_rows, 2)?;
    let st_b = fixed_sc.take(d * s, sub_rows, 2)?;
    let st_c = fixed_sc.take(d * s, sub_rows, 2)?;
    let s_out_pos = fixed_sc.take(dsa_geom.topk, sub_rows, 4)?;
    // The buffers one residual launch hands to the next: a pair for the mixers (in each format
    // they read), one for the parts after them and a pair for the shortcut reads only where the stage's formats and expert
    // path use them, so the wide experts keep the scratch their placement planned.
    // TODO(rusty-bends-overhaul): what is taken here stays within `placement::stream_ping_pong(sub_rows)`,
    // so `block_work` holds the V2 experts' scratch in every format.
    let hands_ffn = |p: DensePrecision| {
        arena.blocks.iter().any(|b| match &b.ffn {
            FfnWeightsPlan::Dense(_) => {
                dense_cfgs.get(&b.block_idx).is_some_and(|c| c.dense_precision == p)
            }
            FfnWeightsPlan::ShortcutMoe(_) => {
                !use_wide_moe
                    && moe_cfgs.get(&b.block_idx).is_some_and(|c| c.shared_precision == p)
            }
            FfnWeightsPlan::None => false,
        })
    };
    let has_sc_handoff = !use_wide_moe
        && arena.blocks.iter().any(|b| matches!(b.ffn, FfnWeightsPlan::ShortcutMoe(_)));
    let has_fp8_mix_handoff = arena.blocks.iter().any(|b| block_mixer_formats(b) != MixerFormats::Bf16);
    let s_h_mix_pair = [
        fixed_sc.take(d, sub_rows, 2)?,
        fixed_sc.take(d, sub_rows, 2)?,
    ];
    let s_h_mix_fp8_pair = if has_fp8_mix_handoff {
        Some([
            (fixed_sc.take(d, sub_rows, 1)?, fixed_sc.take(64, sub_rows, 4)?),
            (fixed_sc.take(d, sub_rows, 1)?, fixed_sc.take(64, sub_rows, 4)?),
        ])
    } else {
        None
    };
    let s_h_ffn = if hands_ffn(DensePrecision::Bf16) {
        Some(fixed_sc.take(d, sub_rows, 2)?)
    } else {
        None
    };
    let s_h_ffn_fp8_pair = if hands_ffn(DensePrecision::Fp8) {
        Some((fixed_sc.take(d, sub_rows, 1)?, fixed_sc.take(64, sub_rows, 4)?))
    } else {
        None
    };
    let s_h_sc_pair = if has_sc_handoff {
        Some([fixed_sc.take(d, sub_rows, 2)?, fixed_sc.take(d, sub_rows, 2)?])
    } else {
        None
    };
    let block_work = fixed_sc.remaining_span()?;
    if hoisted && has_fp8_mix_handoff {
        return Err("mixers in FP8 cannot run their products over the whole prompt tile".into());
    }
    let staging = match pieces {
        Some(_) if !hoisted => Some(Staging::take(block_work, d, s, dsa_geom.topk)?),
        _ => None,
    };
    let direct = match (arena.blocks.first(), arena.blocks.last()) {
        (Some(first), Some(last)) if hoisted => {
            direct_offsets(spec, first.block_idx..last.block_idx + 1, sub_rows, u64::from(key.ctx_bucket), options)?
        }
        _ => DirectOffsets::default(),
    };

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

    let mut dags: Vec<PlannedPrefillDag> = Vec::new();

    let n_blocks = arena.blocks.len();
    let mut mix_parity = 0usize;
    let mut sc_parity = 0usize;
    let mut cur_h_mix: Option<Span> = None;
    let mut cur_h_mix_fp8: Option<(Span, Span)> = None;
    let mut cur_h_sc: Option<Span> = None;

    // Stage entry: embed + wres_init (+ block 0 read_norm / read2_norm / dual!) on rank 0, or rx_sub on ranks > 0.
    let mut emit_stage_entry_read = |streams: Span,
                                     after: &[usize],
                                     nodes: &mut Vec<Node>,
                                     cur_h_mix: &mut Option<Span>,
                                     cur_h_mix_fp8: &mut Option<(Span, Span)>,
                                     cur_h_sc: &mut Option<Span>|
     -> Result<(), String> {
        let blk0 = &arena.blocks[0];
        let (m_rd, m_nw) = block_mixer_read_spans(blk0, arena_base)?;
        let formats = block_mixer_formats(blk0);
        let h_mix = s_h_mix_pair[mix_parity];
        let h_fp8 = if formats == MixerFormats::Bf16 {
            None
        } else {
            Some(s_h_mix_fp8_pair.ok_or("internal: missing FP8 mixer handoff spans")?[mix_parity])
        };
        let shortcut = block_shortcut_read_spans(blk0, arena_base, moe_cfgs, use_wide_moe)?;
        if let Some((sc_rd, sc_nw)) = shortcut {
            let h_sc = s_h_sc_pair.ok_or("internal: missing shortcut handoff spans")?[sc_parity];
            let _ = match h_fp8 {
                None => emit_wres_read2_norm(
                    launcher, &mut on_pinned, d, s, sub_rows, norm_eps, streams, m_rd, m_nw, sc_rd, sc_nw, h_mix, h_sc,
                    after, nodes,
                )?,
                Some((hf8, hsx)) => emit_wres_read2_norm_dual(
                    launcher, &mut on_pinned, d, s, sub_rows, norm_eps, streams, m_rd, m_nw, sc_rd, sc_nw, h_mix, h_sc,
                    hf8, hsx, after, nodes,
                )?,
            };
            *cur_h_sc = Some(h_sc);
        } else {
            MixerInput {
                bf16: (formats != MixerFormats::Fp8).then_some(h_mix),
                fp8: h_fp8.map(|(x, scale)| [x, scale]),
                deps: Vec::new(),
            }
            .fill(launcher, &mut on_pinned, [d, s, sub_rows], norm_eps, [streams, m_rd, m_nw], after, nodes)?;
        }
        *cur_h_mix = (formats != MixerFormats::Fp8).then_some(h_mix);
        *cur_h_mix_fp8 = h_fp8;
        Ok(())
    };

    let mut cur_streams = if is_first_stage {
        let emb_span = arena
            .tok_embeddings
            .ok_or("rank 0 missing tok_embeddings")?
            .bind(arena_base)?;
        // (only the first program reads it, and no block has work in it yet)
        let s_emb_tmp = ScratchBump::new(block_work).take(d, sub_rows, 2)?;
        let mut nodes = Vec::new();
        let n_init = emit_embed_and_wres_init(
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
            &mut nodes,
        )?;
        if n_blocks > 0 && staging.is_none() {
            emit_stage_entry_read(
                st_a,
                &[n_init],
                &mut nodes,
                &mut cur_h_mix,
                &mut cur_h_mix_fp8,
                &mut cur_h_sc,
            )?;
        }
        push_compute(&mut dags, nodes, Vec::new());
        st_a
    } else {
        let rx = rx_sub.ok_or("non-first stage missing rx_sub")?;
        if n_blocks > 0 && staging.is_none() {
            let mut nodes = Vec::new();
            emit_stage_entry_read(
                rx,
                &[],
                &mut nodes,
                &mut cur_h_mix,
                &mut cur_h_mix_fp8,
                &mut cur_h_sc,
            )?;
            push_compute(&mut dags, nodes, Vec::new());
        }
        rx
    };

    let head_norm_spans = if is_last_stage {
        if let Some((hsl, hp)) = &arena.head {
            let hw = hp.bind(hsl.bind(arena_base)?)?;
            Some((hw.final_read_logit, hw.final_norm_w))
        } else {
            None
        }
    } else {
        None
    };

    let mut ping = false;
    let mut final_conv_slot = key.conv_slot_in;
    let mut final_all_hidden_ready = false;

    for bi in 0..n_blocks {
        let blk_plan = &arena.blocks[bi];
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

        // Look ahead to what immediately consumes `target_out` (for FFN write fusion, or mixer write when no FFN).
        let next_mix_buf = s_h_mix_pair[1 - mix_parity];
        let next_sc_buf = s_h_sc_pair.map(|p| p[1 - sc_parity]);
        let can_fuse_dual_after = match &blk_plan.ffn {
            FfnWeightsPlan::ShortcutMoe(_) if !use_wide_moe => moe_cfgs
                .get(&blk_plan.block_idx)
                .is_some_and(|c| c.shared_precision == DensePrecision::Fp8),
            _ => true,
        };
        // (a loop writes one piece at a time, so nothing after it finds its input ready)
        let next_after_block = if staging.is_some() {
            NextReadSpec::None
        } else if !is_last_blk {
            let next_blk = &arena.blocks[bi + 1];
            let (m_rd, m_nw) = block_mixer_read_spans(next_blk, arena_base)?;
            let next_mode = block_mixer_formats(next_blk);
            let next_fp8_buf = s_h_mix_fp8_pair.map(|p| p[1 - mix_parity]);
            if let Some((sc_rd, sc_nw)) =
                block_shortcut_read_spans(next_blk, arena_base, moe_cfgs, use_wide_moe)?
            {
                if can_fuse_dual_after && next_mode != MixerFormats::Bf16 {
                    let (out1_fp8, act_scale) =
                        next_fp8_buf.ok_or("internal: missing FP8 mixer handoff spans")?;
                    NextReadSpec::TwoDual {
                        read1_logit: m_rd,
                        norm1_w: m_nw,
                        out1: next_mix_buf,
                        read2_logit: sc_rd,
                        norm2_w: sc_nw,
                        out2: next_sc_buf.ok_or("internal: missing shortcut handoff spans")?,
                        out1_fp8,
                        act_scale,
                    }
                } else {
                    NextReadSpec::Two {
                        read1_logit: m_rd,
                        norm1_w: m_nw,
                        out1: next_mix_buf,
                        read2_logit: sc_rd,
                        norm2_w: sc_nw,
                        out2: next_sc_buf.ok_or("internal: missing shortcut handoff spans")?,
                    }
                }
            } else if can_fuse_dual_after && next_mode == MixerFormats::Fp8 {
                let (out1_fp8, act_scale) =
                    next_fp8_buf.ok_or("internal: missing FP8 mixer handoff spans")?;
                NextReadSpec::OneFp8 {
                    read1_logit: m_rd,
                    norm1_w: m_nw,
                    out1_fp8,
                    act_scale,
                }
            } else if can_fuse_dual_after && next_mode == MixerFormats::Both {
                let (out1_fp8, act_scale) =
                    next_fp8_buf.ok_or("internal: missing FP8 mixer handoff spans")?;
                NextReadSpec::OneDual {
                    read1_logit: m_rd,
                    norm1_w: m_nw,
                    out1: next_mix_buf,
                    out1_fp8,
                    act_scale,
                }
            } else {
                NextReadSpec::One {
                    read1_logit: m_rd,
                    norm1_w: m_nw,
                    out1: next_mix_buf,
                }
            }
        } else if is_last_stage && key.want_all_hidden {
            if let Some((frd, fnw)) = head_norm_spans {
                NextReadSpec::One {
                    read1_logit: frd,
                    norm1_w: fnw,
                    out1: next_mix_buf,
                }
            } else {
                NextReadSpec::None
            }
        } else {
            NextReadSpec::None
        };

        // What immediately consumes `post_mixer`: block's BF16 or FP8 FFN read, or `next_after_block` if no FFN.
        let ffn_read = match &staging {
            Some(_) => None,
            None => block_ffn_read_spans(blk_plan, arena_base, dense_cfgs, moe_cfgs, use_wide_moe)?,
        };
        let mixer_write_next = if has_ffn {
            match ffn_read {
                Some((rd, nw, DensePrecision::Bf16)) => NextReadSpec::One {
                    read1_logit: rd,
                    norm1_w: nw,
                    out1: s_h_ffn.ok_or("internal: missing BF16 FFN handoff span")?,
                },
                Some((rd, nw, DensePrecision::Fp8)) => {
                    let (out1_fp8, act_scale) =
                        s_h_ffn_fp8_pair.ok_or("internal: missing FP8 FFN handoff spans")?;
                    NextReadSpec::OneFp8 {
                        read1_logit: rd,
                        norm1_w: nw,
                        out1_fp8,
                        act_scale,
                    }
                }
                None => NextReadSpec::None,
            }
        } else {
            next_after_block
        };
        let mut cur_h_ffn: Option<Span> = None;
        let mut cur_h_ffn_fp8: Option<(Span, Span)> = None;

        // ---------------- Sublayer 1: Mixer (GDP or Sparse MQA) ----------------
        let tile = pieces.map(|pieces| Tile {
            ctrl: &ctrl,
            key,
            options,
            d,
            s,
            pieces,
            norm_eps,
            max_forget,
            arena_base,
            sram: sram_arena,
            block_in,
            post_mixer,
        });
        let state_of = |of: &BTreeMap<usize, usize>| {
            of.get(&blk_plan.block_idx).copied().ok_or_else(|| format!("missing state index for block {}", blk_plan.block_idx))
        };
        // (buffers for a piece, in the formats the mixer reads)
        let piece_input = || {
            let formats = block_mixer_formats(blk_plan);
            let fp8 = s_h_mix_fp8_pair.filter(|_| formats != MixerFormats::Bf16).map(|[(x, scale), _]| [x, scale]);
            let bf16 = (formats != MixerFormats::Fp8).then_some(s_h_mix_pair[0]);
            MixerInput { bf16, fp8, deps: Vec::new() }.slice(d, 0, PREFILL_MIXER_CHUNK_ROWS)
        };
        match (&blk_plan.mixer, &tile) {
            (MixerWeightsPlan::Gdp(gp), Some(tile)) => {
                let state = bound_lane.gdp[state_of(gdp_index_of_block)?];
                if let Some(staging) = &staging {
                    emit_gdp_loop(
                        launcher, tile, blk_plan, gp, state, gdp_geom, staging, piece_input()?, &mut dags, &mut on_pinned,
                    )?;
                } else {
                    let input = (cur_h_mix.take(), s_h_mix_pair[mix_parity]);
                    emit_gdp_hoisted(
                        launcher, tile, blk_plan, gp, state, gdp_geom, block_work, direct.gdp, input, mixer_write_next,
                        &mut dags, &mut on_pinned,
                    )?;
                }
            }
            (MixerWeightsPlan::SparseMqa(sp), Some(tile)) => {
                let state = bound_lane.sparse[state_of(sparse_index_of_block)?];
                if let Some(staging) = &staging {
                    emit_sparse_loop(
                        launcher, tile, blk_plan, sp, state, dsa_geom, staging, s_out_pos, piece_input()?, &mut dags,
                        &mut on_pinned,
                    )?;
                } else {
                    let direct = if state.sharing == DsaSharing::Shared { direct.shared_sparse } else { direct.full_sparse };
                    let input = (cur_h_mix.take(), s_h_mix_pair[mix_parity]);
                    emit_sparse_hoisted(
                        launcher, tile, blk_plan, sp, state, dsa_geom, block_work, s_out_pos, direct, input,
                        mixer_write_next, &mut dags, &mut on_pinned,
                    )?;
                }
            }
            (MixerWeightsPlan::Gdp(gp), None) => {
                emit_gdp_mixer(
                    launcher,
                    blk_plan,
                    gp,
                    arena_base,
                    bound_lane,
                    gdp_geom,
                    gdp_index_of_block,
                    key,
                    &ctrl,
                    d,
                    s,
                    sub_rows,
                    norm_eps,
                    max_forget,
                    block_in,
                    post_mixer,
                    block_work,
                    s_h_mix_pair,
                    s_h_mix_fp8_pair,
                    mix_parity,
                    mixer_write_next,
                    &mut cur_h_mix,
                    &mut cur_h_mix_fp8,
                    &mut final_conv_slot,
                    options.head_pingpong,
                    &mut dags,
                    &mut on_pinned,
                )?;
            }
            (MixerWeightsPlan::SparseMqa(sp), None) => {
                emit_sparse_mqa_mixer(
                    launcher,
                    blk_plan,
                    sp,
                    arena_base,
                    sram_arena,
                    bound_lane,
                    dsa_geom,
                    sparse_index_of_block,
                    key,
                    options,
                    &ctrl,
                    d,
                    s,
                    sub_rows,
                    norm_eps,
                    max_forget,
                    row_dim_bytes,
                    row_stream_bytes,
                    block_in,
                    post_mixer,
                    block_work,
                    s_out_pos,
                    s_h_mix_pair,
                    s_h_mix_fp8_pair,
                    mix_parity,
                    mixer_write_next,
                    &mut cur_h_mix,
                    &mut cur_h_mix_fp8,
                    &mut dags,
                    &mut on_pinned,
                )?;
            }
        }

        // Update handoff flags produced by the mixer write.
        if has_ffn {
            match ffn_read {
                Some((_, _, DensePrecision::Bf16)) => {
                    cur_h_ffn = s_h_ffn;
                }
                Some((_, _, DensePrecision::Fp8)) => {
                    cur_h_ffn_fp8 = s_h_ffn_fp8_pair;
                }
                None => {}
            }
        } else {
            apply_next_handoff(
                next_after_block,
                is_last_blk,
                &mut cur_h_mix,
                &mut cur_h_mix_fp8,
                &mut cur_h_sc,
                &mut mix_parity,
                &mut sc_parity,
                &mut final_all_hidden_ready,
            );
        }

        // ---------------- Sublayer 2: FFN (None, Dense, or ShortcutMoE) ----------------
        let block_out = match (&blk_plan.ffn_slice, &blk_plan.ffn) {
            (None, FfnWeightsPlan::None) => post_mixer,
            (Some(fsl), FfnWeightsPlan::Dense(dp)) => {
                let d_cfg = &dense_cfgs[&blk_plan.block_idx];
                let dw = dp.bind(fsl.bind(arena_base)?)?;
                let input = DenseInput { bf16: cur_h_ffn.take(), fp8: cur_h_ffn_fp8.take() };
                let shape = |rows| ResidualShape { d, s, rows, max_forget, norm_eps };
                if let (Some(staging), Some(tile)) = (&staging, &tile) {
                    dags.push(staging.stream_loop(tile, [post_mixer, target_out], |streams, work| {
                        let body = emit_dense_rows(
                            launcher, &mut on_pinned, d_cfg, &dw, on_chip, shape(PREFILL_MIXER_CHUNK_ROWS), streams, input,
                            NextReadSpec::None, work,
                        )?;
                        Ok(vec![body])
                    })?);
                } else {
                    // Programs of at most 1,024 rows keep their size and scratch at any tile width.
                    // With hoisted mixers one program takes the whole tile.
                    let step = if hoisted { sub_rows } else { sub_rows.min(PREFILL_MIXER_CHUNK_ROWS) };
                    for r0 in (0..sub_rows).step_by(step as usize) {
                        let t = (sub_rows - r0).min(step);
                        let part = |streams: Span| {
                            streams
                                .subspan(u64::from(r0) * row_stream_bytes, u64::from(t) * row_stream_bytes)
                                .map_err(|e| e.to_string())
                        };
                        dags.push(emit_dense_rows(
                            launcher, &mut on_pinned, d_cfg, &dw, on_chip, shape(t), [part(post_mixer)?, part(target_out)?],
                            input.slice(d, r0, t)?, next_after_block.slice(r0, t, d)?, block_work,
                        )?);
                    }
                }
                apply_next_handoff(
                    next_after_block,
                    is_last_blk,
                    &mut cur_h_mix,
                    &mut cur_h_mix_fp8,
                    &mut cur_h_sc,
                    &mut mix_parity,
                    &mut sc_parity,
                    &mut final_all_hidden_ready,
                );
                target_out
            }
            (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp)) => {
                if use_wide_moe {
                    // Hand off cleanly to N4/N2's lane- & ctx_bucket-independent `wide_moe_cache`
                    // (0 B persistent SRAM across phases, 0.00 ms prepare across tiles/buckets/lanes).
                    let _ = (fsl, mp);
                    let wide = WideMoeStepSpec {
                        stage_block_idx: bi,
                        block_idx: blk_plan.block_idx,
                        r_block_in: block_in,
                        r_post_mixer: post_mixer,
                        r_out: target_out,
                        work_base: block_work,
                    };
                    dags.push(PlannedPrefillDag::of(PrefillDagKind::WideMoe(wide), Vec::new(), Vec::new()));
                    cur_h_mix = None;
                    cur_h_mix_fp8 = None;
                    cur_h_sc = None;
                    let _ = cur_h_ffn.take();
                    let _ = cur_h_ffn_fp8.take();
                    target_out
                } else {
                let m_cfg = &moe_cfgs[&blk_plan.block_idx];
                let mw = mp.bind(fsl.bind(arena_base)?)?;
                let chunk_rows = sub_rows.min(MAX_MOE_CHUNK_ROWS);
                let m_sc_layout = MoeScratchLayout::plan(m_cfg, chunk_rows)?;
                let mut f_sc = ScratchBump::new(block_work);
                let s_fsc = f_sc.alloc(m_sc_layout.total_bytes)?;

                let h_sc_full = cur_h_sc.take();
                let h_sh_full = cur_h_ffn.take();
                let h_sh_fp8_full = cur_h_ffn_fp8.take();

                let mut r0 = 0u32;
                while r0 < sub_rows {
                    let t = (sub_rows - r0).min(MAX_MOE_CHUNK_ROWS);
                    let off_st = u64::from(r0) * row_stream_bytes;
                    let len_st = u64::from(t) * row_stream_bytes;
                    let off_d = u64::from(r0) * row_dim_bytes;
                    let len_d = u64::from(t) * row_dim_bytes;
                    let bi_sub = block_in.subspan(off_st, len_st).map_err(|e| e.to_string())?;
                    let pm_sub = post_mixer.subspan(off_st, len_st).map_err(|e| e.to_string())?;
                    let out_sub = target_out.subspan(off_st, len_st).map_err(|e| e.to_string())?;

                    let mut nodes = Vec::new();
                    let sc_t = MoeScratchLayout::plan(m_cfg, t)?;
                    let bind = |sl: SpanSlice| sl.bind(s_fsc);
                    let u_routed = bind(sc_t.u_routed)?;
                    let u_shared = bind(sc_t.u_shared)?;
                    let (h_sc_sub, sc_deps) = match h_sc_full {
                        Some(sp) => (sp.subspan(off_d, len_d).map_err(|e| e.to_string())?, Vec::new()),
                        None => {
                            let fb = bind(sc_t.h_shortcut)?;
                            let n = emit_wres_read_norm(
                                launcher, d, s, t, norm_eps, bi_sub, mw.shortcut_read_logit, mw.shortcut_norm_w, fb, &[], &mut nodes,
                            )?;
                            (fb, vec![n])
                        }
                    };
                    let n_up = emit_routed_moe_core(
                        launcher,
                        &RoutedCoreParams {
                            dim: m_cfg.dim,
                            num_experts: m_cfg.num_experts,
                            top_k: m_cfg.top_k,
                            latent_dim: m_cfg.latent_dim,
                            expert_hidden_dim: m_cfg.expert_hidden_dim,
                            routed_scale: m_cfg.routed_scale,
                            clamp_scale: m_cfg.clamp_scale,
                            norm_eps: m_cfg.norm_eps,
                            router_flags: m_cfg.router_flags(),
                            w1_extents: m_cfg.weights_plan.w1_extents,
                            w2_extents: m_cfg.weights_plan.w2_extents,
                        },
                        &RoutedCoreWeights {
                            gate_w: mw.gate_w,
                            router_biases: mw.router_biases,
                            down_proj_w: mw.down_proj_w,
                            down_proj_scale: mw.down_proj_scale,
                            latent_norm_w: mw.latent_norm_w,
                            up_proj_w: mw.up_proj_w,
                            up_proj_scale: mw.up_proj_scale,
                            w1_codes: mw.w1_codes,
                            w1_scales: mw.w1_scales,
                            w2_codes: mw.w2_codes,
                            w2_scales: mw.w2_scales,
                        },
                        &RoutedCoreScratch {
                            logits: bind(sc_t.logits)?,
                            ids: bind(sc_t.ids)?,
                            rw: bind(sc_t.rw)?,
                            plan: bind(sc_t.plan)?,
                            down_fp8: sc_t.down_fp8.map(bind).transpose()?,
                            down_sx: sc_t.down_sx.map(bind).transpose()?,
                            down_raw: sc_t.down_raw.map(bind).transpose()?,
                            z_lat: bind(sc_t.z_lat)?,
                            act: bind(sc_t.act)?,
                            y_exp: bind(sc_t.y_exp)?,
                            y_lat: bind(sc_t.y_lat)?,
                            y_lat_norm: bind(sc_t.y_lat_norm)?,
                            up_fp8: sc_t.up_fp8.map(bind).transpose()?,
                            up_sx: sc_t.up_sx.map(bind).transpose()?,
                            up_raw: sc_t.up_raw.map(bind).transpose()?,
                            u_routed,
                        },
                        h_sc_sub,
                        t,
                        &sc_deps,
                        &mut nodes,
                    )?;
                    let (n_sh2, extra_scale) = match m_cfg.shared_precision {
                        DensePrecision::Bf16 => {
                            let (h_sh_sub, sh_deps) = match h_sh_full {
                                Some(sp) => (sp.subspan(off_d, len_d).map_err(|e| e.to_string())?, Vec::new()),
                                None => {
                                    let fb = bind(sc_t.h_shared)?;
                                    let n = emit_wres_read_norm(
                                        launcher, d, s, t, norm_eps, pm_sub, mw.ffn_read_logit, mw.ffn_norm_w, fb, &[], &mut nodes,
                                    )?;
                                    (fb, vec![n])
                                }
                            };
                            let n2 = emit_shared_bf16_core(
                                launcher,
                                d,
                                m_cfg.shared_hidden_dim,
                                m_cfg.clamp_scale,
                                h_sh_sub,
                                mw.shared_w1,
                                mw.shared_w2,
                                bind(sc_t.sh_h)?,
                                bind(sc_t.sh_a)?,
                                u_shared,
                                t,
                                &sh_deps,
                                &mut nodes,
                            )?;
                            (n2, None)
                        }
                        DensePrecision::Fp8 => {
                            let sh_sa = bind(sc_t.sh_sa.ok_or("FP8 MoE scratch missing sh_sa")?)?;
                            let sh_w1_sc = mw.shared_w1_scale.ok_or("FP8 MoE missing shared_w1_scale")?;
                            let sh_w2_sc = mw.shared_w2_scale.ok_or("FP8 MoE missing shared_w2_scale")?;
                            let (h_sh_sub, sx_sub, sh_deps) = match h_sh_fp8_full {
                                Some((hf8, hsx)) => {
                                    let off_f8 = u64::from(r0) * u64::from(d);
                                    let len_f8 = u64::from(t) * u64::from(d);
                                    let off_sc = u64::from(r0) * 64 * 4;
                                    let len_sc = u64::from(t) * 64 * 4;
                                    (
                                        hf8.subspan(off_f8, len_f8).map_err(|e| e.to_string())?,
                                        hsx.subspan(off_sc, len_sc).map_err(|e| e.to_string())?,
                                        Vec::new(),
                                    )
                                }
                                None => {
                                    let fb = bind(sc_t.h_shared)?;
                                    let sx = bind(sc_t.sh_sx.ok_or("FP8 MoE scratch missing sh_sx")?)?;
                                    let l_rn = launcher.launch(
                                        K::NcWresReadNormFp8,
                                        &[
                                            (pm_sub, &[d, s, t]),
                                            (mw.ffn_read_logit, &[s]),
                                            (mw.ffn_norm_w, &[d]),
                                            (fb, &[d, t]),
                                            (sx, &[64, t]),
                                        ],
                                        &[norm_eps.to_bits()],
                                        space_1d(t)?,
                                    )?;
                                    let n = nodes.len();
                                    nodes.push(Node { op: Operation::Tpc(l_rn), after: vec![] });
                                    (fb, sx, vec![n])
                                }
                            };
                            let sh_h = bind(sc_t.sh_h)?;
                            let sh_a = bind(sc_t.sh_a)?;
                            let n_sh1 = emit_fp8_nk_rows(
                                t,
                                d,
                                m_cfg.shared_hidden_dim,
                                [h_sh_sub, mw.shared_w1, sh_h],
                                &sh_deps,
                                &mut nodes,
                            )?;
                            let n_sh_act = emit_fp8_descale_relu2_fp8(
                                launcher,
                                &mut on_pinned,
                                m_cfg.shared_hidden_dim,
                                t,
                                m_cfg.clamp_scale,
                                sh_h,
                                sh_w1_sc,
                                sx_sub,
                                sh_a,
                                sh_sa,
                                &n_sh1,
                                &mut nodes,
                            )?;
                            let n2 = emit_fp8_nk_rows(
                                t,
                                m_cfg.shared_hidden_dim,
                                d,
                                [sh_a, mw.shared_w2, u_shared],
                                &[n_sh_act],
                                &mut nodes,
                            )?;
                            (n2, Some((sh_w2_sc, sh_sa)))
                        }
                    };
                    let mut wr_deps = n_up;
                    wr_deps.extend(n_sh2);
                    let sub_next = next_after_block.slice(r0, t, d)?;
                    let _ = emit_moe_write_boundary(
                        launcher,
                        &mut on_pinned,
                        d,
                        s,
                        t,
                        max_forget,
                        norm_eps,
                        pm_sub,
                        u_routed,
                        u_shared,
                        extra_scale,
                        mw.ffn_write_logit,
                        mw.ffn_retention_logit,
                        out_sub,
                        sub_next,
                        &wr_deps,
                        &mut nodes,
                    )?;
                    push_compute(&mut dags, nodes, Vec::new());
                    r0 += t;
                }
                apply_next_handoff(
                    next_after_block,
                    is_last_blk,
                    &mut cur_h_mix,
                    &mut cur_h_mix_fp8,
                    &mut cur_h_sc,
                    &mut mix_parity,
                    &mut sc_parity,
                    &mut final_all_hidden_ready,
                );
                target_out
                }
            }
            _ => return Err(format!("block {} ffn slice mismatch", blk_plan.block_idx)),
        };

        cur_streams = block_out;
    }

    // Optional Final Norm (all hidden) and/or Final LM Head (last row only) on rank N - 1.
    let (all_hidden, last_head) = emit_prefill_final_head(
        launcher,
        arena,
        arena_base,
        key,
        is_last_stage,
        sub_rows,
        norm_eps,
        row_stream_bytes,
        cur_streams,
        block_work,
        s_h_mix_pair,
        mix_parity,
        final_all_hidden_ready,
        ctrl.mask,
        &mut on_pinned,
        &mut dags,
    )?;

    let total_nodes = dags.iter().map(PlannedPrefillDag::node_count).sum();
    Ok(PlannedStagePrefill {
        zero_edma_tiers: direct,
        // Attention over all keys of a short context depends on the context length as the scans do.
        can_splice_ctx_scans: hoisted && !dsa_geom.dsa_dense_short && !dsa_geom.dsa_contig_kv,
        ctrl,
        dags,
        next_conv_slot: final_conv_slot,
        all_hidden,
        last_head,
        block_work,
        total_nodes,
    })
}

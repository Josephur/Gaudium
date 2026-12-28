//! The residual steps between the blocks of a stage: the write of one part and the read of the next
//! as one launch, for the steps of one lane and for the packed steps of several.

use super::helpers::mixer_read_weights;
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::decode_cache::{MixerFormats, MixerInput, PinnedLauncher};
use crate::engine::nemochonk::cards::direct_stage::ScratchBump;
use crate::engine::nemochonk::cards::stage_loader::{FfnWeightsPlan, StageBlockPlan};
use crate::engine::nemochonk::cards::residual_write::{NextRead, ResidualShape, ResidualWrite};
use crate::engine::nemochonk::cards::wres_fused::{emit_wres_read2_norm, emit_wres_read2_norm_dual};
use crate::engine::nemochonk::experts::dense::{DenseFfnConfig, PrecomputedDenseInput};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::{
    DensePrecision, MoeWeightSpans, V2Fp8WeightSpans,
};
use g2cf_exec::{arena::Span, packets::dag::Node};
use std::collections::BTreeMap;

/// What a mixer hands to its write: the update, the scales of a raw FP8 product, the write and the
/// retention logit, and its last nodes.
pub(super) type MixerUpdate = (Span, Option<(Span, Span)>, Span, Span, Vec<usize>);

/// What the write before a block already read for it.
#[derive(Default)]
pub(super) struct BlockReads {
    pub(super) mixer: Option<MixerInput>,
    pub(super) shortcut: Option<(Span, Vec<usize>)>,
}

/// What the write after a mixer already read for the part that follows it, and its last nodes.
#[derive(Default)]
pub(super) struct MixerFollow {
    pub(super) tails: Vec<usize>,
    pub(super) shared: Option<(Span, Vec<usize>)>,
    pub(super) shared_fp8: Option<(Span, Span, Vec<usize>)>,
    pub(super) dense: Option<PrecomputedDenseInput>,
}

/// Fuses the write the block before left open with the read+norm(s) of this block. At the start of a
/// program, where no write is open, an embedded V2 block gets its two reads in one launch.
#[allow(clippy::too_many_arguments)]
pub(super) fn open_block(
    launcher: &dyn PinnedLauncher,
    shape: ResidualShape,
    arena_base: Span,
    blk_plan: &StageBlockPlan,
    v2_weights: &BTreeMap<usize, (MoeWeightSpans, V2Fp8WeightSpans)>,
    embed_v2: bool,
    block_in: Span,
    deferred: &mut Option<ResidualWrite>,
    prev_tails: &mut Vec<usize>,
    sc: &mut ScratchBump,
    nodes: &mut Vec<Node>,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<BlockReads, String> {
    let ResidualShape { d, s, rows, norm_eps, .. } = shape;
    let mut reads = BlockReads::default();
    if let Some(write) = deferred.take() {
        let rd = mixer_read_weights(arena_base, blk_plan, v2_weights, embed_v2)?;
        // (no kernel writes a plain second update beside FP8 rows: the mixer then converts them)
        let formats = if write.can_read_fp8() { rd.mix_formats } else { MixerFormats::Bf16 };
        // (the launch with two reads leaves BF16 rows also for a mixer that takes only FP8)
        let bf16 = if formats == MixerFormats::Fp8 && rd.shortcut.is_none() { None } else { Some(sc.take(d, rows, 2)?) };
        let second = match rd.shortcut {
            Some((logit, norm_w)) => Some([logit, norm_w, sc.take(d, rows, 2)?]),
            None => None,
        };
        let fp8 = if formats == MixerFormats::Bf16 { None } else { Some([sc.take(d, rows, 1)?, sc.take(64, rows, 4)?]) };
        let next = NextRead { logit: rd.mix_read_logit, norm_w: rd.mix_norm_w, bf16, fp8, second };
        let nid = write.emit(launcher, on_pinned, shape, Some(next), nodes)?;
        reads.mixer = Some(MixerInput { bf16: bf16.filter(|_| formats != MixerFormats::Fp8), fp8, deps: vec![nid] });
        reads.shortcut = second.map(|[_, _, h]| (h, vec![nid]));
        *prev_tails = vec![nid];
    } else if embed_v2 {
        let rd = mixer_read_weights(arena_base, blk_plan, v2_weights, true)?;
        if let Some((sc_rd, sc_nw)) = rd.shortcut {
            let s_hm = sc.take(d, rows, 2)?;
            let s_hs = sc.take(d, rows, 2)?;
            let (fp8, nid) = if rd.mix_formats == MixerFormats::Bf16 {
                (
                    None,
                    emit_wres_read2_norm(
                        launcher, on_pinned, d, s, rows, norm_eps, block_in, rd.mix_read_logit, rd.mix_norm_w,
                        sc_rd, sc_nw, s_hm, s_hs, prev_tails, nodes,
                    )?,
                )
            } else {
                let [x, scale] = [sc.take(d, rows, 1)?, sc.take(64, rows, 4)?];
                (
                    Some([x, scale]),
                    emit_wres_read2_norm_dual(
                        launcher, on_pinned, d, s, rows, norm_eps, block_in, rd.mix_read_logit, rd.mix_norm_w,
                        sc_rd, sc_nw, s_hm, s_hs, x, scale, prev_tails, nodes,
                    )?,
                )
            };
            let bf16 = (rd.mix_formats != MixerFormats::Fp8).then_some(s_hm);
            reads.mixer = Some(MixerInput { bf16, fp8, deps: vec![nid] });
            reads.shortcut = Some((s_hs, vec![nid]));
        }
    }
    Ok(reads)
}

/// Writes the output `mixer = (update, its scales, write logit, retention logit, nodes)` of a mixer to
/// the streams, fused with the read+norm of the V2 shared expert or the dense block after it. Without
/// a part after it, the write stays open for the next block or the head.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_mixer(
    launcher: &dyn PinnedLauncher,
    shape: ResidualShape,
    arena_base: Span,
    blk_plan: &StageBlockPlan,
    dense_cfgs: &BTreeMap<usize, DenseFfnConfig>,
    moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
    v2_weights: &BTreeMap<usize, (MoeWeightSpans, V2Fp8WeightSpans)>,
    embed_v2: bool,
    [block_in, post_mixer]: [Span; 2],
    (update, scale, write_logit, retention_logit, deps): MixerUpdate,
    deferred: &mut Option<ResidualWrite>,
    sc: &mut ScratchBump,
    nodes: &mut Vec<Node>,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<MixerFollow, String> {
    let write = ResidualWrite::one([block_in, post_mixer], (update, scale), [write_logit, retention_logit], deps);
    if matches!(blk_plan.ffn, FfnWeightsPlan::None) {
        *deferred = Some(write);
        return Ok(MixerFollow::default());
    }
    // (the part after it, the format it reads and whether it is the dense block)
    let part = match (&blk_plan.ffn_slice, &blk_plan.ffn) {
        (Some(fsl), FfnWeightsPlan::Dense(dp)) => {
            let w = dp.bind(fsl.bind(arena_base)?)?;
            Some((dense_cfgs[&blk_plan.block_idx].dense_precision, w.ffn_read_logit, w.ffn_norm_w, true))
        }
        _ if embed_v2 => moe_cfgs.get(&blk_plan.block_idx).map(|c| {
            let (w, _) = &v2_weights[&blk_plan.block_idx];
            (c.shared_precision, w.ffn_read_logit, w.ffn_norm_w, false)
        }),
        _ => None,
    };
    let mut follow = MixerFollow::default();
    let Some((precision, logit, norm_w, dense)) = part else {
        follow.tails = vec![write.emit(launcher, on_pinned, shape, None, nodes)?];
        return Ok(follow);
    };
    let next = NextRead::of_part(precision, [logit, norm_w], shape, sc)?;
    let nid = write.emit(launcher, on_pinned, shape, Some(next), nodes)?;
    follow.tails = vec![nid];
    if dense {
        follow.dense = next.dense_input(nid);
    } else {
        follow.shared = next.bf16.map(|h| (h, vec![nid]));
        follow.shared_fp8 = next.fp8.map(|[x, scale]| (x, scale, vec![nid]));
    }
    Ok(follow)
}

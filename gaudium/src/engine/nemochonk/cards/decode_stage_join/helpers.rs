use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::decode_cache::{MixerFormats, PinnedLauncher, StageDecodeUnit};
use crate::engine::nemochonk::cards::fp8_linear::{fanout_scratch_bytes, linear_scratch_bytes};
use crate::engine::nemochonk::cards::stage_loader::{
    FfnWeightsPlan, MixerWeightsPlan, StageBlockPlan,
};
use crate::engine::nemochonk::experts::dense::{
    emit_wres_write, DenseFfnConfig, DenseFfnScratchLayout,
};
use crate::engine::nemochonk::experts::direct_kernels::{space_2d, K};
use crate::engine::nemochonk::experts::moe::{MoeBlockConfig, MoeScratchLayout};
use crate::engine::nemochonk::experts::weights::{DensePrecision, MoeWeightSpans, V2Fp8WeightSpans};
use crate::engine::nemochonk::experts::wide::V2ScratchLayout;
use crate::engine::nemochonk::recurrent::{
    GdpGeometry, GdpStep, GDP_DK, GDP_DV, GDP_HOUSEHOLDER,
};
use crate::engine::nemochonk::sparse::{
    indexer_two_stage_batches, DsaAttnDecodeWork, DsaAttnTiledWork, DsaGeometry, DSA_HEAD_DIM,
    DSA_IDX_HEAD_DIM, DSA_STAGE1_CHUNK,
};
use crate::engine::nemochonk::spec::NemoChonkSpec;
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
};
use std::collections::BTreeMap;

/// Weights needed for fusing a block's mixer and optional MoE shortcut reads.
pub(super) struct NextBlockReadWeights {
    pub(super) mix_read_logit: Span,
    pub(super) mix_norm_w: Span,
    /// The formats the mixer reads its normed input in.
    pub(super) mix_formats: MixerFormats,
    pub(super) shortcut: Option<(Span, Span)>,
}

pub(super) fn mixer_read_weights(
    arena_base: Span,
    blk_plan: &StageBlockPlan,
    v2_weights: &BTreeMap<usize, (MoeWeightSpans, V2Fp8WeightSpans)>,
    embed_v2: bool,
) -> Result<NextBlockReadWeights, String> {
    let (mix_read_logit, mix_norm_w, mix_formats) = match &blk_plan.mixer {
        MixerWeightsPlan::Gdp(gp) => {
            let gw = gp.bind(
                arena_base
                    .subspan(blk_plan.mixer_slice.offset, gp.total_bytes)
                    .map_err(|e| e.to_string())?,
            )?;
            (gw.mixer_read_logit, gw.mixer_norm_w, MixerFormats::of(gp.proj_precision == DensePrecision::Fp8, true))
        }
        MixerWeightsPlan::SparseMqa(sp) => {
            let sw = sp.bind(
                arena_base
                    .subspan(blk_plan.mixer_slice.offset, sp.total_bytes)
                    .map_err(|e| e.to_string())?,
            )?;
            let rd = sw
                .mixer_read_logit
                .ok_or("trunk Sparse MQA missing mixer_read_logit")?;
            (rd, sw.mixer_norm_w, MixerFormats::of(sp.proj_precision == DensePrecision::Fp8, sp.indexer.is_some()))
        }
    };
    let shortcut = if embed_v2 {
        v2_weights
            .get(&blk_plan.block_idx)
            .map(|(mw, _)| (mw.shortcut_read_logit, mw.shortcut_norm_w))
    } else {
        None
    };
    Ok(NextBlockReadWeights {
        mix_read_logit,
        mix_norm_w,
        mix_formats,
        shortcut,
    })
}

/// Nodes and scratch bytes the FP8 products of a mixer add to its BF16 ones. The launch that reads
/// the input also converts it, and the write after it scales its last product: neither is a node.
pub(super) fn fp8_mixer_cost(
    blk_plan: &StageBlockPlan,
    gdp_geom: GdpGeometry,
    dsa_geom: DsaGeometry,
    d: u32,
    rows: u32,
) -> (usize, u64) {
    match &blk_plan.mixer {
        MixerWeightsPlan::Gdp(gp) if gp.proj_precision == DensePrecision::Fp8 => {
            let out_dim = gdp_geom.heads * GDP_DV;
            let fanout = fanout_scratch_bytes(rows, d, &[gdp_geom.conv_channels, out_dim]);
            (2, fanout + linear_scratch_bytes(rows, out_dim, d))
        }
        MixerWeightsPlan::SparseMqa(sp) if sp.proj_precision == DensePrecision::Fp8 => {
            let q_dim = dsa_geom.q_heads * DSA_HEAD_DIM;
            let fanout = fanout_scratch_bytes(rows, d, &[q_dim, DSA_HEAD_DIM, DSA_HEAD_DIM]);
            (2, fanout + linear_scratch_bytes(rows, q_dim, d))
        }
        _ => (0, 0),
    }
}

/// Nodes and scratch bytes of one index scan of `rows` rows over `ctx_bucket` keys.
pub(super) fn estimate_scan_cost(dsa_geom: DsaGeometry, ctx_bucket: u32, rows: u32) -> (usize, u64) {
    let d = u64::from(dsa_geom.dim);
    let r = u64::from(rows);
    let h_idx = u64::from(dsa_geom.idx_heads);
    let topk = u64::from(dsa_geom.topk);
    let raw_bf16 = dsa_geom.decode_raw_bf16(ctx_bucket);
    let raw_el = if raw_bf16 { 2u64 } else { 4u64 };
    if dsa_geom.decode_idx_fastpath {
        let use_two_stage = dsa_geom.uses_two_stage_scan(ctx_bucket, rows, raw_bf16);
        let (scan_keys, raw_banks, cand_bm_bytes, n_scan_nodes) = if !use_two_stage {
            let bm = u64::from(ctx_bucket.div_ceil(8192)) * 1_024 * r;
            (u64::from(ctx_bucket), 1u64, bm, 12usize)
        } else {
            let n_chunks = ctx_bucket.div_ceil(DSA_STAGE1_CHUNK);
            let batch = dsa_geom.step_chunks_batch(rows, n_chunks);
            let n_batches = indexer_two_stage_batches(ctx_bucket, batch);
            let banks = if n_batches >= 2 { 2u64 } else { 1u64 };
            let cand = u64::from(n_chunks) * topk * r * 8;
            let bm1 = u64::from(batch) * r * 4_096;
            let bm2 = u64::from((n_chunks * dsa_geom.topk).div_ceil(8192)) * 1_024 * r;
            let iters = n_batches as usize + 1;
            (u64::from(batch * DSA_STAGE1_CHUNK), banks, cand + bm1 + bm2, 8 + iters * 5)
        };
        (
            n_scan_nodes,
            d * r * 2
                + h_idx * u64::from(DSA_IDX_HEAD_DIM) * r * 4
                + scan_keys * (raw_banks * h_idx * raw_el + 4) * r
                + cand_bm_bytes
                + (4 << 20),
        )
    } else {
        let use_two_stage = DsaGeometry::scan_needs_merge(ctx_bucket, rows);
        let (scan_keys, n_scan_nodes) = if !use_two_stage {
            (u64::from(ctx_bucket), 12usize)
        } else {
            let n_chunks = ctx_bucket.div_ceil(DSA_STAGE1_CHUNK);
            let batch = dsa_geom.step_chunks_batch(rows, n_chunks);
            let iters = n_chunks.div_ceil(batch) as usize + 1;
            (u64::from(batch * DSA_STAGE1_CHUNK), 8 + iters * 5)
        };
        (
            n_scan_nodes,
            d * r * 2
                + h_idx * u64::from(DSA_IDX_HEAD_DIM) * r * 4
                + scan_keys * (h_idx * raw_el + 4) * r
                + (12 << 20),
        )
    }
}

/// Nodes and scratch bytes of the part after a mixer, and whether a V2 block joins the program.
#[allow(clippy::too_many_arguments)]
pub(super) fn estimate_ffn_cost(
    blk_plan: &StageBlockPlan,
    dense_cfgs: &BTreeMap<usize, DenseFfnConfig>,
    moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
    v2_weights: &BTreeMap<usize, (MoeWeightSpans, V2Fp8WeightSpans)>,
    rows: u32,
    wants_sram: bool,
    use_wide_moe: bool,
) -> (usize, u64, bool) {
    match &blk_plan.ffn {
        FfnWeightsPlan::None => (0, 0, false),
        FfnWeightsPlan::Dense(_) => {
            let b = dense_cfgs
                .get(&blk_plan.block_idx)
                .and_then(|c| DenseFfnScratchLayout::plan(c, rows).ok())
                .map_or(8 << 20, |l| l.total_bytes + (1 << 20));
            (8, b, false)
        }
        FfnWeightsPlan::ShortcutMoe(_) => {
            if let Some((_, v2s)) = v2_weights.get(&blk_plan.block_idx) {
                if let Some(cfg) = moe_cfgs.get(&blk_plan.block_idx) {
                    if let Ok(v2_sc) =
                        V2ScratchLayout::plan(cfg, rows, wants_sram, v2s.d_exp_live)
                    {
                        if v2_sc.plan.n_chunks() == 1 {
                            let lat_n = if cfg.latent_precision == DensePrecision::Fp8 { 4 } else { 0 };
                            let est_n = 22
                                + lat_n
                                + 2 * (v2_sc.plan.n_waves as usize)
                                    * (1 + v2_sc.plan.w_exp as usize);
                            (est_n, v2_sc.total_bytes + (256 << 10), true)
                        } else {
                            (0, 0, false)
                        }
                    } else {
                        (0, 0, false)
                    }
                } else {
                    (0, 0, false)
                }
            } else if use_wide_moe {
                (0, 0, false)
            } else {
                let (lat_n, b) = moe_cfgs
                    .get(&blk_plan.block_idx)
                    .map_or((0, 16 << 20), |c| {
                        let ln = if c.latent_precision == DensePrecision::Fp8 { 4 } else { 0 };
                        let bytes = MoeScratchLayout::plan(c, rows)
                            .map_or(16 << 20, |l| l.total_bytes + (1 << 20));
                        (ln, bytes)
                    });
                (16 + lat_n, b, false)
            }
        }
    }
}

/// Estimates nodes and scratch bytes for one logical block so the stage planner only splits into
/// a second `PreparedDag` when `MAX_JOINED_STAGE_NODES` or `arena.scratch` actually fills.
#[allow(clippy::too_many_arguments)]
pub(super) fn estimate_block_cost(
    spec: &NemoChonkSpec,
    blk_plan: &StageBlockPlan,
    gdp_geom: GdpGeometry,
    dsa_geom: DsaGeometry,
    dense_cfgs: &BTreeMap<usize, DenseFfnConfig>,
    moe_cfgs: &BTreeMap<usize, MoeBlockConfig>,
    v2_weights: &BTreeMap<usize, (MoeWeightSpans, V2Fp8WeightSpans)>,
    sub_rows: u32,
    n_gdp_sub: usize,
    ctx_bucket: u32,
    wants_sram: bool,
    use_wide_moe: bool,
) -> (usize, u64, bool) {
    let d = u64::from(spec.dim as u32);
    let r = u64::from(sub_rows);
    let (m_nodes, m_bytes) = match &blk_plan.mixer {
        MixerWeightsPlan::Gdp(gp) => {
            let h = u64::from(gdp_geom.heads);
            let conv_dim = u64::from(gdp_geom.conv_channels);
            let out_dim = h * u64::from(GDP_DV);
            let (fp8_nodes, fp8_bytes) = fp8_mixer_cost(blk_plan, gdp_geom, dsa_geom, d as u32, sub_rows);
            let bytes = (d * r * 2) * 2
                + conv_dim * r * 2
                + out_dim * r * 4
                + u64::from(gp.decay_pad_rows + gp.beta_pad_rows) * r * 2
                + 64 * r * 4 * (1 + u64::from(GDP_HOUSEHOLDER))
                + u64::from(GDP_DK) * h * r * 4 * (1 + u64::from(GDP_HOUSEHOLDER))
                + u64::from(GDP_DV) * h * r * 4 * (1 + u64::from(GDP_HOUSEHOLDER))
                + fp8_bytes
                + (256 << 10);
            (10 + 2 * n_gdp_sub + fp8_nodes, bytes)
        }
        MixerWeightsPlan::SparseMqa(sp) => {
            let h_q = u64::from(dsa_geom.q_heads);
            let topk = u64::from(dsa_geom.topk);
            let (idx_nodes, idx_bytes) = if sp.indexer.is_some() {
                estimate_scan_cost(dsa_geom, ctx_bucket, sub_rows)
            } else {
                (0, 0)
            };
            let attn_bytes = if sub_rows > 16 {
                (d * r * 2) * 2
                    + h_q * u64::from(DSA_HEAD_DIM) * r * 6
                    + DsaAttnTiledWork::bytes_needed(dsa_geom, 32.min(sub_rows), sub_rows)
                    + (1 << 20)
            } else {
                (d * r * 2) * 2
                    + h_q * u64::from(DSA_HEAD_DIM) * r * 6
                    + DsaAttnDecodeWork::bytes_needed(dsa_geom, sub_rows)
                    + (1 << 20)
            };
            let (fp8_nodes, fp8_bytes) = fp8_mixer_cost(blk_plan, gdp_geom, dsa_geom, d as u32, sub_rows);
            let attn_nodes = 12 + 2 * (sub_rows as usize) + fp8_nodes;
            (idx_nodes + attn_nodes, idx_bytes + attn_bytes + fp8_bytes)
        }
    };

    let (f_nodes, f_bytes, embed_v2) =
        estimate_ffn_cost(blk_plan, dense_cfgs, moe_cfgs, v2_weights, sub_rows, wants_sram, use_wide_moe);
    (m_nodes + f_nodes + 4, m_bytes + f_bytes + (512 << 10), embed_v2)
}

pub(super) fn push_gdp_step(
    launcher: &dyn PinnedLauncher,
    step: &GdpStep,
    after: Vec<usize>,
    nodes: &mut Vec<Node>,
    on_pinned: &mut impl FnMut(&Pinned) -> Result<(), String>,
) -> Result<Vec<usize>, String> {
    let op = match step {
        GdpStep::Product(op) => op.clone(),
        GdpStep::Kernel(pin, tensors, scalars) => {
            on_pinned(pin)?;
            Operation::Tpc(launcher.launch_pinned(pin, tensors, scalars)?)
        }
    };
    let idx = nodes.len();
    nodes.push(Node { op, after });
    Ok(vec![idx])
}

pub(super) enum WritingPart<'a> {
    Group(usize, &'a [Span]),
    Head(usize),
}

impl WritingPart<'_> {
    // TODO(rusty-bends-overhaul): each program consumes its bound nodes once, with exactly the scratch spans discovered by the probe.
    pub(super) fn take(
        self,
        units: &mut [StageDecodeUnit],
        heads: &mut [Vec<Node>],
    ) -> Result<Vec<Node>, String> {
        let nodes = match self {
            Self::Group(i, reuse) => match units.get_mut(i) {
                Some(StageDecodeUnit::Plain(group)) if group.reuse == reuse => &mut group.nodes,
                _ => return Err(format!("writing group {i} changed after probing")),
            },
            Self::Head(i) => heads.get_mut(i).ok_or_else(|| format!("missing head chunk {i}"))?,
        };
        if nodes.is_empty() {
            return Err("empty or already consumed writing program".into());
        }
        Ok(std::mem::take(nodes))
    }
}

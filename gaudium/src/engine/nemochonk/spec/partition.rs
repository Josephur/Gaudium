//! Opt-in Full-FP8 decode-balanced stage partitioning (`GAUDIUM_NEMO_STAGE_BALANCE`).
//!
//! Computes exact per-block, target-head, and MTP-drafter HBM weight-read bytes under Full-FP8
//! execution (`experts=fp8-v2`, `dense+shared=fp8`, `mixers=fp8`, `router=bf16`, `latent=fp8`,
//! `target-head=bf16`, `drafter-layers=bf16`) purely from [`NemoChonkSpec`] geometry with zero
//! hardcoded model dimensions (`AGENTS.md §3b`).
//!
//! Under `GAUDIUM_NEMO_STAGE_BALANCE=fullfp8`, [`crate::engine::nemochonk::cards::placement`]
//! feeds these byte costs into the minimax stage-cut DP (`multi_card::placement::plan_placement`),
//! shifting trunk blocks off the final stage so total stage weight + target-head + drafter decode
//! reads balance across all cards while strictly preserving HBM and command-pool headroom.

use super::block::{BlockSpec, FfnSpec, MixerSpec};
use super::config::MoeConfig;
use super::tensor::LinearWeightSpec;
use super::{cadd, cmul, NemoChonkSpec, SpecError};

/// Alignment applied to small padded BF16 projections (`w_decay_pad`, `w_beta_pad`,
/// `weights_proj_pad`) when staged on Gaudi 2 MME/TPC engines.
const PADDED_PROJECTION_ROW_ALIGN: u64 = 128;

/// Exact Full-FP8 weight bytes read from HBM during one writing step of a single trunk block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockFullFp8Reads {
    /// Mixer projections (`wqkv/wo_gate/wo` FP8 + `w_decay_pad/w_beta_pad` BF16 for GDP;
    /// `wq/wk/wv/wo` FP8 + BF16 indexer projections for Sparse MQA).
    pub mixers: u64,
    /// Dense FFN or MoE shared-expert projections (`w1/w2` FP8 + BF16 row scales).
    pub dense_and_shared: u64,
    /// MoE router (`gate` BF16) + latent `down_proj`/`up_proj` (FP8 + BF16 row scales).
    pub router_and_latent: u64,
    /// Routed expert bytes read for one single token row (`top_k * bytes_per_expert`).
    pub routed_per_row: u64,
}

impl BlockFullFp8Reads {
    /// Fixed weight bytes read once per step regardless of batch/verify row count.
    pub const fn fixed_bytes(&self) -> u64 {
        self.mixers + self.dense_and_shared + self.router_and_latent
    }

    /// Total decode weight bytes for a step with effective unique-expert multiplier `routed_factor`.
    pub fn step_bytes(&self, routed_factor: f64) -> Result<u64, SpecError> {
        let routed = ((self.routed_per_row as f64) * routed_factor).round() as u64;
        cadd(self.fixed_bytes(), routed, "fullfp8 block step bytes")
    }
}

/// Exact weight bytes read by the built-in MTP drafter on the final stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DrafterStepReads {
    /// Drafter fixed BF16 layer weights read per draft depth (`mtp.linear` + attention + router +
    /// latent + shared expert).
    pub layers: u64,
    /// Drafter routed experts read per draft depth (1 token row per depth).
    pub routed_per_depth: u64,
    /// Drafter head weights read per draft depth in the resolved draft-head format.
    pub head_per_depth: u64,
    /// Speculative draft chain depth (`mtp.depth`, e.g. `3`).
    pub depth: u64,
}

impl DrafterStepReads {
    /// Total bytes read during one draft depth.
    pub fn per_depth_bytes(&self) -> Result<u64, SpecError> {
        let lr = cadd(self.layers, self.routed_per_depth, "drafter layers + routed")?;
        cadd(lr, self.head_per_depth, "drafter per-depth bytes")
    }

    /// Total bytes read across a full `depth`-step draft chain.
    pub fn cycle_bytes(&self) -> Result<u64, SpecError> {
        cmul(self.per_depth_bytes()?, self.depth, "drafter cycle bytes")
    }
}

/// Aggregated Full-FP8 decode-read breakdown for one placed stage `[block_start, block_end)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageFullFp8Summary {
    pub mixers: u64,
    pub dense_and_shared: u64,
    pub router_and_latent: u64,
    pub target_head: u64,
    pub routed_per_row: u64,
    pub drafter_layers: u64,
    pub drafter_cycle: u64,
}

impl StageFullFp8Summary {
    /// Fixed weight bytes read once per verify step (`mixers + dense_and_shared + router_and_latent + target_head`).
    pub const fn fixed_bytes(&self) -> u64 {
        self.mixers + self.dense_and_shared + self.router_and_latent + self.target_head
    }

    /// Total verify + draft cycle weight reads with effective unique-expert multiplier `routed_factor`.
    pub fn total_cycle_bytes(&self, routed_factor: f64) -> Result<u64, SpecError> {
        let routed = ((self.routed_per_row as f64) * routed_factor).round() as u64;
        let verify = cadd(self.fixed_bytes(), routed, "stage verify bytes")?;
        cadd(verify, self.drafter_cycle, "stage verify + draft bytes")
    }
}

/// FP8 row-scaled linear matrix bytes: `out * in` FP8 codes + `out * 2` BF16 row scales.
fn fp8_linear_bytes(w: &LinearWeightSpec) -> Result<u64, SpecError> {
    let codes = cmul(w.out_features, w.in_features, "fp8 linear codes")?;
    let scales = cmul(w.out_features, 2, "fp8 linear scales")?;
    cadd(codes, scales, "fp8 linear bytes")
}

/// Plain BF16 linear matrix bytes: `out * in * 2`.
fn bf16_linear_bytes(w: &LinearWeightSpec) -> Result<u64, SpecError> {
    let elems = cmul(w.out_features, w.in_features, "bf16 linear elems")?;
    cmul(elems, 2, "bf16 linear bytes")
}

/// Padded BF16 linear matrix bytes: `ceil(out / align) * align * in * 2`.
fn bf16_padded_linear_bytes(w: &LinearWeightSpec, align: u64) -> Result<u64, SpecError> {
    let padded = w
        .out_features
        .checked_next_multiple_of(align)
        .ok_or_else(|| SpecError(format!("row align overflow for {}", w.weight.name)))?;
    let elems = cmul(padded, w.in_features, "bf16 padded linear elems")?;
    cmul(elems, 2, "bf16 padded linear bytes")
}

/// Exact Full-FP8 weight bytes read by one trunk decoder block during a writing step.
// TODO(rusty-bends-overhaul): every byte count is overflow-checked against NemoChonkSpec tensor
// dimensions and matches Full-FP8 resident projection layouts (`mixers=fp8`, `dense+shared=fp8`,
// `router=bf16`, `latent=fp8`, `indexer=bf16`).
pub fn fullfp8_block_decode_reads(
    spec: &NemoChonkSpec,
    blk: &BlockSpec,
) -> Result<BlockFullFp8Reads, SpecError> {
    let mixers = match &blk.mixer {
        MixerSpec::Gdp(g) => {
            let mut t = 0u64;
            for w in [&g.wq, &g.wk, &g.wv, &g.wo_gate, &g.wo] {
                t = cadd(t, fp8_linear_bytes(w)?, "fullfp8 gdp fp8 mixer")?;
            }
            t = cadd(
                t,
                bf16_padded_linear_bytes(&g.w_decay, PADDED_PROJECTION_ROW_ALIGN)?,
                "fullfp8 gdp w_decay_pad",
            )?;
            cadd(
                t,
                bf16_padded_linear_bytes(&g.w_beta, PADDED_PROJECTION_ROW_ALIGN)?,
                "fullfp8 gdp w_beta_pad",
            )?
        }
        MixerSpec::SparseMqa(a) => {
            let mut t = 0u64;
            for w in [&a.wq, &a.wk, &a.wv, &a.wo] {
                t = cadd(t, fp8_linear_bytes(w)?, "fullfp8 sparse mqa fp8 mixer")?;
            }
            if let Some(idx) = &a.indexer {
                t = cadd(t, bf16_linear_bytes(&idx.wq_b)?, "fullfp8 indexer wq_b")?;
                t = cadd(t, bf16_linear_bytes(&idx.wk)?, "fullfp8 indexer wk")?;
                t = cadd(
                    t,
                    bf16_padded_linear_bytes(&idx.weights_proj, PADDED_PROJECTION_ROW_ALIGN)?,
                    "fullfp8 indexer weights_proj_pad",
                )?;
            }
            t
        }
    };

    let (dense_and_shared, router_and_latent, routed_per_row) = match &blk.ffn {
        None => (0, 0, 0),
        Some(FfnSpec::Dense(d)) => {
            let dense = cadd(
                fp8_linear_bytes(&d.w1)?,
                fp8_linear_bytes(&d.w2)?,
                "fullfp8 dense ffn",
            )?;
            (dense, 0, 0)
        }
        Some(FfnSpec::ShortcutMoe(m)) => {
            let shared = cadd(
                fp8_linear_bytes(&m.shared_w1)?,
                fp8_linear_bytes(&m.shared_w2)?,
                "fullfp8 shared expert",
            )?;
            let latent = cadd(
                fp8_linear_bytes(&m.routed_expert_down_proj)?,
                fp8_linear_bytes(&m.routed_expert_up_proj)?,
                "fullfp8 latent proj",
            )?;
            let frame = cadd(
                bf16_linear_bytes(&m.gate)?,
                latent,
                "fullfp8 router + latent",
            )?;
            let routed = cmul(
                spec.moe.num_experts_per_tok,
                m.experts.bytes_per_expert()?,
                "fullfp8 routed per row",
            )?;
            (shared, frame, routed)
        }
    };

    Ok(BlockFullFp8Reads {
        mixers,
        dense_and_shared,
        router_and_latent,
        routed_per_row,
    })
}

/// Expected number of unique routed-expert-equivalents (`routed_per_row` multiples) activated by
/// `verify_rows` token rows under uniform routing over `moe.num_experts` with `num_experts_per_tok`.
// TODO(rusty-bends-overhaul): returned factor is finite and strictly within [1.0, max(1, verify_rows)].
pub fn expected_unique_routed_factor(moe: &MoeConfig, verify_rows: u32) -> f64 {
    let rows = verify_rows.max(1);
    if rows == 1 || moe.num_experts == 0 || moe.num_experts_per_tok == 0 {
        return 1.0;
    }
    let e = moe.num_experts as f64;
    let k = (moe.num_experts_per_tok as f64).min(e);
    let p_miss = (1.0 - k / e).clamp(0.0, 1.0);
    let expected_unique = e * (1.0 - p_miss.powi(rows as i32));
    (expected_unique / k).clamp(1.0, rows as f64)
}

/// Exact BF16 target LM-head weight bytes read on the final stage per writing step.
pub fn fullfp8_target_head_bytes(spec: &NemoChonkSpec) -> Result<u64, SpecError> {
    spec.output.bytes()
}

/// Exact drafter layer + routed + draft-head reads per depth and full draft cycle. With
/// `fp8_layers` the input projection, the attention, the latent projections and the shared expert
/// are read in FP8.
pub fn fullfp8_drafter_step_reads(
    spec: &NemoChonkSpec,
    fp8_layers: bool,
    draft_head_read_bytes: u64,
) -> Result<Option<DrafterStepReads>, SpecError> {
    let (Some(mtp_cfg), Some(mtp_w)) = (&spec.mtp, &spec.mtp_weights) else {
        return Ok(None);
    };
    let product = if fp8_layers { fp8_linear_bytes } else { bf16_linear_bytes };
    let mut layers = product(&mtp_w.linear)?;
    let mut routed_per_depth = 0u64;
    for l in &mtp_w.layers {
        for w in [
            &l.attention.wq,
            &l.attention.wk,
            &l.attention.wv,
            &l.attention.wo,
        ] {
            layers = cadd(layers, product(w)?, "drafter attn linear")?;
        }
        if let Some(idx) = &l.attention.indexer {
            layers = cadd(layers, bf16_linear_bytes(&idx.wq_b)?, "drafter idx wq_b")?;
            layers = cadd(layers, bf16_linear_bytes(&idx.wk)?, "drafter idx wk")?;
            layers = cadd(
                layers,
                bf16_padded_linear_bytes(&idx.weights_proj, PADDED_PROJECTION_ROW_ALIGN)?,
                "drafter idx weights_proj_pad",
            )?;
        }
        for w in [
            &l.moe.routed_expert_down_proj,
            &l.moe.routed_expert_up_proj,
            &l.moe.shared_w1,
            &l.moe.shared_w2,
        ] {
            layers = cadd(layers, product(w)?, "drafter moe dense")?;
        }
        layers = cadd(layers, bf16_linear_bytes(&l.moe.gate)?, "drafter router")?;
        let layer_routed = cmul(
            spec.moe.num_experts_per_tok,
            l.moe.experts.bytes_per_expert()?,
            "drafter routed per depth",
        )?;
        routed_per_depth = cadd(routed_per_depth, layer_routed, "drafter routed sum")?;
    }
    Ok(Some(DrafterStepReads {
        layers,
        routed_per_depth,
        head_per_depth: draft_head_read_bytes,
        depth: mtp_cfg.depth.max(1),
    }))
}

/// Summarizes exact Full-FP8 decode weight reads across `[block_start, block_end)` plus optional
/// final target head and MTP drafter reads.
pub fn fullfp8_stage_summary(
    spec: &NemoChonkSpec,
    block_start: usize,
    block_end: usize,
    has_final_head: bool,
    has_drafter: bool,
    draft_head_read_bytes: u64,
) -> Result<StageFullFp8Summary, SpecError> {
    if block_start > block_end || block_end > spec.blocks.len() {
        return Err(SpecError(format!(
            "invalid stage block range {block_start}..{block_end} for {} blocks",
            spec.blocks.len()
        )));
    }
    let mut s = StageFullFp8Summary::default();
    for blk in &spec.blocks[block_start..block_end] {
        let r = fullfp8_block_decode_reads(spec, blk)?;
        s.mixers = cadd(s.mixers, r.mixers, "stage mixers")?;
        s.dense_and_shared = cadd(s.dense_and_shared, r.dense_and_shared, "stage dense+shared")?;
        s.router_and_latent = cadd(
            s.router_and_latent,
            r.router_and_latent,
            "stage router+latent",
        )?;
        s.routed_per_row = cadd(s.routed_per_row, r.routed_per_row, "stage routed")?;
    }
    if has_final_head {
        s.target_head = fullfp8_target_head_bytes(spec)?;
    }
    if has_drafter {
        if let Some(d) = fullfp8_drafter_step_reads(spec, false, draft_head_read_bytes)? {
            s.drafter_layers = d.layers;
            s.drafter_cycle = d.cycle_bytes()?;
        }
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::nemochonk::spec::tests::flash_spec_for_tests;

    const GIB: f64 = (1u64 << 30) as f64;

    #[test]
    fn fullfp8_stage_reads_match_measured_flash_4hpu_profile_to_001_gib() {
        let spec = flash_spec_for_tests();
        // Measured live 4-card Flash-422B Full-FP8 breakdown at baseline cut (0, 14, 27, 40, 52):
        //   s0=3.600 GiB (mixers 2.257, dense+shared 1.150, router+latent 0.193, routed/row 0.981)
        //   s1=2.950 GiB (mixers 2.079, dense+shared 0.677, router+latent 0.193, routed/row 0.981)
        //   s2=3.047 GiB (mixers 2.079, dense+shared 0.752, router+latent 0.215, routed/row 1.089)
        //   s3=5.899 GiB (mixers 1.902, dense+shared 1.075, router+latent 0.172, head 2.750, routed/row 0.872)
        //      + 0.497 GiB drafter layers
        let expected = [
            (0usize, 14usize, false, 3.600, 2.257, 1.150, 0.193, 0.000, 0.981),
            (14, 27, false, 2.950, 2.079, 0.677, 0.193, 0.000, 0.981),
            (27, 40, false, 3.047, 2.079, 0.752, 0.215, 0.000, 1.089),
            (40, 52, true, 5.899, 1.902, 1.075, 0.172, 2.750, 0.872),
        ];
        for (rank, &(a, b, last, tot, mix, ds, rl, head, rt)) in expected.iter().enumerate() {
            let s = fullfp8_stage_summary(&spec, a, b, last, last, 0).unwrap();
            let check = |name: &str, got_b: u64, want_gib: f64| {
                let got = got_b as f64 / GIB;
                assert!(
                    (got - want_gib).abs() < 0.002,
                    "stage {rank} {name}: got {got:.4} GiB, want {want_gib:.3} GiB"
                );
            };
            check("fixed", s.fixed_bytes(), tot);
            check("mixers", s.mixers, mix);
            check("dense+shared", s.dense_and_shared, ds);
            check("router+latent", s.router_and_latent, rl);
            check("target_head", s.target_head, head);
            check("routed_per_row", s.routed_per_row, rt);
            if last {
                check("drafter_layers", s.drafter_layers, 0.497);
            }
        }
        let f1 = expected_unique_routed_factor(&spec.moe, 1);
        let f4 = expected_unique_routed_factor(&spec.moe, 4);
        assert_eq!(f1, 1.0);
        assert!((f4 - 3.884).abs() < 0.01, "expected ~3.884, got {f4}");
    }
}

//! Geometry of an expert block and the scratch memory of a tile of rows.

use super::MAX_MOE_CHUNK_ROWS;
use crate::engine::nemochonk::block::BlockKind;
use crate::engine::nemochonk::experts::weights::{
    DensePrecision, LayoutCursor, MoeWeightsPlan, SpanSlice,
};
use crate::engine::nemochonk::spec::{BlockSpec, NemoChonkSpec, RouterBiasSpace};

/// Static geometry and numerical parameters of one Shortcut Latent MoE block, derived strictly
/// from [`NemoChonkSpec`].
#[derive(Clone, Debug, PartialEq)]
pub struct MoeBlockConfig {
    pub block_idx: usize,
    pub block_kind: BlockKind,
    pub dim: u32,
    pub num_streams: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub latent_dim: u32,
    pub expert_hidden_dim: u32,
    pub shared_hidden_dim: u32,
    pub shared_precision: DensePrecision,
    pub latent_precision: DensePrecision,
    pub routed_scale: f32,
    pub clamp_scale: f32,
    pub norm_eps: f32,
    pub max_forget: f32,
    pub bias_space: RouterBiasSpace,
    pub weights_plan: MoeWeightsPlan,
}

impl MoeBlockConfig {
    pub fn from_block(spec: &NemoChonkSpec, block: &BlockSpec) -> Result<Self, String> {
        Self::from_block_with_precisions(spec, block, DensePrecision::Bf16, DensePrecision::Bf16)
    }

    pub fn from_block_with_precision(
        spec: &NemoChonkSpec,
        block: &BlockSpec,
        shared_precision: DensePrecision,
    ) -> Result<Self, String> {
        Self::from_block_with_precisions(spec, block, shared_precision, DensePrecision::Bf16)
    }

    pub fn from_block_with_precisions(
        spec: &NemoChonkSpec,
        block: &BlockSpec,
        shared_precision: DensePrecision,
        latent_precision: DensePrecision,
    ) -> Result<Self, String> {
        let weights_plan = MoeWeightsPlan::from_block_with_precisions(
            spec,
            block,
            shared_precision,
            latent_precision,
        )?;
        Ok(Self {
            block_idx: block.block_idx,
            block_kind: block.kind,
            dim: weights_plan.dim,
            num_streams: weights_plan.num_streams,
            num_experts: weights_plan.num_experts,
            top_k: weights_plan.top_k,
            latent_dim: weights_plan.latent_dim,
            expert_hidden_dim: weights_plan.expert_hidden_dim,
            shared_hidden_dim: weights_plan.shared_hidden_dim,
            shared_precision,
            latent_precision,
            routed_scale: spec.moe.routed_scale as f32,
            clamp_scale: spec.squared_relu_tanh_clamp_scale as f32,
            norm_eps: spec.norm_eps as f32,
            max_forget: spec.wide_residual.max_forget as f32,
            bias_space: spec.moe.router_bias_space,
            weights_plan,
        })
    }

    pub const fn router_flags(&self) -> u32 {
        match self.bias_space {
            RouterBiasSpace::Score => 0,
            RouterBiasSpace::Logit => 1,
        }
    }
}

/// Exact transient HBM scratch layout for one MoE execution of `rows` token rows (`rows <= MAX_MOE_CHUNK_ROWS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeScratchLayout {
    pub rows: u32,
    pub shared_precision: DensePrecision,
    pub latent_precision: DensePrecision,
    pub h_shortcut: SpanSlice,
    pub logits: SpanSlice,
    pub ids: SpanSlice,
    pub rw: SpanSlice,
    pub plan: SpanSlice,
    pub down_fp8: Option<SpanSlice>,
    pub down_sx: Option<SpanSlice>,
    pub down_raw: Option<SpanSlice>,
    pub z_lat: SpanSlice,
    pub act: SpanSlice,
    pub y_exp: SpanSlice,
    pub y_lat: SpanSlice,
    pub y_lat_norm: SpanSlice,
    pub up_fp8: Option<SpanSlice>,
    pub up_sx: Option<SpanSlice>,
    pub up_raw: Option<SpanSlice>,
    pub u_routed: SpanSlice,
    pub h_shared: SpanSlice,
    pub sh_sx: Option<SpanSlice>,
    pub sh_h: SpanSlice,
    pub sh_a: SpanSlice,
    pub sh_sa: Option<SpanSlice>,
    pub u_shared: SpanSlice,
    pub total_bytes: u64,
}

impl MoeScratchLayout {
    /// Computes exact cache-line-aligned scratch offsets for `rows` tokens.
    // TODO(rusty-bends-overhaul): every scratch slice is pairwise disjoint, 128-byte aligned,
    // sized identically to the tensor views bound in `emit_shortcut_moe`, and fits in `total_bytes`.
    pub fn plan(cfg: &MoeBlockConfig, rows: u32) -> Result<Self, String> {
        if rows == 0 {
            return Err("MoeScratchLayout requires rows > 0".into());
        }
        let r = u64::from(rows.min(MAX_MOE_CHUNK_ROWS));
        let d = u64::from(cfg.dim);
        let e = u64::from(cfg.num_experts);
        let k = u64::from(cfg.top_k);
        let d_lat = u64::from(cfg.latent_dim);
        let d_exp = u64::from(cfg.expert_hidden_dim);
        let d_sh = u64::from(cfg.shared_hidden_dim);
        let kt = k.checked_mul(r).ok_or("K*T overflow")?;

        let mut cur = LayoutCursor::new();
        let mut take = |bytes: u64| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };

        let h_shortcut = take(d * r * 2)?;
        let logits = take(e * r * 4)?;
        let ids = take(kt * 4)?;
        let rw = take(kt * 4)?;
        let plan = take((1 + 5 * kt) * 4)?;
        let (down_fp8, down_sx, down_raw) = match cfg.latent_precision {
            DensePrecision::Bf16 => (None, None, None),
            DensePrecision::Fp8 => (
                Some(take(d * r)?),
                Some(take(64 * r * 4)?),
                Some(take(d_lat * r * 2)?),
            ),
        };
        let z_lat = take(d_lat * r * 2)?;
        let act = take(d_exp * kt * 2)?;
        let y_exp = take(d_lat * kt * 4)?;
        let y_lat = take(d_lat * r * 2)?;
        let y_lat_norm = take(d_lat * r * 2)?;
        let (up_fp8, up_sx, up_raw) = match cfg.latent_precision {
            DensePrecision::Bf16 => (None, None, None),
            DensePrecision::Fp8 => (
                Some(take(d_lat * r)?),
                Some(take(64 * r * 4)?),
                Some(take(d * r * 2)?),
            ),
        };
        let u_routed = take(d * r * 2)?;
        let (h_shared, sh_sx, sh_h, sh_a, sh_sa, u_shared) = match cfg.shared_precision {
            DensePrecision::Bf16 => (
                take(d * r * 2)?,
                None,
                take(d_sh * r * 2)?,
                take(d_sh * r * 2)?,
                None,
                take(d * r * 2)?,
            ),
            DensePrecision::Fp8 => (
                take(d * r)?,
                Some(take(64 * r * 4)?),
                take(d_sh * r * 2)?,
                take(d_sh * r)?,
                Some(take(64 * r * 4)?),
                take(d * r * 2)?,
            ),
        };

        Ok(Self {
            rows: r as u32,
            shared_precision: cfg.shared_precision,
            latent_precision: cfg.latent_precision,
            h_shortcut,
            logits,
            ids,
            rw,
            plan,
            down_fp8,
            down_sx,
            down_raw,
            z_lat,
            act,
            y_exp,
            y_lat,
            y_lat_norm,
            up_fp8,
            up_sx,
            up_raw,
            u_routed,
            h_shared,
            sh_sx,
            sh_h,
            sh_a,
            sh_sa,
            u_shared,
            total_bytes: cur.total_bytes(),
        })
    }
}

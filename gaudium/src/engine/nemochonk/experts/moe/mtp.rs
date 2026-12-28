//! The expert block of the drafter: geometry, scratch memory and nodes.

use super::MAX_MOE_CHUNK_ROWS;
use super::stages::{
    emit_routed_moe_core, emit_shared_bf16_core, emit_shared_fp8_bf16, RoutedCoreParams,
    RoutedCoreScratch, RoutedCoreWeights,
};
use crate::engine::nemochonk::experts::direct_kernels::{space_1d, KernelLauncher, K};
use crate::engine::nemochonk::experts::weights::{
    DensePrecision, LayoutCursor, MtpMoeWeightSpans, MtpMoeWeightsPlan, SpanSlice,
};
use crate::engine::nemochonk::spec::{NemoChonkSpec, RouterBiasSpace};
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::{Node, Operation};

/// Static geometry and numerical parameters of one single-stream MTP MoE layer (`mtp_layers.0`).
#[derive(Clone, Debug, PartialEq)]
pub struct MtpMoeConfig {
    pub layer_idx: usize,
    pub dim: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub latent_dim: u32,
    pub expert_hidden_dim: u32,
    pub shared_hidden_dim: u32,
    pub shortcut_moe: bool,
    pub proj_precision: DensePrecision,
    pub routed_scale: f32,
    pub clamp_scale: f32,
    pub norm_eps: f32,
    pub bias_space: RouterBiasSpace,
    pub weights_plan: MtpMoeWeightsPlan,
}

impl MtpMoeConfig {
    pub fn from_spec(spec: &NemoChonkSpec, layer_idx: usize) -> Result<Self, String> {
        Self::from_spec_with_precision(spec, layer_idx, DensePrecision::Bf16)
    }

    pub fn from_spec_with_precision(
        spec: &NemoChonkSpec,
        layer_idx: usize,
        proj_precision: DensePrecision,
    ) -> Result<Self, String> {
        let weights_plan =
            MtpMoeWeightsPlan::from_spec_with_precision(spec, layer_idx, proj_precision)?;
        Ok(Self {
            layer_idx,
            dim: weights_plan.dim,
            num_experts: weights_plan.num_experts,
            top_k: weights_plan.top_k,
            latent_dim: weights_plan.latent_dim,
            expert_hidden_dim: weights_plan.expert_hidden_dim,
            shared_hidden_dim: weights_plan.shared_hidden_dim,
            shortcut_moe: weights_plan.shortcut_moe,
            proj_precision,
            routed_scale: spec.moe.routed_scale as f32,
            clamp_scale: spec.squared_relu_tanh_clamp_scale as f32,
            norm_eps: spec.norm_eps as f32,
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

/// Exact transient HBM scratch layout for one single-stream MTP MoE execution of `rows` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpMoeScratchLayout {
    pub rows: u32,
    pub proj_precision: DensePrecision,
    pub h_routed: Option<SpanSlice>,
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
    pub sh_fp8: Option<SpanSlice>,
    pub sh_sx: Option<SpanSlice>,
    pub sh_h: SpanSlice,
    pub sh_a: SpanSlice,
    pub sh_sa: Option<SpanSlice>,
    pub sh_raw: Option<SpanSlice>,
    pub u_shared: SpanSlice,
    pub u_sum: SpanSlice,
    pub total_bytes: u64,
}

impl MtpMoeScratchLayout {
    // TODO(rusty-bends-overhaul): every scratch slice is pairwise disjoint, 128-byte aligned,
    // sized identically to the tensor views bound in `emit_mtp_moe`, and fits in `total_bytes`.
    pub fn plan(cfg: &MtpMoeConfig, rows: u32) -> Result<Self, String> {
        if rows == 0 {
            return Err("MtpMoeScratchLayout requires rows > 0".into());
        }
        let r = u64::from(rows.min(MAX_MOE_CHUNK_ROWS));
        let d = u64::from(cfg.dim);
        let e = u64::from(cfg.num_experts);
        let k = u64::from(cfg.top_k);
        let d_lat = u64::from(cfg.latent_dim);
        let d_exp = u64::from(cfg.expert_hidden_dim);
        let d_sh = u64::from(cfg.shared_hidden_dim);
        let kt = k.checked_mul(r).ok_or("MTP K*T overflow")?;

        let mut cur = LayoutCursor::new();
        let mut take = |bytes: u64| -> Result<SpanSlice, String> {
            let (offset, bytes) = cur.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes })
        };
        let h_routed = if cfg.shortcut_moe { Some(take(d * r * 2)?) } else { None };
        let logits = take(e * r * 4)?;
        let ids = take(kt * 4)?;
        let rw = take(kt * 4)?;
        let plan = take((1 + 5 * kt) * 4)?;
        let (down_fp8, down_sx, down_raw) = match cfg.proj_precision {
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
        let (up_fp8, up_sx, up_raw) = match cfg.proj_precision {
            DensePrecision::Bf16 => (None, None, None),
            DensePrecision::Fp8 => (
                Some(take(d_lat * r)?),
                Some(take(64 * r * 4)?),
                Some(take(d * r * 2)?),
            ),
        };
        let u_routed = take(d * r * 2)?;
        let h_shared = take(d * r * 2)?;
        let (sh_fp8, sh_sx, sh_h, sh_a, sh_sa, sh_raw) = match cfg.proj_precision {
            DensePrecision::Bf16 => (
                None,
                None,
                take(d_sh * r * 2)?,
                take(d_sh * r * 2)?,
                None,
                None,
            ),
            DensePrecision::Fp8 => (
                Some(take(d * r)?),
                Some(take(64 * r * 4)?),
                take(d_sh * r * 2)?,
                take(d_sh * r)?,
                Some(take(64 * r * 4)?),
                Some(take(d * r * 2)?),
            ),
        };
        let u_shared = take(d * r * 2)?;
        let u_sum = take(d * r * 2)?;
        Ok(Self {
            rows: r as u32,
            proj_precision: cfg.proj_precision,
            h_routed,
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
            sh_fp8,
            sh_sx,
            sh_h,
            sh_a,
            sh_sa,
            sh_raw,
            u_shared,
            u_sum,
            total_bytes: cur.total_bytes(),
        })
    }
}

/// Emits one single-stream MTP MoE layer (`r_2 = r_1 + u_routed + u_shared`) for BOTH Nano
/// (`shortcut_moe = true`, routed reads `RMSNorm(r_0; shortcut_moe_pre_norm)`) and Flash
/// (`shortcut_moe = false`, routed and shared both read `RMSNorm(r_1; ffn_norm)`).
///
/// Shares the exact MXFP4 routed core and shared-expert core with trunk MoE blocks.
#[allow(clippy::too_many_arguments)]
pub fn emit_mtp_moe(
    launcher: &dyn KernelLauncher,
    cfg: &MtpMoeConfig,
    w: &MtpMoeWeightSpans,
    r_pre_attn: Span,
    r_post_attn: Span,
    r_out: Span,
    scratch: Span,
    rows: u32,
    pre_attn_deps: &[usize],
    post_attn_deps: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<usize, String> {
    if rows == 0 || rows > MAX_MOE_CHUNK_ROWS {
        return Err(format!("emit_mtp_moe requires rows in 1..={MAX_MOE_CHUNK_ROWS}, got {rows}"));
    }
    if r_post_attn.overlaps(r_out) {
        return Err("emit_mtp_moe requires disjoint r_post_attn and r_out buffers".into());
    }
    let sc = MtpMoeScratchLayout::plan(cfg, rows)?;
    if scratch.bytes() < sc.total_bytes {
        return Err(format!(
            "MTP MoE scratch {} B < required {} B for {rows} rows",
            scratch.bytes(),
            sc.total_bytes
        ));
    }
    let bind = |sl: SpanSlice| sl.bind(scratch);
    let d = cfg.dim;
    let h_shared = bind(sc.h_shared)?;
    let u_routed = bind(sc.u_routed)?;
    let u_shared = bind(sc.u_shared)?;
    let u_sum = bind(sc.u_sum)?;

    // Post-attention RMSNorm (always feeds shared expert; also feeds routed on Flash).
    let l_fn = launcher.launch(
        K::GaRmsNorm,
        &[(r_post_attn, &[d, rows]), (w.ffn_norm_w, &[d]), (h_shared, &[d, rows])],
        &[cfg.norm_eps.to_bits()],
        space_1d(rows)?,
    )?;
    let n_fn = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_fn), after: post_attn_deps.to_vec() });

    let (h_routed, n_rt_in) = if cfg.shortcut_moe {
        let sn_w = w
            .shortcut_norm_w
            .ok_or("MTP shortcut_moe=true requires shortcut_norm_w")?;
        let hr = sc
            .h_routed
            .ok_or("MtpMoeScratchLayout missing h_routed")?
            .bind(scratch)?;
        let l_sn = launcher.launch(
            K::GaRmsNorm,
            &[(r_pre_attn, &[d, rows]), (sn_w, &[d]), (hr, &[d, rows])],
            &[cfg.norm_eps.to_bits()],
            space_1d(rows)?,
        )?;
        let n_sn = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_sn), after: pre_attn_deps.to_vec() });
        (hr, n_sn)
    } else {
        (h_shared, n_fn)
    };

    let n_up = emit_routed_moe_core(
        launcher,
        &RoutedCoreParams {
            dim: cfg.dim,
            num_experts: cfg.num_experts,
            top_k: cfg.top_k,
            latent_dim: cfg.latent_dim,
            expert_hidden_dim: cfg.expert_hidden_dim,
            routed_scale: cfg.routed_scale,
            clamp_scale: cfg.clamp_scale,
            norm_eps: cfg.norm_eps,
            router_flags: cfg.router_flags(),
            w1_extents: cfg.weights_plan.w1_extents,
            w2_extents: cfg.weights_plan.w2_extents,
        },
        &RoutedCoreWeights {
            gate_w: w.gate_w,
            router_biases: w.router_biases,
            down_proj_w: w.down_proj_w,
            down_proj_scale: w.down_proj_scale,
            latent_norm_w: w.latent_norm_w,
            up_proj_w: w.up_proj_w,
            up_proj_scale: w.up_proj_scale,
            w1_codes: w.w1_codes,
            w1_scales: w.w1_scales,
            w2_codes: w.w2_codes,
            w2_scales: w.w2_scales,
        },
        &RoutedCoreScratch {
            logits: bind(sc.logits)?,
            ids: bind(sc.ids)?,
            rw: bind(sc.rw)?,
            plan: bind(sc.plan)?,
            down_fp8: sc.down_fp8.map(bind).transpose()?,
            down_sx: sc.down_sx.map(bind).transpose()?,
            down_raw: sc.down_raw.map(bind).transpose()?,
            z_lat: bind(sc.z_lat)?,
            act: bind(sc.act)?,
            y_exp: bind(sc.y_exp)?,
            y_lat: bind(sc.y_lat)?,
            y_lat_norm: bind(sc.y_lat_norm)?,
            up_fp8: sc.up_fp8.map(bind).transpose()?,
            up_sx: sc.up_sx.map(bind).transpose()?,
            up_raw: sc.up_raw.map(bind).transpose()?,
            u_routed,
        },
        h_routed,
        rows,
        &[n_rt_in],
        nodes,
    )?;

    let n_sh = match cfg.proj_precision {
        DensePrecision::Bf16 => emit_shared_bf16_core(
            launcher,
            d,
            cfg.shared_hidden_dim,
            cfg.clamp_scale,
            h_shared,
            w.shared_w1,
            w.shared_w2,
            bind(sc.sh_h)?,
            bind(sc.sh_a)?,
            u_shared,
            rows,
            &[n_fn],
            nodes,
        )?,
        DensePrecision::Fp8 => emit_shared_fp8_bf16(
            launcher,
            d,
            cfg.shared_hidden_dim,
            cfg.clamp_scale,
            h_shared,
            w.shared_w1,
            w.shared_w1_scale.ok_or("FP8 MTP MoE missing shared_w1_scale")?,
            w.shared_w2,
            w.shared_w2_scale.ok_or("FP8 MTP MoE missing shared_w2_scale")?,
            bind(sc.sh_fp8.ok_or("FP8 MtpMoeScratchLayout missing sh_fp8")?)?,
            bind(sc.sh_sx.ok_or("FP8 MtpMoeScratchLayout missing sh_sx")?)?,
            bind(sc.sh_h)?,
            bind(sc.sh_a)?,
            bind(sc.sh_sa.ok_or("FP8 MtpMoeScratchLayout missing sh_sa")?)?,
            bind(sc.sh_raw.ok_or("FP8 MtpMoeScratchLayout missing sh_raw")?)?,
            u_shared,
            rows,
            &[n_fn],
            &[],
            nodes,
        )?,
    };

    // r_2 = r_1 + (u_routed + u_shared) via reused direct_df_add_gaudi2.o
    let flat = d * rows;
    let mut sum_deps = n_up;
    sum_deps.extend(n_sh);
    let l_sum = launcher.launch(
        K::Bf16Add,
        &[(u_routed, &[flat]), (u_shared, &[flat]), (u_sum, &[flat])],
        &[],
        space_1d(flat / 128)?,
    )?;
    let n_sum = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_sum), after: sum_deps });

    let mut out_deps = post_attn_deps.to_vec();
    out_deps.push(n_sum);
    let l_out = launcher.launch(
        K::Bf16Add,
        &[(r_post_attn, &[flat]), (u_sum, &[flat]), (r_out, &[flat])],
        &[],
        space_1d(flat / 128)?,
    )?;
    let n_out = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_out), after: out_deps });
    Ok(n_out)
}

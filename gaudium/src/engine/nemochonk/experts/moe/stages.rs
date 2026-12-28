//! The stages that the trunk and the drafter share: products in pieces, the routed experts, the shared expert.

use crate::engine::direct_dense;
use crate::engine::nemochonk::cards::fp8_linear::{
    emit_descale_bf16, emit_fp8_linear_bf16, emit_quant_bf16_row,
};
use crate::engine::nemochonk::experts::dense::emit_fp8_nk_rows;
use crate::engine::nemochonk::experts::direct_kernels::{
    space_1d, space_2d, split_mxfp4_codes, KernelLauncher, K,
};
use crate::engine::w4::W4TiledExtents;
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::{Node, Operation};

/// Emits BF16 `[M, K] x [N, K]^T -> [M, N]` dense GEMM nodes over `direct_dense::row_blocks(m)`
/// so every row count `1..=2048` uses the shared packed panel/long walks with exact per-row
/// consistency. Returns all emitted node indices.
pub(crate) fn emit_bf16_nk_rows(
    m: u32,
    k: u32,
    n: u32,
    [a, b, c]: [Span; 3],
    after: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<Vec<usize>, String> {
    let row_a = u64::from(k) * 2;
    let row_c = u64::from(n) * 2;
    let mut emitted = Vec::new();
    for (first, rows) in direct_dense::row_blocks(m) {
        let a_sub = a
            .subspan(u64::from(first) * row_a, u64::from(rows) * row_a)
            .map_err(|e| format!("bf16_nk A subspan: {e}"))?;
        let c_sub = c
            .subspan(u64::from(first) * row_c, u64::from(rows) * row_c)
            .map_err(|e| format!("bf16_nk C subspan: {e}"))?;
        let g = direct_dense::bf16_nk_by(
            direct_dense::ROUTED_COLUMNS,
            rows,
            k,
            n,
            [a_sub, b, c_sub],
        )
        .map_err(|e| format!("direct_dense::bf16_nk_by({rows}, {k}, {n}): {e:?}"))?;
        let idx = nodes.len();
        nodes.push(Node { op: Operation::Gemm(g), after: after.to_vec() });
        emitted.push(idx);
    }
    Ok(emitted)
}

/// Chooses the `M` expert-stride factor for `mxfp4_mv` so `NT * M` saturates Gaudi 2's 24 TPC
/// cores without wasting threads on empty strides.
#[inline]
pub(crate) fn mv_stride_m(nt: u32, max_u: u32) -> u32 {
    let want = if nt >= 24 {
        2
    } else {
        24u32.div_ceil(nt).max(1)
    };
    want.min(max_u.max(1))
}

/// Shared routed-expert core (`router -> nc_route[_p] [+ ik_w4_plan]`, `down_proj`, `mxfp4_mv_w1`,
/// `mxfp4_mv_w2`, `ik_w4_comb`, `ga_rmsnorm(latent_norm)`, `up_proj`) reused verbatim by both
/// trunk wide-residual MoE blocks and single-stream MTP MoE layers.
pub(crate) struct RoutedCoreParams {
    pub dim: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub latent_dim: u32,
    pub expert_hidden_dim: u32,
    pub routed_scale: f32,
    pub clamp_scale: f32,
    pub norm_eps: f32,
    pub router_flags: u32,
    pub w1_extents: W4TiledExtents,
    pub w2_extents: W4TiledExtents,
}

pub(crate) struct RoutedCoreWeights {
    pub gate_w: Span,
    pub router_biases: Span,
    pub down_proj_w: Span,
    pub down_proj_scale: Option<Span>,
    pub latent_norm_w: Span,
    pub up_proj_w: Span,
    pub up_proj_scale: Option<Span>,
    pub w1_codes: Span,
    pub w1_scales: Span,
    pub w2_codes: Span,
    pub w2_scales: Span,
}

pub(crate) struct RoutedCoreScratch {
    pub logits: Span,
    pub ids: Span,
    pub rw: Span,
    pub plan: Span,
    pub down_fp8: Option<Span>,
    pub down_sx: Option<Span>,
    pub down_raw: Option<Span>,
    pub z_lat: Span,
    pub act: Span,
    pub y_exp: Span,
    pub y_lat: Span,
    pub y_lat_norm: Span,
    pub up_fp8: Option<Span>,
    pub up_sx: Option<Span>,
    pub up_raw: Option<Span>,
    pub u_routed: Span,
}

pub(crate) fn emit_routed_moe_core(
    launcher: &dyn KernelLauncher,
    p: &RoutedCoreParams,
    w: &RoutedCoreWeights,
    sc: &RoutedCoreScratch,
    h_routed: Span,
    t: u32,
    h_routed_deps: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<Vec<usize>, String> {
    let d = p.dim;
    let e = p.num_experts;
    let kr = p.top_k;
    let kt = kr * t;
    let d_lat = p.latent_dim;
    let d_exp = p.expert_hidden_dim;

    // 1. Router FP32 GEMM: h_routed [T, D] x gate [E, D]^T -> logits [T, E] F32.
    let router_ops = direct_dense::f32_rows(
        t,
        d,
        e,
        g2cf_mme_desc::BLayout::Nk,
        [h_routed, w.gate_w, sc.logits],
    )
    .map_err(|err| format!("router f32_rows({t}, {d}, {e}): {err:?}"))?;
    let mut n_router = Vec::with_capacity(router_ops.len());
    for op in router_ops {
        let idx = nodes.len();
        nodes.push(Node { op, after: h_routed_deps.to_vec() });
        n_router.push(idx);
    }

    // 2. Down-projection (parallel with router!): h_routed [T, D] x down_proj [d_lat, D]^T -> z_lat.
    let n_down = if let Some(down_scale) = w.down_proj_scale {
        emit_fp8_linear_bf16(
            launcher,
            t,
            d,
            d_lat,
            h_routed,
            w.down_proj_w,
            down_scale,
            sc.down_fp8.ok_or("FP8 routed MoE missing down_fp8 scratch")?,
            sc.down_sx.ok_or("FP8 routed MoE missing down_sx scratch")?,
            sc.down_raw.ok_or("FP8 routed MoE missing down_raw scratch")?,
            sc.z_lat,
            h_routed_deps,
            nodes,
        )?
    } else {
        emit_bf16_nk_rows(t, d, d_lat, [h_routed, w.down_proj_w, sc.z_lat], h_routed_deps, nodes)?
    };

    // 3. Normalized sigmoid routing + dispatch plan (`nc_route_p` fused at T=1; `nc_route + ik_w4_plan` at T>1).
    let (n_plan, n_rw) = if t == 1 {
        let l_rp = launcher.launch(
            K::NcRouteP,
            &[
                (sc.logits, &[e, 1]),
                (w.router_biases, &[e]),
                (sc.plan, &[1 + 5 * kt]),
                (sc.rw, &[kr, 1]),
            ],
            &[kr, p.routed_scale.to_bits(), p.router_flags],
            space_1d(1)?,
        )?;
        let idx = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_rp), after: n_router });
        (idx, idx)
    } else {
        let l_rt = launcher.launch(
            K::NcRoute,
            &[
                (sc.logits, &[e, t]),
                (w.router_biases, &[e]),
                (sc.ids, &[kr, t]),
                (sc.rw, &[kr, t]),
            ],
            &[kr, p.routed_scale.to_bits(), p.router_flags],
            space_1d(t)?,
        )?;
        let idx_rt = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_rt), after: n_router });

        let l_pl = launcher.launch(
            K::IkW4Plan,
            &[(sc.ids, &[kr, t]), (sc.plan, &[1 + 5 * kt])],
            &[kr, t, e],
            space_1d(1)?,
        )?;
        let idx_pl = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_pl), after: vec![idx_rt] });
        (idx_pl, idx_rt)
    };

    // 4. Routed MXFP4 experts (split codes_lo/codes_hi stay < 2 GiB even on Flash 422B).
    let nt1 = d_exp / 256;
    let nt2 = d_lat / 256;
    let max_u = kt.min(e);
    let m1 = mv_stride_m(nt1, max_u);
    let m2 = mv_stride_m(nt2, max_u);
    let (w1_lo, e1_lo, w1_hi, e1_hi) = split_mxfp4_codes(w.w1_codes, p.w1_extents)?;
    let (w2_lo, e2_lo, w2_hi, e2_hi) = split_mxfp4_codes(w.w2_codes, p.w2_extents)?;

    let mut w1_deps = n_down;
    w1_deps.push(n_plan);
    let l_w1 = launcher.launch(
        K::Mxfp4MvW1,
        &[
            (sc.z_lat, &[d_lat, t]),
            (sc.plan, &[1 + 5 * kt]),
            (w1_lo, &[256, d_lat / 2, nt1, e1_lo]),
            (w1_hi, &[256, d_lat / 2, nt1, e1_hi]),
            (w.w1_scales, &[256, d_lat / 32, nt1, e]),
            (sc.act, &[d_exp, kr, t]),
        ],
        &[nt1, m1, kt, p.clamp_scale.to_bits()],
        space_1d(nt1 * m1)?,
    )?;
    let n_w1 = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_w1), after: w1_deps });

    let l_w2 = launcher.launch(
        K::Mxfp4MvW2,
        &[
            (sc.act, &[d_exp, kr, t]),
            (sc.plan, &[1 + 5 * kt]),
            (w2_lo, &[256, d_exp / 2, nt2, e2_lo]),
            (w2_hi, &[256, d_exp / 2, nt2, e2_hi]),
            (w.w2_scales, &[256, d_exp / 32, nt2, e]),
            (sc.y_exp, &[d_lat, kr, t]),
        ],
        &[nt2, m2, kt],
        space_1d(nt2 * m2)?,
    )?;
    let n_w2 = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_w2), after: vec![n_w1] });

    let l_comb = launcher.launch(
        K::IkW4Comb,
        &[(sc.y_exp, &[d_lat, kr, t]), (sc.rw, &[kr, t]), (sc.y_lat, &[d_lat, t])],
        &[kr],
        space_2d(d_lat / 128, t)?,
    )?;
    let n_comb = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_comb), after: vec![n_w2, n_rw] });

    // 5. Latent RMSNorm (after combine, before up_proj!) + Up-projection.
    let l_lnorm = launcher.launch(
        K::GaRmsNorm,
        &[(sc.y_lat, &[d_lat, t]), (w.latent_norm_w, &[d_lat]), (sc.y_lat_norm, &[d_lat, t])],
        &[p.norm_eps.to_bits()],
        space_1d(t)?,
    )?;
    let n_lnorm = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_lnorm), after: vec![n_comb] });

    if let Some(up_scale) = w.up_proj_scale {
        emit_fp8_linear_bf16(
            launcher,
            t,
            d_lat,
            d,
            sc.y_lat_norm,
            w.up_proj_w,
            up_scale,
            sc.up_fp8.ok_or("FP8 routed MoE missing up_fp8 scratch")?,
            sc.up_sx.ok_or("FP8 routed MoE missing up_sx scratch")?,
            sc.up_raw.ok_or("FP8 routed MoE missing up_raw scratch")?,
            sc.u_routed,
            &[n_lnorm],
            nodes,
        )
    } else {
        emit_bf16_nk_rows(t, d_lat, d, [sc.y_lat_norm, w.up_proj_w, sc.u_routed], &[n_lnorm], nodes)
    }
}

/// Shared BF16 clamped squared-ReLU MLP core (`h_shared -> w1 -> nc_relu2 -> w2 -> u_shared`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_shared_bf16_core(
    launcher: &dyn KernelLauncher,
    dim: u32,
    shared_hidden_dim: u32,
    clamp_scale: f32,
    h_shared: Span,
    shared_w1: Span,
    shared_w2: Span,
    sh_h: Span,
    sh_a: Span,
    u_shared: Span,
    t: u32,
    h_shared_deps: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<Vec<usize>, String> {
    let n_sh1 =
        emit_bf16_nk_rows(t, dim, shared_hidden_dim, [h_shared, shared_w1, sh_h], h_shared_deps, nodes)?;
    let l_sh_act = launcher.launch(
        K::NcRelu2,
        &[(sh_h, &[shared_hidden_dim, t]), (sh_a, &[shared_hidden_dim, t])],
        &[clamp_scale.to_bits()],
        space_2d(shared_hidden_dim / 128, t)?,
    )?;
    let n_sh_act = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_sh_act), after: n_sh1 });
    emit_bf16_nk_rows(t, shared_hidden_dim, dim, [sh_a, shared_w2, u_shared], &[n_sh_act], nodes)
}

/// Shared FP8-143 clamped squared-ReLU MLP core: `h_shared_fp8 -> w1 -> NcRelu2Fp8 -> w2 -> u_shared`,
/// raw and unscaled in BF16 beside its scale a row in `sh_sa`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_shared_fp8_core(
    launcher: &dyn KernelLauncher,
    dim: u32,
    shared_hidden_dim: u32,
    clamp_scale: f32,
    h_shared_fp8: Span,
    sh_sx: Span,
    shared_w1: Span,
    shared_w1_scale: Span,
    shared_w2: Span,
    sh_h: Span,
    sh_a: Span,
    sh_sa: Span,
    u_shared: Span,
    t: u32,
    h_shared_deps: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<Vec<usize>, String> {
    let n_sh1 = emit_fp8_nk_rows(t, dim, shared_hidden_dim, [h_shared_fp8, shared_w1, sh_h], h_shared_deps, nodes)?;
    let l_sh_act = launcher.launch(
        K::NcRelu2Fp8,
        &[
            (sh_h, &[shared_hidden_dim, t]),
            (shared_w1_scale, &[shared_hidden_dim]),
            (sh_sx, &[64, t]),
            (sh_a, &[shared_hidden_dim, t]),
            (sh_sa, &[64, t]),
        ],
        &[clamp_scale.to_bits()],
        space_1d(t)?,
    )?;
    let n_sh_act = nodes.len();
    nodes.push(Node { op: Operation::Tpc(l_sh_act), after: n_sh1 });
    emit_fp8_nk_rows(t, shared_hidden_dim, dim, [sh_a, shared_w2, u_shared], &[n_sh_act], nodes)
}

/// [`emit_shared_fp8_core`] from a BF16 input to a BF16 result, for the single-stream MTP MoE layers:
/// `NcBf16ToFp8Row(h_shared) -> core -> NcFp8DescaleBf16 -> u_shared`.
///
/// `extra_w1_deps` lets callers delay the `shared_w1` MME launch behind routed-expert MME waves
/// while still overlapping `NcBf16ToFp8Row` with routed execution.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_shared_fp8_bf16(
    launcher: &dyn KernelLauncher,
    dim: u32,
    shared_hidden_dim: u32,
    clamp_scale: f32,
    h_shared: Span,
    shared_w1: Span,
    shared_w1_scale: Span,
    shared_w2: Span,
    shared_w2_scale: Span,
    sh_fp8: Span,
    sh_sx: Span,
    sh_h: Span,
    sh_a: Span,
    sh_sa: Span,
    sh_raw: Span,
    u_shared: Span,
    t: u32,
    h_shared_deps: &[usize],
    extra_w1_deps: &[usize],
    nodes: &mut Vec<Node>,
) -> Result<Vec<usize>, String> {
    let n_q = emit_quant_bf16_row(launcher, t, dim, h_shared, sh_fp8, sh_sx, h_shared_deps, nodes)?;
    let mut w1_deps = vec![n_q];
    w1_deps.extend_from_slice(extra_w1_deps);
    let n_sh2 = emit_shared_fp8_core(
        launcher, dim, shared_hidden_dim, clamp_scale, sh_fp8, sh_sx, shared_w1, shared_w1_scale, shared_w2, sh_h, sh_a, sh_sa,
        sh_raw, t, &w1_deps, nodes,
    )?;
    let n_desc = emit_descale_bf16(launcher, t, dim, sh_raw, shared_w2_scale, sh_sa, u_shared, &n_sh2, nodes)?;
    Ok(vec![n_desc])
}

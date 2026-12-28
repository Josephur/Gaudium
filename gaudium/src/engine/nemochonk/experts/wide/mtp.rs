//! The expert block of the drafter as a schedule.

use super::WideMoeOptions;
use super::pieces::SubProg;
use super::plan::{WideMoeScratchLayout, WidePlan};
use super::schedule::WideMoeSchedule;
use crate::engine::direct_dense;
use crate::engine::direct_experts::routes::Routes;
use crate::engine::nemochonk::cards::fp8_linear::emit_fp8_linear_bf16;
use crate::engine::nemochonk::experts::direct_kernels::{space_1d, space_2d, KernelLauncher, K};
use crate::engine::nemochonk::experts::moe::{
    emit_bf16_nk_rows, emit_shared_fp8_bf16, MoeBlockConfig, MtpMoeConfig,
};
use crate::engine::nemochonk::experts::weights::{
    DensePrecision, MoeWeightSpans, MtpMoeWeightSpans, SpanSlice,
};
use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_exec::packets::dag::{Node, Operation};
use g2cf_mme_desc::BLayout;

pub(super) fn mtp_as_moe_cfg(cfg: &MtpMoeConfig) -> MoeBlockConfig {
    MoeBlockConfig {
        block_idx: 0,
        block_kind: crate::engine::nemochonk::block::BlockKind::SparseMqaShortcutMoe,
        dim: cfg.dim,
        num_streams: 1,
        num_experts: cfg.num_experts,
        top_k: cfg.top_k,
        latent_dim: cfg.latent_dim,
        expert_hidden_dim: cfg.expert_hidden_dim,
        shared_hidden_dim: cfg.shared_hidden_dim,
        shared_precision: cfg.proj_precision,
        latent_precision: cfg.proj_precision,
        routed_scale: cfg.routed_scale,
        clamp_scale: cfg.clamp_scale,
        norm_eps: cfg.norm_eps,
        max_forget: 0.0,
        bias_space: cfg.bias_space,
        weights_plan: crate::engine::nemochonk::experts::weights::MoeWeightsPlan {
            block_idx: 0,
            dim: cfg.dim,
            num_streams: 1,
            num_experts: cfg.num_experts,
            top_k: cfg.top_k,
            latent_dim: cfg.latent_dim,
            expert_hidden_dim: cfg.expert_hidden_dim,
            shared_hidden_dim: cfg.shared_hidden_dim,
            shared_precision: cfg.proj_precision,
            latent_precision: cfg.proj_precision,
            shortcut_read_logit: SpanSlice { offset: 0, bytes: 0 },
            shortcut_norm_w: SpanSlice { offset: 0, bytes: 0 },
            ffn_read_logit: SpanSlice { offset: 0, bytes: 0 },
            ffn_norm_w: SpanSlice { offset: 0, bytes: 0 },
            ffn_write_logit: SpanSlice { offset: 0, bytes: 0 },
            ffn_retention_logit: SpanSlice { offset: 0, bytes: 0 },
            gate_w: SpanSlice { offset: 0, bytes: 0 },
            router_biases: SpanSlice { offset: 0, bytes: 0 },
            down_proj_w: SpanSlice { offset: 0, bytes: 0 },
            down_proj_scale: None,
            latent_norm_w: SpanSlice { offset: 0, bytes: 0 },
            up_proj_w: SpanSlice { offset: 0, bytes: 0 },
            up_proj_scale: None,
            shared_w1: SpanSlice { offset: 0, bytes: 0 },
            shared_w1_scale: None,
            shared_w2: SpanSlice { offset: 0, bytes: 0 },
            shared_w2_scale: None,
            w1_codes: SpanSlice { offset: 0, bytes: 0 },
            w1_scales: SpanSlice { offset: 0, bytes: 0 },
            w2_codes: SpanSlice { offset: 0, bytes: 0 },
            w2_scales: SpanSlice { offset: 0, bytes: 0 },
            w1_extents: cfg.weights_plan.w1_extents,
            w2_extents: cfg.weights_plan.w2_extents,
            total_bytes: 0,
            host_upload_scratch: 0,
        },
    }
}

/// The weights of the drafter's experts as those of a block. It has no residual mix: those spans
/// stand for nothing and no step of the drafter reads them.
pub(super) fn mtp_as_moe_weights(w: &MtpMoeWeightSpans) -> MoeWeightSpans {
    MoeWeightSpans {
        shortcut_read_logit: w.ffn_norm_w,
        shortcut_norm_w: w.shortcut_norm_w.unwrap_or(w.ffn_norm_w),
        ffn_read_logit: w.ffn_norm_w,
        ffn_norm_w: w.ffn_norm_w,
        ffn_write_logit: w.ffn_norm_w,
        ffn_retention_logit: w.ffn_norm_w,
        gate_w: w.gate_w,
        router_biases: w.router_biases,
        down_proj_w: w.down_proj_w,
        down_proj_scale: w.down_proj_scale,
        latent_norm_w: w.latent_norm_w,
        up_proj_w: w.up_proj_w,
        up_proj_scale: w.up_proj_scale,
        shared_w1: w.shared_w1,
        shared_w1_scale: w.shared_w1_scale,
        shared_w2: w.shared_w2,
        shared_w2_scale: w.shared_w2_scale,
        w1_codes: w.w1_codes,
        w1_scales: w.w1_scales,
        w2_codes: w.w2_codes,
        w2_scales: w.w2_scales,
    }
}

/// Prepared multi-program SSA schedule for single-stream MTP MoE (`mtp_layers.0`, `T = 1..=16`).
#[derive(Clone, Debug)]
pub struct WideMtpSchedule {
    inner: WideMoeSchedule,
    u_sum: SpanSlice,
    sh_h_bf16: Option<SpanSlice>,
    sh_raw: Option<SpanSlice>,
    total_scratch_bytes: u64,
}

impl WideMtpSchedule {
    /// Minimum HBM scratch bytes required for `WideMtpSchedule` at `rows` (`<= 16`).
    pub fn scratch_bytes(cfg: &MtpMoeConfig, rows: u32, wants_sram: bool) -> Result<u64, String> {
        let dummy = mtp_as_moe_cfg(cfg);
        let sc = WideMoeScratchLayout::plan(&dummy, rows, wants_sram)?;
        let row_bf16 = (u64::from(cfg.dim) * u64::from(rows) * 2).next_multiple_of(CACHE_LINE);
        let extra = match cfg.proj_precision {
            DensePrecision::Bf16 => row_bf16,
            DensePrecision::Fp8 => row_bf16
                .checked_mul(3)
                .ok_or_else(|| "WideMtpSchedule FP8 scratch overflow".to_string())?,
        };
        sc.total_bytes
            .checked_add(extra)
            .ok_or_else(|| "WideMtpSchedule scratch overflow".into())
    }

    pub(crate) fn new(
        cfg: &MtpMoeConfig,
        scratch: Span,
        routes: &mut Routes,
        rows: u32,
        opts: WideMoeOptions,
    ) -> Result<Self, String> {
        if rows == 0 || rows > 16 {
            return Err(format!("WideMtpSchedule requires rows in 1..=16, got {rows}"));
        }
        let dummy = mtp_as_moe_cfg(cfg);
        let need = Self::scratch_bytes(cfg, rows, opts.storage.wants_sram())?;
        if scratch.bytes() < need {
            return Err(format!("WideMtpSchedule scratch {} B < required {need} B", scratch.bytes()));
        }
        let inner = WideMoeSchedule::new(&dummy, scratch, routes, rows, opts)?;
        let row_bf16 = (u64::from(cfg.dim) * u64::from(rows) * 2).next_multiple_of(CACHE_LINE);
        let mut off = inner.scratch_layout.total_bytes;
        let u_sum = SpanSlice { offset: off, bytes: row_bf16 };
        off += row_bf16;
        let (sh_h_bf16, sh_raw) = match cfg.proj_precision {
            DensePrecision::Bf16 => (None, None),
            DensePrecision::Fp8 => {
                let h = SpanSlice { offset: off, bytes: row_bf16 };
                off += row_bf16;
                let r = SpanSlice { offset: off, bytes: row_bf16 };
                (Some(h), Some(r))
            }
        };
        Ok(Self { inner, u_sum, sh_h_bf16, sh_raw, total_scratch_bytes: need })
    }

    pub fn program_count(&self) -> usize {
        self.inner.program_count()
    }

    pub fn plan(&self) -> WidePlan {
        self.inner.plan
    }

    pub fn total_scratch_bytes(&self) -> u64 {
        self.total_scratch_bytes
    }

    pub fn route_table_offset(&self) -> u64 {
        self.inner.route_table_offset
    }

    #[allow(clippy::too_many_arguments)]
    pub fn emit_program(
        &self,
        prog_idx: usize,
        launcher: &dyn KernelLauncher,
        cfg: &MtpMoeConfig,
        w: &MtpMoeWeightSpans,
        x_block_in: Span,
        x_post_attn: Span,
        x_out: Span,
    ) -> Result<Vec<Node>, String> {
        if x_post_attn.overlaps(x_out) {
            return Err("WideMtpSchedule requires disjoint x_post_attn and x_out".into());
        }
        let sub = self
            .inner
            .subprogs
            .get(prog_idx)
            .ok_or_else(|| format!("mtp prog_idx {prog_idx} >= {}", self.inner.subprogs.len()))?;
        let dummy = mtp_as_moe_cfg(cfg);
        let dummy_w = mtp_as_moe_weights(w);

        let sc = &self.inner.scratch_layout;
        let plan = &self.inner.plan;
        let bind = |sl: SpanSlice| sl.bind(self.inner.scratch);
        let (rows, d, e, kr, d_lat, d_sh) = (
            plan.rows,
            cfg.dim,
            cfg.num_experts,
            cfg.top_k,
            cfg.latent_dim,
            cfg.shared_hidden_dim,
        );

        let mut nodes = Vec::new();
        let (with_pre, with_relu_before_w2, w1_ops, with_relu_after_w1, w2_ops, with_post) = match sub {
            SubProg::Mode0 {
                with_pre,
                with_relu_before_w2,
                w1_ops,
                with_relu_after_w1,
                w2_ops,
                with_post,
            } => (
                *with_pre,
                *with_relu_before_w2,
                w1_ops.as_slice(),
                *with_relu_after_w1,
                w2_ops.as_slice(),
                *with_post,
            ),
            SubProg::Mode1PostAll => (false, false, &[][..], false, &[][..], true),
            _ => return Err("internal: WideMtpSchedule unexpected sub-program".into()),
        };

        let mut init_deps = Vec::new();
        if with_pre {
            let h_shortcut = bind(sc.h_shortcut)?;
            let logits = bind(sc.logits)?;
            let ids = bind(sc.ids)?;
            let rw = bind(sc.rw)?;
            let pos = bind(sc.pos)?;
            let who = bind(sc.who)?;
            let z_lat = bind(sc.z_lat)?;
            let xg = bind(sc.xg)?;

            let (routed_src, norm_w) = if cfg.shortcut_moe {
                (x_block_in, w.shortcut_norm_w.ok_or("MTP shortcut_moe missing shortcut_norm_w")?)
            } else {
                (x_post_attn, w.ffn_norm_w)
            };
            let l_rn = launcher.launch(
                K::GaRmsNorm,
                &[(routed_src, &[d, rows]), (norm_w, &[d]), (h_shortcut, &[d, rows])],
                &[cfg.norm_eps.to_bits()],
                space_1d(rows)?,
            )?;
            let n_rn = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_rn), after: vec![] });

            let router_ops = direct_dense::f32_rows(rows, d, e, BLayout::Nk, [h_shortcut, w.gate_w, logits])
                .map_err(|err| format!("mtp router f32_rows: {err:?}"))?;
            let mut n_router = Vec::with_capacity(router_ops.len());
            for op in router_ops {
                let idx = nodes.len();
                nodes.push(Node { op, after: vec![n_rn] });
                n_router.push(idx);
            }
            let n_down = match cfg.proj_precision {
                DensePrecision::Bf16 => {
                    emit_bf16_nk_rows(rows, d, d_lat, [h_shortcut, w.down_proj_w, z_lat], &[n_rn], &mut nodes)?
                }
                DensePrecision::Fp8 => emit_fp8_linear_bf16(
                    launcher,
                    rows,
                    d,
                    d_lat,
                    h_shortcut,
                    w.down_proj_w,
                    w.down_proj_scale.ok_or("FP8 WideMtpSchedule missing down_proj_scale")?,
                    bind(sc.down_fp8.ok_or("FP8 WideMtpSchedule missing down_fp8")?)?,
                    bind(sc.down_sx.ok_or("FP8 WideMtpSchedule missing down_sx")?)?,
                    bind(sc.down_raw.ok_or("FP8 WideMtpSchedule missing down_raw")?)?,
                    z_lat,
                    &[n_rn],
                    &mut nodes,
                )?,
            };

            let l_rt = launcher.launch(
                K::NcRoute,
                &[(logits, &[e, rows]), (w.router_biases, &[e]), (ids, &[kr, rows]), (rw, &[kr, rows])],
                &[kr, cfg.routed_scale.to_bits(), cfg.router_flags()],
                space_1d(rows)?,
            )?;
            let n_route = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_rt), after: n_router });

            let pack_wh = plan.w_exp | (plan.s_wave << 8) | (plan.slot_rows << 16);
            let pack_p = plan.p_w1 | (plan.p_w2 << 8) | (plan.layout_mode << 16);
            let l_pl = launcher.launch(
                K::NcWavePlan,
                &[
                    (ids, &[kr, rows]),
                    (pos, &[kr, rows]),
                    (who, &[32, plan.n_waves]),
                    (self.inner.routed_span, &[plan.total_route_words()]),
                ],
                &[e, pack_wh, pack_p],
                space_1d(1)?,
            )?;
            let n_plan = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_pl), after: vec![n_route] });

            let mut g_deps = n_down;
            g_deps.push(n_plan);
            let l_gather = launcher.launch(
                K::MoeMgather,
                &[(z_lat, &[d_lat, rows]), (pos, &[kr, rows]), (xg, &[d_lat, plan.pooled_rows()])],
                &[kr],
                space_1d(rows)?,
            )?;
            let n_gather = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_gather), after: g_deps });
            init_deps.push(n_plan);
            init_deps.push(n_gather);
        }

        let mut bank_cursor = 0usize;
        let mut prev_mme: Option<usize> = None;
        let mut w1_mme = Vec::with_capacity(w1_ops.len());
        for &op in w1_ops {
            let bank = self.inner.banks[bank_cursor];
            bank_cursor += 1;
            let nm = self.inner.emit_train_op(
                launcher, &dummy, &dummy_w, op, bank, &init_deps, &init_deps, prev_mme, &mut nodes,
            )?;
            prev_mme = Some(nm);
            w1_mme.push(nm);
        }
        let relu_dep = if with_relu_after_w1 {
            Some(self.inner.emit_relu(launcher, &dummy, &w1_mme, &mut nodes)?)
        } else if with_relu_before_w2 {
            Some(self.inner.emit_relu(launcher, &dummy, &[], &mut nodes)?)
        } else {
            None
        };
        let mut w2_mme = Vec::with_capacity(w2_ops.len());
        for &op in w2_ops {
            let bank = self.inner.banks[bank_cursor];
            bank_cursor += 1;
            let mme_extra: Vec<usize> = relu_dep.into_iter().collect();
            let nm = self.inner.emit_train_op(
                launcher, &dummy, &dummy_w, op, bank, &init_deps, &mme_extra, prev_mme, &mut nodes,
            )?;
            prev_mme = Some(nm);
            w2_mme.push(nm);
        }

        if with_post {
            let n_up = self.inner.emit_post_routed(launcher, &dummy, &dummy_w, &w2_mme, &mut nodes)?;
            let h_shared = bind(sc.h_shared)?;
            let sh_h = bind(sc.sh_h)?;
            let sh_a = bind(sc.sh_a)?;
            let u_routed = bind(sc.u_routed)?;
            let u_shared = bind(sc.u_shared)?;
            let u_sum = bind(self.u_sum)?;

            let n_sh2 = match cfg.proj_precision {
                DensePrecision::Bf16 => {
                    let l_sh_rn = launcher.launch(
                        K::GaRmsNorm,
                        &[(x_post_attn, &[d, rows]), (w.ffn_norm_w, &[d]), (h_shared, &[d, rows])],
                        &[cfg.norm_eps.to_bits()],
                        space_1d(rows)?,
                    )?;
                    let n_sh_rn = nodes.len();
                    nodes.push(Node { op: Operation::Tpc(l_sh_rn), after: vec![] });

                    let mut sh1_deps = vec![n_sh_rn];
                    if let Some(last_mme) = prev_mme {
                        sh1_deps.push(last_mme);
                    }
                    let n_sh1 = emit_bf16_nk_rows(
                        rows,
                        d,
                        d_sh,
                        [h_shared, w.shared_w1, sh_h],
                        &sh1_deps,
                        &mut nodes,
                    )?;
                    let l_act = launcher.launch(
                        K::NcRelu2,
                        &[(sh_h, &[d_sh, rows]), (sh_a, &[d_sh, rows])],
                        &[cfg.clamp_scale.to_bits()],
                        space_2d(d_sh / 128, rows)?,
                    )?;
                    let n_act = nodes.len();
                    nodes.push(Node { op: Operation::Tpc(l_act), after: n_sh1 });
                    emit_bf16_nk_rows(
                        rows,
                        d_sh,
                        d,
                        [sh_a, w.shared_w2, u_shared],
                        &[n_act],
                        &mut nodes,
                    )?
                }
                DensePrecision::Fp8 => {
                    let sh_h_bf16 =
                        bind(self.sh_h_bf16.ok_or("FP8 WideMtpSchedule missing sh_h_bf16")?)?;
                    let sh_raw = bind(self.sh_raw.ok_or("FP8 WideMtpSchedule missing sh_raw")?)?;
                    let sh_sx = bind(sc.sh_sx.ok_or("FP8 WideMtpSchedule missing sh_sx")?)?;
                    let sh_sa = bind(sc.sh_sa.ok_or("FP8 WideMtpSchedule missing sh_sa")?)?;
                    let l_sh_rn = launcher.launch(
                        K::GaRmsNorm,
                        &[(x_post_attn, &[d, rows]), (w.ffn_norm_w, &[d]), (sh_h_bf16, &[d, rows])],
                        &[cfg.norm_eps.to_bits()],
                        space_1d(rows)?,
                    )?;
                    let n_sh_rn = nodes.len();
                    nodes.push(Node { op: Operation::Tpc(l_sh_rn), after: vec![] });
                    let extra_mme: Vec<usize> = prev_mme.into_iter().collect();
                    emit_shared_fp8_bf16(
                        launcher,
                        d,
                        d_sh,
                        cfg.clamp_scale,
                        sh_h_bf16,
                        w.shared_w1,
                        w.shared_w1_scale.ok_or("FP8 WideMtpSchedule missing shared_w1_scale")?,
                        w.shared_w2,
                        w.shared_w2_scale.ok_or("FP8 WideMtpSchedule missing shared_w2_scale")?,
                        h_shared,
                        sh_sx,
                        sh_h,
                        sh_a,
                        sh_sa,
                        sh_raw,
                        u_shared,
                        rows,
                        &[n_sh_rn],
                        &extra_mme,
                        &mut nodes,
                    )?
                }
            };

            let flat = d * rows;
            let mut s_deps = n_up;
            s_deps.extend(n_sh2);
            let l_sum = launcher.launch(
                K::Bf16Add,
                &[(u_routed, &[flat]), (u_shared, &[flat]), (u_sum, &[flat])],
                &[],
                space_1d(flat / 128)?,
            )?;
            let n_sum = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_sum), after: s_deps });
            let l_out = launcher.launch(
                K::Bf16Add,
                &[(x_post_attn, &[flat]), (u_sum, &[flat]), (x_out, &[flat])],
                &[],
                space_1d(flat / 128)?,
            )?;
            nodes.push(Node { op: Operation::Tpc(l_out), after: vec![n_sum] });
        }
        Ok(nodes)
    }
}

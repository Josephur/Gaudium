//! What follows the routed experts: their sum, the shared experts, and the write to the residuals.

use super::schedule::WideMoeSchedule;
use crate::engine::nemochonk::cards::fp8_linear::emit_fp8_linear_bf16;
use crate::engine::nemochonk::experts::dense::emit_fp8_nk_rows;
use crate::engine::nemochonk::experts::direct_kernels::{space_1d, space_2d, KernelLauncher, K};
use crate::engine::nemochonk::experts::moe::{emit_bf16_nk_rows, MoeBlockConfig};
use crate::engine::nemochonk::experts::weights::{DensePrecision, MoeWeightSpans, SpanSlice};
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::{Node, Operation};

impl WideMoeSchedule {
    pub(super) fn emit_post_routed(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        comb_deps: &[usize],
        nodes: &mut Vec<Node>,
    ) -> Result<Vec<usize>, String> {
        let sc = &self.scratch_layout;
        let plan = &self.plan;
        let bind = |sl: SpanSlice| sl.bind(self.scratch);
        let (rows, d, kr, d_lat) = (plan.rows, cfg.dim, cfg.top_k, cfg.latent_dim);
        let hp2 = d_lat / plan.p_w2;
        let pooled = plan.pooled_rows();

        let yb = bind(sc.yb)?;
        let pos = bind(sc.pos)?;
        let rw = bind(sc.rw)?;
        let y_lat = bind(sc.y_lat)?;
        let y_lat_norm = bind(sc.y_lat_norm)?;
        let u_routed = bind(sc.u_routed)?;

        let l_comb = launcher.launch(
            K::DirectMcombPieces,
            &[
                (yb, &[hp2, pooled, plan.p_w2]),
                (pos, &[kr, rows]),
                (rw, &[kr, rows]),
                (y_lat, &[d_lat, rows]),
            ],
            &[kr],
            space_1d(rows)?,
        )?;
        let n_comb = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_comb), after: comb_deps.to_vec() });

        let l_lnorm = launcher.launch(
            K::GaRmsNorm,
            &[(y_lat, &[d_lat, rows]), (w.latent_norm_w, &[d_lat]), (y_lat_norm, &[d_lat, rows])],
            &[cfg.norm_eps.to_bits()],
            space_1d(rows)?,
        )?;
        let n_lnorm = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_lnorm), after: vec![n_comb] });

        match cfg.latent_precision {
            DensePrecision::Bf16 => {
                emit_bf16_nk_rows(rows, d_lat, d, [y_lat_norm, w.up_proj_w, u_routed], &[n_lnorm], nodes)
            }
            DensePrecision::Fp8 => emit_fp8_linear_bf16(
                launcher,
                rows,
                d_lat,
                d,
                y_lat_norm,
                w.up_proj_w,
                w.up_proj_scale.ok_or("FP8 wide MoE missing up_proj_scale")?,
                bind(sc.up_fp8.ok_or("FP8 wide scratch missing up_fp8")?)?,
                bind(sc.up_sx.ok_or("FP8 wide scratch missing up_sx")?)?,
                bind(sc.up_raw.ok_or("FP8 wide scratch missing up_raw")?)?,
                u_routed,
                &[n_lnorm],
                nodes,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_post_all(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        r_post_mixer: Span,
        r_out: Span,
        comb_deps: &[usize],
        sh1_after_mme: Option<usize>,
        nodes: &mut Vec<Node>,
    ) -> Result<(), String> {
        let mut done = self.emit_post_routed(launcher, cfg, w, comb_deps, nodes)?;
        let first = self.emit_shared_first(launcher, cfg, w, r_post_mixer, sh1_after_mme, nodes)?;
        done.extend(self.emit_shared_second(launcher, cfg, w, first, nodes)?);
        self.emit_residual(launcher, cfg, w, r_post_mixer, r_out, done, nodes)
    }

    pub(super) fn emit_shared_first(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        r_post_mixer: Span,
        after_mme: Option<usize>,
        nodes: &mut Vec<Node>,
    ) -> Result<Vec<usize>, String> {
        let sc = &self.scratch_layout;
        let bind = |sl: SpanSlice| sl.bind(self.scratch);
        let (rows, d, s, d_sh) = (self.plan.rows, cfg.dim, cfg.num_streams, cfg.shared_hidden_dim);
        let h_shared = bind(sc.h_shared)?;
        let sh_h = bind(sc.sh_h)?;
        let deps = |norm| std::iter::once(norm).chain(after_mme).collect::<Vec<_>>();
        match cfg.shared_precision {
            DensePrecision::Bf16 => {
                let l_rn = launcher.launch(
                    K::NcWresReadNorm,
                    &[
                        (r_post_mixer, &[d, s, rows]),
                        (w.ffn_read_logit, &[s]),
                        (w.ffn_norm_w, &[d]),
                        (h_shared, &[d, rows]),
                    ],
                    &[cfg.norm_eps.to_bits()],
                    space_1d(rows)?,
                )?;
                let n_rn = nodes.len();
                nodes.push(Node { op: Operation::Tpc(l_rn), after: vec![] });
                emit_bf16_nk_rows(rows, d, d_sh, [h_shared, w.shared_w1, sh_h], &deps(n_rn), nodes)
            }
            DensePrecision::Fp8 => {
                let sh_sx = bind(sc.sh_sx.ok_or("FP8 wide scratch missing sh_sx")?)?;
                let l_rn = launcher.launch(
                    K::NcWresReadNormFp8,
                    &[
                        (r_post_mixer, &[d, s, rows]),
                        (w.ffn_read_logit, &[s]),
                        (w.ffn_norm_w, &[d]),
                        (h_shared, &[d, rows]),
                        (sh_sx, &[64, rows]),
                    ],
                    &[cfg.norm_eps.to_bits()],
                    space_1d(rows)?,
                )?;
                let n_rn = nodes.len();
                nodes.push(Node { op: Operation::Tpc(l_rn), after: vec![] });
                emit_fp8_nk_rows(rows, d, d_sh, [h_shared, w.shared_w1, sh_h], &deps(n_rn), nodes)
            }
        }
    }

    pub(super) fn emit_shared_second(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        first: Vec<usize>,
        nodes: &mut Vec<Node>,
    ) -> Result<Vec<usize>, String> {
        let sc = &self.scratch_layout;
        let bind = |sl: SpanSlice| sl.bind(self.scratch);
        let (rows, d, d_sh) = (self.plan.rows, cfg.dim, cfg.shared_hidden_dim);
        let sh_h = bind(sc.sh_h)?;
        let sh_a = bind(sc.sh_a)?;
        let u_shared = bind(sc.u_shared)?;
        let act = match cfg.shared_precision {
            DensePrecision::Bf16 => launcher.launch(
                K::NcRelu2,
                &[(sh_h, &[d_sh, rows]), (sh_a, &[d_sh, rows])],
                &[cfg.clamp_scale.to_bits()],
                space_2d(d_sh / 128, rows)?,
            )?,
            DensePrecision::Fp8 => launcher.launch(
                K::NcRelu2Fp8,
                &[
                    (sh_h, &[d_sh, rows]),
                    (w.shared_w1_scale.ok_or("FP8 MoE missing shared_w1_scale")?, &[d_sh]),
                    (bind(sc.sh_sx.ok_or("FP8 wide scratch missing sh_sx")?)?, &[64, rows]),
                    (sh_a, &[d_sh, rows]),
                    (bind(sc.sh_sa.ok_or("FP8 wide scratch missing sh_sa")?)?, &[64, rows]),
                ],
                &[cfg.clamp_scale.to_bits()],
                space_1d(rows)?,
            )?,
        };
        let n_act = nodes.len();
        nodes.push(Node { op: Operation::Tpc(act), after: first });
        let product = match cfg.shared_precision {
            DensePrecision::Bf16 => emit_bf16_nk_rows,
            DensePrecision::Fp8 => emit_fp8_nk_rows,
        };
        product(rows, d_sh, d, [sh_a, w.shared_w2, u_shared], &[n_act], nodes)
    }

    // TODO(rusty-bends-overhaul): both contributions finish before the residual write, in this DAG or an earlier program.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_residual(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        r_post_mixer: Span,
        r_out: Span,
        done: Vec<usize>,
        nodes: &mut Vec<Node>,
    ) -> Result<(), String> {
        let sc = &self.scratch_layout;
        let (rows, d, s) = (self.plan.rows, cfg.dim, cfg.num_streams);
        let u_routed = sc.u_routed.bind(self.scratch)?;
        let u_shared = sc.u_shared.bind(self.scratch)?;
        let write = match cfg.shared_precision {
            DensePrecision::Bf16 => launcher.launch(
                K::NcWresWrite2,
                &[
                    (r_post_mixer, &[d, s, rows]),
                    (u_routed, &[d, rows]),
                    (u_shared, &[d, rows]),
                    (w.ffn_write_logit, &[s]),
                    (w.ffn_retention_logit, &[s]),
                    (r_out, &[d, s, rows]),
                ],
                &[cfg.max_forget.to_bits()],
                space_2d(d / 128, rows)?,
            )?,
            DensePrecision::Fp8 => launcher.launch(
                K::NcWresWrite2S,
                &[
                    (r_post_mixer, &[d, s, rows]),
                    (u_routed, &[d, rows]),
                    (u_shared, &[d, rows]),
                    (w.shared_w2_scale.ok_or("FP8 MoE missing shared_w2_scale")?, &[d]),
                    (sc.sh_sa.ok_or("FP8 wide scratch missing sh_sa")?.bind(self.scratch)?, &[64, rows]),
                    (w.ffn_write_logit, &[s]),
                    (w.ffn_retention_logit, &[s]),
                    (r_out, &[d, s, rows]),
                ],
                &[cfg.max_forget.to_bits()],
                space_2d(d / 128, rows)?,
            )?,
        };
        nodes.push(Node { op: Operation::Tpc(write), after: done });
        Ok(())
    }
}

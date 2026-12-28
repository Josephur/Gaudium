//! The last steps of the FP8 programs: the sum of the experts, the shared expert, and the write to
//! the residuals.

use super::steps_v2::{push, V2Steps};
use crate::engine::nemochonk::experts::dense::emit_fp8_nk_rows;
use crate::engine::nemochonk::experts::direct_kernels::{space_1d, space_2d, space_3d_balanced, K};
use crate::engine::nemochonk::experts::moe::emit_bf16_nk_rows;
use crate::engine::nemochonk::experts::weights::DensePrecision;
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::Node;

impl V2Steps<'_> {
    /// Sums the experts of every row, norms the sum and projects it back to the model's width.
    pub(super) fn routed_sum(&self, after: &[usize], nodes: &mut Vec<Node>) -> Result<Vec<usize>, String> {
        let (cfg, vp, sc, v2) = (self.cfg, &self.vp, &self.sc, &self.v2);
        let (rows, e, kr, d_lat) = (vp.rows, cfg.num_experts, cfg.top_k, cfg.latent_dim);
        let (s_y, s_a2) = (self.bind(sc.s_y)?, self.second_split()?);
        let (y_lat, y_lat_norm) = (self.bind(sc.y_lat)?, self.bind(sc.y_lat_norm)?);
        let l = self.launcher.launch(
            K::V2Comb2Row,
            &[
                (s_y, &[64, (s_y.bytes() / 256) as u32]),
                (v2.w2_r2_scale, &[d_lat, e]),
                (self.bind(sc.s_a)?, &[64, vp.m_total()]),
                (self.bind(sc.slot_map)?, &[4, kr, rows]),
                (self.bind(sc.rw_sorted)?, &[kr, rows]),
                (s_a2, &[256, (s_a2.bytes() / 256) as u32]),
                (v2.w2_ovf_idx, &[2, d_lat / 128, e]),
                (v2.w2_ovf_meta, &[4, v2.w2_ovf_entries]),
                (v2.w2_ovf_w, &[64, v2.w2_ovf_entries]),
                (y_lat, &[d_lat, rows]),
            ],
            &[u32::from(v2.has_ovf) | ((vp.d_exp_live / 256) << 1)],
            space_3d_balanced(d_lat / 128, rows, 1)?,
        )?;
        let summed = push(nodes, l, after.to_vec());
        let l = self.launcher.launch(
            K::GaRmsNorm,
            &[(y_lat, &[d_lat, rows]), (self.w.latent_norm_w, &[d_lat]), (y_lat_norm, &[d_lat, rows])],
            &[cfg.norm_eps.to_bits()],
            space_1d(rows)?,
        )?;
        let normed = push(nodes, l, vec![summed]);
        let to = [y_lat_norm, self.w.up_proj_w, self.bind(sc.u_routed)?];
        self.latent_product([d_lat, cfg.dim], to, self.w.up_proj_scale, [sc.up_fp8, sc.up_sx, sc.up_raw], &[normed], nodes)
    }

    /// Reads the residuals for the shared expert, unless `normed` holds them already (in FP8 with
    /// their scales, and who wrote them), and multiplies with its first matrix. Gives the scales of
    /// an FP8 input and the last nodes.
    pub(super) fn shared_first(
        &self,
        r_post_mixer: Span,
        normed: Option<(Span, Option<Span>, Vec<usize>)>,
        after: Vec<usize>,
        nodes: &mut Vec<Node>,
    ) -> Result<(Option<Span>, Vec<usize>), String> {
        let (cfg, w, sc, rows) = (self.cfg, self.w, &self.sc, self.vp.rows);
        let (d, s, d_sh) = (cfg.dim, cfg.num_streams, cfg.shared_hidden_dim);
        let sh_h = self.bind(sc.sh_h)?;
        match cfg.shared_precision {
            DensePrecision::Bf16 => {
                let (h_shared, after) = match normed {
                    Some((h_shared, _, made)) => (h_shared, made),
                    None => {
                        let h_shared = self.bind(sc.h_shared)?;
                        let l = self.launcher.launch(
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
                        (h_shared, vec![push(nodes, l, after)])
                    }
                };
                Ok((None, emit_bf16_nk_rows(rows, d, d_sh, [h_shared, w.shared_w1, sh_h], &after, nodes)?))
            }
            DensePrecision::Fp8 => {
                let (h_shared, sh_sx, after) = match normed {
                    Some((h_shared, sh_sx, made)) => (h_shared, sh_sx.ok_or("FP8 shared input without its scales")?, made),
                    None => {
                        let h_shared = self.bind(sc.h_shared)?;
                        let sh_sx = self.bind(sc.sh_sx.ok_or("FP8 v2 scratch missing sh_sx")?)?;
                        let l = self.launcher.launch(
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
                        (h_shared, sh_sx, vec![push(nodes, l, after)])
                    }
                };
                Ok((Some(sh_sx), emit_fp8_nk_rows(rows, d, d_sh, [h_shared, w.shared_w1, sh_h], &after, nodes)?))
            }
        }
    }

    /// The activation of the shared expert, whose FP8 input had the scales `sh_sx`, and its second matrix.
    pub(super) fn shared_second(&self, (sh_sx, after): (Option<Span>, Vec<usize>), nodes: &mut Vec<Node>) -> Result<Vec<usize>, String> {
        let (cfg, w, sc, rows) = (self.cfg, self.w, &self.sc, self.vp.rows);
        let (d, d_sh) = (cfg.dim, cfg.shared_hidden_dim);
        let (sh_h, sh_a, u_shared) = (self.bind(sc.sh_h)?, self.shared_activation()?, self.bind(sc.u_shared)?);
        let clamp = [cfg.clamp_scale.to_bits()];
        match cfg.shared_precision {
            DensePrecision::Bf16 => {
                let views: [(Span, &[u32]); 2] = [(sh_h, &[d_sh, rows]), (sh_a, &[d_sh, rows])];
                let l = self.launcher.launch(K::NcRelu2, &views, &clamp, space_2d(d_sh / 128, rows)?)?;
                let act = push(nodes, l, after);
                emit_bf16_nk_rows(rows, d_sh, d, [sh_a, w.shared_w2, u_shared], &[act], nodes)
            }
            DensePrecision::Fp8 => {
                let l = self.launcher.launch(
                    K::NcRelu2Fp8,
                    &[
                        (sh_h, &[d_sh, rows]),
                        (w.shared_w1_scale.ok_or("FP8 MoE missing shared_w1_scale")?, &[d_sh]),
                        (sh_sx.ok_or("FP8 shared input without its scales")?, &[64, rows]),
                        (sh_a, &[d_sh, rows]),
                        (self.bind(sc.sh_sa.ok_or("FP8 v2 scratch missing sh_sa")?)?, &[64, rows]),
                    ],
                    &clamp,
                    space_1d(rows)?,
                )?;
                let act = push(nodes, l, after);
                emit_fp8_nk_rows(rows, d_sh, d, [sh_a, w.shared_w2, u_shared], &[act], nodes)
            }
        }
    }

    /// Adds both results to the residuals.
    pub(super) fn write(&self, r_post_mixer: Span, r_out: Span, after: Vec<usize>, nodes: &mut Vec<Node>) -> Result<usize, String> {
        let (cfg, w, sc, rows) = (self.cfg, self.w, &self.sc, self.vp.rows);
        let (d, s) = (cfg.dim, cfg.num_streams);
        let (u_routed, u_shared) = (self.bind(sc.u_routed)?, self.bind(sc.u_shared)?);
        let (max_forget, space) = ([cfg.max_forget.to_bits()], space_2d(d / 128, rows)?);
        let l = match cfg.shared_precision {
            DensePrecision::Bf16 => self.launcher.launch(
                K::NcWresWrite2,
                &[
                    (r_post_mixer, &[d, s, rows]),
                    (u_routed, &[d, rows]),
                    (u_shared, &[d, rows]),
                    (w.ffn_write_logit, &[s]),
                    (w.ffn_retention_logit, &[s]),
                    (r_out, &[d, s, rows]),
                ],
                &max_forget,
                space,
            )?,
            DensePrecision::Fp8 => self.launcher.launch(
                K::NcWresWrite2S,
                &[
                    (r_post_mixer, &[d, s, rows]),
                    (u_routed, &[d, rows]),
                    (u_shared, &[d, rows]),
                    (w.shared_w2_scale.ok_or("FP8 MoE missing shared_w2_scale")?, &[d]),
                    (self.bind(sc.sh_sa.ok_or("FP8 v2 scratch missing sh_sa")?)?, &[64, rows]),
                    (w.ffn_write_logit, &[s]),
                    (w.ffn_retention_logit, &[s]),
                    (r_out, &[d, s, rows]),
                ],
                &max_forget,
                space,
            )?,
        };
        Ok(push(nodes, l, after))
    }
}

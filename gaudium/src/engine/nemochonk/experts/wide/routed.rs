//! The stages of the routed experts: unpack, first product, squared ReLU, second product.
//! Each stands alone, so that one can be exchanged behind the same [`WideMoeSchedule`].

use super::pieces::{make_compact_train, TrainOp};
use super::schedule::WideMoeSchedule;
use crate::engine::nemochonk::experts::direct_kernels::{
    space_2d, space_3d_balanced, split_mxfp4_codes, split_mxfp4_live_w1_codes,
    split_mxfp4_live_w2_codes, KernelLauncher, K, MXFP4_FAST_NORMAL_FLAG, MXFP4_MME_ZERO_FLAG,
};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::{MoeWeightSpans, SpanSlice};
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::{Node, Operation};

impl WideMoeSchedule {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_unpack_w1(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        op: TrainOp,
        bank_w1: Span,
        who_w: Span,
        paired: bool,
        deq_after: Vec<usize>,
        nodes: &mut Vec<Node>,
    ) -> Result<usize, String> {
        let plan = &self.plan;
        let (e, d_lat, d_exp_eff) = (cfg.num_experts, cfg.latent_dim, plan.d_exp);
        let nt1 = d_exp_eff / 256;
        let nblk1 = d_lat / 32;
        let hp1 = d_exp_eff / plan.p_w1;
        let flags = if self.opts.scales_normal[0] {
            MXFP4_FAST_NORMAL_FLAG | MXFP4_MME_ZERO_FLAG
        } else {
            0
        };
        let p_q = flags | plan.p_w1 | ((op.piece + 1) << 16);
        let l_deq = if let Some(live) = self.live {
            let (w1_lo, t1_lo, w1_hi, t1_hi) =
                split_mxfp4_live_w1_codes(live.w1_codes_live, d_lat, live.total_w1_tiles)?;
            launcher.launch(
                K::Mxfp4DeqW1Live,
                &[
                    (w1_lo, &[256, d_lat / 2, t1_lo]),
                    (w1_hi, &[256, d_lat / 2, t1_hi]),
                    (live.w1_scales_live, &[256, nblk1, live.total_w1_tiles]),
                    (who_w, &[plan.w_exp]),
                    (live.exp_meta, &[4, e]),
                    (bank_w1, &[hp1, d_lat, plan.w_exp, 1]),
                ],
                &[p_q],
                space_3d_balanced(nt1 / plan.p_w1, plan.w_exp, nblk1)?,
            )?
        } else {
            let (w1_lo, e1_lo, w1_hi, e1_hi) =
                split_mxfp4_codes(w.w1_codes, cfg.weights_plan.w1_extents)?;
            launcher.launch(
                K::Mxfp4DeqSel,
                &[
                    (w1_lo, &[256, d_lat / 2, nt1, e1_lo]),
                    (w1_hi, &[256, d_lat / 2, nt1, e1_hi]),
                    (w.w1_scales, &[256, nblk1, nt1, e]),
                    (who_w, &[plan.w_exp]),
                    (bank_w1, &[hp1 * if paired { 2 } else { 1 }, super::banks::pitch(bank_w1, hp1, d_lat, plan.w_exp)?, if paired { 1 } else { plan.w_exp }, 1]),
                ],
                &[p_q],
                space_3d_balanced(nt1 / plan.p_w1, plan.w_exp, nblk1)?,
            )?
        };
        let n_deq = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_deq), after: deq_after });
        Ok(n_deq)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_mme_w1(
        &self,
        op: TrainOp,
        bank_w1: Span,
        r_slice: Span,
        mme_after: Vec<usize>,
        nodes: &mut Vec<Node>,
    ) -> Result<usize, String> {
        let sc = &self.scratch_layout;
        let plan = &self.plan;
        let bind = |sl: SpanSlice| sl.bind(self.scratch);
        let (d_lat, d_exp_eff) = (plan.d_lat, plan.d_exp);
        let hp1 = d_exp_eff / plan.p_w1;
        let wave_rows = plan.wave_rows();
        let w1_stride = plan.w1_piece_bytes_per_expert() as u32;

        let xg = bind(sc.xg)?;
        let xg_wave_bytes = u64::from(wave_rows) * u64::from(d_lat) * 2;
        let xg_w = xg
            .subspan(u64::from(op.wave) * xg_wave_bytes, xg_wave_bytes)
            .map_err(|err| format!("{err}"))?;
        let h_base = bind(sc.h_bufs[op.piece as usize].ok_or("missing h_buf")?)?;
        let h_wave_bytes = u64::from(wave_rows) * u64::from(hp1) * 2;
        let h_w = if plan.layout_mode == 0 {
            h_base
                .subspan(u64::from(op.wave) * h_wave_bytes, h_wave_bytes)
                .map_err(|err| format!("{err}"))?
        } else {
            h_base
        };
        let tr = make_compact_train(
            d_lat,
            hp1,
            plan.slot_rows,
            plan.s_wave,
            xg_w,
            bank_w1,
            plan.w_exp,
            w1_stride,
            h_w,
            r_slice,
            plan.bank_in_sram,
        )?;
        let n_mme = nodes.len();
        nodes.push(Node { op: Operation::CompactMme(tr), after: mme_after });
        Ok(n_mme)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_unpack_w2(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        op: TrainOp,
        bank_w2: Span,
        who_w: Span,
        paired: bool,
        deq_after: Vec<usize>,
        nodes: &mut Vec<Node>,
    ) -> Result<usize, String> {
        let plan = &self.plan;
        let (e, d_lat, d_exp_orig, d_exp_eff) =
            (cfg.num_experts, cfg.latent_dim, cfg.expert_hidden_dim, plan.d_exp);
        let nt2 = d_lat / 256;
        let nblk2 = d_exp_orig / 32;
        let hp2 = d_lat / plan.p_w2;
        let flags = if self.opts.scales_normal[1] {
            MXFP4_FAST_NORMAL_FLAG | MXFP4_MME_ZERO_FLAG
        } else {
            0
        };
        let p_q = flags | plan.p_w2 | ((op.piece + 1) << 16);
        let l_deq = if let Some(live) = self.live {
            let (w2_lo, nt_lo, w2_hi, nt_hi) =
                split_mxfp4_live_w2_codes(live.w2_codes_live, nt2, live.total_w2_pairs)?;
            launcher.launch(
                K::Mxfp4DeqW2Live,
                &[
                    (w2_lo, &[256, live.total_w2_pairs, nt_lo]),
                    (w2_hi, &[256, live.total_w2_pairs, nt_hi]),
                    (live.w2_scales, &[256, nblk2, nt2, e]),
                    (who_w, &[plan.w_exp]),
                    (live.exp_meta, &[4, e]),
                    (live.blk_off, &[nblk2 + 1, e]),
                    (bank_w2, &[hp2, d_exp_eff, plan.w_exp, 1]),
                ],
                &[p_q],
                space_3d_balanced(nt2 / plan.p_w2, plan.w_exp, nblk2)?,
            )?
        } else {
            let (w2_lo, e2_lo, w2_hi, e2_hi) =
                split_mxfp4_codes(w.w2_codes, cfg.weights_plan.w2_extents)?;
            launcher.launch(
                K::Mxfp4DeqSel,
                &[
                    (w2_lo, &[256, d_exp_orig / 2, nt2, e2_lo]),
                    (w2_hi, &[256, d_exp_orig / 2, nt2, e2_hi]),
                    (w.w2_scales, &[256, nblk2, nt2, e]),
                    (who_w, &[plan.w_exp]),
                    (bank_w2, &[hp2 * if paired { 2 } else { 1 }, super::banks::pitch(bank_w2, hp2, d_exp_eff, plan.w_exp)?, if paired { 1 } else { plan.w_exp }, 1]),
                ],
                &[p_q],
                space_3d_balanced(nt2 / plan.p_w2, plan.w_exp, nblk2)?,
            )?
        };
        let n_deq = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l_deq), after: deq_after });
        Ok(n_deq)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_mme_w2(
        &self,
        op: TrainOp,
        bank_w2: Span,
        r_slice: Span,
        mme_after: Vec<usize>,
        nodes: &mut Vec<Node>,
    ) -> Result<usize, String> {
        let sc = &self.scratch_layout;
        let plan = &self.plan;
        let bind = |sl: SpanSlice| sl.bind(self.scratch);
        let (d_lat, d_exp_eff) = (plan.d_lat, plan.d_exp);
        let hp2 = d_lat / plan.p_w2;
        let wave_rows = plan.wave_rows();
        let pooled = plan.pooled_rows();
        let w2_stride = plan.w2_piece_bytes_per_expert() as u32;

        let act_base = bind(sc.act_buf)?;
        let act_wave_bytes = u64::from(wave_rows) * u64::from(d_exp_eff) * 2;
        let act_w = if plan.layout_mode == 0 {
            act_base
                .subspan(u64::from(op.wave) * act_wave_bytes, act_wave_bytes)
                .map_err(|err| format!("{err}"))?
        } else {
            act_base
        };
        let yb = bind(sc.yb)?;
        let yb_piece_total_bytes = u64::from(pooled) * u64::from(hp2) * 2;
        let yb_wave_piece_bytes = u64::from(wave_rows) * u64::from(hp2) * 2;
        let yb_w = yb
            .subspan(
                u64::from(op.piece) * yb_piece_total_bytes
                    + u64::from(op.wave) * yb_wave_piece_bytes,
                yb_wave_piece_bytes,
            )
            .map_err(|err| format!("{err}"))?;
        let tr = make_compact_train(
            d_exp_eff,
            hp2,
            plan.slot_rows,
            plan.s_wave,
            act_w,
            bank_w2,
            plan.w_exp,
            w2_stride,
            yb_w,
            r_slice,
            plan.bank_in_sram,
        )?;
        let n_mme = nodes.len();
        nodes.push(Node { op: Operation::CompactMme(tr), after: mme_after });
        Ok(n_mme)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn emit_train_op(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        w: &MoeWeightSpans,
        op: TrainOp,
        bank: Span,
        deq_extra: &[usize],
        mme_extra: &[usize],
        prev_mme: Option<usize>,
        nodes: &mut Vec<Node>,
    ) -> Result<usize, String> {
        let sc = &self.scratch_layout;
        let plan = &self.plan;
        let who = sc.who.bind(self.scratch)?;
        let who_w = who
            .subspan(u64::from(op.wave) * 128, u64::from(plan.w_exp) * 4)
            .map_err(|err| format!("{err}"))?;
        let r_slice = self
            .routed_span
            .subspan(u64::from(op.route_word_off) * 4, u64::from(plan.s_wave) * 4)
            .map_err(|err| format!("{err}"))?;
        // `deq` only depends on `n_plan` (index 0 of `deq_extra` when present).
        let deq_after: Vec<usize> = deq_extra.first().copied().into_iter().collect();

        if !op.is_w2 {
            let bank_w1 = bank
                .subspan(0, u64::from(plan.w_exp) * plan.w1_piece_bytes_per_expert())
                .map_err(|err| format!("bank_w1 subspan: {err}"))?;
            let n_deq =
                self.emit_unpack_w1(launcher, cfg, w, op, bank_w1, who_w, false, deq_after, nodes)?;
            let mut mme_after = vec![n_deq];
            mme_after.extend_from_slice(mme_extra);
            if let Some(pm) = prev_mme {
                mme_after.push(pm);
            }
            self.emit_mme_w1(op, bank_w1, r_slice, mme_after, nodes)
        } else {
            let bank_w2 = bank
                .subspan(0, u64::from(plan.w_exp) * plan.w2_piece_bytes_per_expert())
                .map_err(|err| format!("bank_w2 subspan: {err}"))?;
            let n_deq =
                self.emit_unpack_w2(launcher, cfg, w, op, bank_w2, who_w, false, deq_after, nodes)?;
            let mut mme_after = vec![n_deq];
            mme_after.extend_from_slice(mme_extra);
            if let Some(pm) = prev_mme {
                mme_after.push(pm);
            }
            self.emit_mme_w2(op, bank_w2, r_slice, mme_after, nodes)
        }
    }

    pub(super) fn emit_relu(
        &self,
        launcher: &dyn KernelLauncher,
        cfg: &MoeBlockConfig,
        deps: &[usize],
        nodes: &mut Vec<Node>,
    ) -> Result<usize, String> {
        let sc = &self.scratch_layout;
        let plan = &self.plan;
        let bind = |sl: SpanSlice| sl.bind(self.scratch);
        let d_exp = plan.d_exp;
        let hp1 = d_exp / plan.p_w1;
        let r_rows = if plan.layout_mode == 0 { plan.pooled_rows() } else { plan.wave_rows() };
        let act_dst = bind(sc.act_buf)?;
        let l = if plan.p_w1 == 1 {
            let h0 = bind(sc.h_bufs[0].ok_or("missing h_buf0")?)?;
            launcher.launch(
                K::NcRelu2,
                &[(h0, &[d_exp, r_rows]), (act_dst, &[d_exp, r_rows])],
                &[cfg.clamp_scale.to_bits()],
                space_2d(d_exp / 128, r_rows)?,
            )?
        } else {
            let h0 = bind(sc.h_bufs[0].ok_or("missing h_buf0")?)?;
            let h1 = bind(sc.h_bufs[1].ok_or("missing h_buf1")?)?;
            launcher.launch(
                K::NcRelu2P2,
                &[(h0, &[hp1, r_rows]), (h1, &[hp1, r_rows]), (act_dst, &[d_exp, r_rows])],
                &[cfg.clamp_scale.to_bits()],
                space_2d(d_exp / 128, r_rows)?,
            )?
        };
        let idx = nodes.len();
        nodes.push(Node { op: Operation::Tpc(l), after: deps.to_vec() });
        Ok(idx)
    }
}

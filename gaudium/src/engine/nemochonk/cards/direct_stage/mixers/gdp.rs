//! The GDP recurrence of a trunk block, step by step.

use super::*;
use crate::engine::nemochonk::cards::fp8_linear::{
    emit_fp8_linear_bf16, emit_fp8_linear_from_quant, emit_quant_bf16_row,
};
use crate::engine::nemochonk::experts::weights::DensePrecision;

impl DirectStageBackend {
    /// Executes one GDP mixer sublayer (`block_in -> post_mixer`) for `sub_rows` tokens starting
    /// at `cur_pos`. Automatically chooses the chunk-16 wide MME path (`GdpTile`) on 16-aligned
    /// wide tiles, exact two-sided `gdp_preps + gdp_grid` on speculative verify steps, and
    /// Executes one GDP (`M`) mixer sublayer (`block_in -> post_mixer`). Supports arbitrary
    /// `(cur_pos, sub_rows)` up to `STAGE_MAX_WIDE_SUB_ROWS` (`1,024`) with full-tile projections,
    /// `<= 256`-row `GdpTile` sub-tiling (including single-DAG padded `GdpTileEnd` for prompts like
    /// `T = 27`), automatic MME/TPC overlap via [`gdp_dag_predecessors`], exact `gdp_preps +
    /// gdp_grid(SLOTS=2)` on speculative rollback verification, and zero-copy state/conv ping-pong.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine::nemochonk::cards::direct_stage) fn run_gdp_mixer(
        &mut self,
        lane: usize,
        block_idx: usize,
        gp: &GdpWeightsPlan,
        mixer_slice_offset: u64,
        cur_pos: u64,
        sub_rows: u32,
        snapshot_for_rollback: bool,
        block_in: Span,
        post_mixer: Span,
        work_base: Span,
    ) -> Result<(), String> {
        let base = self.arena_base()?;
        let gw = gp.bind(base.subspan(mixer_slice_offset, gp.total_bytes).map_err(|e| e.to_string())?)?;
        let gdp_idx = *self
            .gdp_index_of_block
            .get(&block_idx)
            .ok_or_else(|| format!("missing GDP state index for block {block_idx}"))?;
        let bound_lane = self.bound_lane(lane)?;
        let bg = bound_lane.gdp[gdp_idx];
        let conv_side = bg.conv_side();
        let conv_slot_in = self.lane_states[lane].conv_slot[gdp_idx];
        let next_side_base = if conv_side > 0 {
            if conv_slot_in < conv_side { conv_side } else { 0 }
        } else {
            0
        };

        let d = self.spec.dim as u32;
        let s = self.spec.wide_residual.num_residuals as u32;
        let norm_eps = self.spec.norm_eps as f32;
        let max_forget = self.spec.wide_residual.max_forget as f32;
        let h = self.gdp_geom.heads;
        let conv_dim = self.gdp_geom.conv_channels;
        let out_dim = h * GDP_DV;

        if snapshot_for_rollback {
            if sub_rows > GDP_CHUNK_TOKENS {
                return Err(format!(
                    "GDP rollback verify rows {sub_rows} > GDP_CHUNK_TOKENS {GDP_CHUNK_TOKENS}"
                ));
            }
            if conv_side < sub_rows {
                return Err(format!(
                    "GDP rollback verify rows {sub_rows} > conv_side {conv_side} (raise max_step_rows)"
                ));
            }
        }

        let can_pad_tile = !snapshot_for_rollback
            && bg.slots == 2
            && bg.kp.is_some()
            && bg.p.is_some();
        let subchunks = if snapshot_for_rollback {
            vec![GdpSubChunk::Grid {
                off: 0,
                pos: cur_pos,
                rows: sub_rows,
            }]
        } else {
            plan_gdp_subchunks(self.gdp_geom, cur_pos, sub_rows, can_pad_tile)
        };
        let alloc_rows = gdp_subchunks_alloc_rows(&subchunks, sub_rows);

        let mut sc = ScratchBump::new(work_base);
        let s_slot_gate = sc.alloc(8)?; // [2] i32
        let s_slot_full = sc.alloc(8)?; // [2] i32
        let s_slot_pad = sc.alloc(8)?; // [2] i32
        let s_cur = sc.alloc(8)?; // [2] i32
        let s_val = sc.alloc(8)?; // [2] i32
        let s_h = sc.take(d, sub_rows, 2)?;
        let s_qkv = sc.take(conv_dim, alloc_rows, 2)?;
        let s_z = sc.take(out_dim, sub_rows, 2)?;
        let s_dec = sc.take(gp.decay_pad_rows, alloc_rows, 2)?;
        let s_beta_in = sc.take(gp.beta_pad_rows, alloc_rows, 2)?;
        let s_eg = sc.take(64, alloc_rows, 4)?;
        let s_beta = sc.take(64, GDP_HOUSEHOLDER * alloc_rows, 4)?;
        let s_o = sc.take(GDP_DV, h * alloc_rows, 4)?;
        let s_core = sc.take(out_dim, sub_rows, 2)?;
        let s_u = sc.take(d, sub_rows, 2)?;
        let post_io_sc = sc;

        let s_qkv_real = s_qkv
            .subspan(0, u64::from(conv_dim) * u64::from(sub_rows) * 2)
            .map_err(|e| e.to_string())?;
        let s_dec_real = s_dec
            .subspan(0, u64::from(gp.decay_pad_rows) * u64::from(sub_rows) * 2)
            .map_err(|e| e.to_string())?;
        let s_beta_in_real = s_beta_in
            .subspan(0, u64::from(gp.beta_pad_rows) * u64::from(sub_rows) * 2)
            .map_err(|e| e.to_string())?;
        let s_o_real = s_o
            .subspan(0, u64::from(out_dim) * u64::from(sub_rows) * 4)
            .map_err(|e| e.to_string())?;

        // Pre-allocate FP8 projection scratch outside `run_compute_dag` closures so retries stay pure.
        let fp8_in = if gp.proj_precision == DensePrecision::Fp8 {
            let mut fsc = post_io_sc;
            Some((
                fsc.take(d, sub_rows, 1)?,
                fsc.take(64, sub_rows, 4)?,
                fsc.take(conv_dim, sub_rows, 2)?,
                fsc.take(out_dim, sub_rows, 2)?,
                gw.wqkv_scale.ok_or("FP8 GDP missing wqkv_scale")?,
                gw.wo_gate_scale.ok_or("FP8 GDP missing wo_gate_scale")?,
            ))
        } else {
            None
        };

        // Step 1: wide-read + RMSNorm + projections (`wqkv`, `wo_gate` in BF16 or FP8; `decay`/`beta` in BF16).
        self.run_compute_dag(&[], |b, bank| {
            let launcher = BankLauncher { binder: b, bank };
            let mut nodes = Vec::new();
            let n_rn = emit_wres_read_norm(
                &launcher,
                d,
                s,
                sub_rows,
                norm_eps,
                block_in,
                gw.mixer_read_logit,
                gw.mixer_norm_w,
                s_h,
                &[],
                &mut nodes,
            )?;
            if let Some((x_fp8, row_scale, raw_qkv, raw_z, wqkv_sc, wog_sc)) = fp8_in {
                let n_q = emit_quant_bf16_row(&launcher, sub_rows, d, s_h, x_fp8, row_scale, &[n_rn], &mut nodes)?;
                let _ = emit_fp8_linear_from_quant(&launcher, sub_rows, d, conv_dim, x_fp8, row_scale, gw.wqkv, wqkv_sc, raw_qkv, s_qkv_real, &[n_q], &mut nodes)?;
                let _ = emit_fp8_linear_from_quant(&launcher, sub_rows, d, out_dim, x_fp8, row_scale, gw.wo_gate, wog_sc, raw_z, s_z, &[n_q], &mut nodes)?;
            } else {
                let _ = emit_bf16_nk_rows(
                    sub_rows,
                    d,
                    conv_dim,
                    [s_h, gw.wqkv, s_qkv_real],
                    &[n_rn],
                    &mut nodes,
                )?;
                let _ = emit_bf16_nk_rows(
                    sub_rows,
                    d,
                    out_dim,
                    [s_h, gw.wo_gate, s_z],
                    &[n_rn],
                    &mut nodes,
                )?;
            }
            let _ = emit_bf16_nk_rows(
                sub_rows,
                d,
                gp.decay_pad_rows,
                [s_h, gw.w_decay_pad, s_dec_real],
                &[n_rn],
                &mut nodes,
            )?;
            let _ = emit_bf16_nk_rows(
                sub_rows,
                d,
                gp.beta_pad_rows,
                [s_h, gw.w_beta_pad, s_beta_in_real],
                &[n_rn],
                &mut nodes,
            )?;
            Ok(nodes)
        })?;

        self.upload_u32s(s_val, &[0, 0])?;

        // Exact speculative rollback path (`gdp_preps + gdp_grid(SLOTS=2)`), kept untouched.
        if snapshot_for_rollback {
            let kp = bg
                .kp
                .ok_or_else(|| format!("GDP block {block_idx} missing grid kp buffer"))?;
            let p = bg
                .p
                .ok_or_else(|| format!("GDP block {block_idx} missing grid p buffer"))?;
            self.upload_u32s(s_slot_full, &[conv_slot_in, 0])?;
            self.upload_u32s(s_cur, &[cur_pos as u32, 0])?;

            let s_q = sc.take(GDP_DK, h * sub_rows, 4)?;
            let s_k = sc.take(GDP_DK, GDP_HOUSEHOLDER * h * sub_rows, 4)?;
            let s_v = sc.take(GDP_DV, GDP_HOUSEHOLDER * h * sub_rows, 4)?;
            let gdp_steps = vec![
                lower_gate_strided(
                    self.gdp_geom,
                    sub_rows,
                    gp.decay_pad_rows,
                    gp.beta_pad_rows,
                    s_dec_real,
                    s_beta_in_real,
                    gw.a_log,
                    gw.dt_bias,
                    s_slot_full,
                    s_eg,
                    s_beta,
                )
                .map_err(|e| e.to_string())?,
                lower_preps(
                    self.gdp_geom,
                    sub_rows,
                    conv_side,
                    s_qkv_real,
                    gw.conv_w,
                    s_slot_full,
                    s_q,
                    s_k,
                    s_v,
                    bg.conv,
                )
                .map_err(|e| e.to_string())?,
                lower_grid(
                    self.gdp_geom,
                    sub_rows,
                    1,
                    bg.slots,
                    s_q,
                    s_k,
                    s_v,
                    s_eg,
                    s_beta,
                    s_cur.subspan(0, 4).map_err(|e| e.to_string())?,
                    s_val.subspan(0, 4).map_err(|e| e.to_string())?,
                    bg.state,
                    kp,
                    p,
                    s_o_real,
                )
                .map_err(|e| e.to_string())?,
                lower_post(
                    self.gdp_geom,
                    sub_rows,
                    out_dim,
                    0,
                    s_o_real,
                    s_z,
                    gw.o_norm,
                    s_core,
                )
                .map_err(|e| e.to_string())?,
            ];
            self.ensure_gdp_steps_staged(&gdp_steps)?;
            let preds = gdp_dag_predecessors(&gdp_steps, &[]).map_err(|e| e.to_string())?;
            let reuse_spans = [bg.conv, bg.state, kp, p];
            self.run_compute_dag(&reuse_spans, |b, bank| {
                let mut nodes = Vec::with_capacity(gdp_steps.len());
                for (i, step) in gdp_steps.iter().enumerate() {
                    let op = match step {
                        GdpStep::Product(op) => op.clone(),
                        GdpStep::Kernel(pk, tensors, scalars) => {
                            Operation::Tpc(bank.launch_pinned(b, pk, tensors, scalars)?)
                        }
                    };
                    nodes.push(Node {
                        op,
                        after: preds[i].clone(),
                    });
                }
                Ok(nodes)
            })?;
            if let Some(snap) = self.lane_states[lane].rollback_snap.as_mut() {
                if gdp_idx < snap.wrote_side_base.len() {
                    snap.wrote_side_base[gdp_idx] = next_side_base;
                }
            }
            self.lane_states[lane].conv_slot[gdp_idx] = next_side_base + sub_rows - 1;
        } else {
            // Non-rollback path: sub-tile recurrence core in <= 256-row chunks with ping-pong
            // conv/state buffers and zero EDMA copy-backs for T=27, 512, 1,024.
            self.upload_u32s(
                s_slot_gate,
                &[0, if alloc_rows > sub_rows { sub_rows } else { 0 }],
            )?;
            self.upload_u32s(s_slot_full, &[0, 0])?;
            if let Some(&GdpSubChunk::WidePadded { valid_rows, .. }) = subchunks.last() {
                self.upload_u32s(s_slot_pad, &[0, valid_rows])?;
            }

            let cs0 = bg.conv_slot(0).map_err(|e| e.to_string())?;
            let cs_slots: [(Span, u32); 2] = if conv_side > 0 {
                [
                    (
                        bg.conv_slot(conv_slot_in).map_err(|e| e.to_string())?,
                        conv_slot_in,
                    ),
                    (
                        bg.conv_slot(next_side_base).map_err(|e| e.to_string())?,
                        next_side_base,
                    ),
                ]
            } else {
                let cs_tmp = sc.alloc(cs0.bytes())?;
                [(cs0, 0), (cs_tmp, 1)]
            };
            let s_state_tmp = if subchunks
                .iter()
                .any(|c| !matches!(c, GdpSubChunk::Grid { .. }))
            {
                let sb = bg.state_slot(0).map_err(|e| e.to_string())?.bytes();
                Some(sc.alloc(sb)?)
            } else {
                None
            };
            let loop_sc_mark = sc;

            let qkv_row_b = u64::from(conv_dim) * 2;
            let eg_row_b = 64 * 4;
            let beta_row_b = 64 * u64::from(GDP_HOUSEHOLDER) * 4;
            let o_row_b = u64::from(out_dim) * 4;
            let z_row_b = u64::from(out_dim) * 2;

            let mut cs_parity = 0usize;
            let mut live_tmp_state: Option<(Span, u32)> = None;

            for (ci, &chunk) in subchunks.iter().enumerate() {
                let is_first = ci == 0;
                let cs_in = cs_slots[cs_parity].0;
                let cs_out = cs_slots[1 - cs_parity].0;
                let mut sub_sc = loop_sc_mark;
                let mut gdp_steps = Vec::new();
                let mut reuse_spans = Vec::new();

                if is_first {
                    gdp_steps.push(
                        lower_gate_strided(
                            self.gdp_geom,
                            alloc_rows,
                            gp.decay_pad_rows,
                            gp.beta_pad_rows,
                            s_dec,
                            s_beta_in,
                            gw.a_log,
                            gw.dt_bias,
                            s_slot_gate,
                            s_eg,
                            s_beta,
                        )
                        .map_err(|e| e.to_string())?,
                    );
                }

                let (post_off, post_rows) = match chunk {
                    GdpSubChunk::Grid { off, rows, .. }
                    | GdpSubChunk::WideFull { off, rows, .. }
                    | GdpSubChunk::WidePadded {
                        off,
                        valid_rows: rows,
                        ..
                    } => (off, rows),
                };

                match chunk {
                    GdpSubChunk::Grid { off, pos, rows } => {
                        if let Some((tmp, dst_idx)) = live_tmp_state.take() {
                            let dst_s = bg.state_slot(dst_idx).map_err(|e| e.to_string())?;
                            self.run_edma_dag(|| {
                                let edma = EdmaTransfer::linear(
                                    tmp,
                                    dst_s,
                                    u32::try_from(tmp.bytes())
                                        .map_err(|_| "GDP state copy bytes overflow")?,
                                    Element::F32,
                                )
                                .map_err(|e| format!("GDP state EDMA: {e:?}"))?;
                                Ok(vec![Node {
                                    op: Operation::Edma(edma),
                                    after: vec![],
                                }])
                            })?;
                        }
                        self.upload_u32s(s_cur, &[pos as u32, 0])?;
                        let off_u = u64::from(off);
                        let r_u = u64::from(rows);
                        let qkv_sub = s_qkv
                            .subspan(off_u * qkv_row_b, r_u * qkv_row_b)
                            .map_err(|e| e.to_string())?;
                        let eg_sub = s_eg
                            .subspan(off_u * eg_row_b, r_u * eg_row_b)
                            .map_err(|e| e.to_string())?;
                        let beta_sub = s_beta
                            .subspan(off_u * beta_row_b, r_u * beta_row_b)
                            .map_err(|e| e.to_string())?;
                        let o_sub = s_o
                            .subspan(off_u * o_row_b, r_u * o_row_b)
                            .map_err(|e| e.to_string())?;

                        let s_q = sub_sc.take(GDP_DK, h * rows, 4)?;
                        let s_k = sub_sc.take(GDP_DK, GDP_HOUSEHOLDER * h * rows, 4)?;
                        let s_v = sub_sc.take(GDP_DV, GDP_HOUSEHOLDER * h * rows, 4)?;
                        let kp = bg
                            .kp
                            .ok_or_else(|| format!("GDP block {block_idx} missing grid kp buffer"))?;
                        let p = bg
                            .p
                            .ok_or_else(|| format!("GDP block {block_idx} missing grid p buffer"))?;

                        gdp_steps.push(
                            lower_prep(
                                self.gdp_geom,
                                rows,
                                qkv_sub,
                                gw.conv_w,
                                cs_in,
                                s_slot_full,
                                s_q,
                                s_k,
                                s_v,
                                cs_out,
                            )
                            .map_err(|e| e.to_string())?,
                        );
                        gdp_steps.push(
                            lower_grid(
                                self.gdp_geom,
                                rows,
                                1,
                                bg.slots,
                                s_q,
                                s_k,
                                s_v,
                                eg_sub,
                                beta_sub,
                                s_cur.subspan(0, 4).map_err(|e| e.to_string())?,
                                s_val.subspan(0, 4).map_err(|e| e.to_string())?,
                                bg.state,
                                kp,
                                p,
                                o_sub,
                            )
                            .map_err(|e| e.to_string())?,
                        );
                        reuse_spans.extend([bg.state, kp, p]);
                    }
                    GdpSubChunk::WideFull { off, pos, rows }
                    | GdpSubChunk::WidePadded {
                        off,
                        pos,
                        valid_rows: rows,
                        ..
                    } => {
                        let (tile_rows, is_pad) = match chunk {
                            GdpSubChunk::WideFull { rows, .. } => (rows, false),
                            GdpSubChunk::WidePadded { padded_rows, .. } => (padded_rows, true),
                            GdpSubChunk::Grid { .. } => unreachable!(),
                        };
                        let chunks = tile_rows / GDP_CHUNK_TOKENS;
                        let off_u = u64::from(off);
                        let tr_u = u64::from(tile_rows);
                        let qkv_sub = s_qkv
                            .subspan(off_u * qkv_row_b, tr_u * qkv_row_b)
                            .map_err(|e| e.to_string())?;
                        let eg_sub = s_eg
                            .subspan(off_u * eg_row_b, tr_u * eg_row_b)
                            .map_err(|e| e.to_string())?;
                        let beta_sub = s_beta
                            .subspan(off_u * beta_row_b, tr_u * beta_row_b)
                            .map_err(|e| e.to_string())?;
                        let o_sub = s_o
                            .subspan(off_u * o_row_b, tr_u * o_row_b)
                            .map_err(|e| e.to_string())?;

                        let s_prep_y = sub_sc.take(GDP_DK, tile_rows * 4 * h, 4)?;
                        let s_kq = sub_sc.take(GDP_DK, 64 * h * chunks, 4)?;
                        let s_vj = sub_sc.take(GDP_DV, 64 * h * chunks, 4)?;
                        let tile = GdpTile::new(self.gdp_geom, tile_rows)
                            .map_err(|e| e.to_string())?
                            .apart();
                        let s_tile_work = sub_sc.alloc(tile.work_bytes())?;

                        let c0 =
                            ((pos / u64::from(GDP_CHUNK_TOKENS)) % u64::from(bg.slots)) as u32;
                        let c1 = (((pos + u64::from(rows)) / u64::from(GDP_CHUNK_TOKENS))
                            % u64::from(bg.slots)) as u32;
                        let s_from = match live_tmp_state.take() {
                            Some((tmp, _)) => tmp,
                            None => bg.state_slot(c0).map_err(|e| e.to_string())?,
                        };
                        let s_dest = bg.state_slot(c1).map_err(|e| e.to_string())?;
                        let s_to = if s_from.address() == s_dest.address() {
                            let tmp = s_state_tmp.ok_or("missing GDP state ping-pong buffer")?;
                            live_tmp_state = Some((tmp, c1));
                            tmp
                        } else {
                            s_dest
                        };
                        let slot_sp = if is_pad { s_slot_pad } else { s_slot_full };
                        let end = if is_pad {
                            let kp = bg
                                .kp
                                .ok_or_else(|| format!("GDP block {block_idx} missing kp buffer"))?;
                            let p = bg
                                .p
                                .ok_or_else(|| format!("GDP block {block_idx} missing p buffer"))?;
                            Some(GdpTileEnd {
                                slot: s_slot_pad,
                                kp,
                                p,
                            })
                        } else {
                            None
                        };

                        gdp_steps.extend(
                            lower_prepj_wide(
                                self.gdp_geom,
                                tile_rows,
                                qkv_sub,
                                gw.conv_w,
                                cs_in,
                                slot_sp,
                                s_prep_y,
                                s_kq,
                                s_vj,
                                cs_out,
                            )
                            .map_err(|e| e.to_string())?,
                        );
                        gdp_steps.extend(
                            tile.lower(
                                &GdpTileLayer {
                                    kq: s_kq,
                                    v: s_vj,
                                    eg: eg_sub,
                                    beta: beta_sub,
                                    from: s_from,
                                    to: s_to,
                                    o: o_sub,
                                    end,
                                },
                                s_tile_work,
                            )
                            .map_err(|e| e.to_string())?,
                        );
                    }
                }

                gdp_steps.push(
                    lower_post(
                        self.gdp_geom,
                        post_rows,
                        out_dim,
                        0,
                        s_o.subspan(u64::from(post_off) * o_row_b, u64::from(post_rows) * o_row_b)
                            .map_err(|e| e.to_string())?,
                        s_z.subspan(u64::from(post_off) * z_row_b, u64::from(post_rows) * z_row_b)
                            .map_err(|e| e.to_string())?,
                        gw.o_norm,
                        s_core
                            .subspan(u64::from(post_off) * z_row_b, u64::from(post_rows) * z_row_b)
                            .map_err(|e| e.to_string())?,
                    )
                    .map_err(|e| e.to_string())?,
                );

                self.ensure_gdp_steps_staged(&gdp_steps)?;
                let preds = gdp_dag_predecessors(&gdp_steps, &[]).map_err(|e| e.to_string())?;
                self.run_compute_dag(&reuse_spans, |b, bank| {
                    let mut nodes = Vec::with_capacity(gdp_steps.len());
                    for (i, step) in gdp_steps.iter().enumerate() {
                        let op = match step {
                            GdpStep::Product(op) => op.clone(),
                            GdpStep::Kernel(pk, tensors, scalars) => {
                                Operation::Tpc(bank.launch_pinned(b, pk, tensors, scalars)?)
                            }
                        };
                        nodes.push(Node {
                            op,
                            after: preds[i].clone(),
                        });
                    }
                    Ok(nodes)
                })?;
                cs_parity ^= 1;
            }

            let need_state_copy_back = match live_tmp_state {
                Some((tmp, c1)) => Some((tmp, bg.state_slot(c1).map_err(|e| e.to_string())?)),
                None => None,
            };
            let need_conv_copy_back = conv_side == 0 && cs_parity == 1;
            if need_state_copy_back.is_some() || need_conv_copy_back {
                self.run_edma_dag(|| {
                    let mut nodes = Vec::with_capacity(2);
                    if let Some((src_s, dst_s)) = need_state_copy_back {
                        let edma = EdmaTransfer::linear(
                            src_s,
                            dst_s,
                            u32::try_from(src_s.bytes())
                                .map_err(|_| "GDP state copy bytes overflow")?,
                            Element::F32,
                        )
                        .map_err(|e| format!("GDP state EDMA: {e:?}"))?;
                        nodes.push(Node {
                            op: Operation::Edma(edma),
                            after: vec![],
                        });
                    }
                    if need_conv_copy_back {
                        let src_c = cs_slots[1].0;
                        let edma = EdmaTransfer::linear(
                            src_c,
                            cs0,
                            u32::try_from(src_c.bytes())
                                .map_err(|_| "GDP conv copy bytes overflow")?,
                            Element::F32,
                        )
                        .map_err(|e| format!("GDP conv EDMA: {e:?}"))?;
                        nodes.push(Node {
                            op: Operation::Edma(edma),
                            after: vec![],
                        });
                    }
                    Ok(nodes)
                })?;
            }
            if conv_side > 0 {
                self.lane_states[lane].conv_slot[gdp_idx] = cs_slots[cs_parity].1;
            }
        }

        // Step 3: output projection `wo` + wide-residual write -> `post_mixer`.
        let fp8_wo = if gp.proj_precision == DensePrecision::Fp8 {
            let mut fsc = post_io_sc;
            Some((
                fsc.take(out_dim, sub_rows, 1)?,
                fsc.take(64, sub_rows, 4)?,
                fsc.take(d, sub_rows, 2)?,
                gw.wo_scale.ok_or("FP8 GDP missing wo_scale")?,
            ))
        } else {
            None
        };
        self.run_compute_dag(&[], |b, bank| {
            let launcher = BankLauncher { binder: b, bank };
            let mut nodes = Vec::new();
            let n_wo = if let Some((x_fp8, row_scale, raw_tmp, wo_sc)) = fp8_wo {
                emit_fp8_linear_bf16(
                    &launcher, sub_rows, out_dim, d, s_core, gw.wo, wo_sc, x_fp8, row_scale,
                    raw_tmp, s_u, &[], &mut nodes,
                )?
            } else {
                emit_bf16_nk_rows(sub_rows, out_dim, d, [s_core, gw.wo, s_u], &[], &mut nodes)?
            };
            let _ = emit_wres_write(
                &launcher,
                d,
                s,
                sub_rows,
                max_forget,
                block_in,
                s_u,
                gw.mixer_write_logit,
                gw.mixer_retention_logit,
                post_mixer,
                &n_wo,
                &mut nodes,
            )?;
            Ok(nodes)
        })
    }
}

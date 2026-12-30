//! The sparse attention of a trunk block and of the drafter, step by step.

use super::*;
use crate::engine::nemochonk::cards::fp8_linear::{
    emit_fp8_linear_bf16, emit_fp8_linear_from_quant, emit_quant_bf16_row,
};
use crate::engine::nemochonk::experts::weights::DensePrecision;

impl DirectStageBackend {
    /// Executes one Sparse MQA (`*`) attention core (`h_in [D, rows] -> u_out [D, rows]`) for
    /// either a trunk `*` block or a single-stream MTP layer. Supports both single-stage
    /// (`<= 65,536`) and two-stage (`<= 1,048,576`) 1M lightning indexer scans.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine::nemochonk::cards::direct_stage) fn run_sparse_mqa_core(
        &mut self,
        source: Option<(usize, usize)>,
        geom: DsaGeometry,
        sp: &SparseMqaWeightsPlan,
        mixer_base_offset: u64,
        cache: DsaLayerCache,
        cur_pos: u64,
        sub_rows: u32,
        h_in: Span,
        u_out: Span,
        out_pos_span: Span,
        reuse_out_pos: bool,
        work_base: Span,
    ) -> Result<(), String> {
        let base = self.arena_base()?;
        let sw = sp.bind(
            base.subspan(mixer_base_offset, sp.total_bytes)
                .map_err(|e| e.to_string())?,
        )?;
        let d = geom.dim;
        let h_q = geom.q_heads;
        let h_idx = geom.idx_heads;
        let active_keys = ((cur_pos + u64::from(sub_rows)) as u32)
            .next_multiple_of(128)
            .min(cache.max_len);

        let mut sc = ScratchBump::new(work_base);
        let s_cur = sc.alloc(4)?;
        self.upload_i32s(s_cur, &[cur_pos as i32])?;

        // 1. Lightning Indexer (skipped for Shared blocks, which reuse `out_pos_span`).
        if !reuse_out_pos {
            let idx_p = sp
                .indexer
                .as_ref()
                .ok_or("Full Sparse MQA block missing IndexerWeightsPlan")?;
            let idx_w = sw
                .indexer
                .ok_or("Full Sparse MQA block missing IndexerWeightSpans")?;

            let s_qin = sc.take(d, sub_rows, 2)?;
            let s_iq_raw = sc.take(h_idx * DSA_IDX_HEAD_DIM, sub_rows, 2)?;
            let s_ik_raw = sc.take(DSA_IDX_HEAD_DIM, sub_rows, 2)?;
            let s_iw_raw = sc.take(idx_p.weights_proj_pad_rows, sub_rows, 2)?;
            let q_el = if geom.is_fp8_indexer() { 1u64 } else { 2u64 };
            let s_iq = sc.take(DSA_IDX_HEAD_DIM, h_idx * sub_rows, q_el)?;
            let s_weff = sc.take(64, sub_rows, 4)?;

            let mut idx_prep_steps = vec![lower_layernorm(
                geom,
                sub_rows,
                h_in,
                idx_w.q_input_norm_w,
                idx_w.q_input_norm_b,
                s_qin,
            )
            .map_err(|e| e.to_string())?];
            // MME projections for indexer Q/K/W.
            let mut mme_nodes = Vec::new();
            let _ = emit_bf16_nk_rows(
                sub_rows,
                d,
                h_idx * DSA_IDX_HEAD_DIM,
                [s_qin, idx_w.wq_b, s_iq_raw],
                &[],
                &mut mme_nodes,
            )?;
            let _ = emit_bf16_nk_rows(
                sub_rows,
                d,
                DSA_IDX_HEAD_DIM,
                [h_in, idx_w.wk, s_ik_raw],
                &[],
                &mut mme_nodes,
            )?;
            let _ = emit_bf16_nk_rows(
                sub_rows,
                d,
                idx_p.weights_proj_pad_rows,
                [h_in, idx_w.weights_proj_pad, s_iw_raw],
                &[],
                &mut mme_nodes,
            )?;
            for n in mme_nodes {
                idx_prep_steps.push(DsaStep::Product(n.op));
            }
            let idx_k_cache = cache
                .idx_k_cache
                .ok_or("Full Sparse MQA missing idx_k_cache")?;
            idx_prep_steps.push(
                lower_idx_prep(
                    geom,
                    sub_rows,
                    idx_p.weights_proj_pad_rows,
                    cache.max_len,
                    0,
                    s_iq_raw,
                    s_ik_raw,
                    s_iw_raw,
                    idx_w.k_norm_w,
                    idx_w.k_norm_b,
                    s_cur,
                    s_iq,
                    s_weff,
                    idx_k_cache,
                    cache.idx_k_scale,
                )
                .map_err(|e| e.to_string())?,
            );

            self.ensure_dsa_steps_staged(&idx_prep_steps)?;
            let prep_preds =
                dsa_dag_predecessors(&idx_prep_steps, &[]).map_err(|e| e.to_string())?;
            let mut prep_reuse = vec![idx_k_cache];
            if let Some(iks) = cache.idx_k_scale {
                prep_reuse.push(iks);
            }
            self.run_compute_dag(&prep_reuse, |b, bank| {
                let mut nodes = Vec::with_capacity(idx_prep_steps.len());
                for (i, step) in idx_prep_steps.iter().enumerate() {
                    let op = match step {
                        DsaStep::Product(op) => op.clone(),
                        DsaStep::Kernel(p, tensors, scalars) => {
                            Operation::Tpc(bank.launch_pinned(b, p, tensors, scalars)?)
                        }
                    };
                    nodes.push(Node {
                        op,
                        after: prep_preds[i].clone(),
                    });
                }
                Ok(nodes)
            })?;

            // Indexer scan:
            // - Wide panels (`sub_rows >= 64`) at `> 32K` active keys with FP8 indexer run in the
            //   shared `46 MiB` transient SRAM arena (`lower_indexer_sram_stream`, `<= 256`-row panels,
            //   descending 4K exact streaming, `0 B` HBM scan scratch).
            // - Shorter contexts (`<= 32K`), decode/draft (`sub_rows < 64`), or BF16 indexer use
            //   `lower_indexer_scan` with `raw_bf16 = geom.is_fp8_indexer()` so every width `1..=1,024`
            //   and every context `1..=1M` produces bit-identical `out_pos` (and `dsa_dag_predecessors`
            //   overlaps MME/TPC cleanly).
            let stream_active_keys = ((cur_pos + u64::from(sub_rows)) as u32)
                .next_multiple_of(DSA_STREAM_TILE_K)
                .min(cache.max_len);
            if prefer_sram_stream(geom, stream_active_keys, sub_rows) {
                let sram_arena = self.sram_arena()?;
                let max_panel = DsaSramStreamPlan::max_panel_rows(geom);
                let mut r0 = 0u32;
                while r0 < sub_rows {
                    let rt = (sub_rows - r0).min(max_panel);
                    let s_iq_sub = s_iq
                        .subspan(
                            u64::from(r0) * u64::from(h_idx * DSA_IDX_HEAD_DIM) * q_el,
                            u64::from(rt) * u64::from(h_idx * DSA_IDX_HEAD_DIM) * q_el,
                        )
                        .map_err(|e| e.to_string())?;
                    let s_weff_sub = s_weff
                        .subspan(u64::from(r0) * 64 * 4, u64::from(rt) * 64 * 4)
                        .map_err(|e| e.to_string())?;
                    let s_opos_sub = out_pos_span
                        .subspan(
                            u64::from(r0) * u64::from(geom.topk) * 4,
                            u64::from(rt) * u64::from(geom.topk) * 4,
                        )
                        .map_err(|e| e.to_string())?;
                    let sram_plan =
                        DsaSramStreamPlan::bind(sram_arena, geom, rt).map_err(|e| e.to_string())?;
                    let scan_steps = lower_indexer_sram_stream(
                        geom,
                        stream_active_keys,
                        r0,
                        s_iq_sub,
                        s_weff_sub,
                        &cache,
                        s_cur,
                        &sram_plan,
                        s_opos_sub,
                    )
                    .map_err(|e| e.to_string())?;
                    self.ensure_dsa_steps_staged(&scan_steps)?;
                    let scan_preds =
                        dsa_dag_predecessors(&scan_steps, &[]).map_err(|e| e.to_string())?;
                    let scan_reuse = sram_plan.reuse_spans(s_opos_sub);
                    self.run_compute_dag(&scan_reuse, |b, bank| {
                        let mut nodes = Vec::with_capacity(scan_steps.len());
                        for (i, step) in scan_steps.iter().enumerate() {
                            let op = match step {
                                DsaStep::Product(op) => op.clone(),
                                DsaStep::Kernel(p, tensors, scalars) => {
                                    Operation::Tpc(bank.launch_pinned(b, p, tensors, scalars)?)
                                }
                            };
                            nodes.push(Node {
                                op,
                                after: scan_preds[i].clone(),
                            });
                        }
                        Ok(nodes)
                    })?;
                    r0 += rt;
                }
            } else {
                let raw_bf16 = geom.is_fp8_indexer();
                let scan_chunk_rows = hbm_scan_chunk_rows(active_keys, sub_rows, raw_bf16);
                let full_chunks = sub_rows / scan_chunk_rows;
                let rem_rows = sub_rows % scan_chunk_rows;
                // When multiple full single-stage chunks run on the panel-walk path (`<= 32K`,
                // e.g. `8 x 128` at 8K or `16 x 64` at 16K–32K), fuse all full chunks into ONE
                // ping-pong `PreparedDag` reusing `[raw0, raw1, uk, bm]` — cuts 16 DAGs -> 1 DAG
                // (eliminating the 8K -> 32K `+96`-DAG overhead) while overlapping MME(c+1) with
                // score/select/pack0(c) on TPC!
                let fuse_full_chunks = full_chunks > 1
                    && raw_bf16
                    && active_keys <= DSA_STAGE1_CHUNK
                    && active_keys >= 512
                    && active_keys.is_multiple_of(512)
                    && crate::engine::direct_dense::panel(h_idx * scan_chunk_rows);

                if fuse_full_chunks {
                    let mut scan_sc = sc;
                    let s_raw0 = scan_sc.take(active_keys, h_idx * scan_chunk_rows, 2)?;
                    let s_raw1 = scan_sc.take(active_keys, h_idx * scan_chunk_rows, 2)?;
                    let s_uk = scan_sc.take(active_keys, scan_chunk_rows, 4)?;
                    let s_bm = scan_sc.take(64, bitmap_groups(active_keys) * scan_chunk_rows, 4)?;
                    let mut scan_steps = Vec::with_capacity(full_chunks as usize * 4);
                    for ci in 0..full_chunks {
                        let r0 = ci * scan_chunk_rows;
                        let s_iq_sub = s_iq
                            .subspan(
                                u64::from(r0) * u64::from(h_idx * DSA_IDX_HEAD_DIM) * q_el,
                                u64::from(scan_chunk_rows) * u64::from(h_idx * DSA_IDX_HEAD_DIM) * q_el,
                            )
                            .map_err(|e| e.to_string())?;
                        let s_weff_sub = s_weff
                            .subspan(u64::from(r0) * 64 * 4, u64::from(scan_chunk_rows) * 64 * 4)
                            .map_err(|e| e.to_string())?;
                        let s_opos_sub = out_pos_span
                            .subspan(
                                u64::from(r0) * u64::from(geom.topk) * 4,
                                u64::from(scan_chunk_rows) * u64::from(geom.topk) * 4,
                            )
                            .map_err(|e| e.to_string())?;
                        let idx_work = DsaIndexerWork {
                            chunks_batch: 1,
                            raw: if ci & 1 == 0 { s_raw0 } else { s_raw1 },
                            raw_alt: None,
                            ukey: s_uk,
                            bm1: s_bm,
                            cand_ukey: None,
                            cand_pos: None,
                            bm2: None,
                        };
                        scan_steps.extend(
                            lower_indexer_scan(
                                geom,
                                scan_chunk_rows,
                                active_keys,
                                r0,
                                raw_bf16,
                                s_iq_sub,
                                s_weff_sub,
                                &cache,
                                s_cur,
                                &idx_work,
                                s_opos_sub,
                            )
                            .map_err(|e| e.to_string())?,
                        );
                    }
                    let mut scan_reuse = vec![s_raw0, s_raw1, s_uk, s_bm, idx_k_cache];
                    if let Some(iks) = cache.idx_k_scale {
                        scan_reuse.push(iks);
                    }
                    self.ensure_dsa_steps_staged(&scan_steps)?;
                    let scan_preds =
                        dsa_dag_predecessors(&scan_steps, &[]).map_err(|e| e.to_string())?;
                    self.run_compute_dag(&scan_reuse, |b, bank| {
                        let mut nodes = Vec::with_capacity(scan_steps.len());
                        for (i, step) in scan_steps.iter().enumerate() {
                            let op = match step {
                                DsaStep::Product(op) => op.clone(),
                                DsaStep::Kernel(p, tensors, scalars) => {
                                    Operation::Tpc(bank.launch_pinned(b, p, tensors, scalars)?)
                                }
                            };
                            nodes.push(Node {
                                op,
                                after: scan_preds[i].clone(),
                            });
                        }
                        Ok(nodes)
                    })?;
                }

                let start_r0 = if fuse_full_chunks {
                    full_chunks * scan_chunk_rows
                } else {
                    0
                };
                let mut r0 = start_r0;
                while r0 < sub_rows {
                    let rt = (sub_rows - r0).min(scan_chunk_rows);
                    let mut scan_sc = sc;
                    let s_iq_sub = s_iq
                        .subspan(
                            u64::from(r0) * u64::from(h_idx * DSA_IDX_HEAD_DIM) * q_el,
                            u64::from(rt) * u64::from(h_idx * DSA_IDX_HEAD_DIM) * q_el,
                        )
                        .map_err(|e| e.to_string())?;
                    let s_weff_sub = s_weff
                        .subspan(u64::from(r0) * 64 * 4, u64::from(rt) * 64 * 4)
                        .map_err(|e| e.to_string())?;
                    let s_opos_sub = out_pos_span
                        .subspan(
                            u64::from(r0) * u64::from(geom.topk) * 4,
                            u64::from(rt) * u64::from(geom.topk) * 4,
                        )
                        .map_err(|e| e.to_string())?;

                    let mut scan_reuse = vec![idx_k_cache];
                    if let Some(iks) = cache.idx_k_scale {
                        scan_reuse.push(iks);
                    }
                    let idx_work = plan_hbm_indexer_scan(
                        geom,
                        active_keys,
                        rt,
                        raw_bf16,
                        &mut scan_sc,
                        &mut scan_reuse,
                    )?;

                    let scan_steps = lower_indexer_scan(
                        geom,
                        rt,
                        active_keys,
                        r0,
                        raw_bf16,
                        s_iq_sub,
                        s_weff_sub,
                        &cache,
                        s_cur,
                        &idx_work,
                        s_opos_sub,
                    )
                    .map_err(|e| e.to_string())?;
                    self.ensure_dsa_steps_staged(&scan_steps)?;
                    let scan_preds =
                        dsa_dag_predecessors(&scan_steps, &[]).map_err(|e| e.to_string())?;
                    self.run_compute_dag(&scan_reuse, |b, bank| {
                        let mut nodes = Vec::with_capacity(scan_steps.len());
                        for (i, step) in scan_steps.iter().enumerate() {
                            let op = match step {
                                DsaStep::Product(op) => op.clone(),
                                DsaStep::Kernel(p, tensors, scalars) => {
                                    Operation::Tpc(bank.launch_pinned(b, p, tensors, scalars)?)
                                }
                            };
                            nodes.push(Node {
                                op,
                                after: scan_preds[i].clone(),
                            });
                        }
                        Ok(nodes)
                    })?;
                    r0 += rt;
                }
                let _ = rem_rows;
            }
        }

        // 2. Attention Q/K/V projections.
        let mut attn_sc = ScratchBump::new(work_base);
        let _keep_cur = attn_sc.alloc(4)?;
        let s_q = attn_sc.take(h_q * DSA_HEAD_DIM, sub_rows, 2)?;
        let s_ki = attn_sc.take(DSA_HEAD_DIM, sub_rows, 2)?;
        let s_vi = attn_sc.take(DSA_HEAD_DIM, sub_rows, 2)?;
        let s_ao = attn_sc.take(h_q * DSA_HEAD_DIM, sub_rows, 2)?;
        let post_qkv_sc = attn_sc;

        let fp8_qkv = if sp.proj_precision == DensePrecision::Fp8 {
            let mut fsc = post_qkv_sc;
            Some((
                fsc.take(d, sub_rows, 1)?,
                fsc.take(64, sub_rows, 4)?,
                fsc.take(h_q * DSA_HEAD_DIM, sub_rows, 2)?,
                fsc.take(DSA_HEAD_DIM, sub_rows, 2)?,
                fsc.take(DSA_HEAD_DIM, sub_rows, 2)?,
                sw.wq_scale.ok_or("FP8 SparseMqa missing wq_scale")?,
                sw.wk_scale.ok_or("FP8 SparseMqa missing wk_scale")?,
                sw.wv_scale.ok_or("FP8 SparseMqa missing wv_scale")?,
            ))
        } else {
            None
        };

        self.run_compute_dag(&[], |b, bank| {
            let launcher = BankLauncher { binder: b, bank };
            let mut nodes = Vec::new();
            if let Some((x_fp8, row_scale, raw_q, raw_k, raw_v, wq_sc, wk_sc, wv_sc)) = fp8_qkv {
                let n_q = emit_quant_bf16_row(&launcher, sub_rows, d, h_in, x_fp8, row_scale, &[], &mut nodes)?;
                let _ = emit_fp8_linear_from_quant(&launcher, sub_rows, d, h_q * DSA_HEAD_DIM, x_fp8, row_scale, sw.wq, wq_sc, raw_q, s_q, &[n_q], &mut nodes)?;
                let _ = emit_fp8_linear_from_quant(&launcher, sub_rows, d, DSA_HEAD_DIM, x_fp8, row_scale, sw.wk, wk_sc, raw_k, s_ki, &[n_q], &mut nodes)?;
                let _ = emit_fp8_linear_from_quant(&launcher, sub_rows, d, DSA_HEAD_DIM, x_fp8, row_scale, sw.wv, wv_sc, raw_v, s_vi, &[n_q], &mut nodes)?;
            } else {
                let _ = emit_bf16_nk_rows(sub_rows, d, h_q * DSA_HEAD_DIM, [h_in, sw.wq, s_q], &[], &mut nodes)?;
                let _ = emit_bf16_nk_rows(sub_rows, d, DSA_HEAD_DIM, [h_in, sw.wk, s_ki], &[], &mut nodes)?;
                let _ = emit_bf16_nk_rows(sub_rows, d, DSA_HEAD_DIM, [h_in, sw.wv, s_vi], &[], &mut nodes)?;
            }
            Ok(nodes)
        })?;

        if let Some((lane, block)) = source {
            if self.observations.as_ref().is_some_and(|o| o.radar(lane, block)) {
                let q = self.download_bytes(s_q)?;
                self.observations.as_mut().unwrap().query(lane, &q);
            }
        }

        // 3. Ping-pong 32-row / 256-wave tiled Sparse Attention (`209 MiB` Flash / `168.5 MiB` Nano
        //    at `T = 1,024`, overlapping `dsa_gather` on TPC with MME QK/PV via `dsa_dag_predecessors`).
        let tile_q = sub_rows.min(DSA_ATTN_TILE_Q);
        let wave_q = sub_rows.min(DSA_ATTN_WAVE_Q);
        let need_tiled = DsaAttnTiledWork::bytes_needed(geom, tile_q, wave_q);
        let s_tiled_scratch = attn_sc.alloc(need_tiled)?;
        let tiled_work =
            DsaAttnTiledWork::bind(s_tiled_scratch, geom, tile_q, wave_q).map_err(|e| e.to_string())?;
        let attn_waves = lower_sparse_attention_tiled(
            geom,
            sub_rows,
            0,
            s_q,
            s_ki,
            s_vi,
            &cache,
            s_cur,
            out_pos_span,
            &tiled_work,
            s_ao,
        )
        .map_err(|e| e.to_string())?;
        for (wi, attn_steps) in attn_waves.iter().enumerate() {
            self.ensure_dsa_steps_staged(attn_steps)?;
            let attn_preds = dsa_dag_predecessors(attn_steps, &[]).map_err(|e| e.to_string())?;
            let mut reuse = tiled_work.reuse_spans();
            if wi == 0 {
                reuse.push(cache.k_cache);
                reuse.push(cache.v_cache);
                if let Some(kvs) = cache.kv_scale {
                    reuse.push(kvs);
                }
            }
            self.run_compute_dag(&reuse, |b, bank| {
                let mut nodes = Vec::with_capacity(attn_steps.len());
                for (i, step) in attn_steps.iter().enumerate() {
                    let op = match step {
                        DsaStep::Product(op) => op.clone(),
                        DsaStep::Kernel(p, tensors, scalars) => {
                            Operation::Tpc(bank.launch_pinned(b, p, tensors, scalars)?)
                        }
                    };
                    nodes.push(Node {
                        op,
                        after: attn_preds[i].clone(),
                    });
                }
                Ok(nodes)
            })?;
        }

        // 4. Output projection `wo: ao -> u_out`.
        let fp8_wo = if sp.proj_precision == DensePrecision::Fp8 {
            let mut fsc = post_qkv_sc;
            Some((
                fsc.take(h_q * DSA_HEAD_DIM, sub_rows, 1)?,
                fsc.take(64, sub_rows, 4)?,
                fsc.take(d, sub_rows, 2)?,
                sw.wo_scale.ok_or("FP8 SparseMqa missing wo_scale")?,
            ))
        } else {
            None
        };
        self.run_compute_dag(&[], |b, bank| {
            let launcher = BankLauncher { binder: b, bank };
            let mut nodes = Vec::new();
            if let Some((x_fp8, row_scale, raw_tmp, wo_sc)) = fp8_wo {
                let _ = emit_fp8_linear_bf16(
                    &launcher, sub_rows, h_q * DSA_HEAD_DIM, d, s_ao, sw.wo, wo_sc, x_fp8,
                    row_scale, raw_tmp, u_out, &[], &mut nodes,
                )?;
            } else {
                let _ = emit_bf16_nk_rows(
                    sub_rows,
                    h_q * DSA_HEAD_DIM,
                    d,
                    [s_ao, sw.wo, u_out],
                    &[],
                    &mut nodes,
                )?;
            }
            Ok(nodes)
        })
    }

    /// Executes one trunk Sparse MQA (`*`) mixer sublayer (`block_in -> post_mixer`).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine::nemochonk::cards::direct_stage) fn run_trunk_sparse_mixer(
        &mut self,
        lane: usize,
        block_idx: usize,
        sp: &SparseMqaWeightsPlan,
        mixer_slice_offset: u64,
        cur_pos: u64,
        sub_rows: u32,
        block_in: Span,
        post_mixer: Span,
        out_pos_span: Span,
        work_base: Span,
    ) -> Result<(), String> {
        let base = self.arena_base()?;
        let sw = sp.bind(
            base.subspan(mixer_slice_offset, sp.total_bytes)
                .map_err(|e| e.to_string())?,
        )?;
        let sp_idx = *self
            .sparse_index_of_block
            .get(&block_idx)
            .ok_or_else(|| format!("missing Sparse MQA state index for block {block_idx}"))?;
        let bound_lane = self.bound_lane(lane)?;
        let bs = bound_lane.sparse[sp_idx];

        let d = self.spec.dim as u32;
        let s = self.spec.wide_residual.num_residuals as u32;
        let norm_eps = self.spec.norm_eps as f32;
        let max_forget = self.spec.wide_residual.max_forget as f32;

        let mut sc = ScratchBump::new(work_base);
        let s_h = sc.take(d, sub_rows, 2)?;
        let s_u = sc.take(d, sub_rows, 2)?;
        let core_work = sc.remaining_span()?;

        let rd_logit = sw
            .mixer_read_logit
            .ok_or("trunk Sparse MQA missing mixer_read_logit")?;
        let wr_logit = sw
            .mixer_write_logit
            .ok_or("trunk Sparse MQA missing mixer_write_logit")?;
        let ret_logit = sw
            .mixer_retention_logit
            .ok_or("trunk Sparse MQA missing mixer_retention_logit")?;

        // 1. Wide-read + RMSNorm.
        self.run_compute_dag(&[], |b, bank| {
            let launcher = BankLauncher { binder: b, bank };
            let mut nodes = Vec::new();
            let _ = emit_wres_read_norm(
                &launcher,
                d,
                s,
                sub_rows,
                norm_eps,
                block_in,
                rd_logit,
                sw.mixer_norm_w,
                s_h,
                &[],
                &mut nodes,
            )?;
            Ok(nodes)
        })?;

        // 2. Indexer + Sparse MQA + wo -> s_u.
        let reuse_out_pos = matches!(bs.sharing, DsaSharing::Shared);
        self.run_sparse_mqa_core(
            Some((lane, block_idx)), self.dsa_geom,
            sp,
            mixer_slice_offset,
            bs.cache,
            cur_pos,
            sub_rows,
            s_h,
            s_u,
            out_pos_span,
            reuse_out_pos,
            core_work,
        )?;

        // 3. Wide-residual write -> post_mixer.
        self.run_compute_dag(&[], |b, bank| {
            let launcher = BankLauncher { binder: b, bank };
            let mut nodes = Vec::new();
            let _ = emit_wres_write(
                &launcher,
                d,
                s,
                sub_rows,
                max_forget,
                block_in,
                s_u,
                wr_logit,
                ret_logit,
                post_mixer,
                &[],
                &mut nodes,
            )?;
            Ok(nodes)
        })
    }
}

//! The final norm and the output head, and the reading of what they return.

use super::*;

/// Extracts greedy argmax tokens from packed `direct_row_list` output (`rows * LIST_BYTES`)
/// without downloading full BF16 score rows. Returns `Ok(None)` if any row was undecided (e.g.,
/// >6-way tie in a lane or non-finite value) so the caller can fall back to scanning `s_logits`.
pub(super) fn try_argmax_from_lists(
    lists: &[u8],
    rows: u32,
    vocab: u32,
) -> Result<Option<Vec<i32>>, String> {
    let mut tokens = Vec::with_capacity(rows as usize);
    for r in 0..rows as usize {
        let row = direct_row_list::of_row(lists, r)?;
        match direct_row_list::pick(row, vocab as usize, None, 0)? {
            Some(tok) => tokens.push(tok as i32),
            None => return Ok(None),
        }
    }
    Ok(Some(tokens))
}

impl DirectStageBackend {
    /// Runs ONLY the final wide-residual readout + RMSNorm (`WresReadNorm`, ~15 µs TPC kernel,
    /// zero LM-head GEMM) leaving normalized BF16 `h_final [rows, dim]` resident in HBM at the
    /// front of `work_base` and returning `(s_hfinal, remaining_work)` with zero D2H traffic.
    // TODO(rusty-bends-overhaul): `s_hfinal` and `remaining_work` are strictly disjoint subspans
    // of `work_base` so subsequent online MTP priming in `remaining_work` never aliases `s_hfinal`.
    pub(super) fn run_final_norm_only_in_hbm(
        &mut self,
        streams_final: Span,
        rows: u32,
        work_base: Span,
    ) -> Result<(Span, Span), String> {
        let (hsl, hp) = self
            .arena
            .head
            .clone()
            .ok_or("run_final_norm_only called on stage without final head")?;
        let base = self.arena_base()?;
        let hw = hp.bind(hsl.bind(base)?)?;
        let norm_eps = self.spec.norm_eps as f32;
        let mut sc = ScratchBump::new(work_base);
        let s_hfinal = sc.take(hp.dim, rows, 2)?;
        let rem_work = sc.remaining_span()?;
        self.run_compute_dag(&[], |b, bank| {
            let launcher = BankLauncher { binder: b, bank };
            let mut nodes = Vec::new();
            let _ = emit_wres_read_norm(
                &launcher,
                hp.dim,
                hp.num_streams,
                rows,
                norm_eps,
                streams_final,
                hw.final_read_logit,
                hw.final_norm_w,
                s_hfinal,
                &[],
                &mut nodes,
            )?;
            Ok(nodes)
        })?;
        Ok((s_hfinal, rem_work))
    }

    /// Runs ONLY the final wide-residual readout + RMSNorm (`WresReadNorm`, ~15 µs TPC kernel,
    /// zero LM-head GEMM) to obtain normalized BF16 `h_final [rows, dim]` on host.
    pub(super) fn run_final_norm_only(
        &mut self,
        streams_final: Span,
        rows: u32,
        work_base: Span,
    ) -> Result<Vec<u16>, String> {
        let (s_hfinal, _) = self.run_final_norm_only_in_hbm(streams_final, rows, work_base)?;
        self.download_bf16(s_hfinal)
    }

    /// Runs the final LM head (wide-residual collapse + RMSNorm + FP32/BF16 `output_w` GEMM) on
    /// `streams_final [dim, S, rows]` and downloads argmax token IDs, optional full FP32 logits,
    /// and normalized `h_final` BF16 hidden states.
    ///
    /// Note: when `self.return_head_logits_f32` is `false` (greedy), skips allocating and filling
    /// `Vec<f32>` (`rows * vocab * 4 B`). The joined writing step names the greedy tokens on the
    /// card ([`HeadPick`]), and then only the largest scores cross PCIe.
    pub(super) fn decode_head_outputs(
        &mut self,
        s_hfinal: Span,
        s_logits: Span,
        rows: u32,
        vocab_size: u32,
        unemb_logits_in_fp32: bool,
    ) -> Result<(Vec<i32>, Vec<f32>, Vec<u16>), String> {
        self.decode_head_outputs_with_layout(
            s_hfinal,
            s_logits,
            rows,
            vocab_size,
            unemb_logits_in_fp32,
            HeadLogitsLayout::RowMajor,
            None,
        )
    }

    pub(super) fn decode_head_outputs_with_layout(
        &mut self,
        s_hfinal: Span,
        s_logits: Span,
        rows: u32,
        vocab_size: u32,
        unemb_logits_in_fp32: bool,
        head_layout: HeadLogitsLayout,
        head_pick: Option<HeadPick>,
    ) -> Result<(Vec<i32>, Vec<f32>, Vec<u16>), String> {
        let h_bf16 = self.download_bf16(s_hfinal)?;
        #[cfg(feature = "rapid-stage")]
        super::rapid::scored([s_hfinal, s_logits], rows, vocab_size, unemb_logits_in_fp32, head_layout);

        // The card named the largest score of every row: the scores stay there.
        if let Some(pick) = head_pick.filter(|_| !self.return_head_logits_f32) {
            match pick.kind {
                HeadPickKind::F32 { of, best } => {
                    let best_bytes = self.download_bytes(best)?;
                    #[cfg(feature = "rapid-stage")]
                    return Ok((
                        super::rapid::picked(direct_f32_rows::tokens(of, &best_bytes), rows),
                        Vec::new(),
                        h_bf16,
                    ));
                    #[cfg(not(feature = "rapid-stage"))]
                    return Ok((direct_f32_rows::tokens(of, &best_bytes)?, Vec::new(), h_bf16));
                }
                HeadPickKind::Bf16ListsOnly { rows: p_rows, vocab: p_vocab } => {
                    let lists = self.download_bytes(pick.lists)?;
                    if let Some(tokens) = try_argmax_from_lists(&lists, p_rows, p_vocab)? {
                        return Ok((tokens, Vec::new(), h_bf16));
                    }
                    // Fall through to full BF16 `s_logits` scan if any row was undecided.
                }
            }
        }

        let l_raw = self.download_bytes(s_logits)?;
        if let HeadLogitsLayout::BlockedFp32 { col_block } = head_layout {
            if !unemb_logits_in_fp32 {
                return Err("blocked head layout requires FP32 logits".into());
            }
            let (tokens, scores) = decode_blocked_fp32_logits(
                &l_raw, rows, vocab_size, col_block, self.return_head_logits_f32,
            )?;
            return Ok((tokens, scores, h_bf16));
        }
        let vocab = vocab_size as usize;
        let mut argmax = Vec::with_capacity(rows as usize);

        if !self.return_head_logits_f32 {
            let elem_bytes = if unemb_logits_in_fp32 { 4 } else { 2 };
            let row_bytes = vocab * elem_bytes;
            for r in 0..(rows as usize) {
                let slice = &l_raw[r * row_bytes..(r + 1) * row_bytes];
                let mut best_i = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                if unemb_logits_in_fp32 {
                    for (idx, c) in slice.chunks_exact(4).enumerate() {
                        let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                        if v > best_v {
                            best_v = v;
                            best_i = idx;
                        }
                    }
                } else {
                    for (idx, c) in slice.chunks_exact(2).enumerate() {
                        let v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                        if v > best_v {
                            best_v = v;
                            best_i = idx;
                        }
                    }
                }
                argmax.push(best_i as i32);
            }
            return Ok((argmax, Vec::new(), h_bf16));
        }

        let logits_f32: Vec<f32> = if unemb_logits_in_fp32 {
            l_raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        } else {
            l_raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()
        };

        for r in 0..(rows as usize) {
            let row = &logits_f32[r * vocab..(r + 1) * vocab];
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (idx, &v) in row.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = idx;
                }
            }
            argmax.push(best_i as i32);
        }
        Ok((argmax, logits_f32, h_bf16))
    }

    pub(super) fn run_final_head(
        &mut self,
        streams_final: Span,
        rows: u32,
        work_base: Span,
    ) -> Result<(Vec<i32>, Vec<f32>, Vec<u16>), String> {
        let (hsl, hp) = self
            .arena
            .head
            .clone()
            .ok_or("run_final_head called on stage without final head")?;
        let base = self.arena_base()?;
        let hw = hp.bind(hsl.bind(base)?)?;
        let norm_eps = self.spec.norm_eps as f32;
        let elem_bytes = hp.logit_elem_bytes();

        let mut sc = ScratchBump::new(work_base);
        let s_hfinal = sc.take(hp.dim, rows, 2)?;
        let s_logits = sc.take(hp.vocab_size, rows, elem_bytes)?;
        let fp8_scratch = match hp.precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some([
                sc.take(hp.dim, rows, 1)?,
                sc.take(64, rows, 4)?,
                sc.take(hp.vocab_size, rows, 2)?,
            ]),
        };

        if self.arena.formats.lbf16_head {
            let (hidden, _) = self.run_final_norm_only_in_hbm(streams_final, rows, work_base)?;
            self.run_packed_head(hw.output_w, hidden, s_logits, rows, &hp)?;
            return self.decode_head_outputs(hidden, s_logits, rows, hp.vocab_size, hp.unemb_logits_in_fp32);
        }
        // Prepare and run each completion-window-safe chunk cleanly, releasing any partial chunks
        // and escalating through LRU reclaim -> idle full unpinned cache flush on CommandSpace.
        let (prep_us, run_us, rel_us, chunks_cnt) = {
            let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
            let live = guard
                .as_mut()
                .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
            let bank = &self.bank;
            let reclaim = |live: &mut LiveCardSession, mode: ReclaimMode| match mode {
                ReclaimMode::Full => release_all_caches_sparing(
                    live, self.arena.rank, "final_head", self.profile_enabled,
                    &mut self.wide_moe_cache, &mut self.prefill_cache,
                    &mut self.decode_cache, &mut self.mtp_cache, &[], &[],
                ),
                tier => make_all_caches_room(
                    live, tier, self.arena.rank, "final_head", self.profile_enabled,
                    &mut self.wide_moe_cache, &mut self.prefill_cache,
                    &mut self.decode_cache, &mut self.mtp_cache, &[], &[],
                    self.prefill_options.tiles.share_lanes,
                ),
            };
            let tp0 = Instant::now();
            let prepared = try_single_or_flush(
                live,
                |s| &s.sram_guard,
                |s| s.session.free_command_pages(),
                |live| {
                    let mut prepared = Vec::new();
                    let mut chunk_idx = 0usize;
                    loop {
                        let mut total_chunks = 0usize;
                        let mut bound = false;
                        let res = live.session.prepare_tiled_windows(|b| {
                            let launcher = BankLauncher { binder: b, bank };
                            let mut chunks = emit_final_head_chunks_with_scratch(
                                &launcher,
                                &hp,
                                &hw,
                                norm_eps,
                                streams_final,
                                s_hfinal,
                                s_logits,
                                fp8_scratch,
                                rows,
                            )
                            .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                            total_chunks = chunks.len();
                            let wired = b.with_tiled_dependencies(chunks.swap_remove(chunk_idx))?;
                            bound = true;
                            Ok(wired)
                        });
                        match res {
                            Ok(dag) => prepared.push(dag),
                            Err(e) => {
                                for prev in prepared {
                                    let _ = live.session.release(prev);
                                }
                                return Err(Admission::Single.refused(
                                    bound,
                                    e,
                                    &format!("prepare head chunk {chunk_idx}"),
                                ));
                            }
                        }
                        chunk_idx += 1;
                        if chunk_idx >= total_chunks {
                            break;
                        }
                    }
                    Ok(prepared)
                },
                reclaim,
            )?
            .ok_or("unexpected split final head prepare")?;
            let chunks_cnt = prepared.len() as u32;
            let tp1 = Instant::now();
            let refs: Vec<&PreparedDag> = prepared.iter().collect();
            let run_res = live
                .session
                .run_sequence(&refs)
                .map_err(|e| format!("run head sequence ({} chunks): {e}", refs.len()));
            let tp2 = Instant::now();
            for d in prepared {
                let _ = live.session.release(d);
            }
            let tp3 = Instant::now();
            run_res?;
            (
                (tp1 - tp0).as_secs_f64() * 1e6,
                (tp2 - tp1).as_secs_f64() * 1e6,
                (tp3 - tp2).as_secs_f64() * 1e6,
                chunks_cnt,
            )
        };
        self.step_profile.prepare_us += prep_us;
        self.step_profile.run_us += run_us;
        self.step_profile.release_us += rel_us;
        self.step_profile.dag_count += chunks_cnt;

        self.decode_head_outputs(s_hfinal, s_logits, rows, hp.vocab_size, hp.logits_in_fp32())
    }

    fn run_packed_head(
        &mut self,
        weight: Span,
        a: Span,
        c: Span,
        rows: u32,
        hp: &HeadWeightsPlan,
    ) -> Result<(), String> {
        let packed = self.arena.packed.clone().ok_or("missing LBF16 head")?;
        let x = 2 * u64::from(hp.dim);
        let y = u64::from(hp.vocab_size) * if hp.unemb_logits_in_fp32 { 4 } else { 2 };
        for row in (0..rows).step_by(8) {
            let m = (rows - row).min(8);
            let part = |s: Span, stride| {
                s.subspan(u64::from(row) * stride, u64::from(m) * stride)
                    .map_err(|e| e.to_string())
            };
            self.run_compute_dag(&packed.banks.reuse_spans(), |binder, bank| {
                packed.head_product(
                    &BankLauncher { binder, bank },
                    weight,
                    part(a, x)?,
                    part(c, y)?,
                    m,
                    hp.unemb_logits_in_fp32,
                    None,
                )
            })?;
        }
        Ok(())
    }

    /// Runs the standalone FP32/BF16/FP8 LM head (`h_in [dim, rows]` BF16 -> `logits [vocab, rows]`)
    /// without wide-residual collapse (used by the single-stream built-in MTP drafter).
    pub(super) fn run_plain_lm_head(
        &mut self,
        h_in: Span,
        rows: u32,
        work_base: Span,
    ) -> Result<(Vec<i32>, Vec<f32>), String> {
        let (hsl, hp) = self
            .arena
            .head
            .clone()
            .ok_or("run_plain_lm_head called on stage without head")?;
        let base = self.arena_base()?;
        let hw = hp.bind(hsl.bind(base)?)?;
        let elem_bytes = hp.logit_elem_bytes();
        let mut sc = ScratchBump::new(work_base);
        let s_logits = sc.take(hp.vocab_size, rows, elem_bytes)?;

        if self.arena.formats.lbf16_head {
            self.run_packed_head(hw.output_w, h_in, s_logits, rows, &hp)?;
            return self.read_plain_scores(s_logits, rows, &hp);
        }
        if hp.precision == DensePrecision::Fp8 {
            let h_fp8 = sc.take(hp.dim, rows, 1)?;
            let h_scale = sc.take(64, rows, 4)?;
            let raw_tmp = sc.take(hp.vocab_size, rows, 2)?;
            let w_scale = hw
                .output_w_scale
                .ok_or("FP8 plain LM head missing output_w_scale")?;
            self.run_compute_dag(&[], |b, bank| {
                let launcher = BankLauncher { binder: b, bank };
                let mut nodes = Vec::new();
                let _ = crate::engine::nemochonk::cards::fp8_linear::emit_fp8_head_projection(
                    &launcher,
                    rows,
                    hp.dim,
                    hp.vocab_size,
                    h_in,
                    hw.output_w,
                    w_scale,
                    h_fp8,
                    h_scale,
                    raw_tmp,
                    s_logits,
                    &[],
                    &mut nodes,
                )?;
                Ok(nodes)
            })?;
        } else {
            let build_chunks = |hp: &HeadWeightsPlan| -> Result<Vec<Vec<Node>>, String> {
                let mut chunks = Vec::new();
                if hp.logits_in_fp32() {
                let v = hp.vocab_size;
                let d = hp.dim;
                let mut col0 = 0u32;
                let mut cur_nodes = Vec::new();
                let mut cur_tiles = 0u32;
                while col0 < v {
                    let cols = (v - col0).min(HEAD_F32_COLS_BLOCK);
                    let w_sub = hw
                        .output_w
                        .subspan(
                            u64::from(col0) * u64::from(d) * 2,
                            u64::from(cols) * u64::from(d) * 2,
                        )
                        .map_err(|e| e.to_string())?;
                    let c_off = u64::from(col0) * 4;
                    let c_sub = s_logits
                        .subspan(c_off, s_logits.bytes() - c_off)
                        .map_err(|e| e.to_string())?;
                    let mut r0 = 0u32;
                    while r0 < rows {
                        let r_blk = (rows - r0).min(64);
                        let a_sub = h_in
                            .subspan(
                                u64::from(r0) * u64::from(d) * 2,
                                u64::from(r_blk) * u64::from(d) * 2,
                            )
                            .map_err(|e| e.to_string())?;
                        let c_row_off = u64::from(r0) * u64::from(v) * 4;
                        let c_row = c_sub
                            .subspan(c_row_off, c_sub.bytes() - c_row_off)
                            .map_err(|e| e.to_string())?;
                        let g = Fp32Gemm::new(
                            r_blk,
                            d,
                            cols,
                            BLayout::Nk,
                            Bf16Matrix::new(a_sub.address(), a_sub.bytes(), d),
                            Bf16Matrix::new(w_sub.address(), w_sub.bytes(), d),
                            Fp32Matrix::new(c_row.address(), c_row.bytes(), v),
                        )
                        .map_err(|e| format!("MTP head Fp32Gemm: {e:?}"))?;
                        let tc = g.tile_count();
                        if ((rows > 1) || (cur_tiles + tc > 64)) && !cur_nodes.is_empty() {
                            chunks.push(std::mem::take(&mut cur_nodes));
                            cur_tiles = 0;
                        }
                        cur_nodes.push(Node { op: Operation::Fp32(g), after: vec![] });
                        cur_tiles += tc;
                        r0 += r_blk;
                    }
                    col0 += cols;
                }
                if !cur_nodes.is_empty() {
                    chunks.push(cur_nodes);
                }
            } else {
                let mut nodes = Vec::new();
                let _ = emit_bf16_nk_rows(
                    rows,
                    hp.dim,
                    hp.vocab_size,
                    [h_in, hw.output_w, s_logits],
                    &[],
                    &mut nodes,
                )?;
                chunks.push(nodes);
            }
            Ok(chunks)
        };

        let all_chunks = build_chunks(&hp)?;
        {
            let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
            let live = guard
                .as_mut()
                .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
            let reclaim = |live: &mut LiveCardSession, mode: ReclaimMode| match mode {
                ReclaimMode::Full => release_all_caches_sparing(
                    live, self.arena.rank, "plain_lm_head", self.profile_enabled,
                    &mut self.wide_moe_cache, &mut self.prefill_cache,
                    &mut self.decode_cache, &mut self.mtp_cache, &[], &[],
                ),
                tier => make_all_caches_room(
                    live, tier, self.arena.rank, "plain_lm_head", self.profile_enabled,
                    &mut self.wide_moe_cache, &mut self.prefill_cache,
                    &mut self.decode_cache, &mut self.mtp_cache, &[], &[],
                    self.prefill_options.tiles.share_lanes,
                ),
            };
            let prepared = try_single_or_flush(
                live,
                |s| &s.sram_guard,
                |s| s.session.free_command_pages(),
                |live| {
                    let mut prepared = Vec::with_capacity(all_chunks.len());
                    for (ci, nodes) in all_chunks.iter().enumerate() {
                        let mut bound = false;
                        let res = live.session.prepare_tiled_windows(|b| {
                            let wired = b.with_tiled_dependencies(nodes.clone())?;
                            bound = true;
                            Ok(wired)
                        });
                        match res {
                            Ok(dag) => prepared.push(dag),
                            Err(e) => {
                                for prev in prepared {
                                    let _ = live.session.release(prev);
                                }
                                return Err(Admission::Single.refused(
                                    bound,
                                    e,
                                    &format!("prepare MTP head chunk {ci}"),
                                ));
                            }
                        }
                    }
                    Ok(prepared)
                },
                reclaim,
            )?
            .ok_or("unexpected split MTP head prepare")?;
            let refs: Vec<&PreparedDag> = prepared.iter().collect();
            let run_res = live
                .session
                .run_sequence(&refs)
                .map_err(|e| format!("run MTP head: {e}"));
            for d in prepared {
                let _ = live.session.release(d);
            }
            run_res?;
        }
        }

        self.read_plain_scores(s_logits, rows, &hp)
    }

    fn read_plain_scores(
        &mut self,
        s_logits: Span,
        rows: u32,
        hp: &HeadWeightsPlan,
    ) -> Result<(Vec<i32>, Vec<f32>), String> {
        let l_raw = self.download_bytes(s_logits)?;
        let logits_f32: Vec<f32> = if hp.logits_in_fp32() {
            l_raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        } else {
            l_raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect()
        };
        let vocab = hp.vocab_size as usize;
        let mut argmax = Vec::with_capacity(rows as usize);
        for r in 0..(rows as usize) {
            let row = &logits_f32[r * vocab..(r + 1) * vocab];
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (idx, &v) in row.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = idx;
                }
            }
            argmax.push(best_i as i32);
        }
        Ok((argmax, logits_f32))
    }
}

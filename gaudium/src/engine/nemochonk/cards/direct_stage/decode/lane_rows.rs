//! Runs the rows of one lane, with prepared programs or step by step.

use super::*;

// A masked file-expert prompt can end at any of sixteen short widths.
// Caching each one separately displaces even the aligned prompt programs.
// TODO(proof #1217): with resident prompt widths, short reads add no decode cache entries.
fn cache_short_read(rows: u32, resident_tail: u32) -> bool {
    resident_tail == 0 && rows <= GDP_CHUNK_TOKENS
}

#[test]
fn short_prompt_widths_leave_the_resident_experts_in_place() {
    for rows in 1..=GDP_CHUNK_TOKENS {
        assert!(cache_short_read(rows, 0));
        assert!(!cache_short_read(rows, 128));
        assert!(!cache_short_read(rows, 1024));
    }
    assert!(!cache_short_read(GDP_CHUNK_TOKENS + 1, 0));
}

// TODO(proof #1217): cover each prompt row once using only admitted widths and aligned wide starts.
pub(in crate::engine::nemochonk::cards) fn packed_prompt_segments(start: u64, rows: u32, limit: u32) -> Result<Vec<(u64, u32, bool)>, String> {
    let cap = 1u32 << limit.clamp(32, 4096).ilog2();
    start.checked_add(u64::from(rows)).ok_or("prompt end overflow")?;
    let mut parts = Vec::new();
    let mut done = 0;
    while done < rows {
        let pos = start + u64::from(done);
        let left = rows - done;
        let lead = (pos % u64::from(GDP_CHUNK_TOKENS)) as u32;
        let n = if lead != 0 {
            left.min(GDP_CHUNK_TOKENS - lead).min(8)
        } else if left < 32 {
            left.min(8)
        } else {
            (1u32 << left.ilog2()).min(cap)
        };
        parts.push((pos, n, n >= 32));
        done += n;
    }
    Ok(parts)
}

#[test]
fn lbf16_trunk_prompt_tiles_cover_unaligned_edges() {
    for pos in 0..16 {
        for rows in (1..=1024).chain([1043, 2048, 4096, 8193]) {
            let mut next = pos;
            for (at, n, wide) in packed_prompt_segments(pos, rows, 4096).unwrap() {
                assert_eq!(at, next);
                assert!(if wide {
                    at % 16 == 0 && n.is_power_of_two() && (32..=4096).contains(&n)
                } else {
                    (1..=8).contains(&n)
                });
                next += u64::from(n);
            }
            assert_eq!(next, pos + u64::from(rows));
        }
    }
    for width in [1024, 2048, 4096] {
        let parts = packed_prompt_segments(0, 4096, width).unwrap();
        assert_eq!(parts.len() as u32, 4096 / width);
        assert!(parts.iter().all(|&(_, n, wide)| wide && n == width));
    }
    assert!(packed_prompt_segments(u64::MAX, 2, 1024).is_err());
}

impl DirectStageBackend {
    /// Executes `rows` consecutive tokens of `lane` starting at `start_pos` through all hosted
    /// trunk blocks on this card stage (plus embedding on rank `0` and final head on rank `N - 1`).
    ///
    /// Handles ANY `rows` (`1..=border_rows`) and ANY `start_pos` by automatically splitting into
    /// alignment-safe segments (`1..=16` via `gdp_grid`, `16`-aligned wide tiles via `GdpTile`).
    ///
    /// `ExpertClass::Writing` works in the memory of writing steps, `Reading` in that of tiles.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn exec_lane_rows(
        &mut self,
        lane: usize,
        start_pos: u64,
        rows: u32,
        input_tokens: &[i32],
        border_row_offset: u32,
        snapshot_for_rollback: bool,
        want_all_logits: bool,
        want_last_row_head: bool,
        want_all_hidden: bool,
        expert_class: ExpertClass,
        probe_blocks: Option<&BTreeSet<usize>>,
    ) -> Result<LaneRowsOutput, String> {
        let run = |b: &mut Self| {
            b.exec_lane_rows_between(
                lane, start_pos, rows, input_tokens, &[], border_row_offset, snapshot_for_rollback,
                want_all_logits, want_last_row_head, want_all_hidden, expert_class, probe_blocks,
                &mut NoBreak,
            )
        };
        match expert_class {
            ExpertClass::Writing => self.with_step_memory(run),
            ExpertClass::Reading => run(self),
        }
    }

    /// Whether these rows of a lane run one prepared decode program, as far as the stage decides it.
    pub(in crate::engine::nemochonk::cards::direct_stage) fn runs_decode_program(
        &self,
        lane: usize,
        start_pos: u64,
        rows: u32,
        snapshot_for_rollback: bool,
        expert_class: ExpertClass,
    ) -> Result<bool, String> {
        let has_soft_override = self.arena.rank == 0
            && self.lane_states[lane]
                .soft_embeddings
                .range(start_pos..start_pos.saturating_add(u64::from(rows)))
                .next()
                .is_some();
        let conv_side_ok = self
            .bound_lane(lane)?
            .gdp
            .first()
            .is_none_or(|g| g.conv_side() >= rows);
        let unified_rows_ok = match expert_class {
            ExpertClass::Writing => {
                rows <= UNIFIED_WRITING_MAX_ROWS && (!snapshot_for_rollback || conv_side_ok)
            }
            ExpertClass::Reading => {
                cache_short_read(rows, self.prefill_options.resident_tail)
                    && (if self.prefill_buckets || self.checked_tiles() {
                        !snapshot_for_rollback || conv_side_ok
                    } else {
                        conv_side_ok
                    })
            }
        };
        // Wider readouts run the same packed head in chunks of eight in run_final_head.
        let packed_head = self.arena.formats.lbf16_head && self.arena.head.is_some();
        Ok(
            (!(packed_head || self.checked_tiles()) || rows <= 8)
                && !self.bypass_decode_cache
                && !has_soft_override
                && unified_rows_ok
                && self.tap_writer.is_none()
                && ((expert_class == ExpertClass::Writing && rows <= self.arena.reader_rows && self.arena.step_readers.is_some())
                    || !self.observations.as_ref().is_some_and(|o| o.active(lane))),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine::nemochonk::cards::direct_stage) fn exec_lane_rows_between(
        &mut self,
        lane: usize,
        start_pos: u64,
        rows: u32,
        input_tokens: &[i32],
        mtp_prime_tokens: &[i32],
        border_row_offset: u32,
        snapshot_for_rollback: bool,
        want_all_logits: bool,
        want_last_row_head: bool,
        want_all_hidden: bool,
        expert_class: ExpertClass,
        probe_blocks: Option<&BTreeSet<usize>>,
        between: &mut dyn TileBreak<Self>,
    ) -> Result<LaneRowsOutput, String> {
        if lane >= self.arena.lanes {
            return Err(format!("lane {lane} >= {}", self.arena.lanes));
        }
        if rows == 0 {
            return Ok(LaneRowsOutput::default());
        }
        if expert_class == ExpertClass::Writing {
            if let Some(obs) = &self.observations {
                obs.check_proposal(lane, start_pos)?;
            }
        }
        if mtp_prime_tokens.len() > rows as usize {
            return Err(format!(
                "mtp_prime_tokens len {} > rows {rows}",
                mtp_prime_tokens.len()
            ));
        }
        if self.arena.rank == 0 && input_tokens.len() < rows as usize {
            return Err(format!(
                "rank 0 expected {} input tokens, got {}",
                rows,
                input_tokens.len()
            ));
        }

        let base = self.arena_base()?;
        let d = self.spec.dim as u32;
        let s = self.spec.wide_residual.num_residuals as u32;
        let vocab = self.spec.vocab_size as u32;
        let row_stream_bytes = u64::from(d) * u64::from(s) * 2;
        let scratch_base = self.arena.scratch.bind(base)?;
        let border_rx_base = self.arena.border_rx.bind(base)?;
        let border_tx_base = self.arena.border_tx.bind(base)?;
        let is_first_stage = self.arena.rank == 0;
        let is_last_stage = self.arena.rank + 1 == self.arena.world_size;
        if (!is_first_stage || !is_last_stage)
            && border_row_offset.saturating_add(rows) > self.arena.border_rows
        {
            return Err(format!(
                "stage {} border rows {}+{} exceed arena.border_rows {}",
                self.arena.rank, border_row_offset, rows, self.arena.border_rows
            ));
        }

        // (the worker reports the steps of a request; a tool that runs the card itself does not)
        if !self.live.in_request() {
            self.live.set_phase(
                if rows > 1 { "prefill" } else { "decode" },
                &format!(
                    "stage {} lane {lane} pos {start_pos} rows {rows}",
                    self.arena.rank
                ),
            );
        }

        // Fast path: reuse cached joined decode/verify `PreparedDag`s (0 ms per-token prepare,
        // 1 control-slab upload, 1 `run_sequence` across joined multi-block groups).
        // Under `GAUDIUM_NEMO_PREFILL_BUCKETS=1`, short canonical prompt tiles (`<= 16` rows,
        // e.g. `1, 4, 16`) also take this cached path on rank `N - 1` (and 1-card Nano),
        // keeping only the last row's head output and priming any `mtp_prime_tokens` via cached
        // `mtp_cache` entries instead of falling through to uncached block-by-block compiles.
        let decode_tile_fast = (self.prefill_buckets || self.checked_tiles())
            && expert_class == ExpertClass::Reading
            && !snapshot_for_rollback
            && !want_all_logits;
        if probe_blocks.is_none()
            && (decode_tile_fast || (!want_last_row_head && !want_all_hidden))
            && self.runs_decode_program(lane, start_pos, rows, snapshot_for_rollback, expert_class)?
        {
            let need_head =
                want_all_logits || (is_last_stage && (want_last_row_head || want_all_hidden));
            let mut out = self.exec_cached_decode_rows(
                lane,
                start_pos,
                rows,
                input_tokens,
                border_row_offset,
                need_head,
                expert_class,
            )?;
            if is_last_stage && !want_all_logits {
                if want_all_hidden && !mtp_prime_tokens.is_empty() && self.arena.mtp.is_some() {
                    let n_prime = u32::try_from(mtp_prime_tokens.len())
                        .map_err(|_| "cached short tile mtp_prime_tokens len overflow")?;
                    let dim_usize = d as usize;
                    let prime_h_len = (n_prime as usize) * dim_usize;
                    if out.last_hidden_bf16.len() < prime_h_len {
                        return Err(format!(
                            "cached short tile hidden len {} < required {prime_h_len} for MTP prime",
                            out.last_hidden_bf16.len()
                        ));
                    }
                    let prime_h = out.last_hidden_bf16[..prime_h_len].to_vec();
                    self.with_step_memory(|b| {
                        b.prime_mtp_from_host(lane, start_pos, mtp_prime_tokens, &prime_h)
                    })?;
                    out.online_mtp_primed_rows = n_prime;
                    let (first_keep, _keep) = draft::unprimed_rows(rows, n_prime)?;
                    let keep_start = (first_keep as usize) * dim_usize;
                    if keep_start > 0 && keep_start < out.last_hidden_bf16.len() {
                        out.last_hidden_bf16.drain(..keep_start);
                    }
                }
                if want_last_row_head {
                    if out.argmax_tokens.len() > 1 {
                        let last = *out.argmax_tokens.last().unwrap();
                        out.argmax_tokens.clear();
                        out.argmax_tokens.push(last);
                    }
                    let vocab_usize = vocab as usize;
                    if out.logits_f32.len() > vocab_usize {
                        let keep_from = out.logits_f32.len() - vocab_usize;
                        out.logits_f32.drain(..keep_from);
                    }
                }
            }
            return Ok(out);
        }

        let mut out = LaneRowsOutput::default();

        let segments = if self.checked_tiles() && decode_tile_fast {
            packed_prompt_segments(start_pos, rows, self.arena.border_rows)?
        } else {
            plan_stage_segments_for(start_pos, rows, self.max_wide_sub_rows(), snapshot_for_rollback)
        };
        let mut done = 0u32;
        for (seg_idx, &(cur_pos, sub_rows, _use_wide)) in segments.iter().enumerate() {
            let is_final_seg = seg_idx + 1 == segments.len();
            let seg_prime_start = (done as usize).min(mtp_prime_tokens.len());
            let seg_prime_end = ((done + sub_rows) as usize).min(mtp_prime_tokens.len());
            let seg_mtp_prime = &mtp_prime_tokens[seg_prime_start..seg_prime_end];

            let seg_has_soft = is_first_stage
                && self.lane_states[lane]
                    .soft_embeddings
                    .range(cur_pos..cur_pos.saturating_add(u64::from(sub_rows)))
                    .next()
                    .is_some();

            let width = self.prompt_width(cur_pos, sub_rows, border_row_offset + done, expert_class);
            // Under `GAUDIUM_NEMO_PREFILL_BUCKETS=1`, normalize any non-zero GDP conv slot back
            // to slot 0 via one tiny on-card EDMA before wide cached prefill so canonical buckets
            // (`1024..=32`) always hit the single `conv_slot_in = 0` program key even after odd
            // waves (`256/128/64/32`) or unaligned multi-turn prefix alignment tiles.
            if (self.prefill_buckets || self.checked_tiles())
                && !self.bypass_decode_cache
                && !seg_has_soft
                && !snapshot_for_rollback
                && probe_blocks.is_none()
                && self.tap_writer.is_none()
                && !want_all_logits
                && width >= 32
                && width.is_multiple_of(GDP_CHUNK_TOKENS)
                && cur_pos.is_multiple_of(u64::from(GDP_CHUNK_TOKENS))
            {
                self.normalize_conv_slots_to_zero(lane)?;
            }

            if let Some((ctx_bucket, conv_slot_in)) = can_use_cached_prefill(
                self.bypass_decode_cache || seg_has_soft,
                snapshot_for_rollback,
                probe_blocks.is_some() || self.tap_writer.is_some()
                    || self.observations.as_ref().is_some_and(|o| o.active(lane)),
                want_all_logits,
                cur_pos,
                width,
                sub_rows,
                &self.lane_states[lane].conv_slot,
                self.arena.lane_state.capacity_len as u32,
            ) {
                let sub_toks: &[i32] = if is_first_stage {
                    &input_tokens[done as usize..(done + sub_rows) as usize]
                } else {
                    &[]
                };
                if self.exec_cached_prefill_segment(
                    lane,
                    cur_pos,
                    width,
                    sub_rows,
                    sub_toks,
                    seg_mtp_prime,
                    border_row_offset + done,
                    ctx_bucket,
                    conv_slot_in,
                    want_all_hidden,
                    want_last_row_head && is_final_seg,
                    expert_class,
                    &mut out,
                    between,
                )? {
                    done += sub_rows;
                    if !is_final_seg {
                        self.let_steps_in(between)?;
                    }
                    continue;
                }
                // A declined masked tile runs through the ordinary path below at its logical width.
            }

            if self.checked_tiles() && sub_rows > 1024 {
                return Err("extended prefill requires the admitted cached program".into());
            }
            if self.checked_tiles() {
                if !decode_tile_fast || sub_rows > 8 || probe_blocks.is_some()
                    || !self.runs_decode_program(lane, cur_pos, sub_rows, false, expert_class)?
                {
                    return Err(
                        "exact prompt tiles require cached execution without taps or embedding overrides".into(),
                    );
                }
                // The eligibility check above guarantees the cached fast path on the short call.
                let toks = if is_first_stage { &input_tokens[done as usize..(done + sub_rows) as usize] } else { &[] };
                let part = self.exec_lane_rows_between(
                    lane, cur_pos, sub_rows, toks, seg_mtp_prime, border_row_offset + done, false, false,
                    want_last_row_head && is_final_seg, want_all_hidden, expert_class, None, between,
                )?;
                out.online_mtp_primed_rows += part.online_mtp_primed_rows;
                if is_final_seg || part.online_mtp_primed_rows < sub_rows {
                    out.last_hidden_bf16.extend(part.last_hidden_bf16);
                }
                if is_final_seg && want_last_row_head {
                    out.argmax_tokens = part.argmax_tokens;
                    out.logits_f32 = part.logits_f32;
                    out.lists = part.lists;
                }
                done += sub_rows;
                if !is_final_seg { self.let_steps_in(between)?; }
                continue;
            }
            let mut sc = ScratchBump::new(scratch_base);
            let s_toks = sc.alloc(u64::from(sub_rows) * 4)?;
            let s_emb_tmp = sc.take(d, sub_rows, 2)?;
            let st_a = sc.take(d * s, sub_rows, 2)?;
            let st_b = sc.take(d * s, sub_rows, 2)?;
            let st_c = sc.take(d * s, sub_rows, 2)?;
            let s_out_pos = sc.take(self.dsa_geom.topk, sub_rows, 4)?;
            let block_work = sc.remaining_span()?;

            let rx_sub = if !is_first_stage {
                Some(
                    border_rx_base
                        .subspan(
                            u64::from(border_row_offset + done) * row_stream_bytes,
                            u64::from(sub_rows) * row_stream_bytes,
                        )
                        .map_err(|e| e.to_string())?,
                )
            } else {
                None
            };
            let tx_sub = if !is_last_stage {
                Some(
                    border_tx_base
                        .subspan(
                            u64::from(border_row_offset + done) * row_stream_bytes,
                            u64::from(sub_rows) * row_stream_bytes,
                        )
                        .map_err(|e| e.to_string())?,
                )
            } else {
                None
            };

            // Stage input streams (`st_a` from embed on rank 0, else `rx_sub` on ranks > 0).
            let mut cur_streams = if is_first_stage {
                let run_emb = self.step_profile.run_us;
                let emb_span = self
                    .arena
                    .tok_embeddings
                    .ok_or("rank 0 missing tok_embeddings")?
                    .bind(base)?;
                let sub_toks = &input_tokens[done as usize..(done + sub_rows) as usize];
                self.upload_i32s(s_toks, sub_toks)?;

                // Collect any staged soft-token overrides (e.g. encoded `[IMG]` patches) in this segment.
                let seg_end = cur_pos + u64::from(sub_rows);
                let soft_hits: Vec<(u32, Vec<u16>)> = self.lane_states[lane]
                    .soft_embeddings
                    .range(cur_pos..seg_end)
                    .map(|(&pos, vec)| ((pos - cur_pos) as u32, vec.clone()))
                    .collect();

                if soft_hits.is_empty() {
                    self.run_compute_dag(&[], |b, bank| {
                        let launcher = BankLauncher { binder: b, bank };
                        let mut nodes = Vec::new();
                        let _ = emit_embed_and_wres_init(
                            &launcher,
                            vocab,
                            d,
                            s,
                            sub_rows,
                            emb_span,
                            s_toks,
                            s_emb_tmp,
                            st_a,
                            &[],
                            &mut nodes,
                        )?;
                        Ok(nodes)
                    })?;
                } else {
                    // 1. Embed text tokens into `s_emb_tmp`.
                    self.run_compute_dag(&[], |b, bank| {
                        let launcher = BankLauncher { binder: b, bank };
                        let l_emb = launcher.launch(
                            K::Embed,
                            &[
                                (emb_span, &[d, vocab]),
                                (s_toks, &[sub_rows]),
                                (s_emb_tmp, &[d, sub_rows]),
                            ],
                            &[],
                            space_1d(sub_rows)?,
                        )?;
                        Ok(vec![Node { op: Operation::Tpc(l_emb), after: vec![] }])
                    })?;
                    // 2. Patch contiguous runs of soft-token rows directly into `s_emb_tmp` (1 PDMA per image!).
                    let d_usize = d as usize;
                    let row_b = u64::from(d) * 2;
                    let mut idx = 0usize;
                    while idx < soft_hits.len() {
                        let run_start = soft_hits[idx].0;
                        let mut run_end = run_start + 1;
                        let mut end_idx = idx + 1;
                        while end_idx < soft_hits.len() && soft_hits[end_idx].0 == run_end {
                            run_end += 1;
                            end_idx += 1;
                        }
                        let run_rows = run_end - run_start;
                        let mut payload = Vec::with_capacity((run_rows as usize) * d_usize * 2);
                        for (_, row_bf16) in &soft_hits[idx..end_idx] {
                            if row_bf16.len() != d_usize {
                                return Err(format!(
                                    "soft embedding dim {} != model dim {d_usize}",
                                    row_bf16.len()
                                ));
                            }
                            for &v in row_bf16 {
                                payload.extend_from_slice(&v.to_le_bytes());
                            }
                        }
                        let dst = s_emb_tmp
                            .subspan(u64::from(run_start) * row_b, u64::from(run_rows) * row_b)
                            .map_err(|e| format!("soft embed subspan: {e}"))?;
                        self.upload_bytes(dst, &payload)?;
                        idx = end_idx;
                    }
                    // 3. Broadcast patched embeddings to all `S` wide residual streams (`st_a`).
                    self.run_compute_dag(&[], |b, bank| {
                        let launcher = BankLauncher { binder: b, bank };
                        let mut nodes = Vec::new();
                        let _ = emit_wres_init(
                            &launcher,
                            d,
                            s,
                            sub_rows,
                            s_emb_tmp,
                            st_a,
                            &[],
                            &mut nodes,
                        )?;
                        Ok(nodes)
                    })?;
                }
                self.step_profile.embed_us += (self.step_profile.run_us - run_emb).max(0.0);
                st_a
            } else {
                rx_sub.ok_or("non-first stage missing rx_sub")?
            };

            let mut ping = false; // alternates target between st_b and st_a
            let n_blocks = self.arena.blocks.len();

            for bi in 0..n_blocks {
                let blk_plan = self.arena.blocks[bi].clone();
                let is_last_blk = bi + 1 == n_blocks;
                let has_ffn = !matches!(blk_plan.ffn, FfnWeightsPlan::None);

                let block_in = cur_streams;
                let target_out = if is_last_blk && !is_last_stage {
                    tx_sub.ok_or("non-last stage missing tx_sub")?
                } else {
                    let candidate = if ping { st_a } else { st_b };
                    ping = !ping;
                    if candidate.overlaps(block_in) {
                        let alt = if ping { st_a } else { st_b };
                        ping = !ping;
                        alt
                    } else {
                        candidate
                    }
                };
                let post_mixer = if has_ffn { st_c } else { target_out };

                // Sublayer 1: Mixer (GDP or Sparse MQA), sub-chunked at <= 1,024 rows on large tiles.
                match &blk_plan.mixer {
                    MixerWeightsPlan::Gdp(gp) => {
                        let run_g = self.step_profile.run_us;
                        let mut r0 = 0u32;
                        while r0 < sub_rows {
                            let t = (sub_rows - r0).min(PREFILL_MIXER_CHUNK_ROWS);
                            let off_b = u64::from(r0) * row_stream_bytes;
                            let len_b = u64::from(t) * row_stream_bytes;
                            let bi_sub = block_in.subspan(off_b, len_b).map_err(|e| e.to_string())?;
                            let pm_sub = post_mixer.subspan(off_b, len_b).map_err(|e| e.to_string())?;
                            self.run_gdp_mixer(
                                lane,
                                blk_plan.block_idx,
                                gp,
                                blk_plan.mixer_slice.offset,
                                cur_pos + u64::from(r0),
                                t,
                                snapshot_for_rollback,
                                bi_sub,
                                pm_sub,
                                block_work,
                            )?;
                            r0 += t;
                        }
                        self.step_profile.gdp_us += (self.step_profile.run_us - run_g).max(0.0);
                    }
                    MixerWeightsPlan::SparseMqa(sp) => {
                        let run_s = self.step_profile.run_us;
                        let opos_row_bytes = u64::from(self.dsa_geom.topk) * 4;
                        let mut r0 = 0u32;
                        while r0 < sub_rows {
                            let t = (sub_rows - r0).min(PREFILL_MIXER_CHUNK_ROWS);
                            let off_b = u64::from(r0) * row_stream_bytes;
                            let len_b = u64::from(t) * row_stream_bytes;
                            let bi_sub = block_in.subspan(off_b, len_b).map_err(|e| e.to_string())?;
                            let pm_sub = post_mixer.subspan(off_b, len_b).map_err(|e| e.to_string())?;
                            let opos_sub = s_out_pos
                                .subspan(u64::from(r0) * opos_row_bytes, u64::from(t) * opos_row_bytes)
                                .map_err(|e| e.to_string())?;
                            self.run_trunk_sparse_mixer(
                                lane,
                                blk_plan.block_idx,
                                sp,
                                blk_plan.mixer_slice.offset,
                                cur_pos + u64::from(r0),
                                t,
                                bi_sub,
                                pm_sub,
                                opos_sub,
                                block_work,
                            )?;
                            r0 += t;
                        }
                        self.step_profile.sparse_us += (self.step_profile.run_us - run_s).max(0.0);
                    }
                }

                // Sublayer 2: FFN (None, Dense, or ShortcutMoE reading BOTH block_in & post_mixer!).
                let block_out = match (&blk_plan.ffn_slice, &blk_plan.ffn) {
                    (None, FfnWeightsPlan::None) => post_mixer,
                    (Some(fsl), FfnWeightsPlan::Dense(dp)) => {
                        let run_d = self.step_profile.run_us;
                        let d_cfg = self.dense_cfgs[&blk_plan.block_idx].clone();
                        let dw = dp.bind(fsl.bind(base)?)?;
                        let mut r0 = 0u32;
                        while r0 < sub_rows {
                            let t = (sub_rows - r0).min(PREFILL_MIXER_CHUNK_ROWS);
                            let off_b = u64::from(r0) * row_stream_bytes;
                            let len_b = u64::from(t) * row_stream_bytes;
                            let pm_sub = post_mixer.subspan(off_b, len_b).map_err(|e| e.to_string())?;
                            let out_sub = target_out.subspan(off_b, len_b).map_err(|e| e.to_string())?;
                            let d_sc_layout = DenseFfnScratchLayout::plan(&d_cfg, t)?;
                            let mut f_sc = ScratchBump::new(block_work);
                            let s_fsc = f_sc.alloc(d_sc_layout.total_bytes)?;
                            self.run_compute_dag(&[], |b, bank| {
                                let launcher = BankLauncher { binder: b, bank };
                                let mut nodes = Vec::new();
                                let _ = emit_dense_ffn(
                                    &launcher,
                                    &d_cfg,
                                    &dw,
                                    pm_sub,
                                    out_sub,
                                    s_fsc,
                                    t,
                                    &[],
                                    &mut nodes,
                                )?;
                                Ok(nodes)
                            })?;
                            r0 += t;
                        }
                        self.step_profile.dense_us += (self.step_profile.run_us - run_d).max(0.0);
                        target_out
                    }
                    (Some(fsl), FfnWeightsPlan::ShortcutMoe(mp)) => {
                        let run_m = self.step_profile.run_us;
                        if self.routes.is_some() || !self.moe_v2_plans.is_empty() {
                            let mut r0 = 0u32;
                            while r0 < sub_rows {
                                let t = (sub_rows - r0).min(MAX_WIDE_MOE_ROWS);
                                let off_b = u64::from(r0) * row_stream_bytes;
                                let len_b = u64::from(t) * row_stream_bytes;
                                let bi_sub = block_in
                                    .subspan(off_b, len_b)
                                    .map_err(|e| e.to_string())?;
                                let pm_sub = post_mixer
                                    .subspan(off_b, len_b)
                                    .map_err(|e| e.to_string())?;
                                let out_sub = target_out
                                    .subspan(off_b, len_b)
                                    .map_err(|e| e.to_string())?;
                                self.run_cached_wide_moe(
                                    blk_plan.block_idx,
                                    mp,
                                    *fsl,
                                    t,
                                    expert_class,
                                    bi_sub,
                                    pm_sub,
                                    out_sub,
                                    block_work,
                                    between,
                                )?;
                                r0 += t;
                            }
                        } else {
                            let m_cfg = self.moe_cfgs[&blk_plan.block_idx].clone();
                            let mw = mp.bind(fsl.bind(base)?)?;
                            let chunk_rows = sub_rows.min(MAX_MOE_CHUNK_ROWS);
                            let m_sc_layout = MoeScratchLayout::plan(&m_cfg, chunk_rows)?;
                            let mut f_sc = ScratchBump::new(block_work);
                            let s_fsc = f_sc.alloc(m_sc_layout.total_bytes)?;
                            let mut r0 = 0u32;
                            while r0 < sub_rows {
                                let t = (sub_rows - r0).min(MAX_MOE_CHUNK_ROWS);
                                let off_b = u64::from(r0) * row_stream_bytes;
                                let len_b = u64::from(t) * row_stream_bytes;
                                let bi_sub = block_in
                                    .subspan(off_b, len_b)
                                    .map_err(|e| e.to_string())?;
                                let pm_sub = post_mixer
                                    .subspan(off_b, len_b)
                                    .map_err(|e| e.to_string())?;
                                let out_sub = target_out
                                    .subspan(off_b, len_b)
                                    .map_err(|e| e.to_string())?;
                                self.run_compute_dag(&[], |b, bank| {
                                    let launcher = BankLauncher { binder: b, bank };
                                    let mut nodes = Vec::new();
                                    let _ = emit_shortcut_moe(
                                        &launcher,
                                        &m_cfg,
                                        &mw,
                                        bi_sub,
                                        pm_sub,
                                        out_sub,
                                        s_fsc,
                                        t,
                                        &[],
                                        &[],
                                        &mut nodes,
                                    )?;
                                    Ok(nodes)
                                })?;
                                r0 += t;
                            }
                        }
                        self.step_profile.moe_us += (self.step_profile.run_us - run_m).max(0.0);
                        target_out
                    }
                    _ => return Err(format!("block {} ffn slice mismatch", blk_plan.block_idx)),
                };

                // Optional per-block streams readback for reference verification or GDMTAPS1 capture.
                let want_probe = probe_blocks.is_some_and(|set| set.contains(&blk_plan.block_idx));
                let want_tap = self
                    .tap_writer
                    .as_ref()
                    .is_some_and(|tw| tw.local_blocks().contains(&blk_plan.block_idx))
                    || self.observations.as_ref().is_some_and(|o| o.wants(lane, blk_plan.block_idx));
                if want_probe || want_tap {
                    let raw = self.download_bytes(block_out)?;
                    if want_probe {
                        let u16s: Vec<u16> = raw
                            .chunks_exact(2)
                            .map(|c| u16::from_le_bytes([c[0], c[1]]))
                            .collect();
                        out.block_streams_bf16
                            .entry(blk_plan.block_idx)
                            .or_default()
                            .extend_from_slice(&u16s);
                    }
                    if want_tap {
                        // Record stream 0 (`[sub_rows, dim]` BF16) into GDMTAPS1.
                        let mut stream0 = Vec::with_capacity((sub_rows as usize) * (d as usize) * 2);
                        let row_stride = (d as usize) * (s as usize) * 2;
                        let dim_bytes = (d as usize) * 2;
                        for r in 0..(sub_rows as usize) {
                            stream0.extend_from_slice(&raw[r * row_stride..r * row_stride + dim_bytes]);
                        }
                        if let Some(o) = self.observations.as_mut() {
                            o.retain(lane, blk_plan.block_idx, &stream0);
                        }
                        if let Some(tw) = self.tap_writer.as_mut() {
                            let mut map = BTreeMap::new();
                            map.insert(blk_plan.block_idx, stream0.as_slice());
                            let placeholder: Vec<i32>;
                            let toks_slice: &[i32] = if is_first_stage {
                                &input_tokens[done as usize..(done + sub_rows) as usize]
                            } else {
                                placeholder = vec![-1i32; sub_rows as usize];
                                &placeholder
                            };
                            let meta = TapStepMeta {
                                path_code: if sub_rows > 1 { 1 } else { 0 },
                                slot: lane as u32,
                                total_rows: sub_rows,
                                cursor: cur_pos,
                                toks_in: toks_slice,
                                toks_out: &[],
                                top1: &[],
                            };
                            tw.record_step(&meta, &map)?;
                        }
                    }
                }

                cur_streams = block_out;
            }

            // Final head / final norm on last stage (rank == N - 1).
            if is_last_stage {
                let run_hd = self.step_profile.run_us;
                let mut mtp_nested_run_us = 0.0f64;
                if want_all_logits {
                    let mut r0 = 0u32;
                    while r0 < sub_rows {
                        let t = (sub_rows - r0).min(HEAD_ALL_LOGITS_CHUNK);
                        let slice = cur_streams
                            .subspan(
                                u64::from(r0) * row_stream_bytes,
                                u64::from(t) * row_stream_bytes,
                            )
                            .map_err(|e| e.to_string())?;
                        let (argmax, logits, h_bf16) =
                            self.run_final_head(slice, t, block_work)?;
                        out.argmax_tokens.extend(argmax);
                        out.logits_f32.extend(logits);
                        out.last_hidden_bf16.extend(h_bf16);
                        r0 += t;
                    }
                } else if want_all_hidden {
                    if !seg_mtp_prime.is_empty() && self.arena.mtp.is_some() {
                        let (s_hfinal, rem_work) =
                            self.run_final_norm_only_in_hbm(cur_streams, sub_rows, block_work)?;
                        let mut last_row_h: Option<Vec<u16>> = None;
                        if want_last_row_head && is_final_seg {
                            let last_row = cur_streams
                                .subspan(u64::from(sub_rows - 1) * row_stream_bytes, row_stream_bytes)
                                .map_err(|e| e.to_string())?;
                            let (argmax, logits, h1) =
                                self.run_final_head(last_row, 1, rem_work)?;
                            out.argmax_tokens.extend(argmax);
                            out.logits_f32.extend(logits);
                            last_row_h = Some(h1);
                        }
                        let run_mtp0 = self.step_profile.run_us;
                        self.prime_mtp_from_hbm(
                            lane,
                            cur_pos,
                            seg_mtp_prime,
                            s_hfinal,
                            rem_work,
                            false,
                        )?;
                        mtp_nested_run_us += (self.step_profile.run_us - run_mtp0).max(0.0);
                        let n_prime = seg_mtp_prime.len() as u32;
                        out.online_mtp_primed_rows = out
                            .online_mtp_primed_rows
                            .checked_add(n_prime)
                            .ok_or("online_mtp_primed_rows overflow")?;
                        out.last_hidden_bf16 = match last_row_h.take() {
                            Some(h1) if sub_rows - n_prime <= 1 => h1,
                            _ => self.unprimed_tail(s_hfinal, sub_rows, n_prime)?,
                        };
                    } else {
                        let h_bf16 = self.run_final_norm_only(cur_streams, sub_rows, block_work)?;
                        out.last_hidden_bf16.extend(h_bf16);
                        if want_last_row_head && is_final_seg {
                            let last_row = cur_streams
                                .subspan(u64::from(sub_rows - 1) * row_stream_bytes, row_stream_bytes)
                                .map_err(|e| e.to_string())?;
                            let (argmax, logits, _) =
                                self.run_final_head(last_row, 1, block_work)?;
                            out.argmax_tokens.extend(argmax);
                            out.logits_f32.extend(logits);
                        }
                    }
                } else if want_last_row_head && is_final_seg {
                    let last_row = cur_streams
                        .subspan(u64::from(sub_rows - 1) * row_stream_bytes, row_stream_bytes)
                        .map_err(|e| e.to_string())?;
                    let (argmax, logits, h_bf16) = self.run_final_head(last_row, 1, block_work)?;
                    out.argmax_tokens.extend(argmax);
                    out.logits_f32.extend(logits);
                    out.last_hidden_bf16.extend(h_bf16);
                }
                self.step_profile.head_us += (self.step_profile.run_us - run_hd - mtp_nested_run_us).max(0.0);
            }

            done += sub_rows;
        }

        self.lane_states[lane].pos = start_pos + u64::from(rows);
        Ok(out)
    }
}

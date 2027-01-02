//! Opens a stage, runs its programs and copies, and serves the worker's requests ([`CardStageBackend`]).

mod open;
mod run;
mod prefix;
use crate::engine::multi_card::worker::{PrefixPart, PrefixData};

use super::*;
use crate::engine::multi_card::worker::WorkerCmd;

impl LaneGdpCheckpoint {
    fn restore_parts(&self, bound: &BoundLaneState, pos: u64) -> Result<Vec<(Span, &[u8])>, String> {
        if [self.gdp_state.len(), self.gdp_conv.len(), self.gdp_kp.len(), self.gdp_p.len(), self.conv_slot.len()]
            .into_iter().any(|n| n != bound.gdp.len())
        {
            return Err("restore_lane_checkpoint GDP block count mismatch".into());
        }
        let mut parts = Vec::new();
        for (i, block) in bound.gdp.iter().enumerate() {
            let g = block.checkpoint(pos, self.conv_slot[i]).map_err(|e| e.to_string())?;
            for (span, data) in [
                (Some(g.state), Some(self.gdp_state[i].as_slice())),
                (Some(g.conv), Some(self.gdp_conv[i].as_slice())),
                (g.kp, self.gdp_kp[i].as_deref()),
                (g.p, self.gdp_p[i].as_deref()),
            ] {
                match (span, data) {
                    (Some(dst), Some(bytes)) if dst.bytes() == bytes.len() as u64 => parts.push((dst, bytes)),
                    (None, None) => {}
                    _ => return Err(format!("invalid GDP checkpoint payload for block {i}")),
                }
            }
        }
        Ok(parts)
    }
}

/// The parts of the caller's HBM arena that belong to this rank.
fn stage_hbm_report(
    arena: &StageArenaPlan, vision: u64, transport: u64, readers: u64,
) -> Result<crate::engine::mem_report::MemReport, String> {
    use crate::engine::mem_report::MemReport;
    use crate::decisions::HbmCat;

    let mut report = MemReport::new();
    let summary = arena.lane_state.summary;
    let kv = u64::from(summary.lanes)
        * (summary.trunk_kv_bytes_per_lane + summary.trunk_indexer_bytes_per_lane + summary.mtp_bytes_per_lane);
    let state = arena.state_bytes.checked_sub(kv).ok_or("stage cache exceeds its lane state")?;
    let kept_scores = arena.kept_scores.map_or(0, |span| span.bytes);
    let (step_scratch, step_rx, step_tx) = arena.step_mem.as_ref().map_or((0, 0, 0), |m| {
        (m.scratch.bytes, m.border_rx.bytes, m.border_tx.bytes)
    });

    report.add(HbmCat::CatWeights, "target-weights", "embeddings, trunk, head and drafter", arena.weight_bytes);
    report.add(HbmCat::CatKv, "kv-target", "attention, indexer and drafter caches", kv);
    report.add(HbmCat::CatCheckpoints, "gdp-state", "recurrent and causal convolution state", state);
    report.add(HbmCat::CatScratch, "prefill-scratch", "prompt tile workspace", arena.scratch_bytes);
    report.add(HbmCat::CatScratch, "decode-scratch", "writing step workspace", step_scratch);
    report.add(HbmCat::CatScratch, "kept-scores", "retained writing scores", kept_scores);
    report.add(HbmCat::CatOther, "transport", "arena borders", arena.border_bytes + step_rx + step_tx);
    // The earlier arena sections already include their alignment from the layout cursor.
    let line_padding: u64 = [kept_scores, step_scratch, step_rx, step_tx]
        .into_iter().map(|bytes| bytes.next_multiple_of(CACHE_LINE) - bytes).sum();
    // TODO(proof #1217): no unnamed HBM span counts as arena alignment or SDK headroom.
    if report.total_bytes() + line_padding != arena.layout_hbm_bytes {
        return Err("stage HBM report does not enumerate the arena layout".into());
    }
    let page_padding = arena.total_hbm_bytes - arena.layout_hbm_bytes;
    report.add(HbmCat::CatOther, "session", "arena alignment", line_padding + page_padding);
    report.add(HbmCat::CatOther, "transport", "separate border banks", transport);
    report.add(HbmCat::CatOther, "vision", "tower and workspace", vision);
    report.add(HbmCat::CatOther, "direct-insight", "reader workspace", readers);
    Ok(report)
}

#[test]
fn every_nano_and_flash_rank_accounts_for_its_aligned_arena() {
    use crate::engine::nemochonk::{
        cards::{pci::parse_pci_list, placement::{plan_placement, CardBudget, PlacementRequest, SpecPlacementOpts}},
        spec::tests::{flash_spec_for_tests, nano_spec_for_tests},
    };

    let nano = nano_spec_for_tests();
    let flash = flash_spec_for_tests();
    let one = "01:00.0";
    let two = "01:00.0,02:00.0";
    let four = "01:00.0,02:00.0,03:00.0,04:00.0";
    for (spec, list) in [(&nano, one), (&nano, two), (&flash, four)] {
        let cards: Vec<_> = parse_pci_list(list).unwrap().into_iter().map(CardBudget::test_hl225).collect();
        for lanes in [1, 2] {
            let state = spec.default_state_opts(8192, lanes);
            for target_head in [DensePrecision::Bf16, DensePrecision::Fp8] {
                let formats = StageFormats { target_head, ..StageFormats::BF16 };
                let req = PlacementRequest::from_spec_with_formats(
                    spec,
                    SpecPlacementOpts {
                        state, max_step_rows: 8, tile_rows: 1024, prefix_slots: 0,
                        include_vision: false, include_mtp: true,
                        kernel_code_bytes_per_card: 16 << 20, border_buffers: 2,
                    },
                    cards.clone(),
                    &formats,
                ).unwrap();
                let plan = plan_placement(&req).unwrap();
                for stage in &plan.stages {
                    let mut arena = StageArenaPlan::plan_with_formats(
                        spec, &plan, stage, state, 1024, 2, 8, &formats,
                    ).unwrap();
                    let report = stage_hbm_report(&arena, 0, 0, 0).unwrap();
                    assert_eq!(report.total_bytes(), arena.total_hbm_bytes, "{list} rank {}", stage.rank);
                    if target_head == DensePrecision::Fp8 && stage.has_final_head {
                        assert!(arena.kept_scores.is_some());
                        assert!(report.detail_json().contains("kept-scores"));
                    }
                    arena.layout_hbm_bytes += CACHE_LINE;
                    assert!(stage_hbm_report(&arena, 0, 0, 0).is_err(), "an unnamed span was counted as padding");
                }
            }
        }
    }
}

impl CardStageBackend for DirectStageBackend {
    #[cfg(feature = "rapid-stage")]
    fn rapid(&mut self, operation: &str) -> Result<(String, Vec<f32>), String> {
        super::rapid::worker(self, operation)
    }

    fn prewarm_compiled_entries(&self) -> u64 {
        (self.decode_cache.stats().entries + self.mtp_cache.stats().entries
            + self.prefill_cache.stats().entries + self.wide_moe_cache.stats().entries) as u64
    }

    fn prefix_part(&mut self, part: PrefixPart) -> Result<PrefixData, String> {
        prefix::transfer(self, part)
    }

    fn hbm_used_bytes(&self) -> u64 {
        self.arena
            .total_hbm_bytes
            .saturating_add(self.observations.as_ref().map_or(0, |o| o.hbm))
            .saturating_add(self.border_banks_layout.map_or(0, |l| l.total_bytes))
            .saturating_add(self.vision.as_ref().map_or(0, StageVision::hbm_bytes))
    }

    fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
        self.border_span(rows, false, ExpertClass::Reading)
    }

    fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
        self.border_span(rows, true, ExpertClass::Reading)
    }

    fn step_rx_span(&self, rows: u32) -> Result<CardSpan, String> {
        self.border_span(rows, false, ExpertClass::Writing)
    }

    fn step_tx_span(&self, rows: u32) -> Result<CardSpan, String> {
        self.border_span(rows, true, ExpertClass::Writing)
    }

    fn border_buffers(&self) -> usize {
        if self.border_banks_layout.is_some() { 2 } else { 1 }
    }

    fn rx_span_bank(&self, bank: BorderBank, rows: u32) -> Result<CardSpan, String> {
        self.border_span_for_bank(bank, rows, false, ExpertClass::Reading)
    }

    fn tx_span_bank(&self, bank: BorderBank, rows: u32) -> Result<CardSpan, String> {
        self.border_span_for_bank(bank, rows, true, ExpertClass::Reading)
    }

    fn step_rx_span_bank(&self, bank: BorderBank, rows: u32) -> Result<CardSpan, String> {
        self.border_span_for_bank(bank, rows, false, ExpertClass::Writing)
    }

    fn step_tx_span_bank(&self, bank: BorderBank, rows: u32) -> Result<CardSpan, String> {
        self.border_span_for_bank(bank, rows, true, ExpertClass::Writing)
    }

    fn stage_rx_from_bank(
        &mut self,
        bank: BorderBank,
        rows: u32,
        is_step: bool,
    ) -> Result<(), String> {
        self.stage_border_bank(bank, rows, is_step, false)
    }

    fn stage_tx_to_bank(
        &mut self,
        bank: BorderBank,
        rows: u32,
        is_step: bool,
    ) -> Result<(), String> {
        self.stage_border_bank(bank, rows, is_step, true)
    }

    fn exec_step(
        &mut self,
        input_tokens: &[i32],
        slices: &[LaneStepSlice],
        snapshot_for_rollback: bool,
    ) -> Result<Vec<i32>, String> {
        Ok(self
            .exec_step_with_logits(input_tokens, slices, snapshot_for_rollback, false)?
            .0)
    }

    fn exec_step_with_logits(
        &mut self,
        input_tokens: &[i32],
        slices: &[LaneStepSlice],
        snapshot_for_rollback: bool,
        want_logits: bool,
    ) -> Result<(Vec<i32>, Vec<f32>), String> {
        let scores = if want_logits { Scores::Rows } else { Scores::None };
        let out = self.exec_step_scored(input_tokens, slices, snapshot_for_rollback, scores)?;
        Ok((out.tokens, out.logits_f32))
    }

    fn read_scores(&mut self, lane: usize, first: u32, rows: u32) -> Result<Vec<u16>, String> {
        let vocab = self.arena.head.as_ref().ok_or("only the last stage has scores")?.1.vocab_size;
        let base = self.arena_base()?;
        let span = kept_scores(&self.arena, base, lane, vocab, first, rows)?
            .ok_or_else(|| format!("no scores of rows {first}+{rows} of lane {lane} are kept"))?;
        self.download_bf16(span)
    }

    fn exec_step_scored(
        &mut self,
        input_tokens: &[i32],
        slices: &[LaneStepSlice],
        snapshot_for_rollback: bool,
        scores: Scores,
    ) -> Result<StepOutput, String> {
        let is_first = self.arena.rank == 0;
        let is_last = self.arena.rank + 1 == self.arena.world_size;
        let dim = self.spec.dim as usize;
        let mut all = StepOutput::default();
        let mut row_off = 0u32;

        if self.profile_enabled {
            self.reset_step_profile();
        }
        let step_t0 = Instant::now();

        if slices.len() > 1 {
            if let Some(packed_out) = self.try_exec_packed_step_scored(
                input_tokens,
                slices,
                snapshot_for_rollback,
                scores,
                step_t0,
            )? {
                return Ok(packed_out);
            }
        }

        for sl in slices {
            if snapshot_for_rollback && sl.lane < self.lane_states.len() {
                let st = &mut self.lane_states[sl.lane];
                st.rollback_snap = Some(GdpRollbackSnap {
                    start_pos: sl.start_pos,
                    prev_conv_slot: st.conv_slot.clone(),
                    wrote_side_base: vec![0u32; st.conv_slot.len()],
                    wrote_rows: sl.row_count,
                });
            }
            let slice_toks: &[i32] = if is_first {
                let end = (row_off + sl.row_count) as usize;
                input_tokens
                    .get(row_off as usize..end)
                    .ok_or("exec_step input_tokens shorter than slices")?
            } else {
                &[]
            };
            self.return_head_logits_f32 = scores != Scores::None;
            self.take_head_lists = scores == Scores::Lists;
            let res = self.exec_lane_rows(
                sl.lane,
                sl.start_pos,
                sl.row_count,
                slice_toks,
                row_off,
                snapshot_for_rollback,
                is_last,
                false,
                false,
                ExpertClass::Writing,
                None,
            );
            self.return_head_logits_f32 = true;
            self.take_head_lists = false;
            let res = res?;
            if is_last {
                all.tokens.extend(res.argmax_tokens);
                all.lists.extend(res.lists);
                if scores != Scores::None {
                    all.logits_f32.extend(res.logits_f32);
                }
                if self.arena.mtp.is_some() && !res.last_hidden_bf16.is_empty() {
                    let st = &mut self.lane_states[sl.lane];
                    // Align pending_mtp_h so index `(sl.start_pos - base)` starts right here.
                    if sl.start_pos >= st.pending_mtp_h_base {
                        let keep_rows = (sl.start_pos - st.pending_mtp_h_base) as usize;
                        st.pending_mtp_h.truncate(keep_rows * dim);
                    } else {
                        st.pending_mtp_h_base = sl.start_pos;
                        st.pending_mtp_h.clear();
                    }
                    st.pending_mtp_h.extend_from_slice(&res.last_hidden_bf16);
                }
            }
            row_off += sl.row_count;
        }
        if self.profile_enabled {
            self.steps_in_tile.push(row_off);
            let p = self.step_profile();
            let tot_ms = step_t0.elapsed().as_secs_f64() * 1e3;
            write_stage_stderr_line(&format!(
                "[PROFILE step stage {}] rows={row_off} total={tot_ms:.2}ms | prep={:.2}ms run={:.2}ms rel={:.2}ms up={:.2}ms dn={:.2}ms (dags={} edmas={}) | emb={:.2} gdp={:.2} sparse={:.2} dense={:.2} moe={:.2} head={:.2}\n",
                self.arena.rank,
                p.prepare_us / 1e3, p.run_us / 1e3, p.release_us / 1e3,
                p.upload_us / 1e3, p.download_us / 1e3, p.dag_count, p.edma_count,
                p.embed_us / 1e3, p.gdp_us / 1e3, p.sparse_us / 1e3,
                p.dense_us / 1e3, p.moe_us / 1e3, p.head_us / 1e3,
            ));
        }
        Ok(all)
    }

    fn exec_tile(&mut self, input_tokens: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
        Ok(self.exec_tile_with_logits(input_tokens, tile, false)?.0)
    }

    fn exec_tile_with_logits(
        &mut self,
        input_tokens: &[i32],
        tile: TileArgs,
        want_logits: bool,
    ) -> Result<(Option<i32>, Vec<f32>), String> {
        self.exec_tile_with_breaks(input_tokens, tile, want_logits, &mut NoBreak)
    }

    fn exec_tile_with_breaks(
        &mut self,
        input_tokens: &[i32],
        tile: TileArgs,
        want_logits: bool,
        between: &mut dyn TileBreak<Self>,
    ) -> Result<(Option<i32>, Vec<f32>), String> {
        let is_first = self.arena.rank == 0;
        let is_last = self.arena.rank + 1 == self.arena.world_size;
        let dim = self.spec.dim as usize;
        if self.profile_enabled {
            self.reset_step_profile();
        }
        self.steps_in_tile.clear();
        let tile_t0 = Instant::now();
        let active = tile.active_rows as usize;
        // Zero-wire-change online MTP prime carry:
        // - `world_size >= 2` last stage (`!is_first && is_last`): `input_tokens` carries the
        //   shifted prompt tokens `prompt[start+1 .. min(start+rows+1, L)]` (`len <= active_rows`).
        // - `world_size == 1` (`is_first && is_last`): non-last tiles with `builtin_mtp_depth > 0`
        //   carry `active_rows + 1` tokens (`[..active_rows]` for trunk, `[1..active_rows+1]` for
        //   MTP online prime); last tiles and legacy callers carry `active_rows` tokens unchanged.
        // TODO(proof #1217): `mtp_prime_tokens.len() <= tile.active_rows` on every rank,
        // and `trunk_tokens` covers all `tile.active_rows` rows on rank 0.
        let (trunk_tokens, mtp_prime_tokens): (&[i32], &[i32]) = if !is_first && is_last {
            if self.arena.mtp.is_some() && !input_tokens.is_empty() {
                if input_tokens.len() > active {
                    return Err(format!(
                        "last-stage tile mtp_prime_tokens len {} > active_rows {active}",
                        input_tokens.len()
                    ));
                }
                (&[], input_tokens)
            } else {
                (&[], &[])
            }
        } else if is_first && is_last {
            if self.arena.mtp.is_some() && input_tokens.len() == active + 1 {
                (&input_tokens[..active], &input_tokens[1..active + 1])
            } else {
                (input_tokens, &[])
            }
        } else {
            (input_tokens, &[])
        };
        let (want_head, want_h) = tile_outputs(is_last, self.arena.mtp.is_some());
        self.return_head_logits_f32 = want_logits;
        let res = self.exec_lane_rows_between(
            tile.lane,
            tile.start_pos,
            tile.active_rows,
            trunk_tokens,
            mtp_prime_tokens,
            0,
            false,
            false,
            want_head,
            want_h,
            ExpertClass::Reading,
            None,
            between,
        );
        self.return_head_logits_f32 = true;
        let res = res?;
        if is_last && want_h && (res.online_mtp_primed_rows > 0 || !res.last_hidden_bf16.is_empty()) {
            let kept = (res.last_hidden_bf16.len() / dim) as u64;
            let h_start_pos = (tile.start_pos + u64::from(tile.active_rows)).saturating_sub(kept);
            let st = &mut self.lane_states[tile.lane];
            if h_start_pos >= st.pending_mtp_h_base {
                let keep_rows = (h_start_pos - st.pending_mtp_h_base) as usize;
                if keep_rows * dim <= st.pending_mtp_h.len() {
                    st.pending_mtp_h.truncate(keep_rows * dim);
                } else {
                    st.pending_mtp_h_base = h_start_pos;
                    st.pending_mtp_h.clear();
                }
            } else {
                st.pending_mtp_h_base = h_start_pos;
                st.pending_mtp_h.clear();
            }
            st.pending_mtp_h.extend_from_slice(&res.last_hidden_bf16);
        }
        if self.profile_enabled {
            let inside = std::mem::take(&mut self.steps_in_tile);
            let p = self.step_profile();
            let tot_ms = tile_t0.elapsed().as_secs_f64() * 1e3;
            write_stage_stderr_line(&format!(
                "[PROFILE tile stage {}] pos={} rows={} steps_inside={inside:?} total={tot_ms:.2}ms | prep={:.2}ms run={:.2}ms rel={:.2}ms up={:.2}ms dn={:.2}ms (dags={} edmas={}) | emb={:.2} gdp={:.2} sparse={:.2} dense={:.2} moe={:.2} head={:.2} mtp={:.2}\n",
                self.arena.rank, tile.start_pos, tile.active_rows,
                p.prepare_us / 1e3, p.run_us / 1e3, p.release_us / 1e3,
                p.upload_us / 1e3, p.download_us / 1e3, p.dag_count, p.edma_count,
                p.embed_us / 1e3, p.gdp_us / 1e3, p.sparse_us / 1e3,
                p.dense_us / 1e3, p.moe_us / 1e3, p.head_us / 1e3, p.mtp_us / 1e3,
            ));
        }
        let logits = if is_last && want_logits { res.logits_f32 } else { Vec::new() };
        Ok((res.argmax_tokens.last().copied(), logits))
    }

    fn prepare_ahead(&mut self, cmd: &WorkerCmd) -> Result<(), String> {
        if !self.prepares_ahead {
            return Ok(());
        }
        ahead::told(self.prepare_waiting(cmd))
    }

    fn mtp_draft_batch(&mut self, requests: &[super::super::worker::DraftRequest]) -> Result<Vec<Vec<i32>>, String> {
        let slices: Vec<_> = requests.iter().map(|r| MtpDraftBatchSlice {
            lane: r.lane,
            prime_tokens: &r.prime_tokens,
            anchor_pos: r.anchor_pos,
            anchor_token: r.anchor_token,
            depth: r.depth,
            eos_tokens: &r.eos_tokens,
            sample: r.sample,
        }).collect();
        self.draft_batch_with_mtp(&slices)
    }

    fn mtp_draft(
        &mut self,
        lane: usize,
        prime_tokens: &[i32],
        anchor_pos: u64,
        anchor_token: i32,
        depth: usize,
        eos_tokens: &[i32],
        sample: Option<DraftSampleSpec>,
    ) -> Result<Vec<i32>, String> {
        self.with_step_memory(|b| {
            b.draft_with_mtp(lane, prime_tokens, anchor_pos, anchor_token, depth, eos_tokens, sample)
        })
    }

    fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
        if lane >= self.arena.lanes {
            return Err(format!("reset_lane {lane} >= {}", self.arena.lanes));
        }
        let bound = self.bound_lane(lane)?;
        // Zero all GDP recurrent state + conv ring + grid scratch spans in HBM.
        let max_zero = bound
            .gdp
            .iter()
            .flat_map(|g| {
                [
                    g.state.bytes(),
                    g.conv.bytes(),
                    g.kp.map_or(0, |s| s.bytes()),
                    g.p.map_or(0, |s| s.bytes()),
                ]
            })
            .max()
            .unwrap_or(0) as usize;
        let zeros = vec![0u8; max_zero];
        for g in &bound.gdp {
            self.upload_bytes(g.state, &zeros[..g.state.bytes() as usize])?;
            self.upload_bytes(g.conv, &zeros[..g.conv.bytes() as usize])?;
            if let Some(kp) = g.kp {
                self.upload_bytes(kp, &zeros[..kp.bytes() as usize])?;
            }
            if let Some(p) = g.p {
                self.upload_bytes(p, &zeros[..p.bytes() as usize])?;
            }
        }
        let st = &mut self.lane_states[lane];
        st.import = None;
        st.pos = 0;
        st.conv_slot.fill(0);
        st.mtp_pos = 0;
        st.rollback_snap = None;
        st.pending_mtp_h_base = 0;
        st.pending_mtp_h.clear();
        st.soft_embeddings.clear();
        st.checkpoints.clear();
        st.shortlist_tracker.clear();
        st.recent_tiles.clear();
        Ok(())
    }

    fn rollback_lane(&mut self, lane: usize, accepted_pos: u64) -> Result<(), String> {
        if lane >= self.arena.lanes {
            return Err(format!("rollback_lane {lane} >= {}", self.arena.lanes));
        }
        let dim = self.spec.dim as usize;
        let st = &mut self.lane_states[lane];
        st.pos = accepted_pos;
        st.mtp_pos = accepted_pos.saturating_sub(1);
        if let Some(snap) = st.rollback_snap.take() {
            if accepted_pos <= snap.start_pos {
                st.conv_slot = snap.prev_conv_slot;
            } else {
                let committed_rows = (accepted_pos - snap.start_pos)
                    .min(u64::from(snap.wrote_rows.max(1))) as u32;
                let idx = committed_rows - 1;
                for (slot, &base) in st.conv_slot.iter_mut().zip(&snap.wrote_side_base) {
                    *slot = base + idx;
                }
            }
        }
        if accepted_pos >= st.pending_mtp_h_base {
            let keep_rows = (accepted_pos - st.pending_mtp_h_base) as usize;
            st.pending_mtp_h.truncate(keep_rows * dim);
        } else {
            st.pending_mtp_h_base = accepted_pos;
            st.pending_mtp_h.clear();
        }
        Ok(())
    }

    fn set_decode_cache(&mut self, enabled: bool) {
        self.bypass_decode_cache = !enabled;
    }

    fn stage_soft_embeddings(
        &mut self,
        lane: usize,
        positions: &[u64],
        hidden_bf16: &[u16],
    ) -> Result<(), String> {
        if lane >= self.arena.lanes {
            return Err(format!("stage_soft_embeddings lane {lane} >= {}", self.arena.lanes));
        }
        if self.arena.rank != 0 {
            return Ok(());
        }
        let d = self.spec.dim as usize;
        if hidden_bf16.len() != positions.len().saturating_mul(d) {
            return Err(format!(
                "stage_soft_embeddings hidden_bf16 len {} != {} * {d}",
                hidden_bf16.len(),
                positions.len()
            ));
        }
        let map = &mut self.lane_states[lane].soft_embeddings;
        for (i, &pos) in positions.iter().enumerate() {
            if pos >= u64::from(self.arena.lane_state.context_len) {
                return Err(format!(
                    "stage_soft_embeddings pos {pos} >= max_ctx {}",
                    self.arena.lane_state.context_len
                ));
            }
            map.insert(pos, hidden_bf16[i * d..(i + 1) * d].to_vec());
        }
        Ok(())
    }

    fn save_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
        if lane >= self.arena.lanes {
            return Err(format!("save_lane_checkpoint lane {lane} >= {}", self.arena.lanes));
        }
        if self.lane_states[lane].pos != pos {
            return Err(format!(
                "save_lane_checkpoint stage {} lane {lane} pos mismatch: live {} != requested {pos}",
                self.arena.rank, self.lane_states[lane].pos
            ));
        }
        if self.lane_states[lane].rollback_snap.is_some() {
            return Err("cannot checkpoint a lane with unresolved draft rows".into());
        }
        let bound = self.bound_lane(lane)?;
        let n_gdp = bound.gdp.len();
        let mut gdp_state = Vec::with_capacity(n_gdp);
        let mut gdp_conv = Vec::with_capacity(n_gdp);
        let mut gdp_kp = Vec::with_capacity(n_gdp);
        let mut gdp_p = Vec::with_capacity(n_gdp);
        let conv_slot = self.lane_states[lane].conv_slot.clone();
        if conv_slot.len() != n_gdp {
            return Err("checkpoint convolution cursor count mismatch".into());
        }
        for (block, &slot) in bound.gdp.iter().zip(&conv_slot) {
            let g = block.checkpoint(pos, slot).map_err(|e| e.to_string())?;
            gdp_state.push(self.download_bytes(g.state)?);
            gdp_conv.push(self.download_bytes(g.conv)?);
            gdp_kp.push(match g.kp {
                Some(s) => Some(self.download_bytes(s)?),
                None => None,
            });
            gdp_p.push(match g.p {
                Some(s) => Some(self.download_bytes(s)?),
                None => None,
            });
        }
        let dim = self.spec.dim as usize;
        let st = &self.lane_states[lane];
        // (a tile leaves at most its own rows; without a drafter they would grow with the prompt)
        let (base, held) = (st.pending_mtp_h_base, st.pending_mtp_h.len() / dim);
        let keep = held.min(self.arena.border_rows as usize + 1);
        let (mtp_h_base, mtp_h) = match draft::pending_row_range(base, held, pos, keep) {
            Some(r) => (pos - keep as u64, st.pending_mtp_h[r.start * dim..r.end * dim].to_vec()),
            None => (pos, Vec::new()),
        };
        let ckpt = LaneGdpCheckpoint {
            conv_slot,
            gdp_state,
            gdp_conv,
            gdp_kp,
            gdp_p,
            mtp_h_base,
            mtp_h,
        };
        let map = &mut self.lane_states[lane].checkpoints;
        map.insert(pos, ckpt);
        crate::engine::nemochonk::runtime::scheduler::prune_checkpoint_keys(
            map,
            crate::engine::nemochonk::runtime::scheduler::MAX_LANE_READ_CHECKPOINTS,
        );
        Ok(())
    }

    fn restore_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
        if lane >= self.arena.lanes {
            return Err(format!("restore_lane_checkpoint lane {lane} >= {}", self.arena.lanes));
        }
        let ckpt = self.lane_states[lane]
            .checkpoints
            .get(&pos)
            .ok_or_else(|| {
                let held: Vec<u64> = self.lane_states[lane].checkpoints.keys().copied().collect();
                format!(
                    "restore_lane_checkpoint stage {} lane {lane}: requested pos {pos} not in saved checkpoints {held:?}",
                    self.arena.rank
                )
            })?;
        let bound = self.bound_lane(lane)?;
        // TODO(proof #1217): validate the entire restore before the first DMA.
        // Borrow the saved bytes. Only the two mutable cursors need their own copy.
        let parts = ckpt.restore_parts(&bound, pos)?;
        if let Err(e) = Self::upload_parts(&self.shared, &mut self.step_profile, &parts) {
            // A failed transfer can leave an incomplete mix of two prefixes.
            self.lane_states[lane] = LaneRuntimeState::new(bound.gdp.len());
            return Err(e);
        }
        let conv_slot = ckpt.conv_slot.clone();
        let mtp_h_base = ckpt.mtp_h_base;
        let mtp_h = ckpt.mtp_h.clone();
        let st = &mut self.lane_states[lane];
        st.checkpoints.retain(|&k, _| k <= pos);
        st.pos = pos;
        st.conv_slot = conv_slot;
        st.mtp_pos = pos.saturating_sub(1);
        st.rollback_snap = None;
        st.pending_mtp_h_base = mtp_h_base;
        st.pending_mtp_h = mtp_h;
        st.soft_embeddings.retain(|&p, _| p < pos);
        Ok(())
    }

    fn encode_images(
        &mut self,
        images: &[crate::vision::PreparedImage],
    ) -> Result<Vec<Vec<u16>>, String> {
        if self.vision.is_none() {
            return Err(format!(
                "stage {} was loaded without a vision tower",
                self.arena.rank
            ));
        }
        let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
        let live = guard
            .as_mut()
            .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
        let _ = make_all_caches_room(
            live,
            ReclaimMode::Incremental(MIN_FREE_CMD_PAGES_FOR_COMPILE),
            self.arena.rank,
            "vision",
            self.profile_enabled,
            &mut self.wide_moe_cache,
            &mut self.prefill_cache,
            &mut self.decode_cache,
            &mut self.mtp_cache,
            &[],
            &[],
            self.prefill_options.tiles.share_lanes,
        )?;
        let vision = self
            .vision
            .as_ref()
            .ok_or_else(|| format!("stage {} was loaded without a vision tower", self.arena.rank))?;
        match vision.encode_prepared(&mut live.session, images) {
            Ok(out) => Ok(out),
            Err(_)
                if release_all_caches_sparing(
                    live,
                    self.arena.rank,
                    "vision",
                    self.profile_enabled,
                    &mut self.wide_moe_cache,
                    &mut self.prefill_cache,
                    &mut self.decode_cache,
                    &mut self.mtp_cache,
                    &[],
                    &[],
                )? =>
            {
                let vision = self.vision.as_ref().ok_or_else(|| {
                    format!("stage {} was loaded without a vision tower", self.arena.rank)
                })?;
                vision.encode_prepared(&mut live.session, images)
            }
            Err(e) => Err(e),
        }
    }

    fn live(&self) -> Option<&LiveReporter> {
        Some(&self.live)
    }

    fn observe(&mut self, lane: usize, request: u64, event: crate::engine::multi_card::worker::Observation) -> Result<Vec<u8>, String> {
        let mut obs = self.observations.take().ok_or("stage has no readers")?;
        let result = obs.process(self, lane, request, event);
        self.observations = Some(obs);
        result
    }

    fn drain_and_close(&mut self) -> Result<(), String> {
        if self.live.in_request() {
            self.live.end_request_with("error");
        }
        self.live.set_phase(
            "closing",
            &format!("stage {} draining and closing", self.arena.rank),
        );
        if self.profile_enabled {
            let line = format_cache_close_line(
                self.arena.rank,
                self.wide_moe_cache.stats(),
                self.prefill_cache.stats(),
                self.decode_cache.stats(),
                self.mtp_cache.stats(),
            );
            write_stage_stderr_line(&line);
        }
        if !self.moe_v2_plans.is_empty() || self.profile_enabled {
            let route_arena_bytes = self.routes.as_ref().map_or(0, Routes::taken_bytes);
            let total = self.v2_moe_selection.total();
            for (label, stats) in [
                ("v2_moe_prefill", self.v2_moe_selection.prefill),
                ("v2_moe_writing", self.v2_moe_selection.writing),
                ("v2_moe_selection", total),
            ] {
                let line = stats.format_named_close_line(self.arena.rank, label, route_arena_bytes);
                write_stage_stderr_line(&line);
            }
        }
        let mut closed = self.observations.take().map_or(Ok(()), |o| o.close().map_err(Into::into));
        closed = finish_stage_tap_writer(closed, self.tap_writer.as_mut());
        let mut guard = match self.shared.lock() {
            Ok(guard) => guard,
            Err(_) => return both(closed, Err("SharedCardSession poisoned")).map_err(|e| e.to_string()),
        };
        if let Some(mut live) = guard.take() {
            let tainted = live.session.is_tainted();
            if tainted {
                // Drop owned handles without touching the tainted session; close() still runs below.
                let _ = self.vision.take();
                #[cfg(feature = "rapid-stage")]
                self.rapid_prefill_donors.clear();
                self.prefill_cache.release_all(|_| {});
                self.decode_packed_cache.release_all(|_| {});
                self.decode_cache.release_all(|_| {});
                self.wide_moe_cache.release_all(|_| {});
                self.mtp_cache.release_all(|_| {});
            }
            closed = programs_released(
                self.arena.rank,
                closed,
                tainted,
                || {
                    let gone = Released::default();
                    if let Some(vision) = self.vision.take() {
                        gone.note(vision.release(&mut live.session).map_err(Into::into));
                    }
                    // Count actual owner releases so shared prompt DAGs are charged just once.
                    if self.profile_enabled {
                        prefill_room::record_pool(self.arena.rank, "close", &live.session);
                    }
                    let before = live.session.free_command_pages();
                    #[cfg(feature = "rapid-stage")]
                    for donor in self.rapid_prefill_donors.drain(..) {
                        gone.note(release_fixed_if_unique(donor, &mut live.session));
                    }
                    self.prefill_cache
                        .release_all(|prog| gone.note(prog.release(&mut live.session)));
                    if self.profile_enabled {
                        let packed = self.decode_packed_cache.stats();
                        let pages = |dags: &[PreparedDag]| dags.iter().map(PreparedDag::command_pages).sum::<usize>();
                        write_stage_stderr_line(&format!(
                            "[PROFILE residency stage {}] packed={}/{}/{} pages packed={} decode={} mtp={} wide={} prefill={}\n",
                            self.arena.rank, packed.hits, packed.misses, packed.evictions,
                            self.decode_packed_cache.used_command_pages(),
                            self.decode_cache.iter().map(|(_, p)| pages(&p.dags)).sum::<usize>(),
                            self.mtp_cache.iter().map(|(_, p)| pages(&p.dags)).sum::<usize>(),
                            self.wide_moe_cache.iter().map(|(_, ds)| pages(ds)).sum::<usize>(),
                            live.session.free_command_pages().saturating_sub(before),
                        ));
                    }
                    self.decode_packed_cache
                        .release_all(|prog| gone.note(prog.release(&mut live.session)));
                    self.decode_cache
                        .release_all(|prog| gone.note(prog.release(&mut live.session)));
                    self.wide_moe_cache.release_all(|dags| gone.note(release(&mut live.session, dags)));
                    self.mtp_cache
                        .release_all(|prog| gone.note(prog.release(&mut live.session)));
                    if self.profile_enabled {
                        prefill_room::record_pool(self.arena.rank, "released", &live.session);
                    }
                    gone.ended()
                },
                write_stage_stderr_line,
            );
            live.sram_guard.mark_all_drained();
            let ended = live.session.close();
            closed = both(closed, ended.map_err(|e| format!("stage {} DagSession close: {e}", self.arena.rank)));
        }
        closed.map_err(|e| e.to_string())
    }
}

/// `closed`, behind finishing and flushing the stage's uncommitted tap capture writer (if any).
/// Any end-record or flush failure is preserved alongside other stage close errors.
fn finish_stage_tap_writer(
    closed: Result<(), Box<dyn std::error::Error>>,
    writer: Option<&mut TapCaptureWriter>,
) -> Result<(), Box<dyn std::error::Error>> {
    let Some(tw) = writer else {
        return closed;
    };
    let ended = if tw.steps_recorded() > 0 {
        tw.end_request().and_then(|()| tw.flush())
    } else {
        tw.flush()
    };
    both(closed, ended)
}

/// `closed`, behind the release of the vision tower and the cached programs of stage `rank`.
/// When `tainted` is already true before the first release, those releases are skipped and logged once
/// so the session close itself decides whether the stage ended cleanly; otherwise every release error counts.
// TODO(proof #1217): program releases are skipped only when the session was already tainted
// before the first release; otherwise every release failure is preserved alongside `closed`.
fn programs_released(
    rank: usize,
    closed: Result<(), Box<dyn std::error::Error>>,
    tainted: bool,
    release_all: impl FnOnce() -> Result<(), Box<dyn std::error::Error>>,
    tell: impl FnOnce(&str),
) -> Result<(), Box<dyn std::error::Error>> {
    if tainted {
        tell(&format!(
            "[nemochonk] stage {rank} did not release its programs: session tainted by previous hardware or transfer error\n"
        ));
        closed
    } else {
        both(closed, release_all())
    }
}

#[cfg(test)]
mod close_tests {
    use super::*;

    /// A stage behind a failed step: when `is_tainted()` is true before the first release, program releases are
    /// skipped and logged once, and the session close decides. When `is_tainted()` is false, every release runs
    /// and every failure counts (even one that taints the session on the way), alongside reader and close errors.
    #[test]
    fn a_tainted_session_does_not_make_a_good_close_unclean() {
        const TAINTED_ERR: &str = "DAG session tainted by previous hardware or transfer error";
        const BUSY: &str = "released or invalid PreparedDag command slot";
        const CLOSE: &str = "stage 1 DagSession close: D2H did not drain";
        let mixed = format!("{BUSY}; then {TAINTED_ERR}");
        for (readers, tainted, release_err, session, ran_want, tells, ends) in [
            (None, false, None, None, true, false, None),
            (None, true, Some(BUSY), None, false, true, None),
            (None, true, Some(BUSY), Some(CLOSE), false, true, Some(CLOSE.to_owned())),
            (None, false, None, Some(CLOSE), true, false, Some(CLOSE.to_owned())),
            (None, false, Some(BUSY), None, true, false, Some(BUSY.to_owned())),
            // An untainted session that fails or taints during release keeps every error.
            (None, false, Some(TAINTED_ERR), None, true, false, Some(TAINTED_ERR.to_owned())),
            (None, false, Some(&mixed), None, true, false, Some(mixed.clone())),
            (Some("reader stopped"), true, Some(BUSY), None, false, true, Some("reader stopped".to_owned())),
        ] {
            let of = |e: Option<&str>| e.map_or(Ok(()), |e| Err(e.to_owned()));
            let mut told = String::new();
            let mut ran = false;
            let closed = programs_released(
                1,
                of(readers).map_err(Into::into),
                tainted,
                || {
                    ran = true;
                    let gone = Released::default();
                    (0..4).for_each(|_| gone.note(of(release_err).map_err(Into::into)));
                    gone.ended()
                },
                |e| told = e.to_owned(),
            );
            let closed = both(closed, of(session));
            assert_eq!(ran, ran_want);
            assert_eq!(closed.err().map(|e| e.to_string()), ends);
            assert_eq!((!told.is_empty(), told.contains("tainted")), (tells, tells), "{told}");
        }
    }

    /// `drain_and_close` must write tag 3 (when steps were recorded) and return any tap flush
    /// failure alone or alongside an earlier close error (#1086).
    #[test]
    fn drain_and_close_propagates_tap_writer_flush_error() {
        let dir = std::env::temp_dir().join(format!(
            "gaudium-nc-close-tap-{}-{}",
            std::process::id(),
            crate::observatory::new_id()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Clean close with recorded step writes tag 3 (0 key dumps) and flushes.
        let cfg = TapCaptureConfig {
            dir: dir.join("ok"),
            block_indices: vec![0],
            hidden_dim: 2,
            n_kv_heads: 1,
            gq: 16,
            head_dim: 256,
            kv_elem_bytes: 2,
        };
        let mut ok_writer = TapCaptureWriter::open_for_stage(&cfg, 0, 1, 0, 1).unwrap().unwrap();
        let row = [1u8; 4];
        let mut map = BTreeMap::new();
        map.insert(0usize, row.as_slice());
        ok_writer
            .record_step(
                &TapStepMeta {
                    path_code: 0,
                    slot: 0,
                    total_rows: 1,
                    cursor: 0,
                    toks_in: &[5],
                    toks_out: &[6],
                    top1: &[-0.1],
                },
                &map,
            )
            .unwrap();
        finish_stage_tap_writer(Ok(()), Some(&mut ok_writer)).unwrap();
        let raw = std::fs::read(ok_writer.path()).unwrap();
        assert_eq!(&raw[raw.len() - 8..], b"\x03\0\0\0\0\0\0\0");

        // 2. Failing flush (read-only File fails flush with EBADF) is returned alone and combined.
        let ro_path = dir.join("readonly.bin");
        std::fs::write(&ro_path, b"").unwrap();
        let ro = std::fs::File::open(&ro_path).unwrap();
        let mut bad_writer = TapCaptureWriter::open_with_file_for_test(ro_path.clone(), ro).unwrap();
        let err = finish_stage_tap_writer(Ok(()), Some(&mut bad_writer)).unwrap_err();
        assert!(err.to_string().contains("tap capture flush"), "{err}");

        let ro2 = std::fs::File::open(&ro_path).unwrap();
        let mut bad_writer2 = TapCaptureWriter::open_with_file_for_test(ro_path, ro2).unwrap();
        let combined = finish_stage_tap_writer(
            Err("earlier reader error".into()),
            Some(&mut bad_writer2),
        )
        .unwrap_err()
        .to_string();
        assert!(
            combined.contains("earlier reader error") && combined.contains("tap capture flush"),
            "{combined}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v2_moe_selection_stats_and_close_line_track_routed_and_static_counts() {
        assert_eq!(V2MoeProgramKind::of(16, true), V2MoeProgramKind::Routed);
        assert_eq!(V2MoeProgramKind::of(1024, false), V2MoeProgramKind::StaticWide);
        assert_eq!(V2MoeProgramKind::of(15, false), V2MoeProgramKind::StaticShort);
        assert_eq!(V2MoeProgramKind::of(1, false), V2MoeProgramKind::StaticShort);

        let mut prefill = V2MoeSelectionStats::default();
        prefill.note_compiled(V2MoeProgramKind::Routed, 9);
        prefill.note_executed(V2MoeProgramKind::Routed, 72);
        prefill.note_compiled(V2MoeProgramKind::StaticWide, 2);
        prefill.note_executed(V2MoeProgramKind::StaticWide, 4);

        let mut writing = V2MoeSelectionStats::default();
        writing.note_compiled_counts(V2MoeBlockCounts {
            routed: 0,
            static_wide: 0,
            static_short: 9,
        });
        writing.note_executed_counts(V2MoeBlockCounts {
            routed: 0,
            static_wide: 0,
            static_short: 864,
        });

        let total = prefill.plus(writing);
        assert_eq!(
            prefill.format_named_close_line(3, "v2_moe_prefill", 33_280),
            "[stage 3] v2_moe_prefill: compiled_routed=9 compiled_static_wide=2 compiled_static_short=0 executed_routed=72 executed_static_wide=4 executed_static_short=0 route_arena_bytes=33280\n"
        );
        assert_eq!(
            writing.format_named_close_line(3, "v2_moe_writing", 33_280),
            "[stage 3] v2_moe_writing: compiled_routed=0 compiled_static_wide=0 compiled_static_short=9 executed_routed=0 executed_static_wide=0 executed_static_short=864 route_arena_bytes=33280\n"
        );
        let line = total.format_close_line(3, 33_280);
        assert_eq!(
            line,
            "[stage 3] v2_moe_selection: compiled_routed=9 compiled_static_wide=2 compiled_static_short=9 executed_routed=72 executed_static_wide=4 executed_static_short=864 route_arena_bytes=33280\n"
        );
        let mut sink = Vec::new();
        write_single_line(&mut sink, &line);
        assert_eq!(String::from_utf8(sink).unwrap(), line);
    }
}

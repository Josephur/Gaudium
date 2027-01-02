//! Opt-in packed multi-lane trunk writing step dispatch (`GAUDIUM_NEMO_PACKED_STEP=1`).
//!
//! Executes `M in 2..=4` concurrent lanes (`sum(row_count) <= 16`) in ONE shared trunk writing
//! pass using [`DecodePackedCache`] and [`compile_packed_stage_writing`], falling back cleanly to
//! the per-slice loop whenever packed mode is disabled, `rows > 16`, or probes/taps/soft-embeddings
//! apply.

use super::*;
use crate::engine::nemochonk::cards::stage_loader::KEPT_SCORE_ROWS;

struct PackedStep {
    packed_slices: Vec<PackedLaneSlice>,
    bound_lanes: Vec<BoundLaneState>,
    conv_sides: Vec<u32>,
    total_rows: u32,
}

impl DirectStageBackend {
    fn packed_step_plan(
        &self,
        slices: &[LaneStepSlice],
        snapshot_for_rollback: bool,
    ) -> Result<Option<PackedStep>, String> {
        if !self.packed_step_enabled
            || self.bypass_decode_cache
            || self.tap_writer.is_some()
            || self.observations.as_ref().is_some_and(|o| slices.iter().any(|sl| o.active(sl.lane)))
            || slices.len() < PACKED_MIN_LANES
            || slices.len() > PACKED_MAX_ROWS as usize
        {
            return Ok(None);
        }

        let is_first = self.arena.rank == 0;
        let max_len = self.arena.lane_state.capacity_len as u32;

        // Validate disjoint lane IDs, contiguous offsets, and row/soft-embedding eligibility BEFORE
        // touching hardware (`AGENTS.md §3b`).
        let mut total_rows = 0u32;
        for (i, sl) in slices.iter().enumerate() {
            if sl.lane >= self.arena.lanes {
                return Err(format!("packed exec_step lane {} >= {}", sl.lane, self.arena.lanes));
            }
            for (j, prev) in slices[..i].iter().enumerate() {
                if prev.lane == sl.lane {
                    return Err(format!(
                        "packed multi-lane step refused: duplicate lane {} in slices[{j}] and slices[{i}]",
                        sl.lane
                    ));
                }
            }
            if sl.row_count == 0 || sl.row_offset != total_rows {
                return Ok(None);
            }
            let Some(next_total) = total_rows.checked_add(sl.row_count) else {
                return Ok(None);
            };
            total_rows = next_total;
            if is_first
                && !self.lane_states[sl.lane].soft_embeddings.is_empty()
                && self.lane_states[sl.lane]
                    .soft_embeddings
                    .range(sl.start_pos..sl.start_pos.saturating_add(u64::from(sl.row_count)))
                    .next()
                    .is_some()
            {
                return Ok(None);
            }
        }
        if total_rows > PACKED_MAX_ROWS {
            return Ok(None);
        }
        let max_step_rows = self
            .arena
            .step_mem
            .map_or(self.arena.border_rows, |m| m.border_rows);
        if total_rows > max_step_rows {
            return Ok(None);
        }

        let mut bound_lanes = Vec::with_capacity(slices.len());
        let mut conv_sides = Vec::with_capacity(slices.len());
        let mut packed_slices = Vec::with_capacity(slices.len());
        for sl in slices {
            let bl = self.bound_lane(sl.lane)?;
            let cside = bl.gdp.first().map_or(sl.row_count, |g| g.conv_side());
            if snapshot_for_rollback && cside < sl.row_count {
                return Ok(None);
            }
            let ctx_bucket = ctx_bucket_for(
                sl.start_pos.saturating_add(u64::from(sl.row_count)),
                max_len,
            )?;
            bound_lanes.push(bl);
            conv_sides.push(cside);
            packed_slices.push(PackedLaneSlice {
                lane: sl.lane,
                row_offset: sl.row_offset,
                row_count: sl.row_count,
                start_pos: sl.start_pos,
                ctx_bucket,
            });
        }

        Ok(Some(PackedStep { packed_slices, bound_lanes, conv_sides, total_rows }))
    }

    pub(in crate::engine::nemochonk::cards::direct_stage) fn prepare_packed_step(
        &mut self,
        slices: &[LaneStepSlice],
        snapshot: bool,
    ) -> Result<bool, String> {
        let Some(plan) = self.packed_step_plan(slices, snapshot)? else {
            return Ok(false);
        };
        let is_last = self.arena.rank + 1 == self.arena.world_size;
        self.ensure_packed_program(&plan.packed_slices, &plan.bound_lanes, plan.total_rows, is_last)?;
        Ok(true)
    }

    /// Attempts to execute a multi-slice (`M in 2..=4`) `RunStep` via one packed trunk writing
    /// program. Returns `Ok(None)` to fall back cleanly to the per-slice loop when ineligible,
    /// and returns `Err(...)` immediately on invalid or duplicate lane IDs.
    pub(in crate::engine::nemochonk::cards::direct_stage) fn try_exec_packed_step_scored(
        &mut self,
        input_tokens: &[i32],
        slices: &[LaneStepSlice],
        snapshot_for_rollback: bool,
        scores: Scores,
        step_t0: Instant,
    ) -> Result<Option<StepOutput>, String> {
        let Some(PackedStep { packed_slices, bound_lanes, conv_sides, total_rows }) =
            self.packed_step_plan(slices, snapshot_for_rollback)?
        else {
            return Ok(None);
        };
        let is_first = self.arena.rank == 0;
        let is_last = self.arena.rank + 1 == self.arena.world_size;
        if is_first && input_tokens.len() < total_rows as usize {
            return Err("exec_step input_tokens shorter than slices".into());
        }
        let out = self.with_step_memory(|b| {
            let mut pinned: Option<PackedProgramKey> = None;
            let res = b.exec_packed_step_in_step_memory(
                input_tokens,
                &packed_slices,
                &bound_lanes,
                &conv_sides,
                total_rows,
                snapshot_for_rollback,
                scores,
                is_first,
                is_last,
                &mut pinned,
            );
            if let Some(k) = pinned {
                b.decode_packed_cache.unpin(k);
            }
            res
        })?;

        if self.profile_enabled {
            self.steps_in_tile.push(total_rows);
            let p = self.step_profile();
            let tot_ms = step_t0.elapsed().as_secs_f64() * 1e3;
            write_stage_stderr_line(&format!(
                "[PROFILE packed-step stage {}] lanes={} rows={total_rows} total={tot_ms:.2}ms | prep={:.2}ms run={:.2}ms rel={:.2}ms up={:.2}ms dn={:.2}ms (dags={} edmas={})\n",
                self.arena.rank,
                slices.len(),
                p.prepare_us / 1e3, p.run_us / 1e3, p.release_us / 1e3,
                p.upload_us / 1e3, p.download_us / 1e3, p.dag_count, p.edma_count,
            ));
        }

        Ok(Some(out))
    }

    // TODO(proof #1217): preparation and execution share the same validated key in step memory.
    fn ensure_packed_program(
        &mut self,
        packed_slices: &[PackedLaneSlice],
        bound_lanes: &[BoundLaneState],
        total_rows: u32,
        is_last: bool,
    ) -> Result<PackedProgramKey, String> {
        let key = PackedProgramKey::from_slices(packed_slices, 0, is_last, ExpertClass::Writing)?;
        let max_step_rows = self.arena.border_rows;
        key.validate(&self.arena, max_step_rows)?;
        let base = self.arena_base()?;

        if !self.decode_packed_cache.contains(&key) {
            let t0 = Instant::now();
            let compiled = {
                let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
                let live = guard
                    .as_mut()
                    .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
                let sram = live.sram_base;
                let pair_caps = self.v2_dispatch.ordinary;
                prepare_stage_program(
                    live,
                    self.arena.rank,
                    "packed_decode",
                    self.profile_enabled,
                    &mut self.wide_moe_cache,
                    &mut self.prefill_cache,
                    &mut self.decode_cache,
                    &mut self.mtp_cache,
                    &mut self.decode_packed_cache,
                    &[],
                    #[cfg(feature = "rapid-stage")]
                    &mut self.rapid_prefill_donors,
                    PrepareMode::Step { demand: true },
                    |session, admission| {
                        compile_packed_stage_writing(
                            session,
                            admission,
                            &mut self.bank,
                            self.routes.as_mut(),
                            pair_caps,
                            Some(sram),
                            &self.moe_scales_normal,
                            &self.moe_v2_plans,
                            &self.spec,
                            &self.arena,
                            base,
                            bound_lanes,
                            self.gdp_geom,
                            self.dsa_geom,
                            &self.dense_cfgs,
                            &self.moe_cfgs,
                            &self.gdp_index_of_block,
                            &self.sparse_index_of_block,
                            &key,
                            max_step_rows,
                            self.stage_order,
                        )
                    },
                )?
            };
            self.step_profile.prepare_us += t0.elapsed().as_secs_f64() * 1e6;
            let v2_counts = compiled.v2_moe_counts;
            let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
            let live = guard
                .as_mut()
                .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
            let dags_n = compiled.dags.len();
            let nodes = compiled.total_nodes;
            let prog_pages = compiled.command_pages;
            let gone = Released::default();
            let kept = self.decode_packed_cache.try_insert_miss_if_idle(
                &live.sram_guard,
                &mut live.session,
                key,
                compiled,
                &gone,
            );
            inserted("decode_packed_cache", kept, &gone, |p| p.release(&mut live.session))?;
            self.v2_moe_selection.of_mut(ExpertClass::Writing).note_compiled_counts(v2_counts);
            if self.profile_enabled {
                write_stage_stderr_line(&format!(
                    "[PROFILE packed-cache stage {}] MISS lanes={} rows={total_rows} | dags={dags_n} nodes={nodes} pages={prog_pages} prep={:.2}ms | cache_entries={} cache_pages={} free_pages={}\n",
                    self.arena.rank,
                    packed_slices.len(),
                    t0.elapsed().as_secs_f64() * 1e3,
                    self.decode_packed_cache.stats().entries,
                    self.decode_packed_cache.used_command_pages(),
                    live.session.free_command_pages(),
                ));
            }
        }
        Ok(key)
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_packed_step_in_step_memory(
        &mut self,
        input_tokens: &[i32],
        packed_slices: &[PackedLaneSlice],
        bound_lanes: &[BoundLaneState],
        conv_sides: &[u32],
        total_rows: u32,
        snapshot_for_rollback: bool,
        scores: Scores,
        is_first: bool,
        is_last: bool,
        pinned: &mut Option<PackedProgramKey>,
    ) -> Result<StepOutput, String> {
        let key = self.ensure_packed_program(packed_slices, bound_lanes, total_rows, is_last)?;
        let base = self.arena_base()?;
        let _ = self.decode_packed_cache.pin(key);
        *pinned = Some(key);

        if snapshot_for_rollback {
            for sl in packed_slices {
                let st = &mut self.lane_states[sl.lane];
                st.rollback_snap = Some(GdpRollbackSnap {
                    start_pos: sl.start_pos,
                    prev_conv_slot: st.conv_slot.clone(),
                    wrote_side_base: vec![0u32; st.conv_slot.len()],
                    wrote_rows: sl.row_count,
                });
            }
        }

        let (ctrl_slab, ctrl_bytes, head_spans, head_layout, head_pick, v2_moe_counts, dag_count) = {
            let slot_refs: Vec<&[u32]> = packed_slices
                .iter()
                .map(|sl| self.lane_states[sl.lane].conv_slot.as_slice())
                .collect();
            let prog = self
                .decode_packed_cache
                .get_hit(&key)
                .ok_or("cached packed decode program vanished")?;
            let packed = prog.ctrl.validate_and_pack(
                packed_slices,
                u64::from(self.arena.lane_state.context_len),
                self.spec.vocab_size,
                is_first,
                input_tokens,
                &slot_refs,
                conv_sides,
            )?;
            (
                prog.ctrl.slab,
                packed,
                prog.head_hfinal.zip(prog.head_logits),
                prog.head_layout,
                prog.head_pick,
                prog.v2_moe_counts,
                prog.dags.len() as u32,
            )
        };
        self.upload_bytes(ctrl_slab, &ctrl_bytes)?;

        let t_run = Instant::now();
        {
            let prog = self
                .decode_packed_cache
                .get_hit(&key)
                .ok_or("cached packed decode program vanished")?;
            let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
            let live = guard
                .as_mut()
                .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
            let refs: Vec<&PreparedDag> = prog.dags.iter().collect();
            let sram_ranges = if !self.moe_v2_plans.is_empty() {
                vec![SramRange::new("v2_sram_b", 0, 2 * V2_SRAM_BANK_MAX_BYTES)?]
            } else {
                Vec::new()
            };
            live.run_sequence_guarded(
                &format!("packed_decode_s{}_M{}_T{total_rows}", self.arena.rank, packed_slices.len()),
                &sram_ranges,
                self.has_compact_mme,
                &refs,
            )?;
        }
        self.v2_moe_selection.of_mut(ExpertClass::Writing).note_executed_counts(v2_moe_counts);
        self.step_profile.run_us += t_run.elapsed().as_secs_f64() * 1e6;
        self.step_profile.dag_count += dag_count;

        {
            let prog = self
                .decode_packed_cache
                .get_hit(&key)
                .ok_or("cached packed decode program vanished")?;
            for (m, sl) in packed_slices.iter().enumerate() {
                let st = &mut self.lane_states[sl.lane];
                prog.ctrl.advance_conv_slots(
                    m,
                    &mut st.conv_slot,
                    conv_sides[m],
                    st.rollback_snap
                        .as_mut()
                        .map(|snap| snap.wrote_side_base.as_mut_slice()),
                );
                st.pos = sl.start_pos + u64::from(sl.row_count);
            }
        }

        let mut out = StepOutput::default();
        if is_last {
            if let Some((s_hfinal, s_logits)) = head_spans {
                let hp = &self
                    .arena
                    .head
                    .as_ref()
                    .ok_or("last stage missing HeadWeightsPlan")?
                    .1;
                let vocab = hp.vocab_size;
                let can_keep_lists = scores == Scores::Lists
                    && head_pick.is_some()
                    && self.arena.kept_scores.is_some()
                    && packed_slices.iter().all(|sl| sl.row_count <= KEPT_SCORE_ROWS);

                let h_bf16 = if can_keep_lists {
                    let pick = head_pick.expect("checked Some");
                    let row_bytes = u64::from(vocab) * 2;
                    let mut edmas = Vec::with_capacity(packed_slices.len());
                    for sl in packed_slices {
                        let dst = kept_scores(&self.arena, base, sl.lane, vocab, 0, sl.row_count)?
                            .ok_or_else(|| format!("missing kept_scores for packed lane {}", sl.lane))?;
                        let src = pick
                            .rows
                            .subspan(
                                u64::from(sl.row_offset) * row_bytes,
                                u64::from(sl.row_count) * row_bytes,
                            )
                            .map_err(|e| format!("packed pick.rows subspan: {e}"))?;
                        let bytes_u32 = u32::try_from(dst.bytes())
                            .map_err(|_| "packed kept_scores copy exceeds u32")?;
                        let edma = EdmaTransfer::linear(src, dst, bytes_u32, Element::Bf16)
                            .map_err(|e| format!("packed kept_scores edma: {e:?}"))?;
                        edmas.push(Node { op: Operation::Edma(edma), after: vec![] });
                    }
                    self.run_edma_dag(|| Ok(edmas))?;
                    (out.tokens, out.lists) = self.read_head_pick(&pick, s_logits)?;
                    if self.arena.mtp.is_some() {
                        self.download_bf16(s_hfinal)?
                    } else {
                        Vec::new()
                    }
                } else {
                    self.return_head_logits_f32 = scores != Scores::None;
                    self.take_head_lists = false;
                    let decoded = self.decode_head_outputs_with_layout(
                        s_hfinal,
                        s_logits,
                        total_rows,
                        vocab,
                        hp.logits_in_fp32(),
                        head_layout,
                        head_pick,
                    );
                    self.return_head_logits_f32 = true;
                    let (argmax, logits, h_all) = decoded?;
                    out.tokens = argmax;
                    if scores != Scores::None {
                        out.logits_f32 = logits;
                    }
                    h_all
                };

                if self.arena.mtp.is_some() && !h_bf16.is_empty() {
                    let dim = self.spec.dim as usize;
                    for sl in packed_slices {
                        let start = (sl.row_offset as usize) * dim;
                        let end = start + (sl.row_count as usize) * dim;
                        if end > h_bf16.len() {
                            return Err("packed h_final shorter than slice rows".into());
                        }
                        let st = &mut self.lane_states[sl.lane];
                        if sl.start_pos >= st.pending_mtp_h_base {
                            let keep_rows = (sl.start_pos - st.pending_mtp_h_base) as usize;
                            st.pending_mtp_h.truncate(keep_rows * dim);
                        } else {
                            st.pending_mtp_h_base = sl.start_pos;
                            st.pending_mtp_h.clear();
                        }
                        st.pending_mtp_h.extend_from_slice(&h_bf16[start..end]);
                    }
                }
            }
        }
        Ok(out)
    }
}

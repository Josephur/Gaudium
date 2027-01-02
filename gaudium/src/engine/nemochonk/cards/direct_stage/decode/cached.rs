//! Prepares the programs of a decode step ahead of time and runs the prepared ones.

use super::super::prefill::{masked_reserve, secondary_room};
use super::*;

/// Above this lane count, prewarm only lane 0's steady decode/verify widths so the 32,768-page
/// command pool leaves room for active packed groups and prompt tiles until Lane-as-Data (#1296).
const PREWARM_ALL_LANES_MAX: usize = 4;

// TODO(proof #1217): every bucket keeps lane zero's steady steps, without warming permutations of packed lanes.
pub(super) fn hot_shapes(lanes: usize, buckets: &[u32], max_width: u32) -> impl Iterator<Item = (usize, u32, u32)> + '_ {
    let primary = buckets.iter().enumerate().flat_map(move |(i, &bucket)| {
        let widths = if i == 0 { [4, 3, 1, 2, 5] } else { [4, 1, 3, 2, 5] };
        widths.into_iter().filter(move |&w| w <= max_width).map(move |w| (0, bucket, w))
    });
    let others = buckets.iter().flat_map(move |&bucket| {
        [4, 1].into_iter().filter(move |&w| w <= max_width)
            .flat_map(move |w| (1..lanes).map(move |lane| (lane, bucket, w)))
    });
    primary.chain(others).filter(move |&(lane, _, width)| {
        lanes <= PREWARM_ALL_LANES_MAX || (lane == 0 && matches!(width, 1 | 4))
    })
}

// For file experts, make room for both prompt widths before preparing the
// shorter verification steps at the end of a reply.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WarmSet {
    All,
    Steady,
    Partial,
}

fn warm_shapes(
    lanes: usize, buckets: &[u32], max_width: u32, set: WarmSet,
) -> impl Iterator<Item = (usize, u32, u32)> + '_ {
    hot_shapes(lanes, buckets, max_width).filter(move |&(_, _, width)| match set {
        WarmSet::All => true,
        WarmSet::Steady => matches!(width, 1 | 4),
        WarmSet::Partial => matches!(width, 2 | 3),
    })
}

#[test]
fn file_experts_keep_steady_steps_in_every_warm_bucket() {
    let buckets = [512, 2048, 8192, 32768];
    let steps = warm_shapes(1, &buckets, 5, WarmSet::Steady).collect::<Vec<_>>();
    assert_eq!(steps.len(), 8);
    for bucket in buckets {
        for width in [1, 4] {
            assert!(steps.contains(&(0, bucket, width)));
        }
    }
    assert_eq!(warm_shapes(1, &buckets, 5, WarmSet::All).count(), 20);
    assert_eq!(warm_shapes(1, &buckets, 1, WarmSet::Steady).count(), 4);
    let rest = warm_shapes(1, &buckets, 5, WarmSet::Partial).collect::<Vec<_>>();
    assert_eq!(rest.len(), 8);
    assert!(rest.iter().all(|s| !steps.contains(s) && matches!(s.2, 2 | 3)));
    assert_eq!(warm_shapes(1, &buckets, 1, WarmSet::Partial).count(), 0);
}

#[test]
fn parallel_prewarm_keeps_the_single_user_verify_and_decode_keys() {
    let buckets = [512, 2048, 8192, 16384].map(|n| ctx_bucket_for(n, 262144).unwrap());
    let one = hot_shapes(1, &buckets, 8).collect::<Vec<_>>();
    for lanes in [2usize, 3, 4, 5, 8, 16, 24, 32] {
        let keys = hot_shapes(lanes, &buckets, 16).take(DEFAULT_CACHE_CAPACITY).collect::<Vec<_>>();
        if lanes <= PREWARM_ALL_LANES_MAX {
            assert!(keys.starts_with(&one));
        } else {
            assert_eq!(keys.len(), 2 * buckets.len());
            assert!(keys.iter().all(|&(lane, _, width)| lane == 0 && matches!(width, 1 | 4)));
        }
        for prompt in [8_198, 16_426] {
            for width in [1, 4] {
                let bucket = step_ctx_bucket(prompt + u64::from(width), 262_144, true).unwrap();
                assert!(keys.contains(&(0, bucket, width)));
            }
        }
        assert_eq!(keys.iter().collect::<std::collections::BTreeSet<_>>().len(), keys.len());
        assert!(hot_shapes(lanes, &buckets, 1).all(|(l, _, w)| l < lanes && w == 1));
    }
}

impl DirectStageBackend {
    /// Compiles the hot steady-state decode/verify program shapes at load time (bounded by
    /// `DEFAULT_CACHE_CAPACITY` and `MIN_FREE_CMD_PAGES_FOR_COMPILE`). Other
    /// shapes, including packed groups, compile on demand.
    ///
    /// Beyond one packed group, leave room for actual packed keys and prompt tiles.
    /// Warm only the primary lane's steady decode and verify widths in each bucket.
    pub fn prewarm_hot_decode_programs(&mut self) -> Result<usize, String> {
        let short = prefill_room::decode_set_short(self.prefill_pool_pin, self.prefill_options.tiles.pool_pages);
        let limited = short || self.prefill_options.resident_tail != 0;
        self.warm_decode_set(if limited { WarmSet::Steady } else { WarmSet::All })
    }

    pub(in crate::engine::nemochonk::cards::direct_stage) fn prewarm_partial_steps(&mut self) -> Result<usize, String> {
        self.warm_decode_set(WarmSet::Partial)
    }

    fn warm_decode_set(&mut self, set: WarmSet) -> Result<usize, String> {
        let t0 = Instant::now();
        let base = self.arena_base()?;
        let is_last_stage = self.arena.rank + 1 == self.arena.world_size;
        let max_len = self.arena.lane_state.capacity_len as u32;
        if max_len == 0 {
            return Ok(0);
        }
        let max_width = self.arena.border_rows.min(max_len);
        // With the pin the rest of the pages belongs to the experts of the prompt.
        let pinned = self.prefill_pool_pin;
        let mut buckets = Vec::new();
        let short = prefill_room::decode_set_short(pinned, self.prefill_options.tiles.pool_pages);
        for &target in if short { &[512u32, 2_048, 8_192][..] } else { &[512, 2_048, 8_192, 16_384] } {
            if target > max_len && !buckets.is_empty() {
                continue;
            }
            let b = ctx_bucket_for(u64::from(target.min(max_len)), max_len)?;
            if !buckets.contains(&b) {
                buckets.push(b);
            }
        }

        let mut compiled_count = 0usize;
        let partial = set == WarmSet::Partial;
        // Long cached conversations see a cold partial step on the first
        // short reply. Fill those buckets first with the remaining pages.
        if partial {
            buckets.reverse();
        }
        'outer: for (lane, ctx_bucket, sub_rows) in warm_shapes(self.arena.lanes, &buckets, max_width, set) {
            if self.decode_cache.stats().entries >= self.decode_cache.capacity() {
                break 'outer;
            }
            let key = DecodeProgramKey {
                lane,
                sub_rows,
                border_row_offset: 0,
                ctx_bucket,
                want_all_logits: is_last_stage,
                expert_class: ExpertClass::Writing,
            };
            if self.decode_cache.contains(&key) {
                continue;
            }
            let bound_lane = self.bound_lane(lane)?;
            let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
            let live = guard
                .as_mut()
                .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
            let floor = prefill_room::decode_floor(pinned, short, compiled_count);
            let required = if partial { floor.max(masked_reserve()) } else { floor };
            if live.session.free_command_pages() < required {
                break 'outer;
            }
            let prog = match compile_unified_stage_writing(
                &mut live.session,
                Admission::Conservative,
                &mut self.bank,
                self.routes.as_mut(),
                self.v2_dispatch.ordinary,
                Some(live.sram_base),
                &self.moe_scales_normal,
                &self.moe_v2_plans,
                &self.spec,
                &self.arena,
                base,
                &bound_lane,
                self.gdp_geom,
                self.dsa_geom,
                &self.dense_cfgs,
                &self.moe_cfgs,
                &self.gdp_index_of_block,
                &self.sparse_index_of_block,
                key,
                self.stage_order,
                self.bf16_join,
            ) {
                Ok(prog) => prog,
                Err(PrepareError::Full(_)) => break 'outer,
                Err(e) => return Err(e.message()),
            };
            // TODO(proof #1217): keep the same first-request reserve as the
            // masked prompt. Release the complete binding on a shortfall.
            if partial && !secondary_room(&live.session, masked_reserve()) {
                prog.release(&mut live.session).map_err(|e| e.to_string())?;
                break 'outer;
            }
            let v2_counts = prog.v2_moe_counts;
            let gone = Released::default();
            let kept = self
                .decode_cache
                .try_insert_miss(key, prog, &[], |old| gone.note(old.release(&mut live.session)))
                .map(drop);
            inserted("prewarm decode_cache", kept, &gone, |p| p.release(&mut live.session))?;
            self.v2_moe_selection.of_mut(key.expert_class).note_compiled_counts(v2_counts);
            compiled_count += 1;
        }

        // Prime is context independent. Warm the primary lane's MTP chain
        // in each trunk bucket before reserving entries for other lanes.
        let mut mtp_compiled = 0usize;
        if !partial && self.arena.mtp.is_some() && self.mtp_dsa_geom.is_some() && !buckets.is_empty() {
            let mtp_bucket = buckets[0];
            let mtp_specs = [
                (
                    mtp_bucket,
                    MtpProgramKind::DraftChain {
                        depth: MTP_CACHE_MAX_DEPTH,
                        head_mode: self.default_draft_head_mode,
                        searched: false,
                    },
                ),
                (0u32, MtpProgramKind::Prime { rows: 1 }),
                (0u32, MtpProgramKind::Prime { rows: 2 }),
                (0u32, MtpProgramKind::Prime { rows: 3 }),
            ];
            let warm_lanes = if self.arena.lanes > PREWARM_ALL_LANES_MAX { 1 } else { self.arena.lanes };
            'mtp_outer: for lane in 0..warm_lanes {
                let extra = if lane == 0 { &buckets[1..] } else { &[] };
                let chains = extra.iter().map(|&b| (b, mtp_specs[0].1));
                for (mbucket, kind) in mtp_specs.into_iter().chain(chains) {
                    if self.mtp_cache.stats().entries >= self.mtp_cache.capacity() {
                        break 'mtp_outer;
                    }
                    let mkey = MtpProgramKey { lane, ctx_bucket: mbucket, kind };
                    if self.mtp_cache.contains(&mkey) {
                        continue;
                    }
                    let free_ok = {
                        let guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
                        let live = guard
                            .as_ref()
                            .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
                        live.session.free_command_pages() >= MIN_FREE_CMD_PAGES_FOR_COMPILE
                    };
                    if !free_ok {
                        break 'mtp_outer;
                    }
                    self.ensure_mtp_program(&mkey, &[], false)?;
                    mtp_compiled += 1;
                }
            }
        }

        let (used_pages, free_pages) = {
            let guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
            let live = guard
                .as_ref()
                .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
            (
                live.session.command_footprint().command_pages,
                live.session.free_command_pages(),
            )
        };
        let label = if partial { "prewarm partial" } else { "prewarm" };
        write_stage_stderr_line(&format!(
            "[{label} stage {}] compiled {compiled_count} trunk + {mtp_compiled} mtp programs (lanes={} max_width={max_width} buckets={buckets:?}) in {:.1}ms | cmd_pages={used_pages} free_pages={free_pages}\n",
            self.arena.rank,
            self.arena.lanes,
            t0.elapsed().as_secs_f64() * 1e3,
        ));
        Ok(compiled_count + mtp_compiled)
    }

    /// The prepared program that `rows` rows of `lane` from `start_pos` run.
    pub(in crate::engine::nemochonk::cards::direct_stage) fn decode_key(
        &self,
        lane: usize,
        start_pos: u64,
        rows: u32,
        border_row_offset: u32,
        want_all_logits: bool,
        expert_class: ExpertClass,
    ) -> Result<DecodeProgramKey, String> {
        let max_len = self.arena.lane_state.capacity_len as u32;
        Ok(DecodeProgramKey {
            lane,
            sub_rows: rows,
            border_row_offset,
            ctx_bucket: step_ctx_bucket(start_pos + u64::from(rows), max_len, self.dsa_geom.even_batches)?,
            want_all_logits,
            expert_class,
        })
    }

    /// Returns true if this call had to prepare `key`, false on a cache hit.
    pub(in crate::engine::nemochonk::cards::direct_stage) fn ensure_decode_program(
        &mut self,
        key: DecodeProgramKey,
    ) -> Result<bool, String> {
        if self.decode_cache.keep(&key) {
            #[cfg(feature = "rapid-stage")]
            if let Some(km) = self.rapid_decode_kernels.get(&key) {
                rapid::note_cached_kernels(rapid::CacheKey::Decode(key), km);
            }
            return Ok(false);
        }
        let base = self.arena_base()?;
        let bound_lane = self.bound_lane(key.lane)?;
        let t0 = Instant::now();
        #[cfg(feature = "rapid-stage")]
        let mut rapid_recorded = BTreeMap::new();
        let compiled = {
            let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
            let live = guard
                .as_mut()
                .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
            let sram = live.sram_base;
            let pair_caps = self.v2_dispatch.ordinary;
            prepare_stage_program(
                live, self.arena.rank, "decode", self.profile_enabled,
                &mut self.wide_moe_cache, &mut self.prefill_cache,
                &mut self.decode_cache, &mut self.mtp_cache,
                &mut self.decode_packed_cache, &[],
                #[cfg(feature = "rapid-stage")]
                &mut self.rapid_prefill_donors,
                PrepareMode::Step { demand: key.expert_class == ExpertClass::Writing },
                |session, admission| {
                        let mut build = || compile_unified_stage_writing(
                        session, admission,
                        &mut self.bank,
                        self.routes.as_mut(),
                        pair_caps,
                        Some(sram),
                        &self.moe_scales_normal,
                        &self.moe_v2_plans,
                        &self.spec,
                        &self.arena,
                        base,
                        &bound_lane,
                        self.gdp_geom,
                        self.dsa_geom,
                        &self.dense_cfgs,
                        &self.moe_cfgs,
                        &self.gdp_index_of_block,
                        &self.sparse_index_of_block,
                        key,
                        self.stage_order,
                        self.bf16_join,
                    );
                    #[cfg(feature = "rapid-stage")]
                    {
                        let (result, kernels) = rapid::record_kernels(&mut build);
                        if result.is_ok() {
                            rapid_recorded = kernels;
                        }
                        result
                    }
                    #[cfg(not(feature = "rapid-stage"))]
                    build()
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
        let pages = compiled.dags.iter().map(PreparedDag::command_pages).sum::<usize>();
        let nodes = compiled.total_nodes;
        let target = if self.packed_step_enabled && self.arena.lanes > PREWARM_ALL_LANES_MAX {
            trunk_page_shares(self.arena.lanes).0
        } else { usize::MAX };
        let gone = Released::default();
        let kept = retain_program(
            &mut self.decode_cache, &live.sram_guard, key, compiled, &[], target,
            |p| p.dags.iter().map(PreparedDag::command_pages).sum(),
            |old| gone.note(old.release(&mut live.session)),
        );
        inserted("decode_cache", kept, &gone, |p| p.release(&mut live.session))?;
        #[cfg(feature = "rapid-stage")]
        {
            rapid::note_cached_kernels(rapid::CacheKey::Decode(key), &rapid_recorded);
            self.rapid_decode_kernels.insert(key, rapid_recorded);
        }
        self.v2_moe_selection.of_mut(key.expert_class).note_compiled_counts(v2_counts);
        if self.profile_enabled {
            let ak = key.ctx_bucket.min(self.arena.lane_state.capacity_len as u32);
            let raw_bf16 = self.dsa_geom.decode_raw_bf16(ak);
            let two_stage = self.dsa_geom.uses_two_stage_scan(ak, key.sub_rows, raw_bf16);
            let nch = ak.div_ceil(DSA_STAGE1_CHUNK);
            let cb = if two_stage { self.dsa_geom.step_chunks_batch(key.sub_rows, nch) } else { 1 };
            let nb = if two_stage { indexer_two_stage_batches(ak, cb) } else { 1 };
            write_stage_stderr_line(&format!(
                "[PROFILE cache stage {}] MISS lane={} T={} ctx_bucket={} logits={} | dags={} nodes={} prep={:.2}ms | idx_mode={} cb={} batches={} pp={} raw_bf16={} fastpath={} | cmd_pages={} free_pages={} entries={} pages={pages}\n",
                self.arena.rank,
                key.lane,
                key.sub_rows,
                key.ctx_bucket,
                key.want_all_logits,
                dags_n,
                nodes,
                t0.elapsed().as_secs_f64() * 1e3,
                if two_stage { "two_stage" } else { "single_stage" },
                cb,
                nb,
                self.dsa_geom.decode_idx_fastpath && two_stage && nb >= 2,
                raw_bf16,
                self.dsa_geom.decode_idx_fastpath,
                live.session.command_footprint().command_pages,
                live.session.free_command_pages(),
                self.decode_cache.stats().entries,
            ));
        }
        Ok(true)
    }

    pub(super) fn exec_cached_decode_rows(
        &mut self,
        lane: usize,
        start_pos: u64,
        rows: u32,
        input_tokens: &[i32],
        border_row_offset: u32,
        want_all_logits: bool,
        expert_class: ExpertClass,
    ) -> Result<LaneRowsOutput, String> {
        let mut pinned_decode: Option<DecodeProgramKey> = None;
        let res = self.exec_cached_decode_rows_inner(
            lane,
            start_pos,
            rows,
            input_tokens,
            border_row_offset,
            want_all_logits,
            expert_class,
            &mut pinned_decode,
        );
        if let Some(k) = pinned_decode {
            self.decode_cache.unpin(k);
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_cached_decode_rows_inner(
        &mut self,
        lane: usize,
        start_pos: u64,
        rows: u32,
        input_tokens: &[i32],
        border_row_offset: u32,
        want_all_logits: bool,
        expert_class: ExpertClass,
        pinned_decode: &mut Option<DecodeProgramKey>,
    ) -> Result<LaneRowsOutput, String> {
        let bound_lane = self.bound_lane(lane)?;
        let conv_side = bound_lane
            .gdp
            .first()
            .map_or(rows, |g| g.conv_side());
        let key = self.decode_key(lane, start_pos, rows, border_row_offset, want_all_logits, expert_class)?;
        let ctx_bucket = key.ctx_bucket;
        let is_first_stage = self.arena.rank == 0;
        let is_last_stage = self.arena.rank + 1 == self.arena.world_size;

        let prepared = self.ensure_decode_program(key)?;
        let _ = self.decode_cache.pin(key);
        *pinned_decode = Some(key);

        // Validate dynamic control words and pack into ONE single host->card transfer.
        let (
            ctrl_slab,
            readers,
            ctrl_bytes,
            head_spans,
            head_layout,
            head_pick,
            expert_words,
            v2_moe_counts,
            dag_count,
        ) = {
            let prog = self
                .decode_cache
                .get_hit(&key)
                .ok_or("cached decode program vanished")?;
            let packed = prog.ctrl.validate_and_pack(
                start_pos,
                u64::from(self.arena.lane_state.context_len),
                ctx_bucket,
                self.spec.vocab_size,
                is_first_stage,
                input_tokens,
                &self.lane_states[lane].conv_slot,
                conv_side,
            )?;
            (
                prog.ctrl.slab,
                prog.readers,
                packed,
                prog.head_hfinal.zip(prog.head_logits),
                prog.head_layout,
                prog.head_pick,
                prog.expert_words,
                prog.v2_moe_counts,
                prog.dags.len() as u32,
            )
        };
        self.upload_bytes(ctrl_slab, &ctrl_bytes)?;

        // Run the entire stage's unified `PreparedDag` sequence in ONE call!
        let t_run = Instant::now();
        {
            let prog = self
                .decode_cache
                .get_hit(&key)
                .ok_or("cached decode program vanished")?;
            let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
            let live = guard
                .as_mut()
                .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
            let refs: Vec<&PreparedDag> = prog.dags.iter().collect();
            let sram_ranges = if let Some(packed) = self
                .arena
                .packed
                .as_ref()
                .filter(|_| self.arena.formats.lbf16_head || self.arena.formats.lbf16_trunk)
            {
                let bytes = prog
                    .expert_words
                    .as_ref()
                    .map_or(0, |w| w.plan.sram_needed_bytes())
                    .max(packed.sram_bytes());
                vec![SramRange::new("lbf16_and_experts", 0, bytes)?]
            } else if !self.moe_v2_plans.is_empty() {
                let more = self.arena.moe_extra.map_or(0, |sp| sp.bytes());
                vec![SramRange::new("v2_sram_b", 0, 2 * V2_SRAM_BANK_MAX_BYTES + more)?]
            } else if let Some(words) = &prog.expert_words {
                vec![SramRange::new("bf16_sram_b", 0, words.plan.sram_needed_bytes())?]
            } else {
                Vec::new()
            };
            if let Some(t) = &mut live.timing {
                t.bucket = ctx_bucket;
                t.prepared = prepared;
            }
            live.run_sequence_guarded(
                &format!("cached_decode_s{}_T{rows}", self.arena.rank),
                &sram_ranges,
                self.has_compact_mme,
                &refs,
            )?;
        }
        self.v2_moe_selection.of_mut(expert_class).note_executed_counts(v2_moe_counts);
        self.step_profile.run_us += t_run.elapsed().as_secs_f64() * 1e6;
        self.step_profile.dag_count += dag_count;
        if let Some(words) = expert_words {
            let raw = self.download_bytes(words.span)?;
            words.check(&raw).map_err(|e| format!("stage {} T={rows}: {e}", self.arena.rank))?;
        }

        if self.observations.as_ref().is_some_and(|o| o.active(lane)) {
            let outputs = readers.ok_or("missing prepared observation outputs")?;
            let region = outputs.region.map(|s| self.download_bytes(s)).transpose()?.unwrap_or_default();
            let border = outputs.border.map(|(_, s)| self.download_bytes(s)).transpose()?.unwrap_or_default();
            let hidden = (self.spec.dim as usize).checked_mul(2).ok_or("hidden width overflow")?;
            let stride = hidden.checked_mul(self.spec.wide_residual.num_residuals as usize).ok_or("residual width overflow")?;
            let obs = self.observations.as_mut().ok_or("missing stage reader")?;
            let query = outputs.unpack(&region, &border, stride, hidden, obs.query_unit(lane), |block, row| {
                obs.retain(lane, block, row)
            })?;
            if !query.is_empty() {
                obs.query(lane, query);
            }
        }

        // Advance per-GDP conv_slot & rollback snapshot identically to the on-card `gdp_preps` sequence.
        {
            let prog = self
                .decode_cache
                .get_hit(&key)
                .ok_or("cached decode program vanished")?;
            let st = &mut self.lane_states[lane];
            prog.ctrl.advance_conv_slots(
                &mut st.conv_slot,
                conv_side,
                st.rollback_snap
                    .as_mut()
                    .map(|snap| snap.wrote_side_base.as_mut_slice()),
            );
            st.pos = start_pos + u64::from(rows);
        }

        let mut out = LaneRowsOutput::default();
        if is_last_stage && want_all_logits {
            if let Some((s_hfinal, s_logits)) = head_spans {
                let hp = &self
                    .arena
                    .head
                    .as_ref()
                    .ok_or("last stage missing HeadWeightsPlan")?
                    .1;
                let listed = head_pick.filter(|p| self.take_head_lists && p.kept);
                if let Some(pick) = listed {
                    (out.argmax_tokens, out.lists) = self.read_head_pick(&pick, s_logits)?;
                    out.last_hidden_bf16 = self.download_bf16(s_hfinal)?;
                    return Ok(out);
                }
                let (argmax, logits, h_bf16) = self.decode_head_outputs_with_layout(
                    s_hfinal,
                    s_logits,
                    rows,
                    hp.vocab_size,
                    hp.logits_in_fp32(),
                    head_layout,
                    head_pick,
                )?;
                out.argmax_tokens = argmax;
                out.logits_f32 = logits;
                out.last_hidden_bf16 = h_bf16;
            }
        }
        Ok(out)
    }

    /// The best token of each row of a listed readout, and the lists.
    pub(super) fn read_head_pick(
        &mut self,
        pick: &HeadPick,
        s_logits: Span,
    ) -> Result<(Vec<i32>, Vec<u8>), String> {
        let mut lists = self.download_bytes(pick.out)?;
        let tokens = match pick.kind {
            HeadPickKind::F32 { of, best } => {
                let best: Vec<u8> = lists.drain(..best.bytes() as usize).collect();
                direct_f32_rows::tokens(of, &best)?
            }
            HeadPickKind::Bf16ListsOnly { rows: p_rows, vocab: p_vocab } => {
                match try_argmax_from_lists(&lists, p_rows, p_vocab)? {
                    Some(tokens) => tokens,
                    None => {
                        let raw = self.download_bytes(s_logits)?;
                        let vocab = p_vocab as usize;
                        let row_bytes = vocab * 2;
                        let mut argmax = Vec::with_capacity(p_rows as usize);
                        for r in 0..p_rows as usize {
                            let slice = &raw[r * row_bytes..(r + 1) * row_bytes];
                            let mut best_i = 0usize;
                            let mut best_v = f32::NEG_INFINITY;
                            for (idx, c) in slice.chunks_exact(2).enumerate() {
                                let v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                                if !v.is_finite() {
                                    return Err("nonfinite logit row".to_owned());
                                }
                                if v > best_v {
                                    best_v = v;
                                    best_i = idx;
                                }
                            }
                            argmax.push(best_i as i32);
                        }
                        argmax
                    }
                }
            }
        };
        Ok((tokens, lists))
    }
}

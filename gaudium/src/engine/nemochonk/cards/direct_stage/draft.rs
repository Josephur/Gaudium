//! Drafts of the built-in MTP layers (single-lane and batched `M = 2..=4`).

use super::*;

/// One lane's request inside a batched Stage-3 `MtpDraft` (`M ∈ 2..=4`).
///
/// Each lane keeps its own `prime_tokens`, `anchor_pos`, `anchor_token`, `eos_tokens`, and
/// `sample` (`None` = greedy, `Some(...)` = coupled Gumbel-max with its own seed/temperature/top-k/p),
/// and can sit at a distinct `ctx_bucket` while sharing one packed `DraftChain(depth)` DAG.
#[derive(Clone, Debug)]
pub struct MtpDraftBatchSlice<'a> {
    pub lane: usize,
    pub prime_tokens: &'a [i32],
    pub anchor_pos: u64,
    pub anchor_token: i32,
    pub depth: usize,
    pub eos_tokens: &'a [i32],
    pub sample: Option<DraftSampleSpec>,
}

// TODO(rusty-bends-overhaul): grouping by depth and head permutes the request indices once.
// A group's programs never mix head layouts and the caller scatters outputs by original index.
fn draft_groups(
    modes: impl Iterator<Item = (usize, MtpDraftHeadMode)>,
) -> BTreeMap<(usize, MtpDraftHeadMode), Vec<usize>> {
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for (i, key) in modes.enumerate() {
        groups.entry(key).or_default().push(i);
    }
    groups
}

#[test]
fn interleaved_heads_preserve_every_request_index() {
    use MtpDraftHeadMode::{FullBf16, FullFp8, ShortlistFp8};
    let modes = [(3, FullBf16), (3, ShortlistFp8), (2, FullBf16), (3, FullBf16),
                 (3, FullFp8), (3, ShortlistFp8), (3, FullBf16), (3, FullBf16)];
    let groups = draft_groups(modes.into_iter());
    assert_eq!(groups[&(3, FullBf16)], [0, 3, 6, 7]);
    assert_eq!(groups[&(3, ShortlistFp8)], [1, 5]);
    assert_eq!(groups[&(2, FullBf16)], [2]);
    assert_eq!(groups[&(3, FullFp8)], [4]);
}

impl DirectStageBackend {
    // TODO(rusty-bends-overhaul): guard the full unpack range even when a single packed head shares the program with experts.
    fn mtp_sram_bytes(&self) -> u64 {
        self.arena
            .packed
            .as_ref()
            .map_or(2 * SRAM_BANK_BUDGET_BYTES, |p| p.sram_bytes())
    }
    fn prime_sram(&self) -> Result<Vec<SramRange>, String> {
        if self.arena.formats.lbf16_drafter {
            Ok(vec![SramRange::new("lbf16_prime", 0, self.mtp_sram_bytes())?])
        } else {
            Ok(Vec::new())
        }
    }

    fn retain_mtp(
        &mut self,
        key: MtpProgramKey,
        compiled: CachedMtpProgram,
        beside: &[MtpProgramKey],
        start: Instant,
    ) -> Result<(), String> {
        let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
        let live = guard
            .as_mut()
            .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
        let cache = &mut self.mtp_cache;
        let pages = |p: &CachedMtpProgram| p.dags.iter().map(PreparedDag::command_pages).sum::<usize>();
        let cost = pages(&compiled);
        let target = if self.arena.lanes > PACKED_MAX_LANES {
            DEFAULT_PACKED_MAX_COMMAND_PAGES / 2
        } else { usize::MAX };
        if let Err((uninserted, msg)) = decode::retain_program(
            cache, &live.sram_guard, key, compiled, beside, target, pages,
            |old| old.release(&mut live.session),
        ) {
            uninserted.release(&mut live.session);
            return Err(format!("mtp_cache insert failed: {msg}"));
        }
        if self.profile_enabled {
            let (kind, rows, lanes) = match key.kind {
                MtpProgramKind::Prime { rows } => ("prime", rows, 1),
                MtpProgramKind::PrimeBatch { rows } => ("host", rows, 1),
                MtpProgramKind::PrimeFromHbm { rows, .. } => ("prompt", rows, 1),
                MtpProgramKind::DraftChain { depth, .. } => ("draft", depth, 1),
                MtpProgramKind::BatchDraftChain(batch) => ("batch", batch.depth, batch.count()),
            };
            write_stage_stderr_line(&format!(
                "[PROFILE mtp-cache stage {}] MISS kind={kind} lanes={lanes} rows={rows} pages={cost} prep={:.2}ms free_pages={} evictions={}\n",
                self.arena.rank, start.elapsed().as_secs_f64() * 1e3,
                live.session.free_command_pages(), cache.stats().evictions,
            ));
        }
        Ok(())
    }

    /// Ensures `key` is compiled and resident in `self.mtp_cache` on rank `N - 1`.
    /// `beside`: the programs already prepared for the same launch, which stay resident.
    pub(super) fn ensure_mtp_program(&mut self, key: MtpProgramKey, beside: &[MtpProgramKey], demand: bool) -> Result<(), String> {
        if self.mtp_cache.keep(&key) {
            return Ok(());
        }
        let mtp_geom = self
            .mtp_dsa_geom
            .ok_or("ensure_mtp_program missing mtp_dsa_geom")?;
        let base = self.arena_base()?;
        let bound_lane = self.bound_lane(key.lane)?;
        let t0 = Instant::now();
        let compiled = {
            let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
            let live = guard
                .as_mut()
                .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
            let sram = live.sram_base;
            prepare_stage_program(
                live, self.arena.rank, "mtp", self.profile_enabled,
                &mut self.wide_moe_cache, &mut self.prefill_cache,
                &mut self.decode_cache, &mut self.mtp_cache,
                &mut self.decode_packed_cache, beside, PrepareMode::Step { demand },
                |session, admission| compile_cached_mtp_program(
                    session, admission, self.stage_order,
                    &mut self.bank,
                    self.routes.as_mut(),
                    Some(sram),
                    &self.mtp_scales_normal,
                    &self.mtp_v2_plans,
                    &self.spec,
                    &self.arena,
                    base,
                    &bound_lane,
                    mtp_geom,
                    &self.mtp_moe_cfgs,
                    key,
                    self.shortlist_is_identity,
                ),
            )?
        };
        self.step_profile.prepare_us += t0.elapsed().as_secs_f64() * 1e6;
        self.retain_mtp(key, compiled, beside, t0)
    }

    /// The hidden rows of `rows` that MTP has not consumed after `primed` of them. The last row
    /// always stays: a checkpoint keeps it, since the next token after it may change.
    // TODO(rusty-bends-overhaul): returns `max(rows - primed, 1)` rows that end at row `rows`.
    pub(super) fn unprimed_tail(&mut self, hidden: Span, rows: u32, primed: u32) -> Result<Vec<u16>, String> {
        let (first, keep) = unprimed_rows(rows, primed)?;
        let row_b = self.spec.dim as u64 * 2;
        let tail = hidden
            .subspan(u64::from(first) * row_b, u64::from(keep) * row_b)
            .map_err(|e| format!("hidden tail subspan: {e}"))?;
        self.download_bf16(tail)
    }

    /// Primes `prime_tokens` from host-resident `prime_h_bf16` (must run inside `with_step_memory`)
    /// using cached `PrimeBatch` (`16, 4, ...`) and prewarmed `Prime(1..=3)` entries so short
    /// canonical prompt tiles (`<= 16` rows) pay zero one-off MTP compiles.
    // TODO(rusty-bends-overhaul): advances `lane_states[lane].mtp_pos` to `base_pos + prime_tokens.len()`
    // with `prime_h_bf16.len() == prime_tokens.len() * dim`, matching `prime_mtp_from_hbm`.
    pub(super) fn prime_mtp_from_host(
        &mut self,
        lane: usize,
        base_pos: u64,
        prime_tokens: &[i32],
        prime_h_bf16: &[u16],
    ) -> Result<(), String> {
        if self.arena.mtp.is_none() || prime_tokens.is_empty() {
            return Ok(());
        }
        if lane >= self.arena.lanes {
            return Err(format!("mtp prime_from_host lane {lane} >= {}", self.arena.lanes));
        }
        let dim = self.spec.dim as usize;
        if prime_h_bf16.len() != prime_tokens.len().saturating_mul(dim) {
            return Err(format!(
                "mtp prime_from_host hidden len {} != {} * {dim}",
                prime_h_bf16.len(),
                prime_tokens.len()
            ));
        }
        let t_mtp = Instant::now();
        self.record_mtp_tokens(lane, prime_tokens);
        let done = if self.bypass_decode_cache {
            0
        } else {
            self.prime_mtp_host_batched(lane, base_pos, prime_tokens, prime_h_bf16)?
        };
        let rem = prime_tokens.len() - done;
        if rem > 0 {
            let rem_pos = base_pos + done as u64;
            let rem_toks = &prime_tokens[done..];
            let rem_h = &prime_h_bf16[done * dim..];
            if !self.bypass_decode_cache
                && rem <= MTP_CACHE_MAX_DEPTH as usize
                && self.mtp_dsa_geom.is_some()
            {
                let max_ctx = u64::from(self.arena.lane_state.context_len);
                let pk = MtpProgramKey {
                    lane,
                    ctx_bucket: 0,
                    kind: MtpProgramKind::Prime { rows: rem as u32 },
                };
                self.ensure_mtp_program(pk, &[], true)?;
                let (prime_slab, payload) = {
                    let pp = self
                        .mtp_cache
                        .get_hit(&pk)
                        .ok_or("cached MTP Prime vanished")?;
                    let pctrl = pp.ctrl.standard()?;
                    (
                        pctrl.prime_slab,
                        pctrl.pack_prime(
                            rem_pos,
                            max_ctx,
                            0,
                            self.spec.vocab_size,
                            rem_toks,
                            rem_h,
                        )?,
                    )
                };
                self.upload_bytes(prime_slab, &payload)?;
                let t_run = Instant::now();
                let ran_dags: u32 = {
                    let pp = self
                        .mtp_cache
                        .get_ref(&pk)
                        .ok_or("cached MTP Prime vanished")?;
                    let refs: Vec<&PreparedDag> = pp.dags.iter().collect();
                    let cnt = refs.len() as u32;
                    let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
                    let live = guard
                        .as_mut()
                        .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
                    live.run_sequence_guarded(
                        "cached_mtp_prime_short",
                        &self.prime_sram()?,
                        self.has_compact_mme,
                        &refs,
                    )?;
                    cnt
                };
                self.step_profile.run_us += t_run.elapsed().as_secs_f64() * 1e6;
                self.step_profile.dag_count += ran_dags;
                self.lane_states[lane].mtp_pos = base_pos + prime_tokens.len() as u64;
            } else {
                let _ = self.run_mtp_batch(lane, rem_pos, rem_toks, rem_h, false)?;
            }
        }
        self.step_profile.mtp_us += t_mtp.elapsed().as_secs_f64() * 1e6;
        Ok(())
    }

    /// Primes `prime_tokens` into the MTP slots right before `end_pos` and drafts nothing. Their
    /// hidden rows are the ones the lane's checkpoint brought back.
    // TODO(rusty-bends-overhaul): writes exactly the slots `end_pos - prime_tokens.len() .. end_pos`,
    // each from the hidden row of its own position.
    fn prime_mtp_before(&mut self, lane: usize, prime_tokens: &[i32], end_pos: u64) -> Result<(), String> {
        if self.arena.mtp.is_none() || prime_tokens.is_empty() {
            return Ok(());
        }
        if lane >= self.arena.lanes {
            return Err(format!("mtp prime lane {lane} >= {}", self.arena.lanes));
        }
        let dim = self.spec.dim as usize;
        let st = &self.lane_states[lane];
        let held = st.pending_mtp_h.len() / dim;
        let range = pending_row_range(st.pending_mtp_h_base, held, end_pos, prime_tokens.len())
            .ok_or_else(|| {
                format!(
                    "mtp prime lane {lane}: {} rows before {end_pos} are not in the {held} rows from {}",
                    prime_tokens.len(),
                    st.pending_mtp_h_base
                )
            })?;
        let hidden = st.pending_mtp_h[range.start * dim..range.end * dim].to_vec();
        let first_pos = end_pos - prime_tokens.len() as u64;
        self.record_mtp_tokens(lane, prime_tokens);
        let done = if self.bypass_decode_cache {
            0
        } else {
            self.prime_mtp_host_batched(lane, first_pos, prime_tokens, &hidden)?
        };
        self.run_mtp_batch(lane, first_pos + done as u64, &prime_tokens[done..], &hidden[done * dim..], false)?;
        Ok(())
    }

    /// Records newly primed/committed tokens into both the grouped-head recent-tile tracker and
    /// the script-agnostic shortlist OOV gate so online prefill priming and decode priming produce
    /// identical tracker state regardless of batching boundaries.
    fn record_mtp_tokens(&mut self, lane: usize, tokens: &[i32]) {
        if tokens.is_empty() {
            return;
        }
        if !self.draft_group_tiles.is_empty() {
            self.lane_states[lane].recent_tiles.record(
                tokens,
                &self.draft_group_tiles,
                groups::GroupShape::DEFAULT,
            );
        }
        if let Some(gate) = &self.shortlist_gate {
            gate.record_tokens(&mut self.lane_states[lane].shortlist_tracker, tokens);
        }
    }

    /// Executes ONE single fused single-layer KV+indexer `PrimeOnly` DAG (`Embed + RMSNorm +
    /// direct_row_cat + mtp.linear + attention_norm + indexer prep + wk/wv + kv_write`) without
    /// caching it in `mtp_cache`. Used for one-off arbitrary prompt-tail lengths (`1..1,023`) and
    /// for uncached `run_mtp_batch` (`!compute_logits`).
    fn run_fused_prime_only_oneshot(
        &mut self,
        lane: usize,
        base_pos: u64,
        tok_ids: &[i32],
        h_in_bf16: Option<&[u16]>,
        ctrl: &MtpPrimeCtrlLayout,
    ) -> Result<(), String> {
        let max_ctx = u64::from(self.arena.lane_state.context_len);
        let payload = match h_in_bf16 {
            None => ctrl.pack_tokens_only(base_pos, max_ctx, self.spec.vocab_size, tok_ids)?,
            Some(h) => ctrl.pack_batch(base_pos, max_ctx, self.spec.vocab_size, tok_ids, h)?,
        };
        self.upload_bytes(ctrl.upload_slab, &payload)?;
        let mtp_geom = self
            .mtp_dsa_geom
            .ok_or("run_fused_prime_only_oneshot missing mtp_dsa_geom")?;
        let base = self.arena_base()?;
        let bound_lane = self.bound_lane(lane)?;
        let (to_stage, reuse) = probe_mtp_prime_only_dag(
            &self.spec,
            &self.arena,
            base,
            &bound_lane,
            mtp_geom,
            ctrl,
        )?;
        self.stage_pins(to_stage.iter().copied())?;
        let spec = self.spec.clone();
        let arena = self.arena.clone();
        if arena.formats.lbf16_drafter {
            use crate::engine::nemochonk::cards::decode_cache::{JoinedNodeGroup, PinnedLauncher, ProbeLauncher};
            let packed = arena.packed.as_ref().ok_or("missing LBF16 drafter")?;
            let build = |launcher: &dyn PinnedLauncher| {
                let (nodes, reuse) =
                    plan_mtp_prime_only_dag(launcher, &spec, &arena, base, &bound_lane, mtp_geom, ctrl, &mut |_| {
                        Ok(())
                    })?;
                packed.lower_panels(
                    launcher,
                    base,
                    JoinedNodeGroup {
                        nodes,
                        reuse,
                        block_count: 1,
                    },
                )
            };
            for (idx, g) in build(&ProbeLauncher::new()?)?.into_iter().enumerate() {
                self.run_prime_dag(&g.reuse, true, |binder, bank| {
                    let unit = build(&BankLauncher { binder, bank })?
                        .into_iter()
                        .nth(idx)
                        .ok_or("missing LBF16 prime unit")?;
                    if unit.reuse != g.reuse {
                        return Err("LBF16 prime reuse changed".into());
                    }
                    Ok(unit.nodes)
                })?;
            }
            return Ok(());
        }
        self.run_prime_dag(&reuse, true, |b, bank| {
            let launcher = BankLauncher { binder: b, bank };
            let (nodes, _) = plan_mtp_prime_only_dag(
                &launcher,
                &spec,
                &arena,
                base,
                &bound_lane,
                mtp_geom,
                ctrl,
                &mut |_| Ok(()),
            )?;
            Ok(nodes)
        })
    }

    /// Online zero-copy prefill MTP priming directly from normalized `s_h_all [rows, dim]` BF16
    /// already resident in HBM on rank `N - 1`.
    ///
    /// - Canonical full tiles (`rows == max_wide_sub_rows().min(max_fit)` with `cache_canonical == true`)
    ///   hit a single cached [`MtpProgramKind::PrimeFromHbm`] program (`ctx_bucket = 0`, valid
    ///   `0..1M`, ~3 command pages total, 4.2 KiB token-only H2D upload, 0 D2H, 0 H2D hidden copy).
    /// - Arbitrary one-off prompt tails (`1 <= rows < 1,024`) execute ONE single fused `PrimeOnly`
    ///   DAG directly from `s_h_all` without polluting `mtp_cache`.
    ///
    /// Preserves bit-exact MTP KV/indexer caches, `recent_tiles`, and `shortlist_tracker` state
    /// while eliminating both the `2.75+ GiB` host hidden-state round-trip and the 3.3–8.2 s
    /// first-step decode prime stall on 128K–326K prompts.
    // TODO(rusty-bends-overhaul): `s_h_all[0..n_prime]` and `work_base` are strictly disjoint,
    // `base_pos + n_prime <= max_ctx`, and `lane_states[lane].mtp_pos` advances in lockstep with
    // the scheduler's `active.mtp_primed_until`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prime_mtp_from_hbm(
        &mut self,
        lane: usize,
        base_pos: u64,
        prime_tokens: &[i32],
        s_h_all: Span,
        work_base: Span,
        cache_canonical: bool,
    ) -> Result<(), String> {
        let total_rows = u32::try_from(prime_tokens.len())
            .map_err(|_| "prime_mtp_from_hbm rows overflow")?;
        if total_rows == 0 {
            return Ok(());
        }
        let t_mtp = Instant::now();
        self.record_mtp_tokens(lane, prime_tokens);

        let (_, mp) = self
            .arena
            .mtp
            .clone()
            .ok_or("prime_mtp_from_hbm called on stage without MTP")?;
        let d = self.spec.dim as u32;
        let row_dim_bytes = u64::from(d) * 2;
        let max_ctx = u64::from(self.arena.lane_state.context_len);

        if mp.layers.len() == 1 {
            let mtp_geom = self
                .mtp_dsa_geom
                .ok_or("prime_mtp_from_hbm missing mtp_dsa_geom")?;
            let wproj_pad = mp.layers[0]
                .1
                .attn
                .indexer
                .as_ref()
                .ok_or("prime_mtp_from_hbm missing indexer weights plan")?
                .weights_proj_pad_rows;
            let drafter_fp8 = mp.proj_precision == DensePrecision::Fp8;
            let mut done = 0u32;
            while done < total_rows {
                // Reuse the admitted prime width even when experts see a larger prompt.
                let rem = (total_rows - done).min(PREFILL_MIXER_CHUNK_ROWS);
                let max_fit = mtp_prime_max_rows_for_scratch(
                    d,
                    mtp_geom,
                    wproj_pad,
                    work_base.bytes(),
                    rem,
                    false,
                    drafter_fp8,
                );
                if max_fit == 0 {
                    return Err(format!(
                        "prime_mtp_from_hbm work_base {} B too small even for 1 MTP prime row",
                        work_base.bytes()
                    ));
                }
                let rows = rem.min(max_fit);
                let cur_pos = base_pos + u64::from(done);
                let tok_slice = &prime_tokens[done as usize..(done + rows) as usize];
                let h_sub = s_h_all
                    .subspan(u64::from(done) * row_dim_bytes, u64::from(rows) * row_dim_bytes)
                    .map_err(|e| format!("prime_mtp_from_hbm s_h_all subspan: {e}"))?;

                // The last tile can have one fewer shifted token than real rows.
                // TODO(rusty-bends-overhaul): the padded key cannot read beyond the normalized physical tile.
                let tile = u32::try_from(s_h_all.bytes() / row_dim_bytes).map_err(|_| "MTP tile width overflow")?;
                let masked = cache_canonical
                    && self.prefill_options.mask_tail
                    && done == 0
                    && rows == total_rows
                    && tile <= PREFILL_MIXER_CHUNK_ROWS;
                let width = if masked { tile } else { rows };
                let use_cached = !self.bypass_decode_cache
                    && cache_canonical
                    && (width == self.max_wide_sub_rows().min(max_fit)
                        || (self.prefill_buckets
                            && done == 0
                            && is_canonical_wide_prefill_rows(width)));
                if use_cached {
                    let pk = MtpProgramKey {
                        lane,
                        ctx_bucket: 0,
                        kind: MtpProgramKind::PrimeFromHbm {
                            rows: width,
                            masked,
                            h_in_addr: h_sub.address(),
                            work_base_addr: work_base.address(),
                        },
                    };
                    self.ensure_mtp_program(pk, &[], true)?;
                    let (upload_slab, payload) = {
                        let pp = self
                            .mtp_cache
                            .get_hit(&pk)
                            .ok_or("cached MTP PrimeFromHbm vanished")?;
                        let pctrl = pp.ctrl.prime_only()?;
                        (
                            pctrl.upload_slab,
                            pctrl.pack_tokens_only(cur_pos, max_ctx, self.spec.vocab_size, tok_slice)?,
                        )
                    };
                    self.upload_bytes(upload_slab, &payload)?;
                    let t_run = Instant::now();
                    let ran_dags: u32 = {
                        let pp = self
                            .mtp_cache
                            .get_ref(&pk)
                            .ok_or("cached MTP PrimeFromHbm vanished")?;
                        let refs: Vec<&PreparedDag> = pp.dags.iter().collect();
                        let cnt = refs.len() as u32;
                        let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
                        let live = guard
                            .as_mut()
                            .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
                        live.run_sequence_guarded(
                            "cached_mtp_prime_hbm",
                            &self.prime_sram()?,
                            self.has_compact_mme,
                            &refs,
                        )?;
                        cnt
                    };
                    self.step_profile.run_us += t_run.elapsed().as_secs_f64() * 1e6;
                    self.step_profile.dag_count += ran_dags;
                } else {
                    let ctrl = MtpPrimeCtrlLayout::allocate_from_spans(d, rows, h_sub, work_base)?;
                    self.run_fused_prime_only_oneshot(lane, cur_pos, tok_slice, None, &ctrl)?;
                }
                done += rows;
            }
            self.lane_states[lane].mtp_pos = base_pos + u64::from(total_rows);
        } else {
            // Multi-layer MTP fallback: download only the `total_rows` prefix and reuse `run_mtp_batch`.
            let h_sub = s_h_all
                .subspan(0, u64::from(total_rows) * row_dim_bytes)
                .map_err(|e| format!("prime_mtp_from_hbm fallback subspan: {e}"))?;
            let h_bf16 = self.download_bf16(h_sub)?;
            let _ = self.run_mtp_batch(lane, base_pos, prime_tokens, &h_bf16, false)?;
        }

        self.step_profile.mtp_us += t_mtp.elapsed().as_secs_f64() * 1e6;
        Ok(())
    }

    /// Cached power-of-two wide host-uploaded MTP priming (`MtpProgramKind::PrimeBatch`) used by
    /// `draft_with_mtp_inner` whenever `prime_tokens.len() > MTP_CACHE_MAX_DEPTH` (e.g. after a
    /// PromptLookup burst or a 1-card Nano last-tile tail). Returns the number of leading tokens
    /// consumed; the remaining `0..=3` tokens chain seamlessly with `Prime(1..=3) + DraftChain`.
    fn prime_mtp_host_batched(
        &mut self,
        lane: usize,
        base_pos: u64,
        prime_tokens: &[i32],
        prime_h_bf16: &[u16],
    ) -> Result<usize, String> {
        let Some((_, mp)) = self.arena.mtp.as_ref() else {
            return Ok(0);
        };
        if mp.layers.len() != 1 {
            return Ok(0);
        }
        let Some(mtp_geom) = self.mtp_dsa_geom else {
            return Ok(0);
        };
        let Some(idx_p) = mp.layers[0].1.attn.indexer.as_ref() else {
            return Ok(0);
        };
        let wproj_pad = idx_p.weights_proj_pad_rows;
        let d = self.spec.dim as u32;
        let dim = d as usize;
        let avail_scratch = self.arena.scratch.bytes;
        let max_ctx = u64::from(self.arena.lane_state.context_len);

        let drafter_fp8 = mp.proj_precision == DensePrecision::Fp8;
        let mut done = 0usize;
        while prime_tokens.len() - done > MTP_CACHE_MAX_DEPTH as usize {
            let rem = (prime_tokens.len() - done) as u32;
            let Some(&width) = MTP_PRIME_BATCH_WIDTHS.iter().find(|&&w| {
                w <= rem
                    && mtp_prime_only_bytes_needed(d, mtp_geom, wproj_pad, w, true, drafter_fp8)
                        .is_some_and(|need| need <= avail_scratch)
            }) else {
                break;
            };
            let w_usize = width as usize;
            let cur_pos = base_pos + done as u64;
            let tok_slice = &prime_tokens[done..done + w_usize];
            let h_slice = &prime_h_bf16[done * dim..(done + w_usize) * dim];

            let pk = MtpProgramKey {
                lane,
                ctx_bucket: 0,
                kind: MtpProgramKind::PrimeBatch { rows: width },
            };
            self.ensure_mtp_program(pk, &[], true)?;
            let (upload_slab, payload) = {
                let pp = self
                    .mtp_cache
                    .get_hit(&pk)
                    .ok_or("cached MTP PrimeBatch vanished")?;
                let pctrl = pp.ctrl.prime_only()?;
                (
                    pctrl.upload_slab,
                    pctrl.pack_batch(cur_pos, max_ctx, self.spec.vocab_size, tok_slice, h_slice)?,
                )
            };
            self.upload_bytes(upload_slab, &payload)?;
            let t_run = Instant::now();
            let ran_dags: u32 = {
                let pp = self
                    .mtp_cache
                    .get_ref(&pk)
                    .ok_or("cached MTP PrimeBatch vanished")?;
                let refs: Vec<&PreparedDag> = pp.dags.iter().collect();
                let cnt = refs.len() as u32;
                let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
                let live = guard
                    .as_mut()
                    .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
                live.run_sequence_guarded(
                    "cached_mtp_prime_batch",
                    &self.prime_sram()?,
                    self.has_compact_mme,
                    &refs,
                )?;
                cnt
            };
            self.step_profile.run_us += t_run.elapsed().as_secs_f64() * 1e6;
            self.step_profile.dag_count += ran_dags;
            done += w_usize;
        }
        if done > 0 {
            self.lane_states[lane].mtp_pos = base_pos + done as u64;
        }
        Ok(done)
    }

    /// Primes the front of `prime_tokens` until at most [`MTP_CACHE_MAX_DEPTH`] are left, which one
    /// cached `Prime` program takes. Returns how many tokens are in.
    // TODO(rusty-bends-overhaul): the result r has r <= len and len - r <= MTP_CACHE_MAX_DEPTH, and
    // exactly the slots `base_pos .. base_pos + r` were written.
    fn prime_mtp_to_short_rest(
        &mut self,
        lane: usize,
        base_pos: u64,
        prime_tokens: &[i32],
        prime_h_bf16: &[u16],
    ) -> Result<usize, String> {
        if prime_tokens.len() <= MTP_CACHE_MAX_DEPTH as usize {
            return Ok(0);
        }
        let done = self.prime_mtp_host_batched(lane, base_pos, prime_tokens, prime_h_bf16)?;
        if prime_tokens.len() - done <= MTP_CACHE_MAX_DEPTH as usize {
            return Ok(done);
        }
        let rest_h = &prime_h_bf16[done * self.spec.dim as usize..];
        self.run_mtp_batch(lane, base_pos + done as u64, &prime_tokens[done..], rest_h, false)?;
        Ok(prime_tokens.len())
    }

    /// KV + indexer cache prime-only path for the final MTP layer when `!compute_logits`:
    /// populates `idx_k_cache`/`idx_k_scale` and `k_cache`/`v_cache`/`kv_scale` in ONE DAG,
    /// skipping `lower_indexer_scan`, `wq`, sparse attention, `wo`, and 512-expert MoE (100%
    /// bit-exact on MTP KV/indexer caches across all prompt lengths `1..1M`).
    #[allow(clippy::too_many_arguments)]
    fn run_mtp_kv_prime_only(
        &mut self,
        prime_only: bool,
        geom: DsaGeometry,
        sp: &SparseMqaWeightsPlan,
        mixer_base_offset: u64,
        cache: DsaLayerCache,
        cur_pos: u64,
        sub_rows: u32,
        h_in: Span,
        work_base: Span,
    ) -> Result<(), String> {
        let base = self.arena_base()?;
        let sw = sp.bind(
            base.subspan(mixer_base_offset, sp.total_bytes)
                .map_err(|e| e.to_string())?,
        )?;
        let idx_p = sp
            .indexer
            .as_ref()
            .ok_or("MTP KV-only prime missing IndexerWeightsPlan")?;
        let idx_w = sw
            .indexer
            .ok_or("MTP KV-only prime missing IndexerWeightSpans")?;
        let idx_k_cache = cache
            .idx_k_cache
            .ok_or("MTP KV-only prime missing idx_k_cache")?;

        let d = geom.dim;
        let h_idx = geom.idx_heads;
        let mut sc = ScratchBump::new(work_base);
        let s_cur = sc.alloc(4)?;
        self.upload_i32s(s_cur, &[cur_pos as i32])?;

        let s_qin = sc.take(d, sub_rows, 2)?;
        let s_iq_raw = sc.take(h_idx * DSA_IDX_HEAD_DIM, sub_rows, 2)?;
        let s_ik_raw = sc.take(DSA_IDX_HEAD_DIM, sub_rows, 2)?;
        let s_iw_raw = sc.take(idx_p.weights_proj_pad_rows, sub_rows, 2)?;
        let q_el = if geom.is_fp8_indexer() { 1u64 } else { 2u64 };
        let s_iq = sc.take(DSA_IDX_HEAD_DIM, h_idx * sub_rows, q_el)?;
        let s_weff = sc.take(64, sub_rows, 4)?;
        let s_ki = sc.take(DSA_HEAD_DIM, sub_rows, 2)?;
        let s_vi = sc.take(DSA_HEAD_DIM, sub_rows, 2)?;
        let fp8_kv = match sp.proj_precision {
            DensePrecision::Bf16 => None,
            DensePrecision::Fp8 => Some((
                sc.take(d, sub_rows, 1)?,
                sc.take(64, sub_rows, 4)?,
                sc.take(DSA_HEAD_DIM, sub_rows, 2)?,
                sc.take(DSA_HEAD_DIM, sub_rows, 2)?,
            )),
        };

        let ln_step = lower_layernorm(
            geom,
            sub_rows,
            h_in,
            idx_w.q_input_norm_w,
            idx_w.q_input_norm_b,
            s_qin,
        )
        .map_err(|e| e.to_string())?;
        let idx_prep_step = lower_idx_prep(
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
        .map_err(|e| e.to_string())?;
        let kv_step = lower_kv_write(
            geom,
            sub_rows,
            cache.max_len,
            0,
            s_ki,
            s_vi,
            s_cur,
            cache.k_cache,
            cache.v_cache,
            cache.kv_scale,
        )
        .map_err(|e| e.to_string())?;

        let dsa_steps = [ln_step, idx_prep_step, kv_step];
        self.ensure_dsa_steps_staged(&dsa_steps)?;

        let mut reuse = vec![idx_k_cache, cache.k_cache, cache.v_cache];
        if let Some(iks) = cache.idx_k_scale {
            reuse.push(iks);
        }
        if let Some(kvs) = cache.kv_scale {
            reuse.push(kvs);
        }
        self.run_prime_dag(&reuse, prime_only, |b, bank| {
            let mut nodes = Vec::new();
            let push_step = |nodes: &mut Vec<Node>, step: &DsaStep, after: Vec<usize>| -> Result<usize, String> {
                let op = match step {
                    DsaStep::Product(op) => op.clone(),
                    DsaStep::Kernel(pk, tensors, scalars) => {
                        Operation::Tpc(bank.launch_pinned(b, pk, tensors, scalars)?)
                    }
                };
                let idx = nodes.len();
                nodes.push(Node { op, after });
                Ok(idx)
            };
            let n_ln = push_step(&mut nodes, &dsa_steps[0], vec![])?;
            let mut idx_tails = Vec::new();
            idx_tails.extend(emit_bf16_nk_rows(sub_rows, d, h_idx * DSA_IDX_HEAD_DIM, [s_qin, idx_w.wq_b, s_iq_raw], &[n_ln], &mut nodes)?);
            idx_tails.extend(emit_bf16_nk_rows(sub_rows, d, DSA_IDX_HEAD_DIM, [h_in, idx_w.wk, s_ik_raw], &[], &mut nodes)?);
            idx_tails.extend(emit_bf16_nk_rows(sub_rows, d, idx_p.weights_proj_pad_rows, [h_in, idx_w.weights_proj_pad, s_iw_raw], &[], &mut nodes)?);
            let _ = push_step(&mut nodes, &dsa_steps[1], idx_tails)?;

            let mut kv_tails = Vec::new();
            match sp.proj_precision {
                DensePrecision::Bf16 => {
                    kv_tails.extend(emit_bf16_nk_rows(sub_rows, d, DSA_HEAD_DIM, [h_in, sw.wk, s_ki], &[], &mut nodes)?);
                    kv_tails.extend(emit_bf16_nk_rows(sub_rows, d, DSA_HEAD_DIM, [h_in, sw.wv, s_vi], &[], &mut nodes)?);
                }
                DensePrecision::Fp8 => {
                    let launcher = BankLauncher { binder: b, bank };
                    let (s_h_fp8, s_h_sx, s_k_raw, s_v_raw) =
                        fp8_kv.ok_or("FP8 MTP KV prime missing scratch")?;
                    let n_q = crate::engine::nemochonk::cards::fp8_linear::emit_quant_bf16_row(
                        &launcher, sub_rows, d, h_in, s_h_fp8, s_h_sx, &[], &mut nodes,
                    )?;
                    kv_tails.push(
                        crate::engine::nemochonk::cards::fp8_linear::emit_fp8_linear_from_quant(
                            &launcher,
                            sub_rows,
                            d,
                            DSA_HEAD_DIM,
                            s_h_fp8,
                            s_h_sx,
                            sw.wk,
                            sw.wk_scale.ok_or("FP8 MTP KV prime missing wk_scale")?,
                            s_k_raw,
                            s_ki,
                            &[n_q],
                            &mut nodes,
                        )?,
                    );
                    kv_tails.push(
                        crate::engine::nemochonk::cards::fp8_linear::emit_fp8_linear_from_quant(
                            &launcher,
                            sub_rows,
                            d,
                            DSA_HEAD_DIM,
                            s_h_fp8,
                            s_h_sx,
                            sw.wv,
                            sw.wv_scale.ok_or("FP8 MTP KV prime missing wv_scale")?,
                            s_v_raw,
                            s_vi,
                            &[n_q],
                            &mut nodes,
                        )?,
                    );
                }
            }
            let _ = push_step(&mut nodes, &dsa_steps[2], kv_tails)?;
            Ok(nodes)
        })
    }

    /// Runs one batch of `rows` positions through the built-in single-stream MTP block on rank
    /// `N - 1`, advancing `lane_states[lane].mtp_pos` by `rows` and returning `(out_h_bf16,
    /// argmax_tokens, logits_f32)` (logits computed only when `compute_logits` is true).
    pub fn run_mtp_batch(
        &mut self,
        lane: usize,
        mtp_pos: u64,
        tok_ids: &[i32],
        h_in_bf16: &[u16],
        compute_logits: bool,
    ) -> Result<(Vec<u16>, Vec<i32>, Vec<f32>), String> {
        let total_rows = u32::try_from(tok_ids.len()).map_err(|_| "MTP rows overflow")?;
        if total_rows == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        let (msl, mp) = self
            .arena
            .mtp
            .clone()
            .ok_or("run_mtp_batch called on stage without MTP")?;
        let mtp_geom = self
            .mtp_dsa_geom
            .ok_or("run_mtp_batch missing mtp_dsa_geom")?;
        let emb_sl = self
            .arena
            .tok_embeddings
            .ok_or("run_mtp_batch requires local tok_embeddings on last stage")?;
        let base = self.arena_base()?;
        let emb_span = emb_sl.bind(base)?;
        let mw: MtpWeightSpans = mp.bind(msl.bind(base)?)?;
        let bound_lane = self.bound_lane(lane)?;

        let d = self.spec.dim as u32;
        let vocab = self.spec.vocab_size as u32;
        let norm_eps = self.spec.norm_eps as f32;
        if h_in_bf16.len() != (total_rows as usize) * (d as usize) {
            return Err(format!(
                "MTP h_in len {} != {} * {}",
                h_in_bf16.len(),
                total_rows,
                d
            ));
        }

        let scratch_base = self.arena.scratch.bind(base)?;

        // Fast single-DAG fused path for uncached single-layer KV+indexer priming (`!compute_logits`):
        // collapses 3 separate DAGs per 64-token chunk into ONE fused `PrimeOnly` DAG per chunk (up
        // to 256 rows fitting `scratch_base`) with contiguous `[toks | cur | h_in]` upload.
        if !compute_logits && mp.layers.len() == 1 {
            let wproj_pad = mp.layers[0]
                .1
                .attn
                .indexer
                .as_ref()
                .ok_or("run_mtp_batch missing indexer weights plan")?
                .weights_proj_pad_rows;
            let drafter_fp8 = mp.proj_precision == DensePrecision::Fp8;
            let mut done = 0u32;
            while done < total_rows {
                let rem = total_rows - done;
                let max_fit = mtp_prime_max_rows_for_scratch(
                    d,
                    mtp_geom,
                    wproj_pad,
                    scratch_base.bytes(),
                    rem.min(256),
                    true,
                    drafter_fp8,
                );
                if max_fit == 0 {
                    return Err(format!(
                        "run_mtp_batch scratch {} B too small for 1 PrimeOnly row",
                        scratch_base.bytes()
                    ));
                }
                let rows = rem.min(max_fit);
                let cur_mtp_pos = mtp_pos + u64::from(done);
                let tok_slice = &tok_ids[done as usize..(done + rows) as usize];
                let h_slice = &h_in_bf16
                    [(done as usize) * (d as usize)..((done + rows) as usize) * (d as usize)];
                let ctrl = MtpPrimeCtrlLayout::allocate_batch(scratch_base, d, rows)?;
                self.run_fused_prime_only_oneshot(lane, cur_mtp_pos, tok_slice, Some(h_slice), &ctrl)?;
                done += rows;
            }
            self.lane_states[lane].mtp_pos = mtp_pos + u64::from(total_rows);
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }

        if self.arena.formats.lbf16_drafter {
            return Err("LBF16 drafter requires a cached draft chain of depth 1..3".into());
        }
        let mut all_out_h = Vec::with_capacity((total_rows as usize) * (d as usize));
        let mut all_argmax = Vec::new();
        let mut all_logits = Vec::new();
        let mut done = 0u32;

        // TODO(rusty-bends-overhaul): repeated binding is confined to the three pure single-layer prime builders.
        let prime_only = !compute_logits && mp.layers.len() == 1;
        let max_sub = if self.mtp_v2_plans.is_empty() { MTP_MAX_SUB_ROWS } else { 16 };
        while done < total_rows {
            let rows = (total_rows - done).min(max_sub);
            let cur_mtp_pos = mtp_pos + u64::from(done);
            let tok_slice = &tok_ids[done as usize..(done + rows) as usize];
            let h_slice = &h_in_bf16[(done as usize) * (d as usize)..((done + rows) as usize) * (d as usize)];

            let mut sc = ScratchBump::new(scratch_base);
            let s_toks = sc.alloc(u64::from(rows) * 4)?;
            let s_emb = sc.take(d, rows, 2)?;
            let s_h_in = sc.take(d, rows, 2)?;
            let s_e_n = sc.take(d, rows, 2)?;
            let s_h_n = sc.take(d, rows, 2)?;
            let s_cat = sc.take(2 * d, rows, 2)?;
            let s_r0 = sc.take(d, rows, 2)?;
            let s_h_attn = sc.take(d, rows, 2)?;
            let s_attn_out = sc.take(d, rows, 2)?;
            let s_r1 = sc.take(d, rows, 2)?;
            let s_r2 = sc.take(d, rows, 2)?;
            let s_out_h = sc.take(d, rows, 2)?;
            let s_opos = sc.take(mtp_geom.topk, rows, 4)?;
            let fp8_lin = match mp.proj_precision {
                DensePrecision::Bf16 => None,
                DensePrecision::Fp8 => Some((
                    sc.take(2 * d, rows, 1)?,
                    sc.take(64, rows, 4)?,
                    sc.take(d, rows, 2)?,
                )),
            };
            let layer_work = sc.remaining_span()?;

            self.upload_i32s(s_toks, tok_slice)?;
            let mut h_bytes = vec![0u8; h_slice.len() * 2];
            for (dst, &v) in h_bytes.chunks_exact_mut(2).zip(h_slice) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
            self.upload_bytes(s_h_in, &h_bytes)?;

            // 1. Fused Embed(toks) + RMSNorm(e) + RMSNorm(h) + direct_row_cat (0 eDMAs!) + mtp.linear -> s_r0.
            let p_cat = pinned_row_cat(d, rows)?;
            self.stage_pins(std::iter::once((p_cat.file, p_cat.spec)))?;
            self.run_prime_dag(&[], prime_only, |b, bank| {
                let launcher = BankLauncher { binder: b, bank };
                let mut nodes = Vec::new();
                let l_emb = launcher.launch(
                    K::Embed,
                    &[(emb_span, &[d, vocab]), (s_toks, &[rows]), (s_emb, &[d, rows])],
                    &[],
                    space_1d(rows)?,
                )?;
                let n_emb = nodes.len();
                nodes.push(Node { op: Operation::Tpc(l_emb), after: vec![] });

                let l_en = launcher.launch(
                    K::GaRmsNorm,
                    &[(s_emb, &[d, rows]), (mw.norm_e, &[d]), (s_e_n, &[d, rows])],
                    &[norm_eps.to_bits()],
                    space_1d(rows)?,
                )?;
                let n_en = nodes.len();
                nodes.push(Node { op: Operation::Tpc(l_en), after: vec![n_emb] });

                let l_hn = launcher.launch(
                    K::GaRmsNorm,
                    &[(s_h_in, &[d, rows]), (mw.norm_h, &[d]), (s_h_n, &[d, rows])],
                    &[norm_eps.to_bits()],
                    space_1d(rows)?,
                )?;
                let n_hn = nodes.len();
                nodes.push(Node { op: Operation::Tpc(l_hn), after: vec![] });

                let t_cat = [
                    Tensor::dense(s_e_n, &[d, rows]).map_err(|e| e.to_string())?,
                    Tensor::dense(s_h_n, &[d, rows]).map_err(|e| e.to_string())?,
                    Tensor::dense(s_cat, &[2 * d, rows]).map_err(|e| e.to_string())?,
                ];
                let l_cat = bank.launch_pinned(b, &p_cat, &t_cat, &[])?;
                let n_cat = nodes.len();
                nodes.push(Node { op: Operation::Tpc(l_cat), after: vec![n_en, n_hn] });

                match mp.proj_precision {
                    DensePrecision::Bf16 => {
                        let _ = emit_bf16_nk_rows(rows, 2 * d, d, [s_cat, mw.linear, s_r0], &[n_cat], &mut nodes)?;
                    }
                    DensePrecision::Fp8 => {
                        let (l_fp8, l_sx, l_raw) =
                            fp8_lin.ok_or("FP8 MTP batch missing linear scratch")?;
                        let _ = crate::engine::nemochonk::cards::fp8_linear::emit_fp8_linear_bf16(
                            &launcher,
                            rows,
                            2 * d,
                            d,
                            s_cat,
                            mw.linear,
                            mw.linear_scale.ok_or("FP8 MTP batch missing linear_scale")?,
                            l_fp8,
                            l_sx,
                            l_raw,
                            s_r0,
                            &[n_cat],
                            &mut nodes,
                        )?;
                    }
                }
                Ok(nodes)
            })?;

            // 2. Each MTP layer (`attention_norm` -> Sparse MQA -> `r1 = r0 + attn_out` -> `emit_mtp_moe` -> `r2`).
            let mut cur_x = s_r0;
            for (li, (l_slice, l_plan)) in mp.layers.iter().enumerate() {
                let lw = &mw.layers[li];
                let mtp_cache = bound_lane.mtp[li].cache;
                let attn_off = msl.offset + l_slice.offset + l_plan.attn_slice.offset;
                let moe_cfg = self.mtp_moe_cfgs[li].clone();
                let moe_w = lw.moe;

                // Attention RMSNorm.
                self.run_prime_dag(&[], prime_only, |b, bank| {
                    let launcher = BankLauncher { binder: b, bank };
                    let mut nodes = Vec::new();
                    let l_an = launcher.launch(
                        K::GaRmsNorm,
                        &[(cur_x, &[d, rows]), (lw.attn.mixer_norm_w, &[d]), (s_h_attn, &[d, rows])],
                        &[norm_eps.to_bits()],
                        space_1d(rows)?,
                    )?;
                    nodes.push(Node { op: Operation::Tpc(l_an), after: vec![] });
                    Ok(nodes)
                })?;

                // Finding 8: when priming KV cache (`!compute_logits`) on the final MTP layer,
                // only `idx_k_cache`/`k_cache`/`v_cache` are needed — skip indexer scan, wq,
                // sparse attention, wo, Bf16Add, and 512-expert MoE completely (100% bit-exact!).
                if !compute_logits && li + 1 == mp.layers.len() {
                    self.run_mtp_kv_prime_only(
                        prime_only,
                        mtp_geom,
                        &l_plan.attn,
                        attn_off,
                        mtp_cache,
                        cur_mtp_pos,
                        rows,
                        s_h_attn,
                        layer_work,
                    )?;
                    break;
                }

                // Sparse MQA core -> s_attn_out.
                self.run_sparse_mqa_core(
                    None,
                    mtp_geom,
                    &l_plan.attn,
                    attn_off,
                    mtp_cache,
                    cur_mtp_pos,
                    rows,
                    s_h_attn,
                    s_attn_out,
                    s_opos,
                    false,
                    layer_work,
                )?;

                // Residual add `s_r1 = cur_x + s_attn_out`, then single-stream MTP MoE -> `s_r2`.
                if !self.mtp_v2_plans.is_empty() {
                    let v2_plan = self
                        .mtp_v2_plans
                        .get(li)
                        .ok_or_else(|| format!("MTP V2 plan missing for layer {li}"))?
                        .clone();
                    let moe_span = base
                        .subspan(
                            msl.offset + l_slice.offset + l_plan.moe_slice.offset,
                            l_plan.moe_slice.bytes,
                        )
                        .map_err(|e| format!("MTP V2 moe_span layer {li}: {e}"))?;
                    let (v2_mw, v2_sp) = v2_plan.bind(moe_span)?;
                    let sram_opt = self.sram_arena().ok();
                    let need = WideMtpSchedule::v2_inline_scratch_bytes(
                        &moe_cfg,
                        rows,
                        sram_opt,
                        v2_sp.d_exp_live,
                    )?;
                    let mut m_sc = ScratchBump::new(layer_work);
                    let s_moe_scratch = m_sc.alloc(need)?;
                    let banks = WideMtpSchedule::v2_inline_bank_spans(
                        &moe_cfg,
                        rows,
                        sram_opt,
                        s_moe_scratch,
                        v2_sp.d_exp_live,
                    )?;
                    self.run_compute_dag(&banks, |b, bank| {
                        let launcher = BankLauncher { binder: b, bank };
                        let mut nodes = Vec::new();
                        let flat_n = d
                            .checked_mul(rows)
                            .ok_or("MTP Bf16Add flat size overflow")?;
                        let l_add = launcher.launch(
                            K::Bf16Add,
                            &[
                                (cur_x, &[flat_n]),
                                (s_attn_out, &[flat_n]),
                                (s_r1, &[flat_n]),
                            ],
                            &[],
                            space_1d(flat_n / 128)?,
                        )?;
                        let n_add = nodes.len();
                        nodes.push(Node { op: Operation::Tpc(l_add), after: vec![] });
                        let mut inline_reuse = Vec::new();
                        let _ = WideMtpSchedule::emit_v2_fp8_inline(
                            &launcher,
                            &moe_cfg,
                            &v2_mw,
                            &v2_sp,
                            sram_opt,
                            s_moe_scratch,
                            rows,
                            cur_x,
                            s_r1,
                            s_r2,
                            &[],
                            &[n_add],
                            &mut nodes,
                            &mut inline_reuse,
                        )?;
                        Ok(nodes)
                    })?;
                } else if self.routes.is_some() && rows <= 16 {
                    self.run_compute_dag(&[], |b, bank| {
                        let launcher = BankLauncher { binder: b, bank };
                        let flat_n = d
                            .checked_mul(rows)
                            .ok_or("MTP Bf16Add flat size overflow")?;
                        let l_add = launcher.launch(
                            K::Bf16Add,
                            &[
                                (cur_x, &[flat_n]),
                                (s_attn_out, &[flat_n]),
                                (s_r1, &[flat_n]),
                            ],
                            &[],
                            space_1d(flat_n / 128)?,
                        )?;
                        Ok(vec![Node { op: Operation::Tpc(l_add), after: vec![] }])
                    })?;
                    let scales_normal = self
                        .mtp_scales_normal
                        .get(li)
                        .copied()
                        .unwrap_or([false, false]);
                    self.ensure_room_to_compile("mtp_wide", false)?;
                    let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
                    let live = guard
                        .as_mut()
                        .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
                    let r = self
                        .routes
                        .as_mut()
                        .ok_or_else(|| "WideMtpSchedule requires Routes".to_string())?;
                    let t_p0 = Instant::now();
                    let sched = WideMtpSchedule::new(
                        &moe_cfg,
                        layer_work,
                        r,
                        rows,
                        WideMoeOptions {
                            storage: BankStorage::HbmDoubleBuffer,
                            scales_normal,
                        },
                    )?;
                    let bank_ref = &self.bank;
                    let mut dags = Vec::with_capacity(sched.program_count());
                    for pi in 0..sched.program_count() {
                        let dag = live
                            .session
                            .prepare_tiled_mixed_pipeline(|b| {
                                let launcher = BankLauncher { binder: b, bank: bank_ref };
                                sched
                                    .emit_program(pi, &launcher, &moe_cfg, &moe_w, cur_x, s_r1, s_r2)
                                    .map_err(|e| -> Box<dyn std::error::Error> { e.into() })
                            })
                            .map_err(|e| {
                                for prev in dags.drain(..) {
                                    let _ = live.session.release(prev);
                                }
                                format!("uncached WideMtp layer {li} T={rows} p={pi}: {e}")
                            })?;
                        if let Err(e) = live.session.verify_program(&dag) {
                            let _ = live.session.release(dag);
                            for prev in dags.drain(..) {
                                let _ = live.session.release(prev);
                            }
                            return Err(format!("verify uncached WideMtp layer {li} T={rows} p={pi}: {e}"));
                        }
                        dags.push(dag);
                    }
                    let t_p1 = Instant::now();
                    let refs: Vec<&PreparedDag> = dags.iter().collect();
                    let run_res = live
                        .session
                        .run_sequence_streamed(&refs)
                        .map_err(|e| format!("run uncached WideMtp layer {li} T={rows}: {e}"));
                    let t_p2 = Instant::now();
                    let mut rel_res = Ok(());
                    for dag in dags {
                        if let Err(e) = live.session.release(dag) {
                            if rel_res.is_ok() {
                                rel_res = Err(format!("release uncached WideMtp: {e}"));
                            }
                        }
                    }
                    let t_p3 = Instant::now();
                    self.step_profile.prepare_us += (t_p1 - t_p0).as_secs_f64() * 1e6;
                    self.step_profile.run_us += (t_p2 - t_p1).as_secs_f64() * 1e6;
                    self.step_profile.release_us += (t_p3 - t_p2).as_secs_f64() * 1e6;
                    self.step_profile.dag_count += sched.program_count() as u32;
                    run_res?;
                    rel_res?;
                } else {
                    let moe_sc = MtpMoeScratchLayout::plan(&moe_cfg, rows)?;
                    let mut m_sc = ScratchBump::new(layer_work);
                    let s_moe_scratch = m_sc.alloc(moe_sc.total_bytes)?;
                    self.run_compute_dag(&[], |b, bank| {
                        let launcher = BankLauncher { binder: b, bank };
                        let mut nodes = Vec::new();
                        let flat_n = d
                            .checked_mul(rows)
                            .ok_or("MTP Bf16Add flat size overflow")?;
                        let l_add = launcher.launch(
                            K::Bf16Add,
                            &[
                                (cur_x, &[flat_n]),
                                (s_attn_out, &[flat_n]),
                                (s_r1, &[flat_n]),
                            ],
                            &[],
                            space_1d(flat_n / 128)?,
                        )?;
                        let n_add = nodes.len();
                        nodes.push(Node { op: Operation::Tpc(l_add), after: vec![] });
                        let _ = emit_mtp_moe(
                            &launcher,
                            &moe_cfg,
                            &moe_w,
                            cur_x,
                            s_r1,
                            s_r2,
                            s_moe_scratch,
                            rows,
                            &[],
                            &[n_add],
                            &mut nodes,
                        )?;
                        Ok(nodes)
                    })?;
                }
                cur_x = s_r2;
            }

            // 3. Final MTP RMSNorm + LM head (only needed when `compute_logits` is true).
            if compute_logits {
                self.run_compute_dag(&[], |b, bank| {
                    let launcher = BankLauncher { binder: b, bank };
                    let mut nodes = Vec::new();
                    let l_n = launcher.launch(
                        K::GaRmsNorm,
                        &[(cur_x, &[d, rows]), (mw.norm, &[d]), (s_out_h, &[d, rows])],
                        &[norm_eps.to_bits()],
                        space_1d(rows)?,
                    )?;
                    nodes.push(Node { op: Operation::Tpc(l_n), after: vec![] });
                    Ok(nodes)
                })?;

                let out_h_raw = self.download_bytes(s_out_h)?;
                all_out_h.extend(
                    out_h_raw
                        .chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]])),
                );

                let (am, lg) = self.run_plain_lm_head(s_out_h, rows, layer_work)?;
                all_argmax.extend(am);
                all_logits.extend(lg);
            }
            done += rows;
        }

        self.lane_states[lane].mtp_pos = mtp_pos + u64::from(total_rows);
        Ok((all_out_h, all_argmax, all_logits))
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn draft_with_mtp(
        &mut self,
        lane: usize,
        prime_tokens: &[i32],
        anchor_pos: u64,
        anchor_token: i32,
        depth: usize,
        eos_tokens: &[i32],
        sample: Option<DraftSampleSpec>,
    ) -> Result<Vec<i32>, String> {
        if depth == 0 {
            return self.prime_mtp_before(lane, prime_tokens, anchor_pos).map(|()| Vec::new());
        }
        let mut pinned_mtp: Vec<MtpProgramKey> = Vec::new();
        let res = self.draft_with_mtp_inner(
            lane,
            prime_tokens,
            anchor_pos,
            anchor_token,
            depth,
            eos_tokens,
            sample,
            &mut pinned_mtp,
        );
        for k in pinned_mtp {
            self.mtp_cache.unpin(k);
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_with_mtp_inner(
        &mut self,
        lane: usize,
        prime_tokens: &[i32],
        anchor_pos: u64,
        anchor_token: i32,
        depth: usize,
        eos_tokens: &[i32],
        sample: Option<DraftSampleSpec>,
        pinned_mtp: &mut Vec<MtpProgramKey>,
    ) -> Result<Vec<i32>, String> {
        if self.arena.mtp.is_none() || depth == 0 || anchor_pos == 0 {
            return Ok(Vec::new());
        }
        if lane >= self.arena.lanes {
            return Err(format!("mtp_draft lane {lane} >= {}", self.arena.lanes));
        }
        let dim = self.spec.dim as usize;
        if self.profile_enabled {
            self.reset_step_profile();
        }
        let t_mtp = Instant::now();

        // 1. Validate `(prime_tokens, pending_mtp_h)` window and extract only the 1-row `anchor_h`
        //    (avoiding cloning large `pending_mtp_h` slices; `pending_mtp_h` is moved out in O(1)
        //    during priming and restored unconditionally before propagating any error).
        let (base_pos, prime_start, anchor_idx, anchor_h) = {
            let st = &self.lane_states[lane];
            let base = st.pending_mtp_h_base;
            let anchor_h_pos = anchor_pos - 1;
            let n_prime = prime_tokens.len();
            if anchor_h_pos < base {
                return Err(format!(
                    "mtp_draft lane {lane} anchor_h_pos {anchor_h_pos} < pending_mtp_h_base {base}"
                ));
            }
            let anchor_idx = (anchor_h_pos - base) as usize;
            let avail_rows = st.pending_mtp_h.len() / dim;
            if anchor_idx >= avail_rows {
                return Err(format!(
                    "mtp_draft lane {lane} missing cached h for pos {anchor_h_pos} (base={base}, avail={avail_rows})"
                ));
            }
            if n_prime > anchor_idx {
                return Err(format!(
                    "mtp_draft lane {lane} prime_tokens len {n_prime} > anchor_idx {anchor_idx}"
                ));
            }
            let prime_start = anchor_idx - n_prime;
            let anchor_h = st.pending_mtp_h[anchor_idx * dim..(anchor_idx + 1) * dim].to_vec();
            (base + prime_start as u64, prime_start, anchor_idx, anchor_h)
        };

        let max_len = self.arena.lane_state.capacity_len as u32;
        let max_ctx = u64::from(self.arena.lane_state.context_len);
        let depth_u32 = depth as u32;
        let use_cached_mtp = !self.bypass_decode_cache
            && depth_u32 >= 1
            && depth_u32 <= MTP_CACHE_MAX_DEPTH
            && (anchor_pos - 1).saturating_add(u64::from(depth_u32)) <= max_ctx
            && self.mtp_dsa_geom.is_some();

        self.record_mtp_tokens(lane, prime_tokens);
        self.record_mtp_tokens(lane, &[anchor_token]);
        // Script-agnostic shortlist gating based on recorded committed tokens.
        let (head_mode, req_oov_rate) = if let Some(gate) = &self.shortlist_gate {
            let tr = &self.lane_states[lane].shortlist_tracker;
            let mode = if gate.should_use_shortlist(tr) {
                MtpDraftHeadMode::ShortlistFp8
            } else if self.has_full_fp8_draft {
                MtpDraftHeadMode::FullFp8
            } else {
                MtpDraftHeadMode::FullBf16
            };
            (mode, tr.window_oov_rate())
        } else {
            (self.default_draft_head_mode, 0.0f32)
        };

        let drafts: Vec<i32> = if use_cached_mtp {
            let ctx_bucket = ctx_bucket_for((anchor_pos - 1) + u64::from(depth_u32), max_len)?;
            let (sample_ctrl, searched) = if let Some(sp) = sample {
                let dev = sp.to_sample_params().to_dev(self.spec.vocab_size);
                (
                    pack_draft_sample_ctrl(&dev, anchor_pos as u32),
                    needs_search_rounds(&dev, 1),
                )
            } else {
                (pack_draft_sample_ctrl_greedy(anchor_pos as u32), false)
            };

            let pending_buf = std::mem::take(&mut self.lane_states[lane].pending_mtp_h);
            let prime_all_h = &pending_buf[prime_start * dim..anchor_idx * dim];
            let batch_res: Result<(usize, Option<MtpProgramKey>), String> = (|| {
                let consumed = self.prime_mtp_to_short_rest(lane, base_pos, prime_tokens, prime_all_h)?;
                let rem_prime = prime_tokens.len() - consumed;
                let pk = if rem_prime > 0 {
                    let k = MtpProgramKey {
                        lane,
                        ctx_bucket: 0,
                        kind: MtpProgramKind::Prime { rows: rem_prime as u32 },
                    };
                    self.ensure_mtp_program(k, &[], true)?;
                    let _ = self.mtp_cache.pin(k);
                    pinned_mtp.push(k);
                    Some(k)
                } else {
                    None
                };
                Ok((consumed, pk))
            })();
            // Pack any `1..=3` remainder before restoring `pending_buf` (0 extra clones).
            let rem_pack_res = batch_res.and_then(|(consumed, prime_key)| {
                let draft_key = MtpProgramKey {
                    lane,
                    ctx_bucket,
                    kind: MtpProgramKind::DraftChain {
                        depth: depth_u32,
                        head_mode,
                        searched,
                    },
                };
                self.ensure_mtp_program(draft_key, prime_key.as_slice(), true)?;
                let _ = self.mtp_cache.pin(draft_key);
                pinned_mtp.push(draft_key);

                let (du, tok_out_slab) = {
                    let dp = self
                        .mtp_cache
                        .get_hit(&draft_key)
                        .ok_or("cached MTP DraftChain vanished")?;
                    let dctrl = dp.ctrl.standard()?;
                    let du = (
                        dctrl.draft_slab,
                        dctrl.pack_draft(
                            anchor_pos,
                            depth_u32,
                            max_ctx,
                            ctx_bucket,
                            self.spec.vocab_size,
                            anchor_token,
                            &anchor_h,
                            &sample_ctrl,
                            &self.lane_states[lane].recent_tiles,
                        )?,
                    );
                    (du, dctrl.draft_tok_out_slab)
                };
                let pu = if let Some(pk) = prime_key {
                    let pp = self
                        .mtp_cache
                        .get_hit(&pk)
                        .ok_or("cached MTP Prime vanished")?;
                    let pctrl = pp.ctrl.standard()?;
                    Some((
                        pctrl.prime_slab,
                        pctrl.pack_prime(
                            base_pos + consumed as u64,
                            max_ctx,
                            0,
                            self.spec.vocab_size,
                            &prime_tokens[consumed..],
                            &prime_all_h[consumed * dim..],
                        )?,
                    ))
                } else {
                    None
                };
                Ok((prime_key, draft_key, pu, du, tok_out_slab))
            });
            self.lane_states[lane].pending_mtp_h = pending_buf;
            let (prime_key, draft_key, pu, du, tok_out_slab) = rem_pack_res?;

            if let Some((pspan, pbytes)) = pu {
                self.upload_bytes(pspan, &pbytes)?;
            }
            self.upload_bytes(du.0, &du.1)?;

            // Execute Prime + all 3 chained Draft depths (greedy OR coupled Gumbel-max) in ONE
            // `session.run_sequence` with ZERO host round-trips between depths!
            let t_run = Instant::now();
            let ran_dags: u32 = {
                let p_prog = prime_key.and_then(|pk| self.mtp_cache.get_ref(&pk));
                let d_prog = self
                    .mtp_cache
                    .get_ref(&draft_key)
                    .ok_or("cached MTP DraftChain vanished")?;
                let mut refs: Vec<&PreparedDag> = Vec::with_capacity(1 + d_prog.dags.len());
                if let Some(pp) = p_prog {
                    refs.extend(pp.dags.iter());
                }
                refs.extend(d_prog.dags.iter());
                let cnt = refs.len() as u32;
                let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
                let live = guard
                    .as_mut()
                    .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
                let sram_ranges = [self.mtp_sram_range()?];
                live.run_sequence_guarded(
                    &format!("cached_mtp_chain_d{depth_u32}"),
                    &sram_ranges,
                    self.has_compact_mme,
                    &refs,
                )?;
                cnt
            };
            self.step_profile.run_us += t_run.elapsed().as_secs_f64() * 1e6;
            self.step_profile.dag_count += ran_dags;

            // Download just 384 bytes (3 picked full-vocab draft token IDs) and truncate cleanly on EOS.
            let raw_toks = self.download_bytes(tok_out_slab)?;
            let picked = MtpCtrlLayout::unpack_draft_tokens(&raw_toks, depth_u32)?;
            let mut out = Vec::with_capacity(picked.len());
            for tok in picked {
                out.push(tok);
                if eos_tokens.contains(&tok) {
                    break;
                }
            }
            out
        } else {
            if !prime_tokens.is_empty() {
                let pending_buf = std::mem::take(&mut self.lane_states[lane].pending_mtp_h);
                let prime_res = self.run_mtp_batch(
                    lane,
                    base_pos,
                    prime_tokens,
                    &pending_buf[prime_start * dim..anchor_idx * dim],
                    false,
                );
                self.lane_states[lane].pending_mtp_h = pending_buf;
                let _ = prime_res?;
            }
            // Fallback uncached path (`bypass_decode_cache` / `depth > 3` / exact boundary).
            let dev_opt = sample.map(|sp| sp.to_sample_params().to_dev(self.spec.vocab_size));
            let mut drafts = Vec::with_capacity(depth);
            let mut cur_tok = anchor_token;
            let mut cur_h = anchor_h;
            for d_idx in 0..depth {
                let mtp_pos = (anchor_pos - 1) + d_idx as u64;
                let (next_h, argmax, logits_f32) =
                    self.run_mtp_batch(lane, mtp_pos, &[cur_tok], &cur_h, true)?;
                let pred = if let Some(ref dev) = dev_opt {
                    let row_u16: Vec<u16> =
                        logits_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
                    let seq_pos = (anchor_pos + d_idx as u64) as u32;
                    sample_row(&row_u16, dev, 1, seq_pos, true).token as i32
                } else {
                    *argmax.first().ok_or("MTP draft returned no token")?
                };
                drafts.push(pred);
                if eos_tokens.contains(&pred) {
                    break;
                }
                cur_tok = pred;
                cur_h = next_h;
            }
            drafts
        };

        // Depth 0 committed `(anchor_token, h_{anchor_pos - 1})` at MTP pos `anchor_pos - 1`.
        // Drop cached trunk hidden states <= `anchor_pos - 1` so host RAM stays O(1)!
        {
            let st = &mut self.lane_states[lane];
            if anchor_pos >= st.pending_mtp_h_base {
                let drop_rows = (anchor_pos - st.pending_mtp_h_base) as usize;
                let drop_elems = (drop_rows * dim).min(st.pending_mtp_h.len());
                st.pending_mtp_h.drain(..drop_elems);
                st.pending_mtp_h_base = anchor_pos;
            }
            st.mtp_pos = anchor_pos;
        }
        let mtp_ms = t_mtp.elapsed().as_secs_f64() * 1e3;
        self.step_profile.mtp_us += mtp_ms * 1e3;
        if self.profile_enabled {
            let p = self.step_profile();
            write_stage_stderr_line(&format!(
                "[PROFILE mtp stage {}] head={head_mode:?} oov={:.1}% prime={} depth={} total={mtp_ms:.2}ms | prep={:.2}ms run={:.2}ms rel={:.2}ms up={:.2}ms dn={:.2}ms (dags={} edmas={})\n",
                self.arena.rank,
                req_oov_rate * 100.0,
                prime_tokens.len(),
                drafts.len(),
                p.prepare_us / 1e3, p.run_us / 1e3, p.release_us / 1e3,
                p.upload_us / 1e3, p.download_us / 1e3, p.dag_count, p.edma_count,
            ));
        }
        Ok(drafts)
    }

    /// The on-chip memory the drafter's experts write.
    // TODO(rusty-bends-overhaul): both weight banks of the loaded format lie inside the range.
    fn mtp_sram_range(&self) -> Result<SramRange, String> {
        if self.mtp_v2_plans.is_empty() {
            SramRange::new("mtp_sram_b", 0, 2 * SRAM_BANK_BUDGET_BYTES)
        } else {
            SramRange::new("mtp_v2_sram_b", 0, 2 * V2_SRAM_BANK_MAX_BYTES)
        }
    }

    /// Ensures a batched `M ∈ 2..=4` `DraftChain(depth)` program is compiled and resident in
    /// `self.mtp_cache` on rank `N - 1`.
    fn ensure_mtp_batch_program(
        &mut self,
        batch_key: MtpBatchKey,
        beside: &[MtpProgramKey],
        demand: bool,
    ) -> Result<MtpProgramKey, String> {
        let key = MtpProgramKey {
            lane: 0,
            ctx_bucket: 0,
            kind: MtpProgramKind::BatchDraftChain(batch_key),
        };
        if self.mtp_cache.keep(&key) {
            return Ok(key);
        }
        let mtp_geom = self
            .mtp_dsa_geom
            .ok_or("ensure_mtp_batch_program missing mtp_dsa_geom")?;
        let base = self.arena_base()?;
        let mut bound_lanes = Vec::with_capacity(batch_key.count());
        for lane_key in batch_key.active() {
            bound_lanes.push(self.bound_lane(lane_key.lane as usize)?);
        }
        let t0 = Instant::now();
        let compiled = {
            let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
            let live = guard
                .as_mut()
                .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
            let sram = live.sram_base;
            prepare_stage_program(
                live,
                self.arena.rank,
                "mtp_batch",
                self.profile_enabled,
                &mut self.wide_moe_cache,
                &mut self.prefill_cache,
                &mut self.decode_cache,
                &mut self.mtp_cache,
                &mut self.decode_packed_cache,
                beside,
                PrepareMode::Step { demand },
                |session, admission| {
                    compile_cached_mtp_batch_program(
                        session,
                        admission,
                        self.stage_order,
                        &mut self.bank,
                        Some(sram),
                        &self.mtp_scales_normal,
                        &self.spec,
                        &self.arena,
                        base,
                        &bound_lanes,
                        mtp_geom,
                        &self.mtp_moe_cfgs,
                        &self.mtp_v2_plans,
                        batch_key,
                        self.shortlist_is_identity,
                    )
                },
            )?
        };
        self.step_profile.prepare_us += t0.elapsed().as_secs_f64() * 1e6;
        self.retain_mtp(key, compiled, beside, t0)?;
        Ok(key)
    }

    /// Runs Stage-3 built-in MTP drafting for `slices.len()` concurrent lanes, packing every
    /// compatible group of `M ∈ 2..=4` lanes (splitting larger batches like `B=5..8` via
    /// [`batch_chunk_sizes`] without singleton tails) into ONE cached `BatchDraftChain` DAG so
    /// shared weights (`output.weight` / `w_fp8`, `mtp.linear`, attention projections, and dense
    /// MTP MoE weights) are read once per depth instead of `M` times.
    ///
    /// Preserves 100% per-lane isolation and bit-exact greedy + coupled Gumbel-max equivalence
    /// with single-lane [`Self::draft_with_mtp`].
    // TODO(rusty-bends-overhaul): prove draft_batch_with_mtp validates every lane index < arena.lanes
    // and strictly distinct within each packed batch, drains pending_mtp_h identically to single-lane
    // draft_with_mtp, and unpins every pinned MTP cache key on both Ok and Err exits.
    pub fn draft_batch_with_mtp(
        &mut self,
        slices: &[MtpDraftBatchSlice<'_>],
    ) -> Result<Vec<Vec<i32>>, String> {
        if slices.is_empty() {
            return Ok(Vec::new());
        }
        if slices.len() == 1 {
            let s = &slices[0];
            let one = self.with_step_memory(|b| {
                b.draft_with_mtp(
                    s.lane,
                    s.prime_tokens,
                    s.anchor_pos,
                    s.anchor_token,
                    s.depth,
                    s.eos_tokens,
                    s.sample,
                )
            })?;
            return Ok(vec![one]);
        }
        if self.arena.mtp.is_none() {
            return Ok(vec![Vec::new(); slices.len()]);
        }
        // Validate every lane index up front and reject duplicate lanes in the same batch call.
        let mut seen_lanes = BTreeSet::new();
        for (idx, s) in slices.iter().enumerate() {
            if s.lane >= self.arena.lanes {
                return Err(format!(
                    "draft_batch_with_mtp slice[{idx}] lane {} >= {}",
                    s.lane, self.arena.lanes
                ));
            }
            if !seen_lanes.insert(s.lane) {
                return Err(format!(
                    "draft_batch_with_mtp duplicate lane {} in batch",
                    s.lane
                ));
            }
        }

        // Peek on a copy. The selected program records each lane's tokens exactly once.
        let groups = draft_groups(slices.iter().map(|s| {
            let head = if let Some(gate) = &self.shortlist_gate {
                let mut tr = self.lane_states[s.lane].shortlist_tracker.clone();
                gate.record_tokens(&mut tr, s.prime_tokens);
                gate.record_token(&mut tr, s.anchor_token);
                if gate.should_use_shortlist(&tr) {
                    MtpDraftHeadMode::ShortlistFp8
                } else if self.has_full_fp8_draft {
                    MtpDraftHeadMode::FullFp8
                } else {
                    MtpDraftHeadMode::FullBf16
                }
            } else {
                self.default_draft_head_mode
            };
            (s.depth, head)
        }));
        self.with_step_memory(|b| {
            let mut results = vec![Vec::new(); slices.len()];
            for ((_, head), indices) in groups {
                let mut rest = indices.as_slice();
                for len in batch_chunk_sizes(rest.len()) {
                    let (chunk, tail) = rest.split_at(len);
                    rest = tail;
                    let requests: Vec<_> = chunk.iter().map(|&i| slices[i].clone()).collect();
                    let outputs = b.draft_batch_chunk_with_mtp(&requests, head)?;
                    if outputs.len() != chunk.len() {
                        return Err("MTP program returned an incomplete batch".into());
                    }
                    for (&i, tokens) in chunk.iter().zip(outputs) {
                        results[i] = tokens;
                    }
                }
            }
            Ok(results)
        })
    }

    fn draft_batch_chunk_with_mtp(
        &mut self,
        chunk: &[MtpDraftBatchSlice<'_>],
        head_mode: MtpDraftHeadMode,
    ) -> Result<Vec<Vec<i32>>, String> {
        let count = chunk.len();
        let max_len = self.arena.lane_state.capacity_len as u32;
        let max_ctx = u64::from(self.arena.lane_state.context_len);
        let depth = chunk[0].depth;
        let depth_u32 = depth as u32;
        let uniform_cached_eligible = (MTP_BATCH_MIN_LANES..=MTP_BATCH_MAX_LANES).contains(&count)
            && !self.bypass_decode_cache
            && self.mtp_dsa_geom.is_some()
            && (1..=MTP_CACHE_MAX_DEPTH).contains(&depth_u32)
            && chunk.iter().all(|s| {
                s.depth == depth
                    && s.anchor_pos > 0
                    && (s.anchor_pos - 1).saturating_add(u64::from(depth_u32)) <= max_ctx
            });

        if !uniform_cached_eligible {
            let mut out = Vec::with_capacity(count);
            for s in chunk {
                out.push(self.draft_with_mtp(
                    s.lane,
                    s.prime_tokens,
                    s.anchor_pos,
                    s.anchor_token,
                    s.depth,
                    s.eos_tokens,
                    s.sample,
                )?);
            }
            return Ok(out);
        }

        let mut pinned_mtp: Vec<MtpProgramKey> = Vec::new();
        let res = self.draft_batch_chunk_inner(chunk, depth_u32, head_mode, max_len, max_ctx, &mut pinned_mtp);
        for k in pinned_mtp {
            self.mtp_cache.unpin(k);
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn draft_batch_chunk_inner(
        &mut self,
        chunk: &[MtpDraftBatchSlice<'_>],
        depth_u32: u32,
        head_mode: MtpDraftHeadMode,
        max_len: u32,
        max_ctx: u64,
        pinned_mtp: &mut Vec<MtpProgramKey>,
    ) -> Result<Vec<Vec<i32>>, String> {
        let count = chunk.len();
        let dim = self.spec.dim as usize;
        if self.profile_enabled {
            self.reset_step_profile();
        }
        let t_mtp = Instant::now();

        // 1. Validate & extract per-lane `(base_pos, prime_h, anchor_h)` up front before mutating state.
        let mut extracted: Vec<(u64, Vec<u16>, Vec<u16>)> = Vec::with_capacity(count);
        for s in chunk {
            let st = &self.lane_states[s.lane];
            let base = st.pending_mtp_h_base;
            let anchor_h_pos = s.anchor_pos - 1;
            let n_prime = s.prime_tokens.len();
            if anchor_h_pos < base {
                return Err(format!(
                    "draft_batch_with_mtp lane {} anchor_h_pos {anchor_h_pos} < pending_mtp_h_base {base}",
                    s.lane
                ));
            }
            let anchor_idx = (anchor_h_pos - base) as usize;
            let avail_rows = st.pending_mtp_h.len() / dim;
            if anchor_idx >= avail_rows {
                return Err(format!(
                    "draft_batch_with_mtp lane {} missing cached h for pos {anchor_h_pos} (base={base}, avail={avail_rows})",
                    s.lane
                ));
            }
            if n_prime > anchor_idx {
                return Err(format!(
                    "draft_batch_with_mtp lane {} prime_tokens len {n_prime} > anchor_idx {anchor_idx}",
                    s.lane
                ));
            }
            let prime_start = anchor_idx - n_prime;
            let prime_h = st.pending_mtp_h[prime_start * dim..anchor_idx * dim].to_vec();
            let anchor_h = st.pending_mtp_h[anchor_idx * dim..(anchor_idx + 1) * dim].to_vec();
            extracted.push((base + prime_start as u64, prime_h, anchor_h));
        }

        for s in chunk {
            self.record_mtp_tokens(s.lane, s.prime_tokens);
            self.record_mtp_tokens(s.lane, &[s.anchor_token]);
        }

        // 3. Prime any newly committed tokens per lane BEFORE uploading `batch_ctrl.draft_slab` so
        //    per-lane `Prime`s never collide on `MtpCtrlLayout::prime_slab`.
        let mut total_prime_tokens = 0usize;
        for (i, s) in chunk.iter().enumerate() {
            if s.prime_tokens.is_empty() {
                continue;
            }
            total_prime_tokens += s.prime_tokens.len();
            let (base_pos, ref prime_h, _) = extracted[i];
            let done = self.prime_mtp_to_short_rest(s.lane, base_pos, s.prime_tokens, prime_h)?;
            let (rest, rest_h) = (&s.prime_tokens[done..], &prime_h[done * dim..]);
            if !rest.is_empty() {
                let pk = MtpProgramKey {
                    lane: s.lane,
                    ctx_bucket: 0,
                    kind: MtpProgramKind::Prime { rows: rest.len() as u32 },
                };
                self.ensure_mtp_program(pk, pinned_mtp, true)?;
                let _ = self.mtp_cache.pin(pk);
                pinned_mtp.push(pk);
                let (pspan, pbytes) = {
                    let pp = self
                        .mtp_cache
                        .get_hit(&pk)
                        .ok_or("cached MTP Prime vanished")?;
                    let pctrl = pp.ctrl.standard()?;
                    (
                        pctrl.prime_slab,
                        pctrl.pack_prime(
                            base_pos + done as u64,
                            max_ctx,
                            0,
                            self.spec.vocab_size,
                            rest,
                            rest_h,
                        )?,
                    )
                };
                self.upload_bytes(pspan, &pbytes)?;
                let t_prun = Instant::now();
                let ran_dags: u32 = {
                    let p_prog = self
                        .mtp_cache
                        .get_ref(&pk)
                        .ok_or("cached MTP Prime vanished")?;
                    let refs: Vec<&PreparedDag> = p_prog.dags.iter().collect();
                    let cnt = refs.len() as u32;
                    let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
                    let live = guard
                        .as_mut()
                        .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
                    let sram_ranges = [self.mtp_sram_range()?];
                    live.run_sequence_guarded(
                        &format!("cached_mtp_batch_prime_l{}", s.lane),
                        &sram_ranges,
                        self.has_compact_mme,
                        &refs,
                    )?;
                    cnt
                };
                self.step_profile.run_us += t_prun.elapsed().as_secs_f64() * 1e6;
                self.step_profile.dag_count += ran_dags;
            }
        }

        // 4. Build per-lane `ctx_bucket`, `sample_ctrl`, and `searched`, then ensure & run ONE
        //    batched `BatchDraftChain(depth)` DAG across all `M` packed lanes.
        let mut lane_keys = Vec::with_capacity(count);
        let mut sample_ctrls: Vec<[u8; 128]> = Vec::with_capacity(count);
        for s in chunk {
            let ctx_bucket = ctx_bucket_for((s.anchor_pos - 1) + u64::from(depth_u32), max_len)?;
            let (sample_ctrl, searched) = if let Some(sp) = s.sample {
                let dev = sp.to_sample_params().to_dev(self.spec.vocab_size);
                (
                    pack_draft_sample_ctrl(&dev, s.anchor_pos as u32),
                    needs_search_rounds(&dev, 1),
                )
            } else {
                (pack_draft_sample_ctrl_greedy(s.anchor_pos as u32), false)
            };
            lane_keys.push(MtpBatchLaneKey {
                lane: u16::try_from(s.lane).map_err(|_| "MTP batch lane index overflows u16")?,
                ctx_bucket,
                searched,
            });
            sample_ctrls.push(sample_ctrl);
        }
        let batch_key = MtpBatchKey::new(&lane_keys, depth_u32, head_mode)?;
        let cache_key = self.ensure_mtp_batch_program(batch_key, pinned_mtp, true)?;
        let _ = self.mtp_cache.pin(cache_key);
        pinned_mtp.push(cache_key);

        let (draft_slab, upload_bytes, tok_out_slab) = {
            let dp = self
                .mtp_cache
                .get_hit(&cache_key)
                .ok_or("cached MTP BatchDraftChain vanished")?;
            let bctrl = dp.ctrl.batch()?;
            let inputs: Vec<MtpBatchDraftInput<'_>> = chunk
                .iter()
                .enumerate()
                .map(|(m, s)| MtpBatchDraftInput {
                    anchor_pos: s.anchor_pos,
                    ctx_bucket: lane_keys[m].ctx_bucket,
                    anchor_token: s.anchor_token,
                    anchor_h_bf16: &extracted[m].2,
                    sample_ctrl: &sample_ctrls[m],
                    recent: &self.lane_states[s.lane].recent_tiles,
                })
                .collect();
            let packed = bctrl.pack_batch_draft(max_ctx, self.spec.vocab_size, &inputs)?;
            (bctrl.draft_slab, packed, bctrl.draft_tok_out_slab)
        };

        self.upload_bytes(draft_slab, &upload_bytes)?;
        let t_run = Instant::now();
        let ran_dags: u32 = {
            let d_prog = self
                .mtp_cache
                .get_ref(&cache_key)
                .ok_or("cached MTP BatchDraftChain vanished")?;
            let refs: Vec<&PreparedDag> = d_prog.dags.iter().collect();
            let cnt = refs.len() as u32;
            let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
            let live = guard
                .as_mut()
                .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
            let sram_ranges = [self.mtp_sram_range()?];
            live.run_sequence_guarded(
                &format!("cached_mtp_batch_m{count}_d{depth_u32}"),
                &sram_ranges,
                self.has_compact_mme,
                &refs,
            )?;
            cnt
        };
        self.step_profile.run_us += t_run.elapsed().as_secs_f64() * 1e6;
        self.step_profile.dag_count += ran_dags;

        // 5. Download all `count * depth` picked full-vocab IDs in ONE transfer & truncate per-lane EOS.
        let raw_toks = self.download_bytes(tok_out_slab)?;
        let unpacked = MtpBatchCtrlLayout::unpack_draft_tokens(&raw_toks, count, depth_u32)?;
        let mut results = Vec::with_capacity(count);
        for (m, s) in chunk.iter().enumerate() {
            let mut lane_drafts = Vec::with_capacity(unpacked[m].len());
            for &tok in &unpacked[m] {
                lane_drafts.push(tok);
                if s.eos_tokens.contains(&tok) {
                    break;
                }
            }
            // Depth 0 committed `(anchor_token, h_{anchor_pos - 1})` at MTP pos `anchor_pos - 1`.
            let st = &mut self.lane_states[s.lane];
            if s.anchor_pos >= st.pending_mtp_h_base {
                let drop_rows = (s.anchor_pos - st.pending_mtp_h_base) as usize;
                let drop_elems = (drop_rows * dim).min(st.pending_mtp_h.len());
                st.pending_mtp_h.drain(..drop_elems);
                st.pending_mtp_h_base = s.anchor_pos;
            }
            st.mtp_pos = s.anchor_pos;
            results.push(lane_drafts);
        }

        let mtp_ms = t_mtp.elapsed().as_secs_f64() * 1e3;
        self.step_profile.mtp_us += mtp_ms * 1e3;
        if self.profile_enabled {
            let p = self.step_profile();
            write_stage_stderr_line(&format!(
                "[PROFILE mtp_batch stage {}] M={count} head={head_mode:?} prime={total_prime_tokens} depth={depth_u32} total={mtp_ms:.2}ms | prep={:.2}ms run={:.2}ms rel={:.2}ms up={:.2}ms dn={:.2}ms (dags={} edmas={})\n",
                self.arena.rank,
                p.prepare_us / 1e3, p.run_us / 1e3, p.release_us / 1e3,
                p.upload_us / 1e3, p.download_us / 1e3, p.dag_count, p.edma_count,
            ));
        }
        Ok(results)
    }
}

/// First row and number of rows that stay on the host after `primed` of `rows` went into MTP.
pub(crate) fn unprimed_rows(rows: u32, primed: u32) -> Result<(u32, u32), String> {
    if rows == 0 || primed > rows {
        return Err(format!("{primed} primed of {rows} rows"));
    }
    let keep = (rows - primed).max(1);
    Ok((rows - keep, keep))
}

/// Where the `n` rows before position `end` lie among `held` rows kept from position `base`.
pub(crate) fn pending_row_range(base: u64, held: usize, end: u64, n: usize) -> Option<std::ops::Range<usize>> {
    let last = usize::try_from(end.checked_sub(base)?).ok()?;
    (last <= held).then_some(last.checked_sub(n)?..last)
}

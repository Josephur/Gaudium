//! Runs programs and copies of a stage, and answers what it holds.

use super::*;

impl DirectStageBackend {
    pub fn spec(&self) -> &NemoChonkSpec {
        &self.spec
    }

    pub fn arena(&self) -> &StageArenaPlan {
        &self.arena
    }

    pub(in crate::engine::nemochonk::cards::direct_stage) fn arena_base(&self) -> Result<Span, String> {
        let g = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
        let live = g
            .as_ref()
            .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
        Ok(live.arena_base)
    }

    /// Shared transient `46 MiB` SRAM arena (`0 B` persistent across phases, 4,096B-aligned).
    pub(crate) fn sram_arena(&self) -> Result<Span, String> {
        let g = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
        let live = g
            .as_ref()
            .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
        Ok(live.sram_base)
    }

    pub(in crate::engine::nemochonk::cards::direct_stage) fn bound_lane(&self, lane: usize) -> Result<BoundLaneState, String> {
        let base = self.arena_base()?;
        let state_span = self.arena.state_arena.bind(base)?;
        let lspan = self
            .arena
            .lane_state
            .lane_span(state_span, lane as u32)
            .map_err(|e| e.to_string())?;
        self.arena
            .lane_state
            .bind_lane(lspan)
            .map_err(|e| e.to_string())
    }

    pub fn reset_step_profile(&mut self) {
        self.step_profile = StageStepProfile::default();
    }

    pub fn step_profile(&self) -> StageStepProfile {
        self.step_profile
    }

    /// Compiles and runs a compute-only DAG (TPC, BF16/FP8 `Gemm`, `Fp32`, and `DenseF32`) under
    /// stock tiled windows (`prepare_tiled_windows_reusing`), which works identically on BOTH
    /// `open_stock_sram` and `open_compact_mme_reports`, admits `Operation::DenseF32` (wide
    /// `GdpTile`) and wide stock-tiled GEMMs, and partitions graphs exceeding the 128-slot
    /// completion depth automatically. Never pass `Operation::Edma` here; use [`Self::run_edma_dag`].
    ///
    /// Builders must be repeatable and side-effect-free so a bound `PacketError::CommandSpace`
    /// refusal on a fragmented shared command pool can escalate cleanly to LRU reclaim and, if
    /// still fragmented, an idle full unpinned cache flush without poisoning the card session.
    pub(in crate::engine::nemochonk::cards::direct_stage) fn run_compute_dag(
        &mut self,
        reuse: &[Span],
        build: impl FnMut(&DagBinder<'_>, &KernelBank) -> Result<Vec<Node>, String>,
    ) -> Result<(), String> {
        self.run_compute_window(reuse, false, build)
    }

    /// Only the KV prime supplies repeatable, side-effect-free node constructors. Input
    /// transfers, kernel staging and execution all lie outside the allocation attempt.
    pub(in crate::engine::nemochonk::cards::direct_stage) fn run_prime_dag(
        &mut self,
        reuse: &[Span],
        prime_only: bool,
        build: impl Fn(&DagBinder<'_>, &KernelBank) -> Result<Vec<Node>, String>,
    ) -> Result<(), String> {
        self.run_compute_window(reuse, prime_only, build)
    }

    fn run_compute_window(
        &mut self,
        reuse: &[Span],
        _prime_only: bool,
        mut build: impl FnMut(&DagBinder<'_>, &KernelBank) -> Result<Vec<Node>, String>,
    ) -> Result<(), String> {
        let mut reuse_vec: Vec<Span> = reuse.to_vec();
        let mut seen = BTreeSet::new();
        reuse_vec.retain(|s| seen.insert((s.address(), s.bytes())));

        let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
        let live = guard
            .as_mut()
            .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
        let shares = self.prefill_options.tiles.share_lanes;
        let reclaim = |live: &mut LiveCardSession, mode| reclaim_step_pages(
            live, mode, self.arena.rank, "compute_dag", self.profile_enabled,
            &mut self.wide_moe_cache, &mut self.prefill_cache, &mut self.decode_cache,
            &mut self.mtp_cache, &mut self.decode_packed_cache, &[], shares,
        );
        let bank = &self.bank;
        let prepare = |live: &mut LiveCardSession| {
            let mut bound = false;
            live.session.prepare_tiled_windows_reusing(&reuse_vec, |b| {
                let nodes = build(b, bank).map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                if nodes.iter().any(|n| matches!(n.op, Operation::Edma(_) | Operation::CompactMme(_))) {
                    return Err("run_compute_dag does not admit Edma/CompactMme nodes".into());
                }
                let wired = b.with_tiled_reuse(nodes, &reuse_vec)?;
                bound = true;
                Ok(wired)
            }).map_err(|e| Admission::Single.refused(bound, e, "prepare_tiled_windows_reusing DAG"))
        };
        let t0 = Instant::now();
        let dag = try_single_or_flush(
            live,
            |s| &s.sram_guard,
            |s| s.session.free_command_pages(),
            prepare,
            reclaim,
        )?
        .ok_or("unexpected split compute window")?;
        let t1 = Instant::now();
        let run_res = if let Some(p) = self.arena.packed.as_ref().filter(|p| p.banks.reuse_spans() == reuse) {
            let range = SramRange::new("lbf16_product", 0, p.sram_bytes())?;
            live.run_sequence_guarded("lbf16_product", &[range], false, &[&dag])
        } else {
            live.session
                .run_sequence(&[&dag])
                .map(|_| ())
                .map_err(|e| format!("run DAG: {e}"))
        };
        let t2 = Instant::now();
        let rel_res = live
            .session
            .release(dag)
            .map_err(|e| format!("release DAG: {e}"));
        let t3 = Instant::now();
        self.step_profile.prepare_us += (t1 - t0).as_secs_f64() * 1e6;
        self.step_profile.run_us += (t2 - t1).as_secs_f64() * 1e6;
        self.step_profile.release_us += (t3 - t2).as_secs_f64() * 1e6;
        self.step_profile.dag_count += 1;
        both(run_res, rel_res).map_err(|e| e.to_string())
    }

    /// Compiles and runs a pure compute-eDMA copy DAG (`Operation::Edma` only) via
    /// `DagSession::prepare`, keeping eDMA strictly separated from `WindowedTiled` compute DAGs.
    pub(in crate::engine::nemochonk::cards::direct_stage) fn run_edma_dag(
        &mut self,
        build: impl FnOnce() -> Result<Vec<Node>, String>,
    ) -> Result<(), String> {
        let nodes = build()?;
        if nodes.is_empty() {
            return Ok(());
        }
        if !nodes.iter().all(|n| matches!(n.op, Operation::Edma(_))) {
            return Err("run_edma_dag only admits Operation::Edma nodes".into());
        }
        let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
        let live = guard
            .as_mut()
            .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
        let shares = self.prefill_options.tiles.share_lanes;
        // A small copy often fits below the conservative compile watermark.
        // Probe the owner before displacing a complete packed verify program.
        let reclaim = |live: &mut LiveCardSession, mode| reclaim_step_pages(
            live, mode, self.arena.rank, "edma_dag", self.profile_enabled,
            &mut self.wide_moe_cache, &mut self.prefill_cache, &mut self.decode_cache,
            &mut self.mtp_cache, &mut self.decode_packed_cache, &[], shares,
        );
        let t0 = Instant::now();
        let dag: PreparedDag = try_single_or_flush(
            live,
            |s| &s.sram_guard,
            |s| s.session.free_command_pages(),
            |live| {
                live.session
                    .prepare(|_| Ok(nodes.clone()))
                    .map_err(|e| Admission::Single.refused(true, e, "prepare EDMA DAG"))
            },
            reclaim,
        )?
        .ok_or("unexpected split EDMA window")?;
        let t1 = Instant::now();
        let run_res = live
            .session
            .run_sequence(&[&dag])
            .map_err(|e| format!("run EDMA DAG: {e}"));
        let t2 = Instant::now();
        let rel_res = live
            .session
            .release(dag)
            .map_err(|e| format!("release EDMA DAG: {e}"));
        let t3 = Instant::now();
        self.step_profile.prepare_us += (t1 - t0).as_secs_f64() * 1e6;
        self.step_profile.run_us += (t2 - t1).as_secs_f64() * 1e6;
        self.step_profile.release_us += (t3 - t2).as_secs_f64() * 1e6;
        self.step_profile.edma_count += 1;
        both(run_res, rel_res).map(|_| ()).map_err(|e| e.to_string())
    }

    // Retrying discovery is safe: a successfully authenticated and installed pin
    // stays in the bank, and neither discovery nor staging submits a program.
    pub(in crate::engine::nemochonk::cards::direct_stage) fn stage_pins(
        &mut self,
        pins: impl Iterator<Item = (&'static str, KernelSpec<'static>)> + Clone,
    ) -> Result<(), String> {
        let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
        let live = guard.as_mut().ok_or("DirectStageBackend already closed")?;
        prepare_stage_program(
            live, self.arena.rank, "stage_kernel", self.profile_enabled,
            &mut self.wide_moe_cache, &mut self.prefill_cache,
            &mut self.decode_cache, &mut self.mtp_cache, &mut self.decode_packed_cache, &[],
            #[cfg(feature = "rapid-stage")]
            &mut self.rapid_prefill_donors,
            PrepareMode::Step { demand: true },
            |session, _| {
                for (file, spec) in pins.clone() {
                    self.bank.ensure_staged(session, file, &spec)?;
                }
                Ok(())
            },
        )
    }

    pub(in crate::engine::nemochonk::cards::direct_stage) fn ensure_gdp_steps_staged(&mut self, steps: &[GdpStep]) -> Result<(), String> {
        self.stage_pins(steps.iter().filter_map(|s| match s {
            GdpStep::Kernel(p, ..) => Some((p.file, p.spec)),
            _ => None,
        }))
    }

    pub(in crate::engine::nemochonk::cards::direct_stage) fn ensure_dsa_steps_staged(&mut self, steps: &[DsaStep]) -> Result<(), String> {
        self.stage_pins(steps.iter().filter_map(|s| match s {
            DsaStep::Kernel(p, ..) => Some((p.file, p.spec)),
            _ => None,
        }))
    }

    pub(in crate::engine::nemochonk::cards::direct_stage) fn upload_bytes(&mut self, dst: Span, bytes: &[u8]) -> Result<(), String> {
        Self::upload_parts(&self.shared, &mut self.step_profile, &[(dst, bytes)])
    }

    pub(super) fn upload_parts(
        shared: &SharedCardSession, profile: &mut StageStepProfile, parts: &[(Span, &[u8])],
    ) -> Result<(), String> {
        let t0 = Instant::now();
        let mut guard = shared.lock().map_err(|_| "SharedCardSession poisoned")?;
        let live = guard
            .as_mut()
            .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
        let result = parts.iter().try_for_each(|&(dst, bytes)| live.upload_span(dst, bytes));
        profile.upload_us += t0.elapsed().as_secs_f64() * 1e6;
        result
    }

    pub(in crate::engine::nemochonk::cards::direct_stage) fn download_bytes(&mut self, src: Span) -> Result<Vec<u8>, String> {
        let t0 = Instant::now();
        let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
        let live = guard
            .as_mut()
            .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
        let r = live.download_span(src);
        self.step_profile.download_us += t0.elapsed().as_secs_f64() * 1e6;
        r
    }

    pub(in crate::engine::nemochonk::cards::direct_stage) fn upload_u32s(&mut self, dst: Span, words: &[u32]) -> Result<(), String> {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.upload_bytes(dst, &bytes)
    }

    pub(in crate::engine::nemochonk::cards::direct_stage) fn upload_i32s(&mut self, dst: Span, words: &[i32]) -> Result<(), String> {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        self.upload_bytes(dst, &bytes)
    }

    pub(in crate::engine::nemochonk::cards::direct_stage) fn download_bf16(&mut self, span: Span) -> Result<Vec<u16>, String> {
        let raw = self.download_bytes(span)?;
        Ok(raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }

    /// Ensures `MIN_FREE_CMD_PAGES_FOR_COMPILE` free command pages across all four stage caches
    /// before an uncached compile site runs, failing closed if any program is in flight.
    pub(in crate::engine::nemochonk::cards::direct_stage) fn ensure_room_to_compile(
        &mut self,
        reason: &str,
        prefill_before_wide: bool,
    ) -> Result<(), String> {
        let mut guard = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
        let live = guard
            .as_mut()
            .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
        let _ = reclaim_step_pages(
            live, ReclaimMode::Incremental(MIN_FREE_CMD_PAGES_FOR_COMPILE),
            self.arena.rank, reason, self.profile_enabled, &mut self.wide_moe_cache,
            &mut self.prefill_cache, &mut self.decode_cache, &mut self.mtp_cache,
            &mut self.decode_packed_cache, &[], prefill_before_wide,
        )?;
        Ok(())
    }

    /// Runs `f` with the borders and the scratch of writing steps in place of the tiles' own.
    /// Every program a step or a draft uses is compiled and run in here, so a tile that is half
    /// done keeps what it left in its scratch and its route words.
    // TODO(proof #1217): no address a writing step writes lies in `arena.scratch`,
    // `arena.border_rx` or `arena.border_tx` of tiles, in the route words of a tile's programs, or
    // in the lane of the running tile.
    pub(in crate::engine::nemochonk::cards::direct_stage) fn with_step_memory<R>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<R, String>,
    ) -> Result<R, String> {
        let Some(own) = self.arena.step_mem.take() else { return f(self) };
        let a = &mut self.arena;
        let tile = (a.border_rows, a.border_rx, a.border_tx, a.scratch);
        (a.border_rows, a.border_rx, a.border_tx, a.scratch) =
            (own.border_rows, own.border_rx, own.border_tx, own.scratch);
        let words = self.routes.as_mut().map(|r| r.hand_to(RouteUser::Between));
        let done = f(self);
        if let (Some(r), Some(user)) = (self.routes.as_mut(), words) {
            r.hand_to(user);
        }
        let a = &mut self.arena;
        (a.border_rows, a.border_rx, a.border_tx, a.scratch) = tile;
        a.step_mem = Some(own);
        done
    }

    /// Lets waiting writing steps run in the middle of a tile.
    pub(in crate::engine::nemochonk::cards::direct_stage) fn let_steps_in(&mut self, between: &mut dyn TileBreak<Self>) -> Result<(), String> {
        if self.arena.step_mem.is_none() || !between.wanted() {
            return Ok(());
        }
        let kept = (self.step_profile, self.return_head_logits_f32, self.take_head_lists);
        between.run_waiting(self)?;
        (self.step_profile, self.return_head_logits_f32, self.take_head_lists) = kept;
        Ok(())
    }

    /// The incoming or outgoing border of `rows` rows for tiles or for writing steps.
    pub(in crate::engine::nemochonk::cards::direct_stage) fn border_span(&self, rows: u32, outgoing: bool, class: ExpertClass) -> Result<CardSpan, String> {
        let a = &self.arena;
        let (limit, rx, tx) = match (class, &a.step_mem) {
            (ExpertClass::Writing, Some(m)) => (m.border_rows, m.border_rx, m.border_tx),
            _ => (a.border_rows, a.border_rx, a.border_tx),
        };
        let (name, span) = if outgoing { ("outgoing", tx) } else { ("incoming", rx) };
        let bytes = a
            .border_token_bytes
            .checked_mul(u64::from(rows.max(1)))
            .ok_or("border byte overflow")?;
        if bytes > span.bytes {
            return Err(format!(
                "{name} border of {rows} rows needs {bytes} B, there are {} B ({limit} rows)",
                span.bytes
            ));
        }
        let base = self.arena_base()?;
        CardSpan::checked_hbm(base.address() + span.offset, 0, span.offset, bytes)
    }

    /// Checked HBM span for transport border bank `bank` (`0` or `1`) in `border_banks_buf`
    /// (`buffer_id = 1`) when `world_size > 1`, falling back to `border_span` on single-card stages.
    // TODO(proof #1217): every returned bank span lies strictly inside `border_banks_buf`
    // (`buffer_id = 1`) and passes proved `gaudium_base::rattle_bounds::checked_hbm`.
    pub(in crate::engine::nemochonk::cards::direct_stage) fn border_span_for_bank(
        &self,
        bank: BorderBank,
        rows: u32,
        outgoing: bool,
        class: ExpertClass,
    ) -> Result<CardSpan, String> {
        let Some(layout) = self.border_banks_layout else {
            return self.border_span(rows, outgoing, class);
        };
        let is_step = class == ExpertClass::Writing;
        let slice = layout.slice(bank, outgoing, is_step)?;
        let bytes = self
            .arena
            .border_token_bytes
            .checked_mul(u64::from(rows.max(1)))
            .ok_or("border bank byte overflow")?;
        if bytes > slice.bytes {
            return Err(format!(
                "border bank {} (outgoing={outgoing}, is_step={is_step}) of {rows} rows needs {bytes} B, capacity is {} B",
                bank.index(),
                slice.bytes
            ));
        }
        let g = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
        let live = g
            .as_ref()
            .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
        let bank_base = live
            .border_banks_base
            .ok_or("DirectStageBackend missing border_banks_base")?;
        let addr = bank_base
            .address()
            .checked_add(slice.offset)
            .ok_or("border bank address overflow")?;
        CardSpan::checked_hbm(addr, 1, slice.offset, bytes)
    }

    /// Stages border bytes between `border_banks_buf` (`buffer_id = 1`, transport bank `bank`)
    /// and `arena_buf` (`buffer_id = 0`, compute border) via one on-card `EdmaTransfer::linear`
    /// copy (128B-aligned, 100% bit-exact for both BF16 and FP8 residuals).
    pub(in crate::engine::nemochonk::cards::direct_stage) fn stage_border_bank(
        &mut self,
        bank: BorderBank,
        rows: u32,
        is_step: bool,
        to_bank: bool,
    ) -> Result<(), String> {
        let Some(layout) = self.border_banks_layout else {
            return Ok(());
        };
        let bank_slice = layout.slice(bank, to_bank, is_step)?;
        let compute_slice = match (is_step, to_bank, &self.arena.step_mem) {
            (true, false, Some(m)) => m.border_rx,
            (true, true, Some(m)) => m.border_tx,
            (_, false, _) => self.arena.border_rx,
            (_, true, _) => self.arena.border_tx,
        };
        let bytes = self
            .arena
            .border_token_bytes
            .checked_mul(u64::from(rows.max(1)))
            .ok_or("stage_border_bank byte overflow")?;
        let aligned = bytes
            .checked_next_multiple_of(CACHE_LINE)
            .ok_or("stage_border_bank align overflow")?;
        if aligned > bank_slice.bytes || aligned > compute_slice.bytes {
            return Err(format!(
                "stage_border_bank aligned {aligned} B exceeds bank ({} B) or compute ({} B)",
                bank_slice.bytes, compute_slice.bytes
            ));
        }
        let (arena_base, banks_base) = {
            let g = self.shared.lock().map_err(|_| "SharedCardSession poisoned")?;
            let live = g
                .as_ref()
                .ok_or_else(|| "DirectStageBackend already closed".to_string())?;
            let bb = live
                .border_banks_base
                .ok_or("DirectStageBackend missing border_banks_base")?;
            (live.arena_base, bb)
        };
        let compute_span = arena_base
            .subspan(compute_slice.offset, aligned)
            .map_err(|e| format!("compute border subspan: {e}"))?;
        let bank_span = banks_base
            .subspan(bank_slice.offset, aligned)
            .map_err(|e| format!("bank border subspan: {e}"))?;
        let (src, dst) = if to_bank {
            (compute_span, bank_span)
        } else {
            (bank_span, compute_span)
        };
        let aligned_u32 = u32::try_from(aligned)
            .map_err(|_| format!("stage_border_bank {aligned} B overflows u32"))?;
        self.run_edma_dag(|| {
            let edma = EdmaTransfer::linear(src, dst, aligned_u32, Element::Bf16)
                .map_err(|e| format!("border bank EDMA: {e:?}"))?;
            Ok(vec![Node { op: Operation::Edma(edma), after: vec![] }])
        })
    }
}

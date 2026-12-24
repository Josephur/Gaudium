//! Device lifecycle, pair execution and accounting.
use super::*;

#[derive(Default)]
struct AggregateStats {
    completed: usize,
    pairs: usize,
    total_cycles: u64,
    verify4_cycles: u64,
    single1_cycles: u64,
    draft_calls: u64,
    draft_context_calls: u64,
    total_prompt_tok: u64,
    total_gen_tok: u64,
    total_decode_tok: u64,
    total_lane_decode_cycles: u64,
    total_drafted: u64,
    total_draft_accepted: u64,
    total_target_ms: f64,
    total_draft_ms: f64,
    ttft_sum_ms: f64,
    ttft_min_ms: f64,
    ttft_max_ms: f64,
    total_decode_ms: f64,
}

impl AggregateStats {
    fn record_lane(&mut self, rep: &LaneReport) {
        self.completed += 1;
        self.total_prompt_tok += rep.prompt_tokens as u64;
        self.total_gen_tok += rep.generated.len() as u64;
        self.total_decode_tok += rep.generated.len().saturating_sub(1) as u64;
        self.total_lane_decode_cycles += rep.decode_cycles;
        self.total_drafted += rep.drafted;
        self.total_draft_accepted += rep.draft_accepted;
        self.ttft_sum_ms += rep.ttft_ms;
        if self.completed == 1 || rep.ttft_ms < self.ttft_min_ms {
            self.ttft_min_ms = rep.ttft_ms;
        }
        if self.completed == 1 || rep.ttft_ms > self.ttft_max_ms {
            self.ttft_max_ms = rep.ttft_ms;
        }
        self.total_decode_ms += rep.decode_ms;
    }
}

fn log_lane_report(rep: &LaneReport) {
    eprintln!(
        "[q4-batch-spec] pair={} lane={} id={:?} prompt={} generated={} ttft_ms={:.3} prefill_tok_s={:.2} decode_ms={:.3} decode_tok_s={:.2} decode_cycles={} ms_per_cycle={:.3} al={:.3} draft_acc={}/{} target_ms={:.3} draft_ms={:.3} eos={}",
        rep.pair,
        rep.lane,
        rep.id,
        rep.prompt_tokens,
        rep.generated.len(),
        rep.ttft_ms,
        rep.prefill_tok_s,
        rep.decode_ms,
        rep.decode_tok_s,
        rep.decode_cycles,
        rep.ms_per_cycle,
        rep.al,
        rep.draft_accepted,
        rep.drafted,
        rep.target_ms,
        rep.draft_ms,
        rep.stopped_by_eos,
    );
}

fn log_aggregate(stats: &AggregateStats, wall_ms: f64) {
    let wall_s = (wall_ms / 1000.0).max(1e-9);
    let gen_tps = stats.total_gen_tok as f64 / wall_s;
    let total_tps = (stats.total_prompt_tok + stats.total_gen_tok) as f64 / wall_s;
    let ms_per_cycle = if stats.total_cycles > 0 {
        wall_ms / stats.total_cycles as f64
    } else {
        0.0
    };
    let avg_ttft = if stats.completed > 0 {
        stats.ttft_sum_ms / stats.completed as f64
    } else {
        0.0
    };
    let agg_al = if stats.total_lane_decode_cycles > 0 {
        stats.total_decode_tok as f64 / stats.total_lane_decode_cycles as f64
    } else {
        0.0
    };
    let avg_target_ms = if stats.total_cycles > 0 {
        stats.total_target_ms / stats.total_cycles as f64
    } else {
        0.0
    };
    let total_dcalls = stats.draft_calls + stats.draft_context_calls;
    let avg_draft_ms = if total_dcalls > 0 {
        stats.total_draft_ms / total_dcalls as f64
    } else {
        0.0
    };
    eprintln!(
        "[q4-batch-spec] DONE: completed={} pairs={} cycles={} (verify4={} single1={}) ms_per_cycle={:.3} avg_ttft_ms={:.3} (min={:.3} max={:.3}) al={:.3} draft_acc={}/{} target_ms={:.3} ({:.3} ms/cycle) draft_ms={:.3} ({:.3} ms/call calls={} ctx={}) prompt_tok={} gen_tok={} wall_ms={:.2} gen_tps={:.2} total_tps={:.2}",
        stats.completed,
        stats.pairs,
        stats.total_cycles,
        stats.verify4_cycles,
        stats.single1_cycles,
        ms_per_cycle,
        avg_ttft,
        stats.ttft_min_ms,
        stats.ttft_max_ms,
        agg_al,
        stats.total_draft_accepted,
        stats.total_drafted,
        stats.total_target_ms,
        avg_target_ms,
        stats.total_draft_ms,
        avg_draft_ms,
        stats.draft_calls,
        stats.draft_context_calls,
        stats.total_prompt_tok,
        stats.total_gen_tok,
        wall_ms,
        gen_tps,
        total_tps,
    );
}

fn decode_i32s(bytes: &[u8]) -> Result<Vec<i32>> {
    let (chunks, rem) = bytes.as_chunks::<4>();
    if !rem.is_empty() {
        return Err("truncated i32 readback".into());
    }
    Ok(chunks.iter().copied().map(i32::from_le_bytes).collect())
}

// TODO(rusty-bends-overhaul): every owned drafter and panel program is released before
// session close, preserving all teardown errors without short-circuiting later releases.
pub(super) fn release_runner_resources<S, D, P>(
    session: &mut S,
    drafter: Option<D>,
    single_panel: Option<P>,
    verify_panel: Option<P>,
    release_drafter: impl FnOnce(D, &mut S) -> Result<()>,
    mut release_panel: impl FnMut(P, &mut S) -> Result<()>,
) -> Vec<String> {
    let mut errs = Vec::new();
    if let Some(df) = drafter {
        if let Err(e) = release_drafter(df, session) {
            errs.push(format!("drafter release: {e}"));
        }
    }
    if let Some(sp) = single_panel {
        if let Err(e) = release_panel(sp, session) {
            errs.push(format!("single panel release: {e}"));
        }
    }
    if let Some(vp) = verify_panel {
        if let Err(e) = release_panel(vp, session) {
            errs.push(format!("verify panel release: {e}"));
        }
    }
    errs
}

/// Owned B=2 K=3 Direct-SCAL runner holding both target panels and the shared-weight drafter.
struct Q4B2SpecRunner {
    verify_panel: Option<TwoSlotPanel>,
    single_panel: Option<TwoSlotPanel>,
    drafter: Option<BatchedDrafter>,
    draft_plans: BatchedPlans,
    target_state: TwoSlotState,
    buf: Buffers,
    ple: HostPle,
    eos_ids: Vec<i32>,
    zero_chunk: Vec<u8>,
    needs_pair_reset: bool,
    // Drop `session` before `live`, `_guard`, and `lease` on all paths.
    session: DagSession,
    live: LiveReporter,
    _guard: super::super::super::super::device::Exclusive,
    lease: Lease,
}

impl Q4B2SpecRunner {
    fn open(cfg: &ValidatedCli, im_end: Option<i32>) -> std::result::Result<Self, String> {
        let mut spec = crate::engine::model_spec(&cfg.model_dir)?;
        spec.moe_routed = true;

        // Offline planning + SHA-384 kernel ELF authentication BEFORE opening the card.
        let plan = B2SpecPlan::build(&spec, &cfg.draft_model, &cfg.kernels_dir)
            .map_err(|e| format!("q4 B=2 spec offline plan: {e}"))?;
        let target_libs = plan
            .audit_target(&cfg.kernels_dir)
            .map_err(|e| format!("q4 B=2 spec target kernel auth: {e}"))?;

        let h6_bytes = load_h6(&cfg.h6_path)?;
        let coeffs = super::super::verify_h6(&h6_bytes)?;
        let store =
            SafetensorsStore::open(&cfg.model_dir).map_err(|e| format!("open safetensors: {e}"))?;
        let ple = open_ple(&cfg.model_dir, &store, &spec)?;

        if std::fs::read_to_string("/proc/self/maps")
            .map_err(|e| format!("read /proc/self/maps: {e}"))?
            .contains("libSynapse.so")
        {
            return Err("libSynapse.so mapped before Direct-SCAL B=2 open".into());
        }

        let firmware = firmware()?;
        let (_guard, lease) = Lease::acquire_for(None).map_err(|e| e.to_string())?;
        let live = LiveReporter::for_active_device(&cfg.model_dir);
        live.set_phase("loading", "opening Direct-SCAL B2 DFlash2");
        plan.report.log_plan();
        plan.report.publish_live(&live);

        let mut session = open_compact_session(firmware, plan.config, &lease, &crate::engine::insight::direct::VerifiedArcs::default())?;
        let mut verify_panel: Option<TwoSlotPanel> = None;
        let mut single_panel: Option<TwoSlotPanel> = None;
        let mut drafter: Option<BatchedDrafter> = None;

        let init = (|| -> Result<(Buffers, BatchedPlans)> {
            lease.before_program()?;
            session.install_h6(&coeffs)?;
            if !session.has_compact_mme() {
                return Err("B=2 speculative runner requires Compact MME firmware".into());
            }

            let dmem = plan.draft.memory();
            let layout = plan.two_slot.layout();
            eprintln!(
                "[q4-batch-spec] layout ready: lanes={LANES} max_ctx={MAX_CTX} draft_k=3 HBM={:.2} GiB (target={:.2} GiB, draft={:.2} GiB, reserve={:.1} MiB)",
                plan.planned_total as f64 / (1u64 << 30) as f64,
                (layout.bytes() + plan.two_slot.scratch_bytes + plan.two_slot.id_line_bytes) as f64
                    / (1u64 << 30) as f64,
                dmem.total_bytes()? as f64 / (1u64 << 30) as f64,
                RESERVE_BYTES as f64 / (1u64 << 20) as f64,
            );

            let buf = Buffers {
                model: session.alloc_hbm(layout.bytes())?,
                scratch: session.alloc_hbm(plan.two_slot.scratch_bytes)?,
                ids: session.alloc_hbm(plan.two_slot.id_line_bytes)?,
                sram: None,
            };

            let B2SpecPlan {
                two_slot, draft, ..
            } = plan;
            let TwoSlotPlans { verify, single, .. } = two_slot;

            let vp =
                TwoSlotPanel::build(&mut session, &lease, buf, verify, &target_libs.verify, None)?;
            verify_panel = Some(vp);
            super::plan::verify_verify4_panel_single_program(verify_panel.as_ref().unwrap())?;
            let sp =
                TwoSlotPanel::build(&mut session, &lease, buf, single, &target_libs.single, None)?;
            single_panel = Some(sp);

            let v_plan = &verify_panel.as_ref().unwrap().plan;
            let v_bindings = v_plan.bind(buf.model.span(), buf.scratch.span())?;
            let b2_taps = TargetTapSources::from_rows_bindings(&v_bindings, B2_K3_TOTAL_ROWS)?;
            super::plan::verify_verify4_taps_and_single_section(
                v_plan,
                buf.model.span(),
                buf.scratch.span(),
                buf.ids.span(),
                verify_panel.as_ref().unwrap().routes_span(),
                b2_taps,
            )?;
            let df = draft.prepare(
                &mut session,
                &lease,
                b2_taps,
                BatchHandoff::Owned,
            )?;
            drafter = Some(df);
            verify_span_disjointness(
                [buf.model.span(), buf.scratch.span(), buf.ids.span()],
                drafter.as_ref().unwrap().resident_buffers().map(|b| b.span()),
                b2_taps,
            )?;

            eprintln!(
                "[q4-batch-spec] panels ready: Verify4 (sections={}) + Single1 (sections={}) + DFlash2 B2 K3 (free_pages={})",
                verify_panel.as_ref().unwrap().programs[0].len(),
                single_panel.as_ref().unwrap().programs[0].len(),
                session.free_command_pages(),
            );

            let t_up = Instant::now();
            live.set_phase("loading", "uploading Direct-SCAL B2 target weights");
            packed::upload(
                v_plan,
                &v_bindings,
                &store,
                &spec,
                &mut session,
                buf.model,
                &lease,
                &live,
            )?;
            let target_up_s = t_up.elapsed().as_secs_f64();

            // Zero target mutable tail after weights (KV, recurrent rings, checkpoints, step I/O).
            let mut off = v_plan.layout.weights;
            let zeros = vec![0u8; 8 << 20];
            while off < v_plan.layout.bytes() {
                lease.before_program()?;
                let len = (v_plan.layout.bytes() - off).min(zeros.len() as u64);
                session.upload_range(buf.model, off, &zeros[..len as usize])?;
                off += len;
            }

            let t_df = Instant::now();
            live.set_phase("loading", "uploading Direct-SCAL B2 DFlash2 weights");
            draft.load_weights(
                &mut session,
                &lease,
                drafter.as_mut().unwrap(),
                &spec,
                &store,
            )?;
            let draft_up_s = t_df.elapsed().as_secs_f64();
            eprintln!(
                "[q4-batch-spec] weights uploaded: target={target_up_s:.2}s draft={draft_up_s:.2}s"
            );

            verify_panel.as_ref().unwrap().verify(&mut session)?;
            single_panel.as_ref().unwrap().verify(&mut session)?;
            drafter.as_ref().unwrap().verify(&mut session, &lease)?;
            Ok((buf, draft))
        })();

        match init {
            Ok((buf, draft_plans)) => {
                live.set_phase("idle", "Direct-SCAL B2 DFlash2 ready");
                let mut eos_ids = spec.eos_token_ids.clone();
                if let Some(id) = im_end {
                    if !eos_ids.contains(&id) {
                        eos_ids.push(id);
                    }
                }
                Ok(Self {
                    verify_panel,
                    single_panel,
                    drafter,
                    draft_plans,
                    target_state: TwoSlotState::new(),
                    buf,
                    ple,
                    eos_ids,
                    zero_chunk: vec![0u8; 2 << 20],
                    needs_pair_reset: false,
                    session,
                    live,
                    _guard,
                    lease,
                })
            }
            Err(e) => {
                live.set_phase(
                    "closing",
                    "releasing Direct-SCAL B2 DFlash2 after load error",
                );
                let mut teardown = release_runner_resources(
                    &mut session,
                    drafter.take(),
                    single_panel.take(),
                    verify_panel.take(),
                    BatchedDrafter::release,
                    TwoSlotPanel::release,
                );
                if let Err(te) = session.close() {
                    teardown.push(format!("session close: {te}"));
                }
                if teardown.is_empty() {
                    Err(format!("q4 B=2 spec open: {e}"))
                } else {
                    Err(format!(
                        "q4 B=2 spec open: {e}; teardown failed: {}",
                        teardown.join("; ")
                    ))
                }
            }
        }
    }

    fn reset_target_slot(&mut self, slot: usize) -> Result<()> {
        let odd = self.target_state.odd();
        let vp = self.verify_panel.as_ref().ok_or("missing verify panel")?;
        let layout_weights = vp.plan.layout.weights;
        let model_span = self.buf.model.span();
        let spans = vp.bind(self.buf)?.slot_reset_spans(slot, odd)?;
        for sp in spans {
            if !model_span.contains(sp) || sp.address() < model_span.address() + layout_weights {
                return Err(format!("invalid target reset span for slot {slot}").into());
            }
            let mut done = 0u64;
            let base = sp.address() - model_span.address();
            while done < sp.bytes() {
                self.lease.before_program()?;
                let chunk = (sp.bytes() - done).min(self.zero_chunk.len() as u64);
                self.session.upload_range(
                    self.buf.model,
                    base + done,
                    &self.zero_chunk[..chunk as usize],
                )?;
                done += chunk;
            }
        }
        Ok(())
    }

    fn run_pair(
        &mut self,
        pair_idx: usize,
        reqs: [SpecRequest; LANES],
        stop_on_eos: bool,
        stats: &mut AggregateStats,
        mut out_file: Option<&mut File>,
    ) -> Result<()> {
        // The clock covers the lane reset, as in the K=0 batch.
        let pair_start = Instant::now();
        if self.needs_pair_reset {
            for slot in 0..LANES {
                self.reset_target_slot(slot)?;
                let df = self.drafter.as_mut().ok_or("missing drafter")?;
                df.reset_lane(
                    &mut self.session,
                    &self.lease,
                    self.draft_plans.checkpoint(),
                    slot,
                    0,
                )?;
            }
        }
        self.needs_pair_reset = true;

        for slot in 0..LANES {
            self.target_state.admit_fresh(slot)?;
            self.live
                .begin_lane(slot, reqs[slot].prompt.len() as u64, METHOD_TAG, slot == 0);
        }

        let mut driver = PairDriver::new(pair_idx, reqs, stop_on_eos, self.eos_ids.clone())?;
        let mut ple_ctxs = [
            PleContext::new(&self.ple.cfg),
            PleContext::new(&self.ple.cfg),
        ];
        let idle_ple = PleContext::new(&self.ple.cfg);
        self.live.lane_view(&driver.lane_views());

        loop {
            let drafter_pos = {
                let df = self.drafter.as_ref().ok_or("missing drafter")?;
                [df.lane_state(0)?.pos, df.lane_state(1)?.pos]
            };
            let Some(plan) = driver.plan_step(&self.target_state, drafter_pos)? else {
                break;
            };

            // Apply any required drafter lane resets (resuming after `Single1` or parked wrap).
            for (slot, floor) in plan.drafter_resets.into_iter().enumerate() {
                if let Some(floor) = floor {
                    let df = self.drafter.as_mut().ok_or("missing drafter")?;
                    df.reset_lane(
                        &mut self.session,
                        &self.lease,
                        self.draft_plans.checkpoint(),
                        slot,
                        floor,
                    )?;
                }
            }

            let step = plan.step;
            let total_rows = step.total_rows() as usize;
            let staging = self
                .target_state
                .stage_step(step, [&plan.input_ids[0], &plan.input_ids[1]])?;

            let mut ple_bytes = vec![0u8; 2 * HIDDEN * total_rows];
            let ple_inputs: Vec<(&PleContext, &[i32])> = (0..LANES)
                .map(|j| {
                    let ctx = if matches!(plan.roles[j], SlotRole::Idle) {
                        &idle_ple
                    } else {
                        &ple_ctxs[j]
                    };
                    (ctx, plan.input_ids[j].as_slice())
                })
                .collect();
            self.ple.tables[0]
                .1
                .lookup_batch_bf16_bytes(&ple_inputs, &mut ple_bytes)?;
            super::super::super::super::finite(&[&ple_bytes])?;

            let odd = self.target_state.odd();
            let panel = match step {
                TwoSlotStep::Verify4 => {
                    let vp = self.verify_panel.as_ref().ok_or("missing verify panel")?;
                    super::plan::verify_verify4_panel_single_program(vp)?;
                    vp
                }
                TwoSlotStep::Single1 => self.single_panel.as_ref().ok_or("missing single panel")?,
            };
            let bindings = panel.bind(self.buf)?;

            self.lease.before_program()?;
            self.buf.put(
                &mut self.session,
                bindings.tensor("L1_ple_emb", odd)?,
                &ple_bytes,
            )?;
            self.session
                .upload_range(self.buf.ids, 0, &staging.id_lines)?;
            for j in 0..LANES {
                let inp = bindings.slot_inputs(j, odd)?;
                self.buf
                    .put(&mut self.session, inp.ids, &staging.slots[j].ids)?;
                self.buf
                    .put(&mut self.session, inp.cursor, &staging.slots[j].cursor)?;
                self.buf
                    .put(&mut self.session, inp.a_in, &staging.slots[j].a_in)?;
                self.buf
                    .put(&mut self.session, inp.rp_first, &staging.slots[j].rp_first)?;
            }

            let t_target = Instant::now();
            for part in &panel.programs[usize::from(odd)] {
                self.lease.before_program()?;
                let r = self.session.run(&part.program)?;
                if r.mme_passthrough != part.stock
                    || !rows::counters(
                        panel.widths,
                        part.batches,
                        r.mme_patched.into(),
                        r.mme_skipped.into(),
                    )
                {
                    return Err(format!(
                        "Q4 B2 spec {:?} routing mismatch {}/{}/{} expected stock={}",
                        step, r.mme_patched, r.mme_skipped, r.mme_passthrough, part.stock
                    )
                    .into());
                }
            }
            let step_target_ms = t_target.elapsed().as_secs_f64() * 1000.0;
            stats.total_cycles += 1;
            stats.total_target_ms += step_target_ms;
            match step {
                TwoSlotStep::Verify4 => stats.verify4_cycles += 1,
                TwoSlotStep::Single1 => stats.single1_cycles += 1,
            }

            let mut tok_bufs: [Vec<i32>; LANES] = [Vec::new(), Vec::new()];
            for j in 0..LANES {
                if matches!(plan.roles[j], SlotRole::Idle) {
                    continue;
                }
                let out = bindings.slot_outputs(j, odd)?;
                let raw_toks = self.buf.read(&mut self.session, out.tokens)?;
                tok_bufs[j] = decode_i32s(&raw_toks)?;
                if plan.check_device_accept[j] {
                    let dev_a = decode_i32s(&self.buf.read(&mut self.session, out.a_out)?)?;
                    let dev_c = decode_i32s(&self.buf.read(&mut self.session, out.cursor_out)?)?;
                    let dev_e = decode_i32s(&self.buf.read(&mut self.session, out.emitted)?)?;
                    if dev_a.len() != 1 || dev_c.len() != 1 {
                        return Err("truncated accept_t scalar readback".into());
                    }
                    verify_device_accept(
                        &plan.input_ids[j],
                        &tok_bufs[j],
                        self.target_state.slot(j)?.cursor,
                        dev_a[0],
                        dev_c[0],
                        &dev_e,
                    )?;
                }
            }

            let (cur_dpos, cur_dfloor) = {
                let df = self.drafter.as_ref().ok_or("missing drafter")?;
                let s0 = df.lane_state(0)?;
                let s1 = df.lane_state(1)?;
                ([s0.pos, s1.pos], [s0.floor, s1.floor])
            };
            let now_ms = pair_start.elapsed().as_secs_f64() * 1000.0;
            let post = driver.apply_target(
                &plan,
                &self.target_state,
                [&tok_bufs[0], &tok_bufs[1]],
                cur_dpos,
                cur_dfloor,
                step_target_ms,
                now_ms,
            )?;

            // Advance PLE strictly by committed rows only (never rejected/padded suffix).
            for j in 0..LANES {
                if !post.ple_advance[j].is_empty() {
                    ple_ctxs[j].advance(&post.ple_advance[j]);
                }
                if matches!(plan.roles[j], SlotRole::Prefill { .. }) {
                    self.live.select_prefill_lane(j);
                    self.live.prefill_progress(post.new_cursor[j] as u64);
                }
                if let Some(ttft) = post.first_token_ttft[j] {
                    self.live.lane_first(ttft);
                }
            }

            // Run shared-weight B=2 drafter immediately while Verify4 taps remain intact in scratch.
            if let Some(ref d_inputs) = post.drafter_inputs {
                let ctx_only = post.drafter_action == DrafterAction::Context;
                let df = self.drafter.as_mut().ok_or("missing drafter")?;
                let t_df = Instant::now();
                let outputs = df.run_b2_step(
                    &mut self.session,
                    &self.lease,
                    [&d_inputs[0], &d_inputs[1]],
                    ctx_only,
                )?;
                let step_draft_ms = t_df.elapsed().as_secs_f64() * 1000.0;
                stats.total_draft_ms += step_draft_ms;
                if ctx_only {
                    stats.draft_context_calls += 1;
                } else {
                    stats.draft_calls += 1;
                }
                driver.apply_drafter(&post, outputs, step_draft_ms)?;
            }

            if post.step_decode_tokens > 0 {
                self.live.step(
                    post.step_decode_tokens,
                    post.step_drafted,
                    post.step_draft_accepted,
                );
            }

            let dones = driver.commit_target(&mut self.target_state, &plan, &post)?;
            if post.step_decode_tokens > 0
                || post.first_token_ttft.iter().any(Option::is_some)
                || !dones.is_empty()
            {
                self.live.lane_view(&driver.lane_views());
            }
            for rep in dones {
                stats.record_lane(&rep);
                log_lane_report(&rep);
                if let Some(f) = out_file.as_deref_mut() {
                    write_jsonl_result(
                        f,
                        &rep.id,
                        rep.prompt_tokens,
                        &rep.generated,
                        rep.stopped_by_eos,
                    )?;
                }
            }
        }

        stats.pairs += 1;
        self.live.end_request();
        Ok(())
    }

    fn close(mut self) -> Result<()> {
        self.live
            .set_phase("closing", "releasing Direct-SCAL B2 DFlash2");
        let mut errs = release_runner_resources(
            &mut self.session,
            self.drafter.take(),
            self.single_panel.take(),
            self.verify_panel.take(),
            BatchedDrafter::release,
            TwoSlotPanel::release,
        );
        if let Err(e) = self.session.close() {
            errs.push(format!("session close: {e}"));
        }
        if errs.is_empty() {
            Ok(())
        } else {
            Err(errs.join("; ").into())
        }
    }
}

pub(super) fn run(args: SpecCliArgs) -> std::result::Result<(), String> {
    let cfg = validate_cli(args)?;
    let mut reqs: Vec<SpecRequest> = Vec::new();
    if let Some(ref p) = cfg.prompts_path {
        let f = File::open(p).map_err(|e| format!("open {}: {e}", p.display()))?;
        for (idx, line) in BufReader::new(f).lines().enumerate() {
            let line = line.map_err(|e| e.to_string())?;
            if line.trim().is_empty() {
                continue;
            }
            reqs.push(parse_spec_jsonl_line(&line, idx, cfg.max_new)?);
        }
    } else {
        for r in 0..LANES {
            reqs.push(SpecRequest {
                id: format!("bench_{r}"),
                prompt: DEFAULT_BENCH_PROMPT.to_vec(),
                max_new: cfg.max_new,
            });
        }
    }
    validate_requests(&reqs)?;

    let im_end = if cfg.stop_on_eos {
        crate::model_text::ModelText::open(&cfg.model_dir)?
            .tokenizer()?
            .token_id("<|im_end|>")
    } else {
        None
    };

    // The caller holds `crate::signals::run_direct_command` around this whole run.
    (|| -> std::result::Result<(), String> {
        let mut runner = Q4B2SpecRunner::open(&cfg, im_end)?;
        let mut stats = AggregateStats::default();
        let mut pair_idx = 0usize;
        let run_res = (|| -> Result<f64> {
            let mut out_file = match cfg.out_path {
                Some(ref p) => Some(
                    OpenOptions::new()
                        .create(true)
                        .write(true)
                        .truncate(true)
                        .open(p)
                        .map_err(|e| format!("create {}: {e}", p.display()))?,
                ),
                None => None,
            };
            let t0 = Instant::now();
            let mut iter = reqs.into_iter();
            while let (Some(r0), Some(r1)) = (iter.next(), iter.next()) {
                runner.run_pair(
                    pair_idx,
                    [r0, r1],
                    cfg.stop_on_eos,
                    &mut stats,
                    out_file.as_mut(),
                )?;
                pair_idx += 1;
            }
            Ok(t0.elapsed().as_secs_f64() * 1000.0)
        })();
        if run_res.is_err() {
            let status = if crate::signals::term_requested() {
                "cancelled"
            } else {
                "error"
            };
            runner.live.end_request_with(status);
        }
        let close_res = runner.close();
        let elapsed_ms = match (run_res, close_res) {
            (Ok(ms), Ok(())) => ms,
            (Err(run), Err(close)) => return Err(format!("{run}; close: {close}")),
            (Err(e), _) | (_, Err(e)) => return Err(e.to_string()),
        };
        log_aggregate(&stats, elapsed_ms);
        Ok(())
    })()
}

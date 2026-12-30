//! One row through the model, for prompts and replies of the one-row schedule.
//!
//! T=1 prefill and decode use exactly the same resident layer plans. The
//! prediction head runs only on the last prompt row and generated rows.
use super::super::resident::{GROUPS, LAYERS, STOCK_WDS, TOKEN_WDS, WIDTH};
use super::super::v5::head;
use super::*;
use crate::engine::qwen4::pick::Picker;
#[cfg(feature = "rapid-family")]
pub(crate) mod rapid;
use crate::{core::budget::SequenceBudget, engine::qwen4_ple::PleContext, live_profile::{part, Phase}};
use g2cf_exec::runtime::dag::RunReport;

fn valid_id(id: i32) -> bool {
    (0..VOCAB as i32).contains(&id)
}

// TODO(rusty-bends-overhaul): Prompt, forced and predicted IDs are in the
// embedding table. The configured cursor limit and invalid IDs never reach device code.
pub(in crate::engine::qwen4::direct) fn admit(prompt: &[i32], p: &GenParams) -> Reply<SequenceBudget> {
    admit_at(prompt, p, KV_CHUNK)
}

pub(in crate::engine) fn admit_at(prompt: &[i32], p: &GenParams, limit: u64) -> Reply<SequenceBudget> {
    if prompt.is_empty()
        || !prompt
            .iter()
            .chain(p.force_tokens.iter().flatten())
            .all(|&id| valid_id(id))
    {
        return Err("direct Qwen4 needs nonempty input and token IDs in 0..248320".into());
    }
    if p.spec_k.is_some_and(|k| k != 0)
        || p.force_draft_k.is_some()
        || p.steer.is_some()
        || p.ghost.is_some()
    {
        return Err("direct Qwen4 supports BF16 K=0 text without steering or ghost drafts".into());
    }
    super::validate_sampler(p)?;
    SequenceBudget::admit(prompt.len() as u64, Some(p.max_new), limit)
        .map_err(|e| format!("direct Qwen4 sequence budget: {e:?}"))
}

#[derive(Default)]
struct Timing {
    observation: Option<crate::engine::insight::direct::observer::Reports>,
    token: bool,
    trace: profile::Trace,
    programs: u64,
    elapsed: Duration,
    drain: Duration,
    bell: Duration,
}

impl Timing {
    fn add(&mut self, reports: &[RunReport], elapsed: Duration, predict: bool) -> Result<()> {
        // TODO(rusty-bends-overhaul): Each row patches every routed WD of
        // both bodies once and passes every stock WD through, whether the
        // groups run as separate programs or joined.
        let routed = 16 * WIDTH as u32;
        let groups = GROUPS + usize::from(predict);
        let expect: Vec<(u32, u32)> = if self.token {
            let stock = TOKEN_WDS[..groups].iter().sum();
            vec![(routed * GROUPS as u32, stock)]
        } else {
            (0..groups)
                .map(|i| (if i < GROUPS { routed } else { 0 }, STOCK_WDS[i]))
                .collect()
        };
        if reports.len() != expect.len() {
            return Err("missing direct program".into());
        }
        for (i, (r, (routed, stock))) in reports.iter().zip(expect).enumerate() {
            if r.mme_patched != routed || r.mme_skipped != 0 || r.mme_passthrough != stock {
                return Err(Failed::step_refused(format!(
                    "invalid direct routing at program {i}: {} patched, {} skipped, {} stock",
                    r.mme_patched, r.mme_skipped, r.mme_passthrough
                ))
                .into());
            }
            if let Some(stats) = &mut self.observation {
                stats.add(r);
            }
            self.bell += r.doorbell;
            self.drain += r.submit_to_drain;
        }
        self.elapsed += elapsed;
        self.programs += reports.len() as u64;
        Ok(())
    }
}

struct Row {
    buffer: ResidentBuffer,
    offset: u64,
    bytes: u64,
}
// TODO(rusty-bends-overhaul): A Direct export is wholly within the named
// field on this parity. An offset cannot wrap into a neighbouring field.
fn export_offset(base: u64, bytes: u64, offset: u64, count: u64) -> Result<u64> {
    if count == 0 || offset > bytes || count > bytes - offset {
        return Err("invalid Direct prefill read extent".into());
    }
    let start = base
        .checked_add(offset)
        .ok_or("Direct prefill offset overflow")?;
    start
        .checked_add(count)
        .ok_or("Direct prefill end overflow")?;
    Ok(start)
}

impl Row {
    fn upload(&self, session: &mut DagSession, bytes: &[u8]) -> Result<()> {
        if bytes.len() as u64 != self.bytes {
            return Err("invalid direct row upload".into());
        }
        session.upload_range(self.buffer, self.offset, bytes)
    }
    fn read(&self, session: &mut DagSession) -> Result<Vec<u8>> {
        session.download_range(self.buffer, self.offset, self.bytes)
    }
}

impl Model<'_> {
    // TODO(rusty-bends-overhaul): Every host transfer targets only the named
    // subspan of the current owner's data slab, disjoint from command pages.
    fn row(&self, name: &str) -> Result<Row> {
        self.slot(name, false)
    }
    fn slot(&self, name: &str, parity: bool) -> Result<Row> {
        let span = self
            .plan
            .bind_storage(self.hbm.span())?
            .tensor(name, parity)?;
        let buffer = if self.sram.span().contains(span) {
            self.sram
        } else if self.hbm.span().contains(span) {
            self.hbm
        } else {
            return Err(format!("unowned span {name}").into());
        };
        Ok(Row {
            buffer,
            offset: span.address() - buffer.address(),
            bytes: span.bytes(),
        })
    }
    pub(super) fn verify_environment(&self, session: &mut DagSession) -> Result<()> {
        self.lease.verify()?;
        if std::fs::read_to_string("/proc/self/maps")?.contains("libSynapse.so") {
            return Err("unexpected Synapse mapping during direct decode".into());
        }
        if self.row("zero_slot")?.read(session)? != [0; 4] {
            return Err("direct state slot must be zero".into());
        }
        if let Some(shortlist) = &self.shortlist {
            shortlist.verify(session)?;
        }
        Ok(())
    }

    fn reset(&self, session: &mut DagSession) -> Result<()> {
        // The tail contains caches, both state parities, checkpoints and I/O.
        // Never clear or reload the weight prefix between requests.
        let mut off = self.plan.storage.weights;
        let zeros = vec![0; 8 << 20];
        while off < self.hbm.bytes() {
            self.lease.verify()?;
            let len = (self.hbm.bytes() - off).min(zeros.len() as u64);
            session.upload_range(self.hbm, off, &zeros[..len as usize])?;
            off += len;
        }
        self.verify_environment(session)
    }

    fn step(
        &self,
        session: &mut DagSession,
        ctx: &mut PleContext,
        position: usize,
        id: i32,
        predict: bool,
        timing: &mut Timing,
        observer: Option<&crate::engine::insight::direct::observer::Observer>,
    ) -> Result<()> {
        let preparing = observer.map(|_| Instant::now());
        self.lease.verify()?;
        if position >= KV_CHUNK as usize || !valid_id(id) {
            return Err("invalid direct Qwen4 cursor or token".into());
        }
        let mut ple = [0; 2 * HIDDEN];
        self.ple.tables[0]
            .1
            .lookup_bf16_bytes(ctx, &[id], &mut ple)?;
        super::super::finite(&[&ple])?;
        let uploading = preparing.map(|_| Instant::now());
        self.row("L1_ple_emb")?.upload(session, &ple)?;
        self.row("ids")?.upload(session, &id.to_le_bytes())?;
        self.row("cursor")?
            .upload(session, &(position as i32).to_le_bytes())?;
        if let (Some(stats), Some(begin), Some(upload)) = (&mut timing.observation, preparing, uploading) {
            stats.prepare += upload.duration_since(begin);
            stats.upload += upload.elapsed();
        }
        let jobs: Vec<_> = self.programs.sequence(position % 2 != 0, predict).collect();
        // PLE, IDs and cursor live outside the route arena. Keep the
        // previous observation valid through all three input uploads.
        if let Some(obs) = observer { obs.invalidate(None); }
        let (reports, elapsed) = timing.trace.submit(session, &jobs, self.streamed)?;
        timing.add(&reports, elapsed, predict)?;
        if let Some(obs) = observer { obs.sample(None, 1, false); }
        ctx.advance(&[id]);
        Ok(())
    }

    // TODO(rusty-bends-overhaul): only the complete, single-assignment
    // token program retains the head input after the final drain.
    fn read_hidden(&self, session: &mut DagSession) -> Result<Vec<u8>> {
        let mut tiles = self
            .plan
            .tiles
            .iter()
            .filter(|t| t.node == "logits_gemm" && t.column == 0);
        let t = tiles.next().ok_or("missing Direct readout tile")?;
        let base = self.sram.span();
        if !self.programs.token()
            || tiles.next().is_some()
            || t.second.is_some()
            || t.routed_slot.is_some()
            || t.input.overlaps(t.output)
            || !base.contains(t.input)
            || t.input.bytes() != 2 * HIDDEN as u64
        {
            return Err("invalid Direct readout span".into());
        }
        session.download_range(
            self.sram,
            t.input.address() - base.address(),
            t.input.bytes(),
        )
    }

    fn emit(
        &self,
        session: &mut DagSession,
        params: &GenParams,
        report: &mut GenReport,
        picker: &mut Picker,
        capture: Option<&mut head::Capture>,
    ) -> Result<i32> {
        let token = self.row("tokens")?.read(session)?;
        let predicted = i32::from_le_bytes(token.try_into().map_err(|_| "invalid argmax output")?);
        if !valid_id(predicted) {
            return Err(format!("invalid direct argmax {predicted}").into());
        }
        let pos = report.generated_tokens.len();
        let forced = params.force_tokens.as_ref().and_then(|f| f.get(pos));
        let trace = forced.is_some() && self.verbose;
        let sample = params.temperature > 0.0 || params.host_picked();
        // Exact compact shortlist path: runs only when pinned objects are loaded and
        // the request belongs to the proven subset. Falls through to exact full-row
        // readback on any boundary tie, truncation, or uncertainty (`logits` stays live).
        if let Some(sl_dev) = self.shortlist.as_ref().filter(|_| !params.sample_check && capture.is_none()) {
            if sample
                && forced.is_none()
                && super::super::shortlist::eligible(params, VOCAB)
            {
                let rows = sl_dev.extract(session, self.lease, 1)?;
                let sl = &rows[0];
                let input = report.prompt_tokens + pos - 1;
                match super::super::shortlist::pick_from_shortlist(
                    params,
                    VOCAB as usize,
                    sl,
                    input as u64,
                )
                .map_err(PickRejected)?
                {
                    super::super::shortlist::ShortlistOutcome::Exact(res) => {
                        return Ok(super::super::super::record_pick(
                            params,
                            VOCAB,
                            pos,
                            res.token as i32,
                            None,
                            &mut report.forks,
                            false,
                        ));
                    }
                    super::super::shortlist::ShortlistOutcome::NonFinite => {
                        return Err(NotFinite.into());
                    }
                    super::super::shortlist::ShortlistOutcome::Fallback(_) => {}
                }
            }
        }
        let mut row = if sample
            || params.logprobs.is_some()
            || params.sample_check
            || forced.is_some()
            || capture.is_some()
        {
            let raw = self.row("logits")?.read(session)?;
            if raw.len() != VOCAB as usize * 2 {
                return Err("invalid direct logits extent".into());
            }
            super::super::finite(&[&raw]).map_err(|_| NotFinite)?;
            let values: Vec<_> = raw
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(u16::from_le_bytes)
                .collect();
            if params.sample_check || capture.is_some() {
                let mut top = 0;
                for (i, &v) in values.iter().enumerate().skip(1) {
                    if crate::fp8::bf16_to_f32(v) > crate::fp8::bf16_to_f32(values[top]) {
                        top = i;
                    }
                }
                report.sample_check_rows += 1;
                if top != predicted as usize {
                    return Err(format!(
                        "direct argmax disagrees at row {pos}: card {predicted}, host {top}"
                    )
                    .into());
                }
            }
            if let Some(c) = capture {
                c.push(predicted, &raw, &self.read_hidden(session)?)?;
            }
            Some(values)
        } else {
            None
        };
        // Check the device argmax against the original row before applying
        // any mask. The same input row keys the Wave and Direct samplers.
        let picked = if sample {
            let input = report.prompt_tokens + pos - 1;
            let values = row.as_deref_mut().ok_or("missing Direct sampling row")?;
            picker
                .pick(params, values, input as u64)
                .map_err(PickRejected)?
        } else {
            predicted
        };
        Ok(super::super::super::record_pick(
            params,
            VOCAB,
            pos,
            picked,
            row.as_deref(),
            &mut report.forks,
            trace,
        ))
    }

    pub(super) fn generate<const CAPTURE: bool>(
        &self,
        session: &mut DagSession,
        r: &Request,
        windows: &[ProfileWindow],
        request: u64,
        cache: &mut cache::Cache,
        mut taps: Option<&mut Taps>,
        mut decode_capture: Option<&mut crate::engine::insight::direct::decode_capture::Capture>,
    ) -> Result<GenReport> {
        let mut budget = admit(&r.prompt, &r.params)?;
        if let Some(taps) = taps.as_mut() {
            if let Some(observer) = taps.observer() {
                observer.begin(r.prompt.len());
            }
            taps.begin(0, r.params.insight.clone(), Default::default())?;
        }
        let mut capture = self.readout.map(|_| head::Capture::default());
        if capture.is_some()
            && (request != 0
                || !self.programs.token()
                || !matches!(budget.max_new(), 1..=128)
                || r.params.temperature != 0.0
                || r.params.host_picked()
                || r.params.force_tokens.is_some())
        {
            return Err(
                "readout capture requires one unforced greedy request of 1..128 tokens".into(),
            );
        }
        let mut picker = Picker::begin(&r.params, r.prompt.len());
        let mut report = GenReport {
            prompt_tokens: r.prompt.len(),
            method: if r.params.host_picked() || r.params.temperature > 0.0 {
                format!("K=0 BF16 Direct-SCAL host T={:.2}", r.params.temperature)
            } else {
                "K=0 BF16 Direct-SCAL greedy".into()
            },
            ..Default::default()
        };
        if self.resume.is_some() {
            report.method.push_str(" (restored prefill)");
        }
        self.live
            .begin_request(r.prompt.len() as u64, &report.method, "");
        let mut ctx = PleContext::new(&self.ple.cfg);
        let timing = |prefill| Timing {
            observation: self.programs.observer.is_some().then(Default::default),
            token: self.programs.token(),
            trace: profile::Trace::new(windows, request, prefill),
            ..Timing::default()
        };
        let mut prefill = timing(true);
        let mut decode = timing(false);
        let cancelled = || r.cancel.load(Ordering::Relaxed) || crate::signals::term_requested();
        let start = Instant::now();
        let reuse = cache.begin(session, r, self.lease)?;
        report.prefix_common = reuse.lcp;
        report.reused_tokens = reuse.resume;
        if reuse.resume == 0 {
            self.reset(session)?;
        } else {
            self.verify_environment(session)?;
            ctx.advance(&r.prompt[..reuse.resume as usize]);
            self.live.set_cached(reuse.resume);
        }
        if let Some(archive) = &self.resume {
            // TODO(rusty-bends-overhaul): The next input state is chosen by
            // the number of logical rows, independent of the source tile count.
            let odd = r.prompt.len() % 2 == 1;
            archive.restore(&r.prompt, |name, bytes| {
                self.lease.verify()?;
                self.slot(name, odd)?.upload(session, bytes)
            })?;
            ctx.advance(&r.prompt);
            report.reused_tokens = r.prompt.len() as u64;
            report.prefix_common = report.reused_tokens;
            self.live.set_cached(report.reused_tokens);
            if !budget.is_exhausted() && !cancelled() {
                self.lease.verify()?;
                self.programs.readout(session)?;
            }
        } else {
            for (position, &id) in r.prompt.iter().enumerate().skip(reuse.resume as usize) {
                if cancelled() {
                    report.stopped_by_cancel = true;
                    return Ok(report);
                }
                let last = position + 1 == r.prompt.len();
                self.step(
                    session,
                    &mut ctx,
                    position,
                    id,
                    last && !budget.is_exhausted() && self.save.is_none(),
                    &mut prefill,
                    None,
                )
                .map_err(|e| direct_close::located(format_args!("direct prefill {position}"), direct_close::reading(position + 1, e)))?;
                cache.capture(session, &reuse, position as u64 + 1, self.lease)?;
                self.live.prefill_progress(position as u64 + 1);
            }
            if let Some(archive) = &self.save {
                // Capture immediately after the body drains. Use the same
                // read-only normalization and head as an archive resume.
                let odd = r.prompt.len() % 2 == 1;
                archive.save_state(&r.prompt, |name, offset, dst| {
                    self.lease.verify()?;
                    let field = self.slot(name, odd)?;
                    let len = dst.len() as u64;
                    let start = export_offset(field.offset, field.bytes, offset as u64, len)?;
                    let data = session.download_range(field.buffer, start, len)?;
                    if data.len() != dst.len() {
                        return Err("short Direct prefill read".into());
                    }
                    dst.copy_from_slice(&data);
                    Ok(())
                })?;
                if !budget.is_exhausted() && !cancelled() {
                    self.lease.verify()?;
                    self.programs.readout(session)?;
                }
            }
        }
        let mut decode_start = None;
        while !budget.is_exhausted() {
            if cancelled() {
                report.stopped_by_cancel = true;
                break;
            }
            if let Some(&id) = report.generated_tokens.last() {
                let position = r.prompt.len() + report.generated_tokens.len() - 1;
                let observer = taps.as_deref_mut().and_then(Taps::observer);
                part(Phase::Verify);
                self.step(session, &mut ctx, position, id, true, &mut decode, observer.as_deref())
                    .map_err(|e| direct_close::located(format_args!("direct decode {position}"), e))?;
            }
            part(Phase::Readout);
            let reading = decode.observation.as_ref().map(|_| Instant::now());
            let next = self.emit(
                session,
                &r.params,
                &mut report,
                &mut picker,
                capture.as_mut(),
            )?;
            part(Phase::Other);
            if let Some(observer) = taps.as_deref_mut().and_then(Taps::observer) {
                if let (Some(begin), Some(stats)) = (reading, &mut decode.observation) {
                    if decode_start.is_some() {
                        stats.readout += begin.elapsed();
                    }
                }
                let (position, rows, stats) = if decode_start.is_none() {
                    let reused = report.reused_tokens as usize;
                    (reused, r.prompt.len().saturating_sub(reused) as u32, &mut prefill.observation)
                } else {
                    (r.prompt.len() + report.generated_tokens.len() - 1, 1, &mut decode.observation)
                };
                observer.commit(start.elapsed(), position, rows, 1, report.reused_tokens,
                    std::mem::take(stats.as_mut().ok_or("missing observer counters")?), Default::default());
            }
            if decode_start.is_none() {
                let now = Instant::now();
                decode_start = Some(now);
                self.live
                    .first_token(Some((now - start).as_secs_f64() * 1000.), 1);
            } else {
                // The first prediction is prefill. A subsequent step reads
                // generated token i and supplies its row, as on Wave.
                if CAPTURE {
                    if let Some(capture) = decode_capture.as_deref_mut() {
                        let pos = r.prompt.len() + report.generated_tokens.len() - 1;
                        let anchor = *report.generated_tokens.last().ok_or("Qwen4 capture has no decode anchor")?;
                        capture.step(session, TapStep { lane: 0, pos, width: 1, committed: 1, odd: false }, &[anchor], &[next], &[])?;
                    }
                }
                if let Some(taps) = taps.as_mut().filter(|_| r.params.insight.is_some()) {
                    self.lease.verify()?;
                    // Input row of the newest generated token: one committed row.
                    let pos = r.prompt.len() + report.generated_tokens.len() - 1;
                    taps.stage(session, TapStep { lane: 0, pos, width: 1, committed: 1, odd: false })?
                        .finish()?;
                }
                self.live
                    .step_with(1, 0, 0, readout::step_key(1, false), || {
                        readout::step(self.spec, KV_CHUNK, 1)
                    });
            }
            budget.record_emitted(1);
            report.generated_tokens.push(next);
            r.token(next)?;
            if r.params.stop_on_eos
                && (self.spec.eos_token_ids.contains(&next)
                    || r.params.extra_eos_ids.contains(&next))
            {
                report.stopped_by_eos = true;
                break;
            }
        }
        let end = Instant::now();
        let first = decode_start.unwrap_or(end);
        report.ttft_ms = (first - start).as_secs_f64() * 1000.;
        report.prefill_tok_s = (r.prompt.len() as u64 - report.reused_tokens) as f64 * 1000.
            / report.ttft_ms.max(1e-9);
        // A K=0 decode launch is one complete run_sequence. The first
        // prediction belongs to prefill. Report prepared programs separately.
        report.launches = report.generated_tokens.len().saturating_sub(1) as u64;
        let steps = report.launches as f64;
        if steps > 0. {
            report.decode_ms = (end - first).as_secs_f64() * 1000.;
            report.decode_tok_s = steps * 1000. / report.decode_ms.max(1e-9);
            report.ms_per_step = report.decode_ms / steps;
            report.tokens_per_launch = 1.;
            if self.verbose {
                let ms = |d: Duration| d.as_secs_f64() * 1000. / steps;
                crate::log_behind!(
                    "[gaudium] Direct-SCAL per decode row: sequence {:.4} ms, summed submit-to-drain {:.4} ms, doorbells {:.5} ms, {} programs, {} routed WDs per ARC",
                    ms(decode.elapsed),
                    ms(decode.drain),
                    ms(decode.bell),
                    decode.programs / report.launches,
                    LAYERS * 2 * super::super::EXPERTS
                );
            }
        }
        self.verify_environment(session)?;
        prefill.trace.finish()?;
        decode.trace.finish()?;
        if let (Some(path), Some(rows)) = (self.readout, capture) {
            if !report.stopped_by_cancel {
                rows.save(path, &report.generated_tokens)?;
            }
        }
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefill_reads_end_at_the_field_boundary() {
        assert_eq!(export_offset(4096, 1024, 512, 512).unwrap(), 4608);
        for (base, length, off, size) in [
            (4096, 1024, 513, 512),
            (0, 16, 0, 0),
            (0, 16, u64::MAX, 8),
            (u64::MAX - 7, 32, 8, 8),
            (u64::MAX - 7, 32, 0, 8),
        ] {
            assert!(export_offset(base, length, off, size).is_err());
        }
    }

    #[test]
    fn direct_bounds_precede_embedding_or_state_access() {
        let mut p = GenParams::default();
        assert!(admit(&[0, 248319], &p).is_ok());
        let edge = admit(&[1; 3967], &p).unwrap();
        assert_eq!(edge.max_new(), 1);
        for ids in [&[][..], &[-1], &[248320], &[1; 3968], &[1; 4097]] {
            assert!(admit(ids, &p).is_err());
        }
        p.force_tokens = Some(vec![248320]);
        assert!(admit(&[0], &p).is_err());
        p.force_tokens = None;
        p.temperature = 0.5;
        assert!(admit(&[0], &p).is_ok());
        p.temperature = f32::NAN;
        assert!(admit(&[0], &p).is_err());
        p.temperature = -1.0;
        assert!(admit(&[0], &p).is_err());
        p.temperature = 1.0;
        p.top_p = 1.01;
        assert!(admit(&[0], &p).is_err());
        p.top_p = 0.9;
        p.min_p = -0.01;
        assert!(admit(&[0], &p).is_err());
        p.min_p = 0.05;
        p.spec_k = Some(0);
        assert!(admit(&[0], &p).is_ok());
        p.spec_k = Some(1);
        assert!(admit(&[0], &p).is_err());
    }

    #[test]
    fn picker_rejections_cannot_be_confused_with_failed_device_checks() {
        let rejected: Box<dyn std::error::Error> = PickRejected("no token".into()).into();
        assert!(rejected.is::<PickRejected>());
        assert_eq!(rejected.to_string(), "no token");
        // Matching the message alone cannot permit another request.
        let failed: Box<dyn std::error::Error> = rejected.to_string().into();
        assert!(!failed.is::<PickRejected>() && !ends_alone(&*failed));
        // Scores that are not finite end the request alone too, but are told apart: its rows go.
        let unread: Box<dyn std::error::Error> = NotFinite.into();
        assert!(ends_alone(&*rejected) && ends_alone(&*unread) && !unread.is::<PickRejected>());
        assert!(!ends_alone(&*Box::<dyn std::error::Error>::from(unread.to_string())));
    }

    #[test]
    fn a_report_of_other_descriptors_refuses_the_step() {
        let mut timing = Timing { token: true, ..Default::default() };
        let why = timing.add(&[RunReport { sobs: [0; 8], compute_increments: 0, doorbell: Duration::ZERO, submit_to_drain: Duration::ZERO, mme_patched: 1, mme_skipped: 0, mme_passthrough: 0 }], Duration::ZERO, true).unwrap_err();
        assert_eq!(why.to_string(), "invalid direct routing at program 0: 1 patched, 0 skipped, 0 stock; nothing of that step is used, and the model loads again");
        assert!(Failed::from(why).closed_as_usual().is_ok());
    }

    #[test]
    fn skipped_or_missing_expert_work_is_fatal() {
        let mut rows = vec![
            RunReport {
                sobs: [0; 8],
                compute_increments: 1,
                doorbell: Duration::ZERO,
                submit_to_drain: Duration::ZERO,
                mme_patched: 16 * WIDTH as u32,
                mme_skipped: 0,
                mme_passthrough: 0
            };
            GROUPS
        ];
        for (i, r) in rows.iter_mut().enumerate() {
            r.mme_passthrough = STOCK_WDS[i];
        }
        let mut whole = rows[0];
        whole.mme_patched = 640;
        let mut token = Timing {
            token: true,
            ..Timing::default()
        };
        for (stock, predict) in [(693, false), (757, true)] {
            whole.mme_passthrough = stock + 80;
            assert!(token.add(&[whole], Duration::ZERO, predict).is_err());
            whole.mme_passthrough = stock;
            assert!(token.add(&[whole], Duration::ZERO, predict).is_ok());
            assert!(token.add(&[whole], Duration::ZERO, !predict).is_err());
            assert!(token.add(&[whole, whole], Duration::ZERO, predict).is_err());
        }
        assert!(token.add(&rows, Duration::ZERO, false).is_err());
        whole.mme_patched -= 1;
        whole.mme_skipped = 1;
        assert!(token.add(&[whole], Duration::ZERO, true).is_err());
        let mut timing = Timing::default();
        assert!(timing.add(&rows, Duration::ZERO, false).is_ok());
        assert!(timing.add(&rows, Duration::ZERO, true).is_err());
        rows[0].mme_passthrough -= 1;
        assert!(timing.add(&rows, Duration::ZERO, false).is_err());
        rows[0].mme_passthrough += 1;
        rows[1].mme_patched -= 1;
        rows[1].mme_skipped = 1;
        assert!(timing.add(&rows, Duration::ZERO, false).is_err());
    }
}

//! Records a device trace of the steps that `--profile-steps` names.
//!
//! Device boundaries for a single execution of each selected row. Trace
//! calls replace the usual submission, since replay would advance state twice.
use super::super::resident::Result;
use crate::synapse::profiler::ProfileWindow;
use g2cf_exec::runtime::dag::{DagSession, PreparedDag, RunReport, SequenceProfile};
use std::{
    fs::OpenOptions,
    io::{BufWriter, Write},
    time::{Duration, Instant},
};

#[derive(Default)]
pub(super) struct Trace {
    windows: Vec<ProfileWindow>,
    next: u64,
    rows: Vec<(u64, SequenceProfile)>,
}

fn includes(w: &ProfileWindow, step: u64) -> bool {
    (w.first..=w.last).contains(&step)
}

// TODO(rusty-bends-overhaul): Reserve one of 128 credits. Only the separate
// cursor reset can contribute an increment beyond the immutable program.
fn valid_credits(submissions: u32, peak: u32, expected: u32, seen: u32) -> bool {
    (1..=expected).contains(&submissions)
        && (1..128).contains(&peak)
        && peak <= expected
        && seen.checked_sub(expected).is_some_and(|extra| extra <= 1)
}

impl Trace {
    pub(super) fn new(windows: &[ProfileWindow], request: u64, prefill: bool) -> Self {
        Self {
            windows: windows
                .iter()
                .filter(|w| w.request == request && w.prefill == prefill)
                .cloned()
                .collect(),
            ..Default::default()
        }
    }

    pub(super) fn submit(
        &mut self,
        session: &mut DagSession,
        jobs: &[&PreparedDag],
        streamed: bool,
    ) -> Result<(Vec<RunReport>, Duration)> {
        let step = self.next;
        self.next += 1;
        if self.windows.iter().any(|w| includes(w, step)) {
            let trace = session.run_sequence_traced(jobs)?;
            let wall = trace.wall;
            let reports = trace.runs.iter().map(|r| r.report).collect();
            self.rows.push((step, trace));
            Ok((reports, wall))
        } else if streamed {
            let start = Instant::now();
            let execution = session.run_sequence_streamed(jobs)?;
            // The SDK drains before changing programs. Never retry a partially
            // executed sequence, as that would advance recurrent state twice.
            if execution.runs.len() != jobs.len() || jobs.is_empty() {
                return Err("incomplete streamed Direct-SCAL sequence".into());
            }
            let mut reports = Vec::with_capacity(jobs.len());
            for (i, (run, program)) in execution.runs.into_iter().zip(jobs).enumerate() {
                let stats = run.host.streaming.ok_or("missing Direct-SCAL stream report")?;
                if !valid_credits(
                    stats.submissions,
                    stats.peak_credits,
                    program.increments(),
                    run.report.compute_increments,
                ) {
                    return Err(format!("invalid stream credits at row {step}, program {i}").into());
                }
                reports.push(run.report);
            }
            Ok((reports, start.elapsed()))
        } else {
            let start = Instant::now();
            Ok((session.run_sequence(jobs)?, start.elapsed()))
        }
    }

    pub(super) fn finish(&self) -> Result<()> {
        for w in &self.windows {
            let mut out = if let Some(file) = &w.dump {
                let mut file = BufWriter::new(
                    OpenOptions::new()
                        .create_new(true)
                        .write(true)
                        .open(file)
                        .map_err(|e| format!("create direct trace {}: {e}", file.display()))?,
                );
                writeln!(file, "row\tprogram\tstart_tick\tend_tick\tspan_ticks\tgap_ticks\tsetup_ns\tapply_ns\treset_ns\tencode_ns\tsubmit_ns\tdrain_ns\tcheck_ns\tpatched\tcredits\tsob_check_ns\tsob_clear_ns\tmme_check_ns\tmme_readback_ns")?;
                Some(file)
            } else {
                None
            };
            let (mut count, mut spans, mut gaps) = (0u64, 0u64, 0u64);
            let (mut wall, mut setup, mut checks) =
                (Duration::ZERO, Duration::ZERO, Duration::ZERO);
            for (step, seq) in self.rows.iter().filter(|(row, _)| includes(w, *row)) {
                count += 1;
                wall += seq.wall;
                for (i, r) in seq.runs.iter().enumerate() {
                    let m = r.device.ok_or("missing Direct-SCAL program markers")?;
                    let h = &r.host;
                    let gap = m.gap_ticks.unwrap_or(0);
                    let check = h.counters + h.clear_readback + h.mme_check;
                    spans += m.span_ticks;
                    gaps += gap;
                    setup += h.mme_setup;
                    checks += check;
                    if let Some(f) = &mut out {
                        writeln!(
                            f,
                            "{step}\t{i}\t{}\t{}\t{}\t{gap}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                            m.start,
                            m.end,
                            m.span_ticks,
                            h.mme_setup.as_nanos(),
                            h.mme_apply.as_nanos(),
                            h.mme_reset.as_nanos(),
                            h.encoding.as_nanos(),
                            h.submission.as_nanos(),
                            r.report.submit_to_drain.as_nanos(),
                            check.as_nanos(),
                            r.report.mme_patched,
                            r.report.compute_increments,
                            h.counters.as_nanos(),
                            h.clear_readback.as_nanos(),
                            h.mme_check.as_nanos(),
                            h.mme_readback.as_nanos(),
                        )?;
                    }
                }
            }
            if let Some(mut f) = out {
                f.flush()?;
            }
            let phase = if w.prefill { "prefill" } else { "decode" };
            if count == 0 {
                eprintln!(
                    "[profile] Direct-SCAL {phase} rows {}-{} not reached",
                    w.first, w.last
                );
                continue;
            }
            // On the HL-225 a QMAN tick is 20 ns. Between-program gaps
            // include checks, configuration and scheduling, with no per-engine
            // idle inference. Compare rates only in an uninstrumented run.
            let ticks = |t: u64| t as f64 / (50_000. * count as f64);
            let ms = |t: Duration| t.as_secs_f64() * 1000. / count as f64;
            eprintln!("[profile] Direct-SCAL {phase} {count} rows, ms/row: QMAN span {:.4} (programs {:.4}, gaps {:.4}), host sequence {:.4} (MME setup {:.4}, checks {:.4})",ticks(spans+gaps),ticks(spans),ticks(gaps),ms(wall),ms(setup),ms(checks));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn credits_cover_only_the_program_and_optional_cursor_reset() {
        assert!(valid_credits(1, 53, 53, 53));
        assert!(valid_credits(7, 127, 222, 223));
        for (n, peak, expected, seen) in [
            (0, 1, 1, 1),
            (2, 1, 1, 1),
            (1, 0, 1, 1),
            (1, 2, 1, 1),
            (1, 128, 128, 128),
            (1, 1, 0, 0),
            (1, 1, 2, 1),
            (1, 1, 1, 3),
            (1, 1, u32::MAX, 0),
        ] {
            assert!(!valid_credits(n, peak, expected, seen));
        }
    }

    #[test]
    fn windows_select_rows_of_one_request_and_phase() {
        let windows = [
            ProfileWindow::parse("1-2@1").unwrap(),
            ProfileWindow::parse("p1-3@1").unwrap(),
            ProfileWindow::parse("2-4@0").unwrap(),
        ];
        let t = Trace::new(&windows, 1, false);
        assert_eq!(&t.windows, &windows[..1]);
        assert!(!includes(&t.windows[0], 0));
        assert!(includes(&t.windows[0], 1));
        assert!(includes(&t.windows[0], 2));
        assert!(!includes(&t.windows[0], 3));
        assert_eq!(Trace::new(&windows, 1, true).windows, windows[1..2]);
        assert!(Trace::new(&windows, 0, true).windows.is_empty());
    }
}

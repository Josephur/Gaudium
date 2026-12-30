//! The live numbers of a model on several cards.
//!
//! Every card belongs to a worker process of its own. The worker reports the requests to the record of
//! its card ([`CardLog`]), so the dashboard shows each card at work, and its reporter reads the card's
//! counters as on one card. What was counted goes back with the worker's answers
//! ([`crate::live_report::CardCounts`]). The process that runs the requests has one reporter for all
//! cards: [`ReportedFeed`] tells it of the requests, and the counts of the cards are added there.

use super::worker::{LaneNote, Outcome, WorkerCmd, WorkerReply};
use crate::engine::{FeedHead, LaneFeed, LaneJob, LaneOut, LaneView};
use crate::live_report::{CardCounts, LiveReporter};
use std::collections::{btree_map::Entry, BTreeMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The reporter of the process that runs the requests on `cards` cards of other processes.
pub(crate) fn cluster_reporter(cards: usize) -> Arc<LiveReporter> {
    let live = LiveReporter::in_memory("gaudium", env!("CARGO_PKG_VERSION"), "engine");
    live.count_on(cards);
    Arc::new(live)
}

/// Takes what card `rank` counted out of its answer.
pub(crate) fn fold(live: &LiveReporter, rank: usize, rep: &mut WorkerReply) {
    if let Some(counts) = counts_of(rep).and_then(Option::take) {
        live.counted_by(rank, counts);
    }
}

/// Where an answer carries counts (`None`: it has no room for them).
fn counts_of(rep: &mut WorkerReply) -> Option<&mut Option<CardCounts>> {
    match rep {
        WorkerReply::StepDone { counts, .. }
        | WorkerReply::TileDone { counts, .. }
        | WorkerReply::DraftBatchDone { counts, .. }
        | WorkerReply::DraftDone { counts, .. }
        | WorkerReply::LaneNoted { counts, .. } => Some(counts),
        _ => None,
    }
}

struct LaneLog {
    began: Instant,
    writes: bool,
    /// Position and drafts of its last step.
    last: Option<(u64, u64)>,
}

/// Bytes in READ frames that the worker has returned or the coordinator has received.
pub(crate) struct ExportProgress {
    bytes: u64,
    last_update: Instant,
}

impl ExportProgress {
    pub(crate) fn begin(live: &LiveReporter) -> Self {
        live.set_phase("prefix-export", "Reading the prompt checkpoint");
        Self { bytes: 0, last_update: Instant::now() }
    }

    pub(crate) fn frame(&mut self, live: &LiveReporter, bytes: usize) {
        self.bytes = self.bytes.saturating_add(bytes as u64);
        if self.last_update.elapsed() >= Duration::from_millis(250) {
            live.set_phase("prefix-export", format!("Read {} MiB of checkpoint frames", self.bytes >> 20));
            self.last_update = Instant::now();
        }
    }

    pub(crate) fn end(live: &LiveReporter) {
        live.set_phase("idle", "Ready");
    }
}

/// Reports what the commands of a worker did to the record of its card.
#[derive(Default)]
pub(crate) struct CardLog {
    lanes: BTreeMap<usize, LaneLog>,
    export: Option<ExportProgress>,
}

/// What a finished command means to the record.
pub(crate) enum Did {
    Nothing,
    Read { lane: usize, rows: u64 },
    /// Lane, position and drafts of each part of a step.
    Wrote(Vec<(usize, u64, u64)>),
    ExportFrame,
    Ended { lane: usize, outcome: Outcome },
}

impl CardLog {
    /// Before `cmd` runs.
    pub(crate) fn before(&mut self, live: Option<&LiveReporter>, method: impl FnOnce() -> String, cmd: &WorkerCmd) -> Did {
        let Some(live) = live else { return Did::Nothing };
        match cmd {
            WorkerCmd::LaneNote { lane, note: LaneNote::Begin { prompt, cached } } => {
                let Entry::Vacant(slot) = self.lanes.entry(*lane) else { return Did::Nothing };
                slot.insert(LaneLog { began: Instant::now(), writes: false, last: None });
                live.begin_lane(*lane, *prompt, &method(), self.lanes.len());
                if *cached > 0 {
                    live.set_cached(*cached);
                }
                Did::Nothing
            }
            WorkerCmd::LaneNote { lane, note: LaneNote::End(outcome) } => Did::Ended { lane: *lane, outcome: *outcome },
            WorkerCmd::LaneNote { note: LaneNote::ExportStart, .. } => {
                self.export = Some(ExportProgress::begin(live));
                Did::Nothing
            }
            WorkerCmd::LaneNote { note: LaneNote::ExportEnd, .. } => {
                if self.export.take().is_some() {
                    ExportProgress::end(live);
                }
                Did::Nothing
            }
            WorkerCmd::Prefix { part, .. } if self.export.is_some() && part.op.reads_frame() => Did::ExportFrame,
            WorkerCmd::RunTile { tile, .. } => Did::Read { lane: tile.lane, rows: tile.start_pos + u64::from(tile.active_rows) },
            WorkerCmd::RunStep { slices, .. } => {
                slices.iter().for_each(|s| self.writes(live, s.lane));
                Did::Wrote(slices.iter().map(|s| (s.lane, s.start_pos, u64::from(s.row_count).saturating_sub(1))).collect())
            }
            WorkerCmd::MtpDraftBatch { requests, .. } => {
                requests.iter().for_each(|r| self.writes(live, r.lane));
                Did::Nothing
            }
            WorkerCmd::MtpDraft { request, .. } => {
                self.writes(live, request.lane);
                Did::Nothing
            }
            _ => Did::Nothing,
        }
    }

    /// The prompt of `lane` is read: what the card does from here on is the reply's.
    fn writes(&mut self, live: &LiveReporter, lane: usize) {
        if let Some(l) = self.lanes.get_mut(&lane).filter(|l| !l.writes) {
            l.writes = true;
            live.lane_first(l.began.elapsed().as_secs_f64() * 1e3);
        }
    }

    /// After the command that [`Self::before`] described; `rep` takes along what the card counted.
    // TODO(proof #1217): counts leave the reporter only with an answer that carries them.
    pub(crate) fn after(&mut self, live: Option<&LiveReporter>, did: Did, rep: &mut WorkerReply) {
        let Some(live) = live else { return };
        match did {
            Did::Nothing => {}
            Did::Read { lane, rows } => {
                if self.lanes.contains_key(&lane) {
                    live.select_prefill_lane(lane);
                    live.prefill_progress(rows);
                }
            }
            Did::Wrote(parts) => {
                // A card learns from the next step's position what the last one's drafts were worth.
                let (mut emitted, mut drafted, mut accepted, mut known) = (0, 0, 0, false);
                for (lane, pos, drafts) in parts {
                    let Some(l) = self.lanes.get_mut(&lane) else { continue };
                    known = true;
                    if let Some((was, before)) = l.last.replace((pos, drafts)) {
                        let new = pos.saturating_sub(was);
                        emitted += new;
                        drafted += before;
                        accepted += new.saturating_sub(1).min(before);
                    }
                }
                if known {
                    live.step(emitted, drafted, accepted);
                }
            }
            Did::ExportFrame => {
                if let (Some(export), WorkerReply::Prefix { data, .. }) = (&mut self.export, &*rep) {
                    export.frame(live, data.bytes.len());
                }
            }
            Did::Ended { lane, outcome } => {
                if self.lanes.remove(&lane).is_some() {
                    live.end_lane(lane, self.lanes.len(), outcome.name());
                }
            }
        }
        if let Some(counts) = counts_of(rep) {
            *counts = live.take_counts();
        }
    }
}

/// The requests of a feed, reported as they run.
pub(crate) struct ReportedFeed<'a> {
    inner: &'a mut dyn LaneFeed,
    live: Arc<LiveReporter>,
    running: Arc<AtomicUsize>,
    method: &'static str,
}

impl<'a> ReportedFeed<'a> {
    pub(crate) fn new(inner: &'a mut dyn LaneFeed, live: Arc<LiveReporter>, method: &'static str) -> Self {
        Self { inner, live, running: Arc::default(), method }
    }
}

/// One request without a feed, reported in the same way.
pub(crate) fn reported_job(mut job: LaneJob, live: Arc<LiveReporter>, method: &'static str) -> LaneJob {
    let out = std::mem::replace(&mut job.out, Box::new(|_| {}));
    job.out = reported(out, job.prompt.len() as u64, live, Arc::default(), method);
    job
}

impl LaneFeed for ReportedFeed<'_> {
    fn finishes_requests_independently(&self) -> bool {
        self.inner.finishes_requests_independently()
    }

    fn head(&mut self, idle: bool) -> FeedHead {
        self.inner.head(idle)
    }

    fn take(&mut self) -> Option<LaneJob> {
        let mut job = self.inner.take()?;
        let out = std::mem::replace(&mut job.out, Box::new(|_| {}));
        job.out = reported(out, job.prompt.len() as u64, self.live.clone(), self.running.clone(), self.method);
        Some(job)
    }

    fn lanes(&mut self, view: &[LaneView]) {
        self.live.lane_view(view);
        self.inner.lanes(view);
    }
}

/// `out` of a request of `prompt` tokens, which also tells `live` how it goes. It is called on the
/// thread that runs the steps, whose time marks become the split of a step.
// TODO(proof #1217): a request that started ends once, and the last one of the card ends the
// report.
fn reported(
    mut out: Box<dyn FnMut(LaneOut) + Send>,
    prompt: u64,
    live: Arc<LiveReporter>,
    running: Arc<AtomicUsize>,
    method: &'static str,
) -> Box<dyn FnMut(LaneOut) + Send> {
    let taken = Instant::now();
    let (mut lane, mut first) = (None, true);
    Box::new(move |ev| match ev {
        LaneOut::Started { lane: l, .. } => {
            if lane.is_none() {
                lane = Some(l);
                live.begin_lane(l, prompt, method, running.fetch_add(1, Ordering::Relaxed) + 1);
            }
            out(ev);
        }
        LaneOut::PromptCached(rows) => {
            live.set_cached(rows);
            out(ev);
        }
        LaneOut::PromptRead { rows, .. } => {
            if let Some(l) = lane {
                live.select_prefill_lane(l);
                live.prefill_progress(rows);
            }
            out(ev);
        }
        LaneOut::Token(_) if first => {
            first = false;
            out(ev);
            live.lane_first(taken.elapsed().as_secs_f64() * 1e3);
        }
        LaneOut::Step { emitted, drafted, accepted } => {
            out(ev);
            live.step(emitted, drafted, accepted);
        }
        LaneOut::Done(done) => {
            if let Some(l) = lane.take() {
                let remaining = running.fetch_sub(1, Ordering::Relaxed) - 1;
                live.end_lane(l, remaining, match &done.report {
                    Ok(r) if r.stopped_by_cancel => "cancelled",
                    Ok(_) => "done",
                    Err(_) => "error",
                });
            }
            out(LaneOut::Done(done));
        }
        ev => out(ev),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::multi_card::worker::{PrefixData, PrefixOp, PrefixPart};
    use crate::engine::{GenReport, LaneDone};
    use std::sync::Mutex;

    #[test]
    fn worker_record_tracks_each_lane_without_snapshots() {
        use crate::engine::direct_owner::check_worker_phase;
        let root = std::env::temp_dir().join(format!("gaudium_worker_lanes_{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let live = LiveReporter::in_dir(&root, "engine", "test", "engine", false);
        check_worker_phase(&live, "loading");
        check_worker_phase(&live, "ready");
        let mut log = CardLog::default();
        let note = |log: &mut CardLog, lane, note, running: u64| {
            let did = log.before(Some(&live), || "test".into(), &WorkerCmd::LaneNote { lane, note });
            log.after(Some(&live), did, &mut WorkerReply::LaneNoted { lane, counts: None });
            live.flush_for_test();
            let text = std::fs::read_to_string(live.path().unwrap()).unwrap();
            let record = crate::json::parse_json(&text).unwrap();
            assert_eq!(record.get("requests_running").unwrap().as_u64(), Some(running), "{text}");
            assert_eq!(record.get("phase").unwrap().as_str() == Some("idle"), running == 0);
            let outcome = match note {
                LaneNote::End(o) if running == 0 => Some(o.name()),
                _ => None,
            };
            assert_eq!(record.get("outcome").and_then(|v| v.as_str()), outcome);
        };
        let begin = LaneNote::Begin { prompt: 16, cached: 0 };
        for lane in 0..8 {
            note(&mut log, lane, begin, lane as u64 + 1);
        }
        note(&mut log, 3, begin, 8);
        assert_eq!(live.profile_handle().request_summary().unwrap().prompt_tokens, Some(128));
        for lane in [0, 3] {
            log.writes(&live, lane);
        }
        note(&mut log, 3, LaneNote::End(Outcome::Cancelled), 7);
        note(&mut log, 3, LaneNote::End(Outcome::Cancelled), 7);
        assert_eq!(live.profile_handle().request_summary().unwrap().gen_tokens, 2);
        note(&mut log, 3, begin, 8);
        note(&mut log, 3, LaneNote::End(Outcome::Error), 7);
        for (index, lane) in [6, 0, 5, 2, 4, 7, 1].into_iter().enumerate() {
            note(&mut log, lane, LaneNote::End(Outcome::Done), 6 - index as u64);
        }
        for outcome in [Outcome::Cancelled, Outcome::Error] {
            note(&mut log, 7, begin, 1);
            note(&mut log, 7, LaneNote::End(outcome), 0);
        }
        check_worker_phase(&live, "closing");
        let path = live.path().unwrap().to_owned();
        drop(live);
        LiveReporter::wait_for_removal_for_test(&path);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn worker_export_reports_read_bytes_until_the_checkpoint_finishes() {
        let live = cluster_reporter(1);
        let summary = live.profile_handle();
        let mut log = CardLog::default();
        let phase = |log: &mut CardLog, note| {
            log.before(Some(&live), || "test".into(), &WorkerCmd::LaneNote { lane: 0, note });
            summary.request_summary().unwrap().phase
        };
        let read = WorkerCmd::Prefix {
            step_seq: 1,
            epoch: 0,
            part: PrefixPart { lane: 0, pos: 16, valid: 0, op: PrefixOp::Read { offset: 0 } },
        };
        let data = PrefixData { total: 4, rows_bytes: 4, bytes: vec![1, 2, 3, 4] };
        let mut reply = WorkerReply::Prefix { step_seq: 1, epoch: 0, rank: 0, data };
        assert_eq!(phase(&mut log, LaneNote::ExportStart), "prefix-export");
        let frame = log.before(Some(&live), || "test".into(), &read);
        log.after(Some(&live), frame, &mut reply);
        assert_eq!(log.export.as_ref().unwrap().bytes, 4);
        assert_eq!(summary.request_summary().unwrap().phase, "prefix-export");
        assert_eq!(phase(&mut log, LaneNote::ExportEnd), "idle");
        assert!(log.export.is_none());
    }

    #[test]
    fn feed_counts_each_request_once_and_only_the_last_exit_ends_the_session() {
        let live = cluster_reporter(4);
        let running = Arc::new(AtomicUsize::new(0));
        let request = || reported(Box::new(|_| {}), 10, live.clone(), running.clone(), "test");
        let (mut a, mut b) = (request(), request());
        let error = || LaneOut::Done(Box::new(LaneDone { report: Err("test".into()), vision: None, prefix: None, host_tier: None }));
        let start = |lane| LaneOut::Started { lane, steps: true };
        a(start(7));
        a(start(7));
        b(start(2));
        assert_eq!(running.load(Ordering::Relaxed), 2);
        assert_eq!(live.profile_handle().request_summary().unwrap().prompt_tokens, Some(20));
        a(error());
        a(error());
        assert_eq!(running.load(Ordering::Relaxed), 1);
        assert_eq!(live.profile_handle().request_summary().unwrap().phase, "prefill");
        b(error());
        assert_eq!(running.load(Ordering::Relaxed), 0);
        assert_eq!(live.profile_handle().request_summary().unwrap().phase, "idle");
    }

    #[test]
    fn every_event_passes_through_in_order() {
        let live = cluster_reporter(1);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let to = seen.clone();
        let name = |ev: &LaneOut| match ev {
            LaneOut::Started { lane, steps } => format!("started {lane} {steps}"),
            LaneOut::PromptCached(n) => format!("cached {n}"),
            LaneOut::PromptRead { rows, cached } => format!("read {rows} {cached}"),
            LaneOut::Drafts(d) => format!("drafts {:?}", d.ids),
            LaneOut::Token(t) => format!("token {t}"),
            LaneOut::Step { emitted, drafted, accepted } => format!("step {emitted} {drafted} {accepted}"),
            LaneOut::Done(d) => format!("done {}", d.report.is_ok()),
        };
        let mut out = reported(Box::new(move |ev| to.lock().unwrap().push(name(&ev))), 10, live.clone(), Arc::default(), "test");
        let done = LaneDone { report: Ok(GenReport { stopped_by_cancel: true, ..GenReport::default() }), vision: None, prefix: None, host_tier: None };
        let events = [
            LaneOut::Started { lane: 1, steps: true },
            LaneOut::PromptCached(4),
            LaneOut::PromptRead { rows: 10, cached: 4 },
            LaneOut::Token(7),
            LaneOut::Token(8),
            LaneOut::Token(9),
            LaneOut::Step { emitted: 2, drafted: 3, accepted: 1 },
            LaneOut::Done(Box::new(done)),
        ];
        let sent: Vec<String> = events.iter().map(name).collect();
        events.into_iter().for_each(&mut out);
        assert_eq!(*seen.lock().unwrap(), sent);
        let sum = live.profile_handle().request_summary().unwrap();
        assert_eq!((sum.gen_tokens, sum.launches, sum.drafted, sum.accepted, sum.phase.as_str()), (3, 1, 3, 1, "idle"));
    }
}

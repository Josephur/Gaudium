//! Observational trace for the DSpine width experiment. Capture the two published frame handles
//! at the width decision. Rank and print them on the worker after the launch has an outcome.
use super::{GateReport, SignalPolicy, WidthPolicy};
use crate::json::JsonValue as Json;
use crate::nic::insight::{RadarFrame, RadarShadow};
use std::io::{self, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};

type Frames = Option<(Option<Arc<RadarFrame>>, Arc<RadarFrame>)>;

pub(super) struct Decision {
    frames: Frames,
    pub step: u64,
    pub pending: u64,
    pub previous: Option<(u64, usize)>,
    gate_class: Option<usize>,
    fits_15: bool,
    gate: Option<GateReport>,
    estimates: [Option<(f64, f64)>; 2],
}

pub(super) struct Outcome {
    pub k: u64,
    pub cap: u64,
    pub accepted: usize,
    pub emitted: u64,
    pub step_ms: f64,
}

#[derive(Default)]
struct Feature {
    status: &'static str,
    previous_ready: Option<u64>,
    ready: Option<u64>,
    shared_chunks: Option<usize>,
    outside_chunk: Option<usize>,
    previous_rank: Option<usize>,
    rank: Option<usize>,
    shift: Option<bool>,
}

impl Decision {
    fn feature(&self, prompt: u64, window: u64) -> Feature {
        let mut f = Feature {
            status: "no_frame",
            ..Feature::default()
        };
        let Some((prev, cur)) = &self.frames else {
            return f;
        };
        if cur.chunk_tokens == 0 || cur.step >= self.step {
            f.status = "invalid_frame";
            return f;
        }
        // The worker scores before summarizing any chunk completed by this step.
        let ready = |r: &RadarFrame| prompt.saturating_add(r.gen_from) / cur.chunk_tokens;
        f.ready = Some(ready(cur));
        let Some(prev) = prev else {
            f.status = "one_frame";
            return f;
        };
        if prev.chunk_tokens != cur.chunk_tokens || prev.step >= cur.step {
            f.status = "invalid_frame";
            return f;
        }
        f.previous_ready = Some(ready(prev));
        let shared = cur.scores.len().min(prev.scores.len());
        f.shared_chunks = Some(shared);
        // Allow two launches ahead and a single missed report. The ages and counts on the wire
        // also let a study price other cutoffs.
        if self.step - cur.step > self.pending + 3 || cur.step - prev.step > 2 {
            f.status = "stale";
            return f;
        }
        if (cur.scores.len() as u64) < ready(cur) || (prev.scores.len() as u64) < ready(prev) {
            f.status = "partial";
            return f;
        }
        if [cur, prev]
            .iter()
            .any(|frame| frame.scores[..shared].contains(&i32::MIN))
        {
            f.status = "partial";
            return f;
        }
        // Every row in both frames sees the selected passage outside the local window.
        // Compare the same chunks, excluding the almost-always-bright chunk zero.
        let outside =
            prompt.saturating_add(prev.gen_from).saturating_sub(window) / cur.chunk_tokens;
        let end = shared.min(usize::try_from(outside).unwrap_or(usize::MAX));
        let Some(chunk) = (1..end).max_by_key(|&i| (cur.scores[i], std::cmp::Reverse(i))) else {
            f.status = "no_outside";
            return f;
        };
        // Worst rank within a tie: a flat map cannot make every chunk rank first.
        let rank = |r: &RadarFrame| {
            r.scores[1..shared]
                .iter()
                .filter(|&&s| s >= r.scores[chunk])
                .count()
        };
        let before = rank(prev);
        let now = rank(cur);
        f.status = "ready";
        f.outside_chunk = Some(chunk);
        f.previous_rank = Some(before);
        f.rank = Some(now);
        f.shift = Some(before > 3 && now <= 3);
        f
    }

    fn write(&self, out: Outcome, meta: &Run, writer: &mut impl Write) -> io::Result<()> {
        let f = self.feature(meta.prompt, meta.window);
        let prev = self.frames.as_ref().and_then(|(p, _)| p.as_deref());
        let cur = self.frames.as_ref().map(|(_, c)| c.as_ref());
        let rows = |r: &RadarFrame| r.gen_to.saturating_sub(r.gen_from);
        let int = |n: u64| Json::Int(n as i64);
        let number = |n: Option<u64>| n.map_or(Json::Null, int);
        let index = |n: Option<usize>| number(n.map(|i| i as u64));
        let float = |n: Option<f64>| n.map_or(Json::Null, Json::Float);
        // The full extra eight are observable only on an unrestricted wide verify. Report the
        // raw prefix and cap too, so a study may use a different censoring rule.
        let tail = (out.k == 15 && out.cap == 15 && out.emitted == out.accepted as u64 + 1)
            .then(|| out.accepted.saturating_sub(7));
        let fields = [
            ("pid", int(std::process::id().into())),
            ("run", int(meta.id)),
            ("step", int(self.step)),
            ("pending", int(self.pending)),
            ("prompt_tokens", int(meta.prompt)),
            ("window", int(meta.window)),
            ("sampled", Json::Bool(meta.sampled)),
            ("pinned", Json::Bool(meta.pinned)),
            ("k", int(out.k)),
            ("fits_15", Json::Bool(self.fits_15)),
            ("chunk_tokens", number(cur.map(|r| r.chunk_tokens))),
            ("previous_k", number(self.previous.map(|p| p.0))),
            ("previous_accepted", index(self.previous.map(|p| p.1))),
            ("gate_class", index(self.gate_class)),
            ("gate_valid", number(self.gate.map(|g| g.valid))),
            ("gate_trusted", number(self.gate.map(|g| g.trusted))),
            ("gate_lookup", number(self.gate.map(|g| g.lookup))),
            ("expected_7", float(self.estimates[0].map(|e| e.0))),
            ("expected_15", float(self.estimates[1].map(|e| e.0))),
            ("cost_ms_7", float(self.estimates[0].map(|e| e.1))),
            ("cost_ms_15", float(self.estimates[1].map(|e| e.1))),
            ("accepted", int(out.accepted as u64)),
            ("cap", int(out.cap)),
            ("emitted", int(out.emitted)),
            ("step_ms", Json::Float(out.step_ms)),
            ("tail_8_15", index(tail)),
            ("frame_step", number(cur.map(|r| r.step))),
            ("previous_frame_step", number(prev.map(|r| r.step))),
            ("frame_rows", number(cur.map(rows))),
            ("previous_frame_rows", number(prev.map(rows))),
            (
                "age_steps",
                number(cur.and_then(|r| self.step.checked_sub(r.step))),
            ),
            ("shared_chunks", index(f.shared_chunks)),
            ("previous_n", index(prev.map(|r| r.scores.len()))),
            ("n", index(cur.map(|r| r.scores.len()))),
            ("previous_ready", number(f.previous_ready)),
            ("ready", number(f.ready)),
            ("outside_chunk", index(f.outside_chunk)),
            ("previous_rank", index(f.previous_rank)),
            ("rank", index(f.rank)),
            ("shift", f.shift.map_or(Json::Null, Json::Bool)),
            ("status", Json::Str(f.status.to_owned())),
        ];
        let row = Json::Object(fields.into_iter().map(|(k, v)| (k.to_owned(), v)).collect());
        writeln!(writer, "[gaudium] draft-radar-width {}", row.dump())
    }
}

impl SignalPolicy {
    /// Read the same conditional acceptance record and cost table the width chooser sees.
    /// A pinned experimental width may leave the other candidate absent.
    fn shadow_estimates(&self, class: Option<usize>) -> [Option<(f64, f64)>; 2] {
        let fresh;
        let (stats, age) = match class {
            Some(c) => match &self.per[c] {
                Some((s, a)) => (s, a),
                None => {
                    fresh = self.fresh(c);
                    (&fresh.0, &fresh.1)
                }
            },
            None => (&self.base.stats, &self.base.age),
        };
        let estimates = WidthPolicy::unexpired(stats, age);
        let cost = self.lazy_wide.then(|| self.base.cost_extrapolated());
        let cost = cost.as_ref().unwrap_or(&self.base.cost);
        [7, 15].map(|k| {
            let i = self.base.shapes.iter().position(|s| s.spine() == k)?;
            let shape = &self.base.shapes[i];
            Some((
                estimates.expected_tokens(shape),
                cost.estimate_ms(shape, k, &self.base.keys[i]),
            ))
        })
    }
}

struct Run {
    id: u64,
    prompt: u64,
    window: u64,
    sampled: bool,
    pinned: bool,
}

pub(super) struct Trace {
    radar: RadarShadow,
    id: u64,
    tx: mpsc::SyncSender<(Decision, Outcome)>,
    worker: JoinHandle<io::Result<()>>,
    dropped: u64,
    previous: Option<(u64, usize)>,
}

impl Trace {
    pub fn start(
        radar: RadarShadow,
        prompt: u64,
        window: u64,
        sampled: bool,
        pinned: bool,
    ) -> io::Result<Self> {
        static NEXT_RUN: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_RUN.fetch_add(1, Ordering::Relaxed);
        let meta = Run {
            id,
            prompt,
            window,
            sampled,
            pinned,
        };
        let (tx, rx) = mpsc::sync_channel::<(Decision, Outcome)>(64);
        let worker = thread::Builder::new()
            .name("radar-width-trace".into())
            .spawn(move || {
                for (decision, outcome) in rx {
                    decision.write(outcome, &meta, &mut io::stderr().lock())?;
                }
                Ok(())
            })?;
        Ok(Self {
            radar,
            id,
            tx,
            worker,
            dropped: 0,
            previous: None,
        })
    }

    pub fn capture(
        &self,
        step: u64,
        pending: u64,
        class: Option<usize>,
        gate: Option<GateReport>,
        block_k: u64,
        fits_15: bool,
        policy: &SignalPolicy,
    ) -> Decision {
        let frames = self.radar.snapshot();
        let estimates = policy.shadow_estimates(class);
        Decision {
            frames,
            step,
            pending,
            previous: self.previous,
            gate_class: gate.map(|r| super::signal_class(&r, block_k)),
            fits_15,
            gate,
            estimates,
        }
    }

    pub fn record(&mut self, decision: Decision, outcome: Outcome) {
        self.previous = Some((outcome.k, outcome.accepted));
        if self.tx.try_send((decision, outcome)).is_err() {
            self.dropped += 1;
        }
    }

    /// Called after draining the device. An I/O failure may lose diagnostics but never a token.
    pub fn finish(self, collected: u64) {
        drop(self.tx);
        let writer_ok = matches!(self.worker.join(), Ok(Ok(())));
        let _ = writeln!(io::stderr().lock(),
            "[gaudium] draft-radar-width-summary {{\"pid\":{},\"run\":{},\"collected\":{},\"dropped\":{},\"writer_ok\":{}}}",
            std::process::id(), self.id, collected, self.dropped, writer_ok);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(step: u64, scores: &[i32]) -> Arc<RadarFrame> {
        Arc::new(RadarFrame {
            step,
            gen_from: step,
            gen_to: step + 1,
            chunk_tokens: 32,
            scores: scores.to_vec(),
            exp: 0,
            core_us: 0.0,
        })
    }

    fn decision() -> Decision {
        // Chunk 2 moved up from last to first among non-anchor chunks; the highest raw
        // score both times belongs to chunk zero. The drafter sees only the last 64 rows.
        Decision {
            frames: Some((
                Some(frame(0, &[99, 4, 1, 3, 2, 5])),
                frame(1, &[99, 1, 7, 3, 4, 6]),
            )),
            step: 3,
            pending: 1,
            previous: Some((7, 1)),
            gate_class: None,
            fits_15: true,
            gate: None,
            estimates: [None, None],
        }
    }

    #[test]
    fn shared_chunks_exclude_anchor_and_newly_covered_positions() {
        let mut d = decision();
        // Chunk 6 exists only in the second frame. It cannot change either ranking.
        let recent = d.frames.as_mut().unwrap();
        Arc::make_mut(&mut recent.1).scores.push(90);
        let feat = d.feature(192, 64);
        assert_eq!(
            (feat.status, feat.shared_chunks, feat.outside_chunk),
            ("ready", Some(6), Some(2))
        );
        assert_eq!(
            (feat.previous_rank, feat.rank, feat.shift),
            (Some(5), Some(1), Some(true))
        );
        // A flat map must not report its numerous tied chunks as entering the top three.
        Arc::make_mut(&mut d.frames.as_mut().unwrap().1)
            .scores
            .fill(7);
        assert_eq!(d.feature(192, 64).shift, Some(false));
        assert_eq!(d.feature(192, 192).status, "no_outside");
    }

    #[test]
    fn missing_stale_and_partial_maps_never_count_as_no_shift() {
        let mut d = decision();
        d.step += 3;
        assert_eq!(d.feature(192, 64).status, "stale");
        d.step -= 3;
        let f = d.feature(224, 64);
        assert_eq!((f.status, f.shift, f.ready), ("partial", None, Some(7)));
        d.frames.as_mut().unwrap().0 = None;
        assert_eq!(d.feature(192, 64).status, "one_frame");
        d.frames = None;
        assert_eq!(d.feature(192, 64).status, "no_frame");
    }

    #[test]
    fn a_frame_can_cross_a_chunk_boundary_and_arrive_one_launch_late() {
        let mut d = decision();
        d.step = 5;
        let latest = Arc::make_mut(&mut d.frames.as_mut().unwrap().1);
        latest.gen_from = 30;
        latest.gen_to = 40;
        assert_eq!(d.feature(192, 64).status, "ready");
        d.pending = 0;
        assert_eq!(d.feature(192, 64).status, "stale");
        d.pending = 1;
        let previous = d.frames.as_mut().unwrap().0.as_mut().unwrap();
        Arc::make_mut(previous).scores[2] = i32::MIN;
        assert_eq!(d.feature(192, 64).shift, None);
    }

    #[test]
    fn a_narrow_or_capped_step_has_no_full_width_label() {
        use crate::json::{parse_json, JsonValue};
        let meta = Run {
            id: 9,
            prompt: 192,
            window: 64,
            sampled: false,
            pinned: true,
        };
        for (k, cap, accepted, emitted, label) in [
            (7, 7, 7, 8, None),
            (0, 0, 0, 1, None),
            (15, 10, 10, 11, None),
            (15, 15, 12, 4, None),
            (15, 15, 9, 10, Some(2)),
            (15, 15, 6, 7, Some(0)),
        ] {
            let mut buf = vec![];
            decision()
                .write(
                    Outcome {
                        k,
                        cap,
                        accepted,
                        emitted,
                        step_ms: 2.5,
                    },
                    &meta,
                    &mut buf,
                )
                .unwrap();
            let line = std::str::from_utf8(&buf)
                .unwrap()
                .strip_prefix("[gaudium] draft-radar-width ")
                .unwrap();
            let row = parse_json(line).unwrap();
            assert_eq!(
                row.get("tail_8_15"),
                Some(&label.map_or(JsonValue::Null, JsonValue::Int))
            );
            assert_eq!(row.get("shift").and_then(JsonValue::as_bool), Some(true));
        }
    }
}

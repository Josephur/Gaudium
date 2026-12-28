//! The timeline of the launches: the samples of a window, the prefill, and the block the dashboard reads.
use super::*;

/// One consumed decode launch, timed on the host clock.
#[derive(Debug, Clone)]
pub struct StepSample {
    /// Host time the launch's tokens reached the host, seconds on the reporter's clock.
    pub t_s: f64,
    /// Wall time since the previous launch's tokens (token inter-arrival time).
    pub wall_ms: f64,
    /// Launch call entered -> tokens on the host.
    pub dev_ms: f64,
    /// Previous launch's tokens on the host -> this launch call entered; `None` for the first.
    pub gap_ms: Option<f64>,
    /// Host work of the enqueue (here: the launch call).
    pub enqueue_us: f64,
    /// The launch call alone.
    pub launch_us: f64,
    /// Launch call returned -> tokens on the host.
    pub wait_ms: f64,
    /// Whether the launch call was marked (`dev_ms`, `gap_ms` and the host split are measured).
    /// `false`: only `wall_ms` is a measurement, the other timing fields are unused.
    pub marked: bool,
    /// `wall_ms` by [`Phase`], where the engine marks what it works on ([`part`]).
    pub parts: Option<[f64; 4]>,
    pub traffic: Option<Arc<Traffic>>,
}

pub(super) const GAP_BINS: usize = 5;

pub(super) fn gap_bin(ms: f64) -> usize {
    if ms < 0.01 {
        0
    } else if ms < 0.1 {
        1
    } else if ms < 1.0 {
        2
    } else if ms < 10.0 {
        3
    } else {
        4
    }
}

pub(super) fn jnum(v: f64, prec: usize) -> String {
    if v.is_finite() {
        format!("{v:.prec$}")
    } else {
        "null".to_string()
    }
}

/// Span of the prefill window: the rate is taken over the tiles that finished in about the last
/// second (at least the last tile, however long it took).
pub(super) const PF_WINDOW_S: f64 = 1.0;

/// Running totals of the prefill at one host time: `(t_s, bytes by kind, flops)`.
pub(super) type PfMark = (f64, [f64; 4], f64);

/// Rolling window of decode launches plus the request's prefill totals.
#[derive(Debug, Default)]
pub struct StepTimeline {
    pub(super) win: VecDeque<StepSample>,
    pub(super) steps: u64,
    pub(super) pf_ms: f64,
    pub(super) pf_bytes: f64,
    pub(super) pf_flops: f64,
    pub(super) pf_launches: u64,
    /// Prefill bytes by data kind so far.
    pub(super) pf_kind: [f64; 4],
    /// Running totals at each finished prefill tile, oldest first; the first is the reference
    /// mark at or before `PF_WINDOW_S` before the newest.
    pub(super) pf_marks: VecDeque<PfMark>,
    /// What each card of the model counted (none yet: one card).
    pub(super) cards: Vec<CardTrace>,
    /// Whether they count at all.
    pub(super) counts: bool,
    /// Steps, ms and split of all steps whose engine marked them.
    pub(super) all: Option<(u64, f64, [f64; 4])>,
    /// The request has ended.
    pub(super) over: bool,
    pub(super) last_emit_s: Option<f64>,
    pub(super) block: String,
}

/// The counts of a part of a request: all of them, and the newest window's.
#[derive(Debug, Default)]
pub(super) struct Traced {
    pub(super) all: Counted,
    pub(super) newest: Option<Counted>,
}

/// What one card counted of the prompt and of the reply, and why its newest window has no count.
#[derive(Debug, Default)]
pub(super) struct CardTrace {
    pub(super) counted: [Traced; 2],
    pub(super) refused: Option<String>,
}

impl Traced {
    pub(super) fn add(&mut self, c: Counted) {
        self.all.add(&c);
        self.newest = Some(c);
    }
}

pub(super) const COUNTED: &str = "counted at two of the card's twelve memory controllers, which share it evenly";
pub(super) const NOT_YET: &str = "the first count ends 0.1 s after the first token";

/// The `hbm` object of counted traffic: one window of every card of the model. Each card counts in
/// windows of its own, so their rates are added, not their bytes.
// TODO(rusty-bends-overhaul): the rate and the bytes of a step are the sums of the cards' own.
pub(super) fn counted_hbm(cards: &[Counted], of_reply: bool) -> String {
    let rate = |of: fn(&Counted) -> f64| jnum(cards.iter().map(|c| of(c) / c.secs).sum::<f64>() / 1e9, 1);
    let what = if !of_reply {
        // (every tile passes every card)
        format!("\"tiles\":{}", cards.iter().map(|c| c.tiles).max().unwrap_or(0))
    } else if cards.iter().all(|c| c.tiles == 0 && c.steps > 0) {
        format!("\"gb_per_step\":{}", jnum(cards.iter().map(|c| c.bytes() / c.steps as f64).sum::<f64>() / 1e9, 4))
    } else {
        // a window that also read prompt rows does not say what a step moves
        "\"gb_per_step\":null".into()
    };
    let n = cards.len();
    let each = if n > 1 {
        let own: Vec<String> = cards.iter().map(|c| jnum(c.bytes() / c.secs / 1e9, 1)).collect();
        format!(",\"cards\":{n},\"card_gbps\":[{}]", own.join(","))
    } else {
        String::new()
    };
    format!(
        "{{\"gbps\":{},\"read_gbps\":{},\"write_gbps\":{},{what},\"window_ms\":{},\"peak_gbps\":{}{each}}}",
        rate(Counted::bytes),
        rate(|c| c.read),
        rate(|c| c.written),
        jnum(cards.iter().map(|c| c.secs).sum::<f64>() / n as f64 * 1e3, 1),
        jnum(HBM_PEAK_GBPS * n as f64, 0),
    )
}

impl StepTimeline {
    /// A request begins. (Whether its card counts is not the request's.)
    pub fn reset(&mut self) {
        let cards = self.cards.drain(..).map(|c| CardTrace { refused: c.refused, ..CardTrace::default() }).collect();
        *self = Self { counts: self.counts, cards, ..Self::default() };
    }

    /// Whether the card counts, or says why it does not.
    pub fn counts(&self) -> bool {
        self.counts
    }

    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Adds `launches` prefill launches moving `traffic` in total, finished at host time `t_s`
    /// (seconds on the reporter's clock). `t0_s` is when the request's prefill began: the window
    /// measures its first tile from there.
    pub fn prefill_launches(&mut self, traffic: &Traffic, launches: u64, t_s: f64, t0_s: f64) {
        if self.pf_marks.is_empty() {
            self.pf_marks.push_back((t0_s.min(t_s), [0.0; 4], 0.0));
        }
        self.pf_bytes += traffic.total();
        self.pf_flops += traffic.total_flops();
        self.pf_launches += launches;
        for (k, slot) in self.pf_kind.iter_mut().enumerate() {
            *slot += traffic.by_kind(k);
        }
        self.pf_marks.push_back((t_s, self.pf_kind, self.pf_flops));
        while self.pf_marks.len() > 2 && self.pf_marks[1].0 <= t_s - PF_WINDOW_S {
            self.pf_marks.pop_front();
        }
    }

    /// Updates the running prefill entry: `ms` since the request began.
    pub fn prefill_running(&mut self, ms: f64) {
        self.pf_ms = ms;
    }

    /// Closes the prefill entry: `ms` is the request's time to first token.
    pub fn prefill_done(&mut self, ms: f64) {
        self.pf_ms = ms;
        self.last_emit_s = None;
    }

    pub fn add(&mut self, s: StepSample) {
        let t = s.t_s;
        self.steps += 1;
        if let Some(p) = &s.parts {
            let (n, ms, all) = self.all.get_or_insert_default();
            *n += 1;
            *ms += s.wall_ms;
            all.iter_mut().zip(p).for_each(|(slot, ms)| *slot += ms);
        }
        self.win.push_back(s);
        while self.win.len() > 2 && self.win.front().is_some_and(|f| f.t_s < t - 1.0) {
            self.win.pop_front();
        }
    }

    /// What the card counted since the last call, of the prompt or of the reply.
    pub fn counted(&mut self, of_reply: bool, c: Counted) {
        self.counted_on(0, of_reply, c);
    }

    /// The same of card `card` of a model on several.
    pub fn counted_on(&mut self, card: usize, of_reply: bool, c: Counted) {
        self.card(card).counted[usize::from(of_reply)].add(c);
        self.last_emit_s = None;
    }

    /// This request's card counts, or `why` it does not.
    pub fn counting(&mut self, why: Option<&str>) {
        self.counting_on(0, why);
    }

    /// The same of card `card` of a model on several.
    pub fn counting_on(&mut self, card: usize, why: Option<&str>) {
        self.counts = true;
        self.card(card).refused = why.map(str::to_string);
    }

    pub(super) fn card(&mut self, card: usize) -> &mut CardTrace {
        if self.cards.len() <= card {
            self.cards.resize_with(card + 1, CardTrace::default);
        }
        &mut self.cards[card]
    }

    /// Why the newest window has no count.
    pub(super) fn uncounted(&self) -> Option<String> {
        let (i, why) = self.cards.iter().enumerate().find_map(|(i, c)| Some((i, c.refused.as_ref()?)))?;
        Some(if self.cards.len() > 1 { format!("card {i}: {why}") } else { why.clone() })
    }

    /// The request has ended: the block describes all of its reply from now on.
    pub fn finish(&mut self) {
        self.over = true;
        self.last_emit_s = None;
    }

    /// The `profile` JSON object over the window; rebuilt at most every 0.5 s.
    pub fn block(&mut self, now_s: f64, phase: &str) -> &str {
        self.refresh(now_s, phase);
        &self.block
    }

    /// Makes the next `refresh` rebuild the block whatever its age.
    pub fn invalidate(&mut self) {
        self.last_emit_s = None;
    }

    /// The block as last built (empty before the first `refresh`).
    pub fn block_str(&self) -> &str {
        &self.block
    }

    /// Rebuilds the block when it is at least 0.5 s old; returns whether it was rebuilt.
    pub fn refresh(&mut self, now_s: f64, phase: &str) -> bool {
        if let Some(last) = self.last_emit_s {
            if now_s - last < 0.5 && !self.block.is_empty() {
                return false;
            }
        }
        self.last_emit_s = Some(now_s);
        let mut j = format!("{{\"level\":0,\"phase\":\"{phase}\"");
        self.push_steps(&mut j);
        // TODO(rusty-bends-overhaul): where a card counts, no step's time stands without its traffic
        // or the reason why that is missing.
        let not_yet = (self.counts && self.steps > 0).then(|| NOT_YET.to_string());
        if let (None, Some(why)) = (self.newest(true), self.uncounted().or(not_yet)) {
            j.push_str(&format!(",\"hbm_why\":{}", crate::json::quote_json(&why)));
        }
        if self.pf_ms > 0.0 {
            self.push_prefill(&mut j);
        }
        j.push('}');
        self.block = j;
        true
    }

    /// What the cards counted, as the block shows it: the newest window of each, or all of an ended
    /// request.
    // TODO(rusty-bends-overhaul): traffic is shown only when every card of the model counted.
    pub(super) fn newest(&self, of_reply: bool) -> Option<Vec<Counted>> {
        let all = self.traced(of_reply, |t| if self.over { t.newest.map(|_| t.all) } else { t.newest })?;
        (!all.is_empty()).then_some(all)
    }

    pub(super) fn traced(&self, of_reply: bool, of: impl Fn(&Traced) -> Option<Counted>) -> Option<Vec<Counted>> {
        self.cards.iter().map(|c| of(&c.counted[usize::from(of_reply)])).collect()
    }

    /// The decode steps of the window: their time, the HBM flow and the split by phase.
    pub(super) fn push_steps(&self, j: &mut String) {
        let (mut dev, mut wall, mut by, mut fl) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (mut enq, mut lau, mut wai) = (0.0f64, 0.0f64, 0.0f64);
        let (mut gap, mut gmax) = (0.0f64, 0.0f64);
        let (mut n, mut gn, mut nm, mut np) = (0u64, 0u64, 0u64, 0u64);
        let mut hist = [0u64; GAP_BINS];
        let mut ph = [0.0f64; 4];
        let mut own = [0.0f64; 4];
        let mut kb = [0.0f64; 4];
        for s in &self.win {
            if s.wall_ms <= 0.0 {
                continue;
            }
            n += 1;
            wall += s.wall_ms;
            if s.marked {
                nm += 1;
                dev += s.dev_ms;
                enq += s.enqueue_us;
                lau += s.launch_us;
                wai += s.wait_ms;
                if let Some(g) = s.gap_ms {
                    gap += g;
                    gmax = gmax.max(g);
                    gn += 1;
                    hist[gap_bin(g)] += 1;
                }
            }
            if let Some(p) = &s.parts {
                np += 1;
                own.iter_mut().zip(p).for_each(|(slot, ms)| *slot += ms);
            }
            if let Some(tr) = &s.traffic {
                let tb = tr.total().max(1.0);
                by += tr.total();
                fl += tr.total_flops();
                // a marked launch is split over its launch-outstanding time, an unmarked one
                // over the interval between token arrivals (the only time measured for it)
                let over = if s.marked { s.dev_ms } else { s.wall_ms };
                for (p, slot) in ph.iter_mut().enumerate() {
                    *slot += over * tr.by_phase(p) / tb;
                }
                for (k, slot) in kb.iter_mut().enumerate() {
                    *slot += tr.by_kind(k);
                }
            }
        }
        // device timing is reported only when every launch of the window was marked
        let timed = n > 0 && nm == n;
        // the split the engine marked itself; an ended request's block is about all of its steps
        let split = n > 0 && np == n;
        if let (true, Some((steps, ms, parts))) = (split && self.over, &self.all) {
            (n, wall, own) = (*steps, *ms, *parts);
        }
        if n == 0 || wall <= 0.0 {
            return;
        }
        let nf = n as f64;
        j.push_str(&format!(
            ",\"window_steps\":{n},\"step_ms\":{}",
            jnum(wall / nf, 3)
        ));
        if split {
            dev = own[Phase::Verify as usize] + own[Phase::Draft as usize];
        }
        if timed || split {
            let busy = (dev / wall).min(1.0);
            j.push_str(&format!(
                ",\"dev_ms\":{},\"busy_pct\":{},\"idle_pct\":{}",
                jnum(dev / nf, 3),
                jnum(100.0 * busy, 2),
                jnum(100.0 * (1.0 - busy), 2),
            ));
        }
        if timed {
            j.push_str(&format!(
                ",\"gap_ms_mean\":{},\"gap_ms_max\":{},\"gap_hist\":[{},{},{},{},{}]",
                jnum(if gn > 0 { gap / gn as f64 } else { 0.0 }, 4),
                jnum(gmax, 4),
                hist[0],
                hist[1],
                hist[2],
                hist[3],
                hist[4],
            ));
            j.push_str(&format!(
                ",\"host\":{{\"enqueue_us\":{},\"launch_us\":{},\"wait_ms\":{}}}",
                jnum(enq / nf, 1),
                jnum(lau / nf, 1),
                jnum(wai / nf, 3),
            ));
        }
        let wall_s = wall / 1e3;
        if let Some(c) = self.newest(true) {
            j.push_str(&format!(",\"hbm\":{},\"hbm_basis\":\"{COUNTED}\"", counted_hbm(&c, true)));
        } else if by > 0.0 {
            j.push_str(&format!(
                ",\"hbm\":{{\"gbps\":{},\"gb_per_step\":{}",
                jnum(by / wall_s / 1e9, 1),
                jnum(by / nf / 1e9, 4),
            ));
            if timed && dev > 0.0 {
                j.push_str(&format!(
                    ",\"gbps_busy\":{}",
                    jnum(by / (dev / 1e3) / 1e9, 1)
                ));
            }
            for (k, name) in KIND_NAMES.iter().enumerate() {
                j.push_str(&format!(
                    ",\"{name}_gbps\":{}",
                    jnum(kb[k] / wall_s / 1e9, 1)
                ));
            }
            j.push_str(&format!(",\"peak_gbps\":{}}}", jnum(HBM_PEAK_GBPS, 0)));
        }
        if by > 0.0 {
            j.push_str(&format!(",\"tflops\":{}", jnum(fl / wall_s / 1e12, 2)));
        }
        if split || by > 0.0 {
            j.push_str(",\"split_ms\":{");
            for (p, name) in PHASE_NAMES.iter().enumerate() {
                if p > 0 {
                    j.push(',');
                }
                let ms = if split { own[p] } else { ph[p] };
                j.push_str(&format!("\"{name}\":{}", jnum(ms / nf, 3)));
            }
            j.push_str(if split {
                "},\"split_basis\":\"host clock: the time the host waited for the model's programs \
                 (verify) and the drafter's (drafts), the time it took to choose the tokens \
                 (readout) and everything else (other: uploads, prompts of other requests)\""
            } else if timed {
                "},\"split_basis\":\"dev_ms x share of the step's modelled HBM bytes\""
            } else {
                "},\"split_basis\":\"step_ms x share of the step's modelled HBM bytes \
                 (device time not measured for these launches)\""
            });
        }
        j.push_str(if split {
            ",\"timing_basis\":\"host clock: step_ms = interval between the ends of consecutive \
             steps, dev_ms = its part in which the host waited for the card's programs (upper \
             bound of device time)\""
        } else if timed {
            ",\"timing_basis\":\"host clock: dev_ms = launch call entered to tokens on the \
             host (upper bound of device time), gap = tokens on the host to the next launch \
             call\""
        } else {
            ",\"timing_basis\":\"host clock: step_ms = interval between consecutive \
             launches' tokens reaching the host; the launch calls are not marked, so device \
             time, idle gaps and the host split are not reported\""
        });
    }

    /// The request's prompt: the running average of its traffic and the newest window's.
    pub(super) fn push_prefill(&self, j: &mut String) {
        if let Some(c) = self.traced(false, |t| t.newest).filter(|c| !c.is_empty()) {
            let all = self.traced(false, |t| Some(t.all)).unwrap_or_default();
            j.push_str(&format!(
                ",\"prefill\":{{\"ms\":{},\"gb\":{},\"gbps\":{},\"launches\":{},\"basis\":\"{COUNTED}\",\"hbm\":{}}}",
                jnum(self.pf_ms, 1),
                jnum(all.iter().map(Counted::bytes).sum::<f64>() / 1e9, 3),
                jnum(all.iter().map(|c| c.bytes() / c.secs).sum::<f64>() / 1e9, 1),
                all.iter().map(|c| c.tiles).max().unwrap_or(0),
                counted_hbm(&c, false),
            ));
            return;
        }
        if self.counts && self.pf_launches == 0 {
            return;
        }
        let s = self.pf_ms / 1e3;
        j.push_str(&format!(
            ",\"prefill\":{{\"ms\":{},\"gb\":{},\"gbps\":{},\"tflops\":{},\"launches\":{}",
            jnum(self.pf_ms, 1),
            jnum(self.pf_bytes / 1e9, 3),
            jnum(self.pf_bytes / s / 1e9, 1),
            jnum(self.pf_flops / s / 1e12, 2),
            self.pf_launches,
        ));
        if self.pf_bytes > 0.0 {
            // running average by data kind (sums to `gbps`)
            for (k, name) in KIND_NAMES.iter().enumerate() {
                j.push_str(&format!(
                    ",\"{name}_gbps\":{}",
                    jnum(self.pf_kind[k] / s / 1e9, 1)
                ));
            }
        }
        if let (Some(a), Some(b)) = (self.pf_marks.front(), self.pf_marks.back()) {
            let dt = b.0 - a.0;
            if self.pf_marks.len() >= 2 && dt > 0.0 {
                // the tiles that finished in about the last second
                let kb: [f64; 4] = std::array::from_fn(|k| b.1[k] - a.1[k]);
                let tot: f64 = kb.iter().sum();
                j.push_str(&format!(
                    ",\"hbm\":{{\"gbps\":{},\"window_ms\":{},\"tiles\":{}",
                    jnum(tot / dt / 1e9, 1),
                    jnum(dt * 1e3, 1),
                    self.pf_marks.len() - 1,
                ));
                for (k, name) in KIND_NAMES.iter().enumerate() {
                    j.push_str(&format!(",\"{name}_gbps\":{}", jnum(kb[k] / dt / 1e9, 1)));
                }
                j.push_str(&format!(
                    ",\"tflops\":{},\"peak_gbps\":{}}}",
                    jnum((b.2 - a.2) / dt / 1e12, 2),
                    jnum(HBM_PEAK_GBPS, 0)
                ));
            }
        }
        j.push('}');
    }
}

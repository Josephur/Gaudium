//! `--circuit-breaker`: an opt-in watchdog (off by default) that ends a request whose model has
//! gone wrong: logits holding a NaN or an infinity, or a reply caught in a repetition loop.
//!
//! What it watches:
//!
//! - **Repetition loops**, on the host, from the tokens of every decode loop: a rolling n-gram
//!   detector finds the period at which the reply repeats itself, and a loop trips once it has
//!   repeated its period `--circuit-breaker-repeat` times over at least `--circuit-breaker-span`
//!   tokens (`cb_loop_step`, `cb_loop_need`).
//! - **NaN / infinity in logits the host reads** (the host-sampled and penalised steps), before
//!   the token is taken (`cb_logit_ok`).
//! - **NaN / infinity on the card, with `--circuit-breaker-nic`** (needs `--nic-firmware`): the
//!   NIC core with ARC number 68 scans the hidden state the head reads (the last layer's output
//!   rows) of every step the engine reports (`nic::watchdog`), beside the decode loop, which never
//!   waits for it. A NaN or an infinity any layer makes reaches that state. A trip ends the
//!   request at the next token; the tokens of the step or two before the answer came are already
//!   out.
//!
//! What it does then is the guard's (`cb_guard_step`): a NaN / infinity or a device fault ends
//! the request at once with an error; a loop spends up to `--circuit-breaker-nudges` nudges (a
//! higher temperature and repetition penalty for the following steps; off by default), then ends
//! it. A breaker without nudges only watches: the tokens of a request it does not end are the
//! tokens of the same build without it, and it keeps every decode loop the request would take
//! (`cb_fast_paths_kept`). Nudges change tokens: a breaker with nudges runs its requests in the
//! plain decode loop (no pipelined greedy loop, no speculative decoding) and says so at start.
//!
//! Every trip and nudge can be written to `--circuit-breaker-snapshot <file>` as one JSON line.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::json::JsonValue;
use crate::verified as v;

/// The front options (before the mode).
pub const FLAG: &str = "--circuit-breaker";
pub const NIC_FLAG: &str = "--circuit-breaker-nic";
pub const REPEAT_FLAG: &str = "--circuit-breaker-repeat";
pub const SPAN_FLAG: &str = "--circuit-breaker-span";
pub const NUDGES_FLAG: &str = "--circuit-breaker-nudges";
pub const SNAPSHOT_FLAG: &str = "--circuit-breaker-snapshot";

/// Periods a loop repeats before it trips, and the tokens it must span at least.
pub const DEFAULT_CYCLES: u64 = 8;
pub const DEFAULT_SPAN: u64 = 128;
pub const DEFAULT_NUDGES: u64 = 0;
/// What the flags accept (refused above, before the engine starts).
pub const MAX_CYCLES: u64 = 1024;
pub const MAX_SPAN: u64 = 1 << 20;
pub const MAX_NUDGES: u64 = 16;
/// Tokens of one n-gram, and the n-grams a repeat is looked for in (the longest period seen).
pub const NGRAM_LEN: usize = 8;
pub const WINDOW: usize = 256;
/// Snapshots a request keeps (the newest).
pub const SNAPSHOT_RING_CAP: u64 = 64;
/// Test hook: `<n>` plants a NaN in decode step `n` of every request (0 = the first), in what the
/// breaker reads: the host-read logits row, and with `--circuit-breaker-nic` the row the NIC core
/// scans (a buffer nothing reads after its step, so tokens do not change).
pub const TEST_NAN_ENV: &str = "GAUDIUM_CIRCUIT_BREAKER_TEST_NAN";

/// The step of the test hook, if set.
pub fn test_nan_step() -> Option<u64> {
    static STEP: OnceLock<Option<u64>> = OnceLock::new();
    *STEP.get_or_init(|| std::env::var(TEST_NAN_ENV).ok().and_then(|v| v.trim().parse().ok()))
}

/// The element the test hook plants its NaN at, and the NaN.
pub const TEST_NAN_ELEM: u64 = 17;
pub const TEST_NAN_BITS: u16 = 0x7fc0;

/// What the flags asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub nic: bool,
    pub cycles: u64,
    pub span: u64,
    pub nudges: u64,
    pub snapshot: Option<PathBuf>,
}

/// The front options as they are taken (any order, before the mode).
#[derive(Default, Debug)]
pub struct FrontOptions {
    on: bool,
    nic: bool,
    cycles: Option<u64>,
    span: Option<u64>,
    nudges: Option<u64>,
    snapshot: Option<PathBuf>,
}

fn count(name: &str, value: &str, max: u64) -> Result<u64, String> {
    let n: u64 = value.parse().map_err(|_| format!("{name} expects a whole number, got '{value}'"))?;
    if n > max {
        return Err(format!("{name} {n}: at most {max}"));
    }
    Ok(n)
}

impl FrontOptions {
    /// Takes one option (and its value) from `args[1..]`, and returns whether it took one.
    /// Later arguments are never looked at.
    pub fn take_one(&mut self, args: &mut Vec<String>) -> Result<bool, String> {
        let Some(name) = args.get(1).cloned() else {
            return Ok(false);
        };
        if name == FLAG || name == NIC_FLAG {
            if name == FLAG {
                self.on = true;
            } else {
                self.nic = true;
            }
            args.remove(1);
            return Ok(true);
        }
        if ![REPEAT_FLAG, SPAN_FLAG, NUDGES_FLAG, SNAPSHOT_FLAG].contains(&name.as_str()) {
            return Ok(false);
        }
        let value = match args.get(2) {
            Some(v) if !v.is_empty() && !v.starts_with("--") => v.clone(),
            _ => return Err(format!("{name} needs a value")),
        };
        match name.as_str() {
            REPEAT_FLAG => self.cycles = Some(count(REPEAT_FLAG, &value, MAX_CYCLES)?),
            SPAN_FLAG => self.span = Some(count(SPAN_FLAG, &value, MAX_SPAN)?),
            NUDGES_FLAG => self.nudges = Some(count(NUDGES_FLAG, &value, MAX_NUDGES)?),
            _ => self.snapshot = Some(PathBuf::from(value)),
        }
        args.drain(1..3);
        Ok(true)
    }

    /// The configuration (`None`: the breaker is off), or why the options do not go together.
    pub fn finish(self) -> Result<Option<Config>, String> {
        let knobs = self.nic || self.cycles.is_some() || self.span.is_some() || self.nudges.is_some() || self.snapshot.is_some();
        if !self.on {
            return if knobs {
                Err(format!("{NIC_FLAG}, {REPEAT_FLAG}, {SPAN_FLAG}, {NUDGES_FLAG} and {SNAPSHOT_FLAG} need {FLAG}"))
            } else {
                Ok(None)
            };
        }
        Ok(Some(Config {
            nic: self.nic,
            cycles: self.cycles.unwrap_or(DEFAULT_CYCLES),
            span: self.span.unwrap_or(DEFAULT_SPAN),
            nudges: self.nudges.unwrap_or(DEFAULT_NUDGES),
            snapshot: self.snapshot,
        }))
    }
}

static CONFIG: OnceLock<Config> = OnceLock::new();

/// Turns the breaker on for every request of this process. Called once from `main`.
pub fn configure(cfg: Config) {
    eprintln!(
        "[gaudium] circuit breaker on ({FLAG}): loops trip after {} periods and {} tokens{}; {}{}",
        cfg.cycles,
        cfg.span,
        if cfg.cycles == 0 { " (loop detection off)" } else { "" },
        if cfg.nic { "NaN / infinity scan on NIC core ARC 68 and of host-read logits" } else { "NaN / infinity check of host-read logits" },
        cfg.snapshot.as_ref().map(|p| format!("; snapshots to {}", p.display())).unwrap_or_default()
    );
    if cfg.nudges > 0 {
        eprintln!(
            "[gaudium] {NUDGES_FLAG} {}: a loop gets up to {} nudges before the request ends; requests decode in the plain loop (no pipelined greedy loop, no speculative decoding) so that a nudge can change the sampling, and a nudged reply is not token-identical",
            cfg.nudges, cfg.nudges
        );
    }
    let _ = CONFIG.set(cfg);
}

pub fn config() -> Option<&'static Config> {
    CONFIG.get()
}

/// Says, at a load, that the breaker does not watch the requests of `what` (an engine without
/// its hooks, or the batched lane sessions): never silently absent.
pub fn not_watched(what: &str) {
    if CONFIG.get().is_some() {
        eprintln!("[gaudium] {FLAG}: the requests of {what} are not watched (the breaker follows the decode loops of the Qwen3, Qwen4-MoE, Gemma 4 and Inkling 2 engines)");
    }
}

/// Whether a token the decode loop of `b`'s request made is handed over: not once the breaker
/// ended the request, and not the token its loop detector ends the request at. Every engine's
/// loops pass their tokens through this (`None`: no breaker).
pub fn passes(b: Option<&Breaker>, tok: i32) -> bool {
    match b {
        Some(b) if b.ended() => false,
        Some(b) => !matches!(b.token(tok), Verdict::End(_)),
        None => true,
    }
}

/// A logits row the host read for `b`'s request, at sequence position `pos`, before its token is
/// taken: an error with the breaker's reason when the row ends the request.
pub fn check_row(b: Option<&Breaker>, row: &[u16], pos: u64) -> Result<(), String> {
    match b.map(|b| b.logits(row, pos)) {
        Some(Verdict::End(msg)) => Err(msg),
        _ => Ok(()),
    }
}

/// The result of `b`'s request: a request the breaker ended fails with its reason; a failure it
/// did not cause (a launch, a grammar or a capture error, ...) is recorded as its fault event.
pub fn settle<T>(b: Option<&Breaker>, res: Result<T, String>) -> Result<T, String> {
    match (b, res) {
        (Some(b), Ok(_)) if b.ended() => Err(b.why().unwrap_or_else(|| "circuit breaker".into())),
        (Some(b), Err(e)) if !b.ended() => {
            b.fault(&e);
            Err(e)
        }
        (_, r) => r,
    }
}

/// May a request take the pipelined greedy loop or speculative decoding (`cb_fast_paths_kept`)?
pub fn fast_paths_kept() -> bool {
    v::cb_fast_paths_kept(CONFIG.get().is_some_and(|c| c.nudges > 0))
}

/// Pass the breaker settings to each vision row. A NIC scan uses that
/// child's independently staged image.
pub fn child_options() -> Vec<String> {
    CONFIG.get().map_or_else(Vec::new, row_options)
}

fn row_options(c: &Config) -> Vec<String> {
    let mut out = vec![FLAG.to_string(), REPEAT_FLAG.into(), c.cycles.to_string(), SPAN_FLAG.into(), c.span.to_string(), NUDGES_FLAG.into(), c.nudges.to_string()];
    if c.nic {
        out.push(NIC_FLAG.into());
    }
    if let Some(p) = &c.snapshot {
        out.push(SNAPSHOT_FLAG.into());
        out.push(p.display().to_string());
    }
    out
}

/// The first non-finite element of a BF16 row (`cb_logit_ok`): its index, bits and kind.
pub fn first_bad(row: &[u16]) -> Option<(usize, u16, &'static str)> {
    row.iter().enumerate().find(|(_, &b)| !v::cb_logit_ok(u64::from(b))).map(|(i, &b)| (i, b, kind_of(b)))
}

fn kind_of(bits: u16) -> &'static str {
    match v::cb_classify_bf16(u64::from(bits)) {
        v::CbLogitKind::CbNan => "NaN",
        v::CbLogitKind::CbInf => "infinity",
        v::CbLogitKind::CbFinite => "finite",
    }
}

/// The sampling of a step after `n` nudges: a higher temperature (at most 2), and on a request
/// that picks on the host, a higher repetition penalty.
pub fn nudged(temperature: f32, repetition: f32, n: u64) -> (f32, f32) {
    if n == 0 {
        return (temperature, repetition);
    }
    ((temperature + 0.25 * n as f32).min(2.0), repetition.max(1.0) + 0.15 * n as f32)
}

/// One record of the snapshot ring.
#[derive(Debug, Clone, PartialEq)]
pub struct Snapshot {
    pub seq: u64,
    /// Reply tokens seen when it was taken.
    pub tokens: u64,
    pub what: String,
    pub nudges: u64,
    pub ended: bool,
    pub recent: Vec<i32>,
}

impl Snapshot {
    fn json(&self) -> String {
        JsonValue::Object(vec![
            ("seq".into(), JsonValue::Int(self.seq as i64)),
            ("tokens".into(), JsonValue::Int(self.tokens as i64)),
            ("ended".into(), JsonValue::Bool(self.ended)),
            ("nudges".into(), JsonValue::Int(self.nudges as i64)),
            ("what".into(), JsonValue::Str(self.what.clone())),
            ("recent_tokens".into(), JsonValue::Array(self.recent.iter().map(|&t| JsonValue::Int(i64::from(t))).collect())),
        ])
        .dump()
    }
}

/// What the guard said to an observation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    Go,
    Nudge(u64),
    End(String),
}

/// The watcher of one request: the guard, the loop detector and the snapshot ring.
pub struct Watcher {
    cfg: Config,
    guard: v::CbGuardState,
    loops: v::CbLoopState,
    tokens: u64,
    last: VecDeque<i32>,
    seen: VecDeque<(u64, u64)>,
    ring: Vec<Option<Snapshot>>,
    ring_seq: u64,
}

fn ngram_hash(tokens: &VecDeque<i32>) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    h
}

impl Watcher {
    pub fn new(cfg: Config) -> Self {
        Self {
            cfg,
            guard: v::CbGuardState::CbWatching(0),
            loops: v::CbLoopState::CbLoopArmed(0, 0),
            tokens: 0,
            last: VecDeque::with_capacity(NGRAM_LEN),
            seen: VecDeque::with_capacity(WINDOW),
            ring: vec![None; SNAPSHOT_RING_CAP as usize],
            ring_seq: 0,
        }
    }

    pub fn ended(&self) -> bool {
        v::cb_is_aborted(self.guard.clone())
    }

    pub fn nudges(&self) -> u64 {
        v::cb_nudges_used(self.guard.clone())
    }

    pub fn snapshots(&self) -> impl Iterator<Item = &Snapshot> {
        self.ring.iter().flatten()
    }

    /// Runs one event through the guard; `what` describes it for an end or a nudge.
    fn event(&mut self, ev: v::CbEvent, what: impl FnOnce() -> String) -> Verdict {
        if self.ended() {
            return Verdict::End("the circuit breaker already ended this request".into());
        }
        let was = self.nudges();
        self.guard = v::cb_guard_step(self.guard.clone(), ev, self.cfg.nudges);
        if self.ended() {
            let msg = format!("circuit breaker: {}", what());
            self.snapshot(msg.clone());
            return Verdict::End(msg);
        }
        let now = self.nudges();
        if v::cb_is_nudge_active(self.guard.clone()) && now > was {
            // a fresh window for the tokens the nudge leads to
            self.loops = v::cb_loop_rearm(self.loops.clone());
            self.seen.clear();
            self.snapshot(format!("circuit breaker: {}; nudge {now} of {}", what(), self.cfg.nudges));
            return Verdict::Nudge(now);
        }
        Verdict::Go
    }

    /// The next token of the reply.
    pub fn token(&mut self, tok: i32) -> Verdict {
        let pos = self.tokens;
        self.tokens += 1;
        if self.last.len() == NGRAM_LEN {
            self.last.pop_front();
        }
        self.last.push_back(tok);
        if self.last.len() < NGRAM_LEN {
            return self.event(v::CbEvent::CbEvHealthy, String::new);
        }
        let h = ngram_hash(&self.last);
        // the period at which the reply repeats itself here: the distance to the last time this
        // n-gram ended; a token without one gets a key of its own (never a period: > WINDOW)
        let key = self.seen.iter().rev().find(|&&(_, ph)| ph == h).map_or(pos + 1 + WINDOW as u64, |&(pp, _)| pos - pp);
        if self.seen.len() == WINDOW {
            self.seen.pop_front();
        }
        self.seen.push_back((pos, h));
        self.loops = v::cb_loop_step(self.loops.clone(), key, v::cb_loop_need(key, self.cfg.cycles, self.cfg.span));
        if !v::cb_loop_is_tripped(self.loops.clone()) {
            return self.event(v::CbEvent::CbEvHealthy, String::new);
        }
        let (cycles, span) = (self.cfg.cycles, self.cfg.span);
        self.event(v::CbEvent::CbEvRepLoop, || {
            format!("repetition loop: the reply repeats every {key} tokens ({cycles} periods and at least {span} tokens) at reply token {pos}")
        })
    }

    /// A logits row the host read for the token at reply position `pos`.
    pub fn logits(&mut self, row: &[u16], pos: u64) -> Verdict {
        match first_bad(row) {
            None => self.event(v::CbEvent::CbEvHealthy, String::new),
            Some((i, bits, kind)) => self.event(v::CbEvent::CbEvNanInf, || {
                format!("{kind} in the logits (element {i}, bits {bits:#06x}) of the step for reply token {pos}")
            }),
        }
    }

    /// An answer of the NIC watchdog core about decode step `step` (`cb_scan_event`).
    pub fn scan(&mut self, fresh: bool, bad: u32, first: Option<(u32, u32, u16)>, step: u64) -> Verdict {
        self.event(v::cb_scan_event(fresh, u64::from(bad)), || {
            let (r, e, b) = first.unwrap_or((0, 0, 0));
            format!(
                "{} non-finite values in the hidden state the head reads, decode step {step} (first: {} at row {r}, element {e}, bits {b:#06x}; NIC core ARC 68)",
                bad,
                kind_of(b)
            )
        })
    }

    /// The request failed for a reason the breaker did not cause (a launch or a sync on the
    /// device, a grammar, a capture write, ...); the text says only that it failed and why.
    pub fn fault(&mut self, detail: &str) -> Verdict {
        self.event(v::CbEvent::CbEvHang, || format!("request failed: {detail}"))
    }

    fn snapshot(&mut self, what: String) {
        let slot = v::cb_ring_slot(self.ring_seq, SNAPSHOT_RING_CAP) as usize;
        let s = Snapshot { seq: self.ring_seq, tokens: self.tokens, what, nudges: self.nudges(), ended: self.ended(), recent: self.last.iter().copied().collect() };
        if let Some(p) = &self.cfg.snapshot {
            if let Err(e) = append_line(p, &s.json()) {
                eprintln!("[gaudium] {SNAPSHOT_FLAG} {}: {e}", p.display());
            }
        }
        eprintln!("[gaudium] {}", s.what);
        self.ring[slot] = Some(s);
        self.ring_seq += 1;
    }
}

fn append_line(path: &Path, line: &str) -> std::io::Result<()> {
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "{line}")
}

/// The breaker of one request, shared by the decode loop and the NIC watchdog's thread.
pub struct Breaker {
    watcher: Mutex<Watcher>,
    ended: AtomicBool,
    why: Mutex<Option<String>>,
    /// The nudges given so far (read by the plain decode loop at every step).
    nudges: AtomicU64,
    /// Logits rows the host read in this request (the test hook's step count).
    host_rows: AtomicU64,
}

impl Breaker {
    /// The breaker of a request that begins now (`None` when `--circuit-breaker` is off).
    pub fn begin() -> Option<Arc<Self>> {
        let cfg = CONFIG.get()?.clone();
        Some(Arc::new(Self::with(cfg)))
    }

    pub fn with(cfg: Config) -> Self {
        Self {
            watcher: Mutex::new(Watcher::new(cfg)),
            ended: AtomicBool::new(false),
            why: Mutex::new(None),
            nudges: AtomicU64::new(0),
            host_rows: AtomicU64::new(0),
        }
    }

    fn apply(&self, verdict: Verdict) -> Verdict {
        match &verdict {
            Verdict::End(msg) => {
                let mut why = self.why.lock().unwrap_or_else(|e| e.into_inner());
                if why.is_none() {
                    *why = Some(msg.clone());
                }
                self.ended.store(true, Ordering::Release);
            }
            Verdict::Nudge(n) => self.nudges.store(*n, Ordering::Release),
            Verdict::Go => {}
        }
        verdict
    }

    fn with_watcher(&self, f: impl FnOnce(&mut Watcher) -> Verdict) -> Verdict {
        let verdict = f(&mut self.watcher.lock().unwrap_or_else(|e| e.into_inner()));
        self.apply(verdict)
    }

    /// Has the breaker ended the request? (The decode loops see it as a cancellation.)
    pub fn ended(&self) -> bool {
        self.ended.load(Ordering::Acquire)
    }

    /// Why it ended the request.
    pub fn why(&self) -> Option<String> {
        self.why.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn nudges(&self) -> u64 {
        self.nudges.load(Ordering::Acquire)
    }

    pub fn token(&self, tok: i32) -> Verdict {
        self.with_watcher(|w| w.token(tok))
    }

    pub fn logits(&self, row: &[u16], pos: u64) -> Verdict {
        let i = self.host_rows.fetch_add(1, Ordering::AcqRel);
        if test_nan_step() == Some(i) && row.len() as u64 > TEST_NAN_ELEM {
            let mut planted = row.to_vec();
            planted[TEST_NAN_ELEM as usize] = TEST_NAN_BITS;
            eprintln!("[gaudium] {TEST_NAN_ENV}: a NaN planted in the logits row the host read for step {i}");
            return self.with_watcher(|w| w.logits(&planted, pos));
        }
        self.with_watcher(|w| w.logits(row, pos))
    }

    pub fn scan(&self, fresh: bool, bad: u32, first: Option<(u32, u32, u16)>, step: u64) -> Verdict {
        self.with_watcher(|w| w.scan(fresh, bad, first, step))
    }

    pub fn fault(&self, detail: &str) -> Verdict {
        self.with_watcher(|w| w.fault(detail))
    }

    pub fn snapshots(&self) -> Vec<Snapshot> {
        self.watcher.lock().unwrap_or_else(|e| e.into_inner()).snapshots().cloned().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(cycles: u64, span: u64, nudges: u64) -> Config {
        Config { nic: false, cycles, span, nudges, snapshot: None }
    }

    #[test]
    fn vision_row_keeps_the_selected_breaker_and_snapshot() {
        for nic in [false, true] {
            let config = Config { nic, snapshot: Some("trace.json".into()), ..cfg(4, 32, 2) };
            let mut argv = vec!["gaudium".to_string()];
            argv.extend(row_options(&config));
            let (parsed, rest) = take_all(argv).unwrap();
            assert_eq!(parsed, Some(config));
            assert_eq!(rest, ["gaudium"]);
        }
    }

    fn v(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    fn take_all(mut a: Vec<String>) -> Result<(Option<Config>, Vec<String>), String> {
        let mut f = FrontOptions::default();
        while f.take_one(&mut a)? {}
        Ok((f.finish()?, a))
    }

    #[test]
    fn options_and_their_defaults() {
        let (c, rest) = take_all(v(&["gaudium", FLAG, "--serve"])).unwrap();
        assert_eq!(c, Some(cfg(8, 128, 0)));
        assert_eq!(rest, v(&["gaudium", "--serve"]));
        let (c, _) = take_all(v(&["gaudium", NUDGES_FLAG, "2", FLAG, NIC_FLAG, REPEAT_FLAG, "4", SPAN_FLAG, "32", SNAPSHOT_FLAG, "/x.json"])).unwrap();
        assert_eq!(c, Some(Config { nic: true, cycles: 4, span: 32, nudges: 2, snapshot: Some(PathBuf::from("/x.json")) }));
        // the options are taken before the mode only
        let (c, rest) = take_all(v(&["gaudium", "--generate", FLAG])).unwrap();
        assert_eq!((c, rest.len()), (None, 3));
    }

    #[test]
    fn options_that_do_not_go_together_are_refused() {
        assert!(take_all(v(&["gaudium", NIC_FLAG])).unwrap_err().contains("need --circuit-breaker"));
        assert!(take_all(v(&["gaudium", REPEAT_FLAG, "3"])).is_err());
        assert!(take_all(v(&["gaudium", FLAG, REPEAT_FLAG, "1025"])).unwrap_err().contains("at most"));
        assert!(take_all(v(&["gaudium", FLAG, NUDGES_FLAG, "17"])).is_err());
        assert!(take_all(v(&["gaudium", FLAG, NUDGES_FLAG, "x"])).is_err());
        assert!(take_all(v(&["gaudium", FLAG, SNAPSHOT_FLAG, "--serve"])).is_err());
        assert!(take_all(v(&["gaudium", FLAG, SPAN_FLAG])).is_err());
    }

    #[test]
    fn non_finite_elements_are_found() {
        assert_eq!(first_bad(&[0x3f80, 0xc020, 0x0000, 0x8000, 0x7f7f, 0xff7f, 0x0001]), None);
        assert_eq!(first_bad(&[0x3f80, 0x7fc0, 0xff80]), Some((1, 0x7fc0, "NaN")));
        assert_eq!(first_bad(&[0x3f80, 0xff80]), Some((1, 0xff80, "infinity")));
    }

    fn run(w: &mut Watcher, toks: impl IntoIterator<Item = i32>) -> Vec<(u64, Verdict)> {
        let mut out = Vec::new();
        for t in toks {
            let at = w.tokens;
            match w.token(t) {
                Verdict::Go => {}
                Verdict::End(m) => {
                    out.push((at, Verdict::End(m)));
                    break;
                }
                other => out.push((at, other)),
            }
        }
        out
    }

    #[test]
    fn a_reply_that_repeats_a_passage_once_is_left_alone() {
        // a 40-token passage, then the same passage again (a copy, a repeated table row): one
        // repeat of its period is no loop
        let passage: Vec<i32> = (100..140).collect();
        let mut w = Watcher::new(cfg(DEFAULT_CYCLES, DEFAULT_SPAN, 0));
        let toks: Vec<i32> = passage.iter().chain(&passage).chain(&(200..300).collect::<Vec<_>>()).copied().collect();
        assert!(run(&mut w, toks).is_empty());
        // and a short run of one repeated token (a rule of dashes)
        let mut w = Watcher::new(cfg(DEFAULT_CYCLES, DEFAULT_SPAN, 0));
        let toks: Vec<i32> = (0..20).chain(std::iter::repeat_n(7, 60)).chain(20..40).collect();
        assert!(run(&mut w, toks).is_empty());
    }

    #[test]
    fn a_loop_ends_the_request_after_its_periods_and_span() {
        // a five-token phrase for ever: trips once it has repeated for 8 periods and 128 tokens
        let phrase = [101, 202, 303, 404, 505];
        let mut w = Watcher::new(cfg(DEFAULT_CYCLES, DEFAULT_SPAN, 0));
        let got = run(&mut w, (0..400).map(|i| phrase[i % 5]));
        assert_eq!(got.len(), 1, "{got:?}");
        let (at, Verdict::End(msg)) = &got[0] else { panic!("{got:?}") };
        assert!(msg.contains("repeats every 5 tokens"), "{msg}");
        // first n-gram repeat at token 12 (the 8-gram ending there began at 5); 128 more to trip
        assert!(*at >= 12 + 127 && *at <= 12 + 128 + 5, "tripped at {at}");
        assert!(w.ended());
        // a long period needs its periods, not only the span
        let mut w = Watcher::new(cfg(4, 16, 0));
        let got = run(&mut w, (0..2000).map(|i| (i % 100) as i32));
        let (at, _) = &got[0];
        assert!(*at >= 100 + 7 + 4 * 100 - 1, "tripped at {at}");
    }

    #[test]
    fn nudges_come_first_then_the_end() {
        let mut w = Watcher::new(cfg(2, 4, 2));
        let got = run(&mut w, std::iter::repeat_n(42, 60));
        let kinds: Vec<&Verdict> = got.iter().map(|(_, v)| v).collect();
        assert_eq!(kinds.len(), 3, "{got:?}");
        assert_eq!(kinds[0], &Verdict::Nudge(1));
        assert_eq!(kinds[1], &Verdict::Nudge(2));
        assert!(matches!(kinds[2], Verdict::End(_)));
        assert_eq!(w.snapshots().count(), 3);
    }

    #[test]
    fn loop_detection_off() {
        let mut w = Watcher::new(cfg(0, 0, 0));
        assert!(run(&mut w, std::iter::repeat_n(1, 1000)).is_empty());
    }

    #[test]
    fn a_nan_ends_the_request_at_once_whatever_the_nudges() {
        let mut w = Watcher::new(cfg(8, 128, 5));
        assert_eq!(w.logits(&[0x3f80, 0x3f80], 3), Verdict::Go);
        let Verdict::End(msg) = w.logits(&[0x3f80, 0x7fc1], 3) else { panic!() };
        assert!(msg.contains("NaN") && msg.contains("element 1"), "{msg}");
        assert_eq!(w.nudges(), 0);
        // and nothing brings it back
        assert!(matches!(w.token(5), Verdict::End(_)));
    }

    #[test]
    fn a_scan_ends_the_request_only_when_fresh_and_bad() {
        let mut w = Watcher::new(cfg(8, 128, 3));
        assert_eq!(w.scan(false, 9, Some((0, 1, 0x7fc0)), 4), Verdict::Go);
        assert_eq!(w.scan(true, 0, None, 5), Verdict::Go);
        let Verdict::End(msg) = w.scan(true, 2, Some((1, 17, 0xff80)), 6) else { panic!() };
        assert!(msg.contains("decode step 6") && msg.contains("infinity"), "{msg}");
        let mut w = Watcher::new(cfg(8, 128, 3));
        assert!(matches!(w.fault("sync decode step 3: status 26"), Verdict::End(_)));
    }

    #[test]
    fn a_breaker_is_shared_and_remembers_why() {
        let b = Arc::new(Breaker::with(cfg(8, 128, 0)));
        let b2 = Arc::clone(&b);
        std::thread::spawn(move || {
            b2.scan(true, 1, Some((0, 3, 0x7fc0)), 2);
        })
        .join()
        .unwrap();
        assert!(b.ended());
        assert!(b.why().unwrap().contains("NaN"));
        assert_eq!(b.snapshots().len(), 1);
    }

    #[test]
    fn nudge_sampling() {
        assert_eq!(nudged(0.0, 1.0, 0), (0.0, 1.0));
        assert_eq!(nudged(0.0, 1.0, 1), (0.25, 1.15));
        assert_eq!(nudged(1.9, 0.0, 2), (2.0, 1.3));
    }

    #[test]
    fn snapshots_are_json_lines() {
        let dir = std::env::temp_dir().join(format!("gaudium-cb-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let p = dir.join("snap.json");
        let _ = std::fs::remove_file(&p);
        let mut w = Watcher::new(Config { snapshot: Some(p.clone()), ..cfg(8, 128, 0) });
        w.logits(&[0x7f80], 0);
        let text = std::fs::read_to_string(&p).unwrap();
        let line = crate::json::parse_json(text.trim()).unwrap();
        assert_eq!(line.get("ended").and_then(|x| x.as_bool()), Some(true));
        assert!(line.get("what").and_then(|x| x.as_str()).unwrap().contains("infinity"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

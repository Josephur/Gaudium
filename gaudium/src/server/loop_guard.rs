//! The repetition guard: the server's default-on stop for a reply that repeats itself.
//!
//! A model can fall into a loop: it writes the same passage again and again, each copy making the
//! next one more likely, until the reply runs out of tokens. The guard reads every generation's
//! tokens as the server keeps them and cuts the reply once its tail has repeated a passage often
//! enough. The cut reply ends as one that ran out of tokens (`finish_reason: "length"`,
//! `gen_end_guarded`), and its details say that the guard cut it and at which period.
//!
//! **What counts as a loop.** For every period `p` up to [`MAX_PERIOD`] the guard keeps a run: the
//! number of tokens in a row that equal the token `p` places before them (`lg_run_step`). A run of
//! `r` at period `p` says that the last `r + p` tokens repeat every `p` tokens, exactly. The reply
//! is cut by the token with which a run reaches the threshold of its period (`lg_run_trips`):
//! `cb_loop_need(p, repeats, tokens)`, the larger of `repeats` whole periods and `tokens` tokens.
//! So a passage that is copied once, a table rule, or a few equal lines never cut a reply, and a
//! loop is cut after at most `max(repeats * p, tokens)` repeated tokens. A loop whose copies
//! differ (a counter that goes up) is not exact and is not cut; `max_tokens` stays the limit for
//! it.
//!
//! **The same cut for every decode method.** The guard is handed every token on its way into the
//! reply in the server's one token path (`run_prompt`), after the thinking budget and before the
//! text decoder, in order. It reads nothing else: no timing, no launch boundary, no draft. A
//! launch of several tokens can deliver tokens a launch of one token never does: those after the
//! guard's own cut, and those after the generation ended at a stop string or at the call limit.
//! The guard reads neither (`lg_reads`), and the tokens after its cut are dropped
//! (`lg_cut_absorbing`). So two runs that generate the same tokens (`K = 0`, any speculative
//! method, one stream or lanes) are cut at the same token, and a reply that is not cut is not
//! changed at all.
//!
//! The decisions are verified (`verified/loop_guard.bend`, `cb_loop_need` of
//! `verified/circuit_breaker.bend`, `gen_end_guarded` of `verified/tool_calls.bend`). The search
//! (the history window and one run per period) is host code, tested here against a plain
//! reference. `--circuit-breaker` (`circuit_breaker.rs`) is a different thing: an opt-in engine
//! watchdog that fails a request, also for a NaN; this guard needs no engine support.

use std::collections::VecDeque;

use crate::json::JsonValue;
use crate::verified as v;

/// The command-line option: `off`, or `<repeats>,<tokens>`.
pub const FLAG: &str = "--loop-guard";
/// The request field: `false`, `true`, or `{"repeats": N, "tokens": N}`.
pub const FIELD: &str = "gaudium_loop_guard";

/// Whole repeats of its period a loop makes before it is cut (0 = the guard is off).
pub const DEFAULT_REPEATS: u64 = 4;
/// Repeated tokens a loop spans at least before it is cut.
pub const DEFAULT_TOKENS: u64 = 2048;
/// What the option and the request field accept.
pub const MAX_REPEATS: u64 = 1024;
pub const MAX_TOKENS: u64 = 1 << 20;
/// The longest period the guard follows, in tokens (its history window).
pub const MAX_PERIOD: usize = 2048;

/// The guard's settings: of the server (`--loop-guard`), or of one request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    /// Whole repeats of the period (0 = off).
    pub repeats: u64,
    /// Repeated tokens at least.
    pub tokens: u64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            repeats: DEFAULT_REPEATS,
            tokens: DEFAULT_TOKENS,
        }
    }
}

fn count(what: &str, text: &str, min: u64, max: u64) -> Result<u64, String> {
    let n: u64 = text
        .trim()
        .parse()
        .map_err(|_| format!("{what} expects a whole number, got '{text}'"))?;
    if !(min..=max).contains(&n) {
        return Err(format!("{what} {n}: from {min} to {max}"));
    }
    Ok(n)
}

impl Config {
    /// The guard turned off.
    pub const OFF: Config = Config {
        repeats: 0,
        tokens: 0,
    };

    /// Is a request with these settings watched (`lg_watches`)?
    pub fn watches(&self) -> bool {
        v::lg_watches(self.repeats)
    }

    /// The value of `--loop-guard`: `off`, or `<repeats>,<tokens>`.
    pub fn parse_flag(value: &str) -> Result<Config, String> {
        let value = value.trim();
        if value == "off" {
            return Ok(Config::OFF);
        }
        let (r, t) = value.split_once(',').ok_or_else(|| {
            format!("{FLAG} expects 'off' or '<repeats>,<tokens>' (the default is {DEFAULT_REPEATS},{DEFAULT_TOKENS}), got '{value}'")
        })?;
        Ok(Config {
            repeats: count(&format!("{FLAG} repeats"), r, 1, MAX_REPEATS)?,
            tokens: count(&format!("{FLAG} tokens"), t, 1, MAX_TOKENS)?,
        })
    }

    /// The settings of one request: the server's, unless the request's `gaudium_loop_guard` says
    /// otherwise (`false`: off; `true`: on, with the server's values or the defaults when the
    /// server's guard is off; an object sets `repeats` and / or `tokens`). `Err`: a 400.
    pub fn of_request(server: Config, val: &JsonValue) -> Result<Config, String> {
        let on = if server.watches() {
            server
        } else {
            Config::default()
        };
        match val.get(FIELD) {
            None | Some(JsonValue::Null) => Ok(server),
            Some(JsonValue::Bool(false)) => Ok(Config::OFF),
            Some(JsonValue::Bool(true)) => Ok(on),
            Some(obj @ JsonValue::Object(entries)) => {
                if let Some((k, _)) = entries.iter().find(|(k, _)| k != "repeats" && k != "tokens") {
                    return Err(format!("'{FIELD}' has no field '{k}' (its fields: repeats, tokens)"));
                }
                let field = |key: &str, max: u64, fallback: u64| match obj.get(key) {
                    None | Some(JsonValue::Null) => Ok(fallback),
                    Some(x) => x
                        .as_u64()
                        .filter(|n| (1..=max).contains(n))
                        .ok_or_else(|| format!("'{FIELD}.{key}' must be a whole number from 1 to {max}")),
                };
                Ok(Config {
                    repeats: field("repeats", MAX_REPEATS, on.repeats)?,
                    tokens: field("tokens", MAX_TOKENS, on.tokens)?,
                })
            }
            Some(_) => Err(format!(
                "'{FIELD}' must be true, false or an object with 'repeats' and 'tokens'"
            )),
        }
    }

    /// The settings as `/props` reports them.
    pub fn props_json(&self) -> String {
        format!(
            "{{\"enabled\":{},\"repeats\":{},\"tokens\":{},\"max_period\":{MAX_PERIOD}}}",
            self.watches(),
            self.repeats,
            self.tokens
        )
    }

    /// The settings as the start log shows them.
    pub fn describe(&self) -> String {
        if self.watches() {
            format!(
                "a reply is cut once it has repeated a passage {} times over at least {} tokens (periods up to {MAX_PERIOD} tokens)",
                self.repeats, self.tokens
            )
        } else {
            "off".to_string()
        }
    }
}

/// Where the guard cut a reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cut {
    /// The period of the loop, in tokens (the shortest one that tripped).
    pub period: u64,
    /// The run at that period: the tokens that equalled the token one period before them.
    pub run: u64,
    /// Tokens of the reply up to and including the one that tripped the run.
    pub at: u64,
}

impl Cut {
    /// The cut as the `loop_guard` object of a reply's details.
    pub fn json(&self) -> String {
        format!(
            "{{\"cut\":true,\"period\":{},\"repeated_tokens\":{},\"at_token\":{}}}",
            self.period, self.run, self.at
        )
    }
}

/// What the reply does with a token the guard was handed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Take {
    /// It is part of the reply.
    Kept,
    /// It is part of the reply, and it cut the reply: it is the reply's last token.
    Last,
    /// It arrived after the cut: it is not part of the reply.
    Dropped,
}

/// The guard of one generation.
#[derive(Debug, Clone)]
pub struct Guard {
    state: v::LgState,
    /// `needs[p - 1]`: the threshold of period `p` (`cb_loop_need`).
    needs: Vec<u64>,
    /// `runs[p - 1]`: the run of period `p`.
    runs: Vec<u64>,
    /// The newest tokens, oldest first: at most `needs.len()` of them.
    hist: VecDeque<i32>,
    seen: u64,
    cut: Option<Cut>,
}

impl Guard {
    /// The guard of a generation that begins now; `None`: its request is not watched.
    pub fn begin(cfg: Config) -> Option<Self> {
        Self::with_window(cfg, MAX_PERIOD)
    }

    /// [`Guard::begin`] with periods up to `window` tokens.
    fn with_window(cfg: Config, window: usize) -> Option<Self> {
        if !cfg.watches() {
            return None;
        }
        let needs: Vec<u64> = (1..=window as u64)
            .map(|p| v::cb_loop_need(p, cfg.repeats, cfg.tokens))
            .collect();
        Some(Self {
            state: v::lg_begin(),
            runs: vec![0; needs.len()],
            hist: VecDeque::with_capacity(needs.len()),
            needs,
            seen: 0,
            cut: None,
        })
    }

    /// The reply was cut: no further token of its generation is kept.
    pub fn is_cut(&self) -> bool {
        v::lg_is_cut(self.state)
    }

    /// Where it was cut.
    pub fn cut(&self) -> Option<Cut> {
        self.cut
    }

    /// The next token on its way into the reply. `stopped`: the generation had ended before
    /// this token (its parser met a stop string or the call limit, or the client cancelled), and
    /// the launch that carried the end still delivers it. Every token goes through here, also after the cut: the guard's
    /// state changes only by `lg_step`.
    pub fn token(&mut self, tok: i32, stopped: bool) -> Take {
        let was_cut = self.is_cut();
        let tripped = if v::lg_reads(self.state, stopped) {
            self.read(tok)
        } else {
            None
        };
        self.state = v::lg_step(self.state, tripped.is_some());
        if was_cut {
            return Take::Dropped;
        }
        if !self.is_cut() {
            return Take::Kept;
        }
        if let Some((period, run)) = tripped {
            self.cut = Some(Cut {
                period,
                run,
                at: self.seen,
            });
        }
        Take::Last
    }

    /// Counts `tok` for the run of every period. `Some((period, run))`: a run reached its
    /// threshold with it (the shortest such period).
    fn read(&mut self, tok: i32) -> Option<(u64, u64)> {
        self.seen += 1;
        // The token `p` places back is the `p`-th newest of the history. A period longer than the
        // history has no such token yet: its run stays 0.
        let (older, newer) = self.hist.as_slices();
        let back = newer.iter().rev().chain(older.iter().rev());
        let mut tripped: Option<(u64, u64)> = None;
        for (i, ((run, &need), &prev)) in self.runs.iter_mut().zip(&self.needs).zip(back).enumerate() {
            *run = v::lg_run_step(*run, prev == tok);
            if tripped.is_none() && v::lg_run_trips(*run, need) {
                tripped = Some((i as u64 + 1, *run));
            }
        }
        if self.hist.len() == self.needs.len() {
            self.hist.pop_front();
        }
        self.hist.push_back(tok);
        tripped
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;

    fn cfg(repeats: u64, tokens: u64) -> Config {
        Config { repeats, tokens }
    }

    /// Feeds `toks`; the index of the token that cut the reply, and the cut.
    fn run(g: &mut Guard, toks: impl IntoIterator<Item = i32>) -> Option<(usize, Cut)> {
        for (i, t) in toks.into_iter().enumerate() {
            if g.token(t, false) == Take::Last {
                return Some((i, g.cut().unwrap()));
            }
        }
        None
    }

    /// The plain reference: the first index `n` at which, for some period `p <= window`, the
    /// tokens `n - r + 1 ..= n` all equal the token `p` before them with `r >= need(p)`; the
    /// shortest such period.
    fn reference(toks: &[i32], c: Config, window: usize) -> Option<(usize, u64)> {
        for n in 0..toks.len() {
            for p in 1..=window.min(n) {
                let need = (c.repeats * p as u64).max(c.tokens) as usize;
                if n + 1 < need + p {
                    continue;
                }
                if (n + 1 - need..=n).all(|i| toks[i] == toks[i - p]) {
                    return Some((n, p as u64));
                }
            }
        }
        None
    }

    /// A deterministic stream of small token ids.
    fn noise(seed: u64, n: usize, alphabet: u64) -> Vec<i32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s % alphabet) as i32
            })
            .collect()
    }

    #[test]
    fn the_defaults_and_the_flag() {
        assert_eq!(Config::default(), cfg(4, 2048));
        assert!(Config::default().watches());
        assert!(!Config::OFF.watches());
        assert_eq!(Config::parse_flag("off"), Ok(Config::OFF));
        assert_eq!(Config::parse_flag("8,512"), Ok(cfg(8, 512)));
        assert_eq!(Config::parse_flag(" 1 , 1 "), Ok(cfg(1, 1)));
        for bad in ["", "on", "4", "0,100", "4,0", "1025,10", "4,1048577", "a,b", "4,5,6"] {
            assert!(Config::parse_flag(bad).is_err(), "'{bad}' was accepted");
        }
        assert!(Config::default().describe().contains("4 times over at least 2048 tokens"));
        assert_eq!(Config::OFF.describe(), "off");
    }

    #[test]
    fn the_request_field() {
        let of = |server: Config, body: &str| Config::of_request(server, &parse_json(body).unwrap());
        let server = cfg(6, 300);
        assert_eq!(of(server, "{}"), Ok(server));
        assert_eq!(of(server, r#"{"gaudium_loop_guard":null}"#), Ok(server));
        assert_eq!(of(server, r#"{"gaudium_loop_guard":true}"#), Ok(server));
        assert_eq!(of(server, r#"{"gaudium_loop_guard":false}"#), Ok(Config::OFF));
        assert_eq!(of(server, r#"{"gaudium_loop_guard":{"tokens":64}}"#), Ok(cfg(6, 64)));
        assert_eq!(of(server, r#"{"gaudium_loop_guard":{"repeats":2,"tokens":9}}"#), Ok(cfg(2, 9)));
        // a server whose guard is off: a request stays off unless it asks
        assert_eq!(of(Config::OFF, "{}"), Ok(Config::OFF));
        assert_eq!(of(Config::OFF, r#"{"gaudium_loop_guard":true}"#), Ok(Config::default()));
        assert_eq!(of(Config::OFF, r#"{"gaudium_loop_guard":{"repeats":3}}"#), Ok(cfg(3, DEFAULT_TOKENS)));
        for bad in [
            r#"{"gaudium_loop_guard":1}"#,
            r#"{"gaudium_loop_guard":"off"}"#,
            r#"{"gaudium_loop_guard":{"repeats":0}}"#,
            r#"{"gaudium_loop_guard":{"tokens":0}}"#,
            r#"{"gaudium_loop_guard":{"repeats":1025}}"#,
            r#"{"gaudium_loop_guard":{"tokens":1.5}}"#,
            r#"{"gaudium_loop_guard":{"span":5}}"#,
        ] {
            assert!(of(server, bad).is_err(), "{bad} was accepted");
        }
    }

    #[test]
    fn an_unwatched_request_has_no_guard() {
        assert!(Guard::begin(Config::OFF).is_none());
        assert!(Guard::begin(cfg(1, 1)).is_some());
    }

    #[test]
    fn a_reply_that_repeats_a_little_is_left_alone() {
        // a passage copied once, a rule of 60 dashes, eight equal lines of 12 tokens: no loop
        let passage: Vec<i32> = (100..400).collect();
        let line: Vec<i32> = (500..512).collect();
        let mut toks: Vec<i32> = passage.iter().chain(&passage).copied().collect();
        toks.extend(std::iter::repeat_n(7, 60));
        for _ in 0..8 {
            toks.extend(&line);
        }
        toks.extend(600..900);
        let mut g = Guard::begin(Config::default()).unwrap();
        assert_eq!(run(&mut g, toks), None);
        assert!(!g.is_cut());
        assert_eq!(g.cut(), None);
    }

    #[test]
    fn a_loop_is_cut_at_its_threshold_and_stays_cut() {
        // 300 tokens of text, then a 90-token passage for ever: the run of period 90 starts with
        // the second copy and reaches max(4 * 90, 2048) = 2048 with the token at 300 + 90 + 2047
        let text: Vec<i32> = (1000..1300).collect();
        let phrase: Vec<i32> = (0..90).collect();
        let toks: Vec<i32> = text.iter().copied().chain((0..6000).map(|i| phrase[i % 90])).collect();
        let mut g = Guard::begin(Config::default()).unwrap();
        let (at, cut) = run(&mut g, toks.iter().copied()).unwrap();
        assert_eq!(at, 300 + 90 + 2047);
        assert_eq!(cut, Cut { period: 90, run: 2048, at: at as u64 + 1 });
        assert_eq!(cut.json(), r#"{"cut":true,"period":90,"repeated_tokens":2048,"at_token":2438}"#);
        // nothing after the cut is taken, and the cut does not move
        assert!(g.is_cut());
        assert_eq!(g.token(5, false), Take::Dropped);
        assert_eq!(g.token(6, true), Take::Dropped);
        assert_eq!(g.token(7, false), Take::Dropped);
        assert!(g.is_cut());
        assert_eq!(g.cut(), Some(cut));
        // a long period needs its repeats, not only the span: 4 * 700 tokens after the first copy
        let mut g = Guard::begin(Config::default()).unwrap();
        let (at, cut) = run(&mut g, (0..9000).map(|i| (i % 700) as i32)).unwrap();
        assert_eq!((at, cut.period, cut.run), (700 + 2800 - 1, 700, 2800));
        // one token for ever: period 1
        let mut g = Guard::begin(Config::default()).unwrap();
        let (at, cut) = run(&mut g, std::iter::repeat_n(42, 5000)).unwrap();
        assert_eq!((at, cut.period), (2048, 1));
    }

    #[test]
    fn a_passage_with_a_repeat_inside_is_still_a_loop() {
        // the period is A A B (A: 10 tokens, B: 10 others): an 8-gram of A recurs inside the
        // period, which a detector that follows only the nearest repeat of the last tokens loses
        let a: Vec<i32> = (0..10).collect();
        let b: Vec<i32> = (50..60).collect();
        let period: Vec<i32> = a.iter().chain(&a).chain(&b).copied().collect();
        let toks: Vec<i32> = (0..1000).map(|i| period[i % 30]).collect();
        let c = cfg(4, 200);
        let mut g = Guard::begin(c).unwrap();
        let (at, cut) = run(&mut g, toks.iter().copied()).unwrap();
        assert_eq!(cut.period, 30);
        assert_eq!(Some((at, 30)), reference(&toks, c, MAX_PERIOD));
    }

    #[test]
    fn a_loop_whose_copies_differ_is_not_cut() {
        // "item 1", "item 2", ...: every copy differs in one token
        let toks: Vec<i32> = (0..3000).flat_map(|i| [900, 901, 902, 10_000 + i, 903]).collect();
        let mut g = Guard::begin(cfg(4, 64)).unwrap();
        assert_eq!(run(&mut g, toks), None);
    }

    #[test]
    fn a_period_beyond_the_window_is_not_followed() {
        let toks: Vec<i32> = (0..40_000).map(|i| (i % (MAX_PERIOD + 1)) as i32).collect();
        let mut g = Guard::begin(cfg(1, 1)).unwrap();
        assert_eq!(run(&mut g, toks.iter().copied()), None);
        // and the longest period it follows is cut
        let toks: Vec<i32> = (0..3 * MAX_PERIOD).map(|i| (i % MAX_PERIOD) as i32).collect();
        let mut g = Guard::begin(cfg(1, 1)).unwrap();
        let (at, cut) = run(&mut g, toks).unwrap();
        assert_eq!((at, cut.period), (2 * MAX_PERIOD - 1, MAX_PERIOD as u64));
    }

    #[test]
    fn the_guard_agrees_with_the_plain_reference() {
        // noisy streams over small alphabets (many chance repeats), with a loop spliced in at
        // some point: the cut index and period are those of the definition, for several settings
        let mut cases = 0;
        for seed in 1..=40u64 {
            let alphabet = 2 + seed % 5;
            let mut toks = noise(seed, 150 + (seed as usize * 37) % 300, alphabet);
            let period = 1 + (seed as usize * 7) % 23;
            let body = noise(seed + 1000, period, alphabet + 3);
            if seed % 4 != 0 {
                toks.extend((0..400).map(|i| body[i % period]));
            }
            toks.extend(noise(seed + 2000, 100, alphabet));
            for c in [cfg(1, 1), cfg(2, 8), cfg(3, 40), cfg(4, 64), cfg(8, 16), cfg(1, 300)] {
                for window in [1usize, 5, 24, 64] {
                    let mut g = Guard::with_window(c, window).unwrap();
                    let got = run(&mut g, toks.iter().copied()).map(|(at, cut)| (at, cut.period));
                    assert_eq!(got, reference(&toks, c, window), "seed {seed} {c:?} window {window}");
                    cases += usize::from(got.is_some());
                }
            }
        }
        assert!(cases > 200, "only {cases} cuts were compared");
    }

    #[test]
    fn the_cut_does_not_depend_on_how_the_tokens_arrive() {
        // one generation, delivered one token a step (K = 0) or sixteen a step with the rest of
        // the step dropped after the cut (a speculative launch): the kept tokens are the same
        let toks: Vec<i32> = (0..500).chain((0..5000).map(|i| 700 + i % 37)).collect();
        let kept = |step: usize| {
            let mut g = Guard::begin(cfg(4, 256)).unwrap();
            let mut out = Vec::new();
            for launch in toks.chunks(step) {
                // the engine hands over its whole launch; the guard drops what follows the cut
                for &t in launch {
                    if g.token(t, false) != Take::Dropped {
                        out.push(t);
                    }
                }
                if g.is_cut() {
                    break; // the engine saw the cancel
                }
            }
            (out, g.cut())
        };
        let (one, cut) = kept(1);
        assert_eq!(cut.map(|c| (c.period, c.at)), Some((37, 500 + 37 + 256)));
        assert_eq!(one.len() as u64, cut.unwrap().at);
        for step in [2, 7, 16, 17, 64] {
            assert_eq!(kept(step), (one.clone(), cut), "step {step}");
        }
    }

    #[test]
    fn tokens_after_the_end_of_the_generation_are_not_read() {
        // The reply ends at a stop string with its third token. A launch of one token delivers
        // nothing more; a launch of sixteen still delivers its rest, a run of one token that
        // would trip the guard. Those tokens are kept as before, and none of them is read.
        let c = cfg(1, 4);
        let toks: Vec<i32> = [1, 2, 9].into_iter().chain(std::iter::repeat_n(9, 13)).collect();
        let mut g = Guard::begin(c).unwrap();
        for (i, &t) in toks.iter().enumerate() {
            assert_eq!(g.token(t, i > 2), Take::Kept, "token {i}");
        }
        assert!(!g.is_cut());
        assert_eq!(g.cut(), None);
        // the same tokens in a reply that has not ended are a loop
        let mut g = Guard::begin(c).unwrap();
        assert_eq!(run(&mut g, toks.iter().copied()).map(|(i, cut)| (i, cut.period)), Some((6, 1)));
        // the token that ends the generation is read like any other: it can still cut
        let mut g = Guard::begin(c).unwrap();
        let takes: Vec<Take> = [9, 9, 9, 9, 9].iter().map(|&t| g.token(t, false)).collect();
        assert_eq!(takes, [Take::Kept, Take::Kept, Take::Kept, Take::Kept, Take::Last]);
    }

    #[test]
    #[ignore = "a timing, printed: cargo test --release loop_guard::tests::cost -- --ignored --nocapture"]
    fn cost_per_token() {
        let toks = noise(7, 200_000, 50_000);
        let mut g = Guard::begin(Config::default()).unwrap();
        let t0 = std::time::Instant::now();
        assert_eq!(run(&mut g, toks.iter().copied()), None);
        let per = t0.elapsed().as_secs_f64() * 1e6 / toks.len() as f64;
        eprintln!("loop guard: {per:.2} us a token over {} tokens (periods up to {MAX_PERIOD})", toks.len());
    }
}

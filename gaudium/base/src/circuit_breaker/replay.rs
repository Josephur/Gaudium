//! The guard and the loop detector of a request as one machine, the same for the watcher of a decode loop and for a
//! whole reply run at once ([`replay_in_rust`]).
//!
//! The decode loops step it in Rust: they hold a card, and no call goes to Rattle then. With the feature `rattle`,
//! [`proved`] compares that Rust with the library in Rattle (`gaudium/rattle/rt/src/safety/circuit_breaker.rt`),
//! where each step is proved never to panic and to keep its contract: once, when the breaker is turned on, before any
//! card is taken.

use crate::verified as v;

/// What a token or an event does to a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step {
    Go,
    /// With the nudges given so far.
    Nudge(u64),
    End,
}

/// The guard and the loop detector of a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Machine {
    pub(super) guard: v::CbGuardState,
    pub(super) loops: v::CbLoopState,
}

impl Machine {
    pub(super) fn new() -> Self {
        Self { guard: v::CbGuardState::CbWatching(0), loops: v::CbLoopState::CbLoopArmed(0, 0) }
    }

    pub(super) fn ended(&self) -> bool {
        v::cb_is_aborted(self.guard)
    }

    pub(super) fn nudges(&self) -> u64 {
        v::cb_nudges_used(self.guard)
    }

    /// A token that repeats the reply at `period` goes to the detector: whether that makes a loop of it.
    pub(super) fn sees(&mut self, period: u64, cycles: u64, span: u64) -> bool {
        self.loops = v::cb_loop_step(self.loops, period, v::cb_loop_need(period, cycles, span));
        v::cb_loop_is_tripped(self.loops)
    }

    /// An event goes to the guard. A nudge gives the detector a fresh window.
    // TODO(rusty-bends-overhaul): a request that ended stays ended, and one that is not ended has at most
    // `max_nudges` nudges.
    pub(super) fn event(&mut self, ev: v::CbEvent, max_nudges: u64) -> Step {
        let was = self.nudges();
        self.guard = v::cb_guard_step(self.guard, ev, max_nudges);
        if self.ended() {
            return Step::End;
        }
        let now = self.nudges();
        if v::cb_is_nudge_active(self.guard) && now > was {
            self.loops = v::cb_loop_rearm(self.loops);
            return Step::Nudge(now);
        }
        Step::Go
    }
}

/// The verdict of a token in a [`Replayed`] reply.
pub const GO: u8 = 0;
pub const NUDGE: u8 = 1;
pub const END: u8 = 2;

/// Where a reply got to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Replayed {
    /// The verdict of each token, up to the one that ended the request.
    pub verdicts: Vec<u8>,
    /// The token behind them would take a count past 64 bits: the engine ends there.
    pub no_count: bool,
    /// The guard: 0 watching and 1 nudged with its nudges, 2 ended with what ended it (1 a NaN or an infinity, 2 a
    /// loop, 3 a fault).
    pub guard: (u8, u64),
    /// The detector: 0 armed or 1 tripped, the period it last saw, and for how many tokens in a row.
    pub detector: (u8, u64, u64),
}

fn guard_numbers(g: v::CbGuardState) -> (u8, u64) {
    match g {
        v::CbGuardState::CbWatching(n) => (0, n),
        v::CbGuardState::CbNudgeActive(n) => (1, n),
        v::CbGuardState::CbAborted(v::CbTripReason::CbReasonNanInf) => (2, 1),
        v::CbGuardState::CbAborted(v::CbTripReason::CbReasonRepLoop) => (2, 2),
        v::CbGuardState::CbAborted(v::CbTripReason::CbReasonHang) => (2, 3),
    }
}

/// A whole reply in Rust, token `i` repeating it at `periods[i]`: each goes through the [`Machine`] as
/// `Watcher::token` sends it, up to the token that ends the request.
#[doc(hidden)]
pub fn replay_in_rust(periods: &[u64], cycles: u64, span: u64, max_nudges: u64) -> Replayed {
    let (mut m, mut verdicts, mut no_count) = (Machine::new(), Vec::with_capacity(periods.len()), false);
    for &period in periods {
        // `cb_loop_need` ends the process over this product
        if cycles.checked_mul(period).is_none() {
            no_count = true;
            break;
        }
        let looped = m.sees(period, cycles, span);
        let step = m.event(if looped { v::CbEvent::CbEvRepLoop } else { v::CbEvent::CbEvHealthy }, max_nudges);
        verdicts.push(match step {
            Step::Go => GO,
            Step::Nudge(_) => NUDGE,
            Step::End => END,
        });
        if step == Step::End {
            break;
        }
    }
    let detector = match m.loops {
        v::CbLoopState::CbLoopArmed(period, streak) => (0, period, streak),
        v::CbLoopState::CbLoopTripped(period, streak) => (1, period, streak),
    };
    Replayed { verdicts, no_count, guard: guard_numbers(m.guard), detector }
}

#[cfg(feature = "rattle")]
pub use in_rattle::*;

#[cfg(feature = "rattle")]
mod in_rattle {
    use super::*;
    use crate::both::{self, Part, Same};
    use gaudium_rattle::safety::circuit_breaker as rattle;

    /// A whole reply by the library in Rattle.
    #[doc(hidden)]
    pub fn replay_in_rattle(periods: &[u64], cycles: u64, span: u64, max_nudges: u64) -> Replayed {
        let (verdicts, r) = rattle::replay(periods, cycles, span, max_nudges);
        Replayed { verdicts, no_count: r.no_count, guard: (r.guard.kind, r.guard.value), detector: (r.detector.state, r.detector.period, r.detector.streak) }
    }

    fn guard_of(number: u8) -> Option<v::CbGuardState> {
        Some(match number {
            0 => return None,
            1 => v::CbGuardState::CbAborted(v::CbTripReason::CbReasonNanInf),
            2 => v::CbGuardState::CbAborted(v::CbTripReason::CbReasonRepLoop),
            3 => v::CbGuardState::CbAborted(v::CbTripReason::CbReasonHang),
            n if n % 2 == 0 => v::CbGuardState::CbWatching(u64::from(n - 4) / 2),
            n => v::CbGuardState::CbNudgeActive(u64::from(n - 5) / 2),
        })
    }

    /// The guard of the snapshot (`cb_guard_step`) as the table that [`rattle::guard_table`] is.
    #[doc(hidden)]
    pub fn guard_table_in_rust(max_nudges: u64) -> Vec<u8> {
        const EVENTS: [v::CbEvent; 4] = [v::CbEvent::CbEvHealthy, v::CbEvent::CbEvNanInf, v::CbEvent::CbEvRepLoop, v::CbEvent::CbEvHang];
        let states = rattle::guard_states(max_nudges) as u8;
        let after = |s, ev| guard_of(s).map_or(0, |g| {
            let (kind, value) = guard_numbers(v::cb_guard_step(g, ev, max_nudges));
            rattle::guard_number(rattle::Guard { kind, value })
        });
        (0..states).flat_map(|s| EVENTS.map(|ev| after(s, ev))).collect()
    }

    /// The tokens of a reply that a check runs at most: a loop of the longest period that a watcher sees, as often as
    /// the flags let it be asked for, is longer.
    const CHECKED: u64 = 4096;

    /// Compares the Rust that steps the breaker of a request with the library in Rattle, for a breaker set like
    /// `cycles`, `span` and `max_nudges`: the guard in every state it can reach and every event, and the detector on
    /// replies that loop at a short and at a long period, through every nudge to the end.
    // TODO(rusty-bends-overhaul): the Rust that steps the guard while a card is held is the function that is proved:
    // an ended request stays ended, and no request gets more than `max_nudges` nudges.
    pub fn proved(cycles: u64, span: u64, max_nudges: u64) -> Result<(), String> {
        // what Rattle says is looked at here, and not only by `both`: in every mode but `rust` a difference is an error
        let differs = std::cell::Cell::new(false);
        let seen = |same: bool| differs.set(differs.get() || !same);
        let table = guard_table_in_rust(max_nudges);
        both::run(Part::SafetyCore, table.len(), || Same(table.clone()), || {
            let proved = rattle::guard_table(max_nudges);
            seen(proved == table);
            Same(proved)
        });
        if differs.get() {
            return Err(format!("the guard differs from the proved one ({max_nudges} nudges)"));
        }
        for period in [1, 5, super::super::WINDOW as u64] {
            // a run of one period: every token repeats the reply there, up to the end or as far as is checked
            let tokens = v::cb_loop_need(period, cycles, span).saturating_add(1).saturating_mul(max_nudges.saturating_add(1)).saturating_add(2).min(CHECKED);
            let reply = vec![period; tokens as usize];
            let ran = replay_in_rust(&reply, cycles, span, max_nudges);
            both::run(Part::SafetyCore, reply.len() * 8, || Same(ran.clone()), || {
                let proved = replay_in_rattle(&reply, cycles, span, max_nudges);
                seen(proved == ran);
                Same(proved)
            });
            if differs.get() {
                return Err(format!("the loop detector differs from the proved one (period {period}, {cycles} periods, {span} tokens, {max_nudges} nudges)"));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Config, Verdict, Watcher, NGRAM_LEN, WINDOW};
    use super::*;
    use std::collections::VecDeque;

    /// A fixed sequence of numbers that look random.
    struct Dice(u64);

    impl Dice {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let v = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((v ^ (v >> 31)) % n as u64) as usize
        }
    }


    /// The reply of a model that goes wrong in one of the ways a breaker is for: stretches of text, and stretches
    /// that repeat a phrase.
    fn reply(dice: &mut Dice) -> Vec<i32> {
        let mut toks = Vec::new();
        for _ in 0..1 + dice.below(6) {
            if dice.below(3) == 0 {
                toks.extend((0..dice.below(60)).map(|_| dice.below(50_000) as i32));
            } else {
                let phrase: Vec<i32> = (0..1 + dice.below(12)).map(|_| dice.below(40) as i32).collect();
                toks.extend(phrase.iter().cycle().take(dice.below(260)));
            }
        }
        toks
    }

    /// The periods that a watcher sees in a reply, found as `Watcher::token` finds them, and its verdicts. `cut` is
    /// the watcher's: it forgets what it has seen at each nudge.
    fn watched(toks: &[i32], cfg: &Config) -> (Vec<u64>, Vec<u8>) {
        let mut w = Watcher::new(cfg.clone());
        let (mut last, mut seen): (VecDeque<i32>, VecDeque<(u64, u64)>) = (VecDeque::new(), VecDeque::new());
        let (mut periods, mut verdicts) = (Vec::new(), Vec::new());
        for (pos, &tok) in toks.iter().enumerate() {
            let pos = pos as u64;
            if last.len() == NGRAM_LEN {
                last.pop_front();
            }
            last.push_back(tok);
            let verdict = w.token(tok);
            if last.len() < NGRAM_LEN {
                assert_eq!(verdict, Verdict::Go);
                continue;
            }
            let h = super::super::ngram_hash(&last);
            periods.push(seen.iter().rev().find(|&&(_, ph)| ph == h).map_or(pos + 1 + WINDOW as u64, |&(pp, _)| pos - pp));
            if seen.len() == WINDOW {
                seen.pop_front();
            }
            seen.push_back((pos, h));
            verdicts.push(match verdict {
                Verdict::Go => GO,
                Verdict::Nudge(_) => {
                    seen.clear();
                    NUDGE
                }
                Verdict::End(_) => END,
            });
            if verdicts.last() == Some(&END) {
                break;
            }
        }
        (periods, verdicts)
    }

    fn breaker(dice: &mut Dice) -> Config {
        Config { nic: false, cycles: dice.below(7) as u64, span: dice.below(70) as u64, nudges: dice.below(4) as u64, snapshot: None }
    }

    /// The machine run at once is the watcher of a decode loop: the same verdict for every token of 6,000 replies.
    #[test]
    fn a_reply_run_at_once_gets_the_verdicts_of_its_watcher() {
        let (mut dice, mut ended, mut nudged) = (Dice(7), 0, 0);
        for _ in 0..6000 {
            let cfg = breaker(&mut dice);
            let (periods, verdicts) = watched(&reply(&mut dice), &cfg);
            let ran = replay_in_rust(&periods, cfg.cycles, cfg.span, cfg.nudges);
            assert_eq!(ran.verdicts, verdicts, "{cfg:?} {periods:?}");
            assert!(!ran.no_count && ran.guard.1 <= cfg.nudges.max(3));
            ended += usize::from(ran.guard.0 == 2);
            nudged += usize::from(verdicts.contains(&NUDGE));
        }
        // the replies reach every way out
        assert!(ended > 500 && nudged > 500 && ended < 5500, "{ended} ended, {nudged} nudged");
    }

    #[test]
    fn a_count_past_64_bits_stops_the_run_where_the_engine_ends() {
        let ran = replay_in_rust(&[3, 3, u64::MAX / 2, 3], 4, 9, 0);
        assert_eq!((ran.verdicts.as_slice(), ran.no_count), (&[GO, GO][..], true));
        assert!(std::panic::catch_unwind(|| v::cb_loop_need(u64::MAX / 2, 4, 9)).is_err());
    }

    /// Rust and Rattle, on the replies of the watcher's test and on periods at the limits: every verdict, the guard
    /// and the detector at the end.
    #[cfg(feature = "rattle")]
    #[test]
    fn rust_and_rattle_run_a_reply_alike() {
        use crate::both::{compare, Part, Same};
        let (mut dice, mut runs) = (Dice(11), 0u32);
        let mut alike = |periods: &[u64], cycles, span, nudges| {
            compare(Part::SafetyCore, periods.len() * 8, || Same(replay_in_rust(periods, cycles, span, nudges)), || Same(replay_in_rattle(periods, cycles, span, nudges)));
            runs += 1;
        };
        for _ in 0..6000 {
            let cfg = breaker(&mut dice);
            let (periods, _) = watched(&reply(&mut dice), &cfg);
            alike(&periods, cfg.cycles, cfg.span, cfg.nudges);
        }
        // periods and settings that no reply gives: at the limits of the numbers, with counts that do not fit
        let odd = [0, 1, 2, 3, 255, 256, 257, 1 << 20, 1 << 32, u64::MAX / 3, u64::MAX - 1, u64::MAX];
        for _ in 0..6000 {
            let pick = |dice: &mut Dice| if dice.below(3) == 0 { odd[dice.below(odd.len())] } else { dice.below(9) as u64 };
            let same = pick(&mut dice);
            let periods: Vec<u64> = (0..dice.below(40)).map(|_| if dice.below(4) == 0 { pick(&mut dice) } else { same }).collect();
            alike(&periods, pick(&mut dice), pick(&mut dice), pick(&mut dice));
        }
        assert_eq!(runs, 12_000);
    }

    #[cfg(feature = "rattle")]
    #[test]
    fn the_guard_and_the_detector_are_the_proved_ones_for_every_setting_of_the_flags() {
        for nudges in 0..=super::super::MAX_NUDGES {
            assert_eq!(guard_table_in_rust(nudges).len(), (nudges as usize + 1) * 8 + 16);
            for (cycles, span) in [(0, 0), (1, 0), (8, 128), (2, 4), (1024, 1 << 20), (3, 1)] {
                proved(cycles, span, nudges).unwrap();
            }
        }
        // a table says what it is asked: another guard is not this one
        assert_ne!(guard_table_in_rust(2), gaudium_rattle::safety::circuit_breaker::guard_table(3)[..guard_table_in_rust(2).len()]);
    }
}

//! Several users in one pipeline of cards: what a card runs while its first waiting command still
//! waits for the card before it, and how far apart the drafted steps of different users enter the
//! pipeline.
//!
//! A card runs its commands in the order they came in. The last card also drafts: after a step of
//! user A it gets A's draft command, which takes nothing from the card before. When that command
//! came in behind a step of user B whose residual stream is still on the way, the card stood idle
//! until B's step was there. The steps of the users then closed up behind each other, and the card
//! ran `step A, step B, drafts A, drafts B` and waited for both steps to come round again.
//!
//! With [`LaneSpread::On`] such a command runs while the first one waits ([`LaneSpread::runs_next`]),
//! and so does the rollback that comes before it when the last step kept only some of its drafts.
//! The scheduler lets the drafted steps of different users in at least one last-card cycle apart
//! ([`EntryPace`]), so that the drafts of one user fall between the steps of the others. Neither
//! changes the order of two commands of one user, so the reply of every user stays the same.
//!
//! A card also runs every step whose input is here before a prompt tile. Where steps never stop
//! coming, on the card that limits the pipeline once enough users write, a new user's prompt was
//! not read until the others had finished. With the switch the tile gets a piece of its own after
//! [`STEPS_PER_TILE_PIECE`] steps ([`LaneSpread::tile_goes_first`]).

use std::collections::VecDeque;

/// Turns both parts on. Off without it.
pub const LANE_SPREAD_ENV: &str = "GAUDIUM_LANE_SPREAD";

/// Whether the users of one pipeline are spread ([`LANE_SPREAD_ENV`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LaneSpread {
    /// Every card runs its commands in the order they came in.
    #[default]
    Off,
    On,
}

impl LaneSpread {
    /// The value of [`LANE_SPREAD_ENV`]. Anything but 0 and 1 is refused instead of read as off.
    pub fn parse(value: Option<&str>) -> Result<Self, String> {
        match value {
            None | Some("0") => Ok(Self::Off),
            Some("1") => Ok(Self::On),
            Some(other) => Err(format!("{LANE_SPREAD_ENV} is 0 or 1, not {other:?}")),
        }
    }

    /// Resolves [`LANE_SPREAD_ENV`] for a pipeline of `stages` cards: unset defaults to
    /// [`Self::On`] when `stages > 1` and [`Self::Off`] on a single card; explicit `0` or `1`
    /// always wins and any other value is refused.
    // TODO(proof #1217): multi-card pipelines enable spread by default, single-card stays off,
    // and any explicit value other than `0` or `1` is refused before opening cards.
    pub fn parse_for_stages(value: Option<&str>, stages: usize) -> Result<Self, String> {
        match value {
            None => Ok(if stages > 1 { Self::On } else { Self::Off }),
            Some(_) => Self::parse(value),
        }
    }

    fn parse_env(result: Result<String, std::env::VarError>, stages: usize) -> Result<Self, String> {
        match result {
            Ok(v) => Self::parse_for_stages(Some(v.as_str()), stages),
            Err(std::env::VarError::NotPresent) => Self::parse_for_stages(None, stages),
            Err(std::env::VarError::NotUnicode(raw)) => {
                Err(format!("{LANE_SPREAD_ENV} is 0 or 1, not {raw:?}"))
            }
        }
    }

    pub fn from_env() -> Result<Self, String> {
        Self::parse_env(std::env::var(LANE_SPREAD_ENV), 1)
    }

    pub fn from_env_for_stages(stages: usize) -> Result<Self, String> {
        Self::parse_env(std::env::var(LANE_SPREAD_ENV), stages)
    }

    pub fn is_on(self) -> bool {
        self == Self::On
    }

    /// The place in `waiting` of the command a card runs now, if any.
    ///
    /// `front_ready`: what the first one takes from the card before is here. `free`: the command
    /// takes nothing from the card before. `numbered`: its answer carries its number; the other
    /// answers are told apart by their order alone. `shares_lane`: both are on one lane.
    // TODO(proof #1217): a waiting command runs before an earlier one only if it takes
    // nothing from the card before, no earlier waiting command is on its lane, and its answer
    // carries its number or every earlier waiting command's does.
    pub fn runs_next<C>(
        self,
        waiting: &VecDeque<C>,
        front_ready: bool,
        free: impl Fn(&C) -> bool,
        numbered: impl Fn(&C) -> bool,
        shares_lane: impl Fn(&C, &C) -> bool,
    ) -> Option<usize> {
        if waiting.is_empty() {
            return None;
        }
        if front_ready {
            return Some(0);
        }
        if !self.is_on() {
            return None;
        }
        (1..waiting.len()).find(|&at| {
            let cmd = &waiting[at];
            let told_apart = numbered(cmd);
            free(cmd) && waiting.iter().take(at).all(|earlier| !shares_lane(earlier, cmd) && (told_apart || numbered(earlier)))
        })
    }
}

/// Steps a card runs in a row while a prompt tile waits, before the tile gets a piece of its own.
pub const STEPS_PER_TILE_PIECE: u32 = 4;

impl LaneSpread {
    /// Whether a waiting prompt tile goes before the steps now. `steps_in_a_row`: steps the card
    /// ran since a tile last ran a piece, or since no tile waited.
    // TODO(proof #1217): with the switch a prompt tile whose input is here waits for at
    // most `STEPS_PER_TILE_PIECE` steps of other lanes on its card; without it steps always go first.
    pub fn tile_goes_first(self, steps_in_a_row: u32) -> bool {
        self.is_on() && steps_in_a_row >= STEPS_PER_TILE_PIECE
    }
}

/// The longest a drafted step is held back, whatever the cards measured.
pub const MAX_GAP_US: u64 = 100_000;

/// How much one new measurement moves a mean.
const WEIGHT: f64 = 0.125;

/// How far apart the drafted steps of different users enter the pipeline.
///
/// The gap is the time the drafting card needs for one drafted step and half of its drafts, from
/// its own measurements. One user alone and steps without drafts are never held.
#[derive(Clone, Debug, Default)]
pub struct EntryPace {
    step_us: f64,
    draft_us: f64,
    /// The lane of the last drafted step that entered, and when.
    last: Option<(usize, u64)>,
}

fn mean(old: f64, new: f64) -> f64 {
    if !new.is_finite() || new <= 0.0 {
        old
    } else if old <= 0.0 {
        new
    } else {
        old + WEIGHT * (new - old)
    }
}

impl EntryPace {
    /// The drafting card ran a drafted step in `us` microseconds.
    pub fn note_step(&mut self, us: f64) {
        self.step_us = mean(self.step_us, us);
    }

    /// The drafting card drafted for `us` microseconds.
    pub fn note_draft(&mut self, us: f64) {
        self.draft_us = mean(self.draft_us, us);
    }

    /// Zero until the card measured both.
    pub fn gap_us(&self) -> u64 {
        if self.step_us <= 0.0 || self.draft_us <= 0.0 {
            return 0;
        }
        ((self.step_us + self.draft_us / 2.0) as u64).min(MAX_GAP_US)
    }

    /// How long a drafted step of `lane` still waits at `now_us`. `None`: it enters now.
    // TODO(proof #1217): a drafted step waits at most `MAX_GAP_US` after the last one
    // that entered, and never behind a step of its own lane.
    pub fn wait_us(&self, lane: usize, now_us: u64) -> Option<u64> {
        let (last_lane, at) = self.last?;
        if last_lane == lane {
            return None;
        }
        let gap = self.gap_us();
        let left = at.saturating_add(gap).saturating_sub(now_us).min(gap);
        (left > 0).then_some(left)
    }

    /// A drafted step of `lane` entered at `now_us`.
    pub fn entered(&mut self, lane: usize, now_us: u64) {
        self.last = Some((lane, now_us));
    }
}

/// What the scheduler does with the steps that are ready.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NextStep<L> {
    /// The step of this lane enters.
    Enters(L),
    /// All are held; the first may enter after so many microseconds.
    Held(u64),
    Nothing,
}

/// The first of the `ready` lanes that need not wait, or how long until the first one may enter.
///
/// `wait_us` is asked once for a lane. Asked again, a wait may have run out in between: a scheduler
/// that held the step before and sees no wait now would sleep until a card answers, which never
/// happens when the cards have nothing to do.
// TODO(proof #1217): with a ready lane the answer is never `Nothing`.
pub fn next_step<L>(ready: impl IntoIterator<Item = L>, mut wait_us: impl FnMut(&L) -> Option<u64>) -> NextStep<L> {
    let mut first: Option<u64> = None;
    for lane in ready {
        match wait_us(&lane) {
            None => return NextStep::Enters(lane),
            Some(us) => first = Some(first.map_or(us, |f| f.min(us))),
        }
    }
    first.map_or(NextStep::Nothing, NextStep::Held)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ready_step_enters_or_wakes_the_scheduler_at_every_moment_of_its_wait() {
        let mut pace = EntryPace::default();
        pace.note_step(300.0);
        pace.note_draft(100.0);
        pace.entered(0, 1_000);
        for now in 1_000..1_400 {
            let left = 1_350u64.saturating_sub(now);
            let expected = if left > 0 { NextStep::Held(left) } else { NextStep::Enters(1) };
            // The wait runs out between two looks of a clock that moves with every look.
            let mut looks = 0;
            let got = next_step([1usize], |&lane| {
                looks += 1;
                pace.wait_us(lane, now + looks - 1)
            });
            assert_eq!((got, looks), (expected, 1), "at {now}");
        }
        // The step after a user's own is not held, in whichever order the lanes are asked.
        assert_eq!(next_step([1, 0], |&lane| pace.wait_us(lane, 1_100)), NextStep::Enters(0));
        assert_eq!(next_step([2, 1], |&lane| (lane == 1).then_some(5).or(Some(9))), NextStep::Held(5));
        assert_eq!(next_step([0usize; 0], |_| None), NextStep::Nothing);
    }

    /// A command of the model: its lane, whether it waits for the card before, whether its answer
    /// carries its number.
    #[derive(Clone, Copy, Debug, PartialEq)]
    struct Cmd {
        lane: usize,
        takes_input: bool,
        numbered: bool,
    }

    const fn step(lane: usize) -> Cmd {
        Cmd { lane, takes_input: true, numbered: true }
    }
    const fn draft(lane: usize) -> Cmd {
        Cmd { lane, takes_input: false, numbered: true }
    }
    const fn rollback(lane: usize) -> Cmd {
        Cmd { lane, takes_input: false, numbered: false }
    }

    fn next(spread: LaneSpread, waiting: &[Cmd], front_ready: bool) -> Option<usize> {
        let waiting: VecDeque<Cmd> = waiting.iter().copied().collect();
        spread.runs_next(&waiting, front_ready, |c| !c.takes_input, |c| c.numbered, |a, b| a.lane == b.lane)
    }

    #[test]
    fn the_switch_is_off_unless_it_says_one() {
        assert_eq!(LaneSpread::parse(None), Ok(LaneSpread::Off));
        assert_eq!(LaneSpread::parse(Some("0")), Ok(LaneSpread::Off));
        assert_eq!(LaneSpread::parse(Some("1")), Ok(LaneSpread::On));
        for bad in ["", "on", "true", "2", " 1"] {
            let err = LaneSpread::parse(Some(bad)).unwrap_err();
            assert!(err.contains(LANE_SPREAD_ENV) && err.contains("0 or 1"), "{err}");
        }
    }

    #[test]
    fn multi_stage_pipelines_default_lane_spread_on_with_explicit_opt_out() {
        assert_eq!(LaneSpread::parse_for_stages(None, 0), Ok(LaneSpread::Off));
        assert_eq!(LaneSpread::parse_for_stages(None, 1), Ok(LaneSpread::Off));
        assert_eq!(LaneSpread::parse_for_stages(None, 2), Ok(LaneSpread::On));
        assert_eq!(LaneSpread::parse_for_stages(None, 4), Ok(LaneSpread::On));
        #[cfg(unix)]
        let raw_bad = <std::ffi::OsString as std::os::unix::ffi::OsStringExt>::from_vec(vec![0xff]);
        #[cfg(not(unix))]
        let raw_bad = std::ffi::OsString::from("bad");
        for stages in [1, 2, 4] {
            assert_eq!(LaneSpread::parse_for_stages(Some("0"), stages), Ok(LaneSpread::Off));
            assert_eq!(LaneSpread::parse_for_stages(Some("1"), stages), Ok(LaneSpread::On));
            assert!(LaneSpread::parse_for_stages(Some("auto"), stages).is_err());
            let non_utf8 = LaneSpread::parse_env(
                Err(std::env::VarError::NotUnicode(raw_bad.clone())),
                stages,
            )
            .unwrap_err();
            assert!(non_utf8.contains(LANE_SPREAD_ENV) && non_utf8.contains("0 or 1"), "{non_utf8}");
        }
    }

    #[test]
    fn a_ready_first_command_always_runs_first() {
        for spread in [LaneSpread::Off, LaneSpread::On] {
            assert_eq!(next(spread, &[], true), None);
            assert_eq!(next(spread, &[], false), None);
            assert_eq!(next(spread, &[step(1), draft(0)], true), Some(0));
            assert_eq!(next(spread, &[rollback(0), draft(0)], true), Some(0));
        }
    }

    #[test]
    fn without_the_switch_nothing_runs_past_a_waiting_step() {
        assert_eq!(next(LaneSpread::Off, &[step(1), draft(0)], false), None);
        assert_eq!(next(LaneSpread::Off, &[step(1), step(2), draft(0), rollback(3)], false), None);
    }

    #[test]
    fn drafts_of_another_user_run_while_a_step_waits_for_the_card_before() {
        let on = LaneSpread::On;
        assert_eq!(next(on, &[step(1), draft(0)], false), Some(1));
        // The first one that may, not a later one.
        assert_eq!(next(on, &[step(1), step(2), draft(0), draft(3)], false), Some(2));
        // Never past a command of its own lane, whatever that is.
        assert_eq!(next(on, &[step(1), draft(1)], false), None);
        assert_eq!(next(on, &[step(1), rollback(1), draft(1)], false), None);
        assert_eq!(next(on, &[step(1), step(0), draft(0), draft(2)], false), Some(3));
        // A step never overtakes: the residual streams arrive in the order of the steps.
        assert_eq!(next(on, &[step(1), step(2)], false), None);
        // A rollback of another user runs too, and behind it that user's drafts.
        assert_eq!(next(on, &[step(1), rollback(0), draft(0)], false), Some(1));
        assert_eq!(next(on, &[step(1), rollback(2), rollback(0)], false), Some(1));
        // But answers without a number come in the order of their commands.
        assert_eq!(next(on, &[step(1), rollback(1), rollback(0)], false), None);
        assert_eq!(next(on, &[step(1), rollback(1), rollback(0), draft(2)], false), Some(3));
    }

    /// Every order the rule can produce keeps the commands of each lane, the steps, and the
    /// commands answered without a number in the order they came in.
    #[test]
    fn whatever_runs_first_no_lane_and_no_unnumbered_answer_changes_order() {
        let kinds: [fn(usize) -> Cmd; 3] = [step, draft, rollback];
        // All queues of four commands over three lanes, every pattern of arriving inputs.
        for code in 0..(9usize.pow(4)) {
            let mut queue = Vec::new();
            let mut c = code;
            for _ in 0..4 {
                queue.push(kinds[c % 3]((c / 3) % 3));
                c /= 9;
            }
            for arrivals in 0..16u32 {
                let mut waiting: VecDeque<(usize, Cmd)> = queue.iter().copied().enumerate().collect();
                let mut ran = Vec::new();
                let mut round = 0;
                while !waiting.is_empty() {
                    // In a round whose bit is clear the first command's input is not here yet.
                    let here = round >= 4 || arrivals >> round & 1 == 1;
                    round += 1;
                    let front_ready = !waiting[0].1.takes_input || here;
                    let at = LaneSpread::On.runs_next(
                        &waiting,
                        front_ready,
                        |(_, c)| !c.takes_input,
                        |(_, c)| c.numbered,
                        |(_, a), (_, b)| a.lane == b.lane,
                    );
                    if let Some(at) = at {
                        ran.push(waiting.remove(at).unwrap());
                    }
                }
                let kept = |keep: &dyn Fn(&Cmd) -> bool| {
                    let got: Vec<usize> = ran.iter().filter(|(_, c)| keep(c)).map(|(i, _)| *i).collect();
                    got.windows(2).all(|w| w[0] < w[1])
                };
                for lane in 0..3 {
                    assert!(kept(&|c| c.lane == lane), "lane {lane} of {queue:?} ran as {ran:?}");
                }
                assert!(kept(&|c| c.takes_input), "steps of {queue:?} ran as {ran:?}");
                assert!(kept(&|c| !c.numbered), "unnumbered of {queue:?} ran as {ran:?}");
                assert_eq!(ran.len(), queue.len());
            }
        }
    }

    #[test]
    fn a_waiting_tile_gets_its_piece_after_a_few_steps_only_with_the_switch() {
        for steps in [0, 1, STEPS_PER_TILE_PIECE - 1, STEPS_PER_TILE_PIECE, STEPS_PER_TILE_PIECE + 1, u32::MAX] {
            assert!(!LaneSpread::Off.tile_goes_first(steps));
            assert_eq!(LaneSpread::On.tile_goes_first(steps), steps >= STEPS_PER_TILE_PIECE);
        }
    }

    #[test]
    fn nothing_is_held_before_the_card_measured_a_step_and_a_draft() {
        let mut pace = EntryPace::default();
        assert_eq!(pace.gap_us(), 0);
        pace.entered(0, 1_000);
        assert_eq!(pace.wait_us(1, 1_000), None);
        pace.note_step(9_000.0);
        assert_eq!((pace.gap_us(), pace.wait_us(1, 1_000)), (0, None));
        pace.note_draft(6_000.0);
        assert_eq!(pace.gap_us(), 12_000);
        assert_eq!(pace.wait_us(1, 1_000), Some(12_000));
    }

    #[test]
    fn another_users_drafted_step_enters_one_gap_after_the_last_and_ones_own_at_once() {
        let mut pace = EntryPace::default();
        pace.note_step(9_120.0);
        pace.note_draft(6_100.0);
        assert_eq!(pace.gap_us(), 12_170);
        assert_eq!(pace.wait_us(0, 0), None, "nothing entered yet");
        pace.entered(0, 50_000);
        assert_eq!(pace.wait_us(0, 50_001), None, "one user alone is never held");
        assert_eq!(pace.wait_us(1, 50_000), Some(12_170));
        assert_eq!(pace.wait_us(1, 60_000), Some(2_170));
        assert_eq!(pace.wait_us(1, 62_170), None);
        assert_eq!(pace.wait_us(1, 90_000), None);
        pace.entered(1, 62_170);
        assert_eq!(pace.wait_us(0, 62_170), Some(12_170));
        assert_eq!(pace.wait_us(2, 70_000), Some(4_340));
    }

    #[test]
    fn the_gap_follows_the_measurements_and_stays_bounded() {
        let mut pace = EntryPace::default();
        pace.note_step(8_000.0);
        pace.note_draft(4_000.0);
        assert_eq!(pace.gap_us(), 10_000);
        // Nonsense leaves the means alone.
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            pace.note_step(bad);
            pace.note_draft(bad);
        }
        assert_eq!(pace.gap_us(), 10_000);
        for _ in 0..200 {
            pace.note_step(16_000.0);
            pace.note_draft(8_000.0);
        }
        assert!((19_990..=20_000).contains(&pace.gap_us()), "{}", pace.gap_us());
        for _ in 0..200 {
            pace.note_step(1e12);
        }
        assert_eq!(pace.gap_us(), MAX_GAP_US);
        // Neither the end of time nor a clock that ran backwards makes a hold longer.
        pace.entered(3, u64::MAX - 5);
        assert_eq!(pace.wait_us(0, u64::MAX), None);
        assert_eq!(pace.wait_us(0, 0), Some(MAX_GAP_US));
    }
}

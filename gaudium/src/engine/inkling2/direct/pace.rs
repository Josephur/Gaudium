//! What the steps of a load take, and how many drafts a step checks by that.

use std::collections::BTreeMap;

use super::draft::step_rows;
use crate::engine::shared::spec::{DraftBudget, Quote, StepCost, StepTook};

/// The steps of one shape: how many there were, their milliseconds, and those of the last three.
#[derive(Clone, Copy, Default)]
struct Took {
    steps: u64,
    ms: f64,
    last: [f64; 3],
}

impl Took {
    fn add(&mut self, ms: f64) {
        self.last[(self.steps % 3) as usize] = ms;
        self.steps += 1;
        self.ms += ms;
    }

    /// The middle one of the last three, so that one stalled step does not set the time; before there are
    /// three, the shortest.
    fn typical(&self) -> f64 {
        let mut last = self.last;
        let some = &mut last[..self.steps.min(3) as usize];
        some.sort_by(f64::total_cmp);
        some[some.len() / 3]
    }

    /// The longest of the last three, `None` before the first.
    fn longest(&self) -> Option<f64> {
        (self.steps > 0).then(|| self.last.into_iter().fold(0.0, f64::max))
    }
}

/// What the steps of a load took, by their shape: the lanes, the context chunks and the rows of each. And
/// how much longer than guessed the preparations of its steps took: that is work of the host, which may have
/// other work.
#[derive(Default)]
pub(super) struct Pace {
    steps: BTreeMap<(usize, u64, u64), Took>,
    prepared: Took,
    /// The preparations of the drafter's blocks in front of them, in milliseconds.
    blocks: Took,
}

/// Milliseconds a shape takes before it was timed, by its rows (FP8 experts, short contexts, measured): of
/// one lane, of several, and of the attention of each row of every lane more.
const OWN_MS: [f64; 5] = [8.4, 11.3, 14.2, 20.0, 32.0];
const SHARED_MS: [f64; 5] = [9.4, 13.6, 16.6, 22.3, 32.0];
const LANE_ROW_MS: f64 = 1.2;
/// Those of each further chunk of the context of every lane, by the lane's rows. Measured to 64 chunks.
const CHUNK_MS: [f64; 5] = [0.09, 0.13, 0.15, 0.18, 0.25];
/// Milliseconds the programs of a step take to prepare: of one lane, and of several by their rows.
const PREPARE_MS: [f64; 5] = [50.0, 55.0, 65.0, 85.0, 85.0];
const PREPARE_SHARED_MS: [f64; 5] = [400.0, 600.0, 700.0, 900.0, 1600.0];
/// The same of the drafter's block in front of it, before one was timed. They took 1 to 7.
const PREPARE_BLOCK_MS: f64 = 7.0;
/// The part more that each chunk of the context adds to the first.
const PREPARE_CHUNK: f64 = 0.0125;
/// The most steps a preparation counts on.
const STEPS: f64 = 64.0;

/// Of a table by powers of two, the entry of `rows`.
fn by_rows(table: &[f64; 5], rows: u64) -> f64 {
    table[(rows.max(1).next_power_of_two().ilog2() as usize).min(table.len() - 1)]
}

impl Pace {
    pub(super) fn took(&mut self, n: usize, nch: u64, rows: u64, ms: f64) {
        self.steps.entry((n, nch, rows)).or_default().add(ms);
    }

    /// The programs of a step of `rows` rows of one lane over `nch` chunks took `ms` to prepare.
    pub(super) fn prepared(&mut self, nch: u64, rows: u64, ms: f64) {
        self.prepared.add(ms / Self::preparation(1, nch, rows));
    }

    /// The drafter's block in front of a step took `ms` to prepare.
    pub(super) fn block_prepared(&mut self, ms: f64) {
        self.blocks.add(ms);
    }

    /// Milliseconds it takes to prepare the programs of a step, where nothing else keeps the host.
    fn preparation(n: usize, nch: u64, rows: u64) -> f64 {
        if n == 1 { by_rows(&PREPARE_MS, rows) * (1.0 + PREPARE_CHUNK * nch.saturating_sub(1) as f64) } else { by_rows(&PREPARE_SHARED_MS, n as u64 * rows) }
    }

    fn guess(n: usize, nch: u64, rows: u64) -> f64 {
        let short = if n == 1 { by_rows(&OWN_MS, rows) } else { by_rows(&SHARED_MS, n as u64 * rows) + LANE_ROW_MS * ((n - 1) as u64 * rows) as f64 };
        short + n as f64 * by_rows(&CHUNK_MS, rows) * nch.saturating_sub(1) as f64
    }

    /// How much longer than guessed the steps of one lane take, by the shape that fits best: other weight
    /// formats and the readers of a step slow all of them.
    fn slower(&self) -> f64 {
        let own = self.steps.range((1, 0, 0)..(2, 0, 0)).map(|(&(n, nch, rows), t)| t.typical() / Self::guess(n, nch, rows));
        own.min_by(f64::total_cmp).unwrap_or(1.0)
    }

    /// What a step of `rows` rows of each of `n` lanes takes, where `steps` more like it follow.
    pub(super) fn cost(&self, n: usize, rows: u64, (ready, nch): (bool, u64), steps: f64) -> StepCost {
        let timed = self.steps.get(&(n, nch, rows));
        let guess = || Self::guess(n, nch, rows) * if n == 1 { self.slower() } else { 1.0 };
        let ms = match timed {
            // (one stalled step would keep its shape from being tried again)
            Some(t) if t.steps < 3 && n == 1 => t.typical().min(1.3 * guess()),
            Some(t) => t.typical(),
            None => guess(),
        };
        let prepare = || Self::preparation(n, nch, rows) * if self.prepared.steps > 0 { self.prepared.typical() } else { 1.0 };
        // (a plain step has no block)
        let block = || if rows > 1 { self.blocks.longest().unwrap_or(PREPARE_BLOCK_MS) } else { 0.0 };
        let cold = || Self::preparation(n, nch, rows) * self.prepared.longest().unwrap_or(1.0) + block();
        let [prepare, cold] = if ready { [0.0; 2] } else { [prepare(), cold()] };
        StepCost { ms, prepare, cold, steps: steps.clamp(1.0, STEPS), timed: timed.is_some(), here: usize::MAX }
    }

    /// Milliseconds of such a step, its part of the preparation included.
    pub(super) fn ms(&self, n: usize, rows: u64, at: (bool, u64), steps: f64) -> f64 {
        self.cost(n, rows, at, steps).each()
    }

    /// What the step takes that a lane takes alone with `drafts` drafts: the price of the rows it runs with
    /// ([`step_rows`]), at which it is admitted and charged.
    pub(super) fn own(&self, drafts: u64, at: (bool, u64), steps: f64) -> StepCost {
        self.cost(1, step_rows(drafts), at, steps)
    }

    /// Who pays for the drafts of a step of `rows` rows of each of `n` lanes over `nch` chunks, where one of a
    /// row each reads `plain` ([`DraftBudget::share`]), whose programs' preparation counts in the choice of the step alone.
    pub(super) fn share(&self, n: usize, [nch, plain]: [u64; 2], rows: u64, seen: &[Option<&DraftBudget>]) -> Option<Vec<Option<f64>>> {
        let of = |rows, nch| self.cost(n, rows, (true, nch), 1.0).ms;
        DraftBudget::share(seen, of(rows, nch), of(1, plain))
    }

    /// The drafts of a step that one lane takes alone ([`DraftBudget::choose`]), where `ready` says of a count
    /// whether its programs are prepared, and the context chunks they read.
    // TODO(proof #1217): the count is one of the request's and at most room, or 0.
    pub(super) fn drafts(&self, seen: Option<&DraftBudget>, room: u64, left: usize, ready: &dyn Fn(u64) -> (bool, u64)) -> u64 {
        seen.map_or(0, |b| b.choose(room, left, &|n, tokens| self.own(n, ready(n), left as f64 / tokens)))
    }

    /// The same for a request that may try its drafts again, where `at` says as well how many tokens come before the context
    /// is long enough for other programs: a preparation counts on the steps until then.
    pub(super) fn tries(&self, seen: &DraftBudget, room: u64, left: usize, at: &dyn Fn(u64) -> (bool, u64, usize)) -> u64 {
        seen.choose(room, left, &|n, tokens| {
            let (ready, nch, here) = at(n);
            StepCost { here, ..self.own(n, (ready, nch), left.min(here) as f64 / tokens) }
        })
    }

    /// What the trials of a request compare the step with that [`Self::tries`] chose, by the same prices: to be taken before
    /// the step runs ([`DraftBudget::quote`]).
    pub(super) fn quote(&self, seen: &DraftBudget, ready: &dyn Fn(u64) -> (bool, u64)) -> Quote {
        seen.quote(&|n, _| self.own(n, ready(n), 1.0))
    }

    /// A step of `rows` rows of one lane over `nch` chunks took `ms`: what its request is charged for it, the
    /// price it was chosen at ([`Self::drafts`]). Its own time counts from the next choice on: a dearer price
    /// than the one the balance paid for could overdraw it (#1351). A step that the host stalled is charged as
    /// the others of its shape: the delay is not the drafts'.
    pub(super) fn charge(&mut self, rows: u64, chunks: [u64; 2], ms: f64) -> StepTook {
        let price = self.spent(rows, chunks);
        self.took(1, chunks[0], rows, ms);
        price
    }

    /// What a step of `rows` rows of one lane over `nch` chunks takes, and a plain one in its stead, over
    /// `plain` chunks.
    pub(super) fn spent(&self, rows: u64, [nch, plain]: [u64; 2]) -> StepTook {
        let ms = |rows, nch| self.cost(1, rows, (true, nch), 1.0).ms;
        StepTook { ms: ms(rows, nch), plain: ms(1, plain) }
    }

    /// How many steps of each shape there were, and their mean milliseconds.
    pub(super) fn steps(&self) -> impl Iterator<Item = String> + '_ {
        self.steps.iter().map(|((n, nch, rows), t)| format!("steps of {n} lanes, {nch} chunks, {rows} rows: {} at {:.2} ms", t.steps, t.ms / t.steps as f64))
    }
}

/// What a step with `drafts` drafts makes of tokens, `left` at most.
pub(super) fn tokens(seen: Option<&DraftBudget>, drafts: u64, left: usize) -> f64 {
    seen.map_or(1.0, |b| b.tokens(drafts, left))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rows that a step with 0 to 7 drafts runs with.
    const ROWS: [u64; 8] = [1, 2, 4, 4, 8, 8, 8, 8];

    /// Shapes that were not timed are guessed, by what the others took too, a preparation counts for the
    /// steps that follow, and what was timed stands.
    #[test]
    fn a_step_is_paced_by_what_it_took() {
        let mut p = Pace::default();
        assert_eq!(p.ms(1, 1, (true, 1), 10.0), OWN_MS[0]);
        assert_eq!(p.ms(2, 4, (true, 1), 10.0), SHARED_MS[3] + 4.0 * LANE_ROW_MS);
        assert_eq!(p.ms(2, 4, (false, 1), 10.0) - p.ms(2, 4, (true, 1), 10.0), PREPARE_SHARED_MS[3] / 10.0);
        assert!((p.ms(1, 4, (false, 1), 10.0) - p.ms(1, 4, (true, 1), 10.0) - PREPARE_MS[2] / 10.0).abs() < 1e-9);
        assert_eq!(p.ms(2, 8, (true, 1), 1e9) - p.ms(2, 8, (true, 1), 0.0), 0.0);
        p.took(2, 1, 4, 40.0);
        assert_eq!((p.ms(2, 4, (true, 1), 1.0), p.ms(2, 4, (true, 2), 1.0)), (40.0, SHARED_MS[3] + 4.0 * LANE_ROW_MS + 2.0 * CHUNK_MS[2]));
        // twice as slow as guessed at one count: the others are guessed so too
        p.took(1, 1, 8, 2.0 * OWN_MS[3]);
        assert_eq!((p.ms(1, 1, (true, 1), 1.0), p.cost(1, 8, (true, 1), 1.0).timed), (2.0 * OWN_MS[0], true));
        // one stalled step of four does not count
        let mut p = Pace::default();
        for ms in [8.0, 60.0, 8.2, 8.1] {
            p.took(1, 1, 1, ms);
            assert!(p.ms(1, 1, (true, 1), 1.0) < 8.3);
        }
    }

    /// What a trial risks is all that must be prepared for it, the drafter's block too, as long as the longest of the last
    /// three took. The price that every request chooses by knows nothing of it.
    #[test]
    fn a_cold_step_costs_its_block_too() {
        let mut p = Pace::default();
        let at = |p: &Pace, ready: bool| p.own(5, (ready, 24), 10.0);
        let usual = Pace::preparation(1, 24, 8);
        assert_eq!((at(&p, false).cold, at(&p, false).prepare), (usual + PREPARE_BLOCK_MS, usual));
        assert_eq!((at(&p, true).cold, at(&p, true).prepare), (0.0, 0.0));
        // (a plain step has none)
        assert_eq!(p.own(0, (false, 24), 10.0).cold, Pace::preparation(1, 24, 1));
        [1.0, 2.0, 1.5].into_iter().for_each(|slow| p.prepared(24, 8, slow * usual));
        let before = at(&p, false);
        [2.0, 80.0, 3.0].into_iter().for_each(|ms| p.block_prepared(ms));
        assert_eq!((at(&p, false).cold, at(&p, false).prepare), (2.0 * usual + 80.0, 1.5 * usual));
        assert_eq!(StepCost { cold: before.cold, ..at(&p, false) }, before);
        (0..3).for_each(|_| p.block_prepared(2.0));
        assert_eq!(at(&p, false).cold, 2.0 * usual + 2.0);
    }

    /// However the times of steps jump between a choice and its charge, a request whose drafts all fail is
    /// charged no more than its budget (#1351).
    #[test]
    fn a_step_is_charged_what_it_was_chosen_at() {
        let mut p = Pace::default();
        let price = p.spent(8, [1; 2]);
        assert_eq!(p.charge(8, [1; 2], 1.2 * OWN_MS[3]), price);
        assert!(p.spent(8, [1; 2]).ms > price.ms);
        let mut seed = 5u64;
        let mut random = |below: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % below
        };
        // (the default counts, then some between the widths of the steps, which run in the next wider one: #1534)
        for counts in [&[7, 3, 1][..], &[5, 2], &[6, 4], &[4, 1], &[2, 1], &[7, 6, 5, 4, 3, 2, 1]] {
            let mut drafted = 0;
            for _ in 0..500 {
                let (mut p, mut b) = (Pace::default(), DraftBudget::new(counts).unwrap());
                let (mut charged, mut steps) = (0.0, 0.0);
                for i in 0..120usize {
                    let nch = 1 + i as u64 / 40;
                    let at = |n: u64| (true, nch + u64::from(n > 0 && i % 40 > 32));
                    let room = if random(8) == 0 { random(8) } else { 7 };
                    let n = p.drafts(Some(&b), room, 500 - i, &at);
                    assert!(n == 0 || n <= room && counts.contains(&n), "{n} of {counts:?} in {room}");
                    let rows = ROWS[n as usize];
                    let ms = by_rows(&OWN_MS, rows) * (0.9 + random(20) as f64 / 100.0) * if random(6) == 0 { 2.0 } else { 1.0 };
                    let admitted = p.own(n, at(n), 1.0).ms;
                    let took = p.charge(rows, [at(n).1, nch], ms);
                    assert_eq!(took.ms, admitted, "{n} drafts");
                    b.saw(n, 0, Some(took));
                    drafted += u64::from(n > 0);
                    (charged, steps) = (charged + took.ms / took.plain, steps + 1.0);
                    assert!(charged - steps <= DraftBudget::limit(charged), "{counts:?}: {charged} for {steps}");
                }
            }
            assert!(drafted > 1000, "{counts:?}: {drafted}");
        }
    }

    /// What the steps of a width took is the price of every count that runs in it. A count that the balance does not
    /// pay for is left out, one that the user named alone is not.
    #[test]
    fn a_count_between_two_widths_costs_the_wider_one() {
        for n in 1..=7u64 {
            let mut p = Pace::default();
            for _ in 0..3 {
                p.took(1, 1, 1, OWN_MS[0]);
                p.took(1, 1, ROWS[n as usize], 5.0 * OWN_MS[0]);
            }
            let step = p.own(n, (true, 1), 9.0);
            assert_eq!((step.ms, step.prepare, step.timed), (5.0 * OWN_MS[0], 0.0, true), "{n} drafts");
            assert_eq!(p.own(n, (false, 1), 9.0).prepare, by_rows(&PREPARE_MS, ROWS[n as usize]));
            // (4 plain steps are lost where 3.5 may be: a narrower count is taken, or none)
            let of = |counts: &[u64], room| p.drafts(DraftBudget::new(counts).as_ref(), room, 500, &|_| (true, 1));
            assert_eq!(of(&[n], 7), n);
            assert_eq!(of(&[n], n - 1), 0);
            if let Some(narrower) = (1..n).rev().find(|&k| ROWS[k as usize] < ROWS[n as usize]) {
                assert_eq!(of(&[n, narrower], 7), narrower);
            }
        }
    }

    /// From a nanosecond to all that a clock counts, for steps and for the ones that others are guessed by, a plain step's
    /// price is far inside 2^-1000 to 2^1000 ms, for which `draft_budget.rt` proves that no look overdraws a balance.
    #[test]
    fn prices_stay_where_the_budget_is_proved() {
        let clock = [std::time::Duration::from_nanos(1), std::time::Duration::from_millis(9), std::time::Duration::MAX].map(|d| d.as_secs_f64() * 1e3);
        for ms in clock {
            for (rows, chunks) in [(1, 1), (8, 1), (8, 1 << 40)] {
                let mut p = Pace::default();
                for _ in 0..4 {
                    p.took(1, chunks, rows, ms);
                    for plain in [1, 64, 1 << 40].map(|nch| p.spent(8, [nch; 2]).plain) {
                        assert!((2f64.powi(-1000)..=2f64.powi(1000)).contains(&plain), "{plain}");
                    }
                }
            }
        }
    }

    /// A host that has other work prepares for longer: what the last preparations took counts for the next.
    #[test]
    fn preparations_are_guessed_by_the_last_ones() {
        let mut p = Pace::default();
        let of = |p: &Pace, nch| p.cost(1, 4, (false, nch), 1.0).prepare;
        assert_eq!(of(&p, 1), PREPARE_MS[2]);
        // (measured with little else to do: 54 ms over one chunk, 101 over 64)
        assert!((of(&p, 64) / 101.0 - 1.0).abs() < 0.2, "{}", of(&p, 64));
        for _ in 0..3 {
            p.prepared(1, 1, 4.0 * PREPARE_MS[0]);
        }
        assert_eq!(of(&p, 1), 4.0 * PREPARE_MS[2]);
        p.prepared(1, 8, 90.0 * PREPARE_MS[3]);
        assert_eq!(of(&p, 1), 4.0 * PREPARE_MS[2]);
        assert_eq!(p.cost(1, 4, (true, 1), 1.0).prepare, 0.0);
    }

    /// The guesses are close to what steps were measured to take from 1 to 64 chunks, so no count is ruled
    /// out by its guess alone (#716).
    #[test]
    fn guesses_are_near_measured_steps() {
        for (nch, ms) in [
            (1, [8.45, 11.38, 14.30, 20.11]),
            (3, [8.66, 11.76, 14.71, 20.62]),
            (12, [9.53, 13.08, 16.17, 22.27]),
            (24, [10.48, 14.58, 17.84, 24.31]),
            (32, [11.28, 15.70, 18.99, 25.71]),
            (48, [12.60, 17.64, 21.15, 28.15]),
            (64, [13.94, 19.84, 23.65, 31.68]),
        ] {
            for (rows, ms) in [1, 2, 4, 8].into_iter().zip(ms) {
                let guess = Pace::guess(1, nch, rows);
                assert!((guess / ms - 1.0).abs() < 0.05, "{rows} rows, {nch} chunks: {guess} against {ms}");
            }
        }
        // (and several lanes)
        for (n, nch, rows, ms) in [(2, 4, 1, 13.6), (2, 4, 2, 20.3), (2, 32, 4, 34.5), (4, 4, 1, 21.2), (4, 16, 1, 25.1)] {
            let guess = Pace::guess(n, nch, rows);
            assert!((guess / ms - 1.0).abs() < 0.15, "{n} lanes of {rows} rows, {nch} chunks: {guess} against {ms}");
        }
    }
}

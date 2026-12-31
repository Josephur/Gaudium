//! What the steps of a load take, and how many drafts a step checks by that.

use std::collections::BTreeMap;

use crate::engine::shared::spec::{DraftBudget, StepCost, StepTook};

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
}

/// What the steps of a load took, by their shape: the lanes, the context chunks and the rows of each. And
/// how much longer than guessed the preparations of its steps took: that is work of the host, which may have
/// other work.
#[derive(Default)]
pub(super) struct Pace {
    steps: BTreeMap<(usize, u64, u64), Took>,
    prepared: Took,
    /// The same of the steps of one row of each of several lanes.
    joined: Took,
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
/// The part more that each chunk of the context adds to the first.
const PREPARE_CHUNK: f64 = 0.0125;
/// Those of a step of one row of each of several lanes: of every such step, and of each lane more. Measured for
/// two and four lanes, to 17 chunks.
const PREPARE_JOINED_MS: [f64; 2] = [12.0, 22.0];
const PREPARE_JOINED_CHUNK: f64 = 0.025;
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

    /// Milliseconds it takes to prepare the programs of a step, where nothing else keeps the host.
    fn preparation(n: usize, nch: u64, rows: u64) -> f64 {
        if n == 1 { by_rows(&PREPARE_MS, rows) * (1.0 + PREPARE_CHUNK * nch.saturating_sub(1) as f64) } else { by_rows(&PREPARE_SHARED_MS, n as u64 * rows) }
    }

    /// The programs of a step of one row of each of `n` lanes over `nch` chunks took `ms` to prepare.
    pub(super) fn joined(&mut self, n: usize, nch: u64, ms: f64) {
        self.joined.add(ms / Self::joining(n, nch));
    }

    /// Milliseconds it takes to prepare such a step, where nothing else keeps the host.
    fn joining(n: usize, nch: u64) -> f64 {
        let [step, lane] = PREPARE_JOINED_MS;
        (step + lane * n as f64) * (1.0 + PREPARE_JOINED_CHUNK * nch.saturating_sub(1) as f64)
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
        StepCost { ms, prepare: if ready { 0.0 } else { prepare() }, steps: steps.clamp(1.0, STEPS), timed: timed.is_some() }
    }

    /// Milliseconds of such a step, its part of the preparation included.
    pub(super) fn ms(&self, n: usize, rows: u64, at: (bool, u64), steps: f64) -> f64 {
        self.cost(n, rows, at, steps).each()
    }

    /// Milliseconds of a step of one row of each of `n` lanes over `nch` chunks that is not prepared, where `rounds`
    /// such steps can run ([`rounds`]): its own, and its part of the preparation at what the last ones took (`None`:
    /// none can run, so nothing would pay for it).
    pub(super) fn join(&self, n: usize, nch: u64, rounds: u64) -> Option<f64> {
        let slow = if self.joined.steps > 0 { self.joined.typical() } else { 1.0 };
        (rounds > 0).then(|| self.cost(n, 1, (true, nch), 1.0).ms + Self::joining(n, nch) * slow / (rounds as f64).min(STEPS))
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
        seen.map_or(0, |b| b.choose(room, left, &|n, tokens| self.cost(1, n + 1, ready(n), left as f64 / tokens)))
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

/// How many steps of one row the lanes `asks` can share at most, each with the tokens it still writes and its position,
/// before one of them ends or leaves the first `span` rows of its context, which the programs of the step read.
// TODO(proof #1217): each of them is at a position below span, and no lane makes more than its tokens.
pub(super) fn rounds(asks: impl Iterator<Item = (usize, usize)>, span: u64) -> u64 {
    asks.map(|(left, pos)| span.saturating_sub(pos as u64).min(left as u64)).min().unwrap_or(0)
}

/// What a step with `drafts` drafts makes of tokens, `left` at most.
pub(super) fn tokens(seen: Option<&DraftBudget>, drafts: u64, left: usize) -> f64 {
    seen.map_or(1.0, |b| b.tokens(drafts, left))
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let mut drafted = 0;
        for _ in 0..500 {
            let (mut p, mut b) = (Pace::default(), DraftBudget::new(&[7, 3, 1]).unwrap());
            let (mut charged, mut steps) = (0.0, 0.0);
            for i in 0..120usize {
                let nch = 1 + i as u64 / 40;
                let n = p.drafts(Some(&b), 7, 500 - i, &|n| (true, nch + u64::from(n > 0 && i % 40 > 32)));
                let chunks = [nch + u64::from(n > 0 && i % 40 > 32), nch];
                let ms = by_rows(&OWN_MS, n + 1) * (0.9 + random(20) as f64 / 100.0) * if random(6) == 0 { 2.0 } else { 1.0 };
                let took = p.charge(n + 1, chunks, ms);
                b.saw(n, 0, Some(took));
                drafted += u64::from(n > 0);
                (charged, steps) = (charged + took.ms / took.plain, steps + 1.0);
                assert!(charged - steps <= DraftBudget::limit(charged), "{charged} for {steps}");
            }
        }
        assert!(drafted > 1000, "{drafted}");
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

    /// Two requests of 8,192 tokens that come before the idle server prepared their shared step (#1409): it is
    /// prepared where the steps that can follow pay for it, and only there.
    #[test]
    fn a_shared_step_is_prepared_where_it_pays() {
        let mut p = Pace::default();
        (0..3).for_each(|_| p.took(1, 4, 1, 8.78));
        // (at the load, over two chunks)
        [54.0, 52.0, 57.0].into_iter().for_each(|ms| p.joined(2, 2, ms));
        for nch in [2, 4, 8, 16, 32, 64] {
            let own = 2.0 * p.ms(1, 1, (true, nch), 1.0);
            let (each, prepare) = (p.ms(2, 1, (true, nch), 1.0), Pace::joining(2, nch) * p.joined.typical());
            let pays = |rounds| p.join(2, nch, rounds).is_some_and(|ms| ms < own);
            for rounds in 0..=STEPS as u64 {
                assert_eq!(pays(rounds), rounds as f64 * (own - each) > prepare, "{nch} chunks, {rounds} rounds");
            }
            assert!(!pays(0) && !pays(10) && [64, 256, u64::MAX].into_iter().all(pays), "{nch} chunks");
        }
        // what a step was timed at counts more than its guess
        p.took(2, 4, 1, 12.4);
        assert!(p.join(2, 4, 14).unwrap() < 2.0 * 8.78 && p.join(2, 4, 9).unwrap() > 2.0 * 8.78);
        p.took(2, 16, 1, 40.0);
        assert!(p.join(2, 16, u64::MAX).unwrap() > 2.0 * p.ms(1, 1, (true, 16), 1.0));
        // a host that takes ten times as long prepares none, and the next ones once it is quick again
        (0..3).for_each(|_| p.joined(2, 4, 650.0));
        assert!(p.join(2, 4, u64::MAX).unwrap() > 2.0 * 8.78);
        (0..2).for_each(|_| p.joined(2, 4, 65.0));
        assert!(p.join(2, 4, 64).unwrap() < 2.0 * 8.78);
    }

    /// Steps that lanes can share are counted to the end of the shortest reply or of the rows that the step's
    /// programs read, whichever comes first.
    #[test]
    fn shared_rounds_end_with_a_reply_or_its_context_length() {
        for span in [0u64, 1, 8, 16] {
            for (a, b) in (0..14usize).flat_map(|a| (0..14usize).map(move |b| (a, b))) {
                for (left, more) in (0..12usize).flat_map(|l| [1, 3, 40].map(|m| (l, m))) {
                    let asks = [(left, a), (more, b)];
                    let fits = |r: usize| asks.iter().all(|&(left, pos)| r < left && ((pos + r) as u64) < span);
                    let counted = (0..).take_while(|&r| fits(r)).count() as u64;
                    assert_eq!(rounds(asks.into_iter(), span), counted, "{asks:?} of {span}");
                }
            }
        }
        assert_eq!(rounds([(usize::MAX, 8192), (256, 0)].into_iter(), 4 * 4096), 256);
        assert_eq!(rounds([(256, 16_380), (256, 9000)].into_iter(), 4 * 4096), 4);
        assert_eq!(rounds(std::iter::empty(), 16), 0);
    }

    /// The preparations of shared plain steps change no other price: those of drafts, of a lane alone and of steps
    /// that are ready stay to the last bit.
    #[test]
    fn preparing_shared_steps_changes_no_other_price() {
        let (mut p, mut q) = (Pace::default(), Pace::default());
        for x in [&mut p, &mut q] {
            x.took(1, 4, 1, 8.8);
            x.took(2, 4, 2, 18.0);
            x.prepared(4, 1, 41.0);
        }
        [60.0, 900.0, 70.0].into_iter().for_each(|ms| p.joined(2, 4, ms));
        for (n, rows) in [(1, 1), (1, 2), (1, 4), (1, 8), (2, 1), (2, 2), (2, 4), (2, 8), (4, 1), (4, 4)] {
            for (at, steps) in [(true, 2), (false, 2), (true, 4), (false, 4), (false, 64)].into_iter().flat_map(|at| [(at, 1.0), (at, 256.0)]) {
                assert_eq!(p.cost(n, rows, at, steps), q.cost(n, rows, at, steps));
            }
        }
    }

    /// The preparations of shared plain steps are guessed near what they took.
    #[test]
    fn preparations_of_shared_steps_are_near_measured_ones() {
        for (n, nch, ms) in [(2, 2, 54.0), (2, 4, 62.0), (4, 2, 96.0), (4, 4, 104.0), (4, 16, 133.0), (4, 17, 132.0)] {
            let guess = Pace::joining(n, nch);
            assert!((guess / ms - 1.0).abs() < 0.1, "{n} lanes, {nch} chunks: {guess} against {ms}");
        }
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

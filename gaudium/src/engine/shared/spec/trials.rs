//! What a request that may have programs prepared for a trial of drafts can still lose by that, by the clock.

use super::budget::{DraftBudget, StepCost};

/// What a step with drafts took by the clock: its milliseconds, and those its own programs took to prepare before it.
/// Nothing that was prepared for another step or another request counts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepClock {
    pub ms: f64,
    pub prepared: f64,
}

/// The milliseconds that the steps in its place were expected to take when a step was chosen: a plain one, and those of
/// the counts that longer ones are measured against ([`DraftBudget::quote`]). The step is counted by the numbers it was
/// admitted at: its own time, and a longer context, may change them right behind it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Quote {
    plain: f64,
    base: f64,
    before: f64,
}

/// The drafts of a request that may try them again ([`DraftBudget::trying`]), against the steps in their place.
///
/// [`DraftBudget`] limits what drafts lose against plain steps, in prices. That leaves two losses open. A preparation is
/// in no price, and programs that had to make room are prepared again. And a longer count may win tokens against plain
/// steps all the time and still lose time against the shorter one in its place. Both are counted here by the clock, in
/// plain steps, and neither changes a price or the balance:
/// - A step with more drafts than the request has settled on runs only while a purse pays for one that brings nothing
///   more. Such a step is counted against the shorter one in its place, at the time that was expected of that when the
///   step was chosen ([`Quote`]). It earns something only by tokens that the shorter one could not make: that it was
///   quicker than expected of the shorter one says that the number is old. The purse holds [`Self::PURSE`] at most. The
///   request settles on the longer count once such tokens leave the purse full.
/// - A step is prepared only if it would then write the rest faster than plain steps and than the shorter count, even at
///   its best and with all that must be prepared for any of them. And only while no more than [`Self::OWED`] is owed for
///   preparations and steps that did not win their time back against plain ones, and for a longer count no more than
///   [`Self::OWED_LONGER`] for those that did not win it back against the shorter one.
///
/// Programs serve one context length. So a preparation is compared over the tokens that are left there ([`StepCost::here`])
/// and not over the rest of the reply.
///
/// A plain step is not free either where it is still to be prepared. While it is, a step with drafts that is prepared puts
/// that off, and may run on a loan where the balance does not pay for it ([`Self::lends`]): of no more than that preparation
/// takes, and [`Self::LOAN`] at most for the whole reply. The balance does not pay for such a step, so that it can pay for
/// the next trial. What drafts win pays the loan back first.
///
/// 0.7 % of the time that passes comes back to each of the three limits above. What a step or a preparation takes is known only behind
/// it: each limit can be passed by one step, and by one preparation however long that took. Not counted: what steps lose
/// against a shorter count after the request settled on theirs, which only their acceptance corrects, and plain steps
/// that are prepared again because these programs took their room.
#[derive(Clone, Debug)]
pub struct Trials {
    /// The count that longer ones are measured against, 0 before the first. A longer one takes its place when it leaves the
    /// purse full.
    base: u64,
    /// The count that stood there when a longer one was prepared, the most of them, until all that is owed for that is won
    /// back.
    before: u64,
    /// The count of the last step with drafts, and how many of that count in a row kept all of them. A plain step ends it.
    last: u64,
    full: u32,
    /// What longer steps may still lose against the shorter ones in their place, in plain steps.
    purse: f64,
    /// What drafts owe against plain steps, and the preparations of longer steps against the shorter ones.
    owed: f64,
    longer: f64,
    /// What steps on a loan have lost and no draft has won back, in plain steps at their prices.
    pub(super) loan: f64,
}

impl Default for Trials {
    fn default() -> Self {
        Self { base: 0, before: 0, last: 0, full: 0, purse: Self::PURSE, owed: 0.0, longer: 0.0, loan: 0.0 }
    }
}

/// The tokens a millisecond of the `left` ones if steps with `n` drafts keep all of them, with all that must be prepared
/// before. The steps that share the preparation are those that this takes, not the more that are expected of drafts that
/// failed.
fn at_best(n: u64, left: usize, cost: &dyn Fn(u64, f64) -> StepCost) -> f64 {
    let steps = left.max(1).div_ceil(n as usize + 1) as f64;
    let step = cost(n, left as f64 / steps);
    left as f64 / (step.cold + steps * step.ms)
}

impl Trials {
    /// Steps in a row that kept all their drafts, behind which the next longer count is tried. Fewer try too often in text
    /// that keeps some drafts.
    const FULL: u32 = 3;
    /// The same for a longer count whose programs must be prepared for the trial. That may take as long as ten steps.
    const FULL_COLD: u32 = 6;
    /// The most that longer steps may lose against the shorter ones: as much as drafts may lose against plain steps.
    pub const PURSE: f64 = DraftBudget::START;
    /// The most that may be owed where a step is prepared: about three preparations, as many as a reply needs that begins
    /// badly shortly before the end of a context length.
    pub const OWED: f64 = 50.0;
    /// The same of what longer steps owe against the shorter ones: about one preparation.
    pub const OWED_LONGER: f64 = 12.0;
    /// The most that steps on a loan may lose: as much as a request starts with.
    pub const LOAN: f64 = DraftBudget::START;

    /// Whether `step`, which loses `loss` plain steps if no draft is kept, may run although the balance does not pay for it:
    /// it is prepared and `plain` is not, and with all that is lent it loses no more than that preparation.
    // TODO(proof #1217): what is lent is never above LOAN. So a request is charged at most START + LOAN plain steps and
    // SHARE of its charged time beyond a plain step a token.
    pub fn lends(&self, loss: f64, step: StepCost, plain: StepCost) -> bool {
        step.prepare == 0.0 && self.loan + loss <= (plain.prepare / plain.ms).min(Self::LOAN)
    }

    /// Whether anything is on loan.
    pub fn owes(&self) -> bool {
        self.loan > 0.0
    }

    /// A step on a loan won `won` plain steps, or lost them. What is left for the balance.
    pub fn borrowed(&mut self, won: f64) -> f64 {
        let loan = self.loan - won;
        self.loan = loan.max(0.0);
        (-loan).max(0.0)
    }

    /// The part of the `won` plain steps of another step that pays the loan back.
    pub fn paid_back(&mut self, won: f64) -> f64 {
        let part = won.min(self.loan).max(0.0);
        self.loan -= part;
        part
    }

    /// Whether a step with `m` drafts may be the next, where `left` tokens are still to be made.
    // TODO(proof #1217): by the clock, trials of a longer count lose at most PURSE against the steps in their place, their
    // preparations OWED_LONGER, and all drafts OWED against plain steps where one is prepared, each and 0.7 % of the time,
    // but for the last step and the last preparation.
    pub fn may(&self, m: u64, left: usize, cost: &dyn Fn(u64, f64) -> StepCost) -> bool {
        let step = cost(m, m as f64 + 1.0);
        let base = self.base;
        let longer = base > 0 && m > base;
        // (an empty purse pays for none, also where the shorter step is dearer at the moment)
        if longer && ((step.ms - cost(base, base as f64 + 1.0).ms) / cost(0, 1.0).ms).max(0.0) > self.purse {
            return false;
        }
        let left = left.min(step.here);
        let best = |n: u64| at_best(n, left, cost);
        step.cold == 0.0 || self.owed <= Self::OWED && best(m) > best(0) && (!longer || self.longer <= Self::OWED_LONGER && best(m) > best(base))
    }

    /// Whether a run of full steps with `n` drafts, which make `rate` tokens a millisecond, tries `m` next: if that could
    /// win against them, all that must be prepared included. What is prepared has to pay within half of what is left: the
    /// text may turn anywhere in it. Late in a reply a preparation that only pays if all of the rest is kept is a loss.
    pub fn longer(&self, n: u64, m: u64, left: usize, rate: f64, cost: &dyn Fn(u64, f64) -> StepCost) -> bool {
        let cold = cost(m, m as f64 + 1.0).cold > 0.0;
        let run = self.last == n && self.full >= if cold { Self::FULL_COLD } else { Self::FULL };
        run && (!cold || self.purse >= Self::PURSE) && self.may(m, left, cost) && Self::wins(m, if cold { left.div_ceil(2) } else { left }, rate, cost)
    }

    /// Whether steps with `m` drafts could make clearly more tokens a millisecond than `rate`.
    pub fn wins(m: u64, left: usize, rate: f64, cost: &dyn Fn(u64, f64) -> StepCost) -> bool {
        at_best(m, left.min(cost(m, 1.0).here), cost) > DraftBudget::GAIN * rate
    }

    /// What `cost` says of the steps in the place of the next one.
    pub fn quote(&self, cost: &dyn Fn(u64, f64) -> StepCost) -> Quote {
        let [plain, base, before] = [0, self.base, self.before].map(|n| cost(n, n as f64 + 1.0).ms);
        Quote { plain, base, before }
    }

    /// A step with `n` drafts kept the first `kept` and took `clock`. `quote` is what [`Self::quote`] said when it was
    /// chosen.
    pub fn saw(&mut self, n: u64, kept: usize, quote: Quote, clock: StepClock) {
        let plain = quote.plain;
        // (the preparation of a plain step is not the drafts')
        let (took, prepared) = (clock.ms / plain, if n == 0 { 0.0 } else { clock.prepared.max(0.0) / plain });
        // (nor do two times that are numbers say anything if what one is of the other is none)
        let short = [quote.base, quote.before].map(|ms| (kept as f64 + 1.0) * ms / plain);
        let numbers = [plain, quote.base, quote.before, clock.ms, took, short[0], short[1]].iter().all(|x| x.is_finite() && *x > 0.0);
        if !numbers || !clock.prepared.is_finite() || !(took + prepared).is_finite() {
            return;
        }
        let share = DraftBudget::SHARE * (took + prepared);
        self.purse = (self.purse + share).min(Self::PURSE);
        self.longer = (self.longer - share).max(0.0);
        if n == 0 {
            // (nor is a plain step that the host held up)
            self.owed = (self.owed - share).max(0.0);
            self.full = 0;
            return;
        }
        self.owed = (self.owed + took + prepared - share - 1.0 - kept as f64).max(0.0);
        self.full = if kept < n as usize { 0 } else if n == self.last { self.full.saturating_add(1) } else { 1 };
        self.last = n;
        let base = self.base;
        let longer = base > 0 && n > base;
        if longer && prepared > 0.0 {
            // (what is still owed for another one is not won back by less than this one must win)
            self.before = if self.longer == 0.0 { base } else { self.before.max(base) };
            self.longer += prepared;
        }
        // What the step won against one of a shorter count: that had kept the same drafts, as many as it has, and at best
        // makes tokens at this rate.
        let against = |short: u64| {
            let ms = if short == base { quote.base } else { quote.before };
            let more = kept as f64 - short as f64;
            if more > 0.0 { (more * ms / (short + 1) as f64 + ms) / plain - took } else { (ms / plain - took).min(0.0) }
        };
        if self.longer > 0.0 && n > self.before {
            self.longer = (self.longer - against(self.before)).max(0.0);
        }
        if longer {
            self.purse += against(base);
            if self.purse < Self::PURSE || kept as u64 <= base {
                self.purse = self.purse.min(Self::PURSE);
                return;
            }
            self.purse = Self::PURSE;
        }
        self.base = n;
    }
}

#[cfg(test)]
mod tests {
    use super::super::budget::StepTook;
    use super::*;

    /// Steps of 0, 2 and 5 drafts at 65,536 tokens, as measured, and of the others between them.
    const MS: [f64; 8] = [10.03, 14.0, 17.57, 17.57, 23.84, 23.84, 23.84, 23.84];

    /// What the steps are expected to take where `left` tokens are to be made: `quoted(n)` of preparation in the price of
    /// all choices, `cold(n)` at the longest.
    fn costs<'a>(left: usize, quoted: &'a dyn Fn(u64) -> f64, cold: &'a dyn Fn(u64) -> f64) -> impl Fn(u64, f64) -> StepCost + 'a {
        move |n, tokens| StepCost { ms: MS[n as usize], prepare: quoted(n), cold: cold(n), steps: (left as f64 / tokens).clamp(1.0, 64.0), timed: true, here: usize::MAX }
    }

    fn price(n: u64) -> StepTook {
        StepTook { ms: MS[n as usize], plain: MS[0] }
    }

    fn on_time(n: u64) -> StepClock {
        StepClock { ms: MS[n as usize], prepared: 0.0 }
    }

    /// A step at the usual prices that took `clock`.
    fn saw(b: &mut DraftBudget, n: u64, kept: usize, clock: StepClock) {
        let quote = b.quote(&costs(250, NONE, NONE));
        b.saw_by(n, kept, price(n), quote, clock);
    }

    /// A request with 5 and 2 drafts whose last `full` steps kept two of two.
    fn kept_two(full: u32) -> DraftBudget {
        let mut b = DraftBudget::new(&[5, 2]).unwrap().trying();
        (0..full).for_each(|_| saw(&mut b, 2, 2, on_time(2)));
        b
    }

    const NONE: &dyn Fn(u64) -> f64 = &|_| 0.0;

    /// Behind a run of steps that kept all their drafts a request that may tries the next longer count, though it is not
    /// expected to pay for its preparation. Without that a slow host alone would keep it on the shorter count.
    #[test]
    fn a_run_that_keeps_all_its_drafts_tries_more_of_them() {
        // (300 ms: too dear for all that is expected of 5 drafts, though not for the best that they can do)
        let dear = |n: u64| if n == 5 { 300.0 } else { 0.0 };
        let long = 1000;
        let cold = costs(long, &dear, &dear);
        let run = Trials::FULL_COLD;
        assert_eq!([1, run - 1, run, run + 1].map(|n| kept_two(n).choose(7, long, &cold)), [2, 2, 5, 5]);
        assert_eq!(kept_two(run).choose(4, long, &cold), 2);
        let other = || {
            let mut b = DraftBudget::new(&[5, 2]).unwrap();
            (0..20).for_each(|_| b.saw(2, 2, Some(price(2))));
            b
        };
        assert_eq!([other(), other().looking()].map(|b| b.choose(7, 250, &costs(250, &dear, &dear))), [2; 2]);
        for (n, had) in [(2, 1), (0, 0)] {
            let mut b = kept_two(run);
            saw(&mut b, n, had, on_time(n));
            assert_eq!(b.choose(7, long, &cold), 2, "behind {had} of {n}");
        }
        let after = |full: u32| Trials { base: 2, last: 2, full, ..Trials::default() };
        let warm = costs(250, NONE, NONE);
        assert_eq!([Trials::FULL - 1, Trials::FULL].map(|n| after(n).longer(2, 5, 250, 0.1, &warm)), [false, true]);
        // the purse pays for one that brings nothing, and a preparation waits for a full one and for all that is owed
        let loss = (MS[5] - MS[2]) / MS[0];
        assert_eq!([loss.next_down(), loss].map(|purse| Trials { purse, ..after(run) }.longer(2, 5, 250, 0.1, &warm)), [false, true]);
        assert_eq!([Trials::PURSE.next_down(), Trials::PURSE].map(|purse| Trials { purse, ..after(run) }.longer(2, 5, long, 0.1, &cold)), [false, true]);
        assert_eq!([Trials::OWED_LONGER.next_up(), Trials::OWED_LONGER].map(|longer| Trials { longer, ..after(run) }.may(5, 250, &cold)), [false, true]);
        assert_eq!([Trials::OWED.next_up(), Trials::OWED].map(|owed| Trials { owed, ..after(run) }.may(5, 250, &cold)), [false, true]);
    }

    /// A longer count that must be prepared has to win that back within half of what is left of the reply. One that is
    /// prepared may use all of it.
    #[test]
    fn a_preparation_pays_within_half_of_the_rest() {
        let after = |left: usize, ms: f64| {
            let of = |n: u64| if n == 5 { ms } else { 0.0 };
            let cost = costs(left, &of, &of);
            Trials { base: 2, last: 2, full: Trials::FULL_COLD, ..Trials::default() }.longer(2, 5, left, 3.0 / MS[2], &cost)
        };
        // (54 tokens at 23.84 ms for six and 60 ms before them are 15 % quicker than at 17.57 ms for three, 53 are not)
        assert!(Trials::wins(5, 54, 3.0 / MS[2], &costs(54, &|_| 60.0, &|_| 60.0)) && !Trials::wins(5, 53, 3.0 / MS[2], &costs(53, &|_| 60.0, &|_| 60.0)));
        assert_eq!([53, 54, 106, 107].map(|left| after(left, 60.0)), [false, false, false, true]);
        assert_eq!([3, 12].map(|left| after(left, 0.0)), [false, true]);
    }

    /// Nothing is prepared that loses against another choice even if it keeps every draft: not against the shorter step,
    /// nor, where that is still to be prepared too, against plain ones. The quote that all choices know does not say so.
    #[test]
    fn a_step_is_not_prepared_where_it_cannot_win() {
        let mut b = DraftBudget::new(&[5, 2]).unwrap().trying();
        (0..30).for_each(|_| saw(&mut b, 5, 5, on_time(5)));
        (0..3).for_each(|_| saw(&mut b, 2, 2, on_time(2)));
        let choose = |b: &DraftBudget, left: usize, quoted: [f64; 2], cold: [f64; 2]| {
            let of = |x: [f64; 2]| move |n: u64| if n == 0 { 0.0 } else { x[usize::from(n == 5)] };
            b.choose(7, left, &costs(left, &of(quoted), &of(cold)))
        };
        // 60 tokens: 2 drafts alone take 351 ms, 5 at best 238 and 145 for all that must be prepared
        assert!(20.0 * MS[2] < 10.0 * MS[5] + 145.0);
        assert_eq!([60, 250].map(|left| choose(&b, left, [0.0, 14.5], [0.0, 145.0])), [2, 5]);
        // both are to be prepared, and 5 took 500 ms of late: 738 ms at best, where plain steps take 602
        assert!(500.0 + 10.0 * MS[5] > 60.0 * MS[0]);
        assert_eq!(choose(&b, 60, [65.0, 85.0], [65.0, 500.0]), 2);
        assert_eq!(choose(&b, 60, [65.0, 85.0], [300.0, 500.0]), 0, "nor the shorter one");
        assert_eq!(choose(&b, 250, [65.0, 85.0], [65.0, 500.0]), 5);
        // the same request without trials goes by the quote
        let mut other = DraftBudget::new(&[5, 2]).unwrap();
        (0..30).for_each(|_| other.saw(5, 5, Some(price(5))));
        (0..3).for_each(|_| other.saw(2, 2, Some(price(2))));
        assert_eq!(choose(&other, 60, [65.0, 85.0], [65.0, 500.0]), 5);
    }

    /// What a reply took by the clock, preparations included, how many steps were prepared, and its steps by drafts.
    struct Reply {
        ms: f64,
        prepared: usize,
        steps: [usize; 8],
    }

    /// A reply of `end` tokens of which each step keeps `keeps(token)` drafts. A preparation is quoted at `quote`, takes
    /// `takes` and holds until `gone(token)` says that the programs had to make room, but for those of `stays` drafts.
    fn reply(mut b: DraftBudget, end: usize, keeps: &dyn Fn(usize) -> usize, [quote, takes]: [f64; 2], gone: &dyn Fn(usize) -> bool, stays: u64) -> Reply {
        let there = std::array::from_fn(|n| n as u64 == stays);
        let (mut made, mut ready, mut o): (_, [bool; 8], _) = (1usize, there, Reply { ms: 0.0, prepared: 0, steps: [0; 8] });
        while made < end {
            if gone(made) {
                ready = there;
            }
            let cold = |n: u64| if n == 0 || ready[n as usize] { 0.0 } else { quote };
            let n = b.choose(7, end - made, &costs(end - made, &cold, &cold));
            let prepared = if n == 0 || std::mem::replace(&mut ready[n as usize], true) { 0.0 } else { takes };
            let kept = keeps(made).min(n as usize).min(end - made - 1);
            saw(&mut b, n, kept, StepClock { prepared, ..on_time(n) });
            (o.ms, o.prepared, o.steps[n as usize]) = (o.ms + prepared + MS[n as usize], o.prepared + usize::from(prepared > 0.0), o.steps[n as usize] + 1);
            made += kept + 1;
        }
        o
    }

    /// A text that never keeps more than two drafts, however long it is, whatever a preparation takes against its quote and
    /// however often the programs are gone again: by the clock, with every preparation in the sum, 5 drafts cost no more
    /// against 2 alone than the purse, one preparation and 0.7 % of the time for each of the two limits.
    #[test]
    fn a_longer_count_that_brings_nothing_is_soon_left_alone() {
        for end in [256, 3_001, 30_001] {
            for takes in [0.0, 85.0, 500.0] {
                for lost in [usize::MAX, 150, 40] {
                    let gone = |made: usize| made % lost < 3;
                    let two = |b: DraftBudget| reply(b, end, &|_| 2, [85.0, takes], &gone, 2);
                    let (with, alone) = (two(kept_two(3)), two(DraftBudget::new(&[2]).unwrap()));
                    let limit = (Trials::PURSE + Trials::OWED_LONGER) * MS[0] + takes + 2.0 * DraftBudget::SHARE * with.ms + (MS[5] - MS[2]);
                    assert!(with.ms - alone.ms <= limit, "{end} tokens, {takes} ms, gone each {lost}: {:.0} against {:.0} ms", with.ms, alone.ms);
                    // (without the purse 5 drafts come at every 13th step)
                    assert!(with.steps[5] <= 10 + end / 100 && (takes < 500.0 || with.prepared <= 1 + end / 4_000), "{:?}, {} prepared", with.steps, with.prepared);
                }
            }
        }
    }

    /// The same where every draft fails, against plain steps.
    #[test]
    fn drafts_that_fail_prepare_little() {
        for end in [256, 3_001, 30_001] {
            for takes in [0.0, 85.0, 500.0] {
                for lost in [usize::MAX, 150, 40, 9] {
                    let with = reply(kept_two(0), end, &|_| 0, [85.0, takes], &|made| made % lost < 1, 0);
                    let plain = (end - 1) as f64 * MS[0];
                    let limit = (DraftBudget::limit(with.ms / MS[0]) + Trials::OWED + DraftBudget::SHARE * with.ms / MS[0]) * MS[0] + takes;
                    assert!(with.ms - plain <= limit, "{end} tokens, {takes} ms, gone each {lost}: {:.0} against {plain:.0} ms", with.ms);
                    // (without a limit on what is owed 283 times in 30,000 tokens)
                    assert!(takes < 500.0 || with.prepared <= 2 + end / 4_000, "{} prepared in {end} tokens", with.prepared);
                }
            }
        }
    }

    /// A trial of 5 drafts is counted by what 2 were expected to take when it was chosen, whatever they were charged before:
    /// their price falls from 35 ms to 17.57 or rises from there, with a stalled step or a longer context. One that keeps
    /// the same two drafts never earns anything, so that it neither takes the place of the shorter count nor pays for its
    /// preparation, to the last bit.
    #[test]
    fn a_trial_is_counted_at_the_prices_it_was_chosen_at() {
        const DEAR: f64 = 35.0;
        let quote = |base: f64| Quote { plain: MS[0], base, before: base };
        // Six full steps with 2 drafts at `old`, then a step with 5 at `new`.
        let trial = |old: f64, new: f64, kept: usize, clock: StepClock| {
            let mut t = Trials::default();
            (0..6).for_each(|_| t.saw(2, 2, quote(old), StepClock { ms: old, prepared: 0.0 }));
            assert_eq!((t.base, t.purse, t.longer), (2, Trials::PURSE, 0.0));
            t.saw(5, kept, quote(new), clock);
            t
        };
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} for {b}");
        let cold = StepClock { prepared: 120.0, ..on_time(5) };
        // it falls: 6.27 ms are lost, and are owed beside the preparation
        let lost = (MS[5] - MS[2]) / MS[0];
        for kept in 0..=2 {
            let warm = trial(DEAR, MS[2], kept, on_time(5));
            near(warm.purse, Trials::PURSE - lost);
            assert_eq!((warm.base, warm.longer), (2, 0.0), "{kept} kept");
            let t = trial(DEAR, MS[2], kept, cold);
            near(t.purse, Trials::PURSE - lost);
            near(t.longer, 120.0 / MS[0] + lost);
            assert_eq!((t.base, t.before), (2, 2));
            // (12 plain steps may be owed, the preparation alone is less: it is not prepared again when it had to make room)
            let gone = |n: u64| if n == 5 { 120.0 } else { 0.0 };
            assert!(!t.may(5, 250, &costs(250, &gone, &gone)) && warm.may(5, 250, &costs(250, &gone, &gone)));
        }
        // it rises: the trial is not charged what the shorter one would have taken too, and earns nothing by that
        for kept in 0..=2 {
            let t = trial(MS[2], DEAR, kept, cold);
            assert_eq!((t.base, t.purse), (2, Trials::PURSE), "{kept} kept");
            near(t.longer, 120.0 / MS[0]);
        }
        // a purse that is overdrawn waits, also while the shorter step is the dearer one
        let dear = |n: u64, tokens: f64| StepCost { ms: if n == 2 { DEAR } else { MS[n as usize] }, ..costs(250, NONE, NONE)(n, tokens) };
        let at = |purse: f64| Trials { base: 2, purse, ..Trials::default() };
        assert_eq!([-0.5, -1e-9, 0.0].map(|p| at(p).may(5, 250, &dear)), [false, false, true]);
        // tokens that the shorter step could not make are worth what they take there when the trial is chosen
        for (old, new) in [(DEAR, MS[2]), (MS[2], DEAR)] {
            let won = |kept: f64| ((kept - 2.0) * new / 3.0 + new - MS[5]) / MS[0];
            let t = trial(old, new, 5, cold);
            near(t.longer, (120.0 / MS[0] - won(5.0)).max(0.0));
            assert_eq!((t.base, t.purse), (5, Trials::PURSE));
            let t = trial(old, new, 3, cold);
            assert_eq!(t.base, if won(3.0) >= 0.0 { 5 } else { 2 });
            near(t.purse, Trials::PURSE + won(3.0).min(0.0));
        }
        // as long as each other, and one bit to either side
        for new in [MS[5].next_down(), MS[5], MS[5].next_up()] {
            let t = trial(DEAR, new, 2, cold);
            assert_eq!(t.base, 2);
            near(t.purse, Trials::PURSE);
            assert!(t.purse <= Trials::PURSE && t.longer >= 120.0 / MS[0]);
            assert_eq!(trial(DEAR, new, 5, on_time(5)).base, 5);
        }
        // nothing is counted by a time that is none
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut t = trial(DEAR, MS[2], 2, cold);
            let was = format!("{t:?}");
            for (q, clock) in [(Quote { plain: bad, ..quote(MS[2]) }, cold), (quote(bad), cold), (Quote { before: bad, ..quote(MS[2]) }, cold), (quote(MS[2]), StepClock { ms: bad, ..cold })] {
                t.saw(5, 5, q, clock);
            }
            assert_eq!(format!("{t:?}"), was, "{bad}");
        }
    }

    /// What is owed for one preparation is not won back by the steps of a shorter count that has taken its place since: 3
    /// drafts win against 1 all the time, 7 were prepared against 3.
    #[test]
    fn a_preparation_is_won_back_against_the_count_it_was_for() {
        let mut t = Trials::default();
        let mut step = |n: u64, kept: usize, prepared: f64| {
            let quote = t.quote(&costs(250, NONE, NONE));
            t.saw(n, kept, quote, StepClock { prepared, ..on_time(n) });
            (t.base, t.before, t.longer * MS[0])
        };
        step(1, 1, 0.0);
        let (base, before, owed) = step(3, 3, 100.0);
        assert!((base, before) == (3, 1) && owed > 80.0 && owed < 100.0, "{owed}");
        let (base, before, both) = step(7, 3, 85.0);
        assert!((base, before) == (3, 3) && both > owed + 85.0, "{both}");
        let mut last = both;
        for _ in 0..50 {
            let (.., owed) = step(3, 3, 0.0);
            // (0.7 % of the time alone)
            assert!((last - owed - DraftBudget::SHARE * MS[3]).abs() < 1e-9, "{last} to {owed}");
            last = owed;
        }
        assert!(step(7, 7, 0.0).2 < last - 11.0);
        // a longer count is not measured against one below that either
        step(1, 0, 0.0);
        assert_eq!(step(3, 1, 50.0).1, 3);
    }

    /// A plain step that the host held up, and its preparation, are not the drafts' to win back.
    #[test]
    fn plain_steps_leave_nothing_to_owe() {
        let mut b = kept_two(0);
        for _ in 0..100 {
            saw(&mut b, 0, 0, StepClock { ms: 5.0 * MS[0], prepared: 500.0 });
        }
        let cold = |n: u64| if n == 0 { 0.0 } else { 85.0 };
        assert_eq!(b.trials.as_ref().map(|t| t.owed), Some(0.0));
        assert_ne!((0..DraftBudget::REST).map(|_| {
            saw(&mut b, 0, 0, on_time(0));
            b.choose(7, 250, &costs(250, &cold, &cold))
        }).max(), Some(0));
    }

    /// The fourth step of code at 65,522 tokens would lose 1.41 plain steps, the balance holds 1.32. A plain step takes
    /// 45 ms to prepare there, as long as nearly five of them run. So the step that is prepared goes on: on a loan, of no
    /// more than that preparation and of START at most, which the balance does not pay and drafts that are kept pay back.
    #[test]
    fn a_step_runs_on_a_loan_while_a_plain_one_is_still_to_be_prepared() {
        let ms = |n: u64| if n == 0 { 9.36 } else { 22.57 };
        let costs = |plain: f64, five: f64| move |n: u64, _: f64| StepCost { ms: ms(n), prepare: if n == 0 { plain } else if n == 5 { five } else { 60.0 }, cold: if n == 0 { plain } else if n == 5 { five } else { 60.0 }, steps: 10.0, timed: true, here: usize::MAX };
        let step = |b: &mut DraftBudget, kept: usize| {
            let quote = b.quote(&costs(0.0, 0.0));
            b.saw_by(5, kept, StepTook { ms: ms(5), plain: ms(0) }, quote, StepClock { ms: ms(5), prepared: 0.0 });
        };
        let begun = || {
            let mut b = DraftBudget::new(&[5, 2]).unwrap().trying();
            [0, 1, 1].into_iter().for_each(|kept| step(&mut b, kept));
            b
        };
        let loss = ms(5) / ms(0) - 1.0;
        let choose = |b: &DraftBudget, plain, five| b.choose(7, 250, &costs(plain, five));
        let b = begun();
        assert_eq!([(45.0, 0.0), (0.0, 0.0), (0.99 * loss * ms(0), 0.0), (1.01 * loss * ms(0), 0.0), (45.0, 70.0)].map(|(plain, five)| choose(&b, plain, five) == 5), [true, false, false, true, false]);
        // the same request without trials takes no loan
        assert_eq!(choose(&b.clone().alone(), 45.0, 0.0), 0);
        // it fails: the balance is as it was, but for the share of the time. And two such steps are all that is lent
        let mut poor = b.clone();
        step(&mut poor, 0);
        assert!((poor.lent() - loss).abs() < 1e-12);
        assert!((poor.balance - b.balance - DraftBudget::SHARE * (loss + 1.0)).abs() < 1e-12);
        let lends = |b: &DraftBudget, plain: f64| b.trials.as_ref().unwrap().lends(loss, costs(plain, 0.0)(5, 1.0), costs(plain, 0.0)(0, 1.0));
        assert!(lends(&poor, 45.0) && !lends(&poor, 1.9 * loss * ms(0)));
        step(&mut poor, 0);
        assert!(poor.lent() < Trials::LOAN && !lends(&poor, 1e9));
        // it is kept: what is won pays back, and only the rest is the balance's
        let mut good = b.clone();
        step(&mut good, 0);
        step(&mut good, 1);
        assert!((good.lent() - (2.0 * loss - 1.0)).abs() < 1e-12);
        let (had, lent) = (good.balance, good.lent());
        step(&mut good, 5);
        assert_eq!(good.lent(), 0.0);
        assert!((good.balance - had - DraftBudget::SHARE * (loss + 1.0) - (5.0 - loss - lent)).abs() < 1e-12);
        assert_eq!(choose(&good, 0.0, 0.0), 5);
    }

    /// What drafts win pays the loan back before the balance is full: a balance of 15.5 with 1 on loan is at its most of 16
    /// behind a step that wins 2, not at 15. For all balances, loans and steps nothing that was won is lost but above the
    /// most, and nothing that was lost is forgiven.
    #[test]
    fn a_loan_is_paid_back_before_the_balance_is_full() {
        let begun = |balance: f64, loan: f64| {
            let mut b = DraftBudget::new(&[7, 3]).unwrap();
            (b.balance, b.trials) = (balance, Some(Trials { loan, ..Trials::default() }));
            b
        };
        let step = |balance: f64, loan: f64, steps: f64, kept: usize| {
            let mut b = begun(balance, loan);
            let took = StepTook { ms: steps * MS[0], plain: MS[0] };
            b.saw_by(7, kept, took, Quote::default(), StepClock { ms: took.ms, prepared: 0.0 });
            (b.balance, b.lent())
        };
        let most = step(1e9, 0.0, 2.0, 3).0;
        assert_eq!(most, 16.0);
        assert_eq!(step(15.5, 1.0, 2.0, 3), (most, 0.0));
        let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
        let (mut full, mut lent, mut paid) = (0, 0, 0);
        for balance in (0..=64).map(|i| f64::from(i) / 4.0) {
            for loan in (0..=14).map(|i| f64::from(i) / 4.0) {
                for steps in [1.0, 1.5, 2.0, 2.41, 3.5, 5.0] {
                    for kept in 0..=7usize {
                        let won = 1.0 + kept as f64 - steps;
                        // (a step that the balance does not pay for is the loan's: what it wins beyond that is the balance's)
                        let owed = if steps - 1.0 > balance { (loan - won).max(0.0) } else { loan - won.clamp(0.0, loan) };
                        let has = (balance + DraftBudget::SHARE * steps + won + owed - loan).min(most);
                        let got = step(balance, loan, steps, kept);
                        assert!(near(got.0, has) && near(got.1, owed), "{balance} and {loan} on loan, {steps} for {kept}: {got:?}, not {:?}", (has, owed));
                        assert!(got.0 >= 0.0);
                        (full, lent, paid) = (full + u32::from(has == most && loan > 0.0), lent + u32::from(owed > loan), paid + u32::from(owed < loan));
                    }
                }
            }
        }
        assert!(full > 100 && lent > 100 && paid > 100, "{full} full, {lent} lent, {paid} paid back");
    }

    /// Times that are none, and those of which one is more or less than any number of the other, count for nothing: not for
    /// the balance, the loan or the trials. The next step is counted as if there had been none. The largest and smallest
    /// times with a number between them count like all others.
    #[test]
    fn a_time_that_is_no_number_of_plain_steps_counts_for_nothing() {
        const MOST: f64 = f64::MAX;
        const LEAST: f64 = f64::MIN_POSITIVE;
        let begun = |balance: f64, loan: f64| {
            let mut b = kept_two(4);
            (b.balance, b.trials.as_mut().unwrap().loan) = (balance, loan);
            b
        };
        let state = |b: &DraftBudget| (b.balance.to_bits(), format!("{:?}", b.trials));
        let usual = |b: &DraftBudget| b.quote(&costs(250, NONE, NONE));
        let mut seen = 0;
        for (balance, loan) in [(0.5, 1.0), (15.5, 1.0), (3.0, 0.0), (16.0, 3.5)] {
            for (n, kept) in [(5, 0), (5, 5), (2, 2)] {
                for (ms, plain) in [(MOST, LEAST), (LEAST, MOST), (1e200, 1e-200), (1e-200, 1e200), (f64::from_bits(1), 1e10), (-1.0, -1.0), (0.0, 1.0), (1.0, 0.0), (-1.0, 1.0), (f64::NAN, 1.0), (1.0, f64::NAN), (f64::INFINITY, 1.0), (1.0, f64::INFINITY), (f64::INFINITY, f64::INFINITY)] {
                    // (as what is charged, then as what the clock says and what was quoted)
                    let mut b = begun(balance, loan);
                    let was = state(&b);
                    b.saw_by(n, kept, StepTook { ms, plain }, Quote::default(), on_time(n));
                    assert_eq!(state(&b), was, "{ms} for {plain}, charged");
                    b.trials.as_mut().unwrap().saw(n, kept, Quote { plain, base: 17.57, before: 17.57 }, StepClock { ms, prepared: 1.0 });
                    assert_eq!(state(&b), was, "{ms} for {plain}, by the clock");
                    let (mut next, mut other) = (b, begun(balance, loan));
                    [&mut next, &mut other].into_iter().for_each(|b| {
                        let quote = usual(b);
                        b.saw_by(5, 3, price(5), quote, on_time(5));
                    });
                    assert_eq!(state(&next), state(&other));
                    seen += 1;
                }
            }
        }
        assert_eq!(seen, 4 * 3 * 14);
        // a quote or a preparation that is out of all bounds
        for (quote, clock) in [
            (Quote { plain: 1e-300, base: 1e300, before: 1.0 }, StepClock { ms: 1.0, prepared: 0.0 }),
            (Quote { plain: 1e-300, base: 1.0, before: 1e300 }, StepClock { ms: 1.0, prepared: 0.0 }),
            (Quote { plain: 1.0, base: MOST, before: 1.0 }, StepClock { ms: 1.0, prepared: 0.0 }),
            (Quote { plain: 1.0, base: 1.0, before: 1.0 }, StepClock { ms: MOST, prepared: MOST }),
            (Quote { plain: 1e-300, base: 1e-300, before: 1e-300 }, StepClock { ms: 1e-300, prepared: 1e300 }),
        ] {
            let mut b = begun(3.0, 1.0);
            let was = state(&b);
            b.trials.as_mut().unwrap().saw(5, 5, quote, clock);
            assert_eq!(state(&b), was, "{quote:?}, {clock:?}");
        }
        // the ends of what is one: the same numbers of plain steps, whatever the plain step takes
        for unit in [LEAST, 1e-300, 1.0, 1e300] {
            for steps in [1.0, 2.0, 4.0] {
                let after = |unit: f64| {
                    let mut b = begun(2.0, 1.0);
                    b.saw_by(5, 2, StepTook { ms: steps * unit, plain: unit }, Quote::default(), on_time(5));
                    (b.balance, b.lent())
                };
                assert_eq!(after(unit), after(1.0), "{steps} of {unit}");
                assert!(after(unit).0.is_finite() && after(unit).1.is_finite());
            }
        }
    }

    /// A preparation counts on the tokens that are left at its context length, not on the whole reply. Four steps win back
    /// none, however good the drafts are.
    #[test]
    fn a_step_is_not_prepared_for_the_end_of_a_context_length() {
        let at = |here: usize| move |n: u64, tokens: f64| StepCost { ms: MS[n as usize], prepare: if n == 0 { 0.0 } else { 85.0 }, cold: if n == 0 { 0.0 } else { 90.0 }, steps: (here.min(5_000) as f64 / tokens).clamp(1.0, 64.0), timed: true, here };
        let mut b = DraftBudget::new(&[5]).unwrap().trying();
        (0..20).for_each(|_| saw(&mut b, 5, 5, on_time(5)));
        let t = b.trials.clone().unwrap();
        let from = (1..500).find(|&here| t.may(5, 5_000, &at(here))).unwrap();
        // (whole steps of six tokens against as many plain ones)
        assert_eq!(from, (1..500usize).find(|&k| 90.0 + k.div_ceil(6) as f64 * MS[5] < k as f64 * MS[0]).unwrap());
        assert!(from > 14 && t.may(5, 5_000, &at(usize::MAX)) && !t.may(5, from - 1, &at(usize::MAX)));
        assert!(!Trials::wins(5, 5_000, 1.0 / MS[0], &at(from)) && Trials::wins(5, 5_000, 1.0 / MS[0], &at(4 * from)));
    }

    /// Any text, with programs that are gone at any time and preparations of any length: what the drafts of a reply lose
    /// against plain steps by the clock, all preparations in it, is the budget, what may be owed and the longest
    /// preparation, and 0.7 % of the time for each of the two limits.
    #[test]
    fn no_text_makes_a_request_prepare_again_and_again() {
        let mut dice = 7u64;
        let mut roll = |n: usize| {
            dice = dice.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (dice >> 33) as usize % n
        };
        let (mut most, mut prepared) = (f64::MAX, 0);
        for _ in 0..600 {
            let end = [256, 1_024, 4_096][roll(3)];
            // (stretches of 1 to 200 tokens that keep 0 to 7 drafts)
            let mut text = vec![];
            while text.len() < end {
                let (kept, long) = (roll(8), 1 + roll(200));
                text.extend(std::iter::repeat_n(kept, long));
            }
            let every = 5 + roll(300);
            let takes = [20.0, 85.0, 200.0, 500.0][roll(4)];
            let quote = [20.0, 85.0, 200.0][roll(3)];
            let b = DraftBudget::new([&[5, 2][..], &[6, 4], &[4, 1], &[7, 3, 1]][roll(4)]).unwrap().trying();
            let o = reply(b, end, &|made| text[made - 1], [quote, takes], &|made| made % every < 2, 0);
            let steps = o.ms / MS[0];
            let limit = (DraftBudget::limit(steps) + Trials::OWED + DraftBudget::SHARE * steps) * MS[0] + takes;
            most = most.min(limit - (o.ms - (end - 1) as f64 * MS[0]));
            prepared += o.prepared;
        }
        assert!(most >= 0.0 && prepared > 1_000, "{most} ms from the limit, {prepared} preparations");
    }

    /// The clock counts for the trials alone. A preparation of 500 ms or a step that the host held up ends them, and what
    /// is charged, and with it the balance that is proved, stays as it is.
    #[test]
    fn the_clock_changes_no_price() {
        let warm = costs(250, NONE, NONE);
        let cold = |n: u64| if n == 5 { 85.0 } else { 0.0 };
        let cold = costs(250, &cold, &cold);
        let after = |clock: StepClock| {
            let mut b = kept_two(6);
            assert_eq!([b.choose(7, 250, &warm), b.choose(7, 250, &cold)], [5, 5]);
            saw(&mut b, 5, 2, clock);
            // (a run of 50 full steps wins much against plain steps, and nothing against themselves)
            (0..50).for_each(|_| saw(&mut b, 2, 2, on_time(2)));
            b
        };
        let usual = after(on_time(5));
        let slow = [StepClock { prepared: 500.0, ..on_time(5) }, StepClock { ms: 523.84, prepared: 0.0 }].map(after);
        assert_eq!([&usual, &slow[0], &slow[1]].map(|b| b.choose(7, 250, &cold)), [5, 2, 2]);
        assert_eq!([&usual, &slow[0], &slow[1]].map(|b| b.choose(7, 250, &warm)), [5, 5, 2]);
        let charged = |b: &DraftBudget| {
            // (without its trials the request is one that was only charged)
            (0..4_000).map(|i| f64::from(i) / 250.0).filter(|&loss| b.clone().alone().choose(7, 250, &|n, _| StepCost { ms: if n == 0 { 1.0 } else { 1.0 + loss }, prepare: 0.0, cold: 0.0, steps: 1.0, timed: true, here: usize::MAX }) > 0).count()
        };
        assert_eq!([charged(&slow[0]), charged(&slow[1])], [charged(&usual); 2]);
    }
}

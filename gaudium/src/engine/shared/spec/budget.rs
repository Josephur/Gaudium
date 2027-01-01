//! How many drafts the next step checks, with a plain step as one of the choices and a limit on the time
//! that drafts may lose against plain steps.
//!
//! The rules of that limit exist in Rattle too (`gaudium/rattle/rt/src/safety/draft_budget.rt`), where contracts with
//! proofs say that neither a guess beside a plain step nor a step whose drafts are all rejected overdraws a balance.
//! They count in whole billionths of a plain step, and a second time in `f64` as the functions here do, operation by
//! operation. Those contracts are about the rounded numbers themselves: a step charged at the price it was admitted at
//! leaves 0.007 plain steps less 2^-46 at least, and its charge is short by 2^-41 plain steps at most. The tests ask both
//! languages for the same bits. A decode loop holds a card, so it asks the functions here alone.

#[cfg(all(test, feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
mod rattle;

use super::trials::{Quote, StepClock, Trials};

/// What a step is expected to take: its milliseconds, those its programs still take to prepare (0: they are
/// ready), the steps such a preparation counts on, and whether a step like it was timed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepCost {
    pub ms: f64,
    pub prepare: f64,
    /// What everything takes that must be prepared before the first such step can run, at the slowest that was seen
    /// of late: what a trial risks.
    pub cold: f64,
    pub steps: f64,
    pub timed: bool,
    /// The tokens until the context is long enough for other programs, which must be prepared in their turn. Only a request
    /// that may try its drafts again asks for it, for all others it is the most there is ([`DraftBudget::trying`]).
    pub here: usize,
}

impl StepCost {
    /// Milliseconds of each of the steps that share its preparation.
    pub fn each(&self) -> f64 {
        self.ms + self.prepare / self.steps
    }
}

/// What a step is charged: its milliseconds, and those of a plain step in its stead. For a step with drafts
/// these are the prices it was chosen at ([`DraftBudget::choose`]), not newer ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepTook {
    pub ms: f64,
    pub plain: f64,
}

impl StepTook {
    /// Of a plain step with guesses beside it that took `ms`, where one without them takes `plain`: what
    /// [`DraftBudget::look`] kept back for it at most.
    pub fn beside(ms: f64, plain: f64) -> Self {
        Self { ms: ms.clamp(plain, (1.0 + DraftBudget::LOOK_MOST) * plain), plain }
    }
}

/// Chooses the drafts of a request's steps. Of the counts the request may have, and none, it takes the one
/// that makes the most tokens a millisecond by the drafts kept so far. Text whose drafts fail is not known
/// beforehand, so what drafts lose is counted: a step may draft only while the balance pays for keeping
/// none of them. One count alone is a fixed one, without a limit.
///
/// The limit is on priced time: a step is charged the price it was chosen at, which is what its kind usually
/// takes, or a guess for a kind that was not timed yet, not what this one took by the clock. A step that a busy
/// host held up, and the first one of a kind whose guess was too low, cost more than they are charged; the next
/// choice knows the measured time. Preparations are beside the limit too.
///
/// Programs that are not prepared take longer to prepare than a short reply may lose. A request that can look
/// ([`Self::looking`]) therefore has the drafter guess beside plain steps first, which costs little, and the
/// guesses are compared with the tokens that come anyway. Only text that kept them has programs prepared.
/// Looks are paid for like drafts: one runs only while the balance holds the most it can be charged, half a
/// plain step ([`StepTook::beside`]). So the balance never falls below zero, and a request is charged at most
/// 3.5 plain steps and 0.7 % of its charged time for failing drafts.
///
/// One that cannot look has programs prepared by what is assumed of its drafts. Where its drafts were given up and no
/// step with them is prepared, as behind the end of a context length, it would never see that its text is worth
/// drafting again. One that may ([`Self::trying`]) then has a trial prepared, of the fewest drafts that can win the
/// preparation back at this context length. And where a plain step is still to be prepared, one with drafts that is ready may
/// run on a loan: that request alone can be charged up to 3.5 plain steps more ([`Trials::lends`]).
///
/// Steps with few drafts say nothing of the positions behind them, so that how long the host
/// takes to prepare a longer step may decide against it for good. Such a request tries the next longer count where a few
/// steps in a row kept all their drafts. Both trials are charged like any other step. What they lose beside that, by the
/// clock, has limits of its own ([`Trials`]).
///
/// Requests that share a step pay for it together ([`Self::share`]).
#[derive(Clone, Debug)]
pub struct DraftBudget {
    /// The counts, the most first.
    counts: Vec<u64>,
    /// How often the draft at each position was kept, and how often it was tested (all before it were kept).
    /// Both fade.
    kept: Vec<f64>,
    tested: Vec<f64>,
    /// The same of the first position and of all behind it, by what the step before kept: drafts are kept in
    /// runs.
    runs: [[Rate; 2]; 3],
    /// What the last step with drafts kept: nothing (0), a part (1), all (2).
    last: usize,
    /// What drafts may still lose, in plain steps.
    pub(super) balance: f64,
    /// Whether the drafter can guess beside plain steps, how often it was asked to, the plain steps since, and
    /// the guesses whose tokens are still to come: how many tokens the reply had before them.
    looking: bool,
    /// Of a request whose trials may have programs prepared, and be of more drafts than were kept so far: what they may
    /// still lose by the clock.
    pub(super) trials: Option<Trials>,
    looks: u32,
    since: u32,
    open: Vec<(usize, Vec<i32>)>,
    /// The guesses compared and the steps with drafts so far.
    seen: u32,
    /// Steps since the last one with drafts, and since the last without.
    plain: u32,
    drafted: u32,
}

/// How often drafts were kept, of the times they were tested.
#[derive(Clone, Copy, Debug, Default)]
struct Rate {
    kept: f64,
    tested: f64,
}

/// The rate of `kept` of `tested`, where `assumed` counts as [`DraftBudget::WEIGHT`] tests.
fn rate(assumed: f64, kept: f64, tested: f64) -> f64 {
    (DraftBudget::WEIGHT * assumed + kept) / (DraftBudget::WEIGHT + tested)
}

impl DraftBudget {
    /// The balance a request starts with, the most it may save up, and what each plain step's worth of time
    /// adds. Chosen, as the constants below, on recorded replies of prose, code, maths, JSON, lists,
    /// translation and copied text. A smaller start or share shuts drafts out of text that begins badly and
    /// pays later.
    pub(super) const START: f64 = 3.5;
    const MOST: f64 = 16.0;
    pub(super) const SHARE: f64 = 0.007;
    /// What is assumed of a position nothing was tested at, the tests that counts for, and what is left of a
    /// test at the next one.
    const KEPT: f64 = 0.8;
    const WEIGHT: f64 = 6.0;
    const FADE: f64 = 0.97;
    /// The same by what the step before kept: of the first position, and of those behind it.
    const RUNS: [[f64; 2]; 3] = [[0.5, 0.6], [0.65, 0.7], [0.85, 0.88]];
    const RUN_FADE: f64 = 0.95;
    /// Plain steps between two trials with drafts.
    pub(super) const REST: u32 = 8;
    /// Steps with drafts behind which a plain one is timed again, where drafts win by less than `CLOSE`.
    const LOOK: u32 = 64;
    const CLOSE: f64 = 1.25;

    /// Guesses to compare before programs are prepared, and how much more tokens a millisecond the step must
    /// make for that, its preparation included.
    const LOOKS: u32 = 3;
    pub(super) const GAIN: f64 = 1.15;
    /// The most that guesses beside a plain step are charged, in plain steps.
    const LOOK_MOST: f64 = 0.5;

    /// `None` without a count.
    pub fn new(counts: &[u64]) -> Option<Self> {
        let mut counts: Vec<u64> = counts.iter().copied().filter(|&n| n > 0).collect();
        counts.sort_unstable_by(|a, b| b.cmp(a));
        counts.dedup();
        let most = *counts.first()? as usize;
        Some(Self { counts, kept: vec![0.0; most], tested: vec![0.0; most], runs: Default::default(), last: 1, balance: Self::START, looking: false, trials: None, looks: 0, since: 0, open: vec![], seen: 0, plain: 0, drafted: 0 })
    }

    /// The same for a request whose drafter can guess beside plain steps.
    pub fn looking(self) -> Self {
        Self { looking: true, ..self }
    }

    /// The same for a request whose trials may have their programs prepared, at most once for each step and context
    /// length, as it is there from then on, and which tries more drafts where all of a few steps were kept.
    pub fn trying(self) -> Self {
        Self { trials: Some(Trials::default()), ..self }
    }

    /// The same request without its trials.
    #[cfg(test)]
    pub fn alone(self) -> Self {
        Self { trials: None, ..self }
    }

    /// Whether it may try its drafts again ([`Self::trying`]).
    #[cfg(test)]
    pub fn tries(&self) -> bool {
        self.trials.is_some()
    }

    /// What its steps on a loan have lost, in plain steps.
    #[cfg(test)]
    pub fn lent(&self) -> f64 {
        self.trials.as_ref().map_or(0.0, |t| t.loan)
    }

    /// The guesses to make beside the next step, a plain one, where `room` drafts fit, `left` tokens are still
    /// to be made and `ready` says whether a step with drafts is prepared: 0 or the most of the counts.
    // Its twin `after_look` in `draft_budget.rt` is proved: a look runs only where the balance is at least LOOK_MOST, and
    // whatever it takes, its charge overdraws none. `after_look_ms` says so of the f64 here, for a plain step of 2^-1000 to
    // 2^1000 ms.
    // TODO(proof #1217): a guess is made only where no step with drafts is prepared.
    pub fn look(&self, room: u64, left: usize, ready: bool) -> u64 {
        let most = self.counts[0];
        if !self.looking || self.counts.len() == 1 || ready || most > room || left <= Self::REST as usize {
            return 0;
        }
        let more = (self.looks + 1).saturating_sub(Self::LOOKS);
        let due = self.balance >= Self::LOOK_MOST && self.since >= Self::REST.saturating_mul(more);
        if due { most } else { 0 }
    }

    /// The drafter guessed `drafts` behind the first `made` tokens of the reply.
    pub fn guessed(&mut self, made: usize, drafts: Vec<i32>) {
        (self.looks, self.since) = (self.looks.saturating_add(1), 0);
        self.open.push((made, drafts));
    }

    /// The reply is `tokens` now: the guesses that are decided by them count as drafts that were kept or not.
    pub fn compare(&mut self, tokens: &[i32]) {
        for (made, drafts) in std::mem::take(&mut self.open) {
            let come = tokens.get(made..).unwrap_or_default();
            let kept = drafts.iter().zip(come).take_while(|(a, b)| a == b).count();
            if kept < come.len().min(drafts.len()) || kept == drafts.len() {
                self.tested(drafts.len(), kept);
            } else {
                self.open.push((made, drafts));
            }
        }
    }

    /// Whether `n` is one of the counts.
    pub fn has(&self, n: u64) -> bool {
        self.counts.contains(&n)
    }

    /// Whether a step with `n` drafts is one this request may take where `room` drafts fit: a request with one
    /// count alone has just that one, whatever else would be faster. Without room for it any step will do, as
    /// it has no drafts there.
    // TODO(proof #1217): a request of one count that has room for it is in no step of another count.
    pub fn allows(&self, n: u64, room: u64) -> bool {
        self.counts.len() > 1 || self.counts[0] > room || self.counts[0] == n
    }

    /// The tokens a step with `n` drafts makes, `left` at most: one, and each draft that all before it lead to.
    pub fn tokens(&self, n: u64, left: usize) -> f64 {
        if !self.has(n) {
            return 1.0;
        }
        // (positions behind the first are alike: what one was not tested at, the others tell)
        let behind = rate(Self::KEPT, self.kept[1..].iter().sum(), self.tested[1..].iter().sum());
        let (mut made, mut reach) = (1.0, 1.0);
        for (i, (&kept, &tested)) in self.kept.iter().zip(&self.tested).take(n as usize).enumerate() {
            let run = self.runs[self.last][i.min(1)];
            let after = rate(Self::RUNS[self.last][i.min(1)], run.kept, run.tested);
            reach *= (rate(if i == 0 { Self::KEPT } else { behind }, kept, tested) + after) / 2.0;
            made += reach;
        }
        made.min(left.max(1) as f64)
    }

    /// The drafts of the next step: `room` at most, where `left` tokens are still to be made and
    /// `cost(n, tokens)` is what a step with `n` drafts that makes `tokens` takes.
    // Its twins `pays` and `after_rejected` in `draft_budget.rt` are proved: one of several counts is taken only where its
    // loss is at most the balance, which then pays for it though all its drafts are rejected. A fixed count has no limit.
    // `after_step_ms` says so of the f64 here.
    // TODO(proof #1217): the count is one of the request's and at most room, or 0, and programs are prepared for
    // one only where that pays.
    pub fn choose(&self, room: u64, left: usize, cost: &dyn Fn(u64, f64) -> StepCost) -> u64 {
        if let [only] = self.counts[..] {
            return if only <= room { only } else { 0 };
        }
        let plain = cost(0, 1.0);
        let least = 1.0 / plain.each();
        let known = !self.looking || self.seen >= Self::LOOKS;
        let mut best: Option<(u64, f64, Option<f64>)> = None;
        // (of those that are prepared, and of the others)
        let (mut fewest, mut unready) = (0, 0);
        // (where one is there, it is tried again as soon as the balance pays for it, and no other is prepared for that)
        let none = self.trials.is_some() && !self.counts.iter().any(|&n| n <= room && cost(n, 1.0).prepare == 0.0);
        // (where nothing is prepared, one preparation is paid for whichever step is next. The margin is for a dearer one, and for
        // the wrong one of two: a count that takes about as long to prepare as the plain step, and is the only one that could
        // win at this context length, needs none)
        let sure = |n: u64| none && plain.prepare > 0.0 && cost(n, 1.0).prepare <= Self::GAIN * plain.prepare && self.trials.as_ref().is_some_and(|t| !self.counts.iter().any(|&m| m != n && m <= room && t.may(m, left, cost)));
        for &n in self.counts.iter().filter(|&&n| n <= room) {
            let tokens = self.tokens(n, left);
            let step = cost(n, tokens);
            let loss = step.ms / plain.ms - 1.0;
            if loss > self.balance && !self.trials.as_ref().is_some_and(|t| t.lends(loss, step, plain)) || self.trials.as_ref().is_some_and(|t| !t.may(n, left, cost)) {
                continue;
            }
            let mut rate = tokens / step.each();
            if step.prepare > 0.0 {
                rate /= if sure(n) { 1.0 } else { Self::GAIN };
                if none && Trials::wins(n, left, least, cost) {
                    unready = n;
                }
                if !known || rate <= least {
                    continue;
                }
            } else {
                fewest = n;
            }
            // (of two that must be prepared, one is paid for whichever it is, and another one if it was the wrong one: a request
            // that may try its drafts again goes by the steps alone there. The other choices are between ready ones, or as before)
            let steps = tokens / step.ms;
            let better = match best {
                Some((_, _, Some(other))) if self.trials.is_some() && step.prepare > 0.0 => steps > other,
                Some((_, other, _)) => rate > other,
                None => true,
            };
            if better {
                best = Some((n, rate, (step.prepare > 0.0).then_some(steps)));
            }
        }
        // A trial, so that text whose drafts are kept again is seen.
        let trial = |n| if self.plain >= Self::REST && self.plain.is_multiple_of(Self::REST) && left > Self::REST as usize { n } else { 0 };
        match best {
            Some((_, rate, _)) if rate <= least => trial(fewest),
            Some((_, rate, _)) if rate < Self::CLOSE * least && (!plain.timed || self.drafted >= Self::LOOK) => 0,
            Some((n, rate, _)) => {
                let longer = |t: &Trials, m: u64| m > n && m <= room && left > Self::REST as usize && cost(m, 1.0).ms / plain.ms - 1.0 <= self.balance && t.longer(n, m, left, rate, cost);
                self.trials.as_ref().and_then(|t| self.counts.iter().rev().copied().find(|&m| longer(t, m))).unwrap_or(n)
            }
            None => trial(unready),
        }
    }

    /// Who pays for a step that several requests share, which takes `ms` where one without drafts takes
    /// `plain`: `seen` is each one's budget where it drafts, `None` where it has no part in the drafts. All of
    /// them wait for the drafts, so what is lost if none is kept is lost for each of them, and those that pay
    /// have equal parts of the whole. The plain steps each payer gives (`None` for the others: one without a
    /// balance may draft along, as the step takes no longer for that); no list where nobody can pay.
    // Its twins `share` and `after_shared` in `draft_budget.rt` are proved: the parts cover seen.len() * (ms / plain - 1),
    // and none is above its budget's balance unless the count is fixed, so that none is overdrawn. `after_part_ms` says of
    // the f64 here that a part within the balance overdraws none; that the rounded parts cover the loss is tested alone.
    pub fn share(seen: &[Option<&Self>], ms: f64, plain: f64) -> Option<Vec<Option<f64>>> {
        let funds = |b: &Self| if b.counts.len() == 1 { f64::INFINITY } else { b.balance };
        let mut most: Vec<f64> = seen.iter().flatten().map(|b| funds(b)).collect();
        most.sort_unstable_by(|a, b| b.total_cmp(a));
        let lost = (ms / plain - 1.0).max(0.0) * seen.len() as f64;
        let payers = (1..=most.len()).rev().find(|&n| lost / n as f64 <= most[n - 1])?;
        let part = lost / payers as f64;
        Some(seen.iter().map(|b| b.filter(|b| part <= funds(b)).map(|_| part)).collect())
    }

    /// A step checked `n` drafts and kept the first `kept`. `took`: what it took of this request's time
    /// (`None`: other requests paid for it).
    // Its twin `after` in `draft_budget.rt` is proved: where a step is charged what it was admitted at, the balance of a
    // request with several counts pays for it, and no charge is forgiven. So what its steps are charged beyond a plain step
    // a token is at most START plain steps and SHARE of all that was charged. Time by the clock and preparations are not
    // limited by that. The three twins in f64 charge with this very sum (`after_ms`).
    pub fn saw(&mut self, n: u64, kept: usize, took: Option<StepTook>) {
        let kept = kept.min(n as usize);
        if n == 0 {
            (self.plain, self.drafted, self.since) = (self.plain.saturating_add(1), 0, self.since.saturating_add(1));
        } else {
            (self.plain, self.drafted) = (0, self.drafted.saturating_add(1));
            self.tested(n as usize, kept);
        }
        let Some(t) = took.filter(|t| [t.ms, t.plain].iter().all(|ms| ms.is_finite() && *ms > 0.0)) else { return };
        let steps = t.ms / t.plain;
        self.balance = (self.balance + Self::SHARE * steps + 1.0 + kept as f64 - steps).min(Self::MOST);
    }

    /// What the trials of the request compare the next step with, by the `cost` it is chosen by ([`Self::choose`]). To be
    /// taken before the step runs, as its time changes what the next one is expected to take.
    pub fn quote(&self, cost: &dyn Fn(u64, f64) -> StepCost) -> Quote {
        self.trials.as_ref().map(|t| t.quote(cost)).unwrap_or_default()
    }

    /// The same as [`Self::saw`] for a request that is alone with its steps, where the step was chosen at `quote` and took
    /// `clock`: these count for its trials alone, not for what is charged.
    pub fn saw_by(&mut self, n: u64, kept: usize, took: StepTook, quote: Quote, clock: StepClock) {
        let kept = kept.min(n as usize);
        let (had, steps) = (self.balance, took.ms / took.plain);
        // (two times may be numbers and what one is of the other none: such a step counts for nothing)
        let timed = [took.ms, took.plain, steps].iter().all(|x| x.is_finite() && *x > 0.0);
        self.saw(n, kept, timed.then_some(took));
        let Some(t) = self.trials.as_mut() else { return };
        t.saw(n, kept, quote, clock);
        let borrows = steps - 1.0 > had;
        if n > 0 && self.counts.len() > 1 && timed && (borrows || t.owes()) {
            // (first the loan, then the balance, which holds MOST at most: what is above that would not pay back any more)
            let won = 1.0 + kept as f64 - steps;
            let rest = if borrows { t.borrowed(won) } else { won - t.paid_back(won) };
            self.balance = (had + Self::SHARE * steps + rest).min(Self::MOST);
        }
    }

    /// The most that steps charged `charged` plain steps in all may be charged beyond a plain step a token.
    #[cfg(test)]
    pub fn limit(charged: f64) -> f64 {
        Self::START + Self::SHARE * charged + 1e-9
    }

    /// Of `n` drafts the first `kept` were what the card chose.
    fn tested(&mut self, n: usize, kept: usize) {
        self.seen = self.seen.saturating_add(1);
        for i in 0..n.min(kept + 1).min(self.kept.len()) {
            self.kept[i] = self.kept[i] * Self::FADE + f64::from(u8::from(i < kept));
            self.tested[i] = self.tested[i] * Self::FADE + 1.0;
            let run = &mut self.runs[self.last][i.min(1)];
            run.kept = run.kept * Self::RUN_FADE + f64::from(u8::from(i < kept));
            run.tested = run.tested * Self::RUN_FADE + 1.0;
        }
        self.last = if kept == 0 { 0 } else if kept == n { 2 } else { 1 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first step of a reply that begins 14 tokens before a context length ends, where nothing is prepared: one
    /// preparation is paid whichever step runs, so a single draft needs no margin over the plain step where no other count
    /// could win there. Lists with a count that is dearer to prepare, or that could win, keep the margin.
    #[test]
    fn a_first_step_is_prepared_by_what_it_makes() {
        // (rows of the step, its milliseconds and those of its preparation, as measured at 8,178 tokens)
        let of = |n: u64| match n {
            0 => (1, 8.22, 40.0),
            1 => (2, 11.52, 44.0),
            2 | 3 => (4, 14.2, 52.0),
            _ => (8, 20.5, 68.0),
        };
        let first = |counts: &[u64], plain_ready: bool, end: usize| {
            let cost = |n: u64, tokens: f64| {
                let (rows, ms, prepare) = of(n);
                let here = end - rows + 1;
                let prepare = if n == 0 && plain_ready { 0.0 } else { prepare };
                let block = if n == 0 { 0.0 } else { 7.0 };
                StepCost { ms, prepare, cold: prepare + block, steps: (here as f64 / tokens).clamp(1.0, 64.0), timed: true, here }
            };
            let b = DraftBudget::new(counts).unwrap();
            (b.clone().trying().choose(7, 256, &cost), b.choose(7, 256, &cost))
        };
        assert_eq!(first(&[4, 1], false, 14).0, 1, "one draft makes more tokens a millisecond than the plain step");
        assert_eq!(first(&[4, 1], true, 14).0, 0, "a ready plain step costs no preparation");
        for counts in [&[5, 2][..], &[6, 4], &[7, 3, 1]] {
            assert_eq!(first(counts, false, 14).0, 0, "{counts:?} keep the margin");
        }
        // a request without trials knows nothing of it
        assert_eq!(first(&[4, 1], false, 14).1, 0);
    }

    /// Milliseconds of steps with 0, 1, 3 and 7 drafts at 131,072 tokens, as measured.
    fn ms(n: u64) -> f64 {
        match n {
            0 => 12.6,
            1 => 17.64,
            3 => 21.15,
            _ => 28.15,
        }
    }

    fn cost(n: u64) -> StepCost {
        StepCost { ms: ms(n), prepare: 0.0, cold: 0.0, steps: 1.0, timed: true, here: usize::MAX }
    }

    fn alone(n: u64) -> Option<StepTook> {
        Some(StepTook { ms: ms(n), plain: ms(0) })
    }

    /// The time of a reply whose drafts are kept as `kept` says of each token, against plain steps alone,
    /// and the count of its last step.
    fn reply(kept: &[usize], counts: &[u64]) -> (f64, u64) {
        let mut b = DraftBudget::new(counts).unwrap();
        let (mut at, mut took, mut last) = (0, 0.0, 0);
        while at < kept.len() {
            let left = kept.len() - at;
            let room = if left > 1 { 7 } else { 0 };
            last = b.choose(room, left, &|n, _| cost(n));
            let of = kept[at].min(last as usize).min(left - 1);
            b.saw(last, of, alone(last));
            took += ms(last);
            at += of + 1;
        }
        (took / (kept.len() as f64 * ms(0)), last)
    }

    /// Steps that fail use up the balance, then a length without prepared steps begins: no look runs before
    /// plain steps have earned the most it can be charged, and the request stays within its budget (#1351).
    #[test]
    fn a_look_waits_until_the_budget_pays_for_it() {
        let mut b = DraftBudget::new(&[1, 3, 7]).unwrap().looking();
        let (mut charged, mut steps, mut looks) = (0.0, 0.0, vec![]);
        let mut saw = |b: &mut DraftBudget, n, took: StepTook| {
            b.saw(n, 0, Some(took));
            (charged, steps) = (charged + took.ms, steps + 1.0);
            assert!(b.balance >= 0.0 && charged - steps <= DraftBudget::limit(charged), "{charged} for {steps}");
        };
        for ms in [3.1, 2.3] {
            assert_eq!(b.choose(7, 900, &|n, _| StepCost { ms: if n == 7 { ms } else { 1.0 + 9.0 * n.min(1) as f64 }, prepare: 0.0, cold: 0.0, steps: 1.0, timed: true, here: usize::MAX }), 7);
            saw(&mut b, 7, StepTook { ms, plain: 1.0 });
        }
        for step in 0..400usize {
            let look = b.look(7, 900 - step, false);
            assert!(look == 0 || b.balance >= DraftBudget::LOOK_MOST);
            if look > 0 {
                looks.push(step);
                b.guessed(0, vec![1; 7]);
            }
            // (a stalled one is charged no more than was kept back for it)
            saw(&mut b, 0, StepTook::beside(if look > 0 { 90.0 } else { 1.0 }, 1.0));
        }
        assert!(looks[0] > 40 && looks.len() >= DraftBudget::LOOKS as usize, "{looks:?}");
        // one with its whole balance looks at once, three times
        let mut b = DraftBudget::new(&[1, 3, 7]).unwrap().looking();
        for _ in 0..DraftBudget::LOOKS {
            assert_eq!(b.look(7, 200, false), 7);
            b.guessed(0, vec![1; 7]);
            b.saw(0, 0, Some(StepTook::beside(90.0, 1.0)));
        }
        assert_eq!(b.look(7, 200, false), 0);
    }

    /// Steps of any price and guesses at their dearest, in any order, over lengths with and without prepared
    /// steps, charge a reply at most its budget.
    #[test]
    fn looks_and_steps_together_have_a_limit() {
        let mut seed = 11u64;
        let mut random = |below: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % below
        };
        let mut looks = 0;
        for keeps in [1, 2, 5, 40] {
            for _ in 0..200 {
                let mut b = DraftBudget::new(&[1, 3, 7]).unwrap().looking();
                let (mut charged, mut made, mut ready) = (0.0, 0.0, false);
                for step in 0..300usize {
                    if random(20) == 0 {
                        ready = !ready;
                    }
                    let dear = 1.0 + random(300) as f64 / 100.0;
                    let price = |n: u64, _: f64| StepCost { ms: if n == 0 { 1.0 } else { dear }, prepare: if n == 0 || ready { 0.0 } else { 9.0 }, cold: 0.0, steps: 50.0, timed: true, here: usize::MAX };
                    let n = b.choose(7, 300 - step, &price);
                    let kept = if n > 0 && random(keeps) > 0 { random(n + 1) as usize } else { 0 };
                    let guess = n == 0 && b.look(7, 300 - step, ready) > 0;
                    let ms = if n > 0 { dear } else if guess { 1.0 + DraftBudget::LOOK_MOST } else { 1.0 };
                    if guess {
                        looks += 1;
                        b.guessed(step, vec![1; 7]);
                    }
                    b.saw(n, kept, Some(StepTook { ms, plain: 1.0 }));
                    b.compare(&vec![i32::from(random(2) == 0); step + 1]);
                    (charged, made) = (charged + ms, made + 1.0 + kept as f64);
                    assert!(b.balance >= 0.0 && charged - made <= DraftBudget::limit(charged), "{charged} for {made}");
                }
            }
        }
        assert!(looks > 1000, "{looks}");
    }

    /// Whatever the drafts do, a reply takes at most `START` plain steps and `SHARE` of its time longer
    /// than one without: none kept, all, all kept until the rule trusts them, and any mixture.
    #[test]
    fn drafts_never_lose_more_than_their_budget() {
        let mut seed = 7u64;
        let mut random = |below: u64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) % below
        };
        for len in [2, 16, 256, 2048] {
            let bound = |t: f64| t <= (1.0 + DraftBudget::START / len as f64) / (1.0 - DraftBudget::SHARE) + 1e-9;
            for kind in 0..40 {
                let run = 1 + random(200);
                let texts = (0..len).map(|i| match kind {
                    0 => 0,
                    1 => 7,
                    2..10 => if (i as u64 / run).is_multiple_of(2) { 7 } else { 0 },
                    _ => random(1 + kind % 8) as usize,
                });
                let (time, _) = reply(&texts.collect::<Vec<_>>(), &[7, 3, 1]);
                assert!(bound(time), "{len} tokens of kind {kind}: {time}");
            }
        }
    }

    /// Text whose drafts are kept is drafted, one whose drafts fail is not, and either is found again when
    /// the text turns.
    #[test]
    fn a_reply_follows_its_text() {
        let (text, prose) = (vec![7; 400], vec![0; 400]);
        assert!(reply(&text, &[7, 3, 1]).1 > 0);
        assert!(reply(&text, &[7, 3, 1]).0 < 0.31);
        assert_eq!(reply(&prose, &[7, 3, 1]).1, 0);
        let turned = |a: &[usize], b: &[usize]| reply(&[a, b].concat(), &[7, 3, 1]).0 * (a.len() + b.len()) as f64;
        assert!(turned(&text, &prose) < 400.0 * 0.31 + 400.0 * 1.06, "{}", turned(&text, &prose));
        assert!(turned(&prose, &text) < 400.0 * 1.01 + 400.0 * 0.6, "{}", turned(&prose, &text));
    }

    /// One count is fixed. A count without room is not taken, a plain step that was never timed is taken
    /// where drafts win by little, and programs that are not prepared must be won back.
    #[test]
    fn counts_room_and_preparation() {
        assert!(DraftBudget::new(&[]).is_none() && DraftBudget::new(&[0]).is_none());
        let timed = |n: u64, _: f64| cost(n);
        let mut fixed = DraftBudget::new(&[7]).unwrap();
        (0..50).for_each(|_| fixed.saw(7, 0, alone(7)));
        assert_eq!([7, 6].map(|room| fixed.choose(room, 100, &timed)), [7, 0]);
        let mut b = DraftBudget::new(&[7, 3, 1]).unwrap();
        (0..20).for_each(|_| b.saw(7, 7, alone(7)));
        assert_eq!([7, 6, 2, 0].map(|room| b.choose(room, 100, &timed)), [7, 3, 1, 0]);
        assert_eq!((b.tokens(2, 100), b.has(2), b.tokens(7, 3)), (1.0, false, 3.0));
        assert_eq!(b.choose(7, 100, &|n, _| StepCost { prepare: if n == 0 { 0.0 } else { 90.0 }, ..timed(n, 0.0) }), 0);
        // single drafts of which 0.65 are kept make hardly more than a plain step
        let mut close = DraftBudget::new(&[1, 7]).unwrap();
        (0..60).for_each(|i| close.saw(1, usize::from(i % 20 < 13), alone(1)));
        close.balance = 1.0;
        close.drafted = 1;
        let seen = |known: bool| close.choose(2, 100, &|n, _| StepCost { timed: n > 0 || known, ..timed(n, 0.0) });
        assert_eq!([seen(true), seen(false)], [1, 0]);
    }

    /// A count the user named wins over the rule wherever steps are chosen: for a step alone and for one that
    /// requests share, when every draft failed, when nothing is prepared, and it never looks first.
    #[test]
    fn a_named_count_wins_over_the_rule() {
        let dear = |n: u64, _: f64| StepCost { prepare: if n == 0 { 0.0 } else { 900.0 }, ..cost(n) };
        for n in 1..=7u64 {
            let mut b = DraftBudget::new(&[n]).unwrap().looking();
            for _ in 0..200 {
                assert_eq!((b.choose(7, 100, &dear), b.look(7, 100, false)), (n, 0));
                b.saw(n, 0, alone(7));
            }
            assert_eq!((0..=7).filter(|&other| b.allows(other, 7)).collect::<Vec<_>>(), [n]);
            assert!((0..=7).all(|other| b.allows(other, n - 1)));
            assert_eq!(b.choose(n - 1, 100, &dear), 0);
        }
        let free = DraftBudget::new(&[7, 3, 1]).unwrap();
        assert!((0..=7).all(|n| free.allows(n, 7)));
    }

    /// A request that can look prepares nothing before the drafter guessed right beside plain steps, then the
    /// count that pays; guesses that fail become rare; one that cannot look goes by what is assumed.
    #[test]
    fn programs_are_prepared_for_drafts_that_were_seen_to_be_kept() {
        let prepare = [(1, 55.0), (3, 65.0), (7, 85.0)];
        for (right, most_looks) in [(true, 4), (false, 40)] {
            let mut b = DraftBudget::new(&[7, 3, 1]).unwrap().looking();
            let (mut ready, mut tokens, mut looks, mut lost) = (vec![], vec![0i32], 0, 0.0);
            while tokens.len() < 2000 {
                let needs = |n: u64| prepare.iter().find(|c| c.0 == n && !ready.contains(&n)).map_or(0.0, |c| c.1);
                let left = 2000 - tokens.len();
                let n = b.choose(7, left, &|n, tokens| StepCost { prepare: needs(n), steps: (left as f64 / tokens).clamp(1.0, 64.0), ..cost(n) });
                let look = if n == 0 { b.look(7, left, !ready.is_empty()) } else { 0 };
                assert!(n == 0 || b.seen >= DraftBudget::LOOKS);
                if n > 0 && !ready.contains(&n) {
                    ready.push(n);
                }
                let made = tokens.len();
                if look > 0 {
                    looks += 1;
                    b.guessed(made, (0..7).map(|i| if right { made as i32 + i } else { -1 }).collect());
                }
                let kept = if right { (n as usize).min(left - 1) } else { 0 };
                tokens.extend((made..=made + kept).map(|t| t as i32));
                let took = ms(n) + if look > 0 { 1.5 } else { 0.0 };
                lost += took / ms(0) - 1.0 - kept as f64;
                b.saw(n, kept, Some(StepTook { ms: took, plain: ms(0) }));
                b.compare(&tokens);
            }
            assert_eq!(ready.contains(&7), right, "{ready:?}");
            assert!((3..=most_looks + 3 * usize::from(right)).contains(&looks), "{looks} looks");
            assert!(right || lost <= DraftBudget::START + DraftBudget::SHARE * 2000.0 * 1.01, "{lost}");
        }
        let cold = |n: u64, _: f64| StepCost { prepare: if n == 0 { 0.0 } else { 65.0 }, steps: 64.0, ..cost(n) };
        assert_eq!(DraftBudget::new(&[7, 3, 1]).unwrap().looking().choose(7, 500, &cold), 0);
        assert!(DraftBudget::new(&[7, 3, 1]).unwrap().choose(7, 500, &cold) > 0);
        assert_eq!(DraftBudget::new(&[7]).unwrap().looking().choose(7, 500, &cold), 7);
        assert_eq!([(6, 100), (7, 8), (7, 100)].map(|(room, left)| DraftBudget::new(&[7, 3]).unwrap().looking().look(room, left, false)), [0, 0, 7]);
    }

    /// Where drafts were given up and none is prepared, a request that may has the fewest prepared for a trial: behind
    /// each rest, if the balance pays for it and enough of the reply is left to win
    /// the preparation back.
    #[test]
    fn a_trial_may_have_its_programs_prepared() {
        let given_up = |balance: f64, plain: u32| {
            let mut b = DraftBudget::new(&[7, 3]).unwrap();
            (0..3).for_each(|_| b.saw(7, 0, None));
            DraftBudget { balance, plain, ..b }
        };
        // (as `Pace` has it: a preparation counts on the steps that the tokens left take)
        let cold = |prepare: f64, left: usize| move |n: u64, tokens: f64| StepCost { prepare: if n == 0 { 0.0 } else { prepare }, cold: if n == 0 { 0.0 } else { prepare }, steps: (left as f64 / tokens).clamp(1.0, 64.0), ..cost(n) };
        let rest = DraftBudget::REST;
        for (plain, want) in [(0, 0), (1, 0), (rest - 1, 0), (rest, 3), (rest + 1, 0), (2 * rest, 3)] {
            assert_eq!(given_up(3.0, plain).trying().choose(7, 500, &cold(65.0, 500)), want, "after {plain}");
            assert_eq!([given_up(3.0, plain), given_up(3.0, plain).looking()].map(|b| b.choose(7, 500, &cold(65.0, 500))), [0; 2]);
        }
        // three drafts lose 0.68 of a plain step, seven 1.23
        let loss = ms(3) / ms(0) - 1.0;
        assert_eq!([loss.next_down(), loss.next_up(), 1.0, 16.0].map(|have| given_up(have, rest).trying().choose(7, 500, &cold(65.0, 500))), [0, 3, 3, 3]);
        assert_eq!([2, 3].map(|room| given_up(3.0, rest).trying().choose(room, 500, &cold(65.0, 500))), [0, 3]);
        // A trial is taken where whole steps that keep every draft write the rest faster than plain ones by GAIN, the
        // preparation included, and nowhere else.
        let (mut taken, mut refused) = (0, 0);
        for prepare in [20.0, 65.0, 109.44, 400.0] {
            for left in rest as usize + 1..256 {
                let wins = |n: u64| (prepare + left.div_ceil(n as usize + 1) as f64 * ms(n)) * DraftBudget::GAIN < left as f64 * ms(0);
                let n = given_up(3.0, rest).trying().choose(7, left, &cold(prepare, left));
                assert_eq!(n, [3, 7].into_iter().find(|&n| wins(n)).unwrap_or(0), "{left} tokens left, {prepare} ms");
                *(if n > 0 { &mut taken } else { &mut refused }) += 1;
            }
        }
        assert!(taken > 300 && refused > 50, "{taken} taken, {refused} refused");
        assert_eq!(given_up(3.0, rest).trying().choose(7, rest as usize, &cold(20.0, rest as usize)), 0);
        // none is prepared where another one is there, also while the balance does not pay for that one
        let seven = |n: u64, tokens| if n == 7 { cost(7) } else { cold(65.0, 500)(n, tokens) };
        assert_eq!([0.7, 3.0].map(|have| given_up(have, rest).trying().choose(7, 500, &seven)), [0, 7]);
        // one that is prepared waits for its rest, and good drafts wait for no trial
        assert_eq!(given_up(3.0, rest).trying().choose(7, 500, &|n, tokens| if n == 7 { cost(7) } else { cold(65.0, 500)(n, tokens) }), 7);
        assert_eq!([DraftBudget::new(&[7, 3]).unwrap(), DraftBudget::new(&[7, 3]).unwrap().trying()].map(|b| b.choose(7, 500, &cold(65.0, 500))), [3; 2]);
    }

    /// A guess is decided by the first token it missed or by its last one, and waits until then.
    #[test]
    fn guesses_are_compared_with_the_tokens_that_come() {
        let mut b = DraftBudget::new(&[3, 1]).unwrap().looking();
        b.guessed(1, vec![5, 6, 7]);
        b.guessed(2, vec![9, 9, 9]);
        b.compare(&[4, 5]);
        assert_eq!((b.seen, b.open.len()), (0, 2));
        b.compare(&[4, 5, 6]);
        assert_eq!((b.seen, b.open.len(), b.last), (1, 1, 0));
        b.compare(&[4, 5, 6, 7]);
        assert_eq!((b.seen, b.open.len(), b.last), (2, 0, 2));
        assert_eq!(b.tested[..], [1.0 * DraftBudget::FADE + 1.0, 1.0, 1.0]);
    }

    /// Requests that share a step pay for all that wait for it, out of balances that suffice, and none
    /// drafts on where nobody can pay.
    #[test]
    fn shared_steps_are_paid_for_by_those_that_draft() {
        let of = |balance: f64| DraftBudget { balance, ..DraftBudget::new(&[7, 3]).unwrap() };
        let (rich, some, poor) = (of(16.0), of(3.5), of(0.1));
        let fixed = DraftBudget { balance: -90.0, ..DraftBudget::new(&[7]).unwrap() };
        // (30 against 10: each of those that wait loses two plain steps)
        assert_eq!(DraftBudget::share(&[Some(&rich), Some(&some)], 30.0, 10.0), Some(vec![Some(2.0); 2]));
        assert_eq!(DraftBudget::share(&[Some(&rich), Some(&poor), None], 30.0, 10.0), Some(vec![Some(6.0), None, None]));
        assert_eq!(DraftBudget::share(&[Some(&some), Some(&poor)], 30.0, 10.0), None);
        assert_eq!(DraftBudget::share(&[Some(&fixed), Some(&poor)], 30.0, 10.0), Some(vec![Some(4.0), None]));
        assert_eq!(DraftBudget::share(&[None, None], 30.0, 10.0), None);
        assert_eq!(DraftBudget::share(&[Some(&poor), None], 9.0, 10.0), Some(vec![Some(0.0), None]));
        // drafts that always fail: the group stops, and its loss stays within what its members had
        for lanes in [2usize, 4, 16] {
            let mut group = vec![DraftBudget::new(&[7, 3]).unwrap(); lanes];
            let (mut lost, mut whole, mut drafted) = (0.0, 0.0, 0);
            for _ in 0..3000 {
                match DraftBudget::share(&group.iter().map(Some).collect::<Vec<_>>(), 30.0, 10.0) {
                    Some(parts) => {
                        (lost, whole, drafted) = (lost + 2.0 * lanes as f64, whole + 3.0 * lanes as f64, drafted + 1);
                        for (b, part) in group.iter_mut().zip(parts) {
                            b.saw(7, 0, part.map(|p| StepTook { ms: 1.0 + p, plain: 1.0 }));
                        }
                    }
                    None => {
                        whole += lanes as f64;
                        group.iter_mut().for_each(|b| b.saw(0, 0, Some(StepTook { ms: 1.0, plain: 1.0 })));
                    }
                }
                assert!(lost <= lanes as f64 * DraftBudget::START + DraftBudget::SHARE * whole + 1e-6, "{lanes} lanes: {lost}");
            }
            assert!((1..40).contains(&drafted), "{lanes} lanes: {drafted} steps");
        }
    }

    /// Whether the budget lets a step be taken that takes `ms` where a plain one takes `plain`, whatever its rate:
    /// a trial takes the fewest drafts that the balance pays for.
    fn admits(b: &DraftBudget, ms: f64, plain: f64) -> bool {
        let trial = DraftBudget { plain: DraftBudget::REST, ..b.clone() };
        trial.choose(7, 900, &|n, _| StepCost { ms: if n == 0 { plain } else { ms }, prepare: 0.0, cold: 0.0, steps: 1.0, timed: true, here: usize::MAX }) > 0
    }

    /// `SHARE` less 2^-46, exact in `f64`: `margin` of `draft_budget.rt`.
    const MARGIN: f64 = DraftBudget::SHARE - 1.0 / (1u64 << 46) as f64;

    fn with(balance: f64) -> DraftBudget {
        DraftBudget { balance, ..DraftBudget::new(&[3, 7]).unwrap().looking() }
    }

    /// Steps of any length at the very edge of what the balance admits, all of whose drafts are rejected, looks at
    /// their dearest, and parts of shared steps leave the 0.7 % that their charge brings in, less 2^-46 at most: the margin
    /// that `draft_budget.rt` proves for every `f64` (#1510).
    #[test]
    fn rounding_stays_far_below_the_margin() {
        let mut seed = 1510u64;
        let mut random = |below: f64| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64 * below
        };
        let margin = |b: &DraftBudget| assert!(b.balance >= MARGIN, "{}", b.balance);
        let mut payers = 0;
        for _ in 0..50_000 {
            let plain = 0.01 + random(300.0);
            let mut b = with(random(DraftBudget::MOST));
            let mut ms = plain * (1.0 + b.balance);
            while !admits(&b, ms, plain) {
                ms = ms.next_down();
            }
            while admits(&b, ms.next_up(), plain) {
                ms = ms.next_up();
            }
            b.saw(7, 0, Some(StepTook { ms, plain }));
            margin(&b);
            let mut b = with(DraftBudget::LOOK_MOST);
            assert!(b.look(7, 900, false) == 7 && with(DraftBudget::LOOK_MOST.next_down()).look(7, 900, false) == 0);
            b.saw(0, 0, Some(StepTook::beside(plain * (1.0 + random(3.0)), plain)));
            margin(&b);
            // (the first pays with all it has where the others have as much)
            let all: Vec<DraftBudget> = (0..1 + random(9.0) as usize).map(|i| with(if i == 0 { 1.0 } else { 1.0 + random(3.0) })).collect();
            let parts = DraftBudget::share(&all.iter().map(Some).collect::<Vec<_>>(), 2.0 * plain, plain).unwrap();
            for (mut b, part) in all.into_iter().zip(parts) {
                let Some(part) = part else { continue };
                b.saw(7, 0, Some(StepTook { ms: 1.0 + part, plain: 1.0 }));
                margin(&b);
                payers += 1;
            }
        }
        assert!(payers > 100_000, "{payers}");
    }

    /// The same at the ends of what an `f64` holds: a step of any two finite times above 0, and a look beside a plain step
    /// of 2^-1000 to 2^1000 ms, far beyond what a clock gives. Below that range 1.5 times a plain step may round to 2 of it,
    /// which the balance kept back for a look does not pay for. A time that is no time is not charged.
    #[test]
    fn the_smallest_and_largest_times_overdraw_nothing() {
        let tiny = f64::from_bits(1);
        let times = [tiny, 3.0 * tiny, f64::MIN_POSITIVE.next_down(), f64::MIN_POSITIVE, 1e-300, 0.1, 8.4, 1e300, f64::MAX];
        let mut taken = 0;
        for balance in [0.0, tiny, 1e-17, 0.007, 0.5, 1.0, 3.5, 15.0f64.next_up(), DraftBudget::MOST] {
            for plain in times {
                for ms in times.into_iter().chain([plain * (1.0 + balance), (plain * (1.0 + balance)).next_up(), (plain * (1.0 + balance)).next_down()]) {
                    if !(ms > 0.0 && ms.is_finite() && admits(&with(balance), ms, plain)) {
                        continue;
                    }
                    for kept in [0, 7] {
                        let mut b = with(balance);
                        b.saw(7, kept, Some(StepTook { ms, plain }));
                        assert!((MARGIN..=DraftBudget::MOST).contains(&b.balance), "{} behind {ms} for {plain} at {balance}", b.balance);
                    }
                    taken += 1;
                }
            }
        }
        assert!(taken > 300, "{taken}");
        let looked = |ms: f64, plain: f64| {
            let mut b = with(DraftBudget::LOOK_MOST);
            b.saw(0, 0, Some(StepTook::beside(ms, plain)));
            b.balance
        };
        for plain in [2f64.powi(-1000), 2f64.powi(-1000).next_up(), 0.1, 8.4, 2f64.powi(1000).next_down(), 2f64.powi(1000)] {
            for ms in [0.0, tiny, plain, plain.next_up(), 1.5 * plain, 2.0 * plain, f64::MAX, f64::INFINITY] {
                assert!(looked(ms, plain) >= MARGIN, "{ms} for {plain}");
            }
        }
        assert!(looked(1.0, tiny) < 0.0);
        for no_time in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut b = with(1.0);
            b.saw(7, 0, Some(StepTook { ms: no_time, plain: 1.0 }));
            b.saw(7, 0, Some(StepTook { ms: 1.0, plain: no_time }));
            assert_eq!(b.balance, 1.0);
        }
    }

    /// The rules in `f64` asked of both languages, for balances and times of any kind: the same bits. So what is proved of
    /// the functions in Rattle is what the ones here compute.
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn rust_and_rattle_round_alike() {
        use gaudium_base::both::{self, Dice, Part, Same};
        let mut dice = Dice(1510);
        let odd = [0.0, -0.0, f64::from_bits(1), f64::MIN_POSITIVE, f64::MAX, f64::INFINITY, f64::NAN, -1.0];
        let mut seen = [0u32; 6];
        for turn in 0..200_000 {
            let part_of = |dice: &mut Dice, most: f64| dice.below(1 << 53) as f64 / (1u64 << 53) as f64 * most;
            let balance = match dice.below(8) {
                0 => [0.0, 0.007, 0.5f64.next_down(), 0.5, 1.0, 3.5, 16.0f64.next_down(), 16.0][dice.below(8)],
                _ => part_of(&mut dice, 16.0),
            };
            let plain = match dice.below(16) {
                0 => odd[dice.below(8)],
                1 => f64::from_bits(dice.below(0x7ff0_0000_0000_0000) as u64),
                _ => 0.01 + part_of(&mut dice, 300.0),
            };
            let edge = plain * (1.0 + balance);
            let ms = match dice.below(8) {
                0 => odd[dice.below(8)],
                1 => f64::from_bits(dice.below(0x7ff0_0000_0000_0000) as u64),
                2 | 3 => [edge.next_down(), edge, edge.next_up()][dice.below(3)],
                _ => plain * part_of(&mut dice, 20.0),
            };
            let kept = dice.below(8);
            let b = with(balance);
            let saw = |kept: usize, took: StepTook| {
                let mut b = b.clone();
                b.saw(7, kept, Some(took));
                Same(b.balance.to_bits())
            };
            // (the test alone: `choose` would leave out a step whose rate is no number)
            let taken = !(ms / plain - 1.0 > balance);
            if [ms, plain].iter().all(|t| t.is_finite() && *t > 1e-200 && *t < 1e200) {
                assert_eq!(taken, admits(&b, ms, plain), "{ms} for {plain} at {balance}");
            }
            let step = || if taken { saw(kept, StepTook { ms, plain }) } else { saw(0, StepTook { ms: plain, plain }) };
            assert!(both::compare(Part::SafetyCore, 24, step, || Same(rattle::after_step_ms(balance, ms, plain, kept as u64).to_bits())).1, "turn {turn}: {ms} for {plain} at {balance}, {kept} kept");
            seen[usize::from(taken)] += 1;

            // (`clamp` ends the process where a plain step has no time, or one below 0)
            if plain >= 0.0 {
                let looks = b.look(7, 900, false) > 0;
                let look = || saw(0, if looks { StepTook::beside(ms, plain) } else { StepTook { ms: plain, plain } });
                assert!(both::compare(Part::SafetyCore, 24, look, || Same(rattle::after_look_ms(balance, ms, plain).to_bits())).1, "turn {turn}: a look of {ms} for {plain} at {balance}");
                seen[2 + usize::from(looks)] += 1;
            }

            // (one request alone: its part is all that is lost, the balance itself or just beside it now and then)
            let whole = [1.0 + balance, (1.0 + balance).next_up(), 1.0 + part_of(&mut dice, 20.0)][dice.below(3)];
            let part = whole - 1.0;
            let paid = DraftBudget::share(&[Some(&b)], whole, 1.0).map(|parts| parts[0].unwrap());
            assert!(paid.is_none_or(|p| p == part));
            let shared = || paid.map_or(Same(balance.to_bits()), |part| saw(kept, StepTook { ms: 1.0 + part, plain: 1.0 }));
            assert!(both::compare(Part::SafetyCore, 24, shared, || Same(rattle::after_part_ms(balance, part, kept as u64).to_bits())).1, "turn {turn}: a part of {part} at {balance}, {kept} kept");
            seen[4 + usize::from(paid.is_some())] += 1;
        }
        assert!(seen.iter().all(|&n| n > 5_000), "steps, looks and parts, each refused and taken: {seen:?}");
    }

    /// Every rule of the limit asked of both languages. Amounts are multiples of 1/512 plain step, which are exact in
    /// `f64` and in billionths, so that both decide alike at the very edge too. What a step leaves is compared to a few
    /// billionths: Rattle rounds the 0.7 % down and a part up.
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn rust_and_rattle_keep_the_same_budget() {
        use gaudium_base::both::{self, Dice, Part, Same, SameBits};
        /// Amounts by place, `None` where there is none.
        #[derive(Debug)]
        struct Near(Vec<Option<f64>>);
        impl SameBits for Near {
            fn same_bits(&self, other: &Self) -> bool {
                const NEAR: f64 = 4e-9;
                self.0.len() == other.0.len()
                    && self.0.iter().zip(&other.0).all(|pair| match pair {
                        (Some(a), Some(b)) => (a - b).abs() <= NEAR,
                        // (one language may find a balance just overdrawn that is just not in the other)
                        (Some(one), None) | (None, Some(one)) => *one <= NEAR,
                        (None, None) => true,
                    })
            }
        }
        const UNIT: u64 = rattle::PLAIN / 512;
        let real = |units: u64| units as f64 / 512.0;
        let whole = |billionths: Option<u64>| billionths.map(|v| v as f64 / rattle::PLAIN as f64);
        let left = |b: &DraftBudget| (b.balance >= 0.0).then_some(b.balance);
        let mut dice = Dice(1351);
        let mut seen = [0u32; 8];
        let mut count = |what: usize, is: bool| seen[2 * what + usize::from(is)] += 1;
        for _ in 0..100_000 {
            let balance = match dice.below(4) {
                0 => [0, 1, 255, 256, 257, 512, 8191, 8192][dice.below(8)],
                _ => dice.below(8193) as u64,
            };
            let part = match dice.below(3) {
                0 => (balance + dice.below(3) as u64).saturating_sub(1),
                _ => dice.below(9000) as u64,
            };
            let b = with(real(balance));
            let own = rattle::funds(Some((false, balance * UNIT)));

            let (looks, same) = both::compare(Part::SafetyCore, 8, || Same(b.look(7, 900, false) > 0), || Same(rattle::look(balance * UNIT)));
            assert!(same, "a look at {balance}");
            count(0, looks.0);
            let took = dice.below(2048) as u64;
            let look = || {
                let mut b = b.clone();
                let price = if looks.0 { StepTook::beside(real(took), 1.0) } else { StepTook { ms: 1.0, plain: 1.0 } };
                b.saw(0, 0, Some(price));
                Near(vec![left(&b)])
            };
            assert!(both::compare(Part::SafetyCore, 16, look, || Near(vec![whole(rattle::after_look(balance * UNIT, took * UNIT))])).1, "behind a look at {balance} that took {took}");
            assert_eq!(StepTook::beside(real(took), 1.0).ms, whole(Some(rattle::beside(took * UNIT))).unwrap());

            let (taken, same) = both::compare(Part::SafetyCore, 16, || Same(admits(&b, 1.0 + real(part), 1.0)), || Same(rattle::pays(own, part * UNIT)));
            assert!(same, "a step that loses {part} at {balance}");
            count(1, taken.0);
            let rejected = || {
                let mut b = b.clone();
                b.saw(7, 0, Some(StepTook { ms: if taken.0 { 1.0 + real(part) } else { 1.0 }, plain: 1.0 }));
                Near(vec![left(&b)])
            };
            assert!(both::compare(Part::SafetyCore, 16, rejected, || Near(vec![whole(rattle::after_rejected(balance * UNIT, part * UNIT))])).1, "behind a step that loses {part} at {balance}");
            // any charge, admitted or not, with drafts kept
            let (charged, kept) = (1 + dice.below(20_000) as u64, dice.below(8));
            let any = || {
                let mut b = b.clone();
                b.saw(7, kept, Some(StepTook { ms: real(charged), plain: 1.0 }));
                Near(vec![left(&b)])
            };
            let (now, same) = both::compare(Part::SafetyCore, 24, any, || Near(vec![whole(rattle::after(balance * UNIT, charged * UNIT, kept as u64))]));
            assert!(same, "{charged} at {balance}, {kept} kept");
            count(2, now.0[0].is_some());
            // a fixed count is taken whatever it loses
            assert!(DraftBudget { balance: -real(part), ..DraftBudget::new(&[7]).unwrap() }.choose(7, 900, &|n, _| StepCost { ms: 1.0 + n as f64 * real(part), prepare: 0.0, cold: 0.0, steps: 1.0, timed: true, here: usize::MAX }) == 7);
            assert!(rattle::pays(rattle::funds(Some((true, balance * UNIT))), 7 * part * UNIT));

            // several that share a step: without a part in the drafts, with a fixed count, or with a balance
            let all: Vec<(Option<DraftBudget>, u64)> = (0..1 + dice.below(17))
                .map(|_| match dice.below(8) {
                    0 | 1 => (None, 0),
                    2 => (DraftBudget::new(&[7]), rattle::funds(Some((true, 0)))),
                    _ => {
                        let balance = if dice.below(3) == 0 { balance } else { dice.below(8193) as u64 };
                        (Some(with(real(balance))), rattle::funds(Some((false, balance * UNIT))))
                    }
                })
                .collect();
            let lost = if dice.below(2) == 0 { balance } else { dice.below(4096) as u64 };
            let (budgets, funds): (Vec<_>, Vec<_>) = all.iter().map(|(b, funds)| (b.as_ref(), *funds)).unzip();
            let split = || Near(DraftBudget::share(&budgets, 1.0 + real(lost), 1.0).unwrap_or_else(|| vec![None; budgets.len()]));
            let shared = rattle::share(&funds, lost * UNIT);
            let in_rattle = || Near(funds.iter().map(|&f| shared.filter(|&(part, _)| rattle::pays(f, part)).and_then(|(part, _)| whole(Some(part)))).collect());
            let (parts, same) = both::compare(Part::SafetyCore, 8 * funds.len(), split, in_rattle);
            assert!(same, "{lost} shared by {funds:?}: {parts:?}");
            let payers = parts.0.iter().flatten().count() as u64;
            assert_eq!(payers, shared.map_or(0, |s| s.1), "{lost} shared by {funds:?}");
            assert!(shared.is_none() || parts.0.iter().flatten().sum::<f64>() >= real(lost) * funds.len() as f64 - 1e-9);
            count(3, shared.is_some());
            for (at, (b, part)) in budgets.iter().zip(&parts.0).enumerate() {
                let Some(b) = b.filter(|b| b.counts.len() > 1) else { continue };
                let behind = || {
                    let mut b = b.clone();
                    b.saw(7, 0, part.map(|part| StepTook { ms: 1.0 + part, plain: 1.0 }));
                    Near(vec![left(&b)])
                };
                let (now, same) = both::compare(Part::SafetyCore, 8 * funds.len(), behind, || Near(vec![whole(rattle::after_shared(&funds, lost * UNIT, at))]));
                assert!(same && now.0[0].is_some(), "request {at} of {funds:?} behind a step that loses {lost}: {now:?}");
            }
        }
        assert!(seen.iter().all(|&n| n > 2_000), "looks, steps, charges and shares, each refused and taken: {seen:?}");
    }
}

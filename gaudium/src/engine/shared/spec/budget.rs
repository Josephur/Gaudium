//! How many drafts the next step checks, with a plain step as one of the choices and a limit on the time
//! that drafts may lose against plain steps.

/// What a step takes: its milliseconds, those its programs still take to prepare for each step that
/// follows, and whether a step like it was timed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepCost {
    pub ms: f64,
    pub prepare: f64,
    pub timed: bool,
}

/// Chooses the drafts of a request's steps. Of the counts the request may have, and none, it takes the one
/// that makes the most tokens a millisecond by the drafts kept so far. Text whose drafts fail is not known
/// beforehand, so what drafts lose is counted: a step may draft only while the balance pays for keeping
/// none of them. One count alone is a fixed one.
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
    balance: f64,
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
    const START: f64 = 3.5;
    const MOST: f64 = 16.0;
    const SHARE: f64 = 0.007;
    /// What is assumed of a position nothing was tested at, the tests that counts for, and what is left of a
    /// test at the next one.
    const KEPT: f64 = 0.8;
    const WEIGHT: f64 = 6.0;
    const FADE: f64 = 0.97;
    /// The same by what the step before kept: of the first position, and of those behind it.
    const RUNS: [[f64; 2]; 3] = [[0.5, 0.6], [0.65, 0.7], [0.85, 0.88]];
    const RUN_FADE: f64 = 0.95;
    /// Plain steps between two trials with drafts.
    const REST: u32 = 8;
    /// Steps with drafts behind which a plain one is timed again, where drafts win by less than `CLOSE`.
    const LOOK: u32 = 64;
    const CLOSE: f64 = 1.25;

    /// `None` without a count.
    pub fn new(counts: &[u64]) -> Option<Self> {
        let mut counts: Vec<u64> = counts.iter().copied().filter(|&n| n > 0).collect();
        counts.sort_unstable_by(|a, b| b.cmp(a));
        counts.dedup();
        let most = *counts.first()? as usize;
        Some(Self { counts, kept: vec![0.0; most], tested: vec![0.0; most], runs: Default::default(), last: 1, balance: Self::START, plain: 0, drafted: 0 })
    }

    /// Whether `n` is one of the counts.
    pub fn has(&self, n: u64) -> bool {
        self.counts.contains(&n)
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
    // TODO(rusty-bends-overhaul): the count is one of the request's and at most room, or 0.
    pub fn choose(&self, room: u64, left: usize, cost: &dyn Fn(u64, f64) -> StepCost) -> u64 {
        if let [only] = self.counts[..] {
            return if only <= room { only } else { 0 };
        }
        let plain = cost(0, 1.0);
        let least = 1.0 / (plain.ms + plain.prepare);
        let paid = |ms: f64| ms / plain.ms - 1.0 <= self.balance;
        let mut best: Option<(u64, f64)> = None;
        let mut fewest = 0;
        for &n in self.counts.iter().filter(|&&n| n <= room) {
            let tokens = self.tokens(n, left);
            let step = cost(n, tokens);
            if !paid(step.ms) {
                continue;
            }
            fewest = n;
            let rate = tokens / (step.ms + step.prepare);
            if best.is_none_or(|b| rate > b.1) {
                best = Some((n, rate));
            }
        }
        match best {
            Some((_, rate)) if rate <= least => {
                // A trial, so that text whose drafts are kept again is seen.
                if self.plain >= Self::REST && self.plain.is_multiple_of(Self::REST) && left > Self::REST as usize { fewest } else { 0 }
            }
            Some((_, rate)) if rate < Self::CLOSE * least && (!plain.timed || self.drafted >= Self::LOOK) => 0,
            Some((n, _)) => n,
            None => 0,
        }
    }

    /// A step checked `n` drafts and kept the first `kept`. `ms`: what such a step takes and a plain one
    /// there, if the step was this request's alone.
    // TODO(rusty-bends-overhaul): what the steps of a request took beyond a plain step a token is at most
    // START plain steps and SHARE of the whole.
    pub fn saw(&mut self, n: u64, kept: usize, ms: Option<[f64; 2]>) {
        let kept = kept.min(n as usize);
        if n == 0 {
            (self.plain, self.drafted) = (self.plain.saturating_add(1), 0);
        } else {
            (self.plain, self.drafted) = (0, self.drafted.saturating_add(1));
        }
        for i in 0..(n as usize).min(kept + 1).min(self.kept.len()) {
            self.kept[i] = self.kept[i] * Self::FADE + f64::from(u8::from(i < kept));
            self.tested[i] = self.tested[i] * Self::FADE + 1.0;
            let run = &mut self.runs[self.last][i.min(1)];
            run.kept = run.kept * Self::RUN_FADE + f64::from(u8::from(i < kept));
            run.tested = run.tested * Self::RUN_FADE + 1.0;
        }
        if n > 0 {
            self.last = if kept == 0 { 0 } else if kept == n as usize { 2 } else { 1 };
        }
        if let Some([took, plain]) = ms.filter(|ms| ms.iter().all(|t| t.is_finite() && *t > 0.0)) {
            let took = took / plain;
            self.balance = (self.balance + Self::SHARE * took + 1.0 + kept as f64 - took).min(Self::MOST);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Milliseconds of steps with 0, 1, 3 and 7 drafts at 131,072 tokens, as measured.
    fn ms(n: u64) -> f64 {
        match n {
            0 => 12.6,
            1 => 17.64,
            3 => 21.15,
            _ => 28.15,
        }
    }

    /// The time of a reply whose drafts are kept as `kept` says of each token, against plain steps alone,
    /// and the count of its last step.
    fn reply(kept: &[usize], counts: &[u64]) -> (f64, u64) {
        let mut b = DraftBudget::new(counts).unwrap();
        let (mut at, mut took, mut last) = (0, 0.0, 0);
        while at < kept.len() {
            let left = kept.len() - at;
            let room = if left > 1 { 7 } else { 0 };
            last = b.choose(room, left, &|n, _| StepCost { ms: ms(n), prepare: 0.0, timed: true });
            let of = kept[at].min(last as usize).min(left - 1);
            b.saw(last, of, Some([ms(last), ms(0)]));
            took += ms(last);
            at += of + 1;
        }
        (took / (kept.len() as f64 * ms(0)), last)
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
        let timed = |n: u64, _: f64| StepCost { ms: ms(n), prepare: 0.0, timed: true };
        let mut fixed = DraftBudget::new(&[7]).unwrap();
        (0..50).for_each(|_| fixed.saw(7, 0, Some([ms(7), ms(0)])));
        assert_eq!([7, 6].map(|room| fixed.choose(room, 100, &timed)), [7, 0]);
        let mut b = DraftBudget::new(&[7, 3, 1]).unwrap();
        (0..20).for_each(|_| b.saw(7, 7, Some([ms(7), ms(0)])));
        assert_eq!([7, 6, 2, 0].map(|room| b.choose(room, 100, &timed)), [7, 3, 1, 0]);
        assert_eq!((b.tokens(2, 100), b.has(2), b.tokens(7, 3)), (1.0, false, 3.0));
        assert_eq!(b.choose(7, 100, &|n, _| StepCost { prepare: if n == 0 { 0.0 } else { 90.0 }, ..timed(n, 0.0) }), 0);
        // single drafts of which 0.65 are kept make hardly more than a plain step
        let mut close = DraftBudget::new(&[1, 7]).unwrap();
        (0..60).for_each(|i| close.saw(1, usize::from(i % 20 < 13), Some([ms(1), ms(0)])));
        close.balance = 1.0;
        close.drafted = 1;
        let seen = |known: bool| close.choose(2, 100, &|n, _| StepCost { timed: n > 0 || known, ..timed(n, 0.0) });
        assert_eq!([seen(true), seen(false)], [1, 0]);
    }
}

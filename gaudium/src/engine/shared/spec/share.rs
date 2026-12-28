//! The one width the lanes of a block share: what each lane would choose, and what the block pays for it.

use crate::engine::direct_lanes::LanePace;
use crate::engine::shared::spec::width::WidthPolicy;
use crate::tree::TreeCost;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

/// What one lane may have verified in a step that several take together.
#[derive(Debug, Clone, PartialEq)]
pub struct LaneShare {
    /// The rows it has to have.
    pub least: usize,
    /// The tokens it expects of one row, of two, and so on up to the most it may have.
    pub tokens: Vec<f64>,
}

impl LaneShare {
    fn most(&self, rows: usize) -> usize {
        self.tokens.len().min(rows)
    }
}

/// The rows of a step that several lanes take together. The step has as many of each, but a row that
/// a lane leaves unused costs next to nothing, and one it does use reads experts of its own. So this
/// picks the step and the rows of every lane in it that give all lanes together the most tokens per
/// millisecond. What each lane may expect of its drafts the caller knows; the times are measured: one
/// of each step, and one a row in use that all steps have in common.
#[derive(Debug, Clone, Default)]
pub struct SharedWidth {
    cost: TreeCost,
    /// Rows a lane and rows in use of the steps timed.
    taken: BTreeSet<(usize, usize)>,
    /// Steps by rows a lane whose first launches, which also load them, are still due.
    loaded: BTreeMap<usize, usize>,
    row_ms: Option<f64>,
    /// Milliseconds of all steps so far.
    clock: f64,
    /// Whether drafts pay, for a lane that writes alone and for several.
    pays: [Pays; 2],
}

/// Whether the drafts of some lanes give more tokens a millisecond than steps of one row of each. The
/// clock and the tokens the lanes kept decide; the tokens are the same either way.
#[derive(Debug, Clone, Default)]
struct Pays {
    /// Rounds with drafts since they were taken up, [`SharedWidth::WINDOW`] at most, and what one of them
    /// was worth in steps of one row: the mean, and how far one is from it (squared).
    rounds: u32,
    gain: f64,
    spread: f64,
    /// Milliseconds of such a round.
    ms: f64,
    /// The next wait for a trial, in longest ones (0: the first, [`SharedWidth::FIRST`]).
    wait: f64,
    paused: Option<Pause>,
}

/// Lanes that may draft and do not.
#[derive(Debug, Clone)]
struct Pause {
    /// When the drafts stopped, and how long until they are tried again: for the same requests, and when
    /// all of those are gone.
    since: f64,
    wait: f64,
    others: f64,
    /// The lanes that wrote then and have the same request still.
    of: BTreeSet<usize>,
}

impl Pays {
    /// The most a round may be worth by what was seen.
    fn most(&self) -> f64 {
        self.gain + 2. * (self.spread / f64::from(self.rounds.max(1))).sqrt()
    }
}

impl SharedWidth {
    /// The step of one row that a lane which writes alone has to itself: its rows in [`Self::observe`].
    pub const OWN_ROW: usize = 0;
    /// Rounds with drafts that say what one is worth now.
    const WINDOW: u32 = 32;
    /// How much more a round has to be worth than a step of one row for that one's time to be believed
    /// when it is out of date.
    const CLEAR: f64 = 1.25;
    /// The first wait, in longest ones. Each trial in a row that finds the same makes the next twice as long.
    /// The first tokens of a reply say little about the others, and one request little about the next.
    pub(in crate::engine) const FIRST: f64 = 0.25;
    /// Rows in use must differ this much (as a sum of squares) before they say what one costs.
    const SPREAD: f64 = 18.0;
    /// The first launches of a step, one on either side of the caches, are not timed.
    pub(in crate::engine) const LOADS: usize = 2;

    fn key(rows: usize, used: usize) -> String {
        format!("shared{rows}/{used}")
    }

    /// The timed steps of `rows` rows a lane that are not out of date: rows in use, ms, weight.
    fn times(&self, rows: usize) -> impl Iterator<Item = (f64, f64, f64)> + '_ {
        self.taken.range((rows, 0)..(rows + 1, 0)).filter_map(|&(rows, used)| {
            let key = Self::key(rows, used);
            let &(ms, n) = self.cost.measured.get(&key).filter(|_| !self.cost.stale(&key))?;
            Some((used as f64, ms, n.min(8) as f64))
        })
    }

    /// Of those steps: launches, and the mean rows in use and ms.
    fn mean(&self, rows: usize) -> (f64, f64, f64) {
        let (n, used, ms) = self.times(rows).fold((0., 0., 0.), |(n, u, m), (used, ms, w)| (n + w, u + w * used, m + w * ms));
        (n, used / n.max(1.), ms / n.max(1.))
    }

    /// What a step of `plain` rows ([`Self::OWN_ROW`] or 1) takes `lanes` lanes, and whether that is out
    /// of date. `None`: it was not timed yet.
    fn plain_ms(&self, plain: usize, lanes: usize) -> Option<(f64, bool)> {
        let (n, used, ms) = self.mean(plain);
        let fresh = n >= WidthPolicy::MIN_TIMED as f64;
        let (n, used, ms) = if fresh {
            (n, used, ms)
        } else {
            let all = self.taken.range((plain, 0)..(plain + 1, 0)).filter_map(|&(rows, used)| Some((used as f64, self.cost.measured.get(&Self::key(rows, used))?)));
            let (n, used, ms) = all.fold((0., 0., 0.), |(n, u, m), (used, &(ms, k))| (n + k as f64, u + k as f64 * used, m + k as f64 * ms));
            (n, used / n.max(1.), ms / n.max(1.))
        };
        (n >= WidthPolicy::MIN_TIMED as f64).then(|| ((ms + self.row_ms.unwrap_or(0.) * (lanes as f64 - used)).max(1e-3), !fresh))
    }

    /// Lane `lane` starts to write for another request.
    pub fn begins(&mut self, lane: usize) {
        self.pays.iter_mut().filter_map(|p| p.paused.as_mut()).for_each(|p| {
            p.of.remove(&lane);
        });
    }

    /// Whether `lanes` that may draft do so in their next step; else each has one row, in a step of
    /// `plain` rows. Drafts stop where they are clearly worth less than those steps by the time and the
    /// tokens of the last rounds, and are tried again: soon at first and for other requests, in the end as
    /// often as [`LanePace`] tries a slower way.
    // TODO(rusty-bends-overhaul): drafts that stopped are tried again after a bounded time, and once they
    // are taken up they stay for `LanePace::TRIAL` rounds at least.
    pub fn drafts(&mut self, plain: usize, lanes: &[usize]) -> bool {
        let Some((_, old)) = self.plain_ms(plain, lanes.len()) else { return false };
        let way = &mut self.pays[usize::from(lanes.len() > 1)];
        if let Some(pause) = &way.paused {
            let same = lanes.iter().any(|lane| pause.of.contains(lane));
            if self.clock - pause.since < if same { pause.wait } else { pause.others } {
                return false;
            }
            *way = Pays { wait: if same { way.wait } else { 0. }, ..Pays::default() };
            return true;
        }
        if way.rounds < LanePace::TRIAL {
            return true;
        }
        if old && way.gain < Self::CLEAR {
            return false;
        }
        if way.most() >= 1. {
            return true;
        }
        // (a trial loses what its rounds are worth less, and a round without drafts, behind which the
        // drafters start again)
        let lost = way.ms * (1. + (1. - way.gain) * f64::from(LanePace::TRIAL));
        // (drafts that paid for long are no trial that failed)
        let wait = if way.rounds < Self::WINDOW { way.wait.max(Self::FIRST) } else { Self::FIRST };
        way.wait = (2. * wait).min(1.);
        let longest = lost * LanePace::PAYS;
        way.paused = Some(Pause { since: self.clock, wait: wait * longest, others: Self::FIRST * longest, of: lanes.iter().copied().collect() });
        false
    }

    /// `lanes` lanes took a round of `rows` rows with drafts, which gave `tokens` tokens a lane in `ms`
    /// milliseconds. `plain`: as for [`Self::drafts`]. (Before [`Self::observe`] of the same round.)
    pub fn drafted(&mut self, (plain, lanes): (usize, usize), rows: usize, tokens: f64, ms: f64) {
        let Some((one, _)) = self.plain_ms(plain, lanes) else { return };
        if self.loaded.get(&rows).is_none_or(|&n| n < Self::LOADS) || ms <= 0. {
            return;
        }
        let way = &mut self.pays[usize::from(lanes > 1)];
        way.rounds = (way.rounds + 1).min(Self::WINDOW);
        let part = 1. / f64::from(way.rounds);
        let off = tokens * one / ms - way.gain;
        way.gain += part * off;
        way.spread = (1. - part) * (way.spread + part * off * off);
        way.ms += part * (ms - way.ms);
    }

    /// The step to take of `options`, by its rows a lane, and the rows in use of each of `lanes`. A
    /// step not timed yet, or not for long, is taken to be timed.
    // TODO(rusty-bends-overhaul): the result is one of the options (`None` only if there is none), and
    // each lane has between the rows it needs and the most it may have, no more than the step has.
    pub fn choose(&self, options: &[usize], lanes: &[LaneShare]) -> Option<(usize, Vec<usize>)> {
        let least = |rows: usize| -> Vec<usize> { lanes.iter().map(|l| l.least.min(l.most(rows)).max(1)).collect() };
        let most = |rows: usize| -> Vec<usize> { lanes.iter().map(|l| l.most(rows).max(1)).collect() };
        if let Some(&rows) = options.iter().find(|&&rows| self.mean(rows).0 < WidthPolicy::MIN_TIMED as f64) {
            return Some((rows, most(rows)));
        }
        let row_ms = match self.row_ms {
            Some(ms) => ms,
            // what a row costs shows in a step that has fewer, if these lanes can have that many fewer
            None => {
                let rows = *options.iter().max()?;
                let few = least(rows);
                let timed = self.cost.measured.get(&Self::key(rows, few.iter().sum())).map_or(0, |m| m.1);
                if timed < WidthPolicy::MIN_TIMED {
                    return Some((rows, few));
                }
                0.
            }
        };
        let expected = |used: &[usize]| -> f64 { lanes.iter().zip(used).map(|(l, &n)| l.tokens.get(n - 1).copied().unwrap_or(1.)).sum() };
        let of = |&rows: &usize| {
            let (_, mean_used, mean_ms) = self.mean(rows);
            let mut used = least(rows);
            let mut ms = (mean_ms + row_ms * (used.iter().sum::<usize>() as f64 - mean_used)).max(1e-3);
            let mut tokens = expected(&used);
            // the row that promises most goes first, as long as it gives more than the step does
            loop {
                let gain = |i: usize| (used[i] < lanes[i].most(rows)).then(|| lanes[i].tokens[used[i]] - lanes[i].tokens[used[i] - 1]);
                let next = (0..lanes.len()).filter_map(|i| Some((i, gain(i)?))).max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)));
                let Some((i, gain)) = next.filter(|&(_, gain)| gain > 0. && gain * ms > row_ms * tokens) else { break };
                used[i] += 1;
                tokens += gain;
                ms += row_ms;
            }
            (rows, used, tokens / ms)
        };
        options.iter().map(of).max_by(|a, b| a.2.total_cmp(&b.2)).map(|(rows, used, _)| (rows, used))
    }

    /// A round of steps of `rows` rows a lane, `used` of all of them in use, its drafts among it, took
    /// `ms`.
    pub fn observe(&mut self, rows: usize, used: usize, ms: f64) {
        self.clock += ms;
        let loads = self.loaded.entry(rows).or_default();
        if *loads < Self::LOADS {
            *loads += 1;
            return;
        }
        self.cost.observe(&Self::key(rows, used), ms);
        self.taken.insert((rows, used));
        // the slope all steps have in common, each around its own mean
        let widths: BTreeSet<usize> = self.taken.iter().map(|t| t.0).collect();
        let (mut both, mut spread) = (0., 0.);
        for rows in widths {
            let (_, mean_used, mean_ms) = self.mean(rows);
            for (used, ms, w) in self.times(rows) {
                both += w * (used - mean_used) * (ms - mean_ms);
                spread += w * (used - mean_used) * (used - mean_used);
            }
        }
        if spread >= Self::SPREAD {
            self.row_ms = Some((both / spread).max(0.));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanes_that_share_a_step_take_the_rows_that_pay_for_all_of_them() {
        let lane = |least, tokens: &[f64]| LaneShare { least, tokens: tokens.to_vec() };
        let (code, prose) = (lane(1, &[1., 1.95, 2.85, 3.7]), lane(1, &[1., 1.4, 1.45, 1.46]));
        // a step of 2 or 4 rows a lane: a base, and what each row in use adds
        let ms = |rows: usize, used: usize| [0., 0., 12., 0., 15.][rows] + 0.8 * used as f64;
        let mut w = SharedWidth::default();
        assert_eq!(w.choose(&[], &[code.clone()]), None);
        // each step is timed first, whatever it promises: with every row it may have in use, and one
        // with as few as it can
        let lanes = [code.clone(), code.clone(), prose.clone(), prose.clone()];
        for (rows, used, times) in [(2, vec![2; 4], 5), (4, vec![4; 4], 5), (4, vec![1; 4], 1)] {
            for i in 0..times {
                assert_eq!(w.choose(&[2, 4], &lanes), Some((rows, used.clone())));
                // (the first two load the step, whatever they take)
                let load = if used[0] > 1 && i < SharedWidth::LOADS { 90. } else { 0. };
                w.observe(rows, used.iter().sum(), load + ms(rows, used.iter().sum()));
            }
        }
        assert!((w.row_ms.unwrap() - 0.8).abs() < 1e-9, "{:?}", w.row_ms);
        // the drafts of the code are worth their rows, those of the prose all but the first are not
        assert_eq!(w.choose(&[2, 4], &lanes), Some((4, vec![4, 4, 2, 2])));
        assert_eq!(w.choose(&[2, 4], &[prose.clone(), prose.clone()]), Some((2, vec![2, 2])));
        // a lane keeps the rows it needs, and one without drafts has a row
        let fixed = lane(4, &[1., 1., 1., 1.]);
        assert_eq!(w.choose(&[4], &[fixed, prose.clone(), lane(1, &[1.])]), Some((4, vec![4, 2, 1])));
        // rows that give nothing are never used, though they cost nothing
        w.row_ms = Some(0.);
        assert_eq!(w.choose(&[4], &[lane(1, &[1., 1.9, 1.9, 1.9])]), Some((4, vec![2])));
        // lanes that cannot tell what a row costs are not kept waiting for it: one lane of two rows at
        // most, and lanes whose rows in use never come out the same twice
        let mut few = SharedWidth::default();
        let short = [lane(1, &[1., 1.9])];
        let taken: Vec<usize> = (0..20).map(|_| few.choose(&[2], &short).map(|(rows, used)| (few.observe(rows, used[0], 13.), used[0]).1).unwrap()).collect();
        assert_eq!(taken.iter().filter(|&&used| used == 1).count(), 3, "{taken:?}");
        let mut mixed = SharedWidth::default();
        for used in [13, 16, 15, 14, 16, 4] {
            mixed.observe(4, used, ms(4, used));
        }
        assert!((mixed.row_ms.unwrap() - 0.8).abs() < 1e-9);
        // a step not taken for long is timed again
        for _ in 0..=TreeCost::STALE {
            w.observe(2, 8, ms(2, 8));
        }
        assert_eq!(w.choose(&[2, 4], &lanes), Some((4, vec![4; 4])));
    }

    /// Drafts stop where they give less than steps of one row, and come back where they give more.
    #[test]
    fn lanes_draft_while_that_gives_more_tokens_a_millisecond() {
        // a step of one row, and a round of two rows with its drafters, by the lanes that write
        let ms = |rows: usize, lanes: usize| if rows == 2 { 25. + 2. * lanes as f64 } else { 25. + lanes as f64 };
        // tokens a lane of a round: more or less than what makes both ways equal
        let equal = |lanes| ms(2, lanes) / ms(1, lanes);
        let run = |w: &mut SharedWidth, (plain, lanes): (usize, usize), worth: f64, steps: usize| -> (usize, f64) {
            let (mut rounds, mut lost) = (0, 0.);
            let mut before = true;
            for i in 0..steps {
                let drafts = w.drafts(plain, &(0..lanes).collect::<Vec<_>>());
                let (rows, took) = if drafts { (2, ms(2, lanes)) } else { (plain, ms(1, lanes)) };
                if drafts {
                    // (the round behind a step without drafts has none to verify)
                    let tokens = if before { equal(lanes) * worth * [0.8, 1.2][i % 2] } else { 1. };
                    if before {
                        w.drafted((plain, lanes), rows, tokens, took);
                    }
                    lost += took * (1. - tokens / equal(lanes));
                    rounds += 1;
                }
                w.observe(rows, if drafts { 2 * lanes } else { lanes }, took);
                before = drafts;
            }
            (rounds, lost / (steps as f64 * ms(1, lanes)))
        };
        for at in [(1, 32), (1, 8), (1, 1), (SharedWidth::OWN_ROW, 1)] {
            let mut w = SharedWidth::default();
            // code: only the steps that time the plain one
            let timed = SharedWidth::LOADS + WidthPolicy::MIN_TIMED;
            assert_eq!(run(&mut w, at, 1.3, 2000).0, 2000 - timed, "{at:?}");
            // prose: a trial now and then, which costs a fiftieth
            run(&mut w, at, 0.8, 200);
            let (rounds, lost) = run(&mut w, at, 0.8, 20_000);
            assert!((LanePace::TRIAL as usize..2000).contains(&rounds) && lost < 0.025, "{at:?}: {rounds} rounds, {lost}");
            // code again: the next trial finds it
            assert!(w.pays[usize::from(at.1 > 1)].paused.is_some() || run(&mut w, at, 0.8, 60).0 < 60);
            run(&mut w, at, 1.3, 1000);
            assert_eq!(run(&mut w, at, 1.3, 1000).0, 1000, "{at:?}");
        }
        // what is worth the same stays as it is, but for the plain step's time, which is taken again
        // now and then
        let mut w = SharedWidth::default();
        run(&mut w, (1, 8), 1.02, 100);
        let (rounds, _) = run(&mut w, (1, 8), 1.02, 5000);
        assert!((4900..5000).contains(&rounds), "{rounds}");
        // other requests end a pause early, as soon as none of those it was made for writes
        let mut w = SharedWidth::default();
        let all: Vec<usize> = (0..8).collect();
        run(&mut w, (1, 8), 0.5, 100);
        w.clock += 1e9;
        run(&mut w, (1, 8), 0.5, 20);
        w.clock += 1e9;
        run(&mut w, (1, 8), 0.5, 20);
        // (three trials in a row that failed: the longest wait)
        let Some(Pause { since, wait, others, .. }) = w.pays[1].paused.clone() else { panic!("drafts that are worth half go on") };
        assert!((others / wait - SharedWidth::FIRST).abs() < 1e-9);
        w.clock = since + 1.2 * others;
        (0..7).for_each(|lane| w.begins(lane));
        assert!(!w.drafts(1, &all) && w.clone().drafts(1, &all[..7]));
        w.begins(7);
        assert!(w.clone().drafts(1, &all));
        w.clock = since + 0.8 * others;
        assert!(!w.drafts(1, &all));
        // a lane alone and several are weighed apart
        run(&mut w, (1, 8), 0.5, 100);
        run(&mut w, (1, 1), 1.3, 100);
        assert!(w.pays[1].paused.is_some() && w.pays[0].paused.is_none());
    }
}

//! Which of a load's drafters makes the next drafts (`--draft-beside`).
//!
//! A drafter that makes a token a pass and one that makes a block at once are good at different texts: the
//! block pays on code, lists and arithmetic, the single tokens on prose. Every step of the target leaves
//! both what they go on from, so a request may change between them at any step.
//!
//! What a drafter brings depends on the text, and how easy the text is just now shows in the share of the
//! last drafts that were wrong, whichever drafter made them. So the tokens a step of each drafter brings are
//! kept by that share, over the requests of a load: a request starts with what the ones before it taught, and
//! a text that changes finds the right record by itself. The first request starts from a guess, by the
//! widths of the drafters alone. The step times are those of late, by drafter and
//! width ([`DraftWidths`]). The drafter that is not in use gets a step now and then: the more it is expected to
//! lose, the later.
use super::shared::spec::width::DraftWidths;

/// The kinds of text, by the share of wrong drafts: below [`EASY`] is in the first, above [`HARD`] in the last,
/// the others lie between them in equal ratios.
const KINDS: usize = 6;
const EASY: f64 = 0.03;
const HARD: f64 = 0.6;
/// What a request is taken for at its start: this many wrong ones among so many drafts.
const START: (f64, f64) = (0.6, 3.0);
/// How much of the share a step leaves, and of a drafter's record.
const RECENT: f64 = 0.9;
const KEEP: f64 = 0.995;
/// The steps a drafter's record starts with on every kind of text, each with the tokens its widest draft brings
/// where every draft is wrong as often as that kind says. Without them it would have to try each drafter on each
/// kind first, which a short reply does not earn back.
const GUESS: f64 = 10.0;
/// How much more often a draft of a block is wrong: it does not see the drafts before it. (Recorded steps of
/// Gemma 4 12B on hard texts: 2.2 tokens with a block of 7, 2.3 with 4 single drafts.)
const BLIND: f64 = 1.2;
/// The part of a step that a look at the other drafter may lose for each step since the last one, and the least
/// that it is taken to lose.
const SHARE: f64 = 0.005;
const LEAST: f64 = 0.1;

/// A drafter: its widths with their times, and what its steps brought by kind of text, in decaying sums of
/// tokens and steps.
#[derive(Clone, Debug)]
struct Arm {
    policy: DraftWidths,
    brought: [(f64, f64); KINDS],
}

/// A request's choice among the drafters of its load, one or several.
#[derive(Clone, Debug)]
pub(super) struct Handover {
    arms: Vec<Arm>,
    /// Drafts of late, decaying: the wrong ones and all that were looked at.
    wrong: f64,
    seen: f64,
    /// By kind of text and drafter, the steps since that drafter's last one.
    waited: Vec<[u32; KINDS]>,
}

/// The tokens a step brings with `k` drafts, one by one or as a `block`, on texts of the kind `at`: each draft is
/// right as often as in the middle of that kind, and the first wrong one ends the step.
fn guess(at: usize, k: u64, block: bool) -> f64 {
    let wrong = EASY * (HARD / EASY).powf((at as f64 + 0.5) / KINDS as f64) * if block { BLIND } else { 1.0 };
    (0..=k).map(|i| (1.0 - wrong).powf(i as f64)).sum()
}

impl Handover {
    /// For a load whose drafters may draft these widths each, widest first, and draft a whole block at once or not
    /// (at least one drafter, each with at least one width).
    pub(super) fn new(drafters: &[(&[u64], bool)]) -> Self {
        let brought = |w: &[u64], block| std::array::from_fn(|at| (GUESS * guess(at, w.iter().copied().max().unwrap_or(0), block), GUESS));
        let arms = drafters.iter().map(|&(w, block)| Arm { policy: DraftWidths::new(w), brought: brought(w, block) }).collect();
        Self { arms, wrong: START.0, seen: START.1, waited: vec![[0; KINDS]; drafters.len()] }
    }

    /// For a request behind this one with the same drafters and widths. It keeps the records, and the step
    /// times where it runs `near` this one's positions (a step grows with the positions behind it).
    pub(super) fn next(&self, near: bool) -> Self {
        let arm = |a: &Arm| Arm { policy: if near { a.policy.again() } else { a.policy.anew() }, brought: a.brought };
        Self { arms: self.arms.iter().map(arm).collect(), wrong: START.0, seen: START.1, waited: self.waited.clone() }
    }

    /// The kind of the text at hand.
    // TODO(rusty-bends-overhaul): below KINDS for every share of wrong drafts, none and all among them.
    fn kind(&self) -> usize {
        let share = (self.wrong / self.seen).clamp(EASY, HARD);
        let at = (share / EASY).ln() / (HARD / EASY).ln() * KINDS as f64;
        (at as usize).min(KINDS - 1)
    }

    /// The drafter of the next step and the drafts it is to make.
    // TODO(rusty-bends-overhaul): the drafter is one the load has, and the count one of its widths.
    pub(super) fn choose(&self) -> (usize, u64) {
        let (kind, ks) = (self.kind(), self.arms.iter().map(|a| a.policy.choose()).collect::<Vec<_>>());
        if ks.len() == 1 {
            return (0, ks[0]);
        }
        // (tokens a millisecond; none before the width has a time that counts)
        let rate = |i: usize| {
            let (tokens, steps) = self.arms[i].brought[kind];
            self.arms[i].policy.time(ks[i]).map(|ms| tokens / steps / ms)
        };
        let rates: Vec<Option<f64>> = (0..ks.len()).map(rate).collect();
        if let Some(new) = rates.iter().position(Option::is_none) {
            return (new, ks[new]);
        }
        let rate = |i: usize| rates[i].unwrap_or(0.0);
        let best = (0..ks.len()).max_by(|&a, &b| rate(a).total_cmp(&rate(b))).unwrap_or(0);
        let due = |&i: &usize| i != best && f64::from(self.waited[i][kind]) * SHARE >= (1.0 - rate(i) / rate(best)).max(LEAST);
        let next = (0..ks.len()).find(due).unwrap_or(best);
        (next, ks[next])
    }

    /// A step of `drafter` verified `k` drafts, accepted the first `accepted` and took `ms`.
    pub(super) fn observe(&mut self, drafter: usize, k: u64, accepted: usize, ms: f64) {
        let kind = self.kind();
        let Some(arm) = self.arms.get_mut(drafter) else { return };
        arm.policy.observe(k, accepted, Some(ms.max(1e-3)));
        let (tokens, steps) = arm.brought[kind];
        arm.brought[kind] = (tokens * KEEP + (accepted + 1) as f64, steps * KEEP + 1.0);
        for (i, waited) in self.waited.iter_mut().enumerate() {
            waited[kind] = if i == drafter { 0 } else { waited[kind].saturating_add(1) };
        }
        let wrong = f64::from(u8::from((accepted as u64) < k));
        (self.wrong, self.seen) = (self.wrong * RECENT + wrong, self.seen * RECENT + accepted as f64 + wrong);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A drafter: how likely each further draft is right, the milliseconds of a pass and of a verified row.
    #[derive(Clone, Copy)]
    struct Fake {
        right: f64,
        pass: f64,
        row: f64,
    }

    struct Dice(u64);

    impl Dice {
        fn roll(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as f64 / (1u64 << 31) as f64
        }
    }

    /// Milliseconds a token of the requests of a load whose texts are all `texts` (tokens and the drafters'
    /// luck there), by the handover or by drafter `only`.
    fn mean(texts: &[(usize, [f64; 2])], only: Option<usize>) -> f64 {
        let drafters: [(&[u64], bool); 2] = [(&[4], false), (&[15, 7], true)];
        // (as measured: 11.2 ms with 4 drafts of the one, 11.2 with 7 and 11.8 with 15 of the other)
        let base = [Fake { right: 0.0, pass: 0.55, row: 0.15 }, Fake { right: 0.0, pass: 0.0, row: 0.08 }];
        let mut dice = Dice(0x9e37_79b9);
        let mut h = Handover::new(&only.map_or(drafters.to_vec(), |i| vec![drafters[i]]));
        let (mut ms, mut all) = (0.0, 0);
        for (at, &(n, luck)) in (0..200).flat_map(|_| texts.iter().enumerate()) {
            if at == 0 {
                h = h.next(true);
            }
            let mut made = 0;
            while made < n {
                let (arm, k) = h.choose();
                let i = only.unwrap_or(arm);
                let f = Fake { right: luck[i], ..base[i] };
                let took = 8.3 + f.row * k as f64 + if i == 0 { f.pass * k as f64 } else { 2.2 };
                let accepted = (0..k).take_while(|_| dice.roll() < f.right).count();
                h.observe(arm, k, accepted, took);
                ms += took;
                made += accepted + 1;
            }
            all += made;
        }
        ms / all as f64
    }

    #[test]
    fn a_text_that_suits_one_drafter_is_nearly_as_fast_as_with_it_alone() {
        for luck in [[0.55, 0.35], [0.9, 0.93], [0.6, 0.6], [0.8, 0.95], [0.3, 0.2]] {
            let text = [(600, luck)];
            let (both, own, block) = (mean(&text, None), mean(&text, Some(0)), mean(&text, Some(1)));
            assert!(both <= own.min(block) * 1.06, "{luck:?}: {both:.3} ms with both, {own:.3} and {block:.3} alone");
        }
    }

    #[test]
    fn the_first_text_of_a_load_finds_its_drafter_soon() {
        // (prose, where the single drafts are the better ones, and code, where the block is)
        for (luck, best) in [([0.52, 0.42], 0), ([0.88, 0.95], 1)] {
            let (mut better, mut all) = (0, 0);
            for seed in 0..200 {
                let mut dice = Dice(seed * 7919 + 1);
                let mut h = Handover::new(&[(&[4], false), (&[15, 7], true)]);
                for _ in 0..80 {
                    let (i, k) = h.choose();
                    let accepted = (0..k).take_while(|_| dice.roll() < luck[i]).count();
                    h.observe(i, k, accepted, if k == 15 { 11.8 } else { 11.17 });
                    (better, all) = (better + usize::from(i == best), all + 1);
                }
            }
            assert!(better * 10 > all * 7, "{luck:?}: {better} of {all} steps with the better one");
        }
    }

    #[test]
    fn a_text_that_changes_is_faster_than_with_either_alone() {
        let (prose, code) = ([0.55, 0.3], [0.88, 0.95]);
        for (text, most) in [(vec![(300, prose), (500, code), (300, prose), (500, code)], 0.87), (vec![(150, prose), (250, code)], 0.95)] {
            let (both, own, block) = (mean(&text, None), mean(&text, Some(0)), mean(&text, Some(1)));
            assert!(both < own.min(block) * most, "{both:.3} ms with both, {own:.3} and {block:.3} alone");
        }
    }

    #[test]
    fn a_choice_is_always_a_width_of_the_drafter_it_names() {
        let widths: [&[u64]; 2] = [&[4], &[15, 7]];
        let mut h = Handover::new(&[(widths[0], false), (widths[1], true)]);
        let mut dice = Dice(7);
        for _ in 0..500 {
            let (i, k) = h.choose();
            assert!(widths[i].contains(&k));
            h.observe(i, k, (dice.roll() * (k + 1) as f64) as usize, 9.0 + dice.roll());
        }
    }

    /// The drafters of `steps` steps of a request, where the first one gets 1 draft right a step, the other 6.
    fn taken(h: &mut Handover, steps: usize) -> Vec<usize> {
        let step = |_| {
            let (i, k) = h.choose();
            h.observe(i, k, if i == 0 { 1 } else { 6 }, 10.0);
            i
        };
        (0..steps).map(step).collect()
    }

    #[test]
    fn a_request_starts_with_what_the_ones_before_it_taught() {
        let mut h = Handover::new(&[(&[4], false), (&[7], true)]);
        let poor = |taken: Vec<usize>| taken.iter().filter(|&&i| i == 0).count();
        let first = poor(taken(&mut h, 60));
        let later: Vec<usize> = (0..5).map(|_| { h = h.next(true); poor(taken(&mut h, 60)) }).collect();
        // (the first one looks at each drafter until its steps have a time)
        assert!(first <= 3 && later.iter().all(|&n| n <= 1), "{first} {later:?}");
        // elsewhere the steps are timed again first
        assert!(h.next(false).arms.iter().all(|a| a.policy.time(a.policy.choose()).is_none()));
        // one drafter stays
        let mut one = Handover::new(&[(&[7], true)]);
        (0..99).for_each(|i| one.observe(0, 7, i % 8, 10.0));
        assert_eq!(one.choose(), (0, 7));
    }

    #[test]
    fn a_guess_counts_the_token_of_the_target_and_falls_with_harder_texts() {
        for (k, block) in [(0, false), (4, false), (4, true), (7, true), (15, true)] {
            let all: Vec<f64> = (0..KINDS).map(|at| guess(at, k, block)).collect();
            assert!(all.iter().all(|&n| (1.0..=(k + 1) as f64).contains(&n)), "{all:?}");
            assert!(k == 0 || all.windows(2).all(|w| w[0] > w[1]), "{all:?}");
        }
    }

    #[test]
    fn every_share_of_wrong_drafts_is_a_kind_of_text() {
        let mut h = Handover::new(&[(&[4], false), (&[7], true)]);
        let mut kinds = [false; KINDS];
        for right in [vec![0], vec![1], vec![2], vec![4, 3], vec![4, 4, 4, 3], vec![4]] {
            (0..400).for_each(|i| h.observe(0, 4, right[i % right.len()], 10.0));
            kinds[h.kind()] = true;
        }
        assert!(h.kind() == 0 && kinds.iter().filter(|x| **x).count() >= 4, "{kinds:?}");
        (0..400).for_each(|_| h.observe(1, 7, 0, 10.0));
        assert_eq!(h.kind(), KINDS - 1);
    }
}

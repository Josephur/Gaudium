//! How many drafts the next step verifies: the measured cost of each width against what it has been accepting.

use crate::tree::TreeCost;
use crate::tree::TreeShape;
use crate::tree::TreeStats;
use crate::tree::make_shape;

/// Verify-width policy of a chain drafter: the candidate widths as chain shapes of the shared
/// tree policy (`crate::tree`: per-position conditional acceptance with a pooled tail for depths
/// not tested yet, expected tokens per millisecond).
///
/// The cost side is a card measurement: every width is launched [`WidthPolicy::MIN_TIMED`] times
/// first (widest first), after which its own measured launch time is used. The measured times
/// outlive a request ([`WidthPolicy::with_cost`] / [`WidthPolicy::into_cost`]): a loaded engine
/// times its widths in its first request and periodically revisits unused widths. Later requests choose from their first
/// launch on (a width costs the same whatever the prompt; what a request has to learn is its
/// own acceptance).
#[derive(Debug, Clone)]
pub struct WidthPolicy {
    shapes: Vec<TreeShape>,
    keys: Vec<String>,
    pub(in crate::engine) stats: TreeStats,
    cost: TreeCost,
    /// Steps since draft position `j` was last tested (a step tests positions up to its first
    /// miss, at most its width). An estimate older than [`WidthPolicy::MAX_AGE`] steps is not
    /// trusted: the position falls back to the pooled rate, so a deep position that failed a few
    /// times long ago cannot keep the wide step from being tried again.
    pub(in crate::engine) age: Vec<usize>,
}

impl WidthPolicy {
    /// Launches of a width before its measured time replaces "try it".
    pub const MIN_TIMED: usize = 3;
    /// Steps after which an untested position's own acceptance estimate expires.
    pub const MAX_AGE: usize = 48;

    pub fn new(ks: &[u64]) -> Self {
        let mut ks = ks.to_vec();
        ks.sort_unstable_by(|a, b| b.cmp(a));
        let kmax = ks.first().copied().unwrap_or(1) as usize;
        Self {
            keys: ks.iter().map(|k| format!("chain{k}")).collect(),
            shapes: ks
                .iter()
                .map(|&k| make_shape(k as usize, &[], &format!("chain{k}")))
                .collect(),
            stats: TreeStats::new(kmax, 1),
            cost: TreeCost::default(),
            age: vec![0; kmax + 2],
        }
    }

    /// The policy over `ks` with launch times measured earlier (by a previous request).
    pub fn with_cost(ks: &[u64], cost: TreeCost) -> Self {
        let mut p = Self::new(ks);
        p.cost = cost;
        p
    }

    /// The widths it chooses between, widest first.
    pub fn widths(&self) -> impl Iterator<Item = u64> + '_ {
        self.shapes.iter().map(|s| s.spine() as u64)
    }

    /// The launch times measured so far, for the next request's policy.
    pub fn into_cost(self) -> TreeCost {
        self.cost
    }

    fn timed(&self, i: usize) -> usize {
        self.cost.measured.get(&self.keys[i]).map_or(0, |m| m.1)
    }

    /// The `K` to verify next among the widths whose `K + 1` rows fit in `room`; 0 if none fits.
    pub fn choose(&self, room: u64) -> u64 {
        self.choose_with_pending(room, &[])
    }

    /// [`Self::choose`] with the widths of the launches still in flight (`pending`), which count
    /// as timed already: with enqueue-ahead a width would otherwise be launched once more per
    /// launch in flight than its timing needs.
    pub fn choose_with_pending(&self, room: u64, pending: &[u64]) -> u64 {
        self.choose_from(&self.stats, &self.age, room, pending, &|_| true, false)
    }

    /// The launch times with a straight line through the two widest timed widths standing in
    /// for the widths not timed yet (a step's time grows with its rows): what `lazy` choices
    /// compare instead of launching a wide step only to time it.
    pub(in crate::engine) fn cost_extrapolated(&self) -> TreeCost {
        let mut cost = self.cost.clone();
        let mut timed: Vec<(f64, f64)> = (0..self.shapes.len())
            .filter(|&i| self.timed(i) >= Self::MIN_TIMED)
            .map(|i| (self.shapes[i].n_nodes() as f64, self.cost.measured[&self.keys[i]].0))
            .collect();
        timed.sort_by(|a, b| a.0.total_cmp(&b.0));
        if let [.., a, b] = timed[..] {
            let per_row = ((b.1 - a.1) / (b.0 - a.0)).max(0.0);
            for i in 0..self.shapes.len() {
                if self.timed(i) < Self::MIN_TIMED {
                    let ms = b.1 + (self.shapes[i].n_nodes() as f64 - b.0) * per_row;
                    cost.measured
                        .insert(self.keys[i].clone(), (ms.max(a.1.min(b.1)), Self::MIN_TIMED));
                }
            }
        }
        cost
    }

    /// [`Self::choose_with_pending`] on another acceptance record (`stats`, `age`: a signal
    /// class's, [`SignalPolicy`]) and with the widths limited to those `ok` allows; the launch
    /// times are this policy's. `lazy`: only the two narrowest widths are launched to be timed;
    /// a wider one is compared at the time the line through the timed ones gives it
    /// ([`Self::cost_extrapolated`]) until its own launches have timed it. Where a row is
    /// expensive (a long context) a wide step launched only for its timing costs more than it
    /// tells.
    pub(in crate::engine) fn choose_from(
        &self,
        stats: &TreeStats,
        age: &[usize],
        room: u64,
        pending: &[u64],
        ok: &dyn Fn(u64) -> bool,
        lazy: bool,
    ) -> u64 {
        let fits: Vec<usize> = (0..self.shapes.len())
            .filter(|&i| {
                self.shapes[i].n_nodes() as u64 <= room && ok(self.shapes[i].spine() as u64)
            })
            .collect();
        let in_flight = |i: usize| {
            let k = self.shapes[i].spine() as u64;
            pending.iter().filter(|&&p| p == k).count()
        };
        // (the shapes are listed widest first)
        let to_time = if lazy {
            &fits[fits.len().saturating_sub(2)..]
        } else {
            &fits[..]
        };
        if let Some(&i) = to_time
            .iter()
            .find(|&&i| self.timed(i) + in_flight(i) < Self::MIN_TIMED)
        {
            return self.shapes[i].spine() as u64;
        }
        // a width not launched for long is timed once more: the context it was timed at is gone
        if let Some(&i) = to_time
            .iter()
            .find(|&&i| self.cost.width_due(&self.keys[i]) && in_flight(i) == 0)
        {
            return self.shapes[i].spine() as u64;
        }
        let extrapolated;
        let cost = if lazy {
            extrapolated = self.cost_extrapolated();
            &extrapolated
        } else {
            &self.cost
        };
        let mut best = 0;
        let mut rate = -1.0;
        for i in fits {
            let shape = &self.shapes[i];
            let k = shape.spine();
            let ms = cost.estimate_ms(shape, k, &self.keys[i]);
            let gain = Self::expected(stats, age, k) / ms;
            if gain > rate + 1e-12 {
                best = k as u64;
                rate = gain;
            }
        }
        best
    }

    // The target always gives one token. Each further token requires every draft up to it.
    // Expired positions use the pooled rate without cloning a whole tree for each step.
    fn expected(stats: &TreeStats, age: &[usize], k: usize) -> f64 {
        let (mut tokens, mut reach) = (1., 1.);
        for j in 1..=k {
            let j = j.min(stats.dmax + 1);
            reach *= if j > 1 && age.get(j).is_some_and(|&a| a > Self::MAX_AGE) {
                stats.pool_c
            } else {
                stats.ce(j)
            };
            tokens += reach;
        }
        tokens
    }

    /// [lanes] Expected tokens of a step that verifies `k` drafts (its accepted drafts and the
    /// bonus token), by the acceptance seen so far; estimates of positions untested for longer
    /// than [`WidthPolicy::MAX_AGE`] steps count as untested, as in [`Self::choose`]. 0 for a
    /// width this policy does not have.
    pub fn expected_tokens(&self, k: u64) -> f64 {
        let Some(i) = self.shapes.iter().position(|s| s.spine() as u64 == k) else {
            return 0.0;
        };
        Self::expected(&self.stats, &self.age, self.shapes[i].spine())
    }

    /// Records acceptance for `k` drafts without touching the latency model (used when a
    /// multi-lane launch time cannot be attributed to a single lane's width).
    pub fn observe_acceptance(&mut self, k: u64, accepted: usize) {
        self.step(k, accepted, None);
    }

    /// A step verified `k` drafts, the first `accepted` were right, and it took `ms`.
    pub fn observe(&mut self, k: u64, accepted: usize, ms: f64) {
        self.step(k, accepted, Some(ms));
    }

    fn step(&mut self, k: u64, accepted: usize, ms: Option<f64>) {
        if let Some(i) = self.shapes.iter().position(|s| s.spine() as u64 == k) {
            if let Some(ms) = ms {
                self.cost.observe_width(&self.keys[i], ms);
            }
            Self::record(&self.shapes[i], &mut self.stats, &mut self.age, accepted);
        }
    }

    fn record(shape: &TreeShape, stats: &mut TreeStats, age: &mut [usize], accepted: usize) {
        stats.observe(shape, accepted, accepted);
        let tested = shape.spine().min(accepted + 1);
        for (j, age) in age.iter_mut().enumerate().skip(1) {
            *age = if j <= tested { 0 } else { *age + 1 };
        }
    }

    /// The acceptance side of [`Self::observe`] on another record (a signal class's).
    pub(in crate::engine) fn observe_into(&self, stats: &mut TreeStats, age: &mut [usize], k: u64, accepted: usize) {
        if let Some(i) = self.shapes.iter().position(|s| s.spine() as u64 == k) {
            Self::record(&self.shapes[i], stats, age, accepted);
        }
    }
}

/// A chain with no pending launches or room filter. The caller can shorten the
/// chosen width at a context boundary or report acceptance without a solo time.
#[derive(Clone, Debug)]
pub struct DraftWidths(WidthPolicy);

impl DraftWidths {
    pub const MIN_TIMED: usize = WidthPolicy::MIN_TIMED;

    pub fn new(ks: &[u64]) -> Self {
        Self(WidthPolicy::new(ks))
    }

    /// A nearby request keeps timings but learns its own acceptance.
    pub fn again(&self) -> Self {
        let mut next = self.anew();
        next.0.cost = self.0.cost.clone();
        next
    }

    pub fn anew(&self) -> Self {
        Self::new(&self.0.widths().collect::<Vec<_>>())
    }

    pub fn time(&self, k: u64) -> Option<f64> {
        let i = self.0.widths().position(|w| w == k)?;
        self.0.cost.measured.get(&self.0.keys[i]).filter(|m| m.1 >= Self::MIN_TIMED).map(|m| m.0)
    }

    #[cfg(test)]
    pub(crate) fn timed(&self, i: usize) -> usize {
        self.0.timed(i)
    }

    pub fn widest(&self) -> u64 {
        self.0.shapes[0].spine() as u64
    }

    pub fn choose(&self) -> u64 {
        if self.0.shapes.len() == 1 { self.widest() } else { self.0.choose(u64::MAX) }
    }

    pub fn observe(&mut self, k: u64, accepted: usize, ms: Option<f64>) {
        if k == 0 {
            return;
        }
        if !self.0.widths().any(|w| w == k) {
            // A clipped step still tests this prefix. Never charge its time to another width.
            let n = k.min(self.widest()) as usize;
            WidthPolicy::record(&make_shape(n, &[], "chain"), &mut self.0.stats, &mut self.0.age, accepted.min(n));
        } else {
            self.0.step(k, accepted, ms);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_single_bad_time_cannot_pick_the_width() {
        for noise in [0.01, 45.0] {
            for bad in 0..6 {
                let mut p = DraftWidths::new(&[6, 3]);
                for i in 0..6 {
                    let k = p.choose();
                    let ms = if k == 6 { 4.58 } else { 3.77 };
                    p.observe(k, 0, Some(if i == bad { noise } else { ms }));
                }
                assert_eq!((p.time(3), p.time(6)), (Some(3.77), Some(4.58)));
                // A separate, isolated spike after calibration.
                p.observe(3, 0, Some(3.77));
                p.observe(3, 0, Some(3.77));
                p.observe(3, 0, Some(noise));
                assert_eq!(p.time(3), Some(3.77));
                for ms in [0., -1., f64::NAN, f64::INFINITY] {
                    p.observe(6, 0, Some(ms));
                }
                assert_eq!(p.time(6), Some(4.58));
            }
        }
    }

    #[test]
    fn measured_tokens_per_millisecond_recover_after_a_slow_start() {
        // 400-token prose: 159 accepted in 240 launches at 3.77 ms, or
        // 162 in 237 at 4.58 ms. Spread the recorded totals across launches.
        for reverse in [false, true] {
            let mut p = DraftWidths::new(&[6, 3]);
            for _ in 0..3 {
                for k in if reverse { [3, 6] } else { [6, 3] } {
                    p.observe(k, 0, Some(if k == 3 { 9.0 } else { 4.58 }));
                }
            }
            let mut p = p.again();
            let mut steps = [0; 2];
            let mut narrow = 0;
            for i in 0..240 {
                let k = p.choose();
                let (n, accepted, ms) = if k == 3 { (240, 159, 3.77) } else { (237, 162, 4.58) };
                let j = &mut steps[usize::from(k == 3)];
                let a = (*j + 1) * accepted / n - *j * accepted / n;
                *j += 1;
                p.observe(k, a, Some(if i % 31 == 0 { 27.0 } else { ms }));
                narrow += usize::from(i >= 108 && k == 3);
            }
            assert!(narrow >= 128, "{narrow} of the last 132 steps were narrow");
            // An easy continuation justifies the wider launch again.
            for _ in 0..80 {
                let k = p.choose();
                p.observe(k, k as usize, Some(if k == 3 { 3.77 } else { 4.58 }));
            }
            assert_eq!(p.choose(), 6);
        }
    }

    #[test]
    fn width_policy_tries_every_width_then_follows_acceptance() {
        let mut p = DraftWidths::new(&[6, 2]);
        assert_eq!(p.choose(), 6);
        for _ in 0..DraftWidths::MIN_TIMED {
            p.observe(6, 0, Some(40.0));
        }
        assert_eq!(p.choose(), 2);
        // an off-width step informs the acceptance only
        p.observe(2, 0, None);
        assert_eq!(p.choose(), 2);
        for _ in 0..DraftWidths::MIN_TIMED {
            p.observe(2, 0, Some(32.0));
        }
        // nothing is accepted: the cheaper step wins
        for _ in 0..40 {
            p.observe(
                p.choose(),
                0,
                Some(if p.choose() == 6 { 40.0 } else { 32.0 }),
            );
        }
        assert_eq!(p.choose(), 2);
        // every draft accepted at either width: six drafts at 40 ms beat two at 32 ms
        let mut p = DraftWidths::new(&[6, 2]);
        for _ in 0..60 {
            p.observe(6, 6, Some(40.0));
            p.observe(2, 2, Some(32.0));
        }
        assert_eq!(p.choose(), 6);
        // the next request knows the times, not the text
        assert_eq!(p.again().choose(), 6);
        p.observe(6, 0, None);
        assert_eq!((p.again().timed(1), p.anew().timed(1)), (60, 0));
        // one width: no policy
        assert_eq!(DraftWidths::new(&[4]).choose(), 4);
    }
}

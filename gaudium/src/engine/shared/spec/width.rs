//! How many drafts the next step verifies: the measured cost of each width against what it has been accepting.

use crate::tree::TreeCost;
use crate::tree::TreeShape;
use crate::tree::TreeStats;
use crate::tree::choose_shape;
use crate::tree::make_shape;

/// Verify-width policy of a chain drafter: the candidate widths as chain shapes of the shared
/// tree policy (`crate::tree`: per-position conditional acceptance with a pooled tail for depths
/// not tested yet, expected tokens per millisecond).
///
/// The cost side is a card measurement: every width is launched [`WidthPolicy::MIN_TIMED`] times
/// first (widest first), after which its own measured launch time is used. The measured times
/// outlive a request ([`WidthPolicy::with_cost`] / [`WidthPolicy::into_cost`]): a loaded engine
/// times its widths once, in its first request, and later requests choose from their first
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
            .find(|&&i| self.cost.stale(&self.keys[i]) && in_flight(i) == 0)
        {
            return self.shapes[i].spine() as u64;
        }
        let cands: Vec<TreeShape> = fits.iter().map(|&i| self.shapes[i].clone()).collect();
        let keys: Vec<&str> = fits.iter().map(|&i| self.keys[i].as_str()).collect();
        // expired per-position estimates count as untested (the pooled rate stands in)
        let mut stats = stats.clone();
        for (j, &age) in age.iter().enumerate().skip(2) {
            if age > Self::MAX_AGE && j < stats.cn.len() {
                stats.cn[j] = 0;
            }
        }
        let extrapolated;
        let cost = if lazy {
            extrapolated = self.cost_extrapolated();
            &extrapolated
        } else {
            &self.cost
        };
        choose_shape(&stats, &cands, cost, None, &keys).map_or(0, |c| cands[c].spine() as u64)
    }

    /// [lanes] Expected tokens of a step that verifies `k` drafts (its accepted drafts and the
    /// bonus token), by the acceptance seen so far; estimates of positions untested for longer
    /// than [`WidthPolicy::MAX_AGE`] steps count as untested, as in [`Self::choose`]. 0 for a
    /// width this policy does not have.
    pub fn expected_tokens(&self, k: u64) -> f64 {
        let Some(i) = self.shapes.iter().position(|s| s.spine() as u64 == k) else {
            return 0.0;
        };
        let mut stats = self.stats.clone();
        for (j, &age) in self.age.iter().enumerate().skip(2) {
            if age > Self::MAX_AGE && j < stats.cn.len() {
                stats.cn[j] = 0;
            }
        }
        stats.expected_tokens(&self.shapes[i])
    }

    /// Records acceptance for `k` drafts without touching the latency model (used when a
    /// multi-lane launch time cannot be attributed to a single lane's width).
    pub fn observe_acceptance(&mut self, k: u64, accepted: usize) {
        if let Some(i) = self.shapes.iter().position(|s| s.spine() as u64 == k) {
            self.stats.observe(&self.shapes[i], accepted, accepted);
            let tested = (k as usize).min(accepted + 1);
            for (j, age) in self.age.iter_mut().enumerate().skip(1) {
                *age = if j <= tested { 0 } else { *age + 1 };
            }
        }
    }

    /// A step verified `k` drafts, the first `accepted` of them were right, and it took `ms`.
    pub fn observe(&mut self, k: u64, accepted: usize, ms: f64) {
        if let Some(i) = self.shapes.iter().position(|s| s.spine() as u64 == k) {
            self.stats.observe(&self.shapes[i], accepted, accepted);
            self.cost.observe(&self.keys[i], ms);
            let tested = (k as usize).min(accepted + 1);
            for (j, age) in self.age.iter_mut().enumerate().skip(1) {
                *age = if j <= tested { 0 } else { *age + 1 };
            }
        }
    }

    /// The acceptance side of [`Self::observe`] on another record (a signal class's).
    pub(in crate::engine) fn observe_into(&self, stats: &mut TreeStats, age: &mut [usize], k: u64, accepted: usize) {
        if let Some(i) = self.shapes.iter().position(|s| s.spine() as u64 == k) {
            stats.observe(&self.shapes[i], accepted, accepted);
            let tested = (k as usize).min(accepted + 1);
            for (j, age) in age.iter_mut().enumerate().skip(1) {
                *age = if j <= tested { 0 } else { *age + 1 };
            }
        }
    }
}

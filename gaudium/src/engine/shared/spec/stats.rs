//! What speculation did over a request: steps, drafts offered and drafts accepted.

use std::collections::BTreeMap;

/// Per-request speculative decode statistics.
#[derive(Debug, Clone, Default)]
pub struct SpecStats {
    pub launches: u64,
    pub emitted: u64,
    /// `hist[a]` = launches that accepted exactly `a` drafts.
    pub accept_hist: Vec<u64>,
    /// `verified[i]` = launches whose verify covered draft position `i`.
    pub verified: Vec<u64>,
    pub widths: BTreeMap<u64, u64>,
    /// Host wall time split over the request: `[launch enqueue, wait for the step, read back]` ms.
    pub host_ms: [f64; 3],
    /// Time spent after the last token waiting for a step that was enqueued ahead of the stop.
    pub drain_ms: f64,
}

impl SpecStats {
    /// The statistics of a request that verifies `kmax` drafts a launch at most.
    pub fn of_width(kmax: usize) -> Self {
        Self { accept_hist: vec![0; kmax + 1], verified: vec![0; kmax], ..Self::default() }
    }

    /// One launch verified `k` drafts and accepted the first `accepted`.
    // TODO(rusty-bends-overhaul): accepted <= k <= the request's width.
    pub fn verified_launch(&mut self, k: usize, accepted: usize) {
        self.launches += 1;
        self.accept_hist[accepted] += 1;
        self.verified.iter_mut().take(k).for_each(|v| *v += 1);
        *self.widths.entry(k as u64).or_insert(0) += 1;
    }

    /// Drafts made and drafts accepted.
    pub fn drafts(&self) -> (u64, u64) {
        let made = self.widths.iter().map(|(k, n)| k * n).sum();
        (made, self.accept_hist.iter().zip(0u64..).map(|(n, a)| n * a).sum())
    }

    /// `P(draft i accepted | draft i verified)` per draft position.
    pub fn accept_per_pos(&self) -> Vec<f64> {
        let mut out = Vec::new();
        for (i, &n) in self.verified.iter().enumerate() {
            if n == 0 {
                break;
            }
            let hits: u64 = self.accept_hist.iter().skip(i + 1).sum();
            out.push(hits as f64 / n as f64);
        }
        out
    }
}

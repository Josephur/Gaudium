//! What the steps of a load take, and how many drafts a step checks by that.

use std::collections::BTreeMap;

use crate::tree::TreeCost;
use crate::engine::shared::spec::WidthPolicy;

/// What the steps of a load took, by their shape: `n` lanes, the context chunks and the rows of each;
/// and how many there were, with their milliseconds.
#[derive(Default)]
pub(super) struct Pace(TreeCost, BTreeMap<String, (u64, f64)>);

/// Milliseconds a shape takes before it was timed: those of one lane by its rows, and of the attention
/// of each row of every lane more (FP8 experts, short contexts).
const ONE_LANE_MS: [f64; 5] = [9.4, 13.6, 16.6, 22.3, 32.0];
const LANE_ROW_MS: f64 = 1.2;
const CHUNK_MS: f64 = 0.35;
/// Milliseconds the programs of a step take to prepare: of one lane, and of several by their rows.
const PREPARE_MS: f64 = 330.0;
const PREPARE_SHARED_MS: [f64; 5] = [400.0, 600.0, 700.0, 900.0, 1600.0];
/// The most steps a preparation counts on.
const STEPS: f64 = 64.0;

impl Pace {
    fn key(n: usize, nch: u64, rows: u64) -> String {
        format!("{n} lanes, {nch} chunks, {rows} rows")
    }

    pub(super) fn took(&mut self, n: usize, nch: u64, rows: u64, ms: f64) {
        let key = Self::key(n, nch, rows);
        self.0.observe(&key, ms);
        let of = self.1.entry(key).or_default();
        *of = (of.0 + 1, of.1 + ms);
    }

    /// Milliseconds of a step of `rows` rows of each of `n` lanes, where `steps` more like it follow.
    pub(super) fn ms(&self, n: usize, rows: u64, (ready, nch): (bool, u64), steps: f64) -> f64 {
        let all = (n as u64 * rows).max(1);
        let guess = || ONE_LANE_MS[(all.next_power_of_two().ilog2() as usize).min(ONE_LANE_MS.len() - 1)] + LANE_ROW_MS * ((n - 1) as u64 * rows) as f64 + CHUNK_MS * nch.saturating_sub(1) as f64;
        let timed = self.0.measured.get(&Self::key(n, nch, rows)).map(|t| t.0);
        let prepare = || if n == 1 { PREPARE_MS } else { PREPARE_SHARED_MS[(all.next_power_of_two().ilog2() as usize).min(PREPARE_SHARED_MS.len() - 1)] };
        timed.unwrap_or_else(guess) + if ready { 0.0 } else { prepare() / steps.clamp(1.0, STEPS) }
    }

    /// The drafts of a step that one lane takes alone: of the counts its request may have (`seen`, with
    /// what it kept of them) the one that makes the most tokens a millisecond, with what its programs
    /// still take to prepare (`ready`: whether they are, and the context chunks they read). At most
    /// `room`; `left` tokens are.
    // TODO(rusty-bends-overhaul): the count is one of the request's and at most room, or 0.
    pub(super) fn drafts(&self, seen: Option<&WidthPolicy>, room: u64, left: usize, ready: &dyn Fn(u64) -> (bool, u64)) -> u64 {
        let rate = |n: u64| {
            let made = tokens(seen, n, left);
            made / self.ms(1, n + 1, ready(n), left as f64 / made)
        };
        let counts = seen.into_iter().flat_map(WidthPolicy::widths).filter(|&n| n <= room);
        counts.map(|n| (n, rate(n))).max_by(|a, b| a.1.total_cmp(&b.1)).map_or(0, |b| b.0)
    }

    /// How many steps of each shape there were, and their mean milliseconds.
    pub(super) fn steps(&self) -> impl Iterator<Item = String> + '_ {
        self.1.iter().map(|(key, (steps, ms))| format!("steps of {key}: {steps} at {:.2} ms", ms / *steps as f64))
    }
}

/// What a step with `drafts` drafts makes of tokens, `left` at most.
pub(super) fn tokens(seen: Option<&WidthPolicy>, drafts: u64, left: usize) -> f64 {
    seen.filter(|_| drafts > 0).map_or(1.0, |p| p.expected_tokens(drafts)).clamp(1.0, left.max(1) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shapes that were not timed are guessed low, a preparation counts for the steps that follow, and
    /// what was timed stands.
    #[test]
    fn a_step_is_paced_by_what_it_took() {
        let mut p = Pace::default();
        assert_eq!(p.ms(1, 1, (true, 1), 10.0), ONE_LANE_MS[0]);
        assert_eq!(p.ms(2, 4, (true, 1), 10.0), ONE_LANE_MS[3] + 4.0 * LANE_ROW_MS);
        assert_eq!(p.ms(2, 4, (false, 1), 10.0) - p.ms(2, 4, (true, 1), 10.0), PREPARE_SHARED_MS[3] / 10.0);
        assert!((p.ms(1, 4, (false, 1), 10.0) - p.ms(1, 4, (true, 1), 10.0) - PREPARE_MS / 10.0).abs() < 1e-9);
        assert_eq!(p.ms(2, 8, (true, 1), 1e9) - p.ms(2, 8, (true, 1), 0.0), 0.0);
        p.took(2, 1, 4, 40.0);
        assert_eq!((p.ms(2, 4, (true, 1), 1.0), p.ms(2, 4, (true, 2), 1.0)), (40.0, ONE_LANE_MS[3] + 4.0 * LANE_ROW_MS + CHUNK_MS));
    }
}

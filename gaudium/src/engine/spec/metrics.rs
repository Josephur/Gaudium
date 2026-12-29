//! What the speculative runtime counts and reports: the statistics of a request, its label, the bytes it plans, and the checks of a drafter at load.

use super::*;

/// What a gated step's walk and lookup tail said about the rows they laid out for the next step
/// (entries 1..=3 of its `a_out`, [`dspine::GATE_WORDS`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateReport {
    /// Rows the next step computes (the root and its acceptable drafts).
    pub valid: u64,
    /// Rows the walk trusts (the root and the drafts above its cut probability).
    pub trusted: u64,
    /// Prompt-lookup rows laid out (0: none).
    pub lookup: u64,
}

impl SpecRuntime {
    /// The buffers behind `planned_bytes`, by name: `[weights, kv, activations]`.
    pub fn planned_maps(&self) -> [&BTreeMap<String, u64>; 3] {
        [&self.weight_specs, &self.kv_specs, &self.act_specs]
    }

    /// `[weights, kv, scratch]` bytes this module adds to the device plan.
    /// [share] Where each step buffer placed in the prefill scratch region starts (offsets from
    /// the region's base, in the order of `shared_specs`) and the bytes the buffers need: the
    /// verified layout (`ds_shared_at` / `ds_shared_end`) folded over them. The plan's need and
    /// the addresses [`Self::allocate`] gives both come from this one fold.
    pub(super) fn shared_layout(&self) -> (Vec<u64>, u64) {
        use crate::verified::{ds_shared_at, ds_shared_end};
        let mut at = Vec::with_capacity(self.shared_specs.len());
        let mut end = 0u64;
        for &b in self.shared_specs.values() {
            let a = ds_shared_at(end);
            at.push(a);
            end = ds_shared_end(a, b);
        }
        (at, ds_shared_at(end))
    }

    /// [share] Bytes of the step buffers placed in the prefill scratch region (0: none).
    pub fn shared_bytes(&self) -> u64 {
        self.shared_layout().1
    }

    pub fn planned_bytes(&self) -> [u64; 3] {
        let sum = |m: &BTreeMap<String, u64>| m.values().map(|&b| align256(b)).sum::<u64>();
        [
            sum(&self.weight_specs),
            sum(&self.kv_specs),
            sum(&self.act_specs),
        ]
    }
}


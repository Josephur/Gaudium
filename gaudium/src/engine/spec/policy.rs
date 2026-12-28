//! Policy of the speculative decode: the method and its widths, how wide the next step is, and what a request may ask of the runtime.

use super::*;

/// The match the lookup branch needs, moved during a request by how the rows it lays out fare.
///
/// Lookup rows at a cut chain replace the block's own drafts, so a false match costs tokens
/// (prose repeats short phrases) while a true copy gains many. Nothing in a single match tells
/// the two apart, but the request does: a request starts with the strict threshold, moves to
/// the low one once the branch's rows are accepted, and returns when they fail. The threshold
/// in force is entry 3 of the card's thresholds tensor ([`dspine::GATE_CFG`]); any value only
/// changes which rows are proposed.
#[derive(Debug, Clone)]
pub struct BranchThreshold {
    pub(super) strict: u64,
    pub(super) low: u64,
    /// Where the branch's lookup rows start (`--draft-lookup-branch`): how many of the block's
    /// drafts stay in front of them.
    pub(super) mode: crate::verified::LookupMode,
    /// The threshold in force.
    pub now: u64,
    /// Recent accepted lookup rows of the steps whose lookup rows started at a cut chain.
    pub(super) ema: Option<f64>,
    /// Launches under the low threshold, and changes of threshold (report only).
    pub at_low: u64,
    pub changes: u64,
}

impl BranchThreshold {
    /// Accepted lookup rows per branch step above which the low threshold is taken, and below
    /// which the strict one returns (between the two the threshold stays).
    pub(super) const GOOD: f64 = 6.0;
    pub(super) const BAD: f64 = 3.0;
    pub(super) const ALPHA: f64 = 0.3;

    pub fn new(strict: u64, low: u64, mode: crate::verified::LookupMode) -> Self {
        Self {
            strict,
            low: low.min(strict),
            mode,
            now: strict,
            ema: None,
            at_low: 0,
            changes: 0,
        }
    }

    /// A step of `launched` drafts whose rows the report `rows` described accepted `accepted`
    /// drafts, for a block of `k` drafts. Returns the new threshold when it changes.
    ///
    /// Only accepted lookup rows count. The drafts in front of them (the ones the walk trusts,
    /// in the cut mode: `ds_lookup_cut`) are the block's own and would have been accepted
    /// without a lookup row, so they say nothing about the match. A step that tested no lookup
    /// row says nothing either: a narrow step that ends before the lookup rows begin, or one
    /// whose chain broke at a draft in front of them.
    pub fn observe(
        &mut self,
        rows: &GateReport,
        k: u64,
        launched: u64,
        accepted: usize,
    ) -> Option<u64> {
        if rows.lookup == 0 || crate::verified::ds_walk_whole(rows.trusted, k) {
            return None; // not a branch step (no lookup rows, or they followed a whole block)
        }
        let kept = crate::verified::ds_lookup_cut(self.mode, k, rows.trusted);
        let accepted = accepted as u64;
        if launched <= kept || accepted < kept {
            return None; // the first lookup row was never reached
        }
        let a = (accepted - kept) as f64;
        let e = self.ema.map_or(a, |e| e + Self::ALPHA * (a - e));
        self.ema = Some(e);
        let want = if e >= Self::GOOD {
            self.low
        } else if e <= Self::BAD {
            self.strict
        } else {
            self.now
        };
        (want != self.now).then(|| {
            self.now = want;
            self.changes += 1;
            want
        })
    }
}

/// Kinds of report [`SignalPolicy`] keeps an acceptance record for.
pub const SIGNAL_CLASSES: usize = 7;

/// The kinds of a step whose walk trusts its whole block, without and with lookup rows after it.
pub(super) const CLASS_WHOLE_BLOCK: usize = 4;
pub(super) const CLASS_LOOKUP_TAIL: usize = 6;

/// The kind of a report for a block of `k` drafts: how far the walk trusts its block (classes
/// 0..=3: up to 1, 3, 7 drafts, more; 4: the whole block), or that lookup rows were laid out
/// (5: at a cut chain, 6: after a whole block).
pub fn signal_class(r: &GateReport, k: u64) -> usize {
    let whole = crate::verified::ds_walk_whole(r.trusted, k);
    match (r.lookup > 0, whole, r.trusted.saturating_sub(1)) {
        (true, false, _) => 5,
        (true, true, _) => 6,
        (false, true, _) => 4,
        (false, false, 0..=1) => 0,
        (false, false, 2..=3) => 1,
        (false, false, 4..=7) => 2,
        (false, false, _) => 3,
    }
}

/// The width policy of a gated chain drafter: [`WidthPolicy`] with one acceptance record per
/// kind of report the card gave when a step's width was chosen ([`signal_class`]).
///
/// The walk says how far it trusts its drafts and the lookup tail whether it found a match, one
/// step before the rows they describe are verified. Neither is calibrated, and with two launches
/// in flight the report a width is chosen from is one step old. So nothing is assumed about what
/// a report means: each kind has its own per-position acceptance, learned from the steps whose
/// width was chosen under it, and the choice is the one of [`WidthPolicy`] (expected tokens per
/// measured millisecond) on that record. A kind that says nothing about acceptance converges to
/// the pooled record and the choice to the plain policy's; a kind that does (lookup rows on
/// copied text) gets the wide steps while the others keep the narrow ones. The launch times are
/// shared: a width costs the same whatever was reported.
#[derive(Debug, Clone)]
pub struct SignalPolicy {
    pub(super) base: WidthPolicy,
    pub(super) per: Vec<Option<(TreeStats, Vec<usize>)>>,
    /// Per class: launches, drafts verified, drafts accepted (report only).
    pub seen: [(u64, u64, u64); SIGNAL_CLASSES],
    /// Time only the two narrowest widths by launching them (`WidthPolicy::choose_from`).
    pub lazy_wide: bool,
}

impl SignalPolicy {
    /// Prior conditional acceptance of lookup rows (classes 5 and 6), first and later positions:
    /// where a long match exists the copy usually continues, so the first such step is worth
    /// its widest form where rows are cheap (the measured step times decide); a wrong guess is
    /// unlearned within a few steps.
    pub(super) const LOOKUP_PRIOR: (f64, f64) = (0.9, 0.95);

    pub fn new(base: WidthPolicy) -> Self {
        Self {
            base,
            per: vec![None; SIGNAL_CLASSES],
            seen: [(0, 0, 0); SIGNAL_CLASSES],
            lazy_wide: false,
        }
    }

    pub fn into_cost(self) -> TreeCost {
        self.base.into_cost()
    }

    /// The record a class starts from: the lookup classes from their prior, the others from
    /// what the request has shown so far.
    pub(super) fn fresh(&self, class: usize) -> (TreeStats, Vec<usize>) {
        if class >= 5 {
            let s = &self.base.stats;
            (
                TreeStats::with_priors(
                    s.dmax,
                    s.kt,
                    Self::LOOKUP_PRIOR.0,
                    Self::LOOKUP_PRIOR.1,
                    0.35,
                    s.alpha,
                ),
                vec![0; self.base.age.len()],
            )
        } else {
            (self.base.stats.clone(), self.base.age.clone())
        }
    }

    /// The `K` to verify next among the widths that fit in `room` and that `ok` allows, given
    /// the kind of the last report (`None`: no report yet).
    pub fn choose(
        &self,
        class: Option<usize>,
        room: u64,
        pending: &[u64],
        ok: &dyn Fn(u64) -> bool,
    ) -> u64 {
        match class {
            None => self.base.choose_from(
                &self.base.stats,
                &self.base.age,
                room,
                pending,
                ok,
                self.lazy_wide,
            ),
            Some(c) => {
                let fresh;
                let (stats, age) = match &self.per[c] {
                    Some(r) => (&r.0, &r.1),
                    None => {
                        fresh = self.fresh(c);
                        (&fresh.0, &fresh.1)
                    }
                };
                self.base
                    .choose_from(stats, age, room, pending, ok, self.lazy_wide)
            }
        }
    }

    /// A step whose width was chosen under `class` verified `k` drafts, accepted the first
    /// `accepted` and took `ms`.
    pub fn observe(&mut self, class: Option<usize>, k: u64, accepted: usize, ms: f64) {
        if let Some(c) = class {
            let mut rec = self.per[c].take().unwrap_or_else(|| self.fresh(c));
            self.base.observe_into(&mut rec.0, &mut rec.1, k, accepted);
            self.per[c] = Some(rec);
            let e = &mut self.seen[c];
            *e = (e.0 + 1, e.1 + k, e.2 + accepted as u64);
        }
        self.base.observe(k, accepted, ms);
    }
}

// ============================================================================
// Graph builders
// ============================================================================

impl SpecRuntime {
    /// [area] Does the step of key `key` run over `nch` KV chunks? A chain step's key is its
    /// rows, which stay inside the verify area the plan holds buffers for; the MTP and tree steps
    /// have no row limit by context length.
    pub(in crate::engine::qwen3) fn step_runs_at(&self, key: u64, nch: u64) -> bool {
        self.tree.is_some()
            || self.mtp.is_some()
            || crate::verified::ds_step_in_area(key, nch, self.row_area)
    }

    /// [lookup] Do the steps keep the request's token history (they have lookup rows)? Their
    /// tail writes one history element past the step's last row, and the history is one
    /// stream's.
    pub fn keeps_history(&self) -> bool {
        self.lookup_rows() > 0
    }

    /// [lookup] Prompt-lookup rows a step appends to the next block's ids.
    pub(super) fn lookup_rows(&self) -> u64 {
        match (&self.drafter, &self.dflash2, &self.mtp) {
            (Some(d), ..) => d.cfg.lookup,
            (None, Some(d), _) => d.cfg.lookup.rows,
            (None, None, Some(m)) => m.lookup.rows,
            (None, None, None) => 0,
        }
    }

    /// [area] Do the widest steps stop before the full context (`--draft-full-rows`)?
    pub fn rows_limited(&self) -> bool {
        !self.step_runs_at(self.widths[0], self.lmax.div_ceil(KV_CHUNK).max(1))
    }
    /// Seed verification is dormant for cold start, warmups and K=0 requests.
    pub(in crate::engine::qwen3) fn available(&self, params: &Qwen3GenParams) -> bool {
        !matches!(self.cfg.method, SpecMethod::DFusion)
            || params.dfusion.as_ref().is_some_and(|tap| tap.active)
    }

    /// Sampled requests run the speculative loop when this runtime has the sampled step family
    /// (a device drafter on chain steps, the sampler kernels present); with the host oracle or a
    /// draft tree they keep the non-speculative loop.
    pub fn handles_sampled(&self) -> bool {
        self.sampled_steps
    }

    /// [host picks] A host-picked request (penalties, `logit_bias`, a grammar) keeps this
    /// runtime's drafter: one step in flight, its rows read back and picked on the host
    /// (`host_chain_emit`), and the next step's inputs corrected where the host's tokens differ
    /// from the card's (`host_fix`). That needs a chain whose DeltaNet state the next step
    /// selects by the accepted row (the checkpoint and replay forms, or no DeltaNet layer) and a
    /// device drafter in the step recipe (DSpine, DFlash2). Draft trees, MTP chains, the
    /// layer-skip drafter, the host oracle, DFusion and MME verify rows (whose state update runs
    /// inside the launch) keep such requests at `K = 0`.
    pub fn verifies_host_picks(&self) -> bool {
        matches!(self.cfg.method, SpecMethod::DSpine { .. } | SpecMethod::DFlash2 { .. })
            && self.tree.is_none()
            && self.mtp.is_none()
            && self.layer_skip.is_none()
            && !vmme::enabled(&self.elf_hashes)
    }

    /// Its decode loop reads each emitted token's logits row out for log-probabilities: the
    /// chain verify loop, and the tree loop (the rows of the accepted path, `tree_step`).
    pub fn has_logprob_readout(&self) -> bool {
        true
    }
}

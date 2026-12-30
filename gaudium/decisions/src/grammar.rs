//! Constrained replies: which tokens may be picked or emitted, and the budgets of the grammar compiler.

use crate::PenBias;

/// penalised:   the request carries penalties or a logit_bias
/// constrained: the request carries a grammar (response format or strict tools)
/// The request's tokens are picked on the host, where both are applied.
#[inline]
pub fn gram_host_pick(penalised: bool, constrained: bool) -> bool {
    ((penalised) || (constrained))
}

/// The class the emission check sees for a picked token: its logit_bias class when the grammar
/// admits it, a ban when it does not.
#[inline]
pub fn gram_token_class(admitted: bool, bias: PenBias) -> PenBias {
    match admitted {
        true => bias,
        false => PenBias::PbBan,
    }
}

/// is_end:    the token ends the sequence (an end-of-sequence id)
/// accepting: the reply may end here (gram_accepting)
/// steps:     the token's bytes keep the grammar alive
#[inline]
pub fn gram_admit(is_end: bool, accepting: bool, steps: bool) -> bool {
    match is_end {
        true => accepting,
        false => steps,
    }
}

/// admitted: tokens the mask admits at this position
#[inline]
pub fn gram_can_pick(admitted: u64) -> bool {
    ((0_u64) < (admitted))
}

/// GpThink:  inside the model's reasoning (free text; the constraint waits for its end)
/// GpAnswer: the answer (every token constrained)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GramPhase {
    GpThink,
    GpAnswer,
}

/// closed: the token just committed completes the reasoning's closing tag
#[inline]
pub fn gram_phase_step(ph: GramPhase, closed: bool) -> GramPhase {
    match ph {
        GramPhase::GpThink => match closed {
        true => GramPhase::GpAnswer,
        false => GramPhase::GpThink,
    },
        GramPhase::GpAnswer => GramPhase::GpAnswer,
    }
}

/// complete: the grammar accepts the reply as it stands
#[inline]
pub fn gram_accepting(ph: GramPhase, complete: bool) -> bool {
    match ph {
        GramPhase::GpThink => false,
        GramPhase::GpAnswer => complete,
    }
}

/// depth: frames on a stack (or nesting levels of a schema); cap: the most it may hold
/// A frame may be pushed only while the stack holds fewer than cap.
#[inline]
pub fn gram_push_ok(depth: u64, cap: u64) -> bool {
    ((depth) < (cap))
}

/// alive: alternatives the automaton follows after a byte; cap: the most it may follow
#[inline]
pub fn gram_alive_ok(alive: u64, cap: u64) -> bool {
    ((alive) <= (cap))
}

/// used: what a budget has been charged so far; add: the next charge; cap: the budget
/// A charge is accepted only when the ledger is within its cap and the charge fits in what is
/// left (written without the sum, so no client-sized charge can overflow it).
#[inline]
pub fn gram_budget_ok(used: u64, add: u64, cap: u64) -> bool {
    ((((used) <= (cap))) && (((add) <= ((cap).saturating_sub(used)))))
}

/// The ledger after a charge: what was charged added when gram_budget_ok accepts it, else one
/// past the cap, where gram_budget_ok refuses every later charge (the call stays cut short).
#[inline]
pub(crate) fn gram_budget_step(ok: bool, used: u64, add: u64, cap: u64) -> u64 {
    match ok {
        true => (used).checked_add(add).expect("a number past 64 bits"),
        false => (1_u64).checked_add(cap).expect("a number past 64 bits"),
    }
}

/// used: the ledger; add: the charge; cap: the budget. The caller stores the result as its ledger.
#[inline]
pub fn gram_budget_charge(used: u64, add: u64, cap: u64) -> u64 {
    gram_budget_step(gram_budget_ok(used, add, cap), used, add, cap)
}

/// What the mask cache does with a new entry: keep it beside what it holds, or empty itself
/// (the entry is then not kept).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GramCacheAct {
    GcKeep,
    GcClear,
}

#[inline]
pub(crate) fn gram_cache_pick(fits: bool) -> GramCacheAct {
    match fits {
        true => GramCacheAct::GcKeep,
        false => GramCacheAct::GcClear,
    }
}

/// held: bytes the cache holds; add: bytes of the new entry; cap: the most it may hold
#[inline]
pub fn gram_cache_act(held: u64, add: u64, cap: u64) -> GramCacheAct {
    gram_cache_pick(gram_budget_ok(held, add, cap))
}

/// The bytes the cache holds after the action.
#[inline]
pub fn gram_cache_held(act: GramCacheAct, held: u64, add: u64) -> u64 {
    match act {
        GramCacheAct::GcKeep => (held).checked_add(add).expect("a number past 64 bits"),
        GramCacheAct::GcClear => 0_u64,
    }
}

/// A control token adds no text: it is free while the model reasons, never in the answer.
#[inline]
pub fn gram_control_free(ph: GramPhase) -> bool {
    match ph {
        GramPhase::GpThink => true,
        GramPhase::GpAnswer => false,
    }
}

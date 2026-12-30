//! Whether one model and drafting method passed the vision suite.

/// How one run of a suite row ended against the engine's own K=0 stream (classified by the caller
/// from the run's report: the token streams and, at a fork, its margin trace).
///   VsSame       identical tokens
///   VsTracedTie  forked at a position whose margin trace shows an exact tie of the BF16 logits
///                (within one unit in the last place)
///   VsFork       forked anywhere else, without a trace, or the lengths differ
///   VsMissing    no identity report (the run did not complete)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VsIdentity {
    VsSame,
    VsTracedTie,
    VsFork,
    VsMissing,
}

/// The outcome of a run whose tokens diverged from K=0, from the facts the caller read off its
/// margin trace: `replayed` (the replay of the run's whole stream on the K=0 loop completed),
/// `first_traced` (the first divergence is among the traced positions) and `all_ties` (every
/// traced position where K=0 would have chosen otherwise is a tie of the BF16 logits). Only with
/// all three is the fork a traced tie; otherwise it is a fork.
#[inline]
pub fn vs_fork_outcome(replayed: bool, first_traced: bool, all_ties: bool) -> VsIdentity {
    match replayed {
        true => match first_traced {
        true => match all_ties {
        true => VsIdentity::VsTracedTie,
        false => VsIdentity::VsFork,
    },
        false => VsIdentity::VsFork,
    },
        false => VsIdentity::VsFork,
    }
}

/// Whether a method is an opt-in mode that may fork from K=0 at a traced tie (AGENTS.md section
/// 7.2): only when the suite file marks it so (`marked`) AND its own options select an opt-in form
/// (`opt_in_form`, read off the options by the caller: a draft tree, or the DeltaNet verify on the
/// MME). A default mode marked by mistake, or an opt-in form nobody marked, stays held to exact
/// identity.
#[inline]
pub fn vs_method_opt_in(marked: bool, opt_in_form: bool) -> bool {
    ((marked) && (opt_in_form))
}

/// Whether a run's identity outcome passes: identical always, a traced tie only for an opt-in
/// method, anything else never.
#[inline]
pub fn vs_identity_ok(o: VsIdentity, opt_in: bool) -> bool {
    match o {
        VsIdentity::VsSame => true,
        VsIdentity::VsTracedTie => opt_in,
        VsIdentity::VsFork => false,
        VsIdentity::VsMissing => false,
    }
}

/// A row passes when every run's identity passed, every semantic answer check passed, and the
/// text request after the images gave the tokens of a fresh engine.
#[inline]
pub fn vs_row_ok(identity_ok: bool, semantic_ok: bool, after_ok: bool) -> bool {
    ((identity_ok) && (((semantic_ok) && (after_ok))))
}

/// A row's final verdict: its checks passed (`vs_row_ok`) and the row's process exited cleanly.
#[inline]
pub fn vs_row_verdict(checks_ok: bool, exited_ok: bool) -> bool {
    ((checks_ok) && (exited_ok))
}

/// The suite's verdict: every selected row ran (none was cut off), at least one did, and every
/// row that ran passed.
#[inline]
pub fn vs_suite_ok(selected: u64, ran: u64, all_passed: bool) -> bool {
    ((((ran) == (selected))) && (((((ran) > (0_u64))) && (all_passed))))
}

//! What failing drafts may cost a request, as `rt/src/safety/draft_budget.rt` decides it, in whole billionths of a
//! plain step, and in `f64` as the engine counts it.

/// A plain step.
pub const PLAIN: u64 = 1_000_000_000;

/// As `draft_budget.rt` has it.
#[repr(C)]
#[derive(Clone, Copy)]
struct Left {
    paid: bool,
    balance: u64,
}

/// As `draft_budget.rt` has it.
#[repr(C)]
#[derive(Clone, Copy)]
struct Share {
    found: bool,
    part: u64,
    payers: u64,
}

extern "C" {
    fn gr_draft_budget_funds(fixed: bool, balance: u64) -> u64;
    fn gr_draft_budget_pays(funds: u64, part: u64) -> bool;
    fn gr_draft_budget_look(balance: u64) -> bool;
    fn gr_draft_budget_beside(took: u64) -> u64;
    fn gr_draft_budget_after(balance: u64, charged: u64, kept: u64, left: *mut Left);
    fn gr_draft_budget_after_look(balance: u64, took: u64, left: *mut Left);
    fn gr_draft_budget_after_rejected(balance: u64, part: u64, left: *mut Left);
    fn gr_draft_budget_share(funds: *const u64, len: usize, lost: u64, share: *mut Share);
    fn gr_draft_budget_after_shared(funds: *const u64, len: usize, lost: u64, at: usize, left: *mut Left);
    fn gr_draft_budget_after_step_ms(balance: f64, ms: f64, plain: f64, kept: u64) -> f64;
    fn gr_draft_budget_after_look_ms(balance: f64, ms: f64, plain: f64) -> f64;
    fn gr_draft_budget_after_part_ms(balance: f64, part: f64, kept: u64) -> f64;
}

/// What a balance is behind a step, `None` where it did not pay for it.
fn left(of: impl FnOnce(*mut Left)) -> Option<u64> {
    let mut left = Left { paid: false, balance: 0 };
    of(&mut left);
    left.paid.then_some(left.balance)
}

/// What a request can give: `None` has no part in the drafts, and a `fixed` count has no limit.
pub fn funds(of: Option<(bool, u64)>) -> u64 {
    // SAFETY: plain numbers; the library never panics.
    of.map_or(0, |(fixed, balance)| unsafe { gr_draft_budget_funds(fixed, balance) })
}

/// Whether a request with `funds` pays for a step that loses `part` if none of its drafts is kept.
pub fn pays(funds: u64, part: u64) -> bool {
    // SAFETY: plain numbers; the library never panics.
    unsafe { gr_draft_budget_pays(funds, part) }
}

/// Whether a request with `balance` may have guesses made beside a plain step.
pub fn look(balance: u64) -> bool {
    // SAFETY: plain numbers; the library never panics.
    unsafe { gr_draft_budget_look(balance) }
}

/// What a plain step with guesses beside it is charged that took `took`.
pub fn beside(took: u64) -> u64 {
    // SAFETY: plain numbers; the library never panics.
    unsafe { gr_draft_budget_beside(took) }
}

/// The balance behind a step that is charged `charged` and kept `kept` drafts.
pub fn after(balance: u64, charged: u64, kept: u64) -> Option<u64> {
    // SAFETY: the library writes all of `left` during the call, keeps nothing and never panics.
    left(|left| unsafe { gr_draft_budget_after(balance, charged, kept, left) })
}

/// The balance behind a plain step that has guesses beside it where the balance allows them.
pub fn after_look(balance: u64, took: u64) -> Option<u64> {
    // SAFETY: as in `after`.
    left(|left| unsafe { gr_draft_budget_after_look(balance, took, left) })
}

/// The balance behind a step that loses `part`, all of whose drafts are rejected, or behind the plain step in its stead.
pub fn after_rejected(balance: u64, part: u64) -> Option<u64> {
    // SAFETY: as in `after`.
    left(|left| unsafe { gr_draft_budget_after_rejected(balance, part, left) })
}

/// The equal part of each payer of a shared step that takes `lost` longer than one without drafts, and how many
/// can pay it at least.
pub fn share(funds: &[u64], lost: u64) -> Option<(u64, u64)> {
    let mut share = Share { found: false, part: 0, payers: 0 };
    // SAFETY: the library reads the funds and writes all of `share` during the call, keeps nothing and never panics.
    unsafe { gr_draft_budget_share(funds.as_ptr(), funds.len(), lost, &mut share) };
    share.found.then_some((share.part, share.payers))
}

/// The balance of the request at `at` behind such a step, all of whose drafts are rejected.
pub fn after_shared(funds: &[u64], lost: u64, at: usize) -> Option<u64> {
    // SAFETY: as in `share`.
    left(|left| unsafe { gr_draft_budget_after_shared(funds.as_ptr(), funds.len(), lost, at, left) })
}

/// The balance in `f64` behind a step of `ms` that keeps `kept` drafts, where a plain one takes `plain`, or behind the
/// plain step in its stead where the balance does not admit it.
pub fn after_step_ms(balance: f64, ms: f64, plain: f64, kept: u64) -> f64 {
    // SAFETY: plain numbers; the library never panics.
    unsafe { gr_draft_budget_after_step_ms(balance, ms, plain, kept) }
}

/// The balance in `f64` behind a plain step that took `ms`, with guesses beside it where the balance allows them.
pub fn after_look_ms(balance: f64, ms: f64, plain: f64) -> f64 {
    // SAFETY: plain numbers; the library never panics.
    unsafe { gr_draft_budget_after_look_ms(balance, ms, plain) }
}

/// The balance in `f64` behind a shared step that costs this request `part` where its balance pays for it.
pub fn after_part_ms(balance: f64, part: f64, kept: u64) -> f64 {
    // SAFETY: plain numbers; the library never panics.
    unsafe { gr_draft_budget_after_part_ms(balance, part, kept) }
}

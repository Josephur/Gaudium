//! How long a wait polls before it sleeps.
//!
//! Low-latency wait (`--busy-wait`, `synapse/wait_poll.rs`).
//!
//! A wait for device work normally sleeps in the driver until the completion interrupt wakes the
//! thread. With `--busy-wait <us>` a wait first polls the runtime's query call, which reads the
//! completion counter the driver maps into the process, for at most a budget of microseconds.
//! The blocking wait is then called in every case: it returns at once when the work has
//! finished, and it alone reports a stalled, failed or reset device. The spin can only come
//! before it, never replace it.
//!
//! Decided here:
//!   - the budget a wait may spin for (`wait_spin_budget`): never more than was asked for and
//!     never more than the cap;
//!   - whether a wait polls at all (`wait_polls`): never with the mode off, without the query
//!     call, or on a device whose drain an earlier wait could not confirm;
//!   - what a wait does after a poll (`wait_after_poll`): it polls again only while the work is
//!     busy and the budget lasts.

/// The longest a wait may spin before it blocks, in microseconds.
#[inline]
pub fn wait_spin_cap_us() -> u64 {
    250000_u64
}

/// The spin budget of every wait, in microseconds, for the budget that was asked for (0: off).
#[inline]
pub fn wait_spin_budget(asked: u64) -> u64 {
    (asked).min(wait_spin_cap_us())
}

/// Does a wait poll the query call before it blocks?
/// budget:    the wait's spin budget (`wait_spin_budget`)
/// can_query: the runtime has the query call for this kind of wait
/// undrained: an earlier wait of the device failed, so its drain is unconfirmed
#[inline]
pub fn wait_polls(budget: u64, can_query: bool, undrained: bool) -> bool {
    ((((budget) > (0_u64))) && (((can_query) && ((!(undrained))))))
}

/// What the query call said.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitPoll {
    PollBusy,
    PollReady,
    PollFault,
}

/// What a wait does next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitNext {
    WaitAgain,
    WaitBlock,
}

/// What a wait does after a poll.
/// poll:   what the query call said
/// spent:  microseconds since the wait began
/// budget: the wait's spin budget (`wait_spin_budget`)
#[inline]
pub fn wait_after_poll(poll: WaitPoll, spent: u64, budget: u64) -> WaitNext {
    match poll {
        WaitPoll::PollReady => WaitNext::WaitBlock,
        WaitPoll::PollFault => WaitNext::WaitBlock,
        WaitPoll::PollBusy => if ((spent) < (budget)) { WaitNext::WaitAgain } else { WaitNext::WaitBlock },
    }
}

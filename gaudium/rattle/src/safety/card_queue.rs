//! Who has the card, as `rt/src/safety/card_queue.rt` decides it. States and events are numbers in the order of
//! `CsState` and `CsEvent`. What is none of them gives 255 for a step.

/// The limits of the idle rules in seconds, as `IdleLimits` has them.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub yield_s: u64,
    pub pause_s: u64,
    pub fair_s: u64,
    pub release_s: u64,
    pub max_wait_s: u64,
}

/// What the idle rules look at, as `IdleFacts` has it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Facts {
    pub active: u64,
    pub queued: u64,
    pub hold: bool,
    pub park: bool,
    pub waiters: u64,
    pub idle_s: u64,
    pub waited_s: u64,
}

extern "C" {
    fn gr_queue_step(state: u8, event: u8) -> u8;
    fn gr_queue_holds_lock(state: u8) -> bool;
    fn gr_queue_unlocks(state: u8, event: u8) -> bool;
    fn gr_queue_starts_open(state: u8, event: u8) -> bool;
    fn gr_queue_ticket_moves(state: u8, event: u8, leaves: bool) -> bool;
    fn gr_queue_may_open(state: u8, again: bool, parked: bool, stopping: bool, lost: bool, active: bool, in_release: bool) -> bool;
    fn gr_queue_may_unlock(state: u8, free: bool, failed: bool) -> bool;
    fn gr_queue_abandons_open(loading: bool, wanted: u64, since: u64, grace: u64, parked: bool, stopping: bool, lost: bool) -> bool;
    fn gr_queue_ticket_known(closed: bool, owner: u64, has_pid: bool) -> bool;
    fn gr_queue_max_wait_due(state: u8, f: &Facts, l: &Limits) -> bool;
    fn gr_queue_idle_releases(state: u8, f: &Facts, l: &Limits) -> bool;
    fn gr_queue_may_switch(active: u64, backend: u8) -> bool;
    fn gr_queue_may_admit(busy: u64, most: u64, alone: bool, wants_alone: bool) -> bool;
}

// SAFETY, for every call of this file: the library takes plain numbers and two structs that it reads, keeps nothing
// and never panics.

/// As `cs_step`.
pub fn step(state: u8, event: u8) -> u8 {
    unsafe { gr_queue_step(state, event) }
}

/// As `cs_holds_lock`.
pub fn holds_lock(state: u8) -> bool {
    unsafe { gr_queue_holds_lock(state) }
}

/// As `cs_unlocks`.
pub fn unlocks(state: u8, event: u8) -> bool {
    unsafe { gr_queue_unlocks(state, event) }
}

/// As `cs_starts_open`.
pub fn starts_open(state: u8, event: u8) -> bool {
    unsafe { gr_queue_starts_open(state, event) }
}

/// As `cs_leaves_queue` (`leaves`) and `cs_joins_queue`.
pub fn ticket_moves(state: u8, event: u8, leaves: bool) -> bool {
    unsafe { gr_queue_ticket_moves(state, event, leaves) }
}

/// As `cs_may_reopen` (`again`) and `cs_may_load`.
pub fn may_open(state: u8, again: bool, parked: bool, stopping: bool, lost: bool, active: bool, in_release: bool) -> bool {
    unsafe { gr_queue_may_open(state, again, parked, stopping, lost, active, in_release) }
}

/// As `cs_may_unlock` of `ikl_queue_unlock_ok`.
pub fn may_unlock(state: u8, free: bool, failed: bool) -> bool {
    unsafe { gr_queue_may_unlock(state, free, failed) }
}

/// As `cs_abandons_open`.
pub fn abandons_open(loading: bool, wanted: u64, since: u64, grace: u64, parked: bool, stopping: bool, lost: bool) -> bool {
    unsafe { gr_queue_abandons_open(loading, wanted, since, grace, parked, stopping, lost) }
}

/// As `cs_ticket_known`.
pub fn ticket_known(closed: bool, owner: u64, has_pid: bool) -> bool {
    unsafe { gr_queue_ticket_known(closed, owner, has_pid) }
}

/// As `max_wait_due` of `gaudium_base::core::card_share`.
pub fn max_wait_due(state: u8, f: &Facts, l: &Limits) -> bool {
    unsafe { gr_queue_max_wait_due(state, f, l) }
}

/// As `idle_releases` of `gaudium_base::core::card_share`.
pub fn idle_releases(state: u8, f: &Facts, l: &Limits) -> bool {
    unsafe { gr_queue_idle_releases(state, f, l) }
}

/// As `router_can_switch`, with the backend's state in the order of `BackendState`.
pub fn may_switch(active: u64, backend: u8) -> bool {
    unsafe { gr_queue_may_switch(active, backend) }
}

/// As `lane_can_admit`.
pub fn may_admit(busy: u64, most: u64, alone: bool, wants_alone: bool) -> bool {
    unsafe { gr_queue_may_admit(busy, most, alone, wants_alone) }
}

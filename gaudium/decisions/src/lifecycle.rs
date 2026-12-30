//! The states of the device, a compiled recipe, a request and a cache slot, and which step each allows.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevState {
    DevUninit,
    DevInit,
    DevAcquired,
    DevStreamsReady,
    DevSealed,
    DevDraining,
    DevClosed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevEvent {
    EvSynInit,
    EvDevAcquire,
    EvStreamsCreate,
    EvSealAlloc,
    EvBeginDrain,
    EvDevClose,
}

#[inline]
pub fn dev_step(s: DevState, ev: DevEvent) -> DevState {
    match (s, ev) {
        (DevState::DevUninit, DevEvent::EvSynInit) => DevState::DevInit,
        (DevState::DevInit, DevEvent::EvDevAcquire) => DevState::DevAcquired,
        (DevState::DevInit, DevEvent::EvDevClose) => DevState::DevClosed,
        (DevState::DevAcquired, DevEvent::EvStreamsCreate) => DevState::DevStreamsReady,
        (DevState::DevAcquired, DevEvent::EvBeginDrain) => DevState::DevDraining,
        (DevState::DevStreamsReady, DevEvent::EvSealAlloc) => DevState::DevSealed,
        (DevState::DevStreamsReady, DevEvent::EvBeginDrain) => DevState::DevDraining,
        (DevState::DevSealed, DevEvent::EvBeginDrain) => DevState::DevDraining,
        (DevState::DevDraining, DevEvent::EvDevClose) => DevState::DevClosed,
        (DevState::DevClosed, _) => DevState::DevClosed,
        (st, _) => st,
    }
}

#[inline]
pub fn dev_drain(s: DevState) -> DevState {
    match s {
        DevState::DevUninit => DevState::DevClosed,
        DevState::DevInit => DevState::DevClosed,
        DevState::DevAcquired => DevState::DevDraining,
        DevState::DevStreamsReady => DevState::DevDraining,
        DevState::DevSealed => DevState::DevDraining,
        DevState::DevDraining => DevState::DevDraining,
        DevState::DevClosed => DevState::DevClosed,
    }
}

/// Start-up device allocation (dmalloc) is permitted ONLY after acquire and BEFORE seal.
#[inline]
pub fn dev_can_alloc(s: DevState) -> bool {
    match s {
        DevState::DevAcquired => true,
        DevState::DevStreamsReady => true,
        _ => false,
    }
}

/// Host<->HBM DMA is permitted once streams exist and before drain/close.
#[inline]
pub fn dev_can_dma(s: DevState) -> bool {
    match s {
        DevState::DevStreamsReady => true,
        DevState::DevSealed => true,
        _ => false,
    }
}

#[inline]
pub fn dev_can_launch(s: DevState) -> bool {
    match s {
        DevState::DevSealed => true,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecipeState {
    RecBuilding,
    RecCompiled,
    RecWsBound,
    RecWsFailed,
    RecDestroyed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecipeEvent {
    EvRecCompile,
    EvRecDestroy,
}

#[inline]
pub fn recipe_step(s: RecipeState, ev: RecipeEvent) -> RecipeState {
    match (s, ev) {
        (RecipeState::RecBuilding, RecipeEvent::EvRecCompile) => RecipeState::RecCompiled,
        (RecipeState::RecDestroyed, _) => RecipeState::RecDestroyed,
        (_, RecipeEvent::EvRecDestroy) => RecipeState::RecDestroyed,
        (st, _) => st,
    }
}

#[inline]
pub fn recipe_bind_ws(s: RecipeState, fits_shared: bool, alloc_sealed: bool) -> RecipeState {
    match s {
        RecipeState::RecCompiled => match fits_shared {
        true => RecipeState::RecWsBound,
        false => match alloc_sealed {
        true => RecipeState::RecWsFailed,
        false => RecipeState::RecWsBound,
    },
    },
        other => other,
    }
}

#[inline]
pub fn recipe_bind_shared_ws_if(ws_fits: bool) -> RecipeState {
    match ws_fits {
        true => RecipeState::RecWsBound,
        false => RecipeState::RecWsFailed,
    }
}

#[inline]
pub fn recipe_bind_shared_ws(s: RecipeState, ws_need: u64, pool_size: u64) -> RecipeState {
    match s {
        RecipeState::RecCompiled => recipe_bind_shared_ws_if(((ws_need) <= (pool_size))),
        other => other,
    }
}

#[inline]
pub fn recipe_can_launch(s: RecipeState) -> bool {
    match s {
        RecipeState::RecWsBound => true,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotState {
    SlotFree,
    SlotFilling,
    SlotLoaded,
    SlotReady,
    SlotRetiringUnbound,
    SlotRetiringEpoch(u64),
}

#[inline]
pub fn slot_begin_fill(s: SlotState) -> SlotState {
    match s {
        SlotState::SlotFree => SlotState::SlotFilling,
        other => other,
    }
}

#[inline]
pub fn slot_mark_loaded(s: SlotState) -> SlotState {
    match s {
        SlotState::SlotFilling => SlotState::SlotLoaded,
        other => other,
    }
}

#[inline]
pub fn slot_publish(s: SlotState) -> SlotState {
    match s {
        SlotState::SlotLoaded => SlotState::SlotReady,
        other => other,
    }
}

#[inline]
pub fn slot_begin_retire(s: SlotState) -> SlotState {
    match s {
        SlotState::SlotReady => SlotState::SlotRetiringUnbound,
        other => other,
    }
}

#[inline]
pub fn slot_rollback_retire(s: SlotState) -> SlotState {
    match s {
        SlotState::SlotRetiringUnbound => SlotState::SlotReady,
        other => other,
    }
}

#[inline]
pub fn slot_set_retire_epoch(s: SlotState, epoch: u64) -> SlotState {
    match s {
        SlotState::SlotRetiringUnbound => SlotState::SlotRetiringEpoch(epoch),
        other => other,
    }
}

#[inline]
pub fn slot_quiesce_if(ep: u64, done: bool) -> SlotState {
    match done {
        true => SlotState::SlotFree,
        false => SlotState::SlotRetiringEpoch(ep),
    }
}

#[inline]
pub fn slot_quiesce(s: SlotState, completed: u64) -> SlotState {
    match s {
        SlotState::SlotRetiringEpoch(ep) => slot_quiesce_if(ep, ((ep) <= (completed))),
        other => other,
    }
}

/// Device launches may read a slot while Ready or Retiring (until quiesced).
#[inline]
pub fn slot_is_readable(s: SlotState) -> bool {
    match s {
        SlotState::SlotReady => true,
        SlotState::SlotRetiringUnbound => true,
        SlotState::SlotRetiringEpoch(_) => true,
        _ => false,
    }
}

/// Host DMA fill may write a slot ONLY while Filling.
#[inline]
pub fn slot_is_writable(s: SlotState) -> bool {
    match s {
        SlotState::SlotFilling => true,
        _ => false,
    }
}

/// The routed-expert slot cache (`engine::moe_slots`) takes a slot for a fill one way: a FREE slot, or a READY
/// slot whose expert the waiting gate does not need, and a READY one only while no launch can read the layer's
/// slots (`quiet`: the device is parked at this layer's gate, or idle with every launch synchronized). Every
/// other slot stays as it is (the caller treats an unchanged state as a refusal).
#[inline]
pub fn slot_take_ready(needed: bool, quiet: bool) -> SlotState {
    match needed {
        true => SlotState::SlotReady,
        false => match quiet {
        true => SlotState::SlotFilling,
        false => SlotState::SlotReady,
    },
    }
}

#[inline]
pub fn slot_take(s: SlotState, needed: bool, quiet: bool) -> SlotState {
    match s {
        SlotState::SlotFree => SlotState::SlotFilling,
        SlotState::SlotReady => slot_take_ready(needed, quiet),
        other => other,
    }
}

#[inline]
pub fn slot_free_or_ready(s: SlotState) -> bool {
    match s {
        SlotState::SlotFree => true,
        SlotState::SlotReady => true,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReqState {
    ReqQueued,
    ReqPrefilling,
    ReqDecoding,
    ReqPreempted,
    ReqDoneStop,
    ReqDoneLength,
    ReqCancelled,
    ReqFailed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReqEvent {
    EvReqStartPrefill,
    EvReqPrefillDone,
    EvReqPreempt,
    EvReqResume,
    EvReqFinishStop,
    EvReqFinishLength,
    EvReqCancel,
    EvReqFail,
}

#[inline]
pub fn req_is_terminal(s: ReqState) -> bool {
    match s {
        ReqState::ReqDoneStop => true,
        ReqState::ReqDoneLength => true,
        ReqState::ReqCancelled => true,
        ReqState::ReqFailed => true,
        _ => false,
    }
}

#[inline]
pub fn req_eq(a: ReqState, b: ReqState) -> bool {
    match (a, b) {
        (ReqState::ReqQueued, ReqState::ReqQueued) => true,
        (ReqState::ReqPrefilling, ReqState::ReqPrefilling) => true,
        (ReqState::ReqDecoding, ReqState::ReqDecoding) => true,
        (ReqState::ReqPreempted, ReqState::ReqPreempted) => true,
        (ReqState::ReqDoneStop, ReqState::ReqDoneStop) => true,
        (ReqState::ReqDoneLength, ReqState::ReqDoneLength) => true,
        (ReqState::ReqCancelled, ReqState::ReqCancelled) => true,
        (ReqState::ReqFailed, ReqState::ReqFailed) => true,
        (_, _) => false,
    }
}

#[inline]
pub fn req_step(s: ReqState, ev: ReqEvent) -> ReqState {
    match (s, ev) {
        (ReqState::ReqQueued, ReqEvent::EvReqStartPrefill) => ReqState::ReqPrefilling,
        (ReqState::ReqQueued, ReqEvent::EvReqCancel) => ReqState::ReqCancelled,
        (ReqState::ReqQueued, ReqEvent::EvReqFail) => ReqState::ReqFailed,
        (ReqState::ReqPrefilling, ReqEvent::EvReqPrefillDone) => ReqState::ReqDecoding,
        (ReqState::ReqPrefilling, ReqEvent::EvReqFinishLength) => ReqState::ReqDoneLength,
        (ReqState::ReqPrefilling, ReqEvent::EvReqCancel) => ReqState::ReqCancelled,
        (ReqState::ReqPrefilling, ReqEvent::EvReqFail) => ReqState::ReqFailed,
        (ReqState::ReqDecoding, ReqEvent::EvReqPreempt) => ReqState::ReqPreempted,
        (ReqState::ReqDecoding, ReqEvent::EvReqFinishStop) => ReqState::ReqDoneStop,
        (ReqState::ReqDecoding, ReqEvent::EvReqFinishLength) => ReqState::ReqDoneLength,
        (ReqState::ReqDecoding, ReqEvent::EvReqCancel) => ReqState::ReqCancelled,
        (ReqState::ReqDecoding, ReqEvent::EvReqFail) => ReqState::ReqFailed,
        (ReqState::ReqPreempted, ReqEvent::EvReqResume) => ReqState::ReqPrefilling,
        (ReqState::ReqPreempted, ReqEvent::EvReqCancel) => ReqState::ReqCancelled,
        (ReqState::ReqPreempted, ReqEvent::EvReqFail) => ReqState::ReqFailed,
        (st, _) => st,
    }
}

#[inline]
pub fn req_cancel(s: ReqState) -> ReqState {
    req_step(s, ReqEvent::EvReqCancel)
}

/// Multi-lane LaneGate admission (exclusive vision vs shared decode).
#[inline]
pub fn lane_can_admit(busy: u64, max_lanes: u64, exclusive_active: bool, want_exclusive: bool) -> bool {
    match exclusive_active {
        true => false,
        false => match want_exclusive {
        true => ((((busy) == (0_u64))) && (((max_lanes) > (0_u64)))),
        false => ((busy) < (max_lanes)),
    },
    }
}

/// EngineBackend process lifecycle & RouterBackend single-resident card exclusivity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendState {
    BeParked,
    BeQueued,
    BeLoading,
    BeReady,
    BeStopping,
    BeFailed,
}

#[inline]
pub fn be_is_card_released(s: BackendState) -> bool {
    match s {
        BackendState::BeParked => true,
        BackendState::BeFailed => true,
        _ => false,
    }
}

#[inline]
pub fn router_can_switch(outgoing_active: u64, outgoing_state: BackendState) -> bool {
    ((((outgoing_active) == (0_u64))) && (be_is_card_released(outgoing_state)))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LiveWrite {
    LwInline,
    LwWake,
    LwDefer,
}

/// Who writes the record after a status change:
///   LwInline  the caller writes it (a reporter without a writer thread)
///   LwWake    the writer thread is woken and writes it
///   LwDefer   the writer thread's next periodic write covers it
#[inline]
pub fn live_write_route(has_writer: bool, force: bool) -> LiveWrite {
    match has_writer {
        true => match force {
        true => LiveWrite::LwWake,
        false => LiveWrite::LwDefer,
    },
        false => LiveWrite::LwInline,
    }
}

#[inline]
pub fn lw_is_inline(r: LiveWrite) -> bool {
    match r {
        LiveWrite::LwInline => true,
        _ => false,
    }
}

#[inline]
pub fn lw_is_defer(r: LiveWrite) -> bool {
    match r {
        LiveWrite::LwDefer => true,
        _ => false,
    }
}

#[inline]
pub fn live_holder_own_note(owner_is_me: bool, stuck: bool) -> bool {
    match owner_is_me {
        true => (!(stuck)),
        false => false,
    }
}

#[inline]
pub fn live_holder_may_note(exists: bool, owner_is_me: bool, stuck: bool) -> bool {
    match exists {
        true => live_holder_own_note(owner_is_me, stuck),
        false => false,
    }
}

/// Whether a holder record is this engine's own. Only a record read cleanly can be (a record that
/// exists but cannot be read, or is not valid text, may hide another owner's name), and only a
/// process that was given an owner name (GAUDI_CARD_OWNER) can own one: a default name could equal
/// another holder's.
///   readable       the record was read and is valid text
///   owner_given    this process was given its owner name
///   owner_matches  the record's owner is that name
#[inline]
pub fn live_holder_mine(readable: bool, owner_given: bool, owner_matches: bool) -> bool {
    match readable {
        true => ((owner_given) && (owner_matches)),
        false => false,
    }
}

/// The device opens while there is no record, or while the record is the engine's own and not
/// STUCK (the tool marks STUCK when a process still held the device after a job ended: nothing
/// opens until a person has looked).
#[inline]
pub fn live_lock_may_open(exists: bool, owner_is_me: bool, stuck: bool) -> bool {
    match exists {
        true => live_holder_own_note(owner_is_me, stuck),
        false => true,
    }
}

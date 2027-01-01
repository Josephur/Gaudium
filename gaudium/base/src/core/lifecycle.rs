//! Wrappers for MoE expert slot, request,
//! multi-lane gate, and single-resident model router lifecycles.
//!
//! Every transition delegates directly to `gaudium/decisions/src/lifecycle.rs`.

use crate::decisions::{
    be_is_card_released, lane_can_admit,
    req_cancel, req_is_terminal, req_step, router_can_switch, slot_begin_fill, slot_begin_retire,
    slot_is_readable, slot_is_writable, slot_mark_loaded, slot_publish, slot_quiesce,
    slot_rollback_retire, slot_set_retire_epoch, slot_take, BackendState, ReqEvent, ReqState, SlotState,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LifecycleError {
    InvalidSlotTransition { from: SlotState, op: &'static str },
    InvalidRequestTransition { from: ReqState, event: ReqEvent },
}

/// Checked MoE hybrid expert HBM cache slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertSlotGuard {
    state: SlotState,
}

impl Default for ExpertSlotGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl ExpertSlotGuard {
    pub const fn new() -> Self {
        Self {
            state: SlotState::SlotFree,
        }
    }

    pub const fn state(&self) -> SlotState {
        self.state
    }

    pub fn is_readable(&self) -> bool {
        slot_is_readable(self.state)
    }

    pub fn is_writable(&self) -> bool {
        slot_is_writable(self.state)
    }

    pub fn begin_fill(&mut self) -> Result<SlotState, LifecycleError> {
        let next = slot_begin_fill(self.state);
        if next == self.state {
            return Err(LifecycleError::InvalidSlotTransition {
                from: self.state,
                op: "begin_fill",
            });
        }
        self.state = next;
        Ok(next)
    }

    pub fn mark_loaded(&mut self) -> Result<SlotState, LifecycleError> {
        let next = slot_mark_loaded(self.state);
        if next == self.state {
            return Err(LifecycleError::InvalidSlotTransition {
                from: self.state,
                op: "mark_loaded",
            });
        }
        self.state = next;
        Ok(next)
    }

    pub fn publish(&mut self) -> Result<SlotState, LifecycleError> {
        let next = slot_publish(self.state);
        if next == self.state {
            return Err(LifecycleError::InvalidSlotTransition {
                from: self.state,
                op: "publish",
            });
        }
        self.state = next;
        Ok(next)
    }

    pub fn begin_retire(&mut self) -> Result<SlotState, LifecycleError> {
        let next = slot_begin_retire(self.state);
        if next == self.state {
            return Err(LifecycleError::InvalidSlotTransition {
                from: self.state,
                op: "begin_retire",
            });
        }
        self.state = next;
        Ok(next)
    }

    pub fn rollback_retire(&mut self) -> Result<SlotState, LifecycleError> {
        let next = slot_rollback_retire(self.state);
        if next == self.state {
            return Err(LifecycleError::InvalidSlotTransition {
                from: self.state,
                op: "rollback_retire",
            });
        }
        self.state = next;
        Ok(next)
    }

    pub fn set_retire_epoch(&mut self, epoch: u64) -> Result<SlotState, LifecycleError> {
        let next = slot_set_retire_epoch(self.state, epoch);
        if next == self.state {
            return Err(LifecycleError::InvalidSlotTransition {
                from: self.state,
                op: "set_retire_epoch",
            });
        }
        self.state = next;
        Ok(next)
    }

    pub fn quiesce(&mut self, completed_epoch: u64) -> bool {
        let prev = self.state;
        self.state = slot_quiesce(self.state, completed_epoch);
        prev != SlotState::SlotFree && self.state == SlotState::SlotFree
    }

    /// Takes the slot for a fill (`slot_take`): a free slot, or a ready one whose expert the
    /// waiting gate does not `needed` while no launch can read the layer's slots (`quiet`).
    pub fn take(&mut self, needed: bool, quiet: bool) -> Result<SlotState, LifecycleError> {
        let next = slot_take(self.state, needed, quiet);
        if next == self.state {
            return Err(LifecycleError::InvalidSlotTransition {
                from: self.state,
                op: "take",
            });
        }
        self.state = next;
        Ok(next)
    }
}

/// Checked inference request lifecycle guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestGuard {
    state: ReqState,
}

impl Default for RequestGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl RequestGuard {
    pub const fn new() -> Self {
        Self {
            state: ReqState::ReqQueued,
        }
    }

    pub const fn state(&self) -> ReqState {
        self.state
    }

    pub fn is_terminal(&self) -> bool {
        req_is_terminal(self.state)
    }

    pub fn apply(&mut self, event: ReqEvent) -> Result<ReqState, LifecycleError> {
        let next = req_step(self.state, event);
        if next == self.state && !req_is_terminal(self.state) {
            return Err(LifecycleError::InvalidRequestTransition {
                from: self.state,
                event,
            });
        }
        self.state = next;
        Ok(next)
    }

    /// Idempotent cancellation: transitions any active state to `ReqCancelled`, leaves terminal states intact.
    pub fn cancel(&mut self) -> ReqState {
        self.state = req_cancel(self.state);
        self.state
    }
}

/// Checked admission gate for multi-lane decode + exclusive vision requests (`LaneGate`).
pub fn can_admit_lane(
    busy: u64,
    max_lanes: u64,
    exclusive_active: bool,
    want_exclusive: bool,
) -> bool {
    lane_can_admit(busy, max_lanes, exclusive_active, want_exclusive)
}

/// Checked single-resident model router switch guard (`RouterBackend`).
pub fn can_switch_resident_model(outgoing_active: u64, outgoing_state: BackendState) -> bool {
    router_can_switch(outgoing_active, outgoing_state)
}

pub fn is_backend_card_released(state: BackendState) -> bool {
    be_is_card_released(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_slot_lifecycle_requires_epoch_quiescence() {
        let mut slot = ExpertSlotGuard::new();
        assert!(!slot.is_readable() && !slot.is_writable());

        slot.begin_fill().unwrap();
        assert!(slot.is_writable() && !slot.is_readable());
        slot.mark_loaded().unwrap();
        slot.publish().unwrap();
        assert!(slot.is_readable() && !slot.is_writable());

        // Cannot fill while ready
        assert!(slot.begin_fill().is_err());

        // Retire -> rollback roundtrip
        slot.begin_retire().unwrap();
        slot.rollback_retire().unwrap();
        assert_eq!(slot.state(), SlotState::SlotReady);

        // Retire with epoch 10: cannot free before epoch 10 completes
        slot.begin_retire().unwrap();
        assert!(!slot.quiesce(999)); // unbound epoch never frees
        slot.set_retire_epoch(10).unwrap();
        assert!(!slot.quiesce(9));
        assert!(slot.is_readable());
        assert!(slot.quiesce(10));
        assert_eq!(slot.state(), SlotState::SlotFree);
    }

    #[test]
    fn request_lane_and_router_invariants() {
        let mut req = RequestGuard::new();
        req.apply(ReqEvent::EvReqStartPrefill).unwrap();
        req.apply(ReqEvent::EvReqPrefillDone).unwrap();
        req.apply(ReqEvent::EvReqPreempt).unwrap();
        req.apply(ReqEvent::EvReqResume).unwrap();
        req.apply(ReqEvent::EvReqPrefillDone).unwrap();
        req.apply(ReqEvent::EvReqFinishStop).unwrap();
        assert!(req.is_terminal());
        // Cancel after terminal finish leaves DoneStop intact
        assert_eq!(req.cancel(), ReqState::ReqDoneStop);

        let mut cancelled = RequestGuard::new();
        assert_eq!(cancelled.cancel(), ReqState::ReqCancelled);
        assert_eq!(cancelled.cancel(), ReqState::ReqCancelled);

        // LaneGate exclusive vision vs shared decode
        assert!(can_admit_lane(0, 4, false, true));
        assert!(!can_admit_lane(1, 4, false, true));
        assert!(!can_admit_lane(0, 4, true, false));
        assert!(can_admit_lane(3, 4, false, false));
        assert!(!can_admit_lane(4, 4, false, false));

        // Router single-resident swap
        assert!(can_switch_resident_model(0, BackendState::BeParked));
        assert!(can_switch_resident_model(0, BackendState::BeFailed));
        assert!(!can_switch_resident_model(1, BackendState::BeParked));
        assert!(!can_switch_resident_model(0, BackendState::BeStopping));
        assert!(!can_switch_resident_model(0, BackendState::BeReady));
    }
}

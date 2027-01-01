//! The slot decisions of `gaudium_base::decisions`, as `rt/src/safety/snapshot_slots.rt` makes them.
use super::Num;

/// A slot of expert weights as the library numbers it: 0 free, 1 filling, 2 loaded, 3 ready, 4 retiring, 5 retiring
/// until the launches up to `epoch` have completed.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slot {
    pub state: u8,
    pub epoch: u64,
}

/// What happens to a slot, in the order of the functions from `slot_begin_fill` to `slot_take`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotOp {
    BeginFill,
    MarkLoaded,
    Publish,
    BeginRetire,
    RollbackRetire,
    /// With the epoch.
    SetRetireEpoch,
    /// With the last launch that has completed.
    Quiesce,
    /// With bit 0 for a slot that is needed as it is and bit 1 for one that nothing reads.
    Take,
}

#[repr(C)]
struct Pool {
    ok: bool,
    allocated: u64,
    free: u64,
}

extern "C" {
    fn gr_safety_grant(asked: u64, slot_bytes: u64, planned: u64, usable: u64) -> u64;
    fn gr_safety_grant_checked(slots: u64, slot_bytes: u64, planned: u64, usable: u64) -> Num;
    fn gr_safety_slot_step(state: u8, epoch: u64, op: u8, arg: u64) -> Slot;
    fn gr_safety_slot_access(state: u8) -> u8;
    fn gr_safety_pool_init(cap: u64) -> Pool;
    fn gr_safety_pool_allocated(allocated: u64, free: u64) -> u64;
    fn gr_safety_pool_free(allocated: u64, free: u64) -> u64;
    fn gr_safety_pool_total(allocated: u64, free: u64) -> Num;
    fn gr_safety_pool_can_acquire(allocated: u64, free: u64, req: u64) -> bool;
    fn gr_safety_pool_can_release(allocated: u64, free: u64, rel: u64) -> bool;
    fn gr_safety_pool_acquire(allocated: u64, free: u64, req: u64) -> Pool;
    fn gr_safety_pool_release(allocated: u64, free: u64, rel: u64) -> Pool;
}

// SAFETY, for every call of this file: the library takes plain numbers, keeps nothing and never panics.

/// As `hbm_grant_prefix_slots`.
#[inline]
pub fn grant(asked: u64, slot_bytes: u64, planned: u64, usable: u64) -> u64 {
    unsafe { gr_safety_grant(asked, slot_bytes, planned, usable) }
}

/// As `pc_grant_checked`.
#[inline]
pub fn grant_checked(slots: u64, slot_bytes: u64, planned: u64, usable: u64) -> Option<u64> {
    unsafe { gr_safety_grant_checked(slots, slot_bytes, planned, usable) }.get()
}

/// The slot after `op`. A state that is none gives the state 255.
#[inline]
pub fn slot_step(slot: Slot, op: SlotOp, arg: u64) -> Slot {
    unsafe { gr_safety_slot_step(slot.state, slot.epoch, op as u8, arg) }
}

/// As `slot_is_readable`.
#[inline]
pub fn slot_readable(state: u8) -> bool {
    unsafe { gr_safety_slot_access(state) == 1 }
}

/// As `slot_is_writable`.
#[inline]
pub fn slot_writable(state: u8) -> bool {
    unsafe { gr_safety_slot_access(state) == 2 }
}

/// As `vdec_slot_init`: the slots taken and the free ones. Never none.
#[inline]
pub fn pool_init(cap: u64) -> Option<(u64, u64)> {
    let pool = unsafe { gr_safety_pool_init(cap) };
    pool.ok.then_some((pool.allocated, pool.free))
}

/// As `vdec_slot_allocated`.
#[inline]
pub fn pool_allocated(allocated: u64, free: u64) -> u64 {
    unsafe { gr_safety_pool_allocated(allocated, free) }
}

/// As `vdec_slot_free`.
#[inline]
pub fn pool_free(allocated: u64, free: u64) -> u64 {
    unsafe { gr_safety_pool_free(allocated, free) }
}

/// As `vdec_slot_total`. None where Rust ends the process: the counts do not fit 64 bits together.
#[inline]
pub fn pool_total(allocated: u64, free: u64) -> Option<u64> {
    unsafe { gr_safety_pool_total(allocated, free) }.get()
}

/// As `vdec_slot_can_acquire`.
#[inline]
pub fn pool_can_acquire(allocated: u64, free: u64, req: u64) -> bool {
    unsafe { gr_safety_pool_can_acquire(allocated, free, req) }
}

/// As `vdec_slot_can_release`.
#[inline]
pub fn pool_can_release(allocated: u64, free: u64, rel: u64) -> bool {
    unsafe { gr_safety_pool_can_release(allocated, free, rel) }
}

/// As `vdec_slot_acquire`: the slots taken and the free ones afterwards.
#[inline]
pub fn pool_acquire(allocated: u64, free: u64, req: u64) -> Option<(u64, u64)> {
    let pool = unsafe { gr_safety_pool_acquire(allocated, free, req) };
    pool.ok.then_some((pool.allocated, pool.free))
}

/// As `vdec_slot_release`.
#[inline]
pub fn pool_release(allocated: u64, free: u64, rel: u64) -> Option<(u64, u64)> {
    let pool = unsafe { gr_safety_pool_release(allocated, free, rel) };
    pool.ok.then_some((pool.allocated, pool.free))
}

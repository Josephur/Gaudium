//! The decisions that keep a card safe, made by the library in Rattle (`rt/src/safety/`), where each is proved never
//! to panic and to keep what its contract says. One file for each of the library's.
//!
//! Where a number does not fit 64 bits the library says so, and these give `None`: the Rust functions they stand for
//! end the process there, which is left to the caller.
pub mod cache_pieces;
pub mod cache_store;
pub mod card_queue;
pub mod circuit_breaker;
pub mod ctx_budget;
pub mod draft_budget;
pub mod draft_head;
pub mod draft_tokens;
pub mod heap_table;
pub mod lanes;
pub mod lm_head;
pub mod load_parts;
pub mod nic_core;
pub mod prefix_park;
pub mod prefix_reuse;
pub mod radar;
pub mod slabs;
pub mod snapshot_mem;
pub mod snapshot_slots;
pub mod v2_moe_sram;

/// A number, or that there is none, as `safety.rt` has it.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Num {
    ok: bool,
    value: u64,
}

/// An answer of yes or no, and none (2) where a number on the way does not fit 64 bits.
#[inline]
pub(crate) fn yes_no(answer: u8) -> Option<bool> {
    match answer {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

impl Num {
    #[inline]
    pub(crate) fn get(self) -> Option<u64> {
        self.ok.then_some(self.value)
    }
}

//! Host-RAM tier of prefix reuse: the store (`--cache-ram`).
//!
//! Prefix reuse on the device (`engine/prefix_cache.rs`) works while the card still holds a
//! conversation. This store keeps what a later request can resume from in host memory, so a
//! conversation outlives another one in between, a switch of the model on the card and the
//! release of the card. It belongs to the server, not to an engine: an engine that is loaded
//! again finds the entries its predecessor saved, each stamped with the identity of the engine
//! that made it.
//!
//! An entry holds, for one prompt:
//! - the K/V rows of its first whole prefill tiles, one host segment per tile;
//! - the recurrent state after some of those tiles (the positions the engine kept on the
//!   device), one segment each;
//! - optionally the image of the drafter's context rings, with the first position valid in it;
//! - the prompt's tokens and image runs, by which a later prompt is compared with it.
//!
//! The store knows no device. The engine (`engine/host_tier.rs`) asks it where bytes go and
//! copies them through its transfer ring. Every decision here is the verified core's
//! (`verified/host_cache.bend`, and the host-tier section of `verified/kv_pool.bend`): which
//! entry a prompt may resume from and where, whether a prompt continues an entry, the life of
//! an entry with its bounded commit, who leaves when the budget is full, and the byte ledger
//! (`allocated + free == budget`, the locked rules of the block pool counted in bytes).
//!
//! Memory: a segment is an anonymous mapping of its own (`hostmem::AnonMap`). The budget is
//! charged for what is mapped, and pages exist only once written. No segment is mapped without
//! a leave (`hostmem::Admitted`): the room an allocation is given ([`HostCache::make_room`])
//! is a leave for its fresh memory, asked for against what the host and the control groups of
//! the process have left at that moment. The memory an engine takes beside the store (its
//! pinned transfer ring, the buffer of its first copies) is asked for here too
//! ([`HostCache::admit_beside`]), because the store can make room for it by evicting.
//! Segments of entries that
//! leave during a save are handed to that save first (a cache that is full evicts on every
//! save, and a segment that is reused costs neither an unmap nor fresh pages: measured on the
//! Gaudi 2 host, memory that was written before takes a copy at about twice the rate of fresh
//! memory); what the save does not take goes back to the system when it ends
//! ([`HostCache::settle`]). A spare segment is taken again only by an allocation of exactly its
//! size, so it counts as memory the save has only then (`hc_spare_credit`); when the host
//! cannot give what an allocation needs, the spare segments of other sizes go back to the
//! system before anything else happens (`hc_spares_return`). Only a segment that was written
//! whole becomes a spare one: a segment a copy did not finish goes back to the system at once,
//! so a spare segment is always memory the process really has. Nothing here is pinned.

use std::collections::BTreeMap;
use std::sync::Mutex;

use crate::core::kv_pool::BlockPoolTracker;
use crate::engine::qwen3::prefix_cache::{shared_rows, ImageId};
use crate::hostmem::{Admitted, AnonMap};
use crate::verified::{
    hc_abort, hc_begin_read, hc_begin_write, hc_busy, hc_can_evict, hc_continue_pick,
    hc_copy_whole, hc_end_write, hc_evict_before, hc_host_counted, hc_may_read, hc_may_restore,
    hc_pins, hc_read_done, hc_readable, hc_resumable, hc_resume_better, hc_resume_valid,
    hc_ring_cover_after_cut, hc_ring_due, hc_ring_serves, hc_room, hc_save_need, hc_shared_tiles,
    hc_spare_credit, hc_spares_return, hc_state_due, hc_state_kept, hc_state_leaves_first,
    hc_state_may_leave, hc_state_survives_cut, hc_state_wanted, hc_states_over, hc_take_now,
    hc_tiles, hc_truncate, hm_fresh, pc_boundary, HcEntry, HcRoom,
};

/// Identity of the engine an entry was made by: a digest of everything that decides the bytes
/// of a row (model files, precisions, context, tile, drafter, kernels).
pub type EngineId = [u64; 2];

/// 128-bit digest of a byte string (not cryptographic: it tells engine configurations of one
/// process apart).
pub fn digest128(bytes: &[u8]) -> [u64; 2] {
    let mix = |mut x: u64| {
        x ^= x >> 33;
        x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        x ^= x >> 33;
        x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        x ^ (x >> 33)
    };
    let (mut a, mut b) = (
        0x9E37_79B9_7F4A_7C15u64 ^ bytes.len() as u64,
        0xC2B2_AE3D_27D4_EB4Fu64,
    );
    let (words, rest) = bytes.as_chunks::<8>();
    for w in words {
        let v = u64::from_le_bytes(*w);
        a = mix(a ^ v).wrapping_add(0x632B_E59B_D9B4_E019);
        b = (b.rotate_left(29) ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    let mut tail = 0u64;
    for (k, &x) in rest.iter().enumerate() {
        tail |= u64::from(x) << (8 * k);
    }
    a = mix(a ^ tail);
    b = (b.rotate_left(29) ^ tail).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    [mix(a ^ b.rotate_left(17)), mix(b ^ a.rotate_left(41))]
}

/// One host segment.
#[derive(Debug)]
struct Seg {
    map: AnonMap,
}

impl Seg {
    fn charged(&self) -> u64 {
        self.map.len() as u64
    }
}

#[derive(Debug)]
struct RingImage {
    seg: Seg,
    /// First position whose row in the image is that position's.
    from: u64,
    /// Whole tiles the entry held when the image was taken: it holds the prompt's rows up to
    /// there, and serves no resume point past them.
    tiles: u64,
}

#[derive(Debug)]
struct Entry {
    engine: EngineId,
    life: HcEntry,
    tile: u64,
    /// The prompt the rows belong to (the whole prompt held when the entry was last saved).
    tokens: Vec<i32>,
    images: Vec<ImageId>,
    /// K/V rows of tile `t` at index `t`; `hc_tiles(life)` of them are complete, a write in
    /// flight has appended more.

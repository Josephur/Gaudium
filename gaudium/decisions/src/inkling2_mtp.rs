//! The Inkling 2 block drafter: which context rows a block reads and where they lie in the ring.
//!
//! Inkling 2 block drafter (the checkpoint's mtp.safetensors): the decisions the engine's drafter makes on the host.
//! Specifies:
//!   - which context positions a block anchored at position p reads (a windowed layer the last `window` before the anchor,
//!     the global layer every one, never the anchor's own position or a later one)
//!   - the slots of a windowed layer's context ring and when a ring is safe beside the rows a context pass writes ahead
//!   - how many drafts one block yields for a verify pass
//!   - which row of the last context pass holds the recurrent head's context
//!   - how many chunks of the global layer's cache a block reads

use crate::inkling2::ik_pow2_rows_or_none;

/// Context positions a block anchored at position `p` reads, counting back from p - 1: a windowed layer the last `window` of
/// them, the global layer every one. Positions p - seen .. p - 1.
#[inline]
pub fn mtp_ctx_seen(p: u64, window: u64, windowed: bool) -> u64 {
    match windowed {
        true => (p).min(window),
        false => p,
    }
}

/// Chunks of the global layer's cache a block anchored at `p` reads: the chunks that hold positions 0 .. p - 1, at least one.
#[inline]
pub fn mtp_ctx_chunks(p: u64, chunk: u64) -> u64 {
    (1_u64).max({ let __a = (p).checked_add((chunk).saturating_sub(1_u64)).expect("a number past 64 bits"); let __b = chunk; if __b == 0_u64 { 0_u64 } else { __a / __b } })
}

/// Slots of a windowed layer's context ring: a power of two (of at least 128) that holds the window beside the rows a context
/// pass writes ahead of an anchor (a prefill tile or a verify pass writes up to `ahead` positions at or beyond the next anchor).
/// 0 when no ring holds them; refused on overflow (the window is read from the drafter's file, so a hostile file may give one
/// near the top of u64, and the sum is never built past it).
#[inline]
pub fn mtp_ring_slots(window: u64, ahead: u64) -> Option<u64> {
    Some(ik_pow2_rows_or_none((window).checked_add(ahead)?)?)
}

/// A ring of `ring` slots is safe: a position the window reads and a row written ahead never share a slot.
#[inline]
pub fn mtp_ring_ok(ring: u64, window: u64, ahead: u64) -> bool {
    (((window).checked_add(ahead).expect("a number past 64 bits")) <= (ring))
}

/// Drafts one block yields for a verify pass of `k` drafts: the block's mask rows, at most `k`.
#[inline]
pub fn mtp_draft_count(block: u64, k: u64) -> u64 {
    (k).min((block).saturating_sub(1_u64))
}

/// Row of the last context pass (of `rows` rows) that holds the recurrent head's context of the next block: the row of the last
/// committed position before the next anchor, `row`, kept inside the pass.
#[inline]
pub fn mtp_frnn_row(row: u64, rows: u64) -> u64 {
    (row).min((rows).saturating_sub(1_u64))
}

/// The weight matrices of one drafter layer that run as a linear over the block rows. `MtpWkv` is the stacked key / value
/// projection (the context one and the block one have the same shape), `MtpWgu` the stacked gate / up projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpW {
    MtpWkv,
    MtpWq,
    MtpWo,
    MtpWgu,
    MtpWd,
}

/// Output rows of weight `w`: what the graph declares, and the rows an FP8 image is scaled by. Heads are 128 channels in the
/// drafter kernels; `hid` is the residual width, `nh` / `nkv` the query and key / value head counts, `ff` the MLP width.
#[inline]
pub fn mtp_w_rows(w: MtpW, hid: u64, nh: u64, nkv: u64, ff: u64) -> u64 {
    match w {
        MtpW::MtpWkv => (nkv).checked_mul(256_u64).expect("a number past 64 bits"),
        MtpW::MtpWq => (nh).checked_mul(128_u64).expect("a number past 64 bits"),
        MtpW::MtpWo => hid,
        MtpW::MtpWgu => (2_u64).checked_mul(ff).expect("a number past 64 bits"),
        MtpW::MtpWd => hid,
    }
}

/// Input columns of weight `w`.
#[inline]
pub fn mtp_w_cols(w: MtpW, hid: u64, nh: u64, nkv: u64, ff: u64) -> u64 {
    match w {
        MtpW::MtpWkv => hid,
        MtpW::MtpWq => hid,
        MtpW::MtpWo => (nh).checked_mul(128_u64).expect("a number past 64 bits"),
        MtpW::MtpWgu => hid,
        MtpW::MtpWd => ff,
    }
}

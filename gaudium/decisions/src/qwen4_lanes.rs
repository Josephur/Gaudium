//! Qwen4 with several lanes: admission, offsets of the lookup table and the rows in use.

use crate::{
    LaneDrafter, ln_experts_batch,
};

/// Whether a Qwen4-MoE load may run batched parallel lanes: lanes were requested,
/// experts are either uncached or in a batch-capable cache (`ln_experts_batch`),
/// calibration does not share state across lanes (`shared_calib_state == False`),
/// and either no drafter is attached (`has_drafter == False`) or the attached drafter
/// has batched Qwen4 step recipes (`drafter_batched == True`).
#[inline]
pub(crate) fn q4_lanes_ok(lanes_asked: bool, cached: bool, cache_batches: bool, has_drafter: bool, drafter_batched: bool, shared_calib_state: bool) -> bool {
    ((lanes_asked) && (((ln_experts_batch(cached, cache_batches)) && ((((((!(has_drafter))) || (drafter_batched))) && ((!(shared_calib_state))))))))
}

/// How Qwen4-MoE lanes see a classified drafter (`lane_drafter`): whether one is attached, and
/// whether it has batched Qwen4 step recipes. Only drafters classified `LdBatched` have them;
/// DSpine has no Qwen4 step at all, and `LdOther` names drafters without batched steps.
#[inline]
pub(crate) fn q4_drafter_has(d: LaneDrafter) -> bool {
    match d {
        LaneDrafter::LdNone => false,
        LaneDrafter::LdDSpine => true,
        LaneDrafter::LdBatched => true,
        LaneDrafter::LdOther => true,
    }
}

#[inline]
pub(crate) fn q4_drafter_batched(d: LaneDrafter) -> bool {
    match d {
        LaneDrafter::LdNone => false,
        LaneDrafter::LdDSpine => false,
        LaneDrafter::LdBatched => true,
        LaneDrafter::LdOther => false,
    }
}

/// Whether a Qwen4-MoE load may run parallel lanes, from its classified drafter: the decision the
/// engine and the server make (`q4_lanes_ok` over the drafter's capabilities).
#[inline]
pub fn q4_lanes_policy_ok(lanes_asked: bool, cached: bool, cache_batches: bool, d: LaneDrafter, shared_calib_state: bool) -> bool {
    q4_lanes_ok(lanes_asked, cached, cache_batches, q4_drafter_has(d), q4_drafter_batched(d), shared_calib_state)
}

/// Byte size of a concatenated BF16 `ple_emb` tensor `{ple_dim, rows}`.
#[inline]
pub fn q4_ple_batch_bytes(rows: u64, ple_dim: u64) -> Option<u64> {
    Some((rows).checked_mul((ple_dim).checked_mul(2_u64)?)?)
}

/// Byte offset of a slot whose preceding slots packed `prefix_rows` rows in `{ple_dim, rows}` BF16.
#[inline]
pub fn q4_ple_slot_off(prefix_rows: u64, ple_dim: u64) -> Option<u64> {
    Some((prefix_rows).checked_mul((ple_dim).checked_mul(2_u64)?)?)
}

#[inline]
pub fn q4_ple_advance(a_out: u64, slot_rows: u64) -> Option<u64> {
    Some((slot_rows).min((1_u64).checked_add(a_out)?))
}

/// Sticky engine/lane drain poison transition: once a stream drain fails after an
/// error, `poisoned` stays `True` until the device is destroyed.
#[inline]
pub fn q4_drain_poison_next(poisoned: bool, drain_ok: bool) -> bool {
    ((poisoned) || ((!(drain_ok))))
}

/// Active context rows exposed to QSA recipes: `max(1, nch * chunk)` when `nch <= lmax / chunk`,
/// clamped to `max(1, lmax)` otherwise so `nch * chunk` never overflows `u64`.
#[inline]
pub(crate) fn q4_active_ctx_pick(fits: bool, nch: u64, chunk: u64, lmax: u64) -> u64 {
    match fits {
        true => (1_u64).max((nch).checked_mul(chunk).expect("a number past 64 bits")),
        false => (1_u64).max(lmax),
    }
}

#[inline]
pub fn q4_active_ctx_rows(nch: u64, chunk: u64, lmax: u64) -> u64 {
    match chunk {
        0_u64 => 1_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let cp = __rb_n0 - 1_u64; q4_active_ctx_pick(((nch) <= ({ let __a = lmax; let __b = (1_u64).checked_add(cp).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } })), nch, (1_u64).checked_add(cp).expect("a number past 64 bits"), lmax) },
    }
}

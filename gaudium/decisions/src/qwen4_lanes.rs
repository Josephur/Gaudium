//! Qwen4 with several lanes: admission, offsets of the lookup table and the rows in use.

use crate::tensor_bounds::align_up_or_none;
use crate::{
    LaneDrafter, List, ln_experts_batch, ln_lane_parity_next, ln_lane_step_rows,
    q4_mtp_gate_width,
};

/// Whether a Qwen4-MoE load may run batched parallel lanes: lanes were requested,
/// experts are either uncached or in a batch-capable cache (`ln_experts_batch`),
/// calibration does not share state across lanes (`shared_calib_state == False`),
/// and either no drafter is attached (`has_drafter == False`) or the attached drafter
/// has batched Qwen4 step recipes (`drafter_batched == True`).
#[inline]
pub fn q4_lanes_ok(lanes_asked: bool, cached: bool, cache_batches: bool, has_drafter: bool, drafter_batched: bool, shared_calib_state: bool) -> bool {
    ((lanes_asked) && (((ln_experts_batch(cached, cache_batches)) && ((((((!(has_drafter))) || (drafter_batched))) && ((!(shared_calib_state))))))))
}

/// How Qwen4-MoE lanes see a classified drafter (`lane_drafter`): whether one is attached, and
/// whether it has batched Qwen4 step recipes. Only drafters classified `LdBatched` have them;
/// DSpine has no Qwen4 step at all, and `LdOther` names drafters without batched steps.
#[inline]
pub fn q4_drafter_has(d: LaneDrafter) -> bool {
    match d {
        LaneDrafter::LdNone => false,
        LaneDrafter::LdDSpine => true,
        LaneDrafter::LdBatched => true,
        LaneDrafter::LdOther => true,
    }
}

#[inline]
pub fn q4_drafter_batched(d: LaneDrafter) -> bool {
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

/// Whether queue-ahead pipelining without observing step outputs (`a_out`, `next_ids`, and
/// any live MTP gate decision) is allowed: forbidden whenever the model has host-gathered PLE
/// n-gram tables or an unpinned MTP gate decides the next step's width.
#[inline]
pub fn q4_queue_ahead_ok(has_ple: bool, has_live_gate: bool) -> bool {
    (((!(has_ple))) && ((!(has_live_gate))))
}

/// Accumulates packed PLE row counts across batched slots; refused (`None` in Rust) on `u64` overflow.
#[inline]
pub fn q4_ple_prefix_add(prefix: u64, rows: u64) -> Option<u64> {
    Some((prefix).checked_add(rows)?)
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

/// Whether a candidate speculative row width `w` is present in the planner-supplied compiled step
/// width list `planned`.
#[inline]
pub fn q4_width_in_planned(w: u64, planned: List<u64>) -> bool {
    match planned {
        List::Nil => false,
        List::Con(head, __rb_box0) => { let tail = *__rb_box0; ((((w) == (head))) || (q4_width_in_planned(w, tail))) },
    }
}

/// Verify row count (`T`) for one Qwen4 slot in a batched speculative step, composing
/// `q4_mtp_gate_width` and `ln_lane_step_rows`, checked against the planner-supplied `planned`
/// recipe width list, `max_slots`, and remaining context `lmax - cursor`, falling back to `1`
/// near context end (or `0` when no context/slot remains).
#[inline]
pub fn q4_gate_slot_rows(agree: bool, narrow_k: u64, wide_k: u64, planned: List<u64>, max_slots: u64, cursor: u64, lmax: u64) -> u64 {
    {
        let chosen_k = q4_mtp_gate_width(agree, narrow_k, wide_k);
        {
        let narrow_rows = (1_u64).checked_add(narrow_k).expect("a number past 64 bits");
        {
        let cand = ln_lane_step_rows(agree, narrow_rows, (1_u64).checked_add(chosen_k).expect("a number past 64 bits"), max_slots, cursor, lmax);
        {
        let rem = (lmax).saturating_sub(cursor);
        {
        let fits = ((q4_width_in_planned(cand.clone(), planned)) && (((((cand.clone()) <= (max_slots))) && (((cand.clone()) <= (rem))))));
        if fits { cand.clone() } else { (1_u64).min((max_slots).min(rem)) }
    }
    }
    }
    }
    }
}

/// Whether a pinned draft count `pin_k` (`pin_k + 1` verify rows) is admitted by the loaded
/// multi-lane batch width plan `batch_widths`, walking `batch_widths` directly without delegating
/// to `q4_width_in_planned`.
#[inline]
pub fn q4_pin_k_admitted(pin_k: u64, batch_widths: List<u64>) -> bool {
    match batch_widths {
        List::Nil => false,
        List::Con(head, __rb_box0) => { let tail = *__rb_box0; ((((((head.clone()) > (0_u64))) && (((pin_k) == ((head.clone()).saturating_sub(1_u64)))))) || (q4_pin_k_admitted(pin_k, tail))) },
    }
}

/// Recurrent-state parity (`0` <-> `1`) of a lane after a batched step: flips when the
/// lane participated, stays unchanged when idle or draining.
#[inline]
pub fn q4_lane_parity_step(participated: bool, parity: u64) -> u64 {
    match participated {
        true => ln_lane_parity_next(parity),
        false => parity,
    }
}

/// Sticky engine/lane drain poison transition: once a stream drain fails after an
/// error, `poisoned` stays `True` until the device is destroyed.
#[inline]
pub fn q4_drain_poison_next(poisoned: bool, drain_ok: bool) -> bool {
    ((poisoned) || ((!(drain_ok))))
}

/// Total per-lane HBM bytes replicated for each lane (`kv + state + drafter_kv`).
#[inline]
pub fn q4_lane_per_lane_bytes(kv_bytes: u64, state_bytes: u64, drafter_kv_bytes: u64) -> Option<u64> {
    Some((kv_bytes).checked_add((state_bytes).checked_add(drafter_kv_bytes)?)?)
}

/// Total HBM bytes for the KV arena (`n_lanes * (target_kv + drafter_kv) + df_nofix_extra`).
#[inline]
pub fn q4_lane_kv_arena(n_lanes: u64, target_kv: u64, drafter_kv: u64, df_nofix_extra: u64) -> Option<u64> {
    Some(((n_lanes).checked_mul((target_kv).checked_add(drafter_kv)?)?).checked_add(df_nofix_extra)?)
}

/// Total HBM bytes for the recurrent-state checkpoint arena (`n_lanes * per_lane_state`).
#[inline]
pub fn q4_lane_state_arena(n_lanes: u64, per_lane_state: u64) -> Option<u64> {
    Some((n_lanes).checked_mul(per_lane_state)?)
}

/// Total shared HBM bytes across weights, scratch/activations, DFlash2 `df_nofix` extra, and
/// lane/workspace overhead (`weights + scratch + df_nofix_extra + other`).
#[inline]
pub fn q4_lane_shared_bytes(weights: u64, scratch: u64, df_nofix_extra: u64, other: u64) -> Option<u64> {
    Some((weights).checked_add((scratch).checked_add((df_nofix_extra).checked_add(other)?)?)?)
}

/// Total HBM bytes required for `n_lanes` Qwen4 lanes and shared allocations.
#[inline]
pub fn q4_lane_plan_total(n_lanes: u64, per_lane_bytes: u64, shared_bytes: u64) -> Option<u64> {
    Some((shared_bytes).checked_add((n_lanes).checked_mul(per_lane_bytes)?)?)
}

/// Whether `n_lanes` fits within `usable` HBM bytes, evaluated without growth ops so large inputs
/// cannot overflow.
#[inline]
pub fn q4_lane_plan_fits(n_lanes: u64, per_lane_bytes: u64, shared_bytes: u64, usable: u64) -> bool {
    ((((shared_bytes) <= (usable))) && (((((per_lane_bytes) == (0_u64))) || (((n_lanes) <= ({ let __a = (usable).saturating_sub(shared_bytes); let __b = per_lane_bytes; if __b == 0_u64 { 0_u64 } else { __a / __b } }))))))
}

/// Missing HBM bytes (`0` when fitting) for `n_lanes`.
#[inline]
pub fn q4_lane_plan_shortfall(n_lanes: u64, per_lane_bytes: u64, shared_bytes: u64, usable: u64) -> Option<u64> {
    Some(((shared_bytes).checked_add((n_lanes).checked_mul(per_lane_bytes)?)?).saturating_sub(usable))
}

/// Whether a server may start with this model: the smallest device-memory plan a load of the
/// configuration can come to fits `card_usable`, the most a load can ever be given (the card's
/// whole user HBM, read without opening the card). `shared_min_bytes` holds only what every load
/// plans (no lane buffers, the smallest workspace), so a refusal here is one every load would
/// repeat; a start that passes can still be refused at load, with the exact figures.
#[inline]
pub fn q4_launch_plan_fits(n_lanes: u64, per_lane_bytes: u64, shared_min_bytes: u64, card_usable: u64) -> bool {
    q4_lane_plan_fits(n_lanes, per_lane_bytes, shared_min_bytes, card_usable)
}

/// Total shared fixed batched IO bytes across `n_lanes`: `shared_bytes + n_lanes * per_lane_bytes`,
/// where `shared_bytes` and `per_lane_bytes` sum the planner's aligned IO buffer specs.
#[inline]
pub fn q4_lane_fixed_io_bytes(n_lanes: u64, shared_bytes: u64, per_lane_bytes: u64) -> Option<u64> {
    Some((shared_bytes).checked_add((n_lanes).checked_mul(per_lane_bytes)?)?)
}

/// Total speculative step IO bytes across `n_lanes` lanes (`n_lanes * per_lane_bytes` when a
/// drafter is active, or `0` when no drafter is attached).
#[inline]
pub fn q4_lane_spec_io_bytes(n_lanes: u64, has_draft: bool, per_lane_bytes: u64) -> Option<u64> {
    Some(match has_draft {
        false => 0_u64,
        true => (n_lanes).checked_mul(per_lane_bytes)?,
    })
}

/// Extra `df_nofix` KV-arena bytes reserved across lanes `1..n` when DFlash2 is active
/// (lane 0 reuses the base `df_nofix` slot). Refused (`None` in Rust) on `u64` overflow.
#[inline]
pub fn q4_df_nofix_extra_bytes(has_df2: bool, n_lanes: u64, unit: u64) -> Option<u64> {
    Some(match has_df2 {
        false => 0_u64,
        true => ((n_lanes).saturating_sub(1_u64)).checked_mul(unit)?,
    })
}

/// Next aligned pinned-staging offset after writing a packed PLE layer slice of `total_bytes` at `off`.
/// Refused (`None` in Rust) on `u64` overflow.
#[inline]
pub fn q4_ple_stage_next_off(off: u64, total_bytes: u64, align: u64) -> Option<u64> {
    Some(align_up_or_none((off).checked_add(total_bytes)?, align)?)
}

/// Whether advancing the pinned PLE staging cursor past `[off, off + total_bytes)` with alignment
/// `align` fits within the staging buffer capacity `cap`. Refused (`None` in Rust) on `u64` overflow.
#[inline]
pub fn q4_ple_stage_fits(off: u64, total_bytes: u64, align: u64, cap: u64) -> Option<bool> {
    Some(((q4_ple_stage_next_off(off, total_bytes, align)?) <= (cap)))
}

/// Active context rows exposed to QSA recipes: `max(1, nch * chunk)` when `nch <= lmax / chunk`,
/// clamped to `max(1, lmax)` otherwise so `nch * chunk` never overflows `u64`.
#[inline]
pub fn q4_active_ctx_pick(fits: bool, nch: u64, chunk: u64, lmax: u64) -> u64 {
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

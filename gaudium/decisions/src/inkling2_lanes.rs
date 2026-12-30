//! Inkling 2 with several lanes: memory per lane, admission, and when the card may be handed on.

use crate::{DraftKind, ikr_pick, IkResume, LaneDrafter, ln_ld_is_none};

/// Per-lane KV arena bytes (`trunk_kv + drafter_kv`, where `drafter_kv` is `0` when no MTP
/// drafter is attached). Refused (`None` in Rust) on u64 overflow.
#[inline]
pub fn ikl_lane_kv_arena(trunk_kv: u64, drafter_kv: u64) -> Option<u64> {
    Some((trunk_kv).checked_add(drafter_kv)?)
}

/// Per-lane ring arena bytes: live trunk sliding/conv rings (`trunk_rings`) plus `snap_bytes`
/// when prefix snapshot reuse is enabled (`snap_on == True`). Refused (`None` in Rust) on u64
/// overflow.
#[inline]
pub fn ikl_lane_ring_arena(trunk_rings: u64, snap_on: bool, snap_bytes: u64) -> Option<u64> {
    Some((trunk_rings).checked_add(if snap_on { snap_bytes } else { 0_u64 })?)
}

/// Per-lane I/O and drafter-scratch arena bytes (`mtp_scratch + io_bytes`). Refused (`None` in
/// Rust) on u64 overflow.
#[inline]
pub fn ikl_lane_io_arena(mtp_scratch: u64, io_bytes: u64) -> Option<u64> {
    Some((mtp_scratch).checked_add(io_bytes)?)
}

/// Total HBM bytes owned by one Inkling 2 lane across its KV arena (`trunk_kv + drafter_kv`), its
/// ring arena (`trunk_rings + pick(snap_on, snap_bytes, 0)`), and its I/O arena (`mtp_scratch +
/// io_bytes`). Refused (`None` in Rust) on u64 overflow.
#[inline]
pub fn ikl_lane_bytes(trunk_kv: u64, drafter_kv: u64, trunk_rings: u64, snap_on: bool, snap_bytes: u64, mtp_scratch: u64, io_bytes: u64) -> Option<u64> {
    Some(((trunk_kv).checked_add(drafter_kv)?).checked_add(((trunk_rings).checked_add(if snap_on { snap_bytes } else { 0_u64 })?).checked_add((mtp_scratch).checked_add(io_bytes)?)?)?)
}

/// Total HBM bytes for `lanes` lanes of `lane_bytes` each beside `shared` shared bytes.
/// Refused (`None` in Rust) on u64 overflow.
#[inline]
pub fn ikl_lanes_total(lanes: u64, lane_bytes: u64, shared: u64) -> Option<u64> {
    Some((shared).checked_add((lanes).checked_mul(lane_bytes)?)?)
}

/// Whether `lanes` lanes of `lane_bytes` each beside `shared` bytes fit within `usable` HBM bytes,
/// evaluated without growth ops so large inputs cannot overflow.
#[inline]
pub fn ikl_lanes_fit(lanes: u64, lane_bytes: u64, shared: u64, usable: u64) -> bool {
    ((((shared) <= (usable))) && (((((lane_bytes) == (0_u64))) || (((lanes) <= ({ let __a = (usable).saturating_sub(shared); let __b = lane_bytes; if __b == 0_u64 { 0_u64 } else { __a / __b } }))))))
}

/// HBM shortfall beyond `usable` for `lanes` lanes (`0` when the plan fits).
/// Refused (`None` in Rust) on u64 overflow of the total bytes.
#[inline]
pub fn ikl_lanes_shortfall(lanes: u64, lane_bytes: u64, shared: u64, usable: u64) -> Option<u64> {
    Some(((shared).checked_add((lanes).checked_mul(lane_bytes)?)?).saturating_sub(usable))
}

/// Picks how a lane resumes its prefill (`IrFresh`, `IrLive`, `IrSnap`). Requires at least
/// `min_rows` shared prefix rows before taking over live or snapshot state, and when `snap_on` is
/// False (per-lane snapshot copies are disabled), forces `r_snap` to zero so `IrSnap` can never be
/// selected while live-ring resume (`IrLive`) remains active.
#[inline]
pub fn ikl_pick_resume(snap_on: bool, min_rows: u64, r_live: u64, hi_live: u64, r_snap: u64, hi_snap: u64, slack: u64) -> IkResume {
    {
        let live_rows = if ((min_rows) <= (r_live)) { r_live } else { 0_u64 };
        {
        let snap_rows = if ((snap_on) && (((min_rows) <= ((r_snap).min(r_live))))) { r_snap } else { 0_u64 };
        ikr_pick(live_rows, hi_live, snap_rows, hi_snap, slack)
    }
    }
}

/// Whether `k` experts per token over `total_rows` batched decode rows fit inside a routed expert
/// dispatch plan buffer of `cap` i32 entries (`1 + 5 * k * total_rows <= cap`), evaluated without
/// multiplication so large inputs cannot overflow.
#[inline]
pub fn ikl_batch_routed_rows_ok(k: u64, total_rows: u64, cap: u64) -> bool {
    {
        let pair_cap = { let __a = (cap).saturating_sub(1_u64); let __b = 5_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } };
        ((((1_u64) <= (cap))) && (((((k) == (0_u64))) || (((total_rows) <= ({ let __a = pair_cap; let __b = k; if __b == 0_u64 { 0_u64 } else { __a / __b } }))))))
    }
}

/// Whether an Inkling 2 load may serve multiple parallel lanes: requires lane admission enabled
/// (`asked == True`), no active single-stream-only mode (`single_stream_only == False`), and
/// either plain K=0 decode (`has_drafter == False`) or a lane-safe drafter
/// (`drafter_lane_safe == True`).
#[inline]
pub fn ikl_lanes_ok(asked: bool, single_stream_only: bool, has_drafter: bool, drafter_lane_safe: bool) -> bool {
    ((asked) && ((((!(single_stream_only))) && ((((!(has_drafter))) || (drafter_lane_safe))))))
}

/// Whether any single-stream-only Inkling 2 calibration, debug, or tensor-dump mode is active.
#[inline]
pub fn ikl_single_stream_only(fp8_calibrate: bool, draft_fp8_calibrate: bool, step_prefill: bool, verify_check: u64, dump_on: bool, mtp_dump_on: bool) -> bool {
    ((fp8_calibrate) || (((draft_fp8_calibrate) || (((step_prefill) || ((((!(((verify_check) == (0_u64))))) || (((dump_on) || (mtp_dump_on))))))))))
}

/// Whether an Inkling 2 load has any drafter attached (`has_kind` or a non-`LdNone` `LaneDrafter`).
#[inline]
pub fn ikl_has_drafter(has_kind: bool, d: LaneDrafter) -> bool {
    ((has_kind) || ((!(ln_ld_is_none(d)))))
}

/// Whether an Inkling 2 drafter configuration has lane-safe batched graphs (checkpoint MTP with batched steps).
#[inline]
pub fn ikl_drafter_lane_safe(has_kind: bool, draft_kind: DraftKind, d: LaneDrafter) -> bool {
    match (has_kind, draft_kind, d) {
        (true, DraftKind::DkMtp, LaneDrafter::LdBatched) => true,
        (_, _, _) => false,
    }
}

/// Full Inkling 2 parallel-lane admission gate: checks `--moe-lanes` (`asked`), single-stream-only
/// calibration/debug modes, and drafter classification (`DraftKind` + `LaneDrafter`).
#[inline]
pub fn ikl_lanes_admit(asked: bool, fp8_calibrate: bool, draft_fp8_calibrate: bool, step_prefill: bool, verify_check: u64, dump_on: bool, mtp_dump_on: bool, has_kind: bool, draft_kind: DraftKind, d: LaneDrafter) -> bool {
    ikl_lanes_ok(asked, ikl_single_stream_only(fp8_calibrate, draft_fp8_calibrate, step_prefill, verify_check, dump_on, mtp_dump_on), ikl_has_drafter(has_kind, d), ikl_drafter_lane_safe(has_kind, draft_kind, d))
}

/// Whether the engine is poisoned after a post-error stream drain attempt (`drain_ok == False`
/// permanently poisons an engine instance until it is dropped).
#[inline]
pub fn ikl_poison_next(was_poisoned: bool, drain_ok: bool) -> bool {
    ((was_poisoned) || ((!(drain_ok))))
}

/// Whether `HpuDevice::drop` may free HBM allocations and destroy stream handles before releasing
/// and destroying the Synapse device context: only when every stream drained cleanly, no upper
/// layer flagged undrained state, and no EDMA transfer may still be active.
#[inline]
pub fn ikl_device_may_free(drained: bool, undrained: bool, edma_active: bool) -> bool {
    ((drained) && ((((!(undrained))) && ((!(edma_active))))))
}

/// Whether device teardown completed cleanly enough to hand back the card for reuse without
/// operator intervention: memory/streams were safe to free, NIC cores quiesced cleanly, and both
/// `synDeviceRelease` and `synDestroy` succeeded.
#[inline]
pub fn ikl_card_handoff_ok(drained: bool, undrained: bool, cores_quiet: bool, edma_active: bool, release_ok: bool, destroy_ok: bool) -> bool {
    ((ikl_device_may_free(drained, undrained, edma_active)) && (((cores_quiet) && (((release_ok) && (destroy_ok))))))
}

/// Effective device-free gate for card-queue unlock and stuck recheck: a recorded teardown failure
/// refuses automatic unlock even when the device probe reports free.
#[inline]
pub fn ikl_queue_unlock_ok(dev_free: bool, teardown_failed: bool) -> bool {
    ((dev_free) && ((!(teardown_failed))))
}

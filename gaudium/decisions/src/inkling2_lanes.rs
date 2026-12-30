//! Inkling 2 with several lanes: memory per lane, admission, and when the card may be handed on.

use crate::{DraftKind, LaneDrafter, ln_ld_is_none};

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
pub(crate) fn ikl_has_drafter(has_kind: bool, d: LaneDrafter) -> bool {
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

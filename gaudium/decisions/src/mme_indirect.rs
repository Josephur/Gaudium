//! Our firmware on the MME cores: when it may start, the state of a core, and the memory window it may touch.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmeStart {
    MmeRun,
    MmeBadImage,
}

/// Whether the MME Engine ARC firmware is staged for a process given `--mme-firmware <image>`.
/// Unlike NIC firmware, MME compute ARCs do not participate in the collective-communication
/// startup handshake, so only image container validation gates startup.
#[inline]
pub fn mme_start(image_ok: bool) -> MmeStart {
    match image_ok {
        true => MmeStart::MmeRun,
        false => MmeStart::MmeBadImage,
    }
}

#[inline]
pub fn mme_started(s: MmeStart) -> bool {
    match s {
        MmeStart::MmeRun => true,
        MmeStart::MmeBadImage => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmeCore {
    MmeOff,
    MmePassthrough,
    MmeActive,
    MmeStopped,
    MmeFailed,
    MmeLost,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmeEvent {
    MmeEvVerified,
    MmeEvActive,
    MmeEvPassthrough,
    MmeEvStop,
    MmeEvTrouble,
    MmeEvSilent,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmeAsk {
    MmeAskConfigure,
    MmeAskRestore,
}

/// One MME Engine ARC's host session. Starts `MmeOff` until DCCM verification succeeds
/// (`MmePassthrough`), toggles between `MmePassthrough` and `MmeActive` on acknowledged mode
/// writes, closes admission permanently via `MmeEvStop` only from `MmePassthrough` (entering
/// terminal quiet `MmeStopped`), and transitions permanently to `MmeFailed` (refused/faulted) or
/// `MmeLost` (timed out waiting for `ack_seq`, core may still be reading device memory).
#[inline]
pub fn mme_core_step(s: MmeCore, e: MmeEvent) -> MmeCore {
    match (s, e) {
        (MmeCore::MmeOff, MmeEvent::MmeEvVerified) => MmeCore::MmePassthrough,
        (MmeCore::MmeOff, _) => MmeCore::MmeOff,
        (MmeCore::MmePassthrough, MmeEvent::MmeEvActive) => MmeCore::MmeActive,
        (MmeCore::MmePassthrough, MmeEvent::MmeEvPassthrough) => MmeCore::MmePassthrough,
        (MmeCore::MmePassthrough, MmeEvent::MmeEvStop) => MmeCore::MmeStopped,
        (MmeCore::MmePassthrough, MmeEvent::MmeEvTrouble) => MmeCore::MmeFailed,
        (MmeCore::MmePassthrough, MmeEvent::MmeEvSilent) => MmeCore::MmeLost,
        (MmeCore::MmePassthrough, MmeEvent::MmeEvVerified) => MmeCore::MmePassthrough,
        (MmeCore::MmeActive, MmeEvent::MmeEvActive) => MmeCore::MmeActive,
        (MmeCore::MmeActive, MmeEvent::MmeEvPassthrough) => MmeCore::MmePassthrough,
        (MmeCore::MmeActive, MmeEvent::MmeEvStop) => MmeCore::MmeActive,
        (MmeCore::MmeActive, MmeEvent::MmeEvTrouble) => MmeCore::MmeFailed,
        (MmeCore::MmeActive, MmeEvent::MmeEvSilent) => MmeCore::MmeLost,
        (MmeCore::MmeActive, MmeEvent::MmeEvVerified) => MmeCore::MmeActive,
        (MmeCore::MmeStopped, _) => MmeCore::MmeStopped,
        (MmeCore::MmeFailed, _) => MmeCore::MmeFailed,
        (MmeCore::MmeLost, _) => MmeCore::MmeLost,
    }
}

/// Re-checking a silent core during device teardown: `quiet_confirmed` is True ONLY when the host
/// observes firmware halt (`STATE_FAULT`), an acknowledged passthrough restore, or a refused config
/// from prior passthrough. A late success ACK for an active indirect config is NOT quiet_confirmed.
/// Only confirmed quiescence settles `MmeLost` into `MmeFailed`; every other state stays unchanged.
#[inline]
pub fn mme_settle(s: MmeCore, quiet_confirmed: bool) -> MmeCore {
    match s {
        MmeCore::MmeLost => match quiet_confirmed {
        true => MmeCore::MmeFailed,
        false => MmeCore::MmeLost,
    },
        MmeCore::MmeOff => MmeCore::MmeOff,
        MmeCore::MmePassthrough => MmeCore::MmePassthrough,
        MmeCore::MmeActive => MmeCore::MmeActive,
        MmeCore::MmeStopped => MmeCore::MmeStopped,
        MmeCore::MmeFailed => MmeCore::MmeFailed,
    }
}

/// Whether the host may write a new configuration or passthrough restore to a core in state `s`.
#[inline]
pub fn mme_admits(s: MmeCore, k: MmeAsk) -> bool {
    match (s, k) {
        (MmeCore::MmePassthrough, MmeAsk::MmeAskConfigure) => true,
        (MmeCore::MmePassthrough, MmeAsk::MmeAskRestore) => true,
        (MmeCore::MmeActive, MmeAsk::MmeAskConfigure) => true,
        (MmeCore::MmeActive, MmeAsk::MmeAskRestore) => true,
        (MmeCore::MmeOff, _) => false,
        (MmeCore::MmeStopped, _) => false,
        (MmeCore::MmeFailed, _) => false,
        (MmeCore::MmeLost, _) => false,
    }
}

/// Whether the core is guaranteed not to dereference host-managed HBM indirect table/router
/// memory, so device teardown may safely free HBM allocations before `synDeviceRelease`.
#[inline]
pub fn mme_quiet(s: MmeCore) -> bool {
    match s {
        MmeCore::MmeOff => true,
        MmeCore::MmePassthrough => true,
        MmeCore::MmeStopped => true,
        MmeCore::MmeFailed => true,
        MmeCore::MmeActive => false,
        MmeCore::MmeLost => false,
    }
}

#[inline]
pub fn mme_quiet_evidence(faulted: bool, ack_matched: bool, ack_ok: bool, pending_active: bool, was_active: bool) -> bool {
    ((faulted) || (((ack_matched) && ((((((!(pending_active))) && (ack_ok))) || ((((!(ack_ok))) && ((!(was_active))))))))))
}

/// Overflow-free check that `count` entries of `elem_bytes` starting at byte offset `off` inside a
/// window of `win_size` bytes are non-empty, bounded by `max_count`, aligned to `align`, and fit
/// completely within `[0, win_size]`. Uses quotient comparison `count <= (win_size - off) / elem_bytes`
/// so emitted Rust contains zero checked-growth arithmetic.
#[inline]
pub fn mme_region_in_window(off: u64, count: u64, elem_bytes: u64, align: u64, max_count: u64, win_size: u64) -> bool {
    ((((((((count) > (0_u64))) && (((count) <= (max_count))))) && (((((elem_bytes) > (0_u64))) && (((align) > (0_u64))))))) && ((((((({ let __a = off; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((off) <= (win_size))))) && (((count) <= ({ let __a = (win_size).saturating_sub(off); let __b = elem_bytes; if __b == 0_u64 { 0_u64 } else { __a / __b } }))))))
}

/// Overflow-free check that two byte intervals `[a_off, a_off + a_len)` and `[b_off, b_off + b_len)`
/// inside the same window do not overlap.
#[inline]
pub fn mme_no_overlap(a_off: u64, a_len: u64, b_off: u64, b_len: u64) -> bool {
    ((((((a_off) <= (b_off))) && (((a_len) <= ((b_off).saturating_sub(a_off)))))) || (((((b_off) <= (a_off))) && (((b_len) <= ((a_off).saturating_sub(b_off)))))))
}

/// Check that an activation sequence interception range `[wd_start, wd_end)` is valid
/// (`wd_end == 0` means unbounded; otherwise `wd_start < wd_end`).
#[inline]
pub fn mme_wd_window_ok(wd_start: u64, wd_end: u64) -> bool {
    ((((wd_end) == (0_u64))) || (((wd_start) < (wd_end))))
}

/// Check that a Sync Manager SOB LBU address is 4-byte aligned and falls inside `[base, base + span)`.
#[inline]
pub fn mme_sob_in_range(addr: u64, base: u64, span: u64) -> bool {
    (((({ let __a = addr; let __b = 4_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((((base) <= (addr))) && ((((addr).saturating_sub(base)) < (span))))))
}

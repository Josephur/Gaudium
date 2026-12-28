//! Wave MME operand-A slot-order, W12 SRAM ring, and TPC anchor arity verification helpers.

use std::collections::HashSet;

use super::*;

/// Verifies that every slot `0..b` of one wave phase has a patch-point-resolved effective
/// operand-A address `(Section(sec), addr)` that matches on both engines and progresses by exact
/// `+expected_stride` from `expected_start` (when pinned across waves) or from slot 0's address.
/// Returns the verified `(sec, slot0_addr)` of this phase.
#[allow(clippy::too_many_arguments)]
pub(super) fn verify_wave_slot_order(
    operand_a_eng0: &[Option<(OperandASpace, u64)>],
    operand_a_eng1: &[Option<(OperandASpace, u64)>],
    li: usize,
    wi: usize,
    phase: &str,
    phase_start: usize,
    b: usize,
    expected_stride: u64,
    expected_start: Option<(u16, u64)>,
) -> Result<(u16, u64), String> {
    if expected_stride == 0 {
        return Err(format!(
            "layer {li} wave {wi} {phase}: expected operand-A stride must be nonzero"
        ));
    }
    let mut seen: HashSet<(u16, u64)> = HashSet::with_capacity(b);
    let mut first: Option<(u16, u64)> = None;
    let mut prev: Option<(u16, u64)> = None;
    for bi in 0..b {
        let idx = phase_start + bi;
        let a0 = operand_a_eng0.get(idx).copied().flatten().ok_or_else(|| {
            format!(
                "layer {li} wave {wi} {phase} slot {bi}: eng0 missing resolved operand-A address"
            )
        })?;
        let a1 = operand_a_eng1.get(idx).copied().flatten().ok_or_else(|| {
            format!(
                "layer {li} wave {wi} {phase} slot {bi}: eng1 missing resolved operand-A address"
            )
        })?;
        if a0 != a1 {
            return Err(format!(
                "layer {li} wave {wi} {phase} slot {bi}: eng0 operand-A {a0:?} != eng1 {a1:?}"
            ));
        }
        let (OperandASpace::Section(sec), addr) = a0 else {
            return Err(format!(
                "layer {li} wave {wi} {phase} slot {bi}: unpatched raw operand-A address {a0:?}"
            ));
        };
        let cur = (sec, addr);
        if !seen.insert(cur) {
            return Err(format!(
                "layer {li} wave {wi} {phase} slot {bi}: duplicate operand-A address (sec={sec}, addr={addr:#x})"
            ));
        }
        if bi == 0 {
            if let Some((want_sec, want_addr)) = expected_start {
                if sec != want_sec || addr != want_addr {
                    return Err(format!(
                        "layer {li} wave {wi} {phase} slot 0: operand-A (sec={sec}, addr={addr:#x}) != expected wave start (sec={want_sec}, addr={want_addr:#x})"
                    ));
                }
            }
            first = Some(cur);
        } else if let Some((psec, paddr)) = prev {
            if sec != psec {
                return Err(format!(
                    "layer {li} wave {wi} {phase} slot {bi}: operand-A section changed from {psec} to {sec} mid-wave"
                ));
            }
            let want = paddr.checked_add(expected_stride).ok_or_else(|| {
                format!("layer {li} wave {wi} {phase} slot {bi}: operand-A stride overflow")
            })?;
            if addr != want {
                return Err(format!(
                    "layer {li} wave {wi} {phase} slot {bi}: operand-A effective addr {addr:#x} != expected {want:#x} (prev {paddr:#x} + stride {expected_stride:#x})"
                ));
            }
        }
        prev = Some(cur);
    }
    first.ok_or_else(|| format!("layer {li} wave {wi} {phase}: empty wave"))
}

/// Verifies a Synapse SRAM-prefetched `W12` operand-A wave (e.g. `T = 2048, C = 128`, where eDMA
/// stages each `x2_s` slot into Gaudi 2's 48 MiB on-chip SRAM ring before `W12` executes):
/// - Both MME engines resolve to the exact same `OperandASpace::Raw(addr)` on every slot.
/// - Every slot `[addr, addr + expected_stride)` lies strictly inside Gaudi 2's 48 MiB SRAM
///   `[GAUDI2_SRAM_BASE, GAUDI2_SRAM_END)`.
/// - All `b` slot addresses in the wave are distinct (zero aliasing).
/// - Consecutive slots advance by exact `+expected_stride` with at most one wrap around the
///   48 MiB SRAM ring (`addr < prev`).
// TODO(rusty-bends-overhaul): prove `verify_wave_w12_sram_ring` rejects any address outside
// `[GAUDI2_SRAM_BASE, GAUDI2_SRAM_END)`, any duplicate slot, or >1 ring wrap.
pub(super) fn verify_wave_w12_sram_ring(
    operand_a_eng0: &[Option<(OperandASpace, u64)>],
    operand_a_eng1: &[Option<(OperandASpace, u64)>],
    li: usize,
    wi: usize,
    phase_start: usize,
    b: usize,
    expected_stride: u64,
) -> Result<(), String> {
    if expected_stride == 0 {
        return Err(format!(
            "layer {li} wave {wi} W12: expected SRAM operand-A stride must be nonzero"
        ));
    }
    let mut seen: HashSet<u64> = HashSet::with_capacity(b);
    let mut prev: Option<u64> = None;
    let mut wraps = 0usize;
    for bi in 0..b {
        let idx = phase_start + bi;
        let a0 = operand_a_eng0.get(idx).copied().flatten().ok_or_else(|| {
            format!("layer {li} wave {wi} W12 slot {bi}: eng0 missing resolved operand-A address")
        })?;
        let a1 = operand_a_eng1.get(idx).copied().flatten().ok_or_else(|| {
            format!("layer {li} wave {wi} W12 slot {bi}: eng1 missing resolved operand-A address")
        })?;
        if a0 != a1 {
            return Err(format!(
                "layer {li} wave {wi} W12 slot {bi}: eng0 operand-A {a0:?} != eng1 {a1:?}"
            ));
        }
        let (OperandASpace::Raw, addr) = a0 else {
            return Err(format!(
                "layer {li} wave {wi} W12 slot {bi}: mixed HBM/SRAM operand-A address {a0:?} mid-wave"
            ));
        };
        let end = addr.checked_add(expected_stride).ok_or_else(|| {
            format!(
                "layer {li} wave {wi} W12 slot {bi}: SRAM address {addr:#x} + stride {expected_stride:#x} overflow"
            )
        })?;
        if addr < GAUDI2_SRAM_BASE || end > GAUDI2_SRAM_END {
            return Err(format!(
                "layer {li} wave {wi} W12 slot {bi}: raw operand-A [{addr:#x}, {end:#x}) outside Gaudi 2 48 MiB SRAM [{GAUDI2_SRAM_BASE:#x}, {GAUDI2_SRAM_END:#x})"
            ));
        }
        if !seen.insert(addr) {
            return Err(format!(
                "layer {li} wave {wi} W12 slot {bi}: duplicate SRAM operand-A address {addr:#x}"
            ));
        }
        if let Some(paddr) = prev {
            let want = paddr.checked_add(expected_stride).ok_or_else(|| {
                format!("layer {li} wave {wi} W12 slot {bi}: SRAM stride overflow")
            })?;
            if addr != want {
                if wraps == 0 && addr < paddr {
                    wraps += 1;
                } else {
                    return Err(format!(
                        "layer {li} wave {wi} W12 slot {bi}: SRAM operand-A {addr:#x} != expected {want:#x} (wraps={wraps})"
                    ));
                }
            }
        }
        prev = Some(addr);
    }
    Ok(())
}

/// Validates that `ta` (already known to execute `role`'s exact trusted kernel `.text` digest)
/// has resolved effective addresses on `0..arity`, freshly writes every unanchored slot indicated
/// by `must_write_mask` (so an omitted write on an unanchored slot such as BF16 combine output `T4`
/// can never inherit a stale register like `mw_plan`'s `rtr_out`), and writes no slots past `arity`.
pub(super) fn check_tpc_role_arity(
    ta: &TpcActivationInfo,
    act_idx: usize,
    role: &str,
    arity: usize,
    must_write_mask: u8,
    ctx: &str,
) -> Result<(), String> {
    for ti in 0..arity {
        if ta.tensors[ti].resolved().is_none() {
            return Err(format!(
                "{ctx}: TPC {role} activation {act_idx} has unresolved/missing tensor T{ti} ({:?})",
                ta.tensors[ti]
            ));
        }
        if ((must_write_mask >> ti) & 1) != 0 && !ta.written_here[ti] {
            return Err(format!(
                "{ctx}: TPC {role} activation {act_idx} inherited unanchored tensor T{ti} ({:?}) without a fresh write",
                ta.tensors[ti]
            ));
        }
    }
    for ti in arity..TPC_TRACKED_TENSORS {
        if ta.written_here[ti] {
            return Err(format!(
                "{ctx}: TPC {role} activation {act_idx} unexpectedly wrote tensor T{ti} ({:?})",
                ta.tensors[ti]
            ));
        }
    }
    Ok(())
}

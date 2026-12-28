//! Which SRAM each phase of a block may use, checked before launch.

use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_proto::mem_map::{SRAM_BASE_ADDR, SRAM_SIZE};

/// Named transient SRAM phases inside one NemoChonk block. Ranges may be reused ACROSS distinct
/// phases (e.g. `MixerSparse` vs `ExpertV2`), while ANY overlapping ranges within the SAME phase
/// are refused fail-closed before launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SramPhase {
    /// Mixer phase (N3 DSA indexer + sparse attention, `0..46 MiB`).
    MixerSparse,
    /// FFN / MoE expert phase (N2 V2 FP8 SRAM-B banks, BF16 SRAM-B banks, or future V1+V3).
    ExpertMoe,
}

/// Named SRAM user within a NemoChonk block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ExpertSramUser {
    /// N3 DSA sparse arena (`[0..46 MiB)` in `SramPhase::MixerSparse`).
    SparseArena,
    /// V2 FP8-143 SRAM-B rotating bank 0 (`[0..bank_bytes)`, `<= 23 MiB` in `ExpertMoe`).
    V2Bank0,
    /// V2 FP8-143 SRAM-B rotating bank 1 (`[bank_bytes..2*bank_bytes)`, `<= 23 MiB` in `ExpertMoe`).
    V2Bank1,
    /// Future V1 `w1` SRAM scratch (`<= 7.5 MiB` in `ExpertMoe`).
    V1Weights,
    /// Future V3 `w2` sparse scratch (`<= 1 MiB` in `ExpertMoe`).
    V3Sparse,
    /// BF16 `CompactTrain` fallback rotating bank 0 (`<= 21 MiB` in `ExpertMoe`).
    Bf16Bank0,
    /// BF16 `CompactTrain` fallback rotating bank 1 (`<= 21 MiB` in `ExpertMoe`).
    Bf16Bank1,
}

/// One validated, aligned SRAM range reservation owned by `user` during `phase`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SramReservation {
    pub user: ExpertSramUser,
    pub phase: SramPhase,
    pub span: Span,
}

/// Single named transient SRAM map for NemoChonk experts and mixers.
///
/// Enforces fail-closed before launch:
/// 1. Every reservation lies inside `[SRAM_BASE_ADDR..SRAM_BASE_ADDR + SRAM_SIZE)` and the
///    declared arena span, is non-empty, and is 128-byte cache-line aligned.
/// 2. No two reservations within the SAME [`SramPhase`] overlap (refused before launch).
/// 3. Distinct phases (e.g. `MixerSparse` and `ExpertMoe`) safely reuse the same transient SRAM
///    with zero persistent bytes across phases.
// TODO(rusty-bends-overhaul): every reservation is 128B aligned inside arena and Gaudi 2 SRAM,
// and no two reservations in the same SramPhase overlap in physical SRAM bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertSramMap {
    arena: Span,
    entries: Vec<SramReservation>,
}

impl ExpertSramMap {
    /// Creates an empty SRAM map bounded by `arena`, validating Gaudi 2 SRAM bounds and alignment.
    pub fn new(arena: Span) -> Result<Self, String> {
        let addr = arena.address();
        let end = addr
            .checked_add(arena.bytes())
            .ok_or("ExpertSramMap arena address overflow")?;
        if addr < SRAM_BASE_ADDR || end > SRAM_BASE_ADDR + SRAM_SIZE {
            return Err(format!(
                "ExpertSramMap arena [{addr:#x}..{end:#x}) outside Gaudi 2 SRAM [{SRAM_BASE_ADDR:#x}..{:#x})",
                SRAM_BASE_ADDR + SRAM_SIZE
            ));
        }
        if !addr.is_multiple_of(CACHE_LINE) || arena.bytes() == 0 {
            return Err(format!(
                "ExpertSramMap arena {addr:#x} ({} B) must be non-empty and 128-byte aligned",
                arena.bytes()
            ));
        }
        Ok(Self { arena, entries: Vec::new() })
    }

    /// Reserves `[offset..offset + bytes)` inside `self.arena` for `user` during `phase`.
    /// Refuses out-of-bounds, unaligned, empty, or same-phase overlapping reservations.
    pub fn reserve(
        &mut self,
        user: ExpertSramUser,
        phase: SramPhase,
        offset: u64,
        bytes: u64,
    ) -> Result<Span, String> {
        if bytes == 0 || !offset.is_multiple_of(CACHE_LINE) || !bytes.is_multiple_of(CACHE_LINE) {
            return Err(format!(
                "ExpertSramMap({user:?}, {phase:?}): offset {offset} and bytes {bytes} must be positive multiples of {CACHE_LINE}"
            ));
        }
        let span = self.arena.subspan(offset, bytes).map_err(|e| {
            format!(
                "ExpertSramMap({user:?}, {phase:?}): [{offset}..{}) exceeds arena {} B: {e}",
                offset.saturating_add(bytes),
                self.arena.bytes()
            )
        })?;
        self.reserve_span(user, phase, span)?;
        Ok(span)
    }

    /// Reserves an explicit `span` for `user` during `phase`, refusing any overlap with an
    /// existing reservation in the SAME `phase`.
    pub fn reserve_span(
        &mut self,
        user: ExpertSramUser,
        phase: SramPhase,
        span: Span,
    ) -> Result<(), String> {
        if !self.arena.contains(span) || span.bytes() == 0 || !span.address().is_multiple_of(CACHE_LINE) {
            return Err(format!(
                "ExpertSramMap({user:?}, {phase:?}): span {span:?} outside arena or misaligned"
            ));
        }
        for existing in &self.entries {
            if existing.phase == phase && existing.span.overlaps(span) {
                return Err(format!(
                    "ExpertSramMap overlap in phase {phase:?}: {user:?} ({:#x}..{:#x}) overlaps {:?} ({:#x}..{:#x})",
                    span.address(),
                    span.address() + span.bytes(),
                    existing.user,
                    existing.span.address(),
                    existing.span.address() + existing.span.bytes(),
                ));
            }
        }
        self.entries.push(SramReservation { user, phase, span });
        Ok(())
    }

    pub fn entries(&self) -> &[SramReservation] {
        &self.entries
    }
}

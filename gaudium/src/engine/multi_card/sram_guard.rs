//! Shared model-agnostic on-die SRAM flight-overlap guard (`1..=8` cards, all Direct families).
//!
//! Pairs with intra-program named SRAM region checks to enforce the runtime half of SRAM safety:
//! **a stage's program must never be submitted while an earlier in-flight program on the same
//! card still holds an overlapping SRAM byte range**.
//!
//! Invariant: zero model-family names or fixed layer geometries appear in this module.

/// On-die SRAM capacity of an HL-225 device (48 MiB).
pub const DEVICE_SRAM_TOTAL_BYTES: u64 = 48 * 1024 * 1024;

/// Named byte slice `[start, start + bytes)` within a device's on-die SRAM.
// TODO(rusty-bends-overhaul): `bytes > 0`, `start + bytes <= DEVICE_SRAM_TOTAL_BYTES`, and
// `overlaps(a, b)` is symmetric and exact for half-open intervals `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SramRange {
    pub user: &'static str,
    pub start: u64,
    pub bytes: u64,
}

impl SramRange {
    pub fn new(user: &'static str, start: u64, bytes: u64) -> Result<Self, String> {
        if user.is_empty() {
            return Err("SRAM range requires a non-empty user name".into());
        }
        if bytes == 0 {
            return Err(format!("SRAM user '{user}' requires bytes > 0"));
        }
        let end = start
            .checked_add(bytes)
            .ok_or_else(|| format!("SRAM user '{user}' byte range overflows u64"))?;
        if end > DEVICE_SRAM_TOTAL_BYTES {
            return Err(format!(
                "SRAM user '{user}' [0x{start:x}..0x{end:x}) exceeds {DEVICE_SRAM_TOTAL_BYTES:#x} device SRAM"
            ));
        }
        Ok(Self { user, start, bytes })
    }

    /// Converts an absolute device SRAM address span into an arena-relative [`SramRange`].
    pub fn from_arena_span(
        user: &'static str,
        arena_base_addr: u64,
        span_addr: u64,
        span_bytes: u64,
    ) -> Result<Self, String> {
        let rel = span_addr.checked_sub(arena_base_addr).ok_or_else(|| {
            format!(
                "SRAM user '{user}' span 0x{span_addr:x} lies below SRAM arena base 0x{arena_base_addr:x}"
            )
        })?;
        Self::new(user, rel, span_bytes)
    }

    #[inline]
    pub const fn end(&self) -> u64 {
        self.start + self.bytes
    }

    #[inline]
    pub const fn overlaps(&self, other: &Self) -> bool {
        self.start < other.end() && other.start < self.end()
    }
}

/// Validates that no two named SRAM users overlap inside a single program.
pub fn validate_disjoint_ranges(program_name: &str, ranges: &[SramRange]) -> Result<(), String> {
    for (i, a) in ranges.iter().enumerate() {
        for b in &ranges[i + 1..] {
            if a.overlaps(b) {
                return Err(format!(
                    "intra-program SRAM overlap in '{program_name}': user '{}' [0x{:x}..0x{:x}) overlaps user '{}' [0x{:x}..0x{:x})",
                    a.user,
                    a.start,
                    a.end(),
                    b.user,
                    b.start,
                    b.end(),
                ));
            }
        }
    }
    Ok(())
}

/// Handle representing one currently in-flight program tracked by [`SramFlightGuard`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SramFlightTicket(u64);

#[derive(Clone, Debug)]
struct InFlightProgram {
    ticket: SramFlightTicket,
    program: String,
    ranges: Vec<SramRange>,
}

/// Per-card runtime submission guard ensuring no stage program is launched while an earlier
/// in-flight program using an overlapping SRAM range is still executing on the device.
// TODO(rusty-bends-overhaul): for every pair of active entries `(e1, e2)` in `in_flight`, every
// `r1 in e1.ranges` and `r2 in e2.ranges` satisfy `!r1.overlaps(r2)`.
#[derive(Debug, Default)]
pub struct SramFlightGuard {
    next_ticket: u64,
    in_flight: Vec<InFlightProgram>,
}

impl SramFlightGuard {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    pub fn is_idle(&self) -> bool {
        self.in_flight.is_empty()
    }

    /// Registers `program_name` with its claimed SRAM `ranges` before submitting to hardware.
    ///
    /// Fails closed (before launch) if:
    /// 1. Two ranges inside `ranges` overlap each other, OR
    /// 2. Any range in `ranges` overlaps any currently in-flight program's SRAM range.
    pub fn begin_submit(
        &mut self,
        program_name: impl Into<String>,
        ranges: &[SramRange],
    ) -> Result<SramFlightTicket, String> {
        let name = program_name.into();
        validate_disjoint_ranges(&name, ranges)?;
        for active in &self.in_flight {
            for held in &active.ranges {
                for want in ranges {
                    if held.overlaps(want) {
                        return Err(format!(
                            "SRAM overlap refused before launch: program '{name}' user '{}' [0x{:x}..0x{:x}) overlaps in-flight program '{}' (ticket #{}) user '{}' [0x{:x}..0x{:x}); drain earlier program before submitting",
                            want.user,
                            want.start,
                            want.end(),
                            active.program,
                            active.ticket.0,
                            held.user,
                            held.start,
                            held.end(),
                        ));
                    }
                }
            }
        }
        self.next_ticket = self.next_ticket.saturating_add(1);
        let ticket = SramFlightTicket(self.next_ticket);
        self.in_flight.push(InFlightProgram {
            ticket,
            program: name,
            ranges: ranges.to_vec(),
        });
        Ok(ticket)
    }

    /// Marks `ticket` drained after the device stream finishes executing that program.
    pub fn mark_drained(&mut self, ticket: SramFlightTicket) -> Result<(), String> {
        if let Some(pos) = self.in_flight.iter().position(|e| e.ticket == ticket) {
            self.in_flight.swap_remove(pos);
            Ok(())
        } else {
            Err(format!(
                "SRAM flight guard: unknown or already-drained ticket #{}",
                ticket.0
            ))
        }
    }

    /// Marks every tracked program drained after an explicit full-stream device drain or teardown.
    pub fn mark_all_drained(&mut self) {
        self.in_flight.clear();
    }

    /// Synchronous helper for device calls that launch and drain before returning (such as
    /// `run_sequence` / `run_sequence_streamed`): refuses overlapping launches before execution
    /// and releases the SRAM lease once drained.
    pub fn run_drained<T, E: std::fmt::Display>(
        &mut self,
        program_name: &str,
        ranges: &[SramRange],
        launch_and_drain: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, String> {
        let ticket = self.begin_submit(program_name, ranges)?;
        let res = launch_and_drain();
        let _ = self.mark_drained(ticket);
        res.map_err(|e| format!("{program_name}: {e}"))
    }
}

/// Static description of one step in a multi-program stage launch sequence.
pub struct SramSequenceStep<'a> {
    pub program: &'a str,
    pub ranges: &'a [SramRange],
    /// `true` iff the device stream drains completely before the next step starts.
    pub drains_before_next: bool,
}

/// Validates an entire sequence of stage programs against [`SramFlightGuard`] rules before launch.
///
/// Adjacent programs may reuse overlapping SRAM ranges **only** when `drains_before_next == true`
/// between them; un-drained / overlapped submissions may proceed only on strictly disjoint ranges.
pub fn validate_sequence_plan(steps: &[SramSequenceStep<'_>]) -> Result<(), String> {
    let mut guard = SramFlightGuard::new();
    for step in steps {
        let _ticket = guard.begin_submit(step.program, step.ranges)?;
        if step.drains_before_next {
            guard.mark_all_drained();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1024 * 1024;

    #[test]
    fn refuses_overlapping_submit_while_earlier_program_still_in_flight() {
        let sparse_46m = SramRange::new("sparse_arena", 0, 46 * MIB).unwrap();
        let banks_42m = SramRange::new("expert_banks", 0, 42 * MIB).unwrap();

        let mut guard = SramFlightGuard::new();
        let t0 = guard.begin_submit("stage_sparse_phase", &[sparse_46m]).unwrap();
        assert_eq!(guard.in_flight_count(), 1);

        // Sending an overlapping SRAM program while `t0` is still running MUST fail closed!
        let err = guard
            .begin_submit("stage_expert_phase", &[banks_42m])
            .unwrap_err();
        assert!(err.contains("SRAM overlap refused before launch"), "{err}");
        assert!(err.contains("stage_sparse_phase"), "{err}");
        assert!(err.contains("stage_expert_phase"), "{err}");
        assert!(err.contains("sparse_arena") && err.contains("expert_banks"), "{err}");

        // Once the earlier program drains, submitting the overlapping range succeeds cleanly.
        guard.mark_drained(t0).unwrap();
        assert!(guard.is_idle());
        let t1 = guard.begin_submit("stage_expert_phase", &[banks_42m]).unwrap();
        guard.mark_drained(t1).unwrap();
        assert!(guard.is_idle());
    }

    #[test]
    fn allows_disjoint_sram_ranges_in_flight_and_refuses_intra_program_overlap() {
        let rows_8m = SramRange::new("input_rows", 0, 8 * MIB).unwrap();
        let aux_1m = SramRange::new("sparse_aux", 46 * MIB, MIB).unwrap();
        let overlap_42m = SramRange::new("expert_banks", 0, 42 * MIB).unwrap();

        let mut guard = SramFlightGuard::new();
        let t0 = guard.begin_submit("prog_a", &[rows_8m]).unwrap();
        // Strictly disjoint [46..47 MiB) may execute concurrently with [0..8 MiB).
        let t1 = guard.begin_submit("prog_b", &[aux_1m]).unwrap();
        assert_eq!(guard.in_flight_count(), 2);

        // Intra-program overlap is also refused before launch.
        let err = guard
            .begin_submit("prog_bad", &[rows_8m, overlap_42m])
            .unwrap_err();
        assert!(err.contains("intra-program SRAM overlap"), "{err}");

        guard.mark_drained(t0).unwrap();
        guard.mark_drained(t1).unwrap();
        assert!(guard.is_idle());
    }

    #[test]
    fn sequence_plan_requires_drain_barrier_between_reused_sram_ranges() {
        let sparse = [SramRange::new("sparse_arena", 0, 46 * MIB).unwrap()];
        let banks = [SramRange::new("expert_banks", 0, 42 * MIB).unwrap()];
        let disjoint = [SramRange::new("aux_tail", 46 * MIB, 2 * MIB).unwrap()];

        // Drained boundary between sparse and expert phases is valid.
        validate_sequence_plan(&[
            SramSequenceStep { program: "sparse", ranges: &sparse, drains_before_next: true },
            SramSequenceStep { program: "expert", ranges: &banks, drains_before_next: true },
        ])
        .unwrap();

        // Missing drain boundary between overlapping SRAM phases MUST be refused!
        let err = validate_sequence_plan(&[
            SramSequenceStep { program: "sparse", ranges: &sparse, drains_before_next: false },
            SramSequenceStep { program: "expert", ranges: &banks, drains_before_next: true },
        ])
        .unwrap_err();
        assert!(err.contains("SRAM overlap refused before launch"), "{err}");

        // Missing drain boundary between strictly disjoint SRAM ranges is allowed.
        validate_sequence_plan(&[
            SramSequenceStep { program: "sparse", ranges: &sparse, drains_before_next: false },
            SramSequenceStep { program: "tail", ranges: &disjoint, drains_before_next: true },
        ])
        .unwrap();
    }

    #[test]
    fn rejects_out_of_bounds_sram_ranges_and_double_drain() {
        assert!(SramRange::new("too_big", 46 * MIB, 3 * MIB).is_err());
        assert!(SramRange::new("zero", 0, 0).is_err());
        assert!(SramRange::from_arena_span("underflow", 0x1000, 0x800, 64).is_err());

        let r = SramRange::new("user_a", 0, MIB).unwrap();
        let mut guard = SramFlightGuard::new();
        let t = guard.begin_submit("p", &[r]).unwrap();
        guard.mark_drained(t).unwrap();
        assert!(guard.mark_drained(t).is_err());
    }
}

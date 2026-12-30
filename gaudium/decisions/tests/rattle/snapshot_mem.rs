//! Rows of a cache and windows for kernels (`kv_cache`, `hbm_budget`). What else `snapshot_mem` decides is compared in
//! `gaudium-base`.
use super::{alike, near, num, Reached};
use gaudium_both::both::Dice;
use gaudium_decisions as v;
use gaudium_rattle::safety::snapshot_mem as mem;

#[test]
fn rows_and_kernel_windows_are_the_same() {
    let (mut d, mut seen) = (Dice(0x5ba7), Reached::default());
    for _ in 0..100_000 {
        let (start, count, row) = (num(&mut d), num(&mut d), num(&mut d));
        let bytes = near(&mut d, start.wrapping_add(count).wrapping_mul(row));
        let span = alike(|| v::kv_rows_span(start, count, row, bytes).ok(), || mem::rows_span(start, count, row, bytes));
        seen.note("rows inside their buffer", span.is_some());
        seen.note("rows refused", span.is_none());

        let (control, slots) = (if d.below(3) == 0 { num(&mut d) } else { d.below(1 << 15) as u64 }, d.below(4000) as u64);
        let kept = control.saturating_add(control / 2).max(v::MIN_CMD_RESERVE_PAGES);
        let total = near(&mut d, kept.wrapping_add(slots * v::CODE_WINDOW_PAGES));
        let left = alike(|| v::code_slots_left(total, control), || mem::code_slots_left(total, control));
        seen.note("kernels that fit", left > 0);
        seen.note("a pool that is full", left == 0);
    }
    seen.each_at_least(5_000);
}

#[test]
fn append_only_rows_keep_their_error_reasons() {
    for (start, count, row, bytes, reason) in [
        (u64::MAX, 1, 2, u64::MAX, "append-only slice offset overflow"),
        (0, u64::MAX, 2, u64::MAX, "append-only slice length overflow"),
        (u64::MAX, 1, 1, u64::MAX, "append-only slice exceeds cache buffer"),
        (0, 1, 0, 0, "append-only slice exceeds cache buffer"),
    ] {
        assert_eq!(v::kv_rows_span(start, count, row, bytes), Err(reason));
        assert_eq!(mem::rows_span(start, count, row, bytes), None);
    }
}

//! Shared context-budget split decision across served slots.
//!
//! One slot (`slots <= 1`) keeps the whole budget. Several slots split it evenly in whole K/V
//! chunks (`chunk` tokens) without exceeding `total`, and suggested budgets (`above`, `min_budget`)
//! are emitted only when representable in `u64`.
//!
//! With `--features rattle`, `gaudium_rattle::safety::ctx_budget` (`rt/src/safety/ctx_budget.rt`)
//! runs alongside the comparable Rust control through [`crate::both`] (`GAUDIUM_RATTLE=rattle|rust|both`).

/// Arithmetic outcome of splitting `total` tokens across `slots` in whole chunks of `chunk`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CtxSplit {
    /// Single slot (`slots <= 1`): keeps the whole budget.
    Single { per_slot: u64 },
    /// Multiple slots (`slots > 1`), exact whole-chunk division (`per_slot * slots == total`).
    Exact { per_slot: u64, used: u64 },
    /// Multiple slots (`slots > 1`), rounded down to whole chunks (`used < total`).
    /// `above` is `Some(used + slots * chunk)` when that fits in `u64`, otherwise `None`.
    Uneven {
        per_slot: u64,
        used: u64,
        unused: u64,
        above: Option<u64>,
    },
    /// Multiple slots (`slots > 1`), `total < slots * chunk`.
    /// `min_budget` is `Some(slots * chunk)` when that fits in `u64`, otherwise `None`.
    TooSmall { min_budget: Option<u64> },
    /// Multiple slots (`slots > 1`) with `chunk == 0`.
    InvalidChunk,
}

/// Splits `total` tokens across `slots` in whole chunks of `chunk`.
// TODO(rusty-bends-overhaul): slots <= 1 => Single { per_slot: total };
// slots > 1 && chunk > 0 && total >= slots * chunk => per_slot > 0, per_slot % chunk == 0,
// used == per_slot * slots <= total < (per_slot + chunk) * slots, and any suggested above equals
// used + slots * chunk <= u64::MAX; slots > 1 && chunk > 0 && total < slots * chunk => TooSmall
// with min_budget == slots * chunk when representable in u64, else None.
#[cfg_attr(feature = "rattle", track_caller)]
pub fn split_ctx_budget(total: u64, slots: u64, chunk: u64) -> CtxSplit {
    #[cfg(feature = "rattle")]
    return in_rattle::split_ctx_budget(total, slots, chunk);
    #[cfg(not(feature = "rattle"))]
    split_ctx_budget_in_rust(total, slots, chunk)
}

/// [`split_ctx_budget`] in Rust alone (comparable control).
#[doc(hidden)]
pub fn split_ctx_budget_in_rust(total: u64, slots: u64, chunk: u64) -> CtxSplit {
    if slots <= 1 {
        return CtxSplit::Single { per_slot: total };
    }
    if chunk == 0 {
        return CtxSplit::InvalidChunk;
    }
    let chunks = (total / slots) / chunk;
    if chunks == 0 {
        return CtxSplit::TooSmall {
            min_budget: slots.checked_mul(chunk),
        };
    }
    let per_slot = chunks * chunk;
    let used = per_slot * slots;
    let unused = total - used;
    if unused == 0 {
        CtxSplit::Exact { per_slot, used }
    } else {
        let above = slots
            .checked_mul(chunk)
            .and_then(|step| used.checked_add(step));
        CtxSplit::Uneven {
            per_slot,
            used,
            unused,
            above,
        }
    }
}

#[cfg(feature = "rattle")]
pub use in_rattle::split_ctx_budget_in_rattle;

#[cfg(feature = "rattle")]
mod in_rattle {
    use super::*;
    use crate::both::{self, Part, Same};
    use gaudium_rattle::safety::ctx_budget as rattle;

    /// [`split_ctx_budget`] by the proved OpenRattle library alone.
    #[doc(hidden)]
    pub fn split_ctx_budget_in_rattle(total: u64, slots: u64, chunk: u64) -> CtxSplit {
        let s = rattle::split(total, slots, chunk);
        match s.status {
            0 => CtxSplit::Single { per_slot: s.per_slot },
            1 => CtxSplit::Exact { per_slot: s.per_slot, used: s.used },
            2 => CtxSplit::Uneven {
                per_slot: s.per_slot,
                used: s.used,
                unused: s.unused,
                above: s.has_above.then_some(s.above),
            },
            3 => CtxSplit::TooSmall {
                min_budget: s.has_min_budget.then_some(s.min_budget),
            },
            _ => CtxSplit::InvalidChunk,
        }
    }

    #[track_caller]
    pub(super) fn split_ctx_budget(total: u64, slots: u64, chunk: u64) -> CtxSplit {
        both::run(
            Part::SafetyCore,
            24,
            || Same(split_ctx_budget_in_rust(total, slots, chunk)),
            || Same(split_ctx_budget_in_rattle(total, slots, chunk)),
        )
        .0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KV: u64 = 4096;

    fn check_invariants(total: u64, slots: u64, chunk: u64, got: CtxSplit) {
        let t = u128::from(total);
        let s = u128::from(slots);
        let c = u128::from(chunk);
        match got {
            CtxSplit::Single { per_slot } => {
                assert!(slots <= 1, "Single for slots={slots}");
                assert_eq!(per_slot, total);
            }
            CtxSplit::InvalidChunk => {
                assert!(slots > 1 && chunk == 0);
            }
            CtxSplit::TooSmall { min_budget } => {
                assert!(slots > 1 && chunk > 0);
                let need = s * c;
                assert!(t < need, "TooSmall when {total} >= {slots}*{chunk}");
                if need <= u128::from(u64::MAX) {
                    assert_eq!(min_budget, Some(need as u64));
                    assert!(min_budget.unwrap() > total);
                } else {
                    assert_eq!(min_budget, None);
                }
            }
            CtxSplit::Exact { per_slot, used } => {
                assert!(slots > 1 && chunk > 0);
                assert!(per_slot > 0 && per_slot % chunk == 0);
                assert_eq!(u128::from(per_slot) * s, t);
                assert_eq!(used, total);
            }
            CtxSplit::Uneven { per_slot, used, unused, above } => {
                assert!(slots > 1 && chunk > 0);
                assert!(per_slot > 0 && per_slot % chunk == 0);
                assert_eq!(u128::from(per_slot) * s, u128::from(used));
                assert!(used < total);
                assert_eq!(u128::from(used) + u128::from(unused), t);
                assert!(unused > 0 && u128::from(unused) < s * c);
                let next = (u128::from(per_slot) + c) * s;
                assert!(next > t);
                assert_eq!(next, u128::from(used) + s * c);
                if next <= u128::from(u64::MAX) {
                    assert_eq!(above, Some(next as u64));
                    assert!(above.unwrap() > total);
                } else {
                    assert_eq!(above, None);
                }
            }
        }
    }

    #[test]
    fn boundary_and_overflow_cases_preserve_invariants_without_wrapping() {
        let max_slots_for_kv = u64::MAX / KV;
        let cases = [
            // Single-slot & zero-slot semantics (including zero total and zero chunk).
            (0, 0, KV),
            (0, 1, KV),
            (0, 1, 0),
            (5000, 1, KV),
            (u64::MAX, 0, KV),
            (u64::MAX, 1, KV),
            (u64::MAX, 1, 0),
            // Zero chunk with multiple slots.
            (0, 2, 0),
            (16_384, 4, 0),
            (u64::MAX, u64::MAX, 0),
            // Zero total with multiple slots.
            (0, 2, KV),
            (0, max_slots_for_kv, KV),
            (0, max_slots_for_kv + 1, KV),
            (0, u64::MAX, KV),
            // Issue #942 uneven upper-bound overflow near u64::MAX.
            (u64::MAX, 2, KV),
            (u64::MAX - 1, 2, KV),
            (u64::MAX, 3, KV),
            (u64::MAX, 4, KV),
            (u64::MAX, 64, KV),
            // Largest exact split for 2 slots of KV_CHUNK: 2 * ((u64::MAX / 2 / KV) * KV) = u64::MAX - 8191.
            (u64::MAX - 8191, 2, KV),
            (u64::MAX - 8192, 2, KV),
            // Exact boundary where `above` still fits vs overflows by 1.
            (u64::MAX - 8191 - 1, 2, KV),
            // Issue #942 minimum-budget overflow for extreme slot counts.
            (8192, max_slots_for_kv, KV),
            (8192, max_slots_for_kv + 1, KV),
            (u64::MAX, max_slots_for_kv, KV),
            (u64::MAX, max_slots_for_kv + 1, KV),
            (u64::MAX, u64::MAX, KV),
            (u64::MAX, u64::MAX, 1),
            (u64::MAX - 1, u64::MAX, 1),
            (u64::MAX, 2, u64::MAX),
            (u64::MAX, 2, (u64::MAX / 2) + 1),
            (u64::MAX, 2, u64::MAX / 2),
        ];

        for (total, slots, chunk) in cases {
            let got = split_ctx_budget(total, slots, chunk);
            assert_eq!(got, split_ctx_budget_in_rust(total, slots, chunk), "{total}/{slots}/{chunk}");
            check_invariants(total, slots, chunk, got);
        }

        // Exact targeted checks for the two overflow bugs reported in #942.
        let near_max = split_ctx_budget(u64::MAX, 2, KV);
        assert_eq!(
            near_max,
            CtxSplit::Uneven {
                per_slot: (u64::MAX / 2 / KV) * KV,
                used: u64::MAX - 8191,
                unused: 8191,
                above: None,
            }
        );
        // Just below the largest exact 2-slot budget: `above` fits at u64::MAX - 8191.
        assert_eq!(
            split_ctx_budget(u64::MAX - 8192, 2, KV),
            CtxSplit::Uneven {
                per_slot: ((u64::MAX - 8192) / 2 / KV) * KV,
                used: u64::MAX - 8191 - 8192,
                unused: 8191,
                above: Some(u64::MAX - 8191),
            }
        );
        // Extreme slot counts: representable vs unrepresentable minimum budget.
        assert_eq!(
            split_ctx_budget(8192, max_slots_for_kv, KV),
            CtxSplit::TooSmall { min_budget: Some(max_slots_for_kv * KV) }
        );
        assert_eq!(
            split_ctx_budget(8192, max_slots_for_kv + 1, KV),
            CtxSplit::TooSmall { min_budget: None }
        );
        assert_eq!(
            split_ctx_budget(u64::MAX, max_slots_for_kv + 1, KV),
            CtxSplit::TooSmall { min_budget: None }
        );
    }

    #[test]
    fn differential_randomized_cases_match_control_and_invariants() {
        let mut s = 0x9420_c7ab_1234_5678u64;
        let mut next = || {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (s ^ (s >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let max_slots_kv = u64::MAX / KV;
        for _ in 0..4000 {
            let chunk = match next() % 8 {
                0 => 0,
                1 => 1,
                2..=5 => KV,
                6 => u64::MAX,
                _ => (next() % 131_072).max(1),
            };
            let slots = match next() % 8 {
                0 => 0,
                1 => 1,
                2 => 2,
                3 => 2 + (next() % 64),
                4 => max_slots_kv.saturating_sub(2) + (next() % 5),
                5 => u64::MAX - (next() % 4),
                _ => next(),
            };
            let total = match next() % 8 {
                0 => 0,
                1 => u64::MAX - (next() % 16_384),
                2 => (next() % 256).saturating_mul(KV),
                3 => (next() % 256).saturating_mul(KV).saturating_add(next() % KV),
                4 => slots.saturating_mul(chunk).saturating_sub(1),
                5 => slots.saturating_mul(chunk),
                _ => next(),
            };
            let rust = split_ctx_budget_in_rust(total, slots, chunk);
            let got = split_ctx_budget(total, slots, chunk);
            assert_eq!(got, rust, "{total}/{slots}/{chunk}");
            check_invariants(total, slots, chunk, got);
            #[cfg(feature = "rattle")]
            {
                let rt = split_ctx_budget_in_rattle(total, slots, chunk);
                assert_eq!(rt, rust, "rattle != rust for {total}/{slots}/{chunk}");
            }
        }
    }

    #[cfg(feature = "rattle")]
    #[test]
    fn rust_and_rattle_agree_via_both_compare() {
        use crate::both::{compare, Part, Same};
        let max_slots_kv = u64::MAX / KV;
        for (total, slots, chunk) in [
            (0, 0, KV),
            (0, 1, KV),
            (5000, 1, KV),
            (1_048_576, 4, KV),
            (1_000_000, 3, KV),
            (8192, 4, KV),
            (8192, 4, 0),
            (u64::MAX, 2, KV),
            (u64::MAX - 8191, 2, KV),
            (u64::MAX - 8192, 2, KV),
            (8192, max_slots_kv, KV),
            (8192, max_slots_kv + 1, KV),
            (u64::MAX, u64::MAX, KV),
        ] {
            let r = compare(
                Part::SafetyCore,
                24,
                || Same(split_ctx_budget_in_rust(total, slots, chunk)),
                || Same(split_ctx_budget_in_rattle(total, slots, chunk)),
            )
            .0
            .0;
            check_invariants(total, slots, chunk, r);
        }
    }
}

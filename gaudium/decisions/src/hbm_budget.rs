//! Whether a load fits in the card's memory, and the ledger of what each category uses.
//!
//! What `crate::with_rattle` asks has a proved twin in `gaudium/rattle/rt/src/safety/snapshot_mem.rt`, the slots in
//! `snapshot_slots.rt`. The proof covers those, and `tests/rattle/snapshot_mem.rs` compares the ledger and the fit.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HbmCat {
    CatWeights,
    CatKv,
    CatCheckpoints,
    CatScratch,
    CatOther,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HbmLedger {
    HbmLedger(u64, u64, u64, u64, u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HbmFit {
    HbmFits(u64),
    HbmShort(u64),
}

/// Usable HBM: total - (driver_base + spare), saturating safely at 0 (no underflow).
#[inline]
pub fn hbm_usable(total: u64, driver_base: u64, spare: u64) -> u64 {
    // TODO(proof #1217): what is usable is at most the total, and with the driver's share and the spare it is the total again, or nothing is usable.
    #[cfg(feature = "rattle")]
    return crate::with_rattle::hbm_usable(total, driver_base, spare);
    #[cfg(not(feature = "rattle"))]
    hbm_usable_in_rust(total, driver_base, spare)
}

/// `hbm_usable` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
#[doc(hidden)]
#[inline]
pub fn hbm_usable_in_rust(total: u64, driver_base: u64, spare: u64) -> u64 {
    (total).saturating_sub((driver_base).checked_add(spare).expect("a number past 64 bits"))
}

#[inline]
pub(crate) fn hbm_check_fit_if(planned: u64, usable: u64, fits: bool) -> HbmFit {
    match fits {
        true => HbmFit::HbmFits((usable).saturating_sub(planned)),
        false => HbmFit::HbmShort((planned).saturating_sub(usable)),
    }
}

#[inline]
pub fn hbm_check_fit(planned: u64, usable: u64) -> HbmFit {
    // TODO(proof #1217): a plan has a margin or a shortfall, never both: planned + margin = usable, or usable + shortfall = planned with a shortfall above 0.
    #[cfg(feature = "rattle")]
    return crate::with_rattle::hbm_check_fit(planned, usable);
    #[cfg(not(feature = "rattle"))]
    hbm_check_fit_in_rust(planned, usable)
}

/// `hbm_check_fit` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
#[doc(hidden)]
#[inline]
pub fn hbm_check_fit_in_rust(planned: u64, usable: u64) -> HbmFit {
    hbm_check_fit_if(planned, usable, ((planned) <= (usable)))
}

#[inline]
pub fn hbm_fit_ok(f: HbmFit) -> bool {
    #[cfg(feature = "rattle")]
    return crate::with_rattle::hbm_fit_ok(f);
    #[cfg(not(feature = "rattle"))]
    hbm_fit_ok_in_rust(f)
}

/// `hbm_fit_ok` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
#[doc(hidden)]
#[inline]
pub fn hbm_fit_ok_in_rust(f: HbmFit) -> bool {
    match f {
        HbmFit::HbmFits(_) => true,
        HbmFit::HbmShort(_) => false,
    }
}

/// Reconstruct exact conservation across fit/shortfall:
///   HbmFits{m}  => planned + m == usable
///   HbmShort{s} => usable + s == planned
#[inline]
pub fn hbm_fit_reconstruct_lhs(f: HbmFit, planned: u64, usable: u64) -> u64 {
    #[cfg(feature = "rattle")]
    return crate::with_rattle::hbm_fit_reconstruct_lhs(f, planned, usable);
    #[cfg(not(feature = "rattle"))]
    hbm_fit_reconstruct_lhs_in_rust(f, planned, usable)
}

/// `hbm_fit_reconstruct_lhs` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
#[doc(hidden)]
#[inline]
pub fn hbm_fit_reconstruct_lhs_in_rust(f: HbmFit, planned: u64, usable: u64) -> u64 {
    match f {
        HbmFit::HbmFits(m) => (planned).checked_add(m).expect("a number past 64 bits"),
        HbmFit::HbmShort(s) => (usable).checked_add(s).expect("a number past 64 bits"),
    }
}

#[inline]
pub fn hbm_fit_reconstruct_rhs(f: HbmFit, planned: u64, usable: u64) -> u64 {
    #[cfg(feature = "rattle")]
    return crate::with_rattle::hbm_fit_reconstruct_rhs(f, planned, usable);
    #[cfg(not(feature = "rattle"))]
    hbm_fit_reconstruct_rhs_in_rust(f, planned, usable)
}

/// `hbm_fit_reconstruct_rhs` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
#[doc(hidden)]
#[inline]
pub fn hbm_fit_reconstruct_rhs_in_rust(f: HbmFit, planned: u64, usable: u64) -> u64 {
    match f {
        HbmFit::HbmFits(_) => usable,
        HbmFit::HbmShort(_) => planned,
    }
}

#[inline]
pub fn hbm_ledger_empty() -> HbmLedger {
    #[cfg(feature = "rattle")]
    return crate::with_rattle::hbm_ledger_empty();
    #[cfg(not(feature = "rattle"))]
    hbm_ledger_empty_in_rust()
}

/// `hbm_ledger_empty` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
#[doc(hidden)]
#[inline]
pub fn hbm_ledger_empty_in_rust() -> HbmLedger {
    HbmLedger::HbmLedger(0_u64, 0_u64, 0_u64, 0_u64, 0_u64)
}

#[inline]
pub fn hbm_ledger_add(l: HbmLedger, cat: HbmCat, bytes: u64) -> HbmLedger {
    #[cfg(feature = "rattle")]
    return crate::with_rattle::hbm_ledger_add(l, cat, bytes);
    #[cfg(not(feature = "rattle"))]
    hbm_ledger_add_in_rust(l, cat, bytes)
}

/// `hbm_ledger_add` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
#[doc(hidden)]
#[inline]
pub fn hbm_ledger_add_in_rust(l: HbmLedger, cat: HbmCat, bytes: u64) -> HbmLedger {
    match l {
        HbmLedger::HbmLedger(w, kv, ck, sc, ot) => match cat {
        HbmCat::CatWeights => HbmLedger::HbmLedger((w).checked_add(bytes).expect("a number past 64 bits"), kv, ck, sc, ot),
        HbmCat::CatKv => HbmLedger::HbmLedger(w, (kv).checked_add(bytes).expect("a number past 64 bits"), ck, sc, ot),
        HbmCat::CatCheckpoints => HbmLedger::HbmLedger(w, kv, (ck).checked_add(bytes).expect("a number past 64 bits"), sc, ot),
        HbmCat::CatScratch => HbmLedger::HbmLedger(w, kv, ck, (sc).checked_add(bytes).expect("a number past 64 bits"), ot),
        HbmCat::CatOther => HbmLedger::HbmLedger(w, kv, ck, sc, (ot).checked_add(bytes).expect("a number past 64 bits")),
    },
    }
}

#[inline]
pub fn hbm_ledger_total(l: HbmLedger) -> u64 {
    match l {
        HbmLedger::HbmLedger(w, kv, ck, sc, ot) => (w).checked_add((kv).checked_add((ck).checked_add((sc).checked_add(ot).expect("a number past 64 bits")).expect("a number past 64 bits")).expect("a number past 64 bits")).expect("a number past 64 bits"),
    }
}

#[inline]
pub fn hbm_ledger_matches(l: HbmLedger, w: u64, kv: u64, ck: u64, sc: u64, ot: u64) -> bool {
    #[cfg(feature = "rattle")]
    return crate::with_rattle::hbm_ledger_matches(l, w, kv, ck, sc, ot);
    #[cfg(not(feature = "rattle"))]
    hbm_ledger_matches_in_rust(l, w, kv, ck, sc, ot)
}

/// `hbm_ledger_matches` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
#[doc(hidden)]
#[inline]
pub fn hbm_ledger_matches_in_rust(l: HbmLedger, w: u64, kv: u64, ck: u64, sc: u64, ot: u64) -> bool {
    match l {
        HbmLedger::HbmLedger(lw, lkv, lck, lsc, lot) => ((((lw) == (w))) && (((((lkv) == (kv))) && (((((lck) == (ck))) && (((((lsc) == (sc))) && (((lot) == (ot)))))))))),
    }
}

/// Context ALWAYS comes before prefix-reuse snapshot slots.
#[inline]
pub(crate) fn hbm_grant_prefix_if(req_slots: u64, slot_bytes: u64, base_planned: u64, usable: u64, refuse: bool) -> u64 {
    match refuse {
        true => 0_u64,
        false => (req_slots).min({ let __a = (usable).saturating_sub(base_planned); let __b = slot_bytes; if __b == 0_u64 { 0_u64 } else { __a / __b } }),
    }
}

#[inline]
pub fn hbm_grant_prefix_slots(req_slots: u64, slot_bytes: u64, base_planned: u64, usable: u64) -> u64 {
    // TODO(proof #1217): no more slots than asked for, all of them beside the plan in what is usable, and one more would not fit.
    #[cfg(feature = "rattle")]
    return crate::with_rattle::hbm_grant_prefix_slots(req_slots, slot_bytes, base_planned, usable);
    #[cfg(not(feature = "rattle"))]
    hbm_grant_prefix_slots_in_rust(req_slots, slot_bytes, base_planned, usable)
}

/// `hbm_grant_prefix_slots` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
#[doc(hidden)]
#[inline]
pub fn hbm_grant_prefix_slots_in_rust(req_slots: u64, slot_bytes: u64, base_planned: u64, usable: u64) -> u64 {
    hbm_grant_prefix_if(req_slots, slot_bytes, base_planned, usable, ((((base_planned) > (usable))) || (((slot_bytes) == (0_u64)))))
}

/// Pages of 4 KiB that one staged kernel takes from the pool that it shares with commands: its window of 64 KiB.
pub const CODE_WINDOW_PAGES: u64 = 16;
/// Pages that stay free for prepared commands at least (8 MiB).
pub const MIN_CMD_RESERVE_PAGES: u64 = 2048;

/// Kernels that may still be staged into a pool of `total` pages, so that one and a half times the `control` pages of
/// the control's commands stay for commands, and `MIN_CMD_RESERVE_PAGES` at least.
#[inline]
pub fn code_slots_left(total: u64, control: u64) -> u64 {
    total.saturating_sub(control.saturating_add(control / 2).max(MIN_CMD_RESERVE_PAGES)) / CODE_WINDOW_PAGES
}

#[cfg(test)]
mod tests {
    use super::{HbmCat::*, HbmFit::*, HbmLedger::HbmLedger, *};

    const MOST: u64 = u64::MAX;

    #[test]
    fn a_charge_goes_to_its_own_category_up_to_the_last_byte_that_fits() {
        assert_eq!(hbm_ledger_empty(), HbmLedger(0, 0, 0, 0, 0));
        let had = HbmLedger(1, 2, 3, 4, 5);
        for (cat, after, full) in [
            (CatWeights, HbmLedger(11, 2, 3, 4, 5), HbmLedger(MOST, 2, 3, 4, 5)),
            (CatKv, HbmLedger(1, 12, 3, 4, 5), HbmLedger(1, MOST, 3, 4, 5)),
            (CatCheckpoints, HbmLedger(1, 2, 13, 4, 5), HbmLedger(1, 2, MOST, 4, 5)),
            (CatScratch, HbmLedger(1, 2, 3, 14, 5), HbmLedger(1, 2, 3, MOST, 5)),
            (CatOther, HbmLedger(1, 2, 3, 4, 15), HbmLedger(1, 2, 3, 4, MOST)),
        ] {
            assert_eq!(hbm_ledger_add(had, cat, 10), after);
            assert_eq!(hbm_ledger_add(had, cat, 0), had);
            let left = MOST - (cat as u64 + 1);
            assert_eq!(hbm_ledger_add(had, cat, left), full);
            assert_eq!(hbm_ledger_add(full, cat, 0), full);
            // a full category does not keep the others from a charge, though all five have no sum any more
            let other = if cat == CatOther { CatWeights } else { CatOther };
            assert_ne!(hbm_ledger_add(full, other, 1), full);
        }
    }

    // One byte past the limit ends the process. It never wraps, stops at the limit or goes to another category. One
    // call for each test, since a native build cannot catch a panic. `tests/rattle/snapshot_mem.rs` checks the message.

    #[test]
    #[should_panic]
    fn weights_past_64_bits_end_the_process() {
        hbm_ledger_add(HbmLedger(5, 0, 0, 0, 0), CatWeights, MOST - 4);
    }

    #[test]
    #[should_panic]
    fn kv_past_64_bits_ends_the_process() {
        hbm_ledger_add(HbmLedger(0, 5, 0, 0, 0), CatKv, MOST - 4);
    }

    #[test]
    #[should_panic]
    fn checkpoints_past_64_bits_end_the_process() {
        hbm_ledger_add(HbmLedger(0, 0, 5, 0, 0), CatCheckpoints, MOST - 4);
    }

    #[test]
    #[should_panic]
    fn scratch_past_64_bits_ends_the_process() {
        hbm_ledger_add(HbmLedger(0, 0, 0, 5, 0), CatScratch, MOST - 4);
    }

    #[test]
    #[should_panic]
    fn other_bytes_past_64_bits_end_the_process() {
        hbm_ledger_add(HbmLedger(0, 0, 0, 0, 5), CatOther, MOST - 4);
    }

    #[test]
    #[should_panic]
    fn all_categories_past_64_bits_together_end_the_process() {
        hbm_ledger_total(HbmLedger(MOST, 1, 0, 0, 0));
    }

    #[test]
    #[should_panic]
    fn a_margin_past_64_bits_ends_the_process() {
        hbm_fit_reconstruct_lhs(HbmFits(5), MOST - 4, 0);
    }

    #[test]
    #[should_panic]
    fn a_shortfall_past_64_bits_ends_the_process() {
        hbm_fit_reconstruct_lhs(HbmShort(5), 0, MOST - 4);
    }

    #[test]
    fn a_ledger_matches_only_when_every_category_does() {
        let ledger = HbmLedger(1, 2, 3, 4, 5);
        assert!(hbm_ledger_matches(ledger, 1, 2, 3, 4, 5));
        assert!(!hbm_ledger_matches(ledger, 0, 2, 3, 4, 5));
        assert!(!hbm_ledger_matches(ledger, 1, 0, 3, 4, 5));
        assert!(!hbm_ledger_matches(ledger, 1, 2, 0, 4, 5));
        assert!(!hbm_ledger_matches(ledger, 1, 2, 3, 0, 5));
        assert!(!hbm_ledger_matches(ledger, 1, 2, 3, 4, 0));
        assert!(!hbm_ledger_matches(ledger, 5, 4, 3, 2, 1));
    }

    #[test]
    fn a_fit_balances_with_its_own_margin_or_shortfall_alone() {
        let sides = |fit, planned, usable| (hbm_fit_reconstruct_lhs(fit, planned, usable), hbm_fit_reconstruct_rhs(fit, planned, usable));
        for (planned, usable, fit, side) in [
            (3, 10, HbmFits(7), 10),
            (10, 3, HbmShort(7), 10),
            (10, 10, HbmFits(0), 10),
            (0, 0, HbmFits(0), 0),
            (0, MOST, HbmFits(MOST), MOST),
            (MOST, 0, HbmShort(MOST), MOST),
            (MOST, MOST, HbmFits(0), MOST),
        ] {
            assert_eq!(hbm_check_fit(planned, usable), fit);
            assert_eq!(hbm_fit_ok(fit), planned <= usable);
            assert_eq!(sides(fit, planned, usable), (side, side));
        }
        // a wrong amount and a wrong answer do not balance
        assert_eq!(sides(HbmFits(6), 3, 10), (9, 10));
        assert_eq!(sides(HbmShort(8), 10, 3), (11, 10));
        assert_eq!(sides(HbmShort(7), 3, 10), (17, 3));
        assert_eq!(sides(HbmFits(7), 10, 3), (17, 3));
    }
}

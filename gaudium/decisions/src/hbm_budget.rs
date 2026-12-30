//! Whether a load fits in the card's memory, and the ledger of what each category uses.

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
    match f {
        HbmFit::HbmFits(m) => (planned).checked_add(m).expect("a number past 64 bits"),
        HbmFit::HbmShort(s) => (usable).checked_add(s).expect("a number past 64 bits"),
    }
}

#[inline]
pub fn hbm_fit_reconstruct_rhs(f: HbmFit, planned: u64, usable: u64) -> u64 {
    match f {
        HbmFit::HbmFits(_) => usable,
        HbmFit::HbmShort(_) => planned,
    }
}

#[inline]
pub fn hbm_ledger_empty() -> HbmLedger {
    HbmLedger::HbmLedger(0_u64, 0_u64, 0_u64, 0_u64, 0_u64)
}

#[inline]
pub fn hbm_ledger_add(l: HbmLedger, cat: HbmCat, bytes: u64) -> HbmLedger {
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

//! The decisions that a load makes while it plans its memory, and that exist in Rattle too
//! (`gaudium/rattle/rt/src/safety/snapshot_mem.rt` and `snapshot_slots.rt`). There each is proved never to panic and
//! to keep what its contract says: bytes add up, a charge of the memory ledger changes its own category alone, what is
//! granted fits, and one more would not. Beside them the free blocks of host memory that the preflight reports
//! (`hostmem/free_blocks.rt`), which only ever warn, and the format of the output layer with the bytes for its rows
//! (`safety/lm_head.rt`).
//!
//! With the feature `rattle` the function of the topic asks here, and `GAUDIUM_RATTLE` says which language answers
//! ([`gaudium_both::both`]). Without the feature its `_in_rust` twin answers alone, as it does from the moment the process
//! takes a card. Only decisions of a plan are here, each made a few times in a load: none that a decode loop makes
//! for each token.
//!
//! What a loop asks often has its proved twin in the same folder of Rattle and is not sent there: `tests/rattle/` asks
//! both and compares. So far these are `nic_core`, the words of a mapped block, `radar`, `insight_taps`,
//! `prefix_reuse`, `kv_pool`, `host_cache`, `heap_meter`, `host_vision`, `inkling2_hbm`, `lanes` and `draft_head`.

#[cfg(feature = "rattle")]
mod asked {
    use gaudium_both::both::{self, Part, Same};
    use crate as v;
    use gaudium_rattle::hostmem::free_blocks::{self as blocks, Unknown};
    use gaudium_rattle::safety::{lm_head as head, snapshot_mem as mem, snapshot_slots as slots};

    /// What the Rust functions say where a number does not fit 64 bits. The library in Rattle answers that there is
    /// none, and this side ends the process as Rust does.
    const NO_NUMBER: &str = "a number past 64 bits";

    pub fn hbm_usable(total: u64, driver_base: u64, spare: u64) -> u64 {
        both::run(Part::SafetyCore, 24, || Same(v::hbm_usable_in_rust(total, driver_base, spare)), || Same(mem::usable(total, driver_base, spare).expect(NO_NUMBER))).0
    }

    pub fn hbm_check_fit(planned: u64, usable: u64) -> v::HbmFit {
        let in_rattle = || match mem::fit(planned, usable) {
            Ok(margin) => v::HbmFit::HbmFits(margin),
            Err(shortfall) => v::HbmFit::HbmShort(shortfall),
        };
        both::run(Part::SafetyCore, 16, || Same(v::hbm_check_fit_in_rust(planned, usable)), || Same(in_rattle())).0
    }

    fn as_result(fit: v::HbmFit) -> Result<u64, u64> {
        match fit {
            v::HbmFit::HbmFits(margin) => Ok(margin),
            v::HbmFit::HbmShort(shortfall) => Err(shortfall),
        }
    }

    pub fn hbm_fit_ok(f: v::HbmFit) -> bool {
        both::run(Part::SafetyCore, 9, || Same(v::hbm_fit_ok_in_rust(f)), || Same(mem::fit_ok(as_result(f)))).0
    }

    pub fn hbm_fit_reconstruct_lhs(f: v::HbmFit, planned: u64, usable: u64) -> u64 {
        both::run(Part::SafetyCore, 25, || Same(v::hbm_fit_reconstruct_lhs_in_rust(f, planned, usable)), || Same(mem::fit_lhs(as_result(f), planned, usable).expect(NO_NUMBER))).0
    }

    pub fn hbm_fit_reconstruct_rhs(f: v::HbmFit, planned: u64, usable: u64) -> u64 {
        both::run(Part::SafetyCore, 25, || Same(v::hbm_fit_reconstruct_rhs_in_rust(f, planned, usable)), || Same(mem::fit_rhs(as_result(f), planned, usable))).0
    }

    fn to_rattle(v::HbmLedger::HbmLedger(weights, kv, checkpoints, scratch, other): v::HbmLedger) -> mem::Ledger {
        mem::Ledger { weights, kv, checkpoints, scratch, other }
    }

    fn from_rattle(l: mem::Ledger) -> v::HbmLedger {
        v::HbmLedger::HbmLedger(l.weights, l.kv, l.checkpoints, l.scratch, l.other)
    }

    pub fn hbm_ledger_empty() -> v::HbmLedger {
        both::run(Part::SafetyCore, 0, || Same(v::hbm_ledger_empty_in_rust()), || Same(from_rattle(mem::ledger_empty()))).0
    }

    pub fn hbm_ledger_add(l: v::HbmLedger, cat: v::HbmCat, bytes: u64) -> v::HbmLedger {
        let in_rattle = || match mem::ledger_add(to_rattle(l), cat as u8, bytes) {
            Ok(after) => from_rattle(after),
            Err(mem::NotCharged::Past64Bits) => panic!("{NO_NUMBER}"),
            Err(mem::NotCharged::NoKind) => unreachable!("{cat:?} is a kind"),
        };
        both::run(Part::SafetyCore, 49, || Same(v::hbm_ledger_add_in_rust(l, cat, bytes)), || Same(in_rattle())).0
    }

    pub fn hbm_ledger_matches(l: v::HbmLedger, w: u64, kv: u64, ck: u64, sc: u64, ot: u64) -> bool {
        let said = v::HbmLedger::HbmLedger(w, kv, ck, sc, ot);
        both::run(Part::SafetyCore, 80, || Same(v::hbm_ledger_matches_in_rust(l, w, kv, ck, sc, ot)), || Same(mem::ledger_matches(to_rattle(l), to_rattle(said)))).0
    }

    pub fn hbm_grant_prefix_slots(req_slots: u64, slot_bytes: u64, base_planned: u64, usable: u64) -> u64 {
        both::run(Part::SafetyCore, 32, || Same(v::hbm_grant_prefix_slots_in_rust(req_slots, slot_bytes, base_planned, usable)), || Same(slots::grant(req_slots, slot_bytes, base_planned, usable))).0
    }

    pub fn pc_grant_checked(slots_asked: u64, slot_bytes: u64, base: u64, usable: u64) -> u64 {
        both::run(Part::SafetyCore, 32, || Same(v::pc_grant_checked_in_rust(slots_asked, slot_bytes, base, usable)), || Same(slots::grant_checked(slots_asked, slot_bytes, base, usable).expect(NO_NUMBER))).0
    }

    pub fn ln_plan_fits(n: u64, lane_bytes: u64, shared: u64, usable: u64) -> bool {
        both::run(Part::SafetyCore, 32, || Same(v::ln_plan_fits_in_rust(n, lane_bytes, shared, usable)), || Same(mem::plan_fits(n, lane_bytes, shared, usable).expect(NO_NUMBER))).0
    }

    pub fn ln_lanes_fit(lane_bytes: u64, shared: u64, usable: u64) -> u64 {
        both::run(Part::SafetyCore, 24, || Same(v::ln_lanes_fit_in_rust(lane_bytes, shared, usable)), || Same(mem::lanes_fit(lane_bytes, shared, usable))).0
    }

    pub fn hc_budget_fits(budget: u64, pinned: u64, available: u64) -> bool {
        both::run(Part::SafetyCore, 24, || Same(v::hc_budget_fits_in_rust(budget, pinned, available)), || Same(mem::host_budget_fits(budget, pinned, available))).0
    }

    pub fn hp_free_blocks(status: &[u8], lists: &[u8], page_bytes: u64) -> Result<v::HpFreeBlocks, v::HpBlocksUnknown> {
        let in_rattle = || match blocks::nodes(status, lists, page_bytes) {
            Ok((order, nodes)) => Ok(v::HpFreeBlocks { order, nodes }),
            Err(Unknown::PageSize) => Err(v::HpBlocksUnknown::PageSize),
            Err(Unknown::Status) => Err(v::HpBlocksUnknown::Status),
            Err(Unknown::Lists) => Err(v::HpBlocksUnknown::Lists),
            Err(Unknown::NoZone) => Err(v::HpBlocksUnknown::NoZone),
        };
        both::run(Part::SafetyCore, status.len() + lists.len(), || Same(v::hp_free_blocks_in_rust(status, lists, page_bytes)), || Same(in_rattle())).0
    }

    pub fn hp_blocks_total(nodes: &[(u64, u64)]) -> u64 {
        both::run(Part::SafetyCore, 16 * nodes.len(), || Same(v::hp_blocks_total_in_rust(nodes)), || Same(blocks::total(nodes))).0
    }

    pub fn hp_blocks_check(free: Option<u64>) -> v::HpBlocksVerdict {
        let in_rattle = || match blocks::check(free) {
            0 => v::HpBlocksVerdict::HpBlocksFree,
            1 => v::HpBlocksVerdict::HpBlocksNone,
            _ => v::HpBlocksVerdict::HpBlocksUnknown,
        };
        both::run(Part::SafetyCore, 8, || Same(v::hp_blocks_check_in_rust(free)), || Same(in_rattle())).0
    }

    pub fn hp_overall_of(block: bool, warn: bool, free: v::HpBlocksVerdict) -> v::HpOverall {
        let in_rattle = || match blocks::overall(block, warn, free as u8) {
            0 => v::HpOverall::HpPass,
            1 => v::HpOverall::HpWarn,
            _ => v::HpOverall::HpBlock,
        };
        both::run(Part::SafetyCore, 3, || Same(v::hp_overall_of_in_rust(block, warn, free)), || Same(in_rattle())).0
    }

    pub fn lm_head_plan(requested: bool, tied: bool, family_ok: bool, trunk_fp8: bool) -> v::LmHeadPlan {
        let in_rattle = || match head::plan(requested, tied, family_ok, trunk_fp8) {
            0 => v::LmHeadPlan::LmHeadBf16,
            1 => v::LmHeadPlan::LmHeadFp8,
            2 => v::LmHeadPlan::LmHeadRefuseTied,
            3 => v::LmHeadPlan::LmHeadRefuseFamily,
            _ => v::LmHeadPlan::LmHeadRefuseTrunk,
        };
        both::run(Part::SafetyCore, 4, || Same(v::lm_head_plan_in_rust(requested, tied, family_ok, trunk_fp8)), || Same(in_rattle())).0
    }

    pub fn lm_head_is_fp8(p: v::LmHeadPlan) -> bool {
        both::run(Part::SafetyCore, 1, || Same(v::lm_head_is_fp8_in_rust(p)), || Same(head::is_fp8(p as u8))).0
    }

    pub fn lm_head_refused(p: v::LmHeadPlan) -> bool {
        both::run(Part::SafetyCore, 1, || Same(v::lm_head_refused_in_rust(p)), || Same(head::refused(p as u8))).0
    }

    pub fn row_scratch(rows: u64, width: u64, element: u64, needed: bool) -> Option<u64> {
        both::run(Part::SafetyCore, 25, || Same(v::row_scratch_in_rust(rows, width, element, needed)), || Same(head::row_scratch(rows, width, element, needed))).0
    }
}

#[cfg(feature = "rattle")]
pub use asked::*;

/// What every function with a twin promises, asked of the function that the engine calls: in a build with Rattle
/// that is the language `GAUDIUM_RATTLE` names.
#[cfg(test)]
mod tests {
    use crate::{self as v, HbmFit};

    const MOST: u64 = u64::MAX;

    /// Numbers at the limits and around each other, and some that look random.
    fn numbers() -> Vec<u64> {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut all = vec![0, 1, 2, 3, 127, 128, 4096, (1 << 30) - 1, 1 << 30, 96 << 30, 1 << 62, MOST - 1, MOST];
        for round in 0..24 {
            seed = seed.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            all.push((seed >> 11) >> (round * 5 % 60));
        }
        all
    }

    fn ends<T>(f: impl FnOnce() -> T + std::panic::UnwindSafe) -> bool {
        std::panic::catch_unwind(f).is_err()
    }

    #[test]
    fn what_is_usable_and_the_rest_are_the_total() {
        for total in numbers() {
            for driver in numbers() {
                for spare in [0, 1, 1 << 28, MOST] {
                    let Some(taken) = driver.checked_add(spare) else { continue };
                    let usable = v::hbm_usable(total, driver, spare);
                    assert!(usable <= total);
                    assert_eq!(usable, if taken <= total { total - taken } else { 0 });
                    assert_eq!(usable, v::hbm_usable_in_rust(total, driver, spare));
                }
            }
        }
    }

    #[test]
    fn a_plan_has_a_margin_or_a_shortfall_never_both() {
        for planned in numbers() {
            for usable in numbers() {
                match v::hbm_check_fit(planned, usable) {
                    HbmFit::HbmFits(margin) => assert_eq!(planned.checked_add(margin), Some(usable)),
                    HbmFit::HbmShort(shortfall) => assert!(shortfall > 0 && usable.checked_add(shortfall) == Some(planned)),
                }
                assert_eq!(v::hbm_check_fit(planned, usable), v::hbm_check_fit_in_rust(planned, usable));
            }
        }
    }

    #[test]
    fn slots_that_are_granted_fit_and_one_more_would_not() {
        let wide = |a: u64, b: u64, c: u64| u128::from(a) + u128::from(b) * u128::from(c);
        for asked in [0, 1, 2, 7, 1 << 20, MOST] {
            for slot in numbers() {
                for planned in numbers() {
                    for usable in [0, 1, 4096, 96 << 30, MOST - 1, MOST] {
                        let got = v::hbm_grant_prefix_slots(asked, slot, planned, usable);
                        assert!(got <= asked);
                        assert!(got == 0 || wide(planned, got, slot) <= usable.into());
                        assert!(got == asked || planned > usable || slot == 0 || wide(planned, got + 1, slot) > usable.into(), "{asked} {slot} {planned} {usable}");
                        assert_eq!(got, v::hbm_grant_prefix_slots_in_rust(asked, slot, planned, usable));
                        // all of them or none, when the sum is a number at all
                        if wide(planned, asked, slot) <= MOST.into() {
                            let all = v::pc_grant_checked(asked, slot, planned, usable);
                            assert_eq!(all, if wide(planned, asked, slot) <= usable.into() { asked } else { 0 });
                            assert_eq!(all, v::pc_grant_checked_in_rust(asked, slot, planned, usable));
                        }
                        // what the first grants, the second lets through
                        assert_eq!(v::pc_grant_checked(got, slot, planned, usable), if planned <= usable { got } else { 0 });
                    }
                }
            }
        }
    }

    #[test]
    fn lanes_that_fit_do_and_one_more_would_not() {
        let wide = |a: u64, b: u64, c: u64| u128::from(a) + u128::from(b) * u128::from(c);
        for lane in numbers() {
            for shared in numbers() {
                for usable in [0, 1, 4096, 96 << 30, MOST - 1, MOST] {
                    let n = v::ln_lanes_fit(lane, shared, usable);
                    assert!(n == 0 || wide(shared, n, lane) <= usable.into());
                    assert!(lane == 0 || shared > usable || wide(shared, n, lane) + u128::from(lane) > usable.into());
                    assert_eq!(n, v::ln_lanes_fit_in_rust(lane, shared, usable));
                    for lanes in [0, 1, n, n.saturating_add(1), 64, MOST] {
                        if wide(shared, lanes, lane) <= MOST.into() {
                            assert_eq!(v::ln_plan_fits(lanes, lane, shared, usable), wide(shared, lanes, lane) <= usable.into());
                            assert_eq!(v::ln_plan_fits(lanes, lane, shared, usable), v::ln_plan_fits_in_rust(lanes, lane, shared, usable));
                        }
                    }
                }
            }
        }
    }

    /// In every language: the library in Rattle says that there is no number, and the process ends on this side.
    #[test]
    fn a_number_that_does_not_fit_64_bits_ends_the_process_as_before() {
        assert!(ends(|| v::hbm_usable(5, MOST, 1)));
        assert!(ends(|| v::pc_grant_checked(MOST, 2, 0, MOST)));
        assert!(ends(|| v::pc_grant_checked(1, MOST, 1, MOST)));
        assert!(ends(|| v::ln_plan_fits(MOST, 2, 0, MOST)));
        assert!(ends(|| v::ln_plan_fits(1, MOST, 1, MOST)));
    }

    #[test]
    fn a_host_budget_fits_beside_what_is_pinned_or_not_at_all() {
        for budget in numbers() {
            for pinned in numbers() {
                for available in numbers() {
                    let fits = v::hc_budget_fits(budget, pinned, available);
                    assert_eq!(fits, u128::from(budget) + u128::from(pinned) <= available.into());
                    assert_eq!(fits, v::hc_budget_fits_in_rust(budget, pinned, available));
                }
            }
        }
    }
}

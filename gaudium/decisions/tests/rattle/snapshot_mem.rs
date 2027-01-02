//! Rows of a cache, windows for kernels, the memory ledger and the two sides of a fit (`kv_cache`, `hbm_budget`). What
//! else `snapshot_mem` decides is compared in `gaudium-base`.
use super::{alike, near, num, or_none, Reached, EDGES};
use gaudium_both::both::Dice;
use gaudium_decisions::{self as v, HbmCat::{self, *}, HbmFit::{self, *}, HbmLedger::HbmLedger};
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

#[test]
fn chunk_slot_and_slot_span_are_the_same() {
    let pos_edges = [
        0u64, 1, 15, 16, 17, 31, 32, 33, 10_143, 10_144, 13_216, 13_262, u64::MAX - 1, u64::MAX,
    ];
    for pos in pos_edges {
        for slots in [0u64, 1, 2, 3, u64::MAX] {
            for chunk in [0u64, 1, 16, 32, u64::MAX] {
                let got = alike(
                    || v::kv_chunk_slot(pos, slots, chunk),
                    || mem::chunk_slot(pos, slots, chunk),
                );
                if chunk > 0 && (slots == 1 || slots == 2) {
                    let (slot, pending) = got.expect("valid chunk_slot");
                    assert_eq!(slot, if slots == 1 { 0 } else { (pos / chunk) % 2 });
                    assert_eq!(pending, pos % chunk);
                    assert!(slot < slots && pending < chunk);
                } else {
                    assert_eq!(got, None);
                }
            }
        }
    }

    for slots in [0u64, 1, 2, 3, 16, u64::MAX] {
        for slot in [0u64, 1, 2, 15, 16, u64::MAX] {
            for bytes in [0u64, 1, 2, 16, 128, 129, 256, u64::MAX - 1, u64::MAX] {
                let got = alike(
                    || v::kv_slot_span(slot, slots, bytes),
                    || mem::slot_span(slot, slots, bytes),
                );
                if slots > 0 && slot < slots && bytes > 0 && bytes % slots == 0 {
                    let (off, len) = got.expect("valid slot_span");
                    assert_eq!(len, bytes / slots);
                    assert_eq!(u128::from(off), u128::from(slot) * u128::from(len));
                    assert!(u128::from(off) + u128::from(len) <= u128::from(bytes));
                } else {
                    assert_eq!(got, None);
                }
            }
        }
    }

    let (mut d, mut seen) = (Dice(0x1682), Reached::default());
    for _ in 0..100_000 {
        let slots = [0u64, 1, 2, 3, num(&mut d)][d.below(5)];
        let chunk = [0u64, 1, 16, 32, num(&mut d)][d.below(5)];
        let raw_pos = num(&mut d);
        let pos = if chunk > 0 && d.below(3) == 0 {
            raw_pos.wrapping_mul(chunk)
        } else {
            raw_pos
        };
        let cs = alike(
            || v::kv_chunk_slot(pos, slots, chunk),
            || mem::chunk_slot(pos, slots, chunk),
        );
        seen.note("chunk aligned", cs.is_some_and(|(_, p)| p == 0));
        seen.note("chunk partial", cs.is_some_and(|(_, p)| p > 0));
        seen.note("chunk refused", cs.is_none());
        if let Some((slot, pending)) = cs {
            assert!(slot < slots && pending < chunk);
            assert_eq!(pending, pos % chunk);
        }

        let s_slots = [0u64, 1, 2, 16, (d.below(32) as u64), num(&mut d)][d.below(6)];
        let slot = if s_slots > 0 && d.below(3) != 0 {
            d.below(s_slots.min(64) as usize) as u64
        } else {
            near(&mut d, s_slots)
        };
        let each = [0u64, 64, 198 << 10, 768 << 10, num(&mut d)][d.below(5)];
        let bytes = if d.below(2) == 0 {
            s_slots.wrapping_mul(each)
        } else {
            near(&mut d, s_slots.wrapping_mul(each))
        };
        let sp = alike(
            || v::kv_slot_span(slot, s_slots, bytes),
            || mem::slot_span(slot, s_slots, bytes),
        );
        seen.note("slot span valid", sp.is_some());
        seen.note("slot span refused", sp.is_none());
        if let Some((off, len)) = sp {
            assert!(len > 0 && s_slots > 0 && slot < s_slots);
            assert_eq!(u128::from(s_slots) * u128::from(len), u128::from(bytes));
            assert_eq!(u128::from(off), u128::from(slot) * u128::from(len));
            assert!(u128::from(off) + u128::from(len) <= u128::from(bytes));
            if slot + 1 < s_slots {
                let (next_off, next_len) = mem::slot_span(slot + 1, s_slots, bytes).unwrap();
                assert_eq!(off + len, next_off);
                assert_eq!(len, next_len);
            }
        }
    }
    seen.each_at_least(5_000);
}

/// In the order of the numbers that Rattle gives them, which is that of the ledger.
const KINDS: [HbmCat; 5] = [CatWeights, CatKv, CatCheckpoints, CatScratch, CatOther];

fn ledger([w, kv, ck, sc, ot]: [u64; 5]) -> v::HbmLedger {
    HbmLedger(w, kv, ck, sc, ot)
}

fn in_rattle([weights, kv, checkpoints, scratch, other]: [u64; 5]) -> mem::Ledger {
    mem::Ledger { weights, kv, checkpoints, scratch, other }
}

/// The ledger after a charge in both languages, held against its five numbers written out. None past 64 bits.
fn charge(had: [u64; 5], at: usize, bytes: u64) -> Option<[u64; 5]> {
    let want = had[at].checked_add(bytes).map(|has| {
        let mut all = had;
        all[at] = has;
        all
    });
    let rattle = || match mem::ledger_add(in_rattle(had), at as u8, bytes) {
        Ok(l) => Some(HbmLedger(l.weights, l.kv, l.checkpoints, l.scratch, l.other)),
        Err(why) => {
            assert_eq!(why, mem::NotCharged::Past64Bits);
            None
        }
    };
    let got = alike(|| or_none(|| v::hbm_ledger_add_in_rust(ledger(had), KINDS[at], bytes)), rattle);
    assert_eq!(got, want.map(ledger), "{had:?} {at} {bytes}");
    // and the function that the engine calls, in every language
    assert_eq!(or_none(|| v::hbm_ledger_add(ledger(had), KINDS[at], bytes)), got, "{had:?} {at} {bytes}");
    want
}

fn matches(l: [u64; 5], said: [u64; 5]) -> bool {
    let [w, kv, ck, sc, ot] = said;
    let same = alike(|| v::hbm_ledger_matches_in_rust(ledger(l), w, kv, ck, sc, ot), || mem::ledger_matches(in_rattle(l), in_rattle(said)));
    assert_eq!(same, l == said, "{l:?} {said:?}");
    assert_eq!(v::hbm_ledger_matches(ledger(l), w, kv, ck, sc, ot), same);
    same
}

#[test]
fn a_charge_changes_its_own_kind_alone() {
    let empty = alike(v::hbm_ledger_empty_in_rust, || {
        let l = mem::ledger_empty();
        HbmLedger(l.weights, l.kv, l.checkpoints, l.scratch, l.other)
    });
    assert_eq!((empty, v::hbm_ledger_empty()), (ledger([0; 5]), empty));
    for (at, kind) in KINDS.into_iter().enumerate() {
        assert_eq!(kind as usize, at);
        for others in [[0; 5], [11, 22, 33, 44, 55], [u64::MAX; 5]] {
            for had in EDGES {
                let mut all = others;
                all[at] = had;
                for bytes in EDGES {
                    charge(all, at, bytes);
                }
                // the last charge that fits, and the first that does not
                let left = u64::MAX - had;
                assert_eq!(charge(all, at, left).map(|l| l[at]), Some(u64::MAX));
                if left < u64::MAX {
                    assert_eq!(charge(all, at, left + 1), None);
                }
            }
        }
    }
}

#[test]
fn a_number_that_names_no_kind_is_not_charged() {
    // (Rust has no such kind)
    for kind in 5..=u8::MAX {
        for (had, bytes) in [([1, 2, 3, 4, 5], 6), ([0; 5], 0), ([u64::MAX; 5], u64::MAX)] {
            assert_eq!(mem::ledger_add(in_rattle(had), kind, bytes), Err(mem::NotCharged::NoKind), "{kind}");
        }
    }
}

#[test]
fn a_ledger_matches_its_own_five_numbers_and_no_others() {
    for l in [[0; 5], [1, 2, 3, 4, 5], [u64::MAX; 5], [0, u64::MAX, 0, u64::MAX, 0], [1 << 32, 1, 1 << 63, 1 << 32, 1]] {
        assert!(matches(l, l));
        for at in 0..5 {
            for bit in 0..64 {
                let mut said = l;
                said[at] ^= 1 << bit;
                assert!(!matches(l, said));
            }
            // the same bytes under another kind are another ledger
            for with in 0..at {
                let mut said = l;
                said.swap(at, with);
                assert_eq!(matches(l, said), l[at] == l[with]);
            }
        }
    }
}

#[test]
fn both_keep_the_same_ledger_through_any_charges() {
    let (mut d, mut seen) = (Dice(1573), Reached::default());
    let mut had = [0; 5];
    for _ in 0..100_000 {
        let (at, bytes) = (d.below(5), num(&mut d) >> d.below(24));
        let bytes = if d.below(4) == 0 { near(&mut d, u64::MAX - had[at]) } else { bytes };
        let after = charge(had, at, bytes);
        seen.note("charged", after.is_some());
        seen.note("past 64 bits", after.is_none());
        let sum = |l: [u64; 5]| l.into_iter().map(u128::from).sum::<u128>();
        if let Some(after) = after {
            assert_eq!(sum(after), sum(had) + u128::from(bytes));
            let of = |[w, kv, ck, sc, ot]: [u64; 5]| alike(|| or_none(|| v::hbm_ledger_total(ledger([w, kv, ck, sc, ot]))), || mem::ledger_total(w, kv, ck, sc, ot));
            assert_eq!(of(after), u64::try_from(sum(after)).ok());
            seen.note("five kinds past 64 bits", of(after).is_none());
            seen.note("nothing changed", matches(after, had));
            assert!(matches(after, after));
        }
        had = after.filter(|_| d.below(16) != 0).unwrap_or_default();
    }
    seen.each_at_least(1_000);
}

/// Both sides of a balance in both languages, held against 128 bits.
fn sides(fit: HbmFit, planned: u64, usable: u64) -> (Option<u64>, u64) {
    let (of, plain, amount, right) = match fit {
        HbmFits(margin) => (Ok(margin), planned, margin, usable),
        HbmShort(shortfall) => (Err(shortfall), usable, shortfall, planned),
    };
    let ok = alike(|| v::hbm_fit_ok_in_rust(fit), || mem::fit_ok(of));
    assert_eq!((ok, v::hbm_fit_ok(fit)), (of.is_ok(), of.is_ok()));
    let lhs = alike(|| or_none(|| v::hbm_fit_reconstruct_lhs_in_rust(fit, planned, usable)), || mem::fit_lhs(of, planned, usable));
    assert_eq!(lhs, u64::try_from(u128::from(plain) + u128::from(amount)).ok(), "{fit:?} {planned} {usable}");
    assert_eq!(or_none(|| v::hbm_fit_reconstruct_lhs(fit, planned, usable)), lhs);
    let rhs = alike(|| v::hbm_fit_reconstruct_rhs_in_rust(fit, planned, usable), || mem::fit_rhs(of, planned, usable));
    assert_eq!((rhs, v::hbm_fit_reconstruct_rhs(fit, planned, usable)), (right, right));
    (lhs, rhs)
}

#[test]
fn only_the_margin_or_shortfall_of_the_plan_balances() {
    let mut d = Dice(0xf17);
    let pairs: Vec<(u64, u64)> = EDGES.into_iter().flat_map(|a| EDGES.map(|b| (a, b))).collect();
    let any: Vec<(u64, u64)> = (0..20_000).map(|_| {
        let planned = num(&mut d);
        (planned, near(&mut d, planned))
    }).collect();
    let mut seen = Reached::default();
    for (planned, usable) in pairs.into_iter().chain(any) {
        let fit = v::hbm_check_fit_in_rust(planned, usable);
        let (left, right) = sides(fit, planned, usable);
        assert_eq!(left, Some(right), "{fit:?} {planned} {usable}");
        assert_eq!(v::hbm_fit_ok_in_rust(fit), planned <= usable);
        let amount = planned.abs_diff(usable);
        assert_eq!(fit, if planned <= usable { HbmFits(amount) } else { HbmShort(amount) });
        // answers that `hbm_check_fit` never gives this plan
        for wrong in [amount.wrapping_add(1), amount.wrapping_sub(1), !amount, u64::MAX, num(&mut d)] {
            if wrong != amount {
                for fit in [HbmFits(wrong), HbmShort(wrong)] {
                    let (left, right) = sides(fit, planned, usable);
                    assert_ne!(left, Some(right), "{fit:?} {planned} {usable}");
                    seen.note("wrong amount past 64 bits", left.is_none());
                    seen.note("wrong amount", left.is_some());
                }
            }
        }
        // a margin in place of a shortfall balances for no bytes alone, where the plan is all that is usable
        let other = if planned <= usable { HbmShort(amount) } else { HbmFits(amount) };
        let (left, right) = sides(other, planned, usable);
        assert_eq!(left == Some(right), planned == usable, "{other:?} {planned} {usable}");
        seen.note("fits", planned < usable);
        seen.note("fits exactly", planned == usable);
        seen.note("too large", planned > usable);
    }
    seen.each_at_least(1_000);
}

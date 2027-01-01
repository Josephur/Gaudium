//! The format of the output layer and the bytes for its rows: the same answers in Rust and in Rattle.
use super::{alike, num, Reached, EDGES};
use gaudium_both::both::Dice;
use gaudium_decisions::{self as v, LmHeadPlan::{self, *}};
use gaudium_rattle::safety::lm_head as rt;

/// In the order of the numbers that Rattle gives them.
const PLANS: [LmHeadPlan; 5] = [LmHeadBf16, LmHeadFp8, LmHeadRefuseTied, LmHeadRefuseFamily, LmHeadRefuseTrunk];

#[test]
fn both_plan_every_request_alike() {
    let mut seen = [0; 5];
    for case in 0..16 {
        let [requested, tied, family_ok, trunk_fp8] = [1, 2, 4, 8].map(|bit| case & bit != 0);
        let code = alike(|| v::lm_head_plan_in_rust(requested, tied, family_ok, trunk_fp8) as u8, || rt::plan(requested, tied, family_ok, trunk_fp8));
        // the first reason in this order is the one that the load is refused for
        let reasons = [(!requested, LmHeadBf16), (tied, LmHeadRefuseTied), (!family_ok, LmHeadRefuseFamily), (!trunk_fp8, LmHeadRefuseTrunk)];
        let want = reasons.into_iter().find_map(|(holds, plan)| holds.then_some(plan)).unwrap_or(LmHeadFp8);
        assert_eq!(PLANS[usize::from(code)], want, "{requested} {tied} {family_ok} {trunk_fp8}");
        // and the function that the engine calls gives the same plan in every language
        assert_eq!(v::lm_head_plan(requested, tied, family_ok, trunk_fp8), want);
        seen[usize::from(code)] += 1;
    }
    assert_eq!(seen, [8, 1, 4, 2, 1]);
}

#[test]
fn both_read_every_plan_alike() {
    for (code, plan) in PLANS.into_iter().enumerate() {
        assert_eq!(plan as usize, code);
        let fp8 = alike(|| v::lm_head_is_fp8_in_rust(plan), || rt::is_fp8(plan as u8));
        let refused = alike(|| v::lm_head_refused_in_rust(plan), || rt::refused(plan as u8));
        assert_eq!((fp8, refused), (plan == LmHeadFp8, code >= 2));
        assert_eq!((v::lm_head_is_fp8(plan), v::lm_head_refused(plan)), (fp8, refused));
    }
    // (Rust has no such plan)
    for code in 5..=u8::MAX {
        assert!(rt::refused(code) && !rt::is_fp8(code), "{code}");
    }
}

/// The answer of both, held against the product in 128 bits.
fn scratch(rows: u64, width: u64, element: u64, needed: bool) -> Option<u64> {
    let got = alike(|| v::row_scratch_in_rust(rows, width, element, needed), || rt::row_scratch(rows, width, element, needed));
    let bytes = u128::from(rows).checked_mul(width.into()).and_then(|n| n.checked_mul(element.into())).and_then(|n| u64::try_from(n).ok());
    let want = if needed { bytes.filter(|&n| n > 0) } else { Some(0) };
    assert_eq!(got, want, "{rows} {width} {element} {needed}");
    assert_eq!(v::row_scratch(rows, width, element, needed), want, "{rows} {width} {element} {needed}");
    got
}

#[test]
fn both_take_the_same_scratch_at_every_limit() {
    for rows in EDGES {
        for width in EDGES {
            for element in EDGES {
                scratch(rows, width, element, true);
                scratch(rows, width, element, false);
            }
        }
    }
    let any_order = |[a, b, c]: [u64; 3]| [[a, b, c], [a, c, b], [b, a, c], [b, c, a], [c, a, b], [c, b, a]];
    // products of exactly 2^64 - 1, the most that fits, and of 2^64, the first that does not
    for [a, b, c] in [[1, 1, u64::MAX], [1, 3, u64::MAX / 3], [255, 257, 0x0001_0001_0001_0001], [641, 6_700_417, (1 << 32) - 1]] {
        for [a, b, c] in any_order([a, b, c]) {
            assert_eq!(scratch(a, b, c, true), Some(u64::MAX));
            assert_eq!(scratch(a, b, c, false), Some(0));
        }
    }
    for of in [[1, 2, 1 << 63], [1, 1 << 32, 1 << 32], [1 << 20, 1 << 22, 1 << 22]] {
        for [a, b, c] in any_order(of) {
            assert_eq!(scratch(a, b, c, true), None);
            assert_eq!(scratch(a, b, c, false), Some(0));
        }
    }
    // an empty factor is refused beside any others, also behind a product that does not fit
    for of in [[0, u64::MAX, u64::MAX], [0, 1, 1], [0, 0, u64::MAX], [0, 0, 0]] {
        for [a, b, c] in any_order(of) {
            assert_eq!(scratch(a, b, c, true), None);
            assert_eq!(scratch(a, b, c, false), Some(0));
        }
    }
}

#[test]
fn both_take_the_same_scratch_for_any_rows() {
    let (mut d, mut reached) = (Dice(1565), Reached::default());
    for turn in 0..100_000 {
        let (rows, width) = (num(&mut d), num(&mut d));
        // up to the last element size that fits, or one more
        let most = u64::MAX.checked_div(rows.saturating_mul(width)).unwrap_or(1);
        let element = if turn % 2 == 0 { num(&mut d) } else { most.saturating_add(d.below(2) as u64) };
        let needed = turn % 5 != 0;
        let got = scratch(rows, width, element, needed);
        let empty = rows == 0 || width == 0 || element == 0;
        reached.note("unused", !needed);
        reached.note("taken", needed && got.is_some());
        reached.note("empty", needed && empty);
        reached.note("too large", needed && got.is_none() && !empty);
    }
    reached.each_at_least(1_000);
}

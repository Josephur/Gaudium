//! Which format the readout matrix gets, or why a load is refused.
//!
//! Each function has a proved twin in `gaudium/rattle/rt/src/safety/lm_head.rt`. The proof covers that one, and
//! `tests/rattle/lm_head.rs` compares the two.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LmHeadPlan {
    LmHeadBf16,
    LmHeadFp8,
    LmHeadRefuseTied,
    LmHeadRefuseFamily,
    LmHeadRefuseTrunk,
}

/// requested: the load asks for the FP8 readout matrix
/// tied:      the embedding table is the readout matrix (one BF16 copy serves the token lookup)
/// family_ok: this engine family builds the FP8 readout
/// trunk_fp8: the trunk's projection and MLP matrices run FP8
#[inline]
pub fn lm_head_plan(requested: bool, tied: bool, family_ok: bool, trunk_fp8: bool) -> LmHeadPlan {
    #[cfg(feature = "rattle")]
    return crate::with_rattle::lm_head_plan(requested, tied, family_ok, trunk_fp8);
    #[cfg(not(feature = "rattle"))]
    lm_head_plan_in_rust(requested, tied, family_ok, trunk_fp8)
}

/// `lm_head_plan` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
#[doc(hidden)]
#[inline]
pub fn lm_head_plan_in_rust(requested: bool, tied: bool, family_ok: bool, trunk_fp8: bool) -> LmHeadPlan {
    match requested {
        false => LmHeadPlan::LmHeadBf16,
        true => match tied {
        true => LmHeadPlan::LmHeadRefuseTied,
        false => match family_ok {
        false => LmHeadPlan::LmHeadRefuseFamily,
        true => if trunk_fp8 { LmHeadPlan::LmHeadFp8 } else { LmHeadPlan::LmHeadRefuseTrunk },
    },
    },
    }
}

/// The FP8 codes replace the BF16 readout matrix on the device.
#[inline]
pub fn lm_head_is_fp8(p: LmHeadPlan) -> bool {
    #[cfg(feature = "rattle")]
    return crate::with_rattle::lm_head_is_fp8(p);
    #[cfg(not(feature = "rattle"))]
    lm_head_is_fp8_in_rust(p)
}

/// `lm_head_is_fp8` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
#[doc(hidden)]
#[inline]
pub fn lm_head_is_fp8_in_rust(p: LmHeadPlan) -> bool {
    match p {
        LmHeadPlan::LmHeadFp8 => true,
        _ => false,
    }
}

/// The load is refused (it asked for a readout this model or engine cannot run).
#[inline]
pub fn lm_head_refused(p: LmHeadPlan) -> bool {
    #[cfg(feature = "rattle")]
    return crate::with_rattle::lm_head_refused(p);
    #[cfg(not(feature = "rattle"))]
    lm_head_refused_in_rust(p)
}

/// `lm_head_refused` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
#[doc(hidden)]
#[inline]
pub fn lm_head_refused_in_rust(p: LmHeadPlan) -> bool {
    match p {
        LmHeadPlan::LmHeadRefuseTied => true,
        LmHeadPlan::LmHeadRefuseFamily => true,
        LmHeadPlan::LmHeadRefuseTrunk => true,
        _ => false,
    }
}

/// The bytes that `rows` rows of `width` elements take in a program that keeps them, 0 in one that does not
/// (`needed`). `None` for rows without bytes and for a product that does not fit in `u64`.
#[inline]
pub fn row_scratch(rows: u64, width: u64, element: u64, needed: bool) -> Option<u64> {
    #[cfg(feature = "rattle")]
    return crate::with_rattle::row_scratch(rows, width, element, needed);
    #[cfg(not(feature = "rattle"))]
    row_scratch_in_rust(rows, width, element, needed)
}

/// `row_scratch` in Rust alone: what it asks where `crate::with_rattle` lets Rattle answer too.
#[doc(hidden)]
#[inline]
pub fn row_scratch_in_rust(rows: u64, width: u64, element: u64, needed: bool) -> Option<u64> {
    if !needed {
        return Some(0);
    }
    rows.checked_mul(width)?.checked_mul(element).filter(|n| *n > 0)
}

#[cfg(test)]
mod tests {
    use super::{lm_head_is_fp8, lm_head_plan, lm_head_refused, row_scratch, LmHeadPlan::*};

    #[test]
    fn a_load_gets_the_format_it_asked_for_or_the_first_reason_against_it() {
        for case in 0..16 {
            let [requested, tied, family_ok, trunk_fp8] = [1, 2, 4, 8].map(|bit| case & bit != 0);
            let want = match (requested, tied, family_ok, trunk_fp8) {
                (false, ..) => LmHeadBf16,
                (true, true, ..) => LmHeadRefuseTied,
                (true, false, false, _) => LmHeadRefuseFamily,
                (true, false, true, false) => LmHeadRefuseTrunk,
                (true, false, true, true) => LmHeadFp8,
            };
            let plan = lm_head_plan(requested, tied, family_ok, trunk_fp8);
            assert_eq!(plan, want, "{requested} {tied} {family_ok} {trunk_fp8}");
            assert_eq!(lm_head_is_fp8(plan), plan == LmHeadFp8);
            // what was asked for is either built or refused, never replaced
            assert_eq!(lm_head_refused(plan), requested && !lm_head_is_fp8(plan));
        }
    }

    #[test]
    fn scratch_is_every_row_of_a_program_that_keeps_them_and_nothing_else() {
        // (an FP8 output layer of 4 lanes with 8 rows each: codes of one byte, raw scores of two)
        assert_eq!(row_scratch(32, 4096, 1, true), Some(131_072));
        assert_eq!(row_scratch(32, 151_936, 2, true), Some(9_723_904));
        let edges = [0, 1, 2, 3, 128, 4096, 151_936, (1 << 32) - 1, 1 << 32, (1 << 63) - 1, 1 << 63, u64::MAX];
        for rows in edges {
            for width in edges {
                for element in edges {
                    let exact = u128::from(rows).checked_mul(u128::from(width)).and_then(|n| n.checked_mul(u128::from(element)));
                    let fits = exact.and_then(|n| u64::try_from(n).ok()).filter(|n| *n > 0);
                    assert_eq!(row_scratch(rows, width, element, true), fits, "{rows} {width} {element}");
                    assert_eq!(row_scratch(rows, width, element, false), Some(0));
                }
            }
        }
    }
}

//! Which format the readout matrix gets, or why a load is refused.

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
    match p {
        LmHeadPlan::LmHeadFp8 => true,
        _ => false,
    }
}

/// The load is refused (it asked for a readout this model or engine cannot run).
#[inline]
pub fn lm_head_refused(p: LmHeadPlan) -> bool {
    match p {
        LmHeadPlan::LmHeadRefuseTied => true,
        LmHeadPlan::LmHeadRefuseFamily => true,
        LmHeadPlan::LmHeadRefuseTrunk => true,
        _ => false,
    }
}

/// fp8:         the load's plan is the FP8 readout matrix (`lm_head_is_fp8`)
/// bf16_matrix: a recipe of the load binds the BF16 readout matrix as a device tensor
/// codes:       a recipe of the load binds the FP8 codes
#[inline]
pub fn lm_head_set_ok(fp8: bool, bf16_matrix: bool, codes: bool) -> bool {
    match fp8 {
        true => (((!(bf16_matrix))) && (codes)),
        false => (!(codes)),
    }
}

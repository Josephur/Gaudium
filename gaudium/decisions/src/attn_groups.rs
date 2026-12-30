//! How the K/V chunks of one attention step are cut into groups.

#[inline]
pub fn attn_ceil_div(n: u64, d: u64) -> u64 {
    match d {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let dp = __rb_n0 - 1_u64; { let __a = (n).checked_add(dp).expect("a number past 64 bits"); let __b = (1_u64).checked_add(dp).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } } },
    }
}

/// Chunks per full group when splitting `nch` chunks into at most `max_groups` (0 -> 1 group).
#[inline]
pub fn attn_group_per(nch: u64, max_groups: u64) -> u64 {
    match nch {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let np = __rb_n0 - 1_u64; {
        let ng = ((1_u64).max(max_groups)).min((1_u64).checked_add(np).expect("a number past 64 bits"));
        attn_ceil_div((1_u64).checked_add(np).expect("a number past 64 bits"), ng)
    } },
    }
}

/// Number of non-empty chunk groups for `nch` chunks capped at `max_groups`.
#[inline]
pub fn attn_group_count(nch: u64, max_groups: u64) -> u64 {
    match nch {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let np = __rb_n0 - 1_u64; attn_ceil_div((1_u64).checked_add(np).expect("a number past 64 bits"), attn_group_per((1_u64).checked_add(np).expect("a number past 64 bits"), max_groups)) },
    }
}

/// Starting chunk index of group `g` (0-based; clamped to `nch` for `g >= count`).
#[inline]
pub fn attn_group_base(nch: u64, max_groups: u64, g: u64) -> u64 {
    ((g).checked_mul(attn_group_per(nch, max_groups)).expect("a number past 64 bits")).min(nch)
}

/// Number of chunks in group `g` (0 for `g >= count`).
#[inline]
pub fn attn_group_len(nch: u64, max_groups: u64, g: u64) -> u64 {
    (attn_group_per(nch, max_groups)).min((nch).saturating_sub(attn_group_base(nch, max_groups, g)))
}

/// Starting token offset of group `g` for chunks of `chunk_len` tokens.
#[inline]
pub fn attn_group_token_base(nch: u64, max_groups: u64, g: u64, chunk_len: u64) -> u64 {
    (attn_group_base(nch, max_groups, g)).checked_mul(chunk_len).expect("a number past 64 bits")
}

/// Route the actual group outputs of a prefill attention tile. Joined parts may use
/// the joined buffer directly or have their own launch buffers; only the former
/// omits storage. An empty input has no output to bind or feed to combine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttnGroupOutputPlan {
    NoGroupOutputs,
    DirectGroupOutput,
    JoinGroupOutputs(bool),
}

#[inline]
pub fn attn_group_output_plan(groups: u64) -> AttnGroupOutputPlan {
    match groups {
        0_u64 => AttnGroupOutputPlan::NoGroupOutputs,
        __rb_n0 @ 1_u64..=u64::MAX => { let more = __rb_n0 - 1_u64; match more {
        0_u64 => AttnGroupOutputPlan::DirectGroupOutput,
        1_u64..=u64::MAX => AttnGroupOutputPlan::JoinGroupOutputs(true),
    } },
    }
}

#[inline]
pub fn attn_group_omit_part_buffers(plan: AttnGroupOutputPlan) -> bool {
    match plan {
        AttnGroupOutputPlan::NoGroupOutputs => false,
        AttnGroupOutputPlan::DirectGroupOutput => false,
        AttnGroupOutputPlan::JoinGroupOutputs(omit) => omit,
    }
}

/// Each route must accept the number of groups the graph actually produced.
#[inline]
pub fn attn_group_route_covers(plan: AttnGroupOutputPlan, groups: u64) -> bool {
    match plan {
        AttnGroupOutputPlan::NoGroupOutputs => ((groups) == (0_u64)),
        AttnGroupOutputPlan::DirectGroupOutput => ((groups) == (1_u64)),
        AttnGroupOutputPlan::JoinGroupOutputs(_) => ((groups) > (0_u64)),
    }
}

/// Only a nonempty concat can provide storage to its inputs.
#[inline]
pub fn attn_group_has_join_destination(plan: AttnGroupOutputPlan, groups: u64) -> bool {
    match plan {
        AttnGroupOutputPlan::NoGroupOutputs => false,
        AttnGroupOutputPlan::DirectGroupOutput => false,
        AttnGroupOutputPlan::JoinGroupOutputs(_) => ((groups) > (0_u64)),
    }
}

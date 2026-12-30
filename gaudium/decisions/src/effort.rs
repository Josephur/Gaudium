//! How a request's reasoning effort meets the levels that a chat template accepts.
//!
//! The effort scale, low to high, as ranks: 0 minimal, 1 low, 2 medium, 3 high, 4 xhigh,
//! 5 max. Level names are text and stay in the caller (`core::effort`), which turns a name
//! into its rank and a rank back into its name; this file sees only ranks.

/// The levels of the scale a template accepts for `reasoning_effort`, one flag per rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffortSet {
    EfSet(bool, bool, bool, bool, bool, bool),
}

/// What a request asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffortAsk {
    EaOff,
    EaLevel(u64),
    EaOther,
}

/// What the prompt gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffortPlan {
    EpThinkOff,
    EpLevel(u64),
    EpThinkOnly,
    EpRefuse,
}

#[inline]
pub fn effort_has_at(a: bool, b: bool, c: bool, d: bool, e: bool, f: bool, r: u64) -> bool {
    match r {
        0_u64 => a,
        __rb_n0 @ 1_u64..=u64::MAX => { let r1 = __rb_n0 - 1_u64; match r1 {
        0_u64 => b,
        __rb_n0 @ 1_u64..=u64::MAX => { let r2 = __rb_n0 - 1_u64; match r2 {
        0_u64 => c,
        __rb_n0 @ 1_u64..=u64::MAX => { let r3 = __rb_n0 - 1_u64; match r3 {
        0_u64 => d,
        __rb_n0 @ 1_u64..=u64::MAX => { let r4 = __rb_n0 - 1_u64; match r4 {
        0_u64 => e,
        __rb_n0 @ 1_u64..=u64::MAX => { let r5 = __rb_n0 - 1_u64; match r5 {
        0_u64 => f,
        1_u64..=u64::MAX => false,
    } },
    } },
    } },
    } },
    } },
    }
}

/// The template accepts the level of rank `r` (a rank past the scale is never offered).
#[inline]
pub fn effort_has(s: EffortSet, r: u64) -> bool {
    match s {
        EffortSet::EfSet(a, b, c, d, e, f) => effort_has_at(a, b, c, d, e, f, r),
    }
}

/// The template accepts at least one level (it has an effort setting).
#[inline]
pub fn effort_any(s: EffortSet) -> bool {
    match s {
        EffortSet::EfSet(a, b, c, d, e, f) => ((a) || (((b) || (((c) || (((d) || (((e) || (f)))))))))),
    }
}

/// One step of the search: the rank above, else the rank below, else what the next step finds.
#[inline]
pub fn effort_pick(up: bool, down: bool, a: u64, b: u64, rest: u64) -> u64 {
    match up {
        true => a,
        false => match down {
        true => b,
        false => rest,
    },
    }
}

/// The nearest rank to `r` at distance `d` or more that the template accepts, searched outwards
/// (the higher one first on a tie); `r` itself when the fuel runs out.
#[inline]
pub fn effort_search(fuel: u64, s: EffortSet, r: u64, d: u64) -> u64 {
    match fuel {
        0_u64 => r,
        __rb_n0 @ 1_u64..=u64::MAX => { let f = __rb_n0 - 1_u64; effort_pick(effort_has(s, (r).checked_add(d).expect("a number past 64 bits")), ((((d) <= (r))) && (effort_has(s, (r).saturating_sub(d)))), (r).checked_add(d).expect("a number past 64 bits"), (r).saturating_sub(d), effort_search(f, s, r, (1_u64).checked_add(d).expect("a number past 64 bits"))) },
    }
}

/// A candidate level reaches the template only when the template accepts it.
#[inline]
pub fn effort_guard(b: bool, c: u64) -> EffortPlan {
    match b {
        true => EffortPlan::EpLevel(c),
        false => EffortPlan::EpThinkOnly,
    }
}

#[inline]
pub fn effort_near(s: EffortSet, c: u64) -> EffortPlan {
    effort_guard(effort_has(s, c), c)
}

/// A level of the scale: itself when offered, else the nearest offered one.
#[inline]
pub fn effort_level_with(b: bool, s: EffortSet, r: u64) -> EffortPlan {
    match b {
        true => EffortPlan::EpLevel(r),
        false => effort_near(s, effort_search(5_u64, s, r, 1_u64)),
    }
}

/// A name off the scale: refused by a model that has levels, plain reasoning by one that has none.
#[inline]
pub fn effort_other_with(b: bool) -> EffortPlan {
    match b {
        true => EffortPlan::EpRefuse,
        false => EffortPlan::EpThinkOnly,
    }
}

#[inline]
pub fn effort_plan(s: EffortSet, a: EffortAsk) -> EffortPlan {
    match a {
        EffortAsk::EaOff => EffortPlan::EpThinkOff,
        EffortAsk::EaLevel(r) => effort_level_with(effort_has(s, r), s, r),
        EffortAsk::EaOther => effort_other_with(effort_any(s)),
    }
}

/// A plan's level is one the template accepts.
#[inline]
pub fn effort_plan_ok(s: EffortSet, p: EffortPlan) -> bool {
    match p {
        EffortPlan::EpLevel(c) => effort_has(s, c),
        _ => true,
    }
}

#[inline]
pub fn effort_plan_is_level(p: EffortPlan) -> bool {
    match p {
        EffortPlan::EpLevel(c) => true,
        _ => false,
    }
}

/// The plan gives the template the level of rank `r`.
#[inline]
pub fn effort_plan_is(p: EffortPlan, r: u64) -> bool {
    match p {
        EffortPlan::EpLevel(c) => ((c) == (r)),
        _ => false,
    }
}

#[inline]
pub fn effort_plan_is_off(p: EffortPlan) -> bool {
    match p {
        EffortPlan::EpThinkOff => true,
        _ => false,
    }
}

/// The level of the scale a model advertises: asking for it keeps it.
#[inline]
pub fn effort_advertised(s: EffortSet, r: u64) -> bool {
    effort_plan_is(effort_plan(s, EffortAsk::EaLevel(r)), r)
}

/// A template that does not read the reasoning flag (`enable_thinking`) can still be told to reason
/// no more through its own off level (`reasoning_effort` "none"). The off level is given when the
/// request turns reasoning off (`off`) and names no effort of its own (`effort_set` false), the
/// template accepts that level (`has_off`), and it does not read the flag (`reads_flag` false).
#[inline]
pub fn effort_off_by_level(off: bool, effort_set: bool, has_off: bool, reads_flag: bool) -> bool {
    ((off) && ((((!(effort_set))) && (((has_off) && ((!(reads_flag))))))))
}

/// What a `reasoning_effort` given as a number does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffortNumber {
    EnPass(bool),
    EnRefuse,
}

#[inline]
pub fn effort_number_plan(accepts: bool, zero: bool) -> EffortNumber {
    match accepts {
        true => EffortNumber::EnPass((!(zero))),
        false => EffortNumber::EnRefuse,
    }
}

#[inline]
pub fn effort_number_passes(p: EffortNumber) -> bool {
    match p {
        EffortNumber::EnPass(t) => true,
        EffortNumber::EnRefuse => false,
    }
}

#[inline]
pub fn effort_number_thinks(p: EffortNumber) -> bool {
    match p {
        EffortNumber::EnPass(t) => t,
        EffortNumber::EnRefuse => false,
    }
}

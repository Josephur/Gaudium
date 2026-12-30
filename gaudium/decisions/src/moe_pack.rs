//! The packed tier of routed experts: which layers are packed and how a pass expands them.
//!
//! The packed expert tier of a mixture-of-experts model (`engine::moe_pack`): which trunk layers hold their
//! routed experts as the checkpoint's FP8 codes and block scales instead of BF16 matrices when the operator
//! caps the HBM of the routed expert tensors. A packed layer keeps every expert on the card; a pass expands
//! the experts it routes to into BF16 scratch matrices before it runs them.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MpPlan {
    MpPlain,
    MpPacked(u64),
    MpRefused,
}

#[inline]
pub fn mp_layers(p: MpPlan) -> u64 {
    match p {
        MpPlan::MpPlain => 0_u64,
        MpPlan::MpPacked(lp) => lp,
        MpPlan::MpRefused => 0_u64,
    }
}

#[inline]
pub fn mp_is_refused(p: MpPlan) -> bool {
    match p {
        MpPlan::MpPlain => false,
        MpPlan::MpPacked(lp) => false,
        MpPlan::MpRefused => true,
    }
}

/// Experts the staging tensors hold (BF16): one layer's, for the prefill of packed layers.
#[inline]
pub fn mp_stage_count(lp: u64, ne: u64) -> u64 {
    match lp {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let lq = __rb_n0 - 1_u64; ne },
    }
}

#[inline]
fn mp_stage_count_or_none(lp: u64, ne: u64) -> Option<u64> {
    Some(match lp {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let lq = __rb_n0 - 1_u64; ne },
    })
}

/// Bytes of the routed expert tensors on the card with the experts of `lp` of `n` layers packed: `ne` experts
/// per layer of `eb` bytes in BF16 and `pb` bytes packed, staging included.
#[inline]
pub fn mp_bytes(n: u64, ne: u64, eb: u64, pb: u64, lp: u64) -> Option<u64> {
    Some((((((n).saturating_sub(lp)).checked_mul(ne)?).checked_mul(eb)?).checked_add(((lp).checked_mul(ne)?).checked_mul(pb)?)?).checked_add((mp_stage_count_or_none(lp, ne)?).checked_mul(eb)?)?)
}

#[inline]
pub fn mp_fits(n: u64, ne: u64, eb: u64, pb: u64, budget: u64, lp: u64) -> Option<bool> {
    Some(((mp_bytes(n, ne, eb, pb, lp)?) <= (budget)))
}

/// Whether trunk layer `l` of `n` is packed: the packed layers are the last ones.
#[inline]
pub fn mp_layer_packed(p: MpPlan, l: u64, n: u64) -> bool {
    match p {
        MpPlan::MpPlain => false,
        MpPlan::MpPacked(lp) => (((n).saturating_sub(lp)) <= (l)),
        MpPlan::MpRefused => false,
    }
}

#[inline]
pub fn mp_step(fits: bool, below: u64, here: u64) -> u64 {
    match fits {
        true => below,
        false => here,
    }
}

#[inline]
fn mp_step_or_none(fits: bool, below: u64, here: u64) -> Option<u64> {
    Some(match fits {
        true => below,
        false => here,
    })
}

/// Packed layers of the layout: going down from `lp` (which fits) while one layer fewer still fits.
#[inline]
pub fn mp_down(n: u64, ne: u64, eb: u64, pb: u64, budget: u64, lp: u64) -> Option<u64> {
    Some(match lp {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let lq = __rb_n0 - 1_u64; mp_step_or_none(mp_fits(n, ne, eb, pb, budget, lq)?, mp_down(n, ne, eb, pb, budget, lq)?, (1_u64).checked_add(lq)?)? },
    })
}

#[inline]
pub fn mp_make(lp: u64) -> MpPlan {
    match lp {
        0_u64 => MpPlan::MpPlain,
        __rb_n0 @ 1_u64..=u64::MAX => { let lq = __rb_n0 - 1_u64; MpPlan::MpPacked((1_u64).checked_add(lq).expect("a number past 64 bits")) },
    }
}

#[inline]
fn mp_make_or_none(lp: u64) -> Option<MpPlan> {
    Some(match lp {
        0_u64 => MpPlan::MpPlain,
        __rb_n0 @ 1_u64..=u64::MAX => { let lq = __rb_n0 - 1_u64; MpPlan::MpPacked((1_u64).checked_add(lq)?) },
    })
}

#[inline]
pub fn mp_pick(plain: bool, packed: bool, lp: u64) -> MpPlan {
    match plain {
        true => MpPlan::MpPlain,
        false => match packed {
        true => mp_make(lp),
        false => MpPlan::MpRefused,
    },
    }
}

#[inline]
fn mp_pick_or_none(plain: bool, packed: bool, lp: u64) -> Option<MpPlan> {
    Some(match plain {
        true => MpPlan::MpPlain,
        false => match packed {
        true => mp_make_or_none(lp)?,
        false => MpPlan::MpRefused,
    },
    })
}

/// The plan for `n` trunk layers of `ne` experts of `eb` bytes in BF16 and `pb` bytes packed under an HBM cap
/// of `budget` bytes.
#[inline]
pub fn mp_plan(n: u64, ne: u64, eb: u64, pb: u64, budget: u64) -> Option<MpPlan> {
    Some(mp_pick_or_none(mp_fits(n, ne, eb, pb, budget, 0_u64)?, mp_fits(n, ne, eb, pb, budget, n)?, mp_down(n, ne, eb, pb, budget, n)?)?)
}

/// Entries of the expanded matrices of a pass of `t` rows that route to `k` experts each: one per assignment
/// (an expert named twice leaves the later entry unused).
#[inline]
pub fn mp_entries(k: u64, t: u64) -> Option<u64> {
    Some((k).checked_mul(t)?)
}

/// A pass is admitted when its assignments fit the numbering kernel's table of `cap` entries.
#[inline]
pub fn mp_pass_ok(k: u64, t: u64, cap: u64) -> Option<bool> {
    Some(((mp_entries(k, t)?) <= (cap)))
}

/// Expert cache tiers requested by `--moe-cache-tier`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MpTier {
    MtAuto,
    MtHot,
    MtPacked,
    MtPackedSlots,
    MtSlots,
}

/// Whether a cached expert tier uses host-resident expert slots (`True` keeps decode to one
/// lane at a time; on-card packed/hot tiers and `MtAuto` when a packed layout fits keep every
/// expert on the card with `False`).
#[inline]
pub fn mp_tier_has_slots(tier: MpTier, pack_ok: bool) -> bool {
    match tier {
        MpTier::MtAuto => (!(pack_ok)),
        MpTier::MtHot => false,
        MpTier::MtPacked => false,
        MpTier::MtPackedSlots => true,
        MpTier::MtSlots => true,
    }
}

/// Whether a checkpoint's expert tier may run batched decode steps across parallel lanes:
/// uncached checkpoints (`cached = False`) always batch; cached checkpoints batch iff their tier
/// keeps every expert on the card (`mp_tier_has_slots(tier, pack_ok) == False`).
#[inline]
pub fn mp_cache_batches(cached: bool, tier: MpTier, pack_ok: bool) -> bool {
    match cached {
        false => true,
        true => (!(mp_tier_has_slots(tier, pack_ok))),
    }
}

/// Whether a cached expert tier that fell past an on-card packed layout may plan host-resident
/// slots for `lanes` lanes: at most one lane (`lanes <= 1`) fits single-step slot gates, while
/// multiple lanes require cache-side batching (`mp_cache_batches`).
#[inline]
pub fn mp_slots_lanes_ok(lanes: u64, tier: MpTier, pack_ok: bool) -> bool {
    ((((lanes) <= (1_u64))) || (mp_cache_batches(true, tier, pack_ok)))
}

/// Rows of one batched pass across `lanes` parallel lanes of at most `rows` rows per lane.
#[inline]
pub fn mp_batched_pass(lanes: u64, rows: u64) -> Option<u64> {
    Some(((1_u64).max(lanes)).checked_mul(rows)?)
}

/// Scale blocks of 128 weights along a matrix side, and whether the side is whole blocks.
#[inline]
pub fn mp_blocks(d: u64) -> u64 {
    { let __a = d; let __b = 128_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

#[inline]
fn mp_blocks_or_none(d: u64) -> Option<u64> {
    Some({ let __a = d; let __b = 128_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } })
}

#[inline]
pub fn mp_whole(d: u64) -> bool {
    (((mp_blocks(d)).checked_mul(128_u64).expect("a number past 64 bits")) == (d))
}

/// The matrix widths the expansion kernel takes: whole blocks, `few` of them or a multiple of `step` (the block
/// counts its loops are unrolled for), and at most the kernel's `cap` (it keeps one scale vector per block of a row).
#[inline]
pub fn mp_cols_ok(d: u64, cap: u64, few: u64, step: u64) -> bool {
    ((((mp_whole(d)) && (((mp_blocks(d)) <= (cap))))) && (((((mp_blocks(d)) == (few))) || ((({ let __a = mp_blocks(d); let __b = step; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))))
}

/// The packed slots (a cap below the all-packed layout: every layer packed, some with only a share of their
/// experts' codes on the card): what they keep beside the codes, one layer's experts in BF16 for the prefill and
/// the scales of every expert (`sc` bytes each), whether the cap holds it, and the cap the codes then have.
#[inline]
pub fn mp_reserve(n: u64, ne: u64, eb: u64, sc: u64) -> Option<u64> {
    Some(((ne).checked_mul(eb)?).checked_add(((n).checked_mul(ne)?).checked_mul(sc)?)?)
}

#[inline]
pub fn mp_reserve_ok(budget: u64, reserve: u64) -> bool {
    ((reserve) <= (budget))
}

#[inline]
pub fn mp_code_budget(budget: u64, reserve: u64) -> u64 {
    (budget).saturating_sub(reserve)
}

/// Bytes of one expert's matrix `{d0, d1}`: in BF16, and packed as one code per weight and one BF16 scale per
/// block of 128 x 128 (the tensors the graphs declare, per expert).
#[inline]
pub fn mp_mat_bf16(d0: u64, d1: u64) -> Option<u64> {
    Some((2_u64).checked_mul((d0).checked_mul(d1)?)?)
}

#[inline]
pub fn mp_mat_codes(d0: u64, d1: u64) -> Option<u64> {
    Some((d0).checked_mul(d1)?)
}

#[inline]
pub fn mp_mat_scales(d0: u64, d1: u64) -> Option<u64> {
    Some((2_u64).checked_mul((mp_blocks_or_none(d0)?).checked_mul(mp_blocks_or_none(d1)?)?)?)
}

/// An expert of `h` model channels and `f` expert channels is two matrices: the gate and up rows `{h, 2 f}` and
/// the down rows `{f, h}`.
#[inline]
pub fn mp_expert_bf16(h: u64, f: u64) -> Option<u64> {
    Some((mp_mat_bf16(h, (2_u64).checked_mul(f)?)?).checked_add(mp_mat_bf16(f, h)?)?)
}

#[inline]
pub fn mp_expert_codes(h: u64, f: u64) -> Option<u64> {
    Some((mp_mat_codes(h, (2_u64).checked_mul(f)?)?).checked_add(mp_mat_codes(f, h)?)?)
}

#[inline]
pub fn mp_expert_scales(h: u64, f: u64) -> Option<u64> {
    Some((mp_mat_scales(h, (2_u64).checked_mul(f)?)?).checked_add(mp_mat_scales(f, h)?)?)
}

#[inline]
pub fn mp_expert_packed(h: u64, f: u64) -> Option<u64> {
    Some((mp_expert_codes(h, f)?).checked_add(mp_expert_scales(h, f)?)?)
}

/// Hot experts (the packed layers of a layout with room to spare): `lp` of `n` layers packed, each with `s` BF16
/// slots that keep experts expanded between passes. Bytes on the card, staging included.
#[inline]
pub fn mp_hot_bytes(n: u64, ne: u64, eb: u64, pb: u64, lp: u64, s: u64) -> Option<u64> {
    Some((mp_bytes(n, ne, eb, pb, lp)?).checked_add(((lp).checked_mul(s)?).checked_mul(eb)?)?)
}

#[inline]
pub fn mp_hot_pick(ok: bool, s: u64) -> u64 {
    match ok {
        true => s,
        false => 0_u64,
    }
}

#[inline]
fn mp_hot_pick_or_none(ok: bool, s: u64) -> Option<u64> {
    Some(match ok {
        true => s,
        false => 0_u64,
    })
}

/// Slots of a packed layer the cap has room for: what is left beside the layout, over the packed layers, at most
/// one per expert.
#[inline]
pub fn mp_hot_room(n: u64, ne: u64, eb: u64, pb: u64, budget: u64, lp: u64) -> Option<u64> {
    Some(({ let __a = (budget).saturating_sub(mp_bytes(n, ne, eb, pb, lp)?); let __b = (lp).checked_mul(eb)?; if __b == 0_u64 { 0_u64 } else { __a / __b } }).min(ne))
}

#[inline]
pub fn mp_hot_ok(n: u64, ne: u64, eb: u64, pb: u64, budget: u64, need: u64, cap: u64, lp: u64, s: u64) -> Option<bool> {
    Some(((((((ne) <= (cap))) && (((need) <= (s))))) && (((mp_hot_bytes(n, ne, eb, pb, lp, s)?) <= (budget)))))
}

/// The hot slots of each of the `lp` packed layers (0: none) for passes that need at most `need` experts; the
/// kernel's slot table takes `cap` experts and as many slots.
#[inline]
pub fn mp_hot_slots(n: u64, ne: u64, eb: u64, pb: u64, budget: u64, need: u64, cap: u64, lp: u64) -> Option<u64> {
    Some(mp_hot_pick_or_none(mp_hot_ok(n, ne, eb, pb, budget, need, cap, lp, mp_hot_room(n, ne, eb, pb, budget, lp)?)?, mp_hot_room(n, ne, eb, pb, budget, lp)?)?)
}

/// What a plan with hot slots packs: so many layers, with so many slots in each (no slots: the layout stays).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MpHot {
    MpHot(u64, u64),
}

#[inline]
pub fn mp_hot_layers(h: MpHot) -> u64 {
    match h {
        MpHot::MpHot(l, _) => l,
    }
}

#[inline]
pub fn mp_hot_each(h: MpHot) -> u64 {
    match h {
        MpHot::MpHot(_, s) => s,
    }
}

#[inline]
pub fn mp_hot_end(s: u64, lp: u64, lp0: u64) -> MpHot {
    match s {
        0_u64 => MpHot::MpHot(lp0, 0_u64),
        __rb_n0 @ 1_u64..=u64::MAX => { let sq = __rb_n0 - 1_u64; MpHot::MpHot(lp, (1_u64).checked_add(sq).expect("a number past 64 bits")) },
    }
}

#[inline]
fn mp_hot_end_or_none(s: u64, lp: u64, lp0: u64) -> Option<MpHot> {
    Some(match s {
        0_u64 => MpHot::MpHot(lp0, 0_u64),
        __rb_n0 @ 1_u64..=u64::MAX => { let sq = __rb_n0 - 1_u64; MpHot::MpHot(lp, (1_u64).checked_add(sq)?) },
    })
}

#[inline]
pub fn mp_hot_take(ok: bool, here: MpHot, later: MpHot) -> MpHot {
    match ok {
        true => here,
        false => later,
    }
}

#[inline]
fn mp_hot_take_or_none(ok: bool, here: MpHot, later: MpHot) -> Option<MpHot> {
    Some(match ok {
        true => here,
        false => later,
    })
}

/// From `n - k` packed layers up: the first layout with `goal` slots in each, else every layer packed.
#[inline]
pub fn mp_hot_go(k: u64, n: u64, ne: u64, eb: u64, pb: u64, budget: u64, need: u64, cap: u64, goal: u64, lp0: u64) -> Option<MpHot> {
    Some(match k {
        0_u64 => mp_hot_end_or_none(mp_hot_slots(n, ne, eb, pb, budget, need, cap, n)?, n, lp0)?,
        __rb_n0 @ 1_u64..=u64::MAX => { let kq = __rb_n0 - 1_u64; mp_hot_take_or_none(((goal) <= (mp_hot_slots(n, ne, eb, pb, budget, need, cap, (n).saturating_sub((1_u64).checked_add(kq)?))?)), mp_hot_end_or_none(mp_hot_slots(n, ne, eb, pb, budget, need, cap, (n).saturating_sub((1_u64).checked_add(kq)?))?, (n).saturating_sub((1_u64).checked_add(kq)?), lp0)?, mp_hot_go(kq, n, ne, eb, pb, budget, need, cap, goal, lp0)?)? },
    })
}

/// The layout with hot slots for a plan that packs `lp0` layers: the fewest packed layers, at least those, that
/// leave `goal` slots in each, else every layer packed with the slots that are left; unchanged without any.
#[inline]
pub fn mp_hot_plan(n: u64, ne: u64, eb: u64, pb: u64, budget: u64, need: u64, cap: u64, goal: u64, lp0: u64) -> Option<MpHot> {
    Some(mp_hot_go((n).saturating_sub(lp0), n, ne, eb, pb, budget, need, cap, goal, lp0)?)
}

#[inline]
pub fn mp_bit(b: bool) -> u64 {
    match b {
        true => 1_u64,
        false => 0_u64,
    }
}

/// Packed layers among the first `k`, counted layer by layer (what the load's layers add up to).
#[inline]
pub fn mp_counted(p: MpPlan, n: u64, k: u64) -> u64 {
    match k {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let kq = __rb_n0 - 1_u64; (mp_bit(mp_layer_packed(p, kq, n))).checked_add(mp_counted(p, n, kq)).expect("a number past 64 bits") },
    }
}

/// Layout of `c` packed layers out of `n` (staging of a plan of `lp`).
#[inline]
pub fn mp_lay(n: u64, ne: u64, eb: u64, pb: u64, c: u64, st: u64) -> u64 {
    (((((n).saturating_sub(c)).checked_mul(ne).expect("a number past 64 bits")).checked_mul(eb).expect("a number past 64 bits")).checked_add(((c).checked_mul(ne).expect("a number past 64 bits")).checked_mul(pb).expect("a number past 64 bits")).expect("a number past 64 bits")).checked_add((st).checked_mul(eb).expect("a number past 64 bits")).expect("a number past 64 bits")
}

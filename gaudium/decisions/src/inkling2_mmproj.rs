//! Which projector file beside an Inkling 2 GGUF model is used.

/// The choice so far: none, or the candidate at `index` with preference rank `rank`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmpPick {
    MmpNone,
    MmpAt(u64, u64),
}

/// The precision of a projector file's tower weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmpPrecision {
    MmpBf16,
    MmpF32,
    MmpF16,
    MmpOther,
}

/// Whether a candidate projector file serves the model, and if not, which of the rule's two facts
/// it fails: the reason both the search and the tower check report.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmpFit {
    MmpServes,
    MmpOtherType,
    MmpWidth,
}

/// What the model gets from the search over its candidate files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MmpOutcome {
    MmpUse(u64),
    MmpTextOnly,
    MmpNoMatch,
}

/// Preference rank of a projector file by the precision of its tower weights, lower first: BF16
/// is what the tower runs in (bytes taken as stored), F32 rounds exactly back to a BF16 source,
/// F16 and block formats are converted with loss.
#[inline]
pub fn mmp_rank(p: MmpPrecision) -> u64 {
    match p {
        MmpPrecision::MmpBf16 => 0_u64,
        MmpPrecision::MmpF32 => 1_u64,
        MmpPrecision::MmpF16 => 2_u64,
        MmpPrecision::MmpOther => 3_u64,
    }
}

/// Whether a projector file serves the model: it is of the family's projector type (`family`)
/// and its projection width `proj` is the model's hidden size `hidden`.
#[inline]
pub fn mmp_matches(family: bool, proj: u64, hidden: u64) -> bool {
    ((family) && (((proj) == (hidden))))
}

/// A matching file `i` of rank `rank` against an earlier choice `bi` of rank `br`: the new file
/// only when its rank is strictly better (a tie keeps the earlier file, the first in name order).
#[inline]
pub fn mmp_better(i: u64, rank: u64, bi: u64, br: u64) -> MmpPick {
    if ((rank) < (br)) { MmpPick::MmpAt(i, rank) } else { MmpPick::MmpAt(bi, br) }
}

/// One candidate folded into the choice: file `i`, whether it matches (`ok`), its rank.
#[inline]
pub fn mmp_step(ok: bool, best: MmpPick, i: u64, rank: u64) -> MmpPick {
    match ok {
        false => best,
        true => match best {
        MmpPick::MmpNone => MmpPick::MmpAt(i, rank),
        MmpPick::MmpAt(bi, br) => mmp_better(i, rank, bi, br),
    },
    }
}

/// The fit of a candidate from the rule's two facts: of the family's projector type (`family`),
/// and with the model's hidden size as its width (`same_width`). The type is read first (another
/// type's width is not a projection of this family's).
#[inline]
pub fn mmp_fit_of(family: bool, same_width: bool) -> MmpFit {
    match family {
        false => MmpFit::MmpOtherType,
        true => match same_width {
        false => MmpFit::MmpWidth,
        true => MmpFit::MmpServes,
    },
    }
}

/// Why a candidate projector file does not serve the model, or that it does, from the facts
/// `mmp_matches` reads.
#[inline]
pub fn mmp_fit(family: bool, proj: u64, hidden: u64) -> MmpFit {
    mmp_fit_of(family, ((proj) == (hidden)))
}

/// What the model gets from the search: the choice `best` after all `files` candidates were folded.
#[inline]
pub fn mmp_outcome(files: u64, best: MmpPick) -> MmpOutcome {
    match best {
        MmpPick::MmpAt(bi, br) => MmpOutcome::MmpUse(bi),
        MmpPick::MmpNone => if ((files) == (0_u64)) { MmpOutcome::MmpTextOnly } else { MmpOutcome::MmpNoMatch },
    }
}

/// Whether a file is chosen.
#[inline]
pub fn mmp_some(p: MmpPick) -> bool {
    match p {
        MmpPick::MmpNone => false,
        MmpPick::MmpAt(pi, pr) => true,
    }
}

/// Whether a file is chosen and its rank is at most `r`.
#[inline]
pub fn mmp_rank_le(p: MmpPick, r: u64) -> bool {
    match p {
        MmpPick::MmpNone => false,
        MmpPick::MmpAt(pi, pr) => ((pr) <= (r)),
    }
}

/// Whether `new` is no worse than `old`: nothing was chosen before, or the rank did not grow.
#[inline]
pub fn mmp_no_worse(new: MmpPick, old: MmpPick) -> bool {
    match old {
        MmpPick::MmpNone => true,
        MmpPick::MmpAt(oi, orank) => mmp_rank_le(new, orank),
    }
}

/// Whether the chosen file is file `k`.
#[inline]
pub fn mmp_has_index(p: MmpPick, k: u64) -> bool {
    match p {
        MmpPick::MmpNone => false,
        MmpPick::MmpAt(pi, pr) => ((pi) == (k)),
    }
}

/// Whether file `ni` is file `i` or the earlier choice `old`.
#[inline]
pub fn mmp_at_from(ni: u64, old: MmpPick, i: u64) -> bool {
    ((((ni) == (i))) || (mmp_has_index(old, ni)))
}

/// Whether `new` (after seeing file `i`) is file `i` or the earlier choice `old` (none only when
/// there was none).
#[inline]
pub fn mmp_index_from(new: MmpPick, old: MmpPick, i: u64) -> bool {
    match new {
        MmpPick::MmpNone => (!(mmp_some(old))),
        MmpPick::MmpAt(ni, nr) => mmp_at_from(ni, old, i),
    }
}

#[inline]
pub fn mmp_fit_serves(f: MmpFit) -> bool {
    match f {
        MmpFit::MmpServes => true,
        _ => false,
    }
}

/// The fit is a file refused as of another projector type.
#[inline]
pub fn mmp_fit_other_type(f: MmpFit) -> bool {
    match f {
        MmpFit::MmpOtherType => true,
        _ => false,
    }
}

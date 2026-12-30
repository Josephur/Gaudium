//! Inkling 2: which rows of the previous request the next one may take over.
//!
//! Inkling 2: taking over the rows of the previous request
//!
//! A request whose prompt starts like the rows the card holds resumes its prefill behind them.
//! The global layers' caches keep every position, so they hold any prefix. The sliding layers'
//! K / V rings and the convolutions' history rings keep only the latest rows: a pass that wrote
//! up to position `hi` has overwritten the rows more than a ring behind `hi`. A resume at `r`
//! reads the `window` rows (sliding attention) and the `taps` rows (convolutions) before `r`, so
//! it is exact only while `hi - r` is within the slack the rings were sized with.
//!
//! Two states can be resumed: the rings as they are now ("live"), and a copy of them taken at
//! the end of the last prompt ("snapshot"), which is unharmed by a long generation.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IkResume {
    IrFresh,
    IrLive,
    IrSnap,
}

/// Rows that may have been written past a resume point while the rows read from before it are
/// still in the rings.
#[inline]
pub fn ikr_slack(ring: u64, window: u64, hist: u64, taps: u64) -> u64 {
    ((ring).saturating_sub(window)).min((hist).saturating_sub(taps))
}

/// Whether rings written up to position `hi` (exclusive) still hold what a pass starting at `r`
/// reads from before `r`.
#[inline]
pub fn ikr_holds(hi: u64, r: u64, slack: u64) -> bool {
    (((hi).saturating_sub(r)) <= (slack))
}

/// A resume point that saves rows and is exact.
#[inline]
pub fn ikr_usable(r: u64, hi: u64, slack: u64) -> bool {
    ((((r) > (0_u64))) && (ikr_holds(hi, r, slack)))
}

#[inline]
pub fn ikr_pick_if(live: bool, snap: bool) -> IkResume {
    match live {
        true => IkResume::IrLive,
        false => match snap {
        true => IkResume::IrSnap,
        false => IkResume::IrFresh,
    },
    }
}

/// Rows of the prompt the snapshot can give: the snapshot's rows are in the global caches only as
/// far as they equal the rows on the card, which `r_live` bounds.
#[inline]
pub fn ikr_snap_rows(r_snap: u64, r_live: u64) -> u64 {
    (r_snap).min(r_live)
}

/// The state a request resumes: the live rings when they hold what a resume at `r_live` reads
/// (no copy), else the snapshot when it holds what a resume at its rows reads, else none (a
/// prefill from position 0). `r_live` / `r_snap`: rows of the prompt equal to the rows on the
/// card / to the snapshot's rows; `hi_live` / `hi_snap`: how far each state was written.
#[inline]
pub fn ikr_pick(r_live: u64, hi_live: u64, r_snap: u64, hi_snap: u64, slack: u64) -> IkResume {
    ikr_pick_if(ikr_usable(r_live, hi_live, slack), ikr_usable(ikr_snap_rows(r_snap, r_live), hi_snap, slack))
}

/// The position the prefill starts at.
#[inline]
pub fn ikr_start(p: IkResume, r_live: u64, r_snap: u64) -> u64 {
    match p {
        IkResume::IrFresh => 0_u64,
        IkResume::IrLive => r_live,
        IkResume::IrSnap => ikr_snap_rows(r_snap, r_live),
    }
}

/// Rows of a prompt of `rows` rows that may be taken over when `common` of them equal the rows
/// held: the last row always runs, its output is the request's first token.
#[inline]
pub fn ikr_cap(common: u64, rows: u64) -> u64 {
    (common).min((rows).saturating_sub(1_u64))
}

#[inline]
pub fn ikr_is_live(p: IkResume) -> bool {
    match p {
        IkResume::IrFresh => false,
        IkResume::IrLive => true,
        IkResume::IrSnap => false,
    }
}

#[inline]
pub fn ikr_is_snap(p: IkResume) -> bool {
    match p {
        IkResume::IrFresh => false,
        IkResume::IrLive => false,
        IkResume::IrSnap => true,
    }
}

/// The slack of an engine whose drafter keeps context rings of its own (the keys and values of a
/// window of positions per windowed layer): no more than the main model's slack, and no more
/// than the drafter's rings have beyond their window.
#[inline]
pub fn ikr_slack_with(slack: u64, ring: u64, window: u64) -> u64 {
    (slack).min((ring).saturating_sub(window))
}

//! Prompt reuse of the Direct engines: device copies of the state later rows overwrite (attention
//! rings, recurrent state), the shared table of which prompt position each copy belongs to
//! ([`PrefixCache`]), and prefix parking ([`ParkTier`]), which keeps whole prompts another
//! conversation pushed off the card.
//!
//! An engine describes its prompt state once, in the kinds prompt reuse knows:
//! - **append-only rows** (full-attention K/V, [`Rows`]): they stay where the prefill wrote them.
//!   A kept position is never behind the held prompt's end, and generation writes past that end,
//!   so a slot needs no copy of them; a parked prompt copies them out and back by whole chunks;
//! - **rings and running state** (sliding-window and drafter caches, recurrent state: the `live`
//!   spans): later rows overwrite them, so a slot holds one copy of all of them, written behind a
//!   drained prompt tile and read before the first tile of a request that starts like the held
//!   prompt.
//!
//! The block verifiers (Qwen4 DFlash2 and DFusion) read their prompt in blocks and keep a position
//! only at the end of a full block ([`block_captures`]), so every row and indexer block below it
//! is what a cold read writes; they park nothing.
//!
//! - **On disk** ([`Disk`], `--prompt-store`): the state of a kept position and the rows below
//!   it go to a file, and a later process copies them back and holds them like a prompt it read.
//!
//! - **In host memory** ([`HostSide`], `--cache-ram`): the same two, of as many conversations as
//!   the budget holds, saved while the card is idle and brought back when that is faster than
//!   reading the prompt again.
//!
//! What to keep, where to resume, which parked prompt to evict and when to copy one back are the
//! shared planner's and the parking tier's decisions, the same as on the graph path; this file
//! only prepares the copies (at load: nothing is prepared or allocated per request) and runs them.
use super::direct_close::all;
use super::direct_files::{self, Disk};
use super::direct_host::{SavedRows, HostSide};
use super::direct_refusal::{left_something, preparation_failed};
use super::insight::direct::InPlace;
use super::qwen3::host_tier::Share;
use super::qwen3::park_tier::{self, HbmCopyStats, ParkPlan, ParkReport, ParkSite, ParkTier, SlotLayout};
use super::qwen3::prefix_cache::{ImageId, Plan, PrefixCache, PrefixStats, Reuse, StopPlan};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::{
        dag::{EdmaTransfer, Node, Operation},
        PacketError,
    },
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    tpc::Element,
};
use crate::prompt_store::Fault;
use std::time::Instant;

#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
mod rattle;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// Asked before every use of the card.
type Guard<'a> = &'a dyn Fn() -> std::result::Result<(), String>;

/// Most positions an engine keeps.
pub(crate) const MAX_SLOTS: u64 = 16;

/// The programs that copy the live state into one place and back, run in order.
struct Slot {
    save: Vec<PreparedDag>,
    restore: Vec<PreparedDag>,
}

/// An engine's live state (rings, recurrent state, any row a request reset clears) as the
/// copies that save it into a place of [`LiveState::bytes`] bytes and restore it from there.
/// The place holds the spans one after another, in order.
pub(super) trait LiveState {
    fn spans(&self) -> &[Span];
    fn bytes(&self) -> u64 {
        slot_bytes(self.spans())
    }
    /// `[save, restore]` programs for `place`, prepared now.
    fn copies(&self, session: &mut DagSession, place: Span) -> Result<[Vec<PreparedDag>; 2]>;
}

/// Live state copied span by span in pipelined programs, [`PIPELINED_COPIES`] spans to a program.
pub(super) struct Linear<'a>(pub &'a [Span]);

impl LiveState for Linear<'_> {
    fn spans(&self) -> &[Span] {
        self.0
    }

    fn copies(&self, session: &mut DagSession, place: Span) -> Result<[Vec<PreparedDag>; 2]> {
        let parts = pieces(self.0, place, 1)?;
        both_ways(session, |s, save| copy(s, &parts[0], save))
    }
}

/// Live state copied by [`transfers`]: evenly spaced spans of one size move as one pitched
/// transfer, so a state of many layers takes a few commands. `within`: the allocation the live
/// spans lie in.
pub(super) struct Compact<'a> {
    pub live: &'a [Span],
    pub within: Span,
}

impl LiveState for Compact<'_> {
    fn spans(&self) -> &[Span] {
        self.live
    }

    fn copies(&self, session: &mut DagSession, place: Span) -> Result<[Vec<PreparedDag>; 2]> {
        let t = transfers(&moves(self.live, place)?, [self.within, place])?;
        both_ways(session, |s, save| programs(s, &t, save))
    }
}

/// Live state of which some spans lie in `within`, one large buffer, and go by [`transfers`] as those of
/// [`Compact`] do; the others go span by span, as those of [`Linear`].
pub(super) struct Partly<'a> {
    pub live: &'a [Span],
    pub within: Span,
}

impl Partly<'_> {
    /// `(live, kept)` of the spans inside `within`, and of the others.
    // TODO(rusty-bends-overhaul): every span is in one of the two, with its place in the order of all.
    fn split(&self, place: Span) -> Result<[Vec<(Span, Span)>; 2]> {
        let (from, to) = (self.within.address(), self.within.address() + self.within.bytes());
        let (inside, others) = moves(self.live, place)?.into_iter().partition(|(a, _)| a.address() >= from && a.address() + a.bytes() <= to);
        Ok([inside, others])
    }
}

impl LiveState for Partly<'_> {
    fn spans(&self) -> &[Span] {
        self.live
    }

    fn copies(&self, session: &mut DagSession, place: Span) -> Result<[Vec<PreparedDag>; 2]> {
        let [inside, others] = self.split(place)?;
        let t = transfers(&inside, [self.within, place])?;
        let others: Vec<[Span; 2]> = others.into_iter().map(|(a, b)| [a, b]).collect();
        both_ways(session, |s, save| {
            let mut out = programs(s, &t, save)?;
            match copy(s, &others, save) {
                Ok(more) => out.extend(more),
                Err(e) => return Err(preparation_failed(e, release(s, out))),
            }
            Ok(out)
        })
    }
}

/// What `make` prepares in `space` of each of `items`, in order.
// TODO(rusty-bends-overhaul): a failure first gives back all that was prepared before it, each once, also
// behind one that could not be given back.
pub(super) fn each<S, I, T>(
    space: &mut S,
    items: impl IntoIterator<Item = I>,
    mut make: impl FnMut(&mut S, I) -> Result<T>,
    undo: impl Fn(&mut S, T) -> Result<()>,
) -> Result<Vec<T>> {
    let mut out = Vec::new();
    for item in items {
        match make(space, item) {
            Ok(made) => out.push(made),
            Err(e) => return Err(preparation_failed(e, all(out.into_iter().map(|made| undo(space, made))))),
        }
    }
    Ok(out)
}

/// Adds diagnostics without hiding the SDK's error kind from callers.
pub(super) fn preparation_context(
    cause: Box<dyn std::error::Error>,
    describe: impl FnOnce(&dyn std::error::Error) -> String,
) -> Box<dyn std::error::Error> {
    #[derive(Debug)]
    struct Context {
        message: String,
        cause: Box<dyn std::error::Error>,
    }
    impl std::fmt::Display for Context {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(&self.message)
        }
    }
    impl std::error::Error for Context {
        fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
            Some(self.cause.as_ref())
        }
    }
    Box::new(Context { message: describe(cause.as_ref()), cause })
}

/// What `make` prepares of the slots `0 .. ask`, as many as the command space has room for, and
/// how the first one that has no place there failed. `make` gives back what a slot it cannot
/// finish took.
// TODO(rusty-bends-overhaul): the slots are the first ones, all whole; a want of command space
// never fails the load, and any other failure does.
pub(super) fn as_many<S, T>(
    space: &mut S,
    ask: u64,
    mut make: impl FnMut(&mut S, usize) -> Result<T>,
) -> Result<(Vec<T>, Option<PacketError>)> {
    let mut out = Vec::new();
    for i in 0..ask as usize {
        match make(space, i) {
            Ok(slot) => out.push(slot),
            Err(e) => match e.downcast_ref() {
                Some(full @ PacketError::CommandSpace) => return Ok((out, Some(*full))),
                _ => return Err(e),
            },
        }
    }
    Ok((out, None))
}

/// Whether a program failed only for want of shared command pages, by the text of its error: no free run
/// of pages at all, or a fused program that did not compile into the largest free run the session offered
/// (the SDK plans into a smaller run and reports the overflow as a packet length; planning changes no
/// session state). The caller says before such an error how many `pages available)` there were.
/// Not where the program that found no room left others behind ([`preparation_failed`]).
// TODO(rusty-bends-overhaul): a failed rollback never permits a shortage fallback.
pub(super) fn short_of_pages(e: &str) -> bool {
    !left_something(e)
        && (e.contains(&PacketError::CommandSpace.to_string())
            || e.contains("insufficient contiguous Compact MME table pages")
            || (e.contains("pages available)") && e.contains("invalid packet length or count")))
}

/// `made`, where its `check` passed. Nobody else holds it yet, so any other is given back here.
// TODO(rusty-bends-overhaul): what fails its check is given back once, and a release that fails never hides why.
fn checked<S, T>(space: &mut S, made: T, check: Result<()>, undo: impl FnOnce(&mut S, T) -> Result<()>) -> Result<T> {
    match check {
        Ok(()) => Ok(made),
        Err(e) => Err(preparation_failed(e, undo(space, made))),
    }
}

/// `program`, once the card holds what was planned. Any other is released.
pub(super) fn verified(session: &mut DagSession, program: PreparedDag) -> Result<PreparedDag> {
    let check = session.verify_program(&program).map_err(Into::into);
    checked(session, program, check, |s, p| release(s, [p]))
}

/// Releases every program, also behind one that fails. (A session that takes no more work says so at each,
/// before it touches the card, and that is told once.)
pub(super) fn release(session: &mut DagSession, programs: impl IntoIterator<Item = PreparedDag>) -> Result<()> {
    all(programs.into_iter().map(|p| session.release(p)))
}

/// The `[save, restore]` programs `make` prepares.
pub(super) fn both_ways(
    session: &mut DagSession,
    mut make: impl FnMut(&mut DagSession, bool) -> Result<Vec<PreparedDag>>,
) -> Result<[Vec<PreparedDag>; 2]> {
    let save = make(session, true)?;
    match make(session, false) {
        Ok(restore) => Ok([save, restore]),
        Err(e) => Err(preparation_failed(e, release(session, save))),
    }
}

/// `(live, kept)` of every live span, the kept ones one after another in `place`.
// TODO(rusty-bends-overhaul): the kept spans tile `place` exactly, in order, and none overlaps a
// live span.
pub(super) fn moves(live: &[Span], place: Span) -> Result<Vec<(Span, Span)>> {
    Ok(pieces(live, place, 1)?.remove(0).into_iter().map(|[a, b]| (a, b)).collect())
}

/// One eDMA transfer of `rows` evenly spaced runs of `width` bytes, `pitch` bytes apart on the
/// live side (`0`) and on the kept side (`1`); `sides` are the whole extents, gaps included.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Transfer {
    pub sides: [Span; 2],
    pub rows: u64,
    pub width: u64,
    pub pitch: [u64; 2],
}

/// Rows of one pitched transfer at most (the frame copies of the Qwen3.8 recurrent state, 48
/// rows, are the largest qualified).
const PITCHED_ROWS: u64 = 64;
/// Bytes of one pitched transfer at most: those frame copies move 144 MiB each; parked K/V
/// chunks move up to 256 MiB (eight 32 MiB rows), so a chunk of 32 caches is four commands.
const PITCHED_BYTES: u64 = 256 << 20;
/// Strict upper bound on either side's pitched byte extent (`< 4 GiB`, matching `EdmaTransfer`).
const STRICT_EXTENT_LIMIT: u64 = 1 << 32;

/// Numeric `[base, base + bytes)` extent of one side's enclosing allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Region {
    pub(super) base: u64,
    pub(super) bytes: u64,
}

/// Numeric `(side 0, side 1)` move request passed to the shared checked transfer planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MovePair {
    pub(super) addr0: u64,
    pub(super) bytes0: u64,
    pub(super) addr1: u64,
    pub(super) bytes1: u64,
}

/// Numeric planned transfer returned by the shared checked planner before live `Span::subspan`
/// validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PlannedTransfer {
    pub(super) off0: u64,
    pub(super) len0: u64,
    pub(super) off1: u64,
    pub(super) len1: u64,
    pub(super) rows: u64,
    pub(super) width: u64,
    pub(super) pitch0: u64,
    pub(super) pitch1: u64,
}

/// Hard-failure reasons from the shared checked numeric planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PlanError {
    SizeMismatchOrEmpty,
    OutOfRange,
    Overflow,
}

#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PlanInto {
    Ok(usize),
    BufferTooSmall(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SideOutcome {
    Ok { offset: u64, len: u64 },
    Invalid,
    Overflow,
    ExtentLimit,
    OutOfRange,
}

fn check_range_in_rust(within: Region, addr: u64, bytes: u64) -> SideOutcome {
    if bytes == 0 {
        return SideOutcome::Invalid;
    }
    if within.base.checked_add(within.bytes).is_none() {
        return SideOutcome::Overflow;
    }
    let Some(offset) = addr.checked_sub(within.base) else {
        return SideOutcome::OutOfRange;
    };
    if offset > within.bytes || bytes > within.bytes - offset {
        return SideOutcome::OutOfRange;
    }
    SideOutcome::Ok { offset, len: bytes }
}

fn check_side_in_rust(within: Region, first_addr: u64, rows: u64, width: u64, pitch: u64) -> SideOutcome {
    if rows == 0 || width == 0 || (rows > 1 && pitch < width) {
        return SideOutcome::Invalid;
    }
    if within.base.checked_add(within.bytes).is_none() {
        return SideOutcome::Overflow;
    }
    let Some(span) = (rows - 1).checked_mul(pitch) else {
        return SideOutcome::Overflow;
    };
    let Some(len) = span.checked_add(width) else {
        return SideOutcome::Overflow;
    };
    if len >= STRICT_EXTENT_LIMIT {
        return SideOutcome::ExtentLimit;
    }
    check_range_in_rust(within, first_addr, len)
}

fn check_transfer_in_rust(
    within: [Region; 2],
    addr: [u64; 2],
    rows: u64,
    width: u64,
    pitch: [u64; 2],
) -> Option<PlannedTransfer> {
    if rows == 0 || rows > PITCHED_ROWS || width == 0 || width > LARGEST_COPY || pitch[0] < width || pitch[1] < width {
        return None;
    }
    let payload = rows.checked_mul(width)?;
    if payload > PITCHED_BYTES {
        return None;
    }
    let contiguous = rows == 1 || (pitch[0] == width && pitch[1] == width);
    if contiguous && payload > LARGEST_COPY {
        return None;
    }
    let SideOutcome::Ok { offset: off0, len: len0 } = check_side_in_rust(within[0], addr[0], rows, width, pitch[0]) else {
        return None;
    };
    let SideOutcome::Ok { offset: off1, len: len1 } = check_side_in_rust(within[1], addr[1], rows, width, pitch[1]) else {
        return None;
    };
    Some(PlannedTransfer {
        off0,
        len0,
        off1,
        len1,
        rows,
        width,
        pitch0: pitch[0],
        pitch1: pitch[1],
    })
}

enum StepInRust {
    StartNew(PlannedTransfer),
    Extend(PlannedTransfer),
    SplitLarge {
        off0: u64,
        off1: u64,
        bytes: u64,
        pieces: u64,
        #[cfg(test)]
        last: PlannedTransfer,
    },
}

fn step_move_in_rust(
    within: [Region; 2],
    prev: Option<PlannedTransfer>,
    m: MovePair,
) -> std::result::Result<StepInRust, PlanError> {
    if m.bytes0 != m.bytes1 || m.bytes0 == 0 {
        return Err(PlanError::SizeMismatchOrEmpty);
    }
    let w = m.bytes0;
    let off0 = match check_range_in_rust(within[0], m.addr0, w) {
        SideOutcome::Ok { offset, .. } => offset,
        SideOutcome::Overflow => return Err(PlanError::Overflow),
        _ => return Err(PlanError::OutOfRange),
    };
    let off1 = match check_range_in_rust(within[1], m.addr1, w) {
        SideOutcome::Ok { offset, .. } => offset,
        SideOutcome::Overflow => return Err(PlanError::Overflow),
        _ => return Err(PlanError::OutOfRange),
    };
    if w > LARGEST_COPY {
        let full = (w - 1) / LARGEST_COPY;
        let pieces = full + 1;
        #[cfg(test)]
        let last = {
            let prefix = full * LARGEST_COPY;
            let last_w = w - prefix;
            PlannedTransfer {
                off0: off0 + prefix,
                len0: last_w,
                off1: off1 + prefix,
                len1: last_w,
                rows: 1,
                width: last_w,
                pitch0: last_w,
                pitch1: last_w,
            }
        };
        return Ok(StepInRust::SplitLarge {
            off0,
            off1,
            bytes: w,
            pieces,
            #[cfg(test)]
            last,
        });
    }
    if let Some(t) = prev {
        if t.width == w && t.rows >= 1 && t.rows < PITCHED_ROWS {
            let new_rows = t.rows + 1;
            if let (Some(gap0), Some(gap1)) = (off0.checked_sub(t.off0), off1.checked_sub(t.off1)) {
                let p0 = if t.rows == 1 { gap0 } else { t.pitch0 };
                let p1 = if t.rows == 1 { gap1 } else { t.pitch1 };
                if p0.checked_mul(t.rows) == Some(gap0) && p1.checked_mul(t.rows) == Some(gap1) {
                    if let (Some(prev_addr0), Some(prev_addr1)) = (
                        within[0].base.checked_add(t.off0),
                        within[1].base.checked_add(t.off1),
                    ) {
                        if let Some(extended) = check_transfer_in_rust(within, [prev_addr0, prev_addr1], new_rows, w, [p0, p1]) {
                            return Ok(StepInRust::Extend(extended));
                        }
                    }
                }
            }
        }
    }
    Ok(StepInRust::StartNew(PlannedTransfer {
        off0,
        len0: w,
        off1,
        len1: w,
        rows: 1,
        width: w,
        pitch0: w,
        pitch1: w,
    }))
}

#[cfg(test)]
fn plan_into_in_rust(
    within: [Region; 2],
    moves: &[MovePair],
    out: &mut [PlannedTransfer],
) -> std::result::Result<PlanInto, PlanError> {
    let mut written = 0usize;
    let mut needed = 0u64;
    let mut truncated = false;
    let mut prev: Option<PlannedTransfer> = None;
    for &m in moves {
        match step_move_in_rust(within, prev, m)? {
            StepInRust::Extend(t) => {
                prev = Some(t);
                if !truncated && written > 0 {
                    out[written - 1] = t;
                }
            }
            StepInRust::StartNew(t) => {
                needed = needed.checked_add(1).ok_or(PlanError::Overflow)?;
                prev = Some(t);
                if !truncated && written < out.len() {
                    out[written] = t;
                    written += 1;
                } else {
                    truncated = true;
                }
            }
            StepInRust::SplitLarge { off0, off1, bytes, pieces, last } => {
                needed = needed.checked_add(pieces).ok_or(PlanError::Overflow)?;
                let room = (out.len() - written) as u64;
                if !truncated && pieces <= room {
                    for k in 0..pieces {
                        let delta = k * LARGEST_COPY;
                        let w = (bytes - delta).min(LARGEST_COPY);
                        out[written] = PlannedTransfer {
                            off0: off0 + delta,
                            len0: w,
                            off1: off1 + delta,
                            len1: w,
                            rows: 1,
                            width: w,
                            pitch0: w,
                            pitch1: w,
                        };
                        written += 1;
                    }
                } else {
                    truncated = true;
                }
                prev = Some(last);
            }
        }
    }
    if truncated {
        Ok(PlanInto::BufferTooSmall(needed))
    } else {
        Ok(PlanInto::Ok(usize::try_from(needed).map_err(|_| PlanError::Overflow)?))
    }
}

/// Rust control for the shared checked two-sided prefix transfer planner.
/// Used directly when `rattle` is disabled, when `GAUDIUM_RATTLE=rust`, in `GAUDIUM_RATTLE=both`
/// comparison, and after `before_a_card()` closes OpenRattle for a process that opens a card.
// TODO(rusty-bends-overhaul): every accepted transfer has checked offsets, pitched extents
// `(rows - 1) * pitch + width < 2^32` inside `within` on both sides, `1 <= rows <= 64`,
// `rows * width <= 256 MiB`, and contiguous payload `<= 32 MiB`; illegal moves always fail.
fn plan_in_rust(within: [Region; 2], moves: &[MovePair]) -> std::result::Result<Vec<PlannedTransfer>, PlanError> {
    let mut out: Vec<PlannedTransfer> = Vec::new();
    for &m in moves {
        match step_move_in_rust(within, out.last().copied(), m)? {
            StepInRust::Extend(t) => {
                if let Some(last) = out.last_mut() {
                    *last = t;
                }
            }
            StepInRust::StartNew(t) => out.push(t),
            StepInRust::SplitLarge { off0, off1, bytes, pieces, .. } => {
                let count = usize::try_from(pieces).map_err(|_| PlanError::Overflow)?;
                out.reserve(count);
                for k in 0..pieces {
                    let delta = k * LARGEST_COPY;
                    let w = (bytes - delta).min(LARGEST_COPY);
                    out.push(PlannedTransfer {
                        off0: off0 + delta,
                        len0: w,
                        off1: off1 + delta,
                        len1: w,
                        rows: 1,
                        width: w,
                        pitch0: w,
                        pitch1: w,
                    });
                }
            }
        }
    }
    Ok(out)
}

/// Runs the shared checked numeric planner via OpenRattle before card open (when `rattle` is
/// enabled on Linux x86_64) and falls back cleanly to the Rust control when `rattle` is disabled,
/// `GAUDIUM_RATTLE=rust`, or after `before_a_card()`.
#[cfg_attr(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"), track_caller)]
pub(super) fn plan_transfers_numeric(
    within: [Region; 2],
    moves: &[MovePair],
) -> std::result::Result<Vec<PlannedTransfer>, PlanError> {
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    {
        use gaudium_base::both::{self, Part, Same};
        let bytes = moves.len().saturating_mul(std::mem::size_of::<MovePair>());
        return both::run(
            Part::Bounds,
            bytes,
            || Same(plan_in_rust(within, moves)),
            || Same(rattle::plan_in_rattle(within, moves)),
        )
        .0;
    }
    #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
    plan_in_rust(within, moves)
}

#[cfg_attr(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"), track_caller)]
fn plan_span_moves(moves: &[(Span, Span)], within: [Region; 2]) -> Result<Vec<PlannedTransfer>> {
    let map_err = |e: PlanError| -> Box<dyn std::error::Error> {
        match e {
            PlanError::SizeMismatchOrEmpty => "a Direct state copy changes size".into(),
            PlanError::OutOfRange => "a transfer outside its allocation".into(),
            PlanError::Overflow => "transfer overflow".into(),
        }
    };
    const STACK_MOVES: usize = 64;
    if moves.len() <= STACK_MOVES {
        let mut buf = [MovePair { addr0: 0, bytes0: 0, addr1: 0, bytes1: 0 }; STACK_MOVES];
        for (dst, &(a, b)) in buf[..moves.len()].iter_mut().zip(moves) {
            *dst = MovePair {
                addr0: a.address(),
                bytes0: a.bytes(),
                addr1: b.address(),
                bytes1: b.bytes(),
            };
        }
        return plan_transfers_numeric(within, &buf[..moves.len()]).map_err(map_err);
    }
    let pairs: Vec<MovePair> = moves
        .iter()
        .map(|&(a, b)| MovePair {
            addr0: a.address(),
            bytes0: a.bytes(),
            addr1: b.address(),
            bytes1: b.bytes(),
        })
        .collect();
    plan_transfers_numeric(within, &pairs).map_err(map_err)
}

impl Transfer {
    fn contiguous(&self) -> bool {
        self.rows == 1 || self.pitch == [self.width; 2]
    }

    /// The transfer live to kept (`save`) or back.
    fn edma(&self, save: bool) -> Result<EdmaTransfer> {
        let (a, b) = if save { (0, 1) } else { (1, 0) };
        if self.contiguous() {
            let n = u32::try_from(self.rows * self.width)?;
            return Ok(EdmaTransfer::linear(self.sides[a], self.sides[b], n, Element::U32)?);
        }
        Ok(EdmaTransfer::pitched(
            self.sides[a],
            self.sides[b],
            u32::try_from(self.rows)?,
            u32::try_from(self.width)?,
            [u32::try_from(self.pitch[a])?, u32::try_from(self.pitch[b])?],
            Element::U32,
        )?)
    }
}

/// The moves (`(live, kept)`, in order) as few transfers. A run of moves of one width whose live
/// spans and kept spans are each evenly spaced, rising, and no closer than that width, is one
/// pitched transfer of up to [`PITCHED_ROWS`] rows and [`PITCHED_BYTES`], an extent below 4 GiB on each side
/// (inside `within`, the live and the kept allocation); a run contiguous on both sides is one
/// linear transfer of at most [`LARGEST_COPY`] bytes, and a move longer than that is split.
// TODO(rusty-bends-overhaul): the transfers copy every byte of every move once and no other
// byte: each one's rows are exactly a run of consecutive moves (or pieces of one move), and
// each extent lies inside its allocation.
#[cfg_attr(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"), track_caller)]
pub(super) fn transfers(moves: &[(Span, Span)], within: [Span; 2]) -> Result<Vec<Transfer>> {
    let regions = [
        Region { base: within[0].address(), bytes: within[0].bytes() },
        Region { base: within[1].address(), bytes: within[1].bytes() },
    ];
    let planned = plan_span_moves(moves, regions)?;
    let mut out = Vec::with_capacity(planned.len());
    for p in planned {
        out.push(Transfer {
            sides: [
                within[0].subspan(p.off0, p.len0)?,
                within[1].subspan(p.off1, p.len1)?,
            ],
            rows: p.rows,
            width: p.width,
            pitch: [p.pitch0, p.pitch1],
        });
    }
    Ok(out)
}

/// The transfers in programs, in order: a program holds at most [`COPIES_PER_PROGRAM`] of them,
/// and none whose extent overlaps another's on either side (each program drains before the
/// next starts). Returns the index of each program's first transfer.
// TODO(rusty-bends-overhaul): every transfer is in exactly one program, in order, and no two
// transfers of one program overlap on either side.
pub(super) fn program_starts(transfers: &[Transfer]) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut open: Vec<[Span; 2]> = Vec::new();
    for (i, t) in transfers.iter().enumerate() {
        let clash = open.iter().any(|o| o.iter().any(|x| t.sides.iter().any(|y| x.overlaps(*y))));
        if open.is_empty() || clash || open.len() >= COPIES_PER_PROGRAM {
            starts.push(i);
            open.clear();
        }
        open.push(t.sides);
    }
    starts
}

/// Command pages the programs of `transfers`, both ways, take: one per transfer. (The measured
/// pages of the earlier Qwen3.8 Direct prefix copies, 62 and 126 in 22 and 24 programs, equal
/// their eDMA commands, linear and pitched alike; a program adds none.)
pub(super) fn pages(transfers: &[Transfer]) -> usize {
    2 * transfers.len()
}

/// Programs of all `moves`, from the first span of each to the second, for spans that nothing else of
/// them writes: one, or as many as [`counted`] asks for. (Rows of buffers that lie between one another
/// are read together here, which [`programs`] keeps apart.)
// TODO(rusty-bends-overhaul): no two moves write one byte, and none writes a byte another one reads.
pub(super) fn one_way(session: &mut DagSession, moves: &[(Span, Span)], within: [Span; 2]) -> Result<Vec<PreparedDag>> {
    let (all, depth) = (transfers(moves, within)?, session.completion_depth());
    each(session, counted(&all, depth), |s, part| program(s, part, true), |s, p| release(s, [p]))
}

/// The transfers in parts of one program each. The card counts what a program has done in a group of
/// `depth`, and one that would reach it is refused.
// TODO(rusty-bends-overhaul): every transfer is in one part, in order, and each part has fewer than `depth`.
fn counted(transfers: &[Transfer], depth: u32) -> std::slice::Chunks<'_, Transfer> {
    transfers.chunks((depth as usize).saturating_sub(1).max(1))
}

/// One program of `transfers`, live to kept (`save`) or back.
fn program(session: &mut DagSession, transfers: &[Transfer], save: bool) -> Result<PreparedDag> {
    let copy = |t: &Transfer| Ok(Node { op: Operation::Edma(t.edma(save)?), after: vec![] });
    let nodes = transfers.iter().map(copy).collect::<Result<Vec<_>>>()?;
    let program = session.prepare(|_| Ok(nodes))?;
    verified(session, program)
}

pub(super) fn programs(session: &mut DagSession, transfers: &[Transfer], save: bool) -> Result<Vec<PreparedDag>> {
    let starts = program_starts(transfers);
    let ends = starts.iter().skip(1).copied().chain([transfers.len()]);
    each(
        session,
        starts.iter().zip(ends),
        |session, (&first, end)| program(session, &transfers[first..end], save),
        |s, p| release(s, [p]),
    )
}

pub(super) struct Snapshots {
    table: PrefixCache,
    slots: Vec<Slot>,
    /// Where the slots lie, one after another, and their allocation when it is their own.
    places: Vec<Span>,
    pool: Option<ResidentBuffer>,
    /// The state each of them is a copy of, span after span.
    live: Vec<Span>,
    park: Option<Parking>,
    host: Option<HostSide>,
    disk: Option<Disk>,
    /// Rows a tile or a step writes at most from its first one on, for an engine that saves a prompt
    /// behind the request that drops it ([`Self::saving_behind`]), and the part of the steps' time for that.
    reach: u64,
    share: Share,
    /// When the last step began.
    stepped: Option<Instant>,
    /// The request reads its prompt from this row on, since then.
    reading: Option<(u64, Instant)>,
    /// Rows of the request's prompt came from host memory, a parking slot or the disk.
    came: bool,
}

/// Rows an engine only ever appends (full-attention K/V). Each cache is `chunks` chunks of one
/// size, and chunk `c` of every cache holds the rows `c * chunk_rows .. (c + 1) * chunk_rows`,
/// in whatever order inside it: a copy of whole chunks moves whole rows.
#[derive(Debug, Clone)]
pub(super) struct Rows {
    pub caches: Vec<Span>,
    pub chunks: u64,
    pub chunk_rows: u64,
    /// The allocation the caches lie in, when a chunk of every cache moves by [`transfers`]
    /// (evenly spaced caches: a few pitched transfers), not one linear copy per cache.
    pub compact: Option<Span>,
}

impl Rows {
    fn within(&self) -> Result<Span> {
        Ok(self.compact.ok_or("no allocation for compact row copies")?)
    }

    /// Bytes of one chunk of each cache.
    // TODO(rusty-bends-overhaul): every cache is `chunks` cache-line aligned chunks of one size
    // that holds a whole number of bytes per row, and no two caches overlap.
    pub(super) fn chunk_each(&self) -> Result<Vec<u64>> {
        let each = chunk_sizes(self)?;
        if each.iter().any(|n| !n.is_multiple_of(self.chunk_rows))
            || self.caches.iter().enumerate().any(|(i, a)| self.caches[..i].iter().any(|b| a.overlaps(*b)))
        {
            return Err("K/V caches are not whole chunks of whole rows".into());
        }
        Ok(each)
    }

    /// Bytes of one chunk of one cache, and of one row of it, of caches of one size.
    pub(super) fn chunk_bytes(&self) -> Result<(u64, u64)> {
        let each = self.chunk_each()?;
        if each.iter().any(|&n| n != each[0]) {
            return Err("K/V caches are not whole chunks of one size".into());
        }
        Ok((each[0], each[0] / self.chunk_rows))
    }

    /// `(runs, bytes of a row of each)` of these caches in a parking slot: a run each when they
    /// have one size, else one run whose rows are a row of every cache.
    fn runs(&self) -> Result<(u64, u64)> {
        let each = self.chunk_each()?;
        Ok(match self.chunk_bytes() {
            Ok((_, row)) => (each.len() as u64, row),
            Err(_) => (1, each.iter().sum::<u64>() / self.chunk_rows),
        })
    }

    /// The parking geometry of these rows and of `state_bytes` of live state, prefilled in tiles
    /// of `tile` rows.
    pub(super) fn geometry(&self, tile: u64, state_bytes: u64) -> Result<park_tier::ParkGeometry> {
        let (runs, row_bytes) = self.runs()?;
        if tile == 0 || !self.chunk_rows.is_multiple_of(tile) {
            return Err(format!("a K/V chunk of {} rows is no whole number of {tile}-row tiles", self.chunk_rows).into());
        }
        Ok(park_tier::ParkGeometry {
            caches: runs,
            heads: 1,
            row_bytes,
            uniform_rows: true,
            tile,
            state_bytes,
            ring_bytes: 0,
        })
    }
}

/// The parking plan of a Direct load (`--prefix-park-gb`): slots of whole chunks, at least the
/// rows asked for and at most the context's, with `kept` positions kept on the card, beside
/// `base_planned` bytes of the rest of the plan in `usable` (`None`: what is asked).
pub(super) fn park_plan(
    cfg: &crate::prefix_park::Config,
    rows: &Rows,
    tile: u64,
    state_bytes: u64,
    kept: u64,
    base_planned: u64,
    usable: Option<u64>,
) -> Result<ParkPlan> {
    let g = rows.geometry(tile, state_bytes)?;
    let whole = cfg
        .rows
        .div_ceil(rows.chunk_rows)
        .min(rows.chunks)
        .checked_mul(rows.chunk_rows)
        .ok_or("park rows overflow")?;
    let asked = *cfg;
    let cfg = crate::prefix_park::Config { rows: whole, ..asked };
    park_tier::plan(&cfg, &g, 1, kept, base_planned, usable).map_err(|e| {
        format!(
            "{} {:.2} with {} {} ({whole} rows in whole chunks of {}): {e}",
            crate::prefix_park::FLAG_GB,
            asked.bytes as f64 / (1u64 << 30) as f64,
            crate::prefix_park::FLAG_ROWS,
            asked.rows,
            rows.chunk_rows,
        )
        .into()
    })
}

/// The parking plan of a Direct load: the one a worker was `told` (`(parking slots, rows per
/// slot)`, as its parent planned and admitted it), or what `ask` (`--prefix-park-gb`) gets
/// beside `base` bytes of the rest of the plan in `usable` HBM (`None`: what is asked). `None`:
/// nothing is parked. Parking gives way to the context: when not even one slot fits, the load of
/// `what` parks nothing and the log has the numbers.
// TODO(rusty-bends-overhaul): an ask never refuses a load; only a plan a worker was told and
// cannot build does.
#[allow(clippy::too_many_arguments)]
pub(super) fn park_from(
    what: &str,
    told: Option<(u64, u64)>,
    ask: Option<&crate::prefix_park::Config>,
    rows: &Rows,
    tile: u64,
    state_bytes: u64,
    kept: u64,
    base: u64,
    usable: Option<u64>,
) -> Result<Option<ParkPlan>> {
    Ok(match (told, ask) {
        (Some((0, _)), _) | (None, None) => None,
        (Some((n, slot_rows)), _) => {
            let all = crate::prefix_park::Config { bytes: u64::MAX, rows: slot_rows, copy: Default::default() };
            let p = park_plan(&all, rows, tile, state_bytes, kept, 0, None)?;
            if p.slot_rows() != slot_rows || n > p.slots {
                return Err("the parking plan a worker was told is not its layout's".into());
            }
            Some(ParkPlan { slots: n, ..p })
        }
        (None, Some(ask)) => match park_plan(ask, rows, tile, state_bytes, kept, base, usable) {
            Ok(p) => Some(p),
            Err(e) => {
                note(format!("[gaudium] {what} prefix park: off: {e}"));
                None
            }
        },
    })
}

/// Parking on a Direct engine: the tier, and its copies, prepared at load.
struct Parking {
    tier: ParkTier,
    rows: Rows,
    /// Per parking slot: per chunk, the copies of its rows out to the slot and back.
    chunks: Vec<Vec<[Vec<PreparedDag>; 2]>>,
    /// Per parking slot: the copies of the live state out to the slot and back.
    state: Vec<[Vec<PreparedDag>; 2]>,
    /// Bytes of one chunk of every cache, and of the live state.
    chunk_bytes: u64,
    state_bytes: u64,
}

/// Linear copies in one program at most (the reset copy budget the Direct copies were
/// qualified with), and the largest one.
const COPIES_PER_PROGRAM: usize = 32;
const LARGEST_COPY: u64 = 32 << 20;

/// `[from, to]` of the rows of chunk `c` of every cache in parking slot `slot` of the arena
/// `arena` laid out by `at`, which holds `tiles_per_chunk` tiles of a chunk.
// TODO(rusty-bends-overhaul): a chunk's rows of the caches of run `r` go one after another to the
// slot's place of the run's tiles `c * tiles_per_chunk ..`, which follow one another inside the
// slot's row area; no two places overlap, and none overlaps a cache.
fn chunk_pieces(at: &SlotLayout, arena: Span, rows: &Rows, slot: usize, c: u64) -> Result<Vec<[Span; 2]>> {
    let ((runs, row_bytes), each) = (rows.runs()?, rows.chunk_each()?);
    let p = &at.plan;
    let tiles = rows.chunk_rows / p.tile.max(1);
    if c >= rows.chunks || p.runs != runs || tiles == 0 || tiles.checked_mul(p.piece) != Some(row_bytes * rows.chunk_rows) {
        return Err(format!("chunk {c} has no place in a parking slot").into());
    }
    let (first, last) = (c * tiles, c * tiles + tiles - 1);
    // where the next cache of a run of several goes, behind the one before it
    let mut inside = 0;
    rows.caches
        .iter()
        .zip(each)
        .enumerate()
        .map(|(i, (&cache, bytes))| {
            let run = if runs == 1 { 0 } else { i as u64 };
            let addr = at.piece_addr(slot, run, first)?;
            if at.piece_addr(slot, run, last)? != addr + (tiles - 1) * p.piece {
                return Err("a chunk's tiles do not follow one another in a slot".into());
            }
            let place = addr.checked_sub(arena.address()).ok_or("slot below the arena")? + inside;
            if runs == 1 {
                inside += bytes;
            }
            let to = arena.subspan(place, bytes)?;
            let from = cache.subspan(c * bytes, bytes)?;
            if to.overlaps(from) {
                return Err("a parking slot overlaps the K/V caches".into());
            }
            Ok([from, to])
        })
        .collect()
}

/// The transfers of one chunk's `pieces` (`[device, slot]`) of compact rows.
fn chunk_transfers(pieces: &[[Span; 2]], rows: &Rows, arena: Span) -> Result<Vec<Transfer>> {
    transfers(&pieces.iter().map(|&[a, b]| (a, b)).collect::<Vec<_>>(), [rows.within()?, arena])
}

/// Command pages, both ways, of the parking copies [`Parking::prepare`] prepares for compact
/// `rows` and the compact `live` state (in the same allocation as the rows), with the arena of
/// `plan` at `arena`.
pub(super) fn park_pages(rows: &Rows, live: &[Span], plan: ParkPlan, arena: Span) -> Result<usize> {
    let at = SlotLayout { base: arena.address(), plan };
    let tiles = rows.chunk_rows / plan.tile.max(1);
    if tiles == 0 || arena.bytes() != plan.bytes() {
        return Err("the parking plan is not this engine's".into());
    }
    let mut n = 0;
    for i in 0..plan.slots as usize {
        for c in 0..plan.cap_tiles / tiles {
            n += pages(&chunk_transfers(&chunk_pieces(&at, arena, rows, i, c)?, rows, arena)?);
        }
        let slot = at.slot_addr(i)? - arena.address();
        let place = arena.subspan(slot + at.state_off(), slot_bytes(live))?;
        n += pages(&transfers(&moves(live, place)?, [rows.within()?, place])?);
    }
    Ok(n)
}

/// `(from, to)` linear copies of `pieces` (`[device, slot]`) out to the slot (`save`) or back,
/// of at most [`LARGEST_COPY`] bytes each.
// TODO(rusty-bends-overhaul): the copies cover each piece once, in order, and none is longer
// than the qualified copy.
fn split_copies(pieces: &[[Span; 2]], save: bool) -> Result<Vec<(Span, Span)>> {
    let mut copies = Vec::new();
    for &[dev, kept] in pieces {
        let (from, to) = if save { (dev, kept) } else { (kept, dev) };
        if from.bytes() != to.bytes() || from.bytes() == 0 {
            return Err("a Direct parking copy changes size".into());
        }
        let mut off = 0;
        while off < from.bytes() {
            let n = (from.bytes() - off).min(LARGEST_COPY);
            copies.push((from.subspan(off, n)?, to.subspan(off, n)?));
            off += n;
        }
    }
    Ok(copies)
}

/// Programs that run [`split_copies`], [`COPIES_PER_PROGRAM`] to a program.
fn chunk_copies(session: &mut DagSession, pieces: &[[Span; 2]], save: bool) -> Result<Vec<PreparedDag>> {
    each(
        session,
        split_copies(pieces, save)?.chunks(COPIES_PER_PROGRAM),
        |session, batch| {
            let nodes = batch
                .iter()
                .map(|&(a, b)| {
                    let op = EdmaTransfer::linear(a, b, u32::try_from(a.bytes())?, Element::U32)?;
                    Ok(Node { op: Operation::Edma(op), after: vec![] })
                })
                .collect::<Result<Vec<_>>>()?;
            let program = session.prepare(|_| Ok(nodes))?;
            verified(session, program)
        },
        |s, p| release(s, [p]),
    )
}

pub(super) fn run_checked(session: &mut DagSession, program: &PreparedDag, guard: Guard) -> Result<()> {
    guard()?;
    let r = session.run(program)?;
    if r.mme_patched != 0 || r.mme_skipped != 0 || r.mme_passthrough != 0 {
        return Err("unexpected matrix work during a Direct prefix copy".into());
    }
    Ok(())
}

impl Parking {
    /// The parking slots of `plan`, as many as the command space has room for (`None`: not one);
    /// the memory of all of them stays what was planned.
    fn prepare(session: &mut DagSession, rows: Rows, live: &dyn LiveState, plan: ParkPlan, guard: Guard) -> Result<Option<Self>> {
        let chunk_bytes = rows.chunk_each()?.iter().sum();
        let state_bytes = live.bytes();
        let tiles = rows.chunk_rows / plan.tile.max(1);
        if plan.slots == 0
            || plan.state_bytes != state_bytes
            || plan.ring_bytes != 0
            || tiles == 0
            || !plan.cap_tiles.is_multiple_of(tiles)
        {
            return Err("the parking plan is not this engine's".into());
        }
        guard()?;
        let arena = session.alloc_hbm(plan.bytes())?.span();
        let at = SlotLayout { base: arena.address(), plan };
        let give = |s: &mut DagSession, both: [Vec<PreparedDag>; 2]| release(s, both.into_iter().flatten());
        let (slots, full) = as_many(session, plan.slots, |session, i| {
            let per = each(
                session,
                0..plan.cap_tiles / tiles,
                |session, c| {
                    guard()?;
                    let parts = chunk_pieces(&at, arena, &rows, i, c)?;
                    if rows.compact.is_some() {
                        let t = chunk_transfers(&parts, &rows, arena)?;
                        both_ways(session, |s, save| programs(s, &t, save))
                    } else {
                        both_ways(session, |s, save| chunk_copies(s, &parts, save))
                    }
                },
                give,
            )?;
            let slot = at.slot_addr(i)? - arena.address();
            match live.copies(session, arena.subspan(slot + at.state_off(), state_bytes)?) {
                Ok(state) => Ok((per, state)),
                Err(e) => Err(preparation_failed(e, all(per.into_iter().map(|both| give(session, both))))),
            }
        })?;
        if let Some(full) = full {
            note(fewer("prefix park", "parking slot", slots.len(), plan.slots, full, session));
        }
        if slots.is_empty() {
            return Ok(None);
        }
        let plan = ParkPlan { slots: slots.len() as u64, ..plan };
        let (chunks, state) = slots.into_iter().unzip();
        Ok(Some(Self { tier: ParkTier::new(arena.address(), plan, true, 0, false), rows, chunks, state, chunk_bytes, state_bytes }))
    }

    /// The tier, and the engine as the site of its copies.
    fn site<'a>(
        &'a mut self,
        session: &'a mut DagSession,
        table: &'a mut PrefixCache,
        slots: &'a [Slot],
        host: Option<&'a mut HostSide>,
        guard: Guard<'a>,
    ) -> (&'a mut ParkTier, DirectSite<'a>) {
        let Self { tier, rows, chunks, state, chunk_bytes, state_bytes } = self;
        (tier, DirectSite { session, table, slots, host, chunks, state, rows, chunk_bytes: *chunk_bytes, state_bytes: *state_bytes, guard })
    }

    fn programs(&self) -> impl Iterator<Item = &PreparedDag> {
        self.chunks.iter().flatten().flatten().flatten().chain(self.state.iter().flatten().flatten())
    }
}

/// The log line of a load that keeps `n` of `ask` slots because the programs of their copies find
/// the command space `full`.
fn fewer(what: &str, slot: &str, n: usize, ask: u64, full: PacketError, session: &DagSession) -> String {
    format!(
        "[gaudium] {what}: {n} of {ask} {slot}(s): the copies of the next one do not fit beside the engine's own programs ({full}: {} of {} pages free)",
        session.free_command_pages(),
        session.total_command_pages(),
    )
}

/// A Direct engine as a parking site: its table, its kept slots and the parking copies.
struct DirectSite<'a> {
    session: &'a mut DagSession,
    table: &'a mut PrefixCache,
    slots: &'a [Slot],
    /// Host memory that may still lack some of a prompt on the card.
    host: Option<&'a mut HostSide>,
    chunks: &'a [Vec<[Vec<PreparedDag>; 2]>],
    state: &'a [[Vec<PreparedDag>; 2]],
    rows: &'a Rows,
    chunk_bytes: u64,
    state_bytes: u64,
    guard: Guard<'a>,
}

/// The chunks of `chunk_rows` rows that hold the rows of the `tile`-row tiles `from .. to`. A copy
/// of them moves more rows than asked only at the two ends: below `from`, rows the two places
/// already share (`pk_save_first`, `pk_restore_from`), and past `to`, rows nothing that the copy
/// describes reads (a prefill writes them again before a later row reads them).
// TODO(rusty-bends-overhaul): the chunks cover the tiles, and start no later than `from`'s chunk.
fn chunk_range(tile: u64, chunk_rows: u64, from: u64, to: u64) -> std::ops::Range<usize> {
    let tiles = (chunk_rows / tile.max(1)).max(1);
    (from / tiles) as usize..to.div_ceil(tiles) as usize
}

impl DirectSite<'_> {
    fn chunk_range(&self, from: u64, to: u64) -> std::ops::Range<usize> {
        chunk_range(self.table.tile(), self.rows.chunk_rows, from, to)
    }

    /// Runs the copies of `slot`'s chunks `range` (`save`: out to it), and reports the bytes.
    fn copy_rows(&mut self, slot: usize, range: std::ops::Range<usize>, save: bool) -> Result<u64> {
        let chunks = self.chunks;
        let programs = chunks.get(slot).and_then(|c| c.get(range.clone())).ok_or("rows past a parking slot")?;
        for per in programs {
            for program in &per[usize::from(!save)] {
                run_checked(self.session, program, self.guard)?;
            }
        }
        Ok(range.len() as u64 * self.chunk_bytes)
    }

    /// Runs one of the engine's slot copies (`save`: the live state into slot `i`).
    fn copy_kept(&mut self, i: usize, save: bool) -> Result<()> {
        let slots = self.slots;
        let slot = slots.get(i).ok_or("invalid Direct prefix slot")?;
        for program in if save { &slot.save } else { &slot.restore } {
            run_checked(self.session, program, self.guard)?;
        }
        Ok(())
    }

    /// Runs the copy of the live state out to parking slot `slot` (`save`) or back.
    fn copy_state(&mut self, slot: usize, save: bool) -> Result<()> {
        let state = self.state;
        let pair = state.get(slot).ok_or("no such parking slot")?;
        for program in &pair[usize::from(!save)] {
            run_checked(self.session, program, self.guard)?;
        }
        Ok(())
    }
}

fn stats(t0: Instant, bytes: u64, ranges: u64) -> HbmCopyStats {
    let s = t0.elapsed().as_secs_f64();
    HbmCopyStats { edma: true, bytes, ranges, commands: ranges, wait_s: s, wall_s: s, ..HbmCopyStats::default() }
}

impl ParkSite for DirectSite<'_> {
    fn table(&self) -> &PrefixCache {
        self.table
    }

    fn table_mut(&mut self) -> &mut PrefixCache {
        self.table
    }

    fn row_tiles(&self) -> u64 {
        self.rows.chunks * (self.rows.chunk_rows / self.table.tile().max(1))
    }

    // The live state is the way between a kept slot and a parking slot. Nothing reads it before
    // the request's plan has put its own resume state there (a request that resumes nowhere
    // reads no ring row it has not written).
    fn park(&mut self, slot: usize, from: u64, to: u64, kept: usize) -> std::result::Result<HbmCopyStats, String> {
        (|| -> Result<HbmCopyStats> {
            let t0 = Instant::now();
            let range = self.chunk_range(from, to);
            let ranges = range.len() as u64 * self.rows.caches.len() as u64 + 1;
            self.copy_kept(kept, false)?;
            let bytes = self.copy_rows(slot, range, true)?;
            self.copy_state(slot, true)?;
            Ok(stats(t0, bytes + self.state_bytes, ranges))
        })()
        .map_err(|e| e.to_string())
    }

    fn unpark(
        &mut self,
        slot: usize,
        from: u64,
        to: u64,
        kept: Option<usize>,
        _ring: bool,
    ) -> std::result::Result<HbmCopyStats, String> {
        (|| -> Result<HbmCopyStats> {
            let t0 = Instant::now();
            let range = self.chunk_range(from, to);
            if let Some(host) = self.host.as_mut() {
                let rows = (range.end as u64).saturating_mul(self.rows.chunk_rows);
                host.before(self.session, self.table.tile(), rows, kept, self.guard)?;
            }
            let mut ranges = range.len() as u64 * self.rows.caches.len() as u64;
            let mut bytes = self.copy_rows(slot, range, false)?;
            if let Some(k) = kept {
                self.copy_state(slot, false)?;
                self.copy_kept(k, true)?;
                bytes += self.state_bytes;
                ranges += 1;
            }
            Ok(stats(t0, bytes, ranges))
        })()
        .map_err(|e| e.to_string())
    }
}

/// Bytes of one copy of `live`.
pub(super) fn slot_bytes(live: &[Span]) -> u64 {
    live.iter().map(|s| s.bytes()).sum()
}

// TODO(rusty-bends-overhaul): the slots are disjoint parts of the pool, no slot overlaps the
// live state, and a slot's pieces cover the live spans once, in order.
fn pieces(live: &[Span], pool: Span, count: u64) -> Result<Vec<Vec<[Span; 2]>>> {
    let bytes = slot_bytes(live);
    let aligned = |s: Span| s.address().is_multiple_of(CACHE_LINE) && s.bytes().is_multiple_of(CACHE_LINE);
    if bytes == 0
        || bytes.checked_mul(count) != Some(pool.bytes())
        || !aligned(pool)
        || live.iter().any(|&s| s.bytes() == 0 || !aligned(s) || s.overlaps(pool))
    {
        return Err("invalid Direct prefix allocation".into());
    }
    (0..count)
        .map(|n| {
            let mut at = n * bytes;
            live.iter()
                .map(|&from| {
                    let to = pool.subspan(at, from.bytes())?;
                    at += from.bytes();
                    Ok([from, to])
                })
                .collect()
        })
        .collect()
}

/// Copies one pipelined eDMA program takes: one sync counter each, and the pipeline has two.
const PIPELINED_COPIES: usize = 2;

/// The copies of `pieces` (live to kept: `save`) as the nodes of each pipelined program, in order.
// TODO(rusty-bends-overhaul): every piece is in exactly one program, in order, and no program
// holds more copies than the eDMA pipeline has counters.
fn copy_nodes(pieces: &[[Span; 2]], save: bool) -> Result<Vec<Vec<Node>>> {
    let node = |&[live, kept]: &[Span; 2]| {
        let (from, to) = if save { (live, kept) } else { (kept, live) };
        // A copy of bytes: the state may mix formats.
        let op = EdmaTransfer::linear(from, to, u32::try_from(from.bytes())?, Element::U32)?;
        Ok(Node { op: Operation::Edma(op), after: vec![] })
    };
    pieces.chunks(PIPELINED_COPIES).map(|c| c.iter().map(node).collect()).collect()
}

/// Pipelined programs for `copies`, in order, [`PIPELINED_COPIES`] to a program: all of them, or
/// none stays prepared.
pub(super) fn copy_programs(session: &mut DagSession, copies: &[EdmaTransfer]) -> Result<Vec<PreparedDag>> {
    let nodes = |c: &[EdmaTransfer]| c.iter().map(|&op| Node { op: Operation::Edma(op), after: vec![] }).collect();
    each(session, copies.chunks(PIPELINED_COPIES).map(nodes), copy_program, |s, p| release(s, [p]))
}

fn copy_program(session: &mut DagSession, nodes: Vec<Node>) -> Result<PreparedDag> {
    let program = session.prepare_edma_pipeline_host_clear(|_| Ok(nodes))?;
    if program.uses_compact_mme() || program.edma_workers() == 0 || program.increments() == 0 {
        return checked(session, program, Err("invalid Direct prefix transfer".into()), |s, p| release(s, [p]));
    }
    verified(session, program)
}

fn copy(session: &mut DagSession, pieces: &[[Span; 2]], save: bool) -> Result<Vec<PreparedDag>> {
    each(session, copy_nodes(pieces, save)?, copy_program, |s, p| release(s, [p]))
}

thread_local! {
    static QUIET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with nothing logged by [`note`]: a plan that is only weighed against another one,
/// or a context that is only tried.
pub(crate) fn quietly<T>(f: impl FnOnce() -> T) -> T {
    let before = QUIET.replace(true);
    let out = f();
    QUIET.set(before);
    out
}

/// Logs why a load goes without a part of the prompt reuse it was asked for. One load is planned
/// several times on its way, so a line repeated within a minute is logged once.
pub(crate) fn note(line: String) {
    if QUIET.get() {
        return;
    }
    static LAST: std::sync::Mutex<Vec<(Instant, String)>> = std::sync::Mutex::new(Vec::new());
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    last.retain(|(t, _)| t.elapsed().as_secs() < 60);
    if !last.iter().any(|(_, l)| *l == line) {
        crate::log_behind!("{line}");
        last.push((Instant::now(), line));
    }
}

/// The kept positions a Direct load plans beside its context (`--prefix-cache`, or the default).
/// They give way to the context: a count that does not fit beside the rest of the plan in the
/// `usable` bytes a session may plan (`direct_hbm::limit`, asked for only then) shrinks to as many
/// as do, down to none, and the log says how many and why. A plan that does not fit even without
/// them has none, so its caller's refusal states the least the load can need. `plan(n)`: the
/// plan's bytes with `n` positions.
// TODO(rusty-bends-overhaul): the result is the ask when its plan fits or the card is unknown;
// otherwise it is the most positions, at most the ask, whose plan fits the usable bytes, and 0
// when none does. A context that fits without kept positions is never refused for them.
pub(crate) fn fit_kept(
    what: &str,
    ask: u64,
    usable: impl FnOnce() -> Option<u64>,
    plan: impl Fn(u64) -> std::result::Result<u64, String>,
) -> std::result::Result<u64, String> {
    if ask == 0 {
        return Ok(ask);
    }
    let Some(usable) = usable() else { return Ok(ask) };
    // (a plan whose programs leave the copies no command pages is one that does not fit)
    let bare = || plan(0);
    let plan = |n: u64| plan(n).unwrap_or(u64::MAX);
    if plan(ask) <= usable {
        return Ok(ask);
    }
    // (a plan takes seconds: the one without positions is made only where the ask does not fit)
    let rest = bare()?;
    if rest > usable {
        return Ok(0);
    }
    let each = plan(1).saturating_sub(rest);
    let mut n = crate::core::hbm::grant_prefix_slots(ask, each, rest, usable).min(ask - 1);
    // (the estimate assumes equal positions: a plan that pads them is checked whole)
    while n > 0 && plan(n) > usable {
        n -= 1;
    }
    while n + 1 < ask && plan(n + 1) <= usable {
        n += 1;
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    note(format!(
        "[gaudium] {what} prefix cache: {n} of {ask} kept prompt positions fit beside the context ({:.2} GiB each; the rest of the plan takes {:.2} of the {:.2} GiB a load may plan){}",
        gib(each),
        gib(rest),
        gib(usable),
        if n == 0 { ", so every request reads its whole prompt" } else { "" },
    ));
    Ok(n)
}

/// What a load keeps of earlier prompts beside its context.
#[derive(Clone, Debug, Default)]
pub(crate) struct Kept {
    /// Prompt positions kept on the card, and the bytes of all of them.
    pub(crate) slots: u64,
    pub(crate) slots_bytes: u64,
    /// Whole prompts parked beside the held one.
    pub(crate) park: Option<ParkPlan>,
}

impl Kept {
    pub(crate) fn park_bytes(&self) -> u64 {
        self.park.as_ref().map_or(0, ParkPlan::bytes)
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.slots_bytes + self.park_bytes()
    }
}

/// What a load of `cfg` keeps, beside `base` bytes of the rest of its plan on a card of `card`
/// bytes (`None`: what is asked): positions `tile` rows apart with `each` bytes of live state, and
/// parking for the append-only `rows`. Kept positions and parking give way to the context, asked
/// for or not ([`fit_kept`], [`park_from`]); a load of `what` is refused only when the rest of its
/// plan does not fit.
// TODO(rusty-bends-overhaul): `base` plus the kept bytes fits the card whenever `base` does, and
// a worker told its parent's counts plans the same bytes.
pub(super) fn plan_kept(
    what: &str,
    cfg: &super::EngineConfig,
    rows: &Rows,
    tile: u64,
    each: u64,
    base: u64,
    card: Option<u64>,
) -> std::result::Result<Kept, String> {
    // (a prompt on disk is a kept position, so the load keeps one where it has room for it)
    let asked = cfg.prefix_slots.max(cfg.prompt_store.is_some().into()).min(MAX_SLOTS);
    let slots = fit_kept(what, asked, || card, |n| Ok(base + n * each))?;
    let slots_bytes = slots * each;
    if let Some(card) = card {
        crate::core::hbm::check_hbm_fit(base, card).map_err(|_| super::direct_hbm::no_room(format!("{what} needs {base} bytes of HBM without kept prompt positions, {card} usable")))?;
    }
    let ask = cfg.park.as_ref();
    let park = if slots > 0 {
        park_from(what, cfg.park_told, ask, rows, tile, each, slots, base + slots_bytes, card).map_err(|e| format!("{what} prefix park: {e}"))?
    } else {
        if ask.is_some() {
            note(format!("[gaudium] {what} prefix park: off (it parks the positions prompt reuse keeps, and this load keeps none)"));
        }
        None
    };
    Ok(Kept { slots, slots_bytes, park })
}

/// What a prompt block that drained the rows `from .. to` does with the positions `plan` keeps in
/// tiles of `tile` rows: the slot to copy the state into (a position at the block's end, when the
/// block is `eligible`), and the slots of the positions it went by or cannot keep, to drop.
// TODO(rusty-bends-overhaul): a position is kept only at the end of an eligible block, every
// position a block covers is either kept or dropped, and a position past the block is untouched.
pub(super) fn block_captures(plan: &Plan, tile: u64, from: u64, to: u64, eligible: bool) -> (Option<usize>, Vec<usize>) {
    let tile = tile.max(1);
    let mut keep = None;
    let mut skip = Vec::new();
    for &(k, slot) in &plan.captures {
        let Some(at) = k.checked_mul(tile) else { continue };
        if at <= from || at > to {
            continue;
        }
        if at == to && eligible {
            keep = Some(slot);
        } else {
            skip.push(slot);
        }
    }
    (keep, skip)
}

/// The next position behind row `pos` that `plan` keeps in tiles of `tile` rows: a prompt block
/// that ends past it loses it ([`block_captures`]). A plan with [`Plan::stops`] ends one there too.
// TODO(rusty-bends-overhaul): no position and no stop of the plan lies strictly between `pos` and the
// result.
pub(super) fn next_capture(plan: &Plan, tile: u64, pos: u64) -> Option<u64> {
    plan.captures.iter().filter_map(|&(k, _)| k.checked_mul(tile.max(1))).filter(|&at| at > pos).chain((plan.stops > 0).then(|| (pos + 1).next_multiple_of(plan.stops))).min()
}

/// The row at which a prompt has the state of the kept position `p`, where no prompt tile ends inside
/// one of `blocks`: `(first row, rows)` of images whose rows see one another. For a position inside one
/// it is that one's first row: the rows from there to `p` run again.
// TODO(rusty-bends-overhaul): a cut of every prompt that holds these blocks ends at this row.
pub(super) fn stop_row(p: usize, blocks: &[(usize, usize)]) -> usize {
    blocks.iter().find(|&&(first, n)| first < p && p < first + n).map_or(p, |b| b.0)
}

/// The kept position whose state a prompt read up to `row` has, of those `tile` rows apart; `row`
/// itself where it is none.
// TODO(rusty-bends-overhaul): the inverse of `stop_row` on the multiples of `tile`.
pub(super) fn position_at(row: usize, blocks: &[(usize, usize)], tile: usize) -> usize {
    let p = row.next_multiple_of(tile.max(1));
    if stop_row(p, blocks) == row { p } else { row }
}

/// Bytes of one chunk of each cache of `rows`, which may differ in size.
// TODO(rusty-bends-overhaul): every cache is `chunks` cache-line aligned chunks of one size.
fn chunk_sizes(rows: &Rows) -> Result<Vec<u64>> {
    if rows.caches.is_empty() || rows.chunk_rows == 0 {
        return Err("no K/V rows".into());
    }
    let size = |c: &Span| {
        let n = c.bytes().checked_div(rows.chunks)?;
        (n > 0 && n * rows.chunks == c.bytes() && n.is_multiple_of(CACHE_LINE) && c.address().is_multiple_of(CACHE_LINE)).then_some(n)
    };
    rows.caches.iter().map(|c| size(c).ok_or_else(|| "a K/V cache is not whole chunks".into())).collect()
}

impl Snapshots {
    /// No reuse.
    pub(super) fn off() -> Self {
        Self { table: PrefixCache::off(), slots: Vec::new(), places: Vec::new(), pool: None, live: Vec::new(), park: None, host: None, disk: None, reach: 0, share: Share::default(), stepped: None, reading: None, came: false }
    }

    #[cfg(test)]
    pub(super) fn of_table(table: PrefixCache) -> Self {
        Self { table, ..Self::off() }
    }

    #[cfg(test)]
    pub(super) fn table(&mut self) -> &mut PrefixCache {
        &mut self.table
    }

    /// Allocate a slot for each position `table` keeps, and prepare its copies of `live`.
    pub(super) fn prepare(session: &mut DagSession, table: PrefixCache, live: &dyn LiveState, guard: Guard) -> Result<Self> {
        let count = table.slot_count();
        if count == 0 {
            return Ok(Self::off());
        }
        guard()?;
        let pool = session.alloc_hbm(live.bytes() * count)?;
        Ok(Self { pool: Some(pool), ..Self::prepare_in(session, table, live, pool.span(), guard)? })
    }

    /// [`Self::prepare`] with the slots in `pool`, planned with the engine's own memory: one
    /// slot of `live.bytes()` after another, nothing else.
    pub(super) fn prepare_in(
        session: &mut DagSession,
        mut table: PrefixCache,
        live: &dyn LiveState,
        pool: Span,
        guard: Guard,
    ) -> Result<Self> {
        let count = table.slot_count();
        let bytes = live.bytes();
        if count == 0 {
            return Ok(Self::off());
        }
        if bytes == 0 || bytes.checked_mul(count) != Some(pool.bytes()) {
            return Err("invalid Direct prefix allocation".into());
        }
        let (slots, full) = as_many(session, count, |session, i| {
            guard()?;
            let [save, restore] = live.copies(session, pool.subspan(i as u64 * bytes, bytes)?)?;
            Ok(Slot { save, restore })
        })?;
        if let Some(full) = full {
            note(fewer("prefix cache", "kept prompt position", slots.len(), count, full, session));
            table.keep_first(slots.len() as u64);
        }
        let places = (0..slots.len() as u64).map(|i| pool.subspan(i * bytes, bytes)).collect::<std::result::Result<_, _>>()?;
        Ok(Self { table, slots, places, pool: None, live: live.spans().to_vec(), park: None, host: None, disk: None, reach: 0, share: Share::default(), stepped: None, reading: None, came: false })
    }

    /// Add host memory behind the kept positions, within the budget the server gave this worker
    /// (`--cache-ram`; without one, nothing changes): prompts the card has lost come back from it.
    /// `parts`: the append-only rows, which with the slots lie in `areas` (a pool
    /// [`Self::prepare`] allocated is added here). The engine calls [`Self::idle`] while no
    /// request waits.
    pub(super) fn with_host(mut self, session: &mut DagSession, parts: &[SavedRows], areas: &[ResidentBuffer], guard: Guard) -> Result<Self> {
        if !self.slots.is_empty() {
            let areas = areas.iter().copied().chain(self.pool).collect();
            self.host = HostSide::open(session, parts, &self.places, self.table.tile(), areas, guard)?;
        }
        Ok(self)
    }

    /// Keep prompts on `disk` too (`--prompt-store`), after [`Self::with_host`].
    pub(super) fn with_disk(mut self, disk: Option<Disk>) -> Result<Self> {
        if let Some(disk) = disk.filter(|_| !self.slots.is_empty()) {
            let disk = disk.with_slots(&self.live, &self.places, self.pool, self.host.as_ref())?;
            if let Some(row) = disk.row_asked() {
                self.table.keep_at(row);
            }
            self.disk = Some(disk);
        }
        Ok(self)
    }

    /// The row a prompt of `len` tokens with these marks is saved to disk at, if it is saved.
    pub(super) fn saves_at(&self, len: u64, marks: &[ImageId]) -> Option<u64> {
        self.disk.as_ref().filter(|d| d.takes(marks))?.saves_at(len, self.table.tile())
    }

    /// While no request waits: copies what host memory and the disk lack of the held prompt, until
    /// `stop` says that one does. `may_save`: the state the last request left is one any later request
    /// can take.
    pub(super) fn idle(&mut self, session: &mut DagSession, may_save: bool, stop: &mut dyn FnMut() -> bool, guard: Guard) -> Result<()> {
        if !may_save {
            return Ok(());
        }
        if let Some(host) = &mut self.host {
            host.idle(session, &self.table, stop, guard)?;
        }
        match &mut self.disk {
            Some(disk) => disk.idle(session, &self.table, stop, guard),
            None => Ok(()),
        }
    }

    /// For an engine that plans its requests itself ([`Self::table_mut`]): the request reads its
    /// prompt from row `resume` on, has read it up to `rows`, and has ended.
    pub(super) fn host_started(&mut self, resume: u64) {
        self.reading = Some((resume, Instant::now()));
        let ahead = self.table.reads_ahead();
        self.host.iter_mut().for_each(|h| h.started(resume, ahead));
    }

    pub(super) fn host_read(&mut self, rows: u64) {
        // (the speed is that of the blocks requests are read in)
        if let (Some((from, began)), Some(disk), false) = (self.reading.take(), &self.disk, self.table.reads_ahead()) {
            disk.read(from, rows, began.elapsed());
        }
        self.host.iter_mut().for_each(|h| h.read(rows));
    }

    pub(super) fn host_ended(&mut self, ok: bool) {
        self.host.iter_mut().for_each(|h| h.ended(ok));
    }

    /// Add prefix parking on an arena of `plan`, for the append-only `rows` beside the `live`
    /// state the slots copy.
    pub(super) fn with_parking(
        mut self,
        session: &mut DagSession,
        rows: Rows,
        live: &dyn LiveState,
        plan: ParkPlan,
        guard: Guard,
    ) -> Result<Self> {
        if self.slots.is_empty() {
            // (the kept positions found no command space, which the log has said)
            return Ok(self);
        }
        if plan.tile != self.table.tile() || live.bytes() != plan.state_bytes {
            return Err("prefix parking needs the kept positions it was planned with".into());
        }
        self.park = Parking::prepare(session, rows, live, plan, guard)?;
        let Some(park) = &self.park else { return Ok(self) };
        let plan = park.tier.layout().plan;
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        eprintln!(
            "[gaudium] prefix park: {} slot(s) of {} rows ({:.2} GiB each: rows {:.2}, state {:.2}), copies by eDMA programs prepared at load",
            plan.slots,
            plan.slot_rows(),
            gib(plan.slot_bytes),
            gib(plan.slot_bytes - plan.state_bytes),
            gib(plan.state_bytes),
        );
        Ok(self)
    }

    pub(super) fn stats(&self) -> Option<PrefixStats> {
        self.table.enabled().then(|| PrefixStats { host: self.host.as_ref().map(HostSide::stats), files: self.disk.as_ref().and_then(Disk::stats), ..self.table.stats() })
    }

    /// What parking did for the last request (`None`: this load parks nothing).
    pub(super) fn park_last(&self) -> Option<ParkReport> {
        self.park.as_ref().map(|p| p.tier.last())
    }

    pub(super) fn verify(&self, session: &mut DagSession) -> Result<()> {
        for program in self.slots.iter().flat_map(|s| s.save.iter().chain(&s.restore)) {
            session.verify_program(program)?;
        }
        for program in self.park.iter().flat_map(Parking::programs) {
            session.verify_program(program)?;
        }
        Ok(())
    }

    /// With host memory: a prompt that a request drops is saved behind its first token, but for the rows and
    /// the positions the request writes over, which are saved before. The engine tells of every step it
    /// makes ([`Self::before_step`]); `reach`: rows a tile or a step writes at most from the
    /// row it begins at.
    pub(super) fn saving_behind(mut self, reach: u64) -> Self {
        (self.reach, self.host) = (reach, self.host.map(HostSide::saving_behind));
        self
    }

    /// Between two steps, while the card is idle; the next one writes to the rows from `row` on
    /// (`u64::MAX`: to all of them). A slice of a prompt on its way to host memory goes there when it is
    /// due, and what the step writes over of it in any case.
    // TODO(rusty-bends-overhaul): no row and no slot is written while a prompt on its way to host memory
    // lacks it.
    pub(super) fn before_step(&mut self, session: &mut DagSession, row: u64, guard: Guard) -> Result<()> {
        let Some(host) = self.host.as_mut().filter(|h| h.has_behind()) else { return Ok(()) };
        if let Some(bytes) = self.stepped.take().and_then(|at| self.share.due(at.elapsed())) {
            let began = Instant::now();
            host.save_rest(session, bytes, guard)?;
            self.share.took(began.elapsed());
        }
        host.before(session, self.table.tile(), row.saturating_add(self.reach), None, guard)?;
        self.stepped = Some(Instant::now());
        Ok(())
    }

    /// `plan`, for a prompt of `rows` rows still to be read, writes over as few positions as it can do with
    /// that host memory lacks.
    pub(super) fn spare(&mut self, plan: &mut Plan, rows: u64) {
        if let Some(host) = &mut self.host {
            host.spare(&mut self.table, plan, rows);
        }
    }

    /// Copies the live state into kept slot `index` (`save`) or back.
    pub(super) fn run(&mut self, session: &mut DagSession, index: usize, save: bool, guard: Guard) -> Result<()> {
        if let Some(host) = self.host.as_mut().filter(|_| save) {
            host.before(session, self.table.tile(), 0, Some(index), guard)?;
        }
        let slot = self.slots.get(index).ok_or("invalid Direct prefix slot")?;
        for program in if save { &slot.save } else { &slot.restore } {
            run_checked(session, program, guard)?;
        }
        Ok(())
    }

    pub(super) fn table_ref(&self) -> &PrefixCache {
        &self.table
    }

    /// The table of kept positions, for an engine that plans its requests itself.
    pub(super) fn table_mut(&mut self) -> &mut PrefixCache {
        &mut self.table
    }

    /// Prefix parking before the plan: the held prompt goes to a parking slot when this request
    /// drops it, and a parked prompt this one starts like comes back when it resumes further
    /// than what the card holds. Returns what [`PrefixCache::plan_from`] takes after a restore.
    /// `may_park`: the held prompt may be parked (its kept state is one a later request can
    /// take whatever it asks for).
    pub(super) fn unpark(
        &mut self,
        session: &mut DagSession,
        prompt: &[i32],
        images: &[ImageId],
        reuse: Reuse,
        may_park: bool,
        guard: Guard,
    ) -> Result<Option<(u64, u64)>> {
        if reuse == Reuse::Asked {
            self.table.drop_ahead();
        }
        let leaving = self.disk.as_ref().filter(|_| may_park && reuse != Reuse::Ahead).and_then(|d| d.leaving(&self.table, prompt, images));
        let brought = self.unpark_to(session, prompt, images, reuse, may_park, guard)?;
        self.came = brought.is_some();
        if let Some(disk) = &self.disk {
            disk.left(leaving);
        }
        Ok(brought)
    }

    fn unpark_to(
        &mut self,
        session: &mut DagSession,
        prompt: &[i32],
        images: &[ImageId],
        reuse: Reuse,
        may_park: bool,
        guard: Guard,
    ) -> Result<Option<(u64, u64)>> {
        // TODO(rusty-bends-overhaul): a prompt that is read ahead takes no parking slot, and goes on from
        // nothing but what is on the card.
        let (ahead, wanted) = (reuse == Reuse::Ahead, reuse.keeps());
        let Self { table, slots, park, host, reach, .. } = self;
        let mut offer = 0;
        if let Some(p) = park.as_mut() {
            if may_park && !ahead {
                let (tier, mut site) = p.site(session, table, slots, None, guard);
                offer = tier.begin_request(&mut site, prompt, images, wanted, false)?;
            } else {
                p.tier.skip_park();
            }
        }
        // (host memory still saves what the card holds, and brings back only what lies past the
        // row a parked prompt resumes this one from)
        if let Some(h) = host.as_mut() {
            let shared = h.begin(session, table, prompt, images, wanted, may_park, offer, guard)?;
            // (everything up to the first token writes these rows: they go in one piece)
            h.before(session, table.tile(), prompt.len() as u64 + *reach, None, guard)?;
            if shared.is_some() {
                return Ok(shared);
            }
        }
        let Some(p) = park.as_mut() else {
            return Ok(None);
        };
        let (tier, mut site) = p.site(session, table, slots, host.as_mut(), guard);
        let restored = tier.restore_request(&mut site, prompt, images, wanted, false);
        if !matches!(restored, Ok(None)) {
            host.iter_mut().for_each(HostSide::rows_replaced);
        }
        Ok(restored?)
    }

    /// Before the plan: a saved prompt this one starts like comes back from the disk when it covers
    /// more than the `own` rows the card holds of it. Returns what [`PrefixCache::plan_from`] takes
    /// after a restore. The live state is scratch here. A file that turned out to be damaged, or whose rest
    /// takes longer than reading its rows, costs nothing the card holds: what came of it are true rows of
    /// this prompt, each behind its checksum, so the `own` rows stay what they are and the prompt is read
    /// from there.
    // TODO(rusty-bends-overhaul): the table holds a restored position only behind the last
    // block's checksum and the copy into its slot.
    pub(super) fn restore_saved(
        &mut self,
        session: &mut DagSession,
        prompt: &[i32],
        images: &[ImageId],
        own: u64,
        guard: Guard,
    ) -> Result<Option<(u64, u64)>> {
        let tile = self.table.tile();
        let Some(file) = self.disk.as_ref().and_then(|d| d.offer(prompt, images, own, tile)) else {
            return Ok(None);
        };
        let (rows, other_build) = (file.rows, file.other_build);
        self.host.iter_mut().for_each(HostSide::rows_replaced);
        self.table.rows_of(prompt, images);
        let disk = self.disk.as_ref().ok_or("a file without its store")?;
        let copied = disk.restore(session, file, guard).and_then(|line| {
            // (only now: until the last block the card's own rows are the ones to go on from)
            if let Some(slot) = self.table.adopt_restored(&prompt[..rows as usize], images, rows / tile, 0) {
                self.run(session, slot, true, guard).map_err(|e| Fault::Card(e.to_string()))?;
            }
            Ok(line)
        });
        // (also of a file that ends early: some of its rows lie below the kept row)
        if other_build {
            direct_files::warn_other_build();
        }
        match copied {
            Ok(line) => {
                self.table.restore_done(rows / tile);
                self.came = true;
                crate::log_behind!("[gaudium] saved prompts: {line}");
                Ok(Some((rows + 1, rows + 1)))
            }
            Err(Fault::File(why) | Fault::Slow(why)) => {
                crate::log_behind!("[gaudium] saved prompts: {rows} rows not restored, the prompt is read from row {own}: {why}");
                Ok(None)
            }
            Err(Fault::Card(why)) => {
                self.table.clear();
                Err(why.into())
            }
        }
    }

    /// Plan a request and bring the state of its resume position back. A prompt on disk comes back when
    /// it covers more than the card and host memory hold.
    // TODO(rusty-bends-overhaul): only an exact strict prefix is reused, and at least one row of
    // the prompt runs again: the first pick needs its readout.
    pub(super) fn begin(
        &mut self,
        session: &mut DagSession,
        prompt: &[i32],
        images: &[ImageId],
        reuse: impl Into<Reuse>,
        guard: Guard,
    ) -> Result<Plan> {
        let reuse = reuse.into();
        if self.slots.is_empty() {
            return Ok(Plan::default());
        }
        let mut restored = self.unpark(session, prompt, images, reuse, true, guard)?;
        if reuse.keeps() && self.disk.is_some() {
            let own = match restored {
                Some(_) => self.table.kept_rows(),
                None => self.table.peek(prompt, images, true, false).resume,
            };
            restored = self.restore_saved(session, prompt, images, own, guard)?.or(restored);
        }
        self.begin_from(session, prompt, images, reuse, restored, guard)
    }

    /// [`Self::begin`] after what came back from a parking slot or the disk (`restored`).
    pub(super) fn begin_from(
        &mut self,
        session: &mut DagSession,
        prompt: &[i32],
        images: &[ImageId],
        reuse: impl Into<Reuse>,
        restored: Option<(u64, u64)>,
        guard: Guard,
    ) -> Result<Plan> {
        let reuse = reuse.into();
        let mut plan = self.table.plan_from(prompt, images, reuse, false, restored);
        if plan.resume >= prompt.len() as u64
            || (plan.resume > 0) != plan.resume_slot.is_some()
            || plan.resume > 0 && (!reuse.wanted() || plan.resume >= plan.lcp)
        {
            return Err("invalid Direct prefix match".into());
        }
        let left = prompt.len() as u64 - plan.resume;
        self.spare(&mut plan, left);
        if let Some(index) = plan.resume_slot {
            self.run(session, index, false, guard)?;
        }
        self.host_started(plan.resume);
        self.stepped = None;
        Ok(plan)
    }

    /// How many of the `rows` rows the request goes on from lay in the caches before it.
    pub(super) fn in_place(&self, rows: u64) -> InPlace {
        InPlace::of(rows, self.came)
    }

    /// The prompt is drained up to `rows`: keep the state there if the plan asks for it.
    pub(super) fn capture(&mut self, session: &mut DagSession, plan: &Plan, rows: u64, guard: Guard) -> Result<()> {
        let tile = self.table.tile().max(1);
        match plan.capture_at(rows / tile).filter(|_| rows.is_multiple_of(tile)) {
            Some(index) => self.run(session, index, true, guard),
            None => Ok(()),
        }
    }

    /// A prompt block of an engine whose blocks need not end on tile boundaries drained the rows
    /// `from .. to`: keep the state there if the plan asks for it and `eligible` (a cold read of
    /// any longer prompt that starts the same way reaches the same state there), and drop every
    /// other position the plan keeps in the block. Returns the slot the state went into.
    pub(super) fn drained(
        &mut self,
        session: &mut DagSession,
        plan: &Plan,
        from: u64,
        to: u64,
        eligible: bool,
        guard: Guard,
    ) -> Result<Option<usize>> {
        let (keep, skip) = block_captures(plan, self.table.tile(), from, to, eligible);
        for slot in skip {
            self.table.skip_capture(slot);
        }
        if let Some(slot) = keep {
            self.run(session, slot, true, guard)?;
        }
        Ok(keep)
    }

    /// What [`Self::stopped`] at `rows` will do (retaining an existing authorized slot vs copying
    /// live state into a new stop slot).
    pub(super) fn stop_plan(&self, rows: u64) -> StopPlan {
        self.table.stop_plan(rows)
    }

    /// A cancelled prompt pass, drained after `rows` rows: keep them, and the state behind them,
    /// for the request that asks again. The live state must still be the one at `rows`, unless
    /// `consistent` is false (then no live state is copied, while an already-held authorized
    /// boundary keeps its lookahead row). Returns the slot the state went into.
    // TODO(rusty-bends-overhaul): a slot becomes readable only behind its finished copy.
    pub(super) fn stopped(
        &mut self,
        session: &mut DagSession,
        prompt: &[i32],
        images: &[ImageId],
        rows: u64,
        consistent: bool,
        guard: Guard,
    ) -> Result<Option<usize>> {
        let tiles = rows / self.table.tile().max(1);
        self.table.tiles_done(prompt, images, tiles);
        self.table.prefill_end(prompt, images, rows);
        let kept = self.table.keep_stop_with(prompt, images, consistent);
        if let Some(index) = kept {
            self.run(session, index, true, guard)?;
            self.table.tiles_done(prompt, images, tiles);
        }
        self.table.request_end(true, rows);
        self.table.unscored();
        self.host_ended(true);
        Ok(kept)
    }

    /// The request ended before anyone saw scores behind the rows it read ([`PrefixCache::unscored`]).
    pub(super) fn unscored(&mut self) {
        self.table.unscored();
    }

    /// The request was cancelled, wherever it was ([`PrefixCache::cancelled`]).
    pub(super) fn cancelled(&mut self) {
        self.table.cancelled();
    }

    /// Whether an earlier request was ([`PrefixCache::doubt`]).
    pub(super) fn doubt(&self) -> bool {
        self.table.doubt()
    }

    /// The request ran its whole prompt and wrote no row at or past `written`.
    pub(super) fn finished(&mut self, prompt: &[i32], images: &[ImageId], written: u64) {
        if self.table.enabled() {
            let rows = prompt.len() as u64;
            self.table.tiles_done(prompt, images, rows / self.table.tile());
            self.table.prefill_end(prompt, images, rows);
            self.table.request_end(true, written);
            self.host_read(rows);
            self.host_ended(true);
        }
    }

    /// The request failed: its rows and slots may be partly written.
    pub(super) fn failed(&mut self) {
        self.table.request_end(false, 0);
        self.host_ended(false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A program that fails its check is given back once, and both errors are told where that fails too.
    #[test]
    fn a_program_that_fails_its_check_is_given_back() {
        for (check, undo, told, gone) in [
            (Ok(()), Ok(()), Ok(7), 0),
            (Err("wrong descriptor"), Ok(()), Err("wrong descriptor"), 1),
            (Err("wrong descriptor"), Err("busy"), Err("wrong descriptor (also failed, release what was prepared: busy)"), 1),
        ] {
            let mut gave = 0;
            let made = checked(&mut gave, 7, check.map_err(Into::into), |gave, _| {
                *gave += 1;
                undo.map_err(Into::into)
            });
            assert_eq!((made.map_err(|e| e.to_string()), gave), (told.map_err(str::to_owned), gone));
        }
    }

    #[test]
    fn slots_the_command_space_cannot_hold_are_left_out_and_take_nothing() {
        // a command space of `free` pages; a slot is three programs of two pages
        struct Pages(u64);
        fn program(space: &mut Pages, pages: u64) -> Result<u64> {
            space.0 = space.0.checked_sub(pages).ok_or(PacketError::CommandSpace)?;
            Ok(pages)
        }
        let slot = |space: &mut Pages, _| each(space, [2, 2, 2], program, |s, pages| { s.0 += pages; Ok(()) });
        for (free, ask, kept, left) in [(100, 4, 4, 76), (24, 4, 4, 0), (23, 4, 3, 5), (6, 4, 1, 0), (5, 4, 0, 5), (0, 4, 0, 0)] {
            let mut space = Pages(free);
            let (slots, full) = as_many(&mut space, ask, slot).unwrap();
            assert_eq!((slots.len(), space.0), (kept, left), "{free} pages");
            assert_eq!(full, (kept < 4).then_some(PacketError::CommandSpace));
        }
        // any other failure is the load's
        let broken = |_: &mut Pages, i| if i == 2 { Err("the card is lost".into()) } else { Ok(()) };
        assert!(as_many(&mut Pages(9), 4, broken).is_err());
        assert!(as_many(&mut Pages(9), 2, broken).is_ok());
    }

    #[test]
    fn a_want_of_command_pages_is_told_from_other_failures() {
        let full = PacketError::CommandSpace;
        assert!(short_of_pages(&format!("a lane's own context prep: {full}")));
        assert!(short_of_pages("(812 pages available): invalid packet length or count"));
        assert!(!short_of_pages("invalid packet length or count") && !short_of_pages("the card is lost"));
        let left = preparation_failed(full, Err("a program is lost")).to_string();
        assert!(!short_of_pages(&left) && !short_of_pages(&format!("(812 pages available): {left}")), "{left}");
    }

    /// Everything made before the failure is given back once, whichever of it fails, and a load goes on
    /// without the slot only where all of it was.
    #[test]
    fn cleanup_errors_while_giving_back_keep_the_first_failure() {
        for failures in 0..1u32 << 3 {
            let mut gave = Vec::new();
            let make = |_: &mut Vec<u32>, i| if i < 3 { Ok(i) } else { Err(PacketError::CommandSpace.into()) };
            let undo = |gave: &mut Vec<u32>, i| {
                gave.push(i);
                if failures & (1 << i) == 0 { Ok(()) } else { Err(format!("slot {i} is lost").into()) }
            };
            let e = each(&mut gave, 0..5u32, make, undo).unwrap_err();
            assert_eq!(gave, [0, 1, 2]);
            let told = e.to_string();
            assert!(told.starts_with(&PacketError::CommandSpace.to_string()), "{told}");
            (0..3).for_each(|i| assert_eq!(told.contains(&format!("slot {i} is lost")), failures & (1 << i) != 0, "{told}"));
            assert_eq!((e.downcast_ref() == Some(&PacketError::CommandSpace), short_of_pages(&told)), (failures == 0, failures == 0));
            let slots = as_many(&mut gave, 1, |gave, _| each(gave, 0..5u32, make, undo));
            assert_eq!(slots.is_ok(), failures == 0);
        }
    }

    #[test]
    fn a_plan_with_stops_ends_a_block_at_each_of_them() {
        let mut plan = Plan { captures: vec![(6, 0), (9, 1)], ..Plan::default() };
        let next = |plan: &Plan, pos| next_capture(plan, 256, pos);
        assert_eq!([0, 1535, 1536, 2304].map(|pos| next(&plan, pos)), [Some(1536), Some(1536), Some(2304), None]);
        plan.stops = 512;
        assert_eq!([0, 100, 512, 1535, 1536, 2048, 2304].map(|pos| next(&plan, pos)), [512, 512, 1024, 1536, 2048, 2304, 2560].map(Some));
    }

    // The count, asked or default, gives way to the context, down to none; a plan that
    // fits and a card that is not known are left as asked.
    #[test]
    fn kept_positions_give_way_to_the_context() {
        // a plan of 100 bytes and 10 per position, padded to 4 when it holds an odd count
        let plan = |n: u64| Ok(100 + 10 * n + (n % 2) * 4);
        let card = |b: u64| move || Some(b);
        let fit = |ask, usable| fit_kept("test", ask, card(usable), plan).unwrap();
        assert_eq!(fit(8, 1000), 8, "a plan that fits keeps the ask");
        let once = std::cell::Cell::new(0);
        fit_kept("test", 8, card(1000), |n| { once.set(once.get() + 1); plan(n) }).unwrap();
        assert_eq!(once.get(), 1, "and is made once");
        assert_eq!(fit(8, 160), 6, "it shrinks to what fits");
        assert_eq!(fit(8, 153), 4, "a padded count is checked whole");
        assert_eq!(fit(8, 105), 0, "down to none");
        assert_eq!(fit(8, 99), 0, "a plan that fits no way is refused for what it needs without them");
        assert_eq!(fit_kept("test", 8, || None, plan).unwrap(), 8, "an unknown card");
        let pages = |n: u64| if n > 3 { Err("no command pages".into()) } else { plan(n) };
        assert_eq!(fit_kept("test", 8, card(1000), pages).unwrap(), 3, "programs that do not fit");
        // the card is asked only when a count could have to give way
        let never = || -> Option<u64> { panic!("the card was asked") };
        assert_eq!(fit_kept("test", 0, never, plan).unwrap(), 0);
        assert!(fit_kept("test", 8, card(160), |_| Err("no plan".into())).is_err());
    }
    use g2cf_exec::arena::Arena;

    #[test]
    fn slots_are_disjoint_copies_of_every_live_span() {
        let (a, b) = (4096, 128 * 7);
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 1 << 20).unwrap();
        let live = [arena.persistent(a, CACHE_LINE).unwrap(), arena.persistent(b, CACHE_LINE).unwrap()];
        let pool = arena.persistent(3 * (a + b), CACHE_LINE).unwrap();
        let slots = pieces(&live, pool, 3).unwrap();
        let mut end = pool.address();
        for slot in &slots {
            assert_eq!(slot.len(), live.len());
            for (&[from, to], &want) in slot.iter().zip(&live) {
                assert_eq!((from.address(), from.bytes()), (want.address(), want.bytes()));
                assert_eq!((to.address(), to.bytes()), (end, from.bytes()));
                end += to.bytes();
            }
        }
        assert_eq!(end, pool.address() + pool.bytes());
        assert!(pieces(&live, pool, 2).is_err());
        assert!(pieces(&[], pool, 3).is_err());
        assert!(pieces(&[live[0], pool.subspan(0, b).unwrap()], pool, 3).is_err());
    }

    /// A state of evenly spaced rows in one large buffer beside spans of others: every span has its own
    /// place, and the rows take a transfer a kind.
    #[test]
    fn a_state_partly_in_one_buffer_moves_as_few_transfers() {
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 1 << 24).unwrap();
        let line = CACHE_LINE;
        let model = arena.persistent(1000 * line, line).unwrap();
        let [ids, record] = [3, 1].map(|n| arena.persistent(n * line, line).unwrap());
        let row = |i: u64| model.subspan((100 + 10 * i) * line, 2 * line).unwrap();
        let live: Vec<Span> = (0..30).map(row).chain([model.subspan(900 * line, line).unwrap(), ids, record]).collect();
        let place = arena.persistent(slot_bytes(&live), line).unwrap();
        let state = Partly { live: &live, within: model };
        let [inside, others] = state.split(place).unwrap();
        assert_eq!((inside.len(), others.len()), (31, 2));
        assert_eq!([&inside[..], &others].concat(), moves(&live, place).unwrap());
        let t = transfers(&inside, [model, place]).unwrap();
        assert_eq!(t.iter().map(|t| (t.rows, t.width)).collect::<Vec<_>>(), [(30, 2 * line), (1, line)]);
    }

    // The block verifiers' live state is many spans, a single lane's one or two: the runtime's packet builder takes the programs of
    // each, and refuses one program of more copies than PIPELINED_COPIES.
    #[test]
    fn a_live_state_of_any_number_of_spans_lowers_to_pipelined_programs() {
        use g2cf_exec::packets::{dag::Dag, SyncPool};
        let commands = Arena::hbm(0x1001_6000_5000_0000, 8 << 20).unwrap().backing();
        let mut arena = Arena::hbm(0x1001_6001_0000_0000, 8 << 30).unwrap();
        let sync = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();
        // the sizes of Qwen4-35B-A3B with DFlash2 at 131,072 positions
        let sizes = [923_277_568, 1024, 13_107_968, 19_961_856, 1_310_720];
        let live: Vec<Span> = sizes.iter().map(|&n| arena.persistent(n, CACHE_LINE).unwrap()).collect();
        for n in 1..=live.len() {
            let live = &live[..n];
            let place = arena.persistent(slot_bytes(live), CACHE_LINE).unwrap();
            let parts = pieces(live, place, 1).unwrap().remove(0);
            let buffers: Vec<Span> = live.iter().copied().chain([place]).collect();
            for save in [true, false] {
                let programs = copy_nodes(&parts, save).unwrap();
                assert_eq!(programs.iter().map(Vec::len).sum::<usize>(), n);
                for nodes in &programs {
                    Dag::new_edma_pipeline(nodes, &buffers, commands, &[], &sync).unwrap();
                }
                let all: Vec<_> = programs.into_iter().flatten().collect();
                assert_eq!(Dag::new_edma_pipeline(&all, &buffers, commands, &[], &sync).is_ok(), n <= PIPELINED_COPIES, "{n}");
            }
        }
    }

    /// The `(from, to, bytes)` runs a list of transfers copies live to kept.
    fn runs(t: &[Transfer]) -> Vec<(u64, u64, u64)> {
        let mut out = Vec::new();
        for x in t {
            for r in 0..x.rows {
                out.push((x.sides[0].address() + r * x.pitch[0], x.sides[1].address() + r * x.pitch[1], x.width));
            }
        }
        out
    }

    // Evenly spaced moves of one width are one pitched transfer, contiguous ones one linear
    // copy of at most 32 MiB, and no transfer passes its limits; every byte moves once.
    #[test]
    fn transfers_cover_every_move_once_within_their_limits() {
        const MIB: u64 = 1 << 20;
        let mut live = Arena::hbm(0x1001_6000_0000_0000, 6 << 30).unwrap();
        let mut kept = Arena::hbm(0x1001_6000_0000_0000 + (6 << 30), 2 << 30).unwrap();
        let (within, place) = (live.backing(), kept.backing());
        let mut moves = Vec::new();
        let mut add = |live: &mut Arena, kept: &mut Arena, n: u64, width: u64, gap: u64| {
            for _ in 0..n {
                let a = live.persistent(width, CACHE_LINE).unwrap();
                live.persistent(gap, CACHE_LINE).unwrap();
                moves.push((a, kept.persistent(width, CACHE_LINE).unwrap()));
            }
        };
        add(&mut live, &mut kept, 48, 3 * MIB, MIB); // a frame: one pitched transfer
        add(&mut live, &mut kept, 10, MIB, 128); // spaced: one
        add(&mut live, &mut kept, 40, 8 * MIB, 128); // 8 MiB rows: 256 MiB a transfer
        add(&mut live, &mut kept, 3, 100 * MIB, 128); // longer than 32 MiB: split, linear
        add(&mut live, &mut kept, 9, 32 * MIB, 512 * MIB - 32 * MIB); // pitch 512 MiB: 8 rows below 4 GiB
        let t = transfers(&moves, [within, place]).unwrap();
        let mut want = Vec::new();
        for &(a, b) in &moves {
            let mut off = 0;
            while off < a.bytes() {
                let n = (a.bytes() - off).min(32 * MIB);
                want.push((a.address() + off, b.address() + off, n));
                off += n;
            }
        }
        // (a pitched run joins pieces of one size; compare by bytes covered in order)
        let flat = |v: &[(u64, u64, u64)]| v.iter().flat_map(|&(a, b, n)| (0..n / CACHE_LINE).map(move |i| (a + i * CACHE_LINE, b + i * CACHE_LINE))).collect::<Vec<_>>();
        assert_eq!(flat(&runs(&t)), flat(&want));
        for x in &t {
            assert!(x.rows <= PITCHED_ROWS && x.rows * x.width <= PITCHED_BYTES);
            assert!((x.rows - 1) * x.pitch[0] + x.width < 1 << 32 && (x.rows - 1) * x.pitch[1] + x.width < 1 << 32);
            assert!(!x.contiguous() || x.rows * x.width <= LARGEST_COPY);
            assert!(x.pitch[0] >= x.width && x.pitch[1] >= x.width);
            for (side, all) in x.sides.iter().zip([within, place]) {
                assert!(side.address() >= all.address() && side.address() + side.bytes() <= all.address() + all.bytes());
            }
        }
        assert_eq!(t.iter().filter(|x| x.width == 3 * MIB).count(), 1);
        assert_eq!(t.iter().filter(|x| x.width == 8 * MIB).count(), 2);
        // the last nine moves: 8 rows reach 256 MiB, the ninth is a transfer of its own
        assert_eq!(t[t.len() - 2..].iter().map(|x| (x.rows, x.pitch[0])).collect::<Vec<_>>(), [(8, 512 * MIB), (1, 32 * MIB)]);
        // programs: at most 32 transfers, none overlapping another of its program
        let starts = program_starts(&t);
        assert_eq!(starts[0], 0);
        for (k, &first) in starts.iter().enumerate() {
            let end = starts.get(k + 1).copied().unwrap_or(t.len());
            assert!(end > first && end - first <= COPIES_PER_PROGRAM);
            for i in first..end {
                for j in first..i {
                    assert!(t[i].sides.iter().all(|a| t[j].sides.iter().all(|b| !a.overlaps(*b))));
                }
            }
        }
        assert_eq!(pages(&t), 2 * t.len());
        // a move that changes size is refused
        assert!(transfers(&[(moves[0].0, moves[1].1.subspan(0, MIB).unwrap())], [within, place]).is_err());
    }

    // The observatory copies the first line of 64 rows of every layer. Where the layers lie in two evenly
    // spaced groups that is two transfers a row: more than the card counts of one program.
    #[test]
    fn no_copy_program_has_more_transfers_than_the_card_counts() {
        use g2cf_exec::packets::{dag::Dag, SyncPool};
        const DEPTH: u32 = 128;
        let (layers, stride) = (40, 8192);
        let commands = Arena::hbm(0x1001_6000_5000_0000, 8 << 20).unwrap().backing();
        let sync = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();
        let mut arena = Arena::hbm(0x1001_6001_0000_0000, 1 << 30).unwrap();
        let from = arena.persistent(256 << 20, CACHE_LINE).unwrap();
        let place = arena.persistent(64 * 10_240, CACHE_LINE).unwrap();
        for (rows, groups, programs) in [(64, 1, 1), (63, 2, 1), (64, 2, 2)] {
            let group = layers / groups;
            let line = |row: u64, layer: u64| {
                let plane = layer % group * (1 << 20) + layer / group * (100 << 20);
                (from.subspan(plane + row * stride, CACHE_LINE).unwrap(), place.subspan(row * 10_240 + layer * CACHE_LINE, CACHE_LINE).unwrap())
            };
            let moves: Vec<_> = (0..rows).flat_map(|row| (0..layers).map(move |layer| (row, layer))).map(|(row, layer)| line(row, layer)).collect();
            let all = transfers(&moves, [from, place]).unwrap();
            assert_eq!(all.len() as u64, rows * groups);
            let parts: Vec<_> = counted(&all, DEPTH).collect();
            assert_eq!(parts.len(), programs, "{rows} rows in {groups} groups");
            let want: Vec<_> = moves.iter().map(|(a, b)| (a.address(), b.address(), CACHE_LINE)).collect();
            assert_eq!(parts.iter().flat_map(|part| runs(part)).collect::<Vec<_>>(), want, "every line once, in order");
            let count = |part: &[Transfer]| {
                let nodes: Vec<_> = part.iter().map(|t| Node { op: Operation::Edma(t.edma(true).unwrap()), after: vec![] }).collect();
                Dag::new(&nodes, &[from, place], commands, &[], &sync).unwrap().increments()
            };
            assert!(parts.iter().all(|part| count(part) < DEPTH));
            assert_eq!(count(&all) < DEPTH, programs == 1, "one program would do");
        }
        // (a depth that leaves no room for a transfer is the card's to refuse)
        assert_eq!(counted(&transfers(&[(from.subspan(0, 128).unwrap(), place.subspan(0, 128).unwrap())], [from, place]).unwrap(), 0).count(), 1);
    }

    // ---- parking ----

    use super::park_tier::{plan as park_tier_plan, ParkGeometry};

    const TILE: u64 = 4;
    const CHUNK: u64 = 8;
    const CHUNKS: u64 = 16;
    const ROWS: u64 = CHUNK * CHUNKS;

    /// How an engine keeps a prompt: its tile, the rows of one K/V chunk, its context, whether
    /// it keeps the position one row before the held prompt's end (`PrefixCache::single_row`),
    /// and whether a kept position copies the K/V rows with the state.
    #[derive(Clone, Copy)]
    struct Shape {
        tile: u64,
        chunk: u64,
        rows: u64,
        single_row: bool,
        kept_rows: bool,
        /// Rows of a full prompt block (0: the prompt runs row by row): a block verifier runs the
        /// prompt in blocks of this width, a shorter tail and image blocks that move the blocks
        /// off the tile boundaries ([`Engine::blocks`]).
        block: u64,
    }
    /// Kept positions at tile boundaries, rows parked by chunks (Muse Glimmer, Qwen3.8 Direct).
    const TILED: Shape = Shape { tile: TILE, chunk: CHUNK, rows: ROWS, single_row: false, kept_rows: false, block: 0 };
    /// The position one row before the end, kept with every row, and all rows in one chunk
    /// (Qwen4 Direct one row at a time).
    const WHOLE: Shape = Shape { tile: 1, chunk: ROWS, rows: ROWS, single_row: true, kept_rows: true, block: 0 };
    /// Kept positions at the ends of full prompt blocks, the rows (with their indexer entries)
    /// in place and the drafter's context in the kept state (the Qwen4 Direct block verifiers).
    const BLOCKS: Shape = Shape { tile: 8, chunk: ROWS, rows: ROWS, single_row: false, kept_rows: false, block: 8 };
    /// A token of an image: the block that reaches it is an image block of [`IMAGE_ROWS`] rows.
    const IMAGE: i32 = 77_777;
    const IMAGE_ROWS: usize = 2;
    /// Rows of one indexer entry: entry `b` is written with row `4 b + 3`, from rows `4 b ..`.
    const INDEX_ROWS: usize = 4;

    fn mix(h: u64, v: u64) -> u64 {
        (h ^ v).wrapping_mul(0x100_0000_01b3)
    }

    /// The state after the first `k` tokens of `prompt`, and the K/V row of token `p`, as a
    /// prefill from scratch writes them.
    fn state(prompt: &[i32], k: usize) -> u64 {
        prompt[..k].iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &t| (h ^ t as u64).wrapping_mul(0x100_0000_01b3))
    }
    fn row(prompt: &[i32], p: usize) -> u64 {
        !state(prompt, p + 1)
    }

    /// A Direct engine's state, as the copies of [`DirectSite`] move it: rows by whole chunks,
    /// the kept state through the live state.
    struct Dev {
        shape: Shape,
        rows: Vec<u64>,
        kept: Vec<u64>,
        kept_draft: Vec<u64>,
        /// The rows a kept position copied with its state (`Shape::kept_rows`).
        kept_rows: Vec<Vec<u64>>,
        live: u64,
        /// The drafter's context (rings and block state): kept and restored with the live state.
        draft: u64,
        /// The indexer entries of the rows, in place like them.
        index: Vec<u64>,
        park_rows: Vec<Vec<u64>>,
        park_state: Vec<u64>,
        /// Chunks a copy moves before it fails (`None`: none fails).
        fail_after: Option<usize>,
        copies: u64,
    }

    impl Dev {
        /// The live state (and, for a shape that keeps them, the rows) into kept slot `s`.
        fn keep(&mut self, s: usize) {
            self.kept[s] = self.live;
            self.kept_draft[s] = self.draft;
            if self.shape.kept_rows {
                self.kept_rows[s] = self.rows.clone();
            }
        }

        /// Kept slot `s` back into the live state (and the rows).
        fn take(&mut self, s: usize) {
            self.live = self.kept[s];
            self.draft = self.kept_draft[s];
            if self.shape.kept_rows {
                self.rows = self.kept_rows[s].clone();
            }
        }
    }

    struct Site<'a> {
        dev: &'a mut Dev,
        table: &'a mut PrefixCache,
    }

    impl Site<'_> {
        fn chunks(&mut self, slot: usize, from: u64, to: u64, save: bool) -> std::result::Result<u64, String> {
            let Shape { tile, chunk, .. } = self.dev.shape;
            let range = chunk_range(tile, chunk, from, to);
            for (n, c) in range.clone().enumerate() {
                if self.dev.fail_after == Some(n) {
                    return Err("copy failed".into());
                }
                let rows = c * chunk as usize..(c + 1) * chunk as usize;
                let park = self.dev.park_rows[slot].get_mut(rows.clone()).ok_or("past the slot")?;
                if save {
                    park.copy_from_slice(&self.dev.rows[rows]);
                } else {
                    self.dev.rows[rows].copy_from_slice(park);
                }
            }
            self.dev.copies += 1;
            Ok(range.len() as u64 * chunk)
        }
    }

    impl ParkSite for Site<'_> {
        fn table(&self) -> &PrefixCache {
            self.table
        }
        fn table_mut(&mut self) -> &mut PrefixCache {
            self.table
        }
        fn row_tiles(&self) -> u64 {
            self.dev.shape.rows / self.dev.shape.tile
        }
        fn park(&mut self, slot: usize, from: u64, to: u64, kept: usize) -> std::result::Result<HbmCopyStats, String> {
            self.dev.take(kept);
            let bytes = self.chunks(slot, from, to, true)?;
            self.dev.park_state[slot] = self.dev.live;
            Ok(HbmCopyStats { bytes, ..HbmCopyStats::default() })
        }
        fn unpark(
            &mut self,
            slot: usize,
            from: u64,
            to: u64,
            kept: Option<usize>,
            _ring: bool,
        ) -> std::result::Result<HbmCopyStats, String> {
            let bytes = self.chunks(slot, from, to, false)?;
            if let Some(k) = kept {
                self.dev.live = self.dev.park_state[slot];
                self.dev.keep(k);
            }
            Ok(HbmCopyStats { bytes, ..HbmCopyStats::default() })
        }
    }

    struct Engine {
        table: PrefixCache,
        tier: ParkTier,
        dev: Dev,
        seed: u64,
        /// The rows of the last prompt as the context radar summed them up, by address.
        summed: Vec<u64>,
        /// How many of these served a later request.
        served: usize,
    }

    impl Engine {
        fn new(kept: u64, park_slots: u64, slot_rows: u64) -> Self {
            Self::with(TILED, kept, park_slots, slot_rows)
        }

        fn with(shape: Shape, kept: u64, park_slots: u64, slot_rows: u64) -> Self {
            let g = ParkGeometry {
                caches: 2,
                heads: 1,
                row_bytes: 64,
                uniform_rows: true,
                tile: shape.tile,
                state_bytes: 128,
                ring_bytes: 0,
            };
            let one = park_tier_plan(&crate::prefix_park::Config { bytes: u64::MAX, rows: slot_rows, copy: Default::default() }, &g, 1, kept, 0, None).unwrap();
            let asked = crate::prefix_park::Config { bytes: park_slots * one.slot_bytes, rows: slot_rows, copy: Default::default() };
            let plan = match park_slots {
                0 => ParkPlan { slots: 0, ..one },
                _ => park_tier_plan(&asked, &g, 1, kept, 0, None).unwrap(),
            };
            assert_eq!(plan.slots, park_slots);
            Self {
                table: match shape.single_row {
                    true => PrefixCache::single_row(kept, 128),
                    false => PrefixCache::new(shape.tile, kept, 128, true, 0),
                },
                tier: ParkTier::new(1 << 40, plan, true, 0, false),
                dev: Dev {
                    shape,
                    rows: vec![0; shape.rows as usize],
                    kept: vec![0; kept as usize],
                    kept_draft: vec![0; kept as usize],
                    kept_rows: vec![vec![0; shape.rows as usize]; kept as usize],
                    live: 0,
                    draft: 0,
                    index: vec![0; shape.rows as usize / INDEX_ROWS],
                    park_rows: vec![vec![0; plan.slot_rows() as usize]; park_slots as usize],
                    park_state: vec![0; park_slots as usize],
                    fail_after: None,
                    copies: 0,
                },
                seed: 0x9e37_79b9_7f4a_7c15,
                summed: Vec::new(),
                served: 0,
            }
        }

        fn noise(&mut self) -> u64 {
            self.seed ^= self.seed << 13;
            self.seed ^= self.seed >> 7;
            self.seed ^= self.seed << 17;
            self.seed
        }

        /// One request, as [`Snapshots`] and a prompt pass run it: park and restore, plan,
        /// restore the resume state, prefill, keep, generate `gen` rows; `cancel_at`: the prefill
        /// stops after that many rows. Asserts that every row and the state the request starts
        /// from are the ones a prefill from scratch writes. Returns the rows it took over, or
        /// `None` when a copy failed (the request fails, as the engine's does).
        fn request(&mut self, prompt: &[i32], wanted: bool, gen: usize, cancel_at: Option<usize>) -> Option<u64> {
            let n = prompt.len();
            let mut site = Site { dev: &mut self.dev, table: &mut self.table };
            let restored = self
                .tier
                .begin_request(&mut site, prompt, &[], wanted, false)
                .and_then(|_| self.tier.restore_request(&mut site, prompt, &[], wanted, false));
            let restored = match restored {
                Ok(r) => r,
                Err(_) => {
                    // `Snapshots::failed`
                    self.table.request_end(false, 0);
                    self.summed.clear();
                    return None;
                }
            };
            let plan = self.table.plan_from(prompt, &[], wanted, false, restored);
            assert!(plan.resume < n as u64);
            assert_eq!(plan.resume > 0, plan.resume_slot.is_some());
            assert!(plan.resume == 0 || (wanted && plan.resume < plan.lcp));
            let resume = plan.resume as usize;
            if let Some(s) = plan.resume_slot {
                self.dev.take(s);
            }
            // the summaries that stay are those of the rows there are now
            self.summed.truncate(InPlace::of(plan.resume, restored.is_some()).rows() as usize);
            assert_eq!(self.summed, self.dev.rows[..self.summed.len()], "summaries behind a resume at {resume}");
            self.served += self.summed.len();
            self.summed.extend((self.summed.len()..cancel_at.map_or(n, |c| c.clamp(resume, n))).map(|p| row(prompt, p)));
            if self.dev.shape.block > 0 {
                self.summed.clear();
                return Some(self.blocks(prompt, &plan, gen, cancel_at));
            }
            // what the request takes over is what a prefill from scratch writes
            if resume > 0 {
                assert_eq!(self.dev.live, state(prompt, resume), "resumed state at {resume}");
            }
            for p in 0..resume {
                assert_eq!(self.dev.rows[p], row(prompt, p), "row {p} of a resume at {resume}");
            }
            let Shape { tile, rows, .. } = self.dev.shape;
            let end = cancel_at.map_or(n, |c| c.clamp(resume, n));
            for p in resume..end {
                self.dev.rows[p] = row(prompt, p);
                self.dev.live = state(prompt, p + 1);
                if (p + 1) as u64 % tile == 0 {
                    if let Some(s) = plan.capture_at((p + 1) as u64 / tile) {
                        self.dev.keep(s);
                    }
                }
            }
            if end < n {
                // `Snapshots::stopped`
                let tiles = end as u64 / tile;
                self.table.tiles_done(prompt, &[], tiles);
                self.table.prefill_end(prompt, &[], end as u64);
                if let Some(s) = self.table.keep_stop(prompt, &[]) {
                    self.dev.keep(s);
                    self.table.tiles_done(prompt, &[], tiles);
                }
                self.table.request_end(true, end as u64);
                return Some(plan.resume);
            }
            // generation writes rows past the prompt, and the live state, with what no prefill
            // of any prompt writes
            let written = (n + gen).min(rows as usize);
            for p in n..written {
                self.dev.rows[p] = self.noise();
            }
            self.dev.live = self.noise();
            // `Snapshots::finished`
            self.table.tiles_done(prompt, &[], n as u64 / tile);
            self.table.prefill_end(prompt, &[], n as u64);
            self.table.request_end(true, written as u64);
            Some(plan.resume)
        }

        /// [`Self::request`] on a block verifier, from its resume position: the prompt in blocks
        /// (a cancel at `cancel_at` stops at the top of a block, or, inside one, after the
        /// target wrote it and before the drafter read it), each block's kept position by
        /// [`block_captures`], then generation. Returns the rows it took over.
        fn blocks(&mut self, prompt: &[i32], plan: &Plan, gen: usize, cancel_at: Option<usize>) -> u64 {
            let n = prompt.len();
            let resume = plan.resume as usize;
            let Shape { tile, block, rows: ctx, .. } = self.dev.shape;
            if resume == 0 {
                // a cold request starts from the reset state
                (self.dev.live, self.dev.draft) = (0, 0);
            } else {
                // what the request takes over is what a cold pass of this prompt writes there:
                // the rows, their indexer entries, the state and the drafter's context, whatever
                // blocks either pass runs
                let cold = cold_blocks(self.dev.shape, prompt, resume);
                assert_eq!(&self.dev.rows[..resume], &cold.rows[..resume], "rows below {resume}");
                let entries = resume / INDEX_ROWS;
                assert_eq!(&self.dev.index[..entries], &cold.index[..entries], "indexer entries below {resume}");
                assert_eq!(self.dev.live, cold.live, "state at {resume}");
                assert_eq!(self.dev.draft, cold.draft, "drafter context at {resume}");
            }
            let mut pos = resume;
            // the live state is one a later request can go on from
            let mut consistent = true;
            while pos < n {
                if cancel_at.is_some_and(|c| c <= pos) {
                    return self.stop_blocks(prompt, plan, pos, consistent);
                }
                let keep = next_capture(plan, tile, pos as u64).map(|at| at as usize);
                let w = next_block(prompt, pos, block as usize, keep);
                let last = pos + w == n;
                target_block(&mut self.dev.rows, &mut self.dev.index, &mut self.dev.live, prompt, pos, w);
                if cancel_at.is_some_and(|c| c < pos + w) {
                    return self.stop_blocks(prompt, plan, pos, false);
                }
                draft_block(&mut self.dev.draft, &self.dev.rows, pos, w, last);
                let eligible = (pos + w).is_multiple_of(tile as usize) && !last;
                let (keep, skip) = block_captures(plan, tile, pos as u64, (pos + w) as u64, eligible);
                assert!(skip.is_empty(), "a block of {w} rows from {pos} went past a position to keep");
                if let Some(slot) = keep {
                    self.dev.keep(slot);
                }
                consistent = eligible;
                pos += w;
            }
            let written = (n + gen).min(ctx as usize);
            for p in n..written {
                self.dev.rows[p] = self.noise();
                if p % INDEX_ROWS == INDEX_ROWS - 1 {
                    self.dev.index[p / INDEX_ROWS] = index_entry(&self.dev.rows, p / INDEX_ROWS);
                }
            }
            self.dev.live = self.noise();
            self.dev.draft = self.noise();
            self.table.tiles_done(prompt, &[], n as u64 / tile);
            self.table.prefill_end(prompt, &[], n as u64);
            self.table.request_end(true, written as u64);
            plan.resume
        }

        /// `Snapshots::stopped` after `rows` rows of a block pass.
        fn stop_blocks(&mut self, prompt: &[i32], plan: &Plan, rows: usize, consistent: bool) -> u64 {
            let tiles = rows as u64 / self.dev.shape.tile;
            self.table.tiles_done(prompt, &[], tiles);
            self.table.prefill_end(prompt, &[], rows as u64);
            if let Some(slot) = self.table.keep_stop_with(prompt, &[], consistent) {
                self.dev.keep(slot);
                self.table.tiles_done(prompt, &[], tiles);
            }
            self.table.request_end(true, rows as u64);
            plan.resume
        }
    }

    /// Rows of the block a block verifier runs at `pos`: one that would reach an image token is an
    /// image block of [`IMAGE_ROWS`] rows. Before the next position to keep (`keep`) a text block
    /// is the widest of `block`, half of it and [`IMAGE_ROWS`] rows that starts on a multiple of
    /// its rows and does not run past it; behind the last one it is `block` rows while that many
    /// are left, then a narrower one (not the last when more than half a block is left), then the
    /// tail of the prompt.
    fn next_block(prompt: &[i32], pos: usize, block: usize, keep: Option<usize>) -> usize {
        let left = prompt.len() - pos;
        let image = |w: usize| prompt[pos..pos + w].contains(&IMAGE);
        let w = match keep {
            Some(at) => [block, block / 2].into_iter().find(|&w| pos.is_multiple_of(w) && pos + w <= at && !image(w)).unwrap_or(IMAGE_ROWS),
            None if left < block && left > block / 2 => block / 2,
            None => left.min(block),
        };
        if image(w) { IMAGE_ROWS.min(left) } else { w }
    }

    fn index_entry(rows: &[u64], entry: usize) -> u64 {
        rows[entry * INDEX_ROWS..(entry + 1) * INDEX_ROWS].iter().fold(0, |h, &r| mix(h, r))
    }

    /// The target's pass over a block: a row is the same in every block (measured on the card), an
    /// indexer entry is written with its last row, and the state reads every row.
    fn target_block(rows: &mut [u64], index: &mut [u64], live: &mut u64, prompt: &[i32], pos: usize, w: usize) {
        for p in pos..pos + w {
            rows[p] = row(prompt, p);
            *live = mix(*live, rows[p]);
            if p % INDEX_ROWS == INDEX_ROWS - 1 {
                index[p / INDEX_ROWS] = index_entry(rows, p / INDEX_ROWS);
            }
        }
    }

    /// The drafter reads a block: a context pass, or behind the prompt's last block a proposal.
    fn draft_block(draft: &mut u64, rows: &[u64], pos: usize, w: usize, last: bool) {
        *draft = rows[pos..pos + w].iter().fold(*draft, |h, &r| mix(h, r));
        if last {
            *draft = mix(*draft, 1);
        }
    }

    struct Cold {
        rows: Vec<u64>,
        index: Vec<u64>,
        live: u64,
        draft: u64,
    }

    /// A cold block pass of `prompt` that ends a block at `upto` rows.
    fn cold_blocks(shape: Shape, prompt: &[i32], upto: usize) -> Cold {
        let mut c = Cold { rows: vec![0; shape.rows as usize], index: vec![0; shape.rows as usize / INDEX_ROWS], live: 0, draft: 0 };
        let mut pos = 0;
        while pos < upto {
            let w = next_block(prompt, pos, shape.block as usize, Some(upto));
            target_block(&mut c.rows, &mut c.index, &mut c.live, prompt, pos, w);
            draft_block(&mut c.draft, &c.rows, pos, w, false);
            pos += w;
        }
        c
    }

    #[test]
    fn a_side_request_no_longer_costs_the_main_conversation_its_prompt() {
        let mut e = Engine::new(4, 2, 64);
        let main: Vec<i32> = (1..=60).collect();
        assert_eq!(e.request(&main, true, 5, None), Some(0));
        let kept = e.table.kept_rows();
        assert!(kept >= 40);
        // a title request: nothing in common
        let side: Vec<i32> = (900..910).collect();
        assert_eq!(e.request(&side, true, 3, None), Some(0));
        assert!(e.tier.last().parked);
        // the next turn of the main conversation comes back from its parking slot
        let mut next = main.clone();
        next.extend(500..520);
        let reused = e.request(&next, true, 5, None).unwrap();
        assert!(e.tier.last().restored);
        assert_eq!(reused, kept, "the last kept position of the main prompt");
        let s = e.tier.stats();
        assert_eq!((s.parks, s.restores, s.entries), (1, 1, 1));
        // without parking the same turn reads its prompt again
        let mut off = Engine::new(4, 0, 64);
        off.request(&main, true, 5, None);
        off.request(&side, true, 3, None);
        assert_eq!(off.request(&next, true, 5, None), Some(0));
    }

    #[test]
    fn alternating_conversations_resume_exactly_what_a_cold_prefill_writes() {
        for (shape, kept, parked, slot_rows, seed) in [
            (TILED, 4, 2, 64, 1u64),
            (TILED, 2, 1, 32, 2),
            (TILED, 8, 3, 128, 3),
            (TILED, 4, 4, 16, 4),
            (WHOLE, 1, 2, ROWS, 5),
            (WHOLE, 4, 3, ROWS, 6),
            (WHOLE, 2, 1, ROWS, 7),
            (BLOCKS, 4, 0, ROWS, 8),
            (BLOCKS, 8, 0, ROWS, 9),
            (BLOCKS, 2, 0, ROWS, 10),
        ] {
            let mut e = Engine::with(shape, kept, parked, slot_rows);
            let mut rng = seed.wrapping_mul(0x2545_f491_4f6c_dd1d) | 1;
            let mut next = |m: u64| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng % m
            };
            let system: Vec<i32> = (1..=9).collect();
            let mut talks: Vec<Vec<i32>> = (0..3).map(|i| [system.clone(), vec![100 * (i + 1)]].concat()).collect();
            let (mut hits, mut restores) = (0, 0);
            for _ in 0..600 {
                let pick = next(5) as usize;
                let wanted = next(10) != 0;
                let cancel = (next(8) == 0).then(|| next(ROWS) as usize);
                let gen = next(6) as usize;
                let prompt = if pick < talks.len() {
                    // the conversation's next turn: its prompt, the reply, the new message
                    let t = &mut talks[pick];
                    for _ in 0..1 + next(12) {
                        // a block verifier also gets images, which move its blocks off the tiles
                        let image = shape.block > 0 && next(30) == 0;
                        t.push(if image { IMAGE } else { 1000 + next(50) as i32 });
                    }
                    if t.len() + 8 >= ROWS as usize {
                        *t = [system.clone(), vec![100 * (pick as i32 + 1)]].concat();
                    }
                    t.clone()
                } else {
                    // a short side request, sometimes with the same system prompt
                    let mut p = if next(2) == 0 { system.clone() } else { vec![] };
                    for _ in 0..1 + next(10) {
                        p.push(2000 + next(50) as i32);
                    }
                    p
                };
                if next(40) == 0 {
                    e.dev.fail_after = Some(next(3) as usize);
                }
                let r = e.request(&prompt, wanted, gen, cancel);
                e.dev.fail_after = None;
                hits += u64::from(r.is_some_and(|r| r > 0));
                restores += u64::from(e.tier.last().restored);
                let s = e.tier.stats();
                assert!(s.entries <= parked && s.evictions <= s.parks && s.restores <= s.parks + s.restores);
            }
            assert!(hits > 100 && (parked == 0 || restores > 10), "{hits} hits, {restores} restores");
            assert!(shape.block > 0 || e.served > 0, "no request kept a summary");
        }
    }

    #[test]
    fn a_copy_that_fails_leaves_nothing_to_resume_from() {
        let mut e = Engine::new(4, 2, 64);
        let main: Vec<i32> = (1..=60).collect();
        let side: Vec<i32> = (900..910).collect();
        let mut next = main.clone();
        next.extend(500..520);
        e.request(&main, true, 5, None);
        // the park fails after one chunk: the request fails, the slot holds nothing
        e.dev.fail_after = Some(1);
        assert_eq!(e.request(&side, true, 3, None), None);
        e.dev.fail_after = None;
        assert_eq!(e.tier.stats().entries, 0);
        assert_eq!(e.table.stats().held_positions, 0);
        // so the main turn reads its prompt again, and still parks and comes back after that
        assert_eq!(e.request(&next, true, 5, None), Some(0));
        e.request(&side, true, 3, None);
        assert!(e.tier.last().parked);
        // a restore that fails in the middle: the table forgets the rows it overwrote
        e.dev.fail_after = Some(2);
        let mut third = next.clone();
        third.extend(600..610);
        assert_eq!(e.request(&third, true, 5, None), None);
        e.dev.fail_after = None;
        assert_eq!(e.table.stats().held_positions, 0);
        assert_eq!(e.tier.stats().entries, 0);
        assert_eq!(e.request(&third, true, 5, None), Some(0));
    }

    // An engine whose kept position holds every row (Qwen4 Direct one row at a time): a side
    // request parks the held prompt whole, and its next turn resumes one row before the old end.
    #[test]
    fn a_whole_state_engine_parks_the_main_conversation_for_a_side_request() {
        for kept in [1, 4] {
            let mut e = Engine::with(WHOLE, kept, 2, ROWS);
            let main: Vec<i32> = (1..=60).collect();
            assert_eq!(e.request(&main, true, 5, None), Some(0));
            let side: Vec<i32> = (900..910).collect();
            assert_eq!(e.request(&side, true, 3, None), Some(0));
            assert!(e.tier.last().parked);
            let mut next = main.clone();
            next.extend(500..520);
            assert_eq!(e.request(&next, true, 5, None), Some(59), "one row before the old end");
            assert!(e.tier.last().restored);
            // the same turn without parking reads its prompt again
            let mut off = Engine::with(WHOLE, kept, 0, ROWS);
            off.request(&main, true, 5, None);
            off.request(&side, true, 3, None);
            assert_eq!(off.request(&next, true, 5, None), Some(0));
        }
    }

    // A next turn that changes rows below the kept position, a cancelled prompt and a parked
    // prompt that a full arena evicts: each resumes no further than what a cold read writes
    // (`Engine::request` checks every row and the state it takes over).
    #[test]
    fn a_whole_state_engine_resumes_only_rows_a_cold_read_writes() {
        let main: Vec<i32> = (1..=60).collect();
        let side: Vec<i32> = (900..910).collect();
        // rows changed below the kept position, after a side request: nothing to resume
        let mut e = Engine::with(WHOLE, 1, 2, ROWS);
        e.request(&main, true, 5, None);
        e.request(&side, true, 3, None);
        let mut changed = main.clone();
        changed[30] = 7777;
        changed.extend(500..510);
        assert!(e.request(&changed, true, 5, None).unwrap() <= 30);
        // a prompt cancelled after 40 rows resumes from no further than its stop
        let mut e = Engine::with(WHOLE, 1, 2, ROWS);
        assert_eq!(e.request(&main, true, 5, Some(40)), Some(0));
        assert!(e.request(&main, true, 5, None).unwrap() <= 40);
        // three conversations, two parking slots: the one parked longest ago is evicted and
        // read again; the others come back
        let mut e = Engine::with(WHOLE, 1, 2, ROWS);
        let talks: Vec<Vec<i32>> = (0..3).map(|i| (1..=40).map(|t| t + 100 * i).collect()).collect();
        for t in &talks {
            e.request(t, true, 3, None);
        }
        e.request(&side, true, 3, None);
        assert_eq!(e.tier.stats().evictions, 1);
        let turn = |t: &Vec<i32>| [t.clone(), vec![5000]].concat();
        assert_eq!(e.request(&turn(&talks[0]), true, 3, None), Some(0), "evicted");
        assert_eq!(e.request(&turn(&talks[2]), true, 3, None), Some(39));
        assert!(e.tier.last().restored);
    }

    // A block verifier keeps a position only on its grid, at the end of a full block that is not
    // the prompt's last: a next turn resumes there with the rows, the indexer entries below it, the
    // state and the drafter's context of a cold read (`Engine::blocks` checks each of them).
    #[test]
    fn a_block_verifier_resumes_on_its_grid_with_or_without_an_image_before() {
        let main: Vec<i32> = (1..=60).collect();
        let turn = |p: &[i32], more: std::ops::Range<i32>| [p, &more.collect::<Vec<_>>()].concat();
        // blocks 0..56 by 8 and a tail of 4: the anchor (48) and the ladder behind it are kept
        let mut e = Engine::with(BLOCKS, 4, 0, ROWS);
        assert_eq!(e.request(&main, true, 5, None), Some(0));
        assert_eq!(e.table.held_boundaries(), vec![24, 40, 48]);
        assert_eq!(e.request(&turn(&main, 500..520), true, 5, None), Some(48));
        // a prompt of 61 rows: generation completes the indexer entry of rows 60..64, and the
        // next turn still resumes at a position the prompt pass wrote everything below
        let mut e = Engine::with(BLOCKS, 4, 0, ROWS);
        let odd = turn(&main, 61..62);
        e.request(&odd, true, 7, None);
        let next = turn(&odd, 900..930);
        assert_eq!(e.request(&next, true, 3, None), Some(48));
        // an image at row 20: the blocks behind it go back to the tile boundaries, so the next
        // turn does not read the image again
        let mut pic = main.clone();
        pic[20] = IMAGE;
        let mut e = Engine::with(BLOCKS, 4, 0, ROWS);
        e.request(&pic, true, 5, None);
        assert_eq!(e.table.held_boundaries(), vec![24, 40, 48]);
        assert_eq!(e.request(&turn(&pic, 500..520), true, 5, None), Some(48));
        // a position between two images serves a next turn without the second one
        let mut two: Vec<i32> = (1..=36).collect();
        (two[2], two[19]) = (IMAGE, IMAGE);
        let mut e = Engine::with(BLOCKS, 4, 0, ROWS);
        e.request(&two, true, 5, None);
        assert_eq!(e.request(&turn(&two[..19], 500..531), true, 5, None), Some(16));
        // an image at row 60, with a block of text behind it
        let mut late = turn(&main, 61..90);
        late[60] = IMAGE;
        let mut e = Engine::with(BLOCKS, 4, 0, ROWS);
        e.request(&late, true, 5, None);
        assert_eq!(e.request(&turn(&late, 500..520), true, 5, None), Some(80));
    }

    // A cancelled block pass keeps the state behind its last full block when it stops between
    // blocks, and none when it stops inside one (the drafter has not read that block yet).
    #[test]
    fn a_cancelled_block_pass_keeps_only_a_state_a_cold_read_reaches() {
        let main: Vec<i32> = (1..=60).collect();
        let mut e = Engine::with(BLOCKS, 4, 0, ROWS);
        assert_eq!(e.request(&main, true, 5, Some(24)), Some(0));
        assert_eq!(e.table.held_boundaries(), vec![24]);
        assert_eq!(e.request(&main, true, 5, None), Some(24));
        // inside the block 16..24: the rows up to 16 are held, without a state to resume from
        let mut e = Engine::with(BLOCKS, 4, 0, ROWS);
        assert_eq!(e.request(&main, true, 5, Some(21)), Some(0));
        assert_eq!(e.table.stats().held_positions, 0);
        assert_eq!(e.request(&main, true, 5, None), Some(0));
        // an image at row 2 and a cancel at 24, behind the last position the plan keeps: the pass
        // stops on the grid, so a longer prompt goes on from there
        let mut short: Vec<i32> = (1..=26).collect();
        short[2] = IMAGE;
        let mut e = Engine::with(BLOCKS, 4, 0, ROWS);
        e.request(&short, true, 5, Some(24));
        assert_eq!(e.table.held_boundaries(), vec![8, 16, 24]);
        let longer = [short.clone(), (100..120).collect()].concat();
        assert_eq!(e.request(&longer, true, 5, None), Some(24));
    }

    #[test]
    fn chunks_cover_the_tiles_a_copy_asks_for() {
        for tile in [1u64, 2, 4, 8] {
            let tiles = CHUNK / tile;
            for from in 0..20 {
                for to in from..20 {
                    let r = chunk_range(tile, CHUNK, from, to);
                    assert!(r.start as u64 * tiles <= from);
                    assert!(r.end as u64 * tiles >= to);
                    assert!(r.end as u64 * tiles < to + tiles);
                    assert!(from - r.start as u64 * tiles < tiles);
                }
            }
        }
    }

    #[test]
    fn parking_slots_hold_whole_chunks_apart_from_each_other_and_the_caches() {
        let chunk = 64 * 1024u64;
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 1 << 30).unwrap();
        let caches: Vec<Span> = (0..3).map(|_| arena.persistent(4 * chunk, CACHE_LINE).unwrap()).collect();
        let live = [arena.persistent(8192, CACHE_LINE).unwrap(), arena.persistent(4096, CACHE_LINE).unwrap()];
        let rows = Rows { caches: caches.clone(), chunks: 4, chunk_rows: 1024, compact: None };
        assert_eq!(rows.chunk_bytes().unwrap(), (chunk, 64));
        let ask = crate::prefix_park::Config { bytes: 1 << 30, rows: 1500, copy: Default::default() };
        let plan = park_plan(&ask, &rows, 256, slot_bytes(&live), 4, 0, None).unwrap();
        assert_eq!(plan.slot_rows(), 2048, "rows asked, in whole chunks");
        assert_eq!(plan.runs, 3);
        assert_eq!(plan.slot_bytes, 2 * 3 * chunk + 12288);
        let few = crate::prefix_park::Config { bytes: 3 * plan.slot_bytes + 1, ..ask };
        let plan = park_plan(&few, &rows, 256, slot_bytes(&live), 4, 0, None).unwrap();
        assert_eq!(plan.slots, 3);
        let pool = arena.persistent(plan.bytes(), CACHE_LINE).unwrap();
        let at = SlotLayout { base: pool.address(), plan };
        let mut seen: Vec<Span> = Vec::new();
        for slot in 0..3 {
            let start = at.slot_addr(slot).unwrap();
            for c in 0..2 {
                for (r, [from, to]) in chunk_pieces(&at, pool, &rows, slot, c).unwrap().into_iter().enumerate() {
                    assert_eq!(from, caches[r].subspan(c * chunk, chunk).unwrap());
                    assert!(to.address() >= start && to.address() + to.bytes() <= start + at.state_off());
                    assert!(to.address().is_multiple_of(CACHE_LINE) && to.bytes() == chunk);
                    assert!(caches.iter().chain(&live).all(|s| !s.overlaps(to)));
                    assert!(seen.iter().all(|s| !s.overlaps(to)));
                    seen.push(to);
                }
            }
            // a chunk past the slot has no place in it
            assert!(chunk_pieces(&at, pool, &rows, slot, 2).is_err());
            let state = pool.subspan(start - pool.address() + at.state_off(), plan.state_bytes).unwrap();
            assert!(seen.iter().all(|s| !s.overlaps(state)));
            assert_eq!(pieces(&live, state, 1).unwrap()[0].len(), 2);
        }
        assert!(chunk_pieces(&at, pool, &rows, 3, 0).is_err());
        // caches of two sizes, or chunks that hold no whole rows, are refused
        let odd = Rows { caches: vec![caches[0], caches[1].subspan(0, 2 * chunk).unwrap()], ..rows.clone() };
        assert!(odd.chunk_bytes().is_err());
        assert!(Rows { chunk_rows: 1000, ..rows.clone() }.chunk_bytes().is_err());
        assert!(Rows { caches: vec![caches[0], caches[0]], ..rows.clone() }.chunk_bytes().is_err());
        assert!(rows.geometry(384, 0).is_err());
    }

    // Caches of several sizes (K and V beside an indexer's rows) park as one run: a chunk of the
    // slot holds that chunk of every cache, one after another.
    #[test]
    fn caches_of_different_sizes_park_in_one_run() {
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 1 << 30).unwrap();
        let chunk = [64 * 1024u64, 64 * 1024, 16 * 1024, 4 * 1024];
        let caches: Vec<Span> = chunk.iter().map(|n| arena.persistent(4 * n, CACHE_LINE).unwrap()).collect();
        let rows = Rows { caches: caches.clone(), chunks: 4, chunk_rows: 1024, compact: None };
        let ask = crate::prefix_park::Config { bytes: 1 << 20, rows: 1500, copy: Default::default() };
        let plan = park_plan(&ask, &rows, 128, 4096, 4, 0, None).unwrap();
        let all: u64 = chunk.iter().sum();
        assert_eq!((plan.runs, plan.slot_rows(), plan.slot_bytes), (1, 2048, 2 * all + 4096));
        let pool = arena.persistent(plan.bytes(), CACHE_LINE).unwrap();
        let at = SlotLayout { base: pool.address(), plan };
        for slot in 0..plan.slots as usize {
            let mut next = at.slot_addr(slot).unwrap();
            for c in 0..2 {
                for (i, [from, to]) in chunk_pieces(&at, pool, &rows, slot, c).unwrap().into_iter().enumerate() {
                    assert_eq!(from, caches[i].subspan(c * chunk[i], chunk[i]).unwrap());
                    assert_eq!((to.address(), to.bytes()), (next, chunk[i]));
                    next += chunk[i];
                }
            }
            assert_eq!(next, at.slot_addr(slot).unwrap() + at.state_off());
            assert!(chunk_pieces(&at, pool, &rows, slot, 2).is_err());
        }
    }

    #[test]
    fn copies_split_every_piece_once_and_in_order() {
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 1 << 32).unwrap();
        let big = 3 * LARGEST_COPY + 4096;
        let a = arena.persistent(big, CACHE_LINE).unwrap();
        let b = arena.persistent(big, CACHE_LINE).unwrap();
        let c = arena.persistent(4096, CACHE_LINE).unwrap();
        let d = arena.persistent(4096, CACHE_LINE).unwrap();
        for save in [true, false] {
            let copies = split_copies(&[[a, b], [c, d]], save).unwrap();
            assert_eq!(copies.len(), 5);
            let (from, to) = if save { (a, b) } else { (b, a) };
            let mut at = 0;
            for &(x, y) in &copies[..4] {
                assert!(x.bytes() <= LARGEST_COPY && x.bytes() == y.bytes());
                assert_eq!((x.address(), y.address()), (from.address() + at, to.address() + at));
                at += x.bytes();
            }
            assert_eq!(at, big);
            assert_eq!(copies[4], if save { (c, d) } else { (d, c) });
        }
        assert!(split_copies(&[[a, c]], true).is_err());
    }

    #[test]
    fn bypass_cancel_block_retains_authorized_slots_without_copies_or_draft_work() {
        let prompt: Vec<i32> = (0..120).map(|i| i * 7 + 1).collect();
        let mut h = Engine::with(BLOCKS, 3, 0, ROWS);

        // Warm the block-verifier table with a normal pass.
        assert_eq!(h.request(&prompt, true, 16, None), Some(0));
        let held = h.table.held_boundaries();
        assert!(!held.is_empty());
        let first_slot = held[0] as usize;

        // Warm bypass cancelled right after the target drained `first_slot` rows (consistent=false:
        // drafter, settle and snapshot copy are all skipped!): the existing authorized slot keeps
        // its lookahead, and the next normal request resumes at `first_slot` with exact cold state
        // (verified by `Engine::blocks` against `cold_blocks`).
        let plan = h.table.plan_from(&prompt, &[], false, false, None);
        assert!(plan.captures.is_empty());
        assert_eq!(h.table.stop_plan(first_slot as u64), StopPlan::RetainExisting);
        let mut pos = 0;
        while pos < first_slot {
            let w = next_block(&prompt, pos, BLOCKS.block as usize, None).min(first_slot - pos);
            target_block(&mut h.dev.rows, &mut h.dev.index, &mut h.dev.live, &prompt, pos, w);
            // Intentionally leave `h.dev.draft` dirty to prove the existing slot restores it.
            h.dev.draft = h.noise();
            pos += w;
        }
        let kept_before = (h.dev.kept.clone(), h.dev.kept_draft.clone());
        h.stop_blocks(&prompt, &plan, first_slot, false);
        assert_eq!((h.dev.kept.clone(), h.dev.kept_draft.clone()), kept_before, "bypass cancel must not overwrite any slot");
        assert_eq!(h.request(&prompt, true, 8, None), Some(first_slot as u64));

        // Warm bypass diverging AT `first_slot`: stop_plan is None, consistent=false keeps no
        // lookahead, and retry reads from row 0.
        let mut div = prompt[..first_slot].to_vec();
        div.extend((0..prompt.len() - first_slot).map(|i| 50_000 + i as i32));
        let plan = h.table.plan_from(&div, &[], false, false, None);
        assert!(plan.captures.is_empty());
        assert_eq!(h.table.stop_plan(first_slot as u64), StopPlan::None);
        let mut pos = 0;
        while pos < first_slot {
            let w = next_block(&div, pos, BLOCKS.block as usize, None).min(first_slot - pos);
            target_block(&mut h.dev.rows, &mut h.dev.index, &mut h.dev.live, &div, pos, w);
            pos += w;
        }
        h.stop_blocks(&div, &plan, first_slot, false);
        assert_eq!(h.request(&prompt, true, 8, None), Some(0));
    }

    #[test]
    fn prefix_transfer_exact_fit_overflow_and_hard_failures() {
        const BASE0: u64 = 0x1001_6000_8000_0000;
        const BASE1: u64 = 0x1001_6004_0000_0000;
        let w0 = Region { base: BASE0, bytes: 4096 };
        let w1 = Region { base: BASE1, bytes: 8192 };

        // Empty input always succeeds cleanly.
        assert_eq!(plan_transfers_numeric([w0, w1], &[]).unwrap(), vec![]);
        assert_eq!(
            plan_transfers_numeric([Region { base: u64::MAX, bytes: 1 }, w1], &[]).unwrap(),
            vec![]
        );

        // Exact fit on both sides (0 bytes remaining on side 0 and side 1).
        let exact = [MovePair {
            addr0: BASE0,
            bytes0: 4096,
            addr1: BASE1 + 4096,
            bytes1: 4096,
        }];
        assert_eq!(
            plan_transfers_numeric([w0, w1], &exact).unwrap(),
            vec![PlannedTransfer {
                off0: 0,
                len0: 4096,
                off1: 4096,
                len1: 4096,
                rows: 1,
                width: 4096,
                pitch0: 4096,
                pitch1: 4096,
            }]
        );

        // Exact fit of multi-row pitched transfer ending at the last byte of both allocations.
        let pitched_w0 = Region { base: BASE0, bytes: 3 * 512 + 128 };
        let pitched_w1 = Region { base: BASE1, bytes: 3 * 256 + 128 };
        let pitched_exact: Vec<MovePair> = (0..4)
            .map(|r| MovePair {
                addr0: BASE0 + r * 512,
                bytes0: 128,
                addr1: BASE1 + r * 256,
                bytes1: 128,
            })
            .collect();
        assert_eq!(
            plan_transfers_numeric([pitched_w0, pitched_w1], &pitched_exact).unwrap(),
            vec![PlannedTransfer {
                off0: 0,
                len0: 3 * 512 + 128,
                off1: 0,
                len1: 3 * 256 + 128,
                rows: 4,
                width: 128,
                pitch0: 512,
                pitch1: 256,
            }]
        );

        // 1 byte past the end on side 0 or side 1 is a hard failure (never split).
        assert_eq!(
            plan_transfers_numeric([Region { bytes: pitched_w0.bytes - 1, ..pitched_w0 }, pitched_w1], &pitched_exact),
            Err(PlanError::OutOfRange)
        );
        assert_eq!(
            plan_transfers_numeric([pitched_w0, Region { bytes: pitched_w1.bytes - 1, ..pitched_w1 }], &pitched_exact),
            Err(PlanError::OutOfRange)
        );

        // 1 byte before base on side 0 or side 1 is a hard failure.
        assert_eq!(
            plan_transfers_numeric([w0, w1], &[MovePair { addr0: BASE0 - 1, bytes0: 128, addr1: BASE1, bytes1: 128 }]),
            Err(PlanError::OutOfRange)
        );
        assert_eq!(
            plan_transfers_numeric([w0, w1], &[MovePair { addr0: BASE0, bytes0: 128, addr1: BASE1 - 1, bytes1: 128 }]),
            Err(PlanError::OutOfRange)
        );

        // 1 byte past end on single move and oversized (> 32 MiB) move on either side.
        let big_w0 = Region { base: BASE0, bytes: LARGEST_COPY + 256 };
        let big_w1 = Region { base: BASE1, bytes: LARGEST_COPY + 256 };
        assert_eq!(
            plan_transfers_numeric([big_w0, big_w1], &[MovePair { addr0: BASE0, bytes0: LARGEST_COPY + 257, addr1: BASE1, bytes1: LARGEST_COPY + 257 }]),
            Err(PlanError::OutOfRange)
        );
        assert_eq!(
            plan_transfers_numeric([big_w0, Region { bytes: LARGEST_COPY + 255, ..big_w1 }], &[MovePair { addr0: BASE0, bytes0: LARGEST_COPY + 256, addr1: BASE1, bytes1: LARGEST_COPY + 256 }]),
            Err(PlanError::OutOfRange)
        );

        // Size mismatch and zero-byte moves are hard failures.
        assert_eq!(
            plan_transfers_numeric([w0, w1], &[MovePair { addr0: BASE0, bytes0: 128, addr1: BASE1, bytes1: 256 }]),
            Err(PlanError::SizeMismatchOrEmpty)
        );
        assert_eq!(
            plan_transfers_numeric([w0, w1], &[MovePair { addr0: BASE0, bytes0: 0, addr1: BASE1, bytes1: 0 }]),
            Err(PlanError::SizeMismatchOrEmpty)
        );

        // Wrapping enclosing allocations overflow cleanly on either side.
        let wrap = Region { base: u64::MAX - 64, bytes: 128 };
        assert_eq!(
            plan_transfers_numeric([wrap, w1], &[MovePair { addr0: u64::MAX - 64, bytes0: 32, addr1: BASE1, bytes1: 32 }]),
            Err(PlanError::Overflow)
        );
        assert_eq!(
            plan_transfers_numeric([w0, wrap], &[MovePair { addr0: BASE0, bytes0: 32, addr1: u64::MAX - 64, bytes1: 32 }]),
            Err(PlanError::Overflow)
        );

        // Direct checked-side overflow and extent boundaries.
        let full = Region { base: 0, bytes: u64::MAX };
        assert_eq!(check_side_in_rust(full, 0, 0, 128, 128), SideOutcome::Invalid);
        assert_eq!(check_side_in_rust(full, 0, 2, 128, 64), SideOutcome::Invalid);
        assert_eq!(check_side_in_rust(full, 0, 64, 128, u64::MAX / 32), SideOutcome::Overflow);
        assert_eq!(check_side_in_rust(full, 0, 2, 128, u64::MAX - 64), SideOutcome::Overflow);
        assert_eq!(
            check_side_in_rust(full, 0, 2, 128, STRICT_EXTENT_LIMIT - 129),
            SideOutcome::Ok { offset: 0, len: STRICT_EXTENT_LIMIT - 1 }
        );
        assert_eq!(
            check_side_in_rust(full, 0, 2, 128, STRICT_EXTENT_LIMIT - 128),
            SideOutcome::ExtentLimit
        );

        // Huge move (`u64::MAX` bytes inside full 64-bit region) reports exact split count in O(1)
        // via `BufferTooSmall` without overflow or allocating gigabytes.
        let mut empty_out = [];
        let expected_pieces = (u64::MAX - 1) / LARGEST_COPY + 1;
        assert_eq!(
            plan_into_in_rust([full, full], &[MovePair { addr0: 0, bytes0: u64::MAX, addr1: 0, bytes1: u64::MAX }], &mut empty_out),
            Ok(PlanInto::BufferTooSmall(expected_pieces))
        );
        // Two moves near `u64::MAX` split cleanly instead of overflowing `(rows - 1) * pitch + width`.
        let far_pair = [
            MovePair { addr0: 0, bytes0: 128, addr1: 0, bytes1: 128 },
            MovePair { addr0: u64::MAX - 128, bytes0: 128, addr1: 128, bytes1: 128 },
        ];
        assert_eq!(plan_transfers_numeric([full, full], &far_pair).unwrap().len(), 2);
    }

    #[test]
    fn prefix_transfer_limits_asymmetric_pitches_and_split_vs_reject() {
        const BASE0: u64 = 0x1001_6000_8000_0000;
        const BASE1: u64 = 0x1001_6010_0000_0000;
        const MIB: u64 = 1 << 20;
        let big = [Region { base: BASE0, bytes: 16 << 30 }, Region { base: BASE1, bytes: 16 << 30 }];

        // Strict 4 GiB extent limit on side 0 (side 1 tiny): (2-1)*p + w == 2^32 - 1 coalesces; 2^32 splits.
        let at_max_side0 = [
            MovePair { addr0: BASE0, bytes0: 128, addr1: BASE1, bytes1: 128 },
            MovePair { addr0: BASE0 + STRICT_EXTENT_LIMIT - 129, bytes0: 128, addr1: BASE1 + 128, bytes1: 128 },
        ];
        let coalesced0 = plan_transfers_numeric(big, &at_max_side0).unwrap();
        assert_eq!(coalesced0.len(), 1);
        assert_eq!((coalesced0[0].rows, coalesced0[0].len0, coalesced0[0].len1), (2, STRICT_EXTENT_LIMIT - 1, 256));

        let at_4gib_side0 = [
            MovePair { addr0: BASE0, bytes0: 128, addr1: BASE1, bytes1: 128 },
            MovePair { addr0: BASE0 + STRICT_EXTENT_LIMIT - 128, bytes0: 128, addr1: BASE1 + 128, bytes1: 128 },
        ];
        let split0 = plan_transfers_numeric(big, &at_4gib_side0).unwrap();
        assert_eq!(split0.len(), 2, "exact 4 GiB extent on side 0 must split cleanly");

        // Symmetric strict 4 GiB extent limit on side 1 (side 0 tiny).
        let at_max_side1 = [
            MovePair { addr0: BASE0, bytes0: 128, addr1: BASE1, bytes1: 128 },
            MovePair { addr0: BASE0 + 128, bytes0: 128, addr1: BASE1 + STRICT_EXTENT_LIMIT - 129, bytes1: 128 },
        ];
        let coalesced1 = plan_transfers_numeric(big, &at_max_side1).unwrap();
        assert_eq!(coalesced1.len(), 1);
        assert_eq!((coalesced1[0].rows, coalesced1[0].len0, coalesced1[0].len1), (2, 256, STRICT_EXTENT_LIMIT - 1));

        let at_4gib_side1 = [
            MovePair { addr0: BASE0, bytes0: 128, addr1: BASE1, bytes1: 128 },
            MovePair { addr0: BASE0 + 128, bytes0: 128, addr1: BASE1 + STRICT_EXTENT_LIMIT - 128, bytes1: 128 },
        ];
        assert_eq!(plan_transfers_numeric(big, &at_4gib_side1).unwrap().len(), 2);

        // Multi-row (3 rows) strict 4 GiB boundary: 2 * ((1<<31) - 65) + 128 = 4 GiB - 2 vs 4 GiB.
        let p_ok = (1u64 << 31) - 65;
        let p_over = (1u64 << 31) - 64;
        let three = |p: u64| -> Vec<MovePair> {
            (0..3).map(|r| MovePair { addr0: BASE0 + r * p, bytes0: 128, addr1: BASE1 + r * 256, bytes1: 128 }).collect()
        };
        let t_ok = plan_transfers_numeric(big, &three(p_ok)).unwrap();
        assert_eq!((t_ok.len(), t_ok[0].rows, t_ok[0].len0), (1, 3, STRICT_EXTENT_LIMIT - 2));
        let t_over = plan_transfers_numeric(big, &three(p_over)).unwrap();
        assert_eq!(t_over.iter().map(|t| t.rows).collect::<Vec<_>>(), vec![2, 1]);

        // Exact PITCHED_ROWS = 64 vs 65.
        let rows65: Vec<MovePair> = (0..65)
            .map(|r| MovePair { addr0: BASE0 + r * 512, bytes0: 128, addr1: BASE1 + r * 256, bytes1: 128 })
            .collect();
        assert_eq!(plan_transfers_numeric(big, &rows65[..64]).unwrap().iter().map(|t| t.rows).collect::<Vec<_>>(), vec![64]);
        assert_eq!(plan_transfers_numeric(big, &rows65).unwrap().iter().map(|t| t.rows).collect::<Vec<_>>(), vec![64, 1]);

        // Exact PITCHED_BYTES = 256 MiB (32 x 8 MiB) vs 33rd row.
        let bytes33: Vec<MovePair> = (0..33)
            .map(|r| MovePair { addr0: BASE0 + r * (16 * MIB), bytes0: 8 * MIB, addr1: BASE1 + r * (8 * MIB), bytes1: 8 * MIB })
            .collect();
        assert_eq!(plan_transfers_numeric(big, &bytes33[..32]).unwrap().iter().map(|t| t.rows).collect::<Vec<_>>(), vec![32]);
        assert_eq!(plan_transfers_numeric(big, &bytes33).unwrap().iter().map(|t| t.rows).collect::<Vec<_>>(), vec![32, 1]);

        // Asymmetric pitches: one side strided, other side contiguous => pitched limit (256 MiB), NOT 32 MiB contiguous limit.
        let asym_s0_strided: Vec<MovePair> = (0..9)
            .map(|r| MovePair { addr0: BASE0 + r * (64 * MIB), bytes0: 32 * MIB, addr1: BASE1 + r * (32 * MIB), bytes1: 32 * MIB })
            .collect();
        assert_eq!(
            plan_transfers_numeric(big, &asym_s0_strided).unwrap().iter().map(|t| (t.rows, t.pitch0, t.pitch1)).collect::<Vec<_>>(),
            vec![(8, 64 * MIB, 32 * MIB), (1, 32 * MIB, 32 * MIB)]
        );
        let asym_s1_strided: Vec<MovePair> = (0..9)
            .map(|r| MovePair { addr0: BASE0 + r * (32 * MIB), bytes0: 32 * MIB, addr1: BASE1 + r * (64 * MIB), bytes1: 32 * MIB })
            .collect();
        assert_eq!(
            plan_transfers_numeric(big, &asym_s1_strided).unwrap().iter().map(|t| (t.rows, t.pitch0, t.pitch1)).collect::<Vec<_>>(),
            vec![(8, 32 * MIB, 64 * MIB), (1, 32 * MIB, 32 * MIB)]
        );

        // Both sides contiguous => capped at LARGEST_COPY = 32 MiB (16 x 2 MiB fits; 17th splits).
        let contig17: Vec<MovePair> = (0..17)
            .map(|r| MovePair { addr0: BASE0 + r * (2 * MIB), bytes0: 2 * MIB, addr1: BASE1 + r * (2 * MIB), bytes1: 2 * MIB })
            .collect();
        assert_eq!(plan_transfers_numeric(big, &contig17[..16]).unwrap().iter().map(|t| t.rows).collect::<Vec<_>>(), vec![16]);
        assert_eq!(plan_transfers_numeric(big, &contig17).unwrap().iter().map(|t| t.rows).collect::<Vec<_>>(), vec![16, 1]);

        // Oversized move (> 32 MiB) splits cleanly, and a subsequent move matching the tail width
        // preserves existing coalescing semantics.
        let split_then_follow = [
            MovePair { addr0: BASE0, bytes0: LARGEST_COPY + 4096, addr1: BASE1, bytes1: LARGEST_COPY + 4096 },
            MovePair { addr0: BASE0 + LARGEST_COPY + 8192, bytes0: 4096, addr1: BASE1 + LARGEST_COPY + 4096, bytes1: 4096 },
        ];
        let joined = plan_transfers_numeric(big, &split_then_follow).unwrap();
        assert_eq!(
            joined.iter().map(|t| (t.rows, t.width, t.pitch0, t.pitch1)).collect::<Vec<_>>(),
            vec![(1, LARGEST_COPY, LARGEST_COPY, LARGEST_COPY), (2, 4096, 8192, 4096)]
        );

        // Disjoint/non-rising, pitch < width (overlapping), pitch change, and width change all split (never reject).
        let non_rising = [
            MovePair { addr0: BASE0 + 4096, bytes0: 128, addr1: BASE1, bytes1: 128 },
            MovePair { addr0: BASE0, bytes0: 128, addr1: BASE1 + 128, bytes1: 128 },
        ];
        assert_eq!(plan_transfers_numeric(big, &non_rising).unwrap().len(), 2);
        let overlap_pitch = [
            MovePair { addr0: BASE0, bytes0: 256, addr1: BASE1, bytes1: 256 },
            MovePair { addr0: BASE0 + 128, bytes0: 256, addr1: BASE1 + 256, bytes1: 256 },
        ];
        assert_eq!(plan_transfers_numeric(big, &overlap_pitch).unwrap().len(), 2);
        let pitch_change = [
            MovePair { addr0: BASE0, bytes0: 128, addr1: BASE1, bytes1: 128 },
            MovePair { addr0: BASE0 + 512, bytes0: 128, addr1: BASE1 + 256, bytes1: 128 },
            MovePair { addr0: BASE0 + 1280, bytes0: 128, addr1: BASE1 + 512, bytes1: 128 },
        ];
        assert_eq!(plan_transfers_numeric(big, &pitch_change).unwrap().iter().map(|t| t.rows).collect::<Vec<_>>(), vec![2, 1]);

        // Contrast: moving the legal split move 1 byte past `within0` turns split into hard failure.
        let tight = [Region { base: BASE0, bytes: STRICT_EXTENT_LIMIT - 1 }, big[1]];
        assert_eq!(plan_transfers_numeric(tight, &at_4gib_side0), Err(PlanError::OutOfRange));
    }

    #[test]
    fn prefix_transfer_descriptors_programs_and_real_family_staging_layouts() {
        use crate::engine::direct_lanes::{copy_pages, stage_pieces, StagePairs};
        use g2cf_exec::packets::{dag::Dag, SyncPool};

        const MIB: u64 = 1 << 20;
        let commands = Arena::hbm(0x1001_6000_5000_0000, 8 << 20).unwrap().backing();
        let sync = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();
        let mut hbm = Arena::hbm(0x1001_6001_0000_0000, 16 << 30).unwrap();
        let slab = hbm.persistent(6 << 30, CACHE_LINE).unwrap();
        let own = hbm.persistent(6 << 30, CACHE_LINE).unwrap();

        // Real EdmaTransfer + Dag packet validation on asymmetric pitched, contiguous, and 4 GiB-split layouts.
        let moves = vec![
            // Asymmetric pitched run (4 rows, side 0 pitch 4 MiB, side 1 pitch 2 MiB, width 1 MiB)
            (slab.subspan(0, MIB).unwrap(), own.subspan(0, MIB).unwrap()),
            (slab.subspan(4 * MIB, MIB).unwrap(), own.subspan(2 * MIB, MIB).unwrap()),
            (slab.subspan(8 * MIB, MIB).unwrap(), own.subspan(4 * MIB, MIB).unwrap()),
            (slab.subspan(12 * MIB, MIB).unwrap(), own.subspan(6 * MIB, MIB).unwrap()),
            // Cache-line-aligned strict 4 GiB boundary: 2 rows at 4 GiB - 128 coalesce, 3rd splits.
            (slab.subspan(16 * MIB, CACHE_LINE).unwrap(), own.subspan(16 * MIB, CACHE_LINE).unwrap()),
            (
                slab.subspan(16 * MIB + STRICT_EXTENT_LIMIT - 2 * CACHE_LINE, CACHE_LINE).unwrap(),
                own.subspan(16 * MIB + 256, CACHE_LINE).unwrap(),
            ),
            // Exact 4 GiB apart from the previous move => must split into its own transfer.
            (
                slab.subspan(16 * MIB + 512 * MIB, CACHE_LINE).unwrap(),
                own.subspan(16 * MIB + 512, CACHE_LINE).unwrap(),
            ),
            (
                slab.subspan(16 * MIB + 512 * MIB + STRICT_EXTENT_LIMIT - CACHE_LINE, CACHE_LINE).unwrap(),
                own.subspan(16 * MIB + 768, CACHE_LINE).unwrap(),
            ),
        ];
        let planned = transfers(&moves, [slab, own]).unwrap();
        assert_eq!(planned.iter().map(|t| t.rows).collect::<Vec<_>>(), vec![4, 2, 1, 1]);
        assert_eq!(pages(&planned), 2 * planned.len());
        assert_eq!(copy_pages(&moves, Some([slab, own])).unwrap(), planned.len());

        // Lower every transfer into real EdmaTransfer + Dag in both save and restore directions.
        let starts = program_starts(&planned);
        assert_eq!(starts[0], 0);
        for save in [true, false] {
            for (k, &first) in starts.iter().enumerate() {
                let end = starts.get(k + 1).copied().unwrap_or(planned.len());
                let nodes: Vec<Node> = planned[first..end]
                    .iter()
                    .map(|t| Ok(Node { op: Operation::Edma(t.edma(save)?), after: vec![] }))
                    .collect::<Result<_>>()
                    .unwrap();
                let dag = Dag::new(&nodes, &[slab, own], commands, &[], &sync).unwrap();
                assert_eq!(dag.increments() as usize, end - first);
            }
        }

        // Real family staging patterns (Gemma4 / Inkling2 / Qwen3 / Qwen4: `within: Some(...)`) vs
        // Muse Glimmer linear fallback (`within: None`).
        let mut stage_chunks = Vec::new();
        for c in 0..4u64 {
            let mut pairs = Vec::new();
            for layer in 0..16u64 {
                let off_s = layer * (8 * MIB) + c * (2 * MIB);
                let off_l = layer * (4 * MIB) + c * MIB;
                pairs.push((slab.subspan(off_s, MIB).unwrap(), own.subspan(off_l, MIB).unwrap()));
            }
            stage_chunks.push(pairs);
        }
        let state_form: Vec<(Span, Span)> = (0..48u64)
            .map(|l| (slab.subspan((512 + 4 * l) * MIB, 3 * MIB).unwrap(), own.subspan((512 + 3 * l) * MIB, 3 * MIB).unwrap()))
            .collect();
        let spared: Vec<(Span, Span)> = (0..16u64)
            .map(|l| (slab.subspan(l * (8 * MIB), 2048).unwrap(), own.subspan((1024 * MIB) + l * 2048, 2048).unwrap()))
            .collect();
        let pitched_stage = StagePairs {
            save: vec![state_form.clone()],
            load: vec![state_form.clone()],
            chunks: stage_chunks.clone(),
            spared: spared.clone(),
            within: Some([slab, own]),
        };
        // 1 transfer for 48-row state (save) + 1 (load) + 2 * (4 chunks * 1 transfer + 1 spared transfer) = 12 pages.
        assert_eq!(pitched_stage.pages().unwrap(), 12);

        // Muse Glimmer fallback (`within: None`) stays strictly on linear `stage_pieces` without pitched coalescing.
        let muse_stage = StagePairs {
            save: vec![state_form.clone()],
            load: vec![state_form],
            chunks: stage_chunks,
            spared,
            within: None,
        };
        assert_eq!(
            copy_pages(&muse_stage.chunks[0], None).unwrap(),
            stage_pieces(&muse_stage.chunks[0], true).unwrap().len()
        );
        assert_eq!(muse_stage.pages().unwrap(), 48 + 48 + 2 * (4 * 16 + 16));
    }

    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn prefix_transfer_differential_rust_vs_openrattle() {
        use gaudium_base::both::{self, Dice, Part, Same};

        const MIB: u64 = 1 << 20;
        let mut d = Dice(0x9330_cafe);
        let mut hits = [0usize; 8];

        let compare_both = |within: [Region; 2], moves: &[MovePair], hits: &mut [usize; 8]| {
            let rust_res = plan_in_rust(within, moves);
            let (ans, same) = both::compare(
                Part::Bounds,
                moves.len().saturating_mul(std::mem::size_of::<MovePair>()),
                || Same(rust_res.clone()),
                || Same(rattle::plan_in_rattle(within, moves)),
            );
            assert!(same, "Rust and OpenRattle differed on within={within:?} moves={moves:?}");
            match &ans.0 {
                Ok(list) if list.is_empty() => hits[0] += 1,
                Ok(list) => {
                    if list.iter().any(|t| t.rows > 1 && !(t.pitch0 == t.width && t.pitch1 == t.width)) {
                        hits[1] += 1; // coalesced pitched
                    }
                    if list.iter().any(|t| t.rows > 1 && t.pitch0 == t.width && t.pitch1 == t.width) {
                        hits[2] += 1; // coalesced contiguous
                    }
                    if list.len() > moves.len() {
                        hits[3] += 1; // split oversized move
                    }
                    if list.len() > 1 && list.len() <= moves.len() {
                        hits[4] += 1; // split across limit / gap / width
                    }
                    for t in list {
                        assert!(t.rows >= 1 && t.rows <= PITCHED_ROWS);
                        assert!(t.width >= 1 && t.width <= LARGEST_COPY);
                        assert!(t.rows * t.width <= PITCHED_BYTES);
                        assert!(t.pitch0 >= t.width && t.pitch1 >= t.width);
                        assert!(!(t.rows == 1 || (t.pitch0 == t.width && t.pitch1 == t.width)) || t.rows * t.width <= LARGEST_COPY);
                        assert_eq!(t.len0, (t.rows - 1) * t.pitch0 + t.width);
                        assert_eq!(t.len1, (t.rows - 1) * t.pitch1 + t.width);
                        assert!(t.len0 < STRICT_EXTENT_LIMIT && t.len1 < STRICT_EXTENT_LIMIT);
                        assert!(t.off0.checked_add(t.len0).is_some_and(|e| e <= within[0].bytes));
                        assert!(t.off1.checked_add(t.len1).is_some_and(|e| e <= within[1].bytes));
                    }
                }
                Err(PlanError::SizeMismatchOrEmpty) => hits[5] += 1,
                Err(PlanError::OutOfRange) => hits[6] += 1,
                Err(PlanError::Overflow) => hits[7] += 1,
            }
        };

        // Deterministic boundary & overflow corpus (including exact fit, 1 past, strict 4 GiB, asymmetric pitches, u64::MAX).
        let base0 = 0x1001_6000_8000_0000u64;
        let base1 = 0x1001_6010_0000_0000u64;
        let big = [Region { base: base0, bytes: 16 << 30 }, Region { base: base1, bytes: 16 << 30 }];
        compare_both(big, &[], &mut hits);
        compare_both([Region { base: u64::MAX - 32, bytes: 64 }, big[1]], &[MovePair { addr0: u64::MAX - 32, bytes0: 16, addr1: base1, bytes1: 16 }], &mut hits);
        compare_both([big[0], Region { base: u64::MAX - 32, bytes: 64 }], &[MovePair { addr0: base0, bytes0: 16, addr1: u64::MAX - 32, bytes1: 16 }], &mut hits);
        compare_both(big, &[MovePair { addr0: base0, bytes0: 128, addr1: base1, bytes1: 128 }, MovePair { addr0: base0 + STRICT_EXTENT_LIMIT - 129, bytes0: 128, addr1: base1 + 128, bytes1: 128 }], &mut hits);
        compare_both(big, &[MovePair { addr0: base0, bytes0: 128, addr1: base1, bytes1: 128 }, MovePair { addr0: base0 + STRICT_EXTENT_LIMIT - 128, bytes0: 128, addr1: base1 + 128, bytes1: 128 }], &mut hits);
        compare_both(big, &[MovePair { addr0: base0, bytes0: 128, addr1: base1, bytes1: 128 }, MovePair { addr0: base0 + 128, bytes0: 128, addr1: base1 + STRICT_EXTENT_LIMIT - 129, bytes1: 128 }], &mut hits);
        compare_both(big, &[MovePair { addr0: base0, bytes0: 128, addr1: base1, bytes1: 128 }, MovePair { addr0: base0 + 128, bytes0: 128, addr1: base1 + STRICT_EXTENT_LIMIT - 128, bytes1: 128 }], &mut hits);

        // Adversarial `plan_into` comparison (exact `BufferTooSmall` on `u64::MAX` move, zero OOM).
        let full = Region { base: 0, bytes: u64::MAX };
        let huge = [MovePair { addr0: 0, bytes0: u64::MAX, addr1: 0, bytes1: u64::MAX }];
        let mut r_out = [];
        let mut rt_out = [];
        assert_eq!(
            plan_into_in_rust([full, full], &huge, &mut r_out),
            rattle::plan_into_in_rattle([full, full], &huge, &mut rt_out)
        );
        // Tight buffer vs exact buffer on multi-piece split.
        let split_case = [
            MovePair { addr0: base0, bytes0: 3 * LARGEST_COPY + 4096, addr1: base1, bytes1: 3 * LARGEST_COPY + 4096 },
            MovePair { addr0: base0 + 4 * LARGEST_COPY, bytes0: 4096, addr1: base1 + 4 * LARGEST_COPY, bytes1: 4096 },
        ];
        for cap in [0usize, 1, 3, 4, 5] {
            let zero = PlannedTransfer { off0: 0, len0: 0, off1: 0, len1: 0, rows: 0, width: 0, pitch0: 0, pitch1: 0 };
            let mut a = vec![zero; cap];
            let mut b = vec![zero; cap];
            let ra = plan_into_in_rust(big, &split_case, &mut a);
            let rb = rattle::plan_into_in_rattle(big, &split_case, &mut b);
            assert_eq!(ra, rb, "cap={cap}");
            if let Ok(PlanInto::Ok(n)) = ra {
                assert_eq!(&a[..n], &b[..n], "cap={cap}");
            }
        }

        // 5,000 seeded randomized scenarios covering exact bounds, overflows, asymmetric pitches,
        // 4 GiB boundaries, contiguous vs pitched limits, splits, and disjoint/illegal moves.
        for _ in 0..5_000 {
            let scenario = d.below(10);
            let (within, moves) = match scenario {
                0 => {
                    // Structured pitched run near row / byte / 4 GiB limits.
                    let w = [128, 4096, MIB, 8 * MIB, 16 * MIB, 32 * MIB][d.below(6)];
                    let n = 1 + d.below(70);
                    let p0 = match d.below(4) {
                        0 => w,
                        1 => w + 128 * (1 + d.below(16) as u64),
                        2 => STRICT_EXTENT_LIMIT.saturating_sub(w + d.below(3) as u64),
                        _ => (STRICT_EXTENT_LIMIT / 2).saturating_sub(w / 2).saturating_add(d.below(4) as u64),
                    };
                    let p1 = match d.below(4) {
                        0 => w,
                        1 => w + 256 * (1 + d.below(16) as u64),
                        2 => STRICT_EXTENT_LIMIT.saturating_sub(w + d.below(3) as u64),
                        _ => w * 2,
                    };
                    let moves: Vec<MovePair> = (0..n as u64)
                        .map(|r| MovePair {
                            addr0: base0.saturating_add(r.saturating_mul(p0)),
                            bytes0: w,
                            addr1: base1.saturating_add(r.saturating_mul(p1)),
                            bytes1: w,
                        })
                        .collect();
                    let span0 = (n as u64).saturating_mul(p0).saturating_add(w).min(128 << 30);
                    let span1 = (n as u64).saturating_mul(p1).saturating_add(w).min(128 << 30);
                    let slack0 = if d.below(5) == 0 { span0.saturating_sub(1) } else { span0 };
                    let slack1 = if d.below(5) == 0 { span1.saturating_sub(1) } else { span1 };
                    ([Region { base: base0, bytes: slack0 }, Region { base: base1, bytes: slack1 }], moves)
                }
                1 => {
                    // Contiguous both-sides run around 32 MiB limit.
                    let w = [128, 64 * 1024, 2 * MIB, 4 * MIB, 16 * MIB, 32 * MIB][d.below(6)];
                    let n = 1 + d.below(20);
                    let moves: Vec<MovePair> = (0..n as u64)
                        .map(|r| MovePair { addr0: base0 + r * w, bytes0: w, addr1: base1 + r * w, bytes1: w })
                        .collect();
                    (big, moves)
                }
                2 => {
                    // Oversized moves (> 32 MiB) mixed with normal moves.
                    let n = 1 + d.below(4);
                    let mut off = 0u64;
                    let mut moves = Vec::new();
                    for _ in 0..n {
                        let sz = if d.below(2) == 0 { LARGEST_COPY + 1 + d.below(64 * MIB as usize) as u64 } else { 4096 };
                        moves.push(MovePair { addr0: base0 + off, bytes0: sz, addr1: base1 + off, bytes1: sz });
                        off += sz + 4096;
                    }
                    (big, moves)
                }
                3 => {
                    // Size mismatch or zero-length moves.
                    let b0 = if d.below(2) == 0 { 0 } else { 128 * (1 + d.below(8) as u64) };
                    let b1 = if d.below(2) == 0 { 0 } else { b0 + 128 };
                    (big, vec![MovePair { addr0: base0, bytes0: b0, addr1: base1, bytes1: b1 }])
                }
                4 => {
                    // Wrapping region overflow.
                    let r_bad = Region { base: u64::MAX - d.below(1024) as u64, bytes: 1025 + d.below(4096) as u64 };
                    let within = if d.below(2) == 0 { [r_bad, big[1]] } else { [big[0], r_bad] };
                    (within, vec![MovePair { addr0: within[0].base, bytes0: 64, addr1: within[1].base, bytes1: 64 }])
                }
                5 => (big, vec![]),
                _ => {
                    // Disjoint / random offsets, possibly below base or past end.
                    let n = 1 + d.below(12);
                    let cap0 = 64 * MIB;
                    let cap1 = 64 * MIB;
                    let within = [Region { base: base0, bytes: cap0 }, Region { base: base1, bytes: cap1 }];
                    let moves: Vec<MovePair> = (0..n)
                        .map(|_| {
                            let w = [128, 256, 4096, 65536][d.below(4)];
                            let a0 = match d.below(6) {
                                0 => base0.saturating_sub(1 + d.below(256) as u64),
                                1 => base0 + cap0 - w + 1,
                                _ => base0 + d.below((cap0 - w) as usize) as u64,
                            };
                            let a1 = match d.below(6) {
                                0 => base1.saturating_sub(1 + d.below(256) as u64),
                                1 => base1 + cap1 - w + 1,
                                _ => base1 + d.below((cap1 - w) as usize) as u64,
                            };
                            MovePair { addr0: a0, bytes0: w, addr1: a1, bytes1: w }
                        })
                        .collect();
                    (within, moves)
                }
            };
            compare_both(within, &moves, &mut hits);
        }

        for (idx, count) in hits.iter().enumerate() {
            assert!(*count >= 25, "branch {idx} exercised only {count} times: {hits:?}");
        }
        let report = both::report();
        let line = report.lines().find(|l| l.contains("Bounds:")).expect("Bounds report line");
        assert!(line.contains(" 0 differ"), "{line}");
    }

    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    const CLOSE_GUARD_CASE: &str = "GAUDIUM_TEST_DIRECT_PREFIX_CLOSE_CASE";

    /// Subprocess helper for `direct_prefix_executes_openrattle_before_card_open_and_falls_back_after`.
    /// Does nothing unless `GAUDIUM_TEST_DIRECT_PREFIX_CLOSE_CASE` is set.
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn direct_prefix_card_open_guard_child() {
        use crate::engine::direct_lanes::{copy_pages, StagePairs};
        use gaudium_base::{before_a_card, both};

        let Ok(mode) = std::env::var(CLOSE_GUARD_CASE) else {
            return;
        };
        let mut hbm = Arena::hbm(0x1001_6001_0000_0000, 1 << 30).unwrap();
        let slab = hbm.persistent(256 << 20, CACHE_LINE).unwrap();
        let own = hbm.persistent(256 << 20, CACHE_LINE).unwrap();
        let moves: Vec<(Span, Span)> = (0..8u64)
            .map(|r| (slab.subspan(r * (4 << 20), 1 << 20).unwrap(), own.subspan(r * (2 << 20), 1 << 20).unwrap()))
            .collect();
        let stage = StagePairs {
            save: vec![moves.clone()],
            load: vec![moves.clone()],
            chunks: vec![moves.clone()],
            spared: vec![],
            within: Some([slab, own]),
        };

        // Before card open: Rattle is open; zero calls recorded behind close.
        assert!(!both::closed());
        let pre_transfers = transfers(&moves, [slab, own]).unwrap();
        let pre_pages = copy_pages(&moves, Some([slab, own])).unwrap();
        let pre_stage_pages = stage.pages().unwrap();
        assert_eq!((pre_transfers.len(), pre_pages, pre_stage_pages), (1, 1, 4));
        assert!(both::calls_behind_the_close().is_empty());

        // Production card-open routing guard closes Rattle for the rest of the process.
        before_a_card().unwrap();
        assert!(both::closed());

        // After card open: falls back to Rust control with identical answers and records behind-close calls.
        let post_transfers = transfers(&moves, [slab, own]).unwrap();
        let post_pages = copy_pages(&moves, Some([slab, own])).unwrap();
        let post_stage_pages = stage.pages().unwrap();
        assert_eq!(post_transfers, pre_transfers);
        assert_eq!(post_pages, pre_pages);
        assert_eq!(post_stage_pages, pre_stage_pages);

        let behind = both::calls_behind_the_close();
        if mode == "rust" {
            assert!(behind.is_empty(), "GAUDIUM_RATTLE=rust should never hit behind-close: {behind:?}");
        } else {
            assert!(
                behind.iter().any(|(place, calls)| place.contains("Bounds for ") && *calls >= 1),
                "mode={mode}: expected behind-close Bounds call, got {behind:?}"
            );
        }
        println!("\n{}", both::report());
        println!("direct-prefix-guard-ok:{mode}");
    }

    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn direct_prefix_executes_openrattle_before_card_open_and_falls_back_after() {
        use std::process::Command;

        for mode in ["rattle", "both", "rust"] {
            let out = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "engine::direct_prefix::tests::direct_prefix_card_open_guard_child",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CLOSE_GUARD_CASE, mode)
                .env("GAUDIUM_RATTLE", mode)
                .output()
                .unwrap();
            let stdout = String::from_utf8(out.stdout).unwrap();
            let stderr = String::from_utf8(out.stderr).unwrap();
            assert!(out.status.success(), "mode={mode}\nstdout:\n{stdout}\nstderr:\n{stderr}");
            assert!(stdout.contains(&format!("direct-prefix-guard-ok:{mode}")), "{stdout}");
            if mode == "both" {
                assert!(
                    stdout.lines().any(|l| l.starts_with("Bounds: 6 calls") && l.contains(" 0 differ")),
                    "mode=both missing Bounds comparison report:\n{stdout}"
                );
            }
            if mode != "rust" {
                assert!(
                    stderr.contains("runs in Rust and not in Rattle: this process holds a card"),
                    "mode={mode} missing card-open fallback notice:\n{stderr}"
                );
                assert!(
                    stdout.contains("with a card, in Rust alone: Bounds for "),
                    "mode={mode} missing behind-close summary:\n{stdout}"
                );
            }
        }
    }
}

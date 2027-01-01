//! Finds room for the command pages of a new program, and says what must go first.
//!
//! A single tiled window can ask the owner for a contiguous run before evicting anything.
//! A split sequence must release partial programs before retrying. Code reservations
//! are checked before transfer and installed kernels stay in the session bank.

use super::decode_cache::MIN_FREE_CMD_PAGES_FOR_COMPILE;
use crate::engine::direct_close::both;
use crate::engine::direct_refusal::{left_something, preparation_failed, CODE_WINDOW_REFUSALS};
use crate::engine::multi_card::{program_cache::ensure_idle_for_eviction, sram_guard::SramFlightGuard};
use g2cf_exec::packets::PacketError;
use std::cell::Cell;
use std::error::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::engine::nemochonk) enum ReclaimMode {
    /// Idle prompt tiles and experts of a width only one prompt length has, until `usize` command
    /// pages are free.
    Tails(usize),
    /// All of those and, if there is one, even in use, the decode programs outside the common writing
    /// widths.
    TailsAll,
    /// All idle prompt programs for complete tiles alone. A masked program does their work.
    Optional,
    /// Idle prompt tiles and their experts, oldest first, until `usize` command pages are free.
    Reading(usize),
    /// All idle prompt tiles and experts.
    ReadingAll,
    /// Those, and the decode programs outside the common writing widths.
    Cold,
    /// Programs of every kind until `usize` command pages are free, writing and draft programs last.
    Incremental(usize),
    /// Last-resort idle flush of every unpinned, non-spared cache entry to coalesce
    /// fragmented shared HBM command pages into one contiguous run.
    Full,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::engine::nemochonk) enum ReclaimTarget {
    CommandPages(ReclaimMode),
    CompactTables {
        mode: ReclaimMode,
        before: (usize, usize),
    },
}

/// Give up detached preparation inputs before evicting resident programs. A change in
/// the other resource cannot justify retrying the original refusal.
#[cfg(any(test, feature = "rapid-stage"))]
pub(super) fn reclaim_detached<S>(
    session: &mut S,
    request: ReclaimTarget,
    free: impl Fn(&S) -> usize,
    free_tables: impl Fn(&S) -> (usize, usize),
    release: impl FnOnce(&mut S) -> Result<(), String>,
) -> Result<bool, String> {
    match request {
        ReclaimTarget::CommandPages(_) => {
            let before = free(session);
            release(session)?;
            Ok(free(session) > before)
        }
        ReclaimTarget::CompactTables { before, .. } => {
            release(session)?;
            let after = free_tables(session);
            Ok(after.0 > before.0 || after.1 > before.1)
        }
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Admission {
    Single,
    Conservative,
}

#[derive(Debug)]
pub(in crate::engine::nemochonk) enum PrepareError {
    /// Discovery only. No kernels staged, routes taken or programs prepared by this attempt.
    Multi,
    Full(String),
    Failed(String),
}

impl From<String> for PrepareError {
    fn from(message: String) -> Self {
        // KernelBank adds the file only at stage_kernel, after ELF authentication.
        // TODO(proof #1217): only an exact pre-upload code reservation refusal permits reclaim. Never retry an upload or readback failure.
        if message.strip_prefix("stage kernel ").and_then(|m| m.split_once(": "))
            .is_some_and(|(file, why)| file.ends_with(".o") && CODE_WINDOW_REFUSALS.contains(&why))
        {
            Self::Full(message)
        } else {
            Self::Failed(message)
        }
    }
}

impl From<&str> for PrepareError {
    fn from(message: &str) -> Self {
        Self::from(message.to_owned())
    }
}

impl PrepareError {
    /// Older multi-program compilers return a contextual string after releasing
    /// partial DAGs. This conversion is never used for single-window binders.
    // TODO(proof #1217): a released sequence can retry only the final SDK space error, never an arbitrary validation failure.
    pub(in crate::engine::nemochonk) fn released(message: String) -> Self {
        let cause = message.rsplit_once(": ").map_or(message.as_str(), |(_, cause)| cause);
        if !left_something(&message)
            && !message.starts_with("stage kernel ")
            && (cause == PacketError::CommandSpace.to_string()
                || cause == PacketError::CompactTableSpace.to_string())
        {
            Self::Full(message)
        } else {
            Self::from(message)
        }
    }

    // The SDK checks top-page ownership before transferring any kernel bytes.
    // TODO(proof #1217): only the exact pre-upload collision permits idle reclaim.
    pub(super) fn kernel(file: &str, reason: &str) -> Self {
        let message = format!("stage kernel {file}: {reason}");
        if reason == "shared HBM top pages occupied by active prepared DAGs" {
            Self::Full(message)
        } else {
            Self::Failed(message)
        }
    }

    /// This refusal behind the release of all that was prepared before it. Behind one that failed nothing is
    /// reclaimed or tried again, and both errors are told.
    // TODO(proof #1217): only a whole release keeps a refusal that permits a retry.
    pub(super) fn rolled_back(self, undo: Result<(), Box<dyn Error>>) -> Self {
        match undo {
            Ok(()) => self,
            Err(e) => Self::Failed(undone(self.message(), Err(e))),
        }
    }

    pub(super) fn message(self) -> String {
        match self {
            Self::Multi => "expected one plain program".into(),
            Self::Failed(message) | Self::Full(message) => message,
        }
    }
}

/// `why` a step failed, behind the release of what it had prepared.
pub(in crate::engine::nemochonk) fn undone(why: String, undo: Result<(), Box<dyn Error>>) -> String {
    preparation_failed(why, undo).to_string()
}

/// A `built` step behind the return of what it borrowed from. Behind a return that failed it is given back too.
// TODO(proof #1217): Ok only if both are, a step that is Ok and not returned is given back once, and every
// error of a release is one that `left_something` knows.
pub(super) fn settled<T>(
    built: Result<T, String>, returned: Result<(), Box<dyn Error>>, give_back: impl FnOnce(T) -> Result<(), Box<dyn Error>>,
) -> Result<T, String> {
    match (built, returned) {
        (Err(e), returned) => Err(undone(e, returned)),
        (Ok(made), Err(e)) => Err(undone("a program stayed on the card".into(), both(Err::<(), _>(e), give_back(made)))),
        (built, Ok(())) => built,
    }
}

/// How the programs that caches gave up were released: a cache hands them to a callback without a result.
#[derive(Default)]
pub(super) struct Released(Cell<Option<Box<dyn Error>>>);

impl Released {
    pub(super) fn note(&self, one: Result<(), Box<dyn Error>>) {
        if one.is_err() {
            let before = self.0.take().map_or(Ok(()), Err);
            self.0.set(both(before, one).err());
        }
    }

    /// The errors as they came. A step tells them by [`Self::behind`], which marks them.
    pub(super) fn ended(&self) -> Result<(), Box<dyn Error>> {
        self.0.take().map_or(Ok(()), Err)
    }

    pub(super) fn failed(&self) -> bool {
        let e = self.0.take();
        let failed = e.is_some();
        self.0.set(e);
        failed
    }

    /// How a step ended that made room by those releases.
    // TODO(proof #1217): Ok only if the step is and every release that was noted.
    pub(super) fn behind<T>(&self, step: Result<T, String>) -> Result<T, String> {
        settled(step, self.ended(), |_| Ok(()))
    }
}

/// Ends an insert into the cache `what`, whose evicted programs `gone` tells of: one it refused is given back too.
// TODO(proof #1217): a refused program is released once, and no release that failed is lost.
pub(super) fn inserted<V>(
    what: &str, kept: Result<(), (V, String)>, gone: &Released, give_back: impl FnOnce(V) -> Result<(), Box<dyn Error>>,
) -> Result<(), String> {
    match kept {
        Ok(()) => gone.behind(Ok(())),
        Err((value, why)) => Err(undone(format!("{what} insert failed: {why}"), both(gone.ended(), give_back(value)))),
    }
}

impl Admission {
    // TODO(proof #1217): discovery declines a split plan before the first owned allocation.
    pub(super) fn check(self, single_plain: bool) -> Result<(), PrepareError> {
        if self == Self::Single && !single_plain {
            return Err(PrepareError::Multi);
        }
        Ok(())
    }

    /// Only a refusal from the owner after a successful bind authorizes reclamation.
    // TODO(proof #1217): a binder error, even one of the same type, never permits a retry.
    pub(super) fn refused(self, bound: bool, error: Box<dyn Error>, context: &str) -> PrepareError {
        let message = format!("{context}: {error}");
        if bound
            && matches!(
                error.downcast_ref(),
                Some(PacketError::CommandSpace | PacketError::CompactTableSpace)
            )
        {
            PrepareError::Full(message)
        } else {
            PrepareError::Failed(message)
        }
    }
}

/// True iff `message` is a clean (fully rolled-back) owner Compact run-table space refusal.
pub(super) fn is_compact_table_refusal(message: &str) -> bool {
    !left_something(message)
        && !message.starts_with("stage kernel ")
        && message
            .rsplit_once(": ")
            .map_or(message, |(_, cause)| cause)
            == PacketError::CompactTableSpace.to_string()
}

/// A fragmented pool can refuse a program even above the usual watermark.
// TODO(proof #1217): a retry requires an idle guard and a strict increase in free pages.
fn target(free: usize) -> Result<usize, String> {
    Ok(free
        .checked_add(1)
        .ok_or("command page count overflow")?
        .max(MIN_FREE_CMD_PAGES_FOR_COMPILE))
}

/// The only repeatable operation here is a fresh bind and prepare. Launch, publication and
/// state changes are outside this function. A second refusal is final.
// TODO(proof #1217): only one bound command-space refusal can lead to one further prepare.
#[cfg(test)]
pub(super) fn try_single<S, T>(
    session: &mut S,
    guard: impl Fn(&S) -> &SramFlightGuard,
    free: impl Fn(&S) -> usize,
    mut prepare: impl FnMut(&mut S) -> Result<T, PrepareError>,
    reclaim: impl FnOnce(&mut S, usize) -> Result<(), String>,
) -> Result<Option<T>, String> {
    let mut once = Some(reclaim);
    try_single_or_flush(session, guard, free, &mut prepare, |s, mode| match mode {
        ReclaimMode::Incremental(goal) => {
            if let Some(f) = once.take() {
                f(s, goal)?;
            }
            Ok(true)
        }
        _ => Ok(false),
    })
}

/// Tries a single-window (or atomic multi-chunk) prepare without evicting resident caches first;
/// on a code-window or bound owner command refusal, frees idle programs in tiers and tries again
/// after each one that freed pages. Programs of one prompt length go first, then those
/// another one replaces, then all that read prompts, then uncommon decode programs, then the oldest of all, and only at the end everything
/// that is idle.
///
/// Any binder/validation error (`PrepareError::Failed`) or split-plan discovery refusal
/// (`PrepareError::Multi`) returns immediately without touching any cache.
// TODO(proof #1217): only a pre-upload code refusal or recoverable command-space or pre-upload code collision escalates from
// tier to tier, with at most nine binds, an idle guard and a strict free-page increase before every
// retry. No tier before the last two frees a common writing program or a draft program.
fn tier_mode(tier: usize, goal: usize) -> ReclaimMode {
    match tier {
        0 => ReclaimMode::Tails(goal),
        1 => ReclaimMode::TailsAll,
        2 => ReclaimMode::Optional,
        3 => ReclaimMode::Reading(goal),
        4 => ReclaimMode::ReadingAll,
        5 => ReclaimMode::Cold,
        6 => ReclaimMode::Incremental(goal),
        _ => ReclaimMode::Full,
    }
}

pub(super) fn try_single_or_flush<S, T>(
    session: &mut S,
    guard: impl Fn(&S) -> &SramFlightGuard,
    free: impl Fn(&S) -> usize,
    prepare: impl FnMut(&mut S) -> Result<T, PrepareError>,
    mut reclaim: impl FnMut(&mut S, ReclaimMode) -> Result<bool, String>,
) -> Result<Option<T>, String> {
    try_single_or_flush_with_tables(
        session,
        guard,
        free,
        |_| (0, 0),
        prepare,
        |s, target| match target {
            ReclaimTarget::CommandPages(mode) => reclaim(s, mode),
            ReclaimTarget::CompactTables { .. } => Ok(false),
        },
    )
}

/// Like [`try_single_or_flush`], additionally routing clean [`PacketError::CompactTableSpace`]
/// refusals through [`ReclaimTarget::CompactTables`] and requiring a strict increase in
/// `(free_compact_table_runs, largest_compact_table_runs)` before retrying `prepare`.
// TODO(proof #1217): CompactTableSpace retries only after an idle guard and a strict increase in
// free or largest contiguous Compact table runs; CommandSpace/code-window refusals keep the exact
// free-page progression invariant.
pub(in crate::engine::nemochonk) fn try_single_or_flush_with_tables<S, T>(
    session: &mut S,
    guard: impl Fn(&S) -> &SramFlightGuard,
    free: impl Fn(&S) -> usize,
    free_tables: impl Fn(&S) -> (usize, usize),
    mut prepare: impl FnMut(&mut S) -> Result<T, PrepareError>,
    mut reclaim: impl FnMut(&mut S, ReclaimTarget) -> Result<bool, String>,
) -> Result<Option<T>, String> {
    ensure_idle_for_eviction(guard(session))?;
    let mut refusal = match prepare(session) {
        Ok(program) => return Ok(Some(program)),
        Err(PrepareError::Multi) => return Ok(None),
        Err(PrepareError::Failed(e)) => return Err(e),
        Err(PrepareError::Full(e)) => e,
    };
    for tier in 0..8 {
        ensure_idle_for_eviction(guard(session))?;
        if is_compact_table_refusal(&refusal) {
            let before = free_tables(session);
            let _ = reclaim(
                session,
                ReclaimTarget::CompactTables {
                    mode: tier_mode(tier, 0),
                    before,
                },
            )?;
            let after = free_tables(session);
            if after.0 <= before.0 && after.1 <= before.1 {
                continue;
            }
        } else {
            let before = free(session);
            let goal = target(before)?;
            let _ = reclaim(session, ReclaimTarget::CommandPages(tier_mode(tier, goal)))?;
            if free(session) <= before {
                continue;
            }
        }
        ensure_idle_for_eviction(guard(session))?;
        match prepare(session) {
            Ok(program) => return Ok(Some(program)),
            Err(PrepareError::Multi) => return Ok(None),
            Err(PrepareError::Failed(e)) => return Err(e),
            Err(PrepareError::Full(e)) => refusal = e,
        }
    }
    Err(refusal)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::multi_card::program_cache::PreparedProgramCache;

    #[derive(Default)]
    struct Pool {
        guard: SramFlightGuard,
        runs: Vec<usize>,
        binds: usize,
    }

    impl Pool {
        fn new(runs: &[usize]) -> Self {
            Self {
                runs: runs.to_vec(),
                ..Self::default()
            }
        }

        fn free(&self) -> usize {
            self.runs.iter().sum()
        }

        fn prepare(&mut self, pages: usize) -> Result<usize, PrepareError> {
            self.binds += 1;
            let Some(run) = self.runs.iter_mut().find(|run| **run >= pages) else {
                return Err(Admission::Single.refused(true, Box::new(PacketError::CommandSpace), "owner"));
            };
            *run -= pages;
            Ok(pages)
        }

        fn acquire(
            &mut self,
            pages: usize,
            reclaim: impl FnOnce(&mut Self, usize) -> Result<(), String>,
        ) -> Result<usize, String> {
            try_single(self, |s| &s.guard, Self::free, |s| s.prepare(pages), reclaim)?
                .ok_or("unexpected split plan".into())
        }
    }

    #[test]
    fn detached_donors_alone_can_retry_prefill_and_wide_moe() {
        for program in ["prefill", "wide_moe", "wide_moe_uncached"] {
            for capacity in [PacketError::CommandSpace, PacketError::CompactTableSpace] {
                let mut pool = Pool::new(&[20, 20]);
                let mut detached = Some(40);
                let free = |s: &Pool| s.runs[0];
                let tables = |s: &Pool| (s.runs[1], s.runs[1]);
                let built = try_single_or_flush_with_tables(
                    &mut pool,
                    |s| &s.guard,
                    free,
                    tables,
                    |s| {
                        s.binds += 1;
                        let room = if capacity == PacketError::CommandSpace { free(s) } else { tables(s).1 };
                        if room < 50 {
                            Err(PrepareError::released(format!("{program}: {capacity}")))
                        } else {
                            Ok(room)
                        }
                    },
                    |s, request| {
                        if reclaim_detached(s, request, free, tables, |s| {
                            assert!(s.guard.is_idle());
                            let pages = detached.take().expect("only one reclaim is needed");
                            let resource = usize::from(capacity == PacketError::CompactTableSpace);
                            s.runs[resource] += pages;
                            Ok(())
                        })? {
                            return Ok(true);
                        }
                        panic!("detached donors suffice, so no resident cache should be touched");
                    },
                );
                assert_eq!(built, Ok(Some(60)));
                assert_eq!(pool.binds, 2);
                assert!(detached.is_none());
            }
        }
    }

    #[test]
    fn a_detached_release_error_stops_wide_moe_retry() {
        let mut pool = Pool::new(&[20]);
        let got = try_single_or_flush(
            &mut pool, |s| &s.guard, Pool::free, |s| s.prepare(50), |s, mode| {
                reclaim_detached(s, ReclaimTarget::CommandPages(mode), Pool::free, |_| (0, 0), |_| {
                    Err("detached DAG release failed".into())
                })
            },
        );
        assert_eq!(got, Err("detached DAG release failed".into()));
        assert_eq!(pool.binds, 1);
    }

    #[test]
    fn code_window_at_the_top_survives_lower_page_reclaim_and_needs_an_idle_flush() {
        for reason in CODE_WINDOW_REFUSALS {
            let mut pool = Pool::new(&[27, 0]);
            let mut modes = Vec::new();
            let staged = try_single_or_flush(
                &mut pool,
                |s| &s.guard,
                Pool::free,
                |s| {
                    s.binds += 1;
                    if s.runs[1] < 16 {
                        return Err(format!("stage kernel dsa_idx_pack2_gaudi2.o: {reason}").into());
                    }
                    Ok(())
                },
                |s, mode| {
                    modes.push(mode);
                    match mode {
                        ReclaimMode::Incremental(goal) => s.runs[0] = goal,
                        ReclaimMode::Full => s.runs[1] = 16,
                        _ => {}
                    }
                    Ok(true)
                },
            );
            assert_eq!(staged, Ok(Some(())));
            assert_eq!(pool.binds, 3);
            let goal = target(27).unwrap();
            assert_eq!(modes, [
                ReclaimMode::Tails(goal), ReclaimMode::TailsAll, ReclaimMode::Optional,
                ReclaimMode::Reading(goal), ReclaimMode::ReadingAll, ReclaimMode::Cold,
                ReclaimMode::Incremental(goal), ReclaimMode::Full,
            ]);
        }
    }

    #[test]
    fn kernel_file_validation_transfer_and_readback_errors_never_evict() {
        for msg in [
            "read kernel missing.o: No such file",
            "authenticate bad.o: text signature mismatch",
            "stage kernel bad.o: TPC kernel code readback mismatch",
            "stage kernel bad.o: upload failed",
            "stage kernel bad.o: insufficient free shared HBM command pages",
            "stage kernel bad.o: shared HBM top pages occupied by active prepared DAGs (also failed to release)",
            "read kernel bad.o: insufficient shared HBM for kernel code window",
        ] {
            let mut pool = Pool::new(&[27]);
            let result: Result<Option<()>, _> = try_single_or_flush(
                &mut pool, |s| &s.guard, Pool::free,
                |s| { s.binds += 1; Err(msg.to_owned().into()) },
                |_, _| unreachable!("non-room failure must not evict"),
            );
            assert_eq!(result, Err(msg.into()));
            assert_eq!(pool.binds, 1);
            assert!(matches!(PrepareError::released(msg.to_owned()), PrepareError::Failed(_)));
        }
    }

    #[test]
    fn released_sequences_recognize_only_owner_space_or_code_reservations() {
        for room in [PacketError::CommandSpace, PacketError::CompactTableSpace] {
            for message in [
                format!("compile_cached_prefill_program dag[0/8]: {room}"),
                format!("WideMoe blk 5 T=1024 p=2/9: prepare mixed WideMoe sub-program 2: {room}"),
            ] {
                assert!(matches!(PrepareError::released(message.clone()), PrepareError::Full(_)));
                assert_eq!(
                    is_compact_table_refusal(&message),
                    room == PacketError::CompactTableSpace
                );
            }
            assert!(matches!(Admission::Conservative.refused(true, Box::new(room), "mtp"), PrepareError::Full(_)));
            assert!(matches!(Admission::Conservative.refused(false, Box::new(room), "mtp"), PrepareError::Failed(_)));
            let dirty = undone(
                format!("WideMoe blk 5 T=1024 p=2/9: {room}"),
                Err("table slot still busy".into()),
            );
            assert!(matches!(PrepareError::released(dirty.clone()), PrepareError::Failed(_)));
            assert!(!is_compact_table_refusal(&dirty));
        }
        let code_msg = format!("stage kernel idx.o: {}", CODE_WINDOW_REFUSALS[0]);
        assert!(matches!(PrepareError::released(code_msg.clone()), PrepareError::Full(_)));
        assert!(!is_compact_table_refusal(&code_msg));
    }

    #[test]
    fn compact_table_refusal_reclaims_only_table_holders_and_coalesces_fragmentation() {
        struct TablePool {
            guard: SramFlightGuard,
            free_pages: usize,
            holes: Vec<usize>,
            binds: usize,
        }
        impl TablePool {
            fn table_room(&self) -> (usize, usize) {
                let sum = self.holes.iter().sum();
                let max = self.holes.iter().copied().max().unwrap_or(0).min(512);
                (sum, max)
            }
            fn alloc(&mut self, need: usize) -> Result<usize, PrepareError> {
                self.binds += 1;
                if let Some(h) = self.holes.iter_mut().filter(|&&mut h| h >= need).min_by_key(|&&mut h| h) {
                    *h -= need;
                    Ok(need)
                } else {
                    Err(PrepareError::released(format!(
                        "WideMoe blk 5 T=1024 p=2/9: prepare mixed WideMoe sub-program 2: {}",
                        PacketError::CompactTableSpace
                    )))
                }
            }
        }

        // Plenty of command pages (21,947), but Compact table holes are fragmented ([200, 200] < 432).
        // Tier 0..1 have no one-off tails; Tier 2 (Optional) frees an inactive width (+180 -> [380, 200] < 432);
        // Tier 3..4 (Reading/ReadingAll) coalesces unpinned reading table holders -> [812] >= 432!
        let mut pool = TablePool {
            guard: SramFlightGuard::default(),
            free_pages: 21_947,
            holes: vec![200, 200],
            binds: 0,
        };
        let mut saw_page_reclaim = false;
        let mut table_tiers = Vec::new();
        let got = try_single_or_flush_with_tables(
            &mut pool,
            |s| &s.guard,
            |s| s.free_pages,
            TablePool::table_room,
            |s| s.alloc(432),
            |s, target| match target {
                ReclaimTarget::CommandPages(_) => {
                    saw_page_reclaim = true;
                    Ok(false)
                }
                ReclaimTarget::CompactTables { mode, .. } => {
                    table_tiers.push(mode);
                    match mode {
                        ReclaimMode::Optional => {
                            s.holes[0] += 180; // still 380 < 432
                        }
                        ReclaimMode::ReadingAll => {
                            let total: usize = s.holes.iter().sum::<usize>() + 232;
                            s.holes = vec![total]; // coalesced 812 >= 432
                        }
                        _ => {}
                    }
                    Ok(true)
                }
            },
        );
        assert_eq!(got, Ok(Some(432)));
        assert!(!saw_page_reclaim, "CompactTableSpace must never trigger command-page eviction");
        assert_eq!(pool.binds, 3);
        assert_eq!(
            table_tiers,
            vec![
                ReclaimMode::Tails(0),
                ReclaimMode::TailsAll,
                ReclaimMode::Optional,
                ReclaimMode::Reading(0),
                ReclaimMode::ReadingAll,
            ]
        );
    }

    #[test]
    fn kernel_window_refusal_never_reclaims_in_flight() {
        let mut pool = Pool::new(&[27]);
        let result: Result<Option<()>, _> = try_single_or_flush(
            &mut pool, |s| &s.guard, Pool::free,
            |s| {
                s.binds += 1;
                s.guard.begin_submit("other", &[]).unwrap();
                Err(format!("stage kernel idx.o: {}", CODE_WINDOW_REFUSALS[0]).into())
            },
            |_, _| unreachable!("reclaim with outstanding work"),
        );
        assert!(result.is_err());
        assert_eq!(pool.binds, 1);
        assert!(!pool.guard.is_idle());
    }

    #[test]
    fn a_fitting_single_window_never_touches_the_caches() {
        for free in [1, 3917, 4096, 5100] {
            let mut pool = Pool::new(&[free]);
            assert_eq!(pool.acquire(free, |_, _| unreachable!()), Ok(free));
            assert_eq!((pool.free(), pool.binds), (0, 1));
        }
    }

    #[test]
    fn fragmentation_above_the_watermark_forces_progress_without_releasing_pins_or_spares() {
        let mut pool = Pool::new(&[2100, 2100]);
        let mut cache = PreparedProgramCache::new(4);
        for k in 0..4 {
            cache.insert_miss(k, k, |_| unreachable!());
        }
        cache.pin(0);
        let pages = pool.acquire(2300, |s, goal| {
            assert_eq!(goal, 4201);
            cache.make_room_if_idle(
                &s.guard,
                &[1],
                &mut s.runs,
                |r| r.iter().sum::<usize>() >= goal,
                |r, k| {
                    assert_eq!(k, 2);
                    r[0] += 200;
                },
            )?;
            Ok(())
        });
        assert_eq!(pages, Ok(2300));
        assert_eq!((pool.binds, pool.free()), (2, 2100));
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.is_pinned(&0) && cache.contains(&1) && cache.contains(&3));
        assert!(target(usize::MAX).is_err());
    }

    #[test]
    fn no_progress_exhaustion_and_failed_release_are_terminal() {
        let mut pool = Pool::new(&[5]);
        let mut cache = PreparedProgramCache::new(2);
        cache.insert_miss(0, (), |_| unreachable!());
        cache.insert_miss(1, (), |_| unreachable!());
        cache.pin(0);
        assert!(pool
            .acquire(6, |s, goal| {
                assert_eq!(goal, MIN_FREE_CMD_PAGES_FOR_COMPILE);
                assert!(!cache.make_room_if_idle(
                    &s.guard,
                    &[1],
                    &mut s.runs,
                    |_| false,
                    |_, _| unreachable!()
                )?);
                Ok(())
            })
            .is_err());
        assert_eq!((pool.binds, cache.stats().evictions), (1, 0));
        let mut exhausted = Pool::new(&[1]);
        assert!(exhausted
            .acquire(5, |s, _| {
                s.runs[0] += 1;
                Ok(())
            })
            .is_err());
        assert_eq!(exhausted.binds, 2);
        let mut failed = Pool::new(&[0]);
        assert_eq!(
            failed.acquire(5, |s, _| {
                s.runs[0] = 10;
                Err("release failed".into())
            }),
            Err("release failed".into())
        );
        assert_eq!(failed.binds, 1);
    }

    #[test]
    fn only_a_bound_owner_refusal_can_reclaim() {
        for (bound, error) in [
            (false, Box::new(PacketError::CommandSpace) as Box<dyn Error>),
            (true, Box::new(PacketError::Length)),
            (true, Box::new(PacketError::CompactTableSpace)),
            (true, PacketError::CommandSpace.to_string().into()),
        ] {
            let mut pool = Pool::default();
            let mut failure = Some(Admission::Single.refused(bound, error, "prepare"));
            let result: Result<Option<()>, _> = try_single(
                &mut pool,
                |s| &s.guard,
                Pool::free,
                |_| Err(failure.take().unwrap()),
                |_, _| unreachable!(),
            );
            assert!(result.is_err());
            assert!(failure.is_none());
        }
    }

    #[test]
    fn no_speculative_bind_during_flight_or_after_split_discovery() {
        let mut pool = Pool::new(&[4000]);
        let ticket = pool.guard.begin_submit("live", &[]).unwrap();
        assert!(pool.acquire(1, |_, _| unreachable!()).is_err());
        assert_eq!(pool.binds, 0);
        pool.guard.mark_drained(ticket).unwrap();
        let fallback = try_single(
            &mut pool,
            |s| &s.guard,
            Pool::free,
            |s| {
                Admission::Single.check(false)?;
                s.prepare(1)
            },
            |_, _| unreachable!(),
        );
        assert_eq!(fallback, Ok(None));
        assert_eq!(pool.binds, 0);
        assert!(Admission::Conservative.check(false).is_ok());
        assert!(Admission::Single.check(true).is_ok());
    }

    #[test]
    fn recheck_idle_before_reclaim_and_rebind() {
        for flight_before_reclaim in [true, false] {
            let mut pool = Pool::default();
            let failed = try_single(
                &mut pool,
                |s| &s.guard,
                Pool::free,
                |s| {
                    if flight_before_reclaim {
                        let _ = s.guard.begin_submit("live", &[]).unwrap();
                    }
                    s.prepare(1)
                },
                |s, _| {
                    assert!(!flight_before_reclaim);
                    s.runs.push(1);
                    let _ = s.guard.begin_submit("live", &[]).unwrap();
                    Ok(())
                },
            );
            assert!(failed.is_err());
            assert_eq!(pool.binds, 1);
        }
    }

    #[test]
    fn repeated_long_prime_releases_each_transient_window_and_retains_the_writing_programs() {
        // The trace gives a joint cost for draft and writing, so exercise every split.
        for draft in 1..475 {
            let mut pool = Pool::new(&[3917]);
            for before in [3917, 3442] {
                for _ in 0..8191usize.div_ceil(64) {
                    for pages in [1, 7, 256] {
                        // stand-in transient sizes
                        let actual = pool.acquire(pages, |_, _| unreachable!()).unwrap();
                        pool.runs[0] += actual;
                    }
                }
                assert_eq!(pool.free(), before);
                if before == 3917 {
                    for pages in [draft, 475 - draft] {
                        pool.acquire(pages, |_, _| unreachable!()).unwrap();
                    }
                }
            }
            assert_eq!(pool.binds, 2 * 384 + 2);
        }
    }

    #[test]
    fn fragmented_1m_pool_above_watermark_escalates_to_full_flush_and_recovers() {
        // Reproduce the exact Flash-422B 1M failure shape (out-fp8-v2 stage 0: 4,821 free pages
        // scattered across small holes with 40 resident entries; out-bf16-v2 stage 2: 5,088 free
        // pages across small holes with 45 resident entries) while needing a contiguous 1,200-page
        // 1M `lower_indexer_sram_stream` window.
        let mut pool = Pool::new(&[400; 12]); // 4,800 total free pages, max contiguous hole = 400
        let mut cache = PreparedProgramCache::new(48);
        for k in 0..40usize {
            cache.insert_miss(k, 650usize, |_| unreachable!());
        }
        cache.pin(0); // pinned entry must survive even full flush

        let mut modes = Vec::new();
        let res = try_single_or_flush(
            &mut pool,
            |s| &s.guard,
            Pool::free,
            |s| s.prepare(1200),
            |s, mode| {
                modes.push(mode);
                match mode {
                    ReclaimMode::Incremental(goal) => {
                        assert_eq!(goal, 4801);
                        // Evicting one LRU entry adds another disconnected 300-page hole (still
                        // fragmented: total 5,100 > 4,096, max contiguous hole = 400 < 1,200).
                        cache.make_room_if_idle(
                            &s.guard,
                            &[1],
                            &mut s.runs,
                            |r| r.iter().sum::<usize>() >= goal,
                            |r, _| r.push(300),
                        )?;
                        Ok(true)
                    }
                    ReclaimMode::Full => {
                        let freed = cache.release_unpinned_if_idle(&s.guard, &[1], |_| {})?;
                        if freed > 0 {
                            // Releasing all unpinned, non-spared entries coalesces the shared pool.
                            let total = s.runs.iter().sum::<usize>() + freed * 650;
                            s.runs = vec![total];
                        }
                        Ok(freed > 0)
                    }
                    _ => Ok(false),
                }
            },
        );
        assert_eq!(res, Ok(Some(1200)));
        assert_eq!(modes, [
            ReclaimMode::Tails(4801), ReclaimMode::TailsAll, ReclaimMode::Optional,
            ReclaimMode::Reading(4801), ReclaimMode::ReadingAll, ReclaimMode::Cold,
            ReclaimMode::Incremental(4801), ReclaimMode::Full,
        ]);
        assert_eq!(pool.binds, 3);
        assert!(cache.is_pinned(&0), "pinned entry must survive full flush");
        assert!(cache.contains(&1), "spared entry must survive full flush");
        assert_eq!(cache.stats().entries, 2);
    }

    /// A split head without room frees idle programs and is prepared again, unless a part of it stayed on the card:
    /// then nothing is reclaimed, nothing is bound again, and both causes are told.
    #[test]
    fn a_failed_rollback_is_never_tried_again() {
        let full = PacketError::CommandSpace.to_string();
        for (undo, binds, told) in [
            (None, 2, Ok(Some(2))),
            (Some("chunk 0 busy"), 1, Err(format!("prepare head chunk 1: {full} (also failed, release what was prepared: chunk 0 busy)"))),
        ] {
            let (mut pool, mut reclaimed) = (Pool::new(&[100]), 0);
            let made = try_single_or_flush(
                &mut pool,
                |s| &s.guard,
                Pool::free,
                |s| {
                    s.binds += 1;
                    if s.binds > 1 {
                        return Ok(s.binds);
                    }
                    let refused = Admission::Single.refused(true, Box::new(PacketError::CommandSpace), "prepare head chunk 1");
                    Err(refused.rolled_back(undo.map_or(Ok(()), |e| Err(e.into()))))
                },
                |s, _| {
                    reclaimed += 1;
                    s.runs.push(100);
                    Ok(true)
                },
            );
            assert_eq!((made, pool.binds, reclaimed), (told, binds, binds - 1));
        }
        // The same of a refusal that went through a string.
        let e = undone(format!("WideMoe p=1/2: {full}"), Ok(()));
        assert!(matches!(PrepareError::released(e.clone()), PrepareError::Full(_)));
        for left in ["program 0 busy", &full] {
            let left = undone(e.clone(), Err(left.into()));
            assert!(matches!(PrepareError::released(left), PrepareError::Failed(_)));
        }
    }

    /// What a cache gave up and could not take is released once each, and no release that failed is lost.
    #[test]
    fn an_insert_tells_every_release_that_failed() {
        let run = |kept: Result<(), (u32, String)>, evicted: &[Option<&str>], give_back: Option<&str>| {
            let (gone, returned) = (Released::default(), Cell::new(0));
            evicted.iter().for_each(|e| gone.note(e.map_or(Ok(()), |e| Err(e.into()))));
            let ended = inserted("mtp_cache", kept, &gone, |v| {
                returned.set(returned.get() + v);
                give_back.map_or(Ok(()), |e| Err(e.into()))
            });
            (ended, returned.get())
        };
        assert_eq!(run(Ok(()), &[None, None], None), (Ok(()), 0));
        // An insert that worked is no less marked: a prewarm that goes on without room must not go on behind it.
        let (told, returned) = run(Ok(()), &[Some("a busy"), None, Some("b busy")], None);
        let told = told.unwrap_err();
        assert!(told.contains("a busy; then b busy") && left_something(&told) && returned == 0, "{told}");
        let full = || Err((7, "all pinned".to_owned()));
        assert_eq!(run(full(), &[], None), (Err("mtp_cache insert failed: all pinned".into()), 7));
        let (told, returned) = run(full(), &[Some("a busy")], Some("c busy"));
        let told = told.unwrap_err();
        assert!(told.starts_with("mtp_cache insert failed: all pinned") && left_something(&told), "{told}");
        assert!(told.contains("a busy") && told.contains("c busy") && returned == 7, "{told}");
    }

    /// A build is told with the return of what it borrowed from, and a failed return ends both.
    #[test]
    fn a_build_counts_only_with_the_return_of_its_donor() {
        let busy = || Err::<(), Box<dyn Error>>("donor busy".into());
        let kept = |_: u32| -> Result<(), Box<dyn Error>> { panic!("nothing to give back") };
        assert_eq!(settled(Ok(3), Ok(()), kept), Ok(3));
        let full = format!("dag[1/2]: {}", PacketError::CommandSpace);
        assert_eq!(settled(Err(full.clone()), Ok(()), kept), Err(full.clone()));
        let both = settled(Err(full), busy(), kept).unwrap_err();
        assert!(both.contains("donor busy") && matches!(PrepareError::released(both), PrepareError::Failed(_)));
        // A program that was built beside it goes back, once, and what fails there is told too.
        let mut back = Vec::new();
        let told = settled(Ok(3), busy(), |p| {
            back.push(p);
            Err("program 3 busy".into())
        });
        let told = told.unwrap_err();
        assert!(told.contains("donor busy; then program 3 busy") && left_something(&told) && back == [3], "{told}");
    }

    #[test]
    fn try_single_or_flush_skips_flush_on_fit_or_non_command_space_or_inflight_guard() {
        // 1. Fitting window at 8K/128K/256K: zero evictions, zero flush.
        let mut fit = Pool::new(&[1500]);
        let ok = try_single_or_flush(
            &mut fit,
            |s| &s.guard,
            Pool::free,
            |s| s.prepare(1200),
            |_, _| unreachable!("fitting window must not evict or flush"),
        );
        assert_eq!(ok, Ok(Some(1200)));
        assert_eq!(fit.binds, 1);

        // 2. Non-CommandSpace error never triggers reclaim or flush.
        let mut bad = Pool::new(&[100]);
        let err: Result<Option<usize>, _> = try_single_or_flush(
            &mut bad,
            |s| &s.guard,
            Pool::free,
            |_| Err(Admission::Single.refused(true, Box::new(PacketError::Length), "prepare")),
            |_, _| unreachable!("non-CommandSpace must not evict or flush"),
        );
        assert!(err.is_err());

        // 3. Full flush making no free-page progress fails closed without a 3rd bind.
        let mut stuck = Pool::new(&[200, 200]);
        let mut saw_full = false;
        let stuck_err = try_single_or_flush(
            &mut stuck,
            |s| &s.guard,
            Pool::free,
            |s| s.prepare(1200),
            |_, mode| {
                if mode == ReclaimMode::Full {
                    saw_full = true;
                    return Ok(false);
                }
                Ok(false)
            },
        );
        assert!(stuck_err.is_err());
        assert!(saw_full);
        assert_eq!(stuck.binds, 1);
    }
}

#[test]
fn kernel_reclaim_is_confined_to_the_owner_preflight_collision() {
    let collision = "shared HBM top pages occupied by active prepared DAGs";
    assert!(matches!(PrepareError::kernel("a", collision), PrepareError::Full(_)));
    for why in ["TPC kernel code readback mismatch", "insufficient shared HBM for kernel code window",
        "shared HBM top pages occupied by active prepared DAGs (cleanup failed)"] {
        assert!(matches!(PrepareError::kernel("a", why), PrepareError::Failed(_)));
    }
    assert!(matches!(PrepareError::from(collision), PrepareError::Failed(_)));
}

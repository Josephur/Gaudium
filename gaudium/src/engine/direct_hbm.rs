//! The HBM one Direct-SCAL session may plan, from the card itself.
//!
//! SCAL's Gaudi 2 configuration gives its `global_hbm` pool "all the HBM that is not used for
//! other pools" and fixes the other HBM pools (`hbm_shared`, `hbm_binary`). A session's data,
//! private storage and command memory all come from those pools, so the plan's limit is the HBM
//! the driver gives a user less the fixed pools. Planning and admission read the stated size,
//! so every process decides the same; the open reads the driver's free count and refuses, with
//! numbers, when something else still holds device memory.

use crate::media::probe;
use std::path::{Path, PathBuf};

/// HBM SCAL's fixed pools take before `global_hbm` gets the rest: `hbm_shared` (128 MiB) and
/// `hbm_binary` (32 MiB) in the Gaudi 2 configuration; the release override adds no HBM pool.
/// Measured on an HL-225 (evidence A): `global_hbm` totals the driver's free bytes less 160 MiB
/// and one 4 KiB page, and keeps 224 bytes of its own, so two pages more cover both.
pub(crate) const SCAL_POOLS: u64 = (160 << 20) + 2 * 4096;

/// The user HBM of the card that host tests and the mock engine plan for (an HL-225's stated size).
pub(crate) const TEST_CARD_BYTES: u64 = 102_273_908_736;

/// The most a session may plan on a card stating `card` user bytes.
// TODO(rusty-bends-overhaul): limit(card) + SCAL_POOLS == card when card >= SCAL_POOLS, else 0.
pub(crate) fn limit_of(card: u64) -> u64 {
    card.saturating_sub(SCAL_POOLS)
}

/// The size the mock engine plans for.
#[cfg_attr(test, allow(dead_code))]
static ASSUMED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

/// The sizes once read, by the control node of the card.
#[cfg_attr(test, allow(dead_code))]
static CARDS: Sizes = Sizes::new(Vec::new());
type Sizes = std::sync::Mutex<Vec<(PathBuf, u64)>>;

/// Plans for a card of `bytes` in this process, without asking the driver (the mock engine).
pub(crate) fn assume(bytes: u64) {
    let _ = ASSUMED.set(bytes);
}

/// The most a session may plan on this process's card ([`probe::control_node`]), or why it is not
/// known. A size once read is kept; a failed read (the device resetting, its node missing for a
/// moment) is not, so the next load reads again.
pub(crate) fn limit() -> Result<u64, String> {
    #[cfg(test)]
    {
        Ok(limit_of(TEST_CARD_BYTES))
    }
    #[cfg(not(test))]
    {
        if let Some(&bytes) = ASSUMED.get() {
            return Ok(limit_of(bytes));
        }
        let node = probe::control_node().map_err(|why| format!("{UNKNOWN}: {why}"))?.ok_or_else(|| format!("{UNKNOWN}: no card is on this machine, or it is resetting"))?;
        card_bytes(&CARDS, &node, || probe::probe_hw_media_at(&node).map(|p| p.dram_size_bytes)).map(limit_of)
    }
}

const UNKNOWN: &str = "the card's HBM size is unknown";

// TODO(rusty-bends-overhaul): only a nonzero size is ever kept, a kept size is never read again, and
// one card never gets the size of another.
fn card_bytes(kept: &Sizes, node: &Path, read: impl FnOnce() -> Option<u64>) -> Result<u64, String> {
    let mut kept = kept.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, bytes)) = kept.iter().find(|(n, _)| n == node) {
        return Ok(*bytes);
    }
    let bytes = read()
        .filter(|&b| b > 0)
        .ok_or_else(|| format!("{UNKNOWN}: the driver did not answer on {} (no card, or it is resetting)", node.display()))?;
    kept.push((node.to_path_buf(), bytes));
    Ok(bytes)
}

/// `session`, just opened, if it is on the card whose memory [`check_free`] asked for. The driver's
/// library opens the first card that is free, which on a machine with several need not be the one
/// `GAUDIUM_CARD_CONTROL` names. Every Direct session of an engine passes here before its first use.
// TODO(rusty-bends-overhaul): no engine runs on a card that is not the named one.
pub(crate) fn on_its_card<S>(session: S) -> Result<S, String> {
    probe::control_node().map_err(|why| format!("the driver opened another card than the one this load was checked for: {why}"))?;
    Ok(session)
}

/// `limit` as GiB, for refusals.
pub(crate) fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// Ends the reason of a plan that is refused because it is larger than the card's memory.
const NO_ROOM: &str = "(the load does not fit the card's memory)";

/// `why`, marked as a refusal for the size of a plan. Errors of a plan travel as text, through
/// wrappers and worker processes, so the mark is text too.
pub(crate) fn no_room(why: impl std::fmt::Display) -> String {
    format!("{why} {NO_ROOM}")
}

/// Whether a plan failed for its size ([`no_room`]). Any other failure is of the options or the
/// checkpoint, which a smaller load would not cure.
// TODO(rusty-bends-overhaul): true exactly for the errors that hold one made by `no_room`.
pub(crate) fn is_no_room(why: &str) -> bool {
    why.contains(NO_ROOM)
}

/// How long an open waits for the memory of an owner that has just closed, and how often it looks.
const WAIT: std::time::Duration = std::time::Duration::from_secs(10);
const LOOK: std::time::Duration = std::time::Duration::from_millis(50);

/// Refuses a session of `planned` bytes that this card cannot hold, or whose memory another
/// process still holds. Call before the open. The driver frees a context's memory when its last
/// reference goes, which can be after the owner's close returned, so a shortage is waited out
/// for up to [`WAIT`] (a stop request ends the wait).
pub(crate) fn check_free(planned: u64) -> Result<(), String> {
    CHECKS.note(room_for(planned))
}

/// What [`check_free`] answered in this process.
struct Checks {
    passed: std::sync::atomic::AtomicBool,
    refused: std::sync::atomic::AtomicBool,
}

static CHECKS: Checks = Checks::new();

impl Checks {
    const fn new() -> Self {
        use std::sync::atomic::AtomicBool;
        Self { passed: AtomicBool::new(false), refused: AtomicBool::new(false) }
    }

    fn note(&self, answer: Result<(), String>) -> Result<(), String> {
        let said = if answer.is_ok() { &self.passed } else { &self.refused };
        said.store(true, std::sync::atomic::Ordering::Release);
        answer
    }

    fn never_opened(&self) -> bool {
        use std::sync::atomic::Ordering::Acquire;
        self.refused.load(Acquire) && !self.passed.load(Acquire)
    }
}

/// Whether this process was refused the memory of its session before it opened the card, and never got
/// further. Each check comes right before an open, so behind one that passed the card may be open.
// TODO(rusty-bends-overhaul): a process that opened a card, or may have, never counts as refused here.
pub(crate) fn refused_before_open() -> bool {
    CHECKS.never_opened()
}

fn room_for(planned: u64) -> Result<(), String> {
    let node = probe::control_node()?;
    if let Ok(limit) = limit() {
        if planned > limit {
            return Err(format!(
                "this load plans {:.2} GiB, exceeds the card's {:.2} GiB budget",
                gib(planned),
                gib(limit)
            ));
        }
    }
    let (looks, free) = wait_free(
        planned,
        (WAIT.as_millis() / LOOK.as_millis()) as u32,
        || node.as_deref().and_then(probe::dram_usage_at).map(|u| u.free_bytes),
        crate::signals::term_requested,
        || std::thread::sleep(LOOK),
    )
    .map_err(|short| match crate::signals::term_requested() {
        true => super::direct_load::STOPPED.to_string(),
        false => short,
    })?;
    if let Some(free) = free {
        eprintln!(
            "[gaudium] HBM before the open: {:.2} GiB free for a {:.2} GiB plan (waited {} ms)",
            gib(free),
            gib(planned),
            u128::from(looks) * LOOK.as_millis()
        );
    }
    Ok(())
}

/// Reads the free count until it holds the plan, `looks` waits have passed or `stop` says so.
/// Returns the waits taken and the count that was enough (`None`: the driver gives no count).
// TODO(rusty-bends-overhaul): takes at most `looks` waits, and returns Ok only on a count that passes check_free_of.
fn wait_free(
    planned: u64,
    looks: u32,
    mut read: impl FnMut() -> Option<u64>,
    stop: impl Fn() -> bool,
    mut wait: impl FnMut(),
) -> Result<(u32, Option<u64>), String> {
    let mut waited = 0;
    loop {
        let free = read();
        let Err(short) = check_free_of(planned, free) else {
            return Ok((waited, free));
        };
        if stop() {
            return Err("stop requested while waiting for the card's memory".into());
        }
        if waited == looks {
            return Err(short);
        }
        wait();
        waited += 1;
    }
}

// TODO(rusty-bends-overhaul): with a driver count, Ok iff planned + SCAL_POOLS <= free.
fn check_free_of(planned: u64, free: Option<u64>) -> Result<(), String> {
    match free {
        Some(free) if planned.saturating_add(SCAL_POOLS) > free => Err(format!(
            "the card has {free} HBM bytes free ({:.2} GiB) and this load needs {planned} plus {SCAL_POOLS} for SCAL's pools: another process holds device memory",
            gib(free)
        )),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_limit_leaves_scal_its_fixed_pools() {
        assert_eq!(limit_of(TEST_CARD_BYTES) + SCAL_POOLS, TEST_CARD_BYTES);
        assert_eq!(limit_of(SCAL_POOLS - 1), 0);
        assert_eq!(limit(), Ok(limit_of(TEST_CARD_BYTES)));
    }

    #[test]
    fn a_failed_size_read_is_reported_and_read_again() {
        let kept = Sizes::new(Vec::new());
        let [a, b] = ["/dev/accel/accel_controlD0", "/dev/accel/accel_controlD5"].map(Path::new);
        for failed in [None, Some(0)] {
            let why = card_bytes(&kept, b, || failed).unwrap_err();
            assert!(why.contains("size is unknown") && why.contains("accel_controlD5"), "{why}");
            assert!(kept.lock().unwrap().is_empty());
        }
        assert_eq!(card_bytes(&kept, a, || Some(TEST_CARD_BYTES)), Ok(TEST_CARD_BYTES));
        assert_eq!(card_bytes(&kept, a, || panic!("a kept size is not read again")), Ok(TEST_CARD_BYTES));
        assert_eq!(card_bytes(&kept, b, || Some(1 << 30)), Ok(1 << 30), "each card has its own size");
    }

    #[test]
    fn an_open_waits_a_bounded_time_for_the_last_owners_memory() {
        let (card, plan) = (TEST_CARD_BYTES, 90u64 << 30);
        let run = |counts: &[Option<u64>], looks: u32, stop_after: u32| {
            let (reads, waits) = (std::cell::Cell::new(0usize), std::cell::Cell::new(0u32));
            let r = wait_free(
                plan,
                looks,
                || {
                    let i = reads.replace(reads.get() + 1);
                    counts[i.min(counts.len() - 1)]
                },
                || waits.get() >= stop_after,
                || waits.set(waits.get() + 1),
            );
            (r, waits.get())
        };
        // Free already, free after two looks, and a driver that gives no count.
        assert_eq!(run(&[Some(card)], 5, 99), (Ok((0, Some(card))), 0));
        assert_eq!(run(&[Some(0), Some(1 << 30), Some(card)], 5, 99), (Ok((2, Some(card))), 2));
        assert_eq!(run(&[None], 5, 99), (Ok((0, None)), 0));
        // Never free: refused with the numbers after exactly the allowed waits.
        let (r, waits) = run(&[Some(0)], 5, 99);
        assert!(r.unwrap_err().contains("another process") && waits == 5);
        // A stop request ends the wait, but does not refuse memory that is there.
        let (r, waits) = run(&[Some(0)], 5, 2);
        assert!(r.unwrap_err().contains("stop requested") && waits == 2);
        assert!(run(&[Some(card)], 5, 0).0.is_ok());
    }

    #[test]
    fn only_a_process_that_never_passed_the_check_was_refused_before_the_open() {
        let run = |answers: &[bool]| {
            let c = Checks::new();
            for &ok in answers {
                assert_eq!(c.note(if ok { Ok(()) } else { Err("short".into()) }).is_ok(), ok);
            }
            c.never_opened()
        };
        assert!(!run(&[]), "an open that nobody checked counts as one");
        assert!(run(&[false]) && run(&[false, false]));
        assert!(!run(&[true]) && !run(&[true, false]) && !run(&[false, true]));
    }

    #[test]
    fn the_open_refuses_a_plan_the_drivers_free_count_cannot_hold() {
        let card = TEST_CARD_BYTES;
        assert!(check_free_of(limit_of(card), Some(card)).is_ok());
        assert!(check_free_of(limit_of(card) + 1, Some(card)).is_err());
        assert!(check_free_of(1 << 30, Some(0)).unwrap_err().contains("another process"));
        assert!(check_free_of(u64::MAX, None).is_ok());
    }
}

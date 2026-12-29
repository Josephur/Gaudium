//! What a load needs, how it shares the host, and the leave every mapping draws from.

use super::HostMemory;

/// Host memory that stays free beside a table and saved prompts, for loading a model and for
/// everything else on the host.
pub const ROOM: u64 = 16 << 30;

/// How a load shares the `free` bytes of the host between a `table` it wants in memory and prompts
/// that may take up to `prompts`: whether the table goes to memory, and the most the prompts may
/// take beside it. The table comes first, and the prompts give way to it, unless their budget is
/// `named` by the user: that one stays whole.
// TODO(rusty-bends-overhaul): a table in memory, the prompts beside it and ROOM fit in `free`; the
// prompts never get more than `prompts`, and all of it without a table or with a named budget.
#[cfg_attr(feature = "rattle", track_caller)]
pub fn share(free: u64, table: u64, prompts: u64, named: bool) -> (bool, u64) {
    #[cfg(feature = "rattle")]
    return in_rattle::share(free, table, prompts, named);
    #[cfg(not(feature = "rattle"))]
    share_in_rust(free, table, prompts, named)
}

/// Rust control implementation of [`share`].
#[doc(hidden)]
pub fn share_in_rust(free: u64, table: u64, prompts: u64, named: bool) -> (bool, u64) {
    let kept = if named { prompts } else { 0 };
    let left = free.checked_sub(ROOM).and_then(|n| n.checked_sub(table)).and_then(|n| n.checked_sub(kept));
    match left {
        Some(n) if table > 0 => (true, if named { prompts } else { prompts.min(n) }),
        _ => (false, prompts),
    }
}

/// One step of a model load, for the host memory it takes. The steps of a load are listed in the order
/// they run in. Pages of a mapped file (a checkpoint, an entry of a cache) are not counted: the system
/// drops them when memory is short.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage {
    pub what: &'static str,
    /// Bytes that stay taken once the step is done.
    pub keeps: u64,
    /// Bytes it takes beside them only while it runs.
    pub scratch: u64,
}

/// The most host memory the steps `stages` hold at one moment, and the step that is.
// TODO(rusty-bends-overhaul): the peak is the largest, over the steps, of what all steps up to it keep
// plus its own scratch; it never falls when a step is added or grows.
#[cfg_attr(feature = "rattle", track_caller)]
pub fn peak(stages: &[Stage]) -> (u64, &'static str) {
    #[cfg(feature = "rattle")]
    return in_rattle::peak(stages);
    #[cfg(not(feature = "rattle"))]
    peak_in_rust(stages)
}

/// Rust control implementation of [`peak`] returning peak bytes and the first winning stage index.
#[doc(hidden)]
pub fn peak_index_in_rust(stages: &[Stage]) -> (u64, Option<usize>) {
    let mut kept = 0u64;
    let mut most = (0u64, None);
    for (i, s) in stages.iter().enumerate() {
        kept = kept.saturating_add(s.keeps);
        let now = kept.saturating_add(s.scratch);
        if now > most.0 {
            most = (now, Some(i));
        }
    }
    most
}

/// Rust control implementation of [`peak`].
#[doc(hidden)]
pub fn peak_in_rust(stages: &[Stage]) -> (u64, &'static str) {
    let (bytes, winner) = peak_index_in_rust(stages);
    (bytes, winner.and_then(|i| stages.get(i)).map_or("", |s| s.what))
}

#[cfg(feature = "rattle")]
pub use in_rattle::{peak_in_rattle, peak_index_in_rattle, share_in_rattle};

#[cfg(feature = "rattle")]
mod in_rattle {
    use super::{peak_index_in_rust, share_in_rust, Stage};
    use crate::both::{self, Part, Same};
    use gaudium_rattle::hostmem::admission::{self as rattle, StageBytes};

    /// Stack staging capacity for numeric `(keeps, scratch)` pairs so typical model loads cross
    /// the OpenRattle border in one call with zero heap allocations and no exposed string pointers.
    const STACK_STAGES: usize = 32;

    /// [`share`] via the OpenRattle library alone.
    #[doc(hidden)]
    pub fn share_in_rattle(free: u64, table: u64, prompts: u64, named: bool) -> (bool, u64) {
        rattle::share(free, table, prompts, named)
    }

    #[track_caller]
    pub(super) fn share(free: u64, table: u64, prompts: u64, named: bool) -> (bool, u64) {
        both::run(
            Part::SafetyCore,
            25,
            || Same(share_in_rust(free, table, prompts, named)),
            || Same(share_in_rattle(free, table, prompts, named)),
        )
        .0
    }

    /// [`peak`] index decision via the OpenRattle library alone, in one numeric crossing per list.
    #[doc(hidden)]
    pub fn peak_index_in_rattle(stages: &[Stage]) -> (u64, Option<usize>) {
        let ans = if stages.len() <= STACK_STAGES {
            let mut buf = [StageBytes { keeps: 0, scratch: 0 }; STACK_STAGES];
            for (dst, src) in buf.iter_mut().zip(stages) {
                *dst = StageBytes { keeps: src.keeps, scratch: src.scratch };
            }
            rattle::peak(&buf[..stages.len()])
        } else {
            let buf: Vec<StageBytes> = stages
                .iter()
                .map(|s| StageBytes { keeps: s.keeps, scratch: s.scratch })
                .collect();
            rattle::peak(&buf)
        };
        let winner = if ans.found {
            debug_assert!(ans.stage < stages.len());
            (ans.stage < stages.len()).then_some(ans.stage)
        } else {
            None
        };
        (ans.bytes, winner)
    }

    /// [`peak`] via the OpenRattle library alone.
    #[doc(hidden)]
    pub fn peak_in_rattle(stages: &[Stage]) -> (u64, &'static str) {
        let (bytes, winner) = peak_index_in_rattle(stages);
        (bytes, winner.and_then(|i| stages.get(i)).map_or("", |s| s.what))
    }

    #[track_caller]
    pub(super) fn peak(stages: &[Stage]) -> (u64, &'static str) {
        let (bytes, winner) = both::run(
            Part::SafetyCore,
            stages.len().saturating_mul(16),
            || Same(peak_index_in_rust(stages)),
            || Same(peak_index_in_rattle(stages)),
        )
        .0;
        (bytes, winner.and_then(|i| stages.get(i)).map_or("", |s| s.what))
    }
}

/// Refuses a load whose steps `stages` need more host memory than this process can take now, with the
/// numbers. Asked before the card is opened: a worker that runs out later is stopped by the kernel with
/// the card in its hands.
pub fn check_load(stages: &[Stage]) -> Result<(), String> {
    HostMemory::read().admit_load(stages)
}

/// Leave to take host memory now: so many bytes, asked for against what was available at that
/// moment. The one way this code maps or pins host memory of its own ([`AnonMap::new`] and the
/// pinned transfer ring draw from one); nothing but [`Admitted::ask`] makes one.
///
/// A leave is for memory that is written, or pinned, before the next one is asked for: what it
/// admitted is then part of the figures the next asking reads.
#[derive(Debug)]
pub struct Admitted {
    left: u64,
}

impl Admitted {
    /// Asks for `need` bytes with `available` bytes available at this moment ([`HostMemory`]
    /// read now, or the store's reading of it): the verified `hm_admit`. `None`: refused.
    pub fn ask(need: u64, available: u64) -> Option<Self> {
        crate::verified::hm_admit(need, available).then_some(Self { left: need })
    }

    /// Bytes not yet taken out of the leave.
    pub fn left(&self) -> u64 {
        self.left
    }

    /// Takes `bytes` out of the leave for one mapping or one pinned allocation (the verified
    /// `hm_covers`, `hm_left`). A leave that has less is an error and stays as it is.
    pub fn draw(&mut self, bytes: u64) -> Result<(), String> {
        if !crate::verified::hm_covers(self.left, bytes) {
            return Err(format!(
                "host memory: {bytes} bytes were not admitted ({} bytes of the leave are left)",
                self.left
            ));
        }
        self.left = crate::verified::hm_left(self.left, bytes);
        Ok(())
    }
}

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
pub fn share(free: u64, table: u64, prompts: u64, named: bool) -> (bool, u64) {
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
pub fn peak(stages: &[Stage]) -> (u64, &'static str) {
    let mut kept = 0u64;
    stages.iter().fold((0, ""), |most, s| {
        kept = kept.saturating_add(s.keeps);
        let now = kept.saturating_add(s.scratch);
        if now > most.0 { (now, s.what) } else { most }
    })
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

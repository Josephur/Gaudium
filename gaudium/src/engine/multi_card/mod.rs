//! Shared model-agnostic multi-card execution layer (1..=8 Gaudi 2 cards, all Direct families).
//!
//! Owns every component that does not depend on any specific model family's arithmetic:
//! - [`describe`]: family-agnostic model description (`ModelClusterDesc`), per-tensor sharding
//!   rules, explicit pre-open divisibility validation for `1..=8` cards, and layout selection
//!   (`Pipeline` vs strict bit-equal `TensorSplit`).
//! - [`nic_policy`]: single pre-open Rule 8 check refusing/disabling NIC-core and network-eDMA
//!   features on `world_size >= 2` while leaving `world_size == 1` unchanged.
//! - [`pci`]: canonical PCI card discovery, control-node resolution, and per-card media/DRAM probe.
//! - [`placement`]: exact minimax DP block placement over `N >= 1` cards with byte-level refusal.
//! - [`seat`]: the card a worker runs on, and one whole engine on each card of an alias.
//! - [`transport`]: point-to-point and collective exchange contract + measured dispatch table
//!   (`HostMemory` default/fallback, opt-in `RawDb` / `G2cfWtd` / `VendorNicFw`).
//! - [`lane_spread`]: what a card runs while its first command waits for the card before, and how
//!   far apart the drafted steps of different users enter a pipeline (opt-in).
//! - [`program_cache`]: bounded LRU prepared-program cache and power-of-2 context bucketing.
//! - [`rotation`]: prompt blocks read card after card by cards that each hold the whole model.
//! - `relay`: a prompt read that way, from what a family says its blocks leave.
//! - [`users`]: the users of one alias spread over cards that each hold the whole model.
//! - [`sram_guard`]: per-card on-die SRAM flight-overlap guard refusing overlapping launches while
//!   an earlier program using the same SRAM byte range is still executing.
//! - [`worker`]: isolated per-card subprocess coordinator, control-plane protocol, and guaranteed
//!   queue-drained teardown across all `N` cards.
//! - `ahead`: which waiting command a card prepares while its input is still on the way.
//! - [`live_bench`]: PCI-scoped worker spawning and multi-card transport benchmark (Linux x86_64).
//!
//! Invariant: zero model-family names, block arithmetic, or fixed card counts appear inside this
//! module. `N = 1` is the degenerate case of the exact same code with zero inter-card exchanges.

/// A request whose prompt the cards of its alias read together ([`rotation`]). All get it, and one goes on
/// with the reply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Together {
    /// The card that goes on.
    pub home: usize,
    /// Whether that is the one with this copy of the request.
    pub goes_on: bool,
    /// Of the request among those the cards read together.
    pub number: u64,
}

impl Together {
    /// As two words of a request to a worker.
    pub fn words(of: Option<Self>) -> [u64; 2] {
        of.map_or([0; 2], |t| [1 + (t.home as u64) * 2 + u64::from(t.goes_on), t.number])
    }

    // TODO(proof #1217): a worker gets the request its parent sent, or none.
    pub fn of_words([who, number]: [u64; 2]) -> Result<Option<Self>, String> {
        let Some(who) = who.checked_sub(1) else { return Ok(None) };
        let home = usize::try_from(who / 2).ok().filter(|&h| h < rotation::MAX_CARDS).ok_or("no such card")?;
        Ok(Some(Self { home, goes_on: who % 2 == 1, number }))
    }
}

/// The place of a load among the cards that each hold the whole model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seat {
    /// Which of the named cards it is on.
    pub at: usize,
    /// The file in host memory over which they hand each other what they read ([`rotation::Board`]).
    pub board: std::path::PathBuf,
    /// The tables in host memory the server keeps for all of them.
    pub host: std::sync::Arc<crate::engine::host_table::Share>,
}

mod ahead;
pub mod describe;
pub mod lane_spread;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod live_bench;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod worker_sockets;
pub mod nic_policy;
pub mod pci;
pub mod placement;
pub mod program_cache;
#[cfg(target_os = "linux")]
pub(in crate::engine) mod relay;
#[cfg(target_os = "linux")]
pub mod rotation;
#[cfg(target_os = "linux")]
pub mod seat;
pub mod sram_guard;
pub(crate) mod step_trace;
pub(crate) mod telemetry;
pub mod transport;
#[cfg(target_os = "linux")]
pub mod users;
pub mod worker;

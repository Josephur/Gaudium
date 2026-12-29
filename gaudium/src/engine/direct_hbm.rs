//! The HBM one Direct-SCAL session may plan, from the card itself.
//!
//! SCAL's Gaudi 2 configuration gives its `global_hbm` pool "all the HBM that is not used for
//! other pools" and fixes the other HBM pools (`hbm_shared`, `hbm_binary`). A session's data,
//! private storage and commands must fit their own pools. A plan using the whole shared pool may
//! budget against the combined capacity of both pools. For an open, the driver's free count tells
//! how much memory SCAL can partition into those pools; the SDK checks their actual free space.

use super::multi_card::pci::{self, CardDeviceInfo, PciAddr};
use super::EngineConfig;
use crate::media::probe;
use g2cf_exec::runtime::dag::{DagProfile, DagReservation};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The fixed binary pool and the allocator allowance, outside both session pools.
/// Measured on an HL-225: the global pool is one page smaller than the driver's free count less
/// both fixed pools, and keeps 224 bytes of its own. Two pages cover both deductions.
pub(crate) const SCAL_OVERHEAD: u64 = (32 << 20) + 2 * 4096;

/// The user HBM of the card that host tests and the mock engine plan for (an HL-225's stated size).
pub(crate) const TEST_CARD_BYTES: u64 = 102_273_908_736;

/// The combined global and shared budget on a card stating `card` user bytes.
// TODO(rusty-bends-overhaul): limit(card) + SCAL_OVERHEAD == card when card >= SCAL_OVERHEAD, else 0.
pub(crate) fn limit_of(card: u64) -> u64 {
    card.saturating_sub(SCAL_OVERHEAD)
}

/// Usable HBM on a card of this size, tightened by the load's cap when present.
pub(crate) fn limit_with_cap(card: u64, user_cap: Option<u64>) -> u64 {
    let usable = limit_of(card);
    user_cap.map_or(usable, |cap| usable.min(cap))
}

/// How a load or served alias selects its physical card(s) for capacity resolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Placement<'a> {
    /// Default process card (open card, `GAUDIUM_CARD_CONTROL`, `GAUDI_CARD_ACCEL_INDEX`,
    /// or the machine's only card).
    Default,
    /// Explicit or environment-selected PCI card list (one or more cards). When an entry spans
    /// several cards, its scalar per-card capacity is the minimum across all selected cards.
    Pci(&'a str),
}

/// The placement of `cfg`: explicit PCI list when `cfg.cards` is set, otherwise the default card.
pub(crate) fn placement_of(cfg: &EngineConfig) -> Placement<'_> {
    match cfg.cards.as_deref() {
        Some(list) => Placement::Pci(list),
        None => Placement::Default,
    }
}

/// Read-only card discovery and DRAM-size probing hooks for checked placement resolution.
/// Live callers use [`live_probes`]; host tests inject in-memory fixtures via [`with_test_probes`].
pub(crate) struct Probes<'a> {
    pub discover: &'a dyn Fn() -> Result<BTreeMap<PciAddr, CardDeviceInfo>, String>,
    pub default_control: &'a dyn Fn() -> Result<Option<PathBuf>, String>,
    pub dram_at: &'a dyn Fn(&Path) -> Option<u64>,
}

/// The size the mock engine plans for.
#[cfg_attr(test, allow(dead_code))]
static ASSUMED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();

/// Plans for a card of `bytes` in this process, without asking the driver (the mock engine).
pub(crate) fn assume(bytes: u64) {
    let _ = ASSUMED.set(bytes);
}

#[cfg(not(test))]
fn live_dram_at(node: &Path) -> Option<u64> {
    // Never cache card DRAM by dynamic `/dev/accel/accel_controlDN` path:
    // accel numbering can shift across driver reloads (`multi_card::pci`).
    probe::probe_hw_media_at(node).map(|p| p.dram_size_bytes)
}

#[cfg(not(test))]
fn live_probes() -> Probes<'static> {
    Probes {
        discover: &pci::discover_accel_cards,
        default_control: &probe::control_node,
        dram_at: &live_dram_at,
    }
}

/// In-memory host fixture for testing multi-card, unequal-memory, missing-device, and single-card
/// placement resolution without touching `/sys/class/accel` or opening any device node.
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct TestFixture {
    pub cards: BTreeMap<PciAddr, CardDeviceInfo>,
    pub default_control: Result<Option<PathBuf>, String>,
    pub dram_by_node: BTreeMap<PathBuf, u64>,
}

#[cfg(test)]
impl TestFixture {
    /// Builds a fixture with `(pci, accel_index, dram_bytes)` entries and `default_control`.
    /// A `dram_bytes` of `None` omits the node from `dram_by_node` (simulating a missing or
    /// unreadable control node).
    pub(crate) fn from_cards(
        entries: &[(&str, u32, Option<u64>)],
        default_control: Result<Option<PathBuf>, String>,
    ) -> Self {
        let mut cards = BTreeMap::new();
        let mut dram_by_node = BTreeMap::new();
        for &(raw_pci, accel_index, dram) in entries {
            let pci = PciAddr::parse(raw_pci).expect("valid fixture PCI");
            let control_node = PathBuf::from(format!("/dev/accel/accel_controlD{accel_index}"));
            let compute_node = PathBuf::from(format!("/dev/accel/accel{accel_index}"));
            if let Some(bytes) = dram {
                dram_by_node.insert(control_node.clone(), bytes);
            }
            cards.insert(
                pci.clone(),
                CardDeviceInfo {
                    pci,
                    accel_index,
                    module_id: Some(accel_index as u8),
                    compute_node,
                    control_node,
                },
            );
        }
        Self { cards, default_control, dram_by_node }
    }

    /// Overrides the reported `module_id` for `raw_pci` in this fixture (e.g. `None` to test
    /// `{module}` launcher substitution preflight).
    pub(crate) fn with_module_id(mut self, raw_pci: &str, module_id: Option<u8>) -> Self {
        let pci = PciAddr::parse(raw_pci).expect("valid fixture PCI");
        self.cards
            .get_mut(&pci)
            .expect("fixture PCI must exist")
            .module_id = module_id;
        self
    }

    fn run<R>(&self, f: impl FnOnce(&Probes<'_>) -> R) -> R {
        let discover = || Ok(self.cards.clone());
        let default_control = || self.default_control.clone();
        let dram_at = |node: &Path| self.dram_by_node.get(node).copied();
        let probes = Probes {
            discover: &discover,
            default_control: &default_control,
            dram_at: &dram_at,
        };
        f(&probes)
    }
}

#[cfg(test)]
thread_local! {
    static TEST_PROBES: std::cell::RefCell<Option<TestFixture>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f` on the current thread with `fixture` answering all card discovery and HBM probes
/// (including real server and Direct family consumers). Restores any previous fixture on unwind.
#[cfg(test)]
pub(crate) fn with_test_probes<R>(fixture: TestFixture, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<TestFixture>);
    impl Drop for Guard {
        fn drop(&mut self) {
            let prev = self.0.take();
            TEST_PROBES.with(|cell| *cell.borrow_mut() = prev);
        }
    }
    let prev = TEST_PROBES.with(|cell| cell.borrow_mut().replace(fixture));
    let _guard = Guard(prev);
    f()
}

/// Whether the current test thread has an explicit [`TestFixture`] installed via [`with_test_probes`].
pub(crate) fn has_test_probes() -> bool {
    #[cfg(test)]
    {
        TEST_PROBES.with(|cell| cell.borrow().is_some())
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// Snapshot of the current thread's [`TestFixture`] so scoped worker threads (e.g. `seat::on_each`)
/// can inherit host-test card fixtures without mutating global state.
#[cfg(test)]
pub(crate) fn snapshot_test_probes() -> Option<TestFixture> {
    TEST_PROBES.with(|cell| cell.borrow().clone())
}

/// Resolves every requested PCI address in `requested`, probing its stated user DRAM (bytes)
/// on its own control node and refusing any duplicate, missing, or unreadable card.
// TODO(rusty-bends-overhaul): output length equals requested length in exact requested order,
// every DRAM size is nonzero, and no missing or unreadable selected card is skipped.
pub(crate) fn resolve_pci_cards_dram_with(
    requested: &[PciAddr],
    probes: &Probes<'_>,
) -> Result<Vec<(CardDeviceInfo, u64)>, String> {
    let discovered = (probes.discover)()?;
    let resolved = pci::resolve_pci_cards_in(requested, &discovered)?;
    let mut out = Vec::with_capacity(resolved.len());
    for info in resolved {
        let dram = (probes.dram_at)(&info.control_node)
            .filter(|&b| b > 0)
            .ok_or_else(|| {
                format!(
                    "card {} (accel{}, {}): HBM size unknown (driver did not answer)",
                    info.pci,
                    info.accel_index,
                    info.control_node.display()
                )
            })?;
        out.push((info, dram));
    }
    Ok(out)
}

/// Resolves the stated user DRAM size (bytes, before subtracting [`SCAL_OVERHEAD`]) for `placement`.
///
/// - `Placement::Pci(list)`: parses and resolves every selected card, refusing any invalid,
///   duplicate, missing, or unreadable card, and returns the minimum DRAM across all selected cards.
/// - `Placement::Default`: resolves the single process control node. Returns `Ok(None)` only
///   when the host has no card and none was named; refuses an ambiguous multi-card host or a
///   control node whose driver does not answer.
// TODO(rusty-bends-overhaul): explicit PCI selection never reads the global control node,
// refuses any missing or unreadable card, and returns the minimum DRAM when spanning cards.
pub(crate) fn resolve_card_dram_with(
    placement: Placement<'_>,
    probes: &Probes<'_>,
) -> Result<Option<u64>, String> {
    match placement {
        Placement::Pci(list) => {
            let parsed = pci::parse_pci_list(list)?;
            let resolved = resolve_pci_cards_dram_with(&parsed, probes)?;
            let min_dram = resolved
                .into_iter()
                .map(|(_, dram)| dram)
                .min()
                .ok_or_else(|| "card PCI address list is empty".to_string())?;
            Ok(Some(min_dram))
        }
        Placement::Default => {
            let Some(node) = (probes.default_control)()? else {
                return Ok(None);
            };
            let dram = (probes.dram_at)(&node)
                .filter(|&b| b > 0)
                .ok_or_else(|| {
                    format!(
                        "{UNKNOWN}: the driver did not answer on {} (no card, or it is resetting)",
                        node.display()
                    )
                })?;
            Ok(Some(dram))
        }
    }
}

/// Optional usable Direct-SCAL HBM budget (bytes) for offline planning of `placement`, tightened
/// by `user_cap` when set. On a cardless host (`Placement::Default` with no control node), returns
/// `Ok(user_cap)` (`Ok(None)` when unconfigured) so offline planning stays possible; live worker
/// startup and required physical checks must use [`resolve_limit_with`] / [`verify_worker_card`].
// TODO(rusty-bends-overhaul): a user cap only tightens the resolved physical card limit
// (never raises it above `limit_of(dram)`) and never masks a missing or ambiguous card error.
pub(crate) fn resolve_limit_opt_with(
    placement: Placement<'_>,
    user_cap: Option<u64>,
    probes: &Probes<'_>,
) -> Result<Option<u64>, String> {
    match resolve_card_dram_with(placement, probes)? {
        Some(dram) => Ok(Some(limit_with_cap(dram, user_cap))),
        None => Ok(user_cap),
    }
}

/// Required usable Direct-SCAL HBM budget (bytes) for `placement`, tightened by `user_cap`.
/// Always requires a physical card reporting nonzero DRAM; `user_cap` can only tighten a real
/// card's budget and can never mask a missing card.
// TODO(rusty-bends-overhaul): returns Ok only when a physical card reported nonzero DRAM, and
// the returned budget never exceeds `limit_of(dram)` or `user_cap`.
pub(crate) fn resolve_limit_with(
    placement: Placement<'_>,
    user_cap: Option<u64>,
    probes: &Probes<'_>,
) -> Result<u64, String> {
    let dram = resolve_card_dram_with(placement, probes)?
        .ok_or(NO_CARD)?;
    Ok(limit_with_cap(dram, user_cap))
}

/// Resolves every requested PCI card and its stated DRAM size (bytes) on the active host
/// (or scoped [`TestFixture`] in tests).
pub(crate) fn resolve_pci_cards_dram(requested: &[PciAddr]) -> Result<Vec<(CardDeviceInfo, u64)>, String> {
    #[cfg(test)]
    if let Some(fixture) = TEST_PROBES.with(|cell| cell.borrow().clone()) {
        return fixture.run(|probes| resolve_pci_cards_dram_with(requested, probes));
    }
    #[cfg(not(test))]
    {
        resolve_pci_cards_dram_with(requested, &live_probes())
    }
    #[cfg(test)]
    {
        let discovered = pci::discover_accel_cards()?;
        let probes = Probes {
            discover: &|| Ok(discovered.clone()),
            default_control: &probe::control_node,
            dram_at: &|node| probe::probe_hw_media_at(node).map(|p| p.dram_size_bytes),
        };
        resolve_pci_cards_dram_with(requested, &probes)
    }
}

/// Resolves every PCI card in `list`, returning `(resolved_cards, min_dram)` in requested order.
/// Refuses invalid, duplicate, empty, missing, or unreadable cards. In host tests without
/// [`with_test_probes`], validates syntax/duplicates and returns `(Vec::new(), TEST_CARD_BYTES)`
/// without touching `/sys/class/accel`.
// TODO(rusty-bends-overhaul): every card in `list` is resolved with nonzero DRAM and returned
// in order, and `min_dram` is the minimum across all resolved cards.
pub(crate) fn pci_placement_for(list: &str) -> Result<(Vec<CardDeviceInfo>, u64), String> {
    let parsed = pci::parse_pci_list(list)?;
    #[cfg(test)]
    {
        if let Some(fixture) = TEST_PROBES.with(|cell| cell.borrow().clone()) {
            let resolved = fixture.run(|probes| resolve_pci_cards_dram_with(&parsed, probes))?;
            let min_dram = resolved
                .iter()
                .map(|(_, dram)| *dram)
                .min()
                .ok_or_else(|| "card PCI address list is empty".to_string())?;
            return Ok((resolved.into_iter().map(|(info, _)| info).collect(), min_dram));
        }
        return Ok((Vec::new(), TEST_CARD_BYTES));
    }
    #[cfg(not(test))]
    {
        if let Some(&bytes) = ASSUMED.get() {
            return Ok((Vec::new(), bytes));
        }
        let resolved = resolve_pci_cards_dram_with(&parsed, &live_probes())?;
        let min_dram = resolved
            .iter()
            .map(|(_, dram)| *dram)
            .min()
            .ok_or_else(|| "card PCI address list is empty".to_string())?;
        Ok((resolved.into_iter().map(|(info, _)| info).collect(), min_dram))
    }
}

/// Refuses PCI card selection (`--cards` / `GAUDIUM_CARDS`) on an in-process Direct load that
/// bypasses `GAUDIUM_CARD_LAUNCH` (`seat::program`). In-process loads open only this process's
/// default card (`probe::control_node`), so planning against `cfg.cards` would disagree with the
/// card actually opened.
// TODO(rusty-bends-overhaul): no in-process Direct load plans against `cfg.cards` while opening
// the process's default control node.
pub(crate) fn check_in_process_placement(cfg: &EngineConfig) -> Result<(), String> {
    if let Some(list) = cfg.cards.as_deref() {
        return Err(format!(
            "in-process Direct load cannot honor --cards / GAUDIUM_CARDS ({list}): \
             it opens only this process's default card; unset GAUDIUM_CARDS or use \
             the routed server with GAUDIUM_CARD_LAUNCH"
        ));
    }
    Ok(())
}

/// Refuses a multi-card PCI list (`cfg.cards` with more than one card) when no replica seat
/// (`cfg.card_at`) has been assigned. Single-worker paths open only one card; without a replica
/// orchestrator (`seat::on_each`), extra selected cards would be silently dropped while capacity
/// planning still sees the whole list.
// TODO(rusty-bends-overhaul): no single-worker launch with `card_at == None` silently drops
// extra cards from `cfg.cards`.
pub(crate) fn check_single_worker_placement(cfg: &EngineConfig) -> Result<(), String> {
    if cfg.card_at.is_some() {
        return Ok(());
    }
    let Some(list) = cfg.cards.as_deref() else {
        return Ok(());
    };
    let cards = pci::parse_pci_list(list)?;
    if cards.len() > 1 {
        return Err(format!(
            "single-worker Direct load cannot honor {} cards in --cards / GAUDIUM_CARDS ({list}) \
             without a replica seat: pass one card, or use the routed server (`--serve`) to run \
             replicas across every selected card",
            cards.len()
        ));
    }
    Ok(())
}

/// Stated user DRAM size (bytes, before [`SCAL_OVERHEAD`]) for `placement` on the active host
/// (or scoped [`TestFixture`] in tests).
pub(crate) fn card_dram_for(placement: Placement<'_>) -> Result<Option<u64>, String> {
    #[cfg(test)]
    {
        if let Some(fixture) = TEST_PROBES.with(|cell| cell.borrow().clone()) {
            return fixture.run(|probes| resolve_card_dram_with(placement, probes));
        }
        if let Placement::Pci(list) = placement {
            let _ = pci::parse_pci_list(list)?;
        }
        Ok(Some(TEST_CARD_BYTES))
    }
    #[cfg(not(test))]
    {
        if let Some(&bytes) = ASSUMED.get() {
            if let Placement::Pci(list) = placement {
                let _ = pci::parse_pci_list(list)?;
            }
            return Ok(Some(bytes));
        }
        resolve_card_dram_with(placement, &live_probes())
    }
}

/// Optional usable Direct-SCAL HBM budget (bytes) for `cfg`, resolving its own PCI placement
/// (or the default card when none is named), taking the minimum when spanning cards, and
/// tightening by `cfg.hbm_limit_bytes`.
pub(crate) fn limit_opt_for(cfg: &EngineConfig) -> Result<Option<u64>, String> {
    let placement = placement_of(cfg);
    #[cfg(test)]
    {
        if let Some(fixture) = TEST_PROBES.with(|cell| cell.borrow().clone()) {
            return fixture.run(|probes| resolve_limit_opt_with(placement, cfg.hbm_limit_bytes, probes));
        }
        if let Placement::Pci(list) = placement {
            let _ = pci::parse_pci_list(list)?;
        }
        Ok(Some(limit_with_cap(TEST_CARD_BYTES, cfg.hbm_limit_bytes)))
    }
    #[cfg(not(test))]
    {
        if let Some(&bytes) = ASSUMED.get() {
            if let Placement::Pci(list) = placement {
                let _ = pci::parse_pci_list(list)?;
            }
            return Ok(Some(limit_with_cap(bytes, cfg.hbm_limit_bytes)));
        }
        resolve_limit_opt_with(placement, cfg.hbm_limit_bytes, &live_probes())
    }
}

/// [`limit_opt_for`] for a check that opens no card and starts nothing: a card that does not tell its size
/// refuses nothing here, because the load and the calibration ahead of it ask [`limit_for`] themselves.
pub(crate) fn limit_if_told(cfg: &EngineConfig) -> Option<u64> {
    limit_opt_for(cfg).unwrap_or(cfg.hbm_limit_bytes)
}

/// Required usable Direct-SCAL HBM budget (bytes) for `placement`, tightened by `user_cap`.
pub(crate) fn limit_for_placement(
    placement: Placement<'_>,
    user_cap: Option<u64>,
) -> Result<u64, String> {
    #[cfg(test)]
    {
        if let Some(fixture) = TEST_PROBES.with(|cell| cell.borrow().clone()) {
            return fixture.run(|probes| resolve_limit_with(placement, user_cap, probes));
        }
        if let Placement::Pci(list) = placement {
            let _ = pci::parse_pci_list(list)?;
        }
        Ok(limit_with_cap(TEST_CARD_BYTES, user_cap))
    }
    #[cfg(not(test))]
    {
        if let Some(&bytes) = ASSUMED.get() {
            if let Placement::Pci(list) = placement {
                let _ = pci::parse_pci_list(list)?;
            }
            return Ok(limit_with_cap(bytes, user_cap));
        }
        resolve_limit_with(placement, user_cap, &live_probes())
    }
}

/// Required usable Direct-SCAL HBM budget (bytes) for `cfg`, resolving its own PCI placement
/// (or the default card when none is named), taking the minimum when spanning cards, and
/// tightening by `cfg.hbm_limit_bytes`.
pub(crate) fn limit_for(cfg: &EngineConfig) -> Result<u64, String> {
    limit_for_placement(placement_of(cfg), cfg.hbm_limit_bytes)
}

/// Verifies during live worker startup (before engine load or device acquisition) that this
/// worker sees a physical card reporting nonzero HBM, and tightens any inherited parent
/// `hbm_limit_bytes` cap against that physical card's budget. Never lets an inherited cap mask a
/// missing, unreadable, or ambiguous card after open-frame decoding clears `cfg.cards`.
// TODO(rusty-bends-overhaul): live worker startup fails closed before device open if no physical
// card is visible, and any retained cap is <= `limit_of(physical_dram)`.
pub(crate) fn verify_worker_card(cfg: &mut EngineConfig) -> Result<u64, String> {
    let limit = limit_for(cfg)?;
    if cfg.hbm_limit_bytes.is_some() {
        cfg.hbm_limit_bytes = Some(limit);
    }
    Ok(limit)
}

/// The most a session may plan on this process's card ([`probe::control_node`]), or why it is not
/// known. Reads fresh from the driver on every call so driver reloads never reuse a stale size.
pub(crate) fn limit() -> Result<u64, String> {
    limit_for_placement(Placement::Default, None)
}

const UNKNOWN: &str = "the card's HBM size is unknown";
pub(crate) const NO_CARD: &str = "the card's HBM size is unknown: no card is on this machine, or it is resetting";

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

/// Why a start does not take a model: it needs more of the card than a load may use, or anything else.
#[derive(Debug, Clone)]
pub(crate) enum Refusal {
    Room(String),
    Other(String),
}

impl Refusal {
    pub(crate) fn text(self) -> String {
        match self {
            Self::Room(why) | Self::Other(why) => why,
        }
    }
}

/// Refuses `what`, whose finished plan has `bytes`, where a load may plan only `usable` bytes. The kept
/// prompt positions gave way when the plan was made (`direct_prefix::fit_kept`).
// TODO(rusty-bends-overhaul): a plan passes here exactly when [`check_free`] lets the load plan it.
pub(crate) fn check_plan(what: &str, bytes: u64, usable: Option<u64>) -> Result<(), String> {
    let Some(usable) = usable.filter(|&n| n < bytes) else { return Ok(()) };
    Err(format!(
        "{what} needs {:.2} GiB of card memory with these settings, {:.0} MiB more than the {:.2} GiB a load may use. No kept prompt positions are counted in that, so a smaller --prefix-cache does not help. Choose a smaller context, or leave out its images or its drafter.",
        gib(bytes), ((bytes - usable) as f64 / (1u64 << 20) as f64).ceil(), gib(usable)
    ))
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

/// With the configured shared pool set aside, this many driver bytes must be free for an open.
// TODO(rusty-bends-overhaul): global demand fits exactly when the driver's free count pays for it
// beside the full shared pool, binary pool and allocator allowance.
pub(crate) fn required_free(reservation: &DagReservation, profile: DagProfile) -> u64 {
    reservation.need.global_hbm + profile.limits().hbm_shared + SCAL_OVERHEAD
}

/// Refuses an open whose pools the card cannot hold. The driver can release a context's memory
/// after close returns. Wait up to [`WAIT`] for that release, or until a stop request.
pub(crate) fn check_free(reservation: &DagReservation, profile: DagProfile) -> Result<(), String> {
    if reservation.need.hbm_shared > profile.limits().hbm_shared {
        return CHECKS.note(Err("Direct session needs more than the configured shared HBM pool".into()));
    }
    CHECKS.note(room_for(
        super::shared::session_size::bytes(reservation),
        required_free(reservation, profile),
    ))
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

fn room_for(planned: u64, required: u64) -> Result<(), String> {
    let node = probe::control_node()?;
    if let Ok(Some(card)) = card_dram_for(Placement::Default) {
        if required > card {
            return Err(format!(
                "this load needs {:.2} GiB with the configured SCAL pools, exceeds the card's {:.2} GiB",
                gib(required),
                gib(card)
            ));
        }
    }
    let (looks, free) = wait_free(
        required,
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
    required: u64,
    looks: u32,
    mut read: impl FnMut() -> Option<u64>,
    stop: impl Fn() -> bool,
    mut wait: impl FnMut(),
) -> Result<(u32, Option<u64>), String> {
    let mut waited = 0;
    loop {
        let free = read();
        let Err(short) = check_free_of(required, free) else {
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

// TODO(rusty-bends-overhaul): with a driver count, Ok iff required <= free.
fn check_free_of(required: u64, free: Option<u64>) -> Result<(), String> {
    match free {
        Some(free) if required > free => Err(format!(
            "the card has {free} HBM bytes free ({:.2} GiB) and this load needs {required} with the configured SCAL pools: another process holds device memory",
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
        assert_eq!(limit_of(TEST_CARD_BYTES) + SCAL_OVERHEAD, TEST_CARD_BYTES);
        assert_eq!(limit_of(SCAL_OVERHEAD - 1), 0);
        assert_eq!(limit(), Ok(limit_of(TEST_CARD_BYTES)));
    }

    #[test]
    fn a_failed_size_read_is_reported_and_read_again() {
        let node = PathBuf::from("/dev/accel/accel_controlD5");
        let answer = std::cell::Cell::new(None::<u64>);
        let discover = || Ok(BTreeMap::new());
        let default_control = || Ok(Some(node.clone()));
        let dram_at = |_: &Path| answer.get();
        let probes = Probes {
            discover: &discover,
            default_control: &default_control,
            dram_at: &dram_at,
        };
        for failed in [None, Some(0)] {
            answer.set(failed);
            let why = resolve_card_dram_with(Placement::Default, &probes).unwrap_err();
            assert!(why.contains("size is unknown") && why.contains("accel_controlD5"), "{why}");
        }
        answer.set(Some(TEST_CARD_BYTES));
        assert_eq!(resolve_card_dram_with(Placement::Default, &probes), Ok(Some(TEST_CARD_BYTES)));
        // Dynamic control node size changes after a driver reorder are observed immediately.
        answer.set(Some(48u64 << 30));
        assert_eq!(resolve_card_dram_with(Placement::Default, &probes), Ok(Some(48u64 << 30)));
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
        assert!(check_free_of(card, Some(card)).is_ok());
        assert!(check_free_of(card + 1, Some(card)).is_err());
        assert!(check_free_of(1 << 30, Some(0)).unwrap_err().contains("another process"));
        assert!(check_free_of(u64::MAX, None).is_ok());
    }

    #[test]
    fn shared_hbm_is_set_aside_once_even_when_only_part_of_it_is_used() {
        use crate::engine::shared::session_size::{bytes, profile, reserved};
        use g2cf_exec::runtime::dag::DagConfig;

        for (routed, wide) in [(false, false), (false, true), (true, false), (true, true)] {
            let profile = profile(routed, wide);
            let limits = profile.limits();
            let config = DagConfig { hbm_bytes: 80 << 30, shared_bytes: limits.commands };
            let full = reserved(config, profile).unwrap();
            let partial = reserved(DagConfig { shared_bytes: 32 << 20, ..config }, profile).unwrap();
            let required = required_free(&full, profile);

            assert_eq!(required, bytes(&full) + SCAL_OVERHEAD);
            assert_eq!(required, required_free(&partial, profile));
            assert!(required > bytes(&partial) + SCAL_OVERHEAD);
            assert!(check_free_of(required, Some(required)).is_ok());
            assert!(check_free_of(required, Some(required - 1)).is_err());
        }
    }

    #[test]
    fn placement_resolution_covers_single_card_multi_card_unequal_missing_and_caps() {
        const G: u64 = 1 << 30;
        let card96 = TEST_CARD_BYTES;
        let card48 = 48 * G;
        let ambiguous = "this machine has 8 cards: name the control node in GAUDIUM_CARD_CONTROL";

        // 1. Existing single-card route with no explicit --cards.
        let single = TestFixture::from_cards(
            &[("01:00.0", 0, Some(card96))],
            Ok(Some(PathBuf::from("/dev/accel/accel_controlD0"))),
        );
        with_test_probes(single, || {
            let mut cfg = EngineConfig::new("m".into(), "k".into());
            cfg.cards = None;
            assert_eq!(card_dram_for(Placement::Default), Ok(Some(card96)));
            assert_eq!(limit_for(&cfg), Ok(limit_of(card96)));
            assert_eq!(limit_opt_for(&cfg), Ok(Some(limit_of(card96))));
            // Tighter user cap clamps usable HBM; looser cap never exceeds the physical card.
            cfg.hbm_limit_bytes = Some(40 * G);
            assert_eq!(limit_for(&cfg), Ok(40 * G));
            cfg.hbm_limit_bytes = Some(128 * G);
            assert_eq!(limit_for(&cfg), Ok(limit_of(card96)));
        });

        // 2. Cardless host: default optional capacity retains offline planning behavior
        //    (`Ok(None)` or explicit offline cap), while required physical limits (`limit_for`,
        //    `verify_worker_card`) always fail closed even when a cap is set.
        let cardless = TestFixture::from_cards(&[], Ok(None));
        with_test_probes(cardless, || {
            let mut cfg = EngineConfig::new("m".into(), "k".into());
            cfg.cards = None;
            assert_eq!(card_dram_for(Placement::Default), Ok(None));
            assert_eq!(limit_opt_for(&cfg), Ok(None));
            assert!(limit_for(&cfg).unwrap_err().contains("no card is on this machine"));
            assert!(verify_worker_card(&mut cfg).unwrap_err().contains("no card is on this machine"));
            cfg.hbm_limit_bytes = Some(40 * G);
            assert_eq!(limit_opt_for(&cfg), Ok(Some(40 * G)));
            assert!(
                limit_for(&cfg).unwrap_err().contains("no card is on this machine"),
                "required limit must fail closed on cardless host even with inherited cap"
            );
            assert!(
                verify_worker_card(&mut cfg).unwrap_err().contains("no card is on this machine"),
                "worker startup check must fail closed on cardless host even with inherited cap"
            );
        });

        // 2b. Worker startup check tightens a looser parent cap to the worker's physical card.
        let small_worker = TestFixture::from_cards(
            &[("02:00.0", 0, Some(card48))],
            Ok(Some(PathBuf::from("/dev/accel/accel_controlD0"))),
        );
        with_test_probes(small_worker, || {
            let mut cfg = EngineConfig::new("m".into(), "k".into());
            cfg.cards = None;
            cfg.hbm_limit_bytes = Some(80 * G);
            assert_eq!(verify_worker_card(&mut cfg), Ok(limit_of(card48)));
            assert_eq!(cfg.hbm_limit_bytes, Some(limit_of(card48)));
        });

        // 3. Multi-card host without GAUDIUM_CARD_CONTROL:
        //    - Default fails closed (even with a user cap).
        //    - Disjoint explicit PCI cards resolve independently without touching default control.
        //    - Spanning unequal cards takes the minimum regardless of order.
        //    - Missing PCI device, unreadable control node, duplicates, and empty list are refused.
        let multi = TestFixture::from_cards(
            &[
                ("01:00.0", 0, Some(card96)),
                ("02:00.0", 1, Some(card48)),
                ("03:00.0", 2, None), // control node missing/unreadable
            ],
            Err(ambiguous.into()),
        );
        with_test_probes(multi, || {
            let mut default_cfg = EngineConfig::new("m".into(), "k".into());
            default_cfg.cards = None;
            default_cfg.hbm_limit_bytes = Some(40 * G);
            assert!(limit_for(&default_cfg).unwrap_err().contains(ambiguous));
            assert!(limit_opt_for(&default_cfg).unwrap_err().contains(ambiguous));

            let mut a = EngineConfig::new("m".into(), "k".into());
            a.cards = Some("01:00.0".into());
            assert_eq!(limit_for(&a), Ok(limit_of(card96)));

            let mut b = EngineConfig::new("m".into(), "k".into());
            b.cards = Some("02:00.0".into());
            assert_eq!(limit_for(&b), Ok(limit_of(card48)));

            // Unequal memory spanning cards: minimum in either order, plus user cap clamping.
            for list in ["01:00.0,02:00.0", "02:00.0,01:00.0"] {
                let mut span = EngineConfig::new("m".into(), "k".into());
                span.cards = Some(list.into());
                assert_eq!(card_dram_for(Placement::Pci(list)), Ok(Some(card48)));
                assert_eq!(limit_for(&span), Ok(limit_of(card48)));
                span.hbm_limit_bytes = Some(32 * G);
                assert_eq!(limit_for(&span), Ok(32 * G));
                span.hbm_limit_bytes = Some(80 * G);
                assert_eq!(limit_for(&span), Ok(limit_of(card48)));
            }

            // Missing PCI card (even with user cap set) must be refused.
            let p_miss = PciAddr::parse("09:00.0").unwrap().canonical();
            let p_dead = PciAddr::parse("03:00.0").unwrap().canonical();
            let mut missing = EngineConfig::new("m".into(), "k".into());
            missing.cards = Some("01:00.0,09:00.0".into());
            missing.hbm_limit_bytes = Some(32 * G);
            let err = limit_for(&missing).unwrap_err();
            assert!(err.contains(&p_miss) && err.contains("not found"), "{err}");

            // Unreadable control node on an otherwise discovered PCI card must be refused.
            let mut dead = EngineConfig::new("m".into(), "k".into());
            dead.cards = Some("03:00.0".into());
            let err = limit_for(&dead).unwrap_err();
            assert!(err.contains(&p_dead) && err.contains("HBM size unknown"), "{err}");

            // Duplicate and empty PCI lists are refused.
            let mut dup = EngineConfig::new("m".into(), "k".into());
            dup.cards = Some("01:00.0,01:00.0".into());
            assert!(limit_for(&dup).unwrap_err().contains("duplicate"));
            let mut empty = EngineConfig::new("m".into(), "k".into());
            empty.cards = Some("   ".into());
            assert!(limit_for(&empty).unwrap_err().contains("empty"));
        });

        // 4. Missing default control node (e.g. GAUDIUM_CARD_CONTROL pointing to absent node).
        let missing_ctrl = TestFixture::from_cards(
            &[("01:00.0", 0, Some(card96))],
            Ok(Some(PathBuf::from("/dev/accel/accel_controlD99"))),
        );
        with_test_probes(missing_ctrl, || {
            let err = card_dram_for(Placement::Default).unwrap_err();
            assert!(err.contains("accel_controlD99") && err.contains("did not answer"), "{err}");
            // Explicit PCI card still succeeds independently of the broken default control.
            assert_eq!(card_dram_for(Placement::Pci("01:00.0")), Ok(Some(card96)));
        });
    }

    #[test]
    fn pci_and_default_resolution_do_not_cache_by_dynamic_control_node_across_swaps() {
        const G: u64 = 1 << 30;
        let card96 = TEST_CARD_BYTES;
        let card48 = 48 * G;
        let ctrl0 = PathBuf::from("/dev/accel/accel_controlD0");
        let state = std::cell::RefCell::new(TestFixture::from_cards(
            &[("01:00.0", 0, Some(card96)), ("02:00.0", 1, Some(card48))],
            Ok(Some(ctrl0.clone())),
        ));
        let dram_reads = std::cell::Cell::new(0usize);
        let discover = || Ok(state.borrow().cards.clone());
        let default_control = || state.borrow().default_control.clone();
        let dram_at = |node: &Path| {
            dram_reads.set(dram_reads.get() + 1);
            state.borrow().dram_by_node.get(node).copied()
        };
        let probes = Probes {
            discover: &discover,
            default_control: &default_control,
            dram_at: &dram_at,
        };

        assert_eq!(resolve_card_dram_with(Placement::Default, &probes), Ok(Some(card96)));
        assert_eq!(resolve_card_dram_with(Placement::Pci("01:00.0"), &probes), Ok(Some(card96)));
        assert_eq!(resolve_card_dram_with(Placement::Pci("02:00.0"), &probes), Ok(Some(card48)));
        assert_eq!(dram_reads.get(), 3);

        // Simulate a driver reload swapping accel0 (now 48 GiB) and accel1 (now 96 GiB).
        *state.borrow_mut() = TestFixture::from_cards(
            &[("01:00.0", 1, Some(card96)), ("02:00.0", 0, Some(card48))],
            Ok(Some(ctrl0)),
        );
        assert_eq!(resolve_card_dram_with(Placement::Default, &probes), Ok(Some(card48)));
        assert_eq!(resolve_card_dram_with(Placement::Pci("01:00.0"), &probes), Ok(Some(card96)));
        assert_eq!(resolve_card_dram_with(Placement::Pci("02:00.0"), &probes), Ok(Some(card48)));
        assert_eq!(dram_reads.get(), 6, "default and PCI lookups must re-read fresh DRAM after node swap");
    }

    /// A check that opens no card refuses nothing for a card that does not tell its size; the load does.
    #[test]
    fn a_check_without_a_card_leaves_an_untold_size_to_the_load() {
        const G: u64 = 1 << 30;
        let cards = || [("01:00.0", 0, Some(48 * G)), ("02:00.0", 1, None)];
        let load = |cards: Option<&str>, cap: Option<u64>| EngineConfig {
            cards: cards.map(str::to_owned),
            hbm_limit_bytes: cap,
            ..EngineConfig::new("m".into(), "k".into())
        };
        with_test_probes(TestFixture::from_cards(&cards(), Err("this machine has 8 cards".into())), || {
            assert_eq!(limit_if_told(&load(Some("01:00.0"), None)), Some(limit_of(48 * G)));
            assert_eq!(limit_if_told(&load(Some("01:00.0"), Some(40 * G))), Some(40 * G));
            for untold in [None, Some("02:00.0"), Some("09:00.0")] {
                assert_eq!(limit_if_told(&load(untold, None)), None, "{untold:?}");
                assert_eq!(limit_if_told(&load(untold, Some(40 * G))), Some(40 * G), "{untold:?}");
                assert!(limit_for(&load(untold, Some(40 * G))).is_err(), "{untold:?}");
            }
        });
        with_test_probes(TestFixture::from_cards(&[], Ok(None)), || {
            assert_eq!(limit_if_told(&load(None, None)), None);
            assert!(limit_for(&load(None, None)).unwrap_err().contains("no card is on this machine"));
        });
    }
}

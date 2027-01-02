//! Grant and progress for the process executing a Direct batch. A proxy
//! cannot observe which prompt rows have actually finished on the device.

use super::direct_close::{keep_closed, Repeats, Teardown};
use super::shared::{lease::{card_untouched, Exclusive, Lease}, session_size};
use super::{fp8_graph::WeightPrecision, mem_report::MemReport, EngineConfig, LaneView};
use crate::{live_report::LiveReporter, signals::LoadStop};
use g2cf_exec::runtime::dag::DagConfig;
use std::path::{Path, PathBuf};
use std::time::Duration;
use std::os::{fd::AsRawFd, unix::net::UnixStream};
use gaudium_base::process::{Child, Command};
use std::io;

pub(super) mod command;

/// The byte primitives a Direct worker's socket has in common across families.
pub(super) trait OwnerLink {
    fn put_flag(&mut self, on: bool) -> io::Result<()>;
    fn put_path(&mut self, p: &Path) -> io::Result<()>;
    fn get_flag(&mut self) -> io::Result<bool>;
    fn get_path(&mut self) -> io::Result<PathBuf>;
}

/// The part of a worker's open frame that decides which weights and K/V format it loads: the precision
/// and the caches the parent planned HBM for, the FP8 table and caches it uses, and the recipe cache.
/// `kv`: the K/V format of the load ([`super::kv_word`]). The worker starts with a cleared environment, so a file the parent's environment names crosses as
/// a setting.
// TODO(proof #1217): the worker loads exactly the weight and K/V formats its parent planned.
pub(super) fn send_weight_files(
    w: &mut impl OwnerLink,
    cfg: &EngineConfig,
    format: WeightPrecision,
    kv: u8,
) -> io::Result<()> {
    let flags = match format {
        WeightPrecision::Auto | WeightPrecision::Bf16 => [false, false, false],
        WeightPrecision::Fp8 => [true, false, false],
        WeightPrecision::HybridMoeFp8 => [false, true, false],
        WeightPrecision::Lbf16 => [true, true, false],
        WeightPrecision::Fp8All => [true, false, true],
    };
    for f in flags {
        w.put_flag(f)?;
    }
    let (act, cache) = if format.converts() {
        (super::fp8_pack::configured_act(cfg), super::fp8_pack::cache_dir_of(cfg))
    } else {
        (cfg.fp8_act.clone(), cfg.fp8_cache.clone())
    };
    for path in [&act, &cache, &cfg.cache_dir] {
        w.put_flag(path.is_some())?;
        if let Some(p) = path {
            w.put_path(p)?
        }
    }
    // The owner gets the requested head independently of trunk and KV.
    w.put_flag(cfg.lm_head.is_fp8())?;
    w.put_flag(cfg.lm_head == super::lm_head::LmHeadPrecision::Fp8Amax)?;
    w.put_flag(cfg.no_cache)?;
    w.put_flag(kv & 1 != 0)?;
    w.put_flag(kv & 2 != 0)
}

pub(super) fn recv_weight_files(w: &mut impl OwnerLink, cfg: &mut EngineConfig) -> io::Result<()> {
    cfg.precision = match [w.get_flag()?, w.get_flag()?, w.get_flag()?] {
        [false, false, false] => WeightPrecision::Bf16,
        [true, false, false] => WeightPrecision::Fp8,
        [false, true, false] => WeightPrecision::HybridMoeFp8,
        [true, true, false] => WeightPrecision::Lbf16,
        [true, false, true] => WeightPrecision::Fp8All,
        [_, _, true] => return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid worker weight format")),
    };
    for slot in [&mut cfg.fp8_act, &mut cfg.fp8_cache, &mut cfg.cache_dir] {
        *slot = if w.get_flag()? { Some(w.get_path()?) } else { None };
    }
    use super::lm_head::LmHeadPrecision;
    cfg.lm_head = match (w.get_flag()?, w.get_flag()?) {
        (false, false) => LmHeadPrecision::Bf16,
        (true, false) => LmHeadPrecision::Fp8,
        (true, true) => LmHeadPrecision::Fp8Amax,
        (false, true) => return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid worker output format")),
    };
    cfg.no_cache = w.get_flag()?;
    let kv = u64::from(w.get_flag()?) + 2 * u64::from(w.get_flag()?);
    (cfg.kv_dtype, cfg.kv_fp8_values) = crate::core::kv_cache::of_word(kv)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid worker K/V format"))?;
    Ok(())
}

/// Always call close before returning a CLI error. Keep the original error
/// as well if teardown reports a second failure.
pub(super) fn finish_command(
    run: Result<(), String>,
    close: Result<(), impl std::fmt::Display>,
) -> Result<(), String> {
    match (run, close) {
        (result, Ok(())) => result,
        (Ok(()), Err(e)) => Err(format!("close Direct batch: {e}")),
        (Err(first), Err(e)) => Err(format!("{first} (close Direct batch: {e})")),
    }
}

/// The configuration of a stock session of `bytes`, for the open that follows it. Every stock
/// owner gets its configuration here, so none opens before the last owner's memory is back.
// TODO(proof #1217): a configuration is returned only after check_free passed for
// everything stock_total charges.
pub(super) fn stock_config(bytes: u64) -> Result<DagConfig, String> {
    stock_config_with(bytes, 0)
}

/// As [`stock_config`], for a session with `more` bytes for commands beyond the common ones, which it
/// has only on a wide profile.
pub(super) fn stock_config_with(bytes: u64, more: u64) -> Result<DagConfig, String> {
    checked_config(bytes, false, more)
}

/// Every configuration an owner opens with: sized by [`session_size`], and only if the card has the room.
fn checked_config(bytes: u64, routed: bool, more: u64) -> Result<DagConfig, String> {
    let config = session_size::config(bytes, routed, more)?;
    let profile = session_size::profile(routed, more > 0);
    let reservation = session_size::reserved(config, profile)?;
    super::direct_hbm::check_free(&reservation, profile)?;
    Ok(config)
}

/// Whether a card of `card` bytes holds a finished plan of `total` bytes with [`CommandArea::WIDE`] beside it.
/// A card of unknown size counts as too small.
pub(crate) fn holds_more_commands(total: u64, card: Option<u64>) -> bool {
    card.zip(total.checked_add(CommandArea::WIDE)).is_some_and(|(card, need)| need <= card)
}

/// The bytes for commands beyond the common ones that a load of one lane whose finished plan is `total`
/// bytes takes: [`CommandArea::WIDE`] where its programs need them (`short`) and the card holds that plan
/// with them, so nothing else of the load gives way, and none otherwise.
// TODO(proof #1217): a load that fits without the larger area is never refused, nor made
// smaller, for it.
pub(crate) fn more_commands(short: bool, total: u64, card: Option<u64>) -> u64 {
    let plan = || match CommandArea::chosen() {
        Some(more) if more > 0 && !holds_more_commands(total, card) => Err(format!("its plan of {total} bytes leaves no room for {more} more")),
        _ => Ok(()),
    };
    CommandArea::choose(short, plan).map_or(0, |(area, ())| area.wide())
}

/// Says beside the memory plan of `what` that it keeps the common room for commands, though a longer list of
/// programs could use more: only a worker on a staged profile can have it.
pub(crate) fn note_common_commands(what: &str) {
    super::direct_prefix::note(format!(
        "[gaudium] {what}: {} MiB for commands. {} MiB more need a staged NIC profile (--direct-nic), and without them long steps may read more keys than they have",
        session_size::commands(false) >> 20, CommandArea::WIDE >> 20
    ));
}

/// Starts a worker on a copy of the profile at `root` that has [`CommandArea::WIDE`] more for commands. `routed`: its owner
/// routes experts and runs the Reports matrix image. The copy must live until the worker has ended.
#[must_use = "the copy goes when this is dropped"]
pub(crate) fn widen(cmd: &mut Command, root: &Path, routed: bool) -> Result<super::shared::nic_profile::Wide, String> {
    let made = if routed { super::shared::nic_profile::Wide::of(root) } else { super::insight::direct::stock::widened(root) };
    let copy = made.map_err(|e| format!("a copy of {} with more room for commands: {e}", root.display()))?;
    profile_environment(cmd, copy.root());
    Ok(copy)
}

/// The bytes for commands beyond the common ones on the profile this worker was started on: what its
/// parent planned, read from the patch the session opens on.
// TODO(proof #1217): the parent that started this worker planned the same bytes.
pub(crate) fn own_more_commands(routed: bool) -> Result<u64, String> {
    let Some(root) = staged_profile().filter(|p| super::shared::nic_profile::holds_nic(p)) else { return Ok(0) };
    let wide = if routed { super::shared::nic_profile::is_wide(&root) } else { super::insight::direct::stock::is_wide(&root) };
    Ok(if wide.map_err(|e| format!("{}: {e}", root.display()))? { CommandArea::WIDE } else { 0 })
}

/// As [`stock_config`], for a session that routes experts. The SDK sizes its private storage
/// beside the caller's data, and `wide` is the load's extra shared command space.
pub(super) fn routed_config(bytes: u64, wide: u64) -> Result<DagConfig, String> {
    checked_config(bytes, true, wide)
}

/// The SCAL patch of a routed profile with room for 224 MiB of commands instead of 128 MiB.
pub(crate) const WIDE_PATCH: &str = "config-wide.json";

/// The bytes of commands a session of `lanes` lanes that routes experts has beyond the common ones: a
/// step's programs name the buffers of its lanes, so several lanes need room for many. None for one
/// lane, or where `GAUDIUM_DIRECT_ROUTED_PROFILE` names no profile, or one with neither the NIC image
/// ([`routed_environment`] makes its wide copy) nor [`WIDE_PATCH`].
// TODO(proof #1217): the parent that starts a worker and the worker see the same profile, so
// both count the same bytes.
pub(crate) fn wide_commands(lanes: usize) -> u64 {
    if widens(lanes, std::env::var_os(ROUTED_PROFILE).as_deref().map(Path::new)) { CommandArea::WIDE } else { 0 }
}

/// The bytes of commands beyond the common ones on the profile a process itself was started on, named by
/// its `SCAL_CFG_OVERRIDE_PATH` and `HABANA_SCAL_BIN_PATH`: all of them where the patch is a [`WIDE_PATCH`] beside
/// its images, none otherwise. For a stage that opens its card on the server's own profile, not on a
/// worker's. The SDK compares the patch with its own before the card opens.
// TODO(proof #1217): no bytes without both names, for another patch or for the images of another profile.
pub(crate) fn wide_commands_of(config: Option<&Path>, images: Option<&Path>) -> u64 {
    match (config, images) {
        (Some(config), Some(images)) if own_wide(config, images) => CommandArea::WIDE,
        _ => 0,
    }
}

thread_local! {
    static CHOSEN: std::cell::Cell<Option<(u64, usize)>> = const { std::cell::Cell::new(None) };
}

/// The command area a parent chose for the load its thread is starting. While this lives, the
/// thread plans with it instead of what its own environment says ([`CommandArea::chosen`]), and
/// the workers it starts are started on it ([`wide_environment`] on a copy that has it). It is
/// the one source of both.
///
/// The rule every family can use is [`CommandArea::choose`]: a load takes the 96 MiB more for
/// commands on each card where they can be had and its plan with them fits, and is planned as
/// before otherwise, so no context or user that fits without them is lost.
// TODO(proof #1217): a load is planned with the wide area only if a plan with it was
// made; the choice of one load never reaches another thread or outlives its guard.
#[must_use = "the choice ends when this is dropped"]
pub(crate) struct CommandArea {
    before: Option<(u64, usize)>,
    wide: u64,
}

impl CommandArea {
    /// The bytes of commands the wide area has beyond the common one, on each card.
    pub(crate) const WIDE: u64 = session_size::MORE_COMMANDS;

    fn enter(wide: u64, lanes: usize) -> Self {
        Self { before: CHOSEN.replace(Some((wide, lanes))), wide }
    }

    /// A NemoChonk worker that inherited a named NIC deployment uses that
    /// deployment even with no taps. Its config.json determines the area.
    // TODO(proof #1217): the worker sizes its tiles and opens its session on the same verified profile.
    pub(crate) fn for_nemo_worker(lanes: usize) -> Result<Option<(PathBuf, Self)>, String> {
        let Some(named) = routed_nic_root() else { return Ok(None) };
        let staged = staged_profile().ok_or("missing routed worker NIC deployment")?;
        let wide = super::shared::nic_profile::routed_worker_wide(&named, &staged)
            .map_err(|e| format!("routed worker profile {}: {e}", staged.display()))?;
        Ok(Some((staged, Self::enter(if wide { Self::WIDE } else { 0 }, lanes))))
    }

    /// The bytes beyond the common ones of the load this thread is starting, once chosen.
    pub(crate) fn chosen() -> Option<u64> {
        CHOSEN.get().map(|(bytes, _)| bytes)
    }

    /// Only the multi-lane plan keeps the small tiles in a larger command area.
    pub(crate) fn wide_for_lanes() -> bool {
        CHOSEN.get().is_some_and(|(bytes, lanes)| bytes > 0 && lanes > 1)
    }

    /// The bytes beyond the common ones this choice gives the load.
    pub(crate) const fn wide(&self) -> u64 {
        self.wide
    }

    /// Plans a load with the wide command area if it is `available` and `plan` succeeds with it,
    /// else in the common one. `plan` reads the choice through [`Self::chosen`] and charges the
    /// bytes to each card ([`routed_config`] does at the open).
    pub(crate) fn choose<T>(available: bool, plan: impl Fn() -> Result<T, String>) -> Result<(Self, T), String> {
        Self::choose_for_lanes(available, 1, plan)
    }

    // TODO(proof #1217): the lane count and command bytes follow the same scope through fallback.
    pub(crate) fn choose_for_lanes<T>(
        available: bool, lanes: usize, plan: impl Fn() -> Result<T, String>,
    ) -> Result<(Self, T), String> {
        if available {
            let area = Self::enter(Self::WIDE, lanes);
            match plan() {
                Ok(made) => return Ok((area, made)),
                Err(why) => eprintln!(
                    "[gaudium] common command area: the load has no plan with {} MiB more for commands on each card ({why})",
                    Self::WIDE >> 20
                ),
            }
        }
        let area = Self::enter(0, lanes);
        let made = plan()?;
        Ok((area, made))
    }
}

impl Drop for CommandArea {
    fn drop(&mut self) {
        CHOSEN.set(self.before);
    }
}

#[test]
fn a_load_takes_the_wide_command_area_only_where_its_plan_with_it_fits() {
    let fits = |limit: u64| move || match CommandArea::chosen() {
        Some(wide) if wide <= limit => Ok(wide),
        other => Err(format!("{other:?}")),
    };
    assert_eq!(CommandArea::chosen(), None);
    {
        let (area, planned) = CommandArea::choose(true, fits(CommandArea::WIDE)).unwrap();
        assert_eq!((area.wide(), planned, CommandArea::chosen()), (96 << 20, 96 << 20, Some(96 << 20)));
        // (a second load on the same thread, as the check before a start makes one)
        let (inner, planned) = CommandArea::choose(false, fits(CommandArea::WIDE)).unwrap();
        assert_eq!((inner.wide(), planned, CommandArea::chosen()), (0, 0, Some(0)));
        drop(inner);
        assert_eq!(CommandArea::chosen(), Some(96 << 20));
    }
    assert_eq!(CommandArea::chosen(), None);
    // The plan with more does not fit: the load is planned as before, and that is the choice.
    let (area, planned) = CommandArea::choose(true, fits(0)).unwrap();
    assert_eq!((area.wide(), planned, CommandArea::chosen()), (0, 0, Some(0)));
    drop(area);
    // Neither fits: the error of the common plan, and no choice is left behind.
    assert!(CommandArea::choose(true, || Err::<(), _>("no".to_owned())).is_err());
    assert_eq!(CommandArea::chosen(), None);
    // Another thread never sees it.
    let _area = CommandArea::choose(true, fits(CommandArea::WIDE)).unwrap();
    assert_eq!(std::thread::spawn(CommandArea::chosen).join().unwrap(), None);
}

/// Which SCAL profile a spawned multi-card worker process starts on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum WorkerProfile<'a> {
    /// Existing shared worker profile resolution (`GAUDIUM_DIRECT_ROUTED_PROFILE`, staged Reports,
    /// or `GAUDIUM_DIRECT_STOCK_CONFIG`).
    #[default]
    Default,
    /// Eligible four-card Flash route on an inherited `SramB` profile without a wide copy
    /// (`GAUDIUM_NEMO_WIDE_COMMANDS=0`, common-area HBM fallback, or an inherited wide patch):
    /// preserve the parent's `SramB` environment instead of applying `GAUDIUM_DIRECT_STOCK_CONFIG`.
    InheritedSramB,
    /// Private copy of the staged profile with [`WIDE_PATCH`] (`224 MiB` command pool).
    Wide(&'a Path),
    /// Private wide NIC deployment. Its authenticated patch has the usual config.json name.
    WideNic(&'a Path),
}

/// The switch of the wide command area of a NemoChonk load: `0` keeps the engine from choosing
/// it. Unset, the engine chooses ([`nemo_area`]).
pub(crate) const NEMO_WIDE: &str = "GAUDIUM_NEMO_WIDE_COMMANDS";

/// What the parent of a NemoChonk load knows about the command area of its stage workers before
/// it plans.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum NemoArea {
    /// The workers inherit this process's profile, so its own names say it all.
    Inherited,
    /// Eligible four-card load on an inherited `SramB` profile keeping the parent's environment
    /// without a wide copy (`GAUDIUM_NEMO_WIDE_COMMANDS=0` or an inherited wide patch).
    InheritedSramB,
    /// The workers start on a profile with the common area, whatever this process itself runs on.
    Common,
    /// The workers can start on a copy of this profile with the wide area
    /// ([`super::shared::nic_profile::Wide::of_reports`] or [`super::shared::nic_profile::Wide::of`]), if the plan with it fits
    /// ([`CommandArea::choose`]); `sram_b` records whether common-area fallback preserves an
    /// inherited `SramB` profile against `GAUDIUM_DIRECT_STOCK_CONFIG`.
    Offered { root: PathBuf, sram_b: bool },
}

const fn accepts_sram_b_staged(cards: usize, lanes: usize) -> bool {
    cards == 4 && lanes > 0
}

/// [`NemoArea`] of a load of `lanes` lanes on `cards` cards, with (`reader`) or without a reader
/// on the routed NIC images, in weight and K/V formats the wide tiles were measured with
/// (`measured`) or others.
///
/// The engine offers the wide area where the switch is unset, one card serves one to four lanes
/// or four cards serve one or more lanes in the formats measured for that layout,
/// and the workers start on the named profile or this process's own Reports image (or SramB on four cards).
/// A reader needs the named NIC profile on the single-lane four-card layout.
/// A process on a wide patch of its own keeps it for its workers as before.
// TODO(proof #1217): a worker that is started on a named profile is never planned with
// the pages of another one; the wide area is offered only with the profile its copy is made of.
pub(crate) fn nemo_area(reader: bool, cards: usize, lanes: usize, measured: bool) -> Result<NemoArea, String> {
    let [config, images] = ["SCAL_CFG_OVERRIDE_PATH", "HABANA_SCAL_BIN_PATH"].map(|name| std::env::var_os(name).map(PathBuf::from));
    nemo_area_of(
        std::env::var_os(NEMO_WIDE).as_deref(),
        std::env::var_os(ROUTED_PROFILE).map(PathBuf::from),
        wide_commands_of(config.as_deref(), images.as_deref()) > 0,
        || staged_profile().filter(|_| g2cf_exec::runtime::dag_report_preflight().is_ok()),
        || {
            let own_root = config.as_deref().zip(images.as_deref()).and_then(|(c, i)| {
                c.parent().filter(|r| r.is_absolute() && c == r.join(WIDE_PATCH) && i == r.join("images")).map(Path::to_path_buf)
            });
            staged_profile().or(own_root).filter(|_| g2cf_exec::runtime::dag_sram_b_preflight().is_ok())
        },
        reader,
        cards,
        lanes,
        measured,
    )
}

/// [`nemo_area`] by the switch, the profile named for the workers, whether this process is on a
/// wide patch of its own (`own`), the G2R1 Reports (`reports`) or SramB (`sram_b`) profile it was
/// started on, the reader, the cards, the lanes and the formats.
// TODO(proof #1217): only measured layouts can get an offer. Readers require a
// named NIC deployment, four cards and one lane. The staged copy is checked again at open.
#[allow(clippy::too_many_arguments)]
fn nemo_area_of(
    switch: Option<&std::ffi::OsStr>,
    named: Option<PathBuf>,
    own: bool,
    reports: impl FnOnce() -> Option<PathBuf>,
    sram_b: impl FnOnce() -> Option<PathBuf>,
    reader: bool,
    cards: usize,
    lanes: usize,
    measured: bool,
) -> Result<NemoArea, String> {
    let layout = (cards == 1 && (1..=4).contains(&lanes)) || (cards == 4 && lanes > 0);
    // insight::select already checked both images. This test only chooses
    // which deployment to offer. Wide::of and the worker verify the copy.
    let eligible = layout && measured && (!reader || (cards == 4 && lanes == 1
        && named.as_deref().is_some_and(super::shared::nic_profile::holds_nic)));
    let offers = match switch {
        None => eligible,
        Some(word) if word == "0" => false,
        Some(word) => return Err(format!("{NEMO_WIDE} is 0 or unset, not {word:?}: the engine chooses the wide command area itself")),
    };
    let allow_sram_b = eligible && accepts_sram_b_staged(cards, lanes);
    Ok(match (named, own) {
        // (a named profile is what the workers start on: its common patch, see `spawn_with_grant`)
        (Some(root), _) if offers => NemoArea::Offered { root, sram_b: false },
        (Some(_), _) => NemoArea::Common,
        (None, true) => {
            if allow_sram_b && reports().is_none() && sram_b().is_some() {
                NemoArea::InheritedSramB
            } else {
                NemoArea::Inherited
            }
        }
        (None, false) => match reports() {
            Some(root) if offers => NemoArea::Offered { root, sram_b: false },
            Some(_) => NemoArea::Inherited,
            None if allow_sram_b => match sram_b() {
                Some(root) if offers => NemoArea::Offered { root, sram_b: true },
                Some(_) => NemoArea::InheritedSramB,
                None => NemoArea::Inherited,
            },
            None => NemoArea::Inherited,
        },
    })
}

#[test]
fn a_reader_can_only_widen_the_named_nic_on_the_measured_flash_layout() {
    let dir = super::shared::private_dir::PrivateDir::new("gaudium-nemo-reader").unwrap();
    let root = dir.path().to_path_buf();
    let images = root.join("images");
    std::fs::create_dir(&images).unwrap();
    let area = |switch: Option<&str>, cards, lanes, measured| nemo_area_of(
        switch.map(std::ffi::OsStr::new), Some(root.clone()), false,
        || None, || None, true, cards, lanes, measured,
    );
    assert_eq!(area(None, 4, 1, true), Ok(NemoArea::Common));
    std::fs::write(images.join(crate::engine::insight::direct::profile::NAME), []).unwrap();
    assert_eq!(area(None, 4, 1, true), Ok(NemoArea::Offered { root: root.clone(), sram_b: false }));
    // An offer alone cannot authenticate or open these placeholder images.
    assert!(super::shared::nic_profile::Wide::of(&root).is_err());
    assert_eq!(area(Some("0"), 4, 1, true), Ok(NemoArea::Common));
    assert!(area(Some("1"), 4, 1, true).is_err());
    assert_eq!(area(None, 4, 1, false), Ok(NemoArea::Common));
    for (cards, lanes) in [(1, 1), (2, 1), (4, 0), (4, 2), (4, 16), (8, 1)] {
        assert_eq!(area(None, cards, lanes, true), Ok(NemoArea::Common));
    }
}

#[test]
fn nemo_wide_area_needs_a_measured_layout_one_card_no_reader_and_a_staged_profile() {
    use std::ffi::OsStr;
    let (p, q) = (PathBuf::from("/p"), PathBuf::from("/q"));
    let offered = |root: &PathBuf, sram_b: bool| NemoArea::Offered { root: root.clone(), sram_b };
    let on = |switch: Option<&str>, named: Option<&PathBuf>, own, staged: Option<&PathBuf>, reader, cards, lanes| {
        nemo_area_of(switch.map(OsStr::new), named.cloned(), own, || staged.cloned(), || None, reader, cards, lanes, true)
    };
    let on_sram_b = |switch: Option<&str>, named: Option<&PathBuf>, own, staged: Option<&PathBuf>, reader, cards, lanes, measured| {
        nemo_area_of(switch.map(OsStr::new), named.cloned(), own, || None, || staged.cloned(), reader, cards, lanes, measured)
    };
    let of = |switch, named, own, staged, reader, cards| on(switch, named, own, staged, reader, cards, 1);
    // The process's own Reports profile: offered to one lane on one or four cards without a reader, else as before.
    assert_eq!(of(None, None, false, Some(&p), false, 1), Ok(offered(&p, false)));
    assert_eq!(of(None, None, false, Some(&p), false, 4), Ok(offered(&p, false)));
    for (reader, cards) in [(true, 1), (false, 2), (true, 4)] {
        assert_eq!(of(None, None, false, Some(&p), reader, cards), Ok(NemoArea::Inherited), "{reader} {cards}");
    }
    for lanes in 1..=4 {
        assert!(!accepts_sram_b_staged(1, lanes));
        assert_eq!(on(None, None, false, Some(&p), false, 1, lanes), Ok(offered(&p, false)));
        // One-card Nano never takes an SramB profile offer.
        assert_eq!(on_sram_b(None, None, false, Some(&p), false, 1, lanes, true), Ok(NemoArea::Inherited));
        for (switch, reader) in [(Some("0"), false), (None, true)] {
            assert_eq!(on(switch, None, false, Some(&p), reader, 1, lanes), Ok(NemoArea::Inherited));
        }
        assert_eq!(nemo_area_of(None, None, false, || Some(p.clone()), || None, false, 1, lanes, false), Ok(NemoArea::Inherited));
    }
    for lanes in [0, 5, 16] {
        assert_eq!(on(None, None, false, Some(&p), false, 1, lanes), Ok(NemoArea::Inherited), "{lanes}");
        assert_eq!(on(None, Some(&q), false, Some(&p), false, 1, lanes), Ok(NemoArea::Common), "{lanes}");
    }
    // Four-card loads: zero lanes keep the inherited/common area; one or more lanes take the
    // wide area without an upper slot cap whenever no reader runs and formats are measured.
    // Unmeasured multi-card counts (2, 3, 8) keep the inherited/common area on both Reports and SramB.
    for cards in [0, 2, 3, 8] {
        for lanes in [0, 1, 2, 4, 8, 16] {
            assert_eq!(on(None, None, false, Some(&p), false, cards, lanes), Ok(NemoArea::Inherited), "{cards} {lanes}");
            assert_eq!(on(None, Some(&q), false, Some(&p), false, cards, lanes), Ok(NemoArea::Common), "{cards} {lanes}");
            assert_eq!(on_sram_b(None, None, false, Some(&p), false, cards, lanes, true), Ok(NemoArea::Inherited), "sram_b {cards} {lanes}");
        }
    }
    assert!(!accepts_sram_b_staged(4, 0));
    assert_eq!(on(None, None, false, Some(&p), false, 4, 0), Ok(NemoArea::Inherited));
    assert_eq!(on(None, Some(&q), false, Some(&p), false, 4, 0), Ok(NemoArea::Common));
    assert_eq!(on_sram_b(None, None, false, Some(&p), false, 4, 0, true), Ok(NemoArea::Inherited));
    for lanes in [1, 2, 4, 5, 8, 16, 32] {
        assert!(accepts_sram_b_staged(4, lanes) && !accepts_sram_b_staged(2, lanes) && !accepts_sram_b_staged(1, lanes));
        assert_eq!(on(None, None, false, Some(&p), false, 4, lanes), Ok(offered(&p, false)));
        assert_eq!(on(None, Some(&q), false, Some(&p), false, 4, lanes), Ok(offered(&q, false)));
        assert_eq!(on(Some("0"), None, false, Some(&p), false, 4, lanes), Ok(NemoArea::Inherited));
        assert_eq!(on(Some("0"), Some(&q), false, Some(&p), false, 4, lanes), Ok(NemoArea::Common));
        assert_eq!(on(None, None, false, Some(&p), true, 4, lanes), Ok(NemoArea::Inherited));
        assert_eq!(nemo_area_of(None, None, false, || Some(p.clone()), || None, false, 4, lanes, false), Ok(NemoArea::Inherited));

        // Inherited SramB on eligible 4-card Flash: offers with sram_b=true when unset, preserves
        // InheritedSramB on GAUDIUM_NEMO_WIDE_COMMANDS=0 or own wide patch, and stays ordinary
        // Inherited when unmeasured or with a reader.
        assert_eq!(on_sram_b(None, None, false, Some(&p), false, 4, lanes, true), Ok(offered(&p, true)));
        assert_eq!(on_sram_b(Some("0"), None, false, Some(&p), false, 4, lanes, true), Ok(NemoArea::InheritedSramB));
        assert_eq!(on_sram_b(None, None, true, Some(&p), false, 4, lanes, true), Ok(NemoArea::InheritedSramB));
        assert_eq!(on_sram_b(None, None, false, Some(&p), false, 4, lanes, false), Ok(NemoArea::Inherited));
        assert_eq!(on_sram_b(None, None, false, Some(&p), true, 4, lanes, true), Ok(NemoArea::Inherited));
        assert_eq!(on_sram_b(None, Some(&q), false, Some(&p), false, 4, lanes, true), Ok(offered(&q, false)));
        assert_eq!(on_sram_b(Some("0"), Some(&q), false, Some(&p), false, 4, lanes, true), Ok(NemoArea::Common));
    }
    // Formats the wide tiles were not measured with keep what they had, like more lanes.
    let other = |named: Option<&PathBuf>| nemo_area_of(None, named.cloned(), false, || Some(p.clone()), || None, false, 1, 1, false);
    assert_eq!((other(None), other(Some(&q))), (Ok(NemoArea::Inherited), Ok(NemoArea::Common)));
    // Stock images, or a wide patch of the process's own: the workers inherit, nothing is chosen.
    assert_eq!(of(None, None, false, None, false, 1), Ok(NemoArea::Inherited));
    assert_eq!(of(None, None, true, Some(&p), false, 1), Ok(NemoArea::Inherited));
    // A profile named for the workers is what they start on, also where the process itself is on
    // a wide patch: planned with a copy of the named profile, or with its common area.
    for own in [false, true] {
        assert_eq!(of(None, Some(&q), own, Some(&p), false, 1), Ok(offered(&q, false)));
        assert_eq!(of(None, Some(&q), own, Some(&p), false, 4), Ok(offered(&q, false)));
        for (switch, reader, cards) in [(None, true, 1), (None, false, 2), (None, true, 4), (Some("0"), false, 1), (Some("0"), false, 4)] {
            assert_eq!(of(switch, Some(&q), own, Some(&p), reader, cards), Ok(NemoArea::Common), "{own} {switch:?} {reader} {cards}");
        }
    }
    // The switch: 0 keeps the engine from choosing, and nothing else is a setting.
    assert_eq!(of(Some("0"), None, false, Some(&p), false, 1), Ok(NemoArea::Inherited));
    assert_eq!(of(Some("0"), None, true, Some(&p), false, 1), Ok(NemoArea::Inherited));
    for word in ["1", "auto", ""] {
        assert!(of(Some(word), None, false, Some(&p), false, 1).unwrap_err().contains(NEMO_WIDE), "{word}");
    }
}

fn own_wide(config: &Path, images: &Path) -> bool {
    config.parent().is_some_and(|root| root.is_absolute() && config == root.join(WIDE_PATCH) && images == root.join("images"))
}

#[test]
fn a_process_has_the_larger_command_area_only_on_the_wide_patch_of_its_own_images() {
    assert!(own_wide(Path::new("/p/config-wide.json"), Path::new("/p/images")));
    for (c, i) in [("/p/config.json", "/p/images"), ("/p/config-wide.json", "/q/images"), ("config-wide.json", "images"), ("/p/mme-sram-wide.json", "/p/images")] {
        assert!(!own_wide(Path::new(c), Path::new(i)), "{c} {i}");
    }
    let of = |c: Option<&str>, i: Option<&str>| wide_commands_of(c.map(Path::new), i.map(Path::new));
    assert_eq!(of(Some("/p/config-wide.json"), Some("/p/images")), 96 << 20);
    for (c, i) in [(None, None), (Some("/p/config-wide.json"), None), (None, Some("/p/images")), (Some("/p/config.json"), Some("/p/images"))] {
        assert_eq!(of(c, i), 0, "{c:?} {i:?}");
    }
}

fn widens(lanes: usize, root: Option<&Path>) -> bool {
    lanes > 1 && root.is_some_and(|p| super::qwen4::direct::nic_profile::holds_nic(p) || p.join(WIDE_PATCH).is_file())
}

// TODO(proof #1217): socket loss, cancellation and setup errors
// never release a grant while the opener could have work in flight.
pub(super) fn finish_child(
    worker: &mut super::direct_left::Launched,
    socket: &std::os::unix::net::UnixStream,
    teardown: &Teardown,
    repeats: &mut Repeats,
) {
    // Unblock a peer waiting for a frame or a reader. Its own thread
    // closes the session at a synchronous boundary before it exits.
    let _ = socket.shutdown(std::net::Shutdown::Both);
    let closed = match super::direct_left::wait(worker, std::time::Instant::now()) {
        Ok(()) => repeats.closed(),
        Err(why) => Some(format!("Direct worker teardown unconfirmed ({why})")),
    };
    if let Some(why) = closed {
        keep_closed(teardown, why);
    }
}

/// The first word of a worker, ahead of its answer to the load: this byte, no code of an answer, and the number
/// of its parent.
const STOPPABLE: u8 = 0xa5;
const STOPPABLE_WORDS: usize = 5;

unsafe extern "C" {
    fn send(socket: i32, from: *const u8, len: usize, flags: i32) -> isize;
    fn recv(socket: i32, to: *mut u8, len: usize, flags: i32) -> isize;
    fn getppid() -> i32;
}

/// In a worker whose handler for SIGTERM is in place: tells the server so through the connection, which is its
/// standard input. A server learns it there without a descriptor or a number to look the worker up by.
#[allow(unsafe_code)]
pub(crate) fn tell_stoppable() {
    const MSG_DONTWAIT_NOSIGNAL: i32 = 0x40 | 0x4000;
    // SAFETY: `getppid` has no arguments; `send` reads the whole array. An input that is no socket takes nothing,
    // and the worker then says itself what is wrong with it.
    unsafe {
        let mut words = [STOPPABLE; STOPPABLE_WORDS];
        words[1..].copy_from_slice(&getppid().to_le_bytes());
        send(0, words.as_ptr(), words.len(), MSG_DONTWAIT_NOSIGNAL);
    }
}

/// Takes the word of [`tell_stoppable`] off `socket` if that comes next, and leaves anything else there. Whether
/// the worker behind it is this process's own child: a launcher in between has no such handler.
// TODO(proof #1217): `take_stoppable` consumes all `STOPPABLE_WORDS` bytes (retrying EINTR)
// and returns `Some` only when all 5 bytes were removed from the socket.
#[allow(unsafe_code)]
fn take_stoppable(socket: &UnixStream) -> Option<bool> {
    take_stoppable_with(socket.as_raw_fd(), |fd, buf, flags| {
        // SAFETY: `buf` is valid for writes of `buf.len()` bytes.
        let n = unsafe { recv(fd, buf.as_mut_ptr(), buf.len(), flags) };
        if n < 0 {
            Err(gaudium_base::c_error::last())
        } else {
            Ok(n as usize)
        }
    })
}

fn take_stoppable_with(
    fd: i32,
    mut recv_fn: impl FnMut(i32, &mut [u8], i32) -> io::Result<usize>,
) -> Option<bool> {
    const MSG_PEEK_DONTWAIT: i32 = 2 | 0x40;
    const EINTR: i32 = 4;
    let mut words = [0u8; STOPPABLE_WORDS];
    loop {
        match recv_fn(fd, &mut words, MSG_PEEK_DONTWAIT) {
            Ok(n) if n == words.len() && words[0] == STOPPABLE => break,
            Err(e) if e.raw_os_error() == Some(EINTR) => continue,
            _ => return None,
        }
    }
    let mut read = 0usize;
    while read < words.len() {
        match recv_fn(fd, &mut words[read..], 0) {
            Ok(0) => return None,
            Ok(n) => read += n,
            Err(e) if e.raw_os_error() == Some(EINTR) => continue,
            Err(_) => return None,
        }
    }
    (words[0] == STOPPABLE).then_some(words[1..] == std::process::id().to_le_bytes())
}

/// Waits for the first answer of a worker that loads: until its socket has something to read or it
/// has left. A stop asked for meanwhile is passed on to it once, as soon as it has said that it can be stopped
/// ([`tell_stoppable`], which every worker does first); the worker ends its load at the next boundary, closes the
/// device and answers with the reason. Nothing else is taken for that word: a child that catches the signal may be
/// a launcher, and ends or passes it on as it likes.
// TODO(proof #1217): a stop request reaches a loading worker at most once and never before its
// handler is in place, it reaches no process between the two, and the wait ends only with the worker's answer or
// its exit.
pub(super) fn await_start(child: &mut Child, socket: &UnixStream, stop: &LoadStop) {
    let (mut told, mut stoppable) = (false, false);
    loop {
        if crate::signals::wait_readable(socket.as_raw_fd(), 100) {
            match take_stoppable(socket) {
                Some(own) => stoppable = own,
                None => return,
            }
        } else if super::direct_left::gone(&child.try_wait()) || super::direct_left::faulted(child.id()) {
            // (what it said just before it left or faulted is still there)
            take_stoppable(socket);
            return;
        }
        if !told && stoppable && stop.asked() {
            told = crate::signals::terminate_child(child);
        }
    }
}

/// The error of a load that failed, with the failure of the close that followed it, if any.
pub(super) fn load_failed(why: String, close: Result<(), impl std::fmt::Display>) -> String {
    match close {
        Ok(()) => why,
        Err(e) => format!("{why} (close: {e})"),
    }
}

/// How a worker ends after its load failed with `why`, which its parent has been told. A load that
/// was stopped and whose device closed without a complaint is an ordinary end, and so is one that
/// was refused: before the worker opened the card, or behind the open for want of room
/// ([`super::direct_refusal`]). Any other failure ends the worker with an error, and the parent then
/// keeps the card closed.
// TODO(proof #1217): a failed load counts as a clean end only if no close reported a
// failure, and either the card was never opened, or a stop was asked for and ended the load, or the
// load was refused and its session settled.
pub(super) fn end_of_failed_load(why: String, teardown: &std::sync::Mutex<Option<String>>) -> Result<(), String> {
    let closed = match teardown.lock().unwrap_or_else(|p| p.into_inner()).take() {
        Some(e) => Err(e),
        None => g2cf_exec::runtime::signal_restore_status().map_err(String::from),
    };
    let untouched = card_untouched() || super::direct_hbm::refused_before_open();
    failed_load(crate::signals::term_requested(), untouched, why, closed)
}

/// Whether a stop that was asked for, whose load ended with `why` and whose device closed without a
/// complaint, is a clean end.
#[cfg(test)]
pub(super) fn assert_stop_counts(why: String, clean: bool) {
    assert_eq!(failed_load(true, false, why, Ok(())).is_ok(), clean);
}

fn failed_load(asked: bool, untouched: bool, why: String, closed: Result<(), String>) -> Result<(), String> {
    use super::shared::lease::{STOPPED_BEFORE_OPEN, STOPPED_BETWEEN_PROGRAMS};
    // A close that failed is written behind the reason, so the reason no longer ends the text.
    let stopped = asked
        && [super::direct_load::STOPPED, STOPPED_BEFORE_OPEN, STOPPED_BETWEEN_PROGRAMS]
            .iter()
            .any(|text| why.ends_with(text));
    match closed {
        Ok(()) if stopped || untouched || super::direct_refusal::is_refused(&why) => Ok(()),
        closed => Err(load_failed(why, closed)),
    }
}

pub(crate) type Grant<'a> = Option<(&'a str, &'a Path)>;
pub(crate) const OPEN: u8 = 1;
pub(crate) const OPEN_QUEUED: u8 = 0xfe;

/// The Qwen4 server can use a private MME image while its other aliases
/// need the stock runtime. The SDK still validates the entire config on
/// the child's normal open path, before acquiring a device context.
pub(crate) fn stock_environment(cmd: &mut Command) -> Result<(), String> {
    let path = std::env::var_os("GAUDIUM_DIRECT_STOCK_CONFIG");
    apply_stock_config(cmd, path.as_deref().map(Path::new))
}

/// The setup of the card for one lane of a model of `spec` in a process of its own: the staged profile its
/// worker gets (`nic`), else what a worker of its family without one gets, which for Qwen4 is what this
/// process has. What is returned must live until the process has ended.
// TODO(proof #1217): the same choice as the workers of these families make.
pub(crate) fn one_lane_environment(cmd: &mut Command, spec: &super::ModelSpec, nic: Option<&Path>) -> Result<Option<super::qwen4::direct::nic_profile::Wide>, String> {
    use crate::model_spec::ModelFamily::Qwen4Moe;
    if let Some(root) = nic {
        profile_environment(cmd, root);
        return Ok(None);
    }
    match (spec.family == Qwen4Moe, spec.is_moe()) {
        (true, _) => Ok(None),
        (_, true) => routed_environment(cmd, 1),
        _ => stock_environment(cmd).map(|()| None),
    }
}

/// The images of a worker whose owner routes experts beside aliases that run others: the profile
/// directory `GAUDIUM_DIRECT_ROUTED_PROFILE` names. Without it the worker inherits the parent's. The
/// SDK checks both files' digests before the worker waits for the card. Several lanes get
/// [`wide_commands`]; the copy of the profile that has them must live until the worker has ended.
#[must_use = "the copy goes when this is dropped"]
pub(crate) fn routed_environment(cmd: &mut Command, lanes: usize) -> Result<Option<super::qwen4::direct::nic_profile::Wide>, String> {
    let root = std::env::var_os(ROUTED_PROFILE);
    let root = root.as_deref().map(Path::new);
    routed_profile(cmd, root)?;
    let Some(root) = root.filter(|_| wide_commands(lanes) > 0) else { return Ok(None) };
    if super::qwen4::direct::nic_profile::holds_nic(root) {
        let copy = super::qwen4::direct::nic_profile::Wide::of(root).map_err(|e| format!("a copy of {ROUTED_PROFILE}={} with more room for commands: {e}", root.display()))?;
        profile_environment(cmd, copy.root());
        return Ok(Some(copy));
    }
    cmd.env("SCAL_CFG_OVERRIDE_PATH", root.join(WIDE_PATCH));
    Ok(None)
}

/// The staged images of the workers that route experts (`GAUDIUM_DIRECT_ROUTED_PROFILE`), if they
/// are named and hold the NIC image that taps run on.
pub(crate) fn routed_nic_root() -> Option<PathBuf> {
    std::env::var_os(ROUTED_PROFILE).map(PathBuf::from).filter(|p| super::qwen4::direct::nic_profile::holds_nic(p))
}

/// Refuses at the server's start a staged directory no routed worker can open on.
pub(crate) fn check_routed_images() -> Result<(), String> {
    routed_images(std::env::var_os(ROUTED_PROFILE).as_deref().map(Path::new), false)
}

/// NemoChonk can also start on a plain SramB profile, without NIC readers.
pub(crate) fn check_nemo_routed_images() -> Result<(), String> {
    routed_images(std::env::var_os(ROUTED_PROFILE).as_deref().map(Path::new), true)
}

fn routed_images(root: Option<&Path>, plain_sram_b: bool) -> Result<(), String> {
    routed_profile(&mut Command::new("worker"), root)?;
    let Some(root) = root else { return Ok(()) };
    if root.join(WIDE_PATCH).exists() && super::qwen4::direct::nic_profile::holds_nic(root) {
        return Err(format!("{ROUTED_PROFILE}={}: a directory with the NIC image takes no {WIDE_PATCH}, and needs none", root.display()));
    }
    super::shared::nic_profile::check_routed(root, plain_sram_b).map_err(|e| format!("{ROUTED_PROFILE}={}: {e}", root.display()))
}

const ROUTED_PROFILE: &str = "GAUDIUM_DIRECT_ROUTED_PROFILE";

fn routed_profile(cmd: &mut Command, root: Option<&Path>) -> Result<(), String> {
    let Some(root) = root else { return Ok(()) };
    if !root.is_absolute() || !root.join("config.json").is_file() || !root.join("images").is_dir() {
        return Err(format!("{ROUTED_PROFILE} must name an absolute directory with a config.json and an images directory"));
    }
    profile_environment(cmd, root);
    Ok(())
}

/// Points a worker at a staged Direct profile: its patch and its images
/// are the only SCAL inputs the child sees, and the child verifies both
/// against the profile before it opens the card.
pub(crate) fn profile_environment(cmd: &mut Command, profile: &Path) {
    cmd.env_remove("HABANA_SCAL_DEBUG_BIN_PATH")
        .env("HABANA_SHIM_DISABLE", "1")
        .env("SCAL_CFG_OVERRIDE_PATH", profile.join("config.json"))
        .env("HABANA_SCAL_BIN_PATH", profile.join("images"));
}

/// Points a worker at a copy of a profile that holds the wide patch ([`WIDE_PATCH`]) beside its
/// images, as [`super::qwen4::direct::nic_profile::Wide::of_reports`] makes one. The worker finds
/// its 96 MiB more by these two names ([`wide_commands_of`]), and the SDK compares the patch with
/// its own before the card opens.
pub(crate) fn wide_environment(cmd: &mut Command, copy: &Path) {
    profile_environment(cmd, copy);
    cmd.env("SCAL_CFG_OVERRIDE_PATH", copy.join(WIDE_PATCH));
}

/// The staged profile this worker was started on ([`profile_environment`]), if any.
// TODO(proof #1217): the patch and the images name one and the same profile directory.
pub(crate) fn staged_profile() -> Option<PathBuf> {
    let [config, images] = ["SCAL_CFG_OVERRIDE_PATH", "HABANA_SCAL_BIN_PATH"].map(std::env::var_os);
    profile_root(Path::new(&config?), Path::new(&images?)).map(Path::to_path_buf)
}

fn profile_root<'a>(config: &'a Path, images: &Path) -> Option<&'a Path> {
    let root = config.parent().filter(|r| r.is_absolute())?;
    (config.ends_with("config.json") && images == root.join("images")).then_some(root)
}

#[test]
fn a_profile_is_recognized_only_by_its_own_patch_and_images() {
    let root = |c: &str, i: &str| profile_root(Path::new(c), Path::new(i)).map(Path::to_path_buf);
    assert_eq!(root("/p/config.json", "/p/images"), Some("/p".into()));
    for (c, i) in [("/p/mme-sram.json", "/p/images"), ("/p/config.json", "/q/images"), ("config.json", "images")] {
        assert_eq!(root(c, i), None, "{c} {i}");
    }
}

fn apply_stock_config(cmd: &mut Command, path: Option<&Path>) -> Result<(), String> {
    if let Some(path) = path {
        if !path.is_absolute() || !path.is_file() {
            return Err(
                "GAUDIUM_DIRECT_STOCK_CONFIG must name an absolute stock-sram.json file".into(),
            );
        }
        cmd.env_remove("HABANA_SCAL_BIN_PATH")
            .env("SCAL_CFG_OVERRIDE_PATH", path);
    }
    Ok(())
}

/// Keep the parent's environment immutable. Only an internally queued child
/// receives grant overrides, and any configured `--load-threads` override is
/// forwarded explicitly so the parent never mutates its own environment.
pub(crate) fn configure(cmd: &mut Command, grant: Grant<'_>) -> Result<u8, String> {
    crate::prompt_capture::hand_to(cmd);
    let Some((owner, dir)) = grant else {
        cmd.envs(crate::engine::direct_load::packing::child_env());
        return Ok(OPEN);
    };
    if owner.is_empty() || !dir.is_absolute() {
        return Err("invalid Direct queue grant".into());
    }
    cmd.envs(crate::engine::direct_load::packing::child_env());
    cmd.env("GAUDI_CARD_OWNER", owner)
        .env("GAUDI_CARDLOCK_DIR", dir);
    Ok(OPEN_QUEUED)
}

pub(crate) fn queue_parent() -> io::Result<u32> {
    // The worker and the queue command share a PID namespace.
    std::fs::read_to_string("/proc/self/status")?
        .lines()
        .find_map(|s| s.strip_prefix("PPid:"))
        .and_then(|p| p.trim().parse::<u32>().ok())
        .filter(|&p| p > 0)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "Direct queue parent is unavailable",
            )
        })
}

pub(crate) fn parent(tag: u8) -> io::Result<Option<u32>> {
    match tag {
        OPEN => Ok(None),
        OPEN_QUEUED => queue_parent().map(Some),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "bad Direct worker open frame",
        )),
    }
}

pub(super) fn acquire(parent: Option<u32>) -> Result<(Exclusive, Lease), String> {
    let guard = Lease::acquire_for(parent)?;
    if parent.is_some() {
        crate::live_report::set_queue_member();
    }
    Ok(guard)
}

/// One borrow of the batch counters and the reporter owned by the worker or its session.
pub(super) type LaneProgress<'a> = (&'a mut LaneViews, &'a LiveReporter);

#[cfg(test)]
#[derive(Debug, PartialEq, Eq)]
pub(super) enum LaneReportEvent {
    ReadersEnded(usize),
    ViewRetired(usize),
    StateReleased(usize),
    StepReleased,
    StepPublished,
}

/// What each lane of a batch does, for the live report.
pub(super) struct LaneViews {
    lanes: Vec<LaneView>,
    /// Of the running step: the tokens it made, the drafts it tried and those it took.
    pending: [u64; 3],
    active: bool,
    #[cfg(test)]
    pub(super) trace: Option<Vec<LaneReportEvent>>,
}

impl LaneViews {
    pub fn new(lanes: u32) -> Self {
        Self {
            lanes: vec![LaneView::default(); lanes as usize],
            pending: [0; 3],
            active: false,
            #[cfg(test)]
            trace: None,
        }
    }

    #[cfg(test)]
    pub(super) fn record(&mut self, event: LaneReportEvent) {
        if let Some(trace) = &mut self.trace {
            trace.push(event);
        }
    }

    pub fn admit(&mut self, live: &LiveReporter, lane: usize, prompt: usize) {
        self.lanes[lane] = LaneView {
            busy: true,
            state: "prefill",
            prompt_tokens: prompt as u64,
            ..LaneView::default()
        };
        let running = self.lanes.iter().filter(|l| l.busy).count();
        live.begin_lane(lane, prompt as u64, "Direct batch", running);
        self.active = true;
    }

    /// `rows` rows of lane `lane`'s prompt were kept from an earlier one.
    pub fn cached(&self, live: &LiveReporter, lane: usize, rows: usize) {
        live.select_prefill_lane(lane);
        live.set_cached(rows as u64);
    }

    /// The running step tries `drafts` of a lane's tokens.
    pub fn drafted(&mut self, drafts: usize) {
        self.pending[1] += drafts as u64;
    }

    /// Called once per live lane after the collective step completes: `pos` rows of it are read.
    // TODO(proof #1217): from its prompt's last row on, a lane has made a token per row.
    pub fn advanced(&mut self, live: &LiveReporter, lane: usize, pos: usize, elapsed: Duration) {
        let row = &mut self.lanes[lane];
        let pos = pos as u64;
        if pos <= row.prompt_tokens {
            live.select_prefill_lane(lane);
            live.prefill_progress(pos);
        }
        if pos >= row.prompt_tokens {
            row.state = "decode";
            if row.generated == 0 {
                live.lane_first(elapsed.as_secs_f64() * 1000.0);
                row.generated = 1;
            }
            let made = (pos + 1 - row.prompt_tokens).saturating_sub(row.generated);
            row.generated += made;
            self.pending[0] += made;
            self.pending[2] += made.saturating_sub(1);
        }
    }

    /// Cancellation and admission can both precede the next step.
    // TODO(proof #1217): retirement drops only this lane and its prefill cursor.
    pub fn retire(&mut self, live: &LiveReporter, lane: usize) {
        self.lanes[lane] = LaneView::default();
        live.lane_view(&self.lanes);
        #[cfg(test)]
        self.record(LaneReportEvent::ViewRetired(lane));
    }

    fn report_step(&mut self, live: &LiveReporter) {
        let [made, drafted, taken] = std::mem::take(&mut self.pending);
        if made > 0 {
            live.step(made, drafted, taken);
        } else {
            live.no_step();
        }
    }

    pub fn completed(&mut self, live: &LiveReporter) {
        self.report_step(live);
        live.lane_view(&self.lanes);
        if self.active && !self.lanes.iter().any(|l| l.busy) {
            live.end_request();
            self.active = false;
        }
        #[cfg(test)]
        self.record(LaneReportEvent::StepPublished);
    }

    pub fn clear(&mut self, live: &LiveReporter) {
        if self.lanes.iter().any(|l| l.busy) {
            self.ended(live, "cancelled");
        }
        self.lanes.fill(LaneView::default());
        self.completed(live);
    }

    /// Close the running request with its real outcome instead of a normal end.
    // TODO(proof #1217): a request ends once, with the first outcome reported.
    pub fn ended(&mut self, live: &LiveReporter, status: &str) {
        if std::mem::take(&mut self.active) {
            // A later clear must not report a pending step and reopen a closed session.
            self.report_step(live);
            live.end_request_with(status);
        }
    }
}

// TODO(proof #1217): declare the owner after the session so its
// exclusive grant and reporter outlive the last drain and session drop.
pub(super) struct Owner {
    pub lease: Lease,
    pub live: LiveReporter,
    pub ledger: [u64; 5],
    lanes: LaneViews,
    _exclusive: Exclusive,
}

impl Owner {
    pub fn open(
        model: &Path,
        lanes: u32,
        report: &MemReport,
        parent: Option<u32>,
    ) -> Result<Self, String> {
        Self::with_lease(model, lanes, report, acquire(parent)?)
    }

    pub(super) fn with_lease(
        model: &Path,
        lanes: u32,
        report: &MemReport,
        (exclusive, lease): (Exclusive, Lease),
    ) -> Result<Self, String> {
        let live = LiveReporter::for_active_device(model);
        live.set_phase("loading", "opening Direct batch");
        report.publish_live(&live);
        Ok(Self {
            lease,
            live,
            ledger: report.totals(),
            lanes: LaneViews::new(lanes),
            _exclusive: exclusive,
        })
    }

    pub fn progress(&mut self) -> LaneProgress<'_> {
        (&mut self.lanes, &self.live)
    }

    pub fn admit(&mut self, lane: usize, prompt: usize) {
        self.lanes.admit(&self.live, lane, prompt);
    }

    pub fn cached(&self, lane: usize, rows: usize) {
        self.lanes.cached(&self.live, lane, rows);
    }

    pub fn drafted(&mut self, drafts: usize) {
        self.lanes.drafted(drafts);
    }

    pub fn advanced(&mut self, lane: usize, pos: usize, elapsed: Duration) {
        self.lanes.advanced(&self.live, lane, pos, elapsed);
    }

    pub fn retire(&mut self, lane: usize) {
        self.lanes.retire(&self.live, lane);
    }

    pub fn completed(&mut self) {
        self.lanes.completed(&self.live);
    }

    pub fn clear(&mut self) {
        self.lanes.clear(&self.live);
    }

}

#[cfg(test)]
pub(super) fn check_worker_phase(live: &LiveReporter, phase: &str) {
    live.set_phase(phase, "");
    live.flush_for_test();
    let text = std::fs::read_to_string(live.path().unwrap()).unwrap();
    let record = crate::json::parse_json(&text).unwrap();
    assert_eq!(record.get("source").unwrap().as_str(), Some("engine"));
    assert_eq!(record.get("phase").unwrap().as_str(), Some(phase));
    assert_eq!(record.get("requests_running").unwrap().as_u64(), Some(0), "{text}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_profiled_worker_sees_only_the_staged_selection() {
        let mut cmd = Command::new("worker");
        cmd.env("HABANA_SCAL_DEBUG_BIN_PATH", "debug")
            .env("HABANA_SCAL_BIN_PATH", "images");
        profile_environment(&mut cmd, Path::new("/staged"));
        let vars: std::collections::BTreeMap<_, _> = cmd.get_envs().collect();
        assert_eq!(vars[OsStr::new("HABANA_SCAL_DEBUG_BIN_PATH")], None);
        assert_eq!(vars[OsStr::new("HABANA_SCAL_BIN_PATH")], Some(OsStr::new("/staged/images")));
        assert_eq!(vars[OsStr::new("SCAL_CFG_OVERRIDE_PATH")], Some(OsStr::new("/staged/config.json")));
        assert_eq!(vars[OsStr::new("HABANA_SHIM_DISABLE")], Some(OsStr::new("1")));
    }

    #[test]
    fn a_routed_worker_takes_the_named_profile_or_inherits() {
        let mut cmd = Command::new("worker");
        routed_profile(&mut cmd, None).unwrap();
        assert_eq!(cmd.get_envs().count(), 0);
        routed_images(None, false).unwrap();
        routed_images(None, true).unwrap();
        let root = std::env::temp_dir().join(format!("gaudium-routed-{}", std::process::id()));
        std::fs::create_dir_all(root.join("images")).unwrap();
        for bad in [Path::new("relative"), &root] {
            let e = routed_profile(&mut cmd, Some(bad)).unwrap_err();
            assert!(e.contains(ROUTED_PROFILE) && cmd.get_envs().count() == 0, "{e}");
            for allow in [false, true] {
                assert_eq!(routed_images(Some(bad), allow), Err(e.clone()));
            }
        }
        std::fs::write(root.join("config.json"), "{}").unwrap();
        // refused at the start, not at each load: no MME image, one of other bytes, and one of
        // those beside a NIC image
        for image in [None, Some("eng_g2cf_mme.bin"), Some(crate::engine::insight::direct::profile::NAME)] {
            if let Some(name) = image {
                std::fs::write(root.join("images").join(name), "other").unwrap();
            }
            let e = routed_images(Some(&root), false).unwrap_err();
            assert_eq!(routed_images(Some(&root), true).unwrap_err(), e);
            assert!(e.starts_with(ROUTED_PROFILE), "{e}");
        }
        // several lanes alone get more room for commands, by a copy or by the file
        let nic = root.join("images").join(crate::engine::insight::direct::profile::NAME);
        assert!(widens(4, Some(&root)) && !widens(1, Some(&root)) && !widens(4, None));
        std::fs::remove_file(&nic).unwrap();
        assert!(!widens(4, Some(&root)));
        std::fs::write(root.join(WIDE_PATCH), "{}").unwrap();
        assert!(widens(4, Some(&root)) && !widens(1, Some(&root)));
        std::fs::write(&nic, "other").unwrap();
        for allow in [false, true] {
            assert!(routed_images(Some(&root), allow).unwrap_err().contains(&format!("takes no {WIDE_PATCH}")));
        }
        routed_profile(&mut cmd, Some(&root)).unwrap();
        let vars: std::collections::BTreeMap<_, _> = cmd.get_envs().collect();
        assert_eq!(vars[OsStr::new("HABANA_SCAL_BIN_PATH")], Some(root.join("images").as_os_str()));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn jsonl_batch_ids_fit_the_target_before_conversion() {
        for raw in ["[]", "[-1]", "[4]", "[4294967297]", "[0.5]", "[0, 1, 2]"] {
            let line = format!(r#"{{"prompt_ids":{raw}}}"#);
            assert!(command::prompt(&line, 0, 10, 4, 2, None).is_err());
        }
        let ok = command::prompt(r#"{"prompt_ids":[0, 3]}"#, 3, 10, 4, 2, None).unwrap();
        assert_eq!(ok, ("req_3".to_string(), vec![0, 3], 10));
    }

    #[test]
    fn batch_finish_preserves_run_and_close_results() {
        let mismatch = "drafted replies differ from the undrafted ones: req_3+draft";
        assert_eq!(finish_command(Ok(()), Ok::<(), &str>(())), Ok(()));
        assert_eq!(finish_command(Err(mismatch.to_owned()), Ok::<(), &str>(())), Err(mismatch.to_owned()));
        assert_eq!(finish_command(Ok(()), Err("teardown")), Err("close Direct batch: teardown".to_owned()));
        assert_eq!(
            finish_command(Err(mismatch.to_owned()), Err("teardown")),
            Err(format!("{mismatch} (close Direct batch: teardown)"))
        );
    }
    use std::ffi::OsStr;

    #[test]
    fn stock_worker_overrides_only_its_own_private_image_and_patch() {
        let mut cmd = Command::new("worker");
        cmd.env("HABANA_SCAL_BIN_PATH", "images")
            .env("SCAL_CFG_OVERRIDE_PATH", "other.json");
        apply_stock_config(&mut cmd, None).unwrap();
        let before: std::collections::BTreeMap<_, _> = cmd.get_envs().collect();
        assert_eq!(
            before[OsStr::new("HABANA_SCAL_BIN_PATH")],
            Some(OsStr::new("images"))
        );
        assert_eq!(
            before[OsStr::new("SCAL_CFG_OVERRIDE_PATH")],
            Some(OsStr::new("other.json"))
        );
        assert!(apply_stock_config(&mut cmd, Some(Path::new("relative.json"))).is_err());
        assert!(apply_stock_config(&mut cmd, Some(Path::new("/"))).is_err());
        let path = std::env::current_exe().unwrap();
        apply_stock_config(&mut cmd, Some(&path)).unwrap();
        assert_eq!(
            cmd.get_envs()
                .find(|(k, _)| *k == "HABANA_SCAL_BIN_PATH")
                .and_then(|(_, v)| v),
            None
        );
        let config = cmd.get_envs().find(|(k, _)| *k == "SCAL_CFG_OVERRIDE_PATH");
        assert_eq!(config.unwrap().1, Some(path.as_os_str()));
    }

    #[test]
    fn distinguish_external_lease_from_parent_ticket() {
        let mut cmd = Command::new("worker");
        assert_eq!(configure(&mut cmd, None).unwrap(), OPEN);
        assert_eq!(parent(OPEN).unwrap(), None);
        assert_eq!(cmd.get_envs().count(), 0);
        assert!(parent(0).is_err());
        assert!(configure(&mut cmd, Some(("", Path::new("/queue")))).is_err());
        assert!(configure(&mut cmd, Some(("alias", Path::new("queue")))).is_err());
        let tag = configure(&mut cmd, Some(("alias", Path::new("/queue")))).unwrap();
        assert_eq!(tag, OPEN_QUEUED);
        assert!(parent(tag)
            .unwrap()
            .is_some_and(|p| p > 0 && p != std::process::id()));
        let overrides: std::collections::BTreeMap<_, _> = cmd.get_envs().collect();
        assert_eq!(
            overrides[OsStr::new("GAUDI_CARD_OWNER")],
            Some(OsStr::new("alias"))
        );
        assert_eq!(
            overrides[OsStr::new("GAUDI_CARDLOCK_DIR")],
            Some(OsStr::new("/queue"))
        );
    }

    #[test]
    fn emitted_record_tracks_admissions_retirements_and_session_clear() {
        let root = std::env::temp_dir().join(format!("gaudium_direct_lanes_{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let live = LiveReporter::in_dir(&root, "engine", "test", "engine", false);
        check_worker_phase(&live, "loading");
        check_worker_phase(&live, "ready");
        let mut views = LaneViews::new(8);
        let check = |running: u64, outcome: Option<&str>| {
            live.flush_for_test();
            let text = std::fs::read_to_string(live.path().unwrap()).unwrap();
            let record = crate::json::parse_json(&text).unwrap();
            assert_eq!(record.get("requests_running").unwrap().as_u64(), Some(running), "{text}");
            assert_eq!(record.get("phase").unwrap().as_str() == Some("idle"), running == 0);
            assert_eq!(record.get("outcome").and_then(|x| x.as_str()), outcome);
        };
        // Multiple admissions before the first step, then a cancellation before the next step.
        for lane in 0..8 {
            views.admit(&live, lane, 4);
            check(lane as u64 + 1, None);
        }
        views.advanced(&live, 0, 4, Duration::from_millis(1));
        views.completed(&live);
        check(8, None);
        views.retire(&live, 3);
        views.retire(&live, 3);
        check(7, None);
        views.admit(&live, 3, 8);
        check(8, None);
        for lane in 1..8 {
            views.retire(&live, lane);
            check(8 - lane as u64, None);
        }
        views.advanced(&live, 0, 5, Duration::from_millis(2));
        views.retire(&live, 0);
        views.completed(&live);
        check(0, Some("done"));
        assert_eq!(live.profile_handle().request_summary().unwrap().gen_tokens, 2);

        for outcome in ["cancelled", "error"] {
            views.admit(&live, 7, 1);
            check(1, None);
            views.advanced(&live, 7, 1, Duration::from_millis(1));
            views.advanced(&live, 7, 2, Duration::from_millis(2));
            if outcome == "error" {
                views.ended(&live, outcome);
            }
            views.clear(&live);
            check(0, Some(outcome));
            assert_eq!(live.profile_handle().request_summary().unwrap().gen_tokens, 2);
        }
        check_worker_phase(&live, "closing");
        let path = live.path().unwrap().to_owned();
        drop(live);
        LiveReporter::wait_for_removal_for_test(&path);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_lane_counts_a_token_for_every_row_behind_its_prompt() {
        let live = LiveReporter::in_memory("gaudium", "test", "engine");
        let mut views = LaneViews::new(2);
        // each lane's drafts, and the rows of it that are read when the step is over
        let step = |views: &mut LaneViews, lanes: &[(usize, usize, usize)]| {
            for &(lane, drafts, pos) in lanes {
                views.drafted(drafts);
                views.advanced(&live, lane, pos, Duration::from_millis(5));
            }
            views.completed(&live);
            let s = live.profile_handle().request_summary().unwrap();
            (s.gen_tokens, s.launches, s.drafted, s.accepted)
        };
        views.admit(&live, 0, 10);
        assert_eq!(step(&mut views, &[(0, 0, 6)]), (0, 0, 0, 0));
        // the last row of a prompt makes the first token, which is no decode step
        assert_eq!(step(&mut views, &[(0, 0, 10)]), (1, 0, 0, 0));
        assert_eq!(step(&mut views, &[(0, 3, 13)]), (4, 1, 3, 2));
        views.admit(&live, 1, 4);
        assert_eq!(step(&mut views, &[(0, 3, 14), (1, 0, 4)]), (6, 2, 6, 2));
        assert_eq!(step(&mut views, &[(0, 3, 18), (1, 2, 5)]), (11, 3, 11, 5));
        assert_eq!((views.lanes[0].generated, views.lanes[1].generated), (9, 2));
    }

    /// A worker that says when it catches SIGTERM, and answers one with a byte per signal it got.
    fn loading(script: &str) -> (Child, UnixStream) {
        let (ours, theirs) = UnixStream::pair().unwrap();
        let child = Command::new("bash")
            .args(["-c", script])
            .stdin(gaudium_base::process::Stdio::from(std::os::fd::OwnedFd::from(theirs)))
            .spawn()
            .unwrap();
        (child, ours)
    }

    /// Every step waits for the one before it, none for a time. The signals are counted once the wait is over: one
    /// that was sent during it is there before the line that asks for the count.
    #[test]
    fn a_stop_reaches_a_worker_that_said_it_can_be_stopped_and_nobody_else() {
        use std::io::{Read, Write};
        let word = |parent: u32| {
            let bytes: String = parent.to_le_bytes().iter().map(|b| format!("\\{b:03o}")).collect();
            // (one write, as a worker sends it: bash alone splits its output behind a line break byte)
            format!("{{ printf '\\245{bytes}' | dd bs=5 iflag=fullblock status=none; }} >&0")
        };
        let (own, other) = (word(std::process::id()), word(0x000a_0a0a));
        const CATCHES: &str = "n=0; trap 'n=$((n+1))' TERM";
        const COUNTS: &str = "echo ready >&0; read -r _ <&0; echo $n >&0";
        for (script, stopped, said) in [
            // it is asked before it catches the signal, and told once however often it says that it does
            (format!("{CATCHES}; {own}; while [ $n = 0 ]; do :; done; {own}; {COUNTS}"), true, "ready\n1\n"),
            // a launcher that catches the signal: the word is about another process, or none came yet
            (format!("{CATCHES}; {other}; {COUNTS}"), true, "ready\n0\n"),
            (format!("{CATCHES}; {COUNTS}"), true, "ready\n0\n"),
            (format!("{CATCHES}; {own}; {COUNTS}"), false, "ready\n0\n"),
        ] {
            let (mut child, mut socket) = loading(&script);
            let stop = LoadStop::default();
            if stopped {
                stop.stop();
            }
            await_start(&mut child, &socket, &stop);
            socket.write_all(b"\n").unwrap();
            let mut answer = String::new();
            socket.read_to_string(&mut answer).unwrap();
            assert_eq!(answer, said, "{script}");
            assert!(child.wait().unwrap().success(), "{script}");
        }
        // it leaves right behind its word
        let (mut child, mut socket) = loading(&format!("{own}; exit 0"));
        await_start(&mut child, &socket, &LoadStop::default());
        let mut answer = String::new();
        socket.read_to_string(&mut answer).unwrap();
        assert!(answer.is_empty() && child.wait().unwrap().success());
    }

    #[test]
    fn a_worker_that_leaves_or_answers_ends_the_wait_without_a_stop() {
        for script in ["exit 3", "echo ready >&0; sleep 0.2"] {
            let (mut child, socket) = loading(script);
            await_start(&mut child, &socket, &LoadStop::default());
            child.wait().unwrap();
        }
    }

    /// Consuming the 5-byte stoppable preamble retries `EINTR`, handles partial reads, verifies
    /// all 5 bytes were consumed from the socket, and rejects short reads / errors.
    #[test]
    #[allow(unsafe_code)]
    fn take_stoppable_retries_eintr_and_checks_full_preamble_read() {
        use std::io::{Read, Write};
        const EINTR: i32 = 4;
        let real_recv = |fd: i32, buf: &mut [u8], flags: i32| -> io::Result<usize> {
            // SAFETY: `buf` is valid for `buf.len()` bytes.
            let n = unsafe { recv(fd, buf.as_mut_ptr(), buf.len(), flags) };
            if n < 0 { Err(gaudium_base::c_error::last()) } else { Ok(n as usize) }
        };

        // EINTR on both peek and consuming recv still consumes all 5 bytes and leaves the next byte intact.
        let (mut ours, mut theirs) = UnixStream::pair().unwrap();
        let mut frame = [STOPPABLE; STOPPABLE_WORDS];
        frame[1..].copy_from_slice(&std::process::id().to_le_bytes());
        theirs.write_all(&frame).unwrap();
        theirs.write_all(&[0x42]).unwrap();
        let mut peek_eintr = 1usize;
        let mut consume_eintr = 2usize;
        let got = take_stoppable_with(ours.as_raw_fd(), |fd, buf, flags| {
            if flags != 0 && peek_eintr > 0 {
                peek_eintr -= 1;
                return Err(io::Error::from_raw_os_error(EINTR));
            }
            if flags == 0 && consume_eintr > 0 {
                consume_eintr -= 1;
                return Err(io::Error::from_raw_os_error(EINTR));
            }
            real_recv(fd, buf, flags)
        });
        assert_eq!(got, Some(true));
        assert_eq!((peek_eintr, consume_eintr), (0, 0));
        let mut next = [0u8; 1];
        ours.read_exact(&mut next).unwrap();
        assert_eq!(next, [0x42], "preamble bytes were left behind in the socket");

        // Partial reads interleaved with EINTR assemble the full 5-byte preamble.
        let (mut ours, mut theirs) = UnixStream::pair().unwrap();
        theirs.write_all(&frame).unwrap();
        theirs.write_all(&[0x77]).unwrap();
        let mut step = 0usize;
        let got = take_stoppable_with(ours.as_raw_fd(), |fd, buf, flags| {
            if flags != 0 {
                return real_recv(fd, buf, flags);
            }
            step += 1;
            match step {
                1 => real_recv(fd, &mut buf[..2], 0),
                2 => Err(io::Error::from_raw_os_error(EINTR)),
                _ => real_recv(fd, buf, 0),
            }
        });
        assert_eq!(got, Some(true));
        ours.read_exact(&mut next).unwrap();
        assert_eq!(next, [0x77]);

        // Short EOF or non-EINTR error during consume returns None instead of pretending success.
        let got_eof = take_stoppable_with(0, |_fd, buf, flags| {
            if flags != 0 {
                buf.copy_from_slice(&frame);
                Ok(frame.len())
            } else {
                Ok(0)
            }
        });
        assert_eq!(got_eof, None);

        let got_err = take_stoppable_with(0, |_fd, buf, flags| {
            if flags != 0 {
                buf.copy_from_slice(&frame);
                Ok(frame.len())
            } else {
                Err(io::Error::from_raw_os_error(5))
            }
        });
        assert_eq!(got_err, None);
    }

    /// The server notes that the card stays closed while the worker that told the error still lives.
    #[test]
    fn a_worker_that_stays_behind_its_error_closes_the_card_at_once() {
        let (child, socket) = loading("printf gaudium-fault > /proc/$$/comm; sleep 60; :");
        let mut child = crate::engine::direct_left::Launched::for_test(child);
        let (teardown, start) = (Teardown::default(), std::time::Instant::now());
        finish_child(&mut child, &socket, &teardown, &mut Repeats::alone());
        assert!(start.elapsed() < std::time::Duration::from_secs(20));
        assert!(teardown.lock().unwrap().as_ref().is_some_and(|w| w.contains("ended with an error")));
        assert!(matches!(child.try_wait(), Ok(None)), "the worker was ended");
        child.kill().unwrap();
        child.wait().unwrap();
    }

    #[test]
    fn only_a_stopped_load_that_closed_its_device_ends_cleanly() {
        use crate::engine::direct_load::STOPPED;
        let why = || format!("Muse Glimmer Direct load: {STOPPED}");
        assert_eq!(failed_load(true, false, why(), Ok(())), Ok(()));
        assert_eq!(failed_load(false, false, why(), Ok(())), Err(why()));
        assert!(failed_load(true, false, why(), Err("SCAL".into())).unwrap_err().ends_with("(close: SCAL)"));
        let unclosed = load_failed(why(), Err("SCAL"));
        assert_eq!(failed_load(true, false, unclosed.clone(), Ok(())), Err(unclosed));
        assert!(failed_load(true, false, "bad weights".into(), Ok(())).is_err());
    }

    /// A refusal ahead of the card leaves it for the other models, unless a close complained.
    #[test]
    fn a_load_refused_before_the_card_was_granted_ends_cleanly() {
        let why = || "unverified batch firmware".to_string();
        assert_eq!(failed_load(false, true, why(), Ok(())), Ok(()));
        assert_eq!(failed_load(false, false, why(), Ok(())), Err(why()));
        assert!(failed_load(false, true, why(), Err("signals".into())).unwrap_err().ends_with("(close: signals)"));
    }

    /// A load without room behind the open ends cleanly, with or without a stop, unless its close
    /// complained. The same text from a session that nobody asked does not.
    #[test]
    fn a_load_refused_for_want_of_room_ends_cleanly() {
        use crate::engine::direct_refusal::{settled, Session};
        struct Settles(bool);
        impl Session for Settles {
            fn settle(&mut self) -> Result<(), String> {
                if self.0 { Ok(()) } else { Err("tainted".into()) }
            }
            fn close(self) -> Result<(), String> {
                Ok(())
            }
        }
        let full = g2cf_exec::packets::PacketError::CommandSpace.to_string();
        for asked in [false, true] {
            let why = settled(full.as_str(), &mut Settles(true));
            assert_eq!(failed_load(asked, false, why.clone(), Ok(())), Ok(()));
            assert!(failed_load(asked, false, why, Err("SCAL".into())).is_err());
            assert!(failed_load(asked, false, settled(full.as_str(), &mut Settles(false)), Ok(())).is_err());
            assert!(failed_load(asked, false, full.clone(), Ok(())).is_err());
        }
    }
}

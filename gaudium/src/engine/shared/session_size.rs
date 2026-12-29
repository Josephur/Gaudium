//! What a Direct session takes of its card beside the data it is opened for.
//!
//! The one place that reads the SDK's session budget. Its opens allocate from the same calculation, so
//! no family keeps numbers of its own for setup pages, H6, run tables or route words. Pure arithmetic:
//! planners use it without a device.

use crate::engine::mem_report::MemReport;
use crate::verified::HbmCat;
use g2cf_exec::runtime::dag::{DagCandidate, DagConfig, DagProfile, DagReservation};

/// The runner's own headroom in the data of a session. The SDK does not ask for it.
const HEADROOM: u64 = 64 << 20;

/// The SDK's name for a session: `routed` runs a Compact matrix image, `wide` has the larger command pool.
pub(crate) const fn profile(routed: bool, wide: bool) -> DagProfile {
    match (routed, wide) {
        (false, false) => DagProfile::Stock,
        (false, true) => DagProfile::StockWide,
        (true, false) => DagProfile::Compact,
        (true, true) => DagProfile::CompactWide,
    }
}

/// Setup pages and private storage of a session: all it takes beside its data and its commands.
const fn own(routed: bool) -> u64 {
    let l = profile(routed, false).limits();
    (l.hbm_shared - l.commands) + (l.global_hbm - l.data)
}

/// Most bytes for commands a session has without the larger pool.
pub(crate) const fn commands(routed: bool) -> u64 {
    profile(routed, false).limits().commands
}

/// Bytes for commands the larger pool adds.
pub(crate) const MORE_COMMANDS: u64 = profile(true, true).limits().commands - commands(true);
// It is the same whichever matrix image a session opens.
const _: () = assert!(profile(false, true).limits().commands - commands(false) == MORE_COMMANDS);

/// What a stock session takes beside its arena: headroom, the whole common command pool and H6.
pub(crate) const STOCK_RESERVE: u64 = HEADROOM + commands(false) + own(false);

/// What the open of `config` takes, by part, or why the SDK refuses it.
// TODO(rusty-bends-overhaul): an open allocates `bytes` of this and nothing else on the card.
pub(crate) fn reserved(config: DagConfig, profile: DagProfile) -> Result<DagReservation, String> {
    DagCandidate::from(config).reservation(profile).map_err(|e| e.to_string())
}

/// All bytes of a reservation, over both pools. `need` holds every part once.
pub(crate) const fn bytes(r: &DagReservation) -> u64 {
    r.need.global_hbm + r.need.hbm_shared
}

/// The configuration of a session for an arena of `arena` bytes, with `more` bytes for commands beyond
/// the common ones, which it has only on a wide profile.
pub(crate) fn config(arena: u64, routed: bool, more: u64) -> Result<DagConfig, String> {
    let config = DagConfig {
        hbm_bytes: arena.checked_add(HEADROOM).ok_or("Direct HBM size overflow")?,
        shared_bytes: commands(routed).checked_add(more).ok_or("Direct command size overflow")?,
    };
    reserved(config, profile(routed, more > 0))?;
    Ok(config)
}

/// What a stock plan charges for an arena of `arena` bytes.
// TODO(rusty-bends-overhaul): the offline total and the live allocation include exactly the same
// page-rounded layout, data reserve and SDK pools.
pub(crate) fn stock_total(arena: u64) -> Result<u64, String> {
    config(arena, false, 0)?;
    arena.checked_add(STOCK_RESERVE).ok_or_else(|| "Direct HBM reservation overflow".into())
}

/// `report` of the parts of an arena of `arena` bytes, completed to what the session takes, and that total.
pub(crate) fn stock_report(mut report: MemReport, arena: u64) -> Result<(MemReport, u64), String> {
    let total = stock_total(arena)?;
    let padding = arena.checked_sub(report.total_bytes()).ok_or("Direct layout exceeds its arena")?;
    report.add(HbmCat::CatOther, "session", "data reserve, commands, H6 and page padding", STOCK_RESERVE + padding);
    Ok((report, total))
}

/// Completes the itemised report with the open session's arenas and SDK-owned storage.
/// TODO(rusty-bends-overhaul): this reports each backing allocation once, including unused space
/// reserved by the caller, and excludes the SDK's contiguity allowance, which is never allocated.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn report_open(
    mut report: MemReport,
    config: DagConfig,
    profile: DagProfile,
    data: u64,
    commands: u64,
) -> Result<MemReport, String> {
    let reservation = reserved(config, profile)?;
    if (data, commands) != (reservation.data, reservation.commands) {
        return Err("live HBM data and command capacities differ from the SDK reservation".into());
    }
    let headroom = data.checked_sub(report.total_bytes()).ok_or("live layout exceeds its data arena")?;
    report.add(HbmCat::CatOther, "session", "data reserve and alignment", headroom);
    report.add(HbmCat::CatOther, "session", "H6 and private tables", reservation.coefficients + reservation.compact);
    report.add(HbmCat::CatOther, "session", "commands and setup pages", commands + reservation.setup);
    Ok(report)
}

/// Both pools of a routed session whose caller data is `arena`.
pub(crate) fn routed_reservation(arena: u64, more: u64) -> Result<DagReservation, String> {
    reserved(config(arena, true, more)?, profile(true, more > 0))
}

/// Complete a routed report with data headroom, page padding, and the separate SDK allocations.
pub(crate) fn routed_report(mut report: MemReport, arena: u64, more: u64) -> Result<(MemReport, u64), String> {
    let reservation = routed_reservation(arena, more)?;
    let padding = arena.checked_sub(report.total_bytes()).ok_or("Direct layout exceeds its arena")?;
    report.add(HbmCat::CatOther, "session", "data reserve and page padding", reservation.data - arena + padding);
    report.add(HbmCat::CatOther, "session", "H6 and Compact tables", reservation.coefficients + reservation.compact);
    report.add(HbmCat::CatOther, "session", "commands and setup pages", reservation.need.hbm_shared);
    Ok((report, bytes(&reservation)))
}

/// `report` of `total` bytes with `more` for commands ([`MORE_COMMANDS`]).
pub(crate) fn with_more_commands((mut report, total): (MemReport, u64), more: u64) -> (MemReport, u64) {
    if more > 0 {
        report.add(HbmCat::CatOther, "session", "more room for commands", more);
    }
    (report, total + more)
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::{runtime::dag::CommandFootprint, tpc::H6_BYTES};

    const ARENA: u64 = 51 << 30;

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn live_reports_keep_the_whole_sdk_reservation() {
        let nano_data = 65_701_056_512;
        for (profile, data, expected) in [
            (DagProfile::Stock, ARENA, ARENA + 134_217_728 + H6_BYTES),
            (DagProfile::CompactWide, nano_data, 65_939_902_464),
        ] {
            let config = DagConfig { hbm_bytes: data, shared_bytes: profile.limits().commands };
            let mut report = MemReport::new();
            report.add(HbmCat::CatWeights, "target-weights", "trunk", data / 2);
            let reported = report_open(report, config, profile, data, config.shared_bytes).unwrap();
            assert_eq!(reported.total_bytes(), expected);
            assert!(report_open(MemReport::new(), config, profile, data, config.shared_bytes - 4096).is_err());
        }
    }

    /// The numbers as they were written out by hand in five places before this module.
    #[test]
    fn the_sdk_gives_the_sizes_every_family_planned_with() {
        assert_eq!(STOCK_RESERVE, (192 << 20) + H6_BYTES);
        assert_eq!(MORE_COMMANDS, 96 << 20);
        assert_eq!([commands(false), commands(true)], [(128 << 20) - 2 * 4096, (128 << 20) - 3 * 4096]);
        let part = |routed| {
            let r = reserved(config(ARENA, routed, 0).unwrap(), profile(routed, false)).unwrap();
            assert_eq!(bytes(&r), r.data + r.commands + r.setup + r.coefficients + r.compact);
            assert_eq!((r.data, r.alignment), (ARENA + (64 << 20), 0));
            [r.setup, r.coefficients, r.compact]
        };
        assert_eq!(part(false), [2 * 4096, H6_BYTES, 0]);
        assert_eq!(part(true), [3 * 4096, H6_BYTES, 3 << 20]);
    }

    #[test]
    fn a_stock_plan_charges_what_its_open_takes() {
        for more in [0, MORE_COMMANDS] {
            let config = config(ARENA, false, more).unwrap();
            let r = reserved(config, profile(false, more > 0)).unwrap();
            assert_eq!(stock_total(ARENA).unwrap() + more, bytes(&r));
            let resident = CommandFootprint { command_pages: 96, kernel_windows: 2 };
            let b = DagCandidate::from(config).breakdown(profile(false, more > 0), resident).unwrap();
            assert_eq!((b.reservation, b.limits.hbm_shared), (r, (128 << 20) + more));
        }
        let (report, total) = stock_report(MemReport::new(), ARENA).unwrap();
        assert!(report.matches_plan(total) && total == ARENA + STOCK_RESERVE);
        let (report, wide) = with_more_commands((report, total), MORE_COMMANDS);
        assert!(report.matches_plan(wide) && wide == total + (96 << 20));
    }

    #[test]
    fn a_routed_plan_charges_the_same_tables_once_as_its_open() {
        for more in [0, MORE_COMMANDS] {
            let r = routed_reservation(ARENA, more).unwrap();
            assert_eq!(r.data, ARENA + HEADROOM);
            assert_eq!(r.need.global_hbm, r.data + H6_BYTES + (3 << 20));
            assert_eq!(r.need.hbm_shared, (128 << 20) + more);
            assert_eq!(bytes(&r), stock_total(ARENA).unwrap() + more + (3 << 20));
            let (report, total) = routed_report(MemReport::new(), ARENA, more).unwrap();
            assert!(report.matches_plan(total) && total == bytes(&r));
        }
    }

    #[test]
    fn sizes_the_sdk_cannot_open_are_refused() {
        for routed in [false, true] {
            assert!(config(ARENA + 1, routed, 0).is_err());
            assert!(config(u64::MAX, routed, 0).is_err());
            assert!(config(1 << 40, routed, 0).is_err());
            assert!(config(ARENA, routed, MORE_COMMANDS + 4096).is_err());
            assert!(config(ARENA, routed, u64::MAX).is_err());
        }
        assert!(stock_total(u64::MAX).is_err());
        assert!(stock_report(MemReport::new(), ARENA + 1).is_err());
    }
}

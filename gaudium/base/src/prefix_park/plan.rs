//! What parking may be asked for, and what a load plans of it: how many slots of how many bytes.
//!
//! These are decided before a card is taken, at the start of the process and in the plan of a load. With the feature
//! `rattle` the library in Rattle decides them too (`gaudium/rattle/rt/src/safety/prefix_park.rt`), where each is
//! proved never to panic and to keep its contract: the slots of a plan are whole, together at most what was asked
//! for, and fit beside the rest of the plan. `GAUDIUM_RATTLE` says which language answers ([`crate::both`]).
//!
//! The life of a slot (`pk_step`) is stepped in Rust, while a card is held. [`proved`] compares it with the proved
//! one when parking is turned on.

use super::{MAX_GB, MAX_ROWS};
use crate::verified as v;
// The grant in Rust alone. A build that generates `verified` (`rusty-bends`) has no twins: there the functions are
// in Rust alone themselves.
#[cfg(feature = "rusty-bends")]
use v::{hbm_grant_prefix_slots as grant_in_rust, pc_grant_checked as grant_checked_in_rust};
#[cfg(not(feature = "rusty-bends"))]
use v::{hbm_grant_prefix_slots_in_rust as grant_in_rust, pc_grant_checked_in_rust as grant_checked_in_rust};

/// The bytes of `gb` GiB, for more than 0 and at most [`MAX_GB`]: none for any other size.
pub fn admit_gib(gb: f64) -> Option<u64> {
    // TODO(rusty-bends-overhaul): a size that is admitted is more than 0 GiB and at most 64 GiB, in bytes.
    #[cfg(feature = "rattle")]
    return in_rattle::admit_gib(gb);
    #[cfg(not(feature = "rattle"))]
    admit_gib_in_rust(gb)
}

/// [`admit_gib`] in Rust alone.
#[doc(hidden)]
pub fn admit_gib_in_rust(gb: f64) -> Option<u64> {
    (gb.is_finite() && gb > 0.0 && gb <= MAX_GB).then(|| (gb * (1u64 << 30) as f64) as u64)
}

/// Whether a slot may hold `rows` rows of a prompt: from 1 to [`MAX_ROWS`].
pub fn admit_rows(rows: u64) -> bool {
    // TODO(rusty-bends-overhaul): a slot is asked for at least one row and at most 2^20.
    #[cfg(feature = "rattle")]
    return in_rattle::admit_rows(rows);
    #[cfg(not(feature = "rattle"))]
    admit_rows_in_rust(rows)
}

/// [`admit_rows`] in Rust alone.
#[doc(hidden)]
pub fn admit_rows_in_rust(rows: u64) -> bool {
    rows != 0 && rows <= MAX_ROWS
}

/// What a load asks of parking.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotAsk {
    /// The device bytes that parking may take at most.
    pub most: u64,
    /// The rows of a prompt that one slot holds.
    pub rows: u64,
    /// The rows of a prefill tile.
    pub tile: u64,
    /// The runs of K/V rows of the engine: its caches times their heads.
    pub runs: u64,
    /// The bytes of one tile of one run.
    pub piece: u64,
    /// The bytes of the state and of the drafter's rings that a slot keeps behind its rows.
    pub state: u64,
    pub ring: u64,
    /// The bytes of the plan that parking comes behind.
    pub planned: u64,
    /// What the card has for the plan. None before it is opened: what is asked for is planned.
    pub usable: Option<u64>,
}

/// The slots of a load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotPlan {
    /// Whole tiles of a prompt that one slot holds.
    pub cap_tiles: u64,
    pub slot_bytes: u64,
    /// The slots that the size asked for holds.
    pub wanted: u64,
    pub slots: u64,
    /// The bytes of all the slots.
    pub bytes: u64,
}

/// Why a load parks nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoSlots {
    /// The engine has no K/V rows to park.
    NoRows,
    /// A slot of so many rows holds no whole tile.
    NoTile,
    /// The size of a slot does not fit 64 bits.
    TooLarge,
    /// No slot fits in what was asked for, or beside the rest of the plan.
    NoRoom { wanted: u64, slot_bytes: u64 },
}

/// The slots of a load: as many of `ask.rows` rows as `ask.most` bytes hold, and of those as many as fit beside
/// `ask.planned` bytes in what is usable.
pub fn slot_plan(ask: &SlotAsk) -> Result<SlotPlan, NoSlots> {
    // TODO(rusty-bends-overhaul): the bytes of a plan are its slots times a slot, at most `most`, and with `planned`
    // at most `usable`; a slot is its whole tiles of every run, its state and its rings; a refusal plans no byte.
    #[cfg(feature = "rattle")]
    return in_rattle::slot_plan(ask);
    #[cfg(not(feature = "rattle"))]
    slot_plan_in_rust(ask)
}

/// [`slot_plan`] in Rust alone, with the functions of the snapshot that the engine's plan uses.
#[doc(hidden)]
pub fn slot_plan_in_rust(ask: &SlotAsk) -> Result<SlotPlan, NoSlots> {
    let SlotAsk { most, rows, tile, runs, piece, state, ring, planned, usable } = *ask;
    if tile == 0 || runs == 0 || piece == 0 {
        return Err(NoSlots::NoRows);
    }
    let cap_tiles = rows / tile;
    if cap_tiles == 0 {
        return Err(NoSlots::NoTile);
    }
    // a slot far past any device's memory is refused before its size is built
    let fits = runs.checked_mul(cap_tiles).and_then(|x| x.checked_mul(piece)).and_then(|x| x.checked_add(state)).and_then(|x| x.checked_add(ring));
    if fits.is_none() {
        return Err(NoSlots::TooLarge);
    }
    let slot_bytes = v::pk_slot_bytes(runs, cap_tiles, piece, state, ring);
    let wanted = v::pk_slot_count(most, slot_bytes);
    let slots = match usable {
        // what is planned behind the context: what fits, or nothing
        Some(usable) => grant_checked_in_rust(grant_in_rust(wanted, slot_bytes, planned, usable), slot_bytes, planned, usable),
        None => wanted,
    };
    if slots == 0 {
        return Err(NoSlots::NoRoom { wanted, slot_bytes });
    }
    Ok(SlotPlan { cap_tiles, slot_bytes, wanted, slots, bytes: slots * slot_bytes })
}

const LIVES: [v::PkLife; 4] = [v::PkLife::PkFree, v::PkLife::PkWriting, v::PkLife::PkReady, v::PkLife::PkReading];
const EVENTS: [v::PkEv; 7] =
    [v::PkEv::PkBeginWrite, v::PkEv::PkWriteOk, v::PkEv::PkWriteFail, v::PkEv::PkBeginRead, v::PkEv::PkReadOk, v::PkEv::PkReadFail, v::PkEv::PkDrop];

/// The life of a slot in the snapshot (`pk_step`) as a table: entry `7 * life + event` is the life after the event,
/// lives and events numbered in their order.
#[doc(hidden)]
pub fn life_table_in_rust() -> [u8; 28] {
    let mut table = [0; 28];
    for (l, &life) in LIVES.iter().enumerate() {
        for (e, &ev) in EVENTS.iter().enumerate() {
            let after = v::pk_step(life, ev);
            table[7 * l + e] = LIVES.iter().position(|&x| x == after).map_or(255, |at| at as u8);
        }
    }
    table
}

#[cfg(feature = "rattle")]
pub use in_rattle::{proved, slot_plan_in_rattle};

#[cfg(feature = "rattle")]
mod in_rattle {
    use super::*;
    use crate::both::{self, Part, Same};
    use gaudium_rattle::safety::prefix_park as rattle;

    pub(super) fn admit_gib(gb: f64) -> Option<u64> {
        both::run(Part::SafetyCore, 8, || Same(admit_gib_in_rust(gb)), || Same(rattle::admit_gib(gb))).0
    }

    pub(super) fn admit_rows(rows: u64) -> bool {
        both::run(Part::SafetyCore, 8, || Same(admit_rows_in_rust(rows)), || Same(rattle::admit_rows(rows))).0
    }

    /// [`slot_plan`] by the library in Rattle alone.
    #[doc(hidden)]
    pub fn slot_plan_in_rattle(ask: &SlotAsk) -> Result<SlotPlan, NoSlots> {
        let p = rattle::plan(ask.most, ask.rows, ask.tile, ask.runs, ask.piece, ask.state, ask.ring, ask.planned, ask.usable);
        match p.code {
            0 => Ok(SlotPlan { cap_tiles: p.cap_tiles, slot_bytes: p.slot_bytes, wanted: p.wanted, slots: p.slots, bytes: p.bytes }),
            1 => Err(NoSlots::NoRows),
            2 => Err(NoSlots::NoTile),
            4 => Err(NoSlots::NoRoom { wanted: p.wanted, slot_bytes: p.slot_bytes }),
            _ => Err(NoSlots::TooLarge),
        }
    }

    pub(super) fn slot_plan(ask: &SlotAsk) -> Result<SlotPlan, NoSlots> {
        both::run(Part::SafetyCore, 72, || Same(slot_plan_in_rust(ask)), || Same(slot_plan_in_rattle(ask))).0
    }

    /// Compares the life of a slot that the engine steps in Rust with the proved one, in every life and every event.
    // TODO(rusty-bends-overhaul): the Rust that steps a slot while a card is held is the function that is proved: a
    // slot is read only when it is ready, and a slot that is read is not written.
    pub fn proved() -> Result<(), String> {
        // what Rattle says is looked at here, and not only by `both`: in every mode but `rust` a difference is an error
        let differs = std::cell::Cell::new(false);
        let table = life_table_in_rust();
        both::run(Part::SafetyCore, table.len(), || Same(table), || {
            let proved = rattle::life_table();
            differs.set(proved != table);
            Same(proved)
        });
        if differs.get() {
            return Err("the life of a parking slot differs from the proved one".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ask() -> SlotAsk {
        // 2 caches of 8 heads, tiles of 128 rows of 256 bytes
        SlotAsk { most: 3 << 30, rows: 4096, tile: 128, runs: 16, piece: 128 * 256, state: 4096, ring: 65_536, planned: 80 << 30, usable: None }
    }

    #[test]
    fn a_size_is_admitted_above_zero_up_to_64_gib() {
        assert_eq!(admit_gib(1.0), Some(1 << 30));
        assert_eq!(admit_gib(64.0), Some(64 << 30));
        assert_eq!(admit_gib(2.7), Some((2.7 * (1u64 << 30) as f64) as u64));
        assert_eq!(admit_gib(f64::MIN_POSITIVE), Some(0));
        for none in [0.0, -0.0, -1.0, 64.000_000_1, 65.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
            assert_eq!(admit_gib(none), None, "{none}");
        }
        assert!(admit_rows(1) && admit_rows(MAX_ROWS) && !admit_rows(0) && !admit_rows(MAX_ROWS + 1) && !admit_rows(u64::MAX));
    }

    #[test]
    fn the_slots_of_a_plan_are_whole_and_under_what_was_asked() {
        let slot = 16 * 32 * 128 * 256 + 4096 + 65_536;
        let p = slot_plan(&ask()).unwrap();
        assert_eq!(p, SlotPlan { cap_tiles: 32, slot_bytes: slot, wanted: (3 << 30) / slot, slots: (3 << 30) / slot, bytes: (3 << 30) / slot * slot });
        assert!(p.bytes <= 3 << 30 && p.bytes + slot > 3 << 30);
    }

    #[test]
    fn an_opened_card_gives_the_slots_that_fit_beside_the_plan() {
        let slot = slot_plan(&ask()).unwrap().slot_bytes;
        let wanted = (3 << 30) / slot;
        // room for all, for some, for one, and for none
        for (usable, slots) in [(96 << 30, wanted), ((80 << 30) + 5 * slot + 1, 5), ((80 << 30) + slot, 1), ((80 << 30) + slot - 1, 0), (1 << 30, 0)] {
            let got = slot_plan(&SlotAsk { usable: Some(usable), ..ask() });
            match got {
                Ok(p) => {
                    assert_eq!((p.slots, p.bytes), (slots, slots * slot));
                    assert!((80 << 30) + p.bytes <= usable);
                    assert!(p.slots == wanted || (80 << 30) + p.bytes + slot > usable);
                }
                Err(e) => assert_eq!((e, slots), (NoSlots::NoRoom { wanted, slot_bytes: slot }, 0)),
            }
        }
    }

    #[test]
    fn a_load_that_cannot_park_says_why_and_plans_nothing() {
        for none in [SlotAsk { tile: 0, ..ask() }, SlotAsk { runs: 0, ..ask() }, SlotAsk { piece: 0, ..ask() }] {
            assert_eq!(slot_plan(&none), Err(NoSlots::NoRows));
        }
        assert_eq!(slot_plan(&SlotAsk { rows: 127, ..ask() }), Err(NoSlots::NoTile));
        for large in [SlotAsk { piece: u64::MAX / 2, ..ask() }, SlotAsk { runs: u64::MAX / 16, ..ask() }, SlotAsk { state: u64::MAX, ..ask() }, SlotAsk { ring: u64::MAX - 1000, ..ask() }] {
            assert_eq!(slot_plan(&large), Err(NoSlots::TooLarge));
        }
        let slot = slot_plan(&ask()).unwrap().slot_bytes;
        assert_eq!(slot_plan(&SlotAsk { most: slot - 1, ..ask() }), Err(NoSlots::NoRoom { wanted: 0, slot_bytes: slot }));
    }

    #[test]
    fn a_slot_is_read_only_when_ready_and_a_slot_that_is_read_is_not_written() {
        let table = life_table_in_rust();
        let after = |life: usize, ev: usize| table[7 * life + ev];
        for life in 0..4 {
            // reading begins in a ready slot alone
            assert_eq!(after(life, 3) == 3, life == 2 || life == 3);
            // a slot that is read is not written: it stays read
            assert_eq!(after(life, 0) == 1, life != 3);
            assert_eq!(after(life, 6), 0);
            assert!((0..7).all(|ev| after(life, ev) <= 3));
        }
        assert_eq!(after(3, 0), 3);
    }

    #[cfg(feature = "rattle")]
    #[test]
    fn the_life_of_a_slot_is_the_proved_one() {
        proved().unwrap();
        assert_eq!(life_table_in_rust(), gaudium_rattle::safety::prefix_park::life_table());
    }
}

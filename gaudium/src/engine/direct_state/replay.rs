//! What a Rapid token replay needs of every Direct family, written once: the order of the rows it
//! reads, and the positions it returns to ([`Mark`]).
//!
//! A marked position is one kept position of the family's own description ([`PromptState`]): the
//! state later rows overwrite, copied by the programs prompt reuse runs. Rows that are only
//! appended stay where they are, as they do when serving goes on from a kept prompt. The copy
//! programs are made with the load's programs, or when first needed, and given back before those
//! change; the state itself is kept on the host, so a replay returns to it under other programs too.
use super::{Guard, PromptState, Result};
use crate::engine::direct_prefix::{release, run_checked};
use g2cf_exec::runtime::dag::{DagSession, PreparedDag, ResidentBuffer};

/// The row behind the last of `count` rows read at `pos` in a load of `context` rows, when `read`
/// rows were read since the request began.
// TODO(rusty-bends-overhaul): a replay reads its rows in order, each once, and none at or past the context of the load.
pub(crate) fn rows_end(pos: usize, count: usize, read: usize, context: usize) -> std::result::Result<usize, String> {
    match pos.checked_add(count) {
        Some(end) if count > 0 && pos == read && end <= context => Ok(end),
        _ => Err(format!("a replay of {count} rows at row {pos} after {read} rows read, in a load of {context} rows")),
    }
}

/// The marked positions a load keeps at once at most.
pub(crate) const MARKS: usize = 16;

/// One marked position on the host: the rows read there, the state later rows overwrite, and what
/// its engine knows on the host of the rows in front of it.
#[derive(Debug)]
struct Kept<T> {
    rows: usize,
    state: Vec<u8>,
    with: T,
}

/// The marked positions of a load, by their slot. They are host memory: no program and no HBM of
/// the load holds them, so they last while the programs are released and made again.
pub(crate) struct Slots<T>(Vec<Option<Kept<T>>>);

impl<T> Slots<T> {
    fn new() -> Self {
        Self((0..MARKS).map(|_| None).collect())
    }

    // TODO(rusty-bends-overhaul): a marked position lies in one of the load's slots, and a slot holds the last position put there.
    fn check(slot: usize) -> std::result::Result<(), String> {
        match slot < MARKS {
            true => Ok(()),
            false => Err(format!("slot {slot} of the {MARKS} marked positions of a load")),
        }
    }

    fn put(&mut self, slot: usize, kept: Kept<T>) -> std::result::Result<(), String> {
        Self::check(slot)?;
        self.0[slot] = Some(kept);
        Ok(())
    }

    // TODO(rusty-bends-overhaul): a replay returns only to a position marked since its request began.
    fn get(&self, slot: usize) -> std::result::Result<&Kept<T>, String> {
        Self::check(slot)?;
        self.0[slot].as_ref().ok_or_else(|| format!("no marked position in slot {slot}"))
    }

    fn clear(&mut self) {
        self.0.iter_mut().for_each(|slot| *slot = None);
    }
}

/// The marked positions of a load. The state of one is gathered into one place in HBM by the
/// programs that copy a kept position, and read to the host from there; a return writes it back
/// the same way. The positions last until the next request begins ([`Self::clear`]): the programs
/// of the load may be released and made again in between ([`Self::retire`], [`Self::forget`],
/// [`Self::ready`]), so a replay returns to them under other programs than they were marked under.
pub(crate) struct Mark<T> {
    /// Where the state is gathered, in HBM the session keeps until it closes.
    place: ResidentBuffer,
    /// `[save, restore]`, while the load's programs stay.
    copies: Option<[Vec<PreparedDag>; 2]>,
    /// Command pages of the copies.
    pages: usize,
    slots: Slots<T>,
}

/// HBM a load plans for the place its marked positions are gathered in, beside what it serves with.
// TODO(rusty-bends-overhaul): the place of a marked position holds every byte later rows overwrite.
pub(crate) fn bytes(state: &PromptState) -> u64 {
    state.each().next_multiple_of(4096)
}

/// The load `plan` makes of a card of the bytes it is given, with the place of its marked positions
/// beside it in `usable` bytes. `plan` returns the load, the bytes it reserves and those of the place.
/// What gives way to a longer context gives way to the place too: narrower prompt tiles in one
/// family, fewer kept prompts in another.
// TODO(rusty-bends-overhaul): the load and the place of its marked positions together fit the usable HBM.
pub(crate) fn beside<L>(usable: u64, plan: impl Fn(u64) -> std::result::Result<(L, u64, u64), String>) -> std::result::Result<(L, u64), String> {
    let fits = |(load, reserved, mark): (L, u64, u64)| match reserved.checked_add(mark) {
        Some(all) if all <= usable => Ok((load, mark)),
        _ => Err((reserved, mark)),
    };
    match fits(plan(usable)?) {
        Ok(load) => Ok(load),
        Err((_, mark)) => {
            let card = usable.checked_sub(mark).ok_or_else(|| format!("a marked position of {mark} bytes exceeds the {usable} usable"))?;
            fits(plan(card)?).map_err(|(reserved, mark)| format!("a load of {reserved} bytes leaves no room for a marked position of {mark} in the {usable} usable"))
        }
    }
}

impl<T> Mark<T> {
    /// Takes the place from the session, once, behind the load.
    pub(crate) fn open(session: &mut DagSession, state: &PromptState) -> Result<Self> {
        state.check()?;
        Ok(Self { place: session.alloc_hbm(state.each())?, copies: None, pages: 0, slots: Slots::new() })
    }

    fn copies(&mut self, session: &mut DagSession, state: &PromptState) -> Result<&[Vec<PreparedDag>; 2]> {
        if self.copies.is_none() {
            let before = session.free_command_pages();
            let place = self.place.span().subspan(0, state.each())?;
            // (no candidate's order reaches them, and none counts them among its programs)
            self.copies = Some(crate::engine::rapid_family::native(|| state.copies(session, place))?);
            self.pages = before.saturating_sub(session.free_command_pages());
        }
        Ok(self.copies.as_ref().expect("made above"))
    }

    /// Makes the copy programs now, where a load fills its command pages as it goes: once its own
    /// programs are bound and before a request reads a row.
    pub(crate) fn ready(&mut self, session: &mut DagSession, state: &PromptState) -> Result<()> {
        self.copies(session, state).map(|_| ())
    }

    /// Keeps the state behind `rows` rows read in `slot`, with what the engine knows of the rows in
    /// front of it. A position kept there before is replaced; a failed copy leaves it.
    pub(crate) fn save(&mut self, session: &mut DagSession, state: &PromptState, slot: usize, rows: usize, with: T, guard: Guard) -> Result<()> {
        Slots::<T>::check(slot)?;
        // (one program after another: each drains before the next)
        for i in 0..self.copies(session, state)?[0].len() {
            run_checked(session, &self.copies.as_ref().expect("made above")[0][i], guard)?;
        }
        guard()?;
        let state = session.download_range(self.place, 0, state.each())?;
        Ok(self.slots.put(slot, Kept { rows, state, with })?)
    }

    /// Puts the state kept in `slot` back and returns the rows read there and what was kept with them.
    /// The position stays in its slot. The rows in front of it are not touched.
    pub(crate) fn restore(&mut self, session: &mut DagSession, state: &PromptState, slot: usize, guard: Guard) -> Result<(usize, &T)> {
        self.slots.get(slot)?;
        self.ready(session, state)?;
        let kept = self.slots.get(slot)?;
        if kept.state.len() as u64 != state.each() {
            return Err(format!("a marked position of {} bytes for a state of {}", kept.state.len(), state.each()).into());
        }
        guard()?;
        session.upload_range(self.place, 0, &kept.state)?;
        for program in &self.copies.as_ref().expect("made above")[1] {
            run_checked(session, program, guard)?;
        }
        Ok((kept.rows, &kept.with))
    }

    /// A request begins: it has no marked position.
    pub(crate) fn clear(&mut self) {
        self.slots.clear();
    }

    /// Command pages the copies hold, which the programs of the load do not.
    pub(crate) fn pages(&self) -> usize {
        self.pages
    }

    /// Gives the copy programs back before the programs of the load are released. The marked
    /// positions stay.
    pub(crate) fn retire(&mut self, session: &mut DagSession) -> Result<()> {
        match self.forget() {
            Some(copies) => release(session, copies.into_iter().flatten()),
            None => Ok(()),
        }
    }

    /// The copy programs, which the caller gives back or the session dropped with every other
    /// program. The marked positions stay: they are host memory.
    pub(crate) fn forget(&mut self) -> Option<[Vec<PreparedDag>; 2]> {
        self.pages = 0;
        self.copies.take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_replay_reads_its_rows_in_order_inside_the_context() {
        assert_eq!(rows_end(0, 512, 0, 4096), Ok(512));
        assert_eq!(rows_end(512, 1, 512, 4096), Ok(513));
        assert_eq!(rows_end(4095, 1, 4095, 4096), Ok(4096));
        // past the context, out of order, nothing, or too many to count
        for (pos, count, read) in [(4095, 2, 4095), (4096, 1, 4096), (512, 512, 0), (0, 512, 512), (0, 0, 0), (1, usize::MAX, 1)] {
            let e = rows_end(pos, count, read, 4096).unwrap_err();
            assert!(e.contains("4096") && e.contains(&pos.to_string()), "{e}");
        }
    }

    /// The marked positions of a walk: taken at rising positions, zero included, all alive together,
    /// returned to in any order and more than once, replaced slot by slot, and dropped when the next
    /// request begins. Nothing of them is a program of the load, so releasing those leaves them.
    #[test]
    fn marked_positions_are_kept_by_slot_until_the_next_request() {
        let mut slots = Slots::new();
        let at = |rows: usize| Kept { rows, state: vec![rows as u8; 8], with: vec![7u32; rows] };
        for (slot, rows) in [0usize, 4096, 8192, 65_536].into_iter().enumerate() {
            slots.put(slot, at(rows)).unwrap();
        }
        // deepest first, as a candidate returns, then shallowest first, as the control does: forward too
        for slot in [3, 2, 1, 0, 0, 1, 2, 3] {
            let kept = slots.get(slot).unwrap();
            let rows = [0, 4096, 8192, 65_536][slot];
            assert_eq!((kept.rows, kept.with.len(), &kept.state), (rows, rows, &vec![rows as u8; 8]));
        }
        // a second position in a slot replaces the first, and the others stay
        slots.put(1, at(12_288)).unwrap();
        assert_eq!((slots.get(1).unwrap().rows, slots.get(2).unwrap().rows), (12_288, 8192));
        // no position in a slot never marked, and no slot behind the last
        assert!(slots.get(4).unwrap_err().contains("slot 4") && slots.get(MARKS - 1).is_err());
        for slot in [MARKS, usize::MAX] {
            assert!(slots.put(slot, at(1)).unwrap_err().contains(&MARKS.to_string()) && slots.get(slot).is_err());
        }
        assert!((0..4).all(|slot| slots.get(slot).is_ok()));
        slots.clear();
        assert!((0..MARKS).all(|slot| slots.get(slot).is_err()));
    }

    #[test]
    fn a_load_makes_room_for_its_marked_position_or_is_refused() {
        // a load that leaves the room, one that gives way (it is planned again for less), one that cannot
        assert_eq!(beside(100, |card| Ok((card, 50, 8))), Ok((100, 8)));
        assert_eq!(beside(100, |card| Ok((card, 92, 8))), Ok((100, 8)));
        assert_eq!(beside(100, |card| Ok((card, card, 8))), Ok((92, 8)));
        let e = beside(100, |card| Ok((card, 97, 8))).unwrap_err();
        assert!(e.contains("97") && e.contains("8") && e.contains("100"), "{e}");
        // a marked position larger when planned again, one larger than the card, a count past u64
        assert!(beside(100, |card| Ok((card, card, if card == 100 { 8 } else { 9 }))).is_err());
        assert!(beside(100, |card| Ok((card, 1, 101))).is_err());
        assert!(beside(u64::MAX, |card| Ok((card, u64::MAX, 1))).is_err());
        assert_eq!(beside(100, |_| Err::<((), u64, u64), _>("no plan".to_string())), Err("no plan".into()));
    }
}

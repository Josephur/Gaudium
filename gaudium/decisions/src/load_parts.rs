//! What a load does about a program it added and that found no room: whether it goes on without the program, and how
//! many bytes of route words a step takes that is prepared, or prepared again. `rattle/rt/src/safety/load_parts.rt` has the proofs.

/// Whether a load goes on without a part it can do without. `commands`, `window`: the session refused it for want of
/// command pages, or of a window for the code of a kernel, both before anything was sent. `left`: something the part
/// had made before was not given back, or something else failed behind the refusal.
pub fn part_left_out(commands: bool, window: bool, left: bool) -> bool {
    (commands || window) && !left
}

/// The bytes a step takes from the arena of route words, which gives nothing back. A step prepared for the first
/// time takes what it needs. One prepared `again` takes nothing: it writes into its own words, and there is no answer
/// where those are too few.
pub fn route_words_to_take(own: u64, needed: u64, again: bool) -> Option<u64> {
    if !again {
        return Some(needed);
    }
    (needed <= own).then_some(0)
}

/// A present switch must have one of the four supported spellings. Absence is
/// handled separately so malformed input can never request automatic scheduling.
pub fn prepare_ahead_switch(raw: &[u8]) -> Option<bool> {
    if raw == b"1" || raw.eq_ignore_ascii_case(b"true") {
        Some(true)
    } else if raw == b"0" || raw.eq_ignore_ascii_case(b"false") {
        Some(false)
    } else {
        None
    }
}

/// What a worker may prepare while waiting for the preceding stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum WaitingPrograms {
    None,
    Steps,
    StepsAndTiles,
}

/// Only an explicit opt-in permits preparing a prompt tile. The automatic
/// case requires the admitted wide layout, normal cached execution and a
/// synchronous border. An asynchronous receive needs the worker to poll it.
pub fn waiting_programs(
    requested: Option<bool>, wide: bool, cached_schedule: bool, synchronous: bool,
) -> WaitingPrograms {
    match requested {
        Some(true) => WaitingPrograms::StepsAndTiles,
        Some(false) => WaitingPrograms::None,
        None if wide && cached_schedule && synchronous => WaitingPrograms::Steps,
        None => WaitingPrograms::None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_wait_for_admitted_steps_unless_explicitly_overridden() {
        assert_eq!(prepare_ahead_switch(b"TrUE"), Some(true));
        assert_eq!(prepare_ahead_switch(b"FaLsE"), Some(false));
        for raw in [b"".as_slice(), b"01", b" 1", b"auto", b"no", &[0xff]] {
            assert_eq!(prepare_ahead_switch(raw), None);
        }
        for mask in 0..8 {
            let [wide, cached, sync] = [1, 2, 4].map(|bit| mask & bit != 0);
            let mode = |request| waiting_programs(request, wide, cached, sync);
            assert_eq!(mode(Some(true)), WaitingPrograms::StepsAndTiles);
            assert_eq!(mode(Some(false)), WaitingPrograms::None);
            assert_eq!(mode(None), if mask == 7 { WaitingPrograms::Steps } else { WaitingPrograms::None });
        }
    }

    #[test]
    fn a_part_is_left_out_only_for_want_of_room_and_with_nothing_left_behind() {
        for commands in [false, true] {
            for window in [false, true] {
                assert_eq!(part_left_out(commands, window, false), commands || window);
                assert!(!part_left_out(commands, window, true));
            }
        }
    }

    #[test]
    fn a_step_prepared_again_takes_no_words() {
        assert_eq!(route_words_to_take(0, 256, false), Some(256));
        assert_eq!(route_words_to_take(256, 256, true), Some(0));
        assert_eq!(route_words_to_take(384, 256, true), Some(0));
        assert_eq!(route_words_to_take(128, 256, true), None);
    }
}

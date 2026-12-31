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

#[cfg(test)]
mod tests {
    use super::*;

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

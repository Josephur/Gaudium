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

/// Only a wider command area can distinguish two verified worker profiles.
pub fn routed_copy_matches(wide: bool, reports: bool, same_mme: bool, same_nic: bool) -> bool {
    wide && reports && same_mme && same_nic
}

/// Give the session exactly the planned extra command bytes, or refuse the load.
pub fn session_wide_bytes(wanted: u64, reports: bool, nic: Option<u64>) -> Option<u64> {
    if nic.is_some_and(|bytes| bytes != wanted) || (wanted != 0 && !reports) {
        return None;
    }
    Some(wanted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_worker_must_have_both_images_and_the_same_pages() {
        for bits in 0..16 {
            let [wide, reports, mme, nic] = [1, 2, 4, 8].map(|bit| bits & bit != 0);
            assert_eq!(routed_copy_matches(wide, reports, mme, nic), bits == 15);
        }
        assert_eq!(session_wide_bytes(0, false, None), Some(0));
        assert_eq!(session_wide_bytes(0, true, Some(1024)), None);
        assert_eq!(session_wide_bytes(1024, true, Some(1024)), Some(1024));
        assert_eq!(session_wide_bytes(1024, false, Some(1024)), None);
        assert_eq!(session_wide_bytes(1024, true, Some(0)), None);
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

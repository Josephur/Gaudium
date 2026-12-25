//! What a load adds behind the programs it cannot do without, and in which order: what comes last is the
//! first to go where the command pages end, with one line for each part left out. No part that is left out
//! changes a reply: every program that is loaded adds a row in the order the reply steps do.

/// A part of a load, which finds room whole or not at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Part {
    /// The prompt tiles of that many rows, with all they need: their attention over the positions read in
    /// place, the copies of their state and the drafter behind them.
    Width(u64),
    /// What reads the rows of several lanes for the observatory and the other views. It takes few pages, and
    /// a load that has it asked for it.
    Readers,
    /// The verify steps of that many rows for a lane that writes alone, one set for each lane.
    Own(u64),
    /// The step of that many rows of every lane, where a wider one has done its work so far.
    Shared(u64),
    /// The kept prompt positions.
    Kept,
    /// The prompt block.
    Block,
    /// The reply steps once more for the positions before this one.
    Front(u64),
    /// The reply steps once more for the positions read in place.
    InPlace,
    /// The widest tile's attention once more for the first positions.
    Short,
    /// What brings the rows of steps without drafts to the drafters of the lanes. A drafter that is not
    /// given them starts afresh behind them, so it can stay away, and takes no other part's room.
    Fed,
}

/// The parts of a load with prompt tiles of `widths` rows. `own`: the steps of a lane of
/// several that writes alone, as wanted, and those the lanes share that may be missing (`None`: a load of one
/// lane). `fronts`: where the reply steps of one lane have
/// programs that end early, the longest first; `behind`: the ones for the whole context serve no position
/// before the shortest of them.
///
/// The 64-row tile comes first: every longer prompt ends on it, and a wider one speaks through its
/// drafter. Then the wider tiles, the widest first. Then the first of `own`, for a lane that writes alone
/// with drafts: it writes a third more tokens a second for it, where a shared step between the narrowest
/// and the widest saves a little beside those two, as rows nobody uses cost next to nothing. Then that one,
/// and the second of `own`, for a lane that writes alone without drafts. The 32-row tile saves less than
/// any of them: it is run once a prompt.
///
/// One lane goes on with what serves every long prompt, then with what saves most of a step: the fronts
/// (the index product over a long context), the shortest first, as most replies are short, and only then
/// the steps that read in place, which save up to 3 % of a step.
// TODO(rusty-bends-overhaul): every width, step and front of a load is in the list once, 64 rows
// before any wider tile, and the front that no other program replaces before every part a load can miss.
pub(super) fn order(widths: &[u64], lanes: Option<[&[u64]; 2]>, fronts: &[u64], behind: bool) -> Vec<Part> {
    let mut wide = widths.to_vec();
    wide.sort_by_key(|&t| match t {
        64 => (0, 0),
        32 => (2, 0),
        t => (1, u64::MAX - t),
    });
    let narrow = wide.iter().position(|&t| t == 32).unwrap_or(wide.len());
    let narrow = wide.split_off(narrow);
    let [own, shared] = lanes.unwrap_or_default();
    let (first, more) = own.split_at(own.len().min(1));
    let (second, rest) = more.split_at(more.len().min(1));
    let (short, long) = fronts.split_at(fronts.len() - usize::from(behind && !fronts.is_empty()));
    let width = |t: Vec<u64>| t.into_iter().map(Part::Width);
    let front = |f: &[u64]| f.iter().rev().map(|&until| Part::Front(until)).collect::<Vec<_>>();
    let mut out: Vec<Part> = width(wide).collect();
    if lanes.is_some() {
        out.insert(out.len().min(1), Part::Readers);
    }
    out.extend(first.iter().map(|&t| Part::Own(t)));
    out.extend(shared.iter().map(|&t| Part::Shared(t)));
    out.extend(second.iter().map(|&t| Part::Own(t)));
    out.extend(width(narrow));
    out.extend(rest.iter().map(|&t| Part::Own(t)));
    out.push(Part::Kept);
    out.extend(front(long));
    out.push(Part::Block);
    out.extend(front(short));
    out.extend([Part::InPlace, Part::Short]);
    out.extend((!own.is_empty()).then_some(Part::Fed));
    out
}

#[cfg(test)]
mod tests {
    use super::{Part::*, *};

    #[test]
    fn what_saves_least_is_the_first_to_go() {
        // (4 and 8 lanes ask for the same)
        assert_eq!(
            order(&[64, 1, 2, 4, 8, 32, 512].into_iter().filter(|&t| t > 8).collect::<Vec<_>>(), Some([&[4, 1, 8, 2], &[2]]), &[], false),
            [Width(64), Readers, Width(512), Own(4), Shared(2), Own(1), Width(32), Own(8), Own(2), Kept, Block, InPlace, Short, Fed]
        );
        // lanes that write together
        assert_eq!(order(&[64, 32], Some([&[], &[]]), &[], false), [Width(64), Readers, Width(32), Kept, Block, InPlace, Short]);
        // one lane at 262,144 and at 1,048,576 positions
        assert_eq!(order(&[32, 64, 512], None, &[65_536], true), [Width(64), Width(512), Width(32), Kept, Front(65_536), Block, InPlace, Short]);
        assert_eq!(
            order(&[64, 128, 512], None, &[262_144, 65_536], true),
            [Width(64), Width(512), Width(128), Kept, Front(65_536), Block, Front(262_144), InPlace, Short]
        );
        // steps for the whole context that serve every position: no front has to be there
        assert_eq!(order(&[64], None, &[262_144, 65_536], false), [Width(64), Kept, Block, Front(65_536), Front(262_144), InPlace, Short]);
        assert_eq!(order(&[], None, &[], true), [Kept, Block, InPlace, Short]);
    }

    /// What loads of several lanes that draft hold with the command pages they have on the card. The shared
    /// step of 2 rows gives way to the 4 rows of a lane alone where only one of the two fits: ten lanes. The
    /// 1-row step of a lane alone goes before the 32-row tile: a step that every row of a lone reply takes,
    /// for a tile that a prompt runs once.
    #[test]
    fn loads_of_lanes_hold_what_serves_them_most() {
        // free behind the widest tile (with the shared step of 2 rows loaded), that step with its drafters,
        // the lanes' own steps of 1, 2, 4 and 8 rows, the 32-row tile, and what is loaded: the shared step,
        // the own ones and the tile
        // (a step that found no room was not measured: its pages are those of fewer lanes, scaled. In BF16
        // more than eight lanes that draft do not fit the card's memory)
        type Load = (&'static str, u32, u32, [u32; 4], u32, (bool, &'static [u64], bool));
        const MEASURED: [Load; 11] = [
            ("2 lanes of 131,072, FP8", 21_098, 1_541, [1_728, 1_962, 2_422, 3_248], 2_092, (true, &[1, 2, 4, 8], true)),
            ("2 lanes of 131,072, BF16", 21_160, 1_541, [1_376, 1_890, 2_166, 3_132], 2_142, (true, &[1, 2, 4, 8], true)),
            ("4 lanes of 98,304, FP8", 18_670, 2_190, [3_448, 3_925, 4_844, 6_448], 2_133, (true, &[1, 4, 8], true)),
            ("4 lanes of 98,304, BF16", 18_750, 2_190, [2_720, 3_772, 4_340, 6_232], 2_110, (true, &[1, 4, 8], true)),
            ("4 lanes of 262,144, FP8", 17_159, 2_190, [3_472, 3_925, 4_884, 6_448], 2_133, (true, &[1, 4, 8], true)),
            ("8 lanes of 16,384, FP8", 15_653, 3_375, [6_624, 7_850, 9_656, 12_880], 1_940, (true, &[4], true)),
            ("8 lanes of 131,072, FP8", 13_635, 3_375, [6_624, 7_850, 9_688, 12_880], 2_133, (true, &[4], true)),
            ("8 lanes of 16,384, BF16", 15_317, 3_375, [5_520, 7_544, 8_680, 12_464], 1_974, (true, &[1, 4], false)),
            ("8 lanes of 32,768, BF16", 14_970, 3_375, [5_520, 7_544, 8_376, 12_464], 1_984, (true, &[1, 4], false)),
            ("10 lanes of 8,192, FP8", 9_804, 5_796, [8_268, 9_812, 12_070, 16_100], 1_942, (false, &[4], true)),
            ("16 lanes of 4,096, FP8", 7_071, 5_796, [13_248, 15_700, 19_312, 25_760], 1_942, (true, &[], true)),
        ];
        for (load, free, shared, own, tile, holds) in MEASURED {
            let mut left = free + shared;
            let mut all = (false, vec![], false);
            for part in order(&[64, 512, 32], Some([&super::super::lanes::OWN, &[2]]), &[], false) {
                let pages = match part {
                    Own(t) => own[t.ilog2() as usize],
                    Shared(2) => shared,
                    Width(32) => tile,
                    _ => continue,
                };
                let Some(rest) = left.checked_sub(pages) else { continue };
                left = rest;
                match part {
                    Own(t) => all.1.push(t),
                    Shared(_) => all.0 = true,
                    _ => all.2 = true,
                }
            }
            all.1.sort_unstable();
            assert_eq!((all.0, &all.1[..], all.2), holds, "{load}");
        }
        // (a load of one lane has no own steps, and lanes that write together have none either)
        assert_eq!(order(&[64, 512, 32], Some([&[], &[]]), &[], false)[3], Width(32));
    }
}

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
}

/// The parts of a load with prompt tiles of `widths` rows. `own`: the steps of a lane of
/// several that writes alone, as wanted (`None`: a load of one lane). `fronts`: where the reply steps of one lane have
/// programs that end early, the longest first; `behind`: the ones for the whole context serve no position
/// before the shortest of them.
///
/// The 64-row tile comes first: every longer prompt ends on it, and a wider one speaks through its
/// drafter. Then the wider tiles, the widest first. Then the first two of `own`, for a lane that writes
/// alone with drafts and without. The 32-row tile saves less than either: it is run once a prompt.
///
/// One lane goes on with what serves every long prompt, then with what saves most of a step: the fronts
/// (the index product over a long context), the shortest first, as most replies are short, and only then
/// the steps that read in place, which save up to 3 % of a step.
// TODO(rusty-bends-overhaul): every width, own step and front of a load is in the list once, 64 rows
// before any wider tile, and the front that no other program replaces before every part a load can miss.
pub(super) fn order(widths: &[u64], own: Option<&[u64]>, fronts: &[u64], behind: bool) -> Vec<Part> {
    let mut wide = widths.to_vec();
    wide.sort_by_key(|&t| match t {
        64 => (0, 0),
        32 => (2, 0),
        t => (1, u64::MAX - t),
    });
    let narrow = wide.iter().position(|&t| t == 32).unwrap_or(wide.len());
    let narrow = wide.split_off(narrow);
    let steps = own.unwrap_or(&[]);
    let (first, rest) = steps.split_at(steps.len().min(2));
    let (short, long) = fronts.split_at(fronts.len() - usize::from(behind && !fronts.is_empty()));
    let width = |t: Vec<u64>| t.into_iter().map(Part::Width);
    let front = |f: &[u64]| f.iter().rev().map(|&until| Part::Front(until)).collect::<Vec<_>>();
    let mut out: Vec<Part> = width(wide).collect();
    if own.is_some() {
        out.insert(out.len().min(1), Part::Readers);
    }
    out.extend(first.iter().map(|&t| Part::Own(t)));
    out.extend(width(narrow));
    out.extend(rest.iter().map(|&t| Part::Own(t)));
    out.push(Part::Kept);
    out.extend(front(long));
    out.push(Part::Block);
    out.extend(front(short));
    out.extend([Part::InPlace, Part::Short]);
    out
}

#[cfg(test)]
mod tests {
    use super::{Part::*, *};

    #[test]
    fn what_saves_least_is_the_first_to_go() {
        // (4 and 8 lanes ask for the same)
        assert_eq!(
            order(&[64, 1, 2, 4, 8, 32, 512].into_iter().filter(|&t| t > 8).collect::<Vec<_>>(), Some(&[4, 1, 8, 2]), &[], false),
            [Width(64), Readers, Width(512), Own(4), Own(1), Width(32), Own(8), Own(2), Kept, Block, InPlace, Short]
        );
        // lanes that write together
        assert_eq!(order(&[64, 32], Some(&[]), &[], false), [Width(64), Readers, Width(32), Kept, Block, InPlace, Short]);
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

    /// The 1-row step of a lane alone is loaded before the 32-row tile. With the command pages of
    /// loads on the card, only eight lanes in BF16 load other parts for it than with the tile first: a step
    /// that every row of a lone reply takes, for a tile that a prompt runs once.
    #[test]
    fn one_row_before_the_narrow_tile_changes_one_load() {
        // free behind the widest tile, the lanes' own steps of 1, 2, 4 and 8 rows, the 32-row tile
        // (a step that found no room was not measured: its pages are those of half the lanes twice. In BF16
        // more than eight lanes that draft do not fit the card's memory)
        const MEASURED: [(&str, u32, [u32; 4], u32); 11] = [
            ("2 lanes of 131,072, FP8", 21_098, [1_728, 1_962, 2_422, 3_248], 2_092),
            ("2 lanes of 131,072, BF16", 21_160, [1_376, 1_890, 2_166, 3_132], 2_142),
            ("4 lanes of 98,304, FP8", 18_670, [3_448, 3_925, 4_844, 6_448], 2_133),
            ("4 lanes of 98,304, BF16", 18_750, [2_720, 3_772, 4_340, 6_232], 2_110),
            ("4 lanes of 262,144, FP8", 17_159, [3_472, 3_925, 4_884, 6_448], 2_133),
            ("8 lanes of 16,384, FP8", 15_653, [6_624, 7_850, 9_656, 12_880], 1_940),
            ("8 lanes of 131,072, FP8", 13_635, [6_624, 7_850, 9_688, 12_880], 2_133),
            ("8 lanes of 16,384, BF16", 15_317, [5_520, 7_544, 8_680, 12_464], 1_974),
            ("8 lanes of 32,768, BF16", 14_970, [5_520, 7_544, 8_376, 12_464], 1_984),
            ("16 lanes of 4,096, FP8", 7_071, [13_248, 15_700, 19_312, 25_760], 1_942),
            ("32 lanes of 4,096, FP8", 4_799, [26_496, 31_400, 38_624, 51_520], 1_942),
        ];
        let now: Vec<Part> = order(&[64, 512, 32], Some(&super::super::lanes::OWN), &[], false).into_iter().filter(|p| matches!(p, Own(_) | Width(32))).collect();
        let tile_first = [Own(4), Width(32), Own(8), Own(1), Own(2)];
        for (load, free, own, tile) in MEASURED {
            let loads = |order: &[Part]| {
                let mut left = free;
                let mut all: Vec<u64> = order
                    .iter()
                    .filter_map(|&part| {
                        let (rows, pages) = match part {
                            Own(t) => (t, own[t.ilog2() as usize]),
                            _ => (32, tile),
                        };
                        left = left.checked_sub(pages)?;
                        Some(rows)
                    })
                    .collect();
                all.sort_unstable();
                all
            };
            let (now, before) = (loads(&now), loads(&tile_first));
            if load.starts_with("8 lanes") && load.ends_with("BF16") {
                assert_eq!((now, before), (vec![1, 4], vec![4, 32]), "{load}");
            } else {
                assert_eq!(now, before, "{load}");
            }
        }
        // (a load of one lane has no own steps, and lanes that write together have none either)
        assert_eq!(order(&[64, 512, 32], Some(&[]), &[], false)[3], Width(32));
    }
}

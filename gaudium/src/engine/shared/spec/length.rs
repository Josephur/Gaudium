//! How many draft tokens a request lets a step use: the user's word on it, and what a step makes of it.
//!
//! A load has steps for a few numbers of drafts alone. A request that names another number is verified in
//! the narrowest of those steps that covers it, and the host keeps no more drafts than it named: the token
//! behind the last one is the target's own choice, so the reply is the one without drafts. No number needs
//! a program that the load has not prepared.
//!
//! Whether a number is possible, which widths it runs and how many drafts count exist in Rattle too
//! (`gaudium/rattle/rt/src/safety/draft_tokens.rt`, where they have contracts with proofs). With the feature `rattle`
//! the first two are asked there, and `GAUDIUM_RATTLE=both` compares them with the `_in_rust` functions here. Without
//! the feature, and in a process that holds a card, those answer alone.

#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
mod rattle;
#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
use asked::{allowed, chosen};
#[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
use {allowed_in_rust as allowed, chosen_in_rust as chosen};

/// The number of draft tokens a request or a served model asks for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DraftTokens {
    /// The engine chooses.
    #[default]
    Auto,
    /// No drafts.
    Off,
    /// This many in every step that has room for them.
    Fixed(u32),
    /// The engine chooses, and never more than this.
    UpTo(u32),
}

/// The largest number that can be asked for, whatever the drafter.
const LARGEST: u32 = 255;

/// Why a number of drafts is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refused {
    /// There is no drafter.
    NoDrafter,
    /// It is 0 or more than the drafter's maximum.
    OutOfRange,
}

/// Whether a drafter that verifies at most `most` drafts can do it (0: there is no drafter).
// Its twin `check` in `draft_tokens.rt` is proved: a number is taken only from 1 to the maximum, and refused otherwise,
// never lowered.
fn allowed_in_rust(wish: DraftTokens, most: u64) -> Result<(), Refused> {
    match wish {
        DraftTokens::Auto | DraftTokens::Off => Ok(()),
        DraftTokens::Fixed(_) | DraftTokens::UpTo(_) if most == 0 => Err(Refused::NoDrafter),
        DraftTokens::Fixed(n) | DraftTokens::UpTo(n) if n == 0 || u64::from(n) > most => Err(Refused::OutOfRange),
        DraftTokens::Fixed(_) | DraftTokens::UpTo(_) => Ok(()),
    }
}

/// The widest of the `loaded` widths: the most drafts a step verifies. 0 without one.
fn widest(loaded: &[u64]) -> u64 {
    loaded.iter().copied().max().unwrap_or(0)
}

/// The narrowest of the `loaded` widths with room for `n`, `None` where none has it.
// Its twin `cover` in `draft_tokens.rt` is proved: the width is a loaded one with room for n, and no loaded one with
// room is narrower. So there is one answer, whatever the order of the widths.
pub fn cover(loaded: &[u64], n: u64) -> Option<u64> {
    loaded.iter().copied().filter(|&k| k >= n).min()
}

/// The widths of the `loaded` ones that the request's steps may have, in their order: for a number `n` the narrowest
/// that covers it, and for "at most `n`" those narrower than `n` too.
// Its twin `choose` in `draft_tokens.rt` is proved: the cover is a loaded width with room for n, no loaded one with
// room is narrower, and no other width that is not below n is chosen.
fn chosen_in_rust(wish: DraftTokens, loaded: &[u64]) -> Result<Vec<u64>, Refused> {
    let (n, below) = match wish {
        DraftTokens::Auto => return Ok(loaded.to_vec()),
        DraftTokens::Off => return Ok(Vec::new()),
        DraftTokens::Fixed(n) => (u64::from(n), false),
        DraftTokens::UpTo(n) => (u64::from(n), true),
    };
    allowed_in_rust(wish, widest(loaded))?;
    let cover = cover(loaded, n).ok_or(Refused::OutOfRange)?;
    Ok(loaded.iter().copied().filter(|&k| k == cover || (below && k < n)).collect())
}

/// The decisions as `GAUDIUM_RATTLE` says: by Rattle, by Rust, or by both and compared.
#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
mod asked {
    use super::{allowed_in_rust, chosen_in_rust, rattle, DraftTokens, Refused};
    use gaudium_base::both::{self, Part, Same};

    #[track_caller]
    pub(super) fn allowed(wish: DraftTokens, most: u64) -> Result<(), Refused> {
        both::run(Part::SafetyCore, 16, || Same(allowed_in_rust(wish, most)), || Same(rattle::allowed_in_rattle(wish, most))).0
    }

    #[track_caller]
    pub(super) fn chosen(wish: DraftTokens, loaded: &[u64]) -> Result<Vec<u64>, Refused> {
        both::run(Part::SafetyCore, 8 * (1 + loaded.len()), || Same(chosen_in_rust(wish, loaded)), || Same(rattle::chosen_in_rattle(wish, loaded))).0
    }
}

impl DraftTokens {
    /// Reads `auto`, `off`, a number (0: off) or `max:` and a number.
    pub fn parse(text: &str) -> Result<Self, String> {
        let number = |s: &str| s.parse::<u32>().ok().filter(|&n| n <= LARGEST && s.bytes().all(|b| b.is_ascii_digit()));
        let found = match text {
            "auto" => Some(Self::Auto),
            "off" => Some(Self::Off),
            _ => match text.strip_prefix("max:") {
                Some(n) => number(n).filter(|&n| n > 0).map(Self::UpTo),
                None => number(text).map(|n| if n == 0 { Self::Off } else { Self::Fixed(n) }),
            },
        };
        found.ok_or_else(|| format!("{text:?} is no number of draft tokens: use \"auto\", \"off\", a number such as 3, or \"max:3\" for at most 3"))
    }

    /// Why a drafter that verifies at most `most` drafts cannot do this (0: there is no drafter).
    #[cfg_attr(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"), track_caller)]
    pub fn check(self, most: u64) -> Result<(), String> {
        allowed(self, most).map_err(|why| self.refusal(why, most))
    }

    /// What the user reads of a refusal.
    fn refusal(self, why: Refused, most: u64) -> String {
        match why {
            Refused::NoDrafter => "this model is loaded without a drafter, so it has no draft tokens to choose: only \"auto\" and \"off\" are possible".into(),
            Refused::OutOfRange => format!("{} draft tokens are not possible: the drafter of this model takes 1 to {most} (or \"auto\", \"off\")", self.most()),
        }
    }

    /// The most drafts of a step that may count.
    pub fn most(self) -> usize {
        match self {
            Self::Auto => usize::MAX,
            Self::Off => 0,
            Self::Fixed(n) | Self::UpTo(n) => n as usize,
        }
    }

    /// Whether some of `drafts` drafts are more than the request takes.
    pub fn cuts(self, drafts: usize) -> bool {
        drafts > self.most()
    }

    /// The drafts of a step that count.
    // Its twin `kept` in `draft_tokens.rt` is proved: no more than were named, no more than are at hand, and so no more
    // than the step is wide. "Off" keeps none, "auto" all.
    pub fn keep<T>(self, drafts: &[T]) -> &[T] {
        &drafts[..drafts.len().min(self.most())]
    }

    /// The widths of the `loaded` ones that the request's steps may have, in their order.
    #[cfg_attr(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"), track_caller)]
    pub fn widths(self, loaded: &[u64]) -> Result<Vec<u64>, String> {
        chosen(self, loaded).map_err(|why| self.refusal(why, widest(loaded)))
    }

    /// One word for a worker's link.
    pub(in crate::engine) fn word(self) -> u64 {
        match self {
            Self::Auto => 0,
            Self::Off => 1 << 32,
            Self::Fixed(n) => (2 << 32) | u64::from(n),
            Self::UpTo(n) => (3 << 32) | u64::from(n),
        }
    }

    pub(in crate::engine) fn of_word(word: u64) -> Option<Self> {
        let n = u32::try_from(word & 0xffff_ffff).ok().filter(|&n| n <= LARGEST)?;
        match (word >> 32, n) {
            (0, 0) => Some(Self::Auto),
            (1, 0) => Some(Self::Off),
            (2, 1..) => Some(Self::Fixed(n)),
            (3, 1..) => Some(Self::UpTo(n)),
            _ => None,
        }
    }
}

impl std::fmt::Display for DraftTokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Off => f.write_str("off"),
            Self::Fixed(n) => write!(f, "{n}"),
            Self::UpTo(n) => write!(f, "max:{n}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_wish_reads_back_and_crosses_a_link() {
        for (text, want) in [("auto", DraftTokens::Auto), ("off", DraftTokens::Off), ("3", DraftTokens::Fixed(3)), ("max:7", DraftTokens::UpTo(7))] {
            assert_eq!(DraftTokens::parse(text), Ok(want));
            assert_eq!(want.to_string(), text);
            assert_eq!(DraftTokens::of_word(want.word()), Some(want));
        }
        assert_eq!(DraftTokens::parse("0"), Ok(DraftTokens::Off));
        for bad in ["", "-1", "+3", " 3", "3.5", "max:", "max:0", "max:+2", "Auto", "256", "99999999999"] {
            assert!(DraftTokens::parse(bad).is_err(), "{bad:?}");
        }
        for word in [1, 3, (1 << 32) | 1, 2 << 32, 3 << 32, 4 << 32, (2 << 32) | 256, u64::MAX] {
            assert_eq!(DraftTokens::of_word(word), None, "{word:#x}");
        }
    }

    #[test]
    fn a_number_runs_in_the_narrowest_step_that_covers_it() {
        let sets: [&[u64]; 6] = [&[15], &[7, 3, 1], &[1, 3, 7], &[15, 7], &[15, 7, 6, 3], &[3]];
        for loaded in sets {
            let most = *loaded.iter().max().unwrap();
            assert_eq!(DraftTokens::Auto.widths(loaded).unwrap(), loaded);
            assert!(DraftTokens::Off.widths(loaded).unwrap().is_empty());
            for n in 1..=most as u32 {
                let cover = *loaded.iter().filter(|&&k| k >= u64::from(n)).min().unwrap();
                assert_eq!(DraftTokens::Fixed(n).widths(loaded).unwrap(), [cover], "{loaded:?} {n}");
                let set = DraftTokens::UpTo(n).widths(loaded).unwrap();
                assert!(set.contains(&cover) && set.iter().all(|k| loaded.contains(k) && (*k == cover || *k < u64::from(n))), "{loaded:?} {n}");
                assert!(loaded.iter().all(|k| *k >= u64::from(n) || set.contains(k)));
            }
            for wish in [DraftTokens::Fixed(most as u32 + 1), DraftTokens::UpTo(most as u32 + 1), DraftTokens::Fixed(0)] {
                assert!(wish.widths(loaded).unwrap_err().contains(&format!("1 to {most}")));
            }
        }
        assert!(DraftTokens::Fixed(1).widths(&[]).unwrap_err().contains("without a drafter"));
        assert!(DraftTokens::Off.check(0).is_ok() && DraftTokens::Auto.check(0).is_ok());
    }

    #[test]
    fn no_more_drafts_count_than_were_named() {
        let drafts = [1, 2, 3];
        assert_eq!(DraftTokens::Auto.keep(&drafts), drafts);
        assert_eq!(DraftTokens::UpTo(2).keep(&drafts), [1, 2]);
        assert_eq!(DraftTokens::Fixed(5).keep(&drafts), drafts);
        assert!(DraftTokens::Off.keep(&drafts).is_empty());
        assert!(DraftTokens::Fixed(2).cuts(3) && !DraftTokens::Fixed(3).cuts(3) && !DraftTokens::Auto.cuts(3));
    }

    /// Widths at the limits, in no order, some of them twice, with every kind of wish: the promises of
    /// `draft_tokens.rt`, asked of the functions that the engine calls.
    #[test]
    fn every_choice_is_loaded_narrowest_and_never_lowered() {
        let few = [0, 1, 2, 3, 7, 15, 254, 255, 256, u64::from(u32::MAX), u64::MAX];
        let mut sets = vec![vec![], vec![3, 3], vec![15, 1, 7, 1, 15]];
        for a in few {
            sets.push(vec![a]);
            for b in few {
                sets.extend([vec![a, b], vec![b, 7, a], vec![7, b, a, b]]);
            }
        }
        let (mut taken, mut refused) = (0, 0);
        for loaded in &sets {
            let most = loaded.iter().copied().max().unwrap_or(0);
            assert_eq!(DraftTokens::Auto.widths(loaded).as_ref(), Ok(loaded));
            assert_eq!(DraftTokens::Off.widths(loaded), Ok(vec![]));
            for n in [0, 1, 2, 3, 4, 7, 8, 15, 16, 254, 255, 256, u32::MAX - 1, u32::MAX] {
                let wide = u64::from(n);
                for (wish, below) in [(DraftTokens::Fixed(n), false), (DraftTokens::UpTo(n), true)] {
                    let got = wish.widths(loaded);
                    assert_eq!(got.as_ref().err(), wish.check(most).as_ref().err(), "{loaded:?} {wish}");
                    if n == 0 || wide > most {
                        let why = got.unwrap_err();
                        assert!(why.contains(&if most == 0 { "without a drafter".into() } else { format!("{n} draft tokens are not possible: the drafter of this model takes 1 to {most} ") }), "{why}");
                        refused += 1;
                        continue;
                    }
                    let got = got.unwrap();
                    let cover = *got.iter().filter(|&&k| k >= wide).min().expect("a width with room");
                    assert!(loaded.iter().all(|&k| k < wide || k >= cover), "{loaded:?} {wish}: {got:?}");
                    let want: Vec<u64> = loaded.iter().copied().filter(|&k| k == cover || (below && k < wide)).collect();
                    assert_eq!(got, want, "{loaded:?} {wish}");
                    taken += 1;
                }
            }
        }
        assert!(taken > 1000 && refused > 1000, "{taken} taken, {refused} refused");
    }

    #[test]
    fn kept_drafts_fit_the_number_the_step_and_what_is_at_hand() {
        let drafts = [0u8; 300];
        for at_hand in [0, 1, 2, 3, 7, 15, 254, 255, 256, 300] {
            let given = &drafts[..at_hand];
            assert_eq!(DraftTokens::Auto.keep(given).len(), at_hand);
            assert_eq!(DraftTokens::Off.keep(given).len(), 0);
            for n in [0, 1, 2, 3, 7, 14, 15, 16, 255, u32::MAX] {
                for wish in [DraftTokens::Fixed(n), DraftTokens::UpTo(n)] {
                    assert_eq!(wish.keep(given).len(), at_hand.min(n as usize));
                    assert_eq!(wish.cuts(at_hand), at_hand > n as usize);
                }
            }
        }
    }

    /// Every decision asked of both languages, whatever `GAUDIUM_RATTLE` says: sets of widths in any order with numbers
    /// at them, beside them and at the limits.
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn rust_and_rattle_choose_alike() {
        use gaudium_base::both::{self, Dice, Part, Same};
        // (a slice as long as any, of nothing)
        const NO_BYTES: &[()] = &[(); usize::MAX];
        let mut dice = Dice(1259);
        let mut seen = [0u32; 6];
        for _ in 0..200_000 {
            let mut loaded: Vec<u64> = (0..dice.below(7))
                .map(|_| match dice.below(8) {
                    0 => [0, 254, 255, 256, u64::from(u32::MAX), 1 << 32, u64::MAX - 1, u64::MAX][dice.below(8)],
                    1 => dice.next() >> dice.below(64),
                    _ => dice.below(18) as u64,
                })
                .collect();
            if !loaded.is_empty() && dice.below(4) == 0 {
                loaded.push(loaded[dice.below(loaded.len())]);
            }
            if dice.below(8) == 0 {
                // (the rows of the expert passes, of which a drafting step takes the narrowest with room)
                loaded = crate::engine::direct_experts::pieces::WIDTHS.to_vec();
            }
            let near = if loaded.is_empty() { 1 } else { loaded[dice.below(loaded.len())] };
            let n = match dice.below(6) {
                0 => near as u32,
                1 => (near as u32).wrapping_add(1),
                2 => (near as u32).wrapping_sub(1),
                3 => [0, 1, LARGEST, LARGEST + 1, u32::MAX - 1, u32::MAX][dice.below(6)],
                _ => dice.below(18) as u32,
            };
            let kind = dice.below(4);
            let wish = [DraftTokens::Auto, DraftTokens::Off, DraftTokens::Fixed(n), DraftTokens::UpTo(n)][kind];
            let most = if dice.below(2) == 0 { widest(&loaded) } else { near };
            let same = |same: bool| assert!(same, "{wish:?} of {loaded:?}, at most {most}");
            same(both::compare(Part::SafetyCore, 16, || Same(allowed_in_rust(wish, most)), || Same(rattle::allowed_in_rattle(wish, most))).1);
            let (got, alike) = both::compare(Part::SafetyCore, 8 * (1 + loaded.len()), || Same(chosen_in_rust(wish, &loaded)), || Same(rattle::chosen_in_rattle(wish, &loaded)));
            same(alike);
            let at_hand = if dice.below(4) == 0 { usize::MAX - dice.below(3) } else { dice.below(20) };
            same(both::compare(Part::SafetyCore, 16, || Same((wish.most(), wish.keep(&NO_BYTES[..at_hand]).len())), || Same(rattle::kept_in_rattle(wish, at_hand))).1);
            // the cover that Rattle names is a loaded width at its place, and what Rust runs
            let cover = rattle::cover_in_rattle(wish, &loaded);
            assert_eq!(cover.is_some(), kind >= 2 && got.0.is_ok());
            assert!(kind < 2 || n == 0 || cover.map(|c| c.1) == super::cover(&loaded, n.into()), "{wish:?} of {loaded:?}");
            if let (Some((at, width)), Ok(runs)) = (cover, &got.0) {
                assert!(loaded[at] == width && width >= u64::from(n) && runs.contains(&width), "{wish:?} of {loaded:?}");
                assert_eq!(runs.iter().copied().filter(|&k| k >= u64::from(n)).min(), Some(width));
            }
            seen[match got.0 {
                Ok(_) => kind,
                Err(Refused::NoDrafter) => 4,
                Err(Refused::OutOfRange) => 5,
            }] += 1;
        }
        assert!(seen.iter().all(|&n| n > 5_000), "auto, off, fixed, up to, no drafter, out of range: {seen:?}");
    }
}

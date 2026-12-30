//! How many draft tokens a request lets a step use: the user's word on it, and what a step makes of it.
//!
//! A load has steps for a few numbers of drafts alone. A request that names another number is verified in
//! the narrowest of those steps that covers it, and the host keeps no more drafts than it named: the token
//! behind the last one is the target's own choice, so the reply is the one without drafts. No number needs
//! a program that the load has not prepared.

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

/// The widths a request that asks for `n` drafts runs, of the `loaded` ones: the narrowest that covers `n`,
/// and with `below` those narrower than `n` too. `None`: `n` is 0 or more than the widest.
// TODO(rusty-bends-overhaul): every width returned is a loaded one, one of them covers n, and no other one
// is wider than n.
fn covering(loaded: &[u64], n: u64, below: bool) -> Option<Vec<u64>> {
    let cover = loaded.iter().copied().filter(|&k| n > 0 && k >= n).min()?;
    Some(loaded.iter().copied().filter(|&k| k == cover || (below && k < n)).collect())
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
    pub fn check(self, most: u64) -> Result<(), String> {
        match self {
            Self::Auto | Self::Off => Ok(()),
            Self::Fixed(_) | Self::UpTo(_) if most == 0 => Err("this model is loaded without a drafter, so it has no draft tokens to choose: only \"auto\" and \"off\" are possible".into()),
            Self::Fixed(n) | Self::UpTo(n) if n == 0 || u64::from(n) > most => {
                Err(format!("{n} draft tokens are not possible: the drafter of this model takes 1 to {most} (or \"auto\", \"off\")"))
            }
            Self::Fixed(_) | Self::UpTo(_) => Ok(()),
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
    pub fn keep<T>(self, drafts: &[T]) -> &[T] {
        &drafts[..drafts.len().min(self.most())]
    }

    /// The widths of the `loaded` ones that the request's steps may have, in their order.
    pub fn widths(self, loaded: &[u64]) -> Result<Vec<u64>, String> {
        let (n, below) = match self {
            Self::Auto => return Ok(loaded.to_vec()),
            Self::Off => return Ok(Vec::new()),
            Self::Fixed(n) => (n, false),
            Self::UpTo(n) => (n, true),
        };
        self.check(loaded.iter().copied().max().unwrap_or(0))?;
        covering(loaded, n.into(), below).ok_or_else(|| format!("no step of this model verifies {n} drafts"))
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
}

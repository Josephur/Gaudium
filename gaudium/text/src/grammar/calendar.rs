//! The quoted RFC 3339 subset used for schema-constrained generation. Emit
//! seconds 00..59, an optional fraction and a mandatory zone on every time.

use super::{Frame, DONE};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Calendar {
    Date,
    Time,
    DateTime,
}

/// Two-digit hours 00..23.
macro_rules! hour {
    () => {
        "([01][0-9]|2[0-3])"
    };
}
/// A date: four-digit year, month 01..12, day 01 to the month's last (February 29 only in a
/// Gregorian leap year: a multiple of 4 that is not a century, or a multiple of 400).
macro_rules! date {
    () => {
        concat!(
            "([0-9]{4}-(0[13578]|1[02])-(0[1-9]|[12][0-9]|3[01])",
            "|[0-9]{4}-(0[469]|11)-(0[1-9]|[12][0-9]|30)",
            "|[0-9]{4}-02-(0[1-9]|1[0-9]|2[0-8])",
            "|([0-9]{2}(0[48]|[2468][048]|[13579][26])|([02468][048]|[13579][26])00)-02-29)"
        )
    };
}
/// A time: seconds 00..59, an optional fraction and a mandatory zone.
macro_rules! time {
    () => {
        concat!(hour!(), ":[0-5][0-9]:[0-5][0-9](\\.[0-9]+)?([Zz]|[+-]", hour!(), ":[0-5][0-9])")
    };
}

impl Calendar {
    /// The value this format admits as a `pattern` ([`super::regex`]): what [`Calendar::step`]
    /// admits between the quotes. A calendar format beside length bounds or `pattern` is compiled
    /// into the string's one automaton with them.
    pub(super) fn pattern(self) -> &'static str {
        super::in_both!(0, self.pattern_in_rust(), gaudium_rattle::grammar::calendar::format(self.name()).map_or("", |f| f.1))
    }

    /// The calendar format of this name.
    pub(super) fn named(name: &str) -> Option<Self> {
        [Self::Date, Self::Time, Self::DateTime].into_iter().find(|c| c.name() == name)
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Date => "date",
            Self::Time => "time",
            Self::DateTime => "date-time",
        }
    }

    pub(super) fn pattern_in_rust(self) -> &'static str {
        match self {
            Self::Date => concat!("^", date!(), "$"),
            Self::Time => concat!("^", time!(), "$"),
            Self::DateTime => concat!("^", date!(), "[Tt]", time!(), "$"),
        }
    }

    // Before the month, x holds the year. Then y holds the leap flag, and
    // finally the last day of this month. Reject impossible prefixes early.
    pub(super) fn step(self, mut f: Frame, b: u8) -> Option<Frame> {
        let digit = b.wrapping_sub(b'0') as u32;
        let hour = |tens| digit <= if tens == 2 { 3 } else { 9 };
        f.ph = match f.ph {
            0 if b == b'"' => {
                if self == Self::Time {
                    12
                } else {
                    1
                }
            }
            1..=4 if digit <= 9 => {
                f.x = f.x * 10 + digit;
                f.ph + 1
            }
            5 if b == b'-' => {
                f.y = u32::from(f.x % 4 == 0 && (f.x % 100 != 0 || f.x % 400 == 0));
                6
            }
            6 if digit <= 1 => {
                f.x = digit;
                7
            }
            7 if digit <= 9 => {
                f.y = match f.x * 10 + digit {
                    2 => 28 + f.y,
                    4 | 6 | 9 | 11 => 30,
                    1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
                    _ => return None,
                };
                8
            }
            8 if b == b'-' => 9,
            9 if digit * 10 <= f.y => {
                f.x = digit;
                10
            }
            10 if digit <= 9 && (1..=f.y).contains(&(f.x * 10 + digit)) => 11,
            11 if self == Self::Date && b == b'"' => DONE,
            11 if self == Self::DateTime && matches!(b, b'T' | b't') => 12,
            // HH:MM:SS then optional fractional seconds, Z or +/-HH:MM.
            12 | 23 if digit <= 2 => {
                f.x = digit;
                f.ph + 1
            }
            13 | 24 if hour(f.x) => f.ph + 1,
            14 | 17 | 25 if b == b':' => f.ph + 1,
            15 | 18 | 26 if digit <= 5 => f.ph + 1,
            16 | 19 | 27 if digit <= 9 => f.ph + 1,
            20 if b == b'.' => 21,
            21 | 22 if digit <= 9 => 22,
            20 | 22 if matches!(b, b'Z' | b'z') => 28,
            20 | 22 if matches!(b, b'+' | b'-') => 23,
            28 if b == b'"' => DONE,
            _ => return None,
        };
        Some(f)
    }
}

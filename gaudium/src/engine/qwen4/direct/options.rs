//! Opt-in execution choices for the standalone BF16 decoder. The staged
//! MME image selects the command-fetch order independently of the reader.

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum Reader {
    #[default]
    Compact,
    G2r1Parallel,
    G2r1Reports,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum Schedule {
    #[default]
    Windowed,
    Fused,
    TpcTrains,
    Independent,
}

/// A missing G2R1 selector keeps the original digest and capability gate.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Options {
    pub(super) reader: Reader,
    pub(super) schedule: Schedule,
}

impl Options {
    pub fn parse(g2r1: Option<&str>, plan: Option<&str>) -> std::result::Result<Self, String> {
        let reader = match g2r1 {
            None => Reader::Compact,
            Some("parallel") => Reader::G2r1Parallel,
            Some("reports") => Reader::G2r1Reports,
            Some(_) => return Err("--q4-direct-g2r1 needs parallel or reports".into()),
        };
        let schedule = match plan {
            None | Some("windowed") => Schedule::Windowed,
            Some("fused") => Schedule::Fused,
            Some("tpc-trains") => Schedule::TpcTrains,
            Some("independent") => Schedule::Independent,
            Some(_) => {
                return Err(
                    "--q4-direct-plan needs windowed, fused, tpc-trains or independent".into(),
                )
            }
        };
        Ok(Self { reader, schedule })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_open_and_schedule_are_the_defaults() {
        assert_eq!(Options::parse(None, None).unwrap(), Options::default());
        for (value, schedule) in [
            ("windowed", Schedule::Windowed),
            ("fused", Schedule::Fused),
            ("tpc-trains", Schedule::TpcTrains),
            ("independent", Schedule::Independent),
        ] {
            for (reader_arg, reader) in [
                (None, Reader::Compact),
                (Some("parallel"), Reader::G2r1Parallel),
                (Some("reports"), Reader::G2r1Reports),
            ] {
                assert_eq!(
                    Options::parse(reader_arg, Some(value)).unwrap(),
                    Options { reader, schedule }
                );
            }
        }
        for bad in ["", "auto", "0x3ff", "reports,parallel", "g2r1"] {
            assert!(Options::parse(Some(bad), None).is_err());
            assert!(Options::parse(None, Some(bad)).is_err());
        }
    }
}

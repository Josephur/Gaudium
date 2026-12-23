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
    /// One program per predicted token on the mixed pipeline.
    Token,
}

/// A missing G2R1 selector keeps the original digest and capability gate.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Options {
    pub(super) reader: Reader,
    pub(super) schedule: Schedule,
}

impl Options {
    /// One program per predicted token with completion reports: the block verifiers' settings,
    /// and those of a load that chooses none.
    pub const TOKEN: Self = Self { reader: Reader::G2r1Reports, schedule: Schedule::Token };

    /// The settings a command line asks for. Without a selector: [`Self::TOKEN`], or for a run of
    /// a `diagnostic` option the ones [`Self::parse`] gives it.
    pub fn choose(g2r1: Option<&str>, plan: Option<&str>, diagnostic: bool) -> std::result::Result<Self, String> {
        match (g2r1, plan) {
            (None, None) if !diagnostic => Ok(Self::TOKEN),
            _ => Self::parse(g2r1, plan),
        }
    }

    /// Only the measured multi-window schedules benefit from pacing the
    /// original command images. Leave the single token program unchanged.
    pub(super) fn streamed(self) -> bool {
        self.reader == Reader::G2r1Reports
            && matches!(self.schedule, Schedule::Windowed | Schedule::TpcTrains)
    }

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
            Some("token") => Schedule::Token,
            Some(_) => {
                return Err(
                    "--q4-direct-plan needs windowed, fused, tpc-trains, independent or token"
                        .into(),
                )
            }
        };
        // TODO(rusty-bends-overhaul): The token program is only admitted with
        // per-window completion reports from both MME cores.
        if schedule == Schedule::Token && reader != Reader::G2r1Reports {
            return Err("--q4-direct-plan token needs --q4-direct-g2r1 reports".into());
        }
        Ok(Self { reader, schedule })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_qualified_multi_window_schedules_stream() {
        for reader in [None, Some("parallel"), Some("reports")] {
            for schedule in ["windowed", "fused", "tpc-trains", "independent"] {
                let options = Options::parse(reader, Some(schedule)).unwrap();
                assert_eq!(
                    options.streamed(),
                    reader == Some("reports") && matches!(schedule, "windowed" | "tpc-trains")
                );
            }
        }
        assert!(Options::parse(Some("reports"), None).unwrap().streamed());
        assert!(!Options::parse(Some("reports"), Some("token")).unwrap().streamed());
    }

    #[test]
    fn a_load_that_chooses_nothing_gets_the_token_program() {
        assert_eq!(Options::choose(None, None, false).unwrap(), Options::TOKEN);
        assert_eq!(Options::parse(Some("reports"), Some("token")).unwrap(), Options::TOKEN);
        // a capture or a profile keeps the schedule it had
        assert_eq!(Options::choose(None, None, true).unwrap(), Options::default());
        for (reader, plan) in [(Some("reports"), None), (None, Some("fused")), (Some("reports"), Some("token"))] {
            assert_eq!(Options::choose(reader, plan, false), Options::parse(reader, plan));
        }
        assert!(Options::choose(None, Some("token"), false).is_err());
    }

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
        assert_eq!(
            Options::parse(Some("reports"), Some("token")).unwrap(),
            Options {
                reader: Reader::G2r1Reports,
                schedule: Schedule::Token
            }
        );
        for reader in [None, Some("parallel")] {
            assert!(Options::parse(reader, Some("token")).is_err());
        }
        for bad in ["", "auto", "0x3ff", "reports,parallel", "g2r1"] {
            assert!(Options::parse(Some(bad), None).is_err());
            assert!(Options::parse(None, Some(bad)).is_err());
        }
    }
}

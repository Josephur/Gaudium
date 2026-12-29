//! Opt-in execution choices for the standalone BF16 decoder. The staged
//! MME image selects the command-fetch order independently of the reader.

pub(super) use crate::engine::shared::nic_profile::Reader;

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

    /// Resolve `--q4-direct-g2r1` and `--q4-direct-plan` for a routed Qwen4 Direct alias
    /// with `lanes` parallel lanes.
    ///
    /// Always parses explicit selectors via [`Self::choose`] first so invalid values and
    /// incomplete combinations report their parse error instead of being swallowed.
    /// Single-lane aliases accept `(None, None)` or `(Some("reports"), Some("token"))`
    /// ([`Self::TOKEN`]); multi-lane batch aliases (`lanes > 1`) do not consume either
    /// flag and accept only `(None, None)`.
    // TODO(rusty-bends-overhaul): a routed alias never accepts a reader or schedule its worker
    // cannot consume, and explicit selectors are parsed before lane-count checks.
    pub fn routed(
        g2r1: Option<&str>,
        plan: Option<&str>,
        lanes: u64,
    ) -> std::result::Result<Option<Self>, String> {
        let chosen = Self::choose(g2r1, plan, false)?;
        let explicit = g2r1.is_some() || plan.is_some();
        if lanes > 1 {
            if explicit {
                return Err(
                    "Qwen4 Direct batch (--parallel > 1) does not support --q4-direct-g2r1 or --q4-direct-plan; omit both for multi-lane aliases"
                        .into(),
                );
            }
            return Ok(None);
        }
        if chosen != Self::TOKEN {
            return Err(
                "--q4-direct-model (1-lane) runs with --q4-direct-g2r1 reports and --q4-direct-plan token only"
                    .into(),
            );
        }
        Ok(Some(chosen))
    }

    /// Checks, without a card, that the open of a load with these options and without a staged profile takes
    /// the images this process was started on.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn check_images(self) -> std::result::Result<(), String> {
        self.reader.preflight()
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

    #[test]
    fn routed_resolution_enforces_lane_support_without_swallowing_parse_errors() {
        assert_eq!(Options::routed(None, None, 1), Ok(Some(Options::TOKEN)));
        assert_eq!(
            Options::routed(Some("reports"), Some("token"), 1),
            Ok(Some(Options::TOKEN))
        );
        for lanes in [2, 4, 64] {
            assert_eq!(Options::routed(None, None, lanes), Ok(None));
            let err = Options::routed(Some("reports"), Some("token"), lanes).unwrap_err();
            assert!(err.contains("Qwen4 Direct batch") && err.contains("--q4-direct-plan"), "{err}");
        }
        // Parse errors and incomplete combinations are preserved on every lane count.
        for lanes in [1, 2, 16] {
            assert!(Options::routed(Some("bogus"), None, lanes)
                .unwrap_err()
                .contains("--q4-direct-g2r1 needs parallel or reports"));
            assert!(Options::routed(None, Some("bogus"), lanes)
                .unwrap_err()
                .contains("--q4-direct-plan needs"));
            assert!(Options::routed(None, Some("token"), lanes)
                .unwrap_err()
                .contains("--q4-direct-plan token needs --q4-direct-g2r1 reports"));
            assert!(Options::routed(Some("parallel"), Some("token"), lanes)
                .unwrap_err()
                .contains("--q4-direct-plan token needs --q4-direct-g2r1 reports"));
            for (reader, plan) in [
                (Some("reports"), None),
                (Some("parallel"), None),
                (None, Some("windowed")),
                (Some("reports"), Some("windowed")),
                (Some("reports"), Some("fused")),
                (Some("parallel"), Some("tpc-trains")),
                (None, Some("independent")),
            ] {
                let err = Options::routed(reader, plan, lanes).unwrap_err();
                if lanes > 1 {
                    assert!(err.contains("Qwen4 Direct batch"), "lanes={lanes} {reader:?} {plan:?}: {err}");
                } else {
                    assert!(err.contains("(1-lane)"), "lanes={lanes} {reader:?} {plan:?}: {err}");
                }
            }
        }
    }
}

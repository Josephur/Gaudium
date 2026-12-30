//! The counters of the matrix engines, sent by their firmware behind every program of a session that
//! routes experts. The host's own reads of them cost about as much as a short program.
//!
//! An engine that owes a report may still write it, so nothing may be sent to the card before it has.
//! The SDK then refuses all work, the request ends with its error, and the owner closes here: with a
//! last look for the report. A session whose report came late is still taken down in order. One whose
//! report never came holds the card until this process ends. Either way the card stays closed.
use super::Result;
use crate::engine::shared::lease::Lease;
use g2cf_exec::runtime::dag::{DagSession, MME_REPORT_LIMIT};
use std::time::{Duration, Instant};

/// How long an owner that closes looks for a report that is late.
const LAST_LOOK: Duration = Duration::from_secs(5);

/// The reports a session keeps back: 512 for each of the 1,048,576 steps of the longest request, for the
/// owners that ask only before a request. The others ask before every step of their lanes.
const SPARE: u32 = 1 << 29;

/// `0`: the host reads the counters itself, on Qwen3.6 and Inkling 2.
pub(crate) const ENV: &str = "GAUDIUM_DIRECT_MME_REPORTS";

fn wanted(value: Option<&str>) -> bool {
    value != Some("0")
}

/// What this module asks of a session. The tests have one whose engines answer late, or never.
pub(crate) trait Reporting {
    fn limit(&mut self, longest: Duration) -> Result<()>;
    fn report(&mut self, on: bool) -> Result<()>;
    fn left(&self) -> Option<u32>;
    /// The report an engine still owes.
    fn owed(&mut self) -> Option<String>;
    fn end(self) -> Result<()>;
}

impl Reporting for DagSession {
    fn limit(&mut self, longest: Duration) -> Result<()> {
        self.set_mme_report_limit(longest)
    }

    fn report(&mut self, on: bool) -> Result<()> {
        self.set_mme_completion_reports(on)
    }

    fn left(&self) -> Option<u32> {
        self.mme_reports_left()
    }

    fn owed(&mut self) -> Option<String> {
        self.pending_mme_report().map(|p| p.to_string())
    }

    fn end(self) -> Result<()> {
        self.close()
    }
}

/// Whether the reports of a session are on, and the requests still to be asked for that.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counters(bool);

impl Counters {
    /// As [`Self::start`] for an owner without a choice of its own, unless [`ENV`] says no.
    pub(crate) fn begin(s: &mut DagSession, lease: &Lease) -> Result<Self> {
        let on = if wanted(std::env::var(ENV).ok().as_deref()) { Self::start(s, || Ok(lease.before_program()?))? } else { Self::default() };
        eprintln!("[gaudium] Direct-SCAL: the {} the matrix engines' counters after each program", if on.0 { "firmware sends" } else { "host reads" });
        Ok(on)
    }

    /// Switches the reports of `s` on. The first one is asked for here, behind `granted`.
    // TODO(rusty-bends-overhaul): the first report has the same limit as every later one, and is asked
    // for only while this process holds the grant of the card.
    pub(crate) fn start(s: &mut impl Reporting, granted: impl FnOnce() -> Result<()>) -> Result<Self> {
        s.limit(MME_REPORT_LIMIT)?;
        granted()?;
        s.report(true)?;
        Ok(Self(true))
    }

    /// Between two programs, before a step or a request: the host reads the counters itself from here on
    /// where the session's reports might not last. Their numbers never start again. This sends nothing to
    /// the card.
    // TODO(rusty-bends-overhaul): no step and no request starts with fewer than SPARE reports left.
    pub(crate) fn before_step(&mut self, s: &mut impl Reporting) -> Result<()> {
        let left = s.left().unwrap_or(0);
        if self.0 && left < SPARE {
            s.report(false)?;
            self.0 = false;
            crate::log_behind!("[gaudium] Direct-SCAL: {left} reports of the matrix engines are left in this session: the host reads their counters from here on, until the model is loaded again");
        }
        Ok(())
    }
}

/// What [`last_look`] found: a report that an engine owed.
#[must_use]
pub(crate) struct Looked(Option<String>);

/// Where an engine of `s` still owes a report, looks for it, at most [`LAST_LOOK`] long. The owner asks
/// before anything else of its own reaches the card, the readers of its displays too.
// TODO(rusty-bends-overhaul): an owner waits for a missing report for a limited time only.
pub(crate) fn last_look(s: &mut impl Reporting) -> Looked {
    look_within(s, LAST_LOOK)
}

pub(crate) fn look_within(s: &mut impl Reporting, longest: Duration) -> Looked {
    let missing = s.owed();
    if let Some(missing) = &missing {
        let start = Instant::now();
        eprintln!("[gaudium] Direct-SCAL: {missing}; looking for it for {longest:?} before the close");
        let came = loop {
            if s.owed().is_none() {
                break "it came";
            }
            if start.elapsed() >= longest {
                break "it did not come: the card stays held until this process ends";
            }
            std::thread::sleep(Duration::from_millis(1));
        };
        eprintln!("[gaudium] Direct-SCAL: {came} ({:?} later)", start.elapsed());
    }
    Looked(missing)
}

/// Closes `s` behind its last look. An error if a report was still missing at that look, even one that
/// came during it. (One that came before is as good as any: the session closes in order, and the error of
/// the program it belongs to tells what follows: behind the first one the load has failed.)
// TODO(rusty-bends-overhaul): a session whose engines owe a report at its last look is never closed
// without an error.
pub(crate) fn end(s: impl Reporting, looked: Looked) -> Result<()> {
    s.end()?;
    looked.0.map_or(Ok(()), |missing| Err(format!("{missing} (it came later)").into()))
}

/// Both, for an owner with nothing else on the card.
pub(crate) fn close(mut s: impl Reporting) -> Result<()> {
    let looked = last_look(&mut s);
    end(s, looked)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A session in memory. It notes what it is asked, and its engines answer after `late` looks.
    #[derive(Default)]
    pub(crate) struct Fake<'a> {
        asked: Option<&'a std::cell::RefCell<Vec<String>>>,
        left: Option<u32>,
        late: usize,
    }

    impl Fake<'_> {
        /// One whose engines never answer.
        pub(crate) fn silent() -> Self {
            Self { late: usize::MAX, ..Self::default() }
        }

        fn note(&self, what: impl Into<String>) {
            if let Some(a) = self.asked {
                a.borrow_mut().push(what.into());
            }
        }
    }

    impl Reporting for Fake<'_> {
        fn limit(&mut self, longest: Duration) -> Result<()> {
            self.note(format!("limit {longest:?}"));
            Ok(())
        }

        fn report(&mut self, on: bool) -> Result<()> {
            self.note(if on { "on" } else { "off" });
            if on && self.late > 0 { Err("a report is missing".into()) } else { Ok(()) }
        }

        fn left(&self) -> Option<u32> {
            self.left
        }

        fn owed(&mut self) -> Option<String> {
            self.late = self.late.checked_sub(1)?;
            Some("a report is missing".into())
        }

        fn end(self) -> Result<()> {
            self.note("end");
            if self.late > 0 { Err("a report is missing".into()) } else { Ok(()) }
        }
    }

    #[test]
    fn the_first_report_has_the_limit_and_the_grant() {
        let asked = Default::default();
        let mut s = Fake { asked: Some(&asked), ..Fake::default() };
        let granted = |ok: bool| if ok { asked.borrow_mut().push("grant".into()); Ok(()) } else { Err("no grant".into()) };
        assert_eq!(Counters::start(&mut s, || granted(true)).unwrap(), Counters(true));
        assert_eq!(*asked.borrow(), ["limit 2s", "grant", "on"]);
        asked.borrow_mut().clear();
        assert!(Counters::start(&mut s, || granted(false)).is_err());
        assert_eq!(*asked.borrow(), ["limit 2s"], "no report is asked for without the grant");
    }

    #[test]
    fn the_host_reads_again_well_before_the_reports_run_out() {
        let asked = Default::default();
        let mut s = Fake { asked: Some(&asked), left: Some(SPARE), ..Fake::default() };
        let mut on = Counters(true);
        on.before_step(&mut s).unwrap();
        assert!(on.0 && asked.borrow().is_empty(), "enough are left");
        s.left = Some(SPARE - 1);
        for _ in 0..2 {
            on.before_step(&mut s).unwrap();
            assert_eq!((on.0, asked.borrow().as_slice()), (false, ["off".to_string()].as_slice()), "once");
        }
        // a session that never had them is left alone
        let mut off = Counters::default();
        off.before_step(&mut Fake::default()).unwrap();
        assert!([None, Some("1"), Some("")].map(wanted) == [true; 3] && !wanted(Some("0")));
    }

    #[test]
    fn an_owner_looks_for_a_missing_report_and_never_closes_well_behind_one() {
        let asked = Default::default();
        let closed = |late, longest| {
            let mut s = Fake { asked: Some(&asked), late, ..Fake::default() };
            let looked = look_within(&mut s, longest);
            let r = end(s, looked).map_err(|e| e.to_string());
            assert_eq!(asked.borrow_mut().drain(..).collect::<Vec<_>>(), ["end"], "every session is closed");
            r
        };
        let (short, long) = (Duration::from_millis(5), Duration::from_secs(60));
        assert_eq!(closed(0, long), Ok(()));
        assert!(closed(4, long).unwrap_err().contains("came later"));
        let t = Instant::now();
        assert_eq!(closed(usize::MAX, short), Err("a report is missing".into()));
        assert!(t.elapsed() < Duration::from_secs(10), "the owner does not hang");
    }

    /// The error of a program without its report is none of the few behind which the model loads again.
    #[test]
    fn a_missing_report_keeps_the_card_closed() {
        use crate::engine::direct_close::Failed;
        let e: Box<dyn std::error::Error> = "MME report 7 is still missing from ARC 31 after 2s. Do not use the card again before it arrives".into();
        assert!(Failed::from(e).closed_as_usual().is_err());
    }
}

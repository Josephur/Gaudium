//! How a Direct model closes behind a request that failed: one rule for every family, with one lane
//! or several.
//!
//! The model always closes, and the next request loads it again where the card is known to be well.
//! That is so only behind the few failures this module names. Behind any other the card stays closed
//! until the server starts again, and so it does where a failure comes back at once ([`Repeats`]).
use super::qwen4::direct::device::STOPPED_BETWEEN_PROGRAMS;
use std::collections::BTreeMap;
use std::fmt::{self, Display};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// Why a card must not be used again, where the last owner left one.
pub(crate) type Teardown = Arc<Mutex<Option<String>>>;

type Boxed = Box<dyn std::error::Error>;

/// Notes why the card must stay closed, and returns it. The first reason stays, or the text that
/// tells more of it.
// TODO(rusty-bends-overhaul): no reason to keep a card closed is ever taken back here.
pub(crate) fn keep_closed(teardown: &Mutex<Option<String>>, why: impl Into<String>) -> String {
    let why = why.into();
    let mut told = teardown.lock().unwrap_or_else(|p| p.into_inner());
    if told.as_ref().is_none_or(|first| why.contains(first.as_str())) {
        *told = Some(why.clone());
    }
    why
}

/// Why a request failed, and whether the card is known to be well behind it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Failed {
    why: String,
    well: bool,
}

impl Failed {
    /// The report of a finished step says that the card ran other descriptors than the step has. A
    /// launch waits for its step before it reads the report, so nothing is in flight, and nothing the
    /// step wrote is used.
    pub(crate) fn step_refused(why: impl Into<String>) -> Self {
        Self { why: why.into(), well: true }
    }

    /// The link between the server and its worker failed between two steps, where nothing is in flight.
    pub(crate) fn link(e: impl Display) -> Self {
        Self { why: e.to_string(), well: true }
    }

    /// The same failure with the place it arose in.
    pub(crate) fn at(self, place: impl Display) -> Self {
        Self { why: format!("{place}: {}", self.why), ..self }
    }

    /// Whether the owner leaves its loop as behind its last request, and closes by the same checks.
    /// Otherwise it ends with this error.
    // TODO(rusty-bends-overhaul): only a refused report of a finished step, a link lost between two
    // steps and a stop that was asked for end an owner without an error. Whatever else comes back from
    // the card, and every error without a kind, keeps it closed.
    pub(crate) fn closed_as_usual(self) -> Result<(), Self> {
        self.closed_when(crate::signals::term_requested())
    }

    /// The same, where `asked` says whether a stop was asked for.
    pub(super) fn closed_when(self, asked: bool) -> Result<(), Self> {
        if !self.well && !stopped(asked, &self.why) {
            return Err(self);
        }
        eprintln!("[gaudium] Direct-SCAL: {self}: this model closes, the next request loads it again");
        Ok(())
    }
}

/// Whether `why` is the stop that was `asked` for: an owner looks for it before each program.
fn stopped(asked: bool, why: &str) -> bool {
    asked && why.ends_with(STOPPED_BETWEEN_PROGRAMS)
}

/// The owner ends behind `failed`: the card stays closed unless the failure is one behind which it closes
/// as usual.
pub(crate) fn end_owner(teardown: &Teardown, failed: impl Into<Failed>) {
    if let Err(failed) = failed.into().closed_as_usual() {
        keep_closed(teardown, failed);
    }
}

impl Display for Failed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.why)
    }
}

impl std::error::Error for Failed {}

impl From<String> for Failed {
    fn from(why: String) -> Self {
        Self { why, well: false }
    }
}

impl From<&str> for Failed {
    fn from(why: &str) -> Self {
        why.to_string().into()
    }
}

impl From<Boxed> for Failed {
    fn from(e: Boxed) -> Self {
        e.downcast::<Failed>().map_or_else(|e| e.to_string().into(), |f| *f)
    }
}

impl From<Failed> for String {
    fn from(f: Failed) -> Self {
        f.why
    }
}

/// The error `e` with the place it arose in. What kind of failure it is stays.
pub(crate) fn located(place: impl Display, e: Boxed) -> Boxed {
    Failed::from(e).at(place).into()
}

/// What an owner thread that has ended leaves: an error of its own keeps the card closed, except the stop
/// that was asked for.
pub(crate) fn owner_ended(ended: std::thread::Result<Result<(), String>>, what: &str, teardown: &Teardown) {
    let why = match ended {
        Ok(Ok(())) => return,
        Ok(Err(e)) => e,
        Err(_) => format!("{what} owner panicked"),
    };
    eprintln!("[gaudium] {what}: {why}");
    end_owner(teardown, why);
}

/// Whether a request ended the last worker of a model, with no whole reply since.
type Failing = Arc<Mutex<bool>>;

/// The server's side of a worker: what ended it, where a request did. A worker that closed cleanly
/// lets the next request load the model again, but not over and over for an error that stays.
pub(crate) struct Repeats {
    failed: Option<String>,
    failing: Failing,
}

impl Repeats {
    pub(crate) fn of(model: &Path) -> Self {
        static ALL: Mutex<BTreeMap<PathBuf, Failing>> = Mutex::new(BTreeMap::new());
        let failing = ALL.lock().unwrap_or_else(|p| p.into_inner()).entry(model.to_path_buf()).or_default().clone();
        Self { failed: None, failing }
    }

    /// A request got its whole reply.
    pub(crate) fn whole(&self) {
        *self.failing.lock().unwrap_or_else(|p| p.into_inner()) = false;
    }

    /// A request ended the worker.
    pub(crate) fn ended(&mut self, why: &str) {
        self.failed.get_or_insert_with(|| why.to_string());
    }

    /// The worker has closed cleanly. Why the card stays closed all the same: a second request in a
    /// row ended the model.
    // TODO(rusty-bends-overhaul): between two loads that follow a failed request lies a whole reply.
    pub(crate) fn closed(&mut self) -> Option<String> {
        let why = self.failed.take()?;
        let again = std::mem::replace(&mut *self.failing.lock().unwrap_or_else(|p| p.into_inner()), true);
        again.then(|| {
            let closed = format!("a second request in a row ended the model ({why}), with no whole reply in between: it is not loaded again");
            eprintln!("[gaudium] Direct worker: {closed}");
            closed
        })
    }

    /// Of a model of its own, and another worker of the same model.
    #[cfg(test)]
    pub(crate) fn alone() -> Self {
        Self { failed: None, failing: Failing::default() }
    }

    #[cfg(test)]
    pub(crate) fn next(&self) -> Self {
        Self { failed: None, failing: self.failing.clone() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_named_failure_closes_as_usual() {
        let boxed = |f: Failed| -> Boxed { f.into() };
        let report = || Failed::step_refused("T128 step routing 34/606/76 expected stock=76");
        for (failed, usual) in [
            (report(), true),
            (Failed::link("early eof"), true),
            (Failed::from(boxed(report())), true),
            (Failed::from("invalid direct token -1"), false),
            (Failed::from("DAG session tainted".to_string()), false),
            (Failed::from(Boxed::from("completion timeout")), false),
            // (the text of a refused report is not one)
            (Failed::from(report().to_string()), false),
            // (nor is a stop that nobody asked for)
            (Failed::from(STOPPED_BETWEEN_PROGRAMS), false),
        ] {
            assert_eq!(failed.clone().closed_as_usual().is_ok(), usual, "{failed}");
            // the place of a step in the text changes nothing about the kind
            let told = format!("lane 2 verify step at 7: {failed}");
            let placed = Failed::from(located("lane 2 verify step at 7", failed.clone().into()));
            assert_eq!((placed.to_string(), placed.closed_as_usual().is_ok()), (told, usual));
        }
    }

    #[test]
    fn a_stop_that_was_asked_for_is_no_failure_of_the_card() {
        let within = format!("step at 7: {STOPPED_BETWEEN_PROGRAMS}");
        assert!(stopped(true, STOPPED_BETWEEN_PROGRAMS) && stopped(true, &within));
        assert!(!stopped(false, &within) && !stopped(true, "completion timeout"));
        assert!(!stopped(true, &format!("{within}, close: stream not drained")));
    }

    #[test]
    fn an_owner_that_ends_with_an_error_keeps_the_card_closed() {
        let left = |ended| {
            let teardown = Teardown::default();
            owner_ended(ended, "Test model", &teardown);
            let left = teardown.lock().unwrap().clone();
            left
        };
        assert_eq!(left(Ok(Ok(()))), None);
        assert_eq!(left(Ok(Err("completion timeout".into()))).as_deref(), Some("completion timeout"));
        assert_eq!(left(Err(Box::new(()))).as_deref(), Some("Test model owner panicked"));
        let teardown = Teardown::default();
        for (why, told) in [("first", "first"), ("second", "first"), ("first, close: lost", "first, close: lost"), ("first", "first, close: lost")] {
            assert_eq!(keep_closed(&teardown, why), why);
            assert_eq!(teardown.lock().unwrap().as_deref(), Some(told));
        }
    }

    #[test]
    fn a_failure_that_comes_back_before_a_whole_reply_keeps_the_card_closed() {
        let first = Repeats::alone();
        // (a worker no request ended counts as nothing)
        for (whole, failed, back) in [(false, true, true), (true, true, true), (false, false, true), (false, true, false), (true, true, true)] {
            let mut worker = first.next();
            if whole {
                worker.whole();
            }
            if failed {
                worker.ended("step refused");
                worker.ended("closed worker");
            }
            let closed = worker.closed();
            assert_eq!(closed.is_none(), back, "{closed:?}");
            assert!(closed.is_none_or(|why| why.contains("step refused") && why.contains("not loaded again")));
        }
        let of = |model: &str| Repeats::of(Path::new(model)).failing;
        assert!(Arc::ptr_eq(&of("/a"), &of("/a")) && !Arc::ptr_eq(&of("/a"), &of("/b")));
    }
}

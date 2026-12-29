//! How a Direct model closes behind a request that failed: one rule for every family, with one lane
//! or several.
//!
//! The model always closes, and the next request loads it again where the card is known to be well.
//! That is so only behind the few failures this module names. Behind any other the card stays closed
//! until the server starts again, and so it does where failures keep coming ([`Repeats`]).
use super::direct_restarts::Restarts;
use super::shared::lease::STOPPED_BETWEEN_PROGRAMS;
use g2cf_exec::runtime::dag::RouteRefusal;
use std::fmt::{self, Display};
use std::sync::{Arc, Mutex};

/// Why a card must not be used again, where the last owner left one.
pub(crate) type Teardown = Arc<Mutex<Option<String>>>;

type Boxed = Box<dyn std::error::Error>;

/// Between two reasons of one [`Teardown`].
const THEN: &str = "; then ";

/// The reasons `before` and then `why`, in the order they came: a text that tells more of the last ones takes
/// their place, and one that is told already adds nothing. Where another reason came in between, `why` goes
/// behind it, also if it repeats an earlier cause.
// TODO(rusty-bends-overhaul): no reason is told ahead of one that came before it.
fn joined(before: String, why: &str) -> String {
    if before.contains(why) {
        return before;
    }
    // A wrapper of the whole chain adds context without changing the order.
    if why.strip_suffix(&before).is_some_and(|prefix| !prefix.contains(THEN)) {
        return why.to_owned();
    }
    let mut reasons: Vec<&str> = before.split(THEN).collect();
    for reason in why.split(THEN) {
        if reasons.iter().any(|r| r.contains(reason)) {
            continue;
        }
        // Only the current cause may expand the tail. A later repeat in a nested
        // report must not move an earlier step behind a new failure.
        let mut prefix = reason;
        while let Some((rest, _)) = reasons.last().and_then(|&r| prefix.rsplit_once(r)) {
            reasons.pop();
            prefix = rest;
        }
        reasons.push(reason);
    }
    reasons.join(THEN)
}

/// Notes why the card must stay closed, and returns it. Every reason stays once, in the order they came
/// ([`joined`]).
// TODO(rusty-bends-overhaul): no reason to keep a card closed is ever taken back here.
pub(crate) fn keep_closed(teardown: &Mutex<Option<String>>, why: impl Into<String>) -> String {
    let why = why.into();
    let mut told = teardown.lock().unwrap_or_else(|p| p.into_inner());
    let before = told.take().unwrap_or_default();
    *told = Some(joined(before, &why));
    why
}

/// How two steps of a close ended that both ran, the earlier one `first`. A single error comes back as it
/// is, and two as one text that tells each once, in this order ([`joined`]). `Result::and` would lose the
/// later one.
// TODO(rusty-bends-overhaul): Ok only if both steps are, and no error of either is lost.
pub(crate) fn both<T>(first: Result<T, impl Into<Boxed>>, then: Result<(), impl Into<Boxed>>) -> Result<T, Boxed> {
    match (first.map_err(Into::into), then.map_err(Into::into)) {
        (first, Ok(())) => first,
        (Ok(_), Err(e)) => Err(e),
        // Let joined recognize a wrapper of the whole chain before it splits the later report.
        (Err(first), Err(e)) => Err(joined(first.to_string(), &e.to_string()).into()),
    }
}

/// Runs every cleanup in order and keeps the errors of the ones that fail.
pub(crate) fn all<E: Into<Boxed>>(results: impl IntoIterator<Item = Result<(), E>>) -> Result<(), Boxed> {
    results.into_iter().fold(Ok(()), both)
}

/// How the SDK refuses all work, a release too, behind a step or transfer that failed. It has no type for it.
const TAINTED: &str = "DAG session tainted by previous hardware or transfer error";

/// How a release before the close of a session counts there. One that was refused only because something had
/// failed before is given to `tell`: the close itself says whether the card is well. Any other failure counts,
/// also beside such a refusal.
// TODO(rusty-bends-overhaul): no failure is dropped, and only a refusal for that one cause is Ok.
pub(crate) fn unless_tainted(released: Result<(), impl Into<Boxed>>, tell: impl FnOnce(&str)) -> Result<(), Boxed> {
    match released.map_err(Into::into) {
        Err(e) if e.to_string() == TAINTED => {
            tell(TAINTED);
            Ok(())
        }
        other => other,
    }
}

/// What the last request leaves of the session an owner closes as usual.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use]
pub(crate) enum Left {
    /// All of it: its programs can be read back and released.
    Whole,
    /// The card refused a route word. Everything drained and every counter was exact, but the session
    /// takes no more work, not even a release: it can only be closed.
    Refused,
}

impl Left {
    /// The owner's last look at its programs, where the session still allows one.
    // TODO(rusty-bends-overhaul): the last look is left out only behind a refused route word.
    pub(crate) fn verified<E>(self, verify: impl FnOnce() -> Result<(), E>) -> Result<(), E> {
        match self {
            Self::Whole => verify(),
            Self::Refused => Ok(()),
        }
    }
}

/// Why a request failed, and what it leaves where the card is known to be well behind it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Failed {
    why: String,
    well: Option<Left>,
}

impl Failed {
    /// The report of a finished step says that the card ran other descriptors than the step has. A
    /// launch waits for its step before it reads the report, so nothing is in flight, and nothing the
    /// step wrote is used.
    pub(crate) fn step_refused(why: impl Into<String>) -> Self {
        Self { why: format!("{}; {LOADS_AGAIN}", why.into()), well: Some(Left::Whole) }
    }

    /// The card refused a route word of a step (`e`), as it does behind expert scores that are not
    /// finite. The SDK says so by a type of its own, only where nothing else went wrong and everything
    /// submitted has drained. Nothing the step wrote is used.
    fn route_refused(e: impl Display) -> Self {
        eprintln!("[gaudium] Direct-SCAL: a refused route word: {e}");
        // (behind its first words the report is a dump of the engines' control blocks)
        let e = e.to_string();
        let short = e.split([':', '\n']).next().unwrap_or_default();
        Self { why: format!("{REFUSED_ROUTE}, as it does when its scores are not finite, and the card refused it ({short})"), well: Some(Left::Refused) }
    }

    /// The scores a reply needs are not finite, in a step that is over. The value may lie in any row or
    /// state that step or an earlier one wrote, and a later request may read it there: attention gives the
    /// rows behind its cursor the weight 0, and 0 times NaN is NaN. So the model closes and loads again,
    /// whether or not the card refused anything. `doubt`: rows of another request, an earlier one or one that
    /// is read beside it, have no scores that anyone saw, so the value may be from there.
    // TODO(rusty-bends-overhaul): behind scores that are not finite no request runs on a load that did not
    // clear every row and state of the request they are of.
    pub(crate) fn not_finite(doubt: bool) -> Self {
        let doubt = if doubt { MAYBE_EARLIER } else { "" };
        Self { why: format!("{NOT_FINITE}{doubt}; {LOADS_AGAIN}"), well: Some(Left::Whole) }
    }

    /// The same of a step or tile that lanes share the card for: `lane` got the scores.
    pub(crate) fn not_finite_on(lane: usize, doubt: bool) -> Self {
        Self::not_finite(doubt).at(format_args!("{ON_LANE}{lane}"))
    }

    /// The link between the server and its worker failed between two steps, where nothing is in flight.
    pub(crate) fn link(e: impl Display) -> Self {
        Self { why: e.to_string(), well: Some(Left::Whole) }
    }

    /// The same failure with the place it arose in.
    pub(crate) fn at(self, place: impl Display) -> Self {
        Self { why: format!("{place}: {}", self.why), ..self }
    }

    /// The same failure of a step that read a prompt up to position `rows`. Told of a refused route word
    /// only, once.
    pub(crate) fn reading(self, rows: usize) -> Self {
        let told = self.well != Some(Left::Refused) || self.why.contains(READING);
        if told { self } else { Self { why: format!("{}{READING}{rows} positions of the prompt", self.why), ..self } }
    }

    /// Whether the owner leaves its loop as behind its last request, and closes by the same checks.
    /// Otherwise it ends with this error.
    // TODO(rusty-bends-overhaul): only a refused report of a finished step, a refused route word, scores of
    // a finished step that are not finite, a link
    // lost between two steps and a stop that was asked for end an owner without an error. Whatever else
    // comes back from the card, and every error without a kind, keeps it closed.
    pub(crate) fn closed_as_usual(self) -> Result<Left, Self> {
        self.closed_when(crate::signals::term_requested())
    }

    /// The same, where `asked` says whether a stop was asked for.
    pub(super) fn closed_when(self, asked: bool) -> Result<Left, Self> {
        let Some(left) = self.well.or_else(|| stopped(asked, &self.why).then_some(Left::Whole)) else {
            return Err(self);
        };
        eprintln!("[gaudium] Direct-SCAL: {self}: this model closes, the next request loads it again");
        Ok(left)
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
        Self { why, well: None }
    }
}

impl From<&str> for Failed {
    fn from(why: &str) -> Self {
        why.to_string().into()
    }
}

impl From<Boxed> for Failed {
    fn from(e: Boxed) -> Self {
        sorted(e, |reason| reason.is::<RouteRefusal>())
    }
}

/// Classify the concrete session error before formatting its message.
// TODO(rusty-bends-overhaul): a failure counts as a refused route word by its type, never by its text.
fn sorted(e: Boxed, refused: impl FnOnce(&Boxed) -> bool) -> Failed {
    match e.downcast::<Failed>() {
        Ok(f) => *f,
        Err(e) if refused(&e) => Failed::route_refused(e),
        Err(e) => e.to_string().into(),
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

/// The error `e` of a step that read a prompt up to position `rows` ([`Failed::reading`]).
pub(crate) fn reading(rows: usize, e: Boxed) -> Boxed {
    Failed::from(e).reading(rows).into()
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

const REFUSED_ROUTE: &str = "a step named no expert of the model";
const READING: &str = " while it read the first ";
const PROMPT_TILE: &str = " prompt tile at ";
const OF_ANOTHER: &str = " while it read the prompt of another request";
const LOADS_AGAIN: &str = "nothing of that step is used, and the model loads again";
const NOT_AGAIN: &str = "it is not loaded again";
/// What a request is told whose own scores are not finite.
pub(crate) const NOT_FINITE: &str = "the model's scores for this request are not finite";
const OF_ANOTHERS: &str = "the model's scores for another request are not finite";
const MAYBE_EARLIER: &str = ", which a request that was cancelled earlier or one read beside it may have caused";
const ON_LANE: &str = "scores on lane ";

/// Whether the text of a request's error says that the model has to load again because of scores that are
/// not finite: the card refused a route word of one of its steps, or the engine found them. Only for what
/// clients are told: what happens to the card never follows from a text.
pub(crate) fn tells_broken_scores(why: &str) -> bool {
    // (a card that stays closed tells every later request why)
    (why.contains(REFUSED_ROUTE) || [NOT_FINITE, OF_ANOTHERS].iter().any(|t| why.contains(t)) && why.contains(LOADS_AGAIN)) && !why.contains(NOT_AGAIN)
}

/// Whether the engine saw scores of this very request that are not finite.
pub(crate) fn tells_own_scores(why: &str) -> bool {
    why.contains(NOT_FINITE)
}

/// Whether rows of another request may be the cause ([`Failed::not_finite`]).
pub(crate) fn tells_of_doubt(why: &str) -> bool {
    why.contains(MAYBE_EARLIER)
}

/// The error `why` of all lanes as the request on `lane` is told it. A refused tile of a prompt is only the
/// failure of the request whose prompt it is, and so are scores that are not finite.
// TODO(rusty-bends-overhaul): of all lanes only the one whose prompt tile was refused is told its rows, and
// only the one whose scores are not finite that they are its own.
pub(crate) fn told_to(lane: usize, why: &str) -> String {
    let first = |text: &str| text.split(|c: char| !c.is_ascii_digit()).next()?.parse::<usize>().ok();
    if let Some(of) = why.split_once(ON_LANE).filter(|_| why.contains(NOT_FINITE)).and_then(|(_, rest)| first(rest)) {
        return if of == lane { why.to_string() } else { why.replace(NOT_FINITE, OF_ANOTHERS).replace(MAYBE_EARLIER, "") };
    }
    let whose = why.split_once(PROMPT_TILE).and_then(|(place, _)| place.rsplit(' ').next()?.parse::<usize>().ok());
    match (why.split_once(READING), whose) {
        (Some((step, _)), Some(of)) if of != lane => format!("{step}{OF_ANOTHER}"),
        _ => why.to_string(),
    }
}

/// Whether the failure is that of another request alone ([`told_to`]).
pub(crate) fn tells_of_another(why: &str) -> bool {
    why.contains(OF_ANOTHER) || why.contains(OF_ANOTHERS)
}

/// Whether the same request sent again at once may cost one more load of the few a server allows.
pub(crate) fn costs_a_load(why: &str) -> bool {
    !tells_of_another(why) && (tells_broken_scores(why) || why.contains(LOADS_AGAIN) && !why.contains(NOT_AGAIN))
}

/// How many positions of the prompt were read behind the refused step, where the text of the error has it.
pub(crate) fn refused_rows(why: &str) -> Option<usize> {
    why.split_once(READING)?.1.split(' ').next()?.parse().ok()
}

/// The last steps of a load: releases each of `programs` from `session` and then closes it, also behind a
/// step that failed. `settled`: how its readers ended, before any program was released. A release that
/// fails does not make the close fail, so its error is told too: a table is written and the card used
/// again only behind an `Ok`. A single error comes back as it is, and more as one text that tells each
/// once, in this order ([`keep_closed`]).
// TODO(rusty-bends-overhaul): every program is released once and the session closed once, whatever fails,
// and Ok only if every step is.
pub(crate) fn release_and_close<S, P, R: Into<Boxed>, C: Into<Boxed>>(
    settled: impl IntoIterator<Item = Result<(), String>>,
    mut session: S,
    programs: impl IntoIterator<Item = P>,
    mut release: impl FnMut(&mut S, P) -> Result<(), R>,
    close: impl FnOnce(S) -> Result<(), C>,
) -> Result<(), Boxed> {
    let mut failed: Vec<Boxed> = settled.into_iter().filter_map(|r| Some(r.err()?.into())).collect();
    failed.extend(programs.into_iter().filter_map(|p| Some(release(&mut session, p).err()?.into())));
    failed.extend(close(session).err().map(Into::into));
    // Finish closing before formatting any errors.
    failed.into_iter().fold(Ok(()), |result, e| both(result, Err(e)))
}

/// The server's side of a worker: what ended it, where a request did. A worker that closed cleanly
/// lets the next request load the model again, but not over and over for an error that stays.
pub(crate) struct Repeats {
    failed: Option<String>,
    restarts: Arc<Restarts>,
}

impl Repeats {
    pub(crate) fn of_server() -> Self {
        Self { failed: None, restarts: Restarts::of_server() }
    }

    /// A request ended the worker.
    pub(crate) fn ended(&mut self, why: &str) {
        self.failed.get_or_insert_with(|| why.to_string());
    }

    /// The worker has closed cleanly. Why the card stays closed all the same: requests ended a model
    /// too often.
    // TODO(rusty-bends-overhaul): a model is loaded again behind a failed request only where the server's
    // count of reloads and restarts allows one more.
    pub(crate) fn closed(&mut self) -> Option<String> {
        let why = self.failed.take()?;
        let stays = self.restarts.note().err()?;
        let why = why.replace(&format!("; {LOADS_AGAIN}"), "");
        let closed = format!("a request ended the model because {why}; {stays}, so {NOT_AGAIN}");
        eprintln!("[gaudium] Direct worker: {closed}");
        Some(closed)
    }

    /// Of a server of its own, and another worker of the same server.
    #[cfg(test)]
    pub(crate) fn alone() -> Self {
        Self { failed: None, restarts: Restarts::of_process().into() }
    }

    #[cfg(test)]
    pub(crate) fn next(&self) -> Self {
        Self { failed: None, restarts: self.restarts.clone() }
    }
}

/// Of the choices of a request that `failed`, the error it ends with: one that would cost another load,
/// where any does, so that neither the list of refused prompts nor the client misses it.
// TODO(rusty-bends-overhaul): a request ends with an error that costs a load whenever one of its choices does.
pub(crate) fn telling<'a>(failed: &[&'a String]) -> Option<&'a String> {
    failed.iter().find(|e| costs_a_load(e)).or(failed.first()).copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleanup_errors_keep_running_through_every_release() {
        let mut tried = Vec::new();
        let dropped = all([Err("first release"), Ok(()), Err("last release")].into_iter().enumerate().map(|(index, result)| {
            tried.push(index);
            result
        }));
        assert_eq!(tried, [0, 1, 2]);
        assert_eq!(dropped.unwrap_err().to_string(), "first release; then last release");
        assert!(all([Ok::<_, &str>(())]).is_ok());
        assert_eq!(all([Ok(()), Err("one release")]).unwrap_err().to_string(), "one release");
    }

    #[test]
    fn a_request_ends_with_the_choice_that_costs_a_load() {
        let refused = format!("lane 1 prompt tile at 512: {REFUSED_ROUTE}{READING}700 positions of the prompt");
        let beside = told_to(0, &refused);
        assert!(costs_a_load(&refused) && !costs_a_load(&beside));
        assert_eq!(telling(&[&beside, &refused]), Some(&refused));
        assert_eq!(telling(&[&refused, &beside]), Some(&refused));
        let plain = "cancelled".to_string();
        assert_eq!(telling(&[&beside, &plain]), Some(&beside));
        assert_eq!(telling(&[]), None);
    }

    /// Every program is released and the session closed whichever step fails, and each error is told once.
    #[test]
    fn a_failed_release_is_told_beside_a_clean_or_failed_close() {
        const READER: &str = "reader panicked";
        const CLOSE: &str = "D2H did not drain";
        const TAINTED: &str = "DAG session tainted";
        let some = |e: &str| Some(e.to_owned());
        for (reader, release, close, told) in [
            (None, [None; 3], None, None),
            (None, [None, Some("release 1"), None], None, some("release 1")),
            (None, [None; 3], Some(CLOSE), some(CLOSE)),
            (Some(READER), [None; 3], None, some(READER)),
            (None, [Some("release 0"), None, Some("release 2")], None, some("release 0; then release 2")),
            (None, [Some("release 0"), None, None], Some(CLOSE), some("release 0; then D2H did not drain")),
            (Some(READER), [None, None, Some("release 2")], Some(CLOSE), some("reader panicked; then release 2; then D2H did not drain")),
            // (a session that takes no more work says so at every step)
            (None, [Some(TAINTED); 3], Some(TAINTED), some(TAINTED)),
        ] {
            let ends = |failure: Option<&str>| failure.map_or(Ok(()), |e| Err(e.to_owned()));
            let mut ran = vec![];
            let ended = release_and_close(
                [ends(reader), Ok(())],
                &mut ran,
                0..3,
                |ran, p| {
                    ran.push(format!("release {p}"));
                    ends(release[p])
                },
                |ran| {
                    ran.push("close".into());
                    ends(close)
                },
            );
            assert_eq!(ran, ["release 0", "release 1", "release 2", "close"]);
            assert_eq!(ended.err().map(|e| e.to_string()), told);
        }
        // a single error keeps its type
        let typed = release_and_close([], (), [()], |_, _| Err(fmt::Error), |_| Ok::<_, String>(()));
        assert!(typed.unwrap_err().is::<fmt::Error>());
    }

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

    /// Scores that are not finite close the model whether or not the card refused a route word, and only the
    /// request they are of is told that they are its own.
    #[test]
    fn broken_scores_load_the_model_again_and_only_their_request_is_the_cause() {
        for doubt in [false, true] {
            let one = Failed::not_finite(doubt);
            assert_eq!(one.clone().closed_as_usual(), Ok(Left::Whole));
            // (the text alone closes nothing)
            assert!(Failed::from(one.to_string()).closed_as_usual().is_err());
            let why = Failed::from(located("Direct batch", Failed::not_finite_on(12, doubt).into())).to_string();
            for own in [one.to_string(), told_to(12, &why)] {
                assert!(tells_broken_scores(&own) && tells_own_scores(&own) && costs_a_load(&own) && !tells_of_another(&own), "{own}");
                assert_eq!(tells_of_doubt(&own), doubt);
            }
            for lane in [0, 1, 2, 13] {
                let told = told_to(lane, &why);
                assert!(tells_broken_scores(&told) && tells_of_another(&told), "{told}");
                assert!(!tells_own_scores(&told) && !costs_a_load(&told) && !tells_of_doubt(&told), "{told}");
            }
            assert!(!tells_broken_scores(&format!("{why}; {NOT_AGAIN}")));
        }
        // (an engine that clears its rows ends the request alone)
        assert!(!tells_broken_scores(NOT_FINITE) && !costs_a_load(NOT_FINITE));
    }

    /// A session names a refused route word by a type, which gives the card back, but not the session.
    #[test]
    fn a_refused_route_word_closes_as_usual_by_its_type_alone() {
        #[derive(Debug)]
        struct Refusal;
        impl Display for Refusal {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("MME negotiation fault 4: [\n    core 0")
            }
        }
        impl std::error::Error for Refusal {}
        let classify = |e| sorted(e, |reason| reason.is::<Refusal>());
        let failed = classify(Refusal.into());
        assert!(failed.to_string().contains("not finite") && failed.to_string().ends_with("(MME negotiation fault 4)"));
        assert!(tells_broken_scores(&format!("lane 2: {failed}")) && !tells_broken_scores(&Refusal.to_string()));
        // (however often its place is added)
        let placed = Failed::from(located("lane 2", located("step at 7", failed.clone().into())));
        assert_eq!(placed.to_string(), format!("lane 2: step at 7: {failed}"));
        let read = failed.clone().reading(512).at("lane 2").reading(1024);
        assert_eq!((refused_rows(&read.to_string()), refused_rows(&placed.to_string())), (Some(512), None));
        for f in [failed, placed, read] {
            assert_eq!(f.closed_as_usual(), Ok(Left::Refused));
        }
        assert_eq!(Failed::from("completion timeout").reading(512).to_string(), "completion timeout");
        // the same text without the type, and another type
        for e in [Boxed::from(Refusal.to_string()), fmt::Error.into()] {
            assert!(classify(e).closed_as_usual().is_err());
        }
        assert!(Failed::from(Boxed::from(Refusal)).closed_as_usual().is_err());
        assert_eq!(Failed::step_refused("routing").closed_as_usual(), Ok(Left::Whole));

        let look = |left: Left| left.verified(|| Err("DAG session tainted"));
        assert_eq!((look(Left::Refused), look(Left::Whole)), (Ok(()), Err("DAG session tainted")));
    }

    #[test]
    fn only_the_lane_whose_prompt_was_refused_is_told_its_rows() {
        let step = format!("{REFUSED_ROUTE}, and the card refused it (fault 4)");
        let why = format!("Direct batch: lane 13 prompt tile at 512: {step}{READING}700 positions of the prompt");
        assert_eq!(told_to(13, &why), why);
        assert!(refused_rows(&why) == Some(700) && costs_a_load(&why) && !tells_of_another(&why));
        for lane in [0, 1, 3] {
            let told = told_to(lane, &why);
            assert!(tells_broken_scores(&told) && tells_of_another(&told) && !costs_a_load(&told));
            assert_eq!(refused_rows(&told), None);
        }
        // a step that lanes share, and any other failure
        for why in [format!("lane 1 verify step at 7: {step}"), "lane 1 prompt tile at 7: completion timeout".into()] {
            assert_eq!(told_to(0, &why), why);
            assert_eq!(costs_a_load(&why), why.contains(REFUSED_ROUTE));
        }
        let report = Failed::step_refused("routing").to_string();
        assert!(costs_a_load(&report) && !costs_a_load(&format!("{report}; {NOT_AGAIN}")) && !tells_broken_scores(&report));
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
    }

    #[test]
    fn a_card_that_stays_closed_keeps_every_reason_once() {
        let teardown = Teardown::default();
        for (why, told) in [
            ("first", "first"),
            ("first, close: lost", "first, close: lost"),
            ("first", "first, close: lost"),
            ("reader", "first, close: lost; then reader"),
            ("reader", "first, close: lost; then reader"),
            // the text that tells more takes the place of the one it holds
            ("reader, session", "first, close: lost; then reader, session"),
            ("last", "first, close: lost; then reader, session; then last"),
            ("reader", "first, close: lost; then reader, session; then last"),
            // (also of several, and of all that was told)
            ("reader, session and last", "first, close: lost; then reader, session and last"),
            ("first, close: lost; then reader, session and last", "first, close: lost; then reader, session and last"),
            // (one that repeats a cause stays behind what came in between)
            ("owner: first, close: lost", "first, close: lost; then reader, session and last; then owner: first, close: lost"),
        ] {
            assert_eq!(keep_closed(&teardown, why), why);
            assert_eq!(teardown.lock().unwrap().as_deref(), Some(told));
        }
    }

    #[test]
    fn two_steps_of_a_close_tell_every_error_once() {
        let told = |first: Result<u32, &str>, then: Result<(), &str>| both(first, then).map_err(|e| e.to_string());
        assert_eq!(told(Ok(7), Ok(())), Ok(7));
        assert_eq!(told(Err("release"), Ok(())), Err("release".into()));
        assert_eq!(told(Ok(7), Err("close")), Err("close".into()));
        assert_eq!(told(Err("release"), Err("close")), Err("release; then close".into()));
        // (a cause that both steps give is told once, in the text that tells more)
        assert_eq!(told(Err("lost"), Err("lost")), Err("lost".into()));
        assert_eq!(told(Err("lost"), Err("close: lost")), Err("close: lost".into()));
        assert_eq!(told(Err("lost; then reader"), Err("close: lost")), Err("lost; then reader; then close: lost".into()));
        assert_eq!(told(Err("lost; then reader"), Err("close: lost; then reader")), Err("close: lost; then reader".into()));
        let nested = both(Err::<(), _>("lost"), Err("reader")).unwrap_err();
        let wrapped = format!("close: {nested}");
        assert_eq!(both::<()>(Err(nested), Err(wrapped.clone())).unwrap_err().to_string(), wrapped);
        assert_eq!(told(Err("lost; then reader"), Err("close; then reader")), Err("lost; then reader; then close".into()));
        assert_eq!(told(Err("lost; then reader"), Err("close; then lost; then reader; then drain")), Err("lost; then reader; then close; then drain".into()));
        // a single error keeps its type
        let typed = || std::io::Error::from(std::io::ErrorKind::BrokenPipe);
        assert!(both(Err::<(), _>(typed()), Ok::<_, Boxed>(())).unwrap_err().is::<std::io::Error>());
        assert!(both(Ok::<_, Boxed>(()), Err(typed())).unwrap_err().is::<std::io::Error>());
    }

    #[test]
    fn a_third_failure_within_half_an_hour_keeps_the_card_closed() {
        let first = Repeats::alone();
        // (a worker no request ended counts as nothing)
        for (failed, back) in [(true, true), (false, true), (true, true), (false, true), (true, false), (false, true), (true, false)] {
            let mut worker = first.next();
            if failed {
                worker.ended(&format!("{REFUSED_ROUTE}; {LOADS_AGAIN}"));
                worker.ended("closed worker");
            }
            let closed = worker.closed();
            assert_eq!(closed.is_none(), back, "{closed:?}");
            assert!(closed.is_none_or(|why| why.contains(REFUSED_ROUTE) && why.contains("not loaded again") && !tells_broken_scores(&why) && !why.contains(LOADS_AGAIN)));
        }
    }
}

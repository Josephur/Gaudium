//! A load that is refused, and not broken: this card has no room for it. Its worker gives the card back
//! and the server goes on with the other models. Any other failure behind the open keeps the card closed.
//!
//! The SDK plans a program on the host and refuses one without room before it sends anything. That alone
//! says nothing of the card, so such a load is marked as refused only after its session said that no
//! operation of it failed and all its uploads arrived. Whatever fails behind the mark is written behind
//! it, and the text then no longer ends with it. Errors travel as text, through wrappers and to the
//! parent, so the mark is text too, as in [`super::direct_hbm::no_room`].
use super::{direct_close::keep_closed, direct_experts, direct_hbm::is_no_room, direct_owner::load_failed};
use g2cf_exec::{packets::PacketError, runtime::dag::DagSession};
use std::{
    cell::RefCell,
    ops::{Deref, DerefMut},
    sync::Mutex,
};

type Boxed = Box<dyn std::error::Error>;

/// Ends the reason of a load that was refused behind the open of the card and left nothing behind on it.
const REFUSED: &str = "(this load does not fit the card, which stays free for other loads)";
/// The same where the SDK's reason fits a program without room and one that we built wrongly: a smaller
/// load may not help. Nothing was sent to the card either way.
const REFUSED_PROGRAM: &str = "(a program of this load has no room or is built wrongly; the card stays free for other loads)";

/// In the text of an error behind which something was not released either.
pub(in crate::engine) const ALSO: &str = "also failed, ";

/// The error `cause` of a preparation, behind which what it had made before was given back or not (`undo`).
/// Only a whole undo keeps the error and its type. Any other is marked by [`ALSO`]: nothing is tried again
/// behind it, and its load does not count as refused, whatever `cause` says of room.
// TODO(proof #1217): an undo that failed is never read as a want of room, and both errors are told.
pub(in crate::engine) fn preparation_failed(cause: impl Into<Boxed>, undo: Result<(), impl Into<Boxed>>) -> Boxed {
    let cause = cause.into();
    match undo {
        Ok(()) => cause,
        Err(e) => format!("{cause} ({ALSO}release what was prepared: {})", e.into()).into(),
    }
}

/// What a load that ends asks of its session. The tests have one in memory.
pub(crate) trait Session {
    /// Waits for all uploads. An error if one of them, or any operation before, failed on the card.
    fn settle(&mut self) -> Result<(), String>;
    fn close(self) -> Result<(), String>;
}

impl Session for DagSession {
    fn settle(&mut self) -> Result<(), String> {
        self.finish_uploads().map(drop).map_err(|e| e.to_string())
    }

    fn close(self) -> Result<(), String> {
        direct_experts::reports::close(self).map_err(|e| e.to_string())
    }
}

/// The two host-side code reservation refusals from SharedPool::peek_code.
pub(crate) const CODE_WINDOW_REFUSALS: [&str; 2] = [
    "shared HBM top pages occupied by active prepared DAGs",
    "insufficient shared HBM for kernel code window",
];

/// The mark of a load that ended with `why`, if a program, its code or its tables found no room. The SDK
/// says all of these while it plans, on the host. A program longer than the free pages reads as one of a
/// bad length, and one with too many tiles can read as one of a bad completion.
fn mark(why: &str) -> Option<&'static str> {
    let sdk = |errors: [PacketError; 2]| errors.iter().any(|e| why.contains(&e.to_string()));
    let full = sdk([PacketError::CommandSpace, PacketError::CompactTableSpace])
        || why.contains("completions exceed the limit of")
        || CODE_WINDOW_REFUSALS.iter().any(|t| why.contains(t))
        || why.contains(direct_experts::routes::NO_WORDS)
        || is_no_room(why);
    if full {
        return Some(REFUSED);
    }
    sdk([PacketError::Length, PacketError::Completion]).then_some(REFUSED_PROGRAM)
}

/// Whether `e`, the error of a preparation, is one that the SDK makes while it plans a program, before it asks
/// the driver or the card for anything. A driver call that failed is none, whatever the session says of itself.
// TODO(proof #1217): no error of an upload or of a driver call counts as one of planning.
pub(crate) fn of_planning(e: &Boxed) -> bool {
    e.is::<PacketError>() || mark(&e.to_string()).is_some()
}

fn marked(why: &str) -> bool {
    [REFUSED, REFUSED_PROGRAM].iter().any(|m| why.contains(m))
}

/// Whether `why` tells of a second failure, behind the first.
pub(super) fn left_something(why: &str) -> bool {
    [ALSO, "(close: ", "Device cleanup failed"].iter().any(|t| why.contains(t))
}

/// Whether the SDK could not open the card for want of memory: the host had none for the driver, or
/// the card less than the session takes. No session came of it, and the SDK took back what it had begun.
// TODO(proof #1217): an open that failed for any other reason, or was not taken back, is no refusal.
fn no_open(why: &str) -> bool {
    let host = why.contains("hlthunk_open failed (-1)") && why.contains("(os error 12)");
    let card = ["insufficient global_hbm free memory: ", "insufficient pool \"hbm_shared\": ", "insufficient free hbm_shared for "].iter().any(|t| why.contains(t));
    (host || card) && !left_something(why)
}

/// Whether the load that ended with `why`, and whose close reported nothing, was only refused.
// TODO(proof #1217): true only for a load whose session was settled, or that never had one.
pub(super) fn is_refused(why: &str) -> bool {
    [REFUSED, REFUSED_PROGRAM].iter().any(|m| why.ends_with(m)) || no_open(why)
}

/// `why`, for a load that ends while its session is still open: marked if it was only refused, and with
/// the session's own complaint behind it if the card failed.
pub(crate) fn settled(why: impl Into<String>, session: &mut impl Session) -> String {
    told(why.into(), session.settle())
}

// TODO(proof #1217): the mark is written once, and only where no operation of the session
// failed and nothing is told behind the refusal.
fn told(why: String, settled: Result<(), String>) -> String {
    match settled {
        Err(e) => format!("{why} ({ALSO}the card's session: {e})"),
        Ok(()) => match mark(&why).filter(|_| !left_something(&why) && !marked(&why)) {
            Some(mark) => format!("{why} {mark}"),
            None => why,
        },
    }
}

/// As [`settled`], for an owner whose worker ends well unless a note says otherwise: a failed operation
/// of the card leaves one.
// TODO(proof #1217): a load that ended behind a failed operation of the card is never a clean end.
pub(crate) fn settled_or_noted(why: impl Into<String>, session: &mut impl Session, teardown: &Mutex<Option<String>>) -> String {
    let settled = session.settle();
    let failed = settled.is_err();
    let why = told(why.into(), settled);
    if failed { keep_closed(teardown, why) } else { why }
}

/// How the session of a load ended that was not handed over ([`Held`]).
#[derive(Default)]
pub(crate) struct Ended(RefCell<Option<[Result<(), String>; 2]>>);

impl Ended {
    /// `why`, the error of that load, with what its session said at its end.
    pub(crate) fn told(self, why: impl Into<String>) -> String {
        match self.0.into_inner() {
            Some([settled, closed]) => load_failed(told(why.into(), settled), closed),
            None => why.into(),
        }
    }
}

/// The session of a load until the load is complete. One that is not handed over is closed here, on
/// whatever way the load ends, and its [`Ended`] tells how that went.
// TODO(proof #1217): a session is handed over or closed, never both and never neither.
pub(crate) struct Held<'a, S: Session = DagSession> {
    session: Option<S>,
    ended: &'a Ended,
}

impl<'a, S: Session> Held<'a, S> {
    pub(crate) fn new(session: S, ended: &'a Ended) -> Self {
        Self { session: Some(session), ended }
    }

    pub(crate) fn hand_over(mut self) -> S {
        self.session.take().expect("a held session is handed over once")
    }
}

impl<S: Session> Deref for Held<'_, S> {
    type Target = S;
    fn deref(&self) -> &S {
        self.session.as_ref().expect("a held session is open")
    }
}

impl<S: Session> DerefMut for Held<'_, S> {
    fn deref_mut(&mut self) -> &mut S {
        self.session.as_mut().expect("a held session is open")
    }
}

impl<S: Session> Drop for Held<'_, S> {
    fn drop(&mut self) {
        if let Some(mut s) = self.session.take() {
            let settled = s.settle();
            *self.ended.0.borrow_mut() = Some([settled, s.close()]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A session that settles and closes as told, and counts its closes.
    struct Fake<'a>(Result<(), String>, Result<(), String>, &'a RefCell<u32>);

    impl Session for Fake<'_> {
        fn settle(&mut self) -> Result<(), String> {
            self.0.clone()
        }
        fn close(self) -> Result<(), String> {
            *self.2.borrow_mut() += 1;
            self.1
        }
    }

    fn refusals() -> Vec<String> {
        let tiles = PacketError::Tiles { node: 4, tiles: 9, completions: 9, total: 130, limit: 127 };
        let sdk = [PacketError::CommandSpace, PacketError::CompactTableSpace, PacketError::Length, PacketError::Completion, tiles].map(|e| e.to_string());
        let others = ["shared HBM top pages occupied by active prepared DAGs", "insufficient shared HBM for kernel code window"].map(String::from);
        sdk.into_iter().chain(others).chain([super::super::direct_hbm::no_room("no room for a prompt tile")]).collect()
    }

    /// A caller tries again, and a load counts as refused, only behind a preparation that was undone whole.
    #[test]
    fn cleanup_errors_of_an_undo_are_no_refusal() {
        for e in refusals() {
            let whole = preparation_failed(e.as_str(), Ok::<_, Boxed>(()));
            assert_eq!(whole.to_string(), e);
            assert!(is_refused(&told(whole.to_string(), Ok(()))), "{e}");
            let left = preparation_failed(e.as_str(), Err("slot 3; then slot 5")).to_string();
            assert!(left.starts_with(&e) && left.ends_with("slot 3; then slot 5)"), "{left}");
            // (whatever wraps it on its way, a session that settles does not make it one)
            assert!(!is_refused(&told(format!("prepare lane 2: {left}, after 40 programs"), Ok(()))), "{left}");
        }
        let typed = preparation_failed(PacketError::CommandSpace, Ok::<_, Boxed>(()));
        assert_eq!(typed.downcast_ref(), Some(&PacketError::CommandSpace));
        assert!(!preparation_failed(PacketError::CommandSpace, Err("slot 3")).is::<PacketError>());
    }

    /// The one rule of all workers: a refusal gives the card back only where the session settled, and
    /// nothing was told behind it. Each `false` is a real fault or an unknown one.
    #[test]
    fn only_a_refusal_of_a_settled_session_gives_the_card_back() {
        let bad = || Err("DAG session tainted by previous hardware or transfer error".to_string());
        for e in refusals() {
            let why = format!("Muse Glimmer Direct load: prepare block 3: {e}, after 40 programs in 812 of 32768 command pages");
            let good = told(why.clone(), Ok(()));
            assert!(is_refused(&good) && is_refused(&format!("Gemma 4 Direct load: {good}")), "{good}");
            assert_eq!(told(good.clone(), Ok(())), good, "marked once");
            assert!(!is_refused(&why), "nobody asked the session");
            assert!(!is_refused(&told(why.clone(), bad())), "an operation of the card failed");
            assert!(!is_refused(&told(good.clone(), bad())), "one failed behind the mark");
            assert!(!is_refused(&load_failed(good.clone(), Err("SCAL"))), "the close failed");
            assert!(!is_refused(&told(load_failed(good, Err("SCAL")), Ok(()))), "a failed close stays failed");
            assert!(!is_refused(&told(format!("{why} ({ALSO}release program: tainted)"), Ok(()))), "a release failed");
        }
        for fault in ["layers.3.mlp.weight reads back wrong at byte 4096", "DAG command page readback mismatch", "wait for completion timed out", "bad weights", ""] {
            assert!(!is_refused(&told(fault.into(), Ok(()))), "{fault}");
        }
    }

    /// A program of a bad length may be our own mistake: its error does not send the reader to a smaller load.
    #[test]
    fn only_a_reason_that_is_surely_room_says_that_the_load_does_not_fit() {
        for (e, room) in [(PacketError::CommandSpace, true), (PacketError::CompactTableSpace, true), (PacketError::Length, false), (PacketError::Completion, false)] {
            let why = told(e.to_string(), Ok(()));
            assert!(is_refused(&why) && why.contains("does not fit") == room, "{why}");
        }
    }

    #[test]
    fn an_open_without_memory_is_a_refusal_and_any_other_failed_open_is_not() {
        let open = |code: i32| format!("open Direct SCAL: hlthunk_open failed (-1), last OS error = {}, attempts = 6", std::io::Error::from_raw_os_error(code));
        assert!(is_refused(&open(12)));
        assert!(![5, 16, 19].map(open).iter().any(|e| is_refused(e)), "a card that is busy, gone or broken");
        for text in [
            "insufficient global_hbm free memory: requested 9 bytes (8 user + 1 private), available 7 bytes (total 9)",
            "insufficient pool \"hbm_shared\": requested 9 bytes, available 7 bytes (total 9)",
            "insufficient free hbm_shared for the smallest stock command plan",
        ] {
            assert!(is_refused(text), "{text}");
            assert!(!is_refused(&format!("{text}. Device cleanup failed scal_free returned 1")), "it was not taken back");
        }
        assert!(!is_refused("scal_init returned 1"));
    }

    #[test]
    fn a_failed_operation_leaves_a_note_and_a_refusal_none() {
        let closes = RefCell::new(0);
        let run = |settled: Result<(), String>| {
            let note = Mutex::new(None);
            let why = settled_or_noted(PacketError::CommandSpace.to_string(), &mut Fake(settled, Ok(()), &closes), &note);
            (is_refused(&why), note.into_inner().unwrap().is_some_and(|n: String| n == why))
        };
        assert_eq!(run(Ok(())), (true, false));
        assert_eq!(run(Err("tainted".into())), (false, true));
    }

    #[test]
    fn a_held_session_is_closed_once_unless_it_is_handed_over() {
        let load = |settled: Result<(), String>, closed: Result<(), String>, e: Option<&str>| {
            let (closes, ended) = (RefCell::new(0), Ended::default());
            let r = (|| -> Result<Fake<'_>, String> {
                let held = Held::new(Fake(settled, closed, &closes), &ended);
                e.map_or(Ok(()), |e| Err(e.to_string()))?;
                Ok(held.hand_over())
            })();
            let r = r.map(drop).map_err(|e| ended.told(e));
            (r.map_err(|e| is_refused(&e)), closes.into_inner())
        };
        let full = PacketError::CommandSpace.to_string();
        assert_eq!(load(Ok(()), Ok(()), None), (Ok(()), 0));
        assert_eq!(load(Ok(()), Ok(()), Some(&full)), (Err(true), 1));
        assert_eq!(load(Err("tainted".into()), Ok(()), Some(&full)), (Err(false), 1));
        assert_eq!(load(Ok(()), Err("SCAL".into()), Some(&full)), (Err(false), 1));
        assert_eq!(load(Ok(()), Ok(()), Some("reads back wrong at byte 0")), (Err(false), 1));
        assert_eq!(Ended::default().told("refused before the open"), "refused before the open");
    }
}

//! A workspace that a model's steps and its picture encoder take turns in.
//!
//! A step leaves nothing there that a later request reads, and the encoder's rows are on the host before
//! the next step. So the pictures of a request may be encoded where its steps will work, but only
//! before the first of them: what a step leaves for its drafter and its readouts lies there too.
//!
//! Today nothing is in flight beside the encoder: it takes the card's session exclusively, every launch
//! and transfer of a model returns when the card is done, and work submitted ahead
//! (`DagSession::with_flights`) holds the session until it is drained. The room does not rely on that:
//! whoever launches a step holds its [`Running`] until the card is done and what the step left is read,
//! and as long as one is held nothing is lent.
use super::Result;
use std::{marker::PhantomData, sync::Arc};

/// The workspace of a model's steps.
#[derive(Default)]
pub(crate) struct Room {
    /// A step of the request has run.
    stepped: bool,
    /// Loans given so far.
    loans: u64,
    /// One more holder for every step that still works or is still to be read.
    running: Arc<()>,
}

/// A step from before its launch until the card is done with it and its results are read.
/// What a step returns holds it, so it lasts until the last reader of the step's workspace is done.
#[must_use = "a step that nobody holds counts as finished"]
#[derive(Clone, Debug)]
pub(crate) struct Running(#[allow(dead_code)] Arc<()>);

/// Leave to encode in the workspace. While it lasts no step can be marked ([`Room::step`]).
pub(crate) struct Loan<'a>(PhantomData<&'a mut Room>);

impl Room {
    // TODO(rusty-bends-overhaul): nobody works in the room, or has yet to read there, when a request begins.
    fn quiet(&self) -> Result<()> {
        if Arc::strong_count(&self.running) > 1 {
            return Err("a step still works in the workspace, or its results are not read".into());
        }
        Ok(())
    }

    /// A request begins: every launch of the one before is drained and its results are read.
    pub(crate) fn request(&mut self) -> Result<()> {
        self.quiet()?;
        self.stepped = false;
        Ok(())
    }

    /// Before the launch of a step.
    pub(crate) fn step(&mut self) -> Running {
        self.stepped = true;
        Running(self.running.clone())
    }

    /// Lends it between two steps of several lanes: what the last one left has been read.
    pub(crate) fn between(&mut self) -> Result<Loan<'_>> {
        self.request()?;
        self.lend()
    }

    // TODO(rusty-bends-overhaul): a loan exists only between the beginning of a request and its first step.
    pub(crate) fn lend(&mut self) -> Result<Loan<'_>> {
        self.quiet()?;
        if self.stepped {
            return Err("the workspace of the steps holds what a step of this request left there".into());
        }
        self.loans += 1;
        Ok(Loan(PhantomData))
    }

    /// The loans given so far. Whoever keeps something in the workspace from step to step compares it
    /// with the number of its last step: after another loan nothing there is as it was.
    pub(crate) fn loans(&self) -> u64 {
        self.loans
    }
}

/// Refuses an encoder that works in the workspace of the steps (`borrowed`) without leave.
// TODO(rusty-bends-overhaul): an encoder without a workspace of its own runs only under a loan.
pub(super) fn may_run(borrowed: bool, loan: Option<&Loan<'_>>) -> Result<()> {
    if borrowed && loan.is_none() {
        return Err("the vision encoder works in the workspace of the steps, which nobody lent it".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_steps_lend_their_workspace_only_before_the_first_of_a_request() {
        let mut room = Room::default();
        assert!(room.lend().is_ok() && room.lend().is_ok());
        assert_eq!(room.loans(), 2);
        drop(room.step());
        assert!(room.lend().is_err());
        // (a refused loan changes nothing)
        assert!(room.lend().is_err());
        assert_eq!(room.loans(), 2);
        room.request().unwrap();
        assert!(room.lend().is_ok());
        // an encoder there runs under a loan alone, one with a workspace of its own always
        assert!(may_run(true, None).is_err() && may_run(true, room.lend().ok().as_ref()).is_ok());
        assert!(may_run(false, None).is_ok());
    }

    #[test]
    fn nothing_is_lent_while_the_completion_of_a_step_is_pending() {
        use std::sync::mpsc::channel;
        let mut room = Room::default();
        // two steps on a card that reports the end of each only when told to
        let (first, second) = (room.step(), room.step());
        let card = |step: Running| {
            let (end, ended) = channel::<()>();
            (end, std::thread::spawn(move || (ended.recv().unwrap(), drop(step)).0))
        };
        let ((end_first, first), (end_second, second)) = (card(first), card(second));
        assert!(room.request().is_err() && room.lend().is_err());
        end_second.send(()).unwrap();
        second.join().unwrap();
        // (one of them is not done yet, and the refused request has not begun)
        assert!(room.request().is_err() && room.lend().is_err());
        end_first.send(()).unwrap();
        first.join().unwrap();
        assert!(room.lend().is_err());
        room.request().unwrap();
        assert!(room.lend().is_ok());
    }
}

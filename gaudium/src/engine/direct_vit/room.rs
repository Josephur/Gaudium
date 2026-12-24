//! A workspace that a model's steps and its picture encoder take turns in.
//!
//! A step leaves nothing there that a later request reads, and the encoder's rows are on the host before
//! the next step. So the pictures of a request may be encoded where its steps will work, but only
//! before the first of them: what a step leaves for its drafter and its readouts lies there too.
//!
//! Nothing can be in flight beside the encoder: it takes the card's session exclusively, every launch and
//! transfer of a model returns when the card is done, and work submitted ahead (`DagSession::with_flights`)
//! holds the session until it is drained. What remains to be kept, and is kept here, is the content.
use super::Result;
use std::marker::PhantomData;

/// The workspace of a model's steps.
#[derive(Default)]
pub(crate) struct Room {
    /// A step of the request has run.
    stepped: bool,
}

/// Leave to encode in the workspace. While it lasts no step can be marked ([`Room::step`]).
pub(crate) struct Loan<'a>(PhantomData<&'a mut Room>);

impl Room {
    /// A request begins: every launch of the one before is drained and its results are read.
    pub(crate) fn request(&mut self) {
        self.stepped = false;
    }

    /// Before the launch of a step.
    pub(crate) fn step(&mut self) {
        self.stepped = true;
    }

    // TODO(rusty-bends-overhaul): a loan exists only between the beginning of a request and its first step.
    pub(crate) fn lend(&mut self) -> Result<Loan<'_>> {
        if self.stepped {
            return Err("the workspace of the steps holds what a step of this request left there".into());
        }
        Ok(Loan(PhantomData))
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
        room.step();
        assert!(room.lend().is_err());
        // (a refused loan changes nothing)
        assert!(room.lend().is_err());
        room.request();
        assert!(room.lend().is_ok());
        // an encoder there runs under a loan alone, one with a workspace of its own always
        assert!(may_run(true, None).is_err() && may_run(true, room.lend().ok().as_ref()).is_ok());
        assert!(may_run(false, None).is_ok());
    }
}

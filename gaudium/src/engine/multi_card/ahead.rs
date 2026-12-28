//! Which waiting command a card prepares while the card before it still works on the input.

use super::worker::WorkerCmd;

/// Remembers what was prepared, so that a card waiting in a loop prepares each command once.
#[derive(Debug, Default)]
pub(super) struct Ahead {
    step: Option<u64>,
    tile: Option<u64>,
}

impl Ahead {
    /// The command to prepare now, if any. `step` and `tile` are the next of their kind whose input
    /// is not here yet. While a step waits no tile is prepared: that can take a second, and the
    /// input of the step may arrive at any moment.
    // TODO(rusty-bends-overhaul): every sequence number is returned at most once while it stays at
    // the front, a tile is never returned beside a waiting step, and only commands that carry a
    // sequence number are returned.
    pub(super) fn pick<'a>(
        &mut self,
        step: Option<&'a WorkerCmd>,
        tile: Option<&'a WorkerCmd>,
    ) -> Option<&'a WorkerCmd> {
        let (cmd, done) = match (step, tile) {
            (Some(s), _) => (s, &mut self.step),
            (None, Some(t)) => (t, &mut self.tile),
            (None, None) => return None,
        };
        let seq = cmd.step_seq()?;
        if *done == Some(seq) {
            return None;
        }
        *done = Some(seq);
        Some(cmd)
    }
}

#[cfg(test)]
#[path = "ahead_tests.rs"]
mod tests;

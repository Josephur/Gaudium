//! What earlier requests may have left in the K/V rows a prompt has not written.
//!
//! A step that reads the cache in place ([`super::super::in_place`]) reads whole chunks of rows and gives
//! those past the cursor a weight of exactly 0: every prompt tile near the start of the context does, and a
//! reply step where a load of one lane has the programs for it. That leaves no trace of a finite row, but 0
//! times NaN or infinity is NaN. The other reply steps read no row past the cursor. (Their groups of eight
//! give a weight of 0 to values an earlier step copied: [`super::super::groups::Values`].) So the rows stay as
//! they are between two requests as long as every step with scores gave finite ones, and are cleared
//! otherwise.

/// A value that is not finite before the last layer reaches the recurrent state, and with it every later row:
/// any non-finite score in the last row makes its greedy readout return token 0 (`ga_argmax_gaudi2.c`).
/// Its scores tell it from a real 0.
///
/// One that first appears in the output of the layer before the last is in its own row and in the last
/// layer's K/V only. The scores of the last row show it if that row is the one, or picks its block. If they do
/// not, it stays unseen until a step with scores that reads it finds it: nothing behind the last layer
/// feeds K/V or state, so the worst is one reply with wrong tokens (its steps read the row too, until they
/// have written it), and the rows are cleared behind that request.
#[derive(Default)]
pub(super) struct OldRows {
    /// A step has run whose scores nobody has read: it is still running, failed, or has none.
    unread: bool,
    /// The last one of an earlier request was such a step: a cancelled prompt ended with it.
    left: bool,
    /// Scores that are not finite, or a request that failed on the card.
    bad: bool,
}

impl OldRows {
    /// A request starts.
    pub(super) fn begin(&mut self) {
        self.left |= std::mem::take(&mut self.unread);
    }

    /// A step that writes rows starts.
    pub(super) fn step(&mut self) {
        self.unread = true;
    }

    /// The step is over. `finite`: whether the scores of its rows are, of a prompt tile those of the last.
    // TODO(rusty-bends-overhaul): behind a step whose last row has scores that are not finite, and behind one
    // whose scores nobody read, `unsure` holds until the rows are cleared.
    // (A wide prompt tile has no scores, and the card says nothing: the router gives a row that is NaN real
    // experts with the weights NaN. Its recurrent state goes to the tiles behind it, and so to the prompt's
    // last row, which has scores.)
    pub(super) fn read(&mut self, finite: bool) {
        self.bad |= !finite;
        self.unread = false;
    }

    /// The request ended with an error of the card or of the engine.
    pub(super) fn failed(&mut self) {
        self.bad = true;
    }

    /// Whether nothing on the card may be gone on from.
    pub(super) fn bad(&self) -> bool {
        self.bad
    }

    /// Whether a prompt that is read from its first row needs cleared rows.
    pub(super) fn unsure(&self) -> bool {
        self.bad || self.unread || self.left
    }

    /// Every row is zero.
    pub(super) fn cleared(&mut self) {
        *self = Self::default();
    }
}

/// Which of the rows behind which a step picked `tokens` may have scores that are not finite. The pick of
/// such a row is token 0 (`ga_argmax_gaudi2.c`), so only the scores of these are read to know.
pub(super) fn asked(tokens: &[i32]) -> impl Iterator<Item = usize> + '_ {
    tokens.iter().enumerate().filter(|(_, &t)| t == 0).map(|(row, _)| row)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A card of one layer: a row's value is its token, every row reads a chunk of 8 rows, those past it with
    /// weight 0, and the pick is 0 when the score is no number.
    #[derive(Default)]
    struct Card {
        rows: [f32; 16],
        old: OldRows,
        score: f32,
    }

    impl Card {
        fn step(&mut self, at: usize, values: &[f32], wide: bool) -> i32 {
            self.old.step();
            self.rows[at..at + values.len()].copy_from_slice(values);
            let last = at + values.len();
            let chunk = &self.rows[..last.next_multiple_of(8)];
            self.score = chunk.iter().enumerate().map(|(i, v)| v * if i < last { 1.0 } else { 0.0 }).sum();
            let pick = if self.score.is_finite() { self.score as i32 } else { 0 };
            if !wide {
                self.old.read(asked(&[7, pick]).all(|_| self.score.is_finite()));
            }
            pick
        }

        /// A fresh prompt, with the rule or without it.
        fn reply(&mut self, rule: bool) -> f32 {
            if rule && self.old.unsure() {
                self.rows = [0.0; 16];
                self.old.cleared();
            }
            self.step(0, &[1.0, 2.0], false);
            self.step(2, &[3.0], false);
            self.score
        }
    }

    /// NaN or infinity in a row a reply wrote is cleared before the next prompt, which then replies as on an
    /// untouched card. Without the rule it does not. Finite rows stay, and change nothing.
    #[test]
    fn a_row_that_is_not_finite_never_reaches_the_next_prompt() {
        let cold = Card::default().reply(true);
        for (value, spoils) in [(f32::NAN, true), (f32::INFINITY, true), (f32::NEG_INFINITY, true), (5.0, false), (-0.0, false)] {
            for rule in [true, false] {
                let mut card = Card::default();
                card.reply(rule);
                card.step(3, &[4.0, value], false);
                assert_eq!((card.old.bad(), card.old.unsure()), (spoils, spoils), "{value}");
                assert_eq!(card.reply(rule) == cold, rule || !spoils, "{value} {rule}");
                assert_eq!(card.rows[4].to_bits(), if spoils && rule { 0 } else { value.to_bits() });
            }
        }
    }

    /// A step nobody read the scores of, and a failed request, clear the rows; a real token 0 does not.
    #[test]
    fn rows_stay_only_behind_scores_that_were_read() {
        assert_eq!(asked(&[0, 5, 0, 7]).collect::<Vec<_>>(), [0, 2]);
        assert_eq!(asked(&[3, 5]).count(), 0);
        let mut old = OldRows::default();
        assert!(!old.unsure());
        old.step();
        assert!(old.unsure() && !old.bad());
        old.read(true);
        assert!(!old.unsure());
        old.step();
        old.read(false);
        old.step();
        old.read(true);
        assert!(old.bad(), "a later good step does not take it back");
        old.cleared();
        assert!(!old.unsure());
        // (a prompt cancelled behind such a step: what the next request reads says nothing about its rows)
        old.step();
        old.begin();
        old.step();
        old.read(true);
        old.begin();
        assert!(old.unsure() && !old.bad());
        old.cleared();
        old.failed();
        assert!(old.bad());
    }
}

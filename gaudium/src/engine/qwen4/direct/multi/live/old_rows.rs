//! What earlier requests may have left in the K/V rows a prompt has not written.
//!
//! A prompt tile that reads the cache in place ([`super::super::in_place`]) reads whole chunks of rows and
//! gives those past its cursor a weight of exactly 0. That leaves no trace of a finite row, but 0 times NaN
//! or infinity is NaN. (The gather of the other steps copies visible rows only.) So the rows stay as they are
//! between two requests as long as every step with scores gave finite ones, and are cleared otherwise.

/// A value that is not finite before the last layer reaches the recurrent state, and with it every later row:
/// no score of the last row is a number, and the greedy readout of such a row is token 0
/// (`ga_argmax_gaudi2.c`). Its scores tell it from a real 0.
///
/// One that first appears in the output of the layer before the last is in its own row and in the last
/// layer's K/V only. The scores of the last row show it if that row is the one, or picks its block. If they do
/// not, it stays unseen until a tile with scores that reads in place finds it: nothing behind the last layer
/// feeds K/V or state, so the worst is one wrong first token, and the rows are cleared behind that request.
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

    /// The step is over, and its card picks behind the rows are `tokens`. `finite`: whether the scores of
    /// the last row are, asked only when that pick says they may not be.
    // TODO(rusty-bends-overhaul): behind a step whose last row has scores that are not finite, and behind one
    // whose scores nobody read, `unsure` holds until the rows are cleared.
    // (A wide prompt tile has no scores. It ends in expert routing, where NaN is an error of the card, and
    // hands its recurrent state to the tiles behind it.)
    pub(super) fn read<E>(&mut self, tokens: &[i32], finite: impl FnOnce() -> Result<bool, E>) -> Result<(), E> {
        if tokens.last().is_none_or(|&t| t == 0) && !finite()? {
            self.bad = true;
        }
        self.unread = false;
        Ok(())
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
                self.old.read(&[7, pick], || Ok::<_, ()>(self.score.is_finite())).unwrap();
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

    /// A step nobody read the scores of, and a failed request, clear the rows; a real token 0 does not, and
    /// its scores are the only ones asked for.
    #[test]
    fn rows_stay_only_behind_scores_that_were_read() {
        let mut old = OldRows::default();
        assert!(!old.unsure());
        old.step();
        assert!(old.unsure() && !old.bad());
        old.read(&[0, 5], || -> Result<bool, ()> { panic!("not asked") }).unwrap();
        assert!(!old.unsure());
        old.step();
        old.read(&[5, 0], || Ok::<_, ()>(true)).unwrap();
        assert!(!old.unsure());
        old.step();
        assert!(old.read(&[0], || Err(())).is_err() && old.unsure());
        old.read(&[0], || Ok::<_, ()>(false)).unwrap();
        old.step();
        old.read(&[3], || Ok::<_, ()>(true)).unwrap();
        assert!(old.bad(), "a later good step does not take it back");
        old.cleared();
        assert!(!old.unsure());
        // (a prompt cancelled behind such a step: what the next request reads says nothing about its rows)
        old.step();
        old.begin();
        old.step();
        old.read(&[3], || Ok::<_, ()>(true)).unwrap();
        old.begin();
        assert!(old.unsure() && !old.bad());
        old.cleared();
        old.failed();
        assert!(old.bad());
    }
}

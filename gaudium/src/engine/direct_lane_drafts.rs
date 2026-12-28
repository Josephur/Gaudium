//! The host's side of the steps that verify the drafts of several lanes: how each lane drafts, the words
//! the card reads before such a step, and what each lane read and chose in it. The loop that calls it is
//! [`super::direct_lanes`]; the programs, their buffers and the drafter are the family's.
use super::direct_lanes::{LanePace, Verified};
use super::shared::spec::width::DraftWidths;
use super::qwen3::prefix_cache::{shared_rows, ImageId};

/// What a word of the card has to itself, so that kernels that write others leave it alone.
pub(super) const LINE: usize = 128;

type Told<T> = std::result::Result<T, &'static str>;

/// How a lane drafts.
#[derive(Default)]
pub(super) struct Drafting {
    /// How many tokens its next step drafts (`None`: its request drafts none).
    policy: Option<DraftWidths>,
    /// The row the drafter goes on from, among the lanes' states (of a drafter that starts from one).
    pub(super) state: u32,
    /// The drafts of its last step and the milliseconds that took.
    last: (u32, f64),
}

impl Drafting {
    /// Of a request that drafts with one of `widths`, widest first (none: it does not).
    pub(super) fn of(widths: &[u64]) -> Self {
        Self { policy: (!widths.is_empty()).then(|| DraftWidths::new(widths)), ..Self::default() }
    }

    pub(super) fn drafts(&self) -> bool {
        self.policy.is_some()
    }

    /// How many tokens a step of the lane alone is to draft with `left` tokens to go: the last one of a
    /// reply is no draft's to guess.
    pub(super) fn own(&self, left: usize) -> Option<u32> {
        self.policy.as_ref().filter(|_| left > 1).map(|p| p.choose() as u32)
    }

    /// The same in a step the lanes share, where a row costs the same whether a draft is in it or not.
    pub(super) fn shared(&self, left: usize) -> Option<u32> {
        self.policy.as_ref().filter(|_| left > 1).map(|p| p.widest() as u32)
    }

    /// The lane took a step with `k` drafts, which took `ms`.
    pub(super) fn stepped(&mut self, k: u32, ms: f64) {
        self.last = (k, ms);
    }

    /// `ms` more went to that step: the drafts behind it, where the drafter runs last.
    pub(super) fn took(&mut self, ms: f64) {
        self.last.1 += ms;
    }

    /// Lane `lane` keeps the first `picked` rows of that step, which was one of all lanes (`round`) or its
    /// own. Returns the drafts it accepted: the row of the step that chose its last token.
    pub(super) fn done(&mut self, lane: usize, picked: usize, round: bool, pace: &mut LanePace) -> Told<usize> {
        let accepted = picked.checked_sub(1).ok_or("a step without a token")?;
        let (k, ms) = self.last;
        let ms = (!round).then_some(ms);
        if let Some(policy) = &mut self.policy {
            policy.observe(u64::from(k), accepted, ms);
        }
        pace.took(lane, ms, picked);
        Ok(accepted)
    }
}

/// Whose rows the drafter's context rings of the lanes hold, for a drafter whose rings are not kept with a
/// prompt's rows. A ring has a row's place by its position alone, so what an earlier request left there
/// looks like a row of the next one.
///
/// A request goes on from a ring only if that was written for its own first tokens and pictures, and for no
/// more of them than it has itself: its prompt then writes over all that is not its own. Else its ring
/// begins with zeros, as for a prompt that is read from the start.
// TODO(rusty-bends-overhaul): no drafter reads a row that was computed from another request's tokens,
// whichever way the rows before the prompt came: from memory, a file, a shelf, another lane or this one.
pub(super) struct Rings(Vec<Ring>);

#[derive(Default)]
struct Ring {
    /// What the lane's ring was written for (`None`: not known, or a prompt is being read into it).
    held: Option<Written>,
    /// The prompt of the lane's request.
    asked: Vec<i32>,
    /// The end of the rows its tiles and steps wrote, padding and refused drafts with them.
    filled: usize,
    /// The end of those the request before it left in the ring it goes on from.
    left: usize,
    /// The row of its last step, until the drafter has the rows of that step.
    open: Option<usize>,
    /// The drafter never got a row where one of those before it may lie still.
    stale: bool,
    /// Its request changed what its rows are computed with, so no mark names them all.
    mixed: bool,
}

impl Ring {
    /// No more rows come for the last step.
    fn closed(&mut self) {
        self.stale |= self.open.take().is_some_and(|pos| pos < self.left);
    }
}

struct Written {
    tokens: Vec<i32>,
    marks: Vec<ImageId>,
    filled: usize,
}

impl Rings {
    pub(super) fn new(lanes: usize) -> Self {
        Self((0..lanes).map(|_| Ring::default()).collect())
    }

    /// Lane `lane` gets a request with this prompt.
    pub(super) fn begins(&mut self, lane: usize, prompt: impl Iterator<Item = i32>) {
        let own = &mut self.0[lane];
        own.closed();
        let held = own.held.take().filter(|_| !own.stale);
        *own = Ring { held, asked: prompt.collect(), ..Ring::default() };
    }

    /// Lane `lane`'s request goes on behind `rows` rows it takes from place `from`: a lane, or a shelf
    /// behind them, which has no ring. Whether that lane's ring may come along; if not, the ring is to be
    /// zeroed. `marks`: what the prompt's rows hold besides its tokens.
    pub(super) fn takes(&mut self, lane: usize, from: usize, rows: usize, marks: &[ImageId]) -> bool {
        if let Some(of) = self.0.get_mut(from) {
            of.closed();
        }
        let asked = &self.0[lane].asked;
        let fits = |w: &&Written| w.tokens.len() <= asked.len() && shared_rows(asked, marks, &w.tokens, &w.marks).1 >= rows as u64;
        let left = self.0.get(from).filter(|r| !r.stale).and_then(|r| r.held.as_ref()).filter(fits).map(|w| w.filled);
        let own = &mut self.0[lane];
        (own.held, own.filled, own.left, own.open, own.stale) = (None, 0, left.unwrap_or(0), None, false);
        left.is_some()
    }

    /// Lane `lane` reads a prompt tile from row `base`, written up to `filled`. (From row 0 on, the ring
    /// began with zeros.)
    pub(super) fn reads(&mut self, lane: usize, base: usize, filled: usize) {
        let own = &mut self.0[lane];
        if base == 0 {
            (own.filled, own.left, own.open, own.stale) = (0, 0, None, false);
        }
        (own.held, own.filled) = (None, own.filled.max(filled));
    }

    /// Lane `lane`'s ring holds the end of its prompt, of which `rows` rows were read.
    pub(super) fn read(&mut self, lane: usize, rows: usize, marks: Vec<ImageId>) {
        let own = &mut self.0[lane];
        own.held = own.asked.get(..rows).filter(|_| !own.mixed).map(|t| Written { tokens: t.to_vec(), marks, filled: own.filled.max(own.left) });
        if own.left <= rows {
            own.left = 0;
        }
    }

    /// The steering of lane `lane` changes while its request runs: some rows of its ring are of one dose and
    /// some of another, also if the first comes back. No other request goes on from them.
    // TODO(rusty-bends-overhaul): a ring whose rows were not all computed under the marks of its record
    // has no record, until the lane's next request writes it.
    pub(super) fn mixes(&mut self, lane: usize) {
        let own = &mut self.0[lane];
        (own.held, own.mixed) = (None, true);
    }

    /// A step reads `token` at row `pos` of lane `lane`. Its ring has that row only once [`Self::wrote`]
    /// says so.
    pub(super) fn steps(&mut self, lane: usize, pos: usize, token: i32) {
        let own = &mut self.0[lane];
        own.closed();
        own.open = Some(pos);
        own.held = own.held.take().filter(|w| pos <= w.tokens.len()).map(|mut w| {
            w.tokens.truncate(pos);
            w.tokens.push(token);
            w
        });
    }

    /// Lane `lane`'s drafter takes the rows of its last step, up to `end`, into the ring.
    pub(super) fn wrote(&mut self, lane: usize, end: usize) {
        let own = &mut self.0[lane];
        own.open = None;
        if let Some(w) = &mut own.held {
            w.filled = w.filled.max(end);
        }
    }

    /// The step before chose `tokens` behind the row that lane `lane` read.
    pub(super) fn chose(&mut self, lane: usize, tokens: &[i32]) {
        if let Some(w) = &mut self.0[lane].held {
            w.tokens.extend_from_slice(tokens);
        }
    }

    /// Whether lane `lane`'s ring is to be zeroed before its drafter reads it again; it counts as done.
    pub(super) fn cleans(&mut self, lane: usize) -> bool {
        let own = &mut self.0[lane];
        own.closed();
        let stale = std::mem::take(&mut own.stale);
        if stale {
            own.left = 0;
        }
        stale
    }
}

/// Appends a line that begins with `word`.
pub(super) fn line(out: &mut Vec<u8>, word: u32) {
    let at = out.len();
    out.resize(at + LINE, 0);
    out[at..at + 4].copy_from_slice(&word.to_le_bytes());
}

/// The word at byte `at` of what the host read back.
pub(super) fn word_at(raw: &[u8], at: usize) -> Told<u32> {
    raw.get(at..at + 4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes).ok_or("a short draft readback")
}

/// The host's words of a drafted step of all lanes, a line each: every lane's position, the state its
/// drafts start from, and its last token in each of its `rows` (the drafts go over all but the first).
pub(super) fn round_words(at: &[u32], states: &[u32], tokens: &[u32], rows: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(at.len() * (2 + rows) * LINE);
    at.iter().chain(states).for_each(|&w| line(&mut out, w));
    tokens.iter().for_each(|&t| (0..rows).for_each(|_| line(&mut out, t)));
    out
}

/// What lane `lane` of `lanes` read and chose in a drafted step of `rows` rows each, `k` of them drafts:
/// `raw` begins with the lines of the tokens and ends with the lines of the choices.
// TODO(rusty-bends-overhaul): a lane's reply holds its own rows alone, its last token and `k` drafts.
pub(super) fn round_reply(raw: &[u8], lanes: usize, lane: usize, rows: usize, last: i32, k: usize) -> Told<Verified> {
    let choices = raw.len().checked_sub((lanes * rows * 4).next_multiple_of(LINE)).ok_or("a short readback")?;
    let token = |row: usize| word_at(raw, (lane * rows + row) * LINE).map(|x| x as i32);
    let choice = |row: usize| word_at(raw, choices + (lane * rows + row) * 4).map(|x| x as i32);
    if lane >= lanes || k >= rows {
        return Err("rows of another lane");
    }
    let input = std::iter::once(Ok(last)).chain((1..=k).map(token)).collect::<Told<_>>()?;
    Ok(Verified { input, greedy: (0..=k).map(choice).collect::<Told<_>>()? })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lane_drafts_what_its_request_has_left_and_goes_on_from_the_row_that_chose() {
        let mut pace = LanePace::new(2);
        let mut none = Drafting::of(&[]);
        assert!(!none.drafts() && none.own(9).is_none() && none.shared(9).is_none());
        let mut own = Drafting::of(&[6, 2]);
        assert!(own.drafts() && own.own(1).is_none() && own.shared(1).is_none());
        assert_eq!((own.shared(2), own.own(2)), (Some(6), Some(6)));
        own.stepped(6, 10.0);
        assert_eq!(own.done(1, 4, true, &mut pace), Ok(3));
        assert_eq!(none.done(0, 1, true, &mut pace), Ok(0));
        assert!(own.done(1, 0, true, &mut pace).is_err());
    }

    #[test]
    fn a_drafted_steps_words_reach_and_leave_the_lanes_that_asked() {
        let out = round_words(&[5, 6], &[7, 8], &[1, 2], 3);
        let words: Vec<u32> = out.chunks(LINE).map(|l| word_at(l, 0).unwrap()).collect();
        assert_eq!(words, [5, 6, 7, 8, 1, 1, 1, 2, 2, 2]);
        // the tokens come back with drafts over them, then a line of other words, then the choices
        let mut raw = Vec::new();
        [1, 11, 12, 2, 21, 22, 99].into_iter().for_each(|w| line(&mut raw, w));
        let at = raw.len();
        (100..106u32).for_each(|w| raw.extend(w.to_le_bytes()));
        raw.resize(at + LINE, 0);
        let of = |lane, k| round_reply(&raw, 2, lane, 3, 2, k).map(|v| (v.input, v.greedy));
        assert_eq!(of(1, 2), Ok((vec![2, 21, 22], vec![103, 104, 105])));
        assert_eq!(of(1, 0), Ok((vec![2], vec![103])));
        assert!(of(2, 0).is_err() && of(0, 3).is_err());
    }
}

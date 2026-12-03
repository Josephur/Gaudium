//! Prompt lookup for every chain drafter: the lookup rows a step appends to the next block's ids
//! (`dspine::append_lookup_tail`), and the host's own search of the request's tokens.
//!
//! This is a child module of `engine::qwen3::spec` (declared there with `#[path]`).
//!
//! The card lays the rows out; a step that verifies them costs the rows whether a match was found
//! or not. The gated DSpine steps report the match with their step (`spec::GateReport`). A step
//! without a gate reports nothing, so the host searches the tokens it has read back: while the
//! request's last tokens occurred before, a copy usually continues for many tokens, and that
//! signal is one step old at most. It only selects the acceptance record the width policy reads
//! (`spec::SignalPolicy`): a false signal costs the rows of one step, never a token.

use std::collections::HashMap;

use crate::verified::{ds_lookup_extends, LookupMode};

/// How a step appends its lookup rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookupTail {
    /// The kernels of a longer match or a branch, instead of the classic search.
    pub x: bool,
    /// Ids a step hands to the next one: the block's, then the lookup rows.
    pub ids: u64,
    /// Tokens of the longest match the `x` search counts.
    pub cap: u64,
    /// Tokens a match needs after a whole block.
    pub nmin: u64,
    /// Where the rows start when the gated walk cut its chain, the tokens a match needs there and
    /// the most rows laid out (gated steps only).
    pub branch: LookupMode,
    pub branch_min: u64,
    pub branch_rows: u64,
}

/// The lookup rows of a drafter without a gate (DFlash2, an MTP chain).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LookupOpts {
    /// Rows after the block (0 = none).
    pub rows: u64,
    /// Tokens of the longest match the search counts.
    pub cap: u64,
}

impl LookupOpts {
    /// The options of a run for a drafter whose block has `block` rows: `--draft-lookup` and
    /// `--draft-lookup-match` (default: the longest the search can count).
    pub fn of(opts: &crate::engine::step_opts::StepOpts, block: u64) -> Result<Self, String> {
        let rows = opts.draft_lookup.unwrap_or(0);
        let max = super::SPEC_MAX_ROWS;
        if !crate::verified::ds_step_rows_fit(block, rows, max) {
            return Err(format!(
                "--draft-lookup {rows}: a step has at most {max} rows: a block of two or more (here {block}) and the lookup rows"
            ));
        }
        if opts.draft_lookup_check {
            return Err("--draft-lookup-check: checks the DSpine drafter's lookup rows".into());
        }
        let asked = opts.draft_lookup_match;
        if rows == 0 && asked.is_some() {
            return Err("--draft-lookup-match: needs --draft-lookup".into());
        }
        Ok(Self {
            rows,
            cap: asked.unwrap_or(super::dspine::LOOKUP_MATCH_MAX),
        })
    }

    /// The tail of a step whose block has `block` rows (`None` without lookup rows).
    pub fn tail(&self, block: u64) -> Option<LookupTail> {
        (self.rows > 0).then(|| LookupTail {
            x: true,
            ids: crate::verified::ds_step_ids(block, self.rows),
            cap: self.cap,
            nmin: super::dspine::LOOKUP_NMIN,
            branch: LookupMode::LookTail,
            branch_min: 0,
            branch_rows: 0,
        })
    }
}

/// The request's tokens with an index of their 4-grams: does the sequence end in tokens that
/// occurred before? Image and video positions carry -1 and match nothing.
#[derive(Debug, Clone, Default)]
pub struct HostLookup {
    seq: Vec<i32>,
    /// Most recent end position of every 4-gram before the sequence's own last one.
    last: HashMap<[i32; HostLookup::GRAM], usize>,
}

impl HostLookup {
    /// Tokens of the shortest match that counts.
    pub const GRAM: usize = 4;

    pub fn new(history: &[i32]) -> Self {
        let mut s = Self::default();
        for &t in history {
            s.push(t);
        }
        s
    }

    fn gram(&self, end: usize) -> Option<[i32; Self::GRAM]> {
        let g: [i32; Self::GRAM] = self.seq.get((end + 1).checked_sub(Self::GRAM)?..=end)?.try_into().ok()?;
        g.iter().all(|&t| ds_lookup_extends(t < 0, true)).then_some(g)
    }

    pub fn push(&mut self, tok: i32) {
        // the gram that ended the sequence becomes an earlier one
        if let Some(end) = self.seq.len().checked_sub(1) {
            if let Some(g) = self.gram(end) {
                self.last.insert(g, end);
            }
        }
        self.seq.push(tok);
    }

    /// Did the last tokens occur earlier in the request?
    pub fn matches(&self) -> bool {
        self.seq
            .len()
            .checked_sub(1)
            .and_then(|end| self.gram(end))
            .is_some_and(|g| self.last.contains_key(&g))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_host_search_finds_repeated_ends_and_never_an_image_span() {
        let mut h = HostLookup::new(&[1, 2, 3, 4, 5, 6, 7]);
        assert!(!h.matches());
        for t in [2, 3, 4] {
            h.push(t);
            assert!(!h.matches());
        }
        h.push(5);
        assert!(h.matches());
        h.push(9);
        assert!(!h.matches());
        // the sequence's own last gram is not a match of itself
        assert!(!HostLookup::new(&[1, 2, 3, 4]).matches());
        // image positions (-1) match nothing
        assert!(!HostLookup::new(&[-1, -1, -1, -1, -1, -1]).matches());
        assert!(!HostLookup::new(&[7, -1, 8, 9, 7, -1, 8, 9]).matches());
        // a constant run continues itself
        assert!(HostLookup::new(&[5, 5, 5, 5, 5]).matches());
    }

    #[test]
    fn lookup_rows_fit_a_step_behind_the_block() {
        let mut o = crate::engine::step_opts::StepOpts::default();
        assert_eq!(LookupOpts::of(&o, 8).unwrap().tail(8), None);
        o.draft_lookup = Some(8);
        let t = LookupOpts::of(&o, 8).unwrap().tail(8).unwrap();
        assert_eq!((t.ids, t.cap, t.x), (16, 16, true));
        o.draft_lookup = Some(25);
        assert!(LookupOpts::of(&o, 8).is_err());
        o.draft_lookup = None;
        o.draft_lookup_match = Some(8);
        assert!(LookupOpts::of(&o, 8).is_err());
    }
}

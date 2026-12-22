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

/// Minimum suffix match length for Direct host prompt lookup (`GAUDIUM_DIRECT_PROMPT_LOOKUP`).
/// Default `Some(5)`; `0` disables prompt lookup; `4..=32` sets an explicit minimum match length.
pub fn prompt_lookup_min() -> Option<usize> {
    parse_prompt_lookup_min(std::env::var("GAUDIUM_DIRECT_PROMPT_LOOKUP").ok().as_deref())
}

fn parse_prompt_lookup_min(value: Option<&str>) -> Option<usize> {
    match value {
        None => Some(5),
        Some(v) => match v.trim().parse::<usize>().ok()? {
            0 => None,
            n => Some(n.clamp(SuffixLookup::GRAM, 32)),
        },
    }
}

/// Lossless longest-suffix prompt lookup for Direct-SCAL block verifiers.
///
/// Maintains an O(1)-per-token hash chain over 4-grams of the request history
/// (prompt + emitted tokens, ignoring negative/image tokens) and returns a
/// candidate continuation whenever a suffix of length `>= nmin` occurred earlier.
/// Because every returned token is still verified by the target's exact block pass,
/// output tokens remain bit-for-bit identical to K=0 at the same precision.
#[derive(Debug, Clone, Default)]
pub struct SuffixLookup {
    seq: Vec<i32>,
    /// Most recent end index of each 4-gram strictly before the current tail.
    head: HashMap<[i32; SuffixLookup::GRAM], u32>,
    /// Per-position link to the previous end index of the same 4-gram (`u32::MAX` = none).
    prev: Vec<u32>,
}

impl SuffixLookup {
    /// Indexed anchor n-gram width.
    pub const GRAM: usize = 4;
    /// Maximum earlier occurrences inspected per query (most recent first).
    const MAX_CHAIN: usize = 16;
    /// Maximum backward suffix comparison length.
    const MAX_BACK: usize = 64;

    pub fn new(history: &[i32]) -> Self {
        let cap = history.len().saturating_add(256);
        let mut s = Self {
            seq: Vec::with_capacity(cap),
            head: HashMap::with_capacity(history.len().min(1 << 18)),
            prev: Vec::with_capacity(cap),
        };
        for &t in history {
            s.push(t);
        }
        s
    }

    fn gram_at(&self, end: usize) -> Option<[i32; Self::GRAM]> {
        let start = (end + 1).checked_sub(Self::GRAM)?;
        let g: [i32; Self::GRAM] = self.seq.get(start..=end)?.try_into().ok()?;
        g.iter().all(|&t| ds_lookup_extends(t < 0, true)).then_some(g)
    }

    /// Append one committed token (or `-1` for an image/video placeholder that must not match).
    pub fn push(&mut self, tok: i32) {
        if let Some(end) = self.seq.len().checked_sub(1) {
            if let (Some(g), Ok(end32)) = (self.gram_at(end), u32::try_from(end)) {
                let prior = self.head.insert(g, end32).unwrap_or(u32::MAX);
                self.prev[end] = prior;
            }
        }
        self.seq.push(tok);
        self.prev.push(u32::MAX);
    }

    /// Propose `max_draft` continuation tokens after the current tail token if an earlier
    /// occurrence matches at least `nmin` trailing tokens (clamped to `>= GRAM`) and every
    /// proposed token lies in `0..vocab`. Prefers the longest suffix match, breaking ties
    /// in favor of the most recent occurrence.
    // TODO(rusty-bends-overhaul): every returned token is in 0..vocab and has length max_draft.
    pub fn propose(&self, max_draft: usize, nmin: usize, vocab: i32) -> Option<Vec<i32>> {
        if max_draft == 0 || vocab <= 0 {
            return None;
        }
        let nmin = nmin.max(Self::GRAM);
        let end = self.seq.len().checked_sub(1)?;
        let g = self.gram_at(end)?;
        let mut cur = *self.head.get(&g)?;
        let mut best_len = 0usize;
        let mut best_p = 0usize;
        for _ in 0..Self::MAX_CHAIN {
            if cur == u32::MAX {
                break;
            }
            let p = cur as usize;
            if p < end {
                let mut ml = Self::GRAM;
                while ml < Self::MAX_BACK && p >= ml && end >= ml {
                    let a = self.seq[p - ml];
                    let b = self.seq[end - ml];
                    if a != b || !ds_lookup_extends(a < 0, true) {
                        break;
                    }
                    ml += 1;
                }
                if ml > best_len {
                    best_len = ml;
                    best_p = p;
                }
            }
            cur = self.prev[p];
        }
        if best_len < nmin {
            return None;
        }
        let period = end - best_p;
        let mut out = Vec::with_capacity(max_draft);
        for j in 0..max_draft {
            let src = best_p + 1 + j;
            let tok = if src < self.seq.len() {
                self.seq[src]
            } else {
                out[j - period]
            };
            if tok < 0 || tok >= vocab {
                return None;
            }
            out.push(tok);
        }
        Some(out)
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

    #[test]
    fn suffix_lookup_picks_longest_then_most_recent_and_skips_images() {
        let history = [
            8, 9, 10, 11, 12, 13, 99, 98, 97, 1, 2, 10, 11, 12, 13, 77, 76, 8, 9, 10, 11, 12, 13,
        ];
        let s = SuffixLookup::new(&history);
        assert_eq!(s.propose(3, 5, 1000), Some(vec![99, 98, 97]));
        assert_eq!(s.propose(3, 7, 1000), None);

        let tied = [5, 10, 11, 12, 13, 20, 21, 5, 10, 11, 12, 13, 30, 31, 5, 10, 11, 12, 13];
        let st = SuffixLookup::new(&tied);
        assert_eq!(st.propose(2, 5, 1000), Some(vec![30, 31]));

        let rep = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5];
        let sr = SuffixLookup::new(&rep);
        assert_eq!(sr.propose(7, 5, 1000), Some(vec![1, 2, 3, 4, 5, 1, 2]));

        let img = [1, 2, 3, 4, 5, -1, 7, 1, 2, 3, 4, 5];
        assert_eq!(SuffixLookup::new(&img).propose(3, 5, 1000), None);
        let img_tail = [1, -1, 3, 4, 5, 6, 7, 1, -1, 3, 4, 5];
        assert_eq!(SuffixLookup::new(&img_tail).propose(2, 4, 1000), None);

        assert_eq!(parse_prompt_lookup_min(None), Some(5));
        assert_eq!(parse_prompt_lookup_min(Some("0")), None);
        assert_eq!(parse_prompt_lookup_min(Some("6")), Some(6));
        assert_eq!(parse_prompt_lookup_min(Some("2")), Some(4));
    }
}

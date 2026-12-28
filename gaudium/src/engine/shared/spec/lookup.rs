//! Prompt lookup for every chain drafter: the lookup rows a step appends to the next block's ids
//! (`dspine::append_lookup_tail`), and the host's own search of the request's tokens.
//!
//! The card lays the rows out; a step that verifies them costs the rows whether a match was found
//! or not. The gated DSpine steps report the match with their step (`spec::GateReport`). A step
//! without a gate reports nothing, so the host searches the tokens it has read back: while the
//! request's last tokens occurred before, a copy usually continues for many tokens, and that
//! signal is one step old at most. It only selects the acceptance record the width policy reads
//! (`spec::SignalPolicy`): a false signal costs the rows of one step, never a token.

use std::collections::HashMap;

use crate::verified::{ds_lookup_extends, LookupMode};

/// Tokens of the longest match the classic search counts, and the most the `x` search can.
pub const LOOKUP_MATCH_CLASSIC: u64 = 4;
pub const LOOKUP_MATCH_MAX: u64 = 16;
/// Tokens a match needs after a whole block: any match without the gate (as
/// `gaudium_pld_tail`), two with it.
pub const LOOKUP_NMIN: u64 = 1;
pub const LOOKUP_NMIN_GATED: u64 = 2;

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
            cap: asked.unwrap_or(LOOKUP_MATCH_MAX),
        })
    }

    /// The tail of a step whose block has `block` rows (`None` without lookup rows).
    pub fn tail(&self, block: u64) -> Option<LookupTail> {
        (self.rows > 0).then(|| LookupTail {
            x: true,
            ids: crate::verified::ds_step_ids(block, self.rows),
            cap: self.cap,
            nmin: LOOKUP_NMIN,
            branch: LookupMode::LookTail,
            branch_min: 0,
            branch_rows: 0,
        })
    }
}

/// Ends a 4-gram chain (no earlier occurrence).
const NO_LINK: u32 = u32::MAX;

/// The one prompt-lookup index every drafter's host search shares: a request's tokens with a
/// hash chain over their 4-grams, so the longest earlier occurrence of the sequence's end is
/// found in bounded work per query. Image and video positions carry -1: a gram that holds one is
/// not indexed, and a match never extends across one.
#[derive(Debug, Clone, Default)]
pub struct SuffixIndex {
    seq: Vec<i32>,
    /// Most recent end position of every 4-gram.
    head: HashMap<[i32; GRAM], u32>,
    /// Per position: the previous end position of the gram that ends there (`NO_LINK`: none).
    prev: Vec<u32>,
}

/// Tokens of the shortest match that counts (the indexed gram).
pub const GRAM: usize = 4;

/// An earlier occurrence of the sequence's end: it ends at `end` and `len` tokens match.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuffixMatch {
    pub end: usize,
    pub len: usize,
}

impl SuffixIndex {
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

    /// Indexes an optional auxiliary lookup corpus (e.g. line-number-stripped code blocks,
    /// separated from `history` by a `-1` sentinel so matches never bridge across them) before
    /// `history`. Because `history` appears later, verbatim matches in `history` still win ties.
    // TODO(rusty-bends-overhaul): if corpus is empty, equals SuffixIndex::new(history) exactly;
    // otherwise corpus and history are separated by -1 so no match bridges across the boundary.
    pub fn new_with_corpus(corpus: &[i32], history: &[i32]) -> Self {
        if corpus.is_empty() {
            return Self::new(history);
        }
        let cap = corpus.len().saturating_add(history.len()).saturating_add(257);
        let mut s = Self {
            seq: Vec::with_capacity(cap),
            head: HashMap::with_capacity(cap.min(1 << 18)),
            prev: Vec::with_capacity(cap),
        };
        s.push_corpus(corpus);
        for &t in history {
            s.push(t);
        }
        s
    }

    /// Appends an auxiliary lookup corpus followed by a `-1` sentinel so later matches can hit
    /// inside `corpus` without bridging across the boundary into live history.
    pub fn push_corpus(&mut self, corpus: &[i32]) {
        if corpus.is_empty() {
            return;
        }
        if self.seq.last().is_some_and(|&t| t >= 0) {
            self.push(-1);
        }
        for &t in corpus {
            self.push(t);
        }
        if self.seq.last().is_some_and(|&t| t >= 0) {
            self.push(-1);
        }
    }

    fn gram(&self, end: usize) -> Option<[i32; GRAM]> {
        let g: [i32; GRAM] = self.seq.get((end + 1).checked_sub(GRAM)?..=end)?.try_into().ok()?;
        g.iter().all(|&t| ds_lookup_extends(t < 0, true)).then_some(g)
    }

    /// Appends one token (or -1 for an image or video position, which matches nothing).
    // TODO(rusty-bends-overhaul): every prev[i] is NO_LINK or an earlier position < i whose
    // gram equals the gram ending at i.
    pub fn push(&mut self, tok: i32) {
        let idx = self.seq.len();
        self.seq.push(tok);
        let link = match (self.gram(idx), u32::try_from(idx)) {
            (Some(g), Ok(at)) if at != NO_LINK => self.head.insert(g, at).unwrap_or(NO_LINK),
            _ => NO_LINK,
        };
        self.prev.push(link);
    }

    pub fn tokens(&self) -> &[i32] {
        &self.seq
    }

    /// Did the sequence's last 4 tokens occur earlier?
    pub fn seen_before(&self) -> bool {
        self.prev.last().is_some_and(|&l| l != NO_LINK)
    }

    /// The longest earlier occurrence of the sequence's end, of at least `GRAM` and at most
    /// `max_back` tokens, among the `max_chain` most recent occurrences of its last gram; a tie
    /// goes to the most recent. Also returns the chain hops taken.
    // TODO(rusty-bends-overhaul): the walk follows strictly decreasing positions for at most
    // max_chain hops, every comparison stays in bounds, and the match never spans a -1.
    pub fn longest(&self, max_chain: usize, max_back: usize) -> (Option<SuffixMatch>, usize) {
        let Some(last) = self.seq.len().checked_sub(1) else {
            return (None, 0);
        };
        let mut cursor = self.prev[last];
        let (mut best, mut hops) = (None::<SuffixMatch>, 0usize);
        while cursor != NO_LINK && hops < max_chain {
            hops += 1;
            let pos = cursor as usize;
            let limit = max_back.min(pos + 1);
            let mut m = GRAM;
            while m < limit {
                let a = self.seq[pos - m];
                if a != self.seq[last - m] || !ds_lookup_extends(a < 0, true) {
                    break;
                }
                m += 1;
            }
            if best.is_none_or(|b| m > b.len) {
                best = Some(SuffixMatch { end: pos, len: m });
                if m >= max_back {
                    break;
                }
            }
            cursor = self.prev[pos];
        }
        (best, hops)
    }

    /// The `i`-th token after match `m`, repeating `[m.end + 1 ..= last]` past the sequence's
    /// end (a repeating span continues itself).
    // TODO(rusty-bends-overhaul): period = last - m.end >= 1, so the index is in
    // (m.end + 1)..=last.
    pub fn continuation(&self, m: SuffixMatch, i: usize) -> i32 {
        let period = self.seq.len() - 1 - m.end;
        self.seq[m.end + 1 + i % period]
    }

    /// Both adaptive and fixed blocks stop at a picture or a corpus separator.
    // TODO(rusty-bends-overhaul): a continuation offered for verification is a vocabulary token.
    pub fn text_continuation(&self, m: SuffixMatch, i: usize, vocab: i32) -> Option<i32> {
        Some(self.continuation(m, i)).filter(|&t| (0..vocab).contains(&t))
    }
}

/// The request's tokens: does the sequence end in tokens that occurred before? (The gate signal
/// of a step without a gate.)
#[derive(Debug, Clone, Default)]
pub struct HostLookup {
    index: SuffixIndex,
}

impl HostLookup {
    /// Tokens of the shortest match that counts.
    pub const GRAM: usize = GRAM;

    pub fn new(history: &[i32]) -> Self {
        Self { index: SuffixIndex::new(history) }
    }

    pub fn new_with_corpus(corpus: &[i32], history: &[i32]) -> Self {
        Self { index: SuffixIndex::new_with_corpus(corpus, history) }
    }

    pub fn push(&mut self, tok: i32) {
        self.index.push(tok);
    }

    /// Did the last tokens occur earlier in the request?
    pub fn matches(&self) -> bool {
        self.index.seen_before()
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

/// Lossless longest-suffix prompt lookup for Direct-SCAL block verifiers, on [`SuffixIndex`].
/// Every returned token is still verified by the target's exact block pass, so output tokens
/// remain identical to K=0 at the same precision.
#[derive(Debug, Clone, Default)]
pub struct SuffixLookup {
    index: SuffixIndex,
}

impl SuffixLookup {
    /// Indexed anchor n-gram width.
    pub const GRAM: usize = GRAM;
    /// Maximum earlier occurrences inspected per query (most recent first).
    const MAX_CHAIN: usize = 16;
    /// Maximum backward suffix comparison length.
    const MAX_BACK: usize = 64;

    pub fn new(history: &[i32]) -> Self {
        Self { index: SuffixIndex::new(history) }
    }

    /// Builds a suffix lookup over `history` plus an optional line-stripped auxiliary corpus
    /// (`corpus`, separated by `-1` sentinels so verbatim history still wins ties).
    pub fn new_with_corpus(corpus: &[i32], history: &[i32]) -> Self {
        Self { index: SuffixIndex::new_with_corpus(corpus, history) }
    }

    /// Append one committed token (or `-1` for an image/video placeholder that must not match).
    pub fn push(&mut self, tok: i32) {
        self.index.push(tok);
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
        let m = self.index.longest(Self::MAX_CHAIN, Self::MAX_BACK).0?;
        if m.len < nmin.max(GRAM) {
            return None;
        }
        (0..max_draft)
            .map(|j| self.index.text_continuation(m, j, vocab))
            .collect()
    }
}

/// Maximum auxiliary line-stripped lookup tokens retained per request.
pub const MAX_LINE_STRIPPED_LOOKUP_TOKENS: usize = 65_536;

/// Parses one line-numbered coding-tool line (`"12: let x = 1;"`, `"  12| let x = 1;"`,
/// `"  12\tlet x = 1;"`, `"  12→let x = 1;"`, `"  12-> let x = 1;"`) into
/// `(line_number, delimiter_kind, stripped_code_rest)`.
///
/// Rejects markdown numbered lists (`"1. item"`) and timestamps (`"12:34:56"`).
fn parse_numbered_code_line(line: &str) -> Option<(u64, u8, &str)> {
    let trimmed = line.trim_start_matches(' ');
    let digits_len = trimmed.bytes().take_while(|b| b.is_ascii_digit()).count();
    if !(1..=6).contains(&digits_len) {
        return None;
    }
    let line_no: u64 = trimmed[..digits_len].parse().ok()?;
    let after = &trimmed[digits_len..];
    if let Some(rest) = after.strip_prefix(':') {
        // Guard against timestamps like "12:34:56" or "09:15:22".
        if rest.as_bytes().first().is_some_and(u8::is_ascii_digit)
            && rest.contains(':')
        {
            return None;
        }
        let code = rest.strip_prefix(' ').unwrap_or(rest);
        Some((line_no, 1, code))
    } else if let Some(rest) = after.strip_prefix('\t') {
        Some((line_no, 2, rest))
    } else if let Some(rest) = after.strip_prefix('→') {
        Some((line_no, 3, rest))
    } else if let Some(rest) = after.strip_prefix("->") {
        let code = rest.strip_prefix(' ').unwrap_or(rest);
        Some((line_no, 4, code))
    } else if let Some(rest) = after.strip_prefix(" |").or_else(|| after.strip_prefix('|')) {
        let code = rest.strip_prefix(' ').unwrap_or(rest);
        Some((line_no, 5, code))
    } else {
        None
    }
}

/// Extracts runs of `>= 3` consecutively numbered code lines (`n, n+1, n+2, ...` with the same
/// coding-tool delimiter) from `text` and returns each block with its line-number gutter stripped
/// (preserving code indentation verbatim). Returns empty for ordinary prose, JSON, timestamps,
/// and markdown lists.
pub fn extract_line_numbered_code_blocks(text: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut run_delim: u8 = 0;
    let mut run_last_no: u64 = 0;
    let mut run_lines: Vec<&str> = Vec::new();

    let flush = |run_lines: &mut Vec<&str>, blocks: &mut Vec<String>| {
        if run_lines.len() >= 3 {
            let mut out = String::with_capacity(
                run_lines.iter().map(|l| l.len() + 1).sum::<usize>() + 1,
            );
            for l in run_lines.iter() {
                out.push('\n');
                out.push_str(l);
            }
            blocks.push(out);
        }
        run_lines.clear();
    };

    for raw in text.split('\n') {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if let Some((no, delim, code)) = parse_numbered_code_line(line) {
            if !run_lines.is_empty() && delim == run_delim && no == run_last_no.saturating_add(1) {
                run_last_no = no;
                run_lines.push(code);
            } else {
                flush(&mut run_lines, &mut blocks);
                run_delim = delim;
                run_last_no = no;
                run_lines.push(code);
            }
        } else {
            flush(&mut run_lines, &mut blocks);
        }
    }
    flush(&mut run_lines, &mut blocks);
    blocks
}

/// Encodes any line-numbered code blocks found in `text` into a `-1`-delimited auxiliary lookup
/// token corpus bounded by [`MAX_LINE_STRIPPED_LOOKUP_TOKENS`]. Does zero tokenization when no
/// numbered code block is present.
// TODO(rusty-bends-overhaul): output length is bounded by MAX_LINE_STRIPPED_LOOKUP_TOKENS and
// adjacent extracted blocks are separated by -1 so matches never span unrelated files.
pub fn line_stripped_lookup_tokens(
    text: &str,
    mut encode: impl FnMut(&str) -> Vec<i32>,
) -> Vec<i32> {
    let blocks = extract_line_numbered_code_blocks(text);
    if blocks.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for block in blocks {
        let toks = encode(&block);
        if toks.len() < GRAM {
            continue;
        }
        let need = toks.len() + usize::from(!out.is_empty());
        if out.len() + need > MAX_LINE_STRIPPED_LOOKUP_TOKENS {
            let room = MAX_LINE_STRIPPED_LOOKUP_TOKENS
                .saturating_sub(out.len() + usize::from(!out.is_empty()));
            if room >= GRAM {
                if !out.is_empty() {
                    out.push(-1);
                }
                out.extend_from_slice(&toks[..room]);
            }
            break;
        }
        if !out.is_empty() {
            out.push(-1);
        }
        out.extend_from_slice(&toks);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // The host searches as they were before they shared `SuffixIndex`, kept as oracles: the
    // shared index must give the same answers.
    #[derive(Debug, Clone, Default)]
    struct OldHostLookup {
        seq: Vec<i32>,
        last: HashMap<[i32; OldHostLookup::GRAM], usize>,
    }

    impl OldHostLookup {
        const GRAM: usize = 4;

        fn new(history: &[i32]) -> Self {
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

        fn push(&mut self, tok: i32) {
            // the gram that ended the sequence becomes an earlier one
            if let Some(end) = self.seq.len().checked_sub(1) {
                if let Some(g) = self.gram(end) {
                    self.last.insert(g, end);
                }
            }
            self.seq.push(tok);
        }

        fn matches(&self) -> bool {
            self.seq
                .len()
                .checked_sub(1)
                .and_then(|end| self.gram(end))
                .is_some_and(|g| self.last.contains_key(&g))
        }
    }

    #[derive(Debug, Clone, Default)]
    struct OldSuffixLookup {
        seq: Vec<i32>,
        head: HashMap<[i32; OldSuffixLookup::GRAM], u32>,
        prev: Vec<u32>,
    }

    impl OldSuffixLookup {
        pub const GRAM: usize = 4;
        const MAX_CHAIN: usize = 16;
        const MAX_BACK: usize = 64;

        fn new(history: &[i32]) -> Self {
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

        fn push(&mut self, tok: i32) {
            if let Some(end) = self.seq.len().checked_sub(1) {
                if let (Some(g), Ok(end32)) = (self.gram_at(end), u32::try_from(end)) {
                    let prior = self.head.insert(g, end32).unwrap_or(u32::MAX);
                    self.prev[end] = prior;
                }
            }
            self.seq.push(tok);
            self.prev.push(u32::MAX);
        }

        fn propose(&self, max_draft: usize, nmin: usize, vocab: i32) -> Option<Vec<i32>> {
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


    /// A small-alphabet sequence with repeats, images (-1) and occasional out-of-vocab ids.
    fn noisy_sequence(seed: u64, n: usize, alphabet: i32, images: bool) -> Vec<i32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut out: Vec<i32> = Vec::with_capacity(n);
        while out.len() < n {
            let r = next();
            if r % 7 == 0 && out.len() > 8 {
                // copy an earlier span: what prompt lookup is for
                let from = (next() as usize) % (out.len() - 4);
                let len = 4 + (next() as usize) % 40;
                for i in 0..len {
                    let t = out[from + i % (out.len() - from)];
                    out.push(t);
                }
            } else if images && r % 31 == 0 {
                out.extend([-1; 3]);
            } else {
                out.push((r >> 8) as i32 % alphabet);
            }
        }
        out.truncate(n);
        out
    }

    #[test]
    fn the_shared_index_gives_the_old_host_searches_answers_token_by_token() {
        for seed in 1..=40u64 {
            for (alphabet, images) in [(3, true), (5, false), (11, true), (64, false)] {
                let seq = noisy_sequence(seed, 700, alphabet, images);
                let split = (seed as usize * 37) % 300;
                let (mut h, mut oh) = (HostLookup::new(&seq[..split]), OldHostLookup::new(&seq[..split]));
                let (mut s, mut os) = (SuffixLookup::new(&seq[..split]), OldSuffixLookup::new(&seq[..split]));
                for &t in &seq[split..] {
                    h.push(t);
                    oh.push(t);
                    s.push(t);
                    os.push(t);
                    assert_eq!(h.matches(), oh.matches(), "seed {seed}");
                    for (draft, nmin, vocab) in [(1, 4, 64), (3, 5, 64), (7, 8, 64), (15, 4, alphabet - 1)] {
                        assert_eq!(
                            s.propose(draft, nmin, vocab),
                            os.propose(draft, nmin, vocab),
                            "seed {seed} alphabet {alphabet} draft {draft} nmin {nmin}"
                        );
                    }
                }
            }
        }
    }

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
    fn a_gap_in_the_index_ends_a_match_and_indexing_resumes_after_it() {
        // the grams that hold the image position are not indexed: the sequence's end is not
        // "seen" until a whole gram past the gap
        let mut s = SuffixIndex::new(&[1, 2, 3, 4, 5, 6, -1, 3, 4, 5]);
        assert!(!s.seen_before());
        s.push(6);
        assert!(s.seen_before());
        // the match is the gram itself: it stops at the gap (2 against -1)
        assert_eq!(s.longest(8, 64).0, Some(SuffixMatch { end: 5, len: GRAM }));
        // an image position on both sides still ends the match: -1 matches nothing
        let both = SuffixIndex::new(&[7, -1, 8, 9, 10, 11, 7, -1, 8, 9, 10, 11]);
        assert_eq!(both.longest(8, 64).0, Some(SuffixMatch { end: 5, len: GRAM }));
    }

    #[test]
    fn the_widest_step_is_the_block_and_its_lookup_rows() {
        let max = super::super::SPEC_MAX_ROWS;
        let mut o = crate::engine::step_opts::StepOpts::default();
        // a block of 8 and as many lookup rows as the step has left: exactly the widest step
        o.draft_lookup = Some(max - 8);
        let t = LookupOpts::of(&o, 8).unwrap().tail(8).unwrap();
        assert_eq!(t.ids, max);
        // one row more does not fit
        o.draft_lookup = Some(max - 7);
        assert!(LookupOpts::of(&o, 8).is_err());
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

    #[test]
    fn line_number_stripped_lookup_matches_unnumbered_code_and_ignores_prose() {
        let prompt = "\
Fix the bug in foo.rs:\n\
10: fn compute(x: i32) -> i32 {\n\
11:     let y = x * 2;\n\
12:     let z = y + 1;\n\
13:     z\n\
14: }\n\
Also check cat -n format:\n\
   1\tpub struct Boxed {\n\
   2\t    val: usize,\n\
   3\t}\n\
And pipe/arrow formats:\n\
  40 | alpha()\n\
  41 | beta()\n\
  42 | gamma()\n\
  50→one()\n\
  51→two()\n\
  52→three()\n";
        let blocks = extract_line_numbered_code_blocks(prompt);
        assert_eq!(blocks.len(), 4, "{blocks:?}");
        assert_eq!(
            blocks[0],
            "\nfn compute(x: i32) -> i32 {\n    let y = x * 2;\n    let z = y + 1;\n    z\n}"
        );
        assert_eq!(blocks[1], "\npub struct Boxed {\n    val: usize,\n}");
        assert_eq!(blocks[2], "\nalpha()\nbeta()\ngamma()");
        assert_eq!(blocks[3], "\none()\ntwo()\nthree()");

        // Ordinary prose, markdown lists, timestamps, and non-consecutive numbers yield nothing.
        let prose = "\
1. First item\n\
2. Second item\n\
3. Third item\n\
12:30:00 started\n\
13:30:00 running\n\
14:30:00 done\n\
10: only two\n\
11: lines here\n";
        assert!(extract_line_numbered_code_blocks(prose).is_empty());

        // End-to-end byte-level toy tokenizer: model writes unnumbered code after numbered prompt.
        let enc = |s: &str| s.bytes().map(i32::from).collect::<Vec<i32>>();
        let numbered = "12: let x = 1;\n13: let y = 2;\n14: return x + y;\n";
        let corpus = line_stripped_lookup_tokens(numbered, enc);
        assert!(!corpus.is_empty());
        let mut hist = enc(numbered);
        // Model starts writing the unnumbered lines:
        hist.extend(enc("\nlet x = 1;\nlet y"));
        let plain = SuffixLookup::new(&hist);
        assert_eq!(
            plain.propose(4, 10, 256),
            None,
            "raw history cannot match across stripped line number '13: '"
        );
        let stripped = SuffixLookup::new_with_corpus(&corpus, &hist);
        assert_eq!(
            stripped.propose(5, 10, 256),
            Some(enc(" = 2;")),
            "line-stripped corpus must match across line boundary and propose exact unnumbered code"
        );
    }
}

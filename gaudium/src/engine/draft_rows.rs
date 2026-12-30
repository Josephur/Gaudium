//! Which drafts fill the rows of a verified block.
//!
//! A drafter's first guesses are right in most cycles, its last ones hardly ever. So the most
//! probable drafts of any depth fill a block: the chain of best guesses, one behind the other, and
//! beside it rows for other candidates.
//!
//! **What a side row says is never emitted.** The chain stands at the keys' own places, so its rows
//! are the ones the model computes without drafts, bit for bit. A side row reads the chain up to its
//! parent, and itself at a place that is not its own, so its last bits may differ. When the target's
//! own token after the accepted chain is the token of a side row, that row's pick is almost surely
//! the next token. It opens the chain of the next block as a sure draft, and the target verifies it
//! there like any other.

use crate::sampler::{gumbel, row_key, DevSampleParams, F_DTRUNC, F_MINP, F_TOPP};

const TOPK: usize = super::direct_select::TOPK as usize;

/// Rows of a verified block, the anchor first.
pub(crate) const BLOCK: usize = 16;

/// One block as the card gets it: row 0 is the anchor, rows `1..=chain` follow it one behind the
/// other, and the rest are other candidates for places the chain also fills.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Rows {
    pub(crate) tokens: [u32; BLOCK],
    /// Places between a row and the anchor.
    pub(crate) depth: [u8; BLOCK],
    /// The rows a row sees, itself included (bit `r`: row `r`).
    pub(crate) sees: [u16; BLOCK],
    pub(crate) chain: usize,
}

impl Rows {
    /// Every row behind the one before it.
    pub(crate) fn chain(tokens: [u32; BLOCK]) -> Self {
        Self {
            tokens,
            depth: std::array::from_fn(|r| r as u8),
            sees: std::array::from_fn(|r| ((2u32 << r) - 1) as u16),
            chain: BLOCK - 1,
        }
    }

    /// Leaves `most` drafts in the chain. The one behind the last of them sees what its parent sees and
    /// itself, as a row beside the chain does, so from there on they are such rows.
    // TODO(rusty-bends-overhaul): the chain never grows, and no row changes what it reads.
    pub(crate) fn limit(&mut self, most: usize) {
        self.chain = self.chain.min(most);
    }

    // TODO(rusty-bends-overhaul): rows 0..=chain are the plain block's rows: row r has depth r and
    // sees rows 0..=r alone. A row beside the chain sees its parent's rows and itself, and its parent
    // stands before it one place nearer to the anchor.
    fn new(anchor: u32, sure: &[u32], picked: &[Node]) -> Self {
        let mut rows = Self::chain([anchor; BLOCK]);
        rows.chain = 0;
        // the chain first, then the others in the order they were picked, so a parent comes first
        let mut at = vec![0usize; picked.len()];
        for &tok in sure {
            rows.chain += 1;
            rows.tokens[rows.chain] = tok;
        }
        for (i, n) in picked.iter().enumerate().filter(|(_, n)| n.main) {
            rows.chain += 1;
            rows.tokens[rows.chain] = n.token;
            at[i] = rows.chain;
        }
        let mut next = rows.chain;
        for (i, n) in picked.iter().enumerate().filter(|(_, n)| !n.main) {
            next += 1;
            let parent = n.parent.map_or(sure.len(), |p| at[p]);
            rows.tokens[next] = n.token;
            rows.depth[next] = rows.depth[parent] + 1;
            rows.sees[next] = rows.sees[parent] | 1 << next;
            at[i] = next;
        }
        // rows nobody filled repeat the anchor and see what it sees: their picks are not read
        for r in next + 1..BLOCK {
            rows.depth[r] = 0;
            rows.sees[r] = 1 | 1 << r;
        }
        rows
    }

    /// The most probable drafts after `anchor`, by the drafter's own chances. `sure`: tokens known to
    /// follow the anchor already.
    pub(crate) fn grow(anchor: u32, sure: &[u32], lattice: &Lattice<'_>, side: bool) -> Self {
        let sure = &sure[..sure.len().min(BLOCK - 1)];
        let mut open: Vec<Node> = Vec::with_capacity(BLOCK * WIDTH);
        let mut picked: Vec<Node> = Vec::with_capacity(BLOCK);
        lattice.after(&mut open, lattice.follow(sure), sure.len(), 1.0, None, true);
        while sure.len() + picked.len() < BLOCK - 1 {
            // the likeliest one; the first of equals, so the order is the same on every host
            let best = (0..open.len()).filter(|&i| side || open[i].main).reduce(|a, b| if open[b].reach > open[a].reach { b } else { a });
            let Some(best) = best else { break };
            let node = open.swap_remove(best);
            let at = picked.len();
            picked.push(node);
            lattice.after(&mut open, Some(node.index), node.step + 1, node.reach, Some(at), node.main);
        }
        Self::new(anchor, sure, &picked)
    }

    /// What the card's attention reads of the block (I32, little endian): the place of each row, then the mask of the rows it sees.
    pub(crate) fn table(&self) -> [u8; 8 * BLOCK] {
        let words = self.depth.iter().map(|&d| i32::from(d)).chain(self.sees.iter().map(|&s| i32::from(s)));
        let mut out = [0; 8 * BLOCK];
        for (to, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *to = word.to_le_bytes();
        }
        out
    }

    /// The row beside the chain that holds `token` right behind row `parent`.
    pub(crate) fn beside(&self, parent: usize, token: u32) -> Option<usize> {
        (self.chain + 1..BLOCK).find(|&r| self.tokens[r] == token && self.sees[r] & !(1 << r) == self.sees[parent] && self.depth[r] == self.depth[parent] + 1)
    }

    /// Read what the target says of the block: its tokens along the chain up to the first that is not the next draft, then, with
    /// `hints`, those of the rows beside the chain that held that one. `pick` reads the token after a row; it is given the row and
    /// its place behind the anchor. `lost`: whether its error says no more than that this row has no token. Beside the chain that
    /// costs the hints from there on, and not the reply.
    // TODO(rusty-bends-overhaul): `accepted` counts rows of the chain alone, each the target's own token after the row before it, and
    // `own` is its token after the last of them, so the emitted tokens are those of the plain steps. The rows of the chain are read
    // in turn, none behind the first wrong draft. Every error of a row of the chain, and every other one of the card, is passed on.
    pub(crate) fn read<E>(&self, hints: bool, lost: impl Fn(&E) -> bool, mut pick: impl FnMut(usize, usize) -> Result<u32, E>) -> Result<Verdict, E> {
        let (mut accepted, mut own) = (0, pick(0, 0)?);
        while accepted < self.chain && own == self.tokens[accepted + 1] {
            accepted += 1;
            own = pick(accepted, accepted)?;
        }
        let mut sure = Vec::new();
        let (mut row, mut token) = (accepted, own);
        while let Some(r) = self.beside(row, token).filter(|_| hints) {
            token = match pick(r, usize::from(self.depth[r])) {
                Err(e) if lost(&e) => break,
                said => said?,
            };
            sure.push(token);
            row = r;
        }
        Ok(Verdict { accepted, own, sure })
    }
}

/// What the target says of a block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Verdict {
    /// Drafts of the chain that are the target's own tokens.
    pub(crate) accepted: usize,
    /// The target's own token behind them.
    pub(crate) own: u32,
    /// The tokens after that one, as the rows beside the chain have them.
    pub(crate) sure: Vec<u32>,
}

/// Candidates of a place that may enter a block.
const WIDTH: usize = 6;

#[derive(Clone, Copy, Debug)]
struct Node {
    /// Chance that every draft up to this one is right.
    reach: f32,
    step: usize,
    /// Index of the candidate at its place.
    index: usize,
    token: u32,
    parent: Option<usize>,
    main: bool,
}

/// How often a drafter's scores count beside the noise of a request's draws. A drafter is less sure than its target of the token
/// the target finds likeliest.
const SURER: f32 = 2.0;
/// How often both count when they become the chance that a draft is right.
///
/// Both numbers come from replaying this file's rule over recorded tables of Muse Glimmer's drafter (3,143 places of 7 replies,
/// FP8). Greedy: 9.5 % more tokens a cycle than the chain alone, 9.0 to 9.6 % for a product of the two from 0.6 to 0.8. Sampled at
/// temperature 1: 19 % more than the chain of the likeliest candidates and 12 % more than a chain drawn with the noise; 18 to 20 %
/// for `SURER` from 1.6 to 2.5 with the same product. Without the noise it is 14 %.
const SHARP: f32 = 0.35;

/// What a drafter offers behind one anchor: 16 candidates a place, and how well each follows each
/// candidate of the place before.
pub(crate) struct Lattice<'a> {
    /// `[place][candidate]`; place 0 is the anchor's.
    cand: Vec<i32>,
    /// `[step][candidate before][candidate]`, step `s` leads to place `s + 1`.
    scores: Vec<f32>,
    /// The request's sampler and the position whose noise draws the first token behind the anchor. The target draws with that same
    /// noise, which depends on the seed, the place and the token, so the drafts know it. None: the target takes its likeliest token.
    draws: Option<(&'a DevSampleParams, u32)>,
}

impl<'a> Lattice<'a> {
    /// From the card's tables: candidates (I32 `[places][16]`) and pair scores (F32 `[steps][16][16]`), little endian.
    // TODO(rusty-bends-overhaul): steps * 16 * 16 scores and (steps + 1) * 16 candidates, so every
    // index below stays inside both tables; and every draft is a token of the vocabulary.
    pub(crate) fn new(cand: &[u8], scores: &[u8], vocab: usize, draws: Option<(&'a DevSampleParams, u32)>) -> Result<Self, String> {
        let steps = (cand.len() / (4 * TOPK)).saturating_sub(1);
        if steps == 0 || cand.len() != 4 * TOPK * (steps + 1) || scores.len() != 4 * TOPK * TOPK * steps {
            return Err(format!("a drafter's tables of {} and {} bytes", cand.len(), scores.len()));
        }
        let cand: Vec<i32> = cand.as_chunks().0.iter().map(|&b| i32::from_le_bytes(b)).collect();
        if let Some(c) = cand[TOPK..].iter().find(|&&c| c < 0 || c as usize >= vocab) {
            return Err(format!("the drafter's candidate {c} is outside the vocabulary"));
        }
        Ok(Self { cand, scores: scores.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b)).collect(), draws })
    }

    fn steps(&self) -> usize {
        self.cand.len() / TOPK - 1
    }

    /// The candidates of `place`.
    fn place(&self, place: usize) -> &[i32] {
        &self.cand[place * TOPK..][..TOPK]
    }

    /// The candidate the last of the tokens `sure` is, or None if the drafter did not think of it.
    fn follow(&self, sure: &[u32]) -> Option<usize> {
        let Some(&last) = sure.last() else { return Some(0) };
        (sure.len() <= self.steps()).then(|| self.place(sure.len()))?.iter().position(|&c| c as u32 == last)
    }

    /// The chances of the candidates of `step` behind candidate `before` of the step below. None where the table holds no numbers.
    fn chances(&self, before: Option<usize>, step: usize) -> Option<[f32; TOPK]> {
        let table = &self.scores[step * TOPK * TOPK..][..TOPK * TOPK];
        // behind a token the drafter did not think of, a candidate counts with its best score
        let score = |c| match before {
            Some(p) => table[p * TOPK + c],
            None => (0..TOPK).map(|p| table[p * TOPK + c]).fold(f32::NEG_INFINITY, f32::max),
        };
        let colder = self.draws.map_or(1.0, |(d, _)| d.f[0]);
        let mut x: [f32; TOPK] = std::array::from_fn(|c| SHARP * SURER * colder * score(c));
        if let Some((d, first)) = self.draws {
            let key = row_key(d.i[1] as u32, d.i[2] as u32, first.wrapping_add(step as u32));
            let keep = kept(&x, d);
            for ((x, keep), &token) in x.iter_mut().zip(keep).zip(self.place(step + 1)) {
                *x = if keep { *x + SHARP * gumbel(key, token as u32) } else { f32::NEG_INFINITY };
            }
        }
        shares(&x)
    }

    /// Open the likeliest candidates of `step` behind candidate `before` of the step below.
    fn after(&self, open: &mut Vec<Node>, before: Option<usize>, step: usize, reach: f32, parent: Option<usize>, main: bool) {
        let Some(chance) = (step < self.steps()).then(|| self.chances(before, step)).flatten() else { return };
        for (rank, &index) in ranked(&chance)[..WIDTH].iter().enumerate() {
            let token = self.place(step + 1)[index] as u32;
            open.push(Node { reach: reach * chance[index], step, index, token, parent, main: main && rank == 0 });
        }
    }
}

/// The candidates from the largest value down, the first of equals first.
fn ranked(x: &[f32; TOPK]) -> [usize; TOPK] {
    let mut order: [usize; TOPK] = std::array::from_fn(|c| c);
    order.sort_by(|&a, &b| x[b].total_cmp(&x[a]).then(a.cmp(&b)));
    order
}

/// The chances whose logarithms are `x` up to a constant. None if one is no number.
fn shares(x: &[f32; TOPK]) -> Option<[f32; TOPK]> {
    let top = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let part = x.map(|x| (x - top).exp());
    let sum: f32 = part.iter().sum();
    (sum.is_finite() && sum > 0.0).then(|| part.map(|p| p / sum))
}

/// The candidates that the request's top-k, top-p and min-p leave of chances whose logarithms are `x`. The likeliest one always
/// stays.
fn kept(x: &[f32; TOPK], request: &DevSampleParams) -> [bool; TOPK] {
    let (flags, k, [colder, _, p, least, ..]) = (request.i[3], request.i[0], request.f);
    let Some(chance) = shares(x).filter(|_| flags & F_DTRUNC != 0) else { return [true; TOPK] };
    let order = ranked(&chance);
    let least = if flags & F_MINP != 0 { chance[order[0]] * (SHARP * SURER * colder * least).exp() } else { 0.0 };
    let mut keep = [false; TOPK];
    let mut before = 0.0;
    for (n, &c) in order.iter().enumerate() {
        keep[c] = n == 0 || ((k <= 0 || n < k as usize) && (flags & F_TOPP == 0 || before < p) && chance[c] >= least);
        before += chance[c];
    }
    keep
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{fp8::f32_to_bf16_rne, sampler::{sample_row, SampleParams}};

    const VOCAB: usize = 1000;
    const STEPS: usize = 15;

    /// The tables of a drafter whose candidate `c` of place `p` is token `10 p + c`; candidate 0 is the likeliest of every place,
    /// each next one `gap(step)` behind the one before, whatever stood before.
    fn table(gap: impl Fn(usize) -> f32) -> (Vec<i32>, Vec<f32>) {
        let cand = (0..(STEPS + 1) * TOPK).map(|i| (10 * (i / TOPK) + i % TOPK) as i32).collect();
        let scores = (0..STEPS * TOPK * TOPK).map(|i| -gap(i / (TOPK * TOPK)) * (i % TOPK) as f32).collect();
        (cand, scores)
    }

    fn raw<T: Copy, const N: usize>(words: &[T], bytes: fn(T) -> [u8; N]) -> Vec<u8> {
        words.iter().flat_map(|&w| bytes(w)).collect()
    }

    fn lattice<'a>(cand: &[i32], scores: &[f32], draws: Option<(&'a DevSampleParams, u32)>) -> Result<Lattice<'a>, String> {
        Lattice::new(&raw(cand, i32::to_le_bytes), &raw(scores, f32::to_le_bytes), VOCAB, draws)
    }

    fn check(rows: &Rows) {
        for r in 0..BLOCK {
            assert_ne!(rows.sees[r] & 1 << r, 0, "row {r} sees itself");
            assert_eq!(rows.sees[r] >> r >> 1, 0, "row {r} sees no later row");
            if r <= rows.chain {
                assert_eq!((rows.depth[r] as usize, rows.sees[r]), (r, ((2u32 << r) - 1) as u16), "row {r} of the chain");
            } else if rows.depth[r] > 0 {
                let above = rows.sees[r] & !(1 << r);
                let parent = 15 - above.leading_zeros() as usize;
                assert_eq!(rows.sees[parent], above, "row {r}: its parent's rows");
                assert_eq!(rows.depth[r], rows.depth[parent] + 1, "row {r}");
            }
        }
        let table: Vec<i32> = rows.table().as_chunks().0.iter().map(|&b| i32::from_le_bytes(b)).collect();
        assert_eq!(table.len(), 2 * BLOCK);
        for r in 0..BLOCK {
            assert_eq!((table[r], table[BLOCK + r]), (i32::from(rows.depth[r]), i32::from(rows.sees[r])), "row {r} of the card's table");
        }
    }

    #[test]
    fn a_plain_chain_is_the_block_of_today() {
        let rows = Rows::chain(std::array::from_fn(|r| r as u32));
        check(&rows);
        assert_eq!(rows.chain, 15);
        assert_eq!(rows.sees[15], u16::MAX);
    }

    #[test]
    fn a_sure_drafter_gets_the_whole_chain_and_an_unsure_one_side_rows() {
        let (cand, scores) = table(|_| 13.0);
        let sure = Rows::grow(7, &[], &lattice(&cand, &scores, None).unwrap(), true);
        check(&sure);
        assert_eq!((sure.chain, sure.tokens[0], sure.tokens[15]), (15, 7, 150));
        let (cand, scores) = table(|_| 1.0);
        let unsure = Rows::grow(7, &[], &lattice(&cand, &scores, None).unwrap(), true);
        check(&unsure);
        assert!(unsure.chain < 8, "{unsure:?}");
        assert_eq!(unsure.tokens[1], 10);
        // the runner-up of the first place is in, right behind the anchor
        let r = unsure.beside(0, 11).unwrap();
        assert_eq!((unsure.depth[r], unsure.sees[r]), (1, 1 | 1 << r));
        // without side rows it is the chain again
        let plain = Rows::grow(7, &[], &lattice(&cand, &scores, None).unwrap(), false);
        assert_eq!(plain, Rows::chain(std::array::from_fn(|r| if r == 0 { 7 } else { 10 * r as u32 })));
    }

    #[test]
    fn sure_tokens_open_the_chain_and_the_drafter_goes_on_behind_them() {
        let (cand, mut scores) = table(|_| 1.0);
        // behind candidate 3 of place 2, candidate 5 of place 3 is the likeliest
        scores[2 * TOPK * TOPK + 3 * TOPK + 5] = 6.0;
        let lattice = lattice(&cand, &scores, None).unwrap();
        let rows = Rows::grow(7, &[11, 23], &lattice, true);
        check(&rows);
        assert_eq!(rows.tokens[..4], [7, 11, 23, 35]);
        // a token the drafter did not think of
        let rows = Rows::grow(7, &[999], &lattice, true);
        check(&rows);
        assert_eq!(rows.tokens[..3], [7, 999, 20]);
        // more sure tokens than rows
        let rows = Rows::grow(7, &[5; 40], &lattice, true);
        check(&rows);
        assert_eq!((rows.chain, rows.tokens[15]), (15, 5));
    }

    /// The target draws its tokens with noise of the seed, the place and the token. A drafter that knows the noise proposes what the
    /// target's sampler would draw from the drafter's own scores.
    #[test]
    fn the_chain_of_a_sampled_reply_is_what_the_sampler_draws_from_the_drafters_scores() {
        let mut state = 1u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / 16_777_216.0
        };
        let (cand, _) = table(|_| 0.0);
        // (scores whose double the sampler's BF16 row holds exactly)
        let scores: Vec<f32> = (0..STEPS * TOPK * TOPK).map(|_| (192.0 * next()).floor() / 32.0).collect();
        let mut chains = std::collections::BTreeSet::new();
        for (seed, temperature) in [(3, 1.0), (1 << 40 | 9, 0.7), (11, 1.5), (12, 0.3)] {
            let dev = SampleParams { temperature, top_k: 0, top_p: 1.0, min_p: 0.0, seed, coupled: true, draft_trunc: true }.to_dev(VOCAB as u64);
            for first in [0u32, 1, 777] {
                let rows = Rows::grow(7, &[], &lattice(&cand, &scores, Some((&dev, first))).unwrap(), false);
                check(&rows);
                let mut before = 0;
                for step in 0..STEPS {
                    let mut row = vec![0xFF80u16; VOCAB];
                    for k in 0..TOPK {
                        row[cand[(step + 1) * TOPK + k] as usize] = f32_to_bf16_rne(SURER * scores[(step * TOPK + before) * TOPK + k]);
                    }
                    let own = sample_row(&row, &dev, 0, first + step as u32, true).token;
                    assert_eq!(rows.tokens[step + 1] as usize, own, "seed {seed}, position {first} + {step}");
                    before = own - (step + 1) * 10;
                }
                chains.insert(rows.tokens);
            }
        }
        assert_eq!(chains.len(), 12, "each seed and place draws a chain of its own");
    }

    #[test]
    fn a_narrow_request_gets_no_drafts_its_sampler_can_not_draw() {
        let (cand, scores) = table(|_| 1.0);
        let grow = |p: SampleParams| {
            let dev = SampleParams { temperature: 1.0, coupled: true, draft_trunc: true, seed: 5, ..p }.to_dev(VOCAB as u64);
            (0..40).map(|first| Rows::grow(7, &[], &lattice(&cand, &scores, Some((&dev, first))).unwrap(), true)).collect::<Vec<_>>()
        };
        // the highest candidate of any place among the drafts
        let widest = |all: &[Rows]| all.iter().flat_map(|r| (1..BLOCK).filter(|&i| r.depth[i] > 0).map(|i| r.tokens[i] - 10 * u32::from(r.depth[i]))).max().unwrap();
        let base = SampleParams { top_k: 0, top_p: 1.0, min_p: 0.0, ..SampleParams::default() };
        assert!(widest(&grow(base)) > 4);
        assert_eq!(widest(&grow(SampleParams { top_k: 3, ..base })), 2);
        assert!(widest(&grow(SampleParams { top_p: 0.6, ..base })) <= 2);
        assert!(widest(&grow(SampleParams { min_p: 0.2, ..base })) <= 2);
        // one token left: the chain of the likeliest candidates, as for a greedy reply
        let one = grow(SampleParams { top_k: 1, ..base });
        assert!(one.iter().all(|r| *r == Rows::chain(std::array::from_fn(|i| if i == 0 { 7 } else { 10 * i as u32 }))));
    }

    #[test]
    fn only_the_chain_is_accepted_and_a_right_side_row_tells_what_follows() {
        let (cand, scores) = table(|_| 1.0);
        let rows = Rows::grow(7, &[], &lattice(&cand, &scores, None).unwrap(), true);
        // the target says: 10 is right, then 21, the runner-up of place 2, and 30 and 47 behind it
        let side = rows.beside(1, 21).expect("the runner-up of the second place");
        let far = rows.beside(side, 30).expect("a draft behind the runner-up");
        let mut picks = [900u32; BLOCK];
        (picks[0], picks[1], picks[side], picks[far]) = (10, 21, 30, 47);
        let mut asked = Vec::new();
        let said = rows.read::<()>(true, |_| false, |r, place| {
            asked.push((r, place));
            Ok(picks[r])
        });
        assert_eq!(said, Ok(Verdict { accepted: 1, own: 21, sure: vec![30, 47] }));
        // rows in turn, none behind the first wrong draft but those beside it, each with its own place
        assert_eq!(asked, [(0, 0), (1, 1), (side, 2), (far, 3)]);
        // a request whose rows have to be read in turn asks for no hints
        assert_eq!(rows.read::<()>(false, |_| false, |r, _| Ok(picks[r])), Ok(Verdict { accepted: 1, own: 21, sure: vec![] }));
        // a token no row holds tells nothing, and a row elsewhere with the same token does not count
        picks[1] = 555;
        assert_eq!(rows.read::<()>(true, |_| false, |r, _| Ok(picks[r])), Ok(Verdict { accepted: 1, own: 555, sure: vec![] }));
        picks[0] = 21;
        assert_eq!(rows.read::<()>(true, |_| false, |r, _| Ok(picks[r])), Ok(Verdict { accepted: 0, own: 21, sure: vec![] }));
        // the whole chain is right
        let plain = Rows::chain(std::array::from_fn(|r| r as u32));
        assert_eq!(plain.read::<()>(true, |_| false, |r, _| Ok(r as u32 + 1)), Ok(Verdict { accepted: 15, own: 16, sure: vec![] }));
        // an error on the way to a pick is passed on, but a row beside the chain without a token only gives no hint
        let read = |bad: usize, why| rows.read(true, |e| *e == "no token", |r, _| if r == bad { Err(why) } else { Ok(if r == side { 30 } else { [10, 21, 47][r.min(2)] }) });
        for bad in [0, 1, side, far] {
            assert_eq!(read(bad, "card"), Err("card"));
        }
        for bad in [0, 1] {
            assert_eq!(read(bad, "no token"), Err("no token"), "a reply needs every row of the chain");
        }
        assert_eq!(read(side, "no token"), Ok(Verdict { accepted: 1, own: 21, sure: vec![] }));
        assert_eq!(read(far, "no token"), Ok(Verdict { accepted: 1, own: 21, sure: vec![30] }));
    }

    #[test]
    fn a_table_of_the_wrong_size_or_with_a_foreign_token_is_refused() {
        let (mut cand, scores) = table(|_| 1.0);
        let (c, s) = (raw(&cand, i32::to_le_bytes), raw(&scores, f32::to_le_bytes));
        assert!(Lattice::new(&c, &s, VOCAB, None).is_ok());
        for (c, s) in [(&c[..64], &s[..0]), (&c[4..], &s[..]), (&c[..], &s[4..]), (&c[..0], &s[..0]), (&c[64..], &s[..])] {
            assert!(Lattice::new(c, s, VOCAB, None).is_err());
        }
        for foreign in [-1, VOCAB as i32] {
            cand[40] = foreign;
            assert!(lattice(&cand, &scores, None).is_err());
        }
    }

    #[test]
    fn a_table_with_nan_gives_a_shorter_block_not_a_panic() {
        let (cand, scores) = table(|_| 1.0);
        let bad = vec![f32::NAN; scores.len()];
        let dev = SampleParams { temperature: 1.0, ..SampleParams::default() }.to_dev(VOCAB as u64);
        for draws in [None, Some((&dev, 9))] {
            let rows = Rows::grow(7, &[11], &lattice(&cand, &bad, draws).unwrap(), true);
            check(&rows);
            assert_eq!((rows.chain, rows.tokens[1]), (1, 11));
        }
    }
}

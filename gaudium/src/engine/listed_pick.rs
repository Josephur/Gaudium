//! The token of a request with penalties, `logit_bias` or a grammar, from a part of its logits row.
//!
//! The part is what the card lists of a row ([`super::direct_row_list`], or Qwen4's own list): the exact
//! scores of some tokens, and the largest score each lane (the tokens whose numbers agree modulo 128)
//! leaves out. The request's penalties, bias and mask are applied to the listed scores, and to the bounds
//! of the others. The token is given only where nothing that is left out can change it. In every other
//! case the caller reads the whole row, whose pick is [`crate::sampler_penalty::pick_masked_at`].
use super::{
    direct_row_list::{self, bits_of, key_of, score, LANES},
    shared::sampling::dev_params,
    GenParams,
};
use crate::{
    grammar::constraint::{Constraint, Mask, Probe},
    sampler::{DevSampleParams, NEG},
    sampler_penalty::{adjusted, monotone, never_raises, touched, unorderable, PenaltyState, BF16_NEG_INF},
};
use std::{cmp::Reverse, collections::BinaryHeap};

/// A part of a row: tokens with their scores (BF16, all finite), and the key ([`bits_of`]) of the largest score
/// each lane leaves out, `i16::MIN` where it leaves out none. What lies behind the vocabulary may count as left out.
pub(super) struct Part<'a> {
    pub ids: &'a [i32],
    pub bits: &'a [u16],
    pub left: [i16; LANES],
}

/// Whether a part of a row can give the tokens of a host-picked request: greedy, or sampled over a top-k that a
/// list covers, without forced tokens, log probabilities or a sample check, and with penalties whose adjustment
/// never falls as the score grows.
// TODO(rusty-bends-overhaul): a request whose reply needs more of a row than its token never takes one from a part.
pub(super) fn serves(p: &GenParams, vocab: u64) -> bool {
    p.host_picked()
        && p.force_tokens.is_none()
        && p.logprobs.is_none()
        && !p.sample_check
        && vocab > 0
        && monotone(&p.penalties)
        && direct_row_list::serves((p.temperature != 0.0).then(|| dev_params(p, vocab)).as_ref())
}

/// What a request's format admits at a position.
pub(crate) enum Gate<'a> {
    /// Everything.
    Open,
    Mask(&'a Mask),
    Grammar(&'a mut Constraint),
}

impl<'a> From<Option<&'a Mask>> for Gate<'a> {
    fn from(mask: Option<&'a Mask>) -> Self {
        mask.map_or(Self::Open, Self::Mask)
    }
}

impl Gate<'_> {
    /// Whether it admits a token. None: only its mask can tell. `probe`: a grammar's questions of this position.
    fn admits(&self, probe: &mut Option<Probe>, id: u32) -> Option<bool> {
        match self {
            Self::Open => Some(true),
            Self::Mask(m) => Some(m.has(id)),
            Self::Grammar(g) => g.admits(probe.as_mut()?, id),
        }
    }
}

/// Tokens a grammar is asked about one by one before its mask is built: a mask looks at the whole vocabulary.
const ASKED: usize = 256;

/// The token from the card's list of the row's best scores, or None: read the row.
pub(super) fn of_list(p: &GenParams, vocab: usize, list: &[u8], counts: &PenaltyState, gate: Gate<'_>, next: u32, pos: u32) -> Result<Option<i32>, String> {
    let Some((ids, bits, left)) = direct_row_list::part(list, vocab)? else { return Ok(None) };
    pick(p, vocab, &Part { ids: &ids, bits: &bits, left }, counts, gate, next, pos)
}

/// The token [`crate::sampler_penalty::pick_masked_at`] takes from the whole row at output index `next`, drawn
/// at `pos`, or None where the part does not decide it or that pick would fail. An error is one of the mask.
///
/// No adjustment falls as the score grows ([`monotone`]), so a token left out has at most the adjusted bound of
/// its lane, and at most the bound itself where nothing raises it. The listed tokens above every such bound are
/// looked at from the best one down. The first one admitted is the greedy token. A draw needs top-k admitted ones,
/// or a sampler's window that ends above what was not looked at: every total the sampler compares is then made of
/// tokens it has. Where that fails, the format's mask tells which lanes leave out a token it admits at all.
// TODO(rusty-bends-overhaul): a token only when the whole adjusted row's pick is that token: no admitted token that was not looked at reaches the bound, and a pick that fails on the whole row gives none.
pub(super) fn pick(p: &GenParams, vocab: usize, part: &Part<'_>, counts: &PenaltyState, gate: Gate<'_>, next: u32, pos: u32) -> Result<Option<i32>, String> {
    if !serves(p, vocab as u64) || !counts.matches(next) {
        return Ok(None);
    }
    // (a mask that is built already answers without work)
    let kept;
    let mut gate = match gate {
        Gate::Grammar(g) => match g.kept_mask() {
            Some(m) => {
                kept = m;
                Gate::Mask(&kept)
            }
            None => Gate::Grammar(g),
        },
        open => open,
    };
    let pen = &p.penalties;
    let lowers = never_raises(pen);
    // the keys that tokens left out may reach because something raises them, and the ids something changes
    let (mut raised, mut changed) = (Vec::new(), Ids::none(0));
    if !lowers {
        changed = Ids::none(vocab);
        let mut listed = Ids::none(vocab);
        part.ids.iter().for_each(|&id| listed.add(id as u32));
        for id in touched(pen, counts).into_iter().filter(|&id| (id as usize) < vocab) {
            changed.add(id);
            let left = part.left[id as usize % LANES];
            if left != i16::MIN && !listed.has(id) {
                let b = adjusted(pen, counts, id, bits_of(left));
                if unorderable(b) {
                    return Ok(None);
                }
                raised.push((key_of(b), id));
            }
        }
    }
    let bound = |lanes: u128, admitted: &dyn Fn(u32) -> bool| {
        let left = part.left.iter().enumerate().filter(|e| lanes >> e.0 & 1 == 1).map(|e| *e.1);
        left.chain(raised.iter().filter(|e| admitted(e.1)).map(|e| e.0)).fold(i16::MIN, i16::max)
    };
    // The listed tokens whose adjusted keys are above `bound`. None: one has a score the sampler cannot order.
    // Where nothing raises a score only those above it before are looked at: the others stay below it.
    // TODO(rusty-bends-overhaul): no listed token above the bound after its adjustment is missing, and each has its adjusted key.
    let above = |bound: i16| {
        let mut near = Vec::with_capacity(LANES);
        for (&id, &raw) in part.ids.iter().zip(part.bits) {
            let b = match lowers {
                true if key_of(raw) <= bound => continue,
                false if !changed.has(id as u32) => raw,
                _ => adjusted(pen, counts, id as u32, raw),
            };
            if unorderable(b) {
                return None;
            }
            // (a banned token is never picked)
            if b != BF16_NEG_INF && key_of(b) > bound {
                near.push((key_of(b), id));
            }
        }
        Some(near)
    };
    let dev = (p.temperature != 0.0).then(|| dev_params(p, vocab as u64));
    let mut probe = if let Gate::Grammar(g) = &gate { Some(g.probe()?) } else { None };
    let mut asked = 0;
    let admits = |id: u32| {
        asked += 1;
        if asked > ASKED && matches!(gate, Gate::Grammar(_)) { None } else { gate.admits(&mut probe, id) }
    };
    let all = bound(u128::MAX, &|_| true);
    let Some(near) = above(all) else { return Ok(None) };
    let mut token = decide(near, all, vocab, dev.as_ref(), pos, admits);
    if let (Gate::Grammar(g), Some(probe)) = (&mut gate, &probe) {
        g.probed(probe)?;
    }
    if token.is_none() {
        let built;
        let mask = match gate {
            Gate::Open => return Ok(None),
            Gate::Mask(m) => m,
            Gate::Grammar(g) => {
                built = g.mask()?;
                &*built
            }
        };
        let lanes = mask.lanes_without(part.ids.iter().map(|&id| id as u32));
        let admitted = bound(lanes, &|id| mask.has(id));
        token = above(admitted).and_then(|near| decide(near, admitted, vocab, dev.as_ref(), pos, |id| Some(mask.has(id))));
    }
    // (a token of the padding behind the request's vocabulary is refused with the whole row's words)
    let emit = crate::verified::pen_emit_vocab(vocab as u64, pen.vocab);
    Ok(token.filter(|&t| t >= 0 && (t as u64) < emit))
}

/// A set of token ids below a number.
struct Ids(Vec<u64>);

impl Ids {
    fn none(below: usize) -> Self {
        Self(vec![0; below.div_ceil(64)])
    }

    fn add(&mut self, id: u32) {
        self.0[id as usize / 64] |= 1 << (id % 64);
    }

    fn has(&self, id: u32) -> bool {
        self.0.get(id as usize / 64).is_some_and(|w| w >> (id % 64) & 1 == 1)
    }
}

/// The token of `near` (keys above `bound` and tokens), where every admitted token that is not in it has at most the
/// key `bound`. The best ones are taken from a heap: most often the first or the first few decide.
fn decide(near: Vec<(i16, i32)>, bound: i16, vocab: usize, dev: Option<&DevSampleParams>, pos: u32, mut admits: impl FnMut(u32) -> Option<bool>) -> Option<i32> {
    let Some(dev) = dev else {
        // the first token of the largest score, whatever the sign of a zero (the key of -0 is just below that of +0)
        // TODO(rusty-bends-overhaul): no token of a score the sampler takes for none ([`NEG`]) comes from a part.
        let mut best: BinaryHeap<_> = near.into_iter().map(|(key, id)| (if key == -1 { 0 } else { key }, Reverse(id))).collect();
        while let Some((_, Reverse(id))) = best.pop().filter(|e| score(e.0) > score(bound).max(NEG)) {
            if admits(id as u32)? {
                return Some(id);
            }
        }
        return None;
    };
    let mut best = BinaryHeap::from(near);
    let (mut taken, mut rest, mut window): (Vec<(i16, i32)>, i16, f32) = (Vec::new(), bound, f32::NEG_INFINITY);
    while let Some((key, id)) = best.pop() {
        let full = dev.i[0] > 0 && taken.len() >= dev.i[0] as usize && taken.last().is_some_and(|l| key < l.0);
        if full || score(key) < window {
            // nothing from here on matters
            rest = key;
            break;
        }
        if admits(id as u32)? {
            if taken.is_empty() {
                window = direct_row_list::window(key, dev);
            }
            taken.push((key, id));
        }
    }
    direct_row_list::drawn(taken, rest, vocab, dev, pos)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::direct_row_list::list_of,
        fp8::{bf16_to_f32, f32_to_bf16_rne},
        sampler_penalty::{pick_masked_at, Bias, Penalties, TokenMask},
    };

    /// Pseudo-random numbers (splitmix64).
    struct Numbers(u64);
    impl Numbers {
        fn next(&mut self, below: u64) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (z ^ (z >> 31)) % below
        }
        fn real(&mut self, from: f32, to: f32) -> f32 {
            from + (to - from) * self.next(1 << 20) as f32 / (1 << 20) as f32
        }
    }

    /// Scores like a model's: a bell, a few tokens far above it, or steps of a quarter with many equal ones.
    fn row(n: &mut Numbers, vocab: usize, kind: u64) -> Vec<u16> {
        let mut row: Vec<u16> = (0..vocab)
            .map(|_| match kind {
                0 => (0..4).map(|_| n.real(-0.5, 0.5)).sum::<f32>() * 12.0 - 2.0,
                1 => n.next(60) as f32 / 4.0 - 7.5,
                _ => n.real(-9.0, 1.0),
            })
            .map(f32_to_bf16_rne)
            .collect();
        if kind == 2 {
            (0..12).for_each(|_| row[n.next(vocab as u64) as usize] = f32_to_bf16_rne(n.real(4.0, 20.0)));
        }
        row
    }

    fn best(row: &[u16], n: usize) -> Vec<u32> {
        let mut ids: Vec<u32> = (0..row.len() as u32).collect();
        ids.sort_by(|&a, &b| bf16_to_f32(row[b as usize]).total_cmp(&bf16_to_f32(row[a as usize])).then(a.cmp(&b)));
        ids.truncate(n);
        ids
    }

    /// Whatever the penalties, the bias, the grammar, the sampler and the row: a token from the list is the
    /// token of the whole row, and where that pick fails the list gives none.
    #[test]
    fn a_token_from_the_list_is_the_one_the_whole_adjusted_row_gives() {
        let mut n = Numbers(133);
        let (mut tried, mut decided, mut failed) = ([0; 4], [0; 4], 0);
        for round in 0..1_600u32 {
            let vocab = [2_000, 5_000, 300, 12_000][round as usize % 4];
            let kind = n.next(3);
            let row = row(&mut n, vocab, kind);
            let top = best(&row, 40);
            let any = |n: &mut Numbers| if n.next(2) == 0 { top[n.next(40) as usize] } else { n.next(vocab as u64) as u32 };
            let raises = round % 8 == 7;
            let entries = (0..n.next(6)).map(|_| {
                let id = any(&mut n);
                (id, if n.next(4) == 0 { Bias::Ban } else { Bias::Add(n.real(-12.0, if raises { 12.0 } else { 0.0 })) })
            });
            let entries: std::collections::BTreeMap<_, _> = entries.collect();
            let lowest = if raises { -1.0 } else { 0.0 };
            let penalties = Penalties {
                presence: n.real(lowest, 1.5) * n.next(2) as f32,
                frequency: n.real(lowest, 1.0) * n.next(2) as f32,
                repetition: if n.next(2) == 0 { 1.0 } else { n.real(1.0 + lowest / 2.0, 1.6) },
                bias: TokenMask::new(entries.into_iter().collect()),
                ..Penalties::for_vocab(vocab as u64)
            };
            // none, a few ids, most ids, or none at all
            let kind = n.next(4) as usize;
            let mask = match kind {
                0 => None,
                1 => Some((0..1 + n.next(5)).map(|_| any(&mut n)).collect::<Vec<_>>()),
                2 => Some((0..vocab as u32).filter(|_| n.next(5) > 0).collect()),
                _ => Some((0..n.next(200)).map(|_| n.next(vocab as u64) as u32).collect()),
            }
            .map(|ids| Mask::of(vocab, ids));
            let p = GenParams {
                temperature: [0.0, 0.7, 1.0, 0.0][n.next(4) as usize],
                top_k: [0, 1, 20, 64, 128][n.next(5) as usize],
                top_p: [1.0, 0.95, 0.5][n.next(3) as usize],
                min_p: [0.0, 0.05, 0.005][n.next(3) as usize],
                seed: u64::from(round),
                penalties: Penalties { bias: if penalties.active() { penalties.bias } else { TokenMask::new(vec![(1, Bias::Add(-1.0))]) }, ..penalties },
                ..GenParams::default()
            };
            assert!(serves(&p, vocab as u64), "{p:?}");
            let mut counts = PenaltyState::begin(10);
            for _ in 0..n.next(30) {
                let id = any(&mut n);
                // a banned token is never emitted, so it is never counted either
                if !matches!(p.penalties.bias.class(id), crate::verified::PenBias::PbBan) {
                    counts.commit(&p.penalties, id as i32).unwrap();
                }
            }
            let next = 10 + counts.generated() as u32;
            let mut padded = row.clone();
            padded.resize(vocab.next_multiple_of(LANES), f32_to_bf16_rne(-1000.0));
            let got = of_list(&p, vocab, &list_of(&padded), &counts, mask.as_ref().into(), next, next - 1).unwrap();
            let whole = pick_masked_at(&p.penalties, &counts, &mut row.clone(), &dev_params(&p, vocab as u64), next, next - 1, mask.as_ref());
            tried[kind] += 1;
            match (got, &whole) {
                (Some(t), w) => {
                    decided[kind] += 1;
                    assert_eq!(w.as_ref().ok(), Some(&t), "round {round}: {whole:?} {p:?}");
                }
                (None, Err(_)) => failed += 1,
                (None, Ok(_)) => {}
            }
        }
        assert!(tried.iter().zip(decided).all(|(&t, d)| d * 5 > t) && failed > 0, "{decided:?} of {tried:?}, {failed} failed");
    }

    #[test]
    fn a_token_the_list_leaves_out_keeps_the_row_only_where_it_can_win() {
        const V: usize = 128 * 40;
        // lane 3 has more good tokens than a list keeps; lane 5 has the best one
        let mut row = vec![f32_to_bf16_rne(-5.0); V];
        (0..12).for_each(|v| row[3 + 128 * v] = f32_to_bf16_rne(10.0 - v as f32));
        row[5] = f32_to_bf16_rne(9.5);
        let list = list_of(&row);
        let take = |entries: Vec<(u32, Bias)>, mask: Option<Mask>| {
            let p = GenParams { temperature: 0.0, penalties: Penalties { bias: TokenMask::new(entries), ..Penalties::for_vocab(V as u64) }, ..GenParams::default() };
            let counts = PenaltyState::begin(4);
            let got = of_list(&p, V, &list, &counts, mask.as_ref().into(), 4, 3).unwrap();
            let whole = pick_masked_at(&p.penalties, &counts, &mut row.clone(), &dev_params(&p, V as u64), 4, 3, mask.as_ref());
            assert!(got.is_none() || whole == Ok(got.unwrap()));
            got
        };
        let left = 3 + 128 * 8;
        assert_eq!(take(vec![(3, Bias::Add(-1.0))], None), Some(5));
        // a bias that lifts a token past the best one is seen only in the row, a smaller one changes nothing
        assert_eq!(take(vec![(left, Bias::Add(9.0))], None), None);
        assert_eq!(take(vec![(left, Bias::Add(1.0))], None), Some(3));
        // a listed token is lifted by its own score
        assert_eq!(take(vec![(5, Bias::Add(1.0))], None), Some(5));
        // a grammar that admits a token left out of lane 3 asks for the row, one of a lane whose rest is low does not
        assert_eq!(take(vec![(9, Bias::Ban)], Some(Mask::of(V, [left, 3 + 128 * 9]))), None);
        assert_eq!(take(vec![(9, Bias::Ban)], Some(Mask::of(V, [3 + 128 * 5, 7 + 128 * 30]))), Some(3 + 128 * 5));
        assert_eq!(take(vec![(9, Bias::Ban)], Some(Mask::of(V, [3 + 128 * 2]))), Some(3 + 128 * 2));
        // scores that the sampler takes for none are the whole row's to refuse
        let mut low = vec![0xF300u16; V];
        low[1] = 0xF200;
        let p = GenParams { temperature: 0.0, penalties: Penalties { presence: 1.0, ..Penalties::for_vocab(V as u64) }, ..GenParams::default() };
        assert_eq!(of_list(&p, V, &list_of(&low), &PenaltyState::begin(4), Gate::Open, 4, 3), Ok(None));
        // zeros of both signs are one score, and its first token wins, also where a penalty made one of them
        for (first, second, lowered) in [(0x8000, 0x0000, 0xBF80), (0x0000, 0x8000, 0xBF80), (0x8000, 0x0000, 0x3F80)] {
            let mut zeros = vec![0xC000u16; V];
            (zeros[200], zeros[700], zeros[90]) = (first, second, lowered);
            let p = GenParams { temperature: 0.0, penalties: Penalties { presence: 1.0, ..Penalties::for_vocab(V as u64) }, ..GenParams::default() };
            let mut counts = PenaltyState::begin(4);
            counts.commit(&p.penalties, 90).unwrap();
            let whole = pick_masked_at(&p.penalties, &counts, &mut zeros.clone(), &dev_params(&p, V as u64), 5, 4, None);
            assert_eq!(of_list(&p, V, &list_of(&zeros), &counts, Gate::Open, 5, 4).unwrap(), whole.ok());
        }
        // a row with a score that is no number is the caller's
        let mut bad = row.clone();
        bad[9] = 0x7FC0;
        let p = GenParams { penalties: Penalties { presence: 1.0, ..Penalties::for_vocab(V as u64) }, ..GenParams::default() };
        assert_eq!(of_list(&p, V, &list_of(&bad), &PenaltyState::begin(4), Gate::Open, 4, 3), Ok(None));
    }

    #[test]
    fn requests_that_need_more_of_a_row_than_a_token_are_not_served() {
        let penalties = || Penalties { presence: 1.0, ..Penalties::for_vocab(64) };
        let p = || GenParams { penalties: penalties(), ..GenParams::default() };
        assert!(serves(&p(), 64) && serves(&GenParams { temperature: 0.0, ..p() }, 64) && !serves(&p(), 0));
        for q in [
            GenParams::default(),
            GenParams { force_tokens: Some(vec![1]), ..p() },
            GenParams { logprobs: Some(crate::logprobs::LogprobTap::new(0)), ..p() },
            GenParams { sample_check: true, ..p() },
            GenParams { temperature: 0.7, top_k: 200, ..p() },
            GenParams { penalties: Penalties { repetition: -1.0, ..penalties() }, ..p() },
        ] {
            assert!(!serves(&q, 1_000), "{q:?}");
        }
    }

    /// A grammar asked token by token gives the tokens of its masks, and builds few of them.
    #[test]
    fn a_grammar_is_asked_only_about_the_best_tokens() {
        use crate::grammar::{build, constraint::Plan, vocab::{Kind, TokenTable}};
        const V: usize = 128 * 12;
        let mut n = Numbers(7);
        // the bytes, then pieces of two to five letters, digits, quotes and brackets
        let mut bytes: Vec<Vec<u8>> = (0u8..128).map(|b| vec![b]).collect();
        let letters = b"abcxyz0123\": ,{}[]-.\\n";
        bytes.extend((128..V).map(|_| (0..2 + n.next(4)).map(|_| letters[n.next(letters.len() as u64) as usize]).collect::<Vec<u8>>()));
        let mut kinds = vec![Kind::Text; V];
        (bytes[0], kinds[0]) = (Vec::new(), Kind::End);
        let table = std::sync::Arc::new(TokenTable::new(bytes, kinds));
        let schema = crate::json::parse_json(r#"{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"array","items":{"type":"integer"}}},"required":["a","b"]}"#).unwrap();
        let grammar = build::schema_doc(&schema).unwrap();
        let start = grammar.start().unwrap();
        let plan = std::sync::Arc::new(Plan::new(grammar, table, None, start, "test".into()));
        for (temperature, top_k) in [(0.0, 0), (1.0, 20), (0.7, 0)] {
            let p = GenParams { temperature, top_k, seed: 3, grammar: Some(plan.clone()), penalties: Penalties::for_vocab(V as u64), ..GenParams::default() };
            assert!(p.host_picked() && serves(&p, V as u64));
            let (mut whole, mut lazy) = (Constraint::begin(plan.clone()), Constraint::begin(plan.clone()));
            let mut counts = PenaltyState::begin(2);
            let (mut decided, mut steps) = (0, 0);
            for step in 0..120u32 {
                let row: Vec<u16> = (0..V).map(|_| f32_to_bf16_rne((0..4).map(|_| n.real(-0.5, 0.5)).sum::<f32>() * 12.0)).collect();
                let got = of_list(&p, V, &list_of(&row), &counts, Gate::Grammar(&mut lazy), 2 + step, 1 + step).unwrap();
                let mask = whole.mask().unwrap();
                let want = pick_masked_at(&p.penalties, &counts, &mut row.clone(), &dev_params(&p, V as u64), 2 + step, 1 + step, Some(&mask)).unwrap();
                assert!(got.is_none_or(|t| t == want), "step {step}: {got:?} for {want}");
                decided += u32::from(got.is_some());
                steps += 1;
                if want == 0 {
                    break;
                }
                counts.commit(&p.penalties, want).unwrap();
                whole.commit(want).unwrap();
                lazy.commit(want).unwrap();
            }
            assert!(decided * 3 > steps, "{decided} of {steps} at {temperature}");
            assert!(lazy.stats.masks_built * 2 < u64::from(steps), "{steps} steps: {:?}", lazy.stats);
        }
    }
}

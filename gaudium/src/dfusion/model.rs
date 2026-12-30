//! The kinds of DFusion models and their sizes.
//!
//! All backends learn the same residual score over a short candidate list.
//! For cold start a bounded sparse conditional model supplies that list itself.
//! Only the target engine decides which proposed tokens are committed.
use super::{
    adapter::Adapter,
    checkpoint::{Reader, Writer},
    config::Options,
};
pub(crate) const TOP: usize = 16;
pub(crate) const HISTORY: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Backend {
    DSpine = 1,
    Seed = 2,
    DFlash2 = 3,
}
impl Backend {
    pub(crate) fn id(self) -> &'static str {
        match self {
            Self::DSpine => "dspine",
            Self::Seed => "seed",
            Self::DFlash2 => "dflash2",
        }
    }
    pub(crate) fn read(n: u8) -> Result<Self, String> {
        match n {
            1 => Ok(Self::DSpine),
            2 => Ok(Self::Seed),
            3 => Ok(Self::DFlash2),
            _ => Err("unknown DFusion backend".into()),
        }
    }
    /// Some drafters expose an entire shortlist. Others can supply only
    /// one proposal, so the local suffix model supplies alternative tokens.
    pub(crate) fn uses_suffixes(self) -> bool {
        matches!(self, Self::Seed | Self::DFlash2)
    }
    pub(crate) fn portable_bytes(self, rank: usize) -> Result<(usize, usize), String> {
        let (parameters, adapter) = Adapter::layout(rank)?;
        let bytes = super::checkpoint::EXPORT_OVERHEAD
            + adapter
            + if self.uses_suffixes() {
                BUCKETS * 16
            } else {
                0
            };
        Ok((parameters, bytes))
    }
    pub(crate) fn extra(self) -> usize {
        if self.uses_suffixes() {
            BUCKETS * std::mem::size_of::<Bucket>()
        } else {
            0
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct History {
    ids: [u32; HISTORY],
    n: u8,
}
impl History {
    pub(crate) fn push(&mut self, token: u32) {
        if self.n as usize == HISTORY {
            self.ids.rotate_left(1)
        } else {
            self.n += 1
        }
        self.ids[self.n as usize - 1] = token;
    }
    pub(crate) fn ids(&self) -> &[u32] {
        &self.ids[..self.n as usize]
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Row {
    pub(crate) ids: [u32; TOP],
    pub(crate) scores: [f32; TOP],
    pub(crate) len: u8,
}
impl Row {
    pub(crate) fn best(&self) -> usize {
        let mut best = 0;
        for i in 1..self.len as usize {
            if self.scores[i] > self.scores[best] {
                best = i
            }
        }
        best
    }
    fn add(&mut self, token: u32, score: f32) {
        let n = self.len as usize;
        if let Some(i) = self.ids[..n].iter().position(|&id| id == token) {
            self.scores[i] += score;
        } else if n < TOP {
            self.ids[n] = token;
            self.scores[n] = score;
            self.len += 1;
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Example {
    pub(crate) history: History,
    pub(crate) row: Row,
    pub(crate) target: u32,
    pub(crate) position: u8,
    pub(crate) group: u8,
}

impl Example {
    // TODO(rusty-bends-overhaul): only vocabulary IDs may enter the persistent
    // suffix model, including history and hints supplied by a live verifier.
    pub(crate) fn in_vocab(&self, vocab: u32) -> bool {
        self.target < vocab
            && self.history.ids().iter().all(|&id| id < vocab)
            && self
                .row
                .ids
                .get(..self.row.len as usize)
                .is_some_and(|row| row.iter().all(|&id| id < vocab))
    }
}

const ORDERS: [usize; 4] = [1, 2, 4, 8];
const BLOCK: usize = 4096;
const BUCKETS: usize = BLOCK * ORDERS.len();

// Two heavy hitters per hashed suffix. No prompt or ordered sequence is serialized.
// The tags separate collisions and unseen suffixes back off to shorter ones.
#[derive(Debug, Clone, Copy, Default)]
struct Bucket {
    tag: u32,
    tokens: [u32; 2],
    counts: [u16; 2],
}
impl Bucket {
    fn learn(&mut self, tag: u32, token: u32) {
        if self.tag != tag {
            *self = Self {
                tag,
                ..Self::default()
            }
        }
        if self.counts.contains(&u16::MAX) {
            self.counts = self.counts.map(|n| n / 2)
        }
        if let Some(i) = (0..2).find(|&i| self.tokens[i] == token && self.counts[i] > 0) {
            self.counts[i] += 1;
        } else if let Some(i) = self.counts.iter().position(|&c| c == 0) {
            self.tokens[i] = token;
            self.counts[i] = 1;
        } else {
            self.counts = self.counts.map(|n| n - 1);
        }
    }
}

#[derive(Clone, Debug)]
struct Seed(Vec<Bucket>);
impl Seed {
    fn indices(history: &[u32]) -> impl Iterator<Item = (usize, u32)> + '_ {
        ORDERS
            .into_iter()
            .enumerate()
            .take_while(|(_, n)| *n <= history.len())
            .map(|(i, n)| {
                let mut h = 0x3f29_59b9u32;
                for &id in &history[history.len() - n..] {
                    h = (h ^ id).wrapping_mul(0x9e37_79b1);
                    h = (h ^ (h >> 16)).rotate_left(13);
                }
                (i * BLOCK + (h as usize & (BLOCK - 1)), h)
            })
    }
    fn row(&self, history: &[u32], proposal: Option<u32>) -> Row {
        let mut row = Row::default();
        for (index, tag) in Self::indices(history) {
            let b = &self.0[index];
            if b.tag != tag {
                continue;
            }
            for (&id, &n) in b.tokens.iter().zip(&b.counts) {
                if n > 0 {
                    row.add(
                        id,
                        ((index / BLOCK + 1) as f32) * (1.0 + (n as f32).ln()).min(4.0),
                    )
                }
            }
        }
        if let Some(id) = proposal {
            // A single observation can contribute at most 1+2+3+4 across
            // the four suffixes. Give the base token a larger prior. The
            // trained residual and recurring evidence can overrule it.
            row.add(id, 12.);
        }
        for score in &mut row.scores[..row.len as usize] {
            *score = score.ln()
        }
        row
    }

    /// A verifier that can step one token at a time should not spend a
    /// full block trying repeats of an unknown anchor. After the first
    /// token, a common singleton (e.g. punctuation) is too weak a match.
    fn supports(&self, history: &[u32]) -> bool {
        Self::indices(history)
            .skip(usize::from(history.len() > 1))
            .any(|(index, tag)| {
                let b = &self.0[index];
                b.tag == tag && b.counts != [0, 0]
            })
    }
    /// For a pretrained block drafter, frequent punctuation at short
    /// orders can outweigh a good contextual proposal. Require repeated
    /// support in the longest available suffix and no competing successor
    /// there. A collision, short history or ambiguous field keeps the base.
    fn correction(&self, history: &[u32]) -> Option<u32> {
        if history.len() < 2 {
            return None;
        }
        let (idx, tag) = Self::indices(history).last()?;
        let b = &self.0[idx];
        if b.tag != tag {
            return None;
        }
        match b.counts {
            [n, 0] if n >= 4 => Some(b.tokens[0]),
            [0, n] if n >= 4 => Some(b.tokens[1]),
            _ => None,
        }
    }
    fn learn(&mut self, history: &[u32], token: u32) {
        for (index, tag) in Self::indices(history) {
            self.0[index].learn(tag, token)
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Model {
    pub(crate) adapter: Adapter,
    seed: Option<Seed>,
}
impl Model {
    pub(crate) fn new(kind: Backend, rank: usize) -> Result<Self, String> {
        Ok(Self {
            adapter: Adapter::new(rank, 0x4741_5544_4955_4d31)?,
            seed: kind
                .uses_suffixes()
                .then(|| Seed(vec![Bucket::default(); BUCKETS])),
        })
    }

    pub(crate) fn size(&self) -> usize {
        super::checkpoint::EXPORT_OVERHEAD
            + self.adapter.inference_bytes()
            + if self.seed.is_some() { BUCKETS * 16 } else { 0 }
    }

    pub(crate) fn fits(&self, o: &Options) -> Result<(), String> {
        if self.adapter.rank() > o.max_rank
            || self.adapter.parameters() > o.max_parameters
            || self.size() > o.max_size
        {
            return Err(
                "DFusion learned head exceeds the configured size, parameter or rank limit".into(),
            );
        }
        Ok(())
    }
    pub(crate) fn pick(&self, history: History, pos: usize, row: &Row) -> usize {
        let len = row.len as usize;
        if len < 2 {
            return 0;
        }
        let mut adjusted = *row;
        if self
            .adapter
            .logits(
                history.ids(),
                pos,
                &row.ids[..len],
                &row.scores[..len],
                &mut adjusted.scores[..len],
            )
            .is_err()
        {
            return row.best();
        }
        adjusted.best()
    }
    pub(crate) fn learn(&mut self, ex: &Example, lr: f32) -> Result<bool, String> {
        let mut row = ex.row;
        if let Some(seed) = &mut self.seed {
            let hint = (row.len == 1).then_some(row.ids[0]);
            row = seed.row(ex.history.ids(), hint);
            seed.learn(ex.history.ids(), ex.target);
        }
        let n = row.len as usize;
        let hit = n > 1
            && self
                .adapter
                .train(
                    ex.history.ids(),
                    ex.position as usize,
                    &row.ids[..n],
                    &row.scores[..n],
                    ex.target,
                    lr,
                )?
                .is_some();
        Ok(hit || self.seed.is_some())
    }
    pub(crate) fn refine(
        &self,
        history: History,
        pos: usize,
        proposal: u32,
    ) -> Result<u32, String> {
        let seed = self
            .seed
            .as_ref()
            .ok_or("missing DFusion block correction model")?;
        let Some(supported) = seed.correction(history.ids()).filter(|&id| id != proposal) else {
            return Ok(proposal);
        };
        let row = seed.row(history.ids(), Some(proposal));
        let chosen = row.ids[self.pick(history, pos, &row)];
        Ok(if supported == chosen {
            chosen
        } else {
            proposal
        })
    }
    pub(crate) fn supports(&self, history: History) -> Result<bool, String> {
        let seed = self
            .seed
            .as_ref()
            .ok_or("DFusion needs a seed model to draft")?;
        Ok(seed.supports(history.ids()))
    }

    pub(crate) fn propose(&self, mut history: History, ids: &mut [i32]) -> Result<(), String> {
        let seed = self
            .seed
            .as_ref()
            .ok_or("DFusion needs a seed model to draft")?;
        let mut previous = *history.ids().last().ok_or("missing DFusion anchor")?;
        for (pos, id) in ids.iter_mut().enumerate() {
            let row = seed.row(history.ids(), None);
            if row.len > 0 {
                previous = row.ids[self.pick(history, pos, &row)]
            }
            *id = previous as i32;
            history.push(previous);
        }
        Ok(())
    }
    pub(crate) fn write(&self, w: &mut Writer, optimizer: bool) {
        w.bytes(&self.adapter.encode(optimizer));
        if let Some(seed) = &self.seed {
            for bucket in &seed.0 {
                w.u32(bucket.tag);
                for i in 0..2 {
                    w.u32(if bucket.counts[i] == 0 {
                        0
                    } else {
                        bucket.tokens[i]
                    })
                }
                w.u32(bucket.counts[0] as u32 | (bucket.counts[1] as u32) << 16);
            }
        }
    }
    // TODO(rusty-bends-overhaul): validate every candidate against the bound vocabulary before making a model visible.
    pub(crate) fn read(
        r: &mut Reader<'_>,
        backend: Backend,
        vocab: u32,
        training: bool,
    ) -> Result<Self, String> {
        let adapter = Adapter::decode(r.bytes()?)?;
        if adapter.has_optimizer() != training {
            return Err("DFusion optimizer state does not match the checkpoint type".into());
        }
        let seed = if backend.uses_suffixes() {
            let mut buckets = Vec::with_capacity(BUCKETS);
            for _ in 0..BUCKETS {
                let tag = r.u32()?;
                let tokens = [r.u32()?, r.u32()?];
                if tokens.iter().any(|id| *id >= vocab) {
                    return Err("out of range DFusion token".into());
                }
                let counts = r.u32()?;
                buckets.push(Bucket {
                    tag,
                    tokens,
                    counts: [counts as u16, (counts >> 16) as u16],
                });
            }
            Some(Seed(buckets))
        } else {
            None
        };
        Ok(Self { seed, adapter })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_a_learned_suffix_justifies_a_verify_block() {
        let mut seed = Seed(vec![Bucket::default(); BUCKETS]);
        assert!(!seed.supports(&[]));
        assert!(!seed.supports(&[1]));
        seed.learn(&[1, 2], 3);
        assert!(seed.supports(&[2]));
        assert!(!seed.supports(&[4, 2]));
        assert!(seed.supports(&[0, 1, 2]));
        let (index, _) = Seed::indices(&[1, 2]).last().unwrap();
        seed.0[index].tag ^= 1;
        assert!(!seed.supports(&[1, 2]));
        seed.learn(&[1, 2], 3);
        seed.learn(&[1, 2], 4);
        seed.learn(&[1, 2], 5);
        assert!(!seed.supports(&[1, 2]));
    }

    #[test]
    fn trained_seed_continues_a_verified_sequence() {
        let mut head = Model::new(Backend::Seed, 8).unwrap();
        let mut history = History::default();
        history.push(22);
        for id in [14, 26, 20, 14, 26, 20] {
            head.learn(
                &Example {
                    history,
                    row: Row::default(),
                    target: id,
                    position: 0,
                    group: 0,
                },
                0.01,
            )
            .unwrap();
            history.push(id);
        }
        let mut out = [0; 3];
        head.propose(history, &mut out).unwrap();
        assert_eq!(out, [14, 26, 20]);
        for id in 0..10 {
            history.push(id);
        }
        assert_eq!(history.ids(), [2, 3, 4, 5, 6, 7, 8, 9]);
    }

    #[test]
    fn repeated_shortcuts_cannot_overrule_unseen_or_ambiguous_long_contexts() {
        let mut seed = Seed(vec![Bucket::default(); BUCKETS]);
        let context = [1, 2, 3, 4, 5, 6, 7, 8];
        for _ in 0..3 {
            seed.learn(&context, 10);
        }
        assert_eq!(seed.correction(&context), None);
        seed.learn(&context, 10);
        assert_eq!(seed.correction(&context), Some(10));
        for _ in 0..20 {
            seed.learn(&context, 10);
        }
        assert_eq!(seed.correction(&[9, 2, 3, 4, 5, 6, 7, 8]), None);
        assert_eq!(seed.correction(&[8]), None);
        seed.learn(&context, 11);
        assert_eq!(seed.correction(&context), None);
        // A tag from another suffix that mapped to this bucket is unusable.
        let (idx, tag) = Seed::indices(&context).last().unwrap();
        seed.0[idx] = Bucket {
            tag: tag ^ 1,
            counts: [20, 0],
            tokens: [10, 0],
        };
        assert_eq!(seed.correction(&context), None);
    }
}

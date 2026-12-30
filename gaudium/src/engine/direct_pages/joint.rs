//! Attention over K/V caches whose rows hold every head of a position, for the Direct engines.
//!
//! The heads of a position lie side by side, `width` channels each, in one row of the K cache and
//! one of the V cache. The heads of a prompt tile read their columns out of those rows, each with
//! products of its own. The few rows of a reply step share products: the queries of several K/V
//! heads are the rows of one matrix, zero but at the channels of their own head, so the keys of the
//! others add nothing to a score, and one product takes their probabilities to the values of all
//! of them, of which a row's own channels are read. The matrix engines compute only the two halves
//! of such a product that hold something (`with_diagonal_halves`).
//!
//! Whichever rows and heads share a product, each sum is over the keys of one page of [`PAGE`]
//! positions, counted from the first one, or over the first multiple of 512 of them that holds
//! every key a row sees. A token's result is then the same alone, in a verify step and in a
//! prompt tile of any width.
use super::{super::direct_abi::HALVES, grid::part, Error};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::dag::Operation,
    tpc::{Element, Operand},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Fp8Matrix, Gemm};

type Result<T> = std::result::Result<T, Error>;

/// Positions of a page of the caches. No product sums over more keys.
pub(crate) const PAGE: u64 = 4096;
/// The most rows of a product that several K/V heads share. Two products of half the heads each are
/// faster than one of twice the rows (8 heads of 128 channels, 16 rows: 9.3 and 16.9 us a page in
/// BF16).
const SHARED_ROWS: u64 = 256;
/// The fewest rows of a product whose rows go in blocks.
const BLOCK_ROWS: u32 = 96;
/// The most products a fold waits for one by one, and how far apart the chain is that replaces
/// them: the SDK takes no launch that waits for many more.
const FOLD_WAITS: usize = 48;
const CHAIN: usize = 16;
/// How many units after its own a unit's value product is issued: the matrix engines score the next
/// unit while the TPCs make this one's probabilities.
const LAG: u64 = 1;

/// The heads of a model's attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Heads {
    /// K/V heads.
    pub kv: u64,
    /// Query heads of each.
    pub queries: u64,
    /// Channels of one head.
    pub width: u64,
}

impl Heads {
    /// Channels of a row of a K or V cache.
    pub(crate) const fn row(self) -> u64 {
        self.kv * self.width
    }
}

/// The numbers of the caches, and of what the attention over them computes with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Numbers {
    /// BF16 keys and values: FP32 scores and BF16 probabilities.
    Bf16,
    /// BF16 keys and FP8 values: BF16 scores in 1/512 octaves and FP8 probabilities.
    Values8,
    /// FP8 keys and values, and FP8 queries: scores and probabilities as with FP8 values.
    Fp8,
}

impl Numbers {
    pub(crate) const fn values8(self) -> bool {
        !matches!(self, Self::Bf16)
    }
    /// What a load's reports call the caches.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::Values8 => "BF16 keys, FP8 values",
            Self::Fp8 => "FP8",
        }
    }
    /// What `gaudium_attn_rows` calls them.
    pub(crate) const fn form(self) -> u32 {
        self as u32
    }
    pub(crate) const fn query(self) -> Element {
        self.key()
    }
    pub(crate) const fn key(self) -> Element {
        match self {
            Self::Bf16 | Self::Values8 => Element::Bf16,
            Self::Fp8 => Element::Fp8_143,
        }
    }
    pub(crate) const fn value(self) -> Element {
        match self {
            Self::Bf16 => Element::Bf16,
            Self::Values8 | Self::Fp8 => Element::Fp8_143,
        }
    }
    pub(crate) const fn score(self) -> Element {
        match self {
            Self::Bf16 => Element::F32,
            Self::Values8 | Self::Fp8 => Element::Bf16,
        }
    }
    /// The probabilities have the numbers of the values they weigh.
    pub(crate) const fn prob(self) -> Element {
        self.value()
    }
}

/// A TPC launch by the name, parameters and operands of its contract.
pub(crate) struct Launch {
    pub guid: &'static str,
    pub params: Vec<u32>,
    pub args: Vec<(Operand, Vec<u32>, Span)>,
}

/// One node of an attention, for the engine to bind.
pub(crate) enum Step {
    Product(Operation),
    Launch(Launch),
}

/// The attention of one model over its caches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Attend {
    pub heads: Heads,
    pub numbers: Numbers,
    /// The owner takes every product as one tile of rows, and none of them looped.
    pub single: bool,
}

/// Where one layer's attention of a reply step works: its caches, the queries of all its products,
/// each page's part of the answer and its statistics, and the answer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layer {
    /// The position of the step's first token.
    pub cursor: Span,
    pub keys: Span,
    pub values: Span,
    pub query: Span,
    pub partial: Span,
    pub stats: Span,
    pub answer: Span,
}

#[derive(Clone, Default)]
struct Track {
    writer: Option<usize>,
    readers: Vec<usize>,
}

/// Reusable places of `N` named parts in a shared area (typically SRAM), taken in turn by units of
/// a program.
///
/// The SDK infers writer-to-reader edges inside reuse spans, but never write-after-read or
/// write-after-write edges. [`Self::read`] records distinct readers since the last write; when a
/// part is overwritten, [`Self::write`] emits explicit edges from all distinct earlier readers
/// (whose inferred RAW edges already make the prior writer an ancestor), or from the prior writer
/// directly if no other node read the part.
pub(crate) struct Places<const N: usize> {
    spans: Vec<[Span; N]>,
    tracks: Vec<[Track; N]>,
    next: usize,
}

/// Pairs of places for the scores and the probabilities of a reply step.
pub(crate) type Slots = Places<2>;

impl<const N: usize> Places<N> {
    /// Bytes one place of `parts` takes, with every part starting on a [`CACHE_LINE`] boundary.
    /// `None` if `N == 0`, any part is zero, or the aligned sum overflows.
    // TODO(rusty-bends-overhaul): each part is nonempty, cache-line aligned, and the sum does not overflow.
    pub(crate) fn place_bytes(parts: [u64; N]) -> Option<u64> {
        if N == 0 {
            return None;
        }
        parts.into_iter().try_fold(0u64, |sum, bytes| {
            if bytes == 0 {
                return None;
            }
            sum.checked_add(bytes.checked_next_multiple_of(CACHE_LINE)?)
        })
    }

    /// Bytes `n` places of `parts` take in one contiguous area.
    pub(crate) fn bytes(parts: [u64; N], n: u64) -> Option<u64> {
        Self::place_bytes(parts)?.checked_mul(n)
    }

    /// How many places of `parts` fit `free` bytes (up to `want`, and at least `least`), or `None`
    /// to refuse at plan time. Subtract co-resident bytes from `free` before calling.
    // TODO(rusty-bends-overhaul): if Some(n) is returned, least <= n <= want and n * place_bytes(parts) <= free.
    pub(crate) fn fit(free: u64, parts: [u64; N], want: u64, least: u64) -> Option<u64> {
        if least == 0 || want < least {
            return None;
        }
        let one = Self::place_bytes(parts)?;
        let n = (free / one).min(want);
        (n >= least).then_some(n)
    }

    /// Pre-carved places of `N` parts each.
    pub(crate) fn new(spans: Vec<[Span; N]>) -> Self {
        let tracks = (0..spans.len()).map(|_| std::array::from_fn(|_| Track::default())).collect();
        Self { spans, tracks, next: 0 }
    }

    /// `n` places of `parts` one after the other in `area`, each part starting on a [`CACHE_LINE`]
    /// boundary and pairwise disjoint.
    // TODO(rusty-bends-overhaul): every carved span is nonempty, cache-line aligned, inside `area`,
    // and pairwise disjoint across all places and parts.
    pub(crate) fn cut(area: Span, parts: [u64; N], n: u64) -> Result<Self> {
        if n == 0 {
            return Ok(Self::new(Vec::new()));
        }
        if !area.address().is_multiple_of(CACHE_LINE) {
            return Err("unaligned reuse area".into());
        }
        if Self::fit(area.bytes(), parts, n, n) != Some(n) {
            return Err("reuse area does not hold the requested places".into());
        }
        let stride = Self::bytes(parts, 1).ok_or("invalid reuse part sizes")?;
        let mut spans = Vec::with_capacity(usize::try_from(n)?);
        for i in 0..n {
            let mut at = i * stride;
            let mut place = [area; N];
            for (dst, &bytes) in place.iter_mut().zip(&parts) {
                *dst = area.subspan(at, bytes)?;
                at += bytes.next_multiple_of(CACHE_LINE);
            }
            spans.push(place);
        }
        Ok(Self::new(spans))
    }

    /// Number of places carved.
    pub(crate) fn len(&self) -> usize {
        self.spans.len()
    }

    /// Span of `part` in `place`.
    pub(crate) fn span(&self, place: usize, part: usize) -> Span {
        self.spans[place][part]
    }

    /// Node `node` writes `part` of `place`: emits unique explicit edges from every other distinct
    /// reader since the last write (which transitively covers the prior writer via SDK RAW
    /// inference), or from the prior writer if no other node read the part, then records `node` as
    /// the new writer.
    // TODO(rusty-bends-overhaul): no node writes a part before every earlier writer and reader of it,
    // and no duplicate or self-edge is emitted.
    pub(crate) fn write(&mut self, place: usize, part: usize, node: usize, edges: &mut Vec<(usize, usize)>) {
        let track = &mut self.tracks[place][part];
        let mut push = |u: usize| {
            if u != node && !edges.contains(&(u, node)) {
                edges.push((u, node));
            }
        };
        let mut emitted = false;
        for r in track.readers.drain(..) {
            if r != node {
                push(r);
                emitted = true;
            }
        }
        if !emitted {
            if let Some(w) = track.writer {
                push(w);
            }
        }
        track.writer = Some(node);
    }

    /// Node `node` reads `part` of `place`, so the next write to it waits for `node`.
    pub(crate) fn read(&mut self, place: usize, part: usize, node: usize) {
        let track = &mut self.tracks[place][part];
        if track.writer != Some(node) && !track.readers.contains(&node) {
            track.readers.push(node);
        }
    }

    /// The next units belong to another program, which starts when the earlier ones are done.
    pub(crate) fn restart(&mut self) {
        for place in &mut self.tracks {
            for track in place {
                track.writer = None;
                track.readers.clear();
            }
        }
        self.next = 0;
    }

    /// Every span that a program may write more than once.
    pub(crate) fn reuse(&self) -> impl Iterator<Item = Span> + '_ {
        self.spans.iter().flatten().copied()
    }

    /// Every place that a program may write more than once (alias of [`Self::reuse`]).
    pub(crate) fn places(&self) -> impl Iterator<Item = Span> + '_ {
        self.reuse()
    }
}

fn bf(x: Span, stride: u32) -> Bf16Matrix {
    Bf16Matrix::new(x.address(), x.bytes(), stride)
}
fn fp(x: Span, stride: u32, bias: u8) -> Fp8Matrix {
    Fp8Matrix::new(x.address(), x.bytes(), stride, bias)
}
/// The exponent bias of FP8 queries and keys: every code counts 16 times what the TPCs meant by it,
/// which leaves large queries room in the unit of the softmax (`Kv8Layer::new_rows`).
const KEY_BIAS: u8 = 3;
/// That of FP8 probabilities and values, which count as they are written.
const VALUE_BIAS: u8 = 7;

impl Attend {
    /// The K/V heads whose rows share a product in a step or tile of `t` tokens: as many as give it
    /// 512 or 1,024 channels and at most [`SHARED_ROWS`] rows, or one, as in every prompt tile.
    // TODO(rusty-bends-overhaul): the products of a page hold every K/V head once.
    pub(crate) fn joint(self, t: u32) -> u64 {
        let Heads { kv, queries, width } = self.heads;
        let fits = |j: u64| kv.is_multiple_of(j) && matches!(j * width, 512 | 1024) && j * queries * u64::from(t) <= SHARED_ROWS;
        [8, 4, 2].into_iter().find(|&j| t < 64 && fits(j)).unwrap_or(1)
    }
    /// The products of a page of a step of `t` tokens.
    pub(crate) fn products(self, t: u32) -> u64 {
        self.heads.kv / self.joint(t)
    }
    /// The nodes [`Self::reply`] makes of a layer.
    pub(crate) fn reply_steps(self, t: u32, pages: u64) -> usize {
        (3 * self.products(t) * pages + 1) as usize
    }
    /// The query rows of every head of `t` tokens.
    pub(crate) const fn rows(self, t: u32) -> u64 {
        self.heads.kv * self.heads.queries * t as u64
    }
    /// What the sum of a K/V head's `queries` query rows is multiplied by to be their mean in the unit
    /// the front end of BF16 values leaves them in.
    pub(crate) fn query_unit(self, queries: u64) -> f32 {
        let unit = if self.numbers == Numbers::Values8 { 512.0 * std::f32::consts::LOG2_E } else { 1.0 };
        1.0 / (unit * queries as f32)
    }
    /// Bytes of a row of the K cache.
    pub(crate) const fn key_row(self) -> u64 {
        self.heads.row() * self.numbers.key().bytes()
    }
    /// Bytes of a row of the V cache.
    pub(crate) const fn value_row(self) -> u64 {
        self.heads.row() * self.numbers.value().bytes()
    }
    /// Bytes of the queries of a step of `t` tokens, of a page's part of its answer and of the
    /// statistics of a page.
    pub(crate) fn page_bytes(self, t: u32) -> [u64; 3] {
        let (rows, wide) = (self.rows(t), self.joint(t) * self.heads.width);
        [rows * wide * self.numbers.query().bytes(), rows * wide * 4, rows * 2 * 64 * 4]
    }
    /// Bytes of the scores and of the probabilities of one product of a step of `t` tokens over
    /// `keys` keys of a page.
    pub(crate) fn unit_bytes(self, t: u32, keys: u32) -> [u64; 2] {
        let cells = self.joint(t) * self.heads.queries * u64::from(t) * u64::from(keys);
        [cells * self.numbers.score().bytes(), cells * self.numbers.prob().bytes()]
    }

    /// Whether a product of `m` rows runs as one loop over blocks of rows.
    fn looped(self, m: u32) -> bool {
        !self.single && m >= 1024 && m.is_multiple_of(512)
    }
    /// The columns of the K/V heads from `head` on in the first `keys` rows of a page.
    // TODO(rusty-bends-overhaul): a product reads the columns of its own heads in the rows of its
    // own page, and nothing past them.
    fn columns(self, page: Span, keys: u32, head: u64, kind: Element) -> Result<Span> {
        let skip = head * self.heads.width * kind.bytes();
        let all = u64::from(keys) * self.heads.row() * kind.bytes();
        Ok(page.subspan(skip, all.checked_sub(skip).ok_or("a head past the rows of a cache")?)?)
    }

    /// The scores `out` of the `m` query rows `q` of `j` K/V heads from `head` on, by the first `keys` rows
    /// of the page `page` of the K cache.
    pub(crate) fn score(self, [head, j]: [u64; 2], m: u32, q: Span, page: Span, keys: u32, out: Span) -> Result<Operation> {
        let (k, row) = (u32::try_from(j * self.heads.width)?, u32::try_from(self.heads.row())?);
        let b = self.columns(page, keys, head, self.numbers.key())?;
        if self.numbers == Numbers::Bf16 {
            let c = Fp32Matrix::new(out.address(), out.bytes(), keys);
            let g = Fp32Gemm::new(m, k, keys, BLayout::Nk, bf(q, k), bf(b, row), c)?;
            let g = match j {
                1 if self.looped(m) => g.with_row_loop(),
                1 if m < BLOCK_ROWS => Some(g),
                1 => g.with_row_block(512),
                _ => g.with_diagonal_halves(),
            };
            return self.one(Operation::Fp32(g.ok_or("rows of a score product")?));
        }
        let c = bf(out, keys);
        let g = match self.numbers {
            Numbers::Fp8 => Gemm::fp8_143(m, k, keys, BLayout::Nk, fp(q, k, KEY_BIAS), fp(b, row, KEY_BIAS), c)?,
            _ => Gemm::bf16_nk(m, k, keys, bf(q, k), bf(b, row), c)?,
        };
        let g = match j {
            1 if self.looped(m) => g.with_row_loop(),
            1 if m < BLOCK_ROWS => Some(g),
            1 => g.with_row_block(512),
            _ => g.with_diagonal_halves(),
        };
        self.one(Operation::Gemm(g.ok_or("rows of a score product")?))
    }

    /// The sums `out` of the values in the first `keys` rows of the page `page` of the V cache, for
    /// the probabilities `p` of `m` query rows of `j` K/V heads from `head` on.
    pub(crate) fn value(self, [head, j]: [u64; 2], m: u32, p: Span, page: Span, keys: u32, out: Span) -> Result<Operation> {
        let (n, row) = (u32::try_from(j * self.heads.width)?, u32::try_from(self.heads.row())?);
        let b = self.columns(page, keys, head, self.numbers.value())?;
        let c = Fp32Matrix::new(out.address(), out.bytes(), n);
        let fp8 = self.numbers != Numbers::Bf16;
        let g = if fp8 {
            Fp32Gemm::fp8_143(m, keys, n, BLayout::Kn, fp(p, keys, VALUE_BIAS), fp(b, row, VALUE_BIAS), c)?
        } else {
            Fp32Gemm::new(m, keys, n, BLayout::Kn, bf(p, keys), bf(b, row), c)?
        };
        let g = match j {
            // (FP8 values stay in the engines' own buffers from one block of rows to the next)
            1 if self.looped(m) => g.with_split_loop(fp8),
            1 if m < BLOCK_ROWS => Some(g),
            1 => g.with_split_rows(),
            _ => g.with_diagonal_halves(),
        };
        self.one(Operation::Fp32(g.ok_or("rows of a value product")?))
    }

    /// Every query row of a tile of `t` tokens against one page: `q` and `out` hold the queries and the
    /// scores of the K/V heads one after the other. A product an owner takes as single tiles only
    /// goes in runs of 512 rows.
    // TODO(rusty-bends-overhaul): the products of a page cover every query row of each head once.
    pub(crate) fn scores(self, t: u32, q: Span, page: Span, keys: u32, out: Span) -> Result<Vec<Operation>> {
        self.tiles(t).map(|(h, n, i, m)| self.score([h, 1], m, part(q, n, i)?, page, keys, part(out, n, i)?)).collect()
    }
    /// The sums of one page of values for the probabilities `p` of the same rows, in the same runs.
    pub(crate) fn values(self, t: u32, p: Span, page: Span, keys: u32, out: Span) -> Result<Vec<Operation>> {
        self.tiles(t).map(|(h, n, i, m)| self.value([h, 1], m, part(p, n, i)?, page, keys, part(out, n, i)?)).collect()
    }
    /// The sums of one page of values for the probabilities `p` of all query rows of `t` tokens, by the
    /// products a step or tile of that many shares ([`Self::joint`]). `p` and `out` hold what they read
    /// and write one behind the other.
    // TODO(rusty-bends-overhaul): the products of a page cover every query row of each head once.
    pub(crate) fn sums(self, t: u32, p: Span, page: Span, keys: u32, out: Span) -> Result<Vec<Operation>> {
        let (j, n) = (self.joint(t), self.products(t));
        if j == 1 {
            return self.values(t, p, page, keys, out);
        }
        let m = u32::try_from(self.rows(t) / n)?;
        (0..n).map(|i| self.value([i * j, j], m, part(p, n, i)?, page, keys, part(out, n, i)?)).collect()
    }
    /// The products of every head by itself: its K/V head, how many there are, the place among them, and the rows.
    fn tiles(self, t: u32) -> impl Iterator<Item = (u64, u64, u64, u32)> {
        let rows = self.heads.queries as u32 * t;
        let runs = if self.single { u64::from(rows.div_ceil(512)) } else { 1 };
        let n = self.heads.kv * runs;
        (0..n).map(move |i| (i / runs, n, i, rows / runs as u32))
    }

    /// A product an owner that wants single tiles can take.
    fn one(self, op: Operation) -> Result<Operation> {
        let tiles = match &op {
            Operation::Gemm(g) => g.tile_count(),
            Operation::Fp32(g) => g.tile_count(),
            _ => 1,
        };
        if self.single && tiles != 1 {
            return Err(format!("an attention product of {tiles} row tiles").into());
        }
        Ok(op)
    }

    /// The probabilities and statistics of the scores of `pages` pages from position `first` on: `slots`
    /// runs of `rows` query rows, each run query heads of a step or tile of `t` tokens, whose first
    /// one has the position in `cursor`.
    pub(crate) fn softmax(self, t: u32, pages: u32, first: u64, [keys, rows, slots]: [u32; 3], cursor: Span, [scores, probs, stats]: [Span; 3]) -> Result<Launch> {
        let first = u32::try_from(first)?;
        let (guid, params) = match self.numbers {
            Numbers::Bf16 => ("gaudium_attn_softmax_chunk", vec![t, pages, 0, 0, 1, first]),
            _ => ("gaudium_attn_softmax16", vec![t, pages, 0, first, 1]),
        };
        let cells = vec![keys, rows, slots];
        Ok(Launch {
            guid,
            params,
            args: vec![
                (Operand::Input(self.numbers.score()), cells.clone(), scores),
                (Operand::Input(Element::I32), vec![1], cursor.subspan(0, 4)?),
                (Operand::Output(self.numbers.prob()), cells, probs),
                (Operand::Output(Element::F32), vec![64, 2, rows, slots], stats),
            ],
        })
    }

    /// The rows the context radar reads of a step of `t` tokens: of each K/V head the mean of its query rows
    /// in `rows`, which the front end left with `joint` heads side by side, laid out like a row of the K cache.
    pub(crate) fn watch(self, t: u32, joint: u64, rows: Span, out: Span) -> Result<Launch> {
        let (q, Heads { queries, width, .. }) = (self.numbers.query(), self.heads);
        Ok(Launch {
            guid: "gaudium_attn_watch",
            params: vec![(joint * queries).try_into()?, self.query_unit(queries).to_bits(), u32::from(q == Element::Fp8_143)],
            args: vec![
                (Operand::Input(q), vec![(joint * width).try_into()?, self.rows(t).try_into()?], rows),
                (Operand::Output(q), vec![self.heads.row().try_into()?, t], out),
            ],
        })
    }

    /// The answer of a step of `t` tokens from the parts and statistics of `pages` pages.
    fn fold(self, t: u32, pages: u64, l: &Layer) -> Result<Launch> {
        let Heads { kv, queries, width } = self.heads;
        let j = self.joint(t);
        let [wide, half, products, rows, slots, kv, width] =
            [j * width, j / 2, pages * kv / j, queries * u64::from(t), pages * kv, kv, width].map(|n| n as u32);
        // a product of several heads stored only the two blocks on its diagonal
        let blocks = if j > 1 { vec![wide / 2, rows, half, HALVES, products] } else { vec![wide, rows, 1, 1, products] };
        Ok(Launch {
            guid: "gaudium_attn_combinej",
            params: vec![pages.try_into()?],
            args: vec![
                (Operand::Input(Element::F32), blocks, l.partial),
                (Operand::Input(Element::F32), vec![64, 2, rows, slots], l.stats),
                (Operand::Output(Element::F32), vec![width, rows, kv], l.answer),
            ],
        })
    }

    /// The attention of a reply step of `t` tokens over the first `reach` keys: some pages, or a
    /// multiple of 512 keys of the first one. A unit is one product of one page: its scores, its
    /// probabilities and its part of the answer. The nodes join a program that has `at` before
    /// them, and `edges` gets what the SDK does not infer.
    // TODO(rusty-bends-overhaul): every page and head has one unit, and no place of `slots` is
    // written before the last unit that used it is done with it.
    pub(crate) fn reply(self, t: u32, reach: u32, l: &Layer, slots: &mut Slots, at: usize, edges: &mut Vec<(usize, usize)>) -> Result<Vec<Step>> {
        let (page, all) = (PAGE as u32, u64::from(reach));
        if reach == 0 || !(reach.is_multiple_of(page) || reach < page && reach.is_multiple_of(512)) || t >= 64 {
            return Err(format!("a step of {t} rows over {reach} keys").into());
        }
        let (pages, keys) = (all.div_ceil(PAGE), reach.min(page));
        let (j, n) = (self.joint(t), self.products(t));
        let m = u32::try_from(j * self.heads.queries * u64::from(t))?;
        let units = pages * n;
        let [query, partial, stats] = self.page_bytes(t);
        let bytes = self.unit_bytes(t, keys);
        let turns = slots.len();
        // (a unit's place is free only after its value product, which follows the next unit's softmax)
        if turns < units.min(LAG + 1) as usize || [l.query.bytes(), l.partial.bytes(), l.stats.bytes()] != [query, partial * pages, stats * pages] {
            return Err("areas of an attention of another size".into());
        }
        let first = slots.next;
        let place = |slots: &Slots, i: u64, k: usize| -> Result<Span> { Ok(slots.span((first + i as usize) % turns, k).subspan(0, bytes[k])?) };
        let [key_page, value_page] = [self.key_row(), self.value_row()].map(|row| PAGE * row);
        let rows_of = |cache: Span, one: u64, i: u64| -> Result<Span> { Ok(cache.subspan(i / n * one, u64::from(keys) * (one / PAGE))?) };
        let mut out = vec![];
        // the value products, in order
        let mut sums: Vec<usize> = vec![];
        let mut sum = |i: u64, out: &mut Vec<Step>, slots: &mut Slots, edges: &mut Vec<(usize, usize)>| -> Result<()> {
            let here = at + out.len();
            let turn = (first + i as usize) % turns;
            let op = self.value([i % n * j, j], m, place(slots, i, 1)?, rows_of(l.values, value_page, i)?, keys, part(l.partial, units, i)?)?;
            out.push(Step::Product(op));
            slots.read(turn, 1, here);
            // Without places to wait for, the fold's products follow each other at a distance.
            if units as usize > FOLD_WAITS && turns >= units as usize && sums.len() >= CHAIN {
                edges.push((sums[sums.len() - CHAIN], here));
            }
            sums.push(here);
            Ok(())
        };
        for i in 0..units {
            let turn = (first + i as usize) % turns;
            let [scores, probs] = [place(slots, i, 0)?, place(slots, i, 1)?];
            let score_node = at + out.len();
            slots.write(turn, 0, score_node, edges);
            out.push(Step::Product(self.score([i % n * j, j], m, part(l.query, n, i % n)?, rows_of(l.keys, key_page, i)?, keys, scores)?));
            let soft_node = at + out.len();
            slots.read(turn, 0, soft_node);
            slots.write(turn, 1, soft_node, edges);
            let views = [scores, probs, part(l.stats, units, i)?];
            out.push(Step::Launch(self.softmax(t, 1, i / n * PAGE, [keys, m, 1], l.cursor, views)?));
            if i >= LAG {
                sum(i - LAG, &mut out, slots, edges)?;
            }
        }
        for i in units.saturating_sub(LAG)..units {
            sum(i, &mut out, slots, edges)?;
        }
        slots.next = (first + units as usize) % turns;
        out.push(Step::Launch(self.fold(t, pages, l)?));
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    const MODELS: [Heads; 3] = [Heads { kv: 8, queries: 4, width: 128 }, Heads { kv: 4, queries: 6, width: 256 }, Heads { kv: 2, queries: 8, width: 256 }];
    const NUMBERS: [Numbers; 3] = [Numbers::Bf16, Numbers::Values8, Numbers::Fp8];

    #[test]
    fn a_step_shares_its_products_up_to_256_rows() {
        let joint = |h: usize| [1, 8, 16, 64, 512].map(|t| Attend { heads: MODELS[h], numbers: Numbers::Bf16, single: false }.joint(t));
        assert_eq!([joint(0), joint(1), joint(2)], [[8, 8, 4, 1, 1], [4, 4, 2, 1, 1], [2, 2, 2, 1, 1]]);
    }

    struct Room {
        layers: Vec<Layer>,
        slots: Slots,
    }

    /// The areas of `layers` layers over `reach` keys of caches of `rows` rows, with `turns` slots.
    fn room(a: Attend, t: u32, reach: u32, rows: u64, [layers, turns]: [u64; 2]) -> Result<Room> {
        let hbm = Arena::hbm(0x1001_6000_8000_0000, 8 << 30)?.backing();
        let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?.backing();
        let mut end = 0;
        let mut take = |n: u64| -> Result<Span> {
            end += n.next_multiple_of(128);
            Ok(hbm.subspan(end - n.next_multiple_of(128), n)?)
        };
        let pages = u64::from(reach).div_ceil(PAGE);
        let [query, partial, stats] = a.page_bytes(t);
        let cursor = take(128)?;
        let mut layer = || -> Result<Layer> {
            Ok(Layer {
                cursor,
                keys: take(rows * a.key_row())?,
                values: take(rows * a.value_row())?,
                query: take(query)?,
                partial: take(partial * pages)?,
                stats: take(stats * pages)?,
                answer: take(a.rows(t) * a.heads.width * 4)?,
            })
        };
        let layers = (0..layers).map(|_| layer()).collect::<Result<Vec<_>>>()?;
        let one = a.unit_bytes(t, PAGE as u32);
        // (more slots than SRAM holds stand for areas of their own in card memory)
        let own = turns * one.iter().sum::<u64>();
        let area = if turns > 2 { take(own)? } else { sram.subspan(0, own)? };
        Ok(Room { layers, slots: Slots::cut(area, one, turns)? })
    }

    /// What a node reads and writes.
    fn views(s: &Step) -> (Vec<(u64, u64)>, Vec<(u64, u64)>) {
        let own = |s: [(u64, u64); 3]| (vec![s[0], s[1]], vec![s[2]]);
        match s {
            Step::Product(Operation::Gemm(g)) => own(g.matrix_spans()),
            Step::Product(Operation::Fp32(g)) => own(g.matrix_spans()),
            Step::Product(_) => panic!("another product"),
            Step::Launch(l) => {
                let of = |w: bool| l.args.iter().filter(|a| matches!(a.0, Operand::Output(_)) == w).map(|a| (a.2.address(), a.2.bytes())).collect();
                (of(false), of(true))
            }
        }
    }

    /// Every node follows, by the edges given and by its own reads, whatever wrote or read the bytes
    /// it writes over; each page and head is scored, weighed and summed once, and the fold reads
    /// all of it.
    fn check(a: Attend, t: u32, reach: u32, mut x: Room) -> Result<usize> {
        let (mut nodes, mut edges) = (vec![], vec![]);
        for layer in &x.layers {
            let at = nodes.len();
            nodes.extend(a.reply(t, reach, layer, &mut x.slots, at, &mut edges)?);
        }
        let meet = |x: (u64, u64), y: (u64, u64)| x.0 < y.0 + y.1 && y.0 < x.0 + x.1;
        let all: Vec<_> = nodes.iter().map(views).collect();
        let mut before: Vec<std::collections::BTreeSet<usize>> = vec![];
        for (i, (reads, writes)) in all.iter().enumerate() {
            let mut own: std::collections::BTreeSet<usize> = edges.iter().filter(|e| e.1 == i).map(|e| e.0).collect();
            assert!(own.iter().all(|&p| p < i), "an edge backwards to {i}");
            // the newest writer of what it reads, or the products of a fold's area
            for r in reads {
                let writers = (0..i).rev().filter(|&p| all[p].1.iter().any(|w| meet(*w, *r)));
                own.extend(writers.take(if matches!(nodes[i], Step::Launch(ref l) if l.args.len() == 3) { i } else { 1 }));
            }
            let up: Vec<_> = own.iter().flat_map(|&p| before[p].iter().copied()).collect();
            own.extend(up);
            for p in 0..i {
                let shared = all[p].0.iter().chain(&all[p].1).any(|v| writes.iter().any(|w| meet(*w, *v)));
                assert!(!shared || own.contains(&p), "{a:?} T{t} over {reach}: node {i} writes over {p}");
            }
            before.push(own);
        }
        // a layer's units, by the parts of the answer
        let layer = &all[..nodes.len() / x.layers.len()];
        let partial = x.layers[0].partial;
        let (n, pages) = (a.products(t) as usize, u64::from(reach).div_ceil(PAGE) as usize);
        assert_eq!(layer.len(), a.reply_steps(t, pages as u64));
        let mut parts: Vec<_> = layer.iter().filter(|v| v.1.len() == 1).map(|v| v.1[0]).filter(|w| meet(*w, (partial.address(), partial.bytes()))).collect();
        parts.sort_unstable();
        assert_eq!(parts.len(), n * pages);
        assert_eq!(parts.iter().map(|p| p.1).sum::<u64>(), partial.bytes());
        assert!(parts.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0));
        Ok(edges.len())
    }

    #[test]
    fn a_reply_step_covers_every_page_and_head_once() -> Result<()> {
        for heads in MODELS {
            for (numbers, t) in NUMBERS.into_iter().flat_map(|n| [1, 8, 16].map(|t| (n, t))) {
                let a = Attend { heads, numbers, single: false };
                for reach in [512, 1024, 2048, 3072, 4096, 8192, 5 * 4096] {
                    let units = a.products(t) * u64::from(reach).div_ceil(PAGE);
                    let slots = check(a, t, reach, room(a, t, reach, 32_768, [2, 2])?)?;
                    // (a reused slot waits on the two readers of its turn: softmax, then the value product)
                    assert_eq!(slots, 2 * (2 * units as usize - 2), "{a:?} T{t} over {reach}");
                }
                // an owner that rewrites nothing, and takes single tiles: a place for each unit
                let a = Attend { single: true, ..a };
                let units = a.products(t) * 5;
                assert_eq!(check(a, t, 5 * 4096, room(a, t, 5 * 4096, 32_768, [1, units.max(3)])?)?, 0);
            }
        }
        // past what a fold waits for, its products follow each other
        let a = Attend { heads: MODELS[2], numbers: Numbers::Bf16, single: true };
        assert_eq!(check(a, 1, 64 * 4096, room(a, 1, 64 * 4096, 262_144, [1, 64])?)?, 48);
        Ok(())
    }

    #[test]
    fn a_step_refuses_other_reaches_and_areas() -> Result<()> {
        let a = Attend { heads: MODELS[0], numbers: Numbers::Bf16, single: false };
        let fails = |t: u32, reach: u32, x: Room| {
            let mut slots = x.slots;
            a.reply(t, reach, &x.layers[0], &mut slots, 0, &mut vec![]).is_err()
        };
        assert!(!fails(1, 8192, room(a, 1, 8192, 16_384, [1, 2])?));
        for reach in [0, 100, 4608, 6144] {
            assert!(fails(1, reach, room(a, 1, 8192, 16_384, [1, 2])?), "{reach}");
        }
        assert!(fails(8, 8192, room(a, 1, 8192, 16_384, [1, 2])?) && fails(1, 8192, room(a, 1, 4096, 16_384, [1, 2])?));
        assert!(fails(1, 8192, room(a, 1, 8192, 4096, [1, 2])?), "pages past the caches");
        assert!(fails(1, 8192, room(a, 1, 8192, 16_384, [1, 1])?), "one slot");
        assert!(fails(64, 8192, room(a, 16, 8192, 16_384, [1, 2])?), "a prompt tile");
        Ok(())
    }

    #[test]
    fn places_write_waits_for_writer_and_all_readers() -> Result<()> {
        let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?.backing();
        let mut p = Places::cut(sram, [4096, 2048, 512], 2)?;
        assert_eq!(p.len(), 2);
        assert_eq!(p.reuse().count(), 6);
        let mut edges = Vec::new();
        // Writer 0 writes part 0, readers 1 and 2 read it, then writer 3 overwrites it.
        // Readers transitively cover writer 0 via SDK RAW inference, so no redundant (0, 3) edge is emitted.
        p.write(0, 0, 0, &mut edges);
        assert!(edges.is_empty());
        p.read(0, 0, 1);
        p.read(0, 0, 2);
        p.write(0, 0, 3, &mut edges);
        assert_eq!(edges, [(1, 3), (2, 3)]);
        // A write-after-write with no reader still waits for the prior writer.
        edges.clear();
        p.write(0, 0, 4, &mut edges);
        assert_eq!(edges, [(3, 4)]);
        // A node registered as writer then reader emits a single edge (no duplicate) on next write.
        edges.clear();
        p.read(0, 0, 4);
        p.write(0, 0, 5, &mut edges);
        assert_eq!(edges, [(4, 5)]);
        // A node that reads then writes the same part in place emits no self-edge and waits for prior writer.
        edges.clear();
        p.read(0, 0, 6);
        p.write(0, 0, 6, &mut edges);
        assert_eq!(edges, [(5, 6)]);
        // Duplicate read registrations emit one edge; a second reader with an in-place writer waits for the other reader only.
        edges.clear();
        p.read(0, 0, 7);
        p.read(0, 0, 7);
        p.read(0, 0, 8);
        p.write(0, 0, 8, &mut edges);
        assert_eq!(edges, [(7, 8)]);
        // Multi-part node: node 10 writes two parts, node 11 reads both, node 12 overwrites both -> one (11, 12) edge.
        edges.clear();
        p.write(1, 0, 10, &mut edges);
        p.write(1, 1, 10, &mut edges);
        p.read(1, 0, 11);
        p.read(1, 1, 11);
        p.write(1, 0, 12, &mut edges);
        p.write(1, 1, 12, &mut edges);
        assert_eq!(edges, [(11, 12)]);
        // Other places and parts remain independent.
        edges.clear();
        p.write(1, 2, 13, &mut edges);
        p.write(0, 1, 14, &mut edges);
        assert!(edges.is_empty());
        // restart clears all prior users for the next program.
        p.restart();
        p.write(0, 0, 15, &mut edges);
        assert!(edges.is_empty());
        Ok(())
    }

    #[test]
    fn places_fit_and_cut_enforce_alignment_budget_and_disjointness() -> Result<()> {
        // Inkling / Qwen4 in-place: 8 MiB scores + 4 MiB probs = 12 MiB per place.
        let parts2 = [8u64 << 20, 4 << 20];
        assert_eq!(Places::bytes(parts2, 2), Some(24 << 20));
        assert_eq!(Places::fit(41 << 20, parts2, 3, 2), Some(3));
        assert_eq!(Places::fit(25 << 20, parts2, 3, 2), Some(2));
        // Subtracting co-resident bytes below `least` refuses at plan time.
        assert_eq!(Places::fit((41u64 << 20) - (20 << 20), parts2, 3, 2), None);
        // Invalid counts, empty parts, zero parts, or overflow refuse cleanly.
        assert_eq!(Places::fit(48 << 20, parts2, 2, 0), None);
        assert_eq!(Places::fit(48 << 20, parts2, 1, 2), None);
        assert_eq!(Places::<0>::fit(48 << 20, [], 1, 1), None);
        assert_eq!(Places::fit(48 << 20, [0, 128], 1, 1), None);
        assert_eq!(Places::fit(u64::MAX, [u64::MAX, 128], 1, 1), None);
        assert_eq!(Places::bytes([u64::MAX - 10, 128], 1), None);

        // Unaligned part sizes are rounded up to CACHE_LINE boundaries and stay pairwise disjoint.
        let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?.backing();
        let parts7 = [17u64, 128, 129, 256, 300, 1024, 18_432];
        let want_bytes = Places::bytes(parts7, 2).unwrap();
        let p = Places::cut(sram.subspan(0, want_bytes)?, parts7, 2)?;
        let spans: Vec<Span> = p.reuse().collect();
        assert_eq!(spans.len(), 14);
        for (idx, &s) in spans.iter().enumerate() {
            assert!(s.address().is_multiple_of(CACHE_LINE));
            assert_eq!(s.bytes(), parts7[idx % 7]);
            for &other in &spans[..idx] {
                assert!(!s.overlaps(other));
            }
        }
        // Too-small or unaligned area fails at plan time; n = 0 produces empty places.
        assert!(Places::cut(sram.subspan(0, want_bytes - 1)?, parts7, 2).is_err());
        assert!(Places::cut(sram.subspan(64, want_bytes)?, parts7, 2).is_err());
        assert_eq!(Places::cut(sram, parts7, 0)?.len(), 0);
        Ok(())
    }
}

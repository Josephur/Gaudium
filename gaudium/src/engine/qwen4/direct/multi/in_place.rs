//! Prompt attention on the K/V cache where it lies.
//!
//! The gathered path copies the 2,176 keys and values each query row picked (`qsa_gather`) and
//! multiplies every row with its own copy. A prompt step near the start of the context reads the
//! cache itself: for each chunk of 4,096 positions, all rows' scores in one product a head, the
//! softmax over the positions a row picked (the mask `qsa_select` writes beside the block list the
//! gather reads), and one value product a head. The chunks of a row are then weighted together.
//! The same K/V rows count either way. The two paths add them up in another order, so their last
//! bits differ.
//!
//! A program holds a fixed number of chunks and serves the steps that end inside them. Chunks no
//! row of a step reaches add exact zeros, so a longer program gives the same bits, only later.
use super::*;
use super::super::planner::{BUDGET, RATIO};
use crate::engine::qwen4::KV_CHUNK;
use g2cf_exec::{
    packets::PacketError,
    tpc::{
        Element::{Bf16, F32, I32},
        IndexSpace, KernelSpec, Operand,
        Operand::{Input, Output},
    },
};
use crate::engine::direct_dense::f32_tiles;
use g2cf_mme_desc::BLayout;

pub(super) const SOFTMAX: &str = "attn_softmax_chunkxqp_gaudi2.o";
const FOLD: &str = "attn_combine_dyn_gaudi2.o";
const SOFTMAX_TEXT: [u8; 48] = abi::pin("6830f0797ebdaf39878c952be19ec7443153a36cc1faa370d23c09ab86b66afa10c8e086577ad9433e8d78a5e896d006");
const FOLD_TEXT: [u8; 48] = abi::pin("151df96cb71c60a7a37be1149c706cf3f3e1c3085c0e7d147c3fd9fc9983e5dc1d224dd77d8f15a3eb3abd247467a1e7");
/// Rows of one score or value product, one tile of the matrix engine ([`f32_tiles`]).
const PRODUCT_ROWS: u64 = 512;
/// Results one launch may wait for. The fold reads the sums of every chunk, but each value product
/// follows the one of the same rows in the chunk before it ([`follows`]), so it waits for the last
/// chunk's alone.
const FAN_IN: u64 = 64;
/// Chunks whose scores are computed before the softmax of the first of them.
const AHEAD: u64 = 2;
/// K/V rows the gather copies for a query row: the budget and the row's own open blocks.
const GATHERED: u64 = BUDGET as u64 + 128;
/// What the two ways to read the cache cost the card, in femtoseconds: a byte of keys and values
/// copied by the gather, with the products and the softmax behind it, and a score of a query row
/// and a cache position in place, with the same behind it. Both belong to the kernels, not to a
/// model or a load, and were measured once on 512-row steps next to the break-even (5.27 ms a layer
/// for the gather, 0.63 ms a chunk in place). A load that measured them itself could answer the same
/// prompt with other last bits after a restart.
const GATHER_COST: u64 = 2_310;
const SCORE_COST: u64 = 18_900;

/// Positions the prompt tiles read in place: unset = as many as cost less than the gather, 0 =
/// none, or a number of whole chunks.
pub(crate) const ENV: &str = "GAUDIUM_Q4_DIRECT_IN_PLACE";

/// Whether `file` is a kernel only this path launches.
pub(super) fn is_kernel(file: &str) -> bool {
    matches!(file, SOFTMAX | FOLD)
}

/// The query rows, K/V heads and head width of a step's attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Heads {
    /// Query rows of one K/V head: every query head it serves, `t` rows each.
    rows: u64,
    kv: u64,
    width: u64,
}

impl Heads {
    /// Bytes of one chunk's scores, probabilities, partial sums and statistics.
    // TODO(rusty-bends-overhaul): every part is a whole number of cache lines.
    const fn parts(self) -> [u64; 4] {
        let rows = self.rows * self.kv;
        [rows * KV_CHUNK * 4, rows * KV_CHUNK * 2, rows * self.width * 4, rows * 2 * 64 * 4]
    }
    const fn chunk_bytes(self) -> u64 {
        let [scores, probs, sums, stats] = self.parts();
        scores + probs + sums + stats
    }
    /// Value products of a chunk, a head's rows in blocks of at most [`PRODUCT_ROWS`].
    const fn products(self) -> u64 {
        self.kv * self.rows.div_ceil(PRODUCT_ROWS)
    }
    /// Chunks a step of `t` rows reads in place for less than the gather takes, which costs the
    /// same at every depth.
    // TODO(rusty-bends-overhaul): the result depends on the geometry only, so every load of one
    // configuration switches at the same position.
    const fn worth(self, t: u64) -> u64 {
        let copied = t * self.kv * 2 * GATHERED * self.width * 2;
        copied * GATHER_COST / (self.rows * self.kv * KV_CHUNK * SCORE_COST)
    }
    /// The most chunks one program of this step holds in `space` bytes of workspace.
    // TODO(rusty-bends-overhaul): chunks(space) * chunk_bytes() <= space, and the fold waits for at
    // most FAN_IN results, its cursor being the host's.
    const fn chunks(self, space: u64) -> u64 {
        if self.products() < FAN_IN { space / self.chunk_bytes() } else { 0 }
    }
}

/// The operation that the value product `label` runs after: that of the same rows in the chunk before.
// TODO(rusty-bends-overhaul): the products of the last chunk follow all others and every statistic.
pub(super) fn follows(label: &str) -> Option<String> {
    let (layer, rest) = label.split_once("_c")?;
    let (chunk, product) = rest.split_once("_pv")?;
    Some(format!("{layer}_c{}_pv{product}", chunk.parse::<u64>().ok()?.checked_sub(1)?))
}

/// `rows` rows of `heads` heads, a box to a core.
// TODO(rusty-bends-overhaul): the boxes cover every row of every head once, at most one a core,
// and an even `by` keeps the row pairs of the fold whole.
fn space(rows: u32, heads: u32, by: u32) -> IndexSpace {
    replay::split([rows, heads], [rows.div_ceil(replay::CORES).next_multiple_of(by), heads])
}

fn program(file: &'static str, text_sha384: [u8; 48], operands: &'static [Operand], words: usize, validate: Check, space: IndexSpace) -> Program {
    let spec = KernelSpec { text_sha384, operands, scalar_words: words, validate };
    Program { file, spec, scalars: &[], space }
}
type Check = fn(&[Tensor], &[u32], &IndexSpace) -> std::result::Result<(), PacketError>;

fn dims<const N: usize>(t: &Tensor) -> [u32; N] {
    std::array::from_fn(|i| t.size[i])
}

/// The masked softmax of one chunk: scores, cursor, mask, probabilities, statistics. Words: rows of
/// the step, chunks (1), positions, cursor offset (0), causal rows (0), the chunk's first position
/// and the most positions a row may see and still read no mask.
// TODO(rusty-bends-overhaul): a chunk starts on a multiple of its length inside the masks, and the
// rows of a head are whole query heads of the step.
fn softmax_fits(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([scores, _, mask, _, _], &[t, 1, n, 0, 0, first, dense]) = (a, s) else { return Err(PacketError::Job) };
    let ([keys, rows, heads], [lanes, groups, steps]) = (dims::<3>(scores), dims::<3>(mask));
    let whole = n as u64 == KV_CHUNK && keys == n && t > 0 && rows.is_multiple_of(t) && first.is_multiple_of(n) && dense > 0;
    if !whole || lanes != 64 || steps != t || first / 2048 + n / 2048 > groups || *g != space(rows, heads, 1) {
        return Err(PacketError::Job);
    }
    abi::check_views(a, SOFTMAX_OPS, &[&[n, rows, heads], &[1], &[64, groups, t], &[n, rows, heads], &[64, 2, rows, heads]])
}
const SOFTMAX_OPS: &[Operand] = &[Input(F32), Input(I32), Input(I32), Output(Bf16), Output(F32)];

/// The weighted sum of the chunks up to the step's last row: partial sums, statistics, cursor, sums.
/// Words: rows of the step and the shift of a position to its chunk.
// TODO(rusty-bends-overhaul): the sums and the statistics hold the same whole number of chunks.
fn fold_fits(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([parts, _, _, out], &[t, shift]) = (a, s) else { return Err(PacketError::Job) };
    let ([width, rows, slots], [_, _, heads]) = (dims::<3>(parts), dims::<3>(out));
    let whole = 1u64.checked_shl(shift) == Some(KV_CHUNK) && heads > 0 && slots.is_multiple_of(heads) && t > 0 && rows.is_multiple_of(t);
    if !whole || width != 256 || *g != space(rows, heads, 2) {
        return Err(PacketError::Job);
    }
    abi::check_views(a, FOLD_OPS, &[&[width, rows, slots], &[64, 2, rows, slots], &[1], &[width, rows, heads]])
}
const FOLD_OPS: &[Operand] = &[Input(F32), Input(F32), Input(I32), Output(F32)];

/// The attention of one layer over the first chunks of its cache.
pub(super) struct Attention {
    heads: Heads,
    /// Rows of the step.
    t: u32,
    chunks: u64,
    dense: u32,
    queries: Span,
    keys: Span,
    values: Span,
    mask: Tensor,
    cursor: Tensor,
    out: Tensor,
    /// The workspace of the gathered path, which this one leaves unused: scores and probabilities
    /// of every chunk, then all partial sums, then all statistics.
    space: Span,
}

/// A node of the gathered path, by what its place in the step means here.
pub(super) enum At {
    /// The copies: the masks are ready.
    Gather,
    /// One of its two products.
    Product,
    Other,
}

/// The layer of `n` if it is a node of the gathered path.
pub(super) fn node<'n>(n: &NodeIoView<'n>) -> Option<(&'n str, At)> {
    [("_qsa_gather", At::Gather), ("_qk", At::Product), ("_qsa_soft", At::Other), ("_pv", At::Product), ("_qsa_out", At::Other)]
        .into_iter()
        .find_map(|(end, at)| Some((n.name.strip_suffix(end)?, at)))
}

type Labelled = (String, Work);

/// The positions a load reads in place ([`ENV`]).
pub(super) fn asked() -> Result<Option<u64>> {
    match std::env::var(ENV) {
        Ok(v) => Ok(Some(v.trim().parse().map_err(|_| format!("{ENV} expects a number of positions, got {v:?}"))?)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(e) => Err(format!("{ENV}: {e}").into()),
    }
}

/// The largest power of two up to `chunks`. The shorter forms of a wide tile are halves
/// ([`reaches`]), so from there every step runs at most twice the chunks it needs. The chunks left
/// out are those next to the break-even, which save least and take the most command pages.
// TODO(rusty-bends-overhaul): at most `chunks`, more than half of it, and 0 only for 0.
const fn whole_rungs(chunks: u64) -> u64 {
    match chunks.checked_ilog2() {
        Some(n) => 1 << n,
        None => 0,
    }
}

/// How many positions the prompt tiles of a load read in place (0: none): `asked`, or the point
/// where the gather gets cheaper. All widths switch at one position, so a row is read the same way
/// in whatever tile it comes. Without a tile above 64 rows the gathers are small, and none does.
// TODO(rusty-bends-overhaul): a multiple of KV_CHUNK that every width's workspace holds.
pub(super) fn positions<'p>(plans: impl Iterator<Item = &'p RowsPlan> + Clone, asked: Option<u64>) -> Result<u64> {
    if !plans.clone().any(|p| p.prompt_only) || asked == Some(0) {
        return Ok(0);
    }
    let (mut room, mut worth) = (u64::MAX, u64::MAX);
    for p in plans {
        let ([model, scratch, id_lines, _], _) = step_spans(p, ROUTE_ARENA, false)?;
        let bound = Bound { p, b: p.bind(model, scratch)?, odd: false, id_lines, prefill_commit: false };
        let (heads, space) = bound.in_place_room()?;
        room = room.min(heads.chunks(space)).min(p.max_ctx / KV_CHUNK);
        worth = worth.min(heads.worth(p.rows));
    }
    match asked {
        Some(n) if !n.is_multiple_of(KV_CHUNK) || n / KV_CHUNK > room => {
            Err(format!("{ENV}={n}: whole chunks of {KV_CHUNK} positions up to {} fit this load", room * KV_CHUNK).into())
        }
        Some(n) => Ok(n),
        None => Ok(whole_rungs(room.min(worth)) * KV_CHUNK),
    }
}

/// Adds the kernels of every attention form of a load that reads `positions` in place to those of
/// the step of `p`.
pub(super) fn add_kernels(lib: &mut Library, p: &RowsPlan, positions: u64, dir: &Path) -> Result<()> {
    let ([model, scratch, id_lines, storage], _) = step_spans(p, ROUTE_ARENA, false)?;
    let bound = Bound { p, b: p.bind(model, scratch)?, odd: false, id_lines, prefill_commit: false };
    for reach in reaches(p, positions) {
        let step = bound.lower_reach(storage, reach)?;
        for core in step.split(p)?.iter().filter(|part| part.core) {
            lib.add(core.ops, dir)?;
        }
    }
    lib.authenticate(rows::Rows::new(p.rows.min(8).try_into()?)?)?;
    Ok(())
}

/// The attention forms of a wide tile that reads `positions` in place, the most useful first: the
/// one that reaches all of them, without which none is any use, the gather for the [`front`] of the
/// context, which keeps the positions behind them as fast as without, and shorter ones, which leave
/// out the chunks a step does not reach yet.
// TODO(rusty-bends-overhaul): the first form serves every step that ends inside `positions`.
pub(super) fn reaches(p: &RowsPlan, positions: u64) -> Vec<Reach> {
    let mut chunks = std::iter::successors(Some(positions / KV_CHUNK), |n| Some(n / 2))
        .take_while(|&n| n > 0)
        .map(|n| Reach { until: n * KV_CHUNK, in_place: true });
    let front = front(p.max_ctx).filter(|&until| until > positions);
    let longest = chunks.next();
    longest.into_iter().chain(front.map(|until| Reach { until, in_place: false })).chain(chunks).collect()
}

impl Bound<'_> {
    /// The attention of this step and the bytes of the workspace it has.
    fn in_place_room(&self) -> Result<(Heads, u64)> {
        let layer = self.p.graph.node_names().find_map(|n| n.strip_suffix("_qsa_out")).ok_or("a step without attention")?;
        Ok((self.in_place_heads(layer)?.0, self.gather_space(layer)?.bytes()))
    }

    fn in_place_heads(&self, layer: &str) -> Result<(Heads, Tensor)> {
        let node = format!("{layer}_qsa_out");
        let view = self.p.graph.node_io_view(&node).ok_or("no attention output")?;
        let out = self.tensor(&view.outputs[0], false)?;
        let [width, rows, kv] = dims::<3>(&out).map(u64::from);
        Ok((Heads { rows, kv, width }, out))
    }

    /// The gathered keys and values of a layer, one after the other.
    fn gather_space(&self, layer: &str) -> Result<Span> {
        Ok(self.b.joined(&format!("{layer}_kg"), &format!("{layer}_vg"))?)
    }

    pub(super) fn in_place(&self, layer: &str, chunks: u64) -> Result<Attention> {
        let (heads, out) = self.in_place_heads(layer)?;
        let space = self.gather_space(layer)?;
        let at = |name: &str| self.t(&format!("{layer}_{name}"));
        let [queries, keys, values, mask] = [at("qb")?, at("kcache")?, at("vcache")?, at("qsel")?];
        let t = u32::try_from(self.p.rows)?;
        let bank = KV_CHUNK * heads.kv * heads.width * 2;
        let groups = self.p.max_ctx.div_ceil(2048);
        if chunks == 0
            || chunks > heads.chunks(space.bytes())
            || chunks * KV_CHUNK > self.p.max_ctx
            || queries.bytes() != heads.rows * heads.kv * heads.width * 2
            || [keys.bytes(), values.bytes()].iter().any(|&b| b != self.p.max_ctx / KV_CHUNK * bank)
            || [queries, keys, values, mask, out.buffer].iter().any(|s| s.overlaps(space))
        {
            return Err(format!("{chunks} chunks of {layer} do not fit the step").into());
        }
        Ok(Attention {
            heads,
            t,
            chunks,
            dense: u32::try_from(crate::core::qwen4::qsa_dense_limit(BUDGET, RATIO))?,
            queries,
            keys,
            values,
            mask: Tensor::dense(mask, &[64, u32::try_from(groups)?, t])?,
            cursor: Tensor::dense(self.t("cursor")?, &[1])?,
            out,
            space,
        })
    }
}

impl Attention {
    /// Scores, probabilities, partial sums and statistics of chunk `c`.
    // TODO(rusty-bends-overhaul): the parts of all chunks are disjoint and end inside the
    // workspace, and the partial sums and the statistics of consecutive chunks touch.
    fn parts(&self, c: u64) -> Result<[Span; 4]> {
        let [scores, probs, sums, stats] = self.heads.parts();
        let n = self.chunks;
        let wide = n * (scores + probs);
        Ok([
            self.space.subspan(c * (scores + probs), scores)?,
            self.space.subspan(c * (scores + probs) + scores, probs)?,
            self.space.subspan(wide + c * sums, sums)?,
            self.space.subspan(wide + n * sums + c * stats, stats)?,
        ])
    }

    /// One product of all rows a head, in tiles of [`PRODUCT_ROWS`]: `a` and `out` hold a plane a head
    /// of `k` and `n` elements a row, `b` one of the chunk's keys or values.
    fn products(&self, k: u64, n: u64, layout: BLayout, [a, b, out]: [Span; 3]) -> Result<Vec<Work>> {
        let mut works = vec![];
        for g in 0..self.heads.kv {
            let head = |s: Span| s.subspan(g * (s.bytes() / self.heads.kv), s.bytes() / self.heads.kv);
            let [rows, k, n, tile] = [self.heads.rows, k, n, PRODUCT_ROWS].map(|v| v as u32);
            let tiles = f32_tiles(rows, k, n, layout, [tile, n], [head(a)?, head(b)?, head(out)?]);
            let tiles = tiles.map_err(|e| format!("{rows} x {k} x {n} in tiles: {e:?}"))?;
            works.extend(tiles.into_iter().map(|g| Work::Matrix(Operation::Fp32(g))));
        }
        Ok(works)
    }

    /// The chunk's part of a layer's cache.
    fn bank(&self, cache: Span, c: u64) -> Result<Span> {
        let bytes = KV_CHUNK * self.heads.kv * self.heads.width * 2;
        Ok(cache.subspan(c * bytes, bytes)?)
    }

    /// Every query row times every key of the chunk.
    fn scores(&self, c: u64) -> Result<Vec<Work>> {
        self.products(self.heads.width, KV_CHUNK, BLayout::Nk, [self.queries, self.bank(self.keys, c)?, self.parts(c)?[0]])
    }

    /// The unnormalised weights of the chunk's positions times their values.
    fn sums(&self, c: u64) -> Result<Vec<Work>> {
        let [_, probs, out, _] = self.parts(c)?;
        self.products(KV_CHUNK, self.heads.width, BLayout::Kn, [probs, self.bank(self.values, c)?, out])
    }

    fn softmax(&self, c: u64) -> Result<Work> {
        let [scores, probs, _, stats] = self.parts(c)?;
        let [rows, heads, keys] = [self.heads.rows, self.heads.kv, KV_CHUNK].map(|n| n as u32);
        let args = vec![
            Tensor::dense(scores, &[keys, rows, heads])?,
            self.cursor,
            self.mask,
            Tensor::dense(probs, &[keys, rows, heads])?,
            Tensor::dense(stats, &[64, 2, rows, heads])?,
        ];
        let scalars = vec![self.t, 1, keys, 0, 0, u32::try_from(c * KV_CHUNK)?, self.dense];
        let p = program(SOFTMAX, SOFTMAX_TEXT, SOFTMAX_OPS, scalars.len(), softmax_fits, space(rows, heads, 1));
        launch(p, args, scalars)
    }

    fn fold(&self) -> Result<Work> {
        let n = self.chunks;
        // (the parts of consecutive chunks touch)
        let whole = |i: usize| -> Result<Span> {
            let first = self.parts(0)?[i];
            Ok(self.space.subspan(first.address() - self.space.address(), n * first.bytes())?)
        };
        let [width, rows, heads] = [self.heads.width, self.heads.rows, self.heads.kv].map(|n| n as u32);
        let slots = heads * u32::try_from(n)?;
        let args = vec![
            Tensor::dense(whole(2)?, &[width, rows, slots])?,
            Tensor::dense(whole(3)?, &[64, 2, rows, slots])?,
            self.cursor,
            self.out,
        ];
        let p = program(FOLD, FOLD_TEXT, FOLD_OPS, 2, fold_fits, space(rows, heads, 2));
        launch(p, args, vec![self.t, KV_CHUNK.ilog2()])
    }

    /// The scores of the first chunks, which need only the queries and the keys: the matrix engines
    /// compute them while the TPCs still pick the blocks.
    pub(super) fn ahead(&self, layer: &str) -> Result<Vec<Labelled>> {
        let mut out = vec![];
        for c in 0..self.chunks.min(AHEAD) {
            label(&mut out, layer, &format!("c{c}_qk"), self.scores(c)?);
        }
        Ok(out)
    }

    /// The rest, behind the masks: the scores stay [`AHEAD`] chunks before the softmax, so neither
    /// kind of engine waits for the other longer than for one chunk.
    pub(super) fn rest(&self, layer: &str) -> Result<Vec<Labelled>> {
        let mut out = vec![];
        for c in 0..self.chunks {
            label(&mut out, layer, &format!("c{c}_soft"), vec![self.softmax(c)?]);
            label(&mut out, layer, &format!("c{c}_pv"), self.sums(c)?);
            if c + AHEAD < self.chunks {
                label(&mut out, layer, &format!("c{}_qk", c + AHEAD), self.scores(c + AHEAD)?);
            }
        }
        label(&mut out, layer, "combine", vec![self.fold()?]);
        Ok(out)
    }
}

fn launch(p: Program, args: Vec<Tensor>, scalars: Vec<u32>) -> Result<Work> {
    (p.spec.validate)(&args, &scalars, &p.space).map_err(|e| format!("{}: {e}", p.file))?;
    Ok(Work::Kernel(p, args, scalars))
}

fn label(out: &mut Vec<Labelled>, layer: &str, name: &str, works: Vec<Work>) {
    let one = works.len() == 1;
    out.extend(works.into_iter().enumerate().map(|(i, w)| (if one { format!("{layer}_{name}") } else { format!("{layer}_{name}_{i}") }, w)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_mme_desc::{Fp32Gemm, Fp32Matrix};

    const CTX: u64 = 262_144;

    fn plan(t: u64, ctx: u64) -> RowsPlan {
        let spec = crate::engine::qwen4::tests::spec_35b();
        (if t > 64 { RowsPlan::build_wide_prompt_ctx(&spec, t, ctx) } else { RowsPlan::build_replay_ctx(&spec, t, ctx) }).unwrap()
    }

    fn step(p: &RowsPlan, reach: Reach) -> Sequence {
        let ([model, scratch, id_lines, storage], _) = step_spans(p, ROUTE_ARENA, false).unwrap();
        Bound { p, b: p.bind(model, scratch).unwrap(), odd: false, id_lines, prefill_commit: !p.prompt_only }.lower_reach(storage, reach).unwrap()
    }

    #[test]
    fn a_load_switches_where_the_gather_gets_cheaper() {
        let plans = [plan(32, CTX), plan(64, CTX), plan(512, CTX)];
        let of = |asked| positions(plans.iter(), asked);
        assert_eq!(of(None).unwrap(), 8 * KV_CHUNK);
        assert_eq!([0, 1, 2, 3, 8, 10, 16].map(whole_rungs), [0, 1, 2, 2, 8, 8, 16]);
        assert_eq!(of(Some(0)).unwrap(), 0);
        assert_eq!(of(Some(2 * KV_CHUNK)).unwrap(), 2 * KV_CHUNK);
        assert!(of(Some(KV_CHUNK + 64)).is_err() && of(Some(CTX)).is_err());
        // no gather worth leaving out without a wide tile, and none past the context
        assert_eq!(positions(plans[..2].iter(), None).unwrap(), 0);
        let short = [plan(64, KV_CHUNK), plan(512, KV_CHUNK)];
        assert_eq!(positions(short.iter(), None).unwrap(), KV_CHUNK);
        // both costs grow with the rows, so every width of a model has the same break-even
        let worth = |t, kv, width| Heads { rows: 8 * t, kv, width }.worth(t);
        assert!([32, 64, 128, 512].iter().all(|&t| worth(t, 2, 256) == worth(512, 2, 256)));
        // wider K/V rows make the gather dearer, more query heads the scores
        assert!(worth(512, 2, 512) >= 2 * worth(512, 2, 256));

        let all = reaches(&plans[2], 10 * KV_CHUNK);
        let ends: Vec<_> = all.iter().map(|r| (r.until / KV_CHUNK, r.in_place)).collect();
        assert_eq!(ends, [(10, true), (16, false), (5, true), (2, true), (1, true)]);
        assert!(reaches(&plans[2], 16 * KV_CHUNK).iter().all(|r| r.in_place));
        assert_eq!(reaches(&plans[2], 0), [Reach { until: 65_536, in_place: false }]);
    }

    /// The forms of a step differ in the attention cores and nowhere else, and a core in place
    /// writes the workspace of the gather it replaces and the layer's sums, nothing else.
    #[test]
    fn the_forms_of_a_step_share_all_but_the_attention_cores() {
        for (t, layers) in [(32, 10), (64, 10), (512, 9)] {
            let p = plan(t, CTX);
            let whole = step(&p, Reach::whole(&p));
            let parts = whole.split(&p).unwrap();
            assert_eq!(parts.iter().map(|s| s.ops.len()).sum::<usize>(), whole.ops.len());
            assert_eq!(parts.iter().map(|s| s.layers).sum::<u32>() as usize, p.expert_layers());
            assert_eq!(parts.iter().filter(|s| s.core).count(), layers);
            let rest = |seq: &Sequence| -> Vec<String> {
                seq.split(&p).unwrap().iter().filter(|s| !s.core).flat_map(|s| s.labels.to_vec()).collect()
            };
            let ([model, scratch, ..], _) = step_spans(&p, ROUTE_ARENA, false).unwrap();
            let bound = Bound { p: &p, b: p.bind(model, scratch).unwrap(), odd: false, id_lines: scratch, prefill_commit: false };
            for n in [1, 2, 10] {
                let seq = step(&p, Reach { until: n * KV_CHUNK, in_place: true });
                assert_eq!(rest(&seq), rest(&whole), "T{t}");
                let cores: Vec<_> = seq.split(&p).unwrap().into_iter().filter(|s| s.core).collect();
                assert_eq!(cores.len(), layers);
                for core in cores {
                    let (l, _) = split_layer(&core.labels[0]).unwrap();
                    let own = bound.in_place(&format!("L{l}"), n).unwrap();
                    let mut writes = vec![];
                    for c in 0..n {
                        writes.extend(own.parts(c).unwrap());
                    }
                    assert!(writes.iter().all(|w| own.space.contains(*w)));
                    assert!(writes.iter().enumerate().all(|(i, a)| writes[..i].iter().all(|b| !a.overlaps(*b))));
                    assert!(writes.iter().all(|w| w.address().is_multiple_of(CACHE_LINE)));
                    let soft = core.ops.iter().filter(|op| matches!(op, Work::Kernel(k, ..) if k.file == SOFTMAX)).count();
                    assert_eq!(soft as u64, n);
                    assert!(!core.labels.iter().any(|l| l.contains("_qsa_gather") || l.contains("_qsa_soft")));
                }
            }
        }
    }

    /// A core cut into programs loses nothing, keeps its order and never reads bytes that its own
    /// program and an earlier one wrote.
    #[test]
    fn a_long_core_becomes_programs_that_stand_alone() {
        let p = plan(512, CTX);
        let whole = Reach::whole(&p);
        for (reach, programs) in [(whole, 1), (Reach { until: 65_536, in_place: false }, 1), (Reach { until: 32_768, in_place: true }, 1), (Reach { until: 8_192, in_place: true }, 1)] {
            let seq = step(&p, reach);
            for section in seq.split(&p).unwrap() {
                let parts = section.pieces(PIECE_TILES);
                assert_eq!(parts.iter().flat_map(|s| s.labels).collect::<Vec<_>>(), section.labels.iter().collect::<Vec<_>>());
                assert!(parts.iter().all(|s| !s.ops.is_empty() && s.ops.len() == s.labels.len() && s.core == section.core));
                assert_eq!(parts.len(), if section.core { programs } else { 1 }, "{reach:?}");
                if !section.core {
                    assert_eq!(parts[0].layers, section.layers);
                    continue;
                }
                let mut before: Vec<std::ops::Range<u64>> = vec![];
                for part in &parts {
                    let mut own = vec![];
                    let tiles: u32 = part.ops.iter().map(Work::stock).filter(|&n| n > 1).sum();
                    assert!(tiles <= PIECE_TILES);
                    for op in part.ops {
                        let [reads, writes] = op.operands();
                        for r in reads {
                            let meets = |all: &[std::ops::Range<u64>]| all.iter().any(|w| w.start < r.end && r.start < w.end);
                            assert!(!(meets(&own) && meets(&before)), "{reach:?}");
                        }
                        own.extend(writes);
                    }
                    before.extend(own);
                }
            }
        }
    }

    /// A product of 512 rows is a tile of the one over all rows of a head, register for register.
    #[test]
    fn products_of_one_tile_are_the_tiles_of_the_whole_head() {
        let p = plan(512, CTX);
        let ([model, scratch, id_lines, _], _) = step_spans(&p, ROUTE_ARENA, false).unwrap();
        let bound = Bound { p: &p, b: p.bind(model, scratch).unwrap(), odd: false, id_lines, prefill_commit: false };
        let own = bound.in_place("L3", 8).unwrap();
        let rows = 2048u64;
        for (works, k, n, values) in [(own.scores(5).unwrap(), 256u64, KV_CHUNK, false), (own.sums(5).unwrap(), KV_CHUNK, 256, true)] {
            let parts: Vec<_> = works.iter().map(|w| if let Work::Matrix(Operation::Fp32(g)) = w { g } else { panic!() }).collect();
            assert_eq!(parts.len() as u64, own.heads.products());
            for four in parts.chunks(4) {
                let [a, b, c] = four[0].matrix_spans();
                let layout = if values { BLayout::Kn } else { BLayout::Nk };
                let whole = Fp32Gemm::new(
                    rows as u32, k as u32, n as u32, layout,
                    Bf16Matrix::new(a.0, rows * k * 2, k as u32),
                    Bf16Matrix::new(b.0, b.1, 256),
                    Fp32Matrix::new(c.0, rows * n * 4, n as u32),
                ).unwrap();
                let whole = if values { whole.with_split_rows() } else { whole.with_row_block(512) }.unwrap();
                assert_eq!(whole.tile_count(), 4);
                for (i, part) in four.iter().enumerate() {
                    assert_eq!(part.tile_count(), 1);
                    for engine in 0..2 {
                        assert_eq!(whole.descriptor(i as u32, engine, 0).unwrap(), part.descriptor(0, engine, 0).unwrap(), "tile {i}");
                    }
                }
            }
        }
        // so does every narrower tile of a prompt
        for t in [32, 64] {
            let p = plan(t, CTX);
            let ([model, scratch, id_lines, _], _) = step_spans(&p, ROUTE_ARENA, false).unwrap();
            let own = Bound { p: &p, b: p.bind(model, scratch).unwrap(), odd: false, id_lines, prefill_commit: true }.in_place("L3", 1).unwrap();
            assert_eq!([own.scores(0).unwrap().len(), own.sums(0).unwrap().len()], [own.heads.kv as usize; 2]);
        }
        assert_eq!(follows("L3_c5_pv_7").as_deref(), Some("L3_c4_pv_7"));
        assert_eq!([follows("L3_c0_pv_7"), follows("L3_c2_qk_7"), follows("L3_pv_7")], [None, None, None]);
    }

    /// What each section of a step of `p` takes.
    fn pages(p: &RowsPlan, reach: Reach, lib: &Library) -> Result<Vec<offline::Taken>> {
        let mut desk = offline::Desk::new(p, p.scratch_bytes)?;
        let b = p.bind(desk.model, desk.scratch)?;
        let seq = Bound { p, b, odd: false, id_lines: desk.id_lines, prefill_commit: !p.prompt_only }.lower_reach(desk.routes, reach)?;
        desk.count(&seq.split(p)?, lib, p.rows)
    }

    /// The SDK takes every form of every prompt width, and all of them stay within the command
    /// pages a load of this context leaves free (9,093 to 9,804 on the card).
    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn the_sdk_takes_every_form_of_the_attention_cores() -> Result<()> {
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        for dense in [None, Some(false), Some(true)] {
            let spec = dense.map_or_else(crate::engine::qwen4::tests::spec_35b, super::super::super::decode::resolved_fp8_spec);
            let plans = [32, 64, 512].map(|t| if t > 64 { RowsPlan::build_wide_prompt_ctx(&spec, t, CTX) } else { RowsPlan::build_replay_ctx(&spec, t, CTX) }.unwrap());
            let most = std::env::var("CHUNKS").ok().map(|n| n.parse::<u64>().unwrap() * KV_CHUNK);
            let until = positions(plans.iter(), most)?;
            let mut added = 0;
            for p in &plans {
                // one library a width, made as a load makes it
                let mut lib = proof(p, Path::new(&dir), !p.prompt_only)?;
                add_kernels(&mut lib, p, until, Path::new(&dir))?;
                let own = pages(p, Reach::whole(p), &lib)?;
                let sum = |core| own.iter().filter(|s| s.core == core).map(|s| s.pages).sum::<usize>();
                let programs = |all: &[offline::Taken]| all.iter().find(|s| s.core).map_or(0, |s| s.programs);
                eprintln!("dense {dense:?} T{}: {} shared pages, {} in its cores of {} programs", p.rows, sum(false), sum(true), programs(&own));
                for reach in reaches(p, until).into_iter().take(if p.prompt_only { 9 } else { 1 }) {
                    let cores: Vec<_> = pages(p, reach, &lib)?.into_iter().filter(|s| s.core).collect();
                    let n = cores.iter().map(|s| s.pages).sum::<usize>();
                    eprintln!("  {reach:?}: {n} pages, {} operations in {} programs a layer", cores[0].ops, programs(&cores));
                    added += n;
                }
            }
            eprintln!("dense {dense:?}: {added} pages of forms, in place up to {until}");
            assert!(added < 2_000);
        }
        Ok(())
    }
}

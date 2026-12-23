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
use g2cf_mme_desc::{BLayout, Fp32Gemm, Fp32Matrix};

pub(super) const SOFTMAX: &str = "attn_softmax_chunkxqp_gaudi2.o";
const FOLD: &str = "attn_combine_dyn_gaudi2.o";
const SOFTMAX_TEXT: [u8; 48] = abi::pin("6830f0797ebdaf39878c952be19ec7443153a36cc1faa370d23c09ab86b66afa10c8e086577ad9433e8d78a5e896d006");
const FOLD_TEXT: [u8; 48] = abi::pin("151df96cb71c60a7a37be1149c706cf3f3e1c3085c0e7d147c3fd9fc9983e5dc1d224dd77d8f15a3eb3abd247467a1e7");
/// Products of one chunk's values. All of them and the statistics of every chunk lead to the fold,
/// whose launch waits for at most 64 results.
const PRODUCT_ROWS: u64 = 2048;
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
    // TODO(rusty-bends-overhaul): chunks(space) * chunk_bytes() <= space, and the fold of that
    // many chunks waits for at most FAN_IN results, its cursor being the host's.
    const fn chunks(self, space: u64) -> u64 {
        let fold = FAN_IN / (self.products() + 1);
        let room = space / self.chunk_bytes();
        if fold < room { fold } else { room }
    }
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

/// Adds the kernels of the forms that read `positions` in place to those of the step of `p`.
pub(super) fn add_kernels(lib: &mut Library, p: &RowsPlan, positions: u64, dir: &Path) -> Result<()> {
    let ([model, scratch, id_lines, storage], _) = step_spans(p, ROUTE_ARENA, false)?;
    let bound = Bound { p, b: p.bind(model, scratch)?, odd: false, id_lines, prefill_commit: false };
    let step = bound.lower_reach(storage, Reach { until: positions, in_place: true })?;
    for core in step.split(p)?.iter().filter(|part| part.core) {
        lib.add(core.ops, dir)?;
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
        let views = self.p.graph.node_io_views();
        let layer = views.iter().find_map(|n| n.name.strip_suffix("_qsa_out")).ok_or("a step without attention")?;
        Ok((self.in_place_heads(layer)?.0, self.gather_space(layer)?.bytes()))
    }

    fn in_place_heads(&self, layer: &str) -> Result<(Heads, Tensor)> {
        let node = format!("{layer}_qsa_out");
        let view = self.p.graph.node_io_views().into_iter().find(|n| n.name == node).ok_or("no attention output")?;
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

    /// One head's block of rows `r` out of a chunk's `heads x rows x n` plane of `size`-byte
    /// elements.
    fn block(&self, plane: Span, head: u64, r: &std::ops::Range<u64>, n: u64, size: u64) -> Result<Span> {
        let row = n * size;
        Ok(plane.subspan((head * self.heads.rows + r.start) * row, (r.end - r.start) * row)?)
    }

    fn blocks(&self) -> impl Iterator<Item = (u64, std::ops::Range<u64>)> + '_ {
        let rows = self.heads.rows;
        (0..self.heads.kv).flat_map(move |g| (0..rows).step_by(PRODUCT_ROWS as usize).map(move |r| (g, r..rows.min(r + PRODUCT_ROWS))))
    }

    /// The chunk's part of a layer's cache.
    fn bank(&self, cache: Span, c: u64) -> Result<Span> {
        let bytes = KV_CHUNK * self.heads.kv * self.heads.width * 2;
        Ok(cache.subspan(c * bytes, bytes)?)
    }

    fn matrix(s: Span, stride: u64) -> Result<Bf16Matrix> {
        Ok(Bf16Matrix::new(s.address(), s.bytes(), stride.try_into()?))
    }

    /// Every query row times every key of the chunk.
    fn scores(&self, c: u64) -> Result<Vec<Work>> {
        let (out, keys, width) = (self.parts(c)?[0], self.bank(self.keys, c)?, self.heads.width);
        self.blocks()
            .map(|(g, r)| {
                let rows = r.end - r.start;
                let a = self.block(self.queries, g, &r, width, 2)?;
                let b = keys.subspan(g * KV_CHUNK * width * 2, KV_CHUNK * width * 2)?;
                let o = self.block(out, g, &r, KV_CHUNK, 4)?;
                let p = Fp32Gemm::new(
                    rows.try_into()?,
                    width.try_into()?,
                    KV_CHUNK as u32,
                    BLayout::Nk,
                    Self::matrix(a, width)?,
                    Self::matrix(b, width)?,
                    Fp32Matrix::new(o.address(), o.bytes(), KV_CHUNK as u32),
                )
                .map_err(|e| format!("scores of {rows} rows: {e:?}"))?;
                // (a block of rows reads its queries once for all keys)
                let p = p.with_row_block(rows.min(512).try_into()?).ok_or("no row blocks for the scores")?;
                Ok(Work::Matrix(Operation::Fp32(p)))
            })
            .collect()
    }

    /// The unnormalised weights of the chunk's positions times their values.
    fn sums(&self, c: u64) -> Result<Vec<Work>> {
        let ([_, probs, out, _], values, width) = (self.parts(c)?, self.bank(self.values, c)?, self.heads.width);
        self.blocks()
            .map(|(g, r)| {
                let rows = r.end - r.start;
                let a = self.block(probs, g, &r, KV_CHUNK, 2)?;
                let b = values.subspan(g * KV_CHUNK * width * 2, KV_CHUNK * width * 2)?;
                let o = self.block(out, g, &r, width, 4)?;
                let p = Fp32Gemm::new(
                    rows.try_into()?,
                    KV_CHUNK as u32,
                    width.try_into()?,
                    BLayout::Kn,
                    Self::matrix(a, KV_CHUNK)?,
                    Self::matrix(b, width)?,
                    Fp32Matrix::new(o.address(), o.bytes(), width as u32),
                )
                .map_err(|e| format!("values of {rows} rows: {e:?}"))?;
                Ok(Work::Matrix(Operation::Fp32(p.with_split_rows().ok_or("no split rows for the values")?)))
            })
            .collect()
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
    use g2cf_exec::{
        packets::{dag::Dag, SyncPool},
        tpc::KERNEL_BYTES,
    };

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
        for (reach, programs) in [(whole, 6), (Reach { until: 65_536, in_place: false }, 3), (Reach { until: 32_768, in_place: true }, 4), (Reach { until: 8_192, in_place: true }, 1)] {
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

    /// Command pages, operations and programs of each section of a step of `p`, compiled as the session
    /// compiles it, but for the routed products and the few kernels that need the session's state.
    fn pages(p: &RowsPlan, reach: Reach, lib: &Library) -> Result<Vec<(bool, usize, usize, usize)>> {
        // the scheduler reads commands in its window 5, and code lies apart from the data
        let mut programs = Arena::hbm(0x1001_6000_5000_0000, 1 << 28)?;
        let mut a = Arena::hbm(0x1001_6000_6000_0000, 128 << 30)?;
        let model = a.persistent(p.layout.bytes(), CACHE_LINE)?;
        let scratch = a.persistent(p.scratch_bytes, CACHE_LINE)?;
        let id_lines = a.persistent(line_bytes(p.rows), CACHE_LINE)?;
        let storage = a.persistent(ROUTE_ARENA, CACHE_LINE)?;
        let commands = programs.persistent(128 << 20, 1 << 21)?;
        let seq = Bound { p, b: p.bind(model, scratch)?, odd: false, id_lines, prefill_commit: !p.prompt_only }.lower_reach(storage, reach)?;
        let mut auth = lib.authenticate(rows::Rows::new(p.rows.min(8) as u32)?)?;
        auth.retain(|&name, _| seq.ops.iter().any(|op| matches!(op, Work::Kernel(k, ..) if k.file == name)));
        window::pack(&seq.ops, &auth)?;
        let mut code = BTreeMap::new();
        for name in auth.keys() {
            code.insert(*name, programs.persistent(KERNEL_BYTES, KERNEL_BYTES)?);
        }
        let (buffers, owned) = ([a.backing()], [a.backing(), programs.backing()]);
        let kernels: Vec<_> = auth.iter().filter(|(_, k)| !k.needs_h6()).map(|(n, k)| (code[n], k)).collect();
        let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 128, 640, 512)?;
        let (mut out, mut tiles) = (vec![], PIECE_TILES);
        for section in seq.split(p)? {
            let build = |_: &mut (), section: &Section<'_>| -> Result<(usize, usize)> {
                let (mut ops, mut place): (Vec<Node>, _) = (vec![], vec![]);
                for (w, after) in section.ops.iter().zip(section.controls()) {
                    let op = match w {
                        Work::Matrix(op) => op.clone(),
                        Work::Kernel(p, args, scalars) if !auth[p.file].needs_h6() => Operation::Tpc(
                            auth[p.file].launch(&owned, code[p.file], args, scalars, p.space, Cache::Prefetch).map_err(|e| format!("{}: {e}", p.file))?,
                        ),
                        _ => {
                            place.push(None);
                            continue;
                        }
                    };
                    let after = after.into_iter().filter_map(|i| place[i]).collect();
                    place.push(Some(ops.len()));
                    ops.push(Node { op, after });
                }
                let n = ops.len();
                if n == 0 {
                    return Ok((0, 0));
                }
                let ready = Dag::with_tiled_dependencies(ops, &buffers).map_err(|e| format!("dependencies: {e}"))?;
                let dag = Dag::new_tiled_mixed_pipeline(&ready, &buffers, commands, &kernels, &pool).map_err(|e| format!("graph: {e}"))?;
                // (what the session answers: a program without routed products publishes once)
                if section.core && dag.increments() >= 128 {
                    return Err(g2cf_exec::packets::PacketError::Completion.into());
                }
                Ok((dag.image().0.bytes().div_ceil(4096) as usize, n))
            };
            let parts = section.in_pieces(&mut (), &mut tiles, build, |_, _| Ok(()))?;
            out.push((section.core, parts.iter().map(|v| v.0).sum(), parts.iter().map(|v| v.1).sum(), parts.len()));
        }
        Ok(out)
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
                let sum = |core| own.iter().filter(|s| s.0 == core).map(|s| s.1).sum::<usize>();
                let programs = |all: &[(bool, usize, usize, usize)]| all.iter().find(|s| s.0).map_or(0, |s| s.3);
                eprintln!("dense {dense:?} T{}: {} shared pages, {} in its cores of {} programs", p.rows, sum(false), sum(true), programs(&own));
                for reach in reaches(p, until).into_iter().take(if p.prompt_only { 9 } else { 1 }) {
                    let cores: Vec<_> = pages(p, reach, &lib)?.into_iter().filter(|s| s.0).collect();
                    let n = cores.iter().map(|s| s.1).sum::<usize>();
                    eprintln!("  {reach:?}: {n} pages, {} operations in {} programs a layer", cores[0].2, programs(&cores));
                    added += n;
                }
            }
            eprintln!("dense {dense:?}: {added} pages of forms, in place up to {until}");
            assert!(added < 9_000);
        }
        Ok(())
    }
}

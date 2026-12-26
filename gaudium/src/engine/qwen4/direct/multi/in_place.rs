//! Prompt attention on the K/V cache where it lies.
//!
//! The gathered path copies the 2,176 keys and values each query row picked (`qsa_gather`) and
//! multiplies every row with its own copy. A prompt step near the start of the context reads the
//! cache itself: all rows' scores in one product a chunk of 4,096 positions, the softmax over the
//! positions a row picked (the mask `qsa_select` writes beside the block list the gather reads) and
//! one value product over all positions of the program.
//!
//! The matrix engine adds eight products a step, in the order of the positions, and a step of zeros
//! changes nothing. So a sum depends on the positions of a row alone, and a longer program gives the
//! same bits, only later. The narrow steps copy whole groups of eight positions for the rows that a
//! prompt step reads in place ([`super::groups`]) and give those bits too.
use super::*;
use super::super::{planner::{BUDGET, RATIO}, values};
use crate::engine::qwen4::KV_CHUNK;
use g2cf_exec::{
    packets::PacketError,
    tpc::{
        Element::{Bf16, Fp8_143, F32, I32},
        IndexSpace, KernelSpec, Operand,
        Operand::{Input, Output},
    },
};
use crate::engine::direct_dense::f32_tiles;
use g2cf_mme_desc::{BLayout, MAX_DENSE_KN_K};

pub(super) const SOFTMAX: &str = "qsa_flat_softmax_gaudi2.o";
const PACKED: &str = "qsa_flat_softmaxp_gaudi2.o";
const PACK: &str = "qsa_pack_gaudi2.o";
const VALUES: &str = "qsa_flat_values_gaudi2.o";
const FOLD: &str = "attn_combine_dyn_gaudi2.o";
const SOFTMAX_TEXT: [u8; 48] = abi::pin("51962ce88e3461362e7daa22bf6ee6b39a62672c531b69d69e071de34eeea6cfb5a47835d510101ce33402536d244c46");
const PACKED_TEXT: [u8; 48] = abi::pin("ab21b7dfcfdcefee3776b22c163fa0540745e6bfa2e8f2cee1c45a8e5920e8bbec93cf4c270d2d7f09c251eb9fea139a");
const PACK_TEXT: [u8; 48] = abi::pin("52fe69233f253981fd8b9c97f8eae98476f0991b7fcc48fb7458477f9695b2d6c0b324d1c9ddbd0e93588408d6b26516");
const VALUES_TEXT: [u8; 48] = abi::pin("790c28f249b1a5123aa22ee880e78bb46e4e7a12829b7284bdd65d5064f431d23ac662e82d5b00074c613c01fdb303ef");
const FOLD_TEXT: [u8; 48] = abi::pin("151df96cb71c60a7a37be1149c706cf3f3e1c3085c0e7d147c3fd9fc9983e5dc1d224dd77d8f15a3eb3abd247467a1e7");
/// Rows of one score or value product, one tile of the matrix engine ([`f32_tiles`]).
const PRODUCT_ROWS: u64 = 512;
/// Results one launch may wait for: the fold reads the sums of every value product.
const FAN_IN: u64 = 64;
/// Rows that `qsa_pack` plans at once, a row to a lane.
const PLAN_ROWS: u64 = 64;
/// Positions that one vector of its plan covers, 64 pages of 128.
const PLAN_REACH: u64 = 8192;
/// Row tiles whose scores are computed before the softmax of the first of them.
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

/// Whether `file` is a kernel only this path launches.
pub(super) fn is_kernel(file: &str) -> bool {
    matches!(file, SOFTMAX | PACKED | PACK | VALUES | FOLD)
}

/// The query rows, K/V heads and head width of a step's attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Heads {
    /// Rows of the step.
    t: u64,
    /// Query rows of one K/V head: every query head it serves, `t` rows each.
    rows: u64,
    kv: u64,
    width: u64,
}

impl Heads {
    /// Bytes a chunk takes: its scores, probabilities and values.
    // TODO(rusty-bends-overhaul): every part is a whole number of cache lines.
    const fn chunk_parts(self) -> [u64; 3] {
        let rows = self.rows * self.kv;
        [rows * KV_CHUNK * 4, rows * KV_CHUNK * 2, KV_CHUNK * self.kv * self.width * 2]
    }
    /// Bytes of the sums, the statistics and the plan of the packed softmax, whatever the chunks.
    const fn row_parts(self) -> [u64; 3] {
        let rows = self.rows * self.kv;
        let plan = if self.t < PLAN_ROWS / 2 { 0 } else { self.t * (1 + MAX_DENSE_KN_K as u64 / PLAN_REACH) * 256 };
        [rows * self.width * 4, rows * 2 * 64 * 4, plan]
    }
    /// Whether the softmax of a program of `chunks` runs over the picked positions alone: a row of up
    /// to 8,192 positions has few more vectors than its picks fill, and a reply step no time to plan.
    const fn packs(self, chunks: u64) -> bool {
        self.t >= PLAN_ROWS / 2 && chunks * KV_CHUNK > PLAN_REACH
    }
    /// Rows of one matrix product.
    const fn tile(self) -> u64 {
        if self.rows < PRODUCT_ROWS { self.rows } else { PRODUCT_ROWS }
    }
    /// Value products of a step.
    const fn products(self) -> u64 {
        self.kv * self.rows.div_ceil(self.tile())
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
    // TODO(rusty-bends-overhaul): the parts of chunks(space) chunks and of the rows fit `space`, the
    // fold waits for at most FAN_IN results, its cursor being the host's, and the positions are one
    // product.
    const fn chunks(self, space: u64) -> u64 {
        let ([scores, probs, values], [sums, stats, plan]) = (self.chunk_parts(), self.row_parts());
        if self.products() >= FAN_IN || !self.rows.is_multiple_of(self.tile()) {
            return 0;
        }
        let fit = space.saturating_sub(sums + stats + plan) / (scores + probs + values);
        let one = MAX_DENSE_KN_K as u64 / KV_CHUNK;
        if fit < one { fit } else { one }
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

/// The masked softmax of a row tile: scores, cursor, mask, probabilities, statistics. Words: rows of
/// the step and the most positions a row may see and still read no mask.
// TODO(rusty-bends-overhaul): the chunks start on multiples of their length inside the masks, and
// the rows are whole query heads of the step.
fn softmax_fits(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([scores, _, mask, probs, _], &[t, dense]) = (a, s) else { return Err(PacketError::Job) };
    let ([keys, rows, chunks], [lanes, groups, steps], [all, ..]) = (dims::<3>(scores), dims::<3>(mask), dims::<2>(probs));
    let whole = keys as u64 == KV_CHUNK && keys.checked_mul(chunks) == Some(all) && t > 0 && rows.is_multiple_of(t) && dense > 0;
    if !whole || lanes != 64 || steps != t || all / 2048 > groups || *g != space(rows, 1, 1) {
        return Err(PacketError::Job);
    }
    abi::check_views(a, SOFTMAX_OPS, &[&[keys, rows, chunks], &[1], &[64, groups, t], &[all, rows], &[64, 2, rows]])
}
const SOFTMAX_OPS: &[Operand] = &[Input(F32), Input(I32), Input(I32), Output(Bf16), Output(F32)];

/// [`softmax_fits`] with the plan of [`plan_fits`] behind the mask: the scores a row picked move into
/// few vectors, the exponential and the sum run over those.
// TODO(rusty-bends-overhaul): the plan covers every page of 128 positions of the program.
fn packed_fits(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let (&[scores, cursor, mask, plan, probs, stats], &[t, _]) = (a, s) else { return Err(PacketError::Job) };
    softmax_fits(&[scores, cursor, mask, probs, stats], s, g)?;
    let ([all, rows], [_, groups, _], [_, vectors, _]) = (dims::<2>(&probs), dims::<3>(&mask), dims::<3>(&plan));
    let [keys, _, chunks] = dims::<3>(&scores);
    if u64::from(vectors) != 1 + u64::from(all).div_ceil(PLAN_REACH) {
        return Err(PacketError::Job);
    }
    abi::check_views(a, PACKED_OPS, &[&[keys, rows, chunks], &[1], &[64, groups, t], &[64, vectors, t], &[all, rows], &[64, 2, rows]])
}
const PACKED_OPS: &[Operand] = &[Input(F32), Input(I32), Input(I32), Input(I32), Output(Bf16), Output(F32)];

/// Where [`PACKED`] puts the scores a row picked: picked blocks, cursor, plan. Word: the most
/// positions a row may see and have no picks written.
// TODO(rusty-bends-overhaul): every row of the step has its plan written, by one core.
fn plan_fits(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([picks, _, plan], &[dense]) = (a, s) else { return Err(PacketError::Job) };
    let ([_, groups, t], [_, vectors, rows]) = (dims::<3>(picks), dims::<3>(plan));
    if t != rows || dense == 0 || vectors < 2 || vectors - 1 > groups || *g != plan_space(t) {
        return Err(PacketError::Job);
    }
    abi::check_views(a, PLAN_OPS, &[&[64, groups, t], &[1], &[64, vectors, t]])
}
const PLAN_OPS: &[Operand] = &[Input(I32), Input(I32), Output(I32)];

fn plan_space(t: u32) -> IndexSpace {
    replay::split([t.div_ceil(PLAN_ROWS as u32), 1], [1, 1])
}

/// The first values of the cache with each head in one piece. Word: the shift of a position to its
/// chunk.
// TODO(rusty-bends-overhaul): the copy holds whole chunks that the cache has.
fn values_fit<const CODES: bool>(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([cache, flat], &[shift]) = (a, s) else { return Err(PacketError::Job) };
    let ([width, chunk, planes], [_, all, heads]) = (dims::<3>(cache), dims::<3>(flat));
    let whole = 1u32.checked_shl(shift) == Some(chunk) && heads > 0 && planes.is_multiple_of(heads) && all > 0 && all.is_multiple_of(chunk);
    if !whole || width != 256 || all / chunk > planes / heads || *g != values_space(all, heads) {
        return Err(PacketError::Job);
    }
    abi::check_views(a, if CODES { CODES_OPS } else { VALUES_OPS }, &[&[width, chunk, planes], &[width, all, heads]])
}
const VALUES_OPS: &[Operand] = &[Input(Bf16), Output(Bf16)];
/// The same from a cache of FP8 codes ([`super::super::values`]).
const CODES_OPS: &[Operand] = &[Input(Fp8_143), Output(Bf16)];

/// 32 positions a point, the points of both heads spread over the cores.
fn values_space(positions: u32, heads: u32) -> IndexSpace {
    let points = positions / 32;
    replay::split([points, heads], [points.div_ceil(replay::CORES / heads), 1])
}

/// The sums over their rows' statistics: sums, statistics, cursor, output. Words: rows of the step and
/// the shift of a position to its program's length (one chunk to this kernel).
// TODO(rusty-bends-overhaul): the sums and the statistics hold one chunk.
fn fold_fits(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([parts, _, _, out], &[t, shift]) = (a, s) else { return Err(PacketError::Job) };
    let ([width, rows, slots], [_, _, heads]) = (dims::<3>(parts), dims::<3>(out));
    let whole = (KV_CHUNK..=1 << 20).contains(&(1u64 << shift.min(63))) && heads > 0 && slots == heads && t > 0 && rows.is_multiple_of(t);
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
    /// The picked blocks behind the mask, where the softmax is packed.
    picks: Option<Tensor>,
    cursor: Tensor,
    out: Tensor,
    /// The workspace of the gathered path, which this one leaves unused: the scores of every row
    /// tile, the probabilities, the values, the sums and the statistics.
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

/// The chunks at the start of every context whose rows add in the order of the cache: where the gather
/// gets cheaper ([`Heads::worth`]), which is the same for every width. The rows behind them add in the
/// order of the gather. Which of the two a row takes hangs on its position alone, never on the tiles, the
/// lanes, the memory or the context of a load, or the same prompt would get other last bits elsewhere.
const ORDERED: u64 = 8;

/// How many positions of a context of `max_ctx` add in the order of the cache.
// TODO(rusty-bends-overhaul): a multiple of KV_CHUNK inside the context, the smaller of the context
// and ORDERED chunks for every load.
pub(super) const fn positions(max_ctx: u64) -> u64 {
    let all = max_ctx / KV_CHUNK;
    (if all < ORDERED { all } else { ORDERED }) * KV_CHUNK
}

/// Whether the workspace of the prompt tile `p` holds the first `positions` in place.
pub(super) fn holds(p: &RowsPlan, positions: u64) -> Result<bool> {
    let ([model, scratch, id_lines, _], _) = step_spans(p, ROUTE_ARENA, false)?;
    let (heads, space) = Bound { p, b: p.bind(model, scratch)?, odd: false, id_lines, prefill_commit: false }.in_place_room()?;
    Ok(positions / KV_CHUNK <= heads.chunks(space))
}

/// Adds the kernels of every attention form of a load that reads `positions` in place to those of
/// the step of `p`.
// TODO(rusty-bends-overhaul): the library holds every kernel of every program the load prepares.
pub(super) fn add_kernels(lib: &mut Library, p: &RowsPlan, positions: u64, dir: &Path) -> Result<()> {
    let ([model, scratch, id_lines, storage], _) = step_spans(p, ROUTE_ARENA, false)?;
    let bound = Bound { p, b: p.bind(model, scratch)?, odd: false, id_lines, prefill_commit: false };
    // (the steps behind the groups copy as a load without groups does)
    let narrow = || -> Result<Vec<Reach>> { Ok(std::iter::once(front_of(p, positions)?).chain(super::live::behind(p)).collect()) };
    for reach in if p.rows > 8 { reaches(p, positions) } else { narrow()? } {
        let step = bound.lower_reach(storage, reach)?;
        for core in step.split(p, true)?.iter().filter(|part| part.core) {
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
        .map(|n| Reach { until: n * KV_CHUNK, in_place: true, behind: false });
    let front = front(p.max_ctx).filter(|&until| until > positions);
    let longest = chunks.next();
    longest.into_iter().chain(front.map(|until| Reach { until, in_place: false, behind: false })).chain(chunks).collect()
}

/// The most chunks a narrow step of `rows` rows reads in place ([`front_of`]).
const fn front_chunks(rows: u64) -> u64 {
    if rows < 2 { 1 } else { rows / 2 }
}

/// The workspace those chunks take: two K/V heads with eight query heads each.
// TODO(rusty-bends-overhaul): Heads::chunks of these bytes is at least front_chunks(rows).
pub(super) const fn front_bytes(rows: u64) -> u64 {
    let heads = Heads { t: rows, rows: 8 * rows, kv: 2, width: 256 };
    let ([scores, probs, values], [sums, stats, plan]) = (heads.chunk_parts(), heads.row_parts());
    front_chunks(rows) * (scores + probs + values) + sums + stats + plan
}

/// The front of a narrow step that takes groups below `positions` ([`super::groups`]) and reads its
/// first ones in place instead. A step pays for all positions of the front whatever its rows, and for
/// its groups by the row: measured, 1 and 2 rows gain up to 4,096 positions, 4 rows up to 8,192 and 8
/// rows up to 16,384.
// TODO(rusty-bends-overhaul): the front is whole chunks inside `positions`, and its scores,
// probabilities and values fit the workspace of the groups it leaves unused.
pub(super) fn front_of(p: &RowsPlan, positions: u64) -> Result<Reach> {
    let ([model, scratch, id_lines, _], _) = step_spans(p, ROUTE_ARENA, false)?;
    let (heads, space) = Bound { p, b: p.bind(model, scratch)?, odd: false, id_lines, prefill_commit: false }.in_place_room()?;
    let chunks = heads.chunks(space).min(positions / KV_CHUNK).min(front_chunks(p.rows));
    if chunks == 0 {
        return Err(format!("a step of {} rows has no room to read positions in place", p.rows).into());
    }
    Ok(Reach { until: chunks * KV_CHUNK, in_place: true, behind: false })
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
        Ok((Heads { t: self.p.rows, rows, kv, width }, out))
    }

    /// The workspace that reading in place leaves unused: the groups of a layer, or its gathered keys
    /// and values, one after the other.
    fn gather_space(&self, layer: &str) -> Result<Span> {
        if let Some((groups, ..)) = self.b.group_space(layer)? {
            return Ok(groups);
        }
        Ok(self.b.joined(&format!("{layer}_kg"), &format!("{layer}_vg"))?)
    }

    pub(super) fn in_place(&self, layer: &str, chunks: u64) -> Result<Attention> {
        let (heads, out) = self.in_place_heads(layer)?;
        let space = self.gather_space(layer)?;
        let at = |name: &str| self.t(&format!("{layer}_{name}"));
        let [queries, keys, values, mask] = [at("qb")?, at("kcache")?, at("vcache")?, at("qsel")?];
        let picks = if heads.packs(chunks) { Some(at("qbm")?) } else { None };
        let t = u32::try_from(self.p.rows)?;
        let bank = KV_CHUNK * heads.kv * heads.width * 2;
        let groups = self.p.max_ctx.div_ceil(2048);
        if chunks == 0
            || chunks > heads.chunks(space.bytes())
            || chunks * KV_CHUNK > self.p.max_ctx
            || queries.bytes() != heads.rows * heads.kv * heads.width * 2
            || keys.bytes() != self.p.max_ctx / KV_CHUNK * bank
            || ![keys.bytes(), keys.bytes() / 2].contains(&values.bytes())
            || [queries, keys, values, mask, out.buffer].iter().chain(&picks).any(|s| s.overlaps(space))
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
            picks: match picks {
                Some(picks) => Some(Tensor::dense(picks, &[64, u32::try_from(self.p.max_ctx.div_ceil(PLAN_REACH))?, t])?),
                None => None,
            },
            cursor: Tensor::dense(self.t("cursor")?, &[1])?,
            out,
            space,
        })
    }
}

impl Attention {
    /// Scores, probabilities, values, sums and statistics of all rows. The plan of a packed softmax follows
    /// them ([`Self::plan`]).
    // TODO(rusty-bends-overhaul): the parts are disjoint and end inside the workspace.
    fn parts(&self) -> Result<[Span; 5]> {
        let ([scores, probs, values], [sums, stats, _]) = (self.heads.chunk_parts(), self.heads.row_parts());
        let mut at = 0;
        let mut next = |bytes: u64| {
            let s = self.space.subspan(at, bytes);
            at += bytes;
            s
        };
        let n = self.chunks;
        Ok([next(n * scores)?, next(n * probs)?, next(n * values)?, next(sums)?, next(stats)?])
    }

    /// The share of row tile `u` in `whole`, which holds the same bytes for every row.
    fn of_tile(&self, whole: Span, u: u64) -> Result<Span> {
        let bytes = whole.bytes() / self.heads.products();
        Ok(whole.subspan(u * bytes, bytes)?)
    }

    /// The K/V head of row tile `u`.
    fn head(&self, u: u64) -> u64 {
        u / (self.heads.rows / self.heads.tile())
    }

    /// Head `g`'s keys of chunk `c`.
    fn keys_of(&self, g: u64, c: u64) -> Result<Span> {
        let bytes = KV_CHUNK * self.heads.width * 2;
        Ok(self.keys.subspan((c * self.heads.kv + g) * bytes, bytes)?)
    }

    fn product(&self, k: u64, n: u64, layout: BLayout, spans: [Span; 3]) -> Result<Vec<Work>> {
        let [rows, k, n] = [self.heads.tile(), k, n].map(|v| v as u32);
        let tiles = f32_tiles(rows, k, n, layout, [rows, n], spans).map_err(|e| format!("{rows} x {k} x {n} in one tile: {e:?}"))?;
        Ok(tiles.into_iter().map(|g| Work::Matrix(Operation::Fp32(g))).collect())
    }

    /// Every query row of tile `u` times every key.
    fn scores(&self, u: u64) -> Result<Vec<Work>> {
        let (queries, out) = (self.of_tile(self.queries, u)?, self.of_tile(self.parts()?[0], u)?);
        let plane = out.bytes() / self.chunks;
        let mut works = vec![];
        for c in 0..self.chunks {
            works.extend(self.product(self.heads.width, KV_CHUNK, BLayout::Nk, [queries, self.keys_of(self.head(u), c)?, out.subspan(c * plane, plane)?])?);
        }
        Ok(works)
    }

    /// The unnormalised weights of the positions times their values.
    fn sums(&self, u: u64) -> Result<Vec<Work>> {
        let [_, probs, values, out, ..] = self.parts()?;
        let head = values.bytes() / self.heads.kv;
        let values = if self.copies() { values } else { self.values }.subspan(self.head(u) * head, head)?;
        self.product(self.chunks * KV_CHUNK, self.heads.width, BLayout::Kn, [self.of_tile(probs, u)?, values, self.of_tile(out, u)?])
    }

    fn softmax(&self, u: u64) -> Result<Work> {
        let [scores, probs, _, _, stats] = self.parts()?;
        let [rows, keys, chunks] = [self.heads.tile(), KV_CHUNK, self.chunks].map(|n| n as u32);
        let mut args = vec![
            Tensor::dense(self.of_tile(scores, u)?, &[keys, rows, chunks])?,
            self.cursor,
            self.mask,
            Tensor::dense(self.of_tile(probs, u)?, &[keys * chunks, rows])?,
            Tensor::dense(self.of_tile(stats, u)?, &[64, 2, rows])?,
        ];
        if self.heads.packs(self.chunks) {
            args.insert(3, self.plan()?);
            let p = program(PACKED, PACKED_TEXT, PACKED_OPS, 2, packed_fits, space(rows, 1, 1));
            return launch(p, args, vec![self.t, self.dense]);
        }
        let p = program(SOFTMAX, SOFTMAX_TEXT, SOFTMAX_OPS, 2, softmax_fits, space(rows, 1, 1));
        launch(p, args, vec![self.t, self.dense])
    }

    /// The plan of all rows: a vector with their bins, then one for each [`PLAN_REACH`] positions.
    // TODO(rusty-bends-overhaul): the plan starts behind the other parts and ends inside the workspace.
    fn plan(&self) -> Result<Tensor> {
        let vectors = 1 + (self.chunks * KV_CHUNK).div_ceil(PLAN_REACH);
        let at = self.parts()?.iter().map(|s| s.bytes()).sum();
        Ok(Tensor::dense(self.space.subspan(at, vectors * self.heads.t * 256)?, &[64, u32::try_from(vectors)?, self.t])?)
    }

    fn pack(&self) -> Result<Work> {
        let p = program(PACK, PACK_TEXT, PLAN_OPS, 1, plan_fits, plan_space(self.t));
        let picks = self.picks.ok_or("a plan without picks")?;
        launch(p, vec![picks, self.cursor, self.plan()?], vec![self.dense])
    }

    /// Whether the cache holds FP8 codes, one byte a channel.
    fn codes(&self) -> bool {
        self.values.bytes() < self.keys.bytes()
    }

    /// Whether the values are read from a copy: the first chunk of a BF16 cache has each head in one
    /// piece and is read where it lies.
    fn copies(&self) -> bool {
        self.chunks > 1 || self.codes()
    }

    fn values(&self) -> Result<Work> {
        let [width, heads, positions] = [self.heads.width, self.heads.kv, self.chunks * KV_CHUNK].map(|n| n as u32);
        let planes = u32::try_from(self.keys.bytes() / (KV_CHUNK * self.heads.width * 2))?;
        let args = vec![
            Tensor::dense(self.values, &[width, KV_CHUNK as u32, planes])?,
            Tensor::dense(self.parts()?[2], &[width, positions, heads])?,
        ];
        let space = values_space(positions, heads);
        let p = if self.codes() {
            program(values::FLAT.0, values::FLAT.1, CODES_OPS, 1, values_fit::<true>, space)
        } else {
            program(VALUES, VALUES_TEXT, VALUES_OPS, 1, values_fit::<false>, space)
        };
        launch(p, args, vec![KV_CHUNK.ilog2()])
    }

    fn fold(&self) -> Result<Work> {
        let [_, _, _, sums, stats] = self.parts()?;
        let [width, rows, heads] = [self.heads.width, self.heads.rows, self.heads.kv].map(|n| n as u32);
        let args = vec![
            Tensor::dense(sums, &[width, rows, heads])?,
            Tensor::dense(stats, &[64, 2, rows, heads])?,
            self.cursor,
            self.out,
        ];
        let p = program(FOLD, FOLD_TEXT, FOLD_OPS, 2, fold_fits, space(rows, heads, 2));
        launch(p, args, vec![self.t, (self.chunks * KV_CHUNK).next_power_of_two().ilog2()])
    }

    /// The scores of the first row tiles, which need only the queries and the keys: the matrix
    /// engines compute them while the TPCs still pick the blocks.
    pub(super) fn ahead(&self, layer: &str) -> Result<Vec<Labelled>> {
        let mut out = vec![];
        for u in 0..self.heads.products().min(AHEAD) {
            label(&mut out, layer, &format!("u{u}_qk"), self.scores(u)?);
        }
        Ok(out)
    }

    /// The rest, behind the masks: the scores stay [`AHEAD`] row tiles before the softmax, so
    /// neither kind of engine waits for the other longer than for one tile.
    pub(super) fn rest(&self, layer: &str) -> Result<Vec<Labelled>> {
        let mut out = vec![];
        if self.heads.packs(self.chunks) {
            label(&mut out, layer, "pack", vec![self.pack()?]);
        }
        if self.copies() {
            label(&mut out, layer, "values", vec![self.values()?]);
        }
        let tiles = self.heads.products();
        for u in 0..tiles {
            label(&mut out, layer, &format!("u{u}_soft"), vec![self.softmax(u)?]);
            label(&mut out, layer, &format!("u{u}_pv"), self.sums(u)?);
            if u + AHEAD < tiles {
                label(&mut out, layer, &format!("u{}_qk", u + AHEAD), self.scores(u + AHEAD)?);
            }
        }
        label(&mut out, layer, "combine", vec![self.fold()?]);
        Ok(out)
    }
}

pub(super) fn launch(p: Program, args: Vec<Tensor>, scalars: Vec<u32>) -> Result<Work> {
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

    /// The switch hangs on the context alone, and a longer context adds the rows of a shorter one alike:
    /// neither may give a prompt other last bits.
    #[test]
    fn every_load_switches_at_the_same_position() {
        for (ctx, at) in [(1, 1), (2, 2), (3, 3), (6, 6), (7, 7), (8, 8), (9, 8), (64, 8), (256, 8)] {
            assert_eq!(positions(ctx * KV_CHUNK), at * KV_CHUNK);
        }
        // every tile holds them, at every context
        for (t, ctx) in [(32, 1), (64, 1), (512, 1), (64, 6), (128, 6), (32, 64), (64, 64), (128, 64), (256, 64), (512, 64)] {
            assert!(holds(&plan(t, ctx * KV_CHUNK), positions(ctx * KV_CHUNK)).unwrap(), "T{t}, {ctx} chunks");
        }
        assert!(!holds(&plan(64, CTX), CTX).unwrap());
    }

    #[test]
    fn a_load_switches_where_the_gather_gets_cheaper() {
        let plans = [plan(32, CTX), plan(64, CTX), plan(512, CTX)];
        for p in &plans {
            assert_eq!(Heads { t: p.rows, rows: 8 * p.rows, kv: 2, width: 256 }.worth(p.rows), ORDERED);
        }
        // both costs grow with the rows, so every width of a model has the same break-even
        let worth = |t, kv, width| Heads { t, rows: 8 * t, kv, width }.worth(t);
        assert!([32, 64, 128, 512].iter().all(|&t| worth(t, 2, 256) == worth(512, 2, 256)));
        // wider K/V rows make the gather dearer, more query heads the scores
        assert!(worth(512, 2, 512) >= 2 * worth(512, 2, 256));

        let all = reaches(&plans[2], 10 * KV_CHUNK);
        let ends: Vec<_> = all.iter().map(|r| (r.until / KV_CHUNK, r.in_place)).collect();
        assert_eq!(ends, [(10, true), (16, false), (5, true), (2, true), (1, true)]);
        assert!(reaches(&plans[2], 16 * KV_CHUNK).iter().all(|r| r.in_place));
        assert_eq!(reaches(&plans[2], 0), [Reach { until: 65_536, in_place: false, behind: false }]);
    }

    /// The forms of a step differ in the attention cores and nowhere else, and a core in place
    /// writes the workspace of the gather it replaces and the layer's sums, nothing else.
    #[test]
    fn the_forms_of_a_step_share_all_but_the_attention_cores() {
        for (t, layers) in [(32, 10), (64, 10), (512, 9)] {
            let p = plan(t, CTX);
            let whole = step(&p, Reach::whole(&p));
            let parts = whole.split(&p, true).unwrap();
            assert_eq!(parts.iter().map(|s| s.ops.len()).sum::<usize>(), whole.ops.len());
            assert_eq!(parts.iter().map(|s| s.layers).sum::<u32>() as usize, p.expert_layers());
            assert_eq!(parts.iter().filter(|s| s.core).count(), layers);
            let rest = |seq: &Sequence| -> Vec<String> {
                seq.split(&p, true).unwrap().iter().filter(|s| !s.core).flat_map(|s| s.labels.to_vec()).collect()
            };
            let ([model, scratch, ..], _) = step_spans(&p, ROUTE_ARENA, false).unwrap();
            let bound = Bound { p: &p, b: p.bind(model, scratch).unwrap(), odd: false, id_lines: scratch, prefill_commit: false };
            for n in [1, 2, 8] {
                let seq = step(&p, Reach { until: n * KV_CHUNK, in_place: true, behind: false });
                assert_eq!(rest(&seq), rest(&whole), "T{t}");
                let cores: Vec<_> = seq.split(&p, true).unwrap().into_iter().filter(|s| s.core).collect();
                assert_eq!(cores.len(), layers);
                for core in cores {
                    let (l, _) = split_layer(&core.labels[0]).unwrap();
                    let own = bound.in_place(&format!("L{l}"), n).unwrap();
                    let mut writes = own.parts().unwrap().to_vec();
                    writes.extend(own.heads.packs(n).then(|| own.plan().unwrap().buffer));
                    assert!(writes.iter().all(|w| own.space.contains(*w)));
                    assert!(writes.iter().enumerate().all(|(i, a)| writes[..i].iter().all(|b| !a.overlaps(*b))));
                    assert!(writes.iter().all(|w| w.address().is_multiple_of(CACHE_LINE)));
                    let soft = core.ops.iter().filter(|op| matches!(op, Work::Kernel(k, ..) if k.file == if n > 2 { PACKED } else { SOFTMAX })).count();
                    assert_eq!(soft as u64, own.heads.products());
                    // one plan for all row tiles, before the first of them reads it
                    let place = |file: &str| core.ops.iter().position(|op| matches!(op, Work::Kernel(k, ..) if k.file == file));
                    assert_eq!(place(PACK).is_some(), n > 2);
                    assert!(place(PACK) <= place(PACKED));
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
        for (reach, programs) in [(whole, 1), (Reach { until: 65_536, in_place: false, behind: false }, 1), (Reach { until: 32_768, in_place: true, behind: false }, 1), (Reach { until: 8_192, in_place: true, behind: false }, 1)] {
            let seq = step(&p, reach);
            for section in seq.split(&p, true).unwrap() {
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

    /// Every row tile of a head reads all its keys a chunk at a time and all its values at once, and
    /// the products cover the scores and the sums once.
    #[test]
    fn a_sum_runs_over_all_positions_in_one_product() {
        for (t, n) in [(512, 8), (512, 1), (64, 8), (32, 8)] {
            let p = plan(t, CTX);
            let ([model, scratch, id_lines, _], _) = step_spans(&p, ROUTE_ARENA, false).unwrap();
            let own = Bound { p: &p, b: p.bind(model, scratch).unwrap(), odd: false, id_lines, prefill_commit: t <= 64 }.in_place("L3", n).unwrap();
            let [scores, probs, values, sums, ..] = own.parts().unwrap();
            let gemms = |works: Vec<Work>| -> Vec<_> {
                works.into_iter().map(|w| if let Work::Matrix(Operation::Fp32(g)) = w { g.matrix_spans() } else { panic!() }).collect()
            };
            let mut ends = [scores.address(), sums.address()];
            for u in 0..own.heads.products() {
                let all = gemms(own.scores(u).unwrap());
                assert_eq!(all.len() as u64, n);
                for (_, keys, out) in all.iter().map(|&[a, b, c]| (a, b, c)) {
                    assert_eq!((keys.1, out.0), (KV_CHUNK * 512, ends[0]));
                    ends[0] += out.1;
                }
                let one = gemms(own.sums(u).unwrap());
                let [[a, b, c]] = one[..] else { panic!("{} value products", one.len()) };
                assert_eq!(a.1 * own.heads.products(), probs.bytes());
                // (one chunk is read where the cache has it, more of them from their copy)
                let from = if n == 1 { own.values } else { values };
                assert_eq!((b.0, b.1), (from.address() + own.head(u) * b.1, n * KV_CHUNK * 512));
                assert_eq!(c.0, ends[1]);
                ends[1] += c.1;
            }
            assert_eq!(ends, [scores.address() + scores.bytes(), sums.address() + sums.bytes()]);
        }
    }

    /// The front of the reply steps stays inside the positions the prompt tiles read in place and inside
    /// the workspace of the groups it replaces, and holds nothing of the gathered path.
    #[test]
    fn a_narrow_step_reads_its_first_positions_in_place() {
        for (t, chunks) in [(1, 1), (2, 1), (4, 2), (8, 4)] {
            let mut p = plan(t, CTX);
            p.group(8 * KV_CHUNK).unwrap();
            assert_eq!(front_of(&p, KV_CHUNK).unwrap().until, KV_CHUNK);
            let reach = front_of(&p, 8 * KV_CHUNK).unwrap();
            assert_eq!(reach, Reach { until: chunks * KV_CHUNK, in_place: true, behind: false }, "T{t}");
            let seq = step(&p, reach);
            assert!(!seq.labels.iter().any(|l| ["_qsa_gather", "_qsa_soft"].iter().any(|e| l.contains(e))), "T{t}");
            let kernels = |file: &str| seq.ops.iter().filter(|op| matches!(op, Work::Kernel(p, ..) if p.file == file)).count();
            assert_eq!([SOFTMAX, VALUES, FOLD].map(kernels), [20, if chunks > 1 { 10 } else { 0 }, 10], "T{t}");
            // no two results of the attention share a byte
            let own = |l: &str| ["_qk", "_soft", "_pv", "_values"].iter().any(|e| l.contains(e));
            let writes: Vec<_> = seq.ops.iter().zip(&seq.labels).filter(|(_, l)| own(l)).flat_map(|(op, _)| op.operands()[1].clone()).collect();
            assert!(writes.iter().enumerate().all(|(i, a)| writes[..i].iter().all(|b| a.end <= b.start || b.end <= a.start)), "T{t}");
        }
    }

    /// What each section of a step of `p` takes.
    fn pages(p: &RowsPlan, reach: Reach, lib: &Library) -> Result<Vec<offline::Taken>> {
        let mut desk = offline::Desk::new(p, p.scratch_bytes)?;
        let b = p.bind(desk.model, desk.scratch)?;
        let seq = Bound { p, b, odd: false, id_lines: desk.id_lines, prefill_commit: !p.prompt_only }.lower_reach(desk.routes, reach)?;
        desk.count(&seq.split(p, true)?, lib, p.rows)
    }

    /// The SDK takes every form of every prompt width, and all of them stay within the command
    /// pages a load of this context leaves free (9,093 to 9,804 on the card).
    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn the_sdk_takes_every_form_of_the_attention_cores() -> Result<()> {
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        for dense in [None, Some(false), Some(true)] {
            let spec = dense.map_or_else(crate::engine::qwen4::tests::spec_35b, super::super::super::decode::resolved_fp8_spec);
            let plans = [32, 64, 128, 512].map(|t| if t > 64 { RowsPlan::build_wide_prompt_ctx(&spec, t, CTX) } else { RowsPlan::build_replay_ctx(&spec, t, CTX) }.unwrap());
            let until = positions(CTX);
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
            // the reply steps: every position, their first ones in place, the front and the ones behind it
            for t in [1, 2, 4, 8] {
                let mut p = RowsPlan::build_replay_ctx(&spec, t, CTX).unwrap();
                p.group(until)?;
                let mut lib = proof(&p, Path::new(&dir), true)?;
                add_kernels(&mut lib, &p, until, Path::new(&dir))?;
                let behind = super::super::live::behind(&p).ok_or("no steps behind the front")?;
                for reach in [Reach::whole(&p), front_of(&p, until)?, Reach { until: 65_536, ..Reach::whole(&p) }, behind] {
                    let n = pages(&p, reach, &lib)?.iter().map(|s| s.pages).sum::<usize>();
                    eprintln!("dense {dense:?} T{t} {reach:?}: {n} pages");
                }
            }
            eprintln!("dense {dense:?}: {added} pages of forms, in place up to {until}");
            assert!(added < 2_000);
        }
        Ok(())
    }
}

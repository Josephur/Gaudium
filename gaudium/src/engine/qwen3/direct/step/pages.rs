//! Attention over a long context with bounded command storage. The one-page sections serve the first
//! 4,096 positions. Past them the layers of a prompt tile share a program of scores, softmax and
//! values over four pages, and only the groups its rows reach run. A tile's last group computes only
//! the pages its rows reach. Per-page sums, maxima and unnormalised values are folded once, in
//! chronological order. A reply step past the first page is one program or a few with every layer's
//! attention in them (`step::whole`), whose areas are cut here.
use super::*;
pub(super) use crate::engine::direct_pages::grid::part;
use crate::engine::{direct_close::all, direct_refusal::preparation_failed};
use crate::engine::direct_pages::{
    grid::{opt_out, PageGrid},
    joint::{Attend, Heads, Numbers, Slots, PAGE},
};
use crate::engine::qwen3::direct::{
    commands::Forms,
    geometry::Geometry,
    layout::{Layout, Views},
    KV_CHUNK,
};
use crate::engine::shared::lease::Lease;
use g2cf_exec::packets::dag::EdmaTransfer;
use g2cf_exec::runtime::dag::ResidentBuffer;
use std::sync::OnceLock;

mod half;
const N: u64 = 4;
const _: () = assert!(PAGE == KV_CHUNK);
/// K/V heads of the paired 512-row tiles, of 256 channels with six query heads each. The plain
/// pipeline takes any [`Heads`].
const HEADS: u64 = 4;
const WIDE: Heads = Heads { kv: HEADS, queries: 6, width: 256 };
/// The other heads of the attention over FP8 values: eight of 128 channels with four query heads each.
const NARROW: Heads = Heads { kv: 8, queries: 4, width: 128 };
/// Those of the models with routed experts: two of 256 channels with eight query heads each.
const FEW: Heads = Heads { kv: 2, queries: 8, width: 256 };
/// Whether the attention over FP8 values has kernels for heads of these sizes.
pub(in super::super) fn halved(heads: Heads) -> bool {
    [WIDE, NARROW, FEW].contains(&heads)
}
/// Whether the attention of `m` takes FP8 values: its heads have the kernels ([`halved`]).
pub(in super::super) fn takes_values8(m: &crate::model_spec::ModelSpec) -> bool {
    m.n_kv_heads > 0 && halved(Heads { kv: m.n_kv_heads.into(), queries: (m.n_heads / m.n_kv_heads).into(), width: m.head_dim.into() })
}
/// Whether it takes FP8 keys too, which no model with routed experts has run.
// TODO(proof #1217): no model is admitted with K/V its prompt tiles have no kernels for.
pub(in super::super) fn takes_kv8(m: &crate::model_spec::ModelSpec) -> bool {
    !m.is_moe() && takes_values8(m)
}
/// Whether two 512-row tiles over heads of these sizes run one layer apart, with the compact
/// statistics and the staged diagonal page, whose kernels are built for them.
pub(in super::super) fn pairs(heads: Heads) -> bool {
    heads == WIDE
}
/// Rows of one group of paged attention: `N` pages of 4,096 keys.
pub(in super::super) const GROUP_ROWS: u64 = KV_CHUNK * N;
const ROWS: u64 = GROUP_ROWS;
const LINE: u64 = 128;
const WIDTHS: [u32; 7] = [1, 8, 16, 64, 128, 256, 512];
/// The page grid of K/V caches of `kv_rows` rows, whole groups of the served context.
const fn grid(kv_rows: u64) -> PageGrid {
    PageGrid {
        page_keys: KV_CHUNK,
        pages_per_group: N,
        max_context: kv_rows,
    }
}
/// The groups of a long layout.
fn groups_of(l: &Layout) -> u64 {
    l.kv_rows() / ROWS
}
// Per group: Q, O, scores, probabilities, partial values, max/sum.
// Per active group retain only partial values and statistics.
// TODO(proof #1217): the workspace of `groups` groups holds every group's cursor line and
// fold slot once, and the 262,144-position layout keeps its 16-group extent.
const fn required(t: u64, groups: u64, a: Attend) -> u64 {
    let [query, out, score, prob, stats] = extents(t, a);
    (groups + 1) * LINE + ROWS * (a.key_row() + a.value_row()) + query + out + score + prob + (groups + 1) * N * (out + stats)
}
/// Bytes of the queries, the answer, one group's scores and its probabilities, and one page's
/// statistics (a maximum and a sum of 64 lanes each) of a tile of `t` rows.
const fn extents(t: u64, a: Attend) -> [u64; 5] {
    let (h, n) = (a.heads, a.numbers);
    let rows = h.kv * h.queries * t;
    let cells = rows * KV_CHUNK * N;
    [rows * h.width * n.query().bytes(), rows * h.width * 4, cells * n.score().bytes(), cells * n.prob().bytes(), rows * 2 * 64 * 4]
}
const _: () = {
    // (as the sizes of the 256-channel heads were first written)
    let [query, out, score, prob, stats] = extents(512, Attend { heads: WIDE, numbers: Numbers::Bf16, single: false });
    assert!(query == out / 2 && stats == out / 2 && out == 256 * 6 * 512 * 4 * 4 && score == 4096 * 6 * 512 * 4 * 4 * 4 && prob == score / 2);
};
/// One score slot of the 512-row prompt tile over FP8 values: BF16 scores of half the query heads of
/// one K/V head, 512 rows each, by one 4,096-key page.
const fn score_slot(h: Heads) -> u64 {
    h.queries * 512 * KV_CHUNK
}
/// The two alternating score slots in SRAM of that tile.
pub(in super::super) const fn score_sram(h: Heads) -> u64 {
    2 * score_slot(h)
}
/// Command pages of an FP8 load beyond the measured total it had before the score halves.
pub(in super::super) const SPLIT_PAGES: usize = 512;
/// Each 512-row resident job after the first of a tile starts with its
/// first scores already stored: the job before it computes them at its end,
/// while the TPCs run that job's last softmax and the MME would otherwise
/// wait (GAUDIUM_DIRECT_QK_AHEAD=0 opts out). The groups of a tile and
/// layer always run in order, one job after another, and every group but
/// the last has four pages. When the last group also has four, its extra
/// product reads keys no row uses, into scores no program reads.
pub(in super::super) fn qk_ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    opt_out(&ON, "GAUDIUM_DIRECT_QK_AHEAD")
}
/// Issue the fold of each paired 512-row tile at the start of the section
/// that reads the layer's output, and what its pages wait for at the end of
/// the one that writes its keys and values, instead of in programs of their
/// own (GAUDIUM_DIRECT_TALL_GLUE=0 opts out). The attention prep stores the
/// tile's queries in the attention workspace, and the fold writes the
/// layer's output directly instead of through a copy.
pub(in super::super) fn tall_glue() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    opt_out(&ON, "GAUDIUM_DIRECT_TALL_GLUE")
}
/// Each paired 512-row tile's query work writes the group cursors its page
/// programs read on the card, instead of a host upload before each of its
/// page steps (GAUDIUM_DIRECT_DEVICE_CURSORS=0 opts out). The kernel writes
/// the same words the upload writes into every line a page program reads.
pub(in super::super) fn device_cursors() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    tall_glue() && opt_out(&ON, "GAUDIUM_DIRECT_DEVICE_CURSORS")
}
/// Each paired 512-row tile's query work copies the keys and FP8 values of
/// its diagonal page that any of its rows sees to one fixed place, and one
/// of eight layer-independent programs computes that page over those keys
/// only, instead of the whole page in place (GAUDIUM_DIRECT_DIAGONAL=0 opts
/// out). The keys it skips are the masked ones: their scores never reach a
/// probability, their products add only zeros, and the fold reads the
/// page's slot in the same order.
pub(in super::super) fn diagonal_pages() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    tall_glue() && cstat() && opt_out(&ON, "GAUDIUM_DIRECT_DIAGONAL")
}
/// Only a tile that starts fewer than this many keys into its diagonal
/// page stages it. Past this, a tile that also reads earlier pages finishes
/// its whole diagonal page in place sooner than the staged program does.
const DIAGONAL_LIMIT: u32 = 2048;
/// The 512-row pipeline over FP8 values stores compact softmax statistics:
/// the maximum of each 64-row block in one vector and its sums in two,
/// instead of one vector of each per row (GAUDIUM_DIRECT_CSTAT=0 opts out).
/// Both of its folds read only those, in the plain fold's order of
/// operations for every lane, so the output is bit-identical for every
/// score that is not NaN.
pub(in super::super) fn cstat() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    opt_out(&ON, "GAUDIUM_DIRECT_CSTAT")
}
/// Whether the 512-row jobs of `groups` groups use the compact statistics: only while their fold
/// holds a weight for every page.
// TODO(proof #1217): no compact fold is built for more pages than its VLM weights hold.
fn compact(a: Attend, groups: u64) -> bool {
    cstat() && pairs(a.heads) && a.numbers != Numbers::Bf16 && groups * N <= crate::engine::qwen3::DIRECT_COMPACT_PAGES
}
/// The queries of the attention workspace of a long layout with 512-row
/// prompt tiles. Both paired tiles' sections use them in turn.
pub(in super::super) fn query(l: &Layout, slab: Span) -> Result<Span> {
    Ok(Scratch::new(area(l, slab)?, 512, None, groups_of(l), l.attend())?.query)
}
/// The attention workspace of a long layout.
fn area(l: &Layout, slab: Span) -> Result<Span> {
    let field = l.fields.get("#attention").ok_or("no long attention scratch")?;
    Ok(slab.subspan(field.offset, field.bytes)?)
}
/// The K and the V cache of attention layer `layer`.
fn caches(v: &Views<'_>, layer: usize) -> Result<[Span; 2]> {
    let (rows, [key, value]) = (v.layout.kv_rows(), v.layout.kv_row());
    Ok([v.part(&format!("L{layer}_kcache"), rows * key)?, v.part(&format!("L{layer}_vcache"), rows * value)?])
}
/// The calls one paired 512-row tile adds around an attention layer's
/// pages, each with its list estimate in tenths of a microsecond.
pub(in super::super) struct Glue {
    /// After the layer's key and value writes.
    pub(super) query: Vec<(Call, u32)>,
    /// Before the first reader of the layer's output.
    pub(super) fold: Vec<(Call, u32)>,
}
// Measured: 35 us plus 11 us per page for the fold. One estimate serves
// every position: 220 us (about 17 pages) ran best at 8K, 32K and 128K.
// The cursors are one scalar pass of a few hundred cycles.
const CURSOR_COST: u32 = 10;
// The staged diagonal page: up to 24 MB of copies, 7 us on average.
const STAGE_COST: u32 = 70;
pub(super) const FOLD_COST: u32 = 2200;
/// The glue of every attention layer for a paired 512-row tile whose
/// sections bind `v`.
pub(in super::super) fn glue(l: &Layout, v: Views<'_>, lib: &mut Library, dir: &Path, sram: Option<Span>) -> Result<BTreeMap<usize, Glue>> {
    let a = l.attend();
    if v.t != 512 || !v.pair || a.heads != WIDE || a.numbers == Numbers::Bf16 {
        return Err("attention glue needs a paired 512-row tile over FP8 values".into());
    }
    let groups = groups_of(l);
    let compact = compact(a, groups);
    let x = Scratch::new(area(l, v.slab)?, 512, sram, groups, a)?;
    // The later tile folds from its own cursor into its own output, and
    // both tiles share every key and value page.
    let first = Views { odd: false, local: None, ..v };
    let private = |key: &str, n: u64| -> Result<Span> {
        let own = v.part(key, n)?;
        if v.odd && own.overlaps(first.part(key, n)?) {
            return Err(format!("late attention shares the first tile's {key}").into());
        }
        Ok(own)
    };
    let cursor = private("cursor", 4)?;
    let mut out = BTreeMap::new();
    let tail_params = [512, 12, DIAGONAL_LIMIT];
    for &layer in &l.geom.attention {
        // (the tile's prep already stored the queries)
        private(&format!("L{layer}_qb"), x.query.bytes())?;
        let ao = private(&format!("L{layer}_ao"), x.answer.bytes())?;
        let [key, value] = caches(&v, layer)?;
        if [key, value] != caches(&first, layer)? {
            return Err("paired tiles need one key and one value cache".into());
        }
        let mut query = vec![];
        // The other tile's page programs, which read the same lines, ran
        // in earlier programs; this tile's run in the next one.
        if device_cursors() {
            query.push((
                Scratch::kernel(lib, dir, "gaudium_attn_cursors", &[], &[cursor, x.cursors])?,
                CURSOR_COST,
            ));
        }
        // Likewise the other tile's diagonal program read the staged page
        // before this tile's query work copies its own.
        let diagonal = diagonal_pages() && compact;
        if diagonal {
            let id = if l.kv8() { "gaudium_attn_stagek8" } else { "gaudium_attn_stage" };
            let (keys, values, line) = x.staged()?;
            query.push((Scratch::kernel(lib, dir, id, &[DIAGONAL_LIMIT], &[cursor, key, value, keys, values, line])?, STAGE_COST));
        }
        let fold = vec![(
            Scratch::kernel(
                lib,
                dir,
                if diagonal {
                    "gaudium_attn_combine_dynct"
                } else if compact {
                    "gaudium_attn_combine_dync"
                } else {
                    "gaudium_attn_combine_dyn"
                },
                if diagonal { &tail_params[..] } else { &tail_params[..2] },
                &[x.values, x.sums, cursor, ao],
            )?,
            FOLD_COST,
        )];
        out.insert(layer, Glue { query, fold });
    }
    Ok(out)
}
/// Bytes of the workspace of a long layout: of its prompt tiles, or of a whole step of its widest
/// decode width over the whole context if that takes more (`step::whole`).
// TODO(proof #1217): every whole step a load prepares has room over all pages.
pub(in super::super) fn workspace(rows: u32, steps: u32, kv_rows: u64, geom: &Geometry, a: Attend) -> u64 {
    let tiles = bytes(rows, kv_rows, a);
    let step = (kv_rows / ROWS + 1) * LINE + geom.attention.len() as u64 * reply_bytes(a, steps, kv_rows / PAGE);
    if steps == 0 { tiles } else { tiles.max(step.next_multiple_of(4096)) }
}

/// Workspace of a long layout whose widest prompt tile has `rows` rows, with K/V caches of
/// `kv_rows` rows.
// TODO(proof #1217): only a layout with a 512-row prompt tile
// reserves its workspace. Every narrower layout keeps the 256-row extent.
const fn bytes(rows: u32, kv_rows: u64, a: Attend) -> u64 {
    required(if rows > 256 { 512 } else { 256 }, kv_rows / ROWS, a)
}

/// The keys a whole step attends to: those of the first so many pages of the caches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in super::super) struct Reach(u32);
impl Reach {
    // TODO(proof #1217): a reach is some whole pages, and never past u32 keys.
    pub(in super::super) fn pages(n: u32) -> Result<Self> {
        match n.checked_mul(PAGE as u32) {
            Some(keys) if n > 0 => Ok(Self(keys)),
            _ => Err(format!("a step over {n} pages of keys").into()),
        }
    }
    pub(super) fn keys(self) -> u32 {
        self.0
    }
    pub(super) fn count(self) -> u32 {
        self.0.div_ceil(PAGE as u32)
    }
}
/// The most pairs of SRAM slots the scores and probabilities of a whole step take in turn.
const SLOTS: u64 = 2;
/// Those of the whole step that binds `v`, in the prompts' SRAM `area`, which holds nothing between
/// two programs.
pub(super) fn slots(v: &Views<'_>, area: Span) -> Result<Slots> {
    let bytes = v.layout.attend().unit_bytes(v.t, PAGE as u32).map(|n| n.next_multiple_of(LINE));
    let n = (area.bytes() / (bytes[0] + bytes[1])).min(SLOTS);
    Slots::cut(area, bytes, n)
}
/// Bytes of the areas of one layer in a whole step of `t` rows over `pages` pages: its queries, each
/// page's part of the answer and its statistics, and for an owner whose programs rewrite nothing
/// the scores and probabilities of every product.
fn reply_bytes(a: Attend, t: u32, pages: u64) -> u64 {
    let [query, partial, stats] = a.page_bytes(t);
    query + pages * (partial + stats + own_bytes(a, t))
}
/// Bytes of the scores and probabilities of a page in an owner whose programs rewrite nothing.
fn own_bytes(a: Attend, t: u32) -> u64 {
    if a.single { a.products(t) * a.unit_bytes(t, PAGE as u32).iter().sum::<u64>() } else { 0 }
}
/// The areas of layer `layer` in a whole step over `reach`, behind the cursor lines.
// TODO(proof #1217): the areas of a step's layers are disjoint, inside the workspace and
// past its cursors.
fn reply_area(v: &Views<'_>, layer: usize, reach: Reach) -> Result<Span> {
    let l = v.layout;
    let all = area(l, v.slab)?;
    let own = reply_bytes(l.attend(), v.t, reach.count().into());
    let i = l.geom.attention.iter().position(|&x| x == layer).ok_or("a layer without attention")? as u64;
    let first = (groups_of(l) + 1) * LINE;
    if v.t >= 64 || u64::from(reach.keys()) > l.kv_rows() || first + l.geom.attention.len() as u64 * own > all.bytes() {
        return Err(format!("no room for the attention of {} rows over {} keys in whole steps", v.t, reach.keys()).into());
    }
    Ok(all.subspan(first + i * own, own)?)
}
/// Where the attention of layer `layer` works in a whole step over `reach`.
pub(super) fn reply(v: &Views<'_>, layer: usize, reach: Reach) -> Result<joint::Layer> {
    let (a, area) = (v.layout.attend(), reply_area(v, layer, reach)?);
    let [query, partial, stats] = a.page_bytes(v.t);
    let n = u64::from(reach.count());
    let [keys, values] = caches(v, layer)?;
    Ok(joint::Layer {
        cursor: v.part("cursor", 4)?,
        keys,
        values,
        query: area.subspan(0, query)?,
        partial: area.subspan(query, n * partial)?,
        stats: area.subspan(query + n * partial, n * stats)?,
        answer: v.part(&format!("L{layer}_ao"), a.rows(v.t) * a.heads.width * 4)?,
    })
}
/// The places of the scores and probabilities of that attention in card memory, one for each
/// product, for an owner whose programs rewrite nothing.
pub(super) fn own_slots(v: &Views<'_>, layer: usize, reach: Reach) -> Result<Option<Slots>> {
    let a = v.layout.attend();
    if !a.single {
        return Ok(None);
    }
    let area = reply_area(v, layer, reach)?;
    let n = u64::from(reach.count());
    let own = n * own_bytes(a, v.t);
    Slots::cut(area.subspan(area.bytes() - own, own)?, a.unit_bytes(v.t, PAGE as u32), n * a.products(v.t)).map(Some)
}

// Prompt widths whose last group can run only the pages it reaches. A page
// past every row of the tile stores m = -1e30, s = 0 and P = 0 in all of its
// rows, so its folded weight is an exact zero: skipping it leaves the
// maximum, every sum and every value of the reduction bit-identical.
const fn shrinks(t: u32) -> bool {
    t == 512
}

pub(super) fn layer(name: &str) -> Option<usize> {
    // (only an attention layer has such a node)
    name.strip_suffix("_qk").and_then(|_| super::super::layout::layer(name))
}

// TODO(proof #1217): substitute only the four attention nodes.
// The preceding group owns KV writes and the following one consumes AO.
pub(super) fn check_boundaries(parts: &[Section], geom: &Geometry) -> Result<()> {
    // the score and then the value products of every K/V head, in as many runs of rows for each
    // head, and the softmax and fold after each kind
    let heads = geom.kv_heads as usize;
    let mut expected = geom.attention.iter().copied();
    for part in parts {
        if let Some(l) = layer(&part.name) {
            let half = part.calls.len() / 2;
            let kernel = |i: usize| i + 1 == half || i + 1 == 2 * half;
            if Some(l) != expected.next()
                || part.calls.len() != 2 * half
                || half < 1 + heads
                || !(half - 1).is_multiple_of(heads)
                || !part.calls.iter().enumerate().all(|(i, c)| if kernel(i) { matches!(c, Call::Kernel(..)) } else { matches!(c, Call::Project(_)) })
                || !part.edges.is_empty()
            {
                return Err(format!("invalid target attention section {}", part.name).into());
            }
        }
    }
    if expected.next().is_some() {
        return Err("incomplete long target attention".into());
    }
    Ok(())
}

struct Scratch {
    attend: Attend,
    // Groups of the K/V caches this workspace serves.
    groups: u64,
    cursors: Span,
    cursor: Span,
    // The keys and the values of one group, each a row of every head for a position.
    k: Span,
    v: Span,
    query: Span,
    answer: Span,
    scores: Span,
    prob: Span,
    partial: Span,
    stats: Span,
    values: Span,
    sums: Span,
    // Two score slots in SRAM for the 512-row pipeline over FP8 values.
    sram: Option<Span>,
    // The next group's keys: a 512-row resident job ends with the first
    // score product of the following group (see `qk_ahead`).
    next_k: Option<Span>,
    // The previous resident job of the tile computed the first scores.
    ahead: bool,
    // That pipeline's softmax and folds use compact statistics.
    compact: bool,
}
impl Scratch {
    // TODO(proof #1217): all concurrently used spans are disjoint.
    // Different widths share one slab only across synchronous drains.
    fn new(area: Span, t: u32, sram: Option<Span>, groups: u64, attend: Attend) -> Result<Self> {
        if !WIDTHS.contains(&t)
            || groups == 0
            || sram.is_some_and(|x| x.bytes() != score_sram(attend.heads) || !x.address().is_multiple_of(LINE))
            || required(t.into(), groups, attend) > area.bytes()
            || !area.address().is_multiple_of(LINE)
        {
            return Err("bad Direct paged workspace".into());
        }
        let mut end = 0;
        let mut take = |n| -> Result<Span> {
            let x = area.subspan(end, n)?;
            end += n;
            Ok(x)
        };
        let [query, out, score, prob, stats] = extents(t.into(), attend);
        let view = Self {
            attend,
            groups,
            cursors: take(groups * LINE)?,
            cursor: take(LINE)?,
            k: take(ROWS * attend.key_row())?,
            v: take(ROWS * attend.value_row())?,
            query: take(query)?,
            answer: take(out)?,
            scores: take(score)?,
            prob: take(prob)?,
            partial: take(N * out)?,
            stats: take(N * stats)?,
            values: take(groups * N * out)?,
            sums: take(groups * N * stats)?,
            sram: sram.filter(|_| shrinks(t)),
            next_k: None,
            ahead: false,
            compact: false,
        };
        if end != required(t.into(), groups, attend) {
            return Err("bad attention high water".into());
        }
        Ok(view)
    }

    /// The staged diagonal page of a paired 512-row tile: its keys, its FP8 values and the line
    /// whose word 0 is the page cursor.
    /// No other 512-row program uses the value bank of the workspace; the narrower widths load
    /// it only in their own programs.
    fn staged(&self) -> Result<(Span, Span, Span)> {
        let [key, value] = [self.attend.key_row(), self.attend.value_row()].map(|row| KV_CHUNK * row);
        Ok((self.v.subspan(0, key)?, self.v.subspan(key, value)?, self.v.subspan(key + value, LINE)?))
    }

    fn kernel(
        lib: &mut Library,
        dir: &Path,
        id: &str,
        params: &[u32],
        views: &[Span],
    ) -> Result<Call> {
        let entry = super::super::catalog::entries()
            .find(|e| e.guid == id && e.params == params && e.program.args(views).is_ok())
            .ok_or_else(|| format!("unqualified paged {id} {params:?}"))?;
        let p = entry.program;
        let slot = lib.texts.load(p, dir)?;
        Ok(Call::Kernel(slot, p.args(views)?))
    }

    /// The attention kernel `id` over operands of these shapes: the listed contract of exactly
    /// these shapes, or the one made for them.
    fn shaped(lib: &mut Library, dir: &Path, id: &str, params: &[u32], args: &[(Operand, &[u32], Span)]) -> Result<Call> {
        use super::super::catalog::{entries, made::made};
        let dims = || args.iter().map(|a| a.1);
        let listed = entries().find(|e| e.guid == id && e.params == params && e.program.sig.dims.iter().copied().eq(dims()));
        let p = match listed {
            Some(e) => e.program,
            None => made(id, params, &args.iter().map(|a| (a.0, a.1)).collect::<Vec<_>>())?
                .ok_or_else(|| format!("unqualified paged {id} {params:?} {:?}", dims().collect::<Vec<_>>()))?,
        };
        let slot = lib.texts.load(p, dir)?;
        Ok(Call::Kernel(slot, p.args(&args.iter().map(|a| a.2).collect::<Vec<_>>())?))
    }

    /// The softmax of the `n` pages from row `origin` after the group's cursor, for `slots` runs of
    /// `rows` rows of a tile of `t`.
    #[allow(clippy::too_many_arguments)]
    fn softmax(&self, t: u32, n: u64, origin: u64, [rows, slots]: [u32; 2], views: [Span; 3], lib: &mut Library, dir: &Path) -> Result<Call> {
        let x = self.attend.softmax(t, n.try_into()?, origin, [KV_CHUNK as u32, rows, slots], self.cursor, views)?;
        let id = if self.compact { "gaudium_attn_softmax16c" } else { x.guid };
        let args: Vec<(Operand, &[u32], Span)> = x.args.iter().map(|(kind, dims, view)| (*kind, &dims[..], *view)).collect();
        Self::shaped(lib, dir, id, &x.params, &args)
    }

    /// A full group on a routed owner already issues one matrix product per
    /// query head. Keep just two heads' scores and probabilities in SRAM.
    /// The MME can score the next head during this one's softmax.
    // TODO(proof #1217): each product reads its own head, and each reuse waits for the last reader.
    fn pipeline(&self, area: Span, lib: &mut Library, dir: &Path) -> Result<Section> {
        let a = self.attend;
        if !a.single || a.numbers != Numbers::Bf16 || self.compact {
            return Err("unexpected layout of a BF16 prompt pipeline".into());
        }
        let heads = a.heads.queries * a.heads.kv;
        let keys = KV_CHUNK as u32;
        let mut slots = Slots::cut(area, HEAD_PARTS, 2)?;
        let (mut calls, mut edges) = (vec![], vec![]);
        let mut prior = None;
        for i in 0..N * heads {
            let (page, q) = (i / heads, i % heads);
            let h = [q / a.heads.queries, 1];
            let turn = i as usize % slots.len();
            let [score, prob] = [0, 1].map(|k| slots.span(turn, k));
            slots.write(turn, 0, calls.len(), &mut edges);
            calls.push(Call::Project(a.score(h, 512, part(self.query, heads, q)?, part(self.k, N, page)?, keys, score)?));
            slots.read(turn, 0, calls.len());
            slots.write(turn, 1, calls.len(), &mut edges);
            let views = [score, prob, part(self.stats, N * heads, i)?];
            calls.push(self.softmax(512, 1, page * KV_CHUNK, [512, 1], views, lib, dir)?);
            let value = a.value(h, 512, prob, part(self.v, N, page)?, keys, part(self.partial, N * heads, i)?)?;
            if let Some((last, op)) = prior.replace((turn, value)) {
                slots.read(last, 1, calls.len());
                calls.push(Call::Project(op));
            }
        }
        let (turn, op) = prior.ok_or("no query heads in a BF16 prompt pipeline")?;
        slots.read(turn, 1, calls.len());
        calls.push(Call::Project(op));
        let section = Section::new("SRAM T512 P4".into(), calls, edges, vec![area]);
        lib.remember(&section)?;
        Ok(section)
    }

    /// The first `pages` pages of a group. A shorter program scores and applies only those pages and
    /// writes only their partial slots.
    fn group(&self, t: u32, pages: u64, lib: &mut Library, dir: &Path) -> Result<Job> {
        if !(1..=N).contains(&pages) {
            return Err("invalid attention page count".into());
        }
        let a = self.attend;
        // (nor does it take a program that writes the same scores' place again)
        if a.numbers != Numbers::Bf16 && shrinks(t) && !a.single {
            return self.split(t, pages, lib, dir);
        }
        let Heads { kv, queries, .. } = a.heads;
        let rows = queries as u32 * t;
        // An owner that routes experts packs a product into a list only as a single row tile, and a
        // list spends one completion of the 127 of a program.
        let keys = KV_CHUNK as u32;
        let mut calls = vec![];
        // The same query head attends to each chronological KV page.
        for page in 0..pages {
            calls.extend(a.scores(t, self.query, part(self.k, N, page)?, keys, part(self.scores, N, page)?)?.into_iter().map(Call::Project));
            // TODO(proof #1217): each page reads its completed
            // heads and writes only their disjoint probabilities and stats.
            // The next QK can issue on the MME while the TPCs process these.
            if t >= 64 {
                let views = [part(self.scores, N, page)?, part(self.prob, N, page)?, part(self.stats, N, page)?];
                calls.push(self.softmax(t, 1, page * KV_CHUNK, [rows, kv as u32], views, lib, dir)?);
            }
        }
        if t < 64 {
            let first = |x: Span| x.subspan(0, x.bytes() / N * pages);
            let views = [first(self.scores)?, first(self.prob)?, first(self.stats)?];
            calls.push(self.softmax(t, pages, 0, [rows, (pages * kv) as u32], views, lib, dir)?);
        }
        for page in 0..pages {
            calls.extend(a.values(t, part(self.prob, N, page)?, part(self.v, N, page)?, keys, part(self.partial, N, page)?)?.into_iter().map(Call::Project));
        }
        Job::compute(format!("paged T{t} P{pages}"), calls, lib)
    }

    // Fold the first `chunks` pages, in chronological order.
    fn reduce(&self, t: u32, chunks: u64, lib: &mut Library, dir: &Path) -> Result<Job> {
        if chunks == 0 || chunks > self.groups * N {
            return Err("invalid attention fold".into());
        }
        // Prompt tiles fold two rows at a time (bit-identical build).
        let build = if self.compact {
            3
        } else if matches!(t, 256 | 512) {
            2
        } else {
            1
        };
        let views = [
            self.values.subspan(0, chunks * (self.partial.bytes() / N))?,
            self.sums.subspan(0, chunks * (self.stats.bytes() / N))?,
            self.answer,
        ];
        let n = u32::try_from(chunks)?;
        let heads = self.attend.heads;
        let Heads { kv, queries, width } = heads;
        let fold = if heads != WIDE {
            let (rows, kv, width) = (queries as u32 * t, kv as u32, width as u32);
            let slots = kv * n;
            let id = if width == 128 { "gaudium_attn128_combine" } else { "gaudium_attn_combine" };
            Self::shaped(lib, dir, id, &[n, build], &[
                (Operand::Input(Element::F32), &[width, rows, slots], views[0]),
                (Operand::Input(Element::F32), &[64, 2, rows, slots], views[1]),
                (Operand::Output(Element::F32), &[width, rows, kv], views[2]),
            ])?
        } else if chunks > super::super::catalog::LISTED_FOLD {
            // past the listed folds: the made fold of these pages (the plain builds only)
            let p = super::super::catalog::fold(t, n, build)?.program;
            Call::Kernel(lib.texts.load(p, dir)?, p.args(&views)?)
        } else {
            Self::kernel(lib, dir, "gaudium_attn_combine", &[n, build], &views)?
        };
        Job::compute(format!("reduce T{t} C{chunks}"), vec![fold], lib)
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord, Debug, Clone, Copy)]
enum Key {
    Load(usize, u64),
    // Layer, width, group and the number of its pages computed.
    Resident(usize, u32, u64, u64),
    Query(usize, u32),
    Answer(usize, u32),
    // The later of two paired 512-row tiles keeps its own query and output.
    LateQuery(usize),
    LateAnswer(usize),
    Group(u32),
    Append(u32, u64),
    // Width and the number of chronological pages folded.
    Reduce(u32, u64),
    // A paired 512-row tile's staged diagonal page with 512 (n + 1) keys
    // that some row sees, for every layer and page.
    Diagonal(u64),
}

impl Key {
    /// The width of the tiles that run it, if only one does.
    fn width(&self) -> Option<u32> {
        match *self {
            Key::Load(..) => None,
            Key::Resident(_, t, _, _) | Key::Query(_, t) | Key::Answer(_, t) | Key::Group(t) | Key::Append(t, _) | Key::Reduce(t, _) => Some(t),
            Key::LateQuery(_) | Key::LateAnswer(_) | Key::Diagonal(_) => Some(512),
        }
    }
    /// The kind of program: everything but its layer, group and fold length.
    fn kind(&self) -> String {
        match *self {
            Key::Load(..) => "load".into(),
            Key::Resident(_, t, _, p) => format!("resident T{t} P{p}"),
            Key::Query(_, t) => format!("query T{t}"),
            Key::Answer(_, t) => format!("answer T{t}"),
            Key::LateQuery(_) => "late query".into(),
            Key::LateAnswer(_) => "late answer".into(),
            Key::Group(t) => format!("group T{t}"),
            Key::Append(t, _) => format!("append T{t}"),
            Key::Reduce(t, _) => format!("reduce T{t}"),
            Key::Diagonal(_) => "diagonal".into(),
        }
    }
}

enum Job {
    Copy(Vec<EdmaTransfer>),
    Compute(Section),
}

impl Job {
    fn compute(name: String, calls: Vec<Call>, lib: &mut Library) -> Result<Self> {
        Self::reusing(name, calls, vec![], vec![], lib)
    }

    /// A section that rewrites `reuse` scratch in order. Each rewrite
    /// waits for the earlier views of its slot through `edges`.
    fn reusing(
        name: String,
        calls: Vec<Call>,
        edges: Vec<(usize, usize)>,
        reuse: Vec<Span>,
        lib: &mut Library,
    ) -> Result<Self> {
        let sec = Section {
            name,
            calls,
            order: GateOrder::default(),
            edges,
            reuse,
            cost: vec![],
            list: false,
            pass: None,
        };
        lib.remember(&sec)?;
        Ok(Self::Compute(sec))
    }

    fn copy(pairs: &[(Span, Span)]) -> Result<Self> {
        let mut list = vec![];
        for &(src, dst) in pairs {
            if src.bytes() != dst.bytes()
                || src.overlaps(dst)
                || !src.bytes().is_multiple_of(LINE)
                || !src.address().is_multiple_of(LINE)
                || !dst.address().is_multiple_of(LINE)
            {
                return Err("bad paged attention copy".into());
            }
            list.push(EdmaTransfer::linear(
                src,
                dst,
                src.bytes().try_into()?,
                Element::Bf16,
            )?);
        }
        Ok(Self::Copy(list))
    }

    /// The first `width` bytes of every one of `heads` query heads' rows, `pitches` bytes apart.
    fn heads(src: Span, dst: Span, heads: u32, width: u32, pitches: [u32; 2], kind: Element) -> Result<Self> {
        Ok(Self::Copy(vec![EdmaTransfer::pitched(src, dst, heads, width, pitches, kind)?]))
    }

    fn prepare(self, s: &mut DagSession, lib: &Ready<'_>) -> Result<Compiled> {
        match self {
            Job::Compute(sec) => sec.build(s, lib),
            Job::Copy(list) => {
                let program = s.prepare(|_| {
                    Ok(list
                        .into_iter()
                        .map(|v| Node {
                            op: Operation::Edma(v),
                            after: vec![],
                        })
                        .collect())
                })?;
                #[cfg(feature = "rapid-family")]
                crate::engine::rapid_family::untracked(&program);
                s.verify_program(&program)?;
                Ok(Compiled {
                    program,
                    physical: 0,
                    routed: 0,
                    pass: None,
                    page: None,
                    name: String::new(),
                    names: vec![],
                })
            }
        }
    }
}

pub(in super::super) struct Bank<T> {
    jobs: BTreeMap<Key, T>,
    /// Programs, calls and command pages of each kind of prepared program.
    census: BTreeMap<String, [usize; 3]>,
    offset: u64,
    // The page grid of the K/V caches the programs read.
    grid: PageGrid,
    forms: Forms,
}
pub(in super::super) struct Plan(Bank<Job>);

/// One query head's 512 rows by one page of FP32 scores and BF16 probabilities.
const HEAD_PARTS: [u64; 2] = [512 * KV_CHUNK * 4, 512 * KV_CHUNK * 2];

/// Optional BF16 programs, in group order. The normal bill and the kernel placement
/// stay those of the full groups. Only command space left after decode is available.
#[derive(Default)]
pub(in super::super) struct ShortGroups {
    tails: Vec<Vec<(Key, Section)>>,
    area: Option<Span>,
    // Earlier groups serve more tiles. Try all their layers first.
    full: BTreeMap<(u64, usize), Section>,
}

impl ShortGroups {
    pub(in super::super) fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        opt_out(&ON, "GAUDIUM_DIRECT_BF16_TAILS")
    }

    /// The trace allocator needs a contiguous suffix. Releasing old full
    /// programs creates holes counted as free pages, so traced loads retain
    /// their original programs and never allocate the head slots.
    // TODO(proof #1217): no replacements with marks, both head slots fit beside the reset tile.
    fn pipeline_bytes(free: u64, reset: u64, mark_pages: usize) -> Option<u64> {
        Slots::bytes(HEAD_PARTS, 2).filter(|&bytes| mark_pages == 0 && bytes <= free.saturating_sub(reset))
    }

    pub(in super::super) fn reserve(&mut self, s: &mut DagSession, reset: u64, mark_pages: usize) -> Result<()> {
        if let Some(bytes) = Self::pipeline_bytes(s.sram_remaining(), reset, mark_pages) {
            self.area = Some(s.alloc_sram_aligned(bytes, LINE)?.span());
        }
        Ok(())
    }

    fn add(&mut self, group: u64, key: Key, job: Job) -> Result<()> {
        let Job::Compute(section) = job else { return Err("a short attention group needs a compute program".into()) };
        self.tails.get_mut(usize::try_from(group)?).ok_or("short group past attention cache")?.push((key, section));
        Ok(())
    }

    /// Publish the folds and every layer's resident programs together. If a group
    /// does not fit, that group and later ones keep using the original four pages.
    // TODO(proof #1217): a partial group releases its command pages and never enters the bank.
    fn fill<S, T>(
        self,
        bank: &mut Bank<T>,
        state: &mut S,
        mut prepare: impl FnMut(&mut S, Section) -> Result<Option<T>>,
        mut release: impl FnMut(&mut S, T) -> Result<()>,
    ) -> Result<usize> {
        let mut count = 0;
        for group in self.tails {
            let mut staged = Vec::with_capacity(group.len());
            for (key, section) in group {
                let without = match prepare(state, section) {
                    Ok(Some(program)) => {
                        staged.push((key, program));
                        continue;
                    }
                    Ok(None) => Ok(count),
                    Err(e) => Err(e),
                };
                let undo = all(staged.into_iter().rev().map(|(_, p)| release(state, p)));
                return match without {
                    Ok(count) => undo.map(|()| count),
                    Err(e) => Err(preparation_failed(e, undo)),
                };
            }
            bank.jobs.extend(staged);
            count += 1;
        }
        // Replace each full program only after its successor fits and
        // passes verification. A shortage leaves all later originals live.
        for ((group, layer), section) in self.full {
            let key = Key::Resident(layer, 512, group, N);
            let old = bank.jobs.get_mut(&key).ok_or("missing full attention program")?;
            let Some(new) = prepare(state, section)? else { break };
            release(state, std::mem::replace(old, new))?;
        }
        Ok(count)
    }

    pub(in super::super) fn prepare(
        self, bank: &mut Bank<Compiled>, s: &mut DagSession, lib: &Ready<'_>, lease: &Lease, reserve: usize,
    ) -> Result<(usize, usize)> {
        let mut replaced = 0;
        let groups = self.fill(bank, s, |s, section| {
            lease.before_program()?;
            if s.free_command_pages() <= reserve {
                return Ok(None);
            }
            let made = section.spare(s, lib)?;
            if s.free_command_pages() < reserve {
                if let Some(c) = made {
                    s.release(c.program)?;
                }
                return Ok(None);
            }
            if !section.reuse.is_empty() && made.is_some() {
                replaced += 1;
            }
            Ok(made)
        }, |s, c| Ok(s.release(c.program)?))?;
        Ok((groups, replaced))
    }
}

impl Plan {
    /// The command pages of its programs: one of each copy, and of a program its share of the pages
    /// its calls would take one by one. The windowed programs of the 27B, 67 to 76 such pages
    /// each, took 3, and twice the calls cannot take more than twice the pages. Its split programs
    /// (`half`), whose products wait for the last reader of their slot, took 3, 5, 8 and 10 for 48,
    /// 96, 144 and 192.
    // TODO(proof #1217): never below what the card takes for the same programs.
    pub(super) fn pages(&self) -> usize {
        const SHARE: usize = 25;
        const WAITING: usize = 18;
        self.0.jobs.values().map(|j| match j {
            Job::Copy(list) => list.len(),
            Job::Compute(s) => s.pages().div_ceil(if s.edges.is_empty() { SHARE } else { WAITING }),
        }).sum()
    }
    /// Takes out the programs no tile of the load runs: those of a verify width it does not have,
    /// unless a narrower width runs on them.
    // TODO(proof #1217): every width the load runs keeps its programs and its host's.
    pub(in super::super) fn trim(&mut self, verifies: impl Fn(u32) -> bool) {
        for t in [8, 16] {
            let used = [1, 8].iter().any(|&w| w != t && (w == 1 || verifies(w)) && self.0.forms.host(w) == t);
            if !verifies(t) && !used {
                self.split_off(t);
            }
        }
    }
    /// Takes out the programs that only tiles of `t` rows run.
    // TODO(proof #1217): every program is in one of the two plans, and every one a tile of
    // another width runs stays.
    pub(in super::super) fn split_off(&mut self, t: u32) -> Self {
        let (own, rest) = std::mem::take(&mut self.0.jobs).into_iter().partition(|(k, _)| k.width() == Some(t));
        self.0.jobs = rest;
        Self(Bank { jobs: own, census: BTreeMap::new(), ..self.0 })
    }
    /// Every program, for `step::identity`.
    #[cfg(test)]
    pub(super) fn print(&self, lib: &Library, out: &mut impl std::fmt::Write) -> Result<()> {
        write!(out, "{} {:?}", self.0.offset, self.0.forms)?;
        for (k, j) in &self.0.jobs {
            write!(out, "{k:?}")?;
            match j {
                Job::Copy(list) => write!(out, "{list:?}")?,
                Job::Compute(s) => s.print(lib, out)?,
            }
        }
        Ok(())
    }
    /// Every compute program with its key.
    #[cfg(test)]
    pub(super) fn sections(&self) -> impl Iterator<Item = (String, &Section)> {
        self.0.jobs.iter().filter_map(|(k, j)| match j {
            Job::Compute(s) => Some((format!("{k:?}"), s)),
            Job::Copy(_) => None,
        })
    }
    /// The B operands of every value product in the resident programs of `t`-row tiles: the columns
    /// of the value pages those programs read.
    #[cfg(test)]
    pub(in super::super) fn value_reads(&self, t: u32) -> Vec<(u64, u64)> {
        self.0
            .jobs
            .iter()
            .filter(|(k, _)| matches!(k, Key::Resident(_, w, _, _) if *w == t))
            .flat_map(|(_, j)| match j {
                Job::Compute(s) => s.calls.as_slice(),
                Job::Copy(_) => &[],
            })
            .filter_map(|c| match c {
                // (a value product sums over the keys)
                Call::Project(Operation::Fp32(g)) if u64::from(g.dimensions()[1]) == KV_CHUNK => Some(g.matrix_spans()[1]),
                _ => None,
            })
            .collect()
    }
    pub(in super::super) fn new(l: &Layout, slab: Span, lib: &mut Library, dir: &Path, sram: Option<Span>, forms: Forms) -> Result<Self> {
        Self::lower(l, slab, lib, dir, sram, forms, None)
    }

    pub(in super::super) fn lower(
        l: &Layout, slab: Span, lib: &mut Library, dir: &Path, sram: Option<Span>, forms: Forms, mut spare: Option<&mut ShortGroups>,
    ) -> Result<Self> {
        let field = l
            .fields
            .get("#attention")
            .ok_or("no long attention scratch")?;
        let area = area(l, slab)?;
        let a = l.attend();
        if !l.long()
            || field.offset < l.state_end
            || field.bytes != workspace(l.prompt_rows, l.step_rows, l.kv_rows(), &l.geom, a)
            || l.half_attention() && !halved(a.heads)
            || l.paired() && !pairs(a.heads)
        {
            return Err("invalid long context slab".into());
        }
        let groups = groups_of(l);
        let mut jobs = BTreeMap::new();
        for t in WIDTHS {
            // (a load that embeds texts decodes nothing)
            if t > l.prompt_rows.max(256) || (t < 64 && l.packs()) {
                continue;
            }
            let host = forms.host(t);
            if host != t {
                let x = Scratch::new(area, host, sram, groups, a)?;
                Self::hosted(l, slab, &x, t, host, &mut jobs)?;
                continue;
            }
            let mut x = Scratch::new(area, t, sram, groups, a)?;
            let resident = matches!(t, 1 | 8 | 16 | 256 | 512);
            // Every job of a 512-row tile, its folds included, agrees on
            // the layout of the statistics.
            let partial = shrinks(t) && a.numbers != Numbers::Bf16;
            // TODO(proof #1217): only the plain BF16 pipeline gains optional forms. No lookahead or compact statistics.
            let mut short = spare.as_deref_mut().filter(|_| shrinks(t) && a.numbers == Numbers::Bf16);
            if let Some(extra) = &mut short {
                extra.tails.resize_with(usize::try_from(groups)?, Vec::new);
            }
            x.compact = partial && compact(a, groups);
            if !resident {
                jobs.insert(Key::Group(t), x.group(t, N, lib, dir)?);
            }
            for g in 0..groups {
                if !resident {
                    jobs.insert(
                        Key::Append(t, g),
                        Job::copy(&[
                            (x.partial, part(x.values, groups, g)?),
                            (x.stats, part(x.sums, groups, g)?),
                        ])?,
                    );
                }
            }
            // the groups that have programs of fewer than their four pages
            let tails = if partial { forms.tails.min(groups) } else { 0 };
            if x.compact && tails < groups {
                return Err("compact attention statistics need every short group".into());
            }
            for chunks in 1..=groups * N {
                if chunks % N == 0 || chunks / N < tails {
                    jobs.insert(Key::Reduce(t, chunks), x.reduce(t, chunks, lib, dir)?);
                } else if let Some(extra) = &mut short {
                    let fold = lib.alternative(|lib| x.reduce(t, chunks, lib, dir))?;
                    extra.add(chunks / N, Key::Reduce(t, chunks), fold)?;
                }
            }
            // A paired tile's diagonal page goes to the fold's last slot,
            // which no page in place of any tile reaches: page N - 1 of the
            // last group is only ever a diagonal page.
            if x.compact && diagonal_pages() && l.paired() {
                let last = |all: Span| part(part(all, groups, groups - 1)?, N, N - 1);
                let (partial, stats) = (last(x.values)?, last(x.sums)?);
                for n in 0..u64::from(DIAGONAL_LIMIT) / 512 {
                    let u = u32::try_from(512 * (n + 1))?;
                    jobs.insert(Key::Diagonal(n), x.diagonal(u, partial, stats, lib, dir)?);
                }
            }
            let view = l.bind(slab, t, false)?;
            let other = l.bind(slab, t, true)?;
            for &layer in &l.geom.attention {
                let same = |x: Span, y: Span| -> Result<Span> { if x == y { Ok(x) } else { Err("attention parity mismatch".into()) } };
                let span = |key: &str, n: u64| -> Result<Span> {
                    let name = format!("L{layer}_{key}");
                    same(view.part(&name, n)?, other.part(&name, n)?)
                };
                // (a load without steps of this width may still run a narrower one on its programs,
                // which has copies of its own)
                if t >= 64 || t <= l.step_rows {
                    jobs.insert(Key::Query(layer, t), Job::copy(&[(span("qb", x.query.bytes())?, x.query)])?);
                    jobs.insert(Key::Answer(layer, t), Job::copy(&[(x.answer, span("ao", x.answer.bytes())?)])?);
                }
                // Paired tiles with glue carry their query and fold inside
                // their own sections.
                if t == 512 && l.paired() && !tall_glue() {
                    let mut late = l.bind(slab, t, true)?;
                    late.pair = true;
                    let name = |key: &str| format!("L{layer}_{key}");
                    let qb = late.part(&name("qb"), x.query.bytes())?;
                    let ao = late.part(&name("ao"), x.answer.bytes())?;
                    if qb.address() == view.part(&name("qb"), 1)?.address()
                        || ao.address() == view.part(&name("ao"), 1)?.address()
                    {
                        return Err("late attention shares the first tile's views".into());
                    }
                    jobs.insert(Key::LateQuery(layer), Job::copy(&[(qb, x.query)])?);
                    jobs.insert(Key::LateAnswer(layer), Job::copy(&[(x.answer, ao)])?);
                }
                let [key, value] = caches(&view, layer)?;
                let [k, v] = caches(&other, layer)?;
                let (key, value) = (same(key, k)?, same(value, v)?);
                if resident {
                    let ahead = partial && qk_ahead();
                    for g in 0..groups {
                        // TODO(proof #1217): each in-place job reads
                        // the current layer, group and relative cursor only.
                        // Its writes occupy one disjoint slot of the fold.
                        let group = Scratch {
                            cursor: part(x.cursors, groups, g)?,
                            k: part(key, groups, g)?,
                            v: part(value, groups, g)?,
                            partial: part(x.values, groups, g)?,
                            stats: part(x.sums, groups, g)?,
                            next_k: (ahead && g + 1 < groups)
                                .then(|| part(key, groups, g + 1))
                                .transpose()?,
                            ahead: ahead && g > 0,
                            ..x
                        };
                        if let Some(extra) = &mut short {
                            if let Some(area) = extra.area.filter(|_| g + 1 < groups) {
                                let section = lib.alternative(|lib| group.pipeline(area, lib, dir))?;
                                extra.full.insert((g, layer), section);
                            }
                            for pages in 1..N {
                                let job = lib.alternative(|lib| group.group(t, pages, lib, dir))?;
                                extra.add(g, Key::Resident(layer, t, g, pages), job)?;
                            }
                        }
                        for pages in if g < tails { 1..=N } else { N..=N } {
                            jobs.insert(Key::Resident(layer, t, g, pages), group.group(t, pages, lib, dir)?);
                        }
                    }
                } else if t == 64 {
                    // Cursors and KV slots have a width-independent base.
                    for g in 0..groups {
                        jobs.insert(
                            Key::Load(layer, g),
                            Job::copy(&[
                                (part(key, groups, g)?, x.k),
                                (part(value, groups, g)?, x.v),
                                (part(x.cursors, groups, g)?, x.cursor),
                            ])?,
                        );
                    }
                }
            }
        }
        Ok(Self(Bank {
            jobs,
            census: BTreeMap::new(),
            offset: field.offset,
            grid: grid(l.kv_rows()),
            forms,
        }))
    }

    /// A tile of `t` rows on the programs of its host `x`, `host` rows wide: its queries go in,
    /// and its answers out, by one copy each of its rows of every query head. No row of an attention
    /// tile reads another, so the host's rows past the tile keep what they held and are not read.
    // TODO(proof #1217): a hosted tile fills its own query rows and reads its own answer
    // rows, the first of its host's in every query head.
    fn hosted(l: &Layout, slab: Span, x: &Scratch, t: u32, host: u32, jobs: &mut BTreeMap<Key, Job>) -> Result<()> {
        let own = u64::from(host / t);
        let (view, other) = (l.bind(slab, t, false)?, l.bind(slab, t, true)?);
        let Heads { kv, queries, width } = x.attend.heads;
        let (all, wide, kind) = ((kv * queries) as u32, width as u32, x.attend.numbers.query());
        let row = wide * kind.bytes() as u32;
        for &layer in &l.geom.attention {
            let span = |key: &str, n: u64| -> Result<Span> {
                let name = format!("L{layer}_{key}");
                let a = view.part(&name, n)?;
                if other.part(&name, n)? != a {
                    return Err("attention parity mismatch".into());
                }
                Ok(a)
            };
            jobs.insert(Key::Query(layer, t), Job::heads(span("qb", x.query.bytes() / own)?, x.query, all, t * row, [t * row, host * row], kind)?);
            jobs.insert(Key::Answer(layer, t), Job::heads(x.answer, span("ao", x.answer.bytes() / own)?, all, t * 4 * wide, [host * 4 * wide, t * 4 * wide], Element::F32)?);
        }
        Ok(())
    }

    pub(in super::super) fn prepare(
        self,
        s: &mut DagSession,
        lib: &Ready<'_>,
        lease: &Lease,
    ) -> Result<Bank<Compiled>> {
        let mut jobs = BTreeMap::new();
        let mut census = BTreeMap::new();
        for (k, v) in self.0.jobs {
            lease.before_program()?;
            let calls = match &v {
                Job::Compute(s) => s.calls.len(),
                Job::Copy(list) => list.len(),
            };
            let mut c = v
                .prepare(s, lib)
                .map_err(|e| format!("paged attention {k:?}: {e}"))?;
            c.name = format!("{k:?}").replace(' ', "");
            let n: &mut [usize; 3] = census.entry(k.kind()).or_default();
            *n = [n[0] + 1, n[1] + calls, n[2] + c.program.command_pages()];
            jobs.insert(k, c);
        }
        Ok(Bank {
            jobs,
            census,
            offset: self.0.offset,
            grid: self.0.grid,
            forms: self.0.forms,
        })
    }
}

// TODO(proof #1217): the last group may include future pages.
// Its signed relative cursor masks them, including a boundary inside a
// verify step. No program can read a group beyond the last cache page.
fn count(grid: PageGrid, pos: u32, t: u32) -> Result<u64> {
    if !WIDTHS.contains(&t) {
        return Err("invalid paged attention cursor".into());
    }
    grid.active_groups(pos, t)
}

// Pages that hold at least one key visible to some row of the tile.
fn reach(grid: PageGrid, pos: u32, t: u32) -> Result<u64> {
    if !WIDTHS.contains(&t) {
        return Err("invalid paged attention cursor".into());
    }
    grid.reach(pos, t)
}

impl Bank<Compiled> {
    /// Programs, calls and command pages of each kind of prepared program.
    pub(in super::super) fn census(&self) -> &BTreeMap<String, [usize; 3]> {
        &self.census
    }
    /// Takes in the programs of another plan of the same layout.
    pub(in super::super) fn extend(&mut self, other: Self) {
        self.jobs.extend(other.jobs);
        self.census.extend(other.census);
    }
    /// The pages whose keys `t` rows from `pos` on see.
    pub(in super::super) fn reached(&self, pos: u32, t: u32) -> Result<u32> {
        Ok(reach(self.grid, pos, t)?.try_into()?)
    }
    /// The group cursors of a tile.
    pub(in super::super) fn cursors(&self, s: &mut DagSession, slab: ResidentBuffer, pos: u32, t: u32) -> Result<()> {
        let groups = count(self.grid, pos, t)?;
        let mut data = vec![0u8; (groups * LINE) as usize];
        self.grid.write_group_cursors(pos, groups, LINE as usize, &mut data);
        s.upload_range(slab, self.offset, &data)
    }
}

impl<T> Bank<T> {
    /// The attention programs of one layer. With `glue`, a paired 512-row
    /// tile's own sections carry its query and fold, so only the resident
    /// page programs run here.
    pub(in super::super) fn visit(
        &self,
        layer: usize,
        pos: u32,
        t: u32,
        late: bool,
        glue: bool,
        mut run: impl FnMut(&T) -> Result<()>,
    ) -> Result<()> {
        if (late || glue) && t != 512 {
            return Err("late attention needs a 512-row tile".into());
        }
        // The groups its own rows reach, whichever width runs them.
        let groups = count(self.grid, pos, t)?;
        let own = t;
        let t = self.forms.host(own);
        // The last group's pages before the first one no row reaches. Keep
        // all four, masked, if that width has no shorter program.
        let reached = reach(self.grid, pos, own)? - (groups - 1) * N;
        let last = if self
            .jobs
            .contains_key(&Key::Resident(layer, t, groups - 1, reached))
        {
            reached
        } else {
            N
        };
        let mut issue = |k| {
            run(self
                .jobs
                .get(&k)
                .ok_or("missing prepared attention group")?)
        };
        // With staged diagonal pages, the last group computes the pages
        // before its diagonal one in place, then the staged page follows.
        let diagonal = glue
            && self.jobs.contains_key(&Key::Diagonal(0))
            && u64::from(pos) % KV_CHUNK < u64::from(DIAGONAL_LIMIT);
        if !glue {
            issue(if late {
                Key::LateQuery(layer)
            } else {
                Key::Query(layer, own)
            })?;
        }
        for g in 0..groups {
            if matches!(t, 1 | 8 | 16 | 256 | 512) {
                let pages = if g + 1 == groups { last - u64::from(diagonal) } else { N };
                if pages > 0 {
                    issue(Key::Resident(layer, t, g, pages))?;
                }
                continue;
            }
            issue(Key::Load(layer, g))?;
            issue(Key::Group(t))?;
            issue(Key::Append(t, g))?;
        }
        if diagonal {
            issue(Key::Diagonal(u64::from(pos) % KV_CHUNK / 512))?;
        }
        if glue {
            return Ok(());
        }
        let folded = if matches!(t, 1 | 8 | 16 | 256 | 512) {
            (groups - 1) * N + last
        } else {
            groups * N
        };
        issue(Key::Reduce(t, folded))?;
        issue(if late {
            Key::LateAnswer(layer)
        } else {
            Key::Answer(layer, own)
        })
    }
}

impl Bank<Compiled> {
    pub(in super::super) fn verify(&self, s: &mut DagSession, lease: &Lease) -> Result<()> {
        for c in self.jobs.values() {
            lease.before_program()?;
            s.verify_program(&c.program)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const fn attend(heads: Heads, numbers: Numbers) -> Attend {
        Attend { heads, numbers, single: false }
    }
    const BF16: Attend = attend(WIDE, Numbers::Bf16);
    // The 262,144-position grid: 16 groups.
    const LONG: u64 = crate::engine::qwen3::direct::LONG;
    const GROUPS: u64 = LONG / ROWS;
    const GRID: PageGrid = grid(LONG);
    fn count(pos: u32, t: u32) -> Result<u64> {
        super::count(GRID, pos, t)
    }
    fn reach(pos: u32, t: u32) -> Result<u64> {
        super::reach(GRID, pos, t)
    }
    fn short_plan(l: &Layout) -> Result<(Bank<Job>, ShortGroups, Library)> {
        let slab = g2cf_exec::arena::Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        let mut lib = Library::unread();
        let mut short = ShortGroups::default();
        let plan = Plan::lower(l, slab, &mut lib, "".as_ref(), None, Forms::NONE, Some(&mut short))?;
        Ok((plan.0, short, lib))
    }

    #[test]
    fn traced_loads_keep_the_full_programs_and_the_command_suffix() {
        let reset = crate::engine::qwen3::direct::clear::LONG_TILE;
        let bytes = Slots::bytes(HEAD_PARTS, 2).unwrap();
        let room = reset + bytes;
        assert_eq!(ShortGroups::pipeline_bytes(room, reset, 0), Some(bytes));
        assert_eq!(ShortGroups::pipeline_bytes(room - 1, reset, 0), None);
        assert_eq!(ShortGroups::pipeline_bytes(0, reset, 0), None);
        for marks in [1, 1024] {
            assert_eq!(ShortGroups::pipeline_bytes(u64::MAX, reset, marks), None);
        }
    }

    #[test]
    fn full_bf16_pipeline_uses_two_places_and_keeps_later_groups_on_shortage() -> Result<()> {
        use crate::engine::qwen3::direct::{program_context, seed_graphs, tests as models};
        use g2cf_exec::arena::Arena;
        let ctx = 3 * GROUP_ROWS;
        let gs = seed_graphs(&models::model_35b(false), program_context(ctx));
        let l = Layout::plan_seed_ctx(&gs, true, ctx, false)?;
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        let bytes = Slots::bytes(HEAD_PARTS, 2).unwrap();
        let area = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?.backing().subspan(0, bytes)?;
        let mut lib = Library::unread();
        let mut short = ShortGroups { area: Some(area), ..ShortGroups::default() };
        let Plan(mut bank) = Plan::lower(&l, slab, &mut lib, "".as_ref(), None, Forms::NONE, Some(&mut short))?;
        assert_eq!(short.full.len(), 2 * l.geom.attention.len());
        let layer = l.geom.attention[0];
        let first = &short.full[&(0, layer)];
        let heads = l.attend().rows(1);
        let units = (N * heads) as usize;
        assert_eq!(first.calls.len(), 3 * units);
        assert_eq!(first.reuse, [area]);
        assert_eq!(first.edges.len(), 2 * (units - 2));
        let mut staged = 0;
        let count = short.fill(&mut bank, &mut staged, |n, s| {
            if !s.reuse.is_empty() {
                if *n != 0 { return Ok(None); }
                *n += 1;
            }
            Ok(Some(Job::Compute(s)))
        }, |_, old| {
            let Job::Compute(old) = old else { unreachable!() };
            assert_eq!(old.name, "paged T512 P4");
            Ok(())
        })?;
        assert_eq!((count, staged), (3, 1));
        let mut seen = Vec::new();
        bank.visit(layer, 2 * GROUP_ROWS as u32, 512, false, false, |job| {
            if let Job::Compute(s) = job { seen.push(s.name.clone()); }
            Ok(())
        })?;
        assert_eq!(seen, ["SRAM T512 P4", "paged T512 P4", "paged T512 P1", "reduce T512 C9"]);
        Ok(())
    }

    // The same resident sections and chronological fold as the full group after
    // removing the pages no query can see. Exercise all three head geometries.
    #[test]
    fn bf16_short_groups_keep_the_visible_products_and_fold_order() -> Result<()> {
        use crate::engine::qwen3::direct::{program_context, seed_graphs, tests as models};
        let ctx = 2 * GROUP_ROWS;
        for model in [models::model_8b().0, models::model(false).0, models::model_35b(false)] {
            let gs = seed_graphs(&model, program_context(ctx));
            let l = Layout::plan_seed_ctx(&gs, true, ctx, false)?;
            let (mut bank, short, lib) = short_plan(&l)?;
            let filled = short.fill(&mut bank, &mut (), |_, s| Ok(Some(Job::Compute(s))), |_, _| unreachable!())?;
            assert_eq!(filled, 2);
            let layer = l.geom.attention[0];
            for n in 1..=2 * N {
                let g = (n - 1) / N;
                let pages = n - g * N;
                let mut seen = Vec::new();
                bank.visit(layer, (n * KV_CHUNK - 512) as u32, 512, false, false, |job| {
                    if let Job::Compute(s) = job {
                        seen.push(s.name.clone());
                    }
                    Ok(())
                })?;
                let mut expected = vec!["paged T512 P4".to_string(); g as usize];
                expected.extend([format!("paged T512 P{pages}"), format!("reduce T512 C{n}")]);
                assert_eq!(seen, expected);
                let Job::Compute(fold) = &bank.jobs[&Key::Reduce(512, n)] else { unreachable!() };
                let [Call::Kernel(slot, io)] = fold.calls.as_slice() else { unreachable!() };
                assert_eq!(lib.texts.programs[*slot].sig.scalars, &[n as u32]);
                let Job::Compute(full) = &bank.jobs[&Key::Reduce(512, 2 * N)] else { unreachable!() };
                let [Call::Kernel(_, all)] = full.calls.as_slice() else { unreachable!() };
                assert_eq!(io[2], all[2]);
                for (a, b) in io[..2].iter().zip(all) {
                    assert_eq!(a.buffer.address(), b.buffer.address());
                    assert_eq!(a.buffer.bytes() * 2 * N, b.buffer.bytes() * n);
                }
                for &layer in &l.geom.attention {
                    let section = |k| match &bank.jobs[&Key::Resident(layer, 512, g, k)] {
                        Job::Compute(s) => s,
                        _ => unreachable!(),
                    };
                    let mut prefix = section(N).moved(Ok)?;
                    // QK and softmax for each page, then the PV products in the same order.
                    let products = (prefix.calls.len() / N as usize - 1) / 2;
                    let values = (products + 1) * N as usize;
                    prefix.calls.truncate(values + products * pages as usize);
                    prefix.calls.drain((products + 1) * pages as usize..values);
                    prefix.name = section(pages).name.clone();
                    assert!(section(pages).identical(&prefix));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn bf16_short_groups_roll_back_incomplete_sets_and_keep_the_full_fallback() -> Result<()> {
        use crate::engine::qwen3::direct::{program_context, seed_graphs, tests as models};
        let ctx = 2 * GROUP_ROWS;
        let gs = seed_graphs(&models::model_8b().0, program_context(ctx));
        let l = Layout::plan_seed_ctx(&gs, true, ctx, false)?;
        let per_group = (l.geom.attention.len() + 1) * (N as usize - 1);
        for capacity in [0, per_group - 1, per_group, 2 * per_group - 1] {
            let (mut bank, short, _) = short_plan(&l)?;
            let initial = bank.jobs.len();
            let mut free = capacity;
            let groups = short.fill(&mut bank, &mut free, |free, s| {
                Ok(free.checked_sub(1).map(|n| { *free = n; Job::Compute(s) }))
            }, |free, _| { *free += 1; Ok(()) })?;
            assert_eq!((groups, free), (capacity / per_group, capacity % per_group));
            assert_eq!(bank.jobs.len(), initial + groups * per_group);
            for g in 0..2 {
                let mut seen = Vec::new();
                bank.visit(0, (g * GROUP_ROWS) as u32, 512, false, false, |job| {
                    if let Job::Compute(s) = job { seen.push(s.name.clone()); }
                    Ok(())
                })?;
                let tail = if g < groups as u64 { 1 } else { N };
                assert_eq!(seen[g as usize], format!("paged T512 P{tail}"));
                assert_eq!(seen.last().unwrap(), &format!("reduce T512 C{}", g * N + tail));
            }
        }
        Ok(())
    }

    /// A group that ends early gives back every program it made, also behind one that fails, and tells each error.
    #[test]
    fn an_incomplete_group_gives_back_all_it_made() -> Result<()> {
        use crate::engine::qwen3::direct::{program_context, seed_graphs, tests as models};
        let gs = seed_graphs(&models::model_8b().0, program_context(2 * GROUP_ROWS));
        let l = Layout::plan_seed_ctx(&gs, true, 2 * GROUP_ROWS, false)?;
        const SHORT: &str = "invalid section";
        for (broken, busy, told) in [
            (false, false, Ok(0)),
            (false, true, Err("2 busy; then 1 busy; then 0 busy".to_owned())),
            (true, false, Err(SHORT.to_owned())),
            (true, true, Err(format!("{SHORT} (also failed, release what was prepared: 2 busy; then 1 busy; then 0 busy)"))),
        ] {
            let (Bank { census, offset, grid, forms, .. }, short, _) = short_plan(&l)?;
            let (mut bank, mut state) = (Bank { jobs: BTreeMap::new(), census, offset, grid, forms }, (0, vec![]));
            let filled = short.fill(&mut bank, &mut state, |(made, _), _| {
                if *made == 3 {
                    return if broken { Err(SHORT.into()) } else { Ok(None) };
                }
                *made += 1;
                Ok(Some(*made - 1))
            }, |(_, gave), p: i32| {
                gave.push(p);
                if busy { Err(format!("{p} busy").into()) } else { Ok(()) }
            });
            assert_eq!(filled.map_err(|e| e.to_string()), told);
            assert_eq!(state.1, [2, 1, 0]);
            assert!(bank.jobs.is_empty());
        }
        Ok(())
    }

    // The compact statistics hold a fold weight per page in VLM: no layout of more pages than
    // they hold uses them, whatever its numbers.
    #[test]
    fn no_compact_fold_past_its_pages() {
        let limit = crate::engine::qwen3::DIRECT_COMPACT_PAGES / N;
        for groups in [1, limit, limit + 1, 61, 256] {
            for numbers in [Numbers::Values8, Numbers::Fp8] {
                assert_eq!(compact(attend(WIDE, numbers), groups), cstat() && groups <= limit, "{groups}");
                assert!(!compact(attend(NARROW, numbers), groups));
            }
            assert!(!compact(BF16, groups));
        }
    }
    #[test]
    fn covers_every_page_boundary_without_overlap() -> Result<()> {
        for t in WIDTHS {
            for group in 1..=GROUPS {
                let end = (group * ROWS) as u32;
                assert_eq!(count(end - t, t)?, group);
                if group == GROUPS {
                    assert!(count(end - t + 1, t).is_err());
                } else {
                    assert_eq!(count(end - t + 1, t)?, group + 1);
                }
            }
            assert!(required(t.into(), GROUPS, BF16) <= bytes(512, LONG, BF16));
            assert_eq!(required(t.into(), GROUPS, BF16) <= bytes(256, LONG, BF16), t <= 256);
        }
        assert!(count(0, 2).is_err());
        assert!(count(u32::MAX, 1).is_err());
        // a smaller grid ends at its own last group, and its workspace shrinks with it
        let small = grid(2 * ROWS);
        assert_eq!(super::count(small, (2 * ROWS - 1) as u32, 1)?, 2);
        assert!(super::count(small, (2 * ROWS) as u32, 1).is_err());
        assert!(bytes(512, 2 * ROWS, BF16) < bytes(512, LONG, BF16));
        assert_eq!(bytes(512, LONG, BF16) - bytes(512, 2 * ROWS, BF16), required(512, 16, BF16) - required(512, 2, BF16));
        Ok(())
    }

    // A workspace of fewer groups holds one cursor line and one fold slot per group, ends exactly
    // at its size, and refuses an area of another grid.
    #[test]
    fn a_smaller_grid_has_a_workspace_of_its_own_groups() -> Result<()> {
        use g2cf_exec::arena::Arena;
        for groups in [1, 2, 8, 16] {
            let rows = groups * ROWS;
            let area = Arena::hbm(0x1001_6000_8000_0000, bytes(512, rows, BF16))?.backing();
            for t in WIDTHS {
                let x = Scratch::new(area, t, None, groups, BF16)?;
                assert_eq!(x.cursors.bytes(), groups * LINE);
                assert_eq!(x.cursor.address(), x.cursors.address() + groups * LINE, "the line after the cursors");
                assert_eq!(x.values.bytes(), groups * x.partial.bytes(), "one fold slot per group");
                assert_eq!(x.sums.bytes(), groups * x.stats.bytes());
            }
            assert!(Scratch::new(area, 1, None, 0, BF16).is_err());
            // The widest step fills the area, so one more group has no room.
            assert!(Scratch::new(area, 512, None, groups + 1, BF16).is_err());
        }
        Ok(())
    }

    #[test]
    fn last_group_reaches_only_visible_pages() -> Result<()> {
        let page = KV_CHUNK as u32;
        for (pos, t, pages) in [
            (0, 512, 1),
            (page - 512, 512, 1),
            (page, 512, 2),
            (6144, 512, 2),
            (3 * page + 3584, 512, 4),
            (4 * page, 512, 5),
            (4 * page - 256, 256, 4),
            (4 * page - 1, 1, 4),
            (4 * page, 1, 5),
        ] {
            assert_eq!(reach(pos, t)?, pages, "{pos}+{t}");
            let groups = count(pos, t)?;
            let last = pages - (groups - 1) * N;
            assert!((1..=N).contains(&last));
        }
        // Every tile of every width folds a nonempty, in-bounds prefix.
        for t in WIDTHS {
            for pos in (0..(LONG as u32 - t)).step_by(509) {
                let pages = reach(pos, t)?;
                assert!((1..=GROUPS * N).contains(&pages));
                assert_eq!(count(pos, t)?, pages.div_ceil(N));
            }
        }
        Ok(())
    }
}

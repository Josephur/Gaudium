//! Long attention with bounded command storage. The original one-page
//! section serves the first 4K positions. Beyond that point each layer
//! shares a four-page QK/softmax/PV program. Only active groups run.
//! A prompt tile's last group computes only the pages its rows reach.
//! Per-page sums, maxima and unnormalised values are folded once in
//! chronological order using the original attention reduction.
use super::*;
use crate::engine::direct_pages::grid::{opt_out, part, PageGrid, RetainedTracker};
use crate::engine::qwen3::direct::{
    commands::Forms,
    geometry::{Geometry, Heads},
    layout::{Layout, Views},
    KV_CHUNK,
};
use crate::engine::qwen4::direct::device::Lease;
use g2cf_exec::packets::dag::EdmaTransfer;
use g2cf_exec::runtime::dag::ResidentBuffer;
use std::sync::OnceLock;

mod half;
const N: u64 = 4;
/// The fewest rows of a score product read in blocks of rows (`Fp32Gemm::with_row_block`).
const ROW_BLOCK: u32 = 96;
/// K/V heads of the paired 512-row tiles, of 256 channels with six query heads each. The plain
/// pipeline takes any [`Heads`].
const HEADS: u64 = 4;
const WIDE: Heads = Heads { kv: HEADS, queries: 6, width: 256 };
/// The other heads of the halved pipeline (`half`): eight of 128 channels with four query heads each.
const NARROW: Heads = Heads { kv: 8, queries: 4, width: 128 };
/// Whether the halved pipeline has kernels for heads of these sizes.
pub(in super::super) fn halved(heads: Heads) -> bool {
    [WIDE, NARROW].contains(&heads)
}
/// Whether two 512-row tiles over heads of these sizes run one layer apart, with the compact
/// statistics and the staged diagonal page, whose kernels are built for them.
pub(in super::super) fn pairs(heads: Heads) -> bool {
    heads == WIDE
}
/// Rows of one group of paged attention: `N` pages of 4,096 keys.
pub(in super::super) const GROUP_ROWS: u64 = KV_CHUNK * N;
const ROWS: u64 = GROUP_ROWS;
/// Bytes of one group of a BF16 K or V cache.
const fn bank16(h: Heads) -> u64 {
    ROWS * h.kv * h.width * 2
}
/// Bytes of one group of a layer's K or V cache.
fn bank(l: &Layout) -> u64 {
    ROWS * l.kv_row()
}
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
// TODO(rusty-bends-overhaul): the workspace of `groups` groups holds every group's cursor line and
// fold slot once, and the 262,144-position layout keeps its 16-group extent.
const fn required(t: u64, groups: u64, h: Heads) -> u64 {
    let [query, out, score, stats] = extents(t, h);
    (groups + 1) * LINE
        + bank16(h) * 2
        + query
        + out
        + score
        + score / 2
        + (groups + 1) * N * (out + stats)
}
/// Bytes of the queries (BF16), the answer, one group's FP32 scores and one page's statistics (a
/// maximum and a sum of 64 lanes each) of a tile of `t` rows.
const fn extents(t: u64, h: Heads) -> [u64; 4] {
    let rows = h.kv * h.queries * t;
    [rows * h.width * 2, rows * h.width * 4, rows * KV_CHUNK * N * 4, rows * 2 * 64 * 4]
}
const _: () = {
    // (as the sizes of the 256-channel heads were first written)
    let [query, out, score, stats] = extents(512, WIDE);
    assert!(query == out / 2 && stats == out / 2 && out == 256 * 6 * 512 * 4 * 4 && score == 4096 * 6 * 512 * 4 * 4 * 4);
};
/// One FP8 probability unit of the 512-row prompt tile: the query heads of one K/V head, 512 rows
/// each, by one 4096-key page. BF16 scores of half those heads take the same bytes.
const fn prob_slot(h: Heads) -> u64 {
    h.queries * 512 * KV_CHUNK
}
/// Two probability (or score) slots in SRAM for the 512-row pipeline.
pub(in super::super) const fn prob_sram(h: Heads) -> u64 {
    2 * prob_slot(h)
}
/// Keep the 512-row tile's probabilities in two alternating SRAM slots
/// instead of HBM (GAUDIUM_DIRECT_SRAM_PROB=0 opts out). The stored values
/// are unchanged; only their location and the slot reuse order differ.
pub(in super::super) fn sram_prob() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    opt_out(&ON, "GAUDIUM_DIRECT_SRAM_PROB")
}
/// Use the two SRAM slots of the 512-row pipeline for scores instead of
/// probabilities (GAUDIUM_DIRECT_SRAM_SCORES=0 opts out). Each head's two
/// score products of half its query heads run back to back into the two
/// slots, each half's softmax writes its probabilities to HBM, and one
/// value product per head follows. Scores no longer make a round trip
/// through HBM. Rows are independent in every product and kernel, so each
/// stored value is the one the whole-head pipeline stores.
pub(in super::super) fn sram_scores() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    opt_out(&ON, "GAUDIUM_DIRECT_SRAM_SCORES")
}
/// Command pages of an FP8 load beyond the measured total it had before the score halves.
pub(in super::super) const SPLIT_PAGES: usize = 512;
/// Retained FP8 copy of one attention layer's V cache of `kv_rows` rows (V / 2, in the PV row
/// order) for the 512-row pipeline.
const fn values8_layer(kv_rows: u64, h: Heads) -> u64 {
    kv_rows * h.kv * h.width
}
/// The retained FP8 values of attention layer `layer` in those of all of them.
// TODO(rusty-bends-overhaul): every attention layer of a model has a part of its own.
fn values8_of(l: &Layout, all: Span, layer: usize) -> Result<Span> {
    let at = l.geom.attention.iter().position(|&i| i == layer).ok_or("retained values of a layer without attention")?;
    part(all, l.geom.attention.len() as u64, at as u64)
}
/// Keep an FP8 copy of every attention layer's V cache for 512-row prompt
/// tiles (GAUDIUM_DIRECT_FP8_VALUES=0 opts out). Each tile converts only
/// the pages it changed, instead of every program converting its pages.
pub(in super::super) fn fp8_values() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    opt_out(&ON, "GAUDIUM_DIRECT_FP8_VALUES")
}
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
/// HBM for the retained FP8 values of a layout (zero without 512-row tiles, and with FP8 K/V,
/// whose V cache holds those values itself).
pub(in super::super) fn values8_bytes(l: &Layout) -> u64 {
    if l.long() && l.tall() && fp8_values() && l.copies_values() {
        l.geom.attention.len() as u64 * values8_layer(l.kv_rows(), l.geom.heads())
    } else {
        0
    }
}
/// The page that holds a 512-row tile starting at `pos`.
#[allow(dead_code)]
pub(in super::super) fn page_of(pos: u32) -> u32 {
    pos / KV_CHUNK as u32
}
/// Each 512-row tile converts only its own rows of the retained FP8 values,
/// and a page's other rows once, when the first tile reaches the page,
/// instead of its whole page every time (GAUDIUM_DIRECT_VALUE_ROWS=0 opts
/// out). Every row a tile reads holds the same converted value either way.
/// A page's rows past the tiles hold the conversion of the cache rows that
/// the request has not written yet, which do not change until a tile writes
/// and converts them, and every reader masks them.
pub(in super::super) fn value_rows() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    opt_out(&ON, "GAUDIUM_DIRECT_VALUE_ROWS")
}
/// The conversions of one request's retained FP8 values.
#[derive(Clone, Copy, Debug, Default)]
pub(in super::super) struct Values8(RetainedTracker);
impl Values8 {
    /// The ranges two paired 512-row tiles at `pos` convert after their own
    /// key and value writes, in the units of the conversion kernel. Pages
    /// of the first tile's range are also in the second's.
    pub(in super::super) fn pair(&mut self, pos: u32) -> [(u32, u32); 2] {
        self.0.pair(pos, 512, KV_CHUNK as u32, value_rows())
    }
    /// The range one unpaired 512-row tile at `pos` converts.
    pub(in super::super) fn single(&mut self, pos: u32) -> (u32, u32) {
        self.0.single(pos, 512, KV_CHUNK as u32, value_rows())
    }
}
/// The conversion of a layer's retained FP8 values from a range in the
/// line after the group cursors: slot `slot` of the row ranges, or the one
/// page range that both paired tiles read.
fn convert(lib: &mut Library, dir: &Path, h: Heads, value: Span, line: Span, slot: u32, v8: Span) -> Result<Call> {
    if h != WIDE {
        // (the kernels are the same; the listed contracts hold four heads)
        let [width, kv] = [h.width, h.kv].map(|n| n as u32);
        let cache = [width, KV_CHUNK as u32, u32::try_from(v8.bytes() / (h.width * KV_CHUNK))?];
        let (id, params, words) = if value_rows() { ("gaudium_attn_vnat8r", vec![kv, slot], 4) } else { ("gaudium_attn_vnat8p", vec![kv], 2) };
        return Scratch::shaped(lib, dir, id, &params, &[
            (Operand::Input(Element::Bf16), &cache, value),
            (Operand::Input(Element::I32), &[words], line.subspan(0, 4 * u64::from(words))?),
            (Operand::Output(Element::Fp8_143), &cache, v8),
        ]);
    }
    if value_rows() {
        Scratch::kernel(lib, dir, "gaudium_attn_vnat8r", &[slot], &[value, line.subspan(0, 16)?, v8])
    } else {
        Scratch::kernel(lib, dir, "gaudium_attn_vnat8p", &[], &[value, line.subspan(0, 8)?, v8])
    }
}
/// Issue each paired 512-row tile's query scaling and page conversion at
/// the end of the section that writes its keys and values, and its fold
/// at the start of the section that reads the layer's output, instead of
/// in programs of their own (GAUDIUM_DIRECT_TALL_GLUE=0 opts out). The
/// same kernels compute the same values from the same inputs; the fold
/// writes the layer's output directly instead of through a copy.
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
/// Each paired 512-row tile's query work copies the keys and retained FP8
/// values of its diagonal page that any of its rows sees to one fixed
/// place, and one of eight layer-independent programs computes that page
/// over those keys only, instead of the whole page in place
/// (GAUDIUM_DIRECT_DIAGONAL=0 opts out). The keys it skips are the masked
/// ones: their scores never reach a probability, their products add only
/// zeros, and the fold reads the page's slot in the same order.
pub(in super::super) fn diagonal_pages(kv8: bool) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    tall_glue() && cstat(kv8) && opt_out(&ON, "GAUDIUM_DIRECT_DIAGONAL")
}
/// Only a tile that starts fewer than this many keys into its diagonal
/// page stages it. Past this, a tile that also reads earlier pages finishes
/// its whole diagonal page in place sooner than the staged program does.
const DIAGONAL_LIMIT: u32 = 2048;
/// The attention prep of each paired 512-row tile also scales its queries
/// and stores them in the attention workspace, instead of a separate pass
/// reading its own query copy after it (GAUDIUM_DIRECT_QUERY_FUSE=0 opts
/// out). The prep rounds each query to BF16 and then applies the separate
/// pass's F32 multiply and rounding, so the stored queries are identical.
pub(in super::super) fn fused_query() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    opt_out(&ON, "GAUDIUM_DIRECT_QUERY_FUSE")
}
/// The split 512-row pipeline stores compact softmax statistics: the
/// maximum of each 64-row block in one vector and its sums in two, instead
/// of one vector of each per row (GAUDIUM_DIRECT_CSTAT=0 opts out). Both
/// of its folds read only those, in the plain fold's order of operations
/// for every lane, so the output is bit-identical for every score that is
/// not NaN. It needs FP8 values that outlast a program: the retained ones, or those of FP8 K/V.
pub(in super::super) fn cstat(kv8: bool) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    opt_out(&ON, "GAUDIUM_DIRECT_CSTAT") && sram_scores() && sram_prob() && (kv8 || fp8_values())
}
/// Whether the 512-row jobs of `groups` groups with these SRAM slots and retained values use the
/// split pipeline with compact statistics: only while its fold holds a weight for every page.
// TODO(rusty-bends-overhaul): no compact fold is built for more pages than its VLM weights hold.
fn compact(h: Heads, sram: Option<Span>, values8: bool, kv8: bool, groups: u64) -> bool {
    cstat(kv8)
        && pairs(h)
        && sram.is_some()
        && (values8 || kv8)
        && groups * N <= crate::engine::qwen3::DIRECT_COMPACT_PAGES
}
/// The queries of the attention workspace of a long layout with 512-row
/// prompt tiles. Both paired tiles' sections use them in turn.
pub(in super::super) fn query(l: &Layout, slab: Span) -> Result<Span> {
    let field = l
        .fields
        .get("#attention")
        .ok_or("no long attention scratch")?;
    Ok(Scratch::new(slab.subspan(field.offset, field.bytes)?, 512, None, groups_of(l), l.geom.heads())?.query)
}
/// The calls one paired 512-row tile adds around an attention layer's
/// pages, each with its list estimate in tenths of a microsecond.
pub(in super::super) struct Glue {
    /// After the layer's key and value writes.
    pub(super) query: Vec<(Call, u32)>,
    /// Before the first reader of the layer's output.
    pub(super) fold: Vec<(Call, u32)>,
}
// Measured: about 9 us to scale one tile's queries, 10 us per converted
// page, and 35 us plus 11 us per page for the fold. One estimate serves
// every position: 220 us (about 17 pages) ran best at 8K, 32K and 128K.
// The cursors are one scalar pass of a few hundred cycles.
const QUERY_COST: u32 = 90;
const CURSOR_COST: u32 = 10;
// The staged diagonal page: up to 24 MB of copies, 7 us on average.
const STAGE_COST: u32 = 70;
const CONVERT_COST: u32 = 150;
pub(super) const FOLD_COST: u32 = 2200;
/// The glue of every attention layer for a paired 512-row tile whose
/// sections bind `v`.
pub(in super::super) fn glue(
    l: &Layout,
    v: Views<'_>,
    lib: &mut Library,
    dir: &Path,
    sram: Option<Span>,
    values8: Option<Span>,
) -> Result<BTreeMap<usize, Glue>> {
    if v.t != 512 || !v.pair || l.geom.heads() != WIDE || values8.is_some_and(|x| x.bytes() != values8_bytes(l)) {
        return Err("attention glue needs a paired 512-row tile".into());
    }
    let field = l
        .fields
        .get("#attention")
        .ok_or("no long attention scratch")?;
    let groups = groups_of(l);
    let kv8 = l.kv8();
    let compact = compact(WIDE, sram, values8.is_some(), kv8, groups);
    let bank = bank(l);
    let x = Scratch::new(v.slab.subspan(field.offset, field.bytes)?, 512, sram, groups, WIDE)?;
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
        let name = |key: &str| format!("L{layer}_{key}");
        let qb = private(&name("qb"), x.query.bytes())?;
        let ao = private(&name("ao"), x.answer.bytes())?;
        // With a fused prep, the tile's prep already stored the queries.
        let mut query = vec![];
        if !fused_query() && !kv8 {
            query.push((
                Scratch::kernel(lib, dir, "gaudium_attn_qs16", &[], &[qb, x.query])?,
                QUERY_COST,
            ));
        }
        let mut staged = None;
        let value = v.part(&name("vcache"), bank * groups)?;
        if value != first.part(&name("vcache"), bank * groups)? {
            return Err("paired tiles need one value cache".into());
        }
        if kv8 {
            // the prep stored them
            staged = Some(value);
        } else if let Some(all) = values8 {
            let v8 = values8_of(l, all, layer)?;
            // Each tile converts the range in its own slot.
            query.push((convert(lib, dir, WIDE, value, x.cursor, u32::from(v.odd), v8)?, CONVERT_COST));
            staged = Some(v8);
        }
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
        let diagonal = diagonal_pages(kv8) && compact;
        if diagonal {
            let v8 = staged.ok_or("diagonal pages need the retained FP8 values")?;
            let key = v.part(&name("kcache"), bank * groups)?;
            if key != first.part(&name("kcache"), bank * groups)? {
                return Err("paired tiles need one key cache".into());
            }
            let (keys, values, line) = x.staged()?;
            query.push((
                Scratch::kernel(
                    lib,
                    dir,
                    if kv8 { "gaudium_attn_stagek8" } else { "gaudium_attn_stage" },
                    &[DIAGONAL_LIMIT],
                    &[cursor, key, v8, keys, values, line],
                )?,
                STAGE_COST,
            ));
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
/// Bytes of the workspace of a long layout: of its prompt tiles, or of a whole step of the drafter's
/// block over the whole context if that takes more (`step::whole`).
// TODO(rusty-bends-overhaul): every whole step a load prepares has room over all groups.
pub(in super::super) fn workspace(rows: u32, kv_rows: u64, geom: &Geometry, kv8: bool) -> u64 {
    let (tiles, groups) = (bytes(rows, kv_rows, geom.heads()), kv_rows / ROWS);
    let block = match geom.draft_rows {
        t if t > 0 && geom.experts > 0 && !kv8 => (groups + 1) * LINE + geom.attention.len() as u64 * layer_bytes(t.into(), groups, geom.heads()),
        _ => 0,
    };
    tiles.max(block.next_multiple_of(4096))
}

/// Workspace of a long layout whose widest prompt tile has `rows` rows, with K/V caches of
/// `kv_rows` rows.
// TODO(rusty-bends-overhaul): only a layout with a 512-row prompt tile
// reserves its workspace. Every narrower layout keeps the 256-row extent.
const fn bytes(rows: u32, kv_rows: u64, h: Heads) -> u64 {
    required(if rows > 256 { 512 } else { 256 }, kv_rows / ROWS, h)
}

// FP8 prompt widths whose last group runs only the pages it reaches. A page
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

// TODO(rusty-bends-overhaul): substitute only the four attention nodes.
// The preceding group owns KV writes and the following one consumes AO.
pub(super) fn check_boundaries(parts: &[Section], geom: &Geometry) -> Result<()> {
    // a score and a value product of every K/V head, and the softmax and fold after each kind
    let heads = geom.kv_heads as usize;
    let mut expected = geom.attention.iter().copied();
    for part in parts {
        if let Some(l) = layer(&part.name) {
            if Some(l) != expected.next()
                || part.calls.len() != 2 * heads + 2
                || !matches!(part.calls[heads], Call::Kernel(..))
                || !matches!(part.calls[2 * heads + 1], Call::Kernel(..))
                || part
                    .calls
                    .iter()
                    .filter(|c| matches!(c, Call::Project(Operation::Fp32(_))))
                    .count()
                    != 2 * heads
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
    heads: Heads,
    // Groups of the K/V caches this workspace serves.
    groups: u64,
    cursors: Span,
    cursor: Span,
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
    // Two probability slots in SRAM for the 512-row pipeline.
    sram: Option<Span>,
    // The group's pages of the retained FP8 values (512-row resident jobs).
    values8: Option<Span>,
    // The group's pages of an FP8 key cache. The prompt widths widen each into `k`, the decode
    // widths read them in place.
    keys8: Option<Span>,
    // The next group's keys: a 512-row resident job ends with the first
    // score product of the following group (see `qk_ahead`).
    next_k: Option<Span>,
    // The previous resident job of the tile computed the first scores.
    ahead: bool,
    // Scores in the SRAM slots, in halves (see `sram_scores`).
    split: bool,
    // The split pipeline's softmax and folds use compact statistics.
    compact: bool,
    // The owner also routes experts, and takes no looped product.
    routed: bool,
}
impl Scratch {
    // TODO(rusty-bends-overhaul): all concurrently used spans are disjoint.
    // Different widths share one slab only across synchronous drains.
    fn new(area: Span, t: u32, sram: Option<Span>, groups: u64, h: Heads) -> Result<Self> {
        if !WIDTHS.contains(&t)
            || groups == 0
            || sram.is_some_and(|x| x.bytes() != prob_sram(h) || !x.address().is_multiple_of(LINE))
            || required(t.into(), groups, h) > area.bytes()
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
        let [query, out, score, stats] = extents(t.into(), h);
        let view = Self {
            heads: h,
            groups,
            cursors: take(groups * LINE)?,
            cursor: take(LINE)?,
            k: take(bank16(h))?,
            v: take(bank16(h))?,
            query: take(query)?,
            answer: take(out)?,
            scores: take(score)?,
            prob: take(score / 2)?,
            partial: take(N * out)?,
            stats: take(N * stats)?,
            values: take(groups * N * out)?,
            sums: take(groups * N * stats)?,
            sram: sram.filter(|_| shrinks(t)),
            values8: None,
            keys8: None,
            next_k: None,
            ahead: false,
            split: false,
            compact: false,
            routed: false,
        };
        if end != required(t.into(), groups, h) {
            return Err("bad attention high water".into());
        }
        Ok(view)
    }

    /// The staged diagonal page of a paired 512-row tile: every head's keys,
    /// its retained FP8 values and the line whose word 0 is the page cursor.
    /// No other 512-row program uses the value bank of the workspace; the narrower widths load
    /// it only in their own programs.
    fn staged(&self) -> Result<(Span, Span, Span)> {
        let values = HEADS * KV_CHUNK * 256;
        Ok((
            self.v.subspan(2 * values, 2 * values)?,
            self.v.subspan(0, values)?,
            self.v.subspan(values, LINE)?,
        ))
    }

    /// The two halves of the value bank that hold a loaded group of FP8 keys and values.
    fn loaded8(&self) -> Result<[Span; 2]> {
        Ok([part(self.v, 2, 0)?, part(self.v, 2, 1)?])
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

    /// The softmax of `n` pages from row `origin` after the group's cursor, for a tile of `t` rows.
    fn softmax(&self, t: u32, n: u64, origin: u64, views: [Span; 3], lib: &mut Library, dir: &Path) -> Result<Call> {
        let rows = self.heads.queries as u32 * t;
        let slots = u32::try_from(self.heads.kv * n)?;
        let scores = [KV_CHUNK as u32, rows, slots];
        let [score, prob, stats] = views;
        Self::shaped(lib, dir, "gaudium_attn_softmax_chunk", &[t, n as u32, 0, 0, 1, origin.try_into()?], &[
            (Operand::Input(Element::F32), &scores, score),
            (Operand::Input(Element::I32), &[1], self.cursor.subspan(0, 4)?),
            (Operand::Output(Element::Bf16), &scores, prob),
            (Operand::Output(Element::F32), &[64, 2, rows, slots], stats),
        ])
    }

    /// The softmax of BF16 scores into FP8 probabilities over the `n` pages from row `origin` after
    /// the group's cursor, for `slots` runs of `heads` query heads of a tile of `t` rows.
    #[allow(clippy::too_many_arguments)]
    fn softmax16(&self, t: u32, n: u32, origin: u64, [heads, slots]: [u64; 2], views: [Span; 3], lib: &mut Library, dir: &Path) -> Result<Call> {
        let (rows, slots) = (heads as u32 * t, slots as u32);
        let scores = [KV_CHUNK as u32, rows, slots];
        let [score, prob, stats] = views;
        let id = if self.compact { "gaudium_attn_softmax16c" } else { "gaudium_attn_softmax16" };
        Self::shaped(lib, dir, id, &[t, n, 0, origin.try_into()?, 1], &[
            (Operand::Input(Element::Bf16), &scores, score),
            (Operand::Input(Element::I32), &[1], self.cursor.subspan(0, 4)?),
            (Operand::Output(Element::Fp8_143), &scores, prob),
            (Operand::Output(Element::F32), &[64, 2, rows, slots], stats),
        ])
    }

    /// The queries `from` of a tile of `t` rows in the unit of the BF16 scores.
    fn scaled(&self, t: u32, from: Span, to: Span, lib: &mut Library, dir: &Path) -> Result<Call> {
        let Heads { kv, queries, width } = self.heads;
        let dims = [width as u32, queries as u32 * t, kv as u32];
        Self::shaped(lib, dir, "gaudium_attn_qs16", &[], &[(Operand::Input(Element::Bf16), &dims, from), (Operand::Output(Element::Bf16), &dims, to)])
    }

    /// The BF16 values `from` of `pages` pages as the FP8 value products read them.
    fn values(&self, pages: u64, from: Span, to: Span, lib: &mut Library, dir: &Path) -> Result<Call> {
        let dims = [self.heads.width as u32, KV_CHUNK as u32, (pages * self.heads.kv) as u32];
        Self::shaped(lib, dir, "gaudium_attn_vnat8", &[], &[(Operand::Input(Element::Bf16), &dims, from), (Operand::Output(Element::Fp8_143), &dims, to)])
    }

    fn group(&self, t: u32, lib: &mut Library, dir: &Path) -> Result<Job> {
        if self.keys8.is_some() {
            return self.tight(t, lib, dir);
        }
        let Heads { kv: heads, queries, width } = self.heads;
        let rows = queries as u32 * t;
        let score = Dense {
            kind: Format::Scores,
            m: rows,
            k: width as u32,
            n: 4096,
            batches: 1,
        };
        let apply = Dense {
            kind: Format::Values,
            m: rows,
            k: 4096,
            n: width as u32,
            batches: 1,
        };
        let mut calls = vec![];
        // TODO(rusty-bends-overhaul): the blocks of a product share its keys or values and cover
        // each of its rows once. An owner that routes experts packs a product into a list only as
        // a single row tile, and a list spends one completion of the 127 of a program.
        let blocks = if self.routed { rows.div_ceil(512) } else { 1 };
        let looped = t >= 256 && !self.routed;
        let whole = |dense: Dense, spans: [Span; 3]| -> Result<Call> {
            let mut ops = dense.products(spans)?;
            let Some(Operation::Fp32(x)) = ops.pop() else {
                return Err("paged projection".into());
            };
            if !ops.is_empty() {
                return Err("paged projection split".into());
            }
            let y = if looped {
                if dense.kind == Format::Scores {
                    x.with_row_loop().ok_or("score rows")?
                } else {
                    x.with_split_loop(false).ok_or("value rows")?
                }
            } else if (dense.kind == Format::Scores && rows < ROW_BLOCK) || (dense.kind != Format::Scores && t < 64) {
                x
            } else if dense.kind == Format::Scores {
                x.with_row_block(512).ok_or("score rows")?
            } else {
                x.with_split_rows().ok_or("value rows")?
            };
            if self.routed && y.tile_count() != 1 {
                return Err(format!("{dense:?} takes {} row tiles", y.tile_count()).into());
            }
            Ok(Call::Project(Operation::Fp32(y)))
        };
        let project = |dense: Dense, [a, b, c]: [Span; 3]| -> Result<Vec<Call>> {
            let n = u64::from(blocks);
            let dense = Dense { m: dense.m / blocks, ..dense };
            (0..n).map(|i| whole(dense, [part(a, n, i)?, b, part(c, n, i)?])).collect()
        };
        // The same query head attends to each chronological KV page.
        for i in 0..N * heads {
            let q = part(self.query, heads, i % heads)?;
            calls.extend(project(
                score,
                [
                    q,
                    part(self.k, N * heads, i)?,
                    part(self.scores, N * heads, i)?,
                ],
            )?);
            // TODO(rusty-bends-overhaul): each page reads its completed
            // heads and writes only their disjoint probabilities and stats.
            // The next QK can issue on the MME while the TPCs process these.
            if t >= 64 && (i + 1).is_multiple_of(heads) {
                let page = i / heads;
                let views = [part(self.scores, N, page)?, part(self.prob, N, page)?, part(self.stats, N, page)?];
                calls.push(self.softmax(t, 1, page * KV_CHUNK, views, lib, dir)?);
            }
        }
        if t < 64 {
            calls.push(self.softmax(t, N, 0, [self.scores, self.prob, self.stats], lib, dir)?);
        }
        for i in 0..N * heads {
            calls.extend(project(
                apply,
                [
                    part(self.prob, N * heads, i)?,
                    part(self.v, N * heads, i)?,
                    part(self.partial, N * heads, i)?,
                ],
            )?);
        }
        Job::compute(format!("paged T{t}"), calls, lib)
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
        let Heads { kv, queries, width } = self.heads;
        let fold = if self.heads != WIDE {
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

/// The products a fold may wait for one by one: the SDK takes no launch that waits for many more.
const FOLD_WAITS: u64 = 48;

/// Scratch of one layer's attention over `groups` groups in a program that holds every layer's,
/// where no byte is written twice: each group's scores and probabilities, and the fold's slots.
const fn layer_bytes(t: u64, groups: u64, h: Heads) -> u64 {
    let [_, out, score, stats] = extents(t, h);
    groups * (score + score / 2 + N * (out + stats))
}

/// The workspace of a long layout behind its cursor lines, cut into one part for each layer of a
/// program that attends over `groups` groups.
// TODO(rusty-bends-overhaul): the parts are disjoint, inside the workspace and past the cursors.
fn layer_areas(l: &Layout, slab: Span, t: u64, groups: u64) -> Result<Vec<Span>> {
    let field = l.fields.get("#attention").ok_or("no long attention scratch")?;
    let lines = (groups_of(l) + 1) * LINE;
    let own = layer_bytes(t, groups, l.geom.heads());
    let layers = l.geom.attention.len() as u64;
    if groups == 0 || groups > groups_of(l) || lines + layers * own > field.bytes {
        return Err(format!("no room for the attention of {layers} layers over {groups} groups in one program").into());
    }
    (0..layers).map(|i| Ok(slab.subspan(field.offset + lines + i * own, own)?)).collect()
}

/// The attention of every layer over the first `groups` groups, each as the calls of one program
/// with the dependencies the SDK does not infer. It reads a layer's queries and writes its answer
/// in place. A group past the cursor has a negative cursor of its own, and folds as exact zeros.
// TODO(rusty-bends-overhaul): the sums are those of the paged programs over the same groups, and
// no two calls of all layers write the same byte.
pub(super) fn whole(v: &Views<'_>, groups: u64, lib: &mut Library, dir: &Path) -> Result<Vec<(Vec<Call>, Vec<(usize, usize)>)>> {
    let (l, t) = (v.layout, v.t);
    let (h, all) = (l.geom.heads(), groups_of(l));
    if l.kv8() || t >= 64 {
        return Err("only decode steps over BF16 K/V run their attention in one program".into());
    }
    let field = l.fields.get("#attention").ok_or("no long attention scratch")?;
    let mut x = Scratch::new(v.slab.subspan(field.offset, field.bytes)?, t, None, all, h)?;
    x.routed = l.geom.experts > 0;
    let [_, out, score, stats] = extents(t.into(), h);
    let mut each = vec![];
    for (area, &layer) in layer_areas(l, v.slab, t.into(), groups)?.into_iter().zip(&l.geom.attention) {
        let span = |key: &str, n: u64| v.part(&format!("L{layer}_{key}"), n);
        let (key, value) = (span("kcache", bank(l) * all)?, span("vcache", bank(l) * all)?);
        let mut end = 0;
        let mut take = |n: u64| -> Result<Span> {
            end += n;
            Ok(area.subspan(end - n, n)?)
        };
        let x = Scratch {
            query: span("qb", x.query.bytes())?,
            answer: span("ao", x.answer.bytes())?,
            values: take(groups * N * out)?,
            sums: take(groups * N * stats)?,
            ..x
        };
        let (mut calls, mut edges, mut lasts) = (vec![], vec![], vec![]);
        let mut add = |job: Job| -> Result<usize> {
            let Job::Compute(s) = job else { return Err("attention by a copy".into()) };
            if !s.edges.is_empty() || !s.reuse.is_empty() {
                return Err("attention that rewrites its scratch".into());
            }
            calls.extend(s.calls);
            Ok(calls.len() - 1)
        };
        for g in 0..groups {
            let group = Scratch {
                cursor: part(x.cursors, all, g)?,
                k: part(key, all, g)?,
                v: part(value, all, g)?,
                scores: take(score)?,
                prob: take(score / 2)?,
                partial: part(x.values, groups, g)?,
                stats: part(x.sums, groups, g)?,
                ..x
            };
            let last = add(group.group(t, lib, dir)?)?;
            // Past its limit, the fold waits for one product of each group, which follows the
            // group's others.
            if groups * N * h.kv > FOLD_WAITS {
                edges.extend((1..(N * h.kv) as usize).map(|i| (last - i, last)));
                lasts.push(last);
            }
        }
        // (the fold cuts its slots by those of one group)
        let slots = Scratch { partial: part(x.values, groups, 0)?, stats: part(x.sums, groups, 0)?, ..x };
        let fold = add(slots.reduce(t, groups * N, lib, dir)?)?;
        edges.extend(lasts.into_iter().map(|i| (i, fold)));
        each.push((calls, edges));
    }
    Ok(each)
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
    // The query scale of the tiles that run the programs of a wider one.
    Scale(u32),
    // A paired 512-row tile's staged diagonal page with 512 (n + 1) keys
    // that some row sees, for every layer and page.
    Diagonal(u64),
}

impl Key {
    /// The width of the tiles that run it, if only one does.
    fn width(&self) -> Option<u32> {
        match *self {
            Key::Load(..) => None,
            Key::Resident(_, t, _, _) | Key::Query(_, t) | Key::Answer(_, t) | Key::Group(t) | Key::Append(t, _) | Key::Reduce(t, _) | Key::Scale(t) => Some(t),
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
            Key::Scale(t) => format!("scale T{t}"),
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
                s.verify_program(&program)?;
                Ok(Compiled {
                    program,
                    physical: 0,
                    routed: 0,
                    pass: None,
                    page: None,
                    name: String::new(),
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

impl Plan {
    /// The command pages of its programs: one of each copy, and of a program its share of the pages
    /// its calls would take one by one. The windowed programs of the 27B, 67 to 76 such pages
    /// each, took 3, and twice the calls cannot take more than twice the pages. Its split programs
    /// (`half`), whose products wait for the last reader of their slot, took 3, 5, 8 and 10 for 48,
    /// 96, 144 and 192.
    // TODO(rusty-bends-overhaul): never below what the card takes for the same programs.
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
    // TODO(rusty-bends-overhaul): every width the load runs keeps its programs and its host's.
    pub(in super::super) fn trim(&mut self, verifies: impl Fn(u32) -> bool) {
        for t in [8, 16] {
            let used = [1, 8].iter().any(|&w| w != t && (w == 1 || verifies(w)) && self.0.forms.host(w) == t);
            if !verifies(t) && !used {
                self.split_off(t);
            }
        }
    }
    /// Takes out the programs that only tiles of `t` rows run.
    // TODO(rusty-bends-overhaul): every program is in one of the two plans, and every one a tile of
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
    /// The B operands of every FP32-output product in the resident
    /// programs of `t`-row tiles: the value pages those programs read.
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
                Call::Project(Operation::Fp32(g)) => Some(g.matrix_spans()[1]),
                _ => None,
            })
            .collect()
    }
    pub(in super::super) fn new(
        l: &Layout,
        slab: Span,
        lib: &mut Library,
        dir: &Path,
        sram: Option<Span>,
        values8: Option<Span>,
        forms: Forms,
    ) -> Result<Self> {
        if values8.is_some_and(|v| v.bytes() != values8_bytes(l) || !v.address().is_multiple_of(LINE)) {
            return Err("bad retained FP8 values".into());
        }
        let field = l
            .fields
            .get("#attention")
            .ok_or("no long attention scratch")?;
        let area = slab.subspan(field.offset, field.bytes)?;
        if !l.long()
            || field.offset < l.state_end
            || field.bytes != workspace(l.prompt_rows, l.kv_rows(), &l.geom, l.kv8())
            || l.half_attention() && !halved(l.geom.heads())
            || l.paired() && !pairs(l.geom.heads())
        {
            return Err("invalid long context slab".into());
        }
        let groups = groups_of(l);
        let heads = l.geom.heads();
        let (kv8, bank) = (l.kv8(), bank(l));
        let mut jobs = BTreeMap::new();
        for t in WIDTHS {
            // (a load that embeds texts decodes nothing)
            if t > l.prompt_rows.max(256) || (t < 64 && l.packs()) {
                continue;
            }
            let host = forms.host(t);
            if host != t {
                let x = Scratch { routed: l.geom.experts > 0, ..Scratch::new(area, host, sram, groups, heads)? };
                Self::hosted(l, slab, &x, t, host, lib, dir, &mut jobs)?;
                continue;
            }
            let mut x = Scratch::new(area, t, sram, groups, heads)?;
            x.routed = l.geom.experts > 0;
            // The queries of FP8 K/V come from their prep already scaled.
            let half = l.half_attention() && t >= 64;
            let resident = matches!(t, 1 | 8 | 16 | 256 | 512);
            // Every job of a 512-row tile, its folds included, agrees on
            // the layout of the statistics.
            x.compact = half && resident && shrinks(t) && compact(heads, x.sram, values8.is_some(), kv8, groups);
            if !resident {
                // FP8 K/V is loaded into the two halves of the value bank.
                let y = if kv8 {
                    let [keys, values] = x.loaded8()?;
                    Scratch { keys8: Some(keys), values8: Some(values), ..x }
                } else {
                    Scratch { ..x }
                };
                jobs.insert(Key::Group(t), if half { y.half(t, N, lib, dir)? } else { y.group(t, lib, dir)? });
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
            let partial = half && resident && shrinks(t);
            // the groups that have programs of fewer than their four pages
            let tails = if partial { forms.tails.min(groups) } else { 0 };
            if x.compact && tails < groups {
                return Err("compact attention statistics need every short group".into());
            }
            for chunks in 1..=groups * N {
                if chunks % N == 0 || chunks / N < tails {
                    jobs.insert(Key::Reduce(t, chunks), x.reduce(t, chunks, lib, dir)?);
                }
            }
            // A paired tile's diagonal page goes to the fold's last slot,
            // which no page in place of any tile reaches: page N - 1 of the
            // last group is only ever a diagonal page.
            if x.compact && diagonal_pages(kv8) && l.paired() {
                let area = x.sram.ok_or("diagonal pages need the SRAM slots")?;
                let last = |all: Span| part(part(all, groups, groups - 1)?, N, N - 1);
                let (partial, stats) = (last(x.values)?, last(x.sums)?);
                let prob = x.prob.subspan(0, x.prob.bytes() / 2)?;
                for n in 0..u64::from(DIAGONAL_LIMIT) / 512 {
                    let u = u32::try_from(512 * (n + 1))?;
                    jobs.insert(Key::Diagonal(n), x.diagonal(u, area, prob, partial, stats, lib, dir)?);
                }
            }
            let view = l.bind(slab, t, false)?;
            let other = l.bind(slab, t, true)?;
            for &layer in &l.geom.attention {
                let span = |key: &str, n: u64| -> Result<Span> {
                    let name = format!("L{layer}_{key}");
                    let a = view.part(&name, n)?;
                    if other.part(&name, n)? != a {
                        return Err("attention parity mismatch".into());
                    }
                    Ok(a)
                };
                let scale = half && !kv8;
                // The tile's pages of this layer's retained FP8 values. The
                // host writes the page range next to the group cursors.
                let v8 = match values8.filter(|_| shrinks(t)) {
                    Some(all) => Some(values8_of(l, all, layer)?),
                    None => None,
                };
                let convert = |lib: &mut Library| -> Result<Option<Call>> {
                    v8.map(|v8| convert(lib, dir, heads, span("vcache", bank * groups)?, x.cursor, 0, v8))
                        .transpose()
                };
                // (a load without steps of this width may still run a narrower one on its programs,
                // which has copies of its own)
                if t >= 64 || t <= l.step_rows {
                    let qb = span("qb", x.query.bytes())?;
                    let ao = span("ao", x.answer.bytes())?;
                    let q = if scale {
                        let scale = x.scaled(t, qb, x.query, lib, dir)?;
                        let calls = std::iter::once(scale).chain(convert(lib)?).collect();
                        Job::compute(format!("scale T{t} L{layer}"), calls, lib)?
                    } else if kv8 && t < 64 {
                        // FP8 queries fill the first half of the BF16 ones' place
                        let n = x.query.bytes() / 2;
                        Job::copy(&[(qb.subspan(0, n)?, x.query.subspan(0, n)?)])?
                    } else {
                        Job::copy(&[(qb, x.query)])?
                    };
                    jobs.insert(Key::Query(layer, t), q);
                    jobs.insert(Key::Answer(layer, t), Job::copy(&[(x.answer, ao)])?);
                }
                // Paired tiles with glue carry their query and fold inside
                // their own sections.
                if t == 512 && l.paired() && !(half && tall_glue()) {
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
                    let q = if scale {
                        let k = x.scaled(t, qb, x.query, lib, dir)?;
                        let calls = std::iter::once(k).chain(convert(lib)?).collect();
                        Job::compute(format!("late scale T{t} L{layer}"), calls, lib)?
                    } else {
                        Job::copy(&[(qb, x.query)])?
                    };
                    jobs.insert(Key::LateQuery(layer), q);
                    jobs.insert(Key::LateAnswer(layer), Job::copy(&[(x.answer, ao)])?);
                }
                let key = span("kcache", bank * groups)?;
                let value = span("vcache", bank * groups)?;
                if resident {
                    // (the keys of the next group are not widened yet)
                    let ahead = half && shrinks(t) && qk_ahead() && !kv8;
                    for g in 0..groups {
                        // TODO(rusty-bends-overhaul): each in-place job reads
                        // the current layer, group and relative cursor only.
                        // Its writes occupy one disjoint slot of the fold.
                        let group = Scratch {
                            cursor: part(x.cursors, groups, g)?,
                            k: if kv8 { x.k } else { part(key, groups, g)? },
                            v: if kv8 { x.v } else { part(value, groups, g)? },
                            partial: part(x.values, groups, g)?,
                            stats: part(x.sums, groups, g)?,
                            values8: v8.or(kv8.then_some(value)).map(|v| part(v, groups, g)).transpose()?,
                            keys8: kv8.then(|| part(key, groups, g)).transpose()?,
                            next_k: (ahead && g + 1 < groups)
                                .then(|| part(key, groups, g + 1))
                                .transpose()?,
                            ahead: ahead && g > 0,
                            split: sram_scores(),
                            ..x
                        };
                        jobs.insert(
                            Key::Resident(layer, t, g, N),
                            if half {
                                group.half(t, N, lib, dir)?
                            } else {
                                group.group(t, lib, dir)?
                            },
                        );
                        if g < tails {
                            for pages in 1..N {
                                jobs.insert(
                                    Key::Resident(layer, t, g, pages),
                                    group.half(t, pages, lib, dir)?,
                                );
                            }
                        }
                    }
                } else if t == 64 {
                    // Cursors and KV slots have a width-independent base.
                    let [keys, values] = if kv8 { x.loaded8()? } else { [x.k, x.v] };
                    for g in 0..groups {
                        jobs.insert(
                            Key::Load(layer, g),
                            Job::copy(&[
                                (part(key, groups, g)?, keys),
                                (part(value, groups, g)?, values),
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
    // TODO(rusty-bends-overhaul): a hosted tile fills its own query rows and reads its own answer
    // rows, the first of its host's in every query head.
    #[allow(clippy::too_many_arguments)]
    fn hosted(
        l: &Layout,
        slab: Span,
        x: &Scratch,
        t: u32,
        host: u32,
        lib: &mut Library,
        dir: &Path,
        jobs: &mut BTreeMap<Key, Job>,
    ) -> Result<()> {
        // The FP8 prompt widths read scaled queries: the copy fills the answer's place, free
        // until the fold, and one program scales it into theirs.
        let kv8 = l.kv8();
        let scaled = l.half_attention() && host >= 64 && !kv8;
        let filled = if scaled { x.answer.subspan(0, x.query.bytes())? } else { x.query };
        if scaled && !jobs.contains_key(&Key::Scale(host)) {
            let scale = x.scaled(host, filled, x.query, lib, dir)?;
            jobs.insert(Key::Scale(host), Job::compute(format!("scale T{host}"), vec![scale], lib)?);
        }
        let own = u64::from(host / t);
        let (view, other) = (l.bind(slab, t, false)?, l.bind(slab, t, true)?);
        for &layer in &l.geom.attention {
            let span = |key: &str, n: u64| -> Result<Span> {
                let name = format!("L{layer}_{key}");
                let a = view.part(&name, n)?;
                if other.part(&name, n)? != a {
                    return Err("attention parity mismatch".into());
                }
                Ok(a)
            };
            // The decode widths' queries are FP8 with FP8 K/V, in the first half of their place.
            let Heads { kv, queries, width } = x.heads;
            let (all, wide) = ((kv * queries) as u32, width as u32);
            let (row, kind) = if kv8 && t < 64 { (wide, Element::Fp8_143) } else { (2 * wide, Element::Bf16) };
            let n = x.query.bytes() / (2 * width) * u64::from(row);
            jobs.insert(Key::Query(layer, t), Job::heads(span("qb", n / own)?, filled.subspan(0, n)?, all, t * row, [t * row, host * row], kind)?);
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

// TODO(rusty-bends-overhaul): the last group may include future pages.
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
    /// The groups whose keys `t` rows from `pos` on see.
    pub(in super::super) fn reached(&self, pos: u32, t: u32) -> Result<u32> {
        Ok(count(self.grid, pos, t)?.try_into()?)
    }
    /// The cursors of the first `groups` groups for `t` rows from `pos` on, those past them negative.
    // TODO(rusty-bends-overhaul): every group a program over `groups` groups reads has the cursor
    // of these rows.
    pub(in super::super) fn step_cursors(&self, s: &mut DagSession, slab: ResidentBuffer, pos: u32, t: u32, groups: u32) -> Result<()> {
        if groups < self.reached(pos, t)? || u64::from(groups) > self.grid.groups() {
            return Err(format!("a row at {pos} over {groups} groups").into());
        }
        let mut data = vec![0u8; groups as usize * LINE as usize];
        self.grid.write_group_cursors(pos, groups.into(), LINE as usize, &mut data);
        s.upload_range(slab, self.offset, &data)
    }
    /// The group cursors of a tile and, for a 512-row tile with retained
    /// FP8 values, the ranges its query programs convert (see `Values8`),
    /// one per slot. The ranges sit in the line after the group cursors,
    /// which no 512-row resident program reads, so all go up in one transfer.
    pub(in super::super) fn cursors(
        &self,
        s: &mut DagSession,
        slab: ResidentBuffer,
        pos: u32,
        t: u32,
        values8: &[(u32, u32)],
    ) -> Result<()> {
        let grid = self.grid;
        let all = grid.groups();
        let groups = count(grid, pos, t)?;
        let mut data = vec![0u8; (all * LINE + 16) as usize];
        grid.write_group_cursors(pos, groups, LINE as usize, &mut data);
        if values8.len() > 2 {
            return Err("too many FP8 value ranges".into());
        }
        for (i, &(first, last)) in values8.iter().enumerate() {
            let valid = if value_rows() {
                first < last && u64::from(last) <= grid.max_context
            } else {
                first <= last && u64::from(last) < grid.max_context / KV_CHUNK
            };
            if !valid {
                return Err("invalid FP8 value range".into());
            }
            let j = (all * LINE) as usize + 8 * i;
            data[j..j + 4].copy_from_slice(&first.to_le_bytes());
            data[j + 4..j + 8].copy_from_slice(&last.to_le_bytes());
        }
        let n = match values8.len() {
            0 => (groups * LINE) as usize,
            k => (all * LINE) as usize + 8 * k,
        };
        s.upload_range(slab, self.offset, &data[..n])?;
        Ok(())
    }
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
        mut run: impl FnMut(&Compiled) -> Result<()>,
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
            if own != t && self.jobs.contains_key(&Key::Scale(t)) {
                issue(Key::Scale(t))?;
            }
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
    // The compact statistics hold a fold weight per page in VLM: no layout of more pages than
    // they hold uses them, whatever the slots and values.
    #[test]
    fn no_compact_fold_past_its_pages() -> Result<()> {
        let s = g2cf_exec::arena::Arena::sram(g2cf_exec::arena::SRAM_BYTES)?.backing();
        let limit = crate::engine::qwen3::DIRECT_COMPACT_PAGES / N;
        for groups in [1, limit, limit + 1, 61, 256] {
            assert_eq!(compact(WIDE, Some(s), true, false, groups), cstat(false) && groups <= limit, "{groups}");
            assert!(!compact(WIDE, None, true, false, groups) && !compact(WIDE, Some(s), false, false, groups));
            assert!(!compact(NARROW, Some(s), true, false, groups));
        }
        Ok(())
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
            assert!(required(t.into(), GROUPS, WIDE) <= bytes(512, LONG, WIDE));
            assert_eq!(required(t.into(), GROUPS, WIDE) <= bytes(256, LONG, WIDE), t <= 256);
        }
        assert!(count(0, 2).is_err());
        assert!(count(u32::MAX, 1).is_err());
        // a smaller grid ends at its own last group, and its workspace shrinks with it
        let small = grid(2 * ROWS);
        assert_eq!(super::count(small, (2 * ROWS - 1) as u32, 1)?, 2);
        assert!(super::count(small, (2 * ROWS) as u32, 1).is_err());
        assert!(bytes(512, 2 * ROWS, WIDE) < bytes(512, LONG, WIDE));
        assert_eq!(bytes(512, LONG, WIDE) - bytes(512, 2 * ROWS, WIDE), required(512, 16, WIDE) - required(512, 2, WIDE));
        Ok(())
    }

    // A workspace of fewer groups holds one cursor line and one fold slot per group, ends exactly
    // at its size, and refuses an area of another grid.
    #[test]
    fn a_smaller_grid_has_a_workspace_of_its_own_groups() -> Result<()> {
        use g2cf_exec::arena::Arena;
        for groups in [1, 2, 8, 16] {
            let rows = groups * ROWS;
            let area = Arena::hbm(0x1001_6000_8000_0000, bytes(512, rows, WIDE))?.backing();
            for t in WIDTHS {
                let x = Scratch::new(area, t, None, groups, WIDE)?;
                assert_eq!(x.cursors.bytes(), groups * LINE);
                assert_eq!(x.cursor.address(), x.cursors.address() + groups * LINE, "the line after the cursors");
                assert_eq!(x.values.bytes(), groups * x.partial.bytes(), "one fold slot per group");
                assert_eq!(x.sums.bytes(), groups * x.stats.bytes());
            }
            assert!(Scratch::new(area, 1, None, 0, WIDE).is_err());
            // The widest step fills the area, so one more group has no room.
            assert!(Scratch::new(area, 512, None, groups + 1, WIDE).is_err());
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

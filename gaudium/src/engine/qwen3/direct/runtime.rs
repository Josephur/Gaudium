//! A single target owner. No launch can cross a synchronous section
//! boundary, and a refusal stops the run before launching more work.
use super::{
    batch,
    commands::{self, Attention, Choice, Group},
    image::{self, Images},
    layout::Layout,
    nic,
    step::{self, stagger, Compiled},
    stream::Weights,
    Result,
};
use super::{Ask, Event, Load, Prepared, Request};
use crate::engine::direct_batch_worker::Serve;
use crate::engine::direct_close::{keep_closed, Failed};
use crate::engine::direct_load::check_stop;
use crate::engine::direct_host;
use crate::engine::direct_lanes::Stride;
use crate::engine::direct_spare::{fill, ByWidth};
use crate::engine::direct_trace::tally;
use crate::engine::insight::direct::{
    observer::{Observer, Reports},
    DirectPlan, Step, Taps, VerifiedArcs,
};
use crate::engine::direct_calibrate::{Calibration, Site};
use crate::engine::direct_vit::{
    qwen_vl::{self, Encoder, Fault, QwenVision},
    DirectVit, Tower,
};
use crate::engine::qwen3::park_tier::ParkPlan;
use crate::engine::qwen4::direct::device::Lease;
use crate::{
    engine::GenReport,
    live_profile::{during, part, Phase},
    signals,
    vision::{host_vit::HostVision, kept::KeptImages, VisionReport},
};
use g2cf_exec::{
    runtime::dag::{DagConfig, DagSession, ResidentBuffer, StockCommandPlan},
    tpc::{Coefficients, H6_BYTES, H6_VERSION},
};
use std::sync::mpsc::{Receiver, SyncSender};
use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    rc::Rc,
    time::{Duration, Instant},
};

mod embed;
pub(super) use embed::Embedding;

const MAX: u32 = 4096;
const ROWS: usize = stagger::ROWS;
/// What only the recurrences read: the cursor of the first step they do not replay, the accepted
/// proposals a step replays, and the valid rows of a prompt tile and of the second of a pair.
const REPLAY: &str = "sp_rp_first";
const REPLAYED: &str = "a_in";
const TILE_ROWS: &str = "pf_rows";
const LATE_ROWS: &str = "#late.pf_rows";

/// How many sections at the end of a program of `w` rows are the drafter's, without the draft head.
fn draft_parts(l: &Layout, w: u32) -> Result<usize> {
    if !matches!(w, 1 | 8 | 16 | 64 | 128 | 256 | 512) {
        return Err("unsupported program".into());
    }
    Ok(step::draft_sections(&l.geom, w).len())
}

/// 512-row paged prompt tiles from the first prompt row (on by default).
/// `GAUDIUM_DIRECT_EARLY_TILES=0` keeps the 256-row pairs and the one-page
/// attention section for the first 4,096 prompt rows.
///
/// A 512-row FP8 tile computes its attention with the paged programs, which
/// run only the pages its rows reach: one page anywhere in the first 4K.
/// The paired path spends several times longer per key there. Tiles start
/// at multiples of 512 and stay full. Shorter remainders keep the 256-, 128-
/// and 64-row paths. Image rows replace a tile's gathered embeddings before
/// its next program, so a request with images uses the same tiles. Rounding
/// differs from the 256-row path, so FP8 streams are not token-identical
/// between the two settings. The Direct worker receives this setting.
pub(super) fn early_tiles() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("GAUDIUM_DIRECT_EARLY_TILES")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

// A full, aligned 512-row prompt tile at `pos`, for a layout lowered with
// 512-row tiles. Past the first KV chunk this is the only 512-row case.
pub(super) fn tall_tile(rows: u32, pos: usize, prompt: usize, early: bool) -> bool {
    rows == 512
        && (early || pos as u64 >= super::KV_CHUNK)
        && pos.is_multiple_of(512)
        && prompt.saturating_sub(pos) >= 512
}

// `images`: the pair's rows hold image rows, which its programs cannot place. The text before
// and after an image pairs as in a request without one: rows two prompts share are read by the
// same arithmetic, so either may resume from the other's kept positions.
// TODO(rusty-bends-overhaul): both padded tiles must fit, with the same
// per-tile widths and input state parity as the serial prompt path.
pub(super) fn pair_len(pos: usize, prompt: usize, odd: bool, images: bool) -> Option<usize> {
    if odd || images || pos > MAX as usize - 2 * ROWS || prompt > MAX as usize {
        return None;
    }
    let remaining = prompt.checked_sub(pos)?;
    if remaining <= ROWS || prompt_width(remaining - ROWS) != ROWS {
        return None;
    }
    Some(remaining.min(2 * ROWS))
}

// TODO(rusty-bends-overhaul): the second tile's masked padding also
// has to fit in the short QK and PV views.
pub(super) fn short_pair(pos: usize) -> bool {
    pos.checked_add(2 * ROWS).is_some_and(|end| end <= 512)
}

/// Rows of a tile of a calibration prompt.
const CALIBRATED: u32 = 128;
/// The sites after each section of a prompt program.
type Sites = BTreeMap<(u32, bool, Attention), Vec<Vec<Site>>>;
/// What a calibration load reads after each section of a tile, of whose rows the first `rows` hold
/// tokens.
struct Reading {
    sites: Sites,
    into: Calibration,
    rows: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RunPart {
    Target,
    Draft,
    Head,
    Block,
    Prompt { spine: bool, batched: bool },
}
// TODO(rusty-bends-overhaul): batching only changes the prompt recurrence.
// Every filled tile must use the same arithmetic for K=0 and DSpine. Running
// the padded 64-row solve on sparse tiles is slower than the serial scan.
pub(super) fn batch_prompt(pos: u32, odd: bool, width: u32, rows: usize) -> bool {
    pos == 0
        && !odd
        && matches!(width, 128 | 256)
        && (width as usize * 3 / 4..=width as usize).contains(&rows)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Pair {
    Serial,
    First,
    Both,
}

impl Pair {
    // TODO(rusty-bends-overhaul): the two prepared pairs per precision
    // cover every dispatch. Each serial suffix follows all batched rows.
    // The first batched tile alone pays off only for FP8. BF16 crosses
    // over near 460 rows. Leave a margin until the tail is 7/8 full.
    fn for_rows(rows: usize, fp8: bool) -> Self {
        if fp8 && rows < ROWS + 3 * ROWS / 4 {
            Self::First
        } else if !fp8 && rows < ROWS + 7 * ROWS / 8 {
            Self::Serial
        } else {
            Self::Both
        }
    }

    /// The kinds a load of `l` prepares. They differ in how the native recurrence runs only.
    fn kinds(l: &Layout) -> &'static [Self] {
        match (l.geom.chunked_recurrence(), l.fp8) {
            (false, _) => &[Self::Both],
            (true, true) => &[Self::First, Self::Both],
            (true, false) => &[Self::Serial, Self::Both],
        }
    }

    /// The prepared kind that runs a pair of `rows` rows.
    fn of(l: &Layout, rows: usize) -> Self {
        let kind = Self::for_rows(rows, l.fp8);
        if Self::kinds(l).contains(&kind) { kind } else { Self::Both }
    }
}

/// End of the leading batched recurrence for a fresh text prompt. Each full
/// pair is batched. The last partial pair can have one or two serial tiles.
/// A single batched tile is prepared only at the start of the prompt.
pub(super) fn batched_prefix(rows: usize, fp8: bool) -> usize {
    let rows = rows.min(MAX as usize);
    let start = rows / (2 * ROWS) * (2 * ROWS);
    let remaining = rows - start;
    if let Some(n) = pair_len(start, rows, false, false) {
        return start
            + match Pair::for_rows(n, fp8) {
                Pair::Serial => 0,
                Pair::First => ROWS,
                Pair::Both => n,
            };
    }
    let width = prompt_width(remaining);
    let valid = width.min(remaining);
    if start == 0 && batch_prompt(0, false, width as u32, valid) {
        valid
    } else {
        start
    }
}

struct PairStage {
    full: Compiled,
    early: Option<Compiled>,
    middle: Option<Compiled>,
}

/// What a prepared program of one width, parity and view is for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Use {
    Serial,
    /// A first prompt tile whose recurrences run in one batch.
    Batched,
    /// A tile of several whole texts.
    Packed,
}

/// One section of a prepared program.
#[derive(Clone)]
enum Part {
    Run(Rc<Compiled>),
    /// The attention of one layer, which only the paged programs compute (every position of a
    /// load with FP8 K/V): it has no one-page program.
    Pages(usize),
}

struct DraftHeads {
    full: Compiled,
    shortlist: Compiled,
}

pub(super) struct Runner<'a> {
    pub s: &'a mut DagSession,
    pub live: &'a crate::live_report::LiveReporter,
    remote: Option<&'a crate::engine::qwen4::direct::worker::Remote>,
    pub slab: ResidentBuffer,
    pub layout: &'a Layout,
    pub lease: &'a Lease,
    // Only paired stages with attention need alternative views.
    paired: BTreeMap<Pair, Vec<PairStage>>,
    batched: BTreeMap<u32, Vec<Part>>,
    /// The tiles of packed texts of a load that embeds, by width.
    packed: BTreeMap<u32, Vec<Part>>,
    code: BTreeMap<(u32, bool, Attention), Vec<Part>>,
    /// One-row steps in whole programs by the groups they attend over, for the two banks of the
    /// recurrent state. They run every position past the short views that one of them holds.
    /// The whole steps of a long context, by their rows and by the groups they attend over.
    whole: BTreeMap<u32, ByWidth<[Vec<Part>; 2]>>,
    pages: Option<step::pages::Bank<Compiled>>,
    // Two 512-row prompt tiles, one layer apart (step/tall.rs).
    tall: Option<Vec<step::tall::Step>>,
    // Their sections carry each layer's query and fold (step/pages.rs).
    glue: bool,
    cost: crate::tree::TreeCost,
    sampled: BTreeMap<u32, Compiled>,
    clear: super::clear::Reset,
    cache: Option<super::reuse::Reuse>,
    // (verified rows, parity) -> full and shortlisted proposal heads.
    readouts: BTreeMap<(u32, bool), DraftHeads>,
    /// The images of the request under way (of the lane whose tile runs).
    pub(super) images: Option<Images>,
    /// What the rows of the rotary tables hold (the load writes every slot's own position).
    rope_rows: crate::engine::rope::RopeRows,
    observer: Option<&'a mut Observer>,
    reports: Option<[Reports; 2]>,
    // The conversions of the retained FP8 values in this request.
    values8_done: step::pages::Values8,
    // Rows of the drafter's context rings (0 = linear caches).
    draft_ring: u64,
    /// Drafter context rows a proposal reads behind its position (0 without a drafter).
    draft_window: usize,
    // Prompt positions below this bound need no drafter context in this
    // request: later prompt rows overwrite their ring slots.
    draft_skip: usize,
    /// The first of the tokenizer's added tokens (chat and media markers), all past its words.
    first_special: u32,
    calib: Option<Reading>,
    /// Optional 1-lane activation steering runtime (`--steer`).
    steer: Option<crate::engine::direct_steer::SteerRuntime>,
    /// Number of decode steps verified under `GAUDIUM_STEER_VERIFY=1`.
    steer_verified_steps: u64,
    /// Prompt row ranges `[a_start..a_end)` and optional late tile `[b_start..b_end)` of the most
    /// recent prompt tile launch (used by `Mode::Auto` verdict readback in 1-lane and multi-lane).
    last_prompt_tiles: (usize, usize, Option<(usize, usize)>),
}
// TODO(rusty-bends-overhaul): a complete group of four 64-row solves
// consumes the live state of the preceding tile, including after an image.
// The same valid-row bound and parity apply to speculative and plain runs.
fn batched_stream(long: bool, width: u32, view: Attention) -> bool {
    long && matches!(width,256|512) && view == Attention::Full
}

// Two full 512-row FP8 prompt tiles run one layer apart. Both tiles use
// the list-scheduled, row-split lowering.
pub(super) fn tall_pairs(layout: &Layout) -> bool {
    layout.paired() && step::list_order() && step::row_split()
}

// Whether a program gathers a tile's embeddings: alone for a single tile or
// the first of two, beside the first tile's next section for the second.
fn gathers(program: &str) -> bool {
    program.rsplit('+').next() == Some("embed")
}

// TODO(rusty-bends-overhaul): the program that gathered these rows has
// drained, and no program that reads them has started.
fn place_images(
    s: &mut DagSession,
    slab: ResidentBuffer,
    layout: &Layout,
    images: &Images,
    field: &str,
    pos: u32,
    rows: u32,
) -> Result<()> {
    let dst = layout
        .fields
        .get(field)
        .ok_or("missing embedding activation")?;
    if images.row_bytes() as u64 != layout.hidden_row() || dst.bytes < layout.hidden_row() * u64::from(rows) || dst.offset < layout.weight_bytes {
        return Err("invalid embedding activation".into());
    }
    for r in images.overlap(pos, rows, layout.context())? {
        s.upload_range(slab, dst.offset + r.at as u64 * layout.hidden_row(), &images.part(&r, 0)?)?;
    }
    Ok(())
}

/// The rows the tile of `rows` rows from `pos` adds behind layer `layer`: those of its image tokens,
/// and zeros.
// TODO(rusty-bends-overhaul): every row of the tile is written, so none is left of an earlier tile.
fn deep_tile(images: &Images, layer: usize, pos: u32, [rows, row]: [usize; 2], limit: u64) -> Result<Vec<u8>> {
    let mut tile = vec![0; rows * row];
    for r in images.overlap(pos, u32::try_from(rows)?, limit)? {
        let from = images.part(&r, layer + 1)?;
        tile[r.at * row..][..from.len()].copy_from_slice(&from);
    }
    Ok(tile)
}

/// GAUDIUM_DIRECT_DRAFT_SKIP=0 computes the drafter context of every
/// paired 512-row prompt tile. Default on: a tile whose ring rows a later
/// tile of the same prompt overwrites skips it (token-identical).
fn draft_skip() -> bool {
    std::env::var("GAUDIUM_DIRECT_DRAFT_SKIP").map_or(true, |v| v.trim() != "0")
}

/// Bytes of one row of a rotary table (128 F32 lanes).
const ROPE_ROW: u64 = 128 * 4;

/// The rotary table rows a request's launches can read: its prompt (in whole 512-row tiles, as
/// the padded last tile runs), its reply, the widest verify window past the last accepted row,
/// and the drafts' lookahead (`rope::ROW_MARGIN`).
// TODO(rusty-bends-overhaul): every row a launch of the request reads (prompt tiles, decode,
// verify windows and lookahead) is below rope_need(prompt, max_new, widths).
pub(super) fn rope_need(prompt: u64, max_new: u64, widths: &[u64]) -> u64 {
    let wide = widths.iter().copied().max().unwrap_or(0) + 1;
    let reply = prompt.saturating_add(max_new).saturating_add(wide).saturating_add(crate::engine::rope::ROW_MARGIN as u64);
    reply.max(prompt.next_multiple_of(512))
}

/// The cosine and sine rotary tables at `at` of `buffer`, of `limit` rows each.
pub(super) struct Tables {
    pub buffer: ResidentBuffer,
    pub at: [u64; 2],
    pub limit: u64,
}

impl Tables {
    /// Writes rows `rows` of both in the positions of `rope`, with those of the images.
    // TODO(rusty-bends-overhaul): the rows written lie inside the two tables.
    pub(super) fn write(
        &self,
        s: &mut DagSession,
        lease: &Lease,
        model: &super::ModelSpec,
        rope: &crate::engine::rope::Rope,
        sections: Option<[u64; 3]>,
        images: Option<&Images>,
        rows: std::ops::Range<usize>,
    ) -> std::result::Result<(), String> {
        let at = rows.start as u64 * ROPE_ROW;
        let (cos, sin) = image::positions(model, rope, sections, images, rows, self.limit).map_err(|e| e.to_string())?;
        for (table, data) in self.at.into_iter().zip([cos, sin]) {
            lease.before_program().map_err(|e| e.to_string())?;
            let data = crate::engine::rope::row_bytes(&data);
            s.upload_range(self.buffer, table + at, &data).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

/// Whether the load keeps prompt positions of its own (its lanes, if it has several, keep theirs).
fn keeps(cfg: &crate::engine::EngineConfig) -> bool {
    cfg.prefix_slots != 0 && cfg.lanes <= 1
}

/// Whether 256 rows are read at a multiple of 512 in place of 512 (`asked`: shorter tiles are wanted
/// here). With a recurrent `state`, whose bank changes with every tile (`odd`), 1,024 rows are read
/// in one width: two tiles or four, so that the state behind them is in the first bank, where kept
/// positions have it.
// TODO(rusty-bends-overhaul): from row 0 and bank 0 on, the state behind every 1,024 rows is in
// bank 0, whatever was asked for at each tile.
fn halved(pos: usize, odd: bool, state: bool, asked: bool) -> bool {
    if state && pos % 1024 == 512 { !odd } else { asked }
}

/// The tile a prompt goes on with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NextTile {
    /// One tile of this width.
    One(usize),
    /// A pair of 256-row tiles with this many rows.
    Pair(usize),
    /// Two full 512-row tiles, one layer apart.
    Tall,
}

/// A prompt read up to row `end`.
pub(super) struct ReadTile {
    pub end: usize,
    /// The bank of the recurrent state that what comes next reads.
    pub odd: bool,
    /// Where the slab holds the normed last layer of row `end - 1`.
    pub row: u64,
    /// The state behind these rows is in bank 0, and every prompt that starts like this one reaches
    /// it there: a prompt may go on from it.
    pub whole: bool,
}

fn raw(xs: &[u32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}
/// The programs of `parts` of a step of `w` rows from bank `odd`. Only the synchronous owner may
/// run a shared program: equal sections of the load refer to the same kernels and data arena.
#[allow(clippy::too_many_arguments)]
fn prepare_parts<'p>(
    s: &mut DagSession,
    kernels: &step::Ready<'_>,
    lease: &Lease,
    bank: &mut Vec<(&'p step::Section, Rc<Compiled>)>,
    (w, odd): (u32, bool),
    only_pages: bool,
    parts: &'p [step::Section],
    verbose: bool,
) -> Result<Vec<Part>> {
    let mut list = vec![];
    for p in parts {
        lease.before_program()?;
        if let Some(layer) = p.page().filter(|_| only_pages) {
            list.push(Part::Pages(layer));
            continue;
        }
        if let Some((_, program)) = bank.iter().find(|(earlier, _)| p.identical(earlier)) {
            list.push(Part::Run(Rc::clone(program)));
            continue;
        }
        let prepared = p.build(s, kernels).map_err(|e| {
            format!("T{w} parity {} section {}: {e}", u8::from(odd), list.len())
        })?;
        if verbose {
            eprintln!(
                "[gaudium] Direct T{w} parity {} section {}: {} nodes, {} MME descriptors, {:?} credits",
                u8::from(odd),
                list.len(),
                p.len(),
                p.tiles(),
                prepared.program.window_increments()
            );
        }
        let prepared = Rc::new(prepared);
        bank.push((p, Rc::clone(&prepared)));
        list.push(Part::Run(prepared));
    }
    Ok(list)
}

/// Whole steps over the same groups, by their rows, each for the two banks of the recurrent state, or
/// `None` without room for all of them.
// TODO(rusty-bends-overhaul): steps without room give back whatever they took.
fn whole_steps<'p>(
    s: &mut DagSession,
    kernels: &step::Ready<'_>,
    lease: &Lease,
    bank: &mut Vec<(&'p step::Section, Rc<Compiled>)>,
    steps: &'p [(u32, [Vec<step::Section>; 2])],
) -> Result<Option<Vec<(u32, [Vec<Part>; 2])>>> {
    let kept = bank.len();
    let mut lists: Vec<_> = steps.iter().map(|(t, _)| (*t, [vec![], vec![]])).collect();
    for (list, parts) in lists.iter_mut().flat_map(|(_, l)| l).zip(steps.iter().flat_map(|(_, both)| both)) {
        for p in parts {
            lease.before_program()?;
            if let Some((_, program)) = bank.iter().find(|(earlier, _)| p.identical(earlier)) {
                list.push(Part::Run(Rc::clone(program)));
                continue;
            }
            let Some(made) = p.spare(s, kernels)? else {
                drop(lists);
                for (_, c) in bank.drain(kept..) {
                    s.release(Rc::into_inner(c).ok_or("a program without room is in use")?.program)?;
                }
                return Ok(None);
            };
            let made = Rc::new(made);
            bank.push((p, Rc::clone(&made)));
            list.push(Part::Run(made));
        }
    }
    Ok(Some(lists))
}

impl Runner<'_> {
    /// Whether a pair of 256-row tiles from `pos` would hold rows of this request's images.
    fn image_within(&self, pos: usize) -> bool {
        self.images.as_ref().is_some_and(|v| v.within(pos..pos.saturating_add(2 * ROWS)))
    }

    /// The tile of a prompt of `prompt` tokens from row `pos` on, whose state is in bank `odd`.
    // TODO(rusty-bends-overhaul): a 512-row tile is lowered only for a long context and starts
    // aligned, past the first KV chunk unless early tiles are enabled. Short or unaligned rows of
    // the first KV page, and every row of it without early tiles, use the paired schedule.
    fn next_tile(&self, pos: usize, prompt: usize, odd: bool) -> NextTile {
        let tall = |pos| tall_tile(self.layout.prompt_rows, pos, prompt, early_tiles());
        if tall(pos) {
            let two = !odd && self.tall.is_some() && prompt - pos >= 1024 && tall(pos + 512);
            return if two { NextTile::Tall } else { NextTile::One(512) };
        }
        match pair_len(pos, prompt.min(MAX as usize), odd, self.image_within(pos)) {
            Some(rows) if self.layout.pairs() => NextTile::Pair(rows),
            _ => NextTile::One(prompt_width(prompt - pos)),
        }
    }

    /// Reads the next tile of a lane's prompt from row `pos` on, as a request without a drafter
    /// reads it, up to its normed last layer. Two 512-row tiles run together only in a free stride,
    /// and a halved one is two of 256 rows ([`halved`]).
    // TODO(rusty-bends-overhaul): a lane's prompt is read by the arithmetic one lane reads it with,
    // whatever other lanes do between its tiles.
    pub(super) fn read_tile(&mut self, prompt: &[u32], pos: usize, odd: bool, stride: Stride) -> Result<ReadTile> {
        if pos >= prompt.len() {
            return Err("a tile past the prompt".into());
        }
        let next = self.next_tile(pos, prompt.len(), odd);
        let half = matches!(next, NextTile::Tall | NextTile::One(512))
            && !self.layout.half_attention()
            && halved(pos, odd, self.layout.geom.recurrent().next().is_some(), stride == Stride::Half);
        let (end, w, late) = match if half { NextTile::One(ROWS) } else { next } {
            NextTile::Pair(rows) => {
                self.paired_prompt(pos, &prompt[pos..pos + rows], false)?;
                (pos + rows, ROWS, true)
            }
            NextTile::Tall if stride == Stride::Free => {
                self.paired_tall(pos, &prompt[pos..pos + 1024], false)?;
                (pos + 1024, 512, true)
            }
            next => {
                let w = if let NextTile::One(w) = next { w } else { 512 };
                let end = prompt.len().min(pos + w);
                let mut ids = [0u32; 512];
                ids[..end - pos].copy_from_slice(&prompt[pos..end]);
                self.tile(&ids[..w], pos as u32, odd, end - pos, end == prompt.len(), false)?;
                (end, w, false)
            }
        };
        let first = if late { pos + w } else { pos };
        let row = self.final_row(w as u32, end - first, late)?;
        let odd = !late && !odd;
        Ok(ReadTile { end, odd, row, whole: !odd && (late || self.layout.long()) })
    }

    /// Where the slab holds the normed last layer of the last of the `rows` valid rows of a tile of
    /// `w` (`late`: the second one of a pair).
    fn final_row(&self, w: u32, rows: usize, late: bool) -> Result<u64> {
        if !(1..=w as usize).contains(&rows) {
            return Err("invalid prompt readout".into());
        }
        let one = self.layout.hidden_row();
        let from = self.checked(if late { "#late.h_final" } else { "h_final" }, u64::from(w) * one)?;
        Ok(from + (rows as u64 - 1) * one)
    }

    fn measure(&self) -> Option<Instant> {
        self.reports.as_ref().map(|_| Instant::now())
    }

    /// Makes rows `[0, need)` of the rotary tables hold this request's positions: its form
    /// (`positions`) and its images' M-RoPE rows. Only the 4,096-row blocks that hold something
    /// else are written (`rope::RopeRows`): a text request of the form the tables hold costs
    /// nothing, leaving an image request restores the blocks from its first image up to the
    /// rows the next request reads, and a change of form writes only the request's own rows.
    /// Returns the rows written.
    // TODO(rusty-bends-overhaul): no launch of a request reads a table row of another form or
    // of another request's images: every row it reads is below `need`.
    pub(super) fn install_positions(
        &mut self,
        model: &super::ModelSpec,
        rope: &crate::engine::rope::RopePlan,
        positions: crate::engine::rope::Positions,
        sections: Option<[u64; 3]>,
        images: Option<Images>,
        need: u64,
    ) -> Result<u64> {
        self.images = images;
        self.install_rows(model, rope, positions, sections, 0, 0..need.min(self.layout.program()) as usize)
    }

    /// The same for `rows` alone, of the request with number `request` (`RopeRows::update_of`) whose
    /// images are `self.images`.
    // TODO(rusty-bends-overhaul): no launch reads a row before it is installed for its request.
    pub(super) fn install_rows(
        &mut self,
        model: &super::ModelSpec,
        rope: &crate::engine::rope::RopePlan,
        positions: crate::engine::rope::Positions,
        sections: Option<[u64; 3]>,
        request: u64,
        rows: std::ops::Range<usize>,
    ) -> Result<u64> {
        let limit = self.layout.program();
        let field = |name: &str| -> Result<u64> {
            let f = self.layout.fields.get(name).ok_or("missing rotary table")?;
            if f.bytes != limit * ROPE_ROW || f.offset + f.bytes > self.layout.weight_bytes {
                return Err("invalid rotary table".into());
            }
            Ok(f.offset)
        };
        let tables = Tables { buffer: self.slab, at: [field("rope_c")?, field("rope_s")?], limit };
        let (s, lease, images) = (&mut *self.s, self.lease, self.images.as_ref());
        let first = images.and_then(|v| v.layout.first_image_slot());
        Ok(self.rope_rows.update_of(request, positions, first, rows, |r| tables.write(s, lease, model, rope.rope(positions), sections, images, r))?)
    }
    /// Other rows are in the caches than the last tile left there: the next tile makes the FP8 copies
    /// of their values again.
    // TODO(rusty-bends-overhaul): no tile reads an FP8 value of another prompt's row.
    pub(super) fn rows_replaced(&mut self) {
        self.values8_done = step::pages::Values8::default();
    }

    /// Updates the 1-lane steering dose cell before a multi-lane prompt tile runs on the staging.
    pub(super) fn prepare_steer_prefill(&mut self, dose: f32) -> Result<()> {
        if let Some(rt) = &mut self.steer {
            self.lease.before_program()?;
            let _ = rt.begin_request(self.s, 0, dose, false)?;
        }
        Ok(())
    }

    /// Reads the single unsteered BF16 residual row at `vrow` from the most recent prompt tile
    /// execution (`#steer_out` for tile A, `#late.#steer_out` for tile B; at `dose == 0.0`,
    /// `gaudium_steer` writes the bit-exact unsteered residual across the full prompt tile width,
    /// whereas `L{sl}_out` is only decode-width).
    pub(super) fn read_steer_tile_row(&mut self, vrow: usize) -> Result<Vec<u8>> {
        let _sl = self
            .layout
            .steer_layer
            .ok_or("Qwen3 Direct steering layer missing")?;
        let row_bytes = self.layout.hidden_row();
        let (a_start, a_end, late) = self.last_prompt_tiles;
        let (field_name, rel) = if let Some((bs, be)) = late {
            if bs <= vrow && vrow < be {
                (format!("#late.{}", super::layout::STEER_OUT), vrow - bs)
            } else if a_start <= vrow && vrow < a_end {
                (super::layout::STEER_OUT.to_string(), vrow - a_start)
            } else {
                return Err(format!(
                    "Qwen3 auto steering row {vrow} not in last paired tiles ({a_start}..{a_end}, {bs}..{be})"
                )
                .into());
            }
        } else if a_start <= vrow && vrow < a_end {
            (super::layout::STEER_OUT.to_string(), vrow - a_start)
        } else {
            return Err(format!(
                "Qwen3 auto steering row {vrow} not in last prompt tile ({a_start}..{a_end})"
            )
            .into());
        };
        self.s.audit_sobs()?;
        let base = self.checked(&field_name, (rel as u64 + 1) * row_bytes)?;
        Ok(self.s.download_range(self.slab, base + (rel as u64) * row_bytes, row_bytes)?)
    }

    /// Evaluates the `Mode::Auto` prompt-boundary verdict on `vrow` for 1-lane Qwen3.
    fn steer_eval_auto_1l(
        &mut self,
        reading: Option<usize>,
        vrow: usize,
    ) -> Result<(crate::engine::direct_steer::AutoVerdict, Option<crate::engine::qwen3::prefix_cache::ImageId>)> {
        let row = self.read_steer_tile_row(vrow)?;
        let rt = self.steer.as_mut().ok_or("Qwen3 Direct steering runtime missing")?;
        Ok(rt.eval_auto_verdict(self.s, 0, reading, &row)?)
    }

    /// Whether the active 1-lane request had its steering dose changed mid-request.
    fn steer_is_dirty(&self) -> bool {
        self.steer.as_ref().is_some_and(|rt| rt.is_dirty(0))
    }

    /// Applies any live dose update from `cell` between drained steps; if the dose changed,
    /// taints the prefix cache so mixed-dose rows are never stored or reused.
    fn check_steer_live(&mut self, cell: Option<&std::sync::atomic::AtomicU32>) -> Result<()> {
        let (Some(rt), Some(cell)) = (&mut self.steer, cell) else {
            return Ok(());
        };
        let dose = f32::from_bits(cell.load(std::sync::atomic::Ordering::Relaxed));
        if rt.update_dose(self.s, 0, dose)? {
            if let Some(cache) = self.cache.as_mut() {
                cache.taint();
            }
        }
        Ok(())
    }

    /// Diagnostic check (`GAUDIUM_STEER_VERIFY=1`): verifies `L{sl}_out` -> `#steer_out` of the
    /// last drained decode step against host BF16 arithmetic.
    fn verify_steer_step(&mut self, rows: u32, bank: Option<bool>) -> Result<()> {
        let Some(sl) = self.layout.steer_layer else {
            return Ok(());
        };
        if !self.steer.as_ref().is_some_and(|rt| rt.verify_enabled()) {
            return Ok(());
        }
        let hid = self.layout.geom.hidden as usize;
        let row_bytes = self.layout.hidden_row();
        let bytes = u64::from(rows) * row_bytes;
        let raw_name = format!("L{sl}_out");
        let raw = if bank == Some(true) {
            // split_k0 odd step: View::resolve placed L{sl}_out at row 1 of decode_plane.
            self.s.audit_sobs()?;
            let off = self.checked(&raw_name, 2 * row_bytes)? + row_bytes;
            self.s.download_range(self.slab, off, bytes)?
        } else {
            self.read(&raw_name, bytes)?
        };
        let out = self.read(super::layout::STEER_OUT, bytes)?;
        let rt = self.steer.as_ref().unwrap();
        let dose = rt.current_dose(0);
        let dir = &rt.plan.steering.patch.layers[rt.plan.steering.patch.trigger].dir.direction;
        let doses = vec![dose; rows as usize];
        crate::engine::direct_steer::verify_rows_exact("q3-direct", &raw, &out, hid, dir, &doses)?;
        self.steer_verified_steps += 1;
        Ok(())
    }
    // TODO(rusty-bends-overhaul): reset parity banks and draft state. Long
    // target KV rows always have an authenticated prefix or a fresh writer.
    pub(super) fn reset(&mut self) -> Result<()> {
        self.clear.run(self.s, self.lease)?;
        // Restored or rewritten rows are converted again by the next tile.
        self.rows_replaced();
        if let Some((depths, parents)) = self.layout.chain() {
            self.put("sp_depth", &depths)?;
            self.put("sp_parent", &parents)?;
            self.recur(REPLAY, &[0])?;
        }
        Ok(())
    }
    // TODO(rusty-bends-overhaul): the leading tile is full. The second's
    // row count excludes padding. Both context passes run in order or neither
    // runs at K=0, and the next tile reads the original state bank.
    fn paired_prompt(&mut self, pos: usize, ids: &[u32], spine: bool) -> Result<()> {
        let kind = Pair::of(self.layout, ids.len());
        // A seed's tiles end at the target: there is no context stage to run.
        let (target, stages) = (stagger::target(self.layout), stagger::stages(self.layout));
        if self.paired.get(&kind).map(Vec::len) != Some(stages)
            || (spine && self.layout.seed)
            || pair_len(
                pos,
                pos.saturating_add(ids.len()),
                false,
                self.image_within(pos),
            ) != Some(ids.len())
            || ids.iter().any(|&id| id >= self.layout.vocab())
        {
            return Err("bad paired prompt".into());
        }
        self.lease.before_program()?;
        self.put("ids", &ids[..ROWS])?;
        self.put("cursor", &[pos as u32])?;
        self.recur(TILE_ROWS, &[0, ROWS as u32])?;
        let mut tail = [0; ROWS];
        let valid = ids.len() - ROWS;
        tail[..valid].copy_from_slice(&ids[ROWS..]);
        self.put("#late.ids", &tail)?;
        self.put("#late.cursor", &[(pos + ROWS) as u32])?;
        self.recur(LATE_ROWS, &[0, valid as u32])?;

        let count = if spine { stages } else { target };
        let short = short_pair(pos);
        let within_middle = pos
            .checked_add(2 * ROWS)
            .is_some_and(|end| end <= Attention::K2.width() as usize);
        for (
            index,
            PairStage {
                full,
                early,
                middle,
            },
        ) in self.paired[&kind][..count].iter().enumerate()
        {
            let p = early
                .as_ref()
                .filter(|_| short)
                .or_else(|| middle.as_ref().filter(|_| within_middle))
                .unwrap_or(full);
            self.lease.before_program()?;
            let r = self.s.run(&p.program)?;
            tally(&mut self.reports, &r, index >= target);
            p.check(&r)?;
        }
        self.last_prompt_tiles = (pos, pos + ROWS, Some((pos + ROWS, pos + ids.len())));
        Ok(())
    }

    // Two full 512-row tiles at an even parity, the second one layer behind.
    // The first tile's state is the second's input, and the second leaves
    // the original state bank for the next tile, as two serial tiles do.
    fn paired_tall(&mut self, pos: usize, ids: &[u32], spine: bool) -> Result<()> {
        const T: usize = 512;
        // A seed's steps hold no drafter context.
        let contexts = if self.layout.seed { 0 } else { 2 };
        let count = match &self.tall {
            Some(_) if spine && contexts == 0 => {
                return Err("a DFusion seed has no drafter context".into())
            }
            Some(steps) if steps.len() > 2 => steps.len() - if spine { 0 } else { contexts },
            _ => return Err("unprepared paired 512-row tiles".into()),
        };
        if ids.len() != 2 * T
            || !pos.is_multiple_of(T)
            || (pos + 2 * T) as u64 > self.layout.context()
            || ids.iter().any(|&id| id >= self.layout.vocab())
        {
            return Err("bad paired 512-row tiles".into());
        }
        self.lease.before_program()?;
        self.put("ids", &ids[..T])?;
        self.put("cursor", &[pos as u32])?;
        self.recur(TILE_ROWS, &[0, T as u32])?;
        self.put("#late.ids", &ids[T..])?;
        self.put("#late.cursor", &[(pos + T) as u32])?;
        self.recur(LATE_ROWS, &[0, T as u32])?;
        let values8 = step::pages::values8_bytes(self.layout) > 0;
        let draft_skip = self.draft_skip;
        let Self {
            s,
            lease,
            slab,
            tall,
            glue,
            pages,
            reports,
            values8_done,
            images,
            layout,
            ..
        } = self;
        let glue = *glue;
        // Image rows go into each tile right after its gather drains.
        let mut tiles = [("x0", pos), ("#late.x0", pos + T)].into_iter();
        // Each tile's query programs convert its rows (or page) and any
        // earlier ones not yet complete in the retained FP8 values.
        let ranges = values8.then(|| values8_done.pair(pos as u32));
        let steps = tall.as_ref().ok_or("unprepared paired 512-row tiles")?;
        let pages = pages.as_ref().ok_or("missing attention pages")?;
        let mut cursors = None;
        if glue {
            // The query work inside each tile's sections reads its own row
            // range slot, or both read the second tile's page range, which
            // holds the first's. All go up with the first tile's cursors.
            lease.before_program()?;
            let range = match ranges.as_ref() {
                Some(r) if step::pages::value_rows() => &r[..],
                Some(r) => &r[1..],
                None => &[][..],
            };
            pages.cursors(s, *slab, pos as u32, T as u32, range)?;
            cursors = Some(pos as u32);
        }
        for (index, step) in steps[..count].iter().enumerate() {
            // The last two steps are the drafter contexts of the two tiles.
            if let Some(tile) = (index + 2).checked_sub(steps.len()).filter(|_| contexts != 0) {
                if !matches!(step, step::tall::Step::Run(cmd) if cmd.name == "ctx_concat") {
                    return Err("paired 512-row tiles end without drafter contexts".into());
                }
                if pos + T * (tile + 1) <= draft_skip {
                    continue;
                }
            }
            // Both tiles' page programs read one cursor table. With device
            // cursors each tile's query work writes it first.
            let mut at = 0;
            if let &step::tall::Step::Pages { late, .. } = step {
                at = (pos + T * usize::from(late)) as u32;
                if glue && step::pages::device_cursors() {
                    cursors = Some(at);
                }
                if cursors != Some(at) {
                    lease.before_program()?;
                    let range = match ranges.as_ref() {
                        Some(r) if !glue => &r[usize::from(late)..=usize::from(late)],
                        _ => &[][..],
                    };
                    pages.cursors(s, *slab, at, T as u32, range)?;
                    cursors = Some(at);
                }
            }
            let draft = spine && index + 2 >= steps.len();
            let mut submit = |cmd: &Compiled| -> Result<()> {
                lease.before_program()?;
                let r = s.run(&cmd.program)?;
                tally(reports, &r, draft);
                cmd.check(&r)
            };
            match step {
                step::tall::Step::Run(cmd) => submit(cmd)?,
                &step::tall::Step::Pages { layer, late } => {
                    pages.visit(layer, at, T as u32, late, glue, &mut submit)?
                }
            }
            if let (Some(img), step::tall::Step::Run(cmd)) = (images.as_ref(), step) {
                if gathers(&cmd.name) {
                    let (field, at) = tiles.next().ok_or("repeated embedding gather")?;
                    place_images(s, *slab, layout, img, field, at as u32, T as u32)?;
                }
            }
        }
        if images.is_some() && tiles.next().is_some() {
            return Err("paired 512-row tiles without both embedding gathers".into());
        }
        self.last_prompt_tiles = (pos, pos + T, Some((pos + T, pos + 2 * T)));
        Ok(())
    }

    fn checked(&self, name: &str, n: u64) -> Result<u64> {
        let f = self
            .layout
            .fields
            .get(name)
            .ok_or_else(|| format!("no such field {name}"))?;
        if n == 0 || n > f.bytes || f.offset < self.layout.weight_bytes {
            return Err(format!("invalid IO {name} {n} / {}", f.bytes).into());
        }
        Ok(f.offset)
    }
    fn put(&mut self, name: &str, v: &[u32]) -> Result<()> {
        let off = self.checked(name, 4 * v.len() as u64)?;
        self.s.upload_range(self.slab, off, &raw(v))
    }
    /// Writes an input that only the recurrences read. A model without one has no such buffer.
    // TODO(rusty-bends-overhaul): exactly the layouts with a recurrence have these inputs.
    fn recur(&mut self, name: &str, v: &[u32]) -> Result<()> {
        if self.layout.geom.recurrent().next().is_some() { self.put(name, v) } else { Ok(()) }
    }
    fn read(&mut self, name: &str, bytes: u64) -> Result<Vec<u8>> {
        // Every program behind this result has had its full counter check.
        self.s.audit_sobs()?;
        self.s
            .download_range(self.slab, self.checked(name, bytes)?, bytes)
    }
    fn get(&mut self, name: &str, n: u32) -> Result<Vec<u32>> {
        let v = self.read(name, u64::from(n) * 4)?;
        Ok(v.chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }
    fn part(&mut self, w: u32, odd: bool, which: RunPart, pos: u32) -> Result<()> {
        // TODO(rusty-bends-overhaul): the entire submitted tile fits the
        // selected capacity, including rejected and padded suffix rows.
        let end = u64::from(pos) + u64::from(w);
        if end > self.layout.context() {
            return Err("Direct attention past context".into());
        }
        // A 512-row tile always attends on pages, also inside the first chunk, and so does
        // every width over FP8 K/V.
        let whole = end > super::KV_CHUNK || w == 512 || self.layout.kv8();
        let paged = whole
            && matches!(which, RunPart::Target | RunPart::Prompt { .. });
        // TODO(rusty-bends-overhaul): a 512-row tile is an aligned prompt
        // tile, past the first KV chunk unless early tiles are enabled.
        if w == 512
            && !(paged
                && matches!(which, RunPart::Prompt { batched: false, .. })
                && (early_tiles() || u64::from(pos) >= super::KV_CHUNK)
                && pos.is_multiple_of(512))
        {
            return Err(format!("invalid 512-row prompt tile at {pos}").into());
        }
        let view = if whole {
            Attention::Full
        } else {
            Attention::select(pos, w, |v| self.code.contains_key(&(w, odd, v)))?
        };
        // TODO(rusty-bends-overhaul): a whole step holds the groups its row reaches.
        let step = match &self.pages {
            Some(pages) if view == Attention::Full => match self.whole.get(&w) {
                Some(steps) => steps.serving(pages.reached(pos, w)?),
                None => None,
            },
            _ => None,
        };
        let paged = paged && step.is_none();
        let program = if let Some((_, both)) = step {
            Some(&both[usize::from(odd)])
        } else if matches!(which, RunPart::Prompt { batched: true, .. }) {
            if pos != 0 || odd || w > Attention::Early.width() {
                return Err("invalid starting state for batched prompt".into());
            }
            self.batched.get(&w)
        } else {
            self.code.get(&(w, odd, view))
        }
        .ok_or("unprepared program")?;
        // TODO(rusty-bends-overhaul): every section of a seed program is a
        // target section, and no drafter phase can select one.
        let seed = self.layout.seed;
        if seed
            && matches!(
                which,
                RunPart::Draft | RunPart::Block | RunPart::Prompt { spine: true, .. }
            )
        {
            return Err("a DFusion seed has no drafter program".into());
        }
        let count = program
            .len()
            .checked_sub(draft_parts(self.layout, w)?)
            .ok_or("missing sections")?;
        let parts = match (which, w) {
            (RunPart::Target, 1 | 8 | 16) => &program[..count],
            (RunPart::Draft, 8 | 16) => &program[count..],
            (RunPart::Prompt { spine, .. }, 64 | 128 | 256 | 512) => {
                &program[..count + usize::from(spine)]
            }
            (RunPart::Block, w) if w == self.layout.geom.draft_rows => &program[count + 1..],
            (RunPart::Head, 1) => program
                .last_chunk::<1>()
                .ok_or("missing suffix")?
                .as_slice(),
            _ => return Err("invalid phase".into()),
        };
        if paged {
            self.lease.before_program()?;
            let pages = self.pages.as_ref().ok_or("missing attention pages")?;
            let range = (w == 512 && step::pages::values8_bytes(self.layout) > 0)
                .then(|| self.values8_done.single(pos));
            pages.cursors(self.s, self.slab, pos, w, range.as_slice())?;
        }
        if let (Some((groups, _)), Some(pages), RunPart::Target) = (step, &self.pages, which) {
            self.lease.before_program()?;
            pages.step_cursors(self.s, self.slab, pos, w, groups)?;
        }
        let mut marked = crate::engine::direct_trace::mark_step();
        for (index, buf) in parts.iter().enumerate() {
            let draft = matches!(which, RunPart::Draft | RunPart::Block)
                || (matches!(which, RunPart::Prompt { spine: true, .. }) && index == count);
            let mut submit = |cmd: &Compiled| -> Result<()> {
                let preparing = self.reports.as_ref().map(|_| Instant::now());
                self.lease.before_program()?;
                if let (Some(start), Some(stats)) = (preparing, &mut self.reports) {
                    stats[usize::from(draft)].prepare += start.elapsed();
                }
                if let Some(m) = &mut marked {
                    return m.run(self.s, &cmd.name, &cmd.program);
                }
                let r = self.s.run(&cmd.program)?;
                tally(&mut self.reports, &r, draft);
                cmd.check(&r)
            };
            // TODO(rusty-bends-overhaul): an attention section without a one-page program only
            // ever runs on pages.
            let layer = match buf {
                Part::Run(cmd) => cmd.page.filter(|_| paged),
                Part::Pages(layer) => Some(*layer),
            };
            if let Some(layer) = layer {
                self.pages
                    .as_ref()
                    .filter(|_| paged)
                    .ok_or("missing attention pages")?
                    .visit(layer, pos, w, false, false, submit)?;
            } else if let Part::Run(cmd) = buf {
                submit(cmd)?;
            }
            if let Some(c) = self.calib.as_ref().filter(|_| matches!(which, RunPart::Prompt { .. })) {
                let sites = c.sites.get(&(w, odd, view)).ok_or("a prompt tile without calibration sites")?;
                self.s.audit_sobs()?;
                c.into.fold(self.s, self.slab, sites.get(index).ok_or("missing calibration sites")?, c.rows)?;
            }
            if matches!(which, RunPart::Target | RunPart::Prompt { .. }) && index == 0 {
                if let Some(img) = &self.images {
                    // (a whole step has read its embeddings by now)
                    if step.is_some() && !img.overlap(pos, w, self.layout.context())?.is_empty() {
                        return Err("an image row in a whole step".into());
                    }
                    place_images(self.s, self.slab, self.layout, img, "x0", pos, w)?;
                }
            }
        }
        if let Some(m) = marked {
            m.finish(&format!("{w} rows at {pos}"));
        }
        Ok(())
    }
    // TODO(rusty-bends-overhaul): recurrent state advances only through the
    // valid prefix. All rows in a tile have distinct in-bounds KV slots.
    fn prompt(
        &mut self,
        ids: &[u32],
        pos: u32,
        odd: bool,
        rows: usize,
        last: bool,
        spine: bool,
    ) -> Result<Vec<u32>> {
        self.tile(ids, pos, odd, rows, last, spine)?;
        self.prompt_votes(u32::try_from(ids.len())?, odd, rows, last, false)
    }
    /// Runs one prompt tile, up to the normed last layer of its rows.
    fn tile(&mut self, ids: &[u32], pos: u32, odd: bool, rows: usize, last: bool, spine: bool) -> Result<()> {
        let w = u32::try_from(ids.len())?;
        if !matches!(w, 64 | 128 | 256 | 512)
            || !(1..=ids.len()).contains(&rows)
            || (!last && rows != ids.len())
            || (w == 512 && rows != 512)
            || pos > self.layout.context() as u32 - w
            || ids.iter().any(|&id| id >= self.layout.vocab())
        {
            return Err("prompt tile out of bounds".into());
        }
        self.put("ids", ids)?;
        self.put("cursor", &[pos])?;
        self.recur(TILE_ROWS, &[0, rows as u32])?;
        let batched = self.batched.contains_key(&w) && batch_prompt(pos, odd, w, rows);
        self.part(w, odd, RunPart::Prompt { spine, batched }, pos)?;
        self.last_prompt_tiles = (pos as usize, pos as usize + rows, None);
        Ok(())
    }
    /// Reads one tile of a calibration prompt with the ordinary programs. The tiles are narrow
    /// enough that every layer keeps its inputs in HBM.
    fn calibrate(&mut self, tokens: &[u32], pos: usize, odd: bool) -> Result<()> {
        let mut ids = [0u32; CALIBRATED as usize];
        let ids = &mut ids[..prompt_width(tokens.len())];
        ids[..tokens.len()].copy_from_slice(tokens);
        self.calib.as_mut().ok_or("not a calibration load")?.rows = tokens.len();
        self.put("ids", ids)?;
        self.put("cursor", &[pos as u32])?;
        self.recur(TILE_ROWS, &[0, tokens.len() as u32])?;
        self.part(ids.len() as u32, odd, RunPart::Prompt { spine: false, batched: false }, pos as u32)
    }
    // Only the final valid hidden row feeds the one-row readout. Its bank
    // also holds the cached readout when the next request reuses this prefix.
    fn prompt_votes(
        &mut self,
        w: u32,
        odd: bool,
        rows: usize,
        last: bool,
        late: bool,
    ) -> Result<Vec<u32>> {
        if rows == 0 || rows > w as usize || (late && (!matches!(w, 256 | 512) || !odd)) {
            return Err("invalid prompt readout".into());
        }
        let mut votes = vec![0; w as usize];
        if last {
            // TODO(rusty-bends-overhaul): only the final valid target state reaches
            // the ordinary single-row readout, after all its consumers drain.
            let from = self.final_row(w, rows, late)?;
            let one = self.layout.hidden_row();
            if rows > 1 || late {
                let row = self.s.download_range(self.slab, from, one)?;
                self.s
                    .upload_range(self.slab, self.checked("h_final", one)?, &row)?;
            }
            self.part(1, odd, RunPart::Head, 0)?;
            let id = self.get("tokens", 1)?[0];
            if id >= self.layout.vocab() {
                return Err("invalid prefill vote".into());
            }
            votes[rows - 1] = id;
        }
        Ok(votes)
    }
    /// Before a step from row `pos` on: what it writes over of a prompt on its way to host memory goes first.
    fn before_step(&mut self, pos: usize) -> Result<()> {
        self.cache.as_mut().map_or(Ok(()), |c| c.before_step(self.s, self.lease, pos))
    }

    // TODO(rusty-bends-overhaul): each supplied ID indexes the full
    // embedding, and even rejected suffix rows have a valid KV position.
    fn launch(&mut self, ids: &[u32], pos: u32, odd: bool, previous: u32) -> Result<Vec<u32>> {
        let w = u32::try_from(ids.len())?;
        if !matches!(w, 1 | 8 | 16)
            || pos > self.layout.context() as u32 - w
            || ids.iter().any(|&x| x >= self.layout.vocab())
            || previous >= 16
            || previous > pos
        {
            return Err(format!("invalid cursor/extent at {pos}/{w}/{previous}").into());
        }
        let uploading = self.measure();
        self.put("ids", ids)?;
        self.put("cursor", &[pos])?;
        if w > 1 {
            self.recur(REPLAYED, &[previous])?;
        }
        if let (Some(start), Some(stats)) = (uploading, &mut self.reports) {
            stats[0].upload += start.elapsed();
        }
        let bank = (w == 1 && self.layout.split_k0).then_some(odd);
        if let Some(observer) = self.observer.as_deref_mut() {
            observer.invalidate(bank);
        }
        self.part(w, odd, RunPart::Target, pos)?;
        self.verify_steer_step(w, bank)?;
        if let Some(observer) = self.observer.as_deref_mut() {
            observer.sample(w, bank.unwrap_or(false));
        }
        let reading = self.measure();
        let tokens = self.get("tokens", w)?;
        if let (Some(start), Some(stats)) = (reading, &mut self.reports) {
            stats[0].readout += start.elapsed();
        }
        if tokens.iter().any(|&v| v >= self.layout.vocab()) {
            return Err(format!("invalid token at {pos}/{w} {tokens:?}").into());
        }
        Ok(tokens)
    }
}

impl Runner<'_> {
    fn next(
        &mut self,
        verify: Option<u32>,
        odd: bool,
        anchor: u32,
        shortlist: bool,
    ) -> Result<Vec<u32>> {
        let rows = self.layout.geom.draft_rows;
        if let Some(width) = verify {
            self.part(width, odd, RunPart::Draft, 0)?;
        } else {
            // Both prefill and restore already populated the drafter's context.
            // Only the proposal block remains to run for the new anchor.
            self.part(rows, odd, RunPart::Block, 0)?;
        }
        let choices = self
            .readouts
            .get(&(verify.unwrap_or(rows), odd))
            .ok_or("missing draft head")?;
        let head = if shortlist {
            &choices.shortlist
        } else {
            &choices.full
        };
        self.lease.before_program()?;
        let totals = self.s.run(&head.program)?;
        tally(&mut self.reports, &totals, true);
        head.check(&totals)?;
        let reading = self.measure();
        let next = self.get("next_ids", rows)?;
        if let (Some(start), Some(stats)) = (reading, &mut self.reports) {
            stats[1].readout += start.elapsed();
        }
        if next.len() != rows as usize || next[0] != anchor || next.iter().any(|&id| id >= self.layout.vocab()) {
            return Err(format!("invalid drafter result: anchor {anchor}, ids {next:?}").into());
        }
        Ok(next)
    }
    fn verify(&mut self) -> Result<()> {
        self.lease.verify()?;
        self.clear.verify(self.s)?;
        if let Some(p) = &self.pages {
            p.verify(self.s, self.lease)?;
        }
        if let Some(cache) = &self.cache {
            cache.verify(self.s)?;
        }
        for p in self
            .paired
            .values()
            .flatten()
            .flat_map(|p| std::iter::once(&p.full).chain(&p.early).chain(&p.middle))
        {
            self.lease.before_program()?;
            self.s.verify_program(&p.program)?;
        }
        for p in self.sampled.values() {
            self.lease.verify()?;
            self.s.verify_program(&p.program)?;
        }
        for choices in self.readouts.values() {
            for head in [&choices.full, &choices.shortlist] {
                self.lease.before_program()?;
                self.s.verify_program(&head.program)?;
            }
        }
        let whole = self.whole.values().flat_map(ByWidth::values).flatten();
        for parts in self.code.values().chain(whole).chain(self.batched.values()).chain(self.packed.values()) {
            for p in parts {
                let Part::Run(p) = p else { continue };
                self.lease.verify()?;
                self.s.verify_program(&p.program)?;
            }
        }
        Ok(())
    }
}

impl Runner<'_> {
    /// Row `index` of the last launch of `w` rows. `None`: its scores are not finite.
    // TODO(rusty-bends-overhaul): the row index and byte extent must be
    // inside this launch, even when the backing arena holds more rows.
    fn logits(&mut self, w: u32, index: usize) -> Result<Option<Vec<u16>>> {
        if !matches!(w, 1 | 8 | 16) || index >= w as usize {
            return Err("invalid logit row".into());
        }
        let stride = self.layout.geom.vocab * 2;
        let offset = self.checked("logits", stride * u64::from(w))? + index as u64 * stride;
        self.s.audit_sobs()?;
        let bytes = self.s.download_range(self.slab, offset, stride)?;
        let row: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&x| u16::from_le_bytes(x))
            .collect();
        if row.len() as u64 != self.layout.geom.vocab {
            return Err("invalid Direct logit row".into());
        }
        Ok(crate::logit_row::finite(&row).then_some(row))
    }
}

// Shortlist the proposal head when recent ordinary tokens have all been in
// its contiguous prefix. Special chat and vision markers are not evidence
// about the language being generated. An excluded token simply misses the
// draft and is emitted by the full target.
pub(super) fn use_shortlist(prompt: &[u32], reply: &[i32], first_special: u32) -> bool {
    let outside = |id| (super::DRAFT_PREFIX..first_special).contains(&id);
    !prompt.iter().rev().take(96).any(|&v| outside(v))
        && !reply.iter().rev().take(32).any(|&v| outside(v as u32))
}

// TODO(rusty-bends-overhaul): pad only the last tile. The width is independent
// of reuse and parity, and all three sizes have both slot orders and KV views.
pub(super) fn prompt_width(remaining: usize) -> usize {
    match remaining {
        1..=64 => 64,
        65..=128 => 128,
        _ => 256,
    }
}

/// The on-card vision encoder of this load, unless images are encoded on the host or not taken.
/// Decided the same way where the HBM is planned and where the card is opened, for the
/// matrix-engine firmware the owner of `model` runs.
fn vision_tower(cfg: &crate::engine::EngineConfig, vs: Option<&crate::vision::VisionSpec>) -> Result<Option<Tower>> {
    if cfg.vision_max_patches == 0 || cfg.vision_device != crate::verified::VisDevice::VisCard {
        return Ok(None);
    }
    Ok(vs.map(|vs| qwen_vl::tower(vs, cfg.vision_max_patches)).transpose()?)
}

/// HBM of the encoder's weights and its scratch.
fn encoder_split(tower: Option<&Tower>) -> Result<[u64; 2]> {
    Ok(tower.map(DirectVit::hbm_split).transpose()?.unwrap_or_default())
}

/// The memory report of one command plan, with the on-card encoder.
fn plan(
    l: &Layout,
    extra: u64,
    tower: Option<&Tower>,
    park: Option<&ParkPlan>,
    lanes: Option<&batch::Plan>,
    plan: StockCommandPlan,
) -> Result<crate::engine::mem_report::MemReport> {
    let (_, ledger) = memory(l, extra, plan)?;
    let mut report = super::engine::report(l, extra, ledger, plan)?;
    if tower.is_some() {
        use crate::verified::HbmCat::{CatScratch, CatWeights};
        let [weights, scratch] = encoder_split(tower)?;
        report.add(CatWeights, "vision tower", "BF16 encoder and merger", weights);
        report.add(CatScratch, "vision workspace", "encoder activations", scratch);
    }
    if let Some(p) = lanes {
        use crate::verified::HbmCat::{CatCheckpoints, CatKv, CatScratch};
        let [kv, state, work, shelves] = p.bytes;
        report.add(CatKv, "lanes", "K/V of every lane, beside the one prompts are read in", kv);
        report.add(CatCheckpoints, "lanes", "recurrent state of every lane", state);
        report.add(CatScratch, "lanes", "step workspace and positions", work);
        if p.steer_bytes > 0 {
            report.add(CatScratch, "steer-workspace", "per-lane steering direction, doses and buffers", p.steer_bytes);
        }
        if shelves > 0 {
            report.add(CatKv, PARK_PART, "prompts parked beside the lanes (--prefix-park-gb)", shelves);
        }
    }
    if let Some(p) = park {
        report.add(crate::verified::HbmCat::CatKv, PARK_PART, "prompts parked beside the held one (--prefix-park-gb)", p.bytes());
    }
    Ok(report)
}

/// The memory report's line of the parked prompts.
const PARK_PART: &str = "kv-park";

/// The command profile of a load (`images`: its text-and-image programs), with the pages of
/// the parking copies of `park`.
// TODO(rusty-bends-overhaul): the pages of prompt reuse are billed exactly when the layout keeps
// a prompt.
fn command_profile(
    model: &super::ModelSpec,
    l: &Layout,
    prefix: bool,
    images: bool,
    tower: Option<&Tower>,
    park: Option<&ParkPlan>,
) -> Result<commands::Profile> {
    let park = match park {
        Some(p) if prefix => super::reuse::pages(l, Some(p))?[1],
        _ => 0,
    };
    let counted = match l.bill {
        Some(bill) if prefix => Some((bill, super::reuse::pages(l, None)?[0])),
        Some(bill) => Some((bill, 0)),
        None if commands::measured(model) => None,
        None => return Err("the command pages of this model are not counted".into()),
    };
    let drafter = if l.geom.draft_layers > 0 && l.geom.draft_rows < 16 { commands::DFLASH2_WINDOWS } else { 0 };
    Ok(commands::Profile { counted, drafter, fp8: model.fp8_weights, kv8: l.kv8(), tall: l.tall(), prefix, images, encoder: tower.filter(|_| images).map(Tower::extent), park, lanes: None, steer: l.steer_layer.is_some() })
}

/// The command plan of a load that `plans` lanes share, and those of them whose programs it holds:
/// the first ones that fit, so shorter views of the lanes' attention go before a load is refused.
/// The programs the prompts can do without go before them.
// TODO(rusty-bends-overhaul): the one plan offered holds every program the lanes prepare.
fn lane_choice(profile: commands::Profile, groups: u64, plans: Vec<batch::Plan>) -> Result<(Choice, batch::Plan)> {
    let mut last = "no plan of the lanes".into();
    for lanes in plans {
        match (commands::Profile { lanes: Some(lanes.commands), ..profile }).for_context(groups) {
            Ok(choices) => return Ok((choices.last().copied().ok_or("no Direct command plans")?, lanes)),
            Err(e) => last = e,
        }
    }
    Err(format!("the programs of several lanes do not fit: {last}").into())
}

/// What the owner takes for itself beside the command memory and the H6 coefficients: the setup
/// pages, and what an owner that routes experts adds.
// TODO(rusty-bends-overhaul): never less than the SDK allocates for either owner.
pub(super) fn setup_bytes(l: &Layout, plan: StockCommandPlan) -> u64 {
    let stock = plan.allocation_bytes() - plan.shared_bytes();
    stock + if l.geom.experts > 0 { crate::engine::direct_experts::routes::SETUP } else { 0 }
}

// The stock owner reserves two setup pages in addition to the command
// arena and one H6 coefficient table. All model allocations precede serving.
// TODO(rusty-bends-overhaul): account for every byte including page padding.
pub(super) fn memory(
    l: &Layout,
    extra: u64,
    plan: StockCommandPlan,
) -> Result<(DagConfig, [u64; 5])> {
    let native = l.recurrence_bytes();
    // Retained FP8 attention values, outside the layout's slab.
    let values8 = step::pages::values8_bytes(l);
    let room = l
        .bytes
        .checked_add(extra)
        .and_then(|b| b.checked_add(native))
        .and_then(|b| b.checked_add(values8))
        .and_then(|b| b.checked_next_multiple_of(4096))
        .ok_or("Direct NIC size overflow")?;
    let cfg = DagConfig {
        hbm_bytes: room,
        shared_bytes: plan.shared_bytes(),
    };
    let cfg = if l.geom.experts > 0 { cfg.validate_compact()? } else { cfg.validate()? };
    let state = l
        .state_end
        .checked_sub(l.weight_bytes)
        .and_then(|b| b.checked_sub(l.kv_bytes))
        .ok_or("bad Direct state size")?;
    let reserved = plan
        .shared_bytes()
        .checked_add(setup_bytes(l, plan))
        .and_then(|b| b.checked_add(H6_BYTES))
        .ok_or("shared budget overflow")?;
    let scratch = l
        .bytes
        .checked_sub(l.state_end)
        .and_then(|b| b.checked_add(native))
        .and_then(|b| b.checked_add(values8))
        .ok_or("bad Direct scratch size")?;
    let ledger = [
        l.weight_bytes,
        l.kv_bytes,
        state,
        scratch,
        cfg.hbm_bytes - l.bytes - native - values8 + reserved,
    ];
    if ledger.iter().sum::<u64>() != room + reserved {
        return Err("Direct HBM accounting mismatch".into());
    }
    Ok((cfg, ledger))
}

/// What a load is for.
pub(super) enum Work<'a> {
    /// One request after another.
    Requests { started: SyncSender<Prepared>, requests: Receiver<Ask> },
    /// Several lanes (`cfg.lanes`), served by `serve`. `parent`: the process that holds the card's
    /// queue for this one.
    Lanes { parent: Option<u32>, serve: Serve<'a> },
}

pub(super) fn run(load: Load, purpose: Work<'_>) -> Result<()> {
    use crate::engine::fp8_pack;
    let cfg = &load.cfg;
    let mut h = vec![];
    fs::File::open(&load.h6)?
        .take(H6_BYTES + 1)
        .read_to_end(&mut h)?;
    let tables = Coefficients::verify(H6_VERSION, &h)?;
    let source = load.proposals.name();
    if load.proposals.seed().is_some_and(|k| !matches!(k, 7 | 15)) {
        return Err("invalid Direct DFusion seed width".into());
    }
    let steer_layer = load.steer.as_ref().map(|p| p.layer);
    let (gs, layout) =
        load.proposals
            .layout_observed_steered(&load.model, cfg.max_ctx, keeps(cfg), tall(cfg), observed(cfg), steer_layer)?;
    let steer_plan = crate::engine::direct_steer::SteerPlan::validate(
        cfg.steer_file.as_ref(),
        load.model.hidden,
        load.model.hidden,
        load.model.n_layers as usize,
        1,
        layout.prompt_rows.max(layout.step_rows).max(1),
        &cfg.kernels_dir,
        load.calib.is_some(),
    )?;
    if layout.seed != load.proposals.target_only() || layout.context() != cfg.max_ctx {
        return Err("Direct layout does not match its proposal source".into());
    }
    if layout.context() < layout.program() {
        eprintln!(
            "[gaudium] Direct {source}: a context of {} positions runs the {}-position programs; its K/V caches and paged attention cover {} rows, its RoPE tables {}",
            layout.context(),
            layout.program(),
            layout.kv_rows(),
            layout.program(),
        );
    }
    if !layout.seed && layout.long() {
        eprintln!(
            "[gaudium] Direct {source}: the drafter reads the last {} positions, the model all {}",
            load.proposals.drafter().map_or(0, |d| d.window()),
            layout.context(),
        );
    }
    if let Some(line) = load.rope.extended(cfg.max_ctx) {
        eprintln!("[gaudium] Direct {source}: {line}");
    }
    let taps = taps_of(cfg, &load.model)?;
    require_profile(taps.as_ref(), load.nic.is_some())?;
    let extra = taps.as_ref().map_or(0, DirectPlan::hbm_bytes);
    let tower = vision_tower(cfg, load.vision.as_ref())?;
    // a worker parks what its parent planned and admitted (`park_told`)
    let park = park_plan(cfg, &load.model, &load.proposals, load.nic.is_some())?;
    let profile = command_profile(&load.model, &layout, keeps(cfg), load.vision.is_some(), tower.as_ref(), park.as_ref())?;
    if matches!(purpose, Work::Lanes { .. }) != (cfg.lanes > 1) {
        return Err("a load of several lanes needs a server of them".into());
    }
    let (choices, lanes) = if cfg.lanes > 1 {
        let tapped = batch::Tapped::of(taps.as_ref());
        let (choice, lanes) = lane_choice(profile, layout.paged_groups(), batch::Plan::of(cfg, &load.model, &layout, tapped)?)?;
        let alone = profile.for_context(layout.paged_groups())?;
        let gone = alone.last().map_or(vec![], |full| choice.left_out(*full));
        if !gone.is_empty() {
            eprintln!("[gaudium] Direct {source}: beside the lanes' programs the prompts do without these optional ones: {}", gone.join(", "));
        }
        (vec![choice], Some(lanes))
    } else {
        (profile.for_context(layout.paged_groups())?, None)
    };
    if park.is_some() {
        let bare = command_profile(&load.model, &layout, keeps(cfg), load.vision.is_some(), tower.as_ref(), None)?
            .for_context(layout.paged_groups())?;
        let [a, b] = [&bare, &choices].map(|c| c.last().map_or(0, |c| c.coverage.mask()));
        if a != b {
            eprintln!("[gaudium] Direct {source} prefix park: its copies leave command sets {:03x} where the load prepares {a:03x} without them", b);
        }
    }
    let offers = choices.iter().map(|c| c.plan).collect::<Vec<_>>();
    let largest = *offers.last().ok_or("no Direct command plans")?;
    let (mut config, _) = memory(&layout, extra, largest)?;
    config.hbm_bytes += encoder_split(tower.as_ref())?.iter().sum::<u64>();
    config.hbm_bytes += park.as_ref().map_or(0, ParkPlan::bytes);
    config.hbm_bytes += lanes.as_ref().map_or(0, batch::Plan::total);
    let routed = layout.geom.experts > 0;
    let config = if routed { config.validate_compact()? } else { config.validate()? };
    let mut encoder = match (&load.vision, &tower) {
        (Some(vs), None) => Some(Encoder::Host(Box::new(HostVision::load(
            &crate::safetensors::SafetensorsStore::open(&cfg.model_dir).map_err(|e| e.to_string())?,
            vs,
            cfg.vision_host_budget_bytes,
        )?))),
        _ => None,
    };
    let images = if routed { Some(crate::engine::direct_experts::routes::Images::checked(load.nic.clone())?) } else { None };
    let mut kept = KeptImages::default();
    let (_guard, lease) = match &purpose {
        Work::Lanes { parent, .. } => crate::engine::direct_owner::acquire(*parent)?,
        Work::Requests { .. } => Lease::acquire_for(load.remote.as_ref().and_then(|r| r.queue_member))?,
    };
    if let Some(remote) = &load.remote {
        remote.inherit_queue_membership()
    }
    // SCAL can hold the device for several seconds before open returns.
    // This worker owns the grant. The HTTP parent keeps its UI profile.
    let live = crate::live_report::LiveReporter::for_active_device(&cfg.model_dir);
    live.set_phase("loading", format!("opening Direct {source}"));
    crate::engine::direct_hbm::check_free(config.hbm_bytes.saturating_add(config.shared_bytes))?;
    let arcs = VerifiedArcs::default();
    let mut s = match (&images, &load.nic) {
        (Some(images), _) => {
            // the largest command area the card has room for
            let sizes = offers.iter().rev().map(|p| DagConfig { hbm_bytes: config.hbm_bytes, shared_bytes: p.shared_bytes() }.into()).collect::<Vec<_>>();
            images.open(&sizes, &lease, &arcs)?
        }
        (None, Some(path)) => nic::open(path, config.hbm_bytes, &offers, &lease, &arcs)?,
        (None, None) => DagSession::open_stock_sram_planned(config.hbm_bytes, &offers)?,
    };
    live.set_phase("loading", format!("preparing Direct {source} programs"));
    let mut hooks = None;
    // (what reads the steps of several lanes)
    let mut readers = None;
    let work = (|| -> Result<()> {
        lease.verify()?;
        if s.has_compact_mme() != routed || fs::read_to_string("/proc/self/maps")?.contains("libSynapse.so") {
            return Err(format!("Direct {source} needs an isolated {} MME owner", if routed { "Compact" } else { "stock" }).into());
        }
        let choice = choices
            .iter()
            .find(|c| c.plan.shared_bytes() == s.shared_bytes())
            .copied()
            .ok_or("unrecognized Direct command capacity")?;
        let coverage = choice.coverage;
        let report = plan(&layout, extra, tower.as_ref(), park.as_ref(), lanes.as_ref(), choice.plan)?;
        let ledger = report.totals();
        super::engine::publish(&report, &live);
        s.set_completion_spin_limit(Duration::from_millis(10))?;
        crate::engine::direct_trace::configure_sob_audit(&mut s)?;
        let slab = s.alloc_hbm(layout.bytes)?;
        let scratch = match layout.recurrence_bytes() {
            0 => None,
            n => Some(s.alloc_hbm(n)?),
        };
        let values8 = match step::pages::values8_bytes(&layout) {
            0 => None,
            n => Some(s.alloc_hbm(n)?.span()),
        };
        if let Some(scratch) = scratch {
            lease.before_program()?;
            s.upload_range(scratch, 0, &step::chunk::identity(layout.prompt_rows))?;
        }
        let scratch = scratch.map(|b| b.span());
        lease.before_program()?;
        s.install_h6(&tables)?;
        let mut lib = step::Library::new();
        if routed {
            lease.before_program()?;
            lib.route_into(crate::engine::direct_experts::routes::Routes::open(&mut s)?);
        }
        // (a product of an owner that routes experts reads at most 256 rows from SRAM)
        let local = if layout.long() && !routed {
            let bytes = super::layout::Local::bytes(load.model.fp8_weights, layout.half_attention());
            if s.sram_remaining() < bytes + super::clear::LONG_TILE {
                return Err("Direct prompt and zero tile exceed SRAM".into());
            }
            let buf = s.alloc_sram_aligned(bytes, 128)?;
            if cfg.verbose {
                eprintln!("[gaudium] prompt SRAM remaining {}", s.sram_remaining());
            }
            Some(super::layout::Local::new(
                buf.span(),
                load.model.fp8_weights,
                layout.half_attention(),
                &layout.geom,
            )?)
        } else {
            None
        };
        // Probability slots of the 512-row attention pipeline.
        let prob_sram = if layout.long()
            && layout.tall()
            && layout.half_attention()
            && step::pages::sram_prob()
        {
            let bytes = step::pages::prob_sram(layout.geom.heads());
            if s.sram_remaining() < bytes + super::clear::LONG_TILE {
                return Err("Direct attention probabilities and zero tile exceed SRAM".into());
            }
            let buf = s.alloc_sram_aligned(bytes, 128)?;
            if cfg.verbose {
                eprintln!("[gaudium] attention SRAM remaining {}", s.sram_remaining());
            }
            Some(buf.span())
        } else {
            None
        };
        let mut prompt_stages = Vec::new();
        let mut tall_stages = None;
        let mut glue = false;
        let mut programs = vec![];
        let mut sites = Sites::new();
        let mut readout_parts = vec![];
        let mut samples = vec![];
        let prompt_stages_each = stagger::stages(&layout);
        // Over FP8 K/V every position runs the paged attention: the one-page programs of the
        // first 4,096 positions, their paired and batched prompt tiles and their short views read
        // a BF16 cache, and are not prepared.
        let kv8 = layout.kv8();
        let mut whole_graphs = vec![];
        for (w, g) in gs {
            check_stop()?;
            // A verify width the load never runs only shapes its layout.
            if matches!(w, 8 | 16) && !load.proposals.verifies(w) {
                continue;
            }
            // (the lanes' steps have programs of their own)
            if w <= 16 && lanes.is_some() {
                continue;
            }
            if w == ROWS as u32 && layout.pairs() {
                for &kind in Pair::kinds(&layout) {
                    let mut v = layout.bind(slab.span(), w, false)?;
                    v.native = scratch.filter(|_| kind != Pair::Serial);
                    let second = scratch.filter(|_| kind == Pair::Both);
                    let full = stagger::paired(&g, v, second, &mut lib, &cfg.kernels_dir)?;
                    v.attention = Attention::Early;
                    let early = stagger::paired(&g, v, second, &mut lib, &cfg.kernels_dir)?;
                    if full.len() != prompt_stages_each || early.len() != full.len() {
                        return Err("incomplete paired prompt".into());
                    }
                    let needed = match kind {
                        Pair::First | Pair::Serial => Group::Tail2K,
                        Pair::Both => Group::Paired2K,
                    };
                    let middle = if coverage.has(needed) {
                        v.attention = Attention::K2;
                        let m = lib.alternative(|lib| {
                            stagger::paired(&g, v, second, lib, &cfg.kernels_dir)
                        })?;
                        if m.len() != full.len() {
                            return Err("missing paired prompt stage".into());
                        }
                        Some(m.into_iter())
                    } else {
                        None
                    };
                    prompt_stages.push((kind, full, early, middle));
                }
            }
            if w == 512 && tall_pairs(&layout) {
                // Both tiles repeat the full-view 512-row lowering. The later
                // one keeps private activations and reads its projection
                // inputs from memory, since one bank of SRAM holds one tile.
                let mut a = layout.bind(slab.span(), w, false)?;
                a.pair = true;
                a.local = local.map(|l| l.rows(w)).transpose()?;
                if batched_stream(layout.long(), w, Attention::Full) {
                    a.native = scratch;
                }
                let b = super::layout::Views {
                    odd: true,
                    local: None,
                    ..a
                };
                let mut first = lib.alternative(|lib| {
                    step::lower(&g, a, lib, &cfg.kernels_dir, load.vision.is_some())
                })?;
                let mut second = lib.alternative(|lib| {
                    step::lower(&g, b, lib, &cfg.kernels_dir, load.vision.is_some())
                })?;
                if step::pages::tall_glue() && layout.half_attention() {
                    for (parts, v) in [(&mut first, a), (&mut second, b)] {
                        let calls = step::pages::glue(
                            &layout,
                            v,
                            &mut lib,
                            &cfg.kernels_dir,
                            prob_sram,
                            values8,
                        )?;
                        step::tall::attach(parts, calls)?;
                    }
                    glue = true;
                }
                tall_stages = Some(step::tall::plan_for(first, second, layout.seed)?);
            }
            if layout.packs() {
                let views = super::layout::Views { attention: Attention::Early, packed: true, ..layout.bind(slab.span(), w, false)? };
                programs.push(((w, false, Attention::Early), Use::Packed, step::lower(&g, views, &mut lib, &cfg.kernels_dir, load.vision.is_some())?));
                if w == 512 && !layout.tall() {
                    continue;
                }
            }
            if matches!(w, 1 | 8 | 16) {
                let mut parts = step::lower(
                    &super::sampler::graph(w, layout.geom.vocab),
                    layout.bind(slab.span(), w, false)?,
                    &mut lib,
                    &cfg.kernels_dir,
                    false,
                )?;
                if parts.len() != 1 || parts[0].len() != 20 {
                    return Err("sample graph changed".into());
                }
                samples.push((w, parts.pop().unwrap()));
            }
            for odd in [false, true] {
                for view in [
                    Attention::Full,
                    Attention::Early,
                    Attention::K1,
                    Attention::K2,
                    Attention::K3,
                ] {
                    // Lower both original views to preserve kernel packing, the
                    // mandatory fresh native prompts and both draft heads.
                    if (w == 512 || kv8) && view != Attention::Full {
                        continue;
                    }
                    check_stop()?;
                    let keep = coverage.includes(w, view);
                    let original = matches!(view, Attention::Full | Attention::Early);
                    if !keep && !original {
                        continue;
                    }
                    let mut views = layout.bind(slab.span(), w, odd)?;
                    views.attention = view;
                    if matches!(w,256|512) && view == Attention::Full {
                        views.local = local.map(|l| l.rows(w)).transpose()?;
                    }
                    if batched_stream(layout.long(), w, view) {
                        views.native = scratch;
                    }
                    let lower = |lib: &mut step::Library| {
                        step::lower(&g, views, lib, &cfg.kernels_dir, load.vision.is_some())
                    };
                    let mut parts = if original {
                        lower(&mut lib)?
                    } else {
                        lib.alternative(lower)?
                    };
                    if matches!(w, 8 | 16) && !layout.seed {
                        let full = parts.pop().ok_or("missing readout")?;
                        if !full.is_readout() {
                            return Err("missing full projection".into());
                        }
                        // The block is called with zero input offset, hence uses the short graph
                        // where there is one.
                        if view == if kv8 { Attention::Full } else { Attention::Early } {
                            views.shortlist = true;
                            let mut alt =
                                step::lower(&g, views, &mut lib, &cfg.kernels_dir, load.vision.is_some())?;
                            let slim = alt.pop().ok_or("missing small projection")?;
                            if !slim.is_readout()
                                || slim.len() != full.len()
                                || slim.tiles() >= full.tiles()
                                || alt.len() != parts.len()
                                || !alt
                                    .iter()
                                    .zip(&parts)
                                    .all(|(u, v)| u.tiles() == v.tiles() && u.len() == v.len())
                            {
                                return Err("head selectivity failed".into());
                            }
                            readout_parts.push(((w, odd), full, slim));
                        }
                    }
                    if load.calib.is_some() && matches!(w, 64 | CALIBRATED) {
                        sites.insert((w, odd, view), step::sites::sites(&g, views, &parts, &load.model)?);
                    }
                    if keep {
                        programs.push(((w, odd, view), Use::Serial, parts));
                    }
                    if scratch.is_some() && matches!(w, 128 | 256) && view == Attention::Early && !odd {
                        views.native = scratch;
                        let fast =
                            step::lower(&g, views, &mut lib, &cfg.kernels_dir, load.vision.is_some())?;
                        programs.push(((w, odd, view), Use::Batched, fast));
                    }
                }
            }
            if w <= 16 {
                whole_graphs.push((w, g));
            }
        }
        // The steps past the short views run in whole programs. Without room for those over the whole
        // context the programs `alone` run them, and the paged ones of their attention.
        let (mut alone, mut steps) = (vec![], None);
        // (the verify steps, the usual ones of a load with a drafter, before the one-row steps)
        whole_graphs.sort_by_key(|(w, _)| std::cmp::Reverse(*w));
        if step::whole::applies(&layout) && !whole_graphs.is_empty() {
            let graphs: Vec<_> = whole_graphs.iter().map(|(w, g)| (*w, g)).collect();
            (alone, programs) = programs.into_iter().partition(|p| p.0.0 <= 16 && p.0.2 == Attention::Full);
            let mut tables = step::Tables::default();
            programs.iter().flat_map(|p| &p.2).try_for_each(|p| tables.add(p))?;
            let late = alone.iter().flat_map(|p| &p.2);
            steps = Some(step::whole::Steps::plan(&graphs, &layout, slab.span(), &mut lib, &cfg.kernels_dir, tables, late)?);
        }
        lease.before_program()?;
        let mut long_plan = layout
            .long()
            .then(|| {
                step::pages::Plan::new(
                    &layout,
                    slab.span(),
                    &mut lib,
                    &cfg.kernels_dir,
                    prob_sram,
                    values8,
                    choice.forms,
                )
            })
            .transpose()?;
        if let Some(p) = &mut long_plan {
            p.trim(|w| load.proposals.verifies(w));
        }
        // the paged attention of the steps `alone`
        let mut stepwise = vec![];
        if let (Some(_), Some(p)) = (&steps, &mut long_plan) {
            stepwise.extend([1, 8, 16].map(|w| p.split_off(w)));
        }
        let lane_slots = match &lanes {
            Some(p) => p.kernels(&mut lib, &cfg.kernels_dir)?,
            None => vec![],
        };
        let kernels = lib.stage(&mut s)?;
        let mut pages = long_plan
            .map(|p| p.prepare(&mut s, &kernels, &lease))
            .transpose()?;
        if pages.is_some() && cfg.verbose {
            eprintln!(
                "[gaudium] Direct long attention programs: {:?}",
                s.command_footprint()
            );
            for (kind, [n, calls, used]) in pages.as_ref().map(|p| p.census()).into_iter().flatten() {
                eprintln!("[gaudium] Direct long attention {kind}: {n} programs, {calls} calls, {used} command pages");
            }
        }
        let mut code = BTreeMap::new();
        let mut readouts = BTreeMap::new();
        for (key, full, shortlist) in readout_parts {
            lease.before_program()?;
            let full = full.build(&mut s, &kernels)?;
            lease.before_program()?;
            let shortlist = shortlist.build(&mut s, &kernels)?;
            readouts.insert(key, DraftHeads { full, shortlist });
        }
        if readouts.len() != if layout.seed { 0 } else { 2 * [8, 16].iter().filter(|&&w| load.proposals.verifies(w)).count() } {
            return Err("missing drafter readout".into());
        }
        let mut sampled = BTreeMap::new();
        for (w, part) in samples {
            lease.before_program()?;
            sampled.insert(w, part.build(&mut s, &kernels)?);
        }
        let mut batched = BTreeMap::new();
        let mut packed = BTreeMap::new();
        let mut bank: Vec<(&step::Section, Rc<Compiled>)> = Vec::new();
        for &((w, odd, view), form, ref parts) in &programs {
            let before = s.free_command_pages();
            let list = prepare_parts(&mut s, &kernels, &lease, &mut bank, (w, odd), layout.only_pages(w), parts, cfg.verbose)?;
            if cfg.verbose {
                eprintln!("[gaudium] Direct program T{w}, odd={odd}, attention={view:?}, batched={}, packed={}, pages={}", form == Use::Batched, form == Use::Packed,  before-s.free_command_pages());
            }
            match form {
                Use::Batched => batched.insert(w, list),
                Use::Packed => packed.insert(w, list),
                Use::Serial => code.insert((w, odd, view), list),
            };
        }
        let mut paired = BTreeMap::new();
        for (kind, full, early, mut middle) in prompt_stages {
            let before = s.free_command_pages();
            let mut stages = Vec::with_capacity(prompt_stages_each);
            for (index, (a, b)) in full.into_iter().zip(early).enumerate() {
                if a.has_attention() != b.has_attention() {
                    return Err("mismatched paired attention stages".into());
                }
                let mut prepare = |stage: stagger::Stage| -> Result<Compiled> {
                    lease.before_program()?;
                    stage
                        .prepare(&mut s, &kernels)
                        .map_err(|e| format!("paired stage {index}: {e}").into())
                };
                let mid = if let Some(seq) = &mut middle {
                    let m = seq.next().ok_or("missing middle stage")?;
                    if m.has_attention() != a.has_attention() {
                        return Err("mismatched middle attention".into());
                    }
                    m.has_attention().then(|| prepare(m)).transpose()?
                } else {
                    None
                };
                let regular = prepare(a)?;
                let compact = (coverage.has(Group::Pairs) && b.has_attention())
                    .then(|| prepare(b))
                    .transpose()?;
                stages.push(PairStage {
                    full: regular,
                    early: compact,
                    middle: mid,
                });
            }
            if cfg.verbose {
                let full: usize = stages.iter().map(|p| p.full.program.command_pages()).sum();
                let early: usize = stages
                    .iter()
                    .flat_map(|p| &p.early)
                    .map(|p| p.program.command_pages())
                    .sum();
                let middle: usize = stages
                    .iter()
                    .flat_map(|p| &p.middle)
                    .map(|p| p.program.command_pages())
                    .sum();
                eprintln!(
                    "[gaudium] Direct paired {kind:?}, pages={}, full={full}, early={early}, middle={middle}",
                    before - s.free_command_pages()
                );
            }
            paired.insert(kind, stages);
        }
        let batches = if scratch.is_some() && !kv8 { 2 } else { 0 };
        let pairs = if layout.pairs() { Pair::kinds(&layout).len() } else { 0 };
        if (paired.len(), batched.len()) != (pairs, batches) {
            return Err("missing prompt program".into());
        }
        let tall = match tall_stages {
            Some(stages) => {
                let before = s.free_command_pages();
                if cfg.verbose {
                    eprintln!("[gaudium] Direct paired T512, {} stages, {before} free pages", stages.len());
                }
                let mut steps = Vec::with_capacity(stages.len());
                for (index, stage) in stages.into_iter().enumerate() {
                    lease.before_program()?;
                    steps.extend(
                        stage
                            .prepare(&mut s, &kernels)
                            .map_err(|e| format!("paired 512-row stage {index}: {e}"))?,
                    );
                }
                if cfg.verbose {
                    eprintln!(
                        "[gaudium] Direct paired T512, stages={}, pages={}",
                        steps.len(),
                        before - s.free_command_pages()
                    );
                }
                Some(steps)
            }
            None => None,
        };
        let (of_one, of_lanes) = if cfg.lanes > 1 { (None, taps) } else { (taps, None) };
        if let Some(plan) = of_one {
            lease.before_program()?;
            hooks = Some(nic::Hooks::bind(
                &layout,
                &mut s,
                &arcs,
                slab,
                plan,
                &cfg.model_dir,
                load.model.fp8_weights,
            )?);
        }
        if let (Some(vs), Some(tower)) = (&load.vision, tower) {
            lease.before_program()?;
            live.set_phase("loading", format!("loading Direct {source} vision tower"));
            let store = crate::safetensors::SafetensorsStore::open(&cfg.model_dir).map_err(|e| e.to_string())?;
            let before = s.free_command_pages();
            encoder = Some(Encoder::Card(QwenVision::load(&mut s, &cfg.kernels_dir, &store, vs, tower, None)?));
            eprintln!("[gaudium] Direct {source} vision tower: {} command pages, {} left", before - s.free_command_pages(), s.free_command_pages());
        }
        lease.before_program()?;
        let clear = super::clear::Reset::build(&mut s, slab, &layout, &lease)?;
        lease.before_program()?;
        let before_cache = s.free_command_pages();
        let cache = super::reuse::Reuse::build(&mut s, &layout, slab.span(), load.model.fp8_weights, park, &lease)
            .map_err(|e| format!("Direct prefix programs: {e}"))?;
        let prefix_pages = before_cache - s.free_command_pages();
        let disk = super::reuse::disk(&load, &layout, slab)?;
        let cache = match cache {
            Some(c) if lanes.is_none() => Some(c.with_host(&mut s, &layout, slab, &lease)?),
            cache => cache,
        };
        let cache = cache.map(|c| c.with_disk(disk)).transpose()?;
        let lanes = match &lanes {
            Some(p) => {
                lease.before_program()?;
                let lanes = batch::Lanes::prepare(p, &mut s, &kernels, &lane_slots, &layout, slab.span(), &clear)?;
                if let Some(plan) = of_lanes {
                    readers = Some(lanes.readers(plan, (slab, &layout), &cfg.model_dir, &mut s, &arcs)?);
                }
                Some(lanes)
            }
            None => None,
        };
        // Whatever else the load needs is prepared by now, and the plan has room for `alone`.
        let mut whole: BTreeMap<u32, ByWidth<[Vec<Part>; 2]>> = BTreeMap::new();
        let mut whole_pages = 0;
        if let Some(steps) = &mut steps {
            let order: Vec<u32> = steps.forms.iter().map(|f| f.groups).collect();
            let left = &mut steps.left;
            fill(
                &mut (&mut s, &mut bank),
                u32::try_from(layout.paged_groups())?,
                &order,
                |(s, bank), i| {
                    let before = s.free_command_pages();
                    let form = &steps.forms[i];
                    let made = whole_steps(s, &kernels, &lease, bank, &form.steps)?;
                    whole_pages += before - s.free_command_pages();
                    let room = made.is_some();
                    if !room {
                        form.steps.iter().for_each(|(t, _)| left.add(step::whole::kind(*t, "command pages"), form.groups.to_string()));
                    }
                    for (t, both) in made.into_iter().flatten() {
                        whole.entry(t).or_default().insert(form.groups, both);
                    }
                    Ok(room.then_some(()))
                },
                |(s, bank)| -> Result<()> {
                    for &((w, odd, view), _, ref parts) in &alone {
                        code.insert((w, odd, view), prepare_parts(s, &kernels, &lease, bank, (w, odd), false, parts, cfg.verbose)?);
                    }
                    if let Some(pages) = &mut pages {
                        for plan in stepwise {
                            pages.extend(plan.prepare(s, &kernels, &lease)?);
                        }
                    }
                    Ok(())
                },
            )?;
            eprintln!(
                "[gaudium] Direct {source} whole programs of steps, by rows and groups of {} positions: {}, {whole_pages} command pages; {}",
                step::pages::GROUP_ROWS,
                whole.iter().map(|(t, w)| format!("{t} rows over {:?}", w.widths())).collect::<Vec<_>>().join(", "),
                steps.left
            );
        }
        drop(bank);
        drop((programs, alone, steps));
        let mut actual = s.command_footprint();
        // (the whole steps take what the plan's programs leave)
        actual.command_pages -= whole_pages;
        choice.verify(actual)?;
        if cfg.verbose {
            eprintln!("[gaudium] Direct command plan {:03x}, arena={} bytes, command_pages={} code_windows={} allocation={} bytes, prefix_pages={prefix_pages}", coverage.mask(),
                s.shared_bytes(),actual.command_pages,actual.kernel_windows,choice.plan.allocation_bytes());
            eprintln!(
                "[gaudium] Direct {source} command pages free after load: {}",
                s.free_command_pages()
            );
        }
        let (observer, mut taps) = match hooks.as_mut() {
            Some(h) => (h.observer.as_mut(), Some(&mut h.readouts)),
            None => (None, None),
        };
        let mut runner = Runner {
            live: &live,
            remote: load.remote.as_deref(),
            s: &mut s,
            lease: &lease,
            slab,
            layout: &layout,
            pages,
            tall,
            glue,
            code,
            whole,
            paired,
            batched,
            packed,
            cost: Default::default(),
            sampled,
            readouts,
            clear,
            cache,
            images: None,
            rope_rows: crate::engine::rope::RopeRows::loaded(layout.program()),
            observer,
            reports: None,
            values8_done: step::pages::Values8::default(),
            draft_ring: load.proposals.drafter().map_or(0, |d| d.ring()),
            draft_window: load.proposals.drafter().map_or(0, |d| d.window() as usize),
            draft_skip: 0,
            calib: load.calib.clone().map(|c| Reading { sites, into: c, rows: 0 }),
            first_special: crate::tokenizer::tiktoken::first_added_token(&cfg.model_dir).unwrap_or(layout.vocab()),
            steer: None,
            steer_verified_steps: 0,
            last_prompt_tiles: (0, 0, None),
        };
        runner.verify()?;
        let act = fp8_pack::act_path_of(cfg);
        let quant = fp8_pack::cache_dir_of(cfg);
        live.set_phase("loading", format!("uploading Direct {source} weights"));
        Weights {
            live: &live,
            model: &cfg.model_dir,
            draft: match &load.proposals {
                super::engine::Proposals::Drafter { draft, block } => Some((draft.as_path(), block)),
                _ => None,
            },
            draft_act: cfg.step.draft_fp8_act.as_deref(),
            act: &act,
            quant: quant.as_deref(),
            cache: cfg.cache_dir.as_deref().filter(|_| !cfg.no_cache),
            rope: (&load.rope, cfg.max_ctx),
            verbose: cfg.verbose,
        }
        .upload(runner.s, slab, &layout, &load.model, &lease)?;
        if let Some(plan) = steer_plan {
            lease.before_program()?;
            let span_of = |name: &str| -> Result<g2cf_exec::arena::Span> {
                let f = layout.fields.get(name).ok_or_else(|| format!("missing steering field {name}"))?;
                Ok(slab.span().subspan(f.offset, f.bytes)?)
            };
            let zeros = layout.fields.get(super::layout::STEER_ZEROS).ok_or("missing #steer_zeros")?;
            runner.s.upload_range(slab, zeros.offset, &vec![0u8; zeros.bytes as usize])?;
            let spans = crate::engine::direct_steer::SteerSpans {
                r: span_of(super::layout::STEER_R)?,
                doses: span_of(super::layout::STEER_DOSE)?,
                out: None,
                prefill_dose: None,
                lanes: 1,
            };
            let rt = crate::engine::direct_steer::SteerRuntime::new(runner.s, slab, plan, spans)?;
            eprintln!(
                "[q3-direct] steering ready: patch='{}' layer={} hidden={}",
                rt.plan.steering.patch.name, rt.plan.layer, rt.plan.hidden
            );
            runner.steer = Some(rt);
        }
        lease.before_program()?;
        let (started, requests) = match (purpose, lanes) {
            (Work::Lanes { serve, .. }, Some(lanes)) => {
                let inputs = qwen_vl::lane_inputs(&mut encoder, cfg.lanes as usize)?;
                let card = if let Some(Encoder::Card(card)) = &encoder { Some(card) } else { None };
                let pictures = load.vision.as_ref().zip(inputs).map(|(spec, inputs)| batch::Pictures::new(cfg, spec, inputs, card));
                let mut server = batch::Server::new(&mut runner, lanes, &load, pictures, readers.as_mut(), ledger)?;
                live.set_phase("idle", "ready");
                serve(&mut server)?;
                drop(server);
                return runner.verify();
            }
            (Work::Requests { started, requests }, None) => (started, requests),
            _ => return Err("a load of several lanes needs a server of them".into()),
        };
        live.set_phase("idle", "ready");
        started
            .send(Prepared {
                profile: live.profile_handle(),
                ledger,
                tapped: taps.is_some(),
            })
            .map_err(|_| "Direct load cancelled")?;
        while let Some(ask) = direct_host::next_request(&requests, |stop| match runner.cache.as_mut() {
            Some(cache) => cache.idle(runner.s, &lease, stop),
            None => Ok(()),
        })? {
            let request = match ask {
                Ask::Generate(request) => *request,
                Ask::Embed(texts) => {
                    if let Err(e) = runner.answer(&load, encoder.as_mut().map(|e| (e, &mut kept)), texts) {
                        Failed::from(e).closed_as_usual()?;
                        break;
                    }
                    continue;
                }
            };
            let reply = request.reply.clone();
            live.begin_request(
                request.prompt.len() as u64,
                super::engine::label(load.model.family),
                if request.widths.is_empty() {
                    "K=0"
                } else {
                    source
                },
            );
            let mut result = runner.request(&load, encoder.as_mut().map(|e| (e, &mut kept)), request, taps.as_deref_mut());
            let steer_dirty = runner.steer_is_dirty();
            if let Some(cache) = runner.cache.as_mut() {
                // a cancelled pass keeps its drained rows unless steering changed mid-request
                let keep = matches!(result, Ok(Event::Done(..))) && !steer_dirty;
                cache.close(keep);
                if let Ok(Event::Done(_, _, prefix)) = &mut result {
                    *prefix = cache.stats();
                }
            }
            if let Some(observer) = runner.observer.as_deref_mut() {
                observer.finish()?;
            }
            live.end_request_with(match &result {
                Ok(Event::Done(r, ..)) if r.stopped_by_cancel => "cancelled",
                Ok(Event::Done(..)) => "done",
                _ => "error",
            });
            match result {
                Ok(event) => {
                    let _ = reply.send(Ok(event));
                }
                Err(e) => {
                    let _ = reply.send(Err(e.to_string()));
                    Failed::from(e).closed_as_usual()?;
                    break;
                }
            }
        }
        if runner.steer_verified_steps > 0 {
            eprintln!(
                "[q3-direct] GAUDIUM_STEER_VERIFY: {} steps verified, 0 mismatches",
                runner.steer_verified_steps
            );
        }
        runner.verify()
    })();
    // No command or readout may outlive any of its tensor bindings.
    live.set_phase("closing", format!("retiring Direct {source} hooks"));
    let retired = hooks.map(nic::Hooks::close).transpose().and(readers.map(|r| Ok(r.close()?)).transpose());
    live.set_phase("closing", format!("releasing Direct {source}"));
    if let Some(encoder) = encoder {
        encoder.release(&mut s);
    }
    let close = s.close();
    if retired.is_err() || close.is_err() {
        let why = format!(
            "Direct {source} teardown failed, NIC {retired:?}, owner {close:?}, request {work:?}"
        );
        return Err(keep_closed(&load.teardown, why).into());
    }
    work
}

// A linear verify step commits a contiguous prefix. Its last row supplies
// the next anchor, including when every candidate was accepted.
// TODO(rusty-bends-overhaul): no uncommitted position enters a readout,
// recurrence replay or the drafter's attention history.
pub(super) fn accept(ids: &[u32], predictions: &[u32]) -> Result<usize> {
    if ids.len() != predictions.len() || !matches!(ids.len(), 8 | 16) {
        return Err("invalid Direct verify width".into());
    }
    Ok(1 + ids[1..]
        .iter()
        .zip(predictions)
        .take_while(|(a, b)| a == b)
        .count())
}
// TODO(rusty-bends-overhaul): a seed chain starts at the committed anchor,
// fills the loaded verify rows and only indexes the vocabulary. A single
// row is legal only before any speculative step has left state to replay.
pub(super) fn seed_ids(chain: &[i32], anchor: u32, rows: usize, replay: bool, vocab: u32) -> Result<Vec<u32>> {
    if !matches!(rows, 8 | 16)
        || (chain.len() != rows && (replay || chain.len() != 1))
        || chain[0] != anchor as i32
        || anchor >= vocab
        || chain.iter().any(|id| !(0..vocab as i32).contains(id))
    {
        return Err(format!("invalid DFusion seed chain of {} rows", chain.len()).into());
    }
    Ok(chain.iter().map(|&id| id as u32).collect())
}
/// A fully drained target. Its rows have not been sampled or accepted yet.
pub(super) struct VerifiedBlock {
    pub pos: usize,
    pub odd: bool,
    pub inputs: Vec<u32>,
    pub votes: Vec<u32>,
}
impl VerifiedBlock {
    // TODO(rusty-bends-overhaul): the proposal and its drained verification
    // move together to the next cursor and opposite step parity, exactly once.
    pub(super) fn consume(
        self,
        pos: usize,
        odd: bool,
        widths: &[u64],
        limit: u64,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let w = self.votes.len();
        if self.pos != pos
            || self.odd != odd
            || self.inputs.len() != w
            || !matches!(w, 1 | 8 | 16)
            || (if widths.is_empty() {
                w != 1
            } else {
                !widths.contains(&(w as u64 - 1))
            })
            || pos.checked_add(w).is_none_or(|end| end as u64 > limit)
        {
            return Err("Direct successor does not match its verification".into());
        }
        Ok((self.inputs, self.votes))
    }
}

fn stopped(flag: &std::sync::atomic::AtomicBool) -> bool {
    signals::term_requested() || flag.load(std::sync::atomic::Ordering::Relaxed)
}
fn done(report: GenReport, vision: Option<VisionReport>) -> Event {
    Event::Done(Box::new(report), vision, None)
}

// TODO(rusty-bends-overhaul): only overlap a drained prefix with a
// strictly later tile. Join before publishing, cancellation or reuse.
fn overlap_radar<R>(
    old: Option<impl FnOnce() -> std::result::Result<(), String> + Send>,
    issue: impl FnOnce() -> Result<R>,
) -> Result<R> {
    let Some(task) = old else { return issue() };
    std::thread::scope(|scope| {
        let worker = std::thread::Builder::new()
            .name("prefill-radar".into())
            .spawn_scoped(scope, task)?;
        let tile = issue();
        worker.join().map_err(|_| "prefill radar thread failed")??;
        tile
    })
}

impl Runner<'_> {
    fn request(
        &mut self,
        load: &Load,
        encoder: Option<(&mut Encoder, &mut KeptImages)>,
        mut r: Request,
        mut readouts: Option<&mut Taps>,
    ) -> Result<Event> {
        use super::{readout::Readout, spec::WidthPolicy};
        let start = Instant::now();
        let p = &r.params;
        let prompt = r.prompt.len();
        let plain = r.widths.is_empty();
        // TODO(rusty-bends-overhaul): a seed request is the target's K=0 or
        // verifies exactly the loaded width, with chains only from the head, and every request
        // to a load without a drafter is the target's K=0.
        let seed_k = load.proposals.seed();
        if self.layout.seed != load.proposals.target_only()
            || r.widths.iter().any(|&k| !load.proposals.verifies(k as u32 + 1))
            || (seed_k.is_some() && r.widths.len() > 1)
        {
            return Err("Direct request does not match the loaded proposal source".into());
        }
        // A hot seed request. Its prompt, prefix and picks are those of K=0.
        let seeded = seed_k.is_some() && !plain;
        // Only a block drafter keeps a context of its own alongside the prompt.
        let spine = !plain && seed_k.is_none();
        // A drafter context pass writes ring slots (position mod ring rows).
        // Every slot of a pass that ends a full ring before the prompt does
        // is written again by a later pass of this prompt, so the final ring
        // and every read of it are unchanged.
        self.draft_skip = match self.draft_ring {
            0 => 0,
            _ if !draft_skip() => 0,
            ring => prompt.saturating_sub(ring as usize),
        };
        let label = match (load.model.fp8_weights, self.layout.kv8()) {
            (true, false) => "FP8",
            (false, false) => "BF16",
            (true, true) => "FP8 (FP8 K/V)",
            (false, true) => "BF16 (FP8 K/V)",
        };
        let method = if plain {
            format!("K=0 Direct {label}")
        } else if seeded {
            format!("dfusion seed K={} Direct {label}", r.widths[0])
        } else {
            format!(
                "{} K={} Direct {label}",
                load.proposals.drafter().map_or("", |d| d.method()),
                r.widths
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            )
        };
        let mut report = GenReport {
            prompt_tokens: prompt,
            method,
            ..GenReport::default()
        };
        let mut vision = None;
        let flag = &r.stop;
        let cancelled = || stopped(flag);
        if cancelled() || r.max_new == 0 {
            report.stopped_by_cancel = cancelled();
            return Ok(done(report, vision));
        }
        if let Some(observer) = self.observer.as_deref_mut() {
            observer.begin(prompt);
            self.reports = Some(Default::default());
        }
        let need = rope_need(prompt as u64, r.max_new as u64, &r.widths);
        if let Some(vs) = &load.vision {
            let images = if r.images.is_empty() {
                None
            } else {
                let t0 = Instant::now();
                let (encoder, kept) = encoder.ok_or("no Direct vision encoder")?;
                let count = r.images.len();
                let patches = r.images.iter().map(|i| (i.grid_h * i.grid_w) as u64).sum();
                let images = std::mem::take(&mut r.images);
                self.lease.before_program()?;
                let im = match Images::encode(encoder, kept, self.s, vs, &r.prompt, images, [self.layout.geom.vocab, self.layout.context()], &cancelled) {
                    Ok(im) => im,
                    Err(Fault::Device(e)) => return Err(format!("Direct vision encoder: {e}").into()),
                    Err(_) if cancelled() => {
                        report.stopped_by_cancel = true;
                        return Ok(done(report, None));
                    }
                    Err(Fault::Request(e)) => return Ok(Event::Rejected(e)),
                };
                vision = Some(VisionReport {
                    images: count,
                    reused_images: im.reused,
                    patches,
                    image_tokens: im.layout.image_tokens() as u64,
                    encode_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    rope_rows: self.layout.program(),
                    rope_delta: im.layout.delta,
                    ..Default::default()
                });
                Some(im)
            };
            let before = Instant::now();
            let written = self.install_positions(&load.model, &load.rope, r.positions, Some(vs.mrope_section), images, need)?;
            if let Some(v) = vision.as_mut() {
                v.rope_ms = before.elapsed().as_secs_f64() * 1000.0;
                v.rope_rows = written;
            }
        } else {
            self.install_positions(&load.model, &load.rope, r.positions, None, None, need)?;
        }
        let mut auto_probe = match load.remote.as_deref() {
            Some(c) if self.steer.is_some() => c.take_steer_auto(),
            Some(_) => None,
            None => r.steer_auto,
        };
        let (dose_cell, init_dose, steer_mark) = if auto_probe.is_some() {
            let cell = match load.remote.as_deref() {
                Some(c) => Some(c.steer_dose_cell()),
                None => r.steer_dose.as_deref(),
            };
            (cell, 0.0, None)
        } else {
            match load.remote.as_deref() {
                Some(c) if self.steer.is_some() => {
                    let cell = c.steer_dose_cell();
                    let snap = crate::engine::direct_steer::InitialDose::snapshot(
                        cell,
                        self.steer.as_ref().map(|rt| &rt.plan),
                    );
                    (Some(cell), snap.dose, snap.mark)
                }
                Some(_) => (None, 0.0, None),
                None => (r.steer_dose.as_deref(), r.init_steer_dose, r.steer_mark),
            }
        };
        if let Some(rt) = &mut self.steer {
            self.lease.before_program()?;
            // TODO(rusty-bends-overhaul): a failed initial steering dose H2D upload is a fatal
            // device error that ends the owner session, never a soft request rejection.
            rt.begin_request(self.s, 0, init_dose, self.images.is_some())?;
        }
        let marks = super::reuse::Marks::new(
            r.positions,
            steer_mark,
            self.images.as_ref().map_or(&[], |v| v.ids.as_slice()),
        );
        if let Some(cache) = self.cache.as_mut() {
            // parking copies go through the live state, which the reset clears next
            cache.before_reset(self.s, self.lease, &r.prompt, p.cache_prompt, &marks)?;
            report.park = cache.park_last();
        }
        self.reset()?;
        if let Some(cal) = &load.calib {
            let mut odd = false;
            let read = cal.run(&r.prompt, CALIBRATED as usize, &r.stop, |tokens, pos| {
                self.calibrate(tokens, pos, odd).map_err(|e| e.to_string())?;
                odd = !odd;
                self.live.prefill_progress((pos + tokens.len()) as u64);
                Ok(())
            })?;
            return Ok(done(GenReport { method: "FP8 calibration".into(), ..read }, None));
        }
        let mut reader = Readout::new(p, prompt, load.model.vocab);
        let remote = load.remote.as_deref();
        let device_sample = super::sampler::supported(p) && !remote.is_some_and(|c| c.needs_row());
        let needs_logits =
            !device_sample && remote.map_or_else(|| reader.needs_logits(), |c| c.needs_row());
        if device_sample {
            let d = crate::engine::qwen3::samp_rt::dev_params(p, load.model.vocab);
            self.put("samp_f", &d.f.map(f32::to_bits))?;
            self.put("samp_i", &d.i.map(|i| i as u32))?;
            self.put("samp_rsel", &[0])?;
        }
        let mut policy = WidthPolicy::with_cost(&r.widths, self.cost.clone());
        let mut pos = 0usize;
        let mut odd = false;
        if let Some(cache) = self.cache.as_mut() {
            let found = cache.begin(self.s, self.lease, &r.prompt, p.cache_prompt, spine, self.layout.seed, &marks)?;
            // Under a Phase-1 Mode::Auto probe, `verdict_row` MUST execute fresh in a prompt tile
            // (never skipped by prefix reuse or exact-end restore).
            if auto_probe.is_some_and(|(_, vrow)| found.rows > vrow) {
                cache.taint();
                self.reset()?;
                report.prefix_common = 0;
                report.reused_tokens = 0;
            } else {
                report.prefix_common = found.common as u64;
                report.reused_tokens = found.rows as u64;
                if found.rows > 0 {
                    pos = found.rows.min(prompt - 1);
                    odd = found.odd;
                }
                if let Some(row) = cache.save_row(prompt, &marks).filter(|_| p.cache_prompt) {
                    // a state saved below the prompt's end needs the drafter's rows before it
                    self.draft_skip = self.draft_skip.min(row.saturating_sub(self.draft_ring as usize));
                }
            }
        }
        if let Some(t) = readouts.as_mut() {
            // The paged cache retains exactly this prefix at its old
            // addresses. Other caches can rebind the same storage.
            let retained = if self.layout.long() {
                report.reused_tokens
            } else {
                0
            };
            t.begin(0, p.insight.clone(), retained)?;
        }
        if report.reused_tokens != 0 {
            self.live.set_cached(report.reused_tokens);
        }
        let mut previous = 0;
        let mut next = vec![];
        let mut decode = None;
        let mut tested = [0u64; 15];
        let mut accepted = [0u64; 15];

        let choose = |owner: &mut Self,
                      pos: usize,
                      generated: usize,
                      policy: &WidthPolicy|
         -> Result<usize> {
            if plain {
                return Ok(1);
            }
            if seeded {
                // One fixed width. Admission reserved its rows in the context.
                let rows = r.widths[0] + 1;
                if owner.layout.context().checked_sub(pos as u64) < Some(rows) {
                    return Err("Direct seed window past the context".into());
                }
                return Ok(rows as usize);
            }
            // The last drafter launch has drained, including on a restored prompt.
            // Decide how many proposals to check before starting the next target step.
            let room = owner
                .layout
                .context()
                .checked_sub(pos as u64)
                .ok_or("Direct cursor overflow")?;
            let left = r.max_new.saturating_sub(generated);
            let k = super::confidence::choose(&r.widths, room, left, |name, count| {
                owner.lease.before_program()?;
                owner.get(name, count)
            })?
            .unwrap_or_else(|| policy.choose(room));
            if !r.widths.contains(&k) {
                return Err("Direct width was not prepared".into());
            }
            Ok(k as usize + 1)
        };
        let mut ready: Option<VerifiedBlock> = None;
        let mut step_start = Instant::now();
        while report.generated_tokens.len() < r.max_new {
            if cancelled() {
                report.stopped_by_cancel = true;
                break;
            }
            let prefill = pos < prompt;
            let cached = prefill && report.reused_tokens == prompt as u64;
            let drained = if let Some(block) = ready.take() {
                if prefill {
                    return Err("unexpected verification during prefill".into());
                }
                let (inputs, target) = block.consume(pos, odd, &r.widths, self.layout.context())?;
                next = inputs;
                Some(target)
            } else {
                None
            };
            let tile = (prefill && !cached).then(|| self.next_tile(pos, prompt, odd));
            let w = if cached {
                1
            } else if let Some(tile) = tile {
                match tile {
                    NextTile::One(w) => w,
                    NextTile::Pair(_) => ROWS,
                    NextTile::Tall => 512,
                }
            } else if let Some(verified) = &drained {
                verified.len()
            } else if seeded && next.len() == 1 {
                1
            } else {
                during(Phase::Draft, || choose(self, pos, report.generated_tokens.len(), &policy))?
            };
            if ack_and_sync_steer(
                prefill && !cached,
                || {
                    Ok(remote
                        .map(|c| c.prompt_progress(pos as u64, report.reused_tokens))
                        .transpose()?
                        .unwrap_or(false))
                },
                || self.check_steer_live(dose_cell),
            )? {
                report.stopped_by_cancel = true;
                break;
            }
            if auto_probe.is_some()
                && (self.steer_is_dirty() || remote.is_some_and(|c| c.steer_live_overridden()))
            {
                auto_probe = None;
            }
            let pair = match tile {
                Some(NextTile::Pair(rows)) => Some(rows),
                _ => None,
            };
            let tall_pair = tile == Some(NextTile::Tall);
            let mut previous_keys = if prefill && !cached && pos != 0 && self.layout.long() {
                if let Some(tap) = readouts.as_deref_mut() {
                    self.lease.before_program()?;
                    tap.previous(self.s, 0, pos as u64)?
                } else {
                    None
                }
            } else {
                None
            };
            let prefill_start = pos;
            if let Some(rows) = pair {
                overlap_radar(previous_keys.take(), || {
                    self.paired_prompt(pos, &r.prompt[pos..pos + rows], spine)
                })?;
                // Continue from the second tile's logical input position. The
                // shared prefill exit still commits it, caches and emits once.
                pos += ROWS;
                odd = true;
                self.put("cursor", &[pos as u32])?;
            } else if tall_pair {
                overlap_radar(previous_keys.take(), || {
                    self.paired_tall(pos, &r.prompt[pos..pos + 1024], spine)
                })?;
                pos += 512;
                odd = true;
                self.put("cursor", &[pos as u32])?;
            }
            let covered = if prefill { (prompt - pos).min(w) } else { w };
            let mut ids = [0u32; 512];
            if prefill {
                ids[..covered].copy_from_slice(&r.prompt[pos..pos + covered]);
            } else {
                ids[..w].copy_from_slice(&next[..w]);
            }
            let t = w as u32;
            if !prefill && w > 1 && drained.is_none() {
                if let Some(c) = remote {
                    c.preview(&ids[..w])?;
                } else if p.ghost.is_some() {
                    let inputs = ids[..w].iter().map(|&x| x as i32).collect();
                    let room = (r.max_new - report.generated_tokens.len()) as u64;
                    r.reply
                        .send(Ok(Event::Preview(inputs, room)))
                        .map_err(|_| "Direct preview receiver closed")?;
                }
            }
            let mut votes = if cached {
                self.put("cursor", &[pos as u32])?;
                self.part(1, odd, RunPart::Head, 0)?;
                let vote = self.get("tokens", 1)?;
                if vote[0] >= self.layout.vocab() {
                    return Err("invalid cached prediction".into());
                }
                vote
            } else if prefill {
                let ans = if pair.is_some() || tall_pair {
                    self.prompt_votes(t, odd, covered, pos + covered == prompt, true)?
                } else {
                    overlap_radar(previous_keys.take(), || {
                        self.prompt(
                            &ids[..w],
                            pos as u32,
                            odd,
                            covered,
                            pos + covered == prompt,
                            spine,
                        )
                    })?
                };
                if let Some((reading_idx, vrow)) = auto_probe {
                    if prefill_start <= vrow && vrow < pos + covered {
                        auto_probe = None;
                        let (verdict, mark) = self.steer_eval_auto_1l(reading_idx, vrow)?;
                        if let Some(c) = remote {
                            c.steer_verdict(verdict.armed)?;
                        } else {
                            let _ = r.reply.send(Ok(Event::SteerVerdict(verdict.armed)));
                        }
                        if verdict.armed && verdict.dose != 0.0 {
                            // Armed: mirror dose into live cell, drop unsteered probe state, and
                            // restart prompt from row 0 at verdict.dose + fixed_dose_mark.
                            if let Some(cell) = dose_cell {
                                cell.store(verdict.dose.to_bits(), std::sync::atomic::Ordering::Relaxed);
                            }
                            if let Some(cache) = self.cache.as_mut() {
                                cache.taint();
                            }
                            let steered_marks = super::reuse::Marks::new(
                                r.positions,
                                mark,
                                self.images.as_ref().map_or(&[], |v| v.ids.as_slice()),
                            );
                            if let Some(cache) = self.cache.as_mut() {
                                cache.before_reset(self.s, self.lease, &r.prompt, p.cache_prompt, &steered_marks)?;
                                report.park = cache.park_last();
                            }
                            self.reset()?;
                            pos = 0;
                            odd = false;
                            report.prefix_common = 0;
                            report.reused_tokens = 0;
                            self.draft_skip = match self.draft_ring {
                                0 => 0,
                                _ if !draft_skip() => 0,
                                ring => prompt.saturating_sub(ring as usize),
                            };
                            if let Some(cache) = self.cache.as_mut() {
                                let found = cache.begin(
                                    self.s,
                                    self.lease,
                                    &r.prompt,
                                    p.cache_prompt,
                                    spine,
                                    self.layout.seed,
                                    &steered_marks,
                                )?;
                                report.prefix_common = found.common as u64;
                                report.reused_tokens = found.rows as u64;
                                if found.rows > 0 {
                                    pos = found.rows.min(prompt - 1);
                                    odd = found.odd;
                                }
                                if let Some(row) = cache.save_row(prompt, &steered_marks).filter(|_| p.cache_prompt) {
                                    self.draft_skip = self.draft_skip.min(row.saturating_sub(self.draft_ring as usize));
                                }
                            }
                            drop(previous_keys);
                            if let Some(t) = readouts.as_mut() {
                                let retained = if self.layout.long() {
                                    report.reused_tokens
                                } else {
                                    0
                                };
                                t.begin(0, p.insight.clone(), retained)?;
                            }
                            continue;
                        }
                    }
                }
                let may_store = crate::engine::direct_steer::prompt_may_store(self.steer_is_dirty());
                if let Some(cache) = self.cache.as_mut() {
                    if may_store {
                        let end = pos + covered;
                        // the state a cold read reaches at a boundary: a full pair, or two tiles where
                        // the pair holds image rows (any tile of a long context), with every drafter
                        // context row a resume reads
                        let pairs = pair.is_some() || tall_pair || self.layout.long() || self.images.is_some();
                        let drafted = self.draft_skip == 0 || end >= self.draft_skip.saturating_add(self.draft_window);
                        cache.part_done(self.s, self.lease, end, odd, pairs && drafted)?;
                        if end == prompt {
                            cache.save_end(self.s, self.lease, &r.prompt, odd)?;
                        }
                    } else {
                        cache.taint();
                    }
                }
                ans
            } else if let Some(verified) = drained {
                verified
            } else {
                self.before_step(pos)?;
                during(Phase::Verify, || self.launch(&ids[..w], pos as u32, odd, previous))?
            };
            drop(previous_keys);
            if prefill {
                self.live.prefill_progress((pos + covered) as u64);
                if let Some(c) = remote {
                    if pos + covered == prompt
                        && c.prompt_progress(prompt as u64, report.reused_tokens)?
                    {
                        report.stopped_by_cancel = true;
                        break;
                    }
                }
            }
            let mut committed = if prefill { covered } else { 0 };
            let mut pending = None;
            let first_output = report.generated_tokens.len();
            let mut outputs = Vec::with_capacity(w);
            if !prefill || pos + covered == prompt {
                part(Phase::Readout);
                let mut reading = self.measure();
                let first = if prefill { covered - 1 } else { 0 };
                if device_sample {
                    let width = if prefill { 1 } else { t };
                    let base = pos + first + 1;
                    if base
                        .checked_add(width as usize - 1)
                        .is_none_or(|n| n as u64 > self.layout.context())
                    {
                        return Err("sample cursor".into());
                    }
                    self.put("samp_pos0", &[base as u32])?;
                    let program = self.sampled.get(&width).ok_or("missing sampler graph")?;
                    self.lease.before_program()?;
                    if let (Some(begin), Some(stats)) = (reading, &mut self.reports) {
                        stats[0].prepare += begin.elapsed();
                    }
                    let rr = self.s.run(&program.program)?;
                    tally(&mut self.reports, &rr, false);
                    reading = self.measure();
                    if (rr.mme_patched, rr.mme_skipped, rr.mme_passthrough) != (0, 0, 0) {
                        return Err("sampler counts".into());
                    }
                    let ids = self.get("tokens", width)?;
                    if ids.iter().any(|&i| i >= self.layout.vocab()) {
                        return Err("invalid sampling result".into());
                    }
                    votes[first..covered].copy_from_slice(&ids);
                }
                for i in first..covered {
                    if cancelled() {
                        report.stopped_by_cancel = true;
                        break;
                    }
                    if i > first && votes[i - 1] != ids[i] {
                        break;
                    }
                    let mut logits = if needs_logits {
                        let row = if prefill { self.logits(1, 0)? } else { self.logits(t, i)? };
                        // The step is over: only this request ends, and the prompts kept of it go.
                        let Some(row) = row else {
                            return Ok(Event::Rejected(crate::engine::direct_batch_pick::NOT_FINITE.into()));
                        };
                        row
                    } else {
                        vec![]
                    };
                    let index = report.generated_tokens.len() + outputs.len();
                    let choice = if device_sample {
                        super::readout::Choice {
                            token: votes[i] as i32,
                            probabilities: None,
                        }
                    } else if let Some(c) = remote.filter(|_| needs_logits) {
                        let Some(token) = c.pick(votes[i] as i32, &logits)? else {
                            return Ok(Event::Rejected("Direct host selection refused".into()));
                        };
                        super::readout::Choice {
                            token,
                            probabilities: None,
                        }
                    } else {
                        match reader.pick(
                            &mut report,
                            index,
                            (pos + i + 1) as u32,
                            votes[i],
                            &mut logits,
                        ) {
                            Ok(v) => v,
                            Err(e) => return Ok(Event::Rejected(e)),
                        }
                    };
                    if !(0..self.layout.vocab() as i32).contains(&choice.token) {
                        return Err("out of range Direct target pick".into());
                    }
                    votes[i] = choice.token as u32;
                    let eos = p.stop_on_eos
                        && (load.model.eos_token_ids.contains(&choice.token)
                            || p.extra_eos_ids.contains(&choice.token));
                    outputs.push(choice);
                    committed = i + 1;
                    if eos {
                        report.stopped_by_eos = true;
                        break;
                    }
                    if index + 1 == r.max_new {
                        break;
                    }
                }
                if let (Some(begin), Some(stats)) = (reading, &mut self.reports) {
                    stats[0].readout += begin.elapsed();
                }
                part(Phase::Other);
                if outputs.is_empty() && report.stopped_by_cancel {
                    break;
                }
                if !prefill {
                    if w > 1 && committed > accept(&ids[..w], &votes)? {
                        return Err("accepted a rejected proposal".into());
                    }
                    if let Some(h) = readouts.as_deref_mut() {
                        self.lease.verify()?;
                        let delivery = h.stage(
                            self.s,
                            Step {
                                lane: 0,
                                pos,
                                width: t,
                                committed,
                                odd,
                            },
                        )?;
                        if remote.is_some()
                            // A sampled successor needs its predecessor's ACK before
                            // its synchronous candidate exchange on the same link.
                            && !p.dfusion.as_ref().is_some_and(|tap| tap.wants(report.launches + 1))
                            // Every seed chain is a synchronous exchange on that link.
                            && !seeded
                            && delivery.pending()
                            && !report.stopped_by_eos
                            && !report.stopped_by_cancel
                            && first_output + outputs.len() < r.max_new
                        {
                            pending = Some(delivery);
                        } else {
                            delivery.finish()?;
                        }
                    }
                }
                if let Some(stats) = &mut self.reports {
                    let [target, draft] = std::mem::take(stats);
                    if let Some(observer) = self.observer.as_deref_mut() {
                        let (position, rows) = if prefill {
                            (0, prompt as u32)
                        } else {
                            (pos, t)
                        };
                        observer.commit(
                            start.elapsed(),
                            position,
                            rows,
                            outputs.len(),
                            if prefill { report.reused_tokens } else { 0 },
                            target,
                            draft,
                        );
                    }
                }
                for item in outputs {
                    if let (Some(lp), Some(tap)) = (item.probabilities, &p.logprobs) {
                        tap.push(lp)
                    }
                    report.generated_tokens.push(item.token);
                    if remote.is_none() {
                        r.reply
                            .send(Ok(Event::Token(item.token)))
                            .map_err(|_| "Direct token receiver closed")?;
                    }
                }
                if let Some(tap) = p.dfusion.as_ref().filter(|_| remote.is_none()) {
                    if seed_k.is_none() {
                        tap.committed(
                            &report.generated_tokens[first_output..],
                            if prefill { 0 } else { w - 1 },
                        );
                    } else if seeded && !prefill {
                        // The committed prefix is the only supervision. The
                        // runtime labels any K=0 completion after the run.
                        tap.seed_progress(
                            &report.generated_tokens,
                            w - 1,
                            committed.saturating_sub(1),
                        );
                    }
                }
                // Defer only a probe-backed block with a successor. Final
                // frames and every prefill response stay synchronous.
                if let Some(c) = remote.filter(|_| pending.is_none()) {
                    let drafted = if prefill { 0 } else { w as u64 - 1 };
                    if c.block(
                        &report.generated_tokens[first_output..],
                        drafted,
                        p.insight.as_ref(),
                    )? {
                        report.stopped_by_cancel = true;
                    }
                }
                if prefill {
                    let now = Instant::now();
                    report.ttft_ms = (now - start).as_secs_f64() * 1000.;
                    self.live.first_token(Some(report.ttft_ms), 1);
                    report.prefill_tok_s =
                        (prompt as u64 - report.reused_tokens) as f64 / (now - start).as_secs_f64();
                    decode = Some(now);
                    step_start = now;
                } else {
                    report.launches += 1;
                    self.live
                        .step(committed as u64, w as u64 - 1, committed as u64 - 1);
                    if w > 1 {
                        let a = committed - 1;
                        report.drafted += w as u64 - 1;
                        report.draft_accepted += a as u64;
                        for x in &mut tested[..w - 1] {
                            *x += 1
                        }
                        for x in &mut accepted[..a] {
                            *x += 1
                        }
                        policy.observe(w as u64 - 1, a, step_start.elapsed().as_secs_f64() * 1000.);
                    }
                    if !plain {
                        step_start = Instant::now();
                    }
                }
            }
            if report.stopped_by_eos
                || report.stopped_by_cancel
                || report.generated_tokens.len() == r.max_new
            {
                break;
            }
            if pending.is_none() && cancelled() {
                report.stopped_by_cancel = true;
                break;
            }
            pos += committed;
            if prefill && pos < prompt {
                odd = !odd;
                continue;
            }
            let anchor = votes[committed - 1];
            let shortlist = spine && use_shortlist(&r.prompt, &report.generated_tokens, self.first_special);
            previous = if prefill { 0 } else { (committed - 1) as u32 };
            let advance = |owner: &mut Self| -> Result<Vec<u32>> {
                if seeded {
                    return Err("a seed chain never comes from a drafter program".into());
                }
                let mut ids = if prefill && !plain {
                    owner.put("tokens", &[anchor])?;
                    owner.put("a_out", &[0])?;
                    owner.put("cursor_out", &[pos as u32])?;
                    owner.recur(REPLAY, &[pos as u32])?;
                    owner.next(None, odd, anchor, shortlist)
                } else if plain {
                    Ok(vec![anchor])
                } else {
                    // Teacher-forced prefill and host sampling can override the
                    // graph's greedy accept. Replace the complete handoff before
                    // running the drafter. Replay uses step parity, not position.
                    if needs_logits || device_sample {
                        let uploading = owner.measure();
                        owner.put("tokens", &votes)?;
                        owner.put("a_out", &[previous])?;
                        owner.put("cursor_out", &[pos as u32])?;
                        if let (Some(begin), Some(stats)) = (uploading, &mut owner.reports) {
                            stats[1].upload += begin.elapsed();
                        }
                    }
                    owner.next(Some(t), odd, anchor, shortlist)
                }?;
                if let Some(tap) = p.dfusion.as_ref().filter(|tap| !plain && tap.due(report.launches)) {
                    use crate::dfusion::stream::{CANDIDATES, SCALES, SCORES};
                    // The head has drained. Reuse its existing persistent outputs.
                    // The next target launch consumes the usual verified anchor.
                    let began = Instant::now();
                    owner.lease.before_program()?;
                    let cand = owner.get("blk_cand", CANDIDATES as u32)?;
                    let scores = owner.get("blk_scores", SCORES as u32)?;
                    let rms = owner.get("D4_brms", SCALES as u32)?;
                    if let Some(c) = remote {
                        c.dfusion(&mut ids, &cand, &scores, &rms, began.elapsed())?;
                        tap.charge(began.elapsed());
                    } else {
                        tap.lattice(&mut ids, &cand, &scores, &rms, owner.layout.vocab(), report.launches)?;
                        tap.charge(began.elapsed());
                    }
                }
                Ok(ids)
            };
            if let Some(delivery) = pending {
                let host = remote.ok_or("missing Direct readout owner")?;
                let computed = host.while_delivering(
                    delivery,
                    &report.generated_tokens[first_output..],
                    t as u64 - 1,
                    p.insight.as_ref(),
                    |preview| {
                        if cancelled() {
                            return Ok(None);
                        }
                        part(Phase::Draft);
                        let mut inputs = advance(self)?;
                        let width = choose(self, pos, report.generated_tokens.len(), &policy)?;
                        part(Phase::Other);
                        if inputs.len() < width {
                            return Err("short Direct proposal".into());
                        }
                        inputs.truncate(width);
                        if width > 1 && preview.send(inputs.clone()).is_err() {
                            return Ok(None);
                        }
                        // No socket access, token pick, acceptance or state
                        // publication until the previous block has its ACK.
                        self.before_step(pos)?;
                        let votes = during(Phase::Verify, || self.launch(&inputs, pos as u32, !odd, previous))?;
                        Ok(Some(VerifiedBlock {
                            pos,
                            odd: !odd,
                            inputs,
                            votes,
                        }))
                    },
                )?;
                ready = computed.flatten();
                if ready.is_none() {
                    report.stopped_by_cancel = true;
                    break;
                }
            } else if seeded {
                part(Phase::Draft);
                let rows = r.widths[0] as usize + 1;
                // T=1 advances the full recurrent state. Once a block leaves
                // a checkpoint plus accepted rows we must keep replaying.
                let replay = report.drafted != 0;
                // Every program has drained. The parent of an isolated owner
                // holds the learned head, a local owner holds it itself.
                let chain = match (remote, p.dfusion.as_ref()) {
                    (Some(c), _) => c
                        .seed(rows)?
                        .ok_or_else(|| "the DFusion seed head refused the request".to_string()),
                    (None, Some(tap)) if !replay => tap.seed_or_anchor(&report.generated_tokens, rows),
                    (None, Some(tap)) => tap.seed_chain(&report.generated_tokens, rows),
                    (None, None) => Err("missing DFusion seed head".into()),
                };
                next = match chain.and_then(|c| seed_ids(&c, anchor, rows, replay, self.layout.vocab()).map_err(|e| e.to_string()))
                {
                    Ok(ids) => ids,
                    // Nothing is in flight: refuse the request, keep the owner.
                    Err(reason) => return Ok(Event::Rejected(reason)),
                };
                if !replay && next.len() > 1 {
                    // Skip replay exactly once at this cursor, even if the
                    // reply started with one or more target-only steps.
                    self.recur(REPLAY, &[pos as u32])?;
                }
                part(Phase::Other);
            } else {
                next = during(Phase::Draft, || advance(self))?;
            }
            odd = !odd;
        }
        if let Some(began) = decode {
            report.decode_ms = began.elapsed().as_secs_f64() * 1000.;
            let emitted = report.generated_tokens.len().saturating_sub(1) as f64;
            if report.launches > 0 {
                report.ms_per_step = report.decode_ms / report.launches as f64;
                report.tokens_per_launch = emitted / report.launches as f64;
                if report.decode_ms > 0.0 {
                    report.decode_tok_s = emitted * 1000. / report.decode_ms
                }
            }
        }
        if !plain && !report.stopped_by_cancel {
            self.cost = policy.into_cost();
        }
        report.accept_per_pos = accepted
            .iter()
            .zip(tested)
            .take_while(|(_, n)| *n > 0)
            .map(|(n, d)| *n as f64 / d as f64)
            .collect();
        Ok(done(report, vision))
    }
}

/// The step taps of a load.
pub(super) fn taps_of(cfg: &crate::engine::EngineConfig, model: &super::ModelSpec) -> Result<Option<DirectPlan>> {
    Ok(nic::plan(model, cfg.max_ctx, cfg.lanes, cfg.probes_file.as_deref())?)
}

/// Whether the steps of a load's one lane keep rows for the observatory. (Several lanes keep them in
/// buffers of their own.)
fn observed(cfg: &crate::engine::EngineConfig) -> bool {
    cfg.lanes <= 1 && crate::nic::options::get().observatory
}

fn require_profile(taps: Option<&DirectPlan>, profile: bool) -> Result<()> {
    Ok(crate::engine::insight::direct::stock::require_profile(taps, profile, "--direct-nic")?)
}

/// The memory of the lanes `cfg` asks for beside the load `one`, which read images with `vs` or text
/// alone, with the readers of `taps`.
pub(super) fn lanes_plan(
    cfg: &crate::engine::EngineConfig,
    model: &super::ModelSpec,
    one: &Layout,
    vs: Option<&crate::vision::VisionSpec>,
    taps: Option<&DirectPlan>,
) -> Result<crate::engine::mem_report::MemReport> {
    let cfg = &crate::engine::EngineConfig { vision_max_patches: if vs.is_some() { cfg.vision_max_patches } else { 0 }, ..cfg.clone() };
    let tower = vision_tower(cfg, vs)?;
    let profile = command_profile(model, one, false, vs.is_some(), tower.as_ref(), None)?;
    let (choice, lanes) = lane_choice(profile, one.paged_groups(), batch::Plan::of(cfg, model, one, batch::Tapped::of(taps))?)?;
    plan(one, taps.map_or(0, DirectPlan::hbm_bytes), tower.as_ref(), None, Some(&lanes), choice.plan)
}

pub(super) fn plans(
    cfg: &crate::engine::EngineConfig,
    model: &super::ModelSpec,
    source: &super::engine::Proposals,
    profile: bool,
    images: Option<bool>,
) -> Result<Vec<crate::engine::mem_report::MemReport>> {
    // A seed reserves the same command plans as DSpine: an upper bound of
    // its smaller program set, allocated and reported in full.
    let steer_layer = crate::engine::direct_steer::resolve_patch(cfg.steer_file.as_ref(), model)?
        .map(|p| p.layer);
    let (_, layout) = source.layout_observed_steered(model, cfg.max_ctx, keeps(cfg), tall(cfg), observed(cfg), steer_layer)?;
    let taps = taps_of(cfg, model)?;
    require_profile(taps.as_ref(), profile)?;
    let extra = taps.as_ref().map_or(0, |p| p.hbm_bytes());
    // Before alias selection reserve the maximum across both modes.
    // At worker binding admit only the configured embedding layout.
    let vs = (cfg.vision_max_patches > 0 && images != Some(false))
        .then(|| crate::vision::VisionSpec::from_model_dir(&cfg.model_dir))
        .transpose()?;
    if cfg.lanes > 1 {
        return Ok(vec![lanes_plan(cfg, model, &layout, vs.as_ref(), taps.as_ref())?]);
    }
    let tower = vision_tower(cfg, vs.as_ref())?;
    let base = |park: Option<&ParkPlan>| -> Result<Vec<crate::engine::mem_report::MemReport>> {
        let mut choices = Vec::new();
        for visual in [false, true] {
            if images.is_some_and(|value| value != visual) {
                continue;
            }
            let p = command_profile(model, &layout, keeps(cfg), visual, tower.as_ref(), park)?;
            choices.extend(p.for_context(layout.paged_groups())?.into_iter().map(|c| (visual, c)));
        }
        choices
            .into_iter()
            .map(|(visual, choice)| plan(&layout, extra, tower.as_ref().filter(|_| visual), park, None, choice.plan))
            .collect()
    };
    let park = park_plan(cfg, model, source, profile)?;
    base(park.as_ref())
}

/// Whether a settled load of `cfg` runs 512-row prompt tiles (one that is not settled does not).
fn tall(cfg: &crate::engine::EngineConfig) -> bool {
    cfg.direct_tall == Some(true)
}

/// Whether a BF16 load of `ctx` positions has 512-row prompt tiles at all.
pub(super) fn may_be_tall(ctx: u64) -> bool {
    ctx > super::KV_CHUNK && step::row_split()
}

/// The load of one lane asks for prefix parking, or was told what to park (several lanes have shelves:
/// `batch::Plan`).
fn parks(cfg: &crate::engine::EngineConfig) -> bool {
    cfg.lanes <= 1 && (cfg.park.is_some() || cfg.park_told.is_some_and(|(n, _)| n > 0))
}

/// The prefix parking of a load of `cfg`: what its parent told a worker, or what is asked
/// beside the largest plan without it (text or images).
pub(super) fn park_plan(
    cfg: &crate::engine::EngineConfig,
    model: &super::ModelSpec,
    source: &super::engine::Proposals,
    profile: bool,
) -> Result<Option<ParkPlan>> {
    if !parks(cfg) {
        return Ok(None);
    }
    let steer_layer = crate::engine::direct_steer::resolve_patch(cfg.steer_file.as_ref(), model)?
        .map(|p| p.layer);
    let (_, layout) = source.layout_observed_steered(model, cfg.max_ctx, keeps(cfg), tall(cfg), observed(cfg), steer_layer)?;
    if cfg.park_told.is_some() {
        return super::reuse::park_for(cfg, &layout, 0);
    }
    let rest = plans(&crate::engine::EngineConfig { park: None, ..cfg.clone() }, model, source, profile, None)?
        .iter()
        .map(|r| r.total_bytes())
        .max()
        .unwrap_or(0);
    super::reuse::park_for(cfg, &layout, rest)
}

/// Reports prefill progress to the parent (when running as a remote worker) and then syncs any
/// live steering dose update delivered in the `PREFILL` ACK immediately before launching the next
/// prompt tile or decode step. Returns `Ok(true)` if the request was cancelled.
// TODO(rusty-bends-overhaul): a `GO_DOSE` carried by the `PREFILL` ACK is applied before the
// upcoming prompt tile launches so that tile neither runs under the old dose nor saves rows under
// the old key.
fn ack_and_sync_steer(
    prefill_tile: bool,
    prompt_progress: impl FnOnce() -> Result<bool>,
    check_steer: impl FnOnce() -> Result<()>,
) -> Result<bool> {
    if prefill_tile && prompt_progress()? {
        return Ok(true);
    }
    check_steer()?;
    Ok(false)
}

#[cfg(test)]
mod prompt_tests {
    use super::super::{graphs, seed_graphs, tests};
    use super::*;

    /// Every buffer the runtime names is in the layouts it runs, for a target with a recurrence
    /// and for one without. The drafter's buffers are only in a drafter's layout.
    #[test]
    fn the_buffers_a_request_names_are_in_the_layout() -> Result<()> {
        let source = include_str!("runtime.rs");
        let source = &source[..source.find("mod prompt_tests").unwrap()];
        let named: std::collections::BTreeSet<&str> = [".put(\"", ".get(\"", ".checked(\""]
            .iter()
            .flat_map(|call| source.split(call).skip(1).filter_map(|s| Some(s.split_once('"')?.0)))
            .collect();
        assert!(named.contains("a_out") && named.contains("next_ids") && !named.contains(REPLAY));
        for (s, d) in [tests::model(false), tests::model(true), tests::model_8b()] {
            let gs = graphs(&s, &d);
            let l = Layout::plan(&gs, true)?;
            for name in [REPLAY, REPLAYED, TILE_ROWS, LATE_ROWS] {
                assert_eq!(l.fields.contains_key(name), l.geom.recurrent().next().is_some(), "{name}");
            }
            // (the sampler's inputs are its own graph's)
            let missing: Vec<_> = named.iter().filter(|n| **n != "samp_pos0" && !l.fields.contains_key(**n)).collect();
            assert!(missing.is_empty(), "{missing:?}");
            let l = Layout::plan_seed(&seed_graphs(&s, u64::from(MAX)), true)?;
            for name in ["ids", "cursor", "tokens", "h_final", "sp_depth", "sp_parent"] {
                assert!(l.fields.contains_key(name), "{name}");
            }
        }
        Ok(())
    }

    /// The runtime finds the drafter's sections and the one-row readout by their place.
    #[test]
    fn a_program_ends_with_the_drafters_sections() -> Result<()> {
        for (s, d) in [tests::model(false), tests::model_8b()] {
            for seed in [false, true] {
                let gs = if seed { seed_graphs(&s, u64::from(MAX)) } else { graphs(&s, &d) };
                let l = if seed { Layout::plan_seed(&gs, true)? } else { Layout::plan(&gs, true)? };
                let slab = g2cf_exec::arena::Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
                let mut lib = step::Library::unread();
                for (t, g) in gs.iter().filter(|(t, _)| *t != 512) {
                    let mut parts = step::lower(g, l.bind(slab, *t, false)?, &mut lib, "".as_ref(), false)?;
                    if matches!(t, 8 | 16) && !seed {
                        assert!(parts.pop().unwrap().is_readout());
                    }
                    let names: Vec<_> = parts.iter().map(|p| p.name()).collect();
                    assert_eq!(names[0], "embed");
                    let own = draft_parts(&l, *t)?;
                    let expected = &["ctx_concat", "df_ids"][..own];
                    assert_eq!(&names[names.len() - own..], expected, "{} seed={seed} {t}", s.hidden);
                    assert!(!names[..names.len() - own].iter().any(|n| matches!(*n, "ctx_concat" | "df_ids")));
                    if *t == 1 {
                        assert_eq!(names[1..], ["logits_gemm"]);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn only_programs_that_gather_embeddings_take_image_rows() {
        // A single tile and the first of two gather alone. The second
        // gathers beside the first's next section, or alone after it when
        // the two do not encode together.
        for name in ["embed", "L0_h_norm+embed"] {
            assert!(gathers(name), "{name}");
        }
        for name in ["L0_h_norm", "L1_qkvz_gemm+L0_h_norm", "embed+L0_h_norm", "ctx_concat", ""] {
            assert!(!gathers(name), "{name}");
        }
    }

    #[test]
    fn image_rows_fit_the_embeddings_of_both_paired_tiles() -> Result<()> {
        let (s, mut d) = super::super::tests::model(true);
        super::super::plan_context(&mut d, super::super::LONG)?;
        let l = Layout::plan(&graphs(&s, &d), true)?;
        let [a, b] = ["x0", "#late.x0"].map(|n| &l.fields[n]);
        for f in [a, b] {
            assert!(f.bytes >= 512 * 10240 && f.offset >= l.weight_bytes);
        }
        assert!(a.offset + a.bytes <= b.offset || b.offset + b.bytes <= a.offset);
        Ok(())
    }

    #[test]
    fn native_stream_preserves_short_programs_and_decode() {
        for long in [true, false] {
            for t in [1, 8, 16, 64, 128, 256] {
                for view in [
                    Attention::Full,
                    Attention::Early,
                    Attention::K1,
                    Attention::K2,
                    Attention::K3,
                ] {
                    assert_eq!(
                        batched_stream(long, t, view),
                        long && t == 256 && view.width() == 4096
                    );
                }
            }
        }
    }

    #[test]
    fn batched_prefix_follows_the_executed_plan() {
        for fp8 in [false, true] {
            for n in 1..=MAX as usize {
                let mut i = 0;
                let mut parity = false;
                let mut end = 0;
                while i < n {
                    if let Some(rows) = pair_len(i, n, parity, false) {
                        assert_eq!(i, end);
                        end += match Pair::for_rows(rows, fp8) {
                            Pair::Serial => 0,
                            Pair::First => ROWS,
                            Pair::Both => rows,
                        };
                        i += rows;
                    } else {
                        let width = prompt_width(n - i);
                        let rows = width.min(n - i);
                        if batch_prompt(i as u32, parity, width as u32, rows) {
                            assert_eq!(i, end);
                            end += rows;
                        }
                        parity = !parity;
                        i += rows;
                    }
                }
                assert_eq!(batched_prefix(n, fp8), end, "prompt {n}, fp8={fp8}");
            }
        }
    }

    #[test]
    fn halved_tiles_leave_the_state_of_kept_positions_in_the_first_bank() {
        // Whatever each turn asks for, of a prompt whose state changes banks with every tile.
        for asks in 0u32..1 << 12 {
            let (mut pos, mut odd, mut tile) = (0usize, false, 0);
            while pos < 3072 {
                let asked = asks >> tile & 1 == 1;
                let w = if pos % 512 != 0 || halved(pos, odd, true, asked) { 256 } else { 512 };
                (pos, odd, tile) = (pos + w, !odd, tile + 1);
                assert!(pos % 1024 != 0 || !odd, "row {pos} of {asks:b}");
            }
            assert_eq!(pos, 3072);
        }
        // Without a state each 512 rows are read as asked.
        assert!(halved(512, true, false, true) && !halved(512, false, false, false));
    }

    #[test]
    fn batch_selection_never_consumes_an_unplanned_view() {
        for w in [1u32, 8, 16, 64, 128, 256] {
            for rows in 0..=w as usize + 1 {
                for pos in [0, 1, 128, 256, 512] {
                    for odd in [false, true] {
                        let expected = pos == 0
                            && !odd
                            && match w {
                                128 => (96..=128).contains(&rows),
                                256 => (192..=256).contains(&rows),
                                _ => false,
                            };
                        assert_eq!(batch_prompt(pos, odd, w, rows), expected);
                    }
                }
            }
        }
        for n in 385..=512 {
            assert_eq!(pair_len(0, n, false, false), Some(n));
            assert_eq!(
                Pair::for_rows(n, true),
                if n < 448 { Pair::First } else { Pair::Both }
            );
            assert_eq!(
                Pair::for_rows(n, false),
                if n < 480 { Pair::Serial } else { Pair::Both }
            );
        }
    }

    #[test]
    fn ack_and_sync_steer_observes_live_dose_delivered_by_prefill_ack_before_launch() {
        use std::sync::atomic::{AtomicU32, Ordering};
        let cell = AtomicU32::new(0.0f32.to_bits());
        let mut applied_dose = 0.0f32;
        let mut dirty = false;

        // Simulate a PREFILL ACK carrying GO_DOSE = 2.0 right before launching the next tile.
        let cancelled = ack_and_sync_steer(
            true,
            || {
                cell.store(2.0f32.to_bits(), Ordering::Relaxed);
                Ok(false)
            },
            || {
                let d = f32::from_bits(cell.load(Ordering::Relaxed));
                if d.to_bits() != applied_dose.to_bits() {
                    applied_dose = d;
                    dirty = true;
                }
                Ok(())
            },
        )
        .unwrap();
        assert!(!cancelled);
        assert_eq!(applied_dose, 2.0, "live dose from PREFILL ACK must apply before tile launch");
        assert!(dirty);
        assert!(!crate::engine::direct_steer::prompt_may_store(dirty));

        // Cancellation reported in the PREFILL ACK short-circuits before dose sync.
        let mut synced = false;
        let cancelled = ack_and_sync_steer(
            true,
            || Ok(true),
            || {
                synced = true;
                Ok(())
            },
        )
        .unwrap();
        assert!(cancelled);
        assert!(!synced);

        // Non-prefill (decode) steps still sync live dose without calling prompt_progress.
        let mut acked = false;
        let mut decode_synced = false;
        let cancelled = ack_and_sync_steer(
            false,
            || {
                acked = true;
                Ok(false)
            },
            || {
                decode_synced = true;
                Ok(())
            },
        )
        .unwrap();
        assert!(!cancelled);
        assert!(!acked);
        assert!(decode_synced);
    }
}

#[cfg(test)]
mod rope_need_tests {
    use super::rope_need;
    use crate::engine::rope::ROW_MARGIN;

    #[test]
    fn a_request_needs_its_prompt_tiles_its_reply_and_its_widest_verify_window() {
        let m = ROW_MARGIN as u64;
        // a short prompt still runs a whole 512-row tile
        assert_eq!(rope_need(10, 0, &[]), 512);
        assert_eq!(rope_need(10, 100, &[8, 16]), 512.max(10 + 100 + 17 + m));
        // past the tile, the reply, the widest window past its last row and the lookahead
        assert_eq!(rope_need(1000, 4000, &[8, 16]), 1000 + 4000 + 17 + m);
        assert_eq!(rope_need(1000, 4000, &[]), 1000 + 4000 + 1 + m);
        // no reply limit wraps around
        assert_eq!(rope_need(1000, u64::MAX, &[16]), u64::MAX);
    }
}

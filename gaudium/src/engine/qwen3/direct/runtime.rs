//! The card side of a Qwen3 load: its session, its programs, prompt tiles and steps.
//!
//! A single target owner. No launch can cross a synchronous section
//! boundary, and a refusal stops the run before launching more work.
use super::{
    batch,
    commands::{self, Attention, Choice, Group},
    image::{self, Images},
    halves::{self, Halves},
    layout::Layout,
    nic, rotate,
    sides::{Sides, KEPT_ROW},
    step::{self, stagger, Compiled},
    stream::{Checkpoints, Weights},
    Result,
};
#[cfg(feature = "rapid-family")]
pub(crate) mod rapid;
use super::{Ask, Event, Load, Prepared, Request};
use crate::engine::direct_batch_pick::NO_PICK;
use crate::engine::direct_batch_worker::Serve;
use crate::engine::direct_row_list;
use crate::engine::direct_close::{all, both, keep_closed, Failed, Left};
use crate::engine::direct_experts::reports::{self, Counters};
use crate::engine::direct_refusal::settled_or_noted;
use crate::engine::direct_load::check_stop;
use crate::engine::direct_host;
use crate::engine::direct_lanes::Stride;
use crate::engine::direct_spare::{fill, ByWidth};
use crate::engine::direct_trace::tally;
use crate::engine::insight::direct::{
    decode_capture::Capture,
    lanes::LaneTaps,
    observer::{Observer, Reports},
    DirectPlan, InPlace, Step, Taps, VerifiedArcs,
};
use crate::engine::direct_calibrate::{Calibration, Site};
use crate::engine::direct_vit::{
    qwen_vl::{self, Encoder, Fault, QwenVision},
    DirectVit, Tower,
};
use crate::engine::multi_card::relay::{Card, Read as CardsRead, Relay, Turn};
use crate::engine::qwen3::park_tier::ParkPlan;
use crate::engine::shared::worker_remote::PickReply;
use crate::engine::shared::{lease::Lease, session_size};
use crate::{
    engine::GenReport,
    live_profile::{during, part, Phase},
    signals,
    vision::{host_vit::HostVision, kept::KeptImages, VisionReport},
};
use g2cf_exec::{
    runtime::dag::{DagConfig, DagReservation, DagSession, ResidentBuffer, StockCommandPlan},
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
/// What only the recurrences read: the accepted proposals of the step before, the slot and the valid
/// rows of a prompt tile's convolution and of the second's of a pair, and the word of a padded tile.
const REPLAYED: &str = "a_in";
pub(super) const TILE_ROWS: &str = "pf_rows";
pub(super) const LATE_ROWS: &str = "#late.pf_rows";
const VALID_ROWS: &str = crate::engine::direct_gdn::graph::VALID_ROWS;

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
// TODO(proof #1217): both padded tiles must fit, with the same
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

// TODO(proof #1217): the second tile's masked padding also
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
    Prompt { spine: bool },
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
    pub counters: Counters,
    pub live: &'a crate::live_report::LiveReporter,
    remote: Option<&'a crate::engine::shared::worker_remote::Remote>,
    pub slab: ResidentBuffer,
    pub layout: &'a Layout,
    pub lease: &'a Lease,
    // Only paired stages with attention need alternative views.
    paired: Vec<PairStage>,
    /// The tiles of packed texts of a load that embeds, by width.
    packed: BTreeMap<u32, Vec<Part>>,
    code: BTreeMap<(u32, bool, Attention), Vec<Part>>,
    /// The whole steps of a long context. They run every position past the short views that one of
    /// them holds.
    whole: WholeSteps,
    /// The convolution rows a whole step goes on behind (none in a load without the steps' word).
    sides: Option<Sides>,
    pages: Option<step::pages::Bank<Compiled>>,
    // Two 512-row prompt tiles, one layer apart (step/tall.rs).
    tall: Option<Vec<step::tall::Step>>,
    // Their sections carry each layer's query and fold (step/pages.rs).
    glue: bool,
    cost: crate::tree::TreeCost,
    sampled: BTreeMap<u32, Compiled>,
    /// The programs that list the best scores of a step's rows ([`super::sampler::lists`]).
    lists: BTreeMap<u32, Compiled>,
    clear: super::clear::Reset,
    /// Where the recurrent state lies between two tiles (`None` without one).
    halves: Option<Halves>,
    /// The word last written to [`VALID_ROWS`], if it is known.
    valid: Option<u32>,
    cache: Option<super::reuse::Reuse>,
    /// A request since the load ended without its last step's scores having been looked at, as one that was
    /// cancelled may.
    doubt: bool,
    // (verified rows, parity) -> full and shortlisted proposal heads.
    readouts: BTreeMap<(u32, bool), DraftHeads>,
    /// The images of the request under way (of the lane whose tile runs).
    pub(super) images: Option<Images>,
    /// What the rows of the rotary tables hold (the load writes every slot's own position).
    rope_rows: crate::engine::rope::RopeRows,
    observer: Option<&'a mut Observer>,
    reports: Option<[Reports; 2]>,
    // Rows of the drafter's context rings (0 = linear caches).
    draft_ring: u64,
    /// Drafter context rows a proposal reads behind its position (0 without a drafter).
    draft_window: usize,
    // Prompt positions below this bound need no drafter context in this
    // request: later prompt rows overwrite their ring slots.
    draft_skip: usize,
    /// The first of the tokenizer's added tokens (chat and media markers), all past its words.
    pub(super) first_special: u32,
    calib: Option<Reading>,
    /// Optional 1-lane activation steering runtime (`--steer`).
    steer: Option<crate::engine::direct_steer::SteerRuntime>,
    /// Per-token host steering readout state (`None` when `--steer` is off).
    steer_readout: Option<crate::engine::direct_steer::SteerReadout>,
    /// Number of decode steps verified under `GAUDIUM_STEER_VERIFY=1`.
    steer_verified_steps: u64,
    /// Prompt row ranges `[a_start..a_end)` and optional late tile `[b_start..b_end)` of the most
    /// recent prompt tile launch (used by `Mode::Auto` verdict readback in 1-lane and multi-lane).
    last_prompt_tiles: (usize, usize, Option<(usize, usize)>),
    /// Up to which position the step at work of a request alone reads its prompt.
    reading: Option<usize>,
    /// The card's part in the prompts all cards of an alias read.
    relay: Option<Relay>,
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

// TODO(proof #1217): the program that gathered these rows has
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
// TODO(proof #1217): every row of the tile is written, so none is left of an earlier tile.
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

/// The rows at the start of a prompt whose drafter context a ring of `ring` rows (0: it is none) loses
/// before the prompt ends.
pub(super) fn skipped_context(ring: u64, prompt: usize) -> usize {
    if ring == 0 || !draft_skip() { 0 } else { prompt.saturating_sub(ring as usize) }
}

/// A kept prompt on a drafter load must carry the context that a later drafted request reads.
fn prefill_needs_drafter(layout: &Layout, drafts: bool, keeps_prompt: bool) -> bool {
    !layout.seed && (drafts || keeps_prompt)
}

/// Bytes of one row of a rotary table (128 F32 lanes).
const ROPE_ROW: u64 = 128 * 4;

/// The rotary table rows a request's launches can read: its prompt (in whole 512-row tiles, as
/// the padded last tile runs), its reply, the widest verify window past the last accepted row,
/// and the drafts' lookahead (`rope::ROW_MARGIN`).
// TODO(proof #1217): every row a launch of the request reads (prompt tiles, decode,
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
    // TODO(proof #1217): the rows written lie inside the two tables.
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
// TODO(proof #1217): from row 0 and bank 0 on, the state behind every 1,024 rows is in
// bank 0, whatever was asked for at each tile.
fn halved(pos: usize, odd: bool, state: bool, asked: bool) -> bool {
    if state && pos % 1024 == 512 { !odd } else { asked }
}

/// The tile a prompt goes on with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NextTile {
    /// One tile of this width, with so many of the prompt's rows.
    One(usize, usize),
    /// A pair of 256-row tiles with this many rows (all of them in a model with recurrent layers).
    Pair(usize),
    /// Two full 512-row tiles, one layer apart.
    Tall,
}

/// A prompt read up to row `end`.
pub(super) struct ReadTile {
    pub end: usize,
    /// The end of the rows it wrote, with those behind `end` that pad it.
    pub filled: usize,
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

/// Whole steps over the same pages, by their rows, each for the two banks of the recurrent state, or
/// `None` without room for all of them.
// TODO(proof #1217): steps without room give back whatever they took.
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
                all(bank.drain(kept..).map(|(_, c)| -> Result<()> {
                    Ok(s.release(Rc::into_inner(c).ok_or("a program without room is in use")?.program)?)
                }))?;
                return Ok(None);
            };
            let made = Rc::new(made);
            bank.push((p, Rc::clone(&made)));
            list.push(Part::Run(made));
        }
    }
    Ok(Some(lists))
}

/// The whole steps of a load, by their rows and by the pages they attend over, for the two banks of
/// the recurrent state.
type WholeSteps = BTreeMap<u32, ByWidth<[Vec<Part>; 2]>>;

/// The one of `w` rows at `pos` that attends over `view`, if there is one.
// TODO(proof #1217): a whole step holds the pages its rows reach.
fn whole_step<'a>(whole: &'a WholeSteps, pages: Option<&step::pages::Bank<Compiled>>, w: u32, pos: u32, view: Attention) -> Result<Option<&'a [Vec<Part>; 2]>> {
    match (pages, whole.get(&w)) {
        (Some(pages), Some(steps)) if view == Attention::Full => Ok(steps.serving(pages.reached(pos, w)?).map(|x| x.1)),
        _ => Ok(None),
    }
}

/// What of a load decides the tiles its prompts are read in.
#[derive(Clone, Copy, Debug)]
struct Tiling {
    /// Rows of the widest prompt tile of the load.
    rows: u32,
    /// 512-row tiles run from the first prompt row ([`early_tiles`]).
    early: bool,
    /// Two 512-row tiles run one layer apart.
    tall: bool,
    /// The model has recurrent layers.
    recurs: bool,
    /// Two 256-row tiles of the first page run in one set of programs.
    pairs: bool,
}

impl Tiling {
    /// The tile of a prompt of `prompt` tokens from row `pos` on, whose state is in bank `odd`.
    /// `images`: a pair of 256-row tiles from `pos` would hold image rows.
    // TODO(proof #1217): a 512-row tile is lowered only for a long context and starts
    // aligned, past the first KV chunk unless early tiles are enabled. Short or unaligned rows of
    // the first KV page, and every row of it without early tiles, use the paired schedule.
    fn next(&self, pos: usize, prompt: usize, odd: bool, images: bool) -> NextTile {
        let tall = |pos| tall_tile(self.rows, pos, prompt, self.early);
        if tall(pos) {
            let two = !odd && self.tall && prompt - pos >= 1024 && tall(pos + 512);
            return if two { NextTile::Tall } else { NextTile::One(512, 512) };
        }
        match pair_len(pos, prompt.min(MAX as usize), odd, images) {
            Some(rows) if self.pairs && (!self.recurs || pos.is_multiple_of(128)) => NextTile::Pair(rows),
            _ => {
                let (w, rows) = one_tile(self.recurs, pos, prompt - pos);
                NextTile::One(w, rows)
            }
        }
    }
}

/// Planned execution of one [`Runner::read_tile`] turn, independent of device submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PlannedTile {
    /// Tile or pair to run (`NextTile::Tall` only when `stride == Stride::Free`).
    next: NextTile,
    /// Logical end row (`pos + rows`).
    end: usize,
    /// Physical end row including padding (`first + w`).
    filled: usize,
    /// Width of the final tile (`64 | 128 | 256 | 512`).
    w: usize,
    /// True when running a paired launch (`NextTile::Pair` or `NextTile::Tall`).
    late: bool,
    /// State bank the next tile will read (`false` = bank 0).
    odd: bool,
    /// True when the state behind `end` is in bank 0 at a complete aligned kept boundary.
    whole: bool,
}

fn plan_read_tile(
    layout: &Layout,
    tiling: Tiling,
    pos: usize,
    prompt: usize,
    odd: bool,
    stride: Stride,
    has_image: impl Fn(usize) -> bool,
) -> PlannedTile {
    let next = tiling.next(pos, prompt, odd, has_image(pos));
    let half = matches!(next, NextTile::Tall | NextTile::One(512, _))
        && !layout.half_attention()
        && halved(pos, odd, tiling.recurs, stride == Stride::Half);
    let (chosen, end, w, late) = match if half { NextTile::One(ROWS, ROWS) } else { next } {
        chosen @ NextTile::Pair(rows) => (chosen, pos + rows, ROWS, true),
        NextTile::Tall if stride == Stride::Free => (NextTile::Tall, pos + 1024, 512, true),
        next => {
            let (w, rows) = if let NextTile::One(w, rows) = next { (w, rows) } else { (512, 512) };
            (NextTile::One(w, rows), pos + rows, w, false)
        }
    };
    let first = if late { pos + w } else { pos };
    let filled = first + w;
    let odd = !late && !odd;
    let image_blocked_pair = !late && end >= 2 * ROWS && has_image(end - 2 * ROWS);
    let whole = layout.whole_boundary(end, filled, w, !odd, late, image_blocked_pair);
    PlannedTile { next: chosen, end, filled, w, late, odd, whole }
}

impl Runner<'_> {
    /// Whether a pair of 256-row tiles from `pos` would hold rows of this request's images.
    fn image_within(&self, pos: usize) -> bool {
        self.images.as_ref().is_some_and(|v| v.within(pos..pos.saturating_add(2 * ROWS)))
    }

    fn tiling(&self) -> Tiling {
        Tiling {
            rows: self.layout.prompt_rows,
            early: early_tiles(),
            tall: self.tall.is_some(),
            recurs: self.layout.geom.recurs(),
            pairs: self.layout.pairs(),
        }
    }

    /// The tile of a prompt of `prompt` tokens from row `pos` on, whose state is in bank `odd`.
    fn next_tile(&self, pos: usize, prompt: usize, odd: bool) -> NextTile {
        self.tiling().next(pos, prompt, odd, self.image_within(pos))
    }

    /// Reads the next tile of a lane's prompt from row `pos` on, as a request without a drafter
    /// reads it, up to its normed last layer. Two 512-row tiles run together only in a free stride,
    /// and a halved one is two of 256 rows ([`halved`]).
    // TODO(proof #1217): a lane's prompt is read by the arithmetic one lane reads it with,
    // whatever other lanes do between its tiles.
    pub(super) fn read_tile(&mut self, prompt: &[u32], pos: usize, odd: bool, stride: Stride) -> Result<ReadTile> {
        if pos >= prompt.len() {
            return Err("a tile past the prompt".into());
        }
        // (a load that drafts reads the drafter's context with the prompt)
        let spine = self.layout.geom.draft_layers > 0;
        self.draft_skip = if spine { skipped_context(self.draft_ring, prompt.len()) } else { 0 };
        let plan = plan_read_tile(self.layout, self.tiling(), pos, prompt.len(), odd, stride, |at| self.image_within(at));
        match plan.next {
            NextTile::Pair(rows) => self.paired_prompt(pos, &prompt[pos..pos + rows], spine)?,
            NextTile::Tall => self.paired_tall(pos, &prompt[pos..pos + 1024], spine, None)?,
            NextTile::One(w, rows) => {
                let mut ids = [0u32; 512];
                ids[..rows].copy_from_slice(&prompt[pos..pos + rows]);
                self.tile(&ids[..w], pos as u32, odd, rows, pos + rows == prompt.len(), spine, None)?;
            }
        }
        let first = if plan.late { pos + plan.w } else { pos };
        let row = self.final_row(plan.w as u32, plan.end - first, plan.late)?;
        Ok(ReadTile { end: plan.end, filled: plan.filled, odd: plan.odd, row, whole: plan.whole })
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
    // TODO(proof #1217): no launch of a request reads a table row of another form or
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
    // TODO(proof #1217): no launch reads a row before it is installed for its request.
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
        let (verdict, mark) = rt.eval_auto_verdict(self.s, 0, reading, &row)?;
        if let Some(ro) = self.steer_readout.as_mut() {
            ro.note_prompt_verdict(0, &verdict);
        }
        Ok((verdict, mark))
    }

    /// How many of the `rows` rows the request goes on from lay in the caches before it, for the readouts.
    /// (Only a paged cache keeps rows at their addresses.)
    fn in_place(&self, rows: u64) -> InPlace {
        self.cache.as_ref().filter(|_| self.layout.long()).map_or_else(InPlace::default, |c| c.in_place(rows))
    }

    /// Whether the active 1-lane request had its steering dose changed mid-request.
    fn steer_is_dirty(&self) -> bool {
        self.steer.as_ref().is_some_and(|rt| rt.is_dirty(0))
    }

    /// Applies any live dose update from `cell` between drained steps; if the dose changed,
    /// taints the prefix cache so mixed-dose rows are never stored or reused.
    fn check_steer_live(
        &mut self,
        cell: Option<&std::sync::atomic::AtomicU32>,
        mode_cell: Option<&std::sync::atomic::AtomicU8>,
        live_overridden: bool,
    ) -> Result<()> {
        let (Some(rt), Some(cell)) = (&mut self.steer, cell) else {
            return Ok(());
        };
        let dose = f32::from_bits(cell.load(std::sync::atomic::Ordering::Relaxed));
        let dose_changed = rt.update_dose(self.s, 0, dose)?;
        if dose_changed {
            if let Some(cache) = self.cache.as_mut() {
                cache.taint();
            }
        }
        if dose_changed || live_overridden {
            if let (Some(ro), Some(mc)) = (self.steer_readout.as_mut(), mode_cell) {
                ro.note_live(0, mc.load(std::sync::atomic::Ordering::Acquire), rt.current_dose(0));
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
    // TODO(proof #1217): reset parity banks and draft state. Long
    // target KV rows always have an authenticated prefix or a fresh writer.
    pub(super) fn reset(&mut self) -> Result<()> {
        self.clear.run(self.s, self.lease)?;
        self.valid = None;
        if let Some(h) = &mut self.halves {
            h.reset();
        }
        if let Some((depths, parents)) = self.layout.chain() {
            self.put("sp_depth", &depths)?;
            self.put("sp_parent", &parents)?;
        }
        Ok(())
    }
    // TODO(proof #1217): the leading tile is full. The second's
    // row count excludes padding. Both context passes run in order or neither
    // runs at K=0, and the next tile reads the original state bank.
    fn paired_prompt(&mut self, pos: usize, ids: &[u32], spine: bool) -> Result<()> {
        // A seed's tiles end at the target: there is no context stage to run.
        let (target, stages) = (stagger::target(self.layout), stagger::stages(self.layout));
        if self.paired.len() != stages
            || (spine && self.layout.seed)
            || pair_len(
                pos,
                pos.saturating_add(ids.len()),
                false,
                self.image_within(pos),
            ) != Some(ids.len())
            || (self.layout.geom.recurs() && !pos.is_multiple_of(128))
            || ids.iter().any(|&id| id >= self.layout.vocab())
        {
            return Err("bad paired prompt".into());
        }
        // (the first tile's state is the second's, which leaves its own where the first's was)
        self.settle(false)?;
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
        ) in self.paired[..count].iter().enumerate()
        {
            let p = early
                .as_ref()
                .filter(|_| short)
                .or_else(|| middle.as_ref().filter(|_| within_middle))
                .unwrap_or(full);
            self.lease.before_program()?;
            #[cfg(feature = "rapid-family")]
            let r = crate::engine::rapid_family::submit(self.s, &p.program)?;
            #[cfg(not(feature = "rapid-family"))]
            let r = self.s.run(&p.program)?;
            tally(&mut self.reports, &r, index >= target);
            p.check(&r)?;
        }
        self.last_prompt_tiles = (pos, pos + ROWS, Some((pos + ROWS, pos + ids.len())));
        // (the first tile's state is where the second began, and the second leaves its own before it)
        match &mut self.halves {
            Some(h) => h.crossed(self.s, self.lease, true, valid),
            None => Ok(()),
        }
    }

    // Two full 512-row tiles at an even parity, the second one layer behind.
    // The first tile's state is the second's input, and the second leaves
    // the original state bank for the next tile, as two serial tiles do.
    fn paired_tall(&mut self, pos: usize, ids: &[u32], spine: bool, mut turn: Option<&mut Turn<'_>>) -> Result<()> {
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
        self.settle(false)?;
        self.lease.before_program()?;
        self.put("ids", &ids[..T])?;
        self.put("cursor", &[pos as u32])?;
        self.recur(TILE_ROWS, &[0, T as u32])?;
        self.put("#late.ids", &ids[T..])?;
        self.put("#late.cursor", &[(pos + T) as u32])?;
        self.recur(LATE_ROWS, &[0, T as u32])?;
        let draft_skip = self.draft_skip;
        let Self {
            s,
            lease,
            slab,
            tall,
            glue,
            pages,
            reports,
            images,
            layout,
            ..
        } = self;
        let glue = *glue;
        // Image rows go into each tile right after its gather drains.
        let mut tiles = [("x0", pos), ("#late.x0", pos + T)].into_iter();
        let steps = tall.as_ref().ok_or("unprepared paired 512-row tiles")?;
        let pages = pages.as_ref().ok_or("missing attention pages")?;
        let mut cursors = None;
        if glue {
            lease.before_program()?;
            pages.cursors(s, *slab, pos as u32, T as u32)?;
            cursors = Some(pos as u32);
        }
        let (areas, target) = ([*slab], steps.len() - contexts);
        for (index, step) in steps[..count].iter().enumerate() {
            if let Some(t) = turn.as_deref_mut() {
                let mut card = Card { session: s, areas: &areas };
                if index < target { t.before(&mut card, index)? } else if index == target { t.before_drafter(&mut card)? }
            }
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
                    pages.cursors(s, *slab, at, T as u32)?;
                    cursors = Some(at);
                }
            }
            let draft = spine && index + 2 >= steps.len();
            let mut submit = |cmd: &Compiled| -> Result<()> {
                lease.before_program()?;
                #[cfg(feature = "rapid-family")]
                let r = crate::engine::rapid_family::submit(s, &cmd.program)?;
                #[cfg(not(feature = "rapid-family"))]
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
            if let Some(t) = turn.as_deref_mut().filter(|_| index < target) {
                t.behind(&mut Card { session: s, areas: &areas }, index)?;
            }
        }
        // (a tile whose context a later one overwrites was left out on the way)
        if let Some(t) = turn.filter(|_| count > target) {
            t.behind_drafter(&mut Card { session: s, areas: &areas })?;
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
    /// Moves the recurrent state to its second half, or to the first ([`Halves`]).
    pub(super) fn settle(&mut self, second: bool) -> Result<()> {
        match &mut self.halves {
            Some(h) => h.settle(self.s, self.lease, second),
            None => Ok(()),
        }
    }
    /// Tells the recurrence of a step of up to 64 rows how many of them are tokens (`None`: all).
    // TODO(proof #1217): no step runs with the word of another: a reply's rows all count.
    fn valid(&mut self, rows: Option<u32>) -> Result<()> {
        let word = rows.map_or(0, |n| n << 24);
        if self.valid != Some(word) {
            self.recur(VALID_ROWS, &[word])?;
            self.valid = Some(word);
        }
        Ok(())
    }
    /// Writes an input that only the recurrences read. A model without one has no such buffer.
    // TODO(proof #1217): exactly the layouts with a recurrence have these inputs.
    fn recur(&mut self, name: &str, v: &[u32]) -> Result<()> {
        if self.layout.geom.recurs() { self.put(name, v) } else { Ok(()) }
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
    /// The view of the K/V caches a tile of `w` rows at `pos` attends over.
    fn view(&self, w: u32, odd: bool, pos: u32) -> Result<Attention> {
        if u64::from(pos) + u64::from(w) > super::KV_CHUNK || w == 512 || self.layout.kv8() {
            return Ok(Attention::Full);
        }
        Attention::select(pos, w, |v| self.code.contains_key(&(w, odd, v)))
    }
    fn part(&mut self, w: u32, odd: bool, which: RunPart, pos: u32) -> Result<()> {
        self.part_in(w, odd, which, pos, None)
    }
    /// The same, for a tile that is a block of a prompt several cards read, in its `turn`.
    fn part_in(&mut self, w: u32, odd: bool, which: RunPart, pos: u32, mut turn: Option<&mut Turn<'_>>) -> Result<()> {
        // TODO(proof #1217): the entire submitted tile fits the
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
        // TODO(proof #1217): a 512-row tile is an aligned prompt
        // tile, past the first KV chunk unless early tiles are enabled.
        if w == 512
            && !(paged
                && matches!(which, RunPart::Prompt { .. })
                && (early_tiles() || u64::from(pos) >= super::KV_CHUNK)
                && pos.is_multiple_of(512))
        {
            return Err(format!("invalid 512-row prompt tile at {pos}").into());
        }
        let view = self.view(w, odd, pos)?;
        let step = whole_step(&self.whole, self.pages.as_ref(), w, pos, view)?;
        let paged = paged && step.is_none();
        let program = if let Some(both) = step {
            Some(&both[usize::from(odd)])
        } else {
            self.code.get(&(w, odd, view))
        }
        .ok_or("unprepared program")?;
        // TODO(proof #1217): every section of a seed program is a
        // target section, and no drafter phase can select one.
        let seed = self.layout.seed;
        if seed
            && matches!(
                which,
                RunPart::Draft | RunPart::Block | RunPart::Prompt { spine: true }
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
            (RunPart::Prompt { spine }, 64 | 128 | 256 | 512) => {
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
            pages.cursors(self.s, self.slab, pos, w)?;
        }
        let mut marked = crate::engine::direct_trace::mark_step();
        let areas = [self.slab];
        for (index, buf) in parts.iter().enumerate() {
            if let Some(t) = turn.as_deref_mut() {
                let mut card = Card { session: self.s, areas: &areas };
                if index < count { t.before(&mut card, index)? } else { t.before_drafter(&mut card)? }
            }
            let draft = matches!(which, RunPart::Draft | RunPart::Block)
                || (matches!(which, RunPart::Prompt { spine: true }) && index == count);
            let mut submit = |cmd: &Compiled| -> Result<()> {
                let preparing = self.reports.as_ref().map(|_| Instant::now());
                self.lease.before_program()?;
                if let (Some(start), Some(stats)) = (preparing, &mut self.reports) {
                    stats[usize::from(draft)].prepare += start.elapsed();
                }
                if let Some(m) = &mut marked {
                    return m.run_ops(self.s, &cmd.name, &cmd.names, &cmd.program).map(drop);
                }
                #[cfg(feature = "rapid-family")]
                let r = crate::engine::rapid_family::submit(self.s, &cmd.program)?;
                #[cfg(not(feature = "rapid-family"))]
                let r = self.s.run(&cmd.program)?;
                tally(&mut self.reports, &r, draft);
                cmd.check(&r)
            };
            // TODO(proof #1217): an attention section without a one-page program only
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
            if let Some(t) = turn.as_deref_mut() {
                let mut card = Card { session: self.s, areas: &areas };
                if index < count { t.behind(&mut card, index)? } else { t.behind_drafter(&mut card)? }
            }
        }
        if let Some(m) = marked {
            m.finish(&format!("{w} rows at {pos}"));
        }
        Ok(())
    }
    // TODO(proof #1217): recurrent state advances only through the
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
        self.tile(ids, pos, odd, rows, last, spine, None)?;
        self.prompt_votes(u32::try_from(ids.len())?, odd, rows, last, false)
    }
    /// Runs one prompt tile, up to the normed last layer of its rows.
    #[allow(clippy::too_many_arguments)]
    fn tile(&mut self, ids: &[u32], pos: u32, odd: bool, rows: usize, last: bool, spine: bool, turn: Option<&mut Turn<'_>>) -> Result<()> {
        let w = u32::try_from(ids.len())?;
        let recurs = self.layout.geom.recurs();
        // (a narrower tile may end at an even chunk, for a wide one to follow)
        let wide = recurs && w >= 128;
        if !matches!(w, 64 | 128 | 256 | 512)
            || !(1..=ids.len()).contains(&rows)
            || (!last && rows != ids.len() && (!recurs || wide))
            || (wide && !pos.is_multiple_of(128))
            || (w == 512 && rows != 512)
            || pos > self.layout.context() as u32 - w
            || ids.iter().any(|&id| id >= self.layout.vocab())
        {
            return Err("prompt tile out of bounds".into());
        }
        self.put("ids", ids)?;
        self.put("cursor", &[pos])?;
        self.run_tile((w, rows), odd, pos, spine, turn)?;
        // a reply, and what is kept of a prompt, take every state from its own half
        if last { self.settle(false) } else { Ok(()) }
    }
    /// Leaves out the drafter's context of the prompt's rows below `row`. The row before.
    pub(super) fn leave_out(&mut self, row: usize) -> usize {
        std::mem::replace(&mut self.draft_skip, row)
    }
    /// The rows of the drafter's context rings.
    pub(super) fn draft_ring(&self) -> u64 {
        self.draft_ring
    }
    /// The recurrent state behind a block another card read is in the `second` bank, or in the first.
    pub(super) fn arrived(&mut self, second: bool) {
        if let Some(h) = &mut self.halves {
            h.arrived(second);
        }
    }
    /// Reads `ids` from `pos` on, a block of a prompt that several cards read, in its `turn`.
    // TODO(proof #1217): the tile one card reads there, from the same bank.
    pub(super) fn read_block(&mut self, ids: &[u32], pos: usize, turn: &mut Turn<'_>) -> Result<()> {
        let (odd, spine) = (ids.len() == 512 && pos % 1024 == 512, turn.drafts());
        self.arrived(odd);
        match ids.len() {
            512 => self.tile(ids, u32::try_from(pos)?, odd, 512, false, spine, Some(turn)),
            1024 => self.paired_tall(pos, ids, spine, Some(turn)),
            n => Err(format!("a block of {n} rows").into()),
        }
    }
    /// Runs the programs of a tile of `w` rows, `rows` of them tokens, whose inputs are written.
    fn run_tile(&mut self, (w, rows): (u32, usize), odd: bool, pos: u32, spine: bool, turn: Option<&mut Turn<'_>>) -> Result<()> {
        let wide = w >= 128;
        self.recur(TILE_ROWS, &[0, rows as u32])?;
        self.settle(wide && odd)?;
        if !wide {
            self.valid((rows < w as usize).then_some(rows as u32))?;
        }
        self.part_in(w, odd, RunPart::Prompt { spine }, pos, turn)?;
        self.last_prompt_tiles = (pos as usize, pos as usize + rows, None);
        match self.halves.as_mut().filter(|_| wide) {
            Some(h) => h.crossed(self.s, self.lease, odd, rows),
            None => Ok(()),
        }
    }
    /// Reads one tile of a calibration prompt with the ordinary programs. The tiles are narrow
    /// enough that every layer keeps its inputs in HBM.
    fn calibrate(&mut self, tokens: &[u32], pos: usize, odd: bool) -> Result<()> {
        let mut ids = [0u32; CALIBRATED as usize];
        let (w, rows) = one_tile(self.layout.geom.recurs(), pos, tokens.len());
        if rows != tokens.len() {
            return Err("a calibration tile past its rows".into());
        }
        let ids = &mut ids[..w];
        ids[..tokens.len()].copy_from_slice(tokens);
        self.calib.as_mut().ok_or("not a calibration load")?.rows = tokens.len();
        self.put("ids", ids)?;
        self.put("cursor", &[pos as u32])?;
        self.run_tile((w as u32, rows), odd, pos as u32, false, None)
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
            // TODO(proof #1217): only the final valid target state reaches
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

    // TODO(proof #1217): each supplied ID indexes the full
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
        self.valid(None)?;
        if w > 1 {
            self.recur(REPLAYED, &[previous])?;
        }
        // TODO(proof #1217): no whole step runs with the word of another, nor with one that is
        // not of its own side and rows.
        let whole = whole_step(&self.whole, self.pages.as_ref(), w, pos, self.view(w, odd, pos)?)?;
        if let Some(sides) = self.sides.as_ref().filter(|_| whole.is_some()) {
            let word = sides.word(w, odd, previous)?;
            self.put(KEPT_ROW, &[word])?;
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
            observer.sample(Some(self.s), w, bank.unwrap_or(false));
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
        if let Some(h) = &self.halves {
            h.verify(self.s)?;
        }
        if let Some(cache) = &self.cache {
            cache.verify(self.s)?;
        }
        for p in self
            .paired
            .iter()
            .flat_map(|p| std::iter::once(&p.full).chain(&p.early).chain(&p.middle))
        {
            self.lease.before_program()?;
            self.s.verify_program(&p.program)?;
        }
        for p in self.sampled.values().chain(self.lists.values()) {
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
        for parts in self.code.values().chain(whole).chain(self.packed.values()) {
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
    /// Runs the card's sampler over the rows of the last launch of `width` rows, or lists their best scores.
    /// `reading` is when the readout before it began.
    fn read_out(&mut self, width: u32, list: bool, reading: &mut Option<Instant>) -> Result<()> {
        let program = if list { &self.lists } else { &self.sampled }.get(&width).ok_or("missing readout program")?;
        self.lease.before_program()?;
        if let (Some(begin), Some(stats)) = (*reading, &mut self.reports) {
            stats[0].prepare += begin.elapsed();
        }
        let rr = self.s.run(&program.program)?;
        tally(&mut self.reports, &rr, false);
        *reading = self.measure();
        if (rr.mme_patched, rr.mme_skipped, rr.mme_passthrough) != (0, 0, 0) {
            return Err("sampler counts".into());
        }
        Ok(())
    }

    /// The step is over, and its scores are not finite. The long K/V caches stay as they are between two
    /// requests, and the steps read them in whole chunks: the model closes.
    pub(super) fn not_finite(&self) -> Failed {
        Failed::not_finite(self.doubt)
    }

    /// Row `index` of the last launch of `w` rows. `None`: its scores are not finite.
    // TODO(proof #1217): the row index and byte extent must be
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

// TODO(proof #1217): pad only the last tile. The width is independent
// of reuse and parity, and all three sizes have both slot orders and KV views.
pub(super) fn prompt_width(remaining: usize) -> usize {
    match remaining {
        1..=64 => 64,
        65..=128 => 128,
        _ => 256,
    }
}

/// The width of the next tile of a prompt with `remaining` rows from `pos` on, and how many of its
/// rows are the prompt's, where no 512-row tile and no pair runs. `recurs`: the model has recurrent
/// layers, whose wide tiles start at an even chunk ([`halves::tile`]).
pub(super) fn one_tile(recurs: bool, pos: usize, remaining: usize) -> (usize, usize) {
    if recurs {
        return halves::tile(pos, remaining);
    }
    let w = prompt_width(remaining);
    (w, w.min(remaining))
}

/// The on-card vision encoder of this load, unless images are encoded on the host or not taken.
/// Decided the same way where the HBM is planned and where the card is opened, for the
/// matrix-engine firmware the owner of `model` runs.
fn vision_tower(cfg: &crate::engine::EngineConfig, vs: Option<&crate::vision::VisionSpec>) -> Result<Option<Tower>> {
    if cfg.vision_max_patches == 0 || cfg.vision_device != crate::decisions::VisDevice::VisCard {
        return Ok(None);
    }
    Ok(vs.map(|vs| qwen_vl::tower(vs, cfg.vision_max_patches)).transpose()?)
}

/// HBM of the encoder's weights and its scratch.
fn encoder_split(tower: Option<&Tower>) -> Result<[u64; 2]> {
    Ok(tower.map(DirectVit::hbm_split).transpose()?.unwrap_or_default())
}

/// The session's report and the free driver memory needed for its configured pools.
#[derive(Clone)]
pub(super) struct Planned {
    pub report: crate::engine::mem_report::MemReport,
    pub required_free: u64,
}

/// The memory report of one command plan, with the on-card encoder.
fn plan(
    l: &Layout,
    extra: u64,
    tower: Option<&Tower>,
    park: Option<&ParkPlan>,
    lanes: Option<&batch::Plan>,
    plan: StockCommandPlan,
    wide: bool,
) -> Result<Planned> {
    let (mut config, ledger) = memory(l, extra, plan)?;
    let mut report = super::engine::report(l, extra, ledger, plan)?;
    if tower.is_some() {
        use crate::decisions::HbmCat::{CatScratch, CatWeights};
        let [weights, scratch] = encoder_split(tower)?;
        config.hbm_bytes += weights + scratch;
        report.add(CatWeights, "vision tower", "BF16 encoder and merger", weights);
        report.add(CatScratch, "vision workspace", "encoder activations", scratch);
    }
    if let Some(p) = lanes {
        use crate::decisions::HbmCat::{CatCheckpoints, CatKv, CatScratch};
        let [kv, state, work, shelves] = p.bytes;
        report.add(CatKv, "lanes", "K/V of every lane, beside the one prompts are read in", kv);
        report.add(CatCheckpoints, "lanes", "recurrent state of every lane", state);
        report.add(CatScratch, "lanes", "step workspace and positions", work);
        config.hbm_bytes += p.total();
        if p.draft_bytes() > 0 {
            report.add(CatScratch, "lanes-drafter", "context rows of every lane's drafter and the steps that verify their drafts", p.draft_bytes());
        }
        if p.steer_bytes > 0 {
            report.add(CatScratch, "steer-workspace", "per-lane steering direction, doses and buffers", p.steer_bytes);
        }
        if shelves > 0 {
            report.add(CatKv, PARK_PART, "prompts parked beside the lanes (--prefix-park-gb)", shelves);
        }
    }
    if let Some(p) = park {
        config.hbm_bytes += p.bytes();
        report.add(crate::decisions::HbmCat::CatKv, PARK_PART, "prompts parked beside the held one (--prefix-park-gb)", p.bytes());
    }
    let notes = crate::engine::direct_trace::notes_bytes();
    config.hbm_bytes += notes;
    report.add(crate::decisions::HbmCat::CatOther, "trace", "engine trace notes", notes);
    let profile = session_size::profile(l.geom.experts > 0, wide);
    let taken = session_size::reserved(config, profile)?;
    if !report.matches_plan(session_size::bytes(&taken)) {
        return Err("Direct Qwen3 memory plan does not match its session".into());
    }
    Ok(Planned { report, required_free: crate::engine::direct_hbm::required_free(&taken, profile) })
}

/// The memory report's line of the parked prompts.
const PARK_PART: &str = "kv-park";

/// The command profile of a load (`images`: its text-and-image programs), with the pages of
/// the parking copies of `park`.
// TODO(proof #1217): the pages of prompt reuse are billed exactly when the layout keeps
// a prompt.
fn command_profile(
    model: &super::ModelSpec,
    l: &Layout,
    prefix: bool,
    images: bool,
    tower: Option<&Tower>,
    park: Option<&ParkPlan>,
    [observatory, more]: [u64; 2],
) -> Result<commands::Profile> {
    let park = match park {
        Some(p) if prefix => super::reuse::pages(l, Some(p))?[1],
        _ => 0,
    };
    let counted = match l.bill {
        Some(bill) if prefix => Some((bill, super::reuse::pages(l, None)?[0])),
        Some(bill) => Some((bill, 0)),
        None if commands::measured_load(model) => None,
        None => return Err("the command pages of this model are not counted".into()),
    };
    let drafter = if l.geom.draft_layers > 0 && l.geom.draft_rows < 16 { commands::DFLASH2_WINDOWS } else { 0 };
    // (the kernel of the radar's rows has a window of its own)
    let drafter = drafter + usize::from(l.watch.is_some());
    Ok(commands::Profile { counted, drafter, fp8: model.fp8_weights, kv8: l.kv8(), tall: l.tall(), prefix, images, encoder: tower.filter(|_| images).map(Tower::extent), park, lanes: None, wide: more, steer: l.steer_layer.is_some(), observatory: usize::try_from(observatory)? })
}

/// The command sets of a load of one lane, in the common command memory and what `p.wide` adds.
fn command_sets(p: commands::Profile, l: &Layout) -> Result<Vec<Choice>> {
    let sets = p.for_context(l.paged_groups())?;
    if step::whole::applies(l) { commands::filled(sets, l.geom.experts > 0, p.wide) } else { Ok(sets) }
}

/// The bytes for commands beyond the common ones that a load of one lane was planned with.
fn more(cfg: &crate::engine::EngineConfig) -> u64 {
    if cfg.lanes > 1 { 0 } else { cfg.more_commands.unwrap_or(0) }
}

/// The rows of the steps that a load runs in whole programs, where it does (`step::whole`).
fn step_rows(source: &super::engine::Proposals) -> Vec<u32> {
    [16, 8, 1].into_iter().filter(|&t| t == 1 || source.verifies(t)).collect()
}

/// All that the prompts of a load could have in the room for commands that several lanes have (`wide`).
fn without_lanes(profile: commands::Profile, groups: u64, wide: u64) -> Result<Choice> {
    Ok(commands::Profile { wide, ..profile }.for_context(groups)?.last().copied().ok_or("no Direct command plans")?)
}

/// The command plan of a load that `plans` lanes share, and those of them whose programs it holds:
/// the first ones that fit, so shorter views of the lanes' attention go before a load is refused.
/// The programs the prompts can do without go before them. (Of the plans whose lanes verify their drafts in
/// turns, whose shorter views are many for little, it is the first one that costs the prompts the fewest.)
// TODO(proof #1217): the one plan offered holds every program the lanes prepare.
fn lane_choice(profile: commands::Profile, groups: u64, plans: Vec<batch::Plan>) -> Result<(Choice, batch::Plan)> {
    let full = without_lanes(profile, groups, plans.first().map_or(0, |p| p.wide))?;
    let (mut last, mut best): (_, Option<(usize, Choice, batch::Plan)>) = ("no plan of the lanes".into(), None);
    for lanes in plans {
        if best.is_some() && !lanes.takes_turns() {
            break;
        }
        match (commands::Profile { lanes: Some(lanes.bill()), wide: lanes.wide, ..profile }).for_context(groups) {
            Ok(choices) => {
                let choice = choices.last().copied().ok_or("no Direct command plans")?;
                let gone = choice.lost(full);
                if !lanes.takes_turns() || gone == 0 {
                    return Ok((choice, lanes));
                }
                if best.as_ref().is_none_or(|b| gone < b.0) {
                    best = Some((gone, choice, lanes));
                }
            }
            Err(e) => last = e,
        }
    }
    best.map(|(_, choice, lanes)| (choice, lanes)).ok_or_else(|| format!("the programs of several lanes do not fit: {last}").into())
}

/// What the open of an owner takes for `hbm_bytes` of its own and the commands of `plan`.
// (a plan has more commands than the common room only where the owner has more: `lane_choice`, `more`)
pub(super) fn reserved(l: &Layout, hbm_bytes: u64, plan: StockCommandPlan) -> Result<DagReservation> {
    let config = DagConfig { hbm_bytes, shared_bytes: plan.shared_bytes() };
    Ok(session_size::reserved(config, session_size::profile(l.geom.experts > 0, true))?)
}

// All model allocations precede serving.
// TODO(proof #1217): account for every byte including page padding.
pub(super) fn memory(
    l: &Layout,
    extra: u64,
    plan: StockCommandPlan,
) -> Result<(DagConfig, [u64; 5])> {
    let room = l
        .bytes
        .checked_add(extra)
        .and_then(|b| b.checked_next_multiple_of(4096))
        .ok_or("Direct NIC size overflow")?;
    let taken = reserved(l, room, plan)?;
    let state = l
        .state_end
        .checked_sub(l.weight_bytes)
        .and_then(|b| b.checked_sub(l.kv_bytes))
        .ok_or("bad Direct state size")?;
    let scratch = l
        .bytes
        .checked_sub(l.state_end)
        .ok_or("bad Direct scratch size")?;
    let ledger = [
        l.weight_bytes,
        l.kv_bytes,
        state,
        scratch,
        session_size::bytes(&taken) - l.bytes,
    ];
    if ledger.iter().sum::<u64>() != session_size::bytes(&taken) {
        return Err("Direct HBM accounting mismatch".into());
    }
    Ok((DagConfig { hbm_bytes: taken.data, shared_bytes: taken.commands }, ledger))
}

/// What a load is for.
pub(super) enum Work<'a> {
    #[cfg(feature = "rapid-family")]
    Rapid(&'a crate::engine::rapid_family::Config),
    /// One request after another.
    Requests { started: SyncSender<Prepared>, requests: Receiver<Ask> },
    /// Several lanes (`cfg.lanes`), served by `serve`. `parent`: the process that holds the card's
    /// queue for this one.
    Lanes { parent: Option<u32>, serve: Serve<'a> },
}

/// The host-memory steps of a Direct Qwen3 / Qwen3.8 / Qwen3.6 load in execution order
/// ([`crate::hostmem::Stage`]), evaluated before opening the card.
// TODO(proof #1217): every host-memory stage of a Direct Qwen3 load (vision encoder,
// target and drafter weights, RoPE tables) is weighed before opening `/dev/accel/accel0`.
pub(super) fn host_steps(
    spec: &super::ModelSpec,
    layout: &Layout,
    drafter: Option<&super::Drafter>,
    vision: Option<(&crate::vision::VisionSpec, &qwen_vl::Site)>,
    caches: super::stream::HostCaches<'_>,
    threads: usize,
) -> Vec<crate::hostmem::Stage> {
    let mut steps = Vec::new();
    if let Some((vs, site)) = vision {
        steps.push(crate::engine::direct_load::host::qwen_vl_vision_stage(vs, site));
    }
    steps.extend(super::stream::weight_steps(layout, spec, drafter, caches, threads));
    steps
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
            .layout_observed_steered(&load.model, cfg.max_ctx, keeps(cfg), tall(cfg), observed(cfg), watched(cfg, &load.model), steer_layer)?;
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
    let word = |fp8| if fp8 { "FP8" } else { "BF16" };
    let drafter = load.proposals.drafter().map_or(String::new(), |d| format!(", drafter: {}", word(d.fp8())));
    let on_disk = load
        .model
        .disk_format
        .as_deref()
        .map_or(String::new(), |d| format!(" (from {d} on disk)"));
    eprintln!("[gaudium] Direct {source}: {} weights{on_disk}, K/V: {}, output layer: {}{drafter}", word(layout.fp8), layout.numbers().name(), word(load.model.lm_head.is_fp8()));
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
    let taps = taps_of(cfg, &load.model, load.nic.is_some())?;
    let capture = nic::capture_plan(&load.model, cfg.lanes)?;
    let extra = taps.as_ref().map_or(0, DirectPlan::hbm_bytes);
    let obs_pages = taps.as_ref().map_or(0, DirectPlan::command_pages) as u64;
    let tower = vision_tower(cfg, load.vision.as_ref())?;
    // a worker parks what its parent planned and admitted (`park_told`)
    let park = park_plan(cfg, &load.model, &load.proposals, load.nic.is_some())?;
    let profile = command_profile(&load.model, &layout, keeps(cfg), load.vision.is_some(), tower.as_ref(), park.as_ref(), [obs_pages, more(cfg)])?;
    let multi_lane_gen = cfg.lanes > 1 && !load.model.is_embedding;
    if matches!(purpose, Work::Lanes { .. }) != multi_lane_gen {
        return Err("a load of several lanes needs a server of them".into());
    }
    let (choices, lanes) = if multi_lane_gen {
        let tapped = batch::Tapped::of(taps.as_ref());
        let (choice, lanes) = lane_choice(profile, layout.paged_groups(), batch::Plan::of(cfg, &load.model, &layout, &gs, tapped)?)?;
        let gone = choice.left_out(without_lanes(profile, layout.paged_groups(), lanes.wide)?);
        if !gone.is_empty() {
            eprintln!("[gaudium] Direct {source}: beside the lanes' programs the prompts do without these optional ones: {}", gone.join(", "));
        }
        (vec![choice], Some(lanes))
    } else {
        (command_sets(profile, &layout)?, None)
    };
    if park.is_some() {
        let bare = command_profile(&load.model, &layout, keeps(cfg), load.vision.is_some(), tower.as_ref(), None, [obs_pages, more(cfg)])?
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
    session_size::reserved(config, session_size::profile(routed, true))?;
    let quant = fp8_pack::cache_dir_of(cfg);
    let host_caches = super::stream::HostCaches {
        quant: quant.as_deref(),
        recipe: cfg.cache_dir.as_deref().filter(|_| !cfg.no_cache),
        draft_dir: match &load.proposals {
            super::engine::Proposals::Drafter { draft, .. } => Some(draft.as_path()),
            _ => None,
        },
        draft_act: cfg.step.draft_fp8_act.as_deref(),
    };
    let vision_site = load.vision.as_ref().map(|vs| {
        let site = match &tower {
            Some(tower) => qwen_vl::Site::Card(tower.clone()),
            None => qwen_vl::Site::Host(cfg.vision_host_budget_bytes),
        };
        (vs, site)
    });
    let steps = host_steps(
        &load.model,
        &layout,
        load.proposals.drafter(),
        vision_site.as_ref().map(|(vs, site)| (*vs, site)),
        host_caches,
        crate::engine::direct_load::packing::load_threads(),
    );
    let lane_media = multi_lane_gen
        .then(|| load.vision.as_ref().map(|vs| crate::engine::lane_media::LaneImages::stage(cfg, vs)))
        .flatten();
    crate::engine::direct_load::host::check(&steps, lane_media)?;
    // TODO(proof #1217): every header and configuration this load reads is parsed ahead of the grant.
    let draft = match &load.proposals {
        super::engine::Proposals::Drafter { draft, block } => Some((draft.as_path(), block)),
        _ => None,
    };
    let files = Checkpoints::open(&cfg.model_dir, draft, &load.model, cfg.verbose)?;
    let act = super::stream::upload_scales(cfg, &load.model)?;
    let first_special = crate::tokenizer::tiktoken::first_added_token(&cfg.model_dir).unwrap_or(layout.vocab());
    let mut encoder = match (&load.vision, &tower) {
        (Some(vs), None) => Some(Encoder::Host(Box::new(HostVision::load(
            &files.model,
            vs,
            cfg.vision_host_budget_bytes,
        )?))),
        _ => None,
    };
    let images = if routed { Some(crate::engine::direct_experts::routes::Images::checked(load.nic.clone())?) } else { None };
    let mut kept = KeptImages::default();
    let (_guard, lease) = match &purpose {
        #[cfg(feature = "rapid-family")]
        Work::Rapid(_) => Lease::acquire_for(None)?,
        Work::Lanes { parent, .. } => crate::engine::direct_owner::acquire(*parent)?,
        Work::Requests { .. } => Lease::acquire_for(load.remote.as_ref().and_then(|r| r.queue_member))?,
    };
    if let Some(remote) = &load.remote {
        remote.inherit_queue_membership()
    }
    // SCAL can hold the device for several seconds before open returns.
    // This worker owns the grant. The HTTP parent keeps its UI profile.
    let local_live;
    #[cfg(feature = "rapid-family")]
    let rapid_config = match &purpose { Work::Rapid(c) => Some(*c), _ => None };
    let live = match &purpose {
        #[cfg(feature = "rapid-family")]
        Work::Rapid(c) => &c.live,
        _ => {
            local_live = crate::live_report::LiveReporter::for_active_device(&cfg.model_dir);
            &local_live
        }
    };
    live.set_phase("loading", format!("opening Direct {source}"));
    let wide = lanes.as_ref().map_or_else(|| more(cfg), |l| l.wide);
    config.hbm_bytes += crate::engine::direct_trace::notes_room();
    let pool = session_size::profile(routed, wide > 0);
    let reservation = session_size::reserved(config, pool)?;
    crate::engine::direct_hbm::check_free(&reservation, pool)?;
    let arcs = VerifiedArcs::default();
    let mut s = match (&images, &load.nic) {
        (Some(images), _) => {
            // the largest command area the card has room for
            let sizes = offers.iter().rev().map(|p| DagConfig { hbm_bytes: config.hbm_bytes, shared_bytes: p.shared_bytes() }.into()).collect::<Vec<_>>();
            images.open(&sizes, &lease, &arcs)?
        }
        (None, Some(path)) => nic::open(path, config.hbm_bytes, &offers, &lease, &arcs)?,
        (None, None) => crate::engine::direct_hbm::on_its_card(DagSession::open_stock_sram_planned(config.hbm_bytes, &offers)?)?,
    };
    live.set_phase("loading", format!("preparing Direct {source} programs"));
    let mut hooks = None;
    // (what reads the steps of several lanes)
    let mut readers = None;
    let mut serving = false;
    let work = (|| -> Result<Left> {
        lease.verify()?;
        if s.has_compact_mme() != routed || fs::read_to_string("/proc/self/maps")?.contains("libSynapse.so") {
            return Err(format!("Direct {source} needs an isolated {} MME owner", if routed { "Compact" } else { "stock" }).into());
        }
        let choice = choices
            .iter()
            .find(|c| c.plan.shared_bytes() == s.shared_bytes())
            .copied()
            .ok_or("unrecognized Direct command capacity")?;
        // The rows of the steps that run in whole programs.
        let rows = step_rows(&load.proposals);
        let whole = lanes.is_none() && !routed && !matches!(load.proposals, super::engine::Proposals::Embed { .. }) && step::whole::applies(&layout);
        let choice = if whole { choice.beside_steps(profile, layout.paged_groups(), step::whole::wanted(&layout, &rows)?) } else { choice };
        let coverage = choice.coverage;
        let report = plan(&layout, extra, tower.as_ref(), park.as_ref(), lanes.as_ref(), choice.plan, wide > 0)?.report;
        let ledger = report.totals();
        super::engine::publish(&report, &live);
        s.set_completion_spin_limit(Duration::from_millis(10))?;
        crate::engine::direct_trace::configure_sob_audit(&mut s)?;
        // (here, so that the one close below also ends a session whose first report is missing)
        let counters = if routed { Counters::begin(&mut s, &lease)? } else { Counters::default() };
        let slab = s.alloc_hbm(layout.bytes)?;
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
        // Score slots of the 512-row attention pipeline over FP8 values. An owner that routes experts
        // refuses a program that writes them in turn, and keeps its scores in HBM.
        let score_sram = if layout.long() && layout.tall() && layout.half_attention() && !routed {
            let bytes = step::pages::score_sram(layout.geom.heads());
            if s.sram_remaining() < bytes + super::clear::LONG_TILE {
                return Err("Direct attention scores and zero tile exceed SRAM".into());
            }
            let buf = s.alloc_sram_aligned(bytes, 128)?;
            if cfg.verbose {
                eprintln!("[gaudium] attention SRAM remaining {}", s.sram_remaining());
            }
            Some(buf.span())
        } else {
            None
        };
        let mut prompt_stages = None;
        let mut tall_stages = None;
        let mut glue = false;
        let mut programs = vec![];
        let mut sites = Sites::new();
        let mut readout_parts = vec![];
        let mut samples = vec![];
        let mut listings = vec![];
        let prompt_stages_each = stagger::stages(&layout);
        // Over FP8 K/V every position runs the paged attention: the one-page programs of the
        // first 4,096 positions, their paired and batched prompt tiles and their short views read
        // a BF16 cache, and are not prepared.
        let kv8 = layout.kv8();
        let mut whole_graphs = vec![];
        let mut lanes_draft = None;
        for (w, g) in gs {
            check_stop()?;
            // A verify width the load never runs only shapes its layout.
            if matches!(w, 8 | 16) && lanes.is_none() && !load.proposals.verifies(w) {
                continue;
            }
            // (the lanes' steps have programs of their own, and those of the drafter from one of these)
            if w <= 16 && lanes.is_some() {
                if w == 8 && !layout.seed {
                    lanes_draft = Some(g);
                }
                continue;
            }
            if w == ROWS as u32 && layout.pairs() {
                let mut v = layout.bind(slab.span(), w, false)?;
                let full = stagger::paired(&g, v, &mut lib, &cfg.kernels_dir)?;
                v.attention = Attention::Early;
                let early = stagger::paired(&g, v, &mut lib, &cfg.kernels_dir)?;
                if full.len() != prompt_stages_each || early.len() != full.len() {
                    return Err("incomplete paired prompt".into());
                }
                let middle = if coverage.has(Group::Paired2K) {
                    v.attention = Attention::K2;
                    let m = lib.alternative(|lib| stagger::paired(&g, v, lib, &cfg.kernels_dir))?;
                    if m.len() != full.len() {
                        return Err("missing paired prompt stage".into());
                    }
                    Some(m.into_iter())
                } else {
                    None
                };
                prompt_stages = Some((full, early, middle));
            }
            if w == 512 && tall_pairs(&layout) {
                // Both tiles repeat the full-view 512-row lowering. The later
                // one keeps private activations and reads its projection
                // inputs from memory, since one bank of SRAM holds one tile.
                let mut a = layout.bind(slab.span(), w, false)?;
                a.pair = true;
                a.local = local.map(|l| l.rows(w)).transpose()?;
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
                            score_sram,
                        )?;
                        step::tall::attach(parts, calls)?;
                    }
                    glue = true;
                }
                tall_stages = Some(step::tall::plan_for(first, second, layout.seed)?);
            }
            if layout.packs() {
                let local = local.filter(|_| matches!(w, 256 | 512)).map(|l| l.rows(w)).transpose()?;
                let views = super::layout::Views { attention: Attention::Early, packed: true, local, ..layout.bind(slab.span(), w, false)? };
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
                let parts = step::lower(&super::sampler::lists(w, layout.geom.vocab), layout.bind(slab.span(), w, false)?, &mut lib, &cfg.kernels_dir, false)?;
                let [list] = <[_; 1]>::try_from(parts).map_err(|_| "row list graph changed")?;
                listings.push((w, list));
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
            // (no prompt tile runs beside a step, so its scores and probabilities take the tiles' SRAM)
            let sram = score_sram.or(local.map(super::layout::Local::area));
            steps = Some(step::whole::Steps::plan(&graphs, &layout, slab.span(), sram, &mut lib, &cfg.kernels_dir, tables, late)?);
        }
        lease.before_program()?;
        let mark_pages = crate::engine::direct_trace::mark_pages();
        let mut short = step::pages::ShortGroups::default();
        if wide > 0 && lanes.is_none() && routed && load.model.fp8_weights && layout.tall()
            && layout.paged_groups() > 1 && !layout.half_attention() && step::pages::ShortGroups::enabled()
        {
            short.reserve(&mut s, super::clear::LONG_TILE, mark_pages)?;
        }
        let mut long_plan = layout
            .long()
            .then(|| {
                step::pages::Plan::lower(
                    &layout,
                    slab.span(),
                    &mut lib,
                    &cfg.kernels_dir,
                    score_sram,
                    choice.forms,
                    step::pages::ShortGroups::enabled().then_some(&mut short),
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
            Some(p) => Some(p.kernels(&mut lib, &cfg.kernels_dir, lanes_draft.as_ref(), &layout)?),
            None => None,
        };
        // What a block of a prompt touches that several cards read: a tile, or a stage of a pair by the
        // programs it may take.
        let (mut blocks, mut stage_uses) = (None, vec![]);
        if load.group.is_some() {
            let of = |bank: bool| programs.iter().find(|p| p.0 == (512, bank, Attention::Full)).map(|p| p.2.as_slice());
            let own = draft_parts(&layout, 512)?;
            if let Some(stages) = &tall_stages {
                let caches = |layer: usize| -> Result<Vec<std::ops::Range<u64>>> {
                    let of = |kind: &str| layout.fields.get(&format!("L{layer}_{kind}")).map(|f| slab.address() + f.offset..slab.address() + f.offset + f.bytes);
                    Ok(["kcache", "vcache"].map(of).into_iter().collect::<Option<_>>().ok_or("attention without caches")?)
                };
                stage_uses.extend(stages.iter().map(|stage| [1, 2].map(|programs| stage.uses(&lib, programs, caches))));
            } else if let (Some(a), Some(b)) = (of(false), of(true)) {
                blocks = Some(rotate::Blocks::tiles(&lib, [a, b].map(|p| &p[..p.len().saturating_sub(own)]))?);
            } else {
                eprintln!("[gaudium] Direct {source}: no prompt tiles of 512 rows, so each card reads the prompts of its own requests alone");
            }
        }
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
        // (the lanes have the heads of their drafters themselves)
        if readouts.len() != if layout.seed || lanes.is_some() { 0 } else { 2 * [8, 16].iter().filter(|&&w| load.proposals.verifies(w)).count() } {
            return Err("missing drafter readout".into());
        }
        let mut sampled = BTreeMap::new();
        let mut lists = BTreeMap::new();
        for (parts, built) in [(samples, &mut sampled), (listings, &mut lists)] {
            for (w, part) in parts {
                lease.before_program()?;
                built.insert(w, part.build(&mut s, &kernels)?);
            }
        }
        let mut packed = BTreeMap::new();
        let mut bank: Vec<(&step::Section, Rc<Compiled>)> = Vec::new();
        for &((w, odd, view), form, ref parts) in &programs {
            let before = s.free_command_pages();
            let list = prepare_parts(&mut s, &kernels, &lease, &mut bank, (w, odd), layout.only_pages(w), parts, cfg.verbose)?;
            if cfg.verbose {
                eprintln!("[gaudium] Direct program T{w}, odd={odd}, attention={view:?}, packed={}, pages={}", form == Use::Packed, before - s.free_command_pages());
            }
            match form {
                Use::Packed => packed.insert(w, list),
                Use::Serial => code.insert((w, odd, view), list),
            };
        }
        let mut paired = Vec::new();
        if let Some((full, early, mut middle)) = prompt_stages {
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
                    "[gaudium] Direct paired T256, pages={}, full={full}, early={early}, middle={middle}",
                    before - s.free_command_pages()
                );
            }
            paired = stages;
        }
        if paired.is_empty() == layout.pairs() {
            return Err("missing prompt program".into());
        }
        let tall = match tall_stages {
            Some(stages) => {
                let before = s.free_command_pages();
                if cfg.verbose {
                    eprintln!("[gaudium] Direct paired T512, {} stages, {before} free pages", stages.len());
                }
                let mut steps = Vec::with_capacity(stages.len());
                let (mut told, mut uses) = (stage_uses.into_iter(), vec![]);
                for (index, stage) in stages.into_iter().enumerate() {
                    lease.before_program()?;
                    let made = stage
                        .prepare(&mut s, &kernels)
                        .map_err(|e| format!("paired 512-row stage {index}: {e}"))?;
                    if let Some([one, two]) = told.next() {
                        uses.extend(if made.len() == 1 { one? } else { two? });
                    }
                    steps.extend(made);
                }
                if load.group.is_some() {
                    uses.truncate(steps.len() - if layout.seed { 0 } else { 2 });
                    blocks = Some(rotate::Blocks::Pairs(uses));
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
        let (of_one, of_lanes) = if multi_lane_gen { (None, taps) } else { (taps, None) };
        if let (Some(vs), Some(tower)) = (&load.vision, tower) {
            lease.before_program()?;
            live.set_phase("loading", format!("loading Direct {source} vision tower"));
            files.unchanged()?;
            let before = s.free_command_pages();
            encoder = Some(Encoder::Card(QwenVision::load(&mut s, &cfg.kernels_dir, &files.model, vs, tower, None)?));
            eprintln!("[gaudium] Direct {source} vision tower: {} command pages, {} left", before - s.free_command_pages(), s.free_command_pages());
        }
        lease.before_program()?;
        let clear = super::clear::Reset::build(&mut s, slab, &layout, &lease)?;
        let halves = Halves::build(&mut s, &layout, slab.span())?;
        lease.before_program()?;
        let before_cache = s.free_command_pages();
        let cache = super::reuse::Reuse::build(&mut s, &layout, slab.span(), park, &lease)
            .map_err(|e| format!("Direct prefix programs: {e}"))?;
        let prefix_pages = before_cache - s.free_command_pages();
        let disk = super::reuse::disk(&load, &layout, slab)?;
        let cache = match cache {
            Some(c) if lanes.is_none() => Some(c.with_host(&mut s, &layout, slab, &lease)?),
            cache => cache,
        };
        let cache = cache.map(|c| c.with_disk(disk)).transpose()?;
        let lanes_plan = lanes;
        let mut lanes = match lanes_plan.as_ref().zip(lane_slots.as_ref()) {
            Some((p, slots)) => {
                lease.before_program()?;
                let sram = score_sram.or(local.map(super::layout::Local::area));
                let lanes = batch::Lanes::prepare(p, &mut s, &kernels, slots, lanes_draft.as_ref(), &layout, slab.span(), sram, &clear, &cfg.kernels_dir)?;
                if let Some(plan) = of_lanes {
                    readers = Some(lanes.readers(plan, (slab, &layout), &cfg.model_dir, &mut s, &arcs)?);
                }
                Some(lanes)
            }
            None => None,
        };
        // Bind one-lane readers after vision tower, reset and prefix programs so optional
        // observatory gather programs never take command pages away from required load stages.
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
        // Whatever else the load needs is prepared by now, and the plan has room for `alone`.
        let mut whole = WholeSteps::new();
        let mut whole_pages = 0;
        if let Some(((lanes, plan), loaded)) = lanes.as_mut().zip(lanes_plan.as_ref()).zip(lane_slots.as_ref()) {
            lease.before_program()?;
            whole_pages += lanes.fill(plan, &mut s, &kernels, loaded)?;
        }
        if let Some(steps) = &mut steps {
            let order: Vec<u32> = steps.forms.iter().map(|f| f.pages).collect();
            let left = &mut steps.left;
            fill(
                &mut (&mut s, &mut bank),
                u32::try_from(layout.kv_rows() / super::KV_CHUNK)?,
                &order,
                |(s, bank), i| {
                    let before = s.free_command_pages();
                    let form = &steps.forms[i];
                    // (a traced step writes its marks to free pages)
                    let made = if before < mark_pages { None } else { whole_steps(s, &kernels, &lease, bank, &form.steps)? };
                    whole_pages += before - s.free_command_pages();
                    let room = made.is_some();
                    if !room {
                        form.steps.iter().for_each(|(t, _)| left.add(step::whole::kind(*t, "command pages"), form.pages.to_string()));
                    }
                    for (t, both) in made.into_iter().flatten() {
                        whole.entry(t).or_default().insert(form.pages, both);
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
                "[gaudium] Direct {source} whole programs of steps, by rows and pages of {} positions: {}, {whole_pages} command pages; {}",
                super::KV_CHUNK,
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
        if let Some(pages) = &mut pages {
            let before = s.free_command_pages();
            let (groups, replaced) = short.prepare(pages, &mut s, &kernels, &lease, mark_pages)?;
            if cfg.verbose && groups > 0 {
                eprintln!("[gaudium] Direct {source} short BF16 attention in {groups} groups, {replaced} full programs in SRAM, {} spare command pages used", before - s.free_command_pages());
            }
        }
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
            counters,
            lease: &lease,
            slab,
            layout: &layout,
            pages,
            tall,
            glue,
            code,
            whole,
            sides: Sides::new(&layout)?,
            paired,
            packed,
            cost: Default::default(),
            sampled,
            lists,
            readouts,
            clear,
            halves,
            valid: None,
            cache,
            doubt: false,
            images: None,
            rope_rows: crate::engine::rope::RopeRows::loaded(layout.program()),
            observer,
            reports: None,
            draft_ring: load.proposals.drafter().map_or(0, |d| d.ring()),
            draft_window: load.proposals.drafter().map_or(0, |d| d.window() as usize),
            draft_skip: 0,
            calib: load.calib.clone().map(|c| Reading { sites, into: c, rows: 0 }),
            first_special,
            steer: None,
            steer_readout: None,
            steer_verified_steps: 0,
            last_prompt_tiles: (0, 0, None),
            reading: None,
            relay: None,
        };
        runner.verify()?;
        live.set_phase("loading", format!("uploading Direct {source} weights"));
        Weights {
            live: &live,
            files,
            draft: draft.map(|(_, block)| block),
            draft_act: cfg.step.draft_fp8_act.as_deref(),
            act,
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
            runner.steer_readout = Some(crate::engine::direct_steer::SteerReadout::new(&rt.plan, 1));
            runner.steer = Some(rt);
        }
        let mut host_rows = if lanes.is_none() {
            nic::bind_host_rows(
                &load.model,
                &layout,
                slab,
                capture.as_ref(),
                runner.steer.as_ref().map(|rt| &rt.plan),
            )?
        } else {
            None
        };
        let mut capture = capture
            .map(crate::engine::insight::direct::decode_capture::Plan::open_shared)
            .transpose()?;
        if let Some((group, blocks)) = load.group.as_ref().zip(blocks.as_ref()) {
            runner.relay = Some(rotate::join(&layout, slab.span(), group, blocks)?);
        }
        lease.before_program()?;
        crate::engine::mem_report::note_sram_peak(live, &*runner.s);
        let (started, requests) = match (purpose, lanes) {
            (Work::Lanes { serve, .. }, Some(lanes)) => {
                let inputs = qwen_vl::lane_inputs(&mut encoder, cfg.lanes as usize)?;
                let card = if let Some(Encoder::Card(card)) = &encoder { Some(card) } else { None };
                let pictures = load.vision.as_ref().zip(inputs).map(|(spec, inputs)| super::image::Pictures::new("Qwen3", cfg, spec, inputs));
                let mut server = batch::Server::new(&mut runner, lanes, &load, pictures, card, readers.as_mut(), ledger)?;
                live.set_phase("idle", "ready");
                serving = true;
                let left = serve(&mut server)?;
                drop(server);
                return left.verified(|| runner.verify()).map(|()| left);
            }
            #[cfg(feature = "rapid-family")]
            (Work::Rapid(c), None) => {
                serving = true;
                rapid::screen(c, &mut runner)?;
                runner.verify()?;
                return Ok(Left::Whole);
            }
            (Work::Requests { started, requests }, None) => (started, requests),
            _ => return Err("a load of several lanes needs a server of them".into()),
        };
        live.set_phase("idle", "ready");
        serving = true;
        started
            .send(Prepared {
                profile: live.profile_handle(),
                ledger,
                tapped: taps.is_some(),
            })
            .map_err(|_| "Direct load cancelled")?;
        let mut left = Left::Whole;
        while let Some(ask) = direct_host::next_request(&requests, |stop| match runner.cache.as_mut() {
            Some(cache) => cache.idle(runner.s, &lease, stop),
            None => Ok(()),
        })? {
            runner.counters.before_step(runner.s)?;
            let request = match ask {
                Ask::Generate(request) => *request,
                Ask::Embed(texts) => {
                    if let Err(e) = runner.answer(&load, encoder.as_mut().map(|e| (e, &mut kept)), texts) {
                        left = Failed::from(e).closed_as_usual()?;
                        break;
                    }
                    continue;
                }
            };
            let reply = request.reply.clone();
            let launches = request.forward_launches(&live);
            let together = request.params.together.is_some();
            if let Some(relay) = runner.relay.as_ref().filter(|_| together) {
                relay.asked();
            }
            live.begin_request(
                request.prompt.len() as u64,
                super::engine::label(load.model.family),
                if request.widths.is_empty() {
                    "K=0"
                } else {
                    source
                },
            );
            let encoder = encoder.as_mut().map(|e| (e, &mut kept));
            let mut result = match capture.as_mut() {
                Some(capture) => runner.request::<true>(&load, encoder, request, taps.as_deref_mut(), host_rows.as_mut(), Some(capture)),
                None => runner.request::<false>(&load, encoder, request, taps.as_deref_mut(), host_rows.as_mut(), None),
            };
            if let Some(ro) = runner.steer_readout.as_mut() {
                ro.end(0);
            }
            if let Some(relay) = runner.relay.as_ref().filter(|_| together) {
                relay.over();
            }
            runner.doubt |= !matches!(&result, Ok(Event::Done(r, ..)) if !r.stopped_by_cancel);
            let steer_dirty = runner.steer_is_dirty();
            if let Some(cache) = runner.cache.as_mut() {
                // a cancelled pass keeps its drained rows unless steering changed mid-request
                let keep = matches!(result, Ok(Event::Done(..))) && !steer_dirty;
                cache.close(keep);
                if matches!(&result, Ok(Event::Done(r, ..)) if r.stopped_by_cancel && r.generated_tokens.is_empty()) {
                    cache.unscored();
                }
                if let Ok(Event::Done(_, _, prefix)) = &mut result {
                    *prefix = cache.stats();
                }
            }
            let finished = runner.observer.as_deref_mut().map_or(Ok(()), Observer::finish);
            if let Some(capture) = capture.as_mut() {
                if result.is_ok() {
                    capture.end();
                } else {
                    capture.abort();
                }
            }
            drop(launches);
            if let Some(end) = answered(
                result,
                finished,
                runner.reading,
                &load.teardown,
                |status| live.end_request_with(status),
                |told| { let _ = reply.send(told); },
            )? {
                left = end;
                break;
            }
        }
        if runner.steer_verified_steps > 0 {
            eprintln!(
                "[q3-direct] GAUDIUM_STEER_VERIFY: {} steps verified, 0 mismatches",
                runner.steer_verified_steps
            );
        }
        left.verified(|| runner.verify()).map(|()| left)
    })();
    #[cfg(feature = "rapid-family")]
    if let Some(c) = rapid_config {
        if work.is_err() { c.closing("error"); }
    }
    let looked = reports::last_look(&mut s);
    let work = work.map_err(|e| if serving { e } else { settled_or_noted(e.to_string(), &mut s, &load.teardown).into() });
    // No command or readout may outlive any of its tensor bindings.
    live.set_phase("closing", format!("retiring Direct {source} hooks"));
    let retired = retire_readers(hooks.map_or(Ok(()), nic::Hooks::close), readers.map(LaneTaps::close));
    live.set_phase("closing", format!("releasing Direct {source}"));
    let left = *work.as_ref().unwrap_or(&Left::Whole);
    let released = left.verified(|| encoder.map_or(Ok(()), |e| e.release(&mut s)));
    let close = both(released, reports::end(s, looked));
    #[cfg(feature = "rapid-family")]
    if rapid_config.is_some() {
        crate::engine::rapid_family::drained(work.is_err(), retired.is_ok() && close.is_ok());
    }
    ended(source, retired, close, work, &load.teardown)
}

/// Ends a request behind the last readouts of its observer: `end` closes it on the dashboard and `send` answers
/// its client, each once and ahead of every step of a close. `None`: the owner goes on with the next request.
/// `rows`: how far a prompt was read that failed.
// TODO(proof #1217): readouts that did not end stop the owner with an error, whatever the request came
// to, and neither error hides the other. An error that keeps the card closed is noted before anybody is told.
fn answered(
    result: Result<Event>,
    finished: std::result::Result<(), String>,
    rows: Option<usize>,
    teardown: &crate::engine::direct_close::Teardown,
    end: impl FnOnce(&str),
    send: impl FnOnce(std::result::Result<Event, String>),
) -> Result<Option<Left>> {
    end(match (&result, &finished) {
        (Ok(Event::Done(r, ..)), Ok(())) if r.stopped_by_cancel => "cancelled",
        (Ok(Event::Done(..)), Ok(())) => "done",
        _ => "error",
    });
    let failed = match result {
        Ok(event) if finished.is_ok() => {
            send(Ok(event));
            return Ok(None);
        }
        Ok(Event::Rejected(why)) => Some(Failed::from(why)),
        Ok(_) => None,
        Err(e) => {
            let failed = Failed::from(e);
            Some(rows.map_or(failed.clone(), |rows| failed.reading(rows)))
        }
    };
    let (why, left) = match (failed, finished) {
        (Some(failed), Ok(())) => (failed.to_string(), failed.closed_as_usual()),
        (failed, finished) => {
            let readouts = finished.err().unwrap_or_default();
            let why = match failed.map(|f| f.to_string()) {
                Some(first) if first.contains(&readouts) => first,
                Some(first) => format!("{first}; then {readouts}"),
                None => readouts,
            };
            (why.clone(), Err(Failed::from(why)))
        }
    };
    if left.is_err() {
        keep_closed(teardown, why.clone());
    }
    send(Err(why));
    Ok(Some(left?))
}

/// A request and the end of its readouts, each well or failed: one end on the dashboard and one answer that tells
/// every error, sent when the note that keeps the card closed is there.
#[cfg(test)]
#[test]
fn a_failed_end_of_the_readouts_keeps_the_error_of_the_request() {
    use std::cell::RefCell;
    const READOUTS: &str = "observer worker stopped";
    let done = |stopped_by_cancel| Ok(Event::Done(Box::new(GenReport { stopped_by_cancel, ..Default::default() }), None, None));
    let refused = || Err(Failed::step_refused("routing mismatch").into());
    let again = Failed::step_refused("routing mismatch").to_string();
    let both = |first: &str| format!("{first}; then {READOUTS}");
    // (the request, whether its readouts end, the dashboard's word, what the client is told, what keeps the card closed)
    type Case = (Result<Event>, bool, &'static str, Option<String>, bool);
    let cases: [Case; 11] = [
        (done(false), true, "done", None, false),
        (done(true), true, "cancelled", None, false),
        (Ok(Event::Rejected("no candidate".into())), true, "error", None, false),
        (refused(), true, "error", Some(again.clone()), false),
        (Err("completion timeout".into()), true, "error", Some("completion timeout".into()), true),
        (done(false), false, "error", Some(READOUTS.into()), true),
        (done(true), false, "error", Some(READOUTS.into()), true),
        (Ok(Event::Rejected("no candidate".into())), false, "error", Some(both("no candidate")), true),
        (refused(), false, "error", Some(both(&again)), true),
        (Err("completion timeout".into()), false, "error", Some(both("completion timeout")), true),
        (Err(READOUTS.into()), false, "error", Some(READOUTS.into()), true),
    ];
    for (result, ends, status, told, closed) in cases {
        let teardown = crate::engine::direct_close::Teardown::default();
        let (ends_told, sent) = (RefCell::new(vec![]), RefCell::new(vec![]));
        let next = answered(
            result,
            if ends { Ok(()) } else { Err(READOUTS.into()) },
            None,
            &teardown,
            |s| ends_told.borrow_mut().push(s.to_owned()),
            |r| sent.borrow_mut().push((r.err(), teardown.lock().unwrap().clone())),
        );
        assert_eq!(*ends_told.borrow(), [status]);
        let note = told.clone().filter(|_| closed);
        assert_eq!(*sent.borrow(), [(told.clone(), note.clone())]);
        match next {
            Ok(None) => assert!(told.is_none()),
            Ok(Some(left)) => assert!(!closed && told.is_some() && left == Left::Whole),
            // (the owner's own end leaves the note as it is, also behind a clean close)
            Err(e) => {
                assert!(closed);
                let run = ended("Qwen3", Ok(()), Ok(()), Err(e), &teardown).unwrap_err();
                assert_eq!((Some(run.to_string()), teardown.lock().unwrap().clone()), (told, note));
            }
        }
    }
    // The rows a failed read got to are told too, ahead of the readouts.
    let teardown = crate::engine::direct_close::Teardown::default();
    let read = answered(Err("completion timeout".into()), Err(READOUTS.into()), Some(4096), &teardown, |_| (), |_| ());
    assert_eq!(read.unwrap_err().to_string(), both(&Failed::from("completion timeout").reading(4096).to_string()));
    // A close that fails behind both keeps both in the note, in their order.
    let why = teardown.lock().unwrap().clone().unwrap();
    let run = ended("Qwen3", Ok(()), Err("D2H did not drain".into()), Err(why.clone().into()), &teardown);
    let left = teardown.lock().unwrap().clone().unwrap();
    assert_eq!(run.unwrap_err().to_string(), left);
    assert!(left.starts_with(&why) && left.contains("D2H did not drain"), "{left}");
}

fn retire_readers(hooks: Result<()>, readers: Option<std::result::Result<(), String>>) -> Result<Option<()>> {
    let had_readers = readers.is_some();
    both(hooks, readers.unwrap_or(Ok(()))).map(|()| had_readers.then_some(()))
}

#[cfg(test)]
#[test]
fn cleanup_errors_from_qwen3_nic_and_reader_close() {
    assert!(matches!(retire_readers(Ok(()), None), Ok(None)));
    assert!(matches!(retire_readers(Ok(()), Some(Ok(()))), Ok(Some(()))));
    for (hooks, readers, want) in [
        (Err("NIC close failed".into()), Some(Ok(())), "NIC close failed"),
        (Ok(()), Some(Err("reader close failed".into())), "reader close failed"),
        (Err("NIC close failed".into()), Some(Err("reader close failed".into())), "NIC close failed; then reader close failed"),
    ] {
        assert_eq!(retire_readers(hooks, readers).unwrap_err().to_string(), want);
    }
}

/// An encoder whose programs were not released is told beside the session, and neither hides the request.
#[cfg(test)]
#[test]
fn cleanup_errors_from_the_qwen3_encoder_and_session() {
    for (left, tried) in [(Left::Whole, true), (Left::Refused, false)] {
        let mut asked = false;
        let released = left.verified(|| {
            asked = true;
            Err::<(), Box<dyn std::error::Error>>("encoder release failed".into())
        });
        let teardown = crate::engine::direct_close::Teardown::default();
        let run = ended("Qwen3", Ok(()), both(released, Err::<(), _>("session close failed")), Err("request failed".into()), &teardown);
        let told = run.unwrap_err().to_string();
        assert_eq!((asked, told.contains("encoder release failed")), (tried, tried), "{told}");
        assert!(told.starts_with("request failed") && told.contains("session close failed"), "{told}");
        assert_eq!(teardown.lock().unwrap().as_ref(), Some(&told));
    }
}

/// How an owner ends: where its readers or its session did not close, the card stays closed, whatever
/// its `work` came to.
// TODO(proof #1217): no session is left unclosed without a note that keeps the card closed.
fn ended(source: &str, retired: Result<impl std::fmt::Debug>, close: Result<()>, work: Result<Left>, teardown: &crate::engine::direct_close::Teardown) -> Result<()> {
    if retired.is_err() || close.is_err() {
        let why = format!("Direct {source} teardown failed, NIC {retired:?}, owner {close:?}");
        let why = match work {
            Ok(left) => format!("{why}, request {left:?}"),
            Err(e) => format!("{e}, {why}"),
        };
        return Err(keep_closed(teardown, why).into());
    }
    work.map(drop)
}

/// A load whose first report never comes leaves a note, so that the worker does not end as a clean one.
#[cfg(test)]
#[test]
fn a_missing_first_report_keeps_the_card_closed() {
    use crate::engine::direct_experts::reports::tests::Fake;
    for (missing, note) in [(false, false), (true, true)] {
        let mut s = if missing { Fake::silent() } else { Fake::default() };
        let work = Counters::start(&mut s, || Ok(())).map(|_| Left::Whole);
        assert_eq!(work.is_err(), missing);
        let looked = reports::look_within(&mut s, Duration::from_millis(5));
        let teardown = crate::engine::direct_close::Teardown::default();
        let run = ended("Qwen3", Ok(()), reports::end(s, looked), work, &teardown);
        assert_eq!((run.is_err(), teardown.lock().unwrap().is_some()), (missing, note));
    }
}

/// A request that failed and a session that did not close are both told, the request's error first and as
/// its client got it.
#[cfg(test)]
#[test]
fn a_failed_close_keeps_the_error_of_the_request() {
    const READ: &str = "calibration read: \"L0_h\"\ncompletion timeout";
    let teardown = crate::engine::direct_close::Teardown::default();
    let run = ended("Qwen3", Ok(()), Err("D2H did not drain".into()), Err(READ.into()), &teardown);
    let left = teardown.lock().unwrap().clone().unwrap();
    assert_eq!(run.unwrap_err().to_string(), left);
    assert!(left.starts_with(READ) && left.matches("completion timeout").count() == 1 && left.contains("D2H did not drain"), "{left}");
}

// A linear verify step commits a contiguous prefix. Its last row supplies
// the next anchor, including when every candidate was accepted.
// TODO(proof #1217): no uncommitted position enters a readout,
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
// TODO(proof #1217): a seed chain starts at the committed anchor,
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
    // TODO(proof #1217): the proposal and its drained verification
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

// TODO(proof #1217): only overlap a drained prefix with a
// strictly later tile. Join before publishing, cancellation or reuse.
fn overlap_radar<R>(
    old: Option<impl FnOnce() -> std::result::Result<(), String> + Send>,
    issue: impl FnOnce() -> Result<R>,
) -> Result<R> {
    let Some(task) = old else { return issue() };
    crate::threads::scope_result(|scope| {
        let worker = crate::threads::spawn_scoped_on(
            std::thread::Builder::new().name("prefill-radar".into()), scope, task,
        )?;
        let tile = issue();
        crate::threads::wait(worker).map_err(|_| "prefill radar thread failed")??;
        tile
    })
}

impl Runner<'_> {
    fn request<const CAPTURE: bool>(
        &mut self,
        load: &Load,
        encoder: Option<(&mut Encoder, &mut KeptImages)>,
        mut r: Request,
        mut readouts: Option<&mut Taps>,
        mut host_rows: Option<&mut crate::engine::insight::direct::host_rows::HostRows>,
        mut capture: Option<&mut Capture>,
    ) -> Result<Event> {
        use super::{readout::Readout, spec::WidthPolicy};
        let start = Instant::now();
        let p = &r.params;
        let prompt = r.prompt.len();
        let plain = r.widths.is_empty();
        // TODO(proof #1217): a seed request is the target's K=0 or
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
        let prefill_draft = prefill_needs_drafter(self.layout, !plain, self.cache.is_some() && p.cache_prompt);
        // A drafter context pass writes ring slots (position mod ring rows).
        // Every slot of a pass that ends a full ring before the prompt does
        // is written again by a later pass of this prompt, so the final ring
        // and every read of it are unchanged.
        let draft_skip = if prefill_draft { skipped_context(self.draft_ring, prompt) } else { 0 };
        self.draft_skip = draft_skip;
        use crate::engine::direct_pages::joint::Numbers;
        let label = match (load.model.fp8_weights, self.layout.numbers()) {
            (true, Numbers::Values8) => "FP8 (BF16 keys, FP8 values)",
            (true, Numbers::Bf16) => "FP8 (BF16 K/V)",
            (false, Numbers::Bf16 | Numbers::Values8) => "BF16",
            (true, Numbers::Fp8) => "FP8 (FP8 K/V)",
            (false, Numbers::Fp8) => "BF16 (FP8 K/V)",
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
        if CAPTURE {
            let capture = capture.as_deref_mut().ok_or("missing Direct decode capture")?;
            capture.begin(&r.prompt.iter().map(|&id| id as i32).collect::<Vec<_>>());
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
                let im = match Images::encode(encoder, kept, self.s, None, vs, &r.prompt, images, [self.layout.geom.vocab, self.layout.context()], &cancelled) {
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
        let (dose_cell, mode_cell, init_dose, init_mode, steer_mark) = if auto_probe.is_some() {
            let (cell, mc) = match load.remote.as_deref() {
                Some(c) => (Some(c.steer_dose_cell()), Some(c.steer_mode_cell())),
                None => (r.steer_dose.as_deref(), None),
            };
            (cell, mc, 0.0, crate::engine::direct_steer::WIRE_MODE_AUTO_UNARMED, None)
        } else {
            match load.remote.as_deref() {
                Some(c) if self.steer.is_some() => {
                    let cell = c.steer_dose_cell();
                    let mc = c.steer_mode_cell();
                    let snap = crate::engine::direct_steer::InitialDose::snapshot(
                        cell,
                        self.steer.as_ref().map(|rt| &rt.plan),
                    );
                    (Some(cell), Some(mc), snap.dose, mc.load(std::sync::atomic::Ordering::Acquire), snap.mark)
                }
                Some(_) => (None, None, 0.0, crate::engine::direct_steer::WIRE_MODE_OFF, None),
                None => (r.steer_dose.as_deref(), None, r.init_steer_dose, r.init_steer_mode, r.steer_mark),
            }
        };
        if let Some(rt) = &mut self.steer {
            self.lease.before_program()?;
            // TODO(proof #1217): a failed initial steering dose H2D upload is a fatal
            // device error that ends the owner session, never a soft request rejection.
            rt.begin_request(self.s, 0, init_dose, self.images.is_some())?;
        }
        if let Some(ro) = self.steer_readout.as_mut() {
            ro.begin(0, p.insight.clone(), init_mode, init_dose);
        }
        // (cards that read together all start at the first row)
        let together = p.together.filter(|_| self.relay.is_some() && self.images.is_none() && auto_probe.is_none());
        // TODO(proof #1217): only the card that goes on answers a request that all cards got.
        if together.is_none() && p.together.is_some_and(|t| !t.goes_on) {
            report.stopped_by_cancel = true;
            return Ok(done(report, vision));
        }
        let kind = if together.is_some() { p.reuse().afresh() } else { p.reuse() };
        let marks = super::reuse::Marks::new(
            r.positions,
            steer_mark,
            self.images.as_ref().map_or(&[], |v| v.ids.as_slice()),
        );
        if let Some(cache) = self.cache.as_mut() {
            // parking copies go through the live state, which the reset clears next
            cache.before_reset(self.s, self.lease, &r.prompt, kind, &marks)?;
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
            let d = crate::engine::shared::sampling::dev_params(p, load.model.vocab);
            self.put("samp_f", &d.f.map(f32::to_bits))?;
            self.put("samp_i", &d.i.map(|i| i as u32))?;
            self.put("samp_rsel", &[0])?;
        }
        let mut policy = WidthPolicy::with_cost(&r.widths, self.cost.clone());
        let mut pos = 0usize;
        let mut odd = false;
        if let Some(cache) = self.cache.as_mut() {
            let found = cache.begin(self.s, self.lease, &r.prompt, kind, prefill_draft, self.layout.seed, &marks)?;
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
            t.begin(0, p.insight.clone(), self.in_place(report.reused_tokens))?;
        }
        if report.reused_tokens != 0 {
            self.live.set_cached(report.reused_tokens);
        }
        if let Some((who, mut relay)) = together.and_then(|who| Some((who, self.relay.take()?))) {
            let live = self.live;
            let progress = |rows: usize| -> Result<bool> {
                live.prefill_progress(rows as u64);
                Ok(remote.map(|c| c.prompt_progress(rows as u64, 0)).transpose()?.unwrap_or(false))
            };
            // (one that goes on from rows it has does not start with the others)
            let read = if pos == 0 {
                self.reading = Some(prompt);
                rotate::read(self, &mut relay, &r.prompt, prefill_draft, who, &cancelled, &progress)
            } else {
                Ok(relay.alone(who))
            };
            self.relay = Some(relay);
            match read? {
                CardsRead::Alone => {}
                // TODO(proof #1217): no later request starts from what a card holds of a prompt it
                // read only in part.
                CardsRead::Elsewhere => {
                    if let Some(cache) = self.cache.as_mut() {
                        cache.taint();
                    }
                    report.stopped_by_cancel = true;
                    return Ok(done(report, vision));
                }
                CardsRead::Here(rows) => {
                    (pos, odd) = (rows, rows % 1024 == 512);
                    self.live.prefill_progress(rows as u64);
                    let drafted = self.draft_skip == 0 || pos >= self.draft_skip.saturating_add(self.draft_window);
                    if let Some(cache) = self.cache.as_mut() {
                        // (the positions on the way were never copied)
                        cache.part_done(self.s, self.lease, pos, !odd, drafted)?;
                    }
                }
            }
        }
        let mut previous = 0;
        let mut next = vec![];
        let mut decode = None;
        // The drafts of a step that may count.
        let most = p.draft_tokens.most();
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
            let tile = (prefill && !cached).then(|| match self.next_tile(pos, prompt, odd) {
                // (a prompt that is read ahead gives way behind every tile)
                NextTile::Tall if p.read_ahead => NextTile::One(512, 512),
                tile => tile,
            });
            self.reading = tile.map(|tile| {
                let rows = match tile {
                    NextTile::One(_, n) | NextTile::Pair(n) => n,
                    NextTile::Tall => 1024,
                };
                prompt.min(pos + rows)
            });
            let w = if cached {
                1
            } else if let Some(tile) = tile {
                match tile {
                    NextTile::One(w, _) => w,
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
                || self.check_steer_live(
                    dose_cell,
                    mode_cell,
                    remote.is_some_and(|c| c.steer_live_overridden()),
                ),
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
                    self.paired_prompt(pos, &r.prompt[pos..pos + rows], prefill_draft)
                })?;
                // Continue from the second tile's logical input position. The
                // shared prefill exit still commits it, caches and emits once.
                pos += ROWS;
                odd = true;
                self.put("cursor", &[pos as u32])?;
            } else if tall_pair {
                overlap_radar(previous_keys.take(), || {
                    self.paired_tall(pos, &r.prompt[pos..pos + 1024], prefill_draft, None)
                })?;
                pos += 512;
                odd = true;
                self.put("cursor", &[pos as u32])?;
            }
            let covered = match tile {
                Some(NextTile::One(_, rows)) => rows,
                _ if prefill => (prompt - pos).min(w),
                _ => w,
            };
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
                            prefill_draft,
                        )
                    })?
                };
                if let Some((reading_idx, vrow)) = auto_probe {
                    if prefill_start <= vrow && vrow < pos + covered {
                        auto_probe = None;
                        let (verdict, mark) = self.steer_eval_auto_1l(reading_idx, vrow)?;
                        if let Some(c) = remote {
                            c.steer_verdict(verdict)?;
                        } else {
                            let _ = r.reply.send(Ok(Event::SteerVerdict(verdict)));
                        }
                        if verdict.armed && verdict.dose != 0.0 {
                            // Armed: mirror dose and armed mode into live cells, drop unsteered
                            // probe state, and restart prompt from row 0 at verdict.dose + fixed_dose_mark.
                            if let Some(cell) = dose_cell {
                                cell.store(verdict.dose.to_bits(), std::sync::atomic::Ordering::Relaxed);
                            }
                            if let Some(mc) = mode_cell {
                                mc.store(
                                    crate::engine::direct_steer::WIRE_MODE_AUTO_ARMED,
                                    std::sync::atomic::Ordering::Release,
                                );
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
                                cache.before_reset(self.s, self.lease, &r.prompt, p.reuse(), &steered_marks)?;
                                report.park = cache.park_last();
                            }
                            self.reset()?;
                            pos = 0;
                            odd = false;
                            report.prefix_common = 0;
                            report.reused_tokens = 0;
                            self.draft_skip = draft_skip;
                            if let Some(cache) = self.cache.as_mut() {
                                let found = cache.begin(
                                    self.s,
                                    self.lease,
                                    &r.prompt,
                                    p.reuse(),
                                    prefill_draft,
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
                                t.begin(0, p.insight.clone(), self.in_place(report.reused_tokens))?;
                            }
                            continue;
                        }
                    }
                }
                let may_store = crate::engine::direct_steer::prompt_may_store(self.steer_is_dirty());
                let end = pos + covered;
                let filled = pos + w;
                let late = pair.is_some() || tall_pair;
                let image_blocked_pair = !late && end >= 2 * ROWS && self.image_within(end - 2 * ROWS);
                let whole = self.layout.whole_boundary(end, filled, w, odd, late, image_blocked_pair);
                if let Some(cache) = self.cache.as_mut() {
                    if may_store {
                        let drafted = self.draft_skip == 0 || end >= self.draft_skip.saturating_add(self.draft_window);
                        cache.part_done(self.s, self.lease, end, odd, whole && drafted)?;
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
                // TODO(proof #1217): no token follows from a row without a finite score, whoever picks.
                // (read before the card's sampler runs; who needs every row looks at each below)
                let mut unfounded = Vec::new();
                for i in (first..covered).filter(|&i| !needs_logits && votes[i] as i32 == NO_PICK) {
                    let row = if prefill { self.logits(1, 0)? } else { self.logits(t, i)? };
                    if row.is_none() {
                        unfounded.push(i);
                    }
                }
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
                    self.read_out(width, false, &mut reading)?;
                    let ids = self.get("tokens", width)?;
                    if ids.iter().any(|&i| i >= self.layout.vocab()) {
                        return Err("invalid sampling result".into());
                    }
                    votes[first..covered].copy_from_slice(&ids);
                }
                // The parent takes most tokens from the lists, and asks for a row where its list does not decide.
                let listed = remote.filter(|c| needs_logits && c.wants_shortlist());
                let lists = if listed.is_some() {
                    let width = if prefill { 1 } else { t };
                    self.read_out(width, true, &mut reading)?;
                    self.read(super::sampler::LISTS, u64::from(width) * direct_row_list::LIST_BYTES)?
                } else {
                    vec![]
                };
                // TODO(proof #1217): no request ends as done or cancelled behind a step in which the host
                // found such a row, also one behind a proposal that was turned down.
                if !unfounded.is_empty() {
                    return Err(self.not_finite().into());
                }
                for i in first..covered {
                    if cancelled() {
                        report.stopped_by_cancel = true;
                        break;
                    }
                    if i > first && (votes[i - 1] != ids[i] || (!prefill && i > most)) {
                        break;
                    }
                    // (a row without a finite score is refused below)
                    let chosen = match listed.filter(|_| votes[i] as i32 != NO_PICK) {
                        Some(c) => match c.pick_list(votes[i] as i32, direct_row_list::of_row(&lists, if prefill { 0 } else { i })?)? {
                            PickReply::Token(token) => Some(token),
                            PickReply::NeedRow => None,
                            PickReply::Rejected => return Ok(Event::Rejected("Direct host selection refused".into())),
                        },
                        None => None,
                    };
                    let mut logits = if needs_logits && chosen.is_none() {
                        let row = if prefill { self.logits(1, 0)? } else { self.logits(t, i)? };
                        let Some(row) = row else {
                            return Err(self.not_finite().into());
                        };
                        row
                    } else {
                        vec![]
                    };
                    let index = report.generated_tokens.len() + outputs.len();
                    let own = device_sample.then_some(votes[i] as i32);
                    let choice = if let Some(token) = chosen.or(own) {
                        super::readout::Choice {
                            token,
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
                    let wants_steer = self.steer_readout.as_ref().is_some_and(|ro| ro.wants_readout(0));
                    if (CAPTURE || wants_steer) && committed != 0 {
                        let hr = host_rows.as_deref_mut().ok_or("missing shared HostRows")?;
                        self.lease.verify()?;
                        hr.begin_step();
                        if CAPTURE {
                            let capture = capture.as_deref_mut().ok_or("missing Direct decode capture")?;
                            let input = ids[..committed].iter().map(|&id| id as i32).collect::<Vec<_>>();
                            let output = outputs.iter().map(|choice| choice.token).collect::<Vec<_>>();
                            let lp = outputs.iter().map(|choice| choice.probabilities.as_ref().map_or(f32::NAN, |p| p.logprob as f32)).collect::<Vec<_>>();
                            capture.step_on_rows(
                                hr,
                                Step { lane: 0, pos, width: t, committed, odd },
                                &input,
                                &output,
                                &lp,
                                |buf, off, len| self.s.download_range(buf, off, len).map_err(|e| e.to_string()),
                            )?;
                        }
                        if wants_steer {
                            let applied = self.steer.as_ref().map_or(0.0, |rt| rt.current_dose(0));
                            let ro = self.steer_readout.as_mut().ok_or("missing Direct steering readout")?;
                            ro.step_lane(
                                self.s,
                                hr,
                                crate::engine::insight::direct::lanes::StepPlanes::Own { width: t, odd },
                                0,
                                committed,
                                applied,
                            )?;
                        }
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
                    let drafted = (w - 1).min(most);
                    self.live
                        .step(committed as u64, drafted as u64, committed as u64 - 1);
                    if w > 1 {
                        let a = committed - 1;
                        report.drafted += drafted as u64;
                        report.draft_accepted += a as u64;
                        for x in &mut tested[..drafted] {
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
                    owner.next(None, odd, anchor, shortlist)
                } else if plain {
                    Ok(vec![anchor])
                } else {
                    // Teacher-forced prefill and host sampling can override the
                    // graph's greedy accept, and so can the number of drafts the request
                    // takes. Replace the complete handoff before running the drafter.
                    // Replay uses step parity, not position.
                    if needs_logits || device_sample || p.draft_tokens.cuts(t as usize - 1) {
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

/// The step taps of a load, with the staged NIC images (`profile`) or without them.
pub(super) fn taps_of(cfg: &crate::engine::EngineConfig, model: &super::ModelSpec, profile: bool) -> Result<Option<DirectPlan>> {
    Ok(nic::plan(model, cfg.max_ctx, [cfg.lanes, batch::rows_of(cfg)], cfg.probes_file.as_deref(), profile)?)
}

/// Whether the steps of a load's one lane keep rows for the observatory. (Several lanes keep them in
/// buffers of their own.)
fn observed(cfg: &crate::engine::EngineConfig) -> bool {
    cfg.lanes <= 1 && crate::nic::options::get().observatory
}

/// The layer whose steps write the radar's row in the load itself. Several lanes have rows of their own
/// ([`batch::Tapped`]).
fn watched(cfg: &crate::engine::EngineConfig, model: &super::ModelSpec) -> Option<u64> {
    if cfg.lanes <= 1 { nic::watched(model) } else { None }
}

/// The one of `plans` that fits beside the load `one`, and the programs that load has then.
pub(super) fn lanes_beside(model: &super::ModelSpec, one: &Layout, images: bool, tower: Option<&Tower>, taps: Option<&DirectPlan>, plans: Vec<batch::Plan>) -> Result<(Choice, batch::Plan)> {
    lane_choice(command_profile(model, one, false, images, tower, None, [taps.map_or(0, DirectPlan::command_pages) as u64, 0])?, one.paged_groups(), plans)
}

/// The memory of the lanes `cfg` asks for beside the load `one`, which read images with `vs` or text
/// alone, with the readers of `taps`.
pub(super) fn lanes_plan(
    cfg: &crate::engine::EngineConfig,
    model: &super::ModelSpec,
    one: &Layout,
    gs: &[(u32, crate::graph::GraphBuilder)],
    vs: Option<&crate::vision::VisionSpec>,
    taps: Option<&DirectPlan>,
) -> Result<Planned> {
    let cfg = &crate::engine::EngineConfig { vision_max_patches: if vs.is_some() { cfg.vision_max_patches } else { 0 }, ..cfg.clone() };
    let tower = vision_tower(cfg, vs)?;
    let (choice, lanes) = lanes_beside(model, one, vs.is_some(), tower.as_ref(), taps, batch::Plan::of(cfg, model, one, gs, batch::Tapped::of(taps))?)?;
    plan(one, taps.map_or(0, DirectPlan::hbm_bytes), tower.as_ref(), None, Some(&lanes), choice.plan, lanes.wide > 0)
}

/// Whether the common command memory leaves whole steps of a settled load of one lane out: what
/// they are counted for (`step::whole::every_step`) is more than its largest set leaves them.
// TODO(proof #1217): only the number of steps a load has depends on this count, never
// whether it fits or what a step computes.
pub(super) fn short_of_commands(cfg: &crate::engine::EngineConfig, model: &super::ModelSpec, source: &super::engine::Proposals, profile: bool) -> Result<bool> {
    let cfg = &crate::engine::EngineConfig { more_commands: None, ..cfg.clone() };
    let steer_layer = crate::engine::direct_steer::resolve_patch(cfg.steer_file.as_ref(), model)?.map(|p| p.layer);
    let (gs, layout) = source.layout_observed_steered(model, cfg.max_ctx, keeps(cfg), tall(cfg), observed(cfg), watched(cfg, model), steer_layer)?;
    if !step::whole::applies(&layout) {
        return Ok(false);
    }
    let vs = (cfg.vision_max_patches > 0).then(|| crate::vision::VisionSpec::from_model_dir(&cfg.model_dir)).transpose()?;
    let tower = vision_tower(cfg, vs.as_ref())?;
    let obs_pages = taps_of(cfg, model, profile)?.as_ref().map_or(0, DirectPlan::command_pages) as u64;
    let park = park_plan(cfg, model, source, profile)?;
    let p = command_profile(model, &layout, keeps(cfg), vs.is_some(), tower.as_ref(), park.as_ref(), [obs_pages, 0])?;
    let rows = step_rows(source);
    let graphs: Vec<_> = gs.iter().filter(|g| rows.contains(&g.0)).map(|(t, g)| (*t, g)).collect();
    let [want, wanted] = [step::whole::every_step(&graphs, &layout)?, step::whole::wanted(&layout, &rows)?];
    let left = command_sets(p, &layout)?.last().ok_or("no Direct command plans")?.left_for_steps(p, layout.paged_groups(), wanted);
    crate::engine::direct_prefix::note(format!("[gaudium] Direct {}: the whole steps of {} positions would take about {want} command pages, and the common memory leaves them {left}", source.name(), cfg.max_ctx));
    Ok(want > left)
}

pub(super) fn plans(
    cfg: &crate::engine::EngineConfig,
    model: &super::ModelSpec,
    source: &super::engine::Proposals,
    profile: bool,
    images: Option<bool>,
) -> Result<Vec<Planned>> {
    // A seed reserves the same command plans as DSpine: an upper bound of
    // its smaller program set, allocated and reported in full.
    let steer_layer = crate::engine::direct_steer::resolve_patch(cfg.steer_file.as_ref(), model)?
        .map(|p| p.layer);
    let (gs, layout) = source.layout_observed_steered(model, cfg.max_ctx, keeps(cfg), tall(cfg), observed(cfg), watched(cfg, model), steer_layer)?;
    let taps = taps_of(cfg, model, profile)?;
    let extra = taps.as_ref().map_or(0, |p| p.hbm_bytes());
    let obs_pages = taps.as_ref().map_or(0, DirectPlan::command_pages) as u64;
    // Before alias selection reserve the maximum across both modes.
    // At worker binding admit only the configured embedding layout.
    let vs = (cfg.vision_max_patches > 0 && images != Some(false))
        .then(|| crate::vision::VisionSpec::from_model_dir(&cfg.model_dir))
        .transpose()?;
    if cfg.lanes > 1 && !model.is_embedding {
        return Ok(vec![lanes_plan(cfg, model, &layout, &gs, vs.as_ref(), taps.as_ref())?]);
    }
    let tower = vision_tower(cfg, vs.as_ref())?;
    let base = |park: Option<&ParkPlan>| -> Result<Vec<Planned>> {
        let mut choices = Vec::new();
        for visual in [false, true] {
            if images.is_some_and(|value| value != visual) {
                continue;
            }
            let p = command_profile(model, &layout, keeps(cfg), visual, tower.as_ref(), park, [obs_pages, more(cfg)])?;
            choices.extend(command_sets(p, &layout)?.into_iter().map(|c| (visual, c)));
        }
        choices
            .into_iter()
            .map(|(visual, choice)| plan(&layout, extra, tower.as_ref().filter(|_| visual), park, None, choice.plan, more(cfg) > 0))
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
    let (_, layout) = source.layout_observed_steered(model, cfg.max_ctx, keeps(cfg), tall(cfg), observed(cfg), watched(cfg, model), steer_layer)?;
    if cfg.park_told.is_some() {
        return super::reuse::park_for(cfg, &layout, 0, None);
    }
    use crate::engine::direct_hbm::{card_dram_for, placement_of};
    let plans = plans(&crate::engine::EngineConfig { park: None, ..cfg.clone() }, model, source, profile, None)?;
    let rest = plans.iter().map(|p| p.report.total_bytes()).max().ok_or("missing Direct plans")?;
    let required = plans.iter().map(|p| p.required_free).max().ok_or("missing Direct plans")?;
    let physical_room = card_dram_for(placement_of(cfg))?.map(|card| card.saturating_sub(required));
    let cap_room = cfg.hbm_limit_bytes.map(|cap| cap.saturating_sub(rest));
    let usable = physical_room.into_iter().chain(cap_room).min().map(|room| rest + room);
    super::reuse::park_for(cfg, &layout, rest, usable)
}

/// Reports prefill progress to the parent (when running as a remote worker) and then syncs any
/// live steering dose update delivered in the `PREFILL` ACK immediately before launching the next
/// prompt tile or decode step. Returns `Ok(true)` if the request was cancelled.
// TODO(proof #1217): a `GO_DOSE` carried by the `PREFILL` ACK is applied before the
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

    #[test]
    fn drafted_request_reuses_a_prefix_kept_at_k_zero() -> Result<()> {
        use super::super::{engine::Proposals, reuse::{kept_rows, slots, Book, Marks}, Drafter};
        use crate::engine::qwen3::prefix_cache::PrefixCache;
        use crate::engine::rope::Positions;

        let context = 12_288;
        let prompt: Vec<u32> = (0..8192).collect();
        let marks = Marks::new(Positions::Native, None, &[]);
        for (model, d) in [tests::model_8b(), tests::model(false)] {
            let mut block = Drafter::DSpine(d);
            block.plan(context)?;
            assert!(block.ring() >= prompt.len() as u64);
            let source = Proposals::Drafter { draft: "draft".into(), block };
            let (_, layout) = source.layout_observed(&model, context, true, true, false, None)?;
            let tiling = Tiling { rows: layout.prompt_rows, early: true, tall: tall_pairs(&layout), recurs: layout.geom.recurs(), pairs: layout.pairs() };
            let mut book = Book::new(layout.long(), layout.tall(), layout.geom.recurs());
            let mut table = PrefixCache::new(kept_rows(layout.tall()) as u64, slots(layout.long()), 1, true, 0);
            for (drafts, keep, expected) in [
                (false, false, 0),
                (true, false, 0),
                (false, true, 0),
                (false, true, 7168),
                (true, true, 7168),
                (true, true, 7168),
            ] {
                let prefill_draft = prefill_needs_drafter(&layout, drafts, keep);
                let start = book.begin(&mut table, &prompt, keep, prefill_draft, layout.seed, &marks)?;
                assert_eq!(start.rows, expected, "drafts: {drafts}, cache: {keep}");
                let (mut pos, mut odd) = (start.rows, start.odd);
                while pos < prompt.len() {
                    let tile = plan_read_tile(&layout, tiling, pos, prompt.len(), odd, Stride::Free, |_| false);
                    if book.part_done(&mut table, tile.end, !tile.odd, tile.whole).is_some() {
                        book.captured(&mut table, tile.end);
                    }
                    (pos, odd) = (tile.end, tile.odd);
                }
                book.end_saved(&prompt, !odd);
                book.close(&mut table, true);
            }
            assert!(!prefill_needs_drafter(&layout, false, false));
        }
        Ok(())
    }

    #[test]
    fn a_target_only_load_does_not_prefill_drafter_context() -> Result<()> {
        use super::super::engine::Proposals;

        for (model, _) in [tests::model_8b(), tests::model(false)] {
            for source in [Proposals::Plain, Proposals::Seed { width: 7 }] {
                for context in [4096, 12_288] {
                    let (_, layout) = source.layout_observed(&model, context, true, true, false, None)?;
                    assert!(source.target_only() && layout.seed);
                    for drafts in [false, true] {
                        for keeps_prompt in [false, true] {
                            assert!(!prefill_needs_drafter(&layout, drafts, keeps_prompt));
                        }
                    }
                }
            }
        }
        Ok(())
    }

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
        assert!(named.contains("a_out") && named.contains("next_ids") && !named.contains(TILE_ROWS));
        for (s, d) in [tests::model(false), tests::model(true), tests::model_8b()] {
            let gs = graphs(&s, &d);
            let l = Layout::plan(&gs, true)?;
            for name in [VALID_ROWS, REPLAYED, TILE_ROWS, LATE_ROWS] {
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

    #[test]
    fn whole_boundary_checks_bank_alignment_padding_width_and_pairing_capability() -> Result<()> {
        use super::super::engine::Proposals;
        use crate::model_spec::ModelSpec;
        use crate::decisions::KvDtype;

        let plain = |spec: &ModelSpec, ctx: u64, tall: bool| -> Result<Layout> {
            Ok(Proposals::Plain.layout_observed(spec, ctx, true, tall, false, None)?.1)
        };

        // Routed MoE at compact 4,096: pairing stays disabled (shared expert scratch), serial T256
        // at bank-0 512-row boundaries is whole; wrong bank, padded, narrow, unaligned, or
        // out-of-context boundaries are refused.
        for fp8 in [false, true] {
            let l = plain(&tests::model_35b(fp8), u64::from(MAX), false)?;
            assert!(!l.long() && !l.tall() && !l.pairs(), "routed MoE must keep pairing disabled");
            assert!(l.whole_boundary(512, 512, 256, true, false, false));
            assert!(l.whole_boundary(2048, 2048, 256, true, false, false));
            assert!(l.whole_boundary(4096, 4096, 256, true, false, false));
            // Wrong bank.
            assert!(!l.whole_boundary(512, 512, 256, false, false, false));
            // Padded tiles (at or off boundary).
            assert!(!l.whole_boundary(512, 528, 64, true, false, false));
            assert!(!l.whole_boundary(512, 576, 256, true, false, false));
            assert!(!l.whole_boundary(400, 512, 256, true, true, false));
            // Unaligned or zero boundaries.
            assert!(!l.whole_boundary(0, 0, 256, true, false, false));
            assert!(!l.whole_boundary(256, 256, 256, true, false, false));
            assert!(!l.whole_boundary(1280, 1280, 256, true, false, false));
            // Narrow or unsupported tile widths.
            assert!(!l.whole_boundary(512, 512, 128, true, false, false));
            assert!(!l.whole_boundary(512, 512, 64, true, false, false));
            assert!(!l.whole_boundary(512, 512, 512, true, false, false));
            // Past served context.
            assert!(!l.whole_boundary(4608, 4608, 256, true, false, false));
        }

        // Dense BF16 at compact 4,096: pairing is enabled, so paired launches or image-blocked
        // serial T256 are accepted at bank-0 512 boundaries, while unblocked serial T256, padded
        // pairs, and wrong bank are refused.
        let dense_4k = plain(&tests::model(false).0, u64::from(MAX), false)?;
        assert!(!dense_4k.long() && !dense_4k.tall() && dense_4k.pairs());
        assert!(dense_4k.whole_boundary(512, 512, 256, true, true, false));
        assert!(dense_4k.whole_boundary(512, 512, 256, true, false, true));
        assert!(!dense_4k.whole_boundary(512, 512, 256, true, false, false));
        assert!(!dense_4k.whole_boundary(512, 512, 256, false, true, false));
        assert!(!dense_4k.whole_boundary(400, 512, 256, true, true, false));

        // Paged 8,192 non-tall (512 boundary) vs tall (1,024 boundary), including FP8 KV.
        let moe_8k_256 = plain(&tests::model_35b(false), 8192, false)?;
        assert!(moe_8k_256.long() && !moe_8k_256.tall() && !moe_8k_256.pairs());
        assert!(moe_8k_256.whole_boundary(512, 512, 256, true, false, false));
        assert!(!moe_8k_256.whole_boundary(512, 512, 256, false, false, false));
        assert!(!moe_8k_256.whole_boundary(512, 512, 512, true, false, false));

        let dense_8k_kv8 = plain(&ModelSpec { kv_dtype: KvDtype::KvFp8, ..tests::model(true).0 }, 8192, true)?;
        let moe_8k_tall = plain(&tests::model_35b(false), 8192, true)?;
        let dense_long_tall = plain(&tests::model(false).0, super::super::LONG, true)?;
        for l in [&moe_8k_tall, &dense_long_tall, &dense_8k_kv8] {
            assert!(l.long() && l.tall());
            // 1,024 boundaries accept full 512-row or halved 256-row tiles in bank 0.
            assert!(l.whole_boundary(1024, 1024, 512, true, false, false));
            assert!(l.whole_boundary(1024, 1024, 512, true, true, false));
            assert!(l.whole_boundary(1024, 1024, 256, true, false, false));
            // 512 is NOT a kept boundary of a tall layout, even in bank 0.
            assert!(!l.whole_boundary(512, 512, 256, true, false, false));
            assert!(!l.whole_boundary(512, 512, 256, true, true, false));
            assert!(!l.whole_boundary(512, 512, 512, true, false, false));
            // Wrong bank and padded are refused.
            assert!(!l.whole_boundary(1024, 1024, 512, false, false, false));
            assert!(!l.whole_boundary(1024, 1088, 256, true, false, false));
            assert!(!l.whole_boundary(1024, 1024, 128, true, false, false));
        }
        assert!(!dense_8k_kv8.pairs());
        Ok(())
    }

    #[test]
    fn compact_serial_paired_and_paged_lanes_capture_and_reuse_exact_prefixes() -> Result<()> {
        use super::super::engine::Proposals;
        use crate::engine::lane_reuse::{Kept, LaneReuse};
        use crate::engine::qwen3::prefix_cache::{pixel_digest, ImageId, Reuse};
        use crate::model_spec::ModelSpec;
        use crate::decisions::KvDtype;

        fn tokens(len: usize, salt: i32) -> Vec<i32> {
            (0..len as i32).map(|i| i * 13 + salt + 1).collect()
        }

        fn image_mark(start: u64, len: u64, rows: u64, cols: u64, seed: u16) -> ImageId {
            let px: Vec<u16> = (0..64u16).map(|i| i.wrapping_mul(17).wrapping_add(seed)).collect();
            ImageId { start, len, rows, cols, pixels: pixel_digest(&px, (rows as usize, cols as usize)) }
        }

        #[allow(clippy::too_many_arguments)]
        fn run_lane(
            layout: &Layout,
            tiling: Tiling,
            reuse: &mut LaneReuse,
            lane: usize,
            prompt: &[i32],
            marks: &[ImageId],
            kind: Reuse,
            stride: Stride,
        ) -> (usize, Vec<usize>, Vec<PlannedTile>) {
            let start = reuse.begin(lane, prompt, marks, kind).unwrap();
            let mut pos = start.rows;
            let mut odd = false;
            let mut captures = Vec::new();
            let mut steps = Vec::new();
            let boundary = super::super::reuse::kept_rows(layout.tall());
            let has_image = |at: usize| {
                let end = at.saturating_add(2 * ROWS) as u64;
                marks.iter().any(|im| im.len > 0 && im.start < end && (at as u64) < im.start + im.len)
            };
            while pos < prompt.len() {
                let plan = plan_read_tile(layout, tiling, pos, prompt.len(), odd, stride, has_image);
                assert!(plan.end > pos && plan.end <= prompt.len());
                if plan.whole {
                    assert!(!plan.odd, "whole capture must leave state in bank 0");
                    assert_eq!(plan.end, plan.filled, "whole capture must be unpadded");
                    assert!(plan.end.is_multiple_of(boundary), "whole capture must align to {boundary}");
                }
                if reuse.read(lane, pos, plan.end, plan.whole).is_some() {
                    assert!(plan.whole && !plan.odd && plan.end == plan.filled);
                    captures.push(plan.end);
                }
                pos = plan.end;
                odd = plan.odd;
                steps.push(plan);
            }
            assert_eq!(reuse.end(lane, prompt.len(), false, false), None);
            (start.rows, captures, steps)
        }

        let make_tiling = |l: &Layout, early: bool, tall_paired: bool| Tiling {
            rows: l.prompt_rows,
            early,
            tall: tall_paired,
            recurs: l.geom.recurs(),
            pairs: l.pairs(),
        };

        // 1. Exact #841 workload: routed MoE BF16, compact 2 lanes x 4,096, 3 kept slots/lane.
        let moe_4k = Proposals::Plain.layout_observed(&tests::model_35b(false), u64::from(MAX), false, false, false, None)?.1;
        assert!(!moe_4k.long() && !moe_4k.tall() && !moe_4k.pairs());
        let moe_tiling = make_tiling(&moe_4k, true, false);
        let mut reuse = LaneReuse::new(2, Kept::of(super::super::reuse::kept_rows(moe_4k.tall()) as u64, 3, 1 << 20, u64::from(MAX))).unwrap();

        let chat = tokens(2093, 0);
        // Fresh-lane bypass (`cache_prompt=false`): 0 reused and 0 disposable captures.
        let (reused_fresh_bypass, caps_fresh_bypass, _) =
            run_lane(&moe_4k, moe_tiling, &mut reuse, 0, &chat, &[], Reuse::Not, Stride::Free);
        assert_eq!((reused_fresh_bypass, caps_fresh_bypass.len()), (0, 0));

        let (reused, caps, steps) = run_lane(&moe_4k, moe_tiling, &mut reuse, 0, &chat, &[], Reuse::Keep, Stride::Free);
        assert_eq!(reused, 0);
        assert!(steps.iter().all(|s| !matches!(s.next, NextTile::Pair(_))), "routed MoE must never run paired T256");
        assert!(caps.contains(&2048) && caps.len() == 3, "expected 3 kept slots including 2048, got {caps:?}");
        // Warm identical chat on same lane and across lanes: exact 2,048-token hit, 1 tail tile.
        let (reused, _, tail) = run_lane(&moe_4k, moe_tiling, &mut reuse, 0, &chat, &[], Reuse::Keep, Stride::Free);
        assert_eq!(reused, 2048);
        assert_eq!(tail.len(), 1);
        assert_eq!((tail[0].next, tail[0].end, tail[0].filled, tail[0].whole), (NextTile::One(64, 45), 2093, 2112, false));
        let (reused_other, _, _) = run_lane(&moe_4k, moe_tiling, &mut reuse, 1, &chat, &[], Reuse::Keep, Stride::Free);
        assert_eq!(reused_other, 2048);
        // Warm-lane bypass (`cache_prompt=false`): cold read, 0 reused, 0 captures, existing slots kept.
        let (reused_bypass, caps_bypass, _) = run_lane(&moe_4k, moe_tiling, &mut reuse, 0, &chat, &[], Reuse::Not, Stride::Free);
        assert_eq!((reused_bypass, caps_bypass.len()), (0, 0));

        // Completion prompt (1,280 tokens): captures 512 and 1,024; warm repeat reuses 1,024.
        let comp = tokens(1280, 100);
        let (reused, caps, _) = run_lane(&moe_4k, moe_tiling, &mut reuse, 0, &comp, &[], Reuse::Keep, Stride::Free);
        assert_eq!((reused, caps), (0, vec![512, 1024]));
        let (reused, _, tail) = run_lane(&moe_4k, moe_tiling, &mut reuse, 0, &comp, &[], Reuse::Keep, Stride::Free);
        assert_eq!(reused, 1024);
        assert_eq!(tail.len(), 1);
        assert_eq!((tail[0].next, tail[0].end, tail[0].odd, tail[0].whole), (NextTile::One(256, 256), 1280, true, false));

        // Exact boundary multiples: last row is always read again.
        for (len, expect_reuse) in [(512usize, 0usize), (1024, 512), (4096, 3584)] {
            let mut r = LaneReuse::new(2, Kept::of(512, 3, 1 << 20, 4096)).unwrap();
            let p = tokens(len, len as i32);
            let (cold, _, _) = run_lane(&moe_4k, moe_tiling, &mut r, 0, &p, &[], Reuse::Keep, Stride::Free);
            let (warm, _, _) = run_lane(&moe_4k, moe_tiling, &mut r, 0, &p, &[], Reuse::Keep, Stride::Free);
            assert_eq!((cold, warm), (0, expect_reuse), "exact multiple len={len}");
        }

        // Routed MoE with image marks at 600..700: identical image hits 1,024; pixel or grid change
        // stops reuse before the image at 512.
        let mut r = LaneReuse::new(2, Kept::of(512, 3, 1 << 20, 4096)).unwrap();
        let img_prompt = tokens(1280, 77);
        let img_late_a = [image_mark(600, 100, 10, 10, 1)];
        let img_late_px = [image_mark(600, 100, 10, 10, 2)];
        let img_late_grid = [ImageId { rows: 5, cols: 20, ..img_late_a[0] }];
        let (_, caps, _) = run_lane(&moe_4k, moe_tiling, &mut r, 0, &img_prompt, &img_late_a, Reuse::Keep, Stride::Free);
        assert_eq!(caps, vec![512, 1024]);
        assert_eq!(run_lane(&moe_4k, moe_tiling, &mut r, 0, &img_prompt, &img_late_a, Reuse::Keep, Stride::Free).0, 1024);
        assert_eq!(run_lane(&moe_4k, moe_tiling, &mut r, 0, &img_prompt, &img_late_px, Reuse::Keep, Stride::Free).0, 512);
        assert_eq!(run_lane(&moe_4k, moe_tiling, &mut r, 0, &img_prompt, &img_late_grid, Reuse::Keep, Stride::Free).0, 512);

        // 2. Dense paired compact 4,096: text pairs, image-blocked block falls back to serial and still captures,
        // and real image marks refuse reuse past pixel or grid changes.
        let dense_4k = Proposals::Plain.layout_observed(&tests::model(false).0, u64::from(MAX), false, false, false, None)?.1;
        assert!(!dense_4k.long() && dense_4k.pairs());
        let dense_tiling = make_tiling(&dense_4k, true, false);
        let mut r = LaneReuse::new(2, Kept::of(512, 3, 1 << 20, 4096)).unwrap();
        let (cold, caps, steps) = run_lane(&dense_4k, dense_tiling, &mut r, 0, &chat, &[], Reuse::Keep, Stride::Free);
        assert_eq!(cold, 0);
        assert!(steps.iter().any(|s| matches!(s.next, NextTile::Pair(512))));
        assert!(caps.contains(&2048));
        let (warm, _, _) = run_lane(&dense_4k, dense_tiling, &mut r, 0, &chat, &[], Reuse::Keep, Stride::Free);
        assert_eq!(warm, 2048);

        // Image at rows 100..200 disables pairing for 0..512 only; 512 is still captured, 512..1024 pairs.
        // Changing pixels or grid at 100..200 must drop reuse to 0 (cannot reuse 512 or 1,024).
        let img_a = [image_mark(100, 100, 10, 10, 1)];
        let img_px = [image_mark(100, 100, 10, 10, 2)];
        let img_grid = [ImageId { rows: 5, cols: 20, ..img_a[0] }];
        let mut r = LaneReuse::new(2, Kept::of(512, 3, 1 << 20, 4096)).unwrap();
        let (_, caps, steps) = run_lane(&dense_4k, dense_tiling, &mut r, 0, &img_prompt, &img_a, Reuse::Keep, Stride::Free);
        assert_eq!(caps, vec![512, 1024]);
        assert_eq!(steps[0].next, NextTile::One(256, 256));
        assert_eq!(steps[1].next, NextTile::One(256, 256));
        assert_eq!(steps[2].next, NextTile::Pair(512));
        assert_eq!(run_lane(&dense_4k, dense_tiling, &mut r, 0, &img_prompt, &img_a, Reuse::Keep, Stride::Free).0, 1024);
        assert_eq!(run_lane(&dense_4k, dense_tiling, &mut r, 0, &img_prompt, &img_px, Reuse::Keep, Stride::Free).0, 0);
        assert_eq!(run_lane(&dense_4k, dense_tiling, &mut r, 0, &img_prompt, &img_grid, Reuse::Keep, Stride::Free).0, 0);

        // Image at rows 600..700: 0..512 pairs, 512..1024 falls back to serial; pixel/grid change reuses 512 only.
        let mut r = LaneReuse::new(2, Kept::of(512, 3, 1 << 20, 4096)).unwrap();
        let (_, caps, steps) = run_lane(&dense_4k, dense_tiling, &mut r, 0, &img_prompt, &img_late_a, Reuse::Keep, Stride::Free);
        assert_eq!(caps, vec![512, 1024]);
        assert_eq!(steps[0].next, NextTile::Pair(512));
        assert_eq!(steps[1].next, NextTile::One(256, 256));
        assert_eq!(steps[2].next, NextTile::One(256, 256));
        assert_eq!(run_lane(&dense_4k, dense_tiling, &mut r, 0, &img_prompt, &img_late_a, Reuse::Keep, Stride::Free).0, 1024);
        assert_eq!(run_lane(&dense_4k, dense_tiling, &mut r, 0, &img_prompt, &img_late_px, Reuse::Keep, Stride::Free).0, 512);
        assert_eq!(run_lane(&dense_4k, dense_tiling, &mut r, 0, &img_prompt, &img_late_grid, Reuse::Keep, Stride::Free).0, 512);

        // 3. Paged 8,192 and LONG plans: non-tall (512) and tall (1,024), serial/paired/halved strides.
        let moe_8k_256 = Proposals::Plain.layout_observed(&tests::model_35b(false), 8192, false, false, false, None)?.1;
        let moe_8k_512 = Proposals::Plain.layout_observed(&tests::model_35b(false), 8192, false, true, false, None)?.1;
        let dense_8k_bf16 = Proposals::Plain.layout_observed(&tests::model(false).0, 8192, false, true, false, None)?.1;
        let dense_8k_fp8 = Proposals::Plain.layout_observed(&tests::model(true).0, 8192, false, true, false, None)?.1;
        let dense_8k_kv8 = Proposals::Plain.layout_observed(&ModelSpec { kv_dtype: KvDtype::KvFp8, ..tests::model(true).0 }, 8192, false, true, false, None)?.1;
        for (tag, l, early, tall_paired) in [
            ("moe-8k-256", &moe_8k_256, true, false),
            ("moe-8k-512-early", &moe_8k_512, true, false),
            ("moe-8k-512-late", &moe_8k_512, false, false),
            ("dense-8k-bf16", &dense_8k_bf16, true, false),
            ("dense-8k-bf16-late", &dense_8k_bf16, false, false),
            ("dense-8k-fp8-tallpair", &dense_8k_fp8, true, true),
            ("dense-8k-kv8", &dense_8k_kv8, true, true),
        ] {
            let boundary = super::super::reuse::kept_rows(l.tall());
            let tiling = make_tiling(l, early, tall_paired);
            for stride in [Stride::Free, Stride::Tile, Stride::Half] {
                let mut r = LaneReuse::new(2, Kept::of(boundary as u64, 3, 1 << 20, 8192)).unwrap();
                let (cold, caps, _) = run_lane(l, tiling, &mut r, 0, &chat, &[], Reuse::Keep, stride);
                assert_eq!(cold, 0, "{tag} {stride:?}");
                assert!(caps.iter().all(|c| c.is_multiple_of(boundary)), "{tag} {stride:?}: {caps:?}");
                assert!(caps.contains(&2048), "{tag} {stride:?}: expected 2048 in {caps:?}");
                let (warm, _, _) = run_lane(l, tiling, &mut r, 0, &chat, &[], Reuse::Keep, stride);
                assert_eq!(warm, 2048, "{tag} {stride:?}");
            }
        }
        Ok(())
    }

    /// Drives the production [`crate::engine::direct_lanes::LaneLoop`] with a compact serial routed-MoE
    /// layout to exercise:
    /// 1. Fresh-lane and warm-lane `cache_prompt=false` bypass producing zero `keep()` copies on both
    ///    completion and cancellation (without extra post-cancel tiles), while keeping `Reuse::Ahead`.
    /// 2. Production cancellation advancing from 256 to 512 before stopping and capturing 512.
    /// 3. Unplanned stop capture at 1,024 succeeding when staging owns the cancelled lane and being
    ///    refused when another lane evicted staging before the cancel.
    #[test]
    fn lane_loop_serial_cancel_staging_ownership_and_fresh_bypass() -> Result<()> {
        use super::super::engine::Proposals;
        use crate::engine::{
            direct_batch_pick::HostRows,
            direct_batch_worker::BatchLaneAdmit,
            direct_lanes::{LaneEngine, LaneLoop, LaneProgress},
            direct_owner::LaneViews,
            lane_reuse::Kept,
            GenParams,
        };
        use crate::live_report::LiveReporter;

        struct SerialMock {
            views: LaneViews,
            live: LiveReporter,
            layout: Layout,
            tiling: Tiling,
            lanes: usize,
            odd: Vec<bool>,
            whole: Vec<bool>,
            staged: Option<(usize, usize)>,
            /// Rows actually saved into each lane's own KV caches (by staging eviction,
            /// `prompt_stopped`, or `prompt_done`). Every `resume` asserts `rows <= saved_rows[from]`.
            saved_rows: Vec<usize>,
            tiles_run: usize,
            keep_calls: Vec<usize>,
            resumes: Vec<(usize, usize, usize)>,
        }

        impl SerialMock {
            fn new(layout: Layout, lanes: usize) -> Self {
                let tiling = Tiling {
                    rows: layout.prompt_rows,
                    early: true,
                    tall: false,
                    recurs: layout.geom.recurs(),
                    pairs: layout.pairs(),
                };
                Self {
                    views: LaneViews::new(lanes as u32),
                    live: LiveReporter::disabled(),
                    layout,
                    tiling,
                    lanes,
                    odd: vec![false; lanes],
                    whole: vec![false; lanes],
                    staged: None,
                    saved_rows: vec![0; lanes],
                    tiles_run: 0,
                    keep_calls: Vec::new(),
                    resumes: Vec::new(),
                }
            }

            /// Models `LaneStage::stage` / `LaneStage::resume`: if staging holds another lane's
            /// rows, evict and save them into that lane's own KV caches first.
            fn stage_for(&mut self, lane: usize, rows: usize) {
                if let Some((held, saved)) = self.staged {
                    if held != lane {
                        self.saved_rows[held] = saved;
                    }
                }
                self.staged = Some((lane, rows));
            }
        }

        impl LaneEngine for SerialMock {
            fn lanes(&self) -> usize { self.lanes }
            fn max_ctx(&self) -> usize { self.layout.context() as usize }
            fn eos_ids(&self) -> &[u32] { &[] }
            fn method(&self) -> &'static str { "mock-serial" }
            fn vocab(&self) -> [usize; 2] { [self.layout.vocab() as usize; 2] }
            fn tile_rows(&self) -> Option<usize> { Some(self.layout.prompt_rows as usize) }
            fn tiled_rows(&self, len: usize) -> usize { len }

            fn lane_starts(&mut self, lane: usize, _request: &mut crate::engine::direct_batch_pick::Lane<u32>) -> Result<()> {
                self.odd[lane] = false;
                self.whole[lane] = false;
                Ok(())
            }

            fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, _keep: Option<usize>) -> Result<usize> {
                self.stage_for(lane, base);
                let plan = plan_read_tile(&self.layout, self.tiling, base, prompt.len(), self.odd[lane], stride, |_| false);
                assert!(!matches!(plan.next, NextTile::Pair(_)));
                self.odd[lane] = plan.odd;
                self.whole[lane] = plan.whole;
                self.staged = Some((lane, plan.end));
                self.tiles_run += 1;
                Ok(plan.end)
            }

            fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()> {
                assert_eq!(self.staged, Some((lane, rows)));
                self.saved_rows[lane] = rows;
                self.staged = None;
                Ok(())
            }

            fn prompt_dropped(&mut self, lane: usize) {
                if self.staged.is_some_and(|(l, _)| l == lane) {
                    self.staged = None;
                }
            }

            fn kept(&self) -> Option<Kept> {
                Some(Kept::of(super::super::reuse::kept_rows(self.layout.tall()) as u64, 3, 1 << 20, self.layout.context()))
            }

            fn resume(&mut self, lane: usize, from: usize, rows: usize, _slot: usize) -> Result<()> {
                assert!(
                    rows <= self.saved_rows[from],
                    "resume asserted uncopied rows valid: rows={rows} > saved_rows[{from}]={}",
                    self.saved_rows[from]
                );
                self.odd[lane] = false;
                self.whole[lane] = false;
                self.stage_for(lane, rows);
                self.resumes.push((lane, from, rows));
                Ok(())
            }

            fn state_is_whole(&self, lane: usize) -> bool { self.whole[lane] }

            fn keep(&mut self, slot: usize) -> Result<()> {
                self.keep_calls.push(slot);
                Ok(())
            }

            fn prompt_stopped(&mut self, lane: usize) -> Result<bool> {
                let owned = self.staged.is_some_and(|(l, _)| l == lane);
                if let Some((_, rows)) = self.staged.filter(|&(l, _)| l == lane) {
                    self.saved_rows[lane] = rows;
                    self.staged = None;
                }
                Ok(owned)
            }

            fn step_parked(&mut self, _tok_ids: &[u32], _cursors: &[i32], _parked: &[u32], _need_logits: bool) -> Result<()> {
                Ok(())
            }

            fn argmax_batch(&mut self) -> Result<Vec<u32>> { Ok(vec![1; self.lanes]) }
            fn logit_rows(&mut self) -> Result<Vec<u8>> { Ok(Vec::new()) }
            fn progress(&mut self) -> LaneProgress<'_> { (&mut self.views, &self.live) }
            fn lane_retired(&mut self, _lane: usize) {}
            fn lanes_cleared(&mut self) {}
        }

        let make_env = || -> Result<(SerialMock, LaneLoop)> {
            let layout = Proposals::Plain.layout_observed(&tests::model_35b(false), u64::from(MAX), false, false, false, None)?.1;
            let eng = SerialMock::new(layout, 2);
            let lanes = LaneLoop::new(&eng);
            Ok((eng, lanes))
        };
        let admit = |lane: usize, prompt: &[i32], cache_prompt: bool, read_ahead: bool| BatchLaneAdmit {
            lane,
            prompt: prompt.to_vec(),
            params: GenParams { max_new: 1, cache_prompt, read_ahead, ..Default::default() },
        };
        let run_to_done = |lanes: &mut LaneLoop, eng: &mut SerialMock, req: BatchLaneAdmit| -> u64 {
            let lane = req.lane;
            let mut r = lanes.step(eng, vec![req], &[], HostRows::default()).unwrap();
            for _ in 0..64 {
                if let Some((_, rep)) = r.dones.into_iter().find(|(l, _)| *l == lane) {
                    return rep.reused_tokens;
                }
                r = lanes.step(eng, vec![], &[], HostRows::default()).unwrap();
            }
            panic!("lane {lane} did not finish within 64 steps");
        };

        let chat: Vec<i32> = (0..2093).map(|i| i * 13 + 1).collect();
        let comp: Vec<i32> = (0..1280).map(|i| i * 13 + 101).collect();

        // 1. Fresh-table bypass (`cache_prompt=false`): 0 captures on completion and on cancel.
        let (mut eng, mut lanes) = make_env()?;
        assert_eq!(run_to_done(&mut lanes, &mut eng, admit(0, &chat, false, false)), 0);
        assert!(eng.keep_calls.is_empty(), "fresh bypass completion must make 0 keep copies");

        assert_eq!(run_to_done(&mut lanes, &mut eng, admit(1, &comp, false, false)), 0);
        assert!(eng.keep_calls.is_empty(), "fresh bypass completion (1,280) must make 0 keep copies");

        // Fresh-table bypass cancelled at 256 (unaligned) and at 512 (aligned bank 0 with staging):
        // zero extra post-cancel tiles and zero keep copies.
        let before_tiles = eng.tiles_run;
        let r = lanes.step(&mut eng, vec![admit(0, &chat, false, false)], &[], HostRows::default())?;
        assert_eq!(r.read, Some((0, [256, 0])));
        assert_eq!(eng.tiles_run, before_tiles + 1);
        let r = lanes.step(&mut eng, vec![], &[0], HostRows::default())?;
        assert_eq!(r.dones.len(), 1);
        assert_eq!(eng.tiles_run, before_tiles + 1, "bypass cancel at 256 must not read an extra tile to 512");
        assert!(eng.keep_calls.is_empty(), "bypass cancel at 256 must make 0 keep copies");

        let _ = lanes.step(&mut eng, vec![admit(0, &chat, false, false)], &[], HostRows::default())?; // 0..256
        let r = lanes.step(&mut eng, vec![], &[], HostRows::default())?; // 256..512
        assert_eq!(r.read, Some((0, [512, 0])));
        assert_eq!(eng.staged, Some((0, 512)));
        let r = lanes.step(&mut eng, vec![], &[0], HostRows::default())?;
        assert_eq!(r.dones.len(), 1);
        assert!(eng.keep_calls.is_empty(), "bypass cancel at aligned bank-0 512 must make 0 keep copies");

        // Warm lane + bypass (same and longer): 0 extra captures and existing 2,048 reuse survives.
        assert_eq!(run_to_done(&mut lanes, &mut eng, admit(0, &chat, true, false)), 0);
        assert_eq!(eng.keep_calls.len(), 3);
        let kept_before = eng.keep_calls.len();
        assert_eq!(run_to_done(&mut lanes, &mut eng, admit(0, &chat, false, false)), 0);
        let longer = [&chat[..], &(0..500).map(|i| 80_000 + i).collect::<Vec<_>>()[..]].concat();
        assert_eq!(run_to_done(&mut lanes, &mut eng, admit(0, &longer, false, false)), 0);
        assert_eq!(eng.keep_calls.len(), kept_before, "warm bypass must make 0 keep copies");
        assert_eq!(run_to_done(&mut lanes, &mut eng, admit(0, &chat, true, false)), 2048);

        // Warm lane + bypass cancelled at 512 with staging owned: 0 new keep copies, yet the
        // already-held authorized 512 boundary preserves its lookahead and is reused on retry.
        let kept_before = eng.keep_calls.len();
        let _ = lanes.step(&mut eng, vec![admit(0, &chat, false, false)], &[], HostRows::default())?; // 0..256
        let r = lanes.step(&mut eng, vec![], &[], HostRows::default())?; // 256..512
        assert_eq!(r.read, Some((0, [512, 0])));
        assert_eq!(eng.staged, Some((0, 512)));
        let r = lanes.step(&mut eng, vec![], &[0], HostRows::default())?;
        assert!(r.dones.iter().any(|(l, rep)| *l == 0 && rep.stopped_by_cancel));
        assert_eq!(eng.keep_calls.len(), kept_before, "warm bypass cancel at 512 must make 0 keep copies");
        assert_eq!(
            run_to_done(&mut lanes, &mut eng, admit(0, &chat, true, false)),
            512,
            "warm bypass cancel at 512 must preserve authorized lookahead for the 512 slot"
        );

        // Warm lane + bypass diverging AT row 512 (unauthorized past 512) cancelled at 512:
        // 0 keep copies and 0 reuse on retry.
        let kept_before = eng.keep_calls.len();
        let div = [&chat[..512], &(0..1581).map(|i| 90_000 + i).collect::<Vec<_>>()[..]].concat();
        let _ = lanes.step(&mut eng, vec![admit(0, &div, false, false)], &[], HostRows::default())?; // 0..256
        let r = lanes.step(&mut eng, vec![], &[], HostRows::default())?; // 256..512
        assert_eq!(r.read, Some((0, [512, 0])));
        let r = lanes.step(&mut eng, vec![], &[0], HostRows::default())?;
        assert!(r.dones.iter().any(|(l, rep)| *l == 0 && rep.stopped_by_cancel));
        assert_eq!(eng.keep_calls.len(), kept_before, "diverging warm bypass cancel must make 0 keep copies");
        assert_eq!(run_to_done(&mut lanes, &mut eng, admit(0, &chat, true, false)), 0);

        // Warm lane 0 + bypass on same prompt to row 512, then lane 1 takes staging (saving lane 0's
        // KV rows 0..512), then cancel lane 0: 0 new keep copies, yet existing 512 slot keeps its
        // authorized lookahead and retry resumes at 512 (with saved_rows[0] == 512 verified).
        let (mut eng, mut lanes) = make_env()?;
        let short: Vec<i32> = (0..400).map(|i| i * 13 + 301).collect();
        assert_eq!(run_to_done(&mut lanes, &mut eng, admit(0, &chat, true, false)), 0);
        let kept_before = eng.keep_calls.len();
        let _ = lanes.step(&mut eng, vec![admit(0, &chat, false, false)], &[], HostRows::default())?; // 0..256
        let r = lanes.step(&mut eng, vec![], &[], HostRows::default())?; // 256..512
        assert_eq!(r.read, Some((0, [512, 0])));
        let r = lanes.step(&mut eng, vec![admit(1, &short, false, false)], &[], HostRows::default())?;
        assert_eq!(r.read, Some((1, [256, 0])), "lane 1 must take staging before lane 0 cancels");
        assert_eq!(eng.staged, Some((1, 256)));
        assert_eq!(eng.saved_rows[0], 512);
        let r = lanes.step(&mut eng, vec![], &[0], HostRows::default())?;
        assert!(r.dones.iter().any(|(l, rep)| *l == 0 && rep.stopped_by_cancel));
        let _ = lanes.step(&mut eng, vec![], &[1], HostRows::default())?;
        assert_eq!(eng.keep_calls.len(), kept_before, "warm bypass cancel after staging switch must make 0 new copies");
        assert_eq!(
            run_to_done(&mut lanes, &mut eng, admit(0, &chat, true, false)),
            512,
            "warm bypass cancel after staging switch must reuse 512 rows"
        );

        // Same staging-switch scenario, but bypass diverges AT row 512 -> 0 new copies and 0 reuse.
        let kept_before = eng.keep_calls.len();
        let _ = lanes.step(&mut eng, vec![admit(0, &div, false, false)], &[], HostRows::default())?; // 0..256
        let r = lanes.step(&mut eng, vec![], &[], HostRows::default())?; // 256..512
        assert_eq!(r.read, Some((0, [512, 0])));
        let r = lanes.step(&mut eng, vec![admit(1, &short, false, false)], &[], HostRows::default())?;
        assert_eq!(r.read, Some((1, [256, 0])));
        assert_eq!(eng.saved_rows[0], 512);
        let r = lanes.step(&mut eng, vec![], &[0], HostRows::default())?;
        assert!(r.dones.iter().any(|(l, rep)| *l == 0 && rep.stopped_by_cancel));
        let _ = lanes.step(&mut eng, vec![], &[1], HostRows::default())?;
        assert_eq!(eng.keep_calls.len(), kept_before);
        assert_eq!(run_to_done(&mut lanes, &mut eng, admit(0, &chat, true, false)), 0);

        // Warm lane 0 + bypass on same prompt cancelled at 256 after staging switch (rows 256..512
        // uncopied!): 0 new copies and 0 reuse (must never assert uncopied rows valid).
        let kept_before = eng.keep_calls.len();
        let r = lanes.step(&mut eng, vec![admit(0, &chat, false, false)], &[], HostRows::default())?; // 0..256
        assert_eq!(r.read, Some((0, [256, 0])));
        let r = lanes.step(&mut eng, vec![admit(1, &short, false, false)], &[], HostRows::default())?;
        assert_eq!(r.read, Some((1, [256, 0])));
        assert_eq!(eng.saved_rows[0], 256);
        let r = lanes.step(&mut eng, vec![], &[0], HostRows::default())?;
        assert!(r.dones.iter().any(|(l, rep)| *l == 0 && rep.stopped_by_cancel));
        let _ = lanes.step(&mut eng, vec![], &[1], HostRows::default())?;
        assert_eq!(eng.keep_calls.len(), kept_before);
        assert_eq!(run_to_done(&mut lanes, &mut eng, admit(0, &chat, true, false)), 0);

        // Warm lane 0 + bypass on same prompt cancelled at 768 after staging switch (0..768 saved,
        // 768..1536 uncopied!): retry resumes at 512 only, never 1,536 or 2,048.
        let kept_before = eng.keep_calls.len();
        let _ = lanes.step(&mut eng, vec![admit(0, &chat, false, false)], &[], HostRows::default())?; // 0..256
        let _ = lanes.step(&mut eng, vec![], &[], HostRows::default())?; // 256..512
        let r = lanes.step(&mut eng, vec![], &[], HostRows::default())?; // 512..768
        assert_eq!(r.read, Some((0, [768, 0])));
        let r = lanes.step(&mut eng, vec![admit(1, &short, false, false)], &[], HostRows::default())?;
        assert_eq!(r.read, Some((1, [256, 0])));
        assert_eq!(eng.saved_rows[0], 768);
        let r = lanes.step(&mut eng, vec![], &[0], HostRows::default())?;
        assert!(r.dones.iter().any(|(l, rep)| *l == 0 && rep.stopped_by_cancel));
        let _ = lanes.step(&mut eng, vec![], &[1], HostRows::default())?;
        assert_eq!(eng.keep_calls.len(), kept_before);
        assert_eq!(run_to_done(&mut lanes, &mut eng, admit(0, &chat, true, false)), 512);

        // Reuse::Ahead still captures on fresh lane and enables warm hit.
        let (mut eng, mut lanes) = make_env()?;
        assert_eq!(run_to_done(&mut lanes, &mut eng, admit(0, &chat, true, true)), 0);
        assert_eq!(eng.keep_calls.len(), 3, "Reuse::Ahead must keep scheduled captures");
        assert_eq!(run_to_done(&mut lanes, &mut eng, admit(0, &chat, true, false)), 2048);

        // 2. Production cancel at 256 advances to 512 before stopping and captures 512.
        let (mut eng, mut lanes) = make_env()?;
        let r = lanes.step(&mut eng, vec![admit(0, &chat, true, false)], &[], HostRows::default())?;
        assert_eq!(r.read, Some((0, [256, 0])));
        assert_eq!((eng.tiles_run, eng.keep_calls.len()), (1, 0));
        let r = lanes.step(&mut eng, vec![], &[0], HostRows::default())?;
        assert_eq!(r.dones.len(), 1);
        assert_eq!(eng.tiles_run, 2, "cancel at 256 must advance one tile to 512");
        assert_eq!(eng.keep_calls.len(), 1, "cancel advancing to 512 must capture slot at 512");
        assert_eq!(run_to_done(&mut lanes, &mut eng, admit(0, &chat, true, false)), 512);

        // 3a. Unplanned boundary 1,024 cancelled WITH staging ownership -> captured via keep_stop.
        let (mut eng, mut lanes) = make_env()?;
        let _ = lanes.step(&mut eng, vec![admit(0, &chat, true, false)], &[], HostRows::default())?; // 0..256
        let _ = lanes.step(&mut eng, vec![], &[], HostRows::default())?; // 256..512 (planned capture)
        let r = lanes.step(&mut eng, vec![], &[], HostRows::default())?; // 512..768
        assert_eq!(r.read, Some((0, [768, 0])));
        assert_eq!((eng.staged, eng.keep_calls.len()), (Some((0, 768)), 1));
        let r = lanes.step(&mut eng, vec![], &[0], HostRows::default())?; // advances 768..1024 + keep_stop
        assert_eq!(r.dones.len(), 1);
        assert_eq!(eng.keep_calls.len(), 2, "staging-owned cancel at unplanned 1,024 must keep_stop");
        assert_eq!(run_to_done(&mut lanes, &mut eng, admit(0, &chat, true, false)), 1024);

        // 3b. Unplanned boundary 1,024 cancelled WITHOUT staging ownership (lane 1 took staging) ->
        // prompt_stopped returns false, no unplanned keep_stop copy, next request resumes at 512.
        let (mut eng, mut lanes) = make_env()?;
        let _ = lanes.step(&mut eng, vec![admit(0, &chat, true, false)], &[], HostRows::default())?; // 0..256
        let _ = lanes.step(&mut eng, vec![], &[], HostRows::default())?; // 256..512 (planned capture)
        let _ = lanes.step(&mut eng, vec![], &[], HostRows::default())?; // 512..768
        let r = lanes.step(&mut eng, vec![], &[], HostRows::default())?; // 768..1024 (unplanned)
        assert_eq!(r.read, Some((0, [1024, 0])));
        assert_eq!((eng.staged, eng.keep_calls.len()), (Some((0, 1024)), 1));
        // Admit lane 1 with shorter prompt (400 < 2,093 - 1,024) so shortest-remaining-first
        // gives lane 1 the next prefill turn and takes staging away from lane 0.
        let short: Vec<i32> = (0..400).map(|i| i * 13 + 301).collect();
        let r = lanes.step(&mut eng, vec![admit(1, &short, true, false)], &[], HostRows::default())?;
        assert_eq!(r.read, Some((1, [256, 0])), "lane 1 must take staging before lane 0 is cancelled");
        assert_eq!(eng.staged, Some((1, 256)));
        let r = lanes.step(&mut eng, vec![], &[0], HostRows::default())?;
        assert!(r.dones.iter().any(|(l, rep)| *l == 0 && rep.stopped_by_cancel));
        assert_eq!(eng.keep_calls.len(), 1, "cancel without staging ownership must refuse unplanned stop capture");
        // Verify lane 0 resumes at 512 (not 1,024).
        assert_eq!(run_to_done(&mut lanes, &mut eng, admit(0, &chat, true, false)), 512);
        Ok(())
    }

    #[test]
    fn one_lane_compact_routed_moe_captures_kept_slot_for_prefix_reuse() -> Result<()> {
        use super::super::engine::Proposals;
        use super::super::reuse::{kept_rows, slots, Book, From, Marks};
        use crate::engine::qwen3::prefix_cache::{PrefixCache, Reuse};
        use crate::engine::rope::Positions;

        let l = Proposals::Plain.layout_observed(&tests::model_35b(false), u64::from(MAX), true, false, false, None)?.1;
        assert!(!l.long() && !l.tall() && !l.pairs());
        let tiling = Tiling { rows: l.prompt_rows, early: true, tall: false, recurs: l.geom.recurs(), pairs: l.pairs() };
        let mut table = PrefixCache::new(kept_rows(l.tall()) as u64, slots(l.long()), 1, true, 0);
        let mut book = Book::new(l.long(), l.tall(), l.geom.recurs());
        let marks = Marks::new(Positions::Native, None, &[]);

        let first: Vec<u32> = (0..2093).map(|i| i * 5 + 1).collect();
        let start = book.begin(&mut table, &first, Reuse::Keep, false, true, &marks)?;
        assert_eq!(start.rows, 0);
        let (mut pos, mut odd, mut captured) = (0usize, false, Vec::new());
        while pos < first.len() {
            let tile = tiling.next(pos, first.len(), odd, false);
            let NextTile::One(w, covered) = tile else { panic!("expected serial tile, got {tile:?}") };
            let end = pos + covered;
            let whole = l.whole_boundary(end, pos + w, w, odd, false, false);
            if book.part_done(&mut table, end, odd, whole).is_some() {
                book.captured(&mut table, end);
                captured.push(end);
            }
            pos = end;
            odd = !odd;
        }
        book.close(&mut table, true);
        assert_eq!(captured, vec![2048]);

        // Follow-up with different suffix past 2,060: cannot use exact-end, must resume from slot at 2,048.
        let mut second = first[..2060].to_vec();
        second.extend((0..33).map(|i| 90_000 + i));
        let start = book.begin(&mut table, &second, Reuse::Keep, false, true, &marks)?;
        assert_eq!((start.rows, start.odd, start.from), (2048, false, From::Slot(0)));
        Ok(())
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

#[cfg(test)]
mod host_memory_tests {
    use super::super::{
        drafter::Drafter,
        engine::Proposals,
        graphs, graphs_at, plan_context, program_context, seed_graphs,
        stream::HostCaches,
        tests::{dflash2_27b, dflash2_35b, forms_8b, model, model_35b, model_8b_in},
        KV_CHUNK, LONG,
    };
    use super::*;
    use crate::engine::{
        direct_load::{host::fp8_entry_name, packing::sending},
        fp8_graph::{kept_in_bf16, split_layer_name, FP8_MATRIX_SUFFIXES},
        lane_media::LaneImages,
        EngineConfig,
    };
    use crate::hostmem::{peak, Group, HostMemory};
    use crate::model_spec::ModelSpec;
    use std::path::{Path, PathBuf};

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "gaudium-q3-hostmem-{}-{tag}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_fp8_entry(dir: &Path, name: &str, n: u64, k: u64) {
        std::fs::File::create(dir.join(format!("{name}.w8")))
            .unwrap()
            .set_len(n * k)
            .unwrap();
        std::fs::write(
            dir.join(format!("{name}.scale")),
            1.0f32.to_le_bytes().repeat(n as usize),
        )
        .unwrap();
    }

    /// Populate sparse `.w8` + valid `.scale` entries for every dense FP8 matrix of `spec` in `layout`.
    fn warm_target_fp8_cache(dir: &Path, spec: &ModelSpec, layout: &Layout) -> usize {
        let emitted = super::super::emitted(spec);
        let mut count = 0;
        for (name, feed) in &layout.constants {
            if !matches!(feed, super::super::layout::Feed::Plain) {
                continue;
            }
            let Some((Some(layer), suffix)) = split_layer_name(name) else {
                continue;
            };
            if !FP8_MATRIX_SUFFIXES.contains(&suffix) || kept_in_bf16(&emitted.bf16_sites, name) {
                continue;
            }
            let entry = fp8_entry_name(&emitted, name);
            let hid = emitted.hidden;
            let attn = emitted.is_full_attention_layer(layer);
            let mlp_inter = if emitted.is_moe() {
                emitted.shared_expert_intermediate
            } else {
                emitted.intermediate
            };
            let (n, k) = match suffix {
                "W_gate" | "W_up" => (mlp_inter, hid),
                "W_down" => (hid, mlp_inter),
                "W_qg" if attn => (emitted.qg_dim(), hid),
                "W_k" | "W_v" if attn => (emitted.kv_dim(), hid),
                "W_o" if attn => (hid, emitted.n_heads * emitted.head_dim),
                "W_qkvz" if !attn => (emitted.gdn_qkvz_dim(), hid),
                "W_o" if !attn => (hid, emitted.gdn_v_heads * emitted.gdn_v_dim),
                _ => continue,
            };
            assert_eq!(n * k, layout.fields[name].bytes, "{name} shape mismatch");
            write_fp8_entry(dir, &entry, n, k);
            count += 1;
        }
        count
    }

    fn plain_layout(spec: &ModelSpec, ctx: u64) -> Layout {
        let gs = seed_graphs(spec, program_context(ctx));
        Layout::plan_seed_ctx(&gs, true, ctx, false).unwrap()
    }

    fn cfg_for(lanes: u64, ctx: u64) -> EngineConfig {
        let mut cfg = EngineConfig::new("m".into(), "k".into());
        cfg.lanes = lanes;
        cfg.max_ctx = ctx;
        cfg
    }

    fn all_steps(
        cfg: &EngineConfig,
        spec: &ModelSpec,
        layout: &Layout,
        drafter: Option<&Drafter>,
        vision: Option<(&crate::vision::VisionSpec, &qwen_vl::Site)>,
        caches: HostCaches<'_>,
        threads: usize,
    ) -> Vec<crate::hostmem::Stage> {
        let mut steps = host_steps(spec, layout, drafter, vision, caches, threads);
        if cfg.lanes > 1 {
            if let Some((vs, _)) = vision {
                steps.push(LaneImages::stage(cfg, vs));
            }
        }
        steps
    }

    /// Qwen3-8B and Qwen3.8-27B: cold FP8 > cached FP8, corrupt/missing cache entries fall back to
    /// cold conversion, and native block-FP8 checkpoints dequantised to BF16 exceed BF16 checkpoints.
    #[test]
    fn dense_models_account_for_bf16_fp8_cache_and_native_fp8() {
        let threads = 16;
        let cfg = cfg_for(1, KV_CHUNK);
        for (tag, bf16_spec, fp8_spec) in [
            ("8b", model_8b_in(false).0, model_8b_in(true).0),
            ("27b", model(false).0, model(true).0),
        ] {
            let dir = temp_dir(tag);
            let l_bf16 = plain_layout(&bf16_spec, KV_CHUNK);
            let l_fp8 = plain_layout(&fp8_spec, KV_CHUNK);

            let bf16_steps = all_steps(&cfg, &bf16_spec, &l_bf16, None, None, HostCaches::default(), threads);
            let cold_none = all_steps(&cfg, &fp8_spec, &l_fp8, None, None, HostCaches::default(), threads);
            let cold_empty = all_steps(
                &cfg,
                &fp8_spec,
                &l_fp8,
                None,
                None,
                HostCaches { quant: Some(&dir), ..HostCaches::default() },
                threads,
            );
            assert_eq!(peak(&cold_none), peak(&cold_empty), "{tag}: empty cache == no cache");
            assert!(peak(&cold_none).0 > sending(threads), "{tag}: cold FP8 must exceed sending buffers");

            let warmed = warm_target_fp8_cache(&dir, &fp8_spec, &l_fp8);
            assert!(warmed > 0, "{tag}: expected FP8 matrices");
            let cached = all_steps(
                &cfg,
                &fp8_spec,
                &l_fp8,
                None,
                None,
                HostCaches { quant: Some(&dir), ..HostCaches::default() },
                threads,
            );
            assert!(
                peak(&cold_none).0 > peak(&cached).0,
                "{tag}: cold FP8 ({}) must exceed cached FP8 ({})",
                peak(&cold_none).0,
                peak(&cached).0
            );

            let sc = dir.join("L0_W_up.scale");
            let saved = std::fs::read(&sc).unwrap();
            std::fs::remove_file(&sc).unwrap();
            let partial = all_steps(
                &cfg,
                &fp8_spec,
                &l_fp8,
                None,
                None,
                HostCaches { quant: Some(&dir), ..HostCaches::default() },
                threads,
            );
            assert!(peak(&partial).0 > peak(&cached).0, "{tag}: missing scale must trigger conversion");
            std::fs::write(&sc, saved).unwrap();

            let native_as_bf16 = ModelSpec { fp8_quantized: true, ..bf16_spec.clone() };
            let native_bf16_steps = all_steps(&cfg, &native_as_bf16, &l_bf16, None, None, HostCaches::default(), threads);
            assert!(
                peak(&native_bf16_steps).0 > peak(&bf16_steps).0,
                "{tag}: native FP8 run in BF16 ({}) must exceed BF16 checkpoint ({})",
                peak(&native_bf16_steps).0,
                peak(&bf16_steps).0
            );
            let native_as_fp8 = ModelSpec { fp8_quantized: true, ..fp8_spec.clone() };
            let native_fp8_cold = all_steps(&cfg, &native_as_fp8, &l_fp8, None, None, HostCaches::default(), threads);
            let native_fp8_warm = all_steps(
                &cfg,
                &native_as_fp8,
                &l_fp8,
                None,
                None,
                HostCaches { quant: Some(&dir), ..HostCaches::default() },
                threads,
            );
            assert_eq!(peak(&native_fp8_cold), peak(&cold_none), "{tag}: native FP8 cold");
            assert_eq!(peak(&native_fp8_warm), peak(&cached), "{tag}: native FP8 warm");
            let _ = std::fs::remove_dir_all(&dir);
        }

        let [_, (_, fp8_s, _), (_, mixed_s, _)] = forms_8b();
        let l_mixed = plain_layout(&mixed_s, KV_CHUNK);
        let dir = temp_dir("8b-mixed");
        warm_target_fp8_cache(&dir, &mixed_s, &l_mixed);
        let mixed_cold = all_steps(&cfg, &mixed_s, &l_mixed, None, None, HostCaches::default(), threads);
        let mixed_warm = all_steps(
            &cfg,
            &mixed_s,
            &l_mixed,
            None,
            None,
            HostCaches { quant: Some(&dir), ..HostCaches::default() },
            threads,
        );
        assert!(peak(&mixed_cold).0 > peak(&mixed_warm).0);
        let mixed_native = ModelSpec { fp8_quantized: true, ..mixed_s };
        let mixed_native_warm = all_steps(
            &cfg,
            &mixed_native,
            &l_mixed,
            None,
            None,
            HostCaches { quant: Some(&dir), ..HostCaches::default() },
            threads,
        );
        assert!(peak(&mixed_native_warm).0 > peak(&mixed_warm).0);
        assert!(
            peak(&mixed_cold).0
                <= peak(&all_steps(
                    &cfg,
                    &fp8_s,
                    &plain_layout(&fp8_s, KV_CHUNK),
                    None,
                    None,
                    HostCaches::default(),
                    threads,
                ))
                .0
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Qwen3.6-35B-A3B (MoE): routed experts (`EW12`/`EW3`) are never cached in `--fp8-cache`,
    /// BF16 expert packing (1 GiB/EW12) exceeds FP8 expert conversion (512 MiB/EW12), and DFlash2
    /// adds drafter RoPE scratch on top.
    #[test]
    fn moe_35b_accounts_for_uncached_experts_bf16_fp8_and_dflash2() {
        let threads = 16;
        let cfg = cfg_for(1, KV_CHUNK);
        let bf16 = model_35b(false);
        let fp8 = model_35b(true);
        let native_fp8 = ModelSpec { fp8_quantized: true, ..fp8.clone() };
        let l_bf16 = plain_layout(&bf16, KV_CHUNK);
        let l_fp8 = plain_layout(&fp8, KV_CHUNK);

        let dir = temp_dir("35b");
        warm_target_fp8_cache(&dir, &fp8, &l_fp8);
        write_fp8_entry(&dir, "L0_EW12", 2 * fp8.n_experts * fp8.moe_intermediate, fp8.hidden);

        let p_bf16 = peak(&all_steps(&cfg, &bf16, &l_bf16, None, None, HostCaches::default(), threads)).0;
        let p_fp8_cold = peak(&all_steps(&cfg, &fp8, &l_fp8, None, None, HostCaches::default(), threads)).0;
        let p_fp8_warm = peak(&all_steps(
            &cfg,
            &fp8,
            &l_fp8,
            None,
            None,
            HostCaches { quant: Some(&dir), ..HostCaches::default() },
            threads,
        ))
        .0;
        let p_native_fp8 = peak(&all_steps(&cfg, &native_fp8, &l_fp8, None, None, HostCaches::default(), threads)).0;
        let ew12_fp8 = 2 * fp8.n_experts * fp8.moe_intermediate * fp8.hidden;
        assert_eq!(ew12_fp8, 512 << 20);
        assert!(p_fp8_warm >= 2 * ew12_fp8 + sending(threads));
        assert_eq!(p_fp8_cold, p_fp8_warm);
        assert_eq!(p_native_fp8, p_fp8_cold);
        assert!(p_bf16 > p_fp8_cold);
        assert!(p_bf16 >= 4 * ew12_fp8 + sending(threads));

        for ctx in [KV_CHUNK, LONG] {
            let cfg_ctx = cfg_for(1, ctx);
            let l_plain = plain_layout(&fp8, ctx);
            let df = dflash2_35b(ctx);
            let gs_df = super::super::drafter_graphs(&fp8, &df, program_context(ctx));
            let l_df = Layout::plan_ctx(&gs_df, true, ctx, false).unwrap();
            let plain_peak = peak(&all_steps(&cfg_ctx, &fp8, &l_plain, None, None, HostCaches::default(), threads)).0;
            let df_peak = peak(&all_steps(&cfg_ctx, &fp8, &l_df, Some(&df), None, HostCaches::default(), threads)).0;
            assert!(df_peak > plain_peak, "35B ctx={ctx}: DFlash2 ({df_peak}) must exceed plain ({plain_peak})");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// DSpine and DFlash2 drafters on 8B and 27B: drafter tables & cold FP8 readout raise the peak,
    /// warm drafter caches reduce it, and tight HostMemory refuses before card open with exact text.
    #[test]
    fn drafters_vision_and_lanes_are_reflected_and_enforced() {
        let threads = 16;
        let cfg = cfg_for(1, KV_CHUNK);

        for (tag, (s_bf16, d_bf16), (s_fp8, d_fp8)) in [
            ("8b", model_8b_in(false), model_8b_in(true)),
            ("27b", model(false), model(true)),
        ] {
            let drafter_bf = Drafter::DSpine(d_bf16.clone());
            let l_plain_bf = plain_layout(&s_bf16, KV_CHUNK);
            let l_ds_bf = Layout::plan(&graphs(&s_bf16, &d_bf16), true).unwrap();
            let p_plain_bf = peak(&all_steps(&cfg, &s_bf16, &l_plain_bf, None, None, HostCaches::default(), threads)).0;
            let p_ds_bf = peak(&all_steps(&cfg, &s_bf16, &l_ds_bf, Some(&drafter_bf), None, HostCaches::default(), threads)).0;
            assert!(p_ds_bf > p_plain_bf, "{tag} BF16: DSpine ({p_ds_bf}) must exceed plain ({p_plain_bf})");

            let drafter_fp8 = Drafter::DSpine(d_fp8.clone());
            let l_plain_fp8 = plain_layout(&s_fp8, KV_CHUNK);
            let l_ds_fp8 = Layout::plan(&graphs(&s_fp8, &d_fp8), true).unwrap();
            let p_plain_fp8 = peak(&all_steps(&cfg, &s_fp8, &l_plain_fp8, None, None, HostCaches::default(), threads)).0;
            let ds_fp8_cold = all_steps(&cfg, &s_fp8, &l_ds_fp8, Some(&drafter_fp8), None, HostCaches::default(), threads);
            let (p_ds_fp8_cold, who) = peak(&ds_fp8_cold);
            assert!(p_ds_fp8_cold > p_plain_fp8, "{tag} FP8: cold DSpine ({p_ds_fp8_cold}) must exceed plain ({p_plain_fp8})");
            assert_eq!(who, "preparing and sending the DSpine drafter weights");

            let dir = temp_dir(&format!("ds-{tag}"));
            let tables_bytes = d_fp8.vocab * d_fp8.rank * 6;
            std::fs::File::create(dir.join("dspine-tables-0123456789abcdef01234567.bin"))
                .unwrap()
                .set_len(tables_bytes)
                .unwrap();
            write_fp8_entry(&dir, "ds_W_lmd-0123456789abcdef", d_fp8.nvd, s_fp8.hidden);
            let mut ds_f8_count = 0;
            for (name, feed) in &l_ds_fp8.constants {
                if matches!(feed, super::super::layout::Feed::Plain)
                    && name.ends_with("_f8")
                    && name != "ds_W_lmd_f8"
                {
                    let field = &l_ds_fp8.fields[name];
                    let base = &name[..name.len() - 3];
                    let rows = l_ds_fp8.fields[&format!("{name}s")].bytes / 4;
                    write_fp8_entry(&dir, &format!("{base}-0123456789abcdef"), rows, field.bytes / rows);
                    ds_f8_count += 1;
                }
            }
            assert!(ds_f8_count > 0, "{tag}: expected DSpine layer FP8 matrices");
            let ds_fp8_warm = all_steps(
                &cfg,
                &s_fp8,
                &l_ds_fp8,
                Some(&drafter_fp8),
                None,
                HostCaches {
                    recipe: Some(&dir),
                    draft_dir: Some(&dir),
                    ..HostCaches::default()
                },
                threads,
            );
            assert!(
                p_ds_fp8_cold > peak(&ds_fp8_warm).0,
                "{tag} FP8: cold DSpine ({p_ds_fp8_cold}) must exceed warm DSpine ({})",
                peak(&ds_fp8_warm).0
            );
            let _ = std::fs::remove_dir_all(&dir);
        }

        let (s27, _) = model(true);
        let df27 = dflash2_27b(LONG);
        let cfg_long = cfg_for(1, LONG);
        let l27_plain = plain_layout(&s27, LONG);
        let gs27_df = super::super::drafter_graphs(&s27, &df27, program_context(LONG));
        let l27_df = Layout::plan_ctx(&gs27_df, true, LONG, false).unwrap();
        let p27_plain = peak(&all_steps(&cfg_long, &s27, &l27_plain, None, None, HostCaches::default(), threads)).0;
        let p27_df = peak(&all_steps(&cfg_long, &s27, &l27_df, Some(&df27), None, HostCaches::default(), threads)).0;
        assert!(p27_df > p27_plain, "27B 262K: DFlash2 ({p27_df}) must exceed plain ({p27_plain})");

        let vs = crate::vision::test_util::qwen38_vision_spec();
        let card_site = qwen_vl::Site::Card(qwen_vl::tower(&vs, 4096).unwrap());
        let host_site = qwen_vl::Site::Host(0);
        let l27 = plain_layout(&s27, KV_CHUNK);
        let dir = temp_dir("27b-vis");
        warm_target_fp8_cache(&dir, &s27, &l27);
        let warm = HostCaches { quant: Some(&dir), ..HostCaches::default() };

        let p_none = peak(&all_steps(&cfg, &s27, &l27, None, None, warm, 1)).0;
        let p_card = peak(&all_steps(&cfg, &s27, &l27, None, Some((&vs, &card_site)), warm, 1)).0;
        let p_host = peak(&all_steps(&cfg, &s27, &l27, None, Some((&vs, &host_site)), warm, 1)).0;
        assert!(
            p_host > p_card && p_card > p_none,
            "vision peak ordering failed: host={p_host}, card={p_card}, none={p_none}"
        );

        let l27_64k = plain_layout(&s27, 65_536);
        let mut cfg_1l = cfg_for(1, 65_536);
        cfg_1l.vision_max_patches = 65_536;
        cfg_1l.vision_max_tokens = 65_536;
        let mut cfg_4l = cfg_1l.clone();
        cfg_4l.lanes = 4;
        let steps_1l = all_steps(&cfg_1l, &s27, &l27_64k, None, Some((&vs, &host_site)), warm, 1);
        let steps_4l = all_steps(&cfg_4l, &s27, &l27_64k, None, Some((&vs, &host_site)), warm, 1);
        assert!(!steps_1l.iter().any(|s| s.what == "pictures and clips kept for the next turns"));
        assert!(steps_4l.iter().any(|s| s.what == "pictures and clips kept for the next turns" && s.keeps > 0));
        assert!(peak(&steps_4l).0 > peak(&steps_1l).0);

        let (s8_fp8, _) = model_8b_in(true);
        let (_, l_embed) = Proposals::Embed { deep: 0 }
            .layout_observed(&s8_fp8, KV_CHUNK, false, false, false, None)
            .unwrap();
        let embed_cold = all_steps(&cfg, &s8_fp8, &l_embed, None, None, HostCaches::default(), threads);
        let embed_dir = temp_dir("embed-8b");
        warm_target_fp8_cache(&embed_dir, &s8_fp8, &l_embed);
        let embed_warm = all_steps(
            &cfg,
            &s8_fp8,
            &l_embed,
            None,
            None,
            HostCaches { quant: Some(&embed_dir), ..HostCaches::default() },
            threads,
        );
        assert!(peak(&embed_cold).0 > peak(&embed_warm).0);
        let _ = std::fs::remove_dir_all(&embed_dir);

        let (need, peak_what) = peak(&steps_4l);
        assert_eq!(HostMemory::of_host(need).admit_load(&steps_4l), Ok(()));
        let err = HostMemory::of_host(need - 1).admit_load(&steps_4l).unwrap_err();
        assert!(err.contains(peak_what), "missing peak stage name: {err}");
        assert!(err.contains("GiB of host memory"), "missing GiB report: {err}");
        assert!(err.contains("Its steps:"), "missing stage breakdown: {err}");
        assert!(
            err.contains("the vision encoder on the host")
                && err.contains("converting and sending weights and RoPE tables")
                && err.contains("pictures and clips kept for the next turns"),
            "missing expected step labels: {err}"
        );

        let used = 4u64 << 30;
        let cg_ok = HostMemory {
            host_available: 512u64 << 30,
            groups: vec![Group { limit: Some(used + need), high: None, in_use: Some(used) }],
            unread: None,
        };
        assert_eq!(cg_ok.admit_load(&steps_4l), Ok(()));
        let cg_tight = HostMemory {
            host_available: 512u64 << 30,
            groups: vec![Group { limit: Some(used + need - 1), high: None, in_use: Some(used) }],
            unread: None,
        };
        let cg_err = cg_tight.admit_load(&steps_4l).unwrap_err();
        assert!(cg_err.contains("control group limit") && cg_err.contains(peak_what), "{cg_err}");

        let (s27_bf, mut d27_long) = model(false);
        plan_context(&mut d27_long, LONG).unwrap();
        let l27_long_ds = Layout::plan(&graphs_at(&s27_bf, &d27_long, LONG), true).unwrap();
        let p_long_ds = peak(&all_steps(
            &cfg_long,
            &s27_bf,
            &l27_long_ds,
            Some(&Drafter::DSpine(d27_long)),
            None,
            HostCaches::default(),
            threads,
        ))
        .0;
        assert!(
            p_long_ds
                > peak(&all_steps(
                    &cfg,
                    &s27_bf,
                    &plain_layout(&s27_bf, KV_CHUNK),
                    None,
                    None,
                    HostCaches::default(),
                    threads,
                ))
                .0
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

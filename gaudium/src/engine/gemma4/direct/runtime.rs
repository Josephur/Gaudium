//! A Gemma 4 load on Direct-SCAL: the session, the weights in their padded layout, the prepared
//! programs, and the passes a request runs (prompt tiles, decode steps, the readout).
//!
//! The session belongs to the thread that opened it. Every exit path drains it through
//! [`Resident::close`].
use super::kernels::{Bind, Kernels, KERNELS};
use super::image::{cut_end, encode_clip, Cut, Encoder, Placed};
use super::codes;
use super::draft::{Drafter, Steps, Widths};
use super::batch::{self, LanePrograms};
use super::plan::{self, Acts, Extra, LaneLayout, Layout, Mat, Soft, CHUNK, STEP_ROWS, TILE};
use super::reuse::{Kept, INTERVAL};
use super::program::{chunk_runs, coarse, groups, units, chunks_of, Emit, Prog, Unit, RUN};
use crate::engine::direct_abi::TableTexts;
use crate::engine::direct_close::release_and_close;
use crate::engine::direct_calibrate::{Calibration, Site};
use crate::engine::direct_row_list::Lister;
use super::audio::{AudioTower, DirectAudio};
use crate::engine::direct_spare::{saving_order, sizes, ByWidth, LeftOut};
use crate::engine::direct_vit::{DirectVit, Tower};
use crate::engine::direct_lanes::{LaneKeep, LaneStage};
use crate::engine::direct_prefix::{self, position_at};
use crate::engine::direct_prompt::{Plan as PromptPlan, Submission, Tail};
use crate::engine::direct_load::{check_stop, load_h6, packing::in_memory, zero_spans, Card, Pool, Source, WeightFiles, ZERO_TILE};
use crate::engine::gemma4::spec::{G4Drafter, G4SpecCfg};
use crate::engine::gemma4::{vision::G4vDims, G4Dims};
use crate::engine::fp8_onescale::{cached, Fp8Files};
use crate::engine::gemma4_packer::Gemma4Packer;
use crate::engine::mem_report::MemReport;
use crate::engine::shared::lease::Lease;
use crate::engine::insight::direct::lanes::LaneTaps;
use crate::engine::insight::direct::{stock, DirectPlan, Step, Taps, VerifiedArcs};
use crate::hostmem::Stage;
use crate::live_report::LiveReporter;
use crate::model_spec::ModelSpec;
use crate::nic::insight::InsightTap;
use g2cf_exec::{
    packets::dag::Dag,
    arena::Span,
    packets::PacketError,
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    tpc::{Coefficients, H6_VERSION},
};
use std::path::Path;
use std::time::Instant;

pub(crate) type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Layers the checkpoint is read ahead of the upload.
const READ_AHEAD: usize = 3;

/// The weights and the scratch of the on-card encoders beside a layout: vision, then audio.
pub(crate) type EncoderBytes = [[u64; 2]; 2];

/// The memory report of a layout: the categories the ledger and the dashboard show, then the
/// session's own reserve. Beside the layout: `kept`, what the load keeps of earlier prompts, and
/// `taps` bytes of the step taps' readers.
// TODO(proof #1217): the report's total is the page-rounded layout, the kept prompts and
// the session reserve, the bytes the load allocates.
/// `encoders` lie beside the layout like `taps`.
pub(crate) fn report(l: &Layout, kept: &Kept, taps: u64, encoders: EncoderBytes) -> std::result::Result<(MemReport, u64), String> {
    use crate::decisions::HbmCat::*;
    let b = l.bytes;
    let mut r = MemReport::new();
    let what = match (l.d.fp8, l.d.bf16_sites.len()) {
        (false, _) => "BF16 matrices and norms".to_string(),
        (true, 0) => "FP8 matrices, BF16 readout and norms".to_string(),
        (true, n) => format!("FP8 matrices but {n} groups in BF16, BF16 readout and norms"),
    };
    r.add(CatWeights, "target weights", &what, b.weights);
    if b.draft > 0 {
        let what = if l.block.is_some() { "block drafter weights" } else { "assistant weights and token table" };
        r.add(CatWeights, "drafter", what, b.draft);
    }
    r.add(CatWeights, "RoPE tables", "global and sliding", b.rope);
    if b.steer_weights > 0 {
        r.add(CatWeights, "steer direction", "unit steering vector (f32)", b.steer_weights);
    }
    r.add(CatKv, "target KV", if l.d.kv8 { "global caches, FP8" } else { "global caches" }, b.kv_global);
    r.add(CatKv, "target KV", "sliding rings", b.kv_ring);
    if let Some((.., b)) = &kept.lanes {
        r.add(CatKv, "lanes KV", "each lane's global caches", b.kv_global);
        r.add(CatKv, "lanes KV", "each lane's sliding rings", b.kv_ring);
        if b.kept > 0 {
            r.add(CatKv, "kv-prefix", "sliding rings at the lanes' kept prompt positions", b.kept);
        }
        if b.park > 0 {
            r.add(CatKv, "kv-park", "prompts parked beside the lanes (--prefix-park-gb)", b.park);
        }
        if b.steer_scratch > 0 {
            r.add(CatScratch, "lane steer workspace", "per-lane dose cells and projected residual", b.steer_scratch);
        }
        r.add(CatScratch, "step workspace", "a step of all lanes", b.work);
    }
    if kept.slots_bytes > 0 {
        r.add(CatKv, "kv-prefix", "sliding rings at kept prompt positions", kept.slots_bytes);
    }
    if kept.park.is_some() {
        r.add(CatKv, "kv-park", "prompts parked beside the held one (--prefix-park-gb)", kept.park_bytes());
    }
    if taps > 0 {
        r.add(CatScratch, "nic-taps", "radar and probe readers", taps);
    }
    if b.steer_scratch > 0 {
        r.add(CatScratch, "steer workspace", "dose cells and projected residual", b.steer_scratch);
    }
    let labels = [["vision weights", "vision scratch", "vision encoder"], ["audio weights", "audio scratch", "audio encoder"]];
    for ([weights, scratch, what], bytes) in labels.into_iter().zip(encoders).filter(|(_, bytes)| *bytes != [0; 2]) {
        r.add(CatWeights, weights, what, bytes[0]);
        r.add(CatScratch, scratch, what, bytes[1]);
    }
    r.add(CatScratch, "step workspace", "activations", b.acts);
    r.add(CatScratch, "step workspace", "global attention", b.attn);
    r.add(CatScratch, "step workspace", "ids and readout", b.io);
    crate::engine::shared::session_size::stock_report(r, l.total().next_multiple_of(4096) + kept.bytes() + taps + encoders.as_flattened().iter().sum::<u64>())
}

/// The memory plan of a load of `ctx` positions that keeps no earlier prompt, with
/// `extra` beside its text steps; refused with its numbers when it does not fit `card` bytes.
pub(crate) fn plan_for(d: &G4Dims, ctx: u32, extra: &Extra, card: Option<u64>) -> std::result::Result<(Layout, MemReport, u64), String> {
    let l = Layout::plan(d, ctx, extra)?;
    let (r, total) = report(&l, &Kept::default(), 0, EncoderBytes::default())?;
    if let Some(card) = card {
        plan::check_fit(&l, card)?;
    }
    Ok((l, r, total))
}

/// Every program of a load (`P`: a prepared program, or what the host check made of one).
pub(super) struct Programs<P = PreparedDag> {
    pub(super) steps: Steps<P>,
    schedule: PromptPlan,
    units: Vec<Unit>,
    /// A prompt tile alone, by unit, on the first tile's buffers.
    tile: Vec<P>,
    /// Two tiles: `pairs[i]` runs unit `i + 1` of the first beside unit `i` of the second. The
    /// first tile's unit 0 runs before them and `last`, the second tile's last unit, after.
    pairs: Vec<P>,
    last: P,
    /// What runs between a global layer's two units, for either tile.
    between: [Between<P>; 2],
    /// The readout of a tile's row, for either tile. On a model whose tiles leave layers out, the
    /// row's way into the step programs of those layers.
    readout: [P; 2],
    /// Text tiles of fewer rows, the shortest first, for what is left of a prompt.
    short: Vec<Short<P>>,
    /// The first of a step's programs that ends a prompt: past the last one where the tiles run
    /// every layer.
    tail: usize,
    images: Option<ImagePrograms<P>>,
    /// The steps of a load with several lanes.
    pub(super) lanes: Option<LanePrograms<P>>,
    left: LeftOut,
}

/// The rows of the shorter tiles. A tile takes the time of all its rows, however few hold a prompt's.
const SHORT: [u32; 2] = [TILE / 4, TILE / 2];

/// A tile of `rows` rows, alone on the first tile's buffers, for the prompts whose tile reaches
/// into no chunk behind the ones it has a merge for.
struct Short<P> {
    rows: u32,
    units: Vec<P>,
    /// `units[0]` for a tile whose embedding rows are in place, on a load that takes images.
    placed: Option<P>,
    between: Between<P>,
    readout: P,
}

/// What a load that takes images runs beside the text programs.
struct ImagePrograms<P> {
    /// The embedding rows of either tile, before its image rows are put among them.
    gather: [P; 2],
    /// `tile[0]` and `pairs[0]` for a tile whose embedding rows are in place: the first tile's
    /// unit 0, and its unit 1 beside the second tile's unit 0.
    first: P,
    pair: P,
    /// The products of the embedder: the first only without a tower.
    dense: Option<P>,
    project: P,
    /// The projection of a clip's rows, on a load that takes audio.
    clip: Option<P>,
}

/// A tile's programs between the front and the tail of a global layer.
struct Between<P> {
    /// By global layer, then by first chunk from chunk 1 on, the runs of chunks by their length.
    /// Single chunks are always there; longer runs begin [`RUN`] chunks apart.
    runs: Vec<Vec<ByWidth<P>>>,
    /// By chunk count, the merge of all chunks.
    merge: Vec<P>,
}

impl<P> Between<P> {
    /// The programs over `nch` chunks of global layer `g` (chunk 0 ran with the layer's front).
    fn seq(&self, g: usize, nch: usize) -> Result<Vec<&P>> {
        let missing = || format!("no programs for {nch} chunks of global layer {g}");
        let mut v = chunk_runs(self.runs.get(g).ok_or_else(missing)?, nch as u32).ok_or_else(missing)?;
        v.push(nch.checked_sub(1).and_then(|i| self.merge.get(i)).ok_or_else(missing)?);
        Ok(v)
    }

    fn all(self) -> impl Iterator<Item = P> {
        self.runs.into_iter().flatten().flat_map(ByWidth::into_values).chain(self.merge)
    }
}

impl<P> Programs<P> {
    /// Which spare programs a load has: the chunk counts of its steps, plain and drafting, and how
    /// many of a prompt's chunk runs are longer than one chunk.
    fn told(&self) -> String {
        let runs = self.between.iter().flat_map(|b| b.runs.iter().flatten()).map(|x| x.widths().len() - 1).sum::<usize>();
        let drafting: String = [(&self.steps.draft, "drafting"), (&self.steps.block, "drafting blocks")]
            .into_iter()
            .filter_map(|(d, what)| Some((d.as_ref()?, what)))
            .map(|(d, what)| {
                let v: Vec<String> = d.ks.iter().zip(&d.verify).map(|(k, v)| format!("k {k} {:?}", v.widths())).collect();
                format!(", {what} {} passes {:?}", v.join(" "), d.draft.widths())
            })
            .collect();
        let short: Vec<String> = self.short.iter().map(|s| format!("{} rows over {}", s.rows, s.between.merge.len())).collect();
        format!("step chunks {:?}{drafting}, {runs} longer prompt runs, shorter tiles {short:?}; {}", self.steps.plain.widths(), self.left)
    }

    fn all(self) -> Vec<P> {
        let mut v: Vec<P> = self.steps.all().collect();
        v.extend(self.tile);
        v.extend(self.pairs);
        v.push(self.last);
        v.extend(self.between.into_iter().flat_map(Between::all));
        v.extend(self.readout);
        for s in self.short {
            v.extend(s.units.into_iter().chain(s.placed));
            v.extend(s.between.all());
            v.push(s.readout);
        }
        if let Some(i) = self.images {
            v.extend(i.gather);
            v.extend([i.first, i.pair, i.project]);
            v.extend(i.dense.into_iter().chain(i.clip));
        }
        v.extend(self.lanes.into_iter().flat_map(LanePrograms::all));
        v
    }

    fn images(&self) -> Result<&ImagePrograms<P>> {
        Ok(self.images.as_ref().ok_or("this load takes no images")?)
    }

    /// What ends a prompt whose last row, at `pos`, is in the buffers of tile `slot`, or in those of
    /// the tile `short`: its readout.
    fn finish<'p>(&'p self, slot: usize, short: Option<&'p Short<P>>, pos: u32) -> Result<Vec<&'p P>> {
        let step = self.steps.plain.serving(chunks_of(pos)).ok_or("a prompt past the widest programs")?.1;
        let readout = short.map_or(&self.readout[slot], |s| &s.readout);
        Ok(std::iter::once(readout).chain(step.get(self.tail..).unwrap_or_default()).collect())
    }

    /// The shortest tile that holds `rows` rows of text and reaches over `nch` chunks; `None`: a whole
    /// one does.
    // TODO(proof #1217): the tile returned has a row for each of `rows` and a merge of `nch`
    // chunks.
    fn short(&self, rows: u32, nch: usize) -> Option<&Short<P>> {
        self.short.iter().find(|s| rows <= s.rows && nch <= s.between.merge.len())
    }

    /// The programs of the tile `short` over the first `nch` chunks, whose embedding rows are already
    /// there where `placed`.
    fn short_prompt<'p>(&self, short: &'p Short<P>, nch: usize, placed: bool) -> Result<Vec<&'p P>> {
        let mut seq = Vec::new();
        for (i, (u, p)) in self.units.iter().zip(&short.units).enumerate() {
            seq.push(if placed && i == 0 { short.placed.as_ref().ok_or("this load takes no images")? } else { p });
            if let Unit::Front { global, .. } = *u {
                seq.extend(short.between.seq(global, nch)?);
            }
        }
        Ok(seq)
    }

    /// The programs of one tile, or of two consecutive ones, over the first `nch` chunks each.
    /// The embedding rows of the tiles in `placed` are already there.
    fn prompt(&self, nch: &[usize], placed: [bool; 2]) -> Result<Vec<&P>> {
        let first = if placed[0] { Some(&self.images()?.first) } else { self.tile.first() };
        let first = first.ok_or("a load without layers")?;
        // The programs after unit `i` of tile `slot`, before its next unit.
        let after = |slot: usize, i: usize| -> Result<Vec<&P>> {
            match self.units[i] {
                Unit::Front { global, .. } => self.between[slot].seq(global, nch[slot]),
                _ => Ok(vec![]),
            }
        };
        let mut seq = Vec::new();
        match nch.len() {
            1 => {
                for (i, p) in self.tile.iter().enumerate() {
                    seq.push(if i == 0 { first } else { p });
                    seq.extend(after(0, i)?);
                }
            }
            2 => {
                seq.push(first);
                seq.extend(after(0, 0)?);
                for (i, p) in self.pairs.iter().enumerate() {
                    seq.push(if i == 0 && placed[1] { &self.images()?.pair } else { p });
                    seq.extend(after(0, i + 1)?);
                    seq.extend(after(1, i)?);
                }
                seq.push(&self.last);
            }
            n => return Err(format!("{n} prompt tiles at once").into()),
        }
        Ok(seq)
    }
}

/// Runs a step's programs, the first `drafts` of them the drafter's. The readouts of the step before
/// are published meanwhile, from copies of its rows.
pub(super) fn submit(session: &mut DagSession, taps: &mut Option<Taps>, seq: &[&PreparedDag], drafts: u32, what: &'static str) -> Result<()> {
    let mut run = || crate::engine::direct_trace::run_marked_step(session, seq, drafts as usize, true, what);
    match taps {
        Some(taps) => taps.beside(run)??,
        None => run()?,
    };
    Ok(())
}

fn prepare(s: &mut DagSession, e: &Emit<'_>, what: &str, f: impl FnOnce(&mut Prog, Bind<'_, '_>) -> Result<()>) -> Result<PreparedDag> {
    prepare_named(s, e, what, f, None)
}

/// [`prepare`], and the name of each operation into `labels` when given.
fn prepare_named(s: &mut DagSession, e: &Emit<'_>, what: &str, f: impl FnOnce(&mut Prog, Bind<'_, '_>) -> Result<()>, labels: Option<&mut Vec<String>>) -> Result<PreparedDag> {
    let reuse = e.reuse();
    #[cfg(feature = "rapid-family")]
    let mark = crate::engine::rapid_family::checkpoint();
    let result = s.prepare_tiled_windows_reusing(&reuse, |b| {
        let mut p = Prog::default();
        f(&mut p, Bind::Card(b))?;
        if let Some(l) = labels {
            *l = p.labels();
        }
        #[cfg(feature = "rapid-family")]
        let step = p.rapid_step;
        let nodes = p.finish(Bind::Card(b), &reuse, what)?;
        #[cfg(feature = "rapid-family")]
        let nodes = crate::engine::rapid_family::eager(nodes, step)?;
        Ok(nodes)
    });
    #[cfg(feature = "rapid-family")]
    crate::engine::rapid_family::prepared(mark, result.as_ref().ok().map(|d| d.command_span().address()));
    result
}

/// Emits one program.
pub(super) type Emitter<'a> = dyn FnMut(&mut Prog, Bind<'_, '_>) -> Result<()> + 'a;

/// Makes the programs of a load. Command memory is a pool of fixed size, so a load makes the
/// programs that serve every request first, and then the ones that only save time while there is
/// room.
pub(super) trait Prepare {
    type P;
    fn make(&mut self, what: &str, f: &mut Emitter<'_>) -> Result<Self::P>;
    /// `None` without room for it.
    fn spare(&mut self, what: &str, f: &mut Emitter<'_>) -> Result<Option<Self::P>>;
    fn release(&mut self, v: Vec<Self::P>) -> Result<()>;
    /// The copies of the lanes' caches, which several lanes cannot do without.
    fn copies(&mut self) -> Result<()> {
        Ok(())
    }
    /// A stage of the load begins.
    fn stage(&mut self, _what: &str) {}
}

/// The `n` programs of one set. A `spare` set is made whole, or released again and `None`.
pub(super) fn set<M: Prepare>(m: &mut M, spare: bool, n: usize, what: impl Fn(usize) -> String, mut f: impl FnMut(usize, &mut Prog, Bind<'_, '_>) -> Result<()>) -> Result<Option<Vec<M::P>>> {
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        let mut emit = |p: &mut Prog, b: Bind<'_, '_>| f(i, p, b);
        if !spare {
            v.push(m.make(&what(i), &mut emit)?);
        } else if let Some(p) = m.spare(&what(i), &mut emit)? {
            v.push(p);
        } else {
            m.release(v)?;
            return Ok(None);
        }
    }
    Ok(Some(v))
}

/// Command pages a load leaves free of spare programs: the copies of one lane's kept and parked
/// prompts and the step taps are prepared behind them.
const COPY_PAGES: usize = 2048;

/// Makes what a load needs besides its programs.
type Copies<'a> = &'a mut dyn FnMut(&mut DagSession) -> Result<()>;

/// [`Prepare`] on a session.
struct OnCard<'a, 'e> {
    session: &'a mut DagSession,
    emit: &'a Emit<'e>,
    /// Programs made so far.
    made: usize,
    copies: Copies<'a>,
}

impl OnCard<'_, '_> {
    fn pages(&self) -> String {
        let (free, total) = (self.session.free_command_pages(), self.session.total_command_pages());
        format!("{} programs in {} of {total} command pages", self.made, total.saturating_sub(free))
    }
}

impl Prepare for OnCard<'_, '_> {
    type P = PreparedDag;

    fn make(&mut self, what: &str, f: &mut Emitter<'_>) -> Result<PreparedDag> {
        check_stop()?;
        let p = prepare(self.session, self.emit, what, f).map_err(|e| {
            crate::engine::direct_prefix::preparation_context(e, |e| format!("prepare {what}: {e}, after {}", self.pages()))
        })?;
        self.made += 1;
        Ok(p)
    }

    // TODO(proof #1217): a spare program is made only with more than COPY_PAGES pages
    // free, and one that finds no room leaves the session as it was.
    fn spare(&mut self, what: &str, f: &mut Emitter<'_>) -> Result<Option<PreparedDag>> {
        if self.session.free_command_pages() <= COPY_PAGES {
            return Ok(None);
        }
        match prepare(self.session, self.emit, what, f) {
            Ok(p) => {
                self.made += 1;
                Ok(Some(p))
            }
            Err(e) if e.downcast_ref() == Some(&PacketError::CommandSpace) => Ok(None),
            Err(e) => Err(crate::engine::direct_prefix::preparation_context(e, |e| format!("prepare {what}: {e}, after {}", self.pages()))),
        }
    }

    fn copies(&mut self) -> Result<()> {
        (self.copies)(self.session)
    }

    fn stage(&mut self, what: &str) {
        eprintln!("[g4-direct] {what}: {} so far", self.pages());
    }

    fn release(&mut self, v: Vec<PreparedDag>) -> Result<()> {
        self.made -= v.len();
        direct_prefix::release(self.session, v)
    }
}

/// [`Prepare`] without a card: a program is the command pages it takes, counted by the encoder of the
/// session, and a spare one has room under the rule of [`OnCard`].
struct Counted<'a, 'e> {
    emit: &'a Emit<'e>,
    data: &'a [Span],
    /// The pages the programs so far leave free.
    free: usize,
}

/// The completion depth of the stock configuration, which the length of a program depends on.
const DEPTH: u32 = 128;

impl Prepare for Counted<'_, '_> {
    type P = usize;

    fn make(&mut self, what: &str, f: &mut Emitter<'_>) -> Result<usize> {
        let mut p = Prog::default();
        f(&mut p, Bind::Host(self.data)).map_err(|e| format!("{what}: {e}"))?;
        let reuse = self.emit.reuse();
        let pages = Dag::tiled_window_pages(&p.finish(Bind::Host(self.data), &reuse, what)?, &reuse, DEPTH)?;
        self.free = self.free.saturating_sub(pages);
        Ok(pages)
    }

    fn spare(&mut self, what: &str, f: &mut Emitter<'_>) -> Result<Option<usize>> {
        if self.free <= COPY_PAGES {
            return Ok(None);
        }
        self.make(what, f).map(Some)
    }

    fn release(&mut self, v: Vec<usize>) -> Result<()> {
        self.free += v.into_iter().sum::<usize>();
        Ok(())
    }
}

/// The first place that stands in for the memory of a card.
const STAND_IN: u64 = 0x1001_6000_0000_0000;

/// Whether the common command memory leaves programs of a load of one lane out: the programs are
/// built as the load builds them, over stand-in places, until one finds no room. `encoders`: the
/// pages of the encoders' programs, which come first.
// TODO(proof #1217): a load whose every program fits the common memory never asks for more.
pub(super) fn short_of_commands(d: &G4Dims, ctx: u32, beside: &Extra, ks: &Widths, encoders: usize) -> Result<bool> {
    use g2cf_exec::{arena::Arena, runtime::dag::MAX_STOCK_SHARED_BYTES, tpc::KERNEL_BYTES};
    let bytes = Layout::plan(d, ctx, beside)?.total().next_multiple_of(4096);
    let mut layout = Layout::build(d, ctx, beside, STAND_IN, bytes)?;
    let mut data = vec![Arena::hbm(STAND_IN, bytes)?.backing()];
    if let units @ 1.. = Layout::unit_bytes(d) {
        let area = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?.persistent(units, 128)?;
        layout = layout.with_units(area)?;
        data.push(area);
    }
    let text = Arena::hbm((STAND_IN + bytes).next_multiple_of(KERNEL_BYTES), KERNEL_BYTES)?.backing();
    let kernels = Kernels::host(None, &data, text)?;
    let emit = Emit::new(&kernels, &layout);
    // (every kernel has a window at the end of the same memory, and one is lost to its place)
    let windows = (KERNELS.len() as u64 + 1) * KERNEL_BYTES;
    let free = usize::try_from((MAX_STOCK_SHARED_BYTES - windows) / 4096)?.saturating_sub(encoders);
    let mut m = Counted { emit: &emit, data: &data, free };
    let progs = build_programs(&emit, ks, None, &|_| {}, &mut m)?;
    Ok(m.free == 0 || !progs.left.is_empty())
}

fn build_programs<M: Prepare>(e: &Emit<'_>, ks: &Widths, lanes: Option<&LaneLayout>, phase: &dyn Fn(&str), m: &mut M) -> Result<Programs<M::P>> {
    let l = e.l;
    let d = &l.d;
    let chunks = l.chunks();
    let begin = |m: &mut M, what: &str| {
        phase(&format!("preparing Gemma 4 Direct {what}"));
        m.stage(what);
    };
    let mut left = LeftOut::default();
    begin(m, "step programs");
    // (beside lanes a step of the load only ends a prompt, and drafts nothing)
    let drafts = Some(ks).filter(|_| l.draft.is_some() || l.block.is_some());
    let mut steps = Steps::new(drafts.filter(|_| lanes.is_none()));
    let need = coarse(chunks);
    for &nch in &need {
        steps.add(e, nch, m, &mut left, false, "")?;
    }
    begin(m, "prompt programs");
    let t = TILE;
    let [a0, a1] = &l.tile;
    let units = units(d);
    let mut tile = Vec::with_capacity(units.len());
    for &u in &units {
        tile.push(m.make(&format!("tile {u:?}"), &mut |p, b| e.unit(p, b, u, a0, false, t))?);
    }
    let mut pairs = Vec::with_capacity(units.len());
    for w in units.windows(2) {
        pairs.push(m.make(&format!("tiles {:?} and {:?}", w[1], w[0]), &mut |p, b| {
            e.unit(p, b, w[1], a0, false, t)?;
            p.beside();
            e.unit(p, b, w[0], a1, false, t)
        })?);
    }
    let end = *units.last().ok_or("a model without layers")?;
    let last = m.make(&format!("second tile {end:?}"), &mut |p, b| e.unit(p, b, end, a1, false, t))?;
    let globals: Vec<usize> = (0..plan::prompt_layers(d)).filter(|&x| d.is_global(x)).collect();
    let run = |m: &mut M, a: &Acts, g: usize, first: u32, len: u32, spare: bool| {
        set(m, spare, 1, |_| format!("tile layer {g} chunks {first}+{len}"), |_, p, b| e.chunk_run(p, b, g, a, t, first, len))
    };
    let mut between = |a: &Acts| -> Result<Between<M::P>> {
        let mut runs = Vec::new();
        for &g in &globals {
            let mut by_first = Vec::new();
            for first in 1..chunks {
                let mut v = ByWidth::default();
                run(m, a, g, first, 1, false)?.into_iter().flatten().for_each(|p| v.insert(1, p));
                by_first.push(v);
            }
            runs.push(by_first);
        }
        // Every global layer runs the same merges: they cast by one factor ([`super::codes`]).
        let g = globals.first().copied().unwrap_or(0);
        let merge = (1..=chunks).map(|nch| m.make(&format!("tile merge {nch}"), &mut |p, b| e.merge(p, b, g, a, t, nch))).collect::<Result<Vec<_>>>()?;
        Ok(Between { runs, merge })
    };
    let mut between = [between(a0)?, between(a1)?];
    let read = |p: &mut Prog, b: Bind<'_, '_>, a: &Acts, n: u32| {
        if l.tail.is_some() {
            return e.resume(p, b, a, n);
        }
        e.select(p, b, a, n)?;
        e.readout(p, b, STEP_ROWS, l.tile[0].flow.ids)
    };
    let readout = [m.make("readout", &mut |p, b| read(p, b, a0, t))?, m.make("readout", &mut |p, b| read(p, b, a1, t))?];
    let images = match (&l.soft, units.as_slice()) {
        (Some(z), &[u0, u1, ..]) => {
            let mut gather = |a: &Acts| m.make("image tile rows", &mut |p, b| e.gather_rows(p, b, a, t));
            let gather = [gather(a0)?, gather(a1)?];
            Some(ImagePrograms {
                gather,
                first: m.make("image tile start", &mut |p, b| e.unit(p, b, u0, a0, true, t))?,
                pair: m.make("second image tile start", &mut |p, b| {
                    e.unit(p, b, u1, a0, false, t)?;
                    p.beside();
                    e.unit(p, b, u0, a1, true, t)
                })?,
                dense: z.dense.map(|x| m.make("image dense", &mut |p, _| e.soft_dense(p, &x, z.size.rows()))).transpose()?,
                project: m.make("image projection", &mut |p, b| e.soft_project(p, b, z))?,
                clip: z.audio.map(|w| m.make("audio projection", &mut |p, b| e.clip_project(p, b, z, w))).transpose()?,
            })
        }
        _ => None,
    };
    let mut batched = match lanes {
        Some(l) => {
            begin(m, "programs of the lanes");
            let made = batch::programs(e.k, l, drafts, e.steer, m)?;
            // TODO(proof #1217): a load has all its lanes' copies before its first spare program.
            m.copies()?;
            Some(made)
        }
        None => None,
    };
    // Spare programs, the ones that save most first: whole runs of chunks, which keep both engines
    // busy; the tile of half the rows, which halves the time of most turns; steps that read fewer
    // empty keys, those of the widest gaps first; the tile of a quarter; the rest of the runs.
    begin(m, "spare programs");
    let g0 = globals.first().copied().unwrap_or(0);
    // a tile of `n` rows, chunk after chunk while there is room
    let shorter = |m: &mut M, left: &mut LeftOut, n: u32| -> Result<Option<Short<M::P>>> {
        let name = |i: usize| match i.checked_sub(units.len()) {
            None => format!("tile of {n} rows {:?}", units[i]),
            Some(2) => format!("media tile of {n} rows"),
            Some(end) => format!("tile of {n} rows, end {end}"),
        };
        let media = usize::from(l.soft.is_some());
        let made = set(m, true, units.len() + 2 + media, name, |i, p, b| match i.checked_sub(units.len()) {
            None => e.unit(p, b, units[i], a0, false, n),
            Some(0) => e.merge(p, b, g0, a0, n, 1),
            Some(1) => read(p, b, a0, n),
            Some(_) => e.unit(p, b, units[0], a0, true, n),
        })?;
        let Some(mut v) = made else {
            left.add("tiles of rows".into(), n.to_string());
            return Ok(None);
        };
        let placed = if media > 0 { v.pop() } else { None };
        let (Some(readout), Some(merge)) = (v.pop(), v.pop()) else { return Err("a tile without its end".into()) };
        let mut at = Between { runs: globals.iter().map(|_| Vec::new()).collect(), merge: vec![merge] };
        for nch in 2..=chunks {
            let made = set(m, true, globals.len() + 1, |i| format!("tile of {n} rows, chunk {nch}, {i}"), |i, p, b| match globals.get(i) {
                Some(&g) => e.chunk_run(p, b, g, a0, n, nch - 1, 1),
                None => e.merge(p, b, g0, a0, n, nch),
            })?;
            let Some(mut one) = made else {
                left.add(format!("tiles of {n} rows from chunk"), nch.to_string());
                break;
            };
            at.merge.extend(one.pop());
            for (runs, p) in at.runs.iter_mut().zip(one) {
                let mut width = ByWidth::default();
                width.insert(1, p);
                runs.push(width);
            }
        }
        Ok(Some(Short { rows: n, units: v, placed, between: at, readout }))
    };
    let mut runs = |m: &mut M, left: &mut LeftOut, lens: std::ops::RangeInclusive<u32>| -> Result<()> {
        for (i, &g) in globals.iter().enumerate() {
            for (slot, (at, a)) in between.iter_mut().zip(&l.tile).enumerate() {
                for first in (1..chunks).step_by(RUN as usize) {
                    for len in lens.clone().filter(|len| first + len <= chunks) {
                        match run(m, a, g, first, len, true)? {
                            Some(v) => v.into_iter().for_each(|p| at.runs[i][first as usize - 1].insert(len, p)),
                            None => left.add(format!("tile {slot} layer {g} chunks"), format!("{first}+{len}")),
                        }
                    }
                }
            }
        }
        Ok(())
    };
    runs(m, &mut left, RUN..=RUN)?;
    let [quarter, half] = SHORT;
    let half = shorter(m, &mut left, half)?;
    // (beside lanes a plain step only ends a prompt, and a lane that writes alone has one of its own)
    if let (Some(l), Some(b)) = (lanes, &mut batched) {
        b.add_alone(e.k, l, need.iter().rev().copied(), e.steer, m, &mut left)?;
        b.add_drafted(e.k, l, e.steer, m, &mut left)?;
    }
    let finer: Vec<u32> = saving_order(&sizes(chunks)).into_iter().filter(|w| !need.contains(w)).collect();
    for &nch in finer.iter().filter(|_| lanes.is_none()) {
        steps.add(e, nch, m, &mut left, true, "")?;
    }
    let quarter = shorter(m, &mut left, quarter)?;
    runs(m, &mut left, 2..=RUN - 1)?;
    if let (Some(l), Some(b)) = (lanes, &mut batched) {
        b.add_alone(e.k, l, finer.iter().copied(), e.steer, m, &mut left)?;
    }
    let short = quarter.into_iter().chain(half).collect();
    let tail = groups(d).iter().take_while(|g| g.start < plan::prompt_layers(d)).count();
    let schedule = PromptPlan::new(t as usize, l.ctx as usize, true, Tail::Shift);
    Ok(Programs { steps, schedule, units, tile, pairs, last, between, readout, short, tail, images, lanes: batched, left })
}

/// The matrix `[n][k]` in `raw`, in the format of `m`, at its padded place, zero beyond the source.
// TODO(proof #1217): every padded row holds the source row then zeros, the rows past
// the source are zero, and each copy stays inside the matrix's span.
pub(super) fn put_mat<'env>(pool: &Pool<'_, 'env>, name: &str, m: Mat, raw: impl Into<Source<'env>>) -> Result<()> {
    let raw = raw.into();
    let [n, k] = m.src.map(|x| x as usize);
    let (np, kp, el) = (m.n as usize, m.k as usize, m.el() as usize);
    if raw.bytes().len() != n * k * el || n > np || k > kp {
        return Err(format!("{name}: matrix of {} bytes for {n}x{k} into {np}x{kp}", raw.bytes().len()).into());
    }
    let dst = m.span.subspan(0, (np * kp * el) as u64)?;
    if (n, k) == (np, kp) {
        return pool.copy(name, dst, raw);
    }
    let row = kp * el;
    pool.pack(name, dst, row, move |at, out| {
        padded_rows(out, raw.bytes(), at / row, n, k * el, row);
        Ok(())
    })
}

/// Device rows `r0..` of a matrix whose rows are padded to `row` bytes, filling `out` (whole
/// rows): source row `r` of `src` bytes, then zeros; rows at or past `n` are zero.
fn padded_rows(out: &mut [u8], raw: &[u8], r0: usize, n: usize, src: usize, row: usize) {
    out.fill(0);
    for (i, dst) in out.chunks_mut(row).enumerate() {
        let r = r0 + i;
        if r < n {
            dst[..src].copy_from_slice(&raw[r * src..(r + 1) * src]);
        }
    }
}

/// `bytes` at the start of `span`.
pub(super) fn put<'env>(pool: &Pool<'_, 'env>, name: &str, span: Span, bytes: impl Into<Source<'env>>) -> Result<()> {
    let bytes = bytes.into();
    let len = bytes.bytes().len() as u64;
    if len > span.bytes() {
        return Err(format!("{name}: {len} bytes into a {}-byte span", span.bytes()).into());
    }
    pool.copy(name, span.subspan(0, len)?, bytes)
}

/// A bf16 scalar repeated over `width` channels.
pub(super) fn spread(scalar: &[u8], width: u32) -> Result<Vec<u8>> {
    let [lo, hi] = <[u8; 2]>::try_from(scalar).map_err(|_| "a scalar weight is not one bf16 value")?;
    Ok([lo, hi].repeat(width as usize))
}

/// The K/V scale table of a global layer whose cache holds FP8, from the f32 weights of its q norm and
/// of the K norm of the layer whose cache it attends. The family scales no score by the head width, and
/// the norm of its V rows has no weights.
pub(super) fn kv8_table(qn: &[u8], kn: &[u8]) -> Result<Vec<u8>> {
    let largest = |raw: &[u8]| raw.as_chunks::<4>().0.iter().map(|&x| f32::from_le_bytes(x).abs()).fold(0f32, |a, x| if a.is_nan() || x.is_nan() { f32::NAN } else { a.max(x) });
    if qn.len() != kn.len() || !qn.len().is_multiple_of(4) {
        return Err(format!("{} bytes of q norm weights beside {} of the K norm", qn.len(), kn.len()).into());
    }
    let layer = crate::core::kv_cache::Kv8Layer::normed([largest(qn), largest(kn), 1.0], qn.len() as u64 / 4, 1.0)?.octaves();
    Ok(layer.table_bytes())
}

/// The weights [`load_weights`] and the drafter's [`load`](super::draft::load) make in host memory, for
/// [`in_memory`]. What goes to the card as the checkpoint or the cache has it lies in mapped files; norms
/// and scale tables are small. `cache`: the FP8 matrices of earlier loads. `coded`: the checkpoint's own
/// matrices are FP8, so each one that is read is decoded first.
// TODO(proof #1217): every matrix and table a load copies in host memory is one of these.
pub(super) fn made_on_host(l: &Layout, cache: Option<&Path>, coded: bool) -> Vec<[u64; 2]> {
    let elements = |m: &Mat| u64::from(m.src[0]) * u64::from(m.src[1]);
    let mut all = vec![];
    for (i, lw) in l.layers.iter().enumerate() {
        // (the projections of the heads are put in the order of the lanes)
        let heads = [(Some(&lw.q), "W_qg", true), (lw.k.as_ref(), "W_k", true), (lw.v.as_ref(), "W_v", true)];
        let rest = [(&lw.o, "W_o"), (&lw.gate, "W_gate"), (&lw.up, "W_up"), (&lw.down, "W_down")].map(|(m, x)| (Some(m), x, false));
        for (m, x, ordered) in heads.into_iter().chain(rest) {
            let Some(m) = m else { continue };
            let n = elements(m);
            match (m.fp8, ordered) {
                (true, _) if cached(cache, &format!("L{i}_{x}"), m.src[0].into(), m.src[1].into()) => {}
                (true, _) => all.push([n, 2 * n * (u64::from(ordered) + u64::from(coded))]),
                (false, true) => all.push([2 * n, if coded { 2 * n } else { 0 }]),
                (false, false) if coded => all.push([2 * n, 0]),
                (false, false) => {}
            }
        }
    }
    // (cosines and sines, made as floats first)
    all.extend([l.rope_g, l.rope_s].map(|(c, s)| [c.bytes() + s.bytes(); 2]));
    if let Some(dr) = &l.draft {
        let layers = dr.dec.layers.iter().flat_map(|lw| [&lw.q, &lw.o, &lw.gate, &lw.up, &lw.down]);
        // (codes are made from the BF16 rows, two of which also give the layer its scales)
        all.extend([&dr.table, &dr.pre, &dr.post].into_iter().chain(layers).map(|m| if m.fp8 { [elements(m), 6 * elements(m)] } else { [2 * elements(m), 0] }));
    }
    all.extend(l.block.iter().flat_map(super::block::made_on_host));
    all
}

/// The steps of a load that take host memory ([`Stage`]). `images`: the image input; `encoders`: the
/// weights of the vision tower and of the audio encoder on the card, and their layers; `threads`:
/// [`load_threads`](crate::engine::direct_load::packing::load_threads).
pub(super) fn host_steps(l: &Layout, fp8: Option<&Fp8Files>, coded: bool, images: Option<&G4vDims>, encoders: [(u64, u64); 2], threads: usize) -> Vec<Stage> {
    let made = in_memory(made_on_host(l, fp8.and_then(|f| f.cache.as_deref()), coded), threads);
    let mut steps: Vec<_> = images.map(Encoder::stage).into_iter().collect();
    steps.push(Stage { what: "making and sending the weights and RoPE tables", keeps: 0, scratch: made });
    // (a layer at a time: as it is in the checkpoint, and as the card takes it)
    for (what, (bytes, layers)) in ["uploading the vision tower", "uploading the audio encoder"].into_iter().zip(encoders) {
        if bytes > 0 {
            steps.push(Stage { what, keeps: 0, scratch: 2 * bytes.div_ceil(layers.max(1)) });
        }
    }
    steps
}

fn load_weights<'env>(pool: &Pool<'_, 'env>, l: &Layout, pk: &Gemma4Packer<'env>, fp8: Option<&Fp8Files>, live: &LiveReporter) -> Result<()> {
    let w = |name: &str| pk.pack_weight(name).map_err(|e| -> Box<dyn std::error::Error> { e.into() });
    // Padded matrices are read page by page: a checkpoint that is not in the page cache would be
    // read at the pace of single faults. The next layers are read meanwhile.
    let ahead = |i: usize| {
        // (matrices in the FP8 cache are not read from the checkpoint)
        if i < l.layers.len() && fp8.is_none_or(|f| f.cache.is_none()) {
            for x in ["W_qg", "W_k", "W_v", "W_o", "W_gate", "W_up", "W_down"] {
                pk.read_ahead(&format!("L{i}_{x}"));
            }
        }
    };
    pk.read_ahead("embed_table");
    (0..READ_AHEAD).for_each(ahead);
    put_mat(pool, "embed_table", l.embed, w("embed_table")?)?;
    put(pool, "embed_scale", l.embed_scale, spread(&w("embed_scale")?, l.hp)?)?;
    put(pool, "w_final", l.w_final, w("w_final")?)?;
    if let Some(x) = &l.ple {
        live.set_phase("loading", "uploading the Gemma 4 Direct per-layer inputs");
        pk.read_ahead("ple_table");
        put(pool, "ple_table", x.table, w("ple_table")?)?;
        put_mat(pool, "W_plm", x.proj, w("W_plm")?)?;
        put(pool, "w_plm", x.norm, w("w_plm")?)?;
    }
    let n = l.layers.len();
    for (i, lw) in l.layers.iter().enumerate() {
        live.set_phase("loading", format!("uploading Gemma 4 Direct layer {} of {n}", i + 1));
        ahead(i + READ_AHEAD);
        let name = |x: &str| format!("L{i}_{x}");
        for (span, x) in [(lw.w_in, "w_in"), (lw.w_pa, "w_pa"), (lw.w_post, "w_post"), (lw.w_pf, "w_pf"), (lw.qn, "qn_w")] {
            put(pool, &name(x), span, w(&name(x))?)?;
        }
        put(pool, &name("ls"), lw.ls, spread(&w(&name("ls"))?, l.hp)?)?;
        if let Some(kn) = lw.kn {
            put(pool, &name("kn_w"), kn, w(&name("kn_w"))?)?;
        }
        if let Some(table) = lw.kv8 {
            let source = l.d.kv_source(i);
            put(pool, &name("kv8"), table, kv8_table(&w(&name("qn_w"))?, &w(&format!("L{source}_kn_w"))?)?)?;
        }
        if let Some((pg, pp, norm)) = lw.ple {
            put_mat(pool, &name("W_pg"), pg, w(&name("W_pg"))?)?;
            put_mat(pool, &name("W_pp"), pp, w(&name("W_pp"))?)?;
            put(pool, &name("w_pl"), norm, w(&name("w_pl"))?)?;
        }
        let mut mats = vec![(lw.q, "W_qg"), (lw.o, "W_o"), (lw.gate, "W_gate"), (lw.up, "W_up"), (lw.down, "W_down")];
        mats.extend(lw.k.map(|m| (m, "W_k")));
        mats.extend(lw.v.map(|m| (m, "W_v")));
        if let Some(table) = lw.scales {
            let files = fp8.ok_or("FP8 matrices without their activation scales")?;
            let in_codes: Vec<_> = mats.extract_if(.., |(m, _)| m.fp8).collect();
            let layer = codes::layer(files, &l.d, i, &in_codes, pk, &mut |name, m, codes| put_mat(pool, name, m, codes))?;
            put(pool, &name("scales"), table, layer)?;
        }
        for (m, x) in mats {
            put_mat(pool, &name(x), m, w(&name(x))?)?;
        }
    }
    if let Some(z) = &l.soft {
        live.set_phase("loading", "uploading the Gemma 4 Direct image embedder");
        let store = |name: &str| pk.store().tensor_data(name).map_err(|e| e.to_string());
        let embedder = [
            (z.dense.map(|x| x.w), "model.vision_embedder.patch_dense.weight"),
            (Some(z.proj), "model.embed_vision.embedding_projection.weight"),
            (z.audio, "model.embed_audio.embedding_projection.weight"),
        ];
        for (m, name) in embedder {
            if let Some(m) = m {
                put_mat(pool, name, m, store(name)?)?;
            }
        }
    }
    live.set_phase("loading", "uploading Gemma 4 Direct RoPE tables");
    let ctx = l.ctx as usize;
    let (c, sn) = pk.global_rope_tables(ctx);
    put(pool, "rope_g0", l.rope_g.0, c)?;
    put(pool, "rope_g1", l.rope_g.1, sn)?;
    let (c, sn) = pk.sliding_rope_tables(ctx);
    put(pool, "rope_s0", l.rope_s.0, c)?;
    put(pool, "rope_s1", l.rope_s.1, sn)?;
    Ok(())
}

/// The first byte after the weights and tables: caches, workspace and I/O follow.
fn state_start(l: &Layout) -> Result<u64> {
    l.kv.iter().flatten().map(|kv| kv.k.address().min(kv.v.address())).min().ok_or_else(|| "a layout without caches".into())
}

// TODO(proof #1217): clearing a request starts after weights and RoPE and ends within this layout.
fn state_span(layout: &Layout, hbm: Span) -> Result<Span> {
    let from = state_start(layout)?;
    Ok(hbm.subspan(from - layout.base, layout.end - from)?)
}

/// A resident Gemma 4 load.
pub(crate) struct Resident {
    pub(super) session: DagSession,
    pub(super) hbm: ResidentBuffer,
    pub(crate) layout: Layout,
    /// The caches and step buffers of a load with several lanes, in an allocation of their own.
    pub(super) lanes: Option<(ResidentBuffer, LaneLayout)>,
    /// Their copies, until the lanes' engine takes them.
    pub(super) stage: Option<LaneStage>,
    pub(super) progs: Option<Programs>,
    /// What lists the rows of a step: the load's own, one row a lane, and those of a drafted step of all lanes.
    pub(super) lister: Lister,
    pub(super) taps: Option<Taps>,
    /// The readers of a load with several lanes.
    pub(super) lane_taps: Option<LaneTaps>,
    /// Live activation steering runtime (`--steer`).
    steer: Option<crate::engine::direct_steer::SteerRuntime>,
    /// The host's share of the image embedder.
    encoder: Option<Encoder>,
    /// The vision tower of a load whose image input has one.
    pub(super) vit: Option<DirectVit>,
    /// The audio encoder of a load whose clips go through one.
    hearing: Option<DirectAudio>,
    /// Whether a tile's `ext` table holds anything but zeros.
    ext_set: [bool; 2],
    /// Token row spans `[start, end)` covered by each tile slot in the most recent `prompt_tiles`
    /// call, plus the prompt length `n` of that call (for `Mode::Auto` verdict readback).
    last_prompt_tiles: ([(usize, usize); 2], usize),
    /// Whether the rest of a prompt may run on a tile of fewer rows.
    pub(super) short_tiles: bool,
    /// Command pages after preparation, and those left free.
    pub(crate) pages: (usize, usize),
}

/// How a load runs its step taps: the staged NIC profile it opens through, and the plan to bind.
pub(crate) struct Tapping<'a> {
    pub(super) profile: &'a Path,
    pub(super) plan: Option<DirectPlan>,
}

/// What a load opens beside its text programs.
#[derive(Default)]
pub(crate) struct Beside<'a> {
    /// HBM the caller takes from the session behind the layout.
    pub(super) bytes: u64,
    /// The bytes for commands beyond the common ones that the worker's profile has.
    pub(super) more_commands: u64,
    pub(super) tapping: Option<Tapping<'a>>,
    /// The image input, with the embedder's sizes in the layout.
    pub(super) images: Option<(G4vDims, Soft)>,
    /// The vision tower in front of the embedder, in HBM of the session behind the layout.
    pub(super) tower: Option<Tower>,
    /// The audio encoder, likewise.
    pub(super) hearing: Option<AudioTower>,
    pub(super) draft: Vec<(&'a G4SpecCfg, Drafter)>,
    /// The activation scales and the cache of a load with FP8 matrices.
    pub(super) fp8: Option<&'a Fp8Files>,
    /// The runs of tokens its readouts mask.
    pub(super) suppress: Vec<[u32; 2]>,
    /// Validated activation steering plan when `--steer` is configured.
    pub(super) steer: Option<crate::engine::direct_steer::SteerPlan>,
    /// Several lanes, and what they keep of their prompts.
    pub(super) lanes: Option<(u32, LaneKeep)>,
}

/// Timing of one prompt.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Prefill {
    pub(crate) tiles: u32,
    pub(crate) ms: f64,
}

/// A position whose state may be kept ends a submission. A shorter second tile
/// also runs alone, so it can use its own programs instead of a padded pair.
fn submission(
    plan: PromptPlan, at: usize, len: usize, paired: bool, blocks: &[(usize, usize)],
    shorter: impl Fn(&Cut) -> bool,
) -> Option<Submission> {
    let limit = if paired { usize::MAX } else { TILE as usize };
    plan.next(at, len, limit, |pos, end| cut_end(pos, end, blocks), |a, b| {
        !position_at(a.end, blocks, INTERVAL as usize).is_multiple_of(INTERVAL as usize) && !shorter(&b)
    })
}

impl Resident {
    /// Opens the session, uploads the weights and prepares every program. `live` reports the
    /// load; the caller already holds the card's grant. `files`: opened before it, with the drafters of `beside`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open(spec: &ModelSpec, d: &G4Dims, model_dir: &Path, files: &WeightFiles, kernels_dir: &Path, h6: &Path, ctx: u32, beside: Beside<'_>, live: &LiveReporter, lease: &Lease) -> Result<Self> {
        let h6_bytes = load_h6(h6)?;
        let coeffs = Coefficients::verify(H6_VERSION, &h6_bytes)?;
        let texts = TableTexts::load(&KERNELS, kernels_dir)?;
        Self::open_with_texts(spec, d, model_dir, files, kernels_dir, coeffs, ctx, beside, live, lease, &texts,
            #[cfg(feature = "rapid-family")]
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_with_texts<'k>(spec: &ModelSpec, d: &G4Dims, model_dir: &Path, files: &WeightFiles, kernels_dir: &Path, coeffs: Coefficients<'_>, ctx: u32, beside: Beside<'_>, live: &LiveReporter, lease: &Lease, texts: &'k TableTexts,
        #[cfg(feature = "rapid-family")] retain: Option<&mut Option<(Kernels<'k>, ResidentBuffer)>>,
    ) -> Result<Self> {
        let store = &files.model;
        let Beside { bytes: beside, more_commands, tapping, images, tower, hearing, draft, fp8, suppress, steer, lanes } = beside;
        let steer_text = steer
            .as_ref()
            .map(|_| crate::engine::direct_steer::SteerText::load(kernels_dir))
            .transpose()?;
        let mut ks = Widths::default();
        for (own, x) in &draft {
            ks[x.maker() as usize] = own.ks.iter().map(|&k| k as u32).collect();
        }
        let (drafters, sizes): (Vec<_>, Vec<_>) = draft.into_iter().unzip();
        let (draft, block) = Drafter::parts(sizes);
        let watched = tapping.as_ref().and_then(|t| t.plan.as_ref()).is_some_and(DirectPlan::observes_lanes);
        let extra = Extra { soft: images.map(|(_, z)| z), draft, block, suppress, steer: steer.clone(), watched };
        let encoder = images.map(|(v, _)| Encoder::load(store, v)).transpose()?;
        let planned = Layout::plan(d, ctx, &extra)?;
        let arena = planned.total().next_multiple_of(4096);
        let config = crate::engine::direct_owner::stock_config_with(arena.checked_add(beside).ok_or("HBM size overflow")?, more_commands)?;
        live.set_phase("loading", "opening Gemma 4 Direct");
        let arcs = VerifiedArcs::default();
        let mut session = match &tapping {
            Some(t) => stock::open(t.profile, config.hbm_bytes, &[stock::whole_arena(more_commands > 0)?], lease, &arcs)?,
            None => crate::engine::direct_hbm::on_its_card(DagSession::open_stock_sram(config)?)?,
        };
        let opened = (|| -> Result<(ResidentBuffer, Layout, Option<(ResidentBuffer, LaneLayout)>, Option<LaneStage>, (Programs, Lister), (usize, usize), (Option<Taps>, Option<LaneTaps>), Option<crate::engine::direct_steer::SteerRuntime>, Option<DirectVit>, Option<DirectAudio>)> {
            lease.verify()?;
            if std::thread::available_parallelism().map_or(false, |n| n.get() >= 3) {
                let _ = session.set_completion_spin_limit(std::time::Duration::from_millis(10));
            }
            crate::engine::direct_trace::configure_sob_audit(&mut session)?;
            session.install_h6(&coeffs)?;
            let hbm = session.alloc_hbm_aligned(arena, 4096)?;
            let layout = Layout::build(d, ctx, &extra, hbm.address(), hbm.bytes())?;
            if layout.total() != planned.total() {
                return Err(format!("Gemma 4 Direct layout of {} bytes differs from its plan of {}", layout.total(), planned.total()).into());
            }
            let layout = match Layout::unit_bytes(d) {
                0 => layout,
                _ if std::env::var("GAUDIUM_G4_UNITS").is_ok_and(|v| v == "0") => layout,
                n => layout.with_units(session.alloc_sram_aligned(n, 128)?.span())?,
            };
            let lanes = match lanes {
                Some((n, kept)) => {
                    let bytes = LaneLayout::plan(&layout, n, kept)?.bytes.total();
                    let own = session.alloc_hbm_aligned(bytes, 4096)?;
                    Some((own, LaneLayout::build(&layout, n, kept, own.address(), own.bytes())?))
                }
                None => None,
            };
            // Programs first: a layout or binding error surfaces before the weights move. Those of the
            // encoders come before the load's spare ones, which take what command pages are left.
            let vit = match tower {
                Some(tower) => {
                    live.set_phase("loading", "preparing the Gemma 4 Direct vision tower");
                    lease.before_program()?;
                    let free = session.free_command_pages();
                    let vit = DirectVit::open(&mut session, kernels_dir, tower)?;
                    eprintln!("[g4-direct] vision tower: {} command pages", free - session.free_command_pages());
                    Some(vit)
                }
                None => None,
            };
            let hearing = match hearing {
                Some(tower) => {
                    live.set_phase("loading", "preparing the Gemma 4 Direct audio encoder");
                    lease.before_program()?;
                    let free = session.free_command_pages();
                    let encoder = DirectAudio::open(&mut session, kernels_dir, tower)?;
                    eprintln!("[g4-direct] audio encoder: {} command pages", free - session.free_command_pages());
                    Some(encoder)
                }
                None => None,
            };
            let staged = texts.stage(&mut session)?;
            let steer_kernel = steer_text.as_ref().map(|t| t.stage(&mut session)).transpose()?;
            let kernels = Kernels::card(staged);
            // (before the load's spare programs too)
            let own = std::iter::once((hbm, &layout));
            let rounds = lanes.iter().flat_map(|(own, l)| std::iter::once(&l.plain).chain(&l.drafted).map(|r| (*own, &r.step)));
            let launches: Vec<_> = own.chain(rounds).map(|(hbm, l)| (hbm, l.capped, l.lists)).collect();
            let lister = Lister::build(&mut session, kernels_dir, u32::try_from(layout.d.vocab)?, &launches)?;
            let emit = Emit::new(&kernels, &layout).with_steer(steer_kernel.as_ref());
            let t1 = Instant::now();
            let phase = |what: &str| live.set_phase("loading", what);
            let mut stage = None;
            let mut copies = |s: &mut DagSession| -> Result<()> {
                if let Some((own, l)) = &lanes {
                    stage = Some(batch::prepare_stage(s, &layout, l, [hbm.span(), own.span()])?);
                }
                Ok(())
            };
            let progs = build_programs(&emit, &ks, lanes.as_ref().map(|l| &l.1), &phase, &mut OnCard { session: &mut session, emit: &emit, made: 0, copies: &mut copies })?;
            let fp = session.command_footprint();
            let pages = (fp.command_pages, session.free_command_pages());
            eprintln!(
                "[g4-direct] programs ready in {:.1} s: ctx {ctx}, chunks {}, cmd_pages {}, free_pages {}, kernel_windows {}; {}",
                t1.elapsed().as_secs_f64(),
                layout.chunks(),
                pages.0,
                pages.1,
                fp.kernel_windows,
                progs.told()
            );
            let taps = match tapping.and_then(|t| t.plan) {
                Some(plan) => {
                    lease.before_program()?;
                    let widths = super::draft::step_rows(&ks);
                    match &lanes {
                        Some((own, l)) => (None, Some(super::taps::bind_lanes(plan, &layout, &widths, hbm, (*own, l), model_dir, &mut session, &arcs)?)),
                        None => (Some(super::taps::bind(plan, &layout, &widths, hbm, model_dir, &mut session, &arcs)?), None),
                    }
                }
                None => (None, None),
            };
            let pk = Gemma4Packer::new(store, spec, d);
            let t0 = Instant::now();
            if drafters.len() != files.drafters.len() {
                return Err("the drafters' files are not those of the load".into());
            }
            files.unchanged()?;
            let kn = d.src_g.filter(|_| d.kv8 && layout.draft.is_some()).map(|l| pk.pack_weight(&format!("L{l}_kn_w"))).transpose()?;
            fp8.inspect(|files| files.label());
            Card { session: &mut session, buffers: &[hbm], lease: Some(lease), live }.load(|link| {
                link.pool(|pool| {
                    load_weights(pool, &layout, &pk, fp8, live)?;
                    drafters.iter().zip(&files.drafters).try_for_each(|(own, store)| match &own.drafter {
                        G4Drafter::Assist(a) => super::draft::load(pool, &layout, a, store, kn.as_deref(), live),
                        G4Drafter::DFlash(_) => super::block::load(pool, &layout, store, live),
                    })
                })
            })?;
            if let (Some(vit), Some((v, _))) = (&vit, &images) {
                live.set_phase("loading", "uploading the Gemma 4 Direct vision tower");
                lease.before_program()?;
                super::image::load_tower(vit, &mut session, store, v)?;
            }
            if let Some(encoder) = &hearing {
                live.set_phase("loading", "uploading the Gemma 4 Direct audio encoder");
                lease.before_program()?;
                encoder.load(&mut session, store)?;
            }
            live.set_phase("loading", "clearing Gemma 4 Direct caches");
            let sram = session.alloc_sram_aligned(ZERO_TILE, 128)?;
            let state = state_span(&layout, hbm.span())?;
            lease.before_program()?;
            zero_spans(&mut session, sram, std::iter::once(state).chain(lanes.as_ref().map(|l| l.0.span())))?;
            let steer_rt = match (steer, layout.steer) {
                (Some(mut plan), Some(st)) => {
                    // Staging's own SteerSpans has 1 dose cell; multi-lane dose cells live in `lanes`.
                    plan.lanes = 1;
                    Some(crate::engine::direct_steer::SteerRuntime::new(&mut session, hbm, plan, st.spans)?)
                }
                _ => None,
            };
            eprintln!(
                "[g4-direct] weights {} B, RoPE {} B uploaded and {} B of state cleared in {:.1} s",
                layout.bytes.weights,
                layout.bytes.rope,
                state.bytes(),
                t0.elapsed().as_secs_f64()
            );
            #[cfg(feature = "rapid-family")]
            if let Some(out) = retain {
                *out = Some((kernels, sram));
            }
            Ok((hbm, layout, lanes, stage, (progs, lister), pages, taps, steer_rt, vit, hearing))
        })();
        match opened {
            Ok((hbm, layout, lanes, stage, (progs, lister), pages, (taps, lane_taps), steer, vit, hearing)) => Ok(Self { session, hbm, layout, lanes, stage, progs: Some(progs), lister, taps, lane_taps, steer, encoder, vit, hearing, ext_set: [false; 2], last_prompt_tiles: ([(0, 0); 2], 0), short_tiles: true, pages }),
            Err(e) => {
                let why = crate::engine::direct_refusal::settled(e.to_string(), &mut session);
                Err(crate::engine::direct_owner::load_failed(why, session.close()).into())
            }
        }
    }

    /// Begins steering for a new request on lane 0 and returns its optional prefix-cache mark.
    pub(super) fn steer_begin(&mut self, dose: f32, has_media: bool) -> std::result::Result<Option<crate::engine::shared::prefix_cache::ImageId>, String> {
        let Some(rt) = self.steer.as_mut() else {
            return Ok(None);
        };
        rt.begin_request(&mut self.session, 0, dose, has_media)
    }

    /// Updates lane 0's dose between drained steps. Returns `true` if the dose changed.
    pub(super) fn steer_update(&mut self, dose: f32) -> std::result::Result<bool, String> {
        let Some(rt) = self.steer.as_mut() else {
            return Ok(false);
        };
        rt.update_dose(&mut self.session, 0, dose)
    }

    /// Whether the active request experienced a mid-request dose change.
    pub(super) fn steer_is_dirty(&self) -> bool {
        self.steer.as_ref().is_some_and(|rt| rt.is_dirty(0))
    }

    /// Digest of the loaded steering patch (`None` when `--steer` is off).
    pub(super) fn steer_digest(&self) -> Option<[u64; 2]> {
        self.steer.as_ref().map(|rt| rt.plan.digest)
    }

    /// Writes `lane`'s quantized steering dose to both the plain-round cell and (when drafting)
    /// all `each` drafted-round cells, returning the canonical dose and optional prefix mark.
    pub(super) fn steer_set_lane(&mut self, lane: usize, dose: f32) -> std::result::Result<(f32, Option<crate::engine::shared::prefix_cache::ImageId>), String> {
        let Some(rt) = &self.steer else {
            return Ok((0.0, None));
        };
        let Some(ls) = self.lanes.as_ref().and_then(|(_, l)| l.steer) else {
            return Err("Gemma 4 multi-lane steering buffers missing".into());
        };
        if lane >= ls.lanes as usize {
            return Err(format!("steering lane {lane} out of range ({})", ls.lanes));
        }
        let fixed = crate::steer::dose_fixed(f64::from(dose));
        let clean = crate::steer::dose_real(fixed);
        let mark = crate::engine::direct_steer::fixed_dose_mark(&rt.plan, clean);
        let cell = crate::engine::direct_steer::dose_cell_bytes(clean);
        let plain_span = ls
            .plain_doses
            .subspan(lane as u64 * crate::engine::direct_steer::DOSE_CELL_BYTES, crate::engine::direct_steer::DOSE_CELL_BYTES)
            .map_err(|e| e.to_string())?;
        self.put_bytes(plain_span, &cell).map_err(|e| e.to_string())?;
        if let Some(drafted) = ls.drafted_doses {
            let each = ls.each as usize;
            let mut repeated = Vec::with_capacity(each * cell.len());
            for _ in 0..each {
                repeated.extend_from_slice(&cell);
            }
            let span = drafted
                .subspan(
                    lane as u64 * u64::from(ls.each) * crate::engine::direct_steer::DOSE_CELL_BYTES,
                    repeated.len() as u64,
                )
                .map_err(|e| e.to_string())?;
            self.put_bytes(span, &repeated).map_err(|e| e.to_string())?;
        }
        Ok((clean, mark))
    }

    /// Mirrors the active lane's dose into staging's 1-lane dose cell before a prompt tile.
    pub(super) fn steer_prepare_prefill(&mut self, dose: f32) -> std::result::Result<(), String> {
        let Some(rt) = self.steer.as_mut() else {
            return Ok(());
        };
        let _ = rt.update_dose(&mut self.session, 0, dose)?;
        Ok(())
    }

    /// Validates that `vrow` of a prompt of length `prompt_len` can be read for `Mode::Auto` on
    /// this Gemma 4 load before any device work begins (shared-KV tail layers only execute the
    /// final prompt row during `finish()`, so `back > 0` on a tail layer must be refused cleanly
    /// per request without affecting sibling lanes).
    // TODO(proof #1217): a shared-KV tail layer rejects `vrow + 1 != prompt_len` before
    // any device work so one invalid request never faults a multi-lane session.
    pub(super) fn check_auto_verdict_row_for(
        layer: usize,
        prompt_layers: usize,
        prompt_len: usize,
        vrow: usize,
    ) -> std::result::Result<(), String> {
        if layer >= prompt_layers && vrow + 1 != prompt_len {
            return Err(format!(
                "Gemma 4 auto steering reading at row {vrow} of {prompt_len} on shared-KV tail layer {layer} (prompt tiles stop at layer {prompt_layers}) is unsupported"
            ));
        }
        Ok(())
    }

    pub(super) fn check_auto_verdict_row(&self, prompt_len: usize, vrow: usize) -> std::result::Result<(), String> {
        if let Some(st) = self.layout.steer {
            Self::check_auto_verdict_row_for(st.layer, plan::prompt_layers(&self.layout.d), prompt_len, vrow)?;
        }
        Ok(())
    }

    /// Reads the single unsteered BF16 residual row at `vrow` from the most recent `prompt_tiles`
    /// execution. For layers below `prompt_layers` reads `tile_x[slot]`; for shared-KV tail layers
    /// reads row 0 of `step[layer].x[1]` (which runs for the final prompt row during `finish()`).
    pub(super) fn steer_read_prompt_row(&mut self, vrow: usize) -> std::result::Result<Vec<u8>, String> {
        let st = self.layout.steer.ok_or("Gemma 4 steering layout missing")?;
        let hp = self.layout.dec.hp as usize;
        let row_bytes = (hp * 2) as u64;
        let pl = plan::prompt_layers(&self.layout.d);
        if st.layer < pl {
            let (tiles, _) = self.last_prompt_tiles;
            for (slot, &(start, end)) in tiles.iter().enumerate() {
                if start < end && start <= vrow && vrow < end {
                    let off = ((vrow - start) as u64) * row_bytes;
                    let span = st.tile_x[slot].subspan(off, row_bytes).map_err(|e| e.to_string())?;
                    return self.read(span, row_bytes).map_err(|e| e.to_string());
                }
            }
            return Err(format!(
                "Gemma 4 auto steering row {vrow} not in last prompt tiles {tiles:?}"
            ));
        }
        let (_, prompt_len) = self.last_prompt_tiles;
        Self::check_auto_verdict_row_for(st.layer, pl, prompt_len, vrow)?;
        let span = self.layout.step[st.layer].x[1].subspan(0, row_bytes).map_err(|e| e.to_string())?;
        self.read(span, row_bytes).map_err(|e| e.to_string())
    }

    /// Evaluates the `Mode::Auto` prompt-boundary verdict on `vrow` for 1-lane Gemma 4.
    /// If armed with a non-zero dose, writes `verdict.dose` to lane 0's dose cell and returns
    /// `(verdict, fixed_dose_mark)`.
    pub(super) fn steer_eval_auto_1l(
        &mut self,
        reading: Option<usize>,
        vrow: usize,
    ) -> std::result::Result<(crate::engine::direct_steer::AutoVerdict, Option<crate::engine::shared::prefix_cache::ImageId>), String> {
        let row = self.steer_read_prompt_row(vrow)?;
        let rt = self.steer.as_mut().ok_or("Gemma 4 steering runtime missing")?;
        rt.eval_auto_verdict(&mut self.session, 0, reading, &row)
    }

    /// Evaluates the `Mode::Auto` prompt-boundary verdict on `vrow` for multi-lane Gemma 4.
    /// If armed with a non-zero dose, writes `verdict.dose` to `lane`'s plain+drafted cells and
    /// returns `(verdict, clean_dose, fixed_dose_mark)`.
    pub(super) fn steer_eval_auto_lane(
        &mut self,
        lane: usize,
        reading: Option<usize>,
        vrow: usize,
    ) -> std::result::Result<(crate::engine::direct_steer::AutoVerdict, f32, Option<crate::engine::shared::prefix_cache::ImageId>), String> {
        let row = self.steer_read_prompt_row(vrow)?;
        let verdict = {
            let rt = self.steer.as_ref().ok_or("Gemma 4 steering runtime missing")?;
            crate::engine::direct_steer::eval_prompt_verdict(&rt.plan.steering.patch, reading, &row)?
        };
        if verdict.armed && verdict.dose != 0.0 {
            let (clean, mark) = self.steer_set_lane(lane, verdict.dose)?;
            Ok((verdict, clean, mark))
        } else {
            Ok((verdict, 0.0, None))
        }
    }

    /// Diagnostic check (`GAUDIUM_STEER_VERIFY=1`) for a multi-lane `plain` or `drafted` round.
    pub(super) fn verify_steer_round(&mut self, drafted: bool, lane_doses: &[f32]) -> std::result::Result<(), String> {
        let Some(rt) = &self.steer else {
            return Ok(());
        };
        if !rt.verify_enabled() {
            return Ok(());
        }
        let (rows, each, pre_span, post_span) = {
            let Some((_, l)) = &self.lanes else {
                return Ok(());
            };
            let r = if drafted { l.drafted.as_ref() } else { Some(&l.plain) };
            let Some(r) = r else { return Ok(()) };
            let Some(st) = r.step.steer else { return Ok(()) };
            (r.step.rows as usize, r.each as usize, r.step.step[st.layer].x[1], st.step_out)
        };
        let hp = self.layout.dec.hp as usize;
        let mut r_pad = vec![0.0f32; hp];
        let dir = &rt.plan.steering.patch.layers[rt.plan.steering.patch.trigger].dir.direction;
        r_pad[..dir.len()].copy_from_slice(dir);
        let bytes = (hp * 2 * rows) as u64;
        let x_bytes = self.read(pre_span, bytes).map_err(|e| e.to_string())?;
        let y_bytes = self.read(post_span, bytes).map_err(|e| e.to_string())?;
        let mut row_doses = Vec::with_capacity(rows);
        for &d in lane_doses {
            for _ in 0..each {
                row_doses.push(d);
            }
        }
        crate::engine::direct_steer::verify_rows_exact("g4-batch", &x_bytes, &y_bytes, hp, &r_pad, &row_doses)
    }

    /// Diagnostic check (`GAUDIUM_STEER_VERIFY=1`) for a single-lane `alone` step of `rows` rows.
    pub(super) fn verify_steer_alone(&mut self, rows: u32, dose: f32) -> std::result::Result<(), String> {
        let (Some(rt), Some(st)) = (&self.steer, self.layout.steer) else {
            return Ok(());
        };
        if !rt.verify_enabled() {
            return Ok(());
        }
        let hp = self.layout.dec.hp as usize;
        let mut r_pad = vec![0.0f32; hp];
        let dir = &rt.plan.steering.patch.layers[rt.plan.steering.patch.trigger].dir.direction;
        r_pad[..dir.len()].copy_from_slice(dir);
        let bytes = (hp * 2 * rows as usize) as u64;
        let x_bytes = self.read(self.layout.step[st.layer].x[1], bytes).map_err(|e| e.to_string())?;
        let y_bytes = self.read(st.step_out, bytes).map_err(|e| e.to_string())?;
        let doses = vec![dose; rows as usize];
        crate::engine::direct_steer::verify_rows_exact("g4-batch-alone", &x_bytes, &y_bytes, hp, &r_pad, &doses)
    }

    /// Diagnostic check (`GAUDIUM_STEER_VERIFY=1`): reads back pre- and post-steer residual rows
    /// of the last drained decode step (`rows` rows) and checks bit-exact parity against the host
    /// arithmetic reference `direct_steer::reference_bf16_row`.
    pub(super) fn verify_steer_step(&mut self, rows: u32) -> std::result::Result<(), String> {
        let (Some(rt), Some(st)) = (&self.steer, self.layout.steer) else {
            return Ok(());
        };
        if !rt.verify_enabled() {
            return Ok(());
        }
        let hp = self.layout.dec.hp as usize;
        let dose = rt.current_dose(0);
        let bytes = (hp * 2 * rows as usize) as u64;
        let x_bytes = self.read(self.layout.step[st.layer].x[1], bytes).map_err(|e| e.to_string())?;
        let y_bytes = self.read(st.step_out, bytes).map_err(|e| e.to_string())?;
        let rt = self.steer.as_ref().unwrap();
        let dir = &rt.plan.steering.patch.layers[rt.plan.steering.patch.trigger].dir.direction;
        let doses = vec![dose; rows as usize];
        crate::engine::direct_steer::verify_rows_exact("g4-direct", &x_bytes, &y_bytes, hp, dir, &doses)?;
        crate::log_behind!("[g4-direct] steer verify: layer={} rows={} dose={:.4} mismatches=0", st.layer, rows, dose);
        Ok(())
    }

    pub(super) fn put_words(&mut self, span: Span, words: &[u32]) -> Result<()> {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        if bytes.len() as u64 > span.bytes() {
            return Err("words beyond their buffer".into());
        }
        self.put_bytes(span, &bytes)
    }

    /// Where `span` lies: in the load's own buffer, or in that of its lanes.
    // TODO(proof #1217): the buffer returned holds the first byte of the span.
    fn place(&self, span: Span) -> (ResidentBuffer, u64) {
        match &self.lanes {
            Some((hbm, l)) if (l.base..l.base + l.bytes.total()).contains(&span.address()) => (*hbm, span.address() - l.base),
            _ => (self.hbm, self.layout.offset(span)),
        }
    }

    pub(super) fn put_bytes(&mut self, span: Span, bytes: &[u8]) -> Result<()> {
        let (hbm, at) = self.place(span);
        Ok(self.session.upload_range(hbm, at, bytes)?)
    }

    /// Writes the token the next step embeds.
    pub(crate) fn set_token(&mut self, id: u32) -> Result<()> {
        self.put_words(self.layout.tile[0].flow.ids, &[id])
    }

    /// The token the last readout chose.
    pub(crate) fn token(&mut self) -> Result<u32> {
        let at = self.layout.offset(self.layout.tile[0].flow.ids);
        let b = self.session.download_range(self.hbm, at, 4)?;
        Ok(u32::from_le_bytes(b[..4].try_into()?))
    }

    /// The soft-capped logits of row `row` of the last readout, bf16.
    pub(crate) fn logits(&mut self, row: u32) -> Result<Vec<u8>> {
        let bytes = self.layout.d.vocab * 2;
        let of = self.layout.capped.subspan(u64::from(row) * bytes, bytes)?;
        self.read(of, bytes)
    }

    /// Bytes of `span` as the card holds them.
    pub(crate) fn read(&mut self, span: Span, bytes: u64) -> Result<Vec<u8>> {
        let (hbm, at) = self.place(span);
        Ok(self.session.download_range(hbm, at, bytes)?)
    }

    /// Runs a prompt from position 0 and its readout: the first token is then in `ids[0]`. Tiles
    /// run two at a time where `paired`.
    pub(crate) fn prefill(&mut self, ids: &[u32], paired: bool, lease: &Lease) -> Result<Prefill> {
        let t0 = Instant::now();
        let mut at = 0;
        while at < ids.len().max(1) {
            at = self.prompt_tiles(ids, &Placed::default(), at, paired, lease)?;
        }
        Ok(Prefill { tiles: ids.len().div_ceil(TILE as usize) as u32, ms: t0.elapsed().as_secs_f64() * 1e3 })
    }

    /// The rows of the shorter tile that holds the cut `c`, which has no rows that see both ways: a
    /// shorter tile's attention is as text's.
    fn shorter(&self, c: &Cut, media: &Placed) -> Option<u32> {
        let causal = self.short_tiles && c.parts(&media.blocks).is_empty();
        let pr = self.progs.as_ref().filter(|_| causal)?;
        Some(pr.short((c.end - c.start) as u32, (c.end - 1) / CHUNK as usize + 1)?.rows)
    }

    /// One submission of a prompt: the tile at row `at`, or two tiles where `paired` and more than
    /// one is left. The one that ends the prompt runs its readout. Returns the rows done.
    // TODO(proof #1217): the tiles cover every prompt position once, in order, and the
    // readout takes the last one's row from the buffers its tile used.
    pub(super) fn prompt_tiles(&mut self, ids: &[u32], media: &Placed, at: usize, paired: bool, lease: &Lease) -> Result<usize> {
        let (n, ctx) = (ids.len(), self.layout.ctx as usize);
        if at >= n || n > ctx {
            return Err(format!("row {at} of a {n}-token prompt in a {ctx}-position load").into());
        }
        let plan = self.progs.as_ref().ok_or("Gemma 4 Direct programs were released")?.schedule;
        let tiles = submission(plan, at, n, paired, &media.blocks, |c| self.shorter(c, media).is_some())
            .ok_or("no Gemma 4 prompt tile for an admitted row")?;
        let done = tiles.last().end;
        let readout = tiles.readout(n);
        let short = if tiles.second.is_none() { self.shorter(&tiles.first, media) } else { None };
        let mut chunks = [0; 2];
        let mut rows = [vec![], vec![]];
        let mut tile_ranges = [(0usize, 0usize); 2];
        for (slot, c) in std::iter::once(tiles.first).chain(tiles.second).enumerate() {
            tile_ranges[slot] = (c.start, c.end);
            let flow = self.layout.tile[slot].flow;
            self.put_words(flow.ids, &c.words(ids, &media.spans, self.layout.d.pad))?;
            self.put_words(flow.cursor, &[c.start as u32])?;
            rows[slot] = c.parts(&media.spans);
            let both_ways = !c.parts(&media.blocks).is_empty();
            if let Some(ext) = flow.ext.filter(|_| self.ext_set[slot] || both_ways) {
                self.put_words(ext, &c.ext(&media.blocks))?;
                self.ext_set[slot] = both_ways;
            }
            chunks[slot] = (c.end - 1) / CHUNK as usize + 1;
            self.put_words(self.layout.sel, &[c.last_row() as u32])?;
        }
        let nch = &chunks[..1 + usize::from(tiles.second.is_some())];
        let last = done - 1;
        if let (Some(tail), Some((_, row))) = (self.layout.tail, readout) {
            let row = row as u32;
            // The last row's step reads its own cursor, and its per-layer inputs out of the tile's.
            let sel: Vec<u32> = (0..self.layout.d.n_layers as u32).map(|l| l * short.unwrap_or(TILE) + row).collect();
            self.put_words(tail.sel, &sel)?;
            self.put_words(self.layout.step[0].flow.cursor, &[last as u32])?;
            if let Some(taps) = &self.taps {
                taps.rewrite();
            }
        }
        let placed = [!rows[0].is_empty(), !rows[1].is_empty()];
        self.place_media(media, &rows, lease)?;
        lease.before_program()?;
        let Self { session, progs, .. } = &mut *self;
        let pr = progs.as_ref().ok_or("Gemma 4 Direct programs were released")?;
        let short = short.and_then(|_| pr.short(tiles.first.last_row() as u32 + 1, nch[0]));
        let mut seq = match short {
            Some(s) => pr.short_prompt(s, nch[0], placed[0])?,
            None => pr.prompt(nch, placed)?,
        };
        if let Some((slot, _)) = readout {
            seq.extend(pr.finish(slot, short, last as u32)?);
        }
        #[cfg(feature = "rapid-family")]
        if crate::engine::rapid_family::rows() > 1 { crate::engine::rapid_family::submitted(&seq); }
        crate::engine::direct_trace::run_marked(session, &seq, true, "Gemma 4 prompt")?;
        self.last_prompt_tiles = (tile_ranges, n);
        Ok(done)
    }

    /// What [`Self::observe`] runs beside the load's own programs: the first layer's input alone, over
    /// which that layer's program writes the next one's, and for each chunk count of `d`'s context
    /// every layer the load's tiles leave out.
    // TODO(proof #1217): the programs behind the first are one for each layer left out, in
    // order, chunk count after chunk count.
    pub(super) fn observers(d: &G4Dims, chunks: u32) -> Vec<(String, Builder<'static>)> {
        let mut out: Vec<(String, Builder<'static>)> = vec![("first layer input".into(), Box::new(|e, p, b| e.embed(p, b, 0, &e.l.tile[0], TILE)))];
        for nch in 1..=chunks {
            out.extend((plan::prompt_layers(d)..d.n_layers).map(|layer| -> (String, Builder<'static>) {
                (format!("whole tile layer {layer} over {nch} chunks"), Box::new(move |e, p, b| e.whole_layer(p, b, layer, nch)))
            }));
        }
        out
    }

    /// Reads the tile of prompt tokens `ids` at position `at` and folds what each layer's matrices
    /// multiply into `cal`: its input `h`, attention output `core`, MLP input `h2` and product `m`.
    /// `own` are the programs of [`Self::observers`].
    // TODO(proof #1217): each site is read between the program that writes it and the
    // next one that does, and only the rows that hold prompt tokens.
    pub(super) fn observe(&mut self, ids: &[u32], at: usize, own: &[PreparedDag], lease: &Lease, cal: &Calibration) -> Result<()> {
        if self.layout.d.fp8 {
            return Err("activation scales are measured with BF16 matrices".into());
        }
        if ids.is_empty() || ids.len() > TILE as usize || at % TILE as usize != 0 || at + ids.len() > self.layout.ctx as usize {
            return Err(format!("a tile of {} tokens at {at} in a {}-position load", ids.len(), self.layout.ctx).into());
        }
        let d = self.layout.d.clone();
        let a = self.layout.tile[0];
        let site = |layer: usize, what: &str, width: u64, span: Span| Site { name: format!("L{layer}_{what}"), width, span };
        let sites = |layer: usize| {
            let (_, dh) = d.heads(d.is_global(layer));
            let mut all = vec![site(layer, "core", d.nh * dh, a.core), site(layer, "h2", d.hid, a.h2), site(layer, "m", d.layer_inter(layer), a.m)];
            if layer + 1 < d.n_layers {
                all.push(site(layer + 1, "h", d.hid, a.h));
            }
            all
        };
        self.inputs(ids, at as u32)?;
        let nch = (at + ids.len() - 1) / CHUNK as usize + 1;
        let (embed, behind) = own.split_first().ok_or("a calibration without its programs")?;
        lease.before_program()?;
        self.session.run_sequence(&[embed])?;
        cal.fold(&mut self.session, self.hbm, &[site(0, "h", d.hid, a.h)], ids.len())?;
        for (i, u) in units(&d).iter().enumerate() {
            lease.before_program()?;
            let pr = self.progs.as_ref().ok_or("Gemma 4 Direct programs were released")?;
            let mut seq = vec![pr.tile.get(i).ok_or("a tile without its programs")?];
            if let Unit::Front { global, .. } = *u {
                seq.extend(pr.between[0].seq(global, nch)?);
            }
            self.session.run_sequence(&seq)?;
            if let Unit::Sliding { layer } | Unit::Tail { layer } = *u {
                cal.fold(&mut self.session, self.hbm, &sites(layer), ids.len())?;
            }
        }
        let layers = plan::prompt_layers(&d)..d.n_layers;
        for (layer, program) in layers.clone().zip(behind.iter().skip((nch - 1) * layers.len())) {
            lease.before_program()?;
            self.session.run_sequence(&[program])?;
            cal.fold(&mut self.session, self.hbm, &sites(layer), ids.len())?;
        }
        Ok(())
    }

    /// The embedding rows of the tiles that hold rows of images or clips, with the soft tokens in
    /// their places (`rows[slot]`: [`super::image::Cut::parts`]).
    // TODO(proof #1217): a soft token lands on its own row of a tile whose embedding rows
    // are written, before a program reads them.
    fn place_media(&mut self, media: &Placed, rows: &[Vec<[usize; 4]>; 2], lease: &Lease) -> Result<()> {
        if rows.iter().all(Vec::is_empty) {
            return Ok(());
        }
        lease.before_program()?;
        let Self { session, progs, .. } = &mut *self;
        let gather = &progs.as_ref().ok_or("Gemma 4 Direct programs were released")?.images()?.gather;
        let seq: Vec<&PreparedDag> = gather.iter().zip(rows).filter(|(_, r)| !r.is_empty()).map(|(p, _)| p).collect();
        crate::engine::direct_trace::run_marked(session, &seq, true, "Gemma 4 media rows")?;
        let width = self.layout.hp as usize;
        for (slot, rows) in rows.iter().enumerate() {
            let x = self.layout.tile[slot].flow.x[0];
            for &[row, item, from, count] in rows {
                let soft = media.rows.get(item).and_then(Option::as_ref).ok_or_else(|| format!("image or clip {item} of the prompt was not encoded"))?;
                let soft = soft.get(from * width..(from + count) * width).ok_or("rows past the end of their image or clip")?;
                let bytes: Vec<u8> = soft.iter().flat_map(|v| v.to_le_bytes()).collect();
                let to = x.subspan((row * width * 2) as u64, bytes.len() as u64)?;
                self.session.upload_range(self.hbm, self.layout.offset(to), &bytes)?;
            }
        }
        Ok(())
    }

    /// The soft tokens of every one of `images`.
    pub(super) fn encode_images(&mut self, images: &[&crate::vision::PreparedImage], lease: &Lease) -> Result<Vec<Vec<u16>>> {
        let soft = self.layout.soft.ok_or("this load takes no images")?;
        let encoder = self.encoder.take().ok_or("this load takes no images")?;
        let out = encoder.encode(self, &soft, images, lease);
        self.encoder = Some(encoder);
        out
    }

    /// The soft tokens of the first of `images`, as many as share their time on the card.
    pub(super) fn encode_first(&mut self, images: &[std::sync::Arc<crate::vision::PreparedImage>], lease: &Lease) -> Result<Vec<Vec<u16>>> {
        let soft = self.layout.soft.ok_or("this load takes no images")?;
        let encoder = self.encoder.as_ref().ok_or("this load takes no images")?;
        let first = encoder.first(self.vit.as_ref(), soft.size.rows() as usize, images)?;
        self.encode_images(&images[..first].iter().map(|im| &**im).collect::<Vec<_>>(), lease)
    }

    /// The soft tokens of one clip; `eps` is its norm's.
    pub(super) fn encode_clip(&mut self, eps: f32, clip: &crate::engine::direct_audio::Clip, lease: &Lease) -> Result<Vec<u16>> {
        if let Some(encoder) = &self.hearing {
            lease.before_program()?;
            return super::image::finite(encoder.run(&mut self.session, &clip.values)?);
        }
        let soft = self.layout.soft.ok_or("this load takes no audio")?;
        encode_clip(self, &soft, eps, clip, lease)
    }

    /// The projection of the leading normed rows `x` of a clip.
    pub(super) fn clip_project(&mut self, x: &[u16], lease: &Lease) -> Result<Vec<u16>> {
        self.soft_rows(x, |i| Ok(i.clip.as_ref().ok_or("this load takes no audio")?), lease)
    }

    /// The embedder's dense product of the leading normed rows `x`, for every row it holds.
    pub(super) fn soft_dense(&mut self, x: &[u16], lease: &Lease) -> Result<Vec<f32>> {
        let z = self.layout.soft.ok_or("this load takes no images")?;
        let z = z.dense.ok_or("this load's images go through a vision tower")?;
        let out = self.soft_product(x, z.x, z.sum, |i| Ok(i.dense.as_ref().ok_or("no image dense program")?), lease)?;
        Ok(out.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
    }

    /// The embedder's projection of the leading normed rows `x`.
    pub(super) fn soft_project(&mut self, x: &[u16], lease: &Lease) -> Result<Vec<u16>> {
        self.soft_rows(x, |i| Ok(&i.project), lease)
    }

    /// One of the products that end in soft tokens.
    fn soft_rows(&mut self, x: &[u16], which: impl Fn(&ImagePrograms<PreparedDag>) -> Result<&PreparedDag>, lease: &Lease) -> Result<Vec<u16>> {
        let z = self.layout.soft.ok_or("this load takes no images")?;
        let out = self.soft_product(x, z.n, z.out, which, lease)?;
        Ok(out.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect())
    }

    fn soft_product(&mut self, x: &[u16], from: Span, to: Span, which: impl Fn(&ImagePrograms<PreparedDag>) -> Result<&PreparedDag>, lease: &Lease) -> Result<Vec<u8>> {
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (at, out) = (self.layout.offset(from.subspan(0, bytes.len() as u64)?), self.layout.offset(to));
        self.session.upload_range(self.hbm, at, &bytes)?;
        lease.before_program()?;
        let Self { session, progs, .. } = &mut *self;
        let images = progs.as_ref().ok_or("Gemma 4 Direct programs were released")?.images()?;
        crate::engine::direct_trace::run_marked(session, &[which(images)?], true, "Gemma 4 media")?;
        Ok(self.session.download_range(self.hbm, out, to.bytes())?)
    }

    /// One decode step of the token in `ids[0]` at `pos`: the next token lands in `ids[0]` and
    /// its logits in the readout buffers.
    pub(crate) fn step(&mut self, pos: u32, lease: &Lease) -> Result<()> {
        if pos >= self.layout.ctx {
            return Err(format!("decode position {pos} beyond the {}-position load", self.layout.ctx).into());
        }
        if let Some(taps) = &self.taps {
            taps.rewrite();
        }
        self.put_words(self.layout.step[0].flow.cursor, &[pos])?;
        lease.before_program()?;
        let Self { session, progs, taps, .. } = &mut *self;
        let pr = progs.as_ref().ok_or("Gemma 4 Direct programs were released")?;
        let seq: Vec<&PreparedDag> = pr.steps.plain.serving(chunks_of(pos)).ok_or("a step past the widest programs")?.1.iter().collect();
        #[cfg(feature = "rapid-family")]
        crate::engine::rapid_family::submitted(&seq);
        submit(session, taps, &seq, 0, "Gemma 4 step")?;
        self.committed(pos, STEP_ROWS, STEP_ROWS)
    }

    /// The step of `width` rows at `pos` is over and its first `rows` rows stay: the readers take
    /// them before the next step writes over them.
    pub(super) fn committed(&mut self, pos: u32, width: u32, rows: u32) -> Result<()> {
        let Some(taps) = &mut self.taps else { return Ok(()) };
        let step = Step { lane: 0, pos: pos as usize, width, committed: rows as usize, odd: false };
        Ok(taps.step(&mut self.session, step)?)
    }

    /// A request starts on a prompt of `prompt` rows; `tap` receives its readouts, if it asked.
    pub(crate) fn tap_begin(&mut self, tap: Option<InsightTap>, prompt: usize) -> Result<()> {
        if let Some(taps) = &mut self.taps {
            // The key summaries are made anew: kept rows may have come back from a parking slot.
            taps.begin(0, tap, Default::default())?;
            taps.run(prompt);
        }
        Ok(())
    }

    /// The prompt is in the caches, `reused` rows of it from an earlier one, and its first reply
    /// token is chosen.
    pub(crate) fn tap_prefilled(&mut self, prompt: usize, reused: u64) {
        if let Some(taps) = &mut self.taps {
            taps.prefilled(prompt, reused);
        }
    }

    /// The request ended, however it ended: its last readouts are published.
    pub(crate) fn tap_end(&mut self) -> Result<()> {
        Ok(self.taps.as_mut().map_or(Ok(()), Taps::end)?)
    }

    /// Programs for a check, built on this load's buffers with one more staging of the kernels.
    pub(crate) fn probes(&mut self, kernels_dir: &Path, builders: Vec<(String, Builder<'_>)>) -> Result<Vec<(PreparedDag, Vec<String>)>> {
        let texts = TableTexts::load(&KERNELS, kernels_dir)?;
        let staged = texts.stage(&mut self.session)?;
        let kernels = Kernels::card(staged);
        let emit = Emit::new(&kernels, &self.layout);
        let mut out = Vec::with_capacity(builders.len());
        for (what, f) in builders {
            let mut labels = Vec::new();
            match prepare_named(&mut self.session, &emit, &what, |p, b| f(&emit, p, b), Some(&mut labels)) {
                Ok(d) => out.push((d, labels)),
                Err(e) => return super::check::finish_probes(Err(format!("prepare {what}: {e}").into()), out, |d| self.session.release(d)),
            }
        }
        Ok(out)
    }

    /// Runs prepared probe programs, then the load's chunk and merge programs named by index.
    pub(crate) fn run_probe(&mut self, seq: &[Probe<'_>], lease: &Lease) -> Result<()> {
        lease.before_program()?;
        let Self { session, progs, .. } = &mut *self;
        let pr = progs.as_ref().ok_or("Gemma 4 Direct programs were released")?;
        let v = seq.iter().map(|p| p.resolve(pr)).collect::<Result<Vec<_>>>()?;
        session.run_sequence(&v)?;
        Ok(())
    }

    /// Runs one probe program once with queue markers: its engine coverage and dispatches.
    pub(crate) fn trace(&mut self, p: &Probe<'_>, lease: &Lease) -> Result<(crate::engine::direct_trace::Split, Vec<crate::engine::direct_trace::Step>)> {
        lease.before_program()?;
        let Self { session, progs, .. } = &mut *self;
        let pr = progs.as_ref().ok_or("Gemma 4 Direct programs were released")?;
        crate::engine::direct_trace::capture(session, p.resolve(pr)?)
    }

    /// Writes the pass inputs of a probe: token ids, the first position, the readout row.
    pub(crate) fn inputs(&mut self, ids: &[u32], cursor: u32) -> Result<()> {
        let mut words = ids.to_vec();
        words.resize(TILE as usize, 0);
        self.put_words(self.layout.tile[0].flow.ids, &words)?;
        for flow in [self.layout.tile[0].flow, self.layout.step[0].flow] {
            self.put_words(flow.cursor, &[cursor])?;
        }
        Ok(())
    }

    pub(crate) fn release(&mut self, p: PreparedDag) -> Result<()> {
        Ok(self.session.release(p)?)
    }

    /// Releases every program and drains and closes the session, also behind a step that failed.
    pub(crate) fn close(mut self) -> Result<()> {
        // The readers settle before a program or the session is released.
        let taps = self.taps.take().map_or(Ok(()), |t| t.close(None));
        let lane_taps = self.lane_taps.take().map_or(Ok(()), LaneTaps::close);
        let encoders = self.vit.into_iter().flat_map(DirectVit::all).chain(self.hearing.into_iter().flat_map(DirectAudio::all));
        let programs = self.stage.into_iter().flat_map(LaneStage::all).chain(encoders).chain(self.progs.into_iter().flat_map(Programs::all));
        release_and_close([taps, lane_taps], self.session, programs, DagSession::release, DagSession::close)
    }
}

/// [`Prepare`] on the host: a program is its operation count, and `spare` more spare ones fit.
#[cfg(test)]
struct OnHost<'a, 'e> {
    emit: &'a Emit<'e>,
    data: &'a [Span],
    spare: usize,
}

#[cfg(test)]
impl Prepare for OnHost<'_, '_> {
    type P = usize;

    fn make(&mut self, what: &str, f: &mut Emitter<'_>) -> Result<usize> {
        let mut p = Prog::default();
        if let Err(e) = f(&mut p, Bind::Host(self.data)) {
            return Err(format!("{what}, {}: {e}", p.place()).into());
        }
        #[cfg(feature = "rapid-family")]
        let step = p.rapid_step;
        let nodes = p.finish(Bind::Host(self.data), &self.emit.reuse(), what)?;
        #[cfg(feature = "rapid-family")]
        let nodes = {
            let serving = nodes.as_ptr();
            let nodes = crate::engine::rapid_family::eager(nodes, step)?;
            assert_eq!(serving, nodes.as_ptr(), "control changed {what}");
            nodes
        };
        Ok(nodes.len())
    }

    fn spare(&mut self, what: &str, f: &mut Emitter<'_>) -> Result<Option<usize>> {
        if self.spare == 0 {
            return Ok(None);
        }
        self.spare -= 1;
        self.make(what, f).map(Some)
    }

    fn release(&mut self, v: Vec<usize>) -> Result<()> {
        self.spare += v.len();
        Ok(())
    }
}

/// Exercise launch contracts even on a host without compiled objects. An explicitly requested
/// directory must contain the complete, authenticated table.
#[cfg(test)]
pub(super) fn kernel_files() -> Option<TableTexts> {
    std::env::var_os("GAUDIUM_KERNELS").map(|dir| TableTexts::load(&KERNELS, std::path::Path::new(&dir)).unwrap())
}

/// Builds every program of a `ctx`-position load on the host, at a stand-in device address, as a
/// session would before preparing it: each launch passes its kernel's contract and the SDK's
/// binding, and each program the SDK's dataflow check. `files` are the table's kernel files if supplied.
/// `extra` are more programs to build the same way, and `spare` is how many spare
/// programs there is room for. Returns the operations of all.
#[cfg(test)]
pub(crate) fn host_check(d: &G4Dims, ctx: u32, beside: &Extra, lanes: Option<(u32, LaneKeep)>, files: Option<&TableTexts>, extra: Vec<(String, Builder<'_>)>, spare: usize) -> Result<usize> {
    const BASE: u64 = 0x1001_6000_0000_0000;
    let window = g2cf_exec::tpc::KERNEL_BYTES;
    let arena = Layout::plan(d, ctx, beside)?.total().next_multiple_of(4096);
    let mut layout = Layout::build(d, ctx, beside, BASE, arena)?;
    let mut data = vec![g2cf_exec::arena::Arena::hbm(BASE, arena)?.backing()];
    let units = Layout::unit_bytes(d);
    if units > 0 {
        let area = g2cf_exec::arena::Arena::sram(g2cf_exec::arena::SRAM_BYTES)?.persistent(units, 128)?;
        layout = layout.with_units(area)?;
        data.push(area);
    }
    let mut end = BASE + arena;
    let lanes = match lanes {
        Some((n, kept)) => {
            let bytes = LaneLayout::plan(&layout, n, kept)?.bytes.total();
            let own = LaneLayout::build(&layout, n, kept, end, bytes)?;
            data.push(g2cf_exec::arena::Arena::hbm(end, bytes)?.backing());
            end += bytes;
            Some(own)
        }
        None => None,
    };
    let text = g2cf_exec::arena::Arena::hbm(end.next_multiple_of(window), window)?.backing();
    let kernels = Kernels::host(files, &data, text)?;
    let emit = Emit::new(&kernels, &layout);
    let ks = asked(beside);
    let mut m = OnHost { emit: &emit, data: &data, spare };
    let progs = build_programs(&emit, &ks, lanes.as_ref(), &|_| {}, &mut m)?;
    // from three chunks on there is a run of two, which is a spare program
    if spare == usize::MAX && !progs.left.is_empty() || spare == 0 && layout.chunks() > 2 && progs.left.is_empty() {
        return Err(format!("room for {spare} spare programs, and {}", progs.left).into());
    }
    // whatever spare programs there are, every tile and every step has its programs
    for nch in 1..=layout.chunks() {
        progs.prompt(&[nch as usize, nch as usize], [false; 2])?;
        let pos = nch * CHUNK - 1;
        progs.finish(1, None, pos)?;
        for s in &progs.short {
            let reaches = nch as usize <= s.between.merge.len();
            if reaches != progs.short(s.rows, nch as usize).is_some_and(|x| x.rows == s.rows) || progs.short(SHORT[1] + 1, nch as usize).is_some() {
                return Err(format!("the tile of {} rows at {nch} chunks", s.rows).into());
            }
            if reaches {
                progs.short_prompt(s, nch as usize, false)?;
                if layout.soft.is_some() {
                    progs.short_prompt(s, nch as usize, true)?;
                }
                progs.finish(0, Some(s), pos)?;
            }
        }
        progs.steps.plain.serving(chunks_of(pos)).ok_or("a step without programs")?.1;
        for dr in progs.steps.draft.iter().chain(&progs.steps.block) {
            dr.draft.serving(chunks_of(pos)).ok_or("a draft pass without programs")?.1;
            dr.verify.iter().try_for_each(|v| v.serving(chunks_of(pos)).map(drop)).ok_or("a drafting step without programs")?;
        }
    }
    let mut ops: usize = progs.all().into_iter().sum();
    for (what, f) in extra {
        let mut f = Some(f);
        ops += m.make(&what, &mut |p, b| (f.take().ok_or("a check program built twice")?)(&emit, p, b))?;
    }
    Ok(ops)
}

/// The draft counts of a check's load.
#[cfg(test)]
fn asked(beside: &Extra) -> Widths {
    let own = |k: Option<u32>| k.map_or(vec![], |k| vec![k, k.div_ceil(2)]);
    [own(beside.draft.as_ref().map(|x| x.k)), own(beside.block.as_ref().map(|x| x.k))]
}

/// Every program of a load by name, with its launches, products and the bytes each touches, built
/// without kernel files: what a change to one size must leave alone in the others.
#[cfg(test)]
pub(super) fn programs_text(d: &G4Dims, ctx: u32, beside: &Extra) -> Result<Vec<(String, String)>> {
    struct Text<'a> {
        k: &'a Kernels<'a>,
        out: Vec<(String, String)>,
    }
    impl Prepare for Text<'_> {
        type P = ();

        fn make(&mut self, what: &str, f: &mut Emitter<'_>) -> Result<()> {
            let mut p = Prog::default();
            f(&mut p, Bind::Host(&[]))?;
            self.out.push((what.into(), format!("{}\n{}\n", p.text(), self.k.launches().join("\n"))));
            Ok(())
        }

        fn spare(&mut self, what: &str, f: &mut Emitter<'_>) -> Result<Option<()>> {
            self.make(what, f).map(Some)
        }

        fn release(&mut self, _: Vec<()>) -> Result<()> {
            Ok(())
        }
    }
    let layout = Layout::plan(d, ctx, beside)?;
    let k = Kernels::dry();
    let ks = asked(beside);
    let mut m = Text { k: &k, out: Vec::new() };
    build_programs(&Emit::new(&k, &layout), &ks, None, &|_| {}, &mut m)?;
    Ok(m.out)
}

/// Emits one check program.
pub(crate) type Builder<'f> = Box<dyn FnOnce(&Emit<'_>, &mut Prog, Bind<'_, '_>) -> Result<()> + 'f>;

/// One program of a probe sequence.
pub(crate) enum Probe<'a> {
    Own(&'a PreparedDag),
    /// The merge of so many chunks of the first tile.
    TileMerge(usize),
    /// Unit `i` of the first tile alone, and of the first tile beside unit `i - 1` of the second.
    Unit(usize),
    Pair(usize),
    /// `len` chunks from chunk 1 of the first tile's first global layer.
    Run(u32),
    /// Program `part` of a step over the narrowest width (the last one ends with the readout).
    Step(usize),
}

impl Probe<'_> {
    fn resolve<'p>(&'p self, pr: &'p Programs<PreparedDag>) -> Result<&'p PreparedDag> {
        Ok(match *self {
            Probe::Own(d) => d,
            Probe::TileMerge(nch) => nch.checked_sub(1).and_then(|i| pr.between[0].merge.get(i)).ok_or_else(|| format!("no merge program for {nch} chunks"))?,
            Probe::Unit(i) => pr.tile.get(i).ok_or_else(|| format!("no tile unit {i}"))?,
            Probe::Pair(i) => i.checked_sub(1).and_then(|i| pr.pairs.get(i)).ok_or_else(|| format!("no tile pair {i}"))?,
            Probe::Run(len) => (|| pr.between[0].runs.first()?.first()?.within(len).filter(|x| x.0 == len))().ok_or_else(|| format!("no run of {len} chunks"))?.1,
            Probe::Step(part) => pr.steps.plain.serving(1).and_then(|v| v.1.get(part)).ok_or_else(|| format!("no step program {part}"))?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::plan::Draft;
    use super::*;
    use crate::engine::gemma4::spec::dflash::tests::{CFG_12B, CFG_31B};
    use crate::engine::gemma4::tests::{b12, b31, e2b, e4b};

    #[test]
    fn prompt_plan_matches_the_previous_tile_loop_and_readout() {
        let (tile, grid, ctx) = (TILE as usize, INTERVAL as usize, 2 * CHUNK as usize);
        let plan = PromptPlan::new(tile, ctx, true, Tail::Shift);
        let images = [(400, 280), (1000, 256), (1256, 280), (ctx - 556, 300)];
        for blocks in [&[][..], &images[..]] {
            for len in [1, 128, 129, 256, 257, 511, 512, 513, 640, 768, 769, 1023, 1024, 1025,
                        1536, 4095, 4096, 4097, 4224, 4864, ctx - 1, ctx] {
                if blocks.iter().any(|&(a, n)| a < len && len < a + n) {
                    continue;
                }
                let blocks = &blocks[..blocks.partition_point(|&(a, _)| a < len)];
                for paired in [false, true] {
                    for reach in [0, 1, 2] {
                        let shorter = |c: &Cut| {
                            c.end - c.start <= TILE as usize / 2 && c.end <= reach * CHUNK as usize
                                && c.parts(blocks).is_empty()
                        };
                        let mut at = 0;
                        while at < len {
                            // Reference the pre-migration stopping rules independently of the plan.
                            let mut old = Vec::new();
                            let mut done = at;
                            while done < len && old.len() < 2 {
                                if !old.is_empty() && (!paired || position_at(done, blocks, grid).is_multiple_of(grid)) {
                                    break;
                                }
                                let mut end = (done + tile).min(len);
                                if !blocks.is_empty() {
                                    end = end.min((done / grid + 1) * grid);
                                    if let Some(&(a, n)) = blocks.iter().find(|&&(a, n)| a < end && end < a + n) {
                                        end = if a > done { a } else { (a + n).min(done + tile).min(len) };
                                    }
                                }
                                let c = Cut { start: done.min(ctx - tile), end };
                                if !old.is_empty() && shorter(&c) {
                                    break;
                                }
                                old.push(c);
                                done = end;
                            }
                            let now = submission(plan, at, len, paired, blocks, shorter).unwrap();
                            assert_eq!(now.first, old[0]);
                            assert_eq!(now.second, old.get(1).copied());
                            let expected = (done == len).then(|| (old.len() - 1, done - old.last().unwrap().start - 1));
                            assert_eq!(now.readout(len), expected);
                            at = now.last().end;
                        }
                    }
                }
            }
        }
    }

    /// What a load makes in host memory is asked for before the card is opened: matrices it converts, those it
    /// puts in the order of the lanes, position tables and the drafter.
    #[test]
    fn a_host_without_room_for_the_weights_is_refused_before_the_card() {
        use crate::engine::direct_load::packing::sending;
        use crate::hostmem::{peak, HostMemory};
        let dir = std::env::temp_dir().join(format!("gaudium-g4-host-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let bf = plan::dims(&b31()).unwrap();
        let fp = G4Dims { fp8: true, ..bf.clone() };
        let of = |d: &G4Dims, ctx, draft| Layout::plan(d, ctx, &Extra { draft, ..Extra::default() }).unwrap();
        let bytes = |m: &Mat| u64::from(m.src[0]) * u64::from(m.src[1]);
        let l = of(&fp, 8192, None);
        let up = bytes(&l.layers[0].up);
        // every matrix is converted without a cache; those of the heads are put in order first
        let cold = made_on_host(&l, None, false);
        assert_eq!(cold.iter().filter(|m| **m == [up, 0]).count(), 3 * fp.n_layers);
        assert!(cold.contains(&[bytes(&l.layers[0].q), 2 * bytes(&l.layers[0].q)]));
        // an FP8 checkpoint: each matrix is BF16 for a while, those of the heads twice
        let coded = made_on_host(&l, None, true);
        assert_eq!(coded.iter().filter(|m| **m == [up, 2 * up]).count(), 3 * fp.n_layers);
        assert!(coded.contains(&[bytes(&l.layers[0].q), 4 * bytes(&l.layers[0].q)]) && coded.len() == cold.len());
        assert_eq!(made_on_host(&of(&bf, 8192, None), None, true).iter().filter(|m| **m == [2 * up, 0]).count(), 3 * fp.n_layers);
        // BF16: the heads' alone, whole
        let plain = made_on_host(&of(&bf, 8192, None), None, false);
        assert!(plain.contains(&[2 * bytes(&l.layers[0].q), 0]) && plain.len() == cold.len() - 4 * fp.n_layers);
        // a warm cache, sparse files of the right length: the position tables stay
        for (i, lw) in l.layers.iter().enumerate() {
            for (m, x) in [(Some(lw.q), "W_qg"), (lw.k, "W_k"), (lw.v, "W_v"), (Some(lw.o), "W_o"), (Some(lw.gate), "W_gate"), (Some(lw.up), "W_up"), (Some(lw.down), "W_down")] {
                if let Some(m) = m {
                    std::fs::File::create(dir.join(format!("L{i}_{x}_onescale.w8"))).unwrap().set_len(bytes(&m)).unwrap();
                    std::fs::write(dir.join(format!("L{i}_{x}_onescale.scale")), 1f32.to_le_bytes().repeat(m.src[0] as usize)).unwrap();
                }
            }
        }
        let ropes = |l: &Layout| [l.rope_g, l.rope_s].map(|(c, s)| [c.bytes() + s.bytes(); 2]);
        assert_eq!(made_on_host(&l, Some(&dir), false), ropes(&l));
        // codes whose scales are missing are converted again
        let scales = dir.join("L0_W_up_onescale.scale");
        let kept = std::fs::read(&scales).unwrap();
        std::fs::remove_file(&scales).unwrap();
        assert_eq!(made_on_host(&l, Some(&dir), false)[..1], [[up, 0]]);
        std::fs::write(&scales, kept).unwrap();
        let files = Fp8Files { act: Default::default(), cache: Some(dir.clone()), about: String::new() };
        let long = of(&fp, 262_144, None);
        let tables: u64 = ropes(&long).iter().map(|r| r[0]).sum();
        // both kinds of tables, the larger pair once more as floats, and what the load sends them through
        for threads in [1, 32, 256] {
            let floats = ropes(&long).iter().map(|r| r[1]).max().unwrap();
            assert_eq!(peak(&host_steps(&long, Some(&files), false, None, [(0, 0); 2], threads)).0, tables + floats + sending(threads));
        }
        // the drafter adds its matrices, a tower one layer twice
        let draft = Draft { d: super::super::draft::tests::assist(&fp).decoder_dims(&fp), k: 4 };
        assert_eq!(made_on_host(&of(&fp, 8192, Some(draft.clone())), Some(&dir), false).len(), 2 + 3 + 5 * draft.d.n_layers);
        let steps = host_steps(&l, Some(&files), false, None, [(27 << 40, 27), (0, 0)], 32);
        assert_eq!(peak(&steps), (2 << 40, "uploading the vision tower"));
        std::fs::remove_dir_all(&dir).unwrap();
        let steps = host_steps(&l, Some(&files), false, None, [(0, 0); 2], 32);
        let need = peak(&steps).0;
        assert!(need >= 2 * up);
        assert_eq!(HostMemory::of_host(need).admit_load(&steps), Ok(()));
        let e = HostMemory::of_host(need - 1).admit_load(&steps).unwrap_err();
        assert!(e.contains("making and sending the weights and RoPE tables"), "{e}");
    }

    /// A load of several lanes makes what they cannot do without, their copies included, before any
    /// program that only saves time: those take what command memory is left.
    #[test]
    fn the_copies_of_the_lanes_come_before_every_spare_program() {
        struct Order(String);
        impl Prepare for Order {
            type P = ();
            fn make(&mut self, _: &str, _: &mut Emitter<'_>) -> Result<()> {
                self.0.push('n');
                Ok(())
            }
            fn spare(&mut self, _: &str, _: &mut Emitter<'_>) -> Result<Option<()>> {
                self.0.push('s');
                Ok(Some(()))
            }
            fn release(&mut self, _: Vec<()>) -> Result<()> {
                Ok(())
            }
            fn copies(&mut self) -> Result<()> {
                self.0.push('c');
                Ok(())
            }
        }
        let d = plan::dims(&b31()).unwrap();
        let draft = Some(Draft { d: super::super::draft::tests::assist(&d).decoder_dims(&d), k: 4 });
        let one = Layout::plan(&d, 32_768, &Extra { draft, ..Extra::default() }).unwrap();
        let l = LaneLayout::build(&one, 4, LaneKeep::default(), one.end.next_multiple_of(4096), u64::MAX).unwrap();
        for (lanes, copies) in [(None, 0), (Some(&l), 1)] {
            let mut m = Order(String::new());
            build_programs(&Emit::new(&Kernels::dry(), &one), &[vec![4, 2], vec![]], lanes, &|_| {}, &mut m).unwrap();
            let needed = m.0.trim_end_matches('s').trim_end_matches('c');
            assert!(needed.len() > 40 && needed.bytes().all(|c| c == b'n'), "a spare program before a needed one: {}", m.0);
            assert_eq!((m.0.matches('c').count(), m.0.ends_with('s')), (copies, true));
        }
    }

    #[test]
    fn rapid_reset_preserves_weights_and_rope_and_clears_the_entire_cache() {
        let d = plan::dims(&e2b()).unwrap();
        for ctx in [4096, 8192] {
            let l = Layout::plan(&d, ctx, &Extra::default()).unwrap();
            let backing = g2cf_exec::arena::Arena::hbm(l.base, l.total()).unwrap().backing();
            let state = state_span(&l, backing).unwrap();
            assert!(state.address() >= l.rope_s.1.address() + l.rope_s.1.bytes());
            assert_eq!(state.address() + state.bytes(), l.end);
            for kv in l.kv.iter().flatten() {
                for span in [kv.k, kv.v] {
                    assert!(span.address() >= state.address() && span.address() + span.bytes() <= l.end);
                }
            }
        }
    }

    #[cfg(feature = "rapid-family")]
    #[test]
    fn rapid_control_binds_the_serving_prompt_and_step() {
        let d = plan::dims(&e2b()).unwrap();
        let build = || host_check(&d, 4096, &Extra::default(), None, None, vec![], usize::MAX).unwrap();
        let native = build();
        assert!(native > 0);
        for (rows, prefix) in [(512, 0), (1, 512)] {
            assert_eq!(crate::engine::rapid_family::control(rows, prefix, build), native);
        }
    }

    /// Every program binds and passes the dataflow check.
    #[test]
    fn every_program_of_a_load_binds_and_passes_the_dataflow_check() {
        let files = kernel_files();
        let soft = Some(Soft { budget: 280, values: Some(6912), hid: 3840, samples: Some(640) });
        let towered = Some(Soft { budget: 280, values: None, hid: 1152, samples: None });
        for ((spec, ctx, soft, k, fp8), kv8) in [(e2b(), 4096, None, 0, false), (e2b(), 12_288, None, 4, false), (e4b(), 40_960, None, 4, false), (e4b(), 131_072, None, 4, false), (b12(), 4096, None, 0, false), (b12(), 12288, soft, 4, false), (b31(), 40_960, None, 4, false), (b31(), 262_144, towered, 4, false), (b12(), 12288, soft, 4, true), (b12(), 32_768, None, 0, false), (b31(), 8192, None, 0, true), (e2b(), 12_288, None, 4, true), (e4b(), 40_960, None, 4, true)].into_iter().flat_map(|c| [(c.clone(), false), (c, true)]) {
            let d = G4Dims { fp8, kv8, ..plan::dims(&spec).unwrap() };
            // (an FP8 drafter beside FP8 and beside BF16 matrices)
            let draft = (k > 0).then(|| Draft { d: G4Dims { fp8: fp8 != kv8, ..super::super::draft::tests::assist(&d).decoder_dims(&d) }, k });
            let extra = Extra { soft, draft, suppress: vec![[258_882, 2]], ..Default::default() };
            let layers = super::super::check::checked(&d).unwrap();
            let reach = 1 + u32::from(ctx > 4096);
            let own = || super::super::check::probes(&layers).into_iter().chain(super::super::check::whole_tail(&d, reach)).chain(Resident::observers(&d, reach)).collect();
            let ops = |spare: usize| host_check(&d, ctx, &extra, None, files.as_ref(), own(), spare).unwrap_or_else(|e| panic!("{} layers at {ctx} (fp8 {fp8}, FP8 K/V {kv8}), {spare} spare: {e}", d.n_layers));
            if ctx > 65_536 {
                ops(usize::MAX);
                continue;
            }
            // room for no spare program, for a part of a set, and for all
            let [none, few, all] = [0, 45, usize::MAX].map(ops);
            assert!(none > 0 && none <= few && few <= all && (ctx < 40_960 || none < few && few < all), "{none} {few} {all}");
        }
    }

    /// The same with a published block drafter: one of two layer kinds that see no later row, and one with
    /// convolutions and a selector whose rows see each other.
    #[test]
    fn every_program_of_a_load_with_a_block_drafter_binds_and_passes_the_dataflow_check() {
        let files = kernel_files();
        let soft = Some(Soft { budget: 280, values: Some(6912), hid: 3840, samples: Some(640) });
        // (the last ones beside the size's own drafter, which has fewer drafts or as many)
        for (spec, ctx, config, k, fp8, kv8, soft, own_k) in [
            (b12(), 12_288, CFG_12B, 15, true, false, None, 0),
            (b12(), 4096, CFG_12B, 7, false, true, soft, 0),
            (b31(), 12_288, CFG_31B, 7, true, false, None, 0),
            (b31(), 40_960, CFG_31B, 4, false, false, None, 0),
            (b12(), 12_288, CFG_12B, 15, true, true, soft, 4),
            (b31(), 12_288, CFG_31B, 7, false, false, None, 7),
        ] {
            let d = G4Dims { fp8, kv8, ..plan::dims(&spec).unwrap() };
            let own = crate::engine::gemma4::spec::dflash::G4DFlash::from_config_json(Path::new("/block"), config).unwrap();
            let block = super::super::block::BlockDraft::new(&own, k, &d).unwrap();
            let draft = (own_k > 0).then(|| Draft { d: super::super::draft::tests::assist(&d).decoder_dims(&d), k: own_k });
            let extra = Extra { draft, block: Some(block), soft, ..Default::default() };
            let l = Layout::plan(&d, ctx, &extra).unwrap();
            let bare = Layout::plan(&d, ctx, &Extra { soft, ..Default::default() }).unwrap();
            assert_eq!((l.rows, l.bytes.weights, l.bytes.kv_global), (k as u32 + 1, bare.bytes.weights, bare.bytes.kv_global));
            assert!(l.bytes.draft > 0 && l.bytes.kv_ring > bare.bytes.kv_ring && l.bytes.total() == l.total());
            for spare in [0, usize::MAX] {
                host_check(&d, ctx, &extra, None, files.as_ref(), Vec::new(), spare).unwrap_or_else(|e| panic!("{} layers at {ctx} (fp8 {fp8}), {k} drafts beside {own_k}: {e}", d.n_layers));
            }
        }
    }

    /// A load that keeps some matrices in BF16 binds and passes too, whichever they are.
    #[test]
    fn every_program_of_a_mixed_load_binds_and_passes_the_dataflow_check() {
        let files = kernel_files();
        for (spec, k, kv8, kept) in [
            (b31(), 4, false, vec!["L0_h", "L3_h2", "L7_core", "L59_h2"]),
            (b31(), 0, true, vec!["L5_core"]),
            (b31(), 0, false, vec!["L58_h", "L59_h"]),
            (b12(), 4, true, vec!["L5_h", "L5_h2", "L6_h", "L6_core", "L6_h2"]),
            (e4b(), 4, false, vec!["L5_h", "L20_h", "L41_core"]),
        ] {
            let mut d = G4Dims { fp8: true, kv8, bf16_sites: kept.iter().map(|s| s.to_string()).collect(), ..plan::dims(&spec).unwrap() };
            codes::keep_whole_merges(&mut d);
            let draft = (k > 0).then(|| Draft { d: super::super::draft::tests::assist(&d).decoder_dims(&d), k });
            let extra = Extra { draft, ..Default::default() };
            host_check(&d, 8192, &extra, None, files.as_ref(), Vec::new(), 0).unwrap_or_else(|e| panic!("{} layers, {kept:?}: {e}", d.n_layers));
        }
    }

    /// The programs of the sizes that were qualified on the card. A change here needs that again.
    /// The common command memory is counted as a load fills it. Of the loads on the card the 31B at
    /// 262,144 positions left steps out, the E2B at 131,072 nothing.
    #[test]
    fn a_load_asks_for_more_command_memory_only_where_programs_find_no_room() -> Result<()> {
        let spec = |s: ModelSpec| -> Result<_> { Ok(G4Dims { fp8: true, ..plan::dims(&s)? }) };
        for (name, d, ctx, k, short) in [("E2B", spec(e2b())?, 131_072, 4, false), ("31B", spec(b31())?, 32_768, 6, false), ("31B", spec(b31())?, 131_072, 6, true), ("31B", spec(b31())?, 262_144, 6, true)] {
            let own = plan::Draft { d: super::super::draft::tests::assist(&d).decoder_dims(&d), k };
            let beside = Extra { draft: Some(own), ..Extra::default() };
            let t = Instant::now();
            let got = short_of_commands(&d, ctx, &beside, &asked(&beside), 256)?;
            eprintln!("{name} at {ctx}: short {got}, counted in {:.2} s", t.elapsed().as_secs_f64());
            assert_eq!(got, short, "{name} at {ctx}");
        }
        Ok(())
    }

    #[test]
    fn qualified_sizes_keep_their_programs() {
        let soft = Some(Soft { budget: 280, values: Some(6912), hid: 3840, samples: Some(640) });
        let towered = Some(Soft { budget: 280, values: None, hid: 1152, samples: None });
        let digest = |spec, soft, fp8| {
            let d = G4Dims { fp8, ..plan::dims(&spec).unwrap() };
            let draft = Some(Draft { d: super::super::draft::tests::assist(&d).decoder_dims(&d), k: 4 });
            let all = programs_text(&d, 12_288, &Extra { soft, draft, suppress: vec![[258_882, 2]], ..Default::default() }).unwrap();
            // the shorter tiles, everything else, and the shorter tiles' starts behind placed rows
            ["tile of ", "", "media tile of "].map(|kind| {
                let of = |what: &str| ["tile of ", "media tile of "].into_iter().find(|k| what.starts_with(k)).unwrap_or_default();
                let some: String = all.iter().filter(|(what, _)| of(what) == kind).map(|(what, text)| format!("{what}\n{text}")).collect();
                crate::synapse::recipe_cache::sha256_hex(some.as_bytes())[..16].to_string()
            })
        };
        let got = [digest(b12(), soft, false), digest(b12(), soft, true), digest(b31(), towered, false), digest(b31(), towered, true)];
        assert_eq!(got.each_ref().map(|x| x[1].as_str()), ["49aea6aced047c54", "199c3e7467aa9f7c", "8bf471b6f04f381f", "8456b79d5dd9d546"]);
        assert_eq!(got.each_ref().map(|x| x[2].as_str()), ["6bd012d9934337c7", "e8756f98eab96fe6", "9b8bd6b7226f91d2", "6aae3fbabde0dea9"]);
        assert_eq!(got.each_ref().map(|x| x[0].as_str()), ["70f3c43959e055d2", "f28c134ec9d44eae", "a1cbd6667698677f", "96b34f2ac2ec83c1"]);
    }

    /// From chunk 1 on, a prompt tile reads exactly the keys and values of the chunks a program is for, up to the
    /// longest context, one chunk at a time and in longer runs. From one start to the next, every address, size and
    /// position in the programs moves by the same step; so do the merges, from two chunks on.
    #[test]
    fn a_tiles_chunk_programs_read_their_own_chunks_and_move_by_one_step() {
        let numbers = |t: &str| t.split(|c: char| !c.is_ascii_digit()).filter(|n| !n.is_empty()).map(|n| n.parse::<i128>().unwrap()).collect::<Vec<_>>();
        // the bytes of `s` that a program touches, as joined ranges from its start
        let touched = |t: &str, s: Span| {
            let digits = |b: &u8| b.is_ascii_digit();
            let mut all: Vec<_> = t
                .match_indices("..")
                .filter_map(|(i, _)| {
                    let (a, b) = (&t[..i], &t[i + 2..]);
                    let a = &a[a.len() - a.bytes().rev().take_while(digits).count()..];
                    let b = &b[..b.bytes().take_while(digits).count()];
                    Some((a.parse::<u64>().ok()?.max(s.address()), b.parse::<u64>().ok()?.min(s.address() + s.bytes())))
                })
                .filter(|(a, b)| a < b)
                .map(|(a, b)| [a - s.address(), b - s.address()])
                .collect();
            all.sort();
            all.dedup_by(|b, a| b[0] <= a[1] && { a[1] = a[1].max(b[1]); true });
            all
        };
        let check = |spec: ModelSpec, kv8: bool| {
            let d = G4Dims { kv8, ..plan::dims(&spec).unwrap() };
            let l = Layout::plan(&d, 262_144, &Extra::default()).unwrap();
            let mut by_name = std::collections::HashMap::<_, Vec<_>>::new();
            for (what, text) in programs_text(&d, 262_144, &Extra::default()).unwrap() {
                by_name.entry(what).or_default().push(text);
            }
            // both tiles' programs, one after the other
            let even = |starts: &[u32], name: &dyn Fn(u32) -> String| {
                for tile in 0..2 {
                    let all: Vec<_> = starts.iter().map(|&c| numbers(&by_name[&name(c)][tile])).collect();
                    let step = |w: &[Vec<i128>]| {
                        assert_eq!(w[0].len(), w[1].len(), "{}: other operations", name(starts[0]));
                        w[1].iter().zip(&w[0]).map(|(b, a)| b - a).collect::<Vec<_>>()
                    };
                    let first = step(&all[..2]);
                    assert!(first.iter().any(|&x| x > 0));
                    for (w, &c) in all.windows(2).zip(starts) {
                        assert!(step(w) == first, "tile {tile}, {} and the next", name(c));
                    }
                }
            };
            for g in (0..d.n_layers).filter(|&g| d.is_global(g)) {
                let kv = l.dec.seen[g];
                for len in 1..=RUN {
                    let starts: Vec<u32> = (1..64).step_by(if len == 1 { 1 } else { RUN as usize }).filter(|c| c + len <= 64).collect();
                    let name = |c: u32| format!("tile layer {g} chunks {c}+{len}");
                    for &c in &starts {
                        for (tile, text) in by_name[&name(c)].iter().enumerate() {
                            for s in [kv.k, kv.v] {
                                let chunk = s.bytes() / 64;
                                assert_eq!(touched(text, s), [[u64::from(c) * chunk, u64::from(c + len) * chunk]], "tile {tile}, {}", name(c));
                            }
                        }
                    }
                    even(&starts, &name);
                }
            }
            // (the view of a single chunk has no step to the next)
            even(&(2..64).collect::<Vec<_>>(), &|c| format!("tile merge {c}"));
        };
        std::thread::scope(|s| {
            for (spec, kv8) in [(b12(), false), (b12(), true), (b31(), false), (b31(), true)] {
                let check = &check;
                s.spawn(move || check(spec, kv8));
            }
        });
    }

    /// FP8 K/V halves the global caches and changes nothing of the sliding layers.
    #[test]
    fn fp8_kv_changes_the_global_attention_only() {
        for spec in [e2b(), e4b(), b12(), b31()] {
            let bf = plan::dims(&spec).unwrap();
            let d = G4Dims { kv8: true, ..bf.clone() };
            let of = |d: &G4Dims| {
                let draft = Some(Draft { d: super::super::draft::tests::assist(d).decoder_dims(d), k: 4 });
                let extra = Extra { draft, ..Default::default() };
                (Layout::plan(d, 12_288, &extra).unwrap(), programs_text(d, 12_288, &extra).unwrap())
            };
            let ((a, old), (b, new)) = (of(&bf), of(&d));
            assert_eq!((2 * b.bytes.kv_global, b.bytes.kv_ring), (a.bytes.kv_global, a.bytes.kv_ring));
            // one table a global layer: the target's own q with the K and V of the cache it reads
            for (l, w) in b.layers.iter().enumerate() {
                assert_eq!(w.kv8.is_some(), d.is_global(l));
            }
            let dr = b.draft.as_ref().unwrap();
            assert!(dr.dec.layers.iter().enumerate().all(|(l, w)| w.kv8.is_some() == dr.dec.d.is_global(l)));
            assert!(a.layers.iter().all(|w| w.kv8.is_none()));
            assert_eq!(old.len(), new.len());
            let count = |all: &[(String, String)], what: &str| all.iter().map(|(_, t)| t.matches(what).count()).sum::<usize>();
            for (plain, fp8) in [("ga_prep_gaudi2", "ga_prep_kv8"), ("ga_prepk_gaudi2", "ga_prepk_kv8"), ("ga_qprep_gaudi2", "ga_qprep_kv8")] {
                assert_eq!(count(&old, plain), count(&new, plain) + count(&new, fp8), "{plain}");
                assert_eq!(count(&old, fp8), 0);
            }
            // a tile's weights take one launch a row block of its scores, so there may be more of them
            assert_eq!((count(&new, "attn_softmax_chunkx_gaudi2"), count(&old, "attn_softmax8t")), (0, 0));
            assert!(count(&new, "attn_softmax8t") >= count(&old, "attn_softmax_chunkx_gaudi2"));
            assert_eq!(count(&old, "ga_softmax_ring"), count(&new, "ga_softmax_ring"));
        }
    }

    /// The tiles of a size with shared-key layers stop in front of them, and a step's programs run
    /// them for the prompt's last row.
    #[test]
    fn a_prompt_runs_the_layers_behind_the_last_keys_for_one_row() {
        for (spec, layers, own) in [(e2b(), 35, 15), (e4b(), 42, 24)] {
            let d = plan::dims(&spec).unwrap();
            assert_eq!((d.n_layers, plan::prompt_layers(&d)), (layers, own));
            let draft = Some(Draft { d: super::super::draft::tests::assist(&d).decoder_dims(&d), k: 4 });
            let all = programs_text(&d, 12_288, &Extra { draft, ..Default::default() }).unwrap();
            let programs = |of: &str| all.iter().filter(|(what, _)| what.starts_with(of)).count();
            // tiles: one program a sliding layer, two a global one, and none of a shared layer
            let globals = (0..own).filter(|&l| d.is_global(l)).count();
            assert_eq!(programs("tile Sliding") + programs("tile Front") + programs("tile Tail"), own + globals);
            assert!((own..layers).all(|l| programs(&format!("tile Sliding {{ layer: {l} }}")) == 0));
            // each tile makes its per-layer inputs once, with either tile on its own buffers
            let makes = |short: bool| all.iter().filter(|(what, _)| what.starts_with("tile of ") == short).map(|(_, text)| text.matches("ga_ple").count()).sum::<usize>();
            assert_eq!((makes(false), makes(true)), (2 + 3 * 3, SHORT.len()));
            // a shorter tile is one set of the same units, their end, and what each more chunk needs
            assert_eq!(programs("tile of "), SHORT.len() * (own + globals + 2 + 2 * (globals + 1)));
            // the step's programs behind the tiles begin with the first layer the tiles leave out
            let tail = groups(&d)[groups(&d).iter().take_while(|g| g.start < own).count()].clone();
            assert_eq!(tail.start, own);
            let l = Layout::plan(&d, 12_288, &Extra::default()).unwrap();
            assert_ne!(l.step[0].flow.cursor, l.tile[0].flow.cursor);
        }
        let d = plan::dims(&b12()).unwrap();
        let l = Layout::plan(&d, 12_288, &Extra::default()).unwrap();
        assert!(l.tail.is_none() && l.ple.is_none() && l.step[0].flow.cursor == l.tile[0].flow.cursor);
    }

    #[test]
    fn the_report_holds_the_layout_and_the_session_reserve() {
        for (spec, ctx) in [(b12(), 4096), (b12(), 262_144), (b31(), 262_144)] {
            let d = plan::dims(&spec).unwrap();
            let (l, r, total) = plan_for(&d, ctx, &Extra::default(), None).unwrap();
            assert_eq!(total, plan::session_bytes(l.total()));
            assert!(r.matches_plan(total));
            assert_eq!(r.totals().iter().sum::<u64>(), total);
        }
    }

    #[test]
    fn a_context_the_card_does_not_hold_is_refused_with_its_bytes() {
        let d = plan::dims(&b31()).unwrap();
        let e = plan_for(&d, 262_144, &Extra::default(), Some(40 << 30)).err().unwrap();
        assert!(e.contains("needs") && e.contains("short"), "{e}");
    }

    #[test]
    fn padded_matrices_carry_the_source_rows_then_zeros() {
        let (n, k, kp) = (3usize, 2usize, 4usize);
        let raw: Vec<u8> = (1..=(n * k * 2) as u8).collect();
        let mut out = vec![0xffu8; 2 * kp * 2];
        // Rows 2 and 3: the last source row, then a padding row.
        padded_rows(&mut out, &raw, 2, n, 2 * k, 2 * kp);
        assert_eq!(&out[..4], &raw[8..12]);
        assert!(out[4..].iter().all(|&b| b == 0));
        padded_rows(&mut out, &raw, 0, n, 2 * k, 2 * kp);
        assert_eq!((&out[..4], &out[8..12]), (&raw[..4], &raw[4..8]));
        assert!(out[4..8].iter().chain(&out[12..]).all(|&b| b == 0));
    }

    #[test]
    fn a_kv_table_follows_the_largest_norm_weights() {
        let raw = |x: f32, at: usize| (0..512).flat_map(|i| if i == at { x } else { 0.01f32 }.to_le_bytes()).collect::<Vec<u8>>();
        let table = kv8_table(&raw(-0.9, 3), &raw(1.4, 511)).unwrap();
        assert_eq!(table, crate::core::kv_cache::Kv8Layer::normed([0.9, 1.4, 1.0], 512, 1.0).unwrap().octaves().table_bytes());
        assert_eq!(table.len() as u64, 4 * crate::core::kv_cache::KV8_TABLE_LEN);
        assert!(kv8_table(&raw(f32::NAN, 0), &raw(1.0, 0)).is_err() && kv8_table(&raw(1.0, 0), &[0; 4]).is_err());
    }

    #[test]
    fn a_scalar_spreads_over_the_padded_width() {
        assert_eq!(spread(&[1, 2], 3).unwrap(), vec![1, 2, 1, 2, 1, 2]);
        assert!(spread(&[1, 2, 3], 3).is_err());
    }
}

#[cfg(feature = "rapid-family")]
pub(crate) mod rapid;

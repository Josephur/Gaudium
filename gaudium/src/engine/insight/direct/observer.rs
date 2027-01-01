//! A single read-only ARC follows retained Direct target rows. The owner
//! never waits for a sample in the token loop. It invalidates the generation
//! before any producer can write again and joins the worker before teardown.
mod frame;
pub(crate) mod gather;
pub(crate) mod lanes;
pub(crate) use frame::Reports;
use crate::threads::{self, JoinHandle};
use frame::{Sample, Step};
use gather::{prepare_gather, reduce_cells, run_dags, FlightGuard, Owned};

use super::{fw, options, wire, DagSession, DirectLink, ResidentBuffer, Span};
use crate::engine::direct_close::both;
use crate::observatory;
use g2cf_exec::{
    arena::CACHE_LINE,
    runtime::{dag::{PreparedDag, SramFootprint}, Memory},
};
use std::{
    fs::{File, OpenOptions},
    io::Write,
    os::unix::fs::OpenOptionsExt,
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        mpsc::{sync_channel, SyncSender, TrySendError},
        Arc,
    },
    time::{Duration, Instant},
};

const TIMEOUT: Duration = Duration::from_secs(1);
/// What one retained plane per layer holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Two projections of one row's expert slots (64 bytes).
    Routed,
    /// A layer's BF16 output rows, `stride` bytes apart.
    Dense,
}
impl Kind {
    /// As the frames say it (`frame` in ui/js/observatory/trace.js).
    fn name(self) -> &'static str {
        match self {
            Self::Routed => "routed",
            Self::Dense => "dense",
        }
    }
}

/// The observed model, as its owner describes it. The reader takes every
/// number from here: no model is named in this module.
#[derive(Clone, Debug)]
pub(crate) struct Model {
    pub kind: Kind,
    /// Model name and weight precision as the frames carry them.
    pub name: Arc<str>,
    pub precision: &'static str,
    /// Decoder layers, one retained plane each.
    pub layers: usize,
    /// Dense / peaks: bytes from one row of a plane to the next.
    pub stride: u64,
    /// Dense hidden width (channels per layer output row) reduced into `cells`.
    pub hidden: usize,
    /// Routed only: total experts per layer and active experts selected per token.
    pub experts: usize,
    pub top_k: usize,
    /// Whether the NIC observer core reads `bf16_peaks` (`OBS_DENSE`) for this model.
    /// True for all dense models and for routed models whose expert IDs come from `L{l}_rid`.
    pub has_peaks: bool,
    /// Planned SRAM peak at observer bind, before preparing its copies.
    sram: Option<SramFootprint>,
}
/// Whether the firmware can form the address of any row but the first of a dense plane whose
/// rows are `stride` bytes apart. An engine that lets one-row steps write two rows in turn, so
/// that a reader has a step's time, does so only where this holds.
pub(crate) fn steps_rows(stride: u64) -> bool {
    stride == u64::from(fw::OBS_STRIDE)
}

/// A checkpoint's name: the last part of its directory.
fn name_of(checkpoint: &Path) -> Arc<str> {
    checkpoint.file_name().map_or_else(|| "unnamed".into(), |n| n.to_string_lossy().into())
}

impl Model {
    /// The observed model of `checkpoint`: the frames name its directory.
    pub(crate) fn routed(checkpoint: impl AsRef<Path>, precision: &'static str, layers: usize) -> Self {
        Self {
            kind: Kind::Routed,
            name: name_of(checkpoint.as_ref()),
            precision,
            layers,
            stride: 64,
            hidden: 0,
            experts: 256,
            top_k: 8,
            has_peaks: false,
            sram: None,
        }
    }
    /// A routed MoE model whose NIC core reads `bf16_peaks` from `L{l}_out` while a shared
    /// eDMA gather reads exact per-row expert IDs from `L{l}_rid`.
    pub(crate) fn routed_with_peaks(
        checkpoint: impl AsRef<Path>,
        precision: &'static str,
        layers: usize,
        experts: usize,
        top_k: usize,
        stride: u64,
    ) -> Self {
        Self {
            kind: Kind::Routed,
            name: name_of(checkpoint.as_ref()),
            precision,
            layers,
            stride,
            hidden: (stride / 2) as usize,
            experts,
            top_k,
            has_peaks: true,
            sram: None,
        }
    }
    pub(crate) fn dense(checkpoint: impl AsRef<Path>, precision: &'static str, layers: usize, stride: u64) -> Self {
        Self {
            kind: Kind::Dense,
            name: name_of(checkpoint.as_ref()),
            precision,
            layers,
            stride,
            hidden: (stride / 2) as usize,
            experts: 0,
            top_k: 0,
            has_peaks: true,
            sram: None,
        }
    }
    fn with_sram_peak(mut self, session: &DagSession) -> Self {
        let peak = session.prepared_sram_peak();
        self.sram = (!peak.is_empty()).then_some(peak);
        self
    }

    /// Whether NIC ARC 49 is configured in `OBS_ROUTES` mode (rather than `OBS_DENSE`).
    pub(super) fn reads_nic_routes(&self) -> bool {
        self.kind == Kind::Routed && !self.has_peaks
    }
    /// Falls back from routed-with-peaks to activation peaks alone when route gather DAGs
    /// cannot be prepared (for example scarce command pages).
    pub(super) fn fallback_to_peaks(&mut self) {
        self.kind = Kind::Dense;
        self.experts = 0;
        self.top_k = 0;
        self.has_peaks = true;
    }
    // The firmware steps the rows of a dense plane by the constant
    // `NICFW_OBS_STRIDE` (`obs_config`, `obs_step` in firmware/nic-core/fw/main.c).
    // Only row 0 of a plane with another stride is at an address it can form.
    // TODO(proof #1217): a reader never asks for a row whose address
    // the firmware would compute with a stride other than the plane's own.
    fn bound_rows(&self, max_rows: u32) -> u32 {
        if self.reads_nic_routes() {
            1
        } else if steps_rows(self.stride) {
            max_rows
        } else {
            1
        }
    }
    fn words(&self, rows: u32) -> usize {
        if self.reads_nic_routes() {
            2 * self.layers
        } else {
            (self.layers * rows as usize).div_ceil(2)
        }
    }
}

/// Created only by a resident program or a named target activation plan.
pub(crate) struct Source {
    pub model: Model,
    pub allocation: ResidentBuffer,
    pub planes: Vec<Span>,
    pub max_rows: u32,
    /// Optional per-layer `L{l}_rid` spans (`4 * top_k` bytes of row 0) for routed models whose
    /// NIC core reads `bf16_peaks` (`model.has_peaks`).
    pub route_planes: Option<Vec<Span>>,
}

// TODO(proof #1217): Every sample is aligned, disjoint, has one
// owner and stays inside one valid HBM window, including after a low-word carry.
fn addresses(
    model: &Model,
    allocation: Span,
    planes: &[Span],
    max_rows: u32,
) -> Result<Vec<u32>, String> {
    let rows = model.bound_rows(max_rows);
    let (stride, bytes, align) = if model.reads_nic_routes() {
        if max_rows != 1 || model.stride != 64 {
            return Err("invalid Direct observer width or row stride".into());
        }
        (64, 64, 4)
    } else if (1..=fw::OBS_ROWS).contains(&max_rows)
        && model.stride >= 2 * u64::from(fw::OBS_CHANNELS)
        && model.stride.is_multiple_of(32)
    {
        (model.stride, 2 * u64::from(fw::OBS_CHANNELS), 32)
    } else {
        return Err("invalid Direct observer width or row stride".into());
    };
    if planes.len() != model.layers
        || planes.is_empty()
        || planes.len() > fw::OBS_LAYERS as usize
        || rows > fw::OBS_ROWS
        || planes.len() * 2 > fw::PARAM_WORDS as usize
        || model.words(rows) > fw::RESULT_WORDS as usize
    {
        return Err(format!(
            "Direct observer geometry exceeds the mailbox: {} layers (the firmware keeps {}), {rows} rows",
            planes.len(),
            fw::OBS_LAYERS
        ));
    }
    let mut params = Vec::with_capacity(planes.len() * 2);
    for (i, &span) in planes.iter().enumerate() {
        let base = span.address();
        if !allocation.contains(span)
            || span.bytes() != u64::from(max_rows) * stride
            || !base.is_multiple_of(align)
            || !wire::in_device_range(base, span.bytes())
            || planes[..i].iter().any(|s| s.overlaps(span))
            || (0..rows)
                .any(|r| !super::v::nc_in_window(base + u64::from(r) * stride, bytes, fw::WIN_SPAN))
        {
            return Err(format!("invalid Direct observer layer {i}"));
        }
        params.extend([base as u32, (base >> 32) as u32]);
    }
    Ok(params)
}

/// Planned, synchronous eDMA gather for one-lane dense `cells` or routed `L{l}_rid` rows.
/// Runs on the decode thread's own `DagSession` right after target drain (zero queue races),
/// bounded by `FlightGuard` so a busy background reducer never blocks decode.
struct SingleGather {
    staging: ResidentBuffer,
    row_bytes: u64,
    total_bytes: u64,
    /// Gather programs per parity bank (bank 0 always; bank 1 for alternating K=0 dense rows).
    banks: Vec<Vec<PreparedDag>>,
    in_flight: Arc<AtomicUsize>,
    stopped: AtomicBool,
}

impl SingleGather {
    fn prepare(
        session: &mut DagSession,
        model: &Model,
        planes: &Owned,
        route_planes: Option<&Owned>,
        bound_rows: u32,
        staging_limit: u64,
    ) -> Result<Option<Self>, String> {
        let (row_bytes, bank_sources): (u64, Vec<Owned>) =
            if let Some(rplanes) = route_planes {
                if rplanes.planes().len() != model.layers || model.top_k == 0 {
                    return Err("invalid Direct observer route planes".into());
                }
                let width = ((model.top_k as u64) * 4).next_multiple_of(CACHE_LINE);
                let sources = rplanes.cut(|(buf, span)| gather::align_copy_span(buf, span, width))?;
                (width, vec![sources])
            } else if model.kind == Kind::Dense && model.hidden > 0 {
                let width = ((model.hidden as u64) * 2).next_multiple_of(CACHE_LINE);
                if width > model.stride {
                    return Err("Direct observer hidden width exceeds row stride".into());
                }
                let bank_count = if bound_rows >= 2 { 2usize } else { 1 };
                let mut banks = Vec::with_capacity(bank_count);
                for bank in 0..bank_count {
                    let off = bank as u64 * model.stride;
                    banks.push(planes.cut(|(_, span)| span.subspan(off, width).map_err(|e| e.to_string()))?);
                }
                (width, banks)
            } else {
                return Ok(None);
            };
        let total_bytes = (model.layers as u64)
            .checked_mul(row_bytes)
            .ok_or("Direct observer staging overflow")?;
        let alloc_bytes = total_bytes
            .checked_next_multiple_of(4096)
            .ok_or("Direct observer staging page overflow")?;
        if alloc_bytes > staging_limit {
            return Err(format!(
                "Direct observer staging ({alloc_bytes} B) exceeds planned HBM ({staging_limit} B)"
            ));
        }
        // Leave headroom in the command-page pool so optional gather programs never block loading.
        // If command space still runs out mid-prepare, release every built program and fall back.
        let need_pages = (bank_sources.len() * model.layers).min(128) + 32;
        if session.free_command_pages() < need_pages {
            eprintln!(
                "[gaudium] Direct observatory gather skipped: {} command pages free (need ~{need_pages})",
                session.free_command_pages()
            );
            return Ok(None);
        }
        let staging = session.alloc_hbm(alloc_bytes).map_err(|e| e.to_string())?;
        let mut banks = Vec::with_capacity(bank_sources.len());
        for sources in &bank_sources {
            match prepare_gather(session, sources, staging, 0, row_bytes) {
                Ok(progs) => banks.push(progs),
                Err(why) => {
                    gather::skip(session, "Direct observatory gather", why, banks.into_iter().flatten())?;
                    return Ok(None);
                }
            }
        }
        Ok(Some(Self {
            staging,
            row_bytes,
            total_bytes,
            banks,
            in_flight: Arc::new(AtomicUsize::new(0)),
            stopped: AtomicBool::new(false),
        }))
    }

    // TODO(proof #1217): the generation ticket is checked before and after the
    // gather + download; if the row was overwritten, the copy is dropped and never mixed.
    fn capture(
        &self,
        session: &mut DagSession,
        generation: &Generation,
        ticket: Ticket,
        odd: bool,
    ) -> Gathered {
        if self.stopped.load(Ordering::Acquire) {
            return Gathered::Missing("fault");
        }
        if !generation.current(ticket) {
            return Gathered::Missing("late");
        }
        let Some(guard) = FlightGuard::try_acquire(&self.in_flight, 1) else {
            return Gathered::Missing("busy");
        };
        let bank = usize::from(odd && self.banks.len() > 1);
        if let Err(why) = run_dags(session, &self.banks[bank]) {
            self.stopped.store(true, Ordering::Release);
            eprintln!("[gaudium] Direct observatory gather stopped: {why}");
            return Gathered::Missing("fault");
        }
        let bytes = match session.download_range(self.staging, 0, self.total_bytes) {
            Ok(bytes) => bytes,
            Err(why) => {
                self.stopped.store(true, Ordering::Release);
                eprintln!("[gaudium] Direct observatory download stopped: {why}");
                return Gathered::Missing("fault");
            }
        };
        if !generation.current(ticket) {
            return Gathered::Missing("late");
        }
        Gathered::Bytes {
            bytes,
            row_bytes: self.row_bytes as usize,
            _guard: Arc::new(guard),
        }
    }
}

enum Gathered {
    None,
    Missing(&'static str),
    Bytes {
        bytes: Vec<u8>,
        row_bytes: usize,
        _guard: Arc<FlightGuard>,
    },
}

impl Source {
    /// Its rows and its routes, once `session` took their handle for its own.
    fn owned(&self, session: &mut DagSession) -> Result<(Owned, Option<Owned>), String> {
        let mut own = |spans: &[Span]| Owned::of(session, spans.iter().map(|&s| (self.allocation, s)).collect());
        Ok((own(&self.planes)?, self.route_planes.as_deref().map(own).transpose()?))
    }

    pub(super) fn open(
        self,
        session: &mut DagSession,
        fd: i32,
        staging_limit: u64,
    ) -> Result<Observer, String> {
        let params = addresses(&self.model, self.allocation.span(), &self.planes, self.max_rows)?;
        let rows = self.model.bound_rows(self.max_rows);
        if self.allocation.memory() != Memory::Hbm {
            return Err("observer needs retained HBM rows".into());
        }
        // The Compact arena is separate from general HBM. Authenticate the
        // actual SDK owner ID for either allocation, before configuration.
        let (planes, routes) = self.owned(session)?;
        let mut model = self.model.with_sram_peak(session);
        let gather = SingleGather::prepare(
            session,
            &model,
            &planes,
            routes.as_ref(),
            rows,
            staging_limit,
        )?;
        // If a routed model whose NIC reads peaks could not arm its route gather (for example
        // scarce command pages), fall back to activation peaks so steps stay "ok" instead of "busy".
        if model.kind == Kind::Routed && model.has_peaks && gather.is_none() {
            model.fallback_to_peaks();
            eprintln!(
                "[gaudium] Direct observatory falling back to activation peaks only for {}",
                model.name
            );
        }
        let mode = if model.reads_nic_routes() {
            fw::OBS_ROUTES
        } else {
            fw::OBS_DENSE
        };
        let mut link = DirectLink::open(fd, fw::ARC_OBSERVER, fw::ROLE_OBSERVER)?;
        link.0.request(
            fw::REQ_OBS_CONFIG,
            [mode, self.planes.len() as u32, rows, 0],
            &params,
            TIMEOUT,
        )?;
        let output = Output::open()?;
        eprintln!(
            "[gaudium] Direct observatory on NIC ARC {} ({} {}, {:?}, {} layers, {rows} of {} rows{})",
            fw::ARC_OBSERVER,
            model.name,
            model.precision,
            model.kind,
            model.layers,
            self.max_rows,
            if gather.is_some() {
                if model.kind == Kind::Routed { ", routes+peaks" } else { ", cells" }
            } else {
                ""
            }
        );
        let mut observer =
            Observer::start(move |rx, generation| run(rx, generation, model, rows, link, output))?;
        observer.gather = gather;
        Ok(observer)
    }
}

// The narrow dense target has two disjoint output rows. Each ARC
// snapshot has until the next write to *that row*. Wide programs
// overwrite both rows, as does the next request.
#[derive(Default)]
struct Generation([AtomicU64; 2]);
#[derive(Clone, Copy)]
struct Ticket {
    bank: usize,
    value: u64,
}
impl Ticket {
    // TODO(proof #1217): the firmware is never asked for a row outside those it was
    // configured with: it refuses the request, which takes the core out of use.
    fn bound_to(&self, rows: u32) -> bool {
        self.bank < rows as usize
    }
}
impl Generation {
    fn ticket(&self, odd: bool) -> Ticket {
        let bank = usize::from(odd);
        Ticket {
            bank,
            value: self.0[bank].load(Ordering::SeqCst),
        }
    }
    fn current(&self, ticket: Ticket) -> bool {
        self.0[ticket.bank].load(Ordering::SeqCst) == ticket.value
    }
    fn overwrite(&self, bank: Option<bool>) {
        for (i, value) in self.0.iter().enumerate() {
            if bank.is_none_or(|odd| usize::from(odd) == i) {
                value.fetch_add(1, Ordering::SeqCst);
            }
        }
    }
}

// Only the worker touches the mailbox, converts values or writes JSON.
// A sample may be superseded while it is queued, or during the ARC read.
// Once ACK is visible, all results live in private DCCM until the next ask.
fn read(
    link: &mut DirectLink,
    model: &Model,
    rows: u32,
    generation: &Generation,
    ticket: Ticket,
) -> Sample {
    if !generation.current(ticket) {
        return Sample::empty("late");
    }
    if !link.0.may_work() {
        return Sample::empty("fault");
    }
    let start = Instant::now();
    let Ok(ack) = link.0.request(
        fw::REQ_OBS_STEP,
        [rows, ticket.bank as u32, 0, 0],
        &[],
        TIMEOUT,
    ) else {
        return Sample::empty("fault");
    };
    let mut sample = if generation.current(ticket) {
        Sample::checked(model, rows, link.0.results(model.words(rows)), ack.extra)
    } else {
        Sample::empty("late")
    };
    sample.elapsed = start.elapsed();
    sample.ticks = ack.value;
    sample
}

/// Where the records go: a file of the process, or its live stream.
struct Output {
    file: Option<File>,
    result: Result<(), String>,
}

impl Output {
    fn open() -> Result<Self, String> {
        let create = |path| {
            OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(path)
                .map_err(|e| format!("cannot create new observatory trace: {e}"))
        };
        let file = options::get().trace.as_ref().map(create).transpose()?;
        Ok(Self { file, result: Ok(()) })
    }

    fn put(&mut self, json: String) {
        let put = match &mut self.file {
            Some(file) => writeln!(file, "{json}").map_err(|e| format!("observatory trace write failed: {e}")),
            None => observatory::publish(json).map_err(Into::into),
        };
        if put.is_err() {
            self.result = put;
        }
    }

    fn closed(self, link: Result<(), String>) -> Result<(), String> {
        both(self.result, link).map_err(|e| e.to_string())
    }
}

enum Message {
    Read(u64, Ticket, u32, Gathered),
    Commit(Step),
    Flush(SyncSender<Result<(), String>>),
    Close,
}

fn run(
    rx: threads::Receiver<Message>,
    generation: Arc<Generation>,
    model: Model,
    bound: u32,
    mut link: DirectLink,
    mut output: Output,
) -> Result<(), String> {
    let mut pending = None;
    for command in rx {
        match command {
            Message::Read(id, ticket, rows, gathered) => {
                // A step wider than the bound reader samples its leading rows.
                let rows = rows.min(bound);
                let mut sample = if ticket.bound_to(bound) {
                    read(&mut link, &model, rows, &generation, ticket)
                } else {
                    Sample::empty("invalid")
                };
                if model.kind == Kind::Routed && model.has_peaks {
                    sample = match gathered {
                        Gathered::Bytes { bytes, row_bytes, .. } => {
                            Sample::from_gathered_routes(&model, sample, Some(&bytes), row_bytes, "busy")
                        }
                        Gathered::Missing(st) => Sample::from_gathered_routes(&model, sample, None, 0, st),
                        Gathered::None => Sample::from_gathered_routes(&model, sample, None, 0, "busy"),
                    };
                } else if model.kind == Kind::Dense && sample.status == "ok" {
                    if let Gathered::Bytes { bytes, row_bytes, .. } = gathered {
                        sample.cells = reduce_cells(&bytes, model.layers, model.hidden, row_bytes, 0);
                    }
                }
                pending = Some((id, sample));
            }
            Message::Commit(step) => {
                let sample = if step.step == 0 {
                    Sample::empty("prefill")
                } else {
                    pending
                        .take()
                        .filter(|(id, _)| *id == step.step)
                        .map_or_else(|| Sample::empty("busy"), |(_, s)| s)
                };
                output.put(step.json(&model, sample));
            }
            Message::Flush(done) => {
                pending = None;
                let _ = done.send(output.result.clone());
            }
            Message::Close => break,
        }
    }
    output.closed(link.close())
}

/// What one step of a request did, beside its number and its time.
struct Did {
    position: usize,
    rows: u32,
    committed: usize,
    reused: u64,
    target: Reports,
    draft: Reports,
}

/// The records of one request.
#[derive(Default)]
struct Run {
    id: Arc<str>,
    job: Option<u64>,
    /// Of several lanes: which one it is on, and how many there are.
    lane: Option<[usize; 2]>,
    prompt: usize,
    step: u64,
    previous: Duration,
    ttft: Duration,
    dropped: u64,
    /// The newest record, while the worker takes no more.
    tail: Option<Step>,
}

impl Run {
    fn of(prompt: usize, lane: Option<[usize; 2]>) -> Self {
        Self { id: observatory::new_id().into(), lane, prompt, ..Self::default() }
    }

    /// The next record, `elapsed` after the request began.
    // TODO(proof #1217): the records of a request are numbered without a gap, and a number no
    // record was sent for is counted as dropped by the next one.
    fn next(&mut self, elapsed: Duration, did: Did) -> Step {
        if self.step == 0 {
            self.ttft = elapsed;
        }
        if self.tail.take().is_some() {
            self.dropped += 1;
        }
        let step = Step {
            run: self.id.clone(),
            job: self.job,
            lane: self.lane,
            step: self.step,
            prompt: self.prompt,
            position: did.position,
            rows: did.rows,
            committed: did.committed,
            reused: did.reused,
            wall: elapsed.saturating_sub(self.previous),
            elapsed,
            ttft: self.ttft,
            target: did.target,
            draft: did.draft,
            dropped: self.dropped,
        };
        self.previous = elapsed;
        self.step += 1;
        step
    }
}


pub(crate) struct Observer {
    tx: threads::SyncSender<Message>,
    worker: Option<JoinHandle<Result<(), String>>>,
    generation: Arc<Generation>,
    gather: Option<SingleGather>,
    run: Run,
}

impl Observer {
    fn start(
        worker: impl FnOnce(threads::Receiver<Message>, Arc<Generation>) -> Result<(), String> + Send + 'static,
    ) -> Result<Self, String> {
        let (tx, rx) = threads::sync_channel(16);
        let generation = Arc::new(Generation::default());
        let current = generation.clone();
        let handle = threads::spawn_on(
            std::thread::Builder::new().name("direct-observer".into()), move || worker(rx, current),
        )
            .map_err(|e| e.to_string())?;
        Ok(Self {
            tx,
            worker: Some(handle),
            generation,
            gather: None,
            run: Run::default(),
        })
    }

    pub(super) fn set_job(&mut self, job: Option<u64>) {
        self.run.job = job;
    }

    pub(crate) fn begin(&mut self, prompt: usize) {
        self.invalidate(None);
        self.run = Run::of(prompt, None);
    }

    // TODO(proof #1217): The owner advances the generation before
    // each rewrite. An ARC read is published only under an unchanged ticket.
    pub(crate) fn invalidate(&self, bank: Option<bool>) {
        self.generation.overwrite(bank);
    }

    pub(crate) fn sample(&self, session: Option<&mut DagSession>, rows: u32, odd: bool) {
        let ticket = self.generation.ticket(odd);
        // Copy and download only while `/gaudium/observatory` is actively watched (or recording
        // to `--observatory-trace`); unwatched steps run zero extra eDMA/D2H work.
        let gathered = match (session, &self.gather) {
            (Some(s), Some(g)) if observatory::is_watched() => {
                g.capture(s, &self.generation, ticket, odd)
            }
            (Some(_), Some(_)) => Gathered::Missing("idle"),
            _ => Gathered::None,
        };
        let _ = self.tx.try_send(Message::Read(self.run.step, ticket, rows, gathered));
    }

    pub(crate) fn commit(
        &mut self,
        elapsed: Duration,
        position: usize,
        rows: u32,
        committed: usize,
        reused: u64,
        target: Reports,
        draft: Reports,
    ) {
        let step = self.run.next(elapsed, Did { position, rows, committed, reused, target, draft });
        if let Err(TrySendError::Full(Message::Commit(step))) =
            self.tx.try_send(Message::Commit(step))
        {
            // Keep the last metadata so even a saturated stream ends with
            // an accurate step number and total loss at the final flush.
            self.run.tail = Some(step);
        }
    }

    /// Wait only at a request boundary, before handing off the last records.
    pub(crate) fn finish(&mut self) -> Result<(), String> {
        let worker = self.worker.as_ref().ok_or("observer worker stopped")?;
        if let Some(step) = self.run.tail.take() {
            threads::send_to(worker, &self.tx, Message::Commit(step))
                .map_err(|_| "observer worker stopped")?;
        }
        let (tx, rx) = sync_channel(1);
        threads::send_to(worker, &self.tx, Message::Flush(tx))
            .map_err(|_| "observer worker stopped")?;
        threads::recv(&rx).map_err(|_| "observer worker did not flush")?
    }

    pub(super) fn close(&mut self) -> Result<(), String> {
        if let Some(worker) = self.worker.take() {
            let _ = threads::send_to(&worker, &self.tx, Message::Close);
            threads::wait(worker).map_err(|_| "observer worker panicked")??;
        }
        Ok(())
    }
}

impl Drop for Observer {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleanup_errors_from_observer_output_and_link() {
        for (output, link, want) in [
            (Ok(()), Ok(()), Ok(())),
            (Err("output write"), Ok(()), Err("output write")),
            (Ok(()), Err("link close"), Err("link close")),
            (Err("output write"), Err("link close"), Err("output write; then link close")),
        ] {
            let output = Output { file: None, result: output.map_err(str::to_string) };
            assert_eq!(output.closed(link.map_err(str::to_string)), want.map_err(str::to_string));
        }
    }

    use g2cf_exec::arena::Arena;
    const HBM: u64 = 0x1001_6000_0000_0000;

    #[test]
    fn checks_every_route_span_and_rejects_crossing_or_aliased_words() {
        let owner = Arena::hbm(HBM, fw::WIN_SPAN + 4096).unwrap().backing();
        let mut planes: Vec<_> = (0..40)
            .map(|i| owner.subspan(i * 64, 64).unwrap())
            .collect();
        let routed = Model::routed("routed", "BF16", 40);
        let valid = |p: &[Span]| addresses(&routed, owner, p, 1).is_ok();
        assert!(valid(&planes));
        assert!(!valid(&planes[..39]));
        assert!(addresses(&routed, owner, &planes, 2).is_err());
        for (base, n) in [(64, 64), (4001, 64), (4000, 32), (fw::WIN_SPAN - 4, 64)] {
            planes[0] = owner.subspan(base, n).unwrap();
            assert!(!valid(&planes));
        }
        planes[0] = owner.subspan(fw::WIN_SPAN - 64, 64).unwrap();
        assert!(valid(&planes));
        assert!(addresses(&routed, owner.subspan(0, 4096).unwrap(), &planes, 1).is_err());
        // The depth is the owner's, up to what the firmware keeps.
        assert!(addresses(&Model::routed("routed", "BF16", 39), owner, &planes[..39], 1).is_ok());
    }

    #[test]
    fn checked_dense_rows_cross_pages_but_never_the_device_limit() {
        let size = 16 * u64::from(fw::OBS_STRIDE);
        let create = |base| {
            let owner = Arena::hbm(base, 64 * size + 4096).unwrap().backing();
            let planes: Vec<_> = (0..64)
                .map(|i| owner.subspan(i * size, size).unwrap())
                .collect();
            (owner, planes)
        };
        let model = &Model::dense("dense", "FP8", 64, u64::from(fw::OBS_STRIDE));
        let (owner, mut planes) = create(HBM + (1 << 32) - 4096);
        let words = addresses(model, owner, &planes, 16).unwrap();
        assert_eq!(words.len(), 128);
        assert_eq!(words[1] + 1, words[3]);
        assert!(addresses(model, owner, &planes, 17).is_err());
        planes[63] = owner.subspan(63 * size + 4, size).unwrap();
        assert!(addresses(model, owner, &planes, 16).is_err());
        let end = HBM + (1 << 40);
        assert!(Arena::hbm(end - 4096, 64 * size).is_err());
        assert!(!wire::in_device_range(end - 4096, 64 * size));
        assert!(!wire::in_device_range(u64::MAX - 4, 32));
    }

    // The firmware forms row r of a dense plane at base + r * OBS_STRIDE.
    #[test]
    fn a_plane_with_another_row_stride_binds_row_zero_only() {
        let stride = 13312;
        let model = &Model::dense("dense", "BF16", 52, stride);
        assert_eq!(model.bound_rows(16), 1);
        assert!(!steps_rows(model.stride) && steps_rows(u64::from(fw::OBS_STRIDE)));
        // the second row of alternating one-row steps is out of its reach
        let g = Generation::default();
        assert!(g.ticket(false).bound_to(1) && !g.ticket(true).bound_to(1) && g.ticket(true).bound_to(16));
        assert_eq!(
            Model::dense("dense", "BF16", 52, u64::from(fw::OBS_STRIDE)).bound_rows(16),
            16
        );
        let size = 16 * stride;
        let owner = Arena::hbm(HBM, 65 * size).unwrap().backing();
        let planes = |n: u64| -> Vec<Span> {
            (0..n).map(|i| owner.subspan(i * size, size).unwrap()).collect()
        };
        assert_eq!(addresses(model, owner, &planes(52), 16).unwrap().len(), 104);
        // A depth the description does not state, or one past the firmware's table.
        assert!(addresses(model, owner, &planes(51), 16).is_err());
        let deep = &Model::dense("dense", "BF16", 65, stride);
        assert!(addresses(deep, owner, &planes(65), 16).is_err());
        // Rows are 32-byte aligned samples of at least 16 BF16 channels.
        for bad in [0, 16, 13310] {
            let m = &Model::dense("dense", "BF16", 52, bad);
            assert!(addresses(m, owner, &planes(52), 16).is_err());
        }
    }

    #[test]
    fn a_reader_cannot_publish_rewritten_rows() {
        let g = Generation::default();
        let a = g.ticket(false);
        let b = g.ticket(true);
        g.overwrite(Some(true));
        assert!(g.current(a) && !g.current(b));
        let next = g.ticket(true);
        g.overwrite(Some(false));
        assert!(!g.current(a) && g.current(next));
        let even = g.ticket(false);
        g.overwrite(None);
        assert!(!g.current(even) && !g.current(next));
    }

    #[test]
    fn saturated_owner_does_not_wait_and_reports_the_last_step_and_losses() {
        let (start, block) = sync_channel(1);
        let (tx, rx) = std::sync::mpsc::channel();
        let mut o = Observer::start(move |commands, _| {
            block.recv().unwrap();
            for c in commands {
                match c {
                    Message::Commit(s) => tx
                        .send((s.step, s.dropped, s.wall.as_micros(), s.ttft.as_micros()))
                        .unwrap(),
                    Message::Flush(done) => done.send(Ok(())).unwrap(),
                    Message::Close => break,
                    _ => {}
                }
            }
            Ok(())
        })
        .unwrap();
        o.begin(3);
        for i in 0..24 {
            o.commit(
                Duration::from_micros(300 + 10 * i),
                3,
                1,
                1,
                0,
                Default::default(),
                Default::default(),
            );
        }
        start.send(()).unwrap();
        o.finish().unwrap();
        let metadata = rx.try_iter().collect::<Vec<_>>();
        assert_eq!(metadata.len(), 17);
        assert_eq!(metadata[0], (0, 0, 300, 300));
        assert_eq!(metadata.last(), Some(&(23, 7, 10, 300)));
        o.begin(4);
        o.commit(
            Duration::from_micros(99),
            0,
            4,
            1,
            0,
            Default::default(),
            Default::default(),
        );
        o.finish().unwrap();
        assert_eq!(rx.recv().unwrap(), (0, 0, 99, 99));
        o.close().unwrap();
    }

    #[test]
    fn routed_with_peaks_falls_back_cleanly_to_dense_peaks() {
        let mut model = Model::routed_with_peaks("/models/Qwen3.6-35B-A3B-FP8", "FP8", 40, 256, 8, 5120);
        assert_eq!((model.kind, model.experts, model.top_k, model.has_peaks), (Kind::Routed, 256, 8, true));
        assert!(!model.reads_nic_routes());
        model.fallback_to_peaks();
        assert_eq!((model.kind, model.experts, model.top_k, model.has_peaks), (Kind::Dense, 0, 0, true));
        assert!(!model.reads_nic_routes());
    }
}

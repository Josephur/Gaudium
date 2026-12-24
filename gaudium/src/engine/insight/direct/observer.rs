//! A single read-only ARC follows retained Direct target rows. The owner
//! never waits for a sample in the token loop. It invalidates the generation
//! before any producer can write again and joins the worker before teardown.
mod frame;
pub(crate) mod lanes;
pub(crate) use frame::Reports;
use frame::{Sample, Step};

use super::{fw, options, wire, DagSession, DirectLink, ResidentBuffer, Span};
use crate::observatory;
use g2cf_exec::runtime::Memory;
use std::{
    fs::{File, OpenOptions},
    io::Write,
    os::unix::fs::OpenOptionsExt,
    path::Path,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{sync_channel, Receiver, SyncSender, TrySendError},
        Arc,
    },
    thread::{self, JoinHandle},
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
    /// Dense only: bytes from one row of a plane to the next.
    pub stride: u64,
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
        }
    }
    pub(crate) fn dense(checkpoint: impl AsRef<Path>, precision: &'static str, layers: usize, stride: u64) -> Self {
        Self {
            kind: Kind::Dense,
            name: name_of(checkpoint.as_ref()),
            precision,
            layers,
            stride,
        }
    }
    // The firmware steps the rows of a dense plane by the constant
    // `NICFW_OBS_STRIDE` (`obs_config`, `obs_step` in firmware/nic-core/fw/main.c).
    // Only row 0 of a plane with another stride is at an address it can form.
    // TODO(rusty-bends-overhaul): a reader never asks for a row whose address
    // the firmware would compute with a stride other than the plane's own.
    fn bound_rows(&self, max_rows: u32) -> u32 {
        match self.kind {
            Kind::Routed => 1,
            Kind::Dense if steps_rows(self.stride) => max_rows,
            Kind::Dense => 1,
        }
    }
    fn words(&self, rows: u32) -> usize {
        match self.kind {
            Kind::Routed => 2 * self.layers,
            Kind::Dense => (self.layers * rows as usize).div_ceil(2),
        }
    }
}

/// Created only by a resident program or a named target activation plan.
pub(crate) struct Source {
    pub model: Model,
    pub allocation: ResidentBuffer,
    pub planes: Vec<Span>,
    pub max_rows: u32,
}

// TODO(rusty-bends-overhaul): Every sample is aligned, disjoint, has one
// owner and stays inside one valid HBM window, including after a low-word carry.
fn addresses(
    model: &Model,
    allocation: Span,
    planes: &[Span],
    max_rows: u32,
) -> Result<Vec<u32>, String> {
    let rows = model.bound_rows(max_rows);
    let (stride, bytes, align) = match model.kind {
        Kind::Routed if max_rows == 1 && model.stride == 64 => (64, 64, 4),
        Kind::Dense
            if (1..=fw::OBS_ROWS).contains(&max_rows)
                && model.stride >= 2 * u64::from(fw::OBS_CHANNELS)
                && model.stride.is_multiple_of(32) =>
        {
            (model.stride, 2 * u64::from(fw::OBS_CHANNELS), 32)
        }
        _ => return Err("invalid Direct observer width or row stride".into()),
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

impl Source {
    pub(super) fn open(self, session: &mut DagSession, fd: i32) -> Result<Observer, String> {
        let model = self.model;
        let params = addresses(&model, self.allocation.span(), &self.planes, self.max_rows)?;
        let rows = model.bound_rows(self.max_rows);
        if self.allocation.memory() != Memory::Hbm {
            return Err("observer needs retained HBM rows".into());
        }
        // The Compact arena is separate from general HBM. Authenticate the
        // actual SDK owner ID for either allocation once, before configuration.
        session
            .download_range(
                self.allocation,
                self.planes[0].address() - self.allocation.address(),
                4,
            )
            .map_err(|e| e.to_string())?;
        let mode = match model.kind {
            Kind::Routed => fw::OBS_ROUTES,
            Kind::Dense => fw::OBS_DENSE,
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
            "[gaudium] Direct observatory on NIC ARC {} ({} {}, {:?}, {} layers, {rows} of {} rows)",
            fw::ARC_OBSERVER,
            model.name,
            model.precision,
            model.kind,
            model.layers,
            self.max_rows
        );
        let observer =
            Observer::start(move |rx, generation| run(rx, generation, model, rows, link, output))?;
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
    // TODO(rusty-bends-overhaul): the firmware is never asked for a row outside those it was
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
}

enum Message {
    Read(u64, Ticket, u32),
    Commit(Step),
    Flush(SyncSender<Result<(), String>>),
    Close,
}

fn run(
    rx: Receiver<Message>,
    generation: Arc<Generation>,
    model: Model,
    bound: u32,
    mut link: DirectLink,
    mut output: Output,
) -> Result<(), String> {
    let mut pending = None;
    for command in rx {
        match command {
            Message::Read(id, ticket, rows) => {
                // A step wider than the bound reader samples its leading rows.
                let rows = rows.min(bound);
                pending = Some((id, if ticket.bound_to(bound) {
                    read(&mut link, &model, rows, &generation, ticket)
                } else {
                    Sample::empty("invalid")
                }));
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
    link.close()?;
    output.result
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
    // TODO(rusty-bends-overhaul): the records of a request are numbered without a gap, and a number no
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
    tx: SyncSender<Message>,
    worker: Option<JoinHandle<Result<(), String>>>,
    generation: Arc<Generation>,
    run: Run,
}

impl Observer {
    fn start(
        worker: impl FnOnce(Receiver<Message>, Arc<Generation>) -> Result<(), String> + Send + 'static,
    ) -> Result<Self, String> {
        let (tx, rx) = sync_channel(16);
        let generation = Arc::new(Generation::default());
        let current = generation.clone();
        let handle = thread::Builder::new()
            .name("direct-observer".into())
            .spawn(move || worker(rx, current))
            .map_err(|e| e.to_string())?;
        Ok(Self {
            tx,
            worker: Some(handle),
            generation,
            run: Run::default(),
        })
    }

    pub(crate) fn begin(&mut self, prompt: usize) {
        self.invalidate(None);
        self.run = Run::of(prompt, None);
    }

    // TODO(rusty-bends-overhaul): The owner advances the generation before
    // each rewrite. An ARC read is published only under an unchanged ticket.
    pub(crate) fn invalidate(&self, bank: Option<bool>) {
        self.generation.overwrite(bank);
    }

    pub(crate) fn sample(&self, rows: u32, odd: bool) {
        let ticket = self.generation.ticket(odd);
        let _ = self.tx.try_send(Message::Read(self.run.step, ticket, rows));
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
        if let Some(step) = self.run.tail.take() {
            self.tx
                .send(Message::Commit(step))
                .map_err(|_| "observer worker stopped")?;
        }
        let (tx, rx) = sync_channel(1);
        self.tx
            .send(Message::Flush(tx))
            .map_err(|_| "observer worker stopped")?;
        rx.recv().map_err(|_| "observer worker did not flush")?
    }

    pub(super) fn close(&mut self) -> Result<(), String> {
        if let Some(worker) = self.worker.take() {
            let _ = self.tx.send(Message::Close);
            worker.join().map_err(|_| "observer worker panicked")??;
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
}

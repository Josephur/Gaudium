//! A single read-only ARC follows retained Direct target rows. The owner
//! never waits for a sample in the token loop. It invalidates the generation
//! before any producer can write again and joins the worker before teardown.
mod frame;
pub(crate) use frame::Reports;
use frame::{Sample, Step};

use super::{fw, options, wire, DagSession, DirectLink, ResidentBuffer, Span};
use crate::observatory;
use g2cf_exec::runtime::Memory;
use std::{
    fs::{File, OpenOptions},
    io::Write,
    os::unix::fs::OpenOptionsExt,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc::{sync_channel, Receiver, SyncSender, TrySendError},
        Arc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const TIMEOUT: Duration = Duration::from_secs(1);
#[derive(Clone, Copy, Debug)]
pub(crate) enum Model {
    Routed,
    Dense { fp8: bool },
}
impl Model {
    fn layers(self) -> usize {
        match self {
            Self::Routed => 40,
            Self::Dense { .. } => 64,
        }
    }
    fn words(self, rows: u32) -> usize {
        match self {
            Self::Routed => 2 * self.layers(),
            Self::Dense { .. } => (self.layers() * rows as usize).div_ceil(2),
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
    model: Model,
    allocation: Span,
    planes: &[Span],
    max_rows: u32,
) -> Result<Vec<u32>, String> {
    let (stride, bytes, align) = match model {
        Model::Routed if max_rows == 1 => (64, 64, 4),
        Model::Dense { .. } if matches!(max_rows, 1 | 8 | 16) => (
            u64::from(fw::OBS_STRIDE),
            2 * u64::from(fw::OBS_CHANNELS),
            32,
        ),
        _ => return Err("invalid Direct observer width".into()),
    };
    if planes.len() != model.layers()
        || planes.len() > fw::OBS_LAYERS as usize
        || max_rows > fw::OBS_ROWS
        || planes.len() * 2 > fw::PARAM_WORDS as usize
        || model.words(max_rows) > fw::RESULT_WORDS as usize
    {
        return Err("Direct observer geometry exceeds mailbox".into());
    }
    let mut params = Vec::with_capacity(planes.len() * 2);
    for (i, &span) in planes.iter().enumerate() {
        let base = span.address();
        if !allocation.contains(span)
            || span.bytes() != u64::from(max_rows) * stride
            || !base.is_multiple_of(align)
            || !wire::in_device_range(base, span.bytes())
            || planes[..i].iter().any(|s| s.overlaps(span))
            || (0..max_rows)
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
        let params = addresses(model, self.allocation.span(), &self.planes, self.max_rows)?;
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
        let mode = match model {
            Model::Routed => fw::OBS_ROUTES,
            Model::Dense { .. } => fw::OBS_DENSE,
        };
        let mut link = DirectLink::open(fd, fw::ARC_OBSERVER, fw::ROLE_OBSERVER)?;
        link.0.request(
            fw::REQ_OBS_CONFIG,
            [mode, self.planes.len() as u32, self.max_rows, 0],
            &params,
            TIMEOUT,
        )?;
        let file = options::get()
            .trace
            .as_ref()
            .map(|path| {
                OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .mode(0o600)
                    .open(path)
                    .map_err(|e| format!("cannot create new observatory trace: {e}"))
            })
            .transpose()?;
        let observer =
            Observer::start(move |rx, generation| run(rx, generation, model, link, file))?;
        eprintln!(
            "[gaudium] Direct observatory on NIC ARC {} ({model:?}, {} layers)",
            fw::ARC_OBSERVER,
            model.layers()
        );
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
    model: Model,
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
    mut link: DirectLink,
    mut output: Option<File>,
) -> Result<(), String> {
    let mut pending = None;
    let mut result = Ok(());
    for command in rx {
        match command {
            Message::Read(id, ticket, rows) => {
                pending = Some((id, read(&mut link, model, rows, &generation, ticket)));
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
                let json = step.json(model, sample);
                if let Some(file) = &mut output {
                    if let Err(e) = writeln!(file, "{json}") {
                        result = Err(format!("observatory trace write failed: {e}"));
                    }
                } else if let Err(e) = observatory::publish(json) {
                    result = Err(e.into());
                }
            }
            Message::Flush(done) => {
                pending = None;
                let _ = done.send(result.clone());
            }
            Message::Close => break,
        }
    }
    link.close()?;
    result
}

pub(crate) struct Observer {
    tx: SyncSender<Message>,
    worker: Option<JoinHandle<Result<(), String>>>,
    generation: Arc<Generation>,
    run: Arc<str>,
    prompt: usize,
    step: u64,
    previous: Duration,
    ttft: Duration,
    dropped: u64,
    tail: Option<Step>,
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
            run: "".into(),
            prompt: 0,
            step: 0,
            previous: Duration::ZERO,
            ttft: Duration::ZERO,
            dropped: 0,
            tail: None,
        })
    }

    pub(crate) fn begin(&mut self, prompt: usize) {
        self.invalidate(None);
        self.prompt = prompt;
        self.run = observatory::new_id().into();
        self.step = 0;
        self.dropped = 0;
        self.previous = Duration::ZERO;
    }

    // TODO(rusty-bends-overhaul): The owner advances the generation before
    // each rewrite. An ARC read is published only under an unchanged ticket.
    pub(crate) fn invalidate(&self, bank: Option<bool>) {
        self.generation.overwrite(bank);
    }

    pub(crate) fn sample(&self, rows: u32, odd: bool) {
        let ticket = self.generation.ticket(odd);
        let _ = self.tx.try_send(Message::Read(self.step, ticket, rows));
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
        if self.step == 0 {
            self.ttft = elapsed;
        }
        if self.tail.take().is_some() {
            self.dropped += 1;
        }
        let step = Step {
            run: self.run.clone(),
            step: self.step,
            prompt: self.prompt,
            position,
            rows,
            committed,
            reused,
            wall: elapsed.saturating_sub(self.previous),
            elapsed,
            ttft: self.ttft,
            target,
            draft,
            dropped: self.dropped,
        };
        self.previous = elapsed;
        self.step += 1;
        if let Err(TrySendError::Full(Message::Commit(step))) =
            self.tx.try_send(Message::Commit(step))
        {
            // Keep the last metadata so even a saturated stream ends with
            // an accurate step number and total loss at the final flush.
            self.tail = Some(step);
        }
    }

    /// Wait only at a request boundary, before handing off the last records.
    pub(crate) fn finish(&mut self) -> Result<(), String> {
        if let Some(step) = self.tail.take() {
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
        let valid = |p: &[Span]| addresses(Model::Routed, owner, p, 1).is_ok();
        assert!(valid(&planes));
        assert!(!valid(&planes[..39]));
        assert!(addresses(Model::Routed, owner, &planes, 2).is_err());
        for (base, n) in [(64, 64), (4001, 64), (4000, 32), (fw::WIN_SPAN - 4, 64)] {
            planes[0] = owner.subspan(base, n).unwrap();
            assert!(!valid(&planes));
        }
        planes[0] = owner.subspan(fw::WIN_SPAN - 64, 64).unwrap();
        assert!(valid(&planes));
        assert!(addresses(Model::Routed, owner.subspan(0, 4096).unwrap(), &planes, 1).is_err());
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
        let model = Model::Dense { fp8: true };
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

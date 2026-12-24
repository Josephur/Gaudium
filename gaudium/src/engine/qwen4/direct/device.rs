//! Sole stock-SCAL owner for the Qwen4 expert replay. No general
//! command upload or foreign device address is accepted. Tier B ABI source
//! HCL 11f9114 dependencies/scal/scal.h. Stream geometry and ordering follow
//! the Tier A Direct SCAL results in G2CFirm 47989d3.

pub(super) mod chain;
pub(super) mod hot;
use super::{Memory, BANK_BYTES, EXPERTS, PAGE, PROGRAMS};
use g2cf_exec::arena::{Arena, Span, SRAM_BYTES};
use g2cf_exec::packets::{Ccb, Completion, Direction, Job, Transfer};
use g2cf_exec::scal::{
    self, Api, BufferInfo, ClusterInfo, CompletionGroupInfoV3, Handle, PoolInfo, StreamInfo,
};
use std::ffi::{c_char, CStr};
use std::io::Write;
use std::path::PathBuf;
use std::ptr;
use std::sync::atomic::{fence, AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const RING: usize = 64 << 10;
const STAGE: usize = 4 << 20;
type Result<T> = std::result::Result<T, String>;
type Lookup = unsafe extern "C" fn(Handle, *const c_char, *mut Handle) -> i32;

fn error(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn check(call: &str, status: i32) -> Result<()> {
    if status == scal::SCAL_SUCCESS {
        Ok(())
    } else {
        Err(format!("Direct SCAL {call} returned {status}"))
    }
}

/// How a [`Lease`] says that the process was asked to stop.
pub(crate) const STOPPED_BEFORE_OPEN: &str = "stop requested before Direct SCAL open";
pub(crate) const STOPPED_BETWEEN_PROGRAMS: &str = "stop requested between Direct SCAL programs";

static OPEN: AtomicBool = AtomicBool::new(false);
/// Set with the first [`Lease`] of this process, and never taken back.
static GRANTED: AtomicBool = AtomicBool::new(false);

/// Whether this process never held a [`Lease`]. Every opener of the card holds one from before the
/// open, so such a process has not touched the card.
// TODO(rusty-bends-overhaul): a process that opened a card is never called untouched.
pub(crate) fn card_untouched() -> bool {
    !GRANTED.load(Ordering::Acquire)
}
pub(crate) struct Exclusive;

impl Drop for Exclusive {
    fn drop(&mut self) {
        OPEN.store(false, Ordering::Release);
    }
}

// A normal server can be a queue member. This isolated process requires
// a live grant from its parent even when live reporting is disabled.
// TODO(rusty-bends-overhaul): Only the unexpired named lease may publish new work.
fn granted(record: &str, owner: &str, now: u64) -> bool {
    let mut owners = record.lines().filter_map(|l| l.strip_prefix("owner="));
    let mut deadlines = record
        .lines()
        .filter_map(|l| l.strip_prefix("lease_until="));
    !owner.is_empty()
        && owners.next() == Some(owner)
        && owners.next().is_none()
        && deadlines
            .next()
            .and_then(|s| s.parse::<u64>().ok())
            .is_some_and(|t| t >= now)
        && deadlines.next().is_none()
        && !record
            .lines()
            .any(|l| l.strip_prefix("stuck=").is_some_and(|s| !s.is_empty()))
}

// TODO(rusty-bends-overhaul): a renewal may change the expiry, but a
// replacement ticket with the same owner name belongs to a different PID.
fn same_ticket(holder:&str, parent:Option<u32>)->bool{
    let Some(pid)=parent else{return true};
    let mut pids=holder.lines().filter_map(|l|l.strip_prefix("pid="));
    pid>0 && pids.next().and_then(|s|s.parse::<u32>().ok())==Some(pid) && pids.next().is_none()
}

// The expiry of a granted record, which `granted` requires to be unique.
fn expiry(record: &str) -> Option<u64> {
    record
        .lines()
        .find_map(|l| l.strip_prefix("lease_until="))
        .and_then(|s| s.parse().ok())
}

// A granted record read this recently stands for the holder file between
// programs. Its expiry is still compared with the clock on every check, so
// only a changed owner, ticket or stuck mark can take this long to be seen.
// Reading the file costs about 5 us, against programs of 0.2 to 2 ms.
const REREAD: Duration = Duration::from_millis(5);

pub(crate) struct Lease {
    parent: Option<u32>,
    owner: String,
    holder: PathBuf,
    // When the last granted record was read, and its expiry.
    last: std::sync::Mutex<Option<(Instant, u64)>>,
}

impl Lease {
    // TODO(rusty-bends-overhaul): All SCAL entry points hold this guard through final drain and context teardown.
    pub(crate) fn acquire() -> Result<(Exclusive, Self)> {
        Self::acquire_for(None)
    }

    pub(crate) fn acquire_for(parent: Option<u32>) -> Result<(Exclusive, Self)> {
        if crate::signals::term_requested() {
            return Err(STOPPED_BEFORE_OPEN.into());
        }
        OPEN.compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| "Direct SCAL already active")?;
        let exclusive = Exclusive;
        let lease = Lease {
            parent,
            owner: std::env::var("GAUDI_CARD_OWNER").map_err(error)?,
            holder: PathBuf::from(
                std::env::var_os("GAUDI_CARDLOCK_DIR")
                    .ok_or("Direct SCAL requires GAUDI_CARDLOCK_DIR")?,
            )
            .join("holder"),
            last: std::sync::Mutex::new(None),
        };
        if let Some(reason) = crate::live_report::card_lock_refusal() {
            return Err(reason);
        }
        lease.verify()?;
        GRANTED.store(true, Ordering::Release);
        Ok((exclusive, lease))
    }

    // Only at a completed program boundary, never in the middle of a
    // submission, its completion wait or owner teardown.
    pub(crate) fn before_program(&self) -> Result<()> {
        if crate::signals::term_requested() {
            return Err(STOPPED_BETWEEN_PROGRAMS.into());
        }
        self.verify()
    }

    pub(crate) fn verify(&self) -> Result<()> {
        let mut last = self.last.lock().map_err(error)?;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(error)?
            .as_secs();
        if let Some((at, until)) = *last {
            if until >= now && at.elapsed() < REREAD {
                return Ok(());
            }
        }
        *last = None;
        let record = std::fs::read_to_string(&self.holder).map_err(error)?;
        if !granted(&record, &self.owner, now) || !same_ticket(&record,self.parent) {
            return Err("Direct SCAL requires an active gaudi-card grant".into());
        }
        *last = expiry(&record).map(|until| (Instant::now(), until));
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Buffer {
    handle: Handle,
    info: BufferInfo,
    size: u64,
}

#[derive(Clone, Copy, PartialEq)]
enum Pool {
    Host,
    Command,
    Weights,
}

// TODO(rusty-bends-overhaul): An allocation fits its pool at the same offset in both address spaces.
fn validate_buffer(pool: PoolInfo, b: Buffer, align: u64, kind: Pool) -> Result<()> {
    let va = b.info.device_address;
    let off = va
        .checked_sub(pool.device_base_address)
        .ok_or("buffer below SCAL pool")?;
    if va == 0
        || b.size == 0
        || !align.is_power_of_two()
        || va % align != 0
        || va.checked_add(b.size).is_none()
        || off.checked_add(b.size).is_none_or(|e| e > pool.total_size)
    {
        return Err("unaligned or out-of-pool SCAL allocation".into());
    }
    if kind == Pool::Host {
        let cpu = b.info.host_address as usize;
        if pool.host_base_address.is_null()
            || cpu == 0
            || cpu.checked_add(b.size as usize).is_none()
            || (pool.host_base_address as usize).checked_add(off as usize) != Some(cpu)
        {
            return Err("inconsistent SCAL host mapping".into());
        }
    } else {
        Arena::hbm(va, b.size).map_err(error)?;
        // Only the command pages are dereferenced through an ARC core address.
        if kind == Pool::Weights {
            return Ok(());
        }
        let core = b.info.core_address;
        if core == 0
            || core != va as u32
            || pool
                .core_base_address
                .checked_add(u32::try_from(off).map_err(error)?)
                != Some(core)
            || core
                .checked_add(u32::try_from(b.size - 1).map_err(error)?)
                .is_none()
        {
            return Err("inconsistent SCAL command mapping".into());
        }
    }
    Ok(())
}

fn drained(info: i32, observed: u64, target: u64) -> bool {
    info == scal::SCAL_SUCCESS && observed >= target
}

struct Context {
    api: Api,
    fd: i32,
    handle: Handle,
    sync: Box<[u32; 16]>,
    buffers: Vec<Handle>,
    lease: Lease,
    // Each public operation completes before returning. The outstanding
    // target is retained separately so unwinding also waits before release.
    pending: Option<(Handle, u64)>,
    _exclusive: Exclusive,
}

impl Context {
    fn open() -> Result<Self> {
        let (exclusive, lease) = Lease::acquire()?;
        // Keep both loader references alive through the pinned hash, stock configuration
        // and libSynapse exclusion checks, and until all handles have been destroyed.
        let api = Api::load()?;
        g2cf_exec::runtime::preflight().map_err(error)?;
        lease.verify()?;
        // SAFETY: granted isolated process, first Gaudi 2, no foreign context.
        let fd = unsafe { (api.hlthunk_open)(scal::HLTHUNK_DEVICE_GAUDI2, ptr::null()) };
        // These raw calls bypass the SDK's session callbacks.
        crate::signals::reassert();
        if fd < 0 {
            return Err(format!("Direct SCAL open returned {fd}"));
        }
        let mut owner = Self {
            api,
            fd,
            handle: ptr::null_mut(),
            sync: Box::new(scal::GAUDI2_COMPUTE_CONFIG),
            buffers: Vec::with_capacity(5),
            lease,
            pending: None,
            _exclusive: exclusive,
        };
        let mut handle = ptr::null_mut();
        // SAFETY: fd and the aligned configuration union live until shutdown.
        unsafe {
            if (owner.api.hlthunk_get_device_name_from_fd)(fd) != scal::HLTHUNK_DEVICE_GAUDI2 {
                return Err("Direct SCAL needs Gaudi 2".into());
            }
            let status = (owner.api.scal_init)(
                fd,
                c":/default.json".as_ptr(),
                &mut handle,
                owner.sync.as_mut_ptr().cast(),
            );
            crate::signals::reassert();
            check("init", status)?;
        }
        if handle.is_null() {
            return Err("SCAL init returned no instance".into());
        }
        owner.handle = handle;
        Ok(owner)
    }

    fn lookup(&self, call: Lookup, name: &CStr) -> Result<Handle> {
        let mut result = ptr::null_mut();
        // SAFETY: all lookups take this instance and a C string, writing one opaque handle.
        check(&name.to_string_lossy(), unsafe {
            call(self.handle, name.as_ptr(), &mut result)
        })?;
        if result.is_null() {
            return Err(format!("no SCAL handle for {name:?}"));
        }
        Ok(result)
    }

    fn allocate(&mut self, kind: Pool, size: u64, align: u64) -> Result<Buffer> {
        let name = match kind {
            Pool::Host => c"host_shared",
            Pool::Command => c"hbm_shared",
            Pool::Weights => c"global_hbm",
        };
        let pool = self.lookup(self.api.scal_get_pool_handle_by_name, name)?;
        let mut p = PoolInfo::default();
        let mut b = Buffer {
            handle: ptr::null_mut(),
            info: BufferInfo::default(),
            size,
        };
        // SAFETY: each pool is owned by this instance. Record the buffer immediately
        // so a subsequent validation failure still releases it at context teardown.
        unsafe {
            check("pool info", (self.api.scal_pool_get_info)(pool, &mut p))?;
            if p.scal != self.handle || p.free_size < size {
                return Err(format!("foreign or short SCAL pool {name:?}"));
            }
            check(
                "allocation",
                (self.api.scal_allocate_aligned_buffer)(pool, size, align, &mut b.handle),
            )?;
            if b.handle.is_null() {
                return Err("SCAL returned a null allocation".into());
            }
            self.buffers.push(b.handle);
            check(
                "buffer info",
                (self.api.scal_buffer_get_info)(b.handle, &mut b.info),
            )?;
        }
        if b.info.pool != pool {
            return Err("SCAL returned an allocation from a different pool".into());
        }
        validate_buffer(p, b, align, kind)?;
        Ok(b)
    }

    // TODO(rusty-bends-overhaul): Never reuse or release a mapping while its completion is pending.
    fn drain(&mut self) -> Result<()> {
        let Some((cg, target)) = self.pending else {
            return Ok(());
        };
        let mut delayed = false;
        loop {
            let mut observed = CompletionGroupInfoV3::default();
            // SAFETY: CG and all DMA mappings stay alive through a confirmed completion.
            let (wait, info) = unsafe {
                (
                    (self.api.scal_completion_group_wait)(cg, target, 2_000_000),
                    (self.api.scal_completion_group_get_infoV3)(cg, &mut observed),
                )
            };
            if drained(info, observed.current_value, target) {
                fence(Ordering::SeqCst);
                self.pending = None;
                if delayed || wait != 0 || observed.current_value != target {
                    return Err(format!("Direct SCAL completion {} for target {target}, wait={wait}, delayed={delayed}", observed.current_value));
                }
                return Ok(());
            }
            if !delayed {
                let _ = writeln!(std::io::stderr(), "Direct SCAL holding lease and mappings for completion {target}, wait={wait}, info={info}, observed={}", observed.current_value);
                delayed = true;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }

    fn shutdown(&mut self) -> Result<()> {
        let mut status = self.drain();
        // SAFETY: all three streams are idle. Free children before the instance,
        // then the fd. Null and -1 track partial construction and explicit close.
        unsafe {
            for h in self.buffers.drain(..).rev() {
                status = status.and(check("free", (self.api.scal_free_buffer)(h)));
            }
            if !self.handle.is_null() {
                (self.api.scal_destroy)(self.handle);
                crate::signals::reassert();
                self.handle = ptr::null_mut();
            }
            if self.fd >= 0 {
                status = status.and(check("close", (self.api.hlthunk_close)(self.fd)));
                crate::signals::reassert();
                self.fd = -1;
            }
        }
        status
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        if let Err(e) = self.shutdown() {
            let _ = writeln!(std::io::stderr(), "Direct SCAL teardown failed: {e}");
        }
    }
}

struct Queue {
    stream: Handle,
    group: Handle,
    ring: Buffer,
    pi: u32,
    alignment: u32,
    completion: Completion,
    counter: u64,
}

// TODO(rusty-bends-overhaul): One padded CCB leaves a fetch of headroom even across wrap.
fn ring_write(pi: u32, bytes: usize, alignment: u32) -> Result<(usize, usize, u32)> {
    if !alignment.is_power_of_two()
        || alignment > 256
        || bytes == 0
        || bytes > RING - 256
        || bytes % alignment.max(4) as usize != 0
        || pi % alignment.max(4) != 0
    {
        return Err("invalid SCAL command ring write".into());
    }
    let start = pi as usize % RING;
    Ok((
        start,
        bytes.min(RING - start),
        pi.checked_add(bytes as u32).ok_or("PI overflow")?,
    ))
}

// TODO(rusty-bends-overhaul): Each channel's signal advances only its own V3 group by one.
fn binding(
    stream: StreamInfo,
    cg: CompletionGroupInfoV3,
    ring: Handle,
    index: u32,
) -> Result<Completion> {
    if stream.scheduler_handle.is_null()
        || cg.scheduler_handle != stream.scheduler_handle
        || stream.control_core_buffer != ring
        || ring.is_null()
        || stream.index != index
        || cg.index_in_scheduler != index
        || stream.current_pi != 0
        || cg.current_value != 0
        || stream.is_direct_mode != 0
        || cg.is_direct_mode != 0
        || cg.num_slave_schedulers != 0
        || cg.tdr_enabled > 1
        || cg.force_order > 1
        || cg.sos_num != if index == 1 { 128 } else { 4 }
        || (index == 1 && (cg.force_order, cg.force_order_inc_value) != (1, 1))
    {
        return Err(format!(
            "unsupported Direct SCAL stream or completion group {index}"
        ));
    }
    Ccb::new(0, stream.command_alignment, stream.submission_alignment).map_err(error)?;
    Ok(Completion {
        index,
        tdr: cg.tdr_enabled == 1,
        force_order_inc: if cg.force_order == 1 {
            cg.force_order_inc_value
        } else {
            0
        },
    })
}

// TODO(rusty-bends-overhaul): Every enclosed outer barrier adds one CG increment within the 128-credit window.
fn completion_target(current: u64, increments: usize) -> Result<u64> {
    if !matches!(increments, 1 | EXPERTS) {
        return Err("unsupported W12 batch size".into());
    }
    current
        .checked_add(increments as u64)
        .ok_or_else(|| "completion counter overflow".into())
}

impl Queue {
    fn create(ctx: &mut Context, name: &CStr, completion_name: &CStr, index: u32) -> Result<Self> {
        let stream = ctx.lookup(ctx.api.scal_get_stream_handle_by_name, name)?;
        let group = ctx.lookup(
            ctx.api.scal_get_completion_group_handle_by_name,
            completion_name,
        )?;
        let mut alignment = 0;
        // SAFETY: stream is a scheduler handle from this context.
        check("ring alignment", unsafe {
            (ctx.api.scal_stream_get_commands_buffer_alignment)(stream, &mut alignment)
        })?;
        if !alignment.is_power_of_two() || alignment as usize > RING {
            return Err("unsupported SCAL ring alignment".into());
        }
        let ring = ctx.allocate(Pool::Host, RING as u64, RING as u64)?;
        let mut info = StreamInfo::default();
        let mut cg = CompletionGroupInfoV3::default();
        // SAFETY: ring stays pinned. Query stream alignment only after binding
        // its buffer, per scal.h. Outputs have the pinned V3 ABI.
        unsafe {
            check(
                "ring bind",
                (ctx.api.scal_stream_set_commands_buffer)(stream, ring.handle),
            )?;
            check(
                "stream info",
                (ctx.api.scal_stream_get_info)(stream, &mut info),
            )?;
            check(
                "group info",
                (ctx.api.scal_completion_group_get_infoV3)(group, &mut cg),
            )?;
        }
        Ok(Self {
            stream,
            group,
            ring,
            pi: 0,
            alignment: info.submission_alignment,
            counter: 0,
            completion: binding(info, cg, ring.handle, index)?,
        })
    }

    /// Host interval from the PI submission through the final observed
    /// completion. Excludes the lease check and CCB preparation.
    fn run(
        &mut self,
        ctx: &mut Context,
        increments: usize,
        fill: impl FnOnce(
            &mut Ccb,
            Completion,
        ) -> std::result::Result<(), g2cf_exec::packets::PacketError>,
    ) -> Result<Duration> {
        ctx.lease.verify()?;
        if ctx.pending.is_some() {
            return Err("previous SCAL submission still outstanding".into());
        }
        let mut ccb = Ccb::new(self.pi, 256, self.alignment).map_err(error)?;
        fill(&mut ccb, self.completion).map_err(error)?;
        let words = ccb.finish().map_err(error)?;
        let n = std::mem::size_of_val(words.as_slice());
        let (offset, first, next) = ring_write(self.pi, n, self.alignment)?;
        let target = completion_target(self.counter, increments)?;
        let ring = self.ring.info.host_address.cast::<u8>();
        let src = words.as_ptr().cast::<u8>();
        // SAFETY: little-endian host, bounds from ring_write. The CPU is the
        // sole producer and the device has completed the previous command.
        unsafe {
            ptr::copy_nonoverlapping(src, ring.add(offset), first);
            ptr::copy_nonoverlapping(src.add(first), ring, n - first);
        }
        fence(Ordering::SeqCst);
        let submitted = Instant::now();
        // SAFETY: one aligned PI publication to the bound ring. No fallible
        // operations after a successful publish until ctx owns its target.
        check("stream submit", unsafe {
            (ctx.api.scal_stream_submit)(self.stream, next, self.alignment)
        })?;
        ctx.pending = Some((self.group, target));
        self.pi = next;
        self.counter = target;
        ctx.drain()?;
        Ok(submitted.elapsed())
    }
}

// TODO(rusty-bends-overhaul): A page is executable only after exact upload and independent D2H verification.
#[derive(Clone, Copy)]
enum PageState {
    Empty,
    Written,
    Verified(Job),
}

fn page_index(pages: Span, span: Span) -> Result<usize> {
    if !pages.contains(span) || span.bytes() != PAGE || span.address() % PAGE != 0 {
        return Err("expected one owned, aligned EW12 command page".into());
    }
    let index = ((span.address() - pages.address()) / PAGE) as usize;
    if index >= PROGRAMS {
        return Err("EW12 command index out of range".into());
    }
    Ok(index)
}

fn matches_job(state: PageState, j: Job) -> bool {
    let PageState::Verified(want) = state else {
        return false;
    };
    j.program == want.program
        && j.program_bytes == want.program_bytes
        && j.group == want.group
        && j.completions == want.completions
        && j.context == want.context
        && j.ecb == want.ecb
        && j.per_engine == want.per_engine
}

// TODO(rusty-bends-overhaul): One publication targets either a single known job
// or a full ordered bank. Mixing placements could overwrite an earlier output.
fn verified_batch(state: &[PageState; PROGRAMS], jobs: &[Job]) -> bool {
    match jobs {
        [job] => state.iter().any(|&s| matches_job(s, *job)),
        group if group.len() == EXPERTS => state
            .chunks_exact(EXPERTS)
            .any(|bank| bank.iter().zip(group).all(|(&s, &j)| matches_job(s, j))),
        _ => false,
    }
}

pub(super) struct Device {
    ctx: Context,
    queues: [Queue; 3],
    staging: Buffer,
    memory: Memory,
    signals: u32,
    state: [PageState; PROGRAMS],
}

impl Device {
    pub(super) fn open() -> Result<Self> {
        let mut ctx = Context::open()?;
        let mme = ctx.lookup(ctx.api.scal_get_cluster_handle_by_name, c"mme")?;
        let mut cluster = ClusterInfo::default();
        // SAFETY: the live cluster and instance belong to ctx.
        let usable = unsafe {
            check(
                "MME discovery",
                (ctx.api.scal_cluster_get_info)(mme, &mut cluster),
            )?;
            (ctx.api.scal_get_sram_size)(ctx.handle) as u64
        };
        if usable != SRAM_BYTES
            || cluster.num_engines != 2
            || cluster.num_completions != 4
            || cluster.engines[..2].iter().any(|h| h.is_null())
            || cluster.engines[0] == cluster.engines[1]
        {
            return Err("expected 48 MiB SRAM and two MMEs with four signals".into());
        }
        let sram = Arena::sram(usable).map_err(error)?.backing();
        let queues = [
            Queue::create(&mut ctx, c"compute1", c"compute_completion_queue1", 1)?,
            Queue::create(&mut ctx, c"pdma_tx0", c"pdma_tx_completion_queue0", 6)?,
            Queue::create(&mut ctx, c"pdma_rx0", c"pdma_rx_completion_queue0", 3)?,
        ];
        let staging = ctx.allocate(Pool::Host, STAGE as u64, PAGE)?;
        let commands = ctx.allocate(Pool::Command, PROGRAMS as u64 * PAGE, PAGE)?;
        let weights = ctx.allocate(Pool::Weights, BANK_BYTES, PAGE)?;
        let weights = Arena::hbm(weights.info.device_address, weights.size)
            .map_err(error)?
            .backing();
        let pages = Arena::hbm(commands.info.device_address, commands.size)
            .map_err(error)?
            .backing();
        Ok(Self {
            ctx,
            queues,
            staging,
            memory: Memory::new(sram, pages, weights)?,
            signals: cluster.num_completions,
            state: [PageState::Empty; PROGRAMS],
        })
    }

    pub(super) fn memory(&self) -> Memory {
        self.memory
    }
    pub(super) fn mme_signals(&self) -> u32 {
        self.signals
    }

    pub(super) fn upload(&mut self, dst: Span, data: &[u8]) -> Result<()> {
        if dst.bytes() != data.len() as u64 {
            return Err("EW12 upload length mismatch".into());
        }
        let page = if self.memory.sram.contains(dst) || self.memory.weights.contains(dst) {
            None
        } else {
            let i = page_index(self.memory.pages, dst)?;
            self.state[i] = PageState::Empty;
            let (_, expected) = super::command(self.memory, i, self.signals)?;
            if expected != data {
                return Err("refusing unrecognized EW12 command bytes".into());
            }
            Some(i)
        };
        self.transfer_to(dst, data)?;
        if let Some(i) = page {
            self.state[i] = PageState::Written;
        }
        Ok(())
    }

    // Private transport. Callers must first bind the destination to a checked allocation.
    fn transfer_to(&mut self, dst: Span, data: &[u8]) -> Result<()> {
        if data.len() as u64 != dst.bytes() {
            return Err("Direct-SCAL upload length mismatch".into());
        }
        for (i, chunk) in data.chunks(STAGE).enumerate() {
            let tx = Transfer {
                src: self.staging.info.device_address,
                dst: dst.address() + (i * STAGE) as u64,
                bytes: chunk.len() as u32,
            };
            // SAFETY: one drained transfer at a time, chunk fits staging and dst.
            unsafe {
                ptr::copy_nonoverlapping(
                    chunk.as_ptr(),
                    self.staging.info.host_address.cast(),
                    chunk.len(),
                )
            };
            self.queues[1].run(&mut self.ctx, 1, |ccb, cg| {
                ccb.pdma(Direction::HostToDevice, cg, &[tx])
            })?;
        }
        Ok(())
    }

    pub(super) fn download(&mut self, src: Span) -> Result<Vec<u8>> {
        let page = if self.memory.sram.contains(src) || self.memory.weights.contains(src) {
            None
        } else {
            let i = page_index(self.memory.pages, src)?;
            if matches!(self.state[i], PageState::Empty) {
                return Err("EW12 command page has not been written".into());
            }
            self.state[i] = PageState::Written;
            Some(i)
        };
        let out = self.transfer_from(src)?;
        if let Some(i) = page {
            let (job, expected) = super::command(self.memory, i, self.signals)?;
            if out != expected {
                self.state[i] = PageState::Empty;
                return Err(format!("EW12 command page {i} failed readback"));
            }
            self.state[i] = PageState::Verified(job);
        }
        Ok(out)
    }

    fn transfer_from(&mut self, src: Span) -> Result<Vec<u8>> {
        let mut out = vec![0; src.bytes() as usize];
        let stage = self.staging.info.host_address.cast::<u8>();
        for (i, chunk) in out.chunks_mut(STAGE).enumerate() {
            let rx = Transfer {
                src: src.address() + (i * STAGE) as u64,
                dst: self.staging.info.device_address,
                bytes: chunk.len() as u32,
            };
            // SAFETY: drain before reusing the staging buffer. Poison it before
            // each receive so stale bytes cannot verify the preceding upload.
            unsafe { ptr::write_bytes(stage, 0xcb, chunk.len()) };
            self.queues[2].run(&mut self.ctx, 1, |ccb, cg| {
                ccb.pdma(Direction::DeviceToHost, cg, &[rx])
            })?;
            // SAFETY: the transfer's completion and CPU fence precede this read.
            unsafe { ptr::copy_nonoverlapping(stage, chunk.as_mut_ptr(), chunk.len()) };
        }
        Ok(out)
    }

    /// Each expert has its own destination, program page and outer barrier.
    /// The eight-barrier form publishes once and waits for the final ordered credit.
    pub(super) fn compute(&mut self, jobs: &[Job]) -> Result<Duration> {
        if !verified_batch(&self.state, jobs) {
            return Err("EW12 batch requires a verified command page per expert".into());
        }
        self.queues[0].run(&mut self.ctx, jobs.len(), |ccb, cg| {
            for job in jobs {
                ccb.compute(cg.index, cg, std::slice::from_ref(job))?;
            }
            Ok(())
        })
    }

    pub(super) fn close(mut self) -> Result<()> {
        self.ctx.shutdown()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wait_counts_barriers_and_rejects_wrap_or_partial_groups() {
        assert_eq!(completion_target(7, 1).unwrap(), 8);
        assert_eq!(completion_target(7, 8).unwrap(), 15);
        assert_eq!(completion_target(u64::MAX - 8, 8).unwrap(), u64::MAX);
        assert!(completion_target(u64::MAX - 7, 8).is_err());
        for n in [0, 2, 7, 9, 128] {
            assert!(completion_target(0, n).is_err());
        }
    }

    #[test]
    fn queued_worker_must_keep_its_parent_ticket() {
        for suffix in ["", "pid=3", "pid=0", "pid=bad", "pid=13\npid=13", "pid=13\npid=0"] {
            let record=format!("owner=gaudium\nlease_until=99\n{suffix}");
            assert!(!same_ticket(&record, Some(13)));
            assert!(same_ticket(&record, None));
        }
        assert!(same_ticket("pid=13\nowner=x", Some(13)));
    }

    #[test]
    fn only_a_current_unambiguous_grant_can_publish() {
        let holder = "owner=one\nlease_until=20\n";
        assert!(granted(holder, "one", 20));
        assert!(!granted(holder, "one", 21));
        assert!(!granted(holder, "two", 10));
        assert!(!granted("owner=\nlease_until=20", "", 10));
        for bad in ["stuck=1", "owner=one", "owner=two", "lease_until=99"] {
            assert!(!granted(&format!("{holder}{bad}"), "one", 10));
        }
    }

    #[test]
    fn a_recent_grant_stands_in_for_the_holder_file() {
        let dir = std::env::temp_dir().join(format!("gaudium-lease-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let holder = dir.join("holder");
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
        let lease = Lease {
            parent: Some(13),
            owner: "one".into(),
            holder: holder.clone(),
            last: std::sync::Mutex::new(None),
        };
        std::fs::write(&holder, format!("owner=one\npid=13\nlease_until={}\n", now + 600)).unwrap();
        lease.verify().unwrap();
        // A revoked grant is read again once the reuse interval has passed.
        std::fs::write(&holder, format!("owner=one\npid=13\nlease_until={}\nstuck=1\n", now + 600))
            .unwrap();
        std::thread::sleep(REREAD);
        assert!(lease.verify().is_err());
        assert!(lease.last.lock().unwrap().is_none());
        // A grant that has expired is refused without reading the file.
        std::fs::write(&holder, format!("owner=one\npid=13\nlease_until={}\n", now + 600)).unwrap();
        lease.verify().unwrap();
        *lease.last.lock().unwrap() = Some((Instant::now(), now - 1));
        std::fs::remove_file(&holder).unwrap();
        assert!(lease.verify().is_err());
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn ring_wrap_preserves_one_fetch_and_completion_requires_observation() {
        assert_eq!(ring_write(65504, 64, 32).unwrap(), (65504, 32, 65568));
        assert_eq!(ring_write(65536, 256, 256).unwrap(), (0, 256, 65792));
        for (p, n, a) in [
            (4, 4, 0),
            (1, 16, 4),
            (0, RING, 4),
            (0, 5, 1),
            (u32::MAX - 3, 4, 4),
        ] {
            assert!(ring_write(p, n, a).is_err());
        }
        assert!(!drained(1, 101, 100));
        assert!(!drained(0, 99, 100));
        assert!(drained(0, 100, 100));
    }

    #[test]
    fn mapping_requires_the_correct_end_and_arc_low_word() {
        let pool = PoolInfo {
            device_base_address: 0x1001_6000_5200_0000,
            core_base_address: 0x5200_0000,
            total_size: PAGE * 2,
            ..Default::default()
        };
        let mut b = Buffer {
            info: BufferInfo {
                device_address: pool.device_base_address + PAGE,
                core_address: pool.core_base_address + PAGE as u32,
                ..Default::default()
            },
            handle: ptr::null_mut(),
            size: PAGE,
        };
        validate_buffer(pool, b, PAGE, Pool::Command).unwrap();
        assert!(validate_buffer(pool, b, PAGE, Pool::Host).is_err());
        assert!(validate_buffer(pool, b, PAGE * 2, Pool::Command).is_err());
        assert!(validate_buffer(
            pool,
            Buffer {
                size: PAGE + 1,
                ..b
            },
            PAGE,
            Pool::Command
        )
        .is_err());
        b.info.core_address += 4;
        validate_buffer(pool, b, PAGE, Pool::Weights).unwrap();
        assert!(validate_buffer(
            pool,
            Buffer {
                size: PAGE + 1,
                ..b
            },
            PAGE,
            Pool::Weights
        )
        .is_err());
        assert!(validate_buffer(pool, b, PAGE, Pool::Command).is_err());
    }

    #[test]
    fn v3_credit_and_scheduler_must_belong_to_the_bound_ring() {
        let ring: Handle = ptr::dangling_mut();
        let stream = StreamInfo {
            scheduler_handle: ring,
            control_core_buffer: ring,
            index: 1,
            command_alignment: 256,
            submission_alignment: 4,
            ..Default::default()
        };
        let cg = CompletionGroupInfoV3 {
            scheduler_handle: ring,
            index_in_scheduler: 1,
            sos_num: 128,
            force_order: 1,
            force_order_inc_value: 1,
            ..Default::default()
        };
        assert_eq!(binding(stream, cg, ring, 1).unwrap().force_order_inc, 1);
        for bad in [
            CompletionGroupInfoV3 {
                force_order_inc_value: 0,
                ..cg
            },
            CompletionGroupInfoV3 {
                current_value: 1,
                ..cg
            },
            CompletionGroupInfoV3 {
                scheduler_handle: ptr::null_mut(),
                ..cg
            },
            CompletionGroupInfoV3 {
                index_in_scheduler: 3,
                ..cg
            },
        ] {
            assert!(binding(stream, bad, ring, 1).is_err());
        }
    }

    #[test]
    fn batch_requires_one_complete_verified_bank() {
        let memory = super::super::test_memory();
        let jobs: [Job; PROGRAMS] =
            std::array::from_fn(|i| super::super::command(memory, i, 4).unwrap().0);
        let mut state = jobs.map(PageState::Verified);
        assert!(verified_batch(&state, &jobs[..EXPERTS]));
        assert!(verified_batch(&state, &jobs[EXPERTS..]));
        assert!(verified_batch(&state, &jobs[PROGRAMS - 1..]));
        assert!(!verified_batch(&state, &[]));
        assert!(!verified_batch(&state, &jobs[..2]));
        assert!(!verified_batch(&state, &jobs[1..=EXPERTS]));
        assert!(!verified_batch(&state, &jobs));
        state[EXPERTS] = PageState::Written;
        assert!(!verified_batch(&state, &jobs[EXPERTS..]));
    }

    #[test]
    fn job_requires_matching_verified_page_and_all_fields() {
        let memory = super::super::test_memory();
        let Memory { pages, sram, .. } = memory;
        assert_eq!(
            page_index(pages, pages.subspan(7 * PAGE, PAGE).unwrap()).unwrap(),
            7
        );
        assert!(page_index(pages, pages.subspan(1, PAGE).unwrap()).is_err());
        assert!(page_index(pages, pages).is_err());
        assert!(page_index(pages, sram.subspan(0, PAGE).unwrap()).is_err());
        let (j, _) = super::super::command(memory, 0, 4).unwrap();
        let valid = PageState::Verified(j);
        assert!(!matches_job(PageState::Empty, j));
        assert!(!matches_job(PageState::Written, j));
        assert!(matches_job(valid, j));
        for bad in [
            Job {
                program: j.program + PAGE,
                ..j
            },
            Job {
                program_bytes: 0,
                ..j
            },
            Job { context: None, ..j },
            Job {
                completions: 2,
                ..j
            },
            Job {
                ecb: j.ecb + 256,
                ..j
            },
            Job {
                per_engine: false,
                ..j
            },
            Job {
                group: g2cf_exec::packets::Group::Tpc,
                ..j
            },
        ] {
            assert!(!matches_job(valid, bad));
        }
    }
}

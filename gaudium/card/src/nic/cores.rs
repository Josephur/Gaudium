//! The engine's link to the NIC cores that run its firmware: each core's data memory mapped into
//! the process, the one-request mailbox in it, and the core's session state.
//!
//! The driver exposes every engine core's data memory as a block a process may map (the runtime
//! maps them the same way). The engine maps the blocks of the cores that have a role, checks
//! that its firmware runs there (magic, interface version, state, role, start acknowledgement,
//! a moving heartbeat and an answered ping), and from then on talks to a core only through the
//! mailbox: it writes parameter words and a request, the core writes result words and an
//! acknowledgement. The engine never waits on a core from a decode loop: requests are sent by
//! the feature threads of `nic::insight`.
//!
//! Which word of a mapped block may be read or written is the verified `fr_obj_readable` /
//! `fr_obj_offset` (one word of a device block); a core's session (`nc_core_step`,
//! `nc_may_work`) decides whether it is sent anything.

use std::ffi::c_int;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::layout::{self as fw, block};
use crate::synapse::hw_block::{map_hw_block, unmap_hw_block};
use crate::verified as v;

/// The device block of NIC port 0's core; port `n`'s is at `+ (n / 2) * 0x80000 + (n % 2) *
/// 0x20000` (the driver's register map: two queue managers per NIC macro).
pub const DCCM0_BASE: u64 = 0x1000_007F_FD41_0000;

/// The device block that holds the data memory of the core with ARC number `arc` (45..=68).
pub fn dccm_block(arc: u32) -> Option<u64> {
    let n = u64::from(arc.checked_sub(fw::ARC_RADAR)?);
    (n < 24).then(|| DCCM0_BASE + (n / 2) * 0x8_0000 + (n % 2) * 0x2_0000)
}

/// What a request came back with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Ack {
    /// TIMER0 cycles the core spent on the request (976 MHz); the interface version for a ping.
    pub value: u32,
    pub extra: u32,
}

/// One core's mapped data memory and session.
pub struct CoreLink {
    base: *mut u32,
    bytes: u64,
    seq: u32,
    state: v::NcCore,
    pub arc: u32,
    pub role: u32,
    /// Why the core went out of use, once it has.
    pub trouble: Option<String>,
}

// SAFETY: the mapping is used by one thread at a time (the link sits in a `Mutex`).
unsafe impl Send for CoreLink {}

impl CoreLink {
    fn word_at(&self, off: u64) -> Option<usize> {
        let i = off / 4;
        (off % 4 == 0 && v::fr_obj_readable(i, 4, self.bytes)).then(|| v::fr_obj_offset(i, 4) as usize)
    }

    fn rd(&self, off: u64) -> u32 {
        match self.word_at(off) {
            // SAFETY: `fr_obj_readable` keeps the whole word inside the mapped block.
            Some(o) => unsafe { (self.base as *const u8).add(o).cast::<u32>().read_volatile() },
            None => 0,
        }
    }

    fn wr(&self, off: u64, val: u32) {
        if let Some(o) = self.word_at(off) {
            // SAFETY: as in `rd`; the block is mapped read-write.
            unsafe { (self.base as *mut u8).add(o).cast::<u32>().write_volatile(val) }
        }
    }

    fn blk(&self, field: u64) -> u32 {
        self.rd(fw::BLOCK_OFF + field)
    }

    fn step(&mut self, e: v::NcEvent) {
        self.state = v::nc_core_step(self.state, e);
    }

    /// Takes the core out of use. `e`: `NcTrouble` when the core answered (a refusal, a wrong
    /// answer) or halted (a fault), `NcSilent` when a request is still unanswered.
    fn fail(&mut self, e: v::NcEvent, why: String) -> String {
        self.step(e);
        if self.trouble.is_none() {
            eprintln!("[gaudium] NIC core {} is out of use: {why}", self.arc);
            self.trouble = Some(why.clone());
        }
        why
    }

    /// May this core be sent work on device memory (it accepted a configuration and nothing
    /// went wrong since)?
    pub fn may_work(&self) -> bool {
        v::nc_admits(self.state, v::NcAsk::NcAskWork)
    }

    /// May this core be configured (it is verified and not out of use)?
    pub fn usable(&self) -> bool {
        v::nc_admits(self.state, v::NcAsk::NcAskConfig)
    }

    /// Is the core known to read no device memory any more (`nc_quiet`)?
    pub fn quiet(&self) -> bool {
        v::nc_quiet(self.state)
    }

    /// What the image does beyond the first one of its interface version (`fw::CAP_*`).
    pub fn caps(&self) -> u32 {
        self.blk(block::CAPS)
    }

    /// Elements that hit a fixed-point limit since the core's last configuration.
    pub fn saturated(&self) -> u32 {
        self.blk(block::SATURATED)
    }

    /// Sends one request and waits for its acknowledgement. `params` go to the parameter area
    /// first. A refusal, a fault, a missed answer or a request that does not fit takes the core
    /// out of use.
    pub fn request(&mut self, kind: u32, a: [u32; 4], params: &[u32], timeout: Duration) -> Result<Ack, String> {
        let Some(ask) = ask_of(kind) else {
            return Err(format!("request {kind} is not one the firmware knows"));
        };
        if !v::nc_admits(self.state, ask) {
            return Err(self.trouble.clone().unwrap_or_else(|| format!("the core is not in a state for request {kind}")));
        }
        if !v::nc_count_fits(params.len() as u64, 1, fw::PARAM_WORDS) {
            // nothing was sent: the core is idle
            return Err(self.fail(v::NcEvent::NcTrouble, format!("request {kind}: {} parameter words", params.len())));
        }
        for (i, &p) in params.iter().enumerate() {
            self.wr(fw::PARAM_OFF + v::nc_row_off(i as u64, 4), p);
        }
        self.wr(fw::BLOCK_OFF + block::REQ_KIND, kind);
        self.wr(fw::BLOCK_OFF + block::REQ_A0, a[0]);
        self.wr(fw::BLOCK_OFF + block::REQ_A1, a[1]);
        self.wr(fw::BLOCK_OFF + block::REQ_A2, a[2]);
        self.wr(fw::BLOCK_OFF + block::REQ_A3, a[3]);
        self.seq = self.seq.wrapping_add(1);
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        self.wr(fw::BLOCK_OFF + block::REQ_SEQ, self.seq); // last: the core acts on this word
        let t0 = Instant::now();
        let mut spins = 0u32;
        while self.blk(block::ACK_SEQ) != self.seq {
            if self.blk(block::STATE) == fw::ST_FAULT {
                let why = format!(
                    "the core took a fault during request {kind} (cause {:#x}, at {:#x}, address {:#x})",
                    self.blk(block::F_ECR),
                    self.blk(block::F_ERET),
                    self.blk(block::F_EFA)
                );
                // the fault handler halted the core
                return Err(self.fail(v::NcEvent::NcTrouble, why));
            }
            if t0.elapsed() > timeout {
                // the core may still be working on the request
                return Err(self.fail(v::NcEvent::NcSilent, format!("no answer to request {kind} within {timeout:?}")));
            }
            // a short busy wait for the quick requests, then give the host core away
            spins += 1;
            if spins > 64 {
                std::thread::sleep(Duration::from_micros(20));
            } else {
                std::hint::spin_loop();
            }
        }
        let status = self.blk(block::ACK_STATUS);
        if status != fw::OK {
            return Err(self.fail(v::NcEvent::NcTrouble, format!("request {kind} was refused with status {status}")));
        }
        self.step(match kind {
            fw::REQ_RADAR_CONFIG | fw::REQ_PROBE_CONFIG | fw::REQ_WD_CONFIG | fw::REQ_FR_START | fw::REQ_STEER_CONFIG | fw::REQ_OBS_CONFIG => v::NcEvent::NcConfigOk,
            _ => v::NcEvent::NcAnswer,
        });
        Ok(Ack { value: self.blk(block::ACK_VALUE), extra: self.blk(block::ACK_EXTRA) })
    }

    /// The first `n` words of the result area (what the last request left there).
    pub fn results(&self, n: usize) -> Vec<u32> {
        if !v::nc_count_fits(n as u64, 1, fw::RESULT_WORDS) {
            return Vec::new();
        }
        (0..n as u64).map(|i| self.rd(fw::RESULT_OFF + v::nc_row_off(i, 4))).collect()
    }

    /// Checks that the engine's firmware runs on this core with the role its number gives it.
    fn verify(&mut self, want_role: u32) -> Result<(), String> {
        let (magic, version, state) = (self.blk(block::MAGIC), self.blk(block::VERSION), self.blk(block::STATE));
        if magic != fw::MAGIC {
            return Err(format!("no firmware block (found {magic:#x}): the stock firmware is running"));
        }
        if version != fw::VERSION {
            return Err(format!("the firmware speaks interface version {version}, the engine {}", fw::VERSION));
        }
        if state != fw::ST_RUN {
            return Err(format!("the firmware is in state {state:#x}"));
        }
        let (arc, role, hs) = (self.blk(block::ARC_NUM), self.blk(block::ROLE), self.blk(block::HS_STATE));
        if arc != self.arc || role != want_role {
            return Err(format!("the core says it is ARC {arc} with role {role}, expected ARC {} with role {want_role}", self.arc));
        }
        if hs != fw::HS_DONE {
            return Err(format!("the start acknowledgement is in state {hs}"));
        }
        let h0 = self.blk(block::HEARTBEAT);
        let t0 = Instant::now();
        while self.blk(block::HEARTBEAT) == h0 {
            if t0.elapsed() > Duration::from_millis(50) {
                return Err("the heartbeat does not move".into());
            }
            std::hint::spin_loop();
        }
        self.step(v::NcEvent::NcVerified);
        let ack = self.request(fw::REQ_PING, [0; 4], &[], Duration::from_millis(200))?;
        if ack.value != fw::VERSION || ack.extra != want_role {
            return Err(self.fail(v::NcEvent::NcTrouble, format!("the ping answered version {} role {}", ack.value, ack.extra)));
        }
        Ok(())
    }

    /// Has the core finished with the last request sent to it: it acknowledged that request, or
    /// its fault handler halted it?
    fn settled(&self) -> bool {
        self.blk(block::ACK_SEQ) == self.seq || self.blk(block::STATE) == fw::ST_FAULT
    }

    /// Ends the session: asks a core in use to put its windows back and forget its
    /// configuration, and waits up to `wait` for a core with an unanswered request to answer it
    /// or halt. Returns whether the core is known to read no device memory any more
    /// (`nc_quiet`): the engine's own bookkeeping is not taken for the core's.
    fn stop(&mut self, wait: Duration) -> bool {
        if v::nc_admits(self.state, v::NcAsk::NcAskStop) && self.request(fw::REQ_STOP, [0; 4], &[], Duration::from_millis(200)).is_ok() {
            self.step(v::NcEvent::NcStop);
        }
        let t0 = Instant::now();
        loop {
            // (only a core with a request unanswered changes here: `nc_settle`)
            self.state = v::nc_settle(self.state, self.settled());
            if self.quiet() || t0.elapsed() > wait {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        self.quiet()
    }

    /// Ends the session of a Direct owner: returns once the core reads no device memory any more, with
    /// what had taken it out of use, if anything did.
    // TODO(rusty-bends-overhaul): Never release the DAG while an ARC can
    // still read a supplied address, including on a timeout or unwind.
    fn retire(&mut self) -> Result<(), String> {
        if !self.quiet() && !self.stop(QUIET_WAIT) {
            eprintln!("[gaudium] waiting for NIC ARC {} to retire its request before Direct teardown", self.arc);
            while !self.stop(QUIET_WAIT) {}
        }
        match &self.trouble {
            Some(reason) => Err(format!("NIC ARC {}: {reason}", self.arc)),
            None => Ok(()),
        }
    }
}

/// What a request code asks of a core (`None`: not a request of this interface).
fn ask_of(kind: u32) -> Option<v::NcAsk> {
    match kind {
        fw::REQ_PING => Some(v::NcAsk::NcAskPing),
        fw::REQ_STOP => Some(v::NcAsk::NcAskStop),
        fw::REQ_RADAR_CONFIG | fw::REQ_PROBE_CONFIG | fw::REQ_WD_CONFIG | fw::REQ_FR_START | fw::REQ_STEER_CONFIG | fw::REQ_OBS_CONFIG => Some(v::NcAsk::NcAskConfig),
        fw::REQ_RADAR_CHUNK
        | fw::REQ_RADAR_SCORE
        | fw::REQ_PROBE_STEP
        | fw::REQ_WD_SCAN
        | fw::REQ_FR_READ
        | fw::REQ_STEER_CTL
        | fw::REQ_OBS_STEP
        | fw::REQ_STEER_STEP => Some(v::NcAsk::NcAskWork),
        _ => None,
    }
}

impl CoreLink {
    /// Releases the mapping of the core's data memory. Afterwards no word is readable
    /// (`word_at` sees an empty block): reads give 0, writes are dropped and a request times out,
    /// so a clone of [`NicCores`] that outlives the device holds no mapping of it.
    // TODO(rusty-bends-overhaul): after unmap, bytes == 0 and no rd / wr touches base
    fn unmap(&mut self) {
        if self.bytes > 0 {
            // SAFETY: the mapping made in `map_hw_block`, released once (bytes is 0 after).
            unsafe { unmap_hw_block(self.base, self.bytes) };
            self.bytes = 0;
            self.base = std::ptr::null_mut();
        }
    }
}

impl Drop for CoreLink {
    fn drop(&mut self) {
        self.unmap();
    }
}

/// How long a closing device waits for a core to answer a request it missed the deadline of. The
/// firmware's longest request (a step's probes at the interface's limits) takes about 40 ms on a
/// core; a core that neither answers nor halts in this time is not running its request loop.
const QUIET_WAIT: Duration = Duration::from_secs(2);

/// The cores with a role, shared between the open device (which stops them when it closes) and
/// the feature threads.
#[derive(Clone)]
pub struct NicCores {
    pub radar: Option<Arc<Mutex<CoreLink>>>,
    pub probes: Option<Arc<Mutex<CoreLink>>>,
    /// The scan for NaNs and infinities, which only `--nic-selftest` asks.
    pub watchdog: Option<Arc<Mutex<CoreLink>>>,
    /// The flight recorder's core (`--flight-recorder-nic`), and its thread once started.
    pub recorder: Option<Arc<Mutex<CoreLink>>>,
    pub recorder_thread: Option<Arc<super::recorder::RecorderThread>>,
    /// The steering patcher. Steering (`--steer`) runs in a kernel of the step and asks it nothing.
    pub patcher: Option<Arc<Mutex<CoreLink>>>,
}

impl NicCores {
    /// Stops the cores: they put their windows back and are sent nothing more. Called when the
    /// device closes, after the streams are drained and before any device memory is freed.
    /// Returns whether every core is known to read no device memory any more; a core with a
    /// request still unanswered after `QUIET_WAIT` is not, and neither is one whose link another
    /// thread left poisoned.
    #[must_use]
    pub fn stop(&self) -> bool {
        // the recorder's thread first: it sends its core nothing after this
        if let Some(t) = &self.recorder_thread {
            t.stop();
        }
        let mut quiet = true;
        for c in [&self.radar, &self.probes, &self.watchdog, &self.recorder, &self.patcher].into_iter().flatten() {
            // the device's mapping goes with the session, whoever still holds a clone of the link
            // (the core reads device memory, never this host mapping)
            match c.lock() {
                Ok(mut c) => {
                    quiet &= c.stop(QUIET_WAIT);
                    c.unmap();
                }
                // a link another thread left poisoned is not known quiet; its mapping still goes
                Err(p) => {
                    quiet = false;
                    p.into_inner().unmap();
                }
            }
        }
        quiet
    }
}

fn map_block(fd: c_int, addr: u64) -> Result<(*mut u32, u64), String> {
    map_hw_block(fd, addr, fw::DCCM_BYTES)
}

fn map_core(fd: c_int, arc: u32, role: u32) -> Result<CoreLink, String> {
    let addr = dccm_block(arc).ok_or_else(|| format!("ARC {arc} is not a NIC core"))?;
    let (base, bytes) = map_block(fd, addr)?;
    let mut c = CoreLink { base, bytes, seq: 0, state: v::NcCore::NcOff, arc, role, trouble: None };
    // the mailbox may hold the sequence number of an earlier session of this process
    c.seq = c.blk(block::ACK_SEQ);
    Ok(c)
}

fn open_core(fd: c_int, arc: u32, role: u32) -> Result<CoreLink, String> {
    let mut c = map_core(fd, arc, role)?;
    c.verify(role)?;
    Ok(c)
}

/// A core in ordinary memory for the tests of its users. On a thread of its own, `answer` plays the
/// firmware: from a request's kind, its four words and the parameters it makes the status and the results.
#[cfg(any(test, feature = "test-support"))]
pub fn played<T>(role: u32, mut answer: impl FnMut(u32, [u32; 4], &[u32]) -> (u32, Vec<u32>) + Send, work: impl FnOnce(&mut CoreLink) -> T) -> T {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::SeqCst};
    /// Ends the player when the work is over, also by a panic.
    struct Over<'a>(&'a AtomicBool);
    impl Drop for Over<'_> {
        fn drop(&mut self) {
            self.0.store(true, SeqCst);
        }
    }
    let memory: Vec<AtomicU32> = (0..fw::DCCM_BYTES / 4).map(|_| AtomicU32::new(0)).collect();
    let word = |off: u64| &memory[(off / 4) as usize];
    let field = |at: u64| word(fw::BLOCK_OFF + at);
    let over = AtomicBool::new(false);
    // (the memory is this function's and not a mapping: the link must not release it)
    let mut link = std::mem::ManuallyDrop::new(CoreLink {
        base: memory.as_ptr().cast_mut().cast(),
        bytes: fw::DCCM_BYTES,
        seq: 0,
        state: v::NcCore::NcReady,
        arc: fw::ARC_OBSERVER,
        role,
        trouble: None,
    });
    std::thread::scope(|s| {
        s.spawn(|| {
            while !over.load(SeqCst) {
                let seq = field(block::REQ_SEQ).load(SeqCst);
                if seq == field(block::ACK_SEQ).load(SeqCst) {
                    std::thread::yield_now();
                    continue;
                }
                let words = [block::REQ_A0, block::REQ_A1, block::REQ_A2, block::REQ_A3].map(|a| field(a).load(SeqCst));
                let params: Vec<u32> = (0..fw::PARAM_WORDS).map(|i| word(fw::PARAM_OFF + 4 * i).load(SeqCst)).collect();
                let (status, results) = answer(field(block::REQ_KIND).load(SeqCst), words, &params);
                for (i, r) in (0..).zip(results) {
                    word(fw::RESULT_OFF + 4 * i).store(r, SeqCst);
                }
                field(block::ACK_STATUS).store(status, SeqCst);
                field(block::ACK_SEQ).store(seq, SeqCst);
            }
        });
        let _over = Over(&over);
        work(&mut link)
    })
}

/// An out-of-band mailbox of a leased, authenticated Direct-SCAL owner.
/// No thread or mapping survives the owning DAG. A late acknowledgement
/// is a failed operation even when the core eventually retires it.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub struct DirectLink(pub CoreLink);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl DirectLink {
    pub fn open(fd: c_int, arc: u32, role: u32) -> Result<Self, String> {
        let mut link = Self(map_core(fd, arc, role)?);
        link.0.verify(role)?;
        Ok(link)
    }

    pub fn close(&mut self) -> Result<(), String> {
        self.0.retire()
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Drop for DirectLink {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// The same mailbox for a reader that has a thread of its own ([`super::radar::Radar`],
/// [`super::probes::MindReader`]): the owner of the DAG keeps this handle, and closes it once that
/// thread has ended.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub struct SharedLink(Arc<Mutex<CoreLink>>);

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl SharedLink {
    pub fn open(fd: c_int, arc: u32, role: u32) -> Result<Self, String> {
        let link = Self(Arc::new(Mutex::new(map_core(fd, arc, role)?)));
        link.locked().verify(role)?;
        Ok(link)
    }

    fn locked(&self) -> std::sync::MutexGuard<'_, CoreLink> {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// For the thread.
    pub fn core(&self) -> Arc<Mutex<CoreLink>> {
        Arc::clone(&self.0)
    }

    /// Capabilities reported by the verified NIC firmware (`fw::CAP_*`).
    pub fn caps(&self) -> u32 {
        self.locked().caps()
    }

    /// What took the core out of use (`None`: nothing did, or the thread is at work with it).
    pub fn trouble(&self) -> Option<String> {
        self.0.try_lock().ok()?.trouble.clone()
    }

    pub fn close(&self) -> Result<(), String> {
        self.locked().retire()
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Drop for SharedLink {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

/// Finds the engine's firmware on the cores with a role, for a device just opened, when
/// `--nic-firmware` was given. Runs on the thread that opened the device. A core that does not
/// check out is logged and left alone; the features built on it then stay off.
pub fn start_for_device() -> Option<NicCores> {
    super::start::started()?;
    let Some(fd) = crate::synapse::flight_recorder::find_device_fd() else {
        eprintln!("[gaudium] NIC cores off: no single open device file");
        return None;
    };
    let open = |arc: u32, role: u32, what: &str| match open_core(fd, arc, role) {
        Ok(c) => Some(Arc::new(Mutex::new(c))),
        Err(e) => {
            eprintln!("[gaudium] NIC core {arc} ({what}) off: {e}");
            None
        }
    };
    let mut cores = NicCores {
        radar: open(fw::ARC_RADAR, fw::ROLE_RADAR, "context radar"),
        probes: open(fw::ARC_PROBES, fw::ROLE_PROBES, "mind reader"),
        watchdog: open(fw::ARC_WATCHDOG, fw::ROLE_WATCHDOG, "watchdog"),
        recorder: open(fw::ARC_RECORDER, fw::ROLE_RECORDER, "flight recorder"),
        recorder_thread: None,
        patcher: open(fw::ARC_PATCHER, fw::ROLE_PATCHER, "steering"),
    };
    let n = [&cores.radar, &cores.probes, &cores.watchdog, &cores.recorder, &cores.patcher].iter().filter(|c| c.is_some()).count();
    eprintln!(
        "[gaudium] NIC cores: the engine's firmware answers on {n} of 5 cores with a role (ARC {}, {}, {}, {} and {}); the other 19 only acknowledged the start",
        fw::ARC_RADAR,
        fw::ARC_PROBES,
        fw::ARC_RECORDER,
        fw::ARC_PATCHER,
        fw::ARC_WATCHDOG
    );
    if super::options::get().recorder {
        match &cores.recorder {
            Some(c) => cores.recorder_thread = super::recorder::RecorderThread::start(Arc::clone(c)).map(Arc::new),
            None => eprintln!("[gaudium] {}: off, the recorder's core (ARC {}) does not answer", super::options::RECORDER_FLAG, fw::ARC_RECORDER),
        }
    }
    (n > 0).then_some(cores)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_memory_blocks_follow_the_register_map() {
        assert_eq!(dccm_block(45), Some(0x1000_007F_FD41_0000));
        assert_eq!(dccm_block(46), Some(0x1000_007F_FD43_0000));
        assert_eq!(dccm_block(47), Some(0x1000_007F_FD49_0000));
        assert_eq!(dccm_block(48), Some(0x1000_007F_FD4B_0000));
        assert_eq!(dccm_block(68), Some(0x1000_007F_FD41_0000 + 11 * 0x8_0000 + 0x2_0000));
        assert_eq!(dccm_block(44), None);
        assert_eq!(dccm_block(69), None);
    }

    /// A link over ordinary memory, with a "core" played by the test.
    fn fake(words: &mut Vec<u32>) -> CoreLink {
        let c = CoreLink {
            base: words.as_mut_ptr(),
            bytes: (words.len() * 4) as u64,
            seq: 0,
            state: v::NcCore::NcReady,
            arc: 45,
            role: fw::ROLE_RADAR,
            trouble: None,
        };
        c
    }

    #[test]
    fn words_outside_the_block_are_never_touched() {
        let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        let c = fake(&mut mem);
        c.wr(fw::DCCM_BYTES, 7);
        c.wr(fw::DCCM_BYTES - 4, 9);
        c.wr(fw::DCCM_BYTES - 2, 5); // not a word boundary
        assert_eq!(c.rd(fw::DCCM_BYTES), 0);
        assert_eq!(c.rd(fw::DCCM_BYTES - 4), 9);
        std::mem::forget(c); // the memory is the test's, not a mapping
    }

    #[test]
    fn a_missed_answer_takes_the_core_out_of_use() {
        let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        let mut c = fake(&mut mem);
        let e = c.request(fw::REQ_PING, [0; 4], &[], Duration::from_millis(5)).unwrap_err();
        assert!(e.contains("no answer"), "{e}");
        assert!(!c.usable() && !c.may_work());
        // and it stays out: nothing more is written
        let seq = c.blk(block::REQ_SEQ);
        assert!(c.request(fw::REQ_PING, [0; 4], &[], Duration::from_millis(5)).is_err());
        assert_eq!(c.blk(block::REQ_SEQ), seq);
        std::mem::forget(c);
    }

    #[test]
    fn a_core_with_an_unanswered_request_is_not_quiet_until_it_answers_or_halts() {
        let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        let mut c = fake(&mut mem);
        assert!(c.request(fw::REQ_PING, [0; 4], &[], Duration::from_millis(5)).is_err());
        // ending the session on the host is not the core's answer
        assert!(!c.stop(Duration::from_millis(5)));
        assert!(!c.quiet());
        // the core answers after all: it is back in its idle loop
        let seq = c.seq;
        c.wr(fw::BLOCK_OFF + block::ACK_SEQ, seq);
        assert!(c.stop(Duration::from_millis(5)));
        assert!(c.quiet() && !c.usable());
        std::mem::forget(c);

        // a halt counts too
        let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        let mut c = fake(&mut mem);
        assert!(c.request(fw::REQ_PING, [0; 4], &[], Duration::from_millis(5)).is_err());
        c.wr(fw::BLOCK_OFF + block::STATE, fw::ST_FAULT);
        assert!(c.stop(Duration::from_millis(5)));
        std::mem::forget(c);

        // a core that was only verified and is never answered a stop is not quiet either
        let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        let mut c = fake(&mut mem);
        assert!(!c.quiet());
        assert!(!c.stop(Duration::from_millis(5)));
        std::mem::forget(c);
    }

    #[test]
    fn work_is_refused_before_a_configuration_and_unknown_requests_always() {
        let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        let mut c = fake(&mut mem);
        for kind in [fw::REQ_RADAR_CHUNK, fw::REQ_RADAR_SCORE, fw::REQ_PROBE_STEP, fw::REQ_WD_SCAN, fw::REQ_FR_READ, fw::REQ_STEER_CTL, fw::REQ_STEER_STEP, fw::REQ_OBS_STEP, 99] {
            assert!(c.request(kind, [0; 4], &[], Duration::from_millis(5)).is_err());
        }
        // nothing was written, and the core is still in use
        assert_eq!(c.blk(block::REQ_SEQ), 0);
        assert!(c.usable() && !c.may_work());
        std::mem::forget(c);
    }

    #[test]
    fn too_many_parameters_are_refused_before_anything_is_written() {
        let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        let mut c = fake(&mut mem);
        let p = vec![1u32; fw::PARAM_WORDS as usize + 1];
        assert!(c.request(fw::REQ_RADAR_CONFIG, [0; 4], &p, Duration::from_millis(5)).is_err());
        assert_eq!(c.rd(fw::PARAM_OFF), 0);
        assert_eq!(c.blk(block::REQ_SEQ), 0);
        std::mem::forget(c);
    }

    #[test]
    fn a_fault_is_reported_with_its_cause() {
        let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
        mem[((fw::BLOCK_OFF + block::STATE) / 4) as usize] = fw::ST_FAULT;
        mem[((fw::BLOCK_OFF + block::F_ECR) / 4) as usize] = 0x20000;
        let mut c = fake(&mut mem);
        let e = c.request(fw::REQ_PING, [0; 4], &[], Duration::from_millis(50)).unwrap_err();
        assert!(e.contains("fault") && e.contains("0x20000"), "{e}");
        std::mem::forget(c);
    }
}

/// Gives a feature's configuration to its core when the feature starts (a core may be configured
/// when it is verified and not out of use; one out of use fails the start, as the load's decision
/// counted it as answering). A configuration the firmware refuses fails the load
/// with the firmware's answer, so a feature is never on with a core that does no work for it.
/// `what`: the feature, for the message.
pub fn configure_at_start(core: &Mutex<CoreLink>, what: &str, configure: impl FnOnce(&mut CoreLink) -> Result<Ack, String>) -> Result<(), String> {
    let mut c = core.lock().map_err(|_| format!("{what}: its NIC core's link is poisoned"))?;
    if !c.usable() {
        // the load's decision saw the core in use (`Cores::of`): it was taken out of use since
        return Err(format!("{what}: its NIC core is out of use"));
    }
    configure(&mut c).map_err(|e| format!("{what}: the NIC core refused its configuration: {e}"))?;
    Ok(())
}

/// The same, for a core a thread gives its configuration again (once it is verified anew): a
/// refusal is reported, and the core is out of use from then on (`CoreLink::request`).
pub fn configure_again(c: &mut CoreLink, what: &str, configure: impl FnOnce(&mut CoreLink) -> Result<Ack, String>) {
    if c.usable() && !c.may_work() {
        if let Err(e) = configure(c) {
            eprintln!("[nic] {what}: the NIC core refused its configuration, the feature does no more work: {e}");
        }
    }
}

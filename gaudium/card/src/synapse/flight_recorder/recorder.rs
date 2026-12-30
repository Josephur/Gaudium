//! The flight recorder's thread: which sync objects it polls and when it writes a record.

use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::synapse::waterfall;

use super::format::{find_device_fd, plan_offsets, pool_objects, CONFIG, PARKED, SESSIONS};
use super::storage::{
    prctl, pthread_sigmask, sigfillset, DeviceBlock, RecordFile, PR_SET_TIMERSLACK, SIG_BLOCK,
};
use super::*;

// ---- the recorder ----

/// A running recorder, owned by the open device.
pub struct FlightRecorder {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<(RecordFile, DeviceBlock, Stats)>>,
    path: PathBuf,
    t0: Instant,
    session: u32,
}

/// Keeps the record file for the next device session of this process.
fn park(rf: RecordFile, t0: Instant) {
    if let Ok(mut p) = PARKED.lock() {
        *p = Some((rf, t0));
    }
}

/// Totals over every session of the file (as in its header), and this session's share.
#[derive(Default, Clone, Copy)]
struct Stats {
    passes: u64,
    reads: u64,
    max_read_ns: u64,
    cpu_ns: u64,
    t_end_ns: u64,
    session_passes: u64,
    session_reads: u64,
    session_cpu_ns: u64,
    session_ns: u64,
}

/// Starts the recorder for a device just opened, when `--flight-recorder` was given. Runs on the
/// thread that opened the device, after the runtime has made its own mappings. Any failure is
/// logged and leaves the engine running without a recorder.
pub fn start_for_device() -> Option<FlightRecorder> {
    let cfg = CONFIG.get()?;
    let session = SESSIONS.fetch_add(1, Ordering::Relaxed);
    let path = cfg.path.clone();
    let parked = PARKED.lock().ok().and_then(|mut p| p.take());
    let (rf, t0) = match parked {
        Some(p) => p,
        None => match RecordFile::create(&path, cfg.mib, cfg.sleep_us) {
            Ok(f) => (f, Instant::now()),
            Err(e) => {
                eprintln!("[gaudium] flight recorder off: {e}");
                return None;
            }
        },
    };
    rf.begin_session(session);
    let give_up = |rf: RecordFile, why: String| {
        rf.note(&format!("gave up: {why}"));
        rf.set_state(STATE_GAVE_UP);
        eprintln!("[gaudium] flight recorder gave up: {why} ({})", path.display());
        park(rf, t0);
        None
    };
    let Some(fd) = find_device_fd() else {
        return give_up(rf, "no single open device file".into());
    };
    let (block, block_bytes) = match DeviceBlock::map(fd) {
        Ok(b) => b,
        Err(e) => return give_up(rf, e),
    };
    let objs = pool_objects();
    let offsets = match plan_offsets(&objs, block_bytes) {
        Ok(o) => o,
        Err(o) => {
            return give_up(
                rf,
                format!("object {o} is not inside the {block_bytes}-byte block"),
            )
        }
    };
    // SAFETY: header fields inside the mapping.
    unsafe {
        (*rf.header()).block_addr = SM3_OBJS_BASE;
        (*rf.header()).block_bytes = block_bytes as u32;
        (*rf.header()).objects = objs.len() as u32;
    }
    let stop = Arc::new(AtomicBool::new(false));
    let stop2 = Arc::clone(&stop);
    let sleep = Duration::from_micros(cfg.sleep_us as u64);
    let spawned = gaudium_base::threads::spawn_os(
        std::thread::Builder::new().name("gdm-flightrec".into()),
        move || poll(rf, block, objs, offsets, sleep, stop2, t0, session),
    );
    match spawned {
        Ok(t) => {
            eprintln!(
                "[gaudium] flight recorder: {} (sync manager {SYNC_MANAGER}, {} objects, block {block_bytes} bytes read-only)",
                path.display(),
                POOLS.iter().map(|(lo, hi)| (hi - lo) as u32).sum::<u32>()
            );
            Some(FlightRecorder {
                stop,
                thread: Some(t),
                path,
                t0,
                session,
            })
        }
        Err(e) => {
            eprintln!("[gaudium] flight recorder off: cannot start its thread: {e}");
            None
        }
    }
}

impl FlightRecorder {
    /// Stops the thread, waits for it, unmaps the device block and marks the file stopped in
    /// order. Called before the device memory is freed and the device released.
    pub fn stop(mut self) {
        self.stop.store(true, Ordering::Release);
        let Some(t) = self.thread.take() else { return };
        match t.join() {
            Ok((rf, block, st)) => {
                drop(block);
                rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).passes) }, st.passes);
                rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).reads) }, st.reads);
                rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).cpu_ns) }, st.cpu_ns);
                rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).max_read_ns) }, st.max_read_ns);
                rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).t_end_ns) }, st.t_end_ns.max(1));
                rf.note("stopped in order at the device close");
                rf.set_state(STATE_STOPPED);
                rf.sync();
                let secs = st.session_ns as f64 / 1e9;
                eprintln!(
                    "[gaudium] flight recorder stopped (session {}): {} records in the file ({} overwritten); this session {secs:.1} s, {} passes, {} reads, thread CPU {:.2} s ({:.1} % of a core) -> {}",
                    self.session,
                    rf.count,
                    rf.count.saturating_sub(rf.capacity),
                    st.session_passes,
                    st.session_reads,
                    st.session_cpu_ns as f64 / 1e9,
                    if secs > 0.0 { 100.0 * st.session_cpu_ns as f64 / 1e9 / secs } else { 0.0 },
                    self.path.display()
                );
                park(rf, self.t0);
            }
            Err(_) => eprintln!("[gaudium] flight recorder thread panicked"),
        }
    }
}

impl Drop for FlightRecorder {
    fn drop(&mut self) {
        if self.thread.is_some() {
            self.stop.store(true, Ordering::Release);
            if let Some(t) = self.thread.take() {
                let _ = t.join();
            }
        }
    }
}

/// Hot/cold scheduling of the objects: an object that changed is read every pass for
/// [`HOT_NS`]; the rest are read [`COLD_QUOTA`] per pass, round robin.
pub(super) struct Schedule {
    pub(super) hot: Vec<u32>,
    pub(super) is_hot: Vec<bool>,
    last_change: Vec<u64>,
    cold_cur: usize,
}

impl Schedule {
    pub(super) fn new(n: usize) -> Self {
        Self {
            hot: Vec::new(),
            is_hot: vec![false; n],
            last_change: vec![0; n],
            cold_cur: 0,
        }
    }

    pub(super) fn changed(&mut self, i: usize, t: u64) {
        self.last_change[i] = t;
        if !self.is_hot[i] {
            self.is_hot[i] = true;
            self.hot.push(i as u32);
        }
    }

    /// The next `quota` cold objects (hot ones are skipped, and counted against the quota).
    pub(super) fn next_cold(&mut self, quota: u32) -> impl Iterator<Item = usize> + '_ {
        let n = self.is_hot.len();
        (0..quota).filter_map(move |_| {
            let i = self.cold_cur;
            self.cold_cur = if i + 1 == n { 0 } else { i + 1 };
            (!self.is_hot[i]).then_some(i)
        })
    }

    /// Drops the objects that have not changed for [`HOT_NS`].
    pub(super) fn cool(&mut self, t: u64) {
        let (is_hot, last) = (&mut self.is_hot, &self.last_change);
        self.hot.retain(|&i| {
            let keep = t.saturating_sub(last[i as usize]) <= HOT_NS;
            if !keep {
                is_hot[i as usize] = false;
            }
            keep
        });
    }
}

fn poll(
    mut rf: RecordFile,
    block: DeviceBlock,
    objs: Vec<u16>,
    offsets: Vec<usize>,
    sleep: Duration,
    stop: Arc<AtomicBool>,
    t0: Instant,
    session: u32,
) -> (RecordFile, DeviceBlock, Stats) {
    block_signals();
    // a short timer slack, so a sleep between passes lasts about what was asked
    // SAFETY: PR_SET_TIMERSLACK for the calling thread only.
    unsafe { prctl(PR_SET_TIMERSLACK, 1000 as std::ffi::c_ulong) };
    let now = || t0.elapsed().as_nanos() as u64;
    let sm = SYNC_MANAGER;
    let n = objs.len();
    let t_start = now();
    rf.put(t_start, KIND_MARK, MARK_SESSION, session);
    let mut last = vec![0u32; n];
    for i in 0..n {
        last[i] = block.read(offsets[i]);
        if last[i] != 0 {
            rf.put(t_start, KIND_INITIAL | sm, objs[i], last[i]);
        }
    }
    rf.set_state(STATE_POLLING);
    let mut sched = Schedule::new(n);
    let mut cold: Vec<usize> = Vec::with_capacity(COLD_QUOTA as usize);
    // the launch waterfall from the signal sets' counters (left to the NIC core when it records)
    let sets: Option<Vec<[usize; 3]>> = (0..waterfall::SETS)
        .map(|s| {
            let o = waterfall::set_objects(s);
            let at = |obj: u16| objs.iter().position(|&x| x == obj);
            Some([at(o[0])?, at(o[1])?, at(o[2])?])
        })
        .collect();
    let mut tracker = waterfall::HostTracker::new();
    waterfall::set_source(false, sets.is_some());
    // totals carry on from the sessions before; the thread CPU clock starts at this thread
    let mut st = Stats {
        passes: rf.get_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).passes) }),
        reads: rf.get_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).reads) }),
        max_read_ns: rf.get_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).max_read_ns) }),
        ..Stats::default()
    };
    let cpu_before = rf.get_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).cpu_ns) });
    let (mut t_house, mut t_mark) = (0u64, 0u64);
    let (mut mark_passes, mut mark_longest, mut mark_read) = (0u64, 0u64, 0u64);
    let check = |i: usize, rf: &mut RecordFile, sched: &mut Schedule, last: &mut [u32]| {
        let x = block.read(offsets[i]);
        if x != last[i] {
            let t = now();
            last[i] = x;
            rf.put(t, KIND_CHANGE | sm, objs[i], x);
            sched.changed(i, t);
        }
    };
    loop {
        let ta = now();
        // objects made hot during this pass are read from the next pass on
        let nh = sched.hot.len();
        for a in 0..nh {
            let i = sched.hot[a] as usize;
            check(i, &mut rf, &mut sched, &mut last);
        }
        let mut reads = nh as u64;
        cold.clear();
        cold.extend(sched.next_cold(COLD_QUOTA));
        for &i in &cold {
            check(i, &mut rf, &mut sched, &mut last);
            reads += 1;
        }
        let tb = now();
        if let (Some(sets), false) = (&sets, waterfall::nic_active()) {
            let mut frames = Vec::new();
            for (s, ix) in sets.iter().enumerate() {
                let c = |i: usize| u64::from(last[ix[i]] & COUNT_MASK);
                if let Some(f) = tracker.sample(s, c(0), c(1), c(2), tb) {
                    frames.push(f);
                }
            }
            if !frames.is_empty() {
                waterfall::add(frames, st.passes + 1, 0);
            }
        }
        let read_ns = tb - ta;
        st.passes += 1;
        st.reads += reads;
        st.session_passes += 1;
        st.session_reads += reads;
        st.max_read_ns = st.max_read_ns.max(read_ns);
        mark_passes += 1;
        mark_longest = mark_longest.max(read_ns);
        mark_read += read_ns;
        if tb - t_house >= HOUSEKEEP_NS {
            t_house = tb;
            sched.cool(tb);
            st.session_cpu_ns = thread_cpu_ns();
            st.cpu_ns = cpu_before + st.session_cpu_ns;
            rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).t_heartbeat_ns) }, tb);
            rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).passes) }, st.passes);
            rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).reads) }, st.reads);
            rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).cpu_ns) }, st.cpu_ns);
            rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).max_read_ns) }, st.max_read_ns);
            if tb - t_mark >= MARK_NS {
                let c = |x: u64| x.min(u32::MAX as u64) as u32;
                rf.put(tb, KIND_MARK, MARK_PASSES, c(mark_passes));
                rf.put(tb, KIND_MARK, MARK_LONGEST_READ_NS, c(mark_longest));
                rf.put(tb, KIND_MARK, MARK_HOT, c(sched.hot.len() as u64));
                rf.put(tb, KIND_MARK, MARK_READ_NS, c(mark_read));
                (mark_passes, mark_longest, mark_read) = (0, 0, 0);
                t_mark = tb;
            }
            if stop.load(Ordering::Acquire) {
                break;
            }
        }
        if !sleep.is_zero() {
            std::thread::sleep(sleep);
        }
    }
    waterfall::set_source(false, false);
    st.session_cpu_ns = thread_cpu_ns();
    st.cpu_ns = cpu_before + st.session_cpu_ns;
    st.t_end_ns = now();
    st.session_ns = st.t_end_ns - t_start;
    (rf, block, st)
}

/// The recorder thread takes no signal: they stay with the engine's threads.
fn block_signals() {
    let mut set = [0u64; 16];
    // SAFETY: a full signal set for the calling thread's mask.
    unsafe {
        sigfillset(set.as_mut_ptr() as *mut c_void);
        pthread_sigmask(SIG_BLOCK, set.as_ptr() as *const c_void, std::ptr::null_mut());
    }
}

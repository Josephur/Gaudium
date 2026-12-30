//! The network DMA transport of an open device: its rings, its submissions and its teardown.

use super::commands::{encode_copy, plan_commands, EdmaError, EdmaStats};
use super::scal::*;
use super::*;

/// The transport, owned by the open device.
pub struct NetEdma {
    scal: Scal,
    stream: Handle,
    ring: Handle,
    ring_host: *mut u8,
    objs: *mut u32,
    obj_bus: [u32; 2],
    quantum: c_uint,
    slots: u64,
    /// Commands written since the stream was bound.
    written: u64,
    /// Which of the two sync objects the last submission counted on.
    gen: bool,
    /// The last submission's object and target: it must still read that when the next starts.
    prev: Option<(u64, u64)>,
    /// Completion signals of one command (0: not settled yet).
    signals: u64,
    state: NeState,
    why_dead: String,
}

// SAFETY: the handles and mappings belong to the device this transport is owned by, and are used
// by the one thread that owns the device at a time.
unsafe impl Send for NetEdma {}

fn rc(what: &str, code: c_int) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{what} returned {code}"))
    }
}

impl NetEdma {
    /// Binds the stream and the ring. `comm_off`: the communication layer was switched off
    /// before the runtime was loaded. `fd`: the card's device file as this process holds it.
    /// An `Err` leaves nothing bound.
    pub fn open(comm_off: bool, fd: c_int, verbose: bool) -> Result<Self, String> {
        // (asked before anything is touched: with the layer on, not even a handle is taken)
        if !ne_may_open(comm_off, true, true, true, true, true) {
            return Err("the communication layer is on (start with --no-comm-layer)".into());
        }
        let scal = Scal::load()?;
        let mut h: Handle = std::ptr::null_mut();
        // SAFETY: valid fd and output pointer; the call returns the runtime's own handle.
        rc("scal_get_handle_from_fd", unsafe {
            (scal.get_handle_from_fd)(fd, &mut h)
        })?;

        // the sync manager's objects as the runtime mapped them
        // SAFETY: zeroed plain data with room past the library's structure.
        let mut sm: SmInfo = unsafe { std::mem::zeroed() };
        // SAFETY: valid handle and output pointer.
        rc("scal_get_sm_info", unsafe {
            (scal.get_sm_info)(h, OWN_SM, &mut sm)
        })?;
        if sm.objs.is_null() {
            return Err("the sync manager is not mapped to user space".into());
        }

        // every pool of the runtime on that sync manager: the own objects lie outside each
        const _: () = assert!(OWN_OBJS[0] < SM_OBJS && OWN_OBJS[1] < SM_OBJS);
        let mut objects_free = true;
        let mut bus_base: Option<u64> = None;
        for name in POOLS {
            let c = CString::new(*name).unwrap();
            let mut ph: Handle = std::ptr::null_mut();
            // SAFETY: valid handle, name and output pointer.
            if unsafe { (scal.get_so_pool_handle_by_name)(h, c.as_ptr(), &mut ph) } != 0 {
                continue;
            }
            // SAFETY: as above.
            let mut pi: SoPoolInfo = unsafe { std::mem::zeroed() };
            // SAFETY: valid pool handle and output pointer.
            if unsafe { (scal.so_pool_get_info)(ph, &mut pi) } != 0 {
                return Err(format!("no information on the sync-object pool {name}"));
            }
            if pi.sm_index != OWN_SM {
                continue;
            }
            match bus_base {
                None => bus_base = Some(pi.sm_base_addr),
                Some(b) if b != pi.sm_base_addr => {
                    return Err("two pools give different addresses for one sync manager".into())
                }
                Some(_) => {}
            }
            for &o in &OWN_OBJS {
                if !ne_outside_pool(o, pi.base_idx as u64, pi.size as u64) {
                    objects_free = false;
                    if verbose {
                        eprintln!("[gaudium] network engines: sync object {o} lies in the pool {name}");
                    }
                }
            }
        }
        let Some(bus_base) = bus_base else {
            return Err("no pool names the sync manager's address".into());
        };
        // the command names an object by the low 27 bits of an address in the block 0xF8......
        let obj_bus = OWN_OBJS.map(|o| (bus_base.wrapping_add(4 * o) & 0xffff_ffff) as u32);
        if obj_bus.iter().any(|b| b & 0xf800_0000 != 0xf800_0000) {
            return Err(format!(
                "the sync manager's address 0x{bus_base:x} is not one a command can name"
            ));
        }
        let read = |o: u64| -> u64 {
            // SAFETY: `o < SM_OBJS` (checked above), inside the runtime's mapping of the block.
            (unsafe { (scal.read_mapped_reg)(sm.objs.add(o as usize)) } as u64) & COUNT_MAX
        };
        let objects_zero = OWN_OBJS.iter().all(|&o| read(o) == 0);

        // the stream, and the scheduler it is on
        let c = CString::new(STREAM_NAME).unwrap();
        let mut stream: Handle = std::ptr::null_mut();
        // SAFETY: valid handle, name and output pointer.
        rc("scal_get_stream_handle_by_name", unsafe {
            (scal.get_stream_handle_by_name)(h, c.as_ptr(), &mut stream)
        })?;
        let mut pool: Handle = std::ptr::null_mut();
        let pc = CString::new("host_shared").unwrap();
        // SAFETY: as above.
        rc("scal_get_pool_handle_by_name(host_shared)", unsafe {
            (scal.get_pool_handle_by_name)(h, pc.as_ptr(), &mut pool)
        })?;
        let mut ring: Handle = std::ptr::null_mut();
        // SAFETY: valid pool handle and output pointer.
        rc("scal_allocate_buffer(ring)", unsafe {
            (scal.allocate_buffer)(pool, RING_BYTES, &mut ring)
        })?;
        // from here on the ring is freed on every refusal: nothing was submitted
        let bound = (|| -> Result<(StreamInfo, *mut u8), String> {
            // SAFETY: zeroed plain data with room past the library's structure.
            let mut bi: BufferInfo = unsafe { std::mem::zeroed() };
            // SAFETY: valid buffer handle and output pointer.
            rc("scal_buffer_get_info", unsafe {
                (scal.buffer_get_info)(ring, &mut bi)
            })?;
            if bi.host_address.is_null() {
                return Err("the ring has no host address".into());
            }
            // SAFETY: the buffer is `RING_BYTES` long and owned by this transport.
            unsafe { std::ptr::write_bytes(bi.host_address as *mut u8, 0, RING_BYTES as usize) };
            // SAFETY: valid stream and buffer handles; the stream is one nobody else binds.
            rc("scal_stream_set_commands_buffer", unsafe {
                (scal.stream_set_commands_buffer)(stream, ring)
            })?;
            // SAFETY: as above.
            let mut si: StreamInfo = unsafe { std::mem::zeroed() };
            // SAFETY: valid stream handle and output pointer.
            rc("scal_stream_get_info", unsafe {
                (scal.stream_get_info)(stream, &mut si)
            })?;
            Ok((si, bi.host_address as *mut u8))
        })();
        let free_ring = |scal: &Scal| {
            // SAFETY: the ring was allocated above and nothing was ever submitted from it.
            unsafe { (scal.free_buffer)(ring) };
        };
        let (si, ring_host) = match bound {
            Ok(x) => x,
            Err(e) => {
                free_ring(&scal);
                return Err(e);
            }
        };
        // SAFETY: as above.
        let mut ci: CoreInfo = unsafe { std::mem::zeroed() };
        // SAFETY: the stream's scheduler handle and a valid output pointer.
        let scheduler = unsafe { (scal.control_core_get_info)(si.scheduler, &mut ci) } == 0
            && !ci.name.is_null()
            // SAFETY: a C string owned by the library.
            && unsafe { CStr::from_ptr(ci.name) }.to_bytes() == SCHEDULER_NAME.as_bytes();
        let geometry = ne_geometry_ok(
            RING_BYTES,
            si.command_alignment as u64,
            CMD_BYTES,
            si.submission_alignment as u64,
        );
        let stream_free = ne_stream_free(si.index as u64, STREAM_LO, STREAM_HI, si.current_pi as u64);
        if !ne_may_open(comm_off, geometry, objects_free, objects_zero, stream_free, scheduler) {
            free_ring(&scal);
            return Err(format!(
                "preconditions not met (ring geometry {geometry}: blocks of {} bytes, units of {}; own sync objects outside every pool {objects_free}, reading zero {objects_zero}; stream {} unused {stream_free}; expected scheduler {scheduler})",
                si.command_alignment, si.submission_alignment, si.index
            ));
        }
        if verbose {
            eprintln!(
                "[gaudium] network engines: stream {STREAM_NAME} bound (ring of {} commands, blocks of {} bytes), completion on sync objects {}:{:?}",
                ne_ring_slots(RING_BYTES, CMD_BYTES),
                si.command_alignment,
                OWN_SM,
                OWN_OBJS
            );
        }
        Ok(Self {
            scal,
            stream,
            ring,
            ring_host,
            objs: sm.objs,
            obj_bus,
            quantum: si.submission_alignment,
            slots: ne_ring_slots(RING_BYTES, CMD_BYTES),
            written: 0,
            gen: false,
            prev: None,
            signals: 0,
            state: NeState::NeIdle,
            why_dead: String::new(),
        })
    }

    fn read_obj(&self, o: u64) -> u64 {
        debug_assert!(o < SM_OBJS);
        // SAFETY: `o` is one of `OWN_OBJS`, inside the runtime's mapping of the block.
        (unsafe { (self.scal.read_mapped_reg)(self.objs.add(o as usize)) } as u64) & COUNT_MAX
    }

    fn write_obj(&self, o: u64, v: u32) {
        debug_assert!(o < SM_OBJS);
        // SAFETY: as in `read_obj`; the object belongs to no pool and nothing else counts on it.
        unsafe { (self.scal.write_mapped_reg)(self.objs.add(o as usize), v) };
    }

    /// The transport's state.
    pub fn state(&self) -> NeState {
        self.state
    }

    /// May copies be submitted?
    pub fn usable(&self) -> bool {
        // (a signal count that is settled: the verified rule's "at least one, and agreed")
        ne_may_submit(self.state) && ne_signals_ok(self.signals, self.signals, self.signals)
    }

    /// May the memory the commands read and write be freed (the ring here, device memory by the
    /// device)? Not while a command may still be running.
    pub fn may_free(&self) -> bool {
        ne_may_free(self.state)
    }

    /// Why the transport is out of use ("" while it is in use).
    pub fn why_dead(&self) -> &str {
        &self.why_dead
    }

    /// Completion signals of one command, once settled.
    pub fn signals(&self) -> u64 {
        self.signals
    }

    fn step(&mut self, ev: NeEv, why: impl FnOnce() -> String) {
        self.state = ne_step(self.state, ev);
        if ne_is_dead(self.state) && self.why_dead.is_empty() {
            self.why_dead = why();
        }
    }

    fn died(&mut self, ev: NeEv, why: String) -> EdmaError {
        let w = why.clone();
        self.step(ev, || w);
        EdmaError::Died {
            why,
            live: !self.may_free(),
        }
    }

    /// Writes `cmds` into the ring and hands them to the scheduler, counting on the object that
    /// is not the last submission's. Returns that object. The caller waits.
    fn submit(&mut self, cmds: &[(u64, u64, u32)]) -> Result<u64, EdmaError> {
        if !ne_may_submit(self.state) {
            return Err(EdmaError::Dead(self.why_dead.clone()));
        }
        // the object the submission before this one counted on still reads its target: a signal
        // that arrived after it was taken as complete would show here
        if let Some((o, target)) = self.prev {
            let seen = self.read_obj(o);
            if !ne_count_done(seen, target) {
                return Err(self.died(
                    NeEv::NeSuspect,
                    format!("sync object {o} moved from {target} to {seen} after its submission completed"),
                ));
            }
        }
        let gen = ne_next_gen(self.gen);
        let o = OWN_OBJS[gen as usize];
        self.write_obj(o, 0);
        if self.read_obj(o) != 0 {
            return Err(self.died(
                NeEv::NeSuspect,
                format!("sync object {o} does not read zero after its reset"),
            ));
        }
        let bus = self.obj_bus[gen as usize];
        for (k, &(src, dst, bytes)) in cmds.iter().enumerate() {
            let slot = ne_cmd_slot(self.written + k as u64, self.slots);
            let off = ne_cmd_off(slot, CMD_BYTES);
            debug_assert!(off + CMD_BYTES <= RING_BYTES);
            let words = encode_copy(dst, src, bytes, bus);
            // SAFETY: `slot < slots` (`ne_cmd_slot_inside`), so the command lies inside the ring
            // (`ne_cmd_inside_ring`); the scheduler has consumed every earlier command
            // (each submission is waited for), and this one is not submitted yet.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    words.as_ptr() as *const u8,
                    self.ring_host.add(off as usize),
                    CMD_BYTES as usize,
                );
            }
        }
        self.written += cmds.len() as u64;
        let pi = ne_cmd_off(ne_cmd_slot(self.written, self.slots), CMD_BYTES);
        fence(Ordering::SeqCst);
        self.step(NeEv::NeSubmit, String::new);
        // SAFETY: the stream this transport bound; `pi` is a byte offset inside its ring.
        let code = unsafe { (self.scal.stream_submit)(self.stream, pi as c_uint, self.quantum) };
        if code != 0 {
            return Err(self.died(NeEv::NeFault, format!("scal_stream_submit returned {code}")));
        }
        self.gen = gen;
        Ok(o)
    }

    /// Waits until object `o` reads exactly `target`, at most `limit`.
    fn wait(&mut self, o: u64, target: u64, limit: Duration) -> Result<(), EdmaError> {
        let t0 = Instant::now();
        loop {
            let seen = self.read_obj(o);
            if ne_count_done(seen, target) {
                self.step(NeEv::NeDone, String::new);
                self.prev = Some((o, target));
                return Ok(());
            }
            if ne_count_over(seen, target) {
                return Err(self.died(
                    NeEv::NeOver,
                    format!("sync object {o} counted {seen}, past the {target} its submission can signal"),
                ));
            }
            let waited = t0.elapsed();
            if waited > limit {
                return Err(self.died(
                    NeEv::NeTimeout,
                    format!(
                        "a submission reached {seen} of {target} signals in {:.0} ms",
                        waited.as_secs_f64() * 1e3
                    ),
                ));
            }
            if waited > Duration::from_millis(5) {
                std::thread::sleep(Duration::from_micros(50));
            } else {
                std::hint::spin_loop();
            }
        }
    }

    /// One trial copy: submits it alone, waits for its first signal and until the count has
    /// stayed unchanged for [`SETTLE`]. Returns the count.
    pub(super) fn trial(&mut self, src: u64, dst: u64, bytes: u64) -> Result<u64, EdmaError> {
        let cmds = plan_commands(&[(src, dst, bytes)], TRIAL_BYTES[0]).map_err(EdmaError::Refused)?;
        if cmds.len() != 1 {
            return Err(EdmaError::Refused("a trial copy is one command".into()));
        }
        let o = self.submit(&cmds)?;
        let limit = Duration::from_millis(ne_wait_limit_ms(bytes, WAIT_FLOOR_MS, WAIT_BYTES_PER_MS));
        let t0 = Instant::now();
        let mut seen = 0u64;
        let mut last_change = Instant::now();
        loop {
            let v = self.read_obj(o);
            if v != seen {
                seen = v;
                last_change = Instant::now();
            }
            if seen > 0 && last_change.elapsed() > SETTLE {
                break;
            }
            if t0.elapsed() > limit + SETTLE {
                return Err(self.died(
                    NeEv::NeTimeout,
                    format!("a trial copy of {bytes} bytes gave {seen} signals and did not settle"),
                ));
            }
            std::thread::sleep(Duration::from_micros(50));
        }
        self.step(NeEv::NeDone, String::new);
        self.prev = Some((o, seen));
        Ok(seen)
    }

    /// Settles the signal count of one command from three trial copies of [`TRIAL_BYTES`], each
    /// from `src` to `dst` (two device ranges of at least the largest trial that nothing else
    /// uses). `check(bytes)`: the caller's comparison of the destination with the source after a
    /// trial. Until this has succeeded the transport copies nothing.
    pub fn settle(
        &mut self,
        src: u64,
        dst: u64,
        prepare: &mut dyn FnMut(u64) -> Result<(), String>,
        check: &mut dyn FnMut(u64) -> Result<(), String>,
    ) -> Result<u64, EdmaError> {
        let mut counts = [0u64; 3];
        for (i, &bytes) in TRIAL_BYTES.iter().enumerate() {
            if let Err(e) = prepare(bytes) {
                return Err(self.died(NeEv::NeFault, format!("trial copy of {bytes} bytes: {e}")));
            }
            counts[i] = self.trial(src, dst, bytes)?;
            if let Err(e) = check(bytes) {
                // a copy that wrote the wrong bytes, or somewhere else, is not known to be over
                return Err(self.died(NeEv::NeSuspect, format!("trial copy of {bytes} bytes: {e}")));
            }
        }
        if !ne_signals_ok(counts[0], counts[1], counts[2]) {
            return Err(self.died(
                NeEv::NeSuspect,
                format!("the trial copies gave {counts:?} completion signals: not one settled number"),
            ));
        }
        self.signals = counts[0];
        Ok(self.signals)
    }

    /// Copies every `(source, destination, bytes)` range and returns when all of it is on the
    /// device. `Err(Refused)`: nothing was submitted (the caller may copy another way).
    pub fn copy(&mut self, ranges: &[(u64, u64, u64)]) -> Result<EdmaStats, EdmaError> {
        if !self.usable() {
            return Err(EdmaError::Dead(if self.why_dead.is_empty() {
                "its signal count is not settled".into()
            } else {
                self.why_dead.clone()
            }));
        }
        let t0 = Instant::now();
        let cmds = plan_commands(ranges, TRIAL_BYTES[0]).map_err(EdmaError::Refused)?;
        let mut stats = EdmaStats {
            ranges: ranges.len() as u64,
            commands: cmds.len() as u64,
            ..EdmaStats::default()
        };
        let room = ne_batch_room(self.slots);
        let mut done = 0usize;
        while done < cmds.len() {
            let left = (cmds.len() - done) as u64;
            let n = ne_batch_cmds(left, self.signals, COUNT_MAX, room);
            if n == 0 {
                return Err(self.died(NeEv::NeFault, "a submission of no commands".into()));
            }
            let batch = &cmds[done..done + n as usize];
            let bytes: u64 = batch.iter().map(|c| c.2 as u64).sum();
            let te = Instant::now();
            let o = self.submit(batch)?;
            stats.encode_s += te.elapsed().as_secs_f64();
            let tw = Instant::now();
            let limit = Duration::from_millis(ne_wait_limit_ms(bytes, WAIT_FLOOR_MS, WAIT_BYTES_PER_MS));
            self.wait(o, ne_batch_target(n, self.signals), limit)?;
            stats.wait_s += tw.elapsed().as_secs_f64();
            stats.bytes += bytes;
            stats.submissions += 1;
            done += n as usize;
        }
        // (the planning time of the first submission is part of the encode time)
        stats.encode_s = (t0.elapsed().as_secs_f64() - stats.wait_s).max(0.0);
        Ok(stats)
    }
}

impl Drop for NetEdma {
    fn drop(&mut self) {
        if !self.may_free() {
            // A command may still read the ring or write device memory: nothing of this
            // transport is freed. The device release tears the context down in one step.
            eprintln!(
                "[gaudium] network engines: the transport ended with a copy possibly running ({}); its ring is left to the release of the card",
                self.why_dead
            );
            return;
        }
        // the next process finds the objects at zero
        for &o in &OWN_OBJS {
            self.write_obj(o, 0);
        }
        // SAFETY: nothing of this transport is in flight (`ne_may_free`), so the scheduler no
        // longer reads the ring.
        unsafe { (self.scal.free_buffer)(self.ring) };
    }
}

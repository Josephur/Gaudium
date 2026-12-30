//! Copies on the network DMA engines: when they may open, submit and free, and which ranges are allowed.
//!
//! Direct copies on the card's idle network DMA engines (`--prefix-park-copy edma`, off by
//! default; `synapse/net_edma.rs`).
//!
//! With the runtime's communication layer switched off, nothing uses the scheduler core of the
//! network reduction engines. The engine binds one command stream of that scheduler which the
//! communication layer never opens, writes linear-copy commands into a ring of its own, and
//! counts the engines' completion signals on two sync objects that belong to no pool of the
//! runtime. The decisions that can break memory safety or token identity are here:
//!   - whether the transport may be opened at all (`ne_may_open`, `ne_outside_pool`,
//!     `ne_stream_free`, `ne_geometry_ok`, `ne_signals_ok`);
//!   - whether a range may be copied this way (`ne_range_ok`) and how it is cut into commands
//!     (`ne_piece`);
//!   - where a command lies in the ring, also after the ring wraps (`ne_cmd_slot`,
//!     `ne_cmd_off`), and how many commands one submission holds (`ne_batch_cmds`: the signal
//!     count stays inside the sync object's counter and the ring is never lapped);
//!   - when a submission is complete (`ne_count_done`, `ne_count_over`), which sync object the
//!     next one counts on (`ne_next_gen`), and how long a wait may last (`ne_wait_limit_ms`);
//!   - the life of the transport (`ne_step`): after a wait that timed out or a count that went
//!     wrong nothing is ever submitted again, and while a command may still be running the
//!     memory it reads and writes is never freed (`ne_may_free`).
//! The command bytes, the library calls and the polling are in Rust with tests.

/// Does sync object `idx` lie outside a pool of `size` objects that starts at `base`?
#[inline]
pub fn ne_outside_pool(idx: u64, base: u64, size: u64) -> bool {
    ((((idx) < (base))) || ((((base).checked_add(size).expect("a number past 64 bits")) <= (idx))))
}

/// May stream `index` be bound? Only one of the scheduler's streams `lo ..= hi`, the ones the
/// communication layer never opens, and only while nothing was ever submitted on it (`written`:
/// its write index).
#[inline]
pub fn ne_stream_free(index: u64, lo: u64, hi: u64, written: u64) -> bool {
    ((((((lo) <= (index))) && (((index) <= (hi))))) && (((written) == (0_u64))))
}

/// Can commands of `cmd` bytes be laid out in a ring of `ring` bytes whose scheduler reads it in
/// blocks of `align` bytes and counts it in units of `quantum` bytes? Commands fill a block
/// exactly (none crosses a block's end), blocks fill the ring exactly, a command is a whole
/// number of units, and the ring holds more than one command.
#[inline]
pub fn ne_geometry_ok(ring: u64, align: u64, cmd: u64, quantum: u64) -> bool {
    (((((((({ let __a = align; let __b = cmd; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((({ let __a = ring; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))) && ((({ let __a = cmd; let __b = quantum; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))) && (((cmd) < (ring))))
}

/// Are the completion signals of one command settled? The three trial copies must each have
/// given the same number, and at least one.
#[inline]
pub fn ne_signals_ok(a: u64, b: u64, c: u64) -> bool {
    ((((a) > (0_u64))) && (((((a) == (b))) && (((b) == (c))))))
}

/// May the transport be opened? Only with the communication layer off (it owns the engines'
/// scheduler otherwise), a ring the commands fit, sync objects that belong to no pool and read
/// zero, a stream the communication layer never opens, and the scheduler the stream is expected
/// to be on.
#[inline]
pub fn ne_may_open(comm_off: bool, geometry: bool, objects_free: bool, objects_zero: bool, stream_free: bool, scheduler: bool) -> bool {
    ((((((comm_off) && (geometry))) && (((objects_free) && (objects_zero))))) && (((stream_free) && (scheduler))))
}

/// May `bytes` bytes be copied from `src` to `dst` by these engines? The two ranges do not
/// overlap; the size and both addresses are whole `word`s; the size is at least `min_bytes`
/// (the smallest size the trial copies settled the signal count for); and the two addresses
/// agree above `top` (the command has one field for those bits).
#[inline]
pub fn ne_range_ok(src: u64, dst: u64, bytes: u64, word: u64, min_bytes: u64, top: u64) -> bool {
    (((((((((src).checked_add(bytes).expect("a number past 64 bits")) <= (dst))) || ((((dst).checked_add(bytes).expect("a number past 64 bits")) <= (src))))) && ((({ let __a = bytes; let __b = word; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))) && ((((((({ let __a = src; let __b = word; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((({ let __a = dst; let __b = word; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))) && (((((min_bytes) <= (bytes))) && ((({ let __a = src; let __b = top; if __b == 0_u64 { 0_u64 } else { __a / __b } }) == ({ let __a = dst; let __b = top; if __b == 0_u64 { 0_u64 } else { __a / __b } }))))))))
}

/// Does a range that starts at `start` lie wholly after one that ends at `prev_end`? The ranges of
/// one copy are walked in address order: a destination must lie after everything before it, and
/// everything must lie after every destination before it.
#[inline]
pub fn ne_apart(prev_end: u64, start: u64) -> bool {
    ((prev_end) <= (start))
}

/// Words the next command of a range copies: what is left, and no more than one command takes.
#[inline]
pub fn ne_piece(left: u64, max: u64) -> u64 {
    (left).min(max)
}

/// Commands a ring of `ring` bytes holds.
#[inline]
pub fn ne_ring_slots(ring: u64, cmd: u64) -> u64 {
    { let __a = ring; let __b = cmd; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// The ring slot of the n-th command written since the stream was bound.
#[inline]
pub fn ne_cmd_slot(n: u64, slots: u64) -> u64 {
    { let __a = n; let __b = slots; if __b == 0_u64 { __a } else { __a % __b } }
}

/// Byte offset of a slot in the ring.
#[inline]
pub fn ne_cmd_off(slot: u64, cmd: u64) -> u64 {
    (slot).checked_mul(cmd).expect("a number past 64 bits")
}

/// Commands one submission may hold in a ring of `slots`: one less than the ring, so that the
/// write index always moves and the scheduler never takes a full ring for an empty one.
#[inline]
pub fn ne_batch_room(slots: u64) -> u64 {
    match slots {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let p = __rb_n0 - 1_u64; p },
    }
}

/// Commands of the next submission: what is left, no more than the sync object can count
/// (`count_max` over `signals` per command), and no more than the ring has room for.
#[inline]
pub fn ne_batch_cmds(left: u64, signals: u64, count_max: u64, room: u64) -> u64 {
    (left).min(({ let __a = count_max; let __b = signals; if __b == 0_u64 { 0_u64 } else { __a / __b } }).min(room))
}

/// The count a submission of `cmds` commands is complete at.
#[inline]
pub fn ne_batch_target(cmds: u64, signals: u64) -> u64 {
    (cmds).checked_mul(signals).expect("a number past 64 bits")
}

/// Is a submission complete? When its sync object reads exactly its target.
#[inline]
pub fn ne_count_done(seen: u64, target: u64) -> bool {
    ((seen) == (target))
}

/// Did a sync object count more than its submission can have signalled?
#[inline]
pub fn ne_count_over(seen: u64, target: u64) -> bool {
    ((target) < (seen))
}

/// The sync object the next submission counts on: the other of the two.
#[inline]
pub fn ne_next_gen(r#gen: bool) -> bool {
    (!(r#gen))
}

/// Milliseconds a submission of `bytes` bytes is waited for before it is called hung.
#[inline]
pub fn ne_wait_limit_ms(bytes: u64, floor_ms: u64, bytes_per_ms: u64) -> u64 {
    (floor_ms).checked_add({ let __a = bytes; let __b = bytes_per_ms; if __b == 0_u64 { 0_u64 } else { __a / __b } }).expect("a number past 64 bits")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeState {
    NeIdle,
    NeBusy,
    NeDeadQuiet,
    NeDeadLive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeEv {
    NeSubmit,
    NeDone,
    NeTimeout,
    NeOver,
    NeFault,
    NeSuspect,
}

/// One step. A submission goes out only when nothing is in flight and comes back only by its
/// exact count. Anything else ends the transport for good: quietly when nothing was in flight
/// (its memory may be freed), and "live" when a command may still be running (its memory must
/// stay mapped until the device is released). `NeFault`: a failure that says nothing about a
/// command (a refused precondition before anything went out). `NeSuspect`: evidence that a
/// command did not behave as counted (a sync object that moved after its submission was taken
/// as complete or that does not read zero after its reset, a trial copy whose data is wrong or
/// whose signal counts disagree): something may still be running, whatever the state says.
#[inline]
pub fn ne_step(s: NeState, ev: NeEv) -> NeState {
    match (s, ev) {
        (NeState::NeIdle, NeEv::NeSubmit) => NeState::NeBusy,
        (NeState::NeIdle, NeEv::NeDone) => NeState::NeDeadQuiet,
        (NeState::NeIdle, NeEv::NeTimeout) => NeState::NeDeadQuiet,
        (NeState::NeIdle, NeEv::NeOver) => NeState::NeDeadQuiet,
        (NeState::NeIdle, NeEv::NeFault) => NeState::NeDeadQuiet,
        (NeState::NeIdle, NeEv::NeSuspect) => NeState::NeDeadLive,
        (NeState::NeBusy, NeEv::NeDone) => NeState::NeIdle,
        (NeState::NeBusy, NeEv::NeSubmit) => NeState::NeDeadLive,
        (NeState::NeBusy, NeEv::NeTimeout) => NeState::NeDeadLive,
        (NeState::NeBusy, NeEv::NeOver) => NeState::NeDeadLive,
        (NeState::NeBusy, NeEv::NeFault) => NeState::NeDeadLive,
        (NeState::NeBusy, NeEv::NeSuspect) => NeState::NeDeadLive,
        (NeState::NeDeadQuiet, NeEv::NeSuspect) => NeState::NeDeadLive,
        (st, _) => st,
    }
}

/// May a submission go out?
#[inline]
pub fn ne_may_submit(s: NeState) -> bool {
    match s {
        NeState::NeIdle => true,
        _ => false,
    }
}

/// May the memory the commands read and write (the ring, the device buffers) be freed?
#[inline]
pub fn ne_may_free(s: NeState) -> bool {
    match s {
        NeState::NeIdle => true,
        NeState::NeDeadQuiet => true,
        _ => false,
    }
}

#[inline]
pub fn ne_is_dead(s: NeState) -> bool {
    match s {
        NeState::NeDeadQuiet => true,
        NeState::NeDeadLive => true,
        _ => false,
    }
}

#[inline]
pub fn ne_is_done(ev: NeEv) -> bool {
    match ev {
        NeEv::NeDone => true,
        _ => false,
    }
}

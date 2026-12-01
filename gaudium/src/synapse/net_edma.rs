//! Direct device-to-device copies on the card's idle network DMA engines (opt-in, off by default:
//! `--prefix-park-copy edma`).
//!
//! Three of the card's DMA engines serve the runtime's collective-communication layer. With that
//! layer switched off (`--no-comm-layer`) nothing uses them or the scheduler core that feeds
//! them, and a linear copy on them moves device memory several times faster than the ordinary
//! device-to-device path. This module binds one command stream of that scheduler which the
//! communication layer never opens, writes linear-copy commands into a ring of its own, and
//! counts the engines' completion signals on two sync objects that belong to no pool of the
//! runtime.
//!
//! What it never does: touch a stream, a sync object, a completion group or the engines'
//! global context that the communication layer uses; run while that layer is on; submit after a
//! wait that timed out or a count that went wrong. A transport that dies while a command may
//! still be running keeps its ring, and tells the device not to free device memory
//! ([`NetEdma::may_free`]): the device release then tears the context down in one step.
//!
//! Every decision is the verified core's (`verified/net_edma.bend`): whether the transport may
//! be opened, whether a range may be copied this way and how it is cut into commands, where a
//! command lies in the ring (also after the ring wraps), how many commands one submission holds,
//! when a submission is complete, and the life of the transport. This file holds the library
//! calls, the command bytes and the polling.
//!
//! Evidence for the command format and the stream layout: the runtime's public
//! communication-library sources (command structures, opcodes and stream numbering) and
//! measurements on the card; `docs/prefix-park.md` lists both.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::atomic::{fence, Ordering};
use std::time::{Duration, Instant};

use crate::verified::{
    ne_apart, ne_batch_cmds, ne_batch_room, ne_batch_target, ne_cmd_off, ne_cmd_slot, ne_count_done,
    ne_count_over, ne_geometry_ok, ne_is_dead, ne_may_free, ne_may_open, ne_may_submit, ne_next_gen,
    ne_outside_pool, ne_piece, ne_range_ok, ne_ring_slots, ne_signals_ok, ne_step,
    ne_stream_free, ne_wait_limit_ms, NeEv, NeState,
};

/// The stream this transport binds, and the scheduler it must be on.
const STREAM_NAME: &str = "network_garbage_collector_and_reduction31";
const SCHEDULER_NAME: &str = "network_garbage_collector_and_reduction";
/// Streams of that scheduler the communication layer never opens.
const STREAM_LO: u64 = 18;
const STREAM_HI: u64 = 31;
/// The sync manager and the two objects the completion signals are counted on.
const OWN_SM: c_uint = 2;
const OWN_OBJS: [u64; 2] = [4000, 4001];
/// Objects of one sync manager.
const SM_OBJS: u64 = 8192;
/// The command ring: the size the communication layer uses for its own streams.
const RING_BYTES: u64 = 1 << 18;
/// A scheduler command that carries one linear copy: a header word and seven words.
const CMD_BYTES: u64 = 32;
/// Scheduler opcode of an engine operation, the engine group it goes to, and the engines'
/// opcode of a linear copy.
const OP_ENGINE_OPS: u32 = 6;
const GROUP_REDUCTION0: u32 = 2;
const ENG_LINEAR_COPY: u32 = 1;
/// Element of a plain copy: 32-bit, so a range is a whole number of 4-byte words.
const ELEM_32BIT: u32 = 2;
const ELEM_FLOAT: u32 = 2;
const WORD: u64 = 4;
/// The two addresses of a command must agree from this bit up: the command carries bits 32 to
/// 55 of the source and takes the highest bits from the destination, so the first bit it has
/// no source field for is the bound.
const HIGH_PART: u64 = 1 << 56;
/// A sync object counts 15 bits.
const COUNT_MAX: u64 = 0x7fff;
/// Words one command copies at most: 1 GiB, the largest single copy validated on the card.
const MAX_PIECE_WORDS: u64 = (1 << 30) / WORD;
/// Sizes of the trial copies that settle the signal count; the smallest is also the smallest
/// range copied this way.
pub const TRIAL_BYTES: [u64; 3] = [4096, 64 * 1024, 4 * 1024 * 1024];
/// How long a submission may take: a floor, and one millisecond per megabyte (a tenth of a
/// percent of the engines' measured rate).
const WAIT_FLOOR_MS: u64 = 1000;
const WAIT_BYTES_PER_MS: u64 = 1_000_000;
/// How long the signal count of a trial copy must stay unchanged to be taken as settled.
const SETTLE: Duration = Duration::from_millis(50);

/// Sync-object pools of the runtime's stock configuration. An object of this transport must lie
/// outside every one of them that is on its sync manager.
const POOLS: &[&str] = &[
    "network_completion_queue_sos_0",
    "network_gp_sos_0",
    "network_completion_queue_sos_1",
    "network_gp_sos_1",
    "network_completion_queue_sos_2",
    "network_gp_sos_2",
    "network_completion_queue_sos_3",
    "network_gp_sos_3",
    "completion_group_credits_sos",
    "distributed_completion_group_credits_sos",
    "compute_completion_queues_sfg_sos",
    "host_fence_counters_sos",
    "compute_completion_queues_sos",
    "long_sos_network_completion_queue_internal_0",
    "long_sos_network_completion_queue_internal_1",
    "long_sos_network_completion_queue_internal_2",
    "long_sos_network_completion_queue_internal_3",
    "long_sos_network_completion_queue_external_0",
    "long_sos_network_completion_queue_external_1",
    "long_sos_network_completion_queue_external_2",
    "long_sos_network_completion_queue_external_3",
    "long_sos",
    "compute_sos_set_sos",
    "compute_completion_queue_tdr_sos",
    "pdma_rx_completion_queue_tdr_sos",
    "pdma_tx_completion_queue_tdr_sos",
    "pdma_tx_commands_completion_queue_tdr_sos",
    "pdma_device2device_completion_queue_tdr_sos",
    "reserved_sos_1",
    "pdma_tx_queues_sos",
    "pdma_tx_commands_queues_sos",
    "pdma_rx_queues_sos",
    "network_init_sos",
    "pdma_device2device_queues_sos",
    "reserved_sos_2",
    "lkd_reserved_sos",
    "compute_gp_sos",
    "sos_pool_long_monitor_wa",
];

// ---- the runtime's scheduler-access library (the copy the runtime already loaded) ----

type Handle = *mut c_void;

/// Room after each structure the library fills: a newer library whose structure grew writes
/// into the padding, not past it.
const PAD: usize = 512;

#[repr(C)]
struct StreamInfo {
    name: *const c_char,
    scheduler: Handle,
    index: c_uint,
    kind: c_uint,
    current_pi: c_uint,
    control_core_buffer: Handle,
    submission_alignment: c_uint,
    command_alignment: c_uint,
    priority: c_uint,
    direct_mode: bool,
    fence_counter_address: u64,
    _pad: [u8; PAD],
}

#[repr(C)]
struct BufferInfo {
    pool: Handle,
    core_address: u32,
    host_address: *mut c_void,
    device_address: u64,
    _pad: [u8; PAD],
}

#[repr(C)]
struct CoreInfo {
    scal: Handle,
    name: *const c_char,
    idx: c_uint,
    dccm_message_queue_address: u64,
    _pad: [u8; PAD],
}

#[repr(C)]
struct SoPoolInfo {
    scal: Handle,
    sm_index: c_uint,
    sm_base_addr: u64,
    name: *const c_char,
    size: c_uint,
    base_idx: c_uint,
    dcore_index: c_uint,
    _pad: [u8; PAD],
}

#[repr(C)]
struct SmInfo {
    idx: c_uint,
    objs: *mut u32,
    glbl: *mut u32,
    _pad: [u8; PAD],
}

struct Scal {
    lib: Handle,
    get_handle_from_fd: unsafe extern "C" fn(c_int, *mut Handle) -> c_int,
    get_pool_handle_by_name: unsafe extern "C" fn(Handle, *const c_char, *mut Handle) -> c_int,
    control_core_get_info: unsafe extern "C" fn(Handle, *mut CoreInfo) -> c_int,
    get_stream_handle_by_name: unsafe extern "C" fn(Handle, *const c_char, *mut Handle) -> c_int,
    stream_set_commands_buffer: unsafe extern "C" fn(Handle, Handle) -> c_int,
    stream_submit: unsafe extern "C" fn(Handle, c_uint, c_uint) -> c_int,
    stream_get_info: unsafe extern "C" fn(Handle, *mut StreamInfo) -> c_int,
    get_so_pool_handle_by_name: unsafe extern "C" fn(Handle, *const c_char, *mut Handle) -> c_int,
    so_pool_get_info: unsafe extern "C" fn(Handle, *mut SoPoolInfo) -> c_int,
    get_sm_info: unsafe extern "C" fn(Handle, c_uint, *mut SmInfo) -> c_int,
    allocate_buffer: unsafe extern "C" fn(Handle, u64, *mut Handle) -> c_int,
    free_buffer: unsafe extern "C" fn(Handle) -> c_int,
    buffer_get_info: unsafe extern "C" fn(Handle, *mut BufferInfo) -> c_int,
    write_mapped_reg: unsafe extern "C" fn(*mut u32, u32),
    read_mapped_reg: unsafe extern "C" fn(*mut u32) -> u32,
}

const RTLD_NOW: c_int = 2;
const RTLD_NOLOAD: c_int = 4;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

impl Scal {
    fn load() -> Result<Self, String> {
        let name = CString::new("libscal.so").unwrap();
        // SAFETY: RTLD_NOLOAD only returns the copy the runtime already loaded; nothing new runs.
        let lib = unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_NOLOAD) };
        if lib.is_null() {
            return Err("the runtime's scheduler-access library is not loaded".into());
        }
        fn sym<T: Copy>(lib: Handle, name: &str) -> Result<T, String> {
            let c = CString::new(name).unwrap();
            // SAFETY: valid handle and symbol name.
            let p = unsafe { dlsym(lib, c.as_ptr()) };
            if p.is_null() {
                return Err(format!("{name} not found in the scheduler-access library"));
            }
            debug_assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>());
            // SAFETY: `T` is a function pointer type of the library's documented signature.
            Ok(unsafe { std::mem::transmute_copy(&p) })
        }
        let load = || -> Result<Self, String> {
            Ok(Self {
                lib,
                get_handle_from_fd: sym(lib, "scal_get_handle_from_fd")?,
                get_pool_handle_by_name: sym(lib, "scal_get_pool_handle_by_name")?,
                control_core_get_info: sym(lib, "scal_control_core_get_info")?,
                get_stream_handle_by_name: sym(lib, "scal_get_stream_handle_by_name")?,
                stream_set_commands_buffer: sym(lib, "scal_stream_set_commands_buffer")?,
                stream_submit: sym(lib, "scal_stream_submit")?,
                stream_get_info: sym(lib, "scal_stream_get_info")?,
                get_so_pool_handle_by_name: sym(lib, "scal_get_so_pool_handle_by_name")?,
                so_pool_get_info: sym(lib, "scal_so_pool_get_info")?,
                get_sm_info: sym(lib, "scal_get_sm_info")?,
                allocate_buffer: sym(lib, "scal_allocate_buffer")?,
                free_buffer: sym(lib, "scal_free_buffer")?,
                buffer_get_info: sym(lib, "scal_buffer_get_info")?,
                write_mapped_reg: sym(lib, "scal_write_mapped_reg")?,
                read_mapped_reg: sym(lib, "scal_read_mapped_reg")?,
            })
        };
        load().inspect_err(|_| {
            // SAFETY: matches the dlopen above (a reference count only).
            unsafe { dlclose(lib) };
        })
    }
}

impl Drop for Scal {
    fn drop(&mut self) {
        // SAFETY: matches the dlopen in `load` (a reference count only).
        unsafe { dlclose(self.lib) };
    }
}

// ---- command bytes ----

/// The eight words of one linear copy of `bytes` bytes from `src` to `dst`, signalling on the
/// sync object whose bus address is `sob_bus`.
pub fn encode_copy(dst: u64, src: u64, bytes: u32, sob_bus: u32) -> [u32; 8] {
    [
        // scheduler header: opcode, engine group, size of the command in bytes
        OP_ENGINE_OPS | (GROUP_REDUCTION0 << 5) | ((CMD_BYTES as u32) << 16),
        // engine opcode, and the low 27 bits of the sync object's address
        ENG_LINEAR_COPY | ((sob_bus & 0x7ff_ffff) << 4),
        // element sizes in and out, element type
        ELEM_32BIT | (ELEM_32BIT << 2) | (ELEM_FLOAT << 4),
        bytes,
        dst as u32,
        (dst >> 32) as u32,
        src as u32,
        // 24 address bits of the source; no reduction
        ((src >> 32) as u32) & 0xff_ffff,
    ]
}

/// Why a copy was not made, or did not end.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EdmaError {
    /// A range these engines may not copy; nothing was submitted and the transport is unchanged.
    Refused(String),
    /// The transport is dead; nothing was submitted by this call.
    Dead(String),
    /// The transport died during this call. `live`: a command may still be running.
    Died { why: String, live: bool },
}

impl std::fmt::Display for EdmaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused(w) => write!(f, "not copied on the network engines: {w}"),
            Self::Dead(w) => write!(f, "the network-engine transport is out of use: {w}"),
            Self::Died { why, live } => write!(
                f,
                "the network-engine transport failed: {why}{}",
                if *live {
                    " (a copy may still be running: device memory stays allocated until the card is released)"
                } else {
                    ""
                }
            ),
        }
    }
}

/// What one copy did.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EdmaStats {
    pub bytes: u64,
    pub ranges: u64,
    pub commands: u64,
    pub submissions: u64,
    pub encode_s: f64,
    pub wait_s: f64,
}

/// The commands of a copy, in order: `(source, destination, bytes)` of each.
/// `Err`: the first range or command the verified rules refuse. Every range and every command
/// cut from it passes `ne_range_ok`, and no destination of the copy overlaps another range of
/// it (`ne_apart`): the engines run the commands of a submission side by side.
pub fn plan_commands(ranges: &[(u64, u64, u64)], min_bytes: u64) -> Result<Vec<(u64, u64, u32)>, String> {
    let refused = |src: u64, dst: u64, bytes: u64| {
        format!(
            "a range of {bytes} bytes from 0x{src:x} to 0x{dst:x} (overlapping, not whole 4-byte words, under {min_bytes} bytes, or in different address regions)"
        )
    };
    let mut cmds = Vec::with_capacity(ranges.len());
    // (start, end, is a destination) of every range, for the walk in address order below
    let mut spans: Vec<(u64, u64, bool)> = Vec::with_capacity(2 * ranges.len());
    for &(src, dst, bytes) in ranges {
        if bytes == 0 {
            continue;
        }
        // (a sum that wraps is refused before the rule builds it)
        let (Some(src_end), Some(dst_end)) = (src.checked_add(bytes), dst.checked_add(bytes)) else {
            return Err(format!("a range of {bytes} bytes wraps the address space"));
        };
        if !ne_range_ok(src, dst, bytes, WORD, min_bytes, HIGH_PART) {
            return Err(refused(src, dst, bytes));
        }
        spans.push((src, src_end, false));
        spans.push((dst, dst_end, true));
        let mut left = bytes / WORD;
        let mut off = 0u64;
        while left > 0 {
            let take = ne_piece(left, MAX_PIECE_WORDS);
            let n = take * WORD;
            // a command is itself a range the engines must be allowed to copy (the last one of
            // a long range could be smaller than the smallest trial)
            if take == 0 || !ne_range_ok(src + off, dst + off, n, WORD, min_bytes, HIGH_PART) {
                return Err(refused(src + off, dst + off, n));
            }
            cmds.push((src + off, dst + off, n as u32));
            off += n;
            left -= take;
        }
    }
    // in address order: a destination lies after everything before it, and everything lies
    // after every destination before it (sources may share bytes with each other)
    spans.sort_unstable();
    let (mut end_all, mut end_dst) = (0u64, 0u64);
    for &(start, end, is_dst) in &spans {
        if !ne_apart(if is_dst { end_all } else { end_dst }, start) {
            return Err(format!(
                "the range at 0x{start:x} overlaps another range of the same copy"
            ));
        }
        end_all = end_all.max(end);
        if is_dst {
            end_dst = end_dst.max(end);
        }
    }
    Ok(cmds)
}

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
    fn trial(&mut self, src: u64, dst: u64, bytes: u64) -> Result<u64, EdmaError> {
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

/// `gaudium --probe-park-copy [GiB]`: validates this transport on the card before any model
/// uses it, and measures it against ordinary device-to-device copies on the same ranges.
///
/// Every copy is checked: the destination region is filled with a marker first, and read back
/// whole afterwards, so a byte that was not copied, copied wrong or written outside a range
/// shows. The cases: the range sets of a parked prefix (128 runs of K/V rows and one state
/// extent, for three prefix lengths); word-aligned ranges at odd offsets and sizes; one range
/// larger than a command copies; and enough commands to wrap the command ring several times,
/// in many submissions and in one. Lines that start `PARKCOPY,` are a CSV of the timed copies.
pub fn probe(gib: u64) -> Result<(), String> {
    use crate::synapse::device::HpuDevice;
    use crate::synapse::ffi::SynapseApi;
    use crate::verified::HbmCat;
    use std::sync::Arc;
    const MIB: u64 = 1 << 20;
    const KIB: u64 = 1 << 10;
    let gib = gib.clamp(2, 8);
    let region = (gib << 30) / 2;
    let api = Arc::new(SynapseApi::load_default().map_err(|e| format!("load libSynapse.so: {e}"))?);
    let mut dev =
        HpuDevice::open_gaudi2(Arc::clone(&api)).map_err(|e| format!("open Gaudi 2: {e}"))?;
    let (free, total) = dev.memory_info().map_err(|e| format!("memory info: {e}"))?;
    println!(
        "park-copy probe: {gib} GiB of device memory; card free {:.2} of {:.2} GiB; communication layer {}",
        free as f64 / (1u64 << 30) as f64,
        total as f64 / (1u64 << 30) as f64,
        if super::comm_layer::is_off() { "off" } else { "on" }
    );
    let base = dev
        .dmalloc(2 * region, HbmCat::CatScratch, "park_copy_probe")
        .map_err(|e| format!("allocate {gib} GiB of device memory: {e}"))?;
    dev.seal_with_shared_workspace(0)
        .map_err(|e| format!("seal: {e}"))?;
    let (src, dst) = (base, base + region);
    let edma = match dev.enable_net_edma(src, dst, true) {
        Ok(n) => {
            println!("network engines: in use, {n} completion signals per command");
            true
        }
        Err(e) => {
            println!("network engines: NOT in use ({e}); only ordinary copies are measured");
            false
        }
    };

    // the source: a pattern of every bit combination over the whole region used
    let used = (region - MIB).min(1280 * MIB);
    let chunk = 32 * MIB;
    let mut pattern = vec![0u8; used as usize];
    let mut x = 0x2545_f491_4f6c_dd1du64;
    for w in pattern.chunks_exact_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        w.copy_from_slice(&x.to_le_bytes());
    }
    let put = |dev: &HpuDevice, addr: u64, bytes: &[u8]| -> Result<(), String> {
        for (i, c) in bytes.chunks(chunk as usize).enumerate() {
            dev.copy_h2d_sync(c, addr + i as u64 * chunk)
                .map_err(|e| format!("write device memory: {e}"))?;
        }
        Ok(())
    };
    let get = |dev: &HpuDevice, addr: u64, bytes: &mut [u8]| -> Result<(), String> {
        for (i, c) in bytes.chunks_mut(chunk as usize).enumerate() {
            dev.copy_d2h_sync(addr + i as u64 * chunk, c)
                .map_err(|e| format!("read device memory: {e}"))?;
        }
        Ok(())
    };
    put(&dev, src, &pattern)?;
    const MARK: u8 = 0xa5;

    // one checked copy of `ranges` (offsets into the two regions), all inside `span` bytes
    let run = |dev: &mut HpuDevice,
                   name: &str,
                   ranges: &[(u64, u64, u64)],
                   span: u64,
                   use_edma: bool,
                   repeat: i64|
     -> Result<bool, String> {
        let mark = vec![MARK; span as usize];
        put(dev, dst, &mark)?;
        let abs: Vec<(u64, u64, u64)> = ranges.iter().map(|&(s, d, n)| (src + s, dst + d, n)).collect();
        let st = dev
            .hbm_copy(&abs, use_edma)
            .map_err(|e| format!("{name}: copy: {e}"))?;
        let mut want = mark;
        for &(s, d, n) in ranges {
            want[d as usize..(d + n) as usize].copy_from_slice(&pattern[s as usize..(s + n) as usize]);
        }
        let mut got = vec![0u8; span as usize];
        get(dev, dst, &mut got)?;
        if got != want {
            let at = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0);
            return Err(format!(
                "{name}: DATA WRONG by {} at destination offset {at} (repeat {repeat})",
                if st.edma { "edma" } else { "d2d" }
            ));
        }
        if repeat >= 0 {
            println!(
                "PARKCOPY,{name},{},{},{repeat},{},{:.6},{:.6},{:.6},{}",
                ranges.len(),
                st.bytes,
                if st.edma { "edma" } else { "d2d" },
                st.wall_s * 1e3,
                st.submit_s * 1e3,
                st.wait_s * 1e3,
                st.commands
            );
        }
        Ok(st.edma)
    };
    println!("PARKCOPY,case,ranges,bytes,repeat,transport,wall_ms,submit_ms,wait_ms,commands");

    // 1. the range sets of a parked prefix
    for rows in [512u64, 1024, 1536, 4096] {
        let mut ranges = Vec::new();
        let mut end = 0u64;
        for _ in 0..128 {
            ranges.push((end, end, rows * 512));
            end += rows * 512 + 4 * KIB;
        }
        ranges.push((end, end, 156_893_184));
        end += 156_893_184 + 4 * KIB;
        if end > used {
            continue;
        }
        for repeat in -2i64..12 {
            for arm in 0..2 {
                let use_edma = edma && (arm + repeat.rem_euclid(2)) % 2 == 0;
                if !edma && arm == 1 {
                    continue;
                }
                let went = run(&mut dev, &format!("prefix{rows}"), &ranges, end, use_edma, repeat)?;
                if use_edma && !went {
                    return Err("a copy asked for on the network engines went the ordinary way".into());
                }
            }
        }
    }
    if edma {
        // 2. word-aligned ranges at odd offsets and sizes (source and destination offsets differ)
        let mut ranges = Vec::new();
        let (mut s, mut d) = (4u64, 12u64);
        for k in 0..64u64 {
            let n = 4096 + 4 * (k * 37 % 1021);
            ranges.push((s, d, n));
            s += n + 4 * (1 + k % 5);
            d += n + 4 * (2 + k % 7);
        }
        run(&mut dev, "odd-offsets", &ranges, d.max(s) + 4 * KIB, true, 0)?;
        println!("odd offsets and sizes: 64 ranges right, nothing written between them");

        // 3. one range larger than a command copies
        if used >= 1024 * MIB + 8 * KIB {
            let n = 1024 * MIB + 4 * KIB;
            run(&mut dev, "over-1GiB", &[(0, 0, n)], n + 4 * KIB, true, 0)?;
            println!("one range of 1 GiB + 4 KiB: right (cut into commands)");
        }

        // 4. the command ring wraps: many submissions, then one copy of more commands than the
        //    ring holds
        let small: Vec<(u64, u64, u64)> = (0..129u64).map(|k| (k * 8 * KIB, k * 8 * KIB, 4 * KIB)).collect();
        let span = 129 * 8 * KIB;
        for i in 0..200 {
            run(&mut dev, "wrap-many", &small, span, true, if i % 50 == 0 { i } else { -1 })?;
        }
        println!("ring wrap: 200 submissions of 129 commands (25,800 commands, a ring of 8,192) right");
        let many: Vec<(u64, u64, u64)> = (0..20_000u64).map(|k| (k * 8 * KIB, k * 8 * KIB, 4 * KIB)).collect();
        if 20_000 * 8 * KIB <= used {
            run(&mut dev, "wrap-one", &many, 20_000 * 8 * KIB, true, 0)?;
            println!("ring wrap: one copy of 20,000 commands (three submissions) right");
        }
    }
    println!(
        "park-copy probe done; transport {}",
        match dev.net_edma_live_dead() {
            Some(why) => format!("DEAD WITH A COPY POSSIBLY RUNNING: {why}"),
            None if edma && dev.net_edma_usable() => "in use and idle".to_string(),
            None if edma => "out of use".to_string(),
            None => "not opened".to_string(),
        }
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn command_bytes_match_the_card_validated_vector() {
        // the words the site probe printed for this copy before it was run on the card
        let w = encode_copy(0x1001_6002_780c_8000, 0x1001_6001_780c_8000, 64 * 1024, 0xfc50_3e80);
        assert_eq!(
            w,
            [
                0x0020_0046, 0x4503_e801, 0x0000_002a, 0x0001_0000, 0x780c_8000, 0x1001_6002,
                0x780c_8000, 0x0001_6001
            ]
        );
    }

    #[test]
    fn a_range_is_cut_into_commands_that_cover_it_exactly() {
        let gib = 1u64 << 30;
        let cmds = plan_commands(&[(0x1000_0000_0000, 0x1001_0000_0000, 2 * gib + 4096)], 4096).unwrap();
        assert_eq!(cmds.len(), 3);
        let mut next = (0x1000_0000_0000u64, 0x1001_0000_0000u64);
        let mut total = 0u64;
        for &(s, d, n) in &cmds {
            assert_eq!((s, d), next);
            assert!(n as u64 <= gib && n % 4 == 0);
            next = (s + n as u64, d + n as u64);
            total += n as u64;
        }
        assert_eq!(total, 2 * gib + 4096);
    }

    #[test]
    fn ranges_the_engines_may_not_copy_are_refused() {
        let ok = (0x1000_0000u64, 0x2000_0000u64, 8192u64);
        assert!(plan_commands(&[ok], 4096).is_ok());
        // overlap, odd size, odd address, under the smallest trial, another address region
        assert!(plan_commands(&[(0x1000, 0x1800, 4096)], 4096).is_err());
        assert!(plan_commands(&[(ok.0, ok.1, 8190)], 4096).is_err());
        assert!(plan_commands(&[(ok.0 + 2, ok.1, 8192)], 4096).is_err());
        assert!(plan_commands(&[(ok.0, ok.1 + 1, 8192)], 4096).is_err());
        assert!(plan_commands(&[(ok.0, ok.1, 2048)], 4096).is_err());
        assert!(plan_commands(&[(ok.0, ok.1 | (1 << 57), 8192)], 4096).is_err());
        assert!(plan_commands(&[(ok.0, ok.1 | (1 << 56), 8192)], 4096).is_err());
        // a long range whose last command would be smaller than the smallest trial
        assert!(plan_commands(&[(0x1000_0000_0000, 0x1001_0000_0000, (1 << 30) + 4)], 4096).is_err());
        // two ranges of one copy: a destination over another destination, or over a source
        assert!(plan_commands(&[(0x1000_0000, 0x2000_0000, 8192), (0x3000_0000, 0x2000_1000, 8192)], 4096).is_err());
        assert!(plan_commands(&[(0x1000_0000, 0x2000_0000, 8192), (0x2000_1000, 0x4000_0000, 8192)], 4096).is_err());
        // a destination that starts inside an earlier source, and a source inside an earlier
        // destination
        assert!(plan_commands(&[(0x1000_0000, 0x2000_0000, 8192), (0x3000_0000, 0x1000_1000, 8192)], 4096).is_err());
        assert!(plan_commands(&[(0x1000_0000, 0x2000_0000, 8192), (0x2000_1000, 0x3000_0000, 8192)], 4096).is_err());
        // sources may share bytes; ranges that only touch are fine
        assert!(plan_commands(&[(0x1000_0000, 0x2000_0000, 8192), (0x1000_0000, 0x3000_0000, 8192)], 4096).is_ok());
        assert!(plan_commands(&[(0x1000_0000, 0x2000_0000, 8192), (0x1000_2000, 0x2000_2000, 8192)], 4096).is_ok());
        // an empty range is nothing to copy, not an error
        assert_eq!(plan_commands(&[(ok.0, ok.1, 0)], 4096).unwrap().len(), 0);
    }

    #[test]
    fn commands_never_cross_a_scheduler_block_or_the_ring_end() {
        // the measured geometry: blocks of 256 bytes, units of 4
        assert!(ne_geometry_ok(RING_BYTES, 256, CMD_BYTES, 4));
        let slots = ne_ring_slots(RING_BYTES, CMD_BYTES);
        assert_eq!(slots, 8192);
        for n in (0..3 * slots).step_by(7).chain([slots - 1, slots, slots + 1, 2 * slots - 1]) {
            let off = ne_cmd_off(ne_cmd_slot(n, slots), CMD_BYTES);
            assert!(off + CMD_BYTES <= RING_BYTES);
            assert_eq!(off / 256, (off + CMD_BYTES - 1) / 256, "command {n} crosses a block");
        }
        // geometries that would let a command cross a block are refused
        assert!(!ne_geometry_ok(RING_BYTES, 48, CMD_BYTES, 4));
        assert!(!ne_geometry_ok(RING_BYTES, 256, CMD_BYTES, 24));
        assert!(!ne_geometry_ok(CMD_BYTES, 32, CMD_BYTES, 4));
    }

    #[test]
    fn a_submission_fits_the_counter_and_never_laps_the_ring() {
        let slots = ne_ring_slots(RING_BYTES, CMD_BYTES);
        let room = ne_batch_room(slots);
        assert_eq!(room, slots - 1);
        for signals in 1..=8u64 {
            for left in [1u64, 129, 8191, 8192, 100_000] {
                let n = ne_batch_cmds(left, signals, COUNT_MAX, room);
                assert!(n >= 1 && n <= left && n <= room);
                assert!(ne_batch_target(n, signals) <= COUNT_MAX);
            }
        }
        // today's values: three signals per command gives 10,922 commands per count, so the
        // ring's room is the bound
        assert_eq!(ne_batch_cmds(100_000, 3, COUNT_MAX, room), 8191);
    }

    #[test]
    fn the_transport_dies_for_good_and_keeps_live_memory() {
        let mut s = NeState::NeIdle;
        s = ne_step(s, NeEv::NeSubmit);
        assert!(!ne_may_submit(s) && !ne_may_free(s));
        s = ne_step(s, NeEv::NeDone);
        assert!(ne_may_submit(s) && ne_may_free(s));
        // a timeout while a submission is in flight
        let dead = ne_step(ne_step(s, NeEv::NeSubmit), NeEv::NeTimeout);
        for ev in [NeEv::NeSubmit, NeEv::NeDone, NeEv::NeTimeout, NeEv::NeOver, NeEv::NeFault, NeEv::NeSuspect] {
            let after = ne_step(dead, ev);
            assert!(!ne_may_submit(after) && !ne_may_free(after));
        }
        // a fault with nothing in flight ends it, and its memory may go
        let quiet = ne_step(s, NeEv::NeFault);
        assert!(!ne_may_submit(quiet) && ne_may_free(quiet));
        // evidence that a command misbehaved ends it and keeps its memory, whatever it was
        for from in [s, ne_step(s, NeEv::NeSubmit), quiet, dead] {
            let live = ne_step(from, NeEv::NeSuspect);
            assert!(!ne_may_submit(live) && !ne_may_free(live));
        }
    }
}

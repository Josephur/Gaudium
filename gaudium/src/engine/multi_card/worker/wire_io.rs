//! The plain fields those commands are written and read with.

use super::super::pci::PciAddr;
use super::super::transport::{HopTiming, TransportKind};
use super::{WorkerOpenSpec, WIRE_MAGIC};
use crate::card_meter::Counted;
use crate::live_report::CardCounts;
use std::io::{self, Read, Write};
use std::path::PathBuf;

// ---------------------------------------------------------------------------
// Compact binary framing over UnixStream (no external serialization crates).
// ---------------------------------------------------------------------------

pub(super) const TAG_PREFIX: u8 = 15;
pub(super) const RTAG_PREFIX: u8 = 111;
pub(super) const TAG_OPEN: u8 = 1;
pub(super) const TAG_RUN_STEP: u8 = 2;
pub(super) const TAG_RUN_TILE: u8 = 3;
pub(super) const TAG_RESET_LANE: u8 = 4;
pub(super) const TAG_ROLLBACK_LANE: u8 = 5;
pub(super) const TAG_CLOSE: u8 = 6;
pub(super) const TAG_MTP_DRAFT: u8 = 7;
pub(super) const TAG_SET_DECODE_CACHE: u8 = 8;
pub(super) const TAG_STAGE_SOFT_EMBEDDINGS: u8 = 9;
pub(super) const TAG_SAVE_LANE_CHECKPOINT: u8 = 10;
pub(super) const TAG_RESTORE_LANE_CHECKPOINT: u8 = 11;
pub(super) const TAG_ENCODE_IMAGES: u8 = 12;
pub(super) const TAG_MTP_DRAFT_BATCH: u8 = 14;
pub(super) const TAG_READ_SCORES: u8 = 13;

// (apart from the others, whose numbers go on)
pub(super) const TAG_LANE_NOTE: u8 = 40;

pub(super) const RTAG_READY: u8 = 101;
pub(super) const RTAG_STEP_DONE: u8 = 102;
pub(super) const RTAG_TILE_DONE: u8 = 103;
pub(super) const RTAG_ACK: u8 = 104;
pub(super) const RTAG_CLOSED: u8 = 105;
pub(super) const RTAG_ERROR: u8 = 106;
pub(super) const RTAG_DRAFT_DONE: u8 = 107;
pub(super) const RTAG_IMAGES_ENCODED: u8 = 108;
pub(super) const RTAG_SCORES_READ: u8 = 109;
pub(super) const RTAG_DRAFT_BATCH_DONE: u8 = 110;
pub(super) const RTAG_LANE_NOTED: u8 = 140;

pub(super) fn put_u8(w: &mut impl Write, v: u8) -> io::Result<()> {
    w.write_all(&[v])
}
pub(super) fn put_u32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
pub(super) fn put_u64(w: &mut impl Write, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
pub(super) fn put_i32(w: &mut impl Write, v: i32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
pub(super) fn put_f64(w: &mut impl Write, v: f64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
pub(super) fn put_str(w: &mut impl Write, s: &str) -> io::Result<()> {
    let bytes = s.as_bytes();
    put_u32(w, u32::try_from(bytes.len()).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "string too long"))?)?;
    w.write_all(bytes)
}
pub(super) fn put_hop(w: &mut impl Write, h: Option<HopTiming>) -> io::Result<()> {
    match h {
        None => put_u8(w, 0),
        Some(t) => {
            put_u8(w, 1)?;
            put_u64(w, t.bytes)?;
            put_f64(w, t.elapsed_us)?;
            put_f64(w, t.dma_us)
        }
    }
}
pub(super) fn put_counts(w: &mut impl Write, c: &Option<CardCounts>) -> io::Result<()> {
    let Some(c) = c else { return put_u8(w, 0) };
    put_u8(w, 1)?;
    for of in &c.of {
        put_u8(w, u8::from(of.is_some()))?;
        if let Some(n) = of {
            put_f64(w, n.secs)?;
            put_f64(w, n.read)?;
            put_f64(w, n.written)?;
            put_u64(w, n.steps)?;
            put_u64(w, n.tiles)?;
        }
    }
    match &c.refused {
        None => put_u8(w, 0),
        Some(None) => put_u8(w, 1),
        Some(Some(why)) => {
            put_u8(w, 2)?;
            put_str(w, why)
        }
    }
}
// TODO(rusty-bends-overhaul): a window that crosses the socket has a positive, finite length and no
// negative count, so every rate made of it is a number.
pub(super) fn get_counts(r: &mut impl Read) -> io::Result<Option<CardCounts>> {
    let bad = |what: &str| io::Error::new(io::ErrorKind::InvalidData, format!("invalid card counts: {what}"));
    match get_u8(r)? {
        0 => return Ok(None),
        1 => {}
        _ => return Err(bad("tag")),
    }
    let mut c = CardCounts::default();
    for of in &mut c.of {
        *of = match get_u8(r)? {
            0 => None,
            1 => {
                let n = Counted {
                    secs: get_f64(r)?,
                    read: get_f64(r)?,
                    written: get_f64(r)?,
                    steps: get_u64(r)?,
                    tiles: get_u64(r)?,
                };
                let sane = n.secs.is_finite() && n.secs > 0.0 && [n.read, n.written].iter().all(|b| b.is_finite() && *b >= 0.0);
                Some(if sane { n } else { return Err(bad("window")) })
            }
            _ => return Err(bad("window tag")),
        };
    }
    c.refused = match get_u8(r)? {
        0 => None,
        1 => Some(None),
        2 => Some(Some(get_str(r)?)),
        _ => return Err(bad("reason tag")),
    };
    Ok(Some(c))
}

pub(super) fn get_u8(r: &mut impl Read) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
pub(super) fn get_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
pub(super) fn get_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
pub(super) fn get_i32(r: &mut impl Read) -> io::Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}
pub(super) fn get_f64(r: &mut impl Read) -> io::Result<f64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(f64::from_le_bytes(b))
}
pub(super) fn get_str(r: &mut impl Read) -> io::Result<String> {
    let len = get_u32(r)? as usize;
    if len > 16 << 20 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "wire string exceeds 16 MiB"));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}
pub(super) fn get_hop(r: &mut impl Read) -> io::Result<Option<HopTiming>> {
    match get_u8(r)? {
        0 => Ok(None),
        1 => Ok(Some(HopTiming {
            bytes: get_u64(r)?,
            elapsed_us: get_f64(r)?,
            dma_us: get_f64(r)?,
        })),
        _ => Err(io::Error::new(io::ErrorKind::InvalidData, "invalid hop tag")),
    }
}

fn transport_to_u8(k: TransportKind) -> u8 {
    match k {
        TransportKind::SingleCard => 0,
        TransportKind::HostMemory => 1,
        TransportKind::NicRawDb => 2,
        TransportKind::NicWtd => 3,
        TransportKind::VendorNicFw => 4,
    }
}

fn transport_from_u8(v: u8) -> io::Result<TransportKind> {
    match v {
        0 => Ok(TransportKind::SingleCard),
        1 => Ok(TransportKind::HostMemory),
        2 => Ok(TransportKind::NicRawDb),
        3 => Ok(TransportKind::NicWtd),
        4 => Ok(TransportKind::VendorNicFw),
        _ => Err(io::Error::new(io::ErrorKind::InvalidData, "invalid transport kind")),
    }
}

pub fn write_open_spec(w: &mut impl Write, s: &WorkerOpenSpec) -> io::Result<()> {
    put_u8(w, TAG_OPEN)?;
    put_u64(w, WIRE_MAGIC)?;
    put_u32(w, s.rank as u32)?;
    put_u32(w, s.world_size as u32)?;
    put_str(w, &s.pci.canonical())?;
    put_u32(w, s.accel_index)?;
    put_u8(w, s.module_id.map_or(0xff, |m| m))?;
    put_u32(w, s.block_start as u32)?;
    put_u32(w, s.block_end as u32)?;
    let flags = u8::from(s.has_embedding)
        | (u8::from(s.has_vision) << 1)
        | (u8::from(s.has_final_head) << 2)
        | (u8::from(s.has_drafter) << 3)
        | (u8::from(s.allow_network_firmware) << 4);
    put_u8(w, flags)?;
    put_u64(w, s.max_ctx)?;
    put_u32(w, s.lanes as u32)?;
    put_u32(w, s.max_step_rows)?;
    put_u32(w, s.tile_rows)?;
    put_u64(w, s.border_token_bytes)?;
    put_u64(w, s.planned_hbm_bytes)?;
    put_u8(w, transport_to_u8(s.transport_kind))?;
    put_u32(w, s.ring_slots as u32)?;
    put_u64(w, s.max_slot_bytes as u64)?;
    put_u8(w, s.kv_format_tag)?;
    put_u8(w, s.indexer_format_tag)?;
    put_u64(w, s.vision_max_patches)?;
    put_str(w, &s.model_dir.to_string_lossy())?;
    put_str(w, &s.kernels_dir.to_string_lossy())?;
    w.flush()
}

pub fn read_open_spec(r: &mut impl Read) -> io::Result<WorkerOpenSpec> {
    if get_u8(r)? != TAG_OPEN {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "expected OPEN frame"));
    }
    if get_u64(r)? != WIRE_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "multi-card worker wire magic mismatch"));
    }
    let rank = get_u32(r)? as usize;
    let world_size = get_u32(r)? as usize;
    let pci = PciAddr::parse(&get_str(r)?).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let accel_index = get_u32(r)?;
    let raw_mod = get_u8(r)?;
    let module_id = (raw_mod != 0xff).then_some(raw_mod);
    let block_start = get_u32(r)? as usize;
    let block_end = get_u32(r)? as usize;
    let flags = get_u8(r)?;
    let max_ctx = get_u64(r)?;
    let lanes = get_u32(r)? as usize;
    let max_step_rows = get_u32(r)?;
    let tile_rows = get_u32(r)?;
    let border_token_bytes = get_u64(r)?;
    let planned_hbm_bytes = get_u64(r)?;
    let transport_kind = transport_from_u8(get_u8(r)?)?;
    let ring_slots = get_u32(r)? as usize;
    let max_slot_bytes = get_u64(r)? as usize;
    let kv_format_tag = get_u8(r)?;
    let indexer_format_tag = get_u8(r)?;
    let vision_max_patches = get_u64(r)?;
    let model_dir = PathBuf::from(get_str(r)?);
    let kernels_dir = PathBuf::from(get_str(r)?);
    Ok(WorkerOpenSpec {
        rank,
        world_size,
        pci,
        accel_index,
        module_id,
        block_start,
        block_end,
        has_embedding: (flags & 1) != 0,
        has_vision: (flags & 2) != 0,
        has_final_head: (flags & 4) != 0,
        has_drafter: (flags & 8) != 0,
        allow_network_firmware: (flags & 16) != 0,
        max_ctx,
        lanes,
        max_step_rows,
        tile_rows,
        border_token_bytes,
        planned_hbm_bytes,
        transport_kind,
        ring_slots,
        max_slot_bytes,
        kv_format_tag,
        indexer_format_tag,
        vision_max_patches,
        model_dir,
        kernels_dir,
    })
}

pub(super) fn put_f32_slice(w: &mut impl Write, v: &[f32]) -> io::Result<()> {
    put_u32(w, u32::try_from(v.len()).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "f32 slice too long"))?)?;
    if !v.is_empty() {
        let mut raw = Vec::with_capacity(v.len() * 4);
        for &x in v {
            raw.extend_from_slice(&x.to_le_bytes());
        }
        w.write_all(&raw)?;
    }
    Ok(())
}
pub(super) fn get_f32_vec(r: &mut impl Read) -> io::Result<Vec<f32>> {
    let n = get_u32(r)? as usize;
    if n > (32 << 20) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "logits payload exceeds 32M f32s"));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

pub(super) fn put_bytes(w: &mut impl Write, v: &[u8]) -> io::Result<()> {
    put_u32(w, v.len() as u32)?;
    w.write_all(v)
}
pub(super) fn get_bytes(r: &mut impl Read) -> io::Result<Vec<u8>> {
    let n = get_u32(r)? as usize;
    if n > (128 << 20) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "scores payload exceeds 128 MiB"));
    }
    let mut raw = vec![0u8; n];
    r.read_exact(&mut raw)?;
    Ok(raw)
}

// ---------------------------------------------------------------------------
// SCM_RIGHTS file-descriptor passing over UnixStream (Linux, zero new crates).
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
pub mod fd_pass {
    use std::ffi::c_void;
    use std::io;
    use std::mem::{size_of, zeroed};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
    use std::os::unix::net::UnixStream;

    const SOL_SOCKET: i32 = 1;
    const SCM_RIGHTS: i32 = 1;

    #[repr(C)]
    struct IoVec {
        iov_base: *mut c_void,
        iov_len: usize,
    }

    #[repr(C)]
    struct MsgHdr {
        msg_name: *mut c_void,
        msg_namelen: u32,
        _pad0: u32,
        msg_iov: *mut IoVec,
        msg_iovlen: usize,
        msg_control: *mut c_void,
        msg_controllen: usize,
        msg_flags: i32,
        _pad1: i32,
    }

    #[repr(C)]
    struct CMsgHdr {
        cmsg_len: usize,
        cmsg_level: i32,
        cmsg_type: i32,
    }

    unsafe extern "C" {
        fn sendmsg(sockfd: i32, msg: *const MsgHdr, flags: i32) -> isize;
        fn recvmsg(sockfd: i32, msg: *mut MsgHdr, flags: i32) -> isize;
    }

    const fn cmsg_align(len: usize) -> usize {
        (len + size_of::<usize>() - 1) & !(size_of::<usize>() - 1)
    }

    /// Sends one raw file descriptor over a connected `UnixStream` alongside a 1-byte marker.
    pub fn send_fd(sock: &UnixStream, fd: RawFd) -> io::Result<()> {
        let mut marker = [0x5au8; 1];
        let mut iov = IoVec { iov_base: marker.as_mut_ptr().cast(), iov_len: 1 };
        let cmsg_space = cmsg_align(size_of::<CMsgHdr>()) + cmsg_align(size_of::<RawFd>());
        let mut ctrl = vec![0usize; cmsg_space.div_ceil(size_of::<usize>())];
        let mut msg: MsgHdr = unsafe { zeroed() };
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = ctrl.as_mut_ptr().cast();
        msg.msg_controllen = cmsg_space;

        // SAFETY: `ctrl` is aligned to `usize` and large enough for header + RawFd.
        unsafe {
            let cmsg = ctrl.as_mut_ptr().cast::<CMsgHdr>();
            (*cmsg).cmsg_level = SOL_SOCKET;
            (*cmsg).cmsg_type = SCM_RIGHTS;
            (*cmsg).cmsg_len = cmsg_align(size_of::<CMsgHdr>()) + size_of::<RawFd>();
            let data = (cmsg.cast::<u8>()).add(cmsg_align(size_of::<CMsgHdr>())).cast::<RawFd>();
            *data = fd;
        }
        let n = unsafe { sendmsg(sock.as_raw_fd(), &msg, 0) };
        if n < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    /// Receives one owned file descriptor sent by [`send_fd`].
    pub fn recv_fd(sock: &UnixStream) -> io::Result<OwnedFd> {
        let mut marker = [0u8; 1];
        let mut iov = IoVec { iov_base: marker.as_mut_ptr().cast(), iov_len: 1 };
        let cmsg_space = cmsg_align(size_of::<CMsgHdr>()) + cmsg_align(size_of::<RawFd>());
        let mut ctrl = vec![0usize; cmsg_space.div_ceil(size_of::<usize>())];
        let mut msg: MsgHdr = unsafe { zeroed() };
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = ctrl.as_mut_ptr().cast();
        msg.msg_controllen = cmsg_space;

        let n = unsafe { recvmsg(sock.as_raw_fd(), &mut msg, 0) };
        if n <= 0 {
            return Err(if n == 0 {
                io::Error::new(io::ErrorKind::UnexpectedEof, "EOF waiting for SCM_RIGHTS fd")
            } else {
                io::Error::last_os_error()
            });
        }
        if marker[0] != 0x5a {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad SCM_RIGHTS marker"));
        }
        // SAFETY: kernel wrote a valid CMsgHdr + RawFd into `ctrl` when `msg_controllen >= cmsg_len`.
        let raw_fd = unsafe {
            if msg.msg_controllen < cmsg_align(size_of::<CMsgHdr>()) + size_of::<RawFd>() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "missing SCM_RIGHTS control data"));
            }
            let cmsg = ctrl.as_ptr().cast::<CMsgHdr>();
            if (*cmsg).cmsg_level != SOL_SOCKET || (*cmsg).cmsg_type != SCM_RIGHTS {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "unexpected cmsg type"));
            }
            let data = (cmsg.cast::<u8>()).add(cmsg_align(size_of::<CMsgHdr>())).cast::<RawFd>();
            *data
        };
        if raw_fd < 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "negative fd received"));
        }
        // SAFETY: `raw_fd` is a newly installed descriptor in this process from `SCM_RIGHTS`.
        Ok(unsafe { OwnedFd::from_raw_fd(raw_fd) })
    }
}

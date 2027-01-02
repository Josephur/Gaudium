//! Live Direct-SCAL multi-card host-memory transport adapter and 4-card hop benchmark.
//!
//! Connects [`HostMemoryTransport`] to real `g2cf_exec::runtime::dag::DagSession` PDMA
//! transfers (`consume_range` for zero-alloc D2H and `upload_range` for pipelined H2D)
//! across `N >= 2` real Gaudi 2 cards selected strictly by PCI address.
//!
//! Each card runs in its own isolated worker process (wrapped with `$IG_ROOT/bin/igs with m<id>`
//! when running inside a multi-card server job), opens its own `LiveReporter::for_active_device`
//! before SCAL init, checks free HBM on its own control node, verifies every transferred byte
//! bit-for-bit across all `N - 1` hops, and drains & closes every card cleanly on every exit.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::pci::{parse_pci_list, resolve_pci_cards, CardDeviceInfo, PciAddr};
use super::transport::{
    CardMemoryIo, CardRank, CardSpan, CardTransport, HopTiming, HostMemoryTransport,
    ShmRingMapping, TransferKind, TransferTag, TransportKind,
};
use super::worker::fd_pass;
use crate::engine::direct_owner;
use crate::live_report::{job_tag_in, LiveReporter};
use g2cf_exec::runtime::dag::{DagSession, ResidentBuffer};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::path::Path;
use gaudium_base::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// CLI flag for running the live multi-card host-memory transport benchmark.
pub const TRANSPORT_BENCH_FLAG: &str = "--multi-card-transport-bench";
/// Internal worker flag spawned once per PCI card by [`run_transport_bench`].
pub const TRANSPORT_WORKER_FLAG: &str = "--multi-card-transport-worker";

/// Representative multi-card transfer sizes measured per hop (bytes):
/// - 18,432 B: 1-token residual border (~18 KB)
/// - 33,792 B: 1-token wide residual border (~34 KB)
/// - 135,168 B: 4-row speculative verify block (~132 KB)
/// - 2,162,688 B: 64-row prompt tile (~2.16 MB)
/// - 4,325,376 B: 128-row prompt tile (~4.33 MB)
/// - 8,650,752 B: 256-row prompt tile (~8.65 MB)
/// - 17,301,504 B: 512-row prompt tile (~17.30 MB)
pub const BENCH_SIZES: &[u64] = &[
    18_432,
    33_792,
    135_168,
    2_162_688,
    4_325_376,
    8_650_752,
    17_301_504,
];

const BENCH_HBM_BYTES: u64 = 64 << 20; // 64 MiB resident buffer per card
const BENCH_SLOT_BYTES: usize = 20 << 20; // 20 MiB per shm ring slot (> 17.30 MB 512-row Flash tile)
const BENCH_RING_SLOTS: usize = 2;

/// [`CardMemoryIo`] backed by a real Direct-SCAL [`DagSession`] and owned HBM [`ResidentBuffer`]s.
pub struct DirectCardMemoryIo {
    session: Option<DagSession>,
    buffers: BTreeMap<u32, ResidentBuffer>,
}

impl DirectCardMemoryIo {
    pub fn new(session: DagSession, buffers: BTreeMap<u32, ResidentBuffer>) -> Self {
        Self { session: Some(session), buffers }
    }

    pub fn session_mut(&mut self) -> Result<&mut DagSession, String> {
        self.session
            .as_mut()
            .ok_or_else(|| "DirectCardMemoryIo session already closed".to_string())
    }

    pub fn buffer(&self, id: u32) -> Result<ResidentBuffer, String> {
        self.buffers
            .get(&id)
            .copied()
            .ok_or_else(|| format!("DirectCardMemoryIo missing resident buffer id {id}"))
    }

    /// Drains and closes the owned [`DagSession`] cleanly. Idempotent.
    pub fn close(&mut self) -> Result<(), String> {
        if let Some(session) = self.session.take() {
            session.close().map_err(|e| format!("DagSession close: {e}"))?;
        }
        Ok(())
    }
}

impl CardMemoryIo for DirectCardMemoryIo {
    fn read_from_card(&mut self, src: CardSpan, dst_host: &mut [u8]) -> Result<(), String> {
        if dst_host.len() as u64 != src.bytes {
            return Err(format!(
                "D2H slice length {} != span bytes {}",
                dst_host.len(),
                src.bytes
            ));
        }
        let buf = self.buffer(src.buffer_id)?;
        let session = self.session_mut()?;
        let mut at = 0usize;
        session
            .consume_range(buf, src.offset, src.bytes, |piece| {
                let end = at + piece.len();
                if end > dst_host.len() {
                    return Err("D2H piece exceeded destination host slice".into());
                }
                dst_host[at..end].copy_from_slice(piece);
                at = end;
                Ok(())
            })
            .map_err(|e| format!("PDMA D2H consume_range ({} B): {e}", src.bytes))?;
        if at != dst_host.len() {
            return Err(format!("short PDMA D2H read: got {at} of {} B", dst_host.len()));
        }
        Ok(())
    }

    fn write_to_card(&mut self, dst: CardSpan, src_host: &[u8]) -> Result<(), String> {
        if src_host.len() as u64 != dst.bytes {
            return Err(format!(
                "H2D slice length {} != span bytes {}",
                src_host.len(),
                dst.bytes
            ));
        }
        let buf = self.buffer(dst.buffer_id)?;
        let session = self.session_mut()?;
        session
            .upload_range(buf, dst.offset, src_host)
            .map_err(|e| format!("PDMA H2D upload_range ({} B): {e}", dst.bytes))
    }
}

impl Drop for DirectCardMemoryIo {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

fn deterministic_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    for chunk in out.chunks_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let bytes = x.to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
    out
}

fn write_u64(s: &mut UnixStream, v: u64) -> Result<(), String> {
    s.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn read_u64(s: &mut UnixStream) -> Result<u64, String> {
    let mut b = [0u8; 8];
    s.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}
fn write_f64(s: &mut UnixStream, v: f64) -> Result<(), String> {
    s.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn read_f64(s: &mut UnixStream) -> Result<f64, String> {
    let mut b = [0u8; 8];
    s.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f64::from_le_bytes(b))
}
fn write_str(s: &mut UnixStream, msg: &str) -> Result<(), String> {
    write_u64(s, msg.len() as u64)?;
    s.write_all(msg.as_bytes()).map_err(|e| e.to_string())
}
fn read_str(s: &mut UnixStream) -> Result<String, String> {
    let n = read_u64(s)? as usize;
    if n > 1 << 20 {
        return Err("bench control string too large".into());
    }
    let mut buf = vec![0u8; n];
    s.read_exact(&mut buf).map_err(|e| e.to_string())?;
    String::from_utf8(buf).map_err(|e| e.to_string())
}

const OP_RUN: u64 = 1;
const OP_CLOSE: u64 = 2;
const REP_OK: u64 = 10;
const REP_ERR: u64 = 11;

/// Runs inside one isolated per-card worker process (`<worker_flag> <sock_path>`).
pub fn serve_transport_worker(args: &[String]) -> Result<(), String> {
    // (it opens its card without a `Lease`)
    gaudium_base::before_a_card()?;
    let [sock_path] = args else {
        return Err(format!("usage: {TRANSPORT_WORKER_FLAG} <unix-socket-path>"));
    };
    let mut sock = UnixStream::connect(sock_path)
        .map_err(|e| format!("connect bench socket {sock_path}: {e}"))?;
    sock.set_read_timeout(Some(Duration::from_secs(60)))
        .map_err(|e| e.to_string())?;
    sock.set_write_timeout(Some(Duration::from_secs(60)))
        .map_err(|e| e.to_string())?;

    let rank = read_u64(&mut sock)? as usize;
    let world_size = read_u64(&mut sock)? as usize;
    let pci = read_str(&mut sock)?;
    let has_rx = read_u64(&mut sock)? != 0;
    let has_tx = read_u64(&mut sock)? != 0;

    let mut rx_rings = BTreeMap::new();
    let mut tx_rings = BTreeMap::new();
    if has_rx {
        let fd = fd_pass::recv_fd(&sock).map_err(|e| format!("recv rx memfd: {e}"))?;
        let ring = ShmRingMapping::attach_memfd(fd.as_raw_fd(), BENCH_RING_SLOTS, BENCH_SLOT_BYTES)?;
        rx_rings.insert(CardRank(rank - 1), ring);
    }
    if has_tx {
        let fd = fd_pass::recv_fd(&sock).map_err(|e| format!("recv tx memfd: {e}"))?;
        let ring = ShmRingMapping::attach_memfd(fd.as_raw_fd(), BENCH_RING_SLOTS, BENCH_SLOT_BYTES)?;
        tx_rings.insert(CardRank(rank + 1), ring);
    }

    // Start live reporter BEFORE SCAL init (AGENTS.md §6.2).
    let live_name = format!("multi-card-transport-s{rank}");
    let live = LiveReporter::for_active_device(Path::new(&live_name));
    live.set_phase("loading", &format!("opening card {pci} (rank {rank}/{world_size})"));

    let dag_cfg = match direct_owner::stock_config(BENCH_HBM_BYTES) {
        Ok(c) => c,
        Err(e) => {
            let _ = write_u64(&mut sock, REP_ERR);
            let _ = write_str(&mut sock, &e);
            return Err(e);
        }
    };
    let mut session = match DagSession::open_stock_sram(dag_cfg) {
        Ok(s) => s,
        Err(e) => {
            let msg = format!("card {pci} DagSession::open_stock_sram failed: {e}");
            let _ = write_u64(&mut sock, REP_ERR);
            let _ = write_str(&mut sock, &msg);
            return Err(msg);
        }
    };
    let hbm_buf = match session.alloc_hbm_aligned(BENCH_HBM_BYTES, 4096) {
        Ok(b) => b,
        Err(e) => {
            let _ = session.close();
            let msg = format!("card {pci} alloc_hbm_aligned failed: {e}");
            let _ = write_u64(&mut sock, REP_ERR);
            let _ = write_str(&mut sock, &msg);
            return Err(msg);
        }
    };
    let buf_addr = hbm_buf.address();
    let mut buffers = BTreeMap::new();
    buffers.insert(0u32, hbm_buf);

    let io = DirectCardMemoryIo::new(session, buffers);
    let mut transport = HostMemoryTransport::new(
        CardRank(rank),
        world_size,
        Duration::from_secs(30),
        io,
        tx_rings,
        rx_rings,
    );

    live.set_phase("ready", &format!("card {pci} transport ready"));
    write_u64(&mut sock, REP_OK)?;
    write_u64(&mut sock, buf_addr)?;

    let mut worker_err: Option<String> = None;

    loop {
        let op = match read_u64(&mut sock) {
            Ok(v) => v,
            Err(e) => {
                worker_err = Some(format!("control socket EOF/error: {e}"));
                break;
            }
        };
        if op == OP_CLOSE {
            break;
        }
        if op != OP_RUN {
            worker_err = Some(format!("unknown bench op {op}"));
            break;
        }
        let seq = read_u64(&mut sock)?;
        let bytes = read_u64(&mut sock)?;
        let seed = read_u64(&mut sock)?;
        let verify = read_u64(&mut sock)? != 0;

        let step_res: Result<(f64, f64, f64, f64), String> = (|| {
            let span = CardSpan::checked_hbm(buf_addr, 0, 0, bytes)?;
            // Rank 0 seeds card HBM once per verify pass (before timing).
            if rank == 0 && verify {
                let pat = deterministic_bytes(bytes as usize, seed);
                transport.io_mut().write_to_card(span, &pat)?;
            }
            // Clear receiver HBM on verify passes to prove fresh bytes arrived.
            if rank + 1 == world_size && verify {
                let zeros = vec![0u8; bytes as usize];
                transport.io_mut().write_to_card(span, &zeros)?;
            }

            let mut rx_t = HopTiming::default();
            let mut tx_t = HopTiming::default();

            if rank > 0 {
                let tag = TransferTag {
                    step_seq: seq,
                    lane_mask: 1,
                    stage_hop: (rank - 1) as u16,
                    kind: if bytes <= 256 * 1024 {
                        TransferKind::ForwardResidual
                    } else {
                        TransferKind::ForwardTile
                    },
                };
                rx_t = transport.recv(CardRank(rank - 1), span, tag)?;
            }
            if rank + 1 < world_size {
                let tag = TransferTag {
                    step_seq: seq,
                    lane_mask: 1,
                    stage_hop: rank as u16,
                    kind: if bytes <= 256 * 1024 {
                        TransferKind::ForwardResidual
                    } else {
                        TransferKind::ForwardTile
                    },
                };
                tx_t = transport.send(CardRank(rank + 1), span, tag)?;
            }
            if rank + 1 == world_size && verify {
                let want = deterministic_bytes(bytes as usize, seed);
                let mut got = vec![0u8; bytes as usize];
                transport.io_mut().read_from_card(span, &mut got)?;
                if got != want {
                    let first = got
                        .iter()
                        .zip(&want)
                        .position(|(a, b)| a != b)
                        .unwrap_or(0);
                    return Err(format!(
                        "bit-for-bit mismatch at byte {first} of {bytes} (got {:#04x}, want {:#04x})",
                        got[first], want[first]
                    ));
                }
            }
            Ok((rx_t.elapsed_us, rx_t.dma_us, tx_t.elapsed_us, tx_t.dma_us))
        })();

        match step_res {
            Ok((rx_el, rx_dma, tx_el, tx_dma)) => {
                write_u64(&mut sock, REP_OK)?;
                write_f64(&mut sock, rx_el)?;
                write_f64(&mut sock, rx_dma)?;
                write_f64(&mut sock, tx_el)?;
                write_f64(&mut sock, tx_dma)?;
            }
            Err(e) => {
                transport.abort();
                let _ = write_u64(&mut sock, REP_ERR);
                let _ = write_str(&mut sock, &e);
                worker_err = Some(e);
                break;
            }
        }
    }

    // Always drain and close card cleanly before returning.
    transport.abort();
    let close_dev = transport.io_mut().close();
    let close_tr = transport.close();
    drop(live);

    match (worker_err, close_dev, close_tr) {
        (None, Ok(()), Ok(())) => {
            let _ = write_u64(&mut sock, REP_OK);
            Ok(())
        }
        (w, d, t) => {
            let mut parts = Vec::new();
            if let Some(e) = w {
                parts.push(e);
            }
            if let Err(e) = d {
                parts.push(format!("device close: {e}"));
            }
            if let Err(e) = t {
                parts.push(format!("transport close: {e}"));
            }
            Err(parts.join("; "))
        }
    }
}

/// Spawns one isolated per-card worker subprocess pinned to PCI device `info` via
/// `$IG_ROOT/bin/igs with m<id>` (when present) and stock Direct-SCAL environment variables.
/// `tag_fallback` names its live records when the job gave no `GAUDI_LIVE_TAG`.
pub fn spawn_scoped_card_process(
    exe: &Path,
    worker_flag: &str,
    sock_path: &Path,
    info: &CardDeviceInfo,
    rank: usize,
    world_size: usize,
    tag_fallback: &str,
) -> Result<Child, String> {
    spawn_with_grant(
        exe,
        worker_flag,
        sock_path,
        info,
        rank,
        world_size,
        tag_fallback,
        None,
        [],
        direct_owner::WorkerProfile::Default,
    )
}

// TODO(proof #1217): `reports_staged` is probed only on `WorkerProfile::Default` when no
// routed profile is named; `Wide` and `InheritedSramB` short-circuit without loading vendor libraries.
fn apply_worker_profile(
    cmd: &mut Command,
    profile: direct_owner::WorkerProfile<'_>,
    routed_named: bool,
    reports_staged: impl FnOnce() -> bool,
    apply_stock: impl FnOnce(&mut Command) -> Result<(), String>,
) -> Result<(), String> {
    match profile {
        direct_owner::WorkerProfile::Wide(copy) => direct_owner::wide_environment(cmd, copy),
        direct_owner::WorkerProfile::WideNic(copy) => direct_owner::profile_environment(cmd, copy),
        direct_owner::WorkerProfile::InheritedSramB => {}
        direct_owner::WorkerProfile::Default if routed_named => {
            let _ = direct_owner::routed_environment(cmd, 1)?;
        }
        direct_owner::WorkerProfile::Default if !reports_staged() => {
            apply_stock(cmd)?;
        }
        direct_owner::WorkerProfile::Default => {}
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn spawn_with_grant(
    exe: &Path,
    worker_flag: &str,
    sock_path: &Path,
    info: &CardDeviceInfo,
    rank: usize,
    world_size: usize,
    tag_fallback: &str,
    grant: direct_owner::Grant<'_>,
    settings: impl IntoIterator<Item = (&'static str, &'static str)>,
    worker_profile: direct_owner::WorkerProfile<'_>,
) -> Result<Child, String> {
    let env = |k: &str| std::env::var_os(k);
    let mut cmd = scoped_card_command(
        &env,
        exe,
        worker_flag,
        sock_path,
        info,
        rank,
        world_size,
        tag_fallback,
        settings,
    );

    apply_worker_profile(
        &mut cmd,
        worker_profile,
        std::env::var_os("GAUDIUM_DIRECT_ROUTED_PROFILE").is_some(),
        || g2cf_exec::runtime::dag_report_preflight().is_ok(),
        direct_owner::stock_environment,
    )?;
    direct_owner::configure(&mut cmd, grant)?;

    cmd.spawn()
        .map_err(|e| format!("spawn card worker rank {rank} [{}]: {e}", info.pci))
}

/// The command of [`spawn_with_grant`] in the environment `get` reads, without the card's setup
/// files. Every multi-card tool's workers come from here, so all records carry the job's tag.
// TODO(proof #1217): the workers of one job have distinct tags that all start with the job's.
#[allow(clippy::too_many_arguments)]
fn scoped_card_command(
    get: &dyn Fn(&str) -> Option<OsString>,
    exe: &Path,
    worker_flag: &str,
    sock_path: &Path,
    info: &CardDeviceInfo,
    rank: usize,
    world_size: usize,
    tag_fallback: &str,
    settings: impl IntoIterator<Item = (&'static str, &'static str)>,
) -> Command {
    let igs = get("IG_ROOT")
        .zip(info.module_id)
        .map(|(root, module)| (Path::new(&root).join("bin").join("igs"), module))
        .filter(|(igs, _)| igs.is_file());
    let mut cmd = match igs {
        Some((igs, module)) => {
            let mut c = Command::new(igs);
            c.arg("with").arg(format!("m{module}")).arg("--").arg(exe);
            c
        }
        None => Command::new(exe),
    };
    let tag = job_tag_in(get, tag_fallback);
    cmd.arg(worker_flag)
        .arg(sock_path)
        .envs(settings)
        .env("GAUDI_CARD_PCI", info.pci.canonical())
        .env("GAUDI_CARD_ACCEL_INDEX", info.accel_index.to_string())
        .env("GAUDIUM_CARD_CONTROL", &info.control_node)
        .env("GAUDI_LIVE_TAG", format!("{tag}-s{rank}-{}", info.pci.file_tag()))
        .env("GAUDI_CARD_STAGE_RANK", rank.to_string())
        .env("GAUDI_CARD_WORLD_SIZE", world_size.to_string())
        .stdin(Stdio::null());
    cmd
}

fn spawn_card_process(
    exe: &Path,
    worker_flag: &str,
    sock_path: &Path,
    info: &CardDeviceInfo,
    rank: usize,
    world_size: usize,
) -> Result<Child, String> {
    spawn_scoped_card_process(
        exe,
        worker_flag,
        sock_path,
        info,
        rank,
        world_size,
        "multi-card",
    )
}

/// Coordinator entry point (`--multi-card-transport-bench [--cards PCI,...] [--iters N]`).
pub fn run_transport_bench(args: &[String]) -> Result<(), String> {
    run_transport_bench_with_flags(args, TRANSPORT_BENCH_FLAG, TRANSPORT_WORKER_FLAG)
}

/// Coordinator entry point with caller-supplied CLI bench and worker flags.
pub fn run_transport_bench_with_flags(
    args: &[String],
    bench_flag: &str,
    worker_flag: &str,
) -> Result<(), String> {
    let mut cards_arg: Option<String> = None;
    let mut iters: usize = 16;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--cards" => {
                i += 1;
                cards_arg = Some(args.get(i).ok_or("--cards requires a comma-separated PCI list")?.clone());
            }
            "--iters" => {
                i += 1;
                iters = args
                    .get(i)
                    .ok_or("--iters requires an integer")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --iters")?;
            }
            other => return Err(format!("unknown {bench_flag} argument '{other}'")),
        }
        i += 1;
    }

    let raw_pcis = match cards_arg {
        Some(s) => s,
        None => std::env::var("IG_PCI")
            .map_err(|_| "pass --cards PCI0,PCI1,... or run inside an ig multi-card job with IG_PCI set".to_string())?
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(","),
    };
    let requested: Vec<PciAddr> = parse_pci_list(&raw_pcis)?;
    if requested.len() < 2 {
        return Err(format!(
            "{bench_flag} requires at least 2 cards (got {})",
            requested.len()
        ));
    }
    let resolved = resolve_pci_cards(&requested)?;
    let n = resolved.len();
    println!(
        "=== Multi-Card Host-Memory Transport Benchmark ({n} cards, transport={:?}, iters={iters}) ===",
        TransportKind::HostMemory
    );
    for (rank, info) in resolved.iter().enumerate() {
        println!(
            "  stage {rank}: pci={} module={:?} accel={} control={}",
            info.pci,
            info.module_id,
            info.accel_index,
            info.control_node.display()
        );
    }

    // Create N-1 directed memfd rings (rank s -> s+1).
    let mut rings = Vec::with_capacity(n - 1);
    let mut ring_fds = Vec::with_capacity(n - 1);
    for hop in 0..(n - 1) {
        let (ring, fd) =
            ShmRingMapping::create_memfd(&format!("mc_hop_{hop}"), BENCH_RING_SLOTS, BENCH_SLOT_BYTES)?;
        rings.push(ring);
        ring_fds.push(fd);
    }

    let exe = crate::child_program::path()?;
    let sockets = crate::engine::multi_card::worker_sockets::WorkerSockets::new()?;

    let mut listeners = Vec::with_capacity(n);
    let mut children = Vec::with_capacity(n);
    for (rank, info) in resolved.iter().enumerate() {
        let (listener, spath) = sockets.bind(rank)?;
        let child = spawn_card_process(&exe, worker_flag, &spath, info, rank, n)?;
        let child = crate::engine::direct_left::started(child, std::os::fd::AsFd::as_fd(&listener));
        listeners.push(listener);
        children.push(child);
    }

    // Accept worker connections and pass their memfd descriptors over SCM_RIGHTS.
    let mut socks = Vec::with_capacity(n);
    let mut setup_err: Option<String> = None;
    for (rank, listener) in listeners.into_iter().enumerate() {
        match sockets.accept(&listener, rank) {
            Ok(mut sock) => {
                crate::engine::direct_left::connected(&mut children[rank], std::os::fd::AsFd::as_fd(&sock));
                let _ = sock.set_read_timeout(Some(Duration::from_secs(60)));
                let _ = sock.set_write_timeout(Some(Duration::from_secs(60)));
                let has_rx = rank > 0;
                let has_tx = rank + 1 < n;
                let res = (|| -> Result<(), String> {
                    write_u64(&mut sock, rank as u64)?;
                    write_u64(&mut sock, n as u64)?;
                    write_str(&mut sock, &resolved[rank].pci.canonical())?;
                    write_u64(&mut sock, u64::from(has_rx))?;
                    write_u64(&mut sock, u64::from(has_tx))?;
                    if has_rx {
                        fd_pass::send_fd(&sock, ring_fds[rank - 1].as_raw_fd())
                            .map_err(|e| format!("send rx memfd to rank {rank}: {e}"))?;
                    }
                    if has_tx {
                        fd_pass::send_fd(&sock, ring_fds[rank].as_raw_fd())
                            .map_err(|e| format!("send tx memfd to rank {rank}: {e}"))?;
                    }
                    Ok(())
                })();
                socks.push(sock);
                if let Err(e) = res {
                    setup_err = Some(e);
                    break;
                }
            }
            Err(e) => {
                setup_err = Some(format!("accept rank {rank}: {e}"));
                break;
            }
        }
    }

    drop(sockets);

    // Wait for all workers to open their cards and report Ready.
    if setup_err.is_none() {
        for (rank, sock) in socks.iter_mut().enumerate() {
            match read_u64(sock) {
                Ok(REP_OK) => {
                    let hbm_va = read_u64(sock)?;
                    println!("  READY stage {rank} [{}]: hbm_va={hbm_va:#018x}", resolved[rank].pci);
                }
                Ok(REP_ERR) => {
                    let msg = read_str(sock).unwrap_or_else(|_| "unknown worker error".into());
                    setup_err = Some(format!("stage {rank} open failed: {msg}"));
                    break;
                }
                other => {
                    setup_err = Some(format!("stage {rank} unexpected startup reply: {other:?}"));
                    break;
                }
            }
        }
    }

    let run_res: Result<(), String> = if let Some(err) = setup_err {
        Err(err)
    } else {
        println!(
            "{:>12} | {:>14} | {:>14} | {:>12} | {:>12} | {:>10}",
            "Bytes", "Chain med us", "Per-hop us", "D2H med us", "H2D med us", "Hop GB/s"
        );
        let mut seq = 1u64;
        let mut bench_err = Ok(());
        for &bytes in BENCH_SIZES {
            // 1 verified warmup pass checking every byte bit-for-bit across all N-1 hops.
            let run_once = |socks: &mut [UnixStream],
                            rings: &[Arc<ShmRingMapping>],
                            seq: u64,
                            bytes: u64,
                            seed: u64,
                            verify: bool|
             -> Result<(f64, Vec<f64>, Vec<f64>), String> {
                let t0 = Instant::now();
                for s in socks.iter_mut() {
                    write_u64(s, OP_RUN)?;
                    write_u64(s, seq)?;
                    write_u64(s, bytes)?;
                    write_u64(s, seed)?;
                    write_u64(s, u64::from(verify))?;
                }
                let mut d2h = Vec::new();
                let mut h2d = Vec::new();
                let mut first_err = None;
                let reps: Vec<Result<(f64, f64, f64, f64), String>> = std::thread::scope(|sc| {
                    let mut joins = Vec::with_capacity(socks.len());
                    for (r, s) in socks.iter_mut().enumerate() {
                        joins.push(sc.spawn(move || {
                            let res = match read_u64(s) {
                                Ok(REP_OK) => Ok((read_f64(s)?, read_f64(s)?, read_f64(s)?, read_f64(s)?)),
                                Ok(REP_ERR) => Err(format!("stage {r}: {}", read_str(s).unwrap_or_default())),
                                other => Err(format!("stage {r} unexpected reply: {other:?}")),
                            };
                            if res.is_err() {
                                for ring in rings {
                                    ring.abort();
                                }
                            }
                            res
                        }));
                    }
                    joins
                        .into_iter()
                        .map(|j| j.join().unwrap_or_else(|_| Err("bench thread panicked".into())))
                        .collect()
                });
                let chain_us = t0.elapsed().as_secs_f64() * 1e6;
                for (r, rep) in reps.into_iter().enumerate() {
                    match rep {
                        Ok((_rx_el, rx_dma, _tx_el, tx_dma)) => {
                            if r > 0 {
                                h2d.push(rx_dma);
                            }
                            if r + 1 < n {
                                d2h.push(tx_dma);
                            }
                        }
                        Err(e) => {
                            first_err.get_or_insert(e);
                        }
                    }
                }
                if let Some(e) = first_err {
                    return Err(e);
                }
                Ok((chain_us, d2h, h2d))
            };

            if let Err(e) = run_once(&mut socks, &rings, seq, bytes, bytes ^ 0x55aa_1234, true) {
                bench_err = Err(format!("size {bytes} verify pass failed: {e}"));
                break;
            }
            seq += 1;

            let mut chain_samples = Vec::with_capacity(iters);
            let mut d2h_samples = Vec::new();
            let mut h2d_samples = Vec::new();
            for it in 0..iters {
                match run_once(&mut socks, &rings, seq, bytes, bytes ^ (it as u64), false) {
                    Ok((c_us, d, h)) => {
                        chain_samples.push(c_us);
                        d2h_samples.extend(d);
                        h2d_samples.extend(h);
                    }
                    Err(e) => {
                        bench_err = Err(format!("size {bytes} iter {it} failed: {e}"));
                        break;
                    }
                }
                seq += 1;
            }
            if bench_err.is_err() {
                break;
            }
            chain_samples.sort_by(|a, b| a.total_cmp(b));
            d2h_samples.sort_by(|a, b| a.total_cmp(b));
            h2d_samples.sort_by(|a, b| a.total_cmp(b));
            let med_chain = chain_samples[chain_samples.len() / 2];
            let per_hop = med_chain / (n - 1) as f64;
            let med_d2h = d2h_samples[d2h_samples.len() / 2];
            let med_h2d = h2d_samples[h2d_samples.len() / 2];
            let hop_gbps = (bytes as f64 / 1e9) / (per_hop / 1e6);
            println!(
                "{:>12} | {:>14.2} | {:>14.2} | {:>12.2} | {:>12.2} | {:>10.2}",
                bytes, med_chain, per_hop, med_d2h, med_h2d, hop_gbps
            );
        }
        bench_err
    };

    // Always abort rings, send Close, and wait for EVERY card worker to drain & exit cleanly!
    for r in &rings {
        r.abort();
    }
    for s in &mut socks {
        let _ = write_u64(s, OP_CLOSE);
        let _ = read_u64(s);
        let _ = s.shutdown(std::net::Shutdown::Both);
    }
    let mut close_errs = Vec::new();
    for (rank, mut child) in children.into_iter().enumerate() {
        if let Err(e) = crate::engine::direct_left::wait(&mut child, Instant::now()) {
            close_errs.push(format!("stage {rank} [{}]: {e}", resolved[rank].pci));
        }
    }

    match (run_res, close_errs.is_empty()) {
        (Ok(()), true) => {
            println!("PASS multi-card host-memory transport bench ({n} cards, all verified exact)");
            Ok(())
        }
        (Err(e), true) => Err(e),
        (Ok(()), false) => Err(format!("worker teardown error(s): {}", close_errs.join("; "))),
        (Err(e), false) => Err(format!("{e} (teardown: {})", close_errs.join("; "))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn card(bus: u8, module_id: Option<u8>) -> CardDeviceInfo {
        CardDeviceInfo {
            pci: PciAddr::parse(&format!("{bus:02x}:00.0")).unwrap(),
            accel_index: 3,
            module_id,
            compute_node: "/dev/null".into(),
            control_node: "/dev/null".into(),
        }
    }

    /// The live tag that a stand-in worker of each card receives. It prints its environment and
    /// opens nothing. `sh` runs both stand-ins as its scripts so no freshly written executable
    /// inode is invoked directly.
    fn tags_received(dir: &Path, job: Option<&str>, ig_root: Option<&Path>, fallback: &str) -> Vec<String> {
        let worker = dir.join("worker");
        let get = |k: &str| match k {
            "GAUDI_LIVE_TAG" => job.map(OsString::from),
            "IG_ROOT" => ig_root.map(|p| p.as_os_str().to_owned()),
            _ => None,
        };
        [card(0xb3, Some(6)), card(0xb4, Some(7))]
            .iter()
            .enumerate()
            .map(|(rank, info)| {
                let mut cmd = scoped_card_command(
                    &get,
                    Path::new("/bin/sh"),
                    worker.to_str().unwrap(),
                    Path::new("/a.sock"),
                    info,
                    rank,
                    2,
                    fallback,
                    [],
                );
                let out = cmd.current_dir(dir).output().unwrap();
                assert!(out.status.success(), "{out:?}");
                let text = String::from_utf8(out.stdout).unwrap();
                let mut words = text.split_whitespace().map(str::to_owned);
                let tag = words.next().unwrap();
                assert_eq!(words.collect::<Vec<_>>(), ["/a.sock", &rank.to_string(), "2"]);
                tag
            })
            .collect()
    }

    #[test]
    fn workers_of_every_tool_carry_the_tag_of_the_job() {
        let dir = std::env::temp_dir().join(format!("gaudium-job-tag-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("bin")).unwrap();
        std::fs::write(
            dir.join("worker"),
            "echo $GAUDI_LIVE_TAG $* $GAUDI_CARD_STAGE_RANK $GAUDI_CARD_WORLD_SIZE\n",
        )
        .unwrap();
        std::os::unix::fs::symlink("/bin/sh", dir.join("bin/igs")).unwrap();
        std::fs::write(
            dir.join("with"),
            "[ $2 = -- ] || exit 9\ncase $1 in m6|m7) ;; *) exit 8;; esac\nshift 2\n             export GAUDI_LIVE_TAG=ig-${GAUDI_LIVE_TAG#ig-}\nexec \"$@\"\n",
        )
        .unwrap();
        let named = |base: &str| vec![format!("{base}-s0-0000_b3_00.0"), format!("{base}-s1-0000_b4_00.0")];
        for tool in ["nemochonk", "nemochonk-pipe", "nemochonk-ref", "nemochonk-load", "multi-card"] {
            for ig_root in [None, Some(dir.as_path())] {
                assert_eq!(tags_received(&dir, Some("ig-0123-77"), ig_root, tool), named("ig-0123-77"), "{tool}");
            }
            for no_tag in [None, Some("")] {
                assert_eq!(tags_received(&dir, no_tag, None, tool), named(tool), "{tool}");
                assert_eq!(tags_received(&dir, no_tag, Some(&dir), tool), named(&format!("ig-{tool}")), "{tool}");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn worker_profile_selection_wires_wide_copy_preserves_inherited_sram_b_and_keeps_lazy_stock_fallback() {
        use std::cell::Cell;
        use std::collections::BTreeMap;
        use std::ffi::OsStr;
        use std::path::PathBuf;

        let dir = std::env::temp_dir().join(format!("gaudium-worker-prof-{}", std::process::id()));
        let sram_b_dir = dir.join("sram-b");
        let wide_copy = dir.join("wide-copy");
        let stock_json = dir.join("stock-sram.json");
        std::fs::create_dir_all(sram_b_dir.join("images")).unwrap();
        std::fs::create_dir_all(wide_copy.join("images")).unwrap();
        std::fs::write(sram_b_dir.join("config.json"), "{}").unwrap();
        std::fs::write(wide_copy.join(direct_owner::WIDE_PATCH), "{}").unwrap();
        std::fs::write(&stock_json, "{}").unwrap();

        let base_cmd = || {
            let mut c = Command::new("/bin/true");
            c.env("HABANA_SCAL_BIN_PATH", sram_b_dir.join("images"))
                .env("SCAL_CFG_OVERRIDE_PATH", sram_b_dir.join("config.json"));
            c
        };
        let env_map = |c: &Command| -> BTreeMap<String, Option<PathBuf>> {
            c.get_envs()
                .map(|(k, v)| (k.to_string_lossy().into_owned(), v.map(PathBuf::from)))
                .collect()
        };
        let apply_stock = |c: &mut Command| -> Result<(), String> {
            c.env_remove("HABANA_SCAL_BIN_PATH")
                .env("SCAL_CFG_OVERRIDE_PATH", &stock_json);
            Ok(())
        };

        // 1. Wide copy selected for 4-card Flash: worker receives config-wide.json + copy/images,
        // `reports_staged` is NOT probed (lazy short-circuit), and wide_commands_of resolves 96 MiB.
        let probes = Cell::new(0usize);
        let mut wide_cmd = base_cmd();
        apply_worker_profile(
            &mut wide_cmd,
            direct_owner::WorkerProfile::Wide(&wide_copy),
            false,
            || {
                probes.set(probes.get() + 1);
                false
            },
            apply_stock,
        )
        .unwrap();
        assert_eq!(probes.get(), 0, "Wide profile must short-circuit before Reports preflight");
        let w_envs = env_map(&wide_cmd);
        assert_eq!(
            w_envs["SCAL_CFG_OVERRIDE_PATH"].as_deref(),
            Some(wide_copy.join(direct_owner::WIDE_PATCH).as_path())
        );
        assert_eq!(
            w_envs["HABANA_SCAL_BIN_PATH"].as_deref(),
            Some(wide_copy.join("images").as_path())
        );
        assert_eq!(
            direct_owner::wide_commands_of(
                w_envs["SCAL_CFG_OVERRIDE_PATH"].as_deref(),
                w_envs["HABANA_SCAL_BIN_PATH"].as_deref()
            ),
            direct_owner::CommandArea::WIDE
        );

        // A wide copy with an idle NIC uses its own deployment, never the
        // plain MME patch (which correctly rejects the extra image).
        let mut nic_cmd = base_cmd();
        apply_worker_profile(
            &mut nic_cmd,
            direct_owner::WorkerProfile::WideNic(&wide_copy),
            true,
            || panic!("a named NIC worker must not probe the plain Reports profile"),
            apply_stock,
        ).unwrap();
        let nic_envs = env_map(&nic_cmd);
        assert_eq!(nic_envs["SCAL_CFG_OVERRIDE_PATH"].as_deref(), Some(wide_copy.join("config.json").as_path()));
        assert_eq!(nic_envs["HABANA_SCAL_BIN_PATH"].as_deref(), Some(wide_copy.join("images").as_path()));

        // 2. Inherited SramB on eligible 4-card Flash control / opt-out / common fallback:
        // preserves parent SramB environment untouched without probing Reports preflight.
        let mut sram_b_cmd = base_cmd();
        apply_worker_profile(
            &mut sram_b_cmd,
            direct_owner::WorkerProfile::InheritedSramB,
            false,
            || {
                probes.set(probes.get() + 1);
                false
            },
            apply_stock,
        )
        .unwrap();
        assert_eq!(probes.get(), 0, "InheritedSramB must short-circuit before Reports preflight");
        let sb_envs = env_map(&sram_b_cmd);
        assert_eq!(
            sb_envs["SCAL_CFG_OVERRIDE_PATH"].as_deref(),
            Some(sram_b_dir.join("config.json").as_path())
        );
        assert_eq!(
            sb_envs["HABANA_SCAL_BIN_PATH"].as_deref(),
            Some(sram_b_dir.join("images").as_path())
        );
        assert_eq!(
            direct_owner::wide_commands_of(
                sb_envs["SCAL_CFG_OVERRIDE_PATH"].as_deref(),
                sb_envs["HABANA_SCAL_BIN_PATH"].as_deref()
            ),
            0
        );

        // 3. Named routed profile (e.g. Rapid / GAUDIUM_DIRECT_ROUTED_PROFILE): short-circuits
        // before probing Reports preflight.
        let mut routed_cmd = base_cmd();
        let _ = apply_worker_profile(
            &mut routed_cmd,
            direct_owner::WorkerProfile::Default,
            true,
            || {
                probes.set(probes.get() + 1);
                false
            },
            apply_stock,
        );
        assert_eq!(probes.get(), 0, "routed_named must short-circuit before Reports preflight");

        // 4. Shared Default fallback (all other families and non-eligible loads): probes
        // `reports_staged` once and applies stock override when Reports is not staged.
        let mut default_cmd = base_cmd();
        apply_worker_profile(
            &mut default_cmd,
            direct_owner::WorkerProfile::Default,
            false,
            || {
                probes.set(probes.get() + 1);
                false
            },
            apply_stock,
        )
        .unwrap();
        assert_eq!(probes.get(), 1);
        let d_envs: BTreeMap<_, _> = default_cmd.get_envs().collect();
        assert_eq!(d_envs[OsStr::new("HABANA_SCAL_BIN_PATH")], None);
        assert_eq!(
            d_envs[OsStr::new("SCAL_CFG_OVERRIDE_PATH")],
            Some(stock_json.as_os_str())
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! Starts the card workers, connects them and pumps commands and answers.

use super::super::telemetry::fold;
use super::super::transport::{CardRank, ShmRingMapping};
use super::wire_cmd::{read_reply, write_cmd};
use super::{WorkerCmd, WorkerOpenSpec, WorkerReply, CARD_WORKER_FLAG};
use crate::engine::direct_close::{keep_closed, Teardown};
use crate::engine::direct_left::{Peer, PeerStream};
use crate::live_report::LiveReporter;
use std::collections::{BTreeMap, VecDeque};
use std::os::unix::net::UnixStream;
use std::path::Path;
use gaudium_base::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Coordinator owning N workers (subprocesses on live cards, or threads in tests).
// ---------------------------------------------------------------------------

/// Handle to one live worker managed by [`CardCluster`].
pub enum WorkerHandle {
    /// OS child process monitored via `direct_left`.
    Process(crate::engine::direct_left::Launched),
    /// In-process thread handle used for deterministic host tests without a card.
    Thread(Option<std::thread::JoinHandle<Result<(), String>>>),
}

impl WorkerHandle {
    pub(crate) fn peer(&self) -> Option<Peer> {
        match self {
            Self::Process(worker) => Some(worker.peer()),
            Self::Thread(_) => None,
        }
    }

    pub(crate) fn check_peer(&self) -> std::io::Result<()> {
        match self {
            Self::Process(worker) => worker.peer().check(),
            Self::Thread(_) => Ok(()),
        }
    }

    pub(crate) fn reader<'a>(&self, sock: &'a UnixStream, limit: Option<Duration>) -> PeerStream<'a> {
        PeerStream::new(sock, self.peer(), limit)
    }

    pub(super) fn wait_clean(&mut self, sock: &UnixStream, teardown: &Teardown) -> Result<(), String> {
        let _ = sock.shutdown(std::net::Shutdown::Both);
        match self {
            Self::Process(worker) => {
                match crate::engine::direct_left::wait(worker, Instant::now()) {
                    Ok(()) => Ok(()),
                    Err(why) => {
                        let msg = format!("multi-card worker teardown unconfirmed ({why})");
                        keep_closed(teardown, msg.clone());
                        Err(msg)
                    }
                }
            }
            Self::Thread(handle) => {
                if let Some(h) = handle.take() {
                    match h.join() {
                        Ok(Ok(())) => Ok(()),
                        Ok(Err(e)) => Err(e),
                        Err(_) => Err("multi-card worker thread panicked".into()),
                    }
                } else {
                    Ok(())
                }
            }
        }
    }
}

/// Environment configuration applied when spawning a real card worker subprocess.
pub fn configure_worker_command(
    cmd: &mut Command,
    spec: &WorkerOpenSpec,
    base_live_tag: &str,
    cardlock_dir: Option<&Path>,
    card_owner: Option<&str>,
) {
    configure_worker_command_with_flag(cmd, CARD_WORKER_FLAG, spec, base_live_tag, cardlock_dir, card_owner);
}

/// Environment configuration with a caller-selected CLI worker flag.
pub fn configure_worker_command_with_flag(
    cmd: &mut Command,
    worker_flag: &str,
    spec: &WorkerOpenSpec,
    base_live_tag: &str,
    cardlock_dir: Option<&Path>,
    card_owner: Option<&str>,
) {
    cmd.arg(worker_flag)
        .env("GAUDI_CARD_PCI", spec.pci.canonical())
        .env("GAUDI_CARD_ACCEL_INDEX", spec.accel_index.to_string())
        .env("GAUDI_CARD_STAGE_RANK", spec.rank.to_string())
        .env("GAUDI_CARD_WORLD_SIZE", spec.world_size.to_string())
        .env("GAUDI_LIVE_TAG", spec.live_tag(&crate::live_report::job_tag(base_live_tag)))
        .stdin(Stdio::null());
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    cmd.envs(crate::engine::direct_load::packing::child_env());
    if let Some(dir) = cardlock_dir {
        cmd.env("GAUDI_CARDLOCK_DIR", dir);
    }
    if let Some(owner) = card_owner {
        cmd.env("GAUDI_CARD_OWNER", owner);
    }
}

/// Sends what comes out of `rx` to one card at once and hands every answer back with the item it
/// belongs to, until `rx` ends and everything is answered. A card has several commands at a time,
/// so a step can overtake a tile there.
///
/// What the card counted goes to `live`, as card `rank`. `answer` returns `false` to stop. The first failure goes to `fail` and ends both directions.
pub fn pump_card<I: Send>(
    sock: &UnixStream,
    (live, rank): (&LiveReporter, usize),
    rx: std::sync::mpsc::Receiver<I>,
    to_cmd: impl Fn(&I) -> WorkerCmd + Send,
    answer: impl Fn(WorkerReply, I) -> bool,
    fail: impl Fn(String),
) {
    pump_card_peer(sock, None, (live, rank), rx, to_cmd, answer, fail);
}

/// Same as [`pump_card`], additionally watching a subprocess worker [`Peer`] so reads fail
/// immediately if the worker stops behind a fault signal or exits without closing the socket.
pub(crate) fn pump_card_peer<I: Send>(
    sock: &UnixStream,
    peer: Option<Peer>,
    (live, rank): (&LiveReporter, usize),
    rx: std::sync::mpsc::Receiver<I>,
    to_cmd: impl Fn(&I) -> WorkerCmd + Send,
    answer: impl Fn(WorkerReply, I) -> bool,
    fail: impl Fn(String),
) {
    let (sent_tx, sent_rx) = std::sync::mpsc::channel::<(Option<u64>, I)>();
    let stop = AtomicBool::new(false);
    let write_err = std::sync::Mutex::new(None::<String>);
    let mut reported = false;
    let ran = crate::threads::scope(|scope| {
        let (stop, write_err) = (&stop, &write_err);
        scope.spawn(move || {
            // The mock's reply timeout starts before the write. A 1,024-row tile
            // sent one token per syscall fills the socket before the inbox runs.
            // write_cmd flushes each command, including the last one in a burst.
            #[cfg(test)]
            let mut out = std::io::BufWriter::new(sock);
            #[cfg(not(test))]
            let mut out = sock;
            while let Ok(item) = crate::threads::recv(&rx) {
                if stop.load(Ordering::Acquire) {
                    return;
                }
                let cmd = to_cmd(&item);
                // Before the write: the answer may be faster than this thread.
                if sent_tx.send((cmd.step_seq(), item)).is_err() {
                    return;
                }
                if let Err(e) = write_cmd(&mut out, &cmd) {
                    *write_err.lock().unwrap_or_else(|p| p.into_inner()) = Some(format!("send cmd: {e}"));
                    let _ = sock.shutdown(std::net::Shutdown::Read);
                    return;
                }
            }
        });
        let mut open: VecDeque<(Option<u64>, I)> = VecDeque::new();
        let mut input = PeerStream::new(sock, peer, None);
        let mut failed = |e: String| {
            reported = true;
            stop.store(true, Ordering::Release);
            let first = write_err.lock().unwrap_or_else(|p| p.into_inner()).take();
            fail(first.unwrap_or(e));
        };
        loop {
            if open.is_empty() {
                match crate::threads::recv(&sent_rx) {
                    Ok(sent) => open.push_back(sent),
                    Err(_) => return,
                }
            }
            let mut rep = match read_reply(&mut input) {
                Ok(WorkerReply::Error(msg)) => return failed(format!("worker error: {msg}")),
                Ok(rep) => rep,
                Err(e) => return failed(format!("read reply: {e}")),
            };
            open.extend(sent_rx.try_iter());
            let seq = rep.step_seq();
            let Some(at) = open.iter().position(|(s, _)| *s == seq) else {
                return failed(format!("answer to nothing that was sent: {rep:?}"));
            };
            let (_, item) = open.remove(at).expect("position is inside");
            fold(live, rank, &mut rep);
            if !answer(rep, item) {
                stop.store(true, Ordering::Release);
                return;
            }
        }
    });
    if let Err(e) = ran {
        if !reported {
            fail(e.to_string());
        }
    }
}

/// Builds a map of directed `tx` and `rx` shared-memory rings for a linear chain `0 -> 1 -> ... -> N-1`.
pub fn build_chain_rings(
    world_size: usize,
    ring_slots: usize,
    max_slot_bytes: usize,
) -> Result<(Vec<Arc<ShmRingMapping>>, Vec<(BTreeMap<CardRank, Arc<ShmRingMapping>>, BTreeMap<CardRank, Arc<ShmRingMapping>>)>), String> {
    if world_size == 0 {
        return Err("chain requires world_size >= 1".into());
    }
    let mut all_rings = Vec::with_capacity(world_size.saturating_sub(1));
    let mut per_rank: Vec<(BTreeMap<CardRank, Arc<ShmRingMapping>>, BTreeMap<CardRank, Arc<ShmRingMapping>>)> =
        (0..world_size).map(|_| (BTreeMap::new(), BTreeMap::new())).collect();

    for src in 0..world_size.saturating_sub(1) {
        let ring = ShmRingMapping::new_heap(ring_slots, max_slot_bytes)?;
        per_rank[src].0.insert(CardRank(src + 1), Arc::clone(&ring));
        per_rank[src + 1].1.insert(CardRank(src), Arc::clone(&ring));
        all_rings.push(ring);
    }
    Ok((all_rings, per_rank))
}

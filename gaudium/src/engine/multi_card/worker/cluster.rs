//! The coordinator of a model on several cards: it owns their workers and sends each its commands.

use super::super::describe::{LaneStepSlice, TileArgs};
use super::super::telemetry::cluster_reporter;
use super::super::transport::{HopTiming, ShmRingMapping};
use super::launch::WorkerHandle;
use super::wire_cmd::{read_reply, write_cmd};
use super::wire_io::write_open_spec;
use super::{Scores, WorkerCmd, WorkerOpenSpec, WorkerReply};
use crate::engine::direct_close::Teardown;
use crate::live_report::LiveReporter;
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// One member of a [`CardCluster`].
pub struct ClusterMember {
    pub spec: WorkerOpenSpec,
    pub sock: UnixStream,
    pub handle: WorkerHandle,
    pub hbm_used_bytes: u64,
    pub prewarm_compiled_entries: u64,
    pub live_tag: String,
}

impl ClusterMember {
    pub(crate) fn reader(&self, limit: Option<Duration>) -> crate::engine::direct_left::PeerStream<'_> {
        self.handle.reader(&self.sock, limit)
    }
}

/// Summary of one coordinated pipeline step across all `N` cards.
#[derive(Clone, Debug)]
pub struct ClusterStepResult {
    pub step_seq: u64,
    pub output_tokens: Vec<i32>,
    pub stage_compute_us: Vec<f64>,
    pub hop_timings: Vec<HopTiming>,
}

/// Summary of one coordinated wide prompt tile across all `N` cards.
#[derive(Clone, Debug)]
pub struct ClusterTileResult {
    pub step_seq: u64,
    pub output_token: Option<i32>,
    pub stage_compute_us: Vec<f64>,
    pub hop_timings: Vec<HopTiming>,
}

/// Coordinator owning `N >= 1` card workers and their inter-card shared-memory rings.
///
/// Guarantees that any error on ANY card immediately aborts all rings, drains and closes all
/// `N` workers cleanly, and leaves zero cards open.
pub struct CardCluster {
    pub members: Vec<ClusterMember>,
    /// Directed forward rings (`rank s -> s+1`) held by coordinator so `abort_all()` can wake
    /// any blocked worker instantly on peer failure.
    pub rings: Vec<Arc<ShmRingMapping>>,
    pub teardown: Teardown,
    pub(crate) closed: AtomicBool,
    pub(crate) failed: bool,
    /// The live numbers of the requests on all cards.
    pub(crate) live: Arc<LiveReporter>,
}

impl CardCluster {
    /// Starts a cluster from already-spawned `(spec, sock, handle)` triples, runs the `Open` ->
    /// `Ready` handshake across all `N` workers, and guarantees full clean teardown if ANY worker
    /// fails to start.
    // TODO(rusty-bends-overhaul): if startup fails on any rank k, every already-started rank drains
    // and exits cleanly before `start_with` returns Err.
    pub fn start_with(
        mut launched: Vec<(WorkerOpenSpec, UnixStream, WorkerHandle)>,
        rings: Vec<Arc<ShmRingMapping>>,
        teardown: Teardown,
        open_timeout: Duration,
    ) -> Result<Self, String> {
        if launched.is_empty() {
            return Err("CardCluster requires at least one worker".into());
        }
        let mut members = Vec::with_capacity(launched.len());
        let mut first_err: Option<String> = None;

        // Send Open to every worker first so all N cards load weights in parallel.
        for (spec, sock, _) in &mut launched {
            let _ = sock.set_read_timeout(Some(open_timeout));
            let _ = sock.set_write_timeout(Some(open_timeout));
            if let Err(e) = write_open_spec(sock, spec) {
                first_err = Some(format!("card {} [{}] send Open: {e}", spec.rank, spec.pci));
                break;
            }
        }

        // Collect Ready/Error from EVERY worker (do not break early, so every worker finishes
        // its startup handshake cleanly before `close_all()` drains and shuts down sockets).
        if first_err.is_none() {
            for (spec, sock, handle) in launched.drain(..) {
                let mut input = handle.reader(&sock, Some(open_timeout));
                match read_reply(&mut input) {
                    Ok(WorkerReply::Ready { rank, pci, hbm_used_bytes, prewarm_compiled_entries, live_tag }) => {
                        if rank != spec.rank || pci != spec.pci.canonical() {
                            first_err.get_or_insert_with(|| {
                                format!(
                                    "card worker identity mismatch: got rank {rank} pci {pci}, expected rank {} pci {}",
                                    spec.rank, spec.pci
                                )
                            });
                            members.push(ClusterMember { spec, sock, handle, hbm_used_bytes: 0, prewarm_compiled_entries: 0, live_tag });
                        } else {
                            members.push(ClusterMember { spec, sock, handle, hbm_used_bytes, prewarm_compiled_entries, live_tag });
                        }
                    }
                    Ok(WorkerReply::Error(msg)) => {
                        first_err.get_or_insert_with(|| {
                            format!("card {} [{}] failed to load: {msg}", spec.rank, spec.pci)
                        });
                        members.push(ClusterMember { spec, sock, handle, hbm_used_bytes: 0, prewarm_compiled_entries: 0, live_tag: String::new() });
                    }
                    Ok(other) => {
                        first_err.get_or_insert_with(|| {
                            format!("card {} [{}] unexpected startup reply: {other:?}", spec.rank, spec.pci)
                        });
                        members.push(ClusterMember { spec, sock, handle, hbm_used_bytes: 0, prewarm_compiled_entries: 0, live_tag: String::new() });
                    }
                    Err(e) => {
                        first_err.get_or_insert_with(|| {
                            format!("card {} [{}] startup read failed: {e}", spec.rank, spec.pci)
                        });
                        members.push(ClusterMember { spec, sock, handle, hbm_used_bytes: 0, prewarm_compiled_entries: 0, live_tag: String::new() });
                    }
                }
            }
        }

        // Any remaining uncollected launched workers move into `members` so teardown cleans ALL of them.
        for (spec, sock, handle) in launched {
            members.push(ClusterMember { spec, sock, handle, hbm_used_bytes: 0, prewarm_compiled_entries: 0, live_tag: String::new() });
        }

        let mut cluster = Self {
            live: cluster_reporter(members.len()),
            members,
            rings,
            teardown,
            closed: AtomicBool::new(false),
            failed: first_err.is_some(),
        };

        if let Some(err) = first_err {
            let close_res = cluster.close_all();
            return Err(match close_res {
                Ok(()) => err,
                Err(ce) => format!("{err} (cleanup: {ce})"),
            });
        }
        Ok(cluster)
    }

    pub fn world_size(&self) -> usize {
        self.members.len()
    }

    pub fn is_healthy(&self) -> bool {
        !self.failed && !self.closed.load(Ordering::Acquire)
    }

    /// Fails immediately if any subprocess worker has already announced a fault/panic or exited.
    // TODO(rusty-bends-overhaul): a worker that faulted or exited while idle never receives a new
    // command; the cluster transitions to failed/closed before returning an error.
    pub(crate) fn check_peers(&self) -> Result<(), String> {
        for m in &self.members {
            if let Err(e) = m.handle.check_peer() {
                return Err(format!("card {} [{}] {e}", m.spec.rank, m.spec.pci));
            }
        }
        Ok(())
    }

    /// Aborts every inter-card shared ring so no sibling worker can stay blocked in `send`/`recv`.
    pub fn abort_rings(&self) {
        for r in &self.rings {
            r.abort();
        }
    }

    /// Runs one decode/verify step across all `N` stages concurrently (each stage runs its blocks
    /// and forwards the residual stream span to `rank + 1`).
    ///
    /// On ANY worker failure, aborts all rings immediately and drains/closes ALL `N` workers cleanly!
    pub fn run_step(
        &mut self,
        step_seq: u64,
        input_tokens: &[i32],
        slices: &[LaneStepSlice],
        snapshot_for_rollback: bool,
    ) -> Result<ClusterStepResult, String> {
        Ok(self
            .run_step_with_logits(step_seq, input_tokens, slices, snapshot_for_rollback, false)?
            .0)
    }

    /// Runs one decode/verify step across all `N` stages concurrently, optionally returning full
    /// FP32 logits `[total_rows * vocab]` from rank `N - 1` when `want_logits` is true.
    pub fn run_step_with_logits(
        &mut self,
        step_seq: u64,
        input_tokens: &[i32],
        slices: &[LaneStepSlice],
        snapshot_for_rollback: bool,
        want_logits: bool,
    ) -> Result<(ClusterStepResult, Vec<f32>), String> {
        if !self.is_healthy() {
            return Err("multi-card CardCluster is closed or failed".into());
        }
        if let Err(err) = self.check_peers() {
            return self.fail_and_close(err);
        }
        let n = self.members.len();
        // Dispatch RunStep to ALL N workers so stage 0..N-1 execute in lockstep pipeline.
        for idx in 0..n {
            let cmd = WorkerCmd::RunStep {
                step_seq,
                input_tokens: if idx == 0 { input_tokens.to_vec() } else { Vec::new() },
                slices: slices.to_vec(),
                snapshot_for_rollback,
                scores: if want_logits && idx + 1 == n { Scores::Rows } else { Scores::None },
            };
            let send_res = write_cmd(&mut self.members[idx].sock, &cmd);
            if let Err(e) = send_res {
                let pci = self.members[idx].spec.pci.canonical();
                return self.fail_and_close(format!("card {idx} [{pci}] send RunStep: {e}"));
            }
        }

        // Collect replies from all N workers concurrently so a failure on rank k immediately aborts
        // rings and unblocks ranks waiting on k.
        let mut stage_compute_us = vec![0.0; n];
        let mut hop_timings = Vec::new();
        let mut output_tokens = Vec::new();
        let mut logits_out = Vec::new();
        let mut first_err: Option<String> = None;

        let rings = &self.rings;
        let replies = crate::threads::scope(|scope| {
            let mut joins = Vec::with_capacity(n);
            for m in &mut self.members {
                let rank = m.spec.rank;
                let pci = m.spec.pci.canonical();
                let peer = m.handle.peer();
                let sock = &m.sock;
                joins.push(scope.spawn(move || {
                    let mut input = crate::engine::direct_left::PeerStream::new(sock, peer, None);
                    let rep = read_reply(&mut input).map_err(|e| format!("card {rank} [{pci}] read StepDone: {e}"));
                    match &rep {
                        Ok(WorkerReply::StepDone { .. }) => {}
                        _ => {
                            for r in rings {
                                r.abort();
                            }
                        }
                    }
                    rep
                }));
            }
            joins
                .into_iter()
                .map(|j| crate::threads::wait(j).unwrap_or_else(|_| {
                    for ring in rings {
                        ring.abort();
                    }
                    Err("collector thread panicked".into())
                }))
                .collect::<Vec<_>>()
        });
        let replies = match replies {
            Ok(replies) => replies,
            Err(e) => return self.fail_and_close(e.to_string()),
        };

        for (idx, rep) in replies.into_iter().enumerate() {
            match rep {
                Ok(WorkerReply::StepDone {
                    step_seq: got_seq,
                    output_tokens: toks,
                    logits_f32,
                    compute_us,
                    rx_hop,
                    tx_hop,
                    ..
                }) => {
                    if got_seq != step_seq {
                        first_err.get_or_insert_with(|| {
                            format!("card {idx} step_seq mismatch: got {got_seq}, expected {step_seq}")
                        });
                    }
                    stage_compute_us[idx] = compute_us;
                    if let Some(h) = rx_hop {
                        hop_timings.push(h);
                    }
                    if let Some(h) = tx_hop {
                        hop_timings.push(h);
                    }
                    if idx + 1 == n {
                        output_tokens = toks;
                        logits_out = logits_f32;
                    }
                }
                Ok(WorkerReply::Error(msg)) => {
                    first_err.get_or_insert_with(|| format!("card {idx} step error: {msg}"));
                }
                Ok(other) => {
                    first_err.get_or_insert_with(|| format!("card {idx} unexpected reply: {other:?}"));
                }
                Err(e) => {
                    first_err.get_or_insert(e);
                }
            }
        }

        if let Some(err) = first_err {
            return self.fail_and_close(err);
        }

        Ok((
            ClusterStepResult { step_seq, output_tokens, stage_compute_us, hop_timings },
            logits_out,
        ))
    }

    /// Runs one wide prompt tile across all `N` stages.
    pub fn run_tile(
        &mut self,
        step_seq: u64,
        input_tokens: &[i32],
        tile: TileArgs,
    ) -> Result<ClusterTileResult, String> {
        if !self.is_healthy() {
            return Err("multi-card CardCluster is closed or failed".into());
        }
        if let Err(err) = self.check_peers() {
            return self.fail_and_close(err);
        }
        let n = self.members.len();
        for idx in 0..n {
            let cmd = WorkerCmd::RunTile {
                step_seq,
                input_tokens: if idx == 0 { input_tokens.to_vec() } else { Vec::new() },
                tile,
                want_logits: false,
            };
            let send_res = write_cmd(&mut self.members[idx].sock, &cmd);
            if let Err(e) = send_res {
                let pci = self.members[idx].spec.pci.canonical();
                return self.fail_and_close(format!("card {idx} [{pci}] send RunTile: {e}"));
            }
        }

        let mut stage_compute_us = vec![0.0; n];
        let mut hop_timings = Vec::new();
        let mut output_token = None;
        let mut first_err: Option<String> = None;

        let rings = &self.rings;
        let replies = crate::threads::scope(|scope| {
            let mut joins = Vec::with_capacity(n);
            for m in &mut self.members {
                let rank = m.spec.rank;
                let pci = m.spec.pci.canonical();
                let peer = m.handle.peer();
                let sock = &m.sock;
                joins.push(scope.spawn(move || {
                    let mut input = crate::engine::direct_left::PeerStream::new(sock, peer, None);
                    let rep = read_reply(&mut input).map_err(|e| format!("card {rank} [{pci}] read TileDone: {e}"));
                    match &rep {
                        Ok(WorkerReply::TileDone { .. }) => {}
                        _ => {
                            for r in rings {
                                r.abort();
                            }
                        }
                    }
                    rep
                }));
            }
            joins
                .into_iter()
                .map(|j| crate::threads::wait(j).unwrap_or_else(|_| {
                    for ring in rings {
                        ring.abort();
                    }
                    Err("collector thread panicked".into())
                }))
                .collect::<Vec<_>>()
        });
        let replies = match replies {
            Ok(replies) => replies,
            Err(e) => return self.fail_and_close(e.to_string()),
        };

        for (idx, rep) in replies.into_iter().enumerate() {
            match rep {
                Ok(WorkerReply::TileDone {
                    step_seq: got_seq,
                    output_token: tok,
                    compute_us,
                    rx_hop,
                    tx_hop,
                    ..
                }) => {
                    if got_seq != step_seq {
                        first_err.get_or_insert_with(|| {
                            format!("card {idx} tile step_seq mismatch: got {got_seq}, expected {step_seq}")
                        });
                    }
                    stage_compute_us[idx] = compute_us;
                    if let Some(h) = rx_hop {
                        hop_timings.push(h);
                    }
                    if let Some(h) = tx_hop {
                        hop_timings.push(h);
                    }
                    if idx + 1 == n {
                        output_token = tok;
                    }
                }
                Ok(WorkerReply::Error(msg)) => {
                    first_err.get_or_insert_with(|| format!("card {idx} tile error: {msg}"));
                }
                Ok(other) => {
                    first_err.get_or_insert_with(|| format!("card {idx} unexpected tile reply: {other:?}"));
                }
                Err(e) => {
                    first_err.get_or_insert(e);
                }
            }
        }

        if let Some(err) = first_err {
            return self.fail_and_close(err);
        }

        Ok(ClusterTileResult { step_seq, output_token, stage_compute_us, hop_timings })
    }

    /// Resets `lane` across ALL `N` cards.
    pub fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
        self.broadcast_simple(WorkerCmd::ResetLane { lane })
    }

    /// Rolls back `lane` to `accepted_pos` across ALL `N` cards.
    pub fn rollback_lane(&mut self, lane: usize, accepted_pos: u64) -> Result<(), String> {
        self.broadcast_simple(WorkerCmd::RollbackLane { lane, accepted_pos })
    }

    /// Toggles reusable prepared-program decode caching across ALL `N` cards.
    pub fn set_decode_cache(&mut self, enabled: bool) -> Result<(), String> {
        self.broadcast_simple(WorkerCmd::SetDecodeCache { enabled })
    }

    /// Stages precomputed BF16 soft-token embeddings (e.g. encoded vision tokens) on rank `0`.
    pub fn stage_soft_embeddings(
        &mut self,
        lane: usize,
        positions: &[u64],
        hidden_bf16: &[u16],
    ) -> Result<(), String> {
        if !self.is_healthy() {
            return Err("multi-card CardCluster is closed or failed".into());
        }
        if let Err(err) = self.check_peers() {
            return self.fail_and_close(err);
        }
        let cmd = WorkerCmd::StageSoftEmbeddings {
            lane,
            positions: positions.to_vec(),
            hidden_bf16: hidden_bf16.to_vec(),
        };
        if let Err(e) = write_cmd(&mut self.members[0].sock, &cmd) {
            return self.fail_and_close(format!("card 0 send StageSoftEmbeddings: {e}"));
        }
        let mut input = self.members[0].reader(None);
        match read_reply(&mut input) {
            Ok(WorkerReply::Ack) => Ok(()),
            Ok(WorkerReply::Error(msg)) => {
                self.fail_and_close(format!("card 0 StageSoftEmbeddings failed: {msg}"))
            }
            Ok(other) => {
                self.fail_and_close(format!("card 0 unexpected reply to StageSoftEmbeddings: {other:?}"))
            }
            Err(e) => self.fail_and_close(format!("card 0 read Ack: {e}")),
        }
    }

    /// Saves a lane's prompt-end recurrent/conv state at `pos` across ALL `N` cards (host RAM).
    pub fn save_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
        self.broadcast_simple(WorkerCmd::SaveLaneCheckpoint { lane, pos })
    }

    /// Restores a lane's recurrent/conv state saved at `pos` across ALL `N` cards and rewinds to `pos`.
    pub fn restore_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
        self.broadcast_simple(WorkerCmd::RestoreLaneCheckpoint { lane, pos })
    }

    /// Encodes one or more whole prepared images across the cluster's local vision towers:
    /// - Single card or single image: encodes whole on rank `0` (0 cross-card gather).
    /// - Multi-card with `>= 2` images: dispatches one whole image per card in parallel across
    ///   ranks `0..W` (zero inter-card exchanges inside the vision layers), then reassembles in
    ///   exact input order.
    pub fn encode_images(
        &mut self,
        images: &[crate::vision::PreparedImage],
    ) -> Result<(Vec<Vec<u16>>, f64), String> {
        if images.is_empty() {
            return Ok((Vec::new(), 0.0));
        }
        if !self.is_healthy() {
            return Err("multi-card CardCluster is closed or failed".into());
        }
        if let Err(err) = self.check_peers() {
            return self.fail_and_close(err);
        }
        let t0 = Instant::now();
        let w = self.members.len();
        if w == 1 || images.len() == 1 {
            let cmd = WorkerCmd::EncodeImages { images: images.to_vec() };
            if let Err(e) = write_cmd(&mut self.members[0].sock, &cmd) {
                return self.fail_and_close(format!("card 0 send EncodeImages: {e}"));
            }
            let mut input = self.members[0].reader(None);
            return match read_reply(&mut input) {
                Ok(WorkerReply::ImagesEncoded { embeddings_bf16, compute_us }) => {
                    Ok((embeddings_bf16, compute_us))
                }
                Ok(WorkerReply::Error(msg)) => {
                    self.fail_and_close(format!("card 0 EncodeImages failed: {msg}"))
                }
                Ok(other) => {
                    self.fail_and_close(format!("card 0 unexpected reply to EncodeImages: {other:?}"))
                }
                Err(e) => self.fail_and_close(format!("card 0 read ImagesEncoded: {e}")),
            };
        }
        let mut buckets: Vec<Vec<(usize, crate::vision::PreparedImage)>> =
            (0..w).map(|_| Vec::new()).collect();
        for (i, im) in images.iter().enumerate() {
            buckets[i % w].push((i, im.clone()));
        }
        for rank in 0..w {
            if buckets[rank].is_empty() {
                continue;
            }
            let cmd = WorkerCmd::EncodeImages {
                images: buckets[rank].iter().map(|(_, im)| im.clone()).collect(),
            };
            if let Err(e) = write_cmd(&mut self.members[rank].sock, &cmd) {
                return self.fail_and_close(format!("card {rank} send EncodeImages: {e}"));
            }
        }
        let mut out: Vec<Option<Vec<u16>>> = vec![None; images.len()];
        for rank in 0..w {
            if buckets[rank].is_empty() {
                continue;
            }
            let mut input = self.members[rank].reader(None);
            match read_reply(&mut input) {
                Ok(WorkerReply::ImagesEncoded { embeddings_bf16, .. }) => {
                    if embeddings_bf16.len() != buckets[rank].len() {
                        return self.fail_and_close(format!(
                            "card {rank} EncodeImages returned {} outputs for {} images",
                            embeddings_bf16.len(),
                            buckets[rank].len()
                        ));
                    }
                    for ((orig_idx, _), emb) in buckets[rank].iter().zip(embeddings_bf16) {
                        out[*orig_idx] = Some(emb);
                    }
                }
                Ok(WorkerReply::Error(msg)) => {
                    return self.fail_and_close(format!("card {rank} EncodeImages failed: {msg}"));
                }
                Ok(other) => {
                    return self.fail_and_close(format!(
                        "card {rank} unexpected reply to EncodeImages: {other:?}"
                    ));
                }
                Err(e) => {
                    return self.fail_and_close(format!("card {rank} read ImagesEncoded: {e}"));
                }
            }
        }
        let assembled = out
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| "missing encoded image output".to_string())?;
        Ok((assembled, t0.elapsed().as_secs_f64() * 1e6))
    }

    fn broadcast_simple(&mut self, cmd: WorkerCmd) -> Result<(), String> {
        if !self.is_healthy() {
            return Err("multi-card CardCluster is closed or failed".into());
        }
        if let Err(err) = self.check_peers() {
            return self.fail_and_close(err);
        }
        let n = self.members.len();
        for idx in 0..n {
            if let Err(e) = write_cmd(&mut self.members[idx].sock, &cmd) {
                return self.fail_and_close(format!("card {idx} send {cmd:?}: {e}"));
            }
        }
        for idx in 0..n {
            let mut input = self.members[idx].reader(None);
            match read_reply(&mut input) {
                Ok(WorkerReply::Ack) => {}
                Ok(WorkerReply::Error(msg)) => {
                    return self.fail_and_close(format!("card {idx} {cmd:?} failed: {msg}"));
                }
                Ok(other) => {
                    return self.fail_and_close(format!("card {idx} unexpected reply to {cmd:?}: {other:?}"));
                }
                Err(e) => {
                    return self.fail_and_close(format!("card {idx} read Ack: {e}"));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn fail_and_close<T>(&mut self, err: String) -> Result<T, String> {
        self.failed = true;
        let close_res = self.close_all();
        Err(match close_res {
            Ok(()) => err,
            Err(ce) => format!("{err} (teardown: {ce})"),
        })
    }

    /// Aborts all inter-card rings, instructs ALL `N` workers to drain and close concurrently,
    /// and waits for every worker to exit cleanly. Idempotent.
    // TODO(rusty-bends-overhaul): after close_all returns, every worker has exited or been handed
    // to direct_left teardown tracking; no card is left open silently.
    pub fn close_all(&mut self) -> Result<(), String> {
        if self.closed.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        // 1. Break any peer waits immediately.
        self.abort_rings();
        // 2. Ask every worker to drain and close in parallel.
        for m in &mut self.members {
            let _ = write_cmd(&mut m.sock, &WorkerCmd::Close);
        }
        // 3. Read Closed confirmation (best-effort; broken socket still waits for exit).
        for m in &mut self.members {
            let _ = m.sock.set_read_timeout(Some(Duration::from_secs(10)));
            let mut input = m.reader(Some(Duration::from_secs(10)));
            let _ = read_reply(&mut input);
        }
        // 4. Wait for EVERY worker handle to finish draining and exit cleanly.
        let mut errs = Vec::new();
        for m in &mut self.members {
            if let Err(e) = m.handle.wait_clean(&m.sock, &self.teardown) {
                errs.push(format!("card {} [{}]: {e}", m.spec.rank, m.spec.pci));
            }
        }
        if errs.is_empty() {
            Ok(())
        } else {
            Err(errs.join("; "))
        }
    }
}

impl Drop for CardCluster {
    fn drop(&mut self) {
        let _ = self.close_all();
    }
}

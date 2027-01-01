//! Opt-in clean-room Gaudi 2 scale-up RoCEv2 (`NicRawDb` / `NicWtd`) transport.
//!
//! Submodules:
//! - [`topology`]: exact Tier B HLS2 8-module 3-port wiring, Stage-5 firmware authentication
//!   (`AGENTS.md §6.3`), pre-open admission & fail-closed refusal (`AGENTS.md §3b`), and
//!   3-port striped `g2cf_proto::network::wqe` encoding.
//! - [`live`] (Linux x86_64): opt-in single-process live [`ScaleUpRdmaOps`] backend wired to
//!   `G2CFirm-SDK`'s `ExchangeSession` (`send_recv` / `send_recv_matrix` up to 16 MiB,
//!   `ExchangeWaiter::ComputeEdma(0)`, and `ExchangeRunReport` telemetry).
//! - `mock` (`#[cfg(test)]`): deterministic 4-card HLS2 direct-HBM WQE/CQE fabric simulator.

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod live;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod qual;
#[cfg(test)]
pub mod mock;
mod topology;

/// Pinned immutable `G2CFirm-SDK` revision linked by this live backend.
pub const LIVE_SDK_REV: &str = "61c11cdd161bb11da4f1c74d009bbfd5dde7e3cc";

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use live::{
    build_border_exchange_plan, build_pure_exchange_graphs, build_pure_exchange_nodes,
    build_send_recv_matrix_step, build_send_recv_step, checked_exchange_span,
    verify_joined_scal_override, BorderTransfer, ExchangeSessionExecutor, LiveExchangeDriver, LiveExchangeTelemetry, LiveRoceConfig,
    LiveScaleUpHub, LiveScaleUpRdmaOps, LiveSdkExchangeExecutor,
    DEFAULT_LIVE_STRIPE_CUTOFF_BYTES, MAX_LIVE_EXCHANGE_BYTES,
    MAX_LIVE_RESIDENT_SLOTS, PINNED_NIC_PROG_CAP, PINNED_NIC_PROG_MAGIC, PINNED_NIC_PROG_SHA256,
    PINNED_NIC_WTD_CAP, PINNED_NIC_WTD_MAGIC,
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use qual::{
    run_roce_border_qual, RoceBorderQualArgs, RoceQualCaseReport, RoceQualSummary,
    FLASH_BORDER_PAYLOADS, ROCE_BORDER_QUAL_FLAG,
};
pub use topology::{
    build_striped_wqes, hls2_scale_up_ports, live_scale_up_roce_refusal,
    validate_scale_up_roce_admission, wire_tag_of, RoceDispatchPolicy, RocePreOpenReport,
    ScaleUpFirmwareAuth, StripedPortWqe, HLS2_MAX_MODULES, HLS2_PORTS_PER_PAIR,
    HLS2_SCALE_OUT_PORTS, NIC_WTD_AUTH_MAGIC, NIC_WTD_CAP_LINEAR_RDMA, NIC_WTD_CAP_STRIPED_3PORT,
    NIC_WTD_MIN_ABI_VERSION, NIC_WTD_REQUIRED_CAPS,
};

use super::{
    AsyncTransferToken, BorderBank, BorderBankState, BorderBankTracker, CardRank, CardSpan,
    CardTransport, HopTiming, TransferKind, TransferTag, TransportKind,
};
use g2cf_proto::network::wqe::Cqe;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Hardware/driver abstraction for clean-room Gaudi 2 scale-up RoCEv2 (`NicRawDb` / `NicWtd`).
///
/// Implemented by a live `hbl_uverbs` / G2CFirm `nic-up-wtd` driver on qualified silicon and by
/// [`mock::MockScaleUpRdmaOps`] in deterministic host tests.
pub trait ScaleUpRdmaOps {
    /// Resolves the remote peer's target HBM receive span for `(dst_rank, bank, bytes)`.
    fn remote_rx_span(
        &self,
        dst_rank: CardRank,
        bank: BorderBank,
        kind: TransferKind,
        bytes: u64,
    ) -> Result<CardSpan, String>;

    /// Posts striped Gaudi 2 RDMA `Tx` WQEs using `way` (`NicRawDb` UMR `DB_FIFO` or `NicWtd`
    /// Stage-5 firmware) and returns immediately with a driver ticket.
    fn post_tx(
        &mut self,
        dst_rank: CardRank,
        way: TransportKind,
        tag: TransferTag,
        bank: BorderBank,
        wqes: &[StripedPortWqe],
        verify_integrity: bool,
    ) -> Result<u64, String>;

    /// Waits (bounded by `timeout`) for a posted TX ticket to complete and return its CQE(s).
    fn poll_or_wait_tx(
        &mut self,
        ticket: u64,
        blocking: bool,
        timeout: Duration,
    ) -> Result<Option<(Vec<Cqe>, f64)>, String>;

    /// Non-blocking check whether incoming RDMA data for `(src_rank, tag)` is ready/arrived.
    fn rx_ready(&self, src_rank: CardRank, tag: TransferTag) -> Result<bool, String>;

    /// Posts striped Gaudi 2 RDMA `Rx` WQEs into local `dst` (`bank`) and returns a driver ticket.
    fn post_rx(
        &mut self,
        src_rank: CardRank,
        way: TransportKind,
        tag: TransferTag,
        bank: BorderBank,
        dst: CardSpan,
        ports: ([u8; 3], [u8; 3]),
        verify_integrity: bool,
    ) -> Result<u64, String>;

    /// Waits (bounded by `timeout`) for a posted RX ticket to land in local HBM and verify CQE(s).
    fn poll_or_wait_rx(
        &mut self,
        ticket: u64,
        blocking: bool,
        timeout: Duration,
    ) -> Result<Option<(Vec<Cqe>, f64)>, String>;

    /// Aborts all links immediately on sibling fault or shutdown.
    fn abort(&self);

    /// Drains all QPs/CQs and releases RDMA/firmware handles cleanly (`AGENTS.md §6.6`).
    fn close(&mut self) -> Result<(), String>;
}

/// Telemetry counters recording exact `NicRawDb` vs `NicWtd` dispatch mix.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoceWayStats {
    pub rawdb_sends: u64,
    pub wtd_sends: u64,
    pub rawdb_recvs: u64,
    pub wtd_recvs: u64,
    pub rawdb_bytes: u64,
    pub wtd_bytes: u64,
}

struct PendingRoceOp {
    ticket: u64,
    token: AsyncTransferToken,
    started_at: Instant,
    completed: Option<HopTiming>,
}

/// Clean-room Gaudi 2 scale-up RoCEv2 transport implementing [`CardTransport`] with both
/// synchronous and async double-buffered (`border_buffers = 2`) `send`/`recv`, per-payload
/// [`super::select_exchange_way`] dispatch (`NicRawDb` <= 4 MiB / `NicWtd` > 4 MiB), HLS2 3-port
/// WQE striping, and strict [`BorderBankTracker`] ring conservation.
pub struct ScaleUpRoceTransport<Ops: ScaleUpRdmaOps> {
    rank: CardRank,
    world_size: usize,
    requested_kind: TransportKind,
    allow_network_firmware: bool,
    policy: RoceDispatchPolicy,
    verify_integrity: bool,
    timeout: Duration,
    tx_ports: Option<([u8; 3], [u8; 3])>,
    rx_ports: Option<([u8; 3], [u8; 3])>,
    ops: Ops,
    next_token_id: u64,
    wqe_idx: u8,
    pending_tx: BTreeMap<u64, PendingRoceOp>,
    pending_rx: BTreeMap<u64, PendingRoceOp>,
    /// Independent double-buffered bank trackers for tile borders and writing-step borders.
    tile_banks: BorderBankTracker,
    step_banks: BorderBankTracker,
    stats: RoceWayStats,
    aborted: AtomicBool,
}

impl<Ops: ScaleUpRdmaOps> ScaleUpRoceTransport<Ops> {
    /// Constructs a validated scale-up RoCEv2 endpoint from a passed [`RocePreOpenReport`].
    pub fn new(
        rank: CardRank,
        report: &RocePreOpenReport,
        allow_network_firmware: bool,
        verify_integrity: bool,
        timeout: Duration,
        ops: Ops,
    ) -> Result<Self, String> {
        if rank.0 >= report.world_size {
            return Err(format!(
                "ScaleUpRoceTransport rank {} >= world_size {}",
                rank.0, report.world_size
            ));
        }
        if !allow_network_firmware {
            return Err("ScaleUpRoceTransport requires allow_network_firmware=true".into());
        }
        let tx_ports = if rank.0 + 1 < report.world_size {
            Some(report.hop_ports[rank.0])
        } else {
            None
        };
        let rx_ports = rank.0.checked_sub(1).map(|prev| {
            let (peer_tx, my_rx) = report.hop_ports[prev];
            (my_rx, peer_tx)
        });
        Ok(Self {
            rank,
            world_size: report.world_size,
            requested_kind: report.requested_kind,
            allow_network_firmware,
            policy: report.policy,
            verify_integrity,
            timeout,
            tx_ports,
            rx_ports,
            ops,
            next_token_id: 1,
            wqe_idx: 0,
            pending_tx: BTreeMap::new(),
            pending_rx: BTreeMap::new(),
            tile_banks: BorderBankTracker::new(),
            step_banks: BorderBankTracker::new(),
            stats: RoceWayStats::default(),
            aborted: AtomicBool::new(false),
        })
    }

    pub fn stats(&self) -> RoceWayStats {
        self.stats
    }

    pub fn ops(&self) -> &Ops {
        &self.ops
    }

    pub fn ops_mut(&mut self) -> &mut Ops {
        &mut self.ops
    }

    pub fn tile_banks(&self) -> &BorderBankTracker {
        &self.tile_banks
    }

    pub fn step_banks(&self) -> &BorderBankTracker {
        &self.step_banks
    }

    fn bank_tracker_mut(&mut self, kind: TransferKind) -> &mut BorderBankTracker {
        if kind == TransferKind::ForwardResidual {
            &mut self.step_banks
        } else {
            &mut self.tile_banks
        }
    }

    fn alloc_token_id(&mut self) -> u64 {
        let id = self.next_token_id;
        self.next_token_id = self.next_token_id.wrapping_add(1).max(1);
        id
    }
}

impl<Ops: ScaleUpRdmaOps> CardTransport for ScaleUpRoceTransport<Ops> {
    fn kind(&self) -> TransportKind {
        self.requested_kind
    }

    fn rank(&self) -> CardRank {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn supports_async_borders(&self) -> bool {
        true
    }

    fn select_send_way(&self, payload_bytes: u64) -> Result<TransportKind, String> {
        self.policy
            .resolve_send(payload_bytes, self.world_size, self.allow_network_firmware)
    }

    fn inflight_count(&self) -> usize {
        self.pending_tx.len() + self.pending_rx.len()
    }

    fn begin_send(
        &mut self,
        dst_rank: CardRank,
        src: CardSpan,
        tag: TransferTag,
        bank: BorderBank,
    ) -> Result<AsyncTransferToken, String> {
        if self.aborted.load(Ordering::Acquire) {
            return Err(format!("rank {} RoCEv2 send aborted", self.rank.0));
        }
        if dst_rank.0 != self.rank.0 + 1 {
            return Err(format!(
                "rank {} RoCEv2 pipeline send target {} != {}",
                self.rank.0,
                dst_rank.0,
                self.rank.0 + 1
            ));
        }
        let ports = self
            .tx_ports
            .ok_or_else(|| format!("rank {} has no outgoing HLS2 scale-up ports", self.rank.0))?;
        let way = self.select_send_way(src.bytes)?;
        let remote = self.ops.remote_rx_span(dst_rank, bank, tag.kind, src.bytes)?;
        let wqe_idx = self.wqe_idx;
        self.wqe_idx = self.wqe_idx.wrapping_add(1);
        let wqes = build_striped_wqes(ports, src, remote, wqe_idx, wire_tag_of(tag))?;

        {
            let tr = self.bank_tracker_mut(tag.kind);
            if tr.tx_state(bank) == BorderBankState::Free {
                tr.begin_compute_tx(bank, tag.step_seq)?;
                tr.finish_compute_tx(bank, tag.step_seq)?;
            }
            tr.begin_send(bank, tag.step_seq)?;
        }

        let started_at = Instant::now();
        let ticket = match self
            .ops
            .post_tx(dst_rank, way, tag, bank, &wqes, self.verify_integrity)
        {
            Ok(t) => t,
            Err(e) => {
                self.bank_tracker_mut(tag.kind).cancel_tx(bank);
                return Err(e);
            }
        };
        let id = self.alloc_token_id();
        let token = AsyncTransferToken {
            id,
            peer: dst_rank,
            tag,
            bank,
            bytes: src.bytes,
            is_send: true,
            way,
        };
        self.pending_tx.insert(
            id,
            PendingRoceOp {
                ticket,
                token,
                started_at,
                completed: None,
            },
        );
        match way {
            TransportKind::NicRawDb => {
                self.stats.rawdb_sends += 1;
                self.stats.rawdb_bytes += src.bytes;
            }
            TransportKind::NicWtd => {
                self.stats.wtd_sends += 1;
                self.stats.wtd_bytes += src.bytes;
            }
            _ => {}
        }
        Ok(token)
    }

    fn finish_send(&mut self, token: AsyncTransferToken) -> Result<HopTiming, String> {
        if !token.is_send {
            return Err("finish_send called with RX token".into());
        }
        let op = self
            .pending_tx
            .remove(&token.id)
            .ok_or_else(|| format!("unknown RoCEv2 TX token {}", token.id))?;
        let timing = match op.completed {
            Some(t) => t,
            None => {
                let res = self.ops.poll_or_wait_tx(op.ticket, true, self.timeout);
                let (cqes, dma_us) = match res {
                    Ok(Some(v)) => v,
                    Ok(None) => {
                        self.bank_tracker_mut(token.tag.kind).cancel_tx(token.bank);
                        return Err("blocking TX poll returned None".into());
                    }
                    Err(e) => {
                        self.bank_tracker_mut(token.tag.kind).cancel_tx(token.bank);
                        return Err(e);
                    }
                };
                let want_tag = wire_tag_of(token.tag);
                if cqes.is_empty() || cqes.iter().any(|c| !c.requester || c.tag != want_tag) {
                    self.bank_tracker_mut(token.tag.kind).cancel_tx(token.bank);
                    return Err(format!(
                        "rank {} TX CQE tag mismatch for seq {}: {cqes:?}",
                        self.rank.0, token.tag.step_seq
                    ));
                }
                HopTiming {
                    bytes: token.bytes,
                    elapsed_us: op.started_at.elapsed().as_secs_f64() * 1e6,
                    dma_us,
                }
            }
        };
        self.bank_tracker_mut(token.tag.kind)
            .finish_send(token.bank, token.tag.step_seq)?;
        Ok(timing)
    }

    fn begin_recv(
        &mut self,
        src_rank: CardRank,
        dst: CardSpan,
        tag: TransferTag,
        bank: BorderBank,
    ) -> Result<AsyncTransferToken, String> {
        if self.aborted.load(Ordering::Acquire) {
            return Err(format!("rank {} RoCEv2 recv aborted", self.rank.0));
        }
        if self.rank.0 == 0 || src_rank.0 + 1 != self.rank.0 {
            return Err(format!(
                "rank {} RoCEv2 pipeline recv source {} invalid",
                self.rank.0, src_rank.0
            ));
        }
        let ports = self
            .rx_ports
            .ok_or_else(|| format!("rank {} has no incoming HLS2 scale-up ports", self.rank.0))?;
        let _ = CardSpan::checked_hbm(dst.device_addr, dst.buffer_id, dst.offset, dst.bytes)?;
        let way = self.select_send_way(dst.bytes)?;
        self.bank_tracker_mut(tag.kind)
            .begin_recv(bank, tag.step_seq)?;

        let started_at = Instant::now();
        let ticket = match self
            .ops
            .post_rx(src_rank, way, tag, bank, dst, ports, self.verify_integrity)
        {
            Ok(t) => t,
            Err(e) => {
                self.bank_tracker_mut(tag.kind).cancel_rx(bank);
                return Err(e);
            }
        };
        let id = self.alloc_token_id();
        let token = AsyncTransferToken {
            id,
            peer: src_rank,
            tag,
            bank,
            bytes: dst.bytes,
            is_send: false,
            way,
        };
        self.pending_rx.insert(
            id,
            PendingRoceOp {
                ticket,
                token,
                started_at,
                completed: None,
            },
        );
        match way {
            TransportKind::NicRawDb => self.stats.rawdb_recvs += 1,
            TransportKind::NicWtd => self.stats.wtd_recvs += 1,
            _ => {}
        }
        Ok(token)
    }

    fn finish_recv(&mut self, token: AsyncTransferToken) -> Result<HopTiming, String> {
        if token.is_send {
            return Err("finish_recv called with TX token".into());
        }
        let op = self
            .pending_rx
            .remove(&token.id)
            .ok_or_else(|| format!("unknown RoCEv2 RX token {}", token.id))?;
        let timing = match op.completed {
            Some(t) => t,
            None => {
                let res = self.ops.poll_or_wait_rx(op.ticket, true, self.timeout);
                let (cqes, dma_us) = match res {
                    Ok(Some(v)) => v,
                    Ok(None) => {
                        self.bank_tracker_mut(token.tag.kind).cancel_rx(token.bank);
                        return Err("blocking RX poll returned None".into());
                    }
                    Err(e) => {
                        self.bank_tracker_mut(token.tag.kind).cancel_rx(token.bank);
                        return Err(e);
                    }
                };
                let want_tag = wire_tag_of(token.tag);
                let got_bytes: u64 = cqes.iter().map(|c| u64::from(c.bytes)).sum();
                if cqes.is_empty()
                    || cqes.iter().any(|c| c.requester || c.tag != want_tag)
                    || got_bytes != token.bytes
                {
                    self.bank_tracker_mut(token.tag.kind).cancel_rx(token.bank);
                    return Err(format!(
                        "rank {} RX CQE validation failed for seq {}: got_bytes={got_bytes} want={} cqes={cqes:?}",
                        self.rank.0, token.tag.step_seq, token.bytes
                    ));
                }
                HopTiming {
                    bytes: token.bytes,
                    elapsed_us: op.started_at.elapsed().as_secs_f64() * 1e6,
                    dma_us,
                }
            }
        };
        let tr = self.bank_tracker_mut(token.tag.kind);
        tr.finish_recv(token.bank, token.tag.step_seq)?;
        tr.begin_compute_rx(token.bank, token.tag.step_seq)?;
        tr.finish_compute_rx(token.bank, token.tag.step_seq)?;
        Ok(timing)
    }

    fn poll_transfer(&mut self, token: AsyncTransferToken) -> Result<bool, String> {
        if token.is_send {
            let Some(op) = self.pending_tx.get_mut(&token.id) else {
                return Err(format!("unknown RoCEv2 TX token {}", token.id));
            };
            if op.completed.is_some() {
                return Ok(true);
            }
            if let Some((cqes, dma_us)) = self.ops.poll_or_wait_tx(op.ticket, false, self.timeout)? {
                let want_tag = wire_tag_of(token.tag);
                if cqes.is_empty() || cqes.iter().any(|c| !c.requester || c.tag != want_tag) {
                    return Err(format!(
                        "rank {} polled TX CQE mismatch for seq {}",
                        self.rank.0, token.tag.step_seq
                    ));
                }
                op.completed = Some(HopTiming {
                    bytes: token.bytes,
                    elapsed_us: op.started_at.elapsed().as_secs_f64() * 1e6,
                    dma_us,
                });
                return Ok(true);
            }
            Ok(false)
        } else {
            let Some(op) = self.pending_rx.get_mut(&token.id) else {
                return Err(format!("unknown RoCEv2 RX token {}", token.id));
            };
            if op.completed.is_some() {
                return Ok(true);
            }
            if let Some((cqes, dma_us)) = self.ops.poll_or_wait_rx(op.ticket, false, self.timeout)? {
                let want_tag = wire_tag_of(token.tag);
                let got_bytes: u64 = cqes.iter().map(|c| u64::from(c.bytes)).sum();
                if cqes.is_empty()
                    || cqes.iter().any(|c| c.requester || c.tag != want_tag)
                    || got_bytes != token.bytes
                {
                    return Err(format!(
                        "rank {} polled RX CQE mismatch for seq {}",
                        self.rank.0, token.tag.step_seq
                    ));
                }
                op.completed = Some(HopTiming {
                    bytes: token.bytes,
                    elapsed_us: op.started_at.elapsed().as_secs_f64() * 1e6,
                    dma_us,
                });
                return Ok(true);
            }
            Ok(false)
        }
    }

    fn send(
        &mut self,
        dst_rank: CardRank,
        src: CardSpan,
        tag: TransferTag,
    ) -> Result<HopTiming, String> {
        let tok = self.begin_send(dst_rank, src, tag, BorderBank::ZERO)?;
        self.finish_send(tok)
    }

    fn recv(
        &mut self,
        src_rank: CardRank,
        dst: CardSpan,
        tag: TransferTag,
    ) -> Result<HopTiming, String> {
        let tok = self.begin_recv(src_rank, dst, tag, BorderBank::ZERO)?;
        self.finish_recv(tok)
    }

    fn ready(&self, src_rank: CardRank, tag: TransferTag) -> Result<bool, String> {
        if self.aborted.load(Ordering::Acquire) {
            return Err(format!("rank {} RoCEv2 transport aborted", self.rank.0));
        }
        self.ops.rx_ready(src_rank, tag)
    }

    fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
        self.ops.abort();
    }

    fn close(&mut self) -> Result<(), String> {
        let tx_tokens: Vec<_> = self.pending_tx.values().map(|p| p.token).collect();
        for tok in tx_tokens {
            let _ = self.finish_send(tok);
        }
        let rx_tokens: Vec<_> = self.pending_rx.values().map(|p| p.token).collect();
        for tok in rx_tokens {
            let _ = self.finish_recv(tok);
        }
        self.tile_banks.reset_after_drain();
        self.step_banks.reset_after_drain();
        self.aborted.store(true, Ordering::Release);
        self.ops.close()
    }
}

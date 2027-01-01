//! Live opt-in Gaudi 2 scale-up RoCEv2 (`ExchangeSession`) backend on `G2CFirm-SDK`.
//!
//! Wires Gaudium's [`ScaleUpRdmaOps`] / [`ScaleUpRoceTransport`] directly onto
//! `g2cf_exec::runtime::collective::ExchangeSession` (`PRs #181-#184`: `send_recv` /
//! `send_recv_matrix`, `MAX_EXCHANGE_BYTES = 16 MiB`, `ExchangeWaiter::ComputeEdma(0)` on
//! disjoint SM2 monitor row 642, `ExchangeRunReport`, `set_device_span_timestamps`, and
//! steady-state `-67%` BAR0 audit trim) while preserving every fail-closed pre-open and
//! teardown invariant (`AGENTS.md §3b`, `§6.3`, `§6.6`).
//!
//! # Single-process vs multi-process ownership boundary (`G2CFirm-SDK`)
//!
//! `g2cf_exec::runtime::collective::ExchangeSession` requires **one OS process and one owner
//! thread** holding all participating `N` (`2..=8`) `DagSession` handles simultaneously
//! (in-process `UverbsContext` + QPN exchange + lockstep BAR0 NIC DCCM/SM2 polling).
//! [`LiveScaleUpHub`] obeys this strictly by pinning the `ExchangeSession` to a dedicated
//! owner thread (zero `unsafe Send`/`Sync` workarounds) while handing thread-safe
//! [`LiveScaleUpRdmaOps`] endpoints (`impl ScaleUpRdmaOps`) to each rank `0..N` and exposing
//! cluster-wide [`LiveScaleUpHub::execute_border_matrix`] (`ExchangeStepSpec::send_recv_matrix`)
//! for simultaneous multi-hop pipeline borders (`0->1, 1->2, 2->3` in one launch).
//!
//! Multi-process `--nemochonk-card-worker` clusters (4 separate OS processes each owning 1 card)
//! continue to fail closed pre-open via [`super::live_scale_up_roce_refusal`] and never silently
//! downgrade to [`TransportKind::HostMemory`].

use super::super::{payload_checksum, BorderBank, CardRank, CardSpan, TransferKind, TransferTag, TransportKind};
use super::{
    hls2_scale_up_ports, validate_scale_up_roce_admission, RoceDispatchPolicy, RocePreOpenReport,
    ScaleUpFirmwareAuth, ScaleUpRdmaOps, StripedPortWqe, HLS2_MAX_MODULES,
};
use g2cf_exec::{
    arena::Span,
    packets::dag::{
        DirectedTransfer, ExchangePlan, ExchangeStepSpec, ExchangeWaiter, Node, Operation,
        DEFAULT_STRIPE_CUTOFF_BYTES, MAX_EXCHANGE_BYTES, MAX_RESIDENT_PROGRAMS,
    },
    runtime::{
        collective::{
            nic_card::NIC_PROG_SHA256,
            ownership::{
                validate_session_ownership, SessionPolicy, COMPUTE_NET_CONFIG, MME_SRAM_NET_CONFIG,
            },
            ExchangeGraph, ExchangeMemory, ExchangeRunReport, ExchangeScale, ExchangeSession,
        },
        dag::DagSession,
    },
};
use g2cf_proto::network::{
    prog::{CAP_WTD_PROG, PROG_MAGIC},
    topology::hls2_peer_links,
    wqe::{Cqe, Rx as RxWqe, Tx as TxWqe},
    wtd::{safe_hbm_pool, CAP_WTD, WTD_MAGIC},
};
use std::collections::BTreeMap;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc, Condvar, Mutex,
};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub use super::LIVE_SDK_REV;

/// Maximum per-peer payload bytes admitted by Gaudium's qualified scale-up RoCEv2 transport
/// contract in a single `ExchangeStepSpec` (`16 MiB`).
///
/// Covers Flash-422B decode borders (`10-40 KiB`) and single-stream `T=1,024` prefill
/// (`10.0 MiB`) while preserving Gaudium's `16 MiB` border-bank layout even when `G2CFirm-SDK`
/// exposes a wider `MAX_EXCHANGE_BYTES` ceiling (`64 MiB`).
pub const MAX_LIVE_EXCHANGE_BYTES: u64 = 16 << 20;
const _: () = assert!(MAX_LIVE_EXCHANGE_BYTES <= MAX_EXCHANGE_BYTES as u64);
/// Resident program directory capacity per port in `nic-up-prog` (`24` slots).
pub const MAX_LIVE_RESIDENT_SLOTS: usize = MAX_RESIDENT_PROGRAMS;
/// Default cutoff above which `ExchangePlan` stripes across all 3 HLS2 ports (`8,192 B`).
pub const DEFAULT_LIVE_STRIPE_CUTOFF_BYTES: u32 = DEFAULT_STRIPE_CUTOFF_BYTES;
/// Pinned SHA-256 digest of the Stage-5 `eng_g2cf_nic_scale_up.bin` (`nic-up-prog`) image.
pub const PINNED_NIC_PROG_SHA256: &str = NIC_PROG_SHA256;
/// Expected Stage-5 `nic-up-prog` capability bit (`CAP_WTD_PROG = 0x100`).
pub const PINNED_NIC_PROG_CAP: u32 = CAP_WTD_PROG;
/// Expected Stage-5 `nic-up-prog` magic (`"WPR1"`).
pub const PINNED_NIC_PROG_MAGIC: u32 = PROG_MAGIC;
/// Expected Stage-5 base WTD magic (`"WTD1"`) and capability bit (`CAP_WTD = 0x40`).
pub const PINNED_NIC_WTD_MAGIC: u32 = WTD_MAGIC;
pub const PINNED_NIC_WTD_CAP: u32 = CAP_WTD;

/// Default 50 MHz PSOC tick period in microseconds (`20 ns/tick`).
const PSOC_US_PER_TICK: f64 = 0.02;

/// Configuration for a live single-process Gaudi 2 scale-up RoCEv2 [`ExchangeSession`] cluster.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveRoceConfig {
    /// Explicit opt-in (`--nemochonk-net-fw`). Off by default; must be `true` to open.
    pub allow_network_firmware: bool,
    /// Requested opt-in scale-up transport kind (`NicRawDb` or `NicWtd`).
    pub requested_kind: TransportKind,
    /// Ordered HLS2 hardware `module_id`s (`2..=8` distinct IDs in `0..8`).
    pub module_ids: Vec<u8>,
    /// Per-card 32-bit-leased NIC HBM arena bytes (4 KiB-aligned, `>= 2 MiB`, excluding 1 MiB prefix).
    pub exchange_hbm_bytes: u32,
    /// Waiter queue for `ExternalWait` nodes. Defaults to [`ExchangeWaiter::ComputeEdma(0)`]
    /// (SM2 monitor row 642, disjoint from MME CP0 monitor row 640).
    pub waiter: ExchangeWaiter,
    /// Payload threshold (bytes) above which transfers stripe across all 3 HLS2 scale-up ports.
    pub stripe_cutoff_bytes: u32,
    /// Enable opt-in 50 MHz PSOC MME CP0 entry/exit span timestamps (`set_device_span_timestamps`).
    pub device_span_timestamps: bool,
    /// Enable explicit host inter-step barrier when reusing receive slots across launches.
    pub inter_step_barrier: bool,
    /// Bounded timeout for `ExchangeSession` arm/submit/drain (`5..=120` s, default `30` s).
    pub timeout_secs: u64,
    /// Explicit scale admission (`Standard` for `2..=4` cards; `QualifyFiveToEight` for `5..=8`).
    pub scale: ExchangeScale,
    /// Opt-in debug checksum verification across HBM border transfers (default `false`).
    pub verify_integrity: bool,
}

impl LiveRoceConfig {
    /// Constructs a checked default configuration for `module_ids` with
    /// [`ExchangeWaiter::ComputeEdma(0)`] and network firmware **off by default**.
    pub fn new(module_ids: Vec<u8>, exchange_hbm_bytes: u32) -> Self {
        let scale = if module_ids.len() > 4 {
            ExchangeScale::QualifyFiveToEight
        } else {
            ExchangeScale::Standard
        };
        Self {
            allow_network_firmware: false,
            requested_kind: TransportKind::NicWtd,
            module_ids,
            exchange_hbm_bytes,
            waiter: ExchangeWaiter::ComputeEdma(0),
            stripe_cutoff_bytes: DEFAULT_LIVE_STRIPE_CUTOFF_BYTES,
            device_span_timestamps: false,
            inter_step_barrier: true,
            timeout_secs: 30,
            scale,
            verify_integrity: false,
        }
    }

    /// Validates EVERY pre-open scale-up RoCEv2 prerequisite BEFORE acquiring any card
    /// (`AGENTS.md §3b`, `§6.3`): opt-in flag, transport kind, HLS2 module topology cross-checked
    /// against `g2cf_proto::network::topology::hls2_peer_links`, `uverbs` access, supported
    /// waiter (`ComputeEdma(0)` or `Mme0`), 32-bit lease sizing, SCAL override ownership, and
    /// Stage-5 firmware authentication. Never silently downgrades to [`TransportKind::HostMemory`].
    // TODO(proof #1217): no live ExchangeSession opens unless opt-in flag, HLS2 topology,
    // uverbs access, waiter v1 support, 32-bit HBM lease bounds, SCAL ownership, and Stage-5
    // firmware auth all pass pre-open.
    pub fn validate_pre_open(
        &self,
        uverbs_accessible: usize,
        wtd_firmware_auth: Option<&ScaleUpFirmwareAuth>,
        scal_override_json: Option<&[u8]>,
    ) -> Result<RocePreOpenReport, String> {
        let n = self.module_ids.len();
        if !(2..=usize::from(HLS2_MAX_MODULES)).contains(&n) {
            return Err(format!(
                "live scale-up RoCEv2 requires 2..={HLS2_MAX_MODULES} modules, got {n}"
            ));
        }
        match self.scale {
            ExchangeScale::Standard if n > 4 => {
                return Err(format!(
                    "live scale-up RoCEv2 with {n} cards requires ExchangeScale::QualifyFiveToEight"
                ));
            }
            ExchangeScale::QualifyFiveToEight if n <= 4 => {
                return Err(format!(
                    "ExchangeScale::QualifyFiveToEight requires 5..=8 cards, got {n}"
                ));
            }
            _ => {}
        }
        if !self.waiter.is_supported_v1() {
            return Err(format!(
                "unsupported live ExchangeWaiter {:?} (expected ComputeEdma(0) or Mme0)",
                self.waiter
            ));
        }
        if !(5..=120).contains(&self.timeout_secs) {
            return Err(format!(
                "live RoCEv2 timeout_secs {} outside supported range 5..=120",
                self.timeout_secs
            ));
        }
        if self.exchange_hbm_bytes < (2 << 20)
            || !u64::from(self.exchange_hbm_bytes).is_multiple_of(4096)
            || self.exchange_hbm_bytes.checked_add(1 << 20).is_none()
        {
            return Err(format!(
                "invalid exchange_hbm_bytes {} (must be 4 KiB-aligned, >= 2 MiB, and +1 MiB prefix <= u32::MAX)",
                self.exchange_hbm_bytes
            ));
        }

        let policy = match self.requested_kind {
            TransportKind::NicRawDb => RoceDispatchPolicy::Pinned(TransportKind::NicRawDb),
            _ => RoceDispatchPolicy::AutoByPayload,
        };
        let opt_mods: Vec<Option<u8>> = self.module_ids.iter().copied().map(Some).collect();
        let report = validate_scale_up_roce_admission(
            self.requested_kind,
            self.allow_network_firmware,
            policy,
            &opt_mods,
            uverbs_accessible,
            wtd_firmware_auth,
        )?;

        // Cross-check Gaudium's HLS2 table against g2cf-proto's Tier B connectivity table.
        for hop in 0..(n - 1) {
            let src_m = self.module_ids[hop];
            let dst_m = self.module_ids[hop + 1];
            let (sp, dp) = hls2_scale_up_ports(src_m, dst_m)?;
            let links = hls2_peer_links(src_m, dst_m)
                .map_err(|e| format!("g2cf_proto hls2_peer_links({src_m}->{dst_m}): {e:?}"))?;
            for sub in 0..3 {
                if links[sub].local_port != sp[sub] || links[sub].remote_port != dp[sub] {
                    return Err(format!(
                        "HLS2 wiring divergence on {src_m}->{dst_m} sub {sub}: local {}!={} or remote {}!={}",
                        links[sub].local_port, sp[sub], links[sub].remote_port, dp[sub]
                    ));
                }
            }
        }

        // Verify exclusive NIC/SM2 ownership and joined-config allowlist when caller supplies
        // SCAL override bytes (`compute-net.json` or `mme-sram-net.json`).
        if let Some(json) = scal_override_json {
            verify_joined_scal_override(n, json)?;
        }
        Ok(report)
    }
}

/// Validates that `scal_override_json` passes `g2cf-exec` exclusive multi-card NIC/SM2 ownership
/// AND matches one of the two pinned joined configurations (`compute-net.json` or
/// `mme-sram-net.json`) accepted by `ExchangeSession::open_for_scale` / `join`.
// TODO(proof #1217): rejects any SCAL override outside the pinned joined allowlist
// (`compute-net.json`, `mme-sram-net.json`) before opening any accelerator.
pub fn verify_joined_scal_override(card_count: usize, scal_override_json: &[u8]) -> Result<bool, String> {
    validate_session_ownership(
        SessionPolicy::multi_card_exchange(card_count, true),
        Some(scal_override_json),
    )
    .map_err(|e| format!("SCAL exchange ownership conflict: {e}"))?;
    let compact = scal_override_json == MME_SRAM_NET_CONFIG;
    if !compact && scal_override_json != COMPUTE_NET_CONFIG {
        return Err(
            "joined ExchangeSession requires SCAL_CFG_OVERRIDE_PATH to match compute-net.json or mme-sram-net.json"
                .into(),
        );
    }
    Ok(compact)
}

/// One directed border transfer (`src_rank -> dst_rank`) for `send_recv` / `send_recv_matrix`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BorderTransfer {
    pub src_rank: CardRank,
    pub dst_rank: CardRank,
    pub src_span: CardSpan,
    pub dst_span: CardSpan,
}

/// Validates a [`CardSpan`] against Gaudium's proved HBM bounds (`CardSpan::checked_hbm` ->
/// `gaudium_base::rattle_bounds::checked_hbm`), `G2CFirm-SDK@07f0138`'s `16 MiB`
/// [`MAX_LIVE_EXCHANGE_BYTES`] cap, 16-byte NIC WTD alignment (`safe_hbm_pool`), and containment
/// inside `owner_mem.hbm` (excluding the 1 MiB prefix and dummy spans).
// TODO(proof #1217): every wire span lies strictly inside the card's 32-bit-leased
// ExchangeMemory::hbm, passes checked_hbm + safe_hbm_pool, is 16-byte aligned, and <= 16 MiB.
pub fn checked_exchange_span(span: CardSpan, owner_mem: &ExchangeMemory) -> Result<Span, String> {
    let checked = CardSpan::checked_hbm(span.device_addr, span.buffer_id, span.offset, span.bytes)?;
    if checked.bytes > MAX_LIVE_EXCHANGE_BYTES {
        return Err(format!(
            "border transfer {} B exceeds G2CFirm-SDK MAX_EXCHANGE_BYTES ({MAX_LIVE_EXCHANGE_BYTES} B = 16 MiB)",
            checked.bytes
        ));
    }
    let len_u32 = u32::try_from(checked.bytes)
        .map_err(|_| format!("border transfer {} B exceeds u32", checked.bytes))?;
    if ((checked.device_addr as u32) | len_u32) & 15 != 0 {
        return Err(format!(
            "border span addr={:#x} len={} must be 16-byte aligned for Gaudi 2 NIC WTD",
            checked.device_addr, checked.bytes
        ));
    }
    if !safe_hbm_pool(
        checked.device_addr as u32,
        (checked.device_addr >> 32) as u32,
        len_u32,
    ) {
        return Err(format!(
            "border span [{:#x}, +{:#x}) rejected by g2cf_proto safe_hbm_pool",
            checked.device_addr, checked.bytes
        ));
    }
    let rel = checked
        .device_addr
        .checked_sub(owner_mem.hbm.address())
        .ok_or_else(|| {
            format!(
                "border span {:#x} lies below ExchangeMemory::hbm base {:#x}",
                checked.device_addr,
                owner_mem.hbm.address()
            )
        })?;
    let sdk_span = owner_mem.hbm.subspan(rel, checked.bytes).map_err(|e| {
        format!(
            "border span [{:#x}, +{:#x}) outside ExchangeMemory::hbm [{:#x}, +{:#x}): {e:?}",
            checked.device_addr,
            checked.bytes,
            owner_mem.hbm.address(),
            owner_mem.hbm.bytes()
        )
    })?;
    if sdk_span.overlaps(owner_mem.dummy_tx) || sdk_span.overlaps(owner_mem.dummy_rx) {
        return Err("border span overlaps private ExchangeMemory dummy_tx/dummy_rx".into());
    }
    Ok(sdk_span)
}

/// Builds a validated [`ExchangeStepSpec`] using `ExchangeStepSpec::send_recv` for one or more
/// directed transfers (`<= 16 MiB` each) with the chosen [`ExchangeWaiter`].
pub fn build_send_recv_step(
    world_size: usize,
    transfers: &[BorderTransfer],
    memory: &[ExchangeMemory],
    waiter: ExchangeWaiter,
) -> Result<ExchangeStepSpec, String> {
    if memory.len() != world_size {
        return Err(format!(
            "memory len {} != world_size {world_size}",
            memory.len()
        ));
    }
    if !waiter.is_supported_v1() {
        return Err(format!("unsupported ExchangeWaiter {waiter:?}"));
    }
    if transfers.is_empty() {
        return Err("send_recv step requires at least one BorderTransfer".into());
    }
    let mut directed = Vec::with_capacity(transfers.len());
    for t in transfers {
        if t.src_rank.0 >= world_size || t.dst_rank.0 >= world_size || t.src_rank == t.dst_rank {
            return Err(format!(
                "invalid border transfer rank pair {} -> {} (world_size={world_size})",
                t.src_rank.0, t.dst_rank.0
            ));
        }
        if t.src_span.bytes != t.dst_span.bytes {
            return Err(format!(
                "border transfer byte mismatch {} != {}",
                t.src_span.bytes, t.dst_span.bytes
            ));
        }
        let send_span = checked_exchange_span(t.src_span, &memory[t.src_rank.0])?;
        let recv_span = checked_exchange_span(t.dst_span, &memory[t.dst_rank.0])?;
        directed.push(DirectedTransfer {
            src_card: t.src_rank.0,
            dst_card: t.dst_rank.0,
            send_span,
            recv_span,
        });
    }
    let step = ExchangeStepSpec::send_recv(world_size, &directed)
        .map_err(|e| format!("ExchangeStepSpec::send_recv: {e}"))?
        .with_waiter(waiter);
    Ok(step)
}

/// Builds a validated [`ExchangeStepSpec`] using `ExchangeStepSpec::send_recv_matrix` directly
/// from `world_size x world_size` directed send (`[src][dst]`) and receive (`[dst][src]`) tables.
pub fn build_send_recv_matrix_step(
    send_matrix: &[Vec<Option<CardSpan>>],
    recv_matrix: &[Vec<Option<CardSpan>>],
    memory: &[ExchangeMemory],
    waiter: ExchangeWaiter,
) -> Result<ExchangeStepSpec, String> {
    let n = memory.len();
    if !waiter.is_supported_v1() {
        return Err(format!("unsupported ExchangeWaiter {waiter:?}"));
    }
    if send_matrix.len() != n
        || recv_matrix.len() != n
        || send_matrix.iter().any(|r| r.len() != n)
        || recv_matrix.iter().any(|r| r.len() != n)
    {
        return Err(format!(
            "send_recv_matrix dimensions must be {n}x{n}"
        ));
    }
    let mut tx_spans = vec![vec![None; n]; n];
    let mut rx_spans = vec![vec![None; n]; n];
    let mut active = 0usize;
    for src in 0..n {
        if send_matrix[src][src].is_some() || recv_matrix[src][src].is_some() {
            return Err(format!("send_recv_matrix diagonal ({src},{src}) must be None"));
        }
        for dst in 0..n {
            if src == dst {
                continue;
            }
            match (send_matrix[src][dst], recv_matrix[dst][src]) {
                (Some(s), Some(r)) => {
                    if s.bytes != r.bytes {
                        return Err(format!(
                            "send_recv_matrix ({src}->{dst}) length mismatch {} != {}",
                            s.bytes, r.bytes
                        ));
                    }
                    tx_spans[src][dst] = Some(checked_exchange_span(s, &memory[src])?);
                    rx_spans[dst][src] = Some(checked_exchange_span(r, &memory[dst])?);
                    active += 1;
                }
                (None, None) => {}
                (Some(_), None) | (None, Some(_)) => {
                    return Err(format!(
                        "send_recv_matrix edge ({src}->{dst}) presence mismatch between send and recv matrices"
                    ));
                }
            }
        }
    }
    if active == 0 {
        return Err("send_recv_matrix requires at least one active transfer edge".into());
    }
    Ok(ExchangeStepSpec::send_recv_matrix(tx_spans, rx_spans).with_waiter(waiter))
}

/// Compiles a checked [`ExchangePlan`] for `steps`, verifying SM2 [`SobBudget`] disjointness and
/// 15-bit counter bounds before any device registration.
pub fn build_border_exchange_plan(
    modules: &[u8],
    steps: &[ExchangeStepSpec],
    memory: &[ExchangeMemory],
    stripe_cutoff_bytes: u32,
    inter_step_barrier: bool,
) -> Result<ExchangePlan, String> {
    if modules.len() != memory.len() {
        return Err(format!(
            "module count {} != memory count {}",
            modules.len(),
            memory.len()
        ));
    }
    let dummy_tx: Vec<Span> = memory.iter().map(|m| m.dummy_tx).collect();
    let dummy_rx: Vec<Span> = memory.iter().map(|m| m.dummy_rx).collect();
    let plan = ExchangePlan::build(modules, steps, &dummy_tx, &dummy_rx, stripe_cutoff_bytes)
        .map_err(|e| format!("ExchangePlan::build: {e}"))?
        .with_inter_step_barrier(inter_step_barrier);
    let uses_edma = steps
        .iter()
        .any(|s| matches!(s.waiter, ExchangeWaiter::ComputeEdma(_)));
    let budget = plan.sob_budget(uses_edma);
    if !budget.is_valid() {
        return Err(format!("invalid SM2 SobBudget for ExchangePlan: {budget:?}"));
    }
    Ok(plan)
}

/// Builds the pure-wire `ExternalSignal -> ExternalWait` DAG node list (+ automatic `E_close`
/// closing nodes for odd step counts) for `card` inside `plan`.
pub fn build_pure_exchange_nodes(plan: &ExchangePlan, card: usize) -> Result<Vec<Node>, String> {
    let user_steps = plan.user_exchange_count();
    let mut nodes = Vec::with_capacity(plan.total_exchange_count() * 2);
    for k in 0..user_steps {
        let prev = if k == 0 { Vec::new() } else { vec![2 * k - 1] };
        let sig = plan
            .signal_op(card, k)
            .map_err(|e| format!("plan.signal_op(card={card}, k={k}): {e}"))?;
        let wait = plan
            .wait_op(card, k)
            .map_err(|e| format!("plan.wait_op(card={card}, k={k}): {e}"))?;
        let sig_idx = nodes.len();
        nodes.push(Node {
            op: Operation::ExternalSignal(sig),
            after: prev,
        });
        nodes.push(Node {
            op: Operation::ExternalWait(wait),
            after: vec![sig_idx],
        });
    }
    if user_steps > 0 {
        let last_wait = nodes.len() - 1;
        plan.append_closing_nodes(card, &mut nodes, vec![last_wait])
            .map_err(|e| format!("plan.append_closing_nodes(card={card}): {e}"))?;
    }
    plan.validate_dag(card, &nodes)
        .map_err(|e| format!("plan.validate_dag(card={card}): {e}"))?;
    Ok(nodes)
}

/// Builds validated per-card [`ExchangeGraph`]s for offline replay or explicit registration.
pub fn build_pure_exchange_graphs<'a>(
    plan: &'a ExchangePlan,
    memory: &[ExchangeMemory],
) -> Result<Vec<ExchangeGraph<'a>>, String> {
    let n = plan.card_count();
    if memory.len() != n {
        return Err(format!("memory len {} != plan card_count {n}", memory.len()));
    }
    let mut graphs = Vec::with_capacity(n);
    for (c, &mem) in memory.iter().enumerate() {
        let nodes = build_pure_exchange_nodes(plan, c)?;
        if plan.scratch(c) != Some([mem.dummy_tx, mem.dummy_rx]) {
            return Err(format!("ExchangePlan scratch mismatch on card {c}"));
        }
        for step in plan.steps() {
            for span in step.card_send_spans(c).into_iter().chain(step.card_recv_spans(c)) {
                if !mem.hbm.contains(span) {
                    return Err(format!(
                        "card {c} exchange span [{:#x}, +{:#x}) outside ExchangeMemory::hbm",
                        span.address(),
                        span.bytes()
                    ));
                }
            }
        }
        graphs.push(ExchangeGraph {
            plan,
            nodes,
            buffers: vec![mem.hbm],
            reuse: Vec::new(),
            kernels: Vec::new(),
        });
    }
    Ok(graphs)
}

/// Aggregated telemetry from [`ExchangeRunReport`]s returned by `G2CFirm-SDK`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LiveExchangeTelemetry {
    pub runs: u64,
    pub total_bytes: u64,
    pub slot_registrations: u64,
    pub cached_slot_hits: u64,
    pub slot_evictions: u64,
    pub arm_us_total: f64,
    pub pre_submit_check_us_total: f64,
    pub submit_to_drain_us_total: f64,
    pub post_audit_us_total: f64,
    pub clear_counters_us_total: f64,
    pub total_us_total: f64,
    pub empty_refills_total: u64,
    pub peak_credits: u32,
    pub peak_ring_bytes: usize,
    pub last_report: Option<ExchangeRunReport>,
    /// Per-card 50 MHz PSOC device spans (`ticks * 0.02 us`) when `device_span_timestamps=true`.
    pub last_device_span_us: Option<Vec<f64>>,
}

impl LiveExchangeTelemetry {
    /// Incorporates one completed [`ExchangeRunReport`] and returns the effective wire/device
    /// microseconds (50 MHz PSOC max-card span when enabled, else `submit_to_drain`).
    pub fn record(&mut self, bytes: u64, report: &ExchangeRunReport) -> f64 {
        self.runs += 1;
        self.total_bytes += bytes;
        self.arm_us_total += report.arm_duration.as_secs_f64() * 1e6;
        self.pre_submit_check_us_total += report.pre_submit_check.as_secs_f64() * 1e6;
        let drain_us = report.submit_to_drain.as_secs_f64() * 1e6;
        self.submit_to_drain_us_total += drain_us;
        self.post_audit_us_total += report.post_audit.as_secs_f64() * 1e6;
        self.clear_counters_us_total += report.clear_counters.as_secs_f64() * 1e6;
        self.total_us_total += report.total.as_secs_f64() * 1e6;
        for q in &report.queue_stats {
            self.empty_refills_total += u64::from(q.empty_refills);
            self.peak_credits = self.peak_credits.max(q.peak_credits);
            self.peak_ring_bytes = self.peak_ring_bytes.max(q.peak_ring_bytes);
        }
        let dev_us = report.device_span_ticks.as_ref().map(|ticks| {
            ticks
                .iter()
                .map(|&t| t as f64 * PSOC_US_PER_TICK)
                .collect::<Vec<f64>>()
        });
        let effective_dma_us = dev_us
            .as_ref()
            .and_then(|v| v.iter().copied().reduce(f64::max))
            .unwrap_or(drain_us);
        self.last_device_span_us = dev_us;
        self.last_report = Some(report.clone());
        effective_dma_us
    }
}

/// Low-level executor driving an [`ExchangeSession`] (live hardware) or `ExchangeGraph::replay`
/// (deterministic offline packet simulator in host tests).
pub trait ExchangeSessionExecutor {
    fn memory(&self) -> &[ExchangeMemory];
    fn register_slot(&mut self, slot: u8, plan: &ExchangePlan) -> Result<(), String>;
    fn run_slot(&mut self, slot: u8) -> Result<ExchangeRunReport, String>;
    fn write_span(&mut self, card: usize, span: Span, bytes: &[u8]) -> Result<(), String>;
    fn read_span(&mut self, card: usize, span: Span) -> Result<Vec<u8>, String>;
    fn abort(&mut self);
    fn close(&mut self) -> Result<(), String>;
}

/// Real live executor wrapping [`ExchangeSession`] strictly on its opening thread.
pub struct LiveSdkExchangeExecutor {
    session: Option<ExchangeSession>,
    memory: Vec<ExchangeMemory>,
}

impl LiveSdkExchangeExecutor {
    /// Opens a live single-process [`ExchangeSession`] for `cfg` after enforcing pre-open
    /// admission, joined SCAL override validation (`compute-net.json` or `mme-sram-net.json`),
    /// and `gaudium_base::before_a_card()`. `ExchangeSession::open_for_scale` additionally verifies
    /// the pinned Stage-5 image SHA-256s (`03bfe56d` + `dca3b856`) and stock symlinks before open.
    // TODO(proof #1217): every live ExchangeSession open verifies pre-open admission,
    // pinned joined SCAL override, and before_a_card() before opening any card descriptor.
    pub fn open(
        cfg: &LiveRoceConfig,
        uverbs_accessible: usize,
        wtd_firmware_auth: Option<&ScaleUpFirmwareAuth>,
        scal_override_json: Option<&[u8]>,
    ) -> Result<Self, String> {
        let _ = cfg.validate_pre_open(uverbs_accessible, wtd_firmware_auth, scal_override_json)?;
        if scal_override_json.is_none() {
            let override_path = std::env::var_os("SCAL_CFG_OVERRIDE_PATH").ok_or_else(|| {
                "SCAL_CFG_OVERRIDE_PATH must be set to compute-net.json or mme-sram-net.json"
                    .to_string()
            })?;
            let bytes = std::fs::read(&override_path)
                .map_err(|e| format!("read SCAL_CFG_OVERRIDE_PATH: {e}"))?;
            let _ = verify_joined_scal_override(cfg.module_ids.len(), &bytes)?;
        }
        gaudium_base::before_a_card()?;
        let mut session = ExchangeSession::open_for_scale(
            &cfg.module_ids,
            cfg.exchange_hbm_bytes,
            cfg.timeout_secs,
            cfg.scale,
        )
        .map_err(|e| format!("ExchangeSession::open_for_scale: {e}"))?;
        if cfg.device_span_timestamps {
            if let Err(e) = session.set_device_span_timestamps(true) {
                return Err(crate::engine::direct_owner::load_failed(format!("set_device_span_timestamps(true): {e}"), session.close()));
            }
        }
        let memory = session.memory().to_vec();
        Ok(Self {
            session: Some(session),
            memory,
        })
    }

    /// Joins already-opened [`DagSession`]s (`DagSession::open_exchange*`) into a live
    /// [`ExchangeSession`] on the calling thread.
    pub fn join(
        cfg: &LiveRoceConfig,
        sessions: Vec<DagSession>,
        uverbs_accessible: usize,
        wtd_firmware_auth: Option<&ScaleUpFirmwareAuth>,
        scal_override_json: Option<&[u8]>,
    ) -> Result<Self, String> {
        let _ = cfg.validate_pre_open(uverbs_accessible, wtd_firmware_auth, scal_override_json)?;
        if sessions.len() != cfg.module_ids.len() {
            return Err(format!(
                "join received {} DagSessions for {} module_ids",
                sessions.len(),
                cfg.module_ids.len()
            ));
        }
        let mut session = ExchangeSession::join(sessions, cfg.timeout_secs)
            .map_err(|e| format!("ExchangeSession::join: {e}"))?;
        if cfg.device_span_timestamps {
            if let Err(e) = session.set_device_span_timestamps(true) {
                return Err(crate::engine::direct_owner::load_failed(format!("set_device_span_timestamps(true): {e}"), session.close()));
            }
        }
        let memory = session.memory().to_vec();
        Ok(Self {
            session: Some(session),
            memory,
        })
    }

    /// Borrows the live [`ExchangeSession`] while idle (e.g. for resident uploads/downloads).
    pub fn session_mut(&mut self) -> Result<&mut ExchangeSession, String> {
        self.session
            .as_mut()
            .ok_or_else(|| "LiveSdkExchangeExecutor already closed".to_string())
    }
}

impl ExchangeSessionExecutor for LiveSdkExchangeExecutor {
    fn memory(&self) -> &[ExchangeMemory] {
        &self.memory
    }

    fn register_slot(&mut self, slot: u8, plan: &ExchangePlan) -> Result<(), String> {
        let session = self.session_mut()?;
        let plans = vec![plan; plan.card_count()];
        session
            .prepare_exchange(slot, &plans, |card, _binder| {
                build_pure_exchange_nodes(plan, card).map_err(|e| e.into())
            })
            .map_err(|e| format!("ExchangeSession::prepare_exchange(slot={slot}): {e}"))
    }

    fn run_slot(&mut self, slot: u8) -> Result<ExchangeRunReport, String> {
        let session = self.session_mut()?;
        session
            .run_report(slot)
            .map_err(|e| format!("ExchangeSession::run_report(slot={slot}): {e}"))
    }

    fn write_span(&mut self, card: usize, span: Span, bytes: &[u8]) -> Result<(), String> {
        let session = self.session_mut()?;
        session
            .upload(card, span, bytes)
            .map_err(|e| format!("ExchangeSession::upload(card={card}): {e}"))
    }

    fn read_span(&mut self, card: usize, span: Span) -> Result<Vec<u8>, String> {
        let session = self.session_mut()?;
        session
            .download(card, span)
            .map_err(|e| format!("ExchangeSession::download(card={card}): {e}"))
    }

    fn abort(&mut self) {
        if let Some(session) = self.session.as_mut() {
            let _ = session.abort();
        }
    }

    fn close(&mut self) -> Result<(), String> {
        if let Some(session) = self.session.take() {
            session
                .close()
                .map_err(|e| format!("ExchangeSession::close: {e}"))?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SlotKey {
    transfers: Vec<(usize, usize, u64, u64, u64)>,
    waiter_packed: u32,
    stripe_cutoff: u32,
    inter_step_barrier: bool,
}

/// Single-thread resident-slot coordinator over an [`ExchangeSessionExecutor`].
///
/// Caches up to 24 compiled [`ExchangePlan`]s in `nic-up-prog` directory slots (`0..24`) so
/// steady-state decode & prefill borders hit an already-registered slot with zero re-registration
/// and `-67%` BAR0 audit overhead.
pub struct LiveExchangeDriver<E: ExchangeSessionExecutor> {
    cfg: LiveRoceConfig,
    exec: E,
    slot_cache: BTreeMap<SlotKey, u8>,
    slot_owners: [Option<SlotKey>; MAX_LIVE_RESIDENT_SLOTS],
    next_slot: usize,
    telemetry: LiveExchangeTelemetry,
    aborted: bool,
    closed: bool,
}

impl<E: ExchangeSessionExecutor> LiveExchangeDriver<E> {
    pub fn new(cfg: LiveRoceConfig, exec: E) -> Result<Self, String> {
        if exec.memory().len() != cfg.module_ids.len() {
            return Err(format!(
                "executor memory len {} != module_ids len {}",
                exec.memory().len(),
                cfg.module_ids.len()
            ));
        }
        Ok(Self {
            cfg,
            exec,
            slot_cache: BTreeMap::new(),
            slot_owners: std::array::from_fn(|_| None),
            next_slot: 0,
            telemetry: LiveExchangeTelemetry::default(),
            aborted: false,
            closed: false,
        })
    }

    pub fn memory(&self) -> &[ExchangeMemory] {
        self.exec.memory()
    }

    pub fn telemetry(&self) -> &LiveExchangeTelemetry {
        &self.telemetry
    }

    pub fn executor_mut(&mut self) -> &mut E {
        &mut self.exec
    }

    /// Executes one or more directed border transfers via `ExchangeStepSpec::send_recv`
    /// (`use_matrix == false`) or `ExchangeStepSpec::send_recv_matrix` (`use_matrix == true`).
    // TODO(proof #1217): every executed slot index is strictly in 0..MAX_LIVE_RESIDENT_SLOTS,
    // every transfer span is checked against checked_exchange_span (<= 16 MiB), and aborted/closed
    // sessions fail closed immediately without touching hardware.
    pub fn execute_borders(
        &mut self,
        transfers: &[BorderTransfer],
        use_matrix: bool,
    ) -> Result<(ExchangeRunReport, f64), String> {
        if self.aborted || self.closed {
            return Err("LiveExchangeDriver is aborted or closed".into());
        }
        let n = self.cfg.module_ids.len();
        let mut key_edges: Vec<(usize, usize, u64, u64, u64)> = transfers
            .iter()
            .map(|t| {
                (
                    t.src_rank.0,
                    t.dst_rank.0,
                    t.src_span.device_addr,
                    t.dst_span.device_addr,
                    t.src_span.bytes,
                )
            })
            .collect();
        key_edges.sort_unstable();
        let key = SlotKey {
            transfers: key_edges,
            waiter_packed: self.cfg.waiter.pack(),
            stripe_cutoff: self.cfg.stripe_cutoff_bytes,
            inter_step_barrier: self.cfg.inter_step_barrier,
        };
        let total_bytes: u64 = transfers.iter().map(|t| t.src_span.bytes).sum();

        let slot = if let Some(&cached) = self.slot_cache.get(&key) {
            self.telemetry.cached_slot_hits += 1;
            cached
        } else {
            let step = if use_matrix {
                let mut send_mat = vec![vec![None; n]; n];
                let mut recv_mat = vec![vec![None; n]; n];
                for t in transfers {
                    if t.src_rank.0 >= n || t.dst_rank.0 >= n || t.src_rank == t.dst_rank {
                        return Err(format!(
                            "invalid border matrix edge {} -> {} (world_size={n})",
                            t.src_rank.0, t.dst_rank.0
                        ));
                    }
                    if send_mat[t.src_rank.0][t.dst_rank.0].is_some() {
                        return Err(format!(
                            "duplicate border matrix edge {} -> {}",
                            t.src_rank.0, t.dst_rank.0
                        ));
                    }
                    send_mat[t.src_rank.0][t.dst_rank.0] = Some(t.src_span);
                    recv_mat[t.dst_rank.0][t.src_rank.0] = Some(t.dst_span);
                }
                build_send_recv_matrix_step(&send_mat, &recv_mat, self.exec.memory(), self.cfg.waiter)?
            } else {
                build_send_recv_step(n, transfers, self.exec.memory(), self.cfg.waiter)?
            };
            let plan = build_border_exchange_plan(
                &self.cfg.module_ids,
                &[step],
                self.exec.memory(),
                self.cfg.stripe_cutoff_bytes,
                self.cfg.inter_step_barrier,
            )?;
            let idx = self.next_slot % MAX_LIVE_RESIDENT_SLOTS;
            self.next_slot = self.next_slot.wrapping_add(1);
            let slot = idx as u8;
            if let Some(evicted) = self.slot_owners[idx].take() {
                self.slot_cache.remove(&evicted);
                self.telemetry.slot_evictions += 1;
            }
            self.exec.register_slot(slot, &plan)?;
            self.slot_owners[idx] = Some(key.clone());
            self.slot_cache.insert(key, slot);
            self.telemetry.slot_registrations += 1;
            slot
        };

        let report = match self.exec.run_slot(slot) {
            Ok(r) => r,
            Err(e) => {
                self.aborted = true;
                self.exec.abort();
                return Err(e);
            }
        };
        let dma_us = self.telemetry.record(total_bytes, &report);
        Ok((report, dma_us))
    }

    pub fn write_card_span(
        &mut self,
        card: usize,
        span: CardSpan,
        bytes: &[u8],
    ) -> Result<(), String> {
        if self.aborted || self.closed {
            return Err("LiveExchangeDriver is aborted or closed".into());
        }
        if bytes.len() as u64 != span.bytes {
            return Err(format!(
                "write_card_span byte length {} != span bytes {}",
                bytes.len(),
                span.bytes
            ));
        }
        let mem = self
            .exec
            .memory()
            .get(card)
            .ok_or_else(|| format!("card {card} out of range"))?;
        let sdk_span = checked_exchange_span(span, mem)?;
        self.exec.write_span(card, sdk_span, bytes)
    }

    pub fn read_card_span(&mut self, card: usize, span: CardSpan) -> Result<Vec<u8>, String> {
        let mem = self
            .exec
            .memory()
            .get(card)
            .ok_or_else(|| format!("card {card} out of range"))?;
        let sdk_span = checked_exchange_span(span, mem)?;
        self.exec.read_span(card, sdk_span)
    }

    pub fn abort(&mut self) {
        if !self.aborted {
            self.aborted = true;
            self.exec.abort();
        }
    }

    pub fn close(&mut self) -> Result<(), String> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        self.exec.close()
    }
}

struct DeliveredHop {
    tag: TransferTag,
    way: TransportKind,
    bank: BorderBank,
    wqes: Vec<StripedPortWqe>,
    checksum: Option<u64>,
    dma_us: f64,
}

struct HubSharedState {
    rx_anchors: BTreeMap<(usize, u8, bool), CardSpan>,
    delivered: BTreeMap<(usize, usize, u64, u16), DeliveredHop>,
    telemetry: LiveExchangeTelemetry,
    aborted: bool,
    closed: bool,
}

enum HubCommand {
    ExecuteBorders {
        transfers: Vec<BorderTransfer>,
        use_matrix: bool,
        reply: mpsc::SyncSender<Result<(ExchangeRunReport, f64), String>>,
    },
    WriteSpan {
        card: usize,
        span: CardSpan,
        bytes: Vec<u8>,
        reply: mpsc::SyncSender<Result<(), String>>,
    },
    ReadSpan {
        card: usize,
        span: CardSpan,
        reply: mpsc::SyncSender<Result<Vec<u8>, String>>,
    },
    ChecksumSpan {
        card: usize,
        span: CardSpan,
        reply: mpsc::SyncSender<Result<u64, String>>,
    },
    Telemetry {
        reply: mpsc::SyncSender<LiveExchangeTelemetry>,
    },
    Abort {
        reply: mpsc::SyncSender<()>,
    },
    Close {
        reply: mpsc::SyncSender<Result<(), String>>,
    },
}

/// Thread-safe coordinator pinning one single-process [`ExchangeSession`] (or offline replay
/// executor) strictly to its dedicated owner thread while providing per-rank
/// [`LiveScaleUpRdmaOps`] endpoints (`impl ScaleUpRdmaOps`) and cluster-wide `send_recv_matrix`
/// execution.
pub struct LiveScaleUpHub {
    world_size: usize,
    memory: Vec<ExchangeMemory>,
    tx: mpsc::Sender<HubCommand>,
    shared: Arc<(Mutex<HubSharedState>, Condvar)>,
    aborted_flag: Arc<AtomicBool>,
    owner_thread: Mutex<Option<JoinHandle<()>>>,
}

impl LiveScaleUpHub {
    /// Opens a real live single-process [`ExchangeSession`] on a dedicated pinned owner thread
    /// after validating every pre-open admission & firmware check (`AGENTS.md §3b`, `§6.3`).
    pub fn open_live(
        cfg: LiveRoceConfig,
        uverbs_accessible: usize,
        wtd_firmware_auth: Option<ScaleUpFirmwareAuth>,
        scal_override_json: Option<Vec<u8>>,
    ) -> Result<Arc<Self>, String> {
        let _ = cfg.validate_pre_open(
            uverbs_accessible,
            wtd_firmware_auth.as_ref(),
            scal_override_json.as_deref(),
        )?;
        gaudium_base::before_a_card()?;
        let world_size = cfg.module_ids.len();
        let (cmd_tx, cmd_rx) = mpsc::channel::<HubCommand>();
        let (init_tx, init_rx) = mpsc::sync_channel::<Result<Vec<ExchangeMemory>, String>>(1);
        let shared = Arc::new((
            Mutex::new(HubSharedState {
                rx_anchors: BTreeMap::new(),
                delivered: BTreeMap::new(),
                telemetry: LiveExchangeTelemetry::default(),
                aborted: false,
                closed: false,
            }),
            Condvar::new(),
        ));
        let shared_thread = Arc::clone(&shared);
        let handle = crate::threads::spawn_os(
            std::thread::Builder::new().name("g2cf-roce-owner".into()),
            move || {
                run_live_owner_thread(
                    cfg,
                    uverbs_accessible,
                    wtd_firmware_auth,
                    scal_override_json,
                    init_tx,
                    cmd_rx,
                    shared_thread,
                );
            },
        )
        .map_err(|e| format!("spawn live RoCE owner thread: {e}"))?;
        let memory = match init_rx.recv() {
            Ok(Ok(m)) => m,
            Ok(Err(e)) => {
                let _ = handle.join();
                return Err(e);
            }
            Err(_) => {
                let _ = handle.join();
                return Err("live RoCE owner thread exited before initialization".into());
            }
        };
        Ok(Arc::new(Self {
            world_size,
            memory,
            tx: cmd_tx,
            shared,
            aborted_flag: Arc::new(AtomicBool::new(false)),
            owner_thread: Mutex::new(Some(handle)),
        }))
    }

    /// Spawns a hub over any caller-provided `Send + 'static` [`ExchangeSessionExecutor`]
    /// (used by deterministic offline `ExchangeGraph::replay` tests).
    pub fn from_executor<E: ExchangeSessionExecutor + Send + 'static>(
        cfg: LiveRoceConfig,
        exec: E,
    ) -> Result<Arc<Self>, String> {
        let world_size = cfg.module_ids.len();
        let memory = exec.memory().to_vec();
        let driver = LiveExchangeDriver::new(cfg, exec)?;
        let (cmd_tx, cmd_rx) = mpsc::channel::<HubCommand>();
        let shared = Arc::new((
            Mutex::new(HubSharedState {
                rx_anchors: BTreeMap::new(),
                delivered: BTreeMap::new(),
                telemetry: LiveExchangeTelemetry::default(),
                aborted: false,
                closed: false,
            }),
            Condvar::new(),
        ));
        let shared_thread = Arc::clone(&shared);
        let handle = crate::threads::spawn_os(
            std::thread::Builder::new().name("g2cf-roce-exec".into()),
            move || {
                drive_owner_loop(driver, cmd_rx, shared_thread);
            },
        )
        .map_err(|e| format!("spawn RoCE executor thread: {e}"))?;
        Ok(Arc::new(Self {
            world_size,
            memory,
            tx: cmd_tx,
            shared,
            aborted_flag: Arc::new(AtomicBool::new(false)),
            owner_thread: Mutex::new(Some(handle)),
        }))
    }

    pub fn world_size(&self) -> usize {
        self.world_size
    }

    pub fn memory(&self) -> &[ExchangeMemory] {
        &self.memory
    }

    /// Registers a validated receive bank anchor inside `rank`'s [`ExchangeMemory::hbm`].
    pub fn register_rx_anchor(
        &self,
        rank: CardRank,
        bank: BorderBank,
        is_step: bool,
        span: CardSpan,
    ) -> Result<(), String> {
        let mem = self
            .memory
            .get(rank.0)
            .ok_or_else(|| format!("rank {} out of range {}", rank.0, self.world_size))?;
        let _ = checked_exchange_span(span, mem)?;
        let mut g = self.shared.0.lock().map_err(|_| "LiveScaleUpHub poisoned")?;
        g.rx_anchors.insert((rank.0, bank.index() as u8, is_step), span);
        Ok(())
    }

    /// Executes one or more directed border transfers in ONE lockstep `ExchangeStepSpec::send_recv`
    /// launch and returns the [`ExchangeRunReport`].
    pub fn execute_border_send_recv(
        &self,
        transfers: &[BorderTransfer],
    ) -> Result<ExchangeRunReport, String> {
        if self.aborted_flag.load(Ordering::Acquire) {
            return Err("LiveScaleUpHub aborted".into());
        }
        let (reply, rx) = mpsc::sync_channel(1);
        self.tx
            .send(HubCommand::ExecuteBorders {
                transfers: transfers.to_vec(),
                use_matrix: false,
                reply,
            })
            .map_err(|_| "LiveScaleUpHub owner thread closed".to_string())?;
        let (report, _) = rx
            .recv()
            .map_err(|_| "LiveScaleUpHub owner thread dropped reply".to_string())??;
        Ok(report)
    }

    /// Uploads `bytes` into `card`'s checked [`ExchangeMemory::hbm`] span on the owner thread.
    pub fn upload_span(&self, card: usize, span: CardSpan, bytes: &[u8]) -> Result<(), String> {
        if self.aborted_flag.load(Ordering::Acquire) {
            return Err("LiveScaleUpHub aborted".into());
        }
        let (reply, rx) = mpsc::sync_channel(1);
        self.tx
            .send(HubCommand::WriteSpan {
                card,
                span,
                bytes: bytes.to_vec(),
                reply,
            })
            .map_err(|_| "LiveScaleUpHub owner thread closed".to_string())?;
        rx.recv()
            .map_err(|_| "LiveScaleUpHub owner thread dropped upload reply".to_string())?
    }

    /// Downloads `span` from `card`'s checked [`ExchangeMemory::hbm`] on the owner thread.
    pub fn download_span(&self, card: usize, span: CardSpan) -> Result<Vec<u8>, String> {
        if self.aborted_flag.load(Ordering::Acquire) {
            return Err("LiveScaleUpHub aborted".into());
        }
        let (reply, rx) = mpsc::sync_channel(1);
        self.tx
            .send(HubCommand::ReadSpan { card, span, reply })
            .map_err(|_| "LiveScaleUpHub owner thread closed".to_string())?;
        rx.recv()
            .map_err(|_| "LiveScaleUpHub owner thread dropped download reply".to_string())?
    }

    /// Executes a simultaneous multi-hop pipeline border matrix (e.g. `0->1, 1->2, 2->3`) in ONE
    /// lockstep `ExchangeStepSpec::send_recv_matrix` launch and returns the [`ExchangeRunReport`].
    pub fn execute_border_matrix(
        &self,
        transfers: &[BorderTransfer],
    ) -> Result<ExchangeRunReport, String> {
        if self.aborted_flag.load(Ordering::Acquire) {
            return Err("LiveScaleUpHub aborted".into());
        }
        let (reply, rx) = mpsc::sync_channel(1);
        self.tx
            .send(HubCommand::ExecuteBorders {
                transfers: transfers.to_vec(),
                use_matrix: true,
                reply,
            })
            .map_err(|_| "LiveScaleUpHub owner thread closed".to_string())?;
        let (report, _) = rx
            .recv()
            .map_err(|_| "LiveScaleUpHub owner thread dropped reply".to_string())??;
        Ok(report)
    }

    /// Returns a snapshot of accumulated [`ExchangeRunReport`] telemetry.
    pub fn telemetry(&self) -> Result<LiveExchangeTelemetry, String> {
        let (reply, rx) = mpsc::sync_channel(1);
        if self.tx.send(HubCommand::Telemetry { reply }).is_ok() {
            if let Ok(t) = rx.recv() {
                return Ok(t);
            }
        }
        let g = self.shared.0.lock().map_err(|_| "LiveScaleUpHub poisoned")?;
        Ok(g.telemetry.clone())
    }

    /// Creates a per-rank [`LiveScaleUpRdmaOps`] handle implementing [`ScaleUpRdmaOps`].
    pub fn endpoint(self: &Arc<Self>, rank: CardRank) -> Result<LiveScaleUpRdmaOps, String> {
        if rank.0 >= self.world_size {
            return Err(format!(
                "LiveScaleUpHub endpoint rank {} >= world_size {}",
                rank.0, self.world_size
            ));
        }
        Ok(LiveScaleUpRdmaOps {
            rank,
            hub: Arc::clone(self),
            next_ticket: 1,
            tx_tickets: BTreeMap::new(),
            rx_tickets: BTreeMap::new(),
        })
    }

    /// Aborts all links immediately on sibling fault or shutdown.
    pub fn abort(&self) {
        self.aborted_flag.store(true, Ordering::Release);
        if let Ok(mut g) = self.shared.0.lock() {
            g.aborted = true;
            self.shared.1.notify_all();
        }
        let (reply, rx) = mpsc::sync_channel(1);
        if self.tx.send(HubCommand::Abort { reply }).is_ok() {
            let _ = rx.recv_timeout(Duration::from_secs(5));
        }
    }

    /// Drains and closes the underlying [`ExchangeSession`] cleanly (`AGENTS.md §6.6`).
    /// Idempotent across multiple rank `close()` calls.
    pub fn close(&self) -> Result<(), String> {
        {
            let mut g = self.shared.0.lock().map_err(|_| "LiveScaleUpHub poisoned")?;
            if g.closed {
                return Ok(());
            }
            g.closed = true;
            self.shared.1.notify_all();
        }
        self.aborted_flag.store(true, Ordering::Release);
        let (reply, rx) = mpsc::sync_channel(1);
        let close_res = if self.tx.send(HubCommand::Close { reply }).is_ok() {
            rx.recv()
                .map_err(|_| "LiveScaleUpHub owner thread exited during close".to_string())?
        } else {
            Ok(())
        };
        if let Ok(mut slot) = self.owner_thread.lock() {
            if let Some(handle) = slot.take() {
                let _ = handle.join();
            }
        }
        close_res
    }
}

impl Drop for LiveScaleUpHub {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

fn run_live_owner_thread(
    cfg: LiveRoceConfig,
    uverbs_accessible: usize,
    wtd_firmware_auth: Option<ScaleUpFirmwareAuth>,
    scal_override_json: Option<Vec<u8>>,
    init_tx: mpsc::SyncSender<Result<Vec<ExchangeMemory>, String>>,
    cmd_rx: mpsc::Receiver<HubCommand>,
    shared: Arc<(Mutex<HubSharedState>, Condvar)>,
) {
    let open_res = (|| -> Result<LiveExchangeDriver<LiveSdkExchangeExecutor>, String> {
        gaudium_base::before_a_card()?;
        let exec = LiveSdkExchangeExecutor::open(
            &cfg,
            uverbs_accessible,
            wtd_firmware_auth.as_ref(),
            scal_override_json.as_deref(),
        )?;
        LiveExchangeDriver::new(cfg, exec)
    })();
    match open_res {
        Ok(driver) => {
            let mem = driver.memory().to_vec();
            let _ = init_tx.send(Ok(mem));
            drive_owner_loop(driver, cmd_rx, shared);
        }
        Err(e) => {
            let _ = init_tx.send(Err(e));
        }
    }
}

fn drive_owner_loop<E: ExchangeSessionExecutor>(
    mut driver: LiveExchangeDriver<E>,
    cmd_rx: mpsc::Receiver<HubCommand>,
    shared: Arc<(Mutex<HubSharedState>, Condvar)>,
) {
    while let Ok(cmd) = cmd_rx.recv() {
        match cmd {
            HubCommand::ExecuteBorders {
                transfers,
                use_matrix,
                reply,
            } => {
                let res = driver.execute_borders(&transfers, use_matrix);
                if let Ok(mut g) = shared.0.lock() {
                    g.telemetry = driver.telemetry().clone();
                    if res.is_err() {
                        g.aborted = true;
                        shared.1.notify_all();
                    }
                }
                let _ = reply.send(res);
            }
            HubCommand::WriteSpan {
                card,
                span,
                bytes,
                reply,
            } => {
                let res = driver.write_card_span(card, span, &bytes);
                let _ = reply.send(res);
            }
            HubCommand::ReadSpan { card, span, reply } => {
                let res = driver.read_card_span(card, span);
                let _ = reply.send(res);
            }
            HubCommand::ChecksumSpan { card, span, reply } => {
                let res = driver
                    .read_card_span(card, span)
                    .map(|bytes| payload_checksum(&bytes));
                let _ = reply.send(res);
            }
            HubCommand::Telemetry { reply } => {
                let _ = reply.send(driver.telemetry().clone());
            }
            HubCommand::Abort { reply } => {
                driver.abort();
                let _ = reply.send(());
            }
            HubCommand::Close { reply } => {
                let res = driver.close();
                if let Ok(mut g) = shared.0.lock() {
                    g.telemetry = driver.telemetry().clone();
                }
                let _ = reply.send(res);
                return;
            }
        }
    }
    let _ = driver.close();
}

struct LiveTxTicket {
    cqes: Vec<Cqe>,
    dma_us: f64,
}

struct LiveRxTicket {
    src_rank: CardRank,
    way: TransportKind,
    tag: TransferTag,
    bank: BorderBank,
    dst: CardSpan,
    ports: ([u8; 3], [u8; 3]),
    verify_integrity: bool,
}

/// Per-rank [`ScaleUpRdmaOps`] implementation backed by a live single-process
/// [`LiveScaleUpHub`] (`g2cf_exec::runtime::collective::ExchangeSession`).
pub struct LiveScaleUpRdmaOps {
    rank: CardRank,
    hub: Arc<LiveScaleUpHub>,
    next_ticket: u64,
    tx_tickets: BTreeMap<u64, LiveTxTicket>,
    rx_tickets: BTreeMap<u64, LiveRxTicket>,
}

impl LiveScaleUpRdmaOps {
    pub fn hub(&self) -> &Arc<LiveScaleUpHub> {
        &self.hub
    }
}

/// Reconstructs and validates the contiguous `(src_span, dst_span)` pair from striped WQEs.
fn coalesce_striped_spans(wqes: &[StripedPortWqe]) -> Result<(CardSpan, CardSpan, Vec<Cqe>), String> {
    let first = wqes
        .first()
        .ok_or("post_tx called with empty StripedPortWqe slice")?;
    let mut total_bytes = 0u64;
    let mut cqes = Vec::with_capacity(wqes.len());
    for (i, w) in wqes.iter().enumerate() {
        let dec_tx = TxWqe::decode(w.tx_words)
            .map_err(|e| format!("live TxWqe decode stripe {i}: {e:?}"))?;
        let _ = RxWqe::decode(w.rx_words)
            .map_err(|e| format!("live RxWqe decode stripe {i}: {e:?}"))?;
        if w.local_span.device_addr != first.local_span.device_addr + total_bytes
            || w.remote_span.device_addr != first.remote_span.device_addr + total_bytes
            || w.local_span.buffer_id != first.local_span.buffer_id
            || w.remote_span.buffer_id != first.remote_span.buffer_id
            || u64::from(dec_tx.bytes) != w.local_span.bytes
            || w.local_span.bytes != w.remote_span.bytes
        {
            return Err(format!("non-contiguous striped WQE span at stripe {i}"));
        }
        total_bytes = total_bytes
            .checked_add(w.local_span.bytes)
            .ok_or("striped WQE byte sum overflow")?;
        let cqe = Cqe {
            requester: true,
            qpn: u32::from(w.local_port),
            index: u32::from(dec_tx.index),
            tag: dec_tx.tag,
            bytes: 0,
        };
        let enc = cqe.encode().map_err(|e| format!("encode TX CQE: {e:?}"))?;
        cqes.push(Cqe::decode(enc).map_err(|e| format!("decode TX CQE: {e:?}"))?);
    }
    let src_span = CardSpan::checked_hbm(
        first.local_span.device_addr,
        first.local_span.buffer_id,
        first.local_span.offset,
        total_bytes,
    )?;
    let dst_span = CardSpan::checked_hbm(
        first.remote_span.device_addr,
        first.remote_span.buffer_id,
        first.remote_span.offset,
        total_bytes,
    )?;
    Ok((src_span, dst_span, cqes))
}

impl ScaleUpRdmaOps for LiveScaleUpRdmaOps {
    fn remote_rx_span(
        &self,
        dst_rank: CardRank,
        bank: BorderBank,
        kind: TransferKind,
        bytes: u64,
    ) -> Result<CardSpan, String> {
        let is_step = kind == TransferKind::ForwardResidual;
        let g = self.hub.shared.0.lock().map_err(|_| "LiveScaleUpHub poisoned")?;
        let anchor = g
            .rx_anchors
            .get(&(dst_rank.0, bank.index() as u8, is_step))
            .copied()
            .ok_or_else(|| {
                format!(
                    "LiveScaleUpHub missing remote RX anchor for rank {} bank {} is_step={is_step}",
                    dst_rank.0,
                    bank.index()
                )
            })?;
        if bytes > anchor.bytes {
            return Err(format!(
                "transfer {bytes} B exceeds registered RX anchor capacity {} B on rank {}",
                anchor.bytes, dst_rank.0
            ));
        }
        CardSpan::checked_hbm(anchor.device_addr, anchor.buffer_id, anchor.offset, bytes)
    }

    fn post_tx(
        &mut self,
        dst_rank: CardRank,
        way: TransportKind,
        tag: TransferTag,
        bank: BorderBank,
        wqes: &[StripedPortWqe],
        verify_integrity: bool,
    ) -> Result<u64, String> {
        if self.hub.aborted_flag.load(Ordering::Acquire) {
            return Err(format!("live RoCEv2 rank {} aborted", self.rank.0));
        }
        let (src_span, dst_span, cqes) = coalesce_striped_spans(wqes)?;
        let checksum = if verify_integrity {
            let (reply, rx) = mpsc::sync_channel(1);
            self.hub
                .tx
                .send(HubCommand::ChecksumSpan {
                    card: self.rank.0,
                    span: src_span,
                    reply,
                })
                .map_err(|_| "LiveScaleUpHub closed".to_string())?;
            Some(
                rx.recv()
                    .map_err(|_| "LiveScaleUpHub dropped checksum reply".to_string())??,
            )
        } else {
            None
        };

        let transfer = BorderTransfer {
            src_rank: self.rank,
            dst_rank,
            src_span,
            dst_span,
        };
        let (reply, rx) = mpsc::sync_channel(1);
        self.hub
            .tx
            .send(HubCommand::ExecuteBorders {
                transfers: vec![transfer],
                use_matrix: false,
                reply,
            })
            .map_err(|_| "LiveScaleUpHub owner thread closed".to_string())?;
        let (_report, dma_us) = rx
            .recv()
            .map_err(|_| "LiveScaleUpHub owner thread dropped reply".to_string())??;

        {
            let mut g = self.hub.shared.0.lock().map_err(|_| "LiveScaleUpHub poisoned")?;
            if g.aborted {
                return Err(format!("live RoCEv2 rank {} aborted", self.rank.0));
            }
            g.delivered.insert(
                (self.rank.0, dst_rank.0, tag.step_seq, tag.kind as u16),
                DeliveredHop {
                    tag,
                    way,
                    bank,
                    wqes: wqes.to_vec(),
                    checksum,
                    dma_us,
                },
            );
            self.hub.shared.1.notify_all();
        }

        let ticket = self.next_ticket;
        self.next_ticket += 1;
        self.tx_tickets.insert(ticket, LiveTxTicket { cqes, dma_us });
        Ok(ticket)
    }

    fn poll_or_wait_tx(
        &mut self,
        ticket: u64,
        _blocking: bool,
        _timeout: Duration,
    ) -> Result<Option<(Vec<Cqe>, f64)>, String> {
        let st = self
            .tx_tickets
            .remove(&ticket)
            .ok_or_else(|| format!("unknown live RoCEv2 TX ticket {ticket}"))?;
        Ok(Some((st.cqes, st.dma_us)))
    }

    fn rx_ready(&self, src_rank: CardRank, tag: TransferTag) -> Result<bool, String> {
        let g = self.hub.shared.0.lock().map_err(|_| "LiveScaleUpHub poisoned")?;
        if g.aborted {
            return Err(format!("live RoCEv2 rank {} aborted", self.rank.0));
        }
        Ok(g.delivered
            .contains_key(&(src_rank.0, self.rank.0, tag.step_seq, tag.kind as u16)))
    }

    fn post_rx(
        &mut self,
        src_rank: CardRank,
        way: TransportKind,
        tag: TransferTag,
        bank: BorderBank,
        dst: CardSpan,
        ports: ([u8; 3], [u8; 3]),
        verify_integrity: bool,
    ) -> Result<u64, String> {
        if self.hub.aborted_flag.load(Ordering::Acquire) {
            return Err(format!("live RoCEv2 rank {} aborted", self.rank.0));
        }
        let mem = self
            .hub
            .memory
            .get(self.rank.0)
            .ok_or_else(|| format!("rank {} out of range", self.rank.0))?;
        let _ = checked_exchange_span(dst, mem)?;
        let ticket = self.next_ticket;
        self.next_ticket += 1;
        self.rx_tickets.insert(
            ticket,
            LiveRxTicket {
                src_rank,
                way,
                tag,
                bank,
                dst,
                ports,
                verify_integrity,
            },
        );
        Ok(ticket)
    }

    fn poll_or_wait_rx(
        &mut self,
        ticket: u64,
        blocking: bool,
        timeout: Duration,
    ) -> Result<Option<(Vec<Cqe>, f64)>, String> {
        let (src_rank, key) = {
            let st = self
                .rx_tickets
                .get(&ticket)
                .ok_or_else(|| format!("unknown live RoCEv2 RX ticket {ticket}"))?;
            (
                st.src_rank.0,
                (st.src_rank.0, self.rank.0, st.tag.step_seq, st.tag.kind as u16),
            )
        };
        let deadline = Instant::now() + timeout;
        let hop = {
            let (lock, cv) = &*self.hub.shared;
            let mut g = lock.lock().map_err(|_| "LiveScaleUpHub poisoned")?;
            loop {
                if g.aborted {
                    return Err(format!("live RoCEv2 rank {} RX aborted", self.rank.0));
                }
                if let Some(h) = g.delivered.remove(&key) {
                    break h;
                }
                if !blocking {
                    return Ok(None);
                }
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    return Err(format!(
                        "live RoCEv2 rank {} RX timed out waiting for rank {} seq {}",
                        self.rank.0, src_rank, key.2
                    ));
                }
                let (ng, _) = cv
                    .wait_timeout(g, rem)
                    .map_err(|_| "LiveScaleUpHub condvar poisoned")?;
                g = ng;
            }
        };

        let st = self.rx_tickets.remove(&ticket).unwrap();
        if hop.tag != st.tag || hop.way != st.way || hop.bank != st.bank {
            self.hub.abort();
            return Err(format!(
                "live RoCEv2 rank {} frame mismatch: got tag={:?} way={:?} bank={:?}, expected tag={:?} way={:?} bank={:?}",
                self.rank.0, hop.tag, hop.way, hop.bank, st.tag, st.way, st.bank
            ));
        }

        let mut cqes = Vec::with_capacity(hop.wqes.len());
        let mut rel = 0u64;
        for (i, w) in hop.wqes.iter().enumerate() {
            if w.remote_port != st.ports.0[i] || w.local_port != st.ports.1[i] {
                self.hub.abort();
                return Err(format!(
                    "live RoCEv2 rank {} HLS2 port wiring mismatch on stripe {i}",
                    self.rank.0
                ));
            }
            if w.remote_span.device_addr != st.dst.device_addr + rel
                || w.remote_span.buffer_id != st.dst.buffer_id
                || w.remote_span.offset != st.dst.offset + rel
            {
                self.hub.abort();
                return Err("live RoCEv2 remote HBM target mismatch".into());
            }
            let dec_rx = RxWqe::decode(w.rx_words)
                .map_err(|e| format!("live RxWqe decode stripe {i}: {e:?}"))?;
            rel += u64::from(dec_rx.bytes);
            let cqe = Cqe {
                requester: false,
                qpn: u32::from(w.remote_port),
                index: u32::from(dec_rx.index),
                tag: dec_rx.tag,
                bytes: dec_rx.bytes,
            };
            let enc = cqe.encode().map_err(|e| format!("encode RX CQE: {e:?}"))?;
            cqes.push(Cqe::decode(enc).map_err(|e| format!("decode RX CQE: {e:?}"))?);
        }

        if st.verify_integrity {
            let want = hop.checksum.ok_or_else(|| {
                self.hub.abort();
                "live RoCEv2 sender omitted integrity checksum".to_string()
            })?;
            let (reply, rx) = mpsc::sync_channel(1);
            self.hub
                .tx
                .send(HubCommand::ChecksumSpan {
                    card: self.rank.0,
                    span: st.dst,
                    reply,
                })
                .map_err(|_| "LiveScaleUpHub closed".to_string())?;
            let got = rx
                .recv()
                .map_err(|_| "LiveScaleUpHub dropped RX checksum reply".to_string())??;
            if got != want {
                self.hub.abort();
                return Err(format!(
                    "live RoCEv2 rank {} integrity checksum mismatch seq {}: got {got:#018x}, want {want:#018x}",
                    self.rank.0, st.tag.step_seq
                ));
            }
        }
        Ok(Some((cqes, hop.dma_us)))
    }

    fn abort(&self) {
        self.hub.abort();
    }

    fn close(&mut self) -> Result<(), String> {
        self.tx_tickets.clear();
        self.rx_tickets.clear();
        self.hub.close()
    }
}

#[cfg(test)]
#[path = "live_tests.rs"]
pub(super) mod tests;

//! Inter-card span transport interface and implementations.
//!
//! Moves a checked span of card HBM between two pipeline stages (`CardRank` A -> `CardRank` B)
//! behind one small trait ([`CardTransport`]):
//! 1. [`SingleCardTransport`] (`N = 1`, zero hops; refuses any cross-card call).
//! 2. [`HostMemoryTransport`] (default for `N > 1`): PDMA D2H into a shared host staging slot
//!    (`memfd` / POSIX shared memory across worker processes, or in-process ring for tests),
//!    atomic release/acquire handshake with tag verification, and PDMA H2D into the receiver's
//!    HBM span.
//! 3. Opt-in card-to-card scale-up transports (`NicRawDb`, `NicWtd`) gated behind an explicit
//!    flag that is **off by default** (`allow_network_firmware: false`).
//!
//! # SDK HCCL header audit (Tier B / Tier C)
//!
//! Checked against `/usr/include/habanalabs/hccl.h`, `hccl_types.h`, and
//! `/usr/lib/habanalabs/libhcl.so` (SDK 1.24.2):
//! - `hccl_types.h` depends on `<synapse_api_types.h>` (`hcclUnhandledSynapseError`,
//!   `hcclCommSynDevice`).
//! - `hcclSend` / `hcclRecv` require a Synapse stream handle (`InternalStreamHandle*`).
//! - `libhcl.so` has undefined dynamic symbol dependencies on `libSynapse.so`
//!   (`synDeviceMalloc`, `synDeviceFree`, `synDeviceGetInfoV2`,
//!   `synStreamGetHclStreamHandle`, `synStreamSyncHCLStreamHandle`,
//!   `synStreamGetPhysicalQueueOffset`, `synGenerateApiId`, `hclNotifyFailureV2`).
//! - `g2cf-exec` (`crates/g2cf-exec/src/runtime.rs`) owns `hlthunk` + `scal_init` directly and
//!   fails closed if `libSynapse.so` is present in `/proc/self/maps`.
//!
//! Conclusion: SDK HCCL cannot coexist beside Direct-SCAL in the same opener. Direct card-to-card
//! hops use either [`HostMemoryTransport`] (default) or our clean-room scale-up uverbs transports
//! (`RawDb` UMR `DB_FIFO` / `nic-up-wtd`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

mod async_border;
mod collective_arena;
mod collective_host;
mod roce;
mod shm_ring;
#[cfg(test)]
mod tests;

pub use async_border::{AsyncTransferToken, BorderBank, BorderBankState, BorderBankTracker};
pub use collective_arena::{
    shm_collective_bytes, CardCollective, ExchangeTag, ShmCollectiveArena, StepDecision,
    DEFAULT_COLLECTIVE_TIMEOUT, EXCHANGE_LAYER_NONE, MAX_COLLECTIVE_RANKS,
};
pub use collective_host::HostCollectiveGroup;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub use roce::{
    build_border_exchange_plan, build_pure_exchange_graphs, build_pure_exchange_nodes,
    build_send_recv_matrix_step, build_send_recv_step, checked_exchange_span, run_roce_border_qual,
    verify_joined_scal_override, BorderTransfer, ExchangeSessionExecutor, LiveExchangeDriver,
    LiveExchangeTelemetry, LiveRoceConfig, LiveScaleUpHub, LiveScaleUpRdmaOps,
    LiveSdkExchangeExecutor, RoceBorderQualArgs, RoceQualCaseReport, RoceQualSummary,
    DEFAULT_LIVE_STRIPE_CUTOFF_BYTES, FLASH_BORDER_PAYLOADS, LIVE_SDK_REV,
    MAX_LIVE_EXCHANGE_BYTES, MAX_LIVE_RESIDENT_SLOTS, PINNED_NIC_PROG_CAP, PINNED_NIC_PROG_MAGIC,
    PINNED_NIC_PROG_SHA256, PINNED_NIC_WTD_CAP, PINNED_NIC_WTD_MAGIC, ROCE_BORDER_QUAL_FLAG,
};
#[cfg(test)]
pub use roce::mock::{MockScaleUpFabric, MockScaleUpRdmaOps};
pub use roce::{
    build_striped_wqes, hls2_scale_up_ports, live_scale_up_roce_refusal,
    validate_scale_up_roce_admission, wire_tag_of, RoceDispatchPolicy, RocePreOpenReport,
    RoceWayStats, ScaleUpFirmwareAuth, ScaleUpRdmaOps, ScaleUpRoceTransport, StripedPortWqe,
    HLS2_MAX_MODULES, HLS2_PORTS_PER_PAIR, HLS2_SCALE_OUT_PORTS, NIC_WTD_AUTH_MAGIC,
    NIC_WTD_CAP_LINEAR_RDMA, NIC_WTD_CAP_STRIPED_3PORT, NIC_WTD_MIN_ABI_VERSION,
    NIC_WTD_REQUIRED_CAPS,
};
pub use shm_ring::{
    payload_checksum, shm_ring_bytes, HostMemoryTransport, ShmRingHeader, ShmRingMapping,
    ShmSlotHeader,
};

/// Gaudi 2 HBM aperture base (Tier B: `g2cf_exec::arena`).
pub const HBM_BASE: u64 = 0x1001_6000_0000_0000;
/// First 128 MiB of HBM are strictly forbidden for host/NIC access (hard-reset guard).
pub const HBM_GUARD_BYTES: u64 = 128 << 20;
/// Maximum allowed user HBM aperture (128 GiB window).
pub const HBM_APERTURE_END: u64 = HBM_BASE + (128u64 << 30);

/// Zero-based stage rank in the card chain (`0..world_size`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CardRank(pub usize);

/// A validated byte range in a card's resident HBM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CardSpan {
    /// Device virtual address (must lie strictly above `HBM_BASE + HBM_GUARD_BYTES` when non-mock).
    pub device_addr: u64,
    /// Resident buffer identifier inside the local worker (for `DagSession::download_range`/`upload_range`).
    pub buffer_id: u32,
    /// Byte offset inside that resident buffer.
    pub offset: u64,
    /// Exact transfer byte count (`> 0`).
    pub bytes: u64,
}

impl CardSpan {
    /// Constructs a checked span, rejecting zero length, arithmetic overflow, and any address
    /// touching the protected first 128 MiB of Gaudi 2 HBM.
    // TODO(rusty-bends-overhaul): no CardSpan ever touches [HBM_BASE, HBM_BASE + 128 MiB) or overflows u64.
    pub fn checked_hbm(device_addr: u64, buffer_id: u32, offset: u64, bytes: u64) -> Result<Self, String> {
        if bytes == 0 {
            return Err("CardSpan bytes must be nonzero".into());
        }
        let end = device_addr
            .checked_add(bytes)
            .ok_or("CardSpan device address overflows u64")?;
        if offset.checked_add(bytes).is_none() {
            return Err("CardSpan buffer offset overflows u64".into());
        }
        if device_addr < HBM_BASE + HBM_GUARD_BYTES || end > HBM_APERTURE_END {
            return Err(format!(
                "CardSpan [{device_addr:#x}, {end:#x}) outside safe HBM range [{:#x}, {:#x})",
                HBM_BASE + HBM_GUARD_BYTES,
                HBM_APERTURE_END
            ));
        }
        // TODO(rusty-bends-overhaul): matches the proved Rattle HBM aperture predicate.
        if !gaudium_base::rattle_bounds::checked_hbm(device_addr, offset, bytes) {
            return Err("CardSpan rejected by proved HBM bounds check".into());
        }
        Ok(Self { device_addr, buffer_id, offset, bytes })
    }
}

/// Kind of payload crossing an inter-card border.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum TransferKind {
    /// Forward residual streams `[rows, num_streams, hidden]` BF16 for a decode/verify step.
    ForwardResidual = 1,
    /// Forward residual streams for a wide prefill tile.
    ForwardTile = 2,
    /// Small feedback payload from the last stage back to stage 0 (picked/accepted token IDs).
    FeedbackTokens = 3,
    /// Auxiliary activation tap for a drafter module.
    DrafterTap = 4,
}

impl TransferKind {
    pub fn from_u16(v: u16) -> Option<Self> {
        match v {
            1 => Some(Self::ForwardResidual),
            2 => Some(Self::ForwardTile),
            3 => Some(Self::FeedbackTokens),
            4 => Some(Self::DrafterTap),
            _ => None,
        }
    }
}

/// Pairs one `send` on `src_rank` with the matching `recv` on `dst_rank` so pipelined steps
/// can never mix up borders or lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TransferTag {
    pub step_seq: u64,
    pub lane_mask: u64,
    pub stage_hop: u16,
    pub kind: TransferKind,
}

/// Transport implementation selected for multi-card runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TransportKind {
    /// `N = 1`: single card, zero inter-card hops.
    SingleCard,
    /// Default for `N > 1`: bounce through shared host memory via PDMA D2H + H2D.
    HostMemory,
    /// Opt-in: clean-room host-WQ UMR `DB_FIFO` RDMA over scale-up ports (off by default).
    NicRawDb,
    /// Opt-in: clean-room Stage-5 `nic-up-wtd` firmware RDMA over scale-up ports (off by default).
    NicWtd,
    /// Opt-in: vendor NIC collective firmware / library when measured faster and enabled.
    VendorNicFw,
}

impl TransportKind {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "single" | "none" => Ok(Self::SingleCard),
            "host" | "host-mem" | "host_memory" => Ok(Self::HostMemory),
            "nic-rawdb" | "rawdb" | "raw-db" => Ok(Self::NicRawDb),
            "nic-wtd" | "wtd" => Ok(Self::NicWtd),
            "vendor-nic" | "vendor" => Ok(Self::VendorNicFw),
            other => Err(format!(
                "unknown multi-card transport '{other}' (expected host, nic-rawdb, nic-wtd, or vendor-nic)"
            )),
        }
    }

    pub const fn requires_network_flag(self) -> bool {
        matches!(self, Self::NicRawDb | Self::NicWtd | Self::VendorNicFw)
    }
}

/// Measured dispatch-table entry selecting the fastest qualified exchange backend for a given
/// `(op, payload_bytes, world_size)` without hard-wiring any single transport.
///
/// `HostMemory` always remains available as the default and fallback when NIC firmware is disabled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExchangeDispatchEntry {
    pub op: super::describe::ExchangeOp,
    pub max_payload_bytes: u64,
    pub way: TransportKind,
    /// Measured HL-225 latency in microseconds (Tier A baseline for this payload class).
    pub measured_us: f64,
}

/// Selects the transport way for `(op, payload_bytes, world_size)` from a measured HL-225 table.
///
/// - `world_size <= 1`: always [`TransportKind::SingleCard`].
/// - `!allow_network_firmware`: always [`TransportKind::HostMemory`] (standing rule: NIC ways are
///   opt-in and off by default until vetted).
/// - `allow_network_firmware`: chooses from measured HL-225 baselines:
///   - `Send` (`<= 4 MiB`): `NicRawDb` (12.8 µs @ 34 KiB vs 20.6 µs WTD / 32.4 µs vendor / 48.9 µs host).
///   - `Send` (`> 4 MiB`): `NicWtd` (500.9 µs / 34.5 GB/s @ 17.3 MiB vs 523.1 µs RawDB / 529.8 µs vendor).
///   - Collectives (`AllGather`, `ReduceScatter`, `AllReduce`, `Broadcast`): `NicWtd` once device-fenced
///     collective firmware is available, or `VendorNicFw` / `NicRawDb` according to payload class.
pub fn select_exchange_way(
    op: super::describe::ExchangeOp,
    payload_bytes: u64,
    world_size: usize,
    allow_network_firmware: bool,
) -> TransportKind {
    if world_size <= 1 || op == super::describe::ExchangeOp::None {
        return TransportKind::SingleCard;
    }
    if !allow_network_firmware {
        return TransportKind::HostMemory;
    }
    match op {
        super::describe::ExchangeOp::None => TransportKind::SingleCard,
        super::describe::ExchangeOp::Send => {
            if payload_bytes <= (4 << 20) {
                TransportKind::NicRawDb
            } else {
                TransportKind::NicWtd
            }
        }
        super::describe::ExchangeOp::AllGather
        | super::describe::ExchangeOp::ReduceScatter
        | super::describe::ExchangeOp::AllReduce { .. }
        | super::describe::ExchangeOp::Broadcast => {
            if payload_bytes <= (64 << 10) {
                TransportKind::NicRawDb
            } else {
                TransportKind::NicWtd
            }
        }
    }
}

// ===========================================================================
// Device-fenced card-started collective contract (G2CFirm #175 compatibility)
// ===========================================================================

/// Maximum number of prepared inter-card exchanges inside one launched device program
/// (G2CFirm #175 hardware/firmware contract).
pub const MAX_EXCHANGES_PER_PROGRAM: usize = 512;

/// Maximum number of resident exchange programs registered simultaneously per card
/// (G2CFirm #175 hardware/firmware contract; re-registration is allowed ONLY while idle).
pub const MAX_RESIDENT_PROGRAMS_PER_CARD: usize = 24;

/// One fixed-shape inter-card exchange slot inside a prepared device program.
///
/// Send and receive HBM buffers alternate across two ping-pong copies (`buf_slot` in `0..=1`):
/// buffer copy `c` used by exchange `k` may NOT be rewritten until exchange `k + 1`'s device wait
/// has completed (preventing in-flight RDMA read/write hazards across back-to-back layers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExchangeSlotSpec {
    pub op: super::describe::ExchangeOp,
    /// Payload bytes per participating peer (`0` allowed only when `signal_only == true`).
    pub payload_bytes: u64,
    /// Ping-pong send buffer copy (`0` or `1`).
    pub send_buf_slot: u8,
    /// Ping-pong receive buffer copy (`0` or `1`).
    pub recv_buf_slot: u8,
    /// True for an optional trailing zero-payload completion barrier exchange.
    pub signal_only: bool,
}

/// Validated per-program schedule of device-fenced inter-card exchanges compatible with
/// G2CFirm #175 (and executable verbatim over today's host-memory or RawDB fallback!).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramExchangeSchedule {
    pub world_size: usize,
    pub slots: Vec<ExchangeSlotSpec>,
}

impl ProgramExchangeSchedule {
    /// Builds and validates a fixed-shape exchange schedule for one prepared program.
    ///
    /// Enforces every G2CFirm #175 invariant before registration:
    /// 1. `slots.len() <= MAX_EXCHANGES_PER_PROGRAM` (`512`).
    /// 2. Only symmetric all-peer shapes (`AllGather`, `ReduceScatter`, `AllReduce`, `Broadcast`)
    ///    or `Send` for `world_size == 2`, plus optional final `signal_only` barrier.
    /// 3. Non-signal slots have `payload_bytes > 0`; `signal_only` may appear only as the last slot.
    /// 4. Consecutive non-signal exchanges MUST alternate ping-pong send AND receive buffer copies
    ///    (`slot[k].send_buf_slot != slot[k-1].send_buf_slot` and same for `recv_buf_slot`) so
    ///    buffer `k` is never overwritten before exchange `k + 1`'s wait finishes.
    /// 5. `AllReduce` MUST specify `canonical_order: true` (deterministic card-order sum).
    // TODO(rusty-bends-overhaul): every admitted ProgramExchangeSchedule has <= 512 slots, strict
    // alternating ping-pong send/recv buffers across consecutive exchanges, and canonical sum order.
    pub fn build(world_size: usize, slots: Vec<ExchangeSlotSpec>) -> Result<Self, String> {
        if world_size < 2 || world_size > 8 {
            return Err(format!(
                "ProgramExchangeSchedule requires world_size in 2..=8, got {world_size}"
            ));
        }
        if slots.len() > MAX_EXCHANGES_PER_PROGRAM {
            return Err(format!(
                "ProgramExchangeSchedule has {} exchanges > hardware limit {MAX_EXCHANGES_PER_PROGRAM}",
                slots.len()
            ));
        }
        let mut prev_send: Option<u8> = None;
        let mut prev_recv: Option<u8> = None;
        for (i, s) in slots.iter().enumerate() {
            if s.send_buf_slot > 1 || s.recv_buf_slot > 1 {
                return Err(format!(
                    "exchange slot {i}: ping-pong buffer index must be 0 or 1 (got send={}, recv={})",
                    s.send_buf_slot, s.recv_buf_slot
                ));
            }
            if s.signal_only {
                if i + 1 != slots.len() {
                    return Err(format!(
                        "exchange slot {i}: signal_only exchange is permitted only as the final slot"
                    ));
                }
                if s.payload_bytes != 0 {
                    return Err(format!(
                        "exchange slot {i}: signal_only exchange must have payload_bytes == 0"
                    ));
                }
                continue;
            }
            if s.payload_bytes == 0 {
                return Err(format!(
                    "exchange slot {i}: non-signal exchange requires payload_bytes > 0"
                ));
            }
            match s.op {
                super::describe::ExchangeOp::None => {
                    return Err(format!("exchange slot {i}: ExchangeOp::None is not an exchange"));
                }
                super::describe::ExchangeOp::Send if world_size > 2 => {
                    return Err(format!(
                        "exchange slot {i}: asymmetric P2P Send on world_size={world_size} is not supported by symmetric card-started collective schedules"
                    ));
                }
                super::describe::ExchangeOp::AllReduce { fixed_rank_order: false } => {
                    return Err(format!(
                        "exchange slot {i}: AllReduce in a card-started program must enforce fixed_rank_order=true"
                    ));
                }
                _ => {}
            }
            if let Some(ps) = prev_send {
                if s.send_buf_slot == ps {
                    return Err(format!(
                        "exchange slot {i}: send buffer {} reused without alternating (violates k+1 overwrite rule)",
                        s.send_buf_slot
                    ));
                }
            }
            if let Some(pr) = prev_recv {
                if s.recv_buf_slot == pr {
                    return Err(format!(
                        "exchange slot {i}: recv buffer {} reused without alternating (violates k+1 overwrite rule)",
                        s.recv_buf_slot
                    ));
                }
            }
            prev_send = Some(s.send_buf_slot);
            prev_recv = Some(s.recv_buf_slot);
        }
        Ok(Self { world_size, slots })
    }
}

/// Tracks up to [`MAX_RESIDENT_PROGRAMS_PER_CARD`] (`24`) prepared exchange programs resident on
/// one card and enforces the G2CFirm #175 **idle-only re-registration** rule: no program may be
/// registered, replaced, or unregistered while any exchange program is in flight on the card.
#[derive(Clone, Debug, Default)]
pub struct ResidentExchangeBank {
    resident: BTreeMap<u64, ProgramExchangeSchedule>,
    in_flight: usize,
}

impl ResidentExchangeBank {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.resident.len()
    }

    pub fn is_empty(&self) -> bool {
        self.resident.is_empty()
    }

    pub fn is_idle(&self) -> bool {
        self.in_flight == 0
    }

    pub fn get(&self, program_id: u64) -> Option<&ProgramExchangeSchedule> {
        self.resident.get(&program_id)
    }

    /// Registers or replaces `program_id`. Fails closed if the card is not idle or if inserting a
    /// new ID would exceed [`MAX_RESIDENT_PROGRAMS_PER_CARD`] (`24`).
    // TODO(rusty-bends-overhaul): ResidentExchangeBank never mutates registrations while in_flight > 0
    // and never holds more than MAX_RESIDENT_PROGRAMS_PER_CARD (24) programs simultaneously.
    pub fn register(&mut self, program_id: u64, schedule: ProgramExchangeSchedule) -> Result<(), String> {
        if self.in_flight != 0 {
            return Err(format!(
                "cannot register exchange program {program_id} while {} launch(es) are in flight (re-registration allowed only while idle)",
                self.in_flight
            ));
        }
        if !self.resident.contains_key(&program_id) && self.resident.len() >= MAX_RESIDENT_PROGRAMS_PER_CARD {
            return Err(format!(
                "resident exchange bank full ({}/{MAX_RESIDENT_PROGRAMS_PER_CARD}); unregister an idle program before registering {program_id}",
                self.resident.len()
            ));
        }
        self.resident.insert(program_id, schedule);
        Ok(())
    }

    /// Unregisters `program_id` while idle so another shape can take its slot.
    pub fn unregister(&mut self, program_id: u64) -> Result<Option<ProgramExchangeSchedule>, String> {
        if self.in_flight != 0 {
            return Err(format!(
                "cannot unregister exchange program {program_id} while {} launch(es) are in flight",
                self.in_flight
            ));
        }
        Ok(self.resident.remove(&program_id))
    }

    /// Marks one registered program launch active; caller MUST pair with [`Self::finish_launch`].
    pub fn begin_launch(&mut self, program_id: u64) -> Result<&ProgramExchangeSchedule, String> {
        if !self.resident.contains_key(&program_id) {
            return Err(format!("exchange program {program_id} is not registered"));
        }
        self.in_flight += 1;
        Ok(&self.resident[&program_id])
    }

    /// Marks one launched program drained and completed.
    pub fn finish_launch(&mut self) -> Result<(), String> {
        if self.in_flight == 0 {
            return Err("finish_launch called with zero in-flight exchange programs".into());
        }
        self.in_flight -= 1;
        Ok(())
    }
}

/// Configuration for inter-card transport selection. Network firmware stays OFF by default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransportConfig {
    pub kind: TransportKind,
    /// Explicit opt-in required before `NicRawDb` or `NicWtd` may be activated. Defaults to `false`.
    pub allow_network_firmware: bool,
    /// Switchable per-transfer 64-bit payload integrity check verified on receive (fails closed
    /// and aborts the cluster on any single-bit mismatch). Defaults to `false` for zero overhead.
    pub verify_integrity: bool,
    /// Bounded timeout for every send/recv wait so no worker hangs if a peer fails.
    pub timeout: Duration,
    /// Max payload bytes per host staging slot (must cover the widest prompt tile).
    pub max_slot_bytes: usize,
    /// Number of ring slots per directed link (2 = double-buffered pipeline overlap).
    pub ring_slots: usize,
}

impl Default for TransportConfig {
    fn default() -> Self {
        Self {
            kind: TransportKind::HostMemory,
            allow_network_firmware: false,
            verify_integrity: false,
            timeout: Duration::from_secs(30),
            max_slot_bytes: 32 << 20, // 32 MiB covers 512-row Flash tiles (~17.3 MiB) with headroom
            ring_slots: 2,
        }
    }
}

impl TransportConfig {
    /// Validates selection before opening any card. Fails closed if network firmware is requested
    /// without the explicit opt-in flag.
    // TODO(rusty-bends-overhaul): network firmware transports are admitted iff allow_network_firmware is true.
    pub fn validate(&self, world_size: usize) -> Result<TransportKind, String> {
        if world_size == 0 {
            return Err("transport world_size must be >= 1".into());
        }
        if world_size == 1 {
            return Ok(TransportKind::SingleCard);
        }
        if self.kind == TransportKind::SingleCard {
            return Err(format!(
                "SingleCard transport cannot be used with {world_size} cards"
            ));
        }
        if self.kind.requires_network_flag() && !self.allow_network_firmware {
            return Err(format!(
                "transport {:?} is opt-in and off by default; enable explicit network-firmware opt-in before opening cards",
                self.kind
            ));
        }
        if self.timeout.is_zero() {
            return Err("transport timeout must be nonzero".into());
        }
        if self.kind == TransportKind::HostMemory && (self.max_slot_bytes == 0 || self.ring_slots == 0) {
            return Err("host-memory transport requires nonzero max_slot_bytes and ring_slots".into());
        }
        Ok(self.kind)
    }
}

/// Measured timing for one completed inter-card transfer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HopTiming {
    pub bytes: u64,
    /// Total wall time from send/recv entry to completion, in microseconds.
    pub elapsed_us: f64,
    /// Card DMA portion (D2H on sender, H2D on receiver), in microseconds.
    pub dma_us: f64,
}

/// Small transport interface implemented by every inter-card backend.
pub trait CardTransport {
    fn kind(&self) -> TransportKind;
    fn rank(&self) -> CardRank;
    fn world_size(&self) -> usize;

    /// Copies `src` from this card's HBM to `dst_rank`, paired by `tag`.
    fn send(&mut self, dst_rank: CardRank, src: CardSpan, tag: TransferTag) -> Result<HopTiming, String>;

    /// Copies incoming bytes from `src_rank` into `dst` on this card's HBM, paired by `tag`.
    fn recv(&mut self, src_rank: CardRank, dst: CardSpan, tag: TransferTag) -> Result<HopTiming, String>;

    /// Whether [`Self::recv`] for `tag` would return without waiting for the peer. A worker with
    /// two kinds of work asks this before it commits to one. `Err` when the link is aborted.
    fn ready(&self, _src_rank: CardRank, _tag: TransferTag) -> Result<bool, String> {
        Ok(true)
    }

    /// Returns `true` iff this transport supports non-blocking `begin_send`/`finish_send` and
    /// `begin_recv`/`finish_recv` overlap across double-buffered border banks (`border_buffers = 2`).
    fn supports_async_borders(&self) -> bool {
        false
    }

    /// Returns `true` iff pre-posting `begin_recv` for the next tile while the current tile
    /// computes cannot race with interleaved writing steps (always true on `ScaleUpRoceTransport`
    /// and on `HostMemoryTransport` with dedicated step rings).
    fn supports_tile_rx_prefetch(&self) -> bool {
        self.supports_async_borders()
    }

    /// Selects the concrete transport way (`HostMemory`, `NicRawDb`, `NicWtd`) for a `Send` hop
    /// of `payload_bytes`.
    fn select_send_way(&self, _payload_bytes: u64) -> Result<TransportKind, String> {
        Ok(self.kind())
    }

    /// Number of currently in-flight async transfers owned by this transport (`0` when drained).
    fn inflight_count(&self) -> usize {
        0
    }

    /// Initiates a non-blocking send from local HBM `src` (border bank `bank`) to `dst_rank`.
    /// Caller MUST keep `bank` untouched until [`Self::finish_send`] completes.
    fn begin_send(
        &mut self,
        _dst_rank: CardRank,
        _src: CardSpan,
        _tag: TransferTag,
        _bank: BorderBank,
    ) -> Result<AsyncTransferToken, String> {
        Err(format!("{:?} transport does not support async begin_send", self.kind()))
    }

    /// Waits for an in-flight async send initiated by [`Self::begin_send`] and releases its bank.
    fn finish_send(&mut self, _token: AsyncTransferToken) -> Result<HopTiming, String> {
        Err(format!("{:?} transport does not support async finish_send", self.kind()))
    }

    /// Initiates a non-blocking receive from `src_rank` into local HBM `dst` (border bank `bank`).
    /// Caller MUST NOT read `bank` until [`Self::finish_recv`] completes.
    fn begin_recv(
        &mut self,
        _src_rank: CardRank,
        _dst: CardSpan,
        _tag: TransferTag,
        _bank: BorderBank,
    ) -> Result<AsyncTransferToken, String> {
        Err(format!("{:?} transport does not support async begin_recv", self.kind()))
    }

    /// Waits for an in-flight async receive initiated by [`Self::begin_recv`] to land in `dst`.
    fn finish_recv(&mut self, _token: AsyncTransferToken) -> Result<HopTiming, String> {
        Err(format!("{:?} transport does not support async finish_recv", self.kind()))
    }

    /// Non-blocking completion check for an in-flight async transfer token.
    fn poll_transfer(&mut self, _token: AsyncTransferToken) -> Result<bool, String> {
        Err(format!("{:?} transport does not support async poll_transfer", self.kind()))
    }

    /// Unblocks any waiting `send`/`recv` immediately when a sibling worker fails or shuts down.
    fn abort(&self);

    /// Drains all in-flight transfers and releases transport resources cleanly before device close.
    fn close(&mut self) -> Result<(), String>;
}

/// `N = 1` transport: zero hops, rejects any accidental cross-card transfer.
pub struct SingleCardTransport {
    aborted: AtomicBool,
}

impl SingleCardTransport {
    pub fn new() -> Self {
        Self { aborted: AtomicBool::new(false) }
    }
}

impl Default for SingleCardTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl CardTransport for SingleCardTransport {
    fn kind(&self) -> TransportKind {
        TransportKind::SingleCard
    }
    fn rank(&self) -> CardRank {
        CardRank(0)
    }
    fn world_size(&self) -> usize {
        1
    }
    fn send(&mut self, dst_rank: CardRank, _src: CardSpan, _tag: TransferTag) -> Result<HopTiming, String> {
        Err(format!("SingleCardTransport cannot send to rank {}", dst_rank.0))
    }
    fn recv(&mut self, src_rank: CardRank, _dst: CardSpan, _tag: TransferTag) -> Result<HopTiming, String> {
        Err(format!("SingleCardTransport cannot recv from rank {}", src_rank.0))
    }
    fn abort(&self) {
        self.aborted.store(true, Ordering::Release);
    }
    fn close(&mut self) -> Result<(), String> {
        Ok(())
    }
}

/// Abstracts card-local D2H and H2D memory copies for [`HostMemoryTransport`].
///
/// On a live Direct card, this delegates to `DagSession::download_range` / `upload_range`
/// (PDMA). In host unit tests, [`MockCardMemory`] backs it with plain `Vec<u8>` buffers.
pub trait CardMemoryIo {
    /// Copies `src.bytes` from card HBM `src` into `dst_host` (D2H).
    fn read_from_card(&mut self, src: CardSpan, dst_host: &mut [u8]) -> Result<(), String>;

    /// Copies `src_host` (`dst.bytes`) into card HBM `dst` (H2D).
    fn write_to_card(&mut self, dst: CardSpan, src_host: &[u8]) -> Result<(), String>;
}

/// In-memory card buffer simulator for host unit tests of [`HostMemoryTransport`].
#[cfg(test)]
#[derive(Default)]
pub struct MockCardMemory {
    pub buffers: BTreeMap<u32, Vec<u8>>,
}

#[cfg(test)]
impl CardMemoryIo for MockCardMemory {
    fn read_from_card(&mut self, src: CardSpan, dst_host: &mut [u8]) -> Result<(), String> {
        let buf = self
            .buffers
            .get(&src.buffer_id)
            .ok_or_else(|| format!("mock card missing buffer {}", src.buffer_id))?;
        let start = src.offset as usize;
        let end = start
            .checked_add(src.bytes as usize)
            .ok_or("mock read overflow")?;
        if end > buf.len() || dst_host.len() != src.bytes as usize {
            return Err("mock card read out of bounds".into());
        }
        dst_host.copy_from_slice(&buf[start..end]);
        Ok(())
    }

    fn write_to_card(&mut self, dst: CardSpan, src_host: &[u8]) -> Result<(), String> {
        let buf = self
            .buffers
            .get_mut(&dst.buffer_id)
            .ok_or_else(|| format!("mock card missing buffer {}", dst.buffer_id))?;
        let start = dst.offset as usize;
        let end = start
            .checked_add(dst.bytes as usize)
            .ok_or("mock write overflow")?;
        if end > buf.len() || src_host.len() != dst.bytes as usize {
            return Err("mock card write out of bounds".into());
        }
        buf[start..end].copy_from_slice(src_host);
        Ok(())
    }
}

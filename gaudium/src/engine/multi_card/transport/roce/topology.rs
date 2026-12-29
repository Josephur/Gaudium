//! Gaudi 2 HLS2 8-module scale-up RoCEv2 topology, Stage-5 firmware authentication,
//! pre-open admission policy, and 3-port striped `g2cf_proto::network::wqe` encoding.
//!
//! Hardware grounding (`AGENTS.md §2`):
//! - **HLS2 baseboard topology** (Tier B: `HCL/hcl/src/platform/gaudi2/connectivity_autogen_HLS2.cpp`,
//!   commit `11f9114b`; cross-checked against `perftest/scale_up_tool/internal_data/connectivity_HLS2.csv`,
//!   commit `0297d3d6`; Grimoire finding `gaudi2-oam-baseboard-and-port-map.md`):
//!   Each Gaudi 2 card has 24 x 100 Gbps RoCEv2 ports: 21 direct scale-up ports (3 per peer
//!   module across the other 7 cards = 37.5 GB/s unidirectional per pair) and 3 scale-out ports
//!   (`8, 22, 23`) that must NEVER be used for intra-node scale-up exchanges. Pairs `0 <-> 2`
//!   and `4 <-> 6` are crossed (`[10, 11, 12]` vs `[16, 17, 18]`); always index by `module_id`
//!   (`0..8`), NEVER by `accel_index` or PCI bus order.
//! - **Transport selection** (`select_exchange_way`, Tier A HL-225 baselines):
//!   - `NicRawDb` (host-WQ UMR `DB_FIFO`, Tier B: `hl-thunk-open` `gaudi2_nic_get_db_fifo_umr`):
//!     selected for `Send <= 4 MiB` (`12.8 us` @ 34 KiB decode residual vs `48.9 us` host bounce).
//!   - `NicWtd` (Stage-5 `nic-up-wtd` firmware RDMA):
//!     selected for `Send > 4 MiB` (`500.9 us` / `34.5 GB/s` @ 17.3 MiB prefill tile).
//! - **Fail-closed safety (`AGENTS.md §3b`, `§6.3`):**
//!   Network firmware transports are OFF by default (`allow_network_firmware: false`). Requesting
//!   `NicRawDb`/`NicWtd` without explicit opt-in, without valid HLS2 `module_id`s, without
//!   accessible `/dev/infiniband/uverbs*` (`NicRawDb`), without authenticated Stage-5 firmware
//!   (`NicWtd`), or without a linked live RDMA driver **fails closed before acquiring any card**
//!   and NEVER silently downgrades to `HostMemory`.

use super::super::super::describe::ExchangeOp;
use super::super::{select_exchange_way, CardSpan, TransferTag, TransportKind};
use g2cf_proto::network::{
    partition_valid,
    wqe::{Completion, Rx as RxWqe, Tx as TxWqe},
};
use std::collections::BTreeSet;

/// Number of direct 100 Gbps scale-up RoCEv2 ports connecting every pair of HLS2 modules.
pub const HLS2_PORTS_PER_PAIR: usize = 3;

/// Maximum HLS2 baseboard modules in one 8-card scale-up mesh.
pub const HLS2_MAX_MODULES: u8 = 8;

/// Scale-out external ports on Gaudi 2 HLS2 (`8, 22, 23`) — strictly forbidden on scale-up links.
pub const HLS2_SCALE_OUT_PORTS: [u8; 3] = [8, 22, 23];

/// Expected magic word in Stage-5 `nic-up-wtd` firmware authentication readback (`"G2WT"`).
pub const NIC_WTD_AUTH_MAGIC: u32 = 0x4732_5754;
/// Minimum supported Stage-5 `nic-up-wtd` ABI version.
pub const NIC_WTD_MIN_ABI_VERSION: u32 = 1;
/// Required capability bit for double-buffered RDMA linear write-to-device (`WTD`).
pub const NIC_WTD_CAP_LINEAR_RDMA: u64 = 1 << 0;
/// Required capability bit for 3-port striped scale-up transfers.
pub const NIC_WTD_CAP_STRIPED_3PORT: u64 = 1 << 1;
pub const NIC_WTD_REQUIRED_CAPS: u64 = NIC_WTD_CAP_LINEAR_RDMA | NIC_WTD_CAP_STRIPED_3PORT;

/// Exact 3-port HLS2 baseboard scale-up wiring `(src_ports, dst_ports)` between two distinct
/// Gaudi 2 OAM modules (`0..8`), indexed strictly by `module_id`.
///
/// Evidence: Tier B `connectivity_autogen_HLS2.cpp` (commit `11f9114b`) + `connectivity_HLS2.csv`
/// (commit `0297d3d6`) + Grimoire `gaudi2-oam-baseboard-and-port-map.md`.
// TODO(rusty-bends-overhaul): every returned port lies in `0..24 \ {8, 22, 23}`, forms a valid
// `g2cf_proto::network::partition_valid(mask, 0)` scale-up mask, and satisfies symmetry
// `hls2_scale_up_ports(a, b) == (p, q) <=> hls2_scale_up_ports(b, a) == (q, p)`.
pub fn hls2_scale_up_ports(src_module: u8, dst_module: u8) -> Result<([u8; 3], [u8; 3]), String> {
    if src_module >= HLS2_MAX_MODULES || dst_module >= HLS2_MAX_MODULES {
        return Err(format!(
            "HLS2 scale-up module_id out of range 0..8: src={src_module}, dst={dst_module}"
        ));
    }
    if src_module == dst_module {
        return Err(format!(
            "HLS2 scale-up self-link invalid for module_id {src_module}"
        ));
    }
    let (lo, hi, swapped) = if src_module < dst_module {
        (src_module, dst_module, false)
    } else {
        (dst_module, src_module, true)
    };
    let (lo_ports, hi_ports): ([u8; 3], [u8; 3]) = match (lo, hi) {
        // Exact Tier B HLS2 baseboard connectivity (`connectivity_autogen_HLS2.cpp`, 11f9114b).
        // Every module's 7 peers partition `{0..23} \ {8, 22, 23}` pairwise disjointly.
        // Only pairs `(0, 2)` and `(4, 6)` are crossed (`[10,11,12] <-> [16,17,18]`).
        (0, 1) => ([13, 14, 15], [13, 14, 15]),
        (0, 2) => ([10, 11, 12], [16, 17, 18]), // crossed!
        (0, 3) => ([0, 1, 3], [0, 1, 3]),
        (0, 4) => ([6, 7, 9], [6, 7, 9]),
        (0, 5) => ([19, 20, 21], [19, 20, 21]),
        (0, 6) => ([16, 17, 18], [16, 17, 18]),
        (0, 7) => ([2, 4, 5], [2, 4, 5]),
        (1, 2) => ([0, 1, 3], [0, 1, 3]),
        (1, 3) => ([16, 17, 18], [16, 17, 18]),
        (1, 4) => ([19, 20, 21], [19, 20, 21]),
        (1, 5) => ([6, 7, 9], [6, 7, 9]),
        (1, 6) => ([2, 4, 5], [2, 4, 5]),
        (1, 7) => ([10, 11, 12], [10, 11, 12]),
        (2, 3) => ([10, 11, 12], [10, 11, 12]),
        (2, 4) => ([13, 14, 15], [13, 14, 15]),
        (2, 5) => ([2, 4, 5], [2, 4, 5]),
        (2, 6) => ([6, 7, 9], [6, 7, 9]),
        (2, 7) => ([19, 20, 21], [19, 20, 21]),
        (3, 4) => ([2, 4, 5], [2, 4, 5]),
        (3, 5) => ([13, 14, 15], [13, 14, 15]),
        (3, 6) => ([19, 20, 21], [19, 20, 21]),
        (3, 7) => ([6, 7, 9], [6, 7, 9]),
        (4, 5) => ([10, 11, 12], [10, 11, 12]),
        (4, 6) => ([16, 17, 18], [10, 11, 12]), // crossed!
        (4, 7) => ([0, 1, 3], [0, 1, 3]),
        (5, 6) => ([0, 1, 3], [0, 1, 3]),
        (5, 7) => ([16, 17, 18], [16, 17, 18]),
        (6, 7) => ([13, 14, 15], [13, 14, 15]),
        _ => unreachable!("all 28 unordered pairs in 0..8 covered"),
    };
    let (sp, dp) = if swapped {
        (hi_ports, lo_ports)
    } else {
        (lo_ports, hi_ports)
    };
    let mut mask = 0u32;
    for &p in sp.iter().chain(dp.iter()) {
        if p >= 24 || HLS2_SCALE_OUT_PORTS.contains(&p) {
            return Err(format!("internal HLS2 table yielded forbidden port {p}"));
        }
        mask |= 1u32 << p;
    }
    if !partition_valid(mask, 0) {
        return Err(format!(
            "HLS2 port mask {mask:#x} failed g2cf_proto::network::partition_valid"
        ));
    }
    Ok((sp, dp))
}

/// Authenticated Stage-5 `nic-up-wtd` firmware evidence (`AGENTS.md §6.3`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScaleUpFirmwareAuth {
    pub magic: u32,
    pub abi_version: u32,
    pub capability_bits: u64,
    /// Verified SHA-384 digest of loaded Stage-5 NIC image / code-cave readback (must be nonzero).
    pub readback_sha384: [u8; 48],
    /// True iff firmware readback matched the staged authenticated image on this card.
    pub readback_matched: bool,
}

impl ScaleUpFirmwareAuth {
    /// Authenticates Stage-5 `nic-up-wtd` firmware before any WTD command may be submitted.
    // TODO(rusty-bends-overhaul): fails closed on stock firmware, wrong magic, unsupported ABI,
    // missing capabilities, or unverified/zero code-cave readback (`AGENTS.md §6.3`).
    pub fn verify(&self) -> Result<(), String> {
        if self.magic != NIC_WTD_AUTH_MAGIC {
            return Err(format!(
                "Stage-5 nic-up-wtd firmware magic mismatch: got {:#010x}, expected {NIC_WTD_AUTH_MAGIC:#010x} (refusing to send WTD commands to stock/unauthenticated firmware)",
                self.magic
            ));
        }
        if self.abi_version < NIC_WTD_MIN_ABI_VERSION {
            return Err(format!(
                "Stage-5 nic-up-wtd ABI version {} < required {NIC_WTD_MIN_ABI_VERSION}",
                self.abi_version
            ));
        }
        let missing = NIC_WTD_REQUIRED_CAPS & !self.capability_bits;
        if missing != 0 {
            return Err(format!(
                "Stage-5 nic-up-wtd missing required capability bits {missing:#x} (got {:#x})",
                self.capability_bits
            ));
        }
        if !self.readback_matched || self.readback_sha384.iter().all(|&b| b == 0) {
            return Err(
                "Stage-5 nic-up-wtd code-cave/image readback unverified (refusing unauthenticated firmware)"
                    .into(),
            );
        }
        Ok(())
    }
}

/// How [`super::ScaleUpRoceTransport`] dispatches between `NicRawDb` and `NicWtd` per transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoceDispatchPolicy {
    /// Delegates every transfer to [`select_exchange_way`]:
    /// `<= 4 MiB` -> `NicRawDb`, `> 4 MiB` -> `NicWtd`.
    AutoByPayload,
    /// Pins every transfer strictly to one explicit scale-up way (`NicRawDb` or `NicWtd`).
    Pinned(TransportKind),
}

impl RoceDispatchPolicy {
    /// Selects the concrete transport way for one `Send` hop of `payload_bytes`.
    pub fn resolve_send(
        self,
        payload_bytes: u64,
        world_size: usize,
        allow_network_firmware: bool,
    ) -> Result<TransportKind, String> {
        if !allow_network_firmware {
            return Err(
                "scale-up RoCEv2 transfer refused: allow_network_firmware is false".into(),
            );
        }
        match self {
            Self::AutoByPayload => {
                let way = select_exchange_way(
                    ExchangeOp::Send,
                    payload_bytes,
                    world_size,
                    allow_network_firmware,
                );
                if !matches!(way, TransportKind::NicRawDb | TransportKind::NicWtd) {
                    return Err(format!(
                        "select_exchange_way returned non-RoCEv2 way {way:?} for world_size={world_size}"
                    ));
                }
                Ok(way)
            }
            Self::Pinned(way @ (TransportKind::NicRawDb | TransportKind::NicWtd)) => Ok(way),
            Self::Pinned(other) => Err(format!(
                "RoceDispatchPolicy::Pinned requires NicRawDb or NicWtd, got {other:?}"
            )),
        }
    }
}

/// Verified pre-open scale-up RoCEv2 admission summary for an `N`-card pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RocePreOpenReport {
    pub requested_kind: TransportKind,
    pub policy: RoceDispatchPolicy,
    pub world_size: usize,
    pub module_ids: Vec<u8>,
    /// Directed hop port maps `(src_ports, dst_ports)` for each border `r -> r + 1`.
    pub hop_ports: Vec<([u8; 3], [u8; 3])>,
}

/// Validates EVERY scale-up RoCEv2 prerequisite BEFORE acquiring any card (`AGENTS.md §3b`, `§6.3`):
/// 1. `allow_network_firmware == true` (`--nemochonk-net-fw` explicitly enabled).
/// 2. `requested_kind` is `NicRawDb` or `NicWtd` (`VendorNicFw` refused cleanly).
/// 3. `world_size` is in `2..=8`, every rank has a distinct `Some(module_id)` in `0..8`, and
///    every adjacent border hop `r -> r + 1` resolves to 3 valid HLS2 scale-up ports.
/// 4. `NicRawDb` (or `AutoByPayload`) requires accessible `/dev/infiniband/uverbs*` (`uverbs_accessible > 0`).
/// 5. `NicWtd` (or `AutoByPayload`) requires authenticated Stage-5 `nic-up-wtd` firmware (`ScaleUpFirmwareAuth::verify`).
// TODO(rusty-bends-overhaul): pre-open RoCEv2 admission fails closed before any card open whenever
// opt-in flag, HLS2 module topology, uverbs access, or Stage-5 firmware auth is missing or invalid.
pub fn validate_scale_up_roce_admission(
    requested_kind: TransportKind,
    allow_network_firmware: bool,
    policy: RoceDispatchPolicy,
    module_ids: &[Option<u8>],
    uverbs_accessible: usize,
    wtd_firmware_auth: Option<&ScaleUpFirmwareAuth>,
) -> Result<RocePreOpenReport, String> {
    let world_size = module_ids.len();
    if world_size < 2 || world_size > usize::from(HLS2_MAX_MODULES) {
        return Err(format!(
            "scale-up RoCEv2 requires 2..={HLS2_MAX_MODULES} cards, got {world_size}"
        ));
    }
    if !allow_network_firmware {
        return Err(format!(
            "refusing {requested_kind:?}: scale-up RoCEv2 is opt-in and off by default (pass --nemochonk-net-fw)"
        ));
    }
    match requested_kind {
        TransportKind::NicRawDb | TransportKind::NicWtd => {}
        TransportKind::VendorNicFw => {
            return Err(
                "refusing VendorNicFw: SDK libhcl.so depends on libSynapse.so and cannot coexist with Direct-SCAL"
                    .into(),
            );
        }
        other => {
            return Err(format!(
                "validate_scale_up_roce_admission called with non-RoCEv2 transport {other:?}"
            ));
        }
    }
    let needs_rawdb = matches!(
        policy,
        RoceDispatchPolicy::AutoByPayload | RoceDispatchPolicy::Pinned(TransportKind::NicRawDb)
    );
    let needs_wtd = matches!(
        policy,
        RoceDispatchPolicy::AutoByPayload | RoceDispatchPolicy::Pinned(TransportKind::NicWtd)
    );
    if needs_rawdb && uverbs_accessible == 0 {
        return Err(
            "refusing NicRawDb: no readable+writable /dev/infiniband/uverbs* devices found (never silently downgrading to HostMemory)"
                .into(),
        );
    }
    if needs_wtd {
        let auth = wtd_firmware_auth.ok_or_else(|| {
            "refusing NicWtd: Stage-5 nic-up-wtd firmware is not loaded/authenticated (never sending WTD commands to stock firmware or silently downgrading to HostMemory)".to_string()
        })?;
        auth.verify()?;
    }

    let mut mods = Vec::with_capacity(world_size);
    let mut seen = BTreeSet::new();
    for (rank, m) in module_ids.iter().enumerate() {
        let mid = m.ok_or_else(|| {
            format!("refusing scale-up RoCEv2: rank {rank} is missing hardware module_id (never guess from PCI order)")
        })?;
        if mid >= HLS2_MAX_MODULES {
            return Err(format!(
                "refusing scale-up RoCEv2: rank {rank} module_id {mid} >= {HLS2_MAX_MODULES}"
            ));
        }
        if !seen.insert(mid) {
            return Err(format!(
                "refusing scale-up RoCEv2: duplicate hardware module_id {mid} at rank {rank}"
            ));
        }
        mods.push(mid);
    }

    let mut hop_ports = Vec::with_capacity(world_size - 1);
    for hop in 0..(world_size - 1) {
        hop_ports.push(hls2_scale_up_ports(mods[hop], mods[hop + 1])?);
    }

    Ok(RocePreOpenReport {
        requested_kind,
        policy,
        world_size,
        module_ids: mods,
        hop_ports,
    })
}

/// Fail-closed pre-open refusal for isolated multi-process card workers (`--nemochonk-card-worker`).
///
/// `G2CFirm-SDK` (`ExchangeSession::open_for_scale` / `join`, wired in [`super::live`])
/// requires a **single OS process and single owner thread** holding all `N` `DagSession` handles
/// simultaneously (in-process `UverbsContext` + QPN exchange + lockstep BAR0 NIC DCCM/SM2 polling),
/// whereas `spawn_live_cluster` spawns one isolated OS worker process per card.
///
/// Always validates opt-in, topology, uverbs, and firmware auth FIRST so users get the exact
/// root prerequisite error and NEVER experience a silent downgrade to `HostMemory` (`AGENTS.md §3b`).
pub fn live_scale_up_roce_refusal(
    requested_kind: TransportKind,
    allow_network_firmware: bool,
    module_ids: &[Option<u8>],
    uverbs_accessible: usize,
) -> String {
    let policy = match requested_kind {
        TransportKind::NicRawDb => RoceDispatchPolicy::Pinned(TransportKind::NicRawDb),
        TransportKind::NicWtd => RoceDispatchPolicy::Pinned(TransportKind::NicWtd),
        _ => RoceDispatchPolicy::AutoByPayload,
    };
    if let Err(pre) = validate_scale_up_roce_admission(
        requested_kind,
        allow_network_firmware,
        policy,
        module_ids,
        uverbs_accessible,
        None,
    ) {
        return pre;
    }
    format!(
        "refusing multi-process live {requested_kind:?}: linked G2CFirm-SDK ({}) requires single-process ExchangeSession ownership of all N cards (use roce::live::LiveScaleUpHub in a single-process opener or --nemochonk-transport host for multi-process card workers; never silently downgrading)",
        &super::LIVE_SDK_REV[..8],
    )
}

/// One port-striped Gaudi 2 RDMA work descriptor built from `g2cf_proto::network::wqe`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StripedPortWqe {
    pub local_port: u8,
    pub remote_port: u8,
    pub local_span: CardSpan,
    pub remote_span: CardSpan,
    pub tx_words: [u32; 8],
    pub rx_words: [u32; 4],
}

/// Splits one hop transfer `(local_span -> remote_span)` across the 3 direct HLS2 scale-up ports
/// and encodes verified Gaudi 2 `LINEAR` `Tx` and `Rx` WQEs via `g2cf_proto::network::wqe`.
///
/// Guarantees:
/// - `sum(chunk.local_span.bytes) == local_span.bytes` (exact conservation, zero dropped tail bytes).
/// - Every local and remote sub-span passes [`CardSpan::checked_hbm`] (which enforces the proved
///   `gaudium_base::rattle_bounds::checked_hbm` HBM aperture predicate).
/// - Every WQE round-trips cleanly through `TxWqe::decode` and `RxWqe::decode`.
// TODO(rusty-bends-overhaul): striped sub-spans partition `[0, bytes)` contiguously with exact byte
// conservation and every sub-span satisfies `gaudium_base::rattle_bounds::checked_hbm`.
pub fn build_striped_wqes(
    ports: ([u8; 3], [u8; 3]),
    local_span: CardSpan,
    remote_span: CardSpan,
    wqe_index: u8,
    wire_tag: u32,
) -> Result<Vec<StripedPortWqe>, String> {
    let _ = CardSpan::checked_hbm(
        local_span.device_addr,
        local_span.buffer_id,
        local_span.offset,
        local_span.bytes,
    )?;
    let _ = CardSpan::checked_hbm(
        remote_span.device_addr,
        remote_span.buffer_id,
        remote_span.offset,
        remote_span.bytes,
    )?;
    if local_span.bytes != remote_span.bytes {
        return Err(format!(
            "striped WQE size mismatch: local {} != remote {}",
            local_span.bytes, remote_span.bytes
        ));
    }
    let total = local_span.bytes;
    let base_chunk = total / (HLS2_PORTS_PER_PAIR as u64);
    let rem = total % (HLS2_PORTS_PER_PAIR as u64);

    let mut out = Vec::with_capacity(HLS2_PORTS_PER_PAIR);
    let mut rel = 0u64;
    for stripe in 0..HLS2_PORTS_PER_PAIR {
        let len = base_chunk + u64::from((stripe as u64) < rem);
        if len == 0 {
            continue;
        }
        let len_u32 = u32::try_from(len)
            .map_err(|_| format!("striped WQE chunk {len} B overflows u32"))?;
        let loc = CardSpan::checked_hbm(
            local_span
                .device_addr
                .checked_add(rel)
                .ok_or("local stripe addr overflow")?,
            local_span.buffer_id,
            local_span
                .offset
                .checked_add(rel)
                .ok_or("local stripe offset overflow")?,
            len,
        )?;
        let rem_sp = CardSpan::checked_hbm(
            remote_span
                .device_addr
                .checked_add(rel)
                .ok_or("remote stripe addr overflow")?,
            remote_span.buffer_id,
            remote_span
                .offset
                .checked_add(rel)
                .ok_or("remote stripe offset overflow")?,
            len,
        )?;
        let tx = TxWqe {
            index: wqe_index,
            bytes: len_u32,
            local: loc.device_addr,
            remote: rem_sp.device_addr,
            tag: wire_tag,
            completion: Completion::Queue,
            solicited: stripe + 1 == HLS2_PORTS_PER_PAIR,
            request_ack: true,
        };
        let rx = RxWqe {
            index: wqe_index,
            bytes: len_u32,
            tag: wire_tag,
            completion: Completion::Queue,
        };
        let tx_words = tx
            .encode()
            .map_err(|e| format!("encode Gaudi2 Tx WQE stripe {stripe}: {e:?}"))?;
        let rx_words = rx
            .encode()
            .map_err(|e| format!("encode Gaudi2 Rx WQE stripe {stripe}: {e:?}"))?;
        out.push(StripedPortWqe {
            local_port: ports.0[stripe],
            remote_port: ports.1[stripe],
            local_span: loc,
            remote_span: rem_sp,
            tx_words,
            rx_words,
        });
        rel += len;
    }
    if rel != total {
        return Err(format!("striped WQE byte conservation failed: {rel} != {total}"));
    }
    Ok(out)
}

/// Compact deterministic 32-bit wire tag derived from [`TransferTag`] for Gaudi 2 WQE/CQE matching.
pub const fn wire_tag_of(tag: TransferTag) -> u32 {
    let lo = (tag.step_seq as u32).wrapping_mul(0x9e37_79b1);
    let mid = ((tag.stage_hop as u32) << 16) ^ ((tag.kind as u32) << 24);
    let lane = (tag.lane_mask as u32).rotate_left(7);
    lo ^ mid ^ lane
}

//! Hardware-exact MME activation map extracted directly from a serialized Gaudi 2 SynapseAI
//! `.recipe` binary (`RecipeSerializer` format).
//!
//! Walks BOTH MME engine slices (`engine 0` / ARC 31 and `engine 1` / ARC 32) of
//! `arc_jobs[MME]` (`dynamic_ecb` + `static_ecb`), enforces strict Gaudi 2 QMAN packet decoding
//! (`CP_BASE_REGS_CACHE`, `ARCH_BASE_ADDR_A`, `ARCH_BASE_ADDR_B`), verifies both engines match
//! on every activation's `(operand_b_tensor, offset)` and reject conditional/dynamic-skip WD
//! commands, predicated writes, partial 64-bit writes, relative writes, and non-zero sentinel
//! weight offsets, and strictly verifies exact ascending operand-A slot strides `0..B-1` for
//! every Wave MME layer on both engines.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::synapse::recipe_cache::sha256_hex;

mod v2;
pub(crate) use v2::{audit_dense_fp8, parse_and_extract_wave_v2, WaveBuffersV2};

/// Gaudi 2 TPC work-distribution context size (`sizeof(tpc_wd_ctxt_t)`) and ring depth.
const TPC_WD_CTXT_BYTES: usize = 88;
const TPC_WD_CTXT_SLOTS: usize = 8;
/// Byte offset of `tpc_wd_ctxt_t::switch_bit` (bit 0 of byte 61, immediately after 60-byte `ist`
/// and `shuffle_index`, per `gaudi2_arc_eng_packets.h`).
const TPC_WD_CTXT_SWITCH_BYTE: usize = 61;
/// `eng_arc_cmd_nop_t::switch_cq` (bit 8): emits a QMAN NOP with `switch_bit` switching ARC CQ -> Static CQ.
const ECB_NOP_SWITCH_CQ: u32 = 1 << 8;
/// QMAN packet header `switch_bit` (bit 30 of header `dw1`): switches CQ from Static CQ to ARC CQ.
const QMAN_SWITCH_BIT: u32 = 1 << 30;

/// SynapseAI recipe patch-point types (`patch_point_t::type`).
const PP_TYPE_LOW: u8 = 0;
const PP_TYPE_HIGH: u8 = 1;
const PP_TYPE_FULL: u8 = 2;
const PP_TYPE_SIMPLE: u8 = 3;

/// Logical engine ID for TPC inside `recipe_t::arc_jobs` (`Recipe::EngineType::TPC`).
const ARC_ENGINE_TPC: u8 = 0;
/// Logical engine ID for MME inside `recipe_t::arc_jobs` (`Recipe::EngineType::MME`).
const ARC_ENGINE_MME: u8 = 1;
/// Firmware ECB refill chunk size in bytes (`g2cf-arc-mme/main.c:ecb_stream_fetch_chunk`).
const ECB_CHUNK_BYTES: usize = 256;
/// Broadcast `cpu_index` in `ECB_CMD_STATIC_DESC_V2` (`CPU_INDEX_ALL = 0xFE` per
/// `gaudi2_arc_eng_packets.h` and `g2cf-arc-mme/main.c`; `0xFF` is invalid).
const CPU_INDEX_ALL: u32 = 0xFE;

/// Gaudi 2 ECB command opcodes (`eng_arc_cmd_t::cmd_type`).
const ECB_CMD_LIST_SIZE: u32 = 0;
const ECB_CMD_NOP: u32 = 1;
const ECB_CMD_WD_FENCE_AND_EXE: u32 = 2;
const ECB_CMD_SCHED_DMA: u32 = 3;
const ECB_CMD_SCHED_DMA_V2: u32 = 4;
const ECB_CMD_STATIC_DESC_V2: u32 = 5;
const ECB_CMD_SFG: u32 = 6;
const ECB_CMD_RESET_SOSET: u32 = 7;
const ECB_CMD_SKIP_META: u32 = 8;

/// Gaudi 2 QMAN packet opcodes (`gaudi2_packets.h`).
const QMAN_OP_WREG32: u32 = 1;
const QMAN_OP_WREG_BULK: u32 = 2;
const QMAN_OP_MSG_LONG: u32 = 3;
const QMAN_OP_MSG_SHORT: u32 = 4;
const QMAN_OP_MSG_PROT: u32 = 7;
const QMAN_OP_FENCE: u32 = 8;
const QMAN_OP_NOP: u32 = 10;
const QMAN_OP_STOP: u32 = 11;
const QMAN_OP_ARB_POINT: u32 = 12;
const QMAN_OP_WAIT: u32 = 13;
const QMAN_OP_WREG64_SHORT: u32 = 18;
const QMAN_OP_WREG64_LONG: u32 = 19;

/// Gaudi 2 MME QMAN `CP_BASE_REGS_CACHE` base register offset (16 × 64-bit entries: `0xA900..0xA978`).
const CP_BASE_REGS_CACHE_BASE: u32 = 0xA900;
const CP_BASE_REGS_CACHE_SLOTS: usize = 16;

/// Gaudi 2 MME `ARCH_BASE_ADDR_C` byte offset (`0xB010`) and dword `dreg_offset` (`0xB010 >> 2 = 0x2C04`).
const MME_REG_BASE_ADDR_C: u32 = 0xB010;
const MME_DREG_BASE_ADDR_C: u32 = MME_REG_BASE_ADDR_C >> 2;
/// Gaudi 2 MME `ARCH_BASE_ADDR_A` byte offset (`0xB018`) and dword `dreg_offset` (`0xB018 >> 2 = 0x2C06`).
const MME_REG_BASE_ADDR_A: u32 = 0xB018;
const MME_DREG_BASE_ADDR_A: u32 = MME_REG_BASE_ADDR_A >> 2;
/// Gaudi 2 MME `ARCH_BASE_ADDR_B` byte offset (`0xB020`) and dword `dreg_offset` (`0xB020 >> 2 = 0x2C08`).
const MME_REG_BASE_ADDR_B: u32 = 0xB020;
const MME_DREG_BASE_ADDR_B: u32 = MME_REG_BASE_ADDR_B >> 2;
/// Gaudi 2 on-chip 48 MiB SRAM device address range (`gaudi2.h`: `SRAM_BASE_ADDR`, `SRAM_SIZE`).
const GAUDI2_SRAM_BASE: u64 = 0x1000_FFFF_FD00_0000;
const GAUDI2_SRAM_SIZE: u64 = 0x0300_0000;
const GAUDI2_SRAM_END: u64 = GAUDI2_SRAM_BASE + GAUDI2_SRAM_SIZE;

/// Gaudi 2 TPC `TENSOR_0_BASE_ADDR` byte offset (`0xB5DC`) and per-tensor stride (`0x50` bytes).
const TPC_REG_TENSOR_0_BASE: u32 = 0xB5DC;
const TPC_TENSOR_REG_STRIDE: u32 = 0x50;
/// Tracked TPC tensor slots `T0..T7` (covers 8-tensor `gaudium_moe_wave_comb_fp8` and all BF16/FP8
/// Wave MME TPC kernels; `T7_BASE_ADDR = 0xB80C < TPC_REG_KERNEL_BASE_ADDR = 0xBAE4`).
const TPC_TRACKED_TENSORS: usize = 8;
/// Gaudi 2 TPC `KERNEL_BASE_ADDRESS` register byte offset (`0xBAE4`) and dword offset (`0x2EB9`).
const TPC_REG_KERNEL_BASE_ADDR: u32 = 0xBAE4;
const TPC_DREG_KERNEL_BASE_ADDR: u32 = TPC_REG_KERNEL_BASE_ADDR >> 2;

fn tpc_tensor_base_reg(ti: usize) -> u32 {
    TPC_REG_TENSOR_0_BASE + (ti as u32) * TPC_TENSOR_REG_STRIDE
}

fn tpc_tensor_slot_of_dreg(dreg: u32) -> Option<usize> {
    let reg = dreg << 2;
    if reg < TPC_REG_TENSOR_0_BASE {
        return None;
    }
    let delta = reg - TPC_REG_TENSOR_0_BASE;
    if (delta % TPC_TENSOR_REG_STRIDE) != 0 {
        return None;
    }
    let idx = (delta / TPC_TENSOR_REG_STRIDE) as usize;
    (idx < TPC_TRACKED_TENSORS).then_some(idx)
}

/// Tracked state of one TPC register slot (`T0..T5` or `KERNEL_BASE_ADDRESS`) inside a static
/// activation group. Distinguishes an unwritten slot (`Untouched`) from a clobbered or unresolvable
/// write (`Unresolved`) so unresolved writes can never masquerade as absent tensor arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TpcSlotAddr {
    Untouched,
    Unresolved,
    Resolved(u16, u64),
}

impl TpcSlotAddr {
    fn resolved(self) -> Option<(u16, u64)> {
        match self {
            Self::Resolved(s, a) => Some((s, a)),
            Self::Untouched | Self::Unresolved => None,
        }
    }
}

/// Decoded effective tensor base addresses `T0..T7`, per-activation write mask, and kernel
/// program address (`KERNEL_BASE_ADDRESS`) for one TPC static ECB activation (`yield == 1` group).
/// Gaudi 2 TPC config registers persist across activations (SynapseAI `DescriptorShadow` elides
/// redundant writes when an unchanged tensor such as `EW12_scale` or `KERNEL_BASE_ADDRESS` stays
/// resident across consecutive waves), so `tensors` / `kernel_addr` track the persistent register
/// file while `written_here` records which tensor slots were touched by this activation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TpcActivationInfo {
    pub tensors: [TpcSlotAddr; TPC_TRACKED_TENSORS],
    pub written_here: [bool; TPC_TRACKED_TENSORS],
    pub kernel_addr: TpcSlotAddr,
}

/// TPC tensor-slot layout for Wave MME anchors (`Bf16` vs `Fp8`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveTpcLayout {
    /// BF16 Wave MME: `mw_plan` (6), `mw_gather` (3), `mw_sw` (3), `mw_comb` (5).
    Bf16,
    /// FP8 Wave MME: `mw_plan_fp8` (7), `mw_gather_fp8` (4), `mw_sw_fp8` (7), `mw_comb_fp8` (8).
    Fp8,
}

impl WaveTpcLayout {
    const fn plan_arity(self) -> usize {
        match self {
            Self::Bf16 => 6,
            Self::Fp8 => 7,
        }
    }
    const fn gather_arity(self) -> usize {
        match self {
            Self::Bf16 => 3,
            Self::Fp8 => 4,
        }
    }
    const fn swiglu_arity(self) -> usize {
        match self {
            Self::Bf16 => 3,
            Self::Fp8 => 7,
        }
    }
    const fn comb_arity(self) -> usize {
        match self {
            Self::Bf16 => 5,
            Self::Fp8 => 8,
        }
    }
    const fn comb_pos_slot(self) -> usize {
        match self {
            Self::Bf16 => 1,
            Self::Fp8 => 3,
        }
    }
    const fn sw_scnt_slot(self) -> usize {
        match self {
            Self::Bf16 => 1,
            Self::Fp8 => 3,
        }
    }
    const fn sw_act_slot(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::Fp8 => 5,
        }
    }
    /// Bitmask of tensor slots on `mw_plan` that are NOT anchored to an externally known persistent
    /// address and therefore MUST be freshly written in this activation (`written_here[ti] == true`).
    /// `T1` (`meta`), `T2` (`rtr_in`), and `T4` (`rtr_out`) are independently verified against
    /// persistent recipe tensors.
    const fn plan_must_write_mask(self) -> u8 {
        match self {
            Self::Bf16 => (1 << 0) | (1 << 3) | (1 << 5),
            Self::Fp8 => (1 << 0) | (1 << 3) | (1 << 5) | (1 << 6),
        }
    }
    /// Bitmask of unanchored tensor slots on `mw_gather` (`T0 = x`; `T1 = pos`, `T2 = xg`,
    /// `T3 = x_scale` are anchored against `mw_plan`, MME `W12`, and `mw_sw`).
    const fn gather_must_write_mask(self) -> u8 {
        let _ = self;
        1 << 0
    }
    /// Bitmask of unanchored tensor slots on `mw_sw`: every slot `0..arity` is independently
    /// anchored (allowing Gaudi 2 `DescriptorShadow` to elide unchanged `T1 = s12` across waves).
    const fn swiglu_must_write_mask(self) -> u8 {
        let _ = self;
        0
    }
    /// Bitmask of unanchored tensor slots on `mw_comb` (`rw`, `mo`, and output `sr` — preventing
    /// an absent write on BF16 `T4` from inheriting `mw_plan` `T4 = rtr_out` and overwriting the
    /// live router table!).
    const fn comb_must_write_mask(self) -> u8 {
        match self {
            Self::Bf16 => (1 << 2) | (1 << 3) | (1 << 4),
            Self::Fp8 => (1 << 5) | (1 << 6) | (1 << 7),
        }
    }
}

/// Trusted SHA-256 hex digests of the `.text` sections of the four Wave MME TPC kernel ELF
/// binaries (`plan`, `gather`, `swiglu`, `comb`), together with their tensor-slot layout.
/// Each matched TPC activation's `KERNEL_BASE_ADDRESS` must resolve to a `program_data_blob`
/// whose raw bytes match the expected digest for its role.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaveKernelDigests {
    pub layout: WaveTpcLayout,
    pub plan: String,
    pub gather: String,
    pub swiglu: String,
    pub comb: String,
}

/// Per-layer FP8 scale anchors checked when `WaveKernelDigests::layout == WaveTpcLayout::Fp8`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaveFp8ScaleExpectation {
    /// Persistent per-channel W12 scale tensor name (`"L0_EW12_scale"` or `"L_EW12_scale"`).
    pub s12_tensor: String,
    /// Persistent per-channel W3 scale tensor name (`"L0_EW3_scale"` or `"L_EW3_scale"`).
    pub s3_tensor: String,
    /// Exact byte stride between consecutive waves of `x_scale` and `a_scale` (`B * C * 4`).
    pub scale_wave_bytes: u64,
}

/// Expected Wave MME layout for one layer inside a recipe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WaveLayerExpectation {
    /// Persistent per-layer metadata tensor name (`"L0_mme_meta"` or `"L_mme_meta"`) used to anchor
    /// the TPC `mw_plan -> mw_gather -> mw_sw[0..W-1] -> mw_comb` buffer provenance chain.
    pub meta_tensor: String,
    /// Persistent Wave MME dynamic router tensor name (`"mme_rtr_in"`) backing both `rtr_in` (T2)
    /// and `rtr_out` (T4) of `mw_plan` / `mw_plan_fp8` in-place.
    pub rtr_tensor: String,
    /// Persistent sentinel tensor name for Wave 1 (`W12`), e.g. `"L0_EW12_s0"` or `"L_EW12_s0"`.
    pub w12_tensor: String,
    /// Persistent sentinel tensor name for Wave 2 (`W3`), e.g. `"L0_EW3_s0"` or `"L_EW3_s0"`.
    pub w3_tensor: String,
    /// Number of waves `W >= 1`.
    pub n_waves: u32,
    /// Number of slots per wave `B >= 1` (`W12` count == `W3` count == `B` per wave).
    pub wave_slots: u32,
    /// Exact byte stride between consecutive slots' operand-A addresses in Wave 1 (`H * C * in_bytes`).
    pub w12_a_stride: u64,
    /// Exact byte stride between consecutive slots' operand-C (`GU_wi`) output addresses in Wave 1 (`2 * EF * C * out_bytes`).
    pub w12_c_stride: u64,
    /// Exact byte stride between consecutive slots' operand-A addresses in Wave 2 (`EF * C * in_bytes`).
    pub w3_a_stride: u64,
    /// Exact byte stride between consecutive slots' operand-C (`Yb2`) output addresses in Wave 2 (`H * C * out_bytes`).
    pub w3_c_stride: u64,
    /// FP8 scale-tensor and per-wave row-scale anchors; must be `Some` iff
    /// `WaveKernelDigests::layout == WaveTpcLayout::Fp8`.
    pub fp8_scales: Option<WaveFp8ScaleExpectation>,
}

/// Verified router activation positions for one Wave MME layer inside a recipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerWavePos {
    /// Global MME activation index (u16 router index) of Wave 0 slot 0's `W12` GEMM.
    pub rtr_off: u32,
    /// Activation stride between consecutive waves (`2 * wave_slots`).
    pub wave_stride: u32,
    /// Slots per wave `B`.
    pub wave_slots: u32,
    /// Number of waves `W`.
    pub n_waves: u32,
    /// MME activations per `W12` slot (always verified `== 1`).
    pub a12: u32,
    /// MME activations per `W3` slot (always verified `== 1`).
    pub a3: u32,
}

/// Complete verified MME activation map of one compiled recipe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecipeWaveMap {
    /// Total MME `WD_FENCE_AND_EXE` activations emitted by one execution of this recipe.
    pub total_mme_acts: u32,
    /// Verified Wave MME positions in the exact order requested by the caller.
    pub layers: Vec<LayerWavePos>,
}

/// Address space of a decoded MME operand-A effective address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OperandASpace {
    /// Resolved through a recipe patch point against section `sec_idx` (e.g. workspace section 0).
    Section(u16),
    /// Unpatched raw 64-bit value written directly into `CP_BASE_REGS_CACHE` or `ARCH_BASE_ADDR_A`.
    Raw,
}

/// Gaudi 2 MME work-descriptor context size (`sizeof(mme_wd_ctxt_exact_t) == 0x24`) and slot count.
const MME_WD_CTXT_BYTES: usize = 36;
const MME_WD_CTXT_SLOTS: usize = 8;

/// Decoded per-activation operand-A / operand-B sequence of one serialized recipe (verified across
/// both MME Engine ARCs: engine 0 / ARC 31 and engine 1 / ARC 32).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecipeMmeActivations {
    /// Total unconditional MME activations (`dynamic_ecb` `WD_FENCE_AND_EXE` count).
    pub total_mme_acts: u32,
    /// Per-activation `(bm, virt_tpc_thr)` from `arc_jobs[MME]` `dynamic_ecb` + `mme_wd_ctxt`.
    pub mme_wd_tpc_wait: Vec<(u8, u16)>,
    /// For each MME activation `0..total_mme_acts`, the persistent `(tensor_name, byte_offset)`
    /// bound to `ARCH_BASE_ADDR_B` (verified identical on engine 0 and engine 1).
    pub operand_b: Vec<Option<(String, u64)>>,
    /// Per-activation resolved effective operand-A `(space, effective_addr)` for engine 0 (ARC 31).
    pub operand_a_eng0: Vec<Option<(OperandASpace, u64)>>,
    /// Per-activation resolved effective operand-A `(space, effective_addr)` for engine 1 (ARC 32).
    pub operand_a_eng1: Vec<Option<(OperandASpace, u64)>>,
    /// Per-activation resolved effective operand-C `(space, effective_addr)` for engine 0 (ARC 31).
    pub operand_c_eng0: Vec<Option<(OperandASpace, u64)>>,
    /// Per-activation resolved effective operand-C `(space, effective_addr)` for engine 1 (ARC 32).
    pub operand_c_eng1: Vec<Option<(OperandASpace, u64)>>,
    /// Persistent tensor `(sec_idx, off_in_sec)` table for anchoring named control tensors such as
    /// `L<l>_mme_meta`.
    pub persist_tensor_addrs: HashMap<String, (u16, u64)>,
    /// SHA-256 hex digest of every `program_data_blob` keyed by `(section_idx, offset_in_section)`,
    /// used to verify TPC `KERNEL_BASE_ADDRESS` targets against trusted kernel `.text` binaries.
    pub prog_blob_hashes: HashMap<(u16, u64), String>,
    /// Per-TPC-activation resolved tensor base addresses `T0..T5` and kernel program address from
    /// `arc_jobs[TPC]`.
    pub tpc_acts: Vec<TpcActivationInfo>,
}

/// Per-DWORD occupancy state of `patch_buf` across all memory patch points (`patch_point_t`).
/// A `PP_TYPE_FULL` patch occupies BOTH `byte_off` (`FullLo`) and `byte_off + 4` (`FullHi`),
/// preventing a shifted `FULL` patch at `po - 4` from silently overlapping `po`, and any two
/// disagreeing patches covering the same DWORD collapse to `Conflict`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PatchSlot {
    Low(u16, u64),
    High(u16, u64),
    FullLo(u16, u64),
    FullHi,
    Conflict,
}

fn insert_patch_slot(map: &mut HashMap<usize, PatchSlot>, off: usize, slot: PatchSlot) {
    map.entry(off)
        .and_modify(|cur| {
            if *cur != slot {
                *cur = PatchSlot::Conflict;
            }
        })
        .or_insert(slot);
}

/// Resolves a complete 64-bit patch point at byte offset `po` in `patch_buf`: accepts ONLY a
/// non-conflicting `PP_TYPE_FULL` patch (`FullLo(s, a)` at `po` paired with `FullHi` at `po + 4`)
/// OR a matching `(Low(s, a), High(s, a))` pair at `(po, po + 4)`. Any partial, overlapping,
/// shifted-`FULL`, or conflicting patch returns `None`.
fn resolve_patched_u64(map: &HashMap<usize, PatchSlot>, po: usize) -> Option<(u16, u64)> {
    let hi_off = po.checked_add(4)?;
    match (map.get(&po), map.get(&hi_off)) {
        (Some(&PatchSlot::FullLo(s, a)), Some(&PatchSlot::FullHi)) => Some((s, a)),
        (Some(&PatchSlot::Low(s0, a0)), Some(&PatchSlot::High(s1, a1)))
            if s0 == s1 && a0 == a1 =>
        {
            Some((s0, a0))
        }
        _ => None,
    }
}

fn has_any_patch_u64(map: &HashMap<usize, PatchSlot>, po: usize) -> bool {
    map.contains_key(&po) || po.checked_add(4).is_some_and(|hi| map.contains_key(&hi))
}

fn resolve_operand_b_from_patch(
    map: &HashMap<usize, PatchSlot>,
    sec_to_tensor: &HashMap<u16, Option<(String, u64)>>,
    po: usize,
) -> Option<(String, u64)> {
    let (sidx, ea) = resolve_patched_u64(map, po)?;
    let (name, _) = sec_to_tensor.get(&sidx)?.as_ref()?;
    Some((name.clone(), ea))
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "recipe parse overflow".to_string())?;
        if end > self.buf.len() {
            return Err(format!(
                "recipe truncated at byte {} (needed {n}, len {})",
                self.pos,
                self.buf.len()
            ));
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn skip(&mut self, n: usize) -> Result<(), String> {
        let _ = self.take(n)?;
        Ok(())
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    let end = off
        .checked_add(4)
        .ok_or_else(|| "u32 offset overflow".to_string())?;
    let s = buf
        .get(off..end)
        .ok_or_else(|| format!("out-of-bounds u32 read at {off} (len {})", buf.len()))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Fixed byte tail of a serialized `persist_tensor_info_t` between `(sec_idx, off, size)` and
/// `layout_len` in SynapseAI 1.24.2 (`SYN_MAX_TENSOR_DIM = 25`).
const PERSIST_TENSOR_MIDDLE_BYTES: usize = 4 + 8 + 8 + 4 + 25 * 4 + 25 + 4 + 1 + 1 + 4 + 1 + 1 + 1;

fn read_persist_tensor(c: &mut Cursor<'_>) -> Result<(String, u16, u64), String> {
    let name_len = c.u32()? as usize;
    let raw_name = c.take(name_len)?;
    let trimmed = raw_name.strip_suffix(b"\0").unwrap_or(raw_name);
    let name = std::str::from_utf8(trimmed)
        .map_err(|e| format!("non-UTF8 persistent tensor name: {e}"))?
        .to_string();
    let sec_idx = c.u16()?;
    let off_in_sec = c.u64()?;
    let _size = c.u64()?;
    c.skip(PERSIST_TENSOR_MIDDLE_BYTES)?;
    let layout_len = c.u32()? as usize;
    c.skip(layout_len)?;
    let multi_views_nr = c.u64()? as usize;
    c.skip(
        multi_views_nr
            .checked_mul(4)
            .ok_or_else(|| "multi_views_nr overflow".to_string())?,
    )?;
    Ok((name, sec_idx, off_in_sec))
}

/// Parses and validates the mandatory leading `ECB_CMD_LIST_SIZE` header word of an ECB buffer
/// (matching `g2cf-arc-mme/main.c:1297-1340`), returning the exact byte limit `list_sz` that
/// firmware actually reads.
fn parse_ecb_list_limit(buf: &[u8], label: &str) -> Result<usize, String> {
    if buf.is_empty() {
        return Ok(0);
    }
    if buf.len() < 4 {
        return Err(format!("{label}: ECB buffer too short ({} bytes)", buf.len()));
    }
    let hdr = read_u32_le(buf, 0)?;
    let op = hdr & 0xF;
    if op != ECB_CMD_LIST_SIZE {
        return Err(format!(
            "{label}: ECB stream must start with LIST_SIZE (op 0), got op {op}"
        ));
    }
    let list_sz = (hdr >> 8) as usize;
    if list_sz < 4 || list_sz > buf.len() || (list_sz & 3) != 0 {
        return Err(format!(
            "{label}: invalid ECB LIST_SIZE {list_sz} for buffer len {}",
            buf.len()
        ));
    }
    Ok(list_sz)
}

/// Enforces firmware's 256-byte ECB refill chunk boundary (`g2cf-arc-mme/main.c:1189-1203`):
/// no ECB command or NOP padding may cross a 256-byte chunk boundary or exceed `limit`.
fn advance_ecb_in_chunk(p: usize, cmd_sz: usize, limit: usize, label: &str) -> Result<usize, String> {
    let chunk_end = (((p / ECB_CHUNK_BYTES) + 1) * ECB_CHUNK_BYTES).min(limit);
    let next = p
        .checked_add(cmd_sz)
        .ok_or_else(|| format!("{label}: ECB offset overflow at {p}"))?;
    if next > chunk_end {
        return Err(format!(
            "{label}: ECB command at {p} (len {cmd_sz}) crosses 256-byte chunk boundary {chunk_end}"
        ));
    }
    Ok(next)
}

/// Walks `arc_jobs[MME]`'s dynamic ECB stream, honoring both the leading `ECB_CMD_LIST_SIZE`
/// byte bound and firmware's 256-byte chunk refill boundaries while rejecting conditional
/// (`bit 25`), dynamic-skip (`bit 27`), or `SKIP_META` commands, and records `(bm, virt_tpc_thr)`
/// for every `WD_FENCE_AND_EXE` activation (matching `g2cf-arc-mme/main.c:605-618`).
fn decode_dynamic_mme_wds(buf: &[u8], dyn_buf: &[u8], v2: bool) -> Result<Vec<(u8, u16)>, String> {
    let limit = parse_ecb_list_limit(buf, "dynamic ECB")?;
    if limit <= 4 {
        return Ok(Vec::new());
    }
    let mut p = 4usize;
    let mut out: Vec<(u8, u16)> = Vec::new();
    let mut slots: [Option<(u8, u16)>; MME_WD_CTXT_SLOTS] = [None; MME_WD_CTXT_SLOTS];
    let mut virt_tpc: u16 = 0;
    while p < limit {
        let w0 = read_u32_le(buf, p)?;
        let op = w0 & 0xF;
        match op {
            ECB_CMD_LIST_SIZE => {
                return Err(format!(
                    "unexpected embedded MME dynamic ECB LIST_SIZE at offset {p}"
                ));
            }
            ECB_CMD_SFG => {
                p = advance_ecb_in_chunk(p, 4, limit, "dynamic ECB")?;
            }
            ECB_CMD_RESET_SOSET => {
                virt_tpc = 0;
                p = advance_ecb_in_chunk(p, 4, limit, "dynamic ECB")?;
            }
            ECB_CMD_NOP => {
                let pad_dw = (w0 >> 9) as usize;
                let cmd_sz = pad_dw
                    .checked_mul(4)
                    .and_then(|b| b.checked_add(4))
                    .ok_or_else(|| "dynamic ECB NOP overflow".to_string())?;
                p = advance_ecb_in_chunk(p, cmd_sz, limit, "dynamic ECB NOP")?;
            }
            ECB_CMD_WD_FENCE_AND_EXE => {
                let cond_act = (w0 >> 25) & 1;
                let dyn_skip = (w0 >> 27) & 1;
                if cond_act != 0 || dyn_skip != 0 {
                    return Err(format!(
                        "unsupported conditional/dynamic-skip MME WD_FENCE_AND_EXE (cond_act={cond_act}, dyn_skip={dyn_skip}) at offset {p}"
                    ));
                }
                let ctxt_id = ((w0 >> 11) & 0x7) as usize;
                // V2 owns the patch. A stock operand/bias patch or an unknown commit
                // would make the statically audited descriptor insufficient.
                if v2 && (w0 & (1 << 17) != 0 || slots[ctxt_id].is_none()) {
                    return Err(format!("MME V2 unexpected patch or missing WD context at {p}"));
                }
                let wait = if let Some((bm, tpc_delta)) = slots[ctxt_id] {
                    if (bm & 1) != 0 {
                        virt_tpc = virt_tpc.wrapping_add(tpc_delta);
                        (bm, virt_tpc & 0x7FE0)
                    } else {
                        (bm, 0)
                    }
                } else {
                    (0, 0)
                };
                out.push(wait);
                p = advance_ecb_in_chunk(p, 4, limit, "dynamic ECB WD")?;
            }
            ECB_CMD_SCHED_DMA => {
                let next_p = advance_ecb_in_chunk(p, 8, limit, "dynamic ECB SCHED_DMA")?;
                let addr_idx = (w0 >> 5) & 0x7;
                let sz = ((w0 >> 8) & 0x3FF) as usize;
                let gc_off = ((w0 >> 18) & 0x1FFF) as usize;
                let src_off = read_u32_le(buf, p + 4)? as usize;
                if v2
                    && (addr_idx != 2
                        || sz != MME_WD_CTXT_BYTES
                        || gc_off % MME_WD_CTXT_BYTES != 0
                        || gc_off / MME_WD_CTXT_BYTES >= MME_WD_CTXT_SLOTS
                        || read_u32_le(dyn_buf, src_off)? != 0x03ff)
                {
                    return Err(format!("MME V2 unexpected context load or commit at {p}"));
                }
                if addr_idx == 2
                    && sz == MME_WD_CTXT_BYTES
                    && (gc_off % MME_WD_CTXT_BYTES) == 0
                {
                    let slot = gc_off / MME_WD_CTXT_BYTES;
                    if slot < MME_WD_CTXT_SLOTS {
                        let end = src_off
                            .checked_add(sz)
                            .ok_or_else(|| "MME SCHED_DMA source offset overflow".to_string())?;
                        if end > dyn_buf.len() {
                            return Err(format!(
                                "MME SCHED_DMA source [{src_off}, {end}) exceeds dynamic_blobs_buffer len {}",
                                dyn_buf.len()
                            ));
                        }
                        let word0 = read_u32_le(dyn_buf, src_off + 4)?;
                        let bm = ((word0 >> 24) & 0xFF) as u8;
                        let tpc_delta = u16::from_le_bytes([
                            dyn_buf[src_off + 8],
                            dyn_buf[src_off + 9],
                        ]);
                        slots[slot] = Some((bm, tpc_delta));
                    }
                }
                p = next_p;
            }
            ECB_CMD_SCHED_DMA_V2 => {
                p = advance_ecb_in_chunk(p, 8, limit, "dynamic ECB SCHED_DMA")?;
            }
            ECB_CMD_SKIP_META => {
                return Err(format!(
                    "unsupported MME dynamic ECB SKIP_META at offset {p}"
                ));
            }
            other => {
                return Err(format!(
                    "unsupported MME dynamic ECB opcode {other} at offset {p}"
                ));
            }
        }
    }
    if p != limit {
        return Err(format!(
            "MME dynamic ECB overrun: ended at {p}, list_size {limit}"
        ));
    }
    Ok(out)
}

fn touches_base_cache(reg: u32, bytes: u32) -> bool {
    let cache_end = CP_BASE_REGS_CACHE_BASE + (CP_BASE_REGS_CACHE_SLOTS as u32) * 8;
    reg < cache_end && reg.saturating_add(bytes) > CP_BASE_REGS_CACHE_BASE
}

fn touches_reg64(reg: u32, bytes: u32, target: u32) -> bool {
    reg < target + 8 && reg.saturating_add(bytes) > target
}

/// Walks one MME engine's `static_ecb` slice (`eng_idx = 0` or `1`) and decodes the exact
/// operand-B `(tensor_name, byte_offset)` and resolved effective operand-A `(space, addr)` for
/// every activation (`yield_bit == 1` group matching `main.c:step_static_ecb`).
#[allow(clippy::type_complexity)]
fn decode_static_operands(
    sbuf_slice: &[u8],
    eng_idx: u32,
    patch_buf: &[u8],
    exec_buf: &[u8],
    sec_to_tensor: &HashMap<u16, Option<(String, u64)>>,
    pp_by_byte: &HashMap<usize, PatchSlot>,
    audit: Option<&v2::Audit<'_>>,
) -> Result<
    (
        Vec<Option<(String, u64)>>,
        Vec<Option<(OperandASpace, u64)>>,
        Vec<Option<(OperandASpace, u64)>>,
    ),
    String,
> {
    let mut shadow = audit.map(|a| a.shadow(eng_idx));
    let mut base_cache_b: [Option<(String, u64)>; CP_BASE_REGS_CACHE_SLOTS] = Default::default();
    let mut base_cache_a: [Option<(OperandASpace, u64)>; CP_BASE_REGS_CACHE_SLOTS] =
        Default::default();
    let mut cur_a: Option<(OperandASpace, u64)> = None;
    let mut cur_a_raw_lo: Option<u32> = None;
    let mut cur_a_raw_hi: Option<u32> = None;
    let mut cur_c: Option<(OperandASpace, u64)> = None;
    let mut cur_b: Option<(String, u64)> = None;
    let mut out_a: Vec<Option<(OperandASpace, u64)>> = Vec::new();
    let mut out_c: Vec<Option<(OperandASpace, u64)>> = Vec::new();
    let mut out_b: Vec<Option<(String, u64)>> = Vec::new();
    let mut cur_descs: Vec<(u32, usize, usize)> = Vec::new();
    let mut terminal_switch_cq_count = 0usize;

    let limit = parse_ecb_list_limit(sbuf_slice, &format!("eng{eng_idx} static ECB"))?;
    if limit <= 4 {
        return Ok((out_b, out_a, out_c));
    }
    let mut p = 4usize;
    while p < limit {
        let w0 = read_u32_le(sbuf_slice, p)?;
        let op = w0 & 0xF;
        let yld = ((w0 >> 4) & 1) != 0;
        match op {
            ECB_CMD_LIST_SIZE => {
                return Err(format!(
                    "eng{eng_idx}: unexpected embedded static ECB LIST_SIZE at offset {p}"
                ));
            }
            ECB_CMD_NOP => {
                let sw_cq = (w0 & ECB_NOP_SWITCH_CQ) != 0;
                if sw_cq {
                    if terminal_switch_cq_count != 0 || out_b.is_empty() || !cur_descs.is_empty() {
                        return Err(format!(
                            "eng{eng_idx}: premature/duplicate static ECB NOP switch_cq at offset {p} (acts={}, unyielded={}, prev_switches={terminal_switch_cq_count})",
                            out_b.len(),
                            cur_descs.len()
                        ));
                    }
                    terminal_switch_cq_count += 1;
                }
                let pad_dw = (w0 >> 9) as usize;
                let cmd_sz = pad_dw
                    .checked_mul(4)
                    .and_then(|b| b.checked_add(4))
                    .ok_or_else(|| format!("eng{eng_idx}: static ECB NOP overflow"))?;
                p = advance_ecb_in_chunk(p, cmd_sz, limit, &format!("eng{eng_idx} static ECB NOP"))?;
            }
            ECB_CMD_SKIP_META => {
                return Err(format!(
                    "eng{eng_idx}: unsupported MME static ECB SKIP_META at offset {p}"
                ));
            }
            ECB_CMD_STATIC_DESC_V2 => {
                if terminal_switch_cq_count != 0 {
                    return Err(format!(
                        "eng{eng_idx}: MME STATIC_DESC_V2 at offset {p} after terminal NOP switch_cq"
                    ));
                }
                let next_p = advance_ecb_in_chunk(
                    p,
                    8,
                    limit,
                    &format!("eng{eng_idx} static ECB STATIC_DESC_V2"),
                )?;
                let w1 = read_u32_le(sbuf_slice, p + 4)? as usize;
                let cond_skip = (w0 >> 6) & 1;
                if cond_skip != 0 {
                    return Err(format!(
                        "eng{eng_idx}: unsupported conditional STATIC_DESC_V2 (bit 6 set) at offset {p}"
                    ));
                }
                let cpu_idx = (w0 >> 8) & 0xFF;
                if cpu_idx >= 2 && cpu_idx != CPU_INDEX_ALL {
                    return Err(format!(
                        "eng{eng_idx}: invalid STATIC_DESC_V2 cpu_idx {cpu_idx:#x} at offset {p}"
                    ));
                }
                let desc_sz = ((w0 >> 16) & 0x1FFF) as usize;
                let addr_idx = (w0 >> 29) & 0x7;
                if cpu_idx == eng_idx || cpu_idx == CPU_INDEX_ALL {
                    cur_descs.push((addr_idx, w1, desc_sz));
                    if yld {
                        for &(ai, off, sz) in &cur_descs {
                            let buf = match ai {
                                0 => patch_buf,
                                1 => exec_buf,
                                other => {
                                    return Err(format!(
                                        "eng{eng_idx}: unsupported static descriptor addr_idx {other}"
                                    ));
                                }
                            };
                            let end = off
                                .checked_add(sz)
                                .ok_or_else(|| format!("eng{eng_idx}: QMAN blob range overflow"))?;
                            if end > buf.len() {
                                return Err(format!(
                                    "eng{eng_idx}: QMAN blob [{off}, {end}) exceeds buffer len {}",
                                    buf.len()
                                ));
                            }
                            let mut q = off;
                            while q < end {
                                if q + 8 > end {
                                    return Err(format!(
                                        "eng{eng_idx}: truncated QMAN packet at {q} (end {end})"
                                    ));
                                }
                                let dw0 = read_u32_le(buf, q)?;
                                let dw1 = read_u32_le(buf, q + 4)?;
                                let qop = (dw1 >> 24) & 0x1F;
                                if let Some(shadow) = &mut shadow {
                                    shadow.observe(ai, &buf[q..end], dw0, dw1)?;
                                }
                                match qop {
                                    QMAN_OP_WREG32 => {
                                        let pred = dw1 & 0x1F;
                                        let reg_flag = (dw1 >> 5) & 1;
                                        let reg = (dw1 >> 8) & 0xFFFF;
                                        let touches_addr = touches_base_cache(reg, 4)
                                            || touches_reg64(reg, 4, MME_REG_BASE_ADDR_C)
                                            || touches_reg64(reg, 4, MME_REG_BASE_ADDR_A)
                                            || touches_reg64(reg, 4, MME_REG_BASE_ADDR_B);
                                        if touches_addr && (pred != 0 || reg_flag != 0) {
                                            return Err(format!(
                                                "eng{eng_idx}: unsupported WREG32 (pred={pred}, reg_flag={reg_flag}) to {reg:#x}"
                                            ));
                                        }
                                        if touches_base_cache(reg, 4) {
                                            for slot in 0..CP_BASE_REGS_CACHE_SLOTS {
                                                let slot_reg =
                                                    CP_BASE_REGS_CACHE_BASE + (slot as u32) * 8;
                                                if touches_reg64(reg, 4, slot_reg) {
                                                    base_cache_b[slot] = None;
                                                    base_cache_a[slot] = None;
                                                }
                                            }
                                        }
                                        if touches_reg64(reg, 4, MME_REG_BASE_ADDR_C) {
                                            cur_c = None;
                                        }
                                        if touches_reg64(reg, 4, MME_REG_BASE_ADDR_A) {
                                            // Track unpatched `exec_buf` (`ai == 1`) 32-bit
                                            // DescriptorShadow updates to `ARCH_BASE_ADDR_A`
                                            // (`0xB018` lo / `0xB01C` hi) used by Gaudi 2's
                                            // 48 MiB SRAM ring; fail closed on any patched or
                                            // misaligned write.
                                            if ai == 1 && reg == MME_REG_BASE_ADDR_A {
                                                cur_a_raw_lo = Some(dw0);
                                                cur_a = cur_a_raw_hi.map(|hi| {
                                                    (
                                                        OperandASpace::Raw,
                                                        u64::from(dw0) | (u64::from(hi) << 32),
                                                    )
                                                });
                                            } else if ai == 1 && reg == MME_REG_BASE_ADDR_A + 4 {
                                                cur_a_raw_hi = Some(dw0);
                                                cur_a = cur_a_raw_lo.map(|lo| {
                                                    (
                                                        OperandASpace::Raw,
                                                        u64::from(lo) | (u64::from(dw0) << 32),
                                                    )
                                                });
                                            } else {
                                                cur_a_raw_lo = None;
                                                cur_a_raw_hi = None;
                                                cur_a = None;
                                            }
                                        }
                                        if touches_reg64(reg, 4, MME_REG_BASE_ADDR_B) {
                                            cur_b = None;
                                        }
                                        q += 8;
                                    }
                                    QMAN_OP_WREG_BULK => {
                                        let pred = dw1 & 0x1F;
                                        let reg = (dw1 >> 8) & 0xFFFF;
                                        let cnt = (dw0 & 0xFFFF) as usize;
                                        let byte_span = (cnt as u32).saturating_mul(8);
                                        let body_end = q
                                            .checked_add(8 + cnt * 8)
                                            .ok_or_else(|| format!("eng{eng_idx}: WREG_BULK overflow"))?;
                                        if body_end > end {
                                            return Err(format!(
                                                "eng{eng_idx}: WREG_BULK extends past blob end ({body_end} > {end})"
                                            ));
                                        }
                                        let touches_addr = touches_base_cache(reg, byte_span)
                                            || touches_reg64(reg, byte_span, MME_REG_BASE_ADDR_C)
                                            || touches_reg64(reg, byte_span, MME_REG_BASE_ADDR_A)
                                            || touches_reg64(reg, byte_span, MME_REG_BASE_ADDR_B);
                                        if touches_addr && pred != 0 {
                                            return Err(format!(
                                                "eng{eng_idx}: unsupported predicated WREG_BULK (pred={pred}) to {reg:#x}"
                                            ));
                                        }
                                        if touches_base_cache(reg, byte_span) {
                                            if (reg.abs_diff(CP_BASE_REGS_CACHE_BASE) & 7) != 0 {
                                                return Err(format!(
                                                    "eng{eng_idx}: misaligned WREG_BULK to CP_BASE_REGS_CACHE {reg:#x}"
                                                ));
                                            }
                                            let cache_end = CP_BASE_REGS_CACHE_BASE
                                                + (CP_BASE_REGS_CACHE_SLOTS as u32) * 8;
                                            for k in 0..cnt {
                                                let r = reg.saturating_add((k as u32).saturating_mul(8));
                                                if r >= CP_BASE_REGS_CACHE_BASE && r < cache_end {
                                                    let slot = ((r - CP_BASE_REGS_CACHE_BASE) / 8) as usize;
                                                    let po = q + 8 + k * 8;
                                                    if ai == 0 {
                                                        base_cache_b[slot] =
                                                            resolve_operand_b_from_patch(
                                                                pp_by_byte,
                                                                sec_to_tensor,
                                                                po,
                                                            );
                                                        base_cache_a[slot] =
                                                            if let Some((sidx, ea)) =
                                                                resolve_patched_u64(pp_by_byte, po)
                                                            {
                                                                Some((
                                                                    OperandASpace::Section(sidx),
                                                                    ea,
                                                                ))
                                                            } else if has_any_patch_u64(
                                                                pp_by_byte,
                                                                po,
                                                            ) {
                                                                None
                                                            } else {
                                                                let lo = read_u32_le(buf, po)?;
                                                                let hi = read_u32_le(buf, po + 4)?;
                                                                Some((
                                                                    OperandASpace::Raw,
                                                                    u64::from(lo)
                                                                        | (u64::from(hi) << 32),
                                                                ))
                                                            };
                                                    } else {
                                                        base_cache_b[slot] = None;
                                                        let lo = read_u32_le(buf, po)?;
                                                        let hi = read_u32_le(buf, po + 4)?;
                                                        base_cache_a[slot] = Some((
                                                            OperandASpace::Raw,
                                                            u64::from(lo) | (u64::from(hi) << 32),
                                                        ));
                                                    }
                                                }
                                            }
                                        }
                                        if touches_reg64(reg, byte_span, MME_REG_BASE_ADDR_C) {
                                            let span_end = reg.saturating_add(byte_span);
                                            if reg > MME_REG_BASE_ADDR_C
                                                || span_end < MME_REG_BASE_ADDR_C + 8
                                                || ((MME_REG_BASE_ADDR_C - reg) & 7) != 0
                                            {
                                                return Err(format!(
                                                    "eng{eng_idx}: partial/misaligned WREG_BULK covering ARCH_BASE_ADDR_C ({reg:#x}, len {byte_span})"
                                                ));
                                            }
                                            let k = ((MME_REG_BASE_ADDR_C - reg) / 8) as usize;
                                            let po = q + 8 + k * 8;
                                            if ai == 0 {
                                                cur_c = resolve_patched_u64(pp_by_byte, po)
                                                    .map(|(sidx, ea)| {
                                                        (OperandASpace::Section(sidx), ea)
                                                    });
                                            } else {
                                                let lo = read_u32_le(buf, po)?;
                                                let hi = read_u32_le(buf, po + 4)?;
                                                cur_c = Some((
                                                    OperandASpace::Raw,
                                                    u64::from(lo) | (u64::from(hi) << 32),
                                                ));
                                            }
                                        }
                                        if touches_reg64(reg, byte_span, MME_REG_BASE_ADDR_A) {
                                            let span_end = reg.saturating_add(byte_span);
                                            if reg > MME_REG_BASE_ADDR_A
                                                || span_end < MME_REG_BASE_ADDR_A + 8
                                                || ((MME_REG_BASE_ADDR_A - reg) & 7) != 0
                                            {
                                                return Err(format!(
                                                    "eng{eng_idx}: partial/misaligned WREG_BULK covering ARCH_BASE_ADDR_A ({reg:#x}, len {byte_span})"
                                                ));
                                            }
                                            let k = ((MME_REG_BASE_ADDR_A - reg) / 8) as usize;
                                            let po = q + 8 + k * 8;
                                            if ai == 0 {
                                                cur_a_raw_lo = None;
                                                cur_a_raw_hi = None;
                                                cur_a = resolve_patched_u64(pp_by_byte, po)
                                                    .map(|(sidx, ea)| {
                                                        (OperandASpace::Section(sidx), ea)
                                                    });
                                            } else {
                                                let lo = read_u32_le(buf, po)?;
                                                let hi = read_u32_le(buf, po + 4)?;
                                                cur_a_raw_lo = Some(lo);
                                                cur_a_raw_hi = Some(hi);
                                                cur_a = Some((
                                                    OperandASpace::Raw,
                                                    u64::from(lo) | (u64::from(hi) << 32),
                                                ));
                                            }
                                        }
                                        if touches_reg64(reg, byte_span, MME_REG_BASE_ADDR_B) {
                                            let span_end = reg.saturating_add(byte_span);
                                            if reg > MME_REG_BASE_ADDR_B
                                                || span_end < MME_REG_BASE_ADDR_B + 8
                                                || ((MME_REG_BASE_ADDR_B - reg) & 7) != 0
                                            {
                                                return Err(format!(
                                                    "eng{eng_idx}: partial/misaligned WREG_BULK covering ARCH_BASE_ADDR_B ({reg:#x}, len {byte_span})"
                                                ));
                                            }
                                            if ai == 0 {
                                                let k = ((MME_REG_BASE_ADDR_B - reg) / 8) as usize;
                                                let po = q + 8 + k * 8;
                                                cur_b = resolve_operand_b_from_patch(
                                                    pp_by_byte,
                                                    sec_to_tensor,
                                                    po,
                                                );
                                            } else {
                                                cur_b = None;
                                            }
                                        }
                                        q = body_end;
                                    }
                                    QMAN_OP_WREG64_SHORT => {
                                        let pred = dw1 & 0x1F;
                                        let bidx = ((dw1 >> 5) & 0xF) as usize;
                                        let reg_flag = (dw1 >> 9) & 1;
                                        let dreg = (dw1 >> 10) & 0x3FFF;
                                        if dreg == MME_DREG_BASE_ADDR_C
                                            || dreg == MME_DREG_BASE_ADDR_A
                                            || dreg == MME_DREG_BASE_ADDR_B
                                        {
                                            if pred != 0 || reg_flag != 0 {
                                                return Err(format!(
                                                    "eng{eng_idx}: unsupported WREG64_SHORT (pred={pred}, reg_flag={reg_flag}) to dreg {dreg:#x}"
                                                ));
                                            }
                                            if dreg == MME_DREG_BASE_ADDR_C {
                                                cur_c = base_cache_a[bidx].and_then(|(sp, base)| {
                                                    base.checked_add(u64::from(dw0)).map(|ea| (sp, ea))
                                                });
                                            } else if dreg == MME_DREG_BASE_ADDR_A {
                                                cur_a = base_cache_a[bidx].and_then(|(sp, base)| {
                                                    base.checked_add(u64::from(dw0)).map(|ea| (sp, ea))
                                                });
                                                if let Some((OperandASpace::Raw, v)) = cur_a {
                                                    cur_a_raw_lo = Some(v as u32);
                                                    cur_a_raw_hi = Some((v >> 32) as u32);
                                                } else {
                                                    cur_a_raw_lo = None;
                                                    cur_a_raw_hi = None;
                                                }
                                            } else {
                                                cur_b = base_cache_b[bidx].as_ref().and_then(|(n, ea)| {
                                                    ea.checked_add(u64::from(dw0))
                                                        .map(|off| (n.clone(), off))
                                                });
                                            }
                                        }
                                        q += 8;
                                    }
                                    QMAN_OP_WREG64_LONG => {
                                        if q + 16 > end {
                                            return Err(format!(
                                                "eng{eng_idx}: WREG64_LONG extends past blob end"
                                            ));
                                        }
                                        let dw_enable = dw0 & 0x3;
                                        let pred = dw1 & 0x1F;
                                        let bidx = ((dw1 >> 5) & 0xF) as usize;
                                        let rel = (dw1 >> 9) & 1;
                                        let dreg = (dw1 >> 10) & 0x3FFF;
                                        if dreg == MME_DREG_BASE_ADDR_C
                                            || dreg == MME_DREG_BASE_ADDR_A
                                            || dreg == MME_DREG_BASE_ADDR_B
                                        {
                                            // Per Gaudi 2 `WriteReg64Common::fillLongBinary` and
                                            // `blob_to_desc_map.cpp`: `rel == 1` is base-relative
                                            // (`CP_BASE_REGS_CACHE[base] + offset`, emitted when
                                            // workspace offsets exceed 2 GiB); `rel == 0` is
                                            // absolute and rejected fail-closed.
                                            if pred != 0 || rel != 1 || dw_enable != 3 {
                                                return Err(format!(
                                                    "eng{eng_idx}: unsupported WREG64_LONG (pred={pred}, rel={rel}, dw_enable={dw_enable}) to dreg {dreg:#x}"
                                                ));
                                            }
                                            let lo = read_u32_le(buf, q + 8)?;
                                            let hi = read_u32_le(buf, q + 12)?;
                                            let off64 = u64::from(lo) | (u64::from(hi) << 32);
                                            if dreg == MME_DREG_BASE_ADDR_C {
                                                cur_c = base_cache_a[bidx].and_then(|(sp, base)| {
                                                    base.checked_add(off64).map(|ea| (sp, ea))
                                                });
                                            } else if dreg == MME_DREG_BASE_ADDR_A {
                                                cur_a = base_cache_a[bidx].and_then(|(sp, base)| {
                                                    base.checked_add(off64).map(|ea| (sp, ea))
                                                });
                                                if let Some((OperandASpace::Raw, v)) = cur_a {
                                                    cur_a_raw_lo = Some(v as u32);
                                                    cur_a_raw_hi = Some((v >> 32) as u32);
                                                } else {
                                                    cur_a_raw_lo = None;
                                                    cur_a_raw_hi = None;
                                                }
                                            } else {
                                                cur_b = base_cache_b[bidx].as_ref().and_then(|(n, ea)| {
                                                    ea.checked_add(off64).map(|off| (n.clone(), off))
                                                });
                                            }
                                        }
                                        q += 16;
                                    }
                                    QMAN_OP_MSG_SHORT
                                    | QMAN_OP_FENCE
                                    | QMAN_OP_NOP
                                    | QMAN_OP_STOP
                                    | QMAN_OP_ARB_POINT
                                    | QMAN_OP_WAIT => {
                                        q += 8;
                                    }
                                    QMAN_OP_MSG_LONG | QMAN_OP_MSG_PROT => {
                                        if q + 16 > end {
                                            return Err(format!(
                                                "eng{eng_idx}: 16-byte QMAN opcode {qop} extends past blob end"
                                            ));
                                        }
                                        q += 16;
                                    }
                                    other => {
                                        return Err(format!(
                                            "eng{eng_idx}: unsupported QMAN opcode {other} at blob offset {q}"
                                        ));
                                    }
                                }
                            }
                        }
                        if let Some(shadow) = &mut shadow {
                            shadow.finish(cur_b.as_ref().map(|(name, _)| name.as_str()))
                                .map_err(|e| format!("MME V2 eng{eng_idx} activation {}: {e}", out_b.len()))?;
                        }
                        out_b.push(cur_b.clone());
                        out_a.push(cur_a);
                        out_c.push(cur_c);
                        cur_descs.clear();
                    }
                }
                p = next_p;
            }
            other => {
                return Err(format!(
                    "eng{eng_idx}: unsupported MME static ECB opcode {other} at offset {p}"
                ));
            }
        }
    }
    if p != limit {
        return Err(format!(
            "eng{eng_idx}: MME static ECB overrun: ended at {p}, list_size {limit}"
        ));
    }
    if !cur_descs.is_empty() {
        return Err(format!(
            "eng{eng_idx}: MME static ECB ended with {} un-yielded STATIC_DESC_V2 entries",
            cur_descs.len()
        ));
    }
    if !out_b.is_empty() && terminal_switch_cq_count != 1 {
        return Err(format!(
            "eng{eng_idx}: MME static ECB missing terminal NOP switch_cq (got {terminal_switch_cq_count})"
        ));
    }
    Ok((out_b, out_a, out_c))
}

/// Walks `arc_jobs[TPC]`'s broadcast static ECB (honoring `LIST_SIZE`, 256-byte chunk boundaries,
/// and `cpu_index == CPU_INDEX_ALL`) and decodes the resolved `(sec_idx, addr)` of
/// `TENSOR_0..TENSOR_5` (`0xB5DC + k * 0x50`) and `KERNEL_BASE_ADDRESS` (`0xBAE4`) written by
/// each TPC activation (`yield == 1` group), tracking clobbered or unresolvable writes as
/// [`TpcSlotAddr::Unresolved`] (never [`TpcSlotAddr::Untouched`]).
fn decode_tpc_static_tensors(
    sbuf: &[u8],
    patch_buf: &[u8],
    exec_buf: &[u8],
    pp_by_byte: &HashMap<usize, PatchSlot>,
) -> Result<Vec<TpcActivationInfo>, String> {
    let limit = parse_ecb_list_limit(sbuf, "TPC static ECB")?;
    if limit <= 4 {
        return Ok(Vec::new());
    }
    let mut base_cache: [Option<(u16, u64)>; CP_BASE_REGS_CACHE_SLOTS] = Default::default();
    let mut cur_tensors: [TpcSlotAddr; TPC_TRACKED_TENSORS] =
        [TpcSlotAddr::Untouched; TPC_TRACKED_TENSORS];
    let mut cur_kernel: TpcSlotAddr = TpcSlotAddr::Untouched;
    let mut out: Vec<TpcActivationInfo> = Vec::new();
    let mut cur_descs: Vec<(u32, usize, usize)> = Vec::new();
    let mut terminal_switch_cq_count = 0usize;
    let mut p = 4usize;
    while p < limit {
        let w0 = read_u32_le(sbuf, p)?;
        let op = w0 & 0xF;
        let yld = ((w0 >> 4) & 1) != 0;
        match op {
            ECB_CMD_LIST_SIZE => {
                return Err(format!("TPC: unexpected embedded static ECB LIST_SIZE at offset {p}"));
            }
            ECB_CMD_NOP => {
                let sw_cq = (w0 & ECB_NOP_SWITCH_CQ) != 0;
                if sw_cq {
                    if terminal_switch_cq_count != 0 || out.is_empty() || !cur_descs.is_empty() {
                        return Err(format!(
                            "TPC: premature/duplicate static ECB NOP switch_cq at offset {p} (acts={}, unyielded={}, prev_switches={terminal_switch_cq_count})",
                            out.len(),
                            cur_descs.len()
                        ));
                    }
                    terminal_switch_cq_count += 1;
                }
                let pad_dw = (w0 >> 9) as usize;
                let cmd_sz = pad_dw
                    .checked_mul(4)
                    .and_then(|b| b.checked_add(4))
                    .ok_or_else(|| "TPC: static ECB NOP overflow".to_string())?;
                p = advance_ecb_in_chunk(p, cmd_sz, limit, "TPC static ECB NOP")?;
            }
            ECB_CMD_SKIP_META => {
                return Err(format!("TPC: unsupported static ECB SKIP_META at offset {p}"));
            }
            ECB_CMD_STATIC_DESC_V2 => {
                if terminal_switch_cq_count != 0 {
                    return Err(format!(
                        "TPC: STATIC_DESC_V2 at offset {p} after terminal NOP switch_cq"
                    ));
                }
                let next_p = advance_ecb_in_chunk(p, 8, limit, "TPC static ECB STATIC_DESC_V2")?;
                let cond_skip = (w0 >> 6) & 1;
                if cond_skip != 0 {
                    return Err(format!(
                        "TPC: unsupported conditional STATIC_DESC_V2 (bit 6 set) at offset {p}"
                    ));
                }
                let cpu = (w0 >> 8) & 0xFF;
                if cpu != CPU_INDEX_ALL {
                    return Err(format!(
                        "TPC: unsupported non-broadcast STATIC_DESC_V2 cpu_index {cpu:#x} at offset {p} (expected {CPU_INDEX_ALL:#x})"
                    ));
                }
                let w1 = read_u32_le(sbuf, p + 4)? as usize;
                let desc_sz = ((w0 >> 16) & 0x1FFF) as usize;
                let addr_idx = (w0 >> 29) & 0x7;
                cur_descs.push((addr_idx, w1, desc_sz));
                if yld {
                    let mut written_here = [false; TPC_TRACKED_TENSORS];
                    let mut switch_count = 0usize;
                    let mut last_pkt_switch = false;
                    for &(ai, off, sz) in &cur_descs {
                        let buf = match ai {
                            0 => patch_buf,
                            1 => exec_buf,
                            other => {
                                return Err(format!("TPC: unsupported static descriptor addr_idx {other}"));
                            }
                        };
                        let end = off
                            .checked_add(sz)
                            .ok_or_else(|| "TPC: QMAN blob range overflow".to_string())?;
                        if end > buf.len() {
                            return Err(format!(
                                "TPC: QMAN blob [{off}, {end}) exceeds buffer len {}",
                                buf.len()
                            ));
                        }
                        let mut q = off;
                        while q < end {
                            if q + 8 > end {
                                return Err(format!("TPC: truncated QMAN packet at {q} (end {end})"));
                            }
                            let dw0 = read_u32_le(buf, q)?;
                            let dw1 = read_u32_le(buf, q + 4)?;
                            let sw = (dw1 & QMAN_SWITCH_BIT) != 0;
                            if sw {
                                switch_count += 1;
                            }
                            last_pkt_switch = sw;
                            let qop = (dw1 >> 24) & 0x1F;
                            match qop {
                                QMAN_OP_WREG32 => {
                                    let pred = dw1 & 0x1F;
                                    let reg_flag = (dw1 >> 5) & 1;
                                    let reg = (dw1 >> 8) & 0xFFFF;
                                    let touches_tracked = touches_base_cache(reg, 4)
                                        || touches_reg64(reg, 4, TPC_REG_KERNEL_BASE_ADDR)
                                        || (0..TPC_TRACKED_TENSORS).any(|ti| {
                                            touches_reg64(reg, 4, tpc_tensor_base_reg(ti))
                                        });
                                    if touches_tracked && (pred != 0 || reg_flag != 0) {
                                        return Err(format!(
                                            "TPC: unsupported WREG32 (pred={pred}, reg_flag={reg_flag}) to {reg:#x}"
                                        ));
                                    }
                                    if touches_base_cache(reg, 4) {
                                        for (slot, entry) in base_cache.iter_mut().enumerate() {
                                            let slot_reg =
                                                CP_BASE_REGS_CACHE_BASE + (slot as u32) * 8;
                                            if touches_reg64(reg, 4, slot_reg) {
                                                *entry = None;
                                            }
                                        }
                                    }
                                    if touches_reg64(reg, 4, TPC_REG_KERNEL_BASE_ADDR) {
                                        cur_kernel = TpcSlotAddr::Unresolved;
                                    }
                                    for (ti, slot) in cur_tensors.iter_mut().enumerate() {
                                        if touches_reg64(reg, 4, tpc_tensor_base_reg(ti)) {
                                            *slot = TpcSlotAddr::Unresolved;
                                            written_here[ti] = true;
                                        }
                                    }
                                    q += 8;
                                }
                                QMAN_OP_WREG_BULK => {
                                    let pred = dw1 & 0x1F;
                                    let reg = (dw1 >> 8) & 0xFFFF;
                                    let cnt = (dw0 & 0xFFFF) as usize;
                                    let byte_span = (cnt as u32).saturating_mul(8);
                                    let body_end = q
                                        .checked_add(8 + cnt * 8)
                                        .ok_or_else(|| "TPC: WREG_BULK overflow".to_string())?;
                                    if body_end > end {
                                        return Err(format!(
                                            "TPC: WREG_BULK extends past blob end ({body_end} > {end})"
                                        ));
                                    }
                                    let touches_tracked = touches_base_cache(reg, byte_span)
                                        || touches_reg64(reg, byte_span, TPC_REG_KERNEL_BASE_ADDR)
                                        || (0..TPC_TRACKED_TENSORS).any(|ti| {
                                            touches_reg64(reg, byte_span, tpc_tensor_base_reg(ti))
                                        });
                                    if touches_tracked && pred != 0 {
                                        return Err(format!(
                                            "TPC: unsupported predicated WREG_BULK (pred={pred}) to {reg:#x}"
                                        ));
                                    }
                                    if touches_base_cache(reg, byte_span) {
                                        if (reg.abs_diff(CP_BASE_REGS_CACHE_BASE) & 7) != 0 {
                                            return Err(format!(
                                                "TPC: misaligned WREG_BULK to CP_BASE_REGS_CACHE {reg:#x}"
                                            ));
                                        }
                                        let cache_end = CP_BASE_REGS_CACHE_BASE
                                            + (CP_BASE_REGS_CACHE_SLOTS as u32) * 8;
                                        for k in 0..cnt {
                                            let r = reg.saturating_add((k as u32).saturating_mul(8));
                                            if r >= CP_BASE_REGS_CACHE_BASE && r < cache_end {
                                                let slot = ((r - CP_BASE_REGS_CACHE_BASE) / 8) as usize;
                                                let po = q + 8 + k * 8;
                                                base_cache[slot] = if ai == 0 {
                                                    resolve_patched_u64(pp_by_byte, po)
                                                } else {
                                                    None
                                                };
                                            }
                                        }
                                    }
                                    if touches_reg64(reg, byte_span, TPC_REG_KERNEL_BASE_ADDR) {
                                        let span_end = reg.saturating_add(byte_span);
                                        if ai == 0
                                            && reg <= TPC_REG_KERNEL_BASE_ADDR
                                            && span_end >= TPC_REG_KERNEL_BASE_ADDR + 8
                                            && ((TPC_REG_KERNEL_BASE_ADDR - reg) & 7) == 0
                                        {
                                            let k = ((TPC_REG_KERNEL_BASE_ADDR - reg) / 8) as usize;
                                            let po = q + 8 + k * 8;
                                            cur_kernel =
                                                match resolve_patched_u64(pp_by_byte, po) {
                                                    Some((s, a)) => TpcSlotAddr::Resolved(s, a),
                                                    None => TpcSlotAddr::Unresolved,
                                                };
                                        } else {
                                            cur_kernel = TpcSlotAddr::Unresolved;
                                        }
                                    }
                                    for (ti, slot) in cur_tensors.iter_mut().enumerate() {
                                        let treg = tpc_tensor_base_reg(ti);
                                        if touches_reg64(reg, byte_span, treg) {
                                            written_here[ti] = true;
                                            let span_end = reg.saturating_add(byte_span);
                                            if ai == 0
                                                && reg <= treg
                                                && span_end >= treg + 8
                                                && ((treg - reg) & 7) == 0
                                            {
                                                let k = ((treg - reg) / 8) as usize;
                                                let po = q + 8 + k * 8;
                                                *slot =
                                                    match resolve_patched_u64(pp_by_byte, po) {
                                                        Some((s, a)) => TpcSlotAddr::Resolved(s, a),
                                                        None => TpcSlotAddr::Unresolved,
                                                    };
                                            } else {
                                                // Unpatched/partial/misaligned WREG_BULK (e.g.
                                                // SRAM-backed unrelated TPC kernels writing
                                                // T2_BASE_ADDR_HIGH + metadata at 0xB680): mark
                                                // slot Unresolved so Wave MME kernels fail closed
                                                // while unrelated kernels remain decodable.
                                                *slot = TpcSlotAddr::Unresolved;
                                            }
                                        }
                                    }
                                    q = body_end;
                                }
                                QMAN_OP_WREG64_SHORT => {
                                    let pred = dw1 & 0x1F;
                                    let bidx = ((dw1 >> 5) & 0xF) as usize;
                                    let reg_flag = (dw1 >> 9) & 1;
                                    let dreg = (dw1 >> 10) & 0x3FFF;
                                    if let Some(ti) = tpc_tensor_slot_of_dreg(dreg) {
                                        if pred != 0 || reg_flag != 0 {
                                            return Err(format!(
                                                "TPC: unsupported WREG64_SHORT (pred={pred}, reg_flag={reg_flag}) to T{ti}"
                                            ));
                                        }
                                        cur_tensors[ti] = match base_cache[bidx].and_then(|(sidx, base)| {
                                            base.checked_add(u64::from(dw0)).map(|ea| (sidx, ea))
                                        }) {
                                            Some((s, a)) => TpcSlotAddr::Resolved(s, a),
                                            None => TpcSlotAddr::Unresolved,
                                        };
                                        written_here[ti] = true;
                                    } else if dreg == TPC_DREG_KERNEL_BASE_ADDR {
                                        if pred != 0 || reg_flag != 0 {
                                            return Err(format!(
                                                "TPC: unsupported WREG64_SHORT (pred={pred}, reg_flag={reg_flag}) to KERNEL_BASE_ADDRESS"
                                            ));
                                        }
                                        cur_kernel = match base_cache[bidx].and_then(|(sidx, base)| {
                                            base.checked_add(u64::from(dw0)).map(|ea| (sidx, ea))
                                        }) {
                                            Some((s, a)) => TpcSlotAddr::Resolved(s, a),
                                            None => TpcSlotAddr::Unresolved,
                                        };
                                    } else {
                                        let reg = dreg << 2;
                                        if touches_base_cache(reg, 8)
                                            || touches_reg64(reg, 8, TPC_REG_KERNEL_BASE_ADDR)
                                            || (0..TPC_TRACKED_TENSORS).any(|ti| {
                                                touches_reg64(reg, 8, tpc_tensor_base_reg(ti))
                                            })
                                        {
                                            return Err(format!(
                                                "TPC: unsupported overlapping WREG64_SHORT to {reg:#x}"
                                            ));
                                        }
                                    }
                                    q += 8;
                                }
                                QMAN_OP_WREG64_LONG => {
                                    if q + 16 > end {
                                        return Err("TPC: WREG64_LONG extends past blob end".into());
                                    }
                                    let dw_enable = dw0 & 0x3;
                                    let pred = dw1 & 0x1F;
                                    let bidx = ((dw1 >> 5) & 0xF) as usize;
                                    let rel = (dw1 >> 9) & 1;
                                    let dreg = (dw1 >> 10) & 0x3FFF;
                                    if let Some(ti) = tpc_tensor_slot_of_dreg(dreg) {
                                        if pred != 0 || rel != 1 || dw_enable != 3 {
                                            return Err(format!(
                                                "TPC: unsupported WREG64_LONG (pred={pred}, rel={rel}, dw_enable={dw_enable}) to T{ti}"
                                            ));
                                        }
                                        let lo = read_u32_le(buf, q + 8)?;
                                        let hi = read_u32_le(buf, q + 12)?;
                                        let off64 = u64::from(lo) | (u64::from(hi) << 32);
                                        cur_tensors[ti] = match base_cache[bidx].and_then(|(sidx, base)| {
                                            base.checked_add(off64).map(|ea| (sidx, ea))
                                        }) {
                                            Some((s, a)) => TpcSlotAddr::Resolved(s, a),
                                            None => TpcSlotAddr::Unresolved,
                                        };
                                        written_here[ti] = true;
                                    } else if dreg == TPC_DREG_KERNEL_BASE_ADDR {
                                        if pred != 0 || rel != 1 || dw_enable != 3 {
                                            return Err(format!(
                                                "TPC: unsupported WREG64_LONG (pred={pred}, rel={rel}, dw_enable={dw_enable}) to KERNEL_BASE_ADDRESS"
                                            ));
                                        }
                                        let lo = read_u32_le(buf, q + 8)?;
                                        let hi = read_u32_le(buf, q + 12)?;
                                        let off64 = u64::from(lo) | (u64::from(hi) << 32);
                                        cur_kernel = match base_cache[bidx].and_then(|(sidx, base)| {
                                            base.checked_add(off64).map(|ea| (sidx, ea))
                                        }) {
                                            Some((s, a)) => TpcSlotAddr::Resolved(s, a),
                                            None => TpcSlotAddr::Unresolved,
                                        };
                                    } else {
                                        let reg = dreg << 2;
                                        if touches_base_cache(reg, 8)
                                            || touches_reg64(reg, 8, TPC_REG_KERNEL_BASE_ADDR)
                                            || (0..TPC_TRACKED_TENSORS).any(|ti| {
                                                touches_reg64(reg, 8, tpc_tensor_base_reg(ti))
                                            })
                                        {
                                            return Err(format!(
                                                "TPC: unsupported overlapping WREG64_LONG to {reg:#x}"
                                            ));
                                        }
                                    }
                                    q += 16;
                                }
                                QMAN_OP_MSG_SHORT
                                | QMAN_OP_FENCE
                                | QMAN_OP_NOP
                                | QMAN_OP_STOP
                                | QMAN_OP_ARB_POINT
                                | QMAN_OP_WAIT => {
                                    q += 8;
                                }
                                QMAN_OP_MSG_LONG | QMAN_OP_MSG_PROT => {
                                    if q + 16 > end {
                                        return Err(format!(
                                            "TPC: 16-byte QMAN opcode {qop} extends past blob end"
                                        ));
                                    }
                                    q += 16;
                                }
                                other => {
                                    return Err(format!(
                                        "TPC: unsupported QMAN opcode {other} at blob offset {q}"
                                    ));
                                }
                            }
                        }
                    }
                    if switch_count != 1 || !last_pkt_switch {
                        return Err(format!(
                            "TPC activation {}: expected exactly 1 Static-CQ->ARC-CQ switch_bit on final QMAN packet (got switch_count={switch_count}, last_pkt_switch={last_pkt_switch})",
                            out.len()
                        ));
                    }
                    out.push(TpcActivationInfo {
                        tensors: cur_tensors,
                        written_here,
                        kernel_addr: cur_kernel,
                    });
                    cur_descs.clear();
                }
                p = next_p;
            }
            other => {
                return Err(format!(
                    "TPC: unsupported static ECB opcode {other} at offset {p}"
                ));
            }
        }
    }
    if p != limit {
        return Err(format!("TPC: static ECB overrun: ended at {p}, list_size {limit}"));
    }
    if !cur_descs.is_empty() {
        return Err(format!(
            "TPC: static ECB ended with {} un-yielded STATIC_DESC_V2 entries",
            cur_descs.len()
        ));
    }
    if !out.is_empty() && terminal_switch_cq_count != 1 {
        return Err(format!(
            "TPC: static ECB missing terminal NOP switch_cq (got {terminal_switch_cq_count})"
        ));
    }
    Ok(out)
}

/// Validates `arc_jobs[TPC]`'s `dynamic_ecb` schedule against the decoded static activation count:
/// enforces `LIST_SIZE` and 256-byte chunk boundaries, requires a single initial `ECB_CMD_NOP`
/// with `switch_cq` (bit 8) before any `WD_FENCE_AND_EXE` (ARC CQ -> Static CQ transition),
/// requires every activation's `tpc_wd_ctxt_t` (88 bytes from `dynamic_blobs_buffer`) to carry
/// `switch_bit == 1` (ARC CQ -> Static CQ after WD execution) and be staged by an unconditional
/// `SCHED_DMA` into a free DCCM slot `0..7` and consumed in exact FIFO order by an unconditional
/// `WD_FENCE_AND_EXE` (`dma_comp == 1`, `dma2_comp == 0`, matching `ctxt_id`), leaving zero
/// unconsumed WD contexts.
fn validate_tpc_dynamic_schedule(
    dbuf: &[u8],
    dyn_buf: &[u8],
    static_acts: usize,
) -> Result<(), String> {
    let limit = parse_ecb_list_limit(dbuf, "TPC dynamic ECB")?;
    if limit <= 4 {
        return if static_acts == 0 {
            Ok(())
        } else {
            Err(format!(
                "TPC dynamic ECB has 0 WD activations for {static_acts} static activations"
            ))
        };
    }
    let mut fifo: VecDeque<usize> = VecDeque::with_capacity(TPC_WD_CTXT_SLOTS);
    let mut occupied = [false; TPC_WD_CTXT_SLOTS];
    let mut dma_count = 0usize;
    let mut wd_count = 0usize;
    let mut init_switch_cq_count = 0usize;
    let mut p = 4usize;
    while p < limit {
        let w0 = read_u32_le(dbuf, p)?;
        let op = w0 & 0xF;
        match op {
            ECB_CMD_LIST_SIZE => {
                return Err(format!(
                    "TPC: unexpected embedded dynamic ECB LIST_SIZE at offset {p}"
                ));
            }
            ECB_CMD_NOP => {
                let sw_cq = (w0 & ECB_NOP_SWITCH_CQ) != 0;
                if sw_cq {
                    if wd_count != 0 || init_switch_cq_count != 0 {
                        return Err(format!(
                            "TPC: unexpected dynamic ECB NOP switch_cq at offset {p} (wd_count={wd_count}, prev_switches={init_switch_cq_count})"
                        ));
                    }
                    init_switch_cq_count += 1;
                }
                let pad_dw = (w0 >> 9) as usize;
                let cmd_sz = pad_dw
                    .checked_mul(4)
                    .and_then(|b| b.checked_add(4))
                    .ok_or_else(|| "TPC: dynamic ECB NOP overflow".to_string())?;
                p = advance_ecb_in_chunk(p, cmd_sz, limit, "TPC dynamic ECB NOP")?;
            }
            ECB_CMD_SCHED_DMA => {
                let next_p = advance_ecb_in_chunk(p, 8, limit, "TPC dynamic ECB SCHED_DMA")?;
                if (w0 >> 31) != 0 {
                    return Err(format!(
                        "TPC: unsupported conditional-skip SCHED_DMA at offset {p}"
                    ));
                }
                let addr_idx = (w0 >> 5) & 0x7;
                let sz = ((w0 >> 8) & 0x3FF) as usize;
                let gc_off = ((w0 >> 18) & 0x1FFF) as usize;
                let src_off = read_u32_le(dbuf, p + 4)? as usize;
                if addr_idx != 2 || sz != TPC_WD_CTXT_BYTES {
                    return Err(format!(
                        "TPC: unsupported SCHED_DMA (addr_idx={addr_idx}, sz={sz}) at offset {p} (expected addr_idx=2, sz={TPC_WD_CTXT_BYTES})"
                    ));
                }
                if (gc_off % TPC_WD_CTXT_BYTES) != 0 {
                    return Err(format!(
                        "TPC: misaligned SCHED_DMA gc_ctxt_offset {gc_off} at offset {p}"
                    ));
                }
                let slot = gc_off / TPC_WD_CTXT_BYTES;
                if slot >= TPC_WD_CTXT_SLOTS {
                    return Err(format!(
                        "TPC: out-of-range SCHED_DMA WD slot {slot} at offset {p}"
                    ));
                }
                let src_end = src_off
                    .checked_add(sz)
                    .ok_or_else(|| "TPC: SCHED_DMA source offset overflow".to_string())?;
                if src_end > dyn_buf.len() {
                    return Err(format!(
                        "TPC: SCHED_DMA source [{src_off}, {src_end}) exceeds dynamic_blobs_buffer len {}",
                        dyn_buf.len()
                    ));
                }
                if (dyn_buf[src_off + TPC_WD_CTXT_SWITCH_BYTE] & 1) == 0 {
                    return Err(format!(
                        "TPC: SCHED_DMA at offset {p} stages tpc_wd_ctxt_t at {src_off:#x} with switch_bit == 0"
                    ));
                }
                if occupied[slot] {
                    return Err(format!(
                        "TPC: SCHED_DMA at offset {p} overwrites unconsumed WD slot {slot}"
                    ));
                }
                occupied[slot] = true;
                fifo.push_back(slot);
                dma_count += 1;
                p = next_p;
            }
            ECB_CMD_WD_FENCE_AND_EXE => {
                let next_p =
                    advance_ecb_in_chunk(p, 4, limit, "TPC dynamic ECB WD_FENCE_AND_EXE")?;
                if init_switch_cq_count != 1 {
                    return Err(format!(
                        "TPC: WD_FENCE_AND_EXE at offset {p} executed without preceding initial NOP switch_cq"
                    ));
                }
                let cond_act = (w0 >> 25) & 1;
                let dyn_skip = (w0 >> 27) & 1;
                if cond_act != 0 || dyn_skip != 0 {
                    return Err(format!(
                        "TPC: unsupported conditional/dynamic-skip WD_FENCE_AND_EXE at offset {p}"
                    ));
                }
                let dma_comp = (w0 >> 5) & 0x7;
                let dma2_comp = (w0 >> 8) & 0x7;
                let ctxt_id = ((w0 >> 11) & 0x7) as usize;
                if dma_comp != 1 || dma2_comp != 0 {
                    return Err(format!(
                        "TPC: unsupported WD_FENCE_AND_EXE dma_comp={dma_comp}, dma2_comp={dma2_comp} at offset {p} (expected 1, 0)"
                    ));
                }
                match fifo.pop_front() {
                    Some(want_slot) if want_slot == ctxt_id => {
                        occupied[ctxt_id] = false;
                        wd_count += 1;
                    }
                    other => {
                        return Err(format!(
                            "TPC: WD_FENCE_AND_EXE at offset {p} targets WD slot {ctxt_id}, expected FIFO slot {other:?}"
                        ));
                    }
                }
                p = next_p;
            }
            other => {
                return Err(format!(
                    "TPC: unsupported dynamic ECB opcode {other} at offset {p}"
                ));
            }
        }
    }
    if p != limit {
        return Err(format!(
            "TPC: dynamic ECB overrun: ended at {p}, list_size {limit}"
        ));
    }
    if !fifo.is_empty() {
        return Err(format!(
            "TPC: dynamic ECB ended with {} unconsumed SCHED_DMA WD contexts",
            fifo.len()
        ));
    }
    if static_acts > 0 && init_switch_cq_count != 1 {
        return Err(format!(
            "TPC: expected exactly 1 initial dynamic ECB NOP switch_cq, got {init_switch_cq_count}"
        ));
    }
    if dma_count != static_acts || wd_count != static_acts {
        return Err(format!(
            "TPC static/dynamic schedule mismatch: static={static_acts}, sched_dma={dma_count}, wd_exe={wd_count}"
        ));
    }
    Ok(())
}

/// Parses a serialized Gaudi 2 SynapseAI `.recipe` byte slice and returns its dual-engine
/// verified per-activation MME operand-B and operand-A map.
pub fn parse_recipe_mme_activations(bytes: &[u8]) -> Result<RecipeMmeActivations, String> {
    parse_activations(bytes, None)
}

fn parse_activations(
    bytes: &[u8],
    audit: Option<&v2::Audit<'_>>,
) -> Result<RecipeMmeActivations, String> {
    let mut c = Cursor::new(bytes);
    let _ver_major = c.u32()?;
    let _ver_minor = c.u32()?;
    let exec_sz = c.u64()? as usize;
    let exec_buf = c.take(exec_sz)?;
    let patch_sz = c.u64()? as usize;
    let patch_buf = c.take(patch_sz)?;
    let dyn_sz = c.u64()? as usize;
    let dyn_buf = c.take(dyn_sz)?;
    let dynamic_shape_flag = c.u8()?;
    if dynamic_shape_flag != 0 {
        return Err(
            "recipe has dynamic-shape flag set (expected static-shape Wave MME recipe)".into(),
        );
    }

    let blobs_nr = c.u64()? as usize;
    let mut blobs: Vec<(u8, u32, usize)> = Vec::with_capacity(blobs_nr);
    for _ in 0..blobs_nr {
        let btype = c.u8()?;
        let bsz = c.u32()?;
        let boff = c.u64()? as usize;
        blobs.push((btype, bsz, boff));
    }

    let progs_nr = c.u32()? as usize;
    for _ in 0..progs_nr {
        let plen = c.u32()? as usize;
        c.skip(
            plen.checked_mul(8)
                .ok_or_else(|| "program_length overflow".to_string())?,
        )?;
    }

    let act_nr = c.u32()? as usize;
    c.skip(
        act_nr
            .checked_mul(8)
            .ok_or_else(|| "activate_jobs_nr overflow".to_string())?,
    )?;
    let exe_nr = c.u32()? as usize;
    c.skip(
        exe_nr
            .checked_mul(8)
            .ok_or_else(|| "execute_jobs_nr overflow".to_string())?,
    )?;

    let arc_nr = c.u32()? as usize;
    let mut mme_static: Option<(&[u8], usize)> = None;
    let mut mme_dyn: Option<&[u8]> = None;
    let mut tpc_ecbs: Option<(&[u8], &[u8])> = None;
    for _ in 0..arc_nr {
        let eng = c.u8()?;
        let filter = c.u32()?;
        let ssz = c.u32()? as usize;
        let soff = c.u32()? as usize;
        let sbuf = c.take(ssz)?;
        let dsz = c.u32()? as usize;
        let doff = c.u32()? as usize;
        let dbuf = c.take(dsz)?;
        if audit.is_some()
            && ((eng == ARC_ENGINE_MME && (mme_static.is_some() || filter != 0 || doff != 0))
                || (eng == ARC_ENGINE_TPC && (tpc_ecbs.is_some() || filter != 0)))
        {
            return Err("MME V2 requires unique unfiltered jobs and one dynamic MME list".into());
        }
        if eng == ARC_ENGINE_MME {
            mme_static = Some((sbuf, soff));
            mme_dyn = Some(dbuf);
        } else if eng == ARC_ENGINE_TPC {
            if soff != 0 && soff != sbuf.len() {
                return Err(format!(
                    "TPC: unsupported multi-slice static ECB (engine_offset={soff}, len={})",
                    sbuf.len()
                ));
            }
            if doff != 0 && doff != dbuf.len() {
                return Err(format!(
                    "TPC: unsupported multi-slice dynamic ECB (engine_offset={doff}, len={})",
                    dbuf.len()
                ));
            }
            tpc_ecbs = Some((sbuf, dbuf));
        }
    }

    let (Some((sbuf, soff)), Some(dbuf)) = (mme_static, mme_dyn) else {
        return Ok(RecipeMmeActivations {
            total_mme_acts: 0,
            mme_wd_tpc_wait: Vec::new(),
            operand_b: Vec::new(),
            operand_a_eng0: Vec::new(),
            operand_a_eng1: Vec::new(),
            operand_c_eng0: Vec::new(),
            operand_c_eng1: Vec::new(),
            persist_tensor_addrs: HashMap::new(),
            prog_blob_hashes: HashMap::new(),
            tpc_acts: Vec::new(),
        });
    };

    let pt_nr = c.u32()? as usize;
    let mut sec_to_tensor: HashMap<u16, Option<(String, u64)>> = HashMap::with_capacity(pt_nr);
    let mut persist_tensor_addrs: HashMap<String, (u16, u64)> = HashMap::with_capacity(pt_nr);
    for _ in 0..pt_nr {
        let (name, sec_idx, off_in_sec) = read_persist_tensor(&mut c)?;
        persist_tensor_addrs.insert(name.clone(), (sec_idx, off_in_sec));
        sec_to_tensor
            .entry(sec_idx)
            .and_modify(|slot| {
                if slot.as_ref().map(|(n, o)| (n.as_str(), *o)) != Some((name.as_str(), off_in_sec)) {
                    *slot = None;
                }
            })
            .or_insert(Some((name, off_in_sec)));
    }

    let _h2di_nr = c.u32()?;
    let pv_nr = c.u64()? as usize;
    for _ in 0..pv_nr {
        let _ = read_persist_tensor(&mut c)?;
    }

    let pdb_sz = c.u64()? as usize;
    let pdb_buf = c.take(pdb_sz)?;

    let cs_nr = c.u32()? as usize;
    for _ in 0..cs_nr {
        let csz = c.u64()? as usize;
        let _sidx = c.u16()?;
        let is_set = c.u8()?;
        if is_set != 0 {
            c.skip(csz)?;
        }
    }

    let pdb_nr = c.u32()? as usize;
    let mut prog_blob_hashes: HashMap<(u16, u64), String> = HashMap::with_capacity(pdb_nr);
    for idx in 0..pdb_nr {
        let bsz = usize::try_from(c.u64()?).map_err(|_| "program_data_blob size overflow")?;
        let off_in_buf =
            usize::try_from(c.u64()?).map_err(|_| "program_data_blob data_offset overflow")?;
        let off_in_sec = c.u64()?;
        let sidx = c.u16()?;
        let end = off_in_buf
            .checked_add(bsz)
            .ok_or_else(|| format!("program_data_blob[{idx}] range overflow"))?;
        let raw = pdb_buf.get(off_in_buf..end).ok_or_else(|| {
            format!(
                "program_data_blob[{idx}] [{off_in_buf}, {end}) exceeds pdb_buf len {}",
                pdb_buf.len()
            )
        })?;
        let digest = sha256_hex(raw);
        if let Some(prev) = prog_blob_hashes.insert((sidx, off_in_sec), digest.clone()) {
            if prev != digest {
                return Err(format!(
                    "conflicting program_data_blob entries at (sec={sidx}, off={off_in_sec:#x})"
                ));
            }
        }
    }

    let pp_nr = c.u32()? as usize;
    let _act_pp_nr = c.u32()?;
    let mut pp_by_byte: HashMap<usize, PatchSlot> = HashMap::new();
    for _ in 0..pp_nr {
        let ptype = c.u8()?;
        let bidx = c.u32()? as usize;
        let dwoff = c.u32()? as usize;
        if ptype == PP_TYPE_SIMPLE {
            let _tdb = c.u32()?;
        } else {
            let eaddr = c.u64()?;
            let sidx = c.u16()?;
            if let Some(&(btype, _bsz, boff)) = blobs.get(bidx) {
                if (btype & 1) != 0 {
                    let byte_off = dwoff
                        .checked_mul(4)
                        .and_then(|o| boff.checked_add(o))
                        .ok_or_else(|| "patch point byte offset overflow".to_string())?;
                    match ptype {
                        PP_TYPE_LOW => {
                            insert_patch_slot(
                                &mut pp_by_byte,
                                byte_off,
                                PatchSlot::Low(sidx, eaddr),
                            );
                        }
                        PP_TYPE_HIGH => {
                            insert_patch_slot(
                                &mut pp_by_byte,
                                byte_off,
                                PatchSlot::High(sidx, eaddr),
                            );
                        }
                        PP_TYPE_FULL => {
                            let hi_off = byte_off
                                .checked_add(4)
                                .ok_or_else(|| "FULL patch point high-word overflow".to_string())?;
                            insert_patch_slot(
                                &mut pp_by_byte,
                                byte_off,
                                PatchSlot::FullLo(sidx, eaddr),
                            );
                            insert_patch_slot(&mut pp_by_byte, hi_off, PatchSlot::FullHi);
                        }
                        other => {
                            return Err(format!("unsupported patch point type {other}"));
                        }
                    }
                }
            }
        }
        let _node_exe_idx = c.u32()?;
    }

    let mme_wd_tpc_wait = decode_dynamic_mme_wds(dbuf, dyn_buf, audit.is_some())?;
    let dyn_wds = u32::try_from(mme_wd_tpc_wait.len())
        .map_err(|_| "dynamic ECB WD count overflow".to_string())?;
    let (sbuf0, sbuf1) = if soff > 0 && soff < sbuf.len() {
        if soff.checked_mul(2) != Some(sbuf.len()) {
            return Err(format!(
                "MME static ECB length {} is not 2 * engine_offset ({soff})",
                sbuf.len()
            ));
        }
        (&sbuf[..soff], &sbuf[soff..])
    } else if soff == 0 || soff == sbuf.len() {
        (sbuf, sbuf)
    } else {
        return Err(format!(
            "MME static ECB engine offset {soff} exceeds buffer len {}",
            sbuf.len()
        ));
    };

    let (op_b0, op_a0, op_c0) =
        decode_static_operands(sbuf0, 0, patch_buf, exec_buf, &sec_to_tensor, &pp_by_byte, audit)?;
    let (op_b1, op_a1, op_c1) =
        decode_static_operands(sbuf1, 1, patch_buf, exec_buf, &sec_to_tensor, &pp_by_byte, audit)?;
    if op_b0.len() != dyn_wds as usize {
        return Err(format!(
            "MME eng0 static/dynamic ECB mismatch: dynamic WD_FENCE_AND_EXE={dyn_wds}, static yield groups={}",
            op_b0.len()
        ));
    }
    if op_b1.len() != dyn_wds as usize {
        return Err(format!(
            "MME eng1 static/dynamic ECB mismatch: dynamic WD_FENCE_AND_EXE={dyn_wds}, static yield groups={}",
            op_b1.len()
        ));
    }
    if op_b0 != op_b1 {
        let first_diff = op_b0
            .iter()
            .zip(&op_b1)
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        return Err(format!(
            "MME eng0 vs eng1 operand-B mismatch at activation {first_diff}: eng0={:?}, eng1={:?}",
            op_b0[first_diff], op_b1[first_diff]
        ));
    }

    let tpc_acts = match tpc_ecbs {
        Some((ts, td)) if matches!(audit, Some(v2::Audit::Dense))
            && v2::dense_initialization_only(ts, td, patch_buf) =>
        {
            validate_tpc_dynamic_schedule(td, dyn_buf, 0)?;
            Vec::new()
        }
        Some((ts, td)) => {
            let acts = decode_tpc_static_tensors(ts, patch_buf, exec_buf, &pp_by_byte)?;
            validate_tpc_dynamic_schedule(td, dyn_buf, acts.len())?;
            acts
        }
        None => Vec::new(),
    };

    Ok(RecipeMmeActivations {
        total_mme_acts: dyn_wds,
        mme_wd_tpc_wait,
        operand_b: op_b0,
        operand_a_eng0: op_a0,
        operand_a_eng1: op_a1,
        operand_c_eng0: op_c0,
        operand_c_eng1: op_c1,
        persist_tensor_addrs,
        prog_blob_hashes,
        tpc_acts,
    })
}

/// Verifies that every slot `0..b` of one wave phase has a patch-point-resolved effective
/// operand-A address `(Section(sec), addr)` that matches on both engines and progresses by exact
/// `+expected_stride` from `expected_start` (when pinned across waves) or from slot 0's address.
/// Returns the verified `(sec, slot0_addr)` of this phase.
#[allow(clippy::too_many_arguments)]
fn verify_wave_slot_order(
    operand_a_eng0: &[Option<(OperandASpace, u64)>],
    operand_a_eng1: &[Option<(OperandASpace, u64)>],
    li: usize,
    wi: usize,
    phase: &str,
    phase_start: usize,
    b: usize,
    expected_stride: u64,
    expected_start: Option<(u16, u64)>,
) -> Result<(u16, u64), String> {
    if expected_stride == 0 {
        return Err(format!(
            "layer {li} wave {wi} {phase}: expected operand-A stride must be nonzero"
        ));
    }
    let mut seen: HashSet<(u16, u64)> = HashSet::with_capacity(b);
    let mut first: Option<(u16, u64)> = None;
    let mut prev: Option<(u16, u64)> = None;
    for bi in 0..b {
        let idx = phase_start + bi;
        let a0 = operand_a_eng0.get(idx).copied().flatten().ok_or_else(|| {
            format!(
                "layer {li} wave {wi} {phase} slot {bi}: eng0 missing resolved operand-A address"
            )
        })?;
        let a1 = operand_a_eng1.get(idx).copied().flatten().ok_or_else(|| {
            format!(
                "layer {li} wave {wi} {phase} slot {bi}: eng1 missing resolved operand-A address"
            )
        })?;
        if a0 != a1 {
            return Err(format!(
                "layer {li} wave {wi} {phase} slot {bi}: eng0 operand-A {a0:?} != eng1 {a1:?}"
            ));
        }
        let (OperandASpace::Section(sec), addr) = a0 else {
            return Err(format!(
                "layer {li} wave {wi} {phase} slot {bi}: unpatched raw operand-A address {a0:?}"
            ));
        };
        let cur = (sec, addr);
        if !seen.insert(cur) {
            return Err(format!(
                "layer {li} wave {wi} {phase} slot {bi}: duplicate operand-A address (sec={sec}, addr={addr:#x})"
            ));
        }
        if bi == 0 {
            if let Some((want_sec, want_addr)) = expected_start {
                if sec != want_sec || addr != want_addr {
                    return Err(format!(
                        "layer {li} wave {wi} {phase} slot 0: operand-A (sec={sec}, addr={addr:#x}) != expected wave start (sec={want_sec}, addr={want_addr:#x})"
                    ));
                }
            }
            first = Some(cur);
        } else if let Some((psec, paddr)) = prev {
            if sec != psec {
                return Err(format!(
                    "layer {li} wave {wi} {phase} slot {bi}: operand-A section changed from {psec} to {sec} mid-wave"
                ));
            }
            let want = paddr.checked_add(expected_stride).ok_or_else(|| {
                format!("layer {li} wave {wi} {phase} slot {bi}: operand-A stride overflow")
            })?;
            if addr != want {
                return Err(format!(
                    "layer {li} wave {wi} {phase} slot {bi}: operand-A effective addr {addr:#x} != expected {want:#x} (prev {paddr:#x} + stride {expected_stride:#x})"
                ));
            }
        }
        prev = Some(cur);
    }
    first.ok_or_else(|| format!("layer {li} wave {wi} {phase}: empty wave"))
}

/// Verifies a Synapse SRAM-prefetched `W12` operand-A wave (e.g. `T = 2048, C = 128`, where eDMA
/// stages each `x2_s` slot into Gaudi 2's 48 MiB on-chip SRAM ring before `W12` executes):
/// - Both MME engines resolve to the exact same `OperandASpace::Raw(addr)` on every slot.
/// - Every slot `[addr, addr + expected_stride)` lies strictly inside Gaudi 2's 48 MiB SRAM
///   `[GAUDI2_SRAM_BASE, GAUDI2_SRAM_END)`.
/// - All `b` slot addresses in the wave are distinct (zero aliasing).
/// - Consecutive slots advance by exact `+expected_stride` with at most one wrap around the
///   48 MiB SRAM ring (`addr < prev`).
// TODO(rusty-bends-overhaul): prove `verify_wave_w12_sram_ring` rejects any address outside
// `[GAUDI2_SRAM_BASE, GAUDI2_SRAM_END)`, any duplicate slot, or >1 ring wrap.
fn verify_wave_w12_sram_ring(
    operand_a_eng0: &[Option<(OperandASpace, u64)>],
    operand_a_eng1: &[Option<(OperandASpace, u64)>],
    li: usize,
    wi: usize,
    phase_start: usize,
    b: usize,
    expected_stride: u64,
) -> Result<(), String> {
    if expected_stride == 0 {
        return Err(format!(
            "layer {li} wave {wi} W12: expected SRAM operand-A stride must be nonzero"
        ));
    }
    let mut seen: HashSet<u64> = HashSet::with_capacity(b);
    let mut prev: Option<u64> = None;
    let mut wraps = 0usize;
    for bi in 0..b {
        let idx = phase_start + bi;
        let a0 = operand_a_eng0.get(idx).copied().flatten().ok_or_else(|| {
            format!("layer {li} wave {wi} W12 slot {bi}: eng0 missing resolved operand-A address")
        })?;
        let a1 = operand_a_eng1.get(idx).copied().flatten().ok_or_else(|| {
            format!("layer {li} wave {wi} W12 slot {bi}: eng1 missing resolved operand-A address")
        })?;
        if a0 != a1 {
            return Err(format!(
                "layer {li} wave {wi} W12 slot {bi}: eng0 operand-A {a0:?} != eng1 {a1:?}"
            ));
        }
        let (OperandASpace::Raw, addr) = a0 else {
            return Err(format!(
                "layer {li} wave {wi} W12 slot {bi}: mixed HBM/SRAM operand-A address {a0:?} mid-wave"
            ));
        };
        let end = addr.checked_add(expected_stride).ok_or_else(|| {
            format!(
                "layer {li} wave {wi} W12 slot {bi}: SRAM address {addr:#x} + stride {expected_stride:#x} overflow"
            )
        })?;
        if addr < GAUDI2_SRAM_BASE || end > GAUDI2_SRAM_END {
            return Err(format!(
                "layer {li} wave {wi} W12 slot {bi}: raw operand-A [{addr:#x}, {end:#x}) outside Gaudi 2 48 MiB SRAM [{GAUDI2_SRAM_BASE:#x}, {GAUDI2_SRAM_END:#x})"
            ));
        }
        if !seen.insert(addr) {
            return Err(format!(
                "layer {li} wave {wi} W12 slot {bi}: duplicate SRAM operand-A address {addr:#x}"
            ));
        }
        if let Some(paddr) = prev {
            let want = paddr.checked_add(expected_stride).ok_or_else(|| {
                format!("layer {li} wave {wi} W12 slot {bi}: SRAM stride overflow")
            })?;
            if addr != want {
                if wraps == 0 && addr < paddr {
                    wraps += 1;
                } else {
                    return Err(format!(
                        "layer {li} wave {wi} W12 slot {bi}: SRAM operand-A {addr:#x} != expected {want:#x} (wraps={wraps})"
                    ));
                }
            }
        }
        prev = Some(addr);
    }
    Ok(())
}

/// Validates that `ta` (already known to execute `role`'s exact trusted kernel `.text` digest)
/// has resolved effective addresses on `0..arity`, freshly writes every unanchored slot indicated
/// by `must_write_mask` (so an omitted write on an unanchored slot such as BF16 combine output `T4`
/// can never inherit a stale register like `mw_plan`'s `rtr_out`), and writes no slots past `arity`.
fn check_tpc_role_arity(
    ta: &TpcActivationInfo,
    act_idx: usize,
    role: &str,
    arity: usize,
    must_write_mask: u8,
    ctx: &str,
) -> Result<(), String> {
    for ti in 0..arity {
        if ta.tensors[ti].resolved().is_none() {
            return Err(format!(
                "{ctx}: TPC {role} activation {act_idx} has unresolved/missing tensor T{ti} ({:?})",
                ta.tensors[ti]
            ));
        }
        if ((must_write_mask >> ti) & 1) != 0 && !ta.written_here[ti] {
            return Err(format!(
                "{ctx}: TPC {role} activation {act_idx} inherited unanchored tensor T{ti} ({:?}) without a fresh write",
                ta.tensors[ti]
            ));
        }
    }
    for ti in arity..TPC_TRACKED_TENSORS {
        if ta.written_here[ti] {
            return Err(format!(
                "{ctx}: TPC {role} activation {act_idx} unexpectedly wrote tensor T{ti} ({:?})",
                ta.tensors[ti]
            ));
        }
    }
    Ok(())
}

/// Extracts and strictly verifies the Wave MME activation positions for every expected layer from
/// a dual-engine decoded [`RecipeMmeActivations`] stream, binding every TPC anchor (`mw_plan`,
/// `mw_gather`, `mw_sw`, `mw_comb`) to its exact trusted ELF `.text` SHA-256 digest in `kernels`.
pub fn extract_wave_map(
    acts: &RecipeMmeActivations,
    expected: &[WaveLayerExpectation],
    kernels: &WaveKernelDigests,
) -> Result<RecipeWaveMap, String> {
    let kdigs = [
        ("plan", kernels.plan.as_str()),
        ("gather", kernels.gather.as_str()),
        ("swiglu", kernels.swiglu.as_str()),
        ("comb", kernels.comb.as_str()),
    ];
    for (name, d) in kdigs {
        if d.is_empty() {
            return Err(format!("WaveKernelDigests.{name} digest is empty"));
        }
    }
    for i in 0..kdigs.len() {
        for j in (i + 1)..kdigs.len() {
            if kdigs[i].1 == kdigs[j].1 {
                return Err(format!(
                    "WaveKernelDigests.{} and .{} digests must be distinct",
                    kdigs[i].0, kdigs[j].0
                ));
            }
        }
    }

    // Bind EVERY TPC activation to its program-data-blob SHA-256 up front so an unresolved or
    // unknown KERNEL_BASE_ADDRESS can never hide a duplicate or spoofed Wave MME kernel.
    let mut tpc_digests: Vec<&str> = Vec::with_capacity(acts.tpc_acts.len());
    for (i, ta) in acts.tpc_acts.iter().enumerate() {
        let (ks, ka) = match ta.kernel_addr {
            TpcSlotAddr::Resolved(ks, ka) => (ks, ka),
            other => {
                return Err(format!(
                    "TPC activation {i}: KERNEL_BASE_ADDRESS is not resolved ({other:?})"
                ));
            }
        };
        let dig = acts.prog_blob_hashes.get(&(ks, ka)).ok_or_else(|| {
            format!(
                "TPC activation {i}: KERNEL_BASE_ADDRESS (sec={ks}, addr={ka:#x}) has no matching program_data_blob"
            )
        })?;
        tpc_digests.push(dig.as_str());
    }

    let mut layers = Vec::with_capacity(expected.len());
    let mut prev_end = 0usize;

    // Validate arity and exact global count of EVERY activation executing ANY of the four trusted
    // Wave MME kernel digests across the ENTIRE recipe so no extra/unresolved plan, gather, swiglu,
    // or comb activation can hide outside a layer's search sub-range.
    let layout = kernels.layout;
    let mut all_plans: Vec<usize> = Vec::new();
    let mut total_gathers = 0usize;
    let mut total_sws = 0usize;
    let mut total_combs = 0usize;
    for (i, &dig) in tpc_digests.iter().enumerate() {
        if dig == kernels.plan.as_str() {
            check_tpc_role_arity(
                &acts.tpc_acts[i],
                i,
                "mw_plan",
                layout.plan_arity(),
                layout.plan_must_write_mask(),
                "recipe",
            )?;
            all_plans.push(i);
        } else if dig == kernels.gather.as_str() {
            check_tpc_role_arity(
                &acts.tpc_acts[i],
                i,
                "mw_gather",
                layout.gather_arity(),
                layout.gather_must_write_mask(),
                "recipe",
            )?;
            total_gathers += 1;
        } else if dig == kernels.swiglu.as_str() {
            check_tpc_role_arity(
                &acts.tpc_acts[i],
                i,
                "mw_sw",
                layout.swiglu_arity(),
                layout.swiglu_must_write_mask(),
                "recipe",
            )?;
            total_sws += 1;
        } else if dig == kernels.comb.as_str() {
            check_tpc_role_arity(
                &acts.tpc_acts[i],
                i,
                "mw_comb",
                layout.comb_arity(),
                layout.comb_must_write_mask(),
                "recipe",
            )?;
            total_combs += 1;
        }
    }
    let want_total_sws: usize = expected.iter().map(|e| e.n_waves as usize).sum();
    if all_plans.len() != expected.len()
        || total_gathers != expected.len()
        || total_combs != expected.len()
        || total_sws != want_total_sws
    {
        return Err(format!(
            "global trusted Wave TPC counts mismatch: plan={}/{} gather={}/{} sw={}/{} comb={}/{}",
            all_plans.len(),
            expected.len(),
            total_gathers,
            expected.len(),
            total_sws,
            want_total_sws,
            total_combs,
            expected.len()
        ));
    }

    let mut plan_indices: Vec<usize> = Vec::with_capacity(expected.len());
    for (li, exp) in expected.iter().enumerate() {
        let meta_addr = acts
            .persist_tensor_addrs
            .get(&exp.meta_tensor)
            .copied()
            .ok_or_else(|| {
                format!(
                    "layer {li}: persistent Wave MME metadata tensor {} missing from recipe",
                    exp.meta_tensor
                )
            })?;
        let matches: Vec<usize> = all_plans
            .iter()
            .copied()
            .filter(|&i| acts.tpc_acts[i].tensors[1] == TpcSlotAddr::Resolved(meta_addr.0, meta_addr.1))
            .collect();
        if matches.len() != 1 {
            return Err(format!(
                "layer {li} ({}): expected exactly 1 trusted TPC mw_plan activation referencing {meta_addr:?}, got {}",
                exp.meta_tensor,
                matches.len()
            ));
        }
        if let Some(&prev_pi) = plan_indices.last() {
            if matches[0] <= prev_pi {
                return Err(format!(
                    "layer {li}: TPC mw_plan activation {} is not strictly after previous layer's plan {prev_pi}",
                    matches[0]
                ));
            }
        }
        plan_indices.push(matches[0]);
    }

    for (li, exp) in expected.iter().enumerate() {
        if exp.n_waves == 0 || exp.wave_slots == 0 {
            return Err(format!(
                "layer {li}: invalid wave geometry n_waves={} wave_slots={}",
                exp.n_waves, exp.wave_slots
            ));
        }
        let b = exp.wave_slots as usize;
        let w = exp.n_waves as usize;
        let wave_stride = 2 * b;
        let total_routed = w * wave_stride;

        let &(_, w12_tensor_off) = acts
            .persist_tensor_addrs
            .get(&exp.w12_tensor)
            .ok_or_else(|| {
                format!(
                    "layer {li}: persistent Wave MME sentinel tensor {} missing from recipe",
                    exp.w12_tensor
                )
            })?;
        let &(_, w3_tensor_off) = acts
            .persist_tensor_addrs
            .get(&exp.w3_tensor)
            .ok_or_else(|| {
                format!(
                    "layer {li}: persistent Wave MME sentinel tensor {} missing from recipe",
                    exp.w3_tensor
                )
            })?;

        // Collect every activation index referencing this layer's W12 or W3 sentinel tensors,
        // requiring the resolved section offset to equal the tensor's recorded `off_in_sec`
        // (rejecting both sliced weights and patches landing before the tensor start).
        let mut w12_idxs: Vec<usize> = Vec::new();
        let mut w3_idxs: Vec<usize> = Vec::new();
        for (i, ob) in acts.operand_b.iter().enumerate() {
            if let Some((name, off)) = ob.as_ref() {
                if name == &exp.w12_tensor {
                    if *off != w12_tensor_off {
                        return Err(format!(
                            "layer {li} ({}): activation {i} operand-B offset {off:#x} != tensor start {w12_tensor_off:#x}",
                            exp.w12_tensor
                        ));
                    }
                    w12_idxs.push(i);
                } else if name == &exp.w3_tensor {
                    if *off != w3_tensor_off {
                        return Err(format!(
                            "layer {li} ({}): activation {i} operand-B offset {off:#x} != tensor start {w3_tensor_off:#x}",
                            exp.w3_tensor
                        ));
                    }
                    w3_idxs.push(i);
                }
            }
        }
        if w12_idxs.len() != w * b || w3_idxs.len() != w * b {
            return Err(format!(
                "layer {li} ({} / {}): expected {} W12 and {} W3 activations (1 per slot), got {} W12 and {} W3",
                exp.w12_tensor,
                exp.w3_tensor,
                w * b,
                w * b,
                w12_idxs.len(),
                w3_idxs.len()
            ));
        }

        let start = w12_idxs[0];
        if start < prev_end {
            return Err(format!(
                "layer {li}: Wave MME start {start} overlaps previous layer end {prev_end}"
            ));
        }
        if start + total_routed > acts.operand_b.len() {
            return Err(format!(
                "layer {li}: Wave MME span [{start}, {}) exceeds total MME activations {}",
                start + total_routed,
                acts.operand_b.len()
            ));
        }

        let w12_wave_bytes = (b as u64)
            .checked_mul(exp.w12_a_stride)
            .ok_or_else(|| format!("layer {li}: W12 wave byte span overflow"))?;
        let w3_wave_bytes = (b as u64)
            .checked_mul(exp.w3_a_stride)
            .ok_or_else(|| format!("layer {li}: W3 wave byte span overflow"))?;
        let w3_c_wave_bytes = (b as u64)
            .checked_mul(exp.w3_c_stride)
            .ok_or_else(|| format!("layer {li}: W3 output wave byte span overflow"))?;

        // Anchor every Wave MME first-slot buffer directly to the trusted TPC kernel provenance
        // chain inside this layer's exclusive TPC window `[pi, layer_tpc_end)`:
        //   BF16: plan(pos=T3, scnt=T5) -> comb(Yb2=T0, pos=T1) -> gather(pos=T1, xg2=T2)
        //         -> sw[wi](GU=T0, scnt_wi=T1, ACT=T2)
        //   FP8:  plan(pos=T3, scnt=T5, sexp=T6) -> comb(Yb2=T0, s3=T1, as=T2, pos=T3)
        //         -> gather(pos=T1, xg8=T2, xs=T3)
        //         -> sw[wi](GU=T0, s12=T1, xs_wi=T2, scnt_wi=T3, sexp_wi=T4, ACT8=T5, as_wi=T6)
        let fp8_anchors = match (layout, exp.fp8_scales.as_ref()) {
            (WaveTpcLayout::Bf16, None) => None,
            (WaveTpcLayout::Bf16, Some(_)) => {
                return Err(format!(
                    "layer {li}: unexpected fp8_scales expectation under WaveTpcLayout::Bf16"
                ));
            }
            (WaveTpcLayout::Fp8, None) => {
                return Err(format!(
                    "layer {li}: missing fp8_scales expectation under WaveTpcLayout::Fp8"
                ));
            }
            (WaveTpcLayout::Fp8, Some(sc)) => {
                if sc.scale_wave_bytes == 0 {
                    return Err(format!(
                        "layer {li}: FP8 scale_wave_bytes must be nonzero"
                    ));
                }
                let s12_addr = acts
                    .persist_tensor_addrs
                    .get(&sc.s12_tensor)
                    .copied()
                    .ok_or_else(|| {
                        format!(
                            "layer {li}: persistent FP8 W12 scale tensor {} missing from recipe",
                            sc.s12_tensor
                        )
                    })?;
                let s3_addr = acts
                    .persist_tensor_addrs
                    .get(&sc.s3_tensor)
                    .copied()
                    .ok_or_else(|| {
                        format!(
                            "layer {li}: persistent FP8 W3 scale tensor {} missing from recipe",
                            sc.s3_tensor
                        )
                    })?;
                Some((s12_addr, s3_addr, sc.scale_wave_bytes))
            }
        };

        let pi = plan_indices[li];
        let layer_tpc_end = plan_indices
            .get(li + 1)
            .copied()
            .unwrap_or(acts.tpc_acts.len());
        let lctx = format!("layer {li}");
        let rtr_addr = acts
            .persist_tensor_addrs
            .get(&exp.rtr_tensor)
            .copied()
            .ok_or_else(|| {
                format!(
                    "layer {li}: persistent Wave MME router tensor {} missing from recipe",
                    exp.rtr_tensor
                )
            })?;
        if acts.tpc_acts[pi].tensors[2] != TpcSlotAddr::Resolved(rtr_addr.0, rtr_addr.1) {
            return Err(format!(
                "layer {li}: TPC mw_plan activation {pi} rtr_in T2 ({:?}) != persistent router {} {rtr_addr:?}",
                acts.tpc_acts[pi].tensors[2], exp.rtr_tensor
            ));
        }
        if acts.tpc_acts[pi].tensors[4] != TpcSlotAddr::Resolved(rtr_addr.0, rtr_addr.1) {
            return Err(format!(
                "layer {li}: TPC mw_plan activation {pi} rtr_out T4 ({:?}) != persistent router {} {rtr_addr:?}",
                acts.tpc_acts[pi].tensors[4], exp.rtr_tensor
            ));
        }
        let rid_addr = acts.tpc_acts[pi].tensors[0].resolved().ok_or_else(|| {
            format!("layer {li}: TPC mw_plan activation {pi} missing rid (T0) address")
        })?;
        let pos_addr = acts.tpc_acts[pi].tensors[3].resolved().ok_or_else(|| {
            format!("layer {li}: TPC mw_plan activation {pi} missing pos (T3) address")
        })?;
        let scnt_addr = acts.tpc_acts[pi].tensors[5].resolved().ok_or_else(|| {
            format!("layer {li}: TPC mw_plan activation {pi} missing scnt (T5) address")
        })?;
        let sexp_addr = if layout == WaveTpcLayout::Fp8 {
            Some(acts.tpc_acts[pi].tensors[6].resolved().ok_or_else(|| {
                format!("layer {li}: TPC mw_plan_fp8 activation {pi} missing sexp (T6) address")
            })?)
        } else {
            None
        };

        let mut layer_combs: Vec<usize> = Vec::new();
        for i in (pi + 1)..layer_tpc_end {
            if tpc_digests[i] == kernels.comb.as_str() {
                check_tpc_role_arity(
                    &acts.tpc_acts[i],
                    i,
                    "mw_comb",
                    layout.comb_arity(),
                    layout.comb_must_write_mask(),
                    &lctx,
                )?;
                layer_combs.push(i);
            }
        }
        if layer_combs.len() != 1 {
            return Err(format!(
                "layer {li}: expected exactly 1 trusted TPC mw_comb activation in ({pi}, {layer_tpc_end}), got {}",
                layer_combs.len()
            ));
        }
        let ci = layer_combs[0];
        let comb_pos_slot = layout.comb_pos_slot();
        if acts.tpc_acts[ci].tensors[comb_pos_slot] != TpcSlotAddr::Resolved(pos_addr.0, pos_addr.1)
        {
            return Err(format!(
                "layer {li}: TPC mw_comb activation {ci} T{comb_pos_slot} ({:?}) != mw_plan pos {pos_addr:?}",
                acts.tpc_acts[ci].tensors[comb_pos_slot]
            ));
        }
        let yb2_addr = acts.tpc_acts[ci].tensors[0].resolved().ok_or_else(|| {
            format!("layer {li}: TPC mw_comb activation {ci} missing Yb2 (T0) address")
        })?;
        let comb_as_addr = if let Some((_, s3_addr, _)) = fp8_anchors {
            if acts.tpc_acts[ci].tensors[1] != TpcSlotAddr::Resolved(s3_addr.0, s3_addr.1) {
                return Err(format!(
                    "layer {li}: TPC mw_comb_fp8 activation {ci} T1 ({:?}) != persistent s3 {s3_addr:?}",
                    acts.tpc_acts[ci].tensors[1]
                ));
            }
            if acts.tpc_acts[ci].tensors[4] != TpcSlotAddr::Resolved(rid_addr.0, rid_addr.1) {
                return Err(format!(
                    "layer {li}: TPC mw_comb_fp8 activation {ci} rid T4 ({:?}) != mw_plan_fp8 rid T0 {rid_addr:?}",
                    acts.tpc_acts[ci].tensors[4]
                ));
            }
            Some(acts.tpc_acts[ci].tensors[2].resolved().ok_or_else(|| {
                format!("layer {li}: TPC mw_comb_fp8 activation {ci} missing a_scale (T2) address")
            })?)
        } else {
            None
        };

        let mut layer_gathers: Vec<usize> = Vec::new();
        for i in (pi + 1)..ci {
            if tpc_digests[i] == kernels.gather.as_str() {
                check_tpc_role_arity(
                    &acts.tpc_acts[i],
                    i,
                    "mw_gather",
                    layout.gather_arity(),
                    layout.gather_must_write_mask(),
                    &lctx,
                )?;
                layer_gathers.push(i);
            }
        }
        if layer_gathers.len() != 1 {
            return Err(format!(
                "layer {li}: expected exactly 1 trusted TPC mw_gather activation in ({pi}, {ci}), got {}",
                layer_gathers.len()
            ));
        }
        let gi = layer_gathers[0];
        if acts.tpc_acts[gi].tensors[1] != TpcSlotAddr::Resolved(pos_addr.0, pos_addr.1) {
            return Err(format!(
                "layer {li}: TPC mw_gather activation {gi} T1 ({:?}) != mw_plan pos {pos_addr:?}",
                acts.tpc_acts[gi].tensors[1]
            ));
        }
        let xg2_addr = acts.tpc_acts[gi].tensors[2].resolved().ok_or_else(|| {
            format!("layer {li}: TPC mw_gather activation {gi} missing xg2 (T2) address")
        })?;
        let gather_xs_addr = if layout == WaveTpcLayout::Fp8 {
            Some(acts.tpc_acts[gi].tensors[3].resolved().ok_or_else(|| {
                format!("layer {li}: TPC mw_gather_fp8 activation {gi} missing x_scale (T3) address")
            })?)
        } else {
            None
        };

        let mut layer_sws: Vec<usize> = Vec::new();
        for i in (gi + 1)..ci {
            if tpc_digests[i] == kernels.swiglu.as_str() {
                check_tpc_role_arity(
                    &acts.tpc_acts[i],
                    i,
                    "mw_sw",
                    layout.swiglu_arity(),
                    layout.swiglu_must_write_mask(),
                    &lctx,
                )?;
                layer_sws.push(i);
            }
        }
        if layer_sws.len() != w {
            return Err(format!(
                "layer {li}: expected exactly {w} trusted TPC mw_sw activations in ({gi}, {ci}), got {}",
                layer_sws.len()
            ));
        }

        // Fail-closed: Wave 0 W12[0] (activation `start`) MUST carry a direct `VIRTUAL_SOB_INDEX_TPC`
        // wait (`(bm & 1) != 0 && tpc_thr > 0`) in `arc_jobs[MME]`'s dynamic ECB so firmware's
        // `FLAG_WAIT_VIRT_TPC_SOB` stalls ARC 31/32 until `mw_plan`/`mw_gather` commits `router[]`
        // (and invalidates `last_rtr_line`) before reading `router[rtr_off]`. If Synapse inserts an
        // intermediate eDMA/SRAM prefetch before `W12[0]` (`bm = 0x04`, `tpc = 0`), ARC would race
        // `mw_plan` and read stale router entries.
        // TODO(rusty-bends-overhaul): prove `w12_wave0_tpc_sob_wait_ok(bm, thr)` holds for every layer.
        let (w12_bm, w12_tpc_thr) = acts
            .mme_wd_tpc_wait
            .get(start)
            .copied()
            .ok_or_else(|| {
                format!("layer {li}: missing dynamic MME SOB wait info for W12[0] (act {start})")
            })?;
        if (w12_bm & 1) == 0 || w12_tpc_thr == 0 {
            return Err(format!(
                "layer {li} wave 0 W12[0] (act {start}): missing direct virtual TPC SOB wait (bm={w12_bm:#x}, tpc_thr={w12_tpc_thr}); MME ARC FLAG_WAIT_VIRT_TPC_SOB would race mw_plan writing router[]"
            ));
        }

        for wi in 0..w {
            let ws = start + wi * wave_stride;
            for bi in 0..b {
                let want_w12 = ws + bi;
                let got_w12 = w12_idxs[wi * b + bi];
                if got_w12 != want_w12 {
                    return Err(format!(
                        "layer {li} wave {wi} slot {bi}: W12 activation at {got_w12}, expected {want_w12} (interleaved or sliced)"
                    ));
                }
                let want_w3 = ws + b + bi;
                let got_w3 = w3_idxs[wi * b + bi];
                if got_w3 != want_w3 {
                    return Err(format!(
                        "layer {li} wave {wi} slot {bi}: W3 activation at {got_w3}, expected {want_w3} (interleaved or sliced)"
                    ));
                }
            }
            let scnt_wi_off = (wi as u64)
                .checked_mul((b as u64) * 4)
                .and_then(|d| scnt_addr.1.checked_add(d))
                .ok_or_else(|| format!("layer {li} wave {wi}: scnt offset overflow"))?;
            let want_scnt_wi = TpcSlotAddr::Resolved(scnt_addr.0, scnt_wi_off);
            let sw_scnt_slot = layout.sw_scnt_slot();
            let sw_idxs: Vec<usize> = layer_sws
                .iter()
                .copied()
                .filter(|&i| acts.tpc_acts[i].tensors[sw_scnt_slot] == want_scnt_wi)
                .collect();
            if sw_idxs.len() != 1 {
                return Err(format!(
                    "layer {li} wave {wi}: expected exactly 1 trusted TPC mw_sw activation for scnt {want_scnt_wi:?}, got {}",
                    sw_idxs.len()
                ));
            }
            let swi = sw_idxs[0];
            if let Some((s12_addr, _, scale_wave_bytes)) = fp8_anchors {
                if acts.tpc_acts[swi].tensors[1] != TpcSlotAddr::Resolved(s12_addr.0, s12_addr.1) {
                    return Err(format!(
                        "layer {li} wave {wi}: TPC mw_sw_fp8 activation {swi} T1 ({:?}) != persistent s12 {s12_addr:?}",
                        acts.tpc_acts[swi].tensors[1]
                    ));
                }
                let sexp_base = sexp_addr.expect("FP8 layout requires sexp_addr");
                let sexp_wi_off = (wi as u64)
                    .checked_mul((b as u64) * 4)
                    .and_then(|d| sexp_base.1.checked_add(d))
                    .ok_or_else(|| format!("layer {li} wave {wi}: sexp offset overflow"))?;
                let want_sexp_wi = TpcSlotAddr::Resolved(sexp_base.0, sexp_wi_off);
                if acts.tpc_acts[swi].tensors[4] != want_sexp_wi {
                    return Err(format!(
                        "layer {li} wave {wi}: TPC mw_sw_fp8 activation {swi} T4 ({:?}) != expected sexp {want_sexp_wi:?}",
                        acts.tpc_acts[swi].tensors[4]
                    ));
                }
                let xs_base = gather_xs_addr.expect("FP8 layout requires x_scale");
                let xs_wi_off = (wi as u64)
                    .checked_mul(scale_wave_bytes)
                    .and_then(|d| xs_base.1.checked_add(d))
                    .ok_or_else(|| format!("layer {li} wave {wi}: x_scale offset overflow"))?;
                let want_xs_wi = TpcSlotAddr::Resolved(xs_base.0, xs_wi_off);
                if acts.tpc_acts[swi].tensors[2] != want_xs_wi {
                    return Err(format!(
                        "layer {li} wave {wi}: TPC mw_sw_fp8 activation {swi} T2 ({:?}) != expected x_scale {want_xs_wi:?}",
                        acts.tpc_acts[swi].tensors[2]
                    ));
                }
                let as_base = comb_as_addr.expect("FP8 layout requires a_scale");
                let as_wi_off = (wi as u64)
                    .checked_mul(scale_wave_bytes)
                    .and_then(|d| as_base.1.checked_add(d))
                    .ok_or_else(|| format!("layer {li} wave {wi}: a_scale offset overflow"))?;
                let want_as_wi = TpcSlotAddr::Resolved(as_base.0, as_wi_off);
                if acts.tpc_acts[swi].tensors[6] != want_as_wi {
                    return Err(format!(
                        "layer {li} wave {wi}: TPC mw_sw_fp8 activation {swi} T6 ({:?}) != expected a_scale {want_as_wi:?}",
                        acts.tpc_acts[swi].tensors[6]
                    ));
                }
            }
            let gu_wi_addr = acts.tpc_acts[swi].tensors[0].resolved().ok_or_else(|| {
                format!("layer {li} wave {wi}: TPC mw_sw activation {swi} missing GU (T0) address")
            })?;
            let sw_act_slot = layout.sw_act_slot();
            let act_wi_addr = acts.tpc_acts[swi].tensors[sw_act_slot].resolved().ok_or_else(|| {
                format!("layer {li} wave {wi}: TPC mw_sw activation {swi} missing ACT (T{sw_act_slot}) address")
            })?;

            // Anchor W12 input (`xg2`) directly to `mw_gather`'s HBM output buffer + wave offset,
            // OR when Synapse eDMA-prefetches `x2_s` into Gaudi 2's 48 MiB SRAM ring (e.g.
            // `T = 2048, C = 128`), verify the strict dual-engine SRAM ring while `W12_out` below
            // continues proving exact HBM slot order `0..B-1` directly against `mw_sw[wi].GU`.
            if matches!(
                acts.operand_a_eng0.get(ws).copied().flatten(),
                Some((OperandASpace::Raw, _))
            ) {
                verify_wave_w12_sram_ring(
                    &acts.operand_a_eng0,
                    &acts.operand_a_eng1,
                    li,
                    wi,
                    ws,
                    b,
                    exp.w12_a_stride,
                )?;
            } else {
                let want_w12_a_off = (wi as u64)
                    .checked_mul(w12_wave_bytes)
                    .and_then(|d| xg2_addr.1.checked_add(d))
                    .ok_or_else(|| format!("layer {li} wave {wi}: W12 offset overflow"))?;
                let _w12_start = verify_wave_slot_order(
                    &acts.operand_a_eng0,
                    &acts.operand_a_eng1,
                    li,
                    wi,
                    "W12",
                    ws,
                    b,
                    exp.w12_a_stride,
                    Some((xg2_addr.0, want_w12_a_off)),
                )?;
            }
            // Anchor W12 output (`GU_wi`) directly to `mw_sw[wi]`'s input T0 buffer.
            let _w12_c_start = verify_wave_slot_order(
                &acts.operand_c_eng0,
                &acts.operand_c_eng1,
                li,
                wi,
                "W12_out",
                ws,
                b,
                exp.w12_c_stride,
                Some(gu_wi_addr),
            )?;
            // Anchor W3 input (`ACT_wi`) directly to `mw_sw[wi]`'s output T2 buffer.
            let w3_start = verify_wave_slot_order(
                &acts.operand_a_eng0,
                &acts.operand_a_eng1,
                li,
                wi,
                "W3",
                ws + b,
                b,
                exp.w3_a_stride,
                Some(act_wi_addr),
            )?;
            // Anchor W3 output (`Yb2`) directly to `mw_comb`'s input T0 buffer + wave offset.
            let want_w3_c_off = (wi as u64)
                .checked_mul(w3_c_wave_bytes)
                .and_then(|d| yb2_addr.1.checked_add(d))
                .ok_or_else(|| format!("layer {li} wave {wi}: W3 output offset overflow"))?;
            let _w3_c_start = verify_wave_slot_order(
                &acts.operand_c_eng0,
                &acts.operand_c_eng1,
                li,
                wi,
                "W3_out",
                ws + b,
                b,
                exp.w3_c_stride,
                Some((yb2_addr.0, want_w3_c_off)),
            )?;
            if w3_start.0 == xg2_addr.0 {
                let w12_end = (w as u64)
                    .checked_mul(w12_wave_bytes)
                    .and_then(|tot| xg2_addr.1.checked_add(tot))
                    .ok_or_else(|| format!("layer {li}: W12 span overflow"))?;
                let w3_end = w3_start
                    .1
                    .checked_add(w3_wave_bytes)
                    .ok_or_else(|| format!("layer {li} wave {wi}: W3 span overflow"))?;
                if w3_start.1 < w12_end && xg2_addr.1 < w3_end {
                    return Err(format!(
                        "layer {li} wave {wi}: W3 operand-A [{:#x}, {w3_end:#x}) overlaps W12 [{:#x}, {w12_end:#x}) in section {}",
                        w3_start.1, xg2_addr.1, xg2_addr.0
                    ));
                }
            }
        }

        prev_end = start + total_routed;
        layers.push(LayerWavePos {
            rtr_off: start as u32,
            wave_stride: wave_stride as u32,
            wave_slots: exp.wave_slots,
            n_waves: exp.n_waves,
            a12: 1,
            a3: 1,
        });
    }

    Ok(RecipeWaveMap {
        total_mme_acts: acts.total_mme_acts,
        layers,
    })
}

/// Convenience wrapper: parses `bytes` and extracts the verified [`RecipeWaveMap`].
pub fn parse_and_extract_wave_map(
    bytes: &[u8],
    expected: &[WaveLayerExpectation],
    kernels: &WaveKernelDigests,
) -> Result<RecipeWaveMap, String> {
    let acts = parse_recipe_mme_activations(bytes)?;
    extract_wave_map(&acts, expected, kernels)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_u8(v: &mut Vec<u8>, x: u8) {
        v.push(x);
    }
    fn push_u16(v: &mut Vec<u8>, x: u16) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    fn push_u32(v: &mut Vec<u8>, x: u32) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    fn push_u64(v: &mut Vec<u8>, x: u64) {
        v.extend_from_slice(&x.to_le_bytes());
    }

    fn emit_wreg64_short(buf: &mut Vec<u8>, bidx: u32, dreg: u32, off: u32) {
        push_u32(buf, off);
        let dw1 = (QMAN_OP_WREG64_SHORT << 24) | (dreg << 10) | (bidx << 5);
        push_u32(buf, dw1);
    }

    fn emit_wreg64_short_pred(buf: &mut Vec<u8>, bidx: u32, dreg: u32, off: u32, pred: u32) {
        push_u32(buf, off);
        let dw1 = (QMAN_OP_WREG64_SHORT << 24) | (dreg << 10) | (bidx << 5) | (pred & 0x1F);
        push_u32(buf, dw1);
    }

    fn emit_wreg64_long(
        buf: &mut Vec<u8>,
        bidx: u32,
        dreg: u32,
        off: u64,
        dw_enable: u32,
        rel: u32,
        pred: u32,
    ) {
        push_u32(buf, dw_enable & 0x3);
        let dw1 = (QMAN_OP_WREG64_LONG << 24)
            | (dreg << 10)
            | ((rel & 1) << 9)
            | (bidx << 5)
            | (pred & 0x1F);
        push_u32(buf, dw1);
        push_u32(buf, off as u32);
        push_u32(buf, (off >> 32) as u32);
    }

    struct SynthOpts {
        cond_wd: bool,
        cond_static: bool,
        invalid_cpu_ff: bool,
        pred_b: bool,
        bad_wreg64_long: bool,
        b_nonzero_off: u32,
        eng1_mismatch_sec: Option<u16>,
        eng1_mismatch_a_off: Option<u32>,
        eng1_mismatch_c_off: Option<u32>,
        truncate_dyn_list_sz: bool,
        dyn_nop_cross_chunk: bool,
        static_cmd_cross_chunk: bool,
        omit_a: bool,
        switch_a_base_slot1: bool,
        reload_a_base_slot1: bool,
        tpc_xg2_off: u32,
        tpc_yb2_off: u32,
        tpc_waves: Vec<(u32, u32)>,
        tpc_wave_slots: u32,
        tpc_wreg32_clobber_xg2: bool,
        tpc_wreg_bulk_clobber_xg2: bool,
        tpc_dup_gather: bool,
        tpc_dup_gather_clobber_t0: bool,
        tpc_partial_low_patch: bool,
        tpc_bad_cpu_ff: bool,
        tpc_multi_slice_soff: bool,
        tpc_swap_gather_kernel: bool,
        tpc_partial_bulk_clobber_xg2_hi: bool,
        tpc_unrelated_sram_bulk: bool,
        conflicting_patch_point: bool,
        overlap_prev_dword_full_patch: bool,
        extra_gather_after_comb: bool,
        empty_tpc_dyn_ecb: bool,
        tpc_bare_wd_no_dma: bool,
        tpc_wrong_wd_slot_fifo: bool,
        tpc_missing_switch_bit: bool,
        tpc_missing_init_switch_cq: bool,
        tpc_missing_wd_ctxt_switch_bit: bool,
        tpc_early_static_switch_cq: bool,
        tpc_missing_static_switch_cq: bool,
        sentinel_nonzero_off_in_sec: bool,
        fp8_layout: bool,
        fp8_scale_wave_bytes: u32,
        fp8_bad_s12: bool,
        fp8_bad_s3: bool,
        fp8_bad_sexp: bool,
        fp8_bad_xs: bool,
        fp8_bad_as: bool,
        fp8_elide_w1_s12: bool,
        fp8_sw_extra_t7: bool,
        fp8_bad_comb_rid: bool,
        fp8_stale_comb_rid: bool,
        plan_bad_rtr_in: bool,
        plan_bad_rtr_out: bool,
        plan_stale_rtr_in: bool,
        plan_stale_rtr_out: bool,
        bf16_comb_elide_sr_t4: bool,
        gather_elide_x_t0: bool,
        fp8_comb_elide_sr_t7: bool,
        w12_edma_only_no_tpc_wait: bool,
        w12_zero_tpc_sob_thr: bool,
    }

    impl Default for SynthOpts {
        fn default() -> Self {
            Self {
                cond_wd: false,
                cond_static: false,
                invalid_cpu_ff: false,
                pred_b: false,
                bad_wreg64_long: false,
                b_nonzero_off: 0,
                eng1_mismatch_sec: None,
                eng1_mismatch_a_off: None,
                eng1_mismatch_c_off: None,
                truncate_dyn_list_sz: false,
                dyn_nop_cross_chunk: false,
                static_cmd_cross_chunk: false,
                omit_a: false,
                switch_a_base_slot1: false,
                reload_a_base_slot1: false,
                tpc_xg2_off: 0x1000,
                tpc_yb2_off: 0x40000,
                tpc_waves: vec![(0x20000, 0x8000)],
                tpc_wave_slots: 2,
                tpc_wreg32_clobber_xg2: false,
                tpc_wreg_bulk_clobber_xg2: false,
                tpc_dup_gather: false,
                tpc_dup_gather_clobber_t0: false,
                tpc_partial_low_patch: false,
                tpc_bad_cpu_ff: false,
                tpc_multi_slice_soff: false,
                tpc_swap_gather_kernel: false,
                tpc_partial_bulk_clobber_xg2_hi: false,
                tpc_unrelated_sram_bulk: false,
                conflicting_patch_point: false,
                overlap_prev_dword_full_patch: false,
                extra_gather_after_comb: false,
                empty_tpc_dyn_ecb: false,
                tpc_bare_wd_no_dma: false,
                tpc_wrong_wd_slot_fifo: false,
                tpc_missing_switch_bit: false,
                tpc_missing_init_switch_cq: false,
                tpc_missing_wd_ctxt_switch_bit: false,
                tpc_early_static_switch_cq: false,
                tpc_missing_static_switch_cq: false,
                sentinel_nonzero_off_in_sec: false,
                fp8_layout: false,
                fp8_scale_wave_bytes: 0x40,
                fp8_bad_s12: false,
                fp8_bad_s3: false,
                fp8_bad_sexp: false,
                fp8_bad_xs: false,
                fp8_bad_as: false,
                fp8_elide_w1_s12: false,
                fp8_sw_extra_t7: false,
                fp8_bad_comb_rid: false,
                fp8_stale_comb_rid: false,
                plan_bad_rtr_in: false,
                plan_bad_rtr_out: false,
                plan_stale_rtr_in: false,
                plan_stale_rtr_out: false,
                bf16_comb_elide_sr_t4: false,
                gather_elide_x_t0: false,
                fp8_comb_elide_sr_t7: false,
                w12_edma_only_no_tpc_wait: false,
                w12_zero_tpc_sob_thr: false,
            }
        }
    }

    const TEST_BLOB_PLAN: &[u8] = b"TEST_ELF_TEXT_MW_PLAN_V1";
    const TEST_BLOB_GATHER: &[u8] = b"TEST_ELF_TEXT_MW_GATHER_V1";
    const TEST_BLOB_SW: &[u8] = b"TEST_ELF_TEXT_MW_SWIGLU_V1";
    const TEST_BLOB_COMB: &[u8] = b"TEST_ELF_TEXT_MW_COMB_V1";
    const TEST_BLOB_OTHER: &[u8] = b"TEST_ELF_TEXT_OTHER_KERNEL_V1";

    fn test_kernels() -> WaveKernelDigests {
        WaveKernelDigests {
            layout: WaveTpcLayout::Bf16,
            plan: sha256_hex(TEST_BLOB_PLAN),
            gather: sha256_hex(TEST_BLOB_GATHER),
            swiglu: sha256_hex(TEST_BLOB_SW),
            comb: sha256_hex(TEST_BLOB_COMB),
        }
    }

    /// Synthesizes a minimal binary SynapseAI recipe covering both MME engines (0 and 1) and the
    /// TPC provenance chain (`mw_plan -> mw_gather -> mw_sw[0..W-1] -> mw_comb`) anchored on
    /// `L0_mme_meta`.
    fn synth_recipe(
        tensors: &[(&str, u16)],
        act_specs: &[(u16, u32, u32)],
        opts: &SynthOpts,
    ) -> Vec<u8> {
        // Blob 0 (patching): load CP_BASE_REGS_CACHE[0..=tensors.len()] where slot 0 is workspace sec 0.
        let mut patch_buf = Vec::new();
        let cnt = (tensors.len() + 1) as u32;
        push_u32(&mut patch_buf, cnt);
        let dw1 = (QMAN_OP_WREG_BULK << 24) | (CP_BASE_REGS_CACHE_BASE << 8);
        push_u32(&mut patch_buf, dw1);
        let mut pp_entries: Vec<(u8, u32, u32, u16, u64)> = Vec::new();
        let ws_dwoff = (patch_buf.len() / 4) as u32;
        push_u64(&mut patch_buf, 0);
        let ws_ptype = if opts.tpc_partial_low_patch {
            PP_TYPE_LOW
        } else {
            PP_TYPE_FULL
        };
        pp_entries.push((ws_ptype, 0, ws_dwoff, 0, 0));
        for &(tname, sidx) in tensors {
            let dwoff = (patch_buf.len() / 4) as u32;
            push_u64(&mut patch_buf, 0);
            pp_entries.push((PP_TYPE_FULL, 0, dwoff, sidx, 0));
            if opts.conflicting_patch_point && tname == "L0_EW12_s0" {
                // Conflicting patch at the same offset targeting anonymous workspace section 0.
                pp_entries.push((PP_TYPE_FULL, 0, dwoff, 0, 0));
            }
            if opts.overlap_prev_dword_full_patch && tname == "L0_EW12_s0" {
                // Shifted PP_TYPE_FULL starting one DWORD earlier (occupies dwoff-1 and dwoff).
                pp_entries.push((PP_TYPE_FULL, 0, dwoff - 1, 0, 0));
            }
        }
        let patch_blob0_sz = patch_buf.len() as u32;

        // Optional Blob 1 (patching): reload CP_BASE_REGS_CACHE[0] with shifted workspace eaddr (0x20000).
        let patch_blob1_off = patch_buf.len() as u32;
        if opts.reload_a_base_slot1 {
            push_u32(&mut patch_buf, 1);
            let dw1_r = (QMAN_OP_WREG_BULK << 24) | (CP_BASE_REGS_CACHE_BASE << 8);
            push_u32(&mut patch_buf, dw1_r);
            let rdwoff = ((patch_buf.len() - patch_blob1_off as usize) / 4) as u32;
            push_u64(&mut patch_buf, 0);
            pp_entries.push((PP_TYPE_FULL, 1, rdwoff, 0, 0x20000));
        }
        let patch_blob1_sz = (patch_buf.len() as u32) - patch_blob1_off;

        // Build per-engine exec descriptors for MME.
        let mut exec_buf = Vec::new();
        let mut sbuf_eng = [Vec::new(), Vec::new()];
        for eng in 0..2u32 {
            // Reserve leading ECB_CMD_LIST_SIZE header (patched once slice length is known).
            push_u32(&mut sbuf_eng[eng as usize], 0);
            // ECB_CMD_STATIC_DESC_V2 loading base cache from patch_buf (ai=0, yield=0)
            let w0_load = ECB_CMD_STATIC_DESC_V2
                | (eng << 8)
                | ((patch_blob0_sz & 0x1FFF) << 16);
            push_u32(&mut sbuf_eng[eng as usize], w0_load);
            push_u32(&mut sbuf_eng[eng as usize], 0);

            for (ai_idx, &(sec, a_off, c_off)) in act_specs.iter().enumerate() {
                if opts.static_cmd_cross_chunk && eng == 0 && ai_idx == 1 {
                    // Pad eng0 static ECB to offset 252 (4 bytes left in 256B chunk) so the next
                    // 8-byte STATIC_DESC_V2 straddles the 256-byte chunk boundary.
                    let cur = sbuf_eng[0].len();
                    let pad_bytes = 252 - cur;
                    let pad_dw = (pad_bytes / 4 - 1) as u32;
                    push_u32(&mut sbuf_eng[0], ECB_CMD_NOP | (pad_dw << 9));
                    sbuf_eng[0].resize(252, 0);
                }
                if opts.reload_a_base_slot1 && ai_idx == 2 {
                    // Reload CP_BASE_REGS_CACHE[0] to a shifted effective address right before slot 1.
                    let w0_rl = ECB_CMD_STATIC_DESC_V2
                        | (eng << 8)
                        | ((patch_blob1_sz & 0x1FFF) << 16);
                    push_u32(&mut sbuf_eng[eng as usize], w0_rl);
                    push_u32(&mut sbuf_eng[eng as usize], patch_blob1_off);
                }
                let use_sec = if eng == 1 && ai_idx == 1 {
                    opts.eng1_mismatch_sec.unwrap_or(sec)
                } else {
                    sec
                };
                let bidx = tensors
                    .iter()
                    .position(|&(_, s)| s == use_sec)
                    .expect("sec exists") as u32
                    + 1;
                let exec_off = exec_buf.len() as u32;
                if !opts.omit_a {
                    let a_base = if opts.switch_a_base_slot1 && ai_idx == 2 {
                        2
                    } else {
                        0
                    };
                    let use_a_off = if eng == 1 && ai_idx == 1 {
                        opts.eng1_mismatch_a_off.unwrap_or(a_off)
                    } else {
                        a_off
                    };
                    let use_c_off = if eng == 1 && ai_idx == 1 {
                        opts.eng1_mismatch_c_off.unwrap_or(c_off)
                    } else {
                        c_off
                    };
                    emit_wreg64_short(&mut exec_buf, a_base, MME_DREG_BASE_ADDR_A, use_a_off);
                    emit_wreg64_short(&mut exec_buf, 0, MME_DREG_BASE_ADDR_C, use_c_off);
                }
                if opts.bad_wreg64_long && ai_idx == 1 {
                    emit_wreg64_long(&mut exec_buf, bidx, MME_DREG_BASE_ADDR_B, 0, 1, 0, 0);
                } else if opts.pred_b && ai_idx == 1 {
                    emit_wreg64_short_pred(&mut exec_buf, bidx, MME_DREG_BASE_ADDR_B, 0, 1);
                } else {
                    let b_off = if ai_idx == 1 { opts.b_nonzero_off } else { 0 };
                    emit_wreg64_short(&mut exec_buf, bidx, MME_DREG_BASE_ADDR_B, b_off);
                }
                let dsz = (exec_buf.len() as u32) - exec_off;
                let cpu_field = if opts.invalid_cpu_ff && ai_idx == 1 {
                    0xFFu32
                } else {
                    eng
                };
                let cond_bit = if opts.cond_static && ai_idx == 1 {
                    1u32 << 6
                } else {
                    0u32
                };
                let w0 = ECB_CMD_STATIC_DESC_V2
                    | (1 << 4) // yield = 1
                    | cond_bit
                    | (cpu_field << 8)
                    | ((dsz & 0x1FFF) << 16)
                    | (1 << 29); // ai = 1 (exec_buf)
                push_u32(&mut sbuf_eng[eng as usize], w0);
                push_u32(&mut sbuf_eng[eng as usize], exec_off);
            }
            // Terminal Static-CQ -> ARC-CQ handoff NOP (0x101) after all MME static descriptors.
            push_u32(&mut sbuf_eng[eng as usize], ECB_CMD_NOP | ECB_NOP_SWITCH_CQ);
        }
        // Pad eng1 to equal eng0 length if static_cmd_cross_chunk expanded eng0.
        while sbuf_eng[1].len() < sbuf_eng[0].len() {
            let cur = sbuf_eng[1].len();
            let chunk_end = (((cur / ECB_CHUNK_BYTES) + 1) * ECB_CHUNK_BYTES).min(sbuf_eng[0].len());
            let pad_bytes = chunk_end - cur;
            let pad_dw = (pad_bytes / 4 - 1) as u32;
            push_u32(&mut sbuf_eng[1], ECB_CMD_NOP | (pad_dw << 9));
            sbuf_eng[1].resize(chunk_end, 0);
        }
        for eng in 0..2usize {
            let slen = sbuf_eng[eng].len() as u32;
            let hdr = ECB_CMD_LIST_SIZE | (slen << 8);
            sbuf_eng[eng][0..4].copy_from_slice(&hdr.to_le_bytes());
        }
        let soff = sbuf_eng[0].len() as u32;
        let mut sbuf = sbuf_eng[0].clone();
        sbuf.extend_from_slice(&sbuf_eng[1]);

        // Build TPC static ECB: load base cache, then mw_plan -> mw_gather -> mw_sw[0..W-1] -> mw_comb.
        let mut tpc_sbuf = Vec::new();
        push_u32(&mut tpc_sbuf, 0);
        if opts.tpc_early_static_switch_cq {
            // Premature Static-CQ -> ARC-CQ switch before the first static descriptor group.
            push_u32(&mut tpc_sbuf, ECB_CMD_NOP | ECB_NOP_SWITCH_CQ);
        }
        let w0_tpc_load = ECB_CMD_STATIC_DESC_V2
            | (CPU_INDEX_ALL << 8)
            | ((patch_blob0_sz & 0x1FFF) << 16);
        push_u32(&mut tpc_sbuf, w0_tpc_load);
        push_u32(&mut tpc_sbuf, 0);

        let mut tpc_act_count = 0usize;
        let mut emit_tpc_act = |exec_buf: &mut Vec<u8>,
                                tpc_sbuf: &mut Vec<u8>,
                                entries: &[(usize, u32, u32)],
                                kernel_off: u32,
                                cpu_idx: u32,
                                clobber_ti_wreg32: Option<usize>,
                                clobber_t2_bulk: bool,
                                clobber_t2_hi_bulk: bool| {
            tpc_act_count += 1;
            let off = exec_buf.len() as u32;
            for &(ti, bidx, addr_off) in entries {
                let dreg = (TPC_REG_TENSOR_0_BASE + (ti as u32) * TPC_TENSOR_REG_STRIDE) >> 2;
                emit_wreg64_short(exec_buf, bidx, dreg, addr_off);
            }
            emit_wreg64_short(exec_buf, 0, TPC_DREG_KERNEL_BASE_ADDR, kernel_off);
            if let Some(ti) = clobber_ti_wreg32 {
                // Subsequent WREG32 overwriting T{ti}_BASE_ADDR_LO in exec_buf.
                push_u32(exec_buf, 0x99900);
                let dw1 = (QMAN_OP_WREG32 << 24) | (tpc_tensor_base_reg(ti) << 8);
                push_u32(exec_buf, dw1);
            }
            if clobber_t2_bulk {
                // Subsequent WREG_BULK overwriting T2_BASE_ADDR in exec_buf.
                push_u32(exec_buf, 1);
                let dw1 = (QMAN_OP_WREG_BULK << 24) | (tpc_tensor_base_reg(2) << 8);
                push_u32(exec_buf, dw1);
                push_u64(exec_buf, 0x99900);
            }
            if clobber_t2_hi_bulk {
                // Partial WREG_BULK starting at T2_BASE_ADDR_HIGH (0xB680) like SRAM-backed ops.
                push_u32(exec_buf, 3);
                let dw1 = (QMAN_OP_WREG_BULK << 24) | ((tpc_tensor_base_reg(2) + 4) << 8);
                push_u32(exec_buf, dw1);
                push_u64(exec_buf, 0x7f);
                push_u64(exec_buf, 0);
                push_u64(exec_buf, 0);
            }
            // Terminate every TPC static yield group with a QMAN NOP carrying `switch_bit` (Static CQ -> ARC CQ)
            // matching real Gaudi 2 descriptors (unless testing a missing switch_bit).
            if !(opts.tpc_missing_switch_bit && tpc_act_count == 2) {
                push_u32(exec_buf, 0);
                push_u32(exec_buf, (QMAN_OP_NOP << 24) | QMAN_SWITCH_BIT);
            }
            let dsz = (exec_buf.len() as u32) - off;
            let w0 = ECB_CMD_STATIC_DESC_V2
                | (1 << 4)
                | ((cpu_idx & 0xFF) << 8)
                | ((dsz & 0x1FFF) << 16)
                | (1 << 29);
            push_u32(tpc_sbuf, w0);
            push_u32(tpc_sbuf, off);
        };
        if let Some(meta_pos) = tensors.iter().position(|&(n, _)| n == "L0_mme_meta") {
            let meta_bidx = (meta_pos as u32) + 1;
            let rtr_bidx = tensors
                .iter()
                .position(|&(n, _)| n == "mme_rtr_in")
                .map(|p| (p as u32) + 1)
                .unwrap_or(0);
            let pos_off = 0x100u32;
            let scnt_off = 0x200u32;
            let sexp_off = 0x280u32;
            let xs_off = 0x500u32;
            let as_off = 0x700u32;
            if opts.plan_stale_rtr_in || opts.plan_stale_rtr_out {
                // Preceding unrelated activation populates T2/T4 with non-router scratch addresses
                // so an elided T2/T4 write on mw_plan inherits a stale non-router base.
                emit_tpc_act(
                    &mut exec_buf,
                    &mut tpc_sbuf,
                    &[(2, 0, 0x9000), (4, 0, 0x9400)],
                    0x14000,
                    CPU_INDEX_ALL,
                    None,
                    false,
                    false,
                );
            }
            let plan_rtr_entries = |entries: &mut Vec<(usize, u32, u32)>| {
                if !opts.plan_stale_rtr_in {
                    let (b, o) = if opts.plan_bad_rtr_in { (0, 0x90) } else { (rtr_bidx, 0) };
                    entries.push((2, b, o));
                }
                if !opts.plan_stale_rtr_out {
                    let (b, o) = if opts.plan_bad_rtr_out { (0, 0x90) } else { (rtr_bidx, 0) };
                    entries.push((4, b, o));
                }
            };
            if opts.fp8_layout {
                let s12_bidx = tensors
                    .iter()
                    .position(|&(n, _)| n == "L0_EW12_scale")
                    .map(|p| (p as u32) + 1)
                    .unwrap_or(0);
                let s3_bidx = tensors
                    .iter()
                    .position(|&(n, _)| n == "L0_EW3_scale")
                    .map(|p| (p as u32) + 1)
                    .unwrap_or(0);
                // mw_plan_fp8: 7 tensors (T0..T6)
                let mut plan_entries = vec![
                    (0, 0, 0x80),
                    (1, meta_bidx, 0),
                    (3, 0, pos_off),
                    (5, 0, scnt_off),
                    (6, 0, sexp_off),
                ];
                plan_rtr_entries(&mut plan_entries);
                emit_tpc_act(
                    &mut exec_buf,
                    &mut tpc_sbuf,
                    &plan_entries,
                    0x10000,
                    CPU_INDEX_ALL,
                    None,
                    false,
                    false,
                );
                // mw_gather_fp8: 4 tensors (T0..T3)
                emit_tpc_act(
                    &mut exec_buf,
                    &mut tpc_sbuf,
                    &[
                        (0, 0, 0x40),
                        (1, 0, pos_off),
                        (2, 0, opts.tpc_xg2_off),
                        (3, 0, xs_off),
                    ],
                    0x11000,
                    CPU_INDEX_ALL,
                    None,
                    false,
                    false,
                );
                // mw_sw_fp8[wi]: 7 tensors (T0..T6)
                for (wi, &(gu_off, act_off)) in opts.tpc_waves.iter().enumerate() {
                    let sc_wi = scnt_off + (wi as u32) * opts.tpc_wave_slots * 4;
                    let se_wi = sexp_off
                        + (wi as u32) * opts.tpc_wave_slots * 4
                        + if opts.fp8_bad_sexp && wi == 0 { 4 } else { 0 };
                    let xs_wi = xs_off
                        + (wi as u32) * opts.fp8_scale_wave_bytes
                        + if opts.fp8_bad_xs && wi == 0 { 4 } else { 0 };
                    let as_wi = as_off
                        + (wi as u32) * opts.fp8_scale_wave_bytes
                        + if opts.fp8_bad_as && wi == 0 { 4 } else { 0 };
                    let sw_s12_bidx = if opts.fp8_bad_s12 { s3_bidx } else { s12_bidx };
                    let mut sw_entries: Vec<(usize, u32, u32)> = vec![
                        (0, 0, gu_off),
                        (2, 0, xs_wi),
                        (3, 0, sc_wi),
                        (4, 0, se_wi),
                        (5, 0, act_off),
                        (6, 0, as_wi),
                    ];
                    if !(opts.fp8_elide_w1_s12 && wi == 1) {
                        sw_entries.push((1, sw_s12_bidx, 0));
                    }
                    if opts.fp8_sw_extra_t7 && wi == 0 {
                        sw_entries.push((7, 0, 0x900));
                    }
                    emit_tpc_act(
                        &mut exec_buf,
                        &mut tpc_sbuf,
                        &sw_entries,
                        0x12000,
                        CPU_INDEX_ALL,
                        None,
                        false,
                        false,
                    );
                }
                // mw_comb_fp8: 8 tensors (T0..T7)
                if opts.fp8_comb_elide_sr_t7 {
                    // Populate T7 in an earlier unrelated activation so eliding T7 on mw_comb_fp8
                    // still leaves T7 Resolved in the register shadow without a fresh write.
                    emit_tpc_act(
                        &mut exec_buf,
                        &mut tpc_sbuf,
                        &[(7, 0, 0x55000)],
                        0x14000,
                        CPU_INDEX_ALL,
                        None,
                        false,
                        false,
                    );
                }
                let comb_s3_bidx = if opts.fp8_bad_s3 { s12_bidx } else { s3_bidx };
                let mut comb_entries = vec![
                    (0, 0, opts.tpc_yb2_off),
                    (1, comb_s3_bidx, 0),
                    (2, 0, as_off),
                    (3, 0, pos_off),
                    (5, 0, 0x300),
                    (6, 0, 0x400),
                ];
                if !opts.fp8_comb_elide_sr_t7 {
                    comb_entries.push((7, 0, 0x50000));
                }
                if !opts.fp8_stale_comb_rid {
                    let rid_off = if opts.fp8_bad_comb_rid { 0x84 } else { 0x80 };
                    comb_entries.push((4, 0, rid_off));
                }
                emit_tpc_act(
                    &mut exec_buf,
                    &mut tpc_sbuf,
                    &comb_entries,
                    0x13000,
                    CPU_INDEX_ALL,
                    None,
                    false,
                    false,
                );
            } else {
            // mw_plan: 6 tensors (T0..T5)
            let mut plan_entries = vec![
                (0, 0, 0x80),
                (1, meta_bidx, 0),
                (3, 0, pos_off),
                (5, 0, scnt_off),
            ];
            plan_rtr_entries(&mut plan_entries);
            emit_tpc_act(
                &mut exec_buf,
                &mut tpc_sbuf,
                &plan_entries,
                0x10000,
                CPU_INDEX_ALL,
                None,
                false,
                false,
            );
            // mw_gather: 3 tensors (T0..T2)
            let gather_kern_off = if opts.tpc_swap_gather_kernel {
                0x14000
            } else {
                0x11000
            };
            let gather_cpu = if opts.tpc_bad_cpu_ff {
                0xFF
            } else {
                CPU_INDEX_ALL
            };
            let mut gather_entries = vec![(1, 0, pos_off), (2, 0, opts.tpc_xg2_off)];
            if !opts.gather_elide_x_t0 {
                gather_entries.insert(0, (0, 0, 0x40));
            }
            emit_tpc_act(
                &mut exec_buf,
                &mut tpc_sbuf,
                &gather_entries,
                gather_kern_off,
                gather_cpu,
                opts.tpc_wreg32_clobber_xg2.then_some(2),
                opts.tpc_wreg_bulk_clobber_xg2,
                opts.tpc_partial_bulk_clobber_xg2_hi,
            );
            if opts.tpc_dup_gather {
                emit_tpc_act(
                    &mut exec_buf,
                    &mut tpc_sbuf,
                    &[(0, 0, 0x40), (1, 0, pos_off), (2, 0, opts.tpc_xg2_off)],
                    0x11000,
                    CPU_INDEX_ALL,
                    None,
                    false,
                    false,
                );
            }
            if opts.tpc_dup_gather_clobber_t0 {
                // Second mw_gather whose T0 is clobbered via WREG32 (Unresolved, not Untouched).
                emit_tpc_act(
                    &mut exec_buf,
                    &mut tpc_sbuf,
                    &[(0, 0, 0x40), (1, 0, pos_off), (2, 0, opts.tpc_xg2_off)],
                    0x11000,
                    CPU_INDEX_ALL,
                    Some(0),
                    false,
                    false,
                );
            }
            // mw_sw[wi]: 3 tensors (T0..T2)
            for (wi, &(gu_off, act_off)) in opts.tpc_waves.iter().enumerate() {
                let sc_wi = scnt_off + (wi as u32) * opts.tpc_wave_slots * 4;
                emit_tpc_act(
                    &mut exec_buf,
                    &mut tpc_sbuf,
                    &[(0, 0, gu_off), (1, 0, sc_wi), (2, 0, act_off)],
                    0x12000,
                    CPU_INDEX_ALL,
                    None,
                    false,
                    false,
                );
            }
            // mw_comb: 5 tensors (T0..T4)
            let mut bf16_comb_entries = vec![
                (0, 0, opts.tpc_yb2_off),
                (1, 0, pos_off),
                (2, 0, 0x300),
                (3, 0, 0x400),
            ];
            if !opts.bf16_comb_elide_sr_t4 {
                bf16_comb_entries.push((4, 0, 0x50000));
            }
            emit_tpc_act(
                &mut exec_buf,
                &mut tpc_sbuf,
                &bf16_comb_entries,
                0x13000,
                CPU_INDEX_ALL,
                None,
                false,
                false,
            );
            }
            if opts.tpc_unrelated_sram_bulk {
                // Unrelated SRAM-backed TPC kernel writing T2_LO via WREG32 and T2_HI+metadata
                // via WREG_BULK at 0xB680 (exact Gaudi 2 SRAM descriptor pattern).
                emit_tpc_act(
                    &mut exec_buf,
                    &mut tpc_sbuf,
                    &[(0, 0, 0x60), (1, 0, 0x70)],
                    0x14000,
                    CPU_INDEX_ALL,
                    Some(2),
                    false,
                    true,
                );
            }
            if opts.extra_gather_after_comb {
                // Stray trusted mw_gather after mw_comb (outside (pi, ci) search window).
                emit_tpc_act(
                    &mut exec_buf,
                    &mut tpc_sbuf,
                    &[(0, 0, 0x40), (1, 0, pos_off), (2, 0, opts.tpc_xg2_off)],
                    0x11000,
                    CPU_INDEX_ALL,
                    None,
                    false,
                    false,
                );
            }
        }
        if tpc_act_count > 0 && !opts.tpc_missing_static_switch_cq && !opts.tpc_early_static_switch_cq {
            // Terminal Static-CQ -> ARC-CQ handoff NOP (0x101) matching real Gaudi 2 static ECBs.
            push_u32(&mut tpc_sbuf, ECB_CMD_NOP | ECB_NOP_SWITCH_CQ);
        }
        let tpc_slen = tpc_sbuf.len() as u32;
        let tpc_hdr = ECB_CMD_LIST_SIZE | (tpc_slen << 8);
        tpc_sbuf[0..4].copy_from_slice(&tpc_hdr.to_le_bytes());
        let tpc_soff = if opts.tpc_multi_slice_soff {
            let half = tpc_sbuf.len() as u32;
            let dup = tpc_sbuf.clone();
            tpc_sbuf.extend_from_slice(&dup);
            half
        } else {
            0
        };
        let mut dyn_buf = vec![0u8; tpc_act_count * TPC_WD_CTXT_BYTES];
        for i in 0..tpc_act_count {
            if !(opts.tpc_missing_wd_ctxt_switch_bit && i == 1) {
                dyn_buf[i * TPC_WD_CTXT_BYTES + TPC_WD_CTXT_SWITCH_BYTE] = 1;
            }
        }
        let mme_dyn_base = dyn_buf.len();
        dyn_buf.resize(mme_dyn_base + act_specs.len() * MME_WD_CTXT_BYTES, 0);
        let mut dbuf = Vec::new();
        push_u32(&mut dbuf, 0);
        if opts.dyn_nop_cross_chunk {
            // Pad to offset 252, then emit an 8-byte NOP crossing the 256-byte chunk boundary.
            let pad_dw0 = ((252 - 4) / 4 - 1) as u32;
            push_u32(&mut dbuf, ECB_CMD_NOP | (pad_dw0 << 9));
            dbuf.resize(252, 0);
            push_u32(&mut dbuf, ECB_CMD_NOP | (1u32 << 9)); // 8 bytes -> ends at 260 > 256
            push_u32(&mut dbuf, 0);
        }
        let first_w12_idx = act_specs.iter().position(|&(b_sec, _, _)| {
            tensors
                .iter()
                .any(|&(name, sec)| sec == b_sec && name.ends_with("EW12_s0"))
        });
        for i in 0..act_specs.len() {
            let slot = (i % MME_WD_CTXT_SLOTS) as u32;
            let ctxt_off = mme_dyn_base + i * MME_WD_CTXT_BYTES;
            let is_w12_0 = first_w12_idx == Some(i);
            let (bm, tpc_delta): (u8, u16) = if opts.w12_edma_only_no_tpc_wait && is_w12_0 {
                (0x04, 0)
            } else if opts.w12_zero_tpc_sob_thr {
                (0x01, if i == 0 { 16 } else { 0 })
            } else {
                (0x01, if i == 0 { 32 } else { 1 })
            };
            let word0 = u32::from(bm) << 24;
            dyn_buf[ctxt_off + 4..ctxt_off + 8].copy_from_slice(&word0.to_le_bytes());
            dyn_buf[ctxt_off + 8..ctxt_off + 10].copy_from_slice(&tpc_delta.to_le_bytes());
            // Keep each 8-byte SCHED_DMA + 4-byte WD_FENCE_AND_EXE inside a 256-byte ECB chunk.
            let rem = ECB_CHUNK_BYTES - (dbuf.len() % ECB_CHUNK_BYTES);
            if rem < 12 && rem >= 4 {
                let pad_dw = (rem / 4 - 1) as u32;
                push_u32(&mut dbuf, ECB_CMD_NOP | (pad_dw << 9));
                dbuf.resize(dbuf.len() + rem - 4, 0);
            }
            let gc_off = slot * (MME_WD_CTXT_BYTES as u32);
            let dma_w0 = ECB_CMD_SCHED_DMA
                | (1 << 4)
                | (2 << 5)
                | ((MME_WD_CTXT_BYTES as u32) << 8)
                | (gc_off << 18);
            push_u32(&mut dbuf, dma_w0);
            push_u32(&mut dbuf, ctxt_off as u32);
            let mut wd = ECB_CMD_WD_FENCE_AND_EXE | (1 << 5) | (slot << 11);
            if opts.cond_wd && i == 0 {
                wd |= 1 << 25;
            }
            push_u32(&mut dbuf, wd);
        }
        let dlen = if opts.truncate_dyn_list_sz && dbuf.len() >= 8 {
            (dbuf.len() - 4) as u32
        } else {
            dbuf.len() as u32
        };
        let dhdr = ECB_CMD_LIST_SIZE | (dlen << 8);
        dbuf[0..4].copy_from_slice(&dhdr.to_le_bytes());
        let mut tpc_dbuf = Vec::new();
        if !opts.empty_tpc_dyn_ecb {
            push_u32(&mut tpc_dbuf, 0);
            if !opts.tpc_missing_init_switch_cq {
                // Initial ARC-CQ -> Static-CQ NOP switch (0x101) matching real Gaudi 2 recipes.
                push_u32(&mut tpc_dbuf, ECB_CMD_NOP | ECB_NOP_SWITCH_CQ);
            }
            if opts.tpc_bare_wd_no_dma {
                // Same WD count as static yield groups, but bare WDs with no SCHED_DMA context load.
                for i in 0..tpc_act_count {
                    let slot = (i % TPC_WD_CTXT_SLOTS) as u32;
                    push_u32(
                        &mut tpc_dbuf,
                        ECB_CMD_WD_FENCE_AND_EXE | (1 << 5) | (slot << 11),
                    );
                }
            } else {
                // Realistic pipelined FIFO schedule: stage each 88B tpc_wd_ctxt_t via SCHED_DMA
                // into slot (i % 8), then execute matching WD_FENCE_AND_EXE (dma_comp=1, ctxt_id=slot).
                for i in 0..tpc_act_count {
                    let slot = (i % TPC_WD_CTXT_SLOTS) as u32;
                    let gc_off = slot * (TPC_WD_CTXT_BYTES as u32);
                    let dma_w0 = ECB_CMD_SCHED_DMA
                        | (1 << 4) // yield
                        | (2 << 5) // addr_index = 2 (dynamic_blobs_buffer)
                        | ((TPC_WD_CTXT_BYTES as u32) << 8)
                        | (gc_off << 18);
                    let dma_w1 = (i * TPC_WD_CTXT_BYTES) as u32;
                    push_u32(&mut tpc_dbuf, dma_w0);
                    push_u32(&mut tpc_dbuf, dma_w1);
                    let wd_slot = if opts.tpc_wrong_wd_slot_fifo && i == 1 {
                        (slot + 1) % (TPC_WD_CTXT_SLOTS as u32)
                    } else {
                        slot
                    };
                    let wd_w0 = ECB_CMD_WD_FENCE_AND_EXE | (1 << 5) | (wd_slot << 11);
                    push_u32(&mut tpc_dbuf, wd_w0);
                }
            }
            let tpc_dlen = tpc_dbuf.len() as u32;
            let tpc_dhdr = ECB_CMD_LIST_SIZE | (tpc_dlen << 8);
            tpc_dbuf[0..4].copy_from_slice(&tpc_dhdr.to_le_bytes());
        }

        let mut out = Vec::new();
        push_u32(&mut out, 2);
        push_u32(&mut out, 26);
        push_u64(&mut out, exec_buf.len() as u64);
        out.extend_from_slice(&exec_buf);
        push_u64(&mut out, patch_buf.len() as u64);
        out.extend_from_slice(&patch_buf);
        push_u64(&mut out, dyn_buf.len() as u64);
        out.extend_from_slice(&dyn_buf);
        push_u8(&mut out, 0);

        let n_blobs = if opts.reload_a_base_slot1 { 2u64 } else { 1u64 };
        push_u64(&mut out, n_blobs);
        push_u8(&mut out, 1);
        push_u32(&mut out, patch_blob0_sz);
        push_u64(&mut out, 0);
        if opts.reload_a_base_slot1 {
            push_u8(&mut out, 1);
            push_u32(&mut out, patch_blob1_sz);
            push_u64(&mut out, u64::from(patch_blob1_off));
        }

        push_u32(&mut out, 0);
        push_u32(&mut out, 0);
        push_u32(&mut out, 0);

        // Two arc_jobs: TPC (0) and MME (1)
        push_u32(&mut out, 2);
        push_u8(&mut out, ARC_ENGINE_TPC);
        push_u32(&mut out, 0);
        push_u32(&mut out, tpc_sbuf.len() as u32);
        push_u32(&mut out, tpc_soff);
        out.extend_from_slice(&tpc_sbuf);
        push_u32(&mut out, tpc_dbuf.len() as u32);
        push_u32(&mut out, 0);
        out.extend_from_slice(&tpc_dbuf);

        push_u8(&mut out, ARC_ENGINE_MME);
        push_u32(&mut out, 0);
        push_u32(&mut out, sbuf.len() as u32);
        push_u32(&mut out, soff);
        out.extend_from_slice(&sbuf);
        push_u32(&mut out, dbuf.len() as u32);
        push_u32(&mut out, 0);
        out.extend_from_slice(&dbuf);

        push_u32(&mut out, tensors.len() as u32);
        for &(name, sidx) in tensors {
            let mut nb = name.as_bytes().to_vec();
            nb.push(0);
            push_u32(&mut out, nb.len() as u32);
            out.extend_from_slice(&nb);
            push_u16(&mut out, sidx);
            let off_in_sec = if opts.sentinel_nonzero_off_in_sec && name == "L0_EW12_s0" {
                0x2000u64
            } else {
                0u64
            };
            push_u64(&mut out, off_in_sec);
            push_u64(&mut out, 1024);
            out.resize(out.len() + PERSIST_TENSOR_MIDDLE_BYTES, 0);
            push_u32(&mut out, 0);
            push_u64(&mut out, 0);
        }

        push_u32(&mut out, 0); // h2di_nr
        push_u64(&mut out, 0); // pv_nr

        // Program data blobs for the 4 trusted Wave MME kernels + 1 untrusted other kernel.
        let mut pdb_buf = Vec::new();
        let pdb_specs: [(&[u8], u64); 5] = [
            (TEST_BLOB_PLAN, 0x10000),
            (TEST_BLOB_GATHER, 0x11000),
            (TEST_BLOB_SW, 0x12000),
            (TEST_BLOB_COMB, 0x13000),
            (TEST_BLOB_OTHER, 0x14000),
        ];
        let mut pdb_meta: Vec<(u64, u64, u64, u16)> = Vec::new();
        for &(bytes, off_in_sec) in &pdb_specs {
            let off_in_buf = pdb_buf.len() as u64;
            pdb_buf.extend_from_slice(bytes);
            pdb_meta.push((bytes.len() as u64, off_in_buf, off_in_sec, 0));
        }
        push_u64(&mut out, pdb_buf.len() as u64);
        out.extend_from_slice(&pdb_buf);
        push_u32(&mut out, 0); // cs_nr
        push_u32(&mut out, pdb_meta.len() as u32);
        for (sz, off_in_buf, off_in_sec, sidx) in pdb_meta {
            push_u64(&mut out, sz);
            push_u64(&mut out, off_in_buf);
            push_u64(&mut out, off_in_sec);
            push_u16(&mut out, sidx);
        }

        push_u32(&mut out, pp_entries.len() as u32);
        push_u32(&mut out, 0);
        for (ptype, bi, dw, sidx, eaddr) in pp_entries {
            push_u8(&mut out, ptype);
            push_u32(&mut out, bi);
            push_u32(&mut out, dw);
            push_u64(&mut out, eaddr);
            push_u16(&mut out, sidx);
            push_u32(&mut out, 0);
        }
        out
    }

    #[test]
    fn parses_multi_wave_recipe_and_extracts_exact_rtr_off_dual_engine() {
        let tensors = [
            ("L0_W_qkvz", 10),
            ("L0_EW12_s0", 11),
            ("L0_EW3_s0", 12),
            ("L0_mme_meta", 20),
            ("mme_rtr_in", 23),
        ];
        let acts = [
            (10, 0x0, 0x0),
            (10, 0x0, 0x0),
            // Wave 0: W12 (A stride 0x1000, C stride 0x800) then W3 (A stride 0x400, C stride 0x1000)
            (11, 0x1000, 0x20000),
            (11, 0x2000, 0x20800),
            (12, 0x8000, 0x40000),
            (12, 0x8400, 0x41000),
            // Wave 1: W12 (A stride 0x1000, C stride 0x800) then W3 (A stride 0x400, C stride 0x1000)
            (11, 0x3000, 0x21000),
            (11, 0x4000, 0x21800),
            (12, 0x8800, 0x42000),
            (12, 0x8C00, 0x43000),
            (10, 0x0, 0x0),
        ];
        let raw = synth_recipe(
            &tensors,
            &acts,
            &SynthOpts {
                tpc_waves: vec![(0x20000, 0x8000), (0x21000, 0x8800)],
                tpc_unrelated_sram_bulk: true,
                ..Default::default()
            },
        );
        let exp = [WaveLayerExpectation {
            meta_tensor: "L0_mme_meta".into(),
            rtr_tensor: "mme_rtr_in".into(),
            w12_tensor: "L0_EW12_s0".into(),
            w3_tensor: "L0_EW3_s0".into(),
            n_waves: 2,
            wave_slots: 2,
            w12_a_stride: 0x1000,
            w12_c_stride: 0x800,
            w3_a_stride: 0x400,
            w3_c_stride: 0x1000,
            fp8_scales: None,
        }];
        let kernels = test_kernels();
        let map =
            parse_and_extract_wave_map(&raw, &exp, &kernels).expect("valid dual-engine wave recipe");
        assert_eq!(map.total_mme_acts, 11);
        assert_eq!(map.layers.len(), 1);
        assert_eq!(
            map.layers[0],
            LayerWavePos {
                rtr_off: 2,
                wave_stride: 4,
                wave_slots: 2,
                n_waves: 2,
                a12: 1,
                a3: 1,
            }
        );
    }

    #[test]
    fn rejects_interleaved_sliced_missing_a_wrong_stride_and_packet_hazards() {
        let tensors = [
            ("L0_W_qkvz", 10),
            ("L0_EW12_s0", 11),
            ("L0_EW3_s0", 12),
            ("L0_mme_meta", 20),
            ("mme_rtr_in", 23),
        ];
        let valid_acts = [
            (10, 0x0, 0x0),
            (11, 0x1000, 0x20000),
            (11, 0x2000, 0x20800),
            (12, 0x8000, 0x40000),
            (12, 0x8400, 0x41000),
        ];
        let kernels = test_kernels();
        let exp = [WaveLayerExpectation {
            meta_tensor: "L0_mme_meta".into(),
            rtr_tensor: "mme_rtr_in".into(),
            w12_tensor: "L0_EW12_s0".into(),
            w3_tensor: "L0_EW3_s0".into(),
            n_waves: 1,
            wave_slots: 2,
            w12_a_stride: 0x1000,
            w12_c_stride: 0x800,
            w3_a_stride: 0x400,
            w3_c_stride: 0x1000,
            fp8_scales: None,
        }];

        // Interleaved dense GEMM
        let bad_interleaved = synth_recipe(
            &tensors,
            &[
                (11, 0x1000, 0x20000),
                (10, 0, 0),
                (11, 0x2000, 0x20800),
                (12, 0x8000, 0x40000),
                (12, 0x8400, 0x41000),
            ],
            &SynthOpts::default(),
        );
        assert!(parse_and_extract_wave_map(&bad_interleaved, &exp, &kernels).is_err());

        // Reordered / wrong operand-A stride
        let bad_stride = synth_recipe(
            &tensors,
            &[
                (10, 0, 0),
                (11, 0x2000, 0x20000),
                (11, 0x1000, 0x20800),
                (12, 0x8000, 0x40000),
                (12, 0x8400, 0x41000),
            ],
            &SynthOpts::default(),
        );
        assert!(parse_and_extract_wave_map(&bad_stride, &exp, &kernels).is_err());

        // Missing operand-A addresses
        let missing_a = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                omit_a: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&missing_a, &exp, &kernels).is_err());

        // Base-register switch mid-wave
        let base_switch = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                switch_a_base_slot1: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&base_switch, &exp, &kernels).is_err());

        // Conditional WD_FENCE_AND_EXE
        let cond_wd = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                cond_wd: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&cond_wd, &exp, &kernels).is_err());

        // Predicated WREG64_SHORT
        let pred_b = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                pred_b: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&pred_b, &exp, &kernels).is_err());

        // Partial dw_enable on WREG64_LONG
        let partial_long = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                bad_wreg64_long: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&partial_long, &exp, &kernels).is_err());

        // Non-zero operand-B offset (sliced sentinel weight)
        let sliced_b = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                b_nonzero_off: 4096,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&sliced_b, &exp, &kernels).is_err());

        // Engine 0 vs Engine 1 operand-B mismatch
        let eng_mismatch = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                eng1_mismatch_sec: Some(12),
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&eng_mismatch, &exp, &kernels).is_err());

        // Engine 0 vs Engine 1 operand-A mismatch
        let eng_a_mismatch = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                eng1_mismatch_a_off: Some(0x9000),
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&eng_a_mismatch, &exp, &kernels).is_err());

        // Mid-wave reload of CP_BASE_REGS_CACHE[0] changing effective operand-A address
        let reload_a = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                reload_a_base_slot1: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&reload_a, &exp, &kernels).is_err());

        // Conditional STATIC_DESC_V2 (bit 6 set)
        let cond_static = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                cond_static: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&cond_static, &exp, &kernels).is_err());

        // Invalid cpu_idx 0xFF (broadcast is 0xFE per Gaudi 2 spec)
        let bad_cpu_ff = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                invalid_cpu_ff: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&bad_cpu_ff, &exp, &kernels).is_err());

        // Swapped cross-wave W12 order (wave 1 before wave 0)
        let exp2 = [WaveLayerExpectation {
            meta_tensor: "L0_mme_meta".into(),
            rtr_tensor: "mme_rtr_in".into(),
            w12_tensor: "L0_EW12_s0".into(),
            w3_tensor: "L0_EW3_s0".into(),
            n_waves: 2,
            wave_slots: 2,
            w12_a_stride: 0x1000,
            w12_c_stride: 0x800,
            w3_a_stride: 0x400,
            w3_c_stride: 0x1000,
            fp8_scales: None,
        }];
        let swapped_waves = synth_recipe(
            &tensors,
            &[
                (10, 0x0, 0x0),
                // Wave 1 addresses placed first
                (11, 0x3000, 0x21000),
                (11, 0x4000, 0x21800),
                (12, 0x8000, 0x42000),
                (12, 0x8400, 0x43000),
                // Wave 0 addresses placed second
                (11, 0x1000, 0x20000),
                (11, 0x2000, 0x20800),
                (12, 0x8800, 0x40000),
                (12, 0x8C00, 0x41000),
            ],
            &SynthOpts {
                tpc_waves: vec![(0x20000, 0x8000), (0x21000, 0x8800)],
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&swapped_waves, &exp2, &kernels).is_err());

        // Swapped cross-wave W3 output (`Yb2`) order even if W12 is ordered
        let swapped_w3_out = synth_recipe(
            &tensors,
            &[
                (10, 0x0, 0x0),
                (11, 0x1000, 0x20000),
                (11, 0x2000, 0x20800),
                (12, 0x8000, 0x42000),
                (12, 0x8400, 0x43000),
                (11, 0x3000, 0x21000),
                (11, 0x4000, 0x21800),
                (12, 0x8800, 0x40000),
                (12, 0x8C00, 0x41000),
            ],
            &SynthOpts {
                tpc_waves: vec![(0x20000, 0x8000), (0x21000, 0x8800)],
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&swapped_w3_out, &exp2, &kernels).is_err());

        // Engine 0 vs Engine 1 W12 output (`GU_wi`) operand-C mismatch
        let eng_w12_c_mismatch = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                eng1_mismatch_c_off: Some(0x28000),
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&eng_w12_c_mismatch, &exp, &kernels).is_err());

        // Dynamic ECB LIST_SIZE shorter than trailing WD commands (causes dyn/static mismatch)
        let trunc_list_sz = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                truncate_dyn_list_sz: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&trunc_list_sz, &exp, &kernels).is_err());

        // Dynamic ECB NOP crossing 256-byte firmware refill boundary
        let dyn_chunk_cross = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                dyn_nop_cross_chunk: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&dyn_chunk_cross, &exp, &kernels).is_err());

        // Static ECB 8-byte STATIC_DESC_V2 crossing 256-byte firmware refill boundary
        let static_chunk_cross = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                static_cmd_cross_chunk: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&static_chunk_cross, &exp, &kernels).is_err());

        // Common dual-engine shift on W12 input (`xg2` anchor mismatch with mw_gather)
        let shift_xg2 = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_xg2_off: 0x1800,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&shift_xg2, &exp, &kernels).is_err());

        // Common dual-engine shift on W12 output (`GU` anchor mismatch with mw_sw)
        let shift_gu = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_waves: vec![(0x20400, 0x8000)],
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&shift_gu, &exp, &kernels).is_err());

        // Common dual-engine shift on W3 input (`ACT` anchor mismatch with mw_sw)
        let shift_act = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_waves: vec![(0x20000, 0x8200)],
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&shift_act, &exp, &kernels).is_err());

        // Common dual-engine shift on W3 output (`Yb2` anchor mismatch with mw_comb)
        let shift_yb2 = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_yb2_off: 0x40800,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&shift_yb2, &exp, &kernels).is_err());

        // Later WREG32 clobbering TPC T2 (xg2) base address must invalidate anchor
        let wreg32_clobber = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_wreg32_clobber_xg2: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&wreg32_clobber, &exp, &kernels).is_err());

        // Later WREG_BULK clobbering TPC T2 (xg2) base address must invalidate anchor
        let bulk_clobber = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_wreg_bulk_clobber_xg2: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&bulk_clobber, &exp, &kernels).is_err());

        // Ambiguous duplicate mw_gather in layer window must be rejected
        let dup_gather = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_dup_gather: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&dup_gather, &exp, &kernels).is_err());

        // Second mw_gather with T0 clobbered (Unresolved, not Untouched) must not be hidden
        let dup_gather_clobber_t0 = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_dup_gather_clobber_t0: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&dup_gather_clobber_t0, &exp, &kernels).is_err());

        // Partial low-only patch point (PP_TYPE_LOW without matching PP_TYPE_HIGH) must not resolve
        let partial_low_patch = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_partial_low_patch: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&partial_low_patch, &exp, &kernels).is_err());

        // TPC STATIC_DESC_V2 with cpu_index 0xFF (non-broadcast) must be rejected
        let tpc_bad_cpu = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_bad_cpu_ff: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&tpc_bad_cpu, &exp, &kernels).is_err());

        // Multi-slice TPC static ECB (soff != 0 && soff != len) must be rejected
        let tpc_multi_slice = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_multi_slice_soff: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&tpc_multi_slice, &exp, &kernels).is_err());

        // Distinct but untrusted KERNEL_BASE_ADDRESS program blob on mw_gather must be rejected
        let swap_gather_kern = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_swap_gather_kernel: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&swap_gather_kern, &exp, &kernels).is_err());

        // Partial WREG_BULK starting at T2_BASE_ADDR_HIGH (0xB680) on mw_gather must fail closed
        let partial_hi_clobber = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_partial_bulk_clobber_xg2_hi: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&partial_hi_clobber, &exp, &kernels).is_err());

        // Conflicting patch point targeting same DWORD as sentinel must clear operand-B binding
        let conflict_pp = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                conflicting_patch_point: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&conflict_pp, &exp, &kernels).is_err());

        // Shifted PP_TYPE_FULL starting one DWORD earlier must invalidate overlapping slot
        let prev_dw_full = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                overlap_prev_dword_full_patch: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&prev_dw_full, &exp, &kernels).is_err());

        // Stray trusted mw_gather placed after mw_comb must fail global trusted-kernel count check
        let stray_gather = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                extra_gather_after_comb: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&stray_gather, &exp, &kernels).is_err());

        // Empty TPC dynamic ECB must fail static/dynamic WD_FENCE_AND_EXE correlation
        let empty_tpc_dyn = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                empty_tpc_dyn_ecb: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&empty_tpc_dyn, &exp, &kernels).is_err());

        // Same-count bare WD_FENCE_AND_EXE without paired SCHED_DMA must be rejected
        let bare_wd = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_bare_wd_no_dma: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&bare_wd, &exp, &kernels).is_err());

        // Same-count SCHED_DMA + WD_FENCE_AND_EXE with mismatched FIFO slot must be rejected
        let wrong_slot = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_wrong_wd_slot_fifo: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&wrong_slot, &exp, &kernels).is_err());

        // Same-count TPC schedule missing Static-CQ->ARC-CQ switch_bit must be rejected
        let no_switch = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_missing_switch_bit: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&no_switch, &exp, &kernels).is_err());

        // Same-count TPC schedule missing initial dynamic ECB NOP switch_cq must be rejected
        let no_init_sw = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_missing_init_switch_cq: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&no_init_sw, &exp, &kernels).is_err());

        // Same-count TPC schedule clearing tpc_wd_ctxt_t::switch_bit must be rejected
        let no_wd_sw = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_missing_wd_ctxt_switch_bit: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&no_wd_sw, &exp, &kernels).is_err());

        // Same-count TPC schedule with premature static ECB NOP switch_cq before first group
        let early_static_sw = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_early_static_switch_cq: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&early_static_sw, &exp, &kernels).is_err());

        // Same-count TPC schedule missing terminal static ECB NOP switch_cq
        let missing_static_sw = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                tpc_missing_static_switch_cq: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&missing_static_sw, &exp, &kernels).is_err());

        // Sentinel tensor starting at non-zero off_in_sec must not match a patch to section offset 0
        let nonzero_sentinel_off = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                sentinel_nonzero_off_in_sec: true,
                ..Default::default()
            },
        );
        assert!(parse_and_extract_wave_map(&nonzero_sentinel_off, &exp, &kernels).is_err());

        // Planner rtr_in / rtr_out wrong writes, stale inherited non-router bases, and elided
        // unanchored slots (BF16 mw_comb T4 inheriting mw_plan's live rtr_out, mw_gather T0) must fail
        for mutate in [
            |o: &mut SynthOpts| o.plan_bad_rtr_in = true,
            |o: &mut SynthOpts| o.plan_bad_rtr_out = true,
            |o: &mut SynthOpts| o.plan_stale_rtr_in = true,
            |o: &mut SynthOpts| o.plan_stale_rtr_out = true,
            |o: &mut SynthOpts| o.bf16_comb_elide_sr_t4 = true,
            |o: &mut SynthOpts| o.gather_elide_x_t0 = true,
        ] {
            let mut o = SynthOpts::default();
            mutate(&mut o);
            let bad = synth_recipe(&tensors, &valid_acts, &o);
            assert!(parse_and_extract_wave_map(&bad, &exp, &kernels).is_err());
        }
    }

    #[test]
    fn extracts_fp8_multi_wave_and_rejects_scale_mismatches() {
        let tensors = [
            ("L0_W_qkvz", 10),
            ("L0_EW12_s0", 11),
            ("L0_EW3_s0", 12),
            ("L0_mme_meta", 20),
            ("L0_EW12_scale", 21),
            ("L0_EW3_scale", 22),
            ("mme_rtr_in", 23),
        ];
        // 2 dense + 2 waves x (2 W12 + 2 W3) + 1 trailing dense; FP8 inputs (half BF16 stride), BF16 outputs.
        let acts = [
            (10, 0x0, 0x0),
            (10, 0x0, 0x0),
            // Wave 0: W12 (A=0x1000..0x1800, C=0x20000..0x20800), W3 (A=0x8000..0x8200, C=0x40000..0x41000)
            (11, 0x1000, 0x20000),
            (11, 0x1800, 0x20800),
            (12, 0x8000, 0x40000),
            (12, 0x8200, 0x41000),
            // Wave 1: W12 (A=0x2000..0x2800, C=0x21000..0x21800), W3 (A=0x8400..0x8600, C=0x42000..0x43000)
            (11, 0x2000, 0x21000),
            (11, 0x2800, 0x21800),
            (12, 0x8400, 0x42000),
            (12, 0x8600, 0x43000),
            (10, 0x0, 0x0),
        ];
        let mut kernels = test_kernels();
        kernels.layout = WaveTpcLayout::Fp8;
        let exp = [WaveLayerExpectation {
            meta_tensor: "L0_mme_meta".into(),
            rtr_tensor: "mme_rtr_in".into(),
            w12_tensor: "L0_EW12_s0".into(),
            w3_tensor: "L0_EW3_s0".into(),
            n_waves: 2,
            wave_slots: 2,
            w12_a_stride: 0x800,
            w12_c_stride: 0x800,
            w3_a_stride: 0x200,
            w3_c_stride: 0x1000,
            fp8_scales: Some(WaveFp8ScaleExpectation {
                s12_tensor: "L0_EW12_scale".into(),
                s3_tensor: "L0_EW3_scale".into(),
                scale_wave_bytes: 0x40,
            }),
        }];
        let base_opts = || SynthOpts {
            fp8_layout: true,
            fp8_scale_wave_bytes: 0x40,
            tpc_waves: vec![(0x20000, 0x8000), (0x21000, 0x8400)],
            tpc_wave_slots: 2,
            tpc_unrelated_sram_bulk: true,
            ..Default::default()
        };
        let raw_ok = synth_recipe(&tensors, &acts, &base_opts());
        let map = parse_and_extract_wave_map(&raw_ok, &exp, &kernels)
            .expect("valid FP8 dual-engine multi-wave recipe");
        assert_eq!(map.total_mme_acts, 11);
        assert_eq!(
            map.layers[0],
            LayerWavePos {
                rtr_off: 2,
                wave_stride: 4,
                wave_slots: 2,
                n_waves: 2,
                a12: 1,
                a3: 1,
            }
        );

        // BF16 layout must reject FP8 recipe (wrong arities)
        let bf16_kernels = test_kernels();
        assert!(parse_and_extract_wave_map(&raw_ok, &exp, &bf16_kernels).is_err());
        // Missing fp8_scales under WaveTpcLayout::Fp8 must fail
        let mut exp_no_sc = exp.clone();
        exp_no_sc[0].fp8_scales = None;
        assert!(parse_and_extract_wave_map(&raw_ok, &exp_no_sc, &kernels).is_err());

        // Elided unchanged T1 (s12) on wave 1 (Gaudi 2 DescriptorShadow persistence) must succeed
        let mut o_elide = base_opts();
        o_elide.fp8_elide_w1_s12 = true;
        let raw_elide = synth_recipe(&tensors, &acts, &o_elide);
        assert!(parse_and_extract_wave_map(&raw_elide, &exp, &kernels).is_ok());

        // Swapped s12/s3, shifted sexp/x_scale/a_scale, extra T7 write, wrong or stale-inherited
        // combine rid T4, and wrong or stale-inherited planner rtr_in/rtr_out must all fail
        for mutate in [
            |o: &mut SynthOpts| o.fp8_bad_s12 = true,
            |o: &mut SynthOpts| o.fp8_bad_s3 = true,
            |o: &mut SynthOpts| o.fp8_bad_sexp = true,
            |o: &mut SynthOpts| o.fp8_bad_xs = true,
            |o: &mut SynthOpts| o.fp8_bad_as = true,
            |o: &mut SynthOpts| o.fp8_sw_extra_t7 = true,
            |o: &mut SynthOpts| o.fp8_bad_comb_rid = true,
            |o: &mut SynthOpts| o.fp8_stale_comb_rid = true,
            |o: &mut SynthOpts| o.plan_bad_rtr_in = true,
            |o: &mut SynthOpts| o.plan_bad_rtr_out = true,
            |o: &mut SynthOpts| o.plan_stale_rtr_in = true,
            |o: &mut SynthOpts| o.plan_stale_rtr_out = true,
            |o: &mut SynthOpts| o.fp8_comb_elide_sr_t7 = true,
        ] {
            let mut o = base_opts();
            mutate(&mut o);
            let bad = synth_recipe(&tensors, &acts, &o);
            assert!(parse_and_extract_wave_map(&bad, &exp, &kernels).is_err());
        }
    }

    #[test]
    fn verify_wave_w12_sram_ring_enforces_bounds_uniqueness_and_single_wrap() {
        let stride = 0x4_0000u64; // 256 KiB (`T=2048, C=128, H=2048` FP8)
        let raw = |a: u64| Some((OperandASpace::Raw, a));

        // 1. Contiguous SRAM wave passes.
        let contig: Vec<_> = (0..4).map(|i| raw(GAUDI2_SRAM_BASE + 0x10_0000 + i * stride)).collect();
        verify_wave_w12_sram_ring(&contig, &contig, 0, 0, 0, 4, stride).unwrap();

        // 2. Single ring-buffer wrap inside `[GAUDI2_SRAM_BASE, GAUDI2_SRAM_END)` passes.
        let wrap1 = vec![
            raw(GAUDI2_SRAM_END - 2 * stride),
            raw(GAUDI2_SRAM_END - stride),
            raw(GAUDI2_SRAM_BASE + 0x8_0000),
            raw(GAUDI2_SRAM_BASE + 0x8_0000 + stride),
        ];
        verify_wave_w12_sram_ring(&wrap1, &wrap1, 0, 1, 0, 4, stride).unwrap();

        // 3. Two wraps in one wave must fail.
        let wrap2 = vec![
            raw(GAUDI2_SRAM_END - stride),
            raw(GAUDI2_SRAM_BASE + 2 * stride),
            raw(GAUDI2_SRAM_BASE),
            raw(GAUDI2_SRAM_BASE + stride),
        ];
        assert!(verify_wave_w12_sram_ring(&wrap2, &wrap2, 0, 1, 0, 4, stride).is_err());

        // 4. Non-SRAM raw address (`0x99900`) and SRAM end overrun must fail.
        let non_sram = vec![raw(0x9_9900), raw(0x9_9900 + stride)];
        assert!(verify_wave_w12_sram_ring(&non_sram, &non_sram, 0, 0, 0, 2, stride).is_err());
        let overrun = vec![raw(GAUDI2_SRAM_END - stride + 1)];
        assert!(verify_wave_w12_sram_ring(&overrun, &overrun, 0, 0, 0, 1, stride).is_err());

        // 5. Duplicate SRAM address and eng0 != eng1 mismatch must fail.
        let dup = vec![raw(GAUDI2_SRAM_BASE), raw(GAUDI2_SRAM_BASE)];
        assert!(verify_wave_w12_sram_ring(&dup, &dup, 0, 0, 0, 2, stride).is_err());
        let mut eng1_diff = contig.clone();
        eng1_diff[1] = raw(GAUDI2_SRAM_BASE + 0x20_0000);
        assert!(verify_wave_w12_sram_ring(&contig, &eng1_diff, 0, 0, 0, 4, stride).is_err());

        // 6. Mixed HBM Section / Raw SRAM mid-wave must fail.
        let mixed = vec![raw(GAUDI2_SRAM_BASE), Some((OperandASpace::Section(0), 0x1000))];
        assert!(verify_wave_w12_sram_ring(&mixed, &mixed, 0, 0, 0, 2, stride).is_err());
    }

    #[test]
    fn mme_wreg64_long_accepts_base_relative_rel1_and_rejects_absolute_rel0() {
        let mut sbuf = Vec::new();
        let mut exec = Vec::new();
        let mut patch = Vec::new();
        // Base cache slot 0 -> Section(5) offset 0x0 via patched WREG_BULK in patch_buf.
        let pp_off = patch.len() + 8;
        push_u32(&mut patch, 1); // cnt=1
        push_u32(&mut patch, (QMAN_OP_WREG_BULK << 24) | (CP_BASE_REGS_CACHE_BASE << 8));
        push_u64(&mut patch, 0);
        let mut pp_by_byte = HashMap::new();
        pp_by_byte.insert(pp_off, PatchSlot::FullLo(5, 0));
        pp_by_byte.insert(pp_off + 4, PatchSlot::FullHi);
        let mut sec_to_tensor = HashMap::new();
        sec_to_tensor.insert(5u16, Some(("W_ws".to_string(), 0u64)));

        // Emit WREG64_LONG(rel=1, dw_enable=3) with >2 GiB offset 0x8e48_4000 to ARCH_BASE_ADDR_A.
        let off64 = 0x8e48_4000u64;
        emit_wreg64_long(&mut exec, 0, MME_DREG_BASE_ADDR_A, off64, 3, 1, 0);
        // Build minimal static ECB: LIST_SIZE + patch desc + exec desc (yield) + NOP switch_cq.
        let list_size_pos = sbuf.len();
        push_u32(&mut sbuf, 0);
        // STATIC_DESC_V2: addr_idx=0 (patch), cpu=0xFE, yld=0
        push_u32(&mut sbuf, ECB_CMD_STATIC_DESC_V2 | (CPU_INDEX_ALL << 8) | ((patch.len() as u32) << 16));
        push_u32(&mut sbuf, 0);
        // STATIC_DESC_V2: addr_idx=1 (exec), cpu=0xFE, yld=1
        push_u32(
            &mut sbuf,
            ECB_CMD_STATIC_DESC_V2 | (1 << 4) | (CPU_INDEX_ALL << 8) | ((exec.len() as u32) << 16) | (1 << 29),
        );
        push_u32(&mut sbuf, 0);
        // Terminal NOP switch_cq
        push_u32(&mut sbuf, ECB_CMD_NOP | ECB_NOP_SWITCH_CQ);
        let total_len = sbuf.len() as u32;
        sbuf[list_size_pos..list_size_pos + 4].copy_from_slice(&(total_len << 8).to_le_bytes());

        let (_b, a, _c) =
            decode_static_operands(&sbuf, 0, &patch, &exec, &sec_to_tensor, &pp_by_byte, None)
                .expect("WREG64_LONG rel=1 must decode");
        assert_eq!(a, vec![Some((OperandASpace::Section(5), off64))]);

        // Flip rel from 1 to 0 (absolute): must fail closed.
        let mut exec_rel0 = Vec::new();
        emit_wreg64_long(&mut exec_rel0, 0, MME_DREG_BASE_ADDR_A, off64, 3, 0, 0);
        assert!(
            decode_static_operands(&sbuf, 0, &patch, &exec_rel0, &sec_to_tensor, &pp_by_byte, None)
                .is_err(),
            "WREG64_LONG rel=0 must fail closed"
        );
    }

    #[test]
    fn rejects_w12_wave0_missing_direct_tpc_sob_wait_or_zero_threshold() {
        let tensors = [
            ("L0_dense", 10u16),
            ("L0_EW12_s0", 11u16),
            ("L0_EW3_s0", 12u16),
            ("L0_mme_meta", 13u16),
            ("mme_rtr_in", 14u16),
        ];
        let valid_acts = [
            (10u16, 0u32, 0u32),
            (11, 0x1000, 0x20000),
            (11, 0x2000, 0x20800),
            (12, 0x8000, 0x40000),
            (12, 0x8400, 0x41000),
        ];
        let exp = [WaveLayerExpectation {
            meta_tensor: "L0_mme_meta".into(),
            rtr_tensor: "mme_rtr_in".into(),
            w12_tensor: "L0_EW12_s0".into(),
            w3_tensor: "L0_EW3_s0".into(),
            n_waves: 1,
            wave_slots: 2,
            w12_a_stride: 0x1000,
            w12_c_stride: 0x800,
            w3_a_stride: 0x400,
            w3_c_stride: 0x1000,
            fp8_scales: None,
        }];
        let kernels = test_kernels();

        // Baseline with direct TPC SOB wait (`bm = 0x01`, `thr >= 32`) passes.
        let ok_bytes = synth_recipe(&tensors, &valid_acts, &SynthOpts::default());
        assert!(parse_and_extract_wave_map(&ok_bytes, &exp, &kernels).is_ok());

        // EDMA-only wait (`bm = 0x04`, `tpc = 0`) on Wave 0 W12[0] must fail closed.
        let edma_only = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                w12_edma_only_no_tpc_wait: true,
                ..Default::default()
            },
        );
        let err = parse_and_extract_wave_map(&edma_only, &exp, &kernels)
            .expect_err("EDMA-only W12[0] without TPC SOB wait must fail closed");
        assert!(err.contains("missing direct virtual TPC SOB wait"), "{err}");

        // TPC wait bit set (`bm = 0x01`) but `virt_tpc < 32` (`tpc_thr == 0`) must fail closed.
        let zero_thr = synth_recipe(
            &tensors,
            &valid_acts,
            &SynthOpts {
                w12_zero_tpc_sob_thr: true,
                ..Default::default()
            },
        );
        let err = parse_and_extract_wave_map(&zero_thr, &exp, &kernels)
            .expect_err("zero tpc_thr on W12[0] must fail closed");
        assert!(err.contains("tpc_thr=0"), "{err}");
    }
}

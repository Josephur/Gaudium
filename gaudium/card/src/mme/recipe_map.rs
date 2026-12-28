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


use std::collections::HashMap;

use crate::synapse::recipe_cache::sha256_hex;

mod mme_decode;
mod parse;
mod tpc_decode;
mod v2;
mod wave;
mod wave_verify;

#[cfg(test)]
mod tests;

pub use parse::parse_recipe_mme_activations;
pub use v2::{audit_dense_fp8, parse_and_extract_wave_v2, WaveBuffersV2};
pub use wave::{extract_wave_map, parse_and_extract_wave_map};

use parse::parse_activations;
#[cfg(test)]
use mme_decode::{decode_dynamic_mme_wds, decode_static_operands};
#[cfg(test)]
use wave_verify::verify_wave_w12_sram_ring;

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

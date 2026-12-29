//! Shared Wave MME routed-MoE graph builder and runtime (V1 and V2, BF16 & FP8).
//!
//! Replaces both TPC indexed MoE (`gaudium_moe_idx_*`) and vendor `moe_bf16` (for `T <= 64`) /
//! `moe_hf8` (for `T <= 2048`) when `--mme-firmware` is active with `CAP_WAIT_VIRT_TPC_SOB`:
//! - On-card `gaudium_moe_wave_plan` (`_fp8`) packs the layer's `K * T` assignments into `<= S`
//!   slots of capacity `C`. V1 emits `u16` indices. Mode 3 emits one 32-byte slot per descriptor
//!   with the exact active height and wave-local A/C row offsets. The graph retains its static pitch.
//! - Each wave runs `B <= 64` independent `gemm` W12 ops back-to-back -> fused
//!   `gaudium_moe_wave_swiglu` (`_fp8`) -> `B` independent `gemm` W3 ops back-to-back, eliminating
//!   MME<->TPC ping-pong bubbles while letting the MME Engine ARC firmware patch each slot's
//!   `ARCH_BASE_ADDR_B` (or skip unused slots with `NULL_DESC`) after waiting on the activation's
//!   own virtual TPC SOB (`FLAG_WAIT_VIRT_TPC_SOB`).
//! - FP8 Wave MME quantizes gathered input rows dynamically per row (`gaudium_moe_wave_gather_fp8`,
//!   `amax / 240`), runs unit-scale pure-MME FP8 `gemm(fp8_143, fp8_143 -> bf16)` ops with zero
//!   post-GEMM TPC scale nodes, fuses per-channel `EW12_scale` + `x_scale` dequant, SwiGLU, and
//!   dynamic per-row FP8 requant in `gaudium_moe_wave_swiglu_fp8`, and fuses per-channel `EW3_scale`
//!   + `a_scale` dequant, weighted combine, and residual add in `gaudium_moe_wave_comb_fp8`.
//! - Exact activation positions are extracted off-card from each compiled `.recipe` via
//!   [`crate::mme::recipe_map`] so dense GEMMs, QSA chunk buckets, and multi-wave layers never
//!   rely on heuristic activation counts.

use g2cf_proto::mme_indirect as abi;
use crate::engine::direct_experts::Pass;
use crate::mme::layout as fw;
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::{GraphBuilder, NodeId, TensorId};
use crate::synapse::ops::u32_params;
use crate::verified as v;

/// Maximum batch width `T` lowered through BF16 Wave MME (`T <= 64`).
///
/// Covers all single-token, batched, and speculative decode steps plus small/medium prefill tiles
/// (keeping `K=0`, batched, and speculative decode bit-identical on the same MME arithmetic),
/// while wide BF16 prefill tiles (`T >= 128`, e.g. `T = 2048`) keep Habana's native `moe_bf16`.
pub const WAVE_BF16_MAX_T: u64 = 64;
/// Maximum batch width `T` lowered through FP8 Wave MME (`T <= 2048`).
///
/// Covers all single-token (`T=1`), speculative (`T=8`), batched (`T=2..32`), and full-ladder
/// FP8 / `hybrid-moe-fp8` prefill tiles (`T=1..2048`), eliminating slow `moe_hf8` prefill
/// compiles while keeping exact dynamic per-row FP8 scaling across every decode and prefill tile
/// width. All 40 Qwen4 layers at `T = 2048` stay well within `WAVE_RTR_CAP_U16` (`65536`) under
/// `arm_prefill_tile`'s disjoint per-layer `configure_relative` router layout (`~43.8K <= 65536`).
pub const WAVE_FP8_MAX_T: u64 = 2048;
/// Maximum slots per wave (Synapse `split(axis=2)` output limit = 64).
pub const WAVE_MAX_SLOTS_PER_WAVE: u64 = 64;
/// Maximum total slots supported by `moe_wave_gaudi2.c` (`__local__ int SLOT_EXP[512]`).
pub const WAVE_MAX_TOTAL_SLOTS: u64 = 512;
/// Fixed HBM router capacity in `u16` entries (`G2CF_MME_MAX_ROUTER_ENTRIES`).
pub const WAVE_RTR_CAP_U16: u64 = fw::MAX_ROUTER_ENTRIES;
/// Fixed HBM router tensor length in `i32` elements (`ceil(WAVE_RTR_CAP_U16 / 2) = 32768`).
pub const WAVE_RTR_CAP_I32: u64 = 32768;
/// Byte stride between consecutive layers' 8-word (`32 B`) `meta` descriptors (128-byte aligned).
pub const WAVE_META_STRIDE_BYTES: u64 = 128;
/// 4 KiB alignment for every per-recipe metadata slice base inside [`MME_WAVE_CTRL_BUF`]
/// (Synapse persistent section base alignment).
pub const WAVE_META_SLICE_ALIGN: u64 = 4096;
/// Metadata slot index reserved exclusively for `arm_prefill_tile()` (`L_mme_meta`).
pub const WAVE_PREFILL_META_SLOT: usize = 0;
/// Total disjoint metadata slots allocated inside [`MME_WAVE_CTRL_BUF`]: slot `0` is reserved for
/// `arm_prefill_tile()`, and slots `1..WAVE_MAX_META_SLOTS` are assigned 1-to-1 to distinct
/// monolithic recipe fingerprints (`255` monolithic recipes).
pub const WAVE_MAX_META_SLOTS: usize = 256;
/// Planned scratch buffer name for the single 256 MiB-window-aligned Wave MME control block
/// (`table + rtr + meta`).
pub const MME_WAVE_CTRL_BUF: &str = "mme_wave_ctrl";

/// Returns `true` when `name` is a Wave MME dynamic router tensor (`mme_rtr_in`, `L_mme_rtr`,
/// or `L<l>_mme_rtr`).
pub fn is_mme_wave_rtr_tensor(name: &str) -> bool {
    if name == "mme_rtr_in" || name == "L_mme_rtr" {
        return true;
    }
    let Some(rest) = name.strip_prefix('L').and_then(|s| s.strip_suffix("_mme_rtr")) else {
        return false;
    };
    !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit())
}

/// Parses layer index `l` from a Wave MME per-layer metadata tensor (`L<l>_mme_meta`).
pub fn parse_mme_wave_meta_layer(name: &str) -> Option<usize> {
    let digits = name.strip_prefix('L')?.strip_suffix("_mme_meta")?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// Returns `true` when `name` is a Wave MME control tensor (`*_mme_rtr` or `*_mme_meta`) backed
/// by [`MME_WAVE_CTRL_BUF`] rather than an individual scratch allocation.
pub fn is_mme_wave_ctrl_tensor(name: &str) -> bool {
    name == "L_mme_meta" || is_mme_wave_rtr_tensor(name) || parse_mme_wave_meta_layer(name).is_some()
}

/// If `name` is a 2-D Wave MME weight sentinel (`L_EW12_s0`, `L_EW3_s0`, `L<l>_EW12_s0`,
/// `L<l>_EW3_s0`), returns the underlying full 3-D stacked weight name (`L_EW12`, `L_EW3`,
/// `L<l>_EW12`, `L<l>_EW3`).
pub fn mme_wave_sentinel_base(name: &str) -> Option<&str> {
    let base = name.strip_suffix("_s0")?;
    let suffix = base.strip_prefix("L_").or_else(|| {
        let rest = base.strip_prefix('L')?;
        let sep = rest.find('_')?;
        let digits = &rest[..sep];
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        Some(&rest[sep + 1..])
    })?;
    if matches!(suffix, "EW12" | "EW3") {
        Some(base)
    } else {
        None
    }
}

/// TPC kernel ELFs required whenever a graph lowers routed MoE through Wave MME BF16.
pub const MME_WAVE_BF16_ELFS: &[&str] = &[
    "GAUDIUM_MGATHER_ELF",
    "GAUDIUM_MCOMB_ELF",
    "GAUDIUM_MWPLAN_ELF",
    "GAUDIUM_MWSWIGLU_ELF",
];

/// TPC kernel ELFs required whenever a graph lowers routed MoE through Wave MME FP8.
pub const MME_WAVE_FP8_ELFS: &[&str] = &[
    "GAUDIUM_MWPLAN8_ELF",
    "GAUDIUM_MWGATHER8_ELF",
    "GAUDIUM_MWSWIGLU8_ELF",
    "GAUDIUM_MWCOMB8_ELF",
];

/// Required Wave MME TPC kernel ELFs for `spec` (`FP8` or `BF16` routed experts).
pub fn mme_wave_required_elfs(spec: &ModelSpec) -> &'static [&'static str] {
    if spec.has_fp8_moe() {
        MME_WAVE_FP8_ELFS
    } else {
        MME_WAVE_BF16_ELFS
    }
}

pub use crate::mme::layout::{is_mme_wave_only_hash_key, MME_WAVE_GC_SETTINGS};

/// Verified Wave MME geometry `(c, req_slots, wave_slots, n_waves, total_slots)` for one batch width `t`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WaveGeometry {
    pub c: u64,
    pub req_slots: u64,
    pub wave_slots: u64,
    pub n_waves: u64,
    pub total_slots: u64,
}

/// Selects the per-slot row capacity ceiling for batch width `t`: `64` across all `t <= 2048`.
///
/// Keeping `C = 64` at `T = 2048` (`K = 8, NE = 256` -> `req_slots = 508`, `n_waves = 8`,
/// `total_slots = 512 <= WAVE_MAX_TOTAL_SLOTS`, `S * C = 32,768` vs `49,152` at `C = 128`):
/// 1. Matches mean tokens/expert (`16,384 / 256 = 64.0`) and cuts `mw_gather`/`mw_comb` HBM
///    traffic by 33% (`32,768` vs `49,152` padded rows);
/// 2. Keeps each `W12.A` slice at `128 KiB` (HBM-backed, avoiding Synapse's 48 MiB SRAM eDMA
///    prefetch that strips Wave 0 `W12[0]`'s direct `VIRTUAL_SOB_INDEX_TPC` wait `bm & 1`);
/// 3. Keeps all 40 Qwen4 layers well inside `WAVE_RTR_CAP_U16 = 65,536` (`53,991 <= 65,536`).
pub fn wave_max_slot_cap(_t: u64) -> u64 {
    64
}

/// Computes the verified Wave MME slot geometry for `(k, t, ne)`, returning `None` if the
/// requested batch exceeds the planner's verified slot cap (`WAVE_MAX_TOTAL_SLOTS = 512`).
pub fn wave_geometry(k: u64, t: u64, ne: u64) -> Option<WaveGeometry> {
    if k == 0 || t == 0 || ne == 0 || ne > 512 {
        return None;
    }
    let c = v::mw_slot_cap(t, wave_max_slot_cap(t));
    let req_slots = v::mw_min_slots(k, t, ne, c);
    if !v::mw_slots_fit(req_slots, WAVE_MAX_SLOTS_PER_WAVE, WAVE_MAX_TOTAL_SLOTS) {
        return None;
    }
    let wave_slots = v::mw_wave_width(req_slots, WAVE_MAX_SLOTS_PER_WAVE);
    let n_waves = v::mw_waves(req_slots, WAVE_MAX_SLOTS_PER_WAVE);
    let total_slots = v::mw_total_slots(req_slots, WAVE_MAX_SLOTS_PER_WAVE);
    debug_assert_eq!(total_slots, n_waves * wave_slots);
    debug_assert!(total_slots >= req_slots && total_slots <= WAVE_MAX_TOTAL_SLOTS);
    Some(WaveGeometry {
        c,
        req_slots,
        wave_slots,
        n_waves,
        total_slots,
    })
}

/// Exhaustive model-family support table for BF16 Wave MME (`AGENTS.md` §3b).
///
/// Only `Qwen4Moe` is wired in this PR; `Qwen3Moe`, `Qwen35Moe`, and `Inkling2` are tracked in a
/// follow-up issue so each family's runtime and exactness verification lands cleanly.
pub fn mme_wave_bf16_supported_family(family: ModelFamily) -> bool {
    match family {
        ModelFamily::Qwen4Moe => true,
        ModelFamily::Qwen3
        | ModelFamily::Qwen35Dense
        | ModelFamily::Qwen3Moe
        | ModelFamily::Qwen35Moe
        | ModelFamily::Gemma4
        | ModelFamily::Gemma4Assistant
        | ModelFamily::Inkling2
        | ModelFamily::MuseGlimmer
        | ModelFamily::NemoChonk => false,
    }
}

/// Verified BF16 Wave MME eligibility decision for a model and batch width `t`.
pub fn mme_wave_bf16_eligible(
    spec: &ModelSpec,
    has_mme_fw: bool,
    is_cal: bool,
    t: u64,
) -> bool {
    if !mme_wave_bf16_supported_family(spec.family) || !spec.is_moe() {
        return false;
    }
    if spec.hidden == 0
        || !spec.hidden.is_multiple_of(128)
        || spec.moe_intermediate == 0
        || !spec.moe_intermediate.is_multiple_of(128)
        || spec.experts_per_tok == 0
        || spec.experts_per_tok > 16
    {
        return false;
    }
    let slots_ok = v::mw_bf16_t_eligible(t, WAVE_BF16_MAX_T)
        && wave_geometry(spec.experts_per_tok, t, spec.n_experts).is_some();
    let table_ok = table_fits_checked(spec.n_layers, spec.n_experts);
    let is_spilled = spec.moe_slots.spill(spec.n_experts).is_some();
    let is_packed = !matches!(spec.moe_slots.pack, v::MpPlan::MpPlain);
    let is_ar = spec.autoround_plan.is_some();
    // TODO(rusty-bends-overhaul): pass routed-expert FP8 flag explicitly into mw_bf16_eligible
    v::mw_bf16_eligible(
        has_mme_fw,
        spec.moe_routed,
        spec.has_fp8_moe(),
        is_cal,
        is_spilled,
        is_packed,
        is_ar,
        slots_ok,
        table_ok,
    )
}

/// Checked wrapper over `v::mw_table_fits` that stays total even on oversized `u64` inputs
/// (avoiding overflow in `1 + 2 * n_layers * ne`) and excludes the `0xFFFF` skip sentinel.
fn table_fits_checked(n_layers: u64, ne: u64) -> bool {
    let Some(two_l) = n_layers.checked_mul(2) else {
        return false;
    };
    let Some(total_exp) = two_l.checked_mul(ne) else {
        return false;
    };
    if total_exp.checked_add(1).is_none() {
        return false;
    }
    v::mw_table_fits(
        n_layers,
        ne,
        fw::MAX_TABLE_ENTRIES,
        u64::from(fw::ROUTER_SKIP_SENTINEL),
    )
}

/// Maximum hidden size staged in FP8 Wave MME gather VLM (`XV[32]` x 128 BF16 = 4096).
pub const WAVE_FP8_MAX_HIDDEN: u64 = 4096;
/// Maximum expert intermediate width staged in FP8 Wave MME SwiGLU VLM (`S12G[32]`/`HV[32]` = 2048).
pub const WAVE_FP8_MAX_EF: u64 = 2048;
/// FP8 Wave MME 256-element vector alignment on `hidden` and `moe_intermediate`.
pub const WAVE_FP8_ALIGN: u64 = 256;
/// Maximum active experts per token staged in Wave MME SLM (`PK[16]`/`EK[16]`/`WK[16]`).
pub const WAVE_FP8_MAX_K: u64 = 16;

/// Verified FP8 Wave MME eligibility decision for a model and batch width `t`.
pub fn mme_wave_fp8_eligible(
    spec: &ModelSpec,
    has_mme_fw: bool,
    is_cal: bool,
    t: u64,
) -> bool {
    if !mme_wave_bf16_supported_family(spec.family) || !spec.is_moe() {
        return false;
    }
    let shape_ok = v::mw_fp8_shape_ok(
        spec.hidden,
        spec.moe_intermediate,
        spec.experts_per_tok,
        WAVE_FP8_MAX_HIDDEN,
        WAVE_FP8_MAX_EF,
        WAVE_FP8_ALIGN,
        WAVE_FP8_MAX_K,
    );
    let slots_ok = v::mw_bf16_t_eligible(t, WAVE_FP8_MAX_T)
        && wave_geometry(spec.experts_per_tok, t, spec.n_experts).is_some();
    let table_ok = table_fits_checked(spec.n_layers, spec.n_experts);
    let is_spilled = spec.moe_slots.spill(spec.n_experts).is_some();
    let is_packed = !matches!(spec.moe_slots.pack, v::MpPlan::MpPlain);
    let is_ar = spec.autoround_plan.is_some();
    // TODO(rusty-bends-overhaul): pass routed-expert FP8 flag explicitly into mw_fp8_eligible
    v::mw_fp8_eligible(
        has_mme_fw,
        spec.moe_routed,
        spec.has_fp8_moe(),
        is_cal,
        is_spilled,
        is_packed,
        is_ar,
        shape_ok,
        slots_ok,
        table_ok,
    )
}

/// Verified Wave MME eligibility for `spec` (dispatches to FP8 or BF16 based on `spec.has_fp8_moe()`).
pub fn mme_wave_eligible(spec: &ModelSpec, has_mme_fw: bool, is_cal: bool, t: u64) -> bool {
    if spec.has_fp8_moe() {
        mme_wave_fp8_eligible(spec, has_mme_fw, is_cal, t)
    } else {
        mme_wave_bf16_eligible(spec, has_mme_fw, is_cal, t)
    }
}

/// Model-level BF16 Wave MME eligibility: enables the shared control window iff every decode width
/// `1..=max_decode_t` is eligible (guaranteeing zero fallback split between `K=0`, batched, and
/// speculative decode; wider prefill tiles `T > WAVE_BF16_MAX_T` stay on native `moe_bf16`).
pub fn mme_wave_bf16_model_eligible(
    spec: &ModelSpec,
    has_mme_fw: bool,
    is_cal: bool,
    max_decode_t: u64,
) -> bool {
    mme_wave_bf16_eligible(spec, has_mme_fw, is_cal, 1)
        && mme_wave_bf16_eligible(spec, has_mme_fw, is_cal, max_decode_t.max(1))
}

/// Model-level FP8 Wave MME eligibility: enables the shared control window iff every decode width
/// `1..=max_decode_t` is eligible (guaranteeing zero fallback split between `K=0`, batched, and
/// speculative decode, and full-ladder FP8 / `hybrid-moe-fp8` prefill up to `WAVE_FP8_MAX_T = 2048`).
pub fn mme_wave_fp8_model_eligible(
    spec: &ModelSpec,
    has_mme_fw: bool,
    is_cal: bool,
    max_decode_t: u64,
) -> bool {
    mme_wave_fp8_eligible(spec, has_mme_fw, is_cal, 1)
        && mme_wave_fp8_eligible(spec, has_mme_fw, is_cal, max_decode_t.max(1))
}

/// Model-level Wave MME eligibility for `spec` (BF16 or FP8 routed experts).
pub fn mme_wave_model_eligible(
    spec: &ModelSpec,
    has_mme_fw: bool,
    is_cal: bool,
    max_decode_t: u64,
) -> bool {
    if spec.has_fp8_moe() {
        mme_wave_fp8_model_eligible(spec, has_mme_fw, is_cal, max_decode_t)
    } else {
        mme_wave_bf16_model_eligible(spec, has_mme_fw, is_cal, max_decode_t)
    }
}

/// Verified HBM control-window layout `(table_bytes, rtr_bytes, meta_bytes, span, alloc_bytes)`
/// for a model with `(n_layers, ne)` routed layers/experts.
///
/// Allocates [`WAVE_MAX_META_SLOTS`] disjoint 4 KiB-aligned metadata slices (`meta_slice_bytes`
/// each): slot `0` (`meta_off`) is reserved for `arm_prefill_tile()` and slots `1..meta_slots`
/// hold per-recipe monolithic `meta_rows` so switching monolithic recipes needs zero H2D copies
/// and zero `compute_stream` drains.
///
/// Uses `v::nc_window_room(span)` so `v::nc_window_place` always finds a contiguous subrange
/// inside one 256 MiB `ARC_REGION6_HBM2` window with zero boundary crossings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CtrlWindowPlan {
    pub table_entries: u32,
    pub table_bytes: u64,
    pub rtr_off: u64,
    pub rtr_bytes: u64,
    pub meta_off: u64,
    pub meta_slice_bytes: u64,
    pub meta_slots: u64,
    pub meta_bytes: u64,
    pub span: u64,
    pub alloc_bytes: u64,
}

// TODO(rusty-bends-overhaul): The entire stack fits its allocation and the final byte stays in HBM.
#[cfg(test)]
pub(crate) fn expert_bank(
    base: u64, allocation: u64, k: u64, n: u64, ne: u64, fp8: bool,
) -> Result<u64, String> {
    let element = v::mw_elem_bytes(fp8);
    let size = k.checked_mul(n)
        .and_then(|x| x.checked_mul(element))
        .and_then(|x| x.checked_mul(ne))
        .filter(|&x| x > 0 && x <= allocation)
        .ok_or("short or overflowing expert weight allocation")?;
    if base % element != 0 || !fw::hbm_prefix_ok(base)
        || !base.checked_add(size - 1).is_some_and(fw::hbm_prefix_ok)
    {
        return Err("expert weight span outside aligned user HBM".into());
    }
    Ok(base)
}

// TODO(rusty-bends-overhaul): Only the exact target may use V2 storage. A co-served
// family may use the ordinary path only if it cannot match the staged window geometry.
pub(crate) fn bucket_target_allowed(spec: &ModelSpec, mixed: bool) -> bool {
    v2_model(spec)
        || (mixed && spec.family != ModelFamily::Qwen4Moe && (spec.n_layers, spec.n_experts) != (40, 256))
}

pub(crate) fn v2_model(spec: &ModelSpec) -> bool {
    spec.family == ModelFamily::Qwen4Moe
        && (spec.n_layers, spec.hidden, spec.moe_intermediate, spec.n_experts, spec.experts_per_tok)
            == (40, 2048, 512, 256, 8)
}

const BUCKET_SLOT_BYTES: u64 = abi::G2CF_MME_SLOT_SIZE_V2 as u64;
const BUCKET_EXPERT_BYTES: u64 = abi::G2CF_MME_EXPERT_SIZE_V2 as u64;
const BUCKET_TABLE_BYTES: u64 = 40 * 2 * 2 * 256 * BUCKET_EXPERT_BYTES;
const BUCKET_SLOTS: u64 = 16384;
const BUCKET_RUN_TABLE: u64 = abi::COMPACT_MAX_RUNS as u64 * abi::COMPACT_RUN_BYTES as u64;
const BUCKET_WORD_BYTES: u64 = abi::COMPACT_SLOT_BYTES as u64;
const BUCKET_COMPACT_BYTES: u64 = BUCKET_RUN_TABLE + BUCKET_SLOTS * BUCKET_WORD_BYTES;
const BUCKET_RESIDENT_COUNT: u64 = 3;
const BUCKET_RESIDENT_BYTES: u64 = BUCKET_TABLE_BYTES / 2 + BUCKET_SLOTS * BUCKET_SLOT_BYTES;

fn bucket_compact_image() -> bool {
    crate::mme::start::started().is_some_and(|s| s.is_compact())
}

fn bucket_staged(n_layers: u64, ne: u64) -> bool {
    (n_layers, ne) == (40, 256)
        && crate::mme::start::started().is_some_and(|s| s.buckets_requested && s.is_v2())
}

fn bucket_router_words(spec: &ModelSpec, t: u64) -> u64 {
    if bucket_staged(spec.n_layers, spec.n_experts) && (2..=16).contains(&t) {
        if bucket_compact_image() {
            BUCKET_SLOTS
        } else {
            BUCKET_SLOTS * BUCKET_SLOT_BYTES / 4
        }
    } else {
        WAVE_RTR_CAP_I32
    }
}

// TODO(rusty-bends-overhaul): V2 storage extends the disjoint V1 table and fits all declared slots.
fn bucket_storage(v2: bool, table: u64, router: u64) -> (u64, u64) {
    if v2 && bucket_compact_image() {
        (
            table + BUCKET_RESIDENT_COUNT * BUCKET_COMPACT_BYTES + BUCKET_RUN_TABLE,
            router.max(BUCKET_SLOTS * BUCKET_WORD_BYTES),
        )
    } else if v2 {
        (
            table + BUCKET_RESIDENT_COUNT * BUCKET_RESIDENT_BYTES + BUCKET_TABLE_BYTES,
            BUCKET_SLOTS * BUCKET_SLOT_BYTES,
        )
    } else {
        (table, router)
    }
}

pub fn ctrl_window_plan(n_layers: u64, ne: u64) -> Result<CtrlWindowPlan, String> {
    window_plan(n_layers, ne, bucket_staged(n_layers, ne))
}

fn window_plan(n_layers: u64, ne: u64, v2: bool) -> Result<CtrlWindowPlan, String> {
    if !table_fits_checked(n_layers, ne) {
        return Err(format!(
            "Wave MME table ({n_layers} layers x {ne} experts) exceeds firmware/sentinel limit {}",
            fw::MAX_TABLE_ENTRIES.min(u64::from(fw::ROUTER_SKIP_SENTINEL))
        ));
    }
    let table_entries = v::mw_table_len(n_layers, ne);
    let table_raw = table_entries
        .checked_mul(fw::ENTRY_BYTES)
        .ok_or_else(|| "Wave MME table byte size overflow".to_string())?;
    let table_bytes = v::align_up(table_raw, 4096);
    let rtr_i32 = v::mw_rtr_i32_len(WAVE_RTR_CAP_U16);
    debug_assert_eq!(rtr_i32, WAVE_RTR_CAP_I32);
    let rtr_bytes = v::align_up(rtr_i32 * 4, 4096);
    let (table_bytes, rtr_bytes) = bucket_storage(v2, table_bytes, rtr_bytes);
    let meta_raw = n_layers
        .checked_mul(WAVE_META_STRIDE_BYTES)
        .ok_or_else(|| "Wave MME metadata byte size overflow".to_string())?;
    // TODO(rusty-bends-overhaul): prove `meta_slice_bytes` is 4 KiB-aligned (`WAVE_META_SLICE_ALIGN`),
    // covers `n_layers * WAVE_META_STRIDE_BYTES`, and `meta_slots * meta_slice_bytes == meta_bytes`
    // yields pairwise-disjoint slices strictly inside `[meta_off, span)`.
    let meta_slice_bytes = v::align_up(meta_raw, WAVE_META_SLICE_ALIGN);
    let meta_slots = WAVE_MAX_META_SLOTS as u64;
    let meta_bytes = meta_slice_bytes
        .checked_mul(meta_slots)
        .ok_or_else(|| "Wave MME multi-slot metadata byte size overflow".to_string())?;
    if table_bytes
        .checked_add(rtr_bytes)
        .and_then(|s| s.checked_add(meta_bytes))
        .and_then(|s| s.checked_mul(2))
        .is_none()
    {
        return Err("Wave MME control window layout overflow".to_string());
    }
    let rtr_off = table_bytes;
    let meta_off = v::mw_ctrl_meta_off(table_bytes, rtr_bytes);
    let span = v::mw_ctrl_span(table_bytes, rtr_bytes, meta_bytes);
    if span < meta_off || meta_off < rtr_off {
        return Err("Wave MME control window layout overflow".to_string());
    }
    let alloc_bytes = v::nc_window_room(span);
    if alloc_bytes == 0 || alloc_bytes > fw::HBM_WIN_SIZE {
        return Err(format!(
            "Wave MME control room {alloc_bytes} (2 * {span}) exceeds 256 MiB firmware window"
        ));
    }
    Ok(CtrlWindowPlan {
        table_entries: table_entries as u32,
        table_bytes,
        rtr_off,
        rtr_bytes,
        meta_off,
        meta_slice_bytes,
        meta_slots,
        meta_bytes,
        span,
        alloc_bytes,
    })
}

/// Computes the 4 KiB-aligned HBM base address of metadata slot `slot_idx` inside the control
/// window (`meta_addr + slot_idx * plan.meta_slice_bytes`), failing closed on slot exhaustion or
/// out-of-bounds offsets.
// TODO(rusty-bends-overhaul): prove `slot_idx < plan.meta_slots` implies
// `[slot_base, slot_base + plan.meta_slice_bytes)` is 4 KiB-aligned relative to `meta_addr`,
// pairwise-disjoint for distinct `slot_idx`, and strictly within `[meta_addr, meta_addr + plan.meta_bytes)`.
pub fn meta_slot_base(meta_addr: u64, plan: &CtrlWindowPlan, slot_idx: usize) -> Result<u64, String> {
    let idx = slot_idx as u64;
    if idx >= plan.meta_slots {
        return Err(format!(
            "Wave MME metadata slot {slot_idx} exhausted (capacity {} slots, {} monolithic)",
            plan.meta_slots,
            plan.meta_slots.saturating_sub(1)
        ));
    }
    let off = idx
        .checked_mul(plan.meta_slice_bytes)
        .ok_or_else(|| "Wave MME metadata slot offset overflow".to_string())?;
    if off
        .checked_add(plan.meta_slice_bytes)
        .is_none_or(|end| end > plan.meta_bytes)
    {
        return Err("Wave MME metadata slot exceeds planned meta_bytes".to_string());
    }
    meta_addr
        .checked_add(off)
        .ok_or_else(|| "Wave MME metadata slot address overflow".to_string())
}

/// Computes the 4-byte-aligned router prefix byte count (`v::mw_rtr_i32_len(prev_total_mme_acts) * 4`)
/// covering every `u16` entry `0..prev_total_mme_acts` (including the trailing high halfword on odd
/// counts), checked `<= plan.rtr_bytes`.
// TODO(rusty-bends-overhaul): prove for any `prev_total_mme_acts <= WAVE_RTR_CAP_U16`,
// `dirty_bytes` is a multiple of 4, `dirty_bytes >= 2 * prev_total_mme_acts`, and
// `dirty_bytes <= plan.rtr_bytes`.
pub fn rtr_dirty_bytes(prev_total_mme_acts: u32, plan: &CtrlWindowPlan) -> Result<u64, String> {
    let acts = u64::from(prev_total_mme_acts);
    if acts > WAVE_RTR_CAP_U16 {
        return Err(format!(
            "Wave MME dirty router count {prev_total_mme_acts} exceeds cap {WAVE_RTR_CAP_U16}"
        ));
    }
    let i32_len = v::mw_rtr_i32_len(acts);
    let bytes = i32_len
        .checked_mul(4)
        .ok_or_else(|| "Wave MME dirty router byte size overflow".to_string())?;
    if bytes > plan.rtr_bytes {
        return Err(format!(
            "Wave MME dirty router bytes {bytes} exceed planned rtr_bytes {}",
            plan.rtr_bytes
        ));
    }
    Ok(bytes)
}

/// Appends the BF16 Wave MME routed-MoE subgraph (`gaudium_moe_wave_plan` -> `gaudium_moe_mgather`
/// -> `W` waves of `[B × W12 gemm -> gaudium_moe_wave_swiglu -> B × W3 gemm]` ->
/// `gaudium_moe_mcomb`) writing `sr = mo + sum_k w_k expert_k(h2)`.
///
/// `dense_mme_before` lists any preceding dense MME nodes of the same layer (such as `mhc_W_inj`)
/// that are not data ancestors of `mo`/`rid`, guaranteeing zero dense MME ops interleave with
/// Wave 0..W-1. `meta_layer_idx` is `l` for monolithic trunk graphs (`L<l>_meta` at offset
/// `l * WAVE_META_STRIDE_BYTES` in shared `meta_sec`) or `0` for generic single-layer prefill
/// recipes (`L_meta` at offset `0`).
#[allow(clippy::too_many_arguments)]
pub fn append_wave_moe_bf16(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    h2: TensorId,
    rid: TensorId,
    rw: TensorId,
    mo: TensorId,
    sr: TensorId,
    wpfx: &str,
    lpfx: &str,
    t: u64,
    meta_layer_idx: u64,
    dense_mme_before: &[NodeId],
) -> NodeId {
    let geom = wave_geometry(spec.experts_per_tok, t, spec.n_experts)
        .expect("append_wave_moe_bf16 requires eligible WaveGeometry");
    append_wave_moe_bf16_geom(
        gb,
        spec,
        h2,
        rid,
        rw,
        mo,
        sr,
        wpfx,
        lpfx,
        t,
        meta_layer_idx,
        dense_mme_before,
        geom,
    )
}

/// Most slots the grouping program holds (`MAX_SLOTS` of `direct_rows_group_gaudi2.c`).
const GROUP_MAX_SLOTS: u64 = 1024;

/// The checked geometry of a Direct-SCAL wide prompt grouped routed MoE, the same for BF16 and
/// FP8 experts: with slots of 64 rows at most 268 slots at `T = 128`, 284 at 256 and 316 at 512, in
/// whole lists of 64.
///
/// Only [`DirectGrouped::new`] makes one, so a graph builder that holds it has already
/// refused any other width or expert layout with an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DirectGrouped {
    t: u64,
    geom: WaveGeometry,
}

impl DirectGrouped {
    // TODO(rusty-bends-overhaul): with K = 8, NE = 256 and C rows a slot the lists hold
    //   max_{1 <= D <= 256} (D + floor((8T - D)/C)) slots, within the grouping program's own
    //   limit; any other (T, K, NE) is refused before a graph or the card is touched.
    pub(crate) fn new(pass: Pass) -> Result<Self, String> {
        let Pass { rows: t, routes, experts, slots } = pass;
        let wide = t > 64 && t.is_power_of_two() && t <= 4 * GROUP_MAX_SLOTS;
        if !wide || (routes, experts) != (8, 256) || slots.per_list() * pass.lists() > GROUP_MAX_SLOTS {
            return Err(format!(
                "direct grouped MoE requires a power of two above 64 rows whose slots fit \
                 {GROUP_MAX_SLOTS}, K=8, NE=256 \
                 (got T={t}, K={routes}, NE={experts})"
            ));
        }
        let n_waves = pass.lists();
        Ok(Self {
            t,
            geom: WaveGeometry {
                c: slots.rows(),
                req_slots: pass.slots(),
                wave_slots: slots.per_list(),
                n_waves,
                total_slots: slots.per_list() * n_waves,
            },
        })
    }

    /// The prompt rows (`T`) the geometry was checked for.
    pub(crate) fn rows(&self) -> u64 {
        self.t
    }

    pub(crate) fn geometry(&self) -> WaveGeometry {
        self.geom
    }
}

/// Direct-SCAL opt-in wide prompt grouped BF16 routed MoE with a checked [`DirectGrouped`]
/// geometry. Keeps Synapse BF16 Wave MME (`WAVE_BF16_MAX_T = 64`) untouched.
#[allow(clippy::too_many_arguments)]
pub(crate) fn append_wave_moe_bf16_direct_grouped(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    h2: TensorId,
    rid: TensorId,
    rw: TensorId,
    mo: TensorId,
    sr: TensorId,
    wpfx: &str,
    lpfx: &str,
    meta_layer_idx: u64,
    dense_mme_before: &[NodeId],
    grouped: DirectGrouped,
) -> NodeId {
    append_wave_moe_bf16_geom(
        gb,
        spec,
        h2,
        rid,
        rw,
        mo,
        sr,
        wpfx,
        lpfx,
        grouped.rows(),
        meta_layer_idx,
        dense_mme_before,
        grouped.geometry(),
    )
}

#[allow(clippy::too_many_arguments)]
fn append_wave_moe_bf16_geom(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    h2: TensorId,
    rid: TensorId,
    rw: TensorId,
    mo: TensorId,
    sr: TensorId,
    wpfx: &str,
    lpfx: &str,
    t: u64,
    meta_layer_idx: u64,
    dense_mme_before: &[NodeId],
    geom: WaveGeometry,
) -> NodeId {
    let hid = spec.hidden;
    let ne = spec.n_experts;
    let ek = spec.experts_per_tok;
    let ef = spec.moe_intermediate;
    let (c, b, w, s) = (geom.c, geom.wave_slots, geom.n_waves, geom.total_slots);

    for &(k, val) in MME_WAVE_GC_SETTINGS {
        gb.set_gc_setting(k, val);
    }

    let (_, meta_sec) = gb.mme_wave_sections();
    let meta = gb.add_tensor_in_section(
        format!("{lpfx}mme_meta"),
        SynDataType::Int32,
        &[8],
        meta_sec,
        meta_layer_idx * WAVE_META_STRIDE_BYTES,
    );
    // Chain `mme_rtr_in -> L0_mme_rtr -> ... -> L{n-1}_mme_rtr` in-place at offset 0 of `rtr_sec`
    // (marked kept so Synapse neither reuses `rtr` as scratch nor demotes earlier layers' writes).
    let (rtr_in, rtr) = gb.mme_wave_rtr_pair(format!("{lpfx}mme_rtr"), bucket_router_words(spec, t));

    // 2-D sentinel slices bound at launch to `L<l>_EW12` and `L<l>_EW3` (expert 0 in-place,
    // zero extra HBM). Stacked tensors have shape `{H, 2*EF, NE}` and `{EF, H, NE}`, so each
    // expert slice is `[2*EF][H]` (`{H, 2*EF}` FCD-first) and `[H][EF]` (`{EF, H}` FCD-first),
    // multiplied with `transpose_b = true`.
    let w12_s0 = gb.get_or_add_persistent_tensor(
        format!("{wpfx}EW12_s0"),
        SynDataType::Bf16,
        &[hid, 2 * ef],
    );
    let w3_s0 = gb.get_or_add_persistent_tensor(
        format!("{wpfx}EW3_s0"),
        SynDataType::Bf16,
        &[ef, hid],
    );

    let pos = gb.add_intermediate(format!("{lpfx}mw_pos"), SynDataType::Int32, &[ek, t]);
    let scnt = gb.add_intermediate(format!("{lpfx}mw_scnt"), SynDataType::Int32, &[s]);
    gb.add_node(
        "gaudium_moe_wave_plan",
        format!("{lpfx}mw_plan"),
        &[rid, meta, rtr_in],
        &[pos, rtr, scnt],
        &u32_params(&[ne as u32, c as u32]),
    );

    let xg2 = gb.add_intermediate(format!("{lpfx}mw_xg2"), SynDataType::Bf16, &[hid, s * c]);
    gb.add_node(
        "gaudium_moe_mgather",
        format!("{lpfx}mw_gather"),
        &[h2, pos],
        &[xg2],
        &[],
    );

    // Block Wave 0's `W12` GEMMs behind every dense MME op of this layer (including `mo_gemm`
    // and `mhc_inj_gemm`), letting `mw_plan` + `mw_gather` overlap with the shared-expert MLP
    // on TPC while guaranteeing zero dense MME ops interleave with Wave 0..W-1.
    let wave0_deps = (!dense_mme_before.is_empty()).then_some(dense_mme_before);
    let yb2 = if w == 1 {
        let xg3 = gb.add_intermediate(format!("{lpfx}mw_xg3"), SynDataType::Bf16, &[hid, c, b]);
        gb.op_reshape(format!("{lpfx}mw_rxg"), xg2, xg3);
        let (yb3, _) = append_single_wave_bf16(
            gb,
            xg3,
            scnt,
            w12_s0,
            w3_s0,
            &format!("{lpfx}mw_"),
            hid,
            ef,
            c,
            b,
            wave0_deps,
        );
        let yb2 = gb.add_intermediate(format!("{lpfx}mw_yb2"), SynDataType::Bf16, &[hid, s * c]);
        gb.op_reshape(format!("{lpfx}mw_ryb"), yb3, yb2);
        yb2
    } else {
        let xg4 = gb.add_intermediate(format!("{lpfx}mw_xg4"), SynDataType::Bf16, &[hid, c, b, w]);
        gb.op_reshape(format!("{lpfx}mw_rxg4"), xg2, xg4);
        let xg_w4: Vec<TensorId> = (0..w)
            .map(|wi| gb.add_intermediate(format!("{lpfx}mw_w{wi}_x4"), SynDataType::Bf16, &[hid, c, b, 1]))
            .collect();
        gb.op_split(format!("{lpfx}mw_spx4"), xg4, &xg_w4, 3);
        let sc_parts: Vec<TensorId> = (0..w)
            .map(|wi| gb.add_intermediate(format!("{lpfx}mw_w{wi}_sc"), SynDataType::Int32, &[b]))
            .collect();
        gb.op_split(format!("{lpfx}mw_spsc"), scnt, &sc_parts, 0);

        let mut y_w4: Vec<TensorId> = Vec::with_capacity(w as usize);
        let mut prev_w3: Vec<NodeId> = Vec::new();
        for wi in 0..w as usize {
            let wp = format!("{lpfx}mw_w{wi}_");
            let xg3 = gb.add_intermediate(format!("{wp}xg3"), SynDataType::Bf16, &[hid, c, b]);
            gb.op_reshape(format!("{wp}rxg3"), xg_w4[wi], xg3);
            let wait_deps = if wi == 0 {
                wave0_deps
            } else {
                (!prev_w3.is_empty()).then_some(prev_w3.as_slice())
            };
            let (yb3, w3_nodes) = append_single_wave_bf16(
                gb,
                xg3,
                sc_parts[wi],
                w12_s0,
                w3_s0,
                &wp,
                hid,
                ef,
                c,
                b,
                wait_deps,
            );
            prev_w3 = w3_nodes;
            let y4 = gb.add_intermediate(format!("{wp}y4"), SynDataType::Bf16, &[hid, c, b, 1]);
            gb.op_reshape(format!("{wp}ry4"), yb3, y4);
            y_w4.push(y4);
        }
        let yb4 = gb.add_intermediate(format!("{lpfx}mw_yb4"), SynDataType::Bf16, &[hid, c, b, w]);
        gb.op_concat(format!("{lpfx}mw_cy4"), &y_w4, yb4, 3);
        let yb2 = gb.add_intermediate(format!("{lpfx}mw_yb2"), SynDataType::Bf16, &[hid, s * c]);
        gb.op_reshape(format!("{lpfx}mw_ryb"), yb4, yb2);
        yb2
    };

    gb.add_node(
        "gaudium_moe_mcomb",
        format!("{lpfx}mw_comb"),
        &[yb2, pos, rw, mo],
        &[sr],
        &[],
    )
}

/// Emits one wave of `b <= 64` independent `W12` GEMMs -> `gaudium_moe_wave_swiglu` -> `b`
/// independent `W3` GEMMs, returning `(yb3 {H, C, B}, w3_nodes)`.
#[allow(clippy::too_many_arguments)]
fn append_single_wave_bf16(
    gb: &mut GraphBuilder,
    xg3: TensorId,
    scnt: TensorId,
    w12_s0: TensorId,
    w3_s0: TensorId,
    pfx: &str,
    hid: u64,
    ef: u64,
    c: u64,
    b: u64,
    wait_prev_w3: Option<&[NodeId]>,
) -> (TensorId, Vec<NodeId>) {
    let x3: Vec<TensorId> = (0..b)
        .map(|s| gb.add_intermediate(format!("{pfx}x3_{s}"), SynDataType::Bf16, &[hid, c, 1]))
        .collect();
    gb.op_split(format!("{pfx}spx"), xg3, &x3, 2);

    let mut gu3: Vec<TensorId> = Vec::with_capacity(b as usize);
    let mut w12_nodes: Vec<NodeId> = Vec::with_capacity(b as usize);
    for (s, &x3s) in x3.iter().enumerate() {
        let x2s = gb.add_intermediate(format!("{pfx}x2_{s}"), SynDataType::Bf16, &[hid, c]);
        gb.op_reshape(format!("{pfx}rx_{s}"), x3s, x2s);
        let gus = gb.add_intermediate(format!("{pfx}gu_{s}"), SynDataType::Bf16, &[2 * ef, c]);
        let g_node = gb.op_gemm(format!("{pfx}w12_{s}"), x2s, w12_s0, gus, false, true);
        w12_nodes.push(g_node);
        let gu3s = gb.add_intermediate(format!("{pfx}gu3_{s}"), SynDataType::Bf16, &[2 * ef, c, 1]);
        gb.op_reshape(format!("{pfx}rgu_{s}"), gus, gu3s);
        gu3.push(gu3s);
    }
    if let Some(prev) = wait_prev_w3 {
        gb.add_dependencies(prev, &w12_nodes);
    }
    let gu_cat = gb.add_intermediate(format!("{pfx}GU"), SynDataType::Bf16, &[2 * ef, c, b]);
    gb.op_concat(format!("{pfx}cgu"), &gu3, gu_cat, 2);

    let act = gb.add_intermediate(format!("{pfx}ACT"), SynDataType::Bf16, &[ef, c, b]);
    gb.add_node(
        "gaudium_moe_wave_swiglu",
        format!("{pfx}sw"),
        &[gu_cat, scnt],
        &[act],
        &[],
    );

    let a3: Vec<TensorId> = (0..b)
        .map(|s| gb.add_intermediate(format!("{pfx}a3_{s}"), SynDataType::Bf16, &[ef, c, 1]))
        .collect();
    gb.op_split(format!("{pfx}spa"), act, &a3, 2);

    let mut y3: Vec<TensorId> = Vec::with_capacity(b as usize);
    let mut w3_nodes: Vec<NodeId> = Vec::with_capacity(b as usize);
    for (s, &a3s) in a3.iter().enumerate() {
        let a2s = gb.add_intermediate(format!("{pfx}a2_{s}"), SynDataType::Bf16, &[ef, c]);
        gb.op_reshape(format!("{pfx}ra_{s}"), a3s, a2s);
        let y2s = gb.add_intermediate(format!("{pfx}y2_{s}"), SynDataType::Bf16, &[hid, c]);
        let w3_n = gb.op_gemm(format!("{pfx}w3_{s}"), a2s, w3_s0, y2s, false, true);
        w3_nodes.push(w3_n);
        let y3s = gb.add_intermediate(format!("{pfx}y3_{s}"), SynDataType::Bf16, &[hid, c, 1]);
        gb.op_reshape(format!("{pfx}ry_{s}"), y2s, y3s);
        y3.push(y3s);
    }
    let yb3 = gb.add_intermediate(format!("{pfx}Yb3"), SynDataType::Bf16, &[hid, c, b]);
    gb.op_concat(format!("{pfx}cy"), &y3, yb3, 2);
    (yb3, w3_nodes)
}

/// Appends the FP8 Wave MME routed-MoE subgraph (`gaudium_moe_wave_plan_fp8` ->
/// `gaudium_moe_wave_gather_fp8` -> `W` waves of `[B × FP8 W12 gemm -> gaudium_moe_wave_swiglu_fp8
/// -> B × FP8 W3 gemm]` -> `gaudium_moe_wave_comb_fp8`) writing `sr = mo + sum_k w_k expert_k(h2)`.
///
/// Each `W12`/`W3` op emits a 2-input unit-scale `gemm(fp8_143, fp8_143 -> bf16)` that compiles
/// to a single pure MME activation with zero post-GEMM TPC scale nodes; per-row activation scales
/// (`x_scale`, `a_scale`) and per-channel weight scales (`EW12_scale`, `EW3_scale`) are fused into
/// `gaudium_moe_wave_swiglu_fp8` and `gaudium_moe_wave_comb_fp8`.
///
/// `geom` is [`wave_geometry`] of the step, or that of a [`DirectGrouped`] prompt step.
#[allow(clippy::too_many_arguments)]
pub fn append_wave_moe_fp8(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    h2: TensorId,
    rid: TensorId,
    rw: TensorId,
    mo: TensorId,
    sr: TensorId,
    wpfx: &str,
    lpfx: &str,
    t: u64,
    geom: WaveGeometry,
    meta_layer_idx: u64,
    dense_mme_before: &[NodeId],
) -> NodeId {
    append_wave_moe_fp8_with_mo(
        gb,
        spec,
        h2,
        rid,
        rw,
        sr,
        wpfx,
        lpfx,
        t,
        geom,
        meta_layer_idx,
        dense_mme_before,
        |_, _| mo,
    )
}

/// Like [`append_wave_moe_fp8`], but emits shared-expert `W_down` via `emit_mo(gb, &last_w3)`
/// AFTER the last wave's `W3` GEMMs (with a `last_w3 -> W_down` control edge to keep Wave 0..W-1
/// strictly contiguous for `recipe_map.rs`). Used when dense weights are FP8 (`gb.fp8_weights()`),
/// where silicon A/B measurements showed deferring `fp8_gemm_bf16` `W_down` unlocks Wave 0 `W12`
/// overlap (`-0.21` to `-0.36 ms/step` across `K=0..7`), whereas BF16 `W_down` in `hybrid-moe-fp8`
/// already overlaps `mw_plan` + `mw_gather` and stays on [`append_wave_moe_fp8`].
#[allow(clippy::too_many_arguments)]
pub fn append_wave_moe_fp8_deferred(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    h2: TensorId,
    rid: TensorId,
    rw: TensorId,
    sr: TensorId,
    wpfx: &str,
    lpfx: &str,
    t: u64,
    geom: WaveGeometry,
    meta_layer_idx: u64,
    dense_mme_before: &[NodeId],
    emit_mo: impl FnOnce(&mut GraphBuilder, &[NodeId]) -> TensorId,
) -> NodeId {
    append_wave_moe_fp8_with_mo(
        gb,
        spec,
        h2,
        rid,
        rw,
        sr,
        wpfx,
        lpfx,
        t,
        geom,
        meta_layer_idx,
        dense_mme_before,
        emit_mo,
    )
}

#[allow(clippy::too_many_arguments)]
fn append_wave_moe_fp8_with_mo(
    gb: &mut GraphBuilder,
    spec: &ModelSpec,
    h2: TensorId,
    rid: TensorId,
    rw: TensorId,
    sr: TensorId,
    wpfx: &str,
    lpfx: &str,
    t: u64,
    geom: WaveGeometry,
    meta_layer_idx: u64,
    dense_mme_before: &[NodeId],
    emit_mo: impl FnOnce(&mut GraphBuilder, &[NodeId]) -> TensorId,
) -> NodeId {
    let hid = spec.hidden;
    let ne = spec.n_experts;
    let ek = spec.experts_per_tok;
    let ef = spec.moe_intermediate;
    let (c, b, w, s) = (geom.c, geom.wave_slots, geom.n_waves, geom.total_slots);

    for &(k, val) in MME_WAVE_GC_SETTINGS {
        gb.set_gc_setting(k, val);
    }

    let (_, meta_sec) = gb.mme_wave_sections();
    let meta = gb.add_tensor_in_section(
        format!("{lpfx}mme_meta"),
        SynDataType::Int32,
        &[8],
        meta_sec,
        meta_layer_idx * WAVE_META_STRIDE_BYTES,
    );
    let (rtr_in, rtr) = gb.mme_wave_rtr_pair(format!("{lpfx}mme_rtr"), bucket_router_words(spec, t));

    // 2-D FP8 sentinel slices bound at launch to `L<l>_EW12` and `L<l>_EW3` (expert 0 in-place,
    // zero extra HBM) plus the full stacked per-channel F32 weight scale tables.
    let w12_s0 = gb.get_or_add_persistent_tensor(
        format!("{wpfx}EW12_s0"),
        SynDataType::Fp8_143,
        &[hid, 2 * ef],
    );
    let w3_s0 = gb.get_or_add_persistent_tensor(
        format!("{wpfx}EW3_s0"),
        SynDataType::Fp8_143,
        &[ef, hid],
    );
    let s12 = gb.get_or_add_persistent_tensor(
        format!("{wpfx}EW12_scale"),
        SynDataType::Float,
        &[2 * ef, ne],
    );
    let s3 = gb.get_or_add_persistent_tensor(
        format!("{wpfx}EW3_scale"),
        SynDataType::Float,
        &[hid, ne],
    );

    let pos = gb.add_intermediate(format!("{lpfx}mw_pos"), SynDataType::Int32, &[ek, t]);
    let scnt = gb.add_intermediate(format!("{lpfx}mw_scnt"), SynDataType::Int32, &[s]);
    let sexp = gb.add_intermediate(format!("{lpfx}mw_sexp"), SynDataType::Int32, &[s]);
    gb.add_node(
        "gaudium_moe_wave_plan_fp8",
        format!("{lpfx}mw_plan"),
        &[rid, meta, rtr_in],
        &[pos, rtr, scnt, sexp],
        &u32_params(&[ne as u32, c as u32]),
    );

    let xg8 = gb.add_intermediate(format!("{lpfx}mw_xg8"), SynDataType::Fp8_143, &[hid, s * c]);
    let xs2 = gb.add_intermediate(format!("{lpfx}mw_xs2"), SynDataType::Float, &[1, s * c]);
    gb.add_node(
        "gaudium_moe_wave_gather_fp8",
        format!("{lpfx}mw_gather"),
        &[h2, pos],
        &[xg8, xs2],
        &[],
    );

    let wave0_deps = (!dense_mme_before.is_empty()).then_some(dense_mme_before);
    let (yb2, as2, last_w3) = if w == 1 {
        let xg3 = gb.add_intermediate(format!("{lpfx}mw_xg3"), SynDataType::Fp8_143, &[hid, c, b]);
        gb.op_reshape(format!("{lpfx}mw_rxg"), xg8, xg3);
        let xs3 = gb.add_intermediate(format!("{lpfx}mw_xs3"), SynDataType::Float, &[1, c, b]);
        gb.op_reshape(format!("{lpfx}mw_rxs"), xs2, xs3);
        let (yb3, as3, w3_nodes) = append_single_wave_fp8(
            gb,
            xg3,
            xs3,
            scnt,
            sexp,
            w12_s0,
            s12,
            w3_s0,
            &format!("{lpfx}mw_"),
            hid,
            ef,
            c,
            b,
            wave0_deps,
        );
        let yb2 = gb.add_intermediate(format!("{lpfx}mw_yb2"), SynDataType::Bf16, &[hid, s * c]);
        gb.op_reshape(format!("{lpfx}mw_ryb"), yb3, yb2);
        let as2 = gb.add_intermediate(format!("{lpfx}mw_as2"), SynDataType::Float, &[1, s * c]);
        gb.op_reshape(format!("{lpfx}mw_ras"), as3, as2);
        (yb2, as2, w3_nodes)
    } else {
        let xg4 =
            gb.add_intermediate(format!("{lpfx}mw_xg4"), SynDataType::Fp8_143, &[hid, c, b, w]);
        gb.op_reshape(format!("{lpfx}mw_rxg4"), xg8, xg4);
        let xg_w4: Vec<TensorId> = (0..w)
            .map(|wi| {
                gb.add_intermediate(
                    format!("{lpfx}mw_w{wi}_x4"),
                    SynDataType::Fp8_143,
                    &[hid, c, b, 1],
                )
            })
            .collect();
        gb.op_split(format!("{lpfx}mw_spx4"), xg4, &xg_w4, 3);

        let xs4 =
            gb.add_intermediate(format!("{lpfx}mw_xs4"), SynDataType::Float, &[1, c, b, w]);
        gb.op_reshape(format!("{lpfx}mw_rxs4"), xs2, xs4);
        let xs_w4: Vec<TensorId> = (0..w)
            .map(|wi| {
                gb.add_intermediate(
                    format!("{lpfx}mw_w{wi}_xs4"),
                    SynDataType::Float,
                    &[1, c, b, 1],
                )
            })
            .collect();
        gb.op_split(format!("{lpfx}mw_spxs4"), xs4, &xs_w4, 3);

        let sc_parts: Vec<TensorId> = (0..w)
            .map(|wi| gb.add_intermediate(format!("{lpfx}mw_w{wi}_sc"), SynDataType::Int32, &[b]))
            .collect();
        gb.op_split(format!("{lpfx}mw_spsc"), scnt, &sc_parts, 0);

        let se_parts: Vec<TensorId> = (0..w)
            .map(|wi| gb.add_intermediate(format!("{lpfx}mw_w{wi}_se"), SynDataType::Int32, &[b]))
            .collect();
        gb.op_split(format!("{lpfx}mw_spse"), sexp, &se_parts, 0);

        let mut y_w4: Vec<TensorId> = Vec::with_capacity(w as usize);
        let mut as_w4: Vec<TensorId> = Vec::with_capacity(w as usize);
        let mut prev_w3: Vec<NodeId> = Vec::new();
        for wi in 0..w as usize {
            let wp = format!("{lpfx}mw_w{wi}_");
            let xg3 = gb.add_intermediate(format!("{wp}xg3"), SynDataType::Fp8_143, &[hid, c, b]);
            gb.op_reshape(format!("{wp}rxg3"), xg_w4[wi], xg3);
            let xs3 = gb.add_intermediate(format!("{wp}xs3"), SynDataType::Float, &[1, c, b]);
            gb.op_reshape(format!("{wp}rxs3"), xs_w4[wi], xs3);
            let wait_deps = if wi == 0 {
                wave0_deps
            } else {
                (!prev_w3.is_empty()).then_some(prev_w3.as_slice())
            };
            let (yb3, as3, w3_nodes) = append_single_wave_fp8(
                gb,
                xg3,
                xs3,
                sc_parts[wi],
                se_parts[wi],
                w12_s0,
                s12,
                w3_s0,
                &wp,
                hid,
                ef,
                c,
                b,
                wait_deps,
            );
            prev_w3 = w3_nodes;
            let y4 = gb.add_intermediate(format!("{wp}y4"), SynDataType::Bf16, &[hid, c, b, 1]);
            gb.op_reshape(format!("{wp}ry4"), yb3, y4);
            y_w4.push(y4);
            let a4 = gb.add_intermediate(format!("{wp}as4"), SynDataType::Float, &[1, c, b, 1]);
            gb.op_reshape(format!("{wp}ras4"), as3, a4);
            as_w4.push(a4);
        }
        let yb4 = gb.add_intermediate(format!("{lpfx}mw_yb4"), SynDataType::Bf16, &[hid, c, b, w]);
        gb.op_concat(format!("{lpfx}mw_cy4"), &y_w4, yb4, 3);
        let yb2 = gb.add_intermediate(format!("{lpfx}mw_yb2"), SynDataType::Bf16, &[hid, s * c]);
        gb.op_reshape(format!("{lpfx}mw_ryb"), yb4, yb2);

        let as_all4 =
            gb.add_intermediate(format!("{lpfx}mw_as4"), SynDataType::Float, &[1, c, b, w]);
        gb.op_concat(format!("{lpfx}mw_cas4"), &as_w4, as_all4, 3);
        let as2 = gb.add_intermediate(format!("{lpfx}mw_as2"), SynDataType::Float, &[1, s * c]);
        gb.op_reshape(format!("{lpfx}mw_ras"), as_all4, as2);
        (yb2, as2, prev_w3)
    };

    let mo = emit_mo(gb, &last_w3);

    gb.add_node(
        "gaudium_moe_wave_comb_fp8",
        format!("{lpfx}mw_comb"),
        &[yb2, s3, as2, pos, rid, rw, mo],
        &[sr],
        &[],
    )
}

/// Emits one FP8 wave of `b <= 64` independent pure-MME FP8 `W12` GEMMs ->
/// `gaudium_moe_wave_swiglu_fp8` -> `b` independent pure-MME FP8 `W3` GEMMs, returning
/// `(yb3 {H, C, B}, as3 {1, C, B}, w3_nodes)`.
#[allow(clippy::too_many_arguments)]
fn append_single_wave_fp8(
    gb: &mut GraphBuilder,
    xg3: TensorId,
    xs3: TensorId,
    scnt: TensorId,
    sexp: TensorId,
    w12_s0: TensorId,
    s12: TensorId,
    w3_s0: TensorId,
    pfx: &str,
    hid: u64,
    ef: u64,
    c: u64,
    b: u64,
    wait_prev_w3: Option<&[NodeId]>,
) -> (TensorId, TensorId, Vec<NodeId>) {
    let x3: Vec<TensorId> = (0..b)
        .map(|s| gb.add_intermediate(format!("{pfx}x3_{s}"), SynDataType::Fp8_143, &[hid, c, 1]))
        .collect();
    gb.op_split(format!("{pfx}spx"), xg3, &x3, 2);

    let mut gu3: Vec<TensorId> = Vec::with_capacity(b as usize);
    let mut w12_nodes: Vec<NodeId> = Vec::with_capacity(b as usize);
    for (s, &x3s) in x3.iter().enumerate() {
        let x2s = gb.add_intermediate(format!("{pfx}x2_{s}"), SynDataType::Fp8_143, &[hid, c]);
        gb.op_reshape(format!("{pfx}rx_{s}"), x3s, x2s);
        let gus = gb.add_intermediate(format!("{pfx}gu_{s}"), SynDataType::Bf16, &[2 * ef, c]);
        let g_node = gb.op_gemm(format!("{pfx}w12_{s}"), x2s, w12_s0, gus, false, true);
        w12_nodes.push(g_node);
        let gu3s = gb.add_intermediate(format!("{pfx}gu3_{s}"), SynDataType::Bf16, &[2 * ef, c, 1]);
        gb.op_reshape(format!("{pfx}rgu_{s}"), gus, gu3s);
        gu3.push(gu3s);
    }
    if let Some(prev) = wait_prev_w3 {
        gb.add_dependencies(prev, &w12_nodes);
    }
    let gu_cat = gb.add_intermediate(format!("{pfx}GU"), SynDataType::Bf16, &[2 * ef, c, b]);
    gb.op_concat(format!("{pfx}cgu"), &gu3, gu_cat, 2);

    let act8 = gb.add_intermediate(format!("{pfx}ACT8"), SynDataType::Fp8_143, &[ef, c, b]);
    let as3 = gb.add_intermediate(format!("{pfx}AS3"), SynDataType::Float, &[1, c, b]);
    gb.add_node(
        "gaudium_moe_wave_swiglu_fp8",
        format!("{pfx}sw"),
        &[gu_cat, s12, xs3, scnt, sexp],
        &[act8, as3],
        &[],
    );

    let a3: Vec<TensorId> = (0..b)
        .map(|s| gb.add_intermediate(format!("{pfx}a3_{s}"), SynDataType::Fp8_143, &[ef, c, 1]))
        .collect();
    gb.op_split(format!("{pfx}spa"), act8, &a3, 2);

    let mut y3: Vec<TensorId> = Vec::with_capacity(b as usize);
    let mut w3_nodes: Vec<NodeId> = Vec::with_capacity(b as usize);
    for (s, &a3s) in a3.iter().enumerate() {
        let a2s = gb.add_intermediate(format!("{pfx}a2_{s}"), SynDataType::Fp8_143, &[ef, c]);
        gb.op_reshape(format!("{pfx}ra_{s}"), a3s, a2s);
        let y2s = gb.add_intermediate(format!("{pfx}y2_{s}"), SynDataType::Bf16, &[hid, c]);
        let w3_n = gb.op_gemm(format!("{pfx}w3_{s}"), a2s, w3_s0, y2s, false, true);
        w3_nodes.push(w3_n);
        let y3s = gb.add_intermediate(format!("{pfx}y3_{s}"), SynDataType::Bf16, &[hid, c, 1]);
        gb.op_reshape(format!("{pfx}ry_{s}"), y2s, y3s);
        y3.push(y3s);
    }
    let yb3 = gb.add_intermediate(format!("{pfx}Yb3"), SynDataType::Bf16, &[hid, c, b]);
    gb.op_concat(format!("{pfx}cy"), &y3, yb3, 2);
    (yb3, as3, w3_nodes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mme::cores::IndirectConfig;
    use crate::engine::direct_experts::SlotShape;

    #[test]
    fn expert_span_checks_the_last_weight_and_its_alignment() {
        let base = 0x1001_6000_0000_0000;
        for fp8 in [false, true] {
            let bytes = v::mw_expert_bytes(2048, 1024, fp8) * 256;
            assert_eq!(expert_bank(base, bytes, 2048, 1024, 256, fp8), Ok(base));
            assert!(expert_bank(base, bytes - 1, 2048, 1024, 256, fp8).is_err());
            assert!(expert_bank(0x1001_60ff_ffff_ff00, bytes, 2048, 1024, 256, fp8).is_err());
            assert!(expert_bank(base, bytes, u64::MAX, 1024, 256, fp8).is_err());
        }
        assert!(expert_bank(base + 1, 2, 1, 1, 1, false).is_err());
        assert!(expert_bank(0, 2, 1, 1, 1, false).is_err());
        assert!(expert_bank(base, 2, 1, 1, 0, false).is_err());
        let mut spec = qwen4_35b_spec();
        assert!(v2_model(&spec));
        assert!(bucket_target_allowed(&spec, false));
        spec.family = ModelFamily::Qwen3Moe;
        assert!(!v2_model(&spec));
        assert!(!bucket_target_allowed(&spec, true)); // would alias the window geometry
        spec.n_layers -= 1;
        assert!(!bucket_target_allowed(&spec, false));
        assert!(bucket_target_allowed(&spec, true));
        spec.family = ModelFamily::Qwen4Moe;
        assert!(!bucket_target_allowed(&spec, true));
    }

    fn qwen4_35b_spec() -> ModelSpec {
        ModelSpec::from_config_json(
            r#"{
                "model_type": "qwen4_moe",
                "text_config": {
                    "model_type": "qwen4_moe_text",
                    "hidden_size": 2048,
                    "intermediate_size": 512,
                    "moe_intermediate_size": 512,
                    "shared_expert_intermediate_size": 512,
                    "num_experts": 256,
                    "num_experts_per_tok": 8,
                    "num_hidden_layers": 40,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 2,
                    "head_dim": 256,
                    "vocab_size": 248320,
                    "rms_norm_eps": 1e-6,
                    "linear_num_key_heads": 16,
                    "linear_num_value_heads": 32,
                    "linear_key_head_dim": 128,
                    "linear_value_head_dim": 128,
                    "linear_conv_kernel_dim": 4,
                    "full_attention_interval": 4,
                    "hc_count": 4,
                    "hc_lowrank": 64,
                    "ple_layer_ids": [1, 5, 9, 13, 17, 21, 25, 29, 33, 37],
                    "ple_embed_dim": 256,
                    "ple_conv_kernel_size": 4,
                    "ngram_size": 3,
                    "heads_per_ngram": 8,
                    "ngram_vocab_size_base": 524288,
                    "make_ngram_vocab_size_divisible_by": 128,
                    "split_ngram_parts": 1,
                    "seed": 42,
                    "indexer_n_heads": 8,
                    "indexer_kv_heads": 1,
                    "indexer_head_dim": 128,
                    "indexer_budget": 1024,
                    "indexer_compress_ratio": 4,
                    "output_gate_type": "sigmoid",
                    "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.25 }
                }
            }"#,
        )
        .expect("qwen4 spec")
    }

    #[test]
    fn direct_grouped_geometry_follows_from_the_rows_and_refuses_what_does_not_fit() {
        for (c, lists) in [(32, [5, 5, 6, 8, 12]), (64, [5, 5, 5, 6, 8])] {
            for (t, lists) in [128, 256, 512, 1024, 2048].into_iter().zip(lists) {
                let g = DirectGrouped::new(Pass { rows: t, routes: 8, experts: 256, slots: SlotShape::new(c, 64).unwrap() }).unwrap();
                assert_eq!(g.rows(), t);
                let w = g.geometry();
                assert_eq!((w.c, w.wave_slots, w.n_waves, w.total_slots), (c, 64, lists, 64 * lists));
                // every expert's rows fit: D + floor((8T - D)/C) <= req_slots <= total_slots
                assert!((1..=256u64).all(|d| d + (8 * t - d) / c <= w.req_slots));
                assert!(w.req_slots <= w.total_slots);
            }
        }
        for (t, k, ne) in [(64, 8, 256), (192, 8, 256), (8192, 8, 256), (128, 4, 256), (256, 8, 128), (128, 10, 512)] {
            let err = DirectGrouped::new(Pass { rows: t, routes: k, experts: ne, slots: SlotShape::TALL }).unwrap_err();
            assert!(err.contains(&format!("T={t}, K={k}, NE={ne}")), "{err}");
        }
    }

    #[test]
    fn wave_geometry_covers_all_qwen4_decode_and_prefill_widths() {
        for &(t, want_c, want_b, want_w, want_s) in &[
            (1u64, 1, 8, 1, 8),
            (2, 2, 16, 1, 16),
            (4, 4, 32, 1, 32),
            (8, 8, 64, 1, 64),
            (16, 16, 64, 2, 128),
            (32, 32, 64, 4, 256),
            (64, 64, 64, 5, 320),
            (256, 64, 64, 5, 320),
            (512, 64, 64, 5, 320),
            (1024, 64, 64, 6, 384),
            (2048, 64, 64, 8, 512),
        ] {
            let g = wave_geometry(8, t, 256).expect("valid qwen4 width");
            assert_eq!(
                (g.c, g.wave_slots, g.n_waves, g.total_slots),
                (want_c, want_b, want_w, want_s),
                "T={t}"
            );
            assert!(g.total_slots >= g.req_slots);
            assert!(g.total_slots <= WAVE_MAX_TOTAL_SLOTS);
        }
    }

    #[test]
    fn ctrl_window_plan_qwen4_multi_slot_layout_and_window_bounds() {
        let p = ctrl_window_plan(40, 256).expect("qwen4 ctrl plan");
        assert_eq!(p.table_entries, 20_481);
        assert_eq!(p.meta_slice_bytes, 8192);
        assert_eq!(p.meta_slice_bytes % WAVE_META_SLICE_ALIGN, 0);
        assert!(p.meta_slice_bytes >= 40 * WAVE_META_STRIDE_BYTES);
        assert_eq!(p.meta_slots, WAVE_MAX_META_SLOTS as u64);
        assert_eq!(p.meta_bytes, p.meta_slots * p.meta_slice_bytes);
        assert_eq!(p.rtr_off, p.table_bytes);
        assert_eq!(p.meta_off, p.table_bytes + p.rtr_bytes);
        assert_eq!(p.span, p.table_bytes + p.rtr_bytes + p.meta_bytes);
        assert_eq!(p.alloc_bytes, 2 * p.span);
        assert!(p.span < 4 * 1024 * 1024, "span={} bytes", p.span);
        assert!(p.alloc_bytes <= 8 * 1024 * 1024, "alloc={}", p.alloc_bytes);
        assert!(p.alloc_bytes <= fw::HBM_WIN_SIZE);

        // Verify 256 MiB window placement & disjoint 4 KiB-aligned meta slots across both
        // already-aligned bases and bases straddling a 256 MiB boundary.
        let base_prefix = u64::from(fw::HBM_HI_PREFIX) << 32;
        for raw in [
            base_prefix + 0x0010_0000,
            base_prefix + fw::HBM_WIN_SIZE - 0x0008_0000, // crosses 256 MiB boundary -> shifts to second half
        ] {
            let placed = v::nc_window_place(raw, p.span, fw::HBM_WIN_SIZE);
            assert!(v::nc_in_window(placed, p.span, fw::HBM_WIN_SIZE));
            let table_addr = placed;
            let rtr_addr = placed + p.rtr_off;
            let meta_addr = placed + p.meta_off;
            let rtr_off_in_win = (rtr_addr % fw::HBM_WIN_SIZE) as u32;

            // Validate full 65536-entry IndirectConfig used across all monolithic recipes.
            let cfg = IndirectConfig {
                mode: fw::MODE_ROUTED,
                flags: fw::FLAG_WAIT_VIRT_TPC_SOB | fw::FLAG_RESET_ON_DISPATCH_ECB,
                table_hbm_addr: table_addr,
                table_entries: p.table_entries,
                router_hbm_off: rtr_off_in_win,
                router_entries: WAVE_RTR_CAP_U16 as u32,
                wd_seq_start: 0,
                wd_seq_end: 0,
                sync_sob_lbu_addr: 0,
            };
            cfg.validate().expect("monolithic IndirectConfig must validate");

            // Every slot 0..WAVE_MAX_META_SLOTS is 4 KiB-aligned, strictly inside `[placed, placed+span)`,
            // disjoint from table/rtr, and pairwise disjoint from every other slot.
            let mut prev_end = rtr_addr + p.rtr_bytes;
            for slot in 0..WAVE_MAX_META_SLOTS {
                let sb = meta_slot_base(meta_addr, &p, slot).expect("valid slot");
                assert_eq!(sb % WAVE_META_SLICE_ALIGN, 0);
                assert!(sb >= prev_end, "slot {slot} overlaps previous region");
                let send = sb + p.meta_slice_bytes;
                assert!(send <= placed + p.span, "slot {slot} exceeds ctrl span");
                assert!(v::mme_no_overlap(
                    rtr_addr - placed,
                    p.rtr_bytes,
                    sb - placed,
                    p.meta_slice_bytes,
                ));
                prev_end = send;
            }
            assert_eq!(prev_end, placed + p.span);
            assert!(meta_slot_base(meta_addr, &p, WAVE_MAX_META_SLOTS).is_err());
        }

        // Verify 65537 (e.g. 128 x 256), oversized u64::MAX, and 0 layers are rejected without overflow.
        assert!(ctrl_window_plan(128, 256).is_err());
        assert!(ctrl_window_plan(u64::MAX, 256).is_err());
        assert!(ctrl_window_plan(0, 256).is_err());
    }

    #[test]
    fn rtr_dirty_bytes_handles_even_odd_zero_and_cap() {
        let p = ctrl_window_plan(40, 256).expect("qwen4 ctrl plan");
        assert_eq!(rtr_dirty_bytes(0, &p).unwrap(), 0);
        assert_eq!(rtr_dirty_bytes(1, &p).unwrap(), 4);
        assert_eq!(rtr_dirty_bytes(2, &p).unwrap(), 4);
        assert_eq!(rtr_dirty_bytes(3, &p).unwrap(), 8);
        assert_eq!(rtr_dirty_bytes(801, &p).unwrap(), 1604);
        assert_eq!(rtr_dirty_bytes(65_535, &p).unwrap(), p.rtr_bytes);
        assert_eq!(rtr_dirty_bytes(65_536, &p).unwrap(), p.rtr_bytes);
        assert!(rtr_dirty_bytes(65_537, &p).is_err());
    }

    #[test]
    fn arm_state_machine_fail_closed_on_error() {
        let s0 = v::MwArmState::MwDisarmed;
        assert!(!v::mw_disarm_needs_hw(s0));
        assert!(!v::mw_fast_path_ok(s0, true));
        // Entering arm immediately invalidates cache and requires hardware disarm.
        let s_mut = v::mw_arm_begin(s0);
        assert!(!v::mw_fast_path_ok(s_mut, true));
        assert!(v::mw_disarm_needs_hw(s_mut));
        // Failed arm stays uncertain (no fast-path, disarm must run hardware passthrough).
        let s_fail = v::mw_arm_finish(s_mut, false);
        assert!(!v::mw_fast_path_ok(s_fail, true));
        assert!(v::mw_disarm_needs_hw(s_fail));
        // Confirmed arm admits matching key only and requires disarm.
        let s_ok = v::mw_arm_finish(v::mw_arm_begin(s_fail), true);
        assert!(v::mw_fast_path_ok(s_ok, true));
        assert!(!v::mw_fast_path_ok(s_ok, false));
        assert!(v::mw_disarm_needs_hw(s_ok));
        // Failed disarm stays uncertain; confirmed disarm returns to clean Disarmed.
        let s_dfail = v::mw_disarm_finish(s_ok, false);
        assert!(v::mw_disarm_needs_hw(s_dfail));
        assert!(!v::mw_fast_path_ok(s_dfail, true));
        let s_dok = v::mw_disarm_finish(s_dfail, true);
        assert!(!v::mw_disarm_needs_hw(s_dok));
        assert!(!v::mw_fast_path_ok(s_dok, true));
    }

    /// Exhaustive `ModelFamily` coverage test (`AGENTS.md` §3b): adding a new `ModelFamily`
    /// variant fails compilation until its Wave MME eligibility is explicitly decided.
    #[test]
    fn exhaustive_model_family_wave_mme_coverage() {
        let all = [
            ModelFamily::Qwen3,
            ModelFamily::Qwen35Dense,
            ModelFamily::Qwen3Moe,
            ModelFamily::Qwen35Moe,
            ModelFamily::Gemma4,
            ModelFamily::Gemma4Assistant,
            ModelFamily::Inkling2,
            ModelFamily::Qwen4Moe,
            ModelFamily::MuseGlimmer,
            ModelFamily::NemoChonk,
        ];
        for fam in all {
            let supported = mme_wave_bf16_supported_family(fam);
            match fam {
                ModelFamily::Qwen4Moe => assert!(supported),
                ModelFamily::Qwen3
                | ModelFamily::Qwen35Dense
                | ModelFamily::Qwen3Moe
                | ModelFamily::Qwen35Moe
                | ModelFamily::Gemma4
                | ModelFamily::Gemma4Assistant
                | ModelFamily::Inkling2
                | ModelFamily::MuseGlimmer
                | ModelFamily::NemoChonk => assert!(!supported),
            }
        }
    }

    #[test]
    fn eligibility_respects_all_preconditions() {
        let mut spec = qwen4_35b_spec();
        spec.moe_routed = true;
        assert!(mme_wave_bf16_model_eligible(&spec, true, false, 1));
        assert!(mme_wave_bf16_model_eligible(&spec, true, false, WAVE_BF16_MAX_T));
        assert!(!mme_wave_bf16_model_eligible(&spec, true, false, WAVE_BF16_MAX_T + 1));
        assert!(mme_wave_bf16_eligible(&spec, true, false, 1));
        assert!(mme_wave_bf16_eligible(&spec, true, false, WAVE_BF16_MAX_T));
        assert!(!mme_wave_bf16_eligible(
            &spec,
            true,
            false,
            WAVE_BF16_MAX_T + 1
        ));
        assert!(!mme_wave_bf16_eligible(&spec, true, false, 2048));
        assert!(!mme_wave_bf16_model_eligible(&spec, false, false, 1));
        assert!(!mme_wave_bf16_model_eligible(&spec, true, true, 1));
        spec.fp8_weights = true;
        assert!(!mme_wave_bf16_model_eligible(&spec, true, false, 1));
        assert!(mme_wave_fp8_model_eligible(&spec, true, false, 1));
        assert!(mme_wave_fp8_model_eligible(&spec, true, false, WAVE_FP8_MAX_T));
        assert!(!mme_wave_fp8_model_eligible(&spec, true, false, WAVE_FP8_MAX_T + 1));
        assert!(mme_wave_eligible(&spec, true, false, 1));
        assert!(mme_wave_eligible(&spec, true, false, WAVE_FP8_MAX_T));
        assert!(!mme_wave_eligible(&spec, true, false, WAVE_FP8_MAX_T + 1));
        assert!(mme_wave_eligible(&spec, true, false, 128));
        assert!(mme_wave_eligible(&spec, true, false, 256));
        assert!(mme_wave_eligible(&spec, true, false, 512));
        assert!(mme_wave_eligible(&spec, true, false, 1024));
        assert!(mme_wave_eligible(&spec, true, false, 2048));
        assert!(!mme_wave_eligible(&spec, true, false, 4096));
        assert!(!mme_wave_fp8_model_eligible(&spec, false, false, 1));
        assert!(!mme_wave_fp8_model_eligible(&spec, true, true, 1));
        assert_eq!(v::mw_expert_bytes(2048, 1024, true), 2048 * 1024);
        assert_eq!(v::mw_expert_bytes(2048, 1024, false), 2 * 2048 * 1024);
        assert_eq!(v::mw_scale_wave_bytes(64, 8), 64 * 8 * 4);
        assert_eq!(
            v::mw_fp8_expert_scale_bytes(2048, 512, 256, false),
            Some(4 * (1024 + 2048) * 256)
        );
        assert_eq!(
            v::mw_fp8_expert_scale_bytes(2048, 512, 256, true),
            Some(4 * (1024 + 2048 + 1) * 256)
        );
        spec.fp8_weights = false;
        assert!(!mme_wave_fp8_model_eligible(&spec, true, false, 1));
        // Hybrid mode (`fp8_weights = false, fp8_moe_experts = true`): FP8 Wave MME is eligible
        // and BF16 Wave MME is excluded.
        spec.fp8_moe_experts = true;
        assert!(!mme_wave_bf16_model_eligible(&spec, true, false, 1));
        assert!(mme_wave_fp8_model_eligible(&spec, true, false, 1));
        assert!(mme_wave_fp8_model_eligible(&spec, true, false, WAVE_FP8_MAX_T));
        assert!(mme_wave_model_eligible(&spec, true, false, WAVE_FP8_MAX_T));
        assert!(!mme_wave_eligible(&spec, true, false, WAVE_FP8_MAX_T + 1));
        assert_eq!(mme_wave_required_elfs(&spec), MME_WAVE_FP8_ELFS);
        spec.fp8_moe_experts = false;
        assert_eq!(mme_wave_required_elfs(&spec), MME_WAVE_BF16_ELFS);
        spec.moe_routed = false;
        assert!(!mme_wave_bf16_model_eligible(&spec, true, false, 1));
        assert!(!mme_wave_model_eligible(&spec, true, false, 1));
    }

    #[test]
    fn qwen4_wave_mme_fp8_graph_lowers_decode_and_full_prefill_ladder() {
        let mut fp8_spec = qwen4_35b_spec();
        fp8_spec.moe_routed = true;
        fp8_spec.fp8_weights = true;
        fp8_spec.fp8_moe_experts = true;

        let mut hybrid_spec = qwen4_35b_spec();
        hybrid_spec.moe_routed = true;
        hybrid_spec.fp8_weights = false;
        hybrid_spec.fp8_moe_experts = true;

        for (label, spec, want_tag) in [
            ("fp8", &fp8_spec, "_fp8_mmew"),
            ("hybrid-moe-fp8", &hybrid_spec, "_hfp8_mmew"),
        ] {
            for &t in &[8u64, 64, 128, 256, 512, 1024, 2048] {
                let geom = wave_geometry(spec.experts_per_tok, t, spec.n_experts).expect("geom");
                assert!(geom.total_slots <= WAVE_MAX_TOTAL_SLOTS);
                assert!(geom.total_slots * geom.c <= 65536);
                assert!(geom.wave_slots <= WAVE_MAX_SLOTS_PER_WAVE);

                let g_gdn = crate::engine::qwen4::graphs::build_q4_prefill_gdn_layer_graph_mode(
                    spec, t, false, true, &[],
                );
                assert!(g_gdn.mme_wave(), "{label} T={t} GDN prefill should use Wave MME");
                assert!(
                    g_gdn.recipe_name().ends_with(want_tag),
                    "{label} T={t} unexpected gdn name {}",
                    g_gdn.recipe_name()
                );
                assert!(g_gdn.find_persistent_tensor("mme_rtr_in").is_some());
                assert!(g_gdn.find_persistent_tensor("L_mme_rtr").is_some());
                assert!(g_gdn.find_persistent_tensor("L_EW12_s0").is_some());
                assert!(g_gdn.find_persistent_tensor("L_EW12_scale").is_some());
                assert!(g_gdn.find_persistent_tensor("L_EW3_s0").is_some());
                assert!(g_gdn.find_persistent_tensor("L_EW3_scale").is_some());
                assert!(g_gdn.find_persistent_tensor("L_EW_int_sa").is_none());
                let nodes = g_gdn.node_io_views();
                assert_eq!(nodes.iter().filter(|n| n.guid == "moe_hf8").count(), 0);
                assert_eq!(nodes.iter().filter(|n| n.guid == "gaudium_moe_wave_plan_fp8").count(), 1);
                assert_eq!(nodes.iter().filter(|n| n.guid == "gaudium_moe_wave_gather_fp8").count(), 1);
                assert_eq!(
                    nodes.iter().filter(|n| n.guid == "gaudium_moe_wave_swiglu_fp8").count(),
                    geom.n_waves as usize
                );
                assert_eq!(nodes.iter().filter(|n| n.guid == "gaudium_moe_wave_comb_fp8").count(), 1);

                let g_qsa = crate::engine::qwen4::graphs::build_q4_prefill_qsa_layer_graph_mode(
                    spec, t, 4096, 1, 4096, false, true, &[],
                );
                assert!(g_qsa.mme_wave(), "{label} T={t} QSA prefill should use Wave MME");
                assert!(
                    g_qsa.recipe_name().ends_with(want_tag),
                    "{label} T={t} unexpected qsa name {}",
                    g_qsa.recipe_name()
                );
                let qnodes = g_qsa.node_io_views();
                assert_eq!(qnodes.iter().filter(|n| n.guid == "moe_hf8").count(), 0);
            }
        }
        let spec = fp8_spec;

        // Non-Wave-MME recipes (head_t1) must keep identical fingerprints under the full
        // production FP8 Wave MME hash list, while Wave MME recipes (T=8 and T=2048) must
        // include every Wave ELF hash.
        let prod_fp8_hashes: Vec<(String, String)> =
            crate::engine::qwen4::graphs::qwen4_required_elfs_for_mode(
                &spec, None, true, true, false, false,
            )
            .into_iter()
            .map(|k| (k.to_string(), format!("base-{k}")))
            .collect();
        let mut prod_fp8_wave_hashes = prod_fp8_hashes.clone();
        prod_fp8_wave_hashes.push((crate::kernels::MME_GLUE.to_string(), "mme-glue".into()));
        for &k in mme_wave_required_elfs(&spec) {
            prod_fp8_wave_hashes.push((k.to_string(), format!("wave-{k}")));
        }
        let g_head_base = crate::engine::qwen4::graphs::build_q4_head_t1_graph(&spec, &prod_fp8_hashes);
        let g_head_wave =
            crate::engine::qwen4::graphs::build_q4_head_t1_graph(&spec, &prod_fp8_wave_hashes);
        assert_eq!(
            g_head_base.fingerprint("syn-test"),
            g_head_wave.fingerprint("syn-test")
        );
        for &t in &[8u64, 2048] {
            let g_base = crate::engine::qwen4::graphs::build_q4_prefill_gdn_layer_graph_mode(
                &spec, t, false, true, &prod_fp8_hashes,
            );
            let g_wave = crate::engine::qwen4::graphs::build_q4_prefill_gdn_layer_graph_mode(
                &spec, t, false, true, &prod_fp8_wave_hashes,
            );
            assert_ne!(
                g_base.fingerprint("syn-test"),
                g_wave.fingerprint("syn-test"),
                "T={t} FP8 Wave MME fingerprint must depend on Wave ELF hashes"
            );
        }
    }

    /// Host reference twin verifying that the SLM-tiled `mw_plan` / `mw_plan_fp8` chunking
    /// (`t_blk_max = 512 / K`) produces bit-identical `(pos, slot_cnt, slot_exp)` to the
    /// unchunked scalar assignment across edge-case `K`, `T`, `C`, `S`, and that the 256-byte
    /// cache-line-aligned `rtr_out` writer never shares a 64-word cache line between scalar
    /// D-cache (`s_i32_ld_g`/`s_i32_st_g`) and VPU `v_i32_st_tnsr` while matching exact u16 writes.
    #[test]
    fn mw_plan_slm_tiling_and_aligned_rtr_match_reference() {
        fn plan_reference(
            rid: &[i32],
            k: usize,
            t: usize,
            ne: usize,
            c: usize,
            s_total: usize,
        ) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
            let mut cur_slot = vec![-1i32; ne];
            let mut slot_exp = vec![-1i32; s_total];
            let mut slot_cnt = vec![0i32; s_total];
            let mut pos = vec![0i32; k * t];
            let mut used = 0usize;
            for ti in 0..t {
                for ki in 0..k {
                    let mut e = rid[ti * k + ki];
                    if e < 0 || (e as usize) >= ne {
                        e = 0;
                    }
                    let eu = e as usize;
                    let mut s = cur_slot[eu];
                    if s < 0 || slot_cnt[s as usize] >= c as i32 {
                        if used < s_total {
                            s = used as i32;
                            used += 1;
                            cur_slot[eu] = s;
                            slot_exp[s as usize] = e;
                            slot_cnt[s as usize] = 0;
                        } else {
                            s = (s_total - 1) as i32;
                        }
                    }
                    let su = s as usize;
                    let mut r = slot_cnt[su];
                    if r < c as i32 {
                        slot_cnt[su] = r + 1;
                    } else {
                        r = (c - 1) as i32;
                    }
                    pos[ti * k + ki] = s * (c as i32) + r;
                }
            }
            (pos, slot_cnt, slot_exp)
        }

        fn plan_slm_tiled(
            rid: &[i32],
            k: usize,
            t: usize,
            ne: usize,
            c: usize,
            s_total: usize,
        ) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
            let mut cur_slot = vec![-1i32; ne];
            let mut slot_exp = vec![-1i32; s_total];
            let mut slot_cnt = vec![0i32; s_total];
            let mut pos = vec![0i32; k * t];
            let mut rid_loc = [0i32; 512];
            let mut pos_loc = [0i32; 512];

            if t == 1 && c >= 1 && k <= s_total {
                for ki in 0..k {
                    rid_loc[ki] = rid[ki];
                }
                for ki in 0..k {
                    let mut e = rid_loc[ki];
                    if e < 0 || (e as usize) >= ne {
                        e = 0;
                    }
                    slot_exp[ki] = e;
                    slot_cnt[ki] = 1;
                    pos[ki] = (ki * c) as i32;
                }
                return (pos, slot_cnt, slot_exp);
            }

            let mut used = 0usize;
            let t_blk_max = 512 / k;
            assert!(t_blk_max >= 1 && t_blk_max * k <= 512);
            let mut t0 = 0usize;
            while t0 < t {
                let n_rows = (t - t0).min(t_blk_max);
                assert!(n_rows * k <= 512);
                for dt in 0..n_rows {
                    for ki in 0..k {
                        rid_loc[dt * k + ki] = rid[(t0 + dt) * k + ki];
                    }
                }
                for dt in 0..n_rows {
                    for ki in 0..k {
                        let mut e = rid_loc[dt * k + ki];
                        if e < 0 || (e as usize) >= ne {
                            e = 0;
                        }
                        let eu = e as usize;
                        let mut s = cur_slot[eu];
                        if s < 0 || slot_cnt[s as usize] >= c as i32 {
                            if used < s_total {
                                s = used as i32;
                                used += 1;
                                cur_slot[eu] = s;
                                slot_exp[s as usize] = e;
                                slot_cnt[s as usize] = 0;
                            } else {
                                s = (s_total - 1) as i32;
                            }
                        }
                        let su = s as usize;
                        let mut r = slot_cnt[su];
                        if r < c as i32 {
                            slot_cnt[su] = r + 1;
                        } else {
                            r = (c - 1) as i32;
                        }
                        pos_loc[dt * k + ki] = s * (c as i32) + r;
                    }
                }
                for dt in 0..n_rows {
                    for ki in 0..k {
                        pos[(t0 + dt) * k + ki] = pos_loc[dt * k + ki];
                    }
                }
                t0 += t_blk_max;
            }
            (pos, slot_cnt, slot_exp)
        }

        // Cover T=1..2048, K not dividing 512 (3, 10), K*T not multiple of 64/512, C=1/64/128, S<=512.
        for &(k, t, ne) in &[
            (8usize, 1usize, 256usize),
            (8, 7, 256),
            (3, 171, 64),
            (10, 53, 128),
            (8, 64, 256),
            (8, 65, 256),
            (8, 128, 256),
            (8, 256, 256),
            (8, 512, 256),
            (8, 1024, 256),
            (8, 2048, 256),
            (16, 129, 256),
        ] {
            let geom = wave_geometry(k as u64, t as u64, ne as u64).expect("valid geom");
            let (c, s_total) = (geom.c as usize, geom.total_slots as usize);
            let mut rid = vec![0i32; k * t];
            for ti in 0..t {
                for ki in 0..k {
                    rid[ti * k + ki] = if t == 1 {
                        ((ki * 17 + 3) % ne) as i32
                    } else if ki == 0 && ti % 3 != 0 {
                        0
                    } else {
                        ((ti * 31 + ki * 13 + 7) % ne) as i32
                    };
                }
            }
            let r_ref = plan_reference(&rid, k, t, ne, c, s_total);
            let r_slm = plan_slm_tiled(&rid, k, t, ne, c, s_total);
            assert_eq!(r_slm, r_ref, "SLM-tiled mismatch for K={k} T={t} C={c} S={s_total}");
            let total_rows: i32 = r_slm.1.iter().sum();
            assert_eq!(total_rows, (k * t) as i32, "K={k} T={t}");
            for &p in &r_slm.0 {
                assert!(p >= 0 && (p as usize) < s_total * c);
            }
        }

        // Verify 256-byte cache-line-aligned `contig_rtr` writer: exact u16 match AND zero
        // 64-word cache line shared between scalar (`s_i32_ld_g`/`s_i32_st_g`) and VPU `v_i32_st_tnsr`.
        for &(rtr_off, span) in &[
            (0usize, 16usize),
            (1, 16),
            (19, 512),
            (127, 256),
            (128, 256),
            (129, 257),
            (1023, 768),
            (1024, 768),
            (1025, 769),
            (43_000, 768),
        ] {
            let rtr_i32_cap = 32768usize;
            let rtr_u16_cap = rtr_i32_cap * 2;
            let mut rtr = vec![0xA55A_5AA5u32; rtr_i32_cap];
            let mut scalar_cls = std::collections::BTreeSet::new();
            let mut vpu_cls = std::collections::BTreeSet::new();
            let head_wi: isize = if (rtr_off & 1) != 0 { (rtr_off >> 1) as isize } else { -1 };
            let rtr_end = rtr_off + span;
            let tail_wi: isize = if (rtr_end & 1) != 0 { ((rtr_end - 1) >> 1) as isize } else { -1 };
            let head_cl = if head_wi >= 0 { head_wi >> 6 } else { -1 };
            let tail_cl = if tail_wi >= 0 { tail_wi >> 6 } else { -1 };
            let old_head = if head_wi >= 0 {
                scalar_cls.insert(head_cl);
                rtr[head_wi as usize]
            } else {
                0
            };
            let old_tail = if tail_wi >= 0 && tail_wi != head_wi {
                scalar_cls.insert(tail_cl);
                rtr[tail_wi as usize]
            } else {
                old_head
            };

            let mut cur_wi: isize = -1;
            let mut cur_word = 0u32;
            let mut cur_mask = 0i32;
            let mut vec_base_wi: isize = -1;
            let mut vec_n = 0usize;
            let mut tail_buf = [0u32; 64];
            let mut emit_word = |wi: isize, word: u32, mask: i32| {
                let mut outw = word;
                if mask != 3 {
                    let old = if wi == head_wi {
                        old_head
                    } else if wi == tail_wi {
                        old_tail
                    } else {
                        0
                    };
                    outw = if mask == 1 {
                        (old & 0xFFFF_0000) | (word & 0x0000_FFFF)
                    } else {
                        (old & 0x0000_FFFF) | (word & 0xFFFF_0000)
                    };
                }
                let cur_cl = wi >> 6;
                let can_start_vec = vec_n == 0
                    && (wi & 63) == 0
                    && cur_cl != head_cl
                    && cur_cl != tail_cl
                    && (wi as usize) + 64 <= rtr_i32_cap;
                if can_start_vec {
                    vec_base_wi = wi;
                }
                if can_start_vec || (vec_n > 0 && wi == vec_base_wi + (vec_n as isize)) {
                    tail_buf[vec_n] = outw;
                    vec_n += 1;
                    if vec_n == 64 {
                        assert_eq!(vec_base_wi & 63, 0);
                        vpu_cls.insert(vec_base_wi >> 6);
                        for j in 0..64 {
                            rtr[(vec_base_wi as usize) + j] = tail_buf[j];
                        }
                        vec_n = 0;
                    }
                } else {
                    for j in 0..vec_n {
                        let wj = (vec_base_wi as usize) + j;
                        scalar_cls.insert((wj >> 6) as isize);
                        rtr[wj] = tail_buf[j];
                    }
                    vec_n = 0;
                    scalar_cls.insert(cur_cl);
                    rtr[wi as usize] = outw;
                }
            };

            for step in 0..span {
                let idx = rtr_off + step;
                assert!(idx < rtr_u16_cap);
                let wi = (idx >> 1) as isize;
                if wi != cur_wi {
                    if cur_wi >= 0 && cur_mask != 0 {
                        emit_word(cur_wi, cur_word, cur_mask);
                    }
                    cur_wi = wi;
                    cur_word = 0;
                    cur_mask = 0;
                }
                let v16 = ((step * 37 + 1) & 0xFFFF) as u32;
                if (idx & 1) != 0 {
                    cur_word = (cur_word & 0x0000_FFFF) | (v16 << 16);
                    cur_mask |= 2;
                } else {
                    cur_word = (cur_word & 0xFFFF_0000) | v16;
                    cur_mask |= 1;
                }
            }
            if cur_wi >= 0 && cur_mask != 0 {
                emit_word(cur_wi, cur_word, cur_mask);
            }
            for j in 0..vec_n {
                let wj = (vec_base_wi as usize) + j;
                scalar_cls.insert((wj >> 6) as isize);
                rtr[wj] = tail_buf[j];
            }

            assert!(
                scalar_cls.is_disjoint(&vpu_cls),
                "off={rtr_off} span={span}: scalar and VPU touched same 256B cache line!"
            );
            for idx in (rtr_off.saturating_sub(8))..(rtr_end + 8).min(rtr_u16_cap) {
                let w = rtr[idx >> 1];
                let got = if (idx & 1) == 0 { (w & 0xFFFF) as u16 } else { (w >> 16) as u16 };
                let want = if idx >= rtr_off && idx < rtr_end {
                    (((idx - rtr_off) * 37 + 1) & 0xFFFF) as u16
                } else if (idx & 1) == 0 {
                    0x5AA5
                } else {
                    0xA55A
                };
                assert_eq!(got, want, "off={rtr_off} span={span} idx={idx}");
            }
        }
    }

    #[test]
    fn qwen4_wave_mme_graph_lowers_decode_and_small_prefill_only() {
        let mut spec = qwen4_35b_spec();
        spec.moe_routed = true;
        let g_small = crate::engine::qwen4::graphs::build_q4_prefill_gdn_layer_graph_mode(
            &spec,
            8,
            false,
            true,
            &[],
        );
        assert!(g_small.mme_wave(), "T=8 prefill should use Wave MME");
        assert!(g_small.recipe_name().ends_with("_mmew"));
        assert!(g_small.find_persistent_tensor("mme_rtr_in").is_some());
        assert!(g_small.find_persistent_tensor("L_mme_rtr").is_some());
        let g_wide = crate::engine::qwen4::graphs::build_q4_prefill_gdn_layer_graph_mode(
            &spec,
            2048,
            false,
            true,
            &[],
        );
        assert!(
            !g_wide.mme_wave(),
            "T=2048 BF16 prefill should stay on native moe_bf16"
        );
        assert!(!g_wide.recipe_name().ends_with("_mmew"));

        // Non-Wave-MME BF16 recipes (T=2048 moe_bf16) must keep identical fingerprints under the
        // full production BF16 Wave MME hash list (including GAUDIUM_MGATHER_ELF & GAUDIUM_MCOMB_ELF).
        let prod_bf16_hashes: Vec<(String, String)> =
            crate::engine::qwen4::graphs::qwen4_required_elfs_for_mode(
                &spec, None, true, true, false, false,
            )
            .into_iter()
            .map(|k| (k.to_string(), format!("base-{k}")))
            .collect();
        let mut prod_bf16_wave_hashes = prod_bf16_hashes.clone();
        prod_bf16_wave_hashes.push((crate::kernels::MME_GLUE.to_string(), "mme-glue".into()));
        for &k in mme_wave_required_elfs(&spec) {
            prod_bf16_wave_hashes.push((k.to_string(), format!("wave-{k}")));
        }
        let g_wide_base = crate::engine::qwen4::graphs::build_q4_prefill_gdn_layer_graph_mode(
            &spec,
            2048,
            false,
            false,
            &prod_bf16_hashes,
        );
        let g_wide_wave = crate::engine::qwen4::graphs::build_q4_prefill_gdn_layer_graph_mode(
            &spec,
            2048,
            false,
            true,
            &prod_bf16_wave_hashes,
        );
        assert_eq!(
            g_wide_base.fingerprint("syn-test"),
            g_wide_wave.fingerprint("syn-test")
        );
        let g_small_base = crate::engine::qwen4::graphs::build_q4_prefill_gdn_layer_graph_mode(
            &spec,
            8,
            false,
            true,
            &prod_bf16_hashes,
        );
        let g_small_wave = crate::engine::qwen4::graphs::build_q4_prefill_gdn_layer_graph_mode(
            &spec,
            8,
            false,
            true,
            &prod_bf16_wave_hashes,
        );
        assert_ne!(
            g_small_base.fingerprint("syn-test"),
            g_small_wave.fingerprint("syn-test")
        );
    }


}

//! Chunks, slots and scratch memory of the FP8 path for a number of rows.

use super::paired_v2::v2_overlap;
use super::pieces::WIDE_GROUP_CORES;
use super::plan::shared_scale_bytes;
use super::MAX_WIDE_MOE_ROWS;
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::{DensePrecision, LayoutCursor, SpanSlice};
use crate::engine::w4::V2_MAX_RELU2_DIM;
use g2cf_exec::arena::CACHE_LINE;

/// Maximum per-bank transient SRAM budget for V2 FP8-143 (`23 MiB` per bank = `46 MiB` total
/// inside [`EXPERT_SRAM_ARENA_BYTES`]; callers passing a smaller 42 MiB arena automatically cap at
/// `sram_arena.bytes() / 2`).
pub const V2_SRAM_BANK_MAX_BYTES: u64 = 23 << 20;

/// Maximum slots supported by `v2_route_plan_gaudi2.c` (`V2_MAX_SLOTS = 2048`, 14 KiB SLM <= 16 KiB).
pub(super) const V2_MAX_SLOTS: u32 = 2048;
/// Maximum token rows per V2 FP8-143 wide MoE pass when `H = 64` (`GAUDIUM_NEMO_PREFILL_SLOT_H=64`).
/// At `T = 8,192, H = 64`, worst-case `n_slots = 512 + (81,920 - 512)/64 = 1,784 -> 1,784..1,788 <= 2,048`
/// (`V2_MAX_SLOTS`) and every pooled FP8/FP32 buffer (`a1_fp8`, `s_a2`, `s_y`) stays strictly `< i32::MAX` B.
// TODO(proof #1217): prove rows <= V2_MAX_WIDE_MOE_ROWS with slot_rows == 64 keeps
// n_slots <= V2_MAX_SLOTS (2048) and every pooled V2 buffer < i32::MAX bytes on Nano & Flash.
pub const V2_MAX_WIDE_MOE_ROWS: u32 = 8_192;

/// Target pooled rows per V2 chunk sub-program (`4,096` rows -> `8` total DAGs at `T = 1,024`,
/// down from `14`, keeping `s_h <= 235 MiB`).
const V2_CHUNK_TARGET_ROWS: u32 = 4096;

/// Most bytes the first products of a paired chunk write, about what a plain chunk writes with the
/// widest experts. Narrower experts get more slots into a chunk, and a prompt fewer programs.
const V2_PAIRED_HIDDEN_BYTES: u64 = 224 << 20;

/// Most slots of a paired chunk. Keeps the most command pages one program could take
/// (`Dag::command_pages_upper_bound`) below the 4,096 a compilation asks for.
const V2_PAIRED_MAX_SLOTS: u32 = 222;
/// Environment variable selecting opt-in V2 FP8-143 prefill slot height (`32` default, `64`
/// opt-in for 2×64 stacked-row bit-exact MME tiles). Writing/decode steps always stay `<= 32`.
pub const PREFILL_SLOT_H_ENV: &str = "GAUDIUM_NEMO_PREFILL_SLOT_H";
/// Default V2 prefill slot height (`32` tokens/slot -> `64`-row 2-row FP8 MME tile).
pub const DEFAULT_PREFILL_SLOT_H: u32 = 32;
/// Supported slot heights for [`PREFILL_SLOT_H_ENV`].
pub const SUPPORTED_PREFILL_SLOT_H: [u32; 2] = [32, 64];

/// Parses [`PREFILL_SLOT_H_ENV`], failing closed on any value outside `{32, 64}`.
// TODO(proof #1217): returns only 32 or 64 (matching h_shift <= 6 and 7-bit used in V2 kernels).
pub fn parse_prefill_slot_h(raw: Option<&str>) -> Result<u32, String> {
    let Some(s) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(DEFAULT_PREFILL_SLOT_H);
    };
    let parsed = s.parse::<u32>().map_err(|_| {
        format!("{PREFILL_SLOT_H_ENV}={s:?} is invalid; expected 32 or 64")
    })?;
    if SUPPORTED_PREFILL_SLOT_H.contains(&parsed) {
        Ok(parsed)
    } else {
        Err(format!(
            "{PREFILL_SLOT_H_ENV}={parsed} is unsupported; expected 32 or 64"
        ))
    }
}

/// Static wave, slot, chunk, and bank geometry for one V2 Pass 4b FP8-143 living-row MoE pass
/// (`T = 1..=4,096`), driven by compact 4-word `slot_meta` (zero `w1_jobs`/`w2_jobs`/`row_meta`).
///
/// Invariants:
/// - `slot_rows <= 64` (`m_fp8 = 2 * slot_rows <= 128`, emitting 1×64 or 2×64 MME tiles with
///   identical systolic K-reduction order across all `T = 1..=4,096` -> 0 differing bits).
/// - `d_exp_live <= V2_MAX_RELU2_DIM (8192)` so `v2_relu2_split`'s 32 KiB VLM `ACT_BUF` never overflows.
/// - `n_slots` strictly bounds every valid routing distribution of `(num_experts, top_k, rows)`.
/// - `c_slots` is a positive multiple of `w_exp`.
// TODO(proof #1217): slot_rows <= max_slot_rows <= 64 (h_shift <= 6); d_exp_live <= 8192;
// n_slots <= V2_MAX_SLOTS and >= required slots for every valid routing table; 2 * bank_bytes <= arena budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V2WidePlan {
    pub rows: u32,
    pub d_lat: u32,
    pub d_exp_orig: u32,
    pub d_exp_live: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub h_shift: u32,
    pub slot_rows: u32,
    pub w_exp: u32,
    pub n_slots: u32,
    pub n_waves: u32,
    pub c_slots: u32,
    /// True when `rows > 64` and the 24-core 3-pass planner (`V2PlanCount -> NcWaveSum -> V2PlanPlace`) runs.
    pub use_3pass_plan: bool,
    /// The chunks are paired (`GAUDIUM_NEMO_V2_OVERLAP`). Never up to 64 rows, never one chunk.
    pub paired: bool,
    pub bank_in_sram: bool,
    pub slot_bank_bytes: u64,
    pub bank_bytes: u64,
}

impl V2WidePlan {
    pub fn derive(
        d_lat: u32,
        d_exp_orig: u32,
        d_exp_live: u32,
        num_experts: u32,
        top_k: u32,
        rows: u32,
        wants_sram: bool,
    ) -> Result<Self, String> {
        Self::derive_with_budget(
            d_lat,
            d_exp_orig,
            d_exp_live,
            num_experts,
            top_k,
            rows,
            wants_sram,
            V2_SRAM_BANK_MAX_BYTES,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn derive_with_budget(
        d_lat: u32,
        d_exp_orig: u32,
        d_exp_live: u32,
        num_experts: u32,
        top_k: u32,
        rows: u32,
        wants_sram: bool,
        bank_budget: u64,
    ) -> Result<Self, String> {
        let dims = [d_lat, d_exp_orig, d_exp_live];
        Self::derive_as(dims, num_experts, top_k, rows, wants_sram, bank_budget, v2_overlap()?, DEFAULT_PREFILL_SLOT_H)
    }

    /// [`Self::derive_with_budget`] with slots of up to `max_slot_rows` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn derive_with_budget_and_slot_h(
        d_lat: u32,
        d_exp_orig: u32,
        d_exp_live: u32,
        num_experts: u32,
        top_k: u32,
        rows: u32,
        wants_sram: bool,
        bank_budget: u64,
        max_slot_rows: u32,
    ) -> Result<Self, String> {
        let dims = [d_lat, d_exp_orig, d_exp_live];
        Self::derive_as(dims, num_experts, top_k, rows, wants_sram, bank_budget, v2_overlap()?, max_slot_rows)
    }

    /// [`Self::derive_with_budget_and_slot_h`] with `overlap` given instead of read from the setting.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn derive_as(
        [d_lat, d_exp_orig, d_exp_live]: [u32; 3],
        num_experts: u32,
        top_k: u32,
        rows: u32,
        wants_sram: bool,
        bank_budget: u64,
        overlap: bool,
        max_slot_rows: u32,
    ) -> Result<Self, String> {
        if !SUPPORTED_PREFILL_SLOT_H.contains(&max_slot_rows) {
            return Err(format!(
                "V2WidePlan unsupported max_slot_rows {max_slot_rows} (expected 32 or 64)"
            ));
        }
        let max_rows = max_rows(max_slot_rows);
        if rows == 0 || rows > max_rows {
            return Err(format!("V2WidePlan rows {rows} outside 1..={max_rows} with slots of {max_slot_rows}"));
        }
        if d_lat == 0
            || d_lat % 256 != 0
            || d_exp_orig == 0
            || d_exp_orig % 256 != 0
            || d_exp_live == 0
            || d_exp_live % 256 != 0
            || d_exp_live > d_exp_orig
            || d_exp_live as usize > V2_MAX_RELU2_DIM
        {
            return Err(format!(
                "V2WidePlan invalid dims d_lat={d_lat} d_exp_orig={d_exp_orig} d_exp_live={d_exp_live} (max {V2_MAX_RELU2_DIM})"
            ));
        }
        if num_experts == 0 || num_experts > 512 || num_experts % 64 != 0 {
            return Err(format!("V2WidePlan invalid num_experts {num_experts}"));
        }
        if top_k == 0 || top_k > 16 {
            return Err(format!("V2WidePlan invalid top_k {top_k}"));
        }

        let h_shift = match rows {
            1 => 0u32,
            2 => 1,
            3..=4 => 2,
            5..=8 => 3,
            9..=16 => 4,
            17..=32 => 5,
            _ if max_slot_rows >= 64 => 6,
            _ => 5,
        };
        let slot_rows = 1u32 << h_shift;
        let kt = top_k.checked_mul(rows).ok_or("V2WidePlan K*T overflow")?;
        let u_max = num_experts.min(kt);
        let raw_slots = if slot_rows >= rows {
            u_max
        } else {
            u_max + (kt - u_max) / slot_rows
        };

        let slot_bank_bytes = u64::from(d_lat) * u64::from(d_exp_live);
        let max_w_bank = (bank_budget / slot_bank_bytes) as u32;
        if max_w_bank == 0 {
            return Err(format!(
                "V2WidePlan single expert FP8 bank {slot_bank_bytes} B exceeds bank budget {bank_budget} B"
            ));
        }
        // Keep W <= 6 so fan-in 2*W <= 12 << MAX_EDGES (64) and wave cold-start stays tiny.
        let w_exp = if rows == 1 {
            2u32.min(max_w_bank).min(u_max).max(1)
        } else {
            max_w_bank.min(6).min(u_max).max(1)
        };
        let n_slots = raw_slots.next_multiple_of(w_exp);
        if n_slots > V2_MAX_SLOTS {
            return Err(format!(
                "V2WidePlan n_slots {n_slots} exceeds V2_MAX_SLOTS {V2_MAX_SLOTS}"
            ));
        }
        let m_tot = u64::from(n_slots) * u64::from(slot_rows);
        // TODO(proof #1217): fail closed if pooled V2 FP8/FP32 tensors exceed signed 32-bit TPC indexing.
        if 2 * m_tot * u64::from(d_exp_live) > i32::MAX as u64
            || 2 * m_tot * u64::from(d_lat) * 4 > i32::MAX as u64
        {
            return Err(format!(
                "V2WidePlan pooled buffers for T={rows} (m_tot={m_tot}, d_lat={d_lat}, d_exp_live={d_exp_live}) exceed 2 GiB TPC tensor limit"
            ));
        }
        let n_waves = n_slots / w_exp;

        // Chunk size in slots: 1 single PreparedDag for T=1..=8 (M_total <= 4096); bounded
        // `s_h <= 235 MiB` chunks for wide prompts (`T = 16..=1,024`, 8 DAGs total at T=1,024).
        let c_slots = if n_slots.saturating_mul(slot_rows) <= V2_CHUNK_TARGET_ROWS {
            n_slots
        } else {
            let max_c = (V2_CHUNK_TARGET_ROWS / slot_rows).max(w_exp);
            ((max_c / w_exp).max(1) * w_exp).min(n_slots)
        };
        let use_3pass_plan = rows > 64;
        let slots = overlap.then(|| paired_slots(n_slots, w_exp, slot_rows, d_exp_live));
        let slots = slots.filter(|&slots| use_3pass_plan && c_slots < n_slots && slots < n_slots);
        let (paired, c_slots) = (slots.is_some(), slots.unwrap_or(c_slots));
        let bank_bytes = (u64::from(w_exp) * slot_bank_bytes).next_multiple_of(CACHE_LINE);

        Ok(Self {
            rows,
            d_lat,
            d_exp_orig,
            d_exp_live,
            num_experts,
            top_k,
            h_shift,
            slot_rows,
            w_exp,
            n_slots,
            n_waves,
            c_slots,
            use_3pass_plan,
            paired,
            bank_in_sram: wants_sram,
            slot_bank_bytes,
            bank_bytes,
        })
    }

    pub const fn m_total(&self) -> u32 {
        self.n_slots * self.slot_rows
    }

    pub const fn m_chunk(&self) -> u32 {
        self.c_slots * self.slot_rows
    }

    pub const fn n_chunks(&self) -> u32 {
        self.n_slots.div_ceil(self.c_slots)
    }

    pub const fn sram_needed_bytes(&self) -> u64 {
        if self.bank_in_sram { 2 * self.bank_bytes } else { 0 }
    }
}

/// Slots of a paired chunk: as few chunks as the two limits allow, all about as large.
// TODO(proof #1217): a positive multiple of w_exp, at most V2_PAIRED_MAX_SLOTS, and at most
// V2_PAIRED_HIDDEN_BYTES of hidden rows, unless a single wave is more.
fn paired_slots(n_slots: u32, w_exp: u32, slot_rows: u32, d_exp_live: u32) -> u32 {
    let slot_bytes = 2 * u64::from(slot_rows) * u64::from(d_exp_live) * 4;
    let most = (V2_PAIRED_HIDDEN_BYTES / slot_bytes).min(u64::from(V2_PAIRED_MAX_SLOTS)) as u32;
    let most = (most / w_exp).max(1);
    let waves = n_slots / w_exp;
    waves.div_ceil(waves.div_ceil(most)) * w_exp
}

/// Transient HBM scratch layout for one V2 Pass 4b FP8-143 living-row Shortcut Latent MoE block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V2ScratchLayout {
    pub plan: V2WidePlan,
    pub shared_precision: DensePrecision,
    pub latent_precision: DensePrecision,
    pub h_shortcut: SpanSlice,
    pub logits: SpanSlice,
    pub ids: SpanSlice,
    pub rw_in: SpanSlice,
    pub rw_sorted: SpanSlice,
    pub down_fp8: Option<SpanSlice>,
    pub down_sx: Option<SpanSlice>,
    pub down_raw: Option<SpanSlice>,
    pub z_lat: SpanSlice,
    pub hist: Option<SpanSlice>,
    pub before: Option<SpanSlice>,
    pub row_map: SpanSlice,
    pub slot_map: SpanSlice,
    pub slot_meta: SpanSlice,
    pub a1_fp8: SpanSlice,
    pub s_x: SpanSlice,
    pub s_h: SpanSlice,
    pub s_a2: SpanSlice,
    pub s_a: SpanSlice,
    pub s_y: SpanSlice,
    /// Two HBM FP8 weight banks when `plan.bank_in_sram == false` (`None` when using SRAM-B).
    pub hbm_banks_slab: Option<SpanSlice>,
    pub y_lat: SpanSlice,
    pub y_lat_norm: SpanSlice,
    pub up_fp8: Option<SpanSlice>,
    pub up_sx: Option<SpanSlice>,
    pub up_raw: Option<SpanSlice>,
    pub u_routed: SpanSlice,
    pub h_shared: SpanSlice,
    pub sh_sx: Option<SpanSlice>,
    pub sh_h: SpanSlice,
    pub sh_a: SpanSlice,
    pub sh_sa: Option<SpanSlice>,
    pub u_shared: SpanSlice,
    pub total_bytes: u64,
}

impl V2ScratchLayout {
    pub fn plan(
        cfg: &MoeBlockConfig,
        rows: u32,
        wants_sram: bool,
        d_exp_live: u32,
    ) -> Result<Self, String> {
        Self::plan_with_budget(cfg, rows, wants_sram, d_exp_live, V2_SRAM_BANK_MAX_BYTES)
    }

    pub fn plan_with_budget(
        cfg: &MoeBlockConfig,
        rows: u32,
        wants_sram: bool,
        d_exp_live: u32,
        bank_budget: u64,
    ) -> Result<Self, String> {
        Self::plan_with_budget_and_slot_h(cfg, rows, wants_sram, d_exp_live, bank_budget, DEFAULT_PREFILL_SLOT_H)
    }

    /// [`Self::plan_with_budget`] with slots of up to `max_slot_rows` rows.
    pub fn plan_with_budget_and_slot_h(
        cfg: &MoeBlockConfig,
        rows: u32,
        wants_sram: bool,
        d_exp_live: u32,
        bank_budget: u64,
        max_slot_rows: u32,
    ) -> Result<Self, String> {
        Self::plan_as(cfg, rows, wants_sram, d_exp_live, bank_budget, v2_overlap()?, max_slot_rows)
    }

    /// [`Self::plan_with_budget_and_slot_h`] with `overlap` given instead of read from the setting.
    // TODO(proof #1217): every V2 scratch slice is pairwise disjoint, 128-byte aligned,
    // sized identically to the bound V2 kernel and MME tensor views for max_slot_rows in {32, 64},
    // and fits in `total_bytes`.
    pub(super) fn plan_as(
        cfg: &MoeBlockConfig,
        rows: u32,
        wants_sram: bool,
        d_exp_live: u32,
        bank_budget: u64,
        overlap: bool,
        max_slot_rows: u32,
    ) -> Result<Self, String> {
        let dims = [cfg.latent_dim, cfg.expert_hidden_dim, d_exp_live];
        let (experts, top_k) = (cfg.num_experts, cfg.top_k);
        let plan = V2WidePlan::derive_as(dims, experts, top_k, rows, wants_sram, bank_budget, overlap, max_slot_rows)?;
        let d = u64::from(cfg.dim);
        let e = u64::from(cfg.num_experts);
        let kr = u64::from(cfg.top_k);
        let d_lat = u64::from(cfg.latent_dim);
        let d_el = u64::from(plan.d_exp_live);
        let d_sh = u64::from(cfg.shared_hidden_dim);
        let t = u64::from(rows);
        let m_tot = u64::from(plan.m_total());
        let m_ch = u64::from(plan.m_chunk());

        let mut cur = LayoutCursor::new();
        let take = |c: &mut LayoutCursor, bytes: u64| -> Result<SpanSlice, String> {
            let (offset, len) = c.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes: len })
        };

        let h_shortcut = take(&mut cur, t * d * 2)?;
        let logits = take(&mut cur, t * e * 4)?;
        let ids = take(&mut cur, t * kr * 4)?;
        let rw_in = take(&mut cur, t * kr * 4)?;
        let rw_sorted = take(&mut cur, t * kr * 4)?;
        let (down_fp8, down_sx, down_raw) = match cfg.latent_precision {
            DensePrecision::Bf16 => (None, None, None),
            DensePrecision::Fp8 => (
                Some(take(&mut cur, t * d)?),
                Some(take(&mut cur, shared_scale_bytes(rows))?),
                Some(take(&mut cur, t * d_lat * 2)?),
            ),
        };
        let z_lat = take(&mut cur, t * d_lat * 2)?;
        let (hist, before) = if plan.use_3pass_plan {
            let g = u64::from(WIDE_GROUP_CORES.min(rows));
            (Some(take(&mut cur, g * e * 4)?), Some(take(&mut cur, (g + 1) * e * 4)?))
        } else {
            (None, None)
        };
        let row_map = take(&mut cur, m_tot * 4)?;
        let slot_map = take(&mut cur, t * kr * 4 * 4)?;
        let slot_meta = take(&mut cur, u64::from(plan.n_slots) * 4 * 4)?;
        let a1_fp8 = take(&mut cur, 2 * m_tot * d_lat)?;
        let s_x = take(&mut cur, m_tot * 64 * 4)?;
        let s_h = take(&mut cur, 2 * m_ch * d_el * 4)?;
        // Full m_tot rows so multi-chunk V2Comb2Row can read global a2_fp8 for exact FP32 w2 overflow!
        let s_a2 = take(&mut cur, 2 * m_tot * d_el)?;
        let s_a = take(&mut cur, m_tot * 64 * 4)?;
        let s_y = take(&mut cur, 2 * m_tot * d_lat * 4)?;
        let hbm_banks_slab = if plan.bank_in_sram {
            None
        } else {
            Some(take(&mut cur, 2 * plan.bank_bytes)?)
        };
        let y_lat = take(&mut cur, t * d_lat * 2)?;
        let y_lat_norm = take(&mut cur, t * d_lat * 2)?;
        let (up_fp8, up_sx, up_raw) = match cfg.latent_precision {
            DensePrecision::Bf16 => (None, None, None),
            DensePrecision::Fp8 => (
                Some(take(&mut cur, t * d_lat)?),
                Some(take(&mut cur, shared_scale_bytes(rows))?),
                Some(take(&mut cur, t * d * 2)?),
            ),
        };
        let u_routed = take(&mut cur, t * d * 2)?;

        let (h_shared, sh_sx, sh_h, sh_a, sh_sa) = match cfg.shared_precision {
            DensePrecision::Bf16 => (
                take(&mut cur, t * d * 2)?,
                None,
                take(&mut cur, t * d_sh * 2)?,
                take(&mut cur, t * d_sh * 2)?,
                None,
            ),
            DensePrecision::Fp8 => (
                take(&mut cur, t * d)?,
                Some(take(&mut cur, shared_scale_bytes(rows))?),
                take(&mut cur, t * d_sh * 2)?,
                take(&mut cur, t * d_sh)?,
                Some(take(&mut cur, shared_scale_bytes(rows))?),
            ),
        };
        let u_shared = take(&mut cur, t * d * 2)?;

        Ok(Self {
            plan,
            shared_precision: cfg.shared_precision,
            latent_precision: cfg.latent_precision,
            h_shortcut,
            logits,
            ids,
            rw_in,
            rw_sorted,
            down_fp8,
            down_sx,
            down_raw,
            z_lat,
            hist,
            before,
            row_map,
            slot_map,
            slot_meta,
            a1_fp8,
            s_x,
            s_h,
            s_a2,
            s_a,
            s_y,
            hbm_banks_slab,
            y_lat,
            y_lat_norm,
            up_fp8,
            up_sx,
            up_raw,
            u_routed,
            h_shared,
            sh_sx,
            sh_h,
            sh_a,
            sh_sa,
            u_shared,
            total_bytes: cur.total_bytes(),
        })
    }
}

/// The widest tile the V2 experts take with slots of `slot_rows` rows.
pub(super) const fn max_rows(slot_rows: u32) -> u32 {
    if slot_rows >= 64 { V2_MAX_WIDE_MOE_ROWS } else { MAX_WIDE_MOE_ROWS }
}

const _: () = {
    assert!(g2cf_proto::mme_indirect::CAP_COMPACT_SRAM_B == 1 << 11);
    assert!(g2cf_proto::mme_indirect::CAP_COMPACT_PITCHES == 1 << 12);
    assert!(g2cf_proto::mme_indirect::CAP_COMPACT_ROWS_128 == 1 << 14);
};

/// Override automatic V2 FP8-143 SRAM-B routing. Nano keeps static products by default (#1606).
pub const V2_COMPACT_MME_ENV: &str = "GAUDIUM_NEMO_V2_COMPACT_MME";

/// Parses [`V2_COMPACT_MME_ENV`], failing closed on any value outside `{"0", "1"}`.
pub fn parse_v2_compact_mme_env(raw: Option<&str>) -> Result<bool, String> {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None | Some("0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => Err(format!(
            "{V2_COMPACT_MME_ENV}={other:?} is invalid; expected 0 or 1"
        )),
    }
}

/// Absence permits automatic routing. An explicitly empty setting keeps its old static meaning.
fn compact_request(raw: Option<&str>) -> Result<Option<bool>, String> {
    raw.map(|value| parse_v2_compact_mme_env(Some(value))).transpose()
}

pub(crate) fn v2_compact_mme_from_env() -> Result<Option<bool>, String> {
    let raw = std::env::var_os(V2_COMPACT_MME_ENV);
    compact_request(raw.as_ref().map(|v| v.to_string_lossy()).as_deref())
}

/// One set of controller flags per session for ordinary programs and one for the
/// measured full reading tile. Each block still checks the layout and route space.
#[derive(Clone, Copy, Debug)]
pub(crate) struct V2Dispatch {
    pub ordinary: [u32; 2],
    pub full_read: [u32; 2],
    pub narrow_read: Option<[u32; 2]>,
}

impl V2Dispatch {
    pub(crate) fn resolve(
        request: Option<bool>, auto_read: bool, eligible: bool, narrow: bool,
        rows: u32, slot_rows: u32, caps: [u32; 2],
    ) -> Self {
        let ordinary = if request == Some(true) { caps } else { [0, 0] };
        let automatic = crate::decisions::v2_moe_auto_wide_read(
            request.is_none() && auto_read && eligible, rows, slot_rows, caps[0], caps[1],
        );
        let narrow_read = (request.is_none() && auto_read && narrow
            && crate::decisions::v2_moe_pair_supports_compact(caps[0], caps[1], 64)).then_some(caps);
        Self { ordinary, full_read: if automatic { caps } else { ordinary }, narrow_read }
    }

    pub(crate) fn for_tile(self, reading: bool, rows: u32) -> [u32; 2] {
        if reading && rows == super::MAX_WIDE_MOE_ROWS { self.full_read } else { self.ordinary }
    }
}

#[test]
fn automatic_narrow_dispatch_requires_an_unset_request_and_two_h64_controllers() {
    let resolve = |raw, eligible, caps| V2Dispatch::resolve(
        compact_request(raw).unwrap(), true, false, eligible, 1024, 32, caps,
    );
    let caps = [0x7fff; 2];
    assert_eq!(V2Dispatch::resolve(None, false, false, true, 1024, 32, caps).narrow_read, None);
    let selected = resolve(None, true, caps);
    assert_eq!(selected.narrow_read, Some(caps));
    assert_eq!(selected.ordinary, [0; 2]);
    assert_eq!(selected.full_read, [0; 2]);
    for raw in [Some("0"), Some("1"), Some("")] {
        assert_eq!(resolve(raw, true, caps).narrow_read, None);
    }
    assert_eq!(resolve(None, false, caps).narrow_read, None);
    for flags in [[0x3fff, 0x7fff], [0x7fff, 0x27ff]] {
        assert_eq!(resolve(None, true, flags).narrow_read, None);
    }
}

#[test]
fn automatic_dispatch_only_changes_the_full_reading_tile() {
    let full = super::MAX_WIDE_MOE_ROWS;
    let caps = [0x7fff, 0x7fff];
    let off = [0, 0];
    let select = |raw, eligible, flags| {
        V2Dispatch::resolve(compact_request(raw).unwrap(), true, eligible, false, full, 64, flags)
    };
    // A caller-specified DAG order disables automatic routing even on a qualified layout.
    assert_eq!(V2Dispatch::resolve(None, false, true, false, full, 64, caps).for_tile(true, full), off);
    assert_eq!(V2Dispatch::resolve(Some(true), false, true, false, full, 64, caps).for_tile(true, full), caps);
    let auto = select(None, true, caps);
    assert_eq!(auto.for_tile(true, full), caps);
    for n in [1, 4, 32, 256, 512, 1024, 2048, full - 1, full + 1] {
        assert_eq!(auto.for_tile(true, n), off);
        assert_eq!(auto.for_tile(false, n), off);
    }
    assert_eq!(auto.for_tile(false, full), off);
    assert_eq!(select(None, false, caps).for_tile(true, full), off);
    assert_eq!(select(None, true, [caps[0], 0x3fff]).for_tile(true, full), off);
    assert_eq!(select(None, true, [0x27ff, caps[1]]).for_tile(true, full), off);
    assert_eq!(V2Dispatch::resolve(None, true, true, false, full, 32, caps).for_tile(true, full), off);
    for raw in ["0", "", "   "] {
        assert_eq!(select(Some(raw), true, caps).for_tile(true, full), off);
    }
    assert_eq!(select(Some("1"), false, caps).for_tile(true, 1024), caps);
    assert_eq!(select(Some("1"), true, caps).for_tile(false, full), caps);
    assert!(compact_request(Some("auto")).is_err());
}

/// Observable stage-log label explaining why V2 FP8-143 `SRAM-B` selected routed
/// `CompactTrain::fp32_with_layout` or static `Operation::Fp32` fallback at `slot_rows`.
pub fn v2_compact_route_reason(
    has_compact_mme: bool,
    env_enabled: bool,
    [c0, c1]: [u32; 2],
    slot_rows: u32,
) -> &'static str {
    if !env_enabled {
        return "static_env_off";
    }
    if !has_compact_mme {
        return "static_stock_session";
    }
    if crate::decisions::v2_moe_pair_supports_compact(c0, c1, slot_rows) {
        return "routed";
    }
    let ok0 = crate::decisions::v2_moe_pair_supports_compact(c0, c0, slot_rows);
    let ok1 = crate::decisions::v2_moe_pair_supports_compact(c1, c1, slot_rows);
    if (ok0 != ok1 || (c0 != c1 && (ok0 || ok1 || c0 != 0 && c1 != 0)))
        && (ok0 != ok1
            || crate::decisions::v2_moe_pair_supports_compact(c0, c0, 32)
                != crate::decisions::v2_moe_pair_supports_compact(c1, c1, 32))
    {
        return "static_asymmetric_caps";
    }
    if slot_rows > 32 && crate::decisions::v2_moe_pair_supports_compact(c0, c1, 32) {
        return "static_missing_rows_128";
    }
    "static_missing_sram_b"
}

/// Minimum row count at which V2 FP8-143 SRAM-B schedules select routed
/// `CompactTrain::fp32_with_layout` (`T < 16` single-chunk decode/verify steps stay static).
pub const V2_COMPACT_MIN_ROWS: u32 = 16;

/// Reads the `[caps0, caps1]` capability masks reported by **both** MME ARCs of `session`,
/// returning `[0, 0]` when custom MME counters are absent (stock passthrough).
pub(crate) fn session_mme_pair_caps(session: &g2cf_exec::runtime::dag::DagSession) -> [u32; 2] {
    session
        .mme_counters()
        .ok()
        .flatten()
        .map_or([0, 0], |[c0, c1]| [c0.caps, c1.caps])
}

/// Probes static V2 `Fp32Gemm::fp8_143` (after [`crate::engine::direct_dense::preserve_qualified_short_rows`])
/// at `M = 128` (`2 * H = 128` for `H = 64`) so `stage_pages` and `arena_tile_choice` preserve
/// pre-qualified tile scheduling without candidate-only alternate tile widening.
// TODO(proof #1217): returns true only if both static w1 and w2 Fp32Gemm::fp8_143(128, ..)
// report `is_short_rows() && tile_count() == 1` after preserve_qualified_short_rows.
pub fn v2_fp8_128_short_rows_active(d_lat: u32, d_exp: u32) -> bool {
    use g2cf_exec::arena::Arena;
    use g2cf_mme_desc::{BLayout, Fp32Gemm, Fp32Matrix, Fp8Matrix};

    let Ok(hbm) = Arena::hbm(0x1001_60fa_0000_0000, 256 << 20) else {
        return false;
    };
    let Ok(sram) = Arena::sram(48 << 20) else {
        return false;
    };
    let a_addr = hbm.backing().address();
    let c_addr = a_addr + (64 << 20);
    let b_addr = sram.backing().address();
    let probe = |k: u32, n: u32| -> bool {
        let Some(a_b) = 128u64.checked_mul(u64::from(k)) else {
            return false;
        };
        let Some(b_b) = u64::from(k).checked_mul(u64::from(n)) else {
            return false;
        };
        let Some(c_b) = 128u64.checked_mul(u64::from(n)).and_then(|v| v.checked_mul(4)) else {
            return false;
        };
        Fp32Gemm::fp8_143(
            128,
            k,
            n,
            BLayout::Kn,
            Fp8Matrix::new(a_addr, a_b, k, 7),
            Fp8Matrix::new(b_addr, b_b, n, 7),
            Fp32Matrix::new(c_addr, c_b, n),
        )
        .map(crate::engine::direct_dense::preserve_qualified_short_rows)
        .is_ok_and(|g| g.is_short_rows() && g.tile_count() == 1)
    };
    probe(d_lat, d_exp) && probe(d_exp, d_lat)
}

/// Checks whether routed `CompactTrain::fp32_with_layout` at `H = 64` (`M = 128`) activates
/// single-tile `Rows::Short` (`[w1_cols, w2_cols] == [1, 1]`) for `(d_lat, d_exp)`.
pub fn v2_fp8_compact_128_short_rows_active(d_lat: u32, d_exp: u32) -> bool {
    v2_fp8_compact_col_tiles(64, 2, d_lat, d_exp, true) == Some([1, 1])
}

/// Probes [`Fp32Gemm::fp8_143`] for V2 `w1` (`2 * slot_rows x d_lat x d_exp_live`) and `w2`
/// (`2 * slot_rows x d_exp_live x d_lat`) to return `[w1_cols, w2_cols]` when both projections
/// satisfy [`g2cf_exec::packets::dag::CompactTrain::fp32_with_layout`] (`row_tile_count == 1`,
/// `!is_diagonal_halves()`, `2 * slot_rows <= 64 || is_short_rows()`, and
/// `w_exp * col_tiles <= 64`). Returns `None` on unsupported shapes (such as `slot_rows == 64`
/// with `d_exp_live <= 512`) so [`super::WideMoeSchedule`] falls back automatically to static
/// `Operation::Fp32`.
pub(crate) fn v2_fp8_compact_col_tiles(
    slot_rows: u32,
    w_exp: u32,
    d_lat: u32,
    d_exp_live: u32,
    bank_in_sram: bool,
) -> Option<[u32; 2]> {
    use g2cf_exec::arena::Arena;
    use g2cf_mme_desc::{BLayout, Fp32Gemm, Fp32Matrix, Fp8Matrix};

    let rows = slot_rows.checked_mul(2)?;
    if rows == 0 || rows > 128 || w_exp == 0 {
        return None;
    }
    let hbm = Arena::hbm(0x1001_60fa_0000_0000, 256 << 20).ok()?;
    let sram = Arena::sram(48 << 20).ok()?;
    let a_addr = hbm.backing().address();
    let c_addr = a_addr + (64 << 20);
    let b_addr = if bank_in_sram {
        sram.backing().address()
    } else {
        a_addr + (128 << 20)
    };
    let probe = |k: u32, n: u32| -> Option<u32> {
        let a_b = u64::from(rows).checked_mul(u64::from(k))?;
        let b_b = u64::from(k).checked_mul(u64::from(n))?;
        let c_b = u64::from(rows).checked_mul(u64::from(n))?.checked_mul(4)?;
        let g = Fp32Gemm::fp8_143(
            rows,
            k,
            n,
            BLayout::Kn,
            Fp8Matrix::new(a_addr, a_b, k, 7),
            Fp8Matrix::new(b_addr, b_b, n, 7),
            Fp32Matrix::new(c_addr, c_b, n),
        )
        .ok()?;
        if g.row_tile_count() != 1 || g.is_diagonal_halves() || (rows > 64 && !g.is_short_rows()) {
            return None;
        }
        let cols = g.tile_count();
        if w_exp.checked_mul(cols)? > 64 {
            return None;
        }
        Some(cols)
    };
    Some([probe(d_lat, d_exp_live)?, probe(d_exp_live, d_lat)?])
}

/// Planning estimate for one V2 MoE block. Live expert width, grouping and
/// page rounding can make the compiled program larger (#1659). Use the session
/// counters after binding to decide whether a secondary bundle can stay.
///
/// Calibrated against host `Dag::tiled_window_pages`:
/// - `slot_rows < 64` (`H = 32`, `M = 64`): `h_factor = 10` (`1.0x`).
/// - `slot_rows >= 64` (`H = 64`, `M = 128`) without SDK `Rows::Short`: `h_factor = 19` (`1.9x`,
///   accounting for `2x64`-row `Rows::Standard` MME tiling).
/// - `slot_rows >= 64` with SDK `Rows::Short` (`tile_count == 1` on both `w1` and `w2`):
///   `h_factor = 5` (`0.5x` of `H=32`, a measured MME `11x` drop plus fixed TPC pages).
// TODO(proof #1217): valid V2 dimensions and wave counts give a representable hint of at least 16 pages.
pub fn estimate_v2_moe_block_pages(
    n_waves: u32,
    d_lat: u32,
    d_exp: u32,
    slot_rows: u32,
    short_rows_128: bool,
) -> u64 {
    let tile_tiles = u64::from(d_exp / 256 + d_lat / 256);
    let h_factor = if slot_rows >= 64 {
        if short_rows_128 { 5u64 } else { 19u64 }
    } else {
        10u64
    };
    let mp_per_wave = 62u64 * tile_tiles * h_factor / 10;
    (u64::from(n_waves) * mp_per_wave).div_ceil(1_000).max(16)
}

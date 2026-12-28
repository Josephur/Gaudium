//! Waves, pieces and scratch memory of the BF16 path for a number of rows.

use super::pieces::{MAX_COMPACT_TRAINS_TOTAL, WIDE_GROUP_CORES};
use super::paired_v2::v2_overlap;
use super::plan_v2::{V2ScratchLayout, DEFAULT_PREFILL_SLOT_H, V2_SRAM_BANK_MAX_BYTES};
use super::{MAX_WIDE_MOE_ROWS, SRAM_BANK_BUDGET_BYTES};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::weights::{DensePrecision, LayoutCursor, SpanSlice};
use g2cf_exec::arena::CACHE_LINE;

/// Static wave, piece, bank, and slot geometry for one routed MXFP4 pass of `rows` tokens.
///
/// Invariants:
/// - `p_w1` and `p_w2` depend ONLY on `(d_lat, d_exp)` — identical across all `rows = 1..=4,096`
///   and across both `HbmDoubleBuffer` and `SramBDoubleBuffer`.
/// - `slot_rows <= 32` always, so every `CompactTrain` has `tile_count() == 1` and identical MME
///   BF16 `BLayout::Kn` reduction order across all widths.
/// - `n_waves` strictly bounds every possible routing distribution (including adversarial hot
///   experts splitting across consecutive waves).
// TODO(rusty-bends-overhaul): p_w1, p_w2 are invariant to rows and BankStorage; slot_rows <= 32;
// n_waves >= required waves for every valid routing table of (num_experts, top_k, rows).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WidePlan {
    pub rows: u32,
    pub d_lat: u32,
    pub d_exp: u32,
    pub num_experts: u32,
    pub top_k: u32,
    pub p_w1: u32,
    pub p_w2: u32,
    pub slot_rows: u32,
    pub w_exp: u32,
    pub s_wave: u32,
    pub n_waves: u32,
    /// `0` = all-`w1` -> single batched `NcRelu2` -> all-`w2` (`rows <= 16`);
    /// `1` = interleaved per wave reusing `h_buf`/`act_buf` across SSA sub-programs (`rows > 16`).
    pub layout_mode: u32,
    /// True when `rows > 64` and 3-pass `nc_wave_{count,sum,place}` runs across up to 24 cores.
    pub use_3pass_plan: bool,
    /// True when the rotating BF16 banks live in `sram_arena`; false when in HBM scratch.
    pub bank_in_sram: bool,
    /// Number of disjoint BF16 weight banks available per SSA sub-program (`2` in SRAM, up to
    /// `total_trains` at `T=1` HBM so `T=1` B1 executes in 1 single `PreparedDag`).
    pub bank_count: u32,
    /// Bytes per unpacked expert piece (`max(w1_piece, w2_piece)` per expert).
    pub exp_piece_bytes: u64,
    /// Bytes of one BF16 weight bank (`w_exp * exp_piece_bytes`, 128B aligned).
    pub bank_bytes: u64,
}

impl WidePlan {
    /// Derives the exact unified wide plan from geometry, row count, and bank storage mode.
    pub fn derive(
        d_lat: u32,
        d_exp: u32,
        num_experts: u32,
        top_k: u32,
        rows: u32,
        wants_sram: bool,
    ) -> Result<Self, String> {
        if rows == 0 || rows > MAX_WIDE_MOE_ROWS {
            return Err(format!("WidePlan rows {rows} outside 1..={MAX_WIDE_MOE_ROWS}"));
        }
        if d_lat == 0 || d_lat % 256 != 0 || d_exp == 0 || d_exp % 256 != 0 {
            return Err(format!(
                "WidePlan requires d_lat ({d_lat}) and d_exp ({d_exp}) to be positive multiples of 256"
            ));
        }
        if num_experts == 0 || num_experts > 512 || num_experts % 64 != 0 {
            return Err(format!(
                "WidePlan requires num_experts ({num_experts}) in 64..=512 (multiple of 64)"
            ));
        }
        if top_k == 0 || top_k > 16 {
            return Err(format!("WidePlan requires top_k ({top_k}) in 1..=16"));
        }

        // slot_rows <= 32 ALWAYS so CompactTrain tile_shape grants N <= 4096 for K <= 2048
        // and N <= 1024 for K > 2048 at every width T = 1..=4,096.
        let slot_rows = match rows {
            1 => 1,
            2 => 2,
            3..=4 => 4,
            5..=8 => 8,
            9..=16 => 16,
            _ => 32,
        };

        let p_w1 = pick_pieces(d_exp, d_lat, 2)?;
        let p_w2 = pick_pieces(d_lat, d_exp, 16)?;
        let w1_piece_bytes = u64::from(d_exp / p_w1) * u64::from(d_lat) * 2;
        let w2_piece_bytes = u64::from(d_lat / p_w2) * u64::from(d_exp) * 2;
        let exp_piece_bytes = w1_piece_bytes.max(w2_piece_bytes);
        let p_tot = p_w1 + p_w2;

        let kt = top_k.checked_mul(rows).ok_or("WidePlan K*T overflow")?;
        let u_max = num_experts.min(kt);
        let layout_mode = if rows <= 16 { 0 } else { 1 };
        let use_3pass_plan = rows > 64;

        let waves_for = |w: u32| -> (u32, u32) {
            if rows <= slot_rows {
                let s_wave = w.min(64);
                (s_wave, u_max.div_ceil(w))
            } else {
                // TODO(rusty-bends-overhaul): double both wave limits together on extended tiles. Keep the
                // slot height, full reduction and number of pieces unchanged.
                let s_wave = if rows > 1024 && w == 32 { 64 } else { 32 };
                // Charge an expert's last slot 1/w and each earlier (full) slot 1/s_wave.
                // A non-final wave either finishes w experts or fills s_wave slots, even
                // when its first expert continued from the preceding wave. Each costs >= 1.
                // The final wave costs > 0. With u used experts, at most (kt-u)/slot_rows
                // full slots precede their last slots. The bound increases with u since
                // one more last slot displaces at most one cheaper full slot.
                // TODO(rusty-bends-overhaul): ceil(total charge) covers every pack_waves split.
                let full = (kt - u_max) / slot_rows;
                let nw = (u_max * s_wave + full * w).div_ceil(w * s_wave);
                (s_wave, nw)
            }
        };

        let (w_exp, s_wave, n_waves, bank_in_sram) = if wants_sram && layout_mode == 0 {
            let max_w_sram = (SRAM_BANK_BUDGET_BYTES / exp_piece_bytes) as u32;
            if max_w_sram == 0 {
                return Err(format!(
                    "WidePlan single expert piece {exp_piece_bytes} B exceeds SRAM bank budget {SRAM_BANK_BUDGET_BYTES} B"
                ));
            }
            let pref_w = if rows <= 4 { 2.min(max_w_sram) } else { max_w_sram };
            let w_sram = pref_w.min(u_max).min(32).max(1);
            let (sw_s, nw_s) = waves_for(w_sram);
            if nw_s.saturating_mul(p_tot) <= MAX_COMPACT_TRAINS_TOTAL {
                (w_sram, sw_s, nw_s, true)
            } else {
                let w_hbm = pick_hbm_w(rows, u_max, p_tot, &waves_for)?;
                let (sw_h, nw_h) = waves_for(w_hbm);
                (w_hbm, sw_h, nw_h, false)
            }
        } else {
            let w_hbm = pick_hbm_w(rows, u_max, p_tot, &waves_for)?;
            let (sw_h, nw_h) = waves_for(w_hbm);
            (w_hbm, sw_h, nw_h, false)
        };

        let total_trains = n_waves.saturating_mul(p_tot);
        if total_trains > MAX_COMPACT_TRAINS_TOTAL {
            return Err(format!(
                "WidePlan trains {total_trains} exceed budget {MAX_COMPACT_TRAINS_TOTAL}"
            ));
        }

        let bank_bytes = (u64::from(w_exp) * exp_piece_bytes).next_multiple_of(CACHE_LINE);
        let bank_count = if bank_in_sram {
            2
        } else if rows == 1 {
            // Keep all T=1 wave banks disjoint in HBM (`120 MiB` Nano, `420 MiB` Flash) so T=1 B1
            // executes in ONE single PreparedDag with zero inter-DAG gaps and tiny W=2 cold-start!
            total_trains
        } else if rows <= 4 {
            // 4 banks (`<= 336 MiB` Flash, `<= 192 MiB` Nano) keeps T=4 to just 3..5 sub-programs.
            4.min(total_trains)
        } else {
            // 2 banks (`<= 336 MiB` Flash, `<= 192 MiB` Nano) keeps scratch bounded at T=8..1,024.
            2
        };

        Ok(Self {
            rows,
            d_lat,
            d_exp,
            num_experts,
            top_k,
            p_w1,
            p_w2,
            slot_rows,
            w_exp,
            s_wave,
            n_waves,
            layout_mode,
            use_3pass_plan,
            bank_in_sram,
            bank_count,
            exp_piece_bytes,
            bank_bytes,
        })
    }

    pub const fn wave_rows(&self) -> u32 {
        self.s_wave * self.slot_rows
    }

    pub const fn pooled_rows(&self) -> u32 {
        self.n_waves * self.s_wave * self.slot_rows
    }

    pub const fn total_trains(&self) -> u32 {
        self.n_waves * (self.p_w1 + self.p_w2)
    }

    pub const fn total_route_words(&self) -> u32 {
        self.total_trains() * self.s_wave
    }

    pub const fn sram_needed_bytes(&self) -> u64 {
        if self.bank_in_sram { 2 * self.bank_bytes } else { 0 }
    }

    pub const fn w1_piece_bytes_per_expert(&self) -> u64 {
        (self.d_exp / self.p_w1) as u64 * self.d_lat as u64 * 2
    }

    pub const fn w2_piece_bytes_per_expert(&self) -> u64 {
        (self.d_lat / self.p_w2) as u64 * self.d_exp as u64 * 2
    }
}

pub(super) fn pick_pieces(n: u32, k: u32, max_p: u32) -> Result<u32, String> {
    let tiles = n / 256;
    let max_n = if k <= 2048 { 4096 } else { 1024 };
    for p in 1..=tiles.min(max_p) {
        if tiles % p == 0 {
            let np = n / p;
            let bytes = u64::from(np) * u64::from(k) * 2;
            if np <= max_n && bytes <= SRAM_BANK_BUDGET_BYTES {
                return Ok(p);
            }
        }
    }
    Err(format!(
        "WidePlan cannot partition N={n} K={k} into <= {max_p} single-tile pieces fitting {SRAM_BANK_BUDGET_BYTES} B"
    ))
}

fn pick_hbm_w(
    rows: u32,
    u_max: u32,
    p_tot: u32,
    waves_for: &impl Fn(u32) -> (u32, u32),
) -> Result<u32, String> {
    // At T=1, W=2 with 10/20 disjoint HBM banks gives 1 single PreparedDag AND ~18 us cold-start!
    // At T=2..4, W=8 keeps bank_count=4 <= 336 MiB and total sub-programs tiny.
    // Extended prompt tiles use the full 32-entry expert table and 64 route slots.
    let pref = if rows == 1 {
        2
    } else if rows <= 4 {
        8
    } else if rows > 1024 {
        32
    } else {
        16
    };
    let mut w = pref.min(u_max).min(32).max(1);
    while w <= 32 {
        let (_, nw) = waves_for(w);
        if nw.saturating_mul(p_tot) <= MAX_COMPACT_TRAINS_TOTAL {
            return Ok(w);
        }
        w = (w * 2).min(32);
        if w == 32 {
            let (_, nw32) = waves_for(32);
            if nw32.saturating_mul(p_tot) <= MAX_COMPACT_TRAINS_TOTAL {
                return Ok(32);
            }
            break;
        }
    }
    Err(format!(
        "WidePlan cannot fit rows={rows} within {MAX_COMPACT_TRAINS_TOTAL} CompactTrain runs"
    ))
}

/// Transient HBM scratch layout for one unified wide Shortcut Latent MoE block of `rows` tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WideMoeScratchLayout {
    pub plan: WidePlan,
    pub shared_precision: DensePrecision,
    pub latent_precision: DensePrecision,
    pub h_shortcut: SpanSlice,
    pub logits: SpanSlice,
    pub ids: SpanSlice,
    pub rw: SpanSlice,
    pub hist: Option<SpanSlice>,
    pub before: Option<SpanSlice>,
    pub pos: SpanSlice,
    pub who: SpanSlice,
    pub down_fp8: Option<SpanSlice>,
    pub down_sx: Option<SpanSlice>,
    pub down_raw: Option<SpanSlice>,
    pub z_lat: SpanSlice,
    pub xg: SpanSlice,
    /// `layout_mode == 0`: `[d_exp/p_w1, pooled]` per piece (`p_w1` slices).
    /// `layout_mode == 1`: `[d_exp/p_w1, wave_rows]` per piece (`p_w1` slices, reused across SSA wave sub-programs).
    pub h_bufs: [Option<SpanSlice>; 2],
    /// `layout_mode == 0`: `[d_exp, pooled]`; `layout_mode == 1`: `[d_exp, wave_rows]`.
    pub act_buf: SpanSlice,
    pub yb: SpanSlice,
    /// Contiguous HBM slab holding `plan.bank_count` BF16 weight banks (`None` when `plan.bank_in_sram == true`).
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

// TODO(rusty-bends-overhaul): both shared FP8 kernels produce a full vector of 64 FP32 scales per row.
pub(super) fn shared_scale_bytes(rows: u32) -> u64 {
    u64::from(rows) * 64 * size_of::<f32>() as u64
}

impl WideMoeScratchLayout {
    /// Computes exact cache-line-aligned HBM scratch slices for `rows` tokens (full uncompacted `d_exp`).
    pub fn plan(cfg: &MoeBlockConfig, rows: u32, wants_sram: bool) -> Result<Self, String> {
        Self::plan_with_live(cfg, rows, wants_sram, None)
    }

    /// Computes exact cache-line-aligned HBM scratch slices for `rows` tokens with an optional
    /// load-time compacted `d_exp_live <= cfg.expert_hidden_dim`.
    // TODO(rusty-bends-overhaul): every scratch slice is pairwise disjoint, 128-byte aligned,
    // sized identically to the tensor views bound in `WideMoeSchedule`, and fits in `total_bytes`.
    pub fn plan_with_live(
        cfg: &MoeBlockConfig,
        rows: u32,
        wants_sram: bool,
        d_exp_live: Option<u32>,
    ) -> Result<Self, String> {
        let d_exp_eff = match d_exp_live {
            Some(de) => {
                if de == 0 || de % 256 != 0 || de > cfg.expert_hidden_dim {
                    return Err(format!(
                        "WideMoeScratchLayout invalid d_exp_live {de} for expert_hidden_dim {}",
                        cfg.expert_hidden_dim
                    ));
                }
                de
            }
            None => cfg.expert_hidden_dim,
        };
        let plan = WidePlan::derive(
            cfg.latent_dim,
            d_exp_eff,
            cfg.num_experts,
            cfg.top_k,
            rows,
            wants_sram,
        )?;
        Self::from_plan(cfg, plan)
    }

    pub(crate) fn from_plan(cfg: &MoeBlockConfig, plan: WidePlan) -> Result<Self, String> {
        let rows = plan.rows;
        let d = u64::from(cfg.dim);
        let e = u64::from(cfg.num_experts);
        let kr = u64::from(cfg.top_k);
        let d_lat = u64::from(cfg.latent_dim);
        let d_exp = u64::from(plan.d_exp);
        let d_sh = u64::from(cfg.shared_hidden_dim);
        let t = u64::from(rows);
        let pooled = u64::from(plan.pooled_rows());
        let wave_rows = u64::from(plan.wave_rows());

        let mut cur = LayoutCursor::new();
        let take = |c: &mut LayoutCursor, bytes: u64| -> Result<SpanSlice, String> {
            let (offset, len) = c.alloc(bytes)?;
            Ok(SpanSlice { offset, bytes: len })
        };

        let h_shortcut = take(&mut cur, t * d * 2)?;
        let logits = take(&mut cur, t * e * 4)?;
        let ids = take(&mut cur, t * kr * 4)?;
        let rw = take(&mut cur, t * kr * 4)?;
        let (hist, before) = if plan.use_3pass_plan {
            let g = u64::from(WIDE_GROUP_CORES.min(rows));
            (Some(take(&mut cur, g * e * 4)?), Some(take(&mut cur, (g + 1) * e * 4)?))
        } else {
            (None, None)
        };
        let pos = take(&mut cur, t * kr * 4)?;
        let who = take(&mut cur, u64::from(plan.n_waves) * 128)?;
        let (down_fp8, down_sx, down_raw) = match cfg.latent_precision {
            DensePrecision::Bf16 => (None, None, None),
            DensePrecision::Fp8 => (
                Some(take(&mut cur, t * d)?),
                Some(take(&mut cur, shared_scale_bytes(rows))?),
                Some(take(&mut cur, t * d_lat * 2)?),
            ),
        };
        let z_lat = take(&mut cur, t * d_lat * 2)?;
        let xg = take(&mut cur, pooled * d_lat * 2)?;

        let hp1 = d_exp / u64::from(plan.p_w1);
        let h_rows = if plan.layout_mode == 0 { pooled } else { wave_rows };
        let mut h_bufs = [None; 2];
        for q in 0..plan.p_w1 as usize {
            // TODO(rusty-bends-overhaul): reserve a separate contiguous Compact output for every wave in a chain.
            let bytes = h_rows * hp1 * 2;
            let reserve = bytes.checked_mul(u64::from(plan.chain_width())).ok_or("wave chain size")?;
            let mut first = take(&mut cur, reserve)?;
            first.bytes = bytes;
            h_bufs[q] = Some(first);
        }
        let act_buf = take(&mut cur, h_rows * d_exp * 2)?;

        let yb = take(&mut cur, pooled * d_lat * 2)?;
        let hbm_banks_slab = if plan.bank_in_sram {
            None
        } else {
            let total_bank_bytes = u64::from(plan.bank_count)
                .checked_mul(plan.bank_bytes)
                .ok_or("HBM weight bank slab byte overflow")?;
            Some(take(&mut cur, total_bank_bytes)?)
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
            rw,
            hist,
            before,
            pos,
            who,
            down_fp8,
            down_sx,
            down_raw,
            z_lat,
            xg,
            h_bufs,
            act_buf,
            yb,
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

    /// Maximum HBM scratch bytes needed across all widths up to `max_rows` (for both B1 & B2).
    pub fn max_bytes_for(cfg: &MoeBlockConfig, max_rows: u32, wants_sram: bool) -> Result<u64, String> {
        Self::max_bytes_for_live(cfg, max_rows, wants_sram, None)
    }

    /// Maximum HBM scratch bytes needed across all widths up to `max_rows` with optional `d_exp_live`.
    pub fn max_bytes_for_live(
        cfg: &MoeBlockConfig,
        max_rows: u32,
        wants_sram: bool,
        d_exp_live: Option<u32>,
    ) -> Result<u64, String> {
        let mut best = 0u64;
        for &t in &[1u32, 4, 8, 16, 32, 64, 256, 512, 1024, 2048, 4096] {
            if t <= max_rows {
                best = best.max(Self::plan_with_live(cfg, t, wants_sram, d_exp_live)?.total_bytes);
            }
        }
        best = best.max(Self::plan_with_live(cfg, max_rows, wants_sram, d_exp_live)?.total_bytes);
        Ok(best)
    }

    /// Maximum HBM scratch bytes needed across all widths up to `max_rows` for V2 FP8-143
    /// living-row experts (`V2ScratchLayout`) at default `H = 32`.
    pub fn max_bytes_for_v2(
        cfg: &MoeBlockConfig,
        max_rows: u32,
        wants_sram: bool,
        d_exp_live: u32,
    ) -> Result<u64, String> {
        Self::max_bytes_for_v2_slot_h(cfg, max_rows, wants_sram, d_exp_live, DEFAULT_PREFILL_SLOT_H)
    }

    /// [`Self::max_bytes_for_v2`] with `max_slot_rows` in `{32, 64}`.
    pub fn max_bytes_for_v2_slot_h(
        cfg: &MoeBlockConfig,
        max_rows: u32,
        wants_sram: bool,
        d_exp_live: u32,
        max_slot_rows: u32,
    ) -> Result<u64, String> {
        Self::max_bytes_for_v2_as(cfg, max_rows, wants_sram, d_exp_live, v2_overlap()?, max_slot_rows)
    }

    /// [`Self::max_bytes_for_v2_slot_h`] with `overlap` given instead of read from the setting.
    // TODO(rusty-bends-overhaul): no plan of 1..=max_rows rows takes more, with either bank budget.
    pub(super) fn max_bytes_for_v2_as(
        cfg: &MoeBlockConfig,
        max_rows: u32,
        wants_sram: bool,
        d_exp_live: u32,
        overlap: bool,
        max_slot_rows: u32,
    ) -> Result<u64, String> {
        let plan = |t: u32| -> Result<u64, String> {
            Ok(V2ScratchLayout::plan_as(cfg, t, wants_sram, d_exp_live, V2_SRAM_BANK_MAX_BYTES, overlap, max_slot_rows)?
                .total_bytes)
        };
        if overlap {
            // The number of paired chunks changes with the rows, and with it their size, both ways.
            return (1..=max_rows).try_fold(0, |best, t| Ok(best.max(plan(t)?)));
        }
        let mut best = 0u64;
        for &t in &[1u32, 4, 8, 16, 32, 64, 256, 512, 1024, 2048, 4096] {
            if t <= max_rows {
                best = best.max(plan(t)?);
            }
        }
        best = best.max(plan(max_rows)?);
        Ok(best)
    }
}

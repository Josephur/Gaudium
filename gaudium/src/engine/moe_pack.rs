//! The packed expert tier of a routed MoE trunk (`--moe-cache-mb`): under a cap on the HBM of the
//! routed expert tensors, some layers keep their experts as the FP8 checkpoint holds them (one
//! byte per weight and a BF16 scale per block of 128 x 128) instead of as BF16 matrices. Every
//! expert stays on the card.
//!
//! - **The plan** (`gaudium/decisions/src/moe_pack.rs`, `mp_plan`): the last layers are packed, none when
//!   everything fits in BF16, and the layout never takes more than the cap.
//! - **A decode pass** of a packed layer numbers the experts its rows route to
//!   (`gaudium_moe_pack_ids`), expands each of them once into BF16 scratch matrices
//!   (`gaudium_moe_expand`) and runs the expert-select node on those (`engine/moe.rs`). Nothing
//!   leaves the card: no copy from the host, no wait, no state between steps.
//! - **The prefill** expands a packed layer whole into the staging tensors (`MS_EW12`, `MS_EW3`,
//!   one layer's worth) and runs the layer's routed-experts recipe on them; a super-tile does it
//!   once for all its tiles.
//!
//! The expansion equals the load-time one for every nonzero weight (`code x scale`, rounded once
//! to BF16). Only a zero weight's sign may differ: the load-time form keeps the sign of the code
//! `0x80` (-0), while the kernel multiplies +0 by the negated scale and writes what its multiplier
//! gives. A zero's sign adds nothing to a sum with any nonzero term, so where an expert is kept
//! changes at most the sign of an exactly-zero product, never a value.
//!
//! - **Hot experts**: with room to spare, each packed layer also has BF16 slots that keep experts
//!   expanded between passes. A pass finds its experts' slots and expands only those in none, on
//!   the card alone (`gaudium_moe_hot`, `gaudium_moe_expandd`). The slots hold at least one pass's
//!   experts (`mp_hot_holds_pass`), so a pass never gives up a slot it reads. The prefill does not read
//!   them.
//! - **Packed slots** are the tier below: for a cap that not even the packed layout fits, every
//!   layer is packed and some hold only slots of codes, with every expert's codes in host memory
//!   (`engine/moe_slots.rs` with code-sized parts: half the bytes per slot, per host expert and
//!   per copy of the BF16 slots). The scales of every expert stay on the card. A decode pass runs
//!   the slot gate, then the numbering and the expansion; the prefill stages the codes of the
//!   experts in no slot and expands slots and staging together (`gaudium_moe_expand2`).

use crate::engine::qwen3::MoeCacheTier;
use crate::model_spec::ModelSpec;
use crate::decisions::{
    mp_bytes, mp_cache_batches, mp_cols_ok, mp_expert_bf16, mp_expert_packed, mp_hot_bytes,
    mp_layer_packed, mp_layers, mp_mat_codes, mp_pass_ok, mp_plan, mp_stage_count, MpPlan, MpTier,
};

/// Scale vectors the expansion kernel keeps per row (`MAXB` of `moe_expand_gaudi2.c`).
pub const MAX_COL_BLOCKS: u64 = 32;
/// Block counts the expansion kernel's loops are unrolled for: this one, or a multiple of the next.
pub const FEW_COL_BLOCKS: u64 = 4;
pub const COL_BLOCK_STEP: u64 = 8;
/// Assignments the numbering kernel's table holds (`MAXN` of `moe_pack_ids_gaudi2.c`).
pub const MAX_PASS_IDS: u64 = 128;
/// Experts the hot slot table holds, and as many slots (`moe_hot_gaudi2.c`).
pub const MAX_HOT_TABLE: u64 = 256;
/// Name of the identity table the prefill's whole-layer expansion reads (i32 `{E}`).
pub const SRC_ALL: &str = "moe_src_all";
/// i32 elements of a layer's hot slot table (`<wpfx>HSTATE`): the slot of each expert, the expert
/// of each slot (both -1: none), the hand and the reference bits.
pub const HOT_STATE_ELEMS: u64 = 576;

/// The code tensors of one expert (`EQ12`, `EQ3`) and the BF16 ones it is expanded to.
pub fn code_bytes(spec: &ModelSpec) -> Result<(u64, u64), String> {
    let (h, f) = (spec.hidden, spec.moe_intermediate);
    f.checked_mul(2)
        .and_then(|f2| mp_mat_codes(h, f2))
        .zip(mp_mat_codes(f, h))
        .ok_or_else(|| "moe cache: the expert sizes overflow".into())
}

/// A packed matrix pair of one layer: suffix of the BF16 stacked tensor, of its codes and of its
/// scales.
pub const PACKED_KEYS: [(&str, &str, &str); 2] = [("EW12", "EQ12", "ES12"), ("EW3", "EQ3", "ES3")];

/// Bytes of one expert in BF16 and packed (codes and scales of both stacked matrices).
fn expert_bytes(spec: &ModelSpec) -> Result<(u64, u64), String> {
    let (h, f) = (spec.hidden, spec.moe_intermediate);
    mp_expert_bf16(h, f)
        .zip(mp_expert_packed(h, f))
        .ok_or_else(|| "moe cache: the expert sizes overflow".into())
}

/// Why the packed tier cannot hold this model's experts (`None`: it can).
fn unfit(spec: &ModelSpec) -> Option<String> {
    let (hid, ef) = (spec.hidden, spec.moe_intermediate);
    if !spec.fp8_quantized {
        return Some("the checkpoint's experts are not block-scaled FP8".into());
    }
    let takes = |d| mp_cols_ok(d, MAX_COL_BLOCKS, FEW_COL_BLOCKS, COL_BLOCK_STEP);
    if !(takes(hid) && takes(ef)) {
        return Some(format!("experts of {hid} x {ef} weights are not whole 128 x 128 blocks the kernels take"));
    }
    let (k, rows) = (spec.experts_per_tok, crate::engine::moe::MOE_GROUP_ROWS);
    if mp_pass_ok(k, rows, MAX_PASS_IDS) != Some(true) {
        return Some(format!("a pass of {rows} rows of {k} experts is more than the {MAX_PASS_IDS} assignments the numbering kernel takes"));
    }
    None
}

/// The packed layout of a load and the sizes it was made from.
#[derive(Debug, Clone, Copy)]
pub struct PackPlan {
    pub plan: MpPlan,
    n: u64,
    ne: u64,
    eb: u64,
    pb: u64,
    /// Hot slots per packed layer and the rows of the widest pass they hold (`0, 0`: none).
    pub hot: u64,
    pub hot_rows: u64,
}

impl PackPlan {
    /// The packed layout for a cap of `budget` bytes: `Ok(None)` when every expert fits in BF16,
    /// an error that says what is missing when the tier cannot serve the cap.
    pub fn new(spec: &ModelSpec, budget: u64) -> Result<Option<Self>, String> {
        let (eb, pb) = expert_bytes(spec)?;
        let (n, ne) = (spec.n_layers, spec.n_experts);
        let plan = mp_plan(n, ne, eb, pb, budget).ok_or("moe cache: the expert sizes overflow")?;
        let p = Self { plan, n, ne, eb, pb, hot: 0, hot_rows: 0 };
        if plan == MpPlan::MpPlain {
            return Ok(None);
        }
        if let Some(why) = unfit(spec) {
            return Err(why);
        }
        if plan == MpPlan::MpRefused {
            let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
            let need = mp_bytes(n, ne, eb, pb, n).unwrap_or(u64::MAX);
            return Err(format!(
                "{:.2} GiB holds not even every expert packed and one layer expanded ({:.2} GiB)",
                gib(budget),
                gib(need)
            ));
        }
        Ok(Some(p))
    }

    /// Layers kept packed.
    pub fn layers(&self) -> u64 {
        mp_layers(self.plan)
    }

    /// Bytes of routed experts on the card, staging included.
    pub fn device_bytes(&self) -> u64 {
        mp_hot_bytes(self.n, self.ne, self.eb, self.pb, self.layers(), self.hot).unwrap_or(u64::MAX)
    }
}

/// Whether trunk layer `l` is packed.
pub fn is_packed(spec: &ModelSpec, l: u64) -> bool {
    mp_layer_packed(spec.moe_slots.pack, l, spec.n_layers)
}

/// Whether the load packs any layer.
pub fn packs(spec: &ModelSpec) -> bool {
    mp_layers(spec.moe_slots.pack) > 0
}

/// Experts of the staging tensors of a load that packs (`0`: none).
pub fn stage_count(spec: &ModelSpec) -> u64 {
    mp_stage_count(mp_layers(spec.moe_slots.pack), spec.n_experts)
}

/// Maps the CLI/server expert cache tier enum to the decision crate's [`MpTier`].
fn to_mp_tier(tier: MoeCacheTier) -> MpTier {
    match tier {
        MoeCacheTier::Auto => MpTier::MtAuto,
        MoeCacheTier::Hot => MpTier::MtHot,
        MoeCacheTier::Packed => MpTier::MtPacked,
        MoeCacheTier::PackedSlots => MpTier::MtPackedSlots,
        MoeCacheTier::Slots => MpTier::MtSlots,
    }
}

/// Whether `--moe-cache-mb` with `tier` may run batched decode steps across parallel lanes
/// (`decisions::mp_cache_batches`).
pub fn tier_batches(spec: &ModelSpec, tier: MoeCacheTier, cache_mb: u64) -> bool {
    let cached = cache_mb > 0;
    let pack_ok = cached
        && tier == MoeCacheTier::Auto
        && (spec.autoround.is_some()
            || PackPlan::new(spec, cache_mb.saturating_mul(1 << 20)).is_ok());
    mp_cache_batches(cached, to_mp_tier(tier), pack_ok)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decisions::{mp_code_budget, mp_reserve, mp_reserve_ok};

    const N: u64 = 40;
    const NE: u64 = 256;
    const EB: u64 = 6 << 20;
    const PB: u64 = (3 << 20) + 384;
    const GIB: u64 = 1 << 30;

    #[test]
    fn the_packed_layout_at_the_caps_the_card_runs() {
        // 40 layers x 256 experts of 6 MiB = 60 GiB in BF16
        assert_eq!(mp_plan(N, NE, EB, PB, 60 * GIB), Some(MpPlan::MpPlain));
        for (cap, layers) in [(54, 11), (45, 23), (40, 29), (33, 39)] {
            let p = mp_plan(N, NE, EB, PB, cap * GIB).unwrap();
            assert_eq!(p, MpPlan::MpPacked(layers), "{cap} GiB");
            assert!(mp_bytes(N, NE, EB, PB, layers).unwrap() <= cap * GIB);
            let counted = (0..N).filter(|&l| mp_layer_packed(p, l, N)).count() as u64;
            assert_eq!(counted, layers);
            assert!(!mp_layer_packed(p, 0, N));
            assert!(mp_layer_packed(p, N - 1, N));
        }
        assert_eq!(mp_plan(N, NE, EB, PB, 31 * GIB), Some(MpPlan::MpRefused));
        // sizes past u64 are refused, not wrapped
        assert_eq!(mp_plan(u64::MAX, NE, EB, PB, GIB), None);
    }

    #[test]
    fn packed_slots_keep_the_reserve_and_the_codes_under_the_cap() {
        use crate::decisions::{ms_device_bytes, ms_plan, MsPlan};
        let (cb, sc) = (3u64 << 20, 384u64);
        for (cap, slots) in [(28u64, 225u64), (20, 155), (12, 85), (8, 50)] {
            let reserve = mp_reserve(N, NE, EB, sc).unwrap();
            assert_eq!(reserve, NE * EB + N * NE * sc);
            assert!(mp_reserve_ok(cap * GIB, reserve));
            let codes = mp_code_budget(cap * GIB, reserve);
            let p = ms_plan(N, NE, cb, codes, u64::MAX, 32).unwrap();
            assert_eq!(p, MsPlan::MsSpill(N, slots), "{cap} GiB");
            assert!(ms_device_bytes(N, NE, cb, p).unwrap() + reserve <= cap * GIB);
        }
        assert!(!mp_reserve_ok(GIB, mp_reserve(N, NE, EB, sc).unwrap()));
    }

    #[test]
    fn the_kernels_take_whole_blocks_only() {
        for d in [512, 1024, 2048, 4096] {
            assert!(mp_cols_ok(d, MAX_COL_BLOCKS, FEW_COL_BLOCKS, COL_BLOCK_STEP), "{d}");
        }
        for d in [0, 100, 256, 640, 1536 - 1, 8192] {
            assert_eq!(mp_cols_ok(d, MAX_COL_BLOCKS, FEW_COL_BLOCKS, COL_BLOCK_STEP), d == 0, "{d}");
        }
        assert!(crate::decisions::mp_pass_ok(8, 16, MAX_PASS_IDS).unwrap());
        assert!(!crate::decisions::mp_pass_ok(8, 17, MAX_PASS_IDS).unwrap());
    }

    #[test]
    fn tier_batches_follows_the_tier_and_the_cap() {
        let mut spec = crate::engine::moe::tests::qwen36_moe_spec();
        spec.fp8_quantized = true;
        spec.fp8_weights = true;
        spec.moe_routed = true;

        // With 0 cache cap, every tier leaves batches enabled.
        for tier in [
            MoeCacheTier::Auto,
            MoeCacheTier::Hot,
            MoeCacheTier::Packed,
            MoeCacheTier::PackedSlots,
            MoeCacheTier::Slots,
        ] {
            assert!(tier_batches(&spec, tier, 0), "{tier:?}");
        }

        // Exact batched pass sizing pinned here, while the decision crate enforces the coverage bound.
        for (lanes, rows, want) in [(0, 1, 1), (1, 1, 1), (4, 1, 4), (1, 8, 8), (4, 8, 32)] {
            assert_eq!(crate::decisions::mp_batched_pass(lanes, rows), Some(want));
        }

        // On-card tiers batch; host-spilled tiers do not.
        let large_mb = 40 * 1024; // 40 GiB easily holds all-packed Qwen3.6-35B-A3B
        for tier in [MoeCacheTier::Hot, MoeCacheTier::Packed] {
            assert!(tier_batches(&spec, tier, large_mb), "{tier:?}");
        }
        for tier in [MoeCacheTier::Slots, MoeCacheTier::PackedSlots] {
            assert!(!tier_batches(&spec, tier, large_mb), "{tier:?}");
        }
        // Auto batches when PackPlan fits on card, falls back to 1-lane slots when too small or unquantized.
        assert!(tier_batches(&spec, MoeCacheTier::Auto, large_mb));
        assert!(!tier_batches(&spec, MoeCacheTier::Auto, 8 * 1024));
        let mut bf16_spec = spec.clone();
        bf16_spec.fp8_quantized = false;
        assert!(!tier_batches(&bf16_spec, MoeCacheTier::Auto, large_mb));
    }
}

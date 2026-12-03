//! The packed expert tier of a routed MoE trunk (`--moe-cache-mb`): under a cap on the HBM of the
//! routed expert tensors, some layers keep their experts as the FP8 checkpoint holds them (one
//! byte per weight and a BF16 scale per block of 128 x 128) instead of as BF16 matrices. Every
//! expert stays on the card.
//!
//! - **The plan** (`verified/moe_pack.bend`, `mp_plan`): the last layers are packed, none when
//!   everything fits in BF16, and the layout never takes more than the cap.
//! - **A decode pass** of a packed layer numbers the experts its rows route to
//!   (`gaudium_moe_pack_ids`), expands each of them once into BF16 scratch matrices
//!   (`gaudium_moe_expand`) and runs the expert-select node on those (`engine/moe.rs`). Nothing
//!   leaves the card: no copy from the host, no wait, no state between steps.
//! - **The prefill** expands a packed layer whole into the staging tensors (`MS_EW12`, `MS_EW3`,
//!   one layer's worth) and runs the layer's routed-experts recipe on them; a super-tile does it
//!   once for all its tiles (`engine/moe_rt.rs`).
//!
//! The expansion is the load-time one bit for bit (`code x scale`, rounded once to BF16; a zero
//! weight is +0 whatever its code's sign), so where an expert is kept never changes what is
//! computed. The slot cache (`engine/moe_slots.rs`) is the tier below this one: it keeps experts
//! in host memory, for caps that not even the packed layout fits.

use crate::engine::qwen3::{MoeCacheTier, Qwen3Config};
use crate::model_spec::ModelSpec;
use crate::verified::{
    mp_bytes, mp_cols_ok, mp_expert_bf16, mp_expert_packed, mp_layer_packed, mp_layers, mp_pass_ok, mp_plan, mp_stage_count,
    MpPlan,
};

/// Scale vectors the expansion kernel keeps per row (`MAXB` of `moe_expand_gaudi2.c`).
pub const MAX_COL_BLOCKS: u64 = 32;
/// Block counts the expansion kernel's loops are unrolled for: this one, or a multiple of the next.
pub const FEW_COL_BLOCKS: u64 = 4;
pub const COL_BLOCK_STEP: u64 = 8;
/// Assignments the numbering kernel's table holds (`MAXN` of `moe_pack_ids_gaudi2.c`).
pub const MAX_PASS_IDS: u64 = 128;
/// Kernels of the packed tier.
pub const PACK_ELFS: [&str; 2] = ["GAUDIUM_MOEEXPAND_ELF", "GAUDIUM_MOEPACKIDS_ELF"];
/// Name of the identity table the prefill's whole-layer expansion reads (i32 `{E}`).
pub const SRC_ALL: &str = "moe_src_all";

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
}

impl PackPlan {
    /// The packed layout for a cap of `budget` bytes: `Ok(None)` when every expert fits in BF16,
    /// an error that says what is missing when the tier cannot serve the cap.
    pub fn new(spec: &ModelSpec, budget: u64) -> Result<Option<Self>, String> {
        let (eb, pb) = expert_bytes(spec)?;
        let (n, ne) = (spec.n_layers, spec.n_experts);
        let plan = mp_plan(n, ne, eb, pb, budget).ok_or("moe cache: the expert sizes overflow")?;
        let p = Self { plan, n, ne, eb, pb };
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
        mp_bytes(self.n, self.ne, self.eb, self.pb, mp_layers(self.plan)).unwrap_or(u64::MAX)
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

/// How a load keeps the routed experts under its cap.
#[derive(Debug, Clone, Copy, Default)]
pub struct CachePlan {
    pub slots: Option<crate::engine::moe_slots::SlotPlan>,
    pub pack: Option<PackPlan>,
}

impl CachePlan {
    /// The cache form of the cap: the packed tier when it can serve the cap (it keeps every expert
    /// on the card), else the slot cache; `cfg.moe_cache_tier` names one of them. `rows` = rows of
    /// the widest decode pass.
    pub fn new(cfg: &Qwen3Config, spec: &ModelSpec, rows: u64, lanes: usize) -> Result<Self, String> {
        let budget = cfg.moe_cache_mb.saturating_mul(1 << 20);
        let packed = match cfg.moe_cache_tier {
            MoeCacheTier::Slots => Err("--moe-cache-tier slots".to_string()),
            MoeCacheTier::Auto | MoeCacheTier::Packed => PackPlan::new(spec, budget),
        };
        let why = match packed {
            Ok(pack) => return Ok(Self { slots: None, pack }),
            Err(why) if cfg.moe_cache_tier == MoeCacheTier::Packed => {
                return Err(format!("--moe-cache-tier packed: {why}"));
            }
            Err(why) => why,
        };
        if lanes > 1 {
            return Err(format!(
                "--moe-cache-mb with the slot cache serves one lane (the slot gates serve one step at a time), and the packed tier cannot serve this cap: {why}"
            ));
        }
        let host = match cfg.moe_cache_host_mb {
            0 => u64::MAX,
            mb => mb.saturating_mul(1 << 20),
        };
        let p = crate::engine::moe_slots::SlotPlan::new(spec, budget, host, rows)
            .map_err(|e| if cfg.moe_cache_tier == MoeCacheTier::Auto { format!("{e}; packed tier: {why}") } else { e })?;
        Ok(Self {
            slots: (p.plan != crate::verified::MsPlan::MsAll).then_some(p),
            pack: None,
        })
    }

    /// Writes the plan into the load's spec and names the kernels it adds.
    pub fn apply(&self, spec: &mut ModelSpec, elfs: &mut Vec<&'static str>) {
        if let Some(p) = &self.slots {
            spec.moe_slots = p.moe_slots();
            elfs.push("GAUDIUM_MOESGATE_ELF");
        }
        if let Some(p) = &self.pack {
            spec.moe_slots.pack = p.plan;
            elfs.extend_from_slice(&PACK_ELFS);
        }
    }

    /// One line for the log.
    pub fn describe(&self, spec: &ModelSpec) -> Option<String> {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        if let Some(p) = &self.slots {
            let (s, _) = spec.moe_slots.spill(spec.n_experts).unwrap_or((spec.n_experts, 0));
            return Some(format!(
                "moe cache: {} of {} layers keep {s} of {} experts on the card: {:.2} GiB of experts in HBM, {:.2} GiB in host memory (one pass needs {} experts)",
                p.spilled_layers().len(),
                spec.n_layers,
                spec.n_experts,
                gib(p.device_bytes()),
                gib(p.host_bytes()),
                p.need
            ));
        }
        self.pack.as_ref().map(|p| {
            format!(
                "moe cache: {} of {} layers keep their {} experts packed (FP8 codes, expanded as a pass routes to them): {:.2} GiB of experts in HBM",
                p.layers(),
                spec.n_layers,
                spec.n_experts,
                gib(p.device_bytes())
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn the_kernels_take_whole_blocks_only() {
        for d in [512, 1024, 2048, 4096] {
            assert!(mp_cols_ok(d, MAX_COL_BLOCKS, FEW_COL_BLOCKS, COL_BLOCK_STEP), "{d}");
        }
        for d in [0, 100, 256, 640, 1536 - 1, 8192] {
            assert_eq!(mp_cols_ok(d, MAX_COL_BLOCKS, FEW_COL_BLOCKS, COL_BLOCK_STEP), d == 0, "{d}");
        }
        assert!(crate::verified::mp_pass_ok(8, 16, MAX_PASS_IDS).unwrap());
        assert!(!crate::verified::mp_pass_ok(8, 17, MAX_PASS_IDS).unwrap());
    }
}

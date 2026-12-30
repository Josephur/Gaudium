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

use crate::engine::qwen3::{MoeCacheTier, Qwen3Config};
use crate::model_spec::ModelSpec;
use crate::decisions::{
    mp_bytes, mp_cache_batches, mp_code_budget, mp_cols_ok, mp_entries, mp_expert_bf16,
    mp_expert_packed, mp_expert_scales, mp_hot_bytes, mp_hot_plan, mp_layer_packed, mp_layers,
    mp_mat_codes, mp_pass_ok, mp_plan, mp_reserve, mp_reserve_ok, mp_slots_lanes_ok,
    mp_stage_count, MpHot, MpPlan, MpTier,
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
/// i32 elements of a layer's hot slot table (`<wpfx>HSTATE`): the slot of each expert, the expert
/// of each slot (both -1: none), the hand and the reference bits.
pub const HOT_STATE_ELEMS: u64 = 576;
/// Hot slots per packed layer a layout asks for before it packs no further layer (a layer fewer
/// in BF16 makes room for them). Measured; which experts are expanded decides no result.
const HOT_SLOTS_GOAL: u64 = 64;
/// Kernels of the hot slots.
pub const HOT_ELFS: [&str; 2] = ["GAUDIUM_MOEEXPANDD_ELF", "GAUDIUM_MOEHOT_ELF"];

/// The hot slot table of a load: no expert in any slot.
pub fn hot_state_init() -> Vec<u8> {
    (0..HOT_STATE_ELEMS as usize)
        .flat_map(|i| (if i < 512 { -1i32 } else { 0 }).to_le_bytes())
        .collect()
}

/// Kernels of the packed tier.
pub const PACK_ELFS: [&str; 3] = ["GAUDIUM_MOEEXPAND_ELF", "GAUDIUM_MOEEXPAND2_ELF", "GAUDIUM_MOEPACKIDS_ELF"];
/// The code tensors of one expert (`EQ12`, `EQ3`) and the BF16 ones it is expanded to.
pub fn code_bytes(spec: &ModelSpec) -> Result<(u64, u64), String> {
    let (h, f) = (spec.hidden, spec.moe_intermediate);
    f.checked_mul(2)
        .and_then(|f2| mp_mat_codes(h, f2))
        .zip(mp_mat_codes(f, h))
        .ok_or_else(|| "moe cache: the expert sizes overflow".into())
}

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
    /// Hot slots per packed layer and the rows of the widest pass they hold (`0, 0`: none).
    pub hot: u64,
    pub hot_rows: u64,
}

impl PackPlan {
    /// The layout with hot slots for passes of `rows` rows of `k` experts: the fewest packed layers, at least
    /// those of the plan, that leave the goal of slots, or every layer packed with the slots that
    /// are left. Unchanged when not even that holds one pass's experts.
    fn with_hot(self, k: u64, budget: u64, rows: u64) -> Self {
        let Some(need) = mp_entries(k, rows) else { return self };
        if mp_pass_ok(k, rows, MAX_PASS_IDS) != Some(true) {
            return self;
        }
        let plan = mp_hot_plan(self.n, self.ne, self.eb, self.pb, budget, need, MAX_HOT_TABLE, HOT_SLOTS_GOAL, self.layers());
        match plan {
            None => self,
            Some(MpHot::MpHot(lp, s)) => Self { plan: MpPlan::MpPacked(lp), hot: s, hot_rows: rows, ..self },
        }
    }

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

    /// The packed slots for a cap of `budget` bytes and `host` bytes of host memory: every layer
    /// packed, and the slot plan of the codes under what the cap leaves them.
    fn for_slots(
        spec: &ModelSpec,
        budget: u64,
        host: u64,
        rows: u64,
    ) -> Result<(Option<crate::engine::moe_slots::SlotPlan>, Self), String> {
        if let Some(why) = unfit(spec) {
            return Err(why);
        }
        let (eb, pb) = expert_bytes(spec)?;
        let (c12, c3) = code_bytes(spec)?;
        let (n, ne) = (spec.n_layers, spec.n_experts);
        let reserve = slots_reserve(spec)?;
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        if !mp_reserve_ok(budget, reserve) {
            return Err(format!(
                "{:.2} GiB does not hold one layer expanded and the experts' scales ({:.2} GiB)",
                gib(budget),
                gib(reserve)
            ));
        }
        // the slot plan sees only the codes' share of the cap: say where the rest went
        let s = crate::engine::moe_slots::SlotPlan::sized(
            spec,
            (c12, c3),
            mp_code_budget(budget, reserve),
            host,
            rows,
        )
        .map_err(|e| {
            format!(
                "{e} (the HBM figure is the codes' share: {:.2} GiB of the {:.2} GiB cap hold one layer expanded and every expert's scales)",
                gib(reserve),
                gib(budget)
            )
        })?;
        let spills = s.plan != crate::decisions::MsPlan::MsAll;
        let pack = Self {
            plan: MpPlan::MpPacked(n),
            n,
            ne,
            eb,
            pb,
            hot: 0,
            hot_rows: 0,
        };
        Ok((spills.then_some(s), pack))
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

/// HBM the packed slots keep beside the codes: one layer expanded and every expert's scales.
fn slots_reserve(spec: &ModelSpec) -> Result<u64, String> {
    let (eb, _) = expert_bytes(spec)?;
    let sc = mp_expert_scales(spec.hidden, spec.moe_intermediate).ok_or("the expert sizes overflow")?;
    mp_reserve(spec.n_layers, spec.n_experts, eb, sc).ok_or_else(|| "the expert sizes overflow".to_string())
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

impl CachePlan {
    /// The cache form of the cap: the first of packed, packed slots and BF16 slots that
    /// `cfg.moe_cache_tier` allows and that can serve it. `rows` = rows of the widest decode pass.
    pub fn new(cfg: &Qwen3Config, spec: &ModelSpec, rows: u64, lanes: usize) -> Result<Self, String> {
        use crate::engine::moe_slots::SlotPlan;
        let budget = cfg.moe_cache_mb.saturating_mul(1 << 20);
        let host = match cfg.moe_cache_host_mb {
            0 => u64::MAX,
            mb => mb.saturating_mul(1 << 20),
        };
        let tier = cfg.moe_cache_tier;
        // the forms the tier allows, best first; each refusal is kept for the message
        let mut why = Vec::new();
        let packed_only = matches!(tier, MoeCacheTier::Packed | MoeCacheTier::Hot);
        if tier == MoeCacheTier::Auto || packed_only {
            match PackPlan::new(spec, budget) {
                Ok(pack) => {
                    // every lane's rows may share one pass
                    let pass = crate::decisions::mp_batched_pass(lanes as u64, rows)
                        .ok_or_else(|| "moe cache: the batched pass rows overflow".to_string())?;
                    let hot = |p: PackPlan| if tier == MoeCacheTier::Packed { p } else { p.with_hot(spec.experts_per_tok, budget, pass) };
                    return Ok(Self { slots: None, pack: pack.map(hot) });
                }
                Err(e) => why.push(format!("packed: {e}")),
            }
        }
        if !packed_only && !mp_slots_lanes_ok(lanes as u64, to_mp_tier(tier), false) {
            why.push("slots serve one lane (the slot gates serve one step at a time)".into());
        } else if !packed_only {
            if matches!(tier, MoeCacheTier::Auto | MoeCacheTier::PackedSlots) {
                match PackPlan::for_slots(spec, budget, host, rows) {
                    Ok((s, pack)) => return Ok(Self { slots: s, pack: Some(pack) }),
                    Err(e) => why.push(format!("packed slots: {e}")),
                }
            }
            // BF16 slots: asked for, or for a checkpoint the packed forms cannot hold
            if tier == MoeCacheTier::Slots || (tier == MoeCacheTier::Auto && unfit(spec).is_some()) {
                match SlotPlan::new(spec, budget, host, rows) {
                    Ok(p) => {
                        return Ok(Self {
                            slots: (p.plan != crate::decisions::MsPlan::MsAll).then_some(p),
                            pack: None,
                        })
                    }
                    Err(e) => why.push(format!("slots: {e}")),
                }
            }
        }
        Err(format!("--moe-cache-mb {}: {}", cfg.moe_cache_mb, why.join("; ")))
    }

    /// Writes the plan into the load's spec and names the kernels it adds.
    pub fn apply(&self, spec: &mut ModelSpec, elfs: &mut Vec<&'static str>) {
        if let Some(p) = &self.slots {
            spec.moe_slots = p.moe_slots();
            elfs.push("GAUDIUM_MOESGATE_ELF");
        }
        if let Some(p) = &self.pack {
            spec.moe_slots.pack = p.plan; // beside the slots' plan when both are there
            elfs.extend_from_slice(&PACK_ELFS);
            (spec.moe_slots.hot, spec.moe_slots.hot_rows) = (p.hot, p.hot_rows);
            if p.hot > 0 {
                elfs.extend_from_slice(&HOT_ELFS);
            }
        }
    }

    /// The cache options this plan leaves without effect, one line each for the load log, so
    /// that none is dropped without a word: a host store cap when no expert is kept in host
    /// memory, and asked hot slots the cap leaves no room for (packed without them, as the help
    /// says).
    // TODO(proof #1217): an asked option the plan does not use always yields a line
    pub fn unused_asks(&self, cfg: &Qwen3Config) -> Vec<String> {
        let mut v = Vec::new();
        if cfg.moe_cache_host_mb > 0 && self.slots.is_none() {
            v.push(format!(
                "--moe-cache-host-mb {} has no effect: the chosen form keeps every routed expert on the card",
                cfg.moe_cache_host_mb
            ));
        }
        if cfg.moe_cache_tier == MoeCacheTier::Hot && self.slots.is_none() && self.pack.is_some_and(|p| p.hot == 0) {
            v.push(format!(
                "--moe-cache-tier hot: --moe-cache-mb {} leaves no room for one pass's hot slots; the layers run packed without them",
                cfg.moe_cache_mb
            ));
        }
        v
    }

    /// One line for the log.
    pub fn describe(&self, spec: &ModelSpec) -> Option<String> {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        if let Some(p) = &self.slots {
            let (s, _) = spec.moe_slots.spill(spec.n_experts).unwrap_or((spec.n_experts, 0));
            // packed slots: the codes' slots, plus one layer expanded and every expert's scales
            let reserve = if self.pack.is_some() { slots_reserve(spec).unwrap_or(0) } else { 0 };
            return Some(format!(
                "moe cache: {} of {} layers keep {s} of {} experts on the card{}: {:.2} GiB of experts in HBM, {:.2} GiB in host memory (one pass needs {} experts)",
                p.spilled_layers().len(),
                spec.n_layers,
                spec.n_experts,
                if self.pack.is_some() { " as FP8 codes" } else { "" },
                gib(p.device_bytes().saturating_add(reserve)),
                gib(p.host_bytes()),
                p.need
            ));
        }
        self.pack.as_ref().map(|p| {
            format!(
                "moe cache: {} of {} layers keep their {} experts packed (FP8 codes, expanded as a pass routes to them){}: {:.2} GiB of experts in HBM",
                p.layers(),
                spec.n_layers,
                spec.n_experts,
                if p.hot > 0 { format!(", {} of them expanded at a time", p.hot) } else { String::new() },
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
    fn options_a_plan_leaves_unused_are_named() {
        let pack = |hot| PackPlan { plan: MpPlan::MpPacked(N), n: N, ne: NE, eb: EB, pb: PB, hot, hot_rows: 0 };
        let mut cfg = Qwen3Config::new(std::path::PathBuf::new(), std::path::PathBuf::new());
        cfg.moe_cache_mb = 40 * 1024;
        let packed = CachePlan { slots: None, pack: Some(pack(0)) };
        assert!(packed.unused_asks(&cfg).is_empty());
        cfg.moe_cache_host_mb = 8192;
        let notes = packed.unused_asks(&cfg);
        assert_eq!(notes.len(), 1);
        assert!(notes[0].contains("--moe-cache-host-mb 8192"), "{notes:?}");
        cfg.moe_cache_host_mb = 0;
        cfg.moe_cache_tier = MoeCacheTier::Hot;
        assert!(packed.unused_asks(&cfg)[0].contains("no room"));
        let hot = CachePlan { slots: None, pack: Some(pack(64)) };
        assert!(hot.unused_asks(&cfg).is_empty());
        // nothing packed: no hot slots to miss
        assert!(CachePlan::default().unused_asks(&cfg).is_empty());
    }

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
    fn hot_slots_at_the_caps_the_card_runs() {
        let plan = |cap: u64, rows| {
            let p = PackPlan {
                plan: mp_plan(N, NE, EB, PB, cap * GIB).unwrap(),
                n: N,
                ne: NE,
                eb: EB,
                pb: PB,
                hot: 0,
                hot_rows: 0,
            };
            let h = p.with_hot(8, cap * GIB, rows);
            assert!(h.device_bytes() <= cap * GIB);
            assert!(h.hot == 0 || h.hot >= 8 * rows);
            (h.layers(), h.hot)
        };
        assert_eq!(plan(54, 4), (21, 67));
        assert_eq!(plan(45, 4), (40, 57));
        assert_eq!(plan(40, 4), (40, 36));
        // not one pass's experts: the plain layout, as small as it gets
        assert_eq!(plan(38, 4), (32, 0));
        assert_eq!(plan(38, 1), (40, 27));
        // a pass wider than the kernel's table
        assert_eq!(plan(54, 17), (11, 0));
        let init = hot_state_init();
        assert_eq!(init.len() as u64, 4 * HOT_STATE_ELEMS);
        assert!(init[..2048].iter().all(|&b| b == 0xff) && init[2048..].iter().all(|&b| b == 0));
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
    fn tier_batches_and_cache_plan_enforce_parallel_rules() {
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

        // CachePlan::new accepts Packed and Hot across parallel lanes; refuses host-spilled tiers at lanes > 1.
        let mut cfg = Qwen3Config::new(std::path::PathBuf::new(), std::path::PathBuf::new());
        cfg.moe_cache_mb = large_mb;
        cfg.moe_cache_tier = MoeCacheTier::Hot;
        let hot = CachePlan::new(&cfg, &spec, 1, 4).unwrap();
        assert!(hot.slots.is_none());
        let p = hot.pack.unwrap();
        assert!(p.hot >= spec.experts_per_tok * 4);
        assert_eq!(p.hot_rows, 4);

        // When batched rows * k > MAX_PASS_IDS (e.g. 4 rows * 8 lanes * 8 experts = 256 > 128),
        // Hot gracefully falls back to plain Packed (hot = 0) instead of failing or overflowing table.
        let wide_hot = CachePlan::new(&cfg, &spec, 4, 8).unwrap();
        assert!(wide_hot.slots.is_none());
        assert_eq!(wide_hot.pack.unwrap().hot, 0);

        cfg.moe_cache_tier = MoeCacheTier::Packed;
        let packed = CachePlan::new(&cfg, &spec, 4, 4).unwrap();
        assert!(packed.slots.is_none());
        assert_eq!(packed.pack.unwrap().hot, 0);

        for tier in [MoeCacheTier::Slots, MoeCacheTier::PackedSlots] {
            cfg.moe_cache_tier = tier;
            let err = CachePlan::new(&cfg, &spec, 1, 4).unwrap_err();
            assert!(err.contains("slots serve one lane"), "{tier:?}: {err}");
            assert!(CachePlan::new(&cfg, &spec, 1, 1).is_ok(), "{tier:?}");
        }

        // Auto falling back past an un-fitting packed plan also refuses >1 lanes and allows 1 lane.
        cfg.moe_cache_mb = 8 * 1024;
        cfg.moe_cache_tier = MoeCacheTier::Auto;
        let err = CachePlan::new(&cfg, &spec, 1, 4).unwrap_err();
        assert!(err.contains("slots serve one lane"), "Auto fallback: {err}");
        assert!(CachePlan::new(&cfg, &spec, 1, 1).is_ok(), "Auto fallback");
    }
}

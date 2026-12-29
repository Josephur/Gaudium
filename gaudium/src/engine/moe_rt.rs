//! Routed-MoE prefill runtime of `Qwen3Engine` (a child module of `engine::qwen3`, so it reads the
//! engine's private recipe maps and scratch tables without widening them).
//!
//! In the routed form a prefill tile runs, per layer, the layer's own recipe (attention or Gated
//! DeltaNet, post-attention norm, router, gated shared expert) and then ONE generic
//! routed-experts recipe (`engine::moe::build_prefill_routed_graph`): the vendor expert-select
//! node over the tile's rows and the layer tail. Keeping the expert-select node out of the layer
//! recipes matters on Gaudi 2 because that node is expensive to compile (it expands into one
//! weight multiplexer pair per row and routed expert) and the attention layer recipe exists once
//! per KV chunk count: a 262,144-token context has 64 of those and one routed-experts recipe.
//!
//! The recipe is built for a few padded row counts (`engine::moe::routed_prefill_rows`), so a new
//! prompt-tail length compiles nothing. Rows past the tile hold whatever an earlier launch left in
//! the layer scratch; their results are written past the tile's rows of the output buffer. They
//! need not be finite and nothing may read them: the next layer does not, and the drafter's tap
//! buffers have them zeroed (`spec::zero_padded_taps`).

use super::*;
use crate::engine::moe;
use crate::engine::moe_pack::packs;

/// Routed-experts prefill recipes by padded row count. Empty and inert unless the engine runs
/// the routed MoE form.
#[derive(Default)]
pub(super) struct RoutedPrefill {
    recipes: HashMap<u64, CompiledRecipe>,
    /// The staged form of the spilled layers (`engine/moe_slots.rs`), by padded row count;
    /// empty when every expert is on the card.
    staged: HashMap<u64, CompiledRecipe>,
    /// The super-tile form of the spilled layers (every expert in no slot staged, ids turned
    /// into indices on the card), for the full tile only: `(rows, recipe)`.
    staged_all: Option<(u64, CompiledRecipe)>,
    /// The whole-layer expansion of a packed layer (`engine/moe_pack.rs`).
    expand_all: Option<CompiledRecipe>,
    /// The whole-layer expansion of a layer of packed slots: its slots and the staged codes.
    expand_slots: Option<CompiledRecipe>,
    /// Whole-layer expansion recipes for mixed-precision AutoRound layers, keyed by `(ew12, ew3)`
    /// `(bits, group_size, sym)` pair (`engine/moe_autoround.rs`).
    expand_ar: HashMap<
        (crate::engine::moe_autoround::ArMatSpec, crate::engine::moe_autoround::ArMatSpec),
        CompiledRecipe,
    >,
    /// Buffers of the super-tile prefill (`None`: the load does not spill).
    max_ws: u64,
}

/// Full tiles a super-tile prefill runs layer by layer.
pub(super) const SUPER_TILES: u64 = 16;
/// Bytes of one tile's cursor in the super-tile cursor buffer.
const SUPER_CURSOR_BYTES: u64 = 256;

/// Device buffers of the super-tile prefill: every buffer holds [`SUPER_TILES`] tiles' parts
/// laid end to end (`verified/moe_super.bend`), the prefill tables one part per spilled layer.
/// Names and bytes of the super-tile prefill buffers of a load that spills or packs experts, for
/// tiles of at most `tile` rows (`n_spilled` spilled layers); empty otherwise.
pub(super) fn super_specs(spec: &ModelSpec, tile: u64, n_spilled: u64) -> Result<Vec<(String, u64)>, String> {
    if !(spec.is_moe() && spec.moe_routed)
        || !(spills(spec) || packs(spec) || spec.autoround_plan.is_some())
        || tile == 0
    {
        return Ok(Vec::new());
    }
    let buf = |name: &str, parts: u64, rows: u64, width: u64| {
        crate::verified::msp_bytes(parts, rows, width)
            .map(|b| (name.to_string(), b))
            .ok_or_else(|| format!("super-tile prefill buffer {name} of {parts} parts of {rows} x {width} bytes overflows"))
    };
    let (hid, ek, ne) = (spec.hidden, spec.experts_per_tok, spec.n_experts);
    let mut v = Vec::new();
    for name in ["msp_x0", "msp_x1", "msp_h2", "msp_x2", "msp_mo"] {
        v.push(buf(name, SUPER_TILES, tile, hid * 2)?);
    }
    v.push(buf("msp_rid", SUPER_TILES, tile, ek * 4)?);
    v.push(buf("msp_rwb", SUPER_TILES, tile, ek * 2)?);
    v.push(buf("msp_ids", SUPER_TILES, tile, 4)?);
    v.push(buf("msp_cur", SUPER_TILES, 1, SUPER_CURSOR_BYTES)?);
    if spills(spec) {
        v.push(buf("msp_ptab", n_spilled.max(1), 1, ne * 4)?);
        v.push(("msp_pblk".to_string(), moe::prefill_table_block_elems(spec, tile) * 4));
    }
    Ok(v)
}

/// Whether the load spills experts.
fn spills(spec: &ModelSpec) -> bool {
    spec.moe_slots.spill(spec.n_experts).is_some()
}

/// Whether the spilled layers' prefill runs the staged recipes (BF16 slots): a layer of packed
/// slots is expanded whole instead and runs the plain recipe.
fn staged_form(spec: &ModelSpec) -> bool {
    spills(spec) && !packs(spec)
}

/// Address of spilled layer `l`'s prefill table in the tables at `base`.
impl RoutedPrefill {
    pub(super) fn max_ws(&self) -> u64 {
        self.max_ws
    }

    /// Before the HBM plan: compiles the recipe of the full prefill tile (the widest one, whose
    /// workspace bounds every narrower one's).
    pub(super) fn prepare(
        spec: &ModelSpec,
        prefill_tile: u64,
        elf_hashes: &[(String, String)],
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        verbose: bool,
    ) -> Result<Self, String> {
        if !(spec.is_moe() && spec.moe_routed) {
            return Ok(Self::default());
        }
        let mut rt = Self::default();
        let rows = moe::routed_prefill_rows(prefill_tile, prefill_tile);
        for stage in [false, true] {
            if stage && !staged_form(spec) {
                continue;
            }
            let t0 = Instant::now();
            let r = moe::build_prefill_routed_graph(spec, rows, stage)
                .compile(Arc::clone(api), cache, driver_version)
                .map_err(|e| format!("compile routed-experts prefill T={rows}: {e}"))?;
            if verbose {
                eprintln!(
                    "[gaudium] recipe {} cache_hit={} ws={:.2} MiB ({:.2}s)",
                    r.name,
                    r.from_cache,
                    r.ws_size as f64 / (1024.0 * 1024.0),
                    t0.elapsed().as_secs_f64()
                );
            }
            rt.max_ws = rt.max_ws.max(r.ws_size);
            if stage {
                rt.staged.insert(rows, r);
            } else {
                rt.recipes.insert(rows, r);
            }
        }
        if staged_form(spec) {
            let t0 = Instant::now();
            let r = moe::build_prefill_routed_all_graph(spec, prefill_tile, elf_hashes)
                .compile(Arc::clone(api), cache, driver_version)
                .map_err(|e| format!("compile super-tile routed-experts prefill T={prefill_tile}: {e}"))?;
            if verbose {
                eprintln!(
                    "[gaudium] recipe {} cache_hit={} ws={:.2} MiB ({:.2}s)",
                    r.name,
                    r.from_cache,
                    r.ws_size as f64 / (1024.0 * 1024.0),
                    t0.elapsed().as_secs_f64()
                );
            }
            rt.max_ws = rt.max_ws.max(r.ws_size);
            rt.staged_all = Some((prefill_tile, r));
        }
        if packs(spec) {
            let sp = spec.moe_slots.spill(spec.n_experts);
            // the layers that hold every expert, and the ones that hold slots
            let holds_all = |l| spec.moe_slots.layer_slots(l, spec.n_layers, spec.n_experts) == spec.n_experts;
            let all = (0..spec.n_layers).any(holds_all);
            for slots in [(sp.is_none() || all).then_some(None), sp.map(Some)].into_iter().flatten() {
                let r = moe::build_expand_all_graph(spec, slots, elf_hashes)
                    .compile(Arc::clone(api), cache, driver_version)
                    .map_err(|e| format!("compile whole-layer expert expansion: {e}"))?;
                rt.max_ws = rt.max_ws.max(r.ws_size);
                if slots.is_some() {
                    rt.expand_slots = Some(r);
                } else {
                    rt.expand_all = Some(r);
                }
            }
        }
        if let Some(ar) = &spec.autoround_plan {
            for pair in crate::engine::moe_autoround::unique_layer_pairs(ar) {
                let t0 = Instant::now();
                let r = moe::build_expand_all_ar_graph(spec, pair, elf_hashes)
                    .compile(Arc::clone(api), cache, driver_version)
                    .map_err(|e| format!("compile AutoRound whole-layer expansion: {e}"))?;
                if verbose {
                    eprintln!(
                        "[gaudium] recipe {} cache_hit={} ws={:.2} MiB ({:.2}s)",
                        r.name,
                        r.from_cache,
                        r.ws_size as f64 / (1024.0 * 1024.0),
                        t0.elapsed().as_secs_f64()
                    );
                }
                rt.max_ws = rt.max_ws.max(r.ws_size);
                rt.expand_ar.insert(pair, r);
            }
        }
        Ok(rt)
    }

}

/// `--build-cache`: compiles into the recipe cache the routed-experts recipe of every padded row
/// count the tiles of `widths` launch (`moe::routed_prefill_rows`), so a prompt's last tile
/// finds it there. Returns how many it compiled (the others were in the cache). No-op unless the
/// load runs the routed MoE form.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_widths(
    spec: &ModelSpec,
    prefill_tile: u64,
    widths: &std::collections::BTreeSet<u64>,
    api: &Arc<SynapseApi>,
    cache: &RecipeCache,
    driver_version: &str,
    verbose: bool,
) -> Result<u64, String> {
    if !(spec.is_moe() && spec.moe_routed) {
        return Ok(0);
    }
    let rows: std::collections::BTreeSet<u64> = widths
        .iter()
        .map(|&w| moe::routed_prefill_rows(w, prefill_tile))
        .collect();
    let mut compiled = 0u64;
    for &t in &rows {
        for stage in [false, true] {
            if stage && !staged_form(spec) {
                continue;
            }
            let r = moe::build_prefill_routed_graph(spec, t, stage)
                .compile(Arc::clone(api), cache, driver_version)
                .map_err(|e| format!("compile routed-experts prefill T={t}: {e}"))?;
            compiled += u64::from(!r.from_cache);
            if verbose || !r.from_cache {
                eprintln!(
                    "[gaudium] recipe {} cache_hit={} ws={:.2} MiB",
                    r.name,
                    r.from_cache,
                    r.ws_size as f64 / (1024.0 * 1024.0)
                );
            }
        }
    }
    Ok(compiled)
}

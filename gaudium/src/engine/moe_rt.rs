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

/// Routed-experts prefill recipes by padded row count. Empty and inert unless the engine runs
/// the routed MoE form.
#[derive(Default)]
pub(super) struct RoutedPrefill {
    on: bool,
    recipes: HashMap<u64, CompiledRecipe>,
    /// The staged form of the spilled layers (`engine/moe_slots.rs`), by padded row count;
    /// empty when every expert is on the card.
    staged: HashMap<u64, CompiledRecipe>,
    max_ws: u64,
}

/// Whether the load spills experts: the spilled layers' prefill runs the staged recipe.
fn spills(spec: &ModelSpec) -> bool {
    spec.moe_slots.spill(spec.n_experts).is_some()
}

impl RoutedPrefill {
    pub(super) fn max_ws(&self) -> u64 {
        self.max_ws
    }

    /// Before the HBM plan: compiles the recipe of the full prefill tile (the widest one, whose
    /// workspace bounds every narrower one's).
    pub(super) fn prepare(
        spec: &ModelSpec,
        prefill_tile: u64,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        verbose: bool,
    ) -> Result<Self, String> {
        if !(spec.is_moe() && spec.moe_routed) {
            return Ok(Self::default());
        }
        let mut rt = Self {
            on: true,
            ..Self::default()
        };
        let rows = moe::routed_prefill_rows(prefill_tile, prefill_tile);
        for stage in [false, true] {
            if stage && !spills(spec) {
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
        Ok(rt)
    }

    /// After the allocation seal: binds the workspace and zeroes the layer scratch rows the
    /// padded recipes read beyond a short tile.
    pub(super) fn finish(
        &mut self,
        dev: &HpuDevice,
        spec: &ModelSpec,
        prefill_tile: u64,
        scratch: [&BTreeMap<String, u64>; 2],
        stage_zero: &PinnedBuf,
    ) -> Result<(), String> {
        if !self.on {
            return Ok(());
        }
        for r in self.recipes.values_mut().chain(self.staged.values_mut()) {
            r.bind_shared_workspace(dev)
                .map_err(|e| format!("bind {} ws: {e}", r.name))?;
        }
        let hid = spec.hidden;
        let ek = spec.experts_per_tok;
        for map in scratch {
            for (_, src) in moe::ROUTED_PREFILL_INPUTS {
                let Some(&addr) = map.get(src) else {
                    continue; // a model without this layer kind
                };
                let row_bytes = match src {
                    "L_rid" => ek * 4,
                    "L_rwb" => ek * 2,
                    _ => hid * 2,
                };
                dev.zero_hbm_chunked(addr, row_bytes * prefill_tile, stage_zero)
                    .map_err(|e| format!("zero routed prefill scratch {src}: {e}"))?;
            }
        }
        Ok(())
    }
}

/// Makes the routed-experts recipe of a tile of `tile_len` rows launchable (compiled into the
/// shared workspace on first use of its padded row count). No-op unless the engine runs the
/// routed MoE form.
pub(super) fn ensure(eng: &mut Qwen3Engine, tile_len: u64) -> Result<(), String> {
    if !eng.moe_rx.on {
        return Ok(());
    }
    let rows = moe::routed_prefill_rows(tile_len, eng.prefill_tile);
    for stage in [false, true] {
        if stage && !spills(&eng.spec) {
            continue;
        }
        let have = if stage {
            &eng.moe_rx.staged
        } else {
            &eng.moe_rx.recipes
        };
        if have.contains_key(&rows) {
            continue;
        }
        let mut r = moe::build_prefill_routed_graph(&eng.spec, rows, stage)
            .compile(Arc::clone(eng.dev.api()), &eng.cache, &eng.driver_version)
            .map_err(|e| format!("compile routed-experts prefill T={rows}: {e}"))?;
        r.bind_shared_workspace(&eng.dev)
            .map_err(|e| format!("bind routed-experts prefill T={rows} ws: {e}"))?;
        if stage {
            eng.moe_rx.staged.insert(rows, r);
        } else {
            eng.moe_rx.recipes.insert(rows, r);
        }
    }
    Ok(())
}

impl RoutedPrefill {
    /// Rows of a layer output buffer that hold no defined row after a tile of `tile_len` rows end
    /// here: with routed experts the recipe of a short tile also writes padded rows, computed from
    /// whatever the layer scratch held (they need not be finite), up to a whole tile when an
    /// earlier tile failed on the way.
    pub(super) fn rows_written(&self, tile_len: u64, prefill_tile: u64) -> u64 {
        if self.on {
            prefill_tile
        } else {
            tile_len
        }
    }

    /// After layer `l`'s prefill recipe of a tile: the layer's routed experts and tail, written
    /// to `xout`. `scratch` = the scratch table of the layer's kind. No-op unless the engine runs
    /// the routed MoE form. A spilled layer (`slots`) first has its missing experts staged and
    /// its tile's ids rewritten to slot and staging indices (`engine/moe_slots.rs`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_layer(
        &self,
        dev: &HpuDevice,
        spec: &ModelSpec,
        slots: Option<&mut crate::engine::moe_slots::SlotRt>,
        scratch: &BTreeMap<String, u64>,
        weights_addr: &BTreeMap<String, u64>,
        prefill_tile: u64,
        l: usize,
        tile_len: u64,
        xout: u64,
    ) -> Result<(), String> {
        if !self.on {
            return Ok(());
        }
        let rows = moe::routed_prefill_rows(tile_len, prefill_tile);
        // the padded rows' routing ids: whatever the scratch held, made valid expert ids
        if rows > tile_len {
            let &rid = scratch
                .get("L_rid")
                .ok_or("routed prefill: layer scratch has no 'L_rid'")?;
            let ek = spec.experts_per_tok;
            dev.zero_hbm_compute(rid + tile_len * ek * 4, (rows - tile_len) * ek * 4)
                .map_err(|e| format!("zero the padded routing rows: {e}"))?;
        }
        let spilled = spec
            .moe_slots
            .layer_slots(l as u64, spec.n_layers, spec.n_experts)
            < spec.n_experts;
        if spilled {
            let rt = slots.ok_or("routed prefill: a spilled layer without the slot runtime")?;
            let &rid = scratch
                .get("L_rid")
                .ok_or("routed prefill: layer scratch has no 'L_rid'")?;
            rt.stage_tile(dev, l, rid, spec.experts_per_tok, tile_len)?;
        }
        let recipe = if spilled { &self.staged } else { &self.recipes }
            .get(&rows)
            .ok_or_else(|| format!("routed-experts prefill recipe T={rows} was not prepared"))?;
        let mut pool = BTreeMap::new();
        for (name, src) in moe::ROUTED_PREFILL_INPUTS {
            let &addr = scratch
                .get(src)
                .ok_or_else(|| format!("routed prefill: layer scratch has no '{src}'"))?;
            pool.insert(name.to_string(), addr);
        }
        for key in ["EW12", "EW3"] {
            let real = format!("L{l}_{key}");
            let &addr = weights_addr
                .get(&real)
                .ok_or_else(|| format!("routed prefill: no stacked expert tensor '{real}'"))?;
            pool.insert(format!("L_{key}"), addr);
        }
        if spilled {
            for key in ["EW12", "EW3"] {
                let name = format!("{}{key}", moe::STAGE_PFX);
                let &addr = weights_addr
                    .get(&name)
                    .ok_or_else(|| format!("routed prefill: no staging tensor '{name}'"))?;
                pool.insert(name, addr);
            }
        }
        pool.insert("L_out".to_string(), xout);
        let bind = select_exact_bindings(recipe, &pool)?;
        recipe
            .launch_checked(dev, &bind)
            .map_err(|e| format!("launch routed experts of prefill layer {l} T={rows}: {e}"))
    }
}

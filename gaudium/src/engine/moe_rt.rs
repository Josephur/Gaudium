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
use crate::engine::moe_pack::{is_packed, packs};
use crate::vision::PromptLayout;

/// Routed-experts prefill recipes by padded row count. Empty and inert unless the engine runs
/// the routed MoE form.
#[derive(Default)]
pub(super) struct RoutedPrefill {
    on: bool,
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
    sup: Option<SuperBufs>,
    max_ws: u64,
}

/// Full tiles a super-tile prefill runs layer by layer (see [`run_super`]).
pub(super) const SUPER_TILES: u64 = 16;
/// Fewest full tiles a super-tile takes: below that the tile loop's staging of the routed
/// experts only is cheaper than staging every expert in no slot.
const SUPER_MIN_TILES: u64 = 2;
/// Bytes of one tile's cursor in the super-tile cursor buffer.
const SUPER_CURSOR_BYTES: u64 = 256;

/// Device buffers of the super-tile prefill: every buffer holds [`SUPER_TILES`] tiles' parts
/// laid end to end (`verified/moe_super.bend`), the prefill tables one part per spilled layer.
#[derive(Debug, Clone, Copy)]
struct SuperBufs {
    x: [u64; 2],
    h2: u64,
    x2: u64,
    mo: u64,
    rid: u64,
    rwb: u64,
    ids: u64,
    cur: u64,
    ptab: u64,
    pblk: u64,
    /// Rows of a tile the buffers were sized for.
    tile: u64,
}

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

/// Pinned host bytes of one super-tile's upload (ids of every tile, then their cursors, in parts
/// laid out as the device buffers); 0 for a load without super-tiles.
pub(super) fn super_host_bytes(spec: &ModelSpec, tile: u64) -> Result<u64, String> {
    Ok(super_specs(spec, tile, 1)?
        .iter()
        .filter(|(name, _)| name == "msp_ids" || name == "msp_cur")
        .map(|&(_, bytes)| bytes)
        .sum())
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
fn table_part(rt: &crate::engine::moe_slots::SlotRt, base: u64, l: usize, ne: u64) -> Result<u64, String> {
    let li = rt
        .layers()
        .iter()
        .position(|&x| x == l)
        .ok_or("routed prefill: layer not in the slot runtime")? as u64;
    crate::engine::moe_slots::prefill_table_at(base, li, rt.layers().len() as u64, ne)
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
        elf_hashes: &[(String, String)],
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

    /// After the activation arena is placed: the super-tile prefill buffers (see
    /// [`super_specs`]); a load without them runs the tile loop only.
    pub(super) fn set_super(&mut self, addr: &BTreeMap<String, u64>, tile: u64) {
        let get = |n: &str| addr.get(n).copied();
        self.sup = (|| {
            Some(SuperBufs {
                x: [get("msp_x0")?, get("msp_x1")?],
                h2: get("msp_h2")?,
                x2: get("msp_x2")?,
                mo: get("msp_mo")?,
                rid: get("msp_rid")?,
                rwb: get("msp_rwb")?,
                ids: get("msp_ids")?,
                cur: get("msp_cur")?,
                ptab: get("msp_ptab").unwrap_or(0),
                pblk: get("msp_pblk").unwrap_or(0),
                tile,
            })
        })()
        .filter(|_| {
            self.staged_all.is_some()
                || self.expand_all.is_some()
                || self.expand_slots.is_some()
                || !self.expand_ar.is_empty()
        });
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
        for r in self
            .recipes
            .values_mut()
            .chain(self.staged.values_mut())
            .chain(self.staged_all.iter_mut().map(|(_, r)| r))
            .chain(self.expand_all.iter_mut())
            .chain(self.expand_slots.iter_mut())
            .chain(self.expand_ar.values_mut())
        {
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
    // the super-tile form exists for the full tile only (the width may have settled below the
    // candidate it was prepared for)
    if tile_len == eng.prefill_tile
        && staged_form(&eng.spec)
        && eng.moe_rx.staged_all.as_ref().is_some_and(|(t, _)| *t != tile_len)
    {
        let mut r = moe::build_prefill_routed_all_graph(&eng.spec, tile_len, &eng.elf_hashes)
            .compile(Arc::clone(eng.dev.api()), &eng.cache, &eng.driver_version)
            .map_err(|e| format!("compile super-tile routed-experts prefill T={tile_len}: {e}"))?;
        r.bind_shared_workspace(&eng.dev)
            .map_err(|e| format!("bind super-tile routed-experts prefill T={tile_len} ws: {e}"))?;
        eng.moe_rx.staged_all = Some((tile_len, r));
    }
    let rows = moe::routed_prefill_rows(tile_len, eng.prefill_tile);
    for stage in [false, true] {
        if stage && !staged_form(&eng.spec) {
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

impl RoutedPrefill {
    /// End of the rows of a layer output buffer a tile of `tile_len` rows may leave undefined:
    /// rows `tile_len..` up to this end hold no defined row. With routed experts the recipe of a
    /// short tile also writes padded rows, computed from whatever the layer scratch held (they
    /// need not be finite), up to a whole tile; without them nothing past the tile is written.
    pub(super) fn undefined_end(&self, tile_len: u64, prefill_tile: u64) -> u64 {
        if self.on {
            prefill_tile
        } else {
            tile_len
        }
    }

    /// Expands packed layer `l` whole into the staging tensors (a launch on the compute stream:
    /// the layer launches after it read what it wrote, the ones before it what was there).
    /// `table`: the prefill table of a layer of packed slots, whose missing experts' codes are
    /// in the code staging tensors.
    fn expand_layer(&self, dev: &HpuDevice, weights_addr: &BTreeMap<String, u64>, l: usize, table: Option<u64>) -> Result<(), String> {
        let r = if table.is_some() { &self.expand_slots } else { &self.expand_all }
            .as_ref()
            .ok_or("routed prefill: a packed layer without its expansion recipe")?;
        let mut pool = BTreeMap::new();
        let mut put = |name: String, real: &str| -> Result<(), String> {
            let &addr = weights_addr
                .get(real)
                .ok_or_else(|| format!("routed prefill: no packed expert tensor '{real}'"))?;
            pool.insert(name, addr);
            Ok(())
        };
        for (key, codes, scales) in crate::engine::moe_pack::PACKED_KEYS {
            let stage = format!("{}{key}", moe::STAGE_PFX);
            put(stage.clone(), &stage)?;
            for k in [codes, scales] {
                put(format!("L_{k}"), &format!("L{l}_{k}"))?;
            }
            if table.is_some() {
                let stage = format!("{}{codes}", moe::STAGE_PFX);
                put(stage.clone(), &stage)?;
            }
        }
        put(
            crate::engine::moe_pack::SRC_ALL.to_string(),
            crate::engine::moe_pack::SRC_ALL,
        )?;
        if let Some(addr) = table {
            pool.insert("rx_ptab".to_string(), addr);
        }
        let bind = select_exact_bindings(r, &pool)?;
        r.launch_checked(dev, &bind)
            .map_err(|e| format!("launch the expansion of packed layer {l}: {e}"))
    }

    /// Expands mixed-precision AutoRound layer `l` whole into the BF16 staging tensors
    /// (`MS_EW12`, `MS_EW3`).
    fn expand_ar_layer(
        &self,
        dev: &HpuDevice,
        spec: &ModelSpec,
        weights_addr: &BTreeMap<String, u64>,
        l: usize,
    ) -> Result<(), String> {
        let pair = spec
            .autoround_plan
            .as_ref()
            .and_then(|p| p.layer(l))
            .ok_or_else(|| format!("routed prefill: layer {l} is not an AutoRound layer"))?;
        let r = self
            .expand_ar
            .get(&pair)
            .ok_or_else(|| format!("routed prefill: no AutoRound expansion recipe for layer {l}"))?;
        let mut pool = BTreeMap::new();
        let mut put = |name: String, real: &str| -> Result<(), String> {
            let &addr = weights_addr
                .get(real)
                .ok_or_else(|| format!("routed prefill: no AutoRound expert tensor '{real}'"))?;
            pool.insert(name, addr);
            Ok(())
        };
        for (key, codes, scales, zeros) in crate::engine::moe_autoround::AR_KEYS {
            let stage = format!("{}{key}", moe::STAGE_PFX);
            put(stage.clone(), &stage)?;
            for k in [codes, scales, zeros] {
                put(format!("L_{k}"), &format!("L{l}_{k}"))?;
            }
        }
        put(
            crate::engine::moe_pack::SRC_ALL.to_string(),
            crate::engine::moe_pack::SRC_ALL,
        )?;
        let bind = select_exact_bindings(r, &pool)?;
        r.launch_checked(dev, &bind)
            .map_err(|e| format!("launch the AutoRound expansion of layer {l}: {e}"))
    }

    /// Address of layer `l`'s stacked expert tensor `key` as the layer's routed-experts recipe
    /// reads it: its own, or the staging tensor of a packed or AutoRound layer.
    fn stacked_addr(spec: &ModelSpec, weights_addr: &BTreeMap<String, u64>, l: usize, key: &str) -> Result<u64, String> {
        let is_ar = spec
            .autoround_plan
            .as_ref()
            .is_some_and(|p| p.layer(l).is_some());
        let real = if is_packed(spec, l as u64) || is_ar {
            format!("{}{key}", moe::STAGE_PFX)
        } else {
            format!("L{l}_{key}")
        };
        weights_addr
            .get(&real)
            .copied()
            .ok_or_else(|| format!("routed prefill: no stacked expert tensor '{real}'"))
    }

    /// After layer `l`'s prefill recipe of a tile: the layer's routed experts and tail, written
    /// to `xout`. `scratch` = the scratch table of the layer's kind. No-op unless the engine runs
    /// the routed MoE form. A spilled layer (`slots`) first has its missing experts staged and
    /// its tile's ids rewritten to slot and staging indices (`engine/moe_slots.rs`); one of packed
    /// slots has them expanded whole instead, its ids kept.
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
        width: u64,
        xout: u64,
    ) -> Result<(), String> {
        if !self.on {
            return Ok(());
        }
        // `tile_len` prompt rows of a tile `width` rows wide (wider when its last rows are padded
        // past the prompt's end): the padded rows take the zeroed ids below and are left out of
        // the staging's expert counts, like the rows past the tile
        let rows = moe::routed_prefill_rows(width.max(tile_len), prefill_tile);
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
        let is_ar = spec
            .autoround_plan
            .as_ref()
            .is_some_and(|p| p.layer(l).is_some());
        let packed = is_packed(spec, l as u64);
        let mut table = None;
        if spilled {
            let rt = slots.ok_or("routed prefill: a spilled layer without the slot runtime")?;
            let &rid = scratch
                .get("L_rid")
                .ok_or("routed prefill: layer scratch has no 'L_rid'")?;
            if packed {
                let base = self.sup.ok_or("routed prefill: no prefill tables")?.ptab;
                rt.stage_routed(dev, l, base, rid, spec.experts_per_tok, rows)?;
                table = Some(table_part(rt, base, l, spec.n_experts)?);
            } else {
                rt.stage_tile(dev, l, rid, spec.experts_per_tok, tile_len)?;
            }
        }
        if is_ar {
            self.expand_ar_layer(dev, spec, weights_addr, l)?;
        } else if packed {
            self.expand_layer(dev, weights_addr, l, table)?;
        }
        let staged = spilled && !packed && !is_ar;
        let recipe = if staged { &self.staged } else { &self.recipes }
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
            pool.insert(format!("L_{key}"), Self::stacked_addr(spec, weights_addr, l, key)?);
        }
        if staged {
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

impl SuperBufs {
    /// Address of tile `t`'s part of `rows` rows of `width` bytes in the buffer at `base`,
    /// refused when the buffers have no room for it (`msp_room`).
    fn part(&self, base: u64, t: u64, rows: u64, width: u64) -> Result<u64, String> {
        crate::engine::moe_slots::super_part(base, t, SUPER_TILES, rows, self.tile, width)
    }

    /// Address of tile `t`'s cursor.
    fn cursor(&self, t: u64) -> Result<u64, String> {
        crate::engine::moe_slots::super_part(self.cur, t, SUPER_TILES, 1, 1, SUPER_CURSOR_BYTES)
    }
}

/// How a super-tile prefill ended.
pub(super) struct SuperEnd {
    /// Prompt position after the last finished super-tile.
    pub pos: usize,
    /// Full tiles finished.
    pub tiles: u64,
    /// The last finished tile's output rows (its part of the final layer's buffer).
    pub final_x: u64,
    pub cancelled: bool,
}

/// The prefill of a load that spills or packs experts, for prompts of at least
/// [`SUPER_MIN_TILES`] full tiles: up to [`SUPER_TILES`] full tiles at a time run layer by layer
/// instead of tile by tile. Per spilled layer, every expert in no slot is copied into the staging
/// tensors ONCE for all the super-tile's tiles (`SlotRt::stage_all`), while the card runs the
/// layer's attention or DeltaNet part of every tile; the layer's routed experts then run tile
/// after tile, their ids turned into slot or staging indices on the card through the layer's
/// prefill table (`build_prefill_routed_all_graph`). A packed layer is expanded ONCE into the same
/// staging tensors (`build_expand_all_graph`), one of packed slots from its slots and the staged
/// codes. The tile loop instead stages, per tile and
/// spilled layer, the experts the tile routes to, after reading its routing back: the copies
/// stall the card and the same experts cross PCIe once per tile.
///
/// The arithmetic is the tile loop's: every tile runs the same recipes on the same rows (the
/// layer recipes bound to the tile's parts of the super-tile buffers), so the rows of a tile
/// are bit for bit the tile loop's. `None` when the load keeps every expert in BF16, the prompt is short,
/// or a mode needs the tile loop (calibration, prefill profile, drafter taps, lanes).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_super(
    eng: &mut Qwen3Engine,
    prompt_ids: &[i32],
    start: usize,
    resume: usize,
    gdn_parity: &mut usize,
    vis_layout: Option<&PromptLayout>,
    is_cancelled: &dyn Fn() -> bool,
    pf_launch: &mut u64,
) -> Result<Option<SuperEnd>, String> {
    let tile = eng.prefill_tile;
    let n_layers = eng.spec.n_layers as usize;
    let Some(sb) = eng.moe_rx.sup else {
        return Ok(None);
    };
    let taps = eng.specdec.as_ref().is_some_and(|sd| {
        (0..n_layers).any(|l| sd.prefill_io(l, 1, 2) != (1, 2))
    });
    let ready = (eng.moe_slots.is_some()
        && (eng.moe_rx.staged_all.is_some() || eng.moe_rx.expand_slots.is_some())
        || eng.moe_rx.expand_all.is_some()
        || !eng.moe_rx.expand_ar.is_empty())
        && eng.calib.is_none()
        && !eng.pf.opts.profile
        && eng.lanes.is_none()
        && !taps
        && tile > 0;
    if !ready || ((prompt_ids.len().saturating_sub(start)) as u64) / tile.max(1) < SUPER_MIN_TILES {
        return Ok(None);
    }
    let has_gdn = !eng.gdn_state.is_empty();
    let row_bytes = eng.spec.hidden * 2;
    let ek = eng.spec.experts_per_tok;
    let ne = eng.spec.n_experts;
    let mut pos = start;
    let mut done_tiles = 0u64;
    let mut final_x = 0u64;
    let rx_done = eng
        .dev
        .create_event(false)
        .map_err(|e| format!("super-tile prefill: event: {e}"))?;
    let mut rx_pending = false;
    while ((prompt_ids.len() - pos) as u64) / tile >= SUPER_MIN_TILES {
        if is_cancelled() {
            return Ok(Some(SuperEnd {
                pos,
                tiles: done_tiles,
                final_x,
                cancelled: true,
            }));
        }
        let n_tiles = (((prompt_ids.len() - pos) as u64) / tile).min(SUPER_TILES);
        let t_super = prefill::now();
        // recipes of every tile (the last tiles of a long prompt read more cache chunks)
        let (p0s, maxc) = (pos as u64, eng.max_chunks);
        let nch_of = move |t: u64| (p0s + (t + 1) * tile).div_ceil(KV_CHUNK).clamp(1, maxc);
        eng.ensure_embed_recipe(tile)?;
        for t in 0..n_tiles {
            eng.ensure_attn_layer_recipe(tile, nch_of(t))?;
        }
        if has_gdn {
            eng.ensure_lin_layer_recipe(tile)?;
        }
        ensure(eng, tile)?;
        // every tile's ids and cursor in one synchronised upload
        let ids_bytes = (tile * 4) as usize;
        let host = SuperBufs { ids: 0, cur: crate::verified::msp_bytes(SUPER_TILES, sb.tile, 4).unwrap_or(u64::MAX), ..sb };
        let mut xfers = Vec::with_capacity(2 * n_tiles as usize);
        for t in 0..n_tiles {
            let p0 = pos + (t * tile) as usize;
            let at = host.part(host.ids, t, tile, 4)? as usize;
            for (b, id) in eng.stage_io.as_mut_slice()[at..at + ids_bytes].chunks_exact_mut(4).zip(&prompt_ids[p0..]) {
                b.copy_from_slice(&id.to_le_bytes());
            }
            xfers.push((at, ids_bytes, sb.part(sb.ids, t, tile, 4)?));
            let at = host.cursor(t)? as usize;
            eng.stage_prefill_cursor(at, p0, resume)?;
            xfers.push((at, 8, sb.cursor(t)?));
            // the tile's `pf_rows` pair beside its cursor: every row of a full tile is valid
            let ar = at + PF_ROWS_OFF as usize;
            stage_pf_rows(&mut eng.stage_io.as_mut_slice()[ar..ar + 8], tile)?;
            xfers.push((ar, 8, sb.cursor(t)? + PF_ROWS_OFF));
        }
        eng.dev
            .copy_h2d_pinned_batch_sync(&eng.stage_io, &xfers)
            .map_err(|e| format!("upload super-tile ids / cursors: {e}"))?;
        // embeddings of every tile, then the image rows the tiles hold
        for t in 0..n_tiles {
            let mut pool = BTreeMap::new();
            pool.insert("embed_table".to_string(), eng.weights_addr["embed_table"]);
            pool.insert("ids".to_string(), sb.part(sb.ids, t, tile, 4)?);
            let x0 = sb.part(sb.x[0], t, tile, row_bytes)?;
            pool.insert("x0".to_string(), x0);
            let r = &eng.embed_recipes[&tile];
            let bind = select_exact_bindings(r, &pool)?;
            prof_rt::before_prefill_launch(&mut eng.prof, &eng.dev, *pf_launch)?;
            *pf_launch += 1;
            r.launch_checked(&eng.dev, &bind)
                .map_err(|e| format!("launch super-tile embed: {e}"))?;
            if let Some(layout) = vis_layout {
                eng.vision_splice_tile(layout, pos + (t * tile) as usize, tile as usize, x0)?;
            }
        }
        for l in 0..n_layers {
            let (xin, xout) = (sb.x[l % 2], sb.x[(l + 1) % 2]);
            let attn = eng.spec.is_full_attention_layer(l);
            let spilled = eng.spec.moe_slots.layer_slots(l as u64, eng.spec.n_layers, ne) < ne;
            // the layer's own part of every tile, its routed-expert inputs kept per tile
            for t in 0..n_tiles {
                let tile_idx = (pos as u64) / tile + t;
                let mut pool = if attn {
                    eng.pf.attn_pool(tile, nch_of(t))
                } else {
                    eng.pf.lin_pool(tile)
                };
                pool.insert("x_in".to_string(), sb.part(xin, t, tile, row_bytes)?);
                pool.insert("L_out".to_string(), sb.part(xout, t, tile, row_bytes)?);
                for (name, base, width) in [
                    ("L_h2", sb.h2, row_bytes),
                    ("L_x2", sb.x2, row_bytes),
                    ("L_mo", sb.mo, row_bytes),
                    ("L_rid", sb.rid, ek * 4),
                    ("L_rwb", sb.rwb, ek * 2),
                ] {
                    pool.insert(name.to_string(), sb.part(base, t, tile, width)?);
                }
                if let Some(&ones) = eng.weights_addr.get("norm_ones") {
                    pool.insert("norm_ones".to_string(), ones);
                }
                let suffixes: &[&str] = if attn {
                    &["w_in", "w_post", "W_qg", "W_k", "W_v", "qn_w", "kn_w", "W_o", "W_gate", "W_up", "W_down"]
                } else {
                    &[
                        "w_in", "w_post", "W_qkvz", "W_ba", "conv_w", "conv_b", "A_log", "dt_bias", "norm_w",
                        "W_o", "W_gate", "W_up", "W_down",
                    ]
                };
                for suffix in suffixes {
                    pool.insert(format!("L_{suffix}"), eng.weights_addr[&format!("L{l}_{suffix}")]);
                }
                crate::engine::moe::bind_ext_layer_weights(&eng.weights_addr, l, &mut pool);
                let recipe = if attn {
                    pool.insert("cursor".to_string(), sb.cursor(t)?);
                    pool.insert("rope_c".to_string(), eng.weights_addr["rope_c"]);
                    pool.insert("rope_s".to_string(), eng.weights_addr["rope_s"]);
                    if let Some(&addr) = eng.pf.vshadows.get(&l) {
                        pool.insert("L_vnat8".to_string(), addr);
                    }
                    pool.insert("L_kcache".to_string(), eng.kv_addr[&format!("L{l}_kcache")].0);
                    pool.insert("L_vcache".to_string(), eng.kv_addr[&format!("L{l}_vcache")].0);
                    if let Some(&(a, _)) = eng.kv_addr.get(&format!("L{l}_vscale")) {
                        pool.insert("L_vscale".to_string(), a);
                    }
                    &eng.attn_layer_recipes[&(tile, nch_of(t))]
                } else {
                    let io = super_tile_state(
                        &eng.gdn_state[&l],
                        &eng.prefix_slots,
                        &eng.prefix_plan,
                        (tile, l),
                        tile_idx,
                        t,
                        *gdn_parity,
                    )?;
                    pool.insert("zero_slot".to_string(), eng.weights_addr["zero_slot"]);
                    pool.insert("pf_rows".to_string(), sb.cursor(t)? + PF_ROWS_OFF);
                    pool.insert("L_S_in".to_string(), io.s_in);
                    pool.insert("L_S_out".to_string(), io.s_out);
                    pool.insert("L_cs_in".to_string(), io.cs_in);
                    pool.insert("L_cs_out".to_string(), io.cs_out);
                    &eng.lin_layer_recipes[&tile]
                };
                let bind = select_exact_bindings(recipe, &pool)?;
                prof_rt::before_prefill_launch(&mut eng.prof, &eng.dev, *pf_launch)?;
                *pf_launch += 1;
                recipe
                    .launch_checked(&eng.dev, &bind)
                    .map_err(|e| format!("launch super-tile layer {l} tile {t}: {e}"))?;
            }
            // a spilled layer: every expert in no slot to the staging tensors and the layer's
            // prefill table, once the previous spilled layer's experts have been read
            let mut table = None;
            if spilled {
                if rx_pending {
                    rx_done
                        .synchronize()
                        .map_err(|e| format!("super-tile prefill: wait for the staged experts' readers: {e}"))?;
                }
                let rt = eng
                    .moe_slots
                    .as_mut()
                    .ok_or("super-tile prefill: a spilled layer without the slot runtime")?;
                rt.stage_all(&eng.dev, l, sb.ptab)?;
                table = Some(table_part(rt, sb.ptab, l, ne)?);
            }
            let is_ar = eng
                .spec
                .autoround_plan
                .as_ref()
                .is_some_and(|p| p.layer(l).is_some());
            let packed = is_packed(&eng.spec, l as u64);
            let rx = if spilled && !packed && !is_ar {
                eng.moe_rx
                    .staged_all
                    .as_ref()
                    .filter(|(t, _)| *t == tile)
                    .map(|(_, r)| r)
                    .ok_or("super-tile prefill: no super-tile recipe of the tile's width")?
            } else {
                eng.moe_rx
                    .recipes
                    .get(&tile)
                    .ok_or_else(|| format!("routed-experts prefill recipe T={tile} was not prepared"))?
            };
            if is_ar {
                eng.moe_rx
                    .expand_ar_layer(&eng.dev, &eng.spec, &eng.weights_addr, l)?;
            } else if packed {
                eng.moe_rx.expand_layer(&eng.dev, &eng.weights_addr, l, table)?;
            }
            // the staged codes have their one reader: the next layer's may be copied when it is done
            if spilled && packed {
                rx_done
                    .record_compute(&eng.dev)
                    .map_err(|e| format!("super-tile prefill: record: {e}"))?;
                rx_pending = true;
            }
            let mut pool = BTreeMap::new();
            for key in ["EW12", "EW3"] {
                pool.insert(
                    format!("L_{key}"),
                    RoutedPrefill::stacked_addr(&eng.spec, &eng.weights_addr, l, key)?,
                );
                pool.insert(
                    format!("{}{key}", moe::STAGE_PFX),
                    eng.weights_addr.get(&format!("{}{key}", moe::STAGE_PFX)).copied().unwrap_or(0),
                );
            }
            if let Some(ptab) = table.filter(|_| !packed) {
                pool.insert("rx_ptab".to_string(), ptab);
                pool.insert("rx_pblk".to_string(), sb.pblk);
                pool.insert(moe::GATE_CTL.to_string(), eng.weights_addr[moe::GATE_CTL]);
            }
            for t in 0..n_tiles {
                for (name, base, width) in [
                    ("rx_h2", sb.h2, row_bytes),
                    ("rx_x2", sb.x2, row_bytes),
                    ("rx_mo", sb.mo, row_bytes),
                    ("rx_rid", sb.rid, ek * 4),
                    ("rx_rwb", sb.rwb, ek * 2),
                ] {
                    pool.insert(name.to_string(), sb.part(base, t, tile, width)?);
                }
                pool.insert("L_out".to_string(), sb.part(xout, t, tile, row_bytes)?);
                let bind = select_exact_bindings(rx, &pool)?;
                rx.launch_checked(&eng.dev, &bind)
                    .map_err(|e| format!("launch super-tile routed experts of layer {l} tile {t}: {e}"))?;
            }
            if spilled && !packed {
                rx_done
                    .record_compute(&eng.dev)
                    .map_err(|e| format!("super-tile prefill: record: {e}"))?;
                rx_pending = true;
            }
        }
        // the drafter's context of every tile, from the tile's final rows and cursor
        let x_final = sb.x[n_layers % 2];
        if eng.specdec.is_some() {
            let keep = (eng.pf_x0, eng.pf_x1, eng.pf_cursor);
            let mut res = Ok(());
            for t in 0..n_tiles {
                // the drafter's pass reads ids the host writes into one buffer per pass: the
                // pass of the tile before must have read its own
                if t > 0 {
                    // SAFETY: the compute stream of this device.
                    unsafe { eng.dev.sync_stream(eng.dev.compute_stream()) }
                        .map_err(|e| format!("sync the drafter's super-tile context: {e}"))?;
                }
                let xf = sb.part(x_final, t, tile, row_bytes)?;
                eng.pf_x0 = xf;
                eng.pf_x1 = xf;
                eng.pf_cursor = sb.cursor(t)?;
                res = spec::prefill_tile_hook(eng, (pos as u64) + t * tile, tile);
                if res.is_err() {
                    break;
                }
            }
            (eng.pf_x0, eng.pf_x1, eng.pf_cursor) = keep;
            res?;
        }
        eng.pf.timers.submit_ms += prefill::ms_since(t_super);
        let t_wait = prefill::now();
        unsafe { eng.dev.sync_stream(eng.dev.compute_stream()) }
            .map_err(|e| format!("sync super-tile prefill at pos={pos}: {e}"))?;
        rx_pending = false;
        eng.pf.timers.wait_ms += prefill::ms_since(t_wait);
        eng.pf.timers.tiles += n_tiles;
        eng.pf.timers.launches += n_tiles * (2 * n_layers as u64 + 1);
        final_x = sb.part(x_final, n_tiles - 1, tile, row_bytes)?;
        for t in 0..n_tiles {
            let nch = nch_of(t);
            if has_gdn {
                *gdn_parity ^= 1;
            }
            pos += tile as usize;
            done_tiles += 1;
            ins_rt::prefill_rows(eng, pos as u64);
            eng.prefix
                .tiles_done(prompt_ids, &eng.prefix_images, pos as u64 / tile);
            let (spec, pf, max_ctx) = (&eng.spec, &eng.pf, eng.max_ctx);
            eng.live.prefill_tile(pos as u64, n_layers as u64 + 1, (tile << 16) | nch, || {
                let attn = (spec.n_full_attention_layers() > 0).then(|| pf.attn_graph(spec, tile, max_ctx, nch, &[]));
                let lin = has_gdn.then(|| pf.lin_graph(spec, tile, &[]));
                qwen3_traffic::prefill_tile_of(spec, tile, nch, attn.as_ref(), lin.as_ref())
            });
        }
    }
    Ok(Some(SuperEnd {
        pos,
        tiles: done_tiles,
        final_x,
        cancelled: false,
    }))
}

/// The state buffers of recurrent layer `l` (of tiles of `tile` rows) for tile `t` of a super
/// tile, which starts after `tile_idx - t` whole tiles with the ping-pong parity `parity0`
/// before it: the tile loop's binding of that tile (`prefix_cache::state_io` at its own index,
/// with the parity the tile loop has after `t` tiles), so every tile reads what the one before
/// it wrote, a kept position's slot included, and the state after the super tile is where the
/// next tile or decode reads it.
// TODO(rusty-bends-overhaul): a super tile's state chain is the tile loop's, tile by tile.
fn super_tile_state(
    st: &GdnLayerState,
    slots: &[prefix_cache::SlotAddrs],
    plan: &prefix_cache::Plan,
    (tile, l): (u64, usize),
    tile_idx: u64,
    t: u64,
    parity0: usize,
) -> Result<prefix_cache::StateIo, String> {
    prefix_cache::state_io(st, slots, plan, tile, l, tile_idx, (parity0 + t as usize) % 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_state_chain_runs_through_a_super_tile_and_its_kept_positions() {
        let st = GdnLayerState { s: [100, 200], s_bytes: 1, cs: [300, 400], cs_bytes: 1 };
        let slots: Vec<prefix_cache::SlotAddrs> =
            (0..3u64).map(|i| BTreeMap::from([(0usize, (1000 + i, 2000 + i))])).collect();
        const T: u64 = 512;
        // a resumed prefill: its first tile reads slot 1; kept positions after 5 and 6 tiles
        // (one inside the super tile, one at its end), a third after the next super tile
        let resumed = prefix_cache::Plan {
            resume: 2 * T,
            resume_slot: Some(1),
            captures: vec![(5, 0), (6, 2), (10, 1)],
            ..prefix_cache::Plan::default()
        };
        let cold = prefix_cache::Plan::default();
        for (plan, first) in [(&resumed, 2u64), (&cold, 0)] {
            for parity0 in [0usize, 1] {
                // the tile loop: one tile at a time, the parity flipping after each
                let mut parity = parity0;
                let mut lp = Vec::new();
                for idx in first..first + 7 {
                    lp.push(prefix_cache::state_io(&st, &slots, plan, T, 0, idx, parity).unwrap());
                    parity ^= 1;
                }
                // a super tile of 4 tiles, then one of 3 (the loop's parity after the first)
                let mut sup = Vec::new();
                for (start, n, p0) in [(first, 4u64, parity0), (first + 4, 3, parity0 ^ (4 % 2))] {
                    for t in 0..n {
                        let io = super_tile_state(&st, &slots, plan, (T, 0), start + t, t, p0);
                        sup.push(io.unwrap());
                    }
                }
                assert_eq!(sup, lp, "first {first} parity {parity0}");
                // every tile reads the state the tile before it wrote, across both super tiles
                for w in sup.windows(2) {
                    assert_eq!(
                        (w[1].s_in, w[1].cs_in),
                        (w[0].s_out, w[0].cs_out),
                        "first {first} parity {parity0}"
                    );
                }
                // the kept positions are written by the tile that ends there
                for &(tiles, slot) in &plan.captures {
                    let at = tiles.checked_sub(first + 1);
                    if let Some(io) = at.and_then(|i| sup.get(i as usize)) {
                        assert_eq!((io.s_out, io.cs_out), (1000 + slot as u64, 2000 + slot as u64));
                    }
                }
                // a resume reads its slot first
                if plan.resume_slot.is_some() {
                    assert_eq!(sup[0].s_in, 1001);
                }
                // decode after the last tile reads the ping-pong buffer the loop's parity names
                // (the last tile wrote no kept position)
                assert_eq!(sup[6].s_out, st.s[parity]);
            }
        }
    }

    #[test]
    fn super_host_bytes_are_the_ids_and_cursors_of_one_super_tile() {
        let mut spec = crate::engine::moe::tests::qwen36_moe_spec();
        spec.moe_routed = true;
        // nothing spilled or packed: no super-tiles, no pinned upload
        assert_eq!(super_host_bytes(&spec, 256).unwrap(), 0);
        spec.moe_slots.pack = crate::verified::MpPlan::MpPacked(spec.n_layers);
        for tile in [64u64, 256, 512] {
            let want = SUPER_TILES * tile * 4 + SUPER_TILES * SUPER_CURSOR_BYTES;
            assert_eq!(super_host_bytes(&spec, tile).unwrap(), want, "tile {tile}");
        }
        assert_eq!(super_host_bytes(&spec, 0).unwrap(), 0);
        // sizes past u64 are refused, not wrapped
        assert!(super_host_bytes(&spec, u64::MAX / 2).is_err());
    }
}

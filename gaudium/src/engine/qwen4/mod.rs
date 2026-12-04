//! Intel Gaudi 2 execution engine for the Qwen4-MoE architecture (`model_type: qwen4_moe`).
//!
//! The model: a four-stream hyper-connection residual `{S*H, T}`, gated DeltaNet linear-attention
//! layers with a sigmoid output gate, sparse full-attention layers (an indexer picks the KV
//! groups each query reads), an n-gram embedding (PLE) whose table stays in the checkpoint files
//! on the host, and a routed (or dense-masked) mixture of experts in every layer.
//!
//! Execution:
//! - **Prefill** runs the prompt in tiles of the power-of-two ladder ([`decompose_prefill_tiles`]).
//!   A tile is one embed launch, one stream-expand launch, then one launch per decoder layer of a
//!   generic per-layer recipe (`L_` names bound to layer `l`'s weights, caches and state), with a
//!   PLE launch before every PLE layer. The last prompt row goes through a one-row readout.
//! - **Decode** is one monolithic launch per token (every layer, the final mixer, the LM head and
//!   the argmax), prepared once for each of the two state parities.
//! - **Recurrent state** (the DeltaNet conv and recurrent state, the PLE conv state) lives in
//!   ping-pong pairs: a pass reads side `p` and writes side `1 - p`, and every layer flips once
//!   per pass, so one parity describes the whole model.
//! - **Device memory** is planned from the persistent tensors of every recipe before anything is
//!   allocated, checked against the card in the verified ledger, allocated in four arenas and
//!   sealed with the shared workspace.
//! - **PLE rows** are looked up on the host (positioned reads of the checkpoint shards) and copied
//!   in with the step's ids and cursor.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::core::budget::SequenceBudget;
use crate::core::hbm::HbmLedgerGuard;
use crate::engine::fp8_graph::WeightPrecision;
use crate::engine::fp8_pack::{cache_dir_of, ExtPacker};
use crate::engine::packer::WeightPacker;
use crate::engine::qwen3::KV_CHUNK;
use crate::engine::qwen4_ple::{find_ple_embedding_prefixes, PleConfig, PleContext, Qwen4Ple};
use crate::engine::{EngineConfig, GenEngine, GenParams, GenReport};
use crate::json::parse_json;
use crate::kernels::KernelEnv;
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::safetensors::SafetensorsStore;
use crate::sampler::{sample_row, SampleParams};
use crate::synapse::device::{CompileSession, HbmArena, HpuDevice, PinnedBuf};
use crate::synapse::ffi::SynapseApi;
use crate::synapse::graph::{CompiledRecipe, GraphBuilder, PreparedLaunch};
use crate::synapse::recipe_cache::RecipeCache;
use crate::verified::HbmCat;

pub mod graphs;
pub mod packer;
pub mod ref_twin;

use graphs::{
    build_q4_decode_step_graph, build_q4_embed_graph, build_q4_hc_expand_graph,
    build_q4_head_t1_graph, build_q4_prefill_gdn_layer_graph, build_q4_prefill_ple_graph,
    build_q4_prefill_qsa_layer_graph, hc_stream_width, qwen4_required_elfs, validated_ple_layers,
};
use packer::{is_q4_weight_or_table, Qwen4Packer};

/// Widest prefill tile.
pub const Q4_MAX_PREFILL_TILE: u64 = 64;
/// Prefill tile widths, widest first.
const Q4_TILE_LADDER: &[u64] = &[64, 32, 16, 8, 4, 1];
/// Floor of the shared recipe workspace, so tiles compiled after the seal fit in it.
const MIN_SHARED_WORKSPACE_BYTES: u64 = 512 * 1024 * 1024;
/// Pinned host buffer of the weight upload.
const STAGE_BUF_BYTES: usize = 64 * 1024 * 1024;
/// Pinned host buffer of the per-step inputs and outputs.
const STAGE_IO_BYTES: usize = 8 * 1024 * 1024;
/// HBM left free beside the plan.
const HBM_HEADROOM_BYTES: u64 = 512 * 1024 * 1024;
/// Offset alignment of the pieces of one batched host-to-device copy.
const IO_ALIGN: usize = 256;

fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

fn mib(b: u64) -> f64 {
    b as f64 / (1u64 << 20) as f64
}

/// Splits `n` prompt rows into ladder tiles no wider than `max_tile`, widest first.
pub fn decompose_prefill_tiles(mut n: u64, max_tile: u64) -> Vec<u64> {
    let mut out = Vec::new();
    let cap = max_tile.max(1);
    for &t in Q4_TILE_LADDER {
        if t > cap {
            continue;
        }
        while n >= t {
            out.push(t);
            n -= t;
        }
    }
    out
}

/// The ladder tile no wider than `requested` (at least 1) and [`Q4_MAX_PREFILL_TILE`].
fn ladder_tile(requested: u64) -> u64 {
    let want = requested.clamp(1, Q4_MAX_PREFILL_TILE);
    Q4_TILE_LADDER
        .iter()
        .copied()
        .find(|&t| t <= want)
        .unwrap_or(1)
}

// ------------------------------------------------------------------------------------------------
// Buffer naming
// ------------------------------------------------------------------------------------------------

/// `(layer, suffix)` of a per-layer name `L<layer>_<suffix>`.
fn split_layer(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix('L')?;
    let sep = rest.find('_')?;
    let digits = &rest[..sep];
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((digits.parse().ok()?, &rest[sep + 1..]))
}

/// Ping-pong state suffixes: `(input suffix, output suffix, pair suffix)`.
const STATE_PAIRS: [(&str, &str, &str); 3] = [
    ("cs_in", "cs_out", "cs"),
    ("S_in", "S_out", "S"),
    ("ps_in", "ps_out", "ps"),
];
/// Checkpoint outputs of the state kernels (written only by a speculative verify; a K = 0 pass
/// still binds one buffer per layer).
const STATE_CKPTS: [&str; 3] = ["cs_ckpt", "S_ckpt", "ps_ck"];
const KV_SUFFIXES: [&str; 4] = ["kcache", "vcache", "ikcache", "ibcache"];

/// Where a per-model buffer lives.
#[derive(Debug, Clone, PartialEq, Eq)]
enum BufKind {
    /// Packed from the checkpoint (or a built table) at load.
    Weight,
    /// A KV cache of one attention layer.
    Kv,
    /// One side of a layer's state pair `L<l>_<pair>`: side 0 is the pass input, side 1 its output.
    Pair { pair: String, side: usize },
    /// A layer's state checkpoint output.
    Ckpt,
    /// Activations and step inputs and outputs.
    Scratch,
}

fn classify(name: &str) -> BufKind {
    if is_q4_weight_or_table(name) {
        return BufKind::Weight;
    }
    if let Some((l, sfx)) = split_layer(name) {
        if KV_SUFFIXES.contains(&sfx) {
            return BufKind::Kv;
        }
        for (i, o, p) in STATE_PAIRS {
            if sfx == i || sfx == o {
                return BufKind::Pair {
                    pair: format!("L{l}_{p}"),
                    side: usize::from(sfx == o),
                };
            }
        }
        if STATE_CKPTS.contains(&sfx) {
            return BufKind::Ckpt;
        }
    }
    BufKind::Scratch
}

/// Which layers a generic per-layer prefill recipe serves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LayerSet {
    Linear,
    Full,
    Ple,
}

fn layers_of(spec: &ModelSpec, ple_layers: &[usize], set: LayerSet) -> Vec<usize> {
    (0..spec.n_layers as usize)
        .filter(|&l| match set {
            LayerSet::Linear => !spec.is_full_attention_layer(l),
            LayerSet::Full => spec.is_full_attention_layer(l),
            LayerSet::Ple => ple_layers.contains(&l),
        })
        .collect()
}

// ------------------------------------------------------------------------------------------------
// Memory plan
// ------------------------------------------------------------------------------------------------

/// Every persistent buffer of the model, by name, with its byte size.
#[derive(Debug, Default, Clone)]
struct Q4Plan {
    weights: BTreeMap<String, u64>,
    kv: BTreeMap<String, u64>,
    /// State pairs `L<l>_<pair>`: two buffers each.
    pairs: BTreeMap<String, u64>,
    ckpts: BTreeMap<String, u64>,
    scratch: BTreeMap<String, u64>,
}

fn grow(m: &mut BTreeMap<String, u64>, name: &str, bytes: u64) {
    let e = m.entry(name.to_owned()).or_insert(0);
    *e = (*e).max(bytes);
}

/// Names the prefill and readout recipes bind to something else at launch.
const LAUNCH_BOUND: [&str; 4] = ["R_last", "R_in", "R_out", "ple_emb"];

impl Q4Plan {
    fn add(&mut self, name: &str, bytes: u64) {
        match classify(name) {
            BufKind::Weight => grow(&mut self.weights, name, bytes),
            BufKind::Kv => grow(&mut self.kv, name, bytes),
            BufKind::Pair { pair, .. } => grow(&mut self.pairs, &pair, bytes),
            BufKind::Ckpt => grow(&mut self.ckpts, name, bytes),
            BufKind::Scratch => grow(&mut self.scratch, name, bytes),
        }
    }

    fn has(&self, name: &str) -> bool {
        match classify(name) {
            BufKind::Weight => self.weights.contains_key(name),
            BufKind::Kv => self.kv.contains_key(name),
            BufKind::Pair { pair, .. } => self.pairs.contains_key(&pair),
            BufKind::Ckpt => self.ckpts.contains_key(name),
            BufKind::Scratch => self.scratch.contains_key(name),
        }
    }

    /// Every persistent tensor of a whole-model recipe (per-layer names `L<l>_...`).
    fn add_model_graph(&mut self, gb: &GraphBuilder) {
        for (name, _, _, bytes) in gb.persistent_tensor_specs() {
            if name == "R_last" {
                continue;
            }
            self.add(&name, bytes);
        }
    }

    /// Every persistent tensor of a generic per-layer prefill recipe: an `L_<x>` name is the
    /// buffer `L<l>_<x>` of each layer `l` it serves when that is a weight, a cache or state, or
    /// when a whole-model recipe already has it; otherwise one shared `L_<x>` activation.
    fn add_layer_graph(&mut self, gb: &GraphBuilder, layers: &[usize]) {
        for (name, _, _, bytes) in gb.persistent_tensor_specs() {
            if LAUNCH_BOUND.contains(&name.as_str()) {
                continue;
            }
            let Some(sfx) = name.strip_prefix("L_") else {
                self.add(&name, bytes);
                continue;
            };
            let mut shared = false;
            for &l in layers {
                let per = format!("L{l}_{sfx}");
                if classify(&per) != BufKind::Scratch || self.has(&per) {
                    self.add(&per, bytes);
                } else {
                    shared = true;
                }
            }
            if shared {
                grow(&mut self.scratch, &name, bytes);
            }
        }
    }

    /// The plan of a model: its whole-model recipes `model` (decode step, readout), the prefill
    /// tile graphs `tile`, the prefill residual pair, and one row block of `prefill_tile` rows per
    /// PLE layer in `ple` (`(layers, row width)`): a tile's rows of every PLE layer are copied in
    /// together, before the tile's launches.
    fn build(
        spec: &ModelSpec,
        ple_layers: &[usize],
        ple: Option<(&[usize], u64)>,
        prefill_tile: u64,
        model: [&GraphBuilder; 2],
        tile: &TileGraphs,
    ) -> Self {
        let mut plan = Self::default();
        for gb in model {
            plan.add_model_graph(gb);
        }
        plan.add_model_graph(&tile.embed);
        plan.add_model_graph(&tile.hc_expand);
        plan.add_layer_graph(&tile.gdn, &layers_of(spec, ple_layers, LayerSet::Linear));
        plan.add_layer_graph(&tile.qsa, &layers_of(spec, ple_layers, LayerSet::Full));
        if let Some(g) = &tile.ple {
            plan.add_layer_graph(g, &layers_of(spec, ple_layers, LayerSet::Ple));
        }
        let r_tile = hc_stream_width(spec) * prefill_tile * 2;
        grow(&mut plan.scratch, "R_in", r_tile);
        grow(&mut plan.scratch, "R_out", r_tile);
        if let Some((layers, dim)) = ple {
            for &l in layers {
                grow(&mut plan.scratch, &format!("L{l}_ple_emb"), dim * prefill_tile * 2);
            }
        }
        plan
    }

    fn weights_bytes(&self, unit: &dyn Fn(u64) -> Result<u64, String>) -> Result<u64, String> {
        sum_planned(self.weights.values().copied(), unit)
    }

    fn kv_bytes(&self, unit: &dyn Fn(u64) -> Result<u64, String>) -> Result<u64, String> {
        sum_planned(self.kv.values().copied(), unit)
    }

    fn state_bytes(&self, unit: &dyn Fn(u64) -> Result<u64, String>) -> Result<u64, String> {
        let pairs = sum_planned(self.pairs.values().flat_map(|&b| [b, b]), unit)?;
        let ckpts = sum_planned(self.ckpts.values().copied(), unit)?;
        pairs
            .checked_add(ckpts)
            .ok_or_else(|| "state plan overflows u64".to_owned())
    }

    fn scratch_bytes(&self, unit: &dyn Fn(u64) -> Result<u64, String>) -> Result<u64, String> {
        sum_planned(self.scratch.values().copied(), unit)
    }
}

/// The arena bytes of buffers of `sizes` bytes, each rounded as [`planned_bytes`] rounds it.
fn sum_planned(
    sizes: impl Iterator<Item = u64>,
    unit: &dyn Fn(u64) -> Result<u64, String>,
) -> Result<u64, String> {
    let mut total = 0u64;
    for b in sizes {
        total = total
            .checked_add(unit(b)?)
            .ok_or_else(|| "memory plan overflows u64".to_owned())?;
    }
    Ok(total)
}

/// One buffer's share of its arena (`verified::ikh_buf_bytes`, in units of `ikh_buf_unit`).
fn planned_bytes(bytes: u64) -> Result<u64, String> {
    crate::verified::ikh_buf_bytes(bytes)
        .ok_or_else(|| format!("buffer of {bytes} bytes overflows u64 when rounded"))
}

fn suballoc(arena: &mut HbmArena, bytes: u64) -> Result<u64, String> {
    let (addr, _off) = arena
        .suballoc(planned_bytes(bytes)?, crate::verified::ikh_buf_unit())
        .map_err(|e| format!("arena suballoc: {e}"))?;
    Ok(addr)
}

// ------------------------------------------------------------------------------------------------
// Recipes
// ------------------------------------------------------------------------------------------------

/// The graphs of one prefill tile width.
struct TileGraphs {
    embed: GraphBuilder,
    hc_expand: GraphBuilder,
    ple: Option<GraphBuilder>,
    gdn: GraphBuilder,
    qsa: GraphBuilder,
}

impl TileGraphs {
    fn build(
        spec: &ModelSpec,
        t: u64,
        lmax: u64,
        nch: u64,
        has_ple: bool,
        elf_hashes: &[(String, String)],
    ) -> Self {
        Self {
            embed: build_q4_embed_graph(spec, t),
            hc_expand: build_q4_hc_expand_graph(spec, t),
            ple: has_ple.then(|| build_q4_prefill_ple_graph(spec, t, elf_hashes)),
            gdn: build_q4_prefill_gdn_layer_graph(spec, t, elf_hashes),
            qsa: build_q4_prefill_qsa_layer_graph(spec, t, lmax, nch, elf_hashes),
        }
    }

    fn compile(
        &self,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
    ) -> Result<TileRecipes, String> {
        let c = |gb: &GraphBuilder, what: &str| {
            gb.compile(Arc::clone(api), cache, driver_version)
                .map_err(|e| format!("compile qwen4 {what} recipe: {e}"))
        };
        Ok(TileRecipes {
            embed: c(&self.embed, "embed")?,
            hc_expand: c(&self.hc_expand, "stream expand")?,
            ple: self.ple.as_ref().map(|g| c(g, "PLE")).transpose()?,
            gdn: c(&self.gdn, "linear-attention layer")?,
            qsa: c(&self.qsa, "full-attention layer")?,
        })
    }
}

/// The compiled recipes of one prefill tile width.
struct TileRecipes {
    embed: CompiledRecipe,
    hc_expand: CompiledRecipe,
    ple: Option<CompiledRecipe>,
    gdn: CompiledRecipe,
    qsa: CompiledRecipe,
}

impl TileRecipes {
    fn all(&self) -> impl Iterator<Item = &CompiledRecipe> {
        [&self.embed, &self.hc_expand, &self.gdn, &self.qsa]
            .into_iter()
            .chain(self.ple.as_ref())
    }

    fn all_mut(&mut self) -> impl Iterator<Item = &mut CompiledRecipe> {
        [
            &mut self.embed,
            &mut self.hc_expand,
            &mut self.gdn,
            &mut self.qsa,
        ]
        .into_iter()
        .chain(self.ple.as_mut())
    }

    fn max_ws(&self) -> u64 {
        self.all().map(|r| r.ws_size).max().unwrap_or(0)
    }

    fn bind_ws(&mut self, dev: &HpuDevice) -> Result<(), String> {
        for r in self.all_mut() {
            r.bind_shared_workspace(dev)
                .map_err(|e| format!("bind workspace of {}: {e}", r.name))?;
        }
        Ok(())
    }
}

/// The host side of the n-gram embedding: one table per PLE layer.
struct HostPle {
    cfg: PleConfig,
    /// `(decoder layer, table)`, in layer order.
    tables: Vec<(usize, Qwen4Ple)>,
    dim: usize,
}

impl HostPle {
    fn open(
        dir: &Path,
        store: &SafetensorsStore,
        text_cfg: &crate::json::JsonValue,
        ple_layers: &[usize],
    ) -> Result<Option<Self>, String> {
        let Some(cfg) = PleConfig::from_text_config(text_cfg)? else {
            if ple_layers.is_empty() {
                return Ok(None);
            }
            return Err("the model names PLE layers but its config has no PLE settings".into());
        };
        let prefixes = find_ple_embedding_prefixes(store);
        let mut tables = Vec::with_capacity(ple_layers.len());
        for &l in ple_layers {
            let idx = cfg
                .ple_layer_index(l as u64)
                .ok_or_else(|| format!("layer {l} is not in ple_layer_ids"))?;
            let tag = format!("layers.{l}.");
            let prefix = prefixes
                .iter()
                .find(|p| p.contains(&tag))
                .ok_or_else(|| format!("no n-gram table for PLE layer {l} in the checkpoint"))?;
            tables.push((l, Qwen4Ple::open(dir, store, prefix, &cfg, idx)?));
        }
        let dim = cfg.ple_embed_dim as usize;
        Ok(Some(Self { cfg, tables, dim }))
    }
}

// ------------------------------------------------------------------------------------------------
// The engine
// ------------------------------------------------------------------------------------------------

/// Device addresses of the plan's buffers.
#[derive(Debug, Default)]
struct Addrs {
    weights: BTreeMap<String, u64>,
    kv: BTreeMap<String, u64>,
    pairs: BTreeMap<String, [u64; 2]>,
    /// Bytes of each buffer of a pair.
    pair_bytes: BTreeMap<String, u64>,
    ckpts: BTreeMap<String, u64>,
    scratch: BTreeMap<String, u64>,
}

impl Addrs {
    /// Addresses for every buffer of `plan`; `alloc(arena, bytes)` places one buffer in arena
    /// 0 (weights), 1 (caches), 2 (state) or 3 (activations).
    fn assign(
        plan: &Q4Plan,
        alloc: &mut dyn FnMut(usize, u64) -> Result<u64, String>,
    ) -> Result<Self, String> {
        let mut a = Self::default();
        for (name, &b) in &plan.weights {
            a.weights.insert(name.clone(), alloc(0, b)?);
        }
        for (name, &b) in &plan.kv {
            a.kv.insert(name.clone(), alloc(1, b)?);
        }
        for (name, &b) in &plan.pairs {
            let a0 = alloc(2, b)?;
            let a1 = alloc(2, b)?;
            a.pairs.insert(name.clone(), [a0, a1]);
            a.pair_bytes.insert(name.clone(), b);
        }
        for (name, &b) in &plan.ckpts {
            a.ckpts.insert(name.clone(), alloc(2, b)?);
        }
        for (name, &b) in &plan.scratch {
            a.scratch.insert(name.clone(), alloc(3, b)?);
        }
        Ok(a)
    }

    /// The address of `name` in a pass that reads state side `parity`.
    fn get(&self, name: &str, parity: usize) -> Option<u64> {
        match classify(name) {
            BufKind::Weight => self.weights.get(name).copied(),
            BufKind::Kv => self.kv.get(name).copied(),
            BufKind::Pair { pair, side } => self.pairs.get(&pair).map(|p| p[side ^ parity]),
            BufKind::Ckpt => self.ckpts.get(name).copied(),
            BufKind::Scratch => self.scratch.get(name).copied(),
        }
    }

    fn scratch(&self, name: &str) -> Result<u64, String> {
        self.scratch
            .get(name)
            .copied()
            .ok_or_else(|| format!("qwen4: no buffer '{name}' in the plan"))
    }

    /// Bindings of a whole-model recipe's tensors `names` at state parity `parity`.
    fn model_names<'a>(
        &self,
        label: &str,
        names: impl Iterator<Item = &'a str>,
        parity: usize,
    ) -> Result<BTreeMap<String, u64>, String> {
        let mut out = BTreeMap::new();
        for n in names {
            let a = self
                .get(n, parity)
                .ok_or_else(|| format!("recipe {label}: no buffer for tensor '{n}'"))?;
            out.insert(n.to_owned(), a);
        }
        Ok(out)
    }

    /// Bindings of a generic per-layer prefill recipe's tensors `names` for layer `l` at state
    /// parity `parity`; `fixed` binds the launch-bound names.
    fn layer_names<'a>(
        &self,
        label: &str,
        names: impl Iterator<Item = &'a str>,
        l: usize,
        parity: usize,
        fixed: &[(&str, u64)],
    ) -> Result<BTreeMap<String, u64>, String> {
        let mut out = BTreeMap::new();
        for n in names {
            let a = if let Some(&(_, a)) = fixed.iter().find(|(f, _)| *f == n) {
                Some(a)
            } else if let Some(sfx) = n.strip_prefix("L_") {
                self.get(&format!("L{l}_{sfx}"), parity)
                    .or_else(|| self.scratch.get(n).copied())
            } else {
                self.get(n, parity)
            };
            let a = a.ok_or_else(|| {
                format!("recipe {label} (layer {l}): no buffer for tensor '{n}'")
            })?;
            out.insert(n.to_owned(), a);
        }
        Ok(out)
    }

    fn model_bindings(
        &self,
        recipe: &CompiledRecipe,
        parity: usize,
    ) -> Result<BTreeMap<String, u64>, String> {
        self.model_names(&recipe.name, recipe.tensors().iter().map(|t| t.name.as_str()), parity)
    }

    fn layer_bindings(
        &self,
        recipe: &CompiledRecipe,
        l: usize,
        parity: usize,
        fixed: &[(&str, u64)],
    ) -> Result<BTreeMap<String, u64>, String> {
        self.layer_names(
            &recipe.name,
            recipe.tensors().iter().map(|t| t.name.as_str()),
            l,
            parity,
            fixed,
        )
    }
}

/// Intel Gaudi 2 engine for Qwen4-MoE checkpoints.
///
/// Field order is drop order: the recipes and pinned buffers go before the device.
pub struct Qwen4Engine {
    tiles: HashMap<u64, TileRecipes>,
    head_t1: CompiledRecipe,
    decode_step: CompiledRecipe,
    decode_launches: [PreparedLaunch; 2],
    stage_io: PinnedBuf,

    spec: ModelSpec,
    max_ctx: u64,
    nch: u64,
    prefill_tile: u64,
    ple_layers: Vec<usize>,
    ple: Option<HostPle>,
    verbose: bool,
    cache: RecipeCache,
    driver_version: String,
    elf_hashes: Vec<(String, String)>,
    addrs: Addrs,
    hbm_bytes: [u64; 5],
    vocab: u64,
    last_reset_ms: f64,

    _arenas: Vec<HbmArena>,
    dev: HpuDevice,
    api: Arc<SynapseApi>,
}

/// Opens the checkpoint's spec and checks it is a Qwen4-MoE model this engine runs.
fn load_spec(cfg: &EngineConfig) -> Result<(ModelSpec, String), String> {
    let path = cfg.model_dir.join("config.json");
    let text =
        std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut spec =
        ModelSpec::from_config_json(&text).map_err(|e| format!("parse {}: {e}", path.display()))?;
    if spec.family != ModelFamily::Qwen4Moe {
        return Err(format!("Qwen4Engine: expected a Qwen4-MoE model, got {:?}", spec.family));
    }
    spec.validate()
        .map_err(|e| format!("verified ModelSpec validation failed: {e}"))?;
    if !crate::engine::moe::supported_shape(&spec) {
        return Err(format!(
            "Qwen4Engine: no kernels for this geometry (hidden={} heads={}q/{}kv head_dim={} \
             linear heads={}k/{}v experts={} (top {}) x {} shared={})",
            spec.hidden,
            spec.n_heads,
            spec.n_kv_heads,
            spec.head_dim,
            spec.gdn_k_heads,
            spec.gdn_v_heads,
            spec.n_experts,
            spec.experts_per_tok,
            spec.moe_intermediate,
            spec.shared_expert_intermediate
        ));
    }
    // routed experts by default; `--moe-form dense` runs the dense-masked reference
    spec.moe_routed = match crate::verified::ikr_decide_moe(true, cfg.moe_form, true) {
        crate::verified::IkMoeDecision::IkDecRouted => true,
        crate::verified::IkMoeDecision::IkDecDense => false,
        crate::verified::IkMoeDecision::IkDecRefused => {
            return Err("Qwen4Engine: routed MoE refused for this geometry".into())
        }
    };
    Ok((spec, text))
}

/// What load refuses before touching the card: options this engine does not run yet.
fn check_options(cfg: &EngineConfig) -> Result<(), String> {
    if cfg.spec.is_some() {
        return Err(
            "Qwen4Engine: speculative decoding is not wired up for Qwen4-MoE yet (drop the drafter)"
                .into(),
        );
    }
    if matches!(cfg.precision, WeightPrecision::Fp8) {
        return Err("Qwen4Engine: FP8 weights are not wired up for Qwen4-MoE yet (BF16 only)".into());
    }
    if cfg.lanes > 1 {
        return Err("Qwen4Engine: parallel lanes are not wired up for Qwen4-MoE yet".into());
    }
    Ok(())
}

impl Qwen4Engine {
    /// Loads a Qwen4-MoE checkpoint onto the card.
    pub fn load(cfg: &EngineConfig) -> Result<Self, String> {
        Self::load_or_plan(cfg, false)?.ok_or_else(|| "qwen4: load returned no engine".into())
    }

    /// Compiles every recipe a load needs into the recipe cache and prints the memory plan,
    /// without opening the card (it can run beside a process that holds the card).
    pub fn build_cache(cfg: &EngineConfig) -> Result<(), String> {
        Self::load_or_plan(cfg, true).map(|_| ())
    }

    fn load_or_plan(cfg: &EngineConfig, plan_only: bool) -> Result<Option<Self>, String> {
        let t_start = Instant::now();
        check_options(cfg)?;
        let (spec, cfg_text) = load_spec(cfg)?;
        let ple_layers = validated_ple_layers(&spec)?;
        let max_ctx = crate::verified::align_up(cfg.max_ctx.max(KV_CHUNK), KV_CHUNK);
        let nch = max_ctx / KV_CHUNK;
        let prefill_tile = ladder_tile(cfg.prefill_tile);
        if spec.has_vision && cfg.vision_max_patches > 0 {
            eprintln!(
                "[gaudium] qwen4: the vision tower is not wired up for Qwen4-MoE yet; serving text only (image requests are refused)"
            );
        }

        // the host n-gram tables (checked against the config before anything else is spent)
        let store = SafetensorsStore::open(&cfg.model_dir)
            .map_err(|e| format!("open safetensors in {}: {e}", cfg.model_dir.display()))?;
        let root = parse_json(&cfg_text).map_err(|e| format!("parse config.json: {e}"))?;
        let text_cfg = root.get("text_config").unwrap_or(&root);
        let ple = HostPle::open(&cfg.model_dir, &store, text_cfg, &ple_layers)?;

        // kernels and their fingerprints, before SynapseAI is loaded
        let kenv = KernelEnv::configure_from_dir(&cfg.kernels_dir)?;
        let elf_hashes = kenv.fingerprint_hashes(&qwen4_required_elfs(&spec, None))?;

        let api =
            Arc::new(SynapseApi::load_default().map_err(|e| format!("load libSynapse.so: {e}"))?);
        let driver_version = api.driver_version().unwrap_or_else(|_| "unknown".into());
        // declared before every recipe: recipes drop before the session
        let _session = if plan_only {
            Some(
                CompileSession::open(Arc::clone(&api))
                    .map_err(|e| format!("initialize SynapseAI (no device): {e}"))?,
            )
        } else {
            None
        };
        let mut dev = if plan_only {
            None
        } else {
            Some(
                HpuDevice::open_gaudi2(Arc::clone(&api))
                    .map_err(|e| format!("open Gaudi 2 device: {e}"))?,
            )
        };
        let cache = if cfg.no_cache {
            RecipeCache::disabled()
        } else if let Some(dir) = &cfg.cache_dir {
            RecipeCache::at_dir(dir)
        } else {
            RecipeCache::from_env()
        };

        // ---- graphs and the memory plan ----
        let head_g = build_q4_head_t1_graph(&spec, &elf_hashes);
        let step_g = build_q4_decode_step_graph(&spec, max_ctx, nch, &elf_hashes);
        let tile_g = TileGraphs::build(
            &spec,
            prefill_tile,
            max_ctx,
            nch,
            !ple_layers.is_empty(),
            &elf_hashes,
        );
        let ple_rows = ple
            .as_ref()
            .map(|p| (p.tables.iter().map(|(l, _)| *l).collect::<Vec<_>>(), p.dim as u64));
        let plan = Q4Plan::build(
            &spec,
            &ple_layers,
            ple_rows.as_ref().map(|(l, d)| (&l[..], *d)),
            prefill_tile,
            [&step_g, &head_g],
            &tile_g,
        );

        // ---- compile ----
        let t_comp = Instant::now();
        let compile = |gb: &GraphBuilder, what: &str| -> Result<CompiledRecipe, String> {
            let r = gb
                .compile(Arc::clone(&api), &cache, &driver_version)
                .map_err(|e| format!("compile qwen4 {what} recipe: {e}"))?;
            if cfg.verbose || plan_only {
                eprintln!(
                    "[gaudium] recipe {} cache_hit={} ws={:.2} MiB",
                    r.name,
                    r.from_cache,
                    mib(r.ws_size)
                );
            }
            Ok(r)
        };
        let mut head_t1 = compile(&head_g, "readout")?;
        let mut decode_step = compile(&step_g, "decode step")?;
        drop((head_g, step_g));
        let mut full_tile = tile_g.compile(&api, &cache, &driver_version)?;
        drop(tile_g);
        let mut max_ws = head_t1
            .ws_size
            .max(decode_step.ws_size)
            .max(full_tile.max_ws());
        if plan_only {
            // the narrower tiles a prompt tail runs, so a later load finds every recipe cached
            for &t in Q4_TILE_LADDER.iter().filter(|&&t| t < prefill_tile) {
                let r = TileGraphs::build(&spec, t, max_ctx, nch, !ple_layers.is_empty(), &elf_hashes)
                    .compile(&api, &cache, &driver_version)?;
                max_ws = max_ws.max(r.max_ws());
            }
        }
        let ws_bytes = planned_bytes(max_ws.max(MIN_SHARED_WORKSPACE_BYTES))?;
        if cfg.verbose || plan_only {
            eprintln!(
                "[gaudium] qwen4 recipes ready in {:.2}s (max ws {:.2} MiB)",
                t_comp.elapsed().as_secs_f64(),
                mib(max_ws)
            );
        }

        // ---- the ledger and the fit check ----
        let unit: &dyn Fn(u64) -> Result<u64, String> = &planned_bytes;
        let weights_bytes = plan.weights_bytes(unit)?;
        let kv_bytes = plan.kv_bytes(unit)?;
        let state_bytes = plan.state_bytes(unit)?;
        let scratch_bytes = plan.scratch_bytes(unit)?;
        let mut ledger = HbmLedgerGuard::new();
        ledger.record(HbmCat::CatWeights, weights_bytes);
        ledger.record(HbmCat::CatKv, kv_bytes);
        ledger.record(HbmCat::CatCheckpoints, state_bytes);
        ledger.record(HbmCat::CatScratch, scratch_bytes);
        ledger.record(HbmCat::CatScratch, ws_bytes);
        let total = ledger.total_bytes();
        let plan_line = format!(
            "qwen4 HBM plan (max_ctx={max_ctx}, tile={prefill_tile}, moe={}): {:.2} GiB = weights {:.2} + kv {:.2} + state {:.2} + activations {:.2} + workspace {:.2}",
            if spec.moe_routed { "routed" } else { "dense" },
            gib(total),
            gib(weights_bytes),
            gib(kv_bytes),
            gib(state_bytes),
            gib(scratch_bytes),
            gib(ws_bytes),
        );
        let Some(dev_ref) = dev.as_mut() else {
            eprintln!("[gaudium] {plan_line}");
            eprintln!(
                "[gaudium] qwen4 recipe cache built in {:.2}s",
                t_start.elapsed().as_secs_f64()
            );
            return Ok(None);
        };
        let (free_hbm, _) = dev_ref
            .memory_info()
            .map_err(|e| format!("query HBM info: {e}"))?;
        dev_ref
            .check_plan_fits(total, HBM_HEADROOM_BYTES)
            .map_err(|e| format!("{plan_line} does not fit in {:.2} GiB free: {e}", gib(free_hbm)))?;
        if cfg.verbose {
            eprintln!("[gaudium] {plan_line} fits ({:.2} GiB free)", gib(free_hbm));
        }

        // ---- allocate, seal ----
        let mut dev = dev.take().expect("device opened");
        let mut arenas = vec![
            dev.alloc_arena(weights_bytes.max(256), HbmCat::CatWeights, "q4_weights")
                .map_err(|e| format!("alloc weights arena: {e}"))?,
            dev.alloc_arena(kv_bytes.max(256), HbmCat::CatKv, "q4_kv")
                .map_err(|e| format!("alloc KV arena: {e}"))?,
            dev.alloc_arena(state_bytes.max(256), HbmCat::CatCheckpoints, "q4_state")
                .map_err(|e| format!("alloc state arena: {e}"))?,
            dev.alloc_arena(scratch_bytes.max(256), HbmCat::CatScratch, "q4_scratch")
                .map_err(|e| format!("alloc activation arena: {e}"))?,
        ];
        let addrs = Addrs::assign(&plan, &mut |arena, bytes| suballoc(&mut arenas[arena], bytes))?;
        dev.seal_with_shared_workspace(ws_bytes)
            .map_err(|e| format!("seal HBM allocations: {e}"))?;
        head_t1
            .bind_shared_workspace(&dev)
            .map_err(|e| format!("bind workspace of {}: {e}", head_t1.name))?;
        decode_step
            .bind_shared_workspace(&dev)
            .map_err(|e| format!("bind workspace of {}: {e}", decode_step.name))?;
        full_tile.bind_ws(&dev)?;

        // ---- upload the weights and tables ----
        let t_up = Instant::now();
        let mut stage = dev
            .alloc_pinned(STAGE_BUF_BYTES)
            .map_err(|e| format!("alloc pinned staging buffer: {e}"))?;
        let ext = ExtPacker::new(&store, &spec, BTreeMap::new(), cache_dir_of(cfg));
        let mut base = WeightPacker::new(&store, &spec);
        base.ext = Some(&ext);
        let q4p = Qwen4Packer::with_base(base, &spec);
        let (rope_c, rope_s) = q4p.build_rope_tables(max_ctx as usize);
        let mut uploaded = 0u64;
        for (name, &addr) in &addrs.weights {
            let want = plan.weights[name];
            let data: std::borrow::Cow<'_, [u8]> = match name.as_str() {
                "rope_c" => std::borrow::Cow::Borrowed(&rope_c[..]),
                "rope_s" => std::borrow::Cow::Borrowed(&rope_s[..]),
                _ => q4p.pack_weight(name)?,
            };
            if data.len() as u64 != want {
                return Err(format!(
                    "weight '{name}': packed {} bytes, the recipe tensor holds {want}",
                    data.len()
                ));
            }
            dev.upload_h2d_chunked(&data, addr, &mut stage)
                .map_err(|e| format!("upload weight '{name}': {e}"))?;
            uploaded += want;
        }
        drop(q4p);
        drop(ext);
        // caches, state and activations start as zeros (no stale NaN is ever read)
        for arena in &arenas[1..] {
            dev.zero_hbm_compute(arena.base(), arena.used() & !3)
                .map_err(|e| format!("zero HBM arena: {e}"))?;
        }
        // SAFETY: the compute stream belongs to `dev`.
        unsafe { dev.sync_stream(dev.compute_stream()) }
            .map_err(|e| format!("sync after zero fill: {e}"))?;
        drop(stage);
        crate::hostmem::trim_allocator_heap();
        if cfg.verbose {
            eprintln!(
                "[gaudium] qwen4 weights uploaded: {:.2} GiB in {:.1}s",
                gib(uploaded),
                t_up.elapsed().as_secs_f64()
            );
        }

        let decode_launches = [
            decode_step
                .prepare_launch(&addrs.model_bindings(&decode_step, 0)?)
                .map_err(|e| format!("prepare decode step (parity 0): {e}"))?,
            decode_step
                .prepare_launch(&addrs.model_bindings(&decode_step, 1)?)
                .map_err(|e| format!("prepare decode step (parity 1): {e}"))?,
        ];
        let stage_io = dev
            .alloc_pinned(STAGE_IO_BYTES)
            .map_err(|e| format!("alloc pinned IO buffer: {e}"))?;

        let mut tiles = HashMap::new();
        tiles.insert(prefill_tile, full_tile);
        let (w, kv, ck, sc, _) = ledger.breakdown();
        let hbm_bytes = [w, kv, ck, sc - ws_bytes, ws_bytes];
        if cfg.verbose {
            eprintln!(
                "[gaudium] Qwen4Engine ready in {:.1}s: {} layers ({} full attention), PLE layers {:?}, max_ctx={max_ctx}, prefill tile {prefill_tile}",
                t_start.elapsed().as_secs_f64(),
                spec.n_layers,
                layers_of(&spec, &ple_layers, LayerSet::Full).len(),
                ple_layers
            );
        }
        let vocab = spec.vocab;
        Ok(Some(Self {
            tiles,
            head_t1,
            decode_step,
            decode_launches,
            stage_io,
            spec,
            max_ctx,
            nch,
            prefill_tile,
            ple_layers,
            ple,
            verbose: cfg.verbose,
            cache,
            driver_version,
            elf_hashes,
            addrs,
            hbm_bytes,
            vocab,
            last_reset_ms: 0.0,
            _arenas: arenas,
            dev,
            api,
        }))
    }

    pub fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    pub fn max_ctx(&self) -> u64 {
        self.max_ctx
    }

    pub fn hbm_bytes(&self) -> [u64; 5] {
        self.hbm_bytes
    }

    /// Compiles the recipes of tile width `t` on first use (into the sealed shared workspace).
    fn ensure_tile(&mut self, t: u64) -> Result<f64, String> {
        if self.tiles.contains_key(&t) {
            return Ok(0.0);
        }
        let t0 = Instant::now();
        let mut r = TileGraphs::build(
            &self.spec,
            t,
            self.max_ctx,
            self.nch,
            !self.ple_layers.is_empty(),
            &self.elf_hashes,
        )
        .compile(&self.api, &self.cache, &self.driver_version)?;
        r.bind_ws(&self.dev)?;
        self.tiles.insert(t, r);
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    fn sync(&self) -> Result<(), String> {
        // SAFETY: the compute stream belongs to `self.dev`.
        unsafe { self.dev.sync_stream(self.dev.compute_stream()) }
            .map_err(|e| format!("qwen4: sync compute stream: {e}"))
    }


    /// Zeroes the side of every state pair that a request's first pass reads (side 0).
    fn reset_state(&mut self) -> Result<(), String> {
        let t0 = Instant::now();
        for (name, a) in &self.addrs.pairs {
            let bytes = self.addrs.pair_bytes.get(name).copied().unwrap_or(0);
            self.dev
                .zero_hbm_compute(a[0], bytes & !3)
                .map_err(|e| format!("zero state {name}: {e}"))?;
        }
        self.last_reset_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// Copies `pieces` (host bytes, device address) in with one batched host-to-device copy.
    /// The caller has synced every launch that reads these buffers.
    fn copy_in(&mut self, pieces: &[(Vec<u8>, u64)]) -> Result<(), String> {
        let buf = self.stage_io.as_mut_slice();
        let mut off = 0usize;
        let mut xfers = Vec::with_capacity(pieces.len());
        for (data, addr) in pieces {
            let end = off + data.len();
            if end > buf.len() {
                return Err(format!(
                    "qwen4: step inputs need {end} bytes, the IO buffer holds {}",
                    buf.len()
                ));
            }
            buf[off..end].copy_from_slice(data);
            xfers.push((off, data.len(), *addr));
            off = end.div_ceil(IO_ALIGN) * IO_ALIGN;
        }
        self.dev
            .copy_h2d_pinned_batch_sync(&self.stage_io, &xfers)
            .map_err(|e| format!("qwen4: copy step inputs: {e}"))
    }

    /// The step inputs of `tokens` at sequence position `pos`: ids, cursor and the PLE rows of
    /// every PLE layer (into `L<l>_ple_emb`). Moves the n-gram context past `tokens`.
    fn step_inputs(
        &self,
        tokens: &[i32],
        pos: u64,
        ctx: &mut Option<PleContext>,
    ) -> Result<Vec<(Vec<u8>, u64)>, String> {
        let mut pieces = vec![
            (i32_bytes(tokens), self.addrs.scratch("ids")?),
            (i32_bytes(&[pos as i32]), self.addrs.scratch("cursor")?),
        ];
        if let (Some(p), Some(c)) = (&self.ple, ctx.as_mut()) {
            let mut rows = vec![0u16; tokens.len() * p.dim];
            for (l, table) in &p.tables {
                table.lookup_bf16(c, tokens, &mut rows)?;
                let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
                pieces.push((bytes, self.addrs.scratch(&format!("L{l}_ple_emb"))?));
            }
            c.advance(tokens);
        }
        Ok(pieces)
    }

    fn launch(&self, r: &CompiledRecipe, map: &BTreeMap<String, u64>) -> Result<(), String> {
        r.launch_checked(&self.dev, map)
            .map_err(|e| format!("launch {}: {e}", r.name))
    }

    /// The token after the row whose logits the last launch wrote: the device argmax, or a host
    /// sample of the logits at sequence position `seq_pos`.
    fn pick(&mut self, params: &GenParams, seq_pos: u64) -> Result<i32, String> {
        if params.temperature <= 0.0 {
            let a = self.addrs.scratch("tokens")?;
            self.dev
                .copy_d2h_pinned_sync(a, &mut self.stage_io, 4)
                .map_err(|e| format!("read token D2H: {e}"))?;
            let s = self.stage_io.as_slice();
            return Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]));
        }
        let vocab = self.vocab as usize;
        let a = self.addrs.scratch("logits")?;
        self.dev
            .copy_d2h_pinned_sync(a, &mut self.stage_io, vocab * 2)
            .map_err(|e| format!("read logits D2H: {e}"))?;
        let bf16: Vec<u16> = self.stage_io.as_slice()[..vocab * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        let dev_sp = SampleParams {
            temperature: params.temperature,
            top_k: params.top_k,
            top_p: params.top_p,
            min_p: params.min_p,
            seed: params.seed,
            coupled: params.coupled,
            draft_trunc: params.draft_trunc,
        }
        .to_dev(self.vocab);
        Ok(sample_row(&bf16, &dev_sp, 0, seq_pos as u32, true).token as i32)
    }

    /// Runs the prompt through every layer in ladder tiles and the last row through the readout.
    /// Returns the state parity the first decode step reads, the milliseconds spent compiling
    /// tile recipes, the launches, and whether the request was cancelled between tiles.
    fn prefill(
        &mut self,
        prompt: &[i32],
        ctx: &mut Option<PleContext>,
        cancel: Option<&AtomicBool>,
    ) -> Result<(usize, f64, u64, bool), String> {
        let tiles = decompose_prefill_tiles(prompt.len() as u64, self.prefill_tile);
        let rw = hc_stream_width(&self.spec);
        let r_bufs = [self.addrs.scratch("R_in")?, self.addrs.scratch("R_out")?];
        let n_layers = self.spec.n_layers as usize;
        let (mut parity, mut pos, mut compile_ms, mut launches) = (0usize, 0usize, 0.0f64, 0u64);
        let mut last = (r_bufs[0], 1u64);
        for &t in &tiles {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                self.sync()?;
                return Ok((parity, compile_ms, launches, true));
            }
            compile_ms += self.ensure_tile(t)?;
            let slice = &prompt[pos..pos + t as usize];
            // the previous tile's launches read these buffers
            self.sync()?;
            let pieces = self.step_inputs(slice, pos as u64, ctx)?;
            self.copy_in(&pieces)?;

            let tr = &self.tiles[&t];
            let mut cur = 0usize;
            self.launch(&tr.embed, &self.addrs.model_bindings(&tr.embed, parity)?)?;
            let m = self
                .addrs
                .layer_bindings(&tr.hc_expand, 0, parity, &[("R_out", r_bufs[cur])])?;
            self.launch(&tr.hc_expand, &m)?;
            launches += 2;
            for l in 0..n_layers {
                if self.ple_layers.contains(&l) {
                    let r = tr.ple.as_ref().ok_or("qwen4: PLE recipe missing")?;
                    let emb = self.addrs.scratch(&format!("L{l}_ple_emb"))?;
                    let m = self.addrs.layer_bindings(
                        r,
                        l,
                        parity,
                        &[("R_in", r_bufs[cur]), ("R_out", r_bufs[1 - cur]), ("ple_emb", emb)],
                    )?;
                    self.launch(r, &m)?;
                    cur = 1 - cur;
                    launches += 1;
                }
                let r = if self.spec.is_full_attention_layer(l) {
                    &tr.qsa
                } else {
                    &tr.gdn
                };
                let m = self.addrs.layer_bindings(
                    r,
                    l,
                    parity,
                    &[("R_in", r_bufs[cur]), ("R_out", r_bufs[1 - cur])],
                )?;
                self.launch(r, &m)?;
                cur = 1 - cur;
                launches += 1;
            }
            last = (r_bufs[cur], t);
            parity = 1 - parity;
            pos += t as usize;
        }
        // the readout of the last prompt row
        let r_last = last.0 + (last.1 - 1) * rw * 2;
        let m = self
            .addrs
            .layer_bindings(&self.head_t1, 0, parity, &[("R_last", r_last)])?;
        self.launch(&self.head_t1, &m)?;
        self.sync()?;
        Ok((parity, compile_ms, launches + 1, false))
    }

    /// Prefill, then one decode launch per token until the budget, an end token or `cancel`.
    pub fn generate_cancellable(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        if prompt_ids.is_empty() {
            return Err("prompt must contain at least 1 token".into());
        }
        if let Some(&bad) = prompt_ids
            .iter()
            .find(|&&id| id < 0 || (id as u64) >= self.vocab)
        {
            return Err(format!(
                "prompt token id {bad} is outside the vocabulary (0..{})",
                self.vocab
            ));
        }
        if !crate::verified::pen_path_allowed(params.host_picked(), false) {
            return Err("sampling penalties, logit_bias and structured output are not applied by the Qwen4-MoE engine yet".into());
        }
        if params.force_tokens.is_some() {
            return Err("teacher forcing is not wired up for the Qwen4-MoE engine yet".into());
        }
        let mut budget =
            SequenceBudget::admit(prompt_ids.len() as u64, Some(params.max_new), self.max_ctx)
                .map_err(|e| format!("SequenceBudget rejected prompt/max_new: {e:?}"))?;
        let mut eos_ids = self.spec.eos_token_ids.clone();
        for &id in &params.extra_eos_ids {
            if !eos_ids.contains(&id) {
                eos_ids.push(id);
            }
        }
        let is_cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));

        self.reset_state()?;
        let mut ctx = self.ple.as_ref().map(|p| PleContext::new(&p.cfg));
        let t_prefill = Instant::now();
        let (mut parity, compile_ms, mut launches, cancelled) =
            self.prefill(prompt_ids, &mut ctx, cancel)?;
        let mut report = GenReport {
            prompt_tokens: prompt_ids.len(),
            method: "qwen4-k0".into(),
            ttft_recipe_ms: compile_ms,
            ..GenReport::default()
        };
        if cancelled {
            report.stopped_by_cancel = true;
            report.launches = launches;
            return Ok(report);
        }
        let prompt_len = prompt_ids.len() as u64;
        let first = self.pick(params, prompt_len - 1)?;
        let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let pf_ms = (ttft_ms - compile_ms).max(1e-9);
        report.ttft_ms = ttft_ms;
        report.prefill_tok_s = prompt_len as f64 / (pf_ms / 1000.0);

        let mut generated = Vec::with_capacity(budget.max_new() as usize);
        budget.record_emitted(1);
        generated.push(first);
        on_token(first);
        let mut stopped_by_eos = params.stop_on_eos && eos_ids.contains(&first);
        let mut stopped_by_cancel = false;

        let t_decode = Instant::now();
        let mut cur = first;
        let mut steps = 0u64;
        let decode_input = |gen: &Vec<i32>| prompt_len + gen.len() as u64 - 1;
        while !stopped_by_eos && budget.remaining() > 0 {
            if is_cancelled() {
                stopped_by_cancel = true;
                break;
            }
            let cursor = decode_input(&generated);
            if cursor >= self.max_ctx {
                break;
            }
            let pieces = self.step_inputs(&[cur], cursor, &mut ctx)?;
            self.copy_in(&pieces)?;
            self.decode_step
                .launch_prepared(&self.dev, &self.decode_launches[parity])
                .map_err(|e| format!("launch {}: {e}", self.decode_step.name))?;
            self.sync()?;
            parity = 1 - parity;
            launches += 1;
            steps += 1;
            let next = self.pick(params, cursor)?;
            budget.record_emitted(1);
            generated.push(next);
            on_token(next);
            cur = next;
            if params.stop_on_eos && eos_ids.contains(&next) {
                stopped_by_eos = true;
            }
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        report.decode_ms = decode_ms;
        if steps > 0 {
            report.decode_tok_s = steps as f64 / (decode_ms / 1000.0).max(1e-9);
            report.ms_per_step = decode_ms / steps as f64;
        }
        report.launches = launches;
        report.tokens_per_launch = if steps > 0 { 1.0 } else { 0.0 };
        report.stopped_by_eos = stopped_by_eos;
        report.stopped_by_cancel = stopped_by_cancel;
        report.generated_tokens = generated;
        if self.verbose {
            eprintln!(
                "[gaudium] qwen4: prompt {} tok, TTFT {:.1} ms ({:.1} tok/s, {:.1} ms compiling), decode {} steps at {:.2} ms/step",
                report.prompt_tokens,
                report.ttft_ms,
                report.prefill_tok_s,
                compile_ms,
                steps,
                report.ms_per_step
            );
        }
        Ok(report)
    }
}

fn i32_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl GenEngine for Qwen4Engine {
    fn spec(&self) -> &ModelSpec {
        Qwen4Engine::spec(self)
    }
    fn max_ctx(&self) -> u64 {
        Qwen4Engine::max_ctx(self)
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        Qwen4Engine::hbm_bytes(self)
    }
    fn generate_cancellable(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        Qwen4Engine::generate_cancellable(self, prompt_ids, params, cancel, on_token)
    }
    fn last_reset_ms(&self) -> f64 {
        self.last_reset_ms
    }
    fn set_request_images(
        &mut self,
        images: Vec<crate::vision::PreparedImage>,
    ) -> Result<(), String> {
        if images.is_empty() {
            Ok(())
        } else {
            Err("the Qwen4-MoE vision tower is not wired up yet".into())
        }
    }
    fn set_speculative(&mut self, on: bool) -> Result<(), String> {
        if on {
            Err("Qwen4Engine was loaded without a drafter".into())
        } else {
            Ok(())
        }
    }
}

// SAFETY: the engine exclusively owns its device, recipes and pinned buffers; it is moved to
// the serving thread as a whole and used from one thread at a time.
unsafe impl Send for Qwen4Engine {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// The released 35B-A3B text geometry.
    fn spec_35b() -> ModelSpec {
        let cfg = r#"{
          "architectures": ["Qwen4MoeForConditionalGeneration"],
          "model_type": "qwen4_moe",
          "tie_word_embeddings": false,
          "image_token_id": 248056,
          "video_token_id": 248057,
          "vision_start_token_id": 248053,
          "vision_end_token_id": 248054,
          "text_config": {
            "model_type": "qwen4_moe_text",
            "hidden_size": 2048, "num_hidden_layers": 40,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "vocab_size": 248320, "rms_norm_eps": 1e-6, "eos_token_id": 248044,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "output_gate_type": "sigmoid",
            "hc_count": 4, "hc_lowrank": 256,
            "ple_layer_ids": [2], "ple_embed_dim": 2048, "ple_conv_kernel_size": 4,
            "ngram_size": 3, "heads_per_ngram": 8, "ngram_vocab_size_base": 10000000,
            "make_ngram_vocab_size_divisible_by": 512, "split_ngram_parts": 128,
            "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_budget": 2048, "indexer_compress_ratio": 4,
            "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512, "shared_expert_intermediate_size": 512,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25,
                                "mrope_section": [11, 11, 10]}
          }
        }"#;
        let mut s = ModelSpec::from_config_json(cfg).unwrap();
        s.moe_routed = true;
        s.validate().unwrap();
        s
    }

    fn names(gb: &GraphBuilder) -> Vec<String> {
        gb.persistent_tensor_specs().into_iter().map(|s| s.0).collect()
    }

    /// The plan at a small context, with addresses `1, 2, 3, ...` in place of an arena.
    fn planned(tile: u64) -> (ModelSpec, Vec<usize>, Q4Plan, Addrs, GraphBuilder, TileGraphs) {
        let spec = spec_35b();
        let ple_layers = validated_ple_layers(&spec).unwrap();
        let (lmax, nch) = (KV_CHUNK, 1);
        let step = build_q4_decode_step_graph(&spec, lmax, nch, &[]);
        let head = build_q4_head_t1_graph(&spec, &[]);
        let tg = TileGraphs::build(&spec, tile, lmax, nch, true, &[]);
        let plan = Q4Plan::build(&spec, &ple_layers, Some((&ple_layers, 2048)), tile, [&step, &head], &tg);
        let mut next = 0u64;
        let addrs = Addrs::assign(&plan, &mut |_, _| {
            next += 1;
            Ok(next)
        })
        .unwrap();
        (spec, ple_layers, plan, addrs, step, tg)
    }

    fn distinct(m: &BTreeMap<String, u64>) -> bool {
        m.values().collect::<BTreeSet<_>>().len() == m.len()
    }

    #[test]
    fn prefill_tiles_cover_every_length_widest_first() {
        for max in [1u64, 4, 16, 64] {
            for n in [1u64, 2, 3, 5, 7, 15, 31, 63, 64, 65, 100, 255, 1025] {
                let t = decompose_prefill_tiles(n, max);
                assert_eq!(t.iter().sum::<u64>(), n, "n={n} max={max}");
                assert!(t.iter().all(|&w| Q4_TILE_LADDER.contains(&w) && w <= max));
                assert!(t.windows(2).all(|w| w[0] >= w[1]), "n={n}: {t:?}");
            }
        }
        assert_eq!(decompose_prefill_tiles(0, 64), Vec::<u64>::new());
    }

    #[test]
    fn ladder_tile_rounds_down_into_the_ladder() {
        assert_eq!(ladder_tile(0), 1);
        assert_eq!(ladder_tile(3), 1);
        assert_eq!(ladder_tile(48), 32);
        assert_eq!(ladder_tile(512), Q4_MAX_PREFILL_TILE);
    }

    #[test]
    fn buffer_names_classify() {
        assert_eq!(classify("L3_kcache"), BufKind::Kv);
        assert_eq!(classify("L3_ibcache"), BufKind::Kv);
        assert_eq!(classify("L0_W_qkvz"), BufKind::Weight);
        assert_eq!(classify("L0_EW12"), BufKind::Weight);
        assert_eq!(classify("rope_c"), BufKind::Weight);
        assert_eq!(classify("L0_cs_in"), BufKind::Pair { pair: "L0_cs".into(), side: 0 });
        assert_eq!(classify("L0_S_out"), BufKind::Pair { pair: "L0_S".into(), side: 1 });
        assert_eq!(classify("L1_ps_out"), BufKind::Pair { pair: "L1_ps".into(), side: 1 });
        assert_eq!(classify("L0_cs_ckpt"), BufKind::Ckpt);
        assert_eq!(classify("L1_ps_ck"), BufKind::Ckpt);
        assert_eq!(classify("L1_ple_emb"), BufKind::Scratch);
        assert_eq!(classify("logits"), BufKind::Scratch);
    }

    /// Every decode-step tensor has a buffer at both parities, no launch binds one buffer twice,
    /// and the two parities swap each state pair.
    #[test]
    fn decode_step_binds_both_parities() {
        let (spec, _, _, addrs, step, _) = planned(64);
        let n = names(&step);
        let m0 = addrs.model_names("step", n.iter().map(String::as_str), 0).unwrap();
        let m1 = addrs.model_names("step", n.iter().map(String::as_str), 1).unwrap();
        assert!(distinct(&m0) && distinct(&m1));
        for l in (0..spec.n_layers as usize).filter(|&l| !spec.is_full_attention_layer(l)) {
            for (i, o) in [("cs_in", "cs_out"), ("S_in", "S_out")] {
                let (i, o) = (format!("L{l}_{i}"), format!("L{l}_{o}"));
                assert_eq!(m0[&i], m1[&o]);
                assert_eq!(m0[&o], m1[&i]);
                assert_ne!(m0[&i], m0[&o]);
            }
        }
        assert_eq!(m0["L1_ps_in"], m1["L1_ps_out"]);
    }

    /// A prefill layer launch binds layer `l`'s own weights, caches and state: the buffers the
    /// decode step binds under `L<l>_` at the same parity.
    #[test]
    fn prefill_layer_launches_bind_the_decode_buffers() {
        let (spec, ple_layers, _, addrs, step, tg) = planned(64);
        let sn = names(&step);
        let fixed = [("R_in", 9_000_001u64), ("R_out", 9_000_002u64), ("ple_emb", 9_000_003u64)];
        for parity in 0..2 {
            let dec = addrs.model_names("step", sn.iter().map(String::as_str), parity).unwrap();
            for l in 0..spec.n_layers as usize {
                let mut recipes = vec![if spec.is_full_attention_layer(l) { &tg.qsa } else { &tg.gdn }];
                if ple_layers.contains(&l) {
                    recipes.push(tg.ple.as_ref().unwrap());
                }
                for gb in recipes {
                    let n = names(gb);
                    let m = addrs
                        .layer_names("pf", n.iter().map(String::as_str), l, parity, &fixed)
                        .unwrap();
                    assert!(distinct(&m), "layer {l}: a buffer bound twice");
                    for (name, a) in &m {
                        if let Some(sfx) = name.strip_prefix("L_") {
                            let per = format!("L{l}_{sfx}");
                            if let Some(&d) = dec.get(&per) {
                                assert_eq!(*a, d, "layer {l} parity {parity}: {name}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn plan_counts_two_buffers_per_state_pair() {
        let (spec, ple_layers, plan, _, _, _) = planned(64);
        let linear = layers_of(&spec, &ple_layers, LayerSet::Linear).len();
        assert_eq!(plan.pairs.len(), 2 * linear + ple_layers.len());
        let one = |_b: u64| Ok(1u64);
        assert_eq!(plan.state_bytes(&one).unwrap(), 2 * plan.pairs.len() as u64 + plan.ckpts.len() as u64);
        // the prefill residual pair holds a full tile, the readout's row is bound into it
        assert_eq!(plan.scratch["R_in"], hc_stream_width(&spec) * 64 * 2);
        assert!(!plan.scratch.contains_key("R_last"));
    }
}

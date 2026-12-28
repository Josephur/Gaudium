//! Centralized SynapseAI graph builder, deterministic recipe fingerprinter, immediate
//! `synGraphDestroy` compiler, and checked launcher.
//!
//! Routing ALL graph construction (tensors, sections, nodes, compiler attributes) through
//! `GraphBuilder` guarantees 100% fingerprint coverage and enforces `synGraphDestroy`
//! immediately after `synGraphCompile` so compiler IR never leaks host RAM (`AGENTS.md` §8).

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreparedDecodeRecipe {
    Cached,
    Built,
    Contended,
}

#[cfg(test)]
use std::collections::BTreeMap;
#[cfg(test)]
use std::sync::Arc;

#[cfg(test)]
use crate::core::lifecycle::RecipeGuard;
use crate::synapse::ffi::{SynDataType, SynDeviceType, SynGraphAttribute, SynTensorType};
#[cfg(test)]
use crate::synapse::ffi::{SynRecipeHandle, SynapseError};
#[cfg(test)]
use crate::synapse::recipe_cache::RecipeCache;

mod builder;
mod compile;
mod recipe;

#[cfg(test)]
mod tests;

pub use recipe::{
    load_cached_parallel, load_cached_parallel_held, recipe_load_threads, CachedRecipe,
    CompiledRecipe, PreparedLaunch,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SectionId(pub usize);

/// A persistent tensor of a graph and its place ([`GraphBuilder::persistent_places`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PersistentPlace {
    pub name: String,
    pub dims: Vec<u64>,
    pub bytes: u64,
    /// The section it lies in and its offset there. Tensors of one section may share bytes.
    pub section: SectionId,
    pub offset: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub usize);

#[derive(Debug, Clone)]
struct SectionSpec {
    persistent: bool,
    rmw: bool,
}

#[derive(Debug, Clone)]
struct TensorSpec {
    name: String,
    dtype: SynDataType,
    dims: Vec<u64>, // Synapse FCD-first dimension order
    section: Option<(SectionId, u64)>,
    tensor_type: SynTensorType,
    allow_permutation: bool,
    /// [`GraphBuilder::mark_kept`]
    kept: bool,
}

#[derive(Debug, Clone)]
struct NodeSpec {
    guid: String,
    name: String,
    inputs: Vec<TensorId>,
    outputs: Vec<TensorId>,
    params: Vec<u8>,
}

/// One tensor as seen by a graph node (`GraphBuilder::node_io_views`).
#[derive(Debug, Clone)]
pub struct TensorView<'a> {
    pub id: usize,
    pub name: &'a str,
    pub dims: &'a [u64],
    pub bytes: u64,
    pub persistent: bool,
    /// Element type (a lowering to Direct-SCAL picks the operand kinds from it).
    pub dtype: SynDataType,
}

/// One graph node with its input / output tensors (`GraphBuilder::node_io_views`).
#[derive(Debug, Clone)]
pub struct NodeIoView<'a> {
    pub guid: &'a str,
    pub name: &'a str,
    pub inputs: Vec<TensorView<'a>>,
    pub outputs: Vec<TensorView<'a>>,
}

/// Pure, host-testable graph description & fingerprinter that compiles into a verified `CompiledRecipe`.
#[derive(Debug, Clone)]
pub struct GraphBuilder {
    recipe_name: String,
    device_type: SynDeviceType,
    sections: Vec<SectionSpec>,
    tensors: Vec<TensorSpec>,
    nodes: Vec<NodeSpec>,
    deps: Vec<(NodeId, NodeId)>,
    graph_attrs: Vec<(SynGraphAttribute, u64)>,
    no_pipeline_mgmt: bool,
    no_persistent_reuse: bool,
    /// Graph-compiler settings applied while this graph compiles (`synConfigurationSet` names and
    /// values, set with the experimental flags on and restored afterwards). Part of the
    /// fingerprint: a setting changes what is compiled.
    gc_settings: Vec<(String, String)>,
    kernel_elf_hashes: Vec<(String, String)>,
    /// User execution order: every node `i` (creation order) is given the compiler's
    /// `synUserExecOrder {group, i}`. `None` leaves the order to the compiler. Part of the
    /// fingerprint.
    user_exec_group: Option<u32>,
    /// Per-node user execution order `(node, group, index)`: the compiler runs the nodes of one
    /// group in index order and leaves nodes of different groups free of each other. Part of the
    /// fingerprint.
    node_exec_orders: Vec<(NodeId, u32, u32)>,
    /// [fp8] The quantisable weight matrices of this graph are `fp8_143` (`engine/fp8_graph.rs`).
    /// A build-time switch only: the tensors and nodes it leads to are what the fingerprint covers.
    fp8_weights: bool,
    /// Slots of the state that the recurrent layers keep per chunk of 64 positions and update in place
    /// (`gaudium_gdn_grid`), 0: they keep no such state. A build-time switch only, for graphs that
    /// Direct lowers itself.
    chunk_slots: u64,
    /// [fp8] The sites whose matrices stay in BF16 in an FP8 graph (`ModelSpec::bf16_sites`).
    bf16_sites: std::collections::BTreeSet<String>,
    /// Rows the next decoder layer adds to its result (DeepStack).
    deep_rows: Option<String>,
    /// [mme-wave] Routed MoE layers of this graph use `G2CF_MME_INDIRECT_V1` Wave MME scheduling
    /// (`engine/mme_moe.rs`). Build-time switch only; emitted tensors/nodes/GC settings enter the
    /// fingerprint automatically.
    mme_wave: bool,
    /// Shared persistent sections for Wave MME dynamic router (`rtr`, offset 0) and per-layer
    /// metadata (`meta`, offset `l * 128`), plus the latest `rtr` tensor in the RMW chain so
    /// every layer's router write is live and kept in-place in `mme_rtr_sec`.
    mme_rtr_sec: Option<SectionId>,
    mme_meta_sec: Option<SectionId>,
    mme_rtr_cur: Option<TensorId>,
    /// Batched M-to-N control dependency groups lowered via one `synNodeDependencySet` each.
    dep_groups: Vec<(Vec<NodeId>, Vec<NodeId>)>,
    /// First error a graph-building step recorded instead of panicking (see [`Self::fail`]).
    /// A graph that carries one is never compiled, loaded from the cache or lowered.
    build_error: Option<String>,
}

/// Measurement switch: graph-compiler settings for the graphs of this process.
/// `GAUDIUM_GC_SET` holds `NAME=value[,NAME=value...]`; `GAUDIUM_GC_ONLY` limits them to recipes
/// whose name starts with one of its `|`-separated prefixes. They are part of each graph's
/// settings, so its fingerprint.
fn env_gc_settings(recipe_name: &str) -> Vec<(String, String)> {
    static SETS: std::sync::OnceLock<(Vec<(String, String)>, Vec<String>)> =
        std::sync::OnceLock::new();
    let (sets, only) = SETS.get_or_init(|| {
        let sets = std::env::var("GAUDIUM_GC_SET")
            .unwrap_or_default()
            .split(',')
            .filter_map(|kv| kv.trim().split_once('='))
            .map(|(k, v)| (k.trim().to_string(), v.trim().to_string()))
            .collect();
        let only = std::env::var("GAUDIUM_GC_ONLY")
            .unwrap_or_default()
            .split('|')
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .map(str::to_string)
            .collect();
        (sets, only)
    });
    if !only.is_empty() && !only.iter().any(|p| recipe_name.starts_with(p.as_str())) {
        return Vec::new();
    }
    sets.clone()
}

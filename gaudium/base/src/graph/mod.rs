//! Pure, device-independent graph description, tensor views, typed operator parameters, and
//! host-side structural validation shared by Direct planners and Synapse recipe compilation.
//!
//! Nothing in this module opens a card, loads a vendor runtime, compiles a recipe, or submits
//! device work. Recipe compilation, caching, and launching live separately in `gaudium-card`.

mod builder;
pub mod ops;
mod types;

#[cfg(test)]
mod tests;

pub use types::{DataType, DeviceType, GraphAttribute, TensorType, GRAPH_DIM_MAX};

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

/// Immutable description of a declared memory section.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SectionSpec {
    pub(crate) persistent: bool,
    pub(crate) rmw: bool,
}

impl SectionSpec {
    pub fn persistent(&self) -> bool {
        self.persistent
    }

    pub fn rmw(&self) -> bool {
        self.rmw
    }
}

/// Immutable description of a declared graph tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub(crate) name: String,
    pub(crate) dtype: DataType,
    pub(crate) dims: Vec<u64>, // FCD-first dimension order
    pub(crate) section: Option<(SectionId, u64)>,
    pub(crate) tensor_type: TensorType,
    pub(crate) allow_permutation: bool,
    /// [`GraphBuilder::mark_kept`]
    pub(crate) kept: bool,
}

impl TensorSpec {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn dtype(&self) -> DataType {
        self.dtype
    }

    pub fn dims(&self) -> &[u64] {
        &self.dims
    }

    pub fn section(&self) -> Option<(SectionId, u64)> {
        self.section
    }

    pub fn tensor_type(&self) -> TensorType {
        self.tensor_type
    }

    pub fn allow_permutation(&self) -> bool {
        self.allow_permutation
    }

    pub fn kept(&self) -> bool {
        self.kept
    }
}

/// Immutable description of a declared graph node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeSpec {
    pub(crate) guid: String,
    pub(crate) name: String,
    pub(crate) inputs: Vec<TensorId>,
    pub(crate) outputs: Vec<TensorId>,
    pub(crate) params: Vec<u8>,
}

impl NodeSpec {
    pub fn guid(&self) -> &str {
        &self.guid
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn inputs(&self) -> &[TensorId] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[TensorId] {
        &self.outputs
    }

    pub fn params(&self) -> &[u8] {
        &self.params
    }
}

/// One tensor as seen by a graph node (`GraphBuilder::node_io_views`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorView<'a> {
    pub id: usize,
    pub name: &'a str,
    pub dims: &'a [u64],
    pub bytes: u64,
    pub persistent: bool,
    /// Element type (a lowering to Direct-SCAL picks the operand kinds from it).
    pub dtype: DataType,
}

/// One graph node with its input / output tensors (`GraphBuilder::node_io_views`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeIoView<'a> {
    pub guid: &'a str,
    pub name: &'a str,
    pub inputs: Vec<TensorView<'a>>,
    pub outputs: Vec<TensorView<'a>>,
}

/// Pure, host-testable neutral graph description shared by Direct planners and Synapse recipe
/// compilation.
#[derive(Debug, Clone)]
pub struct GraphBuilder {
    pub(crate) recipe_name: String,
    pub(crate) device_type: DeviceType,
    pub(crate) sections: Vec<SectionSpec>,
    pub(crate) tensors: Vec<TensorSpec>,
    pub(crate) nodes: Vec<NodeSpec>,
    pub(crate) deps: Vec<(NodeId, NodeId)>,
    pub(crate) graph_attrs: Vec<(GraphAttribute, u64)>,
    pub(crate) no_pipeline_mgmt: bool,
    pub(crate) no_persistent_reuse: bool,
    /// Graph-compiler settings applied while this graph compiles (`synConfigurationSet` names and
    /// values, set with the experimental flags on and restored afterwards). Part of the
    /// fingerprint: a setting changes what is compiled.
    pub(crate) gc_settings: Vec<(String, String)>,
    pub(crate) kernel_elf_hashes: Vec<(String, String)>,
    /// User execution order: every node `i` (creation order) is given the compiler's
    /// `synUserExecOrder {group, i}`. `None` leaves the order to the compiler. Part of the
    /// fingerprint.
    pub(crate) user_exec_group: Option<u32>,
    /// Per-node user execution order `(node, group, index)`: the compiler runs the nodes of one
    /// group in index order and leaves nodes of different groups free of each other. Part of the
    /// fingerprint.
    pub(crate) node_exec_orders: Vec<(NodeId, u32, u32)>,
    /// [fp8] The quantisable weight matrices of this graph are `fp8_143` (`engine/fp8_graph.rs`).
    /// A build-time switch only: the tensors and nodes it leads to are what the fingerprint covers.
    pub(crate) fp8_weights: bool,
    /// Slots of the state that the recurrent layers keep per chunk of 64 positions and update in place
    /// (`gaudium_gdn_grid`), 0: they keep no such state. A build-time switch only, for graphs that
    /// Direct lowers itself.
    pub(crate) chunk_slots: u64,
    /// [fp8] The sites whose matrices stay in BF16 in an FP8 graph (`ModelSpec::bf16_sites`).
    pub(crate) bf16_sites: std::collections::BTreeSet<String>,
    /// Rows the next decoder layer adds to its result (DeepStack).
    pub(crate) deep_rows: Option<String>,
    /// [mme-wave] Routed MoE layers of this graph use `G2CF_MME_INDIRECT_V1` Wave MME scheduling
    /// (`engine/mme_moe.rs`). Build-time switch only; emitted tensors/nodes/GC settings enter the
    /// fingerprint automatically.
    pub(crate) mme_wave: bool,
    /// Shared persistent sections for Wave MME dynamic router (`rtr`, offset 0) and per-layer
    /// metadata (`meta`, offset `l * 128`), plus the latest `rtr` tensor in the RMW chain so
    /// every layer's router write is live and kept in-place in `mme_rtr_sec`.
    pub(crate) mme_rtr_sec: Option<SectionId>,
    pub(crate) mme_meta_sec: Option<SectionId>,
    pub(crate) mme_rtr_cur: Option<TensorId>,
    /// Batched M-to-N control dependency groups lowered via one `synNodeDependencySet` each.
    pub(crate) dep_groups: Vec<(Vec<NodeId>, Vec<NodeId>)>,
    /// First error a graph-building step recorded instead of panicking (see [`Self::fail`]).
    /// A graph that carries one is never compiled, loaded from the cache or lowered.
    pub(crate) build_error: Option<String>,
}

/// Measurement switch: graph-compiler settings for the graphs of this process.
/// `GAUDIUM_GC_SET` holds `NAME=value[,NAME=value...]`; `GAUDIUM_GC_ONLY` limits them to recipes
/// whose name starts with one of its `|`-separated prefixes. They are part of each graph's
/// settings, so its fingerprint.
pub(crate) fn env_gc_settings(recipe_name: &str) -> Vec<(String, String)> {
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

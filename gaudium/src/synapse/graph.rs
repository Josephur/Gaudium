//! Centralized SynapseAI graph builder, deterministic recipe fingerprinter, immediate
//! `synGraphDestroy` compiler, and checked launcher.
//!
//! Routing ALL graph construction (tensors, sections, nodes, compiler attributes) through
//! `GraphBuilder` guarantees 100% fingerprint coverage and enforces `synGraphDestroy`
//! immediately after `synGraphCompile` so compiler IR never leaks host RAM (`AGENTS.md` §8).

use std::collections::BTreeMap;
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use crate::core::lifecycle::RecipeGuard;
use crate::synapse::device::HpuDevice;
use crate::synapse::ffi::{
    syn_check, SynDataType, SynDeviceType, SynGeometryType, SynGraphAttribute, SynGraphHandle,
    SynLaunchTensorInfoExt, SynNodeId, SynRecipeHandle, SynRetrievedLaunchTensorInfoExt,
    SynSectionHandle, SynTensor, SynTensorGeometry, SynTensorType, SynapseApi, SynapseError,
    HABANA_DIM_MAX,
    SynUserExecOrder, SynUserProgrammability,
};
use crate::synapse::recipe_cache::{
    verify_launch_bindings, RecipeCache, RetrievedTensorDesc, Sha256,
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

impl GraphBuilder {
    pub fn new(recipe_name: impl Into<String>) -> Self {
        let recipe_name = recipe_name.into();
        let gc_settings = env_gc_settings(&recipe_name);
        Self {
            recipe_name,
            device_type: SynDeviceType::Gaudi2,
            sections: Vec::new(),
            tensors: Vec::new(),
            nodes: Vec::new(),
            deps: Vec::new(),
            graph_attrs: Vec::new(),
            no_pipeline_mgmt: false,
            no_persistent_reuse: false,
            gc_settings,
            kernel_elf_hashes: Vec::new(),
            user_exec_group: None,
            node_exec_orders: Vec::new(),
            fp8_weights: false,
            chunk_slots: 0,
            bf16_sites: Default::default(),
            deep_rows: None,
            mme_wave: false,
            mme_rtr_sec: None,
            mme_meta_sec: None,
            mme_rtr_cur: None,
            dep_groups: Vec::new(),
            build_error: None,
        }
    }

    /// Records that this graph cannot be built as asked. Builders that return a plain
    /// `TensorId` call this instead of panicking: a lazily compiled graph runs in the middle of a
    /// request, so the request gets an error instead of the process aborting. Keeps the first
    /// error; [`Self::compile`], [`Self::load_cached`] and [`Self::checked_node_io_views`] return it.
    pub fn fail(&mut self, msg: impl Into<String>) {
        self.build_error.get_or_insert_with(|| msg.into());
    }

    /// The first error recorded with [`Self::fail`], if any.
    pub fn build_error(&self) -> Option<&str> {
        self.build_error.as_deref()
    }

    /// [`Self::node_io_views`] for a consumer that lowers the graph itself (Direct planners):
    /// refuses a graph whose builder recorded an error.
    pub fn checked_node_io_views(&self) -> Result<Vec<NodeIoView<'_>>, String> {
        match &self.build_error {
            Some(e) => Err(format!("{}: {e}", self.recipe_name)),
            None => Ok(self.node_io_views()),
        }
    }

    fn refuse_failed_build(&self) -> Result<(), SynapseError> {
        match &self.build_error {
            Some(e) => Err(SynapseError::InvalidArg(format!("{}: {e}", self.recipe_name))),
            None => Ok(()),
        }
    }

    /// Asks the graph compiler to execute the nodes in their creation order (execution group
    /// `group`, index = creation index) instead of the order it would pick. The compiler may
    /// still refuse an order that contradicts the data flow; `None` returns the choice to it.
    pub fn set_user_exec_order(&mut self, group: Option<u32>) {
        self.user_exec_group = group;
    }

    /// Puts node `node` at position `index` of execution group `group`: the compiler executes the
    /// nodes of a group in index order (it refuses an order that contradicts the data flow) and
    /// adds no ordering between nodes of different groups. One group per engine class fixes the
    /// order of each engine's queue without making one engine wait for the other.
    pub fn set_node_exec_order(&mut self, node: NodeId, group: u32, index: u32) {
        self.node_exec_orders.push((node, group, index));
    }

    /// [fp8] Selects FP8 (`true`) or BF16 (`false`) for the quantisable weight matrices built next.
    pub fn set_fp8_weights(&mut self, enabled: bool) {
        self.fp8_weights = enabled;
    }

    /// Names the rows (`{hidden, t}` BF16) the next decoder layer adds to its result.
    pub fn set_deep_rows(&mut self, name: Option<String>) {
        self.deep_rows = name;
    }

    /// Those rows, once.
    pub fn take_deep_rows(&mut self) -> Option<String> {
        self.deep_rows.take()
    }

    /// [fp8] Whether the quantisable weight matrices of this graph are built as `fp8_143`.
    pub fn fp8_weights(&self) -> bool {
        self.fp8_weights
    }

    /// Builds the recurrent layers added next with their state per chunk of 64 positions, in `slots`
    /// slots: two where a step may hold rows that are taken back (drafts), one where every row stays.
    pub fn set_chunk_slots(&mut self, slots: u64) {
        self.chunk_slots = slots;
    }

    pub fn chunk_slots(&self) -> u64 {
        self.chunk_slots
    }

    /// [fp8] The sites whose matrices this graph keeps in BF16 when the others are FP8.
    pub fn keep_bf16_sites(&mut self, sites: &std::collections::BTreeSet<String>) {
        self.bf16_sites.clone_from(sites);
    }

    /// [fp8] Whether this graph runs matrix `name` (`L3_W_o`) as `fp8_143`.
    // TODO(rusty-bends-overhaul): a matrix is FP8 in the graph iff its packed bytes are.
    pub fn fp8_matrix(&self, name: &str) -> bool {
        use crate::engine::fp8_graph::{is_fp8_matrix, kept_in_bf16};
        self.fp8_weights && is_fp8_matrix(name) && !kept_in_bf16(&self.bf16_sites, name)
    }

    /// [mme-wave] Selects Wave MME routed-MoE graph lowering (`engine/mme_moe.rs`).
    pub fn set_mme_wave(&mut self, enabled: bool) {
        self.mme_wave = enabled;
    }

    /// [mme-wave] Whether this graph lowers routed MoE layers through Wave MME.
    pub fn mme_wave(&self) -> bool {
        self.mme_wave
    }

    /// Returns (creating once per graph) the shared persistent `(rtr_section, meta_section)` used
    /// by Wave MME layers so every layer's `rtr` aliases offset 0 and every layer's `meta` sits
    /// at its disjoint offset inside one section.
    pub fn mme_wave_sections(&mut self) -> (SectionId, SectionId) {
        let rtr = match self.mme_rtr_sec {
            Some(id) => id,
            None => {
                let id = self.add_persistent_section(false);
                self.mme_rtr_sec = Some(id);
                id
            }
        };
        let meta = match self.mme_meta_sec {
            Some(id) => id,
            None => {
                let id = self.add_persistent_section(false);
                self.mme_meta_sec = Some(id);
                id
            }
        };
        (rtr, meta)
    }

    /// Returns `(rtr_in, rtr_out)` chained in-place inside `mme_rtr_sec` at offset 0. The first
    /// Wave MME layer in a graph creates persistent input `"mme_rtr_in"`; each subsequent layer
    /// consumes the previous layer's `rtr_out` so Synapse preserves every layer's router update
    /// in-place instead of demoting earlier writes to workspace scratch.
    pub fn mme_wave_rtr_pair(&mut self, out_name: String, cap_i32: u64) -> (TensorId, TensorId) {
        let (rtr_sec, _) = self.mme_wave_sections();
        let rtr_in = match self.mme_rtr_cur {
            Some(prev) => prev,
            None => {
                let t = self.add_tensor_in_section(
                    "mme_rtr_in",
                    SynDataType::Int32,
                    &[cap_i32],
                    rtr_sec,
                    0,
                );
                self.mark_kept(t);
                t
            }
        };
        let rtr_out = self.add_tensor_in_section(
            out_name,
            SynDataType::Int32,
            &[cap_i32],
            rtr_sec,
            0,
        );
        self.mark_kept(rtr_out);
        self.mme_rtr_cur = Some(rtr_out);
        (rtr_in, rtr_out)
    }

    /// Adds a batched control dependency ensuring all `blocking` nodes complete before any
    /// `blocked` node executes (lowered via one `synNodeDependencySet` call).
    pub fn add_dependencies(&mut self, blocking: &[NodeId], blocked: &[NodeId]) {
        if !blocking.is_empty() && !blocked.is_empty() {
            self.dep_groups.push((blocking.to_vec(), blocked.to_vec()));
        }
    }

    /// Returns all recorded batched control-dependency groups `(blocking, blocked)`.
    pub fn dep_groups(&self) -> &[(Vec<NodeId>, Vec<NodeId>)] {
        &self.dep_groups
    }

    /// Returns all `NodeId`s created at or after `start_node` whose GUID runs on the MME
    /// (`"gemm"`, `"batch_gemm"`, or `"fp8_gemm_bf16"`), used to insert control barriers before
    /// Wave MME planners.
    pub fn mme_nodes_since(&self, start_node: usize) -> Vec<NodeId> {
        self.nodes
            .iter()
            .enumerate()
            .skip(start_node)
            .filter(|(_, n)| matches!(n.guid.as_str(), "gemm" | "batch_gemm" | "fp8_gemm_bf16"))
            .map(|(i, _)| NodeId(i))
            .collect()
    }

    /// Name of a tensor declared in this graph.
    pub fn tensor_name(&self, id: TensorId) -> &str {
        &self.tensors[id.0].name
    }

    /// Data type of a tensor declared in this graph.
    pub fn tensor_dtype(&self, id: TensorId) -> SynDataType {
        self.tensors[id.0].dtype
    }

    /// Extents of a tensor declared in this graph, the innermost first.
    pub fn tensor_dims(&self, id: TensorId) -> &[u64] {
        &self.tensors[id.0].dims
    }

    /// Finds a persistent tensor of this graph by name.
    pub fn find_persistent_tensor(&self, name: &str) -> Option<TensorId> {
        self.tensors
            .iter()
            .position(|t| t.section.is_some() && t.name == name)
            .map(TensorId)
    }

    /// Finds any tensor of this graph (persistent or intermediate) by name.
    pub fn find_tensor(&self, name: &str) -> Option<TensorId> {
        self.tensors
            .iter()
            .position(|t| t.name == name)
            .map(TensorId)
    }

    /// Nodes created so far.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Puts the nodes in a new creation order: node `order[i]` becomes node `i`. The graph
    /// compiler keeps the creation order of nodes that do not depend on each other, so this is
    /// how a graph with several independent bodies chooses the order its engines' queues get.
    /// `order` must be a permutation of `0..node_count()` (anything else leaves the graph as it is
    /// and returns `false`); the fingerprint follows the new order.
    pub fn reorder_nodes(&mut self, order: &[usize]) -> bool {
        let n = self.nodes.len();
        let mut seen = vec![false; n];
        if order.len() != n
            || order
                .iter()
                .any(|&i| i >= n || std::mem::replace(&mut seen[i], true))
        {
            return false;
        }
        let mut new_index = vec![0usize; n];
        for (new, &old) in order.iter().enumerate() {
            new_index[old] = new;
        }
        let mut old_nodes: Vec<Option<NodeSpec>> = self.nodes.drain(..).map(Some).collect();
        self.nodes = order
            .iter()
            .map(|&old| old_nodes[old].take().expect("permutation"))
            .collect();
        for d in &mut self.deps {
            *d = (NodeId(new_index[d.0 .0]), NodeId(new_index[d.1 .0]));
        }
        for (blk, bld) in &mut self.dep_groups {
            for n in blk.iter_mut() {
                *n = NodeId(new_index[n.0]);
            }
            for n in bld.iter_mut() {
                *n = NodeId(new_index[n.0]);
            }
        }
        for o in &mut self.node_exec_orders {
            o.0 = NodeId(new_index[o.0 .0]);
        }
        true
    }

    /// Name of the recipe this graph compiles to.
    pub fn recipe_name(&self) -> &str {
        &self.recipe_name
    }

    /// Renames the recipe of a graph that a wrapper extends after another builder created it.
    pub fn set_recipe_name(&mut self, recipe_name: impl Into<String>) {
        self.recipe_name = recipe_name.into();
    }

    pub fn set_nopm(&mut self, enabled: bool) {
        self.no_pipeline_mgmt = enabled;
    }

    /// Asks for the graph compiler's persistent-output reuse to be off for this graph (see
    /// [`Self::persistent_reuse_off`]). A graph with kept tensors compiles with it off whatever
    /// is asked here.
    pub fn set_noreuse(&mut self, enabled: bool) {
        self.no_persistent_reuse = enabled;
    }

    /// Marks persistent tensor `id` as kept: it holds rows from earlier launches that the nodes
    /// of this graph do not rewrite in full (a K/V cache: its prep kernel writes the rows of the
    /// step, the earlier rows are the context). The graph compiler treats the buffer of a
    /// persistent tensor that a node writes as free until that node runs, and may place its own
    /// tensors there; a graph with a kept tensor therefore compiles with that reuse off
    /// ([`Self::persistent_reuse_off`]). Marking the same tensor again changes nothing.
    pub fn mark_kept(&mut self, id: TensorId) {
        let t = &mut self.tensors[id.0];
        debug_assert!(t.section.is_some(), "kept tensor {} is not persistent", t.name);
        t.kept = true;
    }

    /// The tensors marked with [`Self::mark_kept`].
    pub fn kept_tensors(&self) -> u64 {
        self.tensors.iter().filter(|t| t.kept).count() as u64
    }

    /// Makes the intermediate tensors named in `names` persistent, each in a section of its own,
    /// so that a reader outside the graph (the step taps, `engine::insight`) finds their rows in a
    /// buffer the engine binds. The node that writes such a tensor is unchanged: it writes the
    /// bound buffer instead of a place the compiler picks. A name the graph does not have, or has
    /// as a persistent tensor already, is left alone. Returns the names it made persistent. The
    /// change is part of the fingerprint (the tensor's section), so a graph with exposed tensors
    /// is another recipe, and a graph without is the recipe it always was.
    pub fn expose(&mut self, names: &[String]) -> Vec<String> {
        let mut out = Vec::new();
        for i in 0..self.tensors.len() {
            if self.tensors[i].section.is_some() || !names.contains(&self.tensors[i].name) {
                continue;
            }
            let sec = self.add_persistent_section(false);
            self.tensors[i].section = Some((sec, 0));
            out.push(self.tensors[i].name.clone());
        }
        out
    }

    /// The names of the tensors marked with [`Self::mark_kept`].
    pub fn kept_names(&self) -> Vec<String> {
        self.tensors
            .iter()
            .filter(|t| t.kept)
            .map(|t| t.name.clone())
            .collect()
    }

    /// Whether this graph compiles with the graph compiler's persistent-output reuse off
    /// (`ENABLE_PERSISTENT_OUTPUT_REUSE=false`). This keeps workspace allocations out of
    /// persistent buffers. A logical operation such as concat can still make its inputs
    /// views of its output. The verified core decides (`gc_reuse_off`): off when
    /// the builder asked ([`Self::set_noreuse`]) and always off for a graph with kept tensors.
    /// Part of the fingerprint.
    pub fn persistent_reuse_off(&self) -> bool {
        crate::verified::gc_reuse_off(self.no_persistent_reuse, self.kept_tensors())
    }

    /// Compiles this graph with the graph-compiler setting `key` = `value` (see `gc_settings`),
    /// replacing any earlier value for the same key so repeated layer builders stay deduplicated.
    pub fn set_gc_setting(&mut self, key: impl Into<String>, value: impl Into<String>) {
        let key = key.into();
        let value = value.into();
        if let Some(existing) = self.gc_settings.iter_mut().find(|(k, _)| *k == key) {
            existing.1 = value;
        } else {
            self.gc_settings.push((key, value));
        }
    }

    pub fn set_graph_attr(&mut self, attr: SynGraphAttribute, value: u64) {
        self.graph_attrs.push((attr, value));
    }

    /// Records a normalized TPC-C kernel ELF hash into this graph's recipe fingerprint.
    pub fn record_kernel_elf_hash(
        &mut self,
        kernel_name: impl Into<String>,
        norm_sha256: impl Into<String>,
    ) {
        self.kernel_elf_hashes
            .push((kernel_name.into(), norm_sha256.into()));
    }

    pub fn add_persistent_section(&mut self, rmw: bool) -> SectionId {
        let id = SectionId(self.sections.len());
        self.sections.push(SectionSpec {
            persistent: true,
            rmw,
        });
        id
    }

    /// Creates a persistent tensor in its own dedicated persistent section (offset 0).
    pub fn add_persistent_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: SynDataType,
        dims: &[u64],
    ) -> TensorId {
        let sec = self.add_persistent_section(false);
        self.add_tensor_in_section(name, dtype, dims, sec, 0)
    }

    /// Returns the existing `TensorId` if a persistent tensor with `name` already exists (verifying
    /// matching dtype & dims), otherwise creates a new dedicated persistent tensor. Prevents
    /// duplicate persistent sections bound to the same HBM address (`synLaunch` status 30).
    pub fn get_or_add_persistent_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: SynDataType,
        dims: &[u64],
    ) -> TensorId {
        let name_str = name.into();
        for (i, t) in self.tensors.iter().enumerate() {
            if t.section.is_some() && t.name == name_str {
                debug_assert_eq!(t.dtype, dtype, "tensor {name_str} dtype mismatch on reuse");
                debug_assert_eq!(
                    t.dims.as_slice(),
                    dims,
                    "tensor {name_str} dims mismatch on reuse"
                );
                return TensorId(i);
            }
        }
        self.add_persistent_tensor(name_str, dtype, dims)
    }

    /// Lists all persistent tensors declared in this graph as `(name, dtype, dims, byte_size)`.
    pub fn persistent_tensor_specs(&self) -> Vec<(String, SynDataType, Vec<u64>, u64)> {
        self.tensors
            .iter()
            .filter(|t| t.section.is_some())
            .map(|t| {
                let elems: u64 = t.dims.iter().copied().fold(1u64, u64::saturating_mul);
                (
                    t.name.clone(),
                    t.dtype,
                    t.dims.clone(),
                    elems.saturating_mul(t.dtype.byte_size()),
                )
            })
            .collect()
    }

    /// Every persistent tensor declared in this graph with its section and offset: what a plan
    /// needs to give the tensors of a shared section one region.
    pub fn persistent_places(&self) -> Vec<PersistentPlace> {
        self.tensors
            .iter()
            .filter_map(|t| {
                let (section, offset) = t.section?;
                let elems: u64 = t.dims.iter().copied().fold(1u64, u64::saturating_mul);
                Some(PersistentPlace {
                    name: t.name.clone(),
                    dims: t.dims.clone(),
                    bytes: elems.saturating_mul(t.dtype.byte_size()),
                    section,
                    offset,
                })
            })
            .collect()
    }

    /// Lists all tensors (persistent and intermediate) declared in this graph as
    /// `(name, dtype, dims, byte_size)`.
    pub fn all_tensor_specs(&self) -> Vec<(String, SynDataType, Vec<u64>, u64)> {
        self.tensors
            .iter()
            .map(|t| {
                let elems: u64 = t.dims.iter().copied().fold(1u64, u64::saturating_mul);
                (
                    t.name.clone(),
                    t.dtype,
                    t.dims.clone(),
                    elems.saturating_mul(t.dtype.byte_size()),
                )
            })
            .collect()
    }

    /// Creates a persistent tensor at `byte_offset` inside a shared persistent arena section (V2-ready).
    pub fn add_tensor_in_section(
        &mut self,
        name: impl Into<String>,
        dtype: SynDataType,
        dims: &[u64],
        section: SectionId,
        byte_offset: u64,
    ) -> TensorId {
        let id = TensorId(self.tensors.len());
        self.tensors.push(TensorSpec {
            name: name.into(),
            dtype,
            dims: dims.to_vec(),
            section: Some((section, byte_offset)),
            tensor_type: SynTensorType::DataTensor,
            allow_permutation: false,
            kept: false,
        });
        id
    }

    /// Creates a compiler-placed tensor. It can occupy workspace or alias a logical view.
    pub fn add_intermediate(
        &mut self,
        name: impl Into<String>,
        dtype: SynDataType,
        dims: &[u64],
    ) -> TensorId {
        let id = TensorId(self.tensors.len());
        self.tensors.push(TensorSpec {
            name: name.into(),
            dtype,
            dims: dims.to_vec(),
            section: None,
            tensor_type: SynTensorType::DataTensor,
            allow_permutation: false,
            kept: false,
        });
        id
    }

    pub fn add_node(
        &mut self,
        guid: impl Into<String>,
        name: impl Into<String>,
        inputs: &[TensorId],
        outputs: &[TensorId],
        params: &[u8],
    ) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(NodeSpec {
            guid: guid.into(),
            name: name.into(),
            inputs: inputs.to_vec(),
            outputs: outputs.to_vec(),
            params: params.to_vec(),
        });
        id
    }

    pub fn add_dependency(&mut self, blocking: NodeId, blocked: NodeId) {
        self.deps.push((blocking, blocked));
    }

    /// Upper bound on workspace bytes needed by all declared non-persistent intermediate tensors.
    pub fn declared_intermediate_bytes(&self) -> u64 {
        self.tensors
            .iter()
            .filter(|t| t.section.is_none())
            .map(|t| {
                let elems: u64 = t.dims.iter().copied().product();
                elems.saturating_mul(t.dtype.byte_size())
            })
            .sum()
    }

    /// Stable node indices avoid conflating repeated names during offline scheduling.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn node_attributes(&self, id: NodeId) -> &[u8] {
        &self.nodes[id.0].params
    }

    /// Dependencies beyond tensor flow and dep_groups. Refuse a requested queue
    /// order until the direct planner also implements that ordering contract.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn direct_dependencies(&self) -> Result<&[(NodeId, NodeId)], String> {
        if let Some(e) = &self.build_error {
            return Err(format!("{}: {e}", self.recipe_name));
        }
        if self.user_exec_group.is_some() || !self.node_exec_orders.is_empty() {
            return Err("direct planning does not support explicit execution groups".into());
        }
        Ok(&self.deps)
    }

    /// The parameter bytes of node `name` (tests of what a graph hands a kernel).
    #[cfg(test)]
    pub fn node_params(&self, name: &str) -> Option<&[u8]> {
        self.nodes.iter().find(|n| n.name == name).map(|n| n.params.as_slice())
    }

    /// Control-dependency edges as `(blocking_name, blocked_name)` pairs (tests of serialization).
    #[cfg(test)]
    pub fn dep_pairs(&self) -> Vec<(&str, &str)> {
        self.deps
            .iter()
            .map(|&(a, b)| (self.nodes[a.0].name.as_str(), self.nodes[b.0].name.as_str()))
            .collect()
    }

    /// Drops every node that leads to nothing `wanted`. `wanted` takes a tensor's name and whether
    /// it is persistent. A node stays when it writes a wanted tensor, or when a node that stays
    /// reads one of its outputs or waits for it.
    // TODO(rusty-bends-overhaul): every producer and every blocking predecessor of a kept node is
    // kept, so a kept node computes what it computed in the full graph.
    pub fn retain_leading_to(&mut self, wanted: impl Fn(&str, bool) -> bool) {
        let mut writers: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for (i, n) in self.nodes.iter().enumerate() {
            for t in &n.outputs {
                writers.entry(t.0).or_default().push(i);
            }
        }
        let mut before = vec![Vec::new(); self.nodes.len()];
        let groups = self.dep_groups.iter().flat_map(|(a, b)| a.iter().flat_map(move |&a| b.iter().map(move |&b| (a, b))));
        for (a, b) in self.deps.iter().copied().chain(groups) {
            before[b.0].push(a.0);
        }
        let mut keep = vec![false; self.nodes.len()];
        let mut open: Vec<usize> = (0..self.nodes.len())
            .filter(|&i| {
                self.nodes[i].outputs.iter().any(|t| {
                    let t = &self.tensors[t.0];
                    wanted(&t.name, t.section.is_some_and(|(s, _)| self.sections[s.0].persistent))
                })
            })
            .collect();
        while let Some(i) = open.pop() {
            if std::mem::replace(&mut keep[i], true) {
                continue;
            }
            open.extend(before[i].iter().copied());
            open.extend(self.nodes[i].inputs.iter().filter_map(|t| writers.get(&t.0)).flatten().copied());
        }
        let mut next = 0;
        let moved: Vec<Option<NodeId>> = keep
            .iter()
            .map(|&k| {
                next += usize::from(k);
                k.then(|| NodeId(next - 1))
            })
            .collect();
        let mut index = 0;
        self.nodes.retain(|_| {
            index += 1;
            keep[index - 1]
        });
        let to = |n: &NodeId| moved[n.0];
        self.deps = self.deps.iter().filter_map(|(a, b)| Some((to(a)?, to(b)?))).collect();
        self.node_exec_orders = self.node_exec_orders.iter().filter_map(|&(n, g, i)| Some((to(&n)?, g, i))).collect();
        self.dep_groups = self
            .dep_groups
            .iter()
            .map(|(a, b)| (a.iter().filter_map(to).collect(), b.iter().filter_map(to).collect()))
            .filter(|(a, b): &(Vec<_>, Vec<_>)| !a.is_empty() && !b.is_empty())
            .collect();
    }

    /// Read-only view of every node with the names, dims and byte sizes of its tensors, for
    /// host-side byte / FLOP models (live profiling). Never changes the graph or its fingerprint.
    pub fn node_io_views(&self) -> Vec<NodeIoView<'_>> {
        self.nodes.iter().map(|n| self.node_view(n)).collect()
    }

    /// The first node called `name`, as [`Self::node_io_views`] shows it, without a view of the others.
    pub fn node_io_view(&self, name: &str) -> Option<NodeIoView<'_>> {
        self.nodes.iter().find(|n| n.name == name).map(|n| self.node_view(n))
    }

    /// The names of all nodes, in order.
    pub fn node_names(&self) -> impl Iterator<Item = &str> {
        self.nodes.iter().map(|n| n.name.as_str())
    }

    fn node_view<'a>(&'a self, n: &'a NodeSpec) -> NodeIoView<'a> {
        let view = |id: &TensorId| {
            let t = &self.tensors[id.0];
            let elems: u64 = t.dims.iter().copied().product();
            TensorView {
                id: id.0,
                name: t.name.as_str(),
                dims: t.dims.as_slice(),
                bytes: elems.saturating_mul(t.dtype.byte_size()),
                persistent: t.section.is_some(),
                dtype: t.dtype,
            }
        };
        NodeIoView {
            guid: n.guid.as_str(),
            name: n.name.as_str(),
            inputs: n.inputs.iter().map(view).collect(),
            outputs: n.outputs.iter().map(view).collect(),
        }
    }

    /// Computes a deterministic SHA-256 fingerprint covering 100% of sections, tensors, nodes,
    /// params, dependencies, compiler attributes, and normalized kernel ELF hashes.
    pub fn fingerprint(&self, driver_version: &str) -> String {
        let mut h = Sha256::new();
        h.update_str("gaudium-rust-graph-fp-v1");
        h.update_str(driver_version);
        h.update_u64(self.device_type as u64);
        h.update_u64(u64::from(self.no_pipeline_mgmt));
        // (the decision, not the request or the marks: a graph without kept tensors keeps the key
        // it had before the marks existed)
        h.update_u64(u64::from(self.persistent_reuse_off()));

        h.update_u64(self.graph_attrs.len() as u64);
        for &(a, v) in &self.graph_attrs {
            h.update_u64(a as u64);
            h.update_u64(v);
        }

        h.update_u64(self.sections.len() as u64);
        for s in &self.sections {
            h.update_u64(u64::from(s.persistent));
            h.update_u64(u64::from(s.rmw));
        }

        h.update_u64(self.tensors.len() as u64);
        for t in &self.tensors {
            h.update_str(&t.name);
            h.update_u64(t.dtype as u64);
            h.update_u64(t.tensor_type as u64);
            h.update_u64(u64::from(t.allow_permutation));
            h.update_u64(t.dims.len() as u64);
            for &d in &t.dims {
                h.update_u64(d);
            }
            match t.section {
                None => h.update_u64(0),
                Some((sid, off)) => {
                    h.update_u64(1);
                    h.update_u64(sid.0 as u64);
                    h.update_u64(off);
                }
            }
        }

        h.update_u64(self.nodes.len() as u64);
        for n in &self.nodes {
            h.update_str(&n.guid);
            h.update_str(&n.name);
            h.update_u64(n.inputs.len() as u64);
            for &i in &n.inputs {
                h.update_u64(i.0 as u64);
            }
            h.update_u64(n.outputs.len() as u64);
            for &o in &n.outputs {
                h.update_u64(o.0 as u64);
            }
            h.update_u64(n.params.len() as u64);
            h.update(&n.params);
        }

        h.update_u64(self.deps.len() as u64);
        for &(a, b) in &self.deps {
            h.update_u64(a.0 as u64);
            h.update_u64(b.0 as u64);
        }

        let uses_wave = self.mme_rtr_cur.is_some();
        let elfs: Vec<&(String, String)> = self
            .kernel_elf_hashes
            .iter()
            .filter(|(k, _)| uses_wave || !crate::engine::mme_moe::is_mme_wave_only_hash_key(k))
            .collect();
        h.update_u64(elfs.len() as u64);
        for (k, d) in elfs {
            h.update_str(k);
            h.update_str(d);
        }
        if let Some(g) = self.user_exec_group {
            h.update_str("user-exec-order");
            h.update_u64(u64::from(g));
        }
        if !self.node_exec_orders.is_empty() {
            h.update_str("node-exec-orders");
            h.update_u64(self.node_exec_orders.len() as u64);
            for &(n, g, i) in &self.node_exec_orders {
                h.update_u64(n.0 as u64);
                h.update_u64(u64::from(g));
                h.update_u64(u64::from(i));
            }
        }
        // graphs without extra compiler settings keep the keys they had before the field existed
        if !self.gc_settings.is_empty() {
            h.update_str("gc-settings");
            h.update_u64(self.gc_settings.len() as u64);
            for (k, v) in &self.gc_settings {
                h.update_str(k);
                h.update_str(v);
            }
        }
        if !self.dep_groups.is_empty() {
            h.update_str("dep-groups");
            h.update_u64(self.dep_groups.len() as u64);
            for (blk, bld) in &self.dep_groups {
                h.update_u64(blk.len() as u64);
                for &n in blk {
                    h.update_u64(n.0 as u64);
                }
                h.update_u64(bld.len() as u64);
                for &n in bld {
                    h.update_u64(n.0 as u64);
                }
            }
        }
        h.finalize_hex()
    }

    /// Compiles (or loads from `cache`) this graph into a `CompiledRecipe`, immediately calling
    /// `synGraphDestroy` so compiler IR is never retained in host RAM (`AGENTS.md` §8).
    pub fn compile(
        &self,
        api: Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
    ) -> Result<CompiledRecipe, SynapseError> {
        self.refuse_failed_build()?;
        let fp = self.fingerprint(driver_version);
        if let Some(recipe) = self.load_cached_fp(&api, cache, &fp, true)? {
            return Ok(recipe);
        }
        let writer = if cache.is_enabled() {
            let lock = if cache.requires_writes() {
                cache.compile_lock_until(
                    &fp,
                    std::time::Instant::now() + std::time::Duration::from_secs(2),
                    crate::signals::term_requested,
                )
            } else {
                cache.try_compile_lock(&fp)
            };
            match lock {
                Ok(lock) => lock,
                Err(e) if cache.requires_writes() => {
                    return Err(SynapseError::InvalidArg(format!(
                        "recipe cache lock for {}: {e}", self.recipe_name
                    )));
                }
                Err(e) => {
                    eprintln!("[gaudium] recipe cache lock for {}: {e}", self.recipe_name);
                    None
                }
            }
        } else {
            None
        };
        // Another writer may have published between the two observations. On contention
        // the foreground compiles immediately and uses its handle without publishing.
        if cache.is_enabled() {
            if let Some(recipe) = self.load_cached_fp(&api, cache, &fp, true)? {
                return Ok(recipe);
            }
        }
        if writer.is_none() && cache.requires_writes() {
            let reason = if crate::signals::term_requested() {
                "off-card build interrupted while waiting for a recipe writer"
            } else {
                "recipe cache writer still busy after two seconds; retry the off-card build"
            };
            return Err(SynapseError::InvalidArg(format!("{}: {reason}", self.recipe_name)));
        }
        let recipe = self.compile_graph(api, fp)?;
        if let Some(writer) = writer {
            match self.save_recipe(cache, &writer, &recipe) {
                Ok(()) => cache.mark_in_use(&self.recipe_name, &recipe.fingerprint),
                Err(e) if cache.requires_writes() => {
                    return Err(SynapseError::InvalidArg(format!("save recipe {}: {e}", self.recipe_name)));
                }
                Err(e) => eprintln!("[gaudium] save recipe {}: {e}", self.recipe_name),
            }
        }
        Ok(recipe)
    }

    /// Preparation leaves cache entries evictable. It verifies existing files without
    /// deserializing them and checks the sealed workspace before publishing a new recipe.
    pub(crate) fn prepare_cache(
        &self,
        dev: &HpuDevice,
        cache: &RecipeCache,
        driver_version: &str,
    ) -> Result<crate::engine::PreparedDecodeRecipe, SynapseError> {
        use crate::engine::PreparedDecodeRecipe::*;
        let cache_error = |e| SynapseError::InvalidArg(format!("recipe cache for {}: {e}", self.recipe_name));
        let fp = self.fingerprint(driver_version);
        if cache.contains_verified(&self.recipe_name, &fp) {
            return Ok(Cached);
        }
        if !cache.is_enabled() {
            return Err(SynapseError::InvalidArg("recipe cache is disabled".into()));
        }
        let Some(writer) = cache.try_compile_lock(&fp).map_err(cache_error)? else {
            return Ok(Contended);
        };
        if cache.contains_verified(&self.recipe_name, &fp) {
            return Ok(Cached);
        }
        let mut recipe = self.compile_graph(Arc::clone(dev.api()), fp)?;
        recipe.bind_shared_workspace(dev)?;
        self.save_recipe(cache, &writer, &recipe).map_err(cache_error)?;
        Ok(Built)
    }

    fn save_recipe(
        &self,
        cache: &RecipeCache,
        writer: &super::recipe_cache::CompileLock,
        recipe: &CompiledRecipe,
    ) -> std::io::Result<()> {
        cache.publish(writer, &self.recipe_name, &recipe.fingerprint, |path| {
            let path = CString::new(path.as_os_str().as_encoded_bytes())?;
            let st = unsafe { (recipe.api.syn_recipe_serialize)(recipe.handle, path.as_ptr()) };
            if st == 0 {
                Ok(())
            } else {
                Err(std::io::Error::other(format!("synRecipeSerialize returned {st}")))
            }
        })
    }

    fn compile_graph(&self, api: Arc<SynapseApi>, fp: String) -> Result<CompiledRecipe, SynapseError> {
        let placement_since = std::time::SystemTime::now();
        let mut guard = RecipeGuard::new();

        // 2. Cache miss: check GC_KERNEL_PATH before invoking graph compiler so failures are actionable
        if std::env::var("GC_KERNEL_PATH")
            .map(|v| v.trim().is_empty())
            .unwrap_or(true)
        {
            return Err(SynapseError::InvalidArg(
                "GC_KERNEL_PATH is unset; set GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so (plus any custom TPC glue .so)".into(),
            ));
        }

        // Apply compiler settings, construct graph, compile, and DESTROY graph immediately
        let no_persistent_reuse = self.persistent_reuse_off();
        let use_exp = self.no_pipeline_mgmt || no_persistent_reuse || !self.gc_settings.is_empty();
        if use_exp {
            let k = CString::new("ENABLE_EXPERIMENTAL_FLAGS").unwrap();
            let v = CString::new("true").unwrap();
            let _ = unsafe { (api.syn_configuration_set)(k.as_ptr(), v.as_ptr()) };
        }
        if self.no_pipeline_mgmt {
            let k = CString::new("ENABLE_PIPELINE_MANAGEMENT").unwrap();
            let v = CString::new("false").unwrap();
            let _ = unsafe { (api.syn_configuration_set)(k.as_ptr(), v.as_ptr()) };
        }

        // extra settings: remember what each one was, so the next compile sees the defaults again
        let mut gc_saved: Vec<(CString, Option<CString>)> = Vec::new();
        for (key, value) in &self.gc_settings {
            let (Ok(k), Ok(v)) = (CString::new(key.as_str()), CString::new(value.as_str())) else {
                continue;
            };
            let mut buf = vec![0u8; 256];
            let st = unsafe {
                (api.syn_configuration_get)(k.as_ptr(), buf.as_mut_ptr().cast(), buf.len() as u64)
            };
            let old = (st == 0)
                .then(|| buf.iter().position(|&b| b == 0).map(|n| buf[..n].to_vec()))
                .flatten()
                .and_then(|b| CString::new(b).ok());
            let st = unsafe { (api.syn_configuration_set)(k.as_ptr(), v.as_ptr()) };
            if st != 0 {
                eprintln!("[gaudium] graph compiler setting {key}={value} was refused (status {st})");
            } else if std::env::var_os("GAUDIUM_GC_TRACE").is_some() {
                eprintln!(
                    "[gaudium] graph compiler setting {key}: {} -> {value} ({})",
                    old.as_ref().map(|c| c.to_string_lossy().into_owned()).unwrap_or_else(|| "?".into()),
                    self.recipe_name
                );
            }
            gc_saved.push((k, old));
        }
        // after the extra settings, so that none of them (`GAUDIUM_GC_SET`) turns the reuse back on
        // for a graph the verified rule keeps it off for
        if no_persistent_reuse {
            let k = CString::new("ENABLE_PERSISTENT_OUTPUT_REUSE").unwrap();
            let v = CString::new("false").unwrap();
            let _ = unsafe { (api.syn_configuration_set)(k.as_ptr(), v.as_ptr()) };
        }

        let mut graph: SynGraphHandle = std::ptr::null_mut();
        let compile_result = syn_check("synGraphCreate", unsafe {
            (api.syn_graph_create)(&mut graph, self.device_type as u32)
        })
        .and_then(|()| {
            let result = self.build_and_compile_graph(&api, graph);
            // Always destroy the graph before doing anything else with the recipe.
            unsafe { (api.syn_graph_destroy)(graph) };
            result
        });

        // Restore compiler toggles if modified
        for (k, old) in gc_saved.iter().rev() {
            if let Some(v) = old {
                let _ = unsafe { (api.syn_configuration_set)(k.as_ptr(), v.as_ptr()) };
            }
        }
        if self.no_pipeline_mgmt {
            let k = CString::new("ENABLE_PIPELINE_MANAGEMENT").unwrap();
            let v = CString::new("true").unwrap();
            let _ = unsafe { (api.syn_configuration_set)(k.as_ptr(), v.as_ptr()) };
        }
        if no_persistent_reuse {
            let k = CString::new("ENABLE_PERSISTENT_OUTPUT_REUSE").unwrap();
            let v = CString::new("true").unwrap();
            let _ = unsafe { (api.syn_configuration_set)(k.as_ptr(), v.as_ptr()) };
        }
        if use_exp {
            let k = CString::new("ENABLE_EXPERIMENTAL_FLAGS").unwrap();
            let v = CString::new("false").unwrap();
            let _ = unsafe { (api.syn_configuration_set)(k.as_ptr(), v.as_ptr()) };
        }

        let handle = compile_result?;
        // `--check-placement`: no workspace tensor of the compiler's inside a kept tensor
        if let Some(dir) = super::placement::dir() {
            let kept = self.kept_names();
            if let Err(e) =
                super::placement::check_compiled(dir, &self.recipe_name, &kept, placement_since)
            {
                unsafe {
                    (api.syn_recipe_destroy)(handle);
                }
                return Err(SynapseError::InvalidArg(e));
            }
        }
        guard.compile();

        match CompiledRecipe::from_handle(Arc::clone(&api), handle, guard, self.recipe_name.clone(), fp, false) {
            Ok(recipe) => Ok(recipe),
            Err(e) => {
                unsafe { (api.syn_recipe_destroy)(handle) };
                Err(e)
            }
        }
    }

    /// Loads this graph's recipe from `cache` when it is there (verified file), without ever
    /// invoking the graph compiler: `Ok(None)` on a miss. For recipes that are worth having ready
    /// but not worth a compile now.
    pub fn load_cached(
        &self,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
    ) -> Result<Option<CompiledRecipe>, SynapseError> {
        self.load_cached_with_hold(api, cache, driver_version, true)
    }

    pub(crate) fn load_cached_with_hold(
        &self,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        hold: bool,
    ) -> Result<Option<CompiledRecipe>, SynapseError> {
        self.refuse_failed_build()?;
        self.load_cached_fp(api, cache, &self.fingerprint(driver_version), hold)
    }

    fn load_cached_fp(
        &self,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        fp: &str,
        hold: bool,
    ) -> Result<Option<CompiledRecipe>, SynapseError> {
        if super::placement::dir().is_some() {
            return Ok(None);
        }
        let Some(cached_path) = (if hold {
            cache.lookup_verified(&self.recipe_name, fp)
        } else {
            cache.lookup_verified_readonly(&self.recipe_name, fp)
        }) else {
            return Ok(None);
        };
        let cpath = CString::new(cached_path.to_string_lossy().as_bytes())
            .map_err(|e| SynapseError::InvalidArg(e.to_string()))?;
        let mut handle: SynRecipeHandle = std::ptr::null_mut();
        // A trim in another process may remove the file after `lookup_verified` checked it: the
        // load then fails and this is a cache miss (the caller compiles), never a partial read.
        let st = unsafe { (api.syn_recipe_deserialize)(&mut handle, cpath.as_ptr()) };
        if st != 0 || handle.is_null() {
            return Ok(None);
        }
        let mut guard = RecipeGuard::new();
        guard.compile();
        CompiledRecipe::from_handle(
            Arc::clone(api),
            handle,
            guard,
            self.recipe_name.clone(),
            fp.to_owned(),
            true,
        )
        .map(Some)
    }

    fn build_and_compile_graph(
        &self,
        api: &SynapseApi,
        graph: SynGraphHandle,
    ) -> Result<SynRecipeHandle, SynapseError> {
        if !self.graph_attrs.is_empty() {
            let attrs: Vec<u32> = self.graph_attrs.iter().map(|&(a, _)| a as u32).collect();
            let vals: Vec<u64> = self.graph_attrs.iter().map(|&(_, v)| v).collect();
            syn_check("synGraphSetAttribute", unsafe {
                (api.syn_graph_set_attribute)(
                    graph,
                    attrs.as_ptr(),
                    vals.as_ptr(),
                    attrs.len() as u32,
                )
            })?;
        }

        let mut sec_handles: Vec<SynSectionHandle> = Vec::with_capacity(self.sections.len());
        for s in &self.sections {
            let mut sh: SynSectionHandle = std::ptr::null_mut();
            syn_check("synSectionCreate", unsafe {
                (api.syn_section_create)(&mut sh, 0, graph)
            })?;
            syn_check("synSectionSetPersistent", unsafe {
                (api.syn_section_set_persistent)(sh, s.persistent)
            })?;
            if s.rmw {
                syn_check("synSectionSetRMW", unsafe {
                    (api.syn_section_set_rmw)(sh, true)
                })?;
            }
            sec_handles.push(sh);
        }

        let mut tensor_handles: Vec<SynTensor> = Vec::with_capacity(self.tensors.len());
        for t in &self.tensors {
            if t.dims.is_empty() || t.dims.len() > HABANA_DIM_MAX {
                return Err(SynapseError::InvalidArg(format!(
                    "tensor {} invalid rank {}",
                    t.name,
                    t.dims.len()
                )));
            }
            let cname = CString::new(t.name.as_str())
                .map_err(|e| SynapseError::InvalidArg(e.to_string()))?;
            let mut th: SynTensor = std::ptr::null_mut();
            syn_check("synTensorHandleCreate", unsafe {
                (api.syn_tensor_handle_create)(&mut th, graph, t.tensor_type as u32, cname.as_ptr())
            })?;

            let mut geom = SynTensorGeometry {
                sizes: [0; HABANA_DIM_MAX],
                dims: t.dims.len() as u32,
            };
            for (i, &d) in t.dims.iter().enumerate() {
                geom.sizes[i] = d;
            }
            syn_check("synTensorSetGeometry", unsafe {
                (api.syn_tensor_set_geometry)(th, &geom, SynGeometryType::MaxSizes as u32)
            })?;

            syn_check("synTensorSetDeviceDataType", unsafe {
                (api.syn_tensor_set_device_data_type)(th, t.dtype as u32)
            })?;

            syn_check("synTensorSetAllowPermutation", unsafe {
                (api.syn_tensor_set_allow_permutation)(th, i8::from(t.allow_permutation))
            })?;

            if let Some((sid, off)) = t.section {
                syn_check("synTensorAssignToSection", unsafe {
                    (api.syn_tensor_assign_to_section)(th, sec_handles[sid.0], off)
                })?;
            }
            tensor_handles.push(th);
        }

        let mut node_ids: Vec<SynNodeId> = Vec::with_capacity(self.nodes.len());
        for n in &self.nodes {
            let cguid = CString::new(n.guid.as_str())
                .map_err(|e| SynapseError::InvalidArg(e.to_string()))?;
            let cname = CString::new(n.name.as_str())
                .map_err(|e| SynapseError::InvalidArg(e.to_string()))?;
            let ins: Vec<SynTensor> = n.inputs.iter().map(|i| tensor_handles[i.0]).collect();
            let outs: Vec<SynTensor> = n.outputs.iter().map(|o| tensor_handles[o.0]).collect();
            let mut nid: SynNodeId = 0;
            let p_ptr = if n.params.is_empty() {
                std::ptr::null()
            } else {
                n.params.as_ptr() as *const std::ffi::c_void
            };
            syn_check("synNodeCreateWithId", unsafe {
                (api.syn_node_create_with_id)(
                    graph,
                    ins.as_ptr(),
                    outs.as_ptr(),
                    ins.len() as u32,
                    outs.len() as u32,
                    p_ptr,
                    n.params.len() as std::ffi::c_uint,
                    cguid.as_ptr(),
                    cname.as_ptr(),
                    &mut nid,
                    std::ptr::null(),
                    std::ptr::null(),
                )
            })?;
            node_ids.push(nid);
        }

        if self.user_exec_group.is_some() || !self.node_exec_orders.is_empty() {
            let set = api.syn_node_set_user_programmability.ok_or_else(|| {
                SynapseError::InvalidArg(
                    "this SDK has no synNodeSetUserProgrammability (user execution order)".into(),
                )
            })?;
            let whole = self
                .user_exec_group
                .into_iter()
                .flat_map(|g| (0..node_ids.len()).map(move |i| (NodeId(i), g, i as u32)));
            for (node, group, index) in whole.chain(self.node_exec_orders.iter().copied()) {
                let order = SynUserExecOrder {
                    group_id: group,
                    execution_ordered_index: index,
                };
                let up = SynUserProgrammability {
                    user_exec_order: &order,
                    user_bundling: std::ptr::null(),
                };
                syn_check("synNodeSetUserProgrammability", unsafe {
                    set(graph, node_ids[node.0], &up)
                })?;
            }
        }

        for &(blocking, blocked) in &self.deps {
            let b0 = node_ids[blocking.0];
            let b1 = node_ids[blocked.0];
            syn_check("synNodeDependencySet", unsafe {
                (api.syn_node_dependency_set)(graph, &b0, &b1, 1, 1)
            })?;
        }
        for (blk, bld) in &self.dep_groups {
            let b0: Vec<SynNodeId> = blk.iter().map(|n| node_ids[n.0]).collect();
            let b1: Vec<SynNodeId> = bld.iter().map(|n| node_ids[n.0]).collect();
            syn_check("synNodeDependencySet", unsafe {
                (api.syn_node_dependency_set)(
                    graph,
                    b0.as_ptr(),
                    b1.as_ptr(),
                    b0.len() as u32,
                    b1.len() as u32,
                )
            })?;
        }

        let cname = CString::new(self.recipe_name.as_str())
            .map_err(|e| SynapseError::InvalidArg(e.to_string()))?;
        let mut recipe: SynRecipeHandle = std::ptr::null_mut();
        // the live record shows this compile while it runs (`busy`): a card-lock watchdog stops
        // an engine whose one compile runs far past any real one
        let busy = crate::live_report::busy(format!("compile recipe {}", self.recipe_name));
        let compile_st = unsafe {
            (api.syn_graph_compile)(&mut recipe, graph, cname.as_ptr(), std::ptr::null())
        };
        drop(busy);

        // Clean up temporary tensor and section handles before returning (graph itself is destroyed by caller)
        for th in tensor_handles {
            unsafe {
                (api.syn_tensor_destroy)(th);
            }
        }
        for sh in sec_handles {
            unsafe {
                (api.syn_section_destroy)(sh);
            }
        }

        syn_check("synGraphCompile", compile_st)?;
        Ok(recipe)
    }
}

/// Compiled SynapseAI recipe with verified Bend 2 `RecipeGuard` and retrieved launch metadata.
pub struct CompiledRecipe {
    api: Arc<SynapseApi>,
    handle: SynRecipeHandle,
    guard: RecipeGuard,
    pub name: String,
    pub fingerprint: String,
    pub from_cache: bool,
    pub ws_size: u64,
    ws_addr: u64,
    tensors: Vec<RetrievedTensorDesc>,
    raw_infos: Vec<SynRetrievedLaunchTensorInfoExt>,
    /// Set on first launch to the owning device's sticky undrained flag so teardown skips
    /// `synRecipeDestroy` while an undrained stream could still reference this recipe.
    dev_undrained: OnceLock<Arc<AtomicBool>>,
}

impl CompiledRecipe {
    /// Abandons the compiled recipe handle on unconfirmed device teardown so `Drop` will not
    /// call `synRecipeDestroy` while device streams could still reference it.
    pub fn leak_for_device_teardown(&mut self) {
        self.handle = std::ptr::null_mut();
    }
    pub(crate) fn from_handle(
        api: Arc<SynapseApi>,
        handle: SynRecipeHandle,
        guard: RecipeGuard,
        name: String,
        fingerprint: String,
        from_cache: bool,
    ) -> Result<Self, SynapseError> {
        let mut ws_size = 0u64;
        syn_check("synWorkspaceGetSize", unsafe {
            (api.syn_workspace_get_size)(&mut ws_size, handle)
        })?;

        let mut count = 0u32;
        syn_check("synTensorRetrieveLaunchAmount", unsafe {
            (api.syn_tensor_retrieve_launch_amount)(handle, &mut count)
        })?;

        let mut ids = vec![0u64; count as usize];
        if count > 0 {
            syn_check("synTensorRetrieveLaunchIds", unsafe {
                (api.syn_tensor_retrieve_launch_ids)(handle, ids.as_mut_ptr(), count)
            })?;
        }

        let mut raw_infos = vec![SynRetrievedLaunchTensorInfoExt::default(); count as usize];
        for (info, &id) in raw_infos.iter_mut().zip(&ids) {
            info.tensor_id = id;
        }
        if count > 0 {
            syn_check("synTensorRetrieveLaunchInfoByIdExt", unsafe {
                (api.syn_tensor_retrieve_launch_info_by_id_ext)(
                    handle,
                    count,
                    raw_infos.as_mut_ptr(),
                )
            })?;
        }

        let tensors: Vec<RetrievedTensorDesc> = raw_infos
            .iter()
            .map(|r| RetrievedTensorDesc {
                name: r.name_str(),
                tensor_id: r.tensor_id,
                section_id: r.tensor_section_id,
                offset_in_section: r.tensor_offset_in_section,
                is_input: r.is_input != 0,
                dtype: r.tensor_data_type,
                dims: r.tensor_max_size[..(r.tensor_dims as usize).min(HABANA_DIM_MAX)].to_vec(),
            })
            .collect();

        Ok(Self {
            api,
            handle,
            guard,
            name,
            fingerprint,
            from_cache,
            ws_size,
            ws_addr: 0,
            tensors,
            raw_infos,
            dev_undrained: OnceLock::new(),
        })
    }

    pub fn tensors(&self) -> &[RetrievedTensorDesc] {
        &self.tensors
    }

    /// Binds this recipe to the device's pre-planned shared workspace pool (verified via `RecipeGuard`).
    pub fn bind_shared_workspace(&mut self, dev: &HpuDevice) -> Result<(), SynapseError> {
        let (pool_addr, pool_size) = dev.shared_workspace();
        self.guard
            .bind_shared_workspace(self.ws_size, pool_size)
            .map_err(|e| {
                SynapseError::Guard(format!("recipe {} workspace bind failed: {e:?}", self.name))
            })?;
        self.ws_addr = if self.ws_size > 0 { pool_addr } else { 0 };
        Ok(())
    }

    /// Pre-validates a fixed binding map once (`verify_launch_bindings`) and materializes the
    /// `SynLaunchTensorInfoExt` array so hot decode loops launch with zero per-step map lookups
    /// or heap allocations.
    pub fn prepare_launch(
        &self,
        bindings: &BTreeMap<String, u64>,
    ) -> Result<PreparedLaunch, SynapseError> {
        verify_launch_bindings(&self.tensors, bindings, self.ws_size, self.ws_addr).map_err(
            |e| SynapseError::Guard(format!("recipe {} binding check failed: {e:?}", self.name)),
        )?;
        let mut launch_infos: Vec<SynLaunchTensorInfoExt> =
            Vec::with_capacity(self.raw_infos.len());
        for (raw, desc) in self.raw_infos.iter().zip(&self.tensors) {
            let addr = *bindings.get(&desc.name).expect("verified bound");
            launch_infos.push(SynLaunchTensorInfoExt {
                tensor_name: std::ptr::null(),
                tensor_address: addr,
                tensor_type: raw.tensor_type,
                tensor_size: raw.tensor_max_size,
                tensor_id: raw.tensor_id,
            });
        }
        Ok(PreparedLaunch {
            recipe_name: self.name.clone(),
            launch_infos,
        })
    }

    /// Launches a pre-validated `PreparedLaunch` (zero map lookups, zero allocations), still
    /// enforcing live `DeviceGuard` and `RecipeGuard` checks.
    pub fn launch_prepared(
        &self,
        dev: &HpuDevice,
        prepared: &PreparedLaunch,
    ) -> Result<(), SynapseError> {
        if dev.is_undrained() {
            return Err(SynapseError::Guard(format!(
                "recipe {} launch refused: device stream drainage is unconfirmed",
                self.name
            )));
        }
        dev.guard()
            .check_launch()
            .map_err(|e| SynapseError::Guard(format!("device launch refused: {e:?}")))?;
        self.guard.check_launch().map_err(|e| {
            SynapseError::Guard(format!("recipe {} launch refused: {e:?}", self.name))
        })?;
        if self.dev_undrained.get().is_none() {
            let _ = self.dev_undrained.set(dev.undrained_flag());
        }
        debug_assert_eq!(prepared.recipe_name, self.name);
        syn_check("synLaunchWithExternalEventsExt", unsafe {
            (self.api.syn_launch_with_external_events_ext)(
                dev.compute_stream(),
                prepared.launch_infos.as_ptr(),
                prepared.launch_infos.len() as u32,
                self.ws_addr,
                self.handle,
                std::ptr::null_mut(),
                0,
                0,
            )
        })
    }

    /// Checked launch enforcing `DeviceGuard`, `RecipeGuard`, complete bindings, and section exclusivity.
    pub fn launch_checked(
        &self,
        dev: &HpuDevice,
        bindings: &BTreeMap<String, u64>,
    ) -> Result<(), SynapseError> {
        let prepared = self.prepare_launch(bindings)?;
        self.launch_prepared(dev, &prepared)
    }

    /// Serializes this live `self.handle` directly into a newly created private (`0700`) temporary
    /// directory and reads back the exact bytes corresponding to the compiled recipe being launched
    /// (avoiding both cache-file TOCTOU and predictable shared-temp-file races).
    pub fn serialized_bytes(&self) -> Result<Vec<u8>, SynapseError> {
        use std::os::unix::fs::DirBuilderExt;

        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let pid = std::process::id();
        let base = std::env::temp_dir();
        let mut dir_path = None;
        for attempt in 0..64u32 {
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0u128, |d| d.as_nanos());
            let cand = base.join(format!("gaudium-mme-rec-{pid}-{seq}-{nanos}-{attempt}"));
            match std::fs::DirBuilder::new().mode(0o700).create(&cand) {
                Ok(()) => {
                    dir_path = Some(cand);
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(SynapseError::InvalidArg(format!(
                        "create private temp dir for recipe serialization: {e}"
                    )));
                }
            }
        }
        let guard = TempDirGuard(dir_path.ok_or_else(|| {
            SynapseError::InvalidArg(
                "failed to create unique private temp dir for recipe serialization".into(),
            )
        })?);
        let tmp = guard.0.join("recipe.bin");
        let cpath = CString::new(tmp.to_string_lossy().as_bytes())
            .map_err(|e| SynapseError::InvalidArg(e.to_string()))?;
        let st = unsafe { (self.api.syn_recipe_serialize)(self.handle, cpath.as_ptr()) };
        if st != 0 {
            syn_check("synRecipeSerialize", st)?;
        }
        std::fs::read(&tmp)
            .map_err(|e| SynapseError::InvalidArg(format!("read serialized recipe: {e}")))
    }
}

// SAFETY: a `CompiledRecipe` exclusively owns its recipe handle and launch metadata; the
// SynapseAI calls made through it are thread-safe, so the owner may move to another thread.
unsafe impl Send for CompiledRecipe {}

/// One cache lookup: the recipe, `None` on a miss, or the error of a failed load.
pub type CachedRecipe = Result<Option<CompiledRecipe>, SynapseError>;

/// Loads the recipes of `n` graphs from `cache` on up to `threads` threads; `build(i)` describes
/// graph `i`. Entry `i` is `Ok(None)` when that recipe is not in the cache. Nothing is compiled.
///
/// Graph description, fingerprint, file verification and deserialization of one recipe are
/// independent of every other recipe's, so a start-up that takes hundreds of cached recipes does
/// not have to do them one after another.
pub fn load_cached_parallel<F>(
    n: usize,
    threads: usize,
    api: &Arc<SynapseApi>,
    cache: &RecipeCache,
    driver_version: &str,
    build: F,
) -> Vec<CachedRecipe>
where
    F: Fn(usize) -> GraphBuilder + Sync,
{
    load_cached_parallel_held(n, threads, api, cache, driver_version, build, |_| true)
}

/// Like [`load_cached_parallel`], but registers an entry as held in `IN_USE` and updates its
/// recency sidecar only when `hold(i)` is true (non-resident inspection entries stay evictable).
pub(crate) fn load_cached_parallel_held<F, H>(
    n: usize,
    threads: usize,
    api: &Arc<SynapseApi>,
    cache: &RecipeCache,
    driver_version: &str,
    build: F,
    hold: H,
) -> Vec<CachedRecipe>
where
    F: Fn(usize) -> GraphBuilder + Sync,
    H: Fn(usize) -> bool + Sync,
{
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let slots: Vec<Mutex<Option<CachedRecipe>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let work = || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        let res = build(i).load_cached_with_hold(api, cache, driver_version, hold(i));
        *slots[i].lock().unwrap_or_else(|p| p.into_inner()) = Some(res);
    };
    let threads = threads.clamp(1, n.max(1));
    if threads == 1 {
        work();
    } else {
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(work);
            }
        });
    }
    slots
        .into_iter()
        .map(|m| {
            m.into_inner()
                .unwrap_or_else(|p| p.into_inner())
                .unwrap_or(Ok(None))
        })
        .collect()
}

/// Threads for [`load_cached_parallel`] on this host.
pub fn recipe_load_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8)
}

/// Pre-validated launch descriptor for zero-allocation hot-path recipe launches.
pub struct PreparedLaunch {
    recipe_name: String,
    launch_infos: Vec<SynLaunchTensorInfoExt>,
}

impl Drop for CompiledRecipe {
    fn drop(&mut self) {
        if !self.handle.is_null()
            && !self
                .dev_undrained
                .get()
                .is_some_and(|u| u.load(Ordering::Acquire))
        {
            unsafe {
                (self.api.syn_recipe_destroy)(self.handle);
            }
            self.guard.destroy();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_graph_whose_builder_failed_is_refused_with_the_first_error() {
        let mut g = GraphBuilder::new("broken");
        assert!(g.build_error().is_none());
        assert!(g.checked_node_io_views().is_ok());
        g.fail("first");
        g.fail("second");
        assert_eq!(g.build_error(), Some("first"));
        assert_eq!(g.checked_node_io_views().unwrap_err(), "broken: first");
        match g.refuse_failed_build() {
            Err(SynapseError::InvalidArg(e)) => assert_eq!(e, "broken: first"),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn retained_nodes_keep_every_producer_and_predecessor() {
        let mut g = GraphBuilder::new("dead");
        let a = g.add_persistent_tensor("a", SynDataType::Bf16, &[128]);
        let state = g.add_persistent_tensor("state", SynDataType::Bf16, &[128]);
        let [x, y, z, tap, gate] = ["x", "y", "z", "tap", "gate"].map(|n| g.add_intermediate(n, SynDataType::Bf16, &[128]));
        let mut node = |name: &str, i: TensorId, o: TensorId| g.add_node("abs", name, &[i], &[o], &[]);
        node("dead_first", a, z);
        node("feeds", a, x);
        let barrier = node("barrier", a, gate);
        let write = node("write", x, state);
        node("dead_last", x, y);
        node("tapped", x, tap);
        g.add_dependency(barrier, write);
        g.retain_leading_to(|name, persistent| persistent || name == "tap");
        let names: Vec<&str> = g.node_io_views().iter().map(|n| n.name).collect();
        assert_eq!(names, ["feeds", "barrier", "write", "tapped"]);
        // One node by name is the node of the whole list.
        assert!(g.node_names().eq(names.iter().copied()));
        for n in g.node_io_views() {
            assert_eq!(format!("{:?}", g.node_io_view(n.name).unwrap()), format!("{n:?}"));
        }
        assert!(g.node_io_view("dead_last").is_none());
        // The dependency follows its nodes to their new places.
        assert_eq!(g.deps, [(NodeId(1), NodeId(2))]);
        g.retain_leading_to(|_, _| false);
        assert!(g.node_io_views().is_empty() && g.deps.is_empty());
    }

    #[test]
    fn graph_fingerprint_captures_every_knob_and_intermediate_bytes() {
        let mut g1 = GraphBuilder::new("add_bf16");
        let a = g1.add_persistent_tensor("a", SynDataType::Bf16, &[128]);
        let b = g1.add_persistent_tensor("b", SynDataType::Bf16, &[128]);
        let tmp = g1.add_intermediate("tmp", SynDataType::Bf16, &[128]);
        let out = g1.add_persistent_tensor("out", SynDataType::Bf16, &[128]);
        g1.add_node("add_fwd_bf16", "n0", &[a, b], &[tmp], &[]);
        g1.add_node("add_fwd_bf16", "n1", &[tmp, b], &[out], &[]);
        assert_eq!(g1.declared_intermediate_bytes(), 256);

        let fp1 = g1.fingerprint("1.24.2");
        let fp1_same = g1.fingerprint("1.24.2");
        assert_eq!(fp1, fp1_same);

        // Changing set_noreuse MUST change the fingerprint!
        let mut g2 = g1.clone();
        g2.set_noreuse(true);
        assert_ne!(fp1, g2.fingerprint("1.24.2"));

        // Changing a kernel ELF hash MUST change the fingerprint!
        let mut g3 = g1.clone();
        g3.record_kernel_elf_hash("gdn_f32", "deadbeef");
        assert_ne!(fp1, g3.fingerprint("1.24.2"));
    }

    #[test]
    fn an_exposed_intermediate_is_another_recipe_and_nothing_exposed_is_the_same() {
        let graph = || {
            let mut g = GraphBuilder::new("expose");
            let a = g.add_persistent_tensor("a", SynDataType::Bf16, &[128]);
            let tmp = g.add_intermediate("tmp", SynDataType::Bf16, &[128]);
            let out = g.add_persistent_tensor("out", SynDataType::Bf16, &[128]);
            g.add_node("relu_fwd_bf16", "n0", &[a], &[tmp], &[]);
            g.add_node("relu_fwd_bf16", "n1", &[tmp], &[out], &[]);
            g
        };
        let fp = graph().fingerprint("d");
        // a name it does not have, or one already persistent: the same recipe
        let mut same = graph();
        assert!(same.expose(&["nope".to_string(), "out".to_string()]).is_empty());
        assert_eq!(same.fingerprint("d"), fp);
        let mut g = graph();
        assert_eq!(g.expose(&["tmp".to_string()]), vec!["tmp".to_string()]);
        assert_ne!(g.fingerprint("d"), fp);
        assert!(g.persistent_tensor_specs().iter().any(|s| s.0 == "tmp"));
        assert_eq!(g.declared_intermediate_bytes(), 0);
        // exposing again changes nothing
        let fp2 = g.fingerprint("d");
        assert!(g.expose(&["tmp".to_string()]).is_empty());
        assert_eq!(g.fingerprint("d"), fp2);
    }

    #[test]
    fn prepared_recipe_reuses_the_foreground_graph_identity() {
        let graph = |columns: u64| {
            let mut g = GraphBuilder::new("identity_test");
            let input = g.add_persistent_tensor("input", SynDataType::Bf16, &[columns]);
            let out = g.add_persistent_tensor("out", SynDataType::Bf16, &[columns]);
            g.add_node("relu_fwd_bf16", "relu", &[input], &[out], &[]);
            g
        };
        let name = "identity_test";
        let cache_root = std::env::temp_dir().join(format!("gaudium-fp-reuse-{}", std::process::id()));
        let prepare_cache = RecipeCache::at_dir(&cache_root).for_offcard_build(true);
        let active_cache = RecipeCache::at_dir(&cache_root);
        let fp = graph(128).fingerprint("driver-a");
        let writer = prepare_cache.test_compile_lock(&fp);
        prepare_cache.publish(&writer, name, &fp, |path| std::fs::write(path, b"compiled graph")).unwrap();
        let for_request = graph(128).fingerprint("driver-a");
        assert!(prepare_cache.contains_verified(name, &for_request));
        assert!(active_cache.lookup_verified(name, &for_request).is_some());
        let different_driver = graph(128).fingerprint("driver-b");
        let different_shape = graph(256).fingerprint("driver-a");
        assert!(!prepare_cache.contains_verified(name, &different_driver));
        assert!(active_cache.lookup_verified(name, &different_shape).is_none());
        drop(writer);
        std::fs::remove_dir_all(cache_root).unwrap();
    }

    #[test]
    fn compiler_settings_are_part_of_the_fingerprint() {
        let build = || {
            let mut g = GraphBuilder::new("add_bf16");
            let a = g.add_persistent_tensor("a", SynDataType::Bf16, &[128]);
            let b = g.add_persistent_tensor("b", SynDataType::Bf16, &[128]);
            let out = g.add_persistent_tensor("out", SynDataType::Bf16, &[128]);
            g.add_node("add_fwd_bf16", "n0", &[a, b], &[out], &[]);
            g
        };
        let plain = build().fingerprint("1.24.2");
        let mut g = build();
        g.set_gc_setting("DEFAULT_PIPELINE_DEPTH", "1");
        let one = g.fingerprint("1.24.2");
        assert_ne!(plain, one, "a compiler setting changes what is compiled");
        let mut g = build();
        g.set_gc_setting("DEFAULT_PIPELINE_DEPTH", "2");
        assert_ne!(one, g.fingerprint("1.24.2"), "so does its value");
        let mut g = build();
        g.set_gc_setting("DEFAULT_PIPELINE_DEPTH", "1");
        assert_eq!(one, g.fingerprint("1.24.2"));
    }

    #[test]
    fn reordering_nodes_keeps_dependencies_on_their_nodes() {
        let mut g = GraphBuilder::new("three");
        let a = g.add_persistent_tensor("a", SynDataType::Bf16, &[128]);
        let b = g.add_persistent_tensor("b", SynDataType::Bf16, &[128]);
        let c = g.add_persistent_tensor("c", SynDataType::Bf16, &[128]);
        let d = g.add_persistent_tensor("d", SynDataType::Bf16, &[128]);
        let n0 = g.add_node("add_fwd_bf16", "n0", &[a, a], &[b], &[]);
        let _n1 = g.add_node("add_fwd_bf16", "n1", &[a, a], &[c], &[]);
        let n2 = g.add_node("add_fwd_bf16", "n2", &[a, a], &[d], &[]);
        g.add_dependency(n0, n2);
        assert_eq!(g.node_count(), 3);
        assert!(!g.reorder_nodes(&[0, 1]), "not a permutation of the nodes");
        assert!(!g.reorder_nodes(&[0, 0, 1]));
        assert!(g.reorder_nodes(&[2, 0, 1]));
        let names: Vec<String> = g.node_io_views().iter().map(|n| n.name.to_string()).collect();
        assert_eq!(names, ["n2", "n0", "n1"]);
        // the dependency still runs from n0 to n2, at their new places
        assert_eq!(g.deps, vec![(NodeId(1), NodeId(0))]);
    }

    #[test]
    fn compiled_recipe_skips_destroy_after_device_fails_drain_and_refuses_relaunch() {
        use crate::synapse::device::tests::{mock_api, mock_device, MockLog, MOCK};
        use crate::synapse::ffi::SYN_FAIL;

        let api = mock_api();
        let make_recipe = |name: &str| {
            let mut guard = RecipeGuard::new();
            guard.compile();
            CompiledRecipe::from_handle(
                Arc::clone(&api),
                1usize as SynRecipeHandle,
                guard,
                name.into(),
                "fp".into(),
                false,
            )
            .unwrap()
        };
        MOCK.with(|m| *m.borrow_mut() = MockLog::default());

        // 1. Unlaunched recipe destroys normally on drop even if a device isn't attached.
        let unlaunched = make_recipe("unlaunched");
        drop(unlaunched);
        MOCK.with(|m| assert_eq!(m.borrow().recipe_destroys, 1));

        // 2. Healthy launched recipe destroys normally on drop.
        let mut dev_ok = mock_device(Arc::clone(&api), 0);
        dev_ok.seal_with_shared_workspace(0).unwrap();
        let mut r_ok = make_recipe("healthy");
        r_ok.bind_shared_workspace(&dev_ok).unwrap();
        let prep_ok = r_ok.prepare_launch(&BTreeMap::new()).unwrap();
        r_ok.launch_prepared(&dev_ok, &prep_ok).unwrap();
        drop(r_ok);
        MOCK.with(|m| assert_eq!(m.borrow().recipe_destroys, 2));
        drop(dev_ok);

        // 3. Launched recipe whose device subsequently fails `sync_stream` refuses further
        // launches and skips `synRecipeDestroy` on drop.
        MOCK.with(|m| {
            let mut st = MockLog::default();
            st.fail_stream_sync = vec![(1, SYN_FAIL)];
            *m.borrow_mut() = st;
        });
        let mut dev_bad = mock_device(Arc::clone(&api), 0);
        dev_bad.seal_with_shared_workspace(0).unwrap();
        let mut r_bad = make_recipe("undrained");
        r_bad.bind_shared_workspace(&dev_bad).unwrap();
        let prep_bad = r_bad.prepare_launch(&BTreeMap::new()).unwrap();
        r_bad.launch_prepared(&dev_bad, &prep_bad).unwrap();
        assert!(unsafe { dev_bad.sync_stream(dev_bad.compute_stream()) }.is_err());
        assert!(dev_bad.is_undrained());
        assert!(matches!(
            r_bad.launch_prepared(&dev_bad, &prep_bad),
            Err(SynapseError::Guard(_))
        ));
        drop(r_bad);
        MOCK.with(|m| assert_eq!(m.borrow().recipe_destroys, 0));
        drop(dev_bad);
    }
}

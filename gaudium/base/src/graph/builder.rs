//! Host-side [`GraphBuilder`] construction, tensor/section/node inspection, validation,
//! reordering, FP8 matrix policy, and dependency-closure pruning.

use super::*;

impl GraphBuilder {
    pub fn new(recipe_name: impl Into<String>) -> Self {
        let recipe_name = recipe_name.into();
        let gc_settings = env_gc_settings(&recipe_name);
        Self {
            recipe_name,
            device_type: DeviceType::Gaudi2,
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
    /// error; recipe compilation and [`Self::checked_node_io_views`] return it.
    pub fn fail(&mut self, msg: impl Into<String>) {
        self.build_error.get_or_insert_with(|| msg.into());
    }

    /// The first error recorded with [`Self::fail`], if any.
    pub fn build_error(&self) -> Option<&str> {
        self.build_error.as_deref()
    }

    /// Refuses a graph whose builder recorded an error via [`Self::fail`], formatting the first
    /// error with the graph's name.
    pub fn validate_build(&self) -> Result<(), String> {
        match &self.build_error {
            Some(e) => Err(format!("{}: {e}", self.recipe_name)),
            None => Ok(()),
        }
    }

    /// Pure structural validation of the graph description: no build error, every tensor has a
    /// legal rank (`1..=GRAPH_DIM_MAX`) and in-bounds section reference, every node references
    /// declared tensors, and every control dependency or execution order references declared nodes.
    // TODO(rusty-bends-overhaul): a validated graph has no recorded build error, every tensor rank
    // is in 1..=GRAPH_DIM_MAX, and every section, tensor, and node index is in bounds.
    pub fn validate(&self) -> Result<(), String> {
        self.validate_build()?;
        let n_sections = self.sections.len();
        let n_tensors = self.tensors.len();
        let n_nodes = self.nodes.len();
        for t in &self.tensors {
            if t.dims.is_empty() || t.dims.len() > GRAPH_DIM_MAX {
                return Err(format!("tensor {} invalid rank {}", t.name, t.dims.len()));
            }
            if let Some((sid, _)) = t.section {
                if sid.0 >= n_sections {
                    return Err(format!(
                        "{}: tensor {} references out-of-bounds section {}",
                        self.recipe_name, t.name, sid.0
                    ));
                }
            }
        }
        for n in &self.nodes {
            for &id in n.inputs.iter().chain(&n.outputs) {
                if id.0 >= n_tensors {
                    return Err(format!(
                        "{}: node {} references out-of-bounds tensor {}",
                        self.recipe_name, n.name, id.0
                    ));
                }
            }
        }
        for &(a, b) in &self.deps {
            if a.0 >= n_nodes || b.0 >= n_nodes {
                return Err(format!(
                    "{}: dependency ({}, {}) references out-of-bounds node (count {n_nodes})",
                    self.recipe_name, a.0, b.0
                ));
            }
        }
        for (blk, bld) in &self.dep_groups {
            for &n in blk.iter().chain(bld) {
                if n.0 >= n_nodes {
                    return Err(format!(
                        "{}: dependency group references out-of-bounds node {} (count {n_nodes})",
                        self.recipe_name, n.0
                    ));
                }
            }
        }
        for &(n, _, _) in &self.node_exec_orders {
            if n.0 >= n_nodes {
                return Err(format!(
                    "{}: execution order references out-of-bounds node {} (count {n_nodes})",
                    self.recipe_name, n.0
                ));
            }
        }
        Ok(())
    }

    /// [`Self::node_io_views`] for a consumer that lowers the graph itself (Direct planners):
    /// refuses a graph whose builder recorded an error.
    pub fn checked_node_io_views(&self) -> Result<Vec<NodeIoView<'_>>, String> {
        self.validate_build()?;
        Ok(self.node_io_views())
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
        use crate::fp8_names::{is_fp8_matrix, kept_in_bf16};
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

    /// Whether this graph created a Wave MME dynamic router tensor chain.
    pub fn uses_mme_wave_rtr(&self) -> bool {
        self.mme_rtr_cur.is_some()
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
                    DataType::Int32,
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
            DataType::Int32,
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
    pub fn tensor_dtype(&self, id: TensorId) -> DataType {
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

    pub fn set_graph_attr(&mut self, attr: GraphAttribute, value: u64) {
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
        dtype: DataType,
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
        dtype: DataType,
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
    pub fn persistent_tensor_specs(&self) -> Vec<(String, DataType, Vec<u64>, u64)> {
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
    pub fn all_tensor_specs(&self) -> Vec<(String, DataType, Vec<u64>, u64)> {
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
        dtype: DataType,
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
            tensor_type: TensorType::DataTensor,
            allow_permutation: false,
            kept: false,
        });
        id
    }

    /// Creates a compiler-placed tensor. It can occupy workspace or alias a logical view.
    pub fn add_intermediate(
        &mut self,
        name: impl Into<String>,
        dtype: DataType,
        dims: &[u64],
    ) -> TensorId {
        let id = TensorId(self.tensors.len());
        self.tensors.push(TensorSpec {
            name: name.into(),
            dtype,
            dims: dims.to_vec(),
            section: None,
            tensor_type: TensorType::DataTensor,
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
    pub fn node_attributes(&self, id: NodeId) -> &[u8] {
        &self.nodes[id.0].params
    }

    /// Dependencies beyond tensor flow and dep_groups. Refuse a requested queue
    /// order until the direct planner also implements that ordering contract.
    pub fn direct_dependencies(&self) -> Result<&[(NodeId, NodeId)], String> {
        self.validate_build()?;
        if self.user_exec_group.is_some() || !self.node_exec_orders.is_empty() {
            return Err("direct planning does not support explicit execution groups".into());
        }
        Ok(&self.deps)
    }

    /// The parameter bytes of node `name` (tests of what a graph hands a kernel).
    #[cfg(any(test, feature = "test-support"))]
    pub fn node_params(&self, name: &str) -> Option<&[u8]> {
        self.nodes.iter().find(|n| n.name == name).map(|n| n.params.as_slice())
    }

    /// Control-dependency edges as `(blocking_name, blocked_name)` pairs (tests of serialization).
    #[cfg(any(test, feature = "test-support"))]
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
    /// host-side byte / FLOP models (live profiling) and Direct lowering. Never changes the graph
    /// or its fingerprint.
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

    // --- Read-only structural accessors for downstream graph compilers ---

    pub fn device_type(&self) -> DeviceType {
        self.device_type
    }

    pub fn no_pipeline_mgmt(&self) -> bool {
        self.no_pipeline_mgmt
    }

    pub fn graph_attrs(&self) -> &[(GraphAttribute, u64)] {
        &self.graph_attrs
    }

    pub fn sections(&self) -> &[SectionSpec] {
        &self.sections
    }

    pub fn tensors(&self) -> &[TensorSpec] {
        &self.tensors
    }

    pub fn nodes(&self) -> &[NodeSpec] {
        &self.nodes
    }

    pub fn deps(&self) -> &[(NodeId, NodeId)] {
        &self.deps
    }

    pub fn gc_settings(&self) -> &[(String, String)] {
        &self.gc_settings
    }

    pub fn kernel_elf_hashes(&self) -> &[(String, String)] {
        &self.kernel_elf_hashes
    }

    pub fn user_exec_group(&self) -> Option<u32> {
        self.user_exec_group
    }

    pub fn node_exec_orders(&self) -> &[(NodeId, u32, u32)] {
        &self.node_exec_orders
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
}

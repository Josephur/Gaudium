//! Host-only planning for one whole Qwen4 decode step. A level is a set of
//! nodes whose predecessors have completed. Storage can be reused only after
//! completing the last consuming level. No streams or physical buffers here.
mod attention;
pub(super) use attention::{indexer_fits, INDEX_COLUMNS};
#[cfg(test)]
pub(super) use attention::INDEX_ROWS;
mod rows;
mod storage;
#[cfg(test)]
pub(super) use rows::DRAINED_SECTIONS;
pub(super) use rows::{by_halves, copied, expert_field, Commit, Placed};
use super::super::{graphs, is_q4_weight_or_table, ModelFamily, ModelSpec, KV_CHUNK};
use super::resident::{GROUPS, LAYERS, WIDTH};
use crate::engine::insight::direct::Blocks;
use crate::engine::shared::weight_pack::transpose_bf16;
use crate::graph::{DataType as SynDataType, GraphBuilder, NodeId, NodeIoView, TensorId, TensorView};
pub use attention::Attention;
pub use rows::{
    Dense, Layout, Parts, RowsBindings, RowsPlan, SlotSpecConfig, MAX_CTX, RING, TWO_SLOT_LANES,
    TWO_SLOT_RING,
    TWO_SLOT_WIDTHS, WIDTHS,
};
pub(super) use rows::{in_parallel, is_cursor, Widths, CURSOR_WORDS, PLACED_ROWS, PLACED_SLOTS, ROPE_ROW, TOKEN_ROW};
use g2cf_exec::arena::{Arena, Span, CACHE_LINE, SRAM_BYTES};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Descriptor, Fp32Gemm, Fp32Matrix, Gemm, K, N};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
pub use storage::{Bindings, Storage};

type Result<T> = std::result::Result<T, String>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Allocation {
    pub span: Span,
    /// Inclusive lifetime, including all aliases.
    pub first: usize,
    pub last: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Shape {
    pub batch: u64,
    pub m: u64,
    pub k: u64,
    pub n: u64,
    pub transpose_b: bool,
    /// `"bf16"` operands, unit-scale `"fp8"` codes (the consumer applies the
    /// folded scale) or `"fp8_scaled"` with a per-output-channel table.
    pub operands: &'static str,
    pub output: &'static str,
}

/// The MME products of a Direct step: BF16 GEMMs and FP8 E4M3 products.
pub(super) fn is_product(guid: &str) -> bool {
    matches!(guid, "gemm" | "batch_gemm" | "fp8_gemm_bf16")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tile {
    pub node: String,
    pub(super) source: String,
    pub(super) destination: String,
    // Only this allocation is eligible for SRAM weight binding.
    pub(super) resident: Option<Span>,
    pub input: Span,
    pub output: Span,
    /// Source matrix or expert bank. Routed weights still need a live expert ID.
    pub weight: String,
    /// If two 512-wide projections share a row and level, pack the second
    /// matrix after the first in N, preserving each independent reduction.
    pub second: Option<(String, String)>,
    pub column: u64,
    bank_bytes: u64,
    k: u32,
    n: u32,
    pub routed_slot: Option<usize>,
    /// The results are f32 sums, not rounded to BF16: the router's scores.
    pub(super) f32: bool,
}

/// A tile with its weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Product {
    Bf16(Gemm),
    Fp32(Fp32Gemm),
}

impl Product {
    pub fn tile_count(&self) -> u32 {
        match self {
            Self::Bf16(g) => g.tile_count(),
            Self::Fp32(g) => g.tile_count(),
        }
    }
    pub fn dimensions(&self) -> [u32; 3] {
        match self {
            Self::Bf16(g) => g.dimensions(),
            Self::Fp32(g) => g.dimensions(),
        }
    }
    pub fn row_strides(&self) -> [u32; 3] {
        match self {
            Self::Bf16(g) => g.row_strides(),
            Self::Fp32(g) => g.row_strides(),
        }
    }
    pub fn matrix_spans(&self) -> [(u64, u64); 3] {
        match self {
            Self::Bf16(g) => g.matrix_spans(),
            Self::Fp32(g) => g.matrix_spans(),
        }
    }
    pub fn descriptor(&self, tile: u32, engine: u32, sob: u32) -> std::result::Result<Descriptor, g2cf_mme_desc::Error> {
        match self {
            Self::Bf16(g) => g.descriptor(tile, engine, sob),
            Self::Fp32(g) => g.descriptor(tile, engine, sob),
        }
    }
}

/// Whether products of `rows` rows and this shape are the router's: the scores of the experts, which
/// stay in f32 until the experts are picked.
// TODO(rusty-bends-overhaul): a fixed weight has an f32 result exactly where the kernel behind it
// reads f32.
pub(super) fn is_router(weight: &str, shape: &Shape, rows: u64) -> bool {
    weight.ends_with("_W_router")
        && (shape.m, shape.batch, shape.k, shape.n, shape.transpose_b, shape.operands, shape.output)
            == (rows, 1, 2048, 256, true, "bf16", "f32")
}

#[derive(Debug, PartialEq, Eq)]
pub struct DecodePlan {
    pub levels: Vec<Vec<String>>,
    pub activations: BTreeMap<String, Allocation>,
    pub hot: BTreeMap<String, Span>,
    pub storage: Storage,
    pub scratch_bytes: u64,
    pub remaining: u64,
    pub views: usize,
    pub shapes: BTreeMap<Shape, usize>,
    pub tiles: Vec<Tile>,
    pub attention: BTreeMap<String, Attention>,
    pub(super) hc: Vec<super::hc::Node>,
    pub unsupported: BTreeMap<String, Shape>,
    pub other_ops: BTreeMap<String, usize>,
}

/// Positions a query row of sparse attention picks, in blocks of [`RATIO`].
pub(super) const BUDGET: u64 = 2048;
pub(super) const RATIO: u64 = 4;

impl DecodePlan {
    /// Construct the actual single-lane graph in memory. No model data, graph
    /// compiler, device acquisition, environment overrides or firmware required.
    pub fn build(spec: &ModelSpec) -> Result<Self> {
        Self::graph(spec).and_then(|g| compile(&g, false, false))
    }

    /// A resident level covers a whole program. Even across completion
    /// windows, keep all writes disjoint until the owning DAG has drained.
    pub(super) fn resident(spec: &ModelSpec) -> Result<(Self, GraphBuilder)> {
        let g = Self::graph(spec)?;
        Ok((compile(&g, true, false)?, g))
    }

    /// The resident plan for one program per token. The SDK admits a single
    /// assignment of each scratch byte in a graph, so every activation keeps
    /// its bytes for the whole token. The hot weights do not move.
    pub(super) fn token(spec: &ModelSpec) -> Result<(Self, GraphBuilder)> {
        let g = Self::graph(spec)?;
        Ok((compile(&g, true, true)?, g))
    }

    fn graph(spec: &ModelSpec) -> Result<GraphBuilder> {
        spec.validate().map_err(|e| e.to_string())?;
        // TODO(rusty-bends-overhaul): Only the measured trunk and attention geometry can enter this static plan.
        let q4 = spec.qwen4.as_ref().ok_or("expected Qwen4 configuration")?;
        if spec.family != ModelFamily::Qwen4Moe
            || (
                spec.gdn_k_heads,
                spec.gdn_v_heads,
                spec.gdn_k_dim,
                spec.gdn_v_dim,
                spec.gdn_conv_k,
            ) != (16, 32, 128, 128, 4)
            || (
                spec.n_heads,
                spec.n_kv_heads,
                spec.head_dim,
                spec.shared_expert_intermediate,
            ) != (16, 2, 256, 512)
            || (
                q4.hc_count,
                q4.hc_lowrank,
                q4.indexer_budget,
                q4.indexer_compress_ratio,
            ) != (4, 256, BUDGET, RATIO)
            || !q4.output_gate_sigmoid
            || q4.ple_layer_ids != [2]
            || q4.ple_embed_dim != 2048
            || (0..40).any(|l| spec.is_full_attention_layer(l) != ((l + 1) % 4 == 0))
            || !spec.moe_routed
            || spec.lm_head != crate::engine::lm_head::LmHeadPrecision::Bf16
            || (
                spec.hidden,
                spec.n_layers,
                spec.moe_intermediate,
                spec.n_experts,
                spec.experts_per_tok,
                spec.vocab,
            ) != (2048, 40, 512, 256, 8, 248320)
        {
            return Err("direct plan requires routed Qwen4-35B-A3B with a BF16 prediction head".into());
        }
        let graph = graphs::build_q4_direct_decode_step_graph(spec, KV_CHUNK, 1);
        Ok(graph)
    }

    /// Block partial execution even if an unsupported shape has few occurrences.
    pub fn require_complete(&self) -> Result<()> {
        if !self.unsupported.is_empty()
            || !self.other_ops.is_empty()
            || self.tiles.iter().any(|t| t.routed_slot.is_some())
        {
            return Err(format!("incomplete direct plan: {} uncovered MME nodes, {} other operations, {} dynamic routes",
                self.unsupported.len(), self.other_ops.values().sum::<usize>(), self.tiles.iter().filter(|t|t.routed_slot.is_some()).count()));
        }
        Ok(())
    }
}

#[derive(Default)]
struct Schedule {
    level: Vec<usize>,
    levels: Vec<Vec<usize>>,
}

// TODO(rusty-bends-overhaul): Every input producer and explicit control predecessor retires before use.
fn schedule(
    g: &GraphBuilder,
    nodes: &[NodeIoView<'_>],
    views: &BTreeSet<usize>,
) -> Result<Schedule> {
    let mut writers = BTreeMap::new();
    for (i, node) in nodes.iter().enumerate() {
        for t in &node.outputs {
            if writers.insert(t.id, i).is_some() {
                return Err(format!("multiple producers for {}", t.name));
            }
        }
    }
    let count = nodes.len();
    let mut after = vec![BTreeSet::new(); count];
    let mut pending = vec![0usize; count];
    let mut edge = |from: usize, to: usize| -> Result<()> {
        if from >= count || to >= count || from == to {
            return Err("invalid dependency".into());
        }
        if after[from].insert(to) {
            pending[to] += 1;
        }
        Ok(())
    };
    for (i, node) in nodes.iter().enumerate() {
        for t in &node.inputs {
            if let Some(&from) = writers.get(&t.id) {
                edge(from, i)?;
            } else if !t.persistent {
                return Err(format!("no producer for {}", t.name));
            }
        }
    }
    for &(a, b) in g.direct_dependencies()? {
        edge(a.0, b.0)?;
    }
    for (before, later) in g.dep_groups() {
        for a in before {
            for b in later {
                edge(a.0, b.0)?;
            }
        }
    }
    let mut ready: Vec<_> = (0..count).filter(|&i| pending[i] == 0).collect();
    let mut order = Schedule {
        level: vec![0; count],
        ..Default::default()
    };
    let mut done = 0;
    while !ready.is_empty() {
        ready.sort_unstable();
        let group = std::mem::take(&mut ready);
        for &i in &group {
            let level = order.level[i];
            let work = !views.contains(&i);
            if work {
                if order.levels.len() == level {
                    order.levels.push(vec![]);
                }
                order.levels[level].push(i);
            }
            done += 1;
            for &j in &after[i] {
                order.level[j] = order.level[j].max(level + usize::from(work));
                pending[j] -= 1;
                if pending[j] == 0 {
                    ready.push(j);
                }
            }
        }
    }
    if done != count {
        return Err("cycle in decode graph".into());
    }
    Ok(order)
}

// Links express child start = parent start + displacement. A reshape,
// last-axis split and last-axis concatenation need no device copy when
// all endpoints are private scratch and the pieces are contiguous in FCD order.
type Links = BTreeMap<usize, Vec<(usize, i128)>>;

// TODO(rusty-bends-overhaul): Every logical view covers exactly its declared byte range.
fn connect(g: &GraphBuilder, i: usize, node: &NodeIoView<'_>, links: &mut Links) -> Result<bool> {
    let (parent, parts) = match (node.guid, node.inputs.as_slice(), node.outputs.as_slice()) {
        ("reshape", [a], [_]) | ("split", [a], _) => (a, node.outputs.as_slice()),
        ("concat", _, [a]) => (a, node.inputs.as_slice()),
        _ => return Ok(false),
    };
    if parent.persistent || parts.iter().any(|t| t.persistent) {
        return Ok(false);
    }
    if node.guid != "reshape" {
        let axis = g.node_attributes(NodeId(i));
        let last = parent
            .dims
            .len()
            .checked_sub(1)
            .ok_or("missing split axis")?;
        if axis != (last as u32).to_le_bytes()
            || parts
                .iter()
                .any(|p| p.dims.len() != parent.dims.len() || p.dims[..last] != parent.dims[..last])
        {
            return Ok(false);
        }
        // hc_expand reads one source repeatedly. Its copies need distinct storage.
        if parts.iter().map(|p| p.id).collect::<BTreeSet<_>>().len() != parts.len() {
            return Ok(false);
        }
    }
    let mut off = 0i128;
    for t in parts {
        if g.tensor_dtype(TensorId(parent.id)) != g.tensor_dtype(TensorId(t.id)) {
            return Err(format!("view dtype mismatch in {}", node.name));
        }
        links.entry(parent.id).or_default().push((t.id, off));
        links.entry(t.id).or_default().push((parent.id, -off));
        off += i128::from(t.bytes);
    }
    if off != i128::from(parent.bytes) {
        return Err(format!("view size mismatch in {}", node.name));
    }
    Ok(true)
}

struct Block<'a> {
    first: usize,
    last: usize,
    bytes: u64,
    members: Vec<(&'a str, u64, u64)>,
    offset: u64,
}

// TODO(rusty-bends-overhaul): Alias groups stay live from the earliest write to the last reader.
fn lifetimes<'a>(
    nodes: &[NodeIoView<'a>],
    order: &Schedule,
    links: &Links,
    tensor_limit: u64,
) -> Result<Vec<Block<'a>>> {
    let mut uses = BTreeMap::new();
    for (i, node) in nodes.iter().enumerate() {
        let l = order.level[i];
        for t in node
            .inputs
            .iter()
            .chain(&node.outputs)
            .filter(|t| !t.persistent || matches!(t.name, "L1_ple_emb" | "logits"))
        {
            if t.bytes == 0 || t.bytes > tensor_limit {
                return Err(format!("invalid scratch tensor {}", t.name));
            }
            let x = uses.entry(t.id).or_insert((t.name, t.bytes, l, l));
            // PLE arrives before the first launch. The logits row survives
            // through the final argmax and the optional output readback.
            x.2 = if t.name == "L1_ple_emb" {
                0
            } else {
                x.2.min(l)
            };
            x.3 = if t.name == "logits" {
                order.levels.len() - 1
            } else {
                x.3.max(l)
            };
        }
    }
    let mut blocks = vec![];
    while let Some((&root, _)) = uses.first_key_value() {
        let mut offsets = BTreeMap::from([(root, 0i128)]);
        let mut q = VecDeque::from([root]);
        while let Some(id) = q.pop_front() {
            for &(other, delta) in links.get(&id).into_iter().flatten() {
                let off = offsets[&id] + delta;
                match offsets.insert(other, off) {
                    None => q.push_back(other),
                    Some(prev) if prev != off => return Err("inconsistent logical views".into()),
                    _ => {}
                }
            }
        }
        let min = *offsets.values().min().unwrap();
        let mut b = Block {
            first: usize::MAX,
            last: 0,
            bytes: 0,
            offset: 0,
            members: vec![],
        };
        for (id, pos) in offsets {
            let (name, bytes, first, last) = uses.remove(&id).ok_or("view outside scratch")?;
            let off = u64::try_from(pos - min).map_err(|_| "view offset overflow")?;
            b.bytes = b
                .bytes
                .max(off.checked_add(bytes).ok_or("view end overflow")?);
            b.first = b.first.min(first);
            b.last = b.last.max(last);
            b.members.push((name, off, bytes));
        }
        blocks.push(b);
    }
    Ok(blocks)
}

// TODO(rusty-bends-overhaul): Intersecting inclusive lifetimes have disjoint cache-line-aligned storage.
fn place(blocks: &mut [Block<'_>], capacity: u64) -> Result<u64> {
    blocks.sort_by_key(|b| (b.first, std::cmp::Reverse(b.bytes)));
    let mut active = Vec::<(u64, u64, usize)>::new();
    let mut peak = 0;
    for block in blocks {
        active.retain(|&(_, _, last)| last >= block.first);
        active.sort_unstable();
        let size = block
            .bytes
            .checked_next_multiple_of(CACHE_LINE)
            .ok_or("scratch alignment overflow")?;
        let mut start = 0u64;
        for &(lo, hi, _) in &active {
            if lo - start >= size {
                break;
            }
            start = hi;
        }
        let end = start
            .checked_add(size)
            .filter(|&x| x <= capacity)
            .ok_or("live scratch exceeds SRAM")?;
        active.push((start, end, block.last));
        block.offset = start;
        peak = peak.max(end);
    }
    Ok(peak)
}

/// [`place`] with the largest blocks first, each in the lowest gap among those it meets in time.
/// Returns the end of the last one.
// TODO(rusty-bends-overhaul): Intersecting inclusive lifetimes have disjoint cache-line-aligned storage.
fn place_tight(blocks: &mut [Block<'_>]) -> Result<u64> {
    blocks.sort_by_key(|b| (std::cmp::Reverse(b.bytes), b.first));
    let mut taken = Vec::<(u64, u64, usize, usize)>::new();
    let mut peak = 0;
    for b in blocks {
        let size = b.bytes.checked_next_multiple_of(CACHE_LINE).ok_or("scratch alignment overflow")?;
        let mut start = 0u64;
        for &(lo, hi, first, last) in &taken {
            if lo >= start + size {
                break;
            }
            if hi > start && first <= b.last && b.first <= last {
                start = hi;
            }
        }
        b.offset = start;
        peak = peak.max(start + size);
        let entry = (start, start + size, b.first, b.last);
        taken.insert(taken.partition_point(|t| *t < entry), entry);
    }
    Ok(peak)
}

/// The bank of a stream weight matrix `{stream}hc_W_inj` with the 8,192 weights of each stream
/// together, as the products of wide prompt tiles read it.
pub(super) fn streams_first(weight: &str) -> String {
    format!("{weight}#t")
}

// Small, repeated projections first. The graph determines sizes, including
// BF16 BA and FP32 norms. Never pin a sentinel slice as an expert bank.
fn priority(name: &str) -> Option<u8> {
    if !is_q4_weight_or_table(name) {
        return None;
    }
    let suffix = super::super::split_layer(name).map_or(name, |(_, s)| s);
    match suffix {
        "ahc_W_inj" | "mhc_W_inj" => Some(0),
        "W_ba" => Some(1),
        "W_sgate" | "ahc_norm_w" | "mhc_norm_w" | "F_hc_norm_w" | "norm_w" | "qn_w" | "kn_w"
        | "iqn_w" | "ikn_w" | "ple_nk_w" | "ple_nq_w" | "ple_nc_w" => Some(2),
        "W_router" => Some(3),
        _ => None,
    }
}

// TODO(rusty-bends-overhaul): The node order respects all data and control edges.
// Storage lifetimes span the entire group, including intermediate layers.
// Only the final head can run separately without mutating recurrent state.
fn resident_schedule(g: &GraphBuilder, nodes: &[NodeIoView<'_>]) -> Result<Schedule> {
    let mut level = Vec::with_capacity(nodes.len());
    let mut levels = vec![Vec::new(); GROUPS + 1];
    let mut written = BTreeSet::new();
    for (i, n) in nodes.iter().enumerate() {
        let index = match n.name {
            "embed" | "hc_expand" => 0,
            "logits_gemm" | "argmax" => GROUPS,
            s if s.starts_with("F_") => GROUPS,
            s => super::super::split_layer(s)
                .map(|v| v.0)
                .filter(|&l| l < LAYERS)
                .map(|l| l / WIDTH)
                .ok_or_else(|| format!("unassigned decode node {s}"))?,
        };
        if level.last().is_some_and(|&prev| prev > index)
            || n.inputs
                .iter()
                .any(|t| !t.persistent && !written.contains(&t.id))
        {
            return Err(format!("invalid program order at {}", n.name));
        }
        written.extend(n.outputs.iter().map(|t| t.id));
        levels[index].push(i);
        level.push(index);
    }
    if levels.iter().any(Vec::is_empty)
        || g.direct_dependencies()?.iter().any(|(a, b)| a.0 >= b.0)
        || g.dep_groups()
            .iter()
            .any(|(before, later)| before.iter().any(|a| later.iter().any(|b| a.0 >= b.0)))
    {
        return Err("invalid direct program boundaries".into());
    }
    Ok(Schedule { level, levels })
}

// The token layout moves the cache gathers of attention layers from this
// one on to HBM. Earlier gathers and all other activations stay in SRAM.
const TOKEN_GATHER_FIRST: usize = 15;

fn compile(g: &GraphBuilder, resident: bool, token: bool) -> Result<DecodePlan> {
    let nodes = g.checked_node_io_views()?;

    let mut links = Links::new();
    let mut views = BTreeSet::new();
    let mut weights = BTreeMap::new();
    for (i, node) in nodes.iter().enumerate() {
        if connect(g, i, node, &mut links)? {
            views.insert(i);
        }
        for t in node.inputs.iter().filter(|t| t.persistent) {
            if let Some(priority) = priority(t.name) {
                weights.insert(
                    (
                        priority,
                        super::super::split_layer(t.name).map(|x| x.0),
                        t.name,
                    ),
                    t.bytes,
                );
            }
        }
    }
    let order = schedule(g, &nodes, &views)?;
    let mut matrices = BTreeMap::new();
    for (i, node) in nodes.iter().enumerate() {
        if is_product(node.guid) {
            matrices.insert(i, geometry(g, i, node)?);
        }
    }
    // Both halves must be ready together, use identical A and have
    // independent, private result rows. Column order is graph order.
    // TODO(rusty-bends-overhaul): Paired outputs have disjoint contiguous spans and identical dependency levels.
    let mut halves = BTreeMap::<(usize, usize), usize>::new();
    let mut pairs = BTreeMap::new();
    let mut seconds = BTreeSet::new();
    for (&i, shape) in &matrices {
        let node = &nodes[i];
        let (a, b, c) = (&node.inputs[0], &node.inputs[1], &node.outputs[0]);
        if (
            shape.m,
            shape.k,
            shape.batch,
            shape.n,
            shape.transpose_b,
            shape.operands,
            shape.output,
        ) != (1, u64::from(K), 1, u64::from(N / 2), true, "bf16", "bf16")
            || a.persistent
            || !b.persistent
            || c.persistent
            || links.contains_key(&c.id)
            || !is_q4_weight_or_table(b.name)
        {
            continue;
        }
        let key = (a.id, order.level[i]);
        if let Some(j) = halves.remove(&key) {
            let left = &nodes[j].outputs[0];
            let delta = i128::from(left.bytes);
            links.entry(left.id).or_default().push((c.id, delta));
            links.entry(c.id).or_default().push((left.id, -delta));
            pairs.insert(j, i);
            seconds.insert(i);
        } else {
            halves.insert(key, i);
        }
    }
    let order = if resident {
        resident_schedule(g, &nodes)?
    } else {
        order
    };
    let mut arena = Arena::sram(SRAM_BYTES).map_err(|e| e.to_string())?;
    let mut blocks = lifetimes(&nodes, &order, &links, SRAM_BYTES)?;
    let mut scratch_bytes = place(&mut blocks, arena.remaining())?;
    // The hot prefix is chosen against the per-group scratch in every layout.
    let reserve = scratch_bytes;
    let mut moved = BTreeMap::new();
    if token {
        // TODO(rusty-bends-overhaul): With whole-token lifetimes no two
        // activations share a byte, and the slab stays within the reserve
        // once the late cache gathers live in HBM.
        let mut kept = Vec::with_capacity(blocks.len());
        for mut b in blocks {
            b.first = 0;
            b.last = GROUPS;
            let late = |name: &str| {
                super::super::split_layer(name).is_some_and(|(l, field)| {
                    (TOKEN_GATHER_FIRST..LAYERS).contains(&l) && matches!(field, "kg" | "vg")
                })
            };
            if b.members.iter().any(|(name, _, _)| late(name)) {
                let [(name, 0, bytes)] = b.members.as_slice() else {
                    return Err("aliased cache gather".into());
                };
                if *bytes != b.bytes || moved.insert(name.to_string(), *bytes).is_some() {
                    return Err(format!("unexpected cache gather {name}"));
                }
            } else {
                kept.push(b);
            }
        }
        blocks = kept;
        scratch_bytes = place(&mut blocks, arena.remaining())?;
        if moved.is_empty() || scratch_bytes > reserve {
            return Err(format!(
                "token scratch {scratch_bytes} exceeds the {reserve} byte reserve"
            ));
        }
    }
    let mut hot = BTreeMap::new();
    // TODO(rusty-bends-overhaul): The hot prefix leaves room for the entire aligned scratch slab.
    for ((_, _, name), bytes) in weights {
        let size = bytes
            .checked_next_multiple_of(CACHE_LINE)
            .ok_or("hot alignment overflow")?;
        if size <= arena.remaining() - reserve {
            let span = arena
                .persistent(size, CACHE_LINE)
                .and_then(|s| s.subspan(0, bytes))
                .map_err(|e| e.to_string())?;
            hot.insert(name.to_owned(), span);
        }
    }
    let scratch = arena
        .scratch(scratch_bytes, CACHE_LINE)
        .map_err(|e| e.to_string())?;
    let mut activations = BTreeMap::new();
    for b in blocks {
        let range = scratch
            .subspan(b.offset, b.bytes)
            .map_err(|e| e.to_string())?;
        for (name, off, bytes) in b.members {
            let span = range.subspan(off, bytes).map_err(|e| e.to_string())?;
            if activations
                .insert(
                    name.to_owned(),
                    Allocation {
                        span,
                        first: b.first,
                        last: b.last,
                    },
                )
                .is_some()
            {
                return Err(format!("ambiguous tensor {name}"));
            }
        }
    }
    let mut plan = DecodePlan {
        levels: order
            .levels
            .iter()
            .map(|group| {
                group
                    .iter()
                    .filter(|i| !seconds.contains(i))
                    .map(|&i| nodes[i].name.to_owned())
                    .collect()
            })
            .collect(),
        activations,
        hot,
        storage: Storage::default(),
        scratch_bytes,
        remaining: arena.remaining(),
        views: views.len(),
        shapes: BTreeMap::new(),
        tiles: vec![],
        attention: BTreeMap::new(),
        hc: vec![],
        unsupported: BTreeMap::new(),
        other_ops: BTreeMap::new(),
    };
    for (i, node) in nodes.iter().enumerate() {
        if views.contains(&i) {
            continue;
        }
        if !is_product(node.guid) {
            if let Some(op) = super::hc::Node::from_graph(g, node)? {
                plan.hc.push(op);
            }
            *plan.other_ops.entry(node.guid.to_owned()).or_default() += 1;
            continue;
        }
        let shape = matrices.remove(&i).ok_or("missing GEMM geometry")?;
        *plan.shapes.entry(shape.clone()).or_default() += 1;
        if seconds.contains(&i) {
            continue;
        }
        if let Some(attention) = Attention::from_graph(node, &shape)? {
            if plan
                .attention
                .insert(node.name.to_owned(), attention)
                .is_some()
            {
                return Err(format!("duplicate FP32 operation {}", node.name));
            }
            continue;
        }
        let right = pairs.get(&i).map(|&j| &nodes[j]);
        if !plan.lower(node, &shape, right, scratch, resident)? {
            plan.unsupported.insert(node.name.to_owned(), shape);
        }
    }
    plan.storage = Storage::build(g, &plan)?;
    plan.storage.add_step_io(moved)?;
    Ok(plan)
}

// TODO(rusty-bends-overhaul): Validate A/B/C in FCD order before using the declared transpose flags.
// TODO(rusty-bends-overhaul): an FP8 product has FP8 A and B, a BF16 output,
// one activation scale and exactly one weight scale per output channel.
fn geometry(g: &GraphBuilder, i: usize, node: &NodeIoView<'_>) -> Result<Shape> {
    let ty = |t: &TensorView<'_>| g.tensor_dtype(TensorId(t.id));
    let (a, b, c, scales) = match (node.guid, node.inputs.as_slice(), node.outputs.as_slice()) {
        ("fp8_gemm_bf16", [a, b, sa, sb], [c]) => (a, b, c, Some((sa, sb))),
        ("gemm" | "batch_gemm", [a, b], [c]) => (a, b, c, None),
        _ => return Err(format!("unexpected GEMM arity at {}", node.name)),
    };
    let transpose_b = match (scales.is_some(), g.node_attributes(NodeId(i))) {
        (false, [0, x @ 0..=1]) | (true, [0, x @ 0..=1, 0, 0, 0, 0, 0, 0]) => *x != 0,
        _ => return Err(format!("unsupported GEMM parameters at {}", node.name)),
    };
    let output = match ty(c) {
        SynDataType::Bf16 => "bf16",
        SynDataType::Float => "f32",
        _ => return Err("unexpected GEMM output dtype".into()),
    };
    let rows = |t: &TensorView<'_>| -> Result<(u64, u64, u64)> {
        match (node.guid, t.dims) {
            ("gemm" | "fp8_gemm_bf16", [x, y]) => Ok((*x, *y, 1)),
            ("batch_gemm", [x, y, z]) => Ok((*x, *y, *z)),
            _ => Err(format!("unsupported matrix dimensions at {}", node.name)),
        }
    };
    let (k, m, batch) = rows(a)?;
    let (n, cm, cb) = rows(c)?;
    let want = if transpose_b {
        (k, n, batch)
    } else {
        (n, k, batch)
    };
    let operands = match (ty(a), ty(b), scales) {
        (SynDataType::Bf16, SynDataType::Bf16, None) => "bf16",
        (SynDataType::Fp8_143, SynDataType::Fp8_143, None) if output == "bf16" => "fp8",
        (SynDataType::Fp8_143, SynDataType::Fp8_143, Some((sa, sb)))
            if output == "bf16"
                && sa.dims == [1]
                && sb.dims == [n]
                && ty(sa) == SynDataType::Float
                && ty(sb) == SynDataType::Float
                && sa.persistent
                && sb.persistent =>
        {
            "fp8_scaled"
        }
        _ => return Err(format!("inconsistent GEMM at {}", node.name)),
    };
    if [k, m, batch, n].contains(&0) || (m, batch) != (cm, cb) || rows(b)? != want {
        return Err(format!("inconsistent GEMM at {}", node.name));
    }
    Ok(Shape {
        batch,
        m,
        k,
        n,
        transpose_b,
        operands,
        output,
    })
}

impl DecodePlan {
    /// How the keys and the queries of attention `layer` lie: every plane of its product of the two has the
    /// rows of one head.
    pub(super) fn attention_blocks(&self, layer: u64) -> Result<[Blocks; 2]> {
        let op = self.attention.get(&format!("L{layer}_qk"));
        let Shape { batch, m, k, .. } = op.ok_or_else(|| format!("layer {layer} has no product of queries and keys"))?.shape;
        Ok([batch, batch * m].map(|count| Blocks { count, row: 2 * k }))
    }

    // TODO(rusty-bends-overhaul): N partitions cover each output once. The
    // accumulated projection retains the whole K input until its final store.
    fn lower(
        &mut self,
        node: &NodeIoView<'_>,
        shape: &Shape,
        right: Option<&NodeIoView<'_>>,
        scratch: Span,
        resident: bool,
    ) -> Result<bool> {
        let a = &node.inputs[0];
        let b = &node.inputs[1];
        let c = &node.outputs[0];
        let width = if right.is_some() {
            2 * shape.n
        } else {
            shape.n
        };
        let f32 = is_router(b.name, shape, 1);
        // FP8 products stay unsupported here until their descriptors exist.
        if ((shape.m, shape.batch, shape.transpose_b, shape.operands, shape.output)
            != (1, 1, true, "bf16", "bf16") && !f32)
            || !(64..=8192).contains(&shape.k)
            || !shape.k.is_multiple_of(64)
            || (a.persistent && a.name != "L1_ple_emb")
            || !b.persistent
            || (c.persistent && c.name != "logits")
        {
            return Ok(false);
        }
        let (weight, routed_slot) = if let Some(bank) = b.name.strip_suffix("_s0") {
            let (layer, part) =
                super::super::split_layer(bank).ok_or("invalid expert bank name")?;
            let op = match (part, shape.k, shape.n) {
                ("EW12", 2048, 1024) => "w12",
                ("EW3", 512, 2048) => "w3",
                _ => return Err("unsupported routed product".into()),
            };
            let slot = node
                .name
                .strip_prefix(&format!("L{layer}_mw_{op}_"))
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&v| v < super::EXPERTS)
                .ok_or("invalid routed slot")?;
            (bank, Some(slot))
        } else {
            (b.name, None)
        };
        let input = self.activations[a.name].span;
        let mut output = self.activations[c.name].span;
        let mut second = None;
        if let Some(other) = right {
            let next = self.activations[other.outputs[0].name].span;
            if output.address() + output.bytes() != next.address() || next.bytes() != output.bytes()
            {
                return Err("noncontiguous paired outputs".into());
            }
            output = scratch
                .subspan(output.address() - scratch.address(), 2 * output.bytes())
                .map_err(|e| e.to_string())?;
            second = Some((other.name.to_owned(), other.inputs[1].name.to_owned()));
        }
        if input.bytes() != 2 * shape.k
            || output.bytes() != if f32 { 4 } else { 2 } * width
            || f32 && right.is_some()
            || b.bytes != 2 * shape.n * shape.k
        {
            return Err(format!(
                "matrix byte count does not match shape at {}",
                node.name
            ));
        }
        let bank_bytes = width * 2 * shape.k * if routed_slot.is_some() { 256 } else { 1 };
        // The stock 4096 × 2048 projection accumulates two K halves before
        // rounding. Two independent N halves change BF16 values (#48 in
        // G2CFirm). Keep one packed bank for the two-WD resident operation.
        let limit = if resident && (shape.k, width) == (4096, 2048) {
            2048
        } else if shape.k <= u64::from(K) {
            4 * N
        } else {
            N
        };
        for column in (0..width).step_by(limit as usize) {
            let n = (width - column).min(u64::from(limit)) as u32;
            self.tiles.push(Tile {
                node: node.name.to_owned(),
                source: a.name.to_owned(),
                destination: c.name.to_owned(),
                resident: self.hot.get(weight).copied(),
                input,
                output: if f32 { output } else { output
                    .subspan(column * 2, 2 * u64::from(n))
                    .map_err(|e| e.to_string())? },
                weight: weight.to_owned(),
                second: second.clone(),
                column,
                routed_slot,
                bank_bytes,
                k: shape.k as u32,
                n,
                f32,
            });
        }
        Ok(true)
    }
}

impl Tile {
    /// Transform complete BF16 row-major weight rows without changing any
    /// bits. For a routed tile, source is one expert selected by the uploader.
    // TODO(rusty-bends-overhaul): Packed N slices preserve every BF16 input bit, including signed zero.
    pub fn pack(&self, source: &[u8], second: Option<&[u8]>) -> Result<Vec<u8>> {
        let (n, k) = (self.n as usize, self.k as usize);
        let row = k * 2;
        let size = row * n;
        if self.second.is_some() {
            let second = second.ok_or("missing second matrix")?;
            if source.len() != size / 2 || second.len() != size / 2 || self.column != 0 {
                return Err("invalid half-width matrices".into());
            }
            return Ok(transpose_bf16(&[source, second].concat(), n, k));
        }
        let want = if self.routed_slot.is_some() {
            size
        } else {
            self.bank_bytes as usize
        };
        if source.len() != want || second.is_some() {
            return Err("incorrect matrix extent".into());
        }
        let start = (self.column as usize)
            .checked_mul(row)
            .ok_or("weight tile overflow")?;
        let tile = source
            .get(start..)
            .and_then(|s| s.get(..size))
            .ok_or("weight tile outside matrix")?;
        Ok(transpose_bf16(tile, n, k))
    }

    /// Each output slice has a separately transposed K-by-N weight block.
    /// A live route selects one complete expert from a verified HBM bank.
    // TODO(rusty-bends-overhaul): A routed binding requires eight distinct in-range IDs and a complete bank.
    pub fn bind(&self, bank: Span, route: Option<&[u32; super::EXPERTS]>) -> Result<Product> {
        // TODO(rusty-bends-overhaul): SRAM weight spans must match the immutable reservation for this tile.
        if Some(bank) != self.resident {
            Arena::hbm(bank.address(), bank.bytes()).map_err(|e| e.to_string())?;
        } else if self.routed_slot.is_some()
            || bank.overlaps(self.input)
            || bank.overlaps(self.output)
        {
            return Err("invalid resident matrix binding".into());
        }
        if bank.bytes() != self.bank_bytes {
            return Err("wrong weight bank extent".into());
        }
        let row = 2 * u64::from(self.k);
        let size = row * u64::from(self.n);
        let offset = match (self.routed_slot, route) {
            (None, None) => self.column.checked_mul(row).ok_or("tile offset overflow")?,
            (Some(slot), Some(ids))
                if self.column == 0
                    && slot < ids.len()
                    && bank.bytes() == size * 256
                    && ids.iter().all(|&i| i < 256)
                    && ids.iter().collect::<BTreeSet<_>>().len() == ids.len() =>
            {
                u64::from(ids[slot]) * size
            }
            _ => return Err("missing or inconsistent weight binding".into()),
        };
        let b = bank.subspan(offset, size).map_err(|e| e.to_string())?;
        if self.input.bytes() != row || self.output.bytes() != if self.f32 { 4 } else { 2 } * u64::from(self.n) {
            return Err("invalid tile buffers".into());
        }
        let matrix = |s: Span, n| Bf16Matrix::new(s.address(), s.bytes(), n);
        if self.f32 {
            let c = Fp32Matrix::new(self.output.address(), self.output.bytes(), self.n);
            let g = Fp32Gemm::new(1, self.k, self.n, BLayout::Kn, matrix(self.input, self.k), matrix(b, self.n), c)
                .map_err(|e| e.to_string())?;
            if g.tile_count() != 1 || self.routed_slot.is_some() || self.second.is_some() {
                return Err("unexpected direct MME tile geometry".into());
            }
            return Ok(Product::Fp32(g));
        }
        let gemm = Gemm::bf16(
            1,
            self.k,
            self.n,
            matrix(self.input, self.k),
            matrix(b, self.n),
            matrix(self.output, self.n),
        )
        .map_err(|e| e.to_string())?;
        let reduction = (self.k, self.n) == (4096, 2048);
        if gemm.tile_count() != if reduction { 2 } else { 1 }
            || reduction
                && (self.column != 0 || self.routed_slot.is_some() || self.second.is_some())
        {
            return Err("unexpected direct MME tile geometry".into());
        }
        Ok(Product::Bf16(gemm))
    }
}

#[cfg(test)]
mod tests;

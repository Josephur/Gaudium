//! DFlash2 weight layout, handoff tensors and kernel plans for a single lane.
//! The target supplies five residual means, its committed row and its cursor.
//! Both context-only and complete graphs are authenticated before opening the card.
pub mod batch;
pub(super) mod custom;
mod lower;
pub(super) mod ops;
mod pack;
pub mod store;
#[cfg(test)]
mod tests;

use super::super::{ModelFamily, ModelSpec};
use crate::engine::lm_head::{self, LmHeadPrecision};
use crate::engine::shared::drafts::dflash2;
use crate::engine::shared::drafts::dflash2::DFlash2Cfg;
use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::{GraphBuilder, NodeId, NodeIoView, TensorId, TensorView};
use g2cf_exec::arena::CACHE_LINE;
use g2cf_mme_desc::{MAX_BF16_K, MAX_M, N};
use std::collections::{BTreeMap, BTreeSet};

pub use lower::{joined, Bindings, Bound, Layout, Seat};

type Result<T> = std::result::Result<T, String>;

/// Verify rows of a step this plan follows (the compact Wave widths).
pub const WIDTHS: [u64; 5] = [2, 4, 8, 32, 64];
/// The program that sums the FP32 parts of a folded product and rounds once.
pub const FOLD_SUM: &str = "direct_df_fold_sum";
/// Tensor descriptors of one TPC launch (`Gaudi2TpcDesc::c_max_tensors_nr`,
/// vendor header, tier B).
pub(super) const TPC_TENSORS: usize = 16;
/// Columns of one block of the target's readout bank in the K = 0 plan.
pub(super) const HEAD_TILE: u64 = 4 * N as u64;
/// Scalars of the accept and the step the drafter reads.
pub(super) const HANDOFFS: [&str; 5] = ["cursor", "sp_depth", "tokens", "a_out", "cursor_out"];

pub(super) fn tap_name(i: usize) -> String {
    format!("df_tap_{i}")
}

/// One lane's step: `rows` verified rows, a context of `lmax` positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Geometry {
    pub rows: u64,
    pub lmax: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Element {
    Bf16,
    F32,
    I32,
}

impl Element {
    pub(super) fn of(dtype: SynDataType) -> Result<Self> {
        match dtype {
            SynDataType::Bf16 => Ok(Self::Bf16),
            SynDataType::Float => Ok(Self::F32),
            SynDataType::Int32 => Ok(Self::I32),
            other => Err(format!("unsupported drafter element {other:?}")),
        }
    }

    pub const fn bytes(self) -> u64 {
        match self {
            Self::Bf16 => 2,
            Self::F32 | Self::I32 => 4,
        }
    }
}

/// A tensor as a TPC program sees it. `dims` lists the fastest axis first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Operand {
    pub name: String,
    pub element: Element,
    pub dims: Vec<u64>,
}

/// One TPC launch the section needs: the graph's kernel, operands and
/// parameter bytes. Nothing here says a Direct program exists for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Kernel {
    pub node: String,
    pub guid: String,
    pub inputs: Vec<Operand>,
    pub outputs: Vec<Operand>,
    pub params: Vec<u8>,
}

/// How a matrix product is lowered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Form {
    /// `C[m, n] = A[m, k] x W` with one BF16 store. `W` is the drafter's own
    /// bank, packed as K rows of N.
    Dense,
    /// The same product against the target's readout bank, block by block
    /// in the K = 0 plan's packing. The drafter never copies that matrix.
    Head,
    /// A reduction longer than the encoder admits, fed by a concatenation.
    /// Each concatenated part is one product with an FP32 store into
    /// `sums[i]`. [`FOLD_SUM`] adds them and rounds to BF16 once, where the
    /// recipe's single product rounds. The concatenation is never copied.
    Folded {
        parts: Vec<String>,
        sums: Vec<String>,
    },
    /// Per KV head, `S[m, n] = Q[m, k] x K^T` with an FP32 store. The keys
    /// stay as the caches hold them, N rows of K.
    Scores,
    /// Per KV head, `O[m, n] = P[m, k] x V` with a BF16 store. The values
    /// stay as the caches hold them, K rows of N.
    Mix,
}

/// One matrix product of the section. `k` is the width of one reduction:
/// for [`Form::Folded`] the width of one part.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Product {
    pub node: String,
    pub form: Form,
    pub batch: u32,
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub a: String,
    pub b: String,
    pub c: String,
}

impl Product {
    /// Bytes of the right operand a step reads: weights, keys or values.
    #[cfg(test)]
    pub fn weight_bytes(&self) -> u64 {
        let parts = match &self.form {
            Form::Folded { parts, .. } => parts.len() as u64,
            _ => 1,
        };
        2 * u64::from(self.batch) * u64::from(self.k) * u64::from(self.n) * parts
    }
}

/// A scratch tensor in both layouts, relative to the scratch slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Allocation {
    /// Offset when bytes are reused after their last reader's level.
    pub offset: u64,
    /// Offset when every tensor keeps its bytes for the whole step.
    pub slot: u64,
    pub bytes: u64,
    /// Inclusive lifetime in levels, including every alias.
    pub first: usize,
    pub last: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Region {
    pub(super) offset: u64,
    pub(super) bytes: u64,
}

/// The drafter's own HBM bytes, relative to the slab its owner supplies:
/// weights, then the context caches, then the block state and outputs.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Storage {
    regions: BTreeMap<String, Region>,
    pub weights: u64,
    pub caches: u64,
    pub state: u64,
}

impl Storage {
    pub fn bytes(&self) -> u64 {
        self.weights + self.caches + self.state
    }

    /// Bytes behind the weights: the caches and the block state.
    pub fn own(&self) -> u64 {
        self.caches + self.state
    }

    /// Every tensor of the slab with its unpadded size.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, u64)> {
        self.regions.iter().map(|(n, r)| (n.as_str(), r.bytes))
    }

    // TODO(rusty-bends-overhaul): Every region is nonempty, cache-line aligned and disjoint from the others.
    fn reserve(&mut self, end: &mut u64, name: &str, bytes: u64) -> Result<()> {
        if bytes == 0 {
            return Err(format!("empty drafter buffer {name}"));
        }
        let offset = *end;
        *end = offset
            .checked_add(bytes)
            .and_then(|n| n.checked_next_multiple_of(CACHE_LINE))
            .ok_or("drafter storage overflow")?;
        if self
            .regions
            .insert(name.to_owned(), Region { offset, bytes })
            .is_some()
        {
            return Err(format!("duplicate drafter buffer {name}"));
        }
        Ok(())
    }
}

/// Packing of one weight bank: `parts` blocks of K rows of N.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Matrix {
    pub(super) k: u32,
    pub(super) n: u32,
    pub(super) parts: u32,
}

#[derive(Debug, PartialEq, Eq)]
pub struct DraftPlan {
    pub geometry: Geometry,
    /// Nodes whose predecessors have completed, level by level.
    pub levels: Vec<Vec<String>>,
    pub products: Vec<Product>,
    pub kernels: Vec<Kernel>,
    /// Reshapes that need no device work.
    pub views: usize,
    /// What the step hands over, with exact byte counts: the tap rows and
    /// the accept's scalars.
    pub inputs: BTreeMap<String, u64>,
    /// Target tensors the drafter reads and never owns.
    pub shared: BTreeMap<String, u64>,
    pub storage: Storage,
    pub scratch: BTreeMap<String, Allocation>,
    /// Scratch slab when bytes are reused across levels.
    pub scratch_peak: u64,
    /// Scratch slab when every tensor keeps its bytes for the whole step.
    pub scratch_total: u64,
    /// A reshaped tensor that lives in a tensor of the drafter's slab.
    aliases: BTreeMap<String, String>,
    matrices: BTreeMap<String, Matrix>,
}

impl DraftPlan {
    /// The plan of one lane's drafter section, or why this drafter, target
    /// or step is not covered. Nothing is silently narrowed.
    pub fn build(spec: &ModelSpec, dc: &DFlash2Cfg, geometry: Geometry) -> Result<Self> {
        admit(spec, dc, geometry)?;
        let g = graph(spec, dc, geometry);
        compile(&g, lm_head::weight_name(spec), dc, geometry)
    }

    /// Whether [`Self::pack`] transposes `name` into a new host buffer before upload.
    pub(super) fn is_packed_matrix(&self, name: &str) -> bool {
        self.matrices.contains_key(name)
    }
}

// TODO(rusty-bends-overhaul): Only the measured target, the released drafter geometry and the compact widths enter this plan.
// The drafter reads BF16 taps and the target's BF16 embedding and head, so
// FP8 target layers leave it unchanged.
fn admit(spec: &ModelSpec, dc: &DFlash2Cfg, g: Geometry) -> Result<()> {
    spec.validate().map_err(|e| e.to_string())?;
    if spec.family != ModelFamily::Qwen4Moe
        || spec.qwen4.is_none()
        || spec.lm_head != LmHeadPrecision::Bf16
        || (spec.hidden, spec.vocab) != (2048, 248320)
    {
        return Err("Direct DFlash2 drafter requires Qwen4-35B-A3B with a BF16 head".into());
    }
    dc.check_target(spec)?;
    if (
        dc.hidden,
        dc.nl,
        dc.intermediate,
        dc.n_heads,
        dc.n_kv_heads,
        dc.block,
        dc.kp,
        dc.taps.len(),
        dc.is_causal,
    ) != (2048, 5, 6144, 16, 2, 8, 512, 5, true)
    {
        return Err("Direct DFlash2 drafter covers only the five-layer causal 16/2-head drafter of Qwen4-35B-A3B".into());
    }
    if dc.lookup.rows != 0 {
        return Err("Direct DFlash2 drafter does not cover prompt-lookup rows".into());
    }
    if !WIDTHS.contains(&g.rows)
        || (g.rows > dc.block && (!matches!(g.rows, 32 | 64) || dc.block != 8))
    {
        return Err(format!(
            "Direct DFlash2 drafter covers 2, 4 or 8 verify rows or 32 or 64 prompt rows, not {}",
            g.rows
        ));
    }
    if dc.nvd != 0 && (dc.nvd >= spec.vocab || !dc.nvd.is_multiple_of(128)) {
        return Err(format!(
            "Direct DFlash2 drafter: draft vocabulary of {} rows",
            dc.nvd
        ));
    }
    // The attention mix reduces over every context row in one product.
    let rows = dc.ctx_rows(g.lmax);
    if g.lmax == 0 || rows > u64::from(MAX_BF16_K) || !rows.is_multiple_of(64) {
        return Err(format!(
            "Direct DFlash2 drafter: {rows} context rows do not fit one reduction of at most {MAX_BF16_K} in steps of 64"
        ));
    }
    Ok(())
}

/// The drafter section alone, on the tensors a speculative step gives it.
fn graph(spec: &ModelSpec, dc: &DFlash2Cfg, g: Geometry) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("direct_df2_T{}", g.rows));
    let i32s = SynDataType::Int32;
    let taps: Vec<TensorId> = (0..dc.taps.len())
        .map(|i| gb.add_persistent_tensor(tap_name(i), SynDataType::Bf16, &[spec.hidden, g.rows]))
        .collect();
    let cursor = gb.add_persistent_tensor("cursor", i32s, &[1]);
    let depth = gb.add_persistent_tensor("sp_depth", i32s, &[g.rows]);
    let tokens = gb.add_persistent_tensor("tokens", i32s, &[1, g.rows]);
    let a_out = gb.add_persistent_tensor("a_out", i32s, &[1]);
    let cursor_out = gb.add_persistent_tensor("cursor_out", i32s, &[1]);
    dflash2::append_step_drafter(
        &mut gb, spec, dc, &taps, g.rows, cursor, depth, tokens, a_out, cursor_out, g.lmax,
    );
    gb
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Home {
    Input,
    Shared,
    Weight,
    Cache,
    State,
}

pub(super) fn block_state(name: &str) -> bool {
    name.strip_prefix('D')
        .and_then(|rest| rest.split_once('_'))
        .is_some_and(|(layer, field)| {
            !layer.is_empty()
                && layer.bytes().all(|c| c.is_ascii_digit())
                && matches!(field, "kblk" | "vblk")
        })
}

// TODO(rusty-bends-overhaul): Every persistent tensor has exactly one owner: the step, the target or the drafter.
fn home(name: &str, head: &str, dc: &DFlash2Cfg) -> Result<Home> {
    let tap = name
        .strip_prefix("df_tap_")
        .and_then(|i| i.parse::<usize>().ok())
        .is_some_and(|i| i < dc.taps.len());
    Ok(if tap || HANDOFFS.contains(&name) {
        Home::Input
    } else if name == "embed_table" || (dc.nvd == 0 && name == head) {
        Home::Shared
    } else if name == "df_nofix" && dc.ring > 0 {
        // (where the context of its request begins, a lane's own. Zeros mean the first position to a ring;
        // to linear caches the words name slots, and stay as they were loaded)
        Home::State
    } else if dflash2::is_drafter_weight(name) || matches!(name, dflash2::DV_HEAD | dflash2::DV_IDS)
    {
        Home::Weight
    } else if dflash2::is_drafter_kv(name) {
        Home::Cache
    } else if block_state(name) || matches!(name, "blk_drafts" | "next_ids" | "blk_cand") {
        Home::State
    } else {
        return Err(format!("unclassified drafter tensor {name}"));
    })
}

pub(super) struct Shape {
    pub(super) batch: u64,
    pub(super) m: u64,
    pub(super) k: u64,
    pub(super) n: u64,
    pub(super) transpose_b: bool,
    pub(super) output: Element,
}

// TODO(rusty-bends-overhaul): A, B and C agree in fastest-first order before the declared transpose flag is used.
pub(super) fn shape(g: &GraphBuilder, i: usize, node: &NodeIoView<'_>) -> Result<Shape> {
    let ([a, b], [c]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return Err(format!("unexpected GEMM arity at {}", node.name));
    };
    let transpose_b = match g.node_attributes(NodeId(i)) {
        [0, x @ 0..=1] => *x != 0,
        _ => return Err(format!("unsupported GEMM parameters at {}", node.name)),
    };
    let ty = |t: &TensorView<'_>| Element::of(g.tensor_dtype(TensorId(t.id)));
    let rows = |t: &TensorView<'_>| -> Result<(u64, u64, u64)> {
        match (node.guid, t.dims) {
            ("gemm", [x, y]) => Ok((*x, *y, 1)),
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
    let output = ty(c)?;
    if ty(a)? != Element::Bf16
        || ty(b)? != Element::Bf16
        || output == Element::I32
        || [k, m, batch, n].contains(&0)
        || (m, batch) != (cm, cb)
        || rows(b)? != want
    {
        return Err(format!("inconsistent GEMM at {}", node.name));
    }
    Ok(Shape {
        batch,
        m,
        k,
        n,
        transpose_b,
        output,
    })
}

// TODO(rusty-bends-overhaul): Each reduction is whole, a multiple of 64 and within the encoder's qualified range.
pub(super) fn reduction(node: &str, m: u64, k: u64, n: u64) -> Result<(u32, u32, u32)> {
    if !(1..=u64::from(MAX_M)).contains(&m)
        || !(64..=u64::from(MAX_BF16_K)).contains(&k)
        || !k.is_multiple_of(64)
        || n == 0
    {
        return Err(format!(
            "matrix product {node} is {m} x {k} x {n}, outside the MME encoder"
        ));
    }
    let n = u32::try_from(n).map_err(|_| format!("matrix product {node} is too wide"))?;
    Ok((m as u32, k as u32, n))
}

pub(super) struct Block {
    pub(super) members: Vec<(String, u64)>,
    pub(super) bytes: u64,
    pub(super) first: usize,
    pub(super) last: usize,
}

// TODO(rusty-bends-overhaul): Blocks whose inclusive lifetimes intersect get disjoint cache-line aligned bytes.
pub(super) fn place(blocks: &[Block]) -> Result<(Vec<u64>, u64)> {
    let mut order: Vec<usize> = (0..blocks.len()).collect();
    order.sort_by_key(|&i| (blocks[i].first, std::cmp::Reverse(blocks[i].bytes), i));
    let mut offsets = vec![0; blocks.len()];
    let mut active = Vec::<(u64, u64, usize)>::new();
    let mut peak = 0;
    for i in order {
        let block = &blocks[i];
        active.retain(|&(_, _, last)| last >= block.first);
        active.sort_unstable();
        let size = block
            .bytes
            .checked_next_multiple_of(CACHE_LINE)
            .ok_or("scratch alignment overflow")?;
        let mut start = 0u64;
        for &(lo, hi, _) in &active {
            if lo.saturating_sub(start) >= size {
                break;
            }
            start = start.max(hi);
        }
        let end = start.checked_add(size).ok_or("drafter scratch overflow")?;
        active.push((start, end, block.last));
        offsets[i] = start;
        peak = peak.max(end);
    }
    Ok((offsets, peak))
}

fn compile(g: &GraphBuilder, head: &str, dc: &DFlash2Cfg, geometry: Geometry) -> Result<DraftPlan> {
    // The section has data edges only. An ordering the planner does not
    // model must not be dropped.
    if !g.direct_dependencies()?.is_empty() || !g.dep_groups().is_empty() {
        return Err("unexpected control dependency in the drafter section".into());
    }
    let nodes = g.node_io_views();
    let count = nodes.len();

    // Tensors, their single writers and their readers.
    let mut tensors = BTreeMap::<usize, (&str, Element, &[u64], u64, bool)>::new();
    let mut names = BTreeMap::<&str, usize>::new();
    let mut writers = BTreeMap::<usize, usize>::new();
    let mut readers = BTreeMap::<usize, Vec<usize>>::new();
    for (i, node) in nodes.iter().enumerate() {
        for t in node.inputs.iter().chain(&node.outputs) {
            let element = Element::of(g.tensor_dtype(TensorId(t.id)))?;
            tensors.insert(t.id, (t.name, element, t.dims, t.bytes, t.persistent));
            if names.insert(t.name, t.id).is_some_and(|id| id != t.id) {
                return Err(format!("ambiguous tensor {}", t.name));
            }
        }
        for t in &node.inputs {
            readers.entry(t.id).or_default().push(i);
        }
        for t in &node.outputs {
            if writers.insert(t.id, i).is_some() {
                return Err(format!("multiple producers for {}", t.name));
            }
        }
    }
    let mut homes = BTreeMap::<usize, Home>::new();
    for (&id, &(name, _, _, bytes, persistent)) in &tensors {
        if bytes == 0 {
            return Err(format!("empty drafter tensor {name}"));
        }
        if persistent {
            homes.insert(id, home(name, head, dc)?);
        }
    }

    // Reshapes are views. A first-axis concatenation is admitted only as
    // the left operand of one product too long for a single reduction.
    let mut views = BTreeSet::new();
    let mut links = BTreeMap::<usize, usize>::new();
    let mut folds = BTreeMap::<usize, usize>::new();
    for (i, node) in nodes.iter().enumerate() {
        match (node.guid, node.inputs.as_slice(), node.outputs.as_slice()) {
            ("reshape", [a], [b]) => {
                if a.bytes != b.bytes || tensors[&a.id].1 != tensors[&b.id].1 {
                    return Err(format!("reshape {} changes the bytes", node.name));
                }
                views.insert(i);
                links.insert(b.id, a.id);
            }
            ("concat", parts, [out]) => {
                let user = match readers.get(&out.id).map(Vec::as_slice) {
                    Some([user]) if nodes[*user].guid == "gemm" => *user,
                    _ => return Err(format!("unsupported concatenation {}", node.name)),
                };
                let whole = parts.iter().all(|p| {
                    p.dims.len() == 2 && p.dims == parts[0].dims && p.bytes == parts[0].bytes
                });
                if g.node_attributes(NodeId(i)) != 0u32.to_le_bytes()
                    || out.persistent
                    || nodes[user].inputs[0].id != out.id
                    || parts.len() < 2
                    || !whole
                    || out.dims.first().copied() <= Some(u64::from(MAX_BF16_K))
                    || parts.iter().map(|p| p.id).collect::<BTreeSet<_>>().len() != parts.len()
                {
                    return Err(format!("unsupported concatenation {}", node.name));
                }
                folds.insert(user, i);
            }
            ("reshape" | "concat" | "split", ..) => {
                return Err(format!("unsupported view {}", node.name));
            }
            _ => {}
        }
    }

    // Levels. A view takes no level of its own.
    // TODO(rusty-bends-overhaul): Every producer retires in an earlier level than each of its readers.
    let mut after = vec![BTreeSet::new(); count];
    let mut pending = vec![0usize; count];
    for (i, node) in nodes.iter().enumerate() {
        for t in &node.inputs {
            match writers.get(&t.id) {
                Some(&from) if from == i => {
                    return Err(format!("{} reads its own output", node.name));
                }
                Some(&from) => {
                    if after[from].insert(i) {
                        pending[i] += 1;
                    }
                }
                None if t.persistent => {}
                None => return Err(format!("no producer for {}", t.name)),
            }
        }
    }
    let mut level = vec![0usize; count];
    let mut levels = Vec::<Vec<usize>>::new();
    let mut ready: Vec<usize> = (0..count).filter(|&i| pending[i] == 0).collect();
    let mut done = 0;
    while !ready.is_empty() {
        ready.sort_unstable();
        for i in std::mem::take(&mut ready) {
            let work = !views.contains(&i);
            if work {
                if levels.len() <= level[i] {
                    levels.resize(level[i] + 1, vec![]);
                }
                levels[level[i]].push(i);
            }
            done += 1;
            for &j in &after[i] {
                level[j] = level[j].max(level[i] + usize::from(work));
                pending[j] -= 1;
                if pending[j] == 0 {
                    ready.push(j);
                }
            }
        }
    }
    if done != count {
        return Err("cycle in the drafter section".into());
    }

    // Products and kernels, in graph order.
    let operand = |t: &TensorView<'_>| Operand {
        name: t.name.to_owned(),
        element: tensors[&t.id].1,
        dims: t.dims.to_vec(),
    };
    let mut plan = DraftPlan {
        geometry,
        levels: levels
            .iter()
            .map(|l| l.iter().map(|&i| nodes[i].name.to_owned()).collect())
            .collect(),
        products: vec![],
        kernels: vec![],
        views: views.len(),
        inputs: BTreeMap::new(),
        shared: BTreeMap::new(),
        storage: Storage::default(),
        scratch: BTreeMap::new(),
        scratch_peak: 0,
        scratch_total: 0,
        aliases: BTreeMap::new(),
        matrices: BTreeMap::new(),
    };
    // FP32 parts of folded products: name, bytes, first and last level.
    let mut sums = Vec::<(String, u64, usize, usize)>::new();
    let mut dropped = BTreeSet::new();
    for (i, node) in nodes.iter().enumerate() {
        if views.contains(&i) || node.guid == "concat" {
            continue;
        }
        if !matches!(node.guid, "gemm" | "batch_gemm") {
            if node.inputs.len() + node.outputs.len() > TPC_TENSORS {
                return Err(format!(
                    "{} binds more than {TPC_TENSORS} tensors",
                    node.name
                ));
            }
            plan.kernels.push(Kernel {
                node: node.name.to_owned(),
                guid: node.guid.to_owned(),
                inputs: node.inputs.iter().map(operand).collect(),
                outputs: node.outputs.iter().map(operand).collect(),
                params: g.node_attributes(NodeId(i)).to_vec(),
            });
            continue;
        }
        let s = shape(g, i, node)?;
        let (a, b, c) = (&node.inputs[0], &node.inputs[1], &node.outputs[0]);
        let unsupported = || format!("unsupported matrix product {}", node.name);
        if c.persistent || homes.get(&a.id).is_some_and(|h| *h != Home::Input) {
            return Err(unsupported());
        }
        let product = |form, m, k, n| Product {
            node: node.name.to_owned(),
            form,
            batch: s.batch as u32,
            m,
            k,
            n,
            a: a.name.to_owned(),
            b: b.name.to_owned(),
            c: c.name.to_owned(),
        };
        let weight = homes.get(&b.id).copied();
        match (node.guid, s.transpose_b, s.output, weight) {
            ("gemm", true, Element::Bf16, Some(Home::Shared)) if b.name == head => {
                let (m, k, n) = reduction(node.name, s.m, s.k, s.n)?;
                plan.products.push(product(Form::Head, m, k, n));
            }
            ("gemm", true, Element::Bf16, Some(Home::Weight)) => {
                let parts = match folds.get(&i) {
                    Some(&cat) => nodes[cat].inputs.as_slice(),
                    None => &[],
                };
                let pieces = parts.len().max(1) as u64;
                let (m, k, n) = reduction(node.name, s.m, s.k / pieces, s.n)?;
                let matrix = Matrix {
                    k,
                    n,
                    parts: pieces as u32,
                };
                if plan
                    .matrices
                    .insert(b.name.to_owned(), matrix)
                    .is_some_and(|old| old != matrix)
                {
                    return Err(format!("{} is read in two layouts", b.name));
                }
                if parts.is_empty() {
                    plan.products.push(product(Form::Dense, m, k, n));
                    continue;
                }
                // The parts take the concatenation's level. The sum takes
                // the product's.
                let cat = folds[&i];
                let names: Vec<String> = (0..parts.len())
                    .map(|p| format!("{}.sum{p}", c.name))
                    .collect();
                for name in &names {
                    sums.push((name.clone(), 4 * s.m * s.n, level[cat], level[i]));
                }
                dropped.insert(a.id);
                plan.products.push(Product {
                    node: nodes[cat].name.to_owned(),
                    form: Form::Folded {
                        parts: parts.iter().map(|p| p.name.to_owned()).collect(),
                        sums: names.clone(),
                    },
                    ..product(Form::Dense, m, k, n)
                });
                if names.len() + 1 > TPC_TENSORS {
                    return Err(format!(
                        "{} sums more than {} parts",
                        node.name,
                        TPC_TENSORS - 1
                    ));
                }
                plan.kernels.push(Kernel {
                    node: node.name.to_owned(),
                    guid: FOLD_SUM.to_owned(),
                    inputs: names
                        .into_iter()
                        .map(|name| Operand {
                            name,
                            element: Element::F32,
                            dims: c.dims.to_vec(),
                        })
                        .collect(),
                    outputs: vec![operand(c)],
                    params: vec![],
                });
            }
            ("batch_gemm", true, Element::F32, Some(Home::Cache | Home::State))
                if !a.persistent =>
            {
                let (m, k, n) = reduction(node.name, s.m, s.k, s.n)?;
                plan.products.push(product(Form::Scores, m, k, n));
            }
            ("batch_gemm", false, Element::Bf16, Some(Home::Cache | Home::State))
                if !a.persistent =>
            {
                let (m, k, n) = reduction(node.name, s.m, s.k, s.n)?;
                plan.products.push(product(Form::Mix, m, k, n));
            }
            _ => return Err(unsupported()),
        }
    }
    if folds.len() != dropped.len() {
        return Err("a concatenation does not feed a folded product".into());
    }

    // The drafter's own slab, and what it expects from the step and the target.
    let mut owned = [vec![], vec![], vec![]];
    for (&id, &home) in &homes {
        let (name, _, _, bytes, _) = tensors[&id];
        match home {
            Home::Input => {
                plan.inputs.insert(name.to_owned(), bytes);
            }
            Home::Shared => {
                plan.shared.insert(name.to_owned(), bytes);
            }
            Home::Weight => owned[0].push((name, bytes)),
            Home::Cache => owned[1].push((name, bytes)),
            Home::State => owned[2].push((name, bytes)),
        }
    }
    let mut end = 0;
    let mut sizes = [0; 3];
    for (part, size) in owned.iter_mut().zip(&mut sizes) {
        part.sort_unstable();
        let start = end;
        for &(name, bytes) in part.iter() {
            plan.storage.reserve(&mut end, name, bytes)?;
        }
        *size = end - start;
    }
    [
        plan.storage.weights,
        plan.storage.caches,
        plan.storage.state,
    ] = sizes;
    for (name, matrix) in &plan.matrices {
        let want = 2 * u64::from(matrix.k) * u64::from(matrix.n) * u64::from(matrix.parts);
        if plan.storage.regions.get(name).map(|r| r.bytes) != Some(want) {
            return Err(format!("incomplete weight bank {name}"));
        }
    }

    // Scratch. Reshapes of one source share its bytes. A chain that ends in
    // a tensor of the drafter's slab lives there, any other is one block.
    // TODO(rusty-bends-overhaul): Every view covers exactly the bytes of the tensor it aliases.
    let root = |mut id: usize| {
        while let Some(&next) = links.get(&id) {
            id = next;
        }
        id
    };
    let mut groups = BTreeMap::<usize, Vec<usize>>::new();
    for &id in tensors.keys() {
        groups.entry(root(id)).or_default().push(id);
    }
    let mut anchor = BTreeMap::<usize, usize>::new();
    for (&source, members) in &groups {
        let fixed: Vec<usize> = members
            .iter()
            .copied()
            .filter(|id| homes.contains_key(id))
            .collect();
        let to = match fixed.as_slice() {
            [] => source,
            [id] if members.len() == 1 || homes[id] == Home::State => *id,
            _ => return Err(format!("unsupported reshape of {}", tensors[&source].0)),
        };
        anchor.extend(members.iter().map(|&id| (id, to)));
    }
    let mut blocks = Vec::<Block>::new();
    let mut index = BTreeMap::<usize, usize>::new();
    for (i, node) in nodes.iter().enumerate() {
        for t in node.inputs.iter().chain(&node.outputs) {
            if t.persistent || dropped.contains(&t.id) {
                continue;
            }
            let group = anchor[&t.id];
            if homes.contains_key(&group) {
                plan.aliases
                    .insert(t.name.to_owned(), tensors[&group].0.to_owned());
                continue;
            }
            let at = *index.entry(group).or_insert_with(|| {
                blocks.push(Block {
                    members: vec![],
                    bytes: 0,
                    first: usize::MAX,
                    last: 0,
                });
                blocks.len() - 1
            });
            let block = &mut blocks[at];
            if !block.members.iter().any(|(name, _)| name == t.name) {
                block.members.push((t.name.to_owned(), t.bytes));
            }
            block.bytes = block.bytes.max(t.bytes);
            block.first = block.first.min(level[i]);
            block.last = block.last.max(level[i]);
        }
    }
    for (name, bytes, first, last) in sums {
        blocks.push(Block {
            members: vec![(name, bytes)],
            bytes,
            first,
            last,
        });
    }
    let (offsets, peak) = place(&blocks)?;
    let mut slot = 0u64;
    for (block, offset) in blocks.iter().zip(offsets) {
        for (name, bytes) in &block.members {
            let allocation = Allocation {
                offset,
                slot,
                bytes: *bytes,
                first: block.first,
                last: block.last,
            };
            if plan.scratch.insert(name.clone(), allocation).is_some() {
                return Err(format!("ambiguous scratch tensor {name}"));
            }
        }
        slot = slot
            .checked_add(block.bytes)
            .and_then(|n| n.checked_next_multiple_of(CACHE_LINE))
            .ok_or("drafter scratch overflow")?;
    }
    plan.scratch_peak = peak;
    plan.scratch_total = slot;
    Ok(plan)
}

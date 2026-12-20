//! Host-only layout of one replay-form target step of 1, 2, 4, 8, 32 or 64 packed rows.
//! The graph is the engine's own speculative trunk: `gaudium_gdn_f32r`
//! replays the rows the previous step accepted, PLE and the convolution
//! state resume from the checkpoint row named by `a_in`, and attention
//! writes its caches in place at `cursor + row`.
//!
//! One model layout serves the plain one-row step and every width, so a
//! width can change between steps and a plain row can hand its state to the
//! first replay step. A context of more than one 4096-token KV chunk grows
//! the caches, the rotary tables and the block scores, never a row-shaped
//! region. Nothing here submits work or owns a device buffer.
use super::{
    attention::Attention, connect, geometry, lifetimes, place, schedule, DecodePlan, Links,
    NodeIoView, Result, Shape, Span, Tile, CACHE_LINE,
};
use crate::engine::qwen4::{
    classify, classify_step, graphs, is_q4_weight_or_table, split_layer, BufKind, ModelSpec,
    Q4Plan, KV_CHUNK,
};
use crate::synapse::graph::GraphBuilder;
use crate::verified::q4_pair_slot;
use g2cf_exec::arena::SRAM_BYTES;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};
use std::collections::{BTreeMap, BTreeSet};

/// Rows of every replay ring and checkpoint pair, shared by all widths.
pub const RING: u64 = 64;
/// Packed target rows of one step. One row is the replay form of a plain token.
pub const WIDTHS: [u64; 6] = [1, 2, 4, 8, 32, 64];
/// Largest replay context: 256 KV chunks of 4096 positions.
pub const MAX_CTX: u64 = 1_048_576;
// The selection kernel ranks every four-token block of the context in one row.
const _: () = assert!(MAX_CTX / graphs::QSA_KERNEL_GROUP <= graphs::QSA_SELECT_MAX_BLOCKS);
/// MME tiles of one launched product: a single descriptor list.
pub(in super::super) const LIST_TILES: u32 = 64;

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
struct Region {
    offset: u64,
    bytes: u64,
}

/// Model bytes common to the plain step and all widths.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Layout {
    fixed: BTreeMap<String, Region>,
    pairs: BTreeMap<String, [Region; 2]>,
    pub weights: u64,
    pub kv: u64,
    /// Both sides of every state and replay pair, then the one-row checkpoints.
    pub recurrent: u64,
    pub step_io: u64,
    /// The final fixed regions are QSA gather outputs, overwritten before use.
    pub(in super::super) gather_offset: u64,
    bytes: u64,
}

impl Layout {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn pairs(&self) -> usize {
        self.pairs.len()
    }

    // TODO(rusty-bends-overhaul): Every region is nonempty, cache-line aligned and disjoint from all earlier ones.
    fn reserve(&mut self, bytes: u64) -> Result<Region> {
        if bytes == 0 {
            return Err("empty model buffer".into());
        }
        let offset = self.bytes;
        self.bytes = offset
            .checked_add(bytes)
            .and_then(|n| n.checked_next_multiple_of(CACHE_LINE))
            .ok_or("model storage overflow")?;
        Ok(Region { offset, bytes })
    }

    fn fixed(&mut self, tensors: BTreeMap<String, u64>) -> Result<u64> {
        let start = self.bytes;
        for (name, bytes) in tensors {
            let r = self.reserve(bytes)?;
            if self.fixed.insert(name.clone(), r).is_some() {
                return Err(format!("duplicate model buffer {name}"));
            }
        }
        Ok(self.bytes - start)
    }
}

/// A BF16 product with a fixed weight. Routed expert products are not here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dense {
    pub node: String,
    pub operands: [String; 3],
    pub shape: Shape,
    /// A projection of the recurrent, embedding or attention path.
    pub sequence: bool,
}

#[derive(Debug)]
pub struct RowsPlan {
    pub rows: u64,
    pub max_ctx: u64,
    pub(in super::super) batched: bool,
    pub(in super::super) graph: GraphBuilder,
    activations: BTreeMap<String, Region>,
    sizes: BTreeMap<String, u64>,
    plain: BTreeMap<String, u64>,
    pub layout: Layout,
    /// Every activation except the cache gathers, each byte assigned once per step.
    pub scratch_bytes: u64,
    /// The part of that slab the sequence nodes read or write.
    pub sequence_bytes: u64,
    /// The same activations and the gathers when storage is reused by level.
    pub peak_bytes: u64,
    /// Gathered K and V rows of all attention layers, bound in HBM.
    pub gather_bytes: u64,
    pub shapes: BTreeMap<Shape, usize>,
    pub attention: BTreeMap<String, Attention>,
    pub dense: Vec<Dense>,
    /// Products left to the routed expert path.
    pub routed: usize,
}

fn step(spec: &ModelSpec, rows: u64, ctx: u64) -> GraphBuilder {
    let mut gb = GraphBuilder::new(format!("direct_q4_replay_T{rows}"));
    graphs::append_q4_spec_trunk_verify_slots(
        &mut gb,
        spec,
        ctx,
        ctx / KV_CHUNK,
        &[rows],
        RING,
        true,
        true,
        true,
    );
    gb
}

fn gather(name: &str) -> bool {
    split_layer(name).is_some_and(|(_, field)| matches!(field, "kg" | "vg"))
}

/// Recurrent, embedding and attention work: its kernels, its fixed-weight
/// projections and the three FP32 attention products. Hyper-connections,
/// experts and the readout belong to other parts of the step.
fn sequence(node: &NodeIoView<'_>) -> bool {
    let kernel = [
        "gaudium_gdn_",
        "gaudium_ple_",
        "gaudium_qsa_",
        "gaudium_attn_",
    ];
    let product = [
        "qkvz_gemm",
        "ba_gemm",
        "attn_gemm",
        "ple_k_gemm",
        "ple_v_gemm",
        "qg_gemm",
        "k_gemm",
        "v_gemm",
        "iqk_gemm",
        "qsa_dot",
        "qk",
        "pv",
    ];
    kernel.iter().any(|p| node.guid.starts_with(p))
        || matches!(node.guid, "gemm" | "batch_gemm")
            && split_layer(node.name).is_some_and(|(_, field)| product.contains(&field))
}


fn classify_slot_step(name: &str) -> (BufKind, String) {
    if let Some((j, rest)) = crate::core::lanes::slot_bound(name) {
        let pfx = format!("s{j}_");
        // Batched decode slots run with write_ckpt = false (S_out/cs_out/ps_out are the live next state).
        match classify(rest) {
            BufKind::Pair { pair, side } => (
                BufKind::Pair {
                    pair: format!("{pfx}{pair}"),
                    side,
                },
                format!("{pfx}{rest}"),
            ),
            kind => (kind, format!("{pfx}{rest}")),
        }
    } else {
        classify_step(name)
    }
}

impl RowsPlan {
    /// Plan the target rows of one step. The widths share every model region.
    // TODO(rusty-bends-overhaul): Each width binds the same state pairs, caches
    // and controls, and its ring outputs are prefixes of RING rows.
    pub fn build(spec: &ModelSpec, rows: u64) -> Result<Self> {
        Self::replay(spec, rows, KV_CHUNK, RING)
    }

    /// Plan the target rows of one step for `max_ctx` positions: a multiple
    /// of 4096 from 4096 through [`MAX_CTX`]. Every width shares the model
    /// regions of that context. The owner keeps `cursor + rows <= max_ctx`.
    pub fn build_ctx(spec: &ModelSpec, rows: u64, max_ctx: u64) -> Result<Self> {
        Self::replay(spec, rows, max_ctx, RING)
    }

    /// [`Self::build_ctx`] for an owner that runs no step wider than
    /// `widest`. The K and V gather planes reserve `widest` rows, not
    /// [`RING`]. Plans of different `widest` do not share a layout.
    pub fn build_ctx_capped(
        spec: &ModelSpec,
        rows: u64,
        max_ctx: u64,
        widest: u64,
    ) -> Result<Self> {
        Self::replay(spec, rows, max_ctx, widest)
    }

    // TODO(rusty-bends-overhaul): The context is whole KV chunks within the
    // kernels' block range, and every width up to `widest` binds the same
    // state pairs, caches, tables and controls.
    fn replay(spec: &ModelSpec, rows: u64, max_ctx: u64, widest: u64) -> Result<Self> {
        if !WIDTHS.contains(&rows) {
            return Err(format!("unsupported replay width {rows}"));
        }
        if !WIDTHS.contains(&widest) || rows > widest {
            return Err(format!(
                "replay width {rows} exceeds the widest planned step {widest}"
            ));
        }
        if !(KV_CHUNK..=MAX_CTX).contains(&max_ctx) || !max_ctx.is_multiple_of(KV_CHUNK) {
            return Err(format!(
                "unsupported Qwen4 Direct replay context {max_ctx} \
                 (expected {KV_CHUNK}..={MAX_CTX}, a multiple of {KV_CHUNK})"
            ));
        }
        // The plain graph also checks the measured Qwen4 geometry.
        // Its tensors are whole-row prefixes of the regions the steps size.
        let plain = DecodePlan::graph(spec)?;
        let mut src = Q4Plan {
            n_experts: 256,
            ..Default::default()
        };
        src.add_model_graph(&plain);
        let mut own = None;
        for width in WIDTHS {
            let g = step(spec, width, max_ctx);
            src.add_step_graph(&g);
            if width == rows {
                own = Some(g);
            }
        }
        let g = own.ok_or("missing replay graph")?;
        let nodes = g.node_io_views();

        let mut links = Links::new();
        let mut views = BTreeSet::new();
        for (i, node) in nodes.iter().enumerate() {
            if connect(&g, i, node, &mut links)? {
                views.insert(i);
            }
        }
        let order = schedule(&g, &nodes, &views)?;
        // TODO(rusty-bends-overhaul): each gathered plane and each indexer
        // score plane (four FP32 heads per row and block) must fit the
        // checked HBM scratch bound.
        let mut blocks = lifetimes(
            &nodes,
            &order,
            &links,
            (256 * 2176 * 2 * 2 * rows)
                .max(4 * rows * max_ctx)
                .max(SRAM_BYTES),
        )?;
        let peak_bytes = place(&mut blocks, u64::MAX / 2)?;
        // Without reuse a block keeps its bytes for the whole step. The
        // gathers are the largest rows and move to HBM, as in the token plan.
        let touched: BTreeSet<&str> = nodes
            .iter()
            .filter(|n| sequence(n))
            .flat_map(|n| n.inputs.iter().chain(&n.outputs).map(|t| t.name))
            .collect();
        let mut moved = BTreeMap::new();
        let mut sizes = BTreeMap::new();
        let mut gather_bytes = 0;
        let mut sequence_bytes = 0u64;
        let mut kept = Vec::with_capacity(blocks.len());
        for mut b in blocks {
            b.first = 0;
            b.last = order.levels.len();
            if b.members.iter().any(|(name, _, _)| gather(name)) {
                let [(name, 0, bytes)] = b.members.as_slice() else {
                    return Err("aliased cache gather".into());
                };
                // Reserve the widest step, so the model regions do not depend on the width.
                if *bytes != b.bytes
                    || !bytes.is_multiple_of(rows)
                    || moved
                        .insert(name.to_string(), *bytes / rows * widest)
                        .is_some()
                {
                    return Err(format!("unexpected cache gather {name}"));
                }
                sizes.insert(name.to_string(), *bytes);
                gather_bytes += *bytes;
            } else {
                if b.members.iter().any(|(name, _, _)| touched.contains(name)) {
                    sequence_bytes += b.bytes.next_multiple_of(CACHE_LINE);
                }
                kept.push(b);
            }
        }
        let scratch_bytes = place(&mut kept, u64::MAX / 2)?;
        let mut activations = BTreeMap::new();
        for b in &kept {
            for &(name, off, bytes) in &b.members {
                let r = Region {
                    offset: b.offset + off,
                    bytes,
                };
                if activations.insert(name.to_owned(), r).is_some() {
                    return Err(format!("ambiguous tensor {name}"));
                }
            }
        }
        // The embedding rows of this width live in the slab, like the plain row.
        src.scratch.remove("L1_ple_emb");

        let mut layout = Layout::default();
        layout.weights = layout.fixed(src.weights)?;
        layout.kv = layout.fixed(src.kv)?;
        let start = layout.bytes;
        for (name, bytes) in src.pairs {
            let pair = [layout.reserve(bytes)?, layout.reserve(bytes)?];
            layout.pairs.insert(name, pair);
        }
        layout.fixed(src.ckpts)?;
        layout.recurrent = layout.bytes - start;
        layout.step_io = layout.fixed(src.scratch)?;
        // TODO(rusty-bends-overhaul): exactly the K/V gather planes follow
        // this boundary. The pinned gather writes even the unused slots.
        layout.gather_offset = layout.bytes;
        layout.step_io += layout.fixed(moved)?;

        let mut plan = Self {
            rows,
            max_ctx,
            batched: false,
            activations,
            sizes,
            plain: BTreeMap::new(),
            layout,
            scratch_bytes,
            sequence_bytes,
            peak_bytes,
            gather_bytes,
            shapes: BTreeMap::new(),
            attention: BTreeMap::new(),
            dense: vec![],
            routed: 0,
            graph: g.clone(),
        };
        for (name, _, _, bytes) in g.persistent_tensor_specs() {
            plan.sizes.insert(name, bytes);
        }
        for (name, _, _, bytes) in plain.persistent_tensor_specs() {
            plan.plain.insert(name, bytes);
        }
        for (i, node) in nodes.iter().enumerate() {
            if !matches!(node.guid, "gemm" | "batch_gemm") {
                continue;
            }
            let shape = geometry(&g, i, node)?;
            *plan.shapes.entry(shape.clone()).or_default() += 1;
            if let Some(op) = Attention::from_graph_rows(node, &shape, rows)? {
                plan.attention.insert(node.name.to_owned(), op);
                continue;
            }
            let [a, b, c] = [&node.inputs[0], &node.inputs[1], &node.outputs[0]];
            if (shape.m, shape.batch, shape.transpose_b, shape.output) == (rows, 1, true, "bf16")
                && b.persistent
                && (is_q4_weight_or_table(b.name) || b.name.ends_with("_ahc_W_dn_inj"))
                && (!a.persistent || a.name == "L1_ple_emb")
                && !c.persistent
            {
                plan.dense.push(Dense {
                    node: node.name.to_owned(),
                    operands: [a, b, c].map(|t| t.name.to_owned()),
                    shape,
                    sequence: sequence(node),
                });
            } else {
                plan.routed += 1;
            }
        }
        Ok(plan)
    }

    /// Plan a multi-lane K=0 batched decode step at 4096 context.
    pub fn build_batched(spec: &ModelSpec, rows: u64) -> Result<Self> {
        Self::build_batched_ctx(spec, rows, KV_CHUNK)
    }

    /// Plan a multi-lane K=0 batched decode step (`rows` in `{2, 4, 8, 32, 64}`,
    /// `max_ctx` in `4096..=1_048_576` multiple of 4096, multi-chunk QSA `nch = max_ctx / 4096`).
    pub fn build_batched_ctx(spec: &ModelSpec, rows: u64, max_ctx: u64) -> Result<Self> {
        if !matches!(rows, 2 | 4 | 8 | 32 | 64) {
            return Err(format!("unsupported batched Qwen4 width {rows} (expected 2, 4, 8, 32 or 64)"));
        }
        if !(KV_CHUNK..=1_048_576).contains(&max_ctx) || !max_ctx.is_multiple_of(KV_CHUNK) {
            return Err(format!("unsupported Qwen4 Direct max_ctx {max_ctx} (expected 4096..=1048576, mult 4096)"));
        }
        let nch = max_ctx / KV_CHUNK;
        let plain = DecodePlan::graph(spec)?;
        let mut src = Q4Plan {
            n_experts: 256,
            ..Default::default()
        };
        src.add_model_graph(&plain);
        let g = graphs::build_q4_batched_decode_step_graph_mode(
            spec,
            max_ctx,
            nch,
            rows,
            true,
            false,
            true,
            &[],
        );
        // Classify every persistent tensor of the batched graph, preserving `s{j}_` lane prefixes.
        for (name, _, _, bytes) in g.persistent_tensor_specs() {
            if crate::engine::mme_moe::is_mme_wave_ctrl_tensor(&name) {
                continue;
            }
            if let Some(base) = crate::engine::mme_moe::mme_wave_sentinel_base(&name) {
                src.add(base, bytes * src.n_experts.max(1));
                continue;
            }
            match classify_slot_step(&name) {
                (BufKind::Pair { pair, .. }, _) => {
                    let e = src.pairs.entry(pair).or_insert(0);
                    *e = (*e).max(bytes);
                }
                (BufKind::Ckpt, planned) => {
                    let e = src.ckpts.entry(planned).or_insert(0);
                    *e = (*e).max(bytes);
                }
                (BufKind::Kv, planned) => {
                    let e = src.kv.entry(planned).or_insert(0);
                    *e = (*e).max(bytes);
                }
                _ => {
                    src.add(&name, bytes);
                }
            }
        }
        let rope_bytes = 128u64 * max_ctx * 4;
        for rn in ["rope_c", "rope_s"] {
            if let Some(v) = src.weights.get_mut(rn) {
                *v = (*v).max(rope_bytes);
            }
        }
        let nodes = g.node_io_views();
        let mut links = Links::new();
        let mut views = BTreeSet::new();
        for (i, node) in nodes.iter().enumerate() {
            if connect(&g, i, node, &mut links)? {
                views.insert(i);
            }
        }
        let order = schedule(&g, &nodes, &views)?;
        let mut blocks = lifetimes(
            &nodes,
            &order,
            &links,
            (256 * 2176 * 2 * 2 * rows).max(max_ctx * 16).max(SRAM_BYTES),
        )?;
        let peak_bytes = place(&mut blocks, u64::MAX / 2)?;
        let touched: BTreeSet<&str> = nodes
            .iter()
            .filter(|n| sequence(n))
            .flat_map(|n| n.inputs.iter().chain(&n.outputs).map(|t| t.name))
            .collect();
        let mut moved = BTreeMap::new();
        let mut sizes = BTreeMap::new();
        let mut gather_bytes = 0u64;
        let mut sequence_bytes = 0u64;
        let mut kept = Vec::with_capacity(blocks.len());
        for mut b in blocks {
            b.first = 0;
            b.last = order.levels.len();
            if b.members.iter().any(|(name, _, _)| {
                let rest = crate::core::lanes::slot_bound(name).map_or(*name, |(_, r)| r);
                gather(rest)
            }) {
                let [(name, 0, bytes)] = b.members.as_slice() else {
                    return Err("aliased cache gather in batched plan".into());
                };
                if *bytes != b.bytes || moved.insert((*name).to_string(), *bytes).is_some() {
                    return Err(format!("unexpected batched cache gather {name}"));
                }
                sizes.insert((*name).to_string(), *bytes);
                gather_bytes += *bytes;
            } else {
                if b.members.iter().any(|(name, _, _)| touched.contains(name)) {
                    sequence_bytes += b.bytes.next_multiple_of(CACHE_LINE);
                }
                kept.push(b);
            }
        }
        let scratch_bytes = place(&mut kept, u64::MAX / 2)?;
        let mut activations = BTreeMap::new();
        for b in &kept {
            for &(name, off, bytes) in &b.members {
                let r = Region {
                    offset: b.offset + off,
                    bytes,
                };
                if activations.insert(name.to_owned(), r).is_some() {
                    return Err(format!("ambiguous batched tensor {name}"));
                }
            }
        }
        // Keep L1_ple_emb in model layout (fixed) so host uploads per-lane PLE embeddings each step.
        let mut layout = Layout::default();
        layout.weights = layout.fixed(src.weights)?;
        layout.kv = layout.fixed(src.kv)?;
        let start = layout.bytes;
        for (name, bytes) in src.pairs {
            let pair = [layout.reserve(bytes)?, layout.reserve(bytes)?];
            layout.pairs.insert(name, pair);
        }
        layout.fixed(src.ckpts)?;
        layout.recurrent = layout.bytes - start;
        layout.step_io = layout.fixed(src.scratch)?;
        layout.gather_offset = layout.bytes;
        layout.step_io += layout.fixed(moved)?;

        let mut plan = Self {
            rows,
            max_ctx,
            batched: true,
            activations,
            sizes,
            plain: BTreeMap::new(),
            layout,
            scratch_bytes,
            sequence_bytes,
            peak_bytes,
            gather_bytes,
            shapes: BTreeMap::new(),
            attention: BTreeMap::new(),
            dense: vec![],
            routed: 0,
            graph: g.clone(),
        };
        for (name, _, _, bytes) in g.persistent_tensor_specs() {
            plan.sizes.insert(name, bytes);
        }
        for (name, _, _, bytes) in plain.persistent_tensor_specs() {
            plan.plain.insert(name, bytes);
        }
        for (i, node) in nodes.iter().enumerate() {
            if !matches!(node.guid, "gemm" | "batch_gemm") {
                continue;
            }
            let shape = geometry(&g, i, node)?;
            *plan.shapes.entry(shape.clone()).or_default() += 1;
            let attn_rows = if crate::core::lanes::slot_bound(node.name).is_some() {
                1
            } else {
                rows
            };
            if let Some(op) = Attention::from_graph_rows(node, &shape, attn_rows)? {
                plan.attention.insert(node.name.to_owned(), op);
                continue;
            }
            let [a, b_t, c] = [&node.inputs[0], &node.inputs[1], &node.outputs[0]];
            if (shape.m, shape.batch, shape.transpose_b, shape.output) == (rows, 1, true, "bf16")
                && b_t.persistent
                && (is_q4_weight_or_table(b_t.name) || b_t.name.ends_with("_ahc_W_dn_inj"))
                && (!a.persistent || a.name == "L1_ple_emb")
                && (!c.persistent || c.name == "logits")
            {
                plan.dense.push(Dense {
                    node: node.name.to_owned(),
                    operands: [a, b_t, c].map(|t| t.name.to_owned()),
                    shape,
                    sequence: sequence(node),
                });
            } else {
                plan.routed += 1;
            }
        }
        Ok(plan)
    }

    /// Whether the whole-step slab alone fits the on-chip memory.
    pub fn fits_sram(&self) -> bool {
        self.scratch_bytes <= SRAM_BYTES
    }

    // TODO(rusty-bends-overhaul): The model and the slab are aligned, disjoint and large enough for every region.
    pub fn bind(&self, model: Span, scratch: Span) -> Result<RowsBindings<'_>> {
        if !model.address().is_multiple_of(CACHE_LINE)
            || !scratch.address().is_multiple_of(CACHE_LINE)
            || model.overlaps(scratch)
        {
            return Err("invalid replay storage".into());
        }
        Ok(RowsBindings {
            plan: self,
            model: model
                .subspan(0, self.layout.bytes)
                .map_err(|e| e.to_string())?,
            scratch: scratch
                .subspan(0, self.scratch_bytes)
                .map_err(|e| e.to_string())?,
        })
    }
}

pub struct RowsBindings<'a> {
    plan: &'a RowsPlan,
    model: Span,
    scratch: Span,
}

impl RowsBindings<'_> {
    pub(in crate::engine::qwen4::direct) fn disjoint(&self, s: Span) -> bool {
        !s.overlaps(self.model) && !s.overlaps(self.scratch)
    }
    // TODO(rusty-bends-overhaul): A tensor shorter than its region is a whole-row prefix of that region.
    fn region(&self, r: &Region, bytes: u64) -> Result<Span> {
        if bytes == 0 || bytes > r.bytes || !r.bytes.is_multiple_of(bytes) {
            return Err("tensor does not divide its model region".into());
        }
        self.model
            .subspan(r.offset, bytes)
            .map_err(|e| e.to_string())
    }

    fn pair(&self, pair: &str, side: usize, parity: bool, bytes: u64) -> Result<Span> {
        let slots = self
            .plan
            .layout
            .pairs
            .get(pair)
            .ok_or_else(|| format!("unknown pair {pair}"))?;
        self.region(&slots[usize::from(q4_pair_slot(side == 1, parity))], bytes)
    }

    fn fixed(&self, name: &str, bytes: u64) -> Result<Span> {
        let r = self
            .plan
            .layout
            .fixed
            .get(name)
            .ok_or_else(|| format!("unknown direct tensor {name}"))?;
        self.region(r, bytes)
    }

    /// A tensor of this replay step. The parity is the step count since the
    /// state was written, not the token position.
    // TODO(rusty-bends-overhaul): Flipping parity exchanges both sides of every state and replay pair and nothing else.
    pub fn tensor(&self, name: &str, parity: bool) -> Result<Span> {
        let p = self.plan;
        if let Some(r) = p.activations.get(name) {
            return self
                .scratch
                .subspan(r.offset, r.bytes)
                .map_err(|e| e.to_string());
        }
        let bytes = *p
            .sizes
            .get(name)
            .ok_or_else(|| format!("unknown direct tensor {name}"))?;
        match classify_slot_step(name) {
            (BufKind::Pair { pair, side }, _) => self.pair(&pair, side, parity, bytes),
            (_, planned) => self.fixed(&planned, bytes),
        }
    }

    /// A persistent tensor of the plain one-row step in the same model layout.
    pub fn plain(&self, name: &str, parity: bool) -> Result<Span> {
        let bytes = *self
            .plan
            .plain
            .get(name)
            .ok_or_else(|| format!("unknown plain tensor {name}"))?;
        match classify(name) {
            BufKind::Pair { pair, side } => self.pair(&pair, side, parity, bytes),
            _ => self.fixed(name, bytes),
        }
    }
}

impl RowsBindings<'_> {
    /// The indexer product of all rows, or one gathered plane per row and KV head.
    pub fn attention(&self, name: &str) -> Result<Vec<Fp32Gemm>> {
        let op = self
            .plan
            .attention
            .get(name)
            .ok_or("unknown attention product")?;
        let [a, b, c] = &op.operands;
        let spans = [
            self.tensor(a, false)?,
            self.tensor(b, false)?,
            self.tensor(c, false)?,
        ];
        let products = op.bind(spans)?;
        match products.as_slice() {
            [whole] if whole.tile_count() > LIST_TILES => panels(op, spans, whole),
            _ => Ok(products),
        }
    }
}

// TODO(rusty-bends-overhaul): Row panels partition A and C by whole row
// blocks and share B. Every output row keeps its single full-K reduction,
// the panels use exactly the tiles of the whole product, and no panel
// exceeds one descriptor list.
fn panels(op: &Attention, [a, b, c]: [Span; 3], whole: &Fp32Gemm) -> Result<Vec<Fp32Gemm>> {
    let s = &op.shape;
    let (m, k, n) = (s.m, s.k, s.n);
    let blocks = u64::from(whole.row_tile_count());
    let columns = u64::from(whole.tile_count()) / blocks.max(1);
    let fit = u64::from(LIST_TILES) / columns.max(1);
    if s.batch != 1
        || !s.transpose_b
        || blocks == 0
        || !m.is_multiple_of(blocks)
        || u64::from(whole.tile_count()) != blocks * columns
        || fit == 0
    {
        return Err("indexer product does not split into whole row blocks".into());
    }
    let rows = m / blocks * fit;
    let mut out = Vec::new();
    let mut tiles = 0;
    for first in (0..m).step_by(rows as usize) {
        let rows = rows.min(m - first);
        let a = a
            .subspan(first * k * 2, rows * k * 2)
            .map_err(|e| e.to_string())?;
        let c = c
            .subspan(first * n * 4, rows * n * 4)
            .map_err(|e| e.to_string())?;
        let g = Fp32Gemm::new(
            rows as u32,
            k as u32,
            n as u32,
            BLayout::Nk,
            Bf16Matrix::new(a.address(), a.bytes(), k as u32),
            Bf16Matrix::new(b.address(), b.bytes(), k as u32),
            Fp32Matrix::new(c.address(), c.bytes(), n as u32),
        )
        .map_err(|e| e.to_string())?;
        if g.tile_count() > LIST_TILES {
            return Err("indexer panel exceeds one descriptor list".into());
        }
        tiles += g.tile_count();
        out.push(g);
    }
    if tiles != whole.tile_count() {
        return Err("indexer panels change the tile count".into());
    }
    Ok(out)
}

impl Tile {
    /// The product of `rows` packed rows with one weight tile of the plain
    /// plan, in the bank that plan packed. A paired bank holds two 512-wide
    /// matrices side by side. Each keeps its own output rows here, so it is
    /// read through the bank's row stride.
    // TODO(rusty-bends-overhaul): Rows change only the A and C extents. B, K and the N tile are those of the one-row product.
    pub fn rows(
        &self,
        weight: &str,
        rows: u64,
        input: Span,
        output: Span,
        bank: Span,
    ) -> Result<Gemm> {
        let row = 2 * u64::from(self.k);
        if self.routed_slot.is_some()
            || !WIDTHS.contains(&rows)
            || bank.bytes() != self.bank_bytes
            || input.bytes() != rows * row
            || !output.bytes().is_multiple_of(2 * rows)
        {
            return Err("invalid packed-row product".into());
        }
        let (b, n, stride, column) = match &self.second {
            None if weight == self.weight => {
                let b = bank
                    .subspan(self.column * row, row * u64::from(self.n))
                    .map_err(|e| e.to_string())?;
                (b, self.n, self.n, self.column)
            }
            Some((_, right)) if self.column == 0 && self.n.is_multiple_of(2) => {
                let half = self.n / 2;
                let skip = match weight {
                    w if w == self.weight => 0,
                    w if w == right => 2 * u64::from(half),
                    _ => return Err("weight is not in this bank".into()),
                };
                let b = bank
                    .subspan(skip, bank.bytes() - skip)
                    .map_err(|e| e.to_string())?;
                (b, half, self.n, 0)
            }
            _ => return Err("weight is not in this bank".into()),
        };
        let width = output.bytes() / (2 * rows);
        if column + u64::from(n) > width {
            return Err("tile outside the output rows".into());
        }
        let c = output
            .subspan(2 * column, output.bytes() - 2 * column)
            .map_err(|e| e.to_string())?;
        Gemm::bf16(
            rows as u32,
            self.k,
            n,
            Bf16Matrix::new(input.address(), input.bytes(), self.k),
            Bf16Matrix::new(b.address(), b.bytes(), stride),
            Bf16Matrix::new(c.address(), c.bytes(), width as u32),
        )
        .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests;

impl Layout {
    pub(in super::super) fn weights_iter(&self) -> impl Iterator<Item = (&str, u64)> + '_ {
        self.fixed
            .iter()
            .filter(|(_, r)| r.offset < self.weights)
            .map(|(n, r)| (n.as_str(), r.bytes))
    }
}
impl RowsBindings<'_> {
    // TODO(rusty-bends-overhaul): only a whole, aligned bank in the weight prefix is visible to the packing code.
    pub(in super::super) fn bank(&self, name: &str) -> Result<Span> {
        let r = self
            .plan
            .layout
            .fixed
            .get(name)
            .ok_or_else(|| format!("unbound bank {name}"))?;
        if r.bytes == 0
            || r.offset
                .checked_add(r.bytes)
                .is_none_or(|v| v > self.plan.layout.weights)
        {
            return Err(format!("invalid weight region {name}"));
        }
        self.region(r, r.bytes)
    }
}


//! Single-lane BF16 Qwen4 replay. Keep the width programs independent
//! in the command arena and share only the model and activation bindings.
use super::{
    abi,
    device::Lease,
    experts, hc,
    planner::{RowsBindings, RowsPlan},
    point, replay,
    resident::Result,
    rows,
    weights::packed,
    Program,
};
use crate::engine::qwen4::split_layer;
use crate::synapse::graph::{NodeIoView, TensorView};
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    kernel::Kernel,
    packets::dag::{CompactTrain, Node, Operation},
    runtime::dag::{DagBinder, DagSession, PreparedDag, ResidentBuffer, StagedKernel},
    tpc::{Authenticated, Cache, Tensor},
};
use g2cf_mme_desc::{Bf16Matrix, Gemm, PairedReduction};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

const LAYERS: usize = 40;
pub(super) const ROUTES: u64 = 128 << 10;
const TEXT:&str="a0aca04e085280b1fbba07d82d218c608961645225ae08a70ed8216615e9ccda80856493b0b70ddcb0fdf766a945069c";

const TEXT8:&str="f9b28c31f41a5d339889c05352f9e6e6c4039baee34aeeefb330a4c77647d67f5d4698f16700f1f4d8e2027c0a3b3eae";
// TODO(rusty-bends-overhaul): one ID line per row, followed by 40 disjoint expert regions.
const fn route_batches(t: u64) -> u64 {
    // TODO(rusty-bends-overhaul): 512 assignments across D <= 256 experts
    // need at most D + (512-D)/8 slots. Five lists cover the 288-slot peak.
    if t == 64 {
        5
    } else {
        t.div_ceil(8)
    }
}

pub(super) const fn line_bytes(t: u64) -> u64 {
    if t >= 8 {
        t * CACHE_LINE + 512 * LAYERS as u64 * route_batches(t)
    } else {
        t * CACHE_LINE
    }
}
fn publisher(t: u32) -> Program {
    let mut p = point::contract("gaudium_moe_wave_plan").unwrap();
    p.file = if t == 8 { rows::PLAN8 } else { rows::PLAN };
    p.spec.validate = rows::validate_plan;
    p.spec.text_sha384 = if t == 8 {
        abi::pin(TEXT8)
    } else {
        abi::pin(TEXT)
    };
    p
}
fn route(t: u64) -> Option<Program> {
    use g2cf_exec::tpc::{
        Element::{Bf16, F32, I32},
        Operand::{Input, Output},
    };
    let p = point::contract("gaudium_moe_route")?;
    macro_rules! row {
        ($n:literal) => {{
            const ABI: abi::Signature = abi::Signature::new(
                &[
                    Input(Bf16),
                    Input(Bf16),
                    Output(I32),
                    Output(F32),
                    Output(Bf16),
                    Output(F32),
                    Output(Bf16),
                ],
                &[
                    &[256, $n],
                    &[1, $n],
                    &[8, $n],
                    &[8, $n],
                    &[256, $n],
                    &[192, 2, $n],
                    &[8, $n],
                ],
                &[8, 1],
                abi::grid([$n, 1], ($n as u32).div_ceil(16)),
            );
            ABI.program(p.file, p.spec.text_sha384, |a, s, g| ABI.check(a, s, g))
        }};
    }
    match t {
        1 => Some(p),
        2 => Some(row!(2)),
        4 => Some(row!(4)),
        8 => Some(row!(8)),
        32 => Some(row!(32)),
        64 => Some(row!(64)),
        _ => None,
    }
}
fn contract(guid: &str, t: u64) -> Option<Program> {
    if let Some(p) = replay::contract(guid, t) {
        return Some(p);
    }
    if guid == "gaudium_moe_route" {
        return route(t);
    }
    if t == 1 {
        return point::contract(guid).or_else(|| hc::contract(guid));
    }
    let r = point::rows::Rows::new(t).ok()?;
    point::rows::contract(guid, r).or_else(|| hc::rows::contract(guid, r))
}

enum Work {
    Matrix(Operation),
    Kernel(Program, Vec<Tensor>, Vec<u32>),
    Routed(CompactTrain, u32),
}
impl Work {
    fn kernel(p: Program, args: Vec<Tensor>, offset: Option<u32>) -> Result<Self> {
        let scalars = match (p.file, offset) {
            (rows::PLAN | rows::PLAN8 | group::COPY, Some(v)) => vec![v],
            (rows::PLAN | rows::PLAN8 | group::COPY, None) | (_, Some(_)) => {
                return Err("invalid route publication".into())
            }
            _ => p.scalars.to_vec(),
        };
        (p.spec.validate)(&args, &scalars, &p.space).map_err(|e| {
            format!(
                "{}: {e}, tensors={:?}",
                p.file,
                args.iter()
                    .map(|a| (&a.size, a.buffer.bytes()))
                    .collect::<Vec<_>>()
            )
        })?;
        Ok(Self::Kernel(p, args, scalars))
    }
    fn stock(&self) -> u32 {
        match self {
            Self::Matrix(Operation::Gemm(m)) => m.tile_count(),
            Self::Matrix(Operation::Fp32(m)) => m.tile_count(),
            Self::Matrix(Operation::Reduction(_)) => 2,
            Self::Matrix(_) => unreachable!(),
            _ => 0,
        }
    }
    fn wds(&self) -> u32 {
        if let Self::Routed(_, n) = self {
            *n
        } else {
            self.stock()
        }
    }
    fn bind(&self, binder: &DagBinder<'_>, set: &Active<'_>) -> Result<Operation> {
        match self {
            Self::Matrix(op) => Ok(op.clone()),
            Self::Kernel(p, args, scalars) => {
                let (handle, k) = set.get(p.file).ok_or("unstaged kernel")?;
                Ok(Operation::Tpc(
                    binder
                        .tpc_launch(*handle, k, args, scalars, p.space, Cache::Prefetch)
                        .map_err(|e| format!("{} activation: {e}", p.file))?,
                ))
            }
            Self::Routed(train, _) => Ok(Operation::CompactMme(train.clone())),
        }
    }
}

struct Image(Program, Vec<u8>);
pub(super) struct Library(BTreeMap<&'static str, Image>);
type Auth<'a> = BTreeMap<&'static str, Authenticated<'a>>;
type Active<'a> = BTreeMap<&'static str, (StagedKernel, &'a Authenticated<'a>)>;
impl Library {
    fn load(ops: &[Work], dir: &Path) -> Result<Self> {
        let mut out = BTreeMap::new();
        for w in ops {
            if let Work::Kernel(p, _, _) = w {
                let image = match out.entry(p.file) {
                    std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::btree_map::Entry::Vacant(e) => {
                        e.insert(Image(*p, experts::object(dir, p.file)?))
                    }
                };
                if image.0.spec.text_sha384 != p.spec.text_sha384
                    || image.0.spec.operands != p.spec.operands
                    || image.0.space != p.space
                    || image.0.scalars != p.scalars
                {
                    return Err(format!("inconsistent kernel contract {}", p.file).into());
                }
            }
        }
        Ok(Self(out))
    }
    fn authenticate(&self, width: rows::Rows) -> Result<Auth<'_>> {
        let mut out = BTreeMap::new();
        for (&name, Image(p, bytes)) in &self.0 {
            let k = if name == group::COPY {
                p.spec
                    .authenticate_u32_slice(Kernel::elf(bytes, ".text")?, group::SLICE)
                    .map_err(|e| format!("full row publisher: {e}"))?
            } else if matches!(name, rows::PLAN | rows::PLAN8) {
                if (name == rows::PLAN8) != (width.get() == 8) {
                    return Err("wrong publisher width".into());
                }
                p.spec
                    .authenticate_u32_slice(Kernel::elf(bytes, ".text")?, width.slice())
                    .map_err(|e| format!("row publisher: {e}"))?
            } else {
                experts::checked(bytes, name, p.spec)?
            };
            if k.needs_h6() != k.small_vlm() {
                return Err(format!("unexpected H6 use {name}").into());
            }
            out.insert(name, k);
        }
        Ok(out)
    }
}

pub(super) struct Bound<'a> {
    p: &'a RowsPlan,
    b: RowsBindings<'a>,
    odd: bool,
    id_lines: Span,
}

impl Bound<'_> {
    fn t(&self, name: &str) -> Result<Span> {
        Ok(self.b.tensor(name, self.odd)?)
    }
    fn tensor(&self, t: &TensorView<'_>, flat: bool) -> Result<Tensor> {
        let s = self.t(t.name)?;
        if s.bytes() != t.bytes || !s.address().is_multiple_of(CACHE_LINE) {
            return Err(format!("invalid {} activation", t.name).into());
        }
        let dims = if flat {
            vec![u32::try_from(t.bytes / 2)?, 1]
        } else {
            t.dims
                .iter()
                .map(|&v| u32::try_from(v))
                .collect::<std::result::Result<Vec<_>, _>>()?
        };
        Ok(Tensor::dense(s, &dims)?)
    }
    fn kernel(&self, n: &NodeIoView<'_>) -> Result<Work> {
        let replay = !self.p.batched
            && crate::core::lanes::slot_bound(n.name).is_none()
            && replay::contract(n.guid, self.p.rows).is_some();
        let p = if crate::core::lanes::slot_bound(n.name).is_some() {
            super::sequence::contract_ctx(n.guid, self.p.max_ctx)
        } else if replay {
            replay::contract_ctx(n.guid, self.p.rows, self.p.max_ctx)
        } else {
            contract(n.guid, self.p.rows)
        }
        .ok_or_else(|| format!("no binding for {} ({})", n.name, n.guid))?;
        let args = n
            .inputs
            .iter()
            .chain(&n.outputs)
            .map(|t| self.tensor(t, n.guid == "silu_fwd_bf16"))
            .collect::<Result<Vec<_>>>()?;
        // TODO(rusty-bends-overhaul): a replay kernel binds the caches,
        // tables and masks of the plan's own context and of no other.
        if replay && !replay::spans(n.guid, &args, self.p.max_ctx) {
            return Err(format!("{} does not span the planned context", n.name).into());
        }
        Work::kernel(p, args, None)
    }
    fn embedding(&self, n: &NodeIoView<'_>, out: &mut Vec<Work>) -> Result<()> {
        let table = self.b.bank("embed_table")?;
        let residual = self.t("R0")?;
        if n.inputs.len() != 2 || n.inputs[0].name != "embed_table" || n.inputs[1].name != "ids" {
            return Err("unexpected token lookup".into());
        }
        if self.p.rows == 1 {
            out.push(Work::kernel(
                point::contract(n.guid).ok_or("embedding")?,
                vec![
                    Tensor::dense(table, &[2048, 248320])?,
                    Tensor::dense(self.t("ids")?, &[1])?,
                    Tensor::dense(residual, &[8192, 1])?,
                ],
                None,
            )?);
        } else {
            let count = point::rows::Rows::new(self.p.rows)?;
            let (p, views) = point::rows::embed(
                count,
                table,
                self.id_lines.subspan(0, self.p.rows * CACHE_LINE)?,
                residual,
            )?;
            for args in views {
                out.push(Work::kernel(p, args.into(), None)?);
            }
        }
        Ok(())
    }
    // TODO(rusty-bends-overhaul): a single GEMM owns every N tile of one
    // projection. The K reduction explicitly consumes two consecutive WDs.
    fn project(&self, a: &str, b: &str, c: &str, k: u64, n: u64) -> Result<Work> {
        let (a, b, c) = (self.t(a)?, self.b.bank(b)?, self.t(c)?);
        Self::projection(a, b, c, self.p.rows, k, n)
    }
    fn projection(a: Span, b: Span, c: Span, t: u64, k: u64, n: u64) -> Result<Work> {
        if (a.bytes(), b.bytes(), c.bytes()) != (2 * t * k, 2 * k * n, 2 * t * n) {
            return Err("incorrect dense operand extent".into());
        }
        let matrix = |s: Span, pitch: u64| -> Result<Bf16Matrix> {
            Ok(Bf16Matrix::new(s.address(), s.bytes(), pitch.try_into()?))
        };
        let g = Gemm::bf16(
            t.try_into()?,
            k.try_into()?,
            n.try_into()?,
            matrix(a, k)?,
            matrix(b, n)?,
            matrix(c, n)?,
        )
        .map_err(|e| format!("M{t} K{k} N{n}: {e:?}"))?;
        let op = if (k, n) == (4096, 2048) {
            Operation::Reduction(PairedReduction::bf16(g).ok_or("invalid reduction layout")?)
        } else {
            Operation::Gemm(g)
        };
        Ok(Work::Matrix(op))
    }
    fn experts(&self, l: usize, storage: Span, offset: u64) -> Result<Vec<Work>> {
        let key = |s: &str| format!("L{l}_{s}");
        let t = |s: &str| self.t(&key(s));
        if self.p.rows > 8 {
            return self.grouped(l, storage, offset);
        }
        let layer = rows::Layer {
            rid: t("rid")?,
            rw: t("rw")?,
            x: t("h2")?,
            add: t("mo")?,
            out: t("mlp_sr")?,
            pos: t("mw_pos")?,
            count: t("mw_scnt")?,
            xg: t("mw_xg2")?,
            gu: t("mw_GU")?,
            act: t("mw_ACT")?,
            yb: t("mw_yb2")?,
            w12: self.b.bank(&key("EW12"))?,
            w3: self.b.bank(&key("EW3"))?,
        };
        let width = rows::Rows::new(self.p.rows.min(8).try_into()?)?;
        if l >= LAYERS {
            return Err("bad expert layer".into());
        }
        // Only the 8-row pass uses two publishers for a single train pair.
        let mirror = if width.get() == 8 {
            Some(
                self.id_lines
                    .subspan(self.p.rows * CACHE_LINE + l as u64 * 512, 512)?,
            )
        } else {
            None
        };
        let t = u64::from(width.get());
        let positions = u64::from(width.positions());
        let layer = rows::Layer {
            rid: layer.rid.subspan(0, t * 32)?,
            rw: layer.rw.subspan(0, t * 32)?,
            x: layer.x.subspan(0, t * 4096)?,
            add: layer.add.subspan(0, t * 4096)?,
            out: layer.out.subspan(0, t * 4096)?,
            pos: layer.pos.subspan(0, t * 32)?,
            count: layer.count.subspan(0, t * 32)?,
            xg: layer.xg.subspan(0, positions * 4096)?,
            gu: layer.gu.subspan(0, positions * 2048)?,
            act: layer.act.subspan(0, positions * 1024)?,
            yb: layer.yb.subspan(0, positions * 4096)?,
            ..layer
        };
        let steps = rows::lower_with_mirror(width, &layer, storage, offset, mirror)
            .map_err(|e| format!("layer {l} routing: {e}"))?;
        steps
            .into_iter()
            .map(|step| match step {
                rows::Step::Publish(a, v) => Work::kernel(publisher(width.get()), a, Some(v)),
                rows::Step::Tpc(p, a) => Work::kernel(p, a, None),
                rows::Step::Compact(train) => Ok(Work::Routed(train, width.slots())),
            })
            .collect()
    }
}

struct Sequence {
    labels: Vec<String>,
    ops: Vec<Work>,
    stock: u32,
    published: Vec<u32>,
}
impl Bound<'_> {
    // TODO(rusty-bends-overhaul): one word per physical MME descriptor.
    // A route publisher replaces precisely one contiguous expert subgraph.
    fn lower(&self, storage: Span) -> Result<Sequence> {
        let t = self.p.rows;
        let width = rows::Rows::new(t.min(8).try_into()?)?;
        if storage.bytes() != ROUTES
            || self.id_lines.bytes() != line_bytes(t)
            || !storage.address().is_multiple_of(CACHE_LINE)
        {
            return Err("unaligned row plan".into());
        }
        let mut ops = vec![];
        let mut labels = vec![];
        let mut cursor = 0u32;
        let mut published = vec![];
        let batches = route_batches(t) as u32;
        let mut dense: BTreeMap<_, _> = self.p.dense.iter().map(|d| (d.node.as_str(), d)).collect();
        let mut attn: BTreeSet<_> = self.p.attention.keys().map(String::as_str).collect();
        let mut active = None;
        let mut w12 = 0;
        let mut w3 = 0;
        let mut expected_split = None;
        let mut ready = BTreeSet::new();
        let nodes = self.p.graph.node_io_views();
        for n in &nodes {
            if let Some(x) = expected_split.take() {
                if n.name != x
                    || n.guid != "split"
                    || n.outputs.len() != 2
                    || n.outputs[0].dims != [256, t]
                    || n.outputs[1].dims != [4, t]
                {
                    return Err(format!("no projection split at {}", n.name).into());
                }
                continue;
            }
            if let Some((layer, op)) = split_layer(n.name) {
                if let Some(suffix) = op.strip_prefix("mw_") {
                    let l = usize::try_from(layer)?;
                    if suffix == "plan" {
                        if l != published.len()
                            || active.is_some()
                            || n.guid != "gaudium_moe_wave_plan"
                        {
                            return Err("bad layer order".into());
                        }
                        let set = self.experts(l, storage, 4 * u64::from(cursor))?;
                        if set.iter().map(Work::wds).sum::<u32>() != batches * width.words() {
                            return Err("incomplete route".into());
                        }
                        published.push(cursor);
                        if t > 8 {
                            for s in ["group", "gather"] {
                                labels.push(format!("L{l}_mw_{s}"));
                            }
                            for batch in 0..batches {
                                for s in ["pa", "pb", "W12", "swiglu", "W3"] {
                                    labels.push(format!("L{l}_mw_{batch}_{s}"));
                                }
                            }
                            labels.push(format!("L{l}_mw_combine"));
                        } else {
                            for batch in 0..batches {
                                labels.push(format!("L{l}_mw_{batch}_plan"));
                                if t >= 8 {
                                    labels.push(format!("L{l}_mw_{batch}_duplicate"));
                                }
                                for s in ["gather", "W12", "swiglu", "W3", "combine"] {
                                    labels.push(format!("L{l}_mw_{batch}_{s}"));
                                }
                            }
                        }
                        ops.extend(set);
                        cursor = cursor
                            .checked_add(batches * width.words())
                            .ok_or("compact offset")?;
                        active = Some(l);
                        w12 = 0;
                        w3 = 0;
                    }
                    if active != Some(l) {
                        return Err(format!("unexpected expert operation {}", n.name).into());
                    }
                    if suffix == "comb" {
                        if w12 != batches * width.slots()
                            || w3 != w12
                            || n.guid != "gaudium_moe_mcomb"
                        {
                            return Err(format!(
                                "missing expert slots w12={w12} w3={w3} width={t}"
                            )
                            .into());
                        }
                        active = None;
                    } else if n.guid == "gemm" {
                        let field = |name: &str, index: u32| {
                            if batches == 1 {
                                format!("{name}_{index}")
                            } else {
                                format!(
                                    "w{}_{name}_{}",
                                    index / width.slots(),
                                    index % width.slots()
                                )
                            }
                        };
                        if suffix == field("w12", w12) {
                            w12 += 1;
                        } else if suffix == field("w3", w3) {
                            w3 += 1;
                        } else {
                            return Err(format!("bad slot {suffix}").into());
                        }
                    } else if !matches!(
                        n.guid,
                        "gaudium_moe_wave_plan"
                            | "gaudium_moe_mgather"
                            | "gaudium_moe_wave_swiglu"
                            | "concat"
                            | "reshape"
                            | "split"
                    ) {
                        return Err(format!("unexpected expert guid {}", n.guid).into());
                    }
                    continue;
                }
            }
            if active.is_some() {
                return Err(format!("interleaved operation {}", n.name).into());
            }
            let start = ops.len();
            if n.name == "embed" {
                self.embedding(n, &mut ops)?;
            } else if n.name == "hc_expand" {
                if n.guid != "concat"
                    || n.inputs.len() != 4
                    || n.inputs.iter().any(|i| i.name != "x0")
                    || n.outputs.len() != 1
                    || n.outputs[0].name != "R0"
                {
                    return Err("unexpected embedding expansion".into());
                }
            } else if let Some(d) = dense.remove(n.name) {
                let [a, b, c] = &d.operands;
                if let Some(prefix) = b.strip_suffix("_W_dn_inj") {
                    if d.shape.n != 260
                        || d.shape.k != 8192
                        || !prefix.ends_with("_ahc")
                        || c != &format!("{prefix}_joint_y")
                    {
                        return Err("unknown injection form".into());
                    }
                    for (key, n) in [("dn", 256), ("inj", 4)] {
                        ops.push(self.project(
                            a,
                            &format!("{prefix}_W_{key}"),
                            &format!("{prefix}_{key}"),
                            8192,
                            n,
                        )?);
                    }
                    expected_split = Some(format!("{prefix}_joint_split"));
                } else if t >= 32 && (d.shape.k, d.shape.n) == (4096, 2048) {
                    // TODO(rusty-bends-overhaul): split rows only, retaining the same
                    // reduction for each row and disjoint full-width stores.
                    for j in 0..t / 16 {
                        let a = self.t(a)?.subspan(j * 16 * 4096 * 2, 16 * 4096 * 2)?;
                        let c = self.t(c)?.subspan(j * 16 * 2048 * 2, 16 * 2048 * 2)?;
                        ops.push(Self::projection(a, self.b.bank(b)?, c, 16, 4096, 2048)?);
                    }
                } else if (t, d.shape.k, d.shape.n) == (64, 2048, 248320) {
                    // TODO(rusty-bends-overhaul): two disjoint sets of 32
                    // rows each keep the readout within a single 64-WD list.
                    for j in 0..2 {
                        let a = self.t(a)?.subspan(j * 32 * 2048 * 2, 32 * 2048 * 2)?;
                        let c = self.t(c)?.subspan(j * 32 * 248320 * 2, 32 * 248320 * 2)?;
                        ops.push(Self::projection(a, self.b.bank(b)?, c, 32, 2048, 248320)?);
                    }
                } else {
                    ops.push(self.project(a, b, c, d.shape.k, d.shape.n)?);
                }
            } else if attn.remove(n.name) {
                for m in self.b.attention(n.name)? {
                    ops.push(Work::Matrix(Operation::Fp32(m)));
                }
            } else if matches!(n.guid, "split" | "concat" | "reshape") {
                // Zero-copy view aliased by planner::connect()
            } else {
                ops.push(self.kernel(n).map_err(|e| format!("{}: {e}", n.name))?);
            }
            if !ready.insert(n.name) {
                return Err("duplicate operation".into());
            }
            for j in 0..ops.len() - start {
                labels.push(if ops.len() == start + 1 {
                    n.name.to_owned()
                } else {
                    format!("{}_{}", n.name, j)
                });
            }
            for op in &ops[start..] {
                cursor = cursor.checked_add(op.wds()).ok_or("stock offset")?;
            }
        }
        let stock = ops.iter().map(Work::stock).sum();
        if published.len() != LAYERS
            || active.is_some()
            || !dense.is_empty()
            || !attn.is_empty()
            || expected_split.is_some()
            || cursor != width.body_words(stock, batches * LAYERS as u32)
            || u64::from(cursor) * 4 > storage.bytes()
        {
            return Err("incomplete row lowering".into());
        }
        if labels.len() != ops.len() {
            return Err("node labels".into());
        }
        Ok(Sequence {
            ops,
            stock,
            published,
            labels,
        })
    }
}

// TODO(rusty-bends-overhaul): matrix groups are independent within a level.
// The pinned SDK verifies all accesses, including overlapping producers.
fn edges(ops: &[Work]) -> Vec<Vec<usize>> {
    let mut edges = Vec::with_capacity(ops.len());
    let mut previous = 0..0;
    for g in ops.chunk_by(|a, b| matches!(a, Work::Matrix(_)) && matches!(b, Work::Matrix(_))) {
        let start = edges.len();
        edges.extend(g.iter().map(|_| previous.clone().collect()));
        previous = start..edges.len();
    }
    edges
}
struct Section<'a> {
    ops: &'a [Work],
    labels: &'a [String],
    layers: u32,
}

impl Sequence {
    // TODO(rusty-bends-overhaul): split only at layer boundaries so every
    // section owns complete expert groups and preserves shared route offsets.
    fn sections(&self, plan: &RowsPlan) -> Result<Vec<Section<'_>>> {
        let n = self.ops.len();
        let mut splits: Vec<(usize, usize)> = Vec::new();
        let split_batch = plan.batched && n > 2048;
        if split_batch || plan.rows == 64 {
            let target_parts = if split_batch { (n / 1500).max(2) } else { 2 };
            let step_l = LAYERS.div_ceil(target_parts).max(1);
            let mut cur_l = step_l;
            while cur_l < LAYERS {
                let pfx = format!("L{cur_l}_");
                let pos = self
                    .labels
                    .iter()
                    .position(|s| s.starts_with(&pfx))
                    .ok_or_else(|| format!("missing layer {cur_l} boundary"))?;
                splits.push((pos, cur_l));
                cur_l += step_l;
            }
        }
        splits.push((n, LAYERS));
        let mut start = 0;
        let mut prev_l = 0;
        let mut groups = Vec::new();
        let mut word = 0;
        let mut layer = 0;
        for (end, end_l) in splits {
            if end <= start || end - start > 4096 {
                return Err("invalid target section size".into());
            }
            let ops = &self.ops[start..end];
            let mut routed = 0;
            let launches = route_batches(plan.rows) * 2;
            for op in ops {
                if matches!(op, Work::Routed(..)) {
                    if routed % launches == 0 {
                        if self.published.get(layer) != Some(&word) {
                            return Err("target section cuts an expert group".into());
                        }
                        layer += 1;
                    }
                    routed += 1;
                }
                word = word.checked_add(op.wds()).ok_or("route overflow")?;
            }
            let layers = end_l - prev_l;
            if routed != layers as u64 * launches {
                return Err(format!("incomplete target section: routed={routed} want {} (layers {prev_l}..{end_l})", layers as u64 * launches).into());
            }
            groups.push(Section {
                ops,
                labels: &self.labels[start..end],
                layers: layers as u32,
            });
            start = end;
            prev_l = end_l;
        }
        Ok(groups)
    }
}

impl Section<'_> {
    fn controls(&self) -> Vec<Vec<usize>> {
        let mut mandatory = edges(self.ops);
        // Keep explicit order through the route publishers and each expert
        // group. Other data edges are inferred by the SDK for each launch.
        for (i, deps) in mandatory.iter_mut().enumerate() {
            if !self.labels[i].contains("_mw_")
                && !deps.iter().any(|&j| self.labels[j].contains("_mw_"))
            {
                deps.clear();
            }
        }
        // TODO(rusty-bends-overhaul): 128 independent planes feed a single
        // reader. Chain waves of 32 to keep the reader's direct predecessors
        // within the DAG limit of 64, without changing any reduction.
        let mut start = 0;
        for g in self.ops.chunk_by(|a, b| {
            matches!(
                (a, b),
                (
                    Work::Matrix(Operation::Fp32(_)),
                    Work::Matrix(Operation::Fp32(_))
                )
            )
        }) {
            if g.len() > 64 {
                for i in start + 32..start + g.len() {
                    mandatory[i].push(i - 32);
                }
            }
            start += g.len();
        }
        // TODO(rusty-bends-overhaul): the row panels of one indexer product
        // run one after another, so one descriptor list of it is in flight.
        for i in 1..self.labels.len() {
            if panel(&self.labels[i]).is_some_and(|p| panel(&self.labels[i - 1]) == Some(p)) {
                mandatory[i].push(i - 1);
            }
        }
        mandatory
    }
}

// The indexer product of a layer when its label names one of its row panels.
fn panel(label: &str) -> Option<&str> {
    let (product, index) = label.rsplit_once('_')?;
    (product.ends_with("_qsa_dot") && index.bytes().all(|b| b.is_ascii_digit())).then_some(product)
}

// TODO(rusty-bends-overhaul): the model, the slab, the ID lines and the
// route words are disjoint, aligned spans of one checked HBM range.
fn storage(p: &RowsPlan) -> Result<[Span; 4]> {
    let mut a = Arena::hbm(0x1001_6000_0000_0000, 160 << 30)?;
    Ok([
        a.persistent(p.layout.bytes(), CACHE_LINE)?,
        a.persistent(p.scratch_bytes, CACHE_LINE)?,
        a.persistent(line_bytes(p.rows), CACHE_LINE)?,
        a.persistent(ROUTES, CACHE_LINE)?,
    ])
}

fn proof(p: &RowsPlan, dir: &Path) -> Result<Library> {
    // The proof needs no device memory: any disjoint spans show the schedule.
    let [model, scratch, id_lines, storage] = storage(p)?;
    let build = |odd| {
        Bound {
            p,
            b: p.bind(model, scratch)?,
            odd,
            id_lines,
        }
        .lower(storage)
    };
    let first = build(false)?;
    let second = build(true)?;
    if first.published != second.published
        || first.stock != second.stock
        || edges(&first.ops) != edges(&second.ops)
    {
        return Err("parity changes the schedule".into());
    }
    packed::catalog(p)?;
    let lib = Library::load(&first.ops, dir)?;
    lib.authenticate(rows::Rows::new(p.rows.min(8).try_into()?)?)?;
    Ok(lib)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn batched_sparse_attention_binds_every_chunk_on_both_parities() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        for ctx in [12288, 33 * 4096, 65 * 4096] {
            let p = RowsPlan::build_batched_ctx(&spec, 2, ctx).unwrap();
            let bytes = p.layout.bytes() + p.scratch_bytes + line_bytes(2) + ROUTES + (1 << 20);
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, bytes).unwrap();
            let model = arena.persistent(p.layout.bytes(), CACHE_LINE).unwrap();
            let scratch = arena.persistent(p.scratch_bytes, CACHE_LINE).unwrap();
            let id_lines = arena.persistent(line_bytes(2), CACHE_LINE).unwrap();
            let storage = arena.persistent(ROUTES, CACHE_LINE).unwrap();
            for odd in [false, true] {
                let bound = Bound { p: &p, b: p.bind(model, scratch).unwrap(), odd, id_lines };
                let sequence = bound.lower(storage).unwrap();
                let mut count = 0;
                for work in &sequence.ops {
                    let Work::Kernel(k, args, scalars) = work else { continue };
                    if k.file == "qsa_score_gaudi2.o" {
                        count += 1;
                        assert_eq!(u64::from(k.space.grid[0]) * 4096, ctx);
                    }
                    if matches!(k.file, "attn_prep_g2q8_gaudi2.o" | "qsa_prep_gaudi2.o"
                        | "qsa_score_gaudi2.o" | "qsa_selectb_gaudi2.o" | "qsa_gather_gaudi2.o") {
                        let check = k.spec.validate;
                        check(args, scalars, &k.space).unwrap();
                        for idx in 0..args.len() {
                            let mut bad = args.clone();
                            bad[idx].size[0] += 1;
                            assert!(check(&bad, scalars, &k.space).is_err(), "{} {idx}", k.file);
                        }
                    }
                }
                assert_eq!(count, 20);
            }
        }
    }

    #[test]
    fn prompt_attention_reduces_all_rows_once() {
        for t in [32, 64] {
            let spec = crate::engine::qwen4::tests::spec_35b();
            let p = RowsPlan::build(&spec, t).unwrap();
            let arena = Arena::hbm(0x1001_6000_0000_0000, 100 << 30)
                .unwrap()
                .backing();
            let model = arena.subspan(0, p.layout.bytes()).unwrap();
            let scratch = arena.subspan(80 << 30, p.scratch_bytes).unwrap();
            let id_lines = arena.subspan(98 << 30, line_bytes(t)).unwrap();
            let storage = arena.subspan(99 << 30, ROUTES).unwrap();
            for odd in [false, true] {
                let bound = Bound {
                    p: &p,
                    b: p.bind(model, scratch).unwrap(),
                    odd,
                    id_lines,
                };
                let sequence = bound.lower(storage).unwrap();
                let sections = sequence.sections(&p).unwrap();
                assert_eq!(sections.len(), if t == 64 { 2 } else { 1 });
                assert_eq!(
                    sections.iter().map(|s| s.ops.len()).sum::<usize>(),
                    sequence.ops.len()
                );
                assert_eq!(
                    sections
                        .iter()
                        .map(|s| s.ops.iter().map(Work::wds).sum::<u32>())
                        .sum::<u32>(),
                    sequence.ops.iter().map(Work::wds).sum::<u32>()
                );
                for s in sections {
                    let deps = s.controls();
                    assert!(s.ops.len() <= 4096);
                    assert!(deps.iter().all(|v| v.len() <= 64));
                    for (i, g) in s.ops.iter().enumerate() {
                        if !matches!(g, Work::Matrix(Operation::Fp32(_))) {
                            continue;
                        }
                        if i >= 32
                            && s.ops[i - 32..i]
                                .iter()
                                .all(|x| matches!(x, Work::Matrix(Operation::Fp32(_))))
                            && t == 64
                        {
                            assert!(deps[i].contains(&(i - 32)));
                        }
                    }
                }
                let mut products = 0;
                for d in p.dense.iter().filter(|d| d.node.ends_with("_attn_gemm")) {
                    let [a, b, c] = &d.operands;
                    let a = bound.t(a).unwrap();
                    let b = bound.b.bank(b).unwrap();
                    let c = bound.t(c).unwrap();
                    let parts = t / 16;
                    for j in 0..parts {
                        let name = format!("{}_{j}", d.node);
                        let i = sequence
                            .labels
                            .iter()
                            .position(|label| *label == name)
                            .unwrap();
                        let Work::Matrix(Operation::Reduction(g)) = &sequence.ops[i] else {
                            panic!("unpaired {name}")
                        };
                        assert_eq!(g.dimensions(), [16, 4096, 2048]);
                        let half =
                            |s: Span| (s.address() + j * s.bytes() / parts, s.bytes() / parts);
                        assert_eq!(
                            g.matrix_spans(),
                            [half(a), (b.address(), b.bytes()), half(c)]
                        );
                        products += 1;
                    }
                }
                assert_eq!(products, t as usize / 16 * LAYERS);
                if t == 64 {
                    let d = p.dense.iter().find(|d| d.shape.n == 248320).unwrap();
                    let [a, b, c] = &d.operands;
                    let b = bound.b.bank(b).unwrap();
                    for part in 0..2 {
                        let name = format!("{}_{part}", d.node);
                        let i = sequence.labels.iter().position(|x| *x == name).unwrap();
                        let Work::Matrix(Operation::Gemm(g)) = sequence.ops[i] else {
                            panic!("missing output projection")
                        };
                        let half = |s: Span| (s.address() + part * s.bytes() / 2, s.bytes() / 2);
                        assert_eq!(g.dimensions(), [32, 2048, 248320]);
                        assert_eq!(g.tile_count(), 61);
                        assert_eq!(
                            g.matrix_spans(),
                            [
                                half(bound.t(a).unwrap()),
                                (b.address(), b.bytes()),
                                half(bound.t(c).unwrap())
                            ]
                        );
                    }
                }
            }
        }
    }
    // Every width of a long context lowers at both parities with the model
    // regions and weight banks of the one-row plan of that context.
    #[test]
    fn long_contexts_score_every_chunk_in_single_descriptor_lists() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        assert_eq!(panel("L3_qsa_dot_1"), Some("L3_qsa_dot"));
        assert_eq!(panel("L3_qsa_dot"), None);
        assert_eq!(panel("L3_qk_1"), None);
        for (chunks, widths) in [
            (2u32, &[64u64][..]),
            // A short last score box, and two sections at 64 rows.
            (33, &[1, 2, 4, 8, 32, 64][..]),
            (256, &[1, 8, 32, 64][..]),
        ] {
            let ctx = u64::from(chunks) * 4096;
            let one = RowsPlan::build_ctx(&spec, 1, ctx).unwrap();
            let banks = packed::catalog(&one).unwrap();
            for &t in widths {
                let p = RowsPlan::build_ctx(&spec, t, ctx).unwrap();
                assert_eq!(p.layout, one.layout);
                assert_eq!(packed::catalog(&p).unwrap(), banks);
                let [model, scratch, id_lines, storage] = storage(&p).unwrap();
                let lists = (4 * t as u32).div_ceil(64) * (1024 * chunks).div_ceil(4096);
                let mut schedule = None;
                for odd in [false, true] {
                    let bound = Bound {
                        p: &p,
                        b: p.bind(model, scratch).unwrap(),
                        odd,
                        id_lines,
                    };
                    // Both rotary tables are uploaded whole from the plan's context.
                    for name in ["rope_c", "rope_s"] {
                        assert_eq!(bound.b.bank(name).unwrap().bytes(), 128 * ctx * 4);
                    }
                    let sequence = bound.lower(storage).unwrap();
                    let mut kernels = BTreeMap::new();
                    let mut indexer = BTreeMap::new();
                    for (label, op) in sequence.labels.iter().zip(&sequence.ops) {
                        match op {
                            Work::Kernel(k, args, scalars) => {
                                *kernels.entry(k.file).or_insert(0) += 1;
                                let size = |i: usize| args[i].size[..3].to_vec();
                                let r = t as u32;
                                match k.file {
                                    "attn_prep_g2q8_gaudi2.o" => {
                                        // One compact query block against every cache chunk.
                                        assert_eq!(scalars, &[r, 0, 1, 4096]);
                                        assert_eq!(size(8), [256, 8 * r, 2]);
                                        assert_eq!(size(9), [256, 4096, 2 * chunks]);
                                        assert_eq!(size(10), [256, 4096, 2 * chunks]);
                                    }
                                    "qsa_score_gaudi2.o" => {
                                        assert_eq!(k.space, replay::score_space(chunks, r));
                                        assert_eq!(k.space.grid, [chunks, r, 1, 1, 1]);
                                        assert_eq!(size(0), [1024 * chunks, 4 * r, 1]);
                                    }
                                    "qsa_selectb_gaudi2.o" => {
                                        assert_eq!(args.len(), 5);
                                        assert_eq!(size(0), [1024 * chunks, r, 1]);
                                        assert_eq!(size(4), [64, chunks.div_ceil(2), r]);
                                    }
                                    "qsa_gather_gaudi2.o" => {
                                        assert_eq!(size(1), [256, 4096, 2 * chunks]);
                                        assert_eq!(size(3), [64, chunks.div_ceil(2), r]);
                                    }
                                    _ => {}
                                }
                            }
                            Work::Matrix(Operation::Fp32(m)) => {
                                assert!(m.tile_count() <= 64, "{label}");
                                if label.contains("_qsa_dot") {
                                    let layer = split_layer(label).unwrap().0;
                                    *indexer.entry(layer).or_insert(0) += m.tile_count();
                                }
                            }
                            _ => {}
                        }
                    }
                    for file in [
                        "attn_prep_g2q8_gaudi2.o",
                        "qsa_prep_gaudi2.o",
                        "qsa_score_gaudi2.o",
                        "qsa_selectb_gaudi2.o",
                        "qsa_gather_gaudi2.o",
                    ] {
                        assert_eq!(kernels.get(file), Some(&10), "{file}");
                    }
                    // The one-output selection object never runs.
                    assert!(!kernels.contains_key("qsa_select_gaudi2.o"));
                    assert_eq!(indexer.len(), 10);
                    assert!(indexer.values().all(|&tiles| tiles == lists));
                    let sections = sequence.sections(&p).unwrap();
                    assert_eq!(sections.len(), if t == 64 { 2 } else { 1 });
                    let mut chained = 0;
                    for s in &sections {
                        let deps = s.controls();
                        assert!(s.ops.len() <= 4096);
                        assert!(deps.iter().all(|v| v.len() <= 64));
                        for i in 0..s.labels.len() {
                            let Some(product) = panel(&s.labels[i]) else {
                                continue;
                            };
                            // Each later panel waits for the one before it.
                            if s.labels[i].ends_with("_0") {
                                assert!(deps[i].is_empty());
                                let before = i.checked_sub(1).and_then(|j| panel(&s.labels[j]));
                                assert_ne!(before, Some(product));
                            } else {
                                assert_eq!(panel(&s.labels[i - 1]), Some(product));
                                assert_eq!(deps[i], [i - 1]);
                                chained += 1;
                            }
                        }
                    }
                    assert_eq!(chained, 10 * (lists.div_ceil(64) - 1));
                    let shape = (sequence.stock, sequence.published.clone(), edges(&sequence.ops));
                    assert!(u64::from(sequence.stock) * 4 <= ROUTES);
                    if let Some(previous) = schedule.replace(shape.clone()) {
                        assert_eq!(previous, shape);
                    }
                }
                eprintln!(
                    "context {ctx} T{t}: indexer tiles {lists} per layer, stock words {}",
                    schedule.unwrap().0
                );
            }
        }
    }
    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn all_widths_and_both_parities_bind() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let mut results = vec![];
        let r = std::env::var("GAUDIUM_KERNELS").unwrap();
        let one = RowsPlan::build(&spec, 1).unwrap();
        for t in [1, 2, 4, 8, 32, 64] {
            let p = RowsPlan::build(&spec, t).unwrap();
            assert_eq!(p.layout, one.layout);
            let res = proof(&p, Path::new(&r));
            if let Err(e) = res {
                eprintln!("ERROR T{t}: {e}");
                results.push(t);
            }
        }
        // The longest context at the widths its memory admits, and a
        // prompt-wide step over a context with a short last score box.
        let narrow = [1, 2, 4, 8].map(|t| {
            RowsPlan::build_ctx_capped(&spec, t, crate::engine::qwen4::direct::planner::MAX_CTX, 8)
        });
        for p in narrow.into_iter().chain([RowsPlan::build_ctx(&spec, 64, 33 * 4096)]) {
            let p = p.unwrap();
            if let Err(e) = proof(&p, Path::new(&r)) {
                eprintln!("ERROR T{} at {}: {e}", p.rows, p.max_ctx);
                results.push(p.rows);
            }
        }
        assert!(results.is_empty(), "{results:?}");
    }
}

mod drafter;
mod group;
pub mod batch;
pub(super) mod live;
mod window;

//! Lower the actual target/verify graph. A step swaps recurrent banks
//! only after its last synchronous drain.
use super::cast_shape;
use super::{
    abi::{Bound, Program, Slot, Texts},
    catalog::CATALOG,
    layout::Views,
    product::{Dense, Format},
    Result,
};
use crate::synapse::{
    ffi::SynDataType as Ty,
    graph::{GraphBuilder, NodeId, NodeIoView, TensorId, TensorView},
};
use g2cf_exec::{
    arena::Span,
    kernel::Kernel,
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagSession, PreparedDag, StagedKernel},
    tpc::{
        native::quant::{Operation as Quant, Plan},
        Authenticated, Cache, Element, IndexSpace, Operand, Tensor,
    },
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

pub(super) struct Library {
    texts: Texts,
    casts: BTreeMap<u32, (Plan, Vec<u8>)>,
}
pub(super) struct Ready<'a> {
    texts: Bound<'a>,
    casts: BTreeMap<u32, (Authenticated<'a>, StagedKernel)>,
}
impl Library {
    pub(super) fn new() -> Self {
        Self {
            texts: Texts::new(),
            casts: BTreeMap::new(),
        }
    }
    fn cast(&mut self, lanes: u32) -> Result<()> {
        if let std::collections::btree_map::Entry::Vacant(e) = self.casts.entry(lanes) {
            let p = Plan {
                kernel: Quant::Bf16Quant,
                lanes,
                unroll: 1,
            };
            let code = p.emit()?;
            if p.authenticate(Kernel::binary(&code)?)?.needs_h6() {
                return Err("native cast H6".into());
            }
            e.insert((p, code));
        }
        Ok(())
    }
    pub(super) fn stage(&self, s: &mut DagSession) -> Result<Ready<'_>> {
        let texts = self.texts.stage(s)?;
        let mut casts = BTreeMap::new();
        for (&lanes, (p, code)) in &self.casts {
            let k = p.authenticate(Kernel::binary(code)?)?;
            let h = s.stage_kernel(&k)?;
            casts.insert(lanes, (k, h));
        }
        Ok(Ready { texts, casts })
    }
}
enum Call {
    Project(Operation),
    Cast(u32, IndexSpace, [Tensor; 3]),
    Kernel(Slot, Vec<Tensor>),
}
impl Call {
    fn work(&self, b: &DagBinder<'_>, lib: &Ready<'_>) -> Result<Operation> {
        Ok(match self {
            Self::Project(op) => op.clone(),
            Self::Cast(l, g, io) => {
                let (k, h) = lib.casts.get(l).ok_or("unbound cast")?;
                Operation::Tpc(b.tpc_launch(*h, k, io, &[], *g, Cache::Prefetch)?)
            }
            Self::Kernel(i, io) => Operation::Tpc(lib.texts.launch(b, *i, io)?),
        })
    }
    fn tiles(&self) -> u32 {
        match self {
            Self::Project(Operation::Gemm(g)) => g.tile_count(),
            Self::Project(Operation::Fp32(g)) => g.tile_count(),
            _ => 0,
        }
    }
}
struct Arg<'a> {
    elem: Operand,
    dims: Vec<u32>,
    span: Span,
    name: &'a str,
}
fn element(g: &GraphBuilder, v: &TensorView<'_>) -> Result<Element> {
    Ok(match g.tensor_dtype(TensorId(v.id)) {
        Ty::Bf16 => Element::Bf16,
        Ty::Float => Element::F32,
        Ty::Int32 => Element::I32,
        Ty::Fp8_143 => Element::Fp8_143,
        _ => return Err(format!("invalid element {}", v.name).into()),
    })
}
fn match_program(id: &str, params: &[u32], args: &[Arg<'_>]) -> Result<Program> {
    let mut found = CATALOG.iter().filter(|e| {
        e.guid == id
            && e.params == params
            && e.program.sig.ops.len() == args.len()
            && args
                .iter()
                .zip(e.program.sig.ops.iter().zip(e.program.sig.dims))
                .all(|(a, (&op, dims))| a.elem == op && a.dims == *dims)
    });
    if let Some(p) = found.next() {
        if found.next().is_none() {
            return Ok(p.program);
        }
    }
    Err(format!(
        "unqualified {id} {params:?} {:?}",
        args.iter()
            .map(|x| (x.name, x.elem, &x.dims))
            .collect::<Vec<_>>()
    )
    .into())
}
struct Lower<'a> {
    g: &'a GraphBuilder,
    lib: &'a mut Library,
    dir: &'a Path,
    v: Views<'a>,
    calls: Vec<Call>,
}
impl Lower<'_> {
    fn kernel(&mut self, id: &str, params: &[u32], args: &[Arg<'_>]) -> Result<()> {
        let p = match_program(id, params, args)?;
        let slot = self.lib.texts.load(p, self.dir)?;
        let tensors = p.args(&args.iter().map(|a| a.span).collect::<Vec<_>>())?;
        self.calls.push(Call::Kernel(slot, tensors));
        Ok(())
    }
    fn ordinary(&mut self, n: &NodeIoView<'_>, params: &[u32]) -> Result<()> {
        let mut args = vec![];
        let flat = matches!(n.guid, "mult_fwd_bf16" | "silu_fwd_bf16" | "add_fwd_bf16");
        for (i, v) in n.inputs.iter().chain(&n.outputs).enumerate() {
            if n.guid == "rms_norm_fwd_bf16"
                && i == 3
                && n.outputs.len() == 2
                && n.inputs.len() == 2
            {
                if !v.name.ends_with("_ir")
                    || v.dims != [1, n.inputs[0].dims[1]]
                    || element(self.g, v)? != Element::F32
                {
                    return Err("unexpected normalization statistic".into());
                }
                continue;
            }
            let el = element(self.g, v)?;
            let elem = if i < n.inputs.len() {
                Operand::Input(el)
            } else {
                Operand::Output(el)
            };
            let dims = if flat {
                if v.dims != n.inputs[0].dims || el != Element::Bf16 {
                    return Err("invalid flat node".into());
                }
                vec![(v.bytes / 2).try_into()?]
            } else {
                dimensions(v)?
            };
            args.push(Arg {
                elem,
                dims,
                span: self.v.tensor(v)?,
                name: v.name,
            });
        }
        // The target input norm consumes the pre-rounded coefficient.
        // Drafter RMS norms consume their original, unbiased weights.
        if n.guid == "rms_norm_fwd_bf16" && (n.name == "L0_h_norm" || params.last() == Some(&256)) {
            if n.name != "L0_h_norm"
                || params != [1, 1e-6f32.to_bits(), 0, 0, 0, 0, 0, 0, 256]
                || args.len() != 3
                || args[1].name != "L0_w_in"
                || args[0].name != "x0"
                || args[2].name != "L0_h"
            {
                return Err("unqualified offset RMS norm".into());
            }
        }
        self.kernel(n.guid, params, &args)
    }
    fn matrix(&mut self, n: &NodeIoView<'_>, params: &[u32]) -> Result<()> {
        let ([x, w, scales @ ..], [y]) = (n.inputs.as_slice(), n.outputs.as_slice()) else {
            return Err("projection arity".into());
        };
        let (k, m, batches) = shape(x)?;
        let (cols, r, count) = shape(y)?;
        let quant = n.guid == "fp8_gemm_bf16";
        let input = if quant {
            Element::Fp8_143
        } else {
            Element::Bf16
        };
        let out = element(self.g, y)?;
        if element(self.g, x)? != input
            || element(self.g, w)? != input
            || m != r
            || count != batches
        {
            return Err("matrix IO".into());
        }
        let kind = match (
            n.guid,
            params,
            scales,
            out,
            x.dims.len(),
            w.dims.len(),
            y.dims.len(),
        ) {
            ("gemm", [256], [], Element::Bf16, 2, 2, 2) => Format::Bf16,
            ("fp8_gemm_bf16", [256, 0], [_, _], Element::Bf16, 2, 2, 2) => Format::Quant,
            ("batch_gemm", [256], [], Element::F32, 3, 3, 3) => Format::Scores,
            ("batch_gemm", [0], [], Element::F32, 3, 3, 3) => Format::Values,
            ("batch_gemm", [0], [], Element::Bf16, 3, 3, 3) => Format::Partial,
            _ => return Err(format!("projection signature {} {params:?} {out:?}", n.name).into()),
        };
        let wd = if matches!(kind, Format::Values | Format::Partial) {
            (cols, k, batches)
        } else {
            (k, cols, batches)
        };
        if shape(w)? != wd {
            return Err(format!("bad weight span {}", w.name).into());
        }
        let a = self.v.tensor(x)?;
        let b = self.v.tensor(w)?;
        let c = self.v.tensor(y)?;
        let raw = if quant {
            self.v.part(&format!("#raw.{}", y.name), y.bytes)?
        } else {
            c
        };
        let d = Dense {
            kind,
            m,
            k,
            n: cols,
            batches,
        };
        let ops = d.products([a, b, raw]).map_err(|e| format!("{d:?}: {e}"))?;
        self.calls.extend(ops.into_iter().map(Call::Project));
        if quant {
            if scales
                .iter()
                .any(|v| element(self.g, v).ok() != Some(Element::F32))
            {
                return Err("invalid scale dtype".into());
            }
            use Element::Bf16;
            let table = self.v.resolve(&format!("#table.{}", w.name))?;
            self.kernel(
                "scale",
                &[],
                &[
                    Arg {
                        elem: Operand::Input(Bf16),
                        dims: vec![cols, m],
                        span: raw,
                        name: "raw",
                    },
                    Arg {
                        elem: Operand::Input(Bf16),
                        dims: vec![cols],
                        span: table,
                        name: "scales",
                    },
                    Arg {
                        elem: Operand::Output(Bf16),
                        dims: vec![cols, m],
                        span: c,
                        name: y.name,
                    },
                ],
            )?;
        }
        Ok(())
    }
    fn convert(&mut self, n: &NodeIoView<'_>, params: &[u32]) -> Result<()> {
        let ([x, sc], [y]) = (n.inputs.as_slice(), n.outputs.as_slice()) else {
            return Err("cast arity".into());
        };
        if params != [0]
            || element(self.g, x)? != Element::Bf16
            || element(self.g, sc)? != Element::F32
            || element(self.g, y)? != Element::Fp8_143
        {
            return Err("cast attributes".into());
        }
        let (k, m, 1) = shape(x)? else {
            return Err("batched cast".into());
        };
        let d = cast_shape(m, k)?;
        self.lib.cast(d.lanes)?;
        let dims = [d.lanes, d.vectors];
        self.calls.push(Call::Cast(
            d.lanes,
            IndexSpace {
                base: [0; 5],
                grid: [1, d.vectors, 1, 1, 1],
                box_size: [1, d.box_rows, 1, 1, 1],
                first_tpc: 0,
            },
            [
                Tensor::dense(self.v.tensor(x)?, &dims)?,
                Tensor::dense(self.v.resolve(&format!("#cast.{}", sc.name))?, &dims[..1])?,
                Tensor::dense(self.v.tensor(y)?, &dims)?,
            ],
        ));
        Ok(())
    }
}
fn dimensions(v: &TensorView<'_>) -> Result<Vec<u32>> {
    v.dims
        .iter()
        .copied()
        .map(|d| Ok(u32::try_from(d)?))
        .collect()
}
fn shape(v: &TensorView<'_>) -> Result<(u32, u32, u32)> {
    match &*dimensions(v)? {
        &[x, y] => Ok((x, y, 1)),
        &[x, y, z] => Ok((x, y, z)),
        _ => Err("matrix rank".into()),
    }
}

pub(super) struct Section {
    name: String,
    calls: Vec<Call>,
    edges: Vec<(usize, usize)>,
}
pub(super) struct Compiled {
    pub program: PreparedDag,
    pub physical: u32,
}
impl Section {
    pub(super) fn len(&self) -> usize {
        self.calls.len()
    }
    pub(super) fn tiles(&self) -> u32 {
        self.calls.iter().map(Call::tiles).sum()
    }
    pub(super) fn build(&self, s: &mut DagSession, lib: &Ready<'_>) -> Result<Compiled> {
        let prog = s
            .prepare_tiled_windows(|b| {
                let mut nodes = self
                    .calls
                    .iter()
                    .map(|c| {
                        Ok(Node {
                            op: c.work(b, lib)?,
                            after: vec![],
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                for &(a, i) in &self.edges {
                    nodes[i].after.push(a)
                }
                b.with_tiled_dependencies(nodes)
                    .map_err(|e| format!("edges: {e}").into())
            })
            .map_err(|e| {
                format!(
                    "preparing {} ({} ops, {} physical): {e}",
                    self.name,
                    self.len(),
                    self.tiles()
                )
            })?;
        s.verify_program(&prog)?;
        Ok(Compiled {
            program: prog,
            physical: self.tiles(),
        })
    }
}
pub(super) fn lower(
    g: &GraphBuilder,
    v: Views<'_>,
    lib: &mut Library,
    dir: &Path,
    visual: bool,
) -> Result<Vec<Section>> {
    let nodes = g.node_io_views();
    let deps = g.direct_dependencies()?;
    if visual
        && !nodes.first().is_some_and(|n| {
            n.name == "embed"
                && n.guid == "gather_fwd_bf16"
                && n.outputs.len() == 1
                && n.outputs[0].name == "x0"
        })
    {
        return Err("vision requires an isolated embedding gather".into());
    }
    let used: BTreeSet<_> = nodes
        .iter()
        .flat_map(|n| n.inputs.iter().map(|v| v.id))
        .collect();
    let mut l = Lower {
        g,
        lib,
        dir,
        v,
        calls: vec![],
    };
    let mut parts = vec![];
    let mut bounds = vec![];
    let mut first = 0;
    for (j, n) in nodes.iter().enumerate() {
        if n.guid == "rms_norm_fwd_bf16" && n.outputs.iter().skip(1).any(|o| used.contains(&o.id)) {
            return Err("live inverse statistic".into());
        }
        let params: Vec<_> = g
            .node_attributes(NodeId(j))
            .chunks(4)
            .map(|v| {
                let mut b = [0; 4];
                b[..v.len()].copy_from_slice(v);
                u32::from_le_bytes(b)
            })
            .collect();
        // TODO(rusty-bends-overhaul): an image replaces the gathered
        // embeddings after the first drain. Drafting observes committed
        // target choices after the last target window has drained.
        let cut = (visual && j == 1) || n.name == "ctx_concat";
        if cut && !l.calls.is_empty() {
            parts.push(Section {
                name: nodes[first].name.into(),
                calls: std::mem::take(&mut l.calls),
                edges: vec![],
            });
            first = j;
        }
        let start = l.calls.len();
        let r = match n.guid {
            "gemm" | "batch_gemm" | "fp8_gemm_bf16" => l.matrix(n, &params),
            "convert_to_fp8_bf16" => l.convert(n, &params),
            _ => l.ordinary(n, &params),
        };
        r.map_err(|e| format!("step {} node {j} {}: {e}", v.t, n.name))?;
        bounds.push((parts.len(), start..l.calls.len()));
    }
    if !l.calls.is_empty() {
        parts.push(Section {
            name: nodes[first].name.into(),
            calls: l.calls,
            edges: vec![],
        });
    }
    for &(NodeId(a), NodeId(b)) in deps {
        let ((ia, sa), (ib, sb)) = (&bounds[a], &bounds[b]);
        if ia > ib || a == b {
            return Err(format!("backwards explicit dependency {a}->{b}").into());
        }
        if ia == ib {
            for dest in sb.clone() {
                for src in sa.clone() {
                    parts[*ia].edges.push((src, dest))
                }
            }
        }
    }
    for p in &parts {
        if !(1..=4096).contains(&p.len()) {
            return Err(format!("oversized section {} {}", p.name, p.len()).into());
        }
    }
    Ok(parts)
}

//! Lower a complete one-token checkpoint graph into immutable resident programs.
//! The two recurrent-state parities use distinct bindings. Both share the same
//! SRAM workspace, weight banks, cache rows, code and coefficient table.
use super::{
    combine,
    device::Lease,
    experts, hc,
    planner::{Bindings, DecodePlan, Tile},
    point, sequence, Program, EXPERTS,
};
use crate::synapse::graph::{GraphBuilder, NodeIoView, TensorView};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagSession, PreparedDag, StagedKernel},
    tpc::{Authenticated, Cache, Tensor},
};
use g2cf_mme_desc::{Fp32Gemm, Gemm, Input, PairedReduction};
use std::{collections::BTreeMap, path::Path};

pub(super) type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub(super) const LAYERS: usize = 40;
// Room for up to 64 stock WDs before the two eight-slot projections. The
// runtime computes the actual first route word (including passthroughs).
const ROUTE_PREFIX: u64 = 256;
const ROUTE_BYTES: u64 = 2 * EXPERTS as u64 * 4;
const ROUTE_SPACE: u64 = 512;

fn contract(guid: &str) -> Option<Program> {
    match guid {
        "gaudium_moe_wave_swiglu" => Some(Program {
            file: "moe_wave_swiglu_gaudi2.o",
            spec: experts::SWIGLU,
            scalars: &[],
            space: experts::ALL,
        }),
        "gaudium_moe_mcomb" => Some(Program {
            file: combine::NAME,
            spec: combine::KERNEL,
            scalars: &[8],
            space: experts::ONE,
        }),
        _ => point::contract(guid)
            .or_else(|| sequence::contract(guid))
            .or_else(|| hc::contract(guid)),
    }
}

/// Keep the ELF bytes outside the card owner so authentication can fail before SCAL opens.
pub(super) struct Objects(BTreeMap<&'static str, (Program, Vec<u8>)>);
type Kernels<'a> = BTreeMap<&'static str, Authenticated<'a>>;
type Ready<'a> = BTreeMap<&'static str, (StagedKernel, &'a Authenticated<'a>)>;

impl Objects {
    pub(super) fn load(plan: &DecodePlan, dir: &Path) -> Result<Self> {
        let mut objects = BTreeMap::new();
        for guid in plan.other_ops.keys() {
            if guid == "concat" {
                continue;
            } // Fused token gather and hc_expand.
            let p = contract(guid).ok_or_else(|| format!("unbound decode kernel {guid}"))?;
            let code = experts::object(dir, p.file)?;
            if objects.insert(p.file, (p, code)).is_some() {
                return Err(format!("ambiguous program {}", p.file).into());
            }
        }
        Ok(Self(objects))
    }

    pub(super) fn authenticate(&self) -> Result<Kernels<'_>> {
        self.0
            .iter()
            .map(|(&file, (p, bytes))| {
                let kernel = experts::checked(bytes, file, p.spec)?;
                if kernel.needs_h6() != kernel.small_vlm() {
                    return Err(format!("invalid H6 partition for {file}").into());
                }
                Ok((file, kernel))
            })
            .collect()
    }
}

enum Work {
    Dense(Gemm),
    Attention(Fp32Gemm),
    Tpc(Program, Vec<Tensor>),
    Compact {
        k: u32,
        n: u32,
        a: Span,
        b: Span,
        c: Span,
        routes: Span,
    },
}

// TODO(rusty-bends-overhaul): The full projection is one checked product.
// Only the final WD stores C and signals. Both consume passthrough slots.
fn dense(product: Gemm) -> Result<Operation> {
    if product.tile_count() == 1 {
        return Ok(Operation::Gemm(product));
    }
    Ok(Operation::Reduction(
        PairedReduction::bf16(product).ok_or("unsupported resident reduction")?,
    ))
}

impl Work {
    fn bind(&self, binder: &DagBinder<'_>, ready: &Ready<'_>) -> Result<Operation> {
        Ok(match self {
            Self::Dense(g) => dense(*g)?,
            Self::Attention(g) => Operation::Fp32(*g),
            Self::Tpc(p, tensors) => {
                let &(staged, kernel) = ready.get(p.file).ok_or("missing staged kernel")?;
                Operation::Tpc(binder.tpc_launch(
                    staged,
                    kernel,
                    tensors,
                    p.scalars,
                    p.space,
                    Cache::Prefetch,
                )?)
            }
            Self::Compact {
                k,
                n,
                a,
                b,
                c,
                routes,
            } => {
                let count = EXPERTS as u32;
                let stride = k
                    .checked_mul(*n)
                    .and_then(|v| v.checked_mul(2))
                    .ok_or("expert stride overflow")?;
                Operation::CompactMme(binder.compact_train(
                    *k,
                    *n,
                    1,
                    count,
                    &[(count, Input::Bf16)],
                    *a,
                    *b,
                    256,
                    stride,
                    *c,
                    *routes,
                )?)
            }
        })
    }
}

struct Graph<'a> {
    plan: &'a DecodePlan,
    nodes: BTreeMap<&'a str, NodeIoView<'a>>,
    tiles: BTreeMap<&'a str, Vec<&'a Tile>>,
    bindings: Bindings<'a>,
}

impl<'a> Graph<'a> {
    fn new(plan: &'a DecodePlan, graph: &'a GraphBuilder, model: Span) -> Result<Self> {
        if !plan.unsupported.is_empty() || plan.levels.len() != LAYERS + 1 {
            return Err("expected the complete resident graph".into());
        }
        let mut nodes = BTreeMap::new();
        for n in graph.node_io_views() {
            if nodes.insert(n.name, n).is_some() {
                return Err("duplicate decode node".into());
            }
        }
        let mut tiles = BTreeMap::<_, Vec<_>>::new();
        for t in &plan.tiles {
            tiles.entry(t.node.as_str()).or_default().push(t);
        }
        Ok(Self {
            plan,
            nodes,
            tiles,
            bindings: plan.bind_storage(model)?,
        })
    }

    fn tensor(&self, t: &TensorView<'_>, odd: bool) -> Result<Tensor> {
        let span = self.bindings.tensor(t.name, odd)?;
        let dims = t
            .dims
            .iter()
            .copied()
            .map(u32::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if span.bytes() != t.bytes || !span.address().is_multiple_of(CACHE_LINE) {
            return Err(format!("invalid TPC span {}", t.name).into());
        }
        Ok(Tensor::dense(span, &dims)?)
    }

    fn launch(&self, n: &NodeIoView<'_>, odd: bool, routes: Span) -> Result<Work> {
        let p = contract(n.guid)
            .ok_or_else(|| format!("no direct operation for {} ({})", n.name, n.guid))?;
        let args = match n.guid {
            "gather_fwd_bf16" => {
                let expand = self
                    .nodes
                    .get("hc_expand")
                    .ok_or("missing embedding expansion")?;
                if expand.guid != "concat"
                    || expand.inputs.len() != 4
                    || n.outputs.len() != 1
                    || !expand.inputs.iter().all(|t| t.id == n.outputs[0].id)
                {
                    return Err("invalid fused embedding expansion".into());
                }
                n.inputs
                    .iter()
                    .chain(&expand.outputs)
                    .map(|t| self.tensor(t, odd))
                    .collect::<Result<Vec<_>>>()?
            }
            "gaudium_moe_wave_plan" => {
                let ([ids, _, _], [positions, _, counts]) =
                    (n.inputs.as_slice(), n.outputs.as_slice())
                else {
                    return Err("wave plan arity".into());
                };
                vec![
                    self.tensor(ids, odd)?,
                    self.tensor(positions, odd)?,
                    Tensor::dense(routes, &[16])?,
                    self.tensor(counts, odd)?,
                ]
            }
            _ => n
                .inputs
                .iter()
                .chain(&n.outputs)
                .map(|t| self.tensor(t, odd))
                .collect::<Result<Vec<_>>>()?,
        };
        (p.spec.validate)(&args, p.scalars, &p.space)
            .map_err(|e| format!("{} TPC contract: {e}", n.name))?;
        Ok(Work::Tpc(p, args))
    }

    // TODO(rusty-bends-overhaul): Verify all 16 routed views, including the
    // slot order shared by the two complete matrices and the TPC publisher.
    fn routed(&self, layer: usize, down: bool, routes: Span) -> Result<Work> {
        let (op, k, n, input, bank, output, offset) = if down {
            ("w3", 512u32, 2048u32, "mw_ACT", "EW3", "mw_yb2", 32)
        } else {
            ("w12", 2048, 1024, "mw_xg2", "EW12", "mw_GU", 0)
        };
        let name = |key: &str| format!("L{layer}_{key}");
        let a = self.bindings.tensor(&name(input), false)?;
        let b = self.bindings.tensor(&name(bank), false)?;
        let c = self.bindings.tensor(&name(output), false)?;
        let row = 2 * u64::from(k);
        let col = 2 * u64::from(n);
        if (a.bytes(), b.bytes(), c.bytes())
            != (
                EXPERTS as u64 * row,
                256 * row * u64::from(n),
                EXPERTS as u64 * col,
            )
        {
            return Err(format!("invalid {op} train extents in layer {layer}").into());
        }
        for slot in 0..EXPERTS {
            let key = name(&format!("mw_{op}_{slot}"));
            let [tile] = self
                .tiles
                .get(key.as_str())
                .ok_or("missing routed tile")?
                .as_slice()
            else {
                return Err("split routed projection".into());
            };
            if tile.routed_slot != Some(slot)
                || tile.column != 0
                || tile.weight != name(bank)
                || tile.input != a.subspan(slot as u64 * row, row)?
                || tile.output != c.subspan(slot as u64 * col, col)?
            {
                return Err(format!("invalid compact binding {key}").into());
            }
        }
        Ok(Work::Compact {
            k,
            n,
            a,
            b,
            c,
            routes: routes.subspan(offset, 32)?,
        })
    }

    fn lower(&self, layer: usize, odd: bool, storage: Span) -> Result<Vec<Work>> {
        let routes = storage.subspan(ROUTE_PREFIX, ROUTE_BYTES)?;
        if storage.bytes() != ROUTE_SPACE || !routes.address().is_multiple_of(CACHE_LINE) {
            return Err("unaligned compact publication".into());
        }
        let mut ops = Vec::new();
        let mut slots = 0;
        let mut views = 0;
        for name in &self.plan.levels[layer] {
            let n = &self.nodes[name.as_str()];
            if let Some(tiles) = self.tiles.get(n.name) {
                for t in tiles {
                    if let Some(slot) = t.routed_slot {
                        let op = if slots < EXPERTS { "w12" } else { "w3" };
                        if slot != slots % EXPERTS || name != &format!("L{layer}_mw_{op}_{slot}") {
                            return Err(format!("unexpected routed slot {name}").into());
                        }
                        if slot == 0 {
                            ops.push(self.routed(layer, slots != 0, routes)?);
                        }
                        slots += 1;
                    } else {
                        ops.push(Work::Dense(
                            t.bind(self.bindings.tensor(&t.weight, false)?, None)?,
                        ));
                    }
                }
            } else if self.plan.attention.contains_key(n.name) {
                ops.extend(
                    self.bindings
                        .attention(n.name)?
                        .into_iter()
                        .map(Work::Attention),
                );
            } else if n.name == "hc_expand" {
                // Emitted by direct_embed.
            } else if matches!(n.guid, "split" | "concat" | "reshape") {
                views += 1;
            } else {
                ops.push(self.launch(n, odd, routes)?);
            }
        }
        let (count, expected_views) = if layer == LAYERS {
            (0, 0)
        } else {
            (2 * EXPERTS, 38)
        };
        if slots != count || views != expected_views {
            return Err(format!("layer {layer}: {slots} slots and {views} views").into());
        }
        Ok(ops)
    }
}

/// In this graph each consecutive group of ordinary matrix projections
/// reads already available rows. All tiles can share one completion before
/// the next consumer. Keep TPC and Compact operations as individual steps
/// so the routing publication and its two trains stay ordered. The SDK
/// validates every read against the full set of overlapping producers.
/// TODO(rusty-bends-overhaul): Each contiguous matrix group has disjoint
/// writes and no internal data dependencies, including through reshapes.
fn dependencies(ops: &[Work]) -> Vec<Vec<usize>> {
    let matrix = |op: &Work| matches!(op, Work::Dense(_) | Work::Attention(_));
    let mut edges = Vec::with_capacity(ops.len());
    let mut previous = 0..0;
    for group in ops.chunk_by(|a, b| matrix(a) && matrix(b)) {
        let start = edges.len();
        edges.extend(group.iter().map(|_| previous.clone().collect()));
        previous = start..edges.len();
    }
    edges
}

/// One table of program handles. A drained step switches every state pair
/// together. Attention-only layers and the output head have identical bindings.
pub(super) struct Programs {
    resume_norm: Option<PreparedDag>,
    graphs: Vec<PreparedDag>,
    order: [Vec<usize>; 2],
}

impl Programs {
    pub(super) fn sequence(&self, odd: bool, predict: bool) -> impl Iterator<Item = &PreparedDag> {
        let order = &self.order[usize::from(odd)];
        let count = if predict { order.len() } else { LAYERS };
        order[..count].iter().map(|&index| &self.graphs[index])
    }

    // TODO(rusty-bends-overhaul): Each layer's graph reads an immutable
    // parity and writes its complement. Only a completely drained step swaps.
    pub(super) fn prepare(
        plan: &DecodePlan,
        graph: &GraphBuilder,
        model: Span,
        kernels: &Kernels<'_>,
        session: &mut DagSession,
        lease: &Lease,
        resume: bool,
    ) -> Result<Self> {
        let g = Graph::new(plan, graph, model)?;
        let mut ready = Ready::new();
        for (&file, k) in kernels {
            ready.insert(file, (session.stage_kernel(k)?, k));
        }
        // In normal execution L39's final mixer writes both the residual and F_xn.
        // An imported residual still requires normalization before the readout.
        let resume_norm = if resume {
            let work = Work::Tpc(
                contract("gaudium_hc_norm").ok_or("missing HC norm")?,
                vec![
                    Tensor::dense(g.bindings.tensor("L39_R_out", false)?, &[8192, 1])?,
                    Tensor::dense(g.bindings.tensor("F_hc_norm_w", false)?, &[2048, 4])?,
                    Tensor::dense(g.bindings.tensor("F_xn", false)?, &[8192, 1])?,
                ],
            );
            Some(session.prepare_grouped(|b| {
                Ok(vec![Node {
                    op: work.bind(b, &ready)?,
                    after: vec![],
                }])
            })?)
        } else {
            None
        };
        let mut programs = Self {
            resume_norm,
            graphs: vec![],
            order: [vec![], vec![]],
        };
        for layer in 0..=LAYERS {
            let both = layer < LAYERS && (layer + 1) % 4 != 0;
            for odd in [false, true].into_iter().take(if both { 2 } else { 1 }) {
                lease.verify()?;
                let storage = session.alloc_compact_routes(ROUTE_SPACE)?;
                let ops = g.lower(layer, odd, storage.span())?;
                // The final mixer and all 61 vocabulary tiles fit one
                // publication when the tiles share a producer signal.
                let prepared = session
                    .prepare_grouped(|binder| {
                        ops.iter()
                            .zip(dependencies(&ops))
                            .map(|(op, after)| {
                                Ok(Node {
                                    op: op.bind(binder, &ready)?,
                                    after,
                                })
                            })
                            .collect()
                    })
                    .map_err(|e| format!("prepare layer {layer}, odd {odd}: {e}"))?;
                if prepared.uses_compact_mme() != (layer < LAYERS) {
                    return Err(format!("incorrect Compact train in layer {layer}").into());
                }
                let index = programs.graphs.len();
                programs.order[usize::from(odd)].push(index);
                if !both {
                    programs.order[1].push(index);
                }
                programs.graphs.push(prepared);
            }
        }
        if programs.order.iter().any(|o| o.len() != LAYERS + 1) || programs.graphs.len() != 71 {
            return Err("incomplete direct program set".into());
        }
        Ok(programs)
    }

    pub(super) fn readout(&self, session: &mut DagSession) -> Result<()> {
        let norm = self
            .resume_norm
            .as_ref()
            .ok_or("missing prefill normalization")?;
        let head = self
            .sequence(false, true)
            .last()
            .ok_or("missing output head")?;
        let reports = session.run_sequence(&[norm, head])?;
        if reports.len() != 2
            || reports
                .iter()
                .any(|r| r.mme_patched != 0 || r.mme_skipped != 0)
        {
            return Err("unexpected routed work during prefill readout".into());
        }
        Ok(())
    }

    pub(super) fn verify(&self, session: &mut DagSession) -> Result<()> {
        for g in self.graphs.iter().chain(&self.resume_norm) {
            session.verify_program(g)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;

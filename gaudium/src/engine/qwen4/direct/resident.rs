//! Lower a complete one-token checkpoint graph into immutable resident programs.
//! The two recurrent-state parities use distinct bindings. Both share the same
//! SRAM workspace, weight banks, cache rows, code and coefficient table.
use super::{
    combine,
    experts, hc,
    options::Schedule,
    planner::{Bindings, DecodePlan, Product, Tile},
    point, sequence, Program, EXPERTS,
};
use crate::engine::shared::lease::Lease;
use crate::graph::{GraphBuilder, NodeIoView, TensorView};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagSession, PreparedDag, ResidentBuffer, StagedKernel},
    tpc::{Authenticated, Cache, Tensor},
};
use g2cf_mme_desc::{Fp32Gemm, Gemm, Input, PairedReduction};
use std::{collections::BTreeMap, path::Path};

mod token;

pub(super) type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub(super) const LAYERS: usize = 40;
// Each group has at least one recurrent layer. Two expert runs and
// one coalesced stock interval per layer fit the 64-record table.
pub(super) const WIDTH: usize = 20;
pub(super) const GROUPS: usize = LAYERS / WIDTH;
// One fixed, audited layout per parity. The first group also runs PLE.
// Includes the second WD of each paired reduction and excludes routed WDs.
pub(super) const STOCK_WDS: [u32; GROUPS + 1] = [388, 385, 64];
// Each token layer shares the two HC projections with their injection
// scalars. Each pair costs one WD. (The router's gate runs alone: the SDK
// pairs no product with f32 results.)
const PAIRS_PER_LAYER: u32 = 2;
pub(super) const TOKEN_WDS: [u32; GROUPS + 1] = [
    STOCK_WDS[0] - WIDTH as u32 * PAIRS_PER_LAYER,
    STOCK_WDS[1] - WIDTH as u32 * PAIRS_PER_LAYER,
    STOCK_WDS[2],
];
const _: () = assert!(WIDTH >= 2 && LAYERS.is_multiple_of(WIDTH) && 3 * WIDTH <= 64);
const ROUTE_BYTES: u64 = 2 * EXPERTS as u64 * 4;
const ROUTE_SPACE: u64 = WIDTH as u64 * 64 * 4;

// TPC publishers write only their own 16-word intervals. The intervening
// stock WDs must see zero even when SCAL reuses a previous allocation.
// TODO(rusty-bends-overhaul): Each body and parity starts with a fully
// cleared route span before any of its commands can be prepared.
fn initialize_routes(
    bytes: u64,
    round_trip: impl FnOnce(&[u8]) -> Result<Vec<u8>>,
) -> Result<()> {
    let empty = vec![0; usize::try_from(bytes)?];
    if round_trip(&empty)? != empty {
        return Err("Compact route initialization readback mismatch".into());
    }
    Ok(())
}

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
    Parallel(Gemm, Gemm),
    Fp32(Fp32Gemm),
    Tpc(Program, Vec<Tensor>, Vec<u32>),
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
    // Every launch retains the authenticated program's static parameters.
    // Only the route publisher has one variable scalar per placement.
    fn tpc(p: Program, tensors: Vec<Tensor>, offset: Option<u32>) -> Result<Self> {
        let scalars = match (p.file == point::PLAN, offset) {
            (true, Some(word)) => vec![word],
            (false, None) => p.scalars.to_vec(),
            _ => return Err(format!("invalid route coordinate for {}", p.file).into()),
        };
        (p.spec.validate)(&tensors, &scalars, &p.space)
            .map_err(|e| format!("{} TPC contract: {e}", p.file))?;
        Ok(Self::Tpc(p, tensors, scalars))
    }

    fn bind(&self, binder: &DagBinder<'_>, ready: &Ready<'_>) -> Result<Operation> {
        Ok(match self {
            Self::Dense(g) | Self::Parallel(g, _) => dense(*g)?,
            Self::Fp32(g) => Operation::Fp32(*g),
            Self::Tpc(p, tensors, scalars) => {
                let &(staged, kernel) = ready.get(p.file).ok_or("missing staged kernel")?;
                Operation::Tpc(binder.tpc_launch(
                    staged,
                    kernel,
                    tensors,
                    scalars,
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

pub(super) struct Graph<'a> {
    plan: &'a DecodePlan,
    nodes: BTreeMap<&'a str, NodeIoView<'a>>,
    tiles: BTreeMap<&'a str, Vec<&'a Tile>>,
    bindings: Bindings<'a>,
}

impl<'a> Graph<'a> {
    pub(super) fn new(plan: &'a DecodePlan, graph: &'a GraphBuilder, model: Span) -> Result<Self> {
        if !plan.unsupported.is_empty() || plan.levels.len() != GROUPS + 1 {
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

    fn launch(
        &self,
        n: &NodeIoView<'_>,
        odd: bool,
        publication: Option<(Tensor, u32)>,
    ) -> Result<Work> {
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
                let (output, _) = publication.ok_or("missing route word view")?;
                vec![
                    self.tensor(ids, odd)?,
                    self.tensor(positions, odd)?,
                    output,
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
        Work::tpc(p, args, publication.map(|(_, offset)| offset))
    }

    // In a normal step the last mixer writes the residual and F_xn. On
    // resume only the residual is restored, so compute F_xn once here.
    fn resume_norm(&self) -> Result<Work> {
        Work::tpc(
            contract("gaudium_hc_norm").ok_or("missing HC norm")?,
            vec![
                Tensor::dense(self.bindings.tensor("L39_R_out", false)?, &[8192, 1])?,
                Tensor::dense(self.bindings.tensor("F_hc_norm_w", false)?, &[2048, 4])?,
                Tensor::dense(self.bindings.tensor("F_xn", false)?, &[8192, 1])?,
            ],
            None,
        )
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

    #[cfg(test)]
    fn lower_span(&self, group: usize, end: usize, odd: bool, storage: Span) -> Result<Vec<Work>> {
        self.lower(group, end, odd, storage, false)
    }

    // TODO(rusty-bends-overhaul): The firmware cursor advances once per WD,
    // including both halves of a paired reduction. Every publisher writes
    // exactly the next 16 route words. All other words remain zero.
    // Lower consecutive groups as one program. Only a span that starts at
    // the first body can continue into the head.
    // TODO(rusty-bends-overhaul): A joined span keeps the node order, route
    // cursor and publications of its groups lowered one after another.
    fn lower(
        &self,
        group: usize,
        end: usize,
        odd: bool,
        storage: Span,
        token: bool,
    ) -> Result<Vec<Work>> {
        if end <= group || end > GROUPS + 1 || (end > GROUPS && group != 0 && group != GROUPS) {
            return Err("invalid group span".into());
        }
        if storage.bytes() != route_bytes(group, end)
            || !storage.address().is_multiple_of(CACHE_LINE)
        {
            return Err("unaligned compact publication".into());
        }
        let mut ops = Vec::new();
        let mut slots = 0;
        let mut views = 0;
        let mut cursor = 0u64;
        let mut joined = 0;
        let mut pending = None;
        for name in self.plan.levels[group..end].iter().flatten() {
            let n = &self.nodes[name.as_str()];
            if let Some(tiles) = self.tiles.get(n.name) {
                for t in tiles {
                    if let Some(slot) = t.routed_slot {
                        let layer = group * WIDTH + slots / (2 * EXPERTS);
                        let down = slots / EXPERTS % 2 == 1;
                        let op = if down { "w3" } else { "w12" };
                        if slot != slots % EXPERTS || name != &format!("L{layer}_mw_{op}_{slot}") {
                            return Err(format!("unexpected routed slot {name}").into());
                        }
                        if slot == 0 {
                            let (start, routes) = pending.ok_or("missing route producer")?;
                            if cursor != start + if down { ROUTE_BYTES / 2 } else { 0 } {
                                return Err("noncontiguous Compact projections".into());
                            }
                            ops.push(self.routed(layer, down, routes)?);
                            if down {
                                pending = None;
                            }
                        }
                        slots += 1;
                        cursor += 4;
                    } else {
                        let gemm = match t.bind(self.bindings.tensor(&t.weight, false)?, None)? {
                            Product::Bf16(g) => g,
                            Product::Fp32(g) => {
                                cursor += 4 * u64::from(g.tile_count());
                                ops.push(Work::Fp32(g));
                                continue;
                            }
                        };
                        if token && token::join(&mut ops, gemm)? {
                            joined += 1;
                            continue;
                        }
                        cursor += 4 * u64::from(gemm.tile_count());
                        ops.push(Work::Dense(gemm));
                    }
                }
            } else if self.plan.attention.contains_key(n.name) {
                for gemm in self.bindings.attention(n.name)? {
                    cursor += 4 * u64::from(gemm.tile_count());
                    ops.push(Work::Fp32(gemm));
                }
            } else if n.name == "hc_expand" {
                // Emitted by direct_embed.
            } else if matches!(n.guid, "split" | "concat" | "reshape") {
                views += 1;
            } else {
                let publication = if n.guid == "gaudium_moe_wave_plan" {
                    let layer = group * WIDTH + slots / (2 * EXPERTS);
                    if token && joined != PAIRS_PER_LAYER {
                        return Err(format!(
                            "layer {layer} expected {PAIRS_PER_LAYER} parallel products, got {joined}"
                        ).into());
                    }
                    joined = 0;
                    if pending.is_some() || name != &format!("L{layer}_mw_plan") {
                        return Err("invalid Compact route producer".into());
                    }
                    let routes = storage.subspan(cursor, ROUTE_BYTES)?;
                    pending = Some((cursor, routes));
                    Some(point::SLICE.descriptor(storage, routes)?)
                } else {
                    None
                };
                ops.push(self.launch(n, odd, publication)?);
            }
        }
        let layers = WIDTH * (end.min(GROUPS) - group.min(GROUPS));
        let counts = if token { TOKEN_WDS } else { STOCK_WDS };
        let stock = counts[group..end]
            .iter()
            .map(|&n| u64::from(n))
            .sum::<u64>();
        if cursor != stock * 4 + layers as u64 * ROUTE_BYTES
            || slots != 2 * EXPERTS * layers
            || views != 38 * layers
            || joined != 0
            || pending.is_some()
            || cursor > storage.bytes()
        {
            return Err(format!(
                "groups {group}..{end}: {cursor} route bytes, {slots} slots and {views} views"
            )
            .into());
        }
        Ok(ops)
    }
}

// One 64-word interval per layer of every body in the span. The head
// publishes nothing and only keeps the allocation of a single body.
fn route_bytes(group: usize, end: usize) -> u64 {
    ROUTE_SPACE * (end.min(GROUPS).max(group + 1) - group) as u64
}

/// In this graph each consecutive group of ordinary matrix projections
/// reads already available rows. All tiles can share one completion before
/// the next consumer. Keep TPC and Compact operations as individual steps
/// so the routing publication and its two trains stay ordered. The SDK
/// validates every read against the full set of overlapping producers.
/// TODO(rusty-bends-overhaul): Each contiguous matrix group has disjoint
/// writes and no internal data dependencies, including through reshapes.
fn dependencies(ops: &[Work]) -> Vec<Vec<usize>> {
    let matrix = |op: &Work| matches!(op, Work::Dense(_) | Work::Parallel(..) | Work::Fp32(_));
    let mut edges = Vec::with_capacity(ops.len());
    let mut previous = 0..0;
    for group in ops.chunk_by(|a, b| matrix(a) && matrix(b)) {
        let start = edges.len();
        edges.extend(group.iter().map(|_| previous.clone().collect()));
        previous = start..edges.len();
    }
    edges
}

// The SDK also checks the live stream depth. The qualified 128-slot
// stream must retain one free credit, even at an interior boundary.
// TODO(rusty-bends-overhaul): Nonempty windows account for every graph
// increment exactly once. A cursor reset is outside the graph.
fn valid_windows(windows: &[u32], total: u32) -> bool {
    !windows.is_empty()
        && windows.iter().all(|&n| (1..128).contains(&n))
        && windows.iter().try_fold(0u32, |acc, &n| acc.checked_add(n)) == Some(total)
}

// TODO(rusty-bends-overhaul): Each pair belongs to a single router in
// layer order, with no intervening passthrough slots in its 64 bytes.
fn observer_planes(storage: Span, ops: &[Work]) -> Result<Vec<Span>> {
    let mut slots = ops.iter().filter_map(|op| match op {
        Work::Compact { routes, .. } => Some(*routes),
        _ => None,
    });
    let mut planes = Vec::with_capacity(LAYERS);
    for _ in 0..LAYERS {
        let w12 = slots.next().ok_or("missing W12 routes")?;
        let w3 = slots.next().ok_or("missing W3 routes")?;
        let offset = w12.address().checked_sub(storage.address()).ok_or("route outside storage")?;
        let both = storage.subspan(offset, ROUTE_BYTES)?;
        if w12 != both.subspan(0,32)? || w3 != both.subspan(32,32)? {
            return Err("incomplete Direct route pair".into());
        }
        planes.push(both);
    }
    if slots.next().is_some() { return Err("extra Direct route pair".into()); }
    Ok(planes)
}

/// Each group runs at one state parity. The read-only head uses the
/// final residual and is shared by both parities. The token schedule
/// joins both groups into one body for a row that predicts nothing, and
/// adds a program per parity that runs both groups and the head together.
pub(super) struct Programs {
    resume_norm: Option<PreparedDag>,
    body: [Vec<PreparedDag>; 2],
    head: PreparedDag,
    token: Option<[PreparedDag; 2]>,
    pub(super) observer: Option<(ResidentBuffer, Vec<Span>)>,
}

impl Programs {
    pub(super) fn sequence(&self, odd: bool, predict: bool) -> impl Iterator<Item = &PreparedDag> {
        let whole = self
            .token
            .as_ref()
            .filter(|_| predict)
            .map(|pair| &pair[usize::from(odd)]);
        let parts = whole.is_none();
        whole.into_iter().chain(
            self.body[usize::from(odd)]
                .iter()
                .chain(predict.then_some(&self.head))
                .filter(move |_| parts),
        )
    }

    /// Whether a predicting row runs as one program.
    pub(super) fn token(&self) -> bool {
        self.token.is_some()
    }

    // TODO(rusty-bends-overhaul): Each group reads an immutable
    // parity and writes its complement. Only a completely drained step swaps.
    pub(super) fn prepare(
        g: Graph<'_>,
        kernels: &Kernels<'_>,
        session: &mut DagSession,
        lease: &Lease,
        resume: bool,
        schedule: Schedule,
    ) -> Result<Self> {
        let token = schedule == Schedule::Token;
        let packing = if token {
            token::pack(&g, kernels)?
        } else {
            Vec::new()
        };
        let entries = token::stage(session, kernels, &packing)?;
        let mut ready = Ready::new();
        for (&file, k) in kernels {
            if let Some((slot, entry)) = entries.get(file) {
                ready.insert(file, (*slot, entry));
                continue;
            }
            ready.insert(
                file,
                (
                    session
                        .stage_kernel(k)
                        .map_err(|e| format!("stage {file}: {e}"))?,
                    k,
                ),
            );
        }
        let resume_norm = if resume {
            let work = g.resume_norm()?;
            Some(
                session
                    .prepare_grouped(|b| {
                        Ok(vec![Node {
                            op: work.bind(b, &ready)?,
                            after: vec![],
                        }])
                    })
                    .map_err(|e| format!("prepare prefill normalization: {e}"))?,
            )
        } else {
            None
        };
        // Both parities of the token program publish the same routes at the
        // same cursor, so they can share one route span and one run table.
        let mut observer = None;
        let mut prepare = |group: usize,
                           end: usize,
                           odd: bool,
                           shared: Option<ResidentBuffer>|
         -> Result<(PreparedDag, ResidentBuffer)> {
            lease.before_program()?;
            let storage = match shared {
                Some(storage) => storage,
                None => session
                    .alloc_compact_routes(route_bytes(group, end))
                    .map_err(|e| format!("allocate group {group} routes: {e}"))?,
            };
            let mut ops = g
                .lower(group, end, odd, storage.span(), token)
                .map_err(|e| format!("lower group {group}, odd {odd}: {e}"))?;
            if group == 0 && end == GROUPS + 1 && crate::nic::options::get().observatory {
                let planes = observer_planes(storage.span(), &ops)?;
                if odd && observer.as_ref() != Some(&(storage, planes.clone())) {
                    return Err("Direct observer route plane changed with state parity".into());
                }
                observer = Some((storage, planes));
            }
            if group < GROUPS {
                initialize_routes(storage.bytes(), |empty| {
                    session.upload(storage, empty)?;
                    session.download(storage)
                })
                .map_err(|e| format!("initialize group {group} routes, odd {odd}: {e}"))?;
            }
            let pairs = if token {
                token::order(&mut ops)
            } else {
                Vec::new()
            };
            let bindings = |binder: &DagBinder<'_>| token::bind(&ops, binder, &ready, &pairs);
            let prepared = if group < GROUPS {
                match schedule {
                    Schedule::Windowed => session.prepare_windowed(bindings),
                    Schedule::Fused => session.prepare_fused(bindings),
                    Schedule::TpcTrains => session.prepare_tpc_trains(bindings),
                    Schedule::Independent => session.prepare_independent(bindings),
                    Schedule::Token => session.prepare_parallel_gemms(|binder| {
                        let companions = token::companions(&ops);
                        let nodes =
                            binder.with_parallel_dependencies(bindings(binder)?, &companions)?;
                        Ok((nodes, companions))
                    }),
                }
            } else if token {
                session.prepare_mixed_pipeline(bindings)
            } else {
                session.prepare_grouped(bindings)
            }
            .map_err(|e| format!("prepare group {group}, odd {odd}: {e}"))?;
            if prepared.uses_compact_mme() != (group < GROUPS) {
                return Err(format!("incorrect Compact train in group {group}").into());
            }
            let windows = prepared.window_increments();
            if !valid_windows(&windows, prepared.increments()) {
                return Err(format!("invalid completion windows in group {group}").into());
            }
            if token && !odd && group == 0 && end == GROUPS + 1 {
                eprintln!(
                    "[gaudium] Direct-SCAL token: {} TPC windows for {} kernels, {} independent pairs, {} shared projections",
                    packing.len(),
                    entries.len(),
                    pairs.len(),
                    token::companions(&ops).len()
                );
            }
            if !odd {
                eprintln!(
                    "[gaudium] Direct-SCAL groups {group}..{end}: nodes={} windows={} increments={}",
                    ops.len(),
                    windows.len(),
                    prepared.increments()
                );
            }
            Ok((prepared, storage))
        };
        let mut body = [Vec::with_capacity(GROUPS), Vec::with_capacity(GROUPS)];
        let width = if token { GROUPS } else { 1 };
        for group in (0..GROUPS).step_by(width) {
            body[0].push(prepare(group, group + width, false, None)?.0);
            body[1].push(prepare(group, group + width, true, None)?.0);
        }
        // On a restored prompt, run normalization and this read-only head
        // once. The first joined token program consumes the selected ID.
        let head = prepare(GROUPS, GROUPS + 1, false, None)?.0;
        let token = if token {
            let (even, routes) = prepare(0, GROUPS + 1, false, None)?;
            let (odd, _) = prepare(0, GROUPS + 1, true, Some(routes))?;
            if !even.shares_compact_table(&odd) {
                eprintln!("[gaudium] Direct-SCAL token parities keep separate run tables");
            }
            Some([even, odd])
        } else {
            None
        };
        Ok(Self {
            resume_norm,
            observer,
            body,
            head,
            token,
        })
    }

    pub(super) fn readout(&self, session: &mut DagSession) -> Result<()> {
        let norm = self
            .resume_norm
            .as_ref()
            .ok_or("missing prefill normalization")?;
        let reports = session.run_sequence(&[norm, &self.head])?;
        if reports.len() != 2
            || reports
                .iter()
                .any(|r| r.mme_patched != 0 || r.mme_skipped != 0)
        {
            return Err("unexpected routed work during prefill readout".into());
        }
        Ok(())
    }

    pub(super) fn log_schedules(&self) {
        let log = |parity: &str, group: usize, g: &PreparedDag| {
            eprintln!(
                "[gaudium] Direct-SCAL plan parity={parity} group={group} fused_chains={} tpc_train_lengths={:?} independent_pairs={} window_increments={:?} command_pages={} counters={:?}",
                g.fused_chains(), g.tpc_train_lengths(), g.independent_pairs(),
                g.window_increments(), g.command_pages(), g.counters()
            );
        };
        for (parity, groups) in ["even", "odd"].into_iter().zip(&self.body) {
            for (group, g) in groups.iter().enumerate() {
                log(parity, group, g);
            }
        }
        log("shared", GROUPS, &self.head);
        for (parity, g) in ["even", "odd"].into_iter().zip(self.token.iter().flatten()) {
            log(parity, GROUPS + 1, g);
        }
    }

    pub(super) fn verify(&self, session: &mut DagSession) -> Result<()> {
        for g in self
            .body
            .iter()
            .flatten()
            .chain([&self.head])
            .chain(self.token.iter().flatten())
            .chain(&self.resume_norm)
        {
            session.verify_program(g)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;

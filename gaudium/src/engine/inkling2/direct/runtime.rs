//! The device side of a Direct Inkling 2 load: one SCAL session that routes experts and owns the card, every
//! buffer of the plan in one arena, the decode step's programs per context bucket, and one step.
//!
//! Load order: the model and its plan on the host (a context that does not fit is refused here,
//! before the card), the card lease and the live record, the session, the kernel texts, the
//! weights from the mapped checkpoint, then every buffer that is not a weight zeroed (a masked key
//! must be a finite number). A step writes its token and position, runs its programs as one
//! drained sequence and reads the arg-max token back.

use super::{
    banks, bind, kernels,
    lower::{self, Lowered},
    plan::{self, Plan},
    program,
};
use crate::engine::fp8_graph::WeightPrecision;
use crate::engine::direct_abi::{TableKernels, TableTexts, Texts};
use crate::engine::direct_experts::{pieces::{self, Staged}, routes::{self, Routes}};
use crate::engine::direct_load::{Bank, check_stop, load_h6, zero_spans, Card, ZERO_TILE};
use crate::engine::direct_trace;
use super::prompt::{self, Slot};
use super::reuse::{Prompts, State};
use crate::engine::inkling2::{
    build_embed_graph, build_final_graph, build_head_graph, ik_tile_last_row, inkling2_routed_ok,
    is_weight_name, packer::{self, IkSource}, read_model_limits, source_buffers_keep, step_bucket, try_build_app_graph,
    try_build_step_graph, IkDims, CURSOR_BYTES, IK_CHUNK,
};
use crate::engine::direct_owner::Owner;
use crate::engine::direct_prefix::Kept;
use crate::engine::qwen4::direct::device::Lease;
use crate::model_spec::{ModelFamily, ModelSpec};
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    packets::dag::Operation,
    runtime::dag::{DagBinder, DagSession, PreparedDag, ResidentBuffer},
    tpc::{Coefficients, H6_VERSION},
};
use crate::safetensors::SafetensorsStore;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, String>;

fn s<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

/// What a Direct Inkling 2 load is asked for.
#[derive(Clone, Debug)]
pub(crate) struct Options {
    pub model_dir: PathBuf,
    pub kernels_dir: PathBuf,
    pub h6: PathBuf,
    /// What the weights run as.
    pub precision: WeightPrecision,
    /// Positions of the context (a multiple of 4,096, at most the model's limit).
    pub max_ctx: u64,
    /// Device bytes the load may reserve (arena, the SDK's pools and headroom).
    pub hbm_budget: u64,
    pub verbose: bool,
    /// The queue ticket of the parent a served worker opens for (none: the process's own lease).
    pub parent: Option<u32>,
}

/// Whether the experts run on FP8 codes at `precision`. Every other matrix is BF16.
// TODO(rusty-bends-overhaul): a precision this engine does not run is refused, never replaced.
pub(super) fn fp8_experts(precision: WeightPrecision) -> Result<bool> {
    match precision {
        WeightPrecision::Auto | WeightPrecision::Bf16 => Ok(false),
        WeightPrecision::HybridMoeFp8 => Ok(true),
        WeightPrecision::Fp8 => Err("Inkling 2 Direct has no FP8 dense weights yet (#425): --precision hybrid-moe-fp8 runs the experts, which are most of the model, in FP8".into()),
    }
}

/// The model as Direct runs it, from the checkpoint alone (no device).
pub(crate) struct Model {
    pub spec: ModelSpec,
    pub d: IkDims,
    pub plan: Plan,
    pub eos: Vec<i32>,
}

/// Reads the checkpoint's description and plans the load; every refusal happens here, before the
/// card: a model Direct does not run yet, a context the model or the card cannot hold.
pub(crate) fn describe(o: &Options) -> Result<Model> {
    if crate::gguf::looks_like_gguf(&o.model_dir) {
        return Err("Inkling 2 Direct: GGUF checkpoints are not supported yet (#425)".into());
    }
    let mut spec = ModelSpec::from_config_file(o.model_dir.join("config.json")).map_err(|e| format!("load config.json: {e}"))?;
    if spec.family != ModelFamily::Inkling2 {
        return Err("Inkling 2 Direct: the model is not an Inkling 2 model".into());
    }
    spec.validate().map_err(|e| format!("verified ModelSpec validation failed: {e}"))?;
    if !inkling2_routed_ok(&spec) {
        return Err(format!(
            "Inkling 2 Direct runs routed experts only: hidden={} ef={} ne={} ek={} are outside the routed kernels' bounds",
            spec.hidden, spec.moe_intermediate, spec.n_experts, spec.experts_per_tok
        ));
    }
    spec.moe_routed = true;
    spec.fp8_moe_experts = fp8_experts(o.precision)?;
    let cfg = crate::engine::EngineConfig::new(o.model_dir.clone(), o.kernels_dir.clone());
    let (limit, eos) = read_model_limits(&cfg);
    if o.max_ctx == 0 || o.max_ctx % IK_CHUNK != 0 || (limit > 0 && o.max_ctx > limit.next_multiple_of(IK_CHUNK)) {
        return Err(format!(
            "Inkling 2 Direct: a context of {} positions must be a positive multiple of {IK_CHUNK} within the model's {limit}",
            o.max_ctx
        ));
    }
    let store = crate::safetensors::SafetensorsStore::open(&o.model_dir).map_err(|e| format!("open safetensors: {e}"))?;
    let source = packer::StSource::new(&store);
    let fmts = (0..spec.n_layers as usize).map(|l| source.expert_fmt(l)).collect::<Result<Vec<_>>>()?;
    let mut d = IkDims::from_spec(&spec, plan::MAX_TILE)?.with_routed(true, fmts).with_pieces().with_fp8_banks(spec.fp8_moe_experts);
    d.pieces().map_err(|e| format!("Inkling 2 Direct: {e}"))?;
    if let Some(n) = std::env::var("GAUDIUM_IK_APPS").ok().and_then(|v| v.parse::<usize>().ok()) {
        d.n_apps = n.clamp(1, d.apps.len());
    }
    d.chunk = plan::chunk_rows(&d, o.max_ctx);
    let plan = plan::fit(&d, o.max_ctx, o.hbm_budget)?;
    Ok(Model { spec, d, plan, eos })
}

/// What [`weights`] went through.
pub(crate) struct Weights {
    pub count: usize,
    pub bytes: u64,
    /// Weights stored `[K, N]` for a BF16 product.
    pub transposed: usize,
    /// Every buffer the widest step names with its element type, in the order the step first
    /// touches them.
    pub dtypes: Vec<(String, String)>,
}

/// The checkpoint of a load, for [`weights`].
pub(crate) fn checkpoint(model_dir: &Path) -> Result<SafetensorsStore> {
    SafetensorsStore::open(model_dir).map_err(|e| format!("open safetensors: {e}"))
}

/// Packs every weight the widest step names from the checkpoint, checks its size against the plan
/// and hands it to `put`, with the layout ([`lower::Lowered::transposed`]) of one that a BF16
/// product reads as `[K, N]`: `put` transposes it. The banks of the experts are not among them
/// ([`experts`]). No device: `--plan-only` runs it alone.
pub(crate) fn weights<'a>(
    source: &'a packer::StSource<'a>,
    m: &'a Model,
    put: &mut dyn FnMut(&str, Cow<'a, [u8]>, Option<[u64; 2]>) -> Result<()>,
) -> Result<Weights> {
    let p = &m.plan;
    let widest = try_build_step_graph(&m.d, p.max_ctx, plan::chunks(&m.d, p.max_ctx), 1, &[])?;
    let lw = plan::step_lower(&widest)?;
    let mut dtypes = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for op in &lw.ops {
        for v in op.inputs.iter().chain(&op.outputs) {
            if seen.insert(v.buffer) {
                dtypes.push((lw.buffers[v.buffer].name.clone(), format!("{:?}", v.dtype)));
            }
        }
    }
    let packer = packer::IkPacker::new(source, &m.d, p.max_ctx);
    let mut w = Weights { count: 0, bytes: 0, transposed: lw.transposed.len(), dtypes };
    for (name, &want) in p.buffers.iter().filter(|(n, _)| is_weight_name(n) && !banks::is_bank(n)) {
        let data = packer.pack(name)?;
        if data.len() as u64 != want {
            return Err(format!("weight {name}: packed {} bytes, the graph's tensor has {want}", data.len()));
        }
        put(name, data, lw.transposed.get(name).copied())?;
        w.count += 1;
        w.bytes += want;
    }
    Ok(w)
}

impl Weights {
    /// Counts the packed experts of one layer.
    pub(crate) fn expert(&mut self, data: &[Cow<'_, [u8]>]) {
        self.count += data.len();
        self.bytes += data.iter().map(|d| d.len() as u64).sum::<u64>();
    }
}

/// The launches that expand the experts of layer `layer` to its banks, and the packed bytes of
/// their [`banks::sources`].
pub(crate) fn experts<'a>(source: &'a packer::StSource<'a>, m: &'a Model, layer: usize) -> Result<(Lowered, Vec<Cow<'a, [u8]>>)> {
    let l = banks::graph(&m.d, layer)?;
    let data = banks::pack(&packer::IkPacker::new(source, &m.d, m.plan.max_ctx), &l)?;
    Ok((l, data))
}

/// A prepared program and the matrix work a run of it reports.
struct Ready {
    dag: PreparedDag,
    census: program::Census,
}

/// Runs `seq` in order and checks what the matrix engine reports of each.
fn run(session: &mut DagSession, seq: &[&Ready], what: &str) -> Result<()> {
    let dags: Vec<&PreparedDag> = seq.iter().map(|r| &r.dag).collect();
    let reports = direct_trace::run_reported(session, &dags, false, what).map_err(s)?;
    if reports.len() != seq.len() {
        return Err(format!("{} reports of {} programs", reports.len(), seq.len()));
    }
    seq.iter().zip(&reports).enumerate().try_for_each(|(i, (p, r))| {
        p.census.check(r.mme_patched, r.mme_skipped, r.mme_passthrough).map_err(|e| format!("program {i}: {e}"))
    })
}

/// The step at one context bucket: its lowered graph, bound, and its programs.
struct Step {
    programs: Vec<Ready>,
    nodes: usize,
    /// Where the graph leaves its logits (an intermediate keeps its own bytes until the next run).
    logits: Option<Span>,
}

/// One use of a prompt graph: the graph and where its tensors are bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum PromptKey {
    Embed(u64),
    /// Application, tile rows, context chunks (0: a sliding application reads none).
    App(usize, u64, u64),
    Final(u64),
    /// The head over one row of the final rows.
    Head(u64),
}

/// A prompt tile's row buffers.
pub(super) struct Rows {
    src: Vec<Span>,
    /// The row buffer of every wiring source.
    buf_of_src: Vec<usize>,
    dummy: Vec<Span>,
    fin: Span,
    ids: Span,
    cursor: Span,
    hid: u64,
}

impl Rows {
    /// Carves the rows of a `tile`-row prompt tile with `take` (as the plan counts them).
    pub(super) fn carve(d: &IkDims, tile: u64, take: &mut dyn FnMut(u64) -> Result<Span>) -> Result<Self> {
        let (buf_of_src, n_rows) = source_buffers_keep(&d.wires[..d.n_apps], d.fin_states(), &d.keep_srcs);
        let row = 2 * d.hid * tile;
        Ok(Self {
            src: (0..n_rows).map(|_| take(row)).collect::<Result<_>>()?,
            buf_of_src,
            dummy: (0..prompt::DUMMIES).map(|_| take(row)).collect::<Result<_>>()?,
            fin: take(row)?,
            ids: take(4 * tile)?,
            cursor: take(CURSOR_BYTES)?,
            hid: d.hid,
        })
    }

    fn all(&self) -> impl Iterator<Item = Span> + '_ {
        self.src.iter().chain(&self.dummy).copied().chain([self.fin, self.ids, self.cursor])
    }

    /// The spans of a prompt graph's persistent tensors, from where [`prompt`]'s slots say they
    /// live: the step's named buffers in `bufs` or the rows.
    pub(super) fn names(
        &self,
        l: &Lowered,
        bufs: &BTreeMap<String, Span>,
        at: &dyn Fn(&str) -> Result<Slot>,
    ) -> Result<BTreeMap<String, Span>> {
        let mut names = BTreeMap::new();
        for b in l.buffers.iter().filter(|b| b.persistent) {
            let span = match at(&b.name)? {
                Slot::Named(n) => *bufs.get(&n).ok_or_else(|| format!("{}: no buffer {n}", b.name))?,
                Slot::Src(i) => {
                    self.src[*self.buf_of_src.get(i).ok_or_else(|| format!("{}: no source {i}", b.name))?]
                }
                Slot::Dummy(i) => self.dummy[i],
                Slot::Final => self.fin,
                Slot::FinalRow(row) => self.fin.subspan(row * 2 * self.hid, 2 * self.hid).map_err(s)?,
                Slot::Ids => self.ids,
                Slot::Cursor => self.cursor,
            };
            if span.bytes() < b.bytes {
                return Err(format!("{}: {} bytes bound to {}", b.name, b.bytes, span.bytes()));
            }
            names.insert(b.name.clone(), span);
        }
        Ok(names)
    }
}

/// The graph of one prompt graph use, lowered.
pub(super) fn prompt_graph(d: &IkDims, max_ctx: u64, key: PromptKey) -> Result<(Lowered, String)> {
    let (g, what) = match key {
        PromptKey::Embed(t) => (build_embed_graph(d, t, &[]), format!("embed T={t}")),
        PromptKey::App(a, t, nch) => {
            if a >= d.n_apps {
                return Err(format!("no application {a}"));
            }
            (try_build_app_graph(d, prompt::kind(d, a), t, max_ctx, nch.max(1), &[])?, format!("application {a} T={t} C={nch}"))
        }
        PromptKey::Final(t) => (build_final_graph(d, t, &[]), format!("final mix T={t}")),
        PromptKey::Head(_) => (build_head_graph(d, &[]), "head".to_string()),
    };
    Ok((plan::prompt_lower(&g)?, what))
}

/// Where a prompt graph use's persistent tensors live.
pub(super) fn prompt_names(
    rows: &Rows,
    bufs: &BTreeMap<String, Span>,
    d: &IkDims,
    key: PromptKey,
    l: &Lowered,
) -> Result<BTreeMap<String, Span>> {
    match key {
        PromptKey::Embed(_) => rows.names(l, bufs, &|n| Ok(prompt::embed_slot(n))),
        PromptKey::App(a, ..) => rows.names(l, bufs, &|n| prompt::slot(d, a, n)),
        PromptKey::Final(_) => rows.names(l, bufs, &|n| Ok(prompt::final_slot(d, n))),
        PromptKey::Head(row) => rows.names(l, bufs, &|n| Ok(prompt::head_slot(n, row))),
    }
}

impl Step {
    /// Command pages of its programs.
    fn pages(&self) -> usize {
        self.programs.iter().map(|p| p.dag.command_pages()).sum()
    }

    /// Releases its programs.
    fn release(self, session: &mut DagSession) -> Result<()> {
        self.programs.into_iter().fold(Ok(()), |done, p| done.and(session.release(p.dag).map_err(s)))
    }
}

/// Builds the kernel launches of [`program::nodes`].
fn launcher<'a>(
    kernels: &'a Kernels,
    b: &'a DagBinder<'_>,
) -> impl FnMut(&lower::Op, program::Launch<'_>) -> Result<Operation> + 'a {
    move |op, launch| {
        match launch {
            program::Launch::Table(call, t) => {
                kernels.table.launch_tensors(b, call.kernel as usize, &t, &call.scalars, call.space).map(Operation::Tpc)
            }
            program::Launch::Expert(step) => kernels.experts.operation(b, step),
        }
        .map_err(|e| format!("{}: {e}", op.node))
    }
}

/// The staged programs of the graphs' table and of the expert passes.
struct Kernels {
    table: TableKernels<'static>,
    experts: Staged<'static>,
}

/// Prepares and verifies the programs of `l`, its persistent tensors bound by name in `names` and
/// its intermediates in `scratch`. On failure none stays prepared.
#[allow(clippy::too_many_arguments)]
fn prepare(
    session: &mut DagSession,
    kernels: &Kernels,
    routes: &mut Routes,
    l: &Lowered,
    names: &BTreeMap<String, Span>,
    scratch: Span,
    what: &str,
) -> Result<Step> {
    let spans = bind::spans(l, names, scratch)?;
    let edges = bind::edges(l, &spans)?;
    let logits = l.buffers.iter().position(|b| b.name == "logits").map(|i| spans[i]);
    let mut step = Step { programs: Vec::new(), nodes: 0, logits };
    for (i, p) in program::programs(l, &spans)?.into_iter().enumerate() {
        check_stop()?;
        let what = format!("{what} program {i}");
        step.nodes += p.nodes;
        let (census, words) = program::place(l, &spans, &p, routes)?;
        let built = session.prepare_tiled_mixed_pipeline(|b| {
            let nodes = program::nodes(l, &spans, &edges, &p, words, &mut launcher(kernels, b))?;
            let nodes = direct_trace::edges(b, nodes, &[], &[], &what)?;
            Ok(direct_trace::thin(nodes, direct_trace::skip()?))
        });
        let dag = match built {
            Ok(dag) => dag,
            Err(e) => {
                let _ = step.release(session);
                return Err(format!("{what}: {e}"));
            }
        };
        // TODO(rusty-bends-overhaul): no completion window overflows its group.
        let windows = dag.window_increments();
        let bounded = windows.iter().all(|n| (1..128).contains(n)) && windows.iter().sum::<u32>() == dag.increments();
        let checked = session.verify_program(&dag).map_err(s).and_then(|_| {
            if bounded && dag.uses_compact_mme() == census.passes.is_some() {
                Ok(())
            } else {
                Err(format!("unexpected completion plan {windows:?}"))
            }
        });
        if let Err(e) = checked {
            let _ = session.release(dag);
            let _ = step.release(session);
            return Err(format!("{what}: {e}"));
        }
        step.programs.push(Ready { dag, census });
    }
    Ok(step)
}

/// Whether a preparation failed for want of command pages. The session offers a fused graph its
/// largest free run even when that is too short, and the encoder then calls the length invalid.
/// A graph that is itself refused for its length reads the same, so the caller keeps the text and
/// reports it once nothing is left to release.
fn no_room(e: &str) -> bool {
    e.contains("insufficient free shared HBM command pages") || e.contains("invalid packet length or count") || e.contains("Compact MME table pages")
}

/// A loaded Direct Inkling 2 model on the card.
pub(crate) struct Engine {
    pub model: Model,
    session: Option<DagSession>,
    kernels: Kernels,
    routes: Routes,
    hbm: ResidentBuffer,
    /// Every persistent buffer of the plan by name.
    bufs: BTreeMap<String, Span>,
    /// The prompt graphs' scratch area.
    scratch: Span,
    /// Every step buffer with its element type in step order, for the dump's manifest.
    dtypes: Vec<(String, String)>,
    steps: BTreeMap<u64, Step>,
    /// Prepared prompt graph uses.
    prompt: BTreeMap<PromptKey, Step>,
    /// The graph uses of the last prompt tile.
    last_keys: Vec<PromptKey>,
    /// Own command pages of every prompt graph use prepared so far, and how many preparations ran.
    pages: BTreeMap<PromptKey, usize>,
    pub prepares: usize,
    /// Time spent preparing step and prompt programs since the load (first use, or again after
    /// they made room for others): reported apart from the rates.
    pub prepare_time: Duration,
    rows: Rows,
    max_chunks: u64,
    /// The logits the last step or prompt tile's head left.
    last_logits: Option<Span>,
    /// The last prompt tile's last valid row.
    last_row: u64,
    /// The card lease, the live record and the lanes' progress; declared after the session so
    /// the grant outlives the last drain.
    pub(in crate::engine) owner: Owner,
    verbose: bool,
}

/// NaNs, infinities, zeros and the largest finite magnitude of little-endian BF16 values.
fn summary(raw: &[u8]) -> String {
    let (mut nan, mut inf, mut zero, mut max) = (0, 0, 0, 0f32);
    for b in raw.as_chunks::<2>().0 {
        let x = crate::fp8::bf16_to_f32(u16::from_le_bytes(*b));
        if x.is_nan() {
            nan += 1
        } else if x.is_infinite() {
            inf += 1
        } else {
            zero += usize::from(x == 0.0);
            max = max.max(x.abs());
        }
    }
    format!("{} values, {nan} NaN, {inf} inf, {zero} zero, max |x| {max}", raw.len() / 2)
}

/// A logit no pick can choose: the most negative finite BF16.
const MASKED: u16 = 0xff7f;

/// Command pages kept free for a trace: one plain program and its marked image.
const PROFILE_PAGES: usize = 4096;

/// Bytes of one transfer while zeroing (the SDK's SRAM zero tile).
const ZERO_BYTES: u64 = ZERO_TILE;

impl Engine {
    /// Opens the card and loads `model`, with room for the `kept` prompts of its server. The session is drained and closed on every failure.
    pub(crate) fn open(o: &Options, model: Model, kept: &Kept) -> Result<Self> {
        let t0 = Instant::now();
        let h6 = load_h6(&o.h6).map_err(s)?;
        let coefficients = Coefficients::verify(H6_VERSION, &h6).map_err(s)?;
        // The kernel texts live as long as the process: the staged handles borrow them.
        let texts: &'static TableTexts = Box::leak(Box::new(TableTexts::load(&kernels::DEFS, &o.kernels_dir).map_err(s)?));
        let passes: &'static Texts = Box::leak(Box::new(pieces::texts(&o.kernels_dir).map_err(s)?));
        g2cf_exec::runtime::dag_report_preflight()
            .map_err(|e| format!("Inkling 2 Direct routes its experts on the G2R1 Reports MME image (docs/g2cfirm.md): {e}"))?;
        let total = model.plan.total()?;
        let (report, _) = model.plan.mem_report(kept)?;
        let owner = Owner::open(&o.model_dir, 1, &report, o.parent)?;
        owner.live.set_phase("loading", "opening Direct Inkling 2");
        let lease = &owner.lease;
        // (reads the card's free memory, so only once this process owns the card)
        let config = crate::engine::direct_owner::routed_config(total + kept.bytes())?;
        let mut session = DagSession::open_compact_mme_reports(config).and_then(routes::opened).map_err(|e| format!("open Direct SCAL: {e}"))?;
        let loaded = (|| -> Result<(Kernels, Routes, ResidentBuffer)> {
            lease.verify().map_err(s)?;
            if std::fs::read_to_string("/proc/self/maps").map_err(s)?.contains("libSynapse.so") {
                return Err("Direct Inkling 2 needs a process without the graph-compiler runtime".into());
            }
            session.set_completion_spin_limit(Duration::from_millis(10)).map_err(s)?;
            direct_trace::configure_sob_audit(&mut session).map_err(s)?;
            lease.before_program().map_err(s)?;
            session.install_h6(&coefficients).map_err(s)?;
            let kernels = Kernels {
                table: texts.stage(&mut session).map_err(s)?,
                experts: Staged::stage(passes, &mut session).map_err(s)?,
            };
            let routes = Routes::open(&mut session).map_err(s)?;
            let hbm = session.alloc_hbm_aligned(total - model.plan.code, 4096).map_err(s)?;
            Ok((kernels, routes, hbm))
        })();
        let (kernels, routes, hbm) = match loaded {
            Ok(v) => v,
            Err(e) => {
                return Err(crate::engine::direct_owner::load_failed(e, session.close()));
            }
        };
        let mut e = Engine {
            max_chunks: plan::chunks(&model.d, model.plan.max_ctx),
            model,
            session: Some(session),
            kernels,
            routes,
            hbm,
            bufs: BTreeMap::new(),
            scratch: hbm.span(),
            dtypes: Vec::new(),
            steps: BTreeMap::new(),
            prompt: BTreeMap::new(),
            pages: BTreeMap::new(),
            prepares: 0,
            prepare_time: Duration::ZERO,
            last_keys: Vec::new(),
            rows: Rows {
                src: Vec::new(),
                buf_of_src: Vec::new(),
                dummy: Vec::new(),
                fin: hbm.span(),
                ids: hbm.span(),
                cursor: hbm.span(),
                hid: 0,
            },
            last_logits: None,
            last_row: 0,
            owner,
            verbose: o.verbose,
        };
        match e.load(o, t0) {
            Ok(()) => Ok(e),
            Err(err) => {
                Err(crate::engine::direct_owner::load_failed(err, e.close()))
            }
        }
    }

    /// Prompt reuse of the load, in the room [`Self::open`] left for `kept`.
    pub(super) fn prompts(&mut self, cfg: &crate::engine::EngineConfig, kept: &Kept) -> Result<Prompts> {
        let state = State::of(&self.model.d, &self.model.plan, &self.bufs)?;
        let (session, lease) = (self.session.as_mut().expect("an open engine has a session"), &self.owner.lease);
        Prompts::open(&state, session, self.hbm, cfg, &self.model.plan, kept, &|| lease.before_program().map_err(s))
    }

    /// The session and the grant to ask before each use of it, for [`Prompts`].
    pub(super) fn card(&mut self) -> (&mut DagSession, &Lease) {
        (self.session.as_mut().expect("an open engine has a session"), &self.owner.lease)
    }

    /// The median time of nine steps at position `pos`, whatever the caches hold there (their
    /// contents do not change what the step launches or reads), in milliseconds.
    pub(crate) fn time_step(&mut self, pos: u64) -> Result<f64> {
        self.step(0, pos)?;
        let mut ms = Vec::new();
        for _ in 0..9 {
            let t = Instant::now();
            self.step(0, pos)?;
            ms.push(t.elapsed().as_secs_f64() * 1e3);
        }
        ms.sort_by(f64::total_cmp);
        Ok(ms[ms.len() / 2])
    }

    /// Runs the programs of the step at position `pos` and of the last prompt tile once each with
    /// queue markers and writes every dispatch (program, engine, start and end in microseconds,
    /// nodes, operations) to `dir/step.tsv` and `dir/prompt.tsv`, and [`Self::chain`] to `dir/chain.tsv`. The caches keep what the runs
    /// write: for the end of a measurement.
    pub(crate) fn profile(&mut self, pos: u64, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        let bucket = self.bucket(pos);
        // A trace needs the command pages; what the caches of programs hold is prepared again.
        while !self.prompt.is_empty() && self.session().free_command_pages() < PROFILE_PAGES {
            self.evict(&[], 0, 0)?;
        }
        let max_ctx = self.model.plan.max_ctx;
        let step = plan::step_lower(&try_build_step_graph(&self.model.d, max_ctx, bucket, 1, &[])?)?;
        let mut parts = vec![("step", format!("step at {bucket} chunks"), step, self.bufs.clone(), true)];
        let typical = [Some(self.model.d.n_apps / 2), self.model.d.apps.iter().rposition(|a| !a.sliding)];
        for key in self.last_keys.clone() {
            let (l, what) = prompt_graph(&self.model.d, max_ctx, key)?;
            let names = prompt_names(&self.rows, &self.bufs, &self.model.d, key, &l)?;
            let timed = match key {
                PromptKey::App(a, ..) => typical.contains(&Some(a)),
                _ => true,
            };
            parts.push(("prompt", what, l, names, timed));
        }
        let mut out: BTreeMap<&str, String> = BTreeMap::new();
        for (file, what, l, names, timed) in parts {
            let spans = bind::spans(&l, &names, self.scratch)?;
            let edges = bind::edges(&l, &spans)?;
            if timed {
                *out.entry("chain").or_default() += &self.chain(&what, &l, &spans, &edges)?;
            }
            for (i, p) in program::plain(&l, &spans)?.iter().enumerate() {
                let labels = program::labels(&l, &spans, p)?;
                let session = self.session.as_mut().expect("an open engine has a session");
                let (_, words) = program::place(&l, &spans, p, &mut self.routes)?;
                let traced = session
                    .prepare(|b| Ok(program::nodes(&l, &spans, &edges, p, words, &mut launcher(&self.kernels, b))?))
                    .map_err(s)
                    .and_then(|prog| {
                        let shot = direct_trace::capture(session, &prog).map_err(s);
                        session.release(prog).map_err(s)?;
                        shot
                    });
                let text = out.entry(file).or_default();
                let (split, steps) = match traced {
                    Ok(v) => v,
                    Err(why) => {
                        // Too many dispatches for a trace: the program's own time, launch and
                        // drain included.
                        let prog = match session.prepare_tiled_mixed_pipeline(|b| {
                            Ok(program::nodes(&l, &spans, &edges, p, words, &mut launcher(&self.kernels, b))?)
                        }) {
                            Ok(prog) => prog,
                            Err(e) => {
                                *text += &format!("# {what} program {i}: neither traced ({why}) nor timed ({e})\n");
                                continue;
                            }
                        };
                        let mut us = Vec::new();
                        for _ in 0..5 {
                            let t = Instant::now();
                            direct_trace::run_marked(session, &[&prog], false, "ik2 profile").map_err(s)?;
                            us.push(t.elapsed().as_secs_f64() * 1e6);
                        }
                        session.release(prog).map_err(s)?;
                        us.sort_by(f64::total_cmp);
                        let mut names = labels;
                        names.dedup();
                        *text += &format!("{what}/{i}\trun\t0.00\t{:.2}\t{}\t{}\n", us[2], p.nodes, names.join(","));
                        continue;
                    }
                };
                *text += &format!("# {what} program {i}: {split}\n");
                for d in steps {
                    let mut names: Vec<&str> = d.nodes.iter().filter_map(|&n| labels.get(n)).map(String::as_str).collect();
                    names.dedup();
                    *text += &format!(
                        "{what}/{i}\t{}\t{:.2}\t{:.2}\t{}\t{}\n",
                        d.engine, d.start as f64 / 50.0, d.end as f64 / 50.0, d.nodes.len(), names.join(",")
                    );
                }
            }
        }
        for (file, text) in out {
            let path = dir.join(format!("{file}.tsv"));
            std::fs::write(&path, text).map_err(|e| format!("write {}: {e}", path.display()))?;
        }
        Ok(())
    }

    /// The median time in microseconds of `runs` runs of one program of the first `keep` nodes of
    /// operations `ops`, launch and drain included, or none if they do not fit one.
    fn median(&mut self, l: &lower::Lowered, spans: &[Span], edges: &[Vec<usize>], ops: std::ops::Range<usize>, keep: usize) -> Result<Option<f64>> {
        const RUNS: usize = 21;
        let nodes = l.ops[ops.clone()].iter().map(|o| program::Size::of(o, spans).map(|z| z.nodes)).sum::<Result<usize>>()?;
        let p = program::Program { ops, nodes };
        let (_, words) = program::place(l, spans, &p, &mut self.routes)?;
        let (kernels, session) = (&self.kernels, self.session.as_mut().expect("an open engine has a session"));
        let prog = session.prepare_tiled_mixed_pipeline(|b| {
            let mut nodes = program::nodes(l, spans, edges, &p, words, &mut launcher(kernels, b))?;
            nodes.truncate(keep);
            Ok(nodes)
        });
        let Ok(prog) = prog else { return Ok(None) };
        let mut us = Vec::new();
        for _ in 0..RUNS {
            let t = Instant::now();
            direct_trace::run_marked(session, &[&prog], false, "ik2 chain").map_err(s)?;
            us.push(t.elapsed().as_secs_f64() * 1e6);
        }
        session.release(prog).map_err(s)?;
        us.sort_by(f64::total_cmp);
        Ok(Some(us[RUNS / 2]))
    }

    /// Times one application of each kind as the step runs it (windowed programs, grouped lists;
    /// a trace has neither): for every operation, the median time of the program that ends with
    /// it and what it adds to the one before, in microseconds, launch and drain included.
    fn chain(&mut self, what: &str, l: &lower::Lowered, spans: &[Span], edges: &[Vec<usize>]) -> Result<String> {
        let app = |op: &lower::Op| op.node.strip_prefix('A').and_then(|n| n.split('_').next()?.parse::<usize>().ok());
        let mut text = String::new();
        // One sliding and one global application, or the graph's only one.
        let global = self.model.d.apps.iter().rposition(|a| !a.sliding);
        let mut picks: Vec<Option<usize>> = vec![Some(self.model.d.n_apps / 2), global];
        if l.ops.iter().filter_map(&app).max().is_none() {
            picks = vec![None];
        }
        for pick in picks {
            let Some(first) = l.ops.iter().position(|o| app(o) == pick) else { continue };
            let end = l.ops.iter().rposition(|o| app(o) == pick).unwrap_or(first);
            let mut before = 0.0;
            let mut unfit = vec![];
            for last in first..=end {
                match self.median(l, spans, edges, first..last + 1, usize::MAX)? {
                    Some(us) => {
                        text += &format!("{what}\t{}\t{us:.1}\t{:+.1}\n", l.ops[last].node, us - before);
                        before = us;
                    }
                    None => unfit.push(last),
                }
            }
            // What does not fit one window without the experts behind it is timed with them.
            let Some(experts) = l.ops[first..=end].iter().position(|o| matches!(o.work, lower::Work::Experts(_))) else { continue };
            let at = first + experts;
            let (mut before, mut n) = (0.0, 0);
            while let Some(us) = self.median(l, spans, edges, at..at + 1, n + 1)?.filter(|_| n < program::Size::of(&l.ops[at], spans).map_or(0, |z| z.nodes)) {
                n += 1;
                text += &format!("{what} experts\t{n}\t{us:.1}\t{:+.1}\n", us - before);
                before = us;
            }
            let mut after = 0.0;
            for from in unfit.into_iter().chain([at]).rev() {
                if let Some(us) = self.median(l, spans, edges, from..at + 1, usize::MAX)? {
                    text += &format!("{what} to the experts\t{}\t{us:.1}\t{:+.1}\n", l.ops[from].node, us - after);
                    after = us;
                }
            }
        }
        Ok(text)
    }

    fn session(&mut self) -> &mut DagSession {
        self.session.as_mut().expect("an open engine has a session")
    }

    fn load(&mut self, o: &Options, t0: Instant) -> Result<()> {
        let p = &self.model.plan;
        // The arena: every persistent buffer by name, then the prompt scratch.
        // Whole cache lines each, as the plan counts them, so a buffer is cleared by whole lines.
        let mut arena = Arena::hbm(self.hbm.address(), self.hbm.bytes()).map_err(s)?;
        let mut take = |bytes: u64| arena.persistent(bind::up(bytes)?, bind::ALIGN).map_err(s);
        for (name, &bytes) in &p.buffers {
            self.bufs.insert(name.clone(), take(bytes)?);
        }
        // The prompt tile's rows (the plan counts them with the activations).
        self.rows = Rows::carve(&self.model.d, p.tile, &mut take)?;
        self.scratch = arena.persistent(p.scratch.max(bind::ALIGN), bind::ALIGN).map_err(s)?;
        if self.verbose {
            eprintln!(
                "[ik2-direct] plan at {} positions, {}-row prompt tiles: weights {} K/V {} rings {} activations {} scratch {} code {} (arena {} bytes)",
                p.max_ctx, p.tile, p.weights, p.kv, p.rings, p.acts, p.scratch, p.code, self.hbm.bytes()
            );
        }
        self.owner.live.set_phase("loading", "uploading Inkling 2 weights");
        let t_up = Instant::now();
        let store = checkpoint(&o.model_dir)?;
        let source = packer::StSource::new(&store);
        let (bufs, model, scratch, buffers) = (&self.bufs, &self.model, self.scratch, [self.hbm]);
        let (session, owner) = (self.session.as_mut().expect("an open engine has a session"), &self.owner);
        let mut w = Card { session: &mut *session, buffers: &buffers, lease: Some(&owner.lease), live: &owner.live }
            .load(|link| {
                link.pool(|pool| {
                    Ok(weights(&source, model, &mut |name, data, layout| {
                        let dst = bufs[name].subspan(0, data.len() as u64).map_err(s)?;
                        match layout {
                            None => pool.copy(name, dst, data).map_err(s),
                            Some([n, k]) => pool.pack_kn(name, dst, data, Bank { k: k as usize, n: n as usize, count: 1, code: 2 }, |_| Ok(())).map_err(s),
                        }
                    })?)
                })
            })
            .map_err(s)?;
        for layer in 0..model.d.n_layers {
            let (l, data) = experts(&source, model, layer)?;
            w.expert(&data);
            let mut names = bufs.clone();
            let mut places = vec![];
            for (b, at) in banks::sources(&l)? {
                let dst = scratch.subspan(at, b.bytes).map_err(s)?;
                names.insert(b.name.clone(), dst);
                places.push((b.name.as_str(), dst));
            }
            let card = Card { session: &mut *session, buffers: &buffers, lease: Some(&owner.lease), live: &owner.live };
            let sent = card.load(|link| {
                link.pool(|pool| places.into_iter().zip(data).try_for_each(|((name, dst), data)| pool.copy(name, dst, data)))
            });
            sent.map_err(s)?;
            let made = prepare(session, &self.kernels, &mut self.routes, &l, &names, scratch, "expert banks")?;
            let ran = run(session, &made.programs.iter().collect::<Vec<_>>(), "expert banks");
            ran.and(made.release(session))?;
        }
        self.dtypes = w.dtypes;
        if self.verbose {
            eprintln!(
                "[ik2-direct] uploaded {} weights, {:.2} GiB, in {:.2} s ({} stored as [K, N])",
                w.count,
                w.bytes as f64 / (1u64 << 30) as f64,
                t_up.elapsed().as_secs_f64(),
                w.transposed
            );
        }
        // Every other buffer starts at zero: K/V caches, rings, histories and the step's tensors.
        self.owner.live.set_phase("loading", "zeroing Inkling 2 state");
        let t_zero = Instant::now();
        let r = &self.rows;
        let zero: Vec<Span> = p
            .buffers
            .keys()
            .filter(|n| !is_weight_name(n))
            .map(|n| self.bufs[n])
            .chain(r.all())
            .collect();
        let zeroed: u64 = zero.iter().map(|z| z.bytes()).sum::<u64>() + self.scratch.bytes();
        let scratch = self.scratch;
        self.owner.lease.before_program().map_err(s)?;
        let sram = self.session().alloc_sram_aligned(ZERO_BYTES, CACHE_LINE).map_err(s)?;
        zero_spans(self.session(), sram, zero.into_iter().chain([scratch])).map_err(|e| format!("zero state: {e}"))?;
        if self.verbose {
            eprintln!(
                "[ik2-direct] zeroed {:.2} GiB in {:.2} s; load {:.2} s",
                zeroed as f64 / (1u64 << 30) as f64,
                t_zero.elapsed().as_secs_f64(),
                t0.elapsed().as_secs_f64()
            );
        }
        self.owner.live.set_phase("loading", "preparing Inkling 2 Direct programs");
        self.ensure(1)?;
        self.owner.live.set_phase("idle", "");
        Ok(())
    }

    /// The bucket a step at position `pos` runs in.
    pub(crate) fn bucket(&self, pos: u64) -> u64 {
        step_bucket((pos + 1).div_ceil(self.model.d.chunk), self.max_chunks)
    }

    /// Prepares the step's programs for `bucket` context chunks (once).
    fn ensure(&mut self, bucket: u64) -> Result<()> {
        if self.steps.contains_key(&bucket) {
            return Ok(());
        }
        let t = Instant::now();
        let g = try_build_step_graph(&self.model.d, self.model.plan.max_ctx, bucket, 1, &[])?;
        let l: Lowered = plan::step_lower(&g)?;
        let what = format!("Inkling 2 step ({bucket} chunks)");
        // Each failed attempt lowers the whole step again, so the room made doubles every time.
        let mut release = 1;
        let step = loop {
            let session = self.session.as_mut().expect("an open engine has a session");
            match prepare(session, &self.kernels, &mut self.routes, &l, &self.bufs, self.scratch, &what) {
                Ok(step) => break step,
                // Prompt programs make room for a step: the prompt is over when one is needed.
                Err(e) if no_room(&e) && !self.prompt.is_empty() => {
                    for _ in 0..release {
                        self.evict(&[], 0, 0)?;
                    }
                    release *= 2;
                }
                // Then the step programs of other buckets: a longer context leaves them behind.
                Err(e) if no_room(&e) && !self.steps.is_empty() => {
                    let session = self.session.as_mut().expect("an open engine has a session");
                    for (_, old) in std::mem::take(&mut self.steps) {
                        old.release(session)?;
                    }
                }
                Err(e) => return Err(e),
            }
        };
        let session = self.session.as_ref().expect("an open engine has a session");
        if self.verbose {
            eprintln!(
                "[ik2-direct] step at {bucket} chunks: {} operations, {} nodes in {} programs, prepared in {:.0} ms ({} command pages free)",
                l.ops.len(),
                step.nodes,
                step.programs.len(),
                t.elapsed().as_secs_f64() * 1e3,
                session.free_command_pages()
            );
        }
        self.steps.insert(bucket, step);
        self.prepare_time += t.elapsed();
        Ok(())
    }

    /// Prepares the programs of one prompt graph use (once; a key names the graph and its
    /// binding). Some: the command arena has no room for them now, and why.
    fn ensure_prompt(&mut self, key: PromptKey) -> Result<Option<String>> {
        if self.prompt.contains_key(&key) {
            return Ok(None);
        }
        let session = self.session.as_mut().expect("an open engine has a session");
        // A key prepared before tells its size: no attempt that must fail.
        let free = session.free_command_pages();
        if let Some(n) = self.pages.get(&key).filter(|&&n| n > free) {
            return Ok(Some(format!("it takes {n} command pages, {free} are free")));
        }
        let t = Instant::now();
        let d = &self.model.d;
        let (l, what) = prompt_graph(d, self.model.plan.max_ctx, key)?;
        let names = prompt_names(&self.rows, &self.bufs, d, key, &l)?;
        let what = format!("Inkling 2 prompt {what}");
        let made = prepare(session, &self.kernels, &mut self.routes, &l, &names, self.scratch, &what);
        self.prepare_time += t.elapsed();
        match made {
            Ok(step) => {
                self.prepares += 1;
                self.pages.insert(key, step.pages());
                self.prompt.insert(key, step);
                Ok(None)
            }
            Err(e) if no_room(&e) => Ok(Some(e)),
            Err(e) => Err(e),
        }
    }

    /// Releases one prepared prompt graph use to make room for `keys[next]` ([`prompt::victim`]);
    /// `false` when only programs that must run first are left.
    fn evict(&mut self, keys: &[PromptKey], ran: usize, next: usize) -> Result<bool> {
        let Some(key) = prompt::victim(&self.prompt.keys().copied().collect::<Vec<_>>(), keys, ran, next) else {
            return Ok(false);
        };
        let old = self.prompt.remove(&key).expect("a victim is prepared");
        let session = self.session.as_mut().expect("an open engine has a session");
        old.release(session)?;
        Ok(true)
    }

    /// Runs the prompt graph uses `keys` in order. What does not fit the command arena together
    /// runs in parts: a part that is done makes room for the next.
    // TODO(rusty-bends-overhaul): every key runs exactly once, in order, and none is released
    // between its preparation and its run.
    fn run_prompt(&mut self, keys: &[PromptKey], what: &str) -> Result<()> {
        let mut ran = 0;
        for i in 0..keys.len() {
            while let Some(why) = self.ensure_prompt(keys[i])? {
                if self.evict(keys, ran, i)? {
                    continue;
                }
                if ran == i {
                    return Err(format!("{what}: {:?} alone does not fit the command arena: {why}", keys[i]));
                }
                self.run_part(&keys[ran..i], what)?;
                ran = i;
            }
        }
        self.run_part(&keys[ran..], what)
    }

    fn run_part(&mut self, keys: &[PromptKey], what: &str) -> Result<()> {
        self.owner.lease.before_program().map_err(s)?;
        let session = self.session.as_mut().expect("an open engine has a session");
        let mut seq: Vec<&Ready> = Vec::new();
        for k in keys {
            seq.extend(&self.prompt.get(k).ok_or_else(|| format!("{what}: {k:?} is not prepared"))?.programs);
        }
        run(session, &seq, "ik2 prompt tile").map_err(|e| format!("{what}: {e}"))
    }

    /// Reads `ids` from position 0 in prompt tiles and returns the arg-max after the last one,
    /// reporting the positions done after every tile.
    pub(crate) fn prefill(&mut self, ids: &[i32]) -> Result<i32> {
        let mut pos = 0;
        loop {
            let (next, token) = self.prefill_tile(ids, pos)?;
            self.owner.live.prefill_progress(next);
            if let Some(token) = token {
                return Ok(token);
            }
            pos = next;
        }
    }

    /// Reads the prompt tile of `ids` that starts at `pos` (the positions before it are read):
    /// returns the position after it and, after the last tile, the arg-max of the last row.
    // TODO(rusty-bends-overhaul): pos < next <= ids.len() <= max_ctx, and the token is returned
    // iff next == ids.len().
    pub(crate) fn prefill_tile(&mut self, ids: &[i32], pos: u64) -> Result<(u64, Option<i32>)> {
        let len = ids.len() as u64;
        if len == 0 || len > self.model.plan.max_ctx || pos >= len {
            return Err(format!(
                "a prompt of {len} tokens from position {pos} does not fit the context of {}",
                self.model.plan.max_ctx
            ));
        }
        let (tile, n_apps) = (self.model.plan.tile, self.model.d.n_apps);
        let max_ctx = self.model.plan.max_ctx;
        let widest = plan::tile_rows(&self.model.d, tile, max_ctx, pos, &|end| self.bucket(end - 1));
        let (tv, t) = plan::tile_at(len - pos, widest, max_ctx - pos);
        let nch = self.bucket(pos + t - 1);
        let last = pos + tv >= len;
        let mut keys = vec![PromptKey::Embed(t)];
        for a in 0..n_apps {
            let nkey = if self.model.d.apps[a].sliding { 0 } else { nch };
            keys.push(PromptKey::App(a, t, nkey));
        }
        if last {
            keys.push(PromptKey::Final(t));
            keys.push(PromptKey::Head(ik_tile_last_row(tv)));
        }
        let mut tile_ids = vec![0u8; 4 * t as usize];
        for (k, id) in ids[pos as usize..(pos + tv) as usize].iter().enumerate() {
            tile_ids[4 * k..4 * k + 4].copy_from_slice(&id.to_le_bytes());
        }
        let (hbm, base) = (self.hbm, self.hbm.address());
        let (ids_at, cursor_at) = (self.rows.ids.address() - base, self.rows.cursor.address() - base);
        let session = self.session.as_mut().expect("an open engine has a session");
        session.upload_range(hbm, ids_at, &tile_ids).map_err(|e| format!("write tile ids: {e}"))?;
        session
            .upload_range(hbm, cursor_at, &i32::try_from(pos).map_err(s)?.to_le_bytes())
            .map_err(|e| format!("write tile cursor: {e}"))?;
        self.last_logits = None;
        self.run_prompt(&keys, &format!("prompt tile at {pos}"))?;
        self.last_keys.clone_from(&keys);
        if !last {
            return Ok((pos + tv, None));
        }
        self.last_logits = keys.last().and_then(|k| self.prompt[k].logits);
        self.last_row = ik_tile_last_row(tv);
        let out = self.download(plan::READOUT, 4)?;
        Ok((len, Some(i32::from_le_bytes(out[..4].try_into().map_err(s)?))))
    }

    /// The logits row the last step or last prompt tile left, soft-capped as the sampled readout
    /// sees it with the card's arg-max still its top, one entry per vocabulary token: the tokens the model cannot emit hold the most
    /// negative finite BF16, as the card's sampler masks them. A row with a NaN or an infinity is
    /// refused.
    // TODO(rusty-bends-overhaul): the row has exactly spec.vocab entries and no token at or past
    // vocab_out can win a pick.
    pub(crate) fn logits_row(&mut self) -> Result<Vec<u16>> {
        let span = self.last_logits.ok_or("no logits row to read")?;
        let bytes = 2 * self.model.d.vocab_out;
        if span.bytes() < bytes {
            return Err(format!("logits of {} bytes hold no row of {bytes}", span.bytes()));
        }
        let (hbm, off) = (self.hbm, span.address() - self.hbm.address());
        let raw = self.session().download_range(hbm, off, bytes).map_err(|e| format!("read logits: {e}"))?;
        let mut row: Vec<u16> = raw.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect();
        if !crate::logit_row::finite(&row) {
            return Err("nonfinite logit row".into());
        }
        crate::engine::graph_shared::softcap_bf16_keeping_top(&mut row, self.model.d.logit_softcap);
        row.resize(row.len().max(self.model.spec.vocab as usize), MASKED);
        Ok(row)
    }

    fn upload(&mut self, name: &str, bytes: &[u8]) -> Result<()> {
        let span = *self.bufs.get(name).ok_or_else(|| format!("no step buffer {name}"))?;
        let (hbm, off) = (self.hbm, span.address() - self.hbm.address());
        self.session().upload_range(hbm, off, bytes).map_err(|e| format!("write {name}: {e}"))
    }

    fn download(&mut self, name: &str, bytes: u64) -> Result<Vec<u8>> {
        let span = *self.bufs.get(name).ok_or_else(|| format!("no step buffer {name}"))?;
        let (hbm, off) = (self.hbm, span.address() - self.hbm.address());
        let out = self.session().download_range(hbm, off, bytes.min(span.bytes())).map_err(|e| format!("read {name}: {e}"))?;
        Ok(out)
    }

    /// One decode step: `tok` at position `pos`; returns the arg-max of the next position.
    pub(crate) fn step(&mut self, tok: i32, pos: u64) -> Result<i32> {
        if pos >= self.model.plan.max_ctx {
            return Err(format!("position {pos} is past the context of {}", self.model.plan.max_ctx));
        }
        let bucket = self.bucket(pos);
        self.ensure(bucket)?;
        self.upload("ids", &tok.to_le_bytes())?;
        self.upload("cursor", &i32::try_from(pos).map_err(s)?.to_le_bytes())?;
        self.owner.lease.before_program().map_err(s)?;
        let session = self.session.as_mut().expect("an open engine has a session");
        let step = &self.steps[&bucket];
        let seq: Vec<&Ready> = step.programs.iter().collect();
        self.last_logits = None;
        run(session, &seq, "ik2 step").map_err(|e| format!("step at {pos}: {e}"))?;
        self.last_logits = step.logits;
        let out = self.download(plan::READOUT, 4)?;
        Ok(i32::from_le_bytes(out[..4].try_into().map_err(s)?))
    }

    /// After a prompt, row `row` of every prompt row buffer and the head's logits, summarised
    /// (NaNs, infinities, zeros, largest magnitude): which buffer first goes wrong.
    pub(crate) fn prompt_stats(&mut self) -> Result<Vec<String>> {
        let row = self.last_row;
        let hid = self.model.d.hid;
        let mut spans: Vec<(String, Span)> =
            self.rows.src.iter().enumerate().map(|(i, &sp)| (format!("source row buffer {i}"), sp)).collect();
        spans.push(("final rows".into(), self.rows.fin));
        let session = self.session();
        let (free, total) = (session.free_command_pages(), session.total_command_pages());
        let mut out = vec![format!(
            "prompt programs: {} prepared {} times, {} command pages in all, {free} of {total} free",
            self.pages.len(),
            self.prepares,
            self.pages.values().sum::<usize>(),
        )];
        for (name, sp) in spans {
            let at = sp.subspan(row * 2 * hid, 2 * hid).map_err(s)?;
            let (hbm, off) = (self.hbm, at.address() - self.hbm.address());
            let raw = self.session().download_range(hbm, off, 2 * hid).map_err(s)?;
            out.push(format!("{name} row {row}: {}", summary(&raw)));
        }
        if let Some(sp) = self.last_logits {
            let (hbm, off) = (self.hbm, sp.address() - self.hbm.address());
            let n = 2 * self.model.d.vocab_out;
            let raw = self.session().download_range(hbm, off, n).map_err(s)?;
            out.push(format!("head logits: {}", summary(&raw)));
        }
        Ok(out)
    }

    /// Writes every non-weight buffer of the step (the head of a K/V cache, ring or history) to
    /// `dir/<name>.bin`, as the graph-compiler path's `GAUDIUM_IK_DUMP` does.
    pub(crate) fn dump(&mut self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        // In the order the step first touches them, so the first file that differs from a
        // reference names the first operation that went wrong.
        let names: Vec<(String, String, u64)> = self
            .dtypes
            .iter()
            .filter(|(n, _)| !is_weight_name(n))
            .map(|(n, t)| {
                let b = self.model.plan.buffers.get(n).copied().unwrap_or(0);
                let state = crate::engine::inkling2::is_kv_name(n) || crate::engine::inkling2::is_hist_name(n);
                (n.clone(), t.clone(), if state { b.min(64 << 20) } else { b })
            })
            .collect();
        let mut manifest = String::new();
        for (name, dtype, bytes) in names {
            let data = self.download(&name, bytes)?;
            std::fs::write(dir.join(format!("{name}.bin")), data).map_err(|e| format!("write dump {name}: {e}"))?;
            manifest += &format!("{name}\t{dtype}\n");
        }
        // The element type of each file, for tools/dump_compare.py.
        std::fs::write(dir.join("dtypes.tsv"), manifest).map_err(|e| format!("write dump manifest: {e}"))
    }

    /// Releases every program, drains and closes the session.
    pub(crate) fn close(&mut self) -> Result<()> {
        let Some(mut session) = self.session.take() else { return Ok(()) };
        let mut first = None;
        for (_, step) in std::mem::take(&mut self.steps).into_iter().chain(std::mem::take(&mut self.prompt).into_iter().map(|(_, v)| (0, v))) {
            if let Err(e) = step.release(&mut session) {
                first.get_or_insert(e);
            }
        }
        if let Err(e) = session.close() {
            first.get_or_insert(e.to_string());
        }
        self.owner.live.set_phase("idle", "closed");
        first.map_or(Ok(()), Err)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if let Err(e) = self.close() {
            eprintln!("[ik2-direct] close: {e}");
        }
    }
}


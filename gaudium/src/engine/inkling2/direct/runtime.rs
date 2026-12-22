//! The device side of a Direct Inkling 2 load: one stock SCAL session that owns the card, every
//! buffer of the plan in one arena, the decode step's programs per context bucket, and one step.
//!
//! Load order: the model and its plan on the host (a context that does not fit is refused here,
//! before the card), the card lease and the live record, the session, the kernel texts, the
//! weights from the mapped checkpoint, then every buffer that is not a weight zeroed (a masked key
//! must be a finite number). A step writes its token and position, runs its programs as one
//! drained sequence and reads the arg-max token back.

use super::{
    bind, kernels,
    lower::{self, Lowered},
    plan::{self, Plan},
    program,
};
use crate::engine::direct_abi::{TableKernels, TableTexts};
use crate::engine::direct_load::{load_h6, upload_chunked, zero_spans, ZERO_TILE};
use crate::engine::direct_trace;
use crate::engine::inkling2::{
    inkling2_routed_ok, is_weight_name, packer::{self, IkSource}, read_model_limits, step_bucket, try_build_step_graph, IkDims,
    IK_CHUNK,
};
use crate::engine::qwen4::direct::device::{Exclusive, Lease};
use crate::live_report::LiveReporter;
use crate::model_spec::{ModelFamily, ModelSpec};
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    packets::dag::Operation,
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    tpc::{Coefficients, H6_VERSION},
};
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
    /// Positions of the context (a multiple of 4,096, at most the model's limit).
    pub max_ctx: u64,
    /// Device bytes the load may reserve (arena, the SDK's pools and headroom).
    pub hbm_budget: u64,
    pub verbose: bool,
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
    let mut d = IkDims::from_spec(&spec, plan::MAX_TILE)?.with_routed(true, fmts);
    if let Some(n) = std::env::var("GAUDIUM_IK_APPS").ok().and_then(|v| v.parse::<usize>().ok()) {
        d.n_apps = n.clamp(1, d.apps.len());
    }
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

/// Packs every weight the widest step names from the checkpoint, in the layout the step reads
/// (a weight a BF16 product reads as `[K, N]` transposed), checks its size against the plan and
/// hands it to `put`. No device: `--plan-only` runs it alone.
pub(crate) fn weights(model_dir: &Path, m: &Model, put: &mut dyn FnMut(&str, &[u8]) -> Result<()>) -> Result<Weights> {
    let p = &m.plan;
    let widest = try_build_step_graph(&m.d, p.max_ctx, p.max_ctx / IK_CHUNK, 1, &[])?;
    let lw = lower::lower(&widest)?;
    let mut dtypes = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for op in &lw.ops {
        for v in op.inputs.iter().chain(&op.outputs) {
            if seen.insert(v.buffer) {
                dtypes.push((lw.buffers[v.buffer].name.clone(), format!("{:?}", v.dtype)));
            }
        }
    }
    let store = crate::safetensors::SafetensorsStore::open(model_dir).map_err(|e| format!("open safetensors: {e}"))?;
    let source = packer::StSource::new(&store);
    let packer = packer::IkPacker::new(&source, &m.d, p.max_ctx);
    let mut w = Weights { count: 0, bytes: 0, transposed: lw.transposed.len(), dtypes };
    for (name, &want) in p.buffers.iter().filter(|(n, _)| is_weight_name(n)) {
        let data = packer.pack(name)?;
        if data.len() as u64 != want {
            return Err(format!("weight {name}: packed {} bytes, the graph's tensor has {want}", data.len()));
        }
        match lw.transposed.get(name) {
            Some(&(n, k)) => put(name, &lower::transpose_bf16(&data, n, k)?)?,
            None => put(name, &data[..])?,
        }
        w.count += 1;
        w.bytes += want;
    }
    Ok(w)
}

/// The step at one context bucket: its lowered graph, bound, and its programs.
struct Step {
    programs: Vec<PreparedDag>,
    nodes: usize,
}

/// A loaded Direct Inkling 2 model on the card.
pub(crate) struct Engine {
    pub model: Model,
    session: Option<DagSession>,
    kernels: TableKernels<'static>,
    hbm: ResidentBuffer,
    /// Every persistent buffer of the plan by name.
    bufs: BTreeMap<String, Span>,
    /// The prompt graphs' scratch area.
    scratch: Span,
    /// Every step buffer with its element type in step order, for the dump's manifest.
    dtypes: Vec<(String, String)>,
    steps: BTreeMap<u64, Step>,
    max_chunks: u64,
    pub live: LiveReporter,
    lease: Lease,
    _exclusive: Exclusive,
    verbose: bool,
}

/// Bytes of one transfer while zeroing (the SDK's SRAM zero tile).
const ZERO_BYTES: u64 = ZERO_TILE;

impl Engine {
    /// Opens the card and loads `model`. The session is drained and closed on every failure.
    pub(crate) fn open(o: &Options, model: Model) -> Result<Self> {
        let t0 = Instant::now();
        let h6 = load_h6(&o.h6).map_err(s)?;
        let coefficients = Coefficients::verify(H6_VERSION, &h6).map_err(s)?;
        // The kernel texts live as long as the process: the staged handles borrow them.
        let texts: &'static TableTexts = Box::leak(Box::new(TableTexts::load(&kernels::DEFS, &o.kernels_dir).map_err(s)?));
        let total = model.plan.total()?;
        let config = crate::engine::direct_owner::stock_config(total)?;
        let (exclusive, lease) = Lease::acquire().map_err(s)?;
        let live = LiveReporter::for_active_device(&o.model_dir);
        live.set_phase("loading", "opening Direct Inkling 2");
        let mut session = DagSession::open_stock_sram(config).map_err(|e| format!("open Direct SCAL: {e}"))?;
        let loaded = (|| -> Result<(TableKernels<'static>, ResidentBuffer)> {
            lease.verify().map_err(s)?;
            if std::fs::read_to_string("/proc/self/maps").map_err(s)?.contains("libSynapse.so") {
                return Err("Direct Inkling 2 needs a process without the graph-compiler runtime".into());
            }
            session.set_completion_spin_limit(Duration::from_millis(10)).map_err(s)?;
            direct_trace::configure_sob_audit(&mut session).map_err(s)?;
            lease.before_program().map_err(s)?;
            session.install_h6(&coefficients).map_err(s)?;
            let kernels = texts.stage(&mut session).map_err(s)?;
            let hbm = session.alloc_hbm_aligned(total - model.plan.code, 4096).map_err(s)?;
            Ok((kernels, hbm))
        })();
        let (kernels, hbm) = match loaded {
            Ok(v) => v,
            Err(e) => {
                let _ = session.close();
                return Err(e);
            }
        };
        let mut e = Engine {
            max_chunks: model.plan.max_ctx / IK_CHUNK,
            model,
            session: Some(session),
            kernels,
            hbm,
            bufs: BTreeMap::new(),
            scratch: hbm.span(),
            dtypes: Vec::new(),
            steps: BTreeMap::new(),
            live,
            lease,
            _exclusive: exclusive,
            verbose: o.verbose,
        };
        match e.load(o, t0) {
            Ok(()) => Ok(e),
            Err(err) => {
                let _ = e.close();
                Err(err)
            }
        }
    }

    fn session(&mut self) -> &mut DagSession {
        self.session.as_mut().expect("an open engine has a session")
    }

    fn load(&mut self, o: &Options, t0: Instant) -> Result<()> {
        let p = &self.model.plan;
        self.live.set_hbm_bytes(p.weights, p.kv, p.rings, p.scratch, p.acts + p.code);
        // The arena: every persistent buffer by name, then the prompt scratch.
        let mut arena = Arena::hbm(self.hbm.address(), self.hbm.bytes()).map_err(s)?;
        for (name, &bytes) in &p.buffers {
            self.bufs.insert(name.clone(), arena.persistent(bytes, bind::ALIGN).map_err(s)?);
        }
        self.scratch = arena.persistent(p.scratch.max(bind::ALIGN), bind::ALIGN).map_err(s)?;
        if self.verbose {
            eprintln!(
                "[ik2-direct] plan at {} positions, {}-row prompt tiles: weights {} K/V {} rings {} activations {} scratch {} code {} (arena {} bytes)",
                p.max_ctx, p.tile, p.weights, p.kv, p.rings, p.acts, p.scratch, p.code, self.hbm.bytes()
            );
        }
        self.live.set_phase("loading", "uploading Inkling 2 weights");
        let t_up = Instant::now();
        let base = self.hbm.address();
        let (hbm, bufs) = (self.hbm, &self.bufs);
        let (session, lease) = (self.session.as_mut().expect("an open engine has a session"), &self.lease);
        let w = weights(&o.model_dir, &self.model, &mut |name, data| {
            lease.before_program().map_err(s)?;
            let dst = bufs[name].subspan(0, data.len() as u64).map_err(s)?;
            upload_chunked(session, hbm, base, dst, data).map_err(|e| format!("upload {name}: {e}"))
        })?;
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
        self.live.set_phase("loading", "zeroing Inkling 2 state");
        let t_zero = Instant::now();
        let zero: Vec<Span> = p.buffers.keys().filter(|n| !is_weight_name(n)).map(|n| self.bufs[n]).collect();
        let zeroed: u64 = zero.iter().map(|z| z.bytes()).sum::<u64>() + self.scratch.bytes();
        let scratch = self.scratch;
        self.lease.before_program().map_err(s)?;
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
        self.live.set_phase("loading", "preparing Inkling 2 Direct programs");
        self.ensure(1)?;
        self.live.set_phase("idle", "");
        Ok(())
    }

    /// The bucket a step at position `pos` runs in.
    pub(crate) fn bucket(&self, pos: u64) -> u64 {
        step_bucket((pos + 1).div_ceil(IK_CHUNK), self.max_chunks)
    }

    /// Prepares the step's programs for `bucket` context chunks (once).
    fn ensure(&mut self, bucket: u64) -> Result<()> {
        if self.steps.contains_key(&bucket) {
            return Ok(());
        }
        let t = Instant::now();
        let g = try_build_step_graph(&self.model.d, self.model.plan.max_ctx, bucket, 1, &[])?;
        let l: Lowered = lower::lower(&g)?;
        let spans = bind::spans(&l, &self.bufs, self.scratch)?;
        let edges = bind::edges(&l, &spans)?;
        let kernels = &self.kernels;
        let session = self.session.as_mut().expect("an open engine has a session");
        let mut step = Step { programs: Vec::new(), nodes: 0 };
        for (i, p) in program::programs(&l, &spans)?.into_iter().enumerate() {
            let what = format!("Inkling 2 step ({bucket} chunks) program {i}");
            let built = session.prepare_tiled_windows_reusing(&p.reuse, |b| {
                let nodes = program::nodes(&l, &spans, &edges, &p, &mut |op, call, t| {
                    kernels
                        .launch_tensors(b, call.kernel as usize, t, &call.scalars, call.space)
                        .map(Operation::Tpc)
                        .map_err(|e| format!("{}: {e}", op.node))
                })?;
                Ok(direct_trace::thin(direct_trace::edges(b, nodes, &p.reuse, &[], &what)?, direct_trace::skip()?))
            });
            let prog = match built {
                Ok(prog) => prog,
                Err(e) => {
                    for prog in step.programs.drain(..) {
                        let _ = session.release(prog);
                    }
                    return Err(format!("{what}: {e}"));
                }
            };
            if let Err(e) = session.verify_program(&prog) {
                let _ = session.release(prog);
                for prog in step.programs.drain(..) {
                    let _ = session.release(prog);
                }
                return Err(format!("{what}: {e}"));
            }
            step.nodes += p.nodes;
            step.programs.push(prog);
        }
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
        Ok(())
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
        self.lease.before_program().map_err(s)?;
        let session = self.session.as_mut().expect("an open engine has a session");
        let step = &self.steps[&bucket];
        let seq: Vec<&PreparedDag> = step.programs.iter().collect();
        direct_trace::run_marked(session, &seq, false, "ik2 step").map_err(|e| format!("step at {pos}: {e}"))?;
        let out = self.download("tokens", 4)?;
        Ok(i32::from_le_bytes(out[..4].try_into().map_err(s)?))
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
        for (_, step) in std::mem::take(&mut self.steps) {
            for prog in step.programs {
                if let Err(e) = session.release(prog) {
                    first.get_or_insert(e.to_string());
                }
            }
        }
        if let Err(e) = session.close() {
            first.get_or_insert(e.to_string());
        }
        self.live.set_phase("idle", "closed");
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

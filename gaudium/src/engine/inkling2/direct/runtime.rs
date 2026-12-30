//! The device side of a Direct Inkling 2 load: one SCAL session that routes experts and owns the card, every
//! buffer of the plan in one arena, the decode step's programs per context bucket, and one step.
//!
//! Load order: the model and its plan on the host (a context that does not fit is refused here,
//! before the card), the card lease and the live record, the session, the kernel texts, the
//! weights from the mapped checkpoint, then every buffer that is not a weight zeroed (a masked key
//! must be a finite number). A step writes its token and position, runs its programs as one
//! drained sequence and reads the arg-max token back.

use super::{
    banks, bind, draft, kernels,
    lower::{self, Lowered},
    plan::{self, Place, Plan},
    pages::{self, Part},
    program, taps,
};
use crate::engine::fp8_graph::WeightPrecision;
use crate::engine::direct_abi::{TableKernels, TableTexts, Texts};
use crate::engine::direct_experts::{pieces::{self, Staged}, reports::{self, Counters}, routes::{self, Routes, NO_WORDS}};
use crate::engine::direct_load::{
    check_stop,
    host::{check as check_direct_host, packing_stage},
    load_h6,
    packing::{load_threads, sending},
    zero_spans, Bank, Card, WeightFiles, ZERO_TILE,
};
use crate::engine::direct_steer::{self, AutoVerdict, SteerKernel, SteerPlan, SteerText, DOSE_CELL_BYTES};
use crate::engine::direct_row_list::{self, LIST_BYTES};
use crate::engine::direct_schedule::{StepFormat, StepLoad, StepOrder};
use crate::engine::direct_trace;
use crate::engine::direct_vit::{room::Room, DirectVit, Hold, Workspace};
use crate::engine::lane_media::Fault;
use super::pace::Pace;
use super::image::{CardVision, Images};
use super::prompt::{self, Programs, Slot};
use super::reuse;
use crate::engine::direct_state::{PromptState, Prompts};
use crate::engine::insight::direct::{lanes::{LaneEvent, LaneTaps, StepPlanes}, DirectPlan, OneLane, VerifiedArcs};
use crate::engine::inkling2::{
    build_embed_graph, build_final_graph, build_head_graph, ik_tile_last_row, inkling2_routed_ok,
    mtp::MtpGeom, packer::{self, IkSource}, read_model_limits, source_buffers_keep, step_bucket, try_build_app_graph,
    try_build_step_graph, IkDims, CURSOR_BYTES, IK_CHUNK,
};
use crate::engine::direct_lanes::LaneKeep;
use crate::engine::{direct_close::{all, both, Failed, Left}, direct_owner::Owner};
use crate::engine::direct_prefix::Kept;
use crate::engine::direct_refusal::{left_something, preparation_failed};
use crate::engine::shared::lease::Lease;
use crate::engine::shared::spec::{DraftBudget, StepTook};
use crate::hostmem::Stage;
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::decisions::mtp_ctx_seen;
use crate::vision::PreparedImage;
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    packets::dag::{Node, Operation},
    runtime::dag::{DagBinder, DagSession, PreparedDag, ResidentBuffer},
    tpc::{Coefficients, H6_VERSION},
};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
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
    /// Whether the load brings the checkpoint's block drafter.
    pub draft: bool,
    /// The lanes of the load, and what they keep of their prompts.
    pub lanes: usize,
    pub keep: LaneKeep,
    /// The probes the mind reader reads, and whether the worker's images hold the readers' own.
    pub probes: Option<PathBuf>,
    pub nic: bool,
    /// The images the load takes (`None`: text alone).
    pub images: Option<Images>,
    pub verbose: bool,
    /// Every tensor of a step keeps a buffer, for [`Engine::dump`].
    pub dump: bool,
    /// The queue ticket of the parent a served worker opens for (none: the process's own lease).
    pub parent: Option<u32>,
    /// Validated activation steering plan (`None` when `--steer` is not configured).
    pub steer: Option<SteerPlan>,
}

/// Whether the experts run on FP8 codes at `precision`. Every other matrix is BF16.
// TODO(proof #1217): a precision this engine does not run is refused, never replaced.
pub(super) fn fp8_experts(precision: WeightPrecision) -> Result<bool> {
    match precision {
        WeightPrecision::Auto | WeightPrecision::Bf16 => Ok(false),
        WeightPrecision::HybridMoeFp8 => Ok(true),
        WeightPrecision::Fp8 | WeightPrecision::Fp8All => Err("Inkling 2 Direct has no FP8 dense weights yet (#447): --precision hybrid-moe-fp8 runs the experts, which are most of the model, in FP8".into()),
        WeightPrecision::Lbf16 => Err("Inkling 2 Direct does not support --precision lbf16".into()),
    }
}

/// The model as Direct runs it, from the checkpoint alone (no device).
pub(crate) struct Model {
    pub spec: ModelSpec,
    pub d: IkDims,
    pub plan: Plan,
    /// The drafter's geometry in this load.
    pub drafter: Option<MtpGeom>,
    pub eos: Vec<i32>,
    /// What the step taps read, where a display was asked for ([`super::taps`]).
    pub taps: Option<DirectPlan>,
    /// Step rows retained for a requested capture.
    pub(super) capture: Option<crate::engine::insight::direct::decode_capture::Plan>,
    /// How the programs of the decode steps are launched: one row, a drafter's block and the rows that
    /// check it, and the steps lanes share.
    pub step_order: StepOrder,
    /// What that is for this load without the setting.
    pub step_default: StepOrder,
    /// The checkpoint and, where the load drafts, its drafter. The plan was made from these very mappings. The load
    /// takes them, copies from them and closes them (`None` from then on).
    pub files: Option<WeightFiles>,
}

/// Reads the checkpoint's description and plans the load; every refusal happens here, before the
/// card: a model Direct does not run yet, a context the model or the card cannot hold.
pub(crate) fn describe(o: &Options) -> Result<Model> {
    describe_tiled(o, false)
}

/// The same; `widest`: with the widest prompt tiles or not at all.
pub(super) fn describe_tiled(o: &Options, widest: bool) -> Result<Model> {
    if crate::gguf::looks_like_gguf(&o.model_dir) {
        return Err("Inkling 2 Direct: GGUF checkpoints are not supported yet (#783)".into());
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
    let mut files = WeightFiles::open(&o.model_dir, [])?;
    let source = packer::StSource::new(&files.model);
    let fmts = (0..spec.n_layers as usize).map(|l| source.expert_fmt(l)).collect::<Result<Vec<_>>>()?;
    let mut d = IkDims::from_spec(&spec, plan::MAX_TILE)?.with_routed(true, fmts).with_pieces().with_fp8_banks(spec.fp8_moe_experts);
    d.pieces().map_err(|e| format!("Inkling 2 Direct: {e}"))?;
    if let Some(n) = std::env::var("GAUDIUM_IK_APPS").ok().and_then(|v| v.parse::<usize>().ok()) {
        d.n_apps = n.clamp(1, d.apps.len());
    }
    // (any width of tile that can; the plan names it)
    d.paged = if std::env::var("GAUDIUM_IK_PAGES").is_ok_and(|v| v == "0") { 0 } else { u64::MAX };
    if o.draft {
        let c = draft::of_checkpoint(&o.model_dir, &d)?;
        d = draft::with(d, c)?;
        files.drafters.push(draft::file(&o.model_dir)?);
    }
    let (taps, mut readers) = taps::plan(&d, o.max_ctx, o.lanes, o.probes.as_deref(), o.nic)?;
    let capture = taps::capture_plan(&d, o.lanes)?;
    if let Some(capture) = &capture {
        readers.capture.extend(capture.units());
    }
    readers.every = o.dump;
    let vision = match &o.images {
        Some(i) if i.dims.out != d.hid => return Err(format!("Inkling 2 Direct: the vision tower makes rows of {} values, the model reads {}", i.dims.out, d.hid)),
        Some(i) => DirectVit::hbm_parts(&i.tower, i.hold).map_err(|e| format!("Inkling 2 vision tower: {e}"))?,
        None => [0; 3],
    };
    let least = if widest { plan::MAX_TILE } else { plan::MIN_TILE };
    let steer_app = o.steer.as_ref().map(|s| s.layer);
    let plan = plan::fit_lanes_steered(&d, o.max_ctx, o.hbm_budget, o.lanes, o.keep, readers, vision, least, steer_app)?;
    (d.attend, d.paged) = (plan.attend, plan.paged);
    let drafter = draft::geom(&d, o.max_ctx, plan.tile)?;
    let (step_order, step_default) = StepOrder::of_load(StepLoad {
        format: match (d.fp8 || d.kv_fp8, d.fp8_banks) {
            (false, false) => StepFormat::Bf16,
            (false, true) => StepFormat::Fp8Experts,
            _ => StepFormat::Other,
        },
        plain: taps.is_none() && capture.is_none() && o.steer.is_none() && !o.dump,
        // (this engine opens one card)
        cards: 1,
        lanes: o.lanes,
        positions: plan.max_ctx,
    })?;
    Ok(Model { spec, d, plan, drafter, eos, taps, capture, step_order, step_default, files: Some(files) })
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

/// The weights [`weights`] makes in host memory, for [`packing_stage`]. What goes to the card as
/// the checkpoint stores it lies in mapped files and is not counted; every owned weight and its
/// transient packing scratch is.
// TODO(proof #1217): every non-bank weight that `weights()` allocates on the heap is
// counted here with at least its kept bytes and transient scratch.
pub(super) fn made_on_host(d: &IkDims, plan: &Plan) -> Vec<[u64; 2]> {
    let head_bytes = plan.buffers.get("W_head").copied().unwrap_or(0);
    let looped_span = d.apps.iter().filter(|a| a.looped && a.pass == 0).count() as u64;
    let mut all = Vec::new();
    for (name, &bytes) in plan
        .buffers
        .iter()
        .filter(|(n, _)| plan::class(d, n) == plan::Class::Weight && !banks::is_bank(n) && n.as_str() != plan::STEER_DIR)
    {
        if name.starts_with("mtw_") {
            // `mtw_fold` is computed on the card (`draft::fold`); every other drafter weight is
            // packed into a `Vec<u8>` while `packer.pack("W_head")` stays alive on the stack.
            if name == "mtw_fold" {
                continue;
            }
            let c = d.drafter.as_ref();
            let own_beside = match name.as_str() {
                "mtw_Wzf" | "mtw_Wsw" => c.map_or(0, |c| {
                    3u64.saturating_mul(c.rank)
                        .saturating_mul(2u64.saturating_mul(c.rank).saturating_add(2u64.saturating_mul(c.hid)))
                        .saturating_mul(2)
                }),
                "mtw_rope_hi" | "mtw_rope_lo" | "mtw_alpha" => bytes,
                "mtw_rnnb" => bytes.saturating_mul(2),
                "mtw_bf" => c.map_or(0, |c| c.hid.saturating_mul(6)),
                _ if name.ends_with("_Wkvc") || name.ends_with("_Wkv") => {
                    c.map_or(0, |c| 128u64.saturating_mul(c.nkv).saturating_mul(c.hid).saturating_mul(2))
                }
                _ => 0,
            };
            all.push([bytes, head_bytes.saturating_add(own_beside)]);
            continue;
        }
        match name.as_str() {
            // Mapped checkpoint slices (`Cow::Borrowed`): zero anonymous heap scratch.
            "embed" | "w_embed" | "w_final" => {}
            "W_head" | "ctl_fin" | "ctl_msg" | "ik_nvfp4_lut" => all.push([bytes, 0]),
            "tau" => all.push([bytes, bytes]),
            "q_fin" => all.push([bytes, bytes.saturating_mul(2)]),
            _ if name.starts_with('A') && name.ends_with("_ctl") => all.push([bytes, 0]),
            _ => {
                let parsed = name
                    .strip_prefix('L')
                    .and_then(|r| r.split_once('_'))
                    .and_then(|(i, w)| i.parse::<usize>().ok().map(|i| (i, w)));
                let Some((l, what)) = parsed else {
                    all.push([bytes, 0]);
                    continue;
                };
                let sliding = d.layer_sliding(l);
                match what {
                    "w_q" | "w_k" | "w_v" | "w_mlp" | "W_sink" | "W_o" | "W_router" => {}
                    "W_kx" if sliding => {}
                    "W_kx" | "W_qx" | "PROJ" => all.push([bytes, 0]),
                    "W_vx" => {
                        let beside = if sliding {
                            0
                        } else {
                            128u64.saturating_mul(d.nkv).saturating_mul(d.hid).saturating_mul(2)
                        };
                        all.push([bytes, beside]);
                    }
                    "qsc" | "rsc" | "rb" | "q_attn" | "q_mlp" => all.push([bytes, bytes.saturating_mul(2)]),
                    "q_msg" => all.push([
                        bytes,
                        bytes.saturating_mul(2).saturating_add(16u64.saturating_mul(looped_span).saturating_mul(d.hid)),
                    ]),
                    "kcw" | "vcw" | "acw" | "mcw" => all.push([bytes, bytes.saturating_mul(2)]),
                    _ if what.starts_with("W_gd_") => {
                        if d.rank_w != d.rank {
                            all.push([bytes, 0]);
                        }
                    }
                    _ if what.starts_with("W_gf_") => {
                        let beside = if d.fg_f32 && d.rank != d.rank_w {
                            2u64.saturating_mul(d.hid).saturating_mul(d.rank).saturating_mul(2)
                        } else {
                            0
                        };
                        all.push([bytes, beside]);
                    }
                    _ => all.push([bytes, 0]),
                }
            }
        }
    }
    all
}

/// The steps of a Direct Inkling 2 load that take host memory ([`Stage`]), in the order they run:
/// non-expert (and drafter) weight packing/upload, per-layer routed expert packing/upload, and the
/// on-card vision tower's kept host front-end and upload scratch.
// TODO(proof #1217): every stage of `Engine::load` that allocates anonymous host memory
// is represented in execution order, with `keeps` for long-lived host buffers and `scratch` for
// transient packing/upload buffers.
pub(super) fn host_steps(d: &IkDims, plan: &Plan, images: Option<&Images>, threads: usize) -> Result<Vec<Stage>> {
    let mut steps = vec![packing_stage(
        "packing and sending weights",
        made_on_host(d, plan),
        0,
        threads,
    )];
    let expert_bytes = (0..d.n_layers).try_fold(0u64, |most, layer| -> Result<u64> {
        let l = banks::graph(d, layer)?;
        let sum = banks::sources(&l)?.into_iter().try_fold(0u64, |acc, (b, _)| {
            acc.checked_add(b.bytes).ok_or_else(|| "expert host bytes overflow".to_string())
        })?;
        Ok(most.max(sum))
    })?;
    if expert_bytes > 0 {
        steps.push(Stage {
            what: "packing and sending routed experts",
            keeps: 0,
            scratch: expert_bytes.saturating_add(sending(threads)),
        });
    }
    if let Some(images) = images {
        steps.push(images.host_stage());
    }
    Ok(steps)
}

/// Refuses a load whose steps (plus any per-server request buffers in `requests`) need more host
/// or cgroup memory than this process can take now, before opening the card.
// TODO(proof #1217): every Direct Inkling 2 load checks host and cgroup memory with
// `direct_load::host::check` before acquiring a device lease or opening a SCAL session.
pub(super) fn check_host(model: &Model, images: Option<&Images>, requests: impl IntoIterator<Item = Stage>) -> Result<()> {
    let steps = host_steps(&model.d, &model.plan, images, load_threads())?;
    check_direct_host(&steps, requests)
}

/// Packs every weight the widest step names from the checkpoint, checks its size against the plan
/// and hands it to `put`, with the layout ([`lower::Lowered::transposed`]) of one that a BF16
/// product reads as `[K, N]`: `put` transposes it. The banks of the experts are not among them
/// ([`experts`]). No device: `--plan-only` runs it alone.
pub(crate) fn weights<'a>(
    files: &WeightFiles,
    source: &'a packer::StSource<'a>,
    m: &'a Model,
    put: &mut dyn FnMut(&str, Cow<'a, [u8]>, Option<[u64; 2]>) -> Result<()>,
) -> Result<Weights> {
    let p = &m.plan;
    let widest = try_build_step_graph(&m.d, p.max_ctx, plan::chunks(&m.d, p.max_ctx), 1, &[])?;
    let lw = plan::step_lower(&widest)?;
    let mut dtypes = Vec::new();
    let mut seen = BTreeSet::new();
    for op in &lw.ops {
        for v in op.inputs.iter().chain(&op.outputs) {
            if seen.insert(v.buffer) {
                dtypes.push((lw.buffers[v.buffer].name.clone(), format!("{:?}", v.dtype)));
            }
        }
    }
    let packer = packer::IkPacker::new(source, &m.d, p.max_ctx);
    let mut w = Weights { count: 0, bytes: 0, transposed: lw.transposed.len(), dtypes };
    let mut put = |name: &str, data: Cow<'a, [u8]>, want: u64| -> Result<()> {
        if data.len() as u64 != want {
            return Err(format!("weight {name}: packed {} bytes, the graph's tensor has {want}", data.len()));
        }
        put(name, data, lw.transposed.get(name).copied())?;
        w.count += 1;
        w.bytes += want;
        Ok(())
    };
    let named = p.buffers.iter().filter(|(n, _)| plan::class(&m.d, n) == plan::Class::Weight);
    let (own, drafter): (Vec<_>, Vec<_>) = named.partition(|(n, _)| !n.starts_with("mtw_"));
    for (name, &want) in own.into_iter().filter(|(n, _)| !banks::is_bank(n) && *n != plan::STEER_DIR) {
        put(name, packer.pack(name)?, want)?;
    }
    if let Some(g) = &m.drafter {
        let names: Vec<&str> = drafter.iter().map(|(n, _)| n.as_str()).collect();
        let file = files.drafters.first().ok_or("a load that drafts without the file of its drafter")?;
        draft::weights(file, g, &names, &packer.pack("W_head")?, &mut |name, data| put(name, Cow::Owned(data), p.buffers[name]))?;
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

/// Runs `seq` in order and checks what the matrix engine reports of each. The card is done with each program
/// before the next one is published, and with the last one on return. A failed one leaves a session that
/// launches nothing more. So the graphs of a load, which share one scratch, never work in it together,
/// whichever lane or prompt they belong to and wherever a request is cancelled.
// TODO(proof #1217): no program is published while another one of the load works.
fn run(session: &mut DagSession, seq: &[&Ready], what: &str) -> std::result::Result<(), Failed> {
    let dags: Vec<&PreparedDag> = seq.iter().map(|r| &r.dag).collect();
    let reports = direct_trace::run_reported(session, &dags, false, what)?;
    if reports.len() != seq.len() {
        return Err(format!("{} reports of {} programs", reports.len(), seq.len()).into());
    }
    seq.iter().zip(&reports).enumerate().try_for_each(|(i, (p, r))| {
        p.census.check(r.mme_patched, r.mme_skipped, r.mme_passthrough).map_err(|e| Failed::step_refused(format!("program {i}: {e}")))
    })
}

/// One use of a graph of the decode steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum StepKey {
    /// The step of one row over this many context chunks.
    One(u64),
    /// The same with the drafter's context of its row, for a request that may draft again.
    Kept(u64),
    /// The step of this many rows, the last token's and one for every draft it checks, and the drafter's
    /// context of them.
    Check(u64, u64),
    /// The drafter's block over this many context chunks, for a step of this many rows.
    Block(u64, u64),
    /// The blocks of the lanes of this set in one, for a step of this many rows of each.
    Blocks(u64, u64, u64),
    /// The step the lanes of this set share, over this many context chunks and rows of each.
    Lanes(u64, u64, u64),
    /// The context of this many rows a shared step left, from this one of all its rows on.
    Taps(u64, u64),
}

/// Command pages of the largest step, and more.
const LARGEST_STEP: usize = 4096;
/// Command pages of the programs a long prompt runs.
const PROMPT_PAGES: usize = 22_000;

/// A graph use, and the lane whose buffers it runs on.
type StepUse = (Option<Place>, StepKey);

impl StepKey {
    /// The key of the same step on other lanes: its programs are as large.
    fn shape(self) -> Self {
        match self {
            Self::Lanes(nch, rows, set) => Self::Lanes(nch, rows, (1 << set.count_ones()) - 1),
            Self::Blocks(nch, rows, set) => Self::Blocks(nch, rows, (1 << set.count_ones()) - 1),
            k => k,
        }
    }

    /// The context chunks it reads, how many lanes it serves and the rows of each, as
    /// [`plan::wanted_steps`] names them (`None`: a graph of the drafter).
    fn wanted(self) -> Option<(u64, usize, u64)> {
        match self {
            Self::One(nch) | Self::Kept(nch) => Some((nch, 1, 1)),
            Self::Check(nch, rows) => Some((nch, 1, rows)),
            Self::Lanes(nch, rows, set) => Some((nch, set.count_ones() as usize, rows)),
            Self::Block(..) | Self::Blocks(..) | Self::Taps(..) => None,
        }
    }
}

/// When programs that ran last at `used` count as run where they are kept for others to go first.
const KEPT: u64 = 1 << 62;

/// What holds command pages: the step of a use, or a prompt graph's.
#[derive(Clone, Copy, Debug)]
enum Held {
    Step(StepUse),
    Prompt(PromptKey),
}

/// One lane's part in a shared step.
#[derive(Clone, Copy, Debug)]
pub(super) struct Turn {
    pub lane: usize,
    /// Its last token, whose row is at position `pos`.
    pub tok: i32,
    pub pos: u64,
    /// Whether the drafter's block fills the rows behind it.
    pub drafts: bool,
    /// Whether the drafter's context follows, for a block to come.
    pub follow: bool,
    /// The row of the lane's last pass whose context the block starts from.
    pub markov: u64,
}

/// The lanes of a set, in order.
fn members(set: u64) -> impl Iterator<Item = usize> {
    (0..64).filter(move |j| set >> j & 1 == 1)
}

/// The programs of one use of a step graph.
struct Step {
    programs: Vec<Ready>,
    /// The route words of its programs, by their first byte.
    words: Vec<u64>,
    nodes: usize,
    /// When it ran last, by the count of the steps run.
    used: u64,
    /// Where the graph leaves its logits (an intermediate keeps its own bytes until the next run).
    logits: Option<Span>,
    /// The program that lists the rows of these, once a request asked for lists.
    lists: Option<PreparedDag>,
}

/// The logits a run left on the card.
struct LastRows {
    at: Span,
    /// The programs that wrote them.
    of: Held,
    /// The lists of all their rows, once read (`Some(None)`: there are none).
    lists: Option<Option<Vec<u8>>>,
}

/// One use of a prompt graph: the graph and where its tensors are bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum PromptKey {
    Embed(u64),
    /// Application, tile rows, context chunks (0: a sliding application reads none).
    App(usize, u64, u64),
    /// A part of a global application whose tile of these rows attends page by page.
    Part(usize, u64, Part),
    /// Activation steering projection after the steered application, over `t` rows.
    Steer(u64),
    Final(u64),
    /// The head over one row of the final rows.
    Head(u64),
    /// The drafter's context of the tile's rows.
    Context(u64),
}

/// A prompt tile's row buffers.
pub(super) struct Rows {
    src: Vec<Span>,
    /// The row buffer of every wiring source.
    buf_of_src: Vec<usize>,
    dummy: Vec<Span>,
    fin: Span,
    ids: Span,
    /// The tile's first position, and in the next line that of its second half.
    pub(super) cursor: Span,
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
            cursor: take(plan::CURSORS)?,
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
                Slot::Cursor => self.cursor.subspan(0, CURSOR_BYTES).map_err(s)?,
                Slot::SecondHalf => self.cursor.subspan(bind::ALIGN, CURSOR_BYTES).map_err(s)?,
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
pub(super) fn prompt_graph(d: &IkDims, drafter: Option<&MtpGeom>, max_ctx: u64, key: PromptKey) -> Result<(Lowered, String)> {
    let (g, what) = match key {
        PromptKey::Embed(t) => (build_embed_graph(d, t, &[]), format!("embed T={t}")),
        PromptKey::App(a, t, nch) => {
            if a >= d.n_apps {
                return Err(format!("no application {a}"));
            }
            (try_build_app_graph(d, prompt::kind(d, a), t, max_ctx, nch.max(1), &[])?, format!("application {a} T={t} C={nch}"))
        }
        PromptKey::Part(a, t, part) => {
            // (lowered for the whole context, so that every tile finds the parts at the same places)
            let all = plan::chunks(d, max_ctx);
            if a >= d.n_apps || d.apps[a].sliding || !d.pages(t, all) {
                return Err(format!("application {a} has no pages for {t} rows"));
            }
            let g = try_build_app_graph(d, prompt::kind(d, a), t, max_ctx, all, &[])?;
            let l = plan::prompt_lower(&g)?;
            let l = if let Part::Merge(nch) = part { pages::merging(l, nch)? } else { l };
            return Ok((l, format!("application {a} T={t} {part:?}")));
        }
        PromptKey::Steer(t) => return Ok((lower::prompt_steer(d.hid, t)?, format!("steer T={t}"))),
        PromptKey::Final(t) => (build_final_graph(d, t, &[]), format!("final mix T={t}")),
        PromptKey::Head(_) => (build_head_graph(d, &[]), "head".to_string()),
        PromptKey::Context(t) => return Ok((draft::context(drafter.ok_or("a load without a drafter")?, t)?, format!("drafter context T={t}"))),
    };
    Ok((plan::prompt_lower(&g)?, what))
}

/// Where a prompt graph use's persistent tensors live.
pub(super) fn prompt_names(
    rows: &Rows,
    bufs: &BTreeMap<String, Span>,
    d: &IkDims,
    drafter: Option<&MtpGeom>,
    steer_app: Option<usize>,
    key: PromptKey,
    l: &Lowered,
) -> Result<BTreeMap<String, Span>> {
    match key {
        PromptKey::Context(_) => {
            let g = drafter.ok_or("a load without a drafter")?;
            rows.names(l, bufs, &|n| Ok(draft::tile_slot(g, d, n)))
        }
        PromptKey::Embed(_) => rows.names(l, bufs, &|n| Ok(prompt::embed_slot(n))),
        PromptKey::App(a, ..) | PromptKey::Part(a, ..) => rows.names(l, bufs, &|n| {
            if steer_app == Some(a) && n == "A_out" {
                Ok(Slot::Named(plan::STEER_IN.to_string()))
            } else {
                prompt::slot(d, a, n)
            }
        }),
        PromptKey::Steer(_) => {
            let app = steer_app.ok_or("prompt steer without a steered application")?;
            rows.names(l, bufs, &|n| {
                Ok(if n == lower::STEER_OUT { Slot::Src(app + 1) } else { Slot::Named(n.to_string()) })
            })
        }
        PromptKey::Final(_) => rows.names(l, bufs, &|n| Ok(prompt::final_slot(d, n))),
        PromptKey::Head(row) => rows.names(l, bufs, &|n| Ok(prompt::head_slot(n, row))),
    }
}

impl LastRows {
    fn of(of: Held, step: &Step) -> Option<Self> {
        step.logits.map(|at| Self { at, of, lists: None })
    }
}

impl Step {
    /// Everything it has in the command pages.
    fn dags(&self) -> impl Iterator<Item = &PreparedDag> {
        self.programs.iter().map(|p| &p.dag).chain(&self.lists)
    }

    /// Command pages of its programs.
    fn pages(&self) -> usize {
        self.programs.iter().map(|p| p.dag.command_pages()).sum()
    }

    /// Releases its programs.
    fn release(self, session: &mut DagSession, routes: &mut Routes) -> Result<()> {
        let programs = self.programs.into_iter().map(|p| p.dag).chain(self.lists);
        let released = all(programs.map(|p| session.release(p)));
        self.words.into_iter().fold(released, |done, at| both(done, routes.release(session, at))).map_err(s)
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
            program::Launch::Steer { spans, hid, rows_per_slot, slots } => {
                let k = kernels.steer.as_ref().ok_or_else(|| format!("{}: steering kernel is not staged", op.node))?;
                return k.launch(b, spans, hid, rows_per_slot, slots).map_err(|e| format!("{}: {e}", op.node));
            }
        }
        .map_err(|e| format!("{}: {e}", op.node))
    }
}

/// The staged programs of the graphs' table, the expert passes, and (when `--steer` is configured)
/// the shared activation steering kernel.
struct Kernels {
    table: TableKernels<'static>,
    experts: Staged<'static>,
    steer: Option<SteerKernel<'static>>,
    lists: TableKernels<'static>,
}

/// Device-side steering state held only when `--steer` is configured at load.
struct SteerState {
    plan: SteerPlan,
    /// Last doses written to `steer_dose` (`f32::NAN` after a failed upload).
    written: Vec<f32>,
    verify: bool,
    verified_steps: u64,
}

/// The nodes of a program in the order they are launched in: those of a step (`step_order`) in the
/// load's order, any other as listed. A Rapid candidate starts from there.
fn issued(nodes: Vec<Node>, step_order: Option<StepOrder>) -> Result<Vec<Node>> {
    let nodes = step_order.unwrap_or(StepOrder::Listed).issue(nodes)?;
    #[cfg(feature = "rapid-family")]
    if step_order.is_some() == (crate::engine::rapid_family::rows() == 1) {
        return crate::engine::rapid_family::issue(nodes);
    }
    Ok(nodes)
}

/// Whether programs were `released` for one that found no room (`why`). A release that failed is told behind
/// that, as a rollback that failed is: the room was not made, and nothing says that a smaller load would do.
fn room_made(why: &str, released: Result<bool>) -> Result<bool> {
    released.map_err(|e| preparation_failed(why, Err(e)).to_string())
}

// TODO(proof #1217): a partially prepared step is returned only after successful preparation;
// otherwise rollback is attempted once and its failure prevents a capacity retry.
fn finish_preparation<T>(built: Result<()>, step: T, undo: impl FnOnce(T) -> Result<()>) -> Result<T> {
    match built {
        Ok(()) => Ok(step),
        Err(e) => Err(preparation_failed(e, undo(step)).to_string()),
    }
}

/// The program of a group of [`pages`], whose scores and probabilities take turns in `sram`.
fn prepare_pages(session: &mut DagSession, kernels: &Kernels, pieces: Vec<pages::Piece>, edges: Vec<(usize, usize)>, sram: Span) -> Result<Ready> {
    let tiles = |p: &pages::Piece| if let pages::Piece::Scores(o) | pages::Piece::Values(o) = p { lower::tiles(o) } else { 0 };
    let census = program::Census { plain: pieces.iter().map(tiles).sum(), passes: None };
    let dag = session.prepare_tiled_windows_reusing(&[sram], |b| {
        let mut nodes = Vec::with_capacity(pieces.len());
        for piece in pieces {
            let op = match piece {
                pages::Piece::Scores(op) | pages::Piece::Values(op) => op,
                pages::Piece::Softmax(call, t) => Operation::Tpc(kernels.table.launch_tensors(b, call.kernel as usize, &t, &call.scalars, call.space)?),
            };
            nodes.push(Node { op, after: vec![] });
        }
        for (from, to) in edges {
            nodes[to].after.push(from);
        }
        Ok(b.with_tiled_reuse(nodes, &[sram])?)
    });
    Ok(Ready { dag: dag.map_err(s)?, census })
}

/// Prepares and verifies the programs of `l`, its persistent tensors bound by name in `names` and
/// its intermediates in `scratch`. Rolls back a partial step on failure.
#[allow(clippy::too_many_arguments)]
fn prepare(
    session: &mut DagSession,
    kernels: &Kernels,
    routes: &mut Routes,
    l: &Lowered,
    names: &BTreeMap<String, Span>,
    scratch: Span,
    what: &str,
    step_order: Option<StepOrder>,
    part: Option<(Part, Span)>,
) -> Result<Step> {
    let spans = bind::spans(l, names, scratch)?;
    let edges = bind::edges(l, &spans)?;
    // (a buffer that stays has room for the step with the most rows)
    // TODO(proof #1217): the logits of a step are the rows it writes, none of a step before it.
    let logits = l.buffers.iter().position(|b| b.name == "logits").map(|i| spans[i].subspan(0, l.buffers[i].bytes)).transpose().map_err(s)?;
    let mut step = Step { programs: Vec::new(), words: Vec::new(), nodes: 0, used: 0, logits, lists: None };
    let programs = program::programs(l, &spans)?;
    program::own_bytes(l, &spans, &programs)?;
    // TODO(proof #1217): the parts of an application begin and end with a program, so together they
    // have each of its programs once.
    let of = part.map(|(part, _)| part.ops(l)).transpose()?.unwrap_or(0..l.ops.len());
    if ![of.start, of.end].iter().all(|&at| at == l.ops.len() || programs.iter().any(|p| p.ops.start == at)) {
        return Err(format!("{what}: a part that begins inside a program"));
    }
    let built = (|| {
        for (i, p) in programs.into_iter().enumerate().filter(|(_, p)| of.contains(&p.ops.start)) {
            check_stop()?;
            let what = format!("{what} program {i}");
            if let (Some((Part::Pages(first), sram)), lower::Work::Pages(pages)) = (part, &l.ops[p.ops.start].work) {
                let (pieces, edges) = pages.group(&l.ops[p.ops.start], &spans, first, sram)?;
                step.nodes += pieces.len();
                let ready = prepare_pages(session, kernels, pieces, edges, sram).map_err(|e| format!("{what}: {e}"))?;
                step.programs.push(ready);
                session.verify_program(&step.programs.last().expect("just pushed").dag).map_err(|e| format!("{what}: {e}"))?;
                continue;
            }
            step.nodes += p.nodes;
            let (census, words) = program::place(l, &spans, &p, routes).map_err(|e| format!("{what}: {e}"))?;
            step.words.extend(words.map(|w| w.table));
            // TODO(proof #1217): every read waits for its writers. The edges of the lowering say so
            // (inferring them again costs more than the rest of the preparation), and the constructor refuses
            // a program where one is missing.
            let dag = session.prepare_tiled_mixed_pipeline(|b| {
                let nodes = issued(program::nodes(l, &spans, &edges, &p, words, &mut launcher(kernels, b))?, step_order)?;
                Ok(direct_trace::thin(nodes, direct_trace::skip()?))
            }).map_err(|e| format!("{what}: {e}"))?;
            // TODO(proof #1217): no completion window overflows its group.
            let windows = dag.window_increments();
            let bounded = windows.iter().all(|n| (1..128).contains(n)) && windows.iter().sum::<u32>() == dag.increments();
            let checked = session.verify_program(&dag).map_err(s).and_then(|_| {
                if bounded && dag.uses_compact_mme() == census.passes.is_some() {
                    Ok(())
                } else {
                    Err(format!("unexpected completion plan {windows:?}"))
                }
            });
            step.programs.push(Ready { dag, census });
            checked.map_err(|e| format!("{what}: {e}"))?;
        }
        Ok(())
    })();
    finish_preparation(built, step, |step| step.release(session, routes))
}

/// Whether a preparation failed for want of command pages. The session offers a fused graph its
/// largest free run even when that is too short, and the encoder then calls the length invalid.
/// A graph that is itself refused for its length reads the same, so the caller keeps the text and
/// reports it once nothing is left to release. Not where a program was left behind ([`preparation_failed`]).
fn no_room(e: &str) -> bool {
    !left_something(e)
        && (e.contains("insufficient free shared HBM command pages")
            || e.contains("invalid packet length or count")
            || e.contains("Compact MME table pages")
            || e.contains(NO_WORDS))
}

/// A loaded Direct Inkling 2 model on the card.
pub(crate) struct Engine {
    pub model: Model,
    session: Option<DagSession>,
    reports: Counters,
    kernels: Kernels,
    routes: Routes,
    hbm: ResidentBuffer,
    /// Every persistent buffer of the plan by name.
    bufs: BTreeMap<String, Span>,
    /// The prompt graphs' scratch area.
    scratch: Span,
    /// Every step buffer with its element type in step order, for the dump's manifest.
    dtypes: Vec<(String, String)>,
    /// The lane whose buffers a step runs on (`None`: the load has one lane, or reads a prompt).
    pub(super) lane: Option<Place>,
    /// The prepared steps of every lane, and the count of the steps run.
    steps: BTreeMap<StepUse, Step>,
    #[cfg(feature = "rapid-family")]
    rapid_zero: Option<ResidentBuffer>,
    /// The places of the scores and probabilities of tiles that attend by [`pages`].
    pages_sram: Option<Span>,
    /// Command pages of the steps prepared so far, by their shape.
    sizes: BTreeMap<StepKey, usize>,
    ran: u64,
    /// Prepared prompt graph uses.
    prompt: BTreeMap<PromptKey, Step>,
    /// The graph uses of the last prompt tile.
    last_keys: Vec<PromptKey>,
    /// Own command pages of every prompt graph use prepared so far.
    pages: BTreeMap<PromptKey, usize>,
    /// Every step prepared so far.
    seen: BTreeSet<StepUse>,
    /// The step and prompt programs prepared since the load (first use, or again after they made room
    /// for others) and released: their time is reported apart from the rates.
    pub(super) programs: Programs,
    rows: Rows,
    max_chunks: u64,
    /// The logits the last step or prompt tile's head left.
    last_logits: Option<LastRows>,
    /// The last prompt tile's last valid row.
    last_row: u64,
    /// The row of the last pass whose context the next block starts from.
    pub(super) markov: u64,
    /// Whether steps of one row keep the drafter's context: a request that may draft again.
    pub follow: bool,
    /// What the last step took, without preparing its programs.
    pub step_ms: f64,
    /// The context chunks it read, and those a step of one row reads there.
    step_chunks: [u64; 2],
    /// Whether the drafter guessed beside the last step.
    guessed: bool,
    /// The same of every step by its shape, for the choice of the next ones.
    pub(super) pace: Pace,
    /// Rows of the last step, of each lane that had a part in it.
    pub(super) width: u32,
    /// The readers of the steps, for the displays that were asked for: of the one lane, or of several.
    pub(super) readers: OneLane,
    lane_taps: Option<LaneTaps>,
    /// Activation steering state (`None` when `--steer` is not configured).
    steer: Option<SteerState>,
    /// The card lease, the live record and the lanes' progress; declared after the session so
    /// the grant outlives the last drain.
    pub(in crate::engine) owner: Owner,
    /// The vision tower of a load that takes images.
    vision: Option<CardVision>,
    pub(super) verbose: bool,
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

/// The first `rows` rows of a tile that images fill, as few pieces as they lie in: the first row of each
/// piece and its values.
// TODO(proof #1217): every row of `pictures` below `rows` is in one piece, at its place.
fn picture_runs(pictures: &[(u32, &[u16])], rows: u64) -> Vec<(u32, Vec<u16>)> {
    let mut out: Vec<(u32, u32, Vec<u16>)> = vec![];
    for &(row, values) in pictures.iter().filter(|p| u64::from(p.0) < rows) {
        match out.last_mut() {
            Some((_, end, all)) if *end == row => {
                *end += 1;
                all.extend_from_slice(values);
            }
            _ => out.push((row, row + 1, values.to_vec())),
        }
    }
    out.into_iter().map(|(first, _, all)| (first, all)).collect()
}

/// A logit no pick can choose: the most negative finite BF16.
const MASKED: u16 = 0xff7f;

/// Command pages kept free for a trace: one plain program and its marked image.
const PROFILE_PAGES: usize = 4096;

/// Bytes of one transfer while zeroing (the SDK's SRAM zero tile).
const ZERO_BYTES: u64 = ZERO_TILE;

impl Engine {
    /// Opens the card and loads `model`, with room for the `kept` prompts of its server. The session is drained and closed on every failure.
    pub(crate) fn open(o: &Options, mut model: Model, kept: &Kept) -> Result<Self> {
        check_host(&model, o.images.as_ref(), [])?;
        let files = model.files.take().ok_or("the weight files of this plan were loaded before")?;
        let t0 = Instant::now();
        let h6 = load_h6(&o.h6).map_err(s)?;
        let coefficients = Coefficients::verify(H6_VERSION, &h6).map_err(s)?;
        // The kernel texts live as long as the process: the staged handles borrow them.
        let texts: &'static TableTexts = Box::leak(Box::new(TableTexts::load(&kernels::DEFS, &o.kernels_dir).map_err(s)?));
        let passes: &'static Texts = Box::leak(Box::new(pieces::texts(&o.kernels_dir).map_err(s)?));
        let steer_text: Option<&'static SteerText> = match &o.steer {
            Some(_) => Some(Box::leak(Box::new(SteerText::load(&o.kernels_dir).map_err(s)?))),
            None => None,
        };
        let list_text: &'static TableTexts = Box::leak(Box::new(direct_row_list::texts(&o.kernels_dir).map_err(s)?));
        let images = routes::Images::checked(None).map_err(s)?;
        let total = model.plan.total()?;
        let (report, _) = model.plan.mem_report(&model.d, kept)?;
        let owner = Owner::open(&o.model_dir, u32::try_from(o.lanes).map_err(s)?, &report, o.parent)?;
        owner.live.set_phase("loading", "opening Direct Inkling 2");
        let lease = &owner.lease;
        // (reads the card's free memory, so only once this process owns the card)
        let config = crate::engine::direct_owner::routed_config(model.plan.session_arena(kept.bytes())?, model.plan.more_commands)?;
        let (arcs, taps) = (VerifiedArcs::default(), model.taps.take());
        let mut session = images.open(&[config.into()], lease, &arcs).map_err(|e| format!("open Direct SCAL: {e}"))?;
        let loaded = (|| -> Result<(Counters, Kernels, Routes, ResidentBuffer)> {
            lease.verify().map_err(s)?;
            if std::fs::read_to_string("/proc/self/maps").map_err(s)?.contains("libSynapse.so") {
                return Err("Direct Inkling 2 needs a process without the graph-compiler runtime".into());
            }
            session.set_completion_spin_limit(Duration::from_millis(10)).map_err(s)?;
            direct_trace::configure_sob_audit(&mut session).map_err(s)?;
            let reports = Counters::begin(&mut session, lease).map_err(s)?;
            lease.before_program().map_err(s)?;
            session.install_h6(&coefficients).map_err(s)?;
            let kernels = Kernels {
                table: texts.stage(&mut session).map_err(s)?,
                experts: Staged::stage(passes, &mut session).map_err(s)?,
                steer: steer_text.map(|t| t.stage(&mut session)).transpose().map_err(s)?,
                lists: list_text.stage(&mut session).map_err(s)?,
            };
            let routes = Routes::open(&mut session).map_err(s)?;
            let hbm = session.alloc_hbm_aligned(total - model.plan.code - model.plan.vision.iter().sum::<u64>(), 4096).map_err(s)?;
            Ok((reports, kernels, routes, hbm))
        })();
        let (reports, kernels, routes, hbm) = match loaded {
            Ok(v) => v,
            Err(e) => {
                return Err(crate::engine::direct_owner::load_failed(crate::engine::direct_refusal::settled(e, &mut session), reports::close(session)));
            }
        };
        let mut e = Engine {
            max_chunks: plan::chunks(&model.d, model.plan.max_ctx),
            model,
            session: Some(session),
            reports,
            kernels,
            routes,
            hbm,
            bufs: BTreeMap::new(),
            scratch: hbm.span(),
            dtypes: Vec::new(),
            lane: None,
            steps: BTreeMap::new(),
            #[cfg(feature = "rapid-family")]
            rapid_zero: None,
            pages_sram: None,
            sizes: BTreeMap::new(),
            ran: 0,
            prompt: BTreeMap::new(),
            pages: BTreeMap::new(),
            seen: BTreeSet::new(),
            programs: Programs::default(),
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
            markov: 0,
            follow: false,
            step_ms: 0.0,
            step_chunks: [1; 2],
            guessed: false,
            pace: Pace::default(),
            width: 0,
            readers: OneLane::default(),
            lane_taps: None,
            steer: None,
            owner,
            vision: None,
            verbose: o.verbose,
        };
        match e.load(o, files, t0, taps.map(|plan| (plan, &arcs))) {
            Ok(()) => Ok(e),
            Err(err) => {
                Err(e.ends(err))
            }
        }
    }

    /// Prompt reuse of the load, in the room [`Self::open`] left for `kept`.
    pub(super) fn prompts(&mut self, cfg: &crate::engine::EngineConfig, kept: &Kept) -> Result<Prompts> {
        let (state, key, areas) = (self.state(None)?, reuse::key(&self.model.d, &self.model.plan, cfg), [self.hbm]);
        let (session, lease) = (self.session.as_mut().expect("an open engine has a session"), &self.owner.lease);
        let disk = state.disk(cfg.prompt_store.as_ref(), &key, &areas, kept.slots).map_err(|e| format!("Inkling 2 Direct saved prompts: {e}"))?;
        let kept = state.open(session, &areas, kept.slots, kept.park, disk, &|| lease.before_program().map_err(s));
        Ok(Prompts::new(&state, kept.map_err(|e| format!("Inkling 2 Direct prompt reuse: {e}"))?))
    }

    /// What place `place` holds of a prompt (`None`: the buffers the prompts are read on).
    pub(super) fn state(&self, place: Option<Place>) -> Result<PromptState> {
        reuse::state(&self.model.d, &self.model.plan, &self.bufs, place, self.hbm.span())
    }

    /// Every persistent buffer of the plan by name.
    pub(super) fn buffers(&self) -> &BTreeMap<String, Span> {
        &self.bufs
    }

    /// The allocation all of them lie in.
    pub(super) fn area(&self) -> ResidentBuffer {
        self.hbm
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

    /// The median time of three widest prompt tiles at position `pos`, whatever the caches hold there (their
    /// contents do not change what a tile launches or reads), then what the graphs of that tile take one by
    /// one, summed by kind, and the steps of one row and of every draft count.
    pub(crate) fn time_at(&mut self, pos: u64) -> Result<Vec<String>> {
        let median = |ms: &mut Vec<f64>| {
            ms.sort_by(f64::total_cmp);
            ms[ms.len() / 2]
        };
        let max_ctx = self.model.plan.max_ctx;
        let id = |row: u64| 1000 + (row * 7919 % 50_000) as i32;
        let next = self.tile(pos, max_ctx, max_ctx, false, &id, &[])?.0;
        let mut whole = vec![];
        for _ in 0..3 {
            let t = Instant::now();
            self.tile(pos, max_ctx, max_ctx, false, &id, &[])?;
            whole.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let whole = median(&mut whole);
        let mut kinds: BTreeMap<String, (usize, f64)> = BTreeMap::new();
        for key in self.last_keys.clone() {
            let mut ms = vec![];
            for _ in 0..4 {
                let t = Instant::now();
                self.run_prompt(&[key], "a timed prompt graph")?;
                ms.push(t.elapsed().as_secs_f64() * 1e3);
            }
            // (the first may have prepared its programs)
            ms.remove(0);
            let kind = match key {
                PromptKey::App(a, ..) => {
                    let (k, app) = (prompt::kind(&self.model.d, a), self.model.d.apps[a]);
                    format!("{} application{}, experts {:?}", if k.sliding { "sliding" } else { "global" }, if app.msgs { " with messages" } else { "" }, k.expert_fmt)
                }
                PromptKey::Part(_, _, part) => format!("global application page by page, {}", part.name()),
                PromptKey::Embed(_) => "embedding".into(),
                PromptKey::Steer(_) => "steering".into(),
                PromptKey::Final(_) => "final mix".into(),
                PromptKey::Head(_) => "head".into(),
                PromptKey::Context(_) => "drafter context".into(),
            };
            let of = kinds.entry(kind).or_default();
            *of = (of.0 + 1, of.1 + median(&mut ms));
        }
        let rows = next - pos;
        let mut out = vec![format!(
            "prompt tile at {pos}: {rows} rows over {} chunks, {whole:.2} ms, {:.1} tok/s; its graphs one by one {:.2} ms",
            self.bucket(next - 1),
            rows as f64 * 1e3 / whole,
            kinds.values().map(|k| k.1).sum::<f64>()
        )];
        out.extend(kinds.into_iter().map(|(kind, (n, ms))| format!("prompt tile at {pos}: {n} x {kind}: {ms:.2} ms, {:.3} each", ms / n as f64)));
        out.push(format!("step at {pos}: {:.2} ms", self.time_step(pos)?));
        let most = self.drafts_at(pos) as u64;
        for n in draft::COUNTS.into_iter().filter(|&n| n <= most) {
            let mut ms = vec![];
            for _ in 0..10 {
                self.draft_step(1000, pos, n)?;
                self.kept(1);
                ms.push(self.step_ms);
            }
            ms.remove(0);
            out.push(format!("step at {pos} with {n} drafts: {:.2} ms", median(&mut ms)));
        }
        Ok(out)
    }

    /// Runs the programs of the step at position `pos`, of a drafting step there and of the last prompt
    /// tile once each with queue markers and writes every dispatch (program, engine, start and end in
    /// microseconds, nodes, operations) to `dir/step.tsv`, `dir/draft.tsv` and `dir/prompt.tsv`, and [`Self::chain`] to `dir/chain.tsv`. All of them
    /// launch as listed, whatever the load's [`StepOrder`]. The caches keep what the runs write: for the end of a measurement.
    pub(crate) fn profile(&mut self, pos: u64, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        let bucket = self.bucket(pos);
        // A trace needs the command pages; what the caches of programs hold is prepared again.
        while !self.prompt.is_empty() && self.session().free_command_pages() < PROFILE_PAGES {
            self.evict(&[], 0, 0)?;
        }
        let max_ctx = self.model.plan.max_ctx;
        let mut parts = Vec::new();
        let drafting = self.model.drafter.as_ref().map(|g| Self::drafting(bucket, g.c.block));
        for key in drafting.into_iter().flatten().chain([StepKey::One(bucket)]) {
            let (l, what) = self.step_graph(key)?;
            let names = self.step_names((None, key), &l)?;
            parts.push((if key == StepKey::One(bucket) { "step" } else { "draft" }, what, None, l, names, true));
        }
        let typical = [Some(self.model.d.n_apps / 2), self.model.d.apps.iter().rposition(|a| !a.sliding)];
        for key in self.last_keys.clone() {
            let (d, g) = (&self.model.d, self.model.drafter.as_ref());
            let (l, what) = prompt_graph(d, g, max_ctx, key)?;
            let names = prompt_names(&self.rows, &self.bufs, d, g, self.model.plan.steer_app, key, &l)?;
            let timed = match key {
                PromptKey::App(a, ..) => typical.contains(&Some(a)),
                PromptKey::Part(..) => false,
                _ => true,
            };
            let part = if let PromptKey::Part(_, _, part) = key { Some(part) } else { None };
            parts.push(("prompt", what, part, l, names, timed));
        }
        let mut out: BTreeMap<&str, String> = BTreeMap::new();
        for (file, what, part, l, names, timed) in parts {
            let spans = bind::spans(&l, &names, self.scratch)?;
            let edges = bind::edges(&l, &spans)?;
            if timed {
                *out.entry("chain").or_default() += &self.chain(&what, &l, &spans, &edges)?;
            }
            if part == Some(Part::Front) {
                *out.entry("chain").or_default() += &format!("# {what}: attends page by page, its operations are in prompt.tsv\n");
            }
            let of = part.map(|part| part.ops(&l)).transpose()?.unwrap_or(0..l.ops.len());
            let programs = program::plain(&l, &spans)?;
            program::own_bytes(&l, &spans, &programs)?;
            for (i, p) in programs.iter().enumerate().filter(|(_, p)| of.contains(&p.ops.start)) {
                let op = &l.ops[p.ops.start];
                let group = match (part, &op.work) {
                    (Some(Part::Pages(first)), lower::Work::Pages(pages)) => {
                        let sram = self.pages_sram.ok_or_else(|| format!("{what}: no SRAM for its pages"))?;
                        Some((pages, first, sram))
                    }
                    _ => None,
                };
                let (labels, words) = match group {
                    Some((pages, first, sram)) => {
                        let pieces = pages.group(op, &spans, first, sram)?.0;
                        (pieces.iter().map(|piece| format!("{} {}", op.node, piece.name())).collect(), None)
                    }
                    None => (program::labels(&l, &spans, p)?, program::place(&l, &spans, p, &mut self.routes)?.1),
                };
                let session = self.session.as_mut().expect("an open engine has a session");
                // The program as a trace takes it, or `served` as a tile runs it. Those of pages have one form.
                let make = |session: &mut DagSession, served: bool| -> Result<PreparedDag> {
                    if let Some((pages, first, sram)) = group {
                        let (pieces, order) = pages.group(op, &spans, first, sram)?;
                        return Ok(prepare_pages(session, &self.kernels, pieces, order, sram)?.dag);
                    }
                    let nodes = |b: &DagBinder<'_>| Ok(program::nodes(&l, &spans, &edges, p, words, &mut launcher(&self.kernels, b))?);
                    if served { session.prepare_tiled_mixed_pipeline(nodes) } else { session.prepare(nodes) }.map_err(s)
                };
                let traced = make(session, false)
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
                        let prog = match make(session, true) {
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
                        let (count, mut names) = (labels.len(), labels);
                        names.dedup();
                        *text += &format!("{what}/{i}\trun\t0.00\t{:.2}\t{}\t{}\n", us[2], count, names.join(","));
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

    fn zero_targets(&self) -> Vec<Span> {
        reset_names(&self.model.d, &self.model.plan)
            .map(|n| self.bufs[n])
            .chain(self.rows.all())
            .collect()
    }

    // TODO(proof #1217): no weight file stays mapped once its load has ended.
    fn load(&mut self, o: &Options, files: WeightFiles, t0: Instant, taps: Option<(DirectPlan, &VerifiedArcs)>) -> Result<()> {
        let p = &self.model.plan;
        // The arena: every persistent buffer by name, then the prompt scratch.
        // Whole cache lines each, as the plan counts them, so a buffer is cleared by whole lines.
        let mut arena = Arena::hbm(self.hbm.address(), self.hbm.bytes()).map_err(s)?;
        let mut take = |bytes: u64| arena.persistent(bind::up(bytes)?, bind::ALIGN).map_err(s);
        for (name, bytes) in plan::placed(&self.model.d, &p.buffers) {
            self.bufs.insert(name.into(), take(bytes)?);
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
        if let Some((plan, arcs)) = taps {
            self.owner.lease.before_program().map_err(s)?;
            let session = self.session.as_mut().expect("an open engine has a session");
            if o.lanes > 1 {
                self.lane_taps = Some(taps::bind_lanes(plan, &self.model, &self.bufs, self.hbm, &o.model_dir, session, arcs)?);
            } else {
                self.readers = OneLane::beside_programs(taps::bind(plan, &self.model, &self.bufs, self.hbm, &o.model_dir, session, arcs)?);
            }
        }
        self.owner.live.set_phase("loading", "uploading Inkling 2 weights");
        let t_up = Instant::now();
        files.unchanged()?;
        let source = packer::StSource::new(&files.model);
        let (bufs, model, scratch, buffers) = (&self.bufs, &self.model, self.scratch, [self.hbm]);
        let (session, owner) = (self.session.as_mut().expect("an open engine has a session"), &self.owner);
        let mut w = Card { session: &mut *session, buffers: &buffers, lease: Some(&owner.lease), live: &owner.live }
            .load(|link| {
                link.pool(|pool| {
                    Ok(weights(&files, &source, model, &mut |name, data, layout| {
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
            let made = prepare(session, &self.kernels, &mut self.routes, &l, &names, scratch, "expert banks", None, None)?;
            let ran = run(session, &made.programs.iter().collect::<Vec<_>>(), "expert banks");
            both(ran, made.release(session, &mut self.routes)).map_err(s)?;
        }
        if let Some(g) = &model.drafter {
            let run_rows = |session: &mut DagSession, routes: &mut Routes, rows: std::ops::Range<u64>| -> Result<()> {
                let l = draft::fold(g, rows.end - rows.start)?;
                let mut names = bufs.clone();
                for (name, width) in [("W_head", 2 * g.c.hid), ("mtw_fold", 2 * g.c.rank)] {
                    names.insert(name.into(), bufs[name].subspan(rows.start * width, (rows.end - rows.start) * width).map_err(s)?);
                }
                let made = prepare(session, &self.kernels, routes, &l, &names, scratch, "drafter fold", None, None)?;
                let ran = owner.lease.before_program().map_err(Failed::from)
                    .and_then(|()| run(session, &made.programs.iter().collect::<Vec<_>>(), "drafter fold"));
                both(ran, made.release(session, routes)).map_err(s)
            };
            draft::windows(g.vocab_pad).try_for_each(|rows| run_rows(session, &mut self.routes, rows))?;
        }
        self.dtypes = w.dtypes;
        if let Some(Images { dims, tower, hold, .. }) = o.images.clone() {
            let (kernels, hbm, scratch) = (o.kernels_dir.clone(), self.hbm, self.scratch);
            self.owner.live.set_phase("loading", "loading the Inkling 2 vision tower");
            self.owner.lease.before_program().map_err(s)?;
            let before = self.session().free_command_pages();
            let loaded = CardVision::load(self.session(), &kernels, &files.model, dims, tower, Some(Workspace { buffer: hbm, span: scratch, hold }));
            self.vision = Some(loaded.map_err(|e| format!("load the vision tower: {e}"))?);
            let free = self.session().free_command_pages();
            let lent = if hold == Hold::Lent { ", its layer weights and first rows in the prompt scratch" } else { "" };
            eprintln!("[ik2-direct] vision tower: {} command pages, {free} free{lent}", before - free);
        }
        if self.verbose {
            eprintln!(
                "[ik2-direct] uploaded {} weights, {:.2} GiB, in {:.2} s ({} stored as [K, N])",
                w.count,
                w.bytes as f64 / (1u64 << 30) as f64,
                t_up.elapsed().as_secs_f64(),
                w.transposed
            );
        }
        let order = self.model.step_order;
        if self.verbose || order != self.model.step_default {
            eprintln!("[ik2-direct] decode steps launch in {} order", order.name());
        }
        // Every other buffer starts at zero: K/V caches, rings, histories and the step's tensors.
        self.owner.live.set_phase("loading", "zeroing Inkling 2 state");
        let t_zero = Instant::now();
        let zero = self.zero_targets();
        let zeroed: u64 = zero.iter().map(|z| z.bytes()).sum::<u64>() + self.scratch.bytes();
        let scratch = self.scratch;
        self.owner.lease.before_program().map_err(s)?;
        let sram = self.session().alloc_sram_aligned(ZERO_BYTES, CACHE_LINE).map_err(s)?;
        #[cfg(feature = "rapid-family")]
        { self.rapid_zero = Some(sram); }
        zero_spans(self.session(), sram, zero.into_iter().chain([scratch])).map_err(|e| format!("zero state: {e}"))?;
        if self.model.d.paged != 0 {
            let area = self.session().alloc_sram_aligned(pages::Paged::sram(), bind::ALIGN).map_err(|e| format!("SRAM of the wide prompt tiles: {e}"))?;
            self.pages_sram = Some(area.span());
        }
        if self.verbose {
            eprintln!(
                "[ik2-direct] zeroed {:.2} GiB in {:.2} s; load {:.2} s",
                zeroed as f64 / (1u64 << 30) as f64,
                t_zero.elapsed().as_secs_f64(),
                t0.elapsed().as_secs_f64()
            );
        }
        if let Some(plan) = &o.steer {
            let dir_span = self.span(plan::STEER_DIR)?;
            let dir_bytes = plan.direction_bytes()?;
            let off = dir_span.address().checked_sub(self.hbm.address()).ok_or("steer_dir outside arena")?;
            let hbm = self.hbm;
            self.session().upload_range(hbm, off, &dir_bytes).map_err(|e| format!("upload steering direction: {e}"))?;
            self.steer = Some(SteerState {
                plan: plan.clone(),
                written: vec![0.0; self.model.plan.lanes.max(1)],
                verify: direct_steer::verify_enabled(),
                verified_steps: 0,
            });
        }
        self.owner.live.set_phase("loading", "preparing Inkling 2 Direct programs");
        let lanes = self.model.plan.lanes;
        if lanes > 1 {
            self.prepare_lanes(plan::CORE_STEPS, &mut || false)?;
        } else {
            self.ensure(&[StepKey::One(1)])?;
            if self.model.drafter.is_some() {
                // (a request times every draft count before it chooses)
                self.ensure(&[StepKey::Kept(1)])?;
                draft::COUNTS.iter().try_for_each(|&n| self.ensure(&Self::drafting(1, n + 1)))?;
            }
        }
        self.owner.live.set_phase("idle", "");
        Ok(())
    }

    /// The bucket a step at position `pos` runs in.
    pub(crate) fn bucket(&self, pos: u64) -> u64 {
        step_bucket((pos + 1).div_ceil(self.model.d.chunk), self.max_chunks)
    }

    /// The same of a step that decodes: a load with several lanes has fewer lengths of them.
    fn step_chunks(&self, pos: u64) -> u64 {
        if self.model.plan.lanes > 1 { plan::lanes_chunks((pos + 1).div_ceil(self.model.d.chunk), self.max_chunks) } else { self.bucket(pos) }
    }

    /// The graph uses of a drafting step over `nch` context chunks that checks `rows` rows, in the
    /// order they run.
    fn drafting(nch: u64, rows: u64) -> [StepKey; 2] {
        [StepKey::Block(nch, rows), StepKey::Check(nch, rows)]
    }

    /// The graph of a step without drafts, of a request that `follow`s with the drafter's context or not.
    fn plain(follow: bool, nch: u64) -> StepKey {
        if follow { StepKey::Kept(nch) } else { StepKey::One(nch) }
    }

    /// The graph of one use, lowered.
    fn step_graph(&self, key: StepKey) -> Result<(Lowered, String)> {
        let d = &self.model.d;
        let g = || self.model.drafter.as_ref().ok_or("a load without a drafter");
        Ok(match key {
            StepKey::One(nch) => (plan::lane_lower(d, &self.model.plan, nch, 1)?, format!("step ({nch} chunks)")),
            StepKey::Kept(nch) => (draft::step(g()?, d, &self.model.plan, nch, 1)?, format!("step and drafter context ({nch} chunks)")),
            StepKey::Check(nch, rows) => (draft::step(g()?, d, &self.model.plan, nch, rows)?, format!("step of {rows} rows ({nch} chunks)")),
            StepKey::Block(nch, rows) => (draft::block(g()?, nch, rows, 1)?, format!("drafter block for {rows} rows ({nch} chunks)")),
            StepKey::Blocks(nch, rows, set) => {
                let n = set.count_ones() as usize;
                (draft::block(g()?, nch, rows, n)?, format!("drafter block for {rows} rows of each of {n} lanes ({nch} chunks)"))
            }
            StepKey::Taps(rows, _) => (draft::context(g()?, rows)?, format!("drafter context T={rows}")),
            StepKey::Lanes(nch, rows, set) => {
                let n = set.count_ones() as usize;
                (
                    plan::lanes_lower(d, &self.model.plan, nch, rows, n)?,
                    format!("step of {rows} rows of each of {n} lanes ({nch} chunks)"),
                )
            }
        })
    }

    /// The spans of its persistent tensors.
    fn step_names(&self, (lane, key): StepUse, l: &Lowered) -> Result<BTreeMap<String, Span>> {
        if let StepKey::Lanes(.., set) | StepKey::Blocks(.., set) = key {
            let of: Vec<Place> = members(set).map(Place::Lane).collect();
            let name = |n: &str| match plan::of(n) {
                (Some(Place::Lane(i)), own) => of.get(i).map(|p| p.name(own)),
                _ => Some(n.to_string()),
            };
            return l.buffers.iter().filter(|b| b.persistent).map(|b| Ok((b.name.clone(), self.span(&name(&b.name).ok_or("a lane outside the step")?)?))).collect();
        }
        let mut bufs = self.bufs.clone();
        if let Some(lane) = lane {
            for (name, span) in bufs.iter_mut().filter(|(n, _)| plan::of_lane(&self.model.d, n)) {
                *span = self.bufs.get(&lane.name(name)).copied().unwrap_or(*span);
            }
        }
        match (key, &self.model.drafter) {
            (StepKey::Taps(_, row), Some(g)) => draft::step_names(g, &self.model.d, l, &bufs, row),
            (StepKey::Block(..), Some(g)) => draft::step_names(g, &self.model.d, l, &bufs, 0),
            (StepKey::Kept(_) | StepKey::Check(..), Some(g)) => {
                let names = draft::step_names(g, &self.model.d, l, &bufs, 0)?;
                Ok(bufs.into_iter().chain(names).collect())
            }
            _ => Ok(bufs),
        }
    }

    /// [`Self::ensure_uses`] of the lane's graph uses `keys`.
    fn ensure(&mut self, keys: &[StepKey]) -> Result<()> {
        self.ensure_uses(&keys.iter().map(|&k| (self.lane, k)).collect::<Vec<_>>())
    }

    /// Prepares the programs of the step graph uses `uses` (once each); they run together, so none makes
    /// room for another.
    // TODO(proof #1217): Ok(()) => every one of uses is prepared.
    fn ensure_uses(&mut self, uses: &[StepUse]) -> Result<()> {
        for &at in uses {
            let (lane, key) = at;
            if self.steps.contains_key(&at) {
                continue;
            }
            let t = Instant::now();
            let (l, what) = self.step_graph(key)?;
            let names = self.step_names(at, &l)?;
            let lowered = t.elapsed();
            // Its commands lie in one piece for each program. Each failed attempt builds the programs
            // again, so the room made doubles every time.
            let mut need = self.sizes.get(&key.shape()).copied().unwrap_or(l.ops.len() * 4 / 3);
            if self.session().free_command_pages() < need {
                self.make_room(uses, need)?;
            }
            let step = loop {
                let session = self.session.as_mut().expect("an open engine has a session");
                #[cfg(feature = "rapid-family")]
                let mark = crate::engine::rapid_family::checkpoint();
                match prepare(session, &self.kernels, &mut self.routes, &l, &names, self.scratch, &format!("Inkling 2 {what}"), Some(self.model.step_order), None) {
                    Ok(step) => break step,
                    Err(e) if no_room(&e) => {
                        #[cfg(feature = "rapid-family")]
                        crate::engine::rapid_family::rollback(mark);
                        let released = self.make_room(uses, need);
                        if !room_made(&e, released)? {
                            return Err(e);
                        }
                        need *= 2;
                    }
                    Err(e) => return Err(e),
                }
            };
            self.sizes.insert(key.shape(), step.pages());
            let step = Step { used: self.ran, ..step };
            let session = self.session.as_ref().expect("an open engine has a session");
            if self.verbose {
                crate::log_behind!(
                    "[ik2-direct] {what}{}: {} operations, {} nodes in {} programs, lowered in {:.0} ms, prepared in {:.0} ms ({} command pages free)",
                    match lane { Some(Place::Lane(j)) => format!(" of lane {j}"), _ => String::new() },
                    l.ops.len(),
                    step.nodes,
                    step.programs.len(),
                    lowered.as_secs_f64() * 1e3,
                    t.elapsed().as_secs_f64() * 1e3,
                    session.free_command_pages()
                );
            }
            self.steps.insert(at, step);
            if let Some((nch, 1, rows)) = key.wanted() {
                self.pace.prepared(nch, rows, t.elapsed().as_secs_f64() * 1e3);
            }
            self.programs.add(Programs { made: 1, again: u64::from(!self.seen.insert(at)), gone: 0, spent: t.elapsed() });
        }
        Ok(())
    }

    /// The steps of a load with several lanes, each with when it counts as run last: those that always
    /// serve ([`plan::KEPT_STEPS`]), and the drafter's small ones, behind all the others.
    fn ages(&self) -> Vec<(u64, StepUse)> {
        let kept: Vec<_> = plan::wanted_steps(self.model.plan.lanes, self.most_rows(), self.max_chunks).into_iter().take(plan::KEPT_STEPS).collect();
        let stays = |k: StepKey| self.model.plan.lanes > 1 && k.wanted().is_none_or(|w| kept.contains(&w));
        self.steps.iter().map(|(&at, x)| (x.used | if stays(at.1) { KEPT } else { 0 }, at)).collect()
    }

    /// The most rows of a lane in a step.
    fn most_rows(&self) -> u64 {
        self.model.drafter.as_ref().map_or(1, |g| g.c.block)
    }

    /// Releases programs for `pages` command pages in one piece, or for as many as there are: those of
    /// the prompt tiles and of the steps but `uses`, the ones that ran longest ago first. `false`: none
    /// is left.
    // TODO(proof #1217): no program of uses is released.
    fn make_room(&mut self, uses: &[StepUse], pages: usize) -> Result<bool> {
        let ends = |p: &PreparedDag| p.command_span().address()..p.command_span().address() + p.command_span().bytes();
        let (stay, go): (Vec<_>, Vec<_>) = self.ages().into_iter().partition(|(_, k)| uses.contains(k));
        let mut held: Vec<(Held, u64, std::ops::Range<u64>)> = vec![];
        let prompt = self.prompt.iter().map(|(&k, x)| (Held::Prompt(k), x.used, x));
        for (k, used, x) in prompt.chain(go.into_iter().map(|(used, k)| (Held::Step(k), used, &self.steps[&k]))) {
            held.extend(x.dags().map(|p| (k, used, ends(p))));
        }
        let fixed: Vec<_> = stay.iter().flat_map(|(_, k)| self.steps[k].dags()).map(ends).collect();
        let old = prompt::neighbours(&held, &fixed, pages as u64 * 4096).unwrap_or_else(|| held.iter().map(|h| h.0).collect());
        let mut any = false;
        for k in old {
            let step = match k {
                Held::Prompt(k) => self.prompt.remove(&k),
                Held::Step(k) => self.steps.remove(&k),
            };
            if let Some(step) = step {
                any = true;
                self.programs.gone += 1;
                step.release(self.session.as_mut().expect("an open engine has a session"), &mut self.routes)?;
            }
        }
        Ok(any)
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
        let (d, g) = (&self.model.d, self.model.drafter.as_ref());
        let (l, what) = prompt_graph(d, g, self.model.plan.max_ctx, key)?;
        let names = prompt_names(&self.rows, &self.bufs, d, g, self.model.plan.steer_app, key, &l)?;
        let what = format!("Inkling 2 prompt {what}");
        #[cfg(feature = "rapid-family")]
        let mark = crate::engine::rapid_family::checkpoint();
        let part = match (key, self.pages_sram) {
            (PromptKey::Part(_, _, part), Some(sram)) => Some((part, sram)),
            (PromptKey::Part(..), None) => return Err(format!("{what}: no SRAM for its pages")),
            _ => None,
        };
        let made = prepare(session, &self.kernels, &mut self.routes, &l, &names, self.scratch, &what, None, part);
        #[cfg(feature = "rapid-family")]
        if made.is_err() { crate::engine::rapid_family::rollback(mark); }
        self.programs.spent += t.elapsed();
        match made {
            Ok(step) => {
                let step = Step { used: self.ran, ..step };
                self.programs.made += 1;
                self.programs.again += u64::from(self.pages.insert(key, step.pages()).is_some());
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
        let stale = self.prompt.iter().filter(|(k, _)| !keys.contains(k)).map(|(_, x)| x.used).min();
        let step = self.ages().into_iter().min();
        // (a step that ran before every tile that is over, or beside tiles that all go on)
        let step = step.filter(|s| self.model.plan.lanes > 1 && stale.is_none_or(|used| s.0 < used));
        if let Some(old) = step.and_then(|s| self.steps.remove(&s.1)) {
            self.programs.gone += 1;
            old.release(self.session.as_mut().expect("an open engine has a session"), &mut self.routes)?;
            return Ok(true);
        }
        let Some(key) = prompt::victim(&self.prompt.iter().map(|(&k, x)| (k, x.used)).collect::<Vec<_>>(), keys, ran, next) else {
            return Ok(false);
        };
        let old = self.prompt.remove(&key).expect("a victim is prepared");
        let session = self.session.as_mut().expect("an open engine has a session");
        self.programs.gone += 1;
        old.release(session, &mut self.routes)?;
        Ok(true)
    }

    /// Runs the prompt graph uses `keys` in order. What does not fit the command arena together
    /// runs in parts: a part that is done makes room for the next.
    // TODO(proof #1217): every key runs exactly once, in order, and none is released
    // between its preparation and its run.
    fn run_prompt(&mut self, keys: &[PromptKey], what: &str) -> std::result::Result<(), Failed> {
        let mut ran = 0;
        for i in 0..keys.len() {
            while let Some(why) = self.ensure_prompt(keys[i])? {
                let released = self.evict(keys, ran, i);
                if room_made(&why, released)? {
                    continue;
                }
                if ran == i {
                    return Err(format!("{what}: {:?} alone does not fit the command arena: {why}", keys[i]).into());
                }
                self.run_part(&keys[ran..i], what)?;
                ran = i;
            }
        }
        self.run_part(&keys[ran..], what)
    }

    fn run_part(&mut self, keys: &[PromptKey], what: &str) -> std::result::Result<(), Failed> {
        self.owner.lease.before_program().map_err(s)?;
        self.ran += 1;
        for k in keys {
            if let Some(x) = self.prompt.get_mut(k) {
                x.used = self.ran;
            }
        }
        let session = self.session.as_mut().expect("an open engine has a session");
        let mut seq: Vec<&Ready> = Vec::new();
        for k in keys {
            seq.extend(&self.prompt.get(k).ok_or_else(|| format!("{what}: {k:?} is not prepared"))?.programs);
        }
        let ran = self.readers.tile(|| run(session, &seq, "ik2 prompt tile")).map_err(|e| format!("step taps: {e}"))?;
        ran.map_err(|e| e.at(what))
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
    // TODO(proof #1217): pos < next <= ids.len() <= max_ctx, and the token is returned
    // iff next == ids.len().
    pub(crate) fn prefill_tile(&mut self, ids: &[i32], pos: u64) -> std::result::Result<(u64, Option<i32>), Failed> {
        let len = ids.len() as u64;
        self.tile(pos, len, len, false, &|row| ids[row as usize], &[])
    }

    /// Reads the prompt tile at `pos` of a prompt of `whole` tokens, no row at or past `len`; `half`: at
    /// most half as wide as the widest. `id`: the token of a row. `pictures`: rows from `pos` on, counted
    /// from there, that hold these values in place of a token's embedding.
    // TODO(proof #1217): behind the embedding and in front of the first application, every row of
    // the tile that `pictures` names holds its values, and every other one the embedding of its token.
    pub(super) fn tile(&mut self, pos: u64, len: u64, whole: u64, half: bool, id: &dyn Fn(u64) -> i32, pictures: &[(u32, &[u16])]) -> std::result::Result<(u64, Option<i32>), Failed> {
        if len == 0 || len > whole || len > self.model.plan.max_ctx || pos >= len {
            return Err(format!(
                "a prompt of {len} tokens from position {pos} does not fit the context of {}",
                self.model.plan.max_ctx
            )
            .into());
        }
        let (tile, n_apps) = ((self.model.plan.tile >> u32::from(half)).max(plan::MIN_TILE), self.model.d.n_apps);
        let max_ctx = self.model.plan.max_ctx;
        let (tv, t) = plan::next_tile(&self.model.d, tile, max_ctx, pos, len - pos, &|end| self.bucket(end - 1));
        let nch = self.bucket(pos + t - 1);
        let last = pos + tv >= whole;
        let mut keys = vec![PromptKey::Embed(t)];
        for a in 0..n_apps {
            match self.model.d.apps[a].sliding {
                false if self.model.d.pages(t, nch) => keys.extend(Part::all(nch).map(|part| PromptKey::Part(a, t, part))),
                sliding => keys.push(PromptKey::App(a, t, if sliding { 0 } else { nch })),
            }
            if self.model.plan.steer_app == Some(a) {
                keys.push(PromptKey::Steer(t));
            }
        }
        let drafter = self.model.drafter.is_some();
        if last || drafter {
            keys.push(PromptKey::Final(t));
        }
        if drafter {
            keys.push(PromptKey::Context(t));
        }
        if last {
            keys.push(PromptKey::Head(ik_tile_last_row(tv)));
        }
        let mut tile_ids = vec![0u8; 4 * t as usize];
        for (to, row) in tile_ids.as_chunks_mut::<4>().0.iter_mut().zip(pos..pos + tv) {
            *to = id(row).to_le_bytes();
        }
        let (hbm, base) = (self.hbm, self.hbm.address());
        let (ids_at, cursor_at) = (self.rows.ids.address() - base, self.rows.cursor.address() - base);
        let session = self.session.as_mut().expect("an open engine has a session");
        self.readers.before_tile(session, pos).map_err(|e| format!("step taps: {e}"))?;
        session.upload_range(hbm, ids_at, &tile_ids).map_err(|e| format!("write tile ids: {e}"))?;
        // TODO(proof #1217): the second half of a tile starts t / 2 rows behind its first.
        let mut cursors = [0u8; plan::CURSORS as usize];
        for (at, row) in [(0, pos), (bind::ALIGN as usize, pos + t / 2)] {
            cursors[at..at + 4].copy_from_slice(&i32::try_from(row).map_err(s)?.to_le_bytes());
        }
        session
            .upload_range(hbm, cursor_at, &cursors)
            .map_err(|e| format!("write tile cursor: {e}"))?;
        self.last_logits = None;
        let what = format!("prompt tile at {pos}");
        let read = |e| Failed::from(e).reading((pos + tv) as usize);
        let shown = picture_runs(pictures, tv);
        if shown.is_empty() {
            self.run_prompt(&keys, &what).map_err(read)?;
        } else {
            // (one submission runs whole: the rows come in between two)
            self.run_prompt(&keys[..1], &what).map_err(read)?;
            let x0 = self.rows.src[self.rows.buf_of_src[0]];
            for (row, values) in shown {
                let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                let to = x0.subspan(u64::from(row) * 2 * self.rows.hid, raw.len() as u64).map_err(s)?;
                self.session().upload_range(hbm, to.address() - base, &raw).map_err(|e| format!("write the rows of an image: {e}"))?;
            }
            self.run_prompt(&keys[1..], &what).map_err(read)?;
        }
        self.last_keys.clone_from(&keys);
        self.markov = tv - 1;
        if !last {
            return Ok((pos + tv, None));
        }
        self.last_logits = keys.last().and_then(|&k| LastRows::of(Held::Prompt(k), &self.prompt[&k]));
        self.last_row = ik_tile_last_row(tv);
        let out = self.download(plan::READOUT, 4)?;
        Ok((len, Some(i32::from_le_bytes(out[..4].try_into().map_err(s)?))))
    }

    /// The rows of the first of `images`, as many as the encoder takes at once. Called where a prompt tile
    /// could run, which writes over the same scratch. Nothing here notices a caller elsewhere: with several
    /// lanes there is always a step before it, so the room is a new one and never refuses. Whoever keeps
    /// something in the scratch from one turn to the next has to see to it that no lane encodes in between.
    // TODO(proof #1217): no program and no pick reads scratch bytes from before a prompt tile or an
    // encoder run.
    pub(super) fn encode(&mut self, images: &[Arc<PreparedImage>]) -> std::result::Result<Vec<Vec<u16>>, Fault> {
        self.owner.lease.before_program().map_err(|e| Fault::Device(s(e)))?;
        let vision = self.vision.as_ref().ok_or_else(|| Fault::Request("this load takes no images".into()))?;
        self.last_logits = None;
        let mut room = Room::default();
        let loan = room.lend().map_err(|e| Fault::Device(s(e)))?;
        vision.first(self.session.as_mut().expect("an open engine has a session"), &loan, images)
    }

    /// The logits row the last step or last prompt tile left, soft-capped as the sampled readout
    /// sees it with the card's arg-max still its top, one entry per vocabulary token: the tokens the model cannot emit hold the most
    /// negative finite BF16, as the card's sampler masks them. `None`: it has a NaN or an infinity.
    // TODO(proof #1217): the row has exactly spec.vocab entries and no token at or past
    // vocab_out can win a pick.
    pub(crate) fn logits_of(&mut self, row: usize) -> Result<Vec<u16>> {
        let all = self.last_logits.as_ref().ok_or("no logits row to read")?.at;
        let (bytes, at) = (2 * self.model.d.vocab_out, row as u64 * 2 * self.model.d.vocab_pad);
        let span = all.subspan(at, all.bytes().saturating_sub(at)).map_err(s)?;
        if span.bytes() < bytes {
            return Err(format!("logits of {} bytes hold no row of {bytes}", span.bytes()));
        }
        let (hbm, off) = (self.hbm, span.address() - self.hbm.address());
        let raw = self.session().download_range(hbm, off, bytes).map_err(|e| format!("read logits: {e}"))?;
        let mut row: Vec<u16> = raw.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect();
        if crate::logit_row::finite(&row) {
            crate::engine::graph_shared::softcap_bf16_keeping_top(&mut row, self.model.d.logit_softcap);
        }
        row.resize(row.len().max(self.model.spec.vocab as usize), MASKED);
        Ok(row)
    }

    /// The list of the best scores of row `row` of [`Self::logits_of`], as the host reads that row. `None`: read
    /// the row, for the card keeps no list of it or no room for the program that makes one.
    // TODO(proof #1217): a list is one of the rows the last run left, and a run leaves none of the lists before it.
    pub(crate) fn list_of(&mut self, row: usize) -> Result<Option<Vec<u8>>> {
        let mut left = self.last_logits.take().ok_or("no logits row to list")?;
        if left.lists.is_none() {
            left.lists = Some(self.read_lists(&left)?);
        }
        let (scored, cap) = (self.model.d.vocab_out as usize, self.model.d.logit_softcap);
        let lists = self.last_logits.insert(left).lists.as_ref().and_then(Option::as_ref);
        lists.map_or(Ok(None), |all| direct_row_list::capped(direct_row_list::of_row(all, row)?, scored, cap))
    }

    /// Lists all rows of `left`, with a program that stays with the step that writes them.
    fn read_lists(&mut self, left: &LastRows) -> Result<Option<Vec<u8>>> {
        let (to, scores) = (self.span(plan::ROW_LISTS)?, u32::try_from(self.model.d.vocab_pad).map_err(s)?);
        let bytes = left.at.bytes() / (2 * u64::from(scores)) * LIST_BYTES;
        if !direct_row_list::lists(scores) || bytes == 0 || bytes > to.bytes() {
            return Ok(None);
        }
        let step = match left.of {
            Held::Step(k) => self.steps.get_mut(&k),
            Held::Prompt(k) => self.prompt.get_mut(&k),
        };
        let Some(step) = step else { return Ok(None) };
        let session = self.session.as_mut().expect("an open engine has a session");
        if step.lists.is_none() {
            step.lists = match direct_row_list::prepared(session, &self.kernels.lists, scores, left.at, to).map_err(s) {
                Ok(dag) => Some(dag),
                Err(e) if no_room(&e) => return Ok(None),
                Err(e) => return Err(format!("prepare the lists of a step's rows: {e}")),
            };
        }
        self.owner.lease.before_program().map_err(s)?;
        let dag = step.lists.as_ref().ok_or("no program lists these rows")?;
        session.run(dag).map_err(|e| format!("list the rows of a step: {e}"))?;
        session.audit_sobs().map_err(s)?;
        session.download_range(self.hbm, to.address() - self.hbm.address(), bytes).map(Some).map_err(|e| format!("read the lists of a step: {e}"))
    }

    /// [`Self::logits_of`] the only row, of a run that has no use for one that is not finite.
    pub(crate) fn logits_row(&mut self) -> Result<Vec<u16>> {
        let row = self.logits_of(0)?;
        if crate::logit_row::finite(&row) { Ok(row) } else { Err("nonfinite logit row".into()) }
    }

    fn span(&self, name: &str) -> Result<Span> {
        self.bufs.get(name).copied().ok_or_else(|| format!("no step buffer {name}"))
    }

    /// The buffer of `lane` that stands for `name`.
    fn own(&self, lane: Option<Place>, name: &str) -> Result<Span> {
        match lane {
            Some(lane) => self.span(&lane.name(name)),
            None => self.span(name),
        }
    }

    /// Writes the input words of a step, some of [`plan::HOST_WORDS`] in their order, in one transfer. What
    /// lies between them is cleared.
    // TODO(proof #1217): the transfer starts and ends in inputs of the step, and between
    // those lie only other inputs of it.
    fn upload(&mut self, inputs: &[(&str, &[u64])]) -> Result<()> {
        let lane = self.lane;
        self.upload_of(inputs.iter().map(|&(name, words)| (lane, name, words)))
    }

    /// The same for several lanes, in their order.
    fn upload_of<'a>(&mut self, inputs: impl Iterator<Item = (Option<Place>, &'a str, &'a [u64])>) -> Result<()> {
        let (mut from, mut raw) = (None, vec![]);
        for (lane, name, words) in inputs {
            let span = self.own(lane, name)?;
            let at = (span.address() - *from.get_or_insert(span.address())) as usize;
            if at < raw.len() || 4 * words.len() as u64 > span.bytes() {
                return Err(format!("write {name}: out of order or too long"));
            }
            raw.resize(at, 0);
            for &w in words {
                raw.extend(i32::try_from(w).map_err(s)?.to_le_bytes());
            }
        }
        let (hbm, off) = (self.hbm, from.ok_or("a step without inputs")? - self.hbm.address());
        self.session().upload_range(hbm, off, &raw).map_err(|e| format!("write the inputs of a step: {e}"))
    }

    fn download(&mut self, name: &str, bytes: u64) -> Result<Vec<u8>> {
        let span = *self.bufs.get(name).ok_or_else(|| format!("no step buffer {name}"))?;
        let (hbm, off) = (self.hbm, span.address() - self.hbm.address());
        let out = self.session().download_range(hbm, off, bytes.min(span.bytes())).map_err(|e| format!("read {name}: {e}"))?;
        Ok(out)
    }

    /// Runs the graph uses `keys` as one submission.
    fn run_steps(&mut self, keys: &[StepKey], what: &str) -> std::result::Result<(), Failed> {
        self.run_uses(&keys.iter().map(|&k| (self.lane, k)).collect::<Vec<_>>(), what)
    }

    fn run_uses(&mut self, uses: &[StepUse], what: &str) -> std::result::Result<(), Failed> {
        self.owner.lease.before_program().map_err(s)?;
        self.last_logits = None;
        self.ran += 1;
        for k in uses {
            self.steps.get_mut(k).ok_or("a step that is not prepared")?.used = self.ran;
        }
        let session = self.session.as_mut().expect("an open engine has a session");
        let seq: Vec<&Ready> = uses.iter().flat_map(|k| &self.steps[k].programs).collect();
        let ran = self.readers.run(|| run(session, &seq, what)).map_err(|e| format!("step taps: {e}"))?;
        ran.map_err(|e| e.at(what))
    }

    /// The first `n` picks of the last step, and the first `ids` tokens it read.
    fn tokens(&mut self, n: usize, ids: usize) -> Result<(Vec<i32>, Vec<i32>)> {
        let (picks, drafts) = (self.span(plan::READOUT)?, self.own(self.lane, "ids")?);
        let gap = (drafts.address() - picks.address()) as usize;
        if n * 4 > gap || 4 * ids as u64 > drafts.bytes() {
            return Err(format!("no {n} picks behind {ids} tokens"));
        }
        let (hbm, off) = (self.hbm, picks.address() - self.hbm.address());
        let bytes = if ids > 0 { gap + 4 * ids } else { 4 * n };
        let raw = self.session().download_range(hbm, off, bytes as u64).map_err(|e| format!("read the tokens of a step: {e}"))?;
        let words = |b: &[u8]| b.as_chunks::<4>().0.iter().map(|&b| i32::from_le_bytes(b)).collect();
        Ok((words(&raw[..4 * n]), if ids > 0 { words(&raw[gap..]) } else { vec![] }))
    }

    /// One decode step: `tok` at position `pos`; returns the arg-max of the next position.
    pub(crate) fn step(&mut self, tok: i32, pos: u64) -> std::result::Result<i32, Failed> {
        self.step_beside(tok, pos, 0).map(|t| t.0)
    }

    /// The same, with `n` drafts the drafter guesses behind `tok` in front of it (0: none). The step checks
    /// none of them.
    // TODO(proof #1217): the block writes the step's token where the host does, and the step reads
    // no other row it writes.
    pub(super) fn step_beside(&mut self, tok: i32, pos: u64, n: u64) -> std::result::Result<(i32, Vec<i32>), Failed> {
        if pos >= self.model.plan.max_ctx {
            return Err(format!("position {pos} is past the context of {}", self.model.plan.max_ctx).into());
        }
        let nch = self.step_chunks(pos);
        // (a request without drafts takes the step that is there: the drafter's context costs it less than a
        // preparation)
        let there = |k: StepKey| self.steps.contains_key(&(self.lane, k));
        let follow = self.follow || !there(StepKey::One(nch)) && there(StepKey::Kept(nch));
        let one = Self::plain(follow && self.model.drafter.is_some(), nch);
        let mut keys = vec![one];
        let words = if n == 0 {
            vec![("ids", vec![u64::try_from(tok).map_err(s)?]), ("cursor", vec![pos])]
        } else {
            let fits = n <= self.drafts_at(pos) as u64;
            let g = self.model.drafter.as_ref().filter(|_| fits).ok_or_else(|| format!("no {n} drafts at position {pos}"))?;
            keys.insert(0, StepKey::Block(self.step_chunks(pos + n), n + 1));
            Self::drafting_words(g, tok, pos, self.markov)?.into()
        };
        self.ensure(&keys)?;
        let t = Instant::now();
        self.upload(&words.iter().map(|(n, w)| (*n, w.as_slice())).collect::<Vec<_>>())?;
        self.run_steps(&keys, "ik2 step").map_err(|e| e.at(format_args!("step at {pos}")))?;
        let at = (self.lane, one);
        (self.last_logits, self.markov) = (LastRows::of(Held::Step(at), &self.steps[&at]), 0);
        let (picks, ids) = self.tokens(1, if n == 0 { 0 } else { n as usize + 1 })?;
        if n == 0 {
            self.took(1, [nch; 2], 1, t);
        } else {
            (self.width, self.guessed) = (1, true);
            (self.step_ms, self.step_chunks) = (t.elapsed().as_secs_f64() * 1e3, [nch; 2]);
        }
        let tok = picks.first().copied().ok_or("a step without its token")?;
        Ok((tok, ids.into_iter().skip(1).collect()))
    }

    /// The drafts a step at position `pos` can check: none without a drafter or where the block
    /// would leave the context.
    // TODO(proof #1217): room(pos) > 0 => pos + room(pos) + 1 <= max_ctx.
    pub(crate) fn drafts_at(&self, pos: u64) -> usize {
        let block = self.model.drafter.as_ref().map_or(0, |g| g.c.block);
        if block > 0 && pos + block <= self.model.plan.max_ctx { block as usize - 1 } else { 0 }
    }

    /// One drafting step: the drafter's block behind `tok` at position `pos`, the check of its first
    /// `n` drafts and their context. The drafts, and the arg-max behind `tok` and every draft: row `i`'s
    /// holds where the drafts before it were the picks of the rows before them. The caller says how
    /// many rows it kept ([`Self::kept`]).
    pub(crate) fn draft_step(&mut self, tok: i32, pos: u64, n: u64) -> std::result::Result<(Vec<i32>, Vec<i32>), Failed> {
        let fits = (1..=self.drafts_at(pos) as u64).contains(&n);
        let g = self.model.drafter.as_ref().filter(|_| fits).ok_or_else(|| format!("no {n} drafts at position {pos}"))?;
        let words = Self::drafting_words(g, tok, pos, self.markov)?;
        // (the experts have no pass of every width)
        let rows = pieces::WIDTHS.into_iter().find(|&w| w > n).ok_or("no step that wide")?;
        let nch = self.step_chunks(pos + rows - 1);
        let keys = Self::drafting(nch, rows);
        self.ensure(&keys)?;
        let t = Instant::now();
        self.upload(&words.each_ref().map(|(n, w)| (*n, w.as_slice())))?;
        self.run_steps(&keys, "ik2 drafting step").map_err(|e| e.at(format_args!("drafting step at {pos}")))?;
        let at = (self.lane, StepKey::Check(nch, rows));
        self.last_logits = LastRows::of(Held::Step(at), &self.steps[&at]);
        let (picks, mut drafts) = self.tokens(n as usize + 1, n as usize + 1)?;
        drafts.remove(0);
        if let Some(t) = drafts.iter().find(|&&t| t < 0 || t as u64 >= self.model.d.vocab_out) {
            return Err(format!("drafting step at {pos}: draft {t} outside the vocabulary").into());
        }
        self.markov = 0;
        self.took(1, [nch, self.step_chunks(pos)], rows, t);
        Ok((drafts, picks))
    }

    /// A step of `rows` rows of each of `n` lanes ran since `t` over `chunks` context chunks, the second
    /// what one row reads there.
    fn took(&mut self, n: usize, chunks: [u64; 2], rows: u64, t: Instant) {
        (self.width, self.guessed) = (rows as u32, false);
        (self.step_ms, self.step_chunks) = (t.elapsed().as_secs_f64() * 1e3, chunks);
        self.pace.took(n, chunks[0], rows, self.step_ms);
    }

    /// The drafts of a step at `pos` that the lane (`at`; `None`: the only one) takes alone, `room` at
    /// most ([`Pace::drafts`]).
    pub(super) fn choose(&self, at: Option<Place>, seen: Option<&DraftBudget>, pos: u64, room: usize, left: usize) -> u64 {
        self.pace.drafts(seen, room as u64, left, &|n| self.own_ready(at, pos, n))
    }

    /// The guesses for the drafter to make beside a plain step at `pos` ([`DraftBudget::look`]).
    pub(super) fn look(&self, seen: Option<&DraftBudget>, pos: u64, room: usize, left: usize) -> u64 {
        let ready = || draft::COUNTS.iter().any(|&n| self.own_ready(None, pos, n).0);
        seen.map_or(0, |b| b.look(room as u64, left, ready()))
    }

    /// What the last step, of one lane alone, took of its request's time ([`Pace::spent`]); one with guesses
    /// beside it what it was measured to take, half as long again as a plain one at most.
    pub(super) fn spent(&self) -> StepTook {
        let took = self.pace.spent(self.width.into(), self.step_chunks);
        if self.guessed { StepTook { ms: self.step_ms.clamp(took.plain, 1.5 * took.plain), ..took } } else { took }
    }

    /// Of the step at position `pos` that ran last `rows` rows are part of the reply: the readers take
    /// them before the next step writes over them.
    pub(super) fn read_step(&mut self, pos: usize, rows: usize) -> Result<()> {
        let session = self.session.as_mut().expect("an open engine has a session");
        self.readers.step(session, pos, self.width, rows).map_err(|e| format!("step taps: {e}"))
    }

    pub(super) fn bind_capture(&mut self) -> Result<Option<crate::engine::insight::direct::decode_capture::Capture>> {
        self.model.capture.take().map(|plan| taps::bind_capture(plan, &self.model, &self.bufs, self.hbm).map_err(Into::into)).transpose()
    }

    pub(super) fn capture_step(&mut self, capture: &mut crate::engine::insight::direct::decode_capture::Capture, pos: usize, input: &[i32], output: &[i32]) -> Result<()> {
        let step = crate::engine::insight::direct::Step { lane: 0, pos, width: self.width, committed: input.len(), odd: false };
        capture.step(self.session(), step, input, output, &[]).map_err(Into::into)
    }

    /// What the lane loop says of the lanes, for their readers. `of`: where the last step left its rows.
    pub(super) fn tell(&mut self, event: LaneEvent<'_>, of: StepPlanes) {
        if let (Some(taps), Some(session)) = (&mut self.lane_taps, &mut self.session) {
            taps.told(session, event, of);
        }
    }

    /// The words the host writes for a drafting step at position `pos` behind `tok`, by name.
    fn drafting_words(g: &MtpGeom, tok: i32, pos: u64, markov: u64) -> Result<[(&'static str, Vec<u64>); 4]> {
        let seen = |windowed| mtp_ctx_seen(pos, g.c.window, windowed);
        Ok([
            ("cursor", vec![pos]),
            ("mt_anchor", vec![u64::try_from(tok).map_err(s)?]),
            ("mt_ctl", vec![pos, seen(false), seen(true), 0, 0, 0, 0, 0]),
            ("mt_fidx", vec![markov; g.c.block as usize]),
        ])
    }

    fn turn_uses(&self, turns: &[Turn], rows: u64) -> Vec<StepUse> {
        let nch = turns.iter().map(|t| self.step_chunks(t.pos + rows - 1)).max().unwrap_or(1);
        let set = turns.iter().fold(0, |set, t| set | 1 << t.lane);
        let lane = |t: &Turn| Some(Place::Lane(t.lane));
        let mut uses: Vec<StepUse> = turns.iter().filter(|t| t.drafts).map(|t| (lane(t), StepKey::Block(self.step_chunks(t.pos + rows - 1), rows))).collect();
        if uses.len() > 1 {
            uses = vec![(None, StepKey::Blocks(nch, rows, set))];
        }
        uses.push((None, StepKey::Lanes(nch, rows, set)));
        uses.extend(turns.iter().zip((0..).step_by(rows as usize)).filter(|(t, _)| t.follow).map(|(t, at)| (lane(t), StepKey::Taps(rows, at))));
        uses
    }

    /// Prepares the first `count` of the steps the lanes want ([`plan::wanted_steps`]) while there is room
    /// for them and for the prompts' programs, until `stop` says that a request has come.
    pub(super) fn prepare_lanes(&mut self, count: usize, stop: &mut dyn FnMut() -> bool) -> Result<()> {
        // (one more of the largest has room beside it: requests bring steps of their own)
        let prompts = if count > plan::CORE_STEPS { PROMPT_PAGES.saturating_sub(self.prompt.values().map(Step::pages).sum()) } else { 0 };
        let room = 2 * LARGEST_STEP + prompts;
        let (lanes, most) = (self.model.plan.lanes, self.most_rows());
        for (nch, n, rows) in plan::wanted_steps(lanes, most, self.max_chunks).into_iter().take(count) {
            for set in plan::sets(n, lanes) {
                let own = (Some(Place::Lane(set.trailing_zeros() as usize)), if rows == 1 { Self::plain(self.model.drafter.is_some(), nch) } else { StepKey::Check(nch, rows) });
                let at = if n == 1 { own } else { (None, StepKey::Lanes(nch, rows, set)) };
                if self.steps.contains_key(&at) || self.session().free_command_pages() < room {
                    continue;
                }
                if stop() {
                    return Ok(());
                }
                self.ensure_uses(&[at])?;
                if n > 1 && rows > 1 {
                    self.ensure_uses(&[(None, StepKey::Blocks(nch, rows, set))])?;
                }
            }
        }
        Ok(())
    }

    /// Prepares the steps of a request that goes on at `pos`, plain and with every count of drafts, and those of
    /// the next longer context, while nothing has to make room for them and until `stop` says that a request
    /// has come. A reply then prepares none of them (#716).
    // TODO(proof #1217): no program is released for one that is only likely.
    pub(super) fn prepare_near(&mut self, pos: u64, stop: &mut dyn FnMut() -> bool) -> Result<()> {
        if self.model.drafter.is_none() {
            return Ok(());
        }
        let last = self.model.plan.max_ctx.saturating_sub(1);
        let mut quiet = false;
        for pos in [pos, pos + self.model.d.chunk] {
            let nch = self.step_chunks(pos.min(last));
            let steps = std::iter::once(vec![StepKey::Kept(nch)]).chain(draft::COUNTS.iter().rev().map(|&n| Self::drafting(nch, n + 1).to_vec()));
            for keys in steps {
                if keys.iter().all(|&k| self.steps.contains_key(&(self.lane, k))) {
                    continue;
                }
                // (one that sends its next request at once must not wait for this)
                quiet = quiet || crate::engine::direct_host::idle_long_enough(stop);
                if !quiet || stop() || self.session().free_command_pages() < LARGEST_STEP {
                    return Ok(());
                }
                self.ensure(&keys)?;
            }
        }
        Ok(())
    }

    /// Whether the step of `rows` rows of each of `turns` is prepared, and the context chunks it reads.
    pub(super) fn shared_ready(&self, turns: &[Turn], rows: u64) -> (bool, u64) {
        let uses = self.turn_uses(turns, rows);
        let step = uses.iter().find(|u| matches!(u.1, StepKey::Lanes(..)));
        let nch = step.map_or(0, |u| if let StepKey::Lanes(nch, ..) = u.1 { nch } else { 0 });
        (step.is_some_and(|u| self.steps.contains_key(u)), nch)
    }

    /// The same of a step at `pos` with `n` drafts that the lane takes alone.
    pub(super) fn own_ready(&self, lane: Option<Place>, pos: u64, n: u64) -> (bool, u64) {
        let rows = pieces::WIDTHS.into_iter().find(|&w| w > n).unwrap_or(1);
        let nch = self.step_chunks(pos + rows - 1);
        let ready = |k: &StepKey| self.steps.contains_key(&(lane, *k));
        (if n == 0 { [StepKey::Kept(nch), StepKey::One(nch)].iter().any(ready) } else { Self::drafting(nch, rows).iter().all(ready) }, nch)
    }

    /// One step of `rows` rows of each of `turns`, in the order of their lanes: what each lane's rows
    /// read behind its last token, and the picks behind all of them. Row `r` of lane `turns[i]` is row
    /// `i * rows + r` of the step ([`Self::logits_of`]).
    // TODO(proof #1217): every row lies inside the context, and the lanes rise.
    pub(super) fn lanes_step(&mut self, turns: &[Turn], rows: u64) -> std::result::Result<Vec<(Vec<i32>, Vec<i32>)>, Failed> {
        if turns.windows(2).any(|w| w[0].lane >= w[1].lane) || turns.iter().any(|t| t.pos + rows > self.model.plan.max_ctx || (t.drafts && self.drafts_at(t.pos) == 0)) {
            return Err(format!("no shared step of {rows} rows for {turns:?}").into());
        }
        let uses = self.turn_uses(turns, rows);
        self.ensure_uses(&uses)?;
        let t0 = Instant::now();
        let mut words: Vec<(Option<Place>, &str, Vec<u64>)> = vec![];
        let joined = uses.iter().any(|u| matches!(u.1, StepKey::Blocks(..)));
        for t in turns {
            let lane = Some(Place::Lane(t.lane));
            if t.drafts || joined {
                let g = self.model.drafter.as_ref().ok_or("a load without a drafter")?;
                // (a lane that drafts none has a part in the block all the same: its token, at a place
                // every context has)
                let (pos, markov) = if t.drafts { (t.pos, t.markov) } else { (1, 0) };
                words.extend(Self::drafting_words(g, t.tok, pos, markov)?.map(|(n, w)| (lane, n, if n == "cursor" { vec![t.pos] } else { w })));
            } else {
                let mut ids = vec![0; rows as usize];
                ids[0] = u64::try_from(t.tok).map_err(s)?;
                words.extend([(lane, "ids", ids), (lane, "cursor", vec![t.pos])]);
            }
        }
        self.upload_of(words.iter().map(|(lane, n, w)| (*lane, *n, w.as_slice())))?;
        self.run_uses(&uses, "ik2 lanes step").map_err(|e| e.at(format_args!("shared step of {rows} rows")))?;
        self.last_logits = uses.iter().find(|u| matches!(u.1, StepKey::Lanes(..))).and_then(|u| LastRows::of(Held::Step(*u), &self.steps[u]));
        // The picks and every lane's rows, in one transfer.
        let picks = self.span(plan::READOUT)?;
        let ids = turns.iter().map(|t| Ok((self.own(Some(Place::Lane(t.lane)), "ids")?.address() - picks.address()) as usize)).collect::<Result<Vec<_>>>()?;
        let end = ids.last().ok_or("a step of no lanes")? + 4 * rows as usize;
        let (hbm, off) = (self.hbm, picks.address() - self.hbm.address());
        let raw = self.session().download_range(hbm, off, end as u64).map_err(|e| format!("read the tokens of a step: {e}"))?;
        let read = |at: usize| -> Vec<i32> { raw[at..][..4 * rows as usize].as_chunks::<4>().0.iter().map(|&b| i32::from_le_bytes(b)).collect() };
        let vocab = self.model.d.vocab_out;
        let out = turns.iter().zip(ids).enumerate().map(|(i, (t, at))| {
            let drafts = if t.drafts { read(at).split_off(1) } else { vec![] };
            if let Some(x) = drafts.iter().find(|&&x| x < 0 || x as u64 >= vocab) {
                return Err(format!("lane {} drafts {x}, outside the vocabulary", t.lane));
            }
            Ok((drafts, read(4 * i * rows as usize)))
        });
        let out = out.collect::<Result<Vec<_>>>()?;
        if let Some(StepKey::Lanes(nch, ..)) = uses.iter().map(|u| u.1).find(|k| matches!(k, StepKey::Lanes(..))) {
            self.took(turns.len(), [nch; 2], rows, t0);
        }
        Ok(out)
    }

    /// Of the last drafting step `rows` rows are part of the reply: the next block starts from the
    /// last of them.
    // TODO(proof #1217): the row is one the last pass wrote: 0 <= markov < its rows.
    pub(crate) fn kept(&mut self, rows: usize) {
        self.markov = (rows as u64).saturating_sub(1);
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
            "prompt programs: {} uses, {} command pages in all, {free} of {total} free; steps and tiles of the load: {}",
            self.pages.len(),
            self.pages.values().sum::<usize>(),
            self.programs,
        )];
        for (name, sp) in spans {
            let at = sp.subspan(row * 2 * hid, 2 * hid).map_err(s)?;
            let (hbm, off) = (self.hbm, at.address() - self.hbm.address());
            let raw = self.session().download_range(hbm, off, 2 * hid).map_err(s)?;
            out.push(format!("{name} row {row}: {}", summary(&raw)));
        }
        if let Some(sp) = self.last_logits.as_ref().map(|l| l.at) {
            let (hbm, off) = (self.hbm, sp.address() - self.hbm.address());
            let n = 2 * self.model.d.vocab_out;
            let raw = self.session().download_range(hbm, off, n).map_err(s)?;
            out.push(format!("head logits: {}", summary(&raw)));
        }
        Ok(out)
    }

    /// Writes every non-weight buffer of the step (the head of a K/V cache, ring or history) to
    /// `dir/<name>.bin`.
    pub(crate) fn dump(&mut self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        // In the order the step first touches them, so the first file that differs from a
        // reference names the first operation that went wrong.
        let names: Vec<(String, String, u64)> = self
            .dtypes
            .iter()
            .filter(|(n, _)| plan::class(&self.model.d, n) != plan::Class::Weight)
            .map(|(n, t)| {
                let b = self.model.plan.buffers.get(n).copied().unwrap_or(0);
                let state = matches!(plan::class(&self.model.d, n), plan::Class::Cache | plan::Class::Ring);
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

    /// Patch content digest when `--steer` is loaded, `None` otherwise.
    pub(super) fn steer_digest(&self) -> Option<[u64; 2]> {
        self.steer.as_ref().map(|st| st.plan.digest)
    }

    /// Validated steering plan when `--steer` is loaded, `None` otherwise.
    pub(super) fn steer_plan(&self) -> Option<&SteerPlan> {
        self.steer.as_ref().map(|st| &st.plan)
    }

    /// Uploads `doses` (one scalar per active slot in the upcoming launch) to `steer_dose` when
    /// any slot differs from the last written value. Invalidates cached slots (`NaN`) before the
    /// upload so a failed H2D transfer never leaves a stale cached dose.
    // TODO(proof #1217): every slot `[0..doses.len())` in `steer_dose` holds the exact
    // requested dose before launch, and any H2D error invalidates the cached slots.
    pub(super) fn steer_set_doses(&mut self, doses: &[f32]) -> Result<()> {
        let Some(st) = &mut self.steer else {
            return Ok(());
        };
        if doses.is_empty() || doses.len() > st.written.len() {
            return Err(format!("steering doses length {} out of range (1..={})", doses.len(), st.written.len()));
        }
        if st.written[..doses.len()].iter().zip(doses).all(|(a, b)| a.to_bits() == b.to_bits()) {
            return Ok(());
        }
        let dose_span = *self.bufs.get(plan::STEER_DOSE).ok_or("no step buffer steer_dose")?;
        let need = DOSE_CELL_BYTES * doses.len() as u64;
        if dose_span.bytes() < need {
            return Err(format!("steer_dose too small: {} < {need}", dose_span.bytes()));
        }
        let off = dose_span.address().checked_sub(self.hbm.address()).ok_or("steer_dose outside arena")?;
        let mut raw = Vec::with_capacity(need as usize);
        for &d in doses {
            raw.extend_from_slice(&direct_steer::dose_cell_bytes(d));
        }
        for slot in &mut st.written[..doses.len()] {
            *slot = f32::NAN;
        }
        let hbm = self.hbm;
        self.session
            .as_mut()
            .expect("an open engine has a session")
            .upload_range(hbm, off, &raw)
            .map_err(|e| format!("write steering doses: {e}"))?;
        if let Some(st) = &mut self.steer {
            st.written[..doses.len()].copy_from_slice(doses);
        }
        Ok(())
    }

    /// Evaluates the `Mode::Auto` prompt-boundary verdict on relative row `rel_row` of the last
    /// drained prompt tile (`steer_in` holds the exact unsteered BF16 residual of `steer_app`).
    // TODO(proof #1217): `rel_row` lies within `steer_in` (`(rel_row + 1) * 2 * hid <= steer_in.bytes()`).
    pub(super) fn steer_eval_auto(&mut self, reading: Option<usize>, rel_row: usize) -> Result<AutoVerdict> {
        let Some(st) = &self.steer else {
            return Err("auto steering verdict requested without --steer".into());
        };
        let hid = self.model.d.hid;
        let row_bytes = 2 * hid;
        let in_span = self.span(plan::STEER_IN)?;
        let byte_off = (rel_row as u64).checked_mul(row_bytes).ok_or("steer_in row offset overflow")?;
        if byte_off + row_bytes > in_span.bytes() {
            return Err(format!("auto steering relative row {rel_row} out of range for steer_in ({} bytes)", in_span.bytes()));
        }
        let patch = st.plan.steering.patch.clone();
        let hbm = self.hbm;
        let off = (in_span.address() - hbm.address()) + byte_off;
        let raw = self.session().download_range(hbm, off, row_bytes).map_err(|e| format!("read steer_in row {rel_row}: {e}"))?;
        direct_steer::eval_prompt_verdict(&patch, reading, &raw)
    }

    /// When `GAUDIUM_STEER_VERIFY=1`, reads back `rows` rows of `steer_in` and `A{sl}_out` after a
    /// drained decode/draft/shared step and verifies `y = bf16(x - dose * (x . r) * r)` bit-for-bit.
    pub(super) fn verify_steer_step(&mut self, rows: u32, doses_per_slot: &[f32]) -> Result<()> {
        let (sl, dir, verify) = match &self.steer {
            Some(st) if st.verify => (st.plan.layer, st.plan.steering.patch.layers[st.plan.steering.patch.trigger].dir.direction.clone(), true),
            _ => return Ok(()),
        };
        if !verify {
            return Ok(());
        }
        let slots = doses_per_slot.len();
        if slots == 0 || !usize::try_from(rows).is_ok_and(|r| r > 0 && r.is_multiple_of(slots)) {
            return Err(format!("GAUDIUM_STEER_VERIFY invalid shape: rows={rows}, slots={slots}"));
        }
        let rows_per_slot = rows as usize / slots;
        let hid = self.model.d.hid as usize;
        let bytes = rows as u64 * 2 * self.model.d.hid;
        let raw = self.download(plan::STEER_IN, bytes)?;
        let out = self.download(&format!("A{sl}_out"), bytes)?;
        let mut row_doses = Vec::with_capacity(rows as usize);
        for &d in doses_per_slot {
            row_doses.extend(std::iter::repeat_n(d, rows_per_slot));
        }
        direct_steer::verify_rows_exact("ik2-direct", &raw, &out, hid, &dir, &row_doses)?;
        if let Some(st) = &mut self.steer {
            st.verified_steps += 1;
        }
        Ok(())
    }

    /// Before a step, with nothing in flight ([`Counters::before_step`]).
    pub(super) fn before_step(&mut self) -> Result<()> {
        let session = self.session.as_mut().ok_or("the Direct session is closed")?;
        self.reports.before_step(session).map_err(s)
    }

    /// The error of a load that ends with `why` on this open card, which is closed.
    pub(super) fn ends(&mut self, why: String) -> String {
        let why = match self.session.as_mut() {
            Some(session) => crate::engine::direct_refusal::settled(why, session),
            None => why,
        };
        crate::engine::direct_owner::load_failed(why, self.close(Left::Whole))
    }

    /// Releases every program where the session still can, drains and closes it.
    pub(crate) fn close(&mut self, left: Left) -> Result<()> {
        let Some(mut session) = self.session.take() else { return Ok(()) };
        if let Some(st) = self.steer.as_ref().filter(|st| st.verified_steps > 0) {
            eprintln!(
                "[ik2-direct] GAUDIUM_STEER_VERIFY: {} steps verified with 0 mismatches",
                st.verified_steps
            );
        }
        if self.verbose {
            self.pace.steps().for_each(|line| eprintln!("[ik2-direct] {line}"));
            eprintln!("[ik2-direct] {:.1} s of preparation", self.programs.spent.as_secs_f64());
        }
        let looked = reports::last_look(&mut session);
        // The readers settle before a program or the session is released.
        let readers = self.readers.close();
        let lanes = self.lane_taps.take().map_or(Ok(()), LaneTaps::close);
        let vision = self.vision.take();
        let steps = std::mem::take(&mut self.steps).into_values().chain(std::mem::take(&mut self.prompt).into_values());
        let closed = close_lanes(
            session,
            left,
            readers,
            lanes,
            |session| {
                let released = vision.map_or(Ok(()), |vision| vision.release(session));
                steps.fold(released, |released, step| both(released, step.release(session, &mut self.routes))).map_err(s)
            },
            |session| reports::end(session, looked).map_err(s),
        );
        self.owner.live.set_phase("idle", "closed");
        closed
    }
}

// TODO(proof #1217): the session always closes after the readers and after any allowed releases.
fn close_lanes<S>(
    mut session: S,
    left: Left,
    readers: Result<()>,
    lanes: Result<()>,
    release: impl FnOnce(&mut S) -> Result<()>,
    close: impl FnOnce(S) -> Result<()>,
) -> Result<()> {
    let readers = both(readers, lanes);
    let released = left.verified(|| release(&mut session));
    both(both(readers, released), close(session)).map_err(s)
}

// TODO(proof #1217): both initial load and replay clear every mutable buffer and no weight.
fn reset_names<'a>(d: &'a IkDims, p: &'a Plan) -> impl Iterator<Item = &'a String> {
    p.buffers.keys().filter(|n| plan::class(d, n) != plan::Class::Weight)
}

impl Drop for Engine {
    fn drop(&mut self) {
        if let Err(e) = self.close(Left::Whole) {
            eprintln!("[ik2-direct] close: {e}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preparation_capacity_fallback_requires_a_successful_rollback() {
        for (cause, capacity) in [
            ("insufficient free shared HBM command pages", true),
            ("invalid packet length or count", true),
            ("insufficient contiguous Compact MME table pages", true),
            (NO_WORDS, true),
            ("program verification failed", false),
        ] {
            for release_fails in [false, true] {
                let shortage = format!("Inkling 2 step program 1: {cause}");
                let mut released = Vec::new();
                let error = finish_preparation(Err(shortage.clone()), vec![0], |programs| {
                    released.extend(programs);
                    if release_fails { Err("release of program 0 failed".into()) } else { Ok(()) }
                }).unwrap_err();

                assert_eq!(released, [0]);
                assert_eq!(no_room(&error), capacity && !release_fails, "{error}");
                if release_fails {
                    assert!(error.starts_with(&shortage) && error.contains("release of program 0 failed"), "{error}");
                } else {
                    assert_eq!(error, shortage);
                }
            }
        }
    }

    #[test]
    fn preparation_rollback_failure_is_not_a_clean_load_refusal() {
        use crate::engine::direct_refusal::{is_refused, settled, Session};

        struct Settles;
        impl Session for Settles {
            fn settle(&mut self) -> Result<()> { Ok(()) }
            fn close(self) -> Result<()> { Ok(()) }
        }

        let shortage = "insufficient free shared HBM command pages";
        for release_fails in [false, true] {
            let error = finish_preparation(Err(shortage.into()), 0, |_| {
                if release_fails { Err("release of an earlier program failed".into()) } else { Ok(()) }
            }).unwrap_err();
            assert_eq!(is_refused(&settled(error, &mut Settles)), !release_fails);
        }

        assert_eq!(finish_preparation(Ok(()), 0, |_| panic!("rolled back a complete step")), Ok(0));
    }

    #[test]
    fn cleanup_errors_keep_inkling_from_retrying_a_failed_rollback() {
        let no_pages = "insufficient free shared HBM command pages";
        let undone = |released: Result<()>| finish_preparation(Err(no_pages.into()), (), |()| released).unwrap_err();
        assert!(no_room(&undone(Ok(()))));

        let released = all([Err("DAG release failed"), Err("route release failed")]).map_err(s);
        let left = undone(released);
        assert!(!no_room(&left));
        assert_eq!(left, format!("{no_pages} (also failed, release what was prepared: DAG release failed; then route release failed)"));
    }

    /// The end of a load gives the card back as one without room, on a session that settles, only where the
    /// preparation that found none was rolled back whole and what was released for it is gone.
    #[test]
    fn cleanup_errors_of_a_rollback_never_end_a_load_as_refused() {
        use crate::engine::direct_refusal::{is_refused, settled, Session};
        use g2cf_exec::packets::PacketError;
        struct Settles;
        impl Session for Settles {
            fn settle(&mut self) -> Result<()> { Ok(()) }
            fn close(self) -> Result<()> { Ok(()) }
        }
        let undone = |why: &str, released: Result<()>| finish_preparation(Err(why.into()), (), |()| released).unwrap_err();
        let ends = |e: String| settled(format!("Inkling 2 Direct lanes: {e}"), &mut Settles);
        for no_pages in ["insufficient free shared HBM command pages".to_string(), PacketError::CommandSpace.to_string(), PacketError::Length.to_string(), NO_WORDS.to_string()] {
            assert!(no_room(&no_pages));
            assert!(is_refused(&ends(undone(&no_pages, Ok(())))), "{no_pages}");
            let left = ends(undone(&no_pages, Err("a program is lost".into())));
            assert!(!is_refused(&left) && !no_room(&left) && left.contains(&no_pages) && left.contains("a program is lost"), "{left}");
            // the release of older programs for this one
            for made in [true, false] {
                assert_eq!(room_made(&no_pages, Ok(made)), Ok(made));
            }
            let left = room_made(&no_pages, Err("an old step is lost".into())).unwrap_err();
            assert!(left.starts_with(&no_pages) && left.contains("an old step is lost") && !no_room(&left), "{left}");
            assert!(!is_refused(&settled(left, &mut Settles)));
        }
    }

    #[test]
    fn cleanup_errors_from_inkling_readers_releases_and_session() {
        for left in [Left::Whole, Left::Refused] {
            let names = ["reader close failed", "lane tap close failed", "step release failed", "session close failed"];
            for failures in 0..1 << names.len() {
                let error = |i: usize| {
                    if failures & (1 << i) == 0 { Ok(()) } else { Err(names[i].to_string()) }
                };
                let mut calls = Vec::new();
                let closed = close_lanes(&mut calls, left, error(0), error(1), |calls| {
                    calls.push("release");
                    error(2)
                }, |calls| {
                    calls.push("close");
                    error(3)
                });
                match left {
                    Left::Whole => assert_eq!(calls, ["release", "close"]),
                    Left::Refused => assert_eq!(calls, ["close"]),
                }
                let errors: Vec<_> = names.iter().enumerate()
                    .filter(|&(i, _)| (i != 2 || left == Left::Whole) && error(i).is_err())
                    .map(|(_, &name)| name)
                    .collect();
                assert_eq!(closed, if errors.is_empty() { Ok(()) } else { Err(errors.join("; then ")) });
            }
        }
    }

    /// A folder with the mini checkpoint's description, the headers of its two weight files, and a load of it.
    fn mini_checkpoint(name: &str) -> (Options, String, String) {
        use crate::model_spec::INKLING2_PREFIX;
        use crate::engine::inkling2::{mtp::tests::MTP_JSON, tests::mini_config};
        let dir = std::env::temp_dir().join(format!("gaudium-ik2-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let config = mini_config().replacen('{', &format!("{},", MTP_JSON.strip_suffix('}').unwrap()), 1);
        std::fs::write(dir.join("config.json"), config).unwrap();
        let drafter = r#"{"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#.to_string();
        let experts = (0..24).flat_map(|l| ["w13", "w2"].map(|w| format!(r#""{INKLING2_PREFIX}layers.{l}.mlp.experts.{w}_weight":{{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#)));
        let model = format!("{{{}}}", experts.collect::<Vec<_>>().join(","));
        let options = Options {
            model_dir: dir,
            kernels_dir: "kernels".into(),
            h6: "h6".into(),
            precision: WeightPrecision::Bf16,
            max_ctx: 2 * IK_CHUNK,
            hbm_budget: 96 << 30,
            draft: false,
            lanes: 1,
            keep: LaneKeep::default(),
            probes: None,
            nic: false,
            images: None,
            verbose: false,
            dump: false,
            parent: None,
            steer: None,
        };
        (options, model, drafter)
    }

    /// The plan opens every weight file, so a damaged header is refused with no card in sight, and a file that
    /// changed while the load waited for its card is refused behind the grant.
    #[test]
    fn a_damaged_or_changed_file_is_refused() {
        use crate::engine::{direct_load::up_to_the_grant::file, inkling2::mtp::MTP_FILE};
        let (load, model, drafter) = mini_checkpoint("files");
        let dir = load.model_dir.clone();
        let options = |draft| Options { draft, ..load.clone() };
        let parts = [("model.safetensors", "open the checkpoint", &model), (MTP_FILE, "open the drafter", &drafter)];
        let sound = || parts.iter().for_each(|(name, _, header)| std::fs::write(dir.join(name), file(header, 4)).unwrap());
        for (name, part, header) in parts {
            for (bytes, want) in [(file("{", 4), "json"), (file(header, 3), "out of range"), (vec![0; 3], "too small")] {
                sound();
                std::fs::write(dir.join(name), bytes).unwrap();
                let e = describe(&options(true)).err().unwrap();
                assert!(e.contains(part) && e.contains(want), "{name}: {e}");
            }
            sound();
            let m = describe(&options(true)).unwrap();
            let files = m.files.unwrap();
            assert_eq!((files.drafters.len(), m.drafter.is_some()), (1, true));
            files.unchanged().unwrap();
            // (longer by a byte, so that it is noticed whatever the clock of the file system does)
            std::fs::write(dir.join(name), file(header, 5)).unwrap();
            assert!(files.unchanged().unwrap_err().contains("changed after its header was checked"), "{name}");
        }
        sound();
        assert!(describe(&options(false)).unwrap().files.unwrap().drafters.is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The default order of the decode steps comes from the load as it was resolved.
    #[test]
    fn a_load_unlike_the_measured_one_launches_its_steps_as_listed() {
        use crate::engine::{direct_load::up_to_the_grant::file, inkling2::mtp::MTP_FILE};
        let (load, model, drafter) = mini_checkpoint("order");
        std::fs::write(load.model_dir.join("model.safetensors"), file(&model, 4)).unwrap();
        std::fs::write(load.model_dir.join(MTP_FILE), file(&drafter, 4)).unwrap();
        let order = |o: Options| describe(&o).unwrap().step_order;
        let (bf16, fp8) = (WeightPrecision::Bf16, WeightPrecision::HybridMoeFp8);
        for draft in [false, true] {
            for (precision, lanes, most) in [(bf16, 1, 528_384), (bf16, 2, 135_168), (bf16, 4, 69_632), (fp8, 1, 262_144)] {
                for (max_ctx, want) in [(2 * IK_CHUNK, StepOrder::Critical), (most, StepOrder::Critical), (most + IK_CHUNK, StepOrder::Listed)] {
                    assert_eq!(order(Options { draft, precision, lanes, max_ctx, ..load.clone() }), want, "{precision:?} {lanes} {max_ctx} {draft}");
                }
            }
            for (precision, lanes) in [(bf16, 3), (bf16, 8), (fp8, 2), (fp8, 4)] {
                assert_eq!(order(Options { draft, precision, lanes, max_ctx: 2 * IK_CHUNK, ..load.clone() }), StepOrder::Listed, "{precision:?} {lanes} {draft}");
            }
        }
        assert_eq!(order(Options { precision: WeightPrecision::Auto, ..load.clone() }), StepOrder::Critical);
        assert_eq!(order(Options { dump: true, ..load.clone() }), StepOrder::Listed);
        std::fs::remove_dir_all(&load.model_dir).unwrap();
    }

    /// Rows of pictures that follow each other go up as one, and those behind the tile not at all.
    #[test]
    fn neighbouring_rows_of_pictures_are_one_upload() {
        let row = |v: u16| vec![v; 2];
        let rows: Vec<_> = [3, 4, 7, 8, 9, 256].map(|at| (at, row(at as u16))).into();
        let shown: Vec<_> = rows.iter().map(|(at, r)| (*at, r.as_slice())).collect();
        assert_eq!(picture_runs(&shown, 256), [(3, vec![3, 3, 4, 4]), (7, vec![7, 7, 8, 8, 9, 9])]);
        assert_eq!(picture_runs(&shown, 8), [(3, vec![3, 3, 4, 4]), (7, vec![7, 7])]);
        assert!(picture_runs(&[], 256).is_empty());
    }

    #[test]
    fn rapid_reset_excludes_all_weight_bytes() {
        use crate::engine::inkling2::{packer::IkExpertFmt, tests::mini};
        let d = IkDims::from_spec(&mini(), plan::MAX_TILE).unwrap()
            .with_routed(true, vec![IkExpertFmt::W4; 24]).with_pieces();
        let p = plan::build(&d, IK_CHUNK, plan::MAX_TILE).unwrap();
        let names: BTreeSet<_> = reset_names(&d, &p).map(String::as_str).collect();
        assert!(names.contains("ids") && !names.contains("W_head"));
        let saved: u64 = p.buffers.iter().filter(|(n, _)| !names.contains(n.as_str()))
            .map(|(_, &bytes)| bind::up(bytes).unwrap()).sum();
        assert_eq!(saved, p.weights);
    }

    /// Standard Inkling 2 Mini host memory accounting across W4/W8 experts, BF16 vs FP8 banks,
    /// MTP drafter on/off, vision tower on/off (`Hold::Own` and `Hold::Lent`), single-lane vs
    /// multi-lane, and tight host/cgroup admission boundaries.
    #[test]
    fn host_steps_account_for_weights_experts_drafter_vision_and_lanes() {
        use super::super::draft::tests::drafting;
        use super::super::image::tests::inkling;
        use crate::engine::inkling2::{
            packer::IkExpertFmt,
            tests::mini,
            vision::{tests::{spec as vis_spec, CONFIG as VIS_CONFIG}, IkvDims},
        };
        use crate::engine::lane_media::LaneImages;
        use crate::engine::EngineConfig;
        use crate::hostmem::{peak, Group, HostMemory};

        let mini_dims = |all_w4: bool, fp8_banks: bool| {
            let fmts = (0..24)
                .map(|l| if !all_w4 && l % 6 == 5 { IkExpertFmt::W8 } else { IkExpertFmt::W4 })
                .collect();
            IkDims::from_spec(&mini(), plan::MAX_TILE)
                .unwrap()
                .with_routed(true, fmts)
                .with_pieces()
                .with_fp8_banks(fp8_banks)
        };

        let ctx = 4 * IK_CHUNK;
        let threads = 32;
        let d_mix = mini_dims(false, false);
        let d_fp8 = mini_dims(false, true);
        let d_w4 = mini_dims(true, true);
        let p_mix = plan::build(&d_mix, ctx, plan::MAX_TILE).unwrap();
        let p_fp8 = plan::build(&d_fp8, ctx, plan::MAX_TILE).unwrap();
        let p_w4 = plan::build(&d_w4, ctx, plan::MAX_TILE).unwrap();

        let head = p_mix.buffers["W_head"];
        assert_eq!(head, d_mix.vocab_pad * d_mix.hid * 2);
        let made = made_on_host(&d_mix, &p_mix);
        assert!(made.contains(&[head, 0]));
        assert!(made.contains(&[p_mix.buffers["tau"], p_mix.buffers["tau"]]));
        let embed = p_mix.buffers["embed"];
        assert!(embed >= head);
        assert_eq!(made.iter().filter(|m| m[0] >= head).count(), 1);

        let steps_mix = host_steps(&d_mix, &p_mix, None, threads).unwrap();
        let steps_fp8 = host_steps(&d_fp8, &p_fp8, None, threads).unwrap();
        let steps_w4 = host_steps(&d_w4, &p_w4, None, threads).unwrap();
        assert_eq!(steps_mix, steps_fp8);
        assert_eq!(steps_mix.len(), 2);
        assert_eq!(steps_mix[0].what, "packing and sending weights");
        assert_eq!(steps_mix[1].what, "packing and sending routed experts");
        assert_eq!((steps_mix[0].keeps, steps_mix[1].keeps), (0, 0));

        let layer_bytes = |d: &IkDims, layer: usize| -> u64 {
            banks::sources(&banks::graph(d, layer).unwrap())
                .unwrap()
                .into_iter()
                .map(|(b, _)| b.bytes)
                .sum()
        };
        let w4_layer = layer_bytes(&d_mix, 0);
        let w8_layer = layer_bytes(&d_mix, 5);
        assert!(w8_layer > w4_layer);
        assert_eq!(steps_mix[1].scratch, w8_layer + sending(threads));
        assert_eq!(steps_w4[1].scratch, w4_layer + sending(threads));

        let p_long = plan::build(&d_fp8, 256 * IK_CHUNK, plan::MAX_TILE).unwrap();
        assert_eq!(p_long.buffers["tau"], 256 * IK_CHUNK * 4);
        assert!(made_on_host(&d_fp8, &p_long).contains(&[p_long.buffers["tau"], p_long.buffers["tau"]]));

        let d_draft = drafting(true);
        let p_draft = plan::build(&d_draft, ctx, plan::MAX_TILE).unwrap();
        assert!(p_draft.buffers.contains_key("mtw_fold"));
        let steps_draft = host_steps(&d_draft, &p_draft, None, threads).unwrap();
        assert_eq!(steps_draft.len(), 2);
        assert!(
            steps_draft[0].scratch >= steps_fp8[0].scratch + head,
            "drafter holds W_head ({head}) alive during draft::weights: {} vs {}",
            steps_draft[0].scratch,
            steps_fp8[0].scratch
        );
        let p1_plain = peak(&host_steps(&d_fp8, &p_fp8, None, 1).unwrap()).0;
        let p1_draft = peak(&host_steps(&d_draft, &p_draft, None, 1).unwrap()).0;
        assert!(p1_draft >= p1_plain + head, "{p1_draft} vs {p1_plain} + {head}");

        let dims_vis = IkvDims::from_config_json(VIS_CONFIG).unwrap();
        let make_images = |patches, hold| Images {
            spec: vis_spec(),
            dims: dims_vis,
            tower: inkling(patches),
            hold,
        };
        let img_own = make_images(8188, Hold::Own);
        let img_lent = make_images(8188, Hold::Lent);
        let st_own = img_own.host_stage();
        let st_lent = img_lent.host_stage();
        assert_eq!(st_own.what, "loading the vision tower");
        assert!(st_own.keeps > 0 && st_own.keeps == st_lent.keeps);
        assert!(st_own.scratch >= st_lent.scratch);

        let steps_vis = host_steps(&d_draft, &p_draft, Some(&img_own), threads).unwrap();
        assert_eq!(steps_vis.len(), 3);
        assert_eq!(steps_vis[2], st_own);

        let p_lanes = plan::build_lanes(&d_draft, ctx, plan::MAX_TILE, 4, LaneKeep { slots: 2, ..Default::default() }).unwrap();
        let steps_lanes = host_steps(&d_draft, &p_lanes, Some(&img_own), threads).unwrap();
        assert_eq!(steps_lanes, steps_vis);

        let mut cfg = EngineConfig::new("model".into(), "kernels".into());
        cfg.vision_max_patches = 8188;
        let shelf = LaneImages::stage(&cfg, &img_own.spec);
        assert!(shelf.keeps > 0 && shelf.scratch == 0);
        let mut with_shelf = steps_lanes.clone();
        with_shelf.push(shelf);
        let (peak_with_shelf, _) = peak(&with_shelf);
        let kept_total = st_own.keeps + shelf.keeps;
        assert!(peak_with_shelf >= kept_total && peak_with_shelf >= peak(&steps_lanes).0);

        let huge_shelf = Stage { what: shelf.what, keeps: 8 << 30, scratch: 0 };
        let mut with_huge = steps_lanes.clone();
        with_huge.push(huge_shelf);
        assert_eq!(peak(&with_huge), (st_own.keeps + (8 << 30), shelf.what));

        for (label, steps) in [
            ("plain", &steps_fp8),
            ("drafter", &steps_draft),
            ("vision+shelf", &with_shelf),
        ] {
            let (need, what) = peak(steps);
            assert!(need > 0, "{label}");
            assert_eq!(HostMemory::of_host(need).admit_load(steps), Ok(()), "{label}");
            let err = HostMemory::of_host(need - 1).admit_load(steps).unwrap_err();
            assert!(err.contains(what), "{label}: {err}");
            let cgroup = HostMemory {
                host_available: 256 << 30,
                groups: vec![Group { limit: Some(need), high: None, in_use: Some(1) }],
                unread: None,
            };
            let cg_err = cgroup.admit_load(steps).unwrap_err();
            assert!(cg_err.contains("control group limit") && cg_err.contains(what), "{label}: {cg_err}");
            let cgroup_ok = HostMemory {
                host_available: 256 << 30,
                groups: vec![Group { limit: Some(need + 4096), high: None, in_use: Some(4096) }],
                unread: None,
            };
            assert_eq!(cgroup_ok.admit_load(steps), Ok(()), "{label}");
        }
    }
}

#[cfg(feature = "rapid-family")]
pub(crate) mod rapid;

//! The one-lane engine of the Qwen3 family on its card: load, requests, drafting and teardown.
//!
//! Own the SCAL session on a single thread for the entire lifetime of the
//! model. A disconnect cancels at a drained boundary. A device or teardown
//! failure retires the engine, including its optional NIC workers.
use super::{
    runtime,
    spec::{SpecConfig, SpecInfo, SpecMethod},
    Drafter, ModelSpec,
};
use crate::engine::shared::drafts::{dflash2::DFlash2, dspine::DSpine};
use crate::engine::shared::spec::DraftTokens;
use crate::{
    engine::direct_calibrate::Calibration,
    engine::direct_close::{keep_closed, owner_ended, Teardown},
    engine::direct_image::ImageLimits,
    engine::direct_plans::{made_of, Plans},
    engine::mem_report::MemReport,
    engine::qwen3::{prefix_cache::PrefixStats, KV_CHUNK},
    engine::rope::{Positions, RopePlan},
    engine::{
        generation_events, lm_head::LmHeadPrecision, EmbedOpts, EmbedReport, EngineConfig, GenEngine,
        GenParams, GenReport, GenerationCancel,
    },
    live_report::{LaunchEvent, LaunchSink, LiveReporter, ProfileHandle},
    model_spec::ModelFamily,
    graph::DataType,
    decisions::KvDtype,
    vision::{PreparedImage, VisionReport, VisionSpec},
};
use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, SyncSender},
        Arc,
    },
    thread::{self, JoinHandle},
    time::Duration,
};

pub(super) type Reply<T> = std::result::Result<T, String>;

/// Where a verify step's chain comes from.
pub(super) enum Proposals {
    /// A block drafter's proposals, computed on the card.
    Drafter { draft: PathBuf, block: Drafter },
    /// A DFusion seed: the host's learned head supplies `width` proposals
    /// per step. No drafter checkpoint, program, weight or cache is loaded.
    Seed { width: u64 },
    /// No drafter: every step is the target's own K=0 step, on a seed's programs without its
    /// verify width.
    Plain,
    /// The load embeds texts and generates nothing: the prompt programs alone, without a readout.
    /// Behind the first `deep` layers they add rows of the images (`VisionSpec::deepstack`).
    Embed { deep: usize },
}

impl Proposals {
    pub fn seed(&self) -> Option<u64> {
        match self {
            Self::Seed { width } => Some(*width),
            _ => None,
        }
    }
    /// Whether the load holds the target's programs alone.
    pub fn target_only(&self) -> bool {
        !matches!(self, Self::Drafter { .. })
    }
    /// Whether the load runs the verify step of `rows` rows (the anchor and its proposals).
    // TODO(proof #1217): every width a request is admitted with has its programs.
    pub fn verifies(&self, rows: u32) -> bool {
        match self {
            Self::Drafter { block, .. } => rows > 1 && block.widths().contains(&u64::from(rows - 1)),
            Self::Seed { width } => width + 1 == u64::from(rows),
            Self::Plain | Self::Embed { .. } => false,
        }
    }
    /// The drafter of the load.
    pub fn drafter(&self) -> Option<&Drafter> {
        match self {
            Self::Drafter { block, .. } => Some(block),
            _ => None,
        }
    }
    pub fn name(&self) -> &'static str {
        match self {
            Self::Seed { .. } => "DFusion seed",
            Self::Drafter { block, .. } => block.name(),
            Self::Plain => "K=0",
            Self::Embed { .. } => "embeddings",
        }
    }
    /// The programs and their layout for `model` at context `ctx`. `tall`: a long BF16 load runs
    /// 512-row prompt tiles ([`settle`]); a long FP8 load always does.
    #[cfg(test)]
    pub fn layout(
        &self,
        model: &ModelSpec,
        ctx: u64,
        cache: bool,
        tall: bool,
    ) -> super::Result<(
        Vec<(u32, crate::graph::GraphBuilder)>,
        super::layout::Layout,
    )> {
        self.layout_observed(model, ctx, cache, tall, crate::nic::options::get().observatory, super::nic::watched(model))
    }

    /// [`Self::layout_observed_steered`] without steering.
    #[cfg(test)]
    pub(super) fn layout_observed(
        &self,
        model: &ModelSpec,
        ctx: u64,
        cache: bool,
        tall: bool,
        observed: bool,
        watch: Option<u64>,
    ) -> super::Result<(
        Vec<(u32, crate::graph::GraphBuilder)>,
        super::layout::Layout,
    )> {
        self.layout_observed_steered(model, ctx, cache, tall, observed, watch, None)
    }

    /// The layout with or without the observatory, and with the steering of a layer. Where the
    /// observatory's reader can take either of two rows, the one-row steps write them in turn, so the
    /// programs of the two parities differ.
    // TODO(proof #1217): the parity of the load is set before its programs are counted,
    // and no step writes a row its reader cannot reach.
    pub(super) fn layout_observed_steered(
        &self,
        model: &ModelSpec,
        ctx: u64,
        cache: bool,
        tall: bool,
        observed: bool,
        watch: Option<u64>,
        steer_layer: Option<usize>,
    ) -> super::Result<(
        Vec<(u32, crate::graph::GraphBuilder)>,
        super::layout::Layout,
    )> {
        let keep = |t: u32| t != 512 || tall || model.fp8_weights;
        let (gs, mut layout) = match self {
            Self::Drafter { block, .. } => {
                let mut gs = super::drafter_graphs(model, block, super::program_context(ctx));
                gs.retain(|(t, _)| keep(*t));
                let layout = super::layout::Layout::plan_ctx_steered(&gs, cache, ctx, model, steer_layer)?;
                (gs, layout)
            }
            Self::Embed { deep } => {
                let gs = super::embed_graphs(model, super::program_context(ctx), *deep);
                let layout = super::layout::Layout::plan_seed_ctx(&gs, false, ctx, model)?;
                (gs, layout)
            }
            Self::Seed { .. } | Self::Plain => {
                if !super::whole_pages(ctx) {
                    return Err("unsupported Direct Qwen3.8 context".into());
                }
                let mut gs = super::seed_graphs(model, super::program_context(ctx));
                gs.retain(|(t, _)| keep(*t));
                let layout = super::layout::Layout::plan_seed_ctx_steered(&gs, cache, ctx, model, steer_layer)?;
                (gs, layout)
            }
        };
        layout.split_k0 = observed && !layout.packs() && crate::engine::insight::direct::observer::steps_rows(layout.hidden_row());
        if let Some(layer) = watch {
            layout.watch(layer.try_into()?)?;
        }
        if !super::commands::measured_load(model) {
            // A screen asks for many contexts, and again for those that are refused.
            static BILLS: Plans<super::step::Bill> = Plans::new(512);
            let source = match self {
                Self::Drafter { block, .. } => format!("{block:?}"),
                Self::Seed { width } => format!("seed {width}"),
                Self::Plain => "plain".into(),
                Self::Embed { deep } => format!("embed {deep}"),
            };
            // TODO(proof #1217): the key holds everything the graphs and the layout are made of.
            let key = format!("{source} {cache} {ctx} {tall} {} {watch:?} {steer_layer:?} {model:?}", layout.split_k0);
            layout.bill = Some(BILLS.get(key, || super::step::bill(&gs, &layout, |t| self.verifies(t)))?);
        }
        Ok((gs, layout))
    }
}

pub(super) struct Load {
    pub remote: Option<Arc<crate::engine::shared::worker_remote::Remote>>,
    pub cfg: EngineConfig,
    pub proposals: Proposals,
    pub model: ModelSpec,
    pub vision: Option<VisionSpec>,
    pub h6: PathBuf,
    pub nic: Option<PathBuf>,
    pub teardown: Teardown,
    /// The forms of the load's positions (`--rope-scaling`): the model's own, and past them the
    /// extension its card gives when the context reaches beyond the model's own.
    pub rope: RopePlan,
    /// An FP8 calibration load reads its prompts and generates nothing.
    pub calib: Option<Calibration>,
    /// Loaded steering plan (when `--steer` is configured).
    pub steer: Option<crate::engine::direct_steer::SteerPlan>,
    /// The cards that read prompts together, if this is one of them.
    pub group: Option<crate::engine::multi_card::relay::Group>,
}

pub(super) struct Prepared {
    pub profile: ProfileHandle,
    pub ledger: [u64; 5],
    pub tapped: bool,
}
pub(super) enum Event {
    Token(i32),
    Preview(Vec<i32>, u64),
    SteerVerdict(crate::engine::direct_steer::AutoVerdict),
    Launch(LaunchEvent),
    /// The reply, its vision report and the load's prompt reuse counters after it.
    Done(Box<GenReport>, Option<VisionReport>, Option<PrefixStats>),
    Rejected(String),
}
pub(super) struct Request {
    pub prompt: Vec<u32>,
    pub images: Vec<PreparedImage>,
    pub params: GenParams,
    pub stop: Arc<AtomicBool>,
    pub reply: mpsc::Sender<Reply<Event>>,
    pub report_launches: bool,
    pub max_new: usize,
    pub widths: Vec<u64>,
    /// The form of this request's positions (`RopePlan::choose`).
    pub positions: Positions,
    /// Live steering dose cell (`f32` bits) for local steered 1-lane requests (`None` when
    /// `--steer` is off or when running behind a remote worker link).
    pub steer_dose: Option<Arc<std::sync::atomic::AtomicU32>>,
    /// Single-read initial steering dose + cache mark (used when `remote` is `None`).
    pub init_steer_dose: f32,
    pub steer_mark: Option<crate::engine::qwen3::prefix_cache::ImageId>,
    /// Optional Phase-1 `Mode::Auto` probe `(reading, verdict_row)` (local 1-lane).
    pub steer_auto: Option<(Option<usize>, usize)>,
}

impl Request {
    pub(super) fn forward_launches(&self, live: &LiveReporter) -> Option<LaunchFeed> {
        if !self.report_launches {
            return None;
        }
        let profile = live.profile_handle();
        let reply = self.reply.clone();
        profile.set_launch_sink(Some(Box::new(move |ev| {
            let _ = reply.send(Ok(Event::Launch(*ev)));
        })));
        Some(LaunchFeed { profile, sink: None })
    }
}

/// Restores the caller's sink after generation, or clears the owner's
/// forwarding sink when the request ends. The latter must release its channel
/// sender before the owner sends the final reply or exits with an error.
pub(super) struct LaunchFeed {
    profile: ProfileHandle,
    sink: Option<LaunchSink>,
}

impl LaunchFeed {
    fn take(profile: &ProfileHandle) -> Option<Self> {
        let sink = profile.take_launch_sink()?;
        Some(Self { profile: profile.clone(), sink: Some(sink) })
    }
}

impl Drop for LaunchFeed {
    fn drop(&mut self) {
        self.profile.set_launch_sink(self.sink.take());
    }
}

/// What the owner of a load is asked.
pub(super) enum Ask {
    Generate(Box<Request>),
    Embed(runtime::Embedding),
}

struct Engine {
    max_ctx: u64,
    rope: RopePlan,
    model: ModelSpec,
    vision: Option<VisionSpec>,
    limits: ImageLimits,
    pending: Vec<PreparedImage>,
    /// The images of every text of the next embedding batch.
    pending_texts: Vec<Vec<PreparedImage>>,
    last: Option<VisionReport>,
    prefix: Option<PrefixStats>,
    widths: Vec<u64>,
    // A DFusion seed verifier: `widths` is its one loaded width (none without a drafter).
    seed: bool,
    /// What proposes, and the format of the drafter's weights.
    proposed: (&'static str, Option<DataType>),
    ready: Prepared,
    tx: Option<SyncSender<Ask>>,
    owner: Option<JoinHandle<Reply<()>>>,
    teardown: Teardown,
    calib: Option<Calibration>,
    is_remote: bool,
    steer: Option<Arc<crate::steer::Steering>>,
    steer_plan: Option<crate::engine::direct_steer::SteerPlan>,
}

// TODO(proof #1217): only the qualified dense model and matching
// draft block can select a replay program. Refuse unrepresented options.
fn admit<'a>(cfg: &'a EngineConfig, setup: &'a SpecConfig) -> Reply<(&'a Path, Vec<u64>)> {
    admit_owner(cfg)?;
    let (draft_model, name, of_block): (_, _, &[u64]) = match &setup.method {
        SpecMethod::DSpine { draft_model } => (draft_model, "DSpine", &[15, 7]),
        SpecMethod::DFlash2 { draft_model } => (draft_model, "DFlash2", &[7]),
        _ => {
            return Err(format!(
                "Direct Qwen3 does not support --spec {} (requires a DSpine or DFlash2 drafter or a DFusion seed)",
                setup.method_name()
            ));
        }
    };
    // (several lanes verify the drafts of all in one step of one width)
    let of_block = if cfg.lanes > 1 { &[crate::engine::qwen3::DIRECT_LANE_WIDTH] } else { of_block };
    let mut widths = setup.draft_k.clone();
    if widths.is_empty() {
        widths = of_block.to_vec()
    }
    widths.sort_unstable_by(|a, b| b.cmp(a));
    widths.dedup();
    if !widths.iter().all(|k| of_block.contains(k)) {
        return Err(format!("Direct {name} proposes {} tokens a step, not {widths:?}", of_block.iter().rev().map(u64::to_string).collect::<Vec<_>>().join(" or ")));
    }
    Ok((draft_model, widths))
}

// The single-owner options, common to DSpine, a DFusion seed and a load without a drafter, which
// alone takes several lanes.
fn admit_owner(cfg: &EngineConfig) -> Reply<()> {
    cfg.step.check_direct_step_flags("Direct Qwen3")?;
    if !super::supported_context(cfg.max_ctx) {
        return Err(format!(
            "Direct Qwen3 serves a context of a multiple of {KV_CHUNK} positions up to {}; --max-ctx {} is not one",
            super::REACH,
            cfg.max_ctx
        ));
    }
    // TODO(proof #1217): lanes with a drafter are as many as a step verifies the drafts of;
    // embeddings accept any memory-planned parallel slot count >= 1 (#1213), checked in `qualify`.
    let most = match &cfg.spec {
        None => None,
        Some(_) if seeded(cfg) => Some(1),
        Some(_) => Some(super::batch::MOST_DRAFTING),
    };
    if cfg.lanes == 0 || most.is_some_and(|m| cfg.lanes > m) {
        return Err(format!(
            "Direct Qwen3 runs up to 64 lanes, up to {} with a drafter and one with a DFusion seed, not {}",
            super::batch::MOST_DRAFTING,
            cfg.lanes
        ));
    }
    if !matches!(cfg.kv_dtype, KvDtype::KvBf16 | KvDtype::KvFp8) {
        let asked = match cfg.kv_dtype {
            KvDtype::KvK8v4 => "k8v4",
            _ => "this K/V format",
        };
        return Err(format!("Direct Qwen3 does not support --kv-cache {asked}: needs BF16 or FP8 K/V (#447)"));
    }
    if cfg.lm_head == LmHeadPrecision::Fp8Amax {
        return Err("Direct Qwen3 does not support --lm-head fp8-amax: it scales by powers of two only (--lm-head fp8)".into());
    }
    if cfg.kv_calibrate {
        return Err("Direct Qwen3 does not support --kv-calibrate: Direct K/V scale calibration and reload are pending (#785)".into());
    }
    if cfg.kv_scales.as_ref().is_some_and(|p| p.as_os_str() != "auto") {
        return Err("Direct Qwen3 does not support --kv-scales: Direct computes FP8 K/V scales analytically and reads no K/V scale table (#785)".into());
    }
    if cfg.lanes <= 1 && cfg.prefix_slots > 1 {
        return Err(format!(
            "Direct Qwen3 keeps at most one resident prefix on one lane (got {} slots; pass --prefix-cache 1 or use multiple lanes)",
            cfg.prefix_slots
        ));
    }
    if cfg.weight_patch.is_some() || !cfg.live_patches.is_empty() {
        return Err("Direct Qwen3 does not support weight patches here".into());
    }
    if cfg.q4_save_prefill.is_some() || cfg.q4_resume_prefill.is_some() {
        return Err("Direct Qwen3 does not support --q4-save-prefill or --q4-resume-prefill".into());
    }
    Ok(())
}

/// Whether the target's K/V caches hold FP8.
fn kv8(kv: KvDtype) -> bool {
    matches!(kv, KvDtype::KvFp8)
}

/// Whether the configuration selects the target-only DFusion seed verifier.
fn seeded(cfg: &EngineConfig) -> bool {
    matches!(
        cfg.spec.as_ref().map(|s| &s.method),
        Some(SpecMethod::DFusion)
    )
}

// TODO(proof #1217): a seed verifies one fixed width, 7 or 15, on
// the qualified dense target, and names no drafter checkpoint or option.
fn seed(cfg: &EngineConfig) -> Reply<(u64, ModelSpec)> {
    let width = seed_shape(cfg)?;
    Ok((width, target(cfg, "DFusion seed")?))
}

// The seed's own options, before its checkpoint is read.
pub(super) fn seed_shape(cfg: &EngineConfig) -> Reply<u64> {
    admit_owner(cfg)?;
    let Some(setup) = cfg.spec.as_ref().filter(|_| seeded(cfg)) else {
        return Err("a Direct Qwen3.8 seed verifier needs the DFusion method".into());
    };
    let width = match setup.draft_k.as_slice() {
        [] => 7,
        [k @ (7 | 15)] => *k,
        _ => return Err("a Direct Qwen3.8 DFusion seed verifies one width, 7 or 15".into()),
    };
    if cfg.step.draft_fp8.is_some()
        || cfg.step.draft_head.is_some()
        || cfg.step.draft_fp8_act.is_some()
        || cfg.step.draft_fp8_calibrate.is_some()
    {
        return Err("a Direct Qwen3.8 DFusion seed has no drafter precision".into());
    }
    Ok(width)
}

/// The width and target of the seed verifier this configuration selects.
pub(crate) fn seed_descriptor(cfg: &EngineConfig) -> Reply<(u64, ModelSpec)> {
    seed(cfg)
}

/// The fixed verify width of the target-only DFusion seed verifier this
/// configuration selects: 7 unless the method pins 15. Fails for any other
/// method, model, precision or owner option.
pub fn seed_width(cfg: &EngineConfig) -> Reply<u64> {
    seed(cfg).map(|(width, _)| width)
}

// The qualified dense target at the requested weight and K/V precision.
fn target(cfg: &EngineConfig, what: &str) -> Reply<ModelSpec> {
    let mut model = qualify(crate::engine::model_spec(&cfg.model_dir)?, cfg, what)?;
    // A missing or foreign activation table fails here, before the card is opened.
    // TODO(proof #1217): every layer of an FP8 load has the scales of its four sites, and
    // the plan, the programs and the weights keep the same blocks in BF16.
    if model.fp8_weights {
        let path = crate::engine::fp8_pack::act_path_of(cfg);
        model.bf16_sites = crate::engine::fp8_pack::q3_scales(&path, &cfg.model_dir, &super::emitted(&model))
            .map_err(|e| format!("{e} (on the Direct engine: `gaudium --fp8-calibrate --model <dir> --prompt-file <f> --q3-direct <h6>`)"))?
            .1;
    }
    // TODO(proof #1217): no load is planned past the positions its `--rope-scaling` gives.
    RopePlan::new(&model.rope_facts(), cfg.rope_scaling)?.check_ctx(cfg.max_ctx, KV_CHUNK)?;
    // Validate any configured steering patch before acquiring the card.
    let _ = crate::engine::direct_steer::resolve_patch(cfg.steer_file.as_ref(), &model)?;
    Ok(model)
}

/// `model` with the values its caches hold beside BF16 keys: FP8 ones where they are `asked` for, else BF16.
// TODO(proof #1217): a load has FP8 values exactly where `fp8_values` of its model says so, and
// only where they were asked for; with FP8 K/V `bf16_values` is never set.
pub(crate) fn with_values(model: ModelSpec, asked: Option<bool>) -> Reply<ModelSpec> {
    let bf16 = model.fp8_weights && model.kv_dtype == KvDtype::KvBf16 && asked != Some(true);
    let model = ModelSpec { bf16_values: bf16, ..model };
    if asked == Some(true) && !super::fp8_values(&model) {
        return Err("--kv-cache bf16-fp8 needs FP8 weights, and a model whose heads have kernels for FP8 values. Add --precision fp8, or take --kv-cache bf16".into());
    }
    Ok(model)
}

/// The name of a request of `model` in the live report: its family's, or that of the checkpoint
/// which holds a decoder of the family beside other parts.
pub(crate) fn label(model: &ModelSpec) -> &'static str {
    match model.family {
        _ if model.minicpm_o.is_some() => "MiniCPM-o Direct-SCAL",
        ModelFamily::Qwen35Dense => "Qwen3.8 Direct-SCAL",
        ModelFamily::Qwen35Moe => "Qwen3.6 Direct-SCAL",
        _ => "Qwen3 Direct-SCAL",
    }
}

/// Refuses a target Direct Qwen3 has no programs or no memory figures for. The sizes measured on
/// the card take every format, context and lane count of this engine. A model of the other sizes
/// kernels are built for runs BF16 or FP8 weights over BF16 or FP8 K/V, on one lane or several, at any context:
/// its programs are counted from the checkpoint.
// TODO(proof #1217): a model of unmeasured sizes passes with K/V its attention reads
// (`takes_kv8`), and one no kernel is built for never.
pub(crate) fn qualify(mut model: ModelSpec, cfg: &EngineConfig, what: &str) -> Reply<ModelSpec> {
    crate::engine::direct_target::check_weights(&model)?;
    crate::engine::fp8_graph::check_gguf_precision(cfg.precision, &model)?;
    let fp8 = cfg
        .precision
        .dense_fp8(model.fp8_quantized)
        .ok_or_else(|| format!("Direct {what} supports BF16 and FP8 weights"))?;
    let embeds = embeds(&model, cfg);
    let family = match model.family {
        ModelFamily::Qwen3 | ModelFamily::Qwen35Dense => !model.is_moe(),
        ModelFamily::Qwen35Moe => model.is_moe(),
        _ => false,
    };
    if !family {
        return Err(format!("Direct {what} needs a Qwen3 or Qwen3.8 text model, or a Qwen3.6 one with experts, not {:?}", model.family));
    }
    if model.is_moe() {
        let missing = [
            (embeds, "embeddings"),
            (cfg.spec.as_ref().is_some_and(|s| !matches!(s.method, SpecMethod::DFlash2 { .. })), "a drafter but DFlash2"),
            (cfg.moe_form == crate::decisions::IkMoeForm::IkMoeDense, "the dense form of the experts (--moe-form dense)"),
            (cfg.moe_cache_mb + cfg.moe_cache_host_mb > 0, "an expert cache"),
        ];
        if let Some((_, what)) = missing.iter().find(|(on, _)| *on) {
            return Err(format!("Direct Qwen3.6 with routed experts does not support {what} yet"));
        }
        super::batch::passes(cfg.lanes)?;
    }
    // A model whose tokens fill no whole blocks of 128 has rows on the card behind its vocabulary.
    // The readout that keeps them out of a reply (`lm_head::add_lm_head`) is in the programs of one
    // lane, which a drafter's own readout and the programs of several lanes do not have yet.
    // TODO(proof #1217): no load passes whose programs score a reply's tokens without the tail rows.
    if model.tokens < model.vocab {
        let missing = [(cfg.lanes > 1, "several lanes"), (cfg.spec.is_some(), "a drafter"), (embeds, "embeddings")];
        if let Some((_, part)) = missing.iter().find(|(on, _)| *on) {
            return Err(format!(
                "Direct {what} does not support {part} yet for a model of {} tokens, which fill no whole blocks of 128 (#1559): one lane without a drafter serves it",
                model.tokens
            ));
        }
    }
    if model.minicpm_o.is_some() && cfg.vision_max_patches > 0 {
        return Err(format!(
            "Direct {what} does not read the images of a MiniCPM-o model yet (#1560): --no-vision, or --model-vision <id>=off, serves its text"
        ));
    }
    if embeds {
        if cfg.lanes == 0 {
            return Err("Direct embeddings require at least one parallel slot".into());
        }
        let missing = [
            (kv8(cfg.kv_dtype), "FP8 K/V"),
            (cfg.steer_file.is_some(), "activation steering"),
            (super::commands::measured(&model), "this model"),
        ];
        if let Some((_, what)) = missing.iter().find(|(on, _)| *on) {
            return Err(format!("Direct embeddings do not support {what} yet"));
        }
        if cfg.spec.is_some() {
            return Err("an embedding model generates nothing, so it takes no drafter".into());
        }
    } else if cfg.lanes > 64 {
        return Err(format!(
            "Direct Qwen3 runs up to 64 lanes, up to {} with a drafter and one with a DFusion seed, not {}",
            super::batch::MOST_DRAFTING,
            cfg.lanes
        ));
    }
    let own = cfg.spec.as_ref().is_some_and(|s| matches!(s.method, SpecMethod::DFlash2 { .. }));
    let dspine = !own && cfg.spec.as_ref().is_some_and(|s| matches!(s.method, SpecMethod::DSpine { .. }));
    // TODO(proof #1217): a DSpine drafter runs the format that was named, and BF16 without a name.
    if dspine && (cfg.step.draft_fp8 == Some(true)) != fp8 && (!fp8 || super::commands::measured(&model)) {
        let (has, only) = if fp8 { ("FP8", "--draft-fp8 1") } else { ("BF16", "--draft-fp8 0, or none") };
        return Err(format!("Direct {what} runs its drafter beside {has} weights in {has} only so far: name it with {only}"));
    }
    if !super::commands::measured(&model) {
        if !super::catalog::made::built(&model) {
            return Err(format!(
                "Direct {what} has no kernels for a model of {} channels with {} query and {} key heads of {}",
                model.hidden, model.n_heads, model.n_kv_heads, model.head_dim
            ));
        }
        let missing = [
            (kv8(cfg.kv_dtype) && !super::step::pages::takes_kv8(&model), "FP8 K/V"),
            (
                cfg.vision_max_patches > 0 && !embeds && VisionSpec::from_model_dir(&cfg.model_dir).is_err(),
                "images (it has no vision tower: --no-vision, or --model-vision <id>=off, serves its text)",
            ),
        ];
        let missing: Vec<_> = missing.iter().filter(|(on, _)| *on).map(|(_, what)| *what).collect();
        if !missing.is_empty() {
            return Err(format!(
                "Direct {what} does not support {} yet for a model of {} layers and {} channels",
                missing.join(", "), model.n_layers, model.hidden
            ));
        }
    }
    model.fp8_weights = fp8;
    model.is_embedding = embeds;
    // An FP8 output layer has FP8 layers below it and power-of-two
    // row scales, the only ones the channel table holds.
    if cfg.lm_head.is_fp8() && (embeds || cfg.lm_head == LmHeadPrecision::Fp8Amax) {
        return Err(format!("Direct {what} runs --lm-head fp8 when it generates text, not --lm-head {}{}", cfg.lm_head.name(), if embeds { " for embeddings" } else { "" }));
    }
    crate::engine::lm_head::resolve(cfg.lm_head, &mut model, false)?;
    with_values(ModelSpec { kv_dtype: cfg.kv_dtype, ..model }, cfg.kv_fp8_values)
}

/// Whether a load of `model` embeds texts: an embedding checkpoint, or any one it is asked of.
fn embeds(model: &ModelSpec, cfg: &EngineConfig) -> bool {
    model.is_embedding || cfg.embed_mode
}

/// Everything a load of `cfg` is refused for before its memory is planned: its context, lanes, formats,
/// readout, drafter and draft widths, its images, its steering and its readers. A load decides them with
/// the same functions ([`proposals`], [`vision`], [`taps_of`]). `nic`: whether it is given a staged NIC
/// profile.
pub(crate) fn admit_load(cfg: &EngineConfig, nic: bool) -> Reply<()> {
    let model = proposals(cfg)?.2;
    vision(cfg)?;
    let rope = RopePlan::new(&model.rope_facts(), cfg.rope_scaling)?;
    rope.check_ctx(cfg.max_ctx, KV_CHUNK)?;
    if cfg.lanes <= 1 || model.is_embedding {
        calibration(cfg, &model)?;
        group_of(cfg, &model, nic)?;
    }
    crate::engine::direct_steer::resolve_patch(cfg.steer_file.as_ref(), &model)?;
    runtime::taps_of(cfg, &model, nic).map(drop).map_err(|e| e.to_string())
}

/// The calibration a load of `cfg` measures, if it asks for one.
fn calibration(cfg: &EngineConfig, model: &ModelSpec) -> Reply<Option<Calibration>> {
    let calib = Calibration::of(cfg, model.fp8_weights)?.map(|c| if model.is_moe() { c } else { c.keeping_mlp() });
    if calib.is_some() && cfg.steer_file.is_some() {
        return Err(format!("{}: a calibration load takes no steering patch", crate::nic::options::STEER_FLAG));
    }
    Ok(calib)
}

/// The cards that read the prompts of a one-lane load of `cfg` together, if there are several; refused
/// for what they cannot do yet.
fn group_of(cfg: &EngineConfig, model: &ModelSpec, nic: bool) -> Reply<Option<crate::engine::multi_card::relay::Group>> {
    let group = crate::engine::multi_card::relay::Group::of_environment().map_err(|e| e.to_string())?;
    if let Some(group) = &group {
        let not_yet = [(seeded(cfg), "a DFusion seed"), (nic, "readouts"), (cfg.steer_file.is_some(), "steering"), (cfg.fp8_calibrate, "a calibration"), (model.is_embedding, "embeddings"), (crate::nic::options::get().capture_dir.is_some(), "decode capture")];
        group.check(&not_yet).map_err(|e| e.to_string())?;
    }
    Ok(group)
}

pub(super) fn proposals(cfg: &EngineConfig) -> Reply<(Proposals, Vec<u64>, ModelSpec)> {
    if seeded(cfg) {
        let (width, model) = seed(cfg)?;
        return Ok((Proposals::Seed { width }, vec![width], model));
    }
    if cfg.spec.is_none() {
        let model = plain_descriptor(cfg)?;
        let source = match model.is_embedding {
            true => Proposals::Embed { deep: vision(cfg)?.map_or(0, |vs| vs.deepstack.len()) },
            false => Proposals::Plain,
        };
        return Ok((source, vec![], model));
    }
    let (draft, widths, model, block) = descriptor(cfg)?;
    let draft = draft.to_path_buf();
    Ok((Proposals::Drafter { draft, block }, widths, model))
}

/// The vision tower of a load that takes images.
pub(super) fn vision(cfg: &EngineConfig) -> Reply<Option<VisionSpec>> {
    let vs = (cfg.vision_max_patches > 0).then(|| VisionSpec::from_model_dir(&cfg.model_dir)).transpose()?;
    if let Some(vs) = &vs {
        if !embeds(&crate::engine::model_spec(&cfg.model_dir)?, cfg) {
            vs.without_deepstack("Direct text generation")?;
        }
    }
    Ok(vs)
}

/// The target of a load without a drafter.
// TODO(proof #1217): a load without a drafter names no drafter option.
pub(crate) fn plain_descriptor(cfg: &EngineConfig) -> Reply<ModelSpec> {
    admit_owner(cfg)?;
    if cfg.step.draft_fp8.is_some()
        || cfg.step.draft_head.is_some()
        || cfg.step.draft_fp8_act.is_some()
        || cfg.step.draft_fp8_calibrate.is_some()
    {
        return Err("a drafter precision needs a drafter".into());
    }
    let mut model = target(cfg, "K=0")?;
    if model.is_embedding {
        // (the size of a packed tile: refused where it is no size, never replaced)
        crate::engine::embed::normalize_embed_batch(cfg.embed_batch)?;
    }
    if let Some(pooling) = cfg.embed_pooling {
        if !model.is_embedding {
            return Err("--pooling requires an embedding model (or --embeddings)".into());
        }
        model.pooling = pooling;
    }
    Ok(model)
}

// TODO(proof #1217): no explicit drafter precision, activation-scale, or calibration flag
// is silently dropped on Direct Qwen3; unsupported flags and invalid/missing DSpine FP8 tables are
// refused before target calibration or card acquisition.
pub(crate) fn descriptor(cfg: &EngineConfig) -> Reply<(&Path, Vec<u64>, ModelSpec, Drafter)> {
    let setup = cfg.spec.as_ref().ok_or("no drafter was named")?;
    let (draft, widths) = admit(cfg, setup)?;
    if cfg.step.draft_fp8_calibrate.is_some() {
        return Err(
            "Direct Qwen3 does not support --draft-fp8-calibrate (drafter FP8 activation calibration); pass an existing --draft-fp8-act table or omit it to use weight-derived scales"
                .into(),
        );
    }
    if cfg.step.draft_head.is_some() {
        return Err(
            "Direct Qwen3 ties the drafter readout precision to the drafter and does not support --draft-head"
                .into(),
        );
    }
    let bf16 = |model: &ModelSpec, name: &str| {
        if cfg.verbose && model.fp8_weights {
            eprintln!("[gaudium] Direct {name}: the drafter runs BF16 weights beside the FP8 model");
        }
    };
    let (model, mut block) = if matches!(setup.method, SpecMethod::DFlash2 { .. }) {
        if cfg.step.draft_fp8_act.is_some() {
            return Err(
                "Direct Qwen3 DFlash2 computes FP8 input scales from weights and does not support --draft-fp8-act"
                    .into(),
            );
        }
        let model = target(cfg, "DFlash2")?;
        let opened = DFlash2::open(draft, &model)?;
        opened.check_headers()?;
        let mut dc = opened.cfg;
        // (FP8 where it is asked for, beside every format of the model: the target alone makes tokens)
        dc.fp8 = cfg.step.draft_fp8 == Some(true);
        if !dc.fp8 {
            bf16(&model, "DFlash2");
        }
        (model, Drafter::DFlash2(dc))
    } else {
        let model = target(cfg, "DSpine")?;
        let fp8 = cfg.step.draft_fp8 == Some(true);
        if !fp8 {
            if cfg.step.draft_fp8_act.is_some() {
                return Err(
                    "--draft-fp8-act holds the scales of an FP8 drafter, and this one runs BF16: add --draft-fp8 1, or leave the table out"
                        .into(),
                );
            }
            bf16(&model, "DSpine");
        }
        let mut dc = DSpine::admit_headers(draft, &model)?;
        if fp8 {
            // Validate explicit `--draft-fp8-act` (or an existing default table) before target
            // calibration and card acquisition so missing/incomplete tables never fail late in upload.
            dc.load_fp8_act_table(draft, &cfg.step, true)?;
        }
        dc.fp8 = fp8;
        dc.fp8_head = fp8;
        dc.nvd = if fp8 { model.vocab } else { 0 };
        (model, Drafter::DSpine(dc))
    };
    block.plan(cfg.max_ctx)?;
    block.check_target(&model)?;
    Ok((draft, widths, model, block))
}

/// The model a load of `cfg` runs, with its formats, and whether its drafter runs FP8 weights.
pub(crate) fn admitted_formats(cfg: &EngineConfig) -> Reply<(ModelSpec, bool)> {
    match proposals(cfg)? {
        (Proposals::Drafter { block, .. }, _, model) => Ok((model, block.fp8())),
        (_, _, model) => Ok((model, false)),
    }
}

// TODO(proof #1217): classify each physical field once, independent
// of the number of logical views. The full plan includes page and line gaps.
pub(super) fn report(
    l: &super::layout::Layout,
    extra: u64,
    ledger: [u64; 5],
    plan: g2cf_exec::runtime::dag::StockCommandPlan,
) -> super::Result<MemReport> {
    use crate::decisions::HbmCat::*;
    let mut r = MemReport::new();
    let mut fields = l.fields.iter().collect::<Vec<_>>();
    fields.sort_unstable_by_key(|(_, f)| f.offset);
    let mut end = 0;
    for (name, field) in fields {
        if field.offset != end || field.bytes == 0 {
            return Err("invalid Direct memory span".into());
        }
        end = field
            .offset
            .checked_add(field.bytes)
            .ok_or("Direct memory span overflow")?;
        let draft = super::layout::drafter_field(name);
        // TODO(proof #1217): a seed plan reports no drafter byte.
        if l.seed && draft {
            return Err("drafter storage in a DFusion seed plan".into());
        }
        let (cat, part, boundary) = if field.offset < l.weight_bytes {
            (
                CatWeights,
                if name == super::layout::STEER_R {
                    "steer-direction"
                } else if super::layout::is_steer_workspace(name) {
                    "steer-workspace"
                } else if draft {
                    "drafter weights"
                } else {
                    "target weights"
                },
                l.weight_bytes,
            )
        } else if field.offset < l.state_end {
            if super::layout::kv(name) {
                (
                    CatKv,
                    if draft { "drafter KV" } else { "target KV" },
                    l.state_end,
                )
            } else {
                (CatCheckpoints, "recurrent and replay state", l.state_end)
            }
        } else {
            (
                CatScratch,
                if name == super::reuse::BACKUP {
                    "resident prefix"
                } else if name == super::layout::STEER_R {
                    "steer-direction"
                } else if super::layout::is_steer_workspace(name) {
                    "steer-workspace"
                } else if draft {
                    "drafter workspace"
                } else {
                    "step workspace"
                },
                l.bytes,
            )
        };
        if end > boundary {
            return Err("Direct field crosses a memory category".into());
        }
        r.add(cat, part, name, field.bytes);
        let next = end
            .checked_next_multiple_of(g2cf_exec::arena::CACHE_LINE)
            .ok_or("Direct HBM alignment overflow")?;
        if next > boundary {
            return Err("Direct HBM alignment crosses a memory category".into());
        }
        // KV counts the payload bytes. State occupies the rest of that region.
        r.add(
            if matches!(cat, CatKv) {
                CatCheckpoints
            } else {
                cat
            },
            "alignment",
            "padding",
            next - end,
        );
        end = next;
    }
    if end.checked_next_multiple_of(4096) != Some(l.bytes) {
        return Err("incomplete Direct HBM layout".into());
    }
    // The tail of the workspace is page aligned before the NIC allocation.
    r.add(CatScratch, "alignment", "workspace page", l.bytes - end);
    r.add(CatOther, "NIC readouts", "insight", extra);
    let raw = l
        .bytes
        .checked_add(extra)
        .ok_or("Direct HBM sum overflow")?;
    let full = raw
        .checked_next_multiple_of(4096)
        .ok_or("Direct HBM page overflow")?;
    let taken = super::runtime::reserved(l, full, plan)?;
    r.add(CatOther, "alignment", "pages", full - raw);
    r.add(
        CatOther,
        "SCAL command memory",
        "commands",
        taken.commands,
    );
    r.add(
        CatOther,
        "SCAL setup",
        "setup",
        taken.setup + taken.compact,
    );
    r.add(
        CatOther,
        "H6 coefficients",
        "coefficients",
        taken.coefficients,
    );
    let total = ledger
        .iter()
        .try_fold(0u64, |a, b| a.checked_add(*b))
        .ok_or("Direct ledger overflow")?;
    if r.totals() != ledger || !r.matches_plan(total) {
        return Err("Direct Qwen3 memory plan mismatch".into());
    }
    Ok(r)
}

/// The largest memory plan of a load of `model` with `ctx` positions, one lane, no drafter and no images.
pub(crate) fn plain_report(model: &ModelSpec, ctx: u64) -> Reply<MemReport> {
    let mut cfg = EngineConfig::new(Default::default(), Default::default());
    cfg.max_ctx = ctx;
    cfg.vision_max_patches = 0;
    use crate::engine::fp8_graph::WeightPrecision;
    cfg.precision = if model.fp8_weights { WeightPrecision::Fp8 } else { WeightPrecision::Bf16 };
    let model = qualify(model.clone(), &cfg, "memory plan")?;
    let plans = runtime::plans(&cfg, &model, &Proposals::Plain, false, Some(false)).map_err(|e| e.to_string())?;
    plans.into_iter().map(|p| p.report).max_by_key(MemReport::total_bytes).ok_or_else(|| "missing Direct plans".into())
}

pub(crate) fn serving_plans(
    cfg: &EngineConfig,
    nic: bool,
    images: Option<bool>,
) -> Reply<Vec<MemReport>> {
    Ok(planned_sessions(cfg, nic, images)?.into_iter().map(|p| p.report).collect())
}

fn planned_sessions(cfg: &EngineConfig, nic: bool, images: Option<bool>) -> Reply<Vec<runtime::Planned>> {
    use crate::engine::direct_hbm::{card_dram_for, no_room, placement_of};
    static PLANS: Plans<Vec<runtime::Planned>> = Plans::new(64);
    let (source, widths, model) = proposals(cfg)?;
    let tower = [cfg.model_dir.join("preprocessor_config.json")];
    let trace = crate::engine::direct_trace::traced();
    let key = format!("{nic} {images:?} {widths:?} {model:?} {trace} {}", made_of(cfg, &tower));
    let plans = PLANS.get(key, || runtime::plans(cfg, &model, &source, nic, images).map_err(|e| e.to_string()))?;
    if let Some(card) = card_dram_for(placement_of(cfg))? {
        if let Some(required) = plans.iter().map(|p| p.required_free).max().filter(|&need| need > card) {
            return Err(no_room(format!("Direct Qwen3 needs {required} bytes with the configured SCAL pools, card has {card}")));
        }
    }
    Ok(plans)
}
/// The prefix parking a load of `cfg` plans (`--prefix-park-gb`), as `(slots, rows per slot)`
/// for its worker (`(0, 0)`: nothing is parked).
// TODO(proof #1217): the worker of several lanes is told the shelves its parent admitted.
pub(crate) fn park_told(cfg: &EngineConfig, nic: bool) -> Reply<(u64, u64)> {
    if cfg.lanes > 1 {
        // (their shelves are settled: `direct_lanes::lanes_config`)
        return Ok(cfg.park_told.unwrap_or_default());
    }
    let (source, _, model) = proposals(cfg)?;
    let park = runtime::park_plan(cfg, &model, &source, nic).map_err(|e| e.to_string())?;
    Ok(park.map_or((0, 0), |p| (p.slots, p.slot_rows())))
}
fn block_spec_info(method: &'static str, draft_k: Vec<u64>, fp8: bool) -> SpecInfo {
    SpecInfo {
        method,
        draft_k,
        samples: crate::engine::qwen3::DIRECT_DRAFTING.samples,
        tree: None,
        drafter_matrix: Some(if fp8 { DataType::Fp8_143 } else { DataType::Bf16 }),
    }
}

/// How a load of `cfg` drafts (`None`: it has no drafter).
pub(super) fn drafting(cfg: &EngineConfig) -> Reply<Option<SpecInfo>> {
    let (source, draft_k, _) = proposals(cfg)?;
    Ok(source.drafter().map(|d| block_spec_info(d.method(), draft_k, d.fp8())))
}

#[cfg(test)]
pub(crate) fn loaded_spec_info_for_test(cfg: &EngineConfig) -> Reply<Option<SpecInfo>> {
    let Some(setup) = cfg.spec.as_ref() else { return Ok(None) };
    let (_, draft_k) = admit(cfg, setup)?;
    let method = match &setup.method {
        SpecMethod::DSpine { .. } => "dspine",
        SpecMethod::DFlash2 { .. } => "dflash2",
        _ => {
            return Err(format!(
                "Direct Qwen3 does not support --spec {} (requires a DSpine or DFlash2 drafter or a DFusion seed)",
                setup.method_name()
            ));
        }
    };
    Ok(Some(block_spec_info(method, draft_k, false)))
}

/// The step taps of a load of `cfg`, with the staged images (`nic`) or without them.
pub(super) fn taps_of(cfg: &EngineConfig, nic: bool) -> Reply<Option<crate::engine::insight::direct::DirectPlan>> {
    runtime::taps_of(cfg, &proposals(cfg)?.2, nic).map_err(|e| e.to_string())
}

pub fn serving_bytes(cfg: &EngineConfig, nic: bool) -> Reply<u64> {
    largest_plan(&with_commands(kept_config(cfg, nic)?, nic)?, nic)
}

/// `cfg` of [`kept_config`], with more room for commands for a load of one lane whose steps need it
/// ([`runtime::short_of_commands`]), whose worker has a profile to widen, and beside whose finished
/// plan the card has the memory. Without that profile the load says that it keeps the common room.
pub(crate) fn with_commands(cfg: EngineConfig, nic: bool) -> Reply<EngineConfig> {
    use crate::engine::direct_owner::{holds_more_commands, more_commands, note_common_commands, routed_nic_root};
    static SHORT: Plans<bool> = Plans::new(64);
    let (source, widths, model) = proposals(&cfg)?;
    let widens = if model.is_moe() { routed_nic_root().is_some() } else { nic };
    if cfg.lanes > 1 || cfg.more_commands.is_some() || cfg.max_ctx <= KV_CHUNK || matches!(source, Proposals::Embed { .. }) {
        return Ok(cfg);
    }
    let plans = planned_sessions(&cfg, nic, None)?;
    let total = plans.iter().map(|p| p.report.total_bytes()).max().ok_or("missing Direct plans")?;
    let required = plans.iter().map(|p| p.required_free).max().ok_or("missing Direct plans")?;
    let card = super::reuse::usable_for(&cfg)?;
    let dram = crate::engine::direct_hbm::card_dram_for(crate::engine::direct_hbm::placement_of(&cfg))?;
    let more = if !holds_more_commands(total, card) || !holds_more_commands(required, dram) { 0 } else {
        let key = format!("{nic} {widths:?} {model:?} {}", made_of(&cfg, &[]));
        let short = SHORT.get(key, || runtime::short_of_commands(&cfg, &model, &source, nic).map_err(|e| e.to_string()))?;
        if short && !widens {
            note_common_commands(&format!("Direct {}", source.name()));
        }
        more_commands(short && widens, total, card)
    };
    Ok(EngineConfig { more_commands: Some(more), ..cfg })
}

/// [`serving_bytes`] of several lanes, and what they have beside their context.
pub(crate) fn serving_lanes(cfg: &EngineConfig, nic: bool) -> Reply<(u64, crate::engine::direct_beside::Beside)> {
    let got = kept_config(cfg, nic)?;
    let plans = serving_plans(&got, nic, None)?;
    let largest = plans.iter().max_by_key(|p| p.total_bytes()).ok_or("missing Direct plans")?;
    let tiles: &[u64] = if got.direct_tall == Some(true) { &[256, 512] } else { &[256] };
    Ok((largest.total_bytes(), crate::engine::direct_beside::Beside::of(cfg, &got, runtime::may_be_tall(cfg.max_ctx), tiles, largest)))
}

// Reserve the largest admissible plan for queue admission. The child
// reports exactly the allocation actually selected under the lease.
fn largest_plan(cfg: &EngineConfig, nic: bool) -> Reply<u64> {
    Ok(planned_sessions(cfg, nic, None)?
        .iter()
        .map(|p| p.report.total_bytes())
        .max()
        .ok_or("missing Direct plans")?)
}

/// `cfg` with what a load of it has room for beside its context ([`settle`]). The process that
/// admits the load decides it once; the worker is told this and plans it as told.
pub(crate) fn kept_config(cfg: &EngineConfig, nic: bool) -> Reply<EngineConfig> {
    if cfg.direct_tall.is_some() {
        return Ok(cfg.clone());
    }
    if matches!(proposals(cfg)?.0, Proposals::Embed { .. }) {
        // every text is read once, so none is kept; a long context always has the 512-row tiles
        return Ok(EngineConfig {
            prefix_slots: 0,
            park: None,
            prompt_store: None,
            direct_tall: Some(cfg.max_ctx > KV_CHUNK),
            embed_batch: crate::engine::embed::normalize_embed_batch(cfg.embed_batch)?,
            ..cfg.clone()
        });
    }
    if cfg.lanes > 1 {
        return lanes_config(cfg, super::reuse::usable_for(cfg)?.unwrap_or(u64::MAX), |c| largest_plan(c, nic));
    }
    let mut cfg = cfg.clone();
    if let Some(store) = &cfg.prompt_store {
        // a prompt on disk is a kept position, so the load keeps one where it has room for it
        crate::prompt_store::Store::check_dir(store)?;
        cfg.prefix_slots = cfg.prefix_slots.max(1);
    }
    let cfg = &cfg;
    let usable_limit = super::reuse::usable_for(cfg)?;
    let fp8 = proposals(cfg)?.2.fp8_weights;
    // (parking is logged by the plan of the load itself, which follows)
    use crate::engine::direct_prefix::quietly;
    // A plan takes seconds, and settling asks for some of them again. The configurations it asks for
    // differ in these four alone.
    // TODO(proof #1217): the bytes given for a configuration are those of its own plan.
    let made = std::cell::RefCell::new(std::collections::BTreeMap::<_, Reply<u64>>::new());
    let plan = |c: &EngineConfig| {
        let key = (c.direct_tall, c.prefix_slots, c.park.is_some(), c.park_told);
        if let Some(done) = made.borrow().get(&key) {
            return done.clone();
        }
        let bytes = quietly(|| largest_plan(c, nic));
        made.borrow_mut().insert(key, bytes.clone());
        bytes
    };
    settle(cfg, fp8, || usable_limit, plan, |c| quietly(|| Ok(park_told(c, nic)?.0)))
}

/// `cfg` for several lanes ([`direct_lanes::lanes_config`]).
pub(super) fn lanes_config(cfg: &EngineConfig, card: u64, plan: impl Fn(&EngineConfig) -> Reply<u64>) -> Reply<EngineConfig> {
    // (a prompt on disk is a kept position)
    let cfg = &EngineConfig { prefix_slots: cfg.prefix_slots.max(cfg.prompt_store.is_some().into()), ..cfg.clone() };
    let asked = if cfg.prefix_slots > 0 { super::batch::KEPT } else { 0 };
    crate::engine::direct_lanes::lanes_config(cfg, card, asked, runtime::may_be_tall(cfg.max_ctx), plan)
}

/// The context comes first, then the 512-row prompt tiles of BF16 weights, then the default kept
/// prompt positions (`direct_prefix::fit_kept`). Kept positions and parking that were asked for
/// come before the tiles, which only make prompts faster: parking takes what is left, so the
/// tiles must leave it every slot it has without them. All of it gives way to the context: what
/// does not fit beside it is left out, and the log says so. FP8 weights always have the tiles, and
/// an unknown card gets none with BF16. `plan`: the largest plan of a configuration, HBM bytes,
/// or why its programs do not fit the command arena. `parked`: the parking slots it gets.
// TODO(proof #1217): a load that fits without the 512-row tiles is never refused with
// them, they never take a parking slot, and they are never left out for kept positions nobody
// asked for. A context that fits without kept positions and parking is never refused with them.
pub(super) fn settle(
    cfg: &EngineConfig,
    fp8: bool,
    usable: impl Fn() -> Option<u64> + Copy,
    plan: impl Fn(&EngineConfig) -> Reply<u64> + Copy,
    parked: impl Fn(&EngineConfig) -> Reply<u64> + Copy,
) -> Reply<EngineConfig> {
    let settled = settle_with(cfg, fp8, usable, plan, parked);
    let fits = |c: &Reply<EngineConfig>, card: u64| c.as_ref().is_ok_and(|c| plan(c).is_ok_and(|n| n <= card));
    match usable() {
        Some(card) if cfg.park.is_some() && !fits(&settled, card) => {
            // (its slots fit the memory, and its copies leave the programs too few command pages)
            let bare = settle_with(&EngineConfig { park: None, ..cfg.clone() }, fp8, usable, plan, parked);
            if fits(&bare, card) {
                let why = settled.and_then(|c| plan(&c)).err().unwrap_or_else(|| "its plan does not fit".into());
                crate::engine::direct_prefix::note(format!("[gaudium] Qwen3.8 Direct prefix park: off beside a context of {} positions: {why}", cfg.max_ctx));
                return bare;
            }
            settled
        }
        _ => settled,
    }
}

fn settle_with(
    cfg: &EngineConfig,
    fp8: bool,
    usable: impl Fn() -> Option<u64>,
    plan: impl Fn(&EngineConfig) -> Reply<u64>,
    parked: impl Fn(&EngineConfig) -> Reply<u64>,
) -> Reply<EngineConfig> {
    let with = |tall: bool, prefix_slots: u64| EngineConfig { direct_tall: Some(tall), prefix_slots, ..cfg.clone() };
    let slots = cfg.prefix_slots;
    let may = !fp8 && runtime::may_be_tall(cfg.max_ctx);
    let fits = |card: u64| {
        let asked = cfg.prefix_cache_asked && plan(&with(false, slots)).is_ok_and(|n| n <= card);
        let least = if asked { slots } else { 0 };
        let slots_kept = || matches!((parked(&with(true, slots)), parked(&with(false, slots))), (Ok(a), Ok(b)) if a >= b);
        plan(&with(true, slots)).is_ok()
            && plan(&with(true, least)).is_ok_and(|n| n <= card)
            && (cfg.park.is_none() || slots_kept())
    };
    let tall = fp8 || may && usable().is_some_and(fits);
    if may && !tall {
        crate::engine::direct_prefix::note(format!("[gaudium] Qwen3.8 Direct: prompts run in 256-row tiles (512-row tiles do not fit beside a context of {} positions and what else was asked for)", cfg.max_ctx));
    }
    let kept = crate::engine::direct_prefix::fit_kept("Qwen3.8 Direct", slots, usable, |n| plan(&with(tall, n)))?;
    Ok(with(tall, kept))
}

pub(super) fn publish(report: &MemReport, live: &LiveReporter) {
    report.log_plan();
    report.publish_live(live);
}
pub fn load(
    cfg: &EngineConfig,
    h6: &Path,
    nic: Option<&Path>,
    images: bool,
) -> Reply<Box<dyn GenEngine>> {
    load_with_transport(cfg, h6, nic, images, None)
}
pub(crate) fn load_with_transport(
    cfg: &EngineConfig,
    h6: &Path,
    nic: Option<&Path>,
    images: bool,
    remote: Option<Arc<crate::engine::shared::worker_remote::Remote>>,
) -> Reply<Box<dyn GenEngine>> {
    crate::engine::direct_hbm::check_in_process_placement(cfg)?;
    let (source, widths, model) = proposals(cfg)?;
    if cfg.lanes != 1 && !model.is_embedding {
        return Err("this Direct Qwen3 owner runs one lane".into());
    }
    let embed_batch = model.is_embedding.then(|| crate::engine::embed::normalize_embed_batch(cfg.embed_batch)).transpose()?;
    let seed = source.seed().is_some();
    let proposed = match &source {
        Proposals::Drafter { block, .. } => (block.method(), Some(if block.fp8() { DataType::Fp8_143 } else { DataType::Bf16 })),
        // (a seed has no drafter checkpoint of its own)
        _ => ("dfusion", None),
    };
    let vision = images
        .then(|| VisionSpec::from_model_dir(&cfg.model_dir))
        .transpose()?;
    let teardown = cfg.teardown_err.clone().unwrap_or_default();
    let rope = RopePlan::new(&model.rope_facts(), cfg.rope_scaling)?;
    rope.check_ctx(cfg.max_ctx, KV_CHUNK)?;
    let calib = calibration(cfg, &model)?;
    let steer_plan = crate::engine::direct_steer::resolve_patch(cfg.steer_file.as_ref(), &model)?;
    let steer = steer_plan.as_ref().map(|p| Arc::clone(&p.steering));
    let is_remote = remote.is_some();
    if cfg.verbose && !model.bf16_sites.is_empty() {
        eprintln!("[gaudium] Direct Qwen3: the feed-forward blocks of {:?} stay in BF16, as the activation table says", model.bf16_sites);
    }
    let group = group_of(cfg, &model, nic.is_some())?;
    // (a wrong option is told first: it needs no card)
    // TODO(proof #1217): no load reaches the device open before its card has told its size.
    let mut cfg = kept_config(cfg, nic.is_some())?;
    crate::engine::direct_hbm::limit_for(&cfg)?;
    cfg.embed_batch = embed_batch.unwrap_or(cfg.embed_batch);
    // (a worker has what the profile it was started on gives it, which its parent planned)
    cfg.more_commands = Some(crate::engine::direct_owner::own_more_commands(model.is_moe())?);
    let cfg = &cfg;
    let load = Load {
        remote,
        calib: calib.clone(),
        steer: steer_plan.clone(),
        group,
        cfg: cfg.clone(),
        proposals: source,
        model: model.clone(),
        vision: vision.clone(),
        h6: h6.to_owned(),
        nic: nic.map(Path::to_owned),
        teardown: teardown.clone(),
        rope: rope.clone(),
    };
    crate::signals::register_direct()?;
    let (tx, rx) = mpsc::sync_channel(0);
    let (init, started) = mpsc::sync_channel(1);
    let owner = crate::threads::spawn_os(
        thread::Builder::new().name("qwen3-direct".into()),
        move || runtime::run(load, runtime::Work::Requests { started: init, requests: rx }).map_err(|e| e.to_string()),
    )
    .map_err(|e| e.to_string())?;
    let Ok(ready) = started.recv() else {
        drop(tx);
        return Err(match owner.join() {
            Ok(Err(e)) => e,
            Ok(Ok(())) => "Direct owner exited before loading".into(),
            Err(_) => {
                keep_closed(&teardown, "Direct owner panicked at load")
            }
        });
    };
    Ok(Box::new(Engine {
        max_ctx: cfg.max_ctx,
        rope,
        model,
        limits: ImageLimits::new("Qwen3", cfg, vision.as_ref()),
        vision,
        pending: vec![],
        pending_texts: vec![],
        last: None,
        prefix: None,
        widths,
        seed,
        proposed,
        ready,
        tx: Some(tx),
        owner: Some(owner),
        teardown,
        calib,
        is_remote,
        steer,
        steer_plan,
    }))
}

/// Loads the target with `cfg.lanes` lanes, hands them to `serve` and closes the card. `parent`: the
/// process that holds the card's queue for this one.
pub(super) fn serve_lanes(
    cfg: &EngineConfig,
    h6: &Path,
    parent: Option<u32>,
    serve: crate::engine::direct_batch_worker::Serve<'_>,
) -> Reply<()> {
    if cfg.lanes < 2 {
        return Err("the lanes of Direct Qwen3 are at least two; one lane runs with --q3-direct".into());
    }
    let nic = crate::engine::direct_owner::staged_profile();
    let cfg = kept_config(cfg, nic.is_some())?;
    let (proposals, _, model) = proposals(&cfg)?;
    let steer = crate::engine::direct_steer::resolve_patch(cfg.steer_file.as_ref(), &model)?;
    let rope = RopePlan::new(&model.rope_facts(), cfg.rope_scaling)?;
    let load = Load {
        remote: None,
        calib: None,
        steer,
        group: None,
        proposals,
        model,
        vision: vision(&cfg)?,
        h6: h6.to_owned(),
        nic,
        teardown: cfg.teardown_err.clone().unwrap_or_default(),
        rope,
        cfg,
    };
    runtime::run(load, runtime::Work::Lanes { parent, serve }).map_err(|e| e.to_string())
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.owner.take() {
            owner_ended(h.join(), "Direct Qwen3.8", &self.teardown);
        }
    }
}

// TODO(proof #1217): a padded verify window and its rejected
// suffix stay inside the linear KV allocation, including at the last step.
pub(crate) fn request_widths(
    max_ctx: u64,
    choices: &[u64],
    prompt: usize,
    p: &GenParams,
) -> Reply<(Vec<u64>, usize)> {
    let budget =
        crate::core::budget::SequenceBudget::admit(prompt as u64, Some(p.max_new), max_ctx)
            .map_err(|e| format!("Direct sequence budget: {e:?}"))?;
    if p.sample_check {
        return Err("Direct speculation uses target sampling without sampling checks".into());
    }
    if matches!((p.spec_k,p.force_draft_k),(Some(a),Some(b))if a!=b) {
        return Err("conflicting Direct draft widths".into());
    }
    let pin = p.force_draft_k.or(p.spec_k);
    // (a load without a drafter has no width to choose)
    if choices.is_empty() {
        p.draft_tokens.check(0)?;
    }
    if pin.is_some() && p.draft_tokens != DraftTokens::Auto {
        return Err("a pinned Direct draft width beside a number of draft tokens".into());
    }
    let plain = p.non_speculative || p.k0_plain || pin == Some(0) || choices.is_empty() || p.draft_tokens == DraftTokens::Off;
    if pin.is_some_and(|k| k != 0 && (plain || !choices.contains(&k))) {
        return Err("request needs a loaded Direct draft width".into());
    }
    let mut allowed = if plain {
        vec![]
    } else if let Some(k) = pin {
        vec![k]
    } else {
        p.draft_tokens.widths(choices)?
    };
    let used = budget.prompt_len() + budget.max_new();
    let fits = |k: &u64| used.saturating_add(*k) <= max_ctx;
    allowed.retain(fits);
    if allowed.is_empty() && !plain && matches!(p.draft_tokens, DraftTokens::Fixed(_) | DraftTokens::UpTo(_)) {
        // (near the end of the context only a narrower step has room: it has fewer drafts than were named)
        allowed.extend(choices.iter().copied().filter(fits).max());
    }
    if !plain && allowed.is_empty() {
        return Err("no Direct verify window fits the requested context, select K=0 or reserve the draft suffix".into());
    }
    Ok((allowed, budget.max_new() as usize))
}

// TODO(proof #1217): a seed step runs only with an active learned
// head and its one loaded width inside the context. Every other admitted
// request is the target's own K=0, never a narrower or drafter-backed step.
/// The verify widths of a request to a DFusion seed verifier loaded at
/// `width`: that width when the request carries an active head, else none
/// (true K=0). A non-zero pin is honoured or refused, never ignored.
pub(crate) fn seed_request_widths(
    max_ctx: u64,
    width: u64,
    prompt: usize,
    p: &GenParams,
) -> Reply<(Vec<u64>, usize)> {
    let budget =
        crate::core::budget::SequenceBudget::admit(prompt as u64, Some(p.max_new), max_ctx)
            .map_err(|e| format!("Direct sequence budget: {e:?}"))?;
    if p.sample_check {
        return Err("a Direct DFusion seed uses target sampling without sampling checks".into());
    }
    if matches!((p.spec_k, p.force_draft_k), (Some(a), Some(b)) if a != b) {
        return Err("conflicting Direct draft widths".into());
    }
    if !matches!(width, 7 | 15) {
        return Err("invalid Direct DFusion seed width".into());
    }
    p.draft_tokens.check(width)?;
    let pin = p.force_draft_k.or(p.spec_k).filter(|&k| k != 0);
    let plain = p.non_speculative || p.k0_plain || p.force_draft_k.or(p.spec_k) == Some(0) || p.draft_tokens == DraftTokens::Off;
    let max_new = budget.max_new() as usize;
    if pin.is_some_and(|k| plain || k != width) {
        return Err("request needs the loaded Direct DFusion seed width".into());
    }
    if plain {
        return Ok((vec![], max_new));
    }
    let hot = p.dfusion.as_ref().is_some_and(|tap| tap.active);
    let fits = (budget.prompt_len() + budget.max_new()).saturating_add(width) <= max_ctx;
    match (hot, fits, pin) {
        (true, true, _) => Ok((vec![width], max_new)),
        (false, _, Some(_)) => Err("a DFusion verifier needs a promoted head or K=0".into()),
        (true, false, Some(_)) => Err(
            "no Direct verify window fits the requested context, select K=0 or reserve the draft suffix"
                .into(),
        ),
        // A cold head, or a verify window past the context: the target alone.
        _ => Ok((vec![], max_new)),
    }
}

impl GenEngine for Engine {
    fn spec(&self) -> &ModelSpec {
        &self.model
    }
    fn max_ctx(&self) -> u64 {
        self.max_ctx
    }
    fn fp8_calibration(&self) -> Option<crate::engine::fp8_graph::ActCalibrator> {
        self.calib.as_ref().map(Calibration::measured)
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        self.ready.ledger
    }
    fn is_embedding(&self) -> bool {
        self.model.is_embedding
    }
    fn embed_batch(&mut self, inputs: &[Vec<i32>], opts: &EmbedOpts, cancel: Option<&AtomicBool>) -> Reply<EmbedReport> {
        if !self.model.is_embedding {
            return Err("model does not support embeddings".into());
        }
        crate::engine::embed::check_inputs(inputs, opts, self.model.tokens, self.model.hidden, self.max_ctx)?;
        if inputs.is_empty() {
            return Ok(EmbedReport::default());
        }
        let stopped = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
        let stop = Arc::new(AtomicBool::new(stopped()));
        let (reply, answer) = mpsc::sync_channel(1);
        let images = std::mem::take(&mut self.pending_texts);
        let job = runtime::Embedding { texts: inputs.to_vec(), images, opts: opts.clone(), stop: stop.clone(), reply };
        if self.tx.as_ref().ok_or("closed Direct owner")?.send(Ask::Embed(job)).is_err() {
            self.tx.take();
            return Err("Direct owner unavailable".into());
        }
        loop {
            if stopped() {
                stop.store(true, Ordering::Relaxed)
            }
            match answer.recv_timeout(Duration::from_millis(10)) {
                Ok(Ok(answer)) => return answer,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Ok(Err(e)) => {
                    self.tx.take();
                    return Err(e);
                }
                Err(_) => {
                    self.tx.take();
                    return Err("Direct owner exited while embedding".into());
                }
            }
        }
    }
    fn prefix_stats(&self) -> Option<PrefixStats> {
        self.prefix
    }
    fn steer_patch(&self) -> Option<Arc<crate::steer::Steering>> {
        self.steer.clone()
    }
    fn live_profile(&self) -> Option<ProfileHandle> {
        Some(self.ready.profile.clone())
    }
    fn is_poisoned(&self) -> bool {
        self.tx.is_none()
    }
    fn teardown_status(&self) -> Option<Teardown> {
        Some(self.teardown.clone())
    }
    fn spec_info(&self) -> Option<SpecInfo> {
        (!self.widths.is_empty()).then(|| SpecInfo {
            method: self.proposed.0,
            draft_k: self.widths.clone(),
            samples: crate::engine::qwen3::DIRECT_DRAFTING.samples,
            tree: None,
            drafter_matrix: self.proposed.1,
        })
    }
    fn vision_spec(&self) -> Option<&VisionSpec> {
        self.vision.as_ref()
    }
    fn set_request_images(&mut self, images: Vec<PreparedImage>) -> Reply<()> {
        self.pending.clear();
        self.limits.validate(self.vision.as_ref(), &images)?;
        self.pending = images;
        Ok(())
    }
    fn set_embed_images(&mut self, images: Vec<Vec<PreparedImage>>) -> Reply<()> {
        self.limits.bring(self.vision.as_ref(), images, &mut self.pending_texts)
    }
    fn last_vision_report(&self) -> Option<VisionReport> {
        self.last.clone()
    }
    fn generate_cancellable(
        &mut self,
        prompt: &[i32],
        p: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Reply<GenReport> {
        self.generate_with_cancel(prompt, p, GenerationCancel::Borrowed(cancel), on_token)
    }

    fn generate_with_cancel(
        &mut self,
        prompt: &[i32],
        p: &GenParams,
        cancel: GenerationCancel<'_>,
        on_token: &mut dyn FnMut(i32),
    ) -> Reply<GenReport> {
        // (a calibration pass reads its prompt and generates nothing)
        if self.model.is_embedding && self.calib.is_none() {
            return Err("embedding model does not support text generation; use /v1/embeddings or --embed".into());
        }
        self.last = None;
        let images = std::mem::take(&mut self.pending);
        if prompt.is_empty()
            || prompt
                .iter()
                .chain(p.force_tokens.iter().flatten())
                .any(|&t| t < 0 || t as u64 >= self.model.tokens)
        {
            return Err(
                "Direct Qwen3.8 needs a nonempty prompt and in-vocabulary token IDs".into(),
            );
        }
        if p.insight.is_some() && !self.ready.tapped && self.steer.is_none() {
            return Err("the Direct NIC profile has no active taps".into());
        }
        let mut steer_start_resolved = None;
        let (steer_dose, steer_snap, steer_auto) = if self.is_remote {
            (None, crate::engine::direct_steer::InitialDose { dose: 0.0, mark: None }, None)
        } else {
            match &self.steer {
                Some(st) => {
                    let res = crate::engine::direct_steer::resolve_start(st, p.steer.as_ref(), prompt)?;
                    steer_start_resolved = Some(res);
                    match res.start {
                        crate::engine::direct_steer::SteerStart::Fixed(local_dose) => {
                            let cell = Arc::new(std::sync::atomic::AtomicU32::new(local_dose.to_bits()));
                            let snap = crate::engine::direct_steer::InitialDose::snapshot(
                                &cell,
                                self.steer_plan.as_ref(),
                            );
                            (Some(cell), snap, None)
                        }
                        crate::engine::direct_steer::SteerStart::Auto { reading, verdict_row } => {
                            let cell = Arc::new(std::sync::atomic::AtomicU32::new(0.0f32.to_bits()));
                            (
                                Some(cell),
                                crate::engine::direct_steer::InitialDose { dose: 0.0, mark: None },
                                Some((reading, verdict_row)),
                            )
                        }
                    }
                }
                None if p.steer.is_some() => {
                    return Err("gaudium_steer: this Qwen3 Direct engine was started without --steer".into());
                }
                None => (None, crate::engine::direct_steer::InitialDose { dose: 0.0, mark: None }, None),
            }
        };
        if !self.ready.tapped && self.steer.is_some() {
            crate::engine::direct_steer::note_untapped_insight(p.insight.as_ref(), steer_start_resolved);
        }
        crate::engine::shared::sampling::validate_sampler(p)?;
        // a request that fits the model's own context keeps its own positions, also on a longer
        // load; its reply and verify windows stay inside the context of the form it takes
        let (positions, ctx) = self.rope.choose(prompt.len() as u64, p.max_new, self.max_ctx);
        let (widths, max_new) = match self.widths.as_slice() {
            &[width] if self.seed => seed_request_widths(ctx, width, prompt.len(), p)?,
            _ if self.seed => return Err("invalid Direct DFusion seed engine".into()),
            choices => request_widths(ctx, choices, prompt.len(), p)?,
        };
        let stopped = |flag: Option<&AtomicBool>| flag.is_some_and(|c| c.load(Ordering::Relaxed));
        let (stop, borrowed) = match cancel {
            GenerationCancel::Shared(flag) => (Arc::clone(flag), None),
            GenerationCancel::Borrowed(flag) => (Arc::new(AtomicBool::new(stopped(flag))), flag),
        };
        // The request can emit at most max_new tokens, and at most one preview
        // and launch report per decode step. Prefill progress is limited by
        // the admitted prompt, even if auto steering reads it a second time.
        let (reply, events) = generation_events();
        let mut launches = LaunchFeed::take(&self.ready.profile);
        let request = Request {
            prompt: prompt.iter().map(|&v| v as u32).collect(),
            params: p.clone(),
            images,
            stop: stop.clone(),
            reply,
            report_launches: launches.is_some(),
            max_new,
            widths,
            positions,
            steer_dose,
            init_steer_dose: steer_snap.dose,
            steer_mark: steer_snap.mark,
            steer_auto,
        };
        if self
            .tx
            .as_ref()
            .ok_or("closed Direct owner")?
            .send(Ask::Generate(Box::new(request)))
            .is_err()
        {
            self.tx.take();
            return Err("Direct owner unavailable".into());
        }
        loop {
            if stopped(borrowed) {
                stop.store(true, Ordering::Relaxed)
            }
            match events.recv_timeout(Duration::from_millis(10)) {
                Ok(Ok(Event::Token(id))) => on_token(id),
                Ok(Ok(Event::Launch(ev))) => {
                    if let Some(sink) = launches.as_mut().and_then(|feed| feed.sink.as_mut()) {
                        sink(&ev);
                    }
                }
                Ok(Ok(Event::Preview(inputs, room))) => {
                    if let Some(tap) = &p.ghost {
                        tap.preview_inputs(&inputs, room)
                    }
                }
                Ok(Ok(Event::SteerVerdict(verdict))) => {
                    if let Some(st) = &self.steer {
                        crate::engine::direct_steer::record_prompt_verdict(
                            st,
                            p.steer.as_ref(),
                            p.insight.as_ref(),
                            verdict,
                        );
                    } else if let Some(req) = &p.steer {
                        req.set_verdict(verdict.armed);
                    }
                }
                Ok(Ok(Event::Done(report, vs, prefix))) => {
                    self.last = vs;
                    self.prefix = prefix;
                    return Ok(*report);
                }
                Ok(Ok(Event::Rejected(e))) => return Err(e),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Ok(Err(e)) => {
                    self.tx.take();
                    return Err(e);
                }
                Err(_) => {
                    self.tx.take();
                    return Err("Direct owner exited during generation".into());
                }
            }
        }
    }
}

#[cfg(test)]
mod reply_tests {
    use super::*;
    use std::io::{self, Read, Write};
    use std::os::fd::AsRawFd;

    fn pipe_with_no_write_room() -> (io::PipeReader, io::PipeWriter, usize) {
        const F_GETPIPE_SZ: i32 = 1032;
        unsafe extern "C" {
            fn fcntl(fd: i32, cmd: i32, arg: i32) -> i32;
        }
        let (read, mut write) = io::pipe().unwrap();
        // SAFETY: the descriptor is a live Linux pipe and this command ignores the third argument.
        let capacity = unsafe { fcntl(write.as_raw_fd(), F_GETPIPE_SZ, 0) };
        assert!(capacity > 0, "{}", io::Error::last_os_error());
        let capacity = capacity as usize;
        write.write_all(&vec![0; capacity]).unwrap();
        (read, write, capacity)
    }

    fn run_with_output_blocked(cancel: bool) {
        const LIMIT: usize = 8;
        const WAIT: Duration = Duration::from_secs(5);
        const LAUNCH: u8 = 0x80;
        let live = LiveReporter::in_memory("gaudium", "test", "engine");
        live.begin_request(1, "Qwen3", "K=0");
        let profile = live.profile_handle();
        assert!(profile.is_live());
        let (mut read, mut write, capacity) = pipe_with_no_write_room();
        let mut launch_output = write.try_clone().unwrap();
        profile.set_launch_sink(Some(Box::new(move |_| {
            launch_output.write_all(&[LAUNCH]).unwrap();
        })));

        let stop = Arc::new(AtomicBool::new(false));
        let (started, in_callback) = mpsc::channel();
        let (resume, may_decode) = mpsc::channel();
        let (completion, owner_done) = mpsc::channel();
        let (tx, requests) = mpsc::sync_channel(0);
        let owner = thread::spawn(move || {
            let Ask::Generate(request) = requests.recv().unwrap() else {
                panic!("expected the generation request")
            };
            assert_eq!(request.max_new, LIMIT);
            let launches = request.forward_launches(&live);
            let mut tokens = vec![1];
            request.reply.send(Ok(Event::Token(1))).unwrap();
            live.first_token(Some(1.0), 1);
            may_decode.recv().unwrap();
            while tokens.len() < request.max_new && !request.stop.load(Ordering::Relaxed) {
                let id = tokens.len() as i32 + 1;
                tokens.push(id);
                request.reply.send(Ok(Event::Token(id))).unwrap();
                live.step(1, 0, 0);
            }
            let report = GenReport {
                generated_tokens: tokens,
                stopped_by_cancel: request.stop.load(Ordering::Relaxed),
                ..GenReport::default()
            };
            let outcome = (report.generated_tokens.len(), report.stopped_by_cancel);
            drop(launches);
            request.reply.send(Ok(Event::Done(Box::new(report), None, None))).unwrap();
            completion.send(outcome).unwrap();
            Ok(())
        });
        let (model, _) = super::super::tests::model_8b();
        let cfg = EngineConfig::new("model".into(), "kernels".into());
        let mut engine = Engine {
            max_ctx: cfg.max_ctx,
            rope: RopePlan::new(&model.rope_facts(), cfg.rope_scaling).unwrap(),
            model,
            vision: None,
            limits: ImageLimits::new("Qwen3", &cfg, None),
            pending: vec![],
            pending_texts: vec![],
            last: None,
            prefix: None,
            widths: vec![],
            seed: false,
            proposed: ("K=0", None),
            ready: Prepared { profile, ledger: [0; 5], tapped: false },
            tx: Some(tx),
            owner: Some(owner),
            teardown: Default::default(),
            calib: None,
            is_remote: false,
            steer: None,
            steer_plan: None,
        };

        let flag = Arc::clone(&stop);
        let client = thread::spawn(move || {
            let params = GenParams { max_new: LIMIT as u64, ..Default::default() };
            let report = engine.generate_with_cancel(&[1], &params, GenerationCancel::Shared(&flag), &mut |id| {
                if id == 1 {
                    started.send(()).unwrap();
                }
                write.write_all(&[id as u8]).unwrap();
            });
            engine.ready.profile.set_launch_sink(None);
            report
        });
        let entered = in_callback.recv_timeout(WAIT);
        if cancel {
            stop.store(true, Ordering::Relaxed);
        }
        resume.send(()).unwrap();
        let result = owner_done.recv_timeout(WAIT);

        // Drain even on a regression so the owner and callback can both exit.
        let mut bytes = Vec::new();
        read.read_to_end(&mut bytes).unwrap();
        let report = client.join().unwrap().unwrap();

        entered.expect("the token callback never reached the full pipe");
        let expected = if cancel { 1 } else { LIMIT };
        assert_eq!(result.expect("the Direct owner waited for the client pipe"), (expected, cancel));
        assert_eq!(report.generated_tokens, (1..=expected as i32).collect::<Vec<_>>());
        assert_eq!(report.stopped_by_cancel, cancel);
        let stream: Vec<u8> = (1..=expected as u8).flat_map(|id| [id, LAUNCH]).collect();
        assert_eq!(&bytes[capacity..], &stream);
    }

    #[test]
    fn a_full_pipe_does_not_hold_the_direct_owner() {
        run_with_output_blocked(false);
    }

    #[test]
    fn a_shared_cancel_reaches_the_direct_owner_while_its_client_is_blocked() {
        run_with_output_blocked(true);
    }
}

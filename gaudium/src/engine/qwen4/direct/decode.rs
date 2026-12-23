//! One Direct-SCAL context per engine. The worker owns every SCAL handle
//! from open through drain and close, including when a caller disconnects.
mod cache;
mod profile;
mod speculative;
pub(super) use speculative::verifier_plan;
pub(super) mod step;
mod taps;
use crate::engine::insight::direct::{DirectPlan, Step as TapStep, Taps, VerifiedArcs};
use super::{
    super::{readout, HostPle, KV_CHUNK},
    device::Lease,
    options::{Reader, Schedule},
    planner::DecodePlan,
    resident::{Graph, Objects, Programs, Result},
    weights,
};
use crate::{
    engine::{fp8_graph::WeightPrecision, EngineConfig, GenEngine, GenParams, GenReport},
    live_report::ProfileHandle,
    model_spec::ModelSpec,
    safetensors::SafetensorsStore,
    synapse::profiler::ProfileWindow,
    vision::{PreparedImage, VisionSpec, VisionReport},
};
use crate::engine::direct_vit::{qwen_vl::{self, Site}, Tower};
use crate::engine::qwen3::park_tier::ParkPlan;
use crate::verified::VisDevice;
use g2cf_exec::{
    arena::{Arena, SRAM_BYTES},
    runtime::dag::{CompactSetupPolicy, DagConfig, DagSession, ResidentBuffer},
    tpc::{Coefficients, H6_BYTES, H6_VERSION},
};
use std::{
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender},
        Arc, Mutex,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

type Reply<T> = std::result::Result<T, String>;
type Teardown = Arc<Mutex<Option<String>>>;

fn failed_close(status: &Teardown, reason: String) -> String {
    *status.lock().unwrap_or_else(|p| p.into_inner()) = Some(reason.clone());
    reason
}

/// Only a host picker rejection after a completed row is request-local.
/// Device, ledger, lease and readback failures must close the owner.
#[derive(Debug)]
pub(super) struct PickRejected(pub(super) String);

impl std::fmt::Display for PickRejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PickRejected {}

type Ledger = [u64; 5];
const SHARED: u64 = 48 << 20;
const VOCAB: u64 = 248_320;
const HIDDEN: usize = 2048;

/// Reject unusable sampler settings before loading the model or starting a
/// request. The BF16 logits readout uses the same sampler as Wave.
pub fn validate_sampler(p: &GenParams) -> Reply<()> {
    if !p.temperature.is_finite()
        || p.temperature < 0.0
        || (p.temperature > 0.0 && !p.temperature.recip().is_finite())
        || !(0.0..=1.0).contains(&p.top_p)
        || !(0.0..=1.0).contains(&p.min_p)
    {
        return Err("invalid Direct sampler temperature, top_p or min_p".into());
    }
    Ok(())
}

enum Event {
    Token(i32),
    Vision(VisionReport),
    Complete(Box<GenReport>),
    Rejected(String),
}

struct Request {
    prompt: Vec<i32>,
    images: Vec<PreparedImage>,
    params: GenParams,
    cancel: Arc<AtomicBool>,
    reply: SyncSender<Reply<Event>>,
    delivered: Option<Receiver<()>>,
}

impl Request {
    fn token(&self, id: i32) -> Reply<()> {
        self.reply
            .send(Ok(Event::Token(id)))
            .map_err(|_| "direct request closed")?;
        // The device work has drained. A writer must consume this token before the
        // owner's next step can advance its cumulative counters. A dropped caller
        // disconnects the channel, including when the token callback unwinds.
        if let Some(delivered) = &self.delivered {
            delivered
                .recv()
                .map_err(|_| "direct token receiver closed")?;
        }
        Ok(())
    }
}

/// The vision tower and where this load places its encoder. Decided the same way where the HBM is
/// planned and where the card is opened. `None`: images are not taken.
pub(super) fn vision_site(cfg: &EngineConfig) -> Reply<Option<(VisionSpec, Site)>> {
    if cfg.vision_max_patches == 0 {
        return Ok(None);
    }
    let mut vs = VisionSpec::from_model_dir(&cfg.model_dir)?;
    vs.gelu_bf16 = cfg.vision_gelu_bf16;
    if vs.out_hidden != HIDDEN as u64 || vs.merge != 2 || vs.patch == 0 {
        return Err("incompatible Qwen4 Direct vision geometry".into());
    }
    let site = match cfg.vision_device {
        // Qwen4 Direct always runs routed matrix-engine firmware.
        VisDevice::VisCard => Site::Card(Tower { routed: true, ..qwen_vl::tower(&vs, cfg.vision_max_patches)? }),
        VisDevice::VisHost => Site::Host(cfg.vision_host_budget_bytes),
    };
    Ok(Some((vs, site)))
}

struct Load {
    vision: Option<(VisionSpec, Site)>,
    remote: Option<Arc<super::worker::Remote>>,
    taps: Option<DirectPlan>,
    prefix_slots: u64,
    /// Prompts kept on disk (`--prompt-store`), of a block verifier, and what their key says of
    /// the weights.
    store: Option<(crate::prompt_store::Config, String)>,
    /// Prompts parked beside the held one (`--prefix-park-gb`).
    park: Option<ParkPlan>,
    /// Why the load runs the one-row engine (`Options::one_row`).
    one_row: Option<&'static str>,
    stats: cache::Stats,
    teardown: Teardown,
    model: PathBuf,
    nic: Option<PathBuf>,
    readout: Option<PathBuf>,
    kernels: PathBuf,
    h6: PathBuf,
    resume: Option<PathBuf>,
    save: Option<PathBuf>,
    verbose: bool,
    profile: Vec<ProfileWindow>,
    options: super::Options,
    fp8: super::weights::packed::Fp8Source,
}

/// Resolve the requested weight formats before the card opens. FP8 codes
/// come from the shared converter and run on the block verifier only.
// TODO(rusty-bends-overhaul): a Direct load runs BF16 or converted FP8 weights,
// never a native FP8 checkpoint, and FP8 never reaches the resident step. A format setting
// this load would not use is refused, never dropped.
fn direct_precision(cfg: &EngineConfig, spec: &mut ModelSpec, diagnostic: Option<&str>) -> Result<super::weights::packed::Fp8Source> {
    crate::engine::fp8_graph::require_bf16_or_converted(cfg, "Direct Qwen4")?;
    if spec.fp8_quantized {
        return Err("Direct Qwen4 converts BF16 checkpoints to FP8; it does not read FP8 checkpoints".into());
    }
    if matches!(cfg.precision, WeightPrecision::Bf16 | WeightPrecision::Auto) {
        return Ok(Default::default());
    }
    if let Some(name) = diagnostic {
        return Err(format!("{name} runs the diagnostic engine that reads one row a step: BF16 weights only. Leave it out for FP8").into());
    }
    let act = super::super::resolve_q4_precision(cfg, spec)?;
    if spec.fp8_weights && act.is_empty() {
        return Err("Direct Qwen4 FP8 weights need the activation scale table".into());
    }
    Ok(super::weights::packed::Fp8Source { act, cache: crate::engine::fp8_pack::cache_dir_of(cfg) })
}

/// The weight format in the key of a load's saved prompts. The activation scales of FP8 weights
/// decide the bytes of the state too.
// TODO(rusty-bends-overhaul): loads of other formats or other activation scales never have
// equal names.
fn stored_weights(cfg: &EngineConfig, spec: &ModelSpec) -> String {
    let dense = crate::engine::direct_prefix::Disk::weights(cfg, spec.fp8_weights);
    if spec.fp8_moe_experts && !spec.fp8_weights { format!("{dense} with FP8 experts") } else { dense }
}

/// What a load says about the measured quality of its converted weights.
fn quality_note(spec: &ModelSpec) -> Option<&'static str> {
    match (spec.fp8_weights, spec.fp8_moe_experts) {
        (true, _) => Some(
            "FP8 weights: perplexity is 2.9 % above BF16's, and prompts read slower because FP8 has no wide prompt tiles yet. \
             BF16 is the default",
        ),
        (false, true) => Some(
            "FP8 experts: perplexity is 0.7 % above BF16's, and prompts read slower because FP8 has no wide prompt tiles yet. \
             BF16 is the default",
        ),
        (false, false) => None,
    }
}

/// `spec` with the weight formats a Direct load of `cfg` runs, for its memory plan. Refuses
/// what that load refuses. (A served load has no diagnostic option.)
pub(crate) fn resolve_formats(cfg: &EngineConfig, spec: &mut ModelSpec) -> Reply<()> {
    direct_precision(cfg, spec, None).map(|_| ()).map_err(|e| e.to_string())
}

struct Engine {
    vision: Option<VisionSpec>,
    image_limits: (u64, u64),
    pending: Vec<PreparedImage>,
    last_vision: Option<VisionReport>,
    remote: bool,
    tapped: bool,
    /// The widest draft of a block verifier (0 without a drafter or seed); `None`: the engine
    /// that reads one row a step.
    verify: Option<usize>,
    draft: Option<crate::engine::qwen3::spec::readout::SpecInfo>,
    max_ctx: u64,
    stats: cache::Stats,
    spec: ModelSpec,
    ledger: Ledger,
    profile: ProfileHandle,
    requests: Option<SyncSender<Request>>,
    worker: Option<JoinHandle<Reply<()>>>,
    teardown: Teardown,
}

/// The opt-in generation backend. Keep the program set private to the same
/// address space and card grant as the uploaded model.
pub fn load(cfg: &EngineConfig, h6: &Path, resume: Option<&Path>) -> Reply<Box<dyn GenEngine>> {
    load_with_options(cfg, h6, resume, super::Options::default())
}

/// Load one checked owner with explicit reader and scheduling choices.
pub fn load_with_options(
    cfg: &EngineConfig,
    h6: &Path,
    resume: Option<&Path>,
    options: super::Options,
) -> Reply<Box<dyn GenEngine>> {
    load_with_readout(cfg, h6, resume, options, None)
}

/// Optionally export one token-program request for a separate V5 process.
pub fn load_with_readout(
    cfg: &EngineConfig,
    h6: &Path,
    resume: Option<&Path>,
    options: super::Options,
    readout: Option<&Path>,
) -> Reply<Box<dyn GenEngine>> {
    load_with_profile(cfg, h6, resume, options, readout, None)
}

/// A private NIC deployment alone enables read-only discovery. Taps opt in separately.
pub fn load_with_profile(
    cfg: &EngineConfig,
    h6: &Path,
    resume: Option<&Path>,
    options: super::Options,
    readout: Option<&Path>,
    nic: Option<&Path>,
) -> Reply<Box<dyn GenEngine>> {
    load_with_transport(cfg, h6, resume, options, readout, nic, None)
}

pub(super) fn load_with_transport(
    cfg: &EngineConfig,
    h6: &Path,
    resume: Option<&Path>,
    options: super::Options,
    readout: Option<&Path>,
    nic: Option<&Path>,
    remote: Option<Arc<super::worker::Remote>>,
) -> Reply<Box<dyn GenEngine>> {
    let synchronous = remote.is_some();
    if cfg.q4_step_prefill {
        return Err("--q4-step-prefill requires Wave MME".into());
    }
    if cfg.q4_resume_prefill.is_some() && resume.is_some() {
        return Err("give a single prefill archive to restore".into());
    }
    let resume = resume.or(cfg.q4_resume_prefill.as_deref());
    if cfg.prefix_slots != 0
        && (resume.is_some() || cfg.q4_save_prefill.is_some() || readout.is_some())
    {
        return Err("run Direct prefix reuse separately from state or readout captures".into());
    }
    if cfg.q4_save_prefill.is_some() && (readout.is_some() || resume.is_some()) {
        return Err("save prefill, restore prefill and readout capture are separate runs".into());
    }
    if let Some(path) = readout {
        if options.schedule != Schedule::Token
            || resume.is_some()
            || path.as_os_str().is_empty()
            || path.try_exists().map_err(|e| e.to_string())?
        {
            return Err("a readout capture needs a new file and the Direct token schedule".into());
        }
    }
    if !cfg.max_ctx.is_multiple_of(KV_CHUNK)
        || !(KV_CHUNK..=1_048_576).contains(&cfg.max_ctx)
        || !cfg.live_patches.is_empty()
        || cfg.lanes != 1
    {
        return Err("--q4-direct needs one lane and a context that is a multiple of 4096 up to 1048576".into());
    }
    let mut spec = crate::engine::model_spec(&cfg.model_dir)?;
    spec.moe_routed = true;
    let taps_here = remote.is_none() && nic.is_some();
    let diagnostic = options.diagnostic(cfg, readout.is_some(), resume.is_some(), taps_here);
    let one_row = options.one_row(cfg, diagnostic);
    let fp8 = direct_precision(cfg, &mut spec, diagnostic).map_err(|e| e.to_string())?;
    if let Some(note) = quality_note(&spec) {
        eprintln!("[gaudium] Qwen4 Direct: {note}");
    }
    // (a worker is told what its parent decided)
    let stored;
    let cfg = if (cfg.prompt_store.is_some() || cfg.prefix_slots > 0) && diagnostic.is_none() && remote.is_none() {
        stored = options.kept_config(&spec, cfg, nic.is_some())?;
        &stored
    } else {
        cfg
    };
    let taps = options.tap_plan(&spec, cfg.probes_file.as_deref(), nic.is_some(), cfg.max_ctx)?;
    let tapped = taps.is_some();
    let draft = speculative::validate(cfg, one_row)?;
    if draft.is_none() {
        crate::engine::option_support::check_direct(cfg, "Direct Qwen4 at one row a step")?;
    }
    let info = draft.as_ref().and_then(speculative::Config::info);
    let verify = draft.as_ref().map(speculative::Config::max_k);
    let site = vision_site(cfg)?;
    if site.is_some() {
        let mrope = site.as_ref().map_or(0, |(vs, _)| vs.mrope_section.iter().sum::<u64>());
        if draft.is_none() || spec.rotary_dim != 64 || mrope != spec.rotary_dim / 2 {
            return Err("Qwen4 Direct vision needs the block verifier and its rotary geometry".into());
        }
    }
    let vision = site.as_ref().map(|(vs, _)| vs.clone());
    let park = options.park_with(&spec, prefix_slots(cfg), cfg.park.as_ref(), cfg.park_told, one_row.is_none(), cfg.probes_file.as_deref(), nic.is_some())?;
    crate::signals::register_direct()?;
    let (commands, rx) = mpsc::sync_channel(0);
    let (tx, started) = mpsc::sync_channel(1);
    let teardown = cfg.teardown_err.clone().unwrap_or_default();
    let stats = cache::Stats::default();
    let load = Load {
        vision: site,
        remote,
        taps,
        prefix_slots: cfg.prefix_slots,
        store: cfg.prompt_store.clone().map(|store| (store, stored_weights(cfg, &spec))),
        park,
        one_row,
        stats: stats.clone(),
        teardown: teardown.clone(),
        model: cfg.model_dir.clone(),
        nic: nic.map(Path::to_owned),
        readout: readout.map(Path::to_owned),
        kernels: cfg.kernels_dir.clone(),
        verbose: cfg.verbose,
        h6: h6.to_path_buf(),
        resume: resume.map(Path::to_owned),
        save: cfg.q4_save_prefill.clone(),
        profile: cfg.step.profile.clone(),
        options,
        fp8,
    };
    let config = spec.clone();
    let worker = thread::Builder::new()
        .name("q4-direct".to_owned())
        .spawn(move || {
            match draft {
                Some(df) => speculative::run(config, load, df, tx, rx),
                None => run(config, load, tx, rx),
            }
            .map_err(|e| e.to_string())
        })
        .map_err(|e| e.to_string())?;
    let Ok((ledger, profile)) = started.recv() else {
        return Err(worker
            .join()
            .map_err(|_| failed_close(&teardown, "direct owner panicked at load".into()))?
            .err()
            .unwrap_or_else(|| "direct owner closed before load".to_owned()));
    };
    Ok(Box::new(Engine {
        remote: synchronous,
        vision,
        image_limits: (cfg.vision_max_patches, cfg.vision_max_tokens),
        pending: Vec::new(),
        last_vision: None,
        tapped,
        verify,
        draft: info,
        max_ctx: cfg.max_ctx,
        stats,
        spec,
        ledger,
        profile,
        requests: Some(commands),
        worker: Some(worker),
        teardown,
    }))
}

impl GenEngine for Engine {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn spec_info(&self) -> Option<crate::engine::qwen3::spec::readout::SpecInfo> {
        self.draft.clone()
    }
    fn max_ctx(&self) -> u64 {
        self.max_ctx
    }
    fn hbm_bytes(&self) -> Ledger {
        self.ledger
    }
    fn prefix_stats(&self) -> Option<crate::engine::qwen3::prefix_cache::PrefixStats> {
        *self.stats.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn live_profile(&self) -> Option<ProfileHandle> {
        Some(self.profile.clone())
    }
    fn teardown_status(&self) -> Option<Teardown> {
        Some(self.teardown.clone())
    }
    fn is_poisoned(&self) -> bool {
        self.requests.is_none()
    }
    fn vision_spec(&self) -> Option<&VisionSpec> {
        self.vision.as_ref()
    }
    fn set_request_images(&mut self, images: Vec<PreparedImage>) -> Reply<()> {
        self.pending.clear();
        if !images.is_empty() {
            let vs = self.vision.as_ref().ok_or("Qwen4 Direct vision is disabled")?;
            let (max_patches, max_tokens) = self.image_limits;
            let mut left = if max_tokens == 0 { self.max_ctx } else { max_tokens.min(self.max_ctx) } as usize;
            for image in &images {
                let n = super::worker::checked_image(vs, image, &mut left).map_err(|e| e.to_string())?;
                if n != image.pixels.len() || image.n_patches() as u64 > max_patches {
                    return Err("Direct image is incomplete or exceeds the patch budget".into());
                }
            }
        }
        self.pending = images;
        Ok(())
    }
    fn last_vision_report(&self) -> Option<VisionReport> {
        self.last_vision.clone()
    }
    fn generate_cancellable(
        &mut self,
        prompt: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Reply<GenReport> {
        self.last_vision = None;
        let images = std::mem::take(&mut self.pending);
        if let Some(k) = self.verify {
            speculative::admit_for(prompt, params, k, self.remote, self.max_ctx)?;
        } else {
            step::admit(prompt, params)?;
        }
        if params.insight.is_some() && !self.tapped {
            return Err("Direct NIC readouts were not enabled for this model".into());
        }
        let stop = Arc::new(AtomicBool::new(false));
        let cancelled = || cancel.is_some_and(|b| b.load(Ordering::Relaxed));
        stop.store(cancelled(), Ordering::Relaxed);
        let (reply, events) = mpsc::sync_channel(1);
        // Keep the usual pipelined handoff when there is no per-launch writer.
        let (ack, delivered) = if self.remote || self.profile.has_launch_sink() {
            let (tx, rx) = mpsc::sync_channel(1);
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };
        if self
            .requests
            .as_ref()
            .ok_or("closed direct engine")?
            .send(Request {
                prompt: prompt.to_vec(),
                images,
                params: params.clone(),
                cancel: stop.clone(),
                reply,
                delivered,
            })
            .is_err()
        {
            self.requests.take();
            return Err("direct owner unavailable".into());
        }
        loop {
            if cancelled() {
                stop.store(true, Ordering::Relaxed);
            }
            match events.recv_timeout(Duration::from_millis(20)) {
                Ok(Ok(Event::Token(id))) => {
                    on_token(id);
                    if let Some(ack) = &ack {
                        if cancelled() {
                            stop.store(true, Ordering::Relaxed);
                        }
                        let _ = ack.send(());
                    }
                }
                Ok(Ok(Event::Vision(report))) => self.last_vision = Some(report),
                Ok(Ok(Event::Complete(report))) => return Ok(*report),
                Ok(Ok(Event::Rejected(e))) => return Err(e),
                Ok(Err(e)) => {
                    self.requests.take();
                    return Err(e);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(_) => {
                    self.requests.take();
                    return Err("direct owner exited during generation".into());
                }
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.requests.take();
        if let Some(worker) = self.worker.take() {
            if let Err(e) = worker
                .join()
                .unwrap_or_else(|_| Err("direct owner panicked".into()))
            {
                eprintln!("[gaudium] Direct-SCAL shutdown error: {e}");
                failed_close(&self.teardown, e);
            }
        }
    }
}

struct Model<'a> {
    remote: Option<&'a super::worker::Remote>,
    plan: &'a DecodePlan,
    readout: Option<&'a Path>,
    live: &'a crate::live_report::LiveReporter,
    programs: Programs,
    shortlist: Option<super::shortlist::DeviceShortlist>,
    streamed: bool,
    resume: Option<super::prefix::Archive>,
    save: Option<super::prefix::Archive>,
    hbm: ResidentBuffer,
    sram: ResidentBuffer,
    ple: HostPle,
    lease: &'a Lease,
    spec: &'a ModelSpec,
    verbose: bool,
}

// Pinned SDK DagSession Compact mode reserves three setup pages in shared
// HBM in addition to user commands. The host DMA staging pool is separate.
pub(super) const SETUP: u64 = 3 * 4096;
pub(super) const COMPACT: u64 = 3 << 20;

fn allocation(
    plan: &DecodePlan,
    cache: cache::Layout,
    nic_bytes: u64,
    shortlist_bytes: u64,
) -> Result<DagConfig> {
    Ok(DagConfig {
        hbm_bytes: plan
            .storage
            .bytes()
            .checked_add(cache.total)
            .and_then(|n| n.checked_add(nic_bytes))
            .and_then(|n| n.checked_add(shortlist_bytes))
            .ok_or("Direct HBM budget overflow")?
            .checked_next_multiple_of(4096)
            .ok_or("HBM plan overflow")?,
        shared_bytes: SHARED,
    })
}

impl super::Options {
    fn tap_plan(self, spec: &ModelSpec, probes: Option<&Path>, profile: bool, max_ctx: u64) -> Reply<Option<DirectPlan>> {
        let opt = crate::nic::options::get();
        if !opt.any() && !opt.observatory {
            return Ok(None);
        }
        if !profile || self.schedule != Schedule::Token {
            return Err("Direct NIC taps require --q4-direct-nic and --q4-direct-plan token".into());
        }
        DirectPlan::new(super::super::insight::tap_model(spec), max_ctx, 1, probes)
    }

    /// The HBM bytes of a block verifier load of `cfg`, and of each prompt position it keeps
    /// (as many as [`Self::kept_config`] plans).
    pub(crate) fn verifier_bytes(self, spec: &ModelSpec, cfg: &EngineConfig, profile: bool) -> Reply<(u64, [u64; 2])> {
        let cfg = &self.kept_config(spec, cfg, profile)?;
        let taps = self.tap_plan(spec, cfg.probes_file.as_deref(), profile, cfg.max_ctx)?;
        let (_, report, kept) = verifier_plan(self, cfg, spec, taps.as_ref())?;
        Ok((plan_total(&report)?, [prefix_slots(cfg), kept]))
    }

    /// What keeps a load of `cfg` without a drafter on the engine that reads one row a step: the
    /// diagnostic option asked for. `None`: the load is a block verifier, as every load with a
    /// drafter or a seed. `taps_here`: this process gets the NIC profile (a worker's parent asks
    /// for the taps itself).
    // TODO(rusty-bends-overhaul): a load that names no diagnostic option is a block verifier, so
    // no context, image or prompt reuse is refused for want of a drafter.
    fn diagnostic(self, cfg: &EngineConfig, readout: bool, resume: bool, taps_here: bool) -> Option<&'static str> {
        [
            (readout, "--q4-save-readout"),
            (cfg.q4_save_prefill.is_some(), "--q4-save-prefill"),
            (resume, "--q4-resume-prefill"),
            (!cfg.step.profile.is_empty(), "--profile-steps"),
            (taps_here, "--q4-direct-nic on the command line"),
            (self != Self::TOKEN, "a --q4-direct-plan or --q4-direct-g2r1 other than token with reports"),
        ]
        .into_iter()
        .find_map(|(asked, name)| asked.then_some(name))
    }

    /// Why a load of `cfg` runs the engine that reads one row a step: its `diagnostic` option
    /// ([`Self::diagnostic`]), or because that is all it needs. `None`: a block verifier.
    /// Every route (command line, server admission, worker) asks here.
    // Plain text goes away from here, and the served one-row route with it, once the block
    // verifier's K=0 step is as fast as the one-row step.
    // TODO(rusty-bends-overhaul): a load that asks for anything the one-row engine lacks (a longer
    // context, a drafter, images, FP8, saved prompts) is a block verifier unless it names a
    // diagnostic option.
    pub(crate) fn one_row(self, cfg: &EngineConfig, diagnostic: Option<&'static str>) -> Option<&'static str> {
        let plain = self == Self::TOKEN
            && cfg.spec.is_none()
            && cfg.max_ctx == KV_CHUNK
            && cfg.vision_max_patches == 0
            && cfg.prompt_store.is_none()
            && matches!(cfg.precision, WeightPrecision::Bf16 | WeightPrecision::Auto);
        diagnostic.or(plain.then_some(PLAIN))
    }

    /// The HBM bytes of a served one-lane load of `cfg`, on the engine it gets, and the prompt
    /// positions a block verifier keeps with the bytes of each.
    pub(crate) fn served_bytes(self, spec: &ModelSpec, cfg: &EngineConfig, profile: bool) -> Reply<(u64, [u64; 2])> {
        if self.one_row(cfg, None).is_none() {
            return self.verifier_bytes(spec, cfg, profile);
        }
        let park = self.park_plan(spec, cfg, profile)?;
        Ok((self.serving_bytes(spec, prefix_slots(cfg), park, cfg.probes_file.as_deref(), profile)?, [0; 2]))
    }

    /// `cfg` with the prompt positions a load of it keeps (`direct_prefix::fit_kept`): the
    /// `--prefix-cache` count, or the default, shrunk to what fits beside the
    /// context in the card's HBM. The worker is told this count and plans it as told.
    /// `profile`: whether the load was given a staged NIC profile.
    pub(crate) fn kept_config(self, spec: &ModelSpec, cfg: &EngineConfig, profile: bool) -> Reply<EngineConfig> {
        let mut cfg = cfg.clone();
        if let Some(store) = cfg.prompt_store.as_ref() {
            // a prompt on disk is a kept position, so the load keeps one where it has room for it
            crate::prompt_store::Store::check_dir(store)?;
            cfg.prefix_slots = cfg.prefix_slots.max(1);
        }
        let cfg = &cfg;
        // (the taps each plan below runs, as its load plans them)
        let taps = self.tap_plan(spec, cfg.probes_file.as_deref(), profile, cfg.max_ctx)?;
        let taps = taps.as_ref();
        let usable = || crate::engine::direct_hbm::limit().ok();
        let with = |n: u64| EngineConfig { prefix_slots: n, ..cfg.clone() };
        let slots = crate::engine::direct_prefix::fit_kept("Qwen4 Direct", prefix_slots(cfg), usable, |n| {
            if self.one_row(cfg, None).is_some() {
                return plan_total(&self.serving_plan(spec, n, None, taps)?);
            }
            plan_total(&verifier_plan(self, &with(n), spec, taps)?.1)
        })?;
        Ok(with(slots))
    }

    /// Check the same resident plan as the worker without opening a device.
    pub(crate) fn serving_bytes(
        self,
        spec: &ModelSpec,
        slots: u64,
        park: Option<ParkPlan>,
        probes: Option<&Path>,
        profile: bool,
    ) -> Reply<u64> {
        let taps = self.tap_plan(spec, probes, profile, KV_CHUNK)?;
        let report = self.serving_plan(spec, slots, park, taps.as_ref())?;
        // TODO(rusty-bends-overhaul): The five disjoint classes, including
        // page padding and SDK reservations, fit the reported capacity.
        report
            .totals()
            .into_iter()
            .try_fold(0u64, u64::checked_add)
            .ok_or_else(|| "Direct-SCAL serving allocation overflow".into())
    }

    pub(super) fn serving_plan(self, spec:&ModelSpec, slots:u64, park:Option<ParkPlan>, taps:Option<&DirectPlan>)
        -> Reply<crate::engine::mem_report::MemReport>
    {
        let nic_bytes = taps.map_or(0, DirectPlan::hbm_bytes);
        let shortlist_bytes = super::shortlist::reserved_bytes(1);
        let plan = self.decode_plan(spec)?;
        let cache = cache::Layout::new(&plan, slots)
            .and_then(|c| c.with_park(park))
            .map_err(|e| e.to_string())?;
        allocation(&plan, cache, nic_bytes, shortlist_bytes)
            .and_then(|config| memory_plan(&plan, config, cache, nic_bytes, shortlist_bytes))
            .map_err(|e| e.to_string())
    }

    fn decode_plan(self, spec: &ModelSpec) -> Reply<DecodePlan> {
        Ok(if self.schedule == Schedule::Token {
            DecodePlan::token(spec)?
        } else {
            DecodePlan::resident(spec)?
        }
        .0)
    }

    /// Prefix parking of a T=1 load of `cfg` (`--prefix-park-gb`, `engine/park_tier.rs`): what
    /// its parent told a worker, or what is asked beside the rest of the plan in the card's HBM
    /// (what is asked when no card is visible). `profile`: the load has a NIC profile. Parks
    /// nothing, with a log line, when not even one slot fits or the load keeps no prompt
    /// position.
    pub(crate) fn park_plan(self, spec: &ModelSpec, cfg: &EngineConfig, profile: bool) -> Reply<Option<ParkPlan>> {
        let block = self.one_row(cfg, None).is_none();
        self.park_with(spec, prefix_slots(cfg), cfg.park.as_ref(), cfg.park_told, block, cfg.probes_file.as_deref(), profile)
    }

    /// [`Self::park_plan`] of a load that keeps `slots` positions, asked `ask`, told `told`;
    /// `block`: a block verifier.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn park_with(
        self,
        spec: &ModelSpec,
        slots: u64,
        ask: Option<&crate::prefix_park::Config>,
        told: Option<(u64, u64)>,
        block: bool,
        probes: Option<&Path>,
        profile: bool,
    ) -> Reply<Option<ParkPlan>> {
        // (a worker told no slot parks nothing, as one told nothing)
        let told = told.filter(|&(n, _)| n > 0);
        if told.is_none() && ask.is_none() {
            return Ok(None);
        }
        if block || slots == 0 {
            eprintln!(
                "[gaudium] Qwen4 Direct prefix park: off ({})",
                if block {
                    "the block verifiers keep their prompt positions on the card only"
                } else {
                    "it parks the positions prefix reuse keeps, and this load keeps none: --prefix-cache 0"
                }
            );
            return Ok(None);
        }
        let plan = self.decode_plan(spec)?;
        let (base, usable) = match told {
            Some(_) => (0, None),
            None => (
                self.serving_bytes(spec, slots, None, probes, profile)?,
                crate::media::probe::probe_hw_media().map(|p| p.dram_size_bytes).filter(|&b| b > 0),
            ),
        };
        cache::park(&plan, slots, told, ask, base, usable).map_err(|e| format!("Qwen4 Direct prefix park: {e}"))
    }
}

/// The HBM bytes of a memory plan.
fn plan_total(report: &crate::engine::mem_report::MemReport) -> Reply<u64> {
    Ok(report.totals().into_iter().try_fold(0u64, u64::checked_add).ok_or("Direct serving allocation overflow")?)
}

/// Why a text load runs the one-row engine.
const PLAIN: &str = "BF16 text at 4096 positions without a drafter";

/// Says in the load log which engine a load got, why, and what it plans.
pub(super) fn note_engine(one_row: Option<&str>, report: &crate::engine::mem_report::MemReport) {
    eprintln!("{}", engine_line(one_row, report.total_bytes()));
}

fn engine_line(one_row: Option<&str>, bytes: u64) -> String {
    let gib = bytes as f64 / (1u64 << 30) as f64;
    match one_row {
        Some(why) => format!("[gaudium] Qwen4 Direct engine: one row a step ({why}), {gib:.2} GiB of HBM planned"),
        None => format!("[gaudium] Qwen4 Direct engine: block verifier, {gib:.2} GiB of HBM planned"),
    }
}

/// Prompt positions a load of `cfg` keeps (`--prefix-cache`), one row at a time or with a block
/// verifier (whose copies also hold the drafter's context).
pub(crate) fn prefix_slots(cfg: &EngineConfig) -> u64 {
    cfg.prefix_slots.min(crate::engine::direct_prefix::MAX_SLOTS)
}

fn memory_plan(
    plan: &DecodePlan,
    config: DagConfig,
    cache: cache::Layout,
    nic_bytes: u64,
    shortlist_bytes: u64,
) -> Result<crate::engine::mem_report::MemReport> {
    use crate::verified::HbmCat::{CatCheckpoints, CatOther, CatScratch};
    let s = &plan.storage;
    let mut report = s.report();
    // TODO(rusty-bends-overhaul): Slab intervals and SDK reservations cover the total allocation once.
    let padding = config
        .hbm_bytes
        .checked_sub(s.bytes())
        .and_then(|p| p.checked_sub(cache.total))
        .and_then(|p| p.checked_sub(nic_bytes))
        .and_then(|p| p.checked_sub(shortlist_bytes))
        .ok_or("short HBM allocation")?;
    report.add(
        CatCheckpoints,
        "prefix-cache",
        "Direct prompt states",
        cache.kept(),
    );
    if cache.parked() > 0 {
        report.add(
            crate::verified::HbmCat::CatKv,
            "kv-park",
            "prompts parked beside the held one (--prefix-park-gb)",
            cache.parked(),
        );
    }
    report.add(
        CatScratch,
        "shortlist",
        "Direct logit shortlist",
        shortlist_bytes,
    );
    for (part, name, bytes) in [
        ("model", "page padding", padding),
        ("NIC", "Direct readouts", nic_bytes),
        ("SCAL", "commands and kernels", config.shared_bytes),
        ("SCAL", "setup pages", SETUP),
        ("SCAL", "H6 coefficients", H6_BYTES),
        ("SCAL", "Compact tables", COMPACT),
    ] {
        report.add(CatOther, part, name, bytes);
    }
    report.set_source("SCAL", "Direct-SCAL resident session");
    let extra = SETUP + H6_BYTES + COMPACT + config.shared_bytes;
    if !report.matches_plan(config.hbm_bytes + extra)
        || report.totals()
            != [
                s.weights,
                s.kv + cache.parked(),
                s.recurrent + cache.kept(),
                s.step_io + shortlist_bytes,
                padding + extra + nic_bytes,
            ]
        || !report.unclassified().is_empty()
    {
        return Err(format!(
            "incomplete direct allocation plan: {:?}",
            report.unclassified()
        )
        .into());
    }
    Ok(report)
}

impl Reader {
    // TODO(rusty-bends-overhaul): The original opener only admits the original
    // Compact digest. Either G2R1 mode requires both report ports on this owner.
    fn open(self, config: DagConfig) -> Result<DagSession> {
        crate::engine::direct_hbm::check_free(config.hbm_bytes.saturating_add(config.shared_bytes))?;
        Ok(match self {
            Self::Compact => DagSession::open_compact_mme(config)?,
            Self::G2r1Parallel | Self::G2r1Reports => DagSession::open_compact_mme_reports(config)?,
        })
    }

    // TODO(rusty-bends-overhaul): Only one reader can own each drained
    // snapshot. Explicit G2R1 modes never retry or fall back on failure.
    pub(super) fn configure(self, session: &mut DagSession, verbose: bool) -> Result<()> {
        match self {
            Self::Compact => {
                configure_readback(|enable| session.set_parallel_mme_readback(enable), verbose)?
            }
            Self::G2r1Parallel => {
                session.set_mme_completion_reports(false)?;
                session.set_parallel_mme_readback(true)?;
            }
            Self::G2r1Reports => {
                session.set_parallel_mme_readback(false)?;
                session.set_mme_completion_reports(true)?;
            }
        }
        Ok(())
    }
}

// The token program is submitted once per row, so its host cost is the idle
// setup and the completion wait. Both MME cores are read together, the run
// table continues from the idle cursor, identical tables are shared and a
// verified idle state carries to the next submission. A short spin on the
// completion counter needs a spare CPU and is skipped without one.
// TODO(rusty-bends-overhaul): Every option keeps the SDK's per-row
// activation and completion checks. Only where they are read changes.
fn configure_token(session: &mut DagSession, verbose: bool) -> Result<()> {
    const SPIN: Duration = Duration::from_millis(10);
    let cpus = std::thread::available_parallelism()?.get();
    let policy = CompactSetupPolicy {
        allow_nonzero_initial_cursor: true,
        parallel_setup_readback: true,
        share_identical_tables: true,
        carry_verified_idle_state: true,
        ..CompactSetupPolicy::NONE
    };
    session
        .set_compact_setup_policy(policy)
        .map_err(|e| format!("token setup policy: {e}"))?;
    if session.compact_setup_policy() != policy {
        return Err("token setup policy was not applied".into());
    }
    let spin = cpus >= 3;
    if spin {
        session.set_completion_spin_limit(SPIN)?;
    }
    if verbose {
        eprintln!("[gaudium] Direct-SCAL token setup: {cpus} CPUs, completion spin {spin}");
    }
    Ok(())
}

// TODO(rusty-bends-overhaul): Select once before submission. Only a healthy
// Compact session can fall back to serial snapshots of both drained ARCs.
fn configure_readback(mut set: impl FnMut(bool) -> Result<()>, verbose: bool) -> Result<()> {
    if let Err(error) = set(true) {
        // The SDK checks session health and Compact ownership on both calls.
        // Never retry a read or a validation failure after work has started.
        set(false).map_err(|e| format!("MME readback setup: {error}, serial setup: {e}"))?;
        eprintln!("[gaudium] Direct-SCAL using serial MME readback: {error}");
    } else if verbose {
        eprintln!("[gaudium] Direct-SCAL using parallel MME readback");
    }
    Ok(())
}

fn run(
    spec: ModelSpec,
    load: Load,
    ready: SyncSender<(Ledger, ProfileHandle)>,
    requests: Receiver<Request>,
) -> Result<()> {
    let model_dir = load.model.as_path();
    let kernels = load.kernels.as_path();
    let start = Instant::now();
    let token = load.options.schedule == Schedule::Token;
    let (plan, g) = if token {
        DecodePlan::token(&spec)?
    } else {
        DecodePlan::resident(&spec)?
    };
    let resume = load
        .resume
        .as_ref()
        .map(|dir| super::prefix::Archive::open(dir, model_dir, &g, false))
        .transpose()?;
    let save = load
        .save
        .as_ref()
        .map(|dir| super::prefix::Archive::open(dir, model_dir, &g, true))
        .transpose()?;
    let store = SafetensorsStore::open(model_dir)?;
    let root = crate::json::parse_json(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
    let ple = HostPle::open(
        model_dir,
        &store,
        root.get("text_config").unwrap_or(&root),
        &[1],
        spec.n_layers,
    )?
    .ok_or("missing Direct-SCAL PLE table")?;
    if ple.dim != HIDDEN || ple.tables.len() != 1 || ple.tables[0].0 != 1 {
        return Err("unsupported PLE layout for direct decode".into());
    }
    let objects = Objects::load(&plan, kernels)?;
    let authenticated = objects.authenticate()?;
    let shortlist_objs = super::shortlist::Objects::load_if_present(kernels)?;
    let mut bytes = Vec::new();
    File::open(load.h6)?
        .take(H6_BYTES + 1)
        .read_to_end(&mut bytes)?;
    let coefficients = Coefficients::verify(H6_VERSION, &bytes)?;
    let (_exclusive, lease) = Lease::acquire_for(load.remote.as_ref().and_then(|r|r.queue_member))?;
    let layout = cache::Layout::new(&plan, load.prefix_slots)?.with_park(load.park)?;
    let nic_bytes = load.taps.as_ref().map_or(0, DirectPlan::hbm_bytes);
    let shortlist_bytes = super::shortlist::reserved_bytes(1);
    let config = allocation(&plan, layout, nic_bytes, shortlist_bytes)?;
    let mem_report = memory_plan(&plan, config, layout, nic_bytes, shortlist_bytes)?;
    if let Some(remote) = &load.remote {
        remote.inherit_queue_membership();
    }
    // The device can already be open while the SDK initializes its queues.
    let live = crate::live_report::LiveReporter::for_active_device(model_dir);
    live.set_phase("loading", "opening Direct-SCAL");
    let verified = VerifiedArcs::default();
    let mut session = match load.nic.as_deref() {
        Some(root) => super::nic_profile::open(root, load.options.reader, config, &lease, &verified),
        None => load.options.reader.open(config),
    }?;
    // The guard is declared after the session, so the mailbox retires
    // before the SDK closes on any early return or unwind.
    let mut taps = None;
    let outcome = (|| -> Result<()> {
        lease.verify()?;
        load.options.reader.configure(&mut session, load.verbose)?;
        if token {
            configure_token(&mut session, load.verbose)?;
        }
        if load.verbose {
            eprintln!(
                "[gaudium] Direct-SCAL reader={:?} schedule={:?} streamed={}",
                load.options.reader,
                load.options.schedule,
                load.options.streamed()
            );
        }
        live.set_phase("loading", "preparing Direct-SCAL programs");
        mem_report.log_plan();
        if load.remote.is_none() {
            note_engine(load.one_row, &mem_report);
        }
        mem_report.publish_live(&live);
        // TODO(rusty-bends-overhaul): The complete model fits in a single
        // checked user slab and all activation views lie in the owned SRAM.
        if session.hbm_max_alloc() < plan.storage.bytes() {
            return Err("no contiguous direct model segment".into());
        }
        let hbm = session
            .alloc_hbm(plan.storage.bytes())
            .map_err(|e| format!("allocate model HBM: {e}"))?;
        let sram = session
            .alloc_sram(SRAM_BYTES)
            .map_err(|e| format!("allocate model SRAM: {e}"))?;
        if sram.span() != Arena::sram(SRAM_BYTES)?.backing() {
            return Err("unexpected Direct-SCAL SRAM mapping".into());
        }
        if let Some(archive) = resume.as_ref().or(save.as_ref()) {
            archive.check_bindings(&plan.bind_storage(hbm.span())?)?;
        }
        session
            .install_h6(&coefficients)
            .map_err(|e| format!("install H6: {e}"))?;
        let graph =
            Graph::new(&plan, &g, hbm.span()).map_err(|e| format!("bind graph storage: {e}"))?;
        let programs = Programs::prepare(
            graph,
            &authenticated,
            &mut session,
            &lease,
            resume.is_some() || save.is_some(),
            load.options.schedule,
        )
        .map_err(|e| format!("prepare resident programs: {e}"))?;
        if load.verbose {
            programs.log_schedules();
        }
        programs
            .verify(&mut session)
            .map_err(|e| format!("verify resident commands: {e}"))?;
        let shortlist = match &shortlist_objs {
            Some(objs) => {
                let bound = plan.bind_storage(hbm.span())?;
                let logits = bound.tensor("logits", false)?;
                if logits != bound.tensor("logits", true)? {
                    return Err("parity-dependent Direct logits span".into());
                }
                let mode = if token {
                    super::shortlist::PrepareMode::MixedPipeline
                } else {
                    super::shortlist::PrepareMode::Grouped
                };
                Some(super::shortlist::DeviceShortlist::prepare(
                    &mut session,
                    &lease,
                    objs,
                    &[(1, logits)],
                    1,
                    mode,
                )?)
            }
            None => None,
        };
        // The copies of prompt reuse get the command space the engine's own programs leave.
        let mut cache = layout.prepare(&mut session, hbm, plan.storage.weights, &lease)?;
        if let Some(stats) = cache.stats() {
            eprintln!(
                "[gaudium] Direct-SCAL prefix cache: {} positions, {} bytes each",
                stats.slots, stats.slot_bytes
            );
            *load.stats.lock().unwrap_or_else(|e| e.into_inner()) = Some(stats);
        }
        cache.verify(&mut session)?;
        let hot = plan.hot.values().map(|s| s.bytes()).sum::<u64>();
        eprintln!(
            "[gaudium] Direct-SCAL prepared both parities, {} kernels, {} HBM bytes, SRAM {hot} hot + {} scratch, {} command pages, {:.3}s",
            authenticated.len(), hbm.bytes(), plan.scratch_bytes,
            session.total_command_pages() - session.free_command_pages(), start.elapsed().as_secs_f64()
        );
        live.set_phase("loading", "uploading Direct-SCAL weights");
        weights::upload(&plan, token, &store, &spec, &mut session, hbm, sram, &lease, &live)?;
        // Match the Synapse control's logical byte estimate. This includes
        // SRAM hits and is not a hardware HBM counter.
        live.prime_launch(readout::step_key(1, false), || {
            readout::step(&spec, KV_CHUNK, 1)
        });
        let owner = Model {
            remote: load.remote.as_deref(),
            plan: &plan,
            readout: load.readout.as_deref(),
            live: &live,
            programs,
            shortlist,
            streamed: load.options.streamed(),
            resume,
            save,
            hbm,
            sram,
            ple,
            lease: &lease,
            spec: &spec,
            verbose: load.verbose,
        };
        owner.verify_environment(&mut session)?;
        taps = load.taps.map(|p| taps::bind(p, &owner, &mut session, &verified)).transpose()?;
        eprintln!(
            "[gaudium] Qwen4-35B-A3B BF16 Direct-SCAL ready in {:.3}s, no libSynapse.so",
            start.elapsed().as_secs_f64()
        );
        live.set_phase("idle", "ready");
        ready
            .send((mem_report.totals(), live.profile_handle()))
            .map_err(|_| "direct load cancelled")?;
        for (idx, request) in requests.into_iter().enumerate() {
            let mut done = owner.generate(
                &mut session,
                &request,
                &load.profile,
                idx as u64,
                &mut cache,
                taps.as_mut(),
            );
            if let Ok(report) = done.as_mut() {
                report.park = cache.park_last();
            }
            if let Some(observer) = taps.as_mut().and_then(Taps::observer) {
                observer.finish()?;
            }
            cache.end(&request.prompt, &done);
            if let Some(stats) = cache.stats() {
                *load.stats.lock().unwrap_or_else(|e| e.into_inner()) = Some(stats);
            }
            live.end_request_with(match &done {
                Ok(r) if r.stopped_by_cancel => "cancelled",
                Ok(_) => "done",
                Err(_) => "error",
            });
            match done {
                Ok(report) => {
                    let _ = request.reply.send(Ok(Event::Complete(Box::new(report))));
                }
                Err(err) => {
                    // TODO(rusty-bends-overhaul): A host-only failure leaves
                    // no pending work. The next request resets all state.
                    if err.is::<PickRejected>() {
                        owner.verify_environment(&mut session)?;
                        let _ = request.reply.send(Ok(Event::Rejected(err.to_string())));
                        continue;
                    }
                    let message = err.to_string();
                    let _ = request.reply.send(Err(message));
                    return Err(err);
                }
            }
        }
        owner.verify_environment(&mut session)?;
        cache.verify(&mut session)?;
        owner.programs.verify(&mut session)
    })();
    live.set_phase("closing", "releasing Direct-SCAL");
    let outcome = match taps.map(|t| t.close(None)).transpose() {
        Ok(_) => outcome,
        Err(e) => Err(failed_close(&load.teardown, format!("Direct NIC close: {e}")).into()),
    };
    if let Err(e) = session.close() {
        // The load can fail before there is an Engine to drop. In either
        // case the server must suppress further card acquisition on failure.
        let reason = match outcome {
            Ok(()) => format!("Direct-SCAL close: {e}"),
            Err(problem) => format!("{problem}, Direct-SCAL close: {e}"),
        };
        return Err(failed_close(&load.teardown, reason).into());
    }
    outcome
}

#[cfg(test)]
#[test]
fn direct_launches_wait_for_token_delivery_and_observe_cancellation() {
    let live = crate::live_report::LiveReporter::in_memory("gaudium", "test", "engine");
    let profile = live.profile_handle();
    let (commands, rx) = mpsc::sync_channel::<Request>(0);
    let worker = thread::spawn(move || {
        let r = rx.recv().unwrap();
        assert!(r.delivered.is_some());
        live.begin_request(1, "K=0", "");
        live.first_token(Some(1.0), 1);
        r.token(10)?;
        assert!(!r.cancel.load(Ordering::Relaxed));
        live.step(1, 0, 0);
        r.token(20)?;
        assert!(r.cancel.load(Ordering::Relaxed));
        live.end_request_with("cancelled");
        let report = GenReport {
            generated_tokens: vec![10, 20],
            launches: 1,
            stopped_by_cancel: true,
            ..GenReport::default()
        };
        r.reply.send(Ok(Event::Complete(Box::new(report)))).unwrap();
        let next = rx.recv().unwrap();
        assert!(next.delivered.is_none());
        next.token(30)?;
        next.reply
            .send(Ok(Event::Complete(Box::default())))
            .unwrap();
        Ok(())
    });
    let mut engine = Engine {
        remote: false,
        tapped: false,
        verify: None,
        draft: None,
        vision: None,
        image_limits: (0,0),
        pending: vec![],
        last_vision: None,
        max_ctx: KV_CHUNK,
        stats: cache::Stats::default(),
        spec: crate::engine::qwen4::tests::spec_35b(),
        ledger: [0; 5],
        profile,
        requests: Some(commands),
        worker: Some(worker),
        teardown: Teardown::default(),
    };
    let handle = engine.live_profile().unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let feed = seen.clone();
    handle.set_launch_sink(Some(Box::new(move |ev| {
        if ev.gen_tokens != 0 {
            feed.lock().unwrap().push(ev.gen_tokens as i32);
        }
    })));
    let cancel = AtomicBool::new(false);
    let params = GenParams::default();
    let report = engine
        .generate_cancellable(&[1], &params, Some(&cancel), &mut |id| {
            seen.lock().unwrap().push(id);
            cancel.store(id == 20, Ordering::Relaxed);
        })
        .unwrap();
    assert!(report.stopped_by_cancel);
    assert_eq!(handle.request_summary().unwrap().launches, 1);
    handle.set_launch_sink(None);
    engine
        .generate_cancellable(&[1], &params, None, &mut |id| seen.lock().unwrap().push(id))
        .unwrap();
    assert_eq!(*seen.lock().unwrap(), [1, 10, 2, 20, 30]);
}

#[cfg(test)]
#[test]
fn a_host_rejection_keeps_the_owner_but_a_device_failure_retires_it() {
    let (commands, rx) = mpsc::sync_channel::<Request>(0);
    let worker = thread::spawn(move || {
        let a = rx.recv().unwrap();
        assert!(a.delivered.is_none());
        a.reply
            .send(Ok(Event::Rejected("no candidate".into())))
            .unwrap();
        let b = rx.recv().unwrap();
        b.reply.send(Err("failed drain".into())).unwrap();
        Err("failed drain".into())
    });
    let teardown = Teardown::default();
    let mut engine = Engine {
        remote: false,
        tapped: false,
        verify: None,
        draft: None,
        vision: None,
        image_limits: (0,0),
        pending: vec![],
        last_vision: None,
        max_ctx: KV_CHUNK,
        stats: cache::Stats::default(),
        spec: crate::engine::qwen4::tests::spec_35b(),
        ledger: [0; 5],
        profile: crate::live_report::LiveReporter::disabled().profile_handle(),
        requests: Some(commands),
        worker: Some(worker),
        teardown: teardown.clone(),
    };
    let request = |engine: &mut Engine| {
        engine
            .generate_cancellable(&[1], &GenParams::default(), None, &mut |_| {})
            .err()
            .unwrap()
    };
    assert_eq!(request(&mut engine), "no candidate");
    assert!(!engine.is_poisoned());
    assert_eq!(request(&mut engine), "failed drain");
    assert!(engine.is_poisoned());
    assert_eq!(request(&mut engine), "closed direct engine");
    drop(engine);
    assert_eq!(teardown.lock().unwrap().as_deref(), Some("failed drain"));
}

#[cfg(test)]
#[test]
fn readback_setup_requires_a_healthy_session_even_for_serial_fallback() {
    for (parallel, serial) in [(true, false), (false, true), (false, false)] {
        let mut calls = Vec::new();
        let result = configure_readback(
            |enable| {
                calls.push(enable);
                match enable {
                    true if !parallel => Err("helper unavailable".into()),
                    false if !serial => Err("session unavailable".into()),
                    _ => Ok(()),
                }
            },
            false,
        );
        assert_eq!(result.is_ok(), parallel || serial);
        assert_eq!(
            calls,
            if parallel {
                vec![true]
            } else {
                vec![true, false]
            }
        );
    }
}

#[cfg(test)]
#[test]
fn direct_model_memory_matches_the_resident_allocation() {
    let (plan, _) = DecodePlan::resident(&crate::engine::qwen4::tests::spec_35b()).unwrap();
    let mut config = DagConfig {
        hbm_bytes: plan.storage.bytes().next_multiple_of(4096),
        shared_bytes: SHARED,
    };
    let report = memory_plan(&plan, config, cache::Layout::default(), 0, 0).unwrap();
    assert_eq!(
        report.totals(),
        [70_069_836_416, 96_993_280, 198_475_776, 384, 54_309_888]
    );
    config.hbm_bytes = plan.storage.bytes() - 1;
    assert!(memory_plan(&plan, config, cache::Layout::default(), 0, 0).is_err());
    // Accounted non-zero shortlist scratch increases CatScratch by its exact reservation.
    let sl = super::shortlist::ScratchLayout::for_max_rows(1)
        .unwrap()
        .total_bytes;
    let cfg_sl = allocation(&plan, cache::Layout::default(), 0, sl).unwrap();
    let with_sl = memory_plan(&plan, cfg_sl, cache::Layout::default(), 0, sl)
        .unwrap()
        .totals();
    assert_eq!(with_sl[3], 384 + sl);
}

#[cfg(test)]
#[test]
fn token_layout_moves_fourteen_gathers_into_the_reported_step_buffers() {
    let spec = crate::engine::qwen4::tests::spec_35b();
    let (base, _) = DecodePlan::resident(&spec).unwrap();
    let (plan, _) = DecodePlan::token(&spec).unwrap();
    let totals = |plan: &DecodePlan| {
        let sl = super::shortlist::reserved_bytes(1);
        let config = allocation(plan, cache::Layout::default(), 0, sl).unwrap();
        memory_plan(plan, config, cache::Layout::default(), 0, sl)
            .unwrap()
            .totals()
    };
    let (old, new) = (totals(&base), totals(&plan));
    use super::Options;
    assert_eq!(
        Options::default().serving_bytes(&spec, 0, None, None, false).unwrap(),
        old.iter().sum::<u64>()
    );
    let token = Options::parse(Some("reports"), Some("token")).unwrap();
    assert_eq!(
        token.serving_bytes(&spec, 0, None, None, false).unwrap(),
        new.iter().sum::<u64>()
    );
    let sl = super::shortlist::reserved_bytes(1);
    let layout = cache::Layout::new(&plan, 4).unwrap();
    let cfg = allocation(&plan, layout, 0, sl).unwrap();
    let with = memory_plan(&plan, cfg, layout, 0, sl).unwrap().totals();
    assert_eq!(with[2], new[2] + layout.total);
    assert_eq!(
        token.serving_bytes(&spec, 4, None, None, false).unwrap(),
        with.iter().sum::<u64>()
    );
    assert!(token.serving_bytes(&spec, 17, None, None, false).is_err());
    assert!(memory_plan(
        &plan,
        allocation(&plan, cache::Layout::default(), 0, sl).unwrap(),
        layout,
        0,
        sl
    )
    .is_err());
    assert_eq!(new[..3], old[..3]);
    assert_eq!(new[3], old[3] + 14 * 2_228_224);
}

#[cfg(test)]
fn fp8_request(dir: &Path) -> EngineConfig {
    use crate::engine::qwen3::spec::{SpecConfig, SpecMethod};
    std::fs::create_dir_all(dir).unwrap();
    let act = dir.join("act.txt");
    let mut txt = String::new();
    for l in 0..40 {
        for s in ["h", "core", "h2", "ms", "me"] {
            txt.push_str(&format!("L{l}_{s} 2 30.0 1.0\n"));
        }
    }
    std::fs::write(&act, txt).unwrap();
    let mut cfg = EngineConfig::new(dir.into(), dir.into());
    cfg.precision = WeightPrecision::Fp8;
    cfg.fp8_act = Some(act);
    cfg.spec = Some(SpecConfig {
        method: SpecMethod::DFlash2 { draft_model: dir.into() },
        draft_k: vec![15],
    });
    cfg
}

/// The model as a load with `--precision fp8` (`dense`) or `hybrid-moe-fp8` resolves it, for
/// tests that plan and lower what such a load runs.
#[cfg(test)]
pub(super) fn resolved_fp8_spec(dense: bool) -> ModelSpec {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("gaudium_q4_fp8_spec_{}_{n}", std::process::id()));
    let mut cfg = fp8_request(&dir);
    if !dense {
        cfg.precision = WeightPrecision::HybridMoeFp8;
    }
    let mut spec = crate::engine::qwen4::tests::spec_35b();
    resolve_formats(&cfg, &mut spec).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    spec
}

#[cfg(test)]
#[test]
fn fp8_formats_resolve_before_the_card() {
    let dir = std::env::temp_dir().join(format!("gaudium_q4_direct_fp8_{}", std::process::id()));
    let mut cfg = fp8_request(&dir);
    let (act, drafter) = (cfg.fp8_act.take(), cfg.spec.take());
    let base = crate::engine::qwen4::tests::spec_35b();
    let run = |cfg: &EngineConfig, spec: &ModelSpec| {
        let mut spec = spec.clone();
        direct_precision(cfg, &mut spec, None).map(|s| (s, spec.fp8_weights, spec.fp8_moe_experts))
    };
    let note = |cfg: &EngineConfig| {
        let mut spec = base.clone();
        direct_precision(cfg, &mut spec, None).unwrap();
        quality_note(&spec)
    };
    // BF16 needs no table and changes nothing. It is what an alias without a format gets.
    for precision in [WeightPrecision::Auto, WeightPrecision::Bf16] {
        cfg.precision = precision;
        assert!(note(&cfg).is_none());
    }
    let (src, dense, experts) = run(&cfg, &base).unwrap();
    assert!(src.act.is_empty() && !dense && !experts);
    // A BF16 load refuses the files only an FP8 load reads.
    for precision in [WeightPrecision::Auto, WeightPrecision::Bf16] {
        for (table, cache) in [(act.clone(), None), (None, Some(dir.clone()))] {
            (cfg.precision, cfg.fp8_act, cfg.fp8_cache) = (precision, table, cache);
            let refusal = run(&cfg, &base).err().unwrap().to_string();
            assert!(refusal.contains("FP8 activation scales, cache"), "{refusal}");
        }
    }
    (cfg.fp8_act, cfg.fp8_cache) = (act.clone(), None);
    // FP8 runs on the block verifier, with or without a drafter. A diagnostic option, which
    // keeps the one-row engine, is refused by name.
    cfg.precision = WeightPrecision::Fp8;
    for spec in [None, drafter] {
        cfg.spec = spec;
        let (src, dense, experts) = run(&cfg, &base).unwrap();
        assert!(dense && experts && src.act.len() == 200);
    }
    let refusal = direct_precision(&cfg, &mut base.clone(), Some("--profile-steps")).err().unwrap().to_string();
    assert!(refusal.starts_with("--profile-steps"), "{refusal}");
    assert!(note(&cfg).unwrap().starts_with("FP8 weights: perplexity is 2.9 %"));
    cfg.precision = WeightPrecision::HybridMoeFp8;
    let (_, dense, experts) = run(&cfg, &base).unwrap();
    assert!(!dense && experts);
    // The key of a saved prompt names the format, and for FP8 the scales: another table counts
    // as another load.
    let mut stored = |precision| {
        cfg.precision = precision;
        cfg.fp8_act = act.clone().filter(|_| precision != WeightPrecision::Bf16);
        let mut spec = base.clone();
        direct_precision(&cfg, &mut spec, None).unwrap();
        stored_weights(&cfg, &spec)
    };
    let [bf16, fp8, hybrid] = [WeightPrecision::Bf16, WeightPrecision::Fp8, WeightPrecision::HybridMoeFp8].map(&mut stored);
    assert_eq!((bf16.as_str(), hybrid.as_str()), ("BF16", "BF16 with FP8 experts"));
    let table = dir.join("act.txt");
    std::fs::write(&table, std::fs::read_to_string(&table).unwrap().replace("L7_h 2 30.0", "L7_h 3 20.0")).unwrap();
    let other = stored(WeightPrecision::Fp8);
    assert!(fp8.starts_with("FP8, activation table ") && other.starts_with("FP8, ") && fp8 != other);
    cfg.precision = WeightPrecision::HybridMoeFp8;
    assert!(note(&cfg).unwrap().starts_with("FP8 experts: perplexity is 0.7 %"));
    // Native FP8 checkpoints and an FP8 head fail.
    let mut native = base.clone();
    native.fp8_quantized = true;
    assert!(run(&cfg, &native).is_err());
    cfg.precision = WeightPrecision::Fp8;
    cfg.lm_head = crate::engine::lm_head::LmHeadPrecision::Fp8;
    assert!(run(&cfg, &base).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Off-card: every weight of an FP8 verifier step, produced from the real
/// checkpoint and the shared converter cache, has its planned bytes.
#[cfg(test)]
#[test]
#[ignore = "needs GAUDIUM_QWEN4_DIR, GAUDIUM_DFLASH2_DIR and the model's FP8 table and cache"]
fn fp8_weights_pack_from_the_converter_cache() -> Result<()> {
    use crate::engine::qwen3::spec::{SpecConfig, SpecMethod};
    let var = |k: &str| std::env::var(k).map(PathBuf::from).map_err(|e| format!("{k}: {e}"));
    let model = var("GAUDIUM_QWEN4_DIR")?;
    let mut cfg = EngineConfig::new(model.clone(), PathBuf::new());
    cfg.spec = Some(SpecConfig { method: SpecMethod::DFlash2 { draft_model: var("GAUDIUM_DFLASH2_DIR")? }, draft_k: vec![] });
    cfg.fp8_act = std::env::var("GAUDIUM_FP8_ACT").ok().map(PathBuf::from);
    cfg.fp8_cache = std::env::var("GAUDIUM_FP8_CACHE").ok().map(PathBuf::from);
    let store = SafetensorsStore::open(&model)?;
    for precision in [WeightPrecision::Fp8, WeightPrecision::HybridMoeFp8] {
        cfg.precision = precision;
        let mut spec = crate::engine::model_spec(&model)?;
        spec.moe_routed = true;
        let fp8 = direct_precision(&cfg, &mut spec, None)?;
        let plan = super::planner::RowsPlan::build_ctx_capped(&spec, 1, 8192, 8)?;
        // Globals, one recurrent layer and one attention layer.
        let keep = |n: &str| crate::engine::qwen4::split_layer(n).is_none_or(|(l, _)| l == 0 || l == 3);
        let (mut codes, mut bf16) = (0u64, 0u64);
        let total = super::weights::packed::each_weight(&plan, &store, &spec, &fp8, keep, |name, m, data, _| {
            match m {
                Some(m) if m.fp8() => {
                    codes += data.len() as u64;
                    if data.iter().all(|&b| b == 0) {
                        return Err(format!("{name}: all-zero FP8 codes").into());
                    }
                }
                _ => bf16 += data.len() as u64,
            }
            Ok(())
        })?;
        eprintln!("PACK {precision:?}: {total} bytes, {codes} FP8 code bytes, {bf16} other");
        if codes == 0 {
            return Err("no FP8 codes packed".into());
        }
    }
    Ok(())
}

// Without a drafter, plain BF16 text at 4,096 positions runs the one-row engine, and a load that
// asks for anything more is a block verifier. A diagnostic option keeps the one-row engine, and a
// refusal names that option.
#[cfg(test)]
#[test]
fn only_plain_text_and_diagnostics_run_one_row_a_step() {
    use super::Options;
    let cfg = |ctx: u64, patches: u64| {
        let mut c = EngineConfig::new("model".into(), "kernels".into());
        (c.max_ctx, c.vision_max_patches, c.prefix_slots) = (ctx, patches, 3);
        c
    };
    let of = |c: &EngineConfig, o: Options, [readout, resume, taps]: [bool; 3]| {
        let d = o.diagnostic(c, readout, resume, taps);
        speculative::validate(c, o.one_row(c, d)).map(|v| v.map(|v| (v.info().is_some(), v.max_k())))
    };
    let verifier = Some((false, 0));
    for (ctx, patches, want) in
        [(4096, 0, None), (4096, 8192, verifier), (8192, 0, verifier), (262_144, 0, verifier), (1_048_576, 8192, verifier)]
    {
        assert_eq!(of(&cfg(ctx, patches), Options::TOKEN, [false; 3]).unwrap(), want);
        // parking is a server-wide option and never picks the engine
        let mut parked = cfg(ctx, patches);
        parked.park = Some(crate::prefix_park::Config { bytes: 1 << 30, rows: 4096, copy: Default::default() });
        assert_eq!(of(&parked, Options::TOKEN, [false; 3]).unwrap(), want);
    }
    // FP8 weights, saved prompts or a drafter need the block verifier at 4,096 positions too
    for set in [
        (|c| c.precision = WeightPrecision::Fp8) as fn(&mut EngineConfig),
        |c| c.precision = WeightPrecision::HybridMoeFp8,
        |c| c.prompt_store = Some(crate::prompt_store::Config { dir: "store".into(), save: None, limit: 1 << 30, any_build: false }),
        |c| c.spec = Some(crate::engine::qwen3::spec::SpecConfig {
            method: crate::engine::qwen3::spec::SpecMethod::DFusion, draft_k: vec![7] }),
    ] {
        let mut c = cfg(4096, 0);
        set(&mut c);
        assert_eq!(Options::TOKEN.one_row(&c, None), None);
    }
    let gib = 3 << 29;
    assert_eq!(engine_line(None, gib), "[gaudium] Qwen4 Direct engine: block verifier, 1.50 GiB of HBM planned");
    assert_eq!(
        engine_line(Options::TOKEN.one_row(&cfg(4096, 0), None), gib),
        "[gaudium] Qwen4 Direct engine: one row a step (BF16 text at 4096 positions without a drafter), 1.50 GiB of HBM planned"
    );
    let mut profile = cfg(4096, 0);
    profile.q4_save_prefill = Some("state".into());
    let windowed = Options::parse(Some("reports"), Some("windowed")).unwrap();
    for (c, o, flags, name) in [
        (&cfg(4096, 0), Options::TOKEN, [true, false, false], "--q4-save-readout"),
        (&cfg(4096, 0), Options::TOKEN, [false, true, false], "--q4-resume-prefill"),
        (&cfg(4096, 0), Options::TOKEN, [false, false, true], "--q4-direct-nic"),
        (&cfg(4096, 0), windowed, [false; 3], "--q4-direct-plan"),
        (&profile, Options::TOKEN, [false; 3], "--q4-save-prefill"),
    ] {
        assert_eq!(of(c, o, flags).unwrap(), None, "{name}");
        for (ctx, patches) in [(8192, 0), (4096, 256)] {
            let mut long = c.clone();
            (long.max_ctx, long.vision_max_patches) = (ctx, patches);
            assert!(of(&long, o, flags).unwrap_err().contains(name), "{name}");
        }
    }
}

// Parking bills its arena once, as K/V beside the kept positions, refuses a size that holds no
// slot with the numbers, and is off for a load that keeps no position.
#[cfg(test)]
#[test]
fn parking_adds_its_arena_to_the_plan_and_nothing_else() {
    let spec = crate::engine::qwen4::tests::spec_35b();
    let token = super::Options::parse(Some("reports"), Some("token")).unwrap();
    let plan = token.decode_plan(&spec).unwrap();
    let ask = crate::prefix_park::Config { bytes: 1 << 30, rows: 100_000, copy: Default::default() };
    let park = cache::park(&plan, 2, None, Some(&ask), 0, None).unwrap().unwrap();
    // a slot holds the whole 4,096-row chunk (the rows asked, in whole chunks) and the
    // recurrent pairs: the bytes of one kept position
    assert_eq!(
        (park.slots, park.slot_rows(), park.slot_bytes, park.state_bytes),
        (4, 4096, 96_993_280 + 132_317_184, 132_317_184)
    );
    let plain = token.serving_plan(&spec, 2, None, None).unwrap();
    let parked = token.serving_plan(&spec, 2, Some(park), None).unwrap();
    let [a, b] = [plain.totals(), parked.totals()];
    assert_eq!(b[1], a[1] + 4 * 229_310_464);
    assert_eq!([b[0], b[2], b[3], b[4]], [a[0], a[2], a[3], a[4]]);
    assert_eq!(
        token.serving_bytes(&spec, 2, Some(park), None, false).unwrap(),
        b.iter().sum::<u64>()
    );
    // what a parent told its worker is planned again the same way
    assert_eq!(cache::park(&plan, 2, Some((4, 4096)), None, 0, None).unwrap(), Some(park));
    assert!(cache::park(&plan, 2, Some((4, 8192)), None, 0, None).is_err());
    assert_eq!(token.park_with(&spec, 2, None, Some((4, 4096)), false, None, false).unwrap(), Some(park));
    assert_eq!(token.park_with(&spec, 2, None, Some((0, 0)), false, None, false).unwrap(), None);
    // no slot fits beside the rest of the plan, or in the size asked: nothing is parked
    let base = plain.total_bytes();
    assert_eq!(cache::park(&plan, 2, None, Some(&ask), base, Some(base + (100 << 20))).unwrap(), None);
    let small = crate::prefix_park::Config { bytes: 100 << 20, ..ask };
    assert_eq!(cache::park(&plan, 2, None, Some(&small), 0, None).unwrap(), None);
    // nothing asked, no kept position, or a block verifier: nothing is parked
    assert_eq!(token.park_with(&spec, 2, None, None, false, None, false).unwrap(), None);
    assert_eq!(token.park_with(&spec, 0, Some(&ask), None, false, None, false).unwrap(), None);
    assert_eq!(token.park_with(&spec, 2, Some(&ask), None, true, None, false).unwrap(), None);
}

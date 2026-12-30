//! One Direct-SCAL context per engine. The worker owns every SCAL handle
//! from open through drain and close, including when a caller disconnects.
#[cfg(feature = "rapid-family")]
pub(crate) use step::rapid;
mod cache;
mod profile;
mod speculative;
pub(super) use speculative::check_drafter_options;
pub(in crate::engine) mod step;
mod taps;
use crate::engine::insight::direct::{DirectPlan, Step as TapStep, Taps, VerifiedArcs};
use crate::engine::insight::direct::decode_capture::Capture;
use crate::engine::shared::{lease::Lease, session_size};
use super::{
    super::{readout, HostPle, KV_CHUNK},
    options::{Reader, Schedule},
    planner::DecodePlan,
    resident::{Graph, Objects, Programs, Result},
    weights,
};
use crate::{
    engine::{direct_calibrate::Calibration, direct_close::{self, Failed, Left, Teardown}, direct_experts::{reports::{self, Counters}, routes::opened}, direct_load::WeightFiles, direct_plans::{made_of, Plans}, fp8_graph::WeightPrecision, EngineConfig, GenEngine, GenParams, GenReport},
    live_report::ProfileHandle,
    model_spec::ModelSpec,
    safetensors::SafetensorsStore,
    synapse::profiler::ProfileWindow,
    vision::{PreparedImage, VisionSpec, VisionReport},
};
use crate::engine::direct_vit::qwen_vl::{self, Early, Site};
use crate::verified::VisDevice;
use g2cf_exec::{
    arena::{Arena, SRAM_BYTES},
    runtime::dag::{CompactSetupPolicy, DagConfig, DagReservation, DagSession, ResidentBuffer},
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

/// The scores of a finished row are not finite. It ends the request alone, as [`PickRejected`] does, but
/// nothing the request wrote is gone on from.
#[derive(Debug)]
pub(super) struct NotFinite;

impl std::fmt::Display for NotFinite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(crate::engine::direct_batch_pick::NOT_FINITE)
    }
}

impl std::error::Error for NotFinite {}

/// Whether `e` ends its request alone: it follows a completed row, and nothing is in flight.
// TODO(rusty-bends-overhaul): an error of the card, the ledger, the lease or a readback is never one.
pub(super) fn ends_alone(e: &(dyn std::error::Error + 'static)) -> bool {
    e.is::<PickRejected>() || e.is::<NotFinite>()
}

pub(super) fn finish_capture<W: std::io::Write>(capture: &mut Capture<W>, done: &Result<GenReport>) {
    match done {
        Err(error) if !ends_alone(&**error) => capture.abort(),
        _ => capture.end(),
    }
}

type Ledger = [u64; 5];
const SHARED: u64 = 48 << 20;
const VOCAB: u64 = 248_320;
const HIDDEN: usize = 2048;

pub use crate::engine::shared::sampling::validate_sampler;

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
            crate::threads::recv(delivered).map_err(|_| "direct token receiver closed")?;
        }
        Ok(())
    }
}

/// A failed finish is fatal even after a request-local rejection. Otherwise keep the work error's type.
fn after_readouts<T>(work: Result<GenReport>, finish: Result<T>) -> Result<(Result<GenReport>, T)> {
    match finish {
        Ok(value) => Ok((work, value)),
        Err(error) => Err(direct_close::both(work, Err(error)).unwrap_err()),
    }
}

/// Session hooks needed when closing a Qwen4 Direct owner after load or serving.
trait CloseSession {
    type Looked;
    fn last_look(&mut self) -> Self::Looked;
    fn settle(&mut self, why: String, teardown: &Teardown) -> String;
    fn end(self, looked: Self::Looked) -> Result<()>;
}

impl CloseSession for DagSession {
    type Looked = reports::Looked;
    fn last_look(&mut self) -> Self::Looked {
        reports::last_look(self)
    }
    fn settle(&mut self, why: String, teardown: &Teardown) -> String {
        crate::engine::direct_refusal::settled_or_noted(why, self, teardown)
    }
    fn end(self, looked: Self::Looked) -> Result<()> {
        reports::end(self, looked)
    }
}

/// Tracks a retiring request so fatal errors reach the caller before teardown begins, while
/// verification, close, and unwind paths still preserve every earlier cause in `teardown`.
struct OwnerEnd<'a> {
    teardown: &'a Teardown,
    /// Unnoted cause carried across post-request verification and teardown so a failed close or
    /// unwind never drops the original error.
    pending: Option<String>,
    asked: fn() -> bool,
}

impl<'a> OwnerEnd<'a> {
    fn new(teardown: &'a Teardown) -> Self {
        Self { teardown, pending: None, asked: crate::signals::term_requested }
    }

    #[cfg(test)]
    fn with_stop(teardown: &'a Teardown, asked: fn() -> bool) -> Self {
        Self { teardown, pending: None, asked }
    }

    /// A Rapid run that a stop cut short is a partial session, also behind a clean close: the owner
    /// ends with the stop as its error, and the runner never reports `closed`.
    // TODO(rusty-bends-overhaul): with a Rapid run attached, `close` returns no stop as a success.
    #[cfg(any(test, feature = "rapid-family"))]
    fn tell_stops(&mut self) {
        self.asked = || false;
    }

    fn arm_unwind(&mut self, cause: Option<String>) {
        self.pending = cause;
    }

    /// Delivers a fatal request error before teardown begins. Non-recoverable errors are noted in
    /// `teardown` before replying; recoverable refusals and requested stops stay unnoted until a
    /// later verification, close, or unwind fails.
    // TODO(rusty-bends-overhaul): fatal request errors are delivered before teardown, and every
    // non-recoverable failure is noted in teardown before any close step runs.
    fn fail_request(
        &mut self,
        reply: SyncSender<Reply<Event>>,
        error: Box<dyn std::error::Error>,
    ) -> Result<Left> {
        let failed = Failed::from(error);
        let why = failed.to_string();
        let left = failed.closed_when((self.asked)());
        if left.is_err() {
            direct_close::keep_closed(self.teardown, why.clone());
        } else {
            self.pending = Some(why.clone());
        }
        let _ = reply.send(Err(why));
        Ok(left?)
    }

    // TODO(rusty-bends-overhaul): end each request once, including a failed flush, and deliver its
    // reply before teardown begins.
    fn finish_request(
        &mut self,
        reply: SyncSender<Reply<Event>>,
        readouts: Result<(Result<GenReport>, Option<VisionReport>)>,
        end: impl FnOnce(&str),
        verify: impl FnOnce() -> Result<()>,
    ) -> Result<Option<Left>> {
        end(match &readouts {
            Ok((Ok(r), _)) if r.stopped_by_cancel => "cancelled",
            Ok((Ok(_), _)) => "done",
            _ => "error",
        });
        let (done, vision) = match readouts {
            Ok(done) => done,
            Err(error) => {
                let why = error.to_string();
                direct_close::keep_closed(self.teardown, why.clone());
                let _ = reply.send(Err(why));
                return Err(error);
            }
        };
        match done {
            Ok(report) => {
                if let Some(v) = vision {
                    let _ = reply.send(Ok(Event::Vision(v)));
                }
                let _ = reply.send(Ok(Event::Complete(Box::new(report))));
            }
            Err(e) if ends_alone(&*e) => {
                // A rejected host pick can leave the owner running only after verification.
                if let Err(check) = verify() {
                    let error = direct_close::both(Err::<(), _>(e), Err(check)).unwrap_err();
                    let why = error.to_string();
                    direct_close::keep_closed(self.teardown, why.clone());
                    let _ = reply.send(Err(why));
                    return Err(error);
                }
                let _ = reply.send(Ok(Event::Rejected(e.to_string())));
            }
            Err(e) => return self.fail_request(reply, e).map(Some),
        }
        Ok(None)
    }

    // TODO(rusty-bends-overhaul): a refusal permits reload only after verification and both closes
    // succeed; any failure or unwind during teardown preserves every earlier cause in `teardown`.
    // `retire_taps` follows `session` so any moved tap guard still drops before `session` on unwind.
    fn close<S: CloseSession, D: std::fmt::Display>(
        mut self,
        serving: bool,
        outcome: Result<()>,
        mut session: S,
        retire_taps: impl FnOnce() -> std::result::Result<(), D>,
        after_session: impl FnOnce(bool, bool, bool),
    ) -> Result<()> {
        let asked = (self.asked)();
        let refused = self.pending.take();
        let recoverable = serving && refused.is_some() && outcome.is_ok();
        let stopped_clean = serving
            && refused.is_none()
            && outcome
                .as_ref()
                .is_err_and(|e| Failed::from(e.to_string()).closed_when(asked).is_ok());
        let outcome = match refused {
            Some(why) => direct_close::both(Err(why), outcome),
            None => outcome,
        };
        if serving && !recoverable && !stopped_clean {
            if let Err(e) = &outcome {
                direct_close::keep_closed(self.teardown, e.to_string());
            }
        }
        self.arm_unwind(outcome.as_ref().err().map(ToString::to_string));
        let looked = session.last_look();
        let outcome = outcome.map_err(|e| if serving { e } else { session.settle(e.to_string(), self.teardown).into() });
        self.arm_unwind(outcome.as_ref().err().map(ToString::to_string));
        let outcome_err = outcome.is_err();
        let retired = retire_taps();
        let retired_ok = retired.is_ok();
        let outcome = closed_behind(outcome, "Direct NIC", retired, self.teardown);
        self.arm_unwind(outcome.as_ref().err().map(ToString::to_string));
        let closed = session.end(looked);
        let closed_ok = closed.is_ok();
        let recovered = (recoverable || stopped_clean) && retired_ok && closed_ok;
        let outcome = closed_behind(outcome, "Direct-SCAL", closed, self.teardown);
        after_session(outcome_err, retired_ok, closed_ok);
        self.arm_unwind(None);
        if recovered { Ok(()) } else { outcome }
    }
}

impl Drop for OwnerEnd<'_> {
    fn drop(&mut self) {
        if let Some(why) = self.pending.take() {
            direct_close::keep_closed(self.teardown, why);
        }
    }
}

/// The vision tower and where this load places its encoder. Decided the same way where the HBM is
/// planned and where the card is opened. `None`: images are not taken.
pub(super) fn vision_site(cfg: &EngineConfig, spec: &ModelSpec) -> Reply<Option<(VisionSpec, Site)>> {
    if cfg.vision_max_patches == 0 {
        return Ok(None);
    }
    let mut vs = VisionSpec::from_model_dir(&cfg.model_dir)?;
    vs.gelu_bf16 = cfg.vision_gelu_bf16;
    vs.without_deepstack("Direct Qwen4")?;
    let turned = vs.mrope_section.iter().sum::<u64>();
    if vs.out_hidden != HIDDEN as u64 || vs.merge != 2 || vs.patch == 0 || spec.rotary_dim != 64 || turned != spec.rotary_dim / 2 {
        return Err("incompatible Qwen4 Direct vision geometry".into());
    }
    let site = match cfg.vision_device {
        // Qwen4 Direct always runs routed matrix-engine firmware.
        VisDevice::VisCard => Site::Card(qwen_vl::tower(&vs, cfg.vision_max_patches)?),
        VisDevice::VisHost => Site::Host(cfg.vision_host_budget_bytes),
    };
    Ok(Some((vs, site)))
}

/// The encoder of [`vision_site`], as far as it is loaded before the card is opened.
pub(super) fn early_vision(site: Option<(VisionSpec, Site)>, store: &SafetensorsStore) -> Reply<Option<(VisionSpec, Early)>> {
    Ok(site.map(|(vs, site)| site.early(store, &vs).map(|early| (vs, early))).transpose()?)
}

/// Validates `--steer` for single-lane Qwen4 Direct before opening the card.
pub(super) fn validate_steer(
    cfg: &EngineConfig,
    spec: &ModelSpec,
    calibrating: bool,
) -> Reply<Option<crate::engine::direct_steer::SteerPlan>> {
    let rw = super::super::graphs::hc_stream_width(spec);
    let lanes = u32::try_from(cfg.lanes.max(1)).map_err(|_| "invalid steering lane count")?;
    crate::engine::direct_steer::SteerPlan::validate(
        cfg.steer_file.as_ref(),
        rw,
        rw,
        spec.n_layers as usize,
        lanes,
        1,
        &cfg.kernels_dir,
        calibrating,
    )
}

struct Load {
    /// Standalone JSONL uses the live verifier with a requested prompt tile size.
    batch: Option<super::multi::batch::WidePrompt>,
    vision: Option<(VisionSpec, Site)>,
    remote: Option<Arc<crate::engine::shared::worker_remote::Remote>>,
    taps: Option<DirectPlan>,
    capture: Option<crate::engine::insight::direct::decode_capture::Plan>,
    prefix_slots: u64,
    /// Prompts kept on disk (`--prompt-store`), of a block verifier, and what their key says of
    /// the weights.
    store: Option<(crate::prompt_store::Config, String)>,
    /// The option that asks for the one-row engine (`Options::diagnostic`).
    diagnostic: Option<&'static str>,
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
    ple_tier: crate::engine::qwen4_ple_tier::PleTier,
    ple_prefix_reserve: Option<u64>,
    /// Optional single-lane activation steering plan (`None` when `--steer` is off).
    steer: Option<crate::engine::direct_steer::SteerPlan>,
    /// Resolved usable Direct-SCAL HBM budget (bytes) for the block verifier load.
    hbm_limit: Option<u64>,
    /// An FP8 calibration load reads its prompts and generates nothing.
    calib: Option<Calibration>,
}

/// Resolve the requested weight formats before the card opens. FP8 codes
/// come from the shared converter and run on the block verifier only.
// TODO(rusty-bends-overhaul): a Direct load runs BF16 or FP8 weights from a BF16 or an FP8
// checkpoint, and neither FP8 weights nor an FP8 checkpoint reach the resident step. A format
// setting this load would not use is refused, never dropped.
pub(super) fn direct_precision(cfg: &EngineConfig, spec: &mut ModelSpec, diagnostic: Option<&str>) -> Result<super::weights::packed::Fp8Source> {
    let values = cfg.kv_fp8_values == Some(true);
    // (the values have codes of their own, which no weight format decides: `super::values`)
    let cfg = &EngineConfig { precision: cfg.precision.of_checkpoint(spec), kv_fp8_values: cfg.kv_fp8_values.filter(|_| !values), ..cfg.clone() };
    crate::engine::fp8_graph::require_bf16_or_converted(cfg, "Direct Qwen4")?;
    // Direct runs the routed experts only: the formats and the table's sites are those of that form.
    spec.moe_routed = true;
    let bf16 = cfg.precision == WeightPrecision::Bf16;
    if let Some(name) = diagnostic.filter(|_| !bf16 || values || spec.fp8_quantized) {
        return Err(format!("{name} runs the diagnostic engine that reads one row a step: BF16 weights of a BF16 checkpoint and BF16 values only. Leave it out for FP8").into());
    }
    spec.fp8_values = values;
    if bf16 {
        return Ok(Default::default());
    }
    let act = super::super::resolve_q4_formats(cfg, spec)?;
    if spec.fp8_weights && act.is_empty() {
        return Err("Direct Qwen4 FP8 weights need the activation scale table".into());
    }
    Ok(super::weights::packed::Fp8Source { act, cache: crate::engine::fp8_pack::cache_dir_of(cfg) })
}

/// The weight format in the key of a load's saved prompts. The activation scales of FP8 weights
/// decide the bytes of the state too.
// TODO(rusty-bends-overhaul): loads of other formats or other activation scales never have
// equal names.
pub(super) fn stored_weights(cfg: &EngineConfig, spec: &ModelSpec) -> String {
    let dense = crate::engine::direct_files::weights(cfg, spec.fp8_weights);
    // (the experts scale their rows as they run: of the table only the layers it keeps count)
    let kept: Vec<_> = spec.bf16_sites.iter().map(String::as_str).collect();
    let weights = match (spec.fp8_weights, spec.fp8_moe_experts) {
        (false, true) if kept.is_empty() => format!("{dense} with FP8 experts"),
        (false, true) => format!("{dense} with FP8 experts except {}", kept.join(" ")),
        (true, _) if !kept.is_empty() => format!("{dense} except {}", kept.join(" ")),
        _ => dense,
    };
    if spec.fp8_values { format!("{weights}, FP8 values") } else { weights }
}

/// What a load says about the measured quality of its weights, against the BF16 checkpoint's.
pub(super) fn quality_note(spec: &ModelSpec) -> Option<&'static str> {
    if spec.fp8_quantized {
        return Some(match (spec.fp8_weights, spec.fp8_moe_experts) {
            (true, _) => "FP8 weights from the FP8 release: another next token than the BF16 checkpoint's at 7 % of the positions scored",
            (false, true) => "FP8 experts from the FP8 release: another next token than the BF16 checkpoint's at 6 % of the positions scored",
            (false, false) => "the FP8 release read as BF16: another next token than the BF16 checkpoint's at 6 % of the positions scored",
        });
    }
    match (spec.fp8_weights, spec.fp8_moe_experts) {
        (true, _) => Some(
            "FP8 weights, all matrices (fp8-all): another next token than BF16's at 7 % of the positions scored, no loss on 1,910 tasks. fp8 converts the experts only and stays closer, BF16 is the default",
        ),
        (false, true) => Some(
            "FP8 experts, everything else in BF16 (fp8): another next token than BF16's at 6 % of the positions scored, no loss on 1,910 tasks. BF16 is the default",
        ),
        (false, false) => None,
    }
}

/// `spec` with the weight formats a Direct load of `cfg` runs, for its memory plan. Refuses
/// what that load refuses. (A served load has no diagnostic option.)
pub(crate) fn resolve_formats(cfg: &EngineConfig, spec: &mut ModelSpec) -> Reply<()> {
    speculative::check_drafter_options(cfg)?;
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
    draft: Option<crate::engine::shared::spec::SpecInfo>,
    max_ctx: u64,
    stats: cache::Stats,
    spec: ModelSpec,
    steer: Option<Arc<crate::steer::Steering>>,
    ledger: Ledger,
    profile: ProfileHandle,
    requests: Option<SyncSender<Request>>,
    worker: Option<JoinHandle<Reply<()>>>,
    teardown: Teardown,
    calib: Option<Calibration>,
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
    load_with_transport(cfg, h6, resume, options, readout, nic, Client::Local)
}

/// The load that measures activation scales. `nic`: the staged profile this process was started on. The
/// load opens through it and has no readers, so it is the block verifier like one without a profile.
pub(crate) fn load_calibrator(cfg: &EngineConfig, h6: &Path, options: super::Options, nic: Option<PathBuf>) -> Reply<Box<dyn GenEngine>> {
    load_with_transport(cfg, h6, None, options, None, None, Client::Measuring(nic))
}

/// A JSONL command is local, but it selects firmware like a load of several
/// lanes. Its staged profile does not request the diagnostic one-row engine.
pub(in crate::engine) enum Client {
    Local,
    /// A calibration, on the staged profile of its process where it has one ([`load_calibrator`]).
    Measuring(Option<PathBuf>),
    Worker(Arc<crate::engine::shared::worker_remote::Remote>),
    Batch(super::multi::batch::WidePrompt),
}

/// What a load of one lane is asked with, beside its configuration.
#[derive(Clone, Copy)]
pub(in crate::engine) struct Ask<'a> {
    pub(in crate::engine) resume: Option<&'a Path>,
    pub(in crate::engine) options: super::Options,
    pub(in crate::engine) readout: Option<&'a Path>,
    /// Whether the load is given a staged NIC profile.
    pub(in crate::engine) profile: bool,
    /// Whether this process is the worker of a parent, which asks for the taps and keeps the prompts itself.
    pub(in crate::engine) remote: bool,
}

/// A load of one lane as [`admit`] decides it, before a thread or the card is taken.
pub(in crate::engine) struct Admitted {
    /// The configuration the load runs: a calibration measures BF16 and keeps no prompt, and the prompt
    /// positions a load keeps are settled where `admit` was asked to.
    cfg: EngineConfig,
    spec: ModelSpec,
    resume: Option<PathBuf>,
    diagnostic: Option<&'static str>,
    fp8: super::weights::packed::Fp8Source,
    taps: Option<DirectPlan>,
    capture: Option<crate::engine::insight::direct::decode_capture::Plan>,
    draft: Option<speculative::Config>,
    steer: Option<crate::engine::direct_steer::SteerPlan>,
    site: Option<(VisionSpec, Site)>,
    ple_prefix_reserve: Option<u64>,
    calib: Option<Calibration>,
}

/// What a load of one lane of `cfg` is refused for before its card is asked for: the check a standalone
/// start runs ahead of the load, and ahead of the calibration that measures its table.
pub(crate) fn admit_load(cfg: &EngineConfig, options: super::Options, readout: Option<&Path>, profile: bool) -> Reply<()> {
    admit(cfg, Ask { resume: None, options, readout, profile, remote: false }, false).map(drop)
}

pub(in crate::engine) fn capture_plan(cfg: &EngineConfig, spec: &ModelSpec, options: super::Options) -> Reply<Option<crate::engine::insight::direct::decode_capture::Plan>> {
    let opts = crate::nic::options::get();
    if opts.capture_dir.is_none() {
        return Ok(None);
    }
    if options.schedule != Schedule::Token || cfg.fp8_calibrate {
        return Err("--tap-capture requires the Qwen4 Direct token or block-verifier schedule and a generation load".into());
    }
    let bf16 = cfg.precision.of_checkpoint(spec) == WeightPrecision::Bf16
        && !spec.fp8_quantized && !spec.fp8_weights && !spec.fp8_moe_experts
        && cfg.kv_fp8_values != Some(true);
    crate::engine::insight::direct::decode_capture::Plan::selected(&super::super::insight::tap_model(spec), cfg.lanes, bf16)
}

/// The HBM a load of one lane of `cfg` reserves: the plan of the engine [`admit`] chooses for it, the
/// block verifier with the prompt positions it keeps, or the one that reads one row a step.
// TODO(rusty-bends-overhaul): the engine whose bytes are told is the one the load runs.
pub(crate) fn serving_bytes(cfg: &EngineConfig, options: super::Options, readout: Option<&Path>, profile: bool) -> Reply<u64> {
    let adm = admit(cfg, Ask { resume: None, options, readout, profile, remote: false }, false)?;
    match adm.draft {
        Some(_) => options.verifier_bytes_for(&adm.spec, &adm.cfg, profile, false),
        None => options.serving_bytes(&adm.spec, adm.cfg.prefix_slots, adm.cfg.probes_file.as_deref(), profile),
    }
}

/// Decides a load of one lane, or refuses it with the reason. The load itself runs this
/// ([`load_with_transport`]), so nothing is refused there that is not refused here. `settle`: whether the prompt positions
/// the load keeps are fitted to the card's memory, which plans the load and needs its kernels: a load
/// does, the check ahead of it leaves that to the load.
// TODO(rusty-bends-overhaul): every refusal of a load of one lane that needs no card is made here, in
// one order, for the load and for the check before it.
pub(in crate::engine) fn admit(cfg: &EngineConfig, ask: Ask<'_>, settle: bool) -> Reply<Admitted> {
    let Ask { resume, options, readout, profile, remote } = ask;
    if cfg.fp8_calibrate && crate::nic::options::get().capture_dir.is_some() {
        return Err("--tap-capture requires a Qwen4 Direct generation load".into());
    }
    // TODO(rusty-bends-overhaul): a calibration measures an ordinary BF16 load that keeps no prompt.
    let calib = Calibration::of(cfg, !matches!(cfg.precision, WeightPrecision::Bf16 | WeightPrecision::Auto))?;
    let measured;
    let cfg = if calib.is_some() {
        measured = EngineConfig { precision: WeightPrecision::Bf16, fp8_calibrate: false, prefix_slots: 0, ..cfg.clone() };
        &measured
    } else {
        cfg
    };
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
    let capture = capture_plan(cfg, &spec, options)?;
    let taps_here = !remote && profile;
    let diagnostic = options.diagnostic(cfg, readout.is_some(), resume.is_some(), taps_here);
    let fp8 = direct_precision(cfg, &mut spec, diagnostic).map_err(|e| e.to_string())?;
    // (a worker is told what its parent decided)
    let stored;
    let cfg = if settle && (cfg.prompt_store.is_some() || cfg.prefix_slots > 0) && diagnostic.is_none() && !remote {
        stored = options.kept_config_for(&spec, cfg, profile, false)?;
        &stored
    } else {
        cfg
    };
    let taps = options.tap_plan(&spec, cfg.probes_file.as_deref(), profile, cfg.max_ctx)?;
    let draft = speculative::validate(cfg, diagnostic)?;
    if remote && !cfg.step.profile.is_empty() {
        return Err("Direct Qwen4 serving does not support --profile-steps".into());
    }
    if remote && draft.as_ref().is_some_and(|d| d.root().is_some() && d.is_pinned()) {
        return Err("Direct serving chooses DFlash2 width per request".into());
    }
    if let Some(dir) = draft.as_ref().and_then(speculative::Config::root) {
        super::multi::live::admit_drafter(dir, &spec, cfg.max_ctx).map_err(|e| e.to_string())?;
    }
    if draft.is_none() {
        if cfg.steer_file.is_some() {
            return Err(format!(
                "{}: Direct Qwen4 at one row a step does not support steering; use the block verifier",
                crate::nic::options::STEER_FLAG
            ));
        }
        crate::engine::option_support::check_direct(cfg, "Direct Qwen4 at one row a step")?;
    }
    let steer = validate_steer(cfg, &spec, calib.is_some())?;
    if let Some(draft) = &draft {
        speculative::group_of(draft, taps.is_some(), steer.is_some()).map_err(|e| e.to_string())?;
    }
    let site = vision_site(cfg, &spec)?;
    if site.is_some() && draft.is_none() {
        return Err("Qwen4 Direct vision needs the block verifier".into());
    }
    let ple_prefix_reserve = super::super::ple_storage::direct_prefix_reserve(cfg);
    crate::engine::qwen4_ple::plan_direct_ple(cfg)?;
    Ok(Admitted { cfg: cfg.clone(), spec, resume: resume.map(Path::to_owned), diagnostic, fp8, taps, capture, draft, steer, site, ple_prefix_reserve, calib })
}

pub(in crate::engine) fn load_with_transport(
    cfg: &EngineConfig,
    h6: &Path,
    resume: Option<&Path>,
    options: super::Options,
    readout: Option<&Path>,
    nic: Option<&Path>,
    client: Client,
) -> Reply<Box<dyn GenEngine>> {
    crate::engine::direct_hbm::check_in_process_placement(cfg)?;
    let (remote, batch, own) = match client {
        Client::Local => (None, None, None),
        Client::Measuring(own) => (None, None, own),
        Client::Worker(remote) => (Some(remote), None, None),
        Client::Batch(width) => (None, Some(width), None),
    };
    let synchronous = remote.is_some();
    let ask = Ask { resume, options, readout, profile: nic.is_some(), remote: remote.is_some() };
    let Admitted { cfg, spec, resume, diagnostic, fp8, taps, capture, draft, steer, site, ple_prefix_reserve, calib } = admit(cfg, ask, true)?;
    let cfg = &cfg;
    if let Some(note) = quality_note(&spec) {
        eprintln!("[gaudium] Qwen4 Direct: {note}");
    }
    let tapped = taps.is_some();
    let steer_arc = steer.as_ref().map(|p| p.steering.clone());
    let info = draft.as_ref().and_then(speculative::Config::info);
    let verify = draft.as_ref().map(speculative::Config::max_k);
    let vision = site.as_ref().map(|(vs, _)| vs.clone());
    crate::signals::register_direct()?;
    let (commands, rx) = mpsc::sync_channel(0);
    let (tx, started) = mpsc::sync_channel(1);
    let teardown = cfg.teardown_err.clone().unwrap_or_default();
    let stats = cache::Stats::default();
    let mut options = options;
    use super::multi::batch::{firmware, Firmware};
    let nic = match batch.map(|_| firmware()).transpose()? {
        Some(Firmware::Staged(path)) => Some(path),
        Some(Firmware::Compact) => {
            options.reader = Reader::Compact;
            None
        }
        Some(Firmware::Reports) => None,
        None => nic.map(Path::to_owned).or(own),
    };
    // TODO(rusty-bends-overhaul): no load opens a card whose size could not be read, also without a drafter.
    let limit = crate::engine::direct_hbm::limit_for(cfg)?;
    let hbm_limit = draft.is_some().then_some(limit);
    let load = Load {
        batch,
        vision: site,
        remote,
        taps,
        capture,
        prefix_slots: cfg.prefix_slots,
        store: cfg.prompt_store.clone().map(|store| (store, stored_weights(cfg, &spec))),
        diagnostic,
        stats: stats.clone(),
        teardown: teardown.clone(),
        model: cfg.model_dir.clone(),
        nic,
        readout: readout.map(Path::to_owned),
        kernels: cfg.kernels_dir.clone(),
        verbose: cfg.verbose,
        h6: h6.to_path_buf(),
        resume,
        save: cfg.q4_save_prefill.clone(),
        profile: cfg.step.profile.clone(),
        options,
        fp8,
        ple_tier: cfg.ple_tier.unwrap_or_default(),
        ple_prefix_reserve,
        steer,
        hbm_limit,
        calib: calib.clone(),
    };
    let config = spec.clone();
    let worker = crate::threads::spawn_os(
        thread::Builder::new().name("q4-direct".to_owned()),
        move || {
            match draft {
                Some(df) => speculative::run(config, load, df, tx, rx,
                    #[cfg(feature = "rapid-family")]
                    None,
                ),
                None => run(config, load, tx, rx),
            }
            .map_err(|e| e.to_string())
        },
    )
    .map_err(|e| e.to_string())?;
    let Ok((ledger, profile)) = started.recv() else {
        return Err(worker
            .join()
            .map_err(|_| direct_close::keep_closed(&teardown, "direct owner panicked at load"))?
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
        steer: steer_arc,
        ledger,
        profile,
        requests: Some(commands),
        worker: Some(worker),
        teardown,
        calib,
    }))
}

impl GenEngine for Engine {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn steer_patch(&self) -> Option<Arc<crate::steer::Steering>> {
        self.steer.clone()
    }
    fn spec_info(&self) -> Option<crate::engine::shared::spec::SpecInfo> {
        self.draft.clone()
    }
    fn max_ctx(&self) -> u64 {
        self.max_ctx
    }
    fn hbm_bytes(&self) -> Ledger {
        self.ledger
    }
    fn prefix_stats(&self) -> Option<crate::engine::shared::prefix_cache::PrefixStats> {
        *self.stats.lock().unwrap_or_else(|e| e.into_inner())
    }
    fn fp8_calibration(&self) -> Option<crate::engine::fp8_graph::ActCalibrator> {
        self.calib.as_ref().map(Calibration::measured)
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
                let n = crate::vision::preprocess::checked_direct_image(vs, image, &mut left).map_err(|e| e.to_string())?;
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
            direct_close::owner_ended(worker.join(), "Direct-SCAL", &self.teardown);
        }
    }
}

struct Model<'a> {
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

/// What the open of this family's sessions takes, all on the Compact matrix image. The host DMA staging pool is separate.
pub(super) fn reserved(config: DagConfig) -> Result<DagReservation> {
    Ok(session_size::reserved(config, session_size::profile(true, false))?)
}

/// The lines of a memory plan for what a session takes beside its data.
pub(super) fn scal_lines(r: &DagReservation) -> [(&'static str, u64); 4] {
    [("commands and kernels", r.commands), ("setup pages", r.setup), ("H6 coefficients", r.coefficients), ("Compact tables", r.compact)]
}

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

/// A configuration with its kept positions settled, and its plan: the drafter and the memory.
type KeptPlan = (EngineConfig, (Option<PathBuf>, crate::engine::mem_report::MemReport));
/// What was settled for each configuration planned in this process ([`super::Options::kept_plan`]):
/// the plan, the kept positions and what parks beside them.
static PLANS: Plans<((Option<PathBuf>, crate::engine::mem_report::MemReport), u64, Option<(u64, u64)>)> = Plans::new(64);

impl super::Options {
    fn tap_plan(self, spec: &ModelSpec, probes: Option<&Path>, profile: bool, max_ctx: u64) -> Reply<Option<DirectPlan>> {
        let opt = crate::nic::options::get();
        if !opt.any() && !opt.observatory {
            return Ok(None);
        }
        if self.schedule != Schedule::Token {
            return Err("Direct NIC taps require --q4-direct-plan token".into());
        }
        let plan = DirectPlan::select(super::super::insight::tap_model(spec), max_ctx, crate::engine::insight::direct::Lanes::ONE, probes, true)?;
        crate::engine::insight::direct::stock::require_profile(plan.as_ref(), profile, "--q4-direct-nic")?;
        Ok(plan)
    }

    /// The HBM bytes of a served block verifier load of `cfg`, with the prompt positions it keeps
    /// ([`Self::kept_config`]).
    pub(crate) fn verifier_bytes(self, spec: &ModelSpec, cfg: &EngineConfig, profile: bool) -> Reply<u64> {
        self.verifier_bytes_for(spec, cfg, profile, true)
    }

    pub(super) fn verifier_bytes_for(
        self,
        spec: &ModelSpec,
        cfg: &EngineConfig,
        profile: bool,
        serving: bool,
    ) -> Reply<u64> {
        plan_total(&self.kept_plan_for(spec, cfg, profile, serving)?.1.1)
    }

    /// What keeps a load of `cfg` without a drafter on the engine that reads one row a step: the
    /// diagnostic option asked for. `None`: the load is a block verifier, as every load with a
    /// drafter or a seed. `taps_here`: this process gets the NIC profile (a worker's parent asks
    /// for the taps itself).
    // TODO(rusty-bends-overhaul): a load that names no diagnostic option is a block verifier, so
    // no context, image or prompt reuse is refused for want of a drafter.
    pub fn diagnostic(self, cfg: &EngineConfig, readout: bool, resume: bool, taps_here: bool) -> Option<&'static str> {
        self.diagnostic_flags(
            readout,
            cfg.q4_save_prefill.is_some(),
            resume,
            !cfg.step.profile.is_empty(),
            taps_here,
        )
    }

    /// Same check as [`Self::diagnostic`] from parsed CLI flags before an [`EngineConfig`] is
    /// constructed (so pre-setup validation reads no process-wide option `OnceLock`).
    pub fn diagnostic_flags(
        self,
        readout: bool,
        save_prefill: bool,
        resume: bool,
        profile_steps: bool,
        taps_here: bool,
    ) -> Option<&'static str> {
        [
            (readout, "--q4-save-readout"),
            (save_prefill, "--q4-save-prefill"),
            (resume, "--q4-resume-prefill"),
            (profile_steps, "--profile-steps"),
            (taps_here, "--q4-direct-nic on the command line"),
            (self != Self::TOKEN, "a --q4-direct-plan or --q4-direct-g2r1 other than token with reports"),
        ]
        .into_iter()
        .find_map(|(asked, name)| asked.then_some(name))
    }

    /// `cfg` with the prompt positions a load of it keeps (`direct_prefix::fit_kept`): the
    /// `--prefix-cache` count, or the default, shrunk to what fits beside the
    /// context in the card's HBM. The worker is told this count and plans it as told.
    /// `profile`: whether the load was given a staged NIC profile.
    #[cfg(feature = "rapid-family")]
    pub(crate) fn kept_config(self, spec: &ModelSpec, cfg: &EngineConfig, profile: bool) -> Reply<EngineConfig> {
        self.kept_config_for(spec, cfg, profile, false)
    }

    fn kept_config_for(
        self,
        spec: &ModelSpec,
        cfg: &EngineConfig,
        profile: bool,
        serving: bool,
    ) -> Reply<EngineConfig> {
        let taps = self.tap_plan(spec, cfg.probes_file.as_deref(), profile, cfg.max_ctx)?;
        Self::settled(cfg, &speculative::Planner::new(self, spec, taps.as_ref(), serving))
    }

    /// [`Self::kept_config`] and its plan for a served worker, as [`speculative::Planner::plan`] gives it.
    pub(in crate::engine) fn kept_plan(self, spec: &ModelSpec, cfg: &EngineConfig, profile: bool) -> Reply<KeptPlan> {
        self.kept_plan_for(spec, cfg, profile, true)
    }

    fn kept_plan_for(
        self,
        spec: &ModelSpec,
        cfg: &EngineConfig,
        profile: bool,
        serving: bool,
    ) -> Reply<KeptPlan> {
        let (plan, prefix_slots, park_told) = PLANS.get(
            format!("{self:?} {profile} {serving} {spec:?} {}", made_of(cfg, &[])),
            || {
                // (the taps each plan runs, as its load plans them)
                let taps = self.tap_plan(spec, cfg.probes_file.as_deref(), profile, cfg.max_ctx)?;
                let planner = speculative::Planner::new(self, spec, taps.as_ref(), serving);
                let cfg = Self::settled(cfg, &planner)?;
                Ok::<_, String>((planner.plan(&cfg)?, cfg.prefix_slots, cfg.park_told))
            },
        )?;
        // (the rest is the caller's own: a load has a stop and a teardown slot of its own)
        // TODO(rusty-bends-overhaul): this is what `settled` makes of `cfg`.
        Ok((EngineConfig { prefix_slots, park_told, park: None, ..cfg.clone() }, plan))
    }

    fn settled(cfg: &EngineConfig, planner: &speculative::Planner<'_>) -> Reply<EngineConfig> {
        let mut cfg = cfg.clone();
        if let Some(store) = cfg.prompt_store.as_ref() {
            // a prompt on disk is a kept position, so the load keeps one where it has room for it
            crate::prompt_store::Store::check_dir(store)?;
            cfg.prefix_slots = cfg.prefix_slots.max(1);
        }
        let cfg = &cfg;
        let usable_limit = crate::engine::direct_hbm::limit_opt_for(cfg)?;
        let usable = || usable_limit;
        let with = |n: u64| EngineConfig { prefix_slots: n, ..cfg.clone() };
        let slots = crate::engine::direct_prefix::fit_kept("Qwen4 Direct", prefix_slots(cfg), usable, |n| {
            plan_total(&planner.plan(&with(n))?.1)
        })?;
        // (parking gives way to the context and to the kept positions, without which it does nothing)
        let mut cfg = with(slots);
        if let (Some(ask), None) = (cfg.park.take(), cfg.park_told) {
            let nothing = EngineConfig { park_told: Some((0, 0)), ..cfg.clone() };
            cfg.park_told = Some(match slots {
                0 => (0, 0),
                _ => planner.park(&nothing, &ask)?,
            });
        }
        Ok(cfg)
    }

    /// Check the same resident plan as the worker without opening a device.
    pub(crate) fn serving_bytes(
        self,
        spec: &ModelSpec,
        slots: u64,
        probes: Option<&Path>,
        profile: bool,
    ) -> Reply<u64> {
        let taps = self.tap_plan(spec, probes, profile, KV_CHUNK)?;
        let report = self.serving_plan(spec, slots, taps.as_ref())?;
        // TODO(rusty-bends-overhaul): The five disjoint classes, including
        // page padding and SDK reservations, fit the reported capacity.
        report
            .totals()
            .into_iter()
            .try_fold(0u64, u64::checked_add)
            .ok_or_else(|| "Direct-SCAL serving allocation overflow".into())
    }

    pub(super) fn serving_plan(self, spec:&ModelSpec, slots:u64, taps:Option<&DirectPlan>)
        -> Reply<crate::engine::mem_report::MemReport>
    {
        let nic_bytes = taps.map_or(0, DirectPlan::hbm_bytes);
        let shortlist_bytes = super::shortlist::reserved_bytes(1);
        let plan = self.decode_plan(spec)?;
        let cache = cache::Layout::new(&plan, slots).map_err(|e| e.to_string())?;
        allocation(&plan, cache, nic_bytes, shortlist_bytes)
            .and_then(|config| memory_plan(&plan, config, cache, nic_bytes, shortlist_bytes))
            .map_err(|e| e.to_string())
    }

    /// The plan of [`Self::serving_plan`] with no kept position, and its bytes.
    pub(in crate::engine::qwen4) fn plan_report(self, spec: &ModelSpec) -> std::result::Result<(crate::engine::mem_report::MemReport, u64), String> {
        let report = self.serving_plan(spec, 0, None).map_err(|e| e.to_string())?;
        let total = plan_total(&report).map_err(|e| e.to_string())?;
        Ok((report, total))
    }

    fn decode_plan(self, spec: &ModelSpec) -> Reply<DecodePlan> {
        Ok(if self.schedule == Schedule::Token {
            DecodePlan::token(spec)?
        } else {
            DecodePlan::resident(spec)?
        }
        .0)
    }
}

/// The HBM bytes of a memory plan.
fn plan_total(report: &crate::engine::mem_report::MemReport) -> Reply<u64> {
    Ok(report.totals().into_iter().try_fold(0u64, u64::checked_add).ok_or("Direct serving allocation overflow")?)
}

/// Says in the load log which engine a load got, and what it plans: the block verifier, or the
/// one-row engine that a `diagnostic` option asks for.
pub(in crate::engine) fn note_engine(diagnostic: Option<&str>, report: &crate::engine::mem_report::MemReport) {
    eprintln!("{}", engine_line(diagnostic, report.total_bytes()));
}

fn engine_line(diagnostic: Option<&str>, bytes: u64) -> String {
    let gib = bytes as f64 / (1u64 << 30) as f64;
    match diagnostic {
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
        cache.total,
    );
    report.add(
        CatScratch,
        "shortlist",
        "Direct logit shortlist",
        shortlist_bytes,
    );
    for (part, name, bytes) in [
        ("model", "page padding", padding),
        ("NIC", "Direct readouts", nic_bytes),
    ] {
        report.add(CatOther, part, name, bytes);
    }
    let taken = reserved(config)?;
    for (name, bytes) in scal_lines(&taken) {
        report.add(CatOther, "SCAL", name, bytes);
    }
    report.set_source("SCAL", "Direct-SCAL resident session");
    let total = session_size::bytes(&taken);
    if !report.matches_plan(total)
        || report.totals()
            != [
                s.weights,
                s.kv,
                s.recurrent + cache.total,
                s.step_io + shortlist_bytes,
                padding + total - taken.data + nic_bytes,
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

pub(super) fn check_before_open(config: DagConfig) -> std::result::Result<(), String> {
    let patch = std::env::var_os("SCAL_CFG_OVERRIDE_PATH");
    let images = std::env::var_os("HABANA_SCAL_BIN_PATH");
    let wide = crate::engine::direct_owner::wide_commands_of(patch.as_deref().map(Path::new), images.as_deref().map(Path::new));
    let profile = session_size::profile(true, wide > 0);
    let reservation = session_size::reserved(config, profile)?;
    crate::engine::direct_hbm::check_free(&reservation, profile)
}

impl Reader {
    /// Checks the images [`Self::open`] asks for, without a card. The SDK takes no folder that holds a NIC
    /// image as well.
    // TODO(rusty-bends-overhaul): images that pass here pass the SDK's check of [`Self::open`].
    pub(super) fn preflight(self) -> std::result::Result<(), String> {
        match self {
            Self::Compact => g2cf_exec::runtime::dag_compact_preflight(),
            Self::G2r1Parallel | Self::G2r1Reports => g2cf_exec::runtime::dag_report_preflight(),
        }
        .map_err(|e| e.to_string())
    }

    // TODO(rusty-bends-overhaul): The original opener only admits the original
    // Compact digest. Either G2R1 mode requires both report ports on this owner.
    fn open(self, config: DagConfig) -> Result<DagSession> {
        check_before_open(config)?;
        Ok(match self {
            Self::Compact => opened(DagSession::open_compact_mme(config)?)?,
            Self::G2r1Parallel | Self::G2r1Reports => opened(DagSession::open_compact_mme_reports(config)?)?,
        })
    }

    // TODO(rusty-bends-overhaul): Only one reader can own each drained
    // snapshot. Explicit G2R1 modes never retry or fall back on failure.
    pub(super) fn configure(self, session: &mut DagSession, lease: &Lease, verbose: bool) -> Result<Counters> {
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
                return Counters::start(session, || Ok(lease.before_program()?));
            }
        }
        Ok(Counters::default())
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
    let files = WeightFiles::open(model_dir, [])?;
    let root = crate::json::parse_json(&std::fs::read_to_string(model_dir.join("config.json"))?)?;
    let ple = HostPle::open(
        model_dir,
        &files.model,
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
    super::host::check_resident_host(&plan, &spec, crate::engine::direct_load::packing::load_threads())?;
    let (_exclusive, lease) = Lease::acquire_for(None)?;
    let layout = cache::Layout::new(&plan, load.prefix_slots)?;
    let nic_bytes = load.taps.as_ref().map_or(0, DirectPlan::hbm_bytes);
    let shortlist_bytes = super::shortlist::reserved_bytes(1);
    let config = allocation(&plan, layout, nic_bytes, shortlist_bytes)?;
    let mem_report = memory_plan(&plan, config, layout, nic_bytes, shortlist_bytes)?;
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
    let mut serving = false;
    let mut last = OwnerEnd::new(&load.teardown);
    let outcome = (|| -> Result<()> {
        lease.verify()?;
        let mut on = load.options.reader.configure(&mut session, &lease, load.verbose)?;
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
        note_engine(load.diagnostic, &mem_report);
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
        files.unchanged()?;
        weights::upload(&plan, token, &files.model, &spec, &mut session, hbm, sram, &lease, &live)?;
        // (every weight is on the card, and the lookup table has file handles of its own)
        drop(files);
        // Match the Synapse control's logical byte estimate. This includes
        // SRAM hits and is not a hardware HBM counter.
        live.prime_launch(readout::step_key(1, false), || {
            readout::step(&spec, KV_CHUNK, 1)
        });
        let owner = Model {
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
        taps = load.taps.map(|p| taps::bind(p, &owner, &mut session, &verified, model_dir)).transpose()?;
        let mut capture = load.capture.map(|p| taps::bind_capture(p, &owner)).transpose()?;
        eprintln!(
            "[gaudium] Qwen4-35B-A3B BF16 Direct-SCAL ready in {:.3}s, no libSynapse.so",
            start.elapsed().as_secs_f64()
        );
        lease.before_program()?;
        live.set_phase("idle", "ready");
        serving = true;
        ready
            .send((mem_report.totals(), live.profile_handle()))
            .map_err(|_| "direct load cancelled")?;
        if let Err(e) = owner.ple.start_direct_ram(load.ple_tier, load.ple_prefix_reserve) {
            eprintln!("[gaudium] PLE background RAM loader not started: {e}");
        }
        let mut left = Left::Whole;
        for (idx, request) in requests.into_iter().enumerate() {
            // (a schedule that streams its programs needs the reports)
            if !load.options.streamed() {
                if let Err(e) = on.before_step(&mut session) {
                    left = last.fail_request(request.reply, e)?;
                    break;
                }
            }
            let ple_before = owner.ple.direct_stats();
            let done = if let Some(capture) = capture.as_mut() {
                capture.begin(&request.prompt);
                let done = owner.generate::<true>(&mut session, &request, &load.profile, idx as u64, &mut cache, taps.as_mut(), Some(capture));
                finish_capture(capture, &done);
                done
            } else {
                owner.generate::<false>(&mut session, &request, &load.profile, idx as u64, &mut cache, taps.as_mut(), None)
            };
            owner.ple.log_direct_request_delta(&ple_before);
            let finished = taps.as_mut().and_then(Taps::observer)
                .map_or(Ok(()), |observer| observer.finish().map_err(Into::into));
            let readouts = after_readouts(done, finished).map(|(done, ())| {
                cache.end(&request.prompt, &done);
                if let Some(stats) = cache.stats() {
                    *load.stats.lock().unwrap_or_else(|e| e.into_inner()) = Some(stats);
                }
                (done, None)
            });
            if let Some(end) = last.finish_request(
                request.reply, readouts, |status| live.end_request_with(status),
                || owner.verify_environment(&mut session),
            )? {
                left = end;
                break;
            }
        }
        left.verified(|| {
            owner.verify_environment(&mut session)?;
            cache.verify(&mut session)?;
            owner.programs.verify(&mut session)
        })
    })();
    live.set_phase("closing", "releasing Direct-SCAL");
    // The load can fail before there is an Engine to drop. In either
    // case the server must suppress further card acquisition on failure.
    last.close(
        serving,
        outcome,
        session,
        || taps.map_or(Ok(()), |t| t.close(None)),
        |_, _, _| {},
    )
}

#[cfg(test)]
#[test]
fn recoverable_rejections_leave_the_next_request_in_the_capture() -> std::io::Result<()> {
    let mut bytes = Vec::new();
    {
        let mut capture = Capture::for_test(&mut bytes, "L39_R_out", 39)?;
        for (token, result) in [
            (7, Err(PickRejected("no token".into()).into())),
            (8, Err(NotFinite.into())),
            (9, Ok(GenReport::default())),
        ] {
            capture.begin(&[token]);
            finish_capture(&mut capture, &result);
        }
    }
    // Each prompt (tag 1, one token) has an end record (tag 3, zero steps).
    let requests: Vec<_> = [1_u32, 1, 7, 3, 0, 1, 1, 8, 3, 0, 1, 1, 9, 3, 0]
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    assert!(bytes.ends_with(&requests));
    Ok(())
}

#[cfg(test)]
#[test]
fn a_reusable_request_finishes_live_and_replies_without_closing() {
    let teardown = Teardown::default();
    let mut last = OwnerEnd::new(&teardown);
    for (status, done, expected_reject) in [
        ("error", Err(PickRejected("no candidate".into()).into()), Some("no candidate")),
        ("error", Err(NotFinite.into()), Some(crate::engine::direct_batch_pick::NOT_FINITE)),
        ("done", Ok(GenReport::default()), None),
        ("cancelled", Ok(GenReport { stopped_by_cancel: true, ..Default::default() }), None),
    ] {
        let (reply, events) = mpsc::sync_channel(1);
        let mut ended = None;
        let next = last
            .finish_request(reply, after_readouts(done, Ok(None)), |s| ended = Some(s.to_string()), || Ok(()))
            .unwrap();
        assert_eq!(ended.as_deref(), Some(status));
        assert!(next.is_none() && last.pending.is_none() && teardown.lock().unwrap().is_none());
        match events.try_recv().unwrap().unwrap() {
            Event::Rejected(e) => assert_eq!((status, Some(e.as_str())), ("error", expected_reject)),
            Event::Complete(r) => assert_eq!(status, if r.stopped_by_cancel { "cancelled" } else { "done" }),
            _ => panic!("unexpected reply"),
        }
    }
}

#[cfg(test)]
#[test]
fn diagnostic_request_readouts_preserve_results_and_report_fatal_failures() {
    for (work, finish, expected) in [
        (None, None, None),
        (Some("host pick rejected"), None, None),
        (None, Some("observer worker stopped"), Some("observer worker stopped")),
        (Some("host pick rejected"), Some("observer worker stopped"), Some("host pick rejected; then observer worker stopped")),
        (Some("observer worker stopped"), Some("observer worker stopped"), Some("observer worker stopped")),
    ] {
        let done = match work {
            Some(why) => Err(PickRejected(why.into()).into()),
            None => Ok(GenReport { generated_tokens: vec![7], ..GenReport::default() }),
        };
        let finished = finish.map_or(Ok(()), |why| Err(std::io::Error::other(why).into()));
        let outcome = after_readouts(done, finished);
        if let Some(expected) = expected {
            let error = outcome.unwrap_err();
            assert_eq!(error.to_string(), expected);
            assert_eq!(error.is::<std::io::Error>(), work.is_none());
        } else {
            let (done, ()) = outcome.unwrap();
            match work {
                Some(why) => assert_eq!(done.unwrap_err().downcast::<PickRejected>().unwrap().0, why),
                None => assert_eq!(done.unwrap().generated_tokens, [7]),
            }
        }
    }
}

/// What an owner comes to behind the step `what` of its close, which ended as `closed`: every error once,
/// the earlier ones first ([`direct_close::both`]). A step that failed keeps the card closed and is noted at
/// once, ahead of the next step. Behind one that did not, `outcome` stays as it is, with its type.
// TODO(rusty-bends-overhaul): no step of a close takes an earlier error back, and none fails without a note.
fn closed_behind(outcome: Result<()>, what: &str, closed: std::result::Result<(), impl std::fmt::Display>, teardown: &Teardown) -> Result<()> {
    let Err(e) = closed else { return outcome };
    direct_close::both(outcome, Err(format!("{what} close: {e}"))).map_err(|e| direct_close::keep_closed(teardown, e.to_string()).into())
}

/// Every way the work, the readers and the session of an owner can end together: each error is told once and
/// in order, to the caller as in the note, and only a failed close leaves a note.
#[cfg(test)]
#[test]
fn an_owner_tells_its_own_error_and_those_of_its_close() {
    use crate::engine::direct_experts::reports::tests::Fake;
    const WORK: &str = "Direct verifier readback mismatch";
    const NIC: &str = "mailbox did not settle";
    // (the session's own: its engines never answer)
    const SESSION: &str = "a report is missing";
    for case in 0u8..8 {
        let [work, nic, lost] = [1, 2, 4].map(|bit| case & bit != 0);
        let teardown = Teardown::default();
        let mut session = if lost { Fake::silent() } else { Fake::default() };
        let looked = reports::look_within(&mut session, Duration::ZERO);
        let outcome = if work { Err(Failed::step_refused(WORK).into()) } else { Ok(()) };
        let outcome = closed_behind(outcome, "Direct NIC", if nic { Err(NIC) } else { Ok(()) }, &teardown);
        assert_eq!(teardown.lock().unwrap().is_some(), nic, "noted before the session closes");
        let outcome = closed_behind(outcome, "Direct-SCAL", reports::end(session, looked), &teardown);
        let steps = [
            work.then(|| Failed::step_refused(WORK).to_string()),
            nic.then(|| format!("Direct NIC close: {NIC}")),
            lost.then(|| format!("Direct-SCAL close: {SESSION}")),
        ];
        let told = steps.into_iter().flatten().collect::<Vec<_>>().join("; then ");
        assert_eq!(outcome.as_ref().map_err(|e| e.to_string()).err().unwrap_or_default(), told);
        let note = teardown.lock().unwrap().clone();
        assert_eq!(note, (nic || lost).then(|| told.clone()));
        // (an error that is still typed can be told apart by its kind, a joined one cannot)
        if let Err(e) = outcome {
            assert_eq!(e.is::<Failed>(), !(nic || lost), "a clean close keeps the type");
            direct_close::owner_ended(Ok(Err(e.to_string())), "Direct-SCAL", &teardown);
            assert_eq!(teardown.lock().unwrap().as_deref(), Some(told.as_str()), "the owner's end adds nothing");
        }
    }
}

/// A cause that several steps give is told with its step, and no step ahead of an earlier one.
#[cfg(test)]
#[test]
fn an_owner_tells_a_repeated_cause_with_its_step_and_in_order() {
    const LOST: &str = "completion timeout";
    let close = |work: &str, nic: Option<&str>, session: Option<&str>| {
        // (a load notes a failed session before it closes)
        let teardown = Teardown::default();
        direct_close::keep_closed(&teardown, work);
        let ends = |e: Option<&str>| e.map_or(Ok(()), |e| Err(e.to_owned()));
        let outcome = closed_behind(Err(work.into()), "Direct NIC", ends(nic), &teardown);
        let outcome = closed_behind(outcome, "Direct-SCAL", ends(session), &teardown).unwrap_err().to_string();
        direct_close::owner_ended(Ok(Err(outcome.clone())), "Direct-SCAL", &teardown);
        assert_eq!(teardown.lock().unwrap().as_deref(), Some(outcome.as_str()));
        outcome
    };
    assert_eq!(close(LOST, Some(LOST), None), "Direct NIC close: completion timeout");
    assert_eq!(close(LOST, None, Some(LOST)), "Direct-SCAL close: completion timeout");
    assert_eq!(close(LOST, Some(LOST), Some(LOST)), "Direct NIC close: completion timeout; then Direct-SCAL close: completion timeout");
    let nested = "verify, Direct NIC close: completion timeout";
    assert_eq!(close(nested, Some(LOST), Some("free")), "verify, Direct NIC close: completion timeout; then Direct-SCAL close: free");
    // the session repeats the cause of the work, and the readouts failed for another one in between
    const NIC: &str = "mailbox did not settle";
    assert_eq!(close(LOST, Some(NIC), Some(LOST)), "completion timeout; then Direct NIC close: mailbox did not settle; then Direct-SCAL close: completion timeout");
    assert_eq!(close(LOST, Some(NIC), Some(NIC)), "completion timeout; then Direct NIC close: mailbox did not settle; then Direct-SCAL close: mailbox did not settle");
    assert_eq!(close(LOST, Some(NIC), None), "completion timeout; then Direct NIC close: mailbox did not settle");
    assert_eq!(
        close(LOST, Some(NIC), Some("queue not drained; then Direct NIC close: mailbox did not settle")),
        "completion timeout; then Direct NIC close: mailbox did not settle; then Direct-SCAL close: queue not drained"
    );
}

#[cfg(test)]
#[test]
fn direct_launches_wait_for_token_delivery_and_observe_cancellation() {
    let live = crate::live_report::LiveReporter::in_memory("gaudium", "test", "engine");
    let profile = live.profile_handle();
    let (commands, rx) = mpsc::sync_channel::<Request>(0);
    let (queued, full) = mpsc::channel();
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
        assert_eq!(next.images.len(), 1);
        next.token(30)?;
        let vision = VisionReport { images: 1, patches: 4, image_tokens: 1, ..Default::default() };
        next.reply.send(Ok(Event::Vision(vision))).unwrap();
        // The token callback is still waiting. Vision occupies the only slot.
        let report = GenReport { generated_tokens: vec![30], ..Default::default() };
        let end = Ok(Event::Complete(Box::new(report)));
        let Err(mpsc::TrySendError::Full(end)) = next.reply.try_send(end) else {
            panic!("expected the vision report to fill the reply queue")
        };
        queued.send(()).unwrap();
        next.reply.send(end).unwrap();
        Ok(())
    });
    let mut engine = Engine {
        remote: false,
        tapped: false,
        verify: None,
        draft: None,
        vision: Some(crate::vision::test_util::qwen38_vision_spec()),
        image_limits: (4, 1),
        pending: vec![],
        last_vision: None,
        max_ctx: KV_CHUNK,
        stats: cache::Stats::default(),
        spec: crate::engine::qwen4::tests::spec_35b(),
        steer: None,
        ledger: [0; 5],
        profile,
        requests: Some(commands),
        worker: Some(worker),
        teardown: Teardown::default(),
        calib: None,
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
    let mut image = PreparedImage::sized((32, 32), 32, 32, engine.vision_spec().unwrap());
    image.pixels = vec![0; image.n_patches() * image.row_len];
    engine.set_request_images(vec![image]).unwrap();
    let report = engine
        .generate_cancellable(&[1], &params, None, &mut |id| {
            seen.lock().unwrap().push(id);
            full.recv_timeout(Duration::from_secs(5)).unwrap();
        })
        .unwrap();
    assert_eq!(report.generated_tokens, [30]);
    assert_eq!(engine.last_vision_report().unwrap().images, 1);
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
        steer: None,
        ledger: [0; 5],
        profile: crate::live_report::LiveReporter::disabled().profile_handle(),
        requests: Some(commands),
        worker: Some(worker),
        teardown: teardown.clone(),
        calib: None,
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
struct HookSession<L, E> {
    look: Option<L>,
    end: E,
}

#[cfg(test)]
impl<L: FnOnce(), E: FnOnce() -> Result<()>> CloseSession for HookSession<L, E> {
    type Looked = ();
    fn last_look(&mut self) {
        if let Some(look) = self.look.take() {
            look();
        }
    }
    fn settle(&mut self, why: String, _: &Teardown) -> String {
        why
    }
    fn end(self, _: ()) -> Result<()> {
        (self.end)()
    }
}

#[cfg(test)]
fn test_engine(
    remote: bool,
    verify: Option<usize>,
    commands: SyncSender<Request>,
    worker: JoinHandle<Reply<()>>,
    profile: ProfileHandle,
    teardown: Teardown,
) -> Engine {
    Engine {
        remote,
        tapped: false,
        verify,
        draft: None,
        vision: None,
        image_limits: (0, 0),
        pending: vec![],
        last_vision: None,
        max_ctx: KV_CHUNK,
        stats: cache::Stats::default(),
        spec: crate::engine::qwen4::tests::spec_35b(),
        steer: None,
        ledger: [0; 5],
        profile,
        requests: Some(commands),
        worker: Some(worker),
        teardown,
        calib: None,
    }
}

#[cfg(test)]
fn test_verifier_engine(
    commands: SyncSender<Request>,
    worker: JoinHandle<Reply<()>>,
    profile: ProfileHandle,
    teardown: Teardown,
) -> Engine {
    test_engine(false, Some(0), commands, worker, profile, teardown)
}

/// Builds a host-only `Engine` wired to `OwnerEnd` so `direct_worker` protocol tests can
/// exercise blocked or panicking close behavior across the real worker socket loop.
#[cfg(test)]
pub(in crate::engine) fn test_owner_engine(
    teardown: Teardown,
    work: impl FnOnce() -> Result<GenReport> + Send + 'static,
    flush: impl FnOnce() -> Result<Option<VisionReport>> + Send + 'static,
    nic: impl FnOnce() -> Result<()> + Send + 'static,
    close_session: impl FnOnce() -> Result<()> + Send + 'static,
) -> Box<dyn GenEngine> {
    let (commands, rx) = mpsc::sync_channel::<Request>(0);
    let live = crate::live_report::LiveReporter::in_memory("gaudium", "test", "engine");
    let profile = live.profile_handle();
    let note = teardown.clone();
    let worker = thread::spawn(move || {
        let mut last = OwnerEnd::new(&note);
        let outcome = (|| -> Result<()> {
            let request = rx.recv().map_err(|_| "worker closed before request")?;
            live.begin_request(1, "K=0", "");
            let readouts = after_readouts(work(), flush());
            if let Some(left) = last.finish_request(
                request.reply,
                readouts,
                |status| live.end_request_with(status),
                || Ok(()),
            )? {
                return left.verified(|| Ok(()));
            }
            Ok(())
        })();
        last.close(
            true,
            outcome,
            HookSession { look: Some(|| {}), end: close_session },
            nic,
            |_, _, _| {},
        )
        .map_err(|e| e.to_string())
    });
    Box::new(test_engine(true, Some(0), commands, worker, profile, teardown))
}

/// Only a refused report gives the card back, and only behind a session that is whole.
#[cfg(test)]
#[test]
fn only_a_refused_step_on_a_whole_session_lets_the_model_load_again() {
    let refused = || Failed::step_refused("routing mismatch");
    for (work, flush, verify, nic, scal, back) in [
        ("routing", false, false, false, false, true),
        ("routing", false, true, false, false, false),
        ("routing", false, false, true, true, false),
        ("routing", true, false, true, true, false),
        ("device", false, false, false, false, false),
        ("host", false, true, false, true, false),
        ("host", true, false, true, true, false),
        ("success", true, false, false, false, false),
    ] {
        let (commands, rx) = mpsc::sync_channel::<Request>(0);
        let teardown = Teardown::default();
        let note = teardown.clone();
        let live = crate::live_report::LiveReporter::in_memory("gaudium", "test", "engine");
        let profile = live.profile_handle();
        let worker = thread::spawn(move || {
            let request = rx.recv().unwrap();
            live.begin_request(1, "K=0", "");
            let done = match work {
                "routing" => Err(refused().into()),
                "host" => Err(PickRejected("host".into()).into()),
                "device" => Err("device".into()),
                _ => Ok(GenReport::default()),
            };
            let finished = if flush { Err("flush".into()) } else { Ok(None) };
            let mut last = OwnerEnd::new(&note);
            let check = || if verify { Err("verification".into()) } else { Ok(()) };
            let outcome = last
                .finish_request(
                    request.reply,
                    after_readouts(done, finished),
                    |status| {
                        assert_eq!(status, "error");
                        live.end_request_with(status);
                    },
                    check,
                )
                .and_then(|left| left.unwrap().verified(check));
            let nonrecoverable_before_close = work != "routing" || flush;
            assert_eq!(note.lock().unwrap().is_some(), nonrecoverable_before_close);
            let expect_before_taps = nonrecoverable_before_close || verify;
            let expect_before_scal = expect_before_taps || nic;
            let nic_note = note.clone();
            let scal_note = note.clone();
            last.close(
                true,
                outcome,
                HookSession {
                    look: Some(|| {}),
                    end: move || {
                        assert_eq!(scal_note.lock().unwrap().is_some(), expect_before_scal);
                        if scal { Err("session".into()) } else { Ok(()) }
                    },
                },
                move || {
                    assert_eq!(nic_note.lock().unwrap().is_some(), expect_before_taps);
                    if nic { Err("mailbox") } else { Ok(()) }
                },
                |_, _, _| {},
            )
            .map_err(|e| e.to_string())
        });
        let mut engine = test_engine(false, None, commands, worker, profile, teardown.clone());
        let early = [
            match work {
                "routing" => Some(refused().to_string()),
                "success" => None,
                _ => Some(work.to_owned()),
            },
            flush.then(|| "flush".to_owned()),
            (work == "host" && verify).then(|| "verification".to_owned()),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join("; then ");
        let expected = [
            match work {
                "routing" => Some(refused().to_string()),
                "success" => None,
                _ => Some(work.to_owned()),
            },
            flush.then(|| "flush".to_owned()),
            verify.then(|| "verification".to_owned()),
            nic.then(|| "Direct NIC close: mailbox".to_owned()),
            scal.then(|| "Direct-SCAL close: session".to_owned()),
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>()
        .join("; then ");
        let told = engine
            .generate_cancellable(&[1], &GenParams::default(), None, &mut |_| {})
            .unwrap_err();
        assert_eq!(told, early);
        assert!(engine.is_poisoned());
        assert_eq!(engine.profile.request_summary().unwrap().phase, "idle");
        drop(engine);
        let final_note = teardown.lock().unwrap().clone();
        assert_eq!(final_note, (!back).then_some(expected.clone()));
        if let Some(full) = final_note {
            assert!(full.contains(&told), "CLI/server close preference needs full note '{full}' to contain early error '{told}'");
        }
    }
}

/// Fatal generation, readout, verification, and pre-request errors are delivered before teardown
/// can stall, and non-recoverable causes are noted in `teardown` before close steps run.
#[cfg(test)]
#[test]
fn fatal_errors_deliver_before_blocked_close_and_record_nonrecoverable_causes() {
    #[derive(Clone, Copy)]
    enum Kind {
        DeviceAndFlush,
        HostAndVerify,
        PreRequest,
        RefusedClean,
        RefusedVerifyFail,
        RefusedCloseFail,
    }
    #[derive(Clone, Copy)]
    enum BlockAt {
        Taps,
        Session,
    }
    let refused = || Failed::step_refused("routing mismatch");
    for (kind, block_at) in [
        (Kind::DeviceAndFlush, BlockAt::Taps),
        (Kind::DeviceAndFlush, BlockAt::Session),
        (Kind::HostAndVerify, BlockAt::Session),
        (Kind::PreRequest, BlockAt::Session),
        (Kind::RefusedClean, BlockAt::Taps),
        (Kind::RefusedVerifyFail, BlockAt::Taps),
        (Kind::RefusedCloseFail, BlockAt::Session),
    ] {
        let (commands, rx) = mpsc::sync_channel::<Request>(0);
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let teardown = Teardown::default();
        let note = teardown.clone();
        let live = crate::live_report::LiveReporter::in_memory("gaudium", "test", "engine");
        let profile = live.profile_handle();
        let worker = thread::spawn(move || {
            let mut last = OwnerEnd::new(&note);
            let outcome = (|| -> Result<()> {
                let request = rx.recv().unwrap();
                if matches!(kind, Kind::PreRequest) {
                    let _ = last.fail_request(request.reply, "before_step failed".into())?;
                    return Ok(());
                }
                live.begin_request(1, "K=0", "");
                let (done, finished, verify_err): (Result<GenReport>, Result<Option<VisionReport>>, bool) = match kind {
                    Kind::DeviceAndFlush => (Err("device".into()), Err("flush".into()), false),
                    Kind::HostAndVerify => (Err(PickRejected("host".into()).into()), Ok(None), true),
                    Kind::RefusedClean | Kind::RefusedCloseFail => (Err(refused().into()), Ok(None), false),
                    Kind::RefusedVerifyFail => (Err(refused().into()), Ok(None), true),
                    Kind::PreRequest => unreachable!(),
                };
                let check = || if verify_err { Err("verification".into()) } else { Ok(()) };
                if let Some(left) = last.finish_request(
                    request.reply,
                    after_readouts(done, finished),
                    |s| live.end_request_with(s),
                    check,
                )? {
                    left.verified(check)?;
                }
                Ok(())
            })();
            let (nic_gate, ses_gate) = match block_at {
                BlockAt::Taps => (Some((entered_tx, release_rx)), None),
                BlockAt::Session => (None, Some((entered_tx, release_rx))),
            };
            last.close(
                true,
                outcome,
                HookSession {
                    look: Some(|| {}),
                    end: move || {
                        if let Some((e, r)) = ses_gate {
                            e.send(()).unwrap();
                            r.recv().unwrap();
                        }
                        if matches!(kind, Kind::RefusedCloseFail) {
                            Err("session".into())
                        } else {
                            Ok(())
                        }
                    },
                },
                move || {
                    if let Some((e, r)) = nic_gate {
                        e.send(()).unwrap();
                        r.recv().unwrap();
                    }
                    Ok::<_, &'static str>(())
                },
                |_, _, _| {},
            )
            .map_err(|e| e.to_string())
        });
        let mut engine = test_engine(false, None, commands, worker, profile, teardown.clone());
        let told = engine
            .generate_cancellable(&[1], &GenParams::default(), None, &mut |_| {})
            .unwrap_err();
        // Close must be entered and still blocked AFTER generate_cancellable already returned.
        entered_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("owner must enter close after delivering early error");
        let (expected_early, expected_while_blocked, expected_after_drop) = match kind {
            Kind::DeviceAndFlush => (
                "device; then flush".to_owned(),
                Some("device; then flush".to_owned()),
                Some("device; then flush".to_owned()),
            ),
            Kind::HostAndVerify => (
                "host; then verification".to_owned(),
                Some("host; then verification".to_owned()),
                Some("host; then verification".to_owned()),
            ),
            Kind::PreRequest => (
                "before_step failed".to_owned(),
                Some("before_step failed".to_owned()),
                Some("before_step failed".to_owned()),
            ),
            Kind::RefusedClean => (refused().to_string(), None, None),
            Kind::RefusedVerifyFail => (
                refused().to_string(),
                Some(format!("{}; then verification", refused())),
                Some(format!("{}; then verification", refused())),
            ),
            Kind::RefusedCloseFail => (
                refused().to_string(),
                None,
                Some(format!("{}; then Direct-SCAL close: session", refused())),
            ),
        };
        assert_eq!(told, expected_early);
        assert!(engine.is_poisoned());
        assert_eq!(*teardown.lock().unwrap(), expected_while_blocked);
        release_tx.send(()).unwrap();
        drop(engine);
        assert_eq!(*teardown.lock().unwrap(), expected_after_drop);
    }
}

/// A panic in post-request verification, last_look, NIC retirement, or session close never hides
/// the original request error and always preserves the ordered diagnostic chain in `teardown`.
#[cfg(test)]
#[test]
fn close_panic_preserves_original_error_and_teardown_chain() {
    #[derive(Clone, Copy)]
    enum Origin {
        Refused,
        RefusedVerifyErr,
        RefusedNicErr,
        DeviceFlush,
        HostFlush,
        PreRequest,
        RequestedStop,
    }
    #[derive(Clone, Copy)]
    enum PanicAt {
        Verify,
        LastLook,
        Taps,
        Session,
    }
    let refused = || Failed::step_refused("routing mismatch");
    let stop = crate::engine::shared::lease::STOPPED_BETWEEN_PROGRAMS;
    for (origin, panic_at, expected_early, expected_note) in [
        (
            Origin::Refused,
            PanicAt::Verify,
            refused().to_string(),
            format!("{}; then Direct-SCAL owner panicked", refused()),
        ),
        (
            Origin::Refused,
            PanicAt::LastLook,
            refused().to_string(),
            format!("{}; then Direct-SCAL owner panicked", refused()),
        ),
        (
            Origin::Refused,
            PanicAt::Taps,
            refused().to_string(),
            format!("{}; then Direct-SCAL owner panicked", refused()),
        ),
        (
            Origin::Refused,
            PanicAt::Session,
            refused().to_string(),
            format!("{}; then Direct-SCAL owner panicked", refused()),
        ),
        (
            Origin::RefusedVerifyErr,
            PanicAt::Taps,
            refused().to_string(),
            format!("{}; then verification; then Direct-SCAL owner panicked", refused()),
        ),
        (
            Origin::RefusedNicErr,
            PanicAt::Session,
            refused().to_string(),
            format!("{}; then Direct NIC close: mailbox; then Direct-SCAL owner panicked", refused()),
        ),
        (
            Origin::DeviceFlush,
            PanicAt::LastLook,
            "device; then flush".to_owned(),
            "device; then flush; then Direct-SCAL owner panicked".to_owned(),
        ),
        (
            Origin::HostFlush,
            PanicAt::Taps,
            "host; then flush".to_owned(),
            "host; then flush; then Direct-SCAL owner panicked".to_owned(),
        ),
        (
            Origin::PreRequest,
            PanicAt::Session,
            "before_step failed".to_owned(),
            "before_step failed; then Direct-SCAL owner panicked".to_owned(),
        ),
        (
            Origin::RequestedStop,
            PanicAt::Taps,
            stop.to_owned(),
            format!("{stop}; then Direct-SCAL owner panicked"),
        ),
    ] {
        let (commands, rx) = mpsc::sync_channel::<Request>(0);
        let teardown = Teardown::default();
        let note = teardown.clone();
        let live = crate::live_report::LiveReporter::in_memory("gaudium", "test", "engine");
        let profile = live.profile_handle();
        let worker = thread::spawn(move || {
            let asked: fn() -> bool = if matches!(origin, Origin::RequestedStop) { || true } else { || false };
            let mut last = OwnerEnd::with_stop(&note, asked);
            let outcome = (|| -> Result<()> {
                let request = rx.recv().unwrap();
                if matches!(origin, Origin::PreRequest) {
                    let _ = last.fail_request(request.reply, "before_step failed".into())?;
                    return Ok(());
                }
                live.begin_request(1, "K=0", "");
                let (done, finished): (Result<GenReport>, Result<Option<VisionReport>>) = match origin {
                    Origin::Refused | Origin::RefusedVerifyErr | Origin::RefusedNicErr => {
                        (Err(refused().into()), Ok(None))
                    }
                    Origin::DeviceFlush => (Err("device".into()), Err("flush".into())),
                    Origin::HostFlush => (Err(PickRejected("host".into()).into()), Err("flush".into())),
                    Origin::RequestedStop => (Err(stop.into()), Ok(None)),
                    Origin::PreRequest => unreachable!(),
                };
                if let Some(left) = last.finish_request(
                    request.reply,
                    after_readouts(done, finished),
                    |s| live.end_request_with(s),
                    || Ok(()),
                )? {
                    left.verified(|| -> Result<()> {
                        match (origin, panic_at) {
                            (_, PanicAt::Verify) => panic!("verify panic"),
                            (Origin::RefusedVerifyErr, _) => Err("verification".into()),
                            _ => Ok(()),
                        }
                    })?;
                }
                Ok(())
            })();
            last.close(
                true,
                outcome,
                HookSession {
                    look: Some(move || {
                        if matches!(panic_at, PanicAt::LastLook) {
                            panic!("last_look panic");
                        }
                    }),
                    end: move || {
                        if matches!(panic_at, PanicAt::Session) {
                            panic!("session close panic");
                        }
                        Ok(())
                    },
                },
                move || {
                    if matches!(panic_at, PanicAt::Taps) {
                        panic!("taps close panic");
                    }
                    if matches!(origin, Origin::RefusedNicErr) {
                        Err("mailbox")
                    } else {
                        Ok(())
                    }
                },
                |_, _, _| {},
            )
            .map_err(|e| e.to_string())
        });
        let mut engine = test_engine(false, None, commands, worker, profile, teardown.clone());
        let told = engine
            .generate_cancellable(&[1], &GenParams::default(), None, &mut |_| {})
            .unwrap_err();
        assert_eq!(told, expected_early);
        assert!(engine.is_poisoned());
        drop(engine);
        let final_note = teardown.lock().unwrap().clone().expect("panic must quarantine card");
        assert_eq!(final_note, expected_note);
        assert!(final_note.contains(&told), "close preference must preserve early error '{told}' inside '{final_note}'");
    }
}

/// Requested stops still close cleanly when verification and both closes succeed, while
/// unrequested stops, failed closes, and repeated causes keep the card closed with full context.
#[cfg(test)]
#[test]
fn stop_and_repeated_cause_outcomes_preserve_recovery_and_close_preference() {
    let stop = crate::engine::shared::lease::STOPPED_BETWEEN_PROGRAMS;
    for (asked, flush, verify, scal, expected_early, expected_note) in [
        (true, false, false, false, stop.to_owned(), None),
        (true, true, false, false, format!("{stop}; then flush"), Some(format!("{stop}; then flush"))),
        (true, false, true, false, stop.to_owned(), Some(format!("{stop}; then verification"))),
        (true, false, false, true, stop.to_owned(), Some(format!("{stop}; then Direct-SCAL close: session"))),
        (false, false, false, false, stop.to_owned(), Some(stop.to_owned())),
    ] {
        let (commands, rx) = mpsc::sync_channel::<Request>(0);
        let teardown = Teardown::default();
        let note = teardown.clone();
        let live = crate::live_report::LiveReporter::in_memory("gaudium", "test", "engine");
        let profile = live.profile_handle();
        let worker = thread::spawn(move || {
            let ask: fn() -> bool = if asked { || true } else { || false };
            let mut last = OwnerEnd::with_stop(&note, ask);
            let request = rx.recv().unwrap();
            live.begin_request(1, "K=0", "");
            let finished = if flush { Err("flush".into()) } else { Ok(None) };
            let outcome = last
                .finish_request(
                    request.reply,
                    after_readouts(Err(stop.into()), finished),
                    |s| live.end_request_with(s),
                    || Ok(()),
                )
                .and_then(|left| left.unwrap().verified(|| if verify { Err("verification".into()) } else { Ok(()) }));
            last.close(
                true,
                outcome,
                HookSession {
                    look: Some(|| {}),
                    end: move || if scal { Err("session".into()) } else { Ok(()) },
                },
                || Ok::<_, &'static str>(()),
                |_, _, _| {},
            )
            .map_err(|e| e.to_string())
        });
        let mut engine = test_engine(false, None, commands, worker, profile, teardown.clone());
        let told = engine
            .generate_cancellable(&[1], &GenParams::default(), None, &mut |_| {})
            .unwrap_err();
        assert_eq!(told, expected_early);
        assert!(engine.is_poisoned());
        drop(engine);
        assert_eq!(*teardown.lock().unwrap(), expected_note);
    }

    // A requested stop during post-loop verification after clean shutdown stays clean unless close fails.
    for (scal_err, expected) in [(false, None), (true, Some(format!("{stop}; then Direct-SCAL close: session")))] {
        let teardown = Teardown::default();
        let last = OwnerEnd::with_stop(&teardown, || true);
        let ended = last.close(
            true,
            Err(stop.into()),
            HookSession {
                look: Some(|| {}),
                end: move || if scal_err { Err("session".into()) } else { Ok(()) },
            },
            || Ok::<_, &'static str>(()),
            |_, _, _| {},
        );
        assert_eq!(ended.is_ok(), !scal_err);
        assert_eq!(*teardown.lock().unwrap(), expected);
    }

    // The same stop with a Rapid run attached: the runner must see an unfinished session.
    let teardown = Teardown::default();
    let mut last = OwnerEnd::with_stop(&teardown, || true);
    last.tell_stops();
    let mut closes = None;
    let ended = last.close(
        true,
        Err(stop.into()),
        HookSession { look: Some(|| {}), end: || Ok(()) },
        || Ok::<_, &'static str>(()),
        |failed, retired, closed| closes = Some((failed, retired, closed)),
    );
    assert_eq!(ended.unwrap_err().to_string(), stop);
    assert_eq!(closes, Some((true, true, true)), "the runner may still report a clean drain");

    // Repeated cause wrapped by close upgrades the teardown note while still containing the early error.
    let (commands, rx) = mpsc::sync_channel::<Request>(0);
    let teardown = Teardown::default();
    let note = teardown.clone();
    let live = crate::live_report::LiveReporter::in_memory("gaudium", "test", "engine");
    let profile = live.profile_handle();
    let worker = thread::spawn(move || {
        let mut last = OwnerEnd::new(&note);
        let request = rx.recv().unwrap();
        live.begin_request(1, "K=0", "");
        let outcome = last
            .finish_request(
                request.reply,
                after_readouts(Err("completion timeout".into()), Ok(None)),
                |s| live.end_request_with(s),
                || Ok(()),
            )
            .map(|_| ());
        assert_eq!(note.lock().unwrap().as_deref(), Some("completion timeout"));
        last.close(
            true,
            outcome,
            HookSession {
                look: Some(|| {}),
                end: || Err("completion timeout".into()),
            },
            || Ok::<_, &'static str>(()),
            |_, _, _| {},
        )
        .map_err(|e| e.to_string())
    });
    let mut engine = test_engine(false, None, commands, worker, profile, teardown.clone());
    let told = engine
        .generate_cancellable(&[1], &GenParams::default(), None, &mut |_| {})
        .unwrap_err();
    assert_eq!(told, "completion timeout");
    drop(engine);
    let full = teardown.lock().unwrap().clone().unwrap();
    assert_eq!(full, "Direct-SCAL close: completion timeout");
    assert!(full.contains(&told));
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
        [70_068_855_936, 96_993_280, 289_898_496, 384, 54_311_424]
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
        Options::default().serving_bytes(&spec, 0, None, false).unwrap(),
        old.iter().sum::<u64>()
    );
    let token = Options::parse(Some("reports"), Some("token")).unwrap();
    assert_eq!(
        token.serving_bytes(&spec, 0, None, false).unwrap(),
        new.iter().sum::<u64>()
    );
    let sl = super::shortlist::reserved_bytes(1);
    let layout = cache::Layout::new(&plan, 4).unwrap();
    let cfg = allocation(&plan, layout, 0, sl).unwrap();
    let with = memory_plan(&plan, cfg, layout, 0, sl).unwrap().totals();
    assert_eq!(with[2], new[2] + layout.total);
    assert_eq!(
        token.serving_bytes(&spec, 4, None, false).unwrap(),
        with.iter().sum::<u64>()
    );
    assert!(token.serving_bytes(&spec, 17, None, false).is_err());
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

/// Gives the model described in `dir` the vision tower of its family.
#[cfg(test)]
pub(crate) fn add_tower(dir: &Path) {
    let tower = r#"{ "vision_config": {
        "deepstack_visual_indexes": [], "depth": 27, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 1152, "in_channels": 3,
        "intermediate_size": 4304, "num_heads": 16, "num_position_embeddings": 2304, "out_hidden_size": 2048, "patch_size": 16,
        "spatial_merge_size": 2, "temporal_patch_size": 2
    },"#;
    let config = std::fs::read_to_string(dir.join("config.json")).unwrap();
    std::fs::write(dir.join("config.json"), config.replacen('{', tower, 1)).unwrap();
}

/// A load of FP8 weights over a folder that holds the model's description and its activation
/// table, without a tensor.
#[cfg(test)]
pub(crate) fn fp8_request(dir: &Path) -> EngineConfig {
    use crate::engine::shared::spec::{SpecConfig, SpecMethod};
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), crate::engine::qwen4::tests::SPEC_35B_JSON).unwrap();
    let act = dir.join("act.txt");
    let mut txt = String::new();
    for l in 0..40 {
        for s in ["h", "core", "h2", "ms", "me"] {
            txt.push_str(&format!("L{l}_{s} 2 30.0 1.0\n"));
        }
    }
    std::fs::write(&act, txt).unwrap();
    let mut cfg = EngineConfig::new(dir.into(), dir.into());
    cfg.precision = WeightPrecision::Fp8All;
    cfg.fp8_act = Some(act);
    cfg.spec = Some(SpecConfig {
        method: SpecMethod::DFlash2 { draft_model: dir.into() },
        draft_k: vec![15],
    });
    cfg
}

/// The model as a load with `--precision fp8-all` (`dense`) or `hybrid-moe-fp8` resolves it, for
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
    // (every way in, one lane or many, hands over the model as its checkpoint describes it)
    let base = ModelSpec { moe_routed: false, ..crate::engine::qwen4::tests::spec_35b() };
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
    cfg.precision = WeightPrecision::Fp8All;
    for spec in [None, drafter] {
        cfg.spec = spec;
        let (src, dense, experts) = run(&cfg, &base).unwrap();
        assert!(dense && experts && src.act.len() == 200);
    }
    let refusal = direct_precision(&cfg, &mut base.clone(), Some("--profile-steps")).err().unwrap().to_string();
    assert!(refusal.starts_with("--profile-steps"), "{refusal}");
    assert!(note(&cfg).unwrap().starts_with("FP8 weights, all matrices"));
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
    let [bf16, fp8, hybrid] = [WeightPrecision::Bf16, WeightPrecision::Fp8All, WeightPrecision::HybridMoeFp8].map(&mut stored);
    assert_eq!(stored(WeightPrecision::Fp8), hybrid, "`fp8` is the experts");
    assert_eq!((bf16.as_str(), hybrid.as_str()), ("BF16", "BF16 with FP8 experts"));
    // A table that keeps the experts of a layer in BF16 names another load too.
    let table = dir.join("act.txt");
    let whole = std::fs::read_to_string(&table).unwrap();
    std::fs::write(&table, whole.replace("L7_me 2 30.0", "L7_me bf16 30.0")).unwrap();
    assert_eq!(stored(WeightPrecision::HybridMoeFp8), "BF16 with FP8 experts except L7_me");
    std::fs::write(&table, whole.replace("L7_h 2 30.0", "L7_h 3 20.0")).unwrap();
    let other = stored(WeightPrecision::Fp8All);
    assert!(fp8.starts_with("FP8, activation table ") && other.starts_with("FP8, ") && fp8 != other);
    cfg.precision = WeightPrecision::HybridMoeFp8;
    assert!(note(&cfg).unwrap().starts_with("FP8 experts, everything else in BF16"));
    // The experts scale their rows as they run, so the table of a calibration on this engine has no
    // sites of theirs. Both formats take it.
    std::fs::write(&table, whole.lines().filter(|l| !l.contains("_me ")).map(|l| format!("{l}\n")).collect::<String>()).unwrap();
    cfg.fp8_act = act.clone();
    for (precision, dense) in [(WeightPrecision::Fp8All, true), (WeightPrecision::HybridMoeFp8, false), (WeightPrecision::Fp8, false)] {
        cfg.precision = precision;
        let (src, runs_dense, experts) = run(&cfg, &base).unwrap();
        assert_eq!((src.act.len(), runs_dense, experts), (160, dense, true));
    }
    // The FP8 release of the model runs its experts in FP8 unless told otherwise, and never on the
    // one-row engine.
    let native = ModelSpec { fp8_quantized: true, ..base.clone() };
    for (precision, dense, experts) in [
        (WeightPrecision::Auto, false, true),
        (WeightPrecision::HybridMoeFp8, false, true),
        (WeightPrecision::Fp8, false, true),
        (WeightPrecision::Fp8All, true, true),
        (WeightPrecision::Bf16, false, false),
    ] {
        cfg.precision = precision;
        cfg.fp8_act = act.clone().filter(|_| dense || experts);
        let (src, runs_dense, runs_experts) = run(&cfg, &native).unwrap();
        assert_eq!((src.act.is_empty(), runs_dense, runs_experts), (!experts, dense, experts), "{precision:?}");
        let refusal = direct_precision(&cfg, &mut native.clone(), Some("--profile-steps")).err().unwrap().to_string();
        assert!(refusal.contains("BF16 weights of a BF16 checkpoint and BF16 values only"), "{refusal}");
        // (every form of the release differs from the BF16 checkpoint, and none quotes its numbers)
        let mut spec = native.clone();
        direct_precision(&cfg, &mut spec, None).unwrap();
        assert!(quality_note(&spec).unwrap().contains("the FP8 release"));
    }
    // A table may keep more: the output matrix of the attention, of every layer. Such a load is one of
    // its own, keeps the name of its format, and the plan counts the wider matrices.
    let load = |table: &str| {
        std::fs::write(dir.join("act.txt"), table).unwrap();
        let mut cfg = cfg.clone();
        (cfg.precision, cfg.fp8_act) = (WeightPrecision::Fp8All, act.clone());
        let mut spec = base.clone();
        let src = direct_precision(&cfg, &mut spec, None).unwrap();
        let key = stored_weights(&cfg, &spec);
        (src.act.len(), key, spec)
    };
    let by_hand: String = whole.lines().map(|l| if l.contains("_core ") { l.replace(" 2 30.0", " bf16 30.0") } else { l.into() } + "\n").collect();
    let (sites, full, dense) = load(&whole);
    let (_, marked, kept) = load(&by_hand);
    assert_eq!((sites, dense.bf16_sites.len(), kept.bf16_sites.len()), (200, 0, 40));
    assert!(kept.fp8_weights && kept.fp8_moe_experts && full == fp8 && marked != full);
    assert_eq!([&dense, &kept].map(WeightPrecision::resolved), [WeightPrecision::Fp8All; 2]);
    let release = quality_note(&ModelSpec { fp8_quantized: true, ..dense.clone() }).unwrap();
    assert!(release.contains("at 7 %"));
    for lanes in [1, 4] {
        let plan = |spec: &ModelSpec| super::planner::RowsPlan::build_ctx_capped(spec, lanes, 8192, 8).unwrap();
        // (what the captures of a running load call it)
        assert_eq!([&dense, &kept].map(|s| plan(s).weight_format()), ["FP8", "FP8-WO-BF16"]);
        let gib = (plan(&kept).layout.bytes() - plan(&dense).layout.bytes()) as f64 / (1u64 << 30) as f64;
        assert!((0.28..0.36).contains(&gib), "{gib}");
    }
    // An FP8 head fails.
    (cfg.precision, cfg.fp8_act) = (WeightPrecision::Fp8All, act.clone());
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
    use crate::engine::shared::spec::{SpecConfig, SpecMethod};
    let var = |k: &str| std::env::var(k).map(PathBuf::from).map_err(|e| format!("{k}: {e}"));
    let model = var("GAUDIUM_QWEN4_DIR")?;
    let mut cfg = EngineConfig::new(model.clone(), PathBuf::new());
    cfg.spec = Some(SpecConfig { method: SpecMethod::DFlash2 { draft_model: var("GAUDIUM_DFLASH2_DIR")? }, draft_k: vec![] });
    cfg.fp8_act = std::env::var("GAUDIUM_FP8_ACT").ok().map(PathBuf::from);
    cfg.fp8_cache = std::env::var("GAUDIUM_FP8_CACHE").ok().map(PathBuf::from);
    let store = SafetensorsStore::open(&model)?;
    for precision in [WeightPrecision::Fp8All, WeightPrecision::HybridMoeFp8] {
        cfg.precision = precision;
        let mut spec = crate::engine::model_spec(&model)?;
        spec.moe_routed = true;
        let fp8 = direct_precision(&cfg, &mut spec, None)?;
        let plan = super::planner::RowsPlan::build_ctx_capped(&spec, 1, 8192, 8)?;
        // Globals, one recurrent layer and one attention layer.
        let keep = |n: &str| crate::engine::qwen4::split_layer(n).is_none_or(|(l, _)| l == 0 || l == 3);
        let (mut codes, mut bf16) = (0u64, 0u64);
        let banks = super::weights::packed::catalog(&plan)?;
        let hbm = Arena::hbm(0x1001_6000_0000_0000, plan.layout.bytes().next_multiple_of(1 << 21) + (1 << 32))?.backing();
        let b = plan.bind(hbm.subspan(0, plan.layout.bytes())?, hbm.subspan(plan.layout.bytes().next_multiple_of(1 << 21), 1 << 32)?)?;
        let (total, _) = crate::engine::direct_load::packing::run(
            8,
            |link| super::weights::packed::each_weight(&plan, &store, &spec, &fp8, keep, |name| Ok(b.bank(name)?), link),
            |piece, data| {
                match banks.get(&*piece.name) {
                    Some(m) if m.code == 1 => {
                        codes += data.len() as u64;
                        if data.iter().all(|&b| b == 0) {
                            return Err(format!("{}: all-zero FP8 codes", piece.name).into());
                        }
                    }
                    _ => bf16 += data.len() as u64,
                }
                Ok(())
            },
        )?;
        eprintln!("PACK {precision:?}: {total} bytes, {codes} FP8 code bytes, {bf16} other");
        if codes == 0 {
            return Err("no FP8 codes packed".into());
        }
    }
    Ok(())
}

// A load without a drafter is a block verifier at every context, with images and kept prompts.
// Only a diagnostic option keeps it on the one-row engine, and a refusal names that option.
#[cfg(test)]
#[test]
fn a_load_without_a_drafter_verifies_blocks_unless_a_diagnostic_option_is_given() {
    use super::Options;
    let cfg = |ctx: u64, patches: u64| {
        let mut c = EngineConfig::new("model".into(), "kernels".into());
        (c.max_ctx, c.vision_max_patches, c.prefix_slots) = (ctx, patches, 3);
        c
    };
    let of = |c: &EngineConfig, o: Options, [readout, resume, taps]: [bool; 3]| {
        let d = o.diagnostic(c, readout, resume, taps);
        assert_eq!(
            d,
            o.diagnostic_flags(
                readout,
                c.q4_save_prefill.is_some(),
                resume,
                !c.step.profile.is_empty(),
                taps,
            )
        );
        speculative::validate(c, d).map(|v| v.map(|v| (v.info().is_some(), v.max_k())))
    };
    for (ctx, patches) in [(4096, 0), (4096, 8192), (262_144, 0), (1_048_576, 8192)] {
        assert_eq!(of(&cfg(ctx, patches), Options::TOKEN, [false; 3]).unwrap(), Some((false, 0)));
        // parking is a server-wide option and never picks the engine
        let mut parked = cfg(ctx, patches);
        parked.park = Some(crate::prefix_park::Config { bytes: 1 << 30, rows: 4096, copy: Default::default() });
        assert_eq!(of(&parked, Options::TOKEN, [false; 3]).unwrap(), Some((false, 0)));
    }
    let gib = 3u64 << 29;
    assert_eq!(engine_line(None, gib), "[gaudium] Qwen4 Direct engine: block verifier, 1.50 GiB of HBM planned");
    assert_eq!(
        engine_line(Some("--profile-steps"), gib),
        "[gaudium] Qwen4 Direct engine: one row a step (--profile-steps), 1.50 GiB of HBM planned"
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

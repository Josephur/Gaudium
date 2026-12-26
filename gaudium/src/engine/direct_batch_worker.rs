//! Shared subprocess proxy and worker loop for Direct-SCAL multi-lane batch servers.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use crate::{
    engine::{
        direct_close::{Failed, Left, Repeats, Teardown},
        direct_owner, mem_report::MemReport, EngineConfig, FeedHead, GenEngine, GenParams,
        GenReport, LaneDone, LaneFeed, LaneJob, LaneOut, LaneSteps, LaneView,
    },
    engine::insight::direct::link as taps,
    engine::qwen3::prefix_cache::PrefixStats,
    nic::insight::{InsightTap, Item},
    model_spec::ModelSpec,
    vision::{PreparedImage, VisionReport, VisionSpec},
};
use std::{
    fs::File,
    io,
    os::unix::{
        io::{FromRawFd, OwnedFd},
        net::UnixStream,
    },
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

pub(crate) type Reply<T> = Result<T, String>;
/// What a step of the lanes gives, or the failure that ends the worker.
pub(crate) type Stepped = Result<BatchLaneStepResult, Failed>;

// The batch worker link carries prompts, sampler settings, stop ids, draft
// widths and forced tokens, and the readouts of a `tapped` load's requests.
// A load that does not draft (`drafts`) and other host callbacks refuse the
// request before a header is sent or a lane is occupied.
// TODO(rusty-bends-overhaul): every admitted batch request decodes K=0 unless
// the load drafts, and has no steering, ghost draft or insight callback the
// worker would drop.
pub(crate) fn untransmitted(p: &GenParams, tapped: bool, drafts: bool, steered: bool) -> Option<&'static str> {
    if !drafts && (p.spec_k.is_some_and(|k| k != 0) || p.force_draft_k.is_some()) {
        Some("speculative decoding (only K=0)")
    } else if (p.steer.is_some() && !steered) || (p.ghost.is_some() && !drafts) || (p.insight.is_some() && !tapped && !steered) {
        Some("steering, ghost drafts or insight taps")
    } else {
        None
    }
}

/// The draft widths a request runs on a load that has `loaded`: all of them, the one it pins, or
/// none. A pinned width the load does not have is refused.
// TODO(rusty-bends-overhaul): every returned width is a loaded one.
pub(crate) fn request_widths(loaded: &[u64], p: &GenParams) -> Reply<Vec<u64>> {
    if loaded.is_empty() || p.non_speculative || (p.spec_k == Some(0) && p.force_draft_k.is_none()) {
        return Ok(Vec::new());
    }
    super::option_support::pinned_widths(loaded, p)
}

/// The draft widths of the drafter that `cfg.spec` names, for the worker's own plan: `drafting` also holds
/// those of the drafter beside it, which the worker finds itself.
// TODO(rusty-bends-overhaul): a worker plans the drafters, and so the buffers, that its parent planned.
fn own_widths<'a>(cfg: &'a EngineConfig, drafting: &'a SpecInfo) -> &'a [u64] {
    cfg.spec.as_ref().filter(|_| cfg.draft_beside.is_some()).map_or(&drafting.draft_k, |s| &s.draft_k)
}

/// The drafting of a load whose worker says which draft widths it `loaded` (`None`: all it was asked
/// for). Without any it does not draft.
// TODO(rusty-bends-overhaul): a load announces no draft width that no step of it verifies.
fn announced(drafter: Option<SpecInfo>, loaded: Option<Vec<u64>>) -> Option<SpecInfo> {
    match loaded {
        Some(draft_k) => drafter.filter(|_| !draft_k.is_empty()).map(|d| SpecInfo { draft_k, ..d }),
        None => drafter,
    }
}

/// Why a batched lane refuses a request before it takes a lane: an empty prompt, one that leaves no
/// row for a reply, or a setting the link cannot carry. `widths`: the draft widths the lanes are
/// loaded with. `tapped`: whether they run the step taps. (What its images and clips must be:
/// [`Proxy::admit_media`].)
// TODO(rusty-bends-overhaul): an admitted request has 1 <= prompt length < max_ctx.
pub(crate) fn lane_refusal(
    short: &str,
    prompt_len: usize,
    max_ctx: u64,
    params: &GenParams,
    widths: &[u64],
    tapped: bool,
    steered: bool,
) -> Option<String> {
    if let Some(what) = untransmitted(params, tapped, !widths.is_empty(), steered) {
        Some(format!("batched {short} Direct does not support {what}"))
    } else if let Some(why) = super::option_support::lane_pin(params) {
        Some(why.into())
    } else if let Err(e) = request_widths(widths, params) {
        Some(e)
    } else if let Err(e) = super::qwen4::direct::validate_sampler(params) {
        Some(e)
    } else if prompt_len == 0 || prompt_len as u64 >= max_ctx {
        Some(format!("a prompt of {prompt_len} tokens leaves batched {short} Direct no room to reply in a context of {max_ctx}"))
    } else {
        None
    }
}

const READY: u8 = 2;
const GENERATE: u8 = 3;
const TOKEN: u8 = 4;
const DONE: u8 = 5;
const ERROR: u8 = 6;
const CLOSE: u8 = 7;
const LANE_SESSION_START: u8 = 9;
const LANE_STEP: u8 = 10;
const LANE_STEP_RESULT: u8 = 11;
const LANE_SESSION_END: u8 = 12;
const H6_PATH: &str = "/proc/self/fd/1";

/// The device images a worker opens on, before a staged profile replaces them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Environment {
    /// The parent's.
    Inherited,
    /// The stock ones ([`direct_owner::stock_environment`]).
    Stock,
    /// Those that route experts ([`direct_owner::routed_environment`]).
    Routed,
}

/// Static identity and launch contract for one Direct-SCAL batch worker family.
#[derive(Clone, Copy)]
pub(crate) struct WorkerProfile {
    /// Distinct wire protocol version magic checked during the open/ready handshake.
    pub version: u64,
    /// Worker CLI flag passed to `/proc/self/exe` (e.g. `"--q3-direct-batch-worker"`).
    pub worker_arg: &'static str,
    /// Long human-readable label used in plan, spawn, readiness, and link diagnostics.
    pub long_name: &'static str,
    /// Short family label used in session and child-side diagnostics.
    pub short_name: &'static str,
    /// The device images the worker opens on.
    pub environment: Environment,
    pub predicted_position: bool,
    pub dense_conversion: bool,
}

/// One lane admission decoded from the wire and handed to a model's batch server.
pub struct BatchLaneAdmit {
    pub lane: usize,
    pub prompt: Vec<i32>,
    pub params: GenParams,
}

/// Tokens emitted and lanes completed by a single `step_lanes` call.
#[derive(Default)]
pub struct BatchLaneStepResult {
    pub tokens: Vec<(usize, i32)>,
    pub dones: Vec<(usize, GenReport)>,
    /// The drafts each lane verified, where several lanes draft.
    pub drafted: Vec<(usize, u64)>,
    /// The requests that ended because their lane cannot serve them, with the reason.
    pub refused: Vec<(usize, String)>,
    /// `Mode::Auto` prompt-boundary verdicts `(lane, armed)` resolved during this step so the
    /// parent can persist `steer::Request::set_verdict(armed)` across resumed runs.
    pub steer_verdicts: Vec<(usize, bool)>,
    /// The lane that read on in its prompt: the tokens of it in the context, and how many of them
    /// come from a held prefix.
    pub read: Option<(usize, [u64; 2])>,
}

/// Model-specific batch server operations executed inside the worker subprocess.
pub(crate) trait LaneServer {
    fn hbm_bytes(&self) -> [u64; 5];
    /// The draft widths this load verifies (`None`: all it was asked for).
    fn draft_widths(&self) -> Option<Vec<u64>> {
        None
    }
    /// Prompt reuse as of the last finished request (`None`: this load keeps no position).
    fn prefix_stats(&self) -> Option<PrefixStats> {
        None
    }
    /// The same with the reuse of lane `lane`'s own last request.
    fn prefix_stats_of(&self, _lane: usize) -> Option<PrefixStats> {
        self.prefix_stats()
    }
    /// The image input of this load (`None`: it takes none).
    fn image_input(&self) -> Option<(&VisionSpec, ImageLimits)> {
        None
    }
    /// The images of the request that `lane` admits next, in prompt order, inside the load's limits.
    fn set_images(&mut self, _lane: usize, _images: Vec<PreparedImage>) {}
    /// The audio input of this load (`None`: it takes none).
    fn audio_input(&self) -> Option<AudioInput> {
        None
    }
    /// The audio clips of the request that `lane` admits next, in prompt order, inside the load's
    /// limits.
    fn set_clips(&mut self, _lane: usize, _clips: Vec<Clip>) {}
    /// The soft tokens of the last request's clips (BF16 rows of the decoder's width); empty when it
    /// had no clips or did not need the rows of all of them.
    fn clip_rows(&self) -> Vec<u16> {
        Vec::new()
    }
    /// What the encoder did for the last finished request, if it had images.
    fn vision_report(&mut self) -> Option<VisionReport> {
        None
    }
    /// The same for lane `lane`'s own last request.
    fn vision_report_of(&mut self, _lane: usize) -> Option<VisionReport> {
        self.vision_report()
    }
    /// How much of the prompt a one-lane request has read, and how much of that it took over from an
    /// earlier one (`None`: no request, or a family that does not say).
    fn prompt_rows(&self) -> Option<[u64; 2]> {
        None
    }
    /// The drafts the last step of a one-lane request verified (empty: it drafted none).
    fn take_drafts(&mut self) -> Vec<i32> {
        Vec::new()
    }
    fn clear_all(&mut self);
    /// Digest of the steering patch the worker actually loaded (`None` when steering is off).
    fn steer_digest(&self) -> Option<[u64; 2]> {
        None
    }
    /// Reports any deferred device fault (such as a failed steering dose reset on cancel/clear)
    /// so the worker ends the session before another request can be admitted.
    fn check_healthy(&self) -> Reply<()> {
        Ok(())
    }
    /// Sets the steering dose to apply to the next request admitted on `lane`.
    fn set_steer_dose_next(&mut self, _lane: usize, _dose: f32) -> Reply<()> {
        Ok(())
    }
    /// Queues a Phase-1 `Mode::Auto` prompt-boundary probe for the next request admitted on `lane`.
    fn set_steer_auto_next(
        &mut self,
        _lane: usize,
        _reading: Option<usize>,
        _verdict_row: usize,
    ) -> Reply<()> {
        Err("Mode::Auto steering is not wired on this Direct worker".into())
    }
    /// Updates `lane`'s steering dose between drained steps of an active request.
    fn set_steer_dose_live(&mut self, _lane: usize, _dose: f32) -> Reply<()> {
        Ok(())
    }
    /// Work for the time between two requests; it ends soon after `stop` says that one waits.
    fn idle(&mut self, _stop: &mut dyn FnMut() -> bool) -> Reply<()> {
        Ok(())
    }
    fn step_lanes(
        &mut self,
        admits: Vec<BatchLaneAdmit>,
        cancels: &[usize],
        host: HostRows<'_>,
    ) -> Stepped;
}

/// A server that a worker opens, serves and closes. (One that borrows its session instead is handed
/// to the worker by the function that owns it, [`serve_worker_in`].)
pub(crate) trait BatchLaneServer: LaneServer + Sized {
    fn open_with_parent(
        cfg: &EngineConfig,
        h6: &Path,
        lanes: u32,
        parent: Option<u32>,
    ) -> Reply<Self>;
    /// Releases what the session still has and closes it.
    fn close(self, left: Left) -> Reply<()>;
}

/// What a worker opens: the settings its parent sent, the H6 file, the lanes and the parent's
/// process where it holds the card's queue.
pub(crate) struct Opening<'a> {
    pub cfg: &'a EngineConfig,
    pub h6: &'a Path,
    pub lanes: u32,
    pub parent: Option<u32>,
}

/// Answers the parent with an open server until it has no more to ask, and says what is left to close.
pub(crate) type Serve<'a> = &'a mut dyn FnMut(&mut dyn LaneServer) -> Reply<Left>;

pub(crate) fn open_serve_close<S: BatchLaneServer>(o: Opening<'_>, serve: Serve<'_>) -> Reply<()> {
    let mut srv = S::open_with_parent(o.cfg, o.h6, o.lanes, o.parent)?;
    let served = serve(&mut srv);
    let closed = srv.close(*served.as_ref().unwrap_or(&Left::Whole));
    served?;
    closed.map_err(|e| format!("Direct batch close: {e}"))
}

use super::direct_batch_pick::{Control, HostRows, LANE_DRAFTS, LIST, ROW};
use super::direct_audio::{AudioInput, Clip};
use super::direct_feed::{self, Feed, Launch};
use super::direct_image::ImageLimits;
use super::gemma4::audio::paired_runs;
use super::direct_wire::{bad, Link};
use super::lane_reuse::LaneHomes;
use super::listed_pick;
use super::rope::RopeScaling;
use super::qwen3::spec::readout::SpecInfo;
use crate::verified::VisDevice;
const HOST_GENERATE: u8 = 13;
const HOST_STEP: u8 = 14;
/// Behind each engine step of a one-request generation that did not end it. The parent answers
/// with [`GO`] or [`STOP`].
const STEPPED: u8 = 16;
/// One completed observatory record of the worker.
const OBSERVATION: u8 = 17;
/// A readout of a one-lane request: its step, the reply tokens it covers (first and count), then
/// the frame behind the tag of its kind. (Those of several lanes are a list of their step's result.)
const READOUT: u8 = 18;
/// Why the rest of a one-lane request gives no readout.
const UNREAD: u8 = 27;
const RADAR: u8 = 19;
const PROBES: u8 = 20;
/// Asks for the soft tokens of the last request's clips; the answer has the same tag.
const CLIP_ROWS: u8 = 21;
/// What the last step of a one-lane request did, behind its tokens.
const LAUNCH: u8 = 22;
/// A one-request generation ends here, refused: the reason follows. The worker serves the next one.
const REFUSED: u8 = 25;
/// Parent to child, ahead of a request: the lane that reads it ([`GenEngine::read_ahead`]).
const READ_AHEAD: u8 = 33;
/// Parent to child, ahead of a request: lane index and initial manual steering dose (f32).
const STEER_DOSE: u8 = 24;
/// Parent to child, between drained steps of a lane session: lane index and updated live steering
/// dose (f32) for an active request that follows `POST /gaudium/patch`.
const STEER_DOSE_LIVE: u8 = 26;
/// Parent to child, ahead of a request: lane index, reading index (`u64::MAX` for trigger), and
/// prompt verdict row for a Phase-1 `Mode::Auto` probe.
const STEER_AUTO: u8 = 28;
/// Child to parent: `Mode::Auto` verdict resolved on a lane (`lane: u64`, `armed: u8`).
const STEER_VERDICT: u8 = 29;
/// Child to parent, ahead of a lane step's result: the lane that read on in its prompt, the tokens of it
/// in the context, and how many of them come from a held prefix.
const LANE_READ: u8 = 30;
const GO: u8 = 0;
const STOP: u8 = 1;
/// Answer to [`STEPPED`]: continue and update lane 0's steering dose to the f32 that follows.
const GO_DOSE: u8 = 2;
/// Steps the worker may run ahead of the parent's answers. A request whose rows the parent picks
/// runs none: its answers and picks would share the link.
const AHEAD: u32 = 1;

struct Proxy {
    profile: WorkerProfile,
    link: Link,
    child: Child,
    spec: ModelSpec,
    max_ctx: u64,
    lanes: usize,
    ledger: [u64; 5],
    prefix: Option<PrefixStats>,
    /// Which lane keeps which conversation. The server ends a lane session whenever no request is
    /// left, and the lanes keep their rows, so this outlives the sessions.
    homes: LaneHomes,
    /// The lane that reads the next request ahead.
    ahead: Option<usize>,
    /// Whether the worker bound the shared taps.
    tapped: bool,
    /// Active steering control when `--steer` was loaded for this model.
    steer: Option<Arc<crate::steer::Steering>>,
    /// The drafter it loaded.
    drafter: Option<SpecInfo>,
    images: Images,
    /// The audio input, and the clips of the next request.
    audio: Option<AudioInput>,
    clips: Vec<Clip>,
    /// The live numbers of a one-lane load. (A lane session reports its lanes itself.)
    feed: Feed,
    teardown: Teardown,
    broken: bool,
    repeats: Repeats,
    /// The worker's own copy of its images. (The session needs the folder until it has closed, and
    /// `drop` waits for the worker before the fields go.)
    _copy: Option<super::qwen4::direct::nic_profile::Wide>,
}

/// The parent's side of image input.
struct Images {
    spec: Option<VisionSpec>,
    limits: ImageLimits,
    /// The images of the next request, and what the encoder did for the last one's.
    next: Vec<PreparedImage>,
    report: Option<VisionReport>,
}

/// What a family's worker does beyond text requests.
#[derive(Default)]
pub(crate) struct Features<'a> {
    /// The staged NIC profile the worker opens through.
    pub staged: Option<&'a Path>,
    /// The step taps it runs.
    pub taps: Option<taps::Ask>,
    /// The image input it takes.
    pub vision: Option<VisionSpec>,
    /// The audio input it takes.
    pub audio: Option<AudioInput>,
    /// What it runs with the drafter of `cfg.spec`: a request may pin one of its widths, or ask
    /// for none.
    pub drafter: Option<SpecInfo>,
    /// Whether several lanes run the step taps too.
    pub lanes_taps: bool,
    /// Whether several lanes draft too.
    pub lanes_draft: bool,
    /// Whether several lanes take images and audio too.
    pub lanes_media: bool,
}

/// Refuses what no K=0 text worker can be told: it opens a fresh configuration from paths, context,
/// lanes and kept prompt positions. The caller has settled the formats.
pub(crate) fn text_only(cfg: &EngineConfig, what: &str) -> Reply<()> {
    use crate::verified::IkMoeForm::{IkMoeAuto, IkMoeRouted};
    if cfg.spec.is_some() || cfg.embed_mode || cfg.vision_max_patches != 0
        || cfg.audio_max_tokens != 0 || cfg.weight_patch.is_some() || !cfg.live_patches.is_empty()
        || cfg.steer_file.is_some() || cfg.moe_cache_mb != 0 || cfg.moe_cache_host_mb != 0
        || cfg.ple_tier.is_some() || !matches!(cfg.moe_form, IkMoeAuto | IkMoeRouted)
    {
        return Err(format!("{what} requires text-only K=0 without patches, steering, expert caching, dense expert layout or PLE tiering"));
    }
    Ok(())
}

/// Starts a worker whose family binds no taps and takes no images.
pub(crate) fn start_with_grant<F>(
    profile: WorkerProfile,
    cfg: &EngineConfig,
    h6: &Path,
    staged: Option<&Path>,
    grant: direct_owner::Grant<'_>,
    plan_fn: F,
) -> Reply<Box<dyn GenEngine>>
where
    F: FnOnce(&EngineConfig, u64) -> Reply<(ModelSpec, MemReport, u64)>,
{
    crate::nic::options::untapped_reason(profile.long_name, "its step taps are not wired yet")?;
    start_featured(profile, cfg, h6, Features { staged, ..Default::default() }, grant, plan_fn)
}

/// Starts a worker with `features`.
pub(crate) fn start_featured<F>(
    profile: WorkerProfile,
    cfg: &EngineConfig,
    h6: &Path,
    features: Features<'_>,
    grant: direct_owner::Grant<'_>,
    plan_fn: F,
) -> Reply<Box<dyn GenEngine>>
where
    F: FnOnce(&EngineConfig, u64) -> Reply<(ModelSpec, MemReport, u64)>,
{
    let Features { staged, taps: ask, vision, audio, drafter, lanes_taps, lanes_draft, lanes_media } = features;
    if !profile.dense_conversion {
        super::fp8_graph::require_bf16(cfg, profile.long_name)?;
    }
    let lanes = cfg.lanes.max(1);
    if lanes > 1 && ask.is_some() && !lanes_taps {
        return Err(format!("{} runs its taps on one lane", profile.long_name));
    }
    if lanes > 1 && (vision.is_some() || audio.is_some()) && !lanes_media {
        return Err(format!("{} takes images and audio on one lane", profile.long_name));
    }
    if lanes > 1 && drafter.is_some() && !lanes_draft {
        return Err(format!("{} drafts on one lane", profile.long_name));
    }
    let checkpoint = drafter.as_ref().map(|d| {
        let spec = cfg.spec.as_ref();
        let inside = spec.is_some_and(|s| matches!(s.method, super::qwen3::spec::SpecMethod::Mtp { .. }));
        // (a drafter that lies in the model's own folder goes by that folder)
        let dir = spec.and_then(super::qwen3::spec::SpecConfig::draft_model).or(inside.then_some(&*cfg.model_dir));
        dir.map(|dir| (dir, own_widths(cfg, d).to_vec())).ok_or_else(|| format!("{} drafts with a drafter checkpoint", profile.long_name))
    });
    let checkpoint = checkpoint.transpose()?;
    if lanes > 64 {
        return Err("batch control mask supports at most 64 lanes".into());
    }
    let (spec, mem_report, planned_total) = plan_fn(cfg, lanes)?;
    if !mem_report.matches_plan(planned_total) {
        return Err(format!(
            "{} memory plan does not match layout total",
            profile.long_name
        ));
    }
    mem_report.log_plan();
    let h6_file = File::open(h6).map_err(|e| format!("open Direct H6: {e}"))?;
    let (parent, socket) = UnixStream::pair().map_err(|e| e.to_string())?;
    let link = Link::new(parent).map_err(|e| e.to_string())?;
    let mut cmd = Command::new("/proc/self/exe");
    let copy = match profile.environment {
        Environment::Inherited => None,
        Environment::Stock => direct_owner::stock_environment(&mut cmd).map(|()| None)?,
        Environment::Routed => direct_owner::routed_environment(&mut cmd, lanes as usize)?,
    };
    if let Some(root) = staged {
        direct_owner::profile_environment(&mut cmd, root);
    }
    let open = direct_owner::configure(&mut cmd, grant)?;
    let cfg_cow = super::qwen4_ple::tell_worker_ple(
        &mut cmd,
        cfg,
        spec.family == crate::model_spec::ModelFamily::Qwen4Moe,
    );
    let cfg: &EngineConfig = &cfg_cow;
    if cfg.load_stop.asked() {
        return Err(super::direct_load::STOPPED.into());
    }
    let steer = cfg.steer_file.as_ref().map(crate::steer::load).transpose()?;
    let child = cmd
        .arg(profile.worker_arg)
        .stdin(Stdio::from(OwnedFd::from(socket)))
        .stdout(Stdio::from(h6_file))
        .spawn()
        .map_err(|e| format!("spawn {} worker: {e}", profile.long_name))?;
    super::direct_left::started(child.id());
    drop(cmd);
    let teardown: Teardown = cfg.teardown_err.clone().unwrap_or_default();
    let mut proxy = Proxy {
        profile,
        link,
        child,
        spec,
        max_ctx: cfg.max_ctx,
        lanes: lanes as usize,
        ledger: [0; 5],
        prefix: None,
        homes: LaneHomes::new(lanes as usize),
        ahead: None,
        tapped: ask.is_some(),
        steer,
        drafter,
        images: Images { limits: ImageLimits::new(profile.short_name, cfg, vision.as_ref()), spec: vision, next: Vec::new(), report: None },
        audio,
        clips: Vec::new(),
        feed: Feed::new(profile.long_name),
        teardown,
        broken: false,
        repeats: Repeats::of_server(),
        _copy: copy,
    };
    let init = (|| -> io::Result<Reply<()>> {
        proxy.link.tag(open)?;
        proxy.link.send_u64(profile.version)?;
        proxy.link.send_path(&cfg.model_dir)?;
        proxy.link.send_path(&cfg.kernels_dir)?;
        proxy.link.send_u64(cfg.max_ctx)?;
        for word in cfg.rope_scaling.words() {
            proxy.link.send_u64(word)?;
        }
        proxy.link.send_u64(lanes)?;
        // The kept and the parked prompt positions the plan holds: a family that keeps none
        // plans none and ignores them.
        proxy.link.send_u64(cfg.prefix_slots)?;
        let (park, park_rows) = cfg.park_told.unwrap_or((0, 0));
        proxy.link.send_u64(park)?;
        proxy.link.send_u64(park_rows)?;
        let (dir, save, limit, bits) = crate::prompt_store::to_frame(cfg.prompt_store.as_ref());
        proxy.link.send_path(&dir)?;
        for word in [save, limit, bits.into()] {
            proxy.link.send_u64(word)?;
        }
        let images = proxy.images.spec.is_some();
        proxy.link.send_u64(if images { cfg.vision_max_patches } else { 0 })?;
        proxy.link.send_u64(cfg.vision_max_tokens)?;
        proxy.link.tag((cfg.vision_device == VisDevice::VisHost).into())?;
        proxy.link.send_u64(cfg.vision_host_budget_bytes)?;
        proxy.link.send_u64(if proxy.audio.is_some() { cfg.audio_max_tokens } else { 0 })?;
        ask.unwrap_or_default().write(&mut proxy.link.write)?;
        proxy.link.send_drafter(checkpoint.as_ref().map(|(dir, ks)| (cfg.spec.as_ref().map_or("", |s| s.method_name()), *dir, ks.as_slice())), cfg.step.draft_fp8, cfg.step.draft_fp8_act.as_deref())?;
        proxy.link.send_path(cfg.draft_beside.as_deref().unwrap_or(Path::new("")))?;
        if profile.dense_conversion {
            direct_owner::send_weight_files(&mut proxy.link, cfg, super::fp8_graph::WeightPrecision::resolved(&proxy.spec), super::kv_word(&proxy.spec))?;
        }
        super::qwen4_ple_tier::PleTier::write_worker_cfg(
            &mut proxy.link,
            cfg.ple_tier,
            cfg.ple_prefix_reserve,
            |l, b| l.tag(b),
            |l, n| l.send_u64(n),
        )?;
        super::direct_steer::write_worker_source(&mut proxy.link, cfg.steer_file.as_ref(), |l, s| l.send_text(s))?;
        proxy.link.flush()?;
        direct_owner::await_start(&mut proxy.child, proxy.link.read.get_ref(), &cfg.load_stop);
        match proxy.link.code()? {
            READY => {
                for n in &mut proxy.ledger {
                    *n = proxy.link.recv_u64()?;
                }
                if proxy.link.recv_u64()? != profile.version {
                    return Ok(Err(format!("incompatible {} worker", profile.long_name)));
                }
                proxy.prefix = proxy.link.recv_prefix()?;
                proxy.drafter = announced(proxy.drafter.take(), proxy.link.recv_widths()?);
                let worker_digest = super::direct_steer::read_worker_digest(
                    &mut proxy.link,
                    |l| l.code(),
                    |l| l.recv_u64(),
                )?;
                if let Err(e) = super::direct_steer::verify_worker_digest(
                    proxy.steer.as_deref(),
                    worker_digest,
                ) {
                    return Ok(Err(e));
                }
                Ok(Ok(()))
            }
            ERROR => Ok(Err(proxy.link.recv_text()?)),
            _ => Err(bad(format!(
                "{} worker missing readiness",
                profile.long_name
            ))),
        }
    })();
    match init {
        // Ready in the moment it was asked to stop: the proxy closes it as it drops.
        Ok(Ok(())) if cfg.load_stop.asked() => Err(super::direct_load::STOPPED.into()),
        Ok(Ok(())) if proxy.ledger == mem_report.totals() => {
            crate::media::native::loan::offer(proxy.child.id());
            Ok(Box::new(proxy))
        }
        Ok(Ok(())) => Err("Direct worker memory ledger differs from its plan".into()),
        Ok(Err(e)) => Err(e),
        Err(e) => Err(format!("start {} worker: {e}", profile.long_name)),
    }
}

impl Drop for Proxy {
    fn drop(&mut self) {
        crate::media::native::loan::withdraw(self.child.id());
        let _ = self.link.tag(CLOSE);
        let _ = self.link.flush();
        direct_owner::finish_child(&mut self.child, self.link.read.get_ref(), &self.teardown, &mut self.repeats);
    }
}

fn publish_views(
    active: &[Option<LaneJob>],
    prompt_lens: &[u64],
    generated: &[u64],
    reused: &[u64],
    feed: &mut dyn LaneFeed,
) {
    let views: Vec<LaneView> = active
        .iter()
        .enumerate()
        .map(|(i, slot)| match slot {
            Some(job) => LaneView {
                state: if generated[i] > 0 {
                    "decode"
                } else {
                    "prefill"
                },
                job: Some(job.id),
                prompt_tokens: prompt_lens[i],
                generated: generated[i],
                reused: reused[i],
                busy: true,
            },
            None => LaneView {
                state: "free",
                ..LaneView::default()
            },
        })
        .collect();
    feed.lanes(&views);
}

/// The last event of a lane's request.
fn end_job(job: &mut LaneJob, report: Reply<GenReport>, vision: Option<VisionReport>, prefix: Option<PrefixStats>) {
    (job.out)(LaneOut::Done(Box::new(LaneDone { report, vision, prefix, host_tier: None })));
}

fn fail_active(active: &mut [Option<LaneJob>], err: &str) {
    for (lane, slot) in active.iter_mut().enumerate() {
        let Some(mut job) = slot.take() else { continue };
        unread(&job.params);
        end_job(&mut job, Err(super::direct_close::told_to(lane, err)), None, None);
    }
}

impl Proxy {
    /// The worker serves nothing more behind `why`.
    fn ended(&mut self, why: &str) {
        self.broken = true;
        self.repeats.ended(why);
    }

    /// A request's clips, inside the load's limits.
    fn clips_of(&self, clips: Vec<crate::audio::ClipFeatures>) -> Reply<Vec<Clip>> {
        if clips.is_empty() {
            return Ok(Vec::new());
        }
        let input = self.audio.as_ref().ok_or_else(|| format!("{} was loaded without audio input", self.profile.long_name))?;
        let clips = clips.into_iter().map(|c| input.clip(c)).collect::<Reply<Vec<Clip>>>()?;
        input.validate(&clips)?;
        Ok(clips)
    }

    /// Refuses a prompt whose placeholder rows are not its media's: a user can type a placeholder.
    fn paired(&self, prompt: &[i32], images: &[PreparedImage], clips: &[Clip]) -> Reply<()> {
        let rows = |n: usize| n as u64;
        let (of_images, of_clips): (Vec<u64>, Vec<u64>) = (images.iter().map(|i| rows(i.n_tokens())).collect(), clips.iter().map(|c| rows(c.tokens)).collect());
        paired_runs(prompt, &self.images.spec.as_ref().map_or([-1; 2], |s| s.pads()), self.audio.map(|a| a.pad), &of_images, &of_clips).map(drop)
    }

    /// The images and clips of a lane's request, or why the load refuses them.
    // TODO(rusty-bends-overhaul): an admitted request's media are inside the load's limits, and each
    // has its own placeholder rows in the prompt.
    fn admit_media(&self, job: &mut LaneJob) -> Reply<(Vec<PreparedImage>, Vec<Clip>)> {
        let images = job.images.take().unwrap_or_default();
        self.images.limits.validate(self.images.spec.as_ref(), &images)?;
        let clips = self.clips_of(job.audio.take().unwrap_or_default())?;
        self.paired(&job.prompt, &images, &clips)?;
        Ok((images, clips))
    }
}

impl GenEngine for Proxy {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }
    fn max_ctx(&self) -> u64 {
        self.max_ctx
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        self.ledger
    }
    fn lanes(&self) -> usize {
        self.lanes
    }
    fn lanes_keep_media(&self) -> bool {
        true
    }
    fn prefix_stats(&self) -> Option<PrefixStats> {
        self.prefix
    }
    fn is_poisoned(&self) -> bool {
        self.broken
    }
    fn live_profile(&self) -> Option<crate::live_report::ProfileHandle> {
        // (several lanes: only the card's profile, their steps go to each lane's own feed)
        Some(self.feed.handle())
    }
    fn teardown_status(&self) -> Option<Teardown> {
        Some(self.teardown.clone())
    }
    fn spec_info(&self) -> Option<SpecInfo> {
        self.drafter.clone()
    }
    fn vision_spec(&self) -> Option<&VisionSpec> {
        self.images.spec.as_ref()
    }
    fn set_request_images(&mut self, images: Vec<PreparedImage>) -> Reply<()> {
        self.images.next.clear();
        self.images.limits.validate(self.images.spec.as_ref(), &images)?;
        self.images.next = images;
        Ok(())
    }
    fn last_vision_report(&self) -> Option<VisionReport> {
        self.images.report.clone()
    }
    fn audio_budget(&self) -> Option<super::gemma4::audio::AudioBudget> {
        self.audio.map(|a| a.budget)
    }
    fn set_request_audio(&mut self, clips: Vec<crate::audio::ClipFeatures>) -> Reply<()> {
        self.clips.clear();
        self.clips = self.clips_of(clips)?;
        Ok(())
    }
    fn read_audio_embeddings(&mut self) -> Reply<Vec<u8>> {
        if self.audio.is_none() || self.broken {
            return Err(format!("{} holds no audio input", self.profile.long_name));
        }
        let read = (|| -> io::Result<Vec<u8>> {
            self.link.tag(CLIP_ROWS)?;
            self.link.flush()?;
            if self.link.code()? != CLIP_ROWS {
                return Err(bad("unexpected answer for audio embeddings"));
            }
            let n = self.link.recv_u64()?;
            if n > self.max_ctx * self.spec.hidden {
                return Err(bad("more audio embeddings than the context has rows"));
            }
            Ok(self.link.recv_bf16(n as usize)?.into_iter().flat_map(u16::to_le_bytes).collect())
        })();
        self.broken |= read.is_err();
        match read {
            Ok(rows) if rows.is_empty() => Err("the last request had no audio, or read a clip from a kept prompt".into()),
            read => read.map_err(|e| format!("read the audio embeddings: {e}")),
        }
    }

    // TODO(rusty-bends-overhaul): only the lane that holds the chat reads ahead for it, so no other lane's
    // rows are written over.
    fn read_ahead(&mut self, last: &[i32], ids: &[i32], steer: Option<crate::steer::Request>, cancel: &AtomicBool) -> Reply<Option<GenReport>> {
        let home = if self.lanes == 1 { Some(0) } else { self.homes.holding(last, seen(&self.images.next, &self.clips)) };
        if home.is_none() {
            return Ok(None);
        }
        self.ahead = home;
        let read = super::read_rows_ahead(self, ids, steer, cancel);
        self.ahead = None;
        read.map(Some)
    }

    fn generate_cancellable(
        &mut self,
        prompt: &[i32],
        p: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Reply<GenReport> {
        // (a refused request takes its images and clips with it)
        let images = std::mem::take(&mut self.images.next);
        let clips = std::mem::take(&mut self.clips);
        self.images.report = None;
        if self.broken {
            return Err(format!("closed {} worker", self.profile.long_name));
        }
        if let Some(what) = untransmitted(p, self.tapped, self.drafter.is_some(), self.steer.is_some()) {
            return Err(format!("{} does not support {what}", self.profile.long_name));
        }
        let steer_ask = p.steer.as_ref().and_then(|r| r.ask);
        let steer_init = match &self.steer {
            Some(st) => {
                let ver = st.version();
                let res = super::direct_steer::resolve_start(st, p.steer.as_ref(), prompt)?;
                let (last_dose, probing) = match res.start {
                    super::direct_steer::SteerStart::Fixed(d) => (d, false),
                    super::direct_steer::SteerStart::Auto { .. } => (0.0, true),
                };
                Some((Arc::clone(st), ver, res.start, last_dose, res.prior_verdict, probing))
            }
            None => None,
        };
        // A width the load does not have is refused here: the worker takes only what it can run.
        request_widths(self.drafter.as_ref().map_or(&[], |d| &d.draft_k), p)?;
        self.paired(prompt, &images, &clips)?;
        let mut control = Control::new(p, prompt.len());
        let drafting = !request_widths(self.drafter.as_ref().map_or(&[], |d| &d.draft_k), p)?.is_empty();
        self.feed.begin(prompt.len(), self.profile.long_name, if drafting { "drafting" } else { "K=0" });
        self.link.stay_awake(control.is_some());
        let ahead = self.ahead;
        if ahead.is_none() {
            // (a request alone runs in the first lane)
            self.homes.give(0, prompt, seen(&images, &clips));
        }
        let mut refused = false;
        let run = (|| -> io::Result<Reply<GenReport>> {
            let mut steer_state = steer_init;
            let mut steer_live_overridden = false;
            if let Some((_, _, start, _, _, _)) = &steer_state {
                match *start {
                    super::direct_steer::SteerStart::Fixed(dose) => {
                        self.link.tag(STEER_DOSE)?;
                        self.link.send_u64(ahead.unwrap_or(0) as u64)?;
                        self.link.send_f32(dose)?;
                    }
                    super::direct_steer::SteerStart::Auto { reading, verdict_row } => {
                        self.link.tag(STEER_AUTO)?;
                        self.link.send_u64(ahead.unwrap_or(0) as u64)?;
                        super::direct_steer::write_steer_auto(&mut self.link, reading, verdict_row, |l, v| l.send_u64(v))?;
                    }
                }
            }
            if let Some(lane) = ahead {
                self.link.tag(READ_AHEAD)?;
                self.link.send_u64(lane as u64)?;
            }
            self.link.tag(if control.is_some() {
                HOST_GENERATE
            } else {
                GENERATE
            })?;
            if control.is_some() {
                self.link.tag(u8::from(listed_pick::serves(p, self.spec.vocab)))?;
            }
            let mut p_wire = p.clone();
            if !self.tapped {
                if let Some(tap) = &p.insight {
                    tap.no_readout(super::direct_steer::NO_READOUT_REASON);
                }
                p_wire.insight = None;
            }
            send_request(&mut self.link, prompt, &p_wire, &images, &clips)?;
            self.link.flush()?;
            let mut generated = Vec::new();
            let mut stopped = false;
            let mut readouts = Readouts::default();
            // Rows picked of a step whose tokens are still to come: a drafting step has several.
            // TODO(rusty-bends-overhaul): row i of a step is picked at output index generated + i.
            let mut picked = 0;
            loop {
                match self.link.code()? {
                    OBSERVATION => self.feed.observed(taps::read_observation(&mut self.link.read)?),
                    READOUT => {
                        let tap = p.insight.as_ref().ok_or_else(|| bad("unsolicited worker readout"))?;
                        tap.push(readouts.read(&mut self.link, tap.base(), generated.len())?);
                    }
                    UNREAD => {
                        let why = self.link.recv_text()?;
                        p.insight.as_ref().ok_or_else(|| bad("unsolicited worker readout"))?.no_readout(&why);
                    }
                    LAUNCH => {
                        let launch = self.link.recv_launch()?;
                        self.feed.launch(launch, generated.len())?;
                    }
                    LANE_DRAFTS => {
                        if self.link.recv_u64()? != 0 {
                            return Err(bad("invalid single lane"));
                        }
                        let drafts = self.link.recv_drafts()?;
                        Feed::drafts(p, self.spec.vocab as usize, &generated, &drafts)?;
                    }
                    STEER_VERDICT => {
                        let _lane = self.link.recv_u64()?;
                        let armed = self.link.code()? != 0;
                        if let Some(req) = &p.steer {
                            req.set_verdict(armed);
                        }
                        if let Some((st, _, _, last_dose, armed_slot, probing)) = steer_state.as_mut() {
                            *armed_slot = Some(armed);
                            *probing = false;
                            if !steer_live_overridden {
                                *last_dose = crate::steer::verdict_dose(&st.patch.rule, armed);
                            }
                        }
                    }
                    STEPPED => {
                        stopped |= cancel.is_some_and(|c| c.load(Ordering::Relaxed));
                        if stopped {
                            self.link.tag(STOP)?;
                        } else if let Some((st, last_ver, _, last_dose, armed_slot, probing)) = steer_state
                            .as_mut()
                            .filter(|_| super::direct_steer::follows_live_control(steer_ask.as_ref()))
                        {
                            let now = st.version();
                            if now != *last_ver {
                                *last_ver = now;
                                let ctl = st.control();
                                let leave_probe = *probing && !(ctl.enabled && ctl.mode == crate::steer::Mode::Auto);
                                if leave_probe {
                                    *probing = false;
                                }
                                let next_dose = super::direct_steer::resolve_live_dose(st, *armed_slot);
                                if leave_probe || next_dose.to_bits() != last_dose.to_bits() {
                                    *last_dose = next_dose;
                                    steer_live_overridden = true;
                                    self.link.tag(GO_DOSE)?;
                                    self.link.send_f32(next_dose)?;
                                } else {
                                    self.link.tag(GO)?;
                                }
                            } else {
                                self.link.tag(GO)?;
                            }
                        } else {
                            self.link.tag(GO)?;
                        }
                        self.link.flush()?;
                    }
                    tag @ (ROW | LIST) => {
                        if self.link.recv_u64()? != 0 {
                            return Err(bad("invalid single lane"));
                        }
                        picked += usize::from(control
                            .as_mut()
                            .ok_or_else(|| bad("unsolicited host pick"))?
                            .answer(
                                &mut self.link,
                                tag,
                                p,
                                self.spec.vocab,
                                (prompt.len() + generated.len() + picked) as u64,
                                self.profile.predicted_position,
                            )?);
                    }
                    TOKEN => {
                        let id = self.link.recv_i32()?;
                        generated.push(id);
                        picked = picked.saturating_sub(1);
                        if !stopped {
                            on_token(id);
                        }
                    }
                    DONE => {
                        let mut report = self.link.recv_base_report(Some(generated))?;
                        self.link.recv_acceptance(&mut report)?;
                        self.link.recv_reuse(&mut report)?;
                        self.prefix = self.link.recv_prefix()?;
                        report.host_tier = self.prefix.and_then(|p| p.tier());
                        self.images.report = self.link.recv_vision_report()?;
                        return Ok(Ok(report));
                    }
                    REFUSED => {
                        refused = true;
                        return Ok(Err(self.link.recv_text()?));
                    }
                    ERROR => return Ok(Err(self.link.recv_text()?)),
                    _ => {
                        return Err(bad(format!(
                            "unexpected {} worker frame",
                            self.profile.long_name
                        )))
                    }
                }
            }
        })();
        self.feed.end(run.as_ref().ok().and_then(|r| r.as_ref().ok()).map(|r| r.stopped_by_cancel));
        match run {
            Ok(Ok(mut r)) => {
                if let Some(c) = control {
                    if let Some(e) = c.error {
                        return Err(e);
                    }
                    r.forks = c.forks;
                }
                Ok(r)
            }
            Ok(Err(e)) => {
                if !refused {
                    self.ended(&e);
                }
                unread(p);
                Err(e)
            }
            Err(e) => {
                let e = format!("{} worker link: {e}", self.profile.long_name);
                self.ended(&e);
                unread(p);
                Err(e)
            }
        }
    }

    fn serve_lanes(&mut self, feed: &mut dyn LaneFeed) -> Reply<()> {
        if self.broken {
            return Err(format!("closed {} worker", self.profile.long_name));
        }
        let short = self.profile.short_name;
        let b = self.lanes;
        let mut active: Vec<Option<LaneJob>> = (0..b).map(|_| None).collect();
        let mut controls: Vec<Option<Control>> = (0..b).map(|_| None).collect();
        // The lanes whose rows this side picks from, and those of them whose rows' lists may do.
        let (mut mask, mut lists) = (0u64, 0u64);
        let mut prompt_lens = vec![0u64; b];
        let mut generated = vec![0u64; b];
        // (tokens of each lane's prompt from a held prefix, once a tile of it is read)
        let mut reused = vec![0u64; b];
        let mut lane_steps = vec![LaneSteps::default(); b];
        // the drafts each lane verified and kept
        let mut drafts = vec![[0u64; 2]; b];
        let mut readouts: Vec<Readouts> = (0..b).map(|_| Readouts::default()).collect();
        // Per-lane steering state: `(follows_live, last_version, last_dose, armed_verdict, probing)`.
        let mut lane_steer: Vec<Option<(bool, u64, f32, Option<bool>, bool)>> = vec![None; b];
        let mut exclusive_active = false;

        let res = (|| -> Reply<()> {
            self.link
                .tag(LANE_SESSION_START)
                .and_then(|_| self.link.flush())
                .map_err(|e| format!("{short} batch worker session start: {e}"))?;
            loop {
                let mut cancels = Vec::new();
                for (i, slot) in active.iter().enumerate() {
                    if let Some(job) = slot {
                        if job.cancel.load(Ordering::Relaxed) {
                            cancels.push(i);
                        }
                    }
                }
                let mut admits = Vec::new();
                let mut admit_steers: Vec<(usize, super::direct_steer::SteerStart)> = Vec::new();
                while !exclusive_active {
                    if active.iter().all(|s| s.is_some()) {
                        break;
                    }
                    let idle = active.iter().all(|s| s.is_none());
                    match feed.head(idle) {
                        FeedHead::End => {
                            if idle {
                                self.link
                                    .tag(LANE_SESSION_END)
                                    .and_then(|_| self.link.flush())
                                    .map_err(|e| e.to_string())?;
                                match self.link.code().map_err(|e| e.to_string())? {
                                    DONE => {
                                        publish_views(&active, &prompt_lens, &generated, &reused, feed);
                                        return Ok(());
                                    }
                                    ERROR => {
                                        return Err(self
                                            .link
                                            .recv_text()
                                            .unwrap_or_else(|_| "worker error".into()))
                                    }
                                    _ => {
                                        return Err(format!(
                                            "unexpected frame ending {short} lane session"
                                        ))
                                    }
                                }
                            }
                            break;
                        }
                        FeedHead::Empty => break,
                        FeedHead::Job { exclusive } => {
                            if exclusive && !idle {
                                break;
                            }
                            let Some(mut job) = feed.take() else { break };
                            let widths: &[u64] = self.drafter.as_ref().map_or(&[], |d| &d.draft_k);
                            // The server marks a request that wants to see its drafts before it knows whether
                            // this load drafts. Where it does not there is nothing to see, which is no error.
                            // TODO(rusty-bends-overhaul): no request is refused for that wish.
                            if widths.is_empty() {
                                job.params.ghost = None;
                            }
                            if let Some(e) = lane_refusal(short, job.prompt.len(), self.max_ctx, &job.params, widths, self.tapped, self.steer.is_some()) {
                                end_job(&mut job, Err(e), None, None);
                                continue;
                            }
                            let init_steer = match &self.steer {
                                Some(st) => {
                                    let ask = job.params.steer.as_ref().and_then(|r| r.ask);
                                    let ver = st.version();
                                    match super::direct_steer::resolve_start(st, job.params.steer.as_ref(), &job.prompt) {
                                        Ok(res) => {
                                            let last_dose = match res.start {
                                                super::direct_steer::SteerStart::Fixed(d) => d,
                                                super::direct_steer::SteerStart::Auto { .. } => 0.0,
                                            };
                                            Some((super::direct_steer::follows_live_control(ask.as_ref()), ver, res.start, last_dose, res.prior_verdict))
                                        }
                                        Err(e) => {
                                            end_job(&mut job, Err(e), None, None);
                                            continue;
                                        }
                                    }
                                }
                                None => None,
                            };
                            let (images, clips) = match self.admit_media(&mut job) {
                                Ok(media) => media,
                                Err(e) => {
                                    end_job(&mut job, Err(e), None, None);
                                    continue;
                                }
                            };
                            // A conversation goes on in the lane that keeps its rows.
                            let free = |l: usize| active[l].is_none();
                            let home = if self.prefix.is_some() { self.homes.choose(&job.prompt, free) } else { (0..b).find(|&l| free(l)) };
                            let free_idx = home.ok_or("no lane is free")?;
                            self.homes.give(free_idx, &job.prompt, seen(&images, &clips));
                            (job.out)(LaneOut::Started {
                                lane: free_idx,
                                steps: true,
                            });
                            prompt_lens[free_idx] = job.prompt.len() as u64;
                            (generated[free_idx], reused[free_idx]) = (0, 0);
                            lane_steps[free_idx] = LaneSteps::default();
                            drafts[free_idx] = [0; 2];
                            readouts[free_idx] = Readouts::default();
                            if let Some((follows, ver, start, last_dose, prior_verdict)) = init_steer {
                                let probing = matches!(start, super::direct_steer::SteerStart::Auto { .. });
                                lane_steer[free_idx] = Some((follows, ver, last_dose, prior_verdict, probing));
                                admit_steers.push((free_idx, start));
                            } else {
                                lane_steer[free_idx] = None;
                            }
                            controls[free_idx] = Control::new(&job.params, job.prompt.len());
                            if controls[free_idx].is_some() {
                                mask |= 1u64 << free_idx;
                                lists &= !(1u64 << free_idx);
                                lists |= u64::from(listed_pick::serves(&job.params, self.spec.vocab)) << free_idx;
                            }
                            active[free_idx] = Some(job);
                            admits.push((free_idx, images, clips));
                            if exclusive {
                                exclusive_active = true;
                                break;
                            }
                        }
                    }
                }
                if active.iter().all(|s| s.is_none()) {
                    if matches!(feed.head(true), FeedHead::End) {
                        let _ = self
                            .link
                            .tag(LANE_SESSION_END)
                            .and_then(|_| self.link.flush());
                        let _ = self.link.code();
                        publish_views(&active, &prompt_lens, &generated, &reused, feed);
                        return Ok(());
                    }
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                }
                if !admits.is_empty() {
                    publish_views(&active, &prompt_lens, &generated, &reused, feed);
                }
                let mut live_doses: Vec<(usize, f32)> = Vec::new();
                if let Some(st) = &self.steer {
                    let cur_ver = st.version();
                    for idx in 0..b {
                        if active[idx].is_none() || admits.iter().any(|(i, _, _)| *i == idx) || cancels.contains(&idx) {
                            continue;
                        }
                        if let Some((true, last_ver, last_dose, armed_slot, probing)) = lane_steer[idx].as_mut() {
                            if *last_ver != cur_ver {
                                *last_ver = cur_ver;
                                let ctl = st.control();
                                let leave_probe = *probing && !(ctl.enabled && ctl.mode == crate::steer::Mode::Auto);
                                if leave_probe {
                                    *probing = false;
                                }
                                let next_dose = super::direct_steer::resolve_live_dose(st, *armed_slot);
                                if leave_probe || next_dose.to_bits() != last_dose.to_bits() {
                                    *last_dose = next_dose;
                                    live_doses.push((idx, next_dose));
                                }
                            }
                        }
                    }
                }
                let send_res = (|| -> io::Result<()> {
                    for &(idx, start) in &admit_steers {
                        match start {
                            super::direct_steer::SteerStart::Fixed(dose) => {
                                self.link.tag(STEER_DOSE)?;
                                self.link.send_u64(idx as u64)?;
                                self.link.send_f32(dose)?;
                            }
                            super::direct_steer::SteerStart::Auto { reading, verdict_row } => {
                                self.link.tag(STEER_AUTO)?;
                                self.link.send_u64(idx as u64)?;
                                super::direct_steer::write_steer_auto(&mut self.link, reading, verdict_row, |l, v| l.send_u64(v))?;
                            }
                        }
                    }
                    for &(idx, dose) in &live_doses {
                        self.link.tag(STEER_DOSE_LIVE)?;
                        self.link.send_u64(idx as u64)?;
                        self.link.send_f32(dose)?;
                    }
                    if mask == 0 {
                        self.link.tag(LANE_STEP)?;
                    } else {
                        self.link.tag(HOST_STEP)?;
                        self.link.send_u64(mask)?;
                        self.link.send_u64(lists & mask)?;
                    }
                    self.link.send_u64(admits.len() as u64)?;
                    for (idx, images, clips) in &admits {
                        let job = active[*idx].as_ref().unwrap();
                        self.link.send_u64(*idx as u64)?;
                        let stripped = if !self.tapped {
                            if let Some(tap) = &job.params.insight {
                                tap.no_readout(super::direct_steer::NO_READOUT_REASON);
                                let mut p = job.params.clone();
                                p.insight = None;
                                Some(p)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        send_request(
                            &mut self.link,
                            &job.prompt,
                            stripped.as_ref().unwrap_or(&job.params),
                            images,
                            clips,
                        )?;
                    }
                    self.link.send_u64(cancels.len() as u64)?;
                    for &idx in &cancels {
                        self.link.send_u64(idx as u64)?;
                    }
                    self.link.flush()
                })();
                if let Err(e) = send_res {
                    return Err(format!("{short} batch worker send: {e}"));
                }
                // Rows picked of a lane whose tokens are still to come: a verify step has several.
                // TODO(rusty-bends-overhaul): row i of a step is picked at output index generated + i,
                // and a lane whose rows the parent picks emits no token it did not pick.
                let mut picked = vec![0u64; b];
                let most = self.drafter.as_ref().and_then(|d| d.draft_k.iter().max()).map_or(1, |k| k + 1);
                self.link.stay_awake(mask != 0);
                let code = loop {
                    let tag = self.link.code().map_err(|e| e.to_string())?;
                    if tag == OBSERVATION {
                        self.feed.observed(taps::read_observation(&mut self.link.read).map_err(|e| e.to_string())?);
                        continue;
                    }
                    if tag == STEER_VERDICT {
                        let lane = self.link.recv_u64().map_err(|e| e.to_string())? as usize;
                        let armed = self.link.code().map_err(|e| e.to_string())? != 0;
                        if let Some(job) = active.get(lane).and_then(Option::as_ref) {
                            if let Some(req) = &job.params.steer {
                                req.set_verdict(armed);
                            }
                        }
                        if let (Some(st), Some(Some((_, _, last_dose, armed_slot, probing)))) = (&self.steer, lane_steer.get_mut(lane)) {
                            *armed_slot = Some(armed);
                            *probing = false;
                            *last_dose = crate::steer::verdict_dose(&st.patch.rule, armed);
                        }
                        continue;
                    }
                    if tag == LANE_READ {
                        // TODO(rusty-bends-overhaul): cached <= rows <= the prompt of the request in that lane.
                        let mut word = || self.link.recv_u64().map_err(|e| e.to_string());
                        let (lane, rows, cached) = (word()? as usize, word()?, word()?);
                        let job = active.get_mut(lane).and_then(Option::as_mut).filter(|_| cached <= rows && rows <= prompt_lens[lane]);
                        (job.ok_or("prompt tokens of no request")?.out)(LaneOut::PromptRead { rows, cached });
                        if std::mem::replace(&mut reused[lane], cached) != cached {
                            publish_views(&active, &prompt_lens, &generated, &reused, feed);
                        }
                        continue;
                    }
                    if tag == LANE_DRAFTS {
                        let lane = self.link.recv_u64().map_err(|e| e.to_string())? as usize;
                        let drafts = self.link.recv_drafts().map_err(|e| e.to_string())?;
                        let job = active.get_mut(lane).and_then(Option::as_mut).ok_or("drafts of no request")?;
                        if let Some(d) = direct_feed::shown(&job.params, self.spec.vocab as usize, generated[lane], &drafts).map_err(|e| e.to_string())? {
                            (job.out)(LaneOut::Drafts(d));
                        }
                        continue;
                    }
                    if !matches!(tag, ROW | LIST) {
                        break tag;
                    }
                    let lane = self.link.recv_u64().map_err(|e| e.to_string())? as usize;
                    let job = active
                        .get(lane)
                        .and_then(Option::as_ref)
                        .ok_or("inactive readout lane")?;
                    if mask & (1u64 << lane) == 0 || picked[lane] >= most {
                        return Err("unexpected host row".into());
                    }
                    let decided = controls[lane]
                        .as_mut()
                        .ok_or("missing host picker")?
                        .answer(
                            &mut self.link,
                            tag,
                            &job.params,
                            self.spec.vocab,
                            prompt_lens[lane] + generated[lane] + picked[lane],
                            self.profile.predicted_position,
                        )
                        .map_err(|e| e.to_string())?;
                    picked[lane] += u64::from(decided);
                };
                match code {
                    LANE_STEP_RESULT => {
                        let n_toks = self.link.recv_u64().map_err(|e| e.to_string())? as usize;
                        let mut stepped = vec![0u64; b];
                        for _ in 0..n_toks {
                            let idx = self.link.recv_u64().map_err(|e| e.to_string())? as usize;
                            let tok = self.link.recv_i32().map_err(|e| e.to_string())?;
                            if let Some(job) = active.get_mut(idx).and_then(|s| s.as_mut()) {
                                if mask & (1u64 << idx) != 0 {
                                    picked[idx] = picked[idx].checked_sub(1).ok_or("missing batch readout")?;
                                }
                                generated[idx] += 1;
                                stepped[idx] += 1;
                                (job.out)(LaneOut::Token(tok));
                            }
                        }
                        let n_drafts = self.link.recv_u64().map_err(|e| e.to_string())? as usize;
                        for _ in 0..n_drafts {
                            let idx = self.link.recv_u64().map_err(|e| e.to_string())? as usize;
                            let n = self.link.recv_u64().map_err(|e| e.to_string())?;
                            let [tried, kept] = drafts.get_mut(idx).ok_or("drafts of no lane")?;
                            *tried += n;
                            *kept += n.min(stepped[idx].saturating_sub(1));
                        }
                        for (idx, slot) in active.iter_mut().enumerate().filter(|(idx, _)| stepped[*idx] > 0) {
                            if let Some(job) = slot {
                                lane_steps[idx].report(generated[idx], drafts[idx][0], drafts[idx][1], &mut job.out);
                            }
                        }
                        read_lanes(&mut self.link, &active, &generated, &mut readouts).map_err(|e| e.to_string())?;
                        let n_dones = self.link.recv_u64().map_err(|e| e.to_string())? as usize;
                        for _ in 0..n_dones {
                            let idx = self.link.recv_u64().map_err(|e| e.to_string())? as usize;
                            let mut report = self
                                .link
                                .recv_base_report(None)
                                .map_err(|e| e.to_string())?;
                            self.link.recv_acceptance(&mut report).map_err(|e| e.to_string())?;
                            self.link.recv_reuse(&mut report).map_err(|e| e.to_string())?;
                            self.prefix = self.link.recv_prefix().map_err(|e| e.to_string())?;
                            report.host_tier = self.prefix.and_then(|p| p.tier());
                            let vision = self.link.recv_vision_report().map_err(|e| e.to_string())?;
                            if let Some(mut job) = active.get_mut(idx).and_then(|s| s.take()) {
                                mask &= !(1u64 << idx);
                                let error = controls[idx].take().and_then(|c| c.error);
                                prompt_lens[idx] = 0;
                                generated[idx] = 0;
                                lane_steer[idx] = None;
                                end_job(&mut job, error.map_or(Ok(report), Err), vision, self.prefix);
                            }
                        }
                        let n_refused = self.link.recv_u64().map_err(|e| e.to_string())? as usize;
                        for _ in 0..n_refused {
                            let idx = self.link.recv_u64().map_err(|e| e.to_string())? as usize;
                            let why = self.link.recv_text().map_err(|e| e.to_string())?;
                            let mut job = active.get_mut(idx).and_then(|s| s.take()).ok_or("a refusal of no request")?;
                            mask &= !(1u64 << idx);
                            controls[idx] = None;
                            lane_steer[idx] = None;
                            (prompt_lens[idx], generated[idx]) = (0, 0);
                            unread(&job.params);
                            // (what the store last told is another request's)
                            end_job(&mut job, Err(why), None, None);
                        }
                        if exclusive_active && active.iter().all(|s| s.is_none()) {
                            exclusive_active = false;
                        }
                        if n_toks > 0 || n_dones + n_refused > 0 {
                            publish_views(&active, &prompt_lens, &generated, &reused, feed);
                        }
                    }
                    ERROR => {
                        return Err(self
                            .link
                            .recv_text()
                            .unwrap_or_else(|_| format!("{short} worker error")))
                    }
                    _ => return Err(format!("unexpected frame during {short} lane step")),
                }
            }
        })();
        if let Err(ref e) = res {
            self.ended(e);
            fail_active(&mut active, e);
            publish_views(&active, &prompt_lens, &generated, &reused, feed);
        }
        res
    }
}

/// Tells the request's tap that its worker stopped.
fn unread(p: &GenParams) {
    if let Some(tap) = &p.insight {
        tap.no_readout("the Direct worker did not finish the request");
    }
}

/// The parent's side of a request's readouts.
#[derive(Default)]
struct Readouts {
    /// The first step a radar and a probe frame may still belong to, and its first reply token.
    next: [(u64, u64); 2],
}

impl Readouts {
    // TODO(rusty-bends-overhaul): a readout covers reply tokens the parent has, and each step has at
    // most one of each kind, in order, behind the tokens of the one before.
    fn read(&mut self, link: &mut Link, base: u64, generated: usize) -> io::Result<Item> {
        let (step, offset, rows) = (link.recv_u64()?, link.recv_u64()?, link.recv_u64()?);
        let (kind, next) = match link.code()? {
            RADAR => (taps::Kind::Radar, &mut self.next[0]),
            PROBES => (taps::Kind::Probes, &mut self.next[1]),
            _ => return Err(bad("unknown worker readout")),
        };
        let end = offset.checked_add(rows).filter(|&end| rows > 0 && end <= generated as u64);
        let Some(end) = end.filter(|_| step >= next.0 && offset >= next.1) else {
            return Err(bad("worker readout outside the reply"));
        };
        *next = (step + 1, end);
        taps::read_frame(&mut link.read, kind, taps::Expect { base, step, offset, rows: rows as usize, grouped: true })
    }
}

/// The readouts of a lane step ([`send_lanes`]), each for the request in its lane.
// TODO(rusty-bends-overhaul): a readout reaches the request whose reply it covers, never the one
// that was in its lane before or comes after.
fn read_lanes(link: &mut Link, active: &[Option<LaneJob>], generated: &[u64], readouts: &mut [Readouts]) -> io::Result<()> {
    let tap_of = |lane: usize| {
        let job = active.get(lane).and_then(Option::as_ref);
        job.and_then(|job| job.params.insight.as_ref()).ok_or_else(|| bad("unsolicited worker readout"))
    };
    for _ in 0..link.recv_u64()? {
        let lane = link.recv_u64()? as usize;
        let tap = tap_of(lane)?;
        tap.push(readouts[lane].read(link, tap.base(), generated[lane] as usize)?);
    }
    for _ in 0..link.recv_u64()? {
        let lane = link.recv_u64()? as usize;
        let why = link.recv_text()?;
        tap_of(lane)?.no_readout(&why);
    }
    Ok(())
}

/// One readout of a request whose reply begins behind `base` tokens.
fn send_readout(link: &mut Link, base: u64, item: Item) -> io::Result<()> {
    let (step, from, rows) = taps::extent_of(&item).ok_or_else(|| bad("unexpected Direct steering"))?;
    let offset = from.checked_sub(base).ok_or_else(|| bad("a readout before its reply"))?;
    for n in [step, offset, rows] {
        link.send_u64(n)?;
    }
    taps::write_items(&mut link.write, [item], true, |kind| match kind {
        taps::Kind::Radar => RADAR,
        taps::Kind::Probes => PROBES,
    })
}

/// The worker's side: what the taps of a one-lane request have published by now.
fn send_readouts(link: &mut Link, tap: Option<&InsightTap>) -> io::Result<()> {
    taps::write_observations(&mut link.write, OBSERVATION)?;
    let Some(tap) = tap else { return Ok(()) };
    for item in tap.drain() {
        link.tag(READOUT)?;
        send_readout(link, tap.base(), item)?;
    }
    if let Some(why) = tap.take_no_readout() {
        link.tag(UNREAD)?;
        link.send_text(&why)?;
    }
    Ok(())
}

/// The same of the lanes, behind the tokens of their step: the readouts, then the reasons of those
/// that give no more, each behind its lane.
fn send_lanes(link: &mut Link, taps: &[Option<InsightTap>]) -> io::Result<()> {
    let of = || taps.iter().enumerate().filter_map(|(lane, tap)| Some((lane as u64, tap.as_ref()?)));
    let items: Vec<(u64, u64, Item)> = of().flat_map(|(lane, tap)| tap.drain().into_iter().map(move |i| (lane, tap.base(), i))).collect();
    let reasons: Vec<(u64, String)> = of().filter_map(|(lane, tap)| Some((lane, tap.take_no_readout()?))).collect();
    link.send_u64(items.len() as u64)?;
    for (lane, base, item) in items {
        link.send_u64(lane)?;
        send_readout(link, base, item)?;
    }
    link.send_u64(reasons.len() as u64)?;
    for (lane, why) in reasons {
        link.send_u64(lane)?;
        link.send_text(&why)?;
    }
    Ok(())
}

/// [`shown`](super::lane_reuse::shown) of a request's images and clips.
fn seen(images: &[PreparedImage], clips: &[Clip]) -> u64 {
    super::lane_reuse::shown(images.iter().map(|i| &i.pixels[..]).chain(clips.iter().map(|c| &c.values[..])))
}

/// A request as the worker reads it: the prompt, the sampler settings, whether it may start from
/// a kept position, whether it wants readouts (behind how many reply tokens) and its drafts, and its
/// images and clips.
fn send_request(link: &mut Link, prompt: &[i32], p: &GenParams, images: &[PreparedImage], clips: &[Clip]) -> io::Result<()> {
    link.send_u64(prompt.len() as u64)?;
    for &t in prompt {
        link.send_i32(t)?;
    }
    link.send_params(p)?;
    link.tag(u8::from(p.non_speculative))?;
    link.send_width(p.spec_k)?;
    link.send_width(p.force_draft_k)?;
    link.tag(p.reuse().word())?;
    link.tag(u8::from(p.insight.is_some()))?;
    link.send_u64(p.insight.as_ref().map_or(0, InsightTap::base))?;
    link.tag(u8::from(p.ghost.is_some()))?;
    link.send_images(images)?;
    link.send_clips(clips)
}

fn recv_request(link: &mut Link, lane: usize, srv: &mut dyn LaneServer) -> io::Result<BatchLaneAdmit> {
    let n = link.recv_u64()? as usize;
    let prompt = (0..n).map(|_| link.recv_i32()).collect::<io::Result<_>>()?;
    let mut params = link.recv_params()?;
    let flag = |link: &mut Link| match link.code()? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(bad("invalid worker flag")),
    };
    params.non_speculative = flag(link)?;
    params.spec_k = link.recv_width()?;
    params.force_draft_k = link.recv_width()?;
    params.set_reuse(link.code()?)?;
    let wants = flag(link)?;
    let base = link.recv_u64()?;
    if wants {
        let tap = InsightTap::new();
        tap.set_base(base);
        params.insight = Some(tap);
    }
    if flag(link)? {
        // The parent holds the request's own tap: here it says that the drafts are wanted.
        params.ghost = Some(crate::ghost::GhostTap::new(|_| ()));
    }
    match srv.image_input() {
        Some((spec, limits)) => {
            let images = link.recv_images(&limits, Some(spec))?;
            srv.set_images(lane, images);
        }
        None if link.recv_u64()? == 0 => {}
        None => return Err(bad("a text load received images")),
    }
    let clips = link.recv_clips(srv.audio_input().as_ref())?;
    srv.set_clips(lane, clips);
    Ok(BatchLaneAdmit { lane, prompt, params })
}

pub(crate) fn serve_worker<S: BatchLaneServer>(profile: WorkerProfile) -> Reply<()> {
    serve_worker_in(profile, open_serve_close::<S>)
}

/// [`serve_worker`] for a family whose server lives inside `run`: it opens the card, hands its server
/// to the closure it is given and closes the card.
pub(crate) fn serve_worker_in(profile: WorkerProfile, run: impl FnOnce(Opening<'_>, Serve<'_>) -> Reply<()>) -> Reply<()> {
    let fd = unsafe { OwnedFd::from_raw_fd(0) };
    let socket = UnixStream::from(fd);
    let mut link = Link::new(socket).map_err(|e| e.to_string())?;
    let parent =
        direct_owner::parent(link.code().map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let version = link.recv_u64().map_err(|e| e.to_string())?;
    serve_open_in(profile, &mut link, parent, version, run)
}

pub(super) fn serve_open<S: BatchLaneServer>(
    profile: WorkerProfile,
    link: &mut Link,
    parent: Option<u32>,
    version: u64,
) -> Reply<()> {
    serve_open_in(profile, link, parent, version, open_serve_close::<S>)
}

fn serve_open_in(
    profile: WorkerProfile,
    link: &mut Link,
    parent: Option<u32>,
    version: u64,
    run: impl FnOnce(Opening<'_>, Serve<'_>) -> Reply<()>,
) -> Reply<()> {
    let opened = (|| -> io::Result<Reply<(EngineConfig, PathBuf, u64)>> {
        if version != profile.version {
            return Err(bad(format!(
                "bad {} Direct batch worker open frame",
                profile.short_name
            )));
        }
        let model_dir = PathBuf::from(link.recv_text()?);
        let kernels_dir = PathBuf::from(link.recv_text()?);
        let max_ctx = link.recv_u64()?;
        let rope = RopeScaling::of_words([link.recv_u64()?, link.recv_u64()?]).ok_or_else(|| bad("invalid worker positions"))?;
        let lanes = link.recv_u64()?;
        if !(1..=64).contains(&lanes) {
            return Err(bad("invalid batch lane count"));
        }
        let prefix_slots = link.recv_u64()?;
        let park = (link.recv_u64()?, link.recv_u64()?);
        let store = (PathBuf::from(link.recv_text()?), link.recv_u64()?, link.recv_u64()?, link.recv_u64()? as u8);
        let (patches, tokens) = (link.recv_u64()?, link.recv_u64()?);
        let device = match link.code()? {
            0 => VisDevice::VisCard,
            1 => VisDevice::VisHost,
            _ => return Err(bad("invalid batch worker image device")),
        };
        let host_budget = link.recv_u64()?;
        let audio_tokens = link.recv_u64()?;
        let ask = taps::Ask::read(&mut link.read)?;
        let drafter = link.recv_drafter()?;
        let beside = Some(link.recv_text()?).filter(|dir| !dir.is_empty()).map(PathBuf::from);
        let mut cfg = EngineConfig::new(model_dir, kernels_dir);
        // This process runs the features its parent selected and no other.
        cfg.probes_file = ask.probes.clone();
        if ask != taps::Ask::default() {
            ask.configure();
        }
        if let Some((spec, fp8, scales)) = drafter {
            (cfg.spec, cfg.step.draft_fp8, cfg.step.draft_fp8_act) = (Some(spec), fp8, scales);
        }
        cfg.draft_beside = beside;
        cfg.max_ctx = max_ctx;
        cfg.rope_scaling = rope;
        cfg.lanes = lanes;
        cfg.prefix_slots = prefix_slots;
        (cfg.vision_max_patches, cfg.vision_max_tokens) = (patches, tokens);
        (cfg.vision_device, cfg.vision_host_budget_bytes) = (device, host_budget);
        cfg.audio_max_tokens = audio_tokens;
        // What the parent planned and admitted: nothing else is parked here.
        cfg.park_told = Some(park);
        cfg.prompt_store = crate::prompt_store::from_frame(store);
        if profile.dense_conversion {
            direct_owner::recv_weight_files(link, &mut cfg)?;
        }
        let (ple_tier, ple_prefix_reserve) = super::qwen4_ple_tier::PleTier::read_worker_cfg(
            link,
            |l| match l.code()? {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(bad("invalid batch worker ple_tier flag")),
            },
            |l| l.recv_u64(),
        )?;
        cfg.ple_tier = ple_tier;
        cfg.ple_prefix_reserve = ple_prefix_reserve;
        cfg.steer_file = super::direct_steer::read_worker_source(link, |l| l.recv_text())?;
        Ok(Ok((cfg, PathBuf::from(H6_PATH), lanes)))
    })();
    let (mut cfg, h6, lanes) = match opened {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => {
            let _ = link.tag(ERROR);
            let _ = link.send_text(&e);
            let _ = link.flush();
            return Err(e);
        }
        Err(e) => {
            return Err(format!(
                "{} Direct batch worker open: {e}",
                profile.short_name
            ))
        }
    };
    let teardown = Teardown::default();
    cfg.teardown_err = Some(teardown.clone());
    // TODO(rusty-bends-overhaul): a failure before the server is handed over is the load's, which
    // the parent is told of; one after it is not told twice.
    let mut loaded = false;
    let ended = run(Opening { cfg: &cfg, h6: &h6, lanes: lanes as u32, parent }, &mut |srv| {
        loaded = true;
        serve_on_link(profile, link, srv)
    });
    match ended {
        Err(e) if !loaded => {
            let _ = link.tag(ERROR);
            let _ = link.send_text(&e);
            let _ = link.flush();
            direct_owner::end_of_failed_load(e, &teardown)
        }
        ended => after_serving(ended, crate::signals::term_requested()),
    }
}

/// How a worker that has served ends. A stop that was asked for may meet the owner's last look at its
/// programs, behind the last request: that is an ordinary end of a card that closed well.
// TODO(rusty-bends-overhaul): behind its load a worker ends without an error only where its owner
// closed without one, or ended with nothing but the stop that was asked for.
fn after_serving(ended: Reply<()>, asked: bool) -> Reply<()> {
    ended.or_else(|e| Ok(Failed::from(e).closed_when(asked).map(|_| ())?))
}

fn serve_on_link(
    profile: WorkerProfile,
    link: &mut Link,
    srv: &mut dyn LaneServer,
) -> Reply<Left> {
    let ledger = srv.hbm_bytes();
    let ready = (|| -> io::Result<()> {
        link.tag(READY)?;
        for n in ledger {
            link.send_u64(n)?;
        }
        link.send_u64(profile.version)?;
        link.send_prefix(srv.prefix_stats())?;
        link.send_widths(srv.draft_widths().as_deref())?;
        super::direct_steer::write_worker_digest(
            link,
            srv.steer_digest(),
            |l, b| l.tag(b),
            |l, n| l.send_u64(n),
        )?;
        link.flush()
    })();
    if let Err(e) = ready {
        return Err(format!(
            "{} Direct batch worker ready: {e}",
            profile.short_name
        ));
    }
    let mut pending_steer: Option<(usize, super::direct_steer::SteerStart)> = None;
    let mut ahead = None;
    loop {
        link.stay_awake(false);
        if let Err(e) = srv.idle(&mut || link.waiting()) {
            return Ok(Failed::from(e).closed_as_usual()?);
        }
        // TODO(rusty-bends-overhaul): a worker that ends on its own has told the parent why, and ends
        // without an error only behind a failure its card is known to be well behind.
        let served = match link.code() {
            Err(_) | Ok(CLOSE) => return Ok(Left::Whole),
            Ok(LANE_SESSION_START) => {
                pending_steer = None;
                serve_session(profile, link, srv)
            }
            Ok(READ_AHEAD) => {
                let Ok(lane) = link.recv_u64() else { return Ok(Left::Whole) };
                ahead = Some(lane as usize);
                Ok(())
            }
            Ok(STEER_DOSE) => {
                // Hold until serve_one runs clear_all(), so a single-request GENERATE /
                // HOST_GENERATE on a multi-lane worker does not wipe the pending dose.
                let (Ok(lane), Ok(dose)) = (link.recv_u64(), link.recv_f32()) else { return Ok(Left::Whole) };
                pending_steer = Some((lane as usize, super::direct_steer::SteerStart::Fixed(dose)));
                Ok(())
            }
            Ok(STEER_AUTO) => {
                let Ok(lane) = link.recv_u64() else { return Ok(Left::Whole) };
                let Ok((reading, verdict_row)) =
                    super::direct_steer::read_steer_auto(link, |l| l.recv_u64())
                else {
                    return Ok(Left::Whole);
                };
                pending_steer = Some((lane as usize, super::direct_steer::SteerStart::Auto { reading, verdict_row }));
                Ok(())
            }
            Ok(code @ (GENERATE | HOST_GENERATE)) => serve_one(link, srv, code == HOST_GENERATE, pending_steer.take(), ahead.take()),
            Ok(CLIP_ROWS) => {
                let rows = srv.clip_rows();
                let sent = link.tag(CLIP_ROWS).and_then(|_| link.send_u64(rows.len() as u64)).and_then(|_| link.send_bf16(&rows)).and_then(|_| link.flush());
                if sent.is_err() {
                    return Ok(Left::Whole);
                }
                Ok(())
            }
            Ok(_) => return Err(format!("unexpected {} Direct batch worker frame", profile.short_name)),
        };
        if let Err(e) = served {
            let _ = link.tag(ERROR);
            let _ = link.send_text(&e.to_string());
            let _ = link.flush();
            return Ok(e.closed_as_usual()?);
        }
    }
}

fn serve_session(
    profile: WorkerProfile,
    link: &mut Link,
    srv: &mut dyn LaneServer,
) -> Result<(), Failed> {
    link.stay_awake(true);
    // the taps of the requests in the lanes
    let mut taps: Vec<Option<InsightTap>> = Vec::new();
    loop {
        match link.code().map_err(Failed::link)? {
            LANE_SESSION_END => {
                srv.clear_all();
                srv.check_healthy()?;
                link.tag(DONE)
                    .and_then(|_| link.flush())
                    .map_err(Failed::link)?;
                return Ok(());
            }
            STEER_DOSE => {
                let lane = link.recv_u64().map_err(Failed::link)? as usize;
                let dose = link.recv_f32().map_err(Failed::link)?;
                srv.set_steer_dose_next(lane, dose)?;
            }
            STEER_AUTO => {
                let lane = link.recv_u64().map_err(Failed::link)? as usize;
                let (reading, verdict_row) =
                    super::direct_steer::read_steer_auto(link, |l| l.recv_u64())
                        .map_err(Failed::link)?;
                srv.set_steer_auto_next(lane, reading, verdict_row)?;
            }
            STEER_DOSE_LIVE => {
                let lane = link.recv_u64().map_err(Failed::link)? as usize;
                let dose = link.recv_f32().map_err(Failed::link)?;
                srv.set_steer_dose_live(lane, dose)?;
            }
            code @ (LANE_STEP | HOST_STEP) => {
                let (mut mask, mut lists) = (0, 0);
                if code == HOST_STEP {
                    mask = link.recv_u64().map_err(Failed::link)?;
                    lists = link.recv_u64().map_err(Failed::link)?;
                }
                let n_admits = link.recv_u64().map_err(Failed::link)? as usize;
                let mut admits = Vec::with_capacity(n_admits);
                for _ in 0..n_admits {
                    let lane = link.recv_u64().map_err(Failed::link)? as usize;
                    let admit = recv_request(link, lane, srv).map_err(Failed::link)?;
                    taps.resize(taps.len().max(lane + 1), None);
                    taps[lane] = admit.params.insight.clone();
                    admits.push(admit);
                }
                let n_cancels = link.recv_u64().map_err(Failed::link)? as usize;
                let mut cancels = Vec::with_capacity(n_cancels);
                for _ in 0..n_cancels {
                    cancels.push(link.recv_u64().map_err(Failed::link)? as usize);
                }
                let step = srv.step_lanes(
                    admits,
                    &cancels,
                    HostRows {
                        mask,
                        lists,
                        link: Some(link),
                    },
                )?;
                let send = (|| -> io::Result<()> {
                    taps::write_observations(&mut link.write, OBSERVATION)?;
                    for &(lane, armed) in &step.steer_verdicts {
                        link.tag(STEER_VERDICT)?;
                        link.send_u64(lane as u64)?;
                        link.tag(u8::from(armed))?;
                    }
                    if let Some((lane, words)) = step.read {
                        link.tag(LANE_READ)?;
                        [lane as u64, words[0], words[1]].into_iter().try_for_each(|w| link.send_u64(w))?;
                    }
                    link.tag(LANE_STEP_RESULT)?;
                    link.send_u64(step.tokens.len() as u64)?;
                    for &(lane, tok) in &step.tokens {
                        link.send_u64(lane as u64)?;
                        link.send_i32(tok)?;
                    }
                    link.send_u64(step.drafted.len() as u64)?;
                    for &(lane, n) in &step.drafted {
                        link.send_u64(lane as u64)?;
                        link.send_u64(n)?;
                    }
                    send_lanes(link, &taps)?;
                    link.send_u64(step.dones.len() as u64)?;
                    for (lane, report) in &step.dones {
                        link.send_u64(*lane as u64)?;
                        link.send_base_report(report, true)?;
                        link.send_acceptance(report)?;
                        link.send_reuse(report)?;
                        link.send_prefix(srv.prefix_stats_of(*lane))?;
                        link.send_vision_report(srv.vision_report_of(*lane).as_ref())?;
                    }
                    link.send_u64(step.refused.len() as u64)?;
                    for (lane, why) in &step.refused {
                        link.send_u64(*lane as u64)?;
                        link.send_text(why)?;
                    }
                    link.flush()
                })();
                send.map_err(Failed::link)?;
                let ended = step.dones.iter().map(|d| d.0).chain(step.refused.iter().map(|r| r.0));
                ended.for_each(|lane| taps[lane] = None);
            }
            CLOSE => {
                srv.clear_all();
                return Ok(());
            }
            _ => {
                return Err(format!("unexpected frame in {} batch session", profile.short_name).into());
            }
        }
    }
}

/// Reads the parent's answers to all but `keep` of the `owed` steps. Returns whether one of them
/// stops the request.
// TODO(rusty-bends-overhaul): every STEPPED frame is answered once and every answer is read
// before the next request, so no answer is ever taken for a pick or a command.
fn answers(link: &mut Link, owed: &mut u32, keep: u32, live_dose: &mut Option<f32>) -> Result<bool, Failed> {
    let mut stop = false;
    while *owed > keep {
        match link.code().map_err(Failed::link)? {
            GO => {}
            STOP => stop = true,
            GO_DOSE => {
                *live_dose = Some(link.recv_f32().map_err(Failed::link)?);
            }
            _ => return Err("unexpected answer to a Direct step".into()),
        }
        *owed -= 1;
    }
    Ok(stop)
}

// TODO(rusty-bends-overhaul): a STEER_DOSE or STEER_AUTO sent immediately before GENERATE /
// HOST_GENERATE is applied after clear_all() so the single-request path on a multi-lane worker
// never loses it.
fn serve_one(
    link: &mut Link,
    srv: &mut dyn LaneServer,
    host: bool,
    pending_steer: Option<(usize, super::direct_steer::SteerStart)>,
    ahead_in: Option<usize>,
) -> Result<(), Failed> {
    link.stay_awake(true);
    let lists = if host { u64::from(link.code().map_err(Failed::link)? != 0) } else { 0 };
    let own = ahead_in.unwrap_or(0);
    let first = recv_request(link, own, srv).map_err(Failed::link)?;
    let (tap, shows) = (first.params.insight.clone(), first.params.ghost.is_some());
    let (started, mut begun, mut read) = (Instant::now(), false, None);
    srv.clear_all();
    srv.check_healthy()?;
    if let Some((lane, start)) = pending_steer {
        match start {
            super::direct_steer::SteerStart::Fixed(dose) => srv.set_steer_dose_next(lane, dose)?,
            super::direct_steer::SteerStart::Auto { reading, verdict_row } => {
                srv.set_steer_auto_next(lane, reading, verdict_row)?;
            }
        }
    }
    let mut admits = vec![first];
    let (mut owed, ahead, mut stop) = (0u32, if host || ahead_in.is_some() { 0 } else { AHEAD }, false);
    let mut live_dose = None;
    loop {
        stop |= answers(link, &mut owed, ahead, &mut live_dose)?;
        if let Some(d) = live_dose.take() {
            srv.set_steer_dose_live(0, d)?;
        }
        let step = srv.step_lanes(
            std::mem::take(&mut admits),
            if stop { std::slice::from_ref(&own) } else { &[] },
            HostRows {
                mask: u64::from(host),
                lists,
                link: Some(link),
            },
        )?;
        // (a server of several lanes has shown them itself)
        let drafts = srv.take_drafts();
        if shows && !drafts.is_empty() {
            HostRows { link: Some(link), ..HostRows::default() }.show_drafts(0, &drafts).map_err(Failed::link)?;
        }
        for &(lane, armed) in &step.steer_verdicts {
            link.tag(STEER_VERDICT)
                .and_then(|_| link.send_u64(lane as u64))
                .and_then(|_| link.tag(u8::from(armed)))
                .map_err(Failed::link)?;
        }
        for &(_, tok) in &step.tokens {
            link.tag(TOKEN)
                .and_then(|_| link.send_i32(tok))
                .map_err(Failed::link)?;
        }
        // TODO(rusty-bends-overhaul): every token is behind exactly one launch that counts it.
        let launch = match (step.tokens.len(), begun) {
            (0, _) => srv.prompt_rows().filter(|_| !begun).filter(|&r| read.replace(r) != Some(r)).map(|[rows, cached]| Launch::Prompt { rows, cached }),
            (_, false) => Some(Launch::First { ttft_ms: started.elapsed().as_secs_f64() * 1e3 }),
            (_, true) => Some(Launch::step(&drafts, &step.tokens)),
        };
        begun |= !step.tokens.is_empty();
        if let Some(launch) = launch {
            link.tag(LAUNCH).and_then(|_| link.send_launch(launch)).map_err(Failed::link)?;
        }
        send_readouts(link, tap.as_ref()).map_err(|e| Failed::link(e).at("Direct worker readouts"))?;
        if let Some((_, why)) = step.refused.into_iter().next() {
            link.tag(REFUSED).and_then(|_| link.send_text(&why)).and_then(|_| link.flush()).map_err(Failed::link)?;
            return answers(link, &mut owed, 0, &mut live_dose).map(drop);
        }
        if let Some((_, report)) = step.dones.into_iter().next() {
            link.tag(DONE)
                .and_then(|_| link.send_base_report(&report, false))
                .and_then(|_| link.send_acceptance(&report))
                .and_then(|_| link.send_reuse(&report))
                .and_then(|_| link.send_prefix(srv.prefix_stats()))
                .and_then(|_| link.send_vision_report(srv.vision_report().as_ref()))
                .and_then(|_| link.flush())
                .map_err(Failed::link)?;
            return answers(link, &mut owed, 0, &mut live_dose).map(drop);
        }
        link.tag(STEPPED).and_then(|_| link.flush()).map_err(Failed::link)?;
        owed += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stop_during_the_last_look_at_the_programs_ends_a_worker_without_an_error() {
        let stop = crate::engine::qwen4::direct::device::STOPPED_BETWEEN_PROGRAMS;
        assert_eq!(after_serving(Ok(()), false), Ok(()));
        assert_eq!(after_serving(Err(stop.into()), true), Ok(()));
        // nobody asked, the close failed too, or something else went wrong
        let close = format!("Direct teardown failed, owner Err(..), request Err({stop:?})");
        for (why, asked) in [(stop, false), (close.as_str(), true), ("completion timeout", true)] {
            assert_eq!(after_serving(Err(why.into()), asked), Err(why.into()));
        }
    }

    #[test]
    fn a_load_announces_the_draft_widths_its_worker_loaded() {
        let asked = SpecInfo { method: "dflash2", draft_k: vec![1, 3, 7], samples: true, tree: None, drafter_matrix: None };
        // the worker gets the widths of the first drafter alone where a second one stands beside it
        let mut cfg = EngineConfig::new("m".into(), "k".into());
        let method = crate::engine::qwen3::spec::SpecMethod::Assistant { draft_model: "a".into() };
        cfg.spec = Some(crate::engine::qwen3::spec::SpecConfig { method, draft_k: vec![4] });
        assert_eq!(own_widths(&cfg, &asked), [1, 3, 7]);
        cfg.draft_beside = Some("b".into());
        assert_eq!(own_widths(&cfg, &asked), [4]);
        for (loaded, says) in [(None, Some(vec![1, 3, 7])), (Some(vec![1, 7]), Some(vec![1, 7])), (Some(vec![]), None)] {
            let (a, b) = UnixStream::pair().unwrap();
            let (mut worker, mut parent) = (Link::new(a).unwrap(), Link::new(b).unwrap());
            worker.send_widths(loaded.as_deref()).unwrap();
            worker.flush().unwrap();
            let told = parent.recv_widths().unwrap();
            assert_eq!(told, loaded);
            assert_eq!(announced(Some(asked.clone()), told.clone()).map(|d| d.draft_k), says);
            assert_eq!(announced(None, told), None);
        }
    }

    #[test]
    fn batch_requests_refuse_what_the_link_cannot_carry() {
        let plain = || GenParams { max_new: 1, ..Default::default() };
        assert_eq!(untransmitted(&plain(), true, false, false), None);
        assert_eq!(untransmitted(&GenParams { spec_k: Some(0), ..plain() }, false, false, false), None);
        // A drafting load takes a pinned width, and nothing else more.
        let pinned = GenParams { spec_k: Some(3), ..plain() };
        assert_eq!(untransmitted(&pinned, false, true, false), None);
        assert!(untransmitted(&GenParams { steer: Some(crate::steer::Request::new(None)), ..plain() }, false, true, false).is_some());
        assert_eq!(untransmitted(&GenParams { steer: Some(crate::steer::Request::new(None)), ..plain() }, false, true, true), None);
        for p in [
            GenParams { spec_k: Some(1), ..plain() },
            GenParams { force_draft_k: Some(0), ..plain() },
            GenParams { steer: Some(crate::steer::Request::new(None)), ..plain() },
            GenParams { ghost: Some(crate::ghost::GhostTap::new(|_| {})), ..plain() },
        ] {
            assert!(untransmitted(&p, true, false, false).is_some());
        }
        // Readouts only from a worker that bound the taps (or manual steering, which ignores the UI's readout flag).
        let read = GenParams { insight: Some(InsightTap::new()), ..plain() };
        assert!(untransmitted(&read, false, false, false).is_some());
        assert_eq!(untransmitted(&read, true, false, false), None);
        assert_eq!(untransmitted(&read, false, false, true), None);
    }

    #[test]
    fn lanes_refuse_prompts_without_room_but_take_long_prompts() {
        let p = GenParams { max_new: 1, ..Default::default() };
        let refuse = |len, ctx| lane_refusal("MG", len, ctx, &p, &[], false, false);
        assert!(refuse(0, 32_768).is_some());
        assert!(refuse(32_768, 32_768).is_some_and(|e| e.contains("32768 tokens")));
        assert_eq!(refuse(32_767, 32_768), None);
        assert_eq!(refuse(131_071, 131_072), None);
        for (temperature, top_p, min_p) in [(0.7, 1.5, 0.0), (0.7, 1.0, -0.1), (1e-40, 1.0, 0.0), (f32::INFINITY, 1.0, 0.0)] {
            let bad = GenParams { temperature, top_p, min_p, ..p.clone() };
            assert!(lane_refusal("MG", 10, 4096, &bad, &[], false, false).is_some_and(|e| e.contains("sampler")));
        }
        // A pinned width is sure to run on one lane alone, whatever the lanes are loaded with.
        let spec = GenParams { spec_k: Some(2), ..p.clone() };
        assert!(lane_refusal("MG", 10, 4096, &spec, &[], false, false).is_some_and(|e| e.contains("K=0")));
        for (loaded, k) in [(&[4][..], 4), (&[7, 3], 3)] {
            let spec = GenParams { spec_k: Some(k), ..p.clone() };
            assert!(lane_refusal("MG", 10, 4096, &spec, loaded, false, false).is_some_and(|e| e.contains("only available on one lane")));
            assert_eq!(lane_refusal("MG", 10, 4096, &GenParams { spec_k: Some(0), ..p.clone() }, loaded, false, false), None);
        }
        // Per-request steering is accepted iff the worker loaded `--steer`.
        let steered_req = GenParams { steer: Some(crate::steer::Request::new(None)), ..p.clone() };
        assert!(lane_refusal("MG", 10, 4096, &steered_req, &[], true, false).is_some());
        assert_eq!(lane_refusal("MG", 10, 4096, &steered_req, &[], false, true), None);
        // Lanes that draft show their drafts, the others have none.
        let shown = GenParams { ghost: Some(crate::ghost::GhostTap::new(|_| ())), ..p.clone() };
        assert!(lane_refusal("Qwen4", 10, 4096, &shown, &[], true, false).is_some_and(|e| e.contains("ghost drafts")));
        assert_eq!(lane_refusal("Qwen4", 10, 4096, &shown, &[7], false, false), None);
    }

    #[test]
    fn batch_wire_preserves_draw_settings() -> io::Result<()> {
        let (sender, receiver) = UnixStream::pair()?;
        let mut tx = Link::new(sender)?;
        let mut rx = Link::new(receiver)?;
        for (coupled, draft_trunc) in [(true, false), (false, true)] {
            let p = GenParams {
                max_new: 128,
                temperature: 0.65,
                top_k: 30,
                top_p: 0.92,
                min_p: 0.07,
                seed: 0xbbaa_9988_7766_5544,
                coupled,
                draft_trunc,
                stop_on_eos: false,
                extra_eos_ids: vec![11, 22],
                force_tokens: Some(vec![7, 8, 9]),
                ..Default::default()
            };
            tx.send_params(&p)?;
            tx.flush()?;
            let q = rx.recv_params()?;
            assert_eq!(q.max_new, p.max_new);
            assert_eq!(
                (q.temperature, q.top_p, q.min_p),
                (p.temperature, p.top_p, p.min_p)
            );
            assert_eq!((q.seed, q.top_k), (p.seed, p.top_k));
            assert_eq!((q.coupled, q.draft_trunc), (coupled, draft_trunc));
            assert_eq!(q.stop_on_eos, p.stop_on_eos);
            assert_eq!(q.extra_eos_ids, p.extra_eos_ids);
            assert_eq!(q.force_tokens, p.force_tokens);
        }
        Ok(())
    }

    #[test]
    fn batch_wire_rejects_unknown_sampler_flags() -> io::Result<()> {
        let (sender, receiver) = UnixStream::pair()?;
        let mut tx = Link::new(sender)?;
        let mut rx = Link::new(receiver)?;
        tx.send_u64(16)?;
        tx.send_f32(0.7)?;
        tx.send_f32(0.9)?;
        tx.send_f32(0.0)?;
        tx.tag(4)?;
        tx.flush()?;
        let err = rx.recv_params().expect_err("flags > 3 must fail");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        Ok(())
    }

    #[test]
    fn batch_wire_report_round_trip() -> io::Result<()> {
        let (sender, receiver) = UnixStream::pair()?;
        let mut tx = Link::new(sender)?;
        let mut rx = Link::new(receiver)?;
        let report = GenReport {
            prompt_tokens: 17,
            generated_tokens: vec![101, 102, 103],
            ttft_ms: 12.5,
            prefill_tok_s: 1360.0,
            decode_ms: 30.0,
            decode_tok_s: 100.0,
            ms_per_step: 10.0,
            stopped_by_eos: true,
            stopped_by_cancel: false,
            launches: 4,
            tokens_per_launch: 0.75,
            method: "direct-batch".into(),
            ..Default::default()
        };
        tx.send_base_report(&report, true)?;
        tx.flush()?;
        let got = rx.recv_base_report(None)?;
        assert_eq!(got.prompt_tokens, report.prompt_tokens);
        assert_eq!(got.generated_tokens, report.generated_tokens);
        assert_eq!(got.stopped_by_eos, report.stopped_by_eos);
        assert_eq!(got.stopped_by_cancel, report.stopped_by_cancel);
        assert_eq!(got.launches, report.launches);
        assert_eq!(got.method, report.method);

        tx.send_base_report(&report, false)?;
        tx.flush()?;
        let streamed = rx.recv_base_report(Some(vec![101, 102, 103]))?;
        assert_eq!(streamed.generated_tokens, vec![101, 102, 103]);

        tx.send_base_report(&report, false)?;
        tx.flush()?;
        let mismatch = rx
            .recv_base_report(Some(vec![101]))
            .expect_err("token count mismatch must fail");
        assert_eq!(mismatch.kind(), io::ErrorKind::InvalidData);
        Ok(())
    }

    struct FakeServer {
        ledger: [u64; 5],
        clears: usize,
    }

    impl LaneServer for FakeServer {
        fn hbm_bytes(&self) -> [u64; 5] {
            self.ledger
        }

        fn prefix_stats(&self) -> Option<PrefixStats> {
            Some(PrefixStats::of_words(std::array::from_fn(|i| i as u64 + 1)))
        }

        fn clear_all(&mut self) {
            self.clears += 1;
        }

        fn step_lanes(
            &mut self,
            admits: Vec<BatchLaneAdmit>,
            cancels: &[usize],
            _host: HostRows<'_>,
        ) -> Stepped {
            let mut tokens = Vec::new();
            let mut dones = Vec::new();
            for &lane in cancels {
                let mut r = GenReport::default();
                r.stopped_by_cancel = true;
                dones.push((lane, r));
            }
            for admit in admits {
                let tok = admit.prompt.last().copied().unwrap_or(0) + 1;
                tokens.push((admit.lane, tok));
                let mut r = GenReport::default();
                r.prompt_tokens = admit.prompt.len();
                // A stand-in for a reused prefix: all but the last token, when it may.
                r.prefix_common = r.prompt_tokens as u64;
                r.reused_tokens = if admit.params.cache_prompt { r.prefix_common - 1 } else { 0 };
                r.generated_tokens = vec![tok];
                r.stopped_by_eos = true;
                r.method = "fake-batch".into();
                dones.push((admit.lane, r));
            }
            Ok(BatchLaneStepResult { tokens, dones, ..Default::default() })
        }
    }

    impl BatchLaneServer for FakeServer {
        fn open_with_parent(_: &EngineConfig, _: &Path, lanes: u32, _: Option<u32>) -> Reply<Self> {
            Ok(Self { ledger: [lanes.into(); 5], clears: 0 })
        }

        fn close(self, left: Left) -> Reply<()> {
            Err(format!("{left:?} closed after {}", self.clears))
        }
    }

    /// A server is closed however serving it ended, and the first failure is the one reported.
    #[test]
    fn an_open_server_is_always_closed() {
        let cfg = EngineConfig::new("m".into(), "k".into());
        let run = |end: Reply<Left>| {
            let o = Opening { cfg: &cfg, h6: Path::new("h6"), lanes: 3, parent: None };
            open_serve_close::<FakeServer>(o, &mut |srv| {
                assert_eq!(srv.hbm_bytes(), [3; 5]);
                srv.clear_all();
                end.clone()
            })
        };
        for left in [Left::Whole, Left::Refused] {
            assert_eq!(run(Ok(left)).unwrap_err(), format!("Direct batch close: {left:?} closed after 1"));
        }
        assert_eq!(run(Err("link".into())).unwrap_err(), "link");
    }

    /// A server whose requests run until they are cancelled or reach their length: `quiet` steps
    /// without a token (prompt tiles), then a token a step, picked by the parent if it asks.
    struct Counting {
        quiet: usize,
        lane: Option<(GenParams, usize, Vec<i32>)>,
        steps: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl LaneServer for Counting {
        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }

        fn prompt_rows(&self) -> Option<[u64; 2]> {
            self.lane.as_ref().map(|l| [l.1.min(self.quiet) as u64, 1])
        }

        // The first two tokens of a step's drafts are right.
        fn take_drafts(&mut self) -> Vec<i32> {
            let out = self.lane.as_ref().map_or(&[][..], |l| &l.2);
            if out.len() < 2 { vec![] } else { vec![out[out.len() - 1], 2] }
        }

        fn clear_all(&mut self) {
            self.lane = None;
        }

        fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], mut host: HostRows<'_>) -> Stepped {
            self.steps.fetch_add(1, Ordering::SeqCst);
            for a in admits {
                self.lane = Some((a.params, 0, Vec::new()));
            }
            let end = |out: Vec<i32>, cancelled| GenReport { generated_tokens: out, stopped_by_cancel: cancelled, ..Default::default() };
            if cancels.contains(&0) {
                let (_, _, out) = self.lane.take().ok_or("no lane to cancel")?;
                return Ok(BatchLaneStepResult { tokens: vec![], dones: vec![(0, end(out, true))], ..Default::default() });
            }
            let (p, n, out) = self.lane.as_mut().ok_or("no lane")?;
            *n += 1;
            if *n <= self.quiet {
                return Ok(BatchLaneStepResult { tokens: vec![], dones: vec![], ..Default::default() });
            }
            let tok = if host.needs(0) {
                let row: Vec<u8> = [0.0f32, 2.0, 1.0, 0.5].iter().flat_map(|&x| crate::fp8::f32_to_bf16_rne(x).to_le_bytes()).collect();
                host.pick_strided(0, &row, 4, 4).map_err(|e| e.to_string())?.ok_or("refused")?
            } else {
                *n as i32
            };
            if let Some(tap) = &p.insight {
                // A step's readout is published beside the next one.
                if let Some(step) = (out.len() as u64).checked_sub(1) {
                    let at = tap.base() + step;
                    tap.push(Item::Probes(crate::nic::insight::ProbeFrame { step, base: tap.base(), gen_from: at, values: vec![vec![at as f32]], core_us: 1.0 }));
                }
            }
            out.push(tok);
            let dones = if out.len() as u64 >= p.max_new { vec![(0, end(self.lane.take().unwrap().2, false))] } else { vec![] };
            Ok(BatchLaneStepResult { tokens: vec![(0, tok)], dones, ..Default::default() })
        }
    }

    /// The parent's side of a worker behind `link`, whose hello is read.
    fn proxy_on(profile: WorkerProfile, link: Link, lanes: usize) -> Proxy {
        let mut spec = crate::engine::gemma4::tests::b12();
        spec.vocab = 4;
        Proxy {
            profile,
            link,
            // `Drop` waits for a child: one that has already ended.
            child: Command::new("true").spawn().unwrap(),
            spec,
            max_ctx: 4096,
            lanes,
            ledger: [0; 5],
            prefix: None,
            homes: LaneHomes::new(lanes),
            ahead: None,
            tapped: true,
            drafter: None,
            steer: None,
            images: Images { spec: None, limits: ImageLimits::new("TEST", &EngineConfig::new("m".into(), "k".into()), None), next: vec![], report: None },
            audio: None,
            clips: vec![],
            feed: Feed::new("test"),
            teardown: Teardown::default(),
            broken: false,
            repeats: Repeats::alone(),
            _copy: None,
        }
    }

    /// The server ends a session whenever no request is left: the next one still knows which lane keeps
    /// which conversation, so a new one takes an empty lane and a follow-up goes home.
    #[test]
    fn a_later_session_knows_what_the_lanes_keep() {
        struct Once(Option<LaneJob>);
        impl LaneFeed for Once {
            fn head(&mut self, _idle: bool) -> FeedHead {
                if self.0.is_some() { FeedHead::Job { exclusive: false } } else { FeedHead::End }
            }
            fn take(&mut self) -> Option<LaneJob> {
                self.0.take()
            }
            fn lanes(&mut self, _view: &[LaneView]) {}
        }
        const PROFILE: WorkerProfile = WorkerProfile {
            version: 1,
            worker_arg: "--test-batch-worker",
            long_name: "Test Direct batch",
            short_name: "TEST",
            environment: Environment::Inherited,
            dense_conversion: false,
            predicted_position: false,
        };
        let (parent, child) = UnixStream::pair().unwrap();
        let worker = std::thread::spawn(move || {
            serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut FakeServer { ledger: [0; 5], clears: 0 })
        });
        let mut link = Link::new(parent).unwrap();
        assert_eq!(link.code().unwrap(), READY);
        (0..6).for_each(|_| drop(link.recv_u64().unwrap()));
        let prefix = link.recv_prefix().unwrap();
        link.recv_widths().unwrap();
        assert_eq!(link.code().unwrap(), 0);
        let mut proxy = proxy_on(PROFILE, link, 3);
        proxy.prefix = prefix;
        let mut lane_of = |prompt: Vec<i32>| {
            let at = Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
            let seen = at.clone();
            let out = Box::new(move |ev| match ev {
                LaneOut::Started { lane, .. } => seen.store(lane, Ordering::SeqCst),
                LaneOut::Done(d) => assert!(d.report.is_ok()),
                _ => {}
            });
            let job = LaneJob { id: 1, prompt, params: GenParams::default(), images: None, audio: None, cancel: Arc::default(), out };
            proxy.serve_lanes(&mut Once(Some(job))).unwrap();
            at.load(Ordering::SeqCst)
        };
        let (a, b) = (vec![1; 900], vec![2; 800]);
        assert_eq!([&a, &b].map(|p| lane_of(p.clone())), [0, 1]);
        assert_eq!([[a, vec![3; 9]].concat(), [b, vec![3; 9]].concat(), vec![3; 700]].map(&mut lane_of), [0, 1, 2]);
        drop(proxy);
        worker.join().unwrap().unwrap();
    }

    /// The next turn of a chat is read ahead in the lane that holds the chat, and in none once another chat
    /// has that lane. It stops for a request, and the ones behind it run as ever.
    #[test]
    fn a_turn_is_read_ahead_only_where_its_chat_is() {
        struct Lanes {
            seen: Arc<Mutex<Vec<(usize, usize, bool, bool)>>>,
            run: Option<(usize, u32)>,
        }
        impl LaneServer for Lanes {
            fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
            fn clear_all(&mut self) { self.run = None; }
            fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], _: HostRows<'_>) -> Stepped {
                for a in admits {
                    self.seen.lock().unwrap().push((a.lane, a.prompt.len(), a.params.cache_prompt, a.params.read_ahead));
                    self.run = Some((a.lane, 5));
                }
                let (lane, n) = self.run.ok_or("no lane")?;
                let done = |out, stopped_by_cancel| vec![(lane, GenReport { generated_tokens: out, stopped_by_cancel, ..Default::default() })];
                if cancels.contains(&lane) {
                    self.run = None;
                    return Ok(BatchLaneStepResult { dones: done(vec![], true), ..Default::default() });
                }
                assert!(cancels.is_empty(), "the cancel of another lane");
                if n > 0 {
                    // (its prompt is still read)
                    self.run = Some((lane, n - 1));
                    return Ok(BatchLaneStepResult::default());
                }
                self.run = None;
                Ok(BatchLaneStepResult { tokens: vec![(lane, 3)], dones: done(vec![3], false), ..Default::default() })
            }
        }
        const PROFILE: WorkerProfile = WorkerProfile {
            version: 1,
            worker_arg: "--test-batch-worker",
            long_name: "Test Direct batch",
            short_name: "TEST",
            environment: Environment::Inherited,
            dense_conversion: false,
            predicted_position: false,
        };
        let (parent, child) = UnixStream::pair().unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let to = seen.clone();
        let worker = std::thread::spawn(move || serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut Lanes { seen: to, run: None }));
        let mut link = Link::new(parent).unwrap();
        assert_eq!(link.code().unwrap(), READY);
        (0..6).for_each(|_| drop(link.recv_u64().unwrap()));
        assert!(link.recv_prefix().unwrap().is_none());
        link.recv_widths().unwrap();
        assert_eq!(link.code().unwrap(), 0);
        let mut proxy = proxy_on(PROFILE, link, 3);
        let (a, b, c) = (vec![1; 900], vec![2; 800], vec![3; 700]);
        proxy.homes.give(2, &a, 0);
        proxy.homes.give(1, &b, 0);
        let go = AtomicBool::new(false);
        let next = |p: &[i32]| [p, &[3; 50]].concat();
        let one = GenParams { max_new: 1, ..Default::default() };
        let read = proxy.read_ahead(&a, &next(&a), None, &go).unwrap().unwrap();
        assert!(!read.stopped_by_cancel);
        // (the lane still counts as the chat's, by the prompt it had)
        assert_eq!((proxy.homes.holding(&a, 0), proxy.homes.holding(&next(&a), 0)), (Some(2), None));
        assert!(proxy.read_ahead(&c, &next(&c), None, &go).unwrap().is_none());
        // a request alone runs in the first lane, and that lane is its chat's from then on
        proxy.generate_cancellable(&c, &one, None, &mut |_| {}).unwrap();
        assert!(proxy.read_ahead(&c, &next(&c), None, &go).unwrap().is_some());
        let stop = AtomicBool::new(true);
        assert!(proxy.read_ahead(&b, &next(&b), None, &stop).unwrap().unwrap().stopped_by_cancel);
        proxy.generate_cancellable(&c, &GenParams { cache_prompt: false, ..one }, None, &mut |_| {}).unwrap();
        assert!(!proxy.is_poisoned());
        drop(proxy);
        worker.join().unwrap().unwrap();
        assert_eq!(*seen.lock().unwrap(), [(2, 950, true, true), (0, 700, true, false), (0, 750, true, true), (1, 850, true, true), (0, 700, false, false)]);
    }

    /// On a load with steering a turn is read ahead without a dose, whatever the server's control says when it
    /// begins or while it runs. A request that is steered, or finds out whether it is, may go on from none of
    /// it, and one that is not from all.
    #[test]
    fn a_turn_is_read_ahead_without_the_dose_of_the_server() {
        use crate::engine::qwen3::prefix_cache::Reuse;
        use crate::steer::{Ask, Mode, Request};
        type Seen = Vec<(usize, Reuse, Option<u32>)>;
        struct Lanes {
            seen: Arc<Mutex<Seen>>,
            st: Arc<crate::steer::Steering>,
            next: Option<(usize, Option<u32>)>,
            run: Option<(usize, u32)>,
            live: Arc<Mutex<Vec<f32>>>,
        }
        impl LaneServer for Lanes {
            fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
            fn clear_all(&mut self) { self.run = None; }
            fn set_steer_dose_next(&mut self, lane: usize, dose: f32) -> Reply<()> {
                self.next = Some((lane, Some(dose.to_bits())));
                Ok(())
            }
            fn set_steer_auto_next(&mut self, lane: usize, _: Option<usize>, _: usize) -> Reply<()> {
                self.next = Some((lane, None));
                Ok(())
            }
            fn set_steer_dose_live(&mut self, _: usize, dose: f32) -> Reply<()> {
                self.live.lock().unwrap().push(dose);
                Ok(())
            }
            fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
                for a in admits {
                    let (lane, dose) = self.next.take().ok_or("a request without its dose")?;
                    assert_eq!(lane, a.lane, "the dose of another lane");
                    self.seen.lock().unwrap().push((lane, a.params.reuse(), dose));
                    self.run = Some((lane, 6));
                }
                let (lane, n) = self.run.ok_or("no lane")?;
                if n == 4 && self.seen.lock().unwrap().len() == 2 {
                    // (someone turns the server's control on while the second prompt is read)
                    self.st.set(&Ask { enabled: Some(true), mode: Some(Mode::Manual), alpha: Some(2.0) })?;
                }
                self.run = Some((lane, n.saturating_sub(1)));
                if n > 0 {
                    return Ok(BatchLaneStepResult::default());
                }
                let report = GenReport { generated_tokens: vec![3], ..Default::default() };
                Ok(BatchLaneStepResult { tokens: vec![(lane, 3)], dones: vec![(lane, report)], ..Default::default() })
            }
        }
        const PROFILE: WorkerProfile = WorkerProfile {
            version: 1,
            worker_arg: "--test-batch-worker",
            long_name: "Test Direct batch",
            short_name: "TEST",
            environment: Environment::Inherited,
            dense_conversion: false,
            predicted_position: false,
        };
        let st = test_steering(1.0, 1.0);
        let (parent, child) = UnixStream::pair().unwrap();
        let (seen, live) = (Arc::new(Mutex::new(Vec::new())), Arc::new(Mutex::new(Vec::new())));
        let mut lanes = Lanes { seen: seen.clone(), st: st.clone(), next: None, run: None, live: live.clone() };
        let worker = std::thread::spawn(move || serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut lanes));
        let mut link = Link::new(parent).unwrap();
        assert_eq!(link.code().unwrap(), READY);
        (0..6).for_each(|_| drop(link.recv_u64().unwrap()));
        assert!(link.recv_prefix().unwrap().is_none());
        link.recv_widths().unwrap();
        assert_eq!(link.code().unwrap(), 0);
        let mut proxy = proxy_on(PROFILE, link, 3);
        proxy.steer = Some(st.clone());
        let a = vec![1; 900];
        proxy.homes.give(2, &a, 0);
        let go = AtomicBool::new(false);
        let off = Ask { enabled: Some(false), ..Ask::default() };
        let next = [&a[..], &[3; 50]].concat();
        // the control is on when the first read begins, and goes on during the second
        proxy.read_ahead(&a, &next, Some(Request::off()), &go).unwrap().unwrap();
        st.set(&off).unwrap();
        proxy.read_ahead(&a, &next, Some(Request::off()), &go).unwrap().unwrap();
        assert!(st.control().enabled && live.lock().unwrap().is_empty());
        let mut ask = |ask: Option<Ask>| {
            let p = GenParams { max_new: 1, steer: Some(Request::new(ask)), ..Default::default() };
            proxy.generate_cancellable(&next, &p, None, &mut |_| {}).unwrap();
        };
        ask(None);
        ask(Some(off));
        ask(Some(Ask { enabled: Some(true), mode: Some(Mode::Auto), alpha: None }));
        st.set(&off).unwrap();
        ask(None);
        drop(proxy);
        worker.join().unwrap().unwrap();
        let dose = |d: f32| Some(d.to_bits());
        assert_eq!(*seen.lock().unwrap(), [
            (2, Reuse::Ahead, dose(0.0)),
            (2, Reuse::Ahead, dose(0.0)),
            (0, Reuse::Asked, dose(2.0)),
            (0, Reuse::Keep, dose(0.0)),
            (0, Reuse::Asked, None),
            (0, Reuse::Keep, dose(0.0)),
        ]);
    }

    /// Lanes that draft have several tokens a step: the parent picks each of their rows at its own
    /// place in the reply, and counts what was drafted and kept.
    #[test]
    fn a_step_of_a_drafting_lane_picks_several_rows_and_reports_its_drafts() {
        const PROFILE: WorkerProfile = WorkerProfile {
            version: 1,
            worker_arg: "--test-batch-worker",
            long_name: "Test Direct batch",
            short_name: "TEST",
            environment: Environment::Inherited,
            dense_conversion: false,
            predicted_position: false,
        };
        /// Three rows a step, each picked by the parent, behind a prompt of so many tokens.
        struct Three(u64);
        impl LaneServer for Three {
            fn hbm_bytes(&self) -> [u64; 5] {
                [0; 5]
            }
            fn clear_all(&mut self) {}
            fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], mut host: HostRows<'_>) -> Stepped {
                assert_eq!(admits[0].params.spec_k, None);
                let row: Vec<u8> = [0.0f32, 2.0, 1.9, 1.8].iter().flat_map(|&x| crate::fp8::f32_to_bf16_rne(x).to_le_bytes()).collect();
                let picks: Vec<i32> = (0..3).map(|_| host.pick_row(1, 0, &row, 4, 4).unwrap().unwrap()).collect();
                let tokens = picks.iter().map(|&t| (1, t)).collect();
                let report = GenReport { generated_tokens: picks, drafted: 3, draft_accepted: 2, ..Default::default() };
                Ok(BatchLaneStepResult { tokens, dones: vec![(1, report)], drafted: vec![(1, 3)], read: Some((1, [self.0, 512])), ..Default::default() })
            }
        }
        struct Once(Option<LaneJob>, Vec<u64>);
        impl LaneFeed for Once {
            fn head(&mut self, _idle: bool) -> FeedHead {
                if self.0.is_some() { FeedHead::Job { exclusive: false } } else { FeedHead::End }
            }
            fn take(&mut self) -> Option<LaneJob> {
                self.0.take()
            }
            fn lanes(&mut self, view: &[LaneView]) {
                self.1.push(view[1].reused);
            }
        }
        let (parent, child) = UnixStream::pair().unwrap();
        let worker = std::thread::spawn(move || serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut Three(700)));
        let mut link = Link::new(parent).unwrap();
        assert_eq!(link.code().unwrap(), READY);
        (0..6).for_each(|_| drop(link.recv_u64().unwrap()));
        link.recv_prefix().unwrap();
        link.recv_widths().unwrap();
        assert_eq!(link.code().unwrap(), 0);
        let mut proxy = proxy_on(PROFILE, link, 2);
        // (lane 0 keeps another conversation, so this one takes lane 1)
        proxy.homes.give(0, &[9; 600], 0);
        proxy.prefix = Some(PrefixStats::of_words(std::array::from_fn(|i| i as u64 + 1)));
        proxy.drafter = Some(SpecInfo { method: "dflash2", draft_k: vec![1, 3, 7], samples: true, tree: None, drafter_matrix: None });
        let events = Arc::new(Mutex::new(Vec::new()));
        let mut ask = |spec_k: Option<u64>| {
            let seen = events.clone();
            let out = Box::new(move |ev| {
                seen.lock().unwrap().push(match ev {
                    LaneOut::Started { lane, .. } => format!("lane {lane}"),
                    LaneOut::Token(t) => format!("token {t}"),
                    LaneOut::Step { emitted, drafted, accepted } => format!("step {emitted} {drafted} {accepted}"),
                    LaneOut::Done(d) => d.report.map_or_else(|e| e, |r| format!("done {:?}", r.generated_tokens)),
                    LaneOut::PromptCached(n) => format!("cached {n}"),
                    LaneOut::PromptRead { rows, cached } => format!("read {rows}, {cached} kept"),
                    LaneOut::Drafts(d) => format!("drafts {:?}", d.ids),
                });
            });
            // (a repetition penalty: the pick of a row depends on the rows before it)
            let penalties = crate::sampler_penalty::Penalties { presence: 0.15, ..crate::sampler_penalty::Penalties::for_vocab(4) };
            let params = GenParams { spec_k, penalties, temperature: 0.0, ..Default::default() };
            let job = LaneJob { id: 1, prompt: vec![0; 700], params, images: None, audio: None, cancel: Arc::default(), out };
            let mut feed = Once(Some(job), vec![]);
            proxy.serve_lanes(&mut feed).unwrap();
            // (the overview shows what the lane took over once its prompt is read on, and nothing without a request)
            assert_eq!(feed.1, if spec_k.is_none() { vec![0, 512, 0, 0] } else { vec![0] });
            std::mem::take(&mut *events.lock().unwrap())
        };
        assert_eq!(ask(None), ["lane 1", "read 700, 512 kept", "token 1", "token 2", "token 1", "step 2 3 2", "done [1, 2, 1]"]);
        // A pinned width, loaded or not, is refused before the lane is taken.
        for k in [2, 3] {
            assert!(matches!(&ask(Some(k))[..], [e] if e.contains("only available on one lane")));
        }
        drop(proxy);
        worker.join().unwrap().unwrap();
    }

    /// What two requests of six tokens hear on lanes that announce these draft widths, of which the first
    /// asks to see its drafts.
    fn heard_on_lanes_with(widths: &[u64]) -> [Vec<String>; 2] {
        const PROFILE: WorkerProfile = WorkerProfile {
            version: 1,
            worker_arg: "--test-batch-worker",
            long_name: "Test Direct batch",
            short_name: "TEST",
            environment: Environment::Inherited,
            dense_conversion: false,
            predicted_position: false,
        };
        /// A token behind each prompt, then steps that verify three drafts, of which two are right, or
        /// steps of one token on lanes that draft nothing.
        struct Drafting(Vec<u64>, [Option<(GenParams, Vec<i32>)>; 2]);
        impl LaneServer for Drafting {
            fn hbm_bytes(&self) -> [u64; 5] {
                [0; 5]
            }
            fn draft_widths(&self) -> Option<Vec<u64>> {
                Some(self.0.clone())
            }
            fn clear_all(&mut self) {}
            fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], mut host: HostRows<'_>) -> Stepped {
                let mut r = BatchLaneStepResult::default();
                let plain = self.0.is_empty();
                for a in admits {
                    assert!(!plain || a.params.ghost.is_none(), "an engine without drafts refuses the mark");
                    self.1[a.lane] = Some((a.params, vec![]));
                }
                for (lane, slot) in self.1.iter_mut().enumerate() {
                    let Some((p, out)) = slot else { continue };
                    let step = if plain || out.is_empty() { &[0][..] } else { &[1, 2, 0] };
                    if step.len() > 1 {
                        r.drafted.push((lane, 3));
                        if p.ghost.is_some() {
                            host.show_drafts(lane, &[1, 2, 3]).map_err(|e| e.to_string())?;
                        }
                    }
                    let step = &step[..step.len().min(p.max_new as usize - out.len())];
                    r.tokens.extend(step.iter().map(|&t| (lane, t)));
                    out.extend(step);
                    if out.len() == p.max_new as usize {
                        r.dones.push((lane, GenReport { generated_tokens: std::mem::take(out), ..Default::default() }));
                        *slot = None;
                    }
                }
                Ok(r)
            }
        }
        struct Queue(Vec<LaneJob>);
        impl LaneFeed for Queue {
            fn head(&mut self, _idle: bool) -> FeedHead {
                if self.0.is_empty() { FeedHead::End } else { FeedHead::Job { exclusive: false } }
            }
            fn take(&mut self) -> Option<LaneJob> {
                self.0.pop()
            }
            fn lanes(&mut self, _view: &[LaneView]) {}
        }
        let (parent, child) = UnixStream::pair().unwrap();
        let mut srv = Drafting(widths.to_vec(), [None, None]);
        let worker = std::thread::spawn(move || serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut srv));
        let mut link = Link::new(parent).unwrap();
        assert_eq!(link.code().unwrap(), READY);
        (0..6).for_each(|_| drop(link.recv_u64().unwrap()));
        link.recv_prefix().unwrap();
        let told = link.recv_widths().unwrap();
        assert_eq!(link.code().unwrap(), 0);
        let mut proxy = proxy_on(PROFILE, link, 2);
        proxy.drafter = announced(Some(SpecInfo { method: "test", draft_k: vec![3], samples: true, tree: None, drafter_matrix: None }), told);
        let events = [(); 2].map(|_| Arc::new(Mutex::new(Vec::new())));
        let jobs = events.iter().zip([true, false]).map(|(events, asks)| {
            let seen = events.clone();
            let out = Box::new(move |ev| {
                seen.lock().unwrap().push(match ev {
                    LaneOut::Token(t) => format!("{t}"),
                    LaneOut::Drafts(d) => format!("{:?} of {}, {}", d.ids, d.width, d.before_report),
                    LaneOut::Step { emitted, drafted, accepted } => format!("step {emitted} {drafted} {accepted}"),
                    LaneOut::Done(d) => format!("done {:?}", d.report.map(|r| r.generated_tokens.len())),
                    _ => return,
                });
            });
            let ghost = asks.then(|| crate::ghost::GhostTap::new(|_| panic!("the request's own thread shows them")));
            let params = GenParams { max_new: 6, ghost, ..Default::default() };
            LaneJob { id: 1, prompt: vec![0; 9], params, images: None, audio: None, cancel: Arc::default(), out }
        });
        proxy.serve_lanes(&mut Queue(jobs.collect())).unwrap();
        drop(proxy);
        worker.join().unwrap().unwrap();
        events.map(|e| std::mem::take(&mut *e.lock().unwrap()))
    }

    /// The drafts of a lane's step reach its request behind the tokens of the step before and ahead of its
    /// own, no more of them than the request still takes. One that did not ask hears of none.
    #[test]
    fn the_drafts_of_a_lane_s_step_reach_the_request_that_asked_ahead_of_their_tokens() {
        let [asked, quiet] = heard_on_lanes_with(&[3]);
        let steps = ["0", "[1, 2, 3] of 3, false", "1", "2", "0", "step 3 3 2", "[1, 2] of 3, false", "1", "2", "step 2 3 1", "done Ok(6)"];
        assert_eq!(asked, steps);
        assert_eq!(quiet, steps.into_iter().filter(|s| !s.starts_with('[')).collect::<Vec<_>>());
    }

    /// A server with a drafter marks a request that wants to see its drafts before the load says that no
    /// drafted step found room. Such lanes answer it like any other request.
    #[test]
    fn a_wish_to_see_drafts_is_no_error_on_lanes_that_draft_nothing() {
        let [asked, quiet] = heard_on_lanes_with(&[]);
        let step = ["0", "step 1 0 0"];
        let all: Vec<&str> = std::iter::once("0").chain([step; 5].concat()).chain(["done Ok(6)"]).collect();
        assert_eq!(asked, all);
        assert_eq!(quiet, all);
    }

    /// Every lane's readouts arrive in the tap of the request they are of: behind its earlier tokens,
    /// also those of its last step, and never in the lane's next request. One whose lane gives no
    /// more is told why, and so is one whose worker stops.
    #[test]
    fn each_lane_s_readouts_reach_their_own_request() {
        const PROFILE: WorkerProfile = WorkerProfile {
            version: 1,
            worker_arg: "--test-batch-worker",
            long_name: "Test Direct batch",
            short_name: "TEST",
            environment: Environment::Inherited,
            dense_conversion: false,
            predicted_position: false,
        };
        /// A token a lane and step. A step's readout is published beside the next token, the last one
        /// beside its own.
        struct Telling(Vec<Option<(GenParams, Vec<i32>)>>);
        impl LaneServer for Telling {
            fn hbm_bytes(&self) -> [u64; 5] {
                [0; 5]
            }
            fn clear_all(&mut self) {}
            fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
                for a in admits {
                    if a.prompt == [13] {
                        return Err("an unlucky prompt".into());
                    }
                    self.0[a.lane] = Some((a.params, vec![]));
                }
                let mut r = BatchLaneStepResult::default();
                for (lane, slot) in self.0.iter_mut().enumerate() {
                    let Some((p, out)) = slot else { continue };
                    out.push(lane as i32);
                    r.tokens.push((lane, lane as i32));
                    let (n, ends) = (out.len() as u64, out.len() as u64 == p.max_new);
                    if let Some(tap) = &p.insight {
                        let told = (n.saturating_sub(2)..n).filter(|&s| s + 2 == n || (ends && s + 1 == n));
                        told.for_each(|step| {
                            let values = vec![vec![(10 * lane as u64 + step) as f32]];
                            tap.push(Item::Probes(crate::nic::insight::ProbeFrame { step, base: tap.base(), gen_from: tap.base() + step, values, core_us: 1.0 }));
                        });
                        if (lane, n) == (1, 2) {
                            tap.no_readout("its reader stopped");
                        }
                    }
                    if ends {
                        r.dones.push((lane, GenReport { generated_tokens: std::mem::take(out), ..Default::default() }));
                        *slot = None;
                    }
                }
                Ok(r)
            }
        }
        struct Queue(std::collections::VecDeque<LaneJob>);
        impl LaneFeed for Queue {
            fn head(&mut self, _idle: bool) -> FeedHead {
                if self.0.is_empty() { FeedHead::End } else { FeedHead::Job { exclusive: false } }
            }
            fn take(&mut self) -> Option<LaneJob> {
                self.0.pop_front()
            }
            fn lanes(&mut self, _view: &[LaneView]) {}
        }
        let (parent, child) = UnixStream::pair().unwrap();
        let worker = std::thread::spawn(move || serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut Telling(vec![None, None])));
        let mut link = Link::new(parent).unwrap();
        assert_eq!(link.code().unwrap(), READY);
        (0..6).for_each(|_| drop(link.recv_u64().unwrap()));
        link.recv_prefix().unwrap();
        link.recv_widths().unwrap();
        assert_eq!(link.code().unwrap(), 0);
        let mut proxy = proxy_on(PROFILE, link, 2);
        let taps: Vec<InsightTap> = (0..5).map(|_| InsightTap::new()).collect();
        taps[0].set_base(10);
        let job = |id: usize, max_new, prompt: Vec<i32>, asks: bool| {
            let insight = asks.then(|| taps[id].clone());
            LaneJob { id: id as u64, prompt, params: GenParams { max_new, insight, ..Default::default() }, images: None, audio: None, cancel: Arc::default(), out: Box::new(|_| ()) }
        };
        // Lane 0 serves the requests 0, 2 and 3 one after the other, lane 1 the longer one beside them.
        let queue = [job(0, 3, vec![1], true), job(1, 9, vec![1], true), job(2, 2, vec![1], false), job(3, 2, vec![1], true)];
        proxy.serve_lanes(&mut Queue(queue.into())).unwrap();
        let got = |tap: &InsightTap| -> Vec<(u64, u64, f32)> {
            let of = |i| match i {
                Item::Probes(p) => (p.step, p.gen_from, p.values[0][0]),
                _ => panic!("probes"),
            };
            tap.drain().into_iter().map(of).collect()
        };
        assert_eq!(got(&taps[0]), [(0, 10, 0.0), (1, 11, 1.0), (2, 12, 2.0)]);
        assert_eq!(got(&taps[1]), (0..9).map(|n| (n, n, 10.0 + n as f32)).collect::<Vec<_>>());
        assert_eq!(got(&taps[2]), []);
        assert_eq!(got(&taps[3]), [(0, 0, 0.0), (1, 1, 1.0)]);
        let reasons: Vec<_> = taps.iter().map(InsightTap::no_readout_reason).collect();
        assert_eq!(reasons, [None, Some("its reader stopped".to_string()), None, None, None]);
        // The worker's end is told to every request it leaves.
        assert!(proxy.serve_lanes(&mut Queue([job(4, 3, vec![13], true)].into())).is_err_and(|e| e.contains("unlucky")));
        assert!(taps[4].take_no_readout().is_some_and(|e| e.contains("did not finish")));
        drop(proxy);
        assert!(worker.join().unwrap().is_err_and(|e| e.to_string().contains("unlucky")));
    }

    /// Lanes that take images: each request's go to its own lane and its report comes back, a request
    /// the worker refuses ends alone, and one whose images are not its placeholders' never leaves.
    #[test]
    fn a_lane_takes_its_requests_images_and_may_refuse_them() {
        use crate::engine::direct_image::tests as pictures;
        const PROFILE: WorkerProfile = WorkerProfile {
            version: 1,
            worker_arg: "--test-batch-worker",
            long_name: "Test Direct batch",
            short_name: "TEST",
            environment: Environment::Inherited,
            dense_conversion: false,
            predicted_position: false,
        };
        /// Replies with the value of each of its images; refuses one of 13s.
        struct Seeing {
            spec: VisionSpec,
            images: Vec<Vec<PreparedImage>>,
        }
        impl LaneServer for Seeing {
            fn hbm_bytes(&self) -> [u64; 5] {
                [0; 5]
            }
            fn image_input(&self) -> Option<(&VisionSpec, ImageLimits)> {
                Some((&self.spec, limits(&self.spec)))
            }
            fn prefix_stats_of(&self, _: usize) -> Option<PrefixStats> {
                Some(PrefixStats::of_words(std::array::from_fn(|i| i as u64 + 1)))
            }
            fn set_images(&mut self, lane: usize, images: Vec<PreparedImage>) {
                self.images[lane] = images;
            }
            fn vision_report_of(&mut self, lane: usize) -> Option<VisionReport> {
                (!self.images[lane].is_empty()).then(|| VisionReport { images: self.images[lane].len(), ..Default::default() })
            }
            fn clear_all(&mut self) {}
            fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
                let mut r = BatchLaneStepResult::default();
                for a in admits {
                    let seen: Vec<i32> = self.images[a.lane].iter().map(|im| i32::from(im.pixels[0])).collect();
                    if seen.contains(&13) {
                        r.refused.push((a.lane, "an unlucky image".into()));
                    } else {
                        r.tokens.extend(seen.iter().map(|&t| (a.lane, t)));
                        r.dones.push((a.lane, GenReport { generated_tokens: seen, ..Default::default() }));
                    }
                }
                Ok(r)
            }
        }
        fn limits(spec: &VisionSpec) -> ImageLimits {
            ImageLimits::new("TEST", &pictures::cfg(spec, 6, 12), Some(spec))
        }
        struct Queue(std::collections::VecDeque<LaneJob>);
        impl LaneFeed for Queue {
            fn head(&mut self, _idle: bool) -> FeedHead {
                if self.0.is_empty() { FeedHead::End } else { FeedHead::Job { exclusive: false } }
            }
            fn take(&mut self) -> Option<LaneJob> {
                self.0.pop_front()
            }
            fn lanes(&mut self, _view: &[LaneView]) {}
        }
        let spec = crate::vision::test_util::qwen38_vision_spec();
        let served = spec.clone();
        let (parent, child) = UnixStream::pair().unwrap();
        let worker = std::thread::spawn(move || {
            serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut Seeing { spec: served, images: vec![vec![]; 2] })
        });
        let mut link = Link::new(parent).unwrap();
        assert_eq!(link.code().unwrap(), READY);
        (0..6).for_each(|_| drop(link.recv_u64().unwrap()));
        link.recv_prefix().unwrap();
        link.recv_widths().unwrap();
        assert_eq!(link.code().unwrap(), 0);
        let mut proxy = proxy_on(PROFILE, link, 2);
        proxy.images.limits = limits(&spec);
        let pad = spec.pads()[0];
        proxy.images.spec = Some(spec.clone());
        let image = |v: u16| pictures::image(&spec, (2, 3), v);
        let rows = image(0).n_tokens();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let job = |id: u64, runs: usize, images: Vec<PreparedImage>| {
            let events = seen.clone();
            let out = Box::new(move |ev| {
                if let LaneOut::Done(d) = ev {
                    assert_eq!(d.prefix.is_some(), d.report.is_ok(), "a refusal tells nothing of another's reuse");
                    let said = d.report.map_or_else(|e| e, |r| format!("{:?}", r.generated_tokens));
                    events.lock().unwrap().push((id, said, d.vision.map(|v| v.images)));
                }
            });
            let prompt = (0..runs).flat_map(|_| std::iter::once(1).chain(std::iter::repeat_n(pad, rows))).chain([2]).collect();
            LaneJob { id, prompt, params: GenParams::default(), images: Some(images), audio: None, cancel: Arc::default(), out }
        };
        let queue = [
            job(1, 2, vec![image(5), image(6)]),
            job(2, 1, vec![image(13)]),
            job(3, 1, vec![]),
            job(4, 0, vec![]),
            job(5, 1, vec![image(7)]),
        ];
        proxy.serve_lanes(&mut Queue(queue.into())).unwrap();
        let mut seen = std::mem::take(&mut *seen.lock().unwrap());
        seen.sort();
        let got: Vec<_> = seen.iter().map(|(id, said, images)| (*id, said.as_str(), *images)).collect();
        assert!(matches!(got[..], [(1, "[5, 6]", Some(2)), (2, "an unlucky image", None), (3, _, None), (4, "[]", None), (5, "[7]", Some(1))]), "{got:?}");
        assert!(got[2].1.contains("placeholder"), "{got:?}");
        assert!(!proxy.is_poisoned());
        drop(proxy);
        worker.join().unwrap().unwrap();
    }

    #[test]
    fn a_cancelled_request_ends_within_two_steps_and_the_worker_serves_the_next_one() {
        const PROFILE: WorkerProfile = WorkerProfile {
            version: 1,
            worker_arg: "--test-batch-worker",
            long_name: "Test Direct batch",
            short_name: "TEST",
            environment: Environment::Inherited,
            dense_conversion: false,
            predicted_position: false,
        };
        let (parent, child) = UnixStream::pair().unwrap();
        let steps = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = steps.clone();
        let worker = std::thread::spawn(move || {
            let mut link = Link::new(child).unwrap();
            serve_on_link(PROFILE, &mut link, &mut Counting { quiet: 3, lane: None, steps: seen })
        });
        let mut link = Link::new(parent).unwrap();
        assert_eq!(link.code().unwrap(), READY);
        for _ in 0..6 {
            link.recv_u64().unwrap();
        }
        assert!(link.recv_prefix().unwrap().is_none());
        assert_eq!(link.recv_widths().unwrap(), None);
        assert_eq!(link.code().unwrap(), 0);
        let mut proxy = proxy_on(PROFILE, link, 1);
        let plain = |max_new| GenParams { max_new, ..Default::default() };
        let penal = |max_new| GenParams {
            logprobs: Some(crate::logprobs::LogprobTap::new(1)),
            ..plain(max_new)
        };
        // Uncancelled, plain and with rows picked by the parent.
        let mut got = Vec::new();
        let r = proxy.generate_cancellable(&[1, 2], &plain(4), None, &mut |t| got.push(t)).unwrap();
        assert_eq!((r.generated_tokens, r.stopped_by_cancel), (vec![4, 5, 6, 7], false));
        assert_eq!(got, vec![4, 5, 6, 7]);
        let r = proxy.generate_cancellable(&[1, 2], &penal(3), None, &mut |_| {}).unwrap();
        assert_eq!((r.generated_tokens, r.stopped_by_cancel), (vec![1, 1, 1], false));
        // The parent counts what the worker did, and a request that asks sees each step's drafts first.
        let (launches, shown) = (Arc::new(Mutex::new(vec![])), Arc::new(Mutex::new(vec![])));
        let (to, show) = (launches.clone(), shown.clone());
        proxy.live_profile().unwrap().set_launch_sink(Some(Box::new(move |ev| to.lock().unwrap().push(Launch::of(ev)))));
        let ghost = Some(crate::ghost::GhostTap::new(move |d| show.lock().unwrap().push(d.ids.clone())));
        proxy.spec.vocab = 8;
        proxy.drafter = Some(SpecInfo { method: "test", draft_k: vec![2], samples: true, tree: None, drafter_matrix: None });
        proxy.generate_cancellable(&[1, 2], &GenParams { ghost, ..plain(4) }, None, &mut |_| {}).unwrap();
        (proxy.drafter, proxy.spec.vocab) = (None, 4);
        proxy.live_profile().unwrap().set_launch_sink(None);
        let step = |drafted| Launch::Step { emitted: 1, drafted, accepted: drafted / 2 };
        let launches = std::mem::take(&mut *launches.lock().unwrap());
        assert_eq!(launches[..3], [1, 2, 2].map(|rows| Launch::Prompt { rows, cached: 1 }));
        assert!(matches!(launches[3], Launch::First { .. }));
        // (the last step has given its lane up)
        assert_eq!(launches[4..], [step(2), step(2), step(0)]);
        assert_eq!(*shown.lock().unwrap(), [vec![5, 2], vec![6, 2]]);
        // A request's readouts arrive in its own tap, numbered behind its earlier tokens.
        let tap = InsightTap::new();
        tap.set_base(10);
        let read = GenParams { insight: Some(tap.clone()), ..plain(4) };
        let r = proxy.generate_cancellable(&[1, 2], &read, None, &mut |_| {}).unwrap();
        assert_eq!(r.generated_tokens, vec![4, 5, 6, 7]);
        let got: Vec<_> = tap.drain().into_iter().map(|i| match i {
            Item::Probes(p) => (p.step, p.gen_from, p.values[0][0]),
            _ => panic!("probes"),
        }).collect();
        assert_eq!(got, vec![(0, 10, 10.0), (1, 11, 11.0), (2, 12, 12.0)]);
        // Cancelled before the prompt is read, and after a few tokens; both ways of picking.
        for p in [plain(1_000_000), penal(1_000_000)] {
            let stop = AtomicBool::new(true);
            let before = steps.load(Ordering::SeqCst);
            let r = proxy.generate_cancellable(&[1, 2], &p, Some(&stop), &mut |_| panic!("a token after the cancel")).unwrap();
            assert!(r.stopped_by_cancel && r.generated_tokens.is_empty());
            assert!(steps.load(Ordering::SeqCst) - before <= 3);
            let stop = AtomicBool::new(false);
            let mut n = 0;
            let r = proxy
                .generate_cancellable(&[1, 2], &p, Some(&stop), &mut |_| {
                    n += 1;
                    stop.store(n == 5, Ordering::Relaxed);
                })
                .unwrap();
            assert!(r.stopped_by_cancel && (5..=7).contains(&r.generated_tokens.len()), "{}", r.generated_tokens.len());
            assert!(!proxy.is_poisoned());
        }
        let r = proxy.generate_cancellable(&[1, 2], &plain(2), None, &mut |_| {}).unwrap();
        assert_eq!(r.generated_tokens, vec![4, 5]);
        drop(proxy);
        worker.join().unwrap().unwrap();
    }

    #[test]
    fn batch_wire_worker_loop_round_trip() -> io::Result<()> {
        const PROFILE: WorkerProfile = WorkerProfile {
            version: u64::from_le_bytes(*b"TESTDRW1"),
            worker_arg: "--test-batch-worker",
            long_name: "Test Direct batch",
            short_name: "TEST",
            environment: Environment::Inherited,
            dense_conversion: false,
            predicted_position: false,
        };
        let (parent_sock, child_sock) = UnixStream::pair()?;
        let ledger = [10, 20, 30, 40, 50];
        let handle = std::thread::spawn(move || {
            let mut link = Link::new(child_sock).unwrap();
            serve_on_link(PROFILE, &mut link, &mut FakeServer { ledger, clears: 0 })
        });

        let mut client = Link::new(parent_sock)?;
        assert_eq!(client.code()?, READY);
        let mut got_ledger = [0u64; 5];
        for slot in &mut got_ledger {
            *slot = client.recv_u64()?;
        }
        assert_eq!(got_ledger, ledger);
        assert_eq!(client.recv_u64()?, PROFILE.version);
        let reuse = PrefixStats::of_words(std::array::from_fn(|i| i as u64 + 1));
        assert_eq!(client.recv_prefix()?.map(|s| s.words()), Some(reuse.words()));
        assert_eq!(client.recv_widths()?, None);
        assert_eq!(client.code()?, 0);

        // Single-shot GENERATE round trip.
        client.tag(GENERATE)?;
        send_request(&mut client, &[4, 9], &GenParams { cache_prompt: true, ..Default::default() }, &[], &[])?;
        client.flush()?;
        assert_eq!(client.code()?, TOKEN);
        let tok = client.recv_i32()?;
        assert_eq!(tok, 10);
        assert_eq!(client.code()?, LAUNCH);
        assert!(matches!(client.recv_launch()?, Launch::First { .. }));
        assert_eq!(client.code()?, DONE);
        let mut report = client.recv_base_report(Some(vec![tok]))?;
        client.recv_acceptance(&mut report)?;
        client.recv_reuse(&mut report)?;
        assert_eq!((report.reused_tokens, report.prefix_common), (1, 2));
        assert_eq!(client.recv_prefix()?.map(|s| s.words()), Some(reuse.words()));
        assert!(client.recv_vision_report()?.is_none());
        assert_eq!(report.prompt_tokens, 2);
        assert_eq!(report.method, "fake-batch");

        // Lane session admit + cancel + end round trip.
        client.tag(LANE_SESSION_START)?;
        client.tag(LANE_STEP)?;
        client.send_u64(1)?;
        client.send_u64(1)?;
        send_request(&mut client, &[41], &GenParams { cache_prompt: false, ..Default::default() }, &[], &[])?;
        client.send_u64(1)?;
        client.send_u64(0)?;
        client.flush()?;
        assert_eq!(client.code()?, LANE_STEP_RESULT);
        assert_eq!(client.recv_u64()?, 1);
        assert_eq!(client.recv_u64()?, 1);
        assert_eq!(client.recv_i32()?, 42);
        assert_eq!([client.recv_u64()?, client.recv_u64()?, client.recv_u64()?], [0; 3], "drafts, readouts, and lanes without them");
        assert_eq!(client.recv_u64()?, 2);
        assert_eq!(client.recv_u64()?, 0);
        let mut cancelled = client.recv_base_report(None)?;
        client.recv_acceptance(&mut cancelled)?;
        client.recv_reuse(&mut cancelled)?;
        client.recv_prefix()?;
        assert!(client.recv_vision_report()?.is_none());
        assert!(cancelled.stopped_by_cancel);
        assert_eq!(client.recv_u64()?, 1);
        let mut completed = client.recv_base_report(None)?;
        client.recv_acceptance(&mut completed)?;
        client.recv_reuse(&mut completed)?;
        client.recv_prefix()?;
        assert!(client.recv_vision_report()?.is_none());
        assert_eq!(completed.reused_tokens, 0);
        assert_eq!(completed.generated_tokens, vec![42]);
        assert_eq!(client.recv_u64()?, 0, "no lane refused its request");

        client.tag(LANE_SESSION_END)?;
        client.flush()?;
        assert_eq!(client.code()?, DONE);

        client.tag(CLOSE)?;
        client.flush()?;
        handle.join().unwrap().unwrap();
        Ok(())
    }

    #[test]
    fn lane_session_routes_initial_and_live_steer_doses_per_lane() -> io::Result<()> {
        const PROFILE: WorkerProfile = WorkerProfile {
            version: u64::from_le_bytes(*b"STEERST1"),
            worker_arg: "--test-steer-worker",
            long_name: "Steer test",
            short_name: "Steer",
            environment: Environment::Inherited,
            predicted_position: false,
            dense_conversion: false,
        };
        struct RecordingServer {
            next: Vec<(usize, f32)>,
            live: Vec<(usize, f32)>,
        }
        impl LaneServer for RecordingServer {
            fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
            fn clear_all(&mut self) {}
            fn set_steer_dose_next(&mut self, lane: usize, dose: f32) -> Reply<()> {
                self.next.push((lane, dose));
                Ok(())
            }
            fn set_steer_dose_live(&mut self, lane: usize, dose: f32) -> Reply<()> {
                self.live.push((lane, dose));
                Ok(())
            }
            fn step_lanes(&mut self, _admits: Vec<BatchLaneAdmit>, _cancels: &[usize], _host: HostRows<'_>) -> Stepped {
                Ok(BatchLaneStepResult::default())
            }
        }
        let (a, b) = UnixStream::pair()?;
        let mut client = Link::new(a)?;
        let handle = std::thread::spawn(move || {
            let mut srv = RecordingServer { next: Vec::new(), live: Vec::new() };
            let mut link = Link::new(b).unwrap();
            serve_session(PROFILE, &mut link, &mut srv).unwrap();
            (srv.next, srv.live)
        });
        client.tag(STEER_DOSE)?;
        client.send_u64(0)?;
        client.send_f32(0.0)?;
        client.tag(STEER_DOSE)?;
        client.send_u64(1)?;
        client.send_f32(3.5)?;
        client.tag(LANE_STEP)?;
        client.send_u64(0)?;
        client.send_u64(0)?;
        client.flush()?;
        assert_eq!(client.code()?, LANE_STEP_RESULT);
        assert_eq!(client.recv_u64()?, 0); // tokens
        assert_eq!(client.recv_u64()?, 0); // drafted
        assert_eq!([client.recv_u64()?, client.recv_u64()?], [0; 2]); // readouts, and lanes without them
        assert_eq!(client.recv_u64()?, 0); // dones
        assert_eq!(client.recv_u64()?, 0); // refused

        client.tag(STEER_DOSE_LIVE)?;
        client.send_u64(0)?;
        client.send_f32(2.0)?;
        client.tag(LANE_SESSION_END)?;
        client.flush()?;
        assert_eq!(client.code()?, DONE);
        let (next, live) = handle.join().unwrap();
        assert_eq!(next, vec![(0, 0.0), (1, 3.5)]);
        assert_eq!(live, vec![(0, 2.0)]);
        Ok(())
    }

    fn test_steering(dir_sign: f32, alpha: f64) -> Arc<crate::steer::Steering> {
        use crate::steer::{self, Ask, Direction, Layer, Mode, RuleSpec, SteerPatch, Steering};
        let mut dir = vec![0.0f32; 128];
        dir[0] = dir_sign;
        let (weights, w_unit, quant_cos) = steer::quantise(&dir);
        let d = Direction {
            direction: dir,
            weights,
            w_unit,
            quant_cos,
            threshold: 0.5,
            mean_base: 0.0,
            std_base: 1.0,
            mean_target: 1.0,
        };
        let patch = SteerPatch {
            name: "test-patch".into(),
            title: "Test".into(),
            what: "unit test".into(),
            base_label: "base".into(),
            target_label: "target".into(),
            model: "test".into(),
            hidden: 128,
            x_base: 127,
            layers: vec![Layer { layer: 4, dir: d }],
            trigger: 0,
            prompt: vec![],
            rule: RuleSpec { alpha, release: 0.2, ramp: 0.0, hold: None },
            alpha_min: -4.0,
            alpha_max: 4.0,
        };
        let st = Arc::new(Steering::new(patch));
        st.set(&Ask { enabled: Some(true), mode: Some(Mode::Manual), alpha: Some(alpha) }).unwrap();
        st
    }

    /// Finding 1: a partial per-request `gaudium_steer` (enabled=true, mode=manual, alpha=None)
    /// pins the resolved dose on run 1 and keeps it through a resumed run (e.g. thinking-budget
    /// cut) even when the server's live alpha changes before run 2.
    #[test]
    fn partial_steer_ask_keeps_resolved_dose_across_resumed_runs() {
        use crate::steer::{Ask, Mode, Request};
        let st = test_steering(1.0, 1.0);
        let req = Request::new(Some(Ask {
            enabled: Some(true),
            mode: Some(Mode::Manual),
            alpha: None,
        }));
        let run1 = crate::engine::direct_steer::effective_manual_dose_for(&st, Some(&req)).unwrap();
        assert!((run1 - 1.0).abs() < 1e-4);
        // Live alpha changes to 2.0 before thinking-budget resume.
        st.set(&Ask { enabled: None, mode: None, alpha: Some(2.0) }).unwrap();
        let resumed = req.clone();
        let run2 = crate::engine::direct_steer::effective_manual_dose_for(&st, Some(&resumed)).unwrap();
        assert_eq!(run2.to_bits(), run1.to_bits(), "resumed run must keep pinned alpha=1.0, not live 2.0");
        // A request with no per-request ask still tracks live control.
        let live_req = Request::new(None);
        let live_dose = crate::engine::direct_steer::effective_manual_dose_for(&st, Some(&live_req)).unwrap();
        assert!((live_dose - 2.0).abs() < 1e-4);
    }

    /// Finding 2: a worker whose loaded steering patch digest disagrees with the parent's cached
    /// patch is rejected during READY handshake even when the HBM ledger matches.
    #[test]
    fn worker_ready_handshake_rejects_mismatched_steer_patch_digest() -> io::Result<()> {
        const PROFILE: WorkerProfile = WorkerProfile {
            version: u64::from_le_bytes(*b"STEERDG1"),
            worker_arg: "--test-digest-worker",
            long_name: "Steer digest test",
            short_name: "Steer",
            environment: Environment::Inherited,
            predicted_position: false,
            dense_conversion: false,
        };
        struct DigestServer(Option<[u64; 2]>);
        impl LaneServer for DigestServer {
            fn hbm_bytes(&self) -> [u64; 5] { [1, 2, 3, 4, 5] }
            fn clear_all(&mut self) {}
            fn steer_digest(&self) -> Option<[u64; 2]> { self.0 }
            fn step_lanes(&mut self, _: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
                Ok(BatchLaneStepResult::default())
            }
        }
        let parent_st = test_steering(1.0, 1.0);
        let other_st = test_steering(-1.0, 1.0);
        assert_ne!(
            crate::engine::direct_steer::patch_digest(&parent_st),
            crate::engine::direct_steer::patch_digest(&other_st),
        );
        for (worker_digest, expect_ok) in [
            (Some(crate::engine::direct_steer::patch_digest(&parent_st)), true),
            (Some(crate::engine::direct_steer::patch_digest(&other_st)), false),
            (None, false),
        ] {
            let (a, b) = UnixStream::pair()?;
            let handle = std::thread::spawn(move || {
                serve_on_link(PROFILE, &mut Link::new(b).unwrap(), &mut DigestServer(worker_digest))
            });
            let mut link = Link::new(a)?;
            assert_eq!(link.code()?, READY);
            for _ in 0..6 {
                let _ = link.recv_u64()?;
            }
            let _ = link.recv_prefix()?;
            assert_eq!(link.recv_widths()?, None);
            let got = crate::engine::direct_steer::read_worker_digest(&mut link, |l| l.code(), |l| l.recv_u64())?;
            let res = crate::engine::direct_steer::verify_worker_digest(Some(&parent_st), got);
            assert_eq!(res.is_ok(), expect_ok, "worker_digest={worker_digest:?} res={res:?}");
            link.tag(CLOSE)?;
            link.flush()?;
            handle.join().unwrap().unwrap();
        }
        Ok(())
    }

    /// Finding 3: if a steering dose reset fails on session clear (or cancel), `check_healthy`
    /// fails `LANE_SESSION_END` and terminates the worker rather than accepting another session.
    #[test]
    fn failed_dose_reset_on_clear_ends_worker_session() -> io::Result<()> {
        const PROFILE: WorkerProfile = WorkerProfile {
            version: u64::from_le_bytes(*b"STEERFL1"),
            worker_arg: "--test-fault-worker",
            long_name: "Steer fault test",
            short_name: "Steer",
            environment: Environment::Inherited,
            predicted_position: false,
            dense_conversion: false,
        };
        struct FaultingClear {
            fault: Option<String>,
        }
        impl LaneServer for FaultingClear {
            fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
            fn clear_all(&mut self) {
                self.fault = Some("simulated H2D dose reset failure".into());
            }
            fn check_healthy(&self) -> Reply<()> {
                if let Some(e) = &self.fault {
                    return Err(e.clone());
                }
                Ok(())
            }
            fn step_lanes(&mut self, _: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
                self.check_healthy()?;
                Ok(BatchLaneStepResult::default())
            }
        }
        let (a, b) = UnixStream::pair()?;
        let handle = std::thread::spawn(move || {
            let mut srv = FaultingClear { fault: None };
            serve_on_link(PROFILE, &mut Link::new(b).unwrap(), &mut srv)
        });
        let mut client = Link::new(a)?;
        assert_eq!(client.code()?, READY);
        for _ in 0..6 {
            let _ = client.recv_u64()?;
        }
        let _ = client.recv_prefix()?;
        assert_eq!(client.recv_widths()?, None);
        assert_eq!(client.code()?, 0);
        client.tag(LANE_SESSION_START)?;
        client.tag(LANE_SESSION_END)?;
        client.flush()?;
        assert_eq!(client.code()?, ERROR, "failed clear_all must return ERROR instead of DONE");
        let err = client.recv_text()?;
        assert!(err.contains("dose reset failure"), "{err}");
        // (no named harmless error: the card stays closed)
        let ended = handle.join().unwrap().unwrap_err();
        assert!(ended.to_string().contains("dose reset failure"), "{ended}");
        Ok(())
    }

    /// A step whose report is refused ends the worker behind its reason, not with an error of its own:
    /// whether the card may be used again is what the family finds behind the last step. Any other
    /// error of a step is the worker's too.
    #[test]
    fn a_refused_step_of_the_lanes_ends_the_worker_without_an_error() -> io::Result<()> {
        const PROFILE: WorkerProfile = WorkerProfile {
            version: u64::from_le_bytes(*b"REFUSED1"),
            worker_arg: "--test-refused-worker",
            long_name: "Refused step test",
            short_name: "Refused",
            environment: Environment::Inherited,
            predicted_position: false,
            dense_conversion: false,
        };
        const WHY: &str = "T128 step routing 34/606/76 expected stock=76";
        struct Refusing(Failed);
        impl LaneServer for Refusing {
            fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
            fn clear_all(&mut self) {}
            fn step_lanes(&mut self, _: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
                Err(self.0.clone())
            }
        }
        for failed in [Failed::step_refused(WHY), Failed::not_finite(false), WHY.into()] {
            let (a, b) = UnixStream::pair()?;
            let mut srv = Refusing(failed.clone());
            let handle = std::thread::spawn(move || serve_on_link(PROFILE, &mut Link::new(b).unwrap(), &mut srv));
            let mut client = Link::new(a)?;
            assert_eq!(client.code()?, READY);
            for _ in 0..6 {
                let _ = client.recv_u64()?;
            }
            let _ = client.recv_prefix()?;
            assert_eq!(client.recv_widths()?, None);
            assert_eq!(client.code()?, 0);
            client.tag(LANE_SESSION_START)?;
            client.tag(LANE_STEP)?;
            client.send_u64(0)?;
            client.send_u64(0)?;
            client.flush()?;
            assert_eq!((client.code()?, client.recv_text()?), (ERROR, failed.to_string()));
            assert_eq!(handle.join().unwrap(), failed.closed_as_usual().map_err(|e| e.to_string()));
        }
        Ok(())
    }

    /// Finding 5: on a steered, untapped batched server, a streamed request with
    /// `gaudium_insight=true` receives an explicit `unavailable` reason on its tap.
    #[test]
    fn steered_untapped_lanes_report_no_readout_reason_for_insight_requests() {
        const PROFILE: WorkerProfile = WorkerProfile {
            version: u64::from_le_bytes(*b"STEERIN1"),
            worker_arg: "--test-insight-worker",
            long_name: "Steer insight test",
            short_name: "Steer",
            environment: Environment::Inherited,
            predicted_position: false,
            dense_conversion: false,
        };
        struct OneTok;
        impl LaneServer for OneTok {
            fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
            fn clear_all(&mut self) {}
            fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
                let mut r = BatchLaneStepResult::default();
                for a in admits {
                    r.tokens.push((a.lane, 7));
                    r.dones.push((a.lane, GenReport { generated_tokens: vec![7], ..Default::default() }));
                }
                Ok(r)
            }
        }
        struct Once(Option<LaneJob>);
        impl LaneFeed for Once {
            fn head(&mut self, _idle: bool) -> FeedHead {
                if self.0.is_some() { FeedHead::Job { exclusive: false } } else { FeedHead::End }
            }
            fn take(&mut self) -> Option<LaneJob> { self.0.take() }
            fn lanes(&mut self, _: &[LaneView]) {}
        }
        let (parent, child) = UnixStream::pair().unwrap();
        let worker = std::thread::spawn(move || {
            serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut OneTok)
        });
        let mut link = Link::new(parent).unwrap();
        assert_eq!(link.code().unwrap(), READY);
        for _ in 0..6 {
            let _ = link.recv_u64().unwrap();
        }
        let _ = link.recv_prefix().unwrap();
        assert_eq!(link.recv_widths().unwrap(), None);
        assert_eq!(link.code().unwrap(), 0);
        let mut proxy = proxy_on(PROFILE, link, 2);
        proxy.tapped = false;
        proxy.steer = Some(test_steering(1.0, 1.0));
        let tap = InsightTap::new();
        let job = LaneJob {
            id: 1,
            prompt: vec![1, 2, 3],
            params: GenParams { insight: Some(tap.clone()), ..Default::default() },
            images: None,
            audio: None,
            cancel: Arc::default(),
            out: Box::new(|_| {}),
        };
        proxy.serve_lanes(&mut Once(Some(job))).unwrap();
        let why = tap.take_no_readout().expect("untapped steered lane must record a no_readout reason");
        assert!(why.contains("steering readouts"), "{why}");
        assert!(tap.take_no_readout().is_none(), "reason is delivered once");
        drop(proxy);
        worker.join().unwrap().unwrap();
    }

    /// Recheck Finding 1: on a 2-lane worker whose `clear_all()` wipes pending per-lane doses,
    /// calling `GenEngine::generate_cancellable` (both `GENERATE` and `HOST_GENERATE`) with a
    /// pinned nonzero `gaudium_steer` must preserve the pending dose across `clear_all()`.
    #[test]
    fn generate_cancellable_preserves_pinned_steer_dose_across_clear_all_on_two_lanes() {
        use crate::steer::{Ask, Mode, Request};
        const PROFILE: WorkerProfile = WorkerProfile {
            version: u64::from_le_bytes(*b"STEER1L1"),
            worker_arg: "--test-one-steer-worker",
            long_name: "Steer single-shot test",
            short_name: "Steer",
            environment: Environment::Inherited,
            predicted_position: false,
            dense_conversion: false,
        };
        struct ClearWipesNextDose {
            next_dose: [Option<f32>; 2],
            seen: Arc<Mutex<Vec<Option<f32>>>>,
        }
        impl LaneServer for ClearWipesNextDose {
            fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
            fn clear_all(&mut self) {
                self.next_dose = [None; 2];
            }
            fn set_steer_dose_next(&mut self, lane: usize, dose: f32) -> Reply<()> {
                self.next_dose[lane] = Some(dose);
                Ok(())
            }
            fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], mut host: HostRows<'_>) -> Stepped {
                let mut r = BatchLaneStepResult::default();
                for a in admits {
                    let dose = self.next_dose[a.lane].take();
                    self.seen.lock().unwrap().push(dose);
                    let tok = if host.mask != 0 {
                        let row: Vec<u8> = [0.0f32, 3.0, 1.0, 0.5]
                            .iter()
                            .flat_map(|&x| crate::fp8::f32_to_bf16_rne(x).to_le_bytes())
                            .collect();
                        host.pick_row(a.lane, 0, &row, 4, 4).unwrap().unwrap()
                    } else {
                        2
                    };
                    r.tokens.push((a.lane, tok));
                    r.dones.push((a.lane, GenReport { generated_tokens: vec![tok], ..Default::default() }));
                }
                Ok(r)
            }
        }
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_w = seen.clone();
        let (parent, child) = UnixStream::pair().unwrap();
        let worker = std::thread::spawn(move || {
            let mut srv = ClearWipesNextDose { next_dose: [None; 2], seen: seen_w };
            serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut srv)
        });
        let mut link = Link::new(parent).unwrap();
        assert_eq!(link.code().unwrap(), READY);
        for _ in 0..6 {
            let _ = link.recv_u64().unwrap();
        }
        let _ = link.recv_prefix().unwrap();
        let _ = link.recv_widths().unwrap();
        assert_eq!(link.code().unwrap(), 0);
        let mut proxy = proxy_on(PROFILE, link, 2);
        proxy.steer = Some(test_steering(1.0, 0.0));
        let ask = Ask { enabled: Some(true), mode: Some(Mode::Manual), alpha: Some(3.5) };
        // Path 1: GENERATE (greedy, card-picked).
        let p_greedy = GenParams { max_new: 1, steer: Some(Request::new(Some(ask.clone()))), ..Default::default() };
        proxy.generate_cancellable(&[1, 2], &p_greedy, None, &mut |_| {}).unwrap();
        // Path 2: HOST_GENERATE (logprobs -> host-picked).
        let p_host = GenParams {
            max_new: 1,
            logprobs: Some(crate::logprobs::LogprobTap::new(1)),
            steer: Some(Request::new(Some(ask))),
            ..Default::default()
        };
        proxy.generate_cancellable(&[1, 2], &p_host, None, &mut |_| {}).unwrap();
        drop(proxy);
        worker.join().unwrap().unwrap();
        let got = seen.lock().unwrap().clone();
        assert_eq!(got, vec![Some(3.5), Some(3.5)], "pending steer dose was wiped by clear_all in serve_one");
    }

    #[test]
    fn steer_auto_wire_round_trip_and_verdict_persists_across_runs() {
        use crate::steer::{Ask, Mode, Request};
        const PROFILE: WorkerProfile = WorkerProfile {
            version: u64::from_le_bytes(*b"AUTOST01"),
            worker_arg: "--test-auto-steer-worker",
            long_name: "AutoSteer test",
            short_name: "AutoSteer",
            environment: Environment::Inherited,
            predicted_position: false,
            dense_conversion: false,
        };
        struct AutoMock {
            seen: Arc<Mutex<Vec<String>>>,
            next_auto: [Option<(Option<usize>, usize)>; 2],
            next_dose: [Option<f32>; 2],
        }
        impl LaneServer for AutoMock {
            fn hbm_bytes(&self) -> [u64; 5] { [0; 5] }
            fn clear_all(&mut self) {
                self.next_auto = [None; 2];
                self.next_dose = [None; 2];
            }
            fn set_steer_dose_next(&mut self, lane: usize, dose: f32) -> Reply<()> {
                self.next_dose[lane] = Some(dose);
                self.next_auto[lane] = None;
                Ok(())
            }
            fn set_steer_auto_next(&mut self, lane: usize, reading: Option<usize>, verdict_row: usize) -> Reply<()> {
                self.next_auto[lane] = Some((reading, verdict_row));
                self.next_dose[lane] = None;
                Ok(())
            }
            fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], _: HostRows<'_>) -> Stepped {
                let mut r = BatchLaneStepResult::default();
                for a in admits {
                    if let Some((reading, vrow)) = self.next_auto[a.lane].take() {
                        self.seen.lock().unwrap().push(format!("auto:{reading:?}:{vrow}"));
                        r.steer_verdicts.push((a.lane, true));
                    } else if let Some(dose) = self.next_dose[a.lane].take() {
                        self.seen.lock().unwrap().push(format!("fixed:{dose:.2}"));
                    }
                    r.tokens.push((a.lane, 7));
                    r.dones.push((a.lane, GenReport { generated_tokens: vec![7], ..Default::default() }));
                }
                Ok(r)
            }
        }
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_w = seen.clone();
        let (parent, child) = UnixStream::pair().unwrap();
        let worker = std::thread::spawn(move || {
            let mut srv = AutoMock { seen: seen_w, next_auto: [None; 2], next_dose: [None; 2] };
            serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut srv)
        });
        let mut link = Link::new(parent).unwrap();
        assert_eq!(link.code().unwrap(), READY);
        for _ in 0..6 {
            let _ = link.recv_u64().unwrap();
        }
        let _ = link.recv_prefix().unwrap();
        let _ = link.recv_widths().unwrap();
        assert_eq!(link.code().unwrap(), 0);
        let mut proxy = proxy_on(PROFILE, link, 2);
        proxy.steer = Some(test_steering(1.0, 2.5));

        // Run 1: Mode::Auto sends STEER_AUTO(None, 3); worker returns STEER_VERDICT(0, true) which
        // calls req.set_verdict(true).
        let req = Request::new(Some(Ask { enabled: Some(true), mode: Some(Mode::Auto), alpha: None }));
        let p1 = GenParams { max_new: 1, steer: Some(req.clone()), ..Default::default() };
        proxy.generate_cancellable(&[10, 20, 30, 40], &p1, None, &mut |_| {}).unwrap();
        // Run 2 (simulated thinking-budget cut with the same steer::Request): MUST skip probing and
        // send STEER_DOSE(2.50) directly!
        let p2 = GenParams { max_new: 1, steer: Some(req), ..Default::default() };
        proxy.generate_cancellable(&[10, 20, 30, 40, 7], &p2, None, &mut |_| {}).unwrap();

        drop(proxy);
        worker.join().unwrap().unwrap();
        assert_eq!(
            *seen.lock().unwrap(),
            vec!["auto:None:3".to_string(), "fixed:2.50".to_string()],
            "first run must probe Mode::Auto and resumed run must reuse the armed verdict as fixed dose"
        );
    }
}

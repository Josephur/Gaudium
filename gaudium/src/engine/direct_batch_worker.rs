//! Shared subprocess proxy and worker loop for Direct-SCAL multi-lane batch servers.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use crate::{
    engine::{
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
type Teardown = Arc<Mutex<Option<String>>>;

// The batch worker link carries prompts, sampler settings, stop ids, draft
// widths and forced tokens, and the readouts of a `tapped` one-lane request.
// A load that does not draft (`drafts`) and other host callbacks refuse the
// request before a header is sent or a lane is occupied. Draft previews are the
// one-lane worker's alone.
// TODO(rusty-bends-overhaul): every admitted batch request decodes K=0 unless
// the load drafts, and has no steering, ghost draft or insight callback the
// worker would drop.
pub(crate) fn untransmitted(p: &GenParams, tapped: bool, drafts: bool) -> Option<&'static str> {
    if !drafts && (p.spec_k.is_some_and(|k| k != 0) || p.force_draft_k.is_some()) {
        Some("speculative decoding (only K=0)")
    } else if p.steer.is_some() || (p.ghost.is_some() && !drafts) || (p.insight.is_some() && !tapped) {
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

/// Why a batched lane refuses a request before it takes a lane: images or audio, an empty prompt, a
/// prompt that leaves no row for a reply, or a setting the link cannot carry. `widths`: the draft
/// widths the lanes are loaded with.
// TODO(rusty-bends-overhaul): an admitted request has no media and 1 <= prompt length < max_ctx.
pub(crate) fn lane_refusal(
    short: &str,
    has_media: bool,
    prompt_len: usize,
    max_ctx: u64,
    params: &GenParams,
    widths: &[u64],
) -> Option<String> {
    // Only the session of one lane reports a step's drafts to the parent.
    let preview = || params.ghost.as_ref().map(|_| "ghost drafts");
    if let Some(what) = untransmitted(params, false, !widths.is_empty()).or_else(preview) {
        Some(format!("batched {short} Direct does not support {what}"))
    } else if let Err(e) = request_widths(widths, params) {
        Some(e)
    } else if has_media || prompt_len == 0 || prompt_len as u64 >= max_ctx {
        Some(format!("invalid prompt, or images or audio, for batched {short} Direct"))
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
    /// Whether to apply `direct_owner::stock_environment` before `direct_owner::configure`.
    pub stock_environment: bool,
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
}

/// Model-specific batch server operations executed inside the worker subprocess.
pub(crate) trait LaneServer {
    fn hbm_bytes(&self) -> [u64; 5];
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
    /// Work for the time between two requests; it ends soon after `stop` says that one waits.
    fn idle(&mut self, _stop: &mut dyn FnMut() -> bool) -> Reply<()> {
        Ok(())
    }
    fn step_lanes(
        &mut self,
        admits: Vec<BatchLaneAdmit>,
        cancels: &[usize],
        host: HostRows<'_>,
    ) -> Reply<BatchLaneStepResult>;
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
    fn close(self) -> Reply<()>;
}

/// What a worker opens: the settings its parent sent, the H6 file, the lanes and the parent's
/// process where it holds the card's queue.
pub(crate) struct Opening<'a> {
    pub cfg: &'a EngineConfig,
    pub h6: &'a Path,
    pub lanes: u32,
    pub parent: Option<u32>,
}

/// Answers the parent with an open server until it has no more to ask.
pub(crate) type Serve<'a> = &'a mut dyn FnMut(&mut dyn LaneServer) -> Reply<()>;

fn open_serve_close<S: BatchLaneServer>(o: Opening<'_>, serve: Serve<'_>) -> Reply<()> {
    let mut srv = S::open_with_parent(o.cfg, o.h6, o.lanes, o.parent)?;
    let served = serve(&mut srv);
    let closed = srv.close();
    served?;
    closed.map_err(|e| format!("Direct batch close: {e}"))
}

use super::direct_batch_pick::{Control, HostRows, ROW};
use super::direct_audio::{AudioInput, Clip};
use super::direct_feed::{Feed, Launch};
use super::direct_image::ImageLimits;
use super::gemma4::audio::paired_runs;
use super::direct_wire::{bad, Link};
use super::lane_reuse::LaneHomes;
use super::rope::RopeScaling;
use super::qwen3::spec::readout::SpecInfo;
const HOST_GENERATE: u8 = 13;
const HOST_STEP: u8 = 14;
/// Behind each engine step of a one-request generation that did not end it. The parent answers
/// with [`GO`] or [`STOP`].
const STEPPED: u8 = 16;
/// One completed observatory record of the worker.
const OBSERVATION: u8 = 17;
/// A readout of a one-lane request: its step, the reply tokens it covers (first and count), then
/// the frame behind the tag of its kind.
const READOUT: u8 = 18;
const RADAR: u8 = 19;
const PROBES: u8 = 20;
/// Asks for the soft tokens of the last request's clips; the answer has the same tag.
const CLIP_ROWS: u8 = 21;
/// What the last step of a one-lane request did, behind its tokens.
const LAUNCH: u8 = 22;
/// The drafts a step verified, ahead of its tokens, for a request that shows them.
const DRAFTS: u8 = 23;
const GO: u8 = 0;
const STOP: u8 = 1;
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
    /// Whether the worker bound the shared taps.
    tapped: bool,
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
    /// Whether several lanes draft too.
    pub lanes_draft: bool,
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
    let Features { staged, taps: ask, vision, audio, drafter, lanes_draft } = features;
    if !profile.dense_conversion {
        super::fp8_graph::require_bf16(cfg, profile.long_name)?;
    }
    let lanes = cfg.lanes.max(1);
    if lanes > 1 && ask.is_some() {
        return Err(format!("{} runs its taps on one lane", profile.long_name));
    }
    if lanes > 1 && (vision.is_some() || audio.is_some()) {
        return Err(format!("{} takes images and audio on one lane", profile.long_name));
    }
    if lanes > 1 && drafter.is_some() && !lanes_draft {
        return Err(format!("{} drafts on one lane", profile.long_name));
    }
    let checkpoint = drafter.as_ref().map(|d| {
        let dir = cfg.spec.as_ref().and_then(super::qwen3::spec::SpecConfig::draft_model);
        dir.map(|dir| (dir, d.draft_k.clone())).ok_or_else(|| format!("{} drafts with a drafter checkpoint", profile.long_name))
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
    if profile.stock_environment {
        direct_owner::stock_environment(&mut cmd)?;
    }
    if let Some(root) = staged {
        direct_owner::profile_environment(&mut cmd, root);
    }
    let open = direct_owner::configure(&mut cmd, grant)?;
    let ple_bytes = if spec.family == crate::model_spec::ModelFamily::Qwen4Moe {
        crate::engine::qwen4_ple::direct_ple_requested_bytes(&cfg.model_dir, cfg.ple_tier)
    } else {
        0
    };
    let ple_fits = super::direct_host::tell(&mut cmd, cfg.host_cache.as_ref(), ple_bytes);
    let mut cfg_owned;
    let cfg = if ple_bytes > 0 && !ple_fits && cfg.ple_tier.unwrap_or_default().is_auto() {
        cfg_owned = cfg.clone();
        cfg_owned.ple_tier = "nvme".parse().ok();
        &cfg_owned
    } else {
        cfg
    };
    if cfg.load_stop.asked() {
        return Err(super::direct_load::STOPPED.into());
    }
    let child = cmd
        .arg(profile.worker_arg)
        .stdin(Stdio::from(OwnedFd::from(socket)))
        .stdout(Stdio::from(h6_file))
        .spawn()
        .map_err(|e| format!("spawn {} worker: {e}", profile.long_name))?;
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
        tapped: ask.is_some(),
        drafter,
        images: Images { limits: ImageLimits::new(profile.short_name, cfg, vision.as_ref()), spec: vision, next: Vec::new(), report: None },
        audio,
        clips: Vec::new(),
        feed: Feed::new(profile.long_name),
        teardown,
        broken: false,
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
        let (dir, save, limit, any_build) = crate::prompt_store::to_frame(cfg.prompt_store.as_ref());
        proxy.link.send_path(&dir)?;
        for word in [save, limit, any_build.into()] {
            proxy.link.send_u64(word)?;
        }
        let images = proxy.images.spec.is_some();
        proxy.link.send_u64(if images { cfg.vision_max_patches } else { 0 })?;
        proxy.link.send_u64(cfg.vision_max_tokens)?;
        proxy.link.send_u64(if proxy.audio.is_some() { cfg.audio_max_tokens } else { 0 })?;
        ask.unwrap_or_default().write(&mut proxy.link.write)?;
        proxy.link.send_drafter(checkpoint.as_ref().map(|(dir, ks)| (*dir, ks.as_slice())))?;
        if profile.dense_conversion {
            direct_owner::send_weight_files(&mut proxy.link, cfg, super::fp8_graph::WeightPrecision::resolved(&proxy.spec))?;
        }
        match cfg.ple_tier {
            Some(tier) => {
                proxy.link.tag(1)?;
                for word in tier.to_wire_words() {
                    proxy.link.send_u64(word)?;
                }
            }
            None => proxy.link.tag(0)?,
        }
        match cfg.ple_prefix_reserve {
            Some(bytes) => {
                proxy.link.tag(1)?;
                proxy.link.send_u64(bytes)?;
            }
            None => proxy.link.tag(0)?,
        }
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
        direct_owner::finish_child(&mut self.child, self.link.read.get_ref(), &self.teardown);
    }
}

fn publish_views(
    active: &[Option<LaneJob>],
    prompt_lens: &[u64],
    generated: &[u64],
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
                reused: 0,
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

fn fail_active(active: &mut [Option<LaneJob>], err: &str) {
    for slot in active.iter_mut() {
        if let Some(mut job) = slot.take() {
            (job.out)(LaneOut::Done(Box::new(LaneDone {
                report: Err(err.to_string()),
                vision: None,
                prefix: None,
                host_tier: None,
            })));
        }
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
    fn prefix_stats(&self) -> Option<PrefixStats> {
        self.prefix
    }
    fn is_poisoned(&self) -> bool {
        self.broken
    }
    fn live_profile(&self) -> Option<crate::live_report::ProfileHandle> {
        (self.lanes == 1).then(|| self.feed.handle())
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
        if clips.is_empty() {
            return Ok(());
        }
        let input = self.audio.as_ref().ok_or_else(|| format!("{} was loaded without audio input", self.profile.long_name))?;
        let clips = clips.into_iter().map(|c| input.clip(c)).collect::<Reply<Vec<Clip>>>()?;
        input.validate(&clips)?;
        self.clips = clips;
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
        if let Some(what) = untransmitted(p, self.tapped, self.drafter.is_some()) {
            return Err(format!("{} does not support {what}", self.profile.long_name));
        }
        // A width the load does not have is refused here: the worker takes only what it can run.
        request_widths(self.drafter.as_ref().map_or(&[], |d| &d.draft_k), p)?;
        // So is a prompt whose placeholder rows are not its media's: a user can type a placeholder.
        let rows = |n: usize| n as u64;
        let (of_images, of_clips): (Vec<u64>, Vec<u64>) = (images.iter().map(|i| rows(i.n_tokens())).collect(), clips.iter().map(|c| rows(c.tokens)).collect());
        paired_runs(prompt, &self.images.spec.as_ref().map_or([-1; 2], |s| s.pads()), self.audio.map(|a| a.pad), &of_images, &of_clips)?;
        let mut control = Control::new(p, prompt.len());
        let drafting = !request_widths(self.drafter.as_ref().map_or(&[], |d| &d.draft_k), p)?.is_empty();
        self.feed.begin(prompt.len(), self.profile.long_name, if drafting { "drafting" } else { "K=0" });
        let run = (|| -> io::Result<Reply<GenReport>> {
            self.link.tag(if control.is_some() {
                HOST_GENERATE
            } else {
                GENERATE
            })?;
            send_request(&mut self.link, prompt, p, &images, &clips)?;
            self.link.flush()?;
            let mut generated = Vec::new();
            let mut stopped = false;
            let mut readouts = Readouts::default();
            // Rows picked of a step whose tokens are still to come: a drafting step has several.
            // TODO(rusty-bends-overhaul): row i of a step is picked at output index generated + i.
            let mut picked = 0;
            loop {
                match self.link.code()? {
                    OBSERVATION => taps::read_observation(&mut self.link.read)?,
                    READOUT => {
                        let tap = p.insight.as_ref().ok_or_else(|| bad("unsolicited worker readout"))?;
                        tap.push(readouts.read(&mut self.link, tap.base(), generated.len())?);
                    }
                    LAUNCH => {
                        let launch = self.link.recv_launch()?;
                        self.feed.launch(launch, generated.len())?;
                    }
                    DRAFTS => {
                        let drafts = self.link.recv_drafts()?;
                        Feed::drafts(p, self.spec.vocab as usize, &generated, &drafts)?;
                    }
                    STEPPED => {
                        stopped |= cancel.is_some_and(|c| c.load(Ordering::Relaxed));
                        self.link.tag(if stopped { STOP } else { GO })?;
                        self.link.flush()?;
                    }
                    ROW => {
                        if self.link.recv_u64()? != 0 {
                            return Err(bad("invalid single lane"));
                        }
                        control
                            .as_mut()
                            .ok_or_else(|| bad("unsolicited host pick"))?
                            .answer(
                                &mut self.link,
                                p,
                                self.spec.vocab,
                                (prompt.len() + generated.len() + picked) as u64,
                                self.profile.predicted_position,
                            )?;
                        picked += 1;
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
                self.broken = true;
                unread(p);
                Err(e)
            }
            Err(e) => {
                self.broken = true;
                unread(p);
                Err(format!("{} worker link: {e}", self.profile.long_name))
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
        let mut mask = 0u64;
        let mut prompt_lens = vec![0u64; b];
        let mut generated = vec![0u64; b];
        let mut lane_steps = vec![LaneSteps::default(); b];
        // the drafts each lane verified and kept
        let mut drafts = vec![[0u64; 2]; b];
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
                let mut admit_indices = Vec::new();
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
                                        publish_views(&active, &prompt_lens, &generated, feed);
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
                            if let Some(err) = lane_refusal(
                                short,
                                job.has_images() || job.has_audio(),
                                job.prompt.len(),
                                self.max_ctx,
                                &job.params,
                                self.drafter.as_ref().map_or(&[], |d| &d.draft_k),
                            ) {
                                (job.out)(LaneOut::Done(Box::new(LaneDone {
                                    report: Err(err),
                                    vision: None,
                                    prefix: None,
                                    host_tier: None,
                                })));
                                continue;
                            }
                            // A conversation goes on in the lane that keeps its rows.
                            let free = |l: usize| active[l].is_none();
                            let home = if self.prefix.is_some() { self.homes.choose(&job.prompt, free) } else { (0..b).find(|&l| free(l)) };
                            let free_idx = home.ok_or("no lane is free")?;
                            self.homes.give(free_idx, &job.prompt);
                            (job.out)(LaneOut::Started {
                                lane: free_idx,
                                steps: true,
                            });
                            prompt_lens[free_idx] = job.prompt.len() as u64;
                            generated[free_idx] = 0;
                            lane_steps[free_idx] = LaneSteps::default();
                            drafts[free_idx] = [0; 2];
                            controls[free_idx] = Control::new(&job.params, job.prompt.len());
                            if controls[free_idx].is_some() {
                                mask |= 1u64 << free_idx;
                            }
                            active[free_idx] = Some(job);
                            admit_indices.push(free_idx);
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
                        publish_views(&active, &prompt_lens, &generated, feed);
                        return Ok(());
                    }
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                }
                if !admit_indices.is_empty() {
                    publish_views(&active, &prompt_lens, &generated, feed);
                }
                let send_res = (|| -> io::Result<()> {
                    if mask == 0 {
                        self.link.tag(LANE_STEP)?;
                    } else {
                        self.link.tag(HOST_STEP)?;
                        self.link.send_u64(mask)?;
                    }
                    self.link.send_u64(admit_indices.len() as u64)?;
                    for &idx in &admit_indices {
                        let job = active[idx].as_ref().unwrap();
                        self.link.send_u64(idx as u64)?;
                        send_request(&mut self.link, &job.prompt, &job.params, &[], &[])?;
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
                let code = loop {
                    let tag = self.link.code().map_err(|e| e.to_string())?;
                    if tag != ROW {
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
                    controls[lane]
                        .as_mut()
                        .ok_or("missing host picker")?
                        .answer(
                            &mut self.link,
                            &job.params,
                            self.spec.vocab,
                            prompt_lens[lane] + generated[lane] + picked[lane],
                            self.profile.predicted_position,
                        )
                        .map_err(|e| e.to_string())?;
                    picked[lane] += 1;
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
                            if let Some(mut job) = active.get_mut(idx).and_then(|s| s.take()) {
                                mask &= !(1u64 << idx);
                                let error = controls[idx].take().and_then(|c| c.error);
                                prompt_lens[idx] = 0;
                                generated[idx] = 0;
                                (job.out)(LaneOut::Done(Box::new(LaneDone {
                                    report: error.map_or(Ok(report), Err),
                                    vision: None,
                                    prefix: self.prefix,
                                    host_tier: None,
                                })));
                            }
                        }
                        if exclusive_active && active.iter().all(|s| s.is_none()) {
                            exclusive_active = false;
                        }
                        if n_toks > 0 || n_dones > 0 {
                            publish_views(&active, &prompt_lens, &generated, feed);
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
            self.broken = true;
            fail_active(&mut active, e);
            publish_views(&active, &prompt_lens, &generated, feed);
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

/// The worker's side: what its taps have published by now.
fn send_readouts(link: &mut Link, tap: Option<&InsightTap>) -> io::Result<()> {
    taps::write_observations(&mut link.write, OBSERVATION)?;
    for item in tap.map(InsightTap::drain).unwrap_or_default() {
        let (step, from, rows) = taps::extent_of(&item).ok_or_else(|| bad("unexpected Direct steering"))?;
        let offset = from.checked_sub(tap.map_or(0, InsightTap::base)).ok_or_else(|| bad("a readout before its reply"))?;
        link.tag(READOUT)?;
        for n in [step, offset, rows] {
            link.send_u64(n)?;
        }
        taps::write_items(&mut link.write, [item], true, |kind| match kind {
            taps::Kind::Radar => RADAR,
            taps::Kind::Probes => PROBES,
        })?;
    }
    Ok(())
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
    link.tag(u8::from(p.cache_prompt))?;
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
    params.cache_prompt = flag(link)?;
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
        let store = (PathBuf::from(link.recv_text()?), link.recv_u64()?, link.recv_u64()?, link.recv_u64()? != 0);
        let (patches, tokens) = (link.recv_u64()?, link.recv_u64()?);
        let audio_tokens = link.recv_u64()?;
        let ask = taps::Ask::read(&mut link.read)?;
        let drafter = link.recv_drafter()?;
        let mut cfg = EngineConfig::new(model_dir, kernels_dir);
        // This process runs the features its parent selected and no other.
        cfg.probes_file = ask.probes.clone();
        if ask != taps::Ask::default() {
            ask.configure();
        }
        // The family reads the kind of drafter off its checkpoint.
        cfg.spec = drafter.map(|(draft_model, draft_k)| super::qwen3::spec::SpecConfig { method: super::qwen3::spec::SpecMethod::Assistant { draft_model }, draft_k });
        cfg.max_ctx = max_ctx;
        cfg.rope_scaling = rope;
        cfg.lanes = lanes;
        cfg.prefix_slots = prefix_slots;
        (cfg.vision_max_patches, cfg.vision_max_tokens) = (patches, tokens);
        cfg.audio_max_tokens = audio_tokens;
        // What the parent planned and admitted: nothing else is parked here.
        cfg.park_told = Some(park);
        cfg.prompt_store = crate::prompt_store::from_frame(store);
        if profile.dense_conversion {
            direct_owner::recv_weight_files(link, &mut cfg)?;
        }
        cfg.ple_tier = match link.code()? {
            0 => None,
            1 => {
                let words = [link.recv_u64()?, link.recv_u64()?, link.recv_u64()?];
                Some(
                    super::qwen4_ple_tier::PleTier::from_wire_words(words)
                        .map_err(bad)?,
                )
            }
            _ => return Err(bad("invalid batch worker ple_tier flag")),
        };
        cfg.ple_prefix_reserve = match link.code()? {
            0 => None,
            1 => Some(link.recv_u64()?),
            _ => return Err(bad("invalid batch worker ple_prefix_reserve flag")),
        };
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
        ended => ended,
    }
}

fn serve_on_link(
    profile: WorkerProfile,
    link: &mut Link,
    srv: &mut dyn LaneServer,
) -> Reply<()> {
    let ledger = srv.hbm_bytes();
    let ready = (|| -> io::Result<()> {
        link.tag(READY)?;
        for n in ledger {
            link.send_u64(n)?;
        }
        link.send_u64(profile.version)?;
        link.send_prefix(srv.prefix_stats())?;
        link.flush()
    })();
    if let Err(e) = ready {
        return Err(format!(
            "{} Direct batch worker ready: {e}",
            profile.short_name
        ));
    }
    loop {
        srv.idle(&mut || link.waiting())?;
        let code = match link.code() {
            Ok(c) => c,
            Err(_) => break,
        };
        match code {
            CLOSE => break,
            LANE_SESSION_START => {
                if let Err(e) = serve_session(profile, link, srv) {
                    let _ = link.tag(ERROR);
                    let _ = link.send_text(&e);
                    let _ = link.flush();
                    break;
                }
            }
            GENERATE | HOST_GENERATE => {
                if let Err(e) = serve_one(link, srv, code == HOST_GENERATE) {
                    let _ = link.tag(ERROR);
                    let _ = link.send_text(&e);
                    let _ = link.flush();
                    break;
                }
            }
            CLIP_ROWS => {
                let rows = srv.clip_rows();
                let sent = link.tag(CLIP_ROWS).and_then(|_| link.send_u64(rows.len() as u64)).and_then(|_| link.send_bf16(&rows)).and_then(|_| link.flush());
                if sent.is_err() {
                    break;
                }
            }
            _ => {
                return Err(format!(
                    "unexpected {} Direct batch worker frame",
                    profile.short_name
                ));
            }
        }
    }
    Ok(())
}

fn serve_session(
    profile: WorkerProfile,
    link: &mut Link,
    srv: &mut dyn LaneServer,
) -> Reply<()> {
    loop {
        match link.code().map_err(|e| e.to_string())? {
            LANE_SESSION_END => {
                srv.clear_all();
                link.tag(DONE)
                    .and_then(|_| link.flush())
                    .map_err(|e| e.to_string())?;
                return Ok(());
            }
            code @ (LANE_STEP | HOST_STEP) => {
                let mask = if code == HOST_STEP {
                    link.recv_u64().map_err(|e| e.to_string())?
                } else {
                    0
                };
                let n_admits = link.recv_u64().map_err(|e| e.to_string())? as usize;
                let mut admits = Vec::with_capacity(n_admits);
                for _ in 0..n_admits {
                    let lane = link.recv_u64().map_err(|e| e.to_string())? as usize;
                    admits.push(recv_request(link, lane, srv).map_err(|e| e.to_string())?);
                }
                let n_cancels = link.recv_u64().map_err(|e| e.to_string())? as usize;
                let mut cancels = Vec::with_capacity(n_cancels);
                for _ in 0..n_cancels {
                    cancels.push(link.recv_u64().map_err(|e| e.to_string())? as usize);
                }
                let step = srv.step_lanes(
                    admits,
                    &cancels,
                    HostRows {
                        mask,
                        link: Some(link),
                    },
                )?;
                let send = (|| -> io::Result<()> {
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
                    link.send_u64(step.dones.len() as u64)?;
                    for (lane, report) in &step.dones {
                        link.send_u64(*lane as u64)?;
                        link.send_base_report(report, true)?;
                        link.send_acceptance(report)?;
                        link.send_reuse(report)?;
                        link.send_prefix(srv.prefix_stats_of(*lane))?;
                    }
                    link.flush()
                })();
                send.map_err(|e| e.to_string())?;
            }
            CLOSE => {
                srv.clear_all();
                return Ok(());
            }
            _ => {
                return Err(format!(
                    "unexpected frame in {} batch session",
                    profile.short_name
                ))
            }
        }
    }
}

/// Reads the parent's answers to all but `keep` of the `owed` steps. Returns whether one of them
/// stops the request.
// TODO(rusty-bends-overhaul): every STEPPED frame is answered once and every answer is read
// before the next request, so no answer is ever taken for a pick or a command.
fn answers(link: &mut Link, owed: &mut u32, keep: u32) -> Reply<bool> {
    let mut stop = false;
    while *owed > keep {
        match link.code().map_err(|e| e.to_string())? {
            GO => {}
            STOP => stop = true,
            _ => return Err("unexpected answer to a Direct step".into()),
        }
        *owed -= 1;
    }
    Ok(stop)
}

fn serve_one(link: &mut Link, srv: &mut dyn LaneServer, host: bool) -> Reply<()> {
    let first = recv_request(link, 0, srv).map_err(|e| e.to_string())?;
    let (tap, shows) = (first.params.insight.clone(), first.params.ghost.is_some());
    let (started, mut begun, mut read) = (Instant::now(), false, None);
    srv.clear_all();
    let mut admits = vec![first];
    let (mut owed, ahead, mut stop) = (0u32, if host { 0 } else { AHEAD }, false);
    loop {
        stop |= answers(link, &mut owed, ahead)?;
        let step = srv.step_lanes(
            std::mem::take(&mut admits),
            if stop { &[0] } else { &[] },
            HostRows {
                mask: u64::from(host),
                link: Some(link),
            },
        )?;
        let drafts = srv.take_drafts();
        if shows && !drafts.is_empty() {
            link.tag(DRAFTS).and_then(|_| link.send_drafts(&drafts)).map_err(|e| e.to_string())?;
        }
        for &(_, tok) in &step.tokens {
            link.tag(TOKEN)
                .and_then(|_| link.send_i32(tok))
                .map_err(|e| e.to_string())?;
        }
        // TODO(rusty-bends-overhaul): every token is behind exactly one launch that counts it.
        let launch = match (step.tokens.len(), begun) {
            (0, _) => srv.prompt_rows().filter(|_| !begun).filter(|&r| read.replace(r) != Some(r)).map(|[rows, cached]| Launch::Prompt { rows, cached }),
            (_, false) => Some(Launch::First { ttft_ms: started.elapsed().as_secs_f64() * 1e3 }),
            (_, true) => Some(Launch::step(&drafts, &step.tokens)),
        };
        begun |= !step.tokens.is_empty();
        if let Some(launch) = launch {
            link.tag(LAUNCH).and_then(|_| link.send_launch(launch)).map_err(|e| e.to_string())?;
        }
        send_readouts(link, tap.as_ref()).map_err(|e| format!("Direct worker readouts: {e}"))?;
        if let Some((_, report)) = step.dones.into_iter().next() {
            link.tag(DONE)
                .and_then(|_| link.send_base_report(&report, false))
                .and_then(|_| link.send_acceptance(&report))
                .and_then(|_| link.send_reuse(&report))
                .and_then(|_| link.send_prefix(srv.prefix_stats()))
                .and_then(|_| link.send_vision_report(srv.vision_report().as_ref()))
                .and_then(|_| link.flush())
                .map_err(|e| e.to_string())?;
            return answers(link, &mut owed, 0).map(drop);
        }
        link.tag(STEPPED).and_then(|_| link.flush()).map_err(|e| e.to_string())?;
        owed += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_requests_refuse_what_the_link_cannot_carry() {
        let plain = || GenParams { max_new: 1, ..Default::default() };
        assert_eq!(untransmitted(&plain(), true, false), None);
        assert_eq!(untransmitted(&GenParams { spec_k: Some(0), ..plain() }, false, false), None);
        // A drafting load takes a pinned width, and nothing else more.
        let pinned = GenParams { spec_k: Some(3), ..plain() };
        assert_eq!(untransmitted(&pinned, false, true), None);
        assert!(untransmitted(&GenParams { steer: Some(crate::steer::Request::new(None)), ..plain() }, false, true).is_some());
        for p in [
            GenParams { spec_k: Some(1), ..plain() },
            GenParams { force_draft_k: Some(0), ..plain() },
            GenParams { steer: Some(crate::steer::Request::new(None)), ..plain() },
            GenParams { ghost: Some(crate::ghost::GhostTap::new(|_| {})), ..plain() },
        ] {
            assert!(untransmitted(&p, true, false).is_some());
        }
        // Readouts only from a worker that bound the taps.
        let read = GenParams { insight: Some(InsightTap::new()), ..plain() };
        assert!(untransmitted(&read, false, false).is_some());
        assert_eq!(untransmitted(&read, true, false), None);
    }

    #[test]
    fn lanes_refuse_images_and_prompts_without_room_but_take_long_prompts() {
        let p = GenParams { max_new: 1, ..Default::default() };
        let refuse = |images, len, ctx| lane_refusal("MG", images, len, ctx, &p, &[]);
        assert!(refuse(true, 10, 32_768).is_some_and(|e| e.contains("images or audio")));
        assert!(refuse(false, 0, 32_768).is_some());
        assert!(refuse(false, 32_768, 32_768).is_some());
        assert_eq!(refuse(false, 32_767, 32_768), None);
        assert_eq!(refuse(false, 131_071, 131_072), None);
        let spec = GenParams { spec_k: Some(2), ..p.clone() };
        assert!(lane_refusal("MG", false, 10, 4096, &spec, &[]).is_some_and(|e| e.contains("K=0")));
        // Lanes that draft show no previews either.
        let shown = GenParams { ghost: Some(crate::ghost::GhostTap::new(|_| ())), ..p.clone() };
        for widths in [&[][..], &[7]] {
            assert!(lane_refusal("Qwen4", false, 10, 4096, &shown, widths).is_some_and(|e| e.contains("ghost drafts")));
            assert_eq!(lane_refusal("Qwen4", false, 10, 4096, &p, widths), None);
        }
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
        ) -> Reply<BatchLaneStepResult> {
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

        fn close(self) -> Reply<()> {
            Err(format!("closed after {}", self.clears))
        }
    }

    /// A server is closed however serving it ended, and the first failure is the one reported.
    #[test]
    fn an_open_server_is_always_closed() {
        let cfg = EngineConfig::new("m".into(), "k".into());
        let run = |end: Reply<()>| {
            let o = Opening { cfg: &cfg, h6: Path::new("h6"), lanes: 3, parent: None };
            open_serve_close::<FakeServer>(o, &mut |srv| {
                assert_eq!(srv.hbm_bytes(), [3; 5]);
                srv.clear_all();
                end.clone()
            })
        };
        assert_eq!(run(Ok(())).unwrap_err(), "Direct batch close: closed after 1");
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

        fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, cancels: &[usize], mut host: HostRows<'_>) -> Reply<BatchLaneStepResult> {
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
            tapped: true,
            drafter: None,
            images: Images { spec: None, limits: ImageLimits::new("TEST", &EngineConfig::new("m".into(), "k".into()), None), next: vec![], report: None },
            audio: None,
            clips: vec![],
            feed: Feed::new("test"),
            teardown: Teardown::default(),
            broken: false,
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
            stock_environment: false,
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

    /// Lanes that draft have several tokens a step: the parent picks each of their rows at its own
    /// place in the reply, and counts what was drafted and kept.
    #[test]
    fn a_step_of_a_drafting_lane_picks_several_rows_and_reports_its_drafts() {
        const PROFILE: WorkerProfile = WorkerProfile {
            version: 1,
            worker_arg: "--test-batch-worker",
            long_name: "Test Direct batch",
            short_name: "TEST",
            stock_environment: false,
            dense_conversion: false,
            predicted_position: false,
        };
        /// Three rows a step, each picked by the parent.
        struct Three;
        impl LaneServer for Three {
            fn hbm_bytes(&self) -> [u64; 5] {
                [0; 5]
            }
            fn clear_all(&mut self) {}
            fn step_lanes(&mut self, admits: Vec<BatchLaneAdmit>, _: &[usize], mut host: HostRows<'_>) -> Reply<BatchLaneStepResult> {
                assert_eq!(admits[0].params.spec_k, Some(3));
                let row: Vec<u8> = [0.0f32, 2.0, 1.9, 1.8].iter().flat_map(|&x| crate::fp8::f32_to_bf16_rne(x).to_le_bytes()).collect();
                let picks: Vec<i32> = (0..3).map(|_| host.pick_row(1, 0, &row, 4, 4).unwrap().unwrap()).collect();
                let tokens = picks.iter().map(|&t| (1, t)).collect();
                let report = GenReport { generated_tokens: picks, drafted: 3, draft_accepted: 2, ..Default::default() };
                Ok(BatchLaneStepResult { tokens, dones: vec![(1, report)], drafted: vec![(1, 3)] })
            }
        }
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
        let (parent, child) = UnixStream::pair().unwrap();
        let worker = std::thread::spawn(move || serve_on_link(PROFILE, &mut Link::new(child).unwrap(), &mut Three));
        let mut link = Link::new(parent).unwrap();
        assert_eq!(link.code().unwrap(), READY);
        (0..6).for_each(|_| drop(link.recv_u64().unwrap()));
        link.recv_prefix().unwrap();
        let mut proxy = proxy_on(PROFILE, link, 2);
        // (lane 0 keeps another conversation, so this one takes lane 1)
        proxy.homes.give(0, &[9; 600]);
        proxy.prefix = Some(PrefixStats::of_words(std::array::from_fn(|i| i as u64 + 1)));
        proxy.drafter = Some(SpecInfo { method: "dflash2", draft_k: vec![1, 3, 7], samples: true, tree: None, drafter_matrix: None });
        let events = Arc::new(Mutex::new(Vec::new()));
        let mut ask = |k: u64| {
            let seen = events.clone();
            let out = Box::new(move |ev| {
                seen.lock().unwrap().push(match ev {
                    LaneOut::Started { lane, .. } => format!("lane {lane}"),
                    LaneOut::Token(t) => format!("token {t}"),
                    LaneOut::Step { emitted, drafted, accepted } => format!("step {emitted} {drafted} {accepted}"),
                    LaneOut::Done(d) => d.report.map_or_else(|e| e, |r| format!("done {:?}", r.generated_tokens)),
                    LaneOut::PromptCached(n) => format!("cached {n}"),
                });
            });
            // (a repetition penalty: the pick of a row depends on the rows before it)
            let penalties = crate::sampler_penalty::Penalties { presence: 0.15, ..crate::sampler_penalty::Penalties::for_vocab(4) };
            let params = GenParams { spec_k: Some(k), penalties, temperature: 0.0, ..Default::default() };
            let job = LaneJob { id: 1, prompt: vec![0; 700], params, images: None, audio: None, cancel: Arc::default(), out };
            proxy.serve_lanes(&mut Once(Some(job))).unwrap();
            std::mem::take(&mut *events.lock().unwrap())
        };
        assert_eq!(ask(3), ["lane 1", "token 1", "token 2", "token 1", "step 2 3 2", "done [1, 2, 1]"]);
        // A width that is not loaded is refused before the lane is taken.
        assert!(matches!(&ask(2)[..], [e] if e.contains("draft width 2")));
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
            stock_environment: false,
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
            stock_environment: false,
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
        assert_eq!(client.recv_u64()?, 0);
        assert_eq!(client.recv_u64()?, 2);
        assert_eq!(client.recv_u64()?, 0);
        let mut cancelled = client.recv_base_report(None)?;
        client.recv_acceptance(&mut cancelled)?;
        client.recv_reuse(&mut cancelled)?;
        client.recv_prefix()?;
        assert!(cancelled.stopped_by_cancel);
        assert_eq!(client.recv_u64()?, 1);
        let mut completed = client.recv_base_report(None)?;
        client.recv_acceptance(&mut completed)?;
        client.recv_reuse(&mut completed)?;
        client.recv_prefix()?;
        assert_eq!(completed.reused_tokens, 0);
        assert_eq!(completed.generated_tokens, vec![42]);

        client.tag(LANE_SESSION_END)?;
        client.flush()?;
        assert_eq!(client.code()?, DONE);

        client.tag(CLOSE)?;
        client.flush()?;
        handle.join().unwrap().unwrap();
        Ok(())
    }
}

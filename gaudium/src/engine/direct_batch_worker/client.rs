//! The parent's side: the proxy that starts a worker, hands it requests and the steps of the lanes, and is the engine of the server.

use super::*;

pub(super) struct Proxy {
    pub(super) profile: WorkerProfile,
    pub(super) link: Link,
    pub(super) child: crate::engine::direct_left::Launched,
    pub(super) spec: ModelSpec,
    pub(super) max_ctx: u64,
    pub(super) lanes: usize,
    pub(super) ledger: [u64; 5],
    pub(super) prefix: Option<PrefixStats>,
    /// Which lane keeps which conversation. The server ends a lane session whenever no request is
    /// left, and the lanes keep their rows, so this outlives the sessions.
    pub(super) homes: LaneHomes,
    /// The lane that reads the next request ahead.
    pub(super) ahead: Option<usize>,
    /// Whether the worker bound the shared taps.
    pub(super) tapped: bool,
    /// Whether this connection was opened with decode tap capture enabled (decided once at start).
    pub(super) capture: bool,
    /// Active steering control when `--steer` was loaded for this model.
    pub(super) steer: Option<Arc<crate::steer::Steering>>,
    /// The drafter it loaded.
    pub(super) drafter: Option<SpecInfo>,
    pub(super) images: Images,
    /// The audio input, and the clips of the next request.
    pub(super) audio: Option<AudioInput>,
    pub(super) clips: Vec<Clip>,
    /// The live numbers of a one-lane load. (A lane session reports its lanes itself.)
    pub(super) feed: Feed,
    pub(super) teardown: Teardown,
    pub(super) broken: bool,
    pub(super) repeats: Repeats,
    /// The worker's own copy of its images. (The session needs the folder until it has closed, and
    /// `drop` waits for the worker before the fields go.)
    pub(super) _copy: Option<super::super::qwen4::direct::nic_profile::Wide>,
}

/// The parent's side of image input.
pub(super) struct Images {
    pub(super) spec: Option<VisionSpec>,
    pub(super) limits: ImageLimits,
    /// The images of the next request, and what the encoder did for the last one's.
    pub(super) next: Vec<PreparedImage>,
    pub(super) report: Option<VisionReport>,
}

/// What a family's worker does beyond text requests.
#[derive(Default)]
pub(crate) struct Features<'a> {
    /// The staged NIC profile the worker opens through.
    pub staged: Option<&'a Path>,
    /// The bytes for commands beyond the common ones that its load was planned with
    /// (`direct_owner::CommandArea::WIDE`): the worker then opens through a copy of that profile.
    pub more_commands: u64,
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
// TODO(proof #1217): options the batch worker wire does not carry (including
// `--profile-steps`) are refused before calibration or worker startup.
pub(crate) fn text_only(cfg: &EngineConfig, what: &str) -> Reply<()> {
    use crate::decisions::IkMoeForm::{IkMoeAuto, IkMoeRouted};
    if !cfg.step.profile.is_empty() {
        return Err(format!("{what} does not support --profile-steps"));
    }
    if cfg.spec.is_some() || cfg.embed_mode || cfg.vision_max_patches != 0
        || cfg.audio_max_tokens != 0 || cfg.weight_patch.is_some() || !cfg.live_patches.is_empty()
        || cfg.steer_file.is_some() || cfg.moe_cache_mb != 0 || cfg.moe_cache_host_mb != 0
        || cfg.ple_tier.is_some() || !matches!(cfg.moe_form, IkMoeAuto | IkMoeRouted)
    {
        return Err(format!("{what} requires text-only K=0 without patches, steering, expert caching, dense expert layout or PLE tiering"));
    }
    Ok(())
}

/// Refuses what the worker of several lanes cannot be told ([`text_only`]), for an owner that admits its
/// drafter, images and formats itself. The lanes convert weights to FP8, beside a BF16 K/V and head.
/// `ple`: the model has a per-layer table, which stays off the card; `steer`: its lanes steer.
// TODO(proof #1217): an option the worker is not told is refused before the worker starts.
pub(crate) fn lanes_options(cfg: &EngineConfig, ple: bool, steer: bool) -> Reply<()> {
    super::super::fp8_graph::require_bf16_or_converted(cfg, "Direct batch")?;
    if ple && cfg.ple_tier.is_some_and(|t| t.requests_hbm()) {
        return Err("--ple-tier HBM placement is not supported on Direct Qwen4 (use auto, ram, ram:<size>,nvme or nvme)".into());
    }
    let ple_tier = cfg.ple_tier.filter(|_| !ple);
    let steer_file = cfg.steer_file.clone().filter(|_| !steer);
    text_only(&EngineConfig { ple_tier, steer_file, ..cfg.clone() }, "Direct batch")
}

/// Starts a worker with `features`.
/// Writes the parent-to-child open frame for a Direct batch worker.
#[allow(clippy::too_many_arguments)]
pub(super) fn send_open_frame(
    link: &mut Link,
    profile: WorkerProfile,
    open: u8,
    cfg: &EngineConfig,
    lanes: u64,
    images: bool,
    audio: bool,
    ask: Option<&taps::Ask>,
    checkpoint: Option<&(&Path, Vec<u64>)>,
    spec: &ModelSpec,
) -> io::Result<()> {
    link.tag(open)?;
    link.send_u64(profile.version)?;
    link.send_path(&cfg.model_dir)?;
    link.send_path(&cfg.kernels_dir)?;
    link.send_u64(cfg.max_ctx)?;
    for word in cfg.rope_scaling.words() {
        link.send_u64(word)?;
    }
    link.send_u64(lanes)?;
    // The kept and the parked prompt positions the plan holds: a family that keeps none
    // plans none and ignores them.
    link.send_u64(cfg.prefix_slots)?;
    let (park, park_rows) = cfg.park_told.unwrap_or((0, 0));
    link.send_u64(park)?;
    link.send_u64(park_rows)?;
    let (dir, save, limit, bits) = crate::prompt_store::to_frame(cfg.prompt_store.as_ref());
    link.send_path(&dir)?;
    for word in [save, limit, bits.into()] {
        link.send_u64(word)?;
    }
    link.send_u64(if images { cfg.vision_max_patches } else { 0 })?;
    link.send_u64(cfg.vision_max_tokens)?;
    link.tag((cfg.vision_device == VisDevice::VisHost).into())?;
    link.send_u64(cfg.vision_host_budget_bytes)?;
    link.send_u64(if audio { cfg.audio_max_tokens } else { 0 })?;
    match ask {
        Some(a) => a.write(&mut link.write)?,
        None => taps::Ask::default().write(&mut link.write)?,
    }
    link.send_drafter(
        checkpoint.map(|(dir, ks)| (cfg.spec.as_ref().map_or("", |s| s.method_name()), *dir, ks.as_slice())),
        cfg.step.draft_fp8,
        cfg.step.draft_fp8_act.as_deref(),
    )?;
    link.send_path(cfg.draft_beside.as_deref().unwrap_or(Path::new("")))?;
    if profile.dense_conversion {
        direct_owner::send_weight_files(
            link,
            cfg,
            super::super::fp8_graph::WeightPrecision::resolved(spec),
            super::super::kv_word(spec),
        )?;
    }
    super::super::qwen4_ple_tier::PleTier::write_worker_cfg(
        link,
        cfg.ple_tier,
        cfg.ple_prefix_reserve,
        |l, b| l.tag(b),
        |l, n| l.send_u64(n),
    )?;
    super::super::direct_steer::write_worker_source(link, cfg.steer_file.as_ref(), |l, s| l.send_text(s))?;
    link.send_u64(cfg.hbm_limit_bytes.unwrap_or(0))?;
    link.flush()
}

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
    crate::engine::direct_hbm::check_single_worker_placement(cfg)?;
    let Features { staged, more_commands, taps: ask, vision, audio, drafter, lanes_taps, lanes_draft, lanes_media } = features;
    if !profile.dense_conversion {
        super::super::fp8_graph::require_bf16(cfg, profile.long_name)?;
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
        let inside = spec.is_some_and(|s| matches!(s.method, super::super::qwen3::spec::SpecMethod::Mtp { .. }));
        // (a drafter that lies in the model's own folder goes by that folder)
        let dir = spec.and_then(super::super::qwen3::spec::SpecConfig::draft_model).or(inside.then_some(&*cfg.model_dir));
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
    let mut link = Link::new(parent).map_err(|e| e.to_string())?;
    let mut cmd = super::super::multi_card::seat::program(cfg)?;
    let mut copy = match profile.environment {
        Environment::Inherited => None,
        Environment::Stock => direct_owner::stock_environment(&mut cmd).map(|()| None)?,
        Environment::Routed => direct_owner::routed_environment(&mut cmd, lanes as usize)?,
    };
    match staged {
        Some(root) if more_commands > 0 => copy = Some(direct_owner::widen(&mut cmd, root, false)?),
        Some(root) => direct_owner::profile_environment(&mut cmd, root),
        None if more_commands > 0 => return Err("more room for commands without a staged profile".into()),
        None => {}
    }
    let open = direct_owner::configure(&mut cmd, grant)?;
    let cfg_cow = super::super::qwen4_ple::tell_worker_ple(
        &mut cmd,
        cfg,
        spec.family == crate::model_spec::ModelFamily::Qwen4Moe,
    );
    let cfg: &EngineConfig = &cfg_cow;
    if cfg.load_stop.asked() {
        return Err(super::super::direct_load::STOPPED.into());
    }
    let steer = cfg.steer_file.as_ref().map(crate::steer::load).transpose()?;
    let child = cmd
        .arg(profile.worker_arg)
        .stdin(Stdio::from(OwnedFd::from(socket)))
        .stdout(Stdio::from(h6_file))
        .spawn()
        .map_err(|e| format!("spawn {} worker: {e}", profile.long_name))?;
    let child = super::super::direct_left::started(child, std::os::fd::AsFd::as_fd(&**link.read.get_ref()));
    link.watch_peer(&child);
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
        tapped: ask.as_ref().is_some_and(|ask| ask.capture.is_none() || ask.has_readers()),
        capture: ask.as_ref().is_some_and(|ask| ask.capture.is_some()),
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
        send_open_frame(
            &mut proxy.link,
            profile,
            open,
            cfg,
            lanes,
            proxy.images.spec.is_some(),
            proxy.audio.is_some(),
            ask.as_ref(),
            checkpoint.as_ref(),
            &proxy.spec,
        )?;
        direct_owner::await_start(&mut proxy.child, proxy.link.read.get_ref(), &cfg.load_stop);
        match proxy.link.code()? {
            READY => {
                for n in &mut proxy.ledger {
                    *n = proxy.link.recv_u64()?;
                }
                let got_version = proxy.link.recv_u64()?;
                if let Err(why) = check_wire_version(profile, got_version) {
                    return Ok(Err(why));
                }
                proxy.prefix = proxy.link.recv_prefix()?;
                proxy.drafter = announced(proxy.drafter.take(), proxy.link.recv_widths()?);
                let worker_digest = super::super::direct_steer::read_worker_digest(
                    &mut proxy.link,
                    |l| l.code(),
                    |l| l.recv_u64(),
                )?;
                if let Err(e) = super::super::direct_steer::verify_worker_digest(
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
        Ok(Ok(())) if cfg.load_stop.asked() => Err(super::super::direct_load::STOPPED.into()),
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

pub(super) fn publish_views(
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
pub(super) fn end_job(job: &mut LaneJob, report: Reply<GenReport>, vision: Option<VisionReport>, prefix: Option<PrefixStats>) {
    (job.out)(LaneOut::Done(Box::new(LaneDone { report, vision, prefix, host_tier: None })));
}

pub(super) fn fail_active(active: &mut [Option<LaneJob>], err: &str) {
    for (lane, slot) in active.iter_mut().enumerate() {
        let Some(mut job) = slot.take() else { continue };
        unread(&job.params);
        end_job(&mut job, Err(super::super::direct_close::told_to(lane, err)), None, None);
    }
}

impl Proxy {
    /// The worker serves nothing more behind `why`.
    pub(super) fn ended(&mut self, why: &str) {
        self.broken = true;
        self.repeats.ended(why);
    }

    /// A request's clips, inside the load's limits.
    pub(super) fn clips_of(&self, clips: Vec<crate::audio::ClipFeatures>) -> Reply<Vec<Clip>> {
        if clips.is_empty() {
            return Ok(Vec::new());
        }
        let input = self.audio.as_ref().ok_or_else(|| format!("{} was loaded without audio input", self.profile.long_name))?;
        let clips = clips.into_iter().map(|c| input.clip(c)).collect::<Reply<Vec<Clip>>>()?;
        input.validate(&clips)?;
        Ok(clips)
    }

    /// Refuses a prompt whose placeholder rows are not its media's: a user can type a placeholder.
    pub(super) fn paired(&self, prompt: &[i32], images: &[PreparedImage], clips: &[Clip]) -> Reply<()> {
        let rows = |n: usize| n as u64;
        let (of_images, of_clips): (Vec<u64>, Vec<u64>) = (images.iter().map(|i| rows(i.n_tokens())).collect(), clips.iter().map(|c| rows(c.tokens)).collect());
        paired_runs(prompt, &self.images.spec.as_ref().map_or([-1; 2], |s| s.pads()), self.audio.map(|a| a.pad), &of_images, &of_clips).map(drop)
    }

    /// The images and clips of a lane's request, or why the load refuses them.
    // TODO(proof #1217): an admitted request's media are inside the load's limits, and each
    // has its own placeholder rows in the prompt.
    pub(super) fn admit_media(&self, job: &mut LaneJob) -> Reply<(Vec<PreparedImage>, Vec<Clip>)> {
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
    fn set_request_audio(&mut self, clips: Vec<crate::audio::ClipFeatures>) -> Reply<()> {
        self.clips.clear();
        self.clips = self.clips_of(clips)?;
        Ok(())
    }
    fn read_audio_embeddings(&mut self) -> Reply<Vec<u8>> {
        if self.audio.is_none() || self.broken {
            return Err(format!("{} holds no audio input", self.profile.long_name));
        }
        if let Err(e) = self.link.check_peer() {
            let msg = format!("{} worker link: {e}", self.profile.long_name);
            self.ended(&msg);
            return Err(msg);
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

    // TODO(proof #1217): only the lane that holds the chat reads ahead for it, so no other lane's
    // rows are written over.
    fn read_ahead(&mut self, last: &[i32], ids: &[i32], steer: Option<crate::steer::Request>, cancel: &AtomicBool) -> Reply<Option<GenReport>> {
        let home = if self.lanes == 1 { Some(0) } else { self.homes.holding(last, seen(&self.images.next, &self.clips)) };
        if home.is_none() {
            return Ok(None);
        }
        self.ahead = home;
        let read = super::super::read_rows_ahead(self, ids, steer, cancel);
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
        if let Err(e) = self.link.check_peer() {
            let msg = format!("{} worker link: {e}", self.profile.long_name);
            self.ended(&msg);
            unread(p);
            return Err(msg);
        }
        if let Some(what) = untransmitted(p, self.tapped, self.drafter.is_some(), self.steer.is_some()) {
            return Err(format!("{} does not support {what}", self.profile.long_name));
        }
        let steer_ask = p.steer.as_ref().and_then(|r| r.ask);
        let steer_init = match &self.steer {
            Some(st) => {
                let ver = st.version();
                let res = super::super::direct_steer::resolve_start(st, p.steer.as_ref(), prompt)?;
                let (last_dose, probing) = match res.start {
                    super::super::direct_steer::SteerStart::Fixed(d) => (d, false),
                    super::super::direct_steer::SteerStart::Auto { .. } => (0.0, true),
                };
                Some((Arc::clone(st), ver, res.start, last_dose, res.mode, res.prior_verdict, probing))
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
            if let Some((_, _, start, _, mode, _, _)) = &steer_state {
                match *start {
                    super::super::direct_steer::SteerStart::Fixed(dose) => {
                        self.link.tag(STEER_DOSE)?;
                        self.link.send_u64(ahead.unwrap_or(0) as u64)?;
                        self.link.send_f32(dose)?;
                        self.link.tag(*mode)?;
                    }
                    super::super::direct_steer::SteerStart::Auto { reading, verdict_row } => {
                        self.link.tag(STEER_AUTO)?;
                        self.link.send_u64(ahead.unwrap_or(0) as u64)?;
                        super::super::direct_steer::write_steer_auto(&mut self.link, reading, verdict_row, |l, v| l.send_u64(v))?;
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
            let capture_steer = self.capture && self.profile.worker_arg == "--g4-direct-worker" && self.steer.is_some();
            if !self.tapped && !capture_steer {
                p_wire.insight = None;
            }
            if self.steer.is_some() && !capture_steer {
                if let Some(tap) = &p.insight {
                    tap.no_readout(super::super::direct_steer::NO_READOUT_REASON);
                }
            }
            send_request(&mut self.link, prompt, &p_wire, &images, &clips)?;
            self.link.flush()?;
            let mut generated = Vec::new();
            let mut stopped = false;
            let mut readouts = Readouts::default();
            // Rows picked of a step whose tokens are still to come: a drafting step has several.
            // TODO(proof #1217): row i of a step is picked at output index generated + i.
            let mut picked = 0;
            // Decided once per request: capture-off runs the ordinary receive/answer loop without
            // checking ROW_LOGPROB on every row and rejects unsolicited ROW_LOGPROB frames.
            macro_rules! recv_generate_loop {
                ($($lp_arm:tt)*) => {{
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
                                let verdict = super::super::direct_steer::read_steer_verdict(&mut self.link.read)?;
                                if let Some((st, _, _, last_dose, last_mode, armed_slot, probing)) = steer_state.as_mut() {
                                    super::super::direct_steer::record_prompt_verdict(
                                        st,
                                        p.steer.as_ref(),
                                        p.insight.as_ref(),
                                        verdict,
                                    );
                                    *armed_slot = Some(verdict.armed);
                                    *probing = false;
                                    if !steer_live_overridden {
                                        *last_dose = crate::steer::verdict_dose(&st.patch.rule, verdict.armed);
                                        *last_mode = if verdict.armed {
                                            super::super::direct_steer::WIRE_MODE_AUTO_ARMED
                                        } else {
                                            super::super::direct_steer::WIRE_MODE_AUTO_UNARMED
                                        };
                                    }
                                } else if let Some(req) = &p.steer {
                                    req.set_verdict(verdict.armed);
                                }
                            }
                            STEPPED => {
                                stopped |= cancel.is_some_and(|c| c.load(Ordering::Relaxed));
                                if stopped {
                                    self.link.tag(STOP)?;
                                } else if let Some((st, last_ver, _, last_dose, last_mode, armed_slot, probing)) = steer_state
                                    .as_mut()
                                    .filter(|_| super::super::direct_steer::follows_live_control(steer_ask.as_ref()))
                                {
                                    let now = st.version();
                                    if now != *last_ver {
                                        *last_ver = now;
                                        let ctl = st.control();
                                        let leave_probe = *probing && !(ctl.enabled && ctl.mode == crate::steer::Mode::Auto);
                                        if leave_probe {
                                            *probing = false;
                                        }
                                        let next_dose = super::super::direct_steer::resolve_live_dose(st, *armed_slot);
                                        let next_mode = super::super::direct_steer::wire_mode_live(st, *armed_slot);
                                        if leave_probe || next_dose.to_bits() != last_dose.to_bits() || next_mode != *last_mode {
                                            *last_dose = next_dose;
                                            *last_mode = next_mode;
                                            steer_live_overridden = true;
                                            self.link.tag(GO_DOSE)?;
                                            self.link.send_f32(next_dose)?;
                                            self.link.tag(next_mode)?;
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
                            $($lp_arm)*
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
                }};
            }
            if self.capture {
                recv_generate_loop!(
                    ROW_LOGPROB => {
                        if self.link.recv_u64()? != 0 {
                            return Err(bad("invalid single lane"));
                        }
                        picked += usize::from(control
                            .as_mut()
                            .ok_or_else(|| bad("unsolicited host pick"))?
                            .answer_with_logprob(
                                &mut self.link,
                                ROW_LOGPROB,
                                p,
                                self.spec.vocab,
                                (prompt.len() + generated.len() + picked) as u64,
                                self.profile.predicted_position,
                            )?);
                    }
                )
            } else {
                recv_generate_loop!()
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
        if let Err(e) = self.link.check_peer() {
            let msg = format!("{} worker link: {e}", self.profile.long_name);
            self.ended(&msg);
            return Err(msg);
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
        // Per-lane steering state: `(follows_live, last_version, last_dose, last_mode, armed_verdict, probing)`.
        let mut lane_steer: Vec<Option<(bool, u64, f32, u8, Option<bool>, bool)>> = vec![None; b];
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
                let mut admit_steers: Vec<(usize, super::super::direct_steer::ResolvedStart)> = Vec::new();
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
                            // TODO(proof #1217): no request is refused for that wish.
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
                                    match super::super::direct_steer::resolve_start(st, job.params.steer.as_ref(), &job.prompt) {
                                        Ok(res) => {
                                            let last_dose = match res.start {
                                                super::super::direct_steer::SteerStart::Fixed(d) => d,
                                                super::super::direct_steer::SteerStart::Auto { .. } => 0.0,
                                            };
                                            Some((super::super::direct_steer::follows_live_control(ask.as_ref()), ver, res, last_dose))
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
                            if let Some((follows, ver, res, last_dose)) = init_steer {
                                let probing = matches!(res.start, super::super::direct_steer::SteerStart::Auto { .. });
                                lane_steer[free_idx] = Some((follows, ver, last_dose, res.mode, res.prior_verdict, probing));
                                admit_steers.push((free_idx, res));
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
                let mut live_doses: Vec<(usize, f32, u8)> = Vec::new();
                if let Some(st) = &self.steer {
                    let cur_ver = st.version();
                    for idx in 0..b {
                        if active[idx].is_none() || admits.iter().any(|(i, _, _)| *i == idx) || cancels.contains(&idx) {
                            continue;
                        }
                        if let Some((true, last_ver, last_dose, last_mode, armed_slot, probing)) = lane_steer[idx].as_mut() {
                            if *last_ver != cur_ver {
                                *last_ver = cur_ver;
                                let ctl = st.control();
                                let leave_probe = *probing && !(ctl.enabled && ctl.mode == crate::steer::Mode::Auto);
                                if leave_probe {
                                    *probing = false;
                                }
                                let next_dose = super::super::direct_steer::resolve_live_dose(st, *armed_slot);
                                let next_mode = super::super::direct_steer::wire_mode_live(st, *armed_slot);
                                if leave_probe || next_dose.to_bits() != last_dose.to_bits() || next_mode != *last_mode {
                                    *last_dose = next_dose;
                                    *last_mode = next_mode;
                                    live_doses.push((idx, next_dose, next_mode));
                                }
                            }
                        }
                    }
                }
                let send_res = (|| -> io::Result<()> {
                    self.link.check_peer()?;
                    for &(idx, resolved) in &admit_steers {
                        match resolved.start {
                            super::super::direct_steer::SteerStart::Fixed(dose) => {
                                self.link.tag(STEER_DOSE)?;
                                self.link.send_u64(idx as u64)?;
                                self.link.send_f32(dose)?;
                                self.link.tag(resolved.mode)?;
                            }
                            super::super::direct_steer::SteerStart::Auto { reading, verdict_row } => {
                                self.link.tag(STEER_AUTO)?;
                                self.link.send_u64(idx as u64)?;
                                super::super::direct_steer::write_steer_auto(&mut self.link, reading, verdict_row, |l, v| l.send_u64(v))?;
                            }
                        }
                    }
                    for &(idx, dose, mode) in &live_doses {
                        self.link.tag(STEER_DOSE_LIVE)?;
                        self.link.send_u64(idx as u64)?;
                        self.link.send_f32(dose)?;
                        self.link.tag(mode)?;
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
                        if self.steer.is_some() {
                            if let Some(tap) = &job.params.insight {
                                tap.no_readout(super::super::direct_steer::NO_READOUT_REASON);
                            }
                        }
                        let stripped = if !self.tapped && job.params.insight.is_some() {
                            let mut p = job.params.clone();
                            p.insight = None;
                            Some(p)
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
                // TODO(proof #1217): row i of a step is picked at output index generated + i,
                // and a lane whose rows the parent picks emits no token it did not pick.
                let mut picked = vec![0u64; b];
                let most = self.drafter.as_ref().and_then(|d| d.draft_k.iter().max()).map_or(1, |k| k + 1);
                self.link.stay_awake(mask != 0);
                // Decided once per step: capture-off runs the ordinary receive/answer loop without
                // testing ROW_LOGPROB on every row and treats unsolicited ROW_LOGPROB as unexpected.
                macro_rules! recv_step_loop {
                    ($is_row:expr, $answer:ident) => {{
                        loop {
                            let tag = self.link.code().map_err(|e| e.to_string())?;
                            if tag == OBSERVATION {
                                self.feed.observed(taps::read_observation(&mut self.link.read).map_err(|e| e.to_string())?);
                                continue;
                            }
                            if tag == STEER_VERDICT {
                                let lane = self.link.recv_u64().map_err(|e| e.to_string())? as usize;
                                let verdict = super::super::direct_steer::read_steer_verdict(&mut self.link.read)
                                    .map_err(|e| e.to_string())?;
                                if let Some(job) = active.get(lane).and_then(Option::as_ref) {
                                    if let Some(st) = &self.steer {
                                        super::super::direct_steer::record_prompt_verdict(
                                            st,
                                            job.params.steer.as_ref(),
                                            job.params.insight.as_ref(),
                                            verdict,
                                        );
                                    } else if let Some(req) = &job.params.steer {
                                        req.set_verdict(verdict.armed);
                                    }
                                }
                                if let (Some(st), Some(Some((_, _, last_dose, last_mode, armed_slot, probing)))) = (&self.steer, lane_steer.get_mut(lane)) {
                                    *armed_slot = Some(verdict.armed);
                                    *probing = false;
                                    *last_dose = crate::steer::verdict_dose(&st.patch.rule, verdict.armed);
                                    *last_mode = if verdict.armed {
                                        super::super::direct_steer::WIRE_MODE_AUTO_ARMED
                                    } else {
                                        super::super::direct_steer::WIRE_MODE_AUTO_UNARMED
                                    };
                                }
                                continue;
                            }
                            if tag == LANE_READ {
                                // TODO(proof #1217): cached <= rows <= the prompt of the request in that lane.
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
                            if !$is_row(tag) {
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
                                .$answer(
                                    &mut self.link,
                                    tag,
                                    &job.params,
                                    self.spec.vocab,
                                    prompt_lens[lane] + generated[lane] + picked[lane],
                                    self.profile.predicted_position,
                                )
                                .map_err(|e| e.to_string())?;
                            picked[lane] += u64::from(decided);
                        }
                    }};
                }
                let code = if self.capture {
                    recv_step_loop!(|t| matches!(t, ROW | LIST | ROW_LOGPROB), answer_with_logprob)
                } else {
                    recv_step_loop!(|t| matches!(t, ROW | LIST), answer)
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
pub(super) fn unread(p: &GenParams) {
    if let Some(tap) = &p.insight {
        tap.no_readout("the Direct worker did not finish the request");
    }
}

//! The block verifier of the BF16 Reports token schedule: with DFlash2, with a host seed, or on
//! its own at K=0.
use super::super::multi::live::{Parked, Setup, Taps};
use crate::engine::multi_card::relay::Group;
use super::*;
use crate::core::budget::SequenceBudget;
use crate::engine::qwen4::DIRECT_DFLASH2_WIDTHS;
use crate::engine::shared::spec::{DraftTokens, SpecMethod};

#[derive(Debug)]
enum Source {
    DFlash2(PathBuf),
    Seed,
    /// No drafter: every request runs at K=0.
    Alone,
}

#[derive(Debug)]
pub(super) struct Config {
    source: Source,
    max_ctx: u64,
    pinned: Option<usize>,
    /// Prompt positions kept for reuse (`--prefix-cache`).
    slots: u64,
    /// What parks beside them.
    parked: Parked,
}

impl Config {
    /// `None` for a verifier without a drafter: the engine offers no speculation.
    pub(super) fn info(&self) -> Option<crate::engine::shared::spec::SpecInfo> {
        let method = match self.source {
            Source::DFlash2(_) => "dflash2",
            Source::Seed => "dfusion",
            Source::Alone => return None,
        };
        Some(crate::engine::shared::spec::SpecInfo {
            method,
            draft_k: self.pinned.map_or_else(|| crate::engine::qwen4::DIRECT_DFLASH2_WIDTHS.to_vec(), |k| vec![k as u64]),
            samples: crate::engine::qwen4::DIRECT_DRAFTING.samples, tree: None,
            drafter_matrix: self.root().map(|_| crate::graph::DataType::Bf16),
        })
    }
    pub(super) fn root(&self) -> Option<&Path> {
        match &self.source {
            Source::DFlash2(root) => Some(root),
            Source::Seed | Source::Alone => None,
        }
    }
    pub(super) fn is_pinned(&self) -> bool {
        self.pinned.is_some()
    }
    pub(super) fn max_k(&self) -> usize {
        self.pinned.unwrap_or(7)
    }
}

/// Refuses drafter precision options that Direct Qwen4 does not run (its DFlash2 drafter runs in
/// BF16 only, and a load without a DFlash2 drafter takes no drafter precision setting).
// TODO(proof #1217): no explicit drafter precision setting is silently dropped on either
// 1-lane or multi-lane Direct Qwen4.
pub(in crate::engine::qwen4::direct) fn check_drafter_options(cfg: &EngineConfig) -> Reply<()> {
    let has_drafter = cfg
        .spec
        .as_ref()
        .is_some_and(|s| matches!(s.method, SpecMethod::DFlash2 { .. }));
    if !has_drafter {
        if cfg.step.draft_fp8.is_some()
            || cfg.step.draft_head.is_some()
            || cfg.step.draft_fp8_act.is_some()
            || cfg.step.draft_fp8_calibrate.is_some()
        {
            return Err("a drafter precision needs a drafter".into());
        }
        return Ok(());
    }
    if cfg.step.draft_fp8 == Some(true)
        || cfg.step.draft_head.is_some_and(|h| h.fp8())
        || cfg.step.draft_fp8_act.is_some()
        || cfg.step.draft_fp8_calibrate.is_some()
    {
        return Err(
            "Direct Qwen4 runs its DFlash2 drafter in BF16 only: --draft-fp8 on, --draft-head fp8, --draft-fp8-act and --draft-fp8-calibrate are not supported"
                .into(),
        );
    }
    Ok(())
}

fn pinned_width(widths: &[u64]) -> Reply<Option<usize>> {
    match widths {
        [] => Ok(None),
        [n @ (1 | 3 | 7)] => Ok(Some(*n as usize)),
        _ => Err("Direct Qwen4 takes one --draft-k of 1, 3 or 7".into()),
    }
}

/// The cards that read the prompts of this load together, if there are several; refused for what they
/// cannot do yet. `tapped`, `steered`: whether the load has readers and a steering patch.
pub(super) fn group_of(cfg: &Config, tapped: bool, steered: bool) -> Result<Option<Group>> {
    let group = Group::of_environment()?;
    if let Some(group) = &group {
        group.check(&[(matches!(cfg.source, Source::Seed), "a DFusion seed"), (tapped, "readouts"), (steered, "steering")])?;
    }
    Ok(group)
}

/// The block verifier a load of `cfg` runs, or `None` for the one-row engine, which `diagnostic`
/// (`Options::diagnostic`) asks for by name. That one takes text at 4,096 positions only.
pub(super) fn validate(cfg: &EngineConfig, diagnostic: Option<&str>) -> Reply<Option<Config>> {
    let (source, pinned) = match cfg.spec.as_ref().map(|s| (&s.method, &s.draft_k)) {
        None => (Source::Alone, Some(0)),
        Some((SpecMethod::DFlash2 { draft_model }, k)) => (Source::DFlash2(draft_model.clone()), pinned_width(k)?),
        Some((SpecMethod::DFusion, k)) => (Source::Seed, Some(pinned_width(k)?.unwrap_or(7))),
        Some(_) => return Err("Direct Qwen4 supports DFlash2 or a DFusion seed".into()),
    };
    check_drafter_options(cfg)?;
    match (diagnostic, &source) {
        (None, _) => {}
        (Some(_), Source::Alone) if cfg.max_ctx == KV_CHUNK && cfg.vision_max_patches == 0 => return Ok(None),
        (Some(name), Source::Alone) => {
            return Err(format!("{name} runs the diagnostic engine that reads one row a step: text at context {KV_CHUNK} only. Leave it out for a longer context or images"))
        }
        (Some(name), _) => {
            return Err(format!("{name} needs a run without a drafter or DFusion seed. A served alias with one takes NIC taps"))
        }
    }
    Ok(Some(Config {
        source,
        max_ctx: cfg.max_ctx,
        pinned,
        slots: prefix_slots(cfg),
        parked: cfg.park_told.map_or(Parked::default(), |(slots, rows)| Parked { slots, rows }),
    }))
}

/// The plans of one load as its kept positions and parking are settled. A plan takes seconds, so
/// the configurations asked for here, which differ in those two alone, share one with kept
/// positions and one without ([`Setup::recount`]).
pub(super) struct Planner<'a> {
    options: super::super::Options,
    spec: &'a ModelSpec,
    taps: Option<&'a DirectPlan>,
    serving: bool,
    built: std::cell::RefCell<[Option<(Option<PathBuf>, Setup)>; 2]>,
}

impl<'a> Planner<'a> {
    pub(super) fn new(
        options: super::super::Options,
        spec: &'a ModelSpec,
        taps: Option<&'a DirectPlan>,
        serving: bool,
    ) -> Self {
        Self { options, spec, taps, serving, built: Default::default() }
    }

    // TODO(proof #1217): what is read is the plan of `cfg`, never that of an earlier one.
    fn read<T>(&self, cfg: &EngineConfig, read: impl FnOnce(&Option<PathBuf>, &Setup) -> Reply<T>) -> Reply<T> {
        let mut built = self.built.borrow_mut();
        let own = &mut built[usize::from(prefix_slots(cfg) > 0)];
        // (one that fails to count again is not kept)
        let made = match own.take() {
            None => verifier_setup(self.options, cfg, self.spec, self.taps, self.serving)?,
            Some((root, mut setup)) => {
                let plan = verifier_config(self.options, cfg, self.serving)?;
                let site = vision_site(cfg, self.spec)?;
                setup
                    .recount(self.spec, &cfg.kernels_dir, plan.root(), self.taps, site.as_ref().map(|(_, site)| site), plan.slots, plan.parked)
                    .map_err(|e| e.to_string())?;
                (root, setup)
            }
        };
        let (root, setup) = own.insert(made);
        read(root, setup)
    }

    /// The drafter (if any), the memory plan and the bytes of one kept prompt position of a block verifier.
    pub(super) fn plan(&self, cfg: &EngineConfig) -> Reply<(Option<PathBuf>, crate::engine::mem_report::MemReport)> {
        self.read(cfg, |root, setup| Ok((root.clone(), setup.report.clone())))
    }

    /// What a load of `cfg`, which parks nothing, gets of `--prefix-park-gb` beside its plan:
    /// `(parking slots, rows a slot holds)`, `(0, 0)` for none.
    pub(super) fn park(&self, cfg: &EngineConfig, ask: &crate::prefix_park::Config) -> Reply<(u64, u64)> {
        let usable = crate::engine::direct_hbm::limit_opt_for(cfg)?;
        let p = self.read(cfg, |_, setup| setup.park(ask, usable).map_err(|e| format!("Qwen4 Direct prefix park: {e}").into()))?;
        Ok((p.slots, p.rows))
    }
}

pub(super) fn verifier_config(
    options: super::super::Options,
    cfg: &EngineConfig,
    serving: bool,
) -> Reply<Config> {
    let plan = validate(cfg, options.diagnostic(cfg, false, false, false))?
        .ok_or("a diagnostic run has no block verifier")?;
    if serving && plan.root().is_some() && plan.pinned.is_some() {
        return Err("Direct serving chooses DFlash2 width per request".into());
    }
    Ok(plan)
}

fn verifier_setup(
    options: super::super::Options,
    cfg: &EngineConfig,
    spec: &ModelSpec,
    taps: Option<&DirectPlan>,
    serving: bool,
) -> Reply<(Option<PathBuf>, Setup)> {
    let plan = verifier_config(options, cfg, serving)?;
    let steer = validate_steer(cfg, spec, false)?;
    let limit = super::super::multi::hbm_limit_for(cfg)?;
    // The parent validates the very same graphs and reservations as the child.
    let setup =
        Setup::build_within(limit, spec, &cfg.kernels_dir, plan.root(), plan.max_ctx, taps, vision_site(cfg, spec)?.as_ref().map(|(_, site)| site), plan.slots, plan.parked, steer.as_ref(), None).map_err(|e| e.to_string())?;
    Ok((plan.root().map(Path::to_owned), setup))
}

#[cfg(test)]
fn admit(prompt: &[i32], p: &GenParams, k: usize) -> Reply<(usize, SequenceBudget)> {
    admit_for(prompt, p, k, false, KV_CHUNK).map(|(k, _, budget)| (k, budget))
}

/// The widest step a request runs, whether it may take narrower ones, and its budget.
pub(super) fn admit_for(
    prompt: &[i32],
    p: &GenParams,
    k: usize,
    remote: bool,
    max_ctx: u64,
) -> Reply<(usize, bool, SequenceBudget)> {
    // (a worker's parent owns the picks and what is read off a row; a local request picks and
    // reads its rows itself: `Readout`)
    let reads = p.force_tokens.is_some() || p.logprobs.is_some() || p.sample_check;
    if (remote && (p.temperature != 0.0 || p.host_picked() || reads))
        || (!remote && p.insight.is_some())
        || p.ghost.is_some()
    {
        return Err("Direct block verification needs a request without ghost drafts, and NIC readouts on a served alias".into());
    }
    let mut base = p.clone();
    base.force_draft_k = None;
    base.spec_k = None;
    // TODO(proof #1217): the block verifier supports steering when loaded with --steer
    // (unsteered engines refuse params.steer in request::run_with); step::admit_at stays closed
    // for the 1-row diagnostic engine.
    base.steer = None;
    let budget = step::admit_at(prompt, &base, max_ctx)?;
    // TODO(proof #1217): a named number of drafts runs in the narrowest step that covers it.
    p.draft_tokens.check(k as u64)?;
    let named = matches!(p.draft_tokens, DraftTokens::Fixed(_) | DraftTokens::UpTo(_));
    if named && (p.spec_k.is_some() || p.force_draft_k.is_some()) {
        return Err("a pinned DFlash2 width beside a number of draft tokens".into());
    }
    let wide = || p.draft_tokens.widths(&DIRECT_DFLASH2_WIDTHS).map(|w| w.into_iter().max().map_or(0, |w| w.min(k as u64) as usize));
    let adaptive = p.spec_k.is_none() && p.force_draft_k.is_none() && !matches!(p.draft_tokens, DraftTokens::Fixed(_));
    if remote {
        // TODO(proof #1217): the parent owns the sampling parameters.
        // A worker receives a width and asks for one target pick per committed row.
        if p.force_draft_k.is_some() || p.k0_plain || (p.non_speculative && p.spec_k.is_some()) {
            return Err("incompatible DFlash2 worker controls".into());
        }
        let pin = if p.non_speculative {
            0
        } else if named {
            wide()? as u64
        } else {
            p.spec_k.unwrap_or(k as u64)
        };
        if !matches!(pin, 0 | 1 | 3 | 7) || pin > k as u64 {
            return Err("invalid Direct DFlash2 worker width".into());
        }
        return Ok((pin as usize, adaptive, budget));
    }
    // TODO(proof #1217): a host-picked local request keeps the drafter; its reader picks each verified row in order.
    // (a reference stream and the argmax check read one row a step)
    let width = if p.non_speculative || p.k0_plain || p.spec_k == Some(0) || p.force_tokens.is_some() || p.sample_check || p.draft_tokens == DraftTokens::Off {
        0
    } else if named {
        wide()?
    } else {
        if p.spec_k.is_some_and(|x| x != k as u64) || p.force_draft_k.is_some_and(|x| x != k as u64)
        {
            return Err("the requested DFlash2 width differs from the loaded width".into());
        }
        k
    };
    Ok((width, adaptive, budget))
}

fn finish_readouts(
    done: Result<GenReport>,
    finish_vision: impl FnOnce() -> Result<Option<VisionReport>>,
    finish_taps: impl FnOnce() -> Result<()>,
) -> Result<(Result<GenReport>, Option<VisionReport>)> {
    // A session that lost a step may take no more programs.
    let vision = if done.as_ref().is_err_and(|e| !ends_alone(&**e)) { Ok(None) } else { finish_vision() };
    let finished = vision.and_then(|vision| {
        finish_taps()?;
        Ok(vision)
    });
    after_readouts(done, finished)
}

pub(super) fn run(
    spec: ModelSpec,
    load: Load,
    cfg: Config,
    ready: SyncSender<(Ledger, ProfileHandle)>,
    requests: Receiver<Request>,
    #[cfg(feature = "rapid-family")] rapid: Option<&crate::engine::rapid_family::Config>,
) -> Result<()> {
    let root = &load.model;
    let group = group_of(&cfg, load.taps.is_some() || load.capture.is_some(), load.steer.is_some())?;
    let limit = match load.hbm_limit {
        Some(limit) => limit,
        None => crate::engine::direct_hbm::limit()?,
    };
    let mut setup = Setup::build_within(limit, &spec, &load.kernels, cfg.root(), cfg.max_ctx, load.taps.as_ref(), load.vision.as_ref().map(|(_, site)| site), cfg.slots, cfg.parked, load.steer.as_ref(), load.batch)?;
    let files = setup.files(root)?;
    let json = crate::json::parse_json(&std::fs::read_to_string(root.join("config.json"))?)?;
    let ple = HostPle::open(
        root,
        &files.model,
        json.get("text_config").unwrap_or(&json),
        &[1],
        spec.n_layers,
    )?
    .ok_or("missing Direct-SCAL PLE table")?;
    if ple.dim != HIDDEN || ple.tables.len() != 1 || ple.tables[0].0 != 1 {
        return Err("unexpected PLE layout".into());
    }
    let mut bytes = Vec::new();
    File::open(&load.h6)?
        .take(H6_BYTES + 1)
        .read_to_end(&mut bytes)?;
    let coefficients = Coefficients::verify(H6_VERSION, &bytes)?;
    let remote = load.remote.as_deref();
    setup.check_host(
        &spec,
        load.fp8.cache.as_deref(),
        load.vision.as_ref().map(|(vs, site)| (vs, site)),
        None,
    )?;
    let vision = early_vision(load.vision, &files.model)?;
    let (_exclusive, lease) = Lease::acquire_for(remote.and_then(|r| r.queue_member))?;
    if let Some(r) = remote {
        r.inherit_queue_membership();
    }
    #[cfg(not(feature = "rapid-family"))]
    let live = crate::live_report::LiveReporter::for_active_device(root);
    #[cfg(feature = "rapid-family")]
    let local_live;
    #[cfg(feature = "rapid-family")]
    let live = match rapid {
        Some(c) => &c.live,
        None => {
            local_live = crate::live_report::LiveReporter::for_active_device(root);
            &local_live
        }
    };
    live.set_phase("loading", "opening Direct-SCAL block verifier");
    let verified = VerifiedArcs::default();
    let mut session = match load.nic.as_deref() {
        Some(profile) => super::super::nic_profile::open(
            profile,
            load.options.reader,
            setup.config,
            &lease,
            &verified,
        ),
        None => load.options.reader.open(setup.config),
    }?;
    // Retire observers before closing the SDK on all return and unwind paths.
    let mut taps = None;
    let mut serving = false;
    let mut last = OwnerEnd::new(&load.teardown);
    #[cfg(feature = "rapid-family")]
    if rapid.is_some() {
        last.tell_stops();
    }
    let outcome = (|| -> Result<()> {
        lease.verify()?;
        let mut on = load.options.reader.configure(&mut session, &lease, load.verbose)?;
        configure_token(&mut session, load.verbose)?;
        setup.report.log_plan();
        if load.remote.is_none() {
            note_engine(None, &setup.report);
        }
        setup.report.publish_live(&live);
        session.install_h6(&coefficients).map_err(|e| format!("Direct H6 install: {e}"))?;
        files.unchanged()?;
        let mut owner = setup.load(&mut session, &lease, &live, &ple, &files, &spec, &load.fp8, vision, &load.kernels, load.steer.as_ref())?;
        // (every weight is on the card, and the lookup table has file handles of its own)
        drop(files);
        owner.verify()?;
        taps = load
            .taps
            .map(|plan| owner.bind_taps(plan, &verified, &load.kernels, &load.model))
            .transpose()?;
        owner.note_sram_peak();
        let mut host_rows = owner.bind_host_rows(load.capture.as_ref())?;
        let mut capture = load
            .capture
            .map(crate::engine::insight::direct::decode_capture::Plan::open_shared)
            .transpose()?;
        let mut steer_readout = owner.steer_readout();
        let loaded = owner.add_prompt_widths(&setup)?;
        if let Some(t) = load.batch.and_then(|b| b.rows()) {
            if !loaded.contains(&t) {
                return Err(format!("requested Qwen4 prompt tile of {t} rows did not fit the command arena").into());
            }
        }
        if let Some((store, weights)) = &load.store {
            owner.keep_on_disk(store, weights, &load.kernels, &load.model, cfg.root())?;
        }
        if let Some(group) = &group {
            owner.join(group)?;
        }
        owner.verify()?;
        lease.before_program()?;
        live.set_phase("idle", "Direct block verifier ready");
        serving = true;
        #[cfg(feature = "rapid-family")]
        if let Some(c) = rapid {
            return super::super::multi::live::rapid::screen(c, &mut owner, &mut on);
        }
        ready
            .send((setup.report.totals(), live.profile_handle()))
            .map_err(|_| "Direct load cancelled")?;
        if let Err(e) = ple.start_direct_ram(load.ple_tier, load.ple_prefix_reserve) {
            eprintln!("[gaudium] PLE background RAM loader not started: {e}");
        }
        let mut left = Left::Whole;
        while let Some(request) = crate::engine::direct_host::next_request(&requests, |stop| owner.idle(stop))? {
            let (k, adaptive, budget) = match admit_for(
                &request.prompt,
                &request.params,
                cfg.max_k(),
                remote.is_some(),
                cfg.max_ctx,
            ).map_err(Into::into).and_then(|plan| {
                owner.before_request(&mut on)?;
                let (k, adaptive, budget) = plan;
                // (a load of one width runs a named number of drafts in that one)
                let one = cfg.pinned.filter(|_| k != 0 && request.params.draft_tokens != DraftTokens::Auto);
                Ok((one.unwrap_or(k), adaptive, budget))
            }) {
                Ok(plan) => plan,
                Err(e) => {
                    left = last.fail_request(request.reply, e)?;
                    break;
                }
            };
            let ple_before = ple.direct_stats();
            let done = match &load.calib {
                // (a calibration load reads its prompts and generates nothing)
                Some(cal) => owner.calibrate(&request.prompt, cal, &request.cancel),
                None => owner.generate(
                    &request.prompt,
                    &request.images,
                    &request.params,
                    k,
                    cfg.pinned.is_none()
                        && k != 0
                        && adaptive,
                    budget,
                    remote,
                    taps.as_mut(),
                    host_rows.as_mut(),
                    capture.as_mut(),
                    steer_readout.as_mut(),
                    || request.cancel.load(Ordering::Relaxed) || crate::signals::term_requested(),
                    |id| request.token(id),
                ),
            };
            ple.log_direct_request_delta(&ple_before);
            if let Some(stats) = owner.prefix_stats() {
                *load.stats.lock().unwrap_or_else(|e| e.into_inner()) = Some(stats);
            }
            let mut readouts = finish_readouts(
                done,
                || owner.finish_vision(),
                || taps.as_mut().map_or(Ok(()), Taps::finish),
            );
            if let Ok((Ok(report), _)) = &mut readouts {
                report.park = owner.park_last();
            }
            if let Some(end) = last.finish_request(
                request.reply, readouts, |status| live.end_request_with(status),
                || owner.verify(),
            )? {
                left = end;
                break;
            }
        }
        left.verified(|| owner.verify())
    })();
    #[cfg(feature = "rapid-family")]
    if let Some(c) = rapid {
        if outcome.is_err() { c.closing("error"); }
    }
    ple.log_direct_stats("total");
    live.set_phase("closing", "releasing Direct-SCAL block verifier");
    last.close(
        serving,
        outcome,
        session,
        || taps.map_or(Ok(()), Taps::close),
        |outcome_err, retired_ok, closed_ok| {
            #[cfg(feature = "rapid-family")]
            crate::engine::rapid_family::drained(rapid.is_some() && outcome_err && retired_ok, closed_ok);
            #[cfg(not(feature = "rapid-family"))]
            let _ = (outcome_err, retired_ok, closed_ok);
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verifier_request_readouts_preserve_results_and_report_fatal_failures() {
        use std::cell::RefCell;

        const WORK: &str = "host pick rejected";
        const VISION: &str = "vision report failed";
        const TAPS: &str = "observer worker stopped";
        let success = || Ok(GenReport { generated_tokens: vec![9], ..GenReport::default() });
        let reject = |why: &str| Err(PickRejected(why.into()).into());
        for (work, vision, taps, expected_order, expected) in [
            (success(), None, None, &["vision", "taps"][..], None),
            (reject(WORK), None, None, &["vision", "taps"], None),
            (success(), None, Some(TAPS), &["vision", "taps"], Some(TAPS)),
            (reject(WORK), None, Some(TAPS), &["vision", "taps"], Some("host pick rejected; then observer worker stopped")),
            (reject(TAPS), None, Some(TAPS), &["vision", "taps"], Some(TAPS)),
            (success(), Some(VISION), None, &["vision"], Some(VISION)),
            (reject(WORK), Some(VISION), Some(TAPS), &["vision"], Some("host pick rejected; then vision report failed")),
            (Err(Failed::from("device failed").into()), None, Some(TAPS), &["taps"], Some("device failed; then observer worker stopped")),
        ] {
            let order = RefCell::new(Vec::new());
            let work_succeeded = work.is_ok();
            let outcome = finish_readouts(work, || {
                order.borrow_mut().push("vision");
                vision.map_or_else(
                    || Ok(Some(VisionReport { images: 2, ..VisionReport::default() })),
                    |why| Err(std::io::Error::other(why).into()),
                )
            }, || {
                order.borrow_mut().push("taps");
                taps.map_or(Ok(()), |why| Err(std::io::Error::other(why).into()))
            });
            assert_eq!(order.into_inner(), expected_order);
            if let Some(expected) = expected {
                let error = outcome.unwrap_err();
                assert_eq!(error.to_string(), expected);
                assert_eq!(error.is::<std::io::Error>(), work_succeeded);
            } else {
                let (done, vision) = outcome.unwrap();
                assert_eq!(vision.unwrap().images, 2);
                if work_succeeded {
                    assert_eq!(done.unwrap().generated_tokens, [9]);
                } else {
                    assert_eq!(done.unwrap_err().downcast::<PickRejected>().unwrap().0, WORK);
                }
            }
        }
    }

    #[test]
    fn verifier_owner_delivers_errors_before_blocked_or_panicking_close() {
        // Nonfatal NotFinite + VisionReport keeps the owner reusable for the next request.
        {
            let (commands, rx) = mpsc::sync_channel::<Request>(0);
            let teardown = Teardown::default();
            let note = teardown.clone();
            let live = crate::live_report::LiveReporter::in_memory("gaudium", "test", "engine");
            let profile = live.profile_handle();
            let worker = thread::spawn(move || {
                let mut last = OwnerEnd::new(&note);
                let outcome = (|| -> Result<()> {
                    let first = rx.recv().unwrap();
                    live.begin_request(1, "K=0", "");
                    let r1 = finish_readouts(
                        Err(NotFinite.into()),
                        || Ok(Some(VisionReport { images: 1, ..Default::default() })),
                        || Ok(()),
                    );
                    assert!(last.finish_request(first.reply, r1, |s| live.end_request_with(s), || Ok(()))?.is_none());
                    let second = rx.recv().unwrap();
                    live.begin_request(1, "K=0", "");
                    let r2 = finish_readouts(
                        Ok(GenReport { generated_tokens: vec![5], ..Default::default() }),
                        || Ok(Some(VisionReport { images: 2, ..Default::default() })),
                        || Ok(()),
                    );
                    assert!(last.finish_request(second.reply, r2, |s| live.end_request_with(s), || Ok(()))?.is_none());
                    assert!(rx.recv().is_err());
                    Ok(())
                })();
                last.close(
                    true,
                    outcome,
                    HookSession { look: Some(|| {}), end: || Ok(()) },
                    || Ok::<_, &'static str>(()),
                    |_, _, _| {},
                )
                .map_err(|e| e.to_string())
            });
            let mut engine = test_verifier_engine(commands, worker, profile, teardown.clone());
            let rej = engine
                .generate_cancellable(&[1], &GenParams::default(), None, &mut |_| {})
                .unwrap_err();
            assert_eq!(rej, crate::engine::direct_batch_pick::NOT_FINITE);
            assert!(!engine.is_poisoned());
            let ok = engine
                .generate_cancellable(&[1], &GenParams::default(), None, &mut |_| {})
                .unwrap();
            assert_eq!(ok.generated_tokens, [5]);
            assert_eq!(engine.last_vision_report().unwrap().images, 2);
            drop(engine);
            assert_eq!(*teardown.lock().unwrap(), None);
        }

        // NotFinite + vision finalization failure delivers both causes before a blocked close and
        // preserves the fuller close chain (and after_session flags) once close completes.
        {
            let (commands, rx) = mpsc::sync_channel::<Request>(0);
            let (entered_tx, entered_rx) = mpsc::channel::<()>();
            let (release_tx, release_rx) = mpsc::channel::<()>();
            let flags = Arc::new(Mutex::new(None));
            let flags_w = flags.clone();
            let teardown = Teardown::default();
            let note = teardown.clone();
            let live = crate::live_report::LiveReporter::in_memory("gaudium", "test", "engine");
            let profile = live.profile_handle();
            let worker = thread::spawn(move || {
                let mut last = OwnerEnd::new(&note);
                let outcome = (|| -> Result<()> {
                    let request = rx.recv().unwrap();
                    live.begin_request(1, "K=0", "");
                    let readouts = finish_readouts(
                        Err(NotFinite.into()),
                        || Err("vision report failed".into()),
                        || Ok(()),
                    );
                    let _ = last.finish_request(request.reply, readouts, |s| live.end_request_with(s), || Ok(()))?;
                    Ok(())
                })();
                last.close(
                    true,
                    outcome,
                    HookSession {
                        look: Some(|| {}),
                        end: move || {
                            entered_tx.send(()).unwrap();
                            release_rx.recv().unwrap();
                            Err("session".into())
                        },
                    },
                    || Ok::<_, &'static str>(()),
                    move |outcome_err, retired_ok, closed_ok| {
                        *flags_w.lock().unwrap() = Some((outcome_err, retired_ok, closed_ok));
                    },
                )
                .map_err(|e| e.to_string())
            });
            let mut engine = test_verifier_engine(commands, worker, profile, teardown.clone());
            let expected_early = format!("{}; then vision report failed", crate::engine::direct_batch_pick::NOT_FINITE);
            let told = engine
                .generate_cancellable(&[1], &GenParams::default(), None, &mut |_| {})
                .unwrap_err();
            entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(told, expected_early);
            assert!(engine.is_poisoned());
            assert_eq!(teardown.lock().unwrap().as_deref(), Some(expected_early.as_str()));
            release_tx.send(()).unwrap();
            drop(engine);
            let full = teardown.lock().unwrap().clone().unwrap();
            assert_eq!(full, format!("{expected_early}; then Direct-SCAL close: session"));
            assert!(full.contains(&told));
            assert_eq!(*flags.lock().unwrap(), Some((true, true, false)));
        }

        // Pre-request admission/before_request error delivers before a panicking close.
        {
            let (commands, rx) = mpsc::sync_channel::<Request>(0);
            let teardown = Teardown::default();
            let note = teardown.clone();
            let live = crate::live_report::LiveReporter::in_memory("gaudium", "test", "engine");
            let profile = live.profile_handle();
            let worker = thread::spawn(move || {
                let mut last = OwnerEnd::new(&note);
                let outcome = (|| -> Result<()> {
                    let request = rx.recv().unwrap();
                    let _ = last.fail_request(request.reply, "before_request failed".into())?;
                    Ok(())
                })();
                last.close(
                    true,
                    outcome,
                    HookSession {
                        look: Some(|| {}),
                        end: || panic!("verifier session close panic"),
                    },
                    || Ok::<_, &'static str>(()),
                    |_, _, _| {},
                )
                .map_err(|e| e.to_string())
            });
            let mut engine = test_verifier_engine(commands, worker, profile, teardown.clone());
            let told = engine
                .generate_cancellable(&[1], &GenParams::default(), None, &mut |_| {})
                .unwrap_err();
            assert_eq!(told, "before_request failed");
            assert!(engine.is_poisoned());
            drop(engine);
            let full = teardown.lock().unwrap().clone().unwrap();
            assert_eq!(full, "before_request failed; then Direct-SCAL owner panicked");
            assert!(full.contains(&told));
        }
    }

    #[test]
    fn worker_accepts_only_loaded_widths_and_exclusive_fallback() {
        let mut p = GenParams::default();
        for k in [1, 3, 7] {
            p.spec_k = Some(k);
            assert_eq!(admit_for(&[11], &p, 7, true, KV_CHUNK).unwrap().0, k as usize);
        }
        p.non_speculative = true;
        assert!(admit_for(&[11], &p, 7, true, KV_CHUNK).is_err());
        p.spec_k = None;
        assert_eq!(admit_for(&[11], &p, 7, true, KV_CHUNK).unwrap().0, 0);
        p.non_speculative = false;
        for k in [2, 4, 8, 15, u64::MAX] {
            p.spec_k = Some(k);
            assert!(admit_for(&[11], &p, 7, true, KV_CHUNK).is_err());
        }
    }

    #[test]
    fn pinning_a_width_excludes_the_adaptive_policy_and_sweeps() {
        assert_eq!(pinned_width(&[]).unwrap(), None);
        for k in [1, 3, 7] {
            assert_eq!(pinned_width(&[k]).unwrap(), Some(k as usize));
        }
        for bad in [&[0][..], &[2], &[4], &[8], &[1, 3], &[3, 3], &[u64::MAX]] {
            assert!(pinned_width(bad).is_err());
        }
    }

    #[test]
    fn speculative_admission_separates_the_comparison_and_rejects_ignored_controls() {
        let params = GenParams::default();
        assert_eq!(admit(&[2], &params, 3).unwrap().0, 3);
        let mut p = params.clone();
        p.non_speculative = true;
        assert_eq!(admit(&[2], &p, 3).unwrap().0, 0);
        p = params.clone();
        p.force_draft_k = Some(7);
        assert!(admit(&[2], &p, 3).is_err());
        p = params.clone();
        p.temperature = 0.7;
        assert_eq!(admit(&[2], &p, 3).unwrap().0, 3);
        assert!(admit_for(&[2], &p, 3, true, 4096).is_err());
        p.temperature = f32::NAN;
        assert!(admit(&[2], &p, 3).is_err());
        p = params.clone();
        // what reads one row a step runs at K=0 locally, and is the parent's work for a worker
        p.force_tokens = Some(vec![7]);
        let mut checked = params.clone();
        checked.sample_check = true;
        for r in [&p, &checked] {
            for k in [0, 3] {
                assert_eq!(admit(&[2], r, k).unwrap().0, 0);
                assert!(admit_for(&[2], r, k, true, 4096).is_err());
            }
        }
        // a verifier without a drafter runs at K=0 and refuses a width
        assert_eq!(admit(&[2], &params, 0).unwrap().0, 0);
        for k in [1, 3, 7] {
            let mut pinned = params.clone();
            pinned.spec_k = Some(k);
            assert!(admit(&[2], &pinned, 0).is_err());
            assert!(admit_for(&[2], &pinned, 0, true, 4096).is_err());
        }
        p = params.clone();
        p.logprobs = Some(crate::logprobs::LogprobTap::new(0));
        assert_eq!(admit(&[2], &p, 3).unwrap().0, 3);
        assert!(admit_for(&[2], &p, 3, true, 4096).is_err());
        // penalties, logit_bias, a grammar: the drafter with host picks locally, refused by a
        // worker (its parent picks)
        p = params.clone();
        p.penalties.presence = 0.5;
        assert!(p.host_picked());
        assert_eq!(admit(&[2], &p, 3).unwrap().0, 3);
        p.non_speculative = true;
        assert_eq!(admit(&[2], &p, 3).unwrap().0, 0);
        p.non_speculative = false;
        assert!(admit_for(&[2], &p, 3, true, 4096).is_err());
        assert!(admit(&[], &params, 3).is_err());
        assert!(admit(&[248320], &params, 3).is_err());

        // Block verifier admission accepts per-request steering (for both K=0 and DFlash2,
        // local and remote), while the 1-row diagnostic step::admit still refuses it.
        p = params.clone();
        p.steer = Some(crate::steer::Request::new(Some(crate::steer::Ask {
            enabled: Some(true),
            mode: Some(crate::steer::Mode::Manual),
            alpha: Some(2.0),
        })));
        assert_eq!(admit(&[2], &p, 3).unwrap().0, 3);
        assert_eq!(admit(&[2], &p, 0).unwrap().0, 0);
        assert_eq!(admit_for(&[2], &p, 3, true, 4096).unwrap().0, 3);
        assert!(step::admit(&[2], &p).is_err());
    }
}

/// Off-card: the block verifier of every target format plans, proves and
/// authenticates its libraries on the real checkpoint, drafter and objects.
#[cfg(test)]
#[test]
#[ignore = "needs GAUDIUM_QWEN4_DIR, GAUDIUM_DFLASH2_DIR and GAUDIUM_KERNELS"]
fn verifier_plans_every_target_format_on_the_release_objects() -> Result<()> {
    let var = |k: &str| std::env::var(k).map(PathBuf::from).map_err(|e| format!("{k}: {e}"));
    let (model, drafter, kernels) = (var("GAUDIUM_QWEN4_DIR")?, var("GAUDIUM_DFLASH2_DIR")?, var("GAUDIUM_KERNELS")?);
    let base = crate::engine::model_spec(&model)?;
    // FP8 with one kind of matrix, and with a few layers, in BF16
    let every = |site: &str| (0..base.n_layers as usize).map(|l| format!("L{l}_{site}")).collect::<std::collections::BTreeSet<_>>();
    let some = ["L0_h", "L0_core", "L0_h2", "L3_core", "L7_h2", "L39_h", "L0_me", "L5_me", "L39_me"].map(str::to_owned).into();
    let forms = [("bf16", false, false, Default::default()), ("fp8", true, true, Default::default()), ("hybrid", false, true, Default::default()),
        ("fp8, BF16 h", true, true, every("h")), ("fp8, BF16 core", true, true, every("core")), ("fp8, BF16 h2", true, true, every("h2")), ("fp8, some BF16", true, true, some)];
    for (label, dense, experts, kept) in forms {
        let mut spec = base.clone();
        spec.bf16_sites = kept;
        spec.moe_routed = true;
        spec.fp8_weights = dense;
        spec.fp8_moe_experts = experts;
        for (ctx, draft) in [4096, 8192, 262_144, 1_048_576].into_iter().flat_map(|c| [(c, Some(&*drafter)), (c, None)]) {
            let name = if draft.is_some() { "DFlash2" } else { "no drafter" };
            let setup = Setup::build(&spec, &kernels, draft, ctx, None, None, 0, Parked::default(), None, None)
                .map_err(|e| format!("{label} {name} {ctx}: {e}"))?;
            let gib = setup.report.totals().map(|b| format!("{:.2}", b as f64 / (1u64 << 30) as f64));
            eprintln!("PLAN {label} {name} ctx={ctx} [weights, kv, state, scratch, other] GiB = {gib:?}");
        }
    }
    Ok(())
}

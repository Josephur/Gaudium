//! Optional DFlash2 or host seed owner for the BF16 Reports token schedule.
use super::super::multi::live::{Setup, Taps};
use super::*;
use crate::{core::budget::SequenceBudget, engine::qwen3::spec::SpecMethod};

pub(super) struct Config {
    root: Option<PathBuf>,
    max_ctx: u64,
    pinned: Option<usize>,
    /// Prompt positions kept for reuse (`--prefix-cache`).
    slots: u64,
}

impl Config {
    pub(super) fn info(&self) -> crate::engine::qwen3::spec::readout::SpecInfo {
        crate::engine::qwen3::spec::readout::SpecInfo {
            method: if self.root.is_some() { "dflash2" } else { "dfusion" },
            draft_k: self.pinned.map_or_else(|| vec![7, 3, 1], |k| vec![k as u64]),
            samples: true, tree: None,
            drafter_matrix: self.root.as_ref().map(|_| crate::synapse::ffi::SynDataType::Bf16),
        }
    }
    pub(super) fn max_k(&self) -> usize {
        self.pinned.unwrap_or(7)
    }
}

fn pinned_width(widths: &[u64]) -> Reply<Option<usize>> {
    match widths {
        [] => Ok(None),
        [n @ (1 | 3 | 7)] => Ok(Some(*n as usize)),
        _ => Err("Direct Qwen4 takes one --draft-k of 1, 3 or 7".into()),
    }
}

pub(super) fn validate(
    cfg: &EngineConfig,
    options: super::super::Options,
    restricted: bool,
) -> Reply<Option<Config>> {
    let Some(s) = &cfg.spec else { return Ok(None) };
    let (root, pinned) = match &s.method {
        SpecMethod::DFlash2 { draft_model } => (Some(draft_model.clone()), pinned_width(&s.draft_k)?),
        SpecMethod::DFusion => (None, Some(pinned_width(&s.draft_k)?.unwrap_or(7))),
        _ => return Err("Direct Qwen4 supports DFlash2 or a DFusion seed".into()),
    };
    if restricted
        || cfg.q4_save_prefill.is_some()
        || !cfg.step.profile.is_empty()
        || options.reader != Reader::G2r1Reports
        || options.schedule != Schedule::Token
    {
        return Err("Direct block verification needs --q4-direct-plan token and --q4-direct-g2r1 reports without captures or profiling. Use a routed alias for NIC taps".into());
    }
    Ok(Some(Config {
        root,
        max_ctx: cfg.max_ctx,
        pinned,
        slots: prefix_slots(cfg),
    }))
}

/// The drafter, the memory plan and the bytes of one kept prompt position of a block verifier.
pub(in crate::engine::qwen4::direct) fn dflash_plan(
    options: super::super::Options,
    cfg: &EngineConfig,
    spec: &ModelSpec,
    taps: Option<&DirectPlan>,
) -> Reply<(Option<PathBuf>, crate::engine::mem_report::MemReport, u64)> {
    let plan = validate(cfg, options, false)?.ok_or("missing DFlash2 model")?;
    if plan.root.is_some() && plan.pinned.is_some() {
        return Err("Direct serving chooses DFlash2 width per request".into());
    }
    // The parent validates the very same graphs and reservations as the child.
    let setup =
        Setup::build(spec, &cfg.kernels_dir, plan.root.as_deref(), plan.max_ctx, taps, vision_site(cfg)?.as_ref().map(|(_, site)| site), plan.slots).map_err(|e| e.to_string())?;
    let kept = setup.kept_bytes();
    Ok((plan.root, setup.report, kept))
}

#[cfg(test)]
fn admit(prompt: &[i32], p: &GenParams, k: usize) -> Reply<(usize, SequenceBudget)> {
    admit_for(prompt, p, k, false, KV_CHUNK)
}

pub(super) fn admit_for(
    prompt: &[i32],
    p: &GenParams,
    k: usize,
    remote: bool,
    max_ctx: u64,
) -> Reply<(usize, SequenceBudget)> {
    if (remote && p.temperature != 0.0)
        // (a worker's parent owns the picks; a local request with penalties, logit_bias or a
        // grammar runs at K=0 with the host's pick below)
        || (remote && (p.host_picked() || p.force_tokens.is_some() || p.logprobs.is_some()))
        || p.sample_check
        || (!remote && p.insight.is_some())
        || p.ghost.is_some()
        || p.steer.is_some()
    {
        return Err("Direct block verification needs a request without steering or diagnostics, and a worker one whose picks its parent makes".into());
    }
    let mut base = p.clone();
    base.force_draft_k = None;
    base.spec_k = None;
    let budget = step::admit_at(prompt, &base, max_ctx)?;
    if remote {
        // TODO(rusty-bends-overhaul): the parent owns the sampling parameters.
        // A worker receives a width and asks for one target pick per committed row.
        if p.force_draft_k.is_some() || p.k0_plain || (p.non_speculative && p.spec_k.is_some()) {
            return Err("incompatible DFlash2 worker controls".into());
        }
        let pin = if p.non_speculative {
            0
        } else {
            p.spec_k.unwrap_or(k as u64)
        };
        if !matches!(pin, 0 | 1 | 3 | 7) || pin > k as u64 {
            return Err("invalid Direct DFlash2 worker width".into());
        }
        return Ok((pin as usize, budget));
    }
    // TODO(rusty-bends-overhaul): a host-picked local request keeps the drafter; its reader picks each verified row in order.
    // (a reference stream is scored one row at a time)
    let width = if p.non_speculative || p.k0_plain || p.spec_k == Some(0) || p.force_tokens.is_some() {
        0
    } else {
        if p.spec_k.is_some_and(|x| x != k as u64) || p.force_draft_k.is_some_and(|x| x != k as u64)
        {
            return Err("the requested DFlash2 width differs from the loaded width".into());
        }
        k
    };
    Ok((width, budget))
}

pub(super) fn run(
    spec: ModelSpec,
    load: Load,
    cfg: Config,
    ready: SyncSender<(Ledger, ProfileHandle)>,
    requests: Receiver<Request>,
) -> Result<()> {
    let root = &load.model;
    let setup = Setup::build(&spec, &load.kernels, cfg.root.as_deref(), cfg.max_ctx, load.taps.as_ref(), load.vision.as_ref().map(|(_, site)| site), cfg.slots)?;
    let store = SafetensorsStore::open(root)?;
    let json = crate::json::parse_json(&std::fs::read_to_string(root.join("config.json"))?)?;
    let ple = HostPle::open(
        root,
        &store,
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
    let (_exclusive, lease) = Lease::acquire_for(remote.and_then(|r| r.queue_member))?;
    if let Some(r) = remote {
        r.inherit_queue_membership();
    }
    let live = crate::live_report::LiveReporter::for_active_device(root);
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
    let outcome = (|| -> Result<()> {
        lease.verify()?;
        load.options.reader.configure(&mut session, load.verbose)?;
        configure_token(&mut session, load.verbose)?;
        setup.report.log_plan();
        setup.report.publish_live(&live);
        session.install_h6(&coefficients).map_err(|e| format!("Direct H6 install: {e}"))?;
        let mut owner = setup.load(&mut session, &lease, &live, &ple, &store, &spec, &load.fp8, load.vision, &load.kernels)?;
        owner.verify()?;
        taps = load
            .taps
            .map(|plan| owner.bind_taps(plan, &verified, &load.kernels, &load.model))
            .transpose()?;
        owner.add_prompt_widths(&setup)?;
        if let Some((store, weights)) = &load.store {
            owner.keep_on_disk(store, weights, &load.kernels, &load.model, cfg.root.as_deref())?;
        }
        owner.verify()?;
        lease.before_program()?;
        live.set_phase("idle", "Direct block verifier ready");
        ready
            .send((setup.report.totals(), live.profile_handle()))
            .map_err(|_| "Direct load cancelled")?;
        for request in requests {
            let (k, budget) = admit_for(
                &request.prompt,
                &request.params,
                cfg.max_k(),
                remote.is_some(),
                cfg.max_ctx,
            )?;
            let done = owner.generate(
                &request.prompt,
                &request.images,
                &request.params,
                k,
                cfg.pinned.is_none()
                    && k != 0
                    && request.params.force_draft_k.is_none()
                    && request.params.spec_k.is_none(),
                budget,
                remote,
                taps.as_mut(),
                || request.cancel.load(Ordering::Relaxed) || crate::signals::term_requested(),
                |id| request.token(id),
            );
            if let Some(stats) = owner.prefix_stats() {
                *load.stats.lock().unwrap_or_else(|e| e.into_inner()) = Some(stats);
            }
            let vision = owner.finish_vision()?;
            if let Some(t) = taps.as_mut() {
                t.finish()?;
            }
            live.end_request_with(match &done {
                Ok(r) if r.stopped_by_cancel => "cancelled",
                Ok(_) => "done",
                Err(_) => "error",
            });
            match done {
                Ok(report) => {
                    if let Some(v) = vision {
                        let _ = request.reply.send(Ok(Event::Vision(v)));
                    }
                    let _ = request.reply.send(Ok(Event::Complete(Box::new(report))));
                }
                Err(e) => {
                    if e.is::<PickRejected>() {
                        // A rejected host pick follows a complete drain. The
                        // next request starts with fresh state, even after EOS.
                        owner.verify()?;
                        let _ = request.reply.send(Ok(Event::Rejected(e.to_string())));
                        continue;
                    }
                    let _ = request.reply.send(Err(e.to_string()));
                    return Err(e);
                }
            }
        }
        owner.verify()
    })();
    live.set_phase("closing", "releasing Direct-SCAL block verifier");
    let outcome = match taps.map(Taps::close).transpose() {
        Ok(_) => outcome,
        Err(e) => Err(failed_close(&load.teardown, format!("Direct NIC close: {e}")).into()),
    };
    if let Err(e) = session.close() {
        let message = match outcome {
            Ok(()) => format!("Direct-SCAL close: {e}"),
            Err(err) => format!("{err}, Direct-SCAL close: {e}"),
        };
        return Err(failed_close(&load.teardown, message).into());
    }
    outcome
}

#[cfg(test)]
mod tests {
    use super::*;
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
        p.force_tokens = Some(vec![7]);
        assert_eq!(admit(&[2], &p, 3).unwrap().0, 0);
        assert!(admit_for(&[2], &p, 3, true, 4096).is_err());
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
    for (label, dense, experts) in [("bf16", false, false), ("fp8", true, true), ("hybrid", false, true)] {
        let mut spec = base.clone();
        spec.moe_routed = true;
        spec.fp8_weights = dense;
        spec.fp8_moe_experts = experts;
        for ctx in [4096, 8192, 262_144, 1_048_576] {
            let setup = Setup::build(&spec, &kernels, Some(&drafter), ctx, None, None, 0)
                .map_err(|e| format!("{label} {ctx}: {e}"))?;
            let gib = setup.report.totals().map(|b| format!("{:.2}", b as f64 / (1u64 << 30) as f64));
            eprintln!("PLAN {label} ctx={ctx} [weights, kv, state, scratch, other] GiB = {gib:?}");
        }
    }
    Ok(())
}

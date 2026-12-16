//! Optional DFlash2 owner for the BF16 Reports token schedule.
use super::super::multi::live::{Setup, Taps};
use super::*;
use crate::{core::budget::SequenceBudget, engine::qwen3::spec::SpecMethod};

pub(super) struct Config {
    root: PathBuf,
    pinned: Option<usize>,
}

impl Config {
    pub(super) fn max_k(&self) -> usize {
        self.pinned.unwrap_or(7)
    }
}

fn pinned_width(widths: &[u64]) -> Reply<Option<usize>> {
    match widths {
        [] => Ok(None),
        [n @ (1 | 3 | 7)] => Ok(Some(*n as usize)),
        _ => Err("Direct DFlash2 takes one --draft-k of 1, 3 or 7".into()),
    }
}

pub(super) fn validate(
    cfg: &EngineConfig,
    options: super::super::Options,
    restricted: bool,
) -> Reply<Option<Config>> {
    let Some(s) = &cfg.spec else { return Ok(None) };
    let SpecMethod::DFlash2 { draft_model } = &s.method else {
        return Err("Direct Qwen4 supports only DFlash2 speculation".into());
    };
    if restricted
        || cfg.prefix_slots != 0
        || cfg.q4_save_prefill.is_some()
        || !cfg.step.profile.is_empty()
        || options.reader != Reader::G2r1Reports
        || options.schedule != Schedule::Token
    {
        return Err("Direct DFlash2 needs --q4-direct-plan token and --q4-direct-g2r1 reports without prefix cache, captures or profiling. Use a routed alias for NIC taps".into());
    }
    Ok(Some(Config {
        root: draft_model.clone(),
        pinned: pinned_width(&s.draft_k)?,
    }))
}

pub(in crate::engine::qwen4::direct) fn dflash_plan(
    options: super::super::Options,
    cfg: &EngineConfig,
    spec: &ModelSpec,
    taps: Option<&DirectPlan>,
) -> Reply<(PathBuf, crate::engine::mem_report::MemReport)> {
    let plan = validate(cfg, options, false)?.ok_or("missing DFlash2 model")?;
    if plan.pinned.is_some() {
        return Err("Direct serving chooses DFlash2 width per request".into());
    }
    // The parent validates the very same graphs and reservations as the child.
    let setup =
        Setup::build(spec, &cfg.kernels_dir, &plan.root, taps).map_err(|e| e.to_string())?;
    Ok((plan.root, setup.report))
}

#[cfg(test)]
fn admit(prompt: &[i32], p: &GenParams, k: usize) -> Reply<(usize, SequenceBudget)> {
    admit_for(prompt, p, k, false)
}

pub(super) fn admit_for(
    prompt: &[i32],
    p: &GenParams,
    k: usize,
    remote: bool,
) -> Reply<(usize, SequenceBudget)> {
    if p.temperature != 0.0
        || p.force_tokens.is_some()
        || p.host_picked()
        || p.logprobs.is_some()
        || p.sample_check
        || (!remote && p.insight.is_some())
        || p.ghost.is_some()
        || p.steer.is_some()
    {
        return Err("Direct DFlash2 requires unforced greedy text without steering, sampling, penalties or diagnostics".into());
    }
    let mut base = p.clone();
    base.force_draft_k = None;
    base.spec_k = None;
    let budget = step::admit(prompt, &base)?;
    if remote {
        // TODO(rusty-bends-overhaul): only the parent may pick from a row.
        // It uses the one-row replay continuation and never speculative rows.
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
    let width = if p.non_speculative || p.k0_plain || p.spec_k == Some(0) {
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
    let setup = Setup::build(&spec, &load.kernels, &cfg.root, load.taps.as_ref())?;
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
    live.set_phase("loading", "opening Direct-SCAL DFlash2");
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
        session.install_h6(&coefficients)?;
        let mut owner = setup.load(&mut session, &lease, &live, &ple, &store, &spec)?;
        owner.verify()?;
        taps = load
            .taps
            .map(|plan| owner.bind_taps(plan, &verified, &load.kernels))
            .transpose()?;
        lease.verify()?;
        live.set_phase("idle", "Direct DFlash2 ready");
        ready
            .send((setup.report.totals(), live.profile_handle()))
            .map_err(|_| "Direct load cancelled")?;
        for request in requests {
            let (k, budget) = admit_for(
                &request.prompt,
                &request.params,
                cfg.max_k(),
                remote.is_some(),
            )?;
            if k != 0 && remote.is_some_and(|r| r.needs_row()) {
                return Err("host pick requires Direct K=0".into());
            }
            let done = owner.generate(
                &request.prompt,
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
    live.set_phase("closing", "releasing Direct-SCAL DFlash2");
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
            assert_eq!(admit_for(&[11], &p, 7, true).unwrap().0, k as usize);
        }
        p.non_speculative = true;
        assert!(admit_for(&[11], &p, 7, true).is_err());
        p.spec_k = None;
        assert_eq!(admit_for(&[11], &p, 7, true).unwrap().0, 0);
        p.non_speculative = false;
        for k in [2, 4, 8, 15, u64::MAX] {
            p.spec_k = Some(k);
            assert!(admit_for(&[11], &p, 7, true).is_err());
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
        assert!(admit(&[2], &p, 3).is_err());
        p = params.clone();
        p.force_tokens = Some(vec![7]);
        assert!(admit(&[2], &p, 3).is_err());
        assert!(admit(&[], &params, 3).is_err());
        assert!(admit(&[248320], &params, 3).is_err());
    }
}

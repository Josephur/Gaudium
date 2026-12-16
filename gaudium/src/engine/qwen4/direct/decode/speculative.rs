//! Optional DFlash2 owner for the BF16 Reports token schedule.
use super::super::multi::live::Setup;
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
        return Err("Direct DFlash2 needs standalone --generate, --q4-direct-plan token and --q4-direct-g2r1 reports without prefix cache, captures, NIC taps or profiling".into());
    }
    Ok(Some(Config {
        root: draft_model.clone(),
        pinned: pinned_width(&s.draft_k)?,
    }))
}

pub(super) fn admit(prompt: &[i32], p: &GenParams, k: usize) -> Reply<(usize, SequenceBudget)> {
    if p.temperature != 0.0
        || p.force_tokens.is_some()
        || p.host_picked()
        || p.logprobs.is_some()
        || p.sample_check
        || p.insight.is_some()
        || p.ghost.is_some()
        || p.steer.is_some()
    {
        return Err("Direct DFlash2 requires unforced greedy text without steering, sampling, penalties or diagnostics".into());
    }
    let mut base = p.clone();
    base.force_draft_k = None;
    base.spec_k = None;
    let budget = step::admit(prompt, &base)?;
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
    let setup = Setup::build(&spec, &load.kernels, &cfg.root)?;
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
    let (_exclusive, lease) = Lease::acquire_for(None)?;
    let live = crate::live_report::LiveReporter::for_active_device(root);
    live.set_phase("loading", "opening Direct-SCAL DFlash2");
    let mut session = load.options.reader.open(setup.config)?;
    let outcome = (|| -> Result<()> {
        lease.verify()?;
        load.options.reader.configure(&mut session, load.verbose)?;
        configure_token(&mut session, load.verbose)?;
        setup.report.log_plan();
        setup.report.publish_live(&live);
        session.install_h6(&coefficients)?;
        let mut owner = setup.load(&mut session, &lease, &live, &ple, &store, &spec)?;
        owner.verify()?;
        live.set_phase("idle", "Direct DFlash2 ready");
        ready
            .send((setup.report.totals(), live.profile_handle()))
            .map_err(|_| "Direct load cancelled")?;
        for request in requests {
            let (k, budget) = admit(&request.prompt, &request.params, cfg.max_k())?;
            let done = owner.generate(
                &request.prompt,
                &request.params,
                k,
                cfg.pinned.is_none()
                    && k != 0
                    && request.params.force_draft_k.is_none()
                    && request.params.spec_k.is_none(),
                budget,
                || request.cancel.load(Ordering::Relaxed) || crate::signals::term_requested(),
                |id| request.token(id),
            );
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
                    let _ = request.reply.send(Err(e.to_string()));
                    return Err(e);
                }
            }
        }
        owner.verify()
    })();
    live.set_phase("closing", "releasing Direct-SCAL DFlash2");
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

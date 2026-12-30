//! Load the same one-lane K=0 verifier that serves greedy text.
use super::*;
use crate::engine::{
    qwen4::direct::Options,
    rapid_family::{self, Budget, Config},
};

fn options() -> Reply<Options> {
    Options::choose(None, None, false)
}

fn load(c: &Config) -> Result<(ModelSpec, Load, EngineConfig)> {
    let mut cfg = c.engine_config()?;
    cfg.max_ctx = cfg.max_ctx.next_multiple_of(KV_CHUNK);
    let mut spec = crate::engine::model_spec(&c.model)?;
    rapid_family::check_tokens(&c.tokens, spec.vocab)?;
    let options = options()?;
    let diagnostic = options.diagnostic(&cfg, false, false, false);
    let fp8 = direct_precision(&cfg, &mut spec, diagnostic)?;
    let cfg = options.kept_config(&spec, &cfg, false)?;
    let load = Load {
        model: c.model.clone(),
        kernels: c.kernels.clone(),
        h6: c.h6.clone(),
        options,
        fp8,
        diagnostic,
        batch: None,
        vision: None,
        remote: None,
        taps: None,
        capture: None,
        prefix_slots: cfg.prefix_slots,
        store: None,
        stats: Default::default(),
        teardown: Default::default(),
        nic: None,
        readout: None,
        resume: None,
        save: None,
        verbose: false,
        profile: vec![],
        ple_tier: Default::default(),
        ple_prefix_reserve: None,
        steer: None,
        hbm_limit: Some(crate::engine::direct_hbm::limit_for(&cfg)?),
        calib: None,
    };
    Ok((spec, load, cfg))
}

pub(crate) fn check(c: &Config) -> Reply<Budget> {
    (|| -> Result<_> {
        let (spec, load, cfg) = load(c)?;
        let (_, report) = speculative::Planner::new(load.options, &spec, None, false).plan(&cfg)?;
        let total = report.total_bytes();
        let [weights, kv, state, scratch, _] = report.totals();
        let arena = weights + kv + state + scratch;
        Ok(Budget {
            blocks: spec.n_layers as usize,
            usable: c.usable,
            arena,
            weights,
            overhead: total.checked_sub(arena).ok_or("short Qwen4 memory plan")?,
        })
    })()
    .map_err(|e| e.to_string())
}
pub(crate) fn run(c: &Config) -> Reply<()> {
    crate::engine::qwen4_ple::plan_direct_ple_dir(&c.model, Some("ram".parse()?), None)
        .map_err(|e| format!("Rapid requires the Qwen4 PLE table in RAM: {e}"))?;
    crate::signals::register_direct()?;
    load(c)
        .and_then(|(spec, load, cfg)| {
            let plan = speculative::verifier_config(load.options, &cfg, false)?;
            rapid_family::recording(|| {
                speculative::run(
                    spec,
                    load,
                    plan,
                    mpsc::sync_channel(0).0,
                    mpsc::sync_channel(0).1,
                    Some(c),
                )
            })
        })
        .map_err(|e| e.to_string())
}

#[test]
fn rapid_uses_the_serving_verifier_without_a_drafter() {
    let cfg = EngineConfig::new(PathBuf::new(), PathBuf::new());
    let options = options().unwrap();
    assert_eq!(options, Options::TOKEN);
    assert!(options.diagnostic(&cfg, false, false, false).is_none());
    assert_eq!(
        speculative::verifier_config(options, &cfg, false).unwrap().max_k(),
        0
    );
}

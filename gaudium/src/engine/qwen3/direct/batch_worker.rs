//! Worker subprocess of several lanes of the Qwen3 family on Direct-SCAL (`--parallel 2..=64`).
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::engine;
use crate::engine::{
    direct_batch_worker::{self, Environment, Features, Reply, WorkerProfile},
    direct_owner,
    insight::direct::link::Ask,
    EngineConfig, GenEngine,
};
use std::path::Path;

const PROFILE: WorkerProfile = WorkerProfile {
    version: u64::from_le_bytes(*b"Q3BDRAW5"),
    worker_arg: "--q3-direct-batch-worker",
    long_name: "Qwen3.8 Direct batch",
    short_name: "Q3",
    dense_conversion: true,
    predicted_position: true,
    environment: Environment::Stock,
};

/// The worker of a model: one with routed experts opens on the images that route them.
// TODO(proof #1217): a worker that routes experts never opens the stock MME image.
fn profile(moe: bool) -> WorkerProfile {
    WorkerProfile { environment: if moe { Environment::Routed } else { Environment::Stock }, ..PROFILE }
}

/// The options several lanes of the Qwen3 family take. They also keep an FP8 K/V and an FP8
/// output layer. An FP8 checkpoint takes its scales without `--precision`, as it does on one lane. They draft with the block drafters of one lane
/// and read images.
// TODO(proof #1217): every format and drafter that passes reaches the worker.
pub(crate) fn options(cfg: &EngineConfig) -> Reply<()> {
    use crate::{engine::{fp8_graph::WeightPrecision, lm_head::LmHeadPrecision, qwen3::spec::SpecMethod}, decisions::KvDtype};
    if !cfg.spec.as_ref().is_none_or(|s| matches!(s.method, SpecMethod::DSpine { .. } | SpecMethod::DFlash2 { .. })) {
        return Err("the Direct Qwen3 batch drafts with DSpine or DFlash2 only".into());
    }
    let kv_dtype = if cfg.kv_dtype == KvDtype::KvFp8 { KvDtype::KvBf16 } else { cfg.kv_dtype };
    let scales = cfg.fp8_act.is_some() || cfg.fp8_cache.is_some();
    let native = cfg.precision == WeightPrecision::Auto && scales && crate::engine::model_spec(&cfg.model_dir)?.fp8_quantized;
    let precision = if native { WeightPrecision::Fp8 } else { cfg.precision };
    let lm_head = if cfg.lm_head == LmHeadPrecision::Fp8 { LmHeadPrecision::Bf16 } else { cfg.lm_head };
    // (the owner of the lanes refuses FP8 values and an output layer that its model does not take)
    direct_batch_worker::lanes_options(&EngineConfig { kv_dtype, kv_fp8_values: None, lm_head, precision, spec: None, vision_max_patches: 0, ..cfg.clone() }, false, true)
}

/// What a start of several lanes is refused for before its worker is started: the options its worker is
/// not told ([`options`]) and what the owner admits ([`engine::admit_load`]). `nic`: whether it is given a
/// staged NIC profile.
pub(crate) fn admit_load(cfg: &EngineConfig, nic: bool) -> Reply<()> {
    options(cfg)?;
    engine::admit_load(cfg, nic)
}

/// Starts the worker of several lanes, on the staged NIC profile `nic` if one is given.
pub(crate) fn start_with_grant(
    cfg: &EngineConfig,
    h6: &Path,
    nic: Option<&Path>,
    grant: direct_owner::Grant<'_>,
) -> Reply<Box<dyn GenEngine>> {
    crate::engine::direct_hbm::check_single_worker_placement(cfg)?;
    options(cfg)?;
    let moe = crate::engine::model_spec(&cfg.model_dir)?.is_moe();
    let _radar_caps = crate::engine::insight::direct::profile::enter_profile_lazy(|| {
        if moe {
            nic.and_then(|_| direct_owner::routed_nic_root())
        } else {
            nic.map(Path::to_path_buf)
        }
    });
    let vision = engine::vision(cfg)?;
    let images = vision.is_some();
    // (the worker keeps the positions and has the shelves it is told, and the resolved HBM cap when placed by PCI)
    let mut cfg = engine::kept_config(cfg, nic.is_some())?;
    if cfg.cards.is_some() || cfg.hbm_limit_bytes.is_some() {
        cfg.hbm_limit_bytes = crate::engine::direct_hbm::limit_opt_for(&cfg)?;
    }
    let cfg = &cfg;
    let taps = engine::taps_of(cfg, nic.is_some())?;
    let taps = taps.as_ref().map(|plan| Ask::selected(Some(plan), cfg.probes_file.as_deref())).transpose().map_err(|e| e.to_string())?;
    // (the worker plans what is settled here: the one width that several lanes verify together)
    let drafter = engine::drafting(cfg)?;
    let mut cfg = cfg.clone();
    if let (Some(setup), Some(d)) = (&mut cfg.spec, &drafter) {
        setup.draft_k = d.draft_k.clone();
    }
    let cfg = &cfg;
    // (the images that route experts are the ones with taps too, in a copy with more room for commands)
    let features = Features { drafter, lanes_draft: true, staged: nic.filter(|_| !moe), taps, vision, lanes_media: true, lanes_taps: true, ..Default::default() };
    direct_batch_worker::start_featured(profile(moe), cfg, h6, features, grant, |cfg, _| {
        let report = engine::serving_plans(cfg, nic.is_some(), Some(images))?.pop().ok_or("missing Direct plan")?;
        let total = report.total_bytes();
        // (the weights' format goes to the worker with it)
        Ok((engine::proposals(cfg)?.2, report, total))
    })
}

/// The load that a worker reads from what its parent sends for `cfg`.
#[cfg(test)]
pub(in crate::engine) fn told(cfg: &EngineConfig) -> Reply<EngineConfig> {
    options(cfg)?;
    let mut cfg = cfg.clone();
    if let (Some(d), Some(setup)) = (engine::drafting(&cfg)?, &mut cfg.spec) {
        setup.draft_k = d.draft_k;
    }
    direct_batch_worker::told(PROFILE, &cfg, &engine::proposals(&cfg)?.2)
}

pub fn serve_worker() -> Reply<()> {
    direct_batch_worker::serve_worker_in(PROFILE, |o, serve| engine::serve_lanes(o.cfg, o.h6, o.parent, serve))
}

#[test]
fn batch_wire_qwen3_profile_preserved() {
    assert_eq!(PROFILE.version, u64::from_le_bytes(*b"Q3BDRAW5"));
    assert_eq!(PROFILE.worker_arg, "--q3-direct-batch-worker");
    assert_eq!(PROFILE.long_name, "Qwen3.8 Direct batch");
    assert_eq!(PROFILE.short_name, "Q3");
    assert!(profile(false).environment == Environment::Stock && PROFILE.dense_conversion);
    assert!(profile(true).environment == Environment::Routed && profile(true).version == PROFILE.version);
}

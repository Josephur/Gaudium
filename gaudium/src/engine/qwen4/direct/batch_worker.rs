//! Worker subprocess for routed multi-lane Qwen 4 35B-A3B Direct-SCAL serving (`--parallel 2..=64`).
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::multi::live::lanes;
use crate::engine::{
    direct_batch_worker::{self, Environment, Features, Reply, WorkerProfile},
    direct_owner,
    insight::direct::link::Ask,
    EngineConfig,
    GenEngine,
};
use crate::engine::shared::spec::SpecInfo;
use std::path::Path;

const PROFILE: WorkerProfile = WorkerProfile {
    version: u64::from_le_bytes(*b"Q4BDRAW2"),
    worker_arg: "--q4-direct-batch-worker",
    long_name: "Qwen4 Direct batch",
    short_name: "Q4",
    dense_conversion: true,
    predicted_position: false,
    environment: Environment::Inherited,
};

pub(crate) use lanes::serving_lanes;

pub fn start(cfg: &EngineConfig, h6: &Path) -> Reply<Box<dyn GenEngine>> {
    start_with_grant(cfg, h6, None, None)
}

pub(crate) fn start_with_grant(
    cfg: &EngineConfig,
    h6: &Path,
    profile: Option<&Path>,
    grant: direct_owner::Grant<'_>,
) -> Reply<Box<dyn GenEngine>> {
    crate::engine::direct_hbm::check_single_worker_placement(cfg)?;
    crate::engine::qwen4_ple::plan_direct_ple(cfg)?;
    let mut cfg = cfg.clone();
    let drafter = cfg.spec.as_mut().map(|spec| {
        spec.draft_k = lanes::DRAFTS.to_vec();
        SpecInfo { method: "dflash2", draft_k: spec.draft_k.clone(), samples: crate::engine::qwen4::DIRECT_DRAFTING.samples, tree: None, drafter_matrix: Some(crate::graph::DataType::Bf16) }
    });
    let spec = crate::engine::model_spec(&cfg.model_dir)?;
    let taps = lanes::readers(&cfg, &spec, profile.is_some())?;
    let taps = taps.as_ref().map(|plan| Ask::selected(Some(plan), cfg.probes_file.as_deref())).transpose().map_err(|e| e.to_string())?;
    let _ = super::decode::validate_steer(&cfg, &spec, false)?;
    // (the worker has the shelves it is told, and the resolved HBM cap when placed by PCI)
    let mut cfg = lanes::told(&cfg, profile.is_some())?;
    if cfg.cards.is_some() || cfg.hbm_limit_bytes.is_some() {
        cfg.hbm_limit_bytes = Some(crate::engine::direct_hbm::limit_for(&cfg)?);
    }
    let features = Features { staged: profile, taps, lanes_taps: true, drafter, lanes_draft: true, vision: lanes::image_input(&cfg)?, lanes_media: true, ..Default::default() };
    direct_batch_worker::start_featured(PROFILE, &cfg, h6, features, grant, |cfg, lanes| {
        let report = lanes::report(&EngineConfig { lanes, ..cfg.clone() }, profile.is_some())?;
        if let Some(note) = super::decode::quality_note(&report.0) {
            eprintln!("[gaudium] Qwen4 Direct: {note}");
        }
        Ok(report)
    })
}

pub fn serve_worker() -> Reply<()> {
    direct_batch_worker::serve_worker_in(PROFILE, |o, serve| lanes::serve(o.cfg, o.h6, o.parent, serve))
}

#[test]
fn batch_wire_qwen4_profile_preserved() {
    assert_eq!(PROFILE.version, u64::from_le_bytes(*b"Q4BDRAW2"));
    assert_eq!(PROFILE.worker_arg, "--q4-direct-batch-worker");
    assert_eq!(PROFILE.long_name, "Qwen4 Direct batch");
    assert_eq!(PROFILE.short_name, "Q4");
    assert!(PROFILE.environment == Environment::Inherited && PROFILE.dense_conversion);
}

//! Worker subprocess for routed multi-lane dense Qwen3 Direct-SCAL serving (`--parallel 2..=64`).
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
    version: u64::from_le_bytes(*b"Q3BDRAW3"),
    worker_arg: "--q3-direct-batch-worker",
    long_name: "Qwen3.8 Direct batch",
    short_name: "Q3",
    dense_conversion: true,
    predicted_position: true,
    environment: Environment::Stock,
};

/// Starts the worker of several lanes, on the staged NIC profile `nic` if one is given.
pub(crate) fn start_with_grant(
    cfg: &EngineConfig,
    h6: &Path,
    nic: Option<&Path>,
    grant: direct_owner::Grant<'_>,
) -> Reply<Box<dyn GenEngine>> {
    let vision = engine::vision(cfg)?;
    let images = vision.is_some();
    // (the worker keeps the positions and has the shelves it is told)
    let cfg = &engine::kept_config(cfg, nic.is_some())?;
    let taps = engine::taps_of(cfg)?;
    let taps = taps.as_ref().map(|plan| Ask::selected(Some(plan), cfg.probes_file.as_deref())).transpose().map_err(|e| e.to_string())?;
    let features = Features { staged: nic, taps, vision, lanes_media: true, lanes_taps: true, ..Default::default() };
    direct_batch_worker::start_featured(PROFILE, cfg, h6, features, grant, |cfg, _| {
        let report = engine::serving_plans(cfg, nic.is_some(), Some(images))?.pop().ok_or("missing Direct plan")?;
        let total = report.total_bytes();
        // (the weights' format goes to the worker with it)
        Ok((engine::proposals(cfg)?.2, report, total))
    })
}

pub fn serve_worker() -> Reply<()> {
    direct_batch_worker::serve_worker_in(PROFILE, |o, serve| engine::serve_lanes(o.cfg, o.h6, o.parent, serve))
}

#[test]
fn batch_wire_qwen3_profile_preserved() {
    assert_eq!(PROFILE.version, u64::from_le_bytes(*b"Q3BDRAW3"));
    assert_eq!(PROFILE.worker_arg, "--q3-direct-batch-worker");
    assert_eq!(PROFILE.long_name, "Qwen3.8 Direct batch");
    assert_eq!(PROFILE.short_name, "Q3");
    assert!(PROFILE.environment == Environment::Stock && PROFILE.dense_conversion);
}

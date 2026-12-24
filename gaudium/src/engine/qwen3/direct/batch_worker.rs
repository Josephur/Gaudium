//! Worker subprocess for routed multi-lane dense Qwen3 Direct-SCAL serving (`--parallel 2..=64`).
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::engine;
use crate::engine::{
    direct_batch_worker::{self, Reply, WorkerProfile},
    direct_owner, EngineConfig, GenEngine,
};
use std::path::Path;

const PROFILE: WorkerProfile = WorkerProfile {
    version: u64::from_le_bytes(*b"Q3BDRAW3"),
    worker_arg: "--q3-direct-batch-worker",
    long_name: "Qwen3.8 Direct batch",
    short_name: "Q3",
    dense_conversion: true,
    predicted_position: true,
    stock_environment: true,
};

pub fn start(cfg: &EngineConfig, h6: &Path) -> Reply<Box<dyn GenEngine>> {
    start_with_grant(cfg, h6, None)
}

pub(crate) fn start_with_grant(
    cfg: &EngineConfig,
    h6: &Path,
    grant: direct_owner::Grant<'_>,
) -> Reply<Box<dyn GenEngine>> {
    // (the worker keeps the positions and has the shelves it is told)
    let cfg = &engine::kept_config(cfg, false)?;
    direct_batch_worker::start_with_grant(PROFILE, cfg, h6, None, grant, |cfg, _| {
        let report = engine::serving_plans(cfg, false, Some(false))?.pop().ok_or("missing Direct plan")?;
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
    assert!(PROFILE.stock_environment && PROFILE.dense_conversion);
}

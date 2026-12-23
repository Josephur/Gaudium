//! Worker subprocess for routed multi-lane Qwen 4 35B-A3B Direct-SCAL serving (`--parallel 2..=64`).
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::multi::batch::Q4BatchLaneServer;
use crate::engine::{
    direct_batch_worker::{
        self, BatchLaneAdmit, BatchLaneServer, BatchLaneStepResult, LaneServer, Reply, WorkerProfile,
    },
    direct_owner, EngineConfig, GenEngine,
};
use std::path::Path;

const PROFILE: WorkerProfile = WorkerProfile {
    version: u64::from_le_bytes(*b"Q4BDRAW2"),
    worker_arg: "--q4-direct-batch-worker",
    long_name: "Qwen4 Direct batch",
    short_name: "Q4",
    dense_conversion: false,
    predicted_position: false,
    stock_environment: false,
};

struct Q4ServerAdapter(Q4BatchLaneServer);

impl LaneServer for Q4ServerAdapter {
    fn hbm_bytes(&self) -> [u64; 5] {
        self.0.hbm_bytes()
    }

    fn clear_all(&mut self) {
        self.0.clear_all();
    }

    fn step_lanes(
        &mut self,
        admits: Vec<BatchLaneAdmit>,
        cancels: &[usize],
        host: crate::engine::direct_batch_pick::HostRows<'_>,
    ) -> Reply<BatchLaneStepResult> {
        self.0
            .step_with_host(admits, cancels, host)
            .map_err(|e| e.to_string())
    }
}

impl BatchLaneServer for Q4ServerAdapter {
    fn open_with_parent(
        cfg: &EngineConfig,
        h6: &Path,
        lanes: u32,
        parent: Option<u32>,
    ) -> Reply<Self> {
        Q4BatchLaneServer::open_with_parent(cfg, h6, lanes, parent).map(Self)
    }

    fn close(self) -> Reply<()> {
        self.0.close().map_err(|e| e.to_string())
    }
}

pub fn start(cfg: &EngineConfig, h6: &Path) -> Reply<Box<dyn GenEngine>> {
    start_with_grant(cfg, h6, None, None)
}

pub(crate) fn start_with_grant(
    cfg: &EngineConfig,
    h6: &Path,
    profile: Option<&Path>,
    grant: direct_owner::Grant<'_>,
) -> Reply<Box<dyn GenEngine>> {
    direct_batch_worker::start_with_grant(PROFILE, cfg, h6, profile, grant, |cfg, lanes| {
        let mut spec = crate::engine::model_spec(&cfg.model_dir)?;
        spec.moe_routed = true;
        let (mem_report, planned_total) =
            super::multi::batch::plan_report_batch(&spec, lanes as u32, cfg.max_ctx)?;
        Ok((spec, mem_report, planned_total))
    })
}

pub fn serve_worker() -> Reply<()> {
    direct_batch_worker::serve_worker::<Q4ServerAdapter>(PROFILE)
}

#[test]
fn batch_wire_qwen4_profile_preserved() {
    assert_eq!(PROFILE.version, u64::from_le_bytes(*b"Q4BDRAW2"));
    assert_eq!(PROFILE.worker_arg, "--q4-direct-batch-worker");
    assert_eq!(PROFILE.long_name, "Qwen4 Direct batch");
    assert_eq!(PROFILE.short_name, "Q4");
    assert!(!PROFILE.stock_environment);
}

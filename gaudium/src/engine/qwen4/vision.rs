//! Vision planning for Qwen4-MoE cache builds and placement checks.

use crate::core::vision::drafter_runs_with_vision;
use crate::engine::shared::spec::SpecMethod;
use crate::engine::EngineConfig;
use crate::model_spec::ModelSpec;
use crate::vision::vit::VisionTower;

/// Plans the vision tower when the configuration asks for image input.
pub(super) fn plan_vision(
    spec: &ModelSpec,
    cfg: &EngineConfig,
) -> Result<Option<VisionTower>, String> {
    crate::engine::graph_shared::plan_vision(spec, cfg, || {
        let drafter_kind = cfg.spec.as_ref().map(|s| match &s.method {
            SpecMethod::DFlash2 { .. } if cfg.step.mtp_gate => "dflash2+mtpgate",
            SpecMethod::DFlash2 { .. } => "dflash2",
            SpecMethod::DSpine { .. } => "dspine",
            SpecMethod::Mtp { .. } => "mtp",
            SpecMethod::Assistant { .. } => "assistant",
            SpecMethod::LayerSkip { .. } => "layerskip",
            SpecMethod::Oracle { .. } | SpecMethod::OracleTree { .. } => "oracle",
            SpecMethod::DFusion => "dfusion",
        });
        if !drafter_runs_with_vision(drafter_kind, spec.family) {
            return Err(format!(
                "Qwen4Engine: drafter '{}' is not validated with image input",
                drafter_kind.unwrap_or("none")
            ));
        }
        Ok(())
    })
}

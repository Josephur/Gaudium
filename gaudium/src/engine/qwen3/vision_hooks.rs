//! Image-input planning helpers for Qwen3 / Qwen3.5.

use super::Qwen3Config;
use crate::model_spec::ModelSpec;
use crate::verified::vis_plan_raise;
use crate::vision::vit::VisionTower;

impl Qwen3Config {
    /// Patches of the largest image the vision tower is planned for: the explicit cap raised to
    /// every image size to precompile (verified `vis_plan_raise`). 0: no image input.
    pub(crate) fn vision_plan_patches(&self) -> u64 {
        self.vision_precompile
            .iter()
            .copied()
            .fold(self.vision_max_patches, vis_plan_raise)
    }
}

/// Plans the vision tower when the configuration asks for image input.
pub(super) fn plan_vision(
    spec: &ModelSpec,
    cfg: &Qwen3Config,
) -> Result<Option<VisionTower>, String> {
    crate::engine::graph_shared::plan_vision(spec, cfg, || Ok(()))
}

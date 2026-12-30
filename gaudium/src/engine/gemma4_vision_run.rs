//! The image path of a Gemma 4 load: what it is planned for, and its weights as the checkpoint has them.

use super::G4vDims;
use crate::safetensors::SafetensorsStore;
use crate::decisions::{g4v_image_budget, g4v_recipe_rows, g4v_request_tokens};
use crate::vision::VisionSpec;

/// Sizes the image path is planned for.
#[derive(Debug, Clone)]
pub struct G4vGeo {
    pub d: G4vDims,
    pub spec: VisionSpec,
    /// Soft tokens one image may hold.
    pub budget: u64,
    /// Soft tokens a request's images may hold together.
    pub max_tokens: u64,
}

impl G4vGeo {
    /// The image path of the model at `cfg.model_dir` when the engine is loaded with image input
    /// (`cfg.vision_max_patches > 0` and a checkpoint with an image path), else `None`.
    pub fn plan(cfg: &crate::engine::EngineConfig) -> Result<Option<Self>, String> {
        if cfg.vision_max_patches == 0 {
            return Ok(None);
        }
        if cfg.vision_device == crate::decisions::VisDevice::VisHost {
            return Err(
                "Gemma 4: host-CPU vision (--vision-host / --model-vision <id>=host) is supported on Qwen4-MoE and Qwen3.5/3.8 models only".into(),
            );
        }
        let cfg_text = std::fs::read_to_string(cfg.model_dir.join("config.json"))
            .map_err(|e| format!("read config.json: {e}"))?;
        if !super::is_gemma4_vision(&cfg_text) {
            return Ok(None);
        }
        let d = G4vDims::from_config_json(&cfg_text)?;
        let mut spec = VisionSpec::from_model_dir(&cfg.model_dir)?;
        let ppt = d.ppt();
        // the tower holds images of at most `--vision-max-patches` patches: the checkpoint's
        // budget, lowered to the whole tokens the plan holds
        let budget = g4v_image_budget(super::soft_budget(&spec), cfg.vision_max_patches, ppt);
        if budget == 0 {
            return Err(format!(
                "--vision-max-patches {} holds no soft token of {ppt} patches",
                cfg.vision_max_patches
            ));
        }
        // the processor's pixel budget lowered to the image the plan holds (the server's rule)
        spec.max_pixels = crate::core::vision::image_pixel_cap(
            spec.max_pixels,
            g4v_recipe_rows(false, budget, ppt),
            d.patch,
        );
        let max_tokens = g4v_request_tokens(cfg.vision_max_tokens, budget);
        Ok(Some(Self { d, spec, budget, max_tokens }))
    }
}

// ============================================================================
// Weights
// ============================================================================

pub(crate) fn bf16_of<'a>(
    store: &'a SafetensorsStore,
    name: &str,
    count: u64,
) -> Result<std::borrow::Cow<'a, [u8]>, String> {
    let meta = store
        .get(name)
        .map_err(|e| format!("vision weight {name}: {e}"))?;
    if meta.dtype != "BF16" || meta.nbytes as u64 != count * 2 {
        return Err(format!(
            "vision weight {name}: {} of {} bytes, expected {count} BF16 values",
            meta.dtype, meta.nbytes
        ));
    }
    store
        .tensor_data(name)
        .map_err(|e| format!("vision weight {name}: {e}"))
}

pub(crate) fn bf16_vals(b: &[u8]) -> impl Iterator<Item = u16> + '_ {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]))
}

/// The checkpoint tensor behind a per-layer kind, and how many values it has.
pub(crate) fn layer_tensor(d: &G4vDims, kind: &str) -> Option<(&'static str, u64)> {
    let (h, dh, i) = (d.hid, d.dh, d.inter);
    Some(match kind {
        "in_w" => ("input_layernorm.weight", h),
        "pa_w" => ("post_attention_layernorm.weight", h),
        "pfin_w" => ("pre_feedforward_layernorm.weight", h),
        "pf_w" => ("post_feedforward_layernorm.weight", h),
        "qn_w" => ("self_attn.q_norm.weight", dh),
        "kn_w" => ("self_attn.k_norm.weight", dh),
        "q_W" => ("self_attn.q_proj.linear.weight", h * h),
        "k_W" => ("self_attn.k_proj.linear.weight", h * h),
        "v_W" => ("self_attn.v_proj.linear.weight", h * h),
        "o_W" => ("self_attn.o_proj.linear.weight", h * h),
        "gate_W" => ("mlp.gate_proj.linear.weight", i * h),
        "up_W" => ("mlp.up_proj.linear.weight", i * h),
        "down_W" => ("mlp.down_proj.linear.weight", h * i),
        _ => return None,
    })
}

fn proj_module(p: &str) -> Option<&'static str> {
    Some(match p {
        "q" => "self_attn.q_proj",
        "k" => "self_attn.k_proj",
        "v" => "self_attn.v_proj",
        "o" => "self_attn.o_proj",
        "gate" => "mlp.gate_proj",
        "up" => "mlp.up_proj",
        "down" => "mlp.down_proj",
        _ => return None,
    })
}

fn bound_field(b: &str) -> Option<&'static str> {
    Some(match b {
        "imin" => "input_min",
        "imax" => "input_max",
        "omin" => "output_min",
        "omax" => "output_max",
        _ => return None,
    })
}

/// Bound `b` ([`BOUNDS`]) of projection `p` ([`CLAMPED`]) in encoder layer `layer`, BF16.
pub(crate) fn layer_bound(store: &SafetensorsStore, layer: u64, p: &str, b: &str) -> Result<u16, String> {
    let (module, field) = proj_module(p).zip(bound_field(b)).ok_or_else(|| format!("no vision bound named {p}_{b}"))?;
    let v = bf16_of(store, &format!("model.vision_tower.encoder.layers.{layer}.{module}.{field}"), 1)?;
    Ok(u16::from_le_bytes([v[0], v[1]]))
}


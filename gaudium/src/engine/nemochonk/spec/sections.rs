//! Reads and checks each section of `params.json`.

use super::{cmul, SpecError, FP8_CACHE_GROUP_SIZE, MXFP4_BLOCK_SIZE};
use super::config::{
    DsaConfig, DsaSharing, GdpConfig, MoeConfig, MtpConfig, QuantizationConfig, RouterBiasSpace,
    VisionConfig, WideResidualConfig,
};
use super::fields::{
    expect_eq_bool, expect_eq_str, expect_eq_u64, expect_null_or_absent, expect_obj,
    reject_unknown_keys, req_bool, req_f64, req_layers, req_pos_f64, req_pos_u64, req_str, req_u64,
};
use crate::json::JsonValue;

pub(super) fn parse_gdp(v: &JsonValue) -> Result<GdpConfig, SpecError> {
    let entries = expect_obj(v, "gdp")?;
    reject_unknown_keys(
        entries,
        &[
            "n_qk_heads",
            "n_v_heads",
            "qk_head_dim",
            "v_head_dim",
            "conv_kernel_size",
            "output_gate",
            "decay",
            "num_householder",
        ],
        "gdp",
    )?;
    let n_qk_heads = req_pos_u64(v, "n_qk_heads", "gdp")?;
    let n_v_heads = req_pos_u64(v, "n_v_heads", "gdp")?;
    if n_qk_heads != n_v_heads {
        return Err(SpecError(format!(
            "gdp: n_qk_heads ({n_qk_heads}) must equal n_v_heads ({n_v_heads})"
        )));
    }
    let qk_head_dim = req_pos_u64(v, "qk_head_dim", "gdp")?;
    let v_head_dim = req_pos_u64(v, "v_head_dim", "gdp")?;
    let conv_kernel_size = req_pos_u64(v, "conv_kernel_size", "gdp")?;
    if conv_kernel_size < 2 {
        return Err(SpecError(format!(
            "gdp.conv_kernel_size must be >= 2, got {conv_kernel_size}"
        )));
    }
    expect_eq_str(v, "output_gate", "mamba2", "gdp")?;
    let num_householder = req_pos_u64(v, "num_householder", "gdp")?;

    let decay_val = v
        .get("decay")
        .ok_or_else(|| SpecError("gdp: missing key \"decay\"".into()))?;
    let decay_entries = expect_obj(decay_val, "gdp.decay")?;
    reject_unknown_keys(decay_entries, &["activation", "lower_bound"], "gdp.decay")?;
    expect_eq_str(decay_val, "activation", "softplus", "gdp.decay")?;
    let decay_lower_bound = match decay_val.get("lower_bound") {
        None | Some(JsonValue::Null) => None,
        Some(lb) => {
            let x = lb.as_f64().ok_or_else(|| {
                SpecError("gdp.decay.lower_bound must be a finite number or null".into())
            })?;
            if !x.is_finite() || x > 0.0 {
                return Err(SpecError(format!(
                    "gdp.decay.lower_bound must be finite and <= 0, got {x}"
                )));
            }
            Some(x)
        }
    };

    Ok(GdpConfig {
        n_qk_heads,
        n_v_heads,
        qk_head_dim,
        v_head_dim,
        conv_kernel_size,
        num_householder,
        decay_lower_bound,
    })
}

pub(super) fn parse_dsa(v: &JsonValue, n_sublayers: Option<usize>, ctx: &str) -> Result<DsaConfig, SpecError> {
    let entries = expect_obj(v, ctx)?;
    reject_unknown_keys(
        entries,
        &[
            "topk",
            "n_heads",
            "head_dim",
            "rope_head_dim",
            "match_nope",
            "ssmax_scaling",
            "norm_eps",
            "sharing",
            "fp8_indexer",
            "fp8_kv_cache",
        ],
        ctx,
    )?;
    let topk = req_pos_u64(v, "topk", ctx)?;
    let n_heads = req_pos_u64(v, "n_heads", ctx)?;
    let head_dim = req_pos_u64(v, "head_dim", ctx)?;
    if head_dim % FP8_CACHE_GROUP_SIZE != 0 {
        return Err(SpecError(format!(
            "{ctx}.head_dim ({head_dim}) must be a multiple of {FP8_CACHE_GROUP_SIZE}"
        )));
    }
    expect_eq_u64(v, "rope_head_dim", 0, ctx)?;
    expect_eq_bool(v, "match_nope", true, ctx)?;
    expect_eq_bool(v, "ssmax_scaling", false, ctx)?;
    let norm_eps = req_pos_f64(v, "norm_eps", ctx)?;
    let fp8_indexer = req_bool(v, "fp8_indexer", ctx)?;
    let fp8_kv_cache = req_bool(v, "fp8_kv_cache", ctx)?;

    let sharing = match v.get("sharing") {
        None | Some(JsonValue::Null) => None,
        Some(sv) => {
            let s = sv
                .as_str()
                .ok_or_else(|| SpecError(format!("{ctx}.sharing must be a string or null")))?;
            let parsed: Vec<DsaSharing> = s
                .split(',')
                .map(|tok| match tok.trim() {
                    "off" => Ok(DsaSharing::Off),
                    "full" => Ok(DsaSharing::Full),
                    "shared" => Ok(DsaSharing::Shared),
                    other => Err(SpecError(format!(
                        "{ctx}.sharing: unknown mode {other:?} (expected off, full, or shared)"
                    ))),
                })
                .collect::<Result<_, _>>()?;
            if let Some(expected_len) = n_sublayers {
                if parsed.len() != expected_len {
                    return Err(SpecError(format!(
                        "{ctx}.sharing has {} entries, expected {expected_len} (n_layers)",
                        parsed.len()
                    )));
                }
            }
            Some(parsed)
        }
    };

    Ok(DsaConfig {
        topk,
        n_heads,
        head_dim,
        norm_eps,
        fp8_indexer,
        fp8_kv_cache,
        sharing,
    })
}

pub(super) fn parse_moe(v: &JsonValue) -> Result<MoeConfig, SpecError> {
    let entries = expect_obj(v, "moe")?;
    reject_unknown_keys(
        entries,
        &[
            "expert_parallel",
            "expert_model_parallel",
            "route_every_n",
            "first_k_dense_replace",
            "num_experts",
            "num_experts_per_tok",
            "num_expert_groups",
            "num_expert_groups_per_tok",
            "routed_scale",
            "expert_hidden_dim",
            "num_shared_experts",
            "expert_latent_dim",
            "expert_latent_rms_norm",
            "shortcut_moe_pos1",
            "experts_fake_quant",
            "renorm_strategy",
            "use_load_balancing_bias",
            "router_bias_space",
        ],
        "moe",
    )?;
    if v.get("expert_parallel").is_some() {
        let _ = req_pos_u64(v, "expert_parallel", "moe")?;
    }
    if v.get("expert_model_parallel").is_some() {
        let _ = req_pos_u64(v, "expert_model_parallel", "moe")?;
    }
    expect_eq_u64(v, "route_every_n", 1, "moe")?;
    expect_eq_u64(v, "first_k_dense_replace", 0, "moe")?;
    let num_experts = req_pos_u64(v, "num_experts", "moe")?;
    let num_experts_per_tok = req_pos_u64(v, "num_experts_per_tok", "moe")?;
    if num_experts_per_tok > num_experts {
        return Err(SpecError(format!(
            "moe.num_experts_per_tok ({num_experts_per_tok}) exceeds moe.num_experts ({num_experts})"
        )));
    }
    expect_eq_u64(v, "num_expert_groups", 1, "moe")?;
    expect_eq_u64(v, "num_expert_groups_per_tok", 1, "moe")?;
    let routed_scale = req_pos_f64(v, "routed_scale", "moe")?;
    let expert_hidden_dim = req_pos_u64(v, "expert_hidden_dim", "moe")?;
    let num_shared_experts = req_pos_u64(v, "num_shared_experts", "moe")?;
    let expert_latent_dim = req_pos_u64(v, "expert_latent_dim", "moe")?;
    if expert_latent_dim % MXFP4_BLOCK_SIZE != 0 {
        return Err(SpecError(format!(
            "moe.expert_latent_dim ({expert_latent_dim}) must be divisible by {MXFP4_BLOCK_SIZE}"
        )));
    }
    if expert_hidden_dim % MXFP4_BLOCK_SIZE != 0 {
        return Err(SpecError(format!(
            "moe.expert_hidden_dim ({expert_hidden_dim}) must be divisible by {MXFP4_BLOCK_SIZE}"
        )));
    }
    expect_eq_bool(v, "expert_latent_rms_norm", true, "moe")?;
    expect_eq_bool(v, "shortcut_moe_pos1", true, "moe")?;
    expect_eq_str(v, "experts_fake_quant", "mxfp4", "moe")?;
    expect_eq_str(v, "renorm_strategy", "NORMALIZED_SIGMOID", "moe")?;
    expect_eq_bool(v, "use_load_balancing_bias", true, "moe")?;
    let router_bias_space = match req_str(v, "router_bias_space", "moe")? {
        "score" => RouterBiasSpace::Score,
        "logit" => RouterBiasSpace::Logit,
        other => {
            return Err(SpecError(format!(
                "moe.router_bias_space: unsupported value {other:?} (expected \"score\" or \"logit\")"
            )))
        }
    };

    Ok(MoeConfig {
        num_experts,
        num_experts_per_tok,
        num_shared_experts,
        expert_hidden_dim,
        expert_latent_dim,
        routed_scale,
        expert_latent_rms_norm: true,
        shortcut_moe_pos1: true,
        use_load_balancing_bias: true,
        router_bias_space,
    })
}

pub(super) fn parse_residual(v: &JsonValue) -> Result<WideResidualConfig, SpecError> {
    let entries = expect_obj(v, "residual")?;
    reject_unknown_keys(entries, &["residual_discount", "wide_residual"], "residual")?;
    expect_null_or_absent(v, "residual_discount", "residual")?;

    let wr = v
        .get("wide_residual")
        .ok_or_else(|| SpecError("residual: missing \"wide_residual\"".into()))?;
    let wr_entries = expect_obj(wr, "residual.wide_residual")?;
    reject_unknown_keys(
        wr_entries,
        &[
            "num_residuals",
            "wide_embedding",
            "write_init_scale",
            "retention",
        ],
        "residual.wide_residual",
    )?;
    let num_residuals = req_pos_u64(wr, "num_residuals", "residual.wide_residual")?;
    expect_eq_bool(wr, "wide_embedding", false, "residual.wide_residual")?;
    let write_init_scale = req_pos_f64(wr, "write_init_scale", "residual.wide_residual")?;

    let ret = wr
        .get("retention")
        .ok_or_else(|| SpecError("residual.wide_residual: missing \"retention\"".into()))?;
    let ret_entries = expect_obj(ret, "residual.wide_residual.retention")?;
    reject_unknown_keys(
        ret_entries,
        &["init", "max_forget"],
        "residual.wide_residual.retention",
    )?;
    let retention_init = req_f64(ret, "init", "residual.wide_residual.retention")?;
    if !(0.0 < retention_init && retention_init < 1.0) {
        return Err(SpecError(format!(
            "residual.wide_residual.retention.init must be in (0, 1), got {retention_init}"
        )));
    }
    let max_forget = req_f64(ret, "max_forget", "residual.wide_residual.retention")?;
    if !(0.0 < max_forget && max_forget <= 1.0) {
        return Err(SpecError(format!(
            "residual.wide_residual.retention.max_forget must be in (0, 1], got {max_forget}"
        )));
    }

    Ok(WideResidualConfig {
        num_residuals,
        wide_embedding: false,
        write_init_scale,
        retention_init,
        max_forget,
    })
}

pub(super) fn parse_quantization(v: &JsonValue) -> Result<QuantizationConfig, SpecError> {
    let entries = expect_obj(v, "quantization")?;
    reject_unknown_keys(
        entries,
        &[
            "qscheme_act",
            "qformat_weight",
            "qdynamic_act",
            "qscheme_weight",
            "use_ue8m0_for_qscales",
            "block_size_out",
            "block_size_in",
            "quantize_kv_a",
            "qformat_act",
            "quantize_attn_projections",
            "quantize_indexer_q_projection",
        ],
        "quantization",
    )?;
    expect_eq_str(v, "qscheme_act", "BLOCK", "quantization")?;
    expect_eq_str(v, "qformat_act", "fp8_e4m3", "quantization")?;
    expect_eq_bool(v, "qdynamic_act", true, "quantization")?;
    expect_eq_str(v, "qscheme_weight", "BLOCK", "quantization")?;
    expect_eq_str(v, "qformat_weight", "fp8_e4m3", "quantization")?;
    expect_eq_bool(v, "use_ue8m0_for_qscales", true, "quantization")?;
    expect_eq_u64(v, "block_size_out", 1, "quantization")?;
    expect_eq_u64(v, "block_size_in", 32, "quantization")?;
    expect_eq_bool(v, "quantize_kv_a", false, "quantization")?;
    let quantize_attn_projections = req_bool(v, "quantize_attn_projections", "quantization")?;
    let quantize_indexer_q_projection =
        req_bool(v, "quantize_indexer_q_projection", "quantization")?;

    Ok(QuantizationConfig {
        block_size_out: 1,
        block_size_in: 32,
        use_ue8m0_for_qscales: true,
        quantize_attn_projections,
        quantize_indexer_q_projection,
    })
}

pub(super) fn parse_vision(v: &JsonValue) -> Result<VisionConfig, SpecError> {
    let entries = expect_obj(v, "vision_encoder")?;
    reject_unknown_keys(
        entries,
        &[
            "image_token_id",
            "image_break_token_id",
            "image_end_token_id",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "mm_projector_id",
            "spatial_merge_size",
            "hidden_size",
            "num_channels",
            "image_size",
            "max_image_size",
            "patch_size",
            "rope_theta",
            "add_pre_mm_projector_layer_norm",
            "adapter_bias",
            "projector_gelu_tanh_approximate",
        ],
        "vision_encoder",
    )?;
    let image_token_id = u32::try_from(req_u64(v, "image_token_id", "vision_encoder")?)
        .map_err(|_| SpecError("vision_encoder.image_token_id overflows u32".into()))?;
    let image_break_token_id =
        u32::try_from(req_u64(v, "image_break_token_id", "vision_encoder")?)
            .map_err(|_| SpecError("vision_encoder.image_break_token_id overflows u32".into()))?;
    let image_end_token_id = u32::try_from(req_u64(v, "image_end_token_id", "vision_encoder")?)
        .map_err(|_| SpecError("vision_encoder.image_end_token_id overflows u32".into()))?;
    let hidden_size = req_pos_u64(v, "hidden_size", "vision_encoder")?;
    let intermediate_size = req_pos_u64(v, "intermediate_size", "vision_encoder")?;
    let num_hidden_layers = req_layers(v, "num_hidden_layers", "vision_encoder")?;
    let num_attention_heads = req_pos_u64(v, "num_attention_heads", "vision_encoder")?;
    if hidden_size % num_attention_heads != 0 {
        return Err(SpecError(format!(
            "vision_encoder.hidden_size ({hidden_size}) not divisible by num_attention_heads ({num_attention_heads})"
        )));
    }
    expect_eq_str(v, "mm_projector_id", "patch_merge", "vision_encoder")?;
    let spatial_merge_size = req_pos_u64(v, "spatial_merge_size", "vision_encoder")?;
    expect_eq_u64(v, "num_channels", 3, "vision_encoder")?;
    let image_size = req_pos_u64(v, "image_size", "vision_encoder")?;
    let max_image_size = req_pos_u64(v, "max_image_size", "vision_encoder")?;
    let patch_size = req_pos_u64(v, "patch_size", "vision_encoder")?;
    let stride = cmul(patch_size, spatial_merge_size, "vision patch*merge")?;
    if image_size % stride != 0 || max_image_size % stride != 0 {
        return Err(SpecError(format!(
            "vision_encoder image_size ({image_size}) and max_image_size ({max_image_size}) \
             must be divisible by patch_size * spatial_merge_size ({stride})"
        )));
    }
    if max_image_size < image_size {
        return Err(SpecError(format!(
            "vision_encoder.max_image_size ({max_image_size}) < image_size ({image_size})"
        )));
    }
    let rope_theta = req_pos_f64(v, "rope_theta", "vision_encoder")?;
    expect_eq_bool(
        v,
        "add_pre_mm_projector_layer_norm",
        true,
        "vision_encoder",
    )?;
    expect_eq_bool(v, "adapter_bias", false, "vision_encoder")?;
    expect_eq_bool(
        v,
        "projector_gelu_tanh_approximate",
        true,
        "vision_encoder",
    )?;

    Ok(VisionConfig {
        image_token_id,
        image_break_token_id,
        image_end_token_id,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        num_channels: 3,
        image_size,
        max_image_size,
        patch_size,
        spatial_merge_size,
        rope_theta,
        add_pre_mm_projector_layer_norm: true,
        adapter_bias: false,
        projector_gelu_tanh_approximate: true,
    })
}

pub(super) fn parse_mtp(v: &JsonValue) -> Result<MtpConfig, SpecError> {
    let entries = expect_obj(v, "mtp")?;
    reject_unknown_keys(
        entries,
        &[
            "n_layers",
            "depth",
            "ragged_attention",
            "target_activation_layers",
            "norm_strategy",
            "dspark",
            "is_moe",
            "nope",
            "shortcut_moe",
            "dsa",
        ],
        "mtp",
    )?;
    let n_layers = req_layers(v, "n_layers", "mtp")?;
    let depth = req_pos_u64(v, "depth", "mtp")?;
    expect_null_or_absent(v, "ragged_attention", "mtp")?;
    expect_eq_str(v, "target_activation_layers", "-1", "mtp")?;
    expect_eq_str(v, "norm_strategy", "megatron", "mtp")?;
    expect_null_or_absent(v, "dspark", "mtp")?;
    expect_eq_bool(v, "is_moe", true, "mtp")?;
    expect_eq_str(v, "nope", "nope", "mtp")?;
    let shortcut_moe = match v.get("shortcut_moe") {
        None | Some(JsonValue::Null) => false,
        Some(b) => b
            .as_bool()
            .ok_or_else(|| SpecError("mtp.shortcut_moe must be a boolean".into()))?,
    };
    let dsa_val = v
        .get("dsa")
        .ok_or_else(|| SpecError("mtp: missing key \"dsa\"".into()))?;
    let dsa = parse_dsa(dsa_val, None, "mtp.dsa")?;
    if dsa.sharing.is_some() {
        return Err(SpecError("mtp.dsa.sharing must be null".into()));
    }

    Ok(MtpConfig {
        n_layers,
        depth,
        is_moe: true,
        shortcut_moe,
        dsa,
    })
}

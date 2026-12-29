//! Reads the whole of `params.json`, with the pattern of its blocks.

use super::{SpecError, FP8_CACHE_GROUP_SIZE};
use super::config::{
    DsaConfig, DsaSharing, GdpConfig, MoeConfig, MtpConfig, QuantizationConfig, VisionConfig,
    WideResidualConfig,
};
use super::fields::{
    expect_eq_bool, expect_eq_str, expect_null_or_absent, expect_obj, reject_unknown_keys, req_bool,
    req_layers, req_pos_f64, req_pos_u64, req_str,
};
use super::sections::{
    parse_dsa, parse_gdp, parse_moe, parse_mtp, parse_quantization, parse_residual, parse_vision,
};
use crate::json::JsonValue;
#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
use super::rattle;
#[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
use crate::json::parse_json;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RawMixer {
    Gdp,
    SparseMqa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RawFfn {
    None,
    Dense,
    ShortcutMoe,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RawBlock {
    pub(super) block_idx: usize,
    pub(super) mixer_sublayer_idx: usize,
    pub(super) ffn_sublayer_idx: Option<usize>,
    pub(super) mixer: RawMixer,
    pub(super) ffn: RawFfn,
    pub(super) dsa_sharing: DsaSharing,
    pub(super) indexer_source_block: Option<usize>,
}

fn parse_hybrid_pattern(
    pattern: &str,
    n_sublayers: usize,
    dsa: &DsaConfig,
) -> Result<Vec<RawBlock>, SpecError> {
    if pattern.len() != n_sublayers {
        return Err(SpecError(format!(
            "hybrid_layer_pattern length ({}) does not match n_layers ({n_sublayers})",
            pattern.len()
        )));
    }
    if pattern.is_empty() {
        return Err(SpecError("hybrid_layer_pattern must not be empty".into()));
    }
    let bytes = pattern.as_bytes();
    let mut blocks: Vec<RawBlock> = Vec::new();
    let mut last_full_indexer_block: Option<usize> = None;

    for (sub_idx, &ch) in bytes.iter().enumerate() {
        match ch {
            b'M' | b'*' => {
                let mixer = if ch == b'M' {
                    RawMixer::Gdp
                } else {
                    RawMixer::SparseMqa
                };
                let block_idx = blocks.len();
                let sharing = match (&dsa.sharing, mixer) {
                    (Some(vec), RawMixer::Gdp) => {
                        if vec[sub_idx] != DsaSharing::Off {
                            return Err(SpecError(format!(
                                "dsa.sharing[{sub_idx}] must be \"off\" for GDP sublayer 'M', got {:?}",
                                vec[sub_idx]
                            )));
                        }
                        DsaSharing::Off
                    }
                    (None, RawMixer::Gdp) => DsaSharing::Off,
                    (Some(vec), RawMixer::SparseMqa) => vec[sub_idx],
                    (None, RawMixer::SparseMqa) => DsaSharing::Full,
                };
                let indexer_source_block = match (mixer, sharing) {
                    (RawMixer::Gdp, _) => None,
                    (RawMixer::SparseMqa, DsaSharing::Full) => {
                        last_full_indexer_block = Some(block_idx);
                        Some(block_idx)
                    }
                    (RawMixer::SparseMqa, DsaSharing::Shared) => {
                        let src = last_full_indexer_block.ok_or_else(|| {
                            SpecError(format!(
                                "dsa.sharing[{sub_idx}] is \"shared\" with no preceding \"full\" indexer"
                            ))
                        })?;
                        Some(src)
                    }
                    (RawMixer::SparseMqa, DsaSharing::Off) => {
                        return Err(SpecError(format!(
                            "dsa.sharing[{sub_idx}] is \"off\" on sparse attention sublayer '*': \
                             non-sparse attention is not supported"
                        )));
                    }
                };
                blocks.push(RawBlock {
                    block_idx,
                    mixer_sublayer_idx: sub_idx,
                    ffn_sublayer_idx: None,
                    mixer,
                    ffn: RawFfn::None,
                    dsa_sharing: sharing,
                    indexer_source_block,
                });
            }
            b'-' | b'E' => {
                if let Some(vec) = &dsa.sharing {
                    if vec[sub_idx] != DsaSharing::Off {
                        return Err(SpecError(format!(
                            "dsa.sharing[{sub_idx}] must be \"off\" for FFN sublayer {:?}, got {:?}",
                            ch as char, vec[sub_idx]
                        )));
                    }
                }
                let prev = blocks.last_mut().ok_or_else(|| {
                    SpecError(format!(
                        "hybrid_layer_pattern[{sub_idx}] = {:?} has no preceding mixer ('M' or '*')",
                        ch as char
                    ))
                })?;
                if prev.ffn != RawFfn::None {
                    return Err(SpecError(format!(
                        "hybrid_layer_pattern[{sub_idx}] = {:?}: consecutive FFN sublayers are not allowed",
                        ch as char
                    )));
                }
                prev.ffn = if ch == b'-' {
                    RawFfn::Dense
                } else {
                    RawFfn::ShortcutMoe
                };
                prev.ffn_sublayer_idx = Some(sub_idx);
            }
            other => {
                return Err(SpecError(format!(
                    "hybrid_layer_pattern[{sub_idx}]: unknown symbol {:?} (expected M, *, -, or E)",
                    other as char
                )));
            }
        }
    }

    Ok(blocks)
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct ParsedParams {
    pub(super) dim: u64,
    pub(super) n_sublayers: usize,
    pub(super) head_dim: u64,
    pub(super) hidden_dim: u64,
    pub(super) n_heads: u64,
    pub(super) n_kv_heads: u64,
    pub(super) rope_theta: f64,
    pub(super) norm_eps: f64,
    pub(super) vocab_size: u64,
    pub(super) max_position_embeddings: u64,
    pub(super) squared_relu_tanh_clamp_scale: f64,
    pub(super) unemb_logits_in_fp32: bool,
    pub(super) hybrid_layer_pattern: String,
    pub(super) gdp: GdpConfig,
    pub(super) dsa: DsaConfig,
    pub(super) moe: MoeConfig,
    pub(super) wide_residual: WideResidualConfig,
    pub(super) quantization: Option<QuantizationConfig>,
    pub(super) vision: Option<VisionConfig>,
    pub(super) mtp: Option<MtpConfig>,
    pub(super) raw_blocks: Vec<RawBlock>,
}

#[cfg_attr(feature = "rattle", track_caller)]
pub(super) fn parse_params(params_json: &str) -> Result<ParsedParams, SpecError> {
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    return gaudium_base::both::run(
        gaudium_base::both::Part::ModelText,
        params_json.len(),
        || rattle::Answer(parse_params_in_rust(params_json)),
        || rattle::Answer(rattle::parse_params(params_json)),
    )
    .0;
    #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
    parse_params_in_rust(params_json)
}

pub(super) fn parse_params_in_rust(params_json: &str) -> Result<ParsedParams, SpecError> {
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    let root = crate::json::parse_in_rust(params_json.as_bytes())
        .map_err(|e| SpecError(format!("params.json: {e}")))?;
    #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
    let root = parse_json(params_json).map_err(|e| SpecError(format!("params.json: {e}")))?;
    let root = &root;
    let entries = expect_obj(root, "params.json")?;
    reject_unknown_keys(
        entries,
        &[
            "dim",
            "n_layers",
            "head_dim",
            "hidden_dim",
            "n_heads",
            "n_kv_heads",
            "rope_theta",
            "norm_eps",
            "vocab_size",
            "tied_embeddings",
            "max_position_embeddings",
            "ragged_attention",
            "nope",
            "softmax_tanh_gating",
            "llama_4_scaling",
            "q_lora_rank",
            "qk_rope_head_dim",
            "qk_nope_head_dim",
            "kv_lora_rank",
            "v_head_dim",
            "ssmax_scaling",
            "lerope",
            "dsa",
            "yarn",
            "kv_sharing",
            "moe",
            "vision_encoder",
            "mtp",
            "hybrid_layer_pattern",
            "layer_naming_convention",
            "ffn_type",
            "squared_relu_tanh_clamp_scale",
            "unemb_logits_in_fp32",
            "gdp",
            "residual",
            "quantization",
            "converted",
        ],
        "params.json",
    )?;

    let dim = req_pos_u64(root, "dim", "params.json")?;
    // TODO(rusty-bends-overhaul): trunk n_layers is bounded by MAX_LAYERS before hybrid pattern expansion.
    let n_sublayers = usize::try_from(req_layers(root, "n_layers", "params.json")?)
        .map_err(|_| SpecError("params.json.n_layers overflows usize".into()))?;
    let head_dim = req_pos_u64(root, "head_dim", "params.json")?;
    if head_dim % FP8_CACHE_GROUP_SIZE != 0 {
        return Err(SpecError(format!(
            "params.json.head_dim ({head_dim}) must be a multiple of {FP8_CACHE_GROUP_SIZE}"
        )));
    }
    let hidden_dim = req_pos_u64(root, "hidden_dim", "params.json")?;
    let n_heads = req_pos_u64(root, "n_heads", "params.json")?;
    let n_kv_heads = req_pos_u64(root, "n_kv_heads", "params.json")?;
    if n_kv_heads != 1 {
        return Err(SpecError(format!(
            "params.json.n_kv_heads: expected 1 (MQA), got {n_kv_heads}"
        )));
    }
    let rope_theta = req_pos_f64(root, "rope_theta", "params.json")?;
    let norm_eps = req_pos_f64(root, "norm_eps", "params.json")?;
    let vocab_size = req_pos_u64(root, "vocab_size", "params.json")?;
    expect_eq_bool(root, "tied_embeddings", false, "params.json")?;
    let max_position_embeddings = req_pos_u64(root, "max_position_embeddings", "params.json")?;

    // Unsupported optional features must be null or false.
    for null_key in [
        "ragged_attention",
        "softmax_tanh_gating",
        "llama_4_scaling",
        "q_lora_rank",
        "qk_rope_head_dim",
        "qk_nope_head_dim",
        "kv_lora_rank",
        "v_head_dim",
        "yarn",
        "kv_sharing",
    ] {
        expect_null_or_absent(root, null_key, "params.json")?;
    }
    expect_eq_str(root, "nope", "nope", "params.json")?;
    expect_eq_bool(root, "ssmax_scaling", false, "params.json")?;
    expect_eq_bool(root, "lerope", false, "params.json")?;
    expect_eq_str(root, "layer_naming_convention", "megatron", "params.json")?;
    expect_eq_str(root, "ffn_type", "squared_relu", "params.json")?;
    let squared_relu_tanh_clamp_scale =
        req_pos_f64(root, "squared_relu_tanh_clamp_scale", "params.json")?;
    let unemb_logits_in_fp32 = req_bool(root, "unemb_logits_in_fp32", "params.json")?;

    let hybrid_layer_pattern = req_str(root, "hybrid_layer_pattern", "params.json")?.to_owned();

    // Sub-configs.
    let gdp = parse_gdp(
        root.get("gdp")
            .ok_or_else(|| SpecError("params.json: missing \"gdp\"".into()))?,
    )?;
    let dsa = parse_dsa(
        root.get("dsa")
            .ok_or_else(|| SpecError("params.json: missing \"dsa\"".into()))?,
        Some(n_sublayers),
        "dsa",
    )?;
    let moe = parse_moe(
        root.get("moe")
            .ok_or_else(|| SpecError("params.json: missing \"moe\"".into()))?,
    )?;
    let wide_residual = parse_residual(
        root.get("residual")
            .ok_or_else(|| SpecError("params.json: missing \"residual\"".into()))?,
    )?;
    let quantization = match root.get("quantization") {
        None | Some(JsonValue::Null) => None,
        Some(q) => Some(parse_quantization(q)?),
    };
    let converted = root
        .get("converted")
        .ok_or_else(|| SpecError("params.json: missing \"converted\"".into()))?;
    let conv_entries = expect_obj(converted, "converted")?;
    reject_unknown_keys(conv_entries, &["PackMxfp4RoutedExperts"], "converted")?;
    expect_eq_bool(converted, "PackMxfp4RoutedExperts", true, "converted")?;

    let vision = match root.get("vision_encoder") {
        None | Some(JsonValue::Null) => None,
        Some(v) => Some(parse_vision(v)?),
    };
    let mtp = match root.get("mtp") {
        None | Some(JsonValue::Null) => None,
        Some(m) => Some(parse_mtp(m)?),
    };

    let raw_blocks = parse_hybrid_pattern(&hybrid_layer_pattern, n_sublayers, &dsa)?;
    Ok(ParsedParams {
        dim,
        n_sublayers,
        head_dim,
        hidden_dim,
        n_heads,
        n_kv_heads,
        rope_theta,
        norm_eps,
        vocab_size,
        max_position_embeddings,
        squared_relu_tanh_clamp_scale,
        unemb_logits_in_fp32,
        hybrid_layer_pattern,
        gdp,
        dsa,
        moe,
        wide_residual,
        quantization,
        vision,
        mtp,
        raw_blocks,
    })
}

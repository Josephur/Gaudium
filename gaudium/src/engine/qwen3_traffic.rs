//! The precisions a described Qwen3 / Qwen3.5 / Qwen3.8 model runs with, read off its step graph (no
//! compile, no device).

use crate::engine::qwen3::{build_decode_step_graph, KV_CHUNK};
use crate::model_spec::{ModelFamily, ModelSpec};
use crate::graph::DataType as SynDataType;

/// Device data types and sizes the decode step graph of a model declares, by role: what a
/// description of the loaded model reports as its precision. Read off the graph description the
/// recipes are compiled from (no compile, no device).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepDtypes {
    /// The projection / MLP matrices (layer 0's gate matrix).
    pub matrix: Option<SynDataType>,
    /// The readout matrix (`lm_head`, or the tied embedding table).
    pub head: Option<SynDataType>,
    /// Attention keys (`None` for no full attention). The values differ for k8v4.
    pub kv: Option<SynDataType>,
    /// Recurrent state of the linear-attention layers (`None`: the model has none).
    pub state: Option<SynDataType>,
    /// Bytes of the MLP matrices of every layer; for a mixture-of-experts model these are the
    /// expert matrices (routed experts and the shared expert).
    pub mlp_bytes: u64,
}

/// See [`StepDtypes`]. Returns `None` when the checkpoint or run facts cannot describe a step.
pub fn step_dtypes(spec: &ModelSpec) -> Option<StepDtypes> {
    if !matches!(
        spec.family,
        ModelFamily::Qwen3 | ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe
    ) || !step_shape_is_describable(spec)
    {
        return None;
    }
    let gb = build_decode_step_graph(spec, KV_CHUNK, 1, &[]);
    let specs = gb.persistent_tensor_specs();
    let find = |pred: &dyn Fn(&str) -> bool| specs.iter().find(|t| pred(&t.0)).map(|t| t.1);
    let lm = crate::engine::lm_head::weight_name(spec);
    let is_mlp = |n: &str| {
        n.starts_with('L')
            && [
                "_W_gate", "_W_up", "_W_down", "_EW12", "_EW3", "_EQ12", "_EQ3", "_ES12", "_ES3",
                "_AQ12", "_AQ3", "_AS12", "_AS3", "_AZ12", "_AZ3", "_HW12", "_HW3",
            ]
            .iter()
            .any(|s| n.ends_with(s))
    };
    let mlp_bytes = specs
        .iter()
        .filter(|t| is_mlp(&t.0))
        .try_fold(0u64, |total, t| total.checked_add(t.3))?;
    Some(StepDtypes {
        matrix: find(&|n| n == "L0_W_gate"),
        head: find(&|n| n == lm),
        kv: find(&|n| n.ends_with("_kcache")),
        state: find(&|n| n.ends_with("_S_in")),
        mlp_bytes,
    })
}

// TODO(proof #1217): A described step has a final layer, valid attention
// dimensions, and a slot plan that covers each routed layer's one-row pass.
fn step_shape_is_describable(spec: &ModelSpec) -> bool {
    if spec.n_layers == 0 || spec.validate().is_err() {
        return false;
    }
    let layer_types = spec.layer_types.iter().take(spec.n_layers as usize);
    if layer_types
        .clone()
        .any(|t| !matches!(t.as_str(), "full_attention" | "linear_attention"))
    {
        return false;
    }
    if layer_types.clone().any(|t| t == "linear_attention")
        && (crate::core::shapes::validate_gdn(spec.gdn_k_heads, spec.gdn_v_heads, spec.gdn_conv_k)
            .is_err()
            || spec.gdn_k_dim != 128
            || spec.gdn_v_dim != 128)
    {
        return false;
    }
    if !spec.is_moe() {
        return spec.n_heads.checked_mul(spec.head_dim * 2).is_some();
    }

    let slots = spec.moe_slots;
    crate::engine::moe::supported_shape(spec)
        && crate::core::qwen4::moe_wide_inter_checked(
            spec.n_experts,
            spec.moe_intermediate,
            spec.shared_expert_intermediate,
        )
        .is_some()
        && (!spec.moe_routed
            || (0..spec.n_layers).all(|layer| {
                if let Some(ar) = &spec.autoround_plan {
                    if ar.layer(layer as usize).is_some() {
                        return ar.hot == 0 || crate::decisions::ms_pass_ok(1, ar.hot_rows);
                    }
                }
                (slots.layer_slots(layer, spec.n_layers, spec.n_experts) == spec.n_experts
                    || crate::decisions::ms_pass_ok(1, slots.rows))
                    && (!crate::engine::moe_pack::is_packed(spec, layer)
                        || slots.hot == 0
                        || crate::decisions::ms_pass_ok(1, slots.hot_rows))
            }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn qwen3_8b_spec() -> ModelSpec {
        let cfg = r#"{
          "model_type": "qwen3",
          "hidden_size": 4096,
          "intermediate_size": 12288,
          "num_hidden_layers": 36,
          "num_attention_heads": 32,
          "num_key_value_heads": 8,
          "head_dim": 128,
          "vocab_size": 151936,
          "rms_norm_eps": 1e-6,
          "rope_theta": 1000000.0,
          "tie_word_embeddings": false
        }"#;
        ModelSpec::from_config_json(cfg).unwrap()
    }

    fn qwen38_27b_spec() -> ModelSpec {
        let cfg = r#"{
          "architectures": ["Qwen3_5ForConditionalGeneration"],
          "model_type": "qwen3_5",
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
          }
        }"#;
        ModelSpec::from_config_json(cfg).unwrap()
    }

    #[test]
    fn step_dtypes_decline_shapes_that_cannot_build_a_step() {
        let mut spec = qwen3_8b_spec();
        spec.n_layers = 0;
        assert!(step_dtypes(&spec).is_none());

        let mut spec = qwen3_8b_spec();
        spec.n_kv_heads = 0;
        assert!(step_dtypes(&spec).is_none());

        let mut spec = qwen38_27b_spec();
        spec.layer_types[0] = "unrecognized_attention".into();
        assert!(step_dtypes(&spec).is_none());

        let mut spec = qwen38_27b_spec();
        spec.gdn_k_heads = 0;
        assert!(step_dtypes(&spec).is_none());
    }

    #[test]
    fn step_dtypes_decline_a_routed_slot_plan_that_cannot_hold_one_row() {
        let mut spec = crate::engine::moe::tests::qwen36_moe_spec();
        spec.moe_routed = true;
        spec.moe_slots.plan = crate::decisions::MsPlan::MsSpill(16, 1);
        assert!(step_dtypes(&spec).is_none());

        spec.moe_slots.rows = 1;
        spec.moe_slots.gate_ids = spec.experts_per_tok;
        assert!(step_dtypes(&spec).is_some());
    }

    #[test]
    fn step_dtypes_follow_the_run_precision_and_the_layer_kinds() {
        let dense = step_dtypes(&qwen3_8b_spec()).unwrap();
        assert_eq!(dense.matrix, Some(SynDataType::Bf16));
        assert_eq!(dense.head, Some(SynDataType::Bf16));
        assert_eq!(dense.kv, Some(SynDataType::Bf16));
        assert_eq!(
            dense.state, None,
            "no linear-attention layer, no recurrent state"
        );
        // gate + up + down of 36 layers, BF16
        assert_eq!(dense.mlp_bytes, 36 * 3 * 4096 * 12288 * 2);

        let mut hybrid = qwen38_27b_spec();
        let bf = step_dtypes(&hybrid).unwrap();
        assert_eq!(bf.matrix, Some(SynDataType::Bf16));
        assert_eq!(bf.state, Some(SynDataType::Float));
        hybrid.fp8_weights = true;
        let f8 = step_dtypes(&hybrid).unwrap();
        assert_eq!(f8.matrix, Some(SynDataType::Fp8_143));
        assert_eq!(
            f8.head,
            Some(SynDataType::Bf16),
            "the readout matrix stays BF16"
        );
        assert_eq!(f8.kv, Some(SynDataType::Bf16));
        assert_eq!(f8.mlp_bytes * 2, bf.mlp_bytes);
    }
}

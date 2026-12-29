//! Narrow ownership and re-export equivalence regression checks for `model_spec::nemochonk`.

use std::any::TypeId;
use std::fs;
use std::path::Path;

use gaudium::engine::nemochonk::spec as engine_spec;
use gaudium::model_spec::{nemochonk as neutral_spec, ModelFamily, ModelSpec};

/// Strips `//` line comments, `/* ... */` block comments, and double-quoted string literals so
/// ownership scans inspect Rust code paths rather than prose or test fixtures.
fn strip_comments_and_strings(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    while i < b.len() {
        if b[i] == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
        } else if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
            let mut depth = 1usize;
            i += 2;
            while i < b.len() && depth > 0 {
                if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
                    depth += 1;
                    i += 2;
                } else if b[i] == b'*' && b.get(i + 1) == Some(&b'/') {
                    depth -= 1;
                    i += 2;
                } else {
                    if b[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
        } else if b[i] == b'"' {
            i += 1;
            while i < b.len() && b[i] != b'"' {
                i += if b[i] == b'\\' { 2 } else { 1 };
            }
            i = (i + 1).min(b.len());
            out.push(' ');
        } else if b[i] == b'r'
            && (i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_'))
            && b[i + 1..].iter().find(|&&c| c != b'#') == Some(&b'"')
        {
            let hashes = b[i + 1..].iter().take_while(|&&c| c == b'#').count();
            let close = [&b"\""[..], &b"#".repeat(hashes)].concat();
            let start = i + 2 + hashes;
            let end = (start..b.len())
                .find(|&j| b[j..].starts_with(&close))
                .map(|j| j + close.len())
                .unwrap_or(b.len());
            i = end;
            out.push(' ');
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    out
}

#[test]
fn nemochonk_spec_is_owned_by_model_spec_without_engine_dependencies() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let neutral_dir = src.join("model_spec/nemochonk");

    // Single source tree lives under `model_spec/nemochonk/` with a clean module root.
    assert!(neutral_dir.join("mod.rs").is_file());
    assert!(neutral_dir.join("rattle.rs").is_file());
    assert!(
        !src.join("engine/nemochonk/spec.rs").exists(),
        "stale engine/nemochonk/spec.rs must not coexist with model_spec/nemochonk/"
    );
    assert!(
        !src.join("engine/nemochonk/spec").exists(),
        "stale engine/nemochonk/spec/ directory must not coexist with model_spec/nemochonk/"
    );
    assert!(
        !src.join("engine/nemochonk/spec_rattle.rs").exists(),
        "stale engine/nemochonk/spec_rattle.rs must not coexist with model_spec/nemochonk/"
    );

    // `engine::nemochonk::spec` is preserved solely via re-export.
    let engine_mod = strip_comments_and_strings(
        &fs::read_to_string(src.join("engine/nemochonk/mod.rs")).unwrap(),
    );
    assert!(
        engine_mod.contains("pub use crate::model_spec::nemochonk as spec;"),
        "engine/nemochonk/mod.rs must re-export model_spec::nemochonk as spec"
    );
    assert!(
        !engine_mod.contains("mod spec;"),
        "engine/nemochonk/mod.rs must not declare a duplicate `mod spec;`"
    );

    // Nothing under `model_spec/nemochonk/` may reference `crate::engine` or `engine::nemochonk`.
    let mut neutral_count = 0usize;
    for entry in fs::read_dir(&neutral_dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("rs") {
            continue;
        }
        neutral_count += 1;
        let code = strip_comments_and_strings(&fs::read_to_string(&path).unwrap());
        assert!(
            !code.contains("crate::engine") && !code.contains("engine::nemochonk"),
            "{} must not depend on crate::engine",
            path.display()
        );
    }
    assert!(neutral_count >= 15, "expected NemoChonk spec submodules, found {neutral_count}");

    // Common `model_spec` modules and its OpenRattle adapter must not reference `engine::nemochonk`.
    for rel in [
        "model_spec/mod.rs",
        "model_spec/types.rs",
        "model_spec/families.rs",
        "model_spec/parse.rs",
        "model_spec/validate.rs",
        "model_spec/helpers.rs",
        "model_spec/tests.rs",
        "model_spec_rattle.rs",
    ] {
        let path = src.join(rel);
        let code = strip_comments_and_strings(&fs::read_to_string(&path).unwrap());
        assert!(
            !code.contains("engine::nemochonk"),
            "{rel} must use model_spec::nemochonk rather than engine::nemochonk"
        );
    }
}

#[test]
fn public_reexport_preserves_types_constants_and_parsing_equivalence() {
    assert_eq!(neutral_spec::MXFP4_BLOCK_SIZE, engine_spec::MXFP4_BLOCK_SIZE);
    assert_eq!(neutral_spec::FP8_CACHE_GROUP_SIZE, engine_spec::FP8_CACHE_GROUP_SIZE);

    assert_eq!(TypeId::of::<neutral_spec::NemoChonkSpec>(), TypeId::of::<engine_spec::NemoChonkSpec>());
    assert_eq!(TypeId::of::<neutral_spec::SpecError>(), TypeId::of::<engine_spec::SpecError>());
    assert_eq!(TypeId::of::<neutral_spec::BlockSpec>(), TypeId::of::<engine_spec::BlockSpec>());
    assert_eq!(TypeId::of::<neutral_spec::BlockKind>(), TypeId::of::<engine_spec::BlockKind>());
    assert_eq!(TypeId::of::<neutral_spec::MixerSpec>(), TypeId::of::<engine_spec::MixerSpec>());
    assert_eq!(TypeId::of::<neutral_spec::FfnSpec>(), TypeId::of::<engine_spec::FfnSpec>());
    assert_eq!(TypeId::of::<neutral_spec::KvCacheFormat>(), TypeId::of::<engine_spec::KvCacheFormat>());
    assert_eq!(
        TypeId::of::<neutral_spec::IndexerCacheFormat>(),
        TypeId::of::<engine_spec::IndexerCacheFormat>()
    );
    assert_eq!(TypeId::of::<neutral_spec::StatePlanOpts>(), TypeId::of::<engine_spec::StatePlanOpts>());
    assert_eq!(
        TypeId::of::<neutral_spec::BlockFullFp8Reads>(),
        TypeId::of::<engine_spec::BlockFullFp8Reads>()
    );
    assert_eq!(
        TypeId::of::<neutral_spec::StageFullFp8Summary>(),
        TypeId::of::<engine_spec::StageFullFp8Summary>()
    );
    assert_eq!(TypeId::of::<neutral_spec::LinearWeightSpec>(), TypeId::of::<engine_spec::LinearWeightSpec>());
    assert_eq!(TypeId::of::<neutral_spec::TensorSpec>(), TypeId::of::<engine_spec::TensorSpec>());
    assert_eq!(TypeId::of::<neutral_spec::WeightFormat>(), TypeId::of::<engine_spec::WeightFormat>());
    assert_eq!(TypeId::of::<neutral_spec::TensorDtype>(), TypeId::of::<engine_spec::TensorDtype>());
    assert_eq!(TypeId::of::<neutral_spec::DsaConfig>(), TypeId::of::<engine_spec::DsaConfig>());
    assert_eq!(TypeId::of::<neutral_spec::DsaSharing>(), TypeId::of::<engine_spec::DsaSharing>());
    assert_eq!(TypeId::of::<neutral_spec::GdpConfig>(), TypeId::of::<engine_spec::GdpConfig>());
    assert_eq!(TypeId::of::<neutral_spec::MoeConfig>(), TypeId::of::<engine_spec::MoeConfig>());
    assert_eq!(TypeId::of::<neutral_spec::MtpConfig>(), TypeId::of::<engine_spec::MtpConfig>());
    assert_eq!(
        TypeId::of::<neutral_spec::WideResidualConfig>(),
        TypeId::of::<engine_spec::WideResidualConfig>()
    );
    assert_eq!(
        TypeId::of::<neutral_spec::QuantizationConfig>(),
        TypeId::of::<engine_spec::QuantizationConfig>()
    );
    assert_eq!(TypeId::of::<neutral_spec::VisionConfig>(), TypeId::of::<engine_spec::VisionConfig>());
    assert_eq!(TypeId::of::<neutral_spec::ResidualReadRef>(), TypeId::of::<engine_spec::ResidualReadRef>());
    assert_eq!(TypeId::of::<neutral_spec::ResidualWriteRef>(), TypeId::of::<engine_spec::ResidualWriteRef>());
    assert_eq!(
        TypeId::of::<neutral_spec::BlockResidualFlow>(),
        TypeId::of::<engine_spec::BlockResidualFlow>()
    );

    const MINI_PARAMS: &str = r#"{
      "dim": 256,
      "n_layers": 7,
      "head_dim": 256,
      "hidden_dim": 512,
      "n_heads": 4,
      "n_kv_heads": 1,
      "rope_theta": 10000.0,
      "norm_eps": 1e-05,
      "vocab_size": 1024,
      "tied_embeddings": false,
      "max_position_embeddings": 4096,
      "ragged_attention": null,
      "nope": "nope",
      "softmax_tanh_gating": null,
      "llama_4_scaling": null,
      "q_lora_rank": null,
      "qk_rope_head_dim": null,
      "qk_nope_head_dim": null,
      "kv_lora_rank": null,
      "v_head_dim": null,
      "ssmax_scaling": false,
      "lerope": false,
      "dsa": {
        "topk": 64,
        "n_heads": 4,
        "head_dim": 128,
        "rope_head_dim": 0,
        "match_nope": true,
        "ssmax_scaling": false,
        "norm_eps": 1e-06,
        "sharing": "off,off,off,full,off,off,off",
        "fp8_indexer": true,
        "fp8_kv_cache": true
      },
      "yarn": null,
      "kv_sharing": null,
      "moe": {
        "expert_parallel": 1,
        "expert_model_parallel": 1,
        "route_every_n": 1,
        "first_k_dense_replace": 0,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "num_expert_groups": 1,
        "num_expert_groups_per_tok": 1,
        "routed_scale": 3.16,
        "expert_hidden_dim": 128,
        "num_shared_experts": 1,
        "expert_latent_dim": 64,
        "expert_latent_rms_norm": true,
        "shortcut_moe_pos1": true,
        "experts_fake_quant": "mxfp4",
        "renorm_strategy": "NORMALIZED_SIGMOID",
        "use_load_balancing_bias": true,
        "router_bias_space": "score"
      },
      "vision_encoder": {
        "image_token_id": 10,
        "image_break_token_id": 12,
        "image_end_token_id": 13,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "mm_projector_id": "patch_merge",
        "spatial_merge_size": 2,
        "hidden_size": 128,
        "num_channels": 3,
        "image_size": 56,
        "max_image_size": 56,
        "patch_size": 14,
        "rope_theta": 10000.0,
        "add_pre_mm_projector_layer_norm": true,
        "adapter_bias": false,
        "projector_gelu_tanh_approximate": true
      },
      "mtp": {
        "n_layers": 1,
        "depth": 3,
        "ragged_attention": null,
        "target_activation_layers": "-1",
        "norm_strategy": "megatron",
        "dspark": null,
        "is_moe": true,
        "nope": "nope",
        "shortcut_moe": true,
        "dsa": {
          "topk": 64,
          "n_heads": 4,
          "head_dim": 128,
          "rope_head_dim": 0,
          "match_nope": true,
          "ssmax_scaling": false,
          "norm_eps": 1e-06,
          "sharing": null,
          "fp8_indexer": true,
          "fp8_kv_cache": false
        }
      },
      "hybrid_layer_pattern": "M-M*EME",
      "layer_naming_convention": "megatron",
      "ffn_type": "squared_relu",
      "squared_relu_tanh_clamp_scale": 16.0,
      "unemb_logits_in_fp32": true,
      "gdp": {
        "n_qk_heads": 4,
        "n_v_heads": 4,
        "qk_head_dim": 64,
        "v_head_dim": 32,
        "conv_kernel_size": 4,
        "output_gate": "mamba2",
        "decay": {
          "activation": "softplus",
          "lower_bound": null
        },
        "num_householder": 3
      },
      "residual": {
        "residual_discount": null,
        "wide_residual": {
          "num_residuals": 3,
          "wide_embedding": false,
          "write_init_scale": 0.01,
          "retention": {
            "init": 0.999,
            "max_forget": 0.1
          }
        }
      },
      "quantization": {
        "qscheme_act": "BLOCK",
        "qformat_weight": "fp8_e4m3",
        "qdynamic_act": true,
        "qscheme_weight": "BLOCK",
        "use_ue8m0_for_qscales": true,
        "block_size_out": 1,
        "block_size_in": 32,
        "quantize_kv_a": false,
        "qformat_act": "fp8_e4m3",
        "quantize_attn_projections": true,
        "quantize_indexer_q_projection": true
      },
      "converted": {
        "PackMxfp4RoutedExperts": true
      }
    }"#;

    let from_neutral = neutral_spec::NemoChonkSpec::from_params_json(MINI_PARAMS).unwrap();
    let from_reexport = engine_spec::NemoChonkSpec::from_params_json(MINI_PARAMS).unwrap();
    let from_model_spec = ModelSpec::from_config_json(MINI_PARAMS).unwrap();

    assert_eq!(from_neutral, from_reexport);
    assert_eq!(from_model_spec.family, ModelFamily::NemoChonk);
    assert_eq!(from_model_spec.nemochonk.as_deref(), Some(&from_neutral));
    assert_eq!(
        ModelSpec::from_nemochonk_spec(from_reexport.clone()),
        from_model_spec
    );
    assert_eq!(
        from_neutral.total_weight_bytes().unwrap(),
        from_reexport.total_weight_bytes().unwrap()
    );
    let opts = from_neutral.default_state_opts(4096, 2);
    assert_eq!(
        from_neutral.state_plan(opts).unwrap(),
        from_reexport.state_plan(opts).unwrap()
    );
    assert_eq!(
        neutral_spec::fullfp8_stage_summary(&from_neutral, 0, from_neutral.num_blocks, true, true, 0).unwrap(),
        engine_spec::fullfp8_stage_summary(&from_reexport, 0, from_reexport.num_blocks, true, true, 0).unwrap()
    );
    assert_eq!(from_neutral.tok_embeddings.name, "tok_embeddings.weight");
    assert_eq!(from_neutral.output.name, "output.weight");
}

//! Tests of the checkpoint configurations of every family.

use super::*;

/// NemoChonk's `params.json` has one reader, whichever language asks: both root keys name it, however they are written.
#[test]
fn a_params_json_goes_to_its_own_reader() {
    let nano = super::nemochonk::tests::NANO_PARAMS;
    let of = |t: &str| ModelSpec::from_config_json(t);
    let s = of(nano).unwrap();
    assert!(s.family == ModelFamily::NemoChonk && s.nemochonk.is_some() && s.indexer_kv_dtype.is_some());
    assert_eq!(s.nemochonk.as_deref(), Some(&super::nemochonk::tests::nano_spec_for_tests()));
    let flash = of(super::nemochonk::tests::FLASH_PARAMS).unwrap();
    assert_eq!(flash.family, ModelFamily::NemoChonk);
    assert_eq!(flash.nemochonk.as_deref(), Some(&super::nemochonk::tests::flash_spec_for_tests()));
    let escaped = nano.replacen("\"gdp\"", "\"g\\u0064p\"", 1);
    assert!(escaped != nano && format!("{:?}", of(&escaped).unwrap()) == format!("{s:?}"));
    // without one of the two keys, or with a fault in it, there is one answer too
    for (key, other) in [("\"gdp\"", "\"gdq\""), ("\"hybrid_layer_pattern\"", "\"hybrid\""), ("\"dim\"", "\"dom\"")] {
        assert!(nano.contains(key) && of(&nano.replacen(key, other, 1)).is_err(), "{key}");
    }
}

#[test]
fn nemochonk_spec_opaque_attachment_preserves_clone_eq_and_debug() {
    use std::sync::Arc;

    #[derive(Debug, PartialEq, Eq)]
    struct DummyCensus(u64);

    impl super::nemochonk::SpecAttachment for DummyCensus {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn eq_attachment(&self, other: &dyn super::nemochonk::SpecAttachment) -> bool {
            other.as_any().downcast_ref::<Self>().is_some_and(|o| self == o)
        }
    }

    let mut a = super::nemochonk::tests::nano_spec_for_tests();
    let mut b = a.clone();
    assert!(a.v2_census_attachment::<DummyCensus>().is_none());
    assert_eq!(a, b);

    a.set_v2_census_attachment(Some(Arc::new(DummyCensus(42))));
    assert_eq!(a.v2_census_attachment::<DummyCensus>(), Some(&DummyCensus(42)));
    assert_ne!(a, b);
    assert!(format!("{a:?}").contains("DummyCensus(42)"));

    let cloned = a.clone();
    assert_eq!(a, cloned);
    b.set_v2_census_attachment(Some(Arc::new(DummyCensus(42))));
    assert_eq!(a, b);
    b.set_v2_census_attachment(Some(Arc::new(DummyCensus(7))));
    assert_ne!(a, b);

    a.set_v2_census_attachment::<DummyCensus>(None);
    assert!(a.v2_census_attachment::<DummyCensus>().is_none());
}

#[test]
fn a_count_of_layers_is_bounded_before_memory_is_asked_for() {
    assert_eq!(checked_layers("k", 0), Ok(0));
    assert_eq!(checked_layers("k", MAX_LAYERS), Ok(MAX_LAYERS));
    assert!(checked_layers("k", MAX_LAYERS + 1).is_err());
    // the three ways to the list of layer kinds that make one entry per claimed layer
    let read = |text: &str| {
        let s = ModelSpec::from_config_json(text).map_err(|e| e.to_string())?;
        assert_eq!(s.layer_types.len() as u64, s.n_layers);
        Ok(s.n_layers)
    };
    for kinds in ["", r#""full_attention_interval": 4,"#, r#""local_layer_ids": [0, 2],"#] {
        let config = format!(
            r#"{{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", {kinds} "hidden_size": 1024,
            "intermediate_size": 3072, "vocab_size": 151936, "num_hidden_layers": 28, "num_attention_heads": 16,
            "num_key_value_heads": 8, "head_dim": 128}}"#
        );
        assert_layers_bounded(&config, r#""num_hidden_layers": 28"#, read);
    }
    // the image encoder of Muse Glimmer has its own count
    let glimmer = r#"{"architectures": ["MuseGlimmerForConditionalGeneration"], "model_type": "muse_glimmer",
        "text_config": {"model_type": "muse_glimmer_text", "hidden_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "layer_types": ["sliding_attention", "full_attention"]},
        "vision_config": {"hidden_size": 32, "num_attention_heads": 2, "num_hidden_layers": 50}}"#;
    assert_layers_bounded(glimmer, r#""num_hidden_layers": 50"#, |text| {
        let s = ModelSpec::from_config_json(text).map_err(|e| e.to_string())?;
        Ok(s.muse_glimmer.unwrap().vision.unwrap().num_hidden_layers)
    });
    // of two faults both languages name the same one: the text model's count, then the encoder's
    let both = glimmer.replace(r#""num_hidden_layers": 2,"#, r#""num_hidden_layers": 65538,"#).replace(r#""num_hidden_layers": 50"#, r#""num_hidden_layers": 65537"#);
    assert_eq!(ModelSpec::from_config_json(&both).unwrap_err().to_string(), "model_spec invalid dims: num_hidden_layers=65538 (at most 65536 layers)");
}

#[test]
fn parses_and_validates_qwen38_dense_and_qwen36_moe_and_gemma4() {
    let q38 = r#"{
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120, "intermediate_size": 17408, "vocab_size": 248320,
            "num_hidden_layers": 64, "num_attention_heads": 24, "num_key_value_heads": 4,
            "head_dim": 256, "full_attention_interval": 4,
            "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_conv_kernel_dim": 4
        },
        "vision_config": {"depth": 27}
    }"#;
    let s = ModelSpec::from_config_json(q38).unwrap();
    assert_eq!(s.family, ModelFamily::Qwen35Dense);
    assert_eq!(s.n_full_attention_layers(), 16);
    assert!(s.has_vision);
    s.validate().unwrap();

    let q36 = r#"{
        "architectures": ["Qwen3_5MoeForConditionalGeneration"],
        "model_type": "qwen3_5_moe",
        "quantization_config": {"quant_method": "fp8"},
        "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 2048, "intermediate_size": 512, "vocab_size": 248320,
            "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2,
            "head_dim": 256, "full_attention_interval": 4,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_conv_kernel_dim": 4,
            "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512
        }
    }"#;
    let m = ModelSpec::from_config_json(q36).unwrap();
    assert_eq!(m.family, ModelFamily::Qwen35Moe);
    assert!(m.fp8_quantized);
    m.validate().unwrap();

    let g4 = r#"{
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 5376, "intermediate_size": 21504, "vocab_size": 262144,
            "num_hidden_layers": 60, "num_attention_heads": 32, "num_key_value_heads": 16,
            "head_dim": 256, "global_head_dim": 512, "num_global_key_value_heads": 4,
            "sliding_window": 1024, "attention_k_eq_v": true,
            "rope_parameters": {
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}
            }
        }
    }"#;
    let g = ModelSpec::from_config_json(g4).unwrap();
    assert_eq!(g.family, ModelFamily::Gemma4);
    assert!(g.gemma4.as_ref().unwrap().k_eq_v);
    g.validate().unwrap();

    let g4_bad_audio = r#"{
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 1536, "intermediate_size": 6144, "vocab_size": 262144,
            "num_hidden_layers": 35, "num_attention_heads": 8, "num_key_value_heads": 1,
            "head_dim": 256, "global_head_dim": 512, "num_global_key_value_heads": 1,
            "sliding_window": 512, "attention_k_eq_v": false
        },
        "audio_config": {"attention_context_left": 0, "attention_context_right": 1}
    }"#;
    assert!(ModelSpec::from_config_json(g4_bad_audio)
        .unwrap()
        .validate()
        .is_err());

    let g4_bad_vision = r#"{
        "architectures": ["Gemma4ForConditionalGeneration"],
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 1536, "intermediate_size": 6144, "vocab_size": 262144,
            "num_hidden_layers": 35, "num_attention_heads": 8, "num_key_value_heads": 1,
            "head_dim": 256, "global_head_dim": 512, "num_global_key_value_heads": 1,
            "sliding_window": 512, "attention_k_eq_v": false
        },
        "vision_config": {"num_attention_heads": 0, "head_dim": 72, "hidden_size": 1152}
    }"#;
    assert!(ModelSpec::from_config_json(g4_bad_vision)
        .unwrap()
        .validate()
        .is_err());
}

/// `config.json` of Qwen/Qwen4-35B-A3B, as published.
const QWEN4_35B_A3B: &str = r#"
    {
     "architectures": [
      "Qwen4MoeForConditionalGeneration"
     ],
     "image_token_id": 248056,
     "language_model_only": false,
     "model_type": "qwen4_moe",
     "text_config": {
      "attention_bias": false,
      "attention_dropout": 0.0,
      "bos_token_id": 248044,
      "dtype": "bfloat16",
      "eos_token_id": 248044,
      "full_attention_interval": 4,
      "hc_count": 4,
      "hc_lowrank": 256,
      "head_dim": 256,
      "heads_per_ngram": 8,
      "hidden_act": "silu",
      "hidden_size": 2048,
      "indexer_budget": 2048,
      "indexer_compress_ratio": 4,
      "indexer_head_dim": 128,
      "indexer_kv_heads": 1,
      "indexer_n_heads": 4,
      "initializer_range": 0.02,
      "layer_types": [
       "linear_attention",
       "linear_attention",
       "linear_attention",
       "full_attention",
       "linear_attention",
       "linear_attention",
       "linear_attention",
       "full_attention",
       "linear_attention",
       "linear_attention",
       "linear_attention",
       "full_attention",
       "linear_attention",
       "linear_attention",
       "linear_attention",
       "full_attention",
       "linear_attention",
       "linear_attention",
       "linear_attention",
       "full_attention",
       "linear_attention",
       "linear_attention",
       "linear_attention",
       "full_attention",
       "linear_attention",
       "linear_attention",
       "linear_attention",
       "full_attention",
       "linear_attention",
       "linear_attention",
       "linear_attention",
       "full_attention",
       "linear_attention",
       "linear_attention",
       "linear_attention",
       "full_attention",
       "linear_attention",
       "linear_attention",
       "linear_attention",
       "full_attention"
      ],
      "linear_conv_kernel_dim": 4,
      "linear_key_head_dim": 128,
      "linear_num_key_heads": 16,
      "linear_num_value_heads": 32,
      "linear_value_head_dim": 128,
      "make_ngram_vocab_size_divisible_by": 512,
      "mamba_ssm_dtype": "float32",
      "max_position_embeddings": 1048576,
      "model_type": "qwen4_moe_text",
      "moe_intermediate_size": 512,
      "mtp": {
       "hybrid": true,
       "layer_types": [
        "full_attention"
       ],
       "mtp_use_hidden_state_from_layer": null,
       "num_hidden_layers": 1,
       "rope_theta": 10000000
      },
      "mtp_num_hidden_layers": 1,
      "mtp_use_dedicated_embeddings": false,
      "ngram_size": 3,
      "ngram_vocab_size_base": 10000000,
      "num_attention_heads": 16,
      "num_experts": 256,
      "num_experts_per_tok": 8,
      "num_hidden_layers": 40,
      "num_key_value_heads": 2,
      "output_gate_type": "sigmoid",
      "output_router_logits": false,
      "pad_token_id": null,
      "partial_rotary_factor": 0.25,
      "ple_conv_kernel_size": 4,
      "ple_embed_dim": 2048,
      "ple_layer_ids": [
       2
      ],
      "rms_norm_eps": 1e-06,
      "rope_parameters": {
       "mrope_interleaved": true,
       "mrope_section": [
        11,
        11,
        10
       ],
       "partial_rotary_factor": 0.25,
       "rope_theta": 10000000,
       "rope_type": "default"
      },
      "router_aux_loss_coef": 0.001,
      "shared_expert_intermediate_size": 512,
      "split_ngram_parts": 128,
      "tie_word_embeddings": false,
      "use_cache": true,
      "vocab_size": 248320
     },
     "tie_word_embeddings": false,
     "transformers_version": "5.26.0.dev0",
     "video_token_id": 248057,
     "vision_config": {
      "deepstack_visual_indexes": [],
      "depth": 27,
      "hidden_act": "gelu_pytorch_tanh",
      "hidden_size": 1152,
      "in_channels": 3,
      "initializer_range": 0.02,
      "intermediate_size": 4304,
      "model_type": "qwen4_moe_vision",
      "num_heads": 16,
      "num_position_embeddings": 2304,
      "out_hidden_size": 2048,
      "patch_size": 16,
      "spatial_merge_size": 2,
      "temporal_patch_size": 2
     },
     "vision_end_token_id": 248054,
     "vision_start_token_id": 248053
    }
"#;

/// `config.json` of Qwen/Qwen3-30B-A3B-Instruct-2507, as published.
const QWEN3_30B_A3B: &str = r#"
    {
     "architectures": [
      "Qwen3MoeForCausalLM"
     ],
     "attention_bias": false,
     "attention_dropout": 0.0,
     "bos_token_id": 151643,
     "decoder_sparse_step": 1,
     "eos_token_id": 151645,
     "head_dim": 128,
     "hidden_act": "silu",
     "hidden_size": 2048,
     "initializer_range": 0.02,
     "intermediate_size": 6144,
     "max_position_embeddings": 262144,
     "max_window_layers": 48,
     "mlp_only_layers": [],
     "model_type": "qwen3_moe",
     "moe_intermediate_size": 768,
     "norm_topk_prob": true,
     "num_attention_heads": 32,
     "num_experts": 128,
     "num_experts_per_tok": 8,
     "num_hidden_layers": 48,
     "num_key_value_heads": 4,
     "output_router_logits": false,
     "rms_norm_eps": 1e-06,
     "rope_scaling": null,
     "rope_theta": 10000000,
     "router_aux_loss_coef": 0.001,
     "sliding_window": null,
     "tie_word_embeddings": false,
     "torch_dtype": "bfloat16",
     "transformers_version": "4.51.0",
     "use_cache": true,
     "use_sliding_window": false,
     "vocab_size": 151936
    }
"#;

#[test]
fn parses_and_validates_qwen4_35b_a3b() {
    let s = ModelSpec::from_config_json(QWEN4_35B_A3B).unwrap();
    assert_eq!(s.family, ModelFamily::Qwen4Moe);
    assert_eq!(s.text_prefix, "model.language_model.");
    assert!(s.attn_gate && s.norm_plus1);
    assert_eq!((s.hidden, s.n_layers, s.vocab), (2048, 40, 248_320));
    assert_eq!((s.n_heads, s.n_kv_heads, s.head_dim, s.rotary_dim), (16, 2, 256, 64));
    assert_eq!((s.n_experts, s.experts_per_tok, s.moe_intermediate), (256, 8, 512));
    assert_eq!(s.shared_expert_intermediate, 512);
    assert!(s.norm_topk_prob);
    assert_eq!((s.gdn_k_heads, s.gdn_v_heads, s.gdn_conv_k), (16, 32, 4));
    assert_eq!(s.n_full_attention_layers(), 10);
    assert_eq!(s.n_linear_layers(), 30);
    assert_eq!(s.eos_token_ids, vec![248_044]);
    assert!(s.has_vision);
    assert!(!s.fp8_quantized);
    let q = s.qwen4.as_ref().unwrap();
    assert_eq!((q.hc_count, q.hc_lowrank), (4, 256));
    assert_eq!(q.ple_layer_ids, vec![2]);
    assert_eq!((q.ple_embed_dim, q.ple_conv_kernel_size), (2048, 4));
    assert_eq!((q.ngram_size, q.heads_per_ngram), (3, 8));
    assert_eq!(q.ngram_vocab_size_base, 10_000_000);
    assert_eq!(q.make_ngram_vocab_size_divisible_by, 512);
    assert_eq!(q.split_ngram_parts, 128);
    assert_eq!(q.seed, 1234);
    assert_eq!(
        (q.indexer_n_heads, q.indexer_kv_heads, q.indexer_head_dim),
        (4, 1, 128)
    );
    assert_eq!((q.indexer_budget, q.indexer_compress_ratio), (2048, 4));
    assert!(q.output_gate_sigmoid);
    assert_eq!(q.mtp_num_hidden_layers, 1);
    assert_eq!(q.mtp_rope_theta, 10_000_000.0);
    assert_eq!(
        (q.image_token_id, q.video_token_id, q.vision_start_token_id, q.vision_end_token_id),
        (248_056, 248_057, 248_053, 248_054)
    );
    s.validate().unwrap();
    // the dense-masked MoE kernels cover this shape; the shared expert is one block wide
    assert!(crate::engine::moe::supported_shape(&s));
    assert_eq!(crate::engine::moe::wide_inter(&s), 257 * 512);

    // the verified Qwen4 guards are the ones `validate` asks
    let with = |f: &dyn Fn(&mut Qwen4Spec)| {
        let mut b = s.clone();
        f(b.qwen4.as_mut().unwrap());
        b.validate()
    };
    assert!(with(&|q| q.hc_count = 1).is_err());
    // 1/3 cannot be folded into BF16 weights exactly (q4_hc_fold_exact); 2 can
    assert!(with(&|q| q.hc_count = 3).is_err());
    assert!(with(&|q| q.hc_count = 2).is_ok());
    assert!(with(&|q| q.hc_lowrank = 100).is_err());
    assert!(with(&|q| q.ple_embed_dim = 2050).is_err());
    assert!(with(&|q| q.indexer_kv_heads = 2).is_err());
    assert!(with(&|q| q.indexer_budget = 2047).is_err());
    assert!(with(&|q| q.indexer_head_dim = 32).is_err()); // rotary 64 > 32
    // (no PLE layer: its geometry is not asked)
    assert!(with(&|q| {
        q.ple_layer_ids.clear();
        q.ple_embed_dim = 2050;
    })
    .is_ok());
    let mut bad_shared = s.clone();
    bad_shared.shared_expert_intermediate = 500;
    assert!(bad_shared.validate().is_err());
    let mut no_geometry = s.clone();
    no_geometry.qwen4 = None;
    assert!(no_geometry.validate().is_err());
}

#[test]
fn qwen4_defaults_and_aliases() {
    // `qwen4_exp`, `indexed_attention` layers, the class defaults of absent fields
    let cfg = r#"{
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "text_config": {
            "model_type": "qwen4_exp_text",
            "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 4,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256,
            "hidden_act": "silu",
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "indexed_attention"],
            "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_conv_kernel_dim": 4,
            "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 512,
            "norm_topk_prob": false, "num_mtp_layers": 2,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25}
        }
    }"#;
    let s = ModelSpec::from_config_json(cfg).unwrap();
    assert_eq!(s.family, ModelFamily::Qwen4Moe);
    assert_eq!(s.n_full_attention_layers(), 1);
    assert!(s.is_full_attention_layer(3));
    assert!(!s.norm_topk_prob);
    // no shared width in the config: none
    assert_eq!(s.shared_expert_intermediate, 0);
    let q = s.qwen4.as_ref().unwrap();
    assert_eq!((q.hc_count, q.hc_lowrank), (4, 320));
    assert!(q.ple_layer_ids.is_empty());
    assert_eq!(q.ple_embed_dim, 2048);
    assert_eq!((q.ngram_vocab_size_base, q.make_ngram_vocab_size_divisible_by), (20_000_000, 128));
    assert_eq!((q.split_ngram_parts, q.seed), (512, 1234));
    assert_eq!((q.indexer_n_heads, q.indexer_head_dim, q.indexer_budget), (4, 256, 2048));
    assert!(!q.output_gate_sigmoid); // `hidden_act` silu
    assert_eq!(q.mtp_num_hidden_layers, 2);
    assert_eq!(q.mtp_rope_theta, 10_000_000.0);
    assert_eq!(q.image_token_id, -1);
    s.validate().unwrap();
}

#[test]
fn parses_and_validates_qwen3_30b_a3b_as_qwen3_moe() {
    let s = ModelSpec::from_config_json(QWEN3_30B_A3B).unwrap();
    // not a Qwen3.5 MoE: plain attention, plain RMSNorm, no linear-attention layers
    assert_eq!(s.family, ModelFamily::Qwen3Moe);
    assert!(!s.attn_gate && !s.norm_plus1);
    assert_eq!(s.text_prefix, "model.");
    assert_eq!((s.hidden, s.n_layers, s.vocab), (2048, 48, 151_936));
    assert_eq!((s.n_heads, s.n_kv_heads, s.head_dim, s.rotary_dim), (32, 4, 128, 128));
    assert_eq!(s.qg_dim(), 32 * 128);
    assert_eq!((s.n_experts, s.experts_per_tok, s.moe_intermediate), (128, 8, 768));
    assert_eq!(s.shared_expert_intermediate, 0);
    assert!(s.norm_topk_prob);
    assert_eq!(s.rope_theta, 10_000_000.0);
    assert_eq!(s.n_full_attention_layers(), 48);
    assert_eq!(s.n_linear_layers(), 0);
    assert_eq!(s.eos_token_ids, vec![151_645]);
    assert!(s.qwen4.is_none() && s.gemma4.is_none() && s.inkling2.is_none());
    s.validate().unwrap();
    // the hybrid MoE kernels do not cover it; its wide MLP has no shared block
    assert!(!crate::engine::moe::supported_shape(&s));
    assert_eq!(crate::engine::moe::wide_inter(&s), 128 * 768);

    // an unnamed MoE config: hybrid trunk -> Qwen3.5 MoE (with a shared expert as wide as
    // a routed one), plain trunk -> Qwen3 MoE
    let hybrid = r#"{"text_config": {"hidden_size": 2048, "vocab_size": 248320,
        "num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 2,
        "head_dim": 256, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
        "linear_conv_kernel_dim": 4, "num_experts": 256, "num_experts_per_tok": 8,
        "moe_intermediate_size": 512}}"#;
    let h = ModelSpec::from_config_json(hybrid).unwrap();
    assert_eq!(h.family, ModelFamily::Qwen35Moe);
    assert_eq!(h.shared_expert_intermediate, 512);
    let plain = r#"{"hidden_size": 2048, "vocab_size": 151936, "num_hidden_layers": 4,
        "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128,
        "num_experts": 128, "num_experts_per_tok": 8, "moe_intermediate_size": 768}"#;
    assert_eq!(
        ModelSpec::from_config_json(plain).unwrap().family,
        ModelFamily::Qwen3Moe
    );
}

#[test]
fn parses_embedding_architecture_and_sentence_transformers_pooling() {
    let cfg = r#"{
        "architectures": ["Qwen3VLForEmbedding"],
        "model_type": "qwen3vl",
        "hidden_size": 4096, "intermediate_size": 12288, "vocab_size": 151936,
        "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8,
        "head_dim": 128, "rope_theta": 5000000.0
    }"#;
    let s = ModelSpec::from_config_json(cfg).unwrap();
    assert_eq!(s.family, ModelFamily::Qwen3);
    assert!(s.is_embedding);
    assert_eq!(s.pooling, PoolingType::Last);
    s.validate().unwrap();

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("gaudium_pool_spec_{nanos}"));
    std::fs::create_dir_all(dir.join("1_Pooling")).unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{"architectures":["Qwen3Model"],"model_type":"qwen3","hidden_size":1024,"intermediate_size":3072,"vocab_size":151936,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":128}"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("1_Pooling/config.json"),
        r#"{"pooling_mode_mean_tokens":true,"pooling_mode_lasttoken":false,"pooling_mode_cls_token":false}"#,
    )
    .unwrap();
    let s2 = ModelSpec::from_config_file(dir.join("config.json")).unwrap();
    assert!(s2.is_embedding);
    assert_eq!(s2.pooling, PoolingType::Mean);
    // the newer files name the mode, and a load reads the spec through the model's text
    for (mode, want) in [("lasttoken", Some(PoolingType::Last)), ("mean", Some(PoolingType::Mean)), ("max", None)] {
        std::fs::write(dir.join("1_Pooling/config.json"), format!(r#"{{"embedding_dimension":1024,"pooling_mode":"{mode}"}}"#)).unwrap();
        let got = crate::engine::model_spec(&dir);
        assert_eq!(got.as_ref().ok().map(|s| (s.is_embedding, s.pooling)), want.map(|p| (true, p)), "{got:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// `config.json` of openbmb/MiniCPM-o-5_5 at revision 18ef3e5c94ad, as published.
const MINICPM_O_5_5: &str = include_str!("../../tests/data/minicpm-o-5_5.json");

#[test]
fn a_minicpm_o_file_is_its_text_decoder_under_the_name_it_is_saved_with() {
    let s = ModelSpec::from_config_json(MINICPM_O_5_5).unwrap();
    // the file names its decoder itself: the routed Qwen3.5 one, whose fields are at the root
    assert_eq!(s.family, ModelFamily::Qwen35Moe);
    assert_eq!((s.architecture.as_str(), s.model_type.as_str()), ("MiniCPMO", "minicpmo"));
    assert_eq!(s.text_prefix, "llm.model.");
    assert_eq!(s.head_tensor, "llm.lm_head.weight");
    assert!(!s.tie_word_embeddings);
    assert_eq!((s.hidden, s.n_layers), (2048, 40));
    // 248,168 tokens are no whole blocks of 128: the card holds 24 rows of zeros behind them
    assert_eq!((s.tokens, s.vocab), (248_168, 248_192));
    assert_eq!((s.n_heads, s.n_kv_heads, s.head_dim, s.rotary_dim), (16, 2, 256, 64));
    assert_eq!((s.n_experts, s.experts_per_tok, s.moe_intermediate), (256, 8, 512));
    assert_eq!(s.shared_expert_intermediate, 512);
    assert_eq!((s.gdn_k_heads, s.gdn_v_heads, s.gdn_conv_k), (16, 32, 4));
    assert_eq!((s.n_full_attention_layers(), s.n_linear_layers()), (10, 30));
    assert!(s.attn_gate && s.norm_plus1);
    assert_eq!(s.rope_theta, 10_000_000.0);
    assert_eq!(s.eos_token_ids, vec![248_046]);
    assert_eq!(s.stated_ctx, Some(262_144));
    assert!(s.has_vision && !s.fp8_quantized && !s.is_embedding);
    s.validate().unwrap();
    assert!(crate::engine::moe::supported_shape(&s));

    let m = s.minicpm_o.as_ref().unwrap();
    assert_eq!(m.version, "5.5");
    assert!(m.canvas_positions && m.has_audio && m.has_speech && m.duplex_slots);
    assert_eq!((m.audio_pool_step, m.audio_chunk_seconds), (5, 1.0));

    // the context is the one the file states: the longer one of the decoder's own model card
    // belongs to that checkpoint, not to this one
    let rope = s.rope_facts();
    assert!(rope.card.is_none() && rope.own_yarn.is_none());
    assert_eq!(rope.stated, Some(262_144));

    // every other checkpoint keeps its names
    let plain = ModelSpec::from_config_json(QWEN4_35B_A3B).unwrap();
    assert_eq!(plain.head_tensor, "lm_head.weight");
    assert!(plain.minicpm_o.is_none());
    assert_eq!((plain.tokens, plain.vocab), (248_320, 248_320));
}

#[test]
fn only_the_families_of_the_qwen3_engine_get_rows_in_whole_blocks() {
    use super::families::vocab_rows;
    for family in [ModelFamily::Qwen3, ModelFamily::Qwen3Moe, ModelFamily::Qwen35Dense, ModelFamily::Qwen35Moe] {
        for (tokens, rows) in [(0, 0), (1, 128), (127, 128), (128, 128), (129, 256), (151_936, 151_936), (248_168, 248_192), (248_320, 248_320)] {
            assert_eq!(vocab_rows(family, tokens), rows, "{family:?} {tokens}");
        }
    }
    // the others keep the count of their checkpoint, and the rule of their own engine for it
    for family in [ModelFamily::Qwen4Moe, ModelFamily::Gemma4, ModelFamily::Gemma4Assistant, ModelFamily::Inkling2, ModelFamily::MuseGlimmer] {
        assert_eq!(vocab_rows(family, 248_168), 248_168, "{family:?}");
    }
    // a Qwen4 checkpoint with such a count is still refused: its engine fills up no rows
    let odd = QWEN4_35B_A3B.replacen("248320", "248168", 1);
    assert_ne!(odd, QWEN4_35B_A3B);
    assert!(ModelSpec::from_config_json(&odd).unwrap().validate().is_err());
}

#[test]
fn a_minicpm_o_file_says_which_of_its_parts_were_saved() {
    let with = |from: &str, to: &str| {
        assert!(MINICPM_O_5_5.contains(from), "{from}");
        ModelSpec::from_config_json(&MINICPM_O_5_5.replacen(from, to, 1))
    };
    // a part switched off is not in the checkpoint, whatever its description says
    let s = with(r#""init_vision": true"#, r#""init_vision": false"#).unwrap();
    assert!(!s.has_vision);
    let s = with(r#""init_audio": true"#, r#""init_audio": false"#).unwrap();
    assert!(!s.minicpm_o.as_ref().unwrap().has_audio && s.has_vision);
    let s = with(r#""init_tts": true"#, r#""init_tts": false"#).unwrap();
    assert!(!s.minicpm_o.as_ref().unwrap().has_speech);
    // a part without its description is absent too
    let s = with(r#""audio_config""#, r#""no_audio_config""#).unwrap();
    assert!(!s.minicpm_o.as_ref().unwrap().has_audio);
    let s = with(r#""mrope_mode": "canvas""#, r#""mrope_mode": "plain""#).unwrap();
    assert!(!s.minicpm_o.as_ref().unwrap().canvas_positions);
    let s = with(r#""duplex_slot_protocol": true"#, r#""duplex_slot_protocol": false"#).unwrap();
    assert!(!s.minicpm_o.as_ref().unwrap().duplex_slots);

    // the dense decoder of the same line is read as well; any other is refused by name
    let dense = with(r#""text_model_type": "qwen3_5_moe_text""#, r#""text_model_type": "qwen3_5_text""#);
    assert_eq!(dense.unwrap().family, ModelFamily::Qwen35Dense);
    let other = with(r#""text_model_type": "qwen3_5_moe_text""#, r#""text_model_type": "llama""#);
    let Err(SpecError::Unsupported(why)) = other else { panic!("an unknown decoder was read") };
    assert!(why.contains("MiniCPM-o") && why.contains("'llama'") && why.contains("qwen3_5_moe_text"), "{why}");
}

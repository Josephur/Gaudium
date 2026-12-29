//! Tests of the model description.

use super::*;
use std::fs;
use std::path::Path;

#[test]
fn lazy_size_index_equality_observes_but_never_fills_the_cache() {
    let empty = LosslessSizes::default();
    let filled = empty.clone();
    assert_eq!(empty, filled);
    assert!(empty.get().is_none() && filled.get().is_none());
    filled.set(Ok(BTreeMap::from([("weights".into(), (8, 6))]))).unwrap();
    assert_ne!(empty, filled);
    assert_eq!(filled, filled.clone());
    let failed = LosslessSizes::default();
    failed.set(Err("invalid data".into())).unwrap();
    assert_ne!(failed, empty);
    assert_ne!(failed, filled);
    assert_eq!(failed, failed.clone());
}

pub(crate) fn nano_spec_for_tests() -> NemoChonkSpec {
    NemoChonkSpec::from_params_json(NANO_PARAMS).expect("nano params")
}

pub(crate) fn flash_spec_for_tests() -> NemoChonkSpec {
    NemoChonkSpec::from_params_json(FLASH_PARAMS).expect("flash params")
}

/// Copied `params.json` of NemoChonk-Nano-95B-A7B-Preview.
pub(crate) const NANO_PARAMS: &str = r#"{
  "dim": 3072,
  "n_layers": 72,
  "head_dim": 256,
  "hidden_dim": 12288,
  "n_heads": 16,
  "n_kv_heads": 1,
  "rope_theta": 10000.0,
  "norm_eps": 1e-05,
  "vocab_size": 262144,
  "tied_embeddings": false,
  "max_position_embeddings": 1048576,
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
    "topk": 2048,
    "n_heads": 4,
    "head_dim": 128,
    "rope_head_dim": 0,
    "match_nope": true,
    "ssmax_scaling": false,
    "norm_eps": 1e-06,
    "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off",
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
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "num_expert_groups": 1,
    "num_expert_groups_per_tok": 1,
    "routed_scale": 3.16,
    "expert_hidden_dim": 4096,
    "num_shared_experts": 1,
    "expert_latent_dim": 768,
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
    "intermediate_size": 6144,
    "num_hidden_layers": 30,
    "num_attention_heads": 16,
    "mm_projector_id": "patch_merge",
    "spatial_merge_size": 2,
    "hidden_size": 2048,
    "num_channels": 3,
    "image_size": 1540,
    "max_image_size": 1540,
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
      "topk": 2048,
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
  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
  "layer_naming_convention": "megatron",
  "ffn_type": "squared_relu",
  "squared_relu_tanh_clamp_scale": 16.0,
  "unemb_logits_in_fp32": true,
  "gdp": {
    "n_qk_heads": 24,
    "n_v_heads": 24,
    "qk_head_dim": 128,
    "v_head_dim": 64,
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

/// Copied `params.json` of NemoChonk-Flash-422B-A24B-Preview.
pub(crate) const FLASH_PARAMS: &str = r#"{
  "dim": 5632,
  "n_layers": 92,
  "head_dim": 256,
  "hidden_dim": 22528,
  "n_heads": 32,
  "n_kv_heads": 1,
  "rope_theta": 10000.0,
  "norm_eps": 1e-05,
  "vocab_size": 262144,
  "tied_embeddings": false,
  "max_position_embeddings": 1048576,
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
    "topk": 2048,
    "n_heads": 8,
    "head_dim": 128,
    "rope_head_dim": 0,
    "match_nope": true,
    "ssmax_scaling": false,
    "norm_eps": 1e-06,
    "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off",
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
    "num_experts": 512,
    "num_experts_per_tok": 10,
    "num_expert_groups": 1,
    "num_expert_groups_per_tok": 1,
    "routed_scale": 3.16,
    "expert_hidden_dim": 7168,
    "num_shared_experts": 1,
    "expert_latent_dim": 1536,
    "expert_latent_rms_norm": true,
    "shortcut_moe_pos1": true,
    "experts_fake_quant": "mxfp4",
    "renorm_strategy": "NORMALIZED_SIGMOID",
    "use_load_balancing_bias": true,
    "router_bias_space": "logit"
  },
  "vision_encoder": {
    "image_token_id": 10,
    "image_break_token_id": 12,
    "image_end_token_id": 13,
    "intermediate_size": 6144,
    "num_hidden_layers": 30,
    "num_attention_heads": 16,
    "mm_projector_id": "patch_merge",
    "spatial_merge_size": 2,
    "hidden_size": 2048,
    "num_channels": 3,
    "image_size": 1540,
    "max_image_size": 1540,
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
    "dsa": {
      "topk": 2048,
      "n_heads": 8,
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
  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-",
  "layer_naming_convention": "megatron",
  "ffn_type": "squared_relu",
  "squared_relu_tanh_clamp_scale": 16.0,
  "unemb_logits_in_fp32": true,
  "gdp": {
    "n_qk_heads": 40,
    "n_v_heads": 40,
    "qk_head_dim": 128,
    "v_head_dim": 64,
    "conv_kernel_size": 4,
    "output_gate": "mamba2",
    "decay": {
      "activation": "softplus",
      "lower_bound": -20.0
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
  "converted": {
    "PackMxfp4RoutedExperts": true
  }
}"#;

/// Small synthetic params exercising all four block symbols (`M`, `-`, `*`, `E`), MTP, vision,
/// and FP8 block scales, suitable for full synthetic index round-trip tests.
pub(super) const MINI_SCALED_PARAMS: &str = r#"{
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

pub(crate) fn make_index_json(tensors: &[TensorSpec], total_size: Option<u64>) -> String {
    let mut s = String::from("{");
    if let Some(ts) = total_size {
        s.push_str(&format!("\"metadata\":{{\"total_size\":{ts}}},"));
    }
    s.push_str("\"weight_map\":{");
    for (i, t) in tensors.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let shard = if i % 2 == 0 {
            "consolidated-00001-of-00002.safetensors"
        } else {
            "consolidated-00002-of-00002.safetensors"
        };
        s.push_str(&format!("\"{}\":\"{shard}\"", t.name));
    }
    s.push_str("}}");
    s
}

#[test]
fn nano_params_match_published_geometry_and_exact_checkpoint_bytes() {
    let spec = NemoChonkSpec::from_params_json(NANO_PARAMS).expect("nano params");
    assert_eq!(spec.dim, 3072);
    assert_eq!(spec.n_sublayers, 72);
    assert_eq!(spec.num_blocks, 40);
    assert_eq!(spec.num_gdp_blocks(), 32);
    assert_eq!(spec.num_sparse_mqa_blocks(), 8);
    assert_eq!(spec.num_dense_ffn_blocks(), 4);
    assert_eq!(spec.num_moe_blocks(), 28);
    assert_eq!(spec.moe.router_bias_space, RouterBiasSpace::Score);
    assert_eq!(spec.gdp.decay_lower_bound, None);
    assert!(spec.quantization.is_some());
    assert!(spec.scale_presence.dense_ffn);
    assert!(spec.scale_presence.sparse_attn);
    assert!(spec.scale_presence.indexer_q);
    assert!(spec.scale_presence.shared_experts);
    assert!(!spec.scale_presence.gdp);
    assert!(!spec.scale_presence.latent_moe_proj);
    assert!(spec.mtp.as_ref().unwrap().shortcut_moe);
    assert_eq!(spec.total_tensor_count, 60_861);
    // Must equal consolidated.safetensors.index.json metadata.total_size byte-for-byte.
    assert_eq!(spec.total_weight_bytes().unwrap(), 63_283_851_710);

    // Verify block 0 (M-), block 2 (M only), block 3 (*E at sublayer 5), block 4 (ME at sublayer 7).
    assert_eq!(spec.blocks[0].kind, BlockKind::GdpDense);
    assert_eq!(spec.blocks[0].mixer_ckpt_layer, 0);
    assert_eq!(spec.blocks[0].ffn_ckpt_layer, Some(1));

    assert_eq!(spec.blocks[2].kind, BlockKind::GdpOnly);
    assert_eq!(spec.blocks[2].mixer_ckpt_layer, 4);
    assert_eq!(spec.blocks[2].ffn_ckpt_layer, None);

    assert_eq!(spec.blocks[3].kind, BlockKind::SparseMqaShortcutMoe);
    assert_eq!(spec.blocks[3].mixer_ckpt_layer, 5);
    assert_eq!(spec.blocks[3].ffn_ckpt_layer, Some(5));

    assert_eq!(spec.blocks[4].kind, BlockKind::GdpShortcutMoe);
    assert_eq!(spec.blocks[4].mixer_ckpt_layer, 7);
    assert_eq!(spec.blocks[4].ffn_ckpt_layer, Some(7));

    // Residual border transfer size for 1 token in BF16: 3 * 3072 * 2 = 18,432 B.
    assert_eq!(spec.residual_border_bytes(1, TensorDtype::Bf16).unwrap(), 18_432);

    // State plan at full 1M context, 1 lane (default: BF16 attention K/V + FP8 indexer keys).
    let opts = spec.default_state_opts(1_048_576, 1);
    assert_eq!(opts.kv_format, KvCacheFormat::Bf16);
    assert_eq!(opts.indexer_format, IndexerCacheFormat::Fp8Group128);
    assert_eq!(opts.mtp_kv_format, KvCacheFormat::Bf16);
    let st = spec.state_plan(opts).unwrap();
    // 32 GDP blocks * (24 * 64 * 128 * 4) = 25,165,824 B recurrent.
    assert_eq!(st.trunk_recurrent_total, 25_165_824);
    // 32 GDP blocks * (16,896 * 3 * 2) = 3,244,032 B conv.
    assert_eq!(st.trunk_conv_total, 3_244_032);
    // 8 Sparse MQA blocks * 1,048,576 * 1024 = 8,589,934,592 B BF16 KV.
    assert_eq!(st.trunk_kv_total, 8_589_934_592);
    // 8 Indexers * 1,048,576 * 132 = 1,107,296,256 B FP8 indexer K.
    assert_eq!(st.trunk_indexer_total, 1_107_296_256);
    // 1 MTP block * 1,048,576 * 1024 BF16 KV + 132 FP8 indexer.
    assert_eq!(st.mtp_kv_total, 1_073_741_824);
    assert_eq!(st.mtp_indexer_total, 138_412_032);
    // FP8 attention K/V remains selectable (8 * 1,048,576 * 528 = 4,429,185,024 B).
    let mut opts_fp8 = opts;
    opts_fp8.kv_format = KvCacheFormat::Fp8Group128F32Scale;
    assert_eq!(spec.state_plan(opts_fp8).unwrap().trunk_kv_total, 4_429_185_024);
}

#[test]
fn flash_params_match_published_geometry_and_exact_checkpoint_bytes() {
    let spec = NemoChonkSpec::from_params_json(FLASH_PARAMS).expect("flash params");
    assert_eq!(spec.dim, 5632);
    assert_eq!(spec.n_sublayers, 92);
    assert_eq!(spec.num_blocks, 52);
    assert_eq!(spec.num_gdp_blocks(), 40);
    assert_eq!(spec.num_sparse_mqa_blocks(), 12);
    assert_eq!(spec.num_dense_ffn_blocks(), 4);
    assert_eq!(spec.num_moe_blocks(), 36);
    assert_eq!(spec.moe.router_bias_space, RouterBiasSpace::Logit);
    assert_eq!(spec.gdp.decay_lower_bound, Some(-20.0));
    assert!(spec.quantization.is_none());
    assert_eq!(spec.scale_presence, ModuleScalePresence::default());
    assert!(!spec.mtp.as_ref().unwrap().shortcut_moe);
    assert!(spec
        .mtp_weights
        .as_ref()
        .unwrap()
        .layers[0]
        .shortcut_moe_pre_norm
        .is_none());
    assert_eq!(spec.total_tensor_count, 77_432);
    // Must equal consolidated.safetensors.index.json metadata.total_size byte-for-byte.
    assert_eq!(spec.total_weight_bytes().unwrap(), 258_257_436_246);

    // Residual border transfer size for 1 token in BF16: 3 * 5632 * 2 = 33,792 B.
    assert_eq!(spec.residual_border_bytes(1, TensorDtype::Bf16).unwrap(), 33_792);

    // State plan at 1M context, 4 lanes (default: BF16 attention K/V + FP8 indexer keys).
    let opts = spec.default_state_opts(1_048_576, 4);
    assert_eq!(opts.kv_format, KvCacheFormat::Bf16);
    assert_eq!(opts.indexer_format, IndexerCacheFormat::Fp8Group128);
    let st = spec.state_plan(opts).unwrap();
    // 40 GDP * 4 lanes * (40 * 64 * 128 * 4) = 209,715,200 B.
    assert_eq!(st.trunk_recurrent_total, 209_715_200);
    // 40 GDP * 4 lanes * (28,160 * 3 * 2) = 27,033,600 B.
    assert_eq!(st.trunk_conv_total, 27_033_600);
    // 12 Sparse MQA * 4 lanes * 1,048,576 * 1024 = 51,539,607,552 B BF16 KV.
    assert_eq!(st.trunk_kv_total, 51_539_607_552);
    // 12 Indexers * 4 lanes * 1,048,576 * 132 = 6,643,777,536 B.
    assert_eq!(st.trunk_indexer_total, 6_643_777_536);
    // FP8 attention K/V remains selectable (12 * 4 * 1M * 528 = 26,575,110,144 B).
    let mut opts_fp8 = opts;
    opts_fp8.kv_format = KvCacheFormat::Fp8Group128F32Scale;
    assert_eq!(spec.state_plan(opts_fp8).unwrap().trunk_kv_total, 26_575_110_144);
}

#[test]
fn residual_stream_contract_distinguishes_block_input_and_post_mixer() {
    let spec = NemoChonkSpec::from_params_json(MINI_SCALED_PARAMS).unwrap();
    assert_eq!(spec.num_blocks, 4);

    // Block 0: M- (GdpDense)
    let b0 = &spec.blocks[0];
    assert_eq!(b0.kind, BlockKind::GdpDense);
    assert_eq!(b0.residual.reads.len(), 2);
    assert_eq!(b0.residual.reads[0].consumer, ResidualConsumer::Mixer);
    assert_eq!(b0.residual.reads[0].source, ResidualStage::BlockInput);
    assert_eq!(
        b0.residual.reads[0].read_logit.name,
        "layers.0.attention_connection.reader.read_logit"
    );
    assert_eq!(b0.residual.reads[1].consumer, ResidualConsumer::DenseFfn);
    assert_eq!(b0.residual.reads[1].source, ResidualStage::PostMixer);
    assert_eq!(
        b0.residual.reads[1].read_logit.name,
        "layers.1.ffn_connection.reader.read_logit"
    );
    assert_eq!(b0.residual.writes.len(), 2);
    assert_eq!(b0.residual.writes[0].stage_out, ResidualStage::PostMixer);
    assert_eq!(b0.residual.writes[1].stage_out, ResidualStage::BlockOutput);

    // Block 1: M (GdpOnly)
    let b1 = &spec.blocks[1];
    assert_eq!(b1.kind, BlockKind::GdpOnly);
    assert_eq!(b1.residual.reads.len(), 1);
    assert_eq!(b1.residual.writes.len(), 1);
    assert_eq!(b1.residual.writes[0].stage_out, ResidualStage::BlockOutput);

    // Block 2: *E (SparseMqaShortcutMoe) -> layers.3.*
    let b2 = &spec.blocks[2];
    assert_eq!(b2.kind, BlockKind::SparseMqaShortcutMoe);
    assert_eq!(b2.mixer_ckpt_layer, 3);
    assert_eq!(b2.ffn_ckpt_layer, Some(3));
    assert_eq!(b2.residual.reads.len(), 3);
    // Mixer and ShortcutRoutedMoe BOTH read BlockInput!
    assert_eq!(b2.residual.reads[0].consumer, ResidualConsumer::Mixer);
    assert_eq!(b2.residual.reads[0].source, ResidualStage::BlockInput);
    assert_eq!(
        b2.residual.reads[1].consumer,
        ResidualConsumer::ShortcutRoutedMoe
    );
    assert_eq!(b2.residual.reads[1].source, ResidualStage::BlockInput);
    assert_eq!(
        b2.residual.reads[1].read_logit.name,
        "layers.3.shortcut_moe_reader.read_logit"
    );
    assert_eq!(
        b2.residual.reads[1].norm_weight.name,
        "layers.3.shortcut_moe_pre_norm.weight"
    );
    // SharedExpert reads PostMixer!
    assert_eq!(b2.residual.reads[2].consumer, ResidualConsumer::SharedExpert);
    assert_eq!(b2.residual.reads[2].source, ResidualStage::PostMixer);
    assert_eq!(
        b2.residual.reads[2].read_logit.name,
        "layers.3.ffn_connection.reader.read_logit"
    );
    assert_eq!(b2.residual.writes[0].producer, ResidualProducer::Mixer);
    assert_eq!(b2.residual.writes[0].stage_out, ResidualStage::PostMixer);
    assert_eq!(b2.residual.writes[1].producer, ResidualProducer::CombinedMoe);
    assert_eq!(b2.residual.writes[1].stage_out, ResidualStage::BlockOutput);
}

#[test]
fn mini_params_and_synthetic_index_round_trip_and_from_dir() {
    let base = NemoChonkSpec::from_params_json(MINI_SCALED_PARAMS).unwrap();
    let tensors = base.all_tensors();
    let total = base.total_weight_bytes().unwrap();
    let idx_json = make_index_json(&tensors, Some(total));

    let with_idx =
        NemoChonkSpec::from_params_and_index_json(MINI_SCALED_PARAMS, Some(&idx_json))
            .expect("mini with valid index");
    assert_eq!(with_idx.total_tensor_count, tensors.len());
    assert_eq!(with_idx.total_weight_bytes().unwrap(), total);
    assert_eq!(with_idx.shards.len(), 2);
    assert!(with_idx.tok_embeddings.shard.is_some());

    // Exercise from_dir on a temporary directory.
    let tmp = std::env::temp_dir().join(format!(
        "gaudium-nemochonk-spec-test-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    fs::write(tmp.join("params.json"), MINI_SCALED_PARAMS).unwrap();
    fs::write(tmp.join("consolidated.safetensors.index.json"), &idx_json).unwrap();
    let from_disk = NemoChonkSpec::from_dir(&tmp).expect("from_dir");
    let _ = fs::remove_dir_all(&tmp);
    assert_eq!(from_disk.total_weight_bytes().unwrap(), total);
    assert_eq!(from_disk.total_tensor_count, tensors.len());
}

/// The whole reader, so a count that is taken has its tensors listed and counted too.
#[test]
fn the_counts_of_encoder_and_drafter_layers_are_bounded() {
    let encoder = |t: &str| {
        let s = NemoChonkSpec::from_params_json(t).map_err(|e| e.to_string())?;
        assert_eq!(s.vision_weights.unwrap().layers.len() as u64, s.vision.as_ref().unwrap().num_hidden_layers);
        Ok(s.vision.unwrap().num_hidden_layers)
    };
    let drafter = |t: &str| {
        let s = NemoChonkSpec::from_params_json(t).map_err(|e| e.to_string())?;
        assert_eq!(s.mtp_weights.unwrap().layers.len() as u64, s.mtp.as_ref().unwrap().n_layers);
        Ok(s.mtp.unwrap().n_layers)
    };
    for (params, layers) in [(NANO_PARAMS, 30), (FLASH_PARAMS, 30), (MINI_SCALED_PARAMS, 2)] {
        crate::model_spec::assert_layers_bounded(params, &format!("\"num_hidden_layers\": {layers}"), encoder);
        crate::model_spec::assert_layers_bounded(params, "\"n_layers\": 1", drafter);
    }
}

#[test]
fn a_model_may_have_no_encoder_and_no_drafter() {
    let without = |json: &str, key: &str, null: bool| {
        let at = json.find(&format!("\"{key}\": {{")).unwrap();
        let mut open = 0;
        let len = json[at..].find(|c| {
            open += i32::from(c == '{') - i32::from(c == '}');
            c == '}' && open == 0
        });
        let end = at + len.unwrap() + 1;
        assert!(json[end..].starts_with(','), "{key} is not the last key");
        match null {
            true => format!("{}\"{key}\": null{}", &json[..at], &json[end..]),
            false => format!("{}{}", &json[..at], &json[end + 1..]),
        }
    };
    for params in [NANO_PARAMS, FLASH_PARAMS, MINI_SCALED_PARAMS] {
        for null in [true, false] {
            let s = NemoChonkSpec::from_params_json(&without(params, "vision_encoder", null)).unwrap();
            assert!(s.vision.is_none() && s.vision_weights.is_none() && s.mtp.is_some());
            let s = NemoChonkSpec::from_params_json(&without(params, "mtp", null)).unwrap();
            assert!(s.mtp.is_none() && s.mtp_weights.is_none() && s.vision.is_some());
        }
    }
}

#[test]
fn tensors_are_counted_as_they_are_listed() {
    for params in [NANO_PARAMS, FLASH_PARAMS, MINI_SCALED_PARAMS] {
        for layers in [1, 3] {
            let s = NemoChonkSpec::from_params_json(&params.replace("\"n_layers\": 1,", &format!("\"n_layers\": {layers},"))).unwrap();
            assert_eq!(s.total_tensor_count, s.all_tensors().len());
        }
    }
}

#[test]
fn an_index_without_the_claimed_drafter_layers_is_refused_at_the_first() {
    let index = make_index_json(&NemoChonkSpec::from_params_json(MINI_SCALED_PARAMS).unwrap().all_tensors(), None);
    let most = MINI_SCALED_PARAMS.replace("\"n_layers\": 1,", &format!("\"n_layers\": {},", crate::model_spec::MAX_LAYERS));
    let e = NemoChonkSpec::from_params_and_index_json(&most, Some(&index)).unwrap_err().to_string();
    assert!(e.contains("mtp_layers.1."), "{e}");
}

#[test]
fn refuses_unknown_params_and_unsupported_options() {
    let cases: &[(&str, String, &str)] = &[
        (
            "unknown top-level key",
            MINI_SCALED_PARAMS.replacen("\"dim\": 256,", "\"dim\": 256, \"mystery\": 1,", 1),
            "unknown key \"mystery\"",
        ),
        (
            "unknown nested key in gdp",
            MINI_SCALED_PARAMS.replacen(
                "\"num_householder\": 3",
                "\"num_householder\": 3, \"extra_gdp\": true",
                1,
            ),
            "unknown key \"extra_gdp\"",
        ),
        (
            "invalid pattern char",
            MINI_SCALED_PARAMS.replace("\"M-M*EME\"", "\"M-X*EME\""),
            "unknown symbol 'X'",
        ),
        (
            "pattern length mismatch",
            MINI_SCALED_PARAMS.replace("\"M-M*EME\"", "\"M-M*EM\""),
            "does not match n_layers",
        ),
        (
            "consecutive FFN symbols",
            MINI_SCALED_PARAMS.replace("\"M-M*EME\"", "\"M--*EME\""),
            "consecutive FFN",
        ),
        (
            "leading FFN symbol",
            MINI_SCALED_PARAMS.replace("\"M-M*EME\"", "\"-MM*EME\""),
            "no preceding mixer",
        ),
        (
            "unsupported router_bias_space",
            MINI_SCALED_PARAMS.replace("\"score\"", "\"hybrid\""),
            "router_bias_space",
        ),
        (
            "unsupported ffn_type",
            MINI_SCALED_PARAMS.replace("\"squared_relu\"", "\"swiglu\""),
            "ffn_type",
        ),
        (
            "tied embeddings true",
            MINI_SCALED_PARAMS.replace("\"tied_embeddings\": false", "\"tied_embeddings\": true"),
            "tied_embeddings",
        ),
        (
            "wide_embedding true",
            MINI_SCALED_PARAMS.replace("\"wide_embedding\": false", "\"wide_embedding\": true"),
            "wide_embedding",
        ),
        (
            "unpacked experts",
            MINI_SCALED_PARAMS.replace(
                "\"PackMxfp4RoutedExperts\": true",
                "\"PackMxfp4RoutedExperts\": false",
            ),
            "PackMxfp4RoutedExperts",
        ),
        (
            "dsa sharing full on GDP",
            MINI_SCALED_PARAMS.replace(
                "\"off,off,off,full,off,off,off\"",
                "\"full,off,off,full,off,off,off\"",
            ),
            "must be \"off\" for GDP",
        ),
        (
            "dsa sharing shared before full",
            MINI_SCALED_PARAMS.replace(
                "\"off,off,off,full,off,off,off\"",
                "\"off,off,off,shared,off,off,off\"",
            ),
            "no preceding \"full\" indexer",
        ),
    ];

    for (label, json, needle) in cases {
        let err = NemoChonkSpec::from_params_json(json)
            .expect_err(&format!("case {label} should have been rejected"));
        assert!(
            err.to_string().contains(needle),
            "case {label}: expected error containing {needle:?}, got {err}"
        );
    }
}

#[test]
fn refuses_bad_safetensors_indexes() {
    let base = NemoChonkSpec::from_params_json(MINI_SCALED_PARAMS).unwrap();
    let tensors = base.all_tensors();
    let total = base.total_weight_bytes().unwrap();

    // Missing tensor.
    let missing_idx = make_index_json(&tensors[1..], None);
    let err = NemoChonkSpec::from_params_and_index_json(MINI_SCALED_PARAMS, Some(&missing_idx))
        .unwrap_err();
    assert!(err.to_string().contains("missing expected tensor"), "{err}");

    // Extra unknown tensor.
    let mut with_extra = tensors.clone();
    with_extra.push(TensorSpec::new(
        "layers.0.unknown_param.weight",
        TensorDtype::Bf16,
        vec![1],
        None,
    ));
    let extra_idx = make_index_json(&with_extra, None);
    let err = NemoChonkSpec::from_params_and_index_json(MINI_SCALED_PARAMS, Some(&extra_idx))
        .unwrap_err();
    assert!(err.to_string().contains("unexpected or unsupported tensor"), "{err}");

    // Wrong metadata.total_size.
    let bad_size_idx = make_index_json(&tensors, Some(total + 2));
    let err =
        NemoChonkSpec::from_params_and_index_json(MINI_SCALED_PARAMS, Some(&bad_size_idx))
            .unwrap_err();
    assert!(err.to_string().contains("metadata.total_size"), "{err}");

    // Partial FP8 qscale_weight set (drop one shared_experts.w1.qscale_weight).
    let partial: Vec<TensorSpec> = tensors
        .iter()
        .filter(|t| t.name != "layers.3.shared_experts.w1.qscale_weight")
        .cloned()
        .collect();
    let partial_idx = make_index_json(&partial, None);
    let err =
        NemoChonkSpec::from_params_and_index_json(MINI_SCALED_PARAMS, Some(&partial_idx))
            .unwrap_err();
    assert!(err.to_string().contains("inconsistent FP8 qscale_weight"), "{err}");

    // Unexpected qscale_weight when quantization is absent.
    let unquant_params = MINI_SCALED_PARAMS.replace(
        "\"quantization\": {",
        "\"quantization\": null, \"_drop\": {",
    );
    // Strip the quantization block cleanly instead of adding _drop:
    let q_pos = MINI_SCALED_PARAMS.find("\"quantization\":").unwrap();
    let c_pos = MINI_SCALED_PARAMS.find("\"converted\":").unwrap();
    let _ = unquant_params;
    let flash_like_mini = format!(
        "{}{}",
        &MINI_SCALED_PARAMS[..q_pos],
        &MINI_SCALED_PARAMS[c_pos..]
    );
    let err =
        NemoChonkSpec::from_params_and_index_json(&flash_like_mini, Some(&make_index_json(&tensors, None)))
            .unwrap_err();
    assert!(
        err.to_string().contains("has no quantization block"),
        "{err}"
    );
}

#[test]
#[ignore]
fn checkpoint_dir_from_env_validates_every_tensor_and_byte() {
    let dir = std::env::var("GAUDIUM_NEMOCHONK_DIR")
        .expect("set GAUDIUM_NEMOCHONK_DIR to a directory with params.json and index");
    let spec = NemoChonkSpec::from_dir(Path::new(&dir)).expect("valid checkpoint dir");
    assert!(spec.index_total_size.is_some());
    assert_eq!(
        spec.total_weight_bytes().unwrap(),
        spec.index_total_size.unwrap()
    );
    assert!(spec.shards.len() >= 1);
    assert!(spec.shard_of("tok_embeddings.weight").is_some());
}

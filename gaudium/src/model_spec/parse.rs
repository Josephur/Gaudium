//! Pure-Rust `config.json` parser (`ModelSpec::from_config_json_in_rust`).

#[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
use crate::json::parse_json;
use crate::json::JsonValue;

use super::declared::{declared_weights, DeclaredWeights};
use super::families::{
    detect_family, is_minicpm_o, minicpm_o_text_family, parse_gemma4, parse_inkling2, parse_minicpm_o,
    parse_muse_glimmer, parse_qwen4, vocab_rows,
};
use super::helpers::{bool_field, checked_layers, f64_field, own_yarn, str_field, u64_field};
use super::types::{
    ModelFamily, ModelSpec, MoeSlots, PoolingType, SpecError, INKLING2_PREFIX, MINICPM_O_ROOT,
};

impl ModelSpec {
    #[doc(hidden)]
    pub fn from_config_json_in_rust(text: &str) -> Result<Self, SpecError> {
        #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
        let root = crate::json::parse_in_rust(text.as_bytes())?;
        #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
        let root = parse_json(text)?;
        if root.get("hybrid_layer_pattern").is_some() && root.get("gdp").is_some() {
            return Self::of_params_json(text);
        }
        let architecture = root
            .get("architectures")
            .and_then(JsonValue::as_array)
            .and_then(|a| a.first())
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_owned();
        let model_type = str_field(&root, "model_type").to_owned();
        // a MiniCPM-o file states its text decoder's fields at its root, whatever else it holds
        let wrapped = is_minicpm_o(&model_type);
        let tc = match wrapped {
            true => &root,
            false => root.get("text_config").unwrap_or(&root),
        };
        let family = match wrapped {
            true => minicpm_o_text_family(str_field(&root, "text_model_type"))?,
            false => detect_family(&architecture, &model_type, str_field(tc, "model_type"), tc)?,
        };

        let hidden = u64_field(tc, "hidden_size");
        let intermediate = u64_field(tc, "intermediate_size");
        let tokens = u64_field(tc, "vocab_size");
        let vocab = vocab_rows(family, tokens);
        let n_layers = checked_layers("num_hidden_layers", u64_field(tc, "num_hidden_layers"))
            .map_err(SpecError::InvalidDims)?;
        let n_heads = u64_field(tc, "num_attention_heads");
        let n_kv_heads = u64_field(tc, "num_key_value_heads");
        let head_dim = {
            let d = u64_field(tc, "head_dim");
            if d > 0 { d } else { hidden.checked_div(n_heads).unwrap_or(0) }
        };
        let rms_eps = f64_field(tc, "rms_norm_eps", 1e-6);
        let rope_theta = tc
            .get("rope_parameters")
            .and_then(|rp| rp.get("rope_theta"))
            .and_then(JsonValue::as_f64)
            .unwrap_or_else(|| f64_field(tc, "rope_theta", 1_000_000.0));
        let partial_rotary_factor = tc
            .get("rope_parameters")
            .and_then(|rp| rp.get("partial_rotary_factor"))
            .and_then(JsonValue::as_f64)
            .unwrap_or_else(|| f64_field(tc, "partial_rotary_factor", 1.0));
        let rotary_dim = ((head_dim as f64) * partial_rotary_factor).round() as u64;
        let stated_ctx = ["max_position_embeddings", "model_max_length"]
            .iter()
            .find_map(|k| tc.get(k).and_then(JsonValue::as_u64).filter(|&n| n > 0));
        let rope_yarn = match family {
            ModelFamily::Qwen3
            | ModelFamily::Qwen3Moe
            | ModelFamily::Qwen35Dense
            | ModelFamily::Qwen35Moe
            | ModelFamily::Qwen4Moe => own_yarn(tc, stated_ctx)?,
            // their engines read their own rotary fields
            _ => None,
        };
        let tie_word_embeddings = bool_field(
            &root,
            "tie_word_embeddings",
            bool_field(tc, "tie_word_embeddings", false),
        );
        let text_prefix = if wrapped {
            format!("{MINICPM_O_ROOT}model.")
        } else if family == ModelFamily::Inkling2 {
            INKLING2_PREFIX.to_owned()
        } else if root.get("text_config").is_some() {
            "model.language_model.".to_owned()
        } else {
            "model.".to_owned()
        };
        let attn_gate = matches!(
            family,
            ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe | ModelFamily::Qwen4Moe
        );
        let norm_plus1 = matches!(
            family,
            ModelFamily::Qwen35Dense
                | ModelFamily::Qwen35Moe
                | ModelFamily::Qwen4Moe
                | ModelFamily::MuseGlimmer
        );
        let mut eos_token_ids = Vec::new();
        for src in [tc.get("eos_token_id"), root.get("eos_token_id")]
            .into_iter()
            .flatten()
        {
            if let Some(id) = src.as_i64() {
                if !eos_token_ids.contains(&(id as i32)) {
                    eos_token_ids.push(id as i32);
                }
            } else if let Some(arr) = src.as_array() {
                for item in arr {
                    if let Some(id) = item.as_i64() {
                        if !eos_token_ids.contains(&(id as i32)) {
                            eos_token_ids.push(id as i32);
                        }
                    }
                }
            }
        }
        if eos_token_ids.is_empty() && matches!(family, ModelFamily::Qwen3 | ModelFamily::Qwen3Moe) {
            eos_token_ids.extend_from_slice(&[151_645, 151_643]);
        }

        let layer_types: Vec<String> =
            if let Some(local) = tc.get("local_layer_ids").and_then(JsonValue::as_array) {
                // the layers with a sliding window are listed; every other layer is global
                let local: Vec<u64> = local.iter().filter_map(JsonValue::as_u64).collect();
                (0..n_layers)
                    .map(|l| {
                        if local.contains(&l) {
                            "sliding_attention".to_owned()
                        } else {
                            "full_attention".to_owned()
                        }
                    })
                    .collect()
            } else if let Some(arr) = tc.get("layer_types").and_then(JsonValue::as_array) {
                arr.iter()
                    .map(|x| match x.as_str().unwrap_or("") {
                        // a Qwen4 indexed-attention layer is a full-attention layer (with its KV
                        // cache) whose keys a QSA indexer selects from
                        "indexed_attention" => "full_attention".to_owned(),
                        t => t.to_owned(),
                    })
                    .collect()
            } else {
                let interval = u64_field(tc, "full_attention_interval");
                if interval > 0 {
                    (0..n_layers)
                        .map(|l| {
                            if (l + 1) % interval == 0 {
                                "full_attention".to_owned()
                            } else {
                                "linear_attention".to_owned()
                            }
                        })
                        .collect()
                } else {
                    vec!["full_attention".to_owned(); n_layers as usize]
                }
            };

        let gdn_k_heads = u64_field(tc, "linear_num_key_heads");
        let gdn_v_heads = u64_field(tc, "linear_num_value_heads");
        let gdn_k_dim = {
            let v = u64_field(tc, "linear_key_head_dim");
            if v > 0 { v } else if gdn_k_heads > 0 { 128 } else { 0 }
        };
        let gdn_v_dim = {
            let v = u64_field(tc, "linear_value_head_dim");
            if v > 0 { v } else if gdn_v_heads > 0 { 128 } else { 0 }
        };
        let gdn_conv_k = u64_field(tc, "linear_conv_kernel_dim");

        let mut n_experts = u64_field(tc, "num_experts");
        let experts_per_tok = u64_field(tc, "num_experts_per_tok");
        let mut moe_intermediate = u64_field(tc, "moe_intermediate_size");
        let shared_expert_intermediate = match tc
            .get("shared_expert_intermediate_size")
            .and_then(JsonValue::as_u64)
        {
            Some(v) => v,
            None if family == ModelFamily::Qwen35Moe => moe_intermediate,
            None => 0,
        };
        let norm_topk_prob = bool_field(tc, "norm_topk_prob", true);

        let inkling2 = if family == ModelFamily::Inkling2 {
            n_experts = u64_field(tc, "n_routed_experts");
            moe_intermediate = intermediate;
            Some(parse_inkling2(&root, tc, vocab))
        } else {
            None
        };
        let qwen4 = (family == ModelFamily::Qwen4Moe)
            .then(|| parse_qwen4(&root, tc, hidden, rope_theta));
        let muse_glimmer = if family == ModelFamily::MuseGlimmer {
            Some(parse_muse_glimmer(&root, tc, &layer_types, rope_theta)?)
        } else {
            None
        };

        let minicpm_o = wrapped.then(|| parse_minicpm_o(&root));
        // (a MiniCPM-o file may be saved without the encoder its `vision_config` describes)
        let has_vision = root
            .get("vision_config")
            .and_then(JsonValue::as_object)
            .is_some()
            && (!wrapped || bool_field(&root, "init_vision", true));
        let autoround = crate::engine::moe_autoround::AutoRoundConfig::from_config_root(&root)
            .map_err(SpecError::Unsupported)?;
        let declared = match autoround {
            Some(_) => DeclaredWeights::Plain,
            None => declared_weights(family, &root),
        };

        let gemma4 = matches!(family, ModelFamily::Gemma4 | ModelFamily::Gemma4Assistant)
            .then(|| parse_gemma4(&root, tc, &architecture, head_dim, n_kv_heads));

        let is_embedding = bool_field(
            &root,
            "gaudium_embedding",
            architecture.contains("Embedding"),
        );
        let pooling = root
            .get("gaudium_pooling")
            .and_then(JsonValue::as_str)
            .and_then(PoolingType::parse)
            .unwrap_or(PoolingType::Last);

        Ok(Self {
            family,
            architecture,
            model_type,
            hidden,
            intermediate,
            vocab,
            tokens,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            rms_eps,
            rope_theta,
            rotary_dim,
            rope_yarn,
            stated_ctx,
            tie_word_embeddings,
            text_prefix,
            head_tensor: match wrapped {
                true => format!("{MINICPM_O_ROOT}lm_head.weight"),
                false => "lm_head.weight".to_owned(),
            },
            attn_gate,
            norm_plus1,
            eos_token_ids,
            layer_types,
            gdn_k_heads,
            gdn_v_heads,
            gdn_k_dim,
            gdn_v_dim,
            gdn_conv_k,
            n_experts,
            experts_per_tok,
            moe_intermediate,
            shared_expert_intermediate,
            norm_topk_prob,
            has_vision,
            fp8_quantized: declared == DeclaredWeights::Fp8,
            unread_weights: declared.unread(),
            fp8_weights: false,
            lbf16_weights: false,
            bf16_sites: Default::default(),
            fp8_moe_experts: false,
            lm_head: crate::engine::lm_head::LmHeadPrecision::Bf16,
            moe_routed: false,
            direct_experts: false,
            chunk_slots: 0,
            moe_slots: MoeSlots::default(),
            autoround,
            autoround_plan: None,
            kv_dtype: crate::decisions::KvDtype::KvBf16,
            bf16_values: false,
            indexer_kv_dtype: None,
            fp8_values: false,
            gemma4,
            inkling2,
            qwen4,
            muse_glimmer,
            minicpm_o,
            nemochonk: None,
            is_embedding,
            pooling,
            disk_format: None,
        })
    }
}

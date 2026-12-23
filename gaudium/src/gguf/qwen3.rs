//! GGUF metadata, synthetic config JSON, and lazy tensor store for Qwen3 and Qwen3-VL
//! (`arch = "qwen3" | "qwen3vl" | "qwen3_vl"`), including causal LMs and embedding models.

use std::path::Path;
use std::sync::Arc;

use crate::gguf::adapter::{register, GgufView, ViewSpec};
use crate::gguf::{Gguf, GgufError, TensorInfo};
use crate::safetensors::SafetensorsStore;

/// Whether `g` belongs to the dense `qwen3` / `qwen3vl` GGUF architecture family.
pub fn is_family(g: &Gguf) -> bool {
    matches!(g.arch(), "qwen3" | "qwen3vl" | "qwen3_vl")
}

/// Whether a `qwen3` / `qwen3vl` GGUF describes an embedding checkpoint rather than a causal LM.
pub fn is_embedding_gguf(g: &Gguf) -> bool {
    if !is_family(g) {
        return false;
    }
    if g.arch_kv("pooling_type")
        .and_then(|v| v.as_u64())
        .is_some_and(|p| (1..=4).contains(&p))
    {
        return true;
    }
    if let Some(tags) = g.kv("general.tags").and_then(|v| v.as_array()) {
        for idx in 0..tags.len() {
            if tags
                .get(idx)
                .and_then(|v| v.as_str())
                .is_some_and(|s| s.to_ascii_lowercase().contains("embedding"))
            {
                return true;
            }
        }
    }
    for key in ["general.name", "general.basename"] {
        if let Some(s) = g.get_str(key) {
            let low = s.to_ascii_lowercase();
            if low.contains("embedding") || low.contains("-embed") || low.contains("_embed") {
                return true;
            }
        }
    }
    g.kv("tokenizer.ggml.add_eos_token")
        .and_then(|v| v.as_bool())
        == Some(true)
        && g.tensor("output.weight").is_none()
}

/// Default pooling mode advertised by a `qwen3` / `qwen3vl` GGUF (`"last"`, `"mean"`, or `"cls"`).
pub fn pooling_type(g: &Gguf) -> &'static str {
    match g.arch_kv("pooling_type").and_then(|v| v.as_u64()) {
        Some(1) => "mean",
        Some(2) => "cls",
        _ => "last",
    }
}

fn arch_u64(g: &Gguf, suffix: &str) -> Result<u64, String> {
    g.arch_kv(suffix)
        .and_then(|v| v.as_u64())
        .ok_or_else(|| format!("missing GGUF key '{}.{}'", g.arch(), suffix))
}

fn arch_f64(g: &Gguf, suffix: &str) -> Option<f64> {
    g.arch_kv(suffix).and_then(|v| v.as_f64())
}

fn rotary_dim_of(g: &Gguf, head_dim: u64) -> u64 {
    if let Some(dim) = g
        .arch_kv("rope.dimension_count")
        .and_then(|v| v.as_u64())
        .filter(|&d| d > 0)
    {
        return dim.min(head_dim);
    }
    if let Some(secs) = g
        .arch_kv("rope.dimension_sections")
        .and_then(|v| v.as_array())
        .and_then(|a| a.to_i64())
    {
        let sum: u64 = secs
            .iter()
            .filter_map(|&s| u64::try_from(s).ok())
            .sum();
        if sum > 0 {
            return sum.saturating_mul(2).min(head_dim);
        }
    }
    head_dim
}

fn format_float(v: f64, default: &str) -> String {
    if v.is_finite() && v > 0.0 {
        format!("{v}")
    } else {
        default.to_owned()
    }
}

/// Builds a synthetic HuggingFace-style `config.json` string from `g`'s Qwen3 / Qwen3-VL KVs.
///
/// Emits flat top-level fields (without a `text_config` wrapper) so [`crate::model_spec::ModelSpec`]
/// selects `text_prefix = "model."`, matching [`open_store`]'s mapped tensor names.
pub fn config_json(g: &Gguf) -> Result<String, String> {
    if !is_family(g) {
        return Err(format!("not a qwen3/qwen3vl GGUF architecture: '{}'", g.arch()));
    }
    let hidden = arch_u64(g, "embedding_length")?;
    let intermediate = arch_u64(g, "feed_forward_length")?;
    let n_layers = arch_u64(g, "block_count")?;
    let nh = arch_u64(g, "attention.head_count")?;
    let nkv = arch_u64(g, "attention.head_count_kv")?;
    let head_dim = g
        .arch_kv("attention.key_length")
        .and_then(|v| v.as_u64())
        .unwrap_or_else(|| hidden / nh.max(1));
    let vocab = g
        .kv("tokenizer.ggml.tokens")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .or_else(|| g.tensor("token_embd.weight").map(|t| t.rows()))
        .ok_or_else(|| "missing vocabulary size in qwen3 GGUF".to_string())?;
    let rotary_dim = rotary_dim_of(g, head_dim);
    let prf = if head_dim > 0 {
        rotary_dim as f64 / head_dim as f64
    } else {
        1.0
    };
    let eps = format_float(
        arch_f64(g, "attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
        "1e-6",
    );
    let theta = format_float(arch_f64(g, "rope.freq_base").unwrap_or(1_000_000.0), "1000000.0");
    let ctx = g
        .arch_kv("context_length")
        .and_then(|v| v.as_u64())
        .unwrap_or(32_768);

    let mut eos = Vec::new();
    for k in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"] {
        if let Some(id) = g.kv(k).and_then(|v| v.as_u64()) {
            let id = id as i32;
            if !eos.contains(&id) {
                eos.push(id);
            }
        }
    }

    let is_emb = is_embedding_gguf(g);
    let pooling = pooling_type(g);
    let tie = !is_emb && g.tensor("output.weight").is_none();
    let arch_name = match (is_emb, g.arch()) {
        (true, "qwen3vl" | "qwen3_vl") => "Qwen3VLForEmbedding",
        (true, _) => "Qwen3ForEmbedding",
        (false, "qwen3vl" | "qwen3_vl") => "Qwen3VLForConditionalGeneration",
        (false, _) => "Qwen3ForCausalLM",
    };
    let eos_list = eos
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(",");

    Ok(format!(
        r#"{{"architectures":["{arch_name}"],"model_type":"{model_type}","hidden_size":{hidden},"intermediate_size":{intermediate},"vocab_size":{vocab},"num_hidden_layers":{n_layers},"num_attention_heads":{nh},"num_key_value_heads":{nkv},"head_dim":{head_dim},"rms_norm_eps":{eps},"rope_theta":{theta},"partial_rotary_factor":{prf:.12},"max_position_embeddings":{ctx},"rope_scaling":{{{scaling}}},"tie_word_embeddings":{tie},"eos_token_id":[{eos_list}],"gaudium_embedding":{is_emb},"gaudium_pooling":"{pooling}"}}"#,
        model_type = g.arch(),
        scaling = g.rope_scaling_fields(),
    ))
}

fn map_tensor(_g: &Gguf, t: &TensorInfo) -> Result<Vec<(String, ViewSpec)>, GgufError> {
    let mapped = match t.name.as_str() {
        "token_embd.weight" => vec![("model.embed_tokens.weight".into(), ViewSpec::whole())],
        "output_norm.weight" => vec![("model.norm.weight".into(), ViewSpec::whole())],
        "output.weight" => vec![("lm_head.weight".into(), ViewSpec::whole())],
        other => {
            if let Some(rest) = other.strip_prefix("blk.") {
                if let Some((layer, suffix)) = rest.split_once('.') {
                    if layer.chars().all(|c| c.is_ascii_digit()) && !layer.is_empty() {
                        let hf_suffix = match suffix {
                            "attn_norm.weight" => Some(("input_layernorm.weight", false)),
                            "ffn_norm.weight" => Some(("post_attention_layernorm.weight", false)),
                            "attn_q.weight" => Some(("self_attn.q_proj.weight", false)),
                            "attn_k.weight" => Some(("self_attn.k_proj.weight", false)),
                            "attn_v.weight" => Some(("self_attn.v_proj.weight", false)),
                            "attn_output.weight" => Some(("self_attn.o_proj.weight", false)),
                            "attn_q_norm.weight" => Some(("self_attn.q_norm.weight", true)),
                            "attn_k_norm.weight" => Some(("self_attn.k_norm.weight", true)),
                            "ffn_gate.weight" => Some(("mlp.gate_proj.weight", false)),
                            "ffn_up.weight" => Some(("mlp.up_proj.weight", false)),
                            "ffn_down.weight" => Some(("mlp.down_proj.weight", false)),
                            _ => None,
                        };
                        if let Some((sfx, as_f32)) = hf_suffix {
                            let spec = if as_f32 {
                                ViewSpec::whole().f32()
                            } else {
                                ViewSpec::whole()
                            };
                            return Ok(vec![(format!("model.layers.{layer}.{sfx}"), spec)]);
                        }
                    }
                }
            }
            Vec::new()
        }
    };
    Ok(mapped)
}

/// Opens `model` as a GGUF `qwen3` / `qwen3vl` file and returns a lazy [`SafetensorsStore`]
/// mapped under HuggingFace `model.*` tensor names.
pub fn open_store(model: &Path, verbose: bool) -> Result<SafetensorsStore, String> {
    let main = Arc::new(Gguf::open(model).map_err(|e| format!("open GGUF: {e}"))?);
    if !is_family(&main) {
        return Err(format!(
            "{}: GGUF architecture '{}' is not qwen3/qwen3vl",
            model.display(),
            main.arch()
        ));
    }
    let mut store = SafetensorsStore::empty();
    let done = register(&mut store, &main, map_tensor).map_err(|e| e.to_string())?;
    if verbose {
        eprintln!(
            "[gaudium] gguf/qwen3: {} checkpoint tensors from {} ({} skipped)",
            done.names.len(),
            main.source.display(),
            done.skipped.len()
        );
    }
    Ok(store)
}

/// Decodes `output_norm.weight` from a GGUF file directly into host `f32` without BF16 rounding.
pub fn read_output_norm_f32(model: &Path) -> Result<Vec<f32>, String> {
    let g = Arc::new(Gguf::open(model).map_err(|e| format!("open GGUF: {e}"))?);
    let t = g
        .tensor("output_norm.weight")
        .ok_or_else(|| format!("{}: missing GGUF tensor 'output_norm.weight'", model.display()))?;
    let view = GgufView::new(Arc::clone(&g), t, ViewSpec::whole().f32())
        .map_err(|e| format!("decode output_norm.weight: {e}"))?;
    let rows = view.shape().first().copied().unwrap_or(1);
    let mut out = vec![0f32; t.n_elems as usize];
    view.try_f32(0, rows, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_spec::{ModelFamily, ModelSpec, PoolingType};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        push_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(buf, val);
    }

    fn kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        push_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
        push_str(buf, key);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn kv_bool(buf: &mut Vec<u8>, key: &str, val: bool) {
        push_str(buf, key);
        buf.extend_from_slice(&7u32.to_le_bytes());
        buf.push(u8::from(val));
    }

    fn kv_str_arr(buf: &mut Vec<u8>, key: &str, vals: &[&str]) {
        push_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for s in vals {
            push_str(buf, s);
        }
    }

    fn kv_i32_arr(buf: &mut Vec<u8>, key: &str, vals: &[i32]) {
        push_str(buf, key);
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&(vals.len() as u64).to_le_bytes());
        for v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }

    fn write_test_qwen3vl_embed_gguf() -> std::path::PathBuf {
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&4u64.to_le_bytes()); // n_tensors
        hdr.extend_from_slice(&14u64.to_le_bytes()); // n_kv

        kv_str(&mut hdr, "general.architecture", "qwen3vl");
        kv_str_arr(&mut hdr, "general.tags", &["transformers", "multimodal embedding"]);
        kv_u32(&mut hdr, "qwen3vl.block_count", 1);
        kv_u32(&mut hdr, "qwen3vl.context_length", 32768);
        kv_u32(&mut hdr, "qwen3vl.embedding_length", 512);
        kv_u32(&mut hdr, "qwen3vl.feed_forward_length", 1024);
        kv_u32(&mut hdr, "qwen3vl.attention.head_count", 4);
        kv_u32(&mut hdr, "qwen3vl.attention.head_count_kv", 2);
        kv_u32(&mut hdr, "qwen3vl.attention.key_length", 128);
        kv_i32_arr(&mut hdr, "qwen3vl.rope.dimension_sections", &[24, 20, 20, 0]);
        kv_f32(&mut hdr, "qwen3vl.rope.freq_base", 5_000_000.0);
        kv_f32(&mut hdr, "qwen3vl.attention.layer_norm_rms_epsilon", 1e-6);
        kv_bool(&mut hdr, "tokenizer.ggml.add_eos_token", true);
        kv_u32(&mut hdr, "tokenizer.ggml.eos_token_id", 2);

        // 4 tensors (F32/BF16): token_embd [512, 4], output_norm [512], blk.0.attn_norm [512], blk.0.ffn_norm [512]
        let mut off = 0u64;
        // GGUF tensor info helper
        let mut add_info = |name: &str, dims: &[u64], ggml_ty: u32, nbytes: u64| {
            push_str(&mut hdr, name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&ggml_ty.to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
            off += nbytes.div_ceil(32) * 32;
        };
        add_info("token_embd.weight", &[512, 4], 30, 512 * 4 * 2); // BF16=30
        add_info("output_norm.weight", &[512], 0, 512 * 4); // F32=0
        add_info("blk.0.attn_norm.weight", &[512], 0, 512 * 4);
        add_info("blk.0.ffn_norm.weight", &[512], 0, 512 * 4);

        while hdr.len() % 32 != 0 {
            hdr.push(0);
        }
        let data0 = hdr.len();
        hdr.resize(data0 + off as usize, 0);
        // Set first two elements of output_norm.weight (at aligned block 1) to 2.5 and 7.25
        let norm_off = data0 + (512 * 4 * 2usize).div_ceil(32) * 32;
        hdr[norm_off..norm_off + 4].copy_from_slice(&2.5f32.to_le_bytes());
        hdr[norm_off + 4..norm_off + 8].copy_from_slice(&7.25f32.to_le_bytes());

        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("gaudium_q3vl_emb_{nanos}.gguf"));
        std::fs::write(&path, &hdr).unwrap();
        path
    }

    #[test]
    fn parses_qwen3vl_embedding_gguf_config_and_tensors() {
        let p = write_test_qwen3vl_embed_gguf();
        let g = Gguf::open(&p).unwrap();
        assert!(is_family(&g));
        assert!(is_embedding_gguf(&g));
        assert_eq!(pooling_type(&g), "last");

        let json = config_json(&g).unwrap();
        let spec = ModelSpec::from_config_json(&json).unwrap();
        assert_eq!(spec.family, ModelFamily::Qwen3);
        assert!(spec.is_embedding);
        assert_eq!(spec.pooling, PoolingType::Last);
        assert_eq!(spec.text_prefix, "model.");
        assert_eq!((spec.hidden, spec.n_layers, spec.vocab), (512, 1, 4));
        assert_eq!((spec.n_heads, spec.n_kv_heads, spec.head_dim, spec.rotary_dim), (4, 2, 128, 128));
        assert!((spec.rope_theta - 5_000_000.0).abs() < 1.0);
        assert!(!spec.tie_word_embeddings);

        let store = open_store(&p, false).unwrap();
        assert!(store.find("model.embed_tokens.weight").is_some());
        assert_eq!(store.get("model.norm.weight").unwrap().dtype, "BF16");
        assert!(store.find("model.layers.0.input_layernorm.weight").is_some());
        assert!(store.find("model.layers.0.post_attention_layernorm.weight").is_some());

        let norm_f32 = read_output_norm_f32(&p).unwrap();
        assert_eq!(norm_f32.len(), 512);
        assert_eq!(norm_f32[0], 2.5);
        assert_eq!(norm_f32[1], 7.25);

        let _ = std::fs::remove_file(&p);
    }
}

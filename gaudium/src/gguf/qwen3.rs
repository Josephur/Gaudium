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

/// Whether a `qwen3` / `qwen3vl` GGUF declares unambiguous embedding metadata rather than
/// being a causal LM. A tied head (`output.weight` absent) plus `add_eos_token=true` is NOT
/// sufficient (#1212): require explicit `pooling_type`, or an absent `output.weight` paired with
/// an explicit embedding tag or embedding model name.
// TODO(rusty-bends-overhaul): a tied-head causal Qwen3 GGUF without pooling metadata or explicit
// embedding tags/name is never classified as an embedding checkpoint.
pub fn is_embedding_gguf(g: &Gguf) -> bool {
    if !is_family(g) {
        return false;
    }
    if let Some(p) = g.arch_kv("pooling_type").and_then(|v| v.as_u64()) {
        return (1..=4).contains(&p);
    }
    if g.tensor("output.weight").is_some() {
        return false;
    }
    if let Some(tags) = g.kv("general.tags").and_then(|v| v.as_array()) {
        if tags
            .strings()
            .flatten()
            .any(|s| s.to_ascii_lowercase().contains("embedding"))
        {
            return true;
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
    false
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
    open_store_from(main, verbose)
}

/// Maps an already-opened GGUF `qwen3` / `qwen3vl` handle into a lazy [`SafetensorsStore`].
pub fn open_store_from(main: Arc<Gguf>, verbose: bool) -> Result<SafetensorsStore, String> {
    if !is_family(&main) {
        return Err(format!(
            "{}: GGUF architecture '{}' is not qwen3/qwen3vl",
            main.source.display(),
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

/// Validates that `g` holds every required dense Qwen3 / Qwen3-VL tensor for `spec`, with
/// exact GGUF dimensions and a supported host decoder, before any card is acquired.
// TODO(rusty-bends-overhaul): every required tensor of a dense Qwen3 GGUF exists with exact
// geometry and a decodable ggml type before opening a card.
pub fn validate_tensors(g: &Gguf, spec: &crate::model_spec::ModelSpec) -> Result<(), String> {
    let check = |name: &str, expected: &[u64]| -> Result<(), String> {
        let t = g
            .tensor(name)
            .ok_or_else(|| format!("{}: missing required GGUF tensor '{name}'", g.source.display()))?;
        if !t.ty.info().decodable {
            return Err(format!(
                "{}: GGUF tensor '{name}' has unsupported type {} (no host decoder)",
                g.source.display(),
                t.ty.name()
            ));
        }
        if t.dims != expected {
            return Err(format!(
                "{}: GGUF tensor '{name}' has dims {:?}, expected {:?}",
                g.source.display(),
                t.dims,
                expected
            ));
        }
        Ok(())
    };
    let h = spec.hidden;
    let q = spec.n_heads.saturating_mul(spec.head_dim);
    let kv = spec.n_kv_heads.saturating_mul(spec.head_dim);
    let inter = spec.intermediate;
    check("token_embd.weight", &[h, spec.vocab])?;
    check("output_norm.weight", &[h])?;
    if !spec.is_embedding && !spec.tie_word_embeddings {
        check("output.weight", &[h, spec.vocab])?;
    }
    for l in 0..spec.n_layers {
        check(&format!("blk.{l}.attn_norm.weight"), &[h])?;
        check(&format!("blk.{l}.ffn_norm.weight"), &[h])?;
        check(&format!("blk.{l}.attn_q.weight"), &[h, q])?;
        check(&format!("blk.{l}.attn_k.weight"), &[h, kv])?;
        check(&format!("blk.{l}.attn_v.weight"), &[h, kv])?;
        check(&format!("blk.{l}.attn_output.weight"), &[q, h])?;
        check(&format!("blk.{l}.attn_q_norm.weight"), &[spec.head_dim])?;
        check(&format!("blk.{l}.attn_k_norm.weight"), &[spec.head_dim])?;
        check(&format!("blk.{l}.ffn_gate.weight"), &[h, inter])?;
        check(&format!("blk.{l}.ffn_up.weight"), &[h, inter])?;
        check(&format!("blk.{l}.ffn_down.weight"), &[inter, h])?;
    }
    Ok(())
}

/// Validates that a mapped Qwen3 [`SafetensorsStore`] holds every required tensor with exact
/// row-major shapes for `spec` (used in `Checkpoints::open` ahead of card acquisition).
// TODO(rusty-bends-overhaul): no mapped GGUF weight store reaches weight upload with a missing
// or mismatched tensor shape.
pub fn validate_store(store: &SafetensorsStore, spec: &crate::model_spec::ModelSpec) -> Result<(), String> {
    let pfx = &spec.text_prefix;
    let check = |suffix: &str, expected: &[u64]| -> Result<(), String> {
        let name = format!("{pfx}{suffix}");
        let t = store
            .get(&name)
            .map_err(|_| format!("missing required GGUF-mapped tensor '{name}'"))?;
        if t.shape != expected {
            return Err(format!(
                "GGUF-mapped tensor '{name}' has shape {:?}, expected {:?}",
                t.shape, expected
            ));
        }
        Ok(())
    };
    let h = spec.hidden;
    let q = spec.n_heads.saturating_mul(spec.head_dim);
    let kv = spec.n_kv_heads.saturating_mul(spec.head_dim);
    let inter = spec.intermediate;
    check("embed_tokens.weight", &[spec.vocab, h])?;
    check("norm.weight", &[h])?;
    for l in 0..spec.n_layers {
        let lp = format!("layers.{l}.");
        check(&format!("{lp}input_layernorm.weight"), &[h])?;
        check(&format!("{lp}post_attention_layernorm.weight"), &[h])?;
        check(&format!("{lp}self_attn.q_proj.weight"), &[q, h])?;
        check(&format!("{lp}self_attn.k_proj.weight"), &[kv, h])?;
        check(&format!("{lp}self_attn.v_proj.weight"), &[kv, h])?;
        check(&format!("{lp}self_attn.o_proj.weight"), &[h, q])?;
        check(&format!("{lp}self_attn.q_norm.weight"), &[spec.head_dim])?;
        check(&format!("{lp}self_attn.k_norm.weight"), &[spec.head_dim])?;
        check(&format!("{lp}mlp.gate_proj.weight"), &[inter, h])?;
        check(&format!("{lp}mlp.up_proj.weight"), &[inter, h])?;
        check(&format!("{lp}mlp.down_proj.weight"), &[h, inter])?;
    }
    Ok(())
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
pub(crate) mod fixture {
    use std::fs::File;
    use std::io::Write;
    use std::path::Path;

    use crate::gguf::GgmlType;

    pub(crate) struct Qwen3GgufOpts<'a> {
        pub arch: &'a str,
        pub is_embedding: bool,
        pub tied_head: bool,
        pub pooling_type: Option<u32>,
        pub add_eos: Option<bool>,
        pub bf16_weights: bool,
        pub n_layers: u32,
        pub hidden: u64,
        pub inter: u64,
        pub vocab: u64,
        pub n_heads: u32,
        pub n_kv_heads: u32,
        pub head_dim: u32,
        pub ctx: u32,
        pub omit_tensor: Option<&'a str>,
        pub bad_shape: Option<(&'a str, Vec<u64>)>,
        pub bad_type: Option<(&'a str, u32)>,
        pub sparse: bool,
    }

    impl<'a> Qwen3GgufOpts<'a> {
        pub(crate) fn compact_embed() -> Self {
            Self {
                arch: "qwen3vl",
                is_embedding: true,
                tied_head: false,
                pooling_type: None,
                add_eos: None,
                bf16_weights: false,
                n_layers: 1,
                hidden: 256,
                inter: 256,
                vocab: 512,
                n_heads: 2,
                n_kv_heads: 1,
                head_dim: 128,
                ctx: 32_768,
                omit_tensor: None,
                bad_shape: None,
                bad_type: None,
                sparse: false,
            }
        }

        pub(crate) fn full_8b_embed() -> Self {
            Self {
                arch: "qwen3vl",
                is_embedding: true,
                tied_head: false,
                pooling_type: None,
                add_eos: None,
                bf16_weights: false,
                n_layers: 36,
                hidden: 4096,
                inter: 12288,
                vocab: 151_936,
                n_heads: 32,
                n_kv_heads: 8,
                head_dim: 128,
                ctx: 262_144,
                omit_tensor: None,
                bad_shape: None,
                bad_type: None,
                sparse: true,
            }
        }
    }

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

    fn kv_str_arr(buf: &mut Vec<u8>, key: &str, vals: &[String]) {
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

    fn tensor_nbytes(dims: &[u64], ggml_ty: u32) -> u64 {
        let info = GgmlType::from_id(ggml_ty)
            .unwrap_or_else(|| panic!("unknown ggml type {ggml_ty}"))
            .info();
        let elems: u64 = dims.iter().product();
        assert_eq!(elems % info.block_weights, 0, "dims {dims:?} not multiple of block {}", info.block_weights);
        (elems / info.block_weights) * info.block_bytes
    }

    /// Writes a synthetic Q8_0 + F32 Qwen3 / Qwen3-VL GGUF file (real data or sparse) at `path`.
    pub(crate) fn write_gguf(path: &Path, opts: &Qwen3GgufOpts<'_>) {
        let arch = opts.arch;
        let q = u64::from(opts.n_heads) * u64::from(opts.head_dim);
        let kv = u64::from(opts.n_kv_heads) * u64::from(opts.head_dim);
        let mat_ty: u32 = if opts.bf16_weights { 30 } else { 8 };

        let mut specs: Vec<(String, Vec<u64>, u32)> = vec![
            ("token_embd.weight".into(), vec![opts.hidden, opts.vocab], mat_ty),
            ("output_norm.weight".into(), vec![opts.hidden], 0),
        ];
        if !opts.is_embedding && !opts.tied_head {
            specs.push(("output.weight".into(), vec![opts.hidden, opts.vocab], mat_ty));
        }
        for l in 0..opts.n_layers {
            specs.extend([
                (format!("blk.{l}.attn_norm.weight"), vec![opts.hidden], 0),
                (format!("blk.{l}.ffn_norm.weight"), vec![opts.hidden], 0),
                (format!("blk.{l}.attn_q.weight"), vec![opts.hidden, q], mat_ty),
                (format!("blk.{l}.attn_k.weight"), vec![opts.hidden, kv], mat_ty),
                (format!("blk.{l}.attn_v.weight"), vec![opts.hidden, kv], mat_ty),
                (format!("blk.{l}.attn_output.weight"), vec![q, opts.hidden], mat_ty),
                (format!("blk.{l}.attn_q_norm.weight"), vec![u64::from(opts.head_dim)], 0),
                (format!("blk.{l}.attn_k_norm.weight"), vec![u64::from(opts.head_dim)], 0),
                (format!("blk.{l}.ffn_gate.weight"), vec![opts.hidden, opts.inter], mat_ty),
                (format!("blk.{l}.ffn_up.weight"), vec![opts.hidden, opts.inter], mat_ty),
                (format!("blk.{l}.ffn_down.weight"), vec![opts.inter, opts.hidden], mat_ty),
            ]);
        }
        if let Some(omit) = opts.omit_tensor {
            specs.retain(|(name, _, _)| name != omit);
        }
        for (name, dims, ty) in &mut specs {
            if let Some((target, bad)) = &opts.bad_shape {
                if name == target {
                    *dims = bad.clone();
                }
            }
            if let Some((target, bad_ty)) = opts.bad_type {
                if name == target {
                    *ty = bad_ty;
                }
            }
        }

        // Valid GPT2/Qwen2 byte-level tokenizer KVs so `ModelText::tokenizer()` works directly from GGUF.
        assert!(opts.vocab >= 257, "byte-level GPT-2 vocab needs at least 257 tokens");
        let (mut tokens, mut token_types) =
            crate::tokenizer::gguf::test_gguf::tiny_vocab(&[], &["<|endoftext|>"]);
        let eos_id = (tokens.len() - 1) as u32;
        tokens.reserve((opts.vocab as usize).saturating_sub(tokens.len()));
        token_types.reserve((opts.vocab as usize).saturating_sub(token_types.len()));
        for k in tokens.len()..opts.vocab as usize {
            tokens.push(format!("t{k}"));
            token_types.push(1);
        }

        let mut kv_buf = Vec::new();
        let mut n_kv = 0u64;
        kv_str(&mut kv_buf, "general.architecture", arch);
        n_kv += 1;
        kv_str(
            &mut kv_buf,
            "general.name",
            if opts.is_embedding { "Qwen3 VL Embedding 8B" } else { "Qwen3 8B" },
        );
        n_kv += 1;
        if opts.is_embedding {
            kv_str_arr(
                &mut kv_buf,
                "general.tags",
                &["transformers".into(), "multimodal embedding".into()],
            );
            n_kv += 1;
        }
        if let Some(pt) = opts.pooling_type {
            kv_u32(&mut kv_buf, &format!("{arch}.pooling_type"), pt);
            n_kv += 1;
        }
        kv_u32(&mut kv_buf, "general.file_type", if opts.bf16_weights { 32 } else { 7 });
        n_kv += 1;
        kv_u32(&mut kv_buf, &format!("{arch}.block_count"), opts.n_layers);
        n_kv += 1;
        kv_u32(&mut kv_buf, &format!("{arch}.context_length"), opts.ctx);
        n_kv += 1;
        kv_u32(&mut kv_buf, &format!("{arch}.embedding_length"), opts.hidden as u32);
        n_kv += 1;
        kv_u32(&mut kv_buf, &format!("{arch}.feed_forward_length"), opts.inter as u32);
        n_kv += 1;
        kv_u32(&mut kv_buf, &format!("{arch}.attention.head_count"), opts.n_heads);
        n_kv += 1;
        kv_u32(&mut kv_buf, &format!("{arch}.attention.head_count_kv"), opts.n_kv_heads);
        n_kv += 1;
        kv_u32(&mut kv_buf, &format!("{arch}.attention.key_length"), opts.head_dim);
        n_kv += 1;
        if opts.head_dim == 128 {
            kv_i32_arr(&mut kv_buf, &format!("{arch}.rope.dimension_sections"), &[24, 20, 20, 0]);
        } else {
            kv_u32(&mut kv_buf, &format!("{arch}.rope.dimension_count"), opts.head_dim);
        }
        n_kv += 1;
        kv_f32(&mut kv_buf, &format!("{arch}.rope.freq_base"), 5_000_000.0);
        n_kv += 1;
        kv_f32(&mut kv_buf, &format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
        n_kv += 1;
        kv_str(&mut kv_buf, "tokenizer.ggml.model", "gpt2");
        n_kv += 1;
        kv_str(&mut kv_buf, "tokenizer.ggml.pre", "qwen2");
        n_kv += 1;
        kv_str_arr(&mut kv_buf, "tokenizer.ggml.tokens", &tokens);
        n_kv += 1;
        kv_i32_arr(&mut kv_buf, "tokenizer.ggml.token_type", &token_types);
        n_kv += 1;
        kv_str_arr(&mut kv_buf, "tokenizer.ggml.merges", &[]);
        n_kv += 1;
        kv_bool(&mut kv_buf, "tokenizer.ggml.add_eos_token", opts.add_eos.unwrap_or(opts.is_embedding));
        n_kv += 1;
        kv_u32(&mut kv_buf, "tokenizer.ggml.eos_token_id", eos_id);
        n_kv += 1;

        let mut hdr = Vec::with_capacity(kv_buf.len() + 65_536);
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&(specs.len() as u64).to_le_bytes());
        hdr.extend_from_slice(&n_kv.to_le_bytes());
        hdr.extend_from_slice(&kv_buf);

        let mut off = 0u64;
        let mut placements: Vec<(u64, u64, u32)> = Vec::with_capacity(specs.len());
        for (name, dims, ty) in &specs {
            let nbytes = tensor_nbytes(dims, *ty);
            push_str(&mut hdr, name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&ty.to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
            placements.push((off, nbytes, *ty));
            off += nbytes.div_ceil(32) * 32;
        }
        while hdr.len() % 32 != 0 {
            hdr.push(0);
        }
        let data0 = hdr.len() as u64;
        let total_len = data0 + off;

        let mut f = File::create(path).unwrap();
        f.write_all(&hdr).unwrap();
        if opts.sparse {
            f.set_len(total_len).unwrap();
        } else {
            let mut body = vec![0u8; off as usize];
            // Fill F32 norms with 1.0 and Q8_0 blocks with f16 scale = 0.25 (0x3400) and quant = 2 (val = 0.5).
            for (t_off, nbytes, ty) in placements {
                let slice = &mut body[t_off as usize..(t_off + nbytes) as usize];
                if ty == 0 {
                    for chunk in slice.chunks_exact_mut(4) {
                        chunk.copy_from_slice(&1.0f32.to_le_bytes());
                    }
                } else if ty == 8 {
                    for blk in slice.chunks_exact_mut(34) {
                        blk[0..2].copy_from_slice(&0x3400u16.to_le_bytes());
                        for b in &mut blk[2..] {
                            *b = 2u8;
                        }
                    }
                } else if ty == 30 {
                    // BF16 0.5 = 0x3f00
                    for chunk in slice.chunks_exact_mut(2) {
                        chunk.copy_from_slice(&0x3f00u16.to_le_bytes());
                    }
                }
            }
            f.write_all(&body).unwrap();
        }
    }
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

    #[test]
    fn q8_0_embed_gguf_validates_maps_packs_and_rejects_corrupt_or_wrong_tensors() {
        use crate::engine::direct_target::DirectTarget;
        use crate::engine::fp8_pack::ExtPacker;
        use crate::engine::packer::WeightPacker;
        use crate::fp8::ActScale;
        use crate::model_text::ModelText;
        use std::collections::BTreeMap;

        let dir = std::env::temp_dir().join(format!(
            "gaudium-q3-gguf-unit-{}",
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Complete Q8_0 + F32 embedding GGUF: mapping, disk format, BF16 and FP8 packing, checkpoint_id.
        let good = dir.join("good.gguf");
        fixture::write_gguf(&good, &fixture::Qwen3GgufOpts::compact_embed());
        let text = ModelText::open(&good).unwrap();
        let g = text.gguf().unwrap();
        assert_eq!(crate::gguf::inspect::disk_weight_format(g), "GGUF Q8_0");
        let spec = text.spec().unwrap();
        assert_eq!(spec.disk_format.as_deref(), Some("GGUF Q8_0"));
        assert!(spec.is_embedding);
        assert!(DirectTarget::from_spec(&text, &spec).is_ok());

        let store = open_store(&good, false).unwrap();
        validate_store(&store, &spec).unwrap();
        assert_eq!(store.names().len(), 13);

        // BF16 packing decodes Q8_0 weights (0.25 * 2 = 0.5) and F32 norms (1.0).
        let packer = WeightPacker::new(&store, &spec);
        let emb = packer.pack_weight("embed_table").unwrap();
        assert_eq!(emb.len() as u64, spec.vocab * spec.hidden * 2);
        let first_bf16 = crate::fp8::bf16_to_f32(u16::from_le_bytes([emb[0], emb[1]]));
        assert!((first_bf16 - 0.5).abs() < 1e-3, "got {first_bf16}");
        for w in ["w_final", "L0_w_in", "L0_w_post", "L0_W_qg", "L0_W_k", "L0_W_v", "L0_W_o", "L0_qn_w", "L0_kn_w", "L0_W_gate", "L0_W_up", "L0_W_down"] {
            assert!(!packer.pack_weight(w).unwrap().is_empty(), "{w}");
        }

        // FP8 packing requantises Q8_0 directly from f32 without error.
        let mut fp8_spec = spec.clone();
        fp8_spec.fp8_weights = true;
        let mut act = BTreeMap::new();
        for site in ["L0_h", "L0_core", "L0_h2", "L0_m"] {
            act.insert(site.into(), ActScale { k: 1, amax: 10.0, rms: 1.0 });
        }
        let ext = ExtPacker::new(&store, &fp8_spec, act, None);
        let mut fp8_packer = WeightPacker::new(&store, &fp8_spec);
        fp8_packer.ext = Some(&ext);
        for w in ["L0_W_qg", "L0_W_k", "L0_W_v", "L0_W_o", "L0_W_gate", "L0_W_up", "L0_W_down"] {
            assert!(!fp8_packer.pack_weight(w).unwrap().is_empty(), "fp8 {w}");
        }

        // checkpoint_id works on GGUF files and changes when modified.
        let hash_of = |p: &Path| {
            let mut h = crate::synapse::recipe_cache::Sha256::new();
            crate::checkpoint_id::hash_checkpoint(&mut h, p).unwrap();
            h.finalize_hex()
        };
        let h1 = hash_of(&good);
        assert!(crate::checkpoint_id::describe(&good).unwrap().contains("good.gguf"));
        let copy = dir.join("copy.gguf");
        std::fs::copy(&good, &copy).unwrap();
        assert_ne!(h1, hash_of(&copy));

        // 2. Missing required tensor fails pre-card validation naming the tensor.
        let missing = dir.join("missing.gguf");
        fixture::write_gguf(
            &missing,
            &fixture::Qwen3GgufOpts {
                omit_tensor: Some("blk.0.attn_q.weight"),
                ..fixture::Qwen3GgufOpts::compact_embed()
            },
        );
        let mt = ModelText::open(&missing).unwrap();
        let err = DirectTarget::checkpoint(&mt).unwrap_err();
        assert!(err.contains("blk.0.attn_q.weight"), "{err}");
        let st = open_store(&missing, false).unwrap();
        assert!(validate_store(&st, &mt.spec().unwrap()).unwrap_err().contains("q_proj.weight"));

        // 3. Wrong tensor shape fails pre-card validation naming the tensor and dims.
        let wrong_shape = dir.join("wrong_shape.gguf");
        fixture::write_gguf(
            &wrong_shape,
            &fixture::Qwen3GgufOpts {
                bad_shape: Some(("blk.0.ffn_down.weight", vec![128, 256])),
                ..fixture::Qwen3GgufOpts::compact_embed()
            },
        );
        let mt = ModelText::open(&wrong_shape).unwrap();
        let err = DirectTarget::checkpoint(&mt).unwrap_err();
        assert!(err.contains("blk.0.ffn_down.weight") && err.contains("[128, 256]"), "{err}");

        // 4. Undecodable ggml type (IQ1_M = 29, block=256) fails pre-card validation naming type.
        let bad_ty = dir.join("bad_ty.gguf");
        fixture::write_gguf(
            &bad_ty,
            &fixture::Qwen3GgufOpts {
                bad_type: Some(("blk.0.attn_q.weight", 29)),
                ..fixture::Qwen3GgufOpts::compact_embed()
            },
        );
        let mt = ModelText::open(&bad_ty).unwrap();
        let err = DirectTarget::checkpoint(&mt).unwrap_err();
        assert!(err.contains("blk.0.attn_q.weight") && err.contains("IQ1_M"), "{err}");

        // 5. Truncated files fail cleanly on open without panicking.
        let raw = std::fs::read(&good).unwrap();
        for (tag, cut) in [("header", 12usize), ("tensor_info", 200), ("payload", raw.len() - 1)] {
            let trunc = dir.join(format!("trunc_{tag}.gguf"));
            std::fs::write(&trunc, &raw[..cut]).unwrap();
            assert!(ModelText::open(&trunc).is_err(), "{tag} truncation must fail");
        }

        // 6. Non-embedding causal Qwen3 GGUF stays refused with #783.
        let causal = dir.join("causal.gguf");
        fixture::write_gguf(
            &causal,
            &fixture::Qwen3GgufOpts {
                arch: "qwen3",
                is_embedding: false,
                ..fixture::Qwen3GgufOpts::compact_embed()
            },
        );
        let mt = ModelText::open(&causal).unwrap();
        let err = DirectTarget::checkpoint(&mt).unwrap_err();
        assert!(err.contains("#783"), "causal Qwen3 GGUF must stay refused: {err}");

        // 7. Tied-head causal Qwen3 GGUF with add_eos_token=true is NOT misclassified as
        // embeddings (#1212); it stays refused unless the user explicitly asks for embeddings.
        let tied_causal = dir.join("tied_causal.gguf");
        fixture::write_gguf(
            &tied_causal,
            &fixture::Qwen3GgufOpts {
                arch: "qwen3",
                is_embedding: false,
                tied_head: true,
                add_eos: Some(true),
                ..fixture::Qwen3GgufOpts::compact_embed()
            },
        );
        let mt_tied = ModelText::open(&tied_causal).unwrap();
        let g_tied = mt_tied.gguf().unwrap();
        assert!(!is_embedding_gguf(g_tied), "tied causal + add_eos must not classify as embedding");
        let spec_tied = mt_tied.spec().unwrap();
        assert!(!spec_tied.is_embedding && spec_tied.tie_word_embeddings);
        let err = DirectTarget::checkpoint(&mt_tied).unwrap_err();
        assert!(err.contains("#783"), "tied causal Qwen3 GGUF must stay refused: {err}");
        assert!(DirectTarget::checkpoint_for(&mt_tied, true).is_ok());

        // 8. Explicit pooling_type=3 classifies as embedding even without embedding tags/name,
        // while explicit pooling_type=0 (none) refuses even with embedding tags/name.
        let pooled = dir.join("pooled.gguf");
        fixture::write_gguf(
            &pooled,
            &fixture::Qwen3GgufOpts {
                arch: "qwen3",
                is_embedding: false,
                tied_head: true,
                pooling_type: Some(3),
                ..fixture::Qwen3GgufOpts::compact_embed()
            },
        );
        let mt_pooled = ModelText::open(&pooled).unwrap();
        assert!(is_embedding_gguf(mt_pooled.gguf().unwrap()));
        assert!(mt_pooled.spec().unwrap().is_embedding);
        assert!(DirectTarget::checkpoint(&mt_pooled).is_ok());

        let no_pool = dir.join("no_pool.gguf");
        fixture::write_gguf(
            &no_pool,
            &fixture::Qwen3GgufOpts {
                pooling_type: Some(0),
                ..fixture::Qwen3GgufOpts::compact_embed()
            },
        );
        let mt_no_pool = ModelText::open(&no_pool).unwrap();
        assert!(!is_embedding_gguf(mt_no_pool.gguf().unwrap()));
        assert!(DirectTarget::checkpoint(&mt_no_pool).unwrap_err().contains("#783"));

        // 9. Chunked `SafetensorsStore::tensor_data` matches element values across all rows.
        let td = store.tensor_data("model.embed_tokens.weight").unwrap();
        assert_eq!(td.len() as u64, spec.vocab * spec.hidden * 2);
        for pair in td.chunks_exact(2) {
            let v = crate::fp8::bf16_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
            assert!((v - 0.5).abs() < 1e-3, "got {v}");
        }
        let norm_bytes = store.tensor_data("model.norm.weight").unwrap();
        assert_eq!(norm_bytes.len() as u64, spec.hidden * 2);
        for pair in norm_bytes.chunks_exact(2) {
            let v = crate::fp8::bf16_to_f32(u16::from_le_bytes([pair[0], pair[1]]));
            assert!((v - 1.0).abs() < 1e-3, "got {v}");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}

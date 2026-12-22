//! A DFlash2 drafter given as a GGUF file (`general.architecture` `dflash`), presented as its
//! safetensors checkpoint: the drafter's `config.json` from the file's metadata, and every
//! tensor under the checkpoint's name, shape and element order. The drafter code then packs it
//! unchanged.
//!
//! How the file relates to the checkpoint (read from both files of one drafter):
//! - names: `blk.<l>.{attn_norm, ffn_norm, attn_{q,k,v,output}, attn_{q,k}_norm, ffn_{gate,up,down},
//!   attn_conv_proj, attn_conv_base, ffn_conv_proj, ffn_conv_base}` are layer `l`'s
//!   `input_layernorm`, `post_attention_layernorm`, `self_attn.{q,k,v,o}_proj`,
//!   `self_attn.{q,k}_norm`, `mlp.{gate,up,down}_proj`, `attention_conv.kernel_projection`,
//!   `attention_conv.base_kernel`, `mlp_conv.kernel_projection`, `mlp_conv.base_kernel`;
//!   `fc`, `enc.output_norm`, `output_norm` are `fc`, `hidden_norm`, `norm`;
//!   `selector_{hidden, predecessor, successor}` are the candidate selector's hidden projection
//!   and its two codebooks;
//! - shapes are the GGUF dims reversed, with no permutation and no norm offset;
//! - the norms and base kernels are F32 in the file, holding BF16 values exactly: they are
//!   registered as BF16 (rounded to nearest even, which keeps them);
//! - `dflash.target_layers` counts the target's layer outputs from 1: the checkpoint's
//!   `target_layer_ids` are those minus one;
//! - the mask token is `tokenizer.ggml.mask_token_id`, the vocabulary size the token count.
//!
//! A quantised file is decoded to BF16 when the drafter packs it.

use std::path::Path;
use std::sync::Arc;

use super::adapter::{ViewSpec, register};
use super::{Gguf, GgufError, err};
use crate::safetensors::SafetensorsStore;

/// `general.architecture` of a DFlash2 drafter file.
pub const ARCH: &str = "dflash";

/// The drafter file `path` names: `path` itself, or the one `.gguf` file of a directory
/// (without a `config.json`). `None` when there is no single such file. A model's directory
/// sets a drafter file aside as a companion, so a directory is resolved to its file here
/// rather than opened as a model.
fn drafter_file(path: &Path) -> Option<std::path::PathBuf> {
    if !super::looks_like_gguf(path) {
        return None;
    }
    if path.is_dir() {
        match super::list_gguf(path).ok()?.as_slice() {
            [one] => Some(one.clone()),
            _ => None,
        }
    } else {
        Some(path.to_path_buf())
    }
}

/// Whether `path` is a GGUF file (or a directory of one) of a DFlash2 drafter.
pub fn is_dflash_gguf(path: &Path) -> bool {
    drafter_file(path).is_some_and(|f| Gguf::open(&f).is_ok_and(|g| g.arch() == ARCH))
}

/// The checkpoint name of a drafter file tensor (`None`: not part of the drafter).
pub fn checkpoint_name(n: &str) -> Option<String> {
    let top = match n {
        "fc.weight" => Some("fc.weight"),
        "enc.output_norm.weight" => Some("hidden_norm.weight"),
        "output_norm.weight" => Some("norm.weight"),
        "selector_hidden.weight" => Some("candidate_selector.hidden_projection.weight"),
        "selector_predecessor.weight" => Some("candidate_selector.predecessor_codebook"),
        "selector_successor.weight" => Some("candidate_selector.successor_codebook"),
        _ => None,
    };
    if let Some(t) = top {
        return Some(t.to_string());
    }
    let (l, role) = n.strip_prefix("blk.")?.split_once('.')?;
    l.parse::<u64>().ok()?;
    let r = match role {
        "attn_norm.weight" => "input_layernorm.weight",
        "ffn_norm.weight" => "post_attention_layernorm.weight",
        "attn_q.weight" => "self_attn.q_proj.weight",
        "attn_k.weight" => "self_attn.k_proj.weight",
        "attn_v.weight" => "self_attn.v_proj.weight",
        "attn_output.weight" => "self_attn.o_proj.weight",
        "attn_q_norm.weight" => "self_attn.q_norm.weight",
        "attn_k_norm.weight" => "self_attn.k_norm.weight",
        "ffn_gate.weight" => "mlp.gate_proj.weight",
        "ffn_up.weight" => "mlp.up_proj.weight",
        "ffn_down.weight" => "mlp.down_proj.weight",
        "attn_conv_proj.weight" => "attention_conv.kernel_projection.weight",
        "attn_conv_base" => "attention_conv.base_kernel",
        "ffn_conv_proj.weight" => "mlp_conv.kernel_projection.weight",
        "ffn_conv_base" => "mlp_conv.base_kernel",
        _ => return None,
    };
    Some(format!("layers.{l}.{r}"))
}

/// The drafter's `config.json` text from the file's metadata (the fields the drafter reads).
pub fn config_json(g: &Gguf) -> Result<String, String> {
    let src = g.source.display().to_string();
    if g.arch() != ARCH {
        return Err(format!(
            "{src}: architecture '{}' is not '{ARCH}'",
            g.arch()
        ));
    }
    let u = |k: &str| -> Result<u64, String> {
        g.arch_kv(k)
            .and_then(|v| v.as_u64())
            .ok_or_else(|| format!("{src}: {ARCH}.{k} is missing or not an integer"))
    };
    let f = |k: &str| -> Result<f64, String> {
        g.arch_kv(k)
            .and_then(|v| v.as_f64())
            .ok_or_else(|| format!("{src}: {ARCH}.{k} is missing or not a number"))
    };
    let nl = u("block_count")?;
    // the layer count comes from the file: bound it by the tensors the file holds (every
    // layer has some) before anything is sized by it
    if nl == 0 || nl > g.tensor_count() as u64 {
        return Err(format!(
            "{src}: {ARCH}.block_count {nl} does not fit the file's {} tensors",
            g.tensor_count()
        ));
    }
    // layer outputs counted from 1 -> zero-based layer ids
    let taps = g
        .arch_kv("target_layers")
        .and_then(|v| v.as_array())
        .and_then(|a| a.to_i64())
        .ok_or_else(|| format!("{src}: {ARCH}.target_layers is missing"))?;
    let ids = taps
        .iter()
        .map(|&t| {
            u64::try_from(t)
                .ok()
                .and_then(|t| t.checked_sub(1))
                .ok_or_else(|| format!("{src}: target layer {t} (counted from 1)"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    // every layer attends in a window when the pattern says so (absent: every layer)
    let pattern: Vec<bool> = match g
        .arch_kv("attention.sliding_window_pattern")
        .and_then(|v| v.as_array())
    {
        Some(a) => (0..a.len())
            .map(|k| a.get(k).and_then(|b| b.as_bool()).unwrap_or(false))
            .collect(),
        None => vec![true; nl as usize],
    };
    let layer_types = pattern
        .iter()
        .map(|&s| {
            if s {
                "\"sliding_attention\""
            } else {
                "\"full_attention\""
            }
        })
        .collect::<Vec<_>>()
        .join(",");
    let causal = g
        .arch_kv("attention.causal")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let window = match g
        .arch_kv("attention.sliding_window")
        .and_then(|v| v.as_u64())
    {
        Some(w) => format!(r#""use_sliding_window":true,"sliding_window":{w}"#),
        None => r#""use_sliding_window":false"#.to_string(),
    };
    let mask = g
        .get_u64("tokenizer.ggml.mask_token_id")
        .ok_or_else(|| format!("{src}: tokenizer.ggml.mask_token_id is missing"))?;
    let vocab = g
        .kv("tokenizer.ggml.tokens")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .ok_or_else(|| format!("{src}: tokenizer.ggml.tokens is missing"))?;
    Ok(format!(
        r#"{{"dflash_config":{{"block_size":{block},"conv_group_size":{cg},"conv_kernel_size":{ck},"mask_token_id":{mask},
"selector_rank":{rank},"selector_top_k":{topk},"target_layer_ids":[{ids}]}},
"is_causal":{causal},"num_hidden_layers":{nl},"layer_types":[{layer_types}],"num_attention_heads":{nh},
"num_key_value_heads":{nkv},"head_dim":{dh},"rms_norm_eps":{eps:e},{window},"rope_parameters":{{"rope_theta":{theta:?}}},
"hidden_size":{hid},"intermediate_size":{ff},"vocab_size":{vocab}}}"#,
        block = u("block_size")?,
        cg = u("conv_group_size")?,
        ck = u("conv_kernel_size")?,
        rank = u("selector_rank")?,
        topk = u("selector_top_k")?,
        ids = ids
            .iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(","),
        nh = u("attention.head_count")?,
        nkv = u("attention.head_count_kv")?,
        dh = u("attention.key_length")?,
        eps = f("attention.layer_norm_rms_epsilon")?,
        theta = f("rope.freq_base")?,
        hid = u("embedding_length")?,
        ff = u("feed_forward_length")?,
    ))
}

/// The `config.json` text of the drafter at `path` (a GGUF file, or a directory of one), read
/// from its metadata without registering its tensors.
pub fn config_text(path: &Path) -> Result<String, String> {
    let file = drafter_file(path)
        .ok_or_else(|| format!("{}: not a drafter GGUF file or a directory of one", path.display()))?;
    config_json(&Gguf::open(&file).map_err(|e| e.to_string())?)
}

/// The drafter at `path` (a GGUF file, or a directory of one): its `config.json` text and its
/// tensors under the checkpoint names (decoded when read). A tensor the map does not know is
/// refused, so a file of another layout is never half-read.
pub fn open(path: &Path) -> Result<(String, SafetensorsStore), String> {
    let file = drafter_file(path)
        .ok_or_else(|| format!("{}: not a drafter GGUF file or a directory of one", path.display()))?;
    let g = Arc::new(Gguf::open(&file).map_err(|e| e.to_string())?);
    let cfg = config_json(&g)?;
    let mut store = SafetensorsStore::empty();
    register(&mut store, &g, |g, t| match checkpoint_name(&t.name) {
        Some(n) => Ok(vec![(n, ViewSpec::whole())]),
        None => Err::<Vec<_>, GgufError>(err(
            &g.source.display().to_string(),
            format!("tensor {} is not part of a DFlash2 drafter", t.name),
        )),
    })
    .map_err(|e| e.to_string())?;
    Ok((cfg, store))
}

//! A GGUF of the Qwen3.5 / 3.8 family (`general.architecture` `qwen35` or `qwen35moe`) under
//! the checkpoint names the Qwen packers read (`model.language_model.layers.<l>....`,
//! `lm_head.weight`, `mtp.*`).
//!
//! What the GGUF converter does to the checkpoint tensors (read from the converter for facts),
//! and what the views here undo:
//! - names: `token_embd` / `output` / `output_norm` / `blk.<l>.<role>`; the MTP block is
//!   appended as `blk.<n_layers>` with `nextn.*` for the MTP fusion and its norms;
//! - RMSNorm weights are stored as `1 + w` (every norm but the gated DeltaNet norm): the view
//!   subtracts 1 in `f32` (exact whenever `|w| >= 2^-16`);
//! - `A_log` is stored as `-exp(A_log)`: the view takes `ln(-x)` in `f64`;
//! - the conv1d `[C, 1, K]` is stored squeezed (`{K, C}`);
//! - with more value heads than key heads, the value heads are stored tiled `(r, k)` instead of
//!   grouped `(k, r)` in the V rows of `in_proj_qkv`, the rows of `in_proj_z` / `in_proj_a` /
//!   `in_proj_b`, the V channels of conv1d, `A_log`, `dt_bias` and the columns of `out_proj`
//!   (index map: [`crate::decisions::gg_vhead_src`]);
//! - routed experts are stacked (`{H, F, E}`): one view per expert selects its rows.
//!
//!
//! What else a GGUF model of this family needs, and where it is:
//! - the model description: [`config_json`] builds the `config.json` text `ModelSpec` reads from
//!   the `qwen35.*` keys (the tokenizer, chat template and sampling defaults come from the
//!   file's own metadata through `model_text`);
//! - the MTP head: the file's own `nextn` block, or a file of MTP blocks only beside the model
//!   (`mtp*.gguf`), found by the verified rule of `gaudium/decisions/src/qwen35_gguf.rs` ([`find_head`]);
//! - the weight store the Qwen packers read ([`open_store`]): every tensor a lazy view, BF16
//!   tensors without a transform read in place, the others decoded on read.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::adapter::{register, Registered, ViewSpec};
use super::{err, GgmlType, Gguf, GgufError, TensorInfo};
use crate::model_spec::checked_layers;
use crate::safetensors::SafetensorsStore;
use crate::decisions as v;
use crate::decisions::{MmpPick, QgHead};

const P: &str = "model.language_model.";

/// Dimensions the map needs from the metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen35Dims {
    /// Trunk layers (block_count minus the MTP blocks).
    pub n_layers: u64,
    pub mtp_layers: u64,
    pub hidden: u64,
    pub k_heads: u64,
    pub v_heads: u64,
    pub k_dim: u64,
    pub v_dim: u64,
    /// Leading q and k entries of the fused qkv projection (2 x key heads x key dim).
    pub qk: u64,
}

pub fn is_family(g: &Gguf) -> bool {
    matches!(g.arch(), "qwen35" | "qwen35moe")
}

/// Reads and checks the dimensions.
pub fn dims(g: &Gguf) -> Result<Qwen35Dims, GgufError> {
    let src = g.source.display().to_string();
    if !is_family(g) {
        return Err(err(
            &src,
            format!("architecture {:?} is not qwen35 / qwen35moe", g.arch()),
        ));
    }
    let u = |k: &str| g.arch_kv(k).and_then(|x| x.as_u64()).unwrap_or(0);
    let blocks = checked_layers("block_count", u("block_count")).map_err(|e| err(&src, e))?;
    let mtp = u("nextn_predict_layers");
    let (hk, hv, dk, inner) = (
        u("ssm.group_count"),
        u("ssm.time_step_rank"),
        u("ssm.state_size"),
        u("ssm.inner_size"),
    );
    let hidden = u("embedding_length");
    // at least one trunk layer; value heads a whole multiple of key heads; inner = value heads x value
    // dim, a value dim of at least 1 (an inner size of 0, or none, would leave the value heads empty)
    if !v::gg_span_ok(mtp, 1, blocks)
        || hidden == 0
        || dk == 0
        || inner == 0
        || !v::gg_blocks_ok(hv, hk)
        || !v::gg_blocks_ok(inner, hv)
    {
        return Err(err(
            &src,
            format!("block_count {blocks} / nextn_predict_layers {mtp} / embedding_length {hidden} / ssm.* ({hk}, {hv}, {dk}, {inner}) missing or inconsistent"),
        ));
    }
    let qk = hk
        .checked_mul(dk)
        .and_then(|x| x.checked_mul(2))
        .ok_or_else(|| {
            err(
                &src,
                format!("ssm.group_count {hk} x ssm.state_size {dk} overflows"),
            )
        })?;
    Ok(Qwen35Dims {
        n_layers: blocks - mtp,
        mtp_layers: mtp,
        hidden,
        k_heads: hk,
        v_heads: hv,
        k_dim: dk,
        v_dim: inner / hv,
        qk,
    })
}

/// Checkpoint index -> stored index over `n` entries: `base` leading entries in place, then the
/// value heads (`d` values each) from tiled to grouped order. Refused unless `n` is exactly the
/// leading entries and the value heads (`gg_vhead_fits`, `gg_vhead_fits_only_len`): over those
/// entries the map stays in `0..n` (`gg_vhead_src_in_range`) and sends no two to one place
/// (`gg_vhead_src_one_to_one`), so it permutes them.
fn vhead_map(n: u64, base: u64, d: &Qwen35Dims, head: u64, name: &str) -> Result<Vec<u64>, String> {
    let r = d.v_heads / d.k_heads;
    let refused = || format!("{name}: ssm.* metadata does not match its {n} entries");
    // `None`: `base + k_heads * r * head` overflows, so no tensor has that many entries.
    if v::gg_vhead_fits(n, base, d.k_heads, r, head) != Some(true) {
        return Err(refused());
    }
    // Every product and sum in the stored index is at most `n`, so `None` is not reached.
    (0..n)
        .map(|i| v::gg_vhead_src(i, base, d.k_heads, r, head).ok_or_else(refused))
        .collect()
}

fn minus_one() -> super::adapter::ValueFn {
    Arc::new(|r: &mut [f32]| r.iter_mut().for_each(|x| *x -= 1.0))
}

fn neg_log() -> super::adapter::ValueFn {
    Arc::new(|r: &mut [f32]| r.iter_mut().for_each(|x| *x = (-(*x as f64)).ln() as f32))
}

/// The checkpoint tensors one GGUF tensor becomes (empty: not part of this family's checkpoint).
pub fn map_tensor(
    g: &Gguf,
    d: &Qwen35Dims,
    t: &TensorInfo,
) -> Result<Vec<(String, ViewSpec)>, GgufError> {
    let src = g.files[t.shard].path.display().to_string();
    let bad = |m: String| err(&src, format!("tensor {} {:?}: {m}", t.name, t.dims));
    let n = t.name.as_str();
    let mat = |name: String| -> Result<Vec<(String, ViewSpec)>, GgufError> {
        if t.dims.len() != 2 {
            return Err(bad("expected a matrix".into()));
        }
        Ok(vec![(name, ViewSpec::whole())])
    };
    let vec1 = |name: String, spec: ViewSpec| -> Result<Vec<(String, ViewSpec)>, GgufError> {
        if t.dims.len() != 1 {
            return Err(bad("expected a vector".into()));
        }
        Ok(vec![(name, spec)])
    };
    match n {
        "token_embd.weight" => return mat(format!("{P}embed_tokens.weight")),
        "output.weight" => return mat("lm_head.weight".into()),
        "output_norm.weight" => {
            return vec1(
                format!("{P}norm.weight"),
                ViewSpec::whole().map_values(minus_one()),
            )
        }
        _ => {}
    }
    let Some(rest) = n.strip_prefix("blk.") else {
        return Ok(Vec::new());
    };
    let Some((b, role)) = rest.split_once('.') else {
        return Ok(Vec::new());
    };
    let Ok(b) = b.parse::<u64>() else {
        return Ok(Vec::new());
    };
    let blocks = d.n_layers + d.mtp_layers;
    if b >= blocks {
        return Ok(Vec::new());
    }
    let l = if b < d.n_layers {
        format!("{P}layers.{b}.")
    } else {
        format!("mtp.layers.{}.", b - d.n_layers)
    };
    let tiled = d.v_heads > d.k_heads;
    let qk = d.qk;
    let rows = t.rows();
    let rmap = |base: u64, head: u64| -> Result<Option<Arc<[u64]>>, GgufError> {
        if !tiled {
            return Ok(None);
        }
        Ok(Some(
            vhead_map(rows, base, d, head, n).map_err(bad)?.into(),
        ))
    };
    let cmap = |base: u64, head: u64| -> Result<Option<Arc<[u32]>>, GgufError> {
        if !tiled {
            return Ok(None);
        }
        let m = vhead_map(t.row_len(), base, d, head, n).map_err(bad)?;
        Ok(Some(
            m.into_iter().map(|x| x as u32).collect::<Vec<_>>().into(),
        ))
    };
    let norm = |name: String| vec1(name, ViewSpec::whole().map_values(minus_one()));
    let plain = |name: &str| mat(format!("{l}{name}"));
    let with_rows =
        |name: &str, m: Option<Arc<[u64]>>| -> Result<Vec<(String, ViewSpec)>, GgufError> {
            if t.dims.len() != 2 {
                return Err(bad("expected a matrix".into()));
            }
            Ok(vec![(
                format!("{l}{name}"),
                ViewSpec {
                    row_map: m,
                    ..ViewSpec::whole()
                },
            )])
        };
    Ok(match role {
        "attn_norm.weight" => norm(format!("{l}input_layernorm.weight"))?,
        "post_attention_norm.weight" => norm(format!("{l}post_attention_layernorm.weight"))?,
        "attn_q_norm.weight" => norm(format!("{l}self_attn.q_norm.weight"))?,
        "attn_k_norm.weight" => norm(format!("{l}self_attn.k_norm.weight"))?,
        "ffn_gate.weight" => plain("mlp.gate_proj.weight")?,
        "ffn_up.weight" => plain("mlp.up_proj.weight")?,
        "ffn_down.weight" => plain("mlp.down_proj.weight")?,
        "attn_q.weight" => plain("self_attn.q_proj.weight")?,
        "attn_k.weight" => plain("self_attn.k_proj.weight")?,
        "attn_v.weight" => plain("self_attn.v_proj.weight")?,
        "attn_output.weight" => plain("self_attn.o_proj.weight")?,
        "attn_qkv.weight" => with_rows("linear_attn.in_proj_qkv.weight", rmap(qk, d.v_dim)?)?,
        "attn_gate.weight" => with_rows("linear_attn.in_proj_z.weight", rmap(0, d.v_dim)?)?,
        "ssm_beta.weight" => with_rows("linear_attn.in_proj_b.weight", rmap(0, 1)?)?,
        "ssm_alpha.weight" => with_rows("linear_attn.in_proj_a.weight", rmap(0, 1)?)?,
        "ssm_out.weight" => {
            if t.dims.len() != 2 {
                return Err(bad("expected a matrix".into()));
            }
            vec![(
                format!("{l}linear_attn.out_proj.weight"),
                ViewSpec {
                    col_map: cmap(0, d.v_dim)?,
                    ..ViewSpec::whole()
                },
            )]
        }
        "ssm_a" => vec1(
            format!("{l}linear_attn.A_log"),
            ViewSpec {
                col_map: cmap(0, 1)?,
                ..ViewSpec::whole().map_values(neg_log())
            },
        )?,
        "ssm_dt.bias" => vec1(
            format!("{l}linear_attn.dt_bias"),
            ViewSpec {
                col_map: cmap(0, 1)?,
                ..ViewSpec::whole()
            },
        )?,
        "ssm_norm.weight" => vec1(format!("{l}linear_attn.norm.weight"), ViewSpec::whole())?,
        "ssm_conv1d.weight" => {
            if t.dims.len() != 2 {
                return Err(bad("expected {kernel, channels}".into()));
            }
            let spec = ViewSpec {
                row_map: rmap(qk, d.v_dim)?,
                ..ViewSpec::whole().with_shape(vec![t.dims[1], 1, t.dims[0]])
            };
            vec![(format!("{l}linear_attn.conv1d.weight"), spec)]
        }
        "ffn_gate_inp.weight" => plain("mlp.gate.weight")?,
        "ffn_gate_inp_shexp.weight" => {
            // {H} or {H, 1}: both occur
            if !(t.dims.len() == 1 || (t.dims.len() == 2 && t.dims[1] == 1)) {
                return Err(bad("expected a vector".into()));
            }
            vec![(
                format!("{l}mlp.shared_expert_gate.weight"),
                ViewSpec::whole().with_shape(vec![1, t.dims[0]]),
            )]
        }
        "ffn_gate_shexp.weight" => plain("mlp.shared_expert.gate_proj.weight")?,
        "ffn_up_shexp.weight" => plain("mlp.shared_expert.up_proj.weight")?,
        "ffn_down_shexp.weight" => plain("mlp.shared_expert.down_proj.weight")?,
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight" => {
            if t.dims.len() != 3 {
                return Err(bad("expected {in, out, experts}".into()));
            }
            let pj = match role {
                "ffn_gate_exps.weight" => "gate_proj",
                "ffn_up_exps.weight" => "up_proj",
                _ => "down_proj",
            };
            (0..t.dims[2])
                .map(|e| {
                    (
                        format!("{l}mlp.experts.{e}.{pj}.weight"),
                        ViewSpec::expert(e, t.dims[1]),
                    )
                })
                .collect()
        }
        "nextn.eh_proj.weight" => mat("mtp.fc.weight".into())?,
        "nextn.enorm.weight" => norm("mtp.pre_fc_norm_embedding.weight".into())?,
        "nextn.hnorm.weight" => norm("mtp.pre_fc_norm_hidden.weight".into())?,
        "nextn.shared_head_norm.weight" => norm("mtp.norm.weight".into())?,
        _ => Vec::new(),
    })
}

/// Registers every tensor of a Qwen3.5-family GGUF under its checkpoint name.
pub fn register_qwen35(
    store: &mut SafetensorsStore,
    g: &Arc<Gguf>,
) -> Result<Registered, GgufError> {
    let d = dims(g)?;
    register(store, g, |g, t| map_tensor(g, &d, t))
}

/// Registers the MTP head of `head_file` (a file of the family that carries the MTP block:
/// a file of MTP blocks only, or a whole model) under the checkpoint's `mtp.*` names; its other
/// tensors (trunk blocks, copies of the embedding table, final norm and output) are skipped.
pub fn register_qwen35_head(
    store: &mut SafetensorsStore,
    head_file: &Arc<Gguf>,
) -> Result<Registered, GgufError> {
    let d = dims(head_file)?;
    register(store, head_file, |g, t| {
        Ok(map_tensor(g, &d, t)?
            .into_iter()
            .filter(|(name, _)| name.starts_with("mtp."))
            .collect())
    })
}

/// The `config.json` text equivalent to a GGUF file's metadata (the fields `ModelSpec` reads),
/// for the dense form of the family (`qwen35`) and the mixture-of-experts form (`qwen35moe`).
pub fn config_json(g: &Gguf) -> Result<String, String> {
    config_json_with(g, "")
}

/// [`config_json`] of the model at `model`, with the `vision_config` of the projector file
/// beside it when one matches it (`qwen35_vision::find_projector`); text only otherwise.
pub fn model_config_json(model: &Path, g: &Gguf) -> Result<String, String> {
    let d = dims(g).map_err(|e| e.to_string())?;
    let vision = match super::qwen35_vision::find_projector(model, d.hidden).0 {
        Some((_, proj)) => super::qwen35_vision::vision_fields(g, &proj).unwrap_or_default(),
        None => String::new(),
    };
    config_json_with(g, &vision)
}

/// [`config_json`] with `extra` (top-level fields starting with a comma) appended.
fn config_json_with(g: &Gguf, extra: &str) -> Result<String, String> {
    let d = dims(g).map_err(|e| e.to_string())?;
    let arch = g.arch().to_string();
    let key = |k: &str| format!("GGUF metadata key {arch}.{k}");
    let u = |k: &str| -> Result<u64, String> {
        g.arch_kv(k)
            .and_then(|x| x.as_u64())
            .ok_or_else(|| format!("{} is missing or not a number", key(k)))
    };
    let f = |k: &str| -> Result<f64, String> {
        g.arch_kv(k)
            .and_then(|x| x.as_f64())
            .ok_or_else(|| format!("{} is missing or not a number", key(k)))
    };
    // a value stored as an f32 key, written as its shortest decimal (1e-6, not
    // 9.999999974752427e-7): the graphs take it as f32, so the two read the same
    let f32_text = |x: f64| format!("{}", x as f32);
    let head_dim = u("attention.key_length")?;
    if u("attention.value_length").unwrap_or(head_dim) != head_dim {
        return Err(format!(
            "{} differs from its key length {head_dim}",
            key("attention.value_length")
        ));
    }
    let rot = u("rope.dimension_count")?;
    if rot == 0 || rot > head_dim {
        return Err(format!(
            "{} = {rot} for a head dimension of {head_dim}",
            key("rope.dimension_count")
        ));
    }
    // per-layer kinds: `attention.recurrent_layers` (one flag per block), else every
    // `full_attention_interval`-th layer is full attention
    let layer_types: Vec<&str> = match g
        .arch_kv("attention.recurrent_layers")
        .and_then(|x| x.as_array())
    {
        Some(a) => (0..d.n_layers)
            .map(|l| {
                a.get(l)
                    .and_then(|x| x.as_bool())
                    .map(|rec| if rec { "linear_attention" } else { "full_attention" })
                    .ok_or_else(|| format!("{} has no flag for layer {l}", key("attention.recurrent_layers")))
            })
            .collect::<Result<_, _>>()?,
        None => {
            let every = u("full_attention_interval")?;
            if every == 0 {
                return Err(format!("{} is 0", key("full_attention_interval")));
            }
            (0..d.n_layers)
                .map(|l| {
                    if (l + 1) % every == 0 {
                        "full_attention"
                    } else {
                        "linear_attention"
                    }
                })
                .collect()
        }
    };
    let embd = g
        .tensor("token_embd.weight")
        .ok_or("the GGUF file has no token_embd.weight")?;
    if embd.dims.len() != 2 || embd.dims[0] != d.hidden {
        return Err(format!(
            "token_embd.weight {:?} is not {{{}, vocab}}",
            embd.dims, d.hidden
        ));
    }
    let vocab = embd.dims[1];
    let tie = g.tensor("output.weight").is_none();
    // stop tokens: the end-of-sequence token, the end-of-turn / end-of-message tokens when the
    // file names them, and the padding token (never a meaningful output; this family's
    // checkpoint lists it among its end tokens)
    let mut eos: Vec<u64> = Vec::new();
    for k in [
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id",
        "tokenizer.ggml.eom_token_id",
        "tokenizer.ggml.padding_token_id",
    ] {
        if let Some(id) = g.get_u64(k) {
            if id < vocab && !eos.contains(&id) {
                eos.push(id);
            }
        }
    }
    let sections = g
        .arch_kv("rope.dimension_sections")
        .and_then(|x| x.as_array())
        .and_then(|a| a.to_i64())
        .unwrap_or_default();
    let sections: Vec<String> = {
        let mut s: Vec<i64> = sections;
        while s.last() == Some(&0) {
            s.pop();
        }
        s.iter().map(|x| x.to_string()).collect()
    };
    let moe = if arch == "qwen35moe" {
        format!(
            r#","num_experts":{},"num_experts_per_tok":{},"moe_intermediate_size":{},"shared_expert_intermediate_size":{}"#,
            u("expert_count")?,
            u("expert_used_count")?,
            u("expert_feed_forward_length")?,
            u("expert_shared_feed_forward_length")?
        )
    } else {
        format!(r#","intermediate_size":{}"#, u("feed_forward_length")?)
    };
    let (architecture, model_type) = if arch == "qwen35moe" {
        ("Qwen3_5MoeForConditionalGeneration", "qwen3_5_moe")
    } else {
        ("Qwen3_5ForConditionalGeneration", "qwen3_5")
    };
    let list = |v: &[String]| v.join(",");
    Ok(format!(
        r#"{{"architectures":["{architecture}"],"model_type":"{model_type}","tie_word_embeddings":{tie},
"text_config":{{"model_type":"{model_type}_text","hidden_size":{hid},"vocab_size":{vocab},"num_hidden_layers":{n_layers},
"num_attention_heads":{nh},"num_key_value_heads":{nkv},"head_dim":{head_dim},"rms_norm_eps":{eps},
"rope_parameters":{{"rope_theta":{theta},"partial_rotary_factor":{prf},"mrope_section":[{sections}]{scaling}}},
"layer_types":[{layers}],"linear_num_key_heads":{hk},"linear_num_value_heads":{hv},"linear_key_head_dim":{dk},
"linear_value_head_dim":{dv},"linear_conv_kernel_dim":{conv},"max_position_embeddings":{ctx},
"mtp_num_hidden_layers":{mtp},"tie_word_embeddings":{tie},"eos_token_id":[{eos}]{moe}}}{extra}}}"#,
        hid = d.hidden,
        n_layers = d.n_layers,
        nh = u("attention.head_count")?,
        nkv = u("attention.head_count_kv")?,
        eps = f32_text(f("attention.layer_norm_rms_epsilon")?),
        theta = f32_text(f("rope.freq_base")?),
        prf = rot as f64 / head_dim as f64,
        sections = list(&sections),
        scaling = match g.rope_scaling_fields() {
            s if s.is_empty() => s,
            s => format!(",{s}"),
        },
        layers = layer_types
            .iter()
            .map(|t| format!("\"{t}\""))
            .collect::<Vec<_>>()
            .join(","),
        hk = d.k_heads,
        hv = d.v_heads,
        dk = d.k_dim,
        dv = d.v_dim,
        conv = u("ssm.conv_kernel")?,
        ctx = u("context_length")?,
        mtp = d.mtp_layers,
        eos = eos.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","),
    ))
}

/// Whether `g` carries an MTP block of its own: `nextn_predict_layers` > 0 and the first MTP
/// block's fusion matrix is in the file.
pub fn carries_head(g: &Gguf) -> bool {
    dims(g).is_ok_and(|d| {
        d.mtp_layers > 0
            && g.tensor(&format!("blk.{}.nextn.eh_proj.weight", d.n_layers))
                .is_some()
    })
}

/// The `mtp*.gguf` files beside the model at `model` (a GGUF file, or a directory of one), in
/// name order.
pub fn head_candidates(model: &Path) -> Vec<PathBuf> {
    let dir = if model.is_dir() {
        model.to_path_buf()
    } else {
        match model.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        }
    };
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.as_path() != model
                && p.is_file()
                && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| {
                    let n = n.to_ascii_lowercase();
                    n.starts_with("mtp") && n.ends_with(".gguf")
                })
        })
        .collect();
    out.sort();
    out
}

/// Preference rank of an MTP file by the type of its fusion matrix (`mmp_rank`: BF16, F32, F16,
/// then the others).
fn head_rank(g: &Gguf, n_layers: u64) -> u64 {
    use crate::decisions::MmpPrecision as P;
    let p = match g
        .tensor(&format!("blk.{n_layers}.nextn.eh_proj.weight"))
        .map(|t| t.ty)
    {
        Some(GgmlType::BF16) => P::MmpBf16,
        Some(GgmlType::F32) => P::MmpF32,
        Some(GgmlType::F16) => P::MmpF16,
        _ => P::MmpOther,
    };
    v::mmp_rank(p)
}

/// The MTP head of the GGUF model `main` opened from `model`: its own block, else the best
/// `mtp*.gguf` file beside it that matches it (the verified rule `qgm_step` / `qgm_head`).
/// Returns the decision and the chosen file; `reasons` lists why each candidate was passed over.
pub fn find_head(
    model: &Path,
    main: &Gguf,
) -> Result<(QgHead, Option<Arc<Gguf>>, Vec<String>), String> {
    let own = carries_head(main);
    let md = dims(main).map_err(|e| e.to_string())?;
    let mut pick = MmpPick::MmpNone;
    // the opened candidates, by fold index (`None`: it could not be opened)
    let mut opened: Vec<Option<Arc<Gguf>>> = Vec::new();
    let mut reasons = Vec::new();
    if !own {
        for (i, path) in head_candidates(model).into_iter().enumerate() {
            let g = match Gguf::open(&path) {
                Ok(g) => Arc::new(g),
                Err(e) => {
                    reasons.push(format!("{}: {e}", path.display()));
                    // keep the indices of the fold and of `opened` together
                    opened.push(None);
                    continue;
                }
            };
            let fd = dims(&g).ok();
            let head = carries_head(&g);
            let arch = g.arch() == main.arch();
            let (hid, layers) = fd.map_or((0, 0), |d| (d.hidden, d.n_layers));
            let rank = head_rank(&g, layers);
            if !v::qgm_matches(head, arch, hid, md.hidden, layers, md.n_layers) {
                reasons.push(format!(
                    "{}: {}",
                    path.display(),
                    if !head {
                        "carries no MTP block".to_string()
                    } else if !arch {
                        format!("architecture '{}', the model is '{}'", g.arch(), main.arch())
                    } else {
                        format!(
                            "hidden size {hid} / {layers} trunk layers, the model has {} / {}",
                            md.hidden, md.n_layers
                        )
                    }
                ));
            }
            pick = v::qgm_step(head, arch, hid, md.hidden, layers, md.n_layers, pick, i as u64, rank);
            opened.push(Some(g));
        }
    }
    let head = v::qgm_head(own, pick);
    // the file the head is read from (`qgm_file_or`): the default, one past the candidates,
    // names no file
    let none = opened.len() as u64;
    let file = usize::try_from(v::qgm_file_or(head.clone(), none))
        .ok()
        .and_then(|k| opened.get(k).cloned().flatten());
    Ok((head, file, reasons))
}

/// The weight store of the GGUF model at `model` for the Qwen packers: every tensor under its
/// checkpoint name, plus the MTP head of the chosen `mtp*.gguf` file when the model carries none.
/// Also returns the head decision.
pub fn open_store(model: &Path, verbose: bool) -> Result<(SafetensorsStore, QgHead), String> {
    let main = Arc::new(Gguf::open(model).map_err(|e| format!("open GGUF: {e}"))?);
    let mut store = SafetensorsStore::empty();
    let done = register_qwen35(&mut store, &main).map_err(|e| e.to_string())?;
    let (head, file, reasons) = find_head(model, &main)?;
    // the vision tower of the projector file beside it (lazy: read only when a tower is loaded)
    let md = dims(&main).map_err(|e| e.to_string())?;
    let (proj, why_not) = super::qwen35_vision::find_projector(model, md.hidden);
    if let Some((path, p)) = &proj {
        let n = super::qwen35_vision::register_tower(&mut store, p)?;
        if verbose {
            eprintln!("[gaudium] gguf: vision tower from {} ({n} tensors)", path.display());
        }
    } else if verbose {
        for r in &why_not {
            eprintln!("[gaudium] gguf: projector file passed over: {r}");
        }
    }
    if let Some(f) = &file {
        let n = register_qwen35_head(&mut store, f).map_err(|e| e.to_string())?;
        if verbose {
            eprintln!(
                "[gaudium] gguf: MTP head from {} ({} tensors)",
                f.source.display(),
                n.names.len()
            );
        }
    }
    if verbose {
        eprintln!(
            "[gaudium] gguf: {} checkpoint tensors from {} ({} skipped); MTP head: {}",
            done.names.len(),
            main.source.display(),
            done.skipped.len(),
            match &head {
                QgHead::QgOwn => "the file's own".to_string(),
                QgHead::QgFile(_) => "the file beside it".to_string(),
                QgHead::QgNone => "none".to_string(),
            }
        );
        for r in &reasons {
            eprintln!("[gaudium] gguf: MTP file passed over: {r}");
        }
    }
    Ok((store, head))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2 key heads, 4 value heads (r = 2) of value dim 1.
    fn two_by_two() -> Qwen35Dims {
        Qwen35Dims {
            n_layers: 1,
            mtp_layers: 0,
            hidden: 4,
            k_heads: 2,
            v_heads: 4,
            k_dim: 1,
            v_dim: 1,
            qk: 4,
        }
    }

    /// A tensor of exactly the leading entries and the value heads gets the grouped order back;
    /// one entry more or fewer is refused, even where the map would still permute the entries.
    #[test]
    fn the_value_head_map_takes_only_its_own_length() {
        let d = two_by_two();
        assert_eq!(vhead_map(4, 0, &d, 1, "dt").unwrap(), vec![0, 2, 1, 3]);
        assert_eq!(
            vhead_map(8, 4, &d, 1, "qkv").unwrap(),
            vec![0, 1, 2, 3, 4, 6, 5, 7]
        );
        // value dim 2: each head moves as a block of 2, in order inside it
        assert_eq!(
            vhead_map(8, 0, &d, 2, "z").unwrap(),
            vec![0, 1, 4, 5, 2, 3, 6, 7]
        );
        // 3 entries map to [0, 2, 1], a permutation, but a tensor of 3 value heads is not one
        // of 2 x 2
        for (n, base) in [(3, 0), (5, 0), (7, 4), (9, 4)] {
            let e = vhead_map(n, base, &d, 1, "t").unwrap_err();
            assert_eq!(e, format!("t: ssm.* metadata does not match its {n} entries"));
        }
        // a value dim of 0 fits only the leading entries
        assert_eq!(vhead_map(4, 4, &d, 0, "t").unwrap(), vec![0, 1, 2, 3]);
        assert!(vhead_map(5, 4, &d, 0, "t").is_err());
        // a length the u64 sum cannot reach
        assert!(vhead_map(4, u64::MAX, &d, 1, "t").is_err());
    }
}

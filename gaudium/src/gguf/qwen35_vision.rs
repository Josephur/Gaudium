//! The vision tower of a Qwen3.5 / 3.8 model given as a GGUF file: a projector file beside the
//! model (`mmproj*.gguf`, `clip.projector_type` `qwen3vl_merger`), presented as the checkpoint's
//! tower: its geometry as the `vision_config` of the model description, its tensors under the
//! checkpoint's `model.visual.*` names, shapes and element order. The engine's tower code is
//! then the checkpoint's, unchanged.
//!
//! How the projector file relates to the checkpoint's tower (read from the files themselves):
//! - names: `v.blk.<l>.{attn_qkv, attn_out, ffn_up, ffn_down, ln1, ln2}` are the blocks'
//!   `attn.qkv`, `attn.proj`, `mlp.linear_fc1`, `mlp.linear_fc2`, `norm1`, `norm2`; `mm.0` / `mm.2`
//!   the merger's two linears, `v.post_ln` the merger's norm, `v.position_embd` the position
//!   table, `v.patch_embd` the patch embedding;
//! - the patch embedding `[out, channel, 2, y, x]` (a 3-D convolution over two frames) is stored
//!   as two 2-D kernels `[out, channel, y, x]`, one per frame (`v.patch_embd.weight` and
//!   `v.patch_embd.weight.1`): [`PatchFrames`] puts them back together;
//! - matrices keep their bytes (BF16 or F32 or F16 by the file's precision), vectors are F32.
//! - The file does not carry the activation (this family's tower uses the tanh form of GELU),
//!   nor the image token ids: those come from the model's own vocabulary.
//!
//! Which file is used: the `mmproj*.gguf` files beside the model, in name order, folded through
//! the verified projector rule (`gaudium/decisions/src/inkling2_mmproj.rs`: `mmp_step`, `mmp_outcome`): a
//! file matches when its projector type is this family's and its projection width is the
//! model's hidden size; among matching files the best precision rank wins (BF16, F32, F16, the
//! others), the first in name order on a tie. No candidate, or none that matches: the model is
//! described without a tower (text only); a request for images then says why.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::adapter::{ViewSpec, register};
use super::dequant::rows_f32;
use super::{GgmlType, Gguf, TensorInfo};
use crate::fp8::f32_to_bf16_rne;
use crate::safetensors::{LazyRows, SafetensorsStore};
use crate::decisions::{self as v, MmpOutcome, MmpPick, MmpPrecision};

/// The projector type of this family's tower.
pub const PROJECTOR_TYPE: &str = "qwen3vl_merger";

const VP: &str = "model.visual.";

fn projector_type(g: &Gguf) -> &str {
    g.get_str("clip.projector_type")
        .or_else(|| g.get_str("clip.vision.projector_type"))
        .unwrap_or("")
}

/// The precision class of a projector file: the type that holds most of its values.
fn precision(g: &Gguf) -> MmpPrecision {
    let mut by_type: Vec<(GgmlType, u64)> = Vec::new();
    for t in g.tensors() {
        match by_type.iter_mut().find(|(ty, _)| *ty == t.ty) {
            Some((_, n)) => *n = n.saturating_add(t.n_elems),
            None => by_type.push((t.ty, t.n_elems)),
        }
    }
    match by_type.iter().max_by_key(|(_, n)| *n).map(|(ty, _)| *ty) {
        Some(GgmlType::BF16) => MmpPrecision::MmpBf16,
        Some(GgmlType::F32) => MmpPrecision::MmpF32,
        Some(GgmlType::F16) => MmpPrecision::MmpF16,
        _ => MmpPrecision::MmpOther,
    }
}

/// The projector file of the model at `model` with hidden size `hidden`: the chosen file, or
/// `None` (no candidate, or none that matches: the reasons are in the error string of the
/// second value).
pub fn find_projector(model: &Path, hidden: u64) -> (Option<(PathBuf, Arc<Gguf>)>, Vec<String>) {
    let cands = crate::engine::inkling2::vision::gguf_tower::candidates(model);
    let mut best = MmpPick::MmpNone;
    let mut opened: Vec<Option<Arc<Gguf>>> = Vec::new();
    let mut why = Vec::new();
    for (i, c) in cands.iter().enumerate() {
        let (ok, rank) = match Gguf::open(c) {
            Ok(g) => {
                let family = projector_type(&g) == PROJECTOR_TYPE;
                let proj = g.get_u64("clip.vision.projection_dim").unwrap_or(0);
                let ok = v::mmp_matches(family, proj, hidden);
                if !ok {
                    why.push(format!(
                        "{}: {}",
                        c.display(),
                        if family {
                            format!("projection width {proj}, the model's hidden size is {hidden}")
                        } else {
                            format!(
                                "projector type '{}', not '{PROJECTOR_TYPE}'",
                                projector_type(&g)
                            )
                        }
                    ));
                }
                let rank = v::mmp_rank(precision(&g));
                opened.push(Some(Arc::new(g)));
                (ok, rank)
            }
            Err(e) => {
                why.push(format!("{}: {e}", c.display()));
                opened.push(None);
                (false, 0)
            }
        };
        best = v::mmp_step(ok, best, i as u64, rank);
    }
    match v::mmp_outcome(cands.len() as u64, best) {
        MmpOutcome::MmpUse(i) => {
            let i = i as usize;
            match (cands.get(i), opened.get(i).cloned().flatten()) {
                (Some(p), Some(g)) => (Some((p.clone(), g)), why),
                _ => (None, why),
            }
        }
        MmpOutcome::MmpTextOnly | MmpOutcome::MmpNoMatch => (None, why),
    }
}

/// The `vision_config` and image token ids of the tower in projector file `proj` for the model
/// `main`, as `config.json` fields (a fragment that starts with a comma).
pub fn vision_fields(main: &Gguf, proj: &Gguf) -> Result<String, String> {
    let u = |k: &str| -> Result<u64, String> {
        proj.get_u64(k)
            .filter(|&x| x > 0)
            .ok_or_else(|| format!("projector file: {k} is missing or 0"))
    };
    let pos = proj
        .tensor("v.position_embd.weight")
        .ok_or("projector file: no v.position_embd.weight")?;
    if pos.dims.len() != 2 {
        return Err(format!(
            "projector file: v.position_embd.weight {:?} is not a matrix",
            pos.dims
        ));
    }
    // two frames per patch when the kernel of the second frame is there
    let temporal = if proj.tensor("v.patch_embd.weight.1").is_some() {
        2
    } else {
        1
    };
    let deepstack = proj
        .kv("clip.vision.is_deepstack_layers")
        .and_then(|x| x.as_array())
        .map_or(false, |a| {
            (0..a.len()).any(|k| a.get(k).and_then(|b| b.as_bool()) == Some(true))
        });
    if deepstack {
        return Err("projector file: DeepStack layers are not implemented".into());
    }
    let token = |text: &str| -> Result<u64, String> {
        token_id(main, text).ok_or_else(|| format!("the model's vocabulary has no {text}"))
    };
    Ok(format!(
        r#","image_token_id":{img},"video_token_id":{vid},"vision_start_token_id":{vs},"vision_end_token_id":{ve},
"vision_config":{{"depth":{depth},"hidden_size":{hid},"num_heads":{nh},"intermediate_size":{ff},"in_channels":3,
"patch_size":{patch},"temporal_patch_size":{temporal},"spatial_merge_size":{merge},"out_hidden_size":{out},
"num_position_embeddings":{npos},"hidden_act":"gelu_pytorch_tanh","deepstack_visual_indexes":[]}}"#,
        img = token("<|image_pad|>")?,
        vid = token("<|video_pad|>")?,
        vs = token("<|vision_start|>")?,
        ve = token("<|vision_end|>")?,
        depth = u("clip.vision.block_count")?,
        hid = u("clip.vision.embedding_length")?,
        nh = u("clip.vision.attention.head_count")?,
        ff = u("clip.vision.feed_forward_length")?,
        patch = u("clip.vision.patch_size")?,
        merge = u("clip.vision.spatial_merge_size")?,
        out = u("clip.vision.projection_dim")?,
        npos = pos.dims[1],
    ))
}

/// The `preprocessor_config.json` text of projector file `proj` (the pixel limits are the
/// family's processor defaults, which the file does not carry).
pub fn preprocessor_json(proj: &Gguf) -> Result<String, String> {
    let three = |k: &str| -> Result<String, String> {
        let a = proj
            .kv(k)
            .and_then(|x| x.as_array())
            .and_then(|a| a.to_f64())
            .filter(|a| a.len() == 3)
            .ok_or_else(|| format!("projector file: {k} is not three numbers"))?;
        Ok(a.iter()
            .map(|x| format!("{}", *x as f32))
            .collect::<Vec<_>>()
            .join(","))
    };
    Ok(format!(
        r#"{{"patch_size":{},"merge_size":{},"image_mean":[{}],"image_std":[{}]}}"#,
        proj.get_u64("clip.vision.patch_size").unwrap_or(0),
        proj.get_u64("clip.vision.spatial_merge_size").unwrap_or(0),
        three("clip.vision.image_mean")?,
        three("clip.vision.image_std")?,
    ))
}

/// The id of the token whose text is `text` in the model's vocabulary.
fn token_id(main: &Gguf, text: &str) -> Option<u64> {
    let toks = main.kv("tokenizer.ggml.tokens")?.as_array()?;
    // one pass over the vocabulary (`string_at` walks from the start: a search through it
    // would be quadratic in the vocabulary size)
    toks.byte_strings()
        .position(|t| t == text.as_bytes())
        .map(|k| k as u64)
}

/// The two per-frame kernels `[out, c, y, x]` of the patch embedding as the checkpoint's
/// `[out, c, frames, y, x]` (BF16, values rounded to nearest even from the decoded `f32`).
pub struct PatchFrames {
    g: Arc<Gguf>,
    frames: Vec<TensorInfo>,
    out: u64,
    channels: u64,
    area: u64,
}

impl PatchFrames {
    fn row(&self, o: u64, dst: &mut [f32]) -> Result<(), String> {
        let per = (self.channels * self.area) as usize;
        let nf = self.frames.len();
        let mut src = vec![0f32; per];
        for (t, f) in self.frames.iter().enumerate() {
            // GGUF rows of a [out, c, y, x] kernel are its x runs: rows [o * c * y, ...)
            let rows_per_out = f.rows() / self.out;
            let r0 = o * rows_per_out;
            rows_f32(&self.g, f, r0, r0 + rows_per_out, &mut src).map_err(|e| e.to_string())?;
            for c in 0..self.channels as usize {
                let a = self.area as usize;
                let to = (c * nf + t) * a;
                dst[to..to + a].copy_from_slice(&src[c * a..(c + 1) * a]);
            }
        }
        Ok(())
    }
    fn rest(&self) -> u64 {
        self.channels * self.frames.len() as u64 * self.area
    }
}

impl LazyRows for PatchFrames {
    fn rows_bf16(&self, r0: u64, r1: u64, out: &mut [u16]) {
        if let Err(e) = self.try_rows_bf16(r0, r1, out) {
            panic!("patch embedding: {e}");
        }
    }
    fn try_rows_bf16(&self, r0: u64, r1: u64, out: &mut [u16]) -> Result<(), String> {
        let mut f = vec![0f32; out.len()];
        self.try_rows_f32(r0, r1, &mut f)?;
        out.iter_mut()
            .zip(&f)
            .for_each(|(o, &x)| *o = f32_to_bf16_rne(x));
        Ok(())
    }
    fn try_rows_f32(&self, r0: u64, r1: u64, out: &mut [f32]) -> Result<(), String> {
        let rest = self.rest();
        if r0 > r1 || r1 > self.out || out.len() as u64 != (r1 - r0) * rest {
            return Err(format!(
                "patch embedding: rows [{r0}, {r1}) of {} into {} values",
                self.out,
                out.len()
            ));
        }
        for (k, o) in (r0..r1).enumerate() {
            self.row(o, &mut out[k * rest as usize..(k + 1) * rest as usize])?;
        }
        Ok(())
    }
}

/// The checkpoint name of a projector file tensor (`None`: not part of the tower).
fn tower_name(n: &str) -> Option<String> {
    Some(match n {
        "mm.0.weight" => format!("{VP}merger.linear_fc1.weight"),
        "mm.0.bias" => format!("{VP}merger.linear_fc1.bias"),
        "mm.2.weight" => format!("{VP}merger.linear_fc2.weight"),
        "mm.2.bias" => format!("{VP}merger.linear_fc2.bias"),
        "v.post_ln.weight" => format!("{VP}merger.norm.weight"),
        "v.post_ln.bias" => format!("{VP}merger.norm.bias"),
        "v.position_embd.weight" => format!("{VP}pos_embed.weight"),
        "v.patch_embd.bias" => format!("{VP}patch_embed.proj.bias"),
        _ => {
            let (l, role) = n.strip_prefix("v.blk.")?.split_once('.')?;
            l.parse::<u64>().ok()?;
            let r = match role {
                "attn_qkv.weight" => "attn.qkv.weight",
                "attn_qkv.bias" => "attn.qkv.bias",
                "attn_out.weight" => "attn.proj.weight",
                "attn_out.bias" => "attn.proj.bias",
                "ffn_up.weight" => "mlp.linear_fc1.weight",
                "ffn_up.bias" => "mlp.linear_fc1.bias",
                "ffn_down.weight" => "mlp.linear_fc2.weight",
                "ffn_down.bias" => "mlp.linear_fc2.bias",
                "ln1.weight" => "norm1.weight",
                "ln1.bias" => "norm1.bias",
                "ln2.weight" => "norm2.weight",
                "ln2.bias" => "norm2.bias",
                _ => return None,
            };
            format!("{VP}blocks.{l}.{r}")
        }
    })
}

/// Registers the tower of projector file `proj` under the checkpoint's `model.visual.*` names.
pub fn register_tower(store: &mut SafetensorsStore, proj: &Arc<Gguf>) -> Result<usize, String> {
    let done = register(store, proj, |_, t| {
        Ok(tower_name(&t.name)
            .map(|n| vec![(n, ViewSpec::whole())])
            .unwrap_or_default())
    })
    .map_err(|e| e.to_string())?;
    let mut frames = Vec::new();
    for n in ["v.patch_embd.weight", "v.patch_embd.weight.1"] {
        if let Some(t) = proj.tensor(n) {
            frames.push(t.clone());
        }
    }
    let first = frames
        .first()
        .ok_or("projector file: no v.patch_embd.weight")?;
    // GGUF dims [x, y, c, out]
    if first.dims.len() != 4 || frames.iter().any(|f| f.dims != first.dims) {
        return Err(format!(
            "projector file: patch kernels {:?} are not two [out, c, y, x] kernels of one shape",
            frames.iter().map(|f| f.dims.clone()).collect::<Vec<_>>()
        ));
    }
    if !first.ty.info().decodable {
        return Err(format!(
            "projector file: patch kernel of type {}",
            first.ty.name()
        ));
    }
    let (x, y, c, out) = (first.dims[0], first.dims[1], first.dims[2], first.dims[3]);
    let nf = frames.len() as u64;
    store.add_lazy(
        format!("{VP}patch_embed.proj.weight"),
        "BF16".into(),
        vec![out, c, nf, y, x],
        Arc::new(PatchFrames {
            g: Arc::clone(proj),
            frames,
            out,
            channels: c,
            area: x * y,
        }),
    );
    Ok(done.names.len() + 1)
}

/// The model spec of the Qwen GGUF model at `model` when a projector file beside it gives it a
/// tower (`None`: not a model of this family, or no matching projector).
pub fn model_spec_with_tower(model: &Path) -> Option<crate::model_spec::ModelSpec> {
    let g = Gguf::open(model).ok()?;
    if !super::qwen35::is_family(&g) {
        return None;
    }
    let s = crate::model_spec::ModelSpec::from_config_json(
        &super::qwen35::model_config_json(model, &g).ok()?,
    )
    .ok()?;
    s.has_vision.then_some(s)
}

/// The image spec of the Qwen GGUF model at `model` (`None`: not a model of this family; an
/// error when it has no matching projector file, with every candidate's reason).
pub fn model_vision_spec(model: &Path) -> Option<Result<crate::vision::VisionSpec, String>> {
    let g = Gguf::open(model).ok()?;
    if !super::qwen35::is_family(&g) {
        return None;
    }
    Some((|| {
        let d = super::qwen35::dims(&g).map_err(|e| e.to_string())?;
        let (found, why) = find_projector(model, d.hidden);
        let Some((path, proj)) = found else {
            return Err(if why.is_empty() {
                format!(
                    "no projector file (mmproj*.gguf) beside {}: this model takes no images",
                    model.display()
                )
            } else {
                format!(
                    "no projector file beside {} matches it:\n  {}",
                    model.display(),
                    why.join("\n  ")
                )
            });
        };
        let cfg = super::qwen35::model_config_json(model, &g)?;
        let pre = preprocessor_json(&proj).map_err(|e| format!("{}: {e}", path.display()))?;
        crate::vision::VisionSpec::from_json(&cfg, Some(&pre))
    })())
}

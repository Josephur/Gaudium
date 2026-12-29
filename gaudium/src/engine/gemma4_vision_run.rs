//! The Gemma 4 image path on the card: its share of the engine's up-front plan, its weights,
//! the per-image launch chain into the request's feature buffer, and the request state that the
//! text prefill reads (feature column and keep flag of every prompt row, image blocks).
//!
//! Every buffer is sized from the configured largest image and request (`--vision-max-patches`,
//! `--vision-max-tokens`) and joins the engine's sealed plan: the tower's activations at its
//! largest patch count, two chain buffers, the input rows of one image. The feature buffer is the
//! decoder's own prefill tensor `vis_feat` (column 0 zero, the text rows' column; then one column
//! per image token of the request in prompt order, then room for the unified recipe's fixed rows).

use std::collections::BTreeMap;
use std::sync::Arc;

use super::graphs::{
    build_block_graph, build_patch_graph, build_pool_graph, build_unified_graph, is_weight,
    CHAIN_TENSORS,
};
use super::{G4vDims, G4vKind};
use crate::safetensors::SafetensorsStore;
use crate::synapse::ffi::SynapseApi;
use crate::synapse::graph::GraphBuilder;
use crate::synapse::recipe_cache::RecipeCache;
use crate::verified::{
    g4v_add_part, g4v_image_budget, g4v_pad_cols, g4v_recipe_rows, g4v_request_tokens,
    ikv_feat_cols, ikv_feat_row,
};
#[cfg(test)]
use crate::verified::{g4v_pool_w_one, g4v_rot_neg, g4v_rot_quarter, g4v_rot_src};
use crate::vision::preprocess::PreparedImage;
use crate::vision::VisionSpec;

/// Sizes the image path is planned for.
#[derive(Debug, Clone)]
pub struct G4vGeo {
    pub d: G4vDims,
    pub spec: VisionSpec,
    /// Tower: the largest image in patches. Unified: the rows of its one recipe (the soft tokens
    /// of the largest image).
    pub max_n: u64,
    /// Soft tokens one image may hold.
    pub budget: u64,
    /// Image tokens one request may hold.
    pub max_tokens: u64,
    /// Columns of the feature buffer.
    pub feat_cols: u64,
    /// Columns behind an image's last soft token that its recipe may write (the unified
    /// recipe's fixed rows).
    pub pad_cols: u64,
}

impl G4vGeo {
    /// The image path of the model at `cfg.model_dir` when the engine is loaded with image input
    /// (`cfg.vision_max_patches > 0` and a checkpoint with an image path), else `None`.
    pub fn plan(cfg: &crate::engine::EngineConfig) -> Result<Option<Self>, String> {
        if cfg.vision_max_patches == 0 {
            return Ok(None);
        }
        if cfg.vision_device == crate::verified::VisDevice::VisHost {
            return Err(
                "Gemma4Engine: host-CPU vision (--vision-host / --model-vision <id>=host) is supported on Qwen4-MoE and Qwen3.5/3.8 models only".into(),
            );
        }
        let cfg_text = std::fs::read_to_string(cfg.model_dir.join("config.json"))
            .map_err(|e| format!("read config.json: {e}"))?;
        if !super::is_gemma4_vision(&cfg_text) {
            return Ok(None);
        }
        let d = G4vDims::from_config_json(&cfg_text)?;
        let mut spec = VisionSpec::from_model_dir(&cfg.model_dir)?;
        let ppt = d.ppt();
        // the tower holds images of at most `--vision-max-patches` patches: the checkpoint's
        // budget, lowered to the whole tokens the plan holds
        let budget = g4v_image_budget(super::soft_budget(&spec), cfg.vision_max_patches, ppt);
        if budget == 0 {
            return Err(format!(
                "--vision-max-patches {} holds no soft token of {ppt} patches",
                cfg.vision_max_patches
            ));
        }
        let unified = d.kind == G4vKind::Unified;
        // the processor's pixel budget lowered to the image the plan holds (the server's rule)
        spec.max_pixels = crate::core::vision::image_pixel_cap(
            spec.max_pixels,
            g4v_recipe_rows(false, budget, ppt),
            d.patch,
        );
        let max_tokens = g4v_request_tokens(cfg.vision_max_tokens, budget);
        let (max_n, cap) = (
            g4v_recipe_rows(unified, budget, ppt),
            g4v_pad_cols(unified, budget),
        );
        let feat_cols = ikv_feat_cols(max_tokens, cap)
            .ok_or("the feature buffer's column count overflows")?;
        Ok(Some(Self {
            d,
            spec,
            budget,
            max_n,
            max_tokens,
            feat_cols,
            pad_cols: cap,
        }))
    }

    /// Makes room in the feature buffer for `tokens` audio soft tokens a request and `pad`
    /// columns an audio recipe may write behind a clip's tokens (the buffer holds the soft tokens
    /// of a request's images and clips in prompt order).
    pub fn with_audio(&mut self, tokens: u64, pad: u64) -> Result<(), String> {
        self.feat_cols = crate::verified::g4a_feat_cols(self.max_tokens, tokens, self.pad_cols, pad)
            .ok_or("the feature buffer's column count overflows")?;
        Ok(())
    }

    /// The image path's recipes for `n` (tower: patches of one image; unified: its fixed rows).
    pub fn graphs(&self, n: u64, elf: &[(String, String)]) -> Vec<GraphBuilder> {
        match self.d.kind {
            G4vKind::Tower => vec![
                build_patch_graph(&self.d, n, elf),
                build_block_graph(&self.d, n, elf),
                build_pool_graph(&self.d, n, elf),
            ],
            G4vKind::Unified => vec![build_unified_graph(&self.d, n, elf)],
        }
    }

    /// Exact device bytes of the image path, from its largest recipes.
    pub fn plan_bytes(&self) -> G4vPlan {
        let mut p = G4vPlan::default();
        for gb in self.graphs(self.max_n, &[]) {
            for (name, _dt, _dims, bytes) in gb.persistent_tensor_specs() {
                if CHAIN_TENSORS.contains(&name.as_str()) {
                    continue;
                }
                if is_weight(&name) {
                    if let Some(kind) = name.strip_prefix("vb_") {
                        for l in 0..self.d.layers {
                            p.weights.insert(format!("V{l}_{kind}"), bytes);
                        }
                    } else {
                        p.weights.insert(name, bytes);
                    }
                } else {
                    let e = p.acts.entry(name).or_insert(0);
                    *e = (*e).max(bytes);
                }
            }
        }
        p.x_bytes = match self.d.kind {
            G4vKind::Tower => self.d.hid * self.max_n * 2,
            G4vKind::Unified => 0,
        };
        p
    }
}

/// Device bytes of the image path (the feature buffer is the decoder's prefill tensor).
#[derive(Debug, Clone, Default)]
pub struct G4vPlan {
    pub weights: BTreeMap<String, u64>,
    pub acts: BTreeMap<String, u64>,
    /// Each of the two chain buffers of the tower's layers.
    pub x_bytes: u64,
}

impl G4vPlan {
    /// Arena bytes of the weights: every buffer as its sub-allocation takes it (`g4v_add_part`).
    pub fn weights_bytes(&self) -> u64 {
        self.weights.values().fold(0, |t, &b| g4v_add_part(t, b))
    }

    /// Arena bytes of the activations and the two chain buffers.
    pub fn act_bytes(&self) -> u64 {
        let acts = self.acts.values().fold(0, |t, &b| g4v_add_part(t, b));
        if self.x_bytes == 0 {
            return acts;
        }
        g4v_add_part(g4v_add_part(acts, self.x_bytes), self.x_bytes)
    }
}

// ============================================================================
// Weights
// ============================================================================

pub(crate) fn bf16_of<'a>(
    store: &'a SafetensorsStore,
    name: &str,
    count: u64,
) -> Result<std::borrow::Cow<'a, [u8]>, String> {
    let meta = store
        .get(name)
        .map_err(|e| format!("vision weight {name}: {e}"))?;
    if meta.dtype != "BF16" || meta.nbytes as u64 != count * 2 {
        return Err(format!(
            "vision weight {name}: {} of {} bytes, expected {count} BF16 values",
            meta.dtype, meta.nbytes
        ));
    }
    store
        .tensor_data(name)
        .map_err(|e| format!("vision weight {name}: {e}"))
}

pub(crate) fn bf16_vals(b: &[u8]) -> impl Iterator<Item = u16> + '_ {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]]))
}

/// The checkpoint tensor behind a per-layer kind, and how many values it has.
pub(crate) fn layer_tensor(d: &G4vDims, kind: &str) -> Option<(&'static str, u64)> {
    let (h, dh, i) = (d.hid, d.dh, d.inter);
    Some(match kind {
        "in_w" => ("input_layernorm.weight", h),
        "pa_w" => ("post_attention_layernorm.weight", h),
        "pfin_w" => ("pre_feedforward_layernorm.weight", h),
        "pf_w" => ("post_feedforward_layernorm.weight", h),
        "qn_w" => ("self_attn.q_norm.weight", dh),
        "kn_w" => ("self_attn.k_norm.weight", dh),
        "q_W" => ("self_attn.q_proj.linear.weight", h * h),
        "k_W" => ("self_attn.k_proj.linear.weight", h * h),
        "v_W" => ("self_attn.v_proj.linear.weight", h * h),
        "o_W" => ("self_attn.o_proj.linear.weight", h * h),
        "gate_W" => ("mlp.gate_proj.linear.weight", i * h),
        "up_W" => ("mlp.up_proj.linear.weight", i * h),
        "down_W" => ("mlp.down_proj.linear.weight", h * i),
        _ => return None,
    })
}

fn proj_module(p: &str) -> Option<&'static str> {
    Some(match p {
        "q" => "self_attn.q_proj",
        "k" => "self_attn.k_proj",
        "v" => "self_attn.v_proj",
        "o" => "self_attn.o_proj",
        "gate" => "mlp.gate_proj",
        "up" => "mlp.up_proj",
        "down" => "mlp.down_proj",
        _ => return None,
    })
}

fn bound_field(b: &str) -> Option<&'static str> {
    Some(match b {
        "imin" => "input_min",
        "imax" => "input_max",
        "omin" => "output_min",
        "omax" => "output_max",
        _ => return None,
    })
}

/// Bound `b` ([`BOUNDS`]) of projection `p` ([`CLAMPED`]) in encoder layer `layer`, BF16.
pub(crate) fn layer_bound(store: &SafetensorsStore, layer: u64, p: &str, b: &str) -> Result<u16, String> {
    let (module, field) = proj_module(p).zip(bound_field(b)).ok_or_else(|| format!("no vision bound named {p}_{b}"))?;
    let v = bf16_of(store, &format!("model.vision_tower.encoder.layers.{layer}.{module}.{field}"), 1)?;
    Ok(u16::from_le_bytes([v[0], v[1]]))
}

#[cfg(test)]
pub(crate) fn rot_weight(dh: u64) -> Vec<u16> {
    let q = g4v_rot_quarter(dh);
    let (minus, plus) = (crate::fp8::f32_to_bf16_rne(-1.0), crate::fp8::f32_to_bf16_rne(1.0));
    (0..dh)
        .flat_map(|o| {
            let (src, v) = (g4v_rot_src(o, q), if g4v_rot_neg(o, q) { minus } else { plus });
            (0..dh).map(move |c| if c == src { v } else { 0 })
        })
        .collect()
}

/// The pooling GEMM's `{h x h ppt}` 0 / 1 weight (`one` its BF16 one), row by row: the verified
/// `g4v_pool_w_one` places every one.
#[cfg(test)]
pub(crate) fn pool_weight(h: u64, ppt: u64, one: u16) -> Vec<u16> {
    let cols = h * ppt;
    (0..h)
        .flat_map(|o| (0..cols).map(move |c| if g4v_pool_w_one(o, c, h) { one } else { 0 }))
        .collect()
}

/// The runs of image-pad rows of a prompt (`(first row, rows)`, in order): one per image.
pub fn pad_runs(prompt_ids: &[i32], pad: i32) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (i, &t) in prompt_ids.iter().enumerate() {
        if t == pad {
            match runs.last_mut() {
                Some((s, n)) if *s + *n == i => *n += 1,
                _ => runs.push((i, 1)),
            }
        }
    }
    runs
}

/// The feature column of each of a prompt's `len` rows: the soft token of an image row (the
/// runs' rows in order), the text column elsewhere (the verified `ikv_feat_row`).
pub fn feature_rows(len: usize, runs: &[(usize, usize)]) -> Vec<i32> {
    let mut fidx = vec![ikv_feat_row(false, 0) as i32; len];
    let mut rank = 0u64;
    for &(s, n) in runs {
        for row in fidx.iter_mut().skip(s).take(n) {
            *row = ikv_feat_row(true, rank) as i32;
            rank += 1;
        }
    }
    fidx
}

/// Vision recipe planner kept for the `#895` offline cache builder (`gemma4::build_cache`).
pub struct G4Vision {
    pub geo: G4vGeo,
    elf: Vec<(String, String)>,
}

impl G4Vision {
    pub fn new(geo: G4vGeo, elf: Vec<(String, String)>) -> Self {
        Self { geo, elf }
    }

    pub fn spec(&self) -> &VisionSpec {
        &self.geo.spec
    }

    pub fn elf(&self) -> &[(String, String)] {
        &self.elf
    }

    /// The size of the image path's recipes for an image: its patches (the tower), or the one
    /// recipe of fixed rows (the unified embedder).
    pub fn image_rows(&self, im: &PreparedImage) -> u64 {
        match self.geo.d.kind {
            G4vKind::Tower => im.n_patches() as u64,
            G4vKind::Unified => self.geo.max_n,
        }
    }

    /// Compiles the recipes of the largest planned size before the workspace is sized (returns
    /// their largest workspace).
    pub fn compile_planned(
        &mut self,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver: &str,
    ) -> Result<u64, String> {
        let n = self.geo.max_n;
        let mut ws = 0u64;
        for gb in self.geo.graphs(n, &self.elf) {
            let r = gb
                .compile(Arc::clone(api), cache, driver)
                .map_err(|e| format!("compile vision recipe for {n}: {e}"))?;
            ws = ws.max(r.ws_size);
        }
        Ok(ws)
    }
}

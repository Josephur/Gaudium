//! The Gemma 4 audio encoder on the card: its share of the engine's up-front plan, its weights,
//! and the per-clip launch chain into the request's feature buffer.
//!
//! Every buffer is sized from the largest clip the plan takes (`AudioBudget::max_rows`) and joins
//! the engine's sealed plan: the encoder's weights, its activations at the largest recipe, two
//! chain buffers. The soft tokens land in the decoder's feature buffer (`vis_feat`) at the clip's
//! own columns, behind the soft tokens of the prompt's earlier images and clips.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use super::graphs::{graphs, is_weight, BOUNDS, CHAIN_TENSORS, CLAMPED};
use super::{audio_model, encoder_inputs, AudioBudget, G4aDims, G4aKind, RAW_ROWS};
use crate::audio::ClipFeatures;
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::safetensors::SafetensorsStore;
use crate::synapse::device::{HpuDevice, PinnedBuf};
use crate::synapse::ffi::SynapseApi;
use crate::synapse::graph::{CompiledRecipe, GraphBuilder};
use crate::synapse::recipe_cache::RecipeCache;
use crate::verified::{g4_lane, g4a_piece_at, g4a_piece_have, g4a_s1_row, g4v_add_part, ikv_feat_write_safe, vis_rows_fit};

/// Pinned host stage for a clip's inputs (uploaded in pieces of this size).
const STAGE_BYTES: usize = 4 * 1024 * 1024;

/// Sizes the encoder is planned for.
#[derive(Debug, Clone)]
pub struct G4aGeo {
    pub d: G4aDims,
    pub budget: AudioBudget,
}

impl G4aGeo {
    /// The encoder of the model at `cfg.model_dir` when the engine is loaded with audio input
    /// (`cfg.audio_max_tokens > 0` and a checkpoint with the encoder), else `None`.
    pub fn plan(cfg: &crate::engine::EngineConfig) -> Result<Option<Self>, String> {
        Ok(audio_model(&cfg.model_dir, cfg.audio_max_tokens)?.map(|(d, budget)| Self { d, budget }))
    }

    /// The encoder's recipes for clips of `rows` soft tokens.
    pub fn graphs(&self, rows: u64, elf: &[(String, String)]) -> Vec<GraphBuilder> {
        graphs(&self.d, rows, elf)
    }

    /// Rows of the recipes the plan is sized for (the longest clip's; the raw form's one recipe).
    pub fn planned_rows(&self) -> u64 {
        match self.d.kind {
            G4aKind::Encoder => self.budget.max_rows,
            G4aKind::Raw => RAW_ROWS,
        }
    }

    /// Exact device bytes of the encoder, from its largest recipes.
    pub fn plan_bytes(&self) -> G4aPlan {
        let mut p = G4aPlan::default();
        for gb in self.graphs(self.planned_rows(), &[]) {
            for (name, _dt, _dims, bytes) in gb.persistent_tensor_specs() {
                if CHAIN_TENSORS.contains(&name.as_str()) {
                    continue;
                }
                if is_weight(&name) {
                    if let Some(kind) = name.strip_prefix("ab_") {
                        for l in 0..self.d.layers {
                            p.weights.insert(format!("A{l}_{kind}"), bytes);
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
            G4aKind::Encoder => self.d.hid * self.budget.max_rows * 2,
            G4aKind::Raw => 0,
        };
        p
    }
}

/// Device bytes of the encoder (its soft tokens land in the decoder's feature buffer).
#[derive(Debug, Clone, Default)]
pub struct G4aPlan {
    pub weights: BTreeMap<String, u64>,
    pub acts: BTreeMap<String, u64>,
    /// Each of the two chain buffers of the encoder's layers.
    pub x_bytes: u64,
}

impl G4aPlan {
    /// Arena bytes of the weights: every buffer as its sub-allocation takes it (`g4v_add_part`).
    pub fn weights_bytes(&self) -> u64 {
        self.weights.values().fold(0, |t, &b| g4v_add_part(t, b))
    }

    /// Arena bytes of the activations and the two chain buffers (the raw form's are empty and
    /// take one arena step each: the plan and the load take them the same way, with no choice
    /// between them).
    pub fn act_bytes(&self) -> u64 {
        let acts = self.acts.values().fold(0, |t, &b| g4v_add_part(t, b));
        g4v_add_part(g4v_add_part(acts, self.x_bytes), self.x_bytes)
    }
}

// ============================================================================
// Weights
// ============================================================================

/// The key scale of the attention: ln(1 + e) / ln 2 (the reference's `k_scale`).
pub fn key_scale() -> f32 {
    ((1.0f64 + std::f64::consts::E).ln() / std::f64::consts::LN_2) as f32
}

/// Weight kinds of one encoder layer: `ab_<kind>` in the generic recipe, `A<l>_<kind>` on the
/// card. Norm weights are BF16 (`f1_post_w` / `f2_post_w` carry the residual weight), the
/// distance table `rel` and the query scale `qs` f32 in the kernel's lane order.
pub const LAYER_WEIGHTS: &[&str] = &[
    "f1_pre_w", "f1a_W", "f1b_W", "f1_post_w", "npre_w", "q_W", "k_W", "v_W", "rel", "qs", "post_W", "npost_w",
    "lpre_w", "ls_W", "dw_W", "cn_w", "le_W", "f2_pre_w", "f2a_W", "f2b_W", "f2_post_w", "nout_w",
];

fn bf16_of<'a>(store: &'a SafetensorsStore, name: &str, count: u64) -> Result<std::borrow::Cow<'a, [u8]>, String> {
    let meta = store
        .get(name)
        .map_err(|e| format!("audio weight {name}: {e}"))?;
    if meta.dtype != "BF16" || meta.nbytes as u64 != count * 2 {
        return Err(format!(
            "audio weight {name}: {} of {} bytes, expected {count} BF16 values",
            meta.dtype, meta.nbytes
        ));
    }
    store
        .tensor_data(name)
        .map_err(|e| format!("audio weight {name}: {e}"))
}

fn bf16_vals(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn f32_bytes(v: impl Iterator<Item = f32>) -> Vec<u8> {
    v.flat_map(|x| x.to_le_bytes()).collect()
}

fn u16_bytes(v: impl Iterator<Item = u16>) -> Vec<u8> {
    v.flat_map(|x| x.to_le_bytes()).collect()
}

/// Lane of channel `c` in a converted BF16 block of 128 channels (the kernels' f32 order).
fn lane(c: u64) -> usize {
    ((c / 128) * 128 + g4_lane(c)) as usize
}

/// BF16 rounding of an f32 value.
fn rb(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16_rne(x))
}

/// The distance embeddings of the attention (`Gemma4AudioRelPositionalEncoding`) for distances
/// `0 .. band`, as the reference makes them in a BF16 model: its timescales, a distance's angles
/// and their sines and cosines each rounded to BF16. `{band, hid}` row-major.
pub fn pos_emb(hid: u64, band: u64) -> Vec<u16> {
    let half = (hid / 2) as usize;
    let inc = rb((-(10000f64.ln()) / (half.saturating_sub(1).max(1)) as f64) as f32);
    let mut e = vec![0u16; band as usize * hid as usize];
    for d in 0..band as usize {
        for i in 0..half {
            let ts = rb(rb(rb(i as f32) * inc).exp());
            let ang = rb(rb(d as f32) * ts);
            e[d * hid as usize + i] = f32_to_bf16_rne(ang.sin());
            e[d * hid as usize + half + i] = f32_to_bf16_rne(ang.cos());
        }
    }
    e
}

/// The checkpoint module of a layer's projection kind, with its outputs and inputs.
fn proj(d: &G4aDims, p: &str) -> Option<(&'static str, u64, u64)> {
    let (h, ff) = (d.hid, 4 * d.hid);
    Some(match p {
        "f1a" => ("feed_forward1.ffw_layer_1", ff, h),
        "f1b" => ("feed_forward1.ffw_layer_2", h, ff),
        "f2a" => ("feed_forward2.ffw_layer_1", ff, h),
        "f2b" => ("feed_forward2.ffw_layer_2", h, ff),
        "q" => ("self_attn.q_proj", h, h),
        "k" => ("self_attn.k_proj", h, h),
        "v" => ("self_attn.v_proj", h, h),
        "post" => ("self_attn.post", h, h),
        "ls" => ("lconv1d.linear_start", 2 * h, h),
        "le" => ("lconv1d.linear_end", h, h),
        _ => return None,
    })
}

/// The checkpoint norm weight of a layer's norm kind, and whether it carries the residual weight.
fn norm_of(k: &str) -> Option<(&'static str, bool)> {
    Some(match k {
        "f1_pre_w" => ("feed_forward1.pre_layer_norm.weight", false),
        "f1_post_w" => ("feed_forward1.post_layer_norm.weight", true),
        "npre_w" => ("norm_pre_attn.weight", false),
        "npost_w" => ("norm_post_attn.weight", false),
        "lpre_w" => ("lconv1d.pre_layer_norm.weight", false),
        "cn_w" => ("lconv1d.conv_norm.weight", false),
        "f2_pre_w" => ("feed_forward2.pre_layer_norm.weight", false),
        "f2_post_w" => ("feed_forward2.post_layer_norm.weight", true),
        "nout_w" => ("norm_out.weight", false),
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

/// f32 lane-order vector of 128 of a BF16 norm weight of `c <= 128` channels (zero past `c`).
fn lane_vec(vals: &[u16]) -> Vec<f32> {
    let mut out = vec![0f32; 128];
    for (c, &v) in vals.iter().enumerate() {
        out[lane(c as u64)] = bf16_to_f32(v);
    }
    out
}

/// Device bytes of the encoder weight `name`.
pub fn pack_weight(store: &SafetensorsStore, d: &G4aDims, name: &str) -> Result<Vec<u8>, String> {
    let t = |n: &str| format!("model.audio_tower.{n}");
    let one = f32_to_bf16_rne(1.0);
    let h = d.hid;
    Ok(match name {
        "A_c0_W" => bf16_of(store, &t("subsample_conv_projection.layer0.conv.weight"), d.c0 * 9)?.into_owned(),
        "A_c0_g" => f32_bytes(lane_vec(&bf16_vals(&bf16_of(store, &t("subsample_conv_projection.layer0.norm.weight"), d.c0)?)).into_iter()),
        "A_c1_g" => f32_bytes(lane_vec(&bf16_vals(&bf16_of(store, &t("subsample_conv_projection.layer1.norm.weight"), d.c1)?)).into_iter()),
        "A_c1_W" => {
            // [out][in][3][3] -> [out][tap][in]: the gathered rows hold nine neighbours of c0
            // row-major indices through the verified `g4a_s1_row` (inside the tensor and one
            // element each: `g4a_s1_row_inside` / `g4a_s1_row_distinct`, applied per axis)
            let w = bf16_vals(&bf16_of(store, &t("subsample_conv_projection.layer1.conv.weight"), d.c1 * d.c0 * 9)?);
            let (c0, c1) = (d.c0, d.c1);
            let mut b = vec![0u16; (c1 * c0 * 9) as usize];
            for o in 0..c1 {
                for ci in 0..c0 {
                    for k in 0..9 {
                        let dst = g4a_s1_row(g4a_s1_row(o, k, 9), ci, c0);
                        let src = g4a_s1_row(g4a_s1_row(o, ci, c0), k, 9);
                        b[dst as usize] = w[src as usize];
                    }
                }
            }
            u16_bytes(b.into_iter())
        }
        "A_inproj_W" => bf16_of(store, &t("subsample_conv_projection.input_proj_linear.weight"), h * d.in_width())?.into_owned(),
        "A_oneo_w" => u16_bytes(std::iter::repeat_n(one, d.out as usize)),
        "A_out_W" => bf16_of(store, &t("output_proj.weight"), d.out * h)?.into_owned(),
        "A_out_b" => f32_bytes(bf16_vals(&bf16_of(store, &t("output_proj.bias"), d.out)?).into_iter().map(bf16_to_f32)),
        "A_proj_W" | "A_rawproj_W" => bf16_of(store, "model.embed_audio.embedding_projection.weight", d.dec_hid * d.out)?.into_owned(),
        "A_raw_one" => u16_bytes(std::iter::repeat_n(one, d.spt as usize)),
        _ => {
            // A<l>_<kind>: one layer's weight or clamp bound
            let rest = name
                .strip_prefix('A')
                .ok_or_else(|| format!("no audio weight named {name}"))?;
            let us = rest.find('_').ok_or_else(|| format!("no audio weight named {name}"))?;
            let l: u64 = rest[..us]
                .parse()
                .map_err(|_| format!("no audio weight named {name}"))?;
            let kind = &rest[us + 1..];
            let base = format!("layers.{l}.");
            if let Some((src, resid)) = norm_of(kind) {
                let w = bf16_vals(&bf16_of(store, &t(&format!("{base}{src}")), h)?);
                // the residual weight is a power of two: its product with a BF16 value is exact
                let s = if resid { d.resw } else { 1.0 };
                u16_bytes(w.into_iter().map(|v| f32_to_bf16_rne(bf16_to_f32(v) * s)))
            } else if kind == "dw_W" {
                // [channel][1][tap] -> one column per tap
                let w = bf16_vals(&bf16_of(store, &t(&format!("{base}lconv1d.depthwise_conv1d.weight")), h * d.kw)?);
                // a transpose through the verified row-major index (`g4a_s1_row`)
                let mut b = vec![0u16; (h * d.kw) as usize];
                for ch in 0..h {
                    for i in 0..d.kw {
                        b[g4a_s1_row(i, ch, h) as usize] = w[g4a_s1_row(ch, i, d.kw) as usize];
                    }
                }
                u16_bytes(b.into_iter())
            } else if kind == "qs" {
                // (head_dim^-0.5 / ln 2) bf16(softplus(s)), lane order
                let dh = h / d.nh;
                let p = bf16_vals(&bf16_of(store, &t(&format!("{base}self_attn.per_dim_scale")), dh)?);
                let qsc = (1.0 / (dh as f64).sqrt() / std::f64::consts::LN_2) as f32;
                let mut out = vec![0f32; 128];
                for (i, &v) in p.iter().enumerate() {
                    let x = bf16_to_f32(v);
                    let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
                    out[lane(i as u64)] = qsc * rb(sp);
                }
                f32_bytes(out.into_iter())
            } else if kind == "rel" {
                // R[d] = W_rel e_d, a BF16 linear (f32 sums, one rounding); column d, each head's
                // channels in lane order
                let wr = bf16_vals(&bf16_of(store, &t(&format!("{base}self_attn.relative_k_proj.weight")), h * h)?);
                let e = pos_emb(h, d.band);
                let hh = h as usize;
                let mut out = vec![0f32; d.band as usize * hh];
                for dist in 0..d.band as usize {
                    let ef: Vec<f32> = e[dist * hh..(dist + 1) * hh].iter().map(|&v| bf16_to_f32(v)).collect();
                    for o in 0..hh {
                        let row = &wr[o * hh..(o + 1) * hh];
                        let acc: f64 = row.iter().zip(&ef).map(|(&w, &x)| f64::from(bf16_to_f32(w)) * f64::from(x)).sum();
                        out[dist * hh + lane(o as u64)] = rb(acc as f32);
                    }
                }
                f32_bytes(out.into_iter())
            } else {
                let (p, sfx) = kind
                    .rsplit_once('_')
                    .ok_or_else(|| format!("no audio weight named {name}"))?;
                let (module, nout, nin) = proj(d, p).ok_or_else(|| format!("no audio weight named {name}"))?;
                if sfx == "W" {
                    bf16_of(store, &t(&format!("{base}{module}.linear.weight")), nout * nin)?.into_owned()
                } else {
                    let field = bound_field(sfx).ok_or_else(|| format!("no audio weight named {name}"))?;
                    let v = bf16_of(store, &t(&format!("{base}{module}.{field}")), 1)?;
                    u16_bytes(std::iter::repeat_n(u16::from_le_bytes([v[0], v[1]]), 128))
                }
            }
        }
    })
}

/// Every per-layer weight name the encoder binds.
pub fn layer_kinds(d: &G4aDims) -> Vec<String> {
    let mut v: Vec<String> = LAYER_WEIGHTS.iter().map(|s| s.to_string()).collect();
    if d.clipped {
        for p in CLAMPED {
            for b in BOUNDS {
                v.push(format!("{p}_{b}"));
            }
        }
    }
    v
}

// ============================================================================
// Runtime
// ============================================================================

/// Encoder timings of a request.
#[derive(Debug, Clone, Default)]
pub struct AudioReport {
    pub clips: usize,
    pub tokens: u64,
    pub compile_ms: f64,
    pub prep_ms: f64,
    pub encode_ms: f64,
}

pub struct G4Audio {
    pub geo: G4aGeo,
    elf: Vec<(String, String)>,
    recipes: HashMap<u64, Vec<CompiledRecipe>>,
    w_addr: BTreeMap<String, u64>,
    act_addr: BTreeMap<String, u64>,
    /// Planned bytes of each activation buffer (what an upload may fill).
    act_size: BTreeMap<String, u64>,
    xbuf: [u64; 2],
    feat: u64,
    feat_cols: u64,
    stage: Option<PinnedBuf>,
    pending: Vec<ClipFeatures>,
    report: Option<AudioReport>,
    /// Feature columns and tokens of the last request's clips.
    last: Vec<(u64, u64)>,
}

impl G4Audio {
    /// Keeps the staging buffer mapped (no `synHostFree`) when teardown cannot prove the streams
    /// drained.
    pub fn leak_pinned_for_device_teardown(&mut self) {
        if let Some(stage) = self.stage.as_mut() {
            stage.leak_for_device_teardown();
        }
    }

    pub fn new(geo: G4aGeo, elf: Vec<(String, String)>) -> Self {
        Self {
            geo,
            elf,
            recipes: HashMap::new(),
            w_addr: BTreeMap::new(),
            act_addr: BTreeMap::new(),
            act_size: BTreeMap::new(),
            xbuf: [0; 2],
            feat: 0,
            feat_cols: 0,
            stage: None,
            pending: Vec::new(),
            report: None,
            last: Vec::new(),
        }
    }

    pub fn elf(&self) -> &[(String, String)] {
        &self.elf
    }

    fn compile_rows(&self, rows: u64, api: &Arc<SynapseApi>, cache: &RecipeCache, driver: &str) -> Result<Vec<CompiledRecipe>, String> {
        self.geo
            .graphs(rows, &self.elf)
            .into_iter()
            .map(|gb| {
                gb.compile(Arc::clone(api), cache, driver)
                    .map_err(|e| format!("compile audio recipe for {rows} rows: {e}"))
            })
            .collect()
    }

    /// Compiles the recipes of the largest planned clip before the workspace is sized (returns
    /// their largest workspace).
    pub fn compile_planned(&mut self, api: &Arc<SynapseApi>, cache: &RecipeCache, driver: &str) -> Result<u64, String> {
        let rows = self.geo.planned_rows();
        let v = self.compile_rows(rows, api, cache, driver)?;
        let ws = v.iter().map(|r| r.ws_size).max().unwrap_or(0);
        self.recipes.insert(rows, v);
        Ok(ws)
    }

    pub fn bind_workspaces(&mut self, dev: &HpuDevice) -> Result<(), String> {
        for rs in self.recipes.values_mut() {
            for r in rs.iter_mut() {
                r.bind_shared_workspace(dev)
                    .map_err(|e| format!("bind {} ws: {e}", r.name))?;
            }
        }
        Ok(())
    }

    /// Assigns the plan's buffers (allocated by the engine).
    pub fn attach(
        &mut self,
        dev: &HpuDevice,
        w_addr: BTreeMap<String, u64>,
        act_addr: BTreeMap<String, u64>,
        xbuf: [u64; 2],
        feat: u64,
        feat_cols: u64,
    ) -> Result<(), String> {
        self.w_addr = w_addr;
        self.act_addr = act_addr;
        self.act_size = self.geo.plan_bytes().acts;
        self.xbuf = xbuf;
        self.feat = feat;
        self.feat_cols = feat_cols;
        self.stage = Some(
            dev.alloc_pinned(STAGE_BYTES)
                .map_err(|e| format!("alloc audio stage: {e}"))?,
        );
        Ok(())
    }

    /// Takes the clips of the next request, in prompt order (refused with the numbers when the
    /// plan does not hold them).
    pub fn set_request_clips(&mut self, clips: Vec<ClipFeatures>) -> Result<(), String> {
        let tokens: Vec<u64> = clips.iter().map(|c| c.tokens as u64).collect();
        self.geo.budget.admit(&tokens)?;
        self.pending = clips;
        Ok(())
    }

    /// The pending clips (taken by the request's start, also when it fails).
    pub fn take_pending(&mut self) -> Vec<ClipFeatures> {
        self.report = None;
        self.last.clear();
        std::mem::take(&mut self.pending)
    }

    pub fn last_report(&self) -> Option<AudioReport> {
        self.report.clone()
    }

    /// Runs the encoder over one clip into the feature buffer at column `col` (synced).
    pub fn encode_clip(
        &mut self,
        dev: &HpuDevice,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver: &str,
        clip: &ClipFeatures,
        col: u64,
    ) -> Result<(), String> {
        let tokens = clip.tokens as u64;
        let rows = self.geo.budget.admit(&[tokens])?[0];
        if self.geo.d.kind == G4aKind::Raw {
            return self.encode_raw(dev, clip, col, rows);
        }
        let t0 = Instant::now();
        if !self.recipes.contains_key(&rows) {
            let mut v = self.compile_rows(rows, api, cache, driver)?;
            for r in v.iter_mut() {
                if r.ws_size > dev.shared_workspace().1 {
                    return Err(format!(
                        "audio recipe {} needs a workspace of {} bytes, more than the planned {}",
                        r.name,
                        r.ws_size,
                        dev.shared_workspace().1
                    ));
                }
                r.bind_shared_workspace(dev)
                    .map_err(|e| format!("bind {} ws: {e}", r.name))?;
            }
            self.recipes.insert(rows, v);
        }
        let compile_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if !ikv_feat_write_safe(col, rows, self.feat_cols) {
            return Err(format!(
                "audio features at column {col} (+{rows}) leave the feature buffer of {} columns",
                self.feat_cols
            ));
        }
        let t1 = Instant::now();
        let inp = encoder_inputs(&self.geo.d, &clip.mel, clip.frames, rows)?;
        self.upload("a_im", &u16_bytes(inp.im.iter().copied()), dev)?;
        self.upload("a_idx", &inp.idx.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), dev)?;
        let prep_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let t2 = Instant::now();
        self.launch_chain(dev, rows, col)?;
        // SAFETY: the compute stream is owned by `dev` and alive for its lifetime.
        unsafe { dev.sync_stream(dev.compute_stream()) }
            .map_err(|e| format!("sync audio encoder: {e}"))?;
        let rep = self.report.get_or_insert_with(AudioReport::default);
        rep.clips += 1;
        rep.tokens += tokens;
        rep.compile_ms += compile_ms;
        rep.prep_ms += prep_ms;
        rep.encode_ms += t2.elapsed().as_secs_f64() * 1000.0;
        self.last.push((col, tokens));
        Ok(())
    }

    /// The raw form: the clip's frames in pieces of `RAW_ROWS` rows (the last zero-filled), each
    /// run of the one recipe writing its rows at the next `RAW_ROWS` columns; `rows` (the clip's
    /// tokens rounded up to whole pieces) columns in all.
    fn encode_raw(&mut self, dev: &HpuDevice, clip: &ClipFeatures, col: u64, rows: u64) -> Result<(), String> {
        let d = self.geo.d;
        let spt = d.spt as usize;
        let tokens = clip.tokens as u64;
        if Some(clip.mel.len() as u64) != tokens.checked_mul(d.spt) {
            return Err(format!("a raw audio clip of {tokens} tokens has {} samples, not {} x {spt}", clip.mel.len(), tokens));
        }
        if !ikv_feat_write_safe(col, rows, self.feat_cols) {
            return Err(format!(
                "audio features at column {col} (+{rows}) leave the feature buffer of {} columns",
                self.feat_cols
            ));
        }
        let t2 = Instant::now();
        let r = RAW_ROWS as usize;
        let mut piece = vec![0u16; r * spt];
        // pieces at the verified starts (`g4a_piece_at_first` / `_abut`: from the clip's first row,
        // one after the other) while they start inside the clip; each holds the clip's rows
        // `g4a_piece_have` gives (`_within` / `_covers`: inside the clip and the piece, none
        // skipped); its columns start at `col + at`, checked below
        let mut k = 0u64;
        loop {
            let at = g4a_piece_at(k, RAW_ROWS);
            if at >= tokens {
                break;
            }
            let first = at as usize;
            let have = g4a_piece_have(tokens, at, RAW_ROWS) as usize;
            piece.fill(0);
            for (k, v) in clip.mel[first * spt..(first + have) * spt].iter().enumerate() {
                piece[k] = crate::fp8::f32_to_bf16_rne(*v);
            }
            if !ikv_feat_write_safe(col + at, RAW_ROWS, self.feat_cols) {
                return Err(format!(
                    "audio features at column {} (+{RAW_ROWS}) leave the feature buffer of {} columns",
                    col + at,
                    self.feat_cols
                ));
            }
            self.upload("a_raw", &u16_bytes(piece.iter().copied()), dev)?;
            let rs = &self.recipes[&RAW_ROWS];
            let feat = self.feat + (col + at) * d.dec_hid * 2;
            self.launch(dev, &rs[0], &self.pool_for(&[("a_feat", feat)]))?;
            // the next piece reuses the input buffer
            // SAFETY: the compute stream is owned by `dev` and alive for its lifetime.
            unsafe { dev.sync_stream(dev.compute_stream()) }
                .map_err(|e| format!("sync audio embedder: {e}"))?;
            k += 1;
        }
        let rep = self.report.get_or_insert_with(AudioReport::default);
        rep.clips += 1;
        rep.tokens += tokens;
        rep.encode_ms += t2.elapsed().as_secs_f64() * 1000.0;
        self.last.push((col, tokens));
        Ok(())
    }

    fn upload(&mut self, name: &str, bytes: &[u8], dev: &HpuDevice) -> Result<(), String> {
        let addr = *self
            .act_addr
            .get(name)
            .ok_or_else(|| format!("no audio buffer {name}"))?;
        let planned = self.act_size.get(name).copied().unwrap_or(0);
        if !vis_rows_fit(0, bytes.len() as u64, planned) {
            return Err(format!(
                "audio input {name} of {} bytes is larger than its planned buffer of {planned}",
                bytes.len()
            ));
        }
        let stage = self.stage.as_mut().ok_or("audio stage missing")?;
        dev.upload_h2d_chunked(bytes, addr, stage)
            .map_err(|e| format!("upload {name}: {e}"))
    }

    fn pool_for(&self, extra: &[(&str, u64)]) -> BTreeMap<String, u64> {
        let mut pool = self.act_addr.clone();
        for (k, &v) in &self.w_addr {
            pool.insert(k.clone(), v);
        }
        for &(k, v) in extra {
            pool.insert(k.to_string(), v);
        }
        pool
    }

    fn launch(&self, dev: &HpuDevice, r: &CompiledRecipe, pool: &BTreeMap<String, u64>) -> Result<(), String> {
        let bind = crate::engine::gemma4::select_exact_bindings(r, pool)?;
        r.launch_checked(dev, &bind)
            .map_err(|e| format!("launch {}: {e}", r.name))
    }

    fn launch_chain(&self, dev: &HpuDevice, rows: u64, col: u64) -> Result<(), String> {
        let rs = &self.recipes[&rows];
        let d = &self.geo.d;
        self.launch(dev, &rs[0], &self.pool_for(&[("a_x0", self.xbuf[0])]))?;
        let kinds = layer_kinds(d);
        for l in 0..d.layers as usize {
            let mut pool = self.pool_for(&[("ab_x_in", self.xbuf[l % 2]), ("ab_x_out", self.xbuf[(l + 1) % 2])]);
            for k in &kinds {
                let a = *self
                    .w_addr
                    .get(&format!("A{l}_{k}"))
                    .ok_or_else(|| format!("no audio weight A{l}_{k}"))?;
                pool.insert(format!("ab_{k}"), a);
            }
            self.launch(dev, &rs[1], &pool)?;
        }
        let feat = self.feat + col * d.dec_hid * 2;
        let pool = self.pool_for(&[("ao_x_in", self.xbuf[d.layers as usize % 2]), ("a_feat", feat)]);
        self.launch(dev, &rs[2], &pool)
    }

    /// The soft tokens of the last request's clips (`tokens x decoder width` BF16 each, in
    /// prompt order), read back from HBM.
    pub fn read_features(&self, dev: &HpuDevice) -> Result<Vec<u8>, String> {
        crate::engine::graph_shared::read_features(
            dev, self.feat, self.geo.d.dec_hid * 2, &self.last, "audio",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_distance_embeddings_follow_the_sinusoid_layout() {
        let e = pos_emb(1024, 12);
        // distance 0: sin 0 = 0, cos 0 = 1 in every pair
        assert!(e[..512].iter().all(|&v| v == 0));
        assert!(e[512..1024].iter().all(|&v| v == f32_to_bf16_rne(1.0)));
        // distance 1, timescale 1: sin(1), cos(1)
        assert_eq!(e[1024], f32_to_bf16_rne(1f32.sin()));
        assert_eq!(e[1024 + 512], f32_to_bf16_rne(1f32.cos()));
    }

    #[test]
    fn the_plan_holds_every_weight_and_buffer_of_the_largest_clip() {
        let cfg = r#"{"model_type":"gemma4","text_config":{"hidden_size":2560},
            "audio_config":{"model_type":"gemma4_audio","hidden_size":1024,"num_attention_heads":8,
            "num_hidden_layers":12,"attention_context_left":13,"attention_context_right":0,
            "conv_kernel_size":5,"output_proj_dims":1536,"subsampling_conv_channels":[128,32],
            "use_clipped_linears":true}}"#;
        let d = G4aDims::from_config_json(cfg, 128).unwrap();
        let geo = G4aGeo {
            d,
            budget: AudioBudget::new(750, 750).unwrap(),
        };
        let p = geo.plan_bytes();
        // 22 weight kinds and 40 bounds per layer, 9 global weights
        assert_eq!(p.weights.len(), 12 * (22 + 40) + 9);
        for k in layer_kinds(&d) {
            assert!(p.weights.contains_key(&format!("A11_{k}")), "{k}");
        }
        assert_eq!(p.x_bytes, 1024 * 752 * 2);
        // a smaller clip's recipes never need a larger activation than the plan holds
        for rows in [8u64, 88, 280, 752] {
            for gb in geo.graphs(rows, &[]) {
                for (name, _dt, _dims, bytes) in gb.persistent_tensor_specs() {
                    if CHAIN_TENSORS.contains(&name.as_str()) || is_weight(&name) {
                        continue;
                    }
                    assert!(bytes <= p.acts[&name], "{name} at {rows} rows");
                }
            }
        }
        // the weights: about 0.59 GB for the E sizes
        let gb = p.weights_bytes() as f64 / 1e9;
        assert!(gb > 0.5 && gb < 0.8, "{gb} GB");
    }

    #[test]
    fn the_raw_form_plans_one_recipe_and_no_chain() {
        let cfg = r#"{"text_config":{"hidden_size":3840},"audio_config":{"model_type":"gemma4_unified_audio","audio_embed_dim":640,"audio_samples_per_token":640,"output_proj_dims":640}}"#;
        let geo = G4aGeo {
            d: G4aDims::raw_from_config_json(cfg, None).unwrap(),
            budget: AudioBudget::new_raw(750).unwrap(),
        };
        let p = geo.plan_bytes();
        assert_eq!(p.x_bytes, 0);
        assert_eq!(p.weights.keys().cloned().collect::<Vec<_>>(), vec!["A_raw_one".to_string(), "A_rawproj_W".to_string()]);
        assert_eq!(p.acts["a_raw"], 640 * RAW_ROWS * 2);
        // the plan's activation bytes are the buffers the load takes: the activations and two
        // empty chain buffers of one arena step each
        let acts = p.acts.values().fold(0, |t, &b| g4v_add_part(t, b));
        assert_eq!(p.act_bytes(), g4v_add_part(g4v_add_part(acts, 0), 0));
    }
}

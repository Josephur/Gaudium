//! Host-CPU Muse Glimmer vision tower (ViT-G/14, 50 layers) and perception adapter.
//!
//! Mirrors `modeling_muse_glimmer.py` exactly:
//! - patch embed `Linear(1176 -> 1536)` (rows laid out temporal, channel, y, x) plus a
//!   bilinearly resampled 32x32 position table read at swapped `(w, h)` coordinates,
//! - `ln_pre`, window reordering (448 px windows), axial 2D RoPE (theta 10000, positions
//!   offset by 1 and swapped), 50 pre-LN encoder layers (windowed except layers
//!   3, 7, ..., 47, 49), `ln_post`, 2x2 pixel-shuffle merge to 6144,
//! - adapter `fc1 -> GELU -> fc2 -> GELU` (4096), projection to 6656, weightless RMSNorm.
//!
//! Encoded rows replace the `<|patch|>` / `<|video|>` token embeddings in the Direct
//! engine's residual stream (masked-scatter equivalence). Still images and each temporal
//! patch of a video are encoded as independent `(1, grid_h, grid_w)` tower inputs, which
//! is exactly the HF packing because attention segments never cross a frame.

use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::model_spec::ModelSpec;
use crate::safetensors::SafetensorsStore;
use crate::vision::preprocess::{PreparedImage, RgbImage};
use crate::vision::{ImageProcessor, VideoSpec, VisionSpec};
use std::path::Path;

pub const V_HIDDEN: usize = 1536;
pub const V_HEADS: usize = 16;
pub const V_HEAD_DIM: usize = V_HIDDEN / V_HEADS; // 96
pub const V_INTER: usize = 8960;
pub const V_LAYERS: usize = 50;
pub const PATCH: usize = 14;
pub const TEMPORAL: usize = 2;
pub const MERGE: usize = 2;
pub const PATCH_ROW: usize = TEMPORAL * 3 * PATCH * PATCH; // 1176
pub const POS_SIDE: usize = 32;
pub const OUT_HIDDEN: usize = 6144;
pub const PROJ_HIDDEN: usize = 4096;
pub const TEXT_HIDDEN: usize = 6656;
const EPS: f32 = 1e-5;
const MAX_IMAGE_TOKENS: usize = 4096;

/// The shared `VisionSpec` view of the Glimmer tower (image/video plumbing in
/// `crate::vision` is generic over this).
pub fn vision_spec(spec: &ModelSpec) -> Option<VisionSpec> {
    let mg = spec.muse_glimmer.as_ref()?;
    let v = mg.vision.as_ref()?;
    Some(VisionSpec {
        processor: ImageProcessor::Glimmer,
        image_block: "<|patch|>".to_string(),
        image_text: "<|image_start|><|patch|><|image_end|>".to_string(),
        rescale: 1.0 / 255.0,
        depth: v.num_hidden_layers,
        hidden: v.hidden_size,
        n_heads: v.num_attention_heads,
        intermediate: v.intermediate_size,
        in_channels: 3,
        patch: v.patch_size,
        temporal: v.patch_temporal,
        merge: v.merge_size,
        out_hidden: spec.hidden,
        n_pos: v.pos_emb_height * v.pos_emb_width,
        gelu_tanh: false,
        gelu_bf16: false,
        image_token_id: mg.image_token_id,
        video_token_id: mg.video_token_id,
        vision_start_id: 200_080,
        vision_end_id: 200_081,
        mrope_section: [0; 3],
        min_pixels: 28 * 28,
        max_pixels: (MAX_IMAGE_TOKENS * 28 * 28) as u64,
        image_mean: [0.5; 3],
        image_std: [0.5; 3],
        video: Some(VideoSpec {
            min_pixels: 28 * 28,
            max_pixels: 600 * 256 * 28 * 28,
            fps: 2.0,
            min_frames: 2,
            max_frames: 600,
        }),
    })
}

/// HF `smart_resize` for Glimmer: integer grid of `patch*merge` cells closest to the
/// source aspect with at most as many cells as `max_pixels` holds (the processor's own maximum,
/// or less for a smaller tower). Returns pixel `(height, width)`.
// TODO(rusty-bends-overhaul): height * width <= max(max_pixels, one cell) for every image.
pub fn glimmer_target_size(
    width: usize,
    height: usize,
    max_pixels: u64,
) -> Result<(usize, usize), String> {
    glimmer_target_size_capped(width, height, max_image_tokens(max_pixels))
}

/// Merged tokens an image of `max_pixels` pixels may take.
pub fn max_image_tokens(max_pixels: u64) -> usize {
    let cell = (PATCH * MERGE) as u64;
    (max_pixels / (cell * cell)).clamp(1, MAX_IMAGE_TOKENS as u64) as usize
}

/// `glimmer_target_size` with an explicit merged-token cap (256 per video frame).
pub fn glimmer_target_size_capped(
    width: usize,
    height: usize,
    max_tokens: usize,
) -> Result<(usize, usize), String> {
    if width == 0 || height == 0 {
        return Err("image has zero size".into());
    }
    let cell = (PATCH * MERGE) as f64;
    let (h, w) = (height as f64, width as f64);
    let mut ih = h / cell;
    let mut iw = w / cell;
    let ratio = if ih > 0.0 { iw / ih } else { 1.0 };
    if ih * iw > max_tokens as f64 {
        ih = (max_tokens as f64 / ratio).sqrt();
        iw = ih * ratio;
    }
    let mut cands: Vec<(i64, i64)> = Vec::new();
    for ph in [ih.floor() as i64, ih.ceil() as i64] {
        for pw in [iw.floor() as i64, iw.ceil() as i64] {
            if !cands.contains(&(ph, pw)) {
                cands.push((ph, pw));
            }
        }
    }
    let ok: Vec<(i64, i64)> = cands
        .iter()
        .copied()
        .filter(|&(ph, pw)| ph >= 1 && pw >= 1 && ph * pw <= max_tokens as i64)
        .collect();
    let (ph, pw) = if ok.is_empty() {
        (ih.round() as i64, iw.round() as i64)
    } else {
        *ok.iter()
            .min_by(|a, b| {
                let ka = (a.0 as f64 / a.1 as f64 - h / w).abs();
                let kb = (b.0 as f64 / b.1 as f64 - h / w).abs();
                ka.partial_cmp(&kb).unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap()
    };
    // a very long image has a one-cell side: its other side ends at the cap
    let max = max_tokens.max(1) as i64;
    let (ph, pw) = (ph.clamp(1, max), pw.clamp(1, max));
    let (ph, pw) = if ph >= pw {
        (ph.min(max / pw), pw)
    } else {
        (ph, pw.min(max / ph))
    };
    let cell = PATCH * MERGE;
    Ok((ph as usize * cell, pw as usize * cell))
}

/// Normalised f32 patch rows of one temporal group from its resized RGB frames
/// (`TEMPORAL` frames of `rw x rh`): raster patch order, row layout (t, c, y, x),
/// values `(byte/255 - 0.5) / 0.5`. This is the HF processor's `pixel_values`.
pub fn glimmer_rows_f32(frames: &[&[u8]], rw: usize, rh: usize) -> Vec<f32> {
    let (gh, gw) = (rh / PATCH, rw / PATCH);
    let mut out = Vec::with_capacity(gh * gw * PATCH_ROW);
    for gy in 0..gh {
        for gx in 0..gw {
            for frame in frames {
                for c in 0..3 {
                    for py in 0..PATCH {
                        let row = ((gy * PATCH + py) * rw + gx * PATCH) * 3 + c;
                        for px in 0..PATCH {
                            out.push(frame[row + px * 3] as f32 * (2.0 / 255.0) - 1.0);
                        }
                    }
                }
            }
        }
    }
    out
}

/// BF16 patch rows (the shared `PreparedImage` form) for one resized temporal group.
pub fn glimmer_prepare(
    frames: &[&[u8]],
    rw: usize,
    rh: usize,
    src: (usize, usize),
) -> PreparedImage {
    let pixels: Vec<u16> = glimmer_rows_f32(frames, rw, rh)
        .iter()
        .map(|&v| f32_to_bf16_rne(v))
        .collect();
    PreparedImage {
        src_width: src.0,
        src_height: src.1,
        width: rw,
        height: rh,
        grid_h: rh / PATCH,
        grid_w: rw / PATCH,
        row_len: PATCH_ROW,
        merge: MERGE,
        pixels,
    }
}

/// One still image, resized per the Glimmer processor and patchified (the single
/// frame repeated over the temporal slots, as the HF processor expands it).
pub fn glimmer_prepare_image(img: &RgbImage, max_pixels: u64) -> Result<PreparedImage, String> {
    let (rh, rw) = glimmer_target_size(img.width, img.height, max_pixels)?;
    let resized = crate::vision::preprocess::resize_rgb(&img.data, img.width, img.height, rw, rh);
    let frames: Vec<&[u8]> = vec![resized.as_slice(); TEMPORAL];
    Ok(glimmer_prepare(&frames, rw, rh, (img.width, img.height)))
}

// ---------------------------------------------------------------------------
// Weights and GEMM
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SendMutPtr(*mut f32);
unsafe impl Send for SendMutPtr {}
unsafe impl Sync for SendMutPtr {}

/// A linear layer stored transposed (`[in][out]` f32) for axpy-style GEMMs.
struct Linear {
    wt: Vec<f32>,
    bias: Option<Vec<f32>>,
    in_dim: usize,
    out_dim: usize,
}

impl Linear {
    fn load(store: &SafetensorsStore, name: &str, bias: bool) -> Result<Self, String> {
        let w = tensor_f32(store, &format!("{name}.weight"))?;
        let (out_dim, in_dim) = shape2(store, &format!("{name}.weight"))?;
        let mut wt = vec![0f32; in_dim * out_dim];
        for o in 0..out_dim {
            for i in 0..in_dim {
                wt[i * out_dim + o] = w[o * in_dim + i];
            }
        }
        let bias = if bias {
            Some(tensor_f32(store, &format!("{name}.bias"))?)
        } else {
            None
        };
        Ok(Self { wt, bias, in_dim, out_dim })
    }
}

fn shape2(store: &SafetensorsStore, name: &str) -> Result<(usize, usize), String> {
    let meta = store.get(name).map_err(|e| e.to_string())?;
    if meta.shape.len() != 2 {
        return Err(format!("vision weight {name} is not a matrix"));
    }
    Ok((meta.shape[0] as usize, meta.shape[1] as usize))
}

fn tensor_f32(store: &SafetensorsStore, name: &str) -> Result<Vec<f32>, String> {
    let meta = store.get(name).map_err(|e| e.to_string())?;
    let bytes = store
        .tensor_bytes(name)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("vision weight {name} missing"))?;
    match meta.dtype.as_str() {
        "BF16" => Ok(bytes
            .chunks_exact(2)
            .map(|p| bf16_to_f32(u16::from_le_bytes([p[0], p[1]])))
            .collect()),
        "F32" => Ok(bytes
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]]))
            .collect()),
        other => Err(format!("vision weight {name} has dtype {other}")),
    }
}

/// `y[m][out] = x[m][in] @ w + bias`, parallel over row blocks.
fn gemm(x: &[f32], w: &Linear, y: &mut [f32], rows: usize) {
    assert_eq!(x.len(), rows * w.in_dim);
    assert_eq!(y.len(), rows * w.out_dim);
    let threads = std::thread::available_parallelism().map_or(1, |p| p.get());
    let block = rows.div_ceil(threads.max(1)).max(1);
    let wt = &w.wt;
    let (in_dim, out_dim) = (w.in_dim, w.out_dim);
    std::thread::scope(|sc| {
        let mut rest = y;
        let mut m0 = 0usize;
        while m0 < rows {
            let mc = block.min(rows - m0);
            let (chunk, tail) = rest.split_at_mut(mc * out_dim);
            rest = tail;
            let xm = &x[m0 * in_dim..(m0 + mc) * in_dim];
            sc.spawn(move || {
                for m in 0..mc {
                    let xr = &xm[m * in_dim..(m + 1) * in_dim];
                    let yr = &mut chunk[m * out_dim..(m + 1) * out_dim];
                    if let Some(b) = &w.bias {
                        yr.copy_from_slice(b);
                    } else {
                        yr.fill(0.0);
                    }
                    for k in 0..in_dim {
                        let xv = xr[k];
                        if xv != 0.0 {
                            let wr = &wt[k * out_dim..(k + 1) * out_dim];
                            for n in 0..out_dim {
                                yr[n] += xv * wr[n];
                            }
                        }
                    }
                }
            });
            m0 += mc;
        }
    });
}

fn layernorm(x: &mut [f32], rows: usize, dim: usize, w: &[f32], b: &[f32], eps: f32) {
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let mean = row.iter().sum::<f32>() / dim as f32;
        let var = row.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for c in 0..dim {
            row[c] = (row[c] - mean) * inv * w[c] + b[c];
        }
    }
}

fn rmsnorm_weightless(x: &mut [f32], rows: usize, dim: usize, eps: f32) {
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let ms = row.iter().map(|&v| v * v).sum::<f32>() / dim as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
}

/// Abramowitz & Stegun 7.1.26 erf (max error < 1.5e-7), as in the Qwen host tower.
fn erf(x: f32) -> f32 {
    let x = x as f64;
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let poly = t
        * (0.254_829_592
            + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    (sign * (1.0 - poly * (-x * x).exp())) as f32
}

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

// ---------------------------------------------------------------------------
// Grid index helpers (ports of `transformers/vision_utils.py`)
// ---------------------------------------------------------------------------

/// Bilinear taps/weights of one axis: half-pixel centres, zero padding
/// (`grid_sample(align_corners=False, padding_mode="zeros")`).
fn axis_taps(index: usize, size: usize, side: usize) -> ([usize; 2], [f32; 2]) {
    let src = (index as f32 + 0.5) * side as f32 / size as f32 - 0.5;
    let floor = src.floor();
    let base = floor as i64;
    let mut taps = [0usize; 2];
    let mut weights = [0f32; 2];
    for (j, off) in [0i64, 1].iter().enumerate() {
        let raw = base + off;
        taps[j] = raw.clamp(0, side as i64 - 1) as usize;
        let d = (src - floor - *off as f32).abs();
        let mut w = (1.0 - d).max(0.0);
        if raw < 0 || raw > side as i64 - 1 {
            w = 0.0;
        }
        weights[j] = w;
    }
    (taps, weights)
}

/// Resampled position embedding of every patch, following the HF swap: the
/// helper is called with `(t, w, h)`, so patch `idx` reads axis coordinates
/// `(idx / grid_h, idx % grid_h)` against axis lengths `(grid_w, grid_h)`.
fn position_embeds(table: &[f32], grid_h: usize, grid_w: usize) -> Vec<f32> {
    let n = grid_h * grid_w;
    let mut out = vec![0f32; n * V_HIDDEN];
    for idx in 0..n {
        let (r, c) = (idx / grid_h, idx % grid_h);
        let (ht, hw) = axis_taps(r, grid_w, POS_SIDE);
        let (wt, ww) = axis_taps(c, grid_h, POS_SIDE);
        for a in 0..2 {
            for b in 0..2 {
                let wgt = hw[a] * ww[b];
                if wgt == 0.0 {
                    continue;
                }
                let src = &table[(ht[a] * POS_SIDE + wt[b]) * V_HIDDEN..][..V_HIDDEN];
                let dst = &mut out[idx * V_HIDDEN..][..V_HIDDEN];
                for k in 0..V_HIDDEN {
                    dst[k] += wgt * src[k];
                }
            }
        }
    }
    out
}

/// Window reorder for one frame: returns the patch order and per-window segment
/// lengths (`get_vision_window_index` with merge 1, 448 px windows = 32 patches).
fn window_index(grid_h: usize, grid_w: usize) -> (Vec<usize>, Vec<usize>) {
    let win = 32usize;
    let num_h = grid_h.div_ceil(win);
    let num_w = grid_w.div_ceil(win);
    let mut order = Vec::with_capacity(grid_h * grid_w);
    let mut seqlens = Vec::new();
    for wh in 0..num_h {
        for ww in 0..num_w {
            let mut len = 0usize;
            for r in 0..win {
                for c in 0..win {
                    let (gr, gc) = (wh * win + r, ww * win + c);
                    if gr < grid_h && gc < grid_w {
                        order.push(gr * grid_w + gc);
                        len += 1;
                    }
                }
            }
            if len > 0 {
                seqlens.push(len);
            }
        }
    }
    (order, seqlens)
}

/// Axial-RoPE (cos, sin) per patch in raster order: position `(w+1, h+1)`,
/// frequencies `theta^(-2i/48)`, layout `[p0, p1, p0, p1]` over the head dim.
fn rope_tables(grid_h: usize, grid_w: usize) -> (Vec<f32>, Vec<f32>) {
    let half = V_HEAD_DIM / 2; // 48
    let quarter = half / 2; // 24
    let mut inv = vec![0f32; quarter];
    for i in 0..quarter {
        inv[i] = (10000f32).powf(-((2 * i) as f32) / half as f32);
    }
    let n = grid_h * grid_w;
    let mut cos = vec![0f32; n * V_HEAD_DIM];
    let mut sin = vec![0f32; n * V_HEAD_DIM];
    for idx in 0..n {
        let (h, w) = (idx / grid_w, idx % grid_w);
        let (p0, p1) = ((w + 1) as f32, (h + 1) as f32);
        for half_i in 0..2 {
            for i in 0..quarter {
                let a0 = p0 * inv[i];
                let a1 = p1 * inv[i];
                let d = half_i * half + i;
                cos[idx * V_HEAD_DIM + d] = a0.cos();
                sin[idx * V_HEAD_DIM + d] = a0.sin();
                let d1 = half_i * half + quarter + i;
                cos[idx * V_HEAD_DIM + d1] = a1.cos();
                sin[idx * V_HEAD_DIM + d1] = a1.sin();
            }
        }
    }
    (cos, sin)
}

/// Apply axial RoPE to `q`/`k` rows (`[rows][heads][head_dim]`, rotate_half).
fn apply_rope(x: &mut [f32], rows: usize, cos: &[f32], sin: &[f32], order: &[usize]) {
    let half = V_HEAD_DIM / 2;
    for r in 0..rows {
        let src = order[r];
        for head in 0..V_HEADS {
            let base = (r * V_HEADS + head) * V_HEAD_DIM;
            let cbase = src * V_HEAD_DIM;
            let mut orig = [0f32; V_HEAD_DIM];
            orig.copy_from_slice(&x[base..base + V_HEAD_DIM]);
            for d in 0..V_HEAD_DIM {
                let rot = if d < half {
                    -orig[d + half]
                } else {
                    orig[d - half]
                };
                x[base + d] = orig[d] * cos[cbase + d] + rot * sin[cbase + d];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tower
// ---------------------------------------------------------------------------

struct Layer {
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    q: Linear,
    k: Linear,
    v: Linear,
    proj: Linear,
    fc1: Linear,
    fc2: Linear,
    full: bool,
}

/// The loaded Glimmer vision tower + adapter (host f32 weights, ~7.4 GiB).
pub struct GlimmerVision {
    patch: Linear,
    pos_table: Vec<f32>,
    ln_pre_w: Vec<f32>,
    ln_pre_b: Vec<f32>,
    ln_post_w: Vec<f32>,
    ln_post_b: Vec<f32>,
    layers: Vec<Layer>,
    adapter_fc1: Linear,
    adapter_fc2: Linear,
    projection: Linear,
}

impl GlimmerVision {
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        let store = SafetensorsStore::open(model_dir).map_err(|e| e.to_string())?;
        let t = "model.vision_tower";
        let mut layers = Vec::with_capacity(V_LAYERS);
        for i in 0..V_LAYERS {
            let p = format!("{t}.layers.{i}");
            layers.push(Layer {
                norm1_w: tensor_f32(&store, &format!("{p}.norm1.weight"))?,
                norm1_b: tensor_f32(&store, &format!("{p}.norm1.bias"))?,
                norm2_w: tensor_f32(&store, &format!("{p}.norm2.weight"))?,
                norm2_b: tensor_f32(&store, &format!("{p}.norm2.bias"))?,
                q: Linear::load(&store, &format!("{p}.attn.q_proj"), true)?,
                k: Linear::load(&store, &format!("{p}.attn.k_proj"), true)?,
                v: Linear::load(&store, &format!("{p}.attn.v_proj"), true)?,
                proj: Linear::load(&store, &format!("{p}.attn.proj"), true)?,
                fc1: Linear::load(&store, &format!("{p}.mlp.fc1"), true)?,
                fc2: Linear::load(&store, &format!("{p}.mlp.fc2"), true)?,
                full: i % 4 == 3 || i == V_LAYERS - 1,
            });
        }
        Ok(Self {
            patch: Linear::load(&store, &format!("{t}.patch_embedder.patch_embedding"), false)?,
            pos_table: tensor_f32(&store, &format!("{t}.patch_embedder.position_embedding_table.weight"))?,
            ln_pre_w: tensor_f32(&store, &format!("{t}.ln_pre.weight"))?,
            ln_pre_b: tensor_f32(&store, &format!("{t}.ln_pre.bias"))?,
            ln_post_w: tensor_f32(&store, &format!("{t}.ln_post.weight"))?,
            ln_post_b: tensor_f32(&store, &format!("{t}.ln_post.bias"))?,
            layers,
            adapter_fc1: Linear::load(&store, "model.vision_adapter.fc1", false)?,
            adapter_fc2: Linear::load(&store, "model.vision_adapter.fc2", false)?,
            projection: Linear::load(&store, "model.vision_projection", false)?,
        })
    }

    /// Encode one tower input (a still image or one video temporal patch) into
    /// BF16 decoder embedding rows `[n_tokens][6656]`.
    // TODO(rusty-bends-overhaul): prove encoded row count equals grid_tokens(grid_h, grid_w, 2).
    pub fn encode(&self, img: &PreparedImage) -> Result<Vec<u16>, String> {
        if img.row_len != PATCH_ROW || img.pixels.len() != img.n_patches() * PATCH_ROW {
            return Err("prepared image does not match the Muse Glimmer patch layout".into());
        }
        let (gh, gw) = (img.grid_h, img.grid_w);
        if gh % 2 != 0 || gw % 2 != 0 || gh == 0 || gw == 0 {
            return Err("Muse Glimmer patch grid must be even and non-empty".into());
        }
        let n = gh * gw;
        let rows: Vec<f32> = img
            .pixels
            .iter()
            .map(|&b| bf16_to_f32(b))
            .collect();
        let mut x = vec![0f32; n * V_HIDDEN];
        gemm(&rows, &self.patch, &mut x, n);
        let pos = position_embeds(&self.pos_table, gh, gw);
        for i in 0..n * V_HIDDEN {
            x[i] += pos[i];
        }
        layernorm(&mut x, n, V_HIDDEN, &self.ln_pre_w, &self.ln_pre_b, EPS);

        let (order, window_lens) = window_index(gh, gw);
        let mut xr = vec![0f32; n * V_HIDDEN];
        for (dst, &src) in order.iter().enumerate() {
            xr[dst * V_HIDDEN..(dst + 1) * V_HIDDEN]
                .copy_from_slice(&x[src * V_HIDDEN..(src + 1) * V_HIDDEN]);
        }
        let (cos, sin) = rope_tables(gh, gw);
        let full_lens = vec![n];
        for layer in &self.layers {
            self.layer(layer, &mut xr, n, if layer.full { &full_lens } else { &window_lens }, &order, &cos, &sin);
        }
        // Undo the window reorder.
        let mut back = vec![0f32; n * V_HIDDEN];
        for (dst, &src) in order.iter().enumerate() {
            back[src * V_HIDDEN..(src + 1) * V_HIDDEN]
                .copy_from_slice(&xr[dst * V_HIDDEN..(dst + 1) * V_HIDDEN]);
        }
        layernorm(&mut back, n, V_HIDDEN, &self.ln_post_w, &self.ln_post_b, EPS);

        // Pixel-shuffle merge: token (bh, bw) = 4 patches x 1536 channels.
        // Pixel-shuffle merge: channel-major (`view(-1, 4, dim).permute(0, 2, 1)`),
        // so merged[token, c * 4 + j] is patch j's channel c of the 2x2 block.
        let tokens = n / (MERGE * MERGE);
        let mut merged = vec![0f32; tokens * OUT_HIDDEN];
        let mut tok = 0usize;
        for bh in 0..gh / MERGE {
            for bw in 0..gw / MERGE {
                for (j, (mh, mw)) in [(0, 0), (0, 1), (1, 0), (1, 1)].iter().enumerate() {
                    let p = (bh * MERGE + mh) * gw + bw * MERGE + mw;
                    for c in 0..V_HIDDEN {
                        merged[tok * OUT_HIDDEN + c * 4 + j] = back[p * V_HIDDEN + c];
                    }
                }
                tok += 1;
            }
        }
        let mut a = vec![0f32; tokens * PROJ_HIDDEN];
        gemm(&merged, &self.adapter_fc1, &mut a, tokens);
        for v in a.iter_mut() {
            *v = gelu(*v);
        }
        let mut b = vec![0f32; tokens * PROJ_HIDDEN];
        gemm(&a, &self.adapter_fc2, &mut b, tokens);
        for v in b.iter_mut() {
            *v = gelu(*v);
        }
        let mut out = vec![0f32; tokens * TEXT_HIDDEN];
        gemm(&b, &self.projection, &mut out, tokens);
        rmsnorm_weightless(&mut out, tokens, TEXT_HIDDEN, EPS);
        Ok(out.iter().map(|&v| f32_to_bf16_rne(v)).collect())
    }

    fn layer(
        &self,
        layer: &Layer,
        x: &mut [f32],
        rows: usize,
        seqlens: &[usize],
        order: &[usize],
        cos: &[f32],
        sin: &[f32],
    ) {
        let mut h = x.to_vec();
        layernorm(&mut h, rows, V_HIDDEN, &layer.norm1_w, &layer.norm1_b, EPS);
        let mut q = vec![0f32; rows * V_HIDDEN];
        let mut k = vec![0f32; rows * V_HIDDEN];
        let mut v = vec![0f32; rows * V_HIDDEN];
        gemm(&h, &layer.q, &mut q, rows);
        gemm(&h, &layer.k, &mut k, rows);
        gemm(&h, &layer.v, &mut v, rows);
        apply_rope(&mut q, rows, cos, sin, order);
        apply_rope(&mut k, rows, cos, sin, order);
        let attn = attention(&q, &k, &v, rows, seqlens);
        let mut o = vec![0f32; rows * V_HIDDEN];
        gemm(&attn, &layer.proj, &mut o, rows);
        for i in 0..rows * V_HIDDEN {
            x[i] += o[i];
        }
        let mut h2 = x.to_vec();
        layernorm(&mut h2, rows, V_HIDDEN, &layer.norm2_w, &layer.norm2_b, EPS);
        let mut m = vec![0f32; rows * V_INTER];
        gemm(&h2, &layer.fc1, &mut m, rows);
        for val in m.iter_mut() {
            *val = gelu(*val);
        }
        let mut mo = vec![0f32; rows * V_HIDDEN];
        gemm(&m, &layer.fc2, &mut mo, rows);
        for i in 0..rows * V_HIDDEN {
            x[i] += mo[i];
        }
    }
}

/// Non-causal multi-head attention over consecutive segments (f32, row-blocked
/// softmax so a 16384-patch frame never materialises a full score matrix).
fn attention(q: &[f32], k: &[f32], v: &[f32], rows: usize, seqlens: &[usize]) -> Vec<f32> {
    // Parallel over (segment, head) tasks; each writes disjoint output rows.
    let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
    let mut start = 0usize;
    for &len in seqlens {
        for head in 0..V_HEADS {
            tasks.push((start, len, head));
        }
        start += len;
    }
    let out = vec![0f32; rows * V_HIDDEN];
    let next = std::sync::atomic::AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(1, |p| p.get());
    let out_ptr = SendMutPtr(out.as_ptr() as *mut f32);
    let tasks = &tasks;
    std::thread::scope(|sc| {
        for _ in 0..threads.min(tasks.len()).max(1) {
            let next = &next;
            let out_ptr = out_ptr;
            sc.spawn(move || loop {
                let ti = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(&(start, len, head)) = tasks.get(ti) else { break };
                attention_task(q, k, v, start, len, head, out_ptr);
            });
        }
    });
    out
}

/// One (segment, head) attention task writing into `out` (disjoint rows).
#[allow(clippy::too_many_arguments)]
fn attention_task(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    start: usize,
    len: usize,
    head: usize,
    out: SendMutPtr,
) {
    let out = unsafe { std::slice::from_raw_parts_mut(out.0, (start + len) * V_HIDDEN) };
    let scale = (V_HEAD_DIM as f32).sqrt().recip();
    let end = start + len;
    {
        let mut r0 = start;
        while r0 < end {
                let r1 = (r0 + 256).min(end);
                let nr = r1 - r0;
                let mut scores = vec![0f32; nr * len];
                for (ri, r) in (r0..r1).enumerate() {
                    let qb = (r * V_HEADS + head) * V_HEAD_DIM;
                    for c in 0..len {
                        let kb = ((start + c) * V_HEADS + head) * V_HEAD_DIM;
                        let mut s = 0f32;
                        for d in 0..V_HEAD_DIM {
                            s += q[qb + d] * k[kb + d];
                        }
                        scores[ri * len + c] = s * scale;
                    }
                }
                for ri in 0..nr {
                    let row = &mut scores[ri * len..(ri + 1) * len];
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut sum = 0f32;
                    for val in row.iter_mut() {
                        *val = (*val - max).exp();
                        sum += *val;
                    }
                    let inv = 1.0 / sum;
                    for val in row.iter_mut() {
                        *val *= inv;
                    }
                }
                for (ri, r) in (r0..r1).enumerate() {
                    let ob = (r * V_HEADS + head) * V_HEAD_DIM;
                    for c in 0..len {
                        let p = scores[ri * len + c];
                        if p == 0.0 {
                            continue;
                        }
                        let vb = ((start + c) * V_HEADS + head) * V_HEAD_DIM;
                        for d in 0..V_HEAD_DIM {
                            out[ob + d] += p * v[vb + d];
                        }
                    }
                }
                r0 = r1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn axis_taps_match_half_pixel_bilinear() {
        // size == side: identity mapping, tap (i, i+1) weights (0.5, 0.5) at edges of centres.
        let (taps, w) = axis_taps(0, 32, 32);
        assert_eq!(taps, [0, 1]);
        assert!((w[0] - 1.0).abs() < 1e-6 && w[1] == 0.0);
        let (taps, w) = axis_taps(5, 64, 32);
        assert_eq!(taps, [2, 3]);
        assert!((w[0] - 0.75).abs() < 1e-6 && (w[1] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn window_index_is_a_permutation_with_32_patch_windows() {
        let (order, lens) = window_index(48, 80);
        let mut seen = order.clone();
        seen.sort_unstable();
        assert_eq!(seen, (0..48 * 80).collect::<Vec<_>>());
        assert_eq!(lens.iter().sum::<usize>(), 48 * 80);
        assert!(lens.iter().all(|&l| l <= 32 * 32));
    }

    /// Full-tower check against an HF CPU reference dump (`ref/gen_vision_ref.py`).
    /// Needs `GAUDIUM_MG_MODEL`, `GAUDIUM_MG_TEST_IMAGE` (PPM) and `GAUDIUM_MG_VISION_REF`.
    #[test]
    #[ignore]
    fn encoder_matches_hf_reference() {
        let model = std::env::var("GAUDIUM_MG_MODEL").unwrap();
        let ppm = std::env::var("GAUDIUM_MG_TEST_IMAGE").unwrap();
        let ref_path = std::env::var("GAUDIUM_MG_VISION_REF").unwrap();
        let vision = GlimmerVision::load(Path::new(&model)).unwrap();
        let img = RgbImage::load_ppm(Path::new(&ppm)).unwrap();
        let prepared = glimmer_prepare_image(&img, u64::MAX).unwrap();
        let out = vision.encode(&prepared).unwrap();
        let ref_bytes = std::fs::read(ref_path).unwrap();
        let expected: Vec<f32> = ref_bytes
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]]))
            .collect();
        assert_eq!(out.len() * 1, expected.len(), "row count mismatch");
        let (mut dot, mut na, mut nb, mut max_abs) = (0f64, 0f64, 0f64, 0f32);
        for (i, &bits) in out.iter().enumerate() {
            let a = bf16_to_f32(bits) as f64;
            let b = expected[i] as f64;
            dot += a * b;
            na += a * a;
            nb += b * b;
            max_abs = max_abs.max((a - b).abs() as f32);
        }
        let cos = dot / (na.sqrt() * nb.sqrt());
        eprintln!("vision vs HF: cos={cos:.7} max_abs={max_abs:.4} rows={}", out.len() / TEXT_HIDDEN);
        assert!(cos > 0.99, "cos {cos}");
    }

    fn read_npy_f32(path: &str) -> Vec<f32> {
        let b = std::fs::read(path).unwrap();
        assert_eq!(&b[0..6], b"\x93NUMPY");
        let hlen = u16::from_le_bytes([b[8], b[9]]) as usize;
        b[10 + hlen..]
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]]))
            .collect()
    }

    fn cos_of(a: &[f32], b: &[f32]) -> f64 {
        let (mut d, mut x, mut y) = (0f64, 0f64, 0f64);
        for (u, v) in a.iter().zip(b) {
            d += *u as f64 * *v as f64;
            x += (*u as f64).powi(2);
            y += (*v as f64).powi(2);
        }
        d / (x.sqrt() * y.sqrt())
    }

    /// Stage-by-stage tower check against `ref/gen_vision_stages.py` dumps.
    #[test]
    #[ignore]
    fn encoder_stages_match_hf() {
        let model = std::env::var("GAUDIUM_MG_MODEL").unwrap();
        let ppm = std::env::var("GAUDIUM_MG_TEST_IMAGE").unwrap();
        let prefix = std::env::var("GAUDIUM_MG_STAGE_PREFIX").unwrap();
        let vision = GlimmerVision::load(Path::new(&model)).unwrap();
        let img = RgbImage::load_ppm(Path::new(&ppm)).unwrap();
        let prepared = glimmer_prepare_image(&img, u64::MAX).unwrap();
        let (gh, gw) = (prepared.grid_h, prepared.grid_w);
        let n = gh * gw;
        let rows: Vec<f32> = prepared.pixels.iter().map(|&b| bf16_to_f32(b)).collect();
        let href_rows = read_npy_f32(&format!("{prefix}_rows.npy"));
        eprintln!("rows cos={:.6}", cos_of(&rows, &href_rows));
        let mut x = vec![0f32; n * V_HIDDEN];
        gemm(&rows, &vision.patch, &mut x, n);
        let pos = position_embeds(&vision.pos_table, gh, gw);
        for i in 0..n * V_HIDDEN {
            x[i] += pos[i];
        }
        let href = read_npy_f32(&format!("{prefix}_patchpos.npy"));
        eprintln!("patchpos cos={:.6}", cos_of(&x, &href));
        layernorm(&mut x, n, V_HIDDEN, &vision.ln_pre_w, &vision.ln_pre_b, EPS);
        let href = read_npy_f32(&format!("{prefix}_lnpre.npy"));
        eprintln!("lnpre cos={:.6}", cos_of(&x, &href));
        let (order, window_lens) = window_index(gh, gw);
        let mut xr = vec![0f32; n * V_HIDDEN];
        for (dst, &src) in order.iter().enumerate() {
            xr[dst * V_HIDDEN..(dst + 1) * V_HIDDEN]
                .copy_from_slice(&x[src * V_HIDDEN..(src + 1) * V_HIDDEN]);
        }
        let (cos, sin) = rope_tables(gh, gw);
        let href_cos = read_npy_f32(&format!("{prefix}_cos.npy"));
        // HF cos rows are in window order; ours in raster order indexed by order[]
        let mut cos_w = vec![0f32; n * V_HEAD_DIM];
        for (dst, &src) in order.iter().enumerate() {
            cos_w[dst * V_HEAD_DIM..(dst + 1) * V_HEAD_DIM]
                .copy_from_slice(&cos[src * V_HEAD_DIM..(src + 1) * V_HEAD_DIM]);
        }
        eprintln!("cos cos={:.6}", cos_of(&cos_w, &href_cos));
        let full_lens = vec![n];
        for (i, layer) in vision.layers.iter().enumerate() {
            vision.layer(layer, &mut xr, n, if layer.full { &full_lens } else { &window_lens }, &order, &cos, &sin);
            if [0usize, 1, 3].contains(&i) {
                let href = read_npy_f32(&format!("{prefix}_layer{i}.npy"));
                eprintln!("layer{i} cos={:.6}", cos_of(&xr, &href));
            }
        }
        let mut back = vec![0f32; n * V_HIDDEN];
        for (dst, &src) in order.iter().enumerate() {
            back[src * V_HIDDEN..(src + 1) * V_HIDDEN]
                .copy_from_slice(&xr[dst * V_HIDDEN..(dst + 1) * V_HIDDEN]);
        }
        layernorm(&mut back, n, V_HIDDEN, &vision.ln_post_w, &vision.ln_post_b, EPS);
        let href = read_npy_f32(&format!("{prefix}_lnpost.npy"));
        eprintln!("lnpost cos={:.6}", cos_of(&back, &href));
        // Pixel-shuffle merge: channel-major (`view(-1, 4, dim).permute(0, 2, 1)`),
        // so merged[token, c * 4 + j] is patch j's channel c of the 2x2 block.
        let tokens = n / (MERGE * MERGE);
        let mut merged = vec![0f32; tokens * OUT_HIDDEN];
        let mut tok = 0usize;
        for bh in 0..gh / MERGE {
            for bw in 0..gw / MERGE {
                for (j, (mh, mw)) in [(0, 0), (0, 1), (1, 0), (1, 1)].iter().enumerate() {
                    let p = (bh * MERGE + mh) * gw + bw * MERGE + mw;
                    for c in 0..V_HIDDEN {
                        merged[tok * OUT_HIDDEN + c * 4 + j] = back[p * V_HIDDEN + c];
                    }
                }
                tok += 1;
            }
        }
        let href = read_npy_f32(&format!("{prefix}_shuffle.npy"));
        eprintln!("shuffle cos={:.6}", cos_of(&merged, &href));
    }

    #[test]
    fn glimmer_resize_caps_at_4096_tokens() {
        let (h, w) = glimmer_target_size(4000, 3000, u64::MAX).unwrap();
        assert_eq!(h % 28, 0);
        assert_eq!(w % 28, 0);
        assert!((h / 28) * (w / 28) <= 4096);
        let (h, w) = glimmer_target_size(448, 448, u64::MAX).unwrap();
        assert_eq!((h, w), (448, 448));
    }
}


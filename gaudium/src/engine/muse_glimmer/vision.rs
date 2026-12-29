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

use crate::engine::direct_vit::rows::{par_rows, wide};
use crate::hostmem::{HostMemory, Stage};
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::model_spec::ModelSpec;
use crate::safetensors::SafetensorsStore;
use crate::vision::preprocess::{PreparedImage, RgbImage};
use crate::vision::host_vit::{
    apply_gelu_inplace, gemm_bf16_linear, host_vision_threads, layer_norm_rows, tiled_attention,
    LayerNormWeights, PackedLinear,
};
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
const TOWER: &str = "model.vision_tower";
/// The dense steps behind the merge.
const ADAPTER: [&str; 3] = ["model.vision_adapter.fc1", "model.vision_adapter.fc2", "model.vision_projection"];
const MAX_IMAGE_TOKENS: usize = 4096;
/// Patches the MLP takes at a time.
const MLP_STRIP: usize = 1024;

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
        deepstack: vec![],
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
            spread: crate::vision::FrameSpread::ToLast,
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

/// The BF16 bytes of a linear layer, `weight [out][in]` and one bias per output (zeros for a layer
/// without one), with `[out, in]`.
fn linear_bytes(store: &SafetensorsStore, name: &str, bias: bool) -> Result<(Vec<u8>, Vec<u8>, [usize; 2]), String> {
    let bytes = |name: &str| -> Result<Vec<u8>, String> {
        let meta = store.get(name).map_err(|e| e.to_string())?;
        if meta.dtype.as_str() != "BF16" {
            return Err(format!("vision weight {name} has dtype {}, not BF16", meta.dtype.as_str()));
        }
        Ok(store
            .tensor_bytes(name)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("vision weight {name} missing"))?
            .to_vec())
    };
    let weight = format!("{name}.weight");
    let (out_dim, in_dim) = shape2(store, &weight)?;
    let w = bytes(&weight)?;
    let b = if bias { bytes(&format!("{name}.bias"))? } else { vec![0u8; out_dim * 2] };
    if w.len() != out_dim * in_dim * 2 || b.len() != out_dim * 2 {
        return Err(format!("vision weight {name} has the wrong size"));
    }
    Ok((w, b, [out_dim, in_dim]))
}

/// Loads a BF16 linear layer into the shared host kernel's packed form.
fn linear(store: &SafetensorsStore, name: &str, bias: bool) -> Result<PackedLinear, String> {
    let (w, b, [out_dim, in_dim]) = linear_bytes(store, name, bias)?;
    Ok(PackedLinear::from_bf16_bytes(&w, &b, out_dim, in_dim))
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

/// How one encode runs: its worker threads and the request's cancellation.
#[derive(Clone, Copy)]
struct Run<'a> {
    threads: usize,
    stop: &'a (dyn Fn() -> bool + Sync),
}

/// `x[rows][in] @ w + bias`.
fn gemm(x: &[f32], w: &PackedLinear, rows: usize, run: Run) -> Result<Vec<f32>, String> {
    assert_eq!(x.len(), rows * w.in_dim);
    let mut y = vec![0f32; rows * w.out_dim];
    gemm_bf16_linear(x, w, &mut y, rows, false, run.threads, run.stop)?;
    Ok(y)
}

fn layernorm(x: &[f32], ln: &LayerNormWeights, rows: usize, run: Run) -> Result<Vec<f32>, String> {
    let mut y = vec![0f32; x.len()];
    layer_norm_rows(x, &mut y, ln, rows, V_HIDDEN, run.threads, run.stop)?;
    Ok(y)
}

fn norm(store: &SafetensorsStore, name: &str) -> Result<LayerNormWeights, String> {
    let get = |part: &str| {
        let t = tensor_f32(store, &format!("{name}.{part}"))?;
        if t.len() == V_HIDDEN {
            Ok(t)
        } else {
            Err(format!("vision weight {name}.{part} has {} values", t.len()))
        }
    };
    Ok(LayerNormWeights { w: get("weight")?, b: get("bias")?, eps: EPS })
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
fn position_embeds(table: &[f32], grid_h: usize, grid_w: usize) -> Result<Vec<f32>, String> {
    let n = grid_h * grid_w;
    let mut out = vec![0f32; n * V_HIDDEN];
    par_rows(&mut out, V_HIDDEN, |idx, dst| {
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
                for k in 0..V_HIDDEN {
                    dst[k] += wgt * src[k];
                }
            }
        }
    })?;
    Ok(out)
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

/// `[rows][heads * head_dim]` as `[heads][rows][head_dim]`, the shared attention's layout, times
/// `scale` and turned by the axial RoPE (rotate_half) when tables are given. Row `r` sits at patch
/// `order[r]`.
fn to_heads(
    x: &[f32],
    rows: usize,
    rope: Option<(&[f32], &[f32], &[usize])>,
    scale: f32,
) -> Result<Vec<f32>, String> {
    let half = V_HEAD_DIM / 2;
    let mut out = vec![0f32; rows * V_HIDDEN];
    crate::threads::scope(|sc| {
        for (head, dst) in out.chunks_mut((rows * V_HEAD_DIM).max(1)).enumerate() {
            sc.spawn(move || {
                for (r, d) in dst.chunks_exact_mut(V_HEAD_DIM).enumerate() {
                    let s = &x[r * V_HIDDEN + head * V_HEAD_DIM..][..V_HEAD_DIM];
                    let Some((cos, sin, order)) = rope else {
                        d.copy_from_slice(s);
                        continue;
                    };
                    let at = order[r] * V_HEAD_DIM;
                    let (c, n) = (&cos[at..at + V_HEAD_DIM], &sin[at..at + V_HEAD_DIM]);
                    for i in 0..half {
                        d[i] = (s[i] * c[i] - s[i + half] * n[i]) * scale;
                        d[i + half] = (s[i + half] * c[i + half] + s[i] * n[i + half]) * scale;
                    }
                }
            });
        }
    })?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Tower
// ---------------------------------------------------------------------------

/// Whether a patch of layer `i` attends to its whole frame (otherwise to its window).
fn whole_frame(i: usize) -> bool {
    i % 4 == 3 || i == V_LAYERS - 1
}

/// What runs on the host for either tower: patch and position embedding, `ln_pre`, window order.
pub(super) struct Front {
    patch: PackedLinear,
    pos_table: Vec<f32>,
    ln_pre: LayerNormWeights,
}

impl Front {
    fn load(store: &SafetensorsStore) -> Result<Self, String> {
        Ok(Self {
            patch: linear(store, &format!("{TOWER}.patch_embedder.patch_embedding"), false)?,
            pos_table: tensor_f32(store, &format!("{TOWER}.patch_embedder.position_embedding_table.weight"))?,
            ln_pre: norm(store, &format!("{TOWER}.ln_pre"))?,
        })
    }

    pub(super) fn check(img: &PreparedImage) -> Result<(), String> {
        if img.row_len != PATCH_ROW || img.pixels.len() != img.n_patches() * PATCH_ROW {
            return Err("prepared image does not match the Muse Glimmer patch layout".into());
        }
        let (gh, gw) = (img.grid_h, img.grid_w);
        if gh % 2 != 0 || gw % 2 != 0 || gh == 0 || gw == 0 {
            return Err("Muse Glimmer patch grid must be even and non-empty".into());
        }
        Ok(())
    }

    /// The rows entering the first layer, in window order.
    fn rows(&self, img: &PreparedImage, order: &[usize], run: Run) -> Result<Vec<f32>, String> {
        let n = img.n_patches();
        let rows = wide(&img.pixels, PATCH_ROW)?;
        let mut x = gemm(&rows, &self.patch, n, run)?;
        for (x, p) in x.iter_mut().zip(position_embeds(&self.pos_table, img.grid_h, img.grid_w)?) {
            *x += p;
        }
        let x = layernorm(&x, &self.ln_pre, n, run)?;
        Ok(order.iter().flat_map(|&at| &x[at * V_HIDDEN..(at + 1) * V_HIDDEN]).copied().collect())
    }
}

/// Pixel-shuffle merge of rows in window order: channel-major (`view(-1, 4, dim).permute(0, 2, 1)`),
/// so `merged[token, c * 4 + j]` is patch `j`'s channel `c` of the 2x2 block.
fn merge_rows<T: Copy + Default>(x: &[T], order: &[usize], [gh, gw]: [usize; 2]) -> Vec<T> {
    let mut at = vec![0usize; order.len()];
    for (row, &patch) in order.iter().enumerate() {
        at[patch] = row;
    }
    let mut merged = vec![T::default(); order.len() * V_HIDDEN];
    for (tok, out) in merged.chunks_exact_mut(OUT_HIDDEN).enumerate() {
        let (bh, bw) = (tok / (gw / MERGE), tok % (gw / MERGE));
        debug_assert!(bh < gh / MERGE);
        for (j, (mh, mw)) in [(0, 0), (0, 1), (1, 0), (1, 1)].into_iter().enumerate() {
            let row = at[(bh * MERGE + mh) * gw + bw * MERGE + mw];
            for (c, &v) in x[row * V_HIDDEN..(row + 1) * V_HIDDEN].iter().enumerate() {
                out[c * 4 + j] = v;
            }
        }
    }
    merged
}

/// The decoder embedding rows of the projection's output: a weightless RMS norm, in BF16.
fn finish(mut out: Vec<f32>) -> Vec<u16> {
    let rows = out.len() / TEXT_HIDDEN;
    rmsnorm_weightless(&mut out, rows, TEXT_HIDDEN, EPS);
    out.iter().map(|&v| f32_to_bf16_rne(v)).collect()
}

struct Layer {
    norm1: LayerNormWeights,
    norm2: LayerNormWeights,
    q: PackedLinear,
    k: PackedLinear,
    v: PackedLinear,
    proj: PackedLinear,
    fc1: PackedLinear,
    fc2: PackedLinear,
    full: bool,
}

/// The loaded Glimmer vision tower + adapter (host BF16 weights, ~3.7 GiB, on the shared host-vision kernels).
pub struct GlimmerVision {
    front: Front,
    ln_post: LayerNormWeights,
    layers: Vec<Layer>,
    adapter_fc1: PackedLinear,
    adapter_fc2: PackedLinear,
    projection: PackedLinear,
}

impl GlimmerVision {
    /// The host memory [`Self::load`] takes: the packed weights stay, and beside them it needs the copy
    /// of the matrix it packs.
    // TODO(rusty-bends-overhaul): `keeps` is the sum over every matrix and norm the tower holds.
    fn stage() -> Stage {
        let n = |v: usize| v as u64;
        let (h, inter, tower) = (n(V_HIDDEN), n(V_INTER), n(V_LAYERS));
        let (linear, norm) = (|[out, input]: [u64; 2]| PackedLinear::bytes_of(out, input), LayerNormWeights::bytes_of(h));
        let layer = [[h, h], [h, h], [h, h], [h, h], [inter, h], [h, inter]];
        let single = [[h, n(PATCH_ROW)], [n(PROJ_HIDDEN), n(OUT_HIDDEN)], [n(PROJ_HIDDEN), n(PROJ_HIDDEN)], [n(TEXT_HIDDEN), n(PROJ_HIDDEN)]];
        let positions = n(POS_SIDE * POS_SIDE) * h * 4;
        Stage {
            what: "the vision encoder on the host",
            keeps: tower * (2 * norm + layer.into_iter().map(linear).sum::<u64>())
                + single.into_iter().map(linear).sum::<u64>()
                + positions
                + 2 * norm,
            scratch: layer.into_iter().chain(single).map(|[out, input]| out * (input + 1) * 2).max().unwrap_or(0),
        }
    }

    /// Loads the tower, or refuses before any of it is read when the host has no room for it. An engine
    /// calls this before it opens the card.
    pub fn load(model_dir: &Path) -> Result<Self, String> {
        Self::load_on(&HostMemory::read(), model_dir)
    }

    fn load_on(mem: &HostMemory, model_dir: &Path) -> Result<Self, String> {
        mem.admit_load(&[Self::stage()])?;
        let store = SafetensorsStore::open(model_dir).map_err(|e| e.to_string())?;
        let mut layers = Vec::with_capacity(V_LAYERS);
        for i in 0..V_LAYERS {
            let p = format!("{TOWER}.layers.{i}");
            layers.push(Layer {
                norm1: norm(&store, &format!("{p}.norm1"))?,
                norm2: norm(&store, &format!("{p}.norm2"))?,
                q: linear(&store, &format!("{p}.attn.q_proj"), true)?,
                k: linear(&store, &format!("{p}.attn.k_proj"), true)?,
                v: linear(&store, &format!("{p}.attn.v_proj"), true)?,
                proj: linear(&store, &format!("{p}.attn.proj"), true)?,
                fc1: linear(&store, &format!("{p}.mlp.fc1"), true)?,
                fc2: linear(&store, &format!("{p}.mlp.fc2"), true)?,
                full: whole_frame(i),
            });
        }
        Ok(Self {
            front: Front::load(&store)?,
            ln_post: norm(&store, &format!("{TOWER}.ln_post"))?,
            layers,
            adapter_fc1: linear(&store, ADAPTER[0], false)?,
            adapter_fc2: linear(&store, ADAPTER[1], false)?,
            projection: linear(&store, ADAPTER[2], false)?,
        })
    }

    /// Encode one tower input (a still image or one video temporal patch) into
    /// BF16 decoder embedding rows `[n_tokens][6656]`.
    // TODO(rusty-bends-overhaul): prove encoded row count equals grid_tokens(grid_h, grid_w, 2).
    pub fn encode(
        &self,
        img: &PreparedImage,
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<Vec<u16>, String> {
        let run = Run { threads: host_vision_threads(), stop };
        Front::check(img)?;
        let (gh, gw) = (img.grid_h, img.grid_w);
        let n = gh * gw;
        let (order, window_lens) = window_index(gh, gw);
        let mut xr = self.front.rows(img, &order, run)?;
        let (cos, sin) = rope_tables(gh, gw);
        let full_lens = vec![n];
        for layer in &self.layers {
            if stop() {
                return Err("the request was cancelled during image encoding".into());
            }
            self.layer(layer, &mut xr, n, if layer.full { &full_lens } else { &window_lens }, (&cos, &sin, &order), run)?;
        }
        let merged = merge_rows(&layernorm(&xr, &self.ln_post, n, run)?, &order, [gh, gw]);
        let tokens = n / (MERGE * MERGE);
        let mut a = gemm(&merged, &self.adapter_fc1, tokens, run)?;
        apply_gelu_inplace(&mut a, false, run.threads, stop)?;
        let mut b = gemm(&a, &self.adapter_fc2, tokens, run)?;
        apply_gelu_inplace(&mut b, false, run.threads, stop)?;
        let out = gemm(&b, &self.projection, tokens, run)?;
        if stop() {
            return Err("the request was cancelled during image encoding".into());
        }
        Ok(finish(out))
    }

    fn layer(
        &self,
        layer: &Layer,
        x: &mut [f32],
        rows: usize,
        seqlens: &[usize],
        rope: (&[f32], &[f32], &[usize]),
        run: Run,
    ) -> Result<(), String> {
        let h = layernorm(x, &layer.norm1, rows, run)?;
        let scale = (V_HEAD_DIM as f32).sqrt().recip();
        let q = gemm(&h, &layer.q, rows, run)?;
        let k = gemm(&h, &layer.k, rows, run)?;
        let v = gemm(&h, &layer.v, rows, run)?;
        // bidirectional attention inside each consecutive segment (a window, or the whole frame)
        let mut attn = vec![0f32; rows * V_HIDDEN];
        let mut start = 0usize;
        for &len in seqlens {
            let at = start * V_HIDDEN..(start + len) * V_HIDDEN;
            let seg = (rope.0, rope.1, &rope.2[start..start + len]);
            tiled_attention(
                &to_heads(&q[at.clone()], len, Some(seg), scale)?,
                &to_heads(&k[at.clone()], len, Some(seg), 1.0)?,
                &to_heads(&v[at.clone()], len, None, 1.0)?,
                &mut attn[at],
                len,
                V_HEADS,
                V_HEAD_DIM,
                run.threads,
                run.stop,
            )?;
            start += len;
        }
        gemm_bf16_linear(&attn, &layer.proj, x, rows, true, run.threads, run.stop)?;
        let h2 = layernorm(x, &layer.norm2, rows, run)?;
        // the MLP in strips, so its wide activations do not grow with the image
        for (h2, x) in h2.chunks(MLP_STRIP * V_HIDDEN).zip(x.chunks_mut(MLP_STRIP * V_HIDDEN)) {
            let rows = h2.len() / V_HIDDEN;
            let mut m = gemm(h2, &layer.fc1, rows, run)?;
            apply_gelu_inplace(&mut m, false, run.threads, run.stop)?;
            gemm_bf16_linear(&m, &layer.fc2, x, rows, true, run.threads, run.stop)?;
        }
        Ok(())
    }
}

/// The Glimmer tower on the card: the shared encoder runs the layers and the adapter.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(super) mod card {
    use super::*;
    use crate::engine::{
        direct_vit::{AdapterWeights, DirectVit, Form, LayerWeights, Norm, Patches, Projection, Tower},
        lane_media::Fault,
    };
    use g2cf_exec::runtime::dag::{DagSession, PreparedDag};

    type Error = Box<dyn std::error::Error>;

    /// The tower for images of up to `max_patches`.
    pub(in super::super) fn tower(max_patches: u64) -> Result<Tower, String> {
        Tower::check_patches(max_patches)?;
        Ok(Tower {
            form: Form::PreNorm,
            width: V_HIDDEN as u32,
            heads: V_HEADS as u32,
            head_dim: V_HEAD_DIM as u32,
            turns: 1,
            mlp: V_INTER as u32,
            whole: (0..V_LAYERS).map(whole_frame).collect(),
            eps: EPS,
            last_norm: true,
            lead: 0,
            gelu_tanh: false,
            clips: false,
            slots: Tower::slots_for(max_patches, (MERGE * MERGE) as u32),
            merge: (MERGE * MERGE) as u32,
            adapter: [OUT_HIDDEN, PROJ_HIDDEN, PROJ_HIDDEN, TEXT_HIDDEN].map(|n| n as u32).to_vec(),
            adapter_tanh: false,
            taps: vec![],
            activations: 2,
        })
    }

    fn projection(store: &SafetensorsStore, name: &str, bias: bool) -> Result<Projection, String> {
        let (w, b, [_, inputs]) = linear_bytes(store, name, bias)?;
        let bits = |b: &[u8]| -> Vec<u16> { b.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect() };
        let b = if bias { bits(&b).into_iter().map(bf16_to_f32).collect() } else { Vec::new() };
        Projection::new(bits(&w), inputs, b)
    }

    fn card_norm(store: &SafetensorsStore, name: &str) -> Result<Norm, String> {
        let n = norm(store, name)?;
        Ok(Norm { weight: n.w, bias: n.b })
    }

    fn merged(img: &PreparedImage, rows: &[u16]) -> Vec<u16> {
        let grid = [img.grid_h, img.grid_w];
        merge_rows(rows, &window_index(grid[0], grid[1]).0, grid)
    }

    pub(in super::super) struct CardVision {
        front: Front,
        vit: DirectVit,
    }

    impl CardVision {
        /// Place the encoder in the session's data arena and upload the checkpoint's weights.
        pub(in super::super) fn load(
            session: &mut DagSession,
            kernels_dir: &Path,
            store: &SafetensorsStore,
            tower: Tower,
        ) -> Result<Self, Error> {
            let vit = DirectVit::open(session, kernels_dir, tower)?;
            let layer = |i: usize| -> Result<LayerWeights, String> {
                let p = format!("{TOWER}.layers.{i}");
                let dense = |name: &str| projection(store, &format!("{p}.{name}"), true);
                Ok(LayerWeights {
                    norm1: card_norm(store, &format!("{p}.norm1"))?,
                    qkv: [dense("attn.q_proj")?, dense("attn.k_proj")?, dense("attn.v_proj")?],
                    out: dense("attn.proj")?,
                    norm2: card_norm(store, &format!("{p}.norm2"))?,
                    up: dense("mlp.fc1")?,
                    down: dense("mlp.fc2")?,
                    gate: None,
                    sandwich: None,
                })
            };
            let adapter = ADAPTER
                .iter()
                .map(|name| Ok(AdapterWeights { projection: projection(store, name, false)? }))
                .collect::<Result<Vec<_>, String>>()?;
            vit.load(session, layer, Some(&card_norm(store, &format!("{TOWER}.ln_post"))?), &adapter)?;
            Ok(Self { front: Front::load(store)?, vit })
        }

        /// The rows in front of the first layer, in window order.
        fn patches(&self, img: &PreparedImage, run: Run<'_>) -> Result<Patches, Error> {
            let (order, windows) = window_index(img.grid_h, img.grid_w);
            let (cos, sin) = rope_tables(img.grid_h, img.grid_w);
            let pairs = |t: &[f32]| -> Vec<f32> {
                order.iter().flat_map(|&at| &t[at * V_HEAD_DIM..][..V_HEAD_DIM / 2]).copied().collect()
            };
            Ok(Patches { rows: self.front.rows(img, &order, run)?, cos: pairs(&cos), sin: pairs(&sin), windows })
        }

        /// BF16 decoder embedding rows of every tower input, as [`GlimmerVision::encode`] returns
        /// them. `None` when the request was cancelled. The inputs passed [`Front::check`].
        pub(in super::super) fn encode(
            &self,
            session: &mut DagSession,
            images: &[&PreparedImage],
            stop: &(dyn Fn() -> bool + Sync),
        ) -> Result<Option<Vec<Vec<u16>>>, Error> {
            let run = Run { threads: host_vision_threads(), stop };
            let sizes: Vec<usize> = images.iter().map(|i| i.n_patches()).collect();
            let rows = self.vit.run(
                session,
                &sizes,
                |i| self.patches(images[i], run),
                |i, rows| Ok(merged(images[i], rows)),
                stop,
            )?;
            Ok(rows.map(|rows| rows.into_iter().map(finish).collect()))
        }

        /// The rows of the first of `images`, as many as share its run, for a request.
        pub(in super::super) fn first(&self, session: &mut DagSession, images: &[std::sync::Arc<PreparedImage>]) -> Result<Vec<Vec<u16>>, Fault> {
            let run = self.vit.first_run(images).map_err(|e| Fault::Request(e.to_string()))?;
            run.iter().try_for_each(|img| Front::check(img))?;
            let rows = self.encode(session, &run, &|| false).map_err(|e| Fault::Device(e.to_string()))?;
            rows.ok_or_else(|| Fault::Request("the request was cancelled during image encoding".into()))
        }

        /// Every program, to be released.
        pub(in super::super) fn all(self) -> impl Iterator<Item = PreparedDag> {
            self.vit.all()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_host_without_room_for_the_tower_is_refused_before_anything_is_read() {
        let stage = GlimmerVision::stage();
        let blocks = (V_LAYERS * (4 * V_HIDDEN * V_HIDDEN + 2 * V_INTER * V_HIDDEN) * 2) as u64;
        assert!(stage.keeps > blocks && stage.keeps < blocks + (256 << 20), "{stage:?}");
        assert_eq!(stage.scratch, (PROJ_HIDDEN * (OUT_HIDDEN + 1) * 2).max(TEXT_HIDDEN * (PROJ_HIDDEN + 1) * 2) as u64);
        let nowhere = Path::new("/no/such/checkpoint");
        let e = GlimmerVision::load_on(&HostMemory::of_host(stage.keeps + stage.scratch - 1), nowhere).err().unwrap();
        assert!(e.contains("the vision encoder on the host") && e.contains("of host memory"), "{e}");
        let e = GlimmerVision::load_on(&HostMemory::of_host(stage.keeps + stage.scratch), nowhere).err().unwrap();
        assert!(!e.contains("of host memory"), "{e}");
    }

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
        let out = vision.encode(&prepared, &|| false).unwrap();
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

    /// The images of the card tests: up to `tokens` merged patches of `GAUDIUM_VIT_IMAGE` (PPM).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn card_images(tokens: &[u64]) -> Vec<PreparedImage> {
        let img = RgbImage::load_ppm(&crate::engine::direct_vit::card_tests::path("GAUDIUM_VIT_IMAGE")).unwrap();
        let resize = |n: &u64| {
            let t0 = std::time::Instant::now();
            let ready = glimmer_prepare_image(&img, n * 28 * 28).unwrap();
            eprintln!("TIME {} patches: resized in {:.1} ms", ready.n_patches(), t0.elapsed().as_secs_f64() * 1e3);
            ready
        };
        tokens.iter().map(resize).collect()
    }

    /// The on-card encoder against the host encoder, for a growing number of layers: the first
    /// count that differs names the layer kind at fault. Needs `GAUDIUM_VIT_MODEL`,
    /// `GAUDIUM_VIT_IMAGE`, `GAUDIUM_KERNELS`, `GAUDIUM_H6` and the card.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "needs the card"]
    fn card_encoder_matches_the_host() {
        use crate::engine::direct_vit::card_tests::{cosines, on_card, path};
        let (model, kernels) = (path("GAUDIUM_VIT_MODEL"), path("GAUDIUM_KERNELS"));
        let images = card_images(&[600, 1024]);
        let run = [&images[0], &images[1], &images[0]];
        let mut host = GlimmerVision::load(&model).unwrap();
        let store = SafetensorsStore::open(&model).unwrap();
        let towers = [1, V_LAYERS].map(|n| {
            let mut t = card::tower(4096).unwrap();
            t.whole.truncate(n);
            t
        });
        let all_layers = std::mem::take(&mut host.layers);
        let mut layers = all_layers.into_iter();
        let mut worst = Vec::new();
        on_card(&model, &towers, |session, live| {
            live.set_phase("prefill", "encoding images");
            for t in &towers {
                let n = t.whole.len();
                let vit = card::CardVision::load(session, &kernels, &store, t.clone()).unwrap();
                let got = vit.encode(session, &run, &|| false).unwrap().unwrap();
                crate::engine::direct_prefix::release(session, vit.all()).unwrap();
                while host.layers.len() < n {
                    host.layers.push(layers.next().unwrap());
                }
                let want = [run[0], run[1]].map(|i| host.encode(i, &|| false).unwrap());
                for (i, got) in got.iter().enumerate() {
                    let c = cosines(got, &want[i % 2], TEXT_HIDDEN);
                    eprintln!("{n} layers, image {i}: cosine mean {:.6} lowest {:.6}", c[0], c[1]);
                    worst.push(c[0]);
                }
            }
        });
        assert!(worst.iter().all(|&c| c > 0.99), "{worst:?}");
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
        let run = Run { threads: host_vision_threads(), stop: &|| false };
        let mut x = gemm(&rows, &vision.front.patch, n, run).unwrap();
        let pos = position_embeds(&vision.front.pos_table, gh, gw).unwrap();
        for i in 0..n * V_HIDDEN {
            x[i] += pos[i];
        }
        let href = read_npy_f32(&format!("{prefix}_patchpos.npy"));
        eprintln!("patchpos cos={:.6}", cos_of(&x, &href));
        let x = layernorm(&x, &vision.front.ln_pre, n, run).unwrap();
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
            vision.layer(layer, &mut xr, n, if layer.full { &full_lens } else { &window_lens }, (&cos, &sin, &order), run).unwrap();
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
        let back = layernorm(&back, &vision.ln_post, n, run).unwrap();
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


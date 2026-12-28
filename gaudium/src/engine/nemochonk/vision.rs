//! Pixtral-style vision tower and projector for NemoChonk (Nano and Flash) on Direct.
//!
//! Geometry, layer counts, dimensions, and tensor names are read exclusively from
//! [`NemoChonkSpec`] (parsed from `params.json`) and [`TekkenMeta`] (`tekken.json`). No model
//! sizes are hardcoded: Nano (`dim = 3072`) and Flash (`dim = 5632`) run through identical code.
//!
//! Pipeline:
//! 1. Shared picture path (`crate::vision`): decode PNG/JPEG/WebP/GIF/BMP/PPM with
//!    `AlphaRule::White` (transparent pixels composited over white), resize with unclamped
//!    separable f32 Keys bicubic interpolation (`a = -0.75`, no antialiasing, border replicate,
//!    matching the Pixtral / Mistral v15 processor; longest side capped at `max_image_size` =
//!    1,540 px, sides rounded up to whole `patch * merge` = 28 px tiles), CLIP normalize
//!    `(px / 255 - mean) / std`, and pack raster patch rows `[grid_h * grid_w, 3 * p * p]`.
//! 2. Host stem ([`Front`]): `patch_conv` (`Linear(588 -> hidden)`) + `ln_pre` RMSNorm +
//!    2-D interleaved RoPE (`even` frequencies for row, `odd` frequencies for col, `theta = 1e4`).
//! 3. On-card encoder ([`card::NemoChonkDirectVision`], built on [`crate::engine::direct_vit`]):
//!    all `num_hidden_layers` (30) Pre-RMSNorm bidirectional attention + SwiGLU layers in
//!    `Form::PreRmsSwiGlu` (supporting up to 16,384 patch slots via `vit_softmax_wide`,
//!    covering 1,540 x 1,540 px = 12,100 patches -> 12,288 slots, and packing multiple
//!    smaller images into a single run without cross-image attention), followed by on-card
//!    `pre_mm_projector_norm` (f32 RMSNorm before BF16 quantization, avoiding outlier overflow),
//!    host channel-major 2x2 patch merge (`[tokens, 4 * hidden]`), and the on-card 3-step
//!    projector (`patch_merger -> adapter_w_in -> GELU_tanh -> adapter_w_out`).

use std::path::Path;

use crate::engine::nemochonk::spec::{NemoChonkSpec, TensorSpec};
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::safetensors::SafetensorsStore;
use crate::tokenizer::tekken::TekkenMeta;
use crate::vision::host_vit::{gemm_bf16_linear, host_vision_threads, PackedLinear};
use crate::vision::preprocess::{PreparedImage, RgbImage};
use crate::vision::{ImageProcessor, VisionSpec};

/// CLIP RGB mean used by the Pixtral / Mistral v15 image processor.
pub const PIXTRAL_MEAN: [f64; 3] = [0.48145466, 0.4578275, 0.40821073];
/// CLIP RGB std used by the Pixtral / Mistral v15 image processor.
pub const PIXTRAL_STD: [f64; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Builds the shared [`VisionSpec`] view of a NemoChonk checkpoint from its [`NemoChonkSpec`]
/// and optional [`TekkenMeta`].
pub fn vision_spec(
    spec: &NemoChonkSpec,
    tekken: Option<&TekkenMeta>,
) -> Result<VisionSpec, String> {
    let vc = spec
        .vision
        .as_ref()
        .ok_or("params.json has no vision_encoder: this checkpoint takes no images")?;
    if let Some(img) = tekken.and_then(|t| t.image) {
        if u64::from(img.image_patch_size) != vc.patch_size {
            return Err(format!(
                "tekken.json image_patch_size ({}) disagrees with params.json vision_encoder.patch_size ({})",
                img.image_patch_size, vc.patch_size
            ));
        }
        if u64::from(img.spatial_merge_size) != vc.spatial_merge_size {
            return Err(format!(
                "tekken.json spatial_merge_size ({}) disagrees with params.json spatial_merge_size ({})",
                img.spatial_merge_size, vc.spatial_merge_size
            ));
        }
        if u64::from(img.max_image_size) != vc.max_image_size {
            return Err(format!(
                "tekken.json max_image_size ({}) disagrees with params.json vision_encoder.max_image_size ({})",
                img.max_image_size, vc.max_image_size
            ));
        }
    }
    let unit = vc
        .patch_size
        .checked_mul(vc.spatial_merge_size)
        .ok_or("vision patch_size * spatial_merge_size overflows")?;
    let max_pixels = vc
        .max_image_size
        .checked_mul(vc.max_image_size)
        .ok_or("vision max_image_size^2 overflows")?;
    let s = VisionSpec {
        processor: ImageProcessor::Pixtral {
            max_image_size: vc.max_image_size,
            image_break_id: vc.image_break_token_id as i32,
            image_end_id: vc.image_end_token_id as i32,
        },
        image_block: "[IMG]".to_string(),
        image_text: String::new(),
        rescale: 1.0 / 255.0,
        depth: vc.num_hidden_layers,
        hidden: vc.hidden_size,
        n_heads: vc.num_attention_heads,
        intermediate: vc.intermediate_size,
        in_channels: vc.num_channels,
        patch: vc.patch_size,
        temporal: 1,
        merge: vc.spatial_merge_size,
        out_hidden: spec.dim,
        deepstack: vec![],
        n_pos: 0,
        gelu_tanh: vc.projector_gelu_tanh_approximate,
        gelu_bf16: false,
        image_token_id: vc.image_token_id as i32,
        video_token_id: -1,
        vision_start_id: -1,
        vision_end_id: vc.image_end_token_id as i32,
        mrope_section: [0; 3],
        min_pixels: unit * unit,
        max_pixels,
        image_mean: PIXTRAL_MEAN,
        image_std: PIXTRAL_STD,
        video: None,
    };
    s.validate()?;
    Ok(s)
}

/// Reads `params.json` (and optional `tekken.json`) from a NemoChonk model directory into a
/// shared [`VisionSpec`].
pub fn vision_spec_from_dir(dir: &Path) -> Result<VisionSpec, String> {
    let params = std::fs::read_to_string(dir.join("params.json"))
        .map_err(|e| format!("read params.json: {e}"))?;
    let spec = NemoChonkSpec::from_params_json(&params).map_err(|e| e.to_string())?;
    let tekken = if dir.join(crate::tokenizer::tekken::TEKKEN_FILE).is_file() {
        Some(TekkenMeta::from_dir(dir).map_err(|e| e.to_string())?)
    } else {
        None
    };
    vision_spec(&spec, tekken.as_ref())
}

// ============================================================================
// Host image preprocessing (Pixtral / Mistral v15 processor)
// ============================================================================

/// Target `(height, width)` of a `width x height` image under the Pixtral rule:
/// 1. If `max(height, width) > max_side`, scale both sides by `max_side / max(height, width)`
///    with half-to-even rounding (clamped to >= 1).
/// 2. Round each side up to the next multiple of `unit = patch * merge` (`(s - 1) / unit + 1`).
/// 3. If a smaller planned tower capped `max_pixels` below `height * width`, shrink the merged
///    tile grid `(ht, wt)` proportionally while keeping `ht >= 1, wt >= 1` and
///    `(ht * unit) * (wt * unit) <= max_pixels`.
// TODO(rusty-bends-overhaul): prove height and width are positive multiples of unit, <= max_side
// when max_side is a multiple of unit, and height * width <= max(max_pixels, unit * unit).
pub fn pixtral_target_size(
    width: usize,
    height: usize,
    max_side: usize,
    unit: usize,
    max_pixels: u64,
) -> Result<(usize, usize), String> {
    if width == 0 || height == 0 || max_side == 0 || unit == 0 {
        return Err("image has zero size".into());
    }
    let ratio = (height as f64 / max_side as f64).max(width as f64 / max_side as f64);
    let (w1, h1) = if ratio > 1.0 {
        (
            (width as f64 / ratio).round_ties_even().max(1.0) as usize,
            (height as f64 / ratio).round_ties_even().max(1.0) as usize,
        )
    } else {
        (width, height)
    };
    let mut wt = (w1 - 1) / unit + 1;
    let mut ht = (h1 - 1) / unit + 1;
    let unit_px = (unit as u64).saturating_mul(unit as u64);
    let max_tokens = (max_pixels / unit_px.max(1)).max(1) as usize;
    if ht.saturating_mul(wt) > max_tokens {
        let scale = (max_tokens as f64 / (ht as f64 * wt as f64)).sqrt();
        ht = ((ht as f64 * scale).floor() as usize).clamp(1, max_tokens);
        wt = ((wt as f64 * scale).floor() as usize).clamp(1, max_tokens);
        if ht.saturating_mul(wt) > max_tokens {
            if ht >= wt {
                ht = (max_tokens / wt).max(1);
            } else {
                wt = (max_tokens / ht).max(1);
            }
        }
    }
    let out_h = ht
        .checked_mul(unit)
        .ok_or("resized image height overflows")?;
    let out_w = wt
        .checked_mul(unit)
        .ok_or("resized image width overflows")?;
    Ok((out_h, out_w))
}

/// One axis of separable 4-tap Keys cubic (`a = -0.75`, no antialiasing, replicate border)
/// resampling taps, matching the Pixtral / Mistral v15 float32 cubic image resize.
struct CubicAxis {
    idx: Vec<[usize; 4]>,
    w: Vec<[f32; 4]>,
}

impl CubicAxis {
    fn new(src: usize, dst: usize) -> Self {
        const A: f64 = -0.75;
        let scale = src as f64 / dst as f64;
        let max_k = (src - 1) as isize;
        let mut idx = Vec::with_capacity(dst);
        let mut w = Vec::with_capacity(dst);
        let cubic_inner = |x: f64| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
        let cubic_outer = |x: f64| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
        for i in 0..dst {
            let center = (i as f64 + 0.5) * scale - 0.5;
            let base = center.floor() as isize;
            let dx = center - base as f64;
            let taps = [
                (base - 1).clamp(0, max_k) as usize,
                base.clamp(0, max_k) as usize,
                (base + 1).clamp(0, max_k) as usize,
                (base + 2).clamp(0, max_k) as usize,
            ];
            let weights = [
                cubic_outer(1.0 + dx) as f32,
                cubic_inner(dx) as f32,
                cubic_inner(1.0 - dx) as f32,
                cubic_outer(2.0 - dx) as f32,
            ];
            idx.push(taps);
            w.push(weights);
        }
        Self { idx, w }
    }
}

/// Separable unclamped f32 Keys bicubic resize (`a = -0.75`, no antialiasing, border replicate)
/// matching the Pixtral / Mistral v15 processor (`cv2.resize(f32_rgb, (dw, dh), INTER_CUBIC)`).
/// Input is interleaved RGB8 `[sh, sw, 3]`; output is unclamped interleaved RGB f32 `[dh, dw, 3]`
/// (2-D negative/positive cubic overshoots stay strictly within `[-114.0, +369.0]`).
pub fn resize_bicubic_f32(rgb: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    debug_assert_eq!(rgb.len(), sw * sh * 3);
    if sw == dw && sh == dh {
        return rgb.iter().map(|&b| f32::from(b)).collect();
    }
    let ax_x = CubicAxis::new(sw, dw);
    let ax_y = CubicAxis::new(sh, dh);

    // Horizontal pass: [sh, sw, 3] u8 -> [sh, dw, 3] f32.
    let mut tmp = vec![0.0f32; sh * dw * 3];
    for y in 0..sh {
        let src_row = &rgb[y * sw * 3..(y + 1) * sw * 3];
        let dst_row = &mut tmp[y * dw * 3..(y + 1) * dw * 3];
        for x in 0..dw {
            let ks = ax_x.idx[x];
            let ws = ax_x.w[x];
            let p0 = ks[0] * 3;
            let p1 = ks[1] * 3;
            let p2 = ks[2] * 3;
            let p3 = ks[3] * 3;
            let d = x * 3;
            for c in 0..3 {
                dst_row[d + c] = ws[0] * f32::from(src_row[p0 + c])
                    + ws[1] * f32::from(src_row[p1 + c])
                    + ws[2] * f32::from(src_row[p2 + c])
                    + ws[3] * f32::from(src_row[p3 + c]);
            }
        }
    }

    // Vertical pass: [sh, dw, 3] f32 -> [dh, dw, 3] f32.
    let mut out = vec![0.0f32; dh * dw * 3];
    let row_len = dw * 3;
    for y in 0..dh {
        let ks = ax_y.idx[y];
        let ws = ax_y.w[y];
        let r0 = &tmp[ks[0] * row_len..(ks[0] + 1) * row_len];
        let r1 = &tmp[ks[1] * row_len..(ks[1] + 1) * row_len];
        let r2 = &tmp[ks[2] * row_len..(ks[2] + 1) * row_len];
        let r3 = &tmp[ks[3] * row_len..(ks[3] + 1) * row_len];
        let dst_row = &mut out[y * row_len..(y + 1) * row_len];
        let (w0, w1, w2, w3) = (ws[0], ws[1], ws[2], ws[3]);
        for i in 0..row_len {
            dst_row[i] = w0 * r0[i] + w1 * r1[i] + w2 * r2[i] + w3 * r3[i];
        }
    }
    out
}

/// Resizes and CLIP-normalizes `img` into `[3, rh, rw]` f32 CHW tensor (exact input format of
/// [`crate::engine::nemochonk::reference::NemoChonkRef::forward_vision`]).
pub fn pixtral_chw_f32(img: &RgbImage, vs: &VisionSpec) -> Result<(usize, usize, Vec<f32>), String> {
    let ImageProcessor::Pixtral { max_image_size, .. } = vs.processor else {
        return Err("pixtral_chw_f32 requires ImageProcessor::Pixtral".into());
    };
    let (rh, rw) = pixtral_target_size(
        img.width,
        img.height,
        max_image_size as usize,
        vs.resize_factor() as usize,
        vs.max_pixels,
    )?;
    let resized = resize_bicubic_f32(&img.data, img.width, img.height, rw, rh);
    let mean = [
        vs.image_mean[0] as f32,
        vs.image_mean[1] as f32,
        vs.image_mean[2] as f32,
    ];
    let std = [
        vs.image_std[0] as f32,
        vs.image_std[1] as f32,
        vs.image_std[2] as f32,
    ];
    let plane = rh * rw;
    let mut chw = vec![0.0f32; 3 * plane];
    for i in 0..plane {
        let s = i * 3;
        for c in 0..3 {
            chw[c * plane + i] = (resized[s + c] / 255.0f32 - mean[c]) / std[c];
        }
    }
    Ok((rh, rw, chw))
}

/// Packs a `[3, height, width]` f32 CHW image into raster patch rows `[grid_h * grid_w, 3 * p * p]`
/// with each patch laid out `(channel, dy, dx)` (the exact order of `patch_conv.weight`).
pub fn chw_to_patch_rows_f32(
    chw: &[f32],
    height: usize,
    width: usize,
    patch: usize,
) -> Result<(usize, usize, Vec<f32>), String> {
    if patch == 0 || height == 0 || width == 0 || height % patch != 0 || width % patch != 0 {
        return Err(format!(
            "image {height}x{width} is not divisible by patch size {patch}"
        ));
    }
    if chw.len() != 3 * height * width {
        return Err(format!(
            "CHW image length {} != 3 * {height} * {width}",
            chw.len()
        ));
    }
    let (gh, gw) = (height / patch, width / patch);
    let row_len = 3 * patch * patch;
    let mut rows = vec![0.0f32; gh * gw * row_len];
    let plane = height * width;
    for r in 0..gh {
        for c in 0..gw {
            let dst = &mut rows[(r * gw + c) * row_len..(r * gw + c + 1) * row_len];
            let mut di = 0usize;
            for ch in 0..3 {
                let ch_base = ch * plane;
                for dy in 0..patch {
                    let row_base = ch_base + (r * patch + dy) * width + c * patch;
                    for dx in 0..patch {
                        dst[di] = chw[row_base + dx];
                        di += 1;
                    }
                }
            }
        }
    }
    Ok((gh, gw, rows))
}

/// Shared `vision::preprocess::patch_rows_f32` entry point for `ImageProcessor::Pixtral`.
pub fn patch_rows_f32(img: &RgbImage, vs: &VisionSpec) -> Result<(usize, usize, Vec<f32>), String> {
    let (rh, rw, chw) = pixtral_chw_f32(img, vs)?;
    chw_to_patch_rows_f32(&chw, rh, rw, vs.patch as usize)
}

/// Encodes one unclamped bicubic-resized pixel value in `[-128.0, +383.9921875]` as an exact
/// 16-bit Q9.7 fixed-point code (`code = round((px + 128) * 128)`):
/// - Every integer `0..=255` pixel maps bit-exact (`code = (k + 128) * 128`).
/// - Covers the full theoretical 2-D Keys `a = -0.75` bicubic overshoot range `[-113.6, +368.6]`
///   with zero clipping and step `1/128` (`<= 5.9e-5` after CLIP normalization, ~66x finer than
///   BF16), eliminating input quantization drift at zero extra memory cost.
#[inline]
fn encode_pixel_u16(px_unclamped: f32) -> u16 {
    ((px_unclamped + 128.0f32) * 128.0f32)
        .round()
        .clamp(0.0, 65535.0) as u16
}

/// Decodes a 16-bit Q9.7 pixel code back to a CLIP-normalized `f32` channel value.
#[inline]
fn decode_pixel_u16(code: u16, mean: f32, std: f32) -> f32 {
    let px = f32::from(code) * (1.0f32 / 128.0f32) - 128.0f32;
    (px / 255.0f32 - mean) / std
}

/// Shared `vision::preprocess::prepare_image` entry point for `ImageProcessor::Pixtral`:
/// resizes with `resize_bicubic_f32` and packs raster patch rows `(channel, dy, dx)` as exact
/// 16-bit Q9.7 fixed-point pixel codes (CLIP normalization is applied in `f32` inside [`Front`]
/// right before `patch_conv`, preserving unclamped cubic overshoots and avoiding BF16 input loss).
pub fn prepare_image(img: &RgbImage, vs: &VisionSpec) -> Result<PreparedImage, String> {
    let ImageProcessor::Pixtral { max_image_size, .. } = vs.processor else {
        return Err("prepare_image requires ImageProcessor::Pixtral".into());
    };
    let (rh, rw) = pixtral_target_size(
        img.width,
        img.height,
        max_image_size as usize,
        vs.resize_factor() as usize,
        vs.max_pixels,
    )?;
    let resized = resize_bicubic_f32(&img.data, img.width, img.height, rw, rh);
    let p = vs.patch as usize;
    let (gh, gw) = (rh / p, rw / p);
    let row_len = vs.patch_row() as usize;
    let mut pixels = vec![0u16; gh * gw * row_len];
    for r in 0..gh {
        for c in 0..gw {
            let dst = &mut pixels[(r * gw + c) * row_len..(r * gw + c + 1) * row_len];
            let mut di = 0usize;
            for ch in 0..3 {
                for dy in 0..p {
                    let y = r * p + dy;
                    for dx in 0..p {
                        let x = c * p + dx;
                        dst[di] = encode_pixel_u16(resized[(y * rw + x) * 3 + ch]);
                        di += 1;
                    }
                }
            }
        }
    }
    Ok(PreparedImage {
        src_width: img.width,
        src_height: img.height,
        width: rw,
        height: rh,
        grid_h: gh,
        grid_w: gw,
        row_len,
        merge: vs.merge as usize,
        pixels,
    })
}

/// Decodes a Pixtral [`PreparedImage`]'s 16-bit fixed-point pixel rows into CLIP-normalized `f32`
/// patch rows `[n_patches, 3 * patch * patch]`.
pub fn decode_prepared_rows_f32(img: &PreparedImage, mean: [f64; 3], std: [f64; 3]) -> Vec<f32> {
    let pp = img.row_len / 3;
    let mean = [mean[0] as f32, mean[1] as f32, mean[2] as f32];
    let std = [std[0] as f32, std[1] as f32, std[2] as f32];
    let mut out = vec![0.0f32; img.pixels.len()];
    for (src, dst) in img
        .pixels
        .chunks_exact(img.row_len)
        .zip(out.chunks_exact_mut(img.row_len))
    {
        for ch in 0..3 {
            let (m, s) = (mean[ch], std[ch]);
            let base = ch * pp;
            for i in 0..pp {
                dst[base + i] = decode_pixel_u16(src[base + i], m, s);
            }
        }
    }
    out
}

/// Expands `[IMG]` placeholders in `ids` to the Mistral v15 2-D token grid:
/// `([IMG] * wt + [IMG_BREAK]) * (ht - 1) + [IMG] * wt + [IMG_END]` for each `(ht, wt)` in
/// `grids`.
///
/// Adjacent unexpanded `[IMG][IMG]` placeholders (no separator token in Mistral v15) are each
/// expanded as separate images; an already-expanded grid followed by `break_id`/`end_id` is
/// verified against `grids[k]` and kept verbatim.
// TODO(rusty-bends-overhaul): prove emitted image_token_id count equals sum(ht * wt) and total
// image grid tokens equal sum(ht * (wt + 1)).
pub fn expand_pixtral_ids(
    ids: &[i32],
    grids: &[(usize, usize)],
    img_id: i32,
    break_id: i32,
    end_id: i32,
) -> Result<Vec<i32>, String> {
    let extra: usize = grids.iter().map(|&(ht, wt)| ht * (wt + 1)).sum();
    let mut out = Vec::with_capacity(ids.len() + extra);
    let mut k = 0usize;
    let mut i = 0usize;
    while i < ids.len() {
        if ids[i] != img_id {
            out.push(ids[i]);
            i += 1;
            continue;
        }
        // Peek past the consecutive run of `img_id` tokens to see whether this is already an
        // expanded Pixtral grid (followed by `break_id` or `end_id`) or one or more single
        // unexpanded `[IMG]` placeholders.
        let mut j = i;
        while j < ids.len() && ids[j] == img_id {
            j += 1;
        }
        let already_expanded = ids
            .get(j)
            .is_some_and(|&next| next == break_id || next == end_id);
        if already_expanded {
            let Some(&(ht, wt)) = grids.get(k) else {
                return Err(format!(
                    "the prompt has more image placeholders than images ({})",
                    grids.len()
                ));
            };
            if ht == 0 || wt == 0 {
                return Err(format!("image {k}: empty merged grid {ht}x{wt}"));
            }
            let expected_len = ht * (wt + 1);
            let slice = ids.get(i..i + expected_len).ok_or_else(|| {
                format!(
                    "image {k}: truncated expanded image grid (expected {ht}x{wt}, {} tokens)",
                    expected_len
                )
            })?;
            for r in 0..ht {
                let row = &slice[r * (wt + 1)..(r + 1) * (wt + 1)];
                if !row[..wt].iter().all(|&t| t == img_id) {
                    return Err(format!(
                        "image {k}: expanded row {r} does not hold {wt} image tokens"
                    ));
                }
                let want_term = if r + 1 == ht { end_id } else { break_id };
                if row[wt] != want_term {
                    return Err(format!(
                        "image {k}: expanded row {r} ended with {}, expected {want_term}",
                        row[wt]
                    ));
                }
            }
            out.extend_from_slice(slice);
            i += expected_len;
            k += 1;
        } else {
            // Each individual `img_id` in `[i..j)` is one unexpanded image placeholder.
            for _ in i..j {
                let Some(&(ht, wt)) = grids.get(k) else {
                    return Err(format!(
                        "the prompt has more image placeholders than images ({})",
                        grids.len()
                    ));
                };
                if ht == 0 || wt == 0 {
                    return Err(format!("image {k}: empty merged grid {ht}x{wt}"));
                }
                for r in 0..ht {
                    out.extend(std::iter::repeat_n(img_id, wt));
                    out.push(if r + 1 == ht { end_id } else { break_id });
                }
                k += 1;
            }
            i = j;
        }
    }
    if k != grids.len() {
        return Err(format!(
            "{} images but the prompt has {k} image placeholders",
            grids.len()
        ));
    }
    Ok(out)
}

/// Maps every expanded Pixtral `[IMG]` placeholder in `prompt` to its prompt position for each
/// `PreparedImage` in order, validating the exact `([IMG] * wt + [IMG_BREAK]) * (ht - 1) +
/// [IMG] * wt + [IMG_END]` grid structure for every image.
///
/// Returns one position per merged vision token (`out.len() == sum(im.n_tokens())`).
// TODO(rusty-bends-overhaul): prove returned positions are strictly increasing, every position
// holds `vs.image_token_id`, no other prompt position holds `vs.image_token_id`, and
// `out.len() == images.iter().map(PreparedImage::n_tokens).sum::<usize>()`.
pub fn pixtral_image_positions(
    prompt: &[i32],
    vs: &VisionSpec,
    images: &[PreparedImage],
) -> Result<Vec<u64>, String> {
    let ImageProcessor::Pixtral {
        image_break_id,
        image_end_id,
        ..
    } = vs.processor
    else {
        return Err("pixtral_image_positions requires ImageProcessor::Pixtral".into());
    };
    let img_id = vs.image_token_id;
    let total_tokens: usize = images.iter().map(PreparedImage::n_tokens).sum();
    let mut positions = Vec::with_capacity(total_tokens);
    let mut k = 0usize;
    let mut i = 0usize;
    while i < prompt.len() {
        if prompt[i] != img_id {
            i += 1;
            continue;
        }
        let Some(im) = images.get(k) else {
            return Err(format!(
                "prompt holds more image grids than the {} provided images",
                images.len()
            ));
        };
        if im.merge == 0 || im.grid_h % im.merge != 0 || im.grid_w % im.merge != 0 {
            return Err(format!(
                "image {k}: grid {}x{} is not divisible by merge {}",
                im.grid_h, im.grid_w, im.merge
            ));
        }
        let ht = im.grid_h / im.merge;
        let wt = im.grid_w / im.merge;
        if ht == 0 || wt == 0 {
            return Err(format!("image {k}: empty merged grid {ht}x{wt}"));
        }
        let expected_len = ht * (wt + 1);
        let slice = prompt.get(i..i + expected_len).ok_or_else(|| {
            format!(
                "image {k}: truncated expanded image grid at row {i} (expected {ht}x{wt}, {} tokens)",
                expected_len
            )
        })?;
        for r in 0..ht {
            let row_start = i + r * (wt + 1);
            let row = &slice[r * (wt + 1)..(r + 1) * (wt + 1)];
            if !row[..wt].iter().all(|&t| t == img_id) {
                return Err(format!(
                    "image {k}: expanded row {r} at pos {row_start} does not hold {wt} [IMG] tokens"
                ));
            }
            let want_term = if r + 1 == ht { image_end_id } else { image_break_id };
            if row[wt] != want_term {
                return Err(format!(
                    "image {k}: expanded row {r} ended with {}, expected {want_term}",
                    row[wt]
                ));
            }
            for c in 0..wt {
                positions.push((row_start + c) as u64);
            }
        }
        i += expected_len;
        k += 1;
    }
    if k != images.len() {
        return Err(format!(
            "prompt holds {k} expanded image grids for {} encoder inputs",
            images.len()
        ));
    }
    Ok(positions)
}

// ============================================================================
// 2-D interleaved RoPE & channel-major 2x2 merge
// ============================================================================

/// 2-D interleaved RoPE `(cos, sin)` tables for a `grid_h x grid_w` patch grid in raster order:
/// length `grid_h * grid_w * (head_dim / 2)`. Even base frequencies (`2i`) rotate by patch row
/// into pairs `0..head_dim/4`, and odd base frequencies (`2i + 1`) rotate by patch column into
/// pairs `head_dim/4..head_dim/2`.
pub fn rope_2d_interleaved(
    grid_h: usize,
    grid_w: usize,
    head_dim: usize,
    rope_theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half_d = head_dim / 2;
    let qtr_d = half_d / 2;
    let base_freqs: Vec<f64> = (0..half_d)
        .map(|k| 1.0 / rope_theta.powf((2 * k) as f64 / head_dim as f64))
        .collect();
    let n = grid_h * grid_w;
    let mut cos = vec![0.0f32; n * half_d];
    let mut sin = vec![0.0f32; n * half_d];
    for r in 0..grid_h {
        for c in 0..grid_w {
            let pi = r * grid_w + c;
            for i in 0..qtr_d {
                let ang_h = (r as f64) * base_freqs[2 * i];
                cos[pi * half_d + i] = ang_h.cos() as f32;
                sin[pi * half_d + i] = ang_h.sin() as f32;

                let ang_w = (c as f64) * base_freqs[2 * i + 1];
                cos[pi * half_d + qtr_d + i] = ang_w.cos() as f32;
                sin[pi * half_d + qtr_d + i] = ang_w.sin() as f32;
            }
        }
    }
    (cos, sin)
}

/// Channel-major `m x m` spatial unfold (`F.unfold(kernel_size=m, stride=m)`): turns raster patch
/// rows `[grid_h * grid_w, hidden]` into `[tokens, hidden * m * m]` where channel `d` is outermost
/// and `(dr, dc)` within each `m x m` tile is innermost (`d * m^2 + dr * m + dc`).
// TODO(rusty-bends-overhaul): prove output length is (grid_h / merge) * (grid_w / merge) * hidden * merge * merge
// and every input patch element appears exactly once.
pub fn channel_major_merge<T: Copy + Default + Send + Sync>(
    rows: &[T],
    grid_h: usize,
    grid_w: usize,
    hidden: usize,
    merge: usize,
) -> Vec<T> {
    debug_assert_eq!(rows.len(), grid_h * grid_w * hidden);
    debug_assert_eq!(grid_h % merge, 0);
    debug_assert_eq!(grid_w % merge, 0);
    let rm = grid_h / merge;
    let cm = grid_w / merge;
    let m2 = merge * merge;
    let merge_in = hidden * m2;
    let tokens = rm * cm;
    let mut out = vec![T::default(); tokens * merge_in];
    let fill_tok = |tok: usize, dst: &mut [T]| {
        let br = tok / cm;
        let bc = tok % cm;
        if merge == 2 {
            let p0 = (br * 2) * grid_w + (bc * 2);
            let p1 = p0 + 1;
            let p2 = p0 + grid_w;
            let p3 = p2 + 1;
            let r0 = &rows[p0 * hidden..(p0 + 1) * hidden];
            let r1 = &rows[p1 * hidden..(p1 + 1) * hidden];
            let r2 = &rows[p2 * hidden..(p2 + 1) * hidden];
            let r3 = &rows[p3 * hidden..(p3 + 1) * hidden];
            for (d, quad) in dst.chunks_exact_mut(4).enumerate() {
                quad[0] = r0[d];
                quad[1] = r1[d];
                quad[2] = r2[d];
                quad[3] = r3[d];
            }
        } else {
            for d in 0..hidden {
                let d_off = d * m2;
                for dr in 0..merge {
                    for dc in 0..merge {
                        let p = (br * merge + dr) * grid_w + (bc * merge + dc);
                        dst[d_off + dr * merge + dc] = rows[p * hidden + d];
                    }
                }
            }
        }
    };
    let n_threads = host_vision_threads().min(16).min(tokens.max(1));
    if n_threads <= 1 || tokens < 32 {
        for (tok, dst) in out.chunks_exact_mut(merge_in).enumerate() {
            fill_tok(tok, dst);
        }
    } else {
        let per = tokens.div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut parts = out.chunks_mut(per * merge_in).enumerate();
            let first = parts.next();
            for (ti, chunk) in parts {
                s.spawn(move || {
                    for (local, dst) in chunk.chunks_exact_mut(merge_in).enumerate() {
                        fill_tok(ti * per + local, dst);
                    }
                });
            }
            if let Some((_, chunk)) = first {
                for (local, dst) in chunk.chunks_exact_mut(merge_in).enumerate() {
                    fill_tok(local, dst);
                }
            }
        });
    }
    out
}

// ============================================================================
// Host stem (patch_conv + ln_pre + 2-D RoPE)
// ============================================================================

fn tensor_bf16_bits(store: &SafetensorsStore, spec: &TensorSpec) -> Result<Vec<u16>, String> {
    let meta = store.get(&spec.name).map_err(|e| e.to_string())?;
    if meta.dtype.as_str() != "BF16" {
        return Err(format!(
            "vision weight {} has dtype {}, expected BF16",
            spec.name,
            meta.dtype.as_str()
        ));
    }
    let bytes = store
        .tensor_bytes(&spec.name)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("vision weight {} missing", spec.name))?;
    let expected = spec.bytes().map_err(|e| e.to_string())? as usize;
    if bytes.len() != expected {
        return Err(format!(
            "vision weight {} has {} bytes, expected {expected}",
            spec.name,
            bytes.len()
        ));
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .collect())
}

fn tensor_f32_vec(store: &SafetensorsStore, spec: &TensorSpec) -> Result<Vec<f32>, String> {
    let meta = store.get(&spec.name).map_err(|e| e.to_string())?;
    let bytes = store
        .tensor_bytes(&spec.name)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("vision weight {} missing", spec.name))?;
    let expected_elems = spec.shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(usize::try_from(d).ok()?)
    })
    .ok_or_else(|| format!("vision weight {} shape overflows usize", spec.name))?;
    let out: Vec<f32> = match meta.dtype.as_str() {
        "BF16" => bytes
            .chunks_exact(2)
            .map(|p| bf16_to_f32(u16::from_le_bytes([p[0], p[1]])))
            .collect(),
        "F32" => bytes
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]]))
            .collect(),
        other => {
            return Err(format!(
                "vision weight {} has unsupported dtype {other}",
                spec.name
            ))
        }
    };
    if out.len() != expected_elems {
        return Err(format!(
            "vision weight {} has {} elements, expected {expected_elems}",
            spec.name,
            out.len()
        ));
    }
    Ok(out)
}

fn rmsnorm_rows_inplace(x: &mut [f32], weight: &[f32], dim: usize, eps: f32) {
    debug_assert_eq!(weight.len(), dim);
    debug_assert_eq!(x.len() % dim, 0);
    let rows = x.len() / dim;
    let norm_chunk = |chunk: &mut [f32]| {
        for row in chunk.chunks_exact_mut(dim) {
            let ms = row.iter().map(|&v| v * v).sum::<f32>() / dim as f32;
            let inv = 1.0f32 / (ms + eps).sqrt();
            for (v, &w) in row.iter_mut().zip(weight) {
                *v = *v * inv * w;
            }
        }
    };
    let n_threads = host_vision_threads().min(16).min(rows.max(1));
    if n_threads <= 1 || rows < 64 {
        norm_chunk(x);
    } else {
        let per = rows.div_ceil(n_threads);
        std::thread::scope(|s| {
            let mut parts = x.chunks_mut(per * dim);
            let first = parts.next();
            for chunk in parts {
                s.spawn(move || norm_chunk(chunk));
            }
            if let Some(chunk) = first {
                norm_chunk(chunk);
            }
        });
    }
}

/// Host stem of the NemoChonk vision tower: `patch_conv` + `ln_pre` + 2-D interleaved RoPE.
pub struct Front {
    patch_conv: PackedLinear,
    ln_pre: Vec<f32>,
    hidden: usize,
    head_dim: usize,
    patch: usize,
    merge: usize,
    row_len: usize,
    max_side: usize,
    rope_theta: f64,
    eps: f32,
}

impl Front {
    /// Loads `patch_conv` and `ln_pre` from `store` according to `spec`.
    pub fn load(store: &SafetensorsStore, spec: &NemoChonkSpec) -> Result<Self, String> {
        let vc = spec
            .vision
            .as_ref()
            .ok_or("NemoChonkSpec has no vision config")?;
        let vw = spec
            .vision_weights
            .as_ref()
            .ok_or("NemoChonkSpec has no vision weights")?;
        let hidden = vc.hidden_size as usize;
        let patch = vc.patch_size as usize;
        let merge = vc.spatial_merge_size as usize;
        let row_len = (vc.num_channels * vc.patch_size * vc.patch_size) as usize;
        let meta = store.get(&vw.patch_conv.name).map_err(|e| e.to_string())?;
        if meta.dtype.as_str() != "BF16" {
            return Err(format!(
                "vision {} has dtype {}, expected BF16",
                vw.patch_conv.name,
                meta.dtype.as_str()
            ));
        }
        let w_bytes = store
            .tensor_bytes(&vw.patch_conv.name)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("vision weight {} missing", vw.patch_conv.name))?;
        let expected = hidden * row_len * 2;
        if w_bytes.len() != expected {
            return Err(format!(
                "vision {} has {} bytes, expected {expected}",
                vw.patch_conv.name,
                w_bytes.len()
            ));
        }
        let zero_bias = vec![0u8; hidden * 2];
        let patch_conv = PackedLinear::from_bf16_bytes(w_bytes, &zero_bias, hidden, row_len);
        let ln_pre = tensor_f32_vec(store, &vw.ln_pre)?;
        Ok(Self {
            patch_conv,
            ln_pre,
            hidden,
            head_dim: vc.head_dim() as usize,
            patch,
            merge,
            row_len,
            max_side: vc.max_image_size as usize,
            rope_theta: vc.rope_theta,
            eps: spec.norm_eps as f32,
        })
    }

    pub fn check_prepared(&self, img: &PreparedImage) -> Result<(), String> {
        if img.row_len != self.row_len || img.pixels.len() != img.n_patches() * self.row_len {
            return Err("prepared image does not match the NemoChonk patch layout".into());
        }
        if img.grid_h == 0
            || img.grid_w == 0
            || img.grid_h % self.merge != 0
            || img.grid_w % self.merge != 0
        {
            return Err(format!(
                "NemoChonk patch grid {}x{} must be positive and divisible by {}",
                img.grid_h, img.grid_w, self.merge
            ));
        }
        if img.height > self.max_side || img.width > self.max_side {
            return Err(format!(
                "NemoChonk image {}x{} exceeds max_image_size {}",
                img.height, img.width, self.max_side
            ));
        }
        Ok(())
    }

    /// Runs `patch_conv` + `ln_pre` on f32 patch rows `[n_patches, row_len]`.
    pub fn embed_rows_f32(
        &self,
        patch_rows: &[f32],
        n_patches: usize,
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Vec<f32> {
        debug_assert_eq!(patch_rows.len(), n_patches * self.row_len);
        let mut x = vec![0.0f32; n_patches * self.hidden];
        gemm_bf16_linear(
            patch_rows,
            &self.patch_conv,
            &mut x,
            n_patches,
            false,
            host_vision_threads(),
            stop,
        );
        rmsnorm_rows_inplace(&mut x, &self.ln_pre, self.hidden, self.eps);
        x
    }
}

// ============================================================================
// On-card Direct vision tower + projector
// ============================================================================

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod card {
    use super::*;
    use crate::engine::{
        direct_vit::{
            AdapterWeights, DirectVit, Form, Hold, LayerWeights, Norm, Patches, Projection, Tower,
            Workspace,
        },
        lane_media::Fault,
    };
    use g2cf_exec::runtime::dag::DagSession;
    use std::sync::Arc;

    type Error = Box<dyn std::error::Error>;

    /// Builds the [`Tower`] description for a NemoChonk checkpoint (Nano or Flash) up to
    /// `max_patches` patches per run (pass `0` to default to `(max_image_size / patch_size)^2`,
    /// e.g. `12,100` patches -> `12,288` slots for 1,540 x 1,540 px).
    pub(crate) fn tower(spec: &NemoChonkSpec, max_patches: u64) -> Result<Tower, String> {
        let vc = spec
            .vision
            .as_ref()
            .ok_or("NemoChonkSpec has no vision_encoder")?;
        let default_max = (vc.max_image_size / vc.patch_size)
            .checked_pow(2)
            .ok_or("vision max patch count overflows")?;
        let max_patches = if max_patches == 0 {
            default_max
        } else {
            max_patches
        };
        Tower::check_patches_wide(max_patches)?;
        let merge_sq = u32::try_from(vc.spatial_merge_size * vc.spatial_merge_size)
            .map_err(|_| "spatial_merge_size^2 overflows u32")?;
        let width = u32::try_from(vc.hidden_size).map_err(|_| "vision hidden_size overflows u32")?;
        let heads = u32::try_from(vc.num_attention_heads)
            .map_err(|_| "vision num_attention_heads overflows u32")?;
        let head_dim = u32::try_from(vc.head_dim()).map_err(|_| "vision head_dim overflows u32")?;
        let mlp = u32::try_from(vc.intermediate_size)
            .map_err(|_| "vision intermediate_size overflows u32")?;
        let dim = u32::try_from(spec.dim).map_err(|_| "decoder dim overflows u32")?;
        let merge_in = u32::try_from(vc.merge_in_dim().map_err(|e| e.to_string())?)
            .map_err(|_| "vision merge_in_dim overflows u32")?;
        if head_dim % 2 != 0 {
            return Err(format!("vision head_dim {head_dim} must be even"));
        }
        if vc.adapter_bias {
            return Err("vision adapter_bias=true is not supported by NemoChonkDirectVision".into());
        }
        Ok(Tower {
            form: Form::PreRmsSwiGlu,
            width,
            heads,
            head_dim,
            // turns = head_dim / 2 => lane(e) = e (exact adjacent-pair interleaved 2-D RoPE)
            turns: head_dim / 2,
            mlp,
            whole: vec![true; vc.num_hidden_layers as usize],
            eps: spec.norm_eps as f32,
            last_norm: vc.add_pre_mm_projector_layer_norm,
            lead: 0,
            gelu_tanh: false,
            clips: false,
            slots: Tower::slots_for_wide(max_patches, merge_sq),
            merge: merge_sq,
            // 3-step projector: patch_merger (8192->2048, linear) -> w_in (2048->dim, GELU) -> w_out (dim->dim)
            adapter: vec![merge_in, width, dim, dim],
            adapter_tanh: vc.projector_gelu_tanh_approximate,
            activations: 1,
            taps: vec![],
        })
    }

    fn projection(store: &SafetensorsStore, spec: &TensorSpec) -> Result<Projection, String> {
        if spec.shape.len() != 2 {
            return Err(format!(
                "vision projection {} expected rank 2, got {:?}",
                spec.name, spec.shape
            ));
        }
        let inputs = spec.shape[1] as usize;
        let bits = tensor_bf16_bits(store, spec)?;
        Projection::new(bits, inputs, Vec::new())
    }

    fn rms_norm(store: &SafetensorsStore, spec: &TensorSpec) -> Result<Norm, String> {
        Ok(Norm {
            weight: tensor_f32_vec(store, spec)?,
            bias: Vec::new(),
        })
    }

    /// Resident NemoChonk vision tower + projector on Gaudi 2 Direct.
    pub struct NemoChonkDirectVision {
        front: Front,
        vit: DirectVit,
        out_hidden: usize,
    }

    impl NemoChonkDirectVision {
        /// HBM bytes needed when owning its own scratch (`Hold::Own`).
        pub fn hbm_bytes(spec: &NemoChonkSpec, max_patches: u64) -> Result<u64, Error> {
            let t = tower(spec, max_patches)?;
            DirectVit::hbm_bytes(&t)
        }

        /// `[weights, scratch]` HBM split.
        pub fn hbm_split(spec: &NemoChonkSpec, max_patches: u64) -> Result<[u64; 2], Error> {
            let t = tower(spec, max_patches)?;
            DirectVit::hbm_split(&t)
        }

        /// `[weights, shared_inputs, borrowed_work]` split for workspace sharing.
        pub(crate) fn hbm_parts(
            spec: &NemoChonkSpec,
            max_patches: u64,
            hold: Hold,
        ) -> Result<[u64; 3], Error> {
            let t = tower(spec, max_patches)?;
            DirectVit::hbm_parts(&t, hold)
        }

        /// Allocates buffers, prepares DAG programs, and uploads all vision weights from
        /// `model_dir` into `session`.
        pub fn load(
            session: &mut DagSession,
            kernels_dir: &Path,
            model_dir: &Path,
            spec: &NemoChonkSpec,
            max_patches: u64,
        ) -> Result<Self, Error> {
            Self::load_in(session, kernels_dir, model_dir, spec, max_patches, None)
        }

        /// Like [`Self::load`], optionally sharing `borrowed` workspace with the text decoder.
        pub(crate) fn load_in(
            session: &mut DagSession,
            kernels_dir: &Path,
            model_dir: &Path,
            spec: &NemoChonkSpec,
            max_patches: u64,
            borrowed: Option<Workspace>,
        ) -> Result<Self, Error> {
            let vw = spec
                .vision_weights
                .as_ref()
                .ok_or("NemoChonkSpec has no vision weights")?;
            let t = tower(spec, max_patches)?;
            let store = SafetensorsStore::open(model_dir).map_err(|e| e.to_string())?;
            let front = Front::load(&store, spec)?;
            let vit = DirectVit::open_in(session, kernels_dir, t, borrowed)?;
            let layer = |i: usize| -> Result<LayerWeights, String> {
                let lw = &vw.layers[i];
                Ok(LayerWeights {
                    norm1: rms_norm(&store, &lw.attention_norm)?,
                    qkv: [
                        projection(&store, &lw.wq)?,
                        projection(&store, &lw.wk)?,
                        projection(&store, &lw.wv)?,
                    ],
                    out: projection(&store, &lw.wo)?,
                    norm2: rms_norm(&store, &lw.ffn_norm)?,
                    up: projection(&store, &lw.w3)?,
                    down: projection(&store, &lw.w2)?,
                    gate: Some(projection(&store, &lw.w1)?),
                    sandwich: None,
                })
            };
            let last_norm = rms_norm(&store, &vw.pre_mm_projector_norm)?;
            let adapter = [
                &vw.patch_merger,
                &vw.adapter_w_in,
                &vw.adapter_w_out,
            ]
            .into_iter()
            .map(|w| Ok(AdapterWeights { projection: projection(&store, w)? }))
            .collect::<Result<Vec<_>, String>>()?;
            vit.load(session, layer, Some(&last_norm), &adapter)?;
            Ok(Self {
                front,
                vit,
                out_hidden: spec.dim as usize,
            })
        }

        pub fn out_hidden(&self) -> usize {
            self.out_hidden
        }

        fn patches_from_prepared(
            &self,
            img: &PreparedImage,
            stop: &(dyn Fn() -> bool + Sync),
        ) -> Patches {
            let n = img.n_patches();
            let rows_f32 = decode_prepared_rows_f32(img, PIXTRAL_MEAN, PIXTRAL_STD);
            let rows = self.front.embed_rows_f32(&rows_f32, n, stop);
            let (cos, sin) = rope_2d_interleaved(
                img.grid_h,
                img.grid_w,
                self.front.head_dim,
                self.front.rope_theta,
            );
            Patches {
                rows,
                cos,
                sin,
                windows: vec![n],
            }
        }

        fn patches_from_chw(
            &self,
            chw: &[f32],
            height: usize,
            width: usize,
            stop: &(dyn Fn() -> bool + Sync),
        ) -> Result<Patches, String> {
            let (gh, gw, patch_rows) = chw_to_patch_rows_f32(chw, height, width, self.front.patch)?;
            let n = gh * gw;
            let rows = self.front.embed_rows_f32(&patch_rows, n, stop);
            let (cos, sin) =
                rope_2d_interleaved(gh, gw, self.front.head_dim, self.front.rope_theta);
            Ok(Patches {
                rows,
                cos,
                sin,
                windows: vec![n],
            })
        }

        /// Encodes prepared images from the shared picture path into f32 decoder embeddings
        /// `[n_tokens, dim]` per image (exact adapter output before final BF16 rounding).
        /// Returns `Ok(None)` if `stop` triggered before a run.
        pub fn encode_f32(
            &self,
            session: &mut DagSession,
            images: &[&PreparedImage],
            stop: &(dyn Fn() -> bool + Sync),
        ) -> Result<Option<Vec<Vec<f32>>>, Error> {
            for img in images {
                self.front.check_prepared(img)?;
            }
            let sizes: Vec<usize> = images.iter().map(|im| im.n_patches()).collect();
            let hidden = self.front.hidden;
            let merge = self.front.merge;
            self.vit.run(
                session,
                &sizes,
                |i| self.patches_from_prepared(images[i], stop),
                |i, rows| {
                    channel_major_merge(rows, images[i].grid_h, images[i].grid_w, hidden, merge)
                },
                stop,
            )
        }

        /// Encodes prepared images into BF16 decoder embeddings `[n_tokens, dim]` per image.
        pub fn encode(
            &self,
            session: &mut DagSession,
            images: &[&PreparedImage],
            stop: &(dyn Fn() -> bool + Sync),
        ) -> Result<Option<Vec<Vec<u16>>>, Error> {
            let Some(rows) = self.encode_f32(session, images, stop)? else {
                return Ok(None);
            };
            Ok(Some(
                rows.into_iter()
                    .map(|v| v.into_iter().map(f32_to_bf16_rne).collect())
                    .collect(),
            ))
        }

        /// Encodes f32 `[3, H, W]` CHW images directly (used to qualify against the 32-bit
        /// processor reference without PNG/BF16 input rounding).
        pub fn encode_chw(
            &self,
            session: &mut DagSession,
            images: &[(&[f32], usize, usize)],
            stop: &(dyn Fn() -> bool + Sync),
        ) -> Result<Option<Vec<Vec<f32>>>, Error> {
            let p = self.front.patch;
            let m = self.front.merge;
            let mut grids = Vec::with_capacity(images.len());
            let mut sizes = Vec::with_capacity(images.len());
            for (idx, &(chw, h, w)) in images.iter().enumerate() {
                if h == 0
                    || w == 0
                    || h > self.front.max_side
                    || w > self.front.max_side
                    || h % (p * m) != 0
                    || w % (p * m) != 0
                {
                    return Err(format!(
                        "vision image {idx} size {h}x{w} invalid (must be nonzero, <= {}, divisible by {})",
                        self.front.max_side,
                        p * m
                    )
                    .into());
                }
                if chw.len() != 3 * h * w {
                    return Err(format!(
                        "vision image {idx} len {} != 3*{h}*{w}",
                        chw.len()
                    )
                    .into());
                }
                let (gh, gw) = (h / p, w / p);
                grids.push((gh, gw));
                sizes.push(gh * gw);
            }
            let hidden = self.front.hidden;
            // Pre-validate patch construction cleanly before invoking `DirectVit::run`.
            let mut built: Vec<std::sync::Mutex<Option<Patches>>> = Vec::with_capacity(images.len());
            for &(chw, h, w) in images {
                if stop() {
                    return Ok(None);
                }
                built.push(std::sync::Mutex::new(Some(self.patches_from_chw(chw, h, w, stop)?)));
            }
            self.vit.run(
                session,
                &sizes,
                |i| built[i].lock().unwrap().take().expect("image encoded once"),
                |i, rows| channel_major_merge(rows, grids[i].0, grids[i].1, hidden, m),
                stop,
            )
        }

        /// Encodes as many leading images as share one card run (shared engine lane interface).
        pub(crate) fn first(
            &self,
            session: &mut DagSession,
            images: &[Arc<PreparedImage>],
        ) -> Result<Vec<Vec<u16>>, Fault> {
            let run = self
                .vit
                .first_run(images)
                .map_err(|e| Fault::Request(e.to_string()))?;
            run.iter()
                .try_for_each(|im| self.front.check_prepared(im))
                .map_err(Fault::Request)?;
            let rows = self
                .encode(session, &run, &|| false)
                .map_err(|e| Fault::Device(e.to_string()))?;
            rows.ok_or_else(|| Fault::Request("the request was cancelled during image encoding".into()))
        }

        /// Releases all prepared DAG programs before closing `session`.
        pub fn release(self, session: &mut DagSession) {
            self.vit.release(session);
        }

        /// Profiles one `[3, H, W]` CHW image across host stem, enter, streamed/split layers,
        /// leave, merge, and adapter.
        #[cfg(test)]
        pub(crate) fn profile_chw(
            &self,
            session: &mut DagSession,
            chw: &[f32],
            height: usize,
            width: usize,
        ) -> Result<(f64, crate::engine::direct_vit::EncodeProfile), Error> {
            let t0 = std::time::Instant::now();
            let patches = self.patches_from_chw(chw, height, width, &|| false)?;
            let front_ms = t0.elapsed().as_secs_f64() * 1e3;
            let gh = height / self.front.patch;
            let gw = width / self.front.patch;
            let hidden = self.front.hidden;
            let merge = self.front.merge;
            let prof = self.vit.profile_one(session, &patches, |rows| {
                channel_major_merge(rows, gh, gw, hidden, merge)
            })?;
            Ok((front_ms, prof))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::vision::MediaLimits;
    use crate::vision::cli::CliImages;
    use crate::vision::media::{MediaItem, MediaRef, RequestMedia, VisionServe};
    use crate::vision::preprocess::{image_target_size, prepare_image as shared_prepare_image};

    fn sample_spec(dim: u64) -> NemoChonkSpec {
        let json = if dim == 3072 {
            crate::engine::nemochonk::spec::tests::NANO_PARAMS
        } else {
            crate::engine::nemochonk::spec::tests::FLASH_PARAMS
        };
        NemoChonkSpec::from_params_json(json).unwrap()
    }

    fn pixtral_vs(dim: u64) -> VisionSpec {
        let spec = sample_spec(dim);
        vision_spec(&spec, None).unwrap()
    }

    fn ppm_url(w: usize, h: usize, data: &[u8]) -> String {
        let mut f = format!("P6\n{w} {h}\n255\n").into_bytes();
        f.extend_from_slice(data);
        format!(
            "data:image/x-portable-pixmap;base64,{}",
            crate::base64::encode(&f)
        )
    }

    #[test]
    fn pixtral_target_size_matches_reference_sizes_and_tower_caps() {
        let max_px = 1540u64 * 1540;
        // Exact sizes verified against mistral-common ImageEncoder (patch=14, merge=2, max=1540):
        let cases = [
            ((56, 56), (56, 56)),
            ((196, 140), (140, 196)),
            ((448, 336), (336, 448)),
            ((300, 500), (504, 308)),
            ((512, 1600), (1540, 504)),
            ((1540, 1540), (1540, 1540)),
            ((3080, 3080), (1540, 1540)),
            ((1, 1), (28, 28)),
            ((28, 29), (56, 28)),
            ((1600, 100), (112, 1540)),
        ];
        for ((w, h), want) in cases {
            assert_eq!(
                pixtral_target_size(w, h, 1540, 28, max_px).unwrap(),
                want,
                "{w}x{h}"
            );
        }
        // When a smaller planned tower caps max_pixels (e.g. 1024 patches = 256 tokens), any image
        // fits within the cap and stays a multiple of 28 on both sides.
        let cap_1024 = 1024u64 * 14 * 14;
        for (w, h) in [(1540, 1540), (4000, 3000), (40_000, 1), (1, 9000)] {
            let (rh, rw) = pixtral_target_size(w, h, 1540, 28, cap_1024).unwrap();
            assert_eq!(rh % 28, 0);
            assert_eq!(rw % 28, 0);
            assert!((rh / 14) * (rw / 14) <= 1024, "{w}x{h} -> {rh}x{rw}");
        }
        assert!(pixtral_target_size(0, 10, 1540, 28, max_px).is_err());
    }

    #[test]
    fn resize_bicubic_f32_preserves_constants_and_keys_overshoot() {
        // Constant color stays constant across identity, shrink, enlarge, and mixed axes.
        for ((sw, sh), (dw, dh)) in [
            ((56, 56), (56, 56)),
            ((100, 80), (56, 28)),
            ((30, 50), (56, 56)),
            ((160, 10), (112, 28)),
        ] {
            let rgb: Vec<u8> = [42u8, 137, 211].repeat(sw * sh);
            let out = resize_bicubic_f32(&rgb, sw, sh, dw, dh);
            assert_eq!(out.len(), dw * dh * 3);
            for px in out.chunks_exact(3) {
                assert!((px[0] - 42.0).abs() < 1e-4);
                assert!((px[1] - 137.0).abs() < 1e-4);
                assert!((px[2] - 211.0).abs() < 1e-4);
            }
        }
        // Sharp 0 -> 255 step edge exhibits Keys a = -0.75 negative/positive cubic overshoots
        // (`-0.09375 * 255 = -23.90625` and `1.09375 * 255 = 278.90625` in 1-D), and our 16-bit
        // Q9.7 pixel code preserves them without clamping.
        let mut step = vec![0u8; 4 * 1 * 3];
        step[2 * 3] = 255;
        step[3 * 3] = 255;
        let up = resize_bicubic_f32(&step, 4, 1, 8, 1);
        let min_v = up.iter().step_by(3).copied().fold(f32::INFINITY, f32::min);
        let max_v = up.iter().step_by(3).copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(min_v < -5.0, "expected unclamped negative cubic lobe, got {min_v}");
        assert!(max_v > 260.0, "expected unclamped positive cubic lobe, got {max_v}");
        for &v in &[-113.55f32, -50.95, 0.0, 127.0, 255.0, 305.99, 368.55] {
            let code = encode_pixel_u16(v);
            let back = f32::from(code) * (1.0 / 128.0) - 128.0;
            assert!((back - v).abs() <= 0.5 / 128.0 + 1e-5, "v={v} -> back={back}");
        }
    }

    #[test]
    fn expand_pixtral_ids_handles_single_adjacent_and_already_expanded() {
        let (img, brk, end) = (10, 12, 13);
        // Single 2x3 image
        let out = expand_pixtral_ids(&[1, 3, img, 4], &[(2, 3)], img, brk, end).unwrap();
        assert_eq!(out, vec![1, 3, img, img, img, brk, img, img, img, end, 4]);
        // Re-expanding an already-expanded prompt is idempotent
        assert_eq!(
            expand_pixtral_ids(&out, &[(2, 3)], img, brk, end).unwrap(),
            out
        );
        // Adjacent unexpanded images `[IMG][IMG]` with no separator between them
        let adj = expand_pixtral_ids(&[1, img, img, 2], &[(1, 2), (2, 1)], img, brk, end).unwrap();
        assert_eq!(adj, vec![1, img, img, end, img, brk, img, end, 2]);
        assert_eq!(
            expand_pixtral_ids(&adj, &[(1, 2), (2, 1)], img, brk, end).unwrap(),
            adj
        );
        // Mismatched counts or corrupted expanded grid are refused
        assert!(expand_pixtral_ids(&[1, img, 2], &[(1, 1), (1, 1)], img, brk, end).is_err());
        assert!(expand_pixtral_ids(&[1, img, img, 2], &[(1, 1)], img, brk, end).is_err());
        assert!(expand_pixtral_ids(&[1, img, img, brk, img, end], &[(2, 2)], img, brk, end).is_err());
    }

    #[test]
    fn channel_major_merge_and_2d_rope_match_exact_formulas() {
        // 2x2 patches, hidden=2: values [p0=(1,2), p1=(3,4), p2=(5,6), p3=(7,8)]
        // Channel-major unfold: ch0=[1,3,5,7], ch1=[2,4,6,8]
        let rows = vec![1u16, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(
            channel_major_merge(&rows, 2, 2, 2, 2),
            vec![1, 3, 5, 7, 2, 4, 6, 8]
        );

        let (cos, sin) = rope_2d_interleaved(2, 3, 8, 10000.0);
        // head_dim=8 => half_d=4, qtr_d=2. Patch (0,0) has cos=1, sin=0 everywhere.
        assert_eq!(&cos[0..4], &[1.0, 1.0, 1.0, 1.0]);
        assert_eq!(&sin[0..4], &[0.0, 0.0, 0.0, 0.0]);
        // Patch (1, 2) -> idx = 1*3 + 2 = 5: row angles use base_freqs[0, 2], col uses [1, 3]
        let f = |k: usize| 1.0 / 10000.0f64.powf((2 * k) as f64 / 8.0);
        assert!((cos[5 * 4] - (1.0 * f(0)).cos() as f32).abs() < 1e-6);
        assert!((sin[5 * 4 + 1] - (1.0 * f(2)).sin() as f32).abs() < 1e-6);
        assert!((cos[5 * 4 + 2] - (2.0 * f(1)).cos() as f32).abs() < 1e-6);
        assert!((sin[5 * 4 + 3] - (2.0 * f(3)).sin() as f32).abs() < 1e-6);
    }

    #[test]
    fn shared_vision_pipeline_prepares_and_expands_pixtral_images_up_to_1540px() {
        for dim in [3072u64, 5632] {
            let vs = pixtral_vs(dim);
            assert_eq!(vs.processor.alpha_rule(), crate::vision::decode::AlphaRule::White);
            assert_eq!(vs.out_hidden, dim);
            assert_eq!(vs.patch_row(), 3 * 14 * 14);
            assert_eq!(image_target_size(1540, 1540, &vs).unwrap(), (1540, 1540));

            // Full 1540x1540 tower budget (12,100 patches = 3,025 image tokens)
            let serve = VisionServe::new(vs.clone(), 12_100, 8192, MediaLimits::default()).unwrap();
            let a = MediaRef::Image(ppm_url(56, 56, &vec![128u8; 56 * 56 * 3]).into());
            let b = MediaRef::Image(ppm_url(300, 500, &vec![64u8; 300 * 500 * 3]).into());
            let sized = RequestMedia::prepare(&[a.clone(), b.clone()], &serve, false).unwrap();
            let full = RequestMedia::prepare(&[a, b], &serve, true).unwrap();
            assert!(sized.matches_pixels(&full));
            // 56x56 -> 2x2 = 4 img tokens; 300x500 -> 504x308 -> 18x11 = 198 img tokens
            assert_eq!(full.counts().images, 2);
            assert_eq!(full.counts().tokens, 4 + 198);
            assert_eq!(full.counts().patches, 16 + 792);

            let text = full.expand_text("Look [IMG] and [IMG]!").unwrap();
            assert_eq!(text, "Look [IMG] and [IMG]!");
            let ids = full.expand_ids(&[1, 10, 42, 10, 2], &vs).unwrap();
            // 2x2 grid -> 2*(2+1)=6 tokens; 18x11 grid -> 18*(11+1)=216 tokens
            assert_eq!(ids.len(), 3 + 6 + 216);
            assert_eq!(ids.iter().filter(|&&t| t == 10).count(), 4 + 198);
            assert_eq!(ids.iter().filter(|&&t| t == 12).count(), 1 + 17);
            assert_eq!(ids.iter().filter(|&&t| t == 13).count(), 2);

            // CLI shared helper matches RequestMedia identically
            let imgs: Vec<PreparedImage> = full
                .items
                .into_iter()
                .filter_map(|it| match it {
                    MediaItem::Image(im) => Some(im),
                    _ => None,
                })
                .collect();
            let cli = CliImages { spec: vs.clone(), images: imgs };
            assert_eq!(cli.with_placeholders("Describe"), "[IMG][IMG]Describe");
            assert_eq!(cli.expand_prompt(&[1, 10, 42, 10, 2]).unwrap(), ids);

            // Max-resolution 1540x1540 image through shared prepare_image
            let big = RgbImage::from_raw(1540, 1540, vec![200u8; 1540 * 1540 * 3]).unwrap();
            let prep = shared_prepare_image(&big, &vs).unwrap();
            assert_eq!((prep.grid_h, prep.grid_w), (110, 110));
            assert_eq!((prep.n_patches(), prep.n_tokens()), (12_100, 3_025));
            assert_eq!(prep.pixels.len(), 12_100 * 588);

            // Unresized integer pixels round-trip bit-exact through PreparedImage 16-bit codes,
            // and resized float pixels stay within 5e-5 of f32 patch_rows_f32.
            let unresized = RgbImage::from_raw(
                56,
                56,
                (0..56 * 56 * 3).map(|i| ((i * 37) % 256) as u8).collect(),
            )
            .unwrap();
            let p_unr = shared_prepare_image(&unresized, &vs).unwrap();
            let (_, _, f_unr) = patch_rows_f32(&unresized, &vs).unwrap();
            let d_unr = decode_prepared_rows_f32(&p_unr, vs.image_mean, vs.image_std);
            assert_eq!(d_unr, f_unr, "unresized pixels must round-trip bit-exact");

            let resized_src = RgbImage::from_raw(
                37,
                61,
                (0..37 * 61 * 3).map(|i| ((i * 53) % 256) as u8).collect(),
            )
            .unwrap();
            let p_res = shared_prepare_image(&resized_src, &vs).unwrap();
            let (_, _, f_res) = patch_rows_f32(&resized_src, &vs).unwrap();
            let d_res = decode_prepared_rows_f32(&p_res, vs.image_mean, vs.image_std);
            let max_diff = d_res
                .iter()
                .zip(&f_res)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 8e-5, "resized 16-bit code max_diff={max_diff}");
        }
    }

    #[test]
    fn exif_orientation_rotates_before_counting_pixtral_tokens_and_kept_keys_on_resized_size() {
        use crate::vision::decode::{decode_image_with, AlphaRule, DecodeLimits};
        use crate::vision::kept::KeptImages;

        // Build a minimal valid baseline JPEG (`196x140` stored) with EXIF orientation = 6
        // (90 deg CW -> displayed `140x196`). Shared decode MUST rotate before Pixtral target
        // sizing and `[IMG]` grid expansion so `grid_h x grid_w` is `14 x 10` (7x5 tokens), NOT
        // `10 x 14` (5x7 tokens)!
        let vs = pixtral_vs(3072);
        // Reuse the repo's WebP EXIF orientation test fixture helper: construct a tiny PNG with
        // an `eXIf` chunk carrying big-endian TIFF orientation = 6 (90 deg CW) on a 196x140 image.
        let mut raw_png = Vec::new();
        {
            // Minimal valid uncompressed PNG (`196x140` RGB8) + `eXIf` chunk with orientation 6.
            fn crc32(data: &[u8]) -> u32 {
                let mut c = 0xffff_ffffu32;
                for &b in data {
                    c ^= u32::from(b);
                    for _ in 0..8 {
                        c = if c & 1 != 0 { (c >> 1) ^ 0xedb8_8320 } else { c >> 1 };
                    }
                }
                !c
            }
            fn chunk(out: &mut Vec<u8>, ty: &[u8; 4], data: &[u8]) {
                out.extend_from_slice(&(data.len() as u32).to_be_bytes());
                let start = out.len();
                out.extend_from_slice(ty);
                out.extend_from_slice(data);
                let crc = crc32(&out[start..]);
                out.extend_from_slice(&crc.to_be_bytes());
            }
            raw_png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
            let mut ihdr = Vec::new();
            ihdr.extend_from_slice(&196u32.to_be_bytes());
            ihdr.extend_from_slice(&140u32.to_be_bytes());
            ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB
            chunk(&mut raw_png, b"IHDR", &ihdr);
            // Big-endian TIFF IFD with 1 entry: tag 0x0112 (Orientation), SHORT (3), count 1, value 6.
            let exif: [u8; 26] = [
                b'M', b'M', 0, 42, 0, 0, 0, 8, // header -> IFD at offset 8
                0, 1, // 1 entry
                0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, // Orientation = 6
                0, 0, 0, 0, // next IFD = 0
            ];
            chunk(&mut raw_png, b"eXIf", &exif);
            // Uncompressed zlib stream (stored blocks <= 65535 bytes) of 140 scanlines (1 filter byte + 196*3 RGB).
            let mut raw = Vec::with_capacity(140 * (1 + 196 * 3));
            for y in 0..140u8 {
                raw.push(0); // filter None
                for x in 0..196u8 {
                    raw.extend_from_slice(&[x, y, 42]);
                }
            }
            let mut zlib = vec![0x78u8, 0x01];
            let mut off = 0usize;
            while off < raw.len() {
                let take = (raw.len() - off).min(65535);
                let last = u8::from(off + take == raw.len());
                zlib.push(last);
                let len = take as u16;
                zlib.extend_from_slice(&len.to_le_bytes());
                zlib.extend_from_slice(&(!len).to_le_bytes());
                zlib.extend_from_slice(&raw[off..off + take]);
                off += take;
            }
            let (mut s1, mut s2) = (1u32, 0u32);
            for &b in &raw {
                s1 = (s1 + u32::from(b)) % 65521;
                s2 = (s2 + s1) % 65521;
            }
            zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
            chunk(&mut raw_png, b"IDAT", &zlib);
            chunk(&mut raw_png, b"IEND", &[]);
        }

        let decoded = decode_image_with(&raw_png, &DecodeLimits { max_pixels: 1 << 24 }, AlphaRule::White).unwrap();
        assert_eq!((decoded.width, decoded.height), (140, 196), "EXIF=6 must swap 196x140 -> 140x196");
        let prep = shared_prepare_image(&decoded, &vs).unwrap();
        assert_eq!((prep.height, prep.width), (196, 140));
        assert_eq!((prep.grid_h, prep.grid_w), (14, 10));
        let (th, tw) = (prep.grid_h / prep.merge, prep.grid_w / prep.merge);
        assert_eq!((th, tw), (7, 5));
        let expanded = expand_pixtral_ids(&[1, 10, 2], &[(th, tw)], 10, 12, 13).unwrap();
        assert_eq!(expanded.iter().filter(|&&t| t == 10).count(), 35);
        assert_eq!(expanded.iter().filter(|&&t| t == 12).count(), 6); // 7 rows => 6 breaks + 1 end
        assert_eq!(expanded.iter().filter(|&&t| t == 13).count(), 1);

        // KeptImages cache key checks BOTH pixel content AND post-resize dimensions (`PartialEq`).
        let mut kept = KeptImages::default();
        let mut encodes = 0usize;
        let (_, r0) = kept.rows::<String>(vec![prep.clone()], |m| {
            encodes += m.len();
            Ok(vec![vec![1u16; 35]; m.len()])
        }).unwrap();
        assert_eq!((encodes, r0), (1, 0));
        // Same content + same resized dimensions -> cache hit!
        let (_, r1) = kept.rows::<String>(vec![prep.clone()], |m| {
            encodes += m.len();
            Ok(vec![vec![2u16; 35]; m.len()])
        }).unwrap();
        assert_eq!((encodes, r1), (1, 1));
        // Different resized dimensions (e.g. rotated or re-capped) -> cache miss!
        let mut other_size = prep.clone();
        other_size.grid_h = 10;
        other_size.grid_w = 14;
        other_size.height = 140;
        other_size.width = 196;
        let (_, r2) = kept.rows::<String>(vec![other_size], |m| {
            encodes += m.len();
            Ok(vec![vec![3u16; 35]; m.len()])
        }).unwrap();
        assert_eq!((encodes, r2), (2, 0));
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn direct_tower_geometry_works_for_both_nano_and_flash_up_to_1540px() {
        for dim in [3072u64, 5632] {
            let spec = sample_spec(dim);
            let t = card::tower(&spec, 0).unwrap();
            assert_eq!(t.form, crate::engine::direct_vit::Form::PreRmsSwiGlu);
            assert_eq!((t.width, t.heads, t.head_dim, t.turns, t.mlp), (2048, 16, 128, 64, 6144));
            assert_eq!(t.whole.len(), 30);
            assert_eq!(t.slots, 12_288);
            assert_eq!(t.tokens(), 3_072);
            assert_eq!(t.adapter, vec![8192, 2048, dim as u32, dim as u32]);
            let bytes = card::NemoChonkDirectVision::hbm_bytes(&spec, 0).unwrap();
            let [w, s] = card::NemoChonkDirectVision::hbm_split(&spec, 0).unwrap();
            assert_eq!(w + s, bytes);
            assert!(w > (3u64 << 30) && bytes < (12u64 << 30), "dim={dim}: w={w}, total={bytes}");
        }
    }

    /// Card qualification of the NemoChonk Direct vision tower & projector (Nano and optionally
    /// Flash) against the 32-bit processor reference dumps (`GAUDIUM_NEMO_REF_DIR`,
    /// `GAUDIUM_NEMO_INPUTS_DIR`, `GAUDIUM_NEMO_MODEL`, `GAUDIUM_KERNELS`, `GAUDIUM_H6`).
    ///
    /// Exercises:
    /// 1. Single-image f32 CHW inputs across sizes up to 1,540 x 1,540 px (12,100 patches ->
    ///    3,025 merged tokens) compared against 32-bit reference `*_emb.npy`.
    /// 2. Multi-image batch (`[tiny_56x56, rect_196x140, med_448x336, odd_300x500]`) in a single
    ///    run, verifying bit-exact isolation against single-image outputs and accuracy vs ref.
    /// 3. Full shared picture path (`decode_image_with(..., AlphaRule::White)` -> `prepare_image`
    ///    -> `NemoChonkDirectVision::encode_f32`) on the actual `.png` files.
    ///
    /// Run once per model directory (`GAUDIUM_NEMO_MODEL` + `GAUDIUM_NEMO_REF_DIR`) to qualify
    /// both Nano (`dim = 3072`) and Flash (`dim = 5632`).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "needs the card"]
    fn card_vision_matches_32bit_reference() {
        use crate::engine::direct_vit::card_tests::{path, with_room};
        use crate::engine::nemochonk::reference::dump::read_npy_f32;
        use crate::vision::decode::{decode_image_with, DecodeLimits};

        fn stats(got: &[f32], want: &[f32], dim: usize) -> (f64, f64, f32, f64, usize) {
            assert_eq!(got.len(), want.len());
            let mut mean_cos = 0.0f64;
            let mut min_cos = 1.0f64;
            let mut max_abs = 0.0f32;
            let mut sq_err = 0.0f64;
            let mut nans = 0usize;
            let rows = got.len() / dim;
            for (g, w) in got.chunks_exact(dim).zip(want.chunks_exact(dim)) {
                let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
                for (&a, &b) in g.iter().zip(w) {
                    if !a.is_finite() {
                        nans += 1;
                    }
                    let (af, bf) = (f64::from(a), f64::from(b));
                    dot += af * bf;
                    na += af * af;
                    nb += bf * bf;
                    let d = (a - b).abs();
                    if d > max_abs {
                        max_abs = d;
                    }
                    sq_err += (af - bf) * (af - bf);
                }
                let cos = dot / (na.sqrt() * nb.sqrt());
                mean_cos += cos;
                if cos < min_cos {
                    min_cos = cos;
                }
            }
            (
                mean_cos / rows as f64,
                min_cos,
                max_abs,
                (sq_err / got.len() as f64).sqrt(),
                nans,
            )
        }

        let model_dir = path("GAUDIUM_NEMO_MODEL");
        let kernels_dir = path("GAUDIUM_KERNELS");
        let ref_dir = path("GAUDIUM_NEMO_REF_DIR");
        let inputs_dir = path("GAUDIUM_NEMO_INPUTS_DIR");

        let spec = NemoChonkSpec::from_dir(&model_dir).unwrap();
        let vs = vision_spec_from_dir(&model_dir).unwrap();
        let dim = spec.dim as usize;
        let max_patches: u64 = std::env::var("GAUDIUM_NEMO_MAX_PATCHES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let hbm = card::NemoChonkDirectVision::hbm_bytes(&spec, max_patches).unwrap();
        eprintln!(
            "[nemo-vit-card] model={} dim={dim} hbm={:.2} MiB",
            model_dir.display(),
            hbm as f64 / (1024.0 * 1024.0)
        );

        let all_names = [
            "tiny_56x56",
            "rect_196x140",
            "med_448x336",
            "odd_300x500",
            "tall_512x1600",
            "max_1540x1540",
        ];
        let mut cases = Vec::new();
        for name in all_names {
            let ref_path = ref_dir.join("vision").join(format!("{name}_emb.npy"));
            let inp_path = inputs_dir.join(format!("{name}.npy"));
            if ref_path.is_file() && inp_path.is_file() {
                let inp = read_npy_f32(&inp_path).unwrap();
                let rf = read_npy_f32(&ref_path).unwrap();
                assert_eq!(inp.shape.len(), 3);
                assert_eq!(inp.shape[0], 3);
                assert_eq!(rf.shape.len(), 2);
                assert_eq!(rf.shape[1], dim);
                let png_path = inputs_dir.join(format!("{name}.png"));
                cases.push((name, inp.shape[1], inp.shape[2], inp.data, rf.data, png_path));
            }
        }
        assert!(
            !cases.is_empty(),
            "no vision reference dumps found under {}",
            ref_dir.display()
        );

        with_room(&model_dir, hbm, false, |session, live| {
            live.set_phase("loading", "loading NemoChonk Direct vision tower");
            let t_load = std::time::Instant::now();
            let vit = card::NemoChonkDirectVision::load(
                session,
                &kernels_dir,
                &model_dir,
                &spec,
                max_patches,
            )
            .unwrap();
            eprintln!(
                "[nemo-vit-card] loaded tower + prepared all slot programs in {:.2} s",
                t_load.elapsed().as_secs_f64()
            );
            live.set_phase("prefill", "qualifying NemoChonk vision tower");

            // 1. Single-image f32 CHW inputs vs 32-bit reference
            let mut single_outs: Vec<(&str, Vec<f32>)> = Vec::new();
            for (name, h, w, chw, want, _) in &cases {
                let patches = (h / 14) * (w / 14);
                let t0 = std::time::Instant::now();
                let got = vit
                    .encode_chw(session, &[(chw.as_slice(), *h, *w)], &|| false)
                    .unwrap()
                    .unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                let (mean_cos, min_cos, max_abs, rmse, nans) = stats(&got[0], want, dim);
                eprintln!(
                    "[nemo-vit-card] CHW single {name:14} ({h:4}x{w:<4}, {patches:5} patches -> {:4} tok): \
                     {ms:7.2} ms | mean_cos={mean_cos:.7} min_cos={min_cos:.7} rmse={rmse:.5} max_abs={max_abs:.4} nans={nans}",
                    want.len() / dim
                );
                assert_eq!(nans, 0, "{name}: NaN detected");
                assert!(mean_cos > 0.999, "{name}: mean_cos {mean_cos} <= 0.999");
                assert!(min_cos > 0.95, "{name}: min_cos {min_cos} <= 0.95");
                assert!(rmse < 0.005, "{name}: rmse {rmse} >= 0.005");
                single_outs.push((name, got.into_iter().next().unwrap()));
            }

            // 2. Multi-image batch in one card run (first 4 images <= 4096 slots -> 1 run of 2048)
            let batch_cnt = cases.len().min(4);
            if batch_cnt >= 2 {
                let batch_in: Vec<(&[f32], usize, usize)> = cases[..batch_cnt]
                    .iter()
                    .map(|(_, h, w, chw, _, _)| (chw.as_slice(), *h, *w))
                    .collect();
                let t0 = std::time::Instant::now();
                let got = vit.encode_chw(session, &batch_in, &|| false).unwrap().unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                eprintln!(
                    "[nemo-vit-card] CHW multi-image batch ({batch_cnt} images in one run): {ms:.2} ms"
                );
                for i in 0..batch_cnt {
                    let name = cases[i].0;
                    let bit_diffs = got[i]
                        .iter()
                        .zip(&single_outs[i].1)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    let (mean_cos, min_cos, max_abs, rmse, nans) =
                        stats(&got[i], &cases[i].4, dim);
                    eprintln!(
                        "[nemo-vit-card]   batch[{i}] {name:14}: bit_diffs_vs_single={bit_diffs} \
                         mean_cos={mean_cos:.7} min_cos={min_cos:.7} rmse={rmse:.5} max_abs={max_abs:.4} nans={nans}"
                    );
                    assert_eq!(nans, 0);
                    assert_eq!(bit_diffs, 0, "batch {name}: {bit_diffs} bit diffs vs single");
                    assert!(mean_cos > 0.999, "batch {name}: mean_cos {mean_cos}");
                    assert!(min_cos > 0.95, "batch {name}: min_cos {min_cos}");
                    assert!(rmse < 0.005, "batch {name}: rmse {rmse}");
                }
            }

            // 3. Full shared picture path: PNG -> decode_image_with(AlphaRule::White) ->
            //    prepare_image (unclamped Keys a=-0.75 bicubic) -> encode_f32 vs 32-bit reference.
            //    EVERY PNG — both exact-grid AND resized (`odd_300x500`, `tall_512x1600`) — must
            //    match the publisher-reference 32-bit embeddings (`mean_cos > 0.999`).
            let limits = DecodeLimits { max_pixels: 1 << 24 };
            let mut prepared = Vec::new();
            for (name, _, _, _, want, png_path) in &cases {
                if !png_path.is_file() {
                    continue;
                }
                let bytes = std::fs::read(png_path).unwrap();
                let rgb = decode_image_with(&bytes, &limits, vs.processor.alpha_rule()).unwrap();
                let prep = shared_prepare_image(&rgb, &vs).unwrap();
                let resized = (rgb.height, rgb.width) != (prep.height, prep.width);
                prepared.push((*name, prep, want.as_slice(), resized));
            }
            if !prepared.is_empty() {
                let refs: Vec<&PreparedImage> = prepared.iter().map(|(_, p, _, _)| p).collect();
                let t0 = std::time::Instant::now();
                let got = vit.encode_f32(session, &refs, &|| false).unwrap().unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                eprintln!(
                    "[nemo-vit-card] PNG shared-path ({} images): {ms:.2} ms total",
                    prepared.len()
                );
                for (i, (name, prep, want, resized)) in prepared.iter().enumerate() {
                    let (mean_cos, min_cos, max_abs, rmse, nans) = stats(&got[i], want, dim);
                    eprintln!(
                        "[nemo-vit-card]   PNG {name:14} ({}x{} -> {}x{}, {} patches, resized={resized}): \
                         vs_ref mean_cos={mean_cos:.7} min_cos={min_cos:.7} rmse={rmse:.5} max_abs={max_abs:.4} nans={nans}",
                        prep.src_width, prep.src_height, prep.height, prep.width, prep.n_patches()
                    );
                    assert_eq!(nans, 0, "PNG {name}: NaN detected");
                    assert!(mean_cos > 0.999, "PNG {name} (resized={resized}): mean_cos {mean_cos} <= 0.999");
                    assert!(min_cos > 0.95, "PNG {name} (resized={resized}): min_cos {min_cos} <= 0.95");
                    assert!(rmse < 0.005, "PNG {name} (resized={resized}): rmse {rmse} >= 0.005");
                }
            }

            vit.release(session);
        });
    }

    /// Profiles where wall time goes across common image resolutions (~0.5 MP, 1 MP, 1.5 MP,
    /// 2 MP, and max 1,540 x 1,540 px = 2.37 MP) on a card (`GAUDIUM_NEMO_MODEL`,
    /// `GAUDIUM_KERNELS`, `GAUDIUM_H6`).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "needs the card"]
    fn card_vision_profile_sizes() {
        use crate::engine::direct_vit::card_tests::{path, with_room};

        let model_dir = path("GAUDIUM_NEMO_MODEL");
        let kernels_dir = path("GAUDIUM_KERNELS");
        let spec = NemoChonkSpec::from_dir(&model_dir).unwrap();
        let hbm = card::NemoChonkDirectVision::hbm_bytes(&spec, 0).unwrap();
        eprintln!(
            "[nemo-vit-prof] model={} dim={} hbm={:.2} MiB",
            model_dir.display(),
            spec.dim,
            hbm as f64 / (1024.0 * 1024.0)
        );
        // Common 28px-aligned sizes spanning 0.5 MP -> 2.37 MP (max 1540x1540).
        let sizes: &[(&str, usize, usize)] = &[
            ("0.5MP_784x644", 644, 784),
            ("1.0MP_1008x1008", 1008, 1008),
            ("1.5MP_1260x1176", 1176, 1260),
            ("2.0MP_1400x1400", 1400, 1400),
            ("2.4MP_1540x1540", 1540, 1540),
        ];

        with_room(&model_dir, hbm, false, |session, live| {
            live.set_phase("loading", "loading NemoChonk Direct vision tower for profiling");
            let vit = card::NemoChonkDirectVision::load(session, &kernels_dir, &model_dir, &spec, 0)
                .unwrap();
            live.set_phase("prefill", "profiling NemoChonk vision tower across sizes");

            for &(label, h, w) in sizes {
                let chw = vec![0.25f32; 3 * h * w];
                // Warmup one call, then measure end-to-end & per-phase breakdown.
                let _ = vit
                    .encode_chw(session, &[(chw.as_slice(), h, w)], &|| false)
                    .unwrap()
                    .unwrap();
                let t_e2e = std::time::Instant::now();
                let _ = vit
                    .encode_chw(session, &[(chw.as_slice(), h, w)], &|| false)
                    .unwrap()
                    .unwrap();
                let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1e3;
                let (front_ms, p) = vit.profile_chw(session, &chw, h, w).unwrap();
                eprintln!(
                    "[nemo-vit-prof] {label:16} ({h:4}x{w:<4}, {:5}p / {:5}s): e2e={e2e_ms:7.1}ms | \
                     front={front_ms:5.1} enter={:5.1} layers_stream={:6.1} \
                     [start={:4.1} fetch={:5.1} proj={:5.1} attn={:6.1} fin={:5.1}] \
                     leave={:4.1} merge={:4.1} adapt={:5.1}",
                    p.patches,
                    p.slots,
                    p.enter_ms,
                    p.layers_streamed_ms,
                    p.start_ms,
                    p.fetch_ms,
                    p.proj_ms,
                    p.attn_ms,
                    p.finish_ms,
                    p.leave_ms,
                    p.merge_ms,
                    p.adapt_ms,
                );
            }
            vit.release(session);
        });
    }

    #[test]
    fn pixtral_image_positions_maps_multi_image_grids_and_rejects_mismatches() {
        let spec = crate::engine::nemochonk::spec::tests::nano_spec_for_tests();
        let vs = vision_spec(&spec, None).unwrap();
        let make = |rows: usize, cols: usize| -> PreparedImage {
            let side = (vs.patch * vs.merge) as usize;
            let mut im = PreparedImage::sized((cols * side, rows * side), cols * side, rows * side, &vs);
            im.pixels = vec![0u16; im.n_patches() * vs.patch_row() as usize];
            im
        };
        let im0 = make(2, 3); // 6 tokens: 2 rows of 3
        let im1 = make(1, 2); // 2 tokens: 1 row of 2
        let raw = vec![1, 3, vs.image_token_id, 42, vs.image_token_id, 4];
        let expanded = expand_pixtral_ids(&raw, &[(2, 3), (1, 2)], 10, 12, 13).unwrap();
        // expanded = [1, 3,  10,10,10,12, 10,10,10,13,  42,  10,10,13,  4]
        let pos = pixtral_image_positions(&expanded, &vs, &[im0.clone(), im1.clone()]).unwrap();
        assert_eq!(pos, vec![2, 3, 4, 6, 7, 8, 11, 12]);
        assert!(pos.iter().all(|&p| expanded[p as usize] == 10));
        // Empty images with clean text prompt succeeds; stray [IMG] fails.
        assert!(pixtral_image_positions(&[1, 3, 42, 4], &vs, &[]).unwrap().is_empty());
        assert!(pixtral_image_positions(&expanded, &vs, &[]).is_err());
        // Missing image or broken delimiter fails cleanly.
        assert!(pixtral_image_positions(&expanded, &vs, &[im0.clone()]).is_err());
        let mut bad = expanded.clone();
        bad[5] = 99; // corrupt [IMG_BREAK]
        assert!(pixtral_image_positions(&bad, &vs, &[im0, im1]).is_err());
    }
}

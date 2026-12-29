//! Image input of Inkling 2: the checkpoint's vision tower as a description, its host preprocessing and
//! its weights from either kind of file. `direct::image` runs the tower.
//!
//! What the tower is (the checkpoint's `vision_config` and processor, read from the reference
//! implementation): no resize; an image is padded at its bottom and right to whole 40 x 40 tiles
//! (the pad value is -1 on the 0..255 scale) and normalised `(x - 127.5) / 127.5`; one image
//! token per tile; each tile is four 20 x 20 patches of 1200 values (y, x, channel) through a
//! bias-free linear to 1024; a learned 32 x 32 position table resampled bilinearly to the patch
//! grid; a class token in front of each image; a pre-LayerNorm; 23 pre-norm encoder layers with
//! layer scale, 16 heads of 64 with biases, a 2-D axial rotary code on interleaved pairs, an exact
//! GELU MLP 1024-4096-1024; no final norm; the class token dropped; four patches of a tile
//! concatenated (4096) through linear, exact GELU, linear to one 2304-wide embedding per token,
//! which replaces one placeholder row of the prompt.

use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::json::{parse_json, JsonValue};
use crate::model_spec::checked_layers;
use crate::safetensors::SafetensorsStore;
use crate::verified::ikv_side;
use crate::vision::preprocess::{PreparedImage, RgbImage};
use crate::vision::{ImageProcessor, VisionSpec};

/// The reference configuration's image placeholder when `config.json` names none.
pub const DEFAULT_IMAGE_TOKEN_ID: i32 = 200_054;
const DEFAULT_IMAGE_TOKEN: &str = "<|unused_200054|>";
/// The template's marker in front of an image's placeholder.
const CONTENT_IMAGE: &str = "<|content_image|>";
const CONTENT_TEXT: &str = "<|content_text|>";

// ============================================================================
// Configuration
// ============================================================================

fn vision_config(root: &JsonValue) -> Option<&JsonValue> {
    root.get("vision_config")
        .filter(|v| v.as_object().is_some())
}

/// Whether a `config.json` describes an Inkling 2 vision tower.
pub fn is_inkling2_vision(config_json: &str) -> bool {
    parse_json(config_json).ok().is_some_and(|root| {
        vision_config(&root)
            .and_then(|vc| vc.get("model_type"))
            .and_then(JsonValue::as_str)
            == Some("inkling2_vision")
    })
}

/// Geometry of the tower, from `vision_config` (missing keys take the reference
/// configuration's defaults).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IkvDims {
    pub hid: u64,
    pub layers: u64,
    pub nh: u64,
    pub dh: u64,
    pub inter: u64,
    pub patch: u64,
    pub merge: u64,
    pub grid: u64,
    pub proj: u64,
    pub out: u64,
    pub channels: u64,
    pub eps: f32,
    pub theta: f64,
}

impl IkvDims {
    pub fn from_config_json(config_json: &str) -> Result<Self, String> {
        let root = parse_json(config_json).map_err(|e| format!("config.json: {e}"))?;
        let vc = vision_config(&root).ok_or("config.json has no vision_config")?;
        let u = |k: &str, d: u64| vc.get(k).and_then(JsonValue::as_u64).unwrap_or(d);
        let hid = u("hidden_size", 1024);
        let ratio = vc
            .get("mlp_ratio")
            .and_then(JsonValue::as_f64)
            .unwrap_or(4.0);
        let inter = vc
            .get("intermediate_size")
            .and_then(JsonValue::as_u64)
            .unwrap_or((hid as f64 * ratio) as u64);
        let nh = u("num_attention_heads", 16);
        let theta = vc
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .and_then(JsonValue::as_f64)
            .or_else(|| vc.get("rope_theta").and_then(JsonValue::as_f64))
            .unwrap_or(FAMILY.rope_theta);
        let d = Self {
            hid,
            layers: u("num_hidden_layers", 23),
            nh,
            dh: if nh > 0 { hid / nh } else { 0 },
            inter,
            patch: vc
                .get("native_patch_size")
                .or_else(|| vc.get("patch_size"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(20),
            merge: vc
                .get("adapter_merge_size")
                .or_else(|| vc.get("spatial_merge_size"))
                .and_then(JsonValue::as_u64)
                .unwrap_or(2),
            grid: u("posemb_grid_size", 32),
            proj: u("projection_hidden_dim", 4096),
            out: u("text_hidden_size", 4608),
            channels: u("num_channels", FAMILY.channels),
            eps: vc
                .get("layer_norm_eps")
                .and_then(JsonValue::as_f64)
                .unwrap_or(1e-5) as f32,
            theta,
        };
        if vc.get("projector_bias").and_then(JsonValue::as_bool) == Some(true) {
            return Err(
                "vision_config.projector_bias: a merger with biases is not supported".into(),
            );
        }
        if let Some(act) = vc.get("hidden_act").and_then(JsonValue::as_str) {
            if act != "gelu" {
                return Err(format!(
                    "vision_config.hidden_act {act}: only the exact GELU is supported"
                ));
            }
        }
        d.validate()?;
        Ok(d)
    }

    pub(crate) fn validate(&self) -> Result<(), String> {
        checked_layers("vision_config: num_hidden_layers", self.layers)?;
        if self.hid == 0 || self.layers == 0 || self.nh == 0 || self.inter == 0 || self.proj == 0 {
            return Err("vision_config: sizes must be positive".into());
        }
        if self.hid % self.nh != 0 || self.dh % 4 != 0 {
            return Err(format!(
                "vision_config: hidden_size {} / heads {} must give a head width divisible by 4 (two rotary axes of pairs)",
                self.hid, self.nh
            ));
        }
        if self.merge != 2 {
            return Err(format!(
                "vision_config: merge size {} (2 x 2 only)",
                self.merge
            ));
        }
        if self.channels != 3 || self.patch == 0 || self.grid < 2 {
            return Err(
                "vision_config: 3 channels, a positive patch and a position grid of at least 2"
                    .into(),
            );
        }
        Ok(())
    }

    /// Patches that make one token.
    pub fn ppt(&self) -> u64 {
        self.merge * self.merge
    }

    /// Pixel side of one tile (one token).
    pub fn tile(&self) -> u64 {
        self.patch * self.merge
    }

    /// Values of one patch row.
    pub fn row_len(&self) -> u64 {
        self.channels * self.patch * self.patch
    }

    /// Width of one merger input row.
    pub fn merged(&self) -> u64 {
        self.hid * self.ppt()
    }
}

/// The server-side description of the tower (image processor, placeholder) for the media
/// pipeline: `VisionSpec` with the tiled processor.
pub fn vision_spec(config_json: &str, processor_json: Option<&str>) -> Result<VisionSpec, String> {
    let d = IkvDims::from_config_json(config_json)?;
    let root = parse_json(config_json).map_err(|e| format!("config.json: {e}"))?;
    let image_token_id = root
        .get("image_token_id")
        .and_then(JsonValue::as_i64)
        .map_or(DEFAULT_IMAGE_TOKEN_ID, |v| v as i32);
    let mut mean = [0.5f64; 3];
    let mut std = [0.5f64; 3];
    let mut token = FAMILY.image_token.to_string();
    if let Some(text) = processor_json {
        let p = parse_json(text).map_err(|e| format!("processor_config.json: {e}"))?;
        if let Some(t) = p.get("image_token").and_then(JsonValue::as_str) {
            token = t.to_string();
        }
        let ip = p.get("image_processor").unwrap_or(&p);
        let three = |k: &str| -> Option<[f64; 3]> {
            let a = ip.get(k)?.as_array()?;
            if a.len() != 3 {
                return None;
            }
            Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?])
        };
        if let Some(v) = three("image_mean") {
            mean = v;
        }
        if let Some(v) = three("image_std") {
            std = v;
        }
        if let Some(size) = ip.get("size") {
            for k in ["height", "width"] {
                if let Some(v) = size.get(k).and_then(JsonValue::as_u64) {
                    if v != d.tile() {
                        return Err(format!(
                            "processor_config.json size.{k} {v} is not the tower's tile ({} pixels)",
                            d.tile()
                        ));
                    }
                }
            }
        }
    }
    tiled_spec(&d, image_token_id, &token, mean, std)
}

/// What the family fixes that a model's files need not carry: the tower's own configuration
/// gives everything else (`config.json` `vision_config`, or a projector file's metadata).
pub struct FamilyFixed {
    /// The placeholder token of one image and the template's marker in front of it.
    pub image_token: &'static str,
    pub content_image: &'static str,
    /// What the template opens a text part with.
    pub content_text: &'static str,
    /// The rotary code of the tower: axial, on interleaved pairs, with this base.
    pub rope_theta: f64,
    /// Colour channels of a patch.
    pub channels: u64,
    /// The projector type a projector file of this family names (`clip.vision.projector_type`).
    pub projector_type: &'static str,
}

pub const FAMILY: FamilyFixed = FamilyFixed {
    image_token: DEFAULT_IMAGE_TOKEN,
    content_image: CONTENT_IMAGE,
    content_text: CONTENT_TEXT,
    rope_theta: 10_000.0,
    channels: 3,
    projector_type: "inkling2v",
};

/// The tiled processor's `VisionSpec` of a tower of geometry `d`.
pub fn tiled_spec(
    d: &IkvDims,
    image_token_id: i32,
    token: &str,
    mean: [f64; 3],
    std: [f64; 3],
) -> Result<VisionSpec, String> {
    if std.contains(&0.0) {
        return Err("image_std holds a zero".into());
    }
    let s = VisionSpec {
        processor: ImageProcessor::Tiles,
        image_block: format!("{}{token}", FAMILY.content_image),
        image_text: String::new(),
        rescale: 1.0 / 255.0,
        depth: d.layers,
        hidden: d.hid,
        n_heads: d.nh,
        intermediate: d.inter,
        in_channels: d.channels,
        patch: d.patch,
        // the patch linear takes one frame (`num_channels * patch^2` inputs)
        temporal: 1,
        merge: d.merge,
        out_hidden: d.out,
        deepstack: vec![],
        n_pos: d.grid * d.grid,
        gelu_tanh: false,
        gelu_bf16: false,
        image_token_id,
        video_token_id: -1,
        vision_start_id: -1,
        vision_end_id: -1,
        mrope_section: [0; 3],
        min_pixels: 1,
        max_pixels: u64::MAX,
        image_mean: mean,
        image_std: std,
        video: None,
    };
    s.validate()?;
    Ok(s)
}

// ============================================================================
// Host preprocessing
// ============================================================================

/// Tiles of an image: `(rows, cols)`.
pub fn tile_grid(width: usize, height: usize, tile: u64) -> (u64, u64) {
    (ikv_side(height as u64, tile), ikv_side(width as u64, tile))
}

/// The `(width, height)` an image is tiled at: its own size, as the processor takes it, when its
/// tiles fit `vs.max_pixels`; else the largest size of the same shape whose tiles do.
// TODO(rusty-bends-overhaul): the tiles of fitted_size hold <= max(max_pixels, one tile) pixels,
// and an image that already fits keeps its size.
pub fn fitted_size(width: usize, height: usize, vs: &VisionSpec) -> (usize, usize) {
    let tile = vs.patch * vs.merge;
    let cap = (vs.max_pixels / (tile * tile)).max(1);
    let fits = |(w, h): (usize, usize)| {
        let (rows, cols) = tile_grid(w, h, tile);
        rows.saturating_mul(cols) <= cap
    };
    if width == 0 || height == 0 || fits((width, height)) {
        return (width, height);
    }
    let long = width.max(height);
    let at = |l: usize| {
        let side = |s: usize| ((s as u128 * l as u128 / long as u128) as usize).max(1);
        (side(width), side(height))
    };
    // at(1) is one tile and fits; at(long) is the image itself and does not
    let (mut lo, mut hi) = (1usize, long);
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if fits(at(mid)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    at(lo)
}

/// The image at its [`fitted_size`] (borrowed when it already fits).
fn fitted<'a>(img: &'a RgbImage, vs: &VisionSpec) -> Result<std::borrow::Cow<'a, RgbImage>, String> {
    let (w, h) = fitted_size(img.width, img.height, vs);
    if (w, h) == (img.width, img.height) {
        return Ok(std::borrow::Cow::Borrowed(img));
    }
    let data = crate::vision::preprocess::resize_rgb(&img.data, img.width, img.height, w, h);
    RgbImage::from_raw(w, h, data).map(std::borrow::Cow::Owned)
}

/// The padded `(height, width)` of a `width x height` image (whole tiles).
pub fn padded_size(width: usize, height: usize, vs: &VisionSpec) -> Result<(usize, usize), String> {
    if width == 0 || height == 0 {
        return Err("image has zero size".into());
    }
    let (width, height) = fitted_size(width, height, vs);
    let tile = vs.patch * vs.merge;
    let (rows, cols) = tile_grid(width, height, tile);
    Ok(((rows * tile) as usize, (cols * tile) as usize))
}

/// f32 mean and std on the 0..255 scale (the processor folds its rescale into them).
fn mean_std_255(vs: &VisionSpec) -> ([f32; 3], [f32; 3]) {
    let mut mean = [0f32; 3];
    let mut std = [0f32; 3];
    for c in 0..3 {
        mean[c] = (vs.image_mean[c] * (1.0 / (1.0 / 255.0))) as f32;
        std[c] = (vs.image_std[c] * (1.0 / (1.0 / 255.0))) as f32;
    }
    (mean, std)
}

/// Walks the padded image in patch-row order, calling `put(value_on_0_255_scale, channel)`:
/// tiles row-major, a tile's four patches row-major, a patch's pixels row-major, the channels of
/// a pixel. Pixels outside the image are the pad value -1.
fn for_each_tile_value(
    img: &RgbImage,
    vs: &VisionSpec,
    mut put: impl FnMut(f32, usize),
) -> (usize, usize) {
    let (p, m) = (vs.patch as usize, vs.merge as usize);
    let tile = p * m;
    let (rows, cols) = tile_grid(img.width, img.height, tile as u64);
    let (rows, cols) = (rows as usize, cols as usize);
    for tr in 0..rows {
        for tc in 0..cols {
            for mh in 0..m {
                for mw in 0..m {
                    let y0 = tr * tile + mh * p;
                    let x0 = tc * tile + mw * p;
                    for py in 0..p {
                        let y = y0 + py;
                        for px in 0..p {
                            let x = x0 + px;
                            if y < img.height && x < img.width {
                                let at = (y * img.width + x) * 3;
                                for c in 0..3 {
                                    put(f32::from(img.data[at + c]), c);
                                }
                            } else {
                                for c in 0..3 {
                                    put(-1.0, c);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    (rows * m, cols * m)
}

/// The processor's `pixel_values` in patch-row order (f32, before the tower's BF16 cast) with the
/// patch grid `(rows, cols)`.
pub fn tile_rows_f32(img: &RgbImage, vs: &VisionSpec) -> Result<(usize, usize, Vec<f32>), String> {
    let (mean, std) = mean_std_255(vs);
    let mut out = Vec::new();
    let img = &*fitted(img, vs)?;
    let (gh, gw) = for_each_tile_value(img, vs, |v, c| out.push((v - mean[c]) / std[c]));
    Ok((gh, gw, out))
}

/// A tower input: BF16 patch rows of the padded image.
pub fn prepare_tiles(img: &RgbImage, vs: &VisionSpec) -> Result<PreparedImage, String> {
    let (rh, rw) = padded_size(img.width, img.height, vs)?;
    let src = (img.width, img.height);
    let img = &*fitted(img, vs)?;
    let (mean, std) = mean_std_255(vs);
    let row_len = vs.patch_row() as usize;
    let mut pixels =
        Vec::with_capacity((rh / vs.patch as usize) * (rw / vs.patch as usize) * row_len);
    let (grid_h, grid_w) = for_each_tile_value(img, vs, |v, c| {
        pixels.push(f32_to_bf16_rne((v - mean[c]) / std[c]))
    });
    Ok(PreparedImage {
        merge: vs.merge as usize,
        src_width: src.0,
        src_height: src.1,
        width: rw,
        height: rh,
        grid_h,
        grid_w,
        row_len,
        pixels,
    })
}

/// `(row, col)` in the patch grid of patch `k` in patch-row order (tile raster, then the tile's
/// 2 x 2 patches).
pub fn patch_pos(k: usize, grid_w: usize, merge: usize) -> (usize, usize) {
    let mm = merge * merge;
    let tok = k / mm;
    let within = k % mm;
    let tiles_w = grid_w / merge;
    (
        (tok / tiles_w) * merge + within / merge,
        (tok % tiles_w) * merge + within % merge,
    )
}

/// One axis of the bilinear resample of a `side`-long table to `size` positions (half-pixel
/// centres, border clamped): the two taps and their weights at position `i`, in f32 as the
/// reference computes them.
pub fn axis_taps(i: usize, size: usize, side: usize) -> ([usize; 2], [f32; 2]) {
    let src = (i as f32 + 0.5) * side as f32 / size as f32 - 0.5;
    let fl = src.floor();
    let mut taps = [0usize; 2];
    let mut w = [0f32; 2];
    for o in 0..2 {
        let raw = fl as i64 + o as i64;
        taps[o] = raw.clamp(0, side as i64 - 1) as usize;
        let dist = (src - fl - o as f32).abs();
        w[o] = (1.0 - dist).max(0.0);
    }
    (taps, w)
}

/// The four table rows and weights of every patch of a `grid_h x grid_w` patch grid, in patch-row
/// order: taps `(h0 w0, h0 w1, h1 w0, h1 w1)`, index `h * side + w`.
pub fn interp_taps(
    grid_h: usize,
    grid_w: usize,
    side: usize,
    merge: usize,
) -> Vec<([usize; 4], [f32; 4])> {
    (0..grid_h * grid_w)
        .map(|k| {
            let (r, c) = patch_pos(k, grid_w, merge);
            let (ht, hw) = axis_taps(r, grid_h, side);
            let (wt, ww) = axis_taps(c, grid_w, side);
            let mut idx = [0usize; 4];
            let mut wt4 = [0f32; 4];
            for a in 0..2 {
                for b in 0..2 {
                    idx[a * 2 + b] = ht[a] * side + wt[b];
                    wt4[a * 2 + b] = hw[a] * ww[b];
                }
            }
            (idx, wt4)
        })
        .collect()
}

/// Inverse frequencies of one rotary axis: `1 / theta^(2i / (dh / 2))` for `i < dh / 4`, in f32.
pub fn inv_freq(dh: u64, theta: f64) -> Vec<f32> {
    let spatial = (dh / 2) as f32;
    (0..dh / 4)
        .map(|i| {
            let e = (2 * i) as f32 / spatial;
            (1.0f64 / theta.powf(f64::from(e))) as f32
        })
        .collect()
}

/// Rotary position `(h, w)` of every sequence row: the class row `(0, 0)`, then the patches at
/// `(row + 1, col + 1)` in patch-row order.
pub fn rope_positions(grid_h: usize, grid_w: usize, merge: usize) -> Vec<(u32, u32)> {
    let mut out = Vec::with_capacity(1 + grid_h * grid_w);
    out.push((0, 0));
    for k in 0..grid_h * grid_w {
        let (r, c) = patch_pos(k, grid_w, merge);
        out.push((r as u32 + 1, c as u32 + 1));
    }
    out
}

/// `cos` and `sin` of one row's head (`dh` values): the width angles then the height angles,
/// each repeated for the two channels of its pair.
pub fn rope_row(pos: (u32, u32), inv: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut cs = Vec::with_capacity(inv.len() * 4);
    let mut sn = Vec::with_capacity(inv.len() * 4);
    for axis in [pos.1, pos.0] {
        for &f in inv {
            let a = axis as f32 * f;
            let (s, c) = (f64::from(a).sin() as f32, f64::from(a).cos() as f32);
            cs.extend([c, c]);
            sn.extend([s, s]);
        }
    }
    (cs, sn)
}

// ============================================================================
// Weights
// ============================================================================

/// Where the tower's weights are read from: the tensors of the publisher's tower under their
/// names below `model.visual.`, in the publisher's shape and element order, whatever file holds
/// them (the checkpoint, [`StTower`]; a GGUF projector file, [`gguf_tower::ProjectorSource`]).
pub trait TowerSource {
    /// Tensor `name` as BF16 bytes of shape `shape`.
    fn bf16(&self, name: &str, shape: &[u64]) -> Result<std::borrow::Cow<'_, [u8]>, String>;
    /// Tensor `name` of `len` values (a norm's weight or bias) as f32.
    fn f32s(&self, name: &str, len: u64) -> Result<Vec<f32>, String>;
}

/// The checkpoint's safetensors as a tower source (every tower tensor is BF16).
pub struct StTower<'a>(pub &'a SafetensorsStore);

impl TowerSource for StTower<'_> {
    fn bf16(&self, name: &str, shape: &[u64]) -> Result<std::borrow::Cow<'_, [u8]>, String> {
        ckpt(self.0, name, shape).map(std::borrow::Cow::Borrowed)
    }
    fn f32s(&self, name: &str, len: u64) -> Result<Vec<f32>, String> {
        Ok(bf16s(ckpt(self.0, name, &[len])?)
            .iter()
            .map(|&x| bf16_to_f32(x))
            .collect())
    }
}

fn ckpt<'a>(store: &'a SafetensorsStore, name: &str, shape: &[u64]) -> Result<&'a [u8], String> {
    let full = format!("model.visual.{name}");
    let t = store
        .get(&full)
        .map_err(|e| format!("missing checkpoint tensor '{full}': {e}"))?;
    if t.dtype != "BF16" || t.shape != shape {
        return Err(format!(
            "checkpoint tensor '{full}' is {} {:?}, expected BF16 {shape:?}",
            t.dtype, t.shape
        ));
    }
    store
        .tensor_bytes(&full)
        .map_err(|e| format!("read '{full}': {e}"))?
        .ok_or_else(|| format!("checkpoint tensor '{full}' is not mapped"))
}

fn bf16s(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

#[cfg(test)]
#[path = "inkling2_vision_tests.rs"]
pub(crate) mod tests;

// The tower of a GGUF model: its projector file.
#[path = "inkling2_vision_gguf.rs"]
pub mod gguf_tower;

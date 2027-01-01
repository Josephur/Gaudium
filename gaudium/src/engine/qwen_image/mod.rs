//! Qwen-Image 2.1 and Turbo. The pipeline directory is a checkpoint in its
//! own right. The language encoder is never registered as a chat model.
pub mod cli;
mod config;
mod direct;
mod direct_flow;
#[cfg(test)]
pub(crate) use direct::host;
pub(crate) use direct::{ImageJob, Prepared, ResidentSession};
mod dit;
mod rapid;
mod vae;
mod weights;
use super::fp8_graph::WeightPrecision;
use crate::{
    tokenizer::Tokenizer,
    vision::{decode, preprocess, PreparedImage, VisionSpec},
};
use config::Config;
use direct::Device;
use std::path::{Path, PathBuf};
use weights::Weights;
type Result<T> = std::result::Result<T, String>;
const D: usize = 4096;
const DH: usize = 128;
const FF: usize = 3 * D;
const Z: usize = 64;
const SCALE: usize = 16;
const REFERENCE_PIXELS: u64 = 1024 * 1024;
fn threads() -> usize {
    crate::vision::host_vit::host_vision_threads()
}
/// The one error of a render that was asked to stop, wherever it noticed. Any other is a failure.
pub(crate) const CANCELLED: &str = "image request cancelled";
/// How a render ended, for the dashboard and for the log of the server.
// TODO(proof #1217): the outcome depends on the result alone, so a stop that comes after a failure cannot hide it.
pub(crate) fn outcome<T>(result: &Result<T>) -> &'static str {
    match result {
        Ok(_) => "complete",
        Err(e) if e == CANCELLED => "cancelled",
        Err(_) => "error",
    }
}
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// One residual row per transformer layer. Only a watched run downloads
/// these rows from the resident flow workspace.
pub(crate) struct Observation {
    elapsed: std::time::Duration,
    first_row: Vec<u8>,
    layers: usize,
}

impl Observation {
    pub(crate) fn record(
        self,
        run: &str,
        alias: &str,
        precision: &str,
        step: usize,
    ) -> Result<String> {
        use super::insight::direct::observer::gather::{reduce_cells, CELL_ENCODING};
        let cells = reduce_cells(&self.first_row, self.layers, D, 2 * D, 0)
            .ok_or("invalid image observation")?;
        let record = format!(
            r#"{{"schema":"gaudium.observatory.v1","run":"{run}","phase":"denoise","source":"host","model":{},"precision":"{precision}","step":{step},"layers":{},"wall_us":{},"cells":{{"count":{},"hidden":{D},"row":0,"encoding":"{CELL_ENCODING}","data":"{}"}}}}"#,
            crate::json::quote_json(alias),
            self.layers,
            self.elapsed.as_micros(),
            cells.count,
            crate::base64::encode(&cells.data)
        );
        Ok(record)
    }
}

pub struct Model {
    pub(crate) lanes: usize,
    pub(crate) pair_mlp: bool,
    pub(crate) pair_qkv: bool,
    root: PathBuf,
    config: Config,
    weights: Weights,
    tokenizer: Tokenizer,
}

pub struct Request {
    prompt: String,
    width: usize,
    height: usize,
    seed: u64,
    steps: Option<usize>,
    rgba: bool,
    images: Vec<Reference>,
}

struct Reference {
    digest: [u8; 48],
    patches: PreparedImage,
    rgba: Vec<f32>,
    w: usize,
    h: usize,
}

impl Request {
    fn tokens(&self) -> usize {
        self.width / SCALE * (self.height / SCALE)
    }
    /// What a log line may say about a request: never the prompt.
    pub(crate) fn label(&self) -> String {
        format!("size={}x{} seed={}", self.width, self.height, self.seed)
    }
    pub fn new(
        prompt: String,
        size: &str,
        seed: u64,
        steps: Option<usize>,
        rgba: bool,
    ) -> Result<Self> {
        let (width, height) = dimensions(size)?;
        if prompt.trim().is_empty() || prompt.len() > 32 * 1024 {
            return Err("provide a nonempty prompt up to 32 KiB".into());
        }
        Ok(Self {
            prompt,
            width,
            height,
            seed,
            steps,
            rgba,
            images: vec![],
        })
    }

    pub fn reference(&mut self, model: &Model, bytes: &[u8]) -> Result<()> {
        if self.images.len() >= 10 {
            return Err("up to ten reference images".into());
        }
        // Decoder canvas, oriented colour and alpha, white composite and resampling scratch.
        crate::hostmem::check_load(&[crate::hostmem::Stage {
            what: "image reference",
            keeps: 0,
            scratch: 768 << 20,
        }])?;
        let (img, alpha) = decode::edit_image(
            bytes,
            &decode::DecodeLimits {
                max_pixels: 16 << 20,
            },
        )?;
        let reference = self.prepare_reference(&model.config.vision, bytes, img, alpha)?;
        self.images.push(reference);
        Ok(())
    }

    // TODO(proof #1217): both encoders use one positive, merge-aligned grid inside the tower pixel budget.
    fn reference_grid(&self, v: &VisionSpec, iw: usize, ih: usize) -> Result<(usize, usize)> {
        let cap = REFERENCE_PIXELS.min(v.max_pixels);
        let factor = v.resize_factor() as usize;
        if iw.min(ih) == 0 || iw.max(ih) > 200 * iw.min(ih) {
            return Err("invalid edit image aspect ratio".into());
        }
        let area = ((self.width * self.height) as u64).clamp(v.min_pixels, cap);
        let scale = (area as f64 / (iw * ih) as f64).sqrt();
        let snap = |n: usize| {
            ((n as f64 * scale / factor as f64).round_ties_even() as usize).max(1) * factor
        };
        // Rounding the two sides independently can cross an allocation bound.
        let (h, w) = preprocess::smart_resize(snap(ih), snap(iw), factor, v.min_pixels, cap)?;
        if !(v.min_pixels..=cap).contains(&((w * h) as u64)) {
            return Err("edit reference exceeds the vision pixel budget".into());
        }
        Ok((w, h))
    }

    fn prepare_reference(
        &self,
        v: &VisionSpec,
        bytes: &[u8],
        img: preprocess::RgbImage,
        alpha: Option<Vec<u8>>,
    ) -> Result<Reference> {
        let (iw, ih) = (img.width, img.height);
        let (w, h) = self.reference_grid(v, iw, ih)?;
        let mut rgb =
            preprocess::RgbImage::from_raw(w, h, preprocess::resize_rgb(&img.data, iw, ih, w, h))?;
        let alpha = alpha.map(|plane| {
            let bytes = plane.into_iter().flat_map(|a| [a; 3]).collect::<Vec<_>>();
            preprocess::resize_rgb(&bytes, iw, ih, w, h)
                .into_iter()
                .step_by(3)
                .collect::<Vec<_>>()
        });
        let mut rgba = Vec::with_capacity(w * h * 4);
        for (i, p) in rgb.data.chunks_exact(3).enumerate() {
            rgba.extend(
                [p[0], p[1], p[2], alpha.as_ref().map_or(255, |a| a[i])]
                    .map(|x| x as f32 / 127.5 - 1.),
            );
        }
        if let Some(a) = alpha {
            decode::composite_white(&mut rgb, &a)?;
        }
        let patches = preprocess::prepare_image(&rgb, v)?;
        if (patches.width, patches.height) != (w, h) {
            return Err("vision and latent edit grids disagree".into());
        }
        Ok(Reference {
            digest: g2cf_proto::crypto::sha384(bytes),
            patches,
            rgba,
            w,
            h,
        })
    }
}

// TODO(proof #1217): all latent and pixel sizes are positive exact grids bounded before multiplication.
fn dimensions(size: &str) -> Result<(usize, usize)> {
    let (w, h) = size.split_once('x').ok_or("expected WIDTHxHEIGHT")?;
    let parse = |s: &str| {
        s.parse::<usize>()
            .ok()
            .filter(|n| (SCALE..=4096).contains(n) && n % SCALE == 0)
            .ok_or("dimensions must be multiples of 16 through 4096")
    };
    let (w, h) = (parse(w)?, parse(h)?);
    if w * h > 5 * 1024 * 1024 {
        return Err("image exceeds the 5 Mi pixel budget".into());
    }
    Ok((w, h))
}

impl Model {
    pub fn open(dir: &Path, precision: WeightPrecision) -> Result<Self> {
        let config = Config::load(dir)?;
        let weights = Weights::open(dir, &config, precision)?;
        let tokenizer = Tokenizer::from_file(&dir.join("processor/tokenizer.json")).map_err(err)?;
        if tokenizer.token_id("<|vision_start|>") != Some(config.vision.vision_start_id)
            || tokenizer.token_id("<|vision_end|>") != Some(config.vision.vision_end_id)
            || tokenizer.token_id("<|im_end|>").is_none()
            || tokenizer.token_id("<|image_pad|>") != Some(config.vision.image_token_id)
            || tokenizer.token_id("<|im_start|>").is_none()
        {
            return Err("incompatible image tokenizer".into());
        }
        let model = Self {
            lanes: 1,
            pair_mlp: false,
            pair_qkv: false,
            root: dir.into(),
            config,
            weights,
            tokenizer,
        };
        model.report(None, true)?;
        Ok(model)
    }
    pub fn precision(&self) -> &'static str {
        self.weights.precision.flag_name()
    }
    pub(crate) fn native_fp8(&self) -> bool {
        self.weights.native
    }
    pub(crate) fn validate(&self, r: &Request) -> Result<usize> {
        Ok(self.config.schedule.grid(r.tokens(), r.steps)?.len() - 1)
    }
    pub(crate) fn fixed_steps(&self) -> bool {
        matches!(self.config.schedule, config::Schedule::Saved(_))
    }
    pub fn steps(&self) -> usize {
        self.config.schedule.steps()
    }
    pub fn generation_hbm(&self) -> Result<u64> {
        Ok(self.report(None, true)?.0.total_bytes())
    }
}

#[test]
fn edit_preserves_the_alpha_that_the_vision_tower_composites() {
    let png = decode::png_of(2, 1, 8, 6, 0, &[0, 10, 20, 30, 0, 100, 120, 140, 128]);
    let limits = decode::DecodeLimits { max_pixels: 2 };
    let (mut rgb, alpha) = decode::edit_image(&png, &limits).unwrap();
    assert_eq!(rgb.data, [10, 20, 30, 100, 120, 140]);
    let alpha = alpha.unwrap();
    assert_eq!(alpha, [0, 128]);
    decode::composite_white(&mut rgb, &alpha).unwrap();
    let tower = decode::decode_image_with(&png, &limits, decode::AlphaRule::White).unwrap();
    assert_eq!(tower.data, [255, 255, 255, 177, 187, 197]);
    assert_eq!(rgb.data, tower.data);
}

#[test]
fn request_limits() {
    assert_eq!(dimensions("1696x2528").unwrap(), (1696, 2528));
    for s in ["0x128", "513x512", "4096x4096", "99999999999999999999x16"] {
        assert!(dimensions(s).is_err())
    }
}

#[test]
fn observation_has_only_the_sampled_run_and_layer_grid() {
    let sample = Observation {
        elapsed: std::time::Duration::from_micros(3),
        first_row: vec![0; 2 * D * 32],
        layers: 32,
    };
    let run = crate::observatory::new_id();
    let frame = sample.record(&run, "alias", "bf16", 4).unwrap();
    let json = crate::json::parse_json(&frame).unwrap();
    assert_eq!(json.get("run").unwrap().as_str(), Some(run.as_str()));
    let data = json
        .get("cells")
        .unwrap()
        .get("data")
        .unwrap()
        .as_str()
        .unwrap();
    assert_eq!(crate::base64::decode(data).unwrap().len(), 32 * 256);
}

#[test]
fn edit_reference_area_is_clamped_to_tower_limits() {
    let v = crate::vision::test_util::qwen38_vision_spec();
    let grid = |size, w, h| {
        Request::new("edit".into(), size, 1, None, false)
            .unwrap()
            .reference_grid(&v, w, h)
    };
    assert_eq!(grid("128x128", 512, 512).unwrap(), (256, 256));
    assert_eq!(grid("2048x2048", 64, 64).unwrap(), (1024, 1024));
    assert_eq!(grid("1024x256", 256, 256).unwrap(), (512, 512));
    assert_eq!(grid("512x1024", 128, 256).unwrap(), (512, 1024));
    let (w, h) = grid("1024x1024", 320, 180).unwrap();
    assert!(w > h && w * h <= REFERENCE_PIXELS as usize && w % 32 == 0 && h % 32 == 0);
    assert!(grid("512x512", 201, 1).is_err());
    assert!(grid("512x512", 0, 1).is_err());
}

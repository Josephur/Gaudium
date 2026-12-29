//! The media of one request: images, animations and videos from what the API carries to what
//! the vision tower takes.
//!
//! - An **image** is one file. It is decoded (`vision::decode`), turned by its EXIF
//!   orientation, and prepared by the image processor (`preprocess::prepare_image`).
//! - A **video** can be an animation (GIF, WebP), a list of image files with their rate or
//!   timestamps, or an MP4 or WebM file supported by the hardware decoder. The frames the
//!   model is shown are sampled the way the checkpoint's video processor samples them (its
//!   frames per second, between its fewest and most frames), resized under one pixel budget for
//!   the whole video, and grouped into temporal patches. In the prompt each temporal patch is a
//!   pad run of its own with its time written in front (`<1.5 seconds>`), so a video is a
//!   sequence of tower inputs that are laid out like images.
//!
//! Decisions (limits, budgets, frame counts and indices) come from the verified core
//! (`core::vision`). What stays here is byte and text handling, and the float formulas of the
//! reference processors, which the tests pin to reference results.

use std::time::Instant;

use crate::core::vision::{
    grid_fits, image_pixel_cap, video_frame_index, video_group_frame, video_groups,
    video_keep_count, video_pixel_budget, video_rows_pixel_budget, EmbRows, MediaLimits,
};
use crate::vision::decode::{self, DecodeLimits};
use crate::vision::mrope::expand_vision_pads;
use crate::vision::preprocess::{
    image_target_size, prepare_image, prepare_video, resize_rgb, smart_resize_video, PreparedImage, RgbImage,
};
use crate::vision::{FrameSpread, ImageProcessor, VideoSpec, VisionSpec};

/// The template's block for one image / one video; the pad is expanded later.
pub const IMAGE_BLOCK: &str = "<|vision_start|><|image_pad|><|vision_end|>";
pub const VIDEO_BLOCK: &str = "<|vision_start|><|video_pad|><|vision_end|>";

/// Frame rate assumed for frames that come with neither a rate nor times (the reference video
/// processor's own assumption).
pub const DEFAULT_FRAME_RATE: f64 = 24.0;

/// What a media part is, as its request and its place in the prompt say.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Video,
    Audio,
}

impl MediaKind {
    fn noun(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
            Self::Audio => "audio clip",
        }
    }
}

/// One media part of a conversation.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaPart {
    pub kind: MediaKind,
    /// The part as the API gave it, or why its form is not one this server reads.
    pub source: Result<MediaRef, String>,
    /// It is in the request's last user message. A conversation repeats its other parts with every
    /// turn, and the user cannot take them back.
    pub current: bool,
}

impl From<MediaRef> for MediaPart {
    /// A part of the last user message.
    fn from(r: MediaRef) -> Self {
        let kind = match r {
            MediaRef::Image(_) => MediaKind::Image,
            MediaRef::Animation(_) | MediaRef::Frames { .. } => MediaKind::Video,
            MediaRef::Audio(_) => MediaKind::Audio,
        };
        Self { kind, source: Ok(r), current: true }
    }
}

impl MediaPart {
    pub fn is_audio(&self) -> bool {
        self.kind == MediaKind::Audio
    }

    /// The part's name in messages: its kind and its place (from 1) among that kind.
    pub fn name(&self, place: usize) -> String {
        format!("{} {place}", self.kind.noun())
    }

    pub(crate) fn media(&self) -> Result<&MediaRef, Refusal> {
        self.source.as_ref().map_err(|e| Refusal::Invalid(e.clone()))
    }

    /// What becomes of a part that cannot be used, for every kind and model. In the last user message
    /// it refuses the request, where the client can correct it; an image or a video that is only too
    /// large is left out there too. Any other part is left out: refusing it would refuse every later
    /// turn of the conversation.
    // TODO(rusty-bends-overhaul): a part outside the last user message never refuses the request.
    pub(crate) fn unusable(&self, name: &str, why: Refusal) -> Result<LeftOut, String> {
        match why {
            Refusal::TooLarge(e) if !self.current || !self.is_audio() => Ok(LeftOut::too_large(name, self.kind, &e)),
            Refusal::Invalid(e) if !self.current => Ok(LeftOut::unreadable(name, self.kind, &e)),
            Refusal::TooLarge(e) | Refusal::Invalid(e) => Err(format!("{name}: {e}")),
        }
    }
}

/// A file as a request carries it, a `data:` URL. Its copies share the text and the file read from
/// it, so a request of many megabytes is held and read once.
#[derive(Clone)]
pub struct DataUrl(std::sync::Arc<Inline>);

struct Inline {
    url: String,
    /// The file, from the first time it is read.
    file: std::sync::OnceLock<Vec<u8>>,
}

impl From<String> for DataUrl {
    fn from(url: String) -> Self {
        Self(std::sync::Arc::new(Inline { url, file: std::sync::OnceLock::new() }))
    }
}

impl From<&str> for DataUrl {
    fn from(url: &str) -> Self {
        url.to_string().into()
    }
}

impl PartialEq for DataUrl {
    fn eq(&self, other: &Self) -> bool {
        self.0.url == other.0.url
    }
}

/// The text alone: whether the file has been read says nothing about the request.
impl std::fmt::Debug for DataUrl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.0.url, f)
    }
}

impl DataUrl {
    /// The file, under the limits of [`inline_bytes`].
    // TODO(rusty-bends-overhaul): no file over the limit is handed out, whether read now or before.
    pub(crate) fn read(&self, limits: &MediaLimits) -> Result<&[u8], Refusal> {
        let file = match self.0.file.get() {
            Some(file) => file,
            None => {
                let file = read_inline(&self.0.url, limits)?;
                self.0.file.get_or_init(|| file)
            }
        };
        check_file(file.len(), limits)?;
        Ok(file)
    }
}

/// The source of a media part.
#[derive(Debug, Clone, PartialEq)]
pub enum MediaRef {
    Image(DataUrl),
    /// A video as one animated image file.
    Animation(DataUrl),
    /// A video as its frames (image files), with their rate (frames per second of video time)
    /// or the time of each frame in seconds.
    Frames {
        frames: Vec<DataUrl>,
        fps: Option<f64>,
        times: Option<Vec<f64>>,
    },
    /// An audio clip: a WAV file as a data URL (models with audio input; the server decodes it,
    /// `server/audio_in.rs`, never the image path).
    Audio(DataUrl),
}

/// What a served model's vision tower was planned for, and the request limits.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionServe {
    /// The model's vision settings with `max_pixels` already lowered to the tower's largest image.
    pub spec: VisionSpec,
    /// Largest single tower input (an image, or one temporal patch of a video), in patches.
    pub max_patches: u64,
    /// Embedding rows (image tokens) one request may fill.
    pub max_tokens: u64,
    pub limits: MediaLimits,
    /// Run the vision tower on the host CPU (0 HBM reserved), checking each image against the
    /// host-memory budget before encoding.
    pub host_vision: bool,
    /// Explicit host-memory budget in bytes for one image encode (`0` = automatic against live
    /// available host/cgroup memory minus reserve). Only used when `host_vision` is true.
    pub host_budget_bytes: u64,
}

impl VisionServe {
    /// Lowers the model's image pixel cap to a tower of `max_patches`, and to the image tokens of
    /// a request when those are fewer. Refuses a tower too small for the smallest image the model
    /// takes.
    pub fn new(
        mut spec: VisionSpec,
        max_patches: u64,
        max_tokens: u64,
        limits: MediaLimits,
    ) -> Result<Self, String> {
        let cap = image_pixel_cap(spec.max_pixels, max_patches, spec.patch);
        if cap < spec.min_pixels {
            return Err(format!(
                "a vision tower of {max_patches} patches is below the smallest image this model takes ({} patches)",
                spec.min_pixels.div_ceil(spec.patch * spec.patch)
            ));
        }
        // one image never takes more rows than a request has (a budget below the model's smallest
        // image stays a refusal of the image, `prepare`)
        let rows_patches = max_tokens.saturating_mul(spec.patches_per_token());
        let rows_cap = image_pixel_cap(cap, rows_patches.min(max_patches), spec.patch);
        spec.max_pixels = if rows_cap < spec.min_pixels { cap } else { rows_cap };
        Ok(Self {
            spec,
            max_patches,
            max_tokens,
            limits,
            host_vision: false,
            host_budget_bytes: 0,
        })
    }

    /// Marks this served vision tower as running on the host CPU with an optional explicit
    /// host-memory budget (`0` = automatic against live available host/cgroup memory minus reserve).
    pub fn with_host_budget(mut self, host_budget_bytes: u64) -> Self {
        self.host_vision = true;
        self.host_budget_bytes = host_budget_bytes;
        self
    }

    fn decode_limits(&self) -> DecodeLimits {
        DecodeLimits {
            max_pixels: self.limits.max_pixels,
        }
    }
}

/// Picture sizes `(width, height)` that screens, cameras and phones produce. The tower compiles
/// its recipes per patch count; `VisionServe::common_patch_counts` turns these into the counts
/// worth compiling ahead (`--build-cache`), so the first image of a usual shape waits for no
/// compile. Any other size still works: it compiles on first use.
const COMMON_SIZES: &[(usize, usize)] = &[
    (1920, 1080),
    (2560, 1440),
    (3840, 2160),
    (1280, 720),
    (1366, 768),
    (1440, 900),
    (1536, 864),
    (1600, 900),
    (1280, 800),
    (1680, 1050),
    (1920, 1200),
    (2560, 1600),
    (2880, 1800),
    (3024, 1964),
    (3456, 2234),
    (1024, 768),
    (800, 600),
    (640, 480),
    (2048, 1536),
    (4032, 3024),
    (4000, 3000),
    (6000, 4000),
    (3000, 2000),
    (5472, 3648),
    (1024, 1024),
    (768, 768),
    (512, 512),
    (256, 256),
    (1080, 1080),
    (1080, 1350),
    (1200, 630),
    (1200, 675),
    (1170, 2532),
    (1179, 2556),
    (1290, 2796),
    (1080, 2400),
    (1080, 2340),
    (1440, 3120),
    (720, 1280),
    (640, 360),
    (854, 480),
    (320, 240),
];

impl VisionServe {
    /// Patch counts of the common picture sizes (both orientations) under this tower, sorted.
    pub fn common_patch_counts(&self) -> Vec<u64> {
        let mut out: Vec<u64> = Vec::new();
        for &(w, h) in COMMON_SIZES {
            for (w, h) in [(w, h), (h, w)] {
                if let Ok((rh, rw)) = image_target_size(w, h, &self.spec) {
                    let p = self.spec.patch as usize;
                    let (gh, gw) = (rh / p, rw / p);
                    if grid_fits(gh, gw, self.max_patches) {
                        out.push((gh * gw) as u64);
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}


pub use crate::base64::{decode as base64_decode, encode as base64_encode};


/// Why a media part cannot be prepared.
/// [`MediaPart::unusable`] says what follows.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    /// A sound file that is too large (a clip: too long) for this server or the model.
    TooLarge(String),
    /// Anything else the client has to correct.
    Invalid(String),
}

impl Refusal {
    pub fn reason(self) -> String {
        match self {
            Self::TooLarge(e) | Self::Invalid(e) => e,
        }
    }
}

impl From<String> for Refusal {
    fn from(e: String) -> Self {
        Self::Invalid(e)
    }
}

impl From<&str> for Refusal {
    fn from(e: &str) -> Self {
        Self::Invalid(e.into())
    }
}

/// A file size against the limit; an empty file is invalid, not too large.
fn check_file(bytes: usize, limits: &MediaLimits) -> Result<(), Refusal> {
    limits.check_bytes(bytes).map_err(|e| match bytes {
        0 => Refusal::Invalid(e),
        _ => Refusal::TooLarge(e),
    })
}

/// A canvas against the decode limit; an empty canvas is invalid, not too large.
fn check_size(width: usize, height: usize, limits: &DecodeLimits) -> Result<(), Refusal> {
    limits.check_canvas(width, height).map_err(|e| {
        if width == 0 || height == 0 {
            Refusal::Invalid(e)
        } else {
            Refusal::TooLarge(e)
        }
    })
}

/// The bytes of a media reference. Only inline data is taken (`data:<type>;base64,<payload>`):
/// the server fetches nothing unless the limits allow it, and has no fetcher.
pub fn inline_bytes(url: &str, limits: &MediaLimits) -> Result<Vec<u8>, String> {
    read_inline(url, limits).map_err(Refusal::reason)
}

fn read_inline(url: &str, limits: &MediaLimits) -> Result<Vec<u8>, Refusal> {
    let Some(rest) = url.strip_prefix("data:") else {
        if !limits.source_allowed(true) {
            return Err(
                "only data: URLs are accepted (base64 in the request; remote URLs are not fetched)"
                    .into(),
            );
        }
        return Err("fetching remote media is not available in this build".into());
    };
    if !limits.source_allowed(false) {
        return Err("inline media is not accepted".into());
    }
    let Some((meta, payload)) = rest.split_once(',') else {
        return Err("malformed data URL (no comma)".into());
    };
    if !meta.split(';').any(|p| p.eq_ignore_ascii_case("base64")) {
        return Err("the data URL is not base64".into());
    }
    // the size is known from the text: refuse before decoding
    check_file(payload.len() / 4 * 3, limits)?;
    let bytes = base64_decode(payload).ok_or("the data URL's payload is not valid base64")?;
    check_file(bytes.len(), limits)?;
    Ok(bytes)
}

/// A video ready for the tower: its temporal patches in order and each one's time.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedVideo {
    pub patches: Vec<PreparedImage>,
    /// Seconds of video time of each temporal patch (the mean of its first and last frame).
    pub times: Vec<f64>,
    /// Frames the source held and frames the model is shown.
    pub frames_total: usize,
    pub frames_kept: usize,
}

/// One prepared media part.
#[derive(Debug, Clone, PartialEq)]
pub enum MediaItem {
    Image(PreparedImage),
    Video(PreparedVideo),
    /// A part the model is not shown: it has no tower input, and a note stands in its place.
    LeftOut(LeftOut),
}

/// A media part that was left out of a request.
#[derive(Debug, Clone, PartialEq)]
pub struct LeftOut {
    pub kind: MediaKind,
    /// What the model reads in place of the part. It holds no measured number, so that the same
    /// conversation gives the same prompt (and prefix) on its next turn.
    pub note: String,
    /// What the client and the log are told.
    pub reason: String,
}

impl LeftOut {
    fn new(name: &str, kind: MediaKind, why: &str, reason: &str) -> Self {
        let mut title = String::with_capacity(name.len());
        let mut chars = name.chars();
        if let Some(first) = chars.next() {
            title.push(first.to_ascii_uppercase());
            title.push_str(chars.as_str());
        }
        let shown = if kind == MediaKind::Audio { "heard" } else { "shown" };
        Self {
            kind,
            note: format!("[{title} is not {shown}: {why}]"),
            reason: format!("{name} (left out: {reason})"),
        }
    }

    fn too_large(name: &str, kind: MediaKind, reason: &str) -> Self {
        let why = match kind {
            MediaKind::Audio => "it is too long for this server. A shorter clip can be sent.",
            _ => "it is too large for this server. A smaller version can be sent.",
        };
        Self::new(name, kind, why, reason)
    }

    /// A part in an earlier message of a chat whose model takes no such parts.
    pub(crate) fn not_taken(kind: MediaKind, place: usize, reason: &str) -> Self {
        let what = match kind {
            MediaKind::Image => "images",
            MediaKind::Video => "videos",
            MediaKind::Audio => "audio",
        };
        Self::new(&format!("{} {place}", kind.noun()), kind, &format!("this model takes no {what}."), reason)
    }

    fn unreadable(name: &str, kind: MediaKind, reason: &str) -> Self {
        Self::new(name, kind, "this server could not read it.", reason)
    }

    pub(crate) fn older(name: &str, kind: MediaKind, reason: &str) -> Self {
        let why = match kind {
            MediaKind::Audio => "the conversation holds more audio than fits at once, and only the newest clips are kept.",
            _ => "the conversation holds more images than fit at once, and only the newest are kept.",
        };
        Self::new(name, kind, why, reason)
    }
}

/// Sizes of a request's media, for the readout.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MediaCounts {
    pub images: usize,
    pub videos: usize,
    /// Video frames the model is shown.
    pub frames: usize,
    /// Tower inputs (images + temporal patches).
    pub inputs: usize,
    pub patches: u64,
    pub tokens: u64,
}

/// How a video's temporal patches and their times are written into the prompt.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VideoText {
    /// [`time_label`] and [`VIDEO_BLOCK`] for each.
    #[default]
    Seconds,
    /// Muse Glimmer: `<|vid_start|>`, `Time: {t:.1}s` labels and `<|vid_frame_separator|>` between
    /// the patches.
    Glimmer,
    /// Gemma 4: `mm:ss ` and an image's text around the video's token, a space between two.
    Clock,
}

impl VideoText {
    fn of(p: ImageProcessor) -> Self {
        match p {
            ImageProcessor::Glimmer => Self::Glimmer,
            ImageProcessor::Gemma4 { .. } => Self::Clock,
            _ => Self::Seconds,
        }
    }
}

/// The prepared media of one request, in prompt order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RequestMedia {
    pub items: Vec<MediaItem>,
    /// The template's text for one image (`VisionSpec::image_block`; empty: `IMAGE_BLOCK`).
    pub image_block: String,
    /// What each image block becomes in the expanded text (`VisionSpec::image_text`; empty:
    /// the block itself).
    pub image_text: String,
    /// What opens a text part where the template opened an image part (empty: nothing is needed).
    pub text_open: &'static str,
    /// The template's text for one video (empty: `VIDEO_BLOCK`).
    pub video_block: String,
    pub video_text: VideoText,
    /// Host time spent decoding and preparing (ms).
    pub host_ms: f64,
}

/// The frames of a video the model is shown, as indices into its `total` frames: the reference
/// video processor's sampling. The duration asks for `fps` frames per second; the count is held
/// between the model's fewest and most frames and to the frames there are; the kept frames are
/// spread evenly from the first to the last one.
pub fn sample_frames(total: usize, src_fps: f64, v: &VideoSpec) -> Result<Vec<usize>, String> {
    if total == 0 {
        return Err("a video needs at least one frame".into());
    }
    // truncation towards zero, as the reference computes the count
    let by_rate = (total as f64 / src_fps * v.fps) as u64;
    let n = video_keep_count(by_rate, v.min_frames, v.max_frames, total);
    if n == 0 {
        return Err("the model's video settings keep no frame of this video".into());
    }
    if v.spread == FrameSpread::PartStarts {
        // TODO(rusty-bends-overhaul): the indices do not decrease and stay below `total`.
        return Ok((0..n).map(|i| video_frame_index((i as u64).saturating_mul(total as u64) / n as u64, total)).collect());
    }
    let stop = (total - 1) as f64;
    let step = if n > 1 { stop / (n - 1) as f64 } else { 0.0 };
    Ok((0..n)
        .map(|i| {
            // evenly spaced, the last one exactly the last frame; ties round to even
            let y = if n > 1 && i == n - 1 {
                stop
            } else {
                i as f64 * step
            };
            video_frame_index(y.round_ties_even() as u64, total)
        })
        .collect())
}

/// Time of every temporal patch: the mean of the times of its first and last frame.
fn patch_times(kept_times: &[f64], temporal: u64) -> Vec<f64> {
    let n = kept_times.len();
    (0..video_groups(n, temporal))
        .map(|g| {
            let a = kept_times[video_group_frame(g, 0, temporal, n)];
            let last_place = temporal.saturating_sub(1) as usize;
            let b = kept_times[video_group_frame(g, last_place, temporal, n)];
            (a + b) / 2.0
        })
        .collect()
}

/// The time label the prompt carries in front of a temporal patch.
pub fn time_label(seconds: f64) -> String {
    format!("<{seconds:.1} seconds>")
}

/// The time in front of a Gemma 4 frame: whole minutes and seconds.
fn clock_label(seconds: f64) -> String {
    let s = seconds as u64;
    format!("{:02}:{:02}", s / 60, s % 60)
}

fn check_tower_fit(img: &PreparedImage, serve: &VisionServe) -> Result<(), String> {
    if grid_fits(img.grid_h, img.grid_w, serve.max_patches) {
        Ok(())
    } else {
        Err(format!(
            "{}x{} pixels give {} patches; the vision tower was planned for {}",
            img.width,
            img.height,
            img.n_patches(),
            serve.max_patches
        ))
    }
}

type MediaPool = std::sync::Mutex<crate::media::MediaRuntime>;

/// Who decodes a request's videos: the pool, whether the request may have the card (or the processor
/// alone), and what tells that nobody waits for it any more.
type VideoDecoder<'a> = (Option<&'a MediaPool>, bool, &'a dyn Fn() -> bool);

/// An early CPU request may share the pool while a different request
/// owns the resident device. Only the owner can use hardware routing.
#[derive(Clone, Copy)]
pub(crate) enum DecodePass<'a> {
    Cpu(&'a MediaPool, &'a dyn Fn() -> bool),
    /// With what tells that nobody waits for the request any more.
    Routed(&'a MediaPool, &'a dyn Fn() -> bool),
}

/// What tells it to a pass that decodes nothing.
pub(crate) const NEVER_GONE: &dyn Fn() -> bool = &|| false;

/// The size an image gets in the tower, from its file header: the resized size (no pixels) and the
/// vision settings that give it. Every processor resizes to `max_pixels`; when the host cannot
/// encode that much now, the image gets as many pixels as it can.
fn size_one_image(
    bytes: &[u8],
    serve: &VisionServe,
    mem: Option<&crate::hostmem::HostMemory>,
) -> Result<(PreparedImage, VisionSpec), Refusal> {
    let p = decode::probe(bytes)?;
    check_size(p.width, p.height, &serve.decode_limits())?;
    let sized = |spec: &VisionSpec| -> Result<PreparedImage, Refusal> {
        let (rh, rw) = image_target_size(p.width, p.height, spec).map_err(Refusal::TooLarge)?;
        Ok(PreparedImage::sized((p.width, p.height), rw, rh, spec))
    };
    let mut spec = serve.spec.clone();
    let mut img = sized(&spec)?;
    if let Some(mem) = mem {
        use crate::vision::host_vit::{check_host_vision_admit, host_max_patches_now};
        let budget = serve.host_budget_bytes;
        let admit = |img: &PreparedImage| {
            check_host_vision_admit(&serve.spec, img.n_patches() as u64, serve.max_tokens, budget, mem)
        };
        if let Err(e) = admit(&img) {
            let now = host_max_patches_now(&serve.spec, serve.max_tokens, budget, mem);
            spec.max_pixels = image_pixel_cap(spec.max_pixels, now, spec.patch);
            if spec.max_pixels < spec.min_pixels.max(1) {
                return Err(Refusal::TooLarge(e));
            }
            img = sized(&spec)?;
            admit(&img).map_err(Refusal::TooLarge)?;
        }
    }
    // a shape no resize brings inside the tower (a strip hundreds of times as long as wide)
    check_tower_fit(&img, serve).map_err(Refusal::TooLarge)?;
    Ok((img, spec))
}

/// Decodes and prepares an image `size_one_image` admitted as `sized` under `spec`.
fn decode_one_image(
    bytes: &[u8],
    serve: &VisionServe,
    (sized, spec): (&PreparedImage, &VisionSpec),
    decoder: Option<DecodePass<'_>>,
) -> Result<PreparedImage, String> {
    let limits = serve.decode_limits();
    let rule = spec.processor.alpha_rule();
    // the media decoders give RGB only: a file that may carry transparency is decoded here
    // when the processor composites it
    let decoder = decoder.filter(|_| {
        rule == decode::AlphaRule::Drop || decode::sniff(bytes) == Ok(decode::ImageFormat::Jpeg)
    });
    let rgb = if let Some(pass) = decoder {
        let frame = match pass {
            DecodePass::Cpu(rt, _) => rt.lock().unwrap().decode_cpu_still(bytes, &limits),
            DecodePass::Routed(rt, _) => rt.lock().unwrap().decode_still_image(bytes, &limits),
        }
        .map_err(|e| match e {
            crate::media::MediaError::Decode(msg) => msg,
            other => other.to_string(),
        })?;
        let w = frame.surface.width as usize;
        let h = frame.surface.height as usize;
        let pixels = frame.into_rgb8()?;
        RgbImage::from_raw(w, h, pixels)?
    } else {
        decode::decode_image_with(bytes, &limits, rule)?
    };
    // the budgets were checked on the header's size, before any patch row is made
    if (rgb.width, rgb.height) != (sized.src_width, sized.src_height) {
        return Err(format!(
            "the file decodes to {}x{} pixels, its header says {}x{}",
            rgb.width, rgb.height, sized.src_width, sized.src_height
        ));
    }
    prepare_image(&rgb, spec)
}

/// Only inspect input bytes and capabilities here. A server must already
/// hold its card turn before asking for pixels from the hardware decoder.
pub(crate) fn needs_card_decode(
    refs: &[MediaPart],
    serve: &VisionServe,
    runtime: &std::sync::Mutex<crate::media::MediaRuntime>,
    direct: bool,
) -> bool {
    use crate::{core::vdec::is_hw_route, media::inspect_jpeg_for_vdec};
    let allow_jpeg = {
        let rt = runtime.lock().unwrap();
        if !rt.card_decodes_for(direct) {
            return false;
        }
        crate::verified::vdec_mode_codec_allowed(
            rt.config.mode,
            crate::verified::VdecCodec::VdecCodecJpegBaseline,
        )
    };
    refs.iter().any(|item| match &item.source {
        Ok(MediaRef::Animation(url)) => {
            url.read(&serve.limits)
                .is_ok_and(|bytes| crate::media::is_video_file(bytes) && runtime.lock().unwrap().card_needed(bytes, direct))
        }
        Ok(MediaRef::Image(url)) if allow_jpeg => url
            .read(&serve.limits)
            .ok()
            .and_then(inspect_jpeg_for_vdec)
            .is_some_and(|(codec, w, h)| {
                is_hw_route(runtime.lock().unwrap().route_vdec(codec, w, h))
            }),
        _ => false,
    })
}

/// Where a video's frames come from, after the request's references are resolved.
enum VideoSource<'a> {
    Animation(&'a [u8]),
    Mp4(&'a [u8]),
    Frames {
        frames: &'a [DataUrl],
        fps: Option<f64>,
        times: Option<&'a [f64]>,
    },
}

fn prepare_one_video(
    src: &VideoSource,
    serve: &VisionServe,
    rows_left: u64,
    with_pixels: bool,
    videos: VideoDecoder<'_>,
) -> Result<PreparedVideo, Refusal> {
    let vs = &serve.spec;
    let Some(vsp) = vs.video else {
        return Err("this model takes no video input".into());
    };
    let limits = serve.decode_limits();

    // 1. the time of every source frame and the source's frame rate
    let (total, times, src_fps): (usize, Vec<f64>, f64) = match src {
        VideoSource::Animation(bytes) => {
            let scan = decode::scan_frames(bytes)?;
            // times from whole milliseconds, so each one is the nearest f64 of its exact value
            // (a running f64 sum drifts, and a drifted mean can round to another time label)
            let mut t = Vec::with_capacity(scan.delays_ms.len());
            let mut at_ms = 0u64;
            for &d in &scan.delays_ms {
                t.push(at_ms as f64 / 1000.0);
                at_ms = at_ms.saturating_add(u64::from(d));
            }
            let n = t.len();
            let fps = if at_ms > 0 {
                n as f64 * 1000.0 / at_ms as f64
            } else {
                DEFAULT_FRAME_RATE
            };
            (n, t, fps)
        }
        VideoSource::Mp4(bytes) => {
            let track = crate::media::demux_video(bytes).map_err(|e| e.to_string())?;
            let n = track.samples.len();
            let fps = track
                .fps
                .filter(|f| f.is_finite() && *f > 0.0)
                .unwrap_or(DEFAULT_FRAME_RATE);
            // the first frame shown is at zero: a stream with reordered pictures starts later
            let start = track.samples.iter().map(|s| s.pts_ticks).min().unwrap_or(0);
            let mut t: Vec<f64> = track
                .samples
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    if track.timescale > 0 {
                        (s.pts_ticks.saturating_sub(start) as f64) / f64::from(track.timescale)
                    } else {
                        i as f64 / fps
                    }
                })
                .collect();
            // The file lists its samples in the order of decoding.
            t.sort_by(f64::total_cmp);
            (n, t, fps)
        }
        VideoSource::Frames { frames, fps, times } => {
            let n = frames.len();
            match (times, fps) {
                (Some(ts), _) => {
                    if ts.len() != n {
                        return Err(format!(
                            "{} timestamps for {n} frames (one per frame is needed)",
                            ts.len()
                        )
                        .into());
                    }
                    if ts.iter().any(|t| !t.is_finite() || *t < 0.0)
                        || ts.windows(2).any(|w| w[1] < w[0])
                    {
                        return Err(
                            "timestamps must be seconds, not negative and not decreasing".into(),
                        );
                    }
                    // the rate the times imply (n frames span n - 1 gaps)
                    let span =
                        ts.last().copied().unwrap_or(0.0) - ts.first().copied().unwrap_or(0.0);
                    let fps = if n > 1 && span > 0.0 {
                        (n - 1) as f64 / span
                    } else {
                        DEFAULT_FRAME_RATE
                    };
                    (n, ts.to_vec(), fps)
                }
                (None, Some(f)) => {
                    if !(f.is_finite() && *f > 0.0) {
                        return Err("fps must be a positive number".into());
                    }
                    (n, (0..n).map(|i| i as f64 / f).collect(), *f)
                }
                (None, None) => (
                    n,
                    (0..n).map(|i| i as f64 / DEFAULT_FRAME_RATE).collect(),
                    DEFAULT_FRAME_RATE,
                ),
            }
        }
    };

    // 2. the frames the model is shown
    let kept = sample_frames(total, src_fps, &vsp)?;
    let n = kept.len();
    let groups = video_groups(n, vs.temporal);
    let kept_times: Vec<f64> = kept.iter().map(|&k| times[k]).collect();

    // 3. one size for all frames, under the model's budget, the tower and the rows left
    let frame_bytes = |k: usize| -> Result<&[u8], Refusal> {
        match src {
            VideoSource::Frames { frames, .. } => {
                frames[k].read(&serve.limits).map_err(|e| match e {
                    Refusal::TooLarge(e) => Refusal::TooLarge(format!("frame {}: {e}", k + 1)),
                    Refusal::Invalid(e) => Refusal::Invalid(format!("frame {}: {e}", k + 1)),
                })
            }
            VideoSource::Animation(_) | VideoSource::Mp4(_) => {
                unreachable!("a container video is one file")
            }
        }
    };
    let (src_w, src_h) = match src {
        VideoSource::Animation(bytes) => {
            let scan = decode::scan_frames(bytes)?;
            (scan.width, scan.height)
        }
        VideoSource::Mp4(bytes) => {
            let track = crate::media::demux_video(bytes).map_err(|e| e.to_string())?;
            let (w, h) = track.shown_size();
            (w as usize, h as usize)
        }
        VideoSource::Frames { .. } => {
            let p = decode::probe(frame_bytes(kept[0])?)
                .map_err(|e| format!("frame {}: {e}", kept[0] + 1))?;
            (p.width, p.height)
        }
    };
    check_size(src_w, src_h, &limits)?;
    if (groups as u64) > rows_left {
        return Err(Refusal::TooLarge(format!(
            "the video's {groups} temporal patches need at least {groups} image tokens; {rows_left} are left in this request"
        )));
    }
    let frame_cap = image_pixel_cap(u64::MAX, serve.max_patches, vs.patch);
    let budget = video_pixel_budget(vsp.max_pixels, n as u64, frame_cap).min(
        video_rows_pixel_budget(rows_left, n, groups, vs.resize_factor()),
    );
    let (rh, rw) = if vs.processor == ImageProcessor::Glimmer {
        use crate::engine::muse_glimmer::vision::{glimmer_target_size_capped, max_image_tokens};
        // the processor's 256 tokens per frame, or what the tower and the rows left hold
        let rows = usize::try_from(rows_left / groups.max(1) as u64).unwrap_or(usize::MAX);
        let cap = max_image_tokens(vs.max_pixels).min(rows).clamp(1, 256);
        glimmer_target_size_capped(src_w, src_h, cap)?
    } else if matches!(vs.processor, ImageProcessor::Gemma4 { .. }) {
        // every frame is an image of the video processor's budget, or of what the tower and the rows
        // left hold
        use crate::engine::gemma4::vision::{soft_budget, target_size_within};
        let own = vsp.max_pixels / vsp.max_frames / vs.resize_factor().pow(2);
        let cap = own.min(soft_budget(vs)).min(rows_left / groups.max(1) as u64);
        target_size_within(src_w, src_h, vs, cap)?
    } else {
        smart_resize_video(
            n,
            src_h,
            src_w,
            vs.temporal as usize,
            vs.resize_factor() as usize,
            vsp.min_pixels.min(budget),
            budget,
        )?
    };
    let sized = PreparedImage::sized((src_w, src_h), rw, rh, vs);
    check_tower_fit(&sized, serve).map_err(Refusal::TooLarge)?;

    // 4. the pixels: every kept frame is resized as soon as it is decoded
    let patches = if with_pixels {
        let mut resized: Vec<Vec<u8>> = Vec::with_capacity(n);
        match src {
            VideoSource::Animation(bytes) => {
                decode::decode_frames(bytes, &limits, &kept, &mut |w, h, rgb| {
                    resized.push(resize_rgb(rgb, w, h, rw, rh));
                    Ok(())
                })?;
            }
            VideoSource::Mp4(bytes) => {
                let small = |img: RgbImage| Ok(resize_rgb(&img.data, img.width, img.height, rw, rh));
                use crate::media::MediaRuntime;
                resized = match videos {
                    (Some(pool), true, gone) => MediaRuntime::decode_mp4_video(pool, bytes, &kept, &small, gone)?,
                    (pool, _, gone) => {
                        let hevc = pool.is_some_and(|p| p.lock().unwrap().config.cpu_hevc);
                        MediaRuntime::decode_on_processor(hevc, bytes, &kept, &small, gone)?
                    }
                };
            }
            VideoSource::Frames { .. } => {
                for &k in &kept {
                    let img = decode::decode_image(&frame_bytes(k)?, &limits)
                        .map_err(|e| format!("frame {}: {e}", k + 1))?;
                    if (img.width, img.height) != (src_w, src_h) {
                        return Err(format!(
                            "frame {} is {}x{} pixels, frame {} {src_w}x{src_h}: the frames of a video must have one size",
                            k + 1,
                            img.width,
                            img.height,
                            kept[0] + 1
                        )
                        .into());
                    }
                    resized.push(resize_rgb(&img.data, img.width, img.height, rw, rh));
                }
            }
        }
        prepare_video(
            &resized,
            rw,
            rh,
            (src_w, src_h),
            groups,
            |g, place| video_group_frame(g, place, vs.temporal, n),
            vs,
        )?
    } else {
        vec![sized; groups]
    };
    Ok(PreparedVideo {
        patches,
        times: if vs.processor == ImageProcessor::Glimmer {
            (0..groups)
                .map(|g| kept_times[video_group_frame(g, 0, vs.temporal, n)])
                .collect()
        } else {
            patch_times(&kept_times, vs.temporal)
        },
        frames_total: total,
        frames_kept: n,
    })
}

fn rows_reason(need: u64, cap: u64) -> String {
    format!(
        "the request's images and videos need {need} image tokens; this server takes {cap} per request"
    )
}

/// One media part on its way to the tower.
struct Part<'a> {
    /// `image 2`, `video 1`: the part's place among its kind.
    name: String,
    of: &'a MediaPart,
    body: Body<'a>,
}

enum Body<'a> {
    Image { bytes: &'a [u8], sized: PreparedImage, spec: VisionSpec },
    Video { src: VideoSource<'a>, sized: PreparedVideo },
    LeftOut(LeftOut),
}

impl Body<'_> {
    fn tokens(&self) -> u64 {
        match self {
            Self::Image { sized, .. } => sized.n_tokens() as u64,
            Self::Video { sized, .. } => sized.tokens(),
            Self::LeftOut(_) => 0,
        }
    }
}

/// Reads one part and sizes it as if it were alone in the request.
fn size_part<'a>(
    r: &'a MediaPart,
    serve: &VisionServe,
    mem: Option<&crate::hostmem::HostMemory>,
    videos: VideoDecoder<'_>,
) -> Result<Body<'a>, Refusal> {
    let alone = |tokens: u64| {
        EmbRows::new(serve.max_tokens)
            .take(tokens)
            .map_err(|(need, cap)| Refusal::TooLarge(rows_reason(need, cap)))
    };
    let src = match r.media()? {
        MediaRef::Image(url) => {
            let bytes = url.read(&serve.limits)?;
            let (sized, spec) = size_one_image(bytes, serve, mem)?;
            alone(sized.n_tokens() as u64)?;
            return Ok(Body::Image { bytes, sized, spec });
        }
        MediaRef::Audio(_) => return Err("an audio clip reached the image path".into()),
        MediaRef::Animation(url) => {
            let bytes = url.read(&serve.limits)?;
            if crate::media::is_video_file(bytes) {
                VideoSource::Mp4(bytes)
            } else {
                VideoSource::Animation(bytes)
            }
        }
        MediaRef::Frames { frames, fps, times } => VideoSource::Frames {
            frames,
            fps: *fps,
            times: times.as_deref(),
        },
    };
    let sized = prepare_one_video(&src, serve, serve.max_tokens, false, videos)?;
    alone(sized.tokens())?;
    Ok(Body::Video { src, sized })
}

/// Leaves out the oldest parts until the rest fit the request's embedding rows. A video is sized
/// by the rows the parts before it leave, as in a request where everything fits.
// TODO(rusty-bends-overhaul): the kept parts are a suffix (of the parts that fit alone), their
// tokens sum to <= max_tokens, and nothing is left out when all of them fit.
fn keep_newest(
    parts: &mut [Part],
    serve: &VisionServe,
    videos: VideoDecoder<'_>,
) -> Result<(), String> {
    let mut first = 0usize;
    'fit: loop {
        let mut rows = EmbRows::new(serve.max_tokens);
        for k in first..parts.len() {
            let Part { name, of, body } = &mut parts[k];
            // the rows this part lacks (0: it fits)
            let lacks = match body {
                Body::LeftOut(_) => 0,
                Body::Image { sized, .. } => {
                    rows.take(sized.n_tokens() as u64).err().map_or(0, |(need, cap)| need - cap)
                }
                Body::Video { src, sized } => {
                    match prepare_one_video(src, serve, rows.left(), false, videos) {
                        Ok(v) => {
                            *sized = v;
                            rows.take(sized.tokens()).err().map_or(0, |(need, cap)| need - cap)
                        }
                        // too many temporal patches for the rows left; alone it fits
                        Err(Refusal::TooLarge(_)) => 1,
                        Err(e) => {
                            *body = Body::LeftOut(of.unusable(name, e)?);
                            0
                        }
                    }
                }
            };
            if lacks == 0 {
                continue;
            }
            let mut freed = 0u64;
            while freed < lacks && first < k {
                freed += parts[first].body.tokens();
                first += 1;
            }
            if freed == 0 {
                // nothing older holds rows: the part itself goes (it fits alone, so this is only
                // a guard against a sizing rule that does not shrink with the rows)
                first = k + 1;
            }
            continue 'fit;
        }
        break;
    }
    let reason = format!(
        "the request's images and videos need more than the {} image tokens this server takes per request; the newest are kept",
        serve.max_tokens
    );
    for p in &mut parts[..first] {
        if !matches!(p.body, Body::LeftOut(_)) {
            p.body = Body::LeftOut(LeftOut::older(&p.name, p.of.kind, &reason));
        }
    }
    Ok(())
}

impl PreparedVideo {
    fn tokens(&self) -> u64 {
        self.patches.iter().map(|p| p.n_tokens() as u64).sum()
    }
}

impl RequestMedia {
    /// Decodes and prepares the media of one request, in order. `with_pixels` false computes
    /// sizes only (token counts without decoding pixels). Limits are checked before decoding.
    /// The tokens of all items together stay within the planned embedding rows: a part that is
    /// too large, an earlier one that cannot be read, and the oldest parts of a conversation with
    /// too many, are left out ([`MediaItem::LeftOut`]) instead of failing this turn and every later
    /// one. `refs` are the parts of one user message.
    pub fn prepare(
        refs: &[MediaRef],
        serve: &VisionServe,
        with_pixels: bool,
    ) -> Result<Self, String> {
        let parts: Vec<MediaPart> = refs.iter().cloned().map(MediaPart::from).collect();
        Self::prepare_pass(&parts, serve, with_pixels, None)
    }

    /// [`Self::prepare`] for the parts of a whole conversation, with the decoder they go through.
    pub(crate) fn prepare_pass(
        refs: &[MediaPart],
        serve: &VisionServe,
        with_pixels: bool,
        decoder: Option<DecodePass<'_>>,
    ) -> Result<Self, String> {
        let videos: VideoDecoder<'_> = match decoder {
            Some(DecodePass::Routed(rt, gone)) => (Some(rt), true, gone),
            Some(DecodePass::Cpu(rt, gone)) => (Some(rt), false, gone),
            None => (None, false, NEVER_GONE),
        };
        let t0 = Instant::now();
        let mem = serve.host_vision.then(crate::hostmem::HostMemory::read);
        // 1. every part's size, from the file headers. The oldest parts beyond the count limit are
        // left out unread.
        let over = refs.len().saturating_sub(usize::try_from(serve.limits.max_items).unwrap_or(usize::MAX));
        let (mut n_img, mut n_vid) = (0usize, 0usize);
        let mut parts: Vec<Part> = Vec::with_capacity(refs.len());
        for (k, r) in refs.iter().enumerate() {
            let place = if r.kind == MediaKind::Video { &mut n_vid } else { &mut n_img };
            *place += 1;
            let name = r.name(*place);
            let body = if k < over {
                let reason = serve.limits.check_count(refs.len()).err().unwrap_or_default();
                Body::LeftOut(LeftOut::older(&name, r.kind, &reason))
            } else {
                match size_part(r, serve, mem.as_ref(), videos) {
                    Ok(body) => body,
                    Err(e) => Body::LeftOut(r.unusable(&name, e)?),
                }
            };
            parts.push(Part { name, of: r, body });
        }
        // 2. the newest parts whose tokens fit the request's embedding rows together
        keep_newest(&mut parts, serve, videos)?;
        // 3. the pixels of the parts that are kept
        let mut rows = EmbRows::new(serve.max_tokens);
        let mut items = Vec::with_capacity(parts.len());
        for Part { name, of, body } in parts {
            let named = |e: String| format!("{name}: {e}");
            // a file whose header is sound may still not decode
            let unusable = |e: Refusal| of.unusable(&name, e).map(|l| (MediaItem::LeftOut(l), 0));
            let (item, tokens) = match body {
                Body::LeftOut(l) => (MediaItem::LeftOut(l), 0),
                Body::Image { bytes, sized, spec } => {
                    let img = if with_pixels {
                        decode_one_image(bytes, serve, (&sized, &spec), decoder)
                    } else {
                        Ok(sized)
                    };
                    match img {
                        Ok(img) => {
                            let tokens = img.n_tokens() as u64;
                            (MediaItem::Image(img), tokens)
                        }
                        Err(e) => unusable(Refusal::Invalid(e))?,
                    }
                }
                Body::Video { src, sized } => {
                    let v = if with_pixels {
                        prepare_one_video(&src, serve, rows.left(), true, videos)
                    } else {
                        Ok(sized)
                    };
                    match v {
                        Ok(v) => {
                            let tokens = v.tokens();
                            (MediaItem::Video(v), tokens)
                        }
                        Err(e) => unusable(e)?,
                    }
                }
            };
            rows.take(tokens)
                .map_err(|(need, cap)| named(rows_reason(need, cap)))?;
            items.push(item);
        }
        let out = Self {
            items,
            image_block: serve.spec.image_block.clone(),
            image_text: serve.spec.image_text.clone(),
            text_open: if serve.spec.processor == ImageProcessor::Tiles {
                crate::engine::inkling2::vision::FAMILY.content_text
            } else {
                ""
            },
            video_block: serve.spec.placeholders()[1].to_string(),
            video_text: VideoText::of(serve.spec.processor),
            host_ms: t0.elapsed().as_secs_f64() * 1000.0,
        };
        if let Some(mem) = mem.filter(|_| with_pixels) {
            let total_tokens = rows.used();
            for (k, (img, _)) in out.inputs().enumerate() {
                crate::vision::host_vit::check_host_vision_admit(
                    &serve.spec,
                    img.n_patches() as u64,
                    total_tokens,
                    serve.host_budget_bytes,
                    &mem,
                )
                .map_err(|e| format!("image {k}: {e}"))?;
            }
        }
        Ok(out)
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// The sizing pass and the pixel pass must describe the same tower
    /// inputs in the same order, even when their total token counts agree.
    pub(crate) fn matches_pixels(&self, decoded: &Self) -> bool {
        let layout = |p: &PreparedImage| {
            (p.src_width, p.src_height, p.width, p.height, p.grid_h, p.grid_w, p.row_len, p.merge)
        };
        self.counts() == decoded.counts()
            && self.items.iter().zip(&decoded.items).all(|(a, b)| match (a, b) {
                (MediaItem::Image(_), MediaItem::Image(_)) => true,
                (MediaItem::LeftOut(x), MediaItem::LeftOut(y)) => x.note == y.note,
                (MediaItem::Video(x), MediaItem::Video(y)) => {
                    x.frames_total == y.frames_total
                        && x.frames_kept == y.frames_kept
                        && x.patches.len() == y.patches.len()
                        && x.times == y.times
                }
                _ => false,
            })
            && self.inputs().zip(decoded.inputs()).all(|((a, _), (b, _))| {
                a.pixels.is_empty() && !b.pixels.is_empty() && layout(a) == layout(b)
            })
    }

    /// The tower inputs in prompt order: an image, or each temporal patch of a video.
    fn inputs(&self) -> impl Iterator<Item = (&PreparedImage, bool)> + '_ {
        self.items
            .iter()
            .flat_map(|it| -> Box<dyn Iterator<Item = (&PreparedImage, bool)>> {
                match it {
                    MediaItem::Image(i) => Box::new(std::iter::once((i, false))),
                    MediaItem::Video(v) => Box::new(v.patches.iter().map(|p| (p, true))),
                    MediaItem::LeftOut(_) => Box::new(std::iter::empty()),
                }
            })
    }

    /// What the client is told about the parts that were left out.
    pub fn left_out(&self) -> impl Iterator<Item = &str> + '_ {
        self.items.iter().filter_map(|it| match it {
            MediaItem::LeftOut(l) => Some(l.reason.as_str()),
            _ => None,
        })
    }

    pub fn counts(&self) -> MediaCounts {
        let mut c = MediaCounts::default();
        for it in &self.items {
            match it {
                MediaItem::Image(_) => c.images += 1,
                MediaItem::Video(v) => {
                    c.videos += 1;
                    c.frames += v.frames_kept;
                }
                MediaItem::LeftOut(_) => {}
            }
        }
        for (p, _) in self.inputs() {
            c.inputs += 1;
            c.patches += p.n_patches() as u64;
            c.tokens += p.n_tokens() as u64;
        }
        c
    }

    /// Writes every video into the rendered prompt: the template's one video block becomes one
    /// block per temporal patch with its time in front. Image blocks stay as they are. The
    /// blocks in the text must be this request's media, in order.
    pub fn expand_text(&self, prompt: &str) -> Result<String, String> {
        let image_block = if self.image_block.is_empty() {
            IMAGE_BLOCK
        } else {
            self.image_block.as_str()
        };
        let mut out = String::with_capacity(prompt.len());
        let mut rest = prompt;
        for it in &self.items {
            let (block, what) = match it {
                MediaItem::Image(_) | MediaItem::LeftOut(LeftOut { kind: MediaKind::Image, .. }) => {
                    (image_block, "image")
                }
                MediaItem::Video(_) | MediaItem::LeftOut(_) => (
                    if self.video_block.is_empty() { VIDEO_BLOCK } else { self.video_block.as_str() },
                    "video",
                ),
            };
            // the next block of either kind must be this item's
            let video_block = if self.video_block.is_empty() { VIDEO_BLOCK } else { self.video_block.as_str() };
            let next = [image_block, video_block]
                .iter()
                .filter_map(|b| rest.find(b).map(|at| (at, *b)))
                .min();
            let Some((at, found)) = next else {
                return Err(format!(
                    "the conversation has more images and videos than the prompt has placeholders (no place for a {what})"
                ));
            };
            if found != block {
                return Err(
                    "the prompt's image and video placeholders are not in the order of the conversation's images and videos".into(),
                );
            }
            out.push_str(&rest[..at]);
            match it {
                MediaItem::Image(_) if self.image_text.is_empty() => out.push_str(image_block),
                MediaItem::Image(_) => out.push_str(&self.image_text),
                MediaItem::LeftOut(l) => {
                    out.push_str(self.text_open);
                    out.push_str(&l.note);
                }
                MediaItem::Video(v) => match self.video_text {
                    VideoText::Glimmer => {
                        out.push_str("<|vid_start|>");
                        for (g, &t) in v.times.iter().enumerate() {
                            out.push_str(&format!("Time: {t:.1}s"));
                            out.push_str("<|video|>");
                            out.push_str(if g + 1 < v.times.len() {
                                "<|vid_frame_separator|>"
                            } else {
                                "<|vid_end|>"
                            });
                        }
                    }
                    VideoText::Seconds => {
                        for &t in &v.times {
                            out.push_str(&time_label(t));
                            out.push_str(VIDEO_BLOCK);
                        }
                    }
                    VideoText::Clock => {
                        let frame = self.image_text.replacen(image_block, video_block, 1);
                        let shown: Vec<String> = v.times.iter().map(|&t| format!("{} {frame}", clock_label(t))).collect();
                        out.push_str(&shown.join(" "));
                    }
                },
            }
            rest = &rest[at + block.len()..];
        }
        let video_block = if self.video_block.is_empty() { VIDEO_BLOCK } else { self.video_block.as_str() };
        if rest.contains(image_block) || rest.contains(video_block) {
            return Err(
                "the prompt has more image or video placeholders than the conversation has images and videos".into(),
            );
        }
        out.push_str(rest);
        Ok(out)
    }

    /// Expands every pad placeholder of the tokenised prompt to its tower input's tokens. The
    /// pad runs must be this request's inputs in order and in kind (image pad / video pad).
    pub fn expand_ids(&self, ids: &[i32], vs: &VisionSpec) -> Result<Vec<i32>, String> {
        if let ImageProcessor::Pixtral {
            image_break_id,
            image_end_id,
            ..
        } = vs.processor
        {
            let grids: Vec<(usize, usize)> = self
                .inputs()
                .map(|(p, video)| {
                    if video {
                        Err("this model takes no video input".to_string())
                    } else {
                        Ok((p.grid_h / p.merge, p.grid_w / p.merge))
                    }
                })
                .collect::<Result<_, _>>()?;
            return crate::engine::nemochonk::vision::expand_pixtral_ids(
                ids,
                &grids,
                vs.image_token_id,
                image_break_id,
                image_end_id,
            );
        }
        let is_pad =
            |t: i32| t == vs.image_token_id || (vs.video_token_id >= 0 && t == vs.video_token_id);
        // kinds first: the k-th run's pad must be the k-th input's
        let mut k = 0usize;
        let mut prev: Option<i32> = None;
        let kinds: Vec<bool> = self.inputs().map(|(_, video)| video).collect();
        for &t in ids {
            if is_pad(t) && prev != Some(t) {
                let want_video = *kinds.get(k).ok_or_else(|| {
                    format!(
                        "the prompt has more image or video placeholders than the conversation has images and videos ({})",
                        kinds.len()
                    )
                })?;
                if (t == vs.video_token_id) != want_video {
                    return Err(
                        "the prompt's image and video placeholders are not in the order of the conversation's images and videos".into(),
                    );
                }
                k += 1;
            }
            prev = Some(t);
        }
        let tokens: Vec<usize> = self.inputs().map(|(p, _)| p.n_tokens()).collect();
        expand_vision_pads(ids, &tokens, vs.image_token_id, vs.video_token_id)
    }

    /// The inputs handed to the engine, in prompt order.
    pub fn into_tower_inputs(self) -> Vec<PreparedImage> {
        let mut out = Vec::new();
        for it in self.items {
            match it {
                MediaItem::Image(i) => out.push(i),
                MediaItem::Video(v) => out.extend(v.patches),
                MediaItem::LeftOut(_) => {}
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::test_util::qwen38_vision_spec;

    pub(crate) fn base64(data: &[u8]) -> String {
        super::base64_encode(data)
    }

    /// Deterministic frame `k` of a synthetic video (the generator of the reference dumps).
    pub(crate) fn synthetic_frame(w: usize, h: usize, k: usize) -> Vec<u8> {
        let mut data = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let n = ((x as u32).wrapping_mul(73_856_093)
                    ^ (y as u32).wrapping_mul(19_349_663)
                    ^ (k as u32).wrapping_mul(83_492_791))
                    >> 7;
                data.push((((x * 255) / w.max(1) + k * 17) % 256) as u8);
                data.push(((y * 255) / h.max(1)) as u8);
                data.push((n & 0xFF) as u8);
            }
        }
        data
    }

    fn ppm_url(w: usize, h: usize, data: &[u8]) -> String {
        let mut f = format!("P6\n{w} {h}\n255\n").into_bytes();
        f.extend_from_slice(data);
        format!("data:image/x-portable-pixmap;base64,{}", base64(&f))
    }

    /// An image of any shape is resized into the tower by every processor, and the sizing pass
    /// agrees with the pixel pass.
    #[test]
    fn every_processor_fits_any_image_to_the_planned_tower() {
        use crate::vision::ImageProcessor;
        let shapes = [(1288, 728), (728, 1288), (4000, 3000), (40_000, 1), (1, 9000), (37, 5000), (64, 64)];
        let glimmer = || {
            let mut s = qwen38_vision_spec();
            (s.processor, s.patch, s.merge, s.temporal) = (ImageProcessor::Glimmer, 14, 2, 2);
            (s.min_pixels, s.max_pixels) = (28 * 28, 4096 * 28 * 28);
            s
        };
        let tiles = || {
            let mut s = qwen38_vision_spec();
            (s.processor, s.temporal) = (ImageProcessor::Tiles, 1);
            (s.min_pixels, s.max_pixels) = (1, u64::MAX);
            s
        };
        for (what, spec) in [("glimmer", glimmer()), ("tiles", tiles()), ("qwen", qwen38_vision_spec())] {
            for tower in [256u64, 1024, 4096] {
                let sv = VisionServe::new(spec.clone(), tower, 16_384, MediaLimits::default()).unwrap();
                for (w, h) in shapes {
                    if what == "qwen" && w.max(h) > 200 * w.min(h) {
                        continue; // the reference processor refuses the shape
                    }
                    let url = ppm_url(w, h, &vec![7u8; w * h * 3]);
                    let refs = [MediaRef::Image(url.into())];
                    let sized = RequestMedia::prepare(&refs, &sv, false).unwrap();
                    let c = sized.counts();
                    assert!(c.images == 1 && c.patches <= tower, "{what} {w}x{h} in {tower}: {c:?}");
                    if tower == 1024 {
                        let full = RequestMedia::prepare(&refs, &sv, true).unwrap();
                        assert!(sized.matches_pixels(&full), "{what} {w}x{h}");
                    }
                }
            }
        }
        // the reported case: a 1288 x 728 screenshot, 4784 patches at its own size
        let sv = VisionServe::new(glimmer(), 4096, 16_384, MediaLimits::default()).unwrap();
        let shot = [MediaRef::Image(ppm_url(1288, 728, &vec![9u8; 1288 * 728 * 3]).into())];
        let m = RequestMedia::prepare(&shot, &sv, false).unwrap();
        assert!((3600..=4096).contains(&m.counts().patches), "{:?}", m.counts());
        // a tower that holds it keeps the image at its own size
        let sv = VisionServe::new(glimmer(), 16_384, 16_384, MediaLimits::default()).unwrap();
        assert_eq!(RequestMedia::prepare(&shot, &sv, false).unwrap().counts().patches, 4784);
    }

    /// Files over the limits and conversations with too many images still give a prompt.
    #[test]
    fn what_cannot_be_shown_is_replaced_by_a_note() {
        let img = |w, h, k| MediaRef::Image(ppm_url(w, h, &synthetic_frame(w, h, k)).into());
        // 64 tokens each, 150 per request: the two newest stay, whatever the pass
        let refs = [img(256, 256, 0), img(256, 256, 1), img(256, 256, 2)];
        let sv = serve(4096, 150);
        let full = RequestMedia::prepare(&refs, &sv, true).unwrap();
        let sized = RequestMedia::prepare(&refs, &sv, false).unwrap();
        assert!(sized.matches_pixels(&full));
        assert_eq!((full.counts().images, full.counts().tokens), (2, 128));
        let told: Vec<&str> = full.left_out().collect();
        assert!(told.len() == 1 && told[0].starts_with("image 1 (left out: ") && told[0].contains("150"));
        let text = full.expand_text(&format!("a{IMAGE_BLOCK}b{IMAGE_BLOCK}c{IMAGE_BLOCK}d")).unwrap();
        assert!(text.starts_with("a[Image 1 is not shown: "), "{text}");
        assert!(text.ends_with(&format!("]b{IMAGE_BLOCK}c{IMAGE_BLOCK}d")), "{text}");
        let pad = sv.spec.image_token_id;
        assert_eq!(full.expand_ids(&[1, pad, 2, pad, 3], &sv.spec).unwrap().len(), 3 + 128);
        assert_eq!(full.into_tower_inputs().len(), 2);

        // a canvas or a file over its limit: only that image goes, in any place
        for limits in [
            MediaLimits { max_pixels: 100_000, ..MediaLimits::default() },
            MediaLimits { max_bytes: 300_000, ..MediaLimits::default() },
        ] {
            let sv = VisionServe { limits, ..serve(4096, 4096) };
            let m = RequestMedia::prepare(&[img(256, 256, 0), img(448, 320, 1)], &sv, true).unwrap();
            assert_eq!(m.counts().images, 1);
            assert!(m.left_out().next().unwrap().starts_with("image 2 (left out: "));
            assert!(matches!(&m.items[1], MediaItem::LeftOut(l) if l.note.contains("too large")));
        }
        // more parts than the count limit: the newest
        let sv = VisionServe {
            limits: MediaLimits { max_items: 1, ..MediaLimits::default() },
            ..serve(4096, 4096)
        };
        let m = RequestMedia::prepare(&refs, &sv, false).unwrap();
        assert!(m.counts().images == 1 && matches!(m.items[2], MediaItem::Image(_)));

        // a video takes the rows that are left first; the older image goes when that is too few
        let vid = frames_ref(640, 480, 8, Some(2.0));
        let sv = serve(4096, 66);
        let m = RequestMedia::prepare(&[img(256, 256, 0), vid.clone()], &sv, false).unwrap();
        let c = m.counts();
        assert!(c.images == 0 && c.videos == 1 && c.tokens <= 66, "{c:?}");
        // and an older video before a newer image
        let m = RequestMedia::prepare(&[vid, img(256, 256, 0)], &sv, false).unwrap();
        assert_eq!((m.counts().images, m.counts().videos), (1, 0));
        let text = m.expand_text(&format!("{VIDEO_BLOCK}{IMAGE_BLOCK}")).unwrap();
        assert!(text.starts_with("[Video 1 is not shown: ") && text.ends_with(IMAGE_BLOCK), "{text}");
    }

    fn serve(max_patches: u64, max_tokens: u64) -> VisionServe {
        VisionServe::new(
            qwen38_vision_spec(),
            max_patches,
            max_tokens,
            MediaLimits::default(),
        )
        .unwrap()
    }

    #[test]
    fn common_sizes_give_patch_counts_inside_the_tower() {
        let sv = serve(4096, 4096);
        let n = sv.common_patch_counts();
        assert!(n.len() > 10 && n.len() < 80, "{}", n.len());
        assert!(n.windows(2).all(|w| w[0] < w[1]));
        assert!(n.iter().all(|&c| c <= 4096 && c % 4 == 0 && c >= 256));
        // 1024 x 1024 is the tower's largest image; 1920 x 1080 comes down to 48 x 84 patches
        assert!(n.contains(&4096) && n.contains(&4032));
        // a small tower holds every size at or under its cap
        assert!(serve(256, 4096)
            .common_patch_counts()
            .iter()
            .all(|&c| c <= 256));
    }

    /// A file is read once for all copies of its part, and its size is checked every time.
    #[test]
    fn a_file_of_a_request_is_read_once() {
        let l = MediaLimits::default();
        let url = DataUrl::from("data:image/png;base64,aGVsbG8=");
        let copy = url.clone();
        let first = url.read(&l).unwrap();
        assert_eq!(first, b"hello");
        assert!(std::ptr::eq(first, copy.read(&l).unwrap()));
        let small = MediaLimits { max_bytes: 4, ..l };
        assert!(matches!(copy.read(&small), Err(Refusal::TooLarge(_))));
        // what was read is no part of what the request is known by
        let unread = DataUrl::from("data:image/png;base64,aGVsbG8=");
        assert_eq!((format!("{url:?}"), &url), (format!("{unread:?}"), &unread));
        let bad = DataUrl::from("data:image/png;base64,@@@@");
        assert!(bad.read(&l).is_err() && bad.read(&l).is_err());
    }

    #[test]
    fn inline_bytes_takes_data_urls_only() {
        let l = MediaLimits::default();
        assert_eq!(
            inline_bytes("data:image/png;base64,aGVsbG8=", &l).unwrap(),
            b"hello"
        );
        assert_eq!(inline_bytes("data:;BASE64,aGVsbG8=", &l).unwrap(), b"hello");
        for remote in [
            "https://example.com/a.png",
            "http://x/y.jpg",
            "file:///etc/passwd",
            "a.png",
        ] {
            assert!(
                inline_bytes(remote, &l)
                    .unwrap_err()
                    .contains("not fetched"),
                "{remote}"
            );
        }
        assert!(inline_bytes("data:image/png,rawtext", &l)
            .unwrap_err()
            .contains("not base64"));
        assert!(inline_bytes("data:image/png;base64", &l)
            .unwrap_err()
            .contains("no comma"));
        assert!(inline_bytes("data:image/png;base64,@@@@", &l)
            .unwrap_err()
            .contains("valid base64"));
        assert!(inline_bytes("data:image/png;base64,", &l)
            .unwrap_err()
            .contains("empty"));
        let small = MediaLimits { max_bytes: 4, ..l };
        assert!(inline_bytes("data:image/png;base64,aGVsbG8=", &small)
            .unwrap_err()
            .contains("limit is 4"));
    }

    #[test]
    fn frame_sampling_matches_the_reference_processor() {
        let v = qwen38_vision_spec().video.unwrap();
        // (total frames, frames per second) -> indices the reference keeps
        assert_eq!(sample_frames(7, 24.0, &v).unwrap(), vec![0, 2, 4, 6]);
        assert_eq!(
            sample_frames(7, 2.0, &v).unwrap(),
            vec![0, 1, 2, 3, 4, 5, 6]
        );
        assert_eq!(sample_frames(7, 5.0, &v).unwrap(), vec![0, 2, 4, 6]);
        assert_eq!(sample_frames(1, 24.0, &v).unwrap(), vec![0]);
        assert_eq!(sample_frames(3, 30.0, &v).unwrap(), vec![0, 1, 2]);
        assert_eq!(sample_frames(240, 24.0, &v).unwrap(), REF_240_AT_24);
        assert_eq!(sample_frames(100, 10.0, &v).unwrap(), REF_100_AT_10);
        assert_eq!(
            sample_frames(31, 3.0, &v).unwrap(),
            vec![0, 2, 3, 5, 6, 8, 9, 11, 13, 14, 16, 17, 19, 21, 22, 24, 25, 27, 28, 30]
        );
        assert_eq!(
            sample_frames(50, 7.0, &v).unwrap(),
            vec![0, 4, 8, 11, 15, 19, 23, 26, 30, 34, 38, 41, 45, 49]
        );
        assert!(sample_frames(0, 24.0, &v).is_err());
        // more than the model's most frames: exactly that many, first and last kept
        let long = sample_frames(100_000, 30.0, &v).unwrap();
        assert_eq!((long.len(), long[0], long[767]), (768, 0, 99_999));
        assert_eq!(
            (long[1], long[2], long[383], long[766]),
            (130, 261, 49_934, 99_869)
        );
        assert!(long.windows(2).all(|w| w[0] < w[1]));
    }

    /// `np.linspace(0, total - 1, n).round()` of the reference for 240 frames at 24 fps
    /// (10 s -> 20 frames) and 100 frames at 10 fps (10 s -> 20 frames).
    const REF_240_AT_24: [usize; 20] = [
        0, 13, 25, 38, 50, 63, 75, 88, 101, 113, 126, 138, 151, 164, 176, 189, 201, 214, 226, 239,
    ];
    const REF_100_AT_10: [usize; 20] = [
        0, 5, 10, 16, 21, 26, 31, 36, 42, 47, 52, 57, 63, 68, 73, 78, 83, 89, 94, 99,
    ];

    #[test]
    fn time_labels_round_like_the_reference() {
        // (0 + 0.5) / 2 = 0.25 -> "0.2" (ties to even on the exact value), 1.25 -> "1.2"
        assert_eq!(time_label(0.25), "<0.2 seconds>");
        assert_eq!(time_label(1.25), "<1.2 seconds>");
        assert_eq!(time_label(2.25), "<2.2 seconds>");
        assert_eq!(time_label(3.0), "<3.0 seconds>");
        assert_eq!(time_label(0.35), "<0.3 seconds>");
        assert_eq!(time_label(119.75), "<119.8 seconds>");
        assert_eq!(time_label(0.05), "<0.1 seconds>");
        assert_eq!(time_label(0.15), "<0.1 seconds>");
        assert_eq!(time_label(10.45), "<10.4 seconds>");
        // 7 frames at 2 fps: pairs (0, 0.5) (1, 1.5) (2, 2.5) (3, 3)
        let t: Vec<f64> = (0..7).map(|i| i as f64 / 2.0).collect();
        assert_eq!(patch_times(&t, 2), vec![0.25, 1.25, 2.25, 3.0]);
        assert_eq!(patch_times(&[0.0], 2), vec![0.0]);
    }

    /// A part that cannot be read refuses the message it came with, never a later turn.
    #[test]
    fn an_unreadable_part_is_refused_once_and_left_out_later() {
        let sv = serve(4096, 4096);
        let good = MediaPart::from(MediaRef::Image(ppm_url(256, 256, &synthetic_frame(256, 256, 0)).into()));
        // a JPEG of 256x256 pixels that ends behind its frame header fails in the pixel pass only
        let cut = [0xff, 0xd8, 0xff, 0xc0, 0, 17, 8, 1, 0, 1, 0, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0, 0xff, 0xd9];
        let cut = MediaRef::Image(format!("data:image/jpeg;base64,{}", base64(&cut)).into());
        assert!(RequestMedia::prepare(&[cut.clone()], &sv, false).is_ok());
        let missing = MediaPart { kind: MediaKind::Video, source: Err("no frames".into()), current: true };
        let bad = [
            (MediaRef::Image("https://x/y.png".into()).into(), "image 1"),
            (MediaRef::Image("data:image/png;base64,aGVsbG8=".into()).into(), "image 1"),
            (cut.into(), "image 1"),
            (frames_ref(64, 64, 4, Some(0.0)).into(), "video 1"),
            (missing, "video 1"),
        ];
        for (part, name) in bad {
            let e = RequestMedia::prepare_pass(&[part.clone(), good.clone()], &sv, true, None).unwrap_err();
            assert!(e.starts_with(&format!("{name}: ")), "{e}");
            let old = MediaPart { current: false, ..part };
            let block = if old.kind == MediaKind::Video { VIDEO_BLOCK } else { IMAGE_BLOCK };
            let m = RequestMedia::prepare_pass(&[old, good.clone()], &sv, true, None).unwrap();
            assert_eq!((m.counts().images, m.counts().videos), (1, 0));
            assert!(m.left_out().next().unwrap().starts_with(&format!("{name} (left out: ")));
            let text = m.expand_text(&format!("{block}a{IMAGE_BLOCK}")).unwrap();
            assert!(text.contains("1 is not shown: this server could not read it.]a") && text.ends_with(IMAGE_BLOCK), "{text}");
        }
    }

    #[test]
    fn images_are_prepared_counted_and_limited() {
        let sv = serve(4096, 300);
        let a = ppm_url(256, 256, &synthetic_frame(256, 256, 0));
        let b = ppm_url(448, 320, &synthetic_frame(448, 320, 1));
        let refs = [MediaRef::Image(a.clone().into()), MediaRef::Image(b.clone().into())];
        let m = RequestMedia::prepare(&refs, &sv, true).unwrap();
        let c = m.counts();
        assert_eq!(
            (c.images, c.videos, c.inputs, c.patches, c.tokens),
            (2, 0, 2, 816, 204)
        );
        // sizes without pixels agree with the full preparation
        let plan = RequestMedia::prepare(&refs, &sv, false).unwrap();
        assert_eq!(plan.counts(), c);
        match (&plan.items[1], &m.items[1]) {
            (MediaItem::Image(p), MediaItem::Image(f)) => {
                assert!(p.pixels.is_empty());
                assert_eq!((p.grid_h, p.grid_w), (f.grid_h, f.grid_w));
                assert_eq!(f.pixels.len(), f.n_patches() * f.row_len);
            }
            _ => panic!("images expected"),
        }
        // the embedding rows of the request are a hard limit
        let tight = serve(4096, 203);
        assert_eq!(RequestMedia::prepare(&refs, &tight, false).unwrap().counts().tokens, 140);
        // a tower smaller than the image resizes the image down instead of refusing it
        let small = serve(256, 300);
        let m2 = RequestMedia::prepare(&[MediaRef::Image(b.into())], &small, false).unwrap();
        assert!(m2.counts().patches <= 256);
        // a tower below the model's smallest image is a configuration error
        assert!(VisionServe::new(qwen38_vision_spec(), 128, 0, MediaLimits::default()).is_err());
        // errors name the item
        let bad = [
            MediaRef::Image(a.into()),
            MediaRef::Image("https://x/y.png".into()),
        ];
        assert!(RequestMedia::prepare(&bad, &sv, false)
            .unwrap_err()
            .starts_with("image 2: "));
    }

    fn frames_ref(w: usize, h: usize, n: usize, fps: Option<f64>) -> MediaRef {
        MediaRef::Frames {
            frames: (0..n)
                .map(|k| ppm_url(w, h, &synthetic_frame(w, h, k)).into())
                .collect(),
            fps,
            times: None,
        }
    }

    #[test]
    fn a_frame_list_becomes_temporal_patches_with_times() {
        let sv = serve(4096, 4096);
        // the reference processor on the same 7 frames of 96x64 at 2 fps: grid (4, 4, 6)
        let m = RequestMedia::prepare(&[frames_ref(96, 64, 7, Some(2.0))], &sv, true).unwrap();
        let MediaItem::Video(v) = &m.items[0] else {
            panic!("video expected")
        };
        assert_eq!((v.frames_total, v.frames_kept, v.patches.len()), (7, 7, 4));
        assert_eq!(v.times, vec![0.25, 1.25, 2.25, 3.0]);
        assert!(v.patches.iter().all(|p| (p.grid_h, p.grid_w) == (4, 6)));
        let c = m.counts();
        assert_eq!(
            (c.videos, c.frames, c.inputs, c.patches, c.tokens),
            (1, 7, 4, 96, 24)
        );
        // without a rate: 24 frames per second assumed, 4 frames kept, grid (2, 4, 6)
        let m = RequestMedia::prepare(&[frames_ref(96, 64, 7, None)], &sv, false).unwrap();
        let MediaItem::Video(v) = &m.items[0] else {
            panic!("video expected")
        };
        assert_eq!((v.frames_kept, v.patches.len()), (4, 2));
        assert_eq!(
            v.times.iter().map(|&t| time_label(t)).collect::<Vec<_>>(),
            ["<0.0 seconds>", "<0.2 seconds>"]
        );
        // the last temporal patch of an odd frame count shows its last frame twice
        let m = RequestMedia::prepare(&[frames_ref(96, 64, 3, Some(2.0))], &sv, true).unwrap();
        let MediaItem::Video(v) = &m.items[0] else {
            panic!("video expected")
        };
        let last = &v.patches[1];
        let row = &last.pixels[..last.row_len];
        // a row is channel x 2 frames x 16 x 16: both frames of the padded patch are equal
        assert_eq!(row[..256], row[256..512]);
        let first = &v.patches[0];
        assert_ne!(first.pixels[..256], first.pixels[256..512]);
    }

    /// Reference fingerprints from the checkpoint's own video processor, run on the CPU on the
    /// same synthetic frames: `(width, height, frames, frames per second, grid (t, h, w),
    /// FNV-1a of its f32 patch rows)`. Equal fingerprints mean sampling, the shared resize,
    /// temporal grouping and patch order are bit-identical on that video.
    type FramesRef = (usize, usize, usize, Option<f64>, (usize, usize, usize), u64);
    const REFERENCE_VIDEOS: &[FramesRef] = &[
        (96, 64, 7, Some(2.0), (4, 4, 6), 0x4ee5_a01d_b9c1_916d), // odd count: last frame twice
        (96, 64, 7, None, (2, 4, 6), 0x3fe2_1c6b_4a82_2ebe),      // no rate: 4 of 7 frames
        (320, 200, 5, Some(2.0), (3, 12, 20), 0x18ab_9a76_0548_4580), // height up, width kept
        (70, 50, 4, Some(2.0), (2, 4, 4), 0x63b5_ade8_caf3_e34f), // both sides resized
        (1000, 700, 6, Some(2.0), (3, 44, 62), 0xced7_a0cd_a11b_0152),
        (640, 480, 9, Some(4.0), (2, 30, 40), 0x2287_54eb_bd4e_a24c), // 9 frames at 4 fps -> 4
    ];

    #[test]
    fn videos_match_reference_video_processor_fingerprints() {
        use crate::fp8::f32_to_bf16_rne;
        use crate::vision::preprocess::{fnv1a64_f32, video_rows_f32};
        let sv = serve(16_384, 65_536);
        let vs = &sv.spec;
        let vsp = vs.video.unwrap();
        for &(w, h, n, fps, grid, hash) in REFERENCE_VIDEOS {
            let m = RequestMedia::prepare(&[frames_ref(w, h, n, fps)], &sv, true).unwrap();
            let MediaItem::Video(v) = &m.items[0] else {
                panic!("video expected")
            };
            let p0 = &v.patches[0];
            assert_eq!(
                (v.patches.len(), p0.grid_h, p0.grid_w),
                grid,
                "grid of {w}x{h}x{n}"
            );
            // the same frames through the f32 form of the pipeline
            let kept = sample_frames(n, fps.unwrap_or(DEFAULT_FRAME_RATE), &vsp).unwrap();
            let resized: Vec<Vec<u8>> = kept
                .iter()
                .map(|&k| resize_rgb(&synthetic_frame(w, h, k), w, h, p0.width, p0.height))
                .collect();
            let nk = kept.len();
            let rows = video_rows_f32(
                &resized,
                p0.width,
                p0.height,
                grid.0,
                |g, place| video_group_frame(g, place, vs.temporal, nk),
                vs,
            );
            assert_eq!(fnv1a64_f32(&rows), hash, "pixel fingerprint of {w}x{h}x{n}");
            // and what the engine is handed is exactly those rows rounded to BF16
            let got: Vec<u16> = v
                .patches
                .iter()
                .flat_map(|p| p.pixels.iter().copied())
                .collect();
            let want: Vec<u16> = rows.iter().map(|&x| f32_to_bf16_rne(x)).collect();
            assert!(got == want, "BF16 rows of {w}x{h}x{n}");
        }
    }

    /// Gemma 4: `(width, height, frames, frames per second, patch grid of a frame (h, w), FNV-1a of
    /// the f32 rows of its 32 frames from the tower sizes' processor, and from the unified one's)`,
    /// from the checkpoints' own processors on the same synthetic frames.
    type ClockRef = (usize, usize, usize, f64, (usize, usize), u64, u64);
    const REFERENCE_GEMMA_VIDEOS: &[ClockRef] = &[
        (96, 64, 40, 2.0, (18, 30), 0x439d_84e9_de68_2700, 0xcb96_dd9f_d51f_ea1c),
        (640, 360, 75, 30.0, (18, 33), 0x2580_b4a3_305e_c1d3, 0xbe26_3638_db52_e933),
        (360, 640, 33, 1.0, (33, 18), 0x3f84_0b5f_90d7_5be2, 0x1741_2d4b_d714_8712),
        (1000, 700, 32, 0.5, (21, 30), 0x858f_5869_43d6_f454, 0xc19c_60b1_b875_b790),
        (2000, 40, 64, 25.0, (3, 177), 0xf23b_ac7f_4c7f_aaec, 0x0d00_2eaf_b5cb_23c0),
    ];

    fn gemma_serve(config: &str, max_patches: u64, max_tokens: u64) -> VisionServe {
        let processor = r#"{"video_processor": {"num_frames": 32, "max_soft_tokens": 70, "patch_size": 16,
            "pooling_kernel_size": 3, "resample": 3, "do_sample_frames": true}}"#;
        let spec = crate::engine::gemma4::vision::vision_spec(config, Some(processor), None).unwrap();
        VisionServe::new(spec, max_patches, max_tokens, MediaLimits::default()).unwrap()
    }

    #[test]
    fn gemma_videos_match_the_reference_processors() {
        use crate::engine::gemma4::vision::{prepare_resized, source_rows_f32, Source, tests::{TOWER_31B, UNIFIED_12B}};
        use crate::vision::preprocess::{fnv1a64_f32, RgbImage};
        for unified in [false, true] {
            let sv = gemma_serve(if unified { UNIFIED_12B } else { TOWER_31B }, 2520, 4096);
            // one frame alone is an image of 70 tokens
            let frame_spec = VisionSpec { max_pixels: 70 * 48 * 48, ..sv.spec.clone() };
            let [_, pad] = sv.spec.placeholders();
            for &(w, h, n, fps, (gh, gw), tower, merged) in REFERENCE_GEMMA_VIDEOS {
                let m = RequestMedia::prepare(&[frames_ref(w, h, n, Some(fps))], &sv, true).unwrap();
                let MediaItem::Video(v) = &m.items[0] else {
                    panic!("video expected")
                };
                assert_eq!((v.frames_total, v.frames_kept, v.patches.len()), (n, 32, 32));
                let mut rows = Vec::new();
                let mut text = Vec::new();
                for (i, p) in v.patches.iter().enumerate() {
                    let k = i * n / 32;
                    let img = RgbImage { width: w, height: h, data: synthetic_frame(w, h, k) };
                    let (rh, rw, r) = source_rows_f32(&img, &frame_spec, Source::Video).unwrap();
                    assert_eq!((rh, rw), (gh, gw), "grid of {w}x{h}");
                    rows.extend(r);
                    let small = resize_rgb(&img.data, w, h, 16 * gw, 16 * gh);
                    let alone = prepare_resized(&small, 16 * gw, 16 * gh, (w, h), &frame_spec, Source::Video);
                    assert!(p.pixels == alone.pixels, "frame {i} of {w}x{h}");
                    let s = (k as f64 / fps) as u64;
                    text.push(format!("{:02}:{:02} <|image><|video|><image|>", s / 60, s % 60));
                }
                let want = if unified { merged } else { tower };
                assert_eq!(fnv1a64_f32(&rows), want, "pixel fingerprint of {w}x{h}x{n}, unified {unified}");
                assert_eq!(m.expand_text(&format!("a{pad}b")).unwrap(), format!("a{}b", text.join(" ")));
                assert_eq!(m.counts().tokens as usize, 32 * gh * gw / 9);
            }
        }
    }

    #[test]
    fn gemma_videos_that_are_short_or_have_little_room() {
        use crate::engine::gemma4::vision::tests::TOWER_31B;
        let sv = gemma_serve(TOWER_31B, 2520, 4096);
        let video = |sv: &VisionServe, n| {
            let mut m = RequestMedia::prepare(&[frames_ref(96, 64, n, Some(2.0))], sv, false).unwrap();
            match m.items.remove(0) {
                MediaItem::Video(v) => Some(v),
                _ => None,
            }
        };
        // (the reference refuses fewer than 32 frames; here each is shown once)
        let v = video(&sv, 5).unwrap();
        assert_eq!((v.frames_kept, v.patches.len()), (5, 5));
        assert_eq!(v.times, [0.0, 0.5, 1.0, 1.5, 2.0]);
        // few rows left: smaller frames, never more than there is room for
        let tight = gemma_serve(TOWER_31B, 2520, 320);
        let v = video(&tight, 40).unwrap();
        assert!(v.patches.len() == 32 && v.patches.iter().map(|p| p.n_tokens()).sum::<usize>() <= 320);
        // no room for one row a frame: a note in its place
        assert!(video(&gemma_serve(TOWER_31B, 2520, 31), 40).is_none());
        // the pad of a video is its own token
        assert_eq!(sv.spec.pads(), [258_880, 258_884]);
        assert_eq!([0.9, 59.99, 60.0, 3599.0, 6000.5].map(clock_label), ["00:00", "00:59", "01:00", "59:59", "100:00"]);
    }

    macro_rules! fixture {
        ($path:literal) => {
            (
                $path,
                include_bytes!(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/data/vision/",
                    $path
                ))
                .as_slice(),
            )
        };
    }

    /// Image files through the whole host pipeline (the file's decoder, EXIF orientation, smart
    /// resize, patch rows): `(file, patch grid (rows, columns), FNV-1a of the f32 patch rows)`
    /// from the reference loader and the checkpoint's own image processor on the same file
    /// (`tests/data/vision/make_pipeline_refs.py --fingerprints`). Equal fingerprints mean the
    /// tower gets the rows the reference pipeline computes, bit for bit.
    type StillRef = ((&'static str, &'static [u8]), (usize, usize), u64);
    const REFERENCE_STILLS: &[StillRef] = &[
        (
            fixture!("jpeg/base_420_17x13.jpg"),
            (14, 20),
            0x34e7_00c5_5860_82a1,
        ),
        (
            fixture!("jpeg/prog_420_33x49.jpg"),
            (20, 14),
            0x9496_f076_f0ec_1bd1,
        ),
        (
            fixture!("jpeg/base_422_33x49.jpg"),
            (20, 14),
            0x1fc6_c866_7fbf_914d,
        ),
        (
            fixture!("jpeg/base_440_17x13.jpg"),
            (14, 20),
            0xf093_1b3d_3374_6fd9,
        ),
        (
            fixture!("jpeg/cmyk_17x13.jpg"),
            (14, 20),
            0x702d_e858_dc0a_df59,
        ),
        (
            fixture!("jpeg/gray_17x13.jpg"),
            (14, 20),
            0xc5de_2a48_1604_3125,
        ),
        (
            fixture!("jpeg/restart_420_33x49.jpg"),
            (20, 14),
            0x74de_79c8_bd2c_09c5,
        ),
        (fixture!("png/rgb8.png"), (14, 20), 0x2f7a_9f86_7bb0_9945),
        (fixture!("png/rgba8.png"), (14, 20), 0xf2b8_29d9_2f62_4c21),
        (
            fixture!("png/pal8_trns.png"),
            (14, 20),
            0x255a_aa84_1b5b_9095,
        ),
        (fixture!("png/grey16.png"), (14, 20), 0xc74b_4c59_d992_6b99),
        (fixture!("png/rgb16.png"), (14, 20), 0xf1a9_9f1f_324f_eded),
        (
            fixture!("png/rgb8_adam7.png"),
            (14, 20),
            0xeac3_d70c_d761_0055,
        ),
        (fixture!("png/grey1.png"), (14, 20), 0x62bf_7858_d037_c5c9),
        (fixture!("png/exif.png"), (20, 14), 0xa891_722f_bde7_63d5),
        (
            fixture!("png/apng_first_frame.png"),
            (14, 20),
            0xf18f_5b04_d0e2_4c89,
        ),
        (fixture!("bmp/rgb24.bmp"), (12, 22), 0x512d_edca_bec5_dd41),
        (fixture!("bmp/pal8.bmp"), (12, 22), 0xba97_9dca_b92e_ed29),
        (fixture!("bmp/rgb32.bmp"), (12, 22), 0x512d_edca_bec5_dd41),
        (
            fixture!("bmp/rgb565_masks.bmp"),
            (12, 22),
            0x8271_05df_79b1_8e31,
        ),
        (fixture!("bmp/rle8.bmp"), (12, 26), 0x630f_f199_3a08_e08d),
        (
            fixture!("bmp/pal4_top_down.bmp"),
            (12, 22),
            0x373b_f18c_787b_96fd,
        ),
        (
            fixture!("gif/still_256.gif"),
            (14, 20),
            0x09d5_abaa_be62_a169,
        ),
        (
            fixture!("gif/still_interlaced.gif"),
            (14, 20),
            0xcf5c_6f50_6fd0_ee11,
        ),
        (
            fixture!("gif/still_offset_transparent.gif"),
            (14, 20),
            0xab72_0247_82b0_bed1,
        ),
        // an animation sent as an image is its first frame
        (
            fixture!("gif/anim_dispose.gif"),
            (14, 20),
            0x57b4_35a7_0e4f_889d,
        ),
        // pictures stored turned: the EXIF orientation turns them back before the resize
        (
            fixture!("pipeline/exif_o3.jpg"),
            (14, 22),
            0x6ba0_6961_8eaa_db2d,
        ),
        (
            fixture!("pipeline/exif_o6.jpg"),
            (22, 14),
            0xfb0e_9053_3b31_10d1,
        ),
        (
            fixture!("pipeline/exif_o5.png"),
            (22, 14),
            0x6b90_67f5_4ecf_3d9d,
        ),
        (
            fixture!("pipeline/exif_o8.png"),
            (22, 14),
            0x0804_a19a_2d64_a83d,
        ),
        (
            fixture!("pipeline/exif_o7.webp"),
            (22, 14),
            0x872f_d950_f865_8d75,
        ),
        (
            fixture!("webp/lossy_exif_20x12.webp"),
            (22, 14),
            0x2ea2_293d_a7dc_14c1,
        ),
        (
            fixture!("webp/lossy_q75_33x47.webp"),
            (20, 14),
            0x00bf_c2bb_3797_e579,
        ),
        (
            fixture!("webp/lossy_simple_filter_64x48.webp"),
            (14, 20),
            0x462e_a560_4c11_ff8d,
        ),
        (
            fixture!("webp/lossy_filter_deltas_48x40.webp"),
            (16, 18),
            0xc357_d93b_fcf3_fdb5,
        ),
        (
            fixture!("webp/ll_photo_40x30.webp"),
            (14, 20),
            0x9250_c142_ff9d_5ded,
        ),
        (
            fixture!("webp/ll_pal16_33x9.webp"),
            (10, 32),
            0xc029_1bb4_f915_9f75,
        ),
        (
            fixture!("webp/ll_photo_alpha_31x16.webp"),
            (12, 24),
            0xb7d5_c7cb_e7c3_106d,
        ),
        (
            fixture!("webp/la_24x18.webp"),
            (14, 20),
            0x28e3_3b9d_b398_3cd1,
        ),
        (
            fixture!("webp/anim_mux_mixed.webp"),
            (14, 20),
            0xbab2_3251_2229_aa6d,
        ),
    ];

    #[test]
    fn image_files_match_the_reference_pipeline_fingerprints() {
        use crate::vision::preprocess::{fnv1a64_f32, patch_rows_f32};
        let vs = qwen38_vision_spec();
        let limits = DecodeLimits {
            max_pixels: 1 << 24,
        };
        for &((name, bytes), grid, hash) in REFERENCE_STILLS {
            let img =
                decode::decode_image(bytes, &limits).unwrap_or_else(|e| panic!("{name}: {e}"));
            let (gh, gw, rows) = patch_rows_f32(&img, &vs).unwrap();
            assert_eq!((gh, gw), grid, "grid of {name}");
            assert_eq!(fnv1a64_f32(&rows), hash, "pixel fingerprint of {name}");
            // the header-only size (token counting) agrees with the decoded picture
            let p = decode::probe(bytes).unwrap();
            assert_eq!(
                (p.width, p.height),
                (img.width, img.height),
                "probe of {name}"
            );
        }
    }

    /// Animations through the video path: `(file, grid (temporal patches, rows, columns),
    /// FNV-1a of the f32 patch rows, time labels)` from the reference library's frames through
    /// the checkpoint's own video processor at the rate the file's delays give
    /// (`make_pipeline_refs.py --video --fingerprints`).
    type VideoRef = (
        (&'static str, &'static [u8]),
        (usize, usize, usize),
        u64,
        &'static [&'static str],
    );
    const REFERENCE_ANIMATIONS: &[VideoRef] = &[
        // 30 frames at 10 per second: 6 kept; "1.4" is a rounding tie of the mean of two times
        (
            fixture!("pipeline/anim_30f.gif"),
            (3, 2, 4),
            0xa399_2f74_730d_1974,
            &["0.3", "1.4", "2.6"],
        ),
        // 7 frames at 2 per second: all kept, the last frame twice in the last temporal patch
        (
            fixture!("pipeline/anim_7f.gif"),
            (4, 4, 4),
            0x8399_dc9a_516f_ae8d,
            &["0.2", "1.2", "2.2", "3.0"],
        ),
        // 9 frames at 4 per second (lossless and lossy frames): 4 kept
        (
            fixture!("pipeline/anim_9f.webp"),
            (2, 4, 4),
            0xfc4c_71e0_704c_dbda,
            &["0.4", "1.6"],
        ),
        (
            fixture!("pipeline/anim_9f_lossy.webp"),
            (2, 4, 4),
            0x9f75_ca07_3511_8c9f,
            &["0.4", "1.6"],
        ),
    ];

    #[test]
    fn animations_match_the_reference_video_pipeline_fingerprints() {
        use crate::fp8::f32_to_bf16_rne;
        use crate::vision::preprocess::{fnv1a64_f32, video_rows_f32};
        let sv = serve(16_384, 65_536);
        let vs = &sv.spec;
        let limits = DecodeLimits {
            max_pixels: 1 << 24,
        };
        for &((name, bytes), grid, hash, labels) in REFERENCE_ANIMATIONS {
            let url = format!("data:image/gif;base64,{}", base64(bytes));
            let m = RequestMedia::prepare(&[MediaRef::Animation(url.into())], &sv, true)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let MediaItem::Video(v) = &m.items[0] else {
                panic!("video expected")
            };
            let p0 = &v.patches[0];
            assert_eq!(
                (v.patches.len(), p0.grid_h, p0.grid_w),
                grid,
                "grid of {name}"
            );
            let got: Vec<String> = v.times.iter().map(|&t| format!("{t:.1}")).collect();
            assert_eq!(got, labels, "time labels of {name}");
            // the kept frames again, through the f32 form of the rows
            let scan = decode::scan_frames(bytes).unwrap();
            let total = scan.delays_ms.len();
            let ms: u64 = scan.delays_ms.iter().map(|&d| u64::from(d)).sum();
            let kept = sample_frames(total, total as f64 * 1000.0 / ms as f64, &vs.video.unwrap())
                .unwrap();
            assert_eq!(
                (v.frames_total, v.frames_kept),
                (total, kept.len()),
                "{name}"
            );
            let mut resized = Vec::new();
            decode::decode_frames(bytes, &limits, &kept, &mut |w, h, rgb| {
                resized.push(resize_rgb(rgb, w, h, p0.width, p0.height));
                Ok(())
            })
            .unwrap();
            let n = kept.len();
            let rows = video_rows_f32(
                &resized,
                p0.width,
                p0.height,
                grid.0,
                |g, place| video_group_frame(g, place, vs.temporal, n),
                vs,
            );
            assert_eq!(fnv1a64_f32(&rows), hash, "pixel fingerprint of {name}");
            let bf16: Vec<u16> = v
                .patches
                .iter()
                .flat_map(|p| p.pixels.iter().copied())
                .collect();
            assert!(
                bf16 == rows.iter().map(|&x| f32_to_bf16_rne(x)).collect::<Vec<_>>(),
                "{name}"
            );
        }
    }

    /// Checks the whole host pipeline (file decoder, EXIF orientation, resize, patch rows)
    /// against records of the reference loader and image processor: set
    /// `GAUDIUM_IMAGE_PIPELINE_REF_DIR` to a directory written by
    /// `tests/data/vision/make_pipeline_refs.py` and run with `--ignored`. Every `<file>` there
    /// with a `<file>.f32` (the processor's patch rows) and a `<file>.json` (its grid and pixel
    /// cap) must give the same rows bit for bit.
    #[test]
    #[ignore = "needs GAUDIUM_IMAGE_PIPELINE_REF_DIR with reference pipeline records"]
    fn reference_pipeline_records_match_bit_for_bit() {
        use crate::json::parse_json;
        use crate::vision::preprocess::patch_rows_f32;
        let dir = std::path::PathBuf::from(
            std::env::var("GAUDIUM_IMAGE_PIPELINE_REF_DIR")
                .expect("GAUDIUM_IMAGE_PIPELINE_REF_DIR is not set"),
        );
        let limits = DecodeLimits {
            max_pixels: 256_000_000,
        };
        let (mut checked, mut bad) = (0usize, Vec::new());
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let (rows_path, meta_path) = (
                dir.join(format!("{name}.f32")),
                dir.join(format!("{name}.json")),
            );
            if name.ends_with(".f32") || name.ends_with(".json") {
                continue;
            }
            // an animation's record: the file as a video
            let video_rows = dir.join(format!("{name}.video.f32"));
            if video_rows.exists() {
                let meta = parse_json(
                    &std::fs::read_to_string(dir.join(format!("{name}.video.json"))).unwrap(),
                )
                .unwrap();
                let grid: Vec<usize> = meta
                    .get("grid")
                    .unwrap()
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_u64().unwrap() as usize)
                    .collect();
                let labels: Vec<String> = meta
                    .get("labels")
                    .unwrap()
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_str().unwrap().to_string())
                    .collect();
                let url = format!(
                    "data:application/octet-stream;base64,{}",
                    base64(&std::fs::read(&path).unwrap())
                );
                checked += 1;
                match RequestMedia::prepare(
                    &[MediaRef::Animation(url.into())],
                    &serve(65_536, 1 << 20),
                    true,
                ) {
                    Ok(m) => {
                        let MediaItem::Video(v) = &m.items[0] else {
                            panic!("video expected")
                        };
                        let got_labels: Vec<String> =
                            v.times.iter().map(|&t| time_label(t)).collect();
                        let p0 = &v.patches[0];
                        let want: Vec<u16> = std::fs::read(&video_rows)
                            .unwrap()
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|b| crate::fp8::f32_to_bf16_rne(f32::from_le_bytes(*b)))
                            .collect();
                        let got: Vec<u16> = v
                            .patches
                            .iter()
                            .flat_map(|p| p.pixels.iter().copied())
                            .collect();
                        if vec![v.patches.len(), p0.grid_h, p0.grid_w] != grid {
                            bad.push(format!(
                                "{name}: video grid {}x{}x{}, reference {grid:?}",
                                v.patches.len(),
                                p0.grid_h,
                                p0.grid_w
                            ));
                        } else if got_labels != labels {
                            bad.push(format!(
                                "{name}: time labels {got_labels:?}, reference {labels:?}"
                            ));
                        } else if got != want {
                            bad.push(format!("{name}: video patch rows differ"));
                        }
                    }
                    Err(e) => bad.push(format!("{name}: {e}")),
                }
                continue;
            }
            if !rows_path.exists() {
                continue;
            }
            let meta = parse_json(&std::fs::read_to_string(&meta_path).unwrap()).unwrap();
            let grid = meta.get("grid").unwrap().as_array().unwrap();
            let want_grid = (
                grid[0].as_u64().unwrap() as usize,
                grid[1].as_u64().unwrap() as usize,
            );
            let mut vs = qwen38_vision_spec();
            vs.max_pixels = meta.get("max_pixels").unwrap().as_u64().unwrap();
            let got = decode::decode_image(&std::fs::read(&path).unwrap(), &limits)
                .and_then(|img| patch_rows_f32(&img, &vs));
            checked += 1;
            match got {
                Ok((gh, gw, rows)) => {
                    let bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
                    if (gh, gw) != want_grid {
                        bad.push(format!("{name}: grid {gh}x{gw}, reference {want_grid:?}"));
                    } else if bytes != std::fs::read(&rows_path).unwrap() {
                        bad.push(format!("{name}: patch rows differ"));
                    }
                }
                Err(e) => bad.push(format!("{name}: {e}")),
            }
        }
        assert!(checked > 0, "no reference records in {}", dir.display());
        assert!(
            bad.is_empty(),
            "{} of {checked} differ:\n{}",
            bad.len(),
            bad.join("\n")
        );
        eprintln!("{checked} files bit-identical to the reference pipeline");
    }

    #[test]
    fn video_errors_and_budgets() {
        let sv = serve(4096, 4096);
        let timed = |times: Vec<f64>| MediaRef::Frames {
            frames: (0..3)
                .map(|k| ppm_url(64, 64, &synthetic_frame(64, 64, k)).into())
                .collect(),
            fps: None,
            times: Some(times),
        };
        assert!(RequestMedia::prepare(&[timed(vec![0.0, 1.0])], &sv, false)
            .unwrap_err()
            .contains("2 timestamps for 3 frames"));
        assert!(
            RequestMedia::prepare(&[timed(vec![0.0, 2.0, 1.0])], &sv, false)
                .unwrap_err()
                .contains("not decreasing")
        );
        let m = RequestMedia::prepare(&[timed(vec![0.0, 1.0, 4.0])], &sv, false).unwrap();
        let MediaItem::Video(v) = &m.items[0] else {
            panic!("video expected")
        };
        assert_eq!(v.times, vec![0.5, 4.0]);
        // frames of different sizes are refused
        let mixed = MediaRef::Frames {
            frames: vec![
                ppm_url(64, 64, &synthetic_frame(64, 64, 0)).into(),
                ppm_url(96, 64, &synthetic_frame(96, 64, 1)).into(),
            ],
            fps: Some(2.0),
            times: None,
        };
        assert!(RequestMedia::prepare(&[mixed], &sv, true)
            .unwrap_err()
            .contains("must have one size"));
        // frames smaller than one token are refused like the reference refuses them
        assert!(
            RequestMedia::prepare(&[frames_ref(20, 20, 4, Some(2.0))], &sv, false)
                .unwrap_err()
                .contains("smaller than 32")
        );
        assert!(
            RequestMedia::prepare(&[frames_ref(64, 64, 4, Some(0.0))], &sv, false)
                .unwrap_err()
                .contains("fps")
        );
        // a model without video settings takes none
        let mut spec = qwen38_vision_spec();
        spec.video = None;
        let no_video = VisionServe::new(spec, 4096, 4096, MediaLimits::default()).unwrap();
        assert!(
            RequestMedia::prepare(&[frames_ref(64, 64, 4, Some(2.0))], &no_video, false)
                .unwrap_err()
                .contains("no video input")
        );
        // few embedding rows left: the video is resized down to fit them
        let tight = serve(4096, 16);
        let m =
            RequestMedia::prepare(&[frames_ref(640, 480, 8, Some(2.0))], &tight, false).unwrap();
        assert!(m.counts().tokens <= 16, "{:?}", m.counts());
        assert_eq!(m.counts().inputs, 4);
        let none = serve(4096, 3);
        let m = RequestMedia::prepare(&[frames_ref(640, 480, 8, Some(2.0))], &none, false).unwrap();
        assert!(m.counts().videos == 0 && m.left_out().next().unwrap().contains("temporal patches need at least 4"));
        // a small tower caps every frame
        let small = serve(256, 4096);
        let m =
            RequestMedia::prepare(&[frames_ref(640, 480, 8, Some(2.0))], &small, false).unwrap();
        let MediaItem::Video(v) = &m.items[0] else {
            panic!("video expected")
        };
        assert!(v.patches[0].n_patches() <= 256);
    }

    #[test]
    fn prompt_text_and_ids_are_expanded_in_order() {
        let sv = serve(4096, 4096);
        let vs = &sv.spec;
        let img = MediaRef::Image(ppm_url(256, 256, &synthetic_frame(256, 256, 0)).into());
        let vid = frames_ref(96, 64, 7, Some(2.0));
        let m = RequestMedia::prepare(&[img.clone(), vid.clone()], &sv, false).unwrap();
        let text = format!("A{IMAGE_BLOCK}B{VIDEO_BLOCK}C");
        let out = m.expand_text(&text).unwrap();
        assert_eq!(
            out,
            format!(
                "A{IMAGE_BLOCK}B<0.2 seconds>{VIDEO_BLOCK}<1.2 seconds>{VIDEO_BLOCK}<2.2 seconds>{VIDEO_BLOCK}<3.0 seconds>{VIDEO_BLOCK}C"
            )
        );
        // order and count are checked
        assert!(m
            .expand_text(&format!("{VIDEO_BLOCK}{IMAGE_BLOCK}"))
            .unwrap_err()
            .contains("not in the order"));
        assert!(m
            .expand_text(IMAGE_BLOCK)
            .unwrap_err()
            .contains("more images and videos than"));
        assert!(m
            .expand_text(&format!("{text}{IMAGE_BLOCK}"))
            .unwrap_err()
            .contains("more image or video placeholders"));

        // ids: start, pad, end per input; the video's four patches use the video pad
        let (s, e, ip, vp) = (
            vs.vision_start_id,
            vs.vision_end_id,
            vs.image_token_id,
            vs.video_token_id,
        );
        let mut ids = vec![1, s, ip, e, 2];
        for _ in 0..4 {
            ids.extend([7, s, vp, e]);
        }
        ids.push(3);
        let x = m.expand_ids(&ids, vs).unwrap();
        assert_eq!(x.iter().filter(|&&t| t == ip).count(), 64);
        assert_eq!(x.iter().filter(|&&t| t == vp).count(), 24);
        assert_eq!(x.len(), ids.len() - 5 + 64 + 24);
        // an image pad where a video pad belongs is refused
        let mut wrong = ids.clone();
        wrong[6] = ip;
        assert!(m
            .expand_ids(&wrong, vs)
            .unwrap_err()
            .contains("not in the order"));
        let mut extra = ids.clone();
        extra.extend([s, ip, e]);
        assert!(m
            .expand_ids(&extra, vs)
            .unwrap_err()
            .contains("more image or video placeholders"));
        // the engine gets five inputs: the image, then the temporal patches
        let full = RequestMedia::prepare(&[img, vid], &sv, true).unwrap();
        assert_eq!(full.into_tower_inputs().len(), 5);
    }
}

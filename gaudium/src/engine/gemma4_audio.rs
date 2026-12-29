//! Audio input of the Gemma 4 engine: the geometry of the E sizes' audio encoder, the raw form of
//! the 12B, a request's admission against the plan, and the runs of placeholder rows a prompt has
//! for its images and clips.
//!
//! The encoder (`audio_config.model_type: gemma4_audio`, the E2B and the E4B) turns a clip's T
//! log-mel frames of `mel` bins into ceil(T / 4) soft tokens: two subsampling stages, each a 3 x 3
//! convolution with stride 2 and one position of padding before each axis (time, mel bin), then a
//! LayerNorm over its channels and a ReLU; a linear layer to the encoder's width, its layers, the
//! output projection and the model's projection to the decoder's width. Every stage is causal in
//! time but for the convolutions' one frame of look-ahead, which is zero at the end of a clip.
//!
//! `gemma4/direct/audio.rs` runs it on the card. The sizes and limits come from
//! `verified/gemma4_audio.bend`.

#[path = "gemma4_audio_run.rs"]
pub mod run;

use crate::json::{parse_json, JsonValue};
use crate::model_spec::checked_layers;
use crate::vision::media::Refusal;
use crate::verified::{
    af_tokens, af_rate_len, g4_audio_ctx_valid, g4a_clip_cap, g4a_half, g4a_raw_tokens, g4a_s2_positions, ikv_rows_match, vis_rows_fit,
};

/// Channels of one attention head and of one block of the norm kernels (`gaudium_ga_relattn`
/// works on heads of 128 channels).
pub const HEAD_CHANNELS: u64 = 128;
/// Widest band of keys `gaudium_ga_relattn` takes (its distance table's columns).
pub const MAX_BAND: u64 = 16;
/// Most channels `gaudium_ga_lnrelu` takes (one block, an even count).
pub const MAX_SUB_CHANNELS: u64 = 128;
/// The clip length the processor cuts at when its config does not say (30 s).
pub const DEFAULT_CLIP_TOKENS: u64 = 750;
/// Most audio soft tokens a request may be planned for (`--audio-max-tokens`; far above any
/// context, it keeps the budget's sums inside 64 bits).
pub const MAX_REQUEST_TOKENS: u64 = 1 << 24;

/// Which of the two audio paths a checkpoint has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum G4aKind {
    /// The E sizes: an encoder over log-mel frames (`gemma4_audio`).
    Encoder,
    /// The 12B: one soft token per frame of `spt` raw samples, a weightless RMS norm and the
    /// embedder's projection (`gemma4_unified_audio`), no encoder.
    Raw,
}

/// Geometry of the audio path, from `audio_config`, the decoder's width and the feature
/// extractor's mel bins (encoder) or samples per soft token (raw).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct G4aDims {
    pub kind: G4aKind,
    /// Raw form: samples per soft token (the width of its input rows); 0 for the encoder.
    pub spt: u64,
    /// Encoder width.
    pub hid: u64,
    pub nh: u64,
    pub layers: u64,
    /// Keys a frame attends: itself and the frames before it (`attention_context_left - 1`).
    pub band: u64,
    /// Depthwise convolution taps.
    pub kw: u64,
    /// Channels of the two subsampling stages.
    pub c0: u64,
    pub c1: u64,
    /// Mel bins of a frame, and of the two stages' outputs.
    pub mel: u64,
    pub f0: u64,
    pub f1: u64,
    /// Output projection width (`output_proj_dims`) and the decoder's width.
    pub out: u64,
    pub dec_hid: u64,
    pub eps: f32,
    /// Score soft cap (`attention_logit_cap`).
    pub cap: f32,
    /// Weight of the feed-forward blocks' residual (`residual_weight`).
    pub resw: f32,
    /// Clamped projections (`use_clipped_linears`).
    pub clipped: bool,
}

fn audio_config(root: &JsonValue) -> Option<&JsonValue> {
    root.get("audio_config").filter(|v| v.as_object().is_some())
}

/// The audio path a `config.json` describes (`None`: no audio path this engine runs).
pub fn audio_kind(config_json: &str) -> Option<G4aKind> {
    let root = parse_json(config_json).ok()?;
    match audio_config(&root)?.get("model_type")?.as_str()? {
        "gemma4_audio" => Some(G4aKind::Encoder),
        "gemma4_unified_audio" => Some(G4aKind::Raw),
        _ => None,
    }
}

/// The audio path of the model in `model_dir` and what it is planned for with `request_tokens`
/// audio soft tokens a request (`None`: no audio path, or no budget).
pub fn audio_model(model_dir: &std::path::Path, request_tokens: u64) -> Result<Option<(G4aDims, AudioBudget)>, String> {
    if request_tokens == 0 {
        return Ok(None);
    }
    let Ok(cfg) = std::fs::read_to_string(model_dir.join("config.json")) else {
        return Ok(None);
    };
    let Some(kind) = audio_kind(&cfg) else {
        return Ok(None);
    };
    let proc_text = std::fs::read_to_string(model_dir.join("processor_config.json")).ok();
    Ok(match kind {
        G4aKind::Encoder => {
            let (cut, mel) = processor_limits(proc_text.as_deref())?;
            let d = G4aDims::from_config_json(&cfg, mel)?;
            AudioBudget::new(request_tokens, cut).map(|b| (d, b))
        }
        G4aKind::Raw => {
            let d = G4aDims::raw_from_config_json(&cfg, proc_text.as_deref())?;
            AudioBudget::new_raw(request_tokens).map(|b| (d, b))
        }
    })
}

/// Samples past the longest clip that are cut from one without a word: a clip of the full length may
/// come out a few samples longer from a recorder or another sample rate. 10 ms.
const ROUNDING: u64 = crate::audio::HOP as u64;

/// The features of a WAV clip, for every model with audio input: decoded, its channels averaged,
/// resampled to the model's rate, then log-mel frames (the encoder) or frames of samples (the raw
/// form). A clip longer than the budget's longest one is refused with both lengths. The E sizes' own
/// processor would cut it at 30 s; an answer from a part of the clip would not say so.
// TODO(rusty-bends-overhaul): an accepted clip has at most the budget's clip tokens and loses at most
// ROUNDING samples.
pub fn clip_from_wav(d: &G4aDims, budget: &AudioBudget, bytes: &[u8]) -> Result<crate::audio::ClipFeatures, Refusal> {
    let w = crate::audio::wav::decode(bytes).map_err(Refusal::Invalid)?;
    let rate = u64::from(crate::audio::RATE);
    let n = af_rate_len(w.samples.len() as u64, u64::from(w.rate), rate);
    let most = budget.clip_tokens.saturating_mul(d.token_samples());
    if n > most.saturating_add(ROUNDING) {
        return Err(Refusal::TooLarge(format!(
            "a clip of {:.2} s ({} soft tokens) is longer than the {:.2} s ({} soft tokens) this server takes in one clip{}",
            n as f64 / rate as f64,
            g4a_raw_tokens(n, d.token_samples()),
            most as f64 / rate as f64,
            budget.clip_tokens,
            // more than their processor's 30 s is not to be had
            if d.kind == G4aKind::Raw || budget.clip_tokens < DEFAULT_CLIP_TOKENS { " (--audio-max-tokens)" } else { "" },
        )));
    }
    let n = usize::try_from(n.min(most)).map_err(|_| Refusal::Invalid("an audio clip past the address space".into()))?;
    let samples = crate::audio::wav::resample(&w.samples, w.rate, crate::audio::RATE, n);
    Ok(match d.kind {
        G4aKind::Encoder => crate::audio::features(&samples).map_err(|e| Refusal::Invalid(e.to_string()))?,
        G4aKind::Raw => raw_frames(&samples, d.spt),
    })
}

/// The raw form's frames of a clip of 16 kHz samples: `tokens` rows of `spt` samples (the last
/// zero-padded, as the processor pads it); `frames` holds the sample count.
pub fn raw_frames(samples: &[f32], spt: u64) -> crate::audio::ClipFeatures {
    // frames of no samples hold nothing (`raw_from_config_json` refuses them; a guard here too)
    let spt = spt.max(1);
    let tokens = g4a_raw_tokens(samples.len() as u64, spt) as usize;
    let mut mel = vec![0f32; tokens * spt as usize];
    mel[..samples.len()].copy_from_slice(samples);
    crate::audio::ClipFeatures {
        frames: samples.len(),
        tokens,
        mel,
    }
}

impl G4aDims {
    /// The encoder of `config_json` for frames of `mel` bins (the feature extractor's
    /// `feature_size`).
    pub fn from_config_json(config_json: &str, mel: u64) -> Result<Self, String> {
        let root = parse_json(config_json).map_err(|e| format!("config.json: {e}"))?;
        let ac = audio_config(&root).ok_or("config.json has no audio_config")?;
        if ac.get("model_type").and_then(JsonValue::as_str) != Some("gemma4_audio") {
            return Err("audio_config.model_type is not gemma4_audio".into());
        }
        let text = root.get("text_config").unwrap_or(&root);
        let dec_hid = text
            .get("hidden_size")
            .and_then(JsonValue::as_u64)
            .ok_or("text_config.hidden_size is missing")?;
        let u = |key: &str| ac.get(key).and_then(JsonValue::as_u64);
        let need = |key: &str| u(key).ok_or_else(|| format!("audio_config.{key} is missing"));
        let f = |key: &str, default: f64| ac.get(key).and_then(JsonValue::as_f64).unwrap_or(default) as f32;
        let (left, right) = (need("attention_context_left")?, u("attention_context_right").unwrap_or(0));
        if !g4_audio_ctx_valid(left, right) {
            return Err(format!(
                "audio_config: attention_context_left {left} / right {right}: the encoder runs causal bands only"
            ));
        }
        if let Some(act) = ac.get("hidden_act").and_then(JsonValue::as_str) {
            if act != "silu" {
                return Err(format!("audio_config.hidden_act {act}: the encoder runs SiLU"));
            }
        }
        let ch = ac
            .get("subsampling_conv_channels")
            .and_then(JsonValue::as_array)
            .ok_or("audio_config.subsampling_conv_channels is missing")?;
        let chans: Vec<u64> = ch.iter().filter_map(JsonValue::as_u64).collect();
        if chans.len() != 2 || chans.len() != ch.len() {
            return Err("audio_config.subsampling_conv_channels: the encoder has two subsampling stages".into());
        }
        let f0 = g4a_half(mel);
        let d = Self {
            kind: G4aKind::Encoder,
            spt: 0,
            hid: need("hidden_size")?,
            nh: need("num_attention_heads")?,
            layers: need("num_hidden_layers")?,
            // a key at distance `left - 1` is masked by the reference's band rule (0 <= d < left - 1)
            band: left - 1,
            kw: need("conv_kernel_size")?,
            c0: chans[0],
            c1: chans[1],
            mel,
            f0,
            f1: g4a_half(f0),
            out: need("output_proj_dims")?,
            dec_hid,
            eps: f("rms_norm_eps", 1e-6),
            cap: f("attention_logit_cap", 50.0),
            resw: f("residual_weight", 0.5),
            clipped: ac
                .get("use_clipped_linears")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false),
        };
        d.validate()?;
        Ok(d)
    }

    /// The raw form of `config_json` (`gemma4_unified_audio`), checked against the feature
    /// extractor of `processor_json`.
    pub fn raw_from_config_json(config_json: &str, processor_json: Option<&str>) -> Result<Self, String> {
        let root = parse_json(config_json).map_err(|e| format!("config.json: {e}"))?;
        let ac = audio_config(&root).ok_or("config.json has no audio_config")?;
        if ac.get("model_type").and_then(JsonValue::as_str) != Some("gemma4_unified_audio") {
            return Err("audio_config.model_type is not gemma4_unified_audio".into());
        }
        let text = root.get("text_config").unwrap_or(&root);
        let dec_hid = text
            .get("hidden_size")
            .and_then(JsonValue::as_u64)
            .ok_or("text_config.hidden_size is missing")?;
        let u = |key: &str| ac.get(key).and_then(JsonValue::as_u64);
        let spt = u("audio_samples_per_token").ok_or("audio_config.audio_samples_per_token is missing")?;
        let emb = u("audio_embed_dim").or_else(|| u("hidden_size")).unwrap_or(spt);
        let out = u("output_proj_dims").unwrap_or(emb);
        // a soft token's input is its frame of samples, and the embedder normalises and projects
        // that row itself
        if emb != spt || out != spt {
            return Err(format!(
                "audio_config: audio_embed_dim {emb} and output_proj_dims {out} must be audio_samples_per_token ({spt})"
            ));
        }
        if let Some(text) = processor_json {
            let p = parse_json(text).map_err(|e| format!("processor_config.json: {e}"))?;
            if let Some(fe) = p.get("feature_extractor") {
                let ty = fe.get("feature_extractor_type").and_then(JsonValue::as_str).unwrap_or("");
                if ty != "Gemma4UnifiedAudioFeatureExtractor" {
                    return Err(format!("processor_config.json feature_extractor_type {ty:?}: the raw form reads frames of samples"));
                }
                if fe.get("audio_samples_per_token").and_then(JsonValue::as_u64).is_some_and(|v| v != spt) {
                    return Err("processor_config.json audio_samples_per_token disagrees with audio_config".into());
                }
                if fe.get("sampling_rate").and_then(JsonValue::as_u64).is_some_and(|r| r != u64::from(crate::audio::RATE)) {
                    return Err(format!("processor_config.json sampling_rate: the frontend makes {} Hz", crate::audio::RATE));
                }
                if fe.get("padding_value").and_then(JsonValue::as_f64).is_some_and(|v| v != 0.0) {
                    return Err("processor_config.json padding_value: the raw form pads with zeros".into());
                }
            }
        }
        let d = Self {
            kind: G4aKind::Raw,
            spt,
            hid: spt,
            nh: 0,
            layers: 0,
            band: 0,
            kw: 0,
            c0: 0,
            c1: 0,
            mel: 0,
            f0: 0,
            f1: 0,
            out,
            dec_hid,
            eps: ac.get("rms_norm_eps").and_then(JsonValue::as_f64).unwrap_or(1e-6) as f32,
            cap: 0.0,
            resw: 0.0,
            clipped: false,
        };
        if spt == 0 || spt % HEAD_CHANNELS != 0 || dec_hid == 0 || dec_hid % HEAD_CHANNELS != 0 {
            return Err(format!(
                "raw audio rows of {spt} samples and a decoder of {dec_hid}: the norm kernel takes whole blocks of {HEAD_CHANNELS}"
            ));
        }
        Ok(d)
    }

    /// The sizes the kernels and the host layout take.
    pub fn validate(&self) -> Result<(), String> {
        checked_layers("audio_config: num_hidden_layers", self.layers)?;
        let blocks = |c: u64| c > 0 && c % HEAD_CHANNELS == 0;
        if self.nh == 0 || self.hid != self.nh * HEAD_CHANNELS {
            return Err(format!(
                "audio encoder width {} with {} heads: the attention kernel takes heads of {HEAD_CHANNELS} channels",
                self.hid, self.nh
            ));
        }
        if !blocks(self.out) || !blocks(self.dec_hid) {
            return Err(format!(
                "audio widths {} / {} must be whole blocks of {HEAD_CHANNELS} channels",
                self.out, self.dec_hid
            ));
        }
        if self.band == 0 || self.band > MAX_BAND {
            return Err(format!("audio attention band {}: the kernel takes 1 to {MAX_BAND} keys", self.band));
        }
        for c in [self.c0, self.c1] {
            if c == 0 || c > MAX_SUB_CHANNELS || c % 2 == 1 {
                return Err(format!(
                    "audio subsampling stage of {c} channels: the norm kernel takes an even count up to {MAX_SUB_CHANNELS}"
                ));
            }
        }
        if self.layers == 0 || self.kw == 0 || self.mel == 0 {
            return Err("audio_config: an encoder needs layers, a convolution and mel bins".into());
        }
        Ok(())
    }

    /// Values of a soft token's input row to the encoder's first linear layer: its stage-2 bins
    /// of `c1` channels each, bin-major (`g4a_s2_positions`; every (bin, channel) value's index
    /// `g4a_s1_row(f, c, c1)` lies inside: `g4a_s2_positions_cover`). The checkpoint's weight is
    /// checked against it at load.
    pub fn in_width(&self) -> u64 {
        g4a_s2_positions(self.f1, self.c1)
    }

    /// Values of one soft token's input row: its raw samples, or the log-mel frames the two stages
    /// halve twice.
    pub fn row_values(&self) -> u64 {
        match self.kind {
            G4aKind::Raw => self.spt,
            G4aKind::Encoder => 4 * self.mel,
        }
    }

    /// Samples of one soft token: a frame of the raw form, or the four log-mel frames the two stages
    /// halve twice.
    pub fn token_samples(&self) -> u64 {
        match self.kind {
            G4aKind::Raw => self.spt,
            G4aKind::Encoder => 4 * crate::audio::HOP as u64,
        }
    }
}

/// The clip length in soft tokens the checkpoint's processor cuts at (`audio_seq_length`), and
/// the frames' mel bins (`feature_size`), from `processor_config.json`.
pub fn processor_limits(processor_json: Option<&str>) -> Result<(u64, u64), String> {
    let Some(text) = processor_json else {
        return Ok((DEFAULT_CLIP_TOKENS, crate::audio::MELS as u64));
    };
    let p = parse_json(text).map_err(|e| format!("processor_config.json: {e}"))?;
    let clip = p
        .get("audio_seq_length")
        .and_then(JsonValue::as_u64)
        .unwrap_or(DEFAULT_CLIP_TOKENS);
    let fe = p.get("feature_extractor");
    let mel = fe
        .and_then(|f| f.get("feature_size"))
        .and_then(JsonValue::as_u64)
        .unwrap_or(crate::audio::MELS as u64);
    if mel != crate::audio::MELS as u64 {
        return Err(format!(
            "processor_config.json feature_size {mel}: the frontend makes {} mel bins",
            crate::audio::MELS
        ));
    }
    Ok((clip, mel))
}

// ============================================================================
// The plan's sizes and a request's admission
// ============================================================================

/// What the plan holds for audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioBudget {
    /// Soft tokens of the longest clip taken: the processor's cut, lowered to the request budget.
    pub clip_tokens: u64,
    /// Audio soft tokens one request may hold (`--audio-max-tokens`).
    pub request_tokens: u64,
}

impl AudioBudget {
    /// The budget for `request_tokens` audio tokens a request and clips the processor cuts at
    /// `clip_cut` tokens (`None` when it holds no clip).
    pub fn new(request_tokens: u64, clip_cut: u64) -> Option<Self> {
        let clip_tokens = g4a_clip_cap(request_tokens, clip_cut);
        (clip_tokens > 0).then_some(Self { clip_tokens, request_tokens })
    }

    /// The raw form's budget: `request_tokens` a request, and a clip up to all of them (its
    /// processor cuts no clip).
    pub fn new_raw(request_tokens: u64) -> Option<Self> {
        Self::new(request_tokens, request_tokens)
    }

    /// Checks a request's clips (their soft tokens, in prompt order) against the plan. Refused with the numbers when a clip or the request is larger than
    /// the plan holds.
    pub fn admit(&self, clips: &[u64]) -> Result<(), String> {
        let mut total = 0u64;
        for (k, &t) in clips.iter().enumerate() {
            if !vis_rows_fit(0, t, self.clip_tokens) {
                return Err(format!(
                    "audio clip {k} has {t} soft tokens; this engine is planned for clips of at most {} (--audio-max-tokens, the processor's cut)",
                    self.clip_tokens
                ));
            }
            if !vis_rows_fit(total, t, self.request_tokens) {
                return Err(format!(
                    "the request's audio clips hold more than {} soft tokens (clip {k} brings {} to {}); this engine is planned for {} a request (--audio-max-tokens)",
                    self.request_tokens,
                    total,
                    total.saturating_add(t),
                    self.request_tokens
                ));
            }
            total += t;
        }
        Ok(())
    }
}

/// Soft tokens of a clip of `frames` real frames: the prompt's placeholder rows for it.
pub fn clip_tokens(frames: u64) -> u64 {
    af_tokens(frames)
}

// ============================================================================
// Where a request's soft tokens land
// ============================================================================

/// Kind of a run of placeholder rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Audio,
}

/// One run of a prompt's placeholder rows: an image's or a clip's soft tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MediaRun {
    pub kind: MediaKind,
    /// First prompt row and rows.
    pub start: usize,
    pub len: usize,
}

/// The runs of image placeholders (`image_pads`: an image's and a video frame's, see
/// [`crate::vision::VisionSpec::pads`]) and audio placeholders (`audio_pad`) of a prompt,
/// in prompt order. Two runs of one kind that touch are
/// one run (the prompt's text puts markers between media).
pub fn media_runs(prompt_ids: &[i32], image_pads: &[i32], audio_pad: Option<i32>) -> Vec<MediaRun> {
    let mut runs: Vec<MediaRun> = Vec::new();
    for (i, &t) in prompt_ids.iter().enumerate() {
        let kind = if image_pads.contains(&t) {
            MediaKind::Image
        } else if Some(t) == audio_pad {
            MediaKind::Audio
        } else {
            continue;
        };
        match runs.last_mut() {
            Some(r) if r.kind == kind && r.start + r.len == i => r.len += 1,
            _ => runs.push(MediaRun { kind, start: i, len: 1 }),
        }
    }
    runs
}

/// [`media_runs`] of a request with images and clips of these soft tokens, in prompt order;
/// refused unless every one has its own run of that length.
// TODO(rusty-bends-overhaul): run i of a kind has the soft tokens of input i of that kind, and no
// placeholder row or input is left over.
pub fn paired_runs(prompt_ids: &[i32], image_pads: &[i32], audio_pad: Option<i32>, images: &[u64], clips: &[u64]) -> Result<Vec<MediaRun>, String> {
    let runs = media_runs(prompt_ids, image_pads, audio_pad);
    let n_img = runs.iter().filter(|r| r.kind == MediaKind::Image).count();
    let n_aud = runs.len() - n_img;
    if !ikv_rows_match(n_img as u64, images.len() as u64) || !ikv_rows_match(n_aud as u64, clips.len() as u64) {
        return Err(format!(
            "the prompt has {n_img} image and {n_aud} audio placeholder runs for {} images and {} audio clips",
            images.len(),
            clips.len()
        ));
    }
    let (mut images, mut clips) = (images.iter(), clips.iter());
    for (k, r) in runs.iter().enumerate() {
        let input = if r.kind == MediaKind::Image { images.next() } else { clips.next() };
        let tokens = *input.ok_or("a placeholder run without its input")?;
        if !ikv_rows_match(r.len as u64, tokens) {
            return Err(format!("placeholder run {k} ({:?} at row {}): {} rows for {tokens} soft tokens", r.kind, r.start, r.len));
        }
    }
    Ok(runs)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) const E4B_AUDIO: &str = r#"{"model_type":"gemma4","text_config":{"hidden_size":2560},
        "audio_config":{"model_type":"gemma4_audio","hidden_size":1024,"num_attention_heads":8,
        "num_hidden_layers":12,"attention_context_left":13,"attention_context_right":0,
        "attention_logit_cap":50.0,"conv_kernel_size":5,"hidden_act":"silu","output_proj_dims":1536,
        "residual_weight":0.5,"rms_norm_eps":1e-06,"subsampling_conv_channels":[128,32],
        "use_clipped_linears":true}}"#;

    #[test]
    fn the_count_of_layers_is_bounded() {
        crate::model_spec::assert_layers_bounded(E4B_AUDIO, r#""num_hidden_layers":12"#, |t| {
            G4aDims::from_config_json(t, 128).map(|d| d.layers)
        });
    }

    #[test]
    fn the_e4b_encoder_geometry() {
        assert_eq!(audio_kind(E4B_AUDIO), Some(G4aKind::Encoder));
        let d = G4aDims::from_config_json(E4B_AUDIO, 128).unwrap();
        assert_eq!((d.hid, d.nh, d.layers, d.band, d.kw), (1024, 8, 12, 12, 5));
        assert_eq!((d.c0, d.c1, d.f0, d.f1, d.out, d.dec_hid), (128, 32, 64, 32, 1536, 2560));
        // the first linear layer of the checkpoint takes 1024 values
        assert_eq!(d.in_width(), 1024);
        assert!(d.clipped);
    }

    #[test]
    fn configurations_the_kernels_cannot_run_are_refused() {
        for (from, to) in [
            ("\"num_attention_heads\":8", "\"num_attention_heads\":16"),
            ("\"attention_context_left\":13", "\"attention_context_left\":40"),
            ("\"attention_context_right\":0", "\"attention_context_right\":2"),
            ("[128,32]", "[256,32]"),
            ("[128,32]", "[128,31]"),
            ("[128,32]", "[128,32,8]"),
            ("\"silu\"", "\"gelu\""),
        ] {
            let cfg = E4B_AUDIO.replace(from, to);
            assert!(G4aDims::from_config_json(&cfg, 128).is_err(), "{to}");
        }
        assert_ne!(audio_kind(&E4B_AUDIO.replace("gemma4_audio", "gemma4_unified_audio")), Some(G4aKind::Encoder));
    }

    #[test]
    fn two_stages_make_the_processors_token_count() {
        // the encoder's rows of a clip are the prompt's placeholder rows for it
        for f in 0..5000u64 {
            assert_eq!(g4a_half(g4a_half(f)), clip_tokens(f), "{f} frames");
        }
    }

    #[test]
    fn clips_and_requests_past_the_plan_are_refused_with_the_numbers() {
        let b = AudioBudget::new(750, 750).unwrap();
        b.admit(&[88, 188]).unwrap();
        b.admit(&[750]).unwrap();
        let e = b.admit(&[751]).unwrap_err();
        assert!(e.contains("751") && e.contains("750"), "{e}");
        let e = b.admit(&[400, 400]).unwrap_err();
        assert!(e.contains("800") && e.contains("750"), "{e}");
        // a request budget below the processor's cut lowers the clip
        assert_eq!(AudioBudget::new(100, 750).unwrap().clip_tokens, 100);
        assert!(AudioBudget::new(0, 750).is_none());
    }

    #[test]
    fn media_runs_come_in_prompt_order() {
        let (img, aud) = (9, 7);
        let ids = [1, img, img, img, 2, aud, aud, 3, img, img, 4, aud, aud, aud, aud, 5];
        let runs = media_runs(&ids, &[img], Some(aud));
        let got: Vec<_> = runs.iter().map(|r| (r.kind, r.start, r.len)).collect();
        assert_eq!(
            got,
            vec![
                (MediaKind::Image, 1, 3),
                (MediaKind::Audio, 5, 2),
                (MediaKind::Image, 8, 2),
                (MediaKind::Audio, 11, 4),
            ]
        );
        // a text-only prompt has none
        assert!(media_runs(&[1, 2, 3], &[img], Some(aud)).is_empty());
        assert!(media_runs(&ids, &[img], None).iter().all(|r| r.kind == MediaKind::Image));
    }

    const U12_AUDIO: &str = r#"{"model_type":"gemma4_unified","text_config":{"hidden_size":3840},
        "audio_config":{"model_type":"gemma4_unified_audio","audio_embed_dim":640,"audio_samples_per_token":640,
        "hidden_size":640,"output_proj_dims":640,"rms_norm_eps":1e-06}}"#;

    #[test]
    fn the_12b_raw_form() {
        assert_eq!(audio_kind(U12_AUDIO), Some(G4aKind::Raw));
        let proc = r#"{"audio_seq_length":750,"feature_extractor":{"audio_samples_per_token":640,"feature_extractor_type":"Gemma4UnifiedAudioFeatureExtractor","feature_size":640,"padding_value":0.0,"sampling_rate":16000}}"#;
        let d = G4aDims::raw_from_config_json(U12_AUDIO, Some(proc)).unwrap();
        assert_eq!((d.kind, d.spt, d.out, d.dec_hid), (G4aKind::Raw, 640, 640, 3840));
        assert!(G4aDims::raw_from_config_json(&U12_AUDIO.replace("\"output_proj_dims\":640", "\"output_proj_dims\":512"), None).is_err());
        assert!(G4aDims::raw_from_config_json(U12_AUDIO, Some(&proc.replace("16000", "22050"))).is_err());
        // frames of 640 samples, the last zero-padded: 3.5 s is 88 tokens, as the processor counts
        let f = raw_frames(&vec![0.5; 56_000], 640);
        assert_eq!((f.frames, f.tokens, f.mel.len()), (56_000, 88, 88 * 640));
        assert_eq!((f.mel[55_999], f.mel[56_000]), (0.5, 0.0));
        assert_eq!(raw_frames(&vec![0.0; 640 * 3], 640).tokens, 3);
        // the budget: no cut of its own
        let b = AudioBudget::new_raw(750).unwrap();
        assert_eq!((b.clip_tokens, b.request_tokens), (750, 750));
        assert!(AudioBudget::new_raw(0).is_none());
    }

    #[test]
    fn processor_limits_of_the_e_sizes() {
        let p = r#"{"audio_seq_length":750,"feature_extractor":{"feature_size":128,"feature_extractor_type":"Gemma4AudioFeatureExtractor"}}"#;
        assert_eq!(processor_limits(Some(p)).unwrap(), (750, 128));
        assert_eq!(processor_limits(None).unwrap(), (750, 128));
        assert!(processor_limits(Some(&p.replace("128", "80"))).is_err());
    }
}

//! Audio input of the Gemma 4 engine: the geometry of the E sizes' audio encoder on the card, the
//! host inputs of one clip, the recipe size a clip runs in, the request's admission against the
//! plan, and where a clip's soft tokens land in the decoder's feature buffer.
//!
//! The encoder (`audio_config.model_type: gemma4_audio`, the E2B and the E4B) turns a clip's T
//! log-mel frames of `mel` bins into ceil(T / 4) soft tokens:
//!
//! - two subsampling stages, each a 3 x 3 convolution with stride 2 and one position of padding
//!   before each axis (time, mel bin), then a LayerNorm over its channels and a ReLU. Stage 1 has
//!   one input channel, so its nine taps per output position are host data (`im`: rows of nine
//!   values, one per stage-1 position, then one zero row) and the stage is one GEMM. Stage 2
//!   gathers its nine neighbours' rows of stage 1's output through an index table the host makes
//!   (`idx`; a neighbour outside the clip names the zero row) and is one GEMM as well;
//! - a linear layer to the encoder's width, its layers, the output projection and the model's
//!   projection to the decoder's width.
//!
//! Every stage is causal in time but for the convolutions' one frame of look-ahead, which is zero
//! at the end of a clip, so a clip runs alone in recipes of `rows` soft tokens: its own count
//! rounded up to `BUCKET` (fewer recipes to compile), capped by the largest recipe the plan holds.
//! The rows behind the clip's tokens are computed from zeros and land in the feature buffer's
//! padding columns, where the next clip or image overwrites them.
//!
//! Decisions (stage lengths, taps, the gather table, recipe rows, write columns) come from
//! `verified/gemma4_audio.bend`; the feature buffer's columns and the check before every write
//! from `verified/inkling2_vision.bend`.

#[path = "gemma4_audio_graphs.rs"]
pub mod graphs;
#[path = "gemma4_audio_run.rs"]
pub mod run;

use crate::fp8::f32_to_bf16_rne;
use crate::json::{parse_json, JsonValue};
use crate::model_spec::checked_layers;
use crate::vision::media::Refusal;
use crate::verified::{
    af_tokens, af_rate_len, g4_audio_ctx_valid, g4a_clip_cap, g4a_clip_ok, g4a_half, g4a_nb_row, g4a_pad_cols, g4a_prev, g4a_raw_tokens, g4a_recipe_rows, g4a_s1_row, g4a_s2_positions, g4a_tap, g4a_tap_in, g4a_tap_vals,
    g4a_write_col, g4a_zero_row, ikv_rows_match, vis_rows_fit,
};

/// Taps of the subsampling convolutions' kernels along one axis, and of the whole 3 x 3 kernel.
const KERNEL: u64 = 3;
const TAPS: u64 = KERNEL * KERNEL;
/// Clip tokens are rounded up to a whole number of this many rows for their recipes.
pub const BUCKET: u64 = 8;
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

/// Rows of the raw form's one recipe (a clip runs it once per this many soft tokens).
pub const RAW_ROWS: u64 = 256;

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

/// Whether a `config.json` describes the E sizes' audio encoder.
pub fn is_gemma4_audio(config_json: &str) -> bool {
    audio_kind(config_json) == Some(G4aKind::Encoder)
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

    /// Positions of stage 1 in a recipe of `rows` soft tokens; the zero row is this index.
    pub fn stage1_positions(&self, rows: u64) -> u64 {
        g4a_zero_row(rows, self.f0)
    }

    /// Positions of stage 2 in a recipe of `rows` soft tokens (`g4a_s2_positions`).
    pub fn stage2_positions(&self, rows: u64) -> u64 {
        g4a_s2_positions(rows, self.f1)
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
// Host inputs of one clip
// ============================================================================

/// The host inputs of one clip for a recipe of `rows` soft tokens.
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderInputs {
    pub rows: u64,
    /// Stage 1's taps: `stage1_positions(rows) + 1` rows of nine BF16 values (tap `3 a + b` of
    /// time tap `a` and bin tap `b`), the last row zero.
    pub im: Vec<u16>,
    /// Stage 2's neighbours: `stage2_positions(rows)` rows of nine stage-1 row indices.
    pub idx: Vec<i32>,
}

/// The inputs of a clip of `frames` log-mel frames (`mel` row-major, `d.mel` values a frame) for
/// a recipe of `rows` soft tokens: stage 1's taps of the clip's own positions, and the stage-1
/// row of every stage-2 neighbour (`g4a_nb_row`: the zero row outside the clip).
pub fn encoder_inputs(d: &G4aDims, mel: &[f32], frames: usize, rows: u64) -> Result<EncoderInputs, String> {
    let (nmel, f0n) = (d.mel as usize, d.f0);
    if Some(mel.len()) != frames.checked_mul(nmel) {
        return Err(format!(
            "an audio clip of {frames} frames has {} mel values, not {frames} x {nmel}",
            mel.len()
        ));
    }
    let t0v = g4a_half(frames as u64);
    if !g4a_clip_ok(t0v, rows) {
        return Err(format!(
            "an audio clip of {frames} frames ({t0v} stage-1 frames) does not fit a recipe of {rows} soft tokens"
        ));
    }
    let zero = d.stage1_positions(rows);
    // the device table holds 32-bit indices, every one at most the zero row (`g4a_nb_row_within`)
    if i32::try_from(zero).is_err() {
        return Err(format!("an audio clip of {rows} soft tokens has stage-1 rows past 32-bit indices ({zero})"));
    }
    // value `c` of a table row: the row-major `g4a_s1_row` (inside the lengths below:
    // `g4a_tap_vals_cover`, `g4a_s2_positions_cover`); tap (a, b) of a 3 x 3 kernel likewise
    let at = |row: u64, a: u64, b: u64| g4a_s1_row(row, g4a_s1_row(a, b, KERNEL), TAPS) as usize;
    let mut im = vec![0u16; g4a_tap_vals(zero, TAPS) as usize];
    for t0 in 0..t0v {
        for f0 in 0..f0n {
            let row = g4a_s1_row(t0, f0, f0n);
            for a in 0..KERNEL {
                if !g4a_tap_in(t0, a, frames as u64) {
                    continue;
                }
                let t = g4a_prev(g4a_tap(t0, a));
                for b in 0..KERNEL {
                    if g4a_tap_in(f0, b, d.mel) {
                        let f = g4a_prev(g4a_tap(f0, b));
                        im[at(row, a, b)] = f32_to_bf16_rne(mel[g4a_s1_row(t, f, d.mel) as usize]);
                    }
                }
            }
        }
    }
    let mut idx = vec![0i32; g4a_s2_positions(d.stage2_positions(rows), TAPS) as usize];
    for t1 in 0..rows {
        for f1 in 0..d.f1 {
            // the position's row of the table (`g4a_s2_positions_cover`: inside it)
            let p = g4a_s1_row(t1, f1, d.f1);
            for a in 0..KERNEL {
                for b in 0..KERNEL {
                    // the device table holds 32-bit indices
                    let r = g4a_nb_row(t1, f1, a, b, t0v, f0n, zero);
                    idx[at(p, a, b)] = i32::try_from(r).map_err(|_| {
                        format!("an audio clip of {rows} soft tokens has stage-1 rows past 32-bit indices ({r})")
                    })?;
                }
            }
        }
    }
    Ok(EncoderInputs { rows, im, idx })
}

// ============================================================================
// The plan's sizes and a request's admission
// ============================================================================

/// What the plan holds for audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioBudget {
    /// Rows a clip's recipe rows are rounded up to (the encoder's bucket, or the raw recipe's
    /// rows).
    pub bucket: u64,
    /// Soft tokens of the longest clip taken: the processor's cut, lowered to the request budget.
    pub clip_tokens: u64,
    /// Audio soft tokens one request may hold (`--audio-max-tokens`).
    pub request_tokens: u64,
    /// Soft tokens of the largest recipe (the longest clip's recipe rows).
    pub max_rows: u64,
}

impl AudioBudget {
    /// The budget for `request_tokens` audio tokens a request and clips the processor cuts at
    /// `clip_cut` tokens (`None` when it holds no clip, or its recipe size overflows).
    pub fn new(request_tokens: u64, clip_cut: u64) -> Option<Self> {
        let clip_tokens = g4a_clip_cap(request_tokens, clip_cut);
        // the longest clip's recipe, rounded up to the bucket with no cap of its own
        let max_rows = g4a_recipe_rows(clip_tokens, BUCKET, u64::MAX)?;
        if max_rows == 0 {
            return None;
        }
        Some(Self {
            bucket: BUCKET,
            clip_tokens,
            request_tokens,
            max_rows,
        })
    }

    /// The raw form's budget: `request_tokens` a request, and a clip up to all of them (its
    /// processor cuts no clip); the recipe runs `RAW_ROWS` rows at a time.
    pub fn new_raw(request_tokens: u64) -> Option<Self> {
        let max_rows = g4a_recipe_rows(request_tokens, RAW_ROWS, u64::MAX)?;
        if max_rows == 0 {
            return None;
        }
        Some(Self {
            bucket: RAW_ROWS,
            clip_tokens: request_tokens,
            request_tokens,
            max_rows,
        })
    }

    /// Recipe rows of a clip of `tokens` soft tokens (at most `max_rows`; `None` on overflow).
    pub fn rows(&self, tokens: u64) -> Option<u64> {
        g4a_recipe_rows(tokens, self.bucket, self.max_rows)
    }

    /// Feature columns behind a clip's tokens that its recipe may write (less than one bucket).
    pub fn pad_cols(&self) -> u64 {
        g4a_pad_cols(self.bucket)
    }

    /// Checks a request's clips (their soft tokens, in prompt order) against the plan and returns
    /// each clip's recipe rows. Refused with the numbers when a clip or the request is larger than
    /// the plan holds.
    pub fn admit(&self, clips: &[u64]) -> Result<Vec<u64>, String> {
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
        clips
            .iter()
            .map(|&t| self.rows(t).ok_or_else(|| format!("an audio clip of {t} soft tokens overflows its recipe size")))
            .collect()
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
    /// Feature column of its first row (`g4a_write_col`): where its encoder writes, behind the
    /// soft tokens of the earlier runs.
    pub col: u64,
}

/// The runs of image placeholders (`image_pads`: an image's and a video frame's, see
/// [`crate::vision::VisionSpec::pads`]) and audio placeholders (`audio_pad`) of a prompt,
/// in prompt order, with the feature column each starts at. Two runs of one kind that touch are
/// one run (the prompt's text puts markers between media).
pub fn media_runs(prompt_ids: &[i32], image_pads: &[i32], audio_pad: Option<i32>) -> Vec<MediaRun> {
    let mut runs: Vec<MediaRun> = Vec::new();
    let mut before = 0u64;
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
            _ => runs.push(MediaRun {
                kind,
                start: i,
                len: 1,
                col: g4a_write_col(before),
            }),
        }
        before += 1;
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
    use crate::verified::ikv_feat_row;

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
        assert!(is_gemma4_audio(E4B_AUDIO));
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
        assert!(!is_gemma4_audio(&E4B_AUDIO.replace("gemma4_audio", "gemma4_unified_audio")));
    }

    #[test]
    fn two_stages_make_the_processors_token_count() {
        // the encoder's rows of a clip are the prompt's placeholder rows for it
        for f in 0..5000u64 {
            assert_eq!(g4a_half(g4a_half(f)), clip_tokens(f), "{f} frames");
        }
    }

    /// Small integers: exact in BF16 and in every sum below.
    fn small(seed: u64, n: usize, span: i64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((s >> 33) as i64 % (2 * span + 1)) - span) as f32
            })
            .collect()
    }

    /// The two stages straight from the convolution's definition (zero padding, stride 2), over
    /// the clip's positions only.
    fn conv_ref(x: &[f32], t: usize, f: usize, cin: usize, w: &[f32], cout: usize) -> (Vec<f32>, usize, usize) {
        let (to, fo) = (t.div_ceil(2), f.div_ceil(2));
        let mut y = vec![0f32; to * fo * cout];
        for ot in 0..to {
            for of in 0..fo {
                for co in 0..cout {
                    let mut acc = 0f32;
                    for a in 0..3 {
                        for b in 0..3 {
                            let (it, iff) = ((2 * ot + a) as i64 - 1, (2 * of + b) as i64 - 1);
                            if it < 0 || iff < 0 || it as usize >= t || iff as usize >= f {
                                continue;
                            }
                            for ci in 0..cin {
                                acc += x[((it as usize) * f + iff as usize) * cin + ci] * w[((co * cin + ci) * 3 + a) * 3 + b];
                            }
                        }
                    }
                    y[(ot * fo + of) * cout + co] = acc;
                }
            }
        }
        (y, to, fo)
    }

    #[test]
    fn the_tap_rows_and_the_gather_table_make_both_convolutions() {
        let cfg = E4B_AUDIO.replace("[128,32]", "[4,2]");
        for (mel_bins, frames) in [(10u64, 13usize), (128, 37), (9, 1), (7, 4)] {
            let d = G4aDims::from_config_json(&cfg, mel_bins).unwrap();
            let (c0, c1) = (d.c0 as usize, d.c1 as usize);
            let mel = small(frames as u64, frames * mel_bins as usize, 7);
            let w0 = small(11, c0 * 9, 3);
            let w1 = small(13, c1 * c0 * 9, 3);
            let tokens = clip_tokens(frames as u64);
            let rows = AudioBudget::new(750, 750).unwrap().rows(tokens).unwrap();
            let inp = encoder_inputs(&d, &mel, frames, rows).unwrap();
            // stage 1 as the card runs it: one GEMM over the tap rows
            let p0 = d.stage1_positions(rows) as usize;
            let s0: Vec<f32> = (0..=p0)
                .flat_map(|p| {
                    let im = &inp.im;
                    let w0 = &w0;
                    (0..c0).map(move |c| (0..9).map(|k| crate::fp8::bf16_to_f32(im[p * 9 + k]) * w0[c * 9 + k]).sum())
                })
                .collect();
            assert!(s0[p0 * c0..].iter().all(|&v| v == 0.0), "the zero row");
            // stage 2: the gather, then one GEMM over nine neighbours of c0 channels
            let p1 = d.stage2_positions(rows) as usize;
            let mut s1 = vec![0f32; p1 * c1];
            for p in 0..p1 {
                for co in 0..c1 {
                    let mut acc = 0f32;
                    for k in 0..9 {
                        let r = inp.idx[p * 9 + k] as usize;
                        assert!(r <= p0, "index {r} past the zero row {p0}");
                        for ci in 0..c0 {
                            acc += s0[r * c0 + ci] * w1[(co * c0 + ci) * 9 + k];
                        }
                    }
                    s1[p * c1 + co] = acc;
                }
            }
            // the reference over the clip's own positions
            let (r0, t0, f0) = conv_ref(&mel, frames, mel_bins as usize, 1, &w0, c0);
            assert_eq!((t0 as u64, f0 as u64), (g4a_half(frames as u64), d.f0));
            let (r1, t1, f1) = conv_ref(&r0, t0, f0, c0, &w1, c1);
            assert_eq!((t1 as u64, f1 as u64), (tokens, d.f1));
            for (p, want) in r1.chunks(c1).enumerate() {
                assert_eq!(&s1[p * c1..(p + 1) * c1], want, "mel {mel_bins} frames {frames} position {p}");
            }
        }
    }

    #[test]
    fn a_clip_longer_than_its_recipe_is_refused() {
        let d = G4aDims::from_config_json(E4B_AUDIO, 128).unwrap();
        let mel = vec![0f32; 100 * 128];
        // 100 frames: 25 tokens, 50 stage-1 frames; 24 rows hold 48
        assert!(encoder_inputs(&d, &mel, 100, 24).is_err());
        assert!(encoder_inputs(&d, &mel, 100, 25).is_ok());
        assert!(encoder_inputs(&d, &mel, 99, 25).is_err(), "mel values of another frame count");
    }

    #[test]
    fn recipe_rows_and_admission() {
        let b = AudioBudget::new(750, 750).unwrap();
        assert_eq!(b.max_rows, 752);
        assert_eq!((b.rows(88), b.rows(275), b.rows(750), b.rows(1)), (Some(88), Some(280), Some(752), Some(8)));
        assert_eq!(b.pad_cols(), BUCKET - 1);
        assert!(AudioBudget::new(u64::MAX, u64::MAX).is_none(), "a recipe size past 64 bits is refused");
        assert_eq!(b.admit(&[88, 188]).unwrap(), vec![88, 192]);
        let e = b.admit(&[751]).unwrap_err();
        assert!(e.contains("751") && e.contains("750"), "{e}");
        let e = b.admit(&[400, 400]).unwrap_err();
        assert!(e.contains("800") && e.contains("750"), "{e}");
        // a request budget below the processor's cut lowers the clip and the recipes
        let small = AudioBudget::new(100, 750).unwrap();
        assert_eq!((small.clip_tokens, small.max_rows), (100, 104));
        assert!(AudioBudget::new(0, 750).is_none());
        for t in 0..=750 {
            let r = b.rows(t).unwrap();
            assert!(t <= r && r < t + BUCKET && r <= b.max_rows, "{t} -> {r}");
        }
    }

    #[test]
    fn media_runs_take_columns_in_prompt_order() {
        let (img, aud) = (9, 7);
        let ids = [1, img, img, img, 2, aud, aud, 3, img, img, 4, aud, aud, aud, aud, 5];
        let runs = media_runs(&ids, &[img], Some(aud));
        let got: Vec<_> = runs.iter().map(|r| (r.kind, r.start, r.len, r.col)).collect();
        assert_eq!(
            got,
            vec![
                (MediaKind::Image, 1, 3, 1),
                (MediaKind::Audio, 5, 2, 4),
                (MediaKind::Image, 8, 2, 6),
                (MediaKind::Audio, 11, 4, 8),
            ]
        );
        // the decoder reads the r-th placeholder of the prompt at the column its run's encoder
        // wrote
        let spans: Vec<(usize, usize)> = runs.iter().map(|r| (r.start, r.len)).collect();
        let fidx = crate::engine::gemma4::vision::run::feature_rows(ids.len(), &spans);
        for r in &runs {
            for k in 0..r.len {
                assert_eq!(fidx[r.start + k] as u64, r.col + k as u64);
            }
        }
        assert_eq!(fidx[0] as u64, ikv_feat_row(false, 0));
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
        assert!(!is_gemma4_audio(U12_AUDIO));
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
        // the budget: no cut of its own, recipes of whole pieces of RAW_ROWS
        let b = AudioBudget::new_raw(750).unwrap();
        assert_eq!((b.clip_tokens, b.max_rows, b.pad_cols()), (750, 768, RAW_ROWS - 1));
        assert_eq!((b.rows(88), b.rows(257)), (Some(256), Some(512)));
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

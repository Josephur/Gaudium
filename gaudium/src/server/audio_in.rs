//! Audio clips for Gemma 4 E2B, E4B and 12B. The request thread checks
//! the model's budget, prepares log-mel features or raw frames and expands
//! placeholder runs in the prompt.
//!
//! A clip arrives as a WAV file (base64 or a data URL, `chat.rs`); the template writes one
//! `<|audio|>` per clip, which becomes the processor's run (begin marker, one placeholder per
//! soft token, end marker) before the prompt is tokenised.

use std::path::Path;

use crate::audio::{ClipFeatures, AUDIO_TOKEN};
use crate::engine::gemma4::audio::{audio_model, clip_from_wav, AudioBudget, G4aDims};
use crate::core::vision::MediaLimits;
use crate::vision::media::{inline_bytes, MediaRef};

/// What a served model takes of audio.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioServe {
    pub budget: AudioBudget,
    /// The model's audio path (encoder or raw frames).
    pub dims: G4aDims,
}

impl AudioServe {
    /// Seconds of the longest clip (one soft token per 40 ms).
    pub fn max_clip_s(&self) -> f64 {
        self.budget.clip_tokens as f64 * 0.04
    }
}

/// The audio input of the model in `dir` when it is served with `request_tokens` audio soft
/// tokens a request (`--audio-max-tokens`; 0: none) and its image path is loaded (the clips' soft
/// tokens land in its feature buffer). `None`: the model takes no audio.
pub fn audio_serve_of(dir: &Path, request_tokens: u64, image_path: bool) -> Result<Option<AudioServe>, String> {
    if !image_path {
        return Ok(None);
    }
    Ok(audio_model(dir, request_tokens)?.map(|(dims, budget)| AudioServe { budget, dims }))
}

/// The features of a request's clips (in prompt order), checked against what the model takes.
pub fn prepare_clips(refs: &[&MediaRef], serve: &AudioServe, limits: &MediaLimits) -> Result<Vec<ClipFeatures>, String> {
    let mut clips = Vec::with_capacity(refs.len());
    for (k, r) in refs.iter().enumerate() {
        let MediaRef::Audio(url) = r else {
            return Err("an image or a video reached the audio path".into());
        };
        let named = |e: String| format!("audio clip {}: {e}", k + 1);
        let bytes = inline_bytes(url, limits).map_err(named)?;
        clips.push(clip_from_wav(&serve.dims, &serve.budget, &bytes).map_err(named)?);
        // the request's clips so far against the plan: a request over it stops at its first
        // clip past the budget, before the rest are decoded
        let tokens: Vec<u64> = clips.iter().map(|c| c.tokens as u64).collect();
        serve.budget.admit(&tokens)?;
    }
    Ok(clips)
}

/// The rendered prompt with the processor's run for each clip in place of the template's
/// placeholders (one per clip, in order).
pub fn expand_text(text: &str, clips: &[ClipFeatures]) -> Result<String, String> {
    let n = text.matches(AUDIO_TOKEN).count();
    if n != clips.len() {
        return Err(format!(
            "the chat template wrote {n} audio placeholders for {} audio clips",
            clips.len()
        ));
    }
    let tokens: Vec<usize> = clips.iter().map(|c| c.tokens).collect();
    Ok(crate::audio::with_placeholders(text, &tokens))
}

/// Refuses a request without clips whose text holds the placeholder: the tokenizer reads it as the
/// place of a clip, and a model that takes audio cannot run that row without one.
// TODO(rusty-bends-overhaul): a prompt that passes has as many audio placeholder runs as clips.
pub fn no_placeholder(text: &str) -> Result<(), String> {
    if text.contains(AUDIO_TOKEN) {
        return Err(format!("the text of the request holds {AUDIO_TOKEN}, which marks the place of an audio clip, but the request has no clip"));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A 16-bit mono WAV of `n` samples at `rate`.
    pub(crate) fn wav(n: usize, rate: u32) -> Vec<u8> {
        let mut b = Vec::new();
        let data = n * 2;
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&((36 + data) as u32).to_le_bytes());
        b.extend_from_slice(b"WAVEfmt ");
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&rate.to_le_bytes());
        b.extend_from_slice(&(rate * 2).to_le_bytes());
        b.extend_from_slice(&2u16.to_le_bytes());
        b.extend_from_slice(&16u16.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&(data as u32).to_le_bytes());
        for i in 0..n {
            b.extend_from_slice(&(((i * 37) % 2000) as i16 - 1000).to_le_bytes());
        }
        b
    }

    pub(crate) fn b64(bytes: &[u8]) -> String {
        const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut s = String::new();
        for c in bytes.chunks(3) {
            let n = (u32::from(c[0]) << 16) | (u32::from(*c.get(1).unwrap_or(&0)) << 8) | u32::from(*c.get(2).unwrap_or(&0));
            for i in 0..4 {
                if i <= c.len() {
                    s.push(A[((n >> (18 - 6 * i)) & 63) as usize] as char);
                } else {
                    s.push('=');
                }
            }
        }
        s
    }

    pub(crate) fn e4b_dims() -> G4aDims {
        let cfg = r#"{"text_config":{"hidden_size":2560},"audio_config":{"model_type":"gemma4_audio","hidden_size":1024,
            "num_attention_heads":8,"num_hidden_layers":12,"attention_context_left":13,"conv_kernel_size":5,
            "output_proj_dims":1536,"subsampling_conv_channels":[128,32]}}"#;
        G4aDims::from_config_json(cfg, 128).unwrap()
    }

    #[test]
    fn the_raw_form_takes_frames_of_samples_and_refuses_a_clip_past_its_limit() {
        let cfg = r#"{"text_config":{"hidden_size":3840},"audio_config":{"model_type":"gemma4_unified_audio","audio_embed_dim":640,"audio_samples_per_token":640,"hidden_size":640,"output_proj_dims":640}}"#;
        let dims = G4aDims::raw_from_config_json(cfg, None).unwrap();
        let serve = AudioServe {
            budget: AudioBudget::new_raw(100).unwrap(),
            dims,
        };
        let l = MediaLimits::default();
        // 3.5 s: 87.5 frames of 640 samples, the last padded: 88 tokens, as the processor counts
        let a = MediaRef::Audio(format!("data:audio/wav;base64,{}", b64(&wav(56_000, 16_000))));
        let c = &prepare_clips(&[&a], &serve, &l).unwrap()[0];
        assert_eq!((c.frames, c.tokens, c.mel.len()), (56_000, 88, 88 * 640));
        assert!(c.mel[56_000..].iter().all(|&v| v == 0.0));
        // 5 s is 125 tokens: past the 100 this engine takes, refused (the processor cuts nothing)
        let long = MediaRef::Audio(format!("data:audio/wav;base64,{}", b64(&wav(80_000, 16_000))));
        let e = prepare_clips(&[&long], &serve, &l).unwrap_err();
        assert!(e.contains("125") && e.contains("100"), "{e}");
    }

    #[test]
    fn clips_are_decoded_counted_and_admitted() {
        let serve = AudioServe {
            budget: AudioBudget::new(750, 750).unwrap(),
            dims: e4b_dims(),
        };
        let l = MediaLimits::default();
        // 3.5 s at 16 kHz: 88 soft tokens (the processor's count)
        let a = MediaRef::Audio(format!("data:audio/wav;base64,{}", b64(&wav(56_000, 16_000))));
        let clips = prepare_clips(&[&a], &serve, &l).unwrap();
        assert_eq!(clips[0].tokens, 88);
        // a clip at 48 kHz is resampled to the same count
        let b = MediaRef::Audio(format!("data:audio/wav;base64,{}", b64(&wav(168_000, 48_000))));
        assert_eq!(prepare_clips(&[&b], &serve, &l).unwrap()[0].tokens, 88);
        // a request over the budget is refused with the numbers
        let small = AudioServe {
            budget: AudioBudget::new(100, 750).unwrap(),
            dims: e4b_dims(),
        };
        let e = prepare_clips(&[&a, &a], &small, &l).unwrap_err();
        assert!(e.contains("176") && e.contains("100"), "{e}");
        // not a WAV file
        let bad = MediaRef::Audio("data:audio/wav;base64,aGVsbG8=".into());
        assert!(prepare_clips(&[&bad], &serve, &l).unwrap_err().starts_with("audio clip 1"));
        assert!(prepare_clips(&[&MediaRef::Image("data:image/png;base64,AA==".into())], &serve, &l).is_err());
    }

    #[test]
    fn placeholders_must_match_the_clips() {
        let c = ClipFeatures {
            frames: 9,
            tokens: 3,
            mel: Vec::new(),
        };
        assert_eq!(
            expand_text("a<|audio|>b", std::slice::from_ref(&c)).unwrap(),
            "a<|audio><|audio|><|audio|><|audio|><audio|>b"
        );
        assert!(expand_text("no placeholder", std::slice::from_ref(&c)).is_err());
        assert!(expand_text("<|audio|><|audio|>", std::slice::from_ref(&c)).is_err());
    }

    #[test]
    fn only_models_with_the_encoder_and_the_image_path_take_audio() {
        let dir = std::env::temp_dir().join(format!("gaudium-audio-serve-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"audio_config":{"model_type":"gemma4_audio"},"text_config":{"hidden_size":2560}}"#,
        )
        .unwrap();
        std::fs::write(dir.join("processor_config.json"), r#"{"audio_seq_length":750,"feature_extractor":{"feature_size":128}}"#).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"audio_config":{"model_type":"gemma4_audio","hidden_size":1024,"num_attention_heads":8,"num_hidden_layers":12,"attention_context_left":13,"conv_kernel_size":5,"output_proj_dims":1536,"subsampling_conv_channels":[128,32]},"text_config":{"hidden_size":2560}}"#,
        )
        .unwrap();
        let s = audio_serve_of(&dir, 750, true).unwrap().unwrap();
        assert_eq!(s.budget.clip_tokens, 750);
        assert!((s.max_clip_s() - 30.0).abs() < 1e-9);
        assert!(audio_serve_of(&dir, 0, true).unwrap().is_none());
        assert!(audio_serve_of(&dir, 750, false).unwrap().is_none());
        std::fs::write(dir.join("config.json"), r#"{"audio_config":null}"#).unwrap();
        assert!(audio_serve_of(&dir, 750, true).unwrap().is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

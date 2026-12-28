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
use crate::vision::media::{LeftOut, MediaPart, MediaRef, Refusal};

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

/// A request's clips, in prompt order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RequestClips(Vec<Clip>);

#[derive(Debug, Clone, PartialEq)]
enum Clip {
    Heard(ClipFeatures),
    LeftOut(LeftOut),
}

impl RequestClips {
    /// The features of the clips the model hears.
    pub fn heard(&self) -> impl Iterator<Item = &ClipFeatures> + '_ {
        self.0.iter().filter_map(|c| match c {
            Clip::Heard(f) => Some(f),
            Clip::LeftOut(_) => None,
        })
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[cfg(test)]
    pub fn into_heard(self) -> Vec<ClipFeatures> {
        self.0.into_iter().filter_map(|c| if let Clip::Heard(f) = c { Some(f) } else { None }).collect()
    }

    /// What the client is told about the clips that were left out.
    pub fn left_out(&self) -> impl Iterator<Item = &str> + '_ {
        self.0.iter().filter_map(|c| match c {
            Clip::LeftOut(l) => Some(l.reason.as_str()),
            Clip::Heard(_) => None,
        })
    }
}

/// Prepares a request's clips, checked against what the model takes. A clip that is too long or cannot
/// be read is refused or left out by [`MediaPart::unusable`]. Clips of the last user message that do not
/// fit together are refused with the numbers; the others are left out, the oldest first.
// TODO(rusty-bends-overhaul): the clips heard fit the request's budget together, every clip of the last
// user message is one of them, and the earlier ones that fit are the newest.
pub fn prepare_clips(refs: &[&MediaPart], serve: &AudioServe, limits: &MediaLimits) -> Result<RequestClips, String> {
    let budget = &serve.budget;
    let mut clips: Vec<Option<Clip>> = vec![None; refs.len()];
    let mut heard = Vec::new();
    let (new, old): (Vec<usize>, Vec<usize>) = (0..refs.len()).partition(|&k| refs[k].current);
    let mut full: Option<String> = None;
    for k in new.into_iter().chain(old.into_iter().rev()) {
        let part = refs[k];
        let name = part.name(k + 1);
        let older = |reason: &str| Clip::LeftOut(LeftOut::older(&name, part.kind, reason));
        if let Some(reason) = &full {
            clips[k] = Some(older(reason));
            continue;
        }
        let read = || match part.media()? {
            MediaRef::Audio(url) => clip_from_wav(&serve.dims, budget, url.read(limits)?),
            _ => Err(Refusal::Invalid("an image or a video reached the audio path".into())),
        };
        clips[k] = Some(match read() {
            Err(e) => Clip::LeftOut(part.unusable(&name, e)?),
            Ok(f) => {
                // the clips so far against the plan: the rest are not decoded once one is past it
                heard.push(f.tokens as u64);
                match budget.admit(&heard) {
                    Ok(_) => Clip::Heard(f),
                    Err(e) if part.current => return Err(e),
                    Err(e) => {
                        heard.pop();
                        let c = older(&e);
                        full = Some(e);
                        c
                    }
                }
            }
        });
    }
    Ok(RequestClips(clips.into_iter().flatten().collect()))
}

/// The rendered prompt with the processor's run for each clip, or the note about it, in place of the
/// template's placeholders (one per clip, in order).
pub fn expand_text(text: &str, clips: &RequestClips) -> Result<String, String> {
    let n = text.matches(AUDIO_TOKEN).count();
    if n != clips.0.len() {
        return Err(format!(
            "the chat template wrote {n} audio placeholders for {} audio clips",
            clips.0.len()
        ));
    }
    let texts = clips.0.iter().map(|c| match c {
        Clip::Heard(f) => crate::audio::clip_text(f.tokens),
        Clip::LeftOut(l) => l.note.clone(),
    });
    Ok(crate::audio::with_texts(text, texts))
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

    pub(crate) use crate::base64::encode as b64;

    /// A clip of the last user message.
    fn sent(url: String) -> MediaPart {
        MediaRef::Audio(url.into()).into()
    }

    /// A clip the conversation repeats.
    fn repeated(url: String) -> MediaPart {
        MediaPart { current: false, ..sent(url) }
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
        let a = sent(format!("data:audio/wav;base64,{}", b64(&wav(56_000, 16_000))));
        let c = &prepare_clips(&[&a], &serve, &l).unwrap().into_heard()[0];
        assert_eq!((c.frames, c.tokens, c.mel.len()), (56_000, 88, 88 * 640));
        assert!(c.mel[56_000..].iter().all(|&v| v == 0.0));
        // 5 s is 125 tokens: past the 100 this engine takes, refused (the processor cuts nothing)
        let long = sent(format!("data:audio/wav;base64,{}", b64(&wav(80_000, 16_000))));
        let e = prepare_clips(&[&long], &serve, &l).unwrap_err();
        assert!(e.contains("125") && e.contains("100"), "{e}");
    }

    /// Both forms take the longest clip and what rounding adds to it, and refuse a longer one with both
    /// lengths; in an earlier message it is left out instead.
    #[test]
    fn a_clip_past_the_longest_is_refused_or_left_out() {
        let raw = r#"{"text_config":{"hidden_size":3840},"audio_config":{"model_type":"gemma4_unified_audio","audio_embed_dim":640,"audio_samples_per_token":640,"hidden_size":640,"output_proj_dims":640}}"#;
        let l = MediaLimits::default();
        let url = |n: usize, rate: u32| format!("data:audio/wav;base64,{}", b64(&wav(n, rate)));
        for serve in [
            AudioServe { budget: AudioBudget::new(1500, 750).unwrap(), dims: e4b_dims() },
            AudioServe { budget: AudioBudget::new_raw(750).unwrap(), dims: G4aDims::raw_from_config_json(raw, None).unwrap() },
        ] {
            let tokens = |r: &MediaPart| prepare_clips(&[r], &serve, &l).map(|c| c.into_heard().iter().map(|f| f.tokens).collect::<Vec<_>>());
            // 30 s, 30 s and 10 ms, and 30 s and 7 samples of 48 kHz
            for full in [url(480_000, 16_000), url(480_160, 16_000), url(1_440_007, 48_000)] {
                assert_eq!(tokens(&sent(full)).unwrap(), [750]);
            }
            for (long, s) in [(url(480_161, 16_000), "30.01 s (751"), (url(496_000, 16_000), "31.00 s (775")] {
                let e = tokens(&sent(long.clone())).unwrap_err();
                assert!(e.starts_with("audio clip 1: ") && e.contains(s) && e.contains("30.00 s (750 soft tokens)"), "{e}");
                let (old, new) = (repeated(long), sent(url(16_000, 16_000)));
                let c = prepare_clips(&[&old, &new], &serve, &l).unwrap();
                assert_eq!(c.left_out().collect::<Vec<_>>().len(), 1);
                let text = expand_text("a<|audio|>b<|audio|>", &c).unwrap();
                assert!(text.starts_with("a[Audio clip 1 is not heard: it is too long for this server.") && text.contains("]b<|audio><|audio|>"), "{text}");
                assert_eq!(c.into_heard().len(), 1);
            }
        }
    }

    #[test]
    fn the_newest_clips_of_a_conversation_are_kept() {
        let serve = AudioServe { budget: AudioBudget::new(100, 750).unwrap(), dims: e4b_dims() };
        let l = MediaLimits::default();
        // 1 s is 25 soft tokens
        let clip = |s: usize, earlier: bool| MediaPart { current: !earlier, ..sent(format!("data:audio/wav;base64,{}", b64(&wav(s * 16_000, 16_000)))) };
        let heard = |refs: &[MediaPart]| {
            prepare_clips(&refs.iter().collect::<Vec<_>>(), &serve, &l).map(|c| (c.heard().map(|f| f.tokens).collect::<Vec<_>>(), c.left_out().map(String::from).collect::<Vec<_>>()))
        };
        let (kept, left) = heard(&[clip(1, true), clip(2, true), clip(1, true), clip(2, false)]).unwrap();
        // the second does not fit beside the third and the fourth, and the first is older
        assert_eq!(kept, [25, 50]);
        assert!(left.len() == 2 && left[0].starts_with("audio clip 1 (left out: ") && left[1].starts_with("audio clip 2 ") && left[1].contains("100"), "{left:?}");
        assert_eq!(heard(&[clip(1, true), clip(1, true), clip(2, false)]).unwrap(), (vec![25, 25, 50], vec![]));
        // the last message's own clips are never left out
        assert!(heard(&[clip(1, true), clip(3, false), clip(2, false)]).unwrap_err().contains("125"));
    }

    #[test]
    fn clips_are_decoded_counted_and_admitted() {
        let serve = AudioServe {
            budget: AudioBudget::new(750, 750).unwrap(),
            dims: e4b_dims(),
        };
        let l = MediaLimits::default();
        // 3.5 s at 16 kHz: 88 soft tokens (the processor's count)
        let a = sent(format!("data:audio/wav;base64,{}", b64(&wav(56_000, 16_000))));
        let clips = prepare_clips(&[&a], &serve, &l).unwrap();
        assert_eq!(clips.into_heard()[0].tokens, 88);
        // a clip at 48 kHz is resampled to the same count
        let b = sent(format!("data:audio/wav;base64,{}", b64(&wav(168_000, 48_000))));
        assert_eq!(prepare_clips(&[&b], &serve, &l).unwrap().into_heard()[0].tokens, 88);
        // a request over the budget is refused with the numbers
        let small = AudioServe {
            budget: AudioBudget::new(100, 750).unwrap(),
            dims: e4b_dims(),
        };
        let e = prepare_clips(&[&a, &a], &small, &l).unwrap_err();
        assert!(e.contains("176") && e.contains("100"), "{e}");
        // not a WAV file
        let bad = sent("data:audio/wav;base64,aGVsbG8=".into());
        assert!(prepare_clips(&[&bad], &serve, &l).unwrap_err().starts_with("audio clip 1"));
        assert!(prepare_clips(&[&MediaRef::Image("data:image/png;base64,AA==".into()).into()], &serve, &l).is_err());
        // the same file, a remote one, and one whose format was refused, once the conversation repeats them
        let mp3 = MediaPart { source: Err("this server takes WAV files".into()), ..repeated(String::new()) };
        for (old, why) in [(repeated("data:audio/wav;base64,aGVsbG8=".into()), "WAV"), (repeated("https://x/a.wav".into()), "data: URLs"), (mp3, "takes WAV files")] {
            let c = prepare_clips(&[&old, &a], &serve, &l).unwrap();
            let told: Vec<&str> = c.left_out().collect();
            assert!(told.len() == 1 && told[0].starts_with("audio clip 1 (left out: ") && told[0].contains(why), "{told:?}");
            assert_eq!(expand_text("<|audio|>", &RequestClips(c.0[..1].to_vec())).unwrap(), "[Audio clip 1 is not heard: this server could not read it.]");
            assert_eq!(c.into_heard().len(), 1);
        }
    }

    #[test]
    fn placeholders_must_match_the_clips() {
        let c = RequestClips(vec![Clip::Heard(ClipFeatures { frames: 9, tokens: 3, mel: Vec::new() })]);
        assert_eq!(
            expand_text("a<|audio|>b", &c).unwrap(),
            "a<|audio><|audio|><|audio|><|audio|><audio|>b"
        );
        assert!(expand_text("no placeholder", &c).is_err());
        assert!(expand_text("<|audio|><|audio|>", &c).is_err());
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

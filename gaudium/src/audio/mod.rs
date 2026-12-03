//! Audio input of the Gemma 4 E sizes: WAV decoding, resampling to the model's rate, and the
//! frontend's log-mel features and soft-token count (what the model's processor does before its
//! audio encoder). The counts are the verified core's (`verified/audio_frames.bend`).

pub mod features;
pub mod wav;

use crate::verified::{af_frame_real, af_samples, af_tokens};

/// The model's sample rate.
pub const RATE: u32 = 16_000;
/// Samples per feature frame (20 ms) and between frames (10 ms).
pub const WIN: usize = 320;
pub const HOP: usize = 160;
/// Zeros prepended to the clip: half a frame.
pub const HALF: usize = WIN / 2;
/// FFT size and mel filters.
pub const FFT: usize = 512;
pub const MELS: usize = 128;
/// Added before the logarithm.
pub const MEL_FLOOR: f64 = 0.001;
/// Samples of a clip that are read: 30 s (the processor's `max_length`).
pub const MAX_SAMPLES: usize = 480_000;
/// The last sample of a frame's window, past the prepended zeros: the extractor cuts windows of
/// `WIN + 1` samples and keeps a frame when that window's last sample is real.
const W_LAST: u64 = (WIN - HALF) as u64;

/// The frontend's output for one clip.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipFeatures {
    /// Feature frames whose window holds only real samples.
    pub frames: usize,
    /// Soft tokens the prompt reserves for the clip (the encoder's output rows).
    pub tokens: usize,
    /// `frames` rows of `MELS` log-mel values.
    pub mel: Vec<f32>,
}

/// The features of a clip of 16 kHz samples (cut to `MAX_SAMPLES`).
pub fn features(samples: &[f32]) -> ClipFeatures {
    let n = af_samples(samples.len() as u64, MAX_SAMPLES as u64);
    let mut frames = 0u64;
    while af_frame_real(frames, n, W_LAST, HOP as u64) {
        frames += 1;
    }
    let tokens = af_tokens(frames) as usize;
    let frames = frames as usize;
    ClipFeatures {
        frames,
        tokens,
        mel: features::log_mel(&samples[..n as usize], frames),
    }
}

/// The chat template's placeholder of one clip, and the markers the processor puts around the
/// clip's soft tokens.
pub const AUDIO_TOKEN: &str = "<|audio|>";
pub const BOA_TOKEN: &str = "<|audio>";
pub const EOA_TOKEN: &str = "<audio|>";

/// The processor's text of a clip of `tokens` soft tokens: the begin marker, one placeholder per
/// soft token, the end marker.
pub fn clip_text(tokens: usize) -> String {
    let mut s = String::with_capacity(BOA_TOKEN.len() + EOA_TOKEN.len() + tokens * AUDIO_TOKEN.len());
    s.push_str(BOA_TOKEN);
    for _ in 0..tokens {
        s.push_str(AUDIO_TOKEN);
    }
    s.push_str(EOA_TOKEN);
    s
}

/// A text with the processor's run for each clip (`tokens` per clip, in order): every placeholder
/// the text writes becomes the next clip's run (a placeholder past the last clip stays, and the
/// engine refuses the mismatch); a text without one gets every clip's run in front, as the
/// template places a message's clips before its text.
pub fn with_placeholders(text: &str, tokens: &[usize]) -> String {
    if !text.contains(AUDIO_TOKEN) {
        let mut s: String = tokens.iter().map(|&t| clip_text(t)).collect();
        s.push_str(text);
        return s;
    }
    let mut out = String::new();
    let mut clips = tokens.iter();
    let mut parts = text.split(AUDIO_TOKEN).peekable();
    while let Some(part) = parts.next() {
        out.push_str(part);
        if parts.peek().is_some() {
            match clips.next() {
                Some(&t) => out.push_str(&clip_text(t)),
                None => out.push_str(AUDIO_TOKEN),
            }
        }
    }
    out
}

/// The features of a WAV file: decoded, its channels averaged, resampled to `RATE` when it is
/// at another rate.
pub fn from_wav(bytes: &[u8]) -> Result<ClipFeatures, String> {
    let w = wav::decode(bytes)?;
    // only the samples the frontend reads are made
    let samples = wav::resample(&w.samples, w.rate, RATE, MAX_SAMPLES);
    Ok(features(&samples))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::{parse_json, JsonValue};

    /// The clips of `tests/data/audio/make_audio_refs.py`: integer PCM values from a fixed
    /// generator (exact in both languages), scaled as a 16-bit file is.
    fn clip(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|n| {
                s = (s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407)) & ((1 << 63) - 1);
                let noise = ((s >> 33) % 2001) as i64 - 1000;
                let n = n as i64;
                let chirp = ((n * n / 97 + n * 7) % 4001) - 2000;
                let v = (chirp * 6 + noise * 3).clamp(-32768, 32767);
                v as f32 / 32768.0
            })
            .collect()
    }

    #[test]
    fn features_match_the_reference_extractor() {
        let refs = parse_json(include_str!("../../tests/data/audio/audio_refs.json")).unwrap();
        let mut worst = 0f64;
        let mut values = 0usize;
        for c in refs.get("clips").unwrap().as_array().unwrap() {
            let len = c.get("len").unwrap().as_u64().unwrap() as usize;
            let seed = c.get("seed").unwrap().as_u64().unwrap();
            let f = features(&clip(len, seed));
            assert_eq!(f.frames as u64, c.get("frames").unwrap().as_u64().unwrap(), "frames of {len}");
            assert_eq!(f.tokens as u64, c.get("tokens").unwrap().as_u64().unwrap(), "tokens of {len}");
            let mel: Vec<f64> = c.get("mel").unwrap().as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
            assert_eq!(f.mel.len(), mel.len(), "values of {len}");
            for (a, b) in f.mel.iter().zip(&mel) {
                worst = worst.max((f64::from(*a) - b).abs());
            }
            values += mel.len();
        }
        assert!(values > 5000, "{values} values");
        eprintln!("largest difference from the reference: {worst:e} over {values} values");
        // the FFT runs in double here: last-bit differences only
        assert!(worst < 1e-6, "largest difference {worst}");
    }

    #[test]
    fn token_counts_match_the_reference_processor() {
        let refs = parse_json(include_str!("../../tests/data/audio/audio_refs.json")).unwrap();
        let counts = refs.get("counts").unwrap().as_array().unwrap();
        assert!(counts.len() > 100);
        for e in counts {
            let p = e.as_array().unwrap();
            let (len, tokens) = (p[0].as_u64().unwrap() as usize, p[1].as_u64().unwrap() as usize);
            assert_eq!(features(&vec![0.0; len]).tokens, tokens, "{len} samples");
        }
        let _ = JsonValue::Null;
    }

    #[test]
    fn placeholders_become_the_processors_runs() {
        assert_eq!(clip_text(2), "<|audio><|audio|><|audio|><audio|>");
        assert_eq!(with_placeholders("Hi", &[1]), "<|audio><|audio|><audio|>Hi");
        assert_eq!(
            with_placeholders("a <|audio|> b <|audio|>", &[1, 2]),
            "a <|audio><|audio|><audio|> b <|audio><|audio|><|audio|><audio|>"
        );
        assert_eq!(with_placeholders("<|audio|><|audio|>", &[1]), "<|audio><|audio|><audio|><|audio|>");
    }

    #[test]
    fn a_long_clip_is_cut_to_thirty_seconds() {
        let f = features(&vec![0.0; MAX_SAMPLES + 16_000]);
        assert_eq!(f.tokens, 750);
        assert_eq!(f.frames, 2999);
    }
}

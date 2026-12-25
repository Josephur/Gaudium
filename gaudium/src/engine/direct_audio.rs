//! Audio clips of a Direct request, for every family: what a load admits, the frame that carries
//! them to the worker that owns the card, and how the table of kept prompts compares them.
//!
//! A clip crosses as its input rows in BF16, one row a soft token: the model reads no more of it. A row
//! is the token's raw samples, or its log-mel frames in front of an audio encoder.
use super::direct_wire::{bad, Link};
use super::gemma4::audio::{audio_model, AudioBudget, G4aDims};
use super::qwen3::prefix_cache::{pixel_digest, ImageId};
use super::EngineConfig;
use crate::audio::ClipFeatures;
use crate::fp8::f32_to_bf16_rne;
use std::{borrow::Borrow, io::{self, Write}};

/// One clip: `tokens` rows of input values.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Clip {
    pub(crate) tokens: usize,
    pub(crate) values: Vec<u16>,
}

/// The audio input of a load: the clips it admits and the token that stands for their rows.
#[derive(Clone, Copy, Debug)]
pub(crate) struct AudioInput {
    pub(crate) dims: G4aDims,
    pub(crate) budget: AudioBudget,
    pub(super) pad: i32,
    /// Soft tokens of a request that fit the context too.
    tokens: u64,
}

impl AudioInput {
    /// The audio input `cfg` asks for (`--audio-max-tokens`), on a checkpoint whose clips' rows
    /// have the token `pad`. `None`: it asks for none.
    pub(super) fn of(cfg: &EngineConfig, pad: i32) -> Result<Option<Self>, String> {
        if cfg.audio_max_tokens == 0 {
            return Ok(None);
        }
        let (dims, budget) = audio_model(&cfg.model_dir, cfg.audio_max_tokens)?.ok_or("--audio-max-tokens: this model has no audio input")?;
        if pad < 0 {
            return Err("the checkpoint names no audio placeholder token".into());
        }
        Ok(Some(Self { dims, budget, pad, tokens: budget.request_tokens.min(cfg.max_ctx) }))
    }

    /// The input rows of a clip. Its last row is zero behind its last frame, as the encoder reads the
    /// frames behind a clip.
    // TODO(rusty-bends-overhaul): a clip is `tokens` whole rows, and its frames end in the last one.
    pub(super) fn clip(&self, c: ClipFeatures) -> Result<Clip, String> {
        let row = self.dims.row_values() as usize;
        let whole = c.tokens.checked_mul(row).ok_or("an audio clip past the address space")?;
        if c.mel.len().div_ceil(row) != c.tokens {
            return Err(format!("an audio clip of {} soft tokens with {} values", c.tokens, c.mel.len()));
        }
        let mut values: Vec<u16> = c.mel.into_iter().map(f32_to_bf16_rne).collect();
        values.resize(whole, 0);
        Ok(Clip { tokens: c.tokens, values })
    }

    /// Host memory for the clips of a load whose decoder reads rows of `width` values.
    pub(super) fn room(&self, width: u64) -> super::lane_media::Room {
        super::lane_media::Room::of(self.tokens, self.dims.row_values(), width)
    }

    /// The values of a clip of `tokens` rows, which come off `left`.
    // TODO(rusty-bends-overhaul): a clip's rows and the sum over a request are inside the plan and
    // the context before their values are read.
    fn size(&self, tokens: u64, left: &mut u64) -> Result<usize, String> {
        if tokens == 0 || tokens > self.budget.clip_tokens || tokens > *left {
            return Err(format!("an audio clip of {tokens} soft tokens where {left} are left of the {} a request may hold (--audio-max-tokens, the context)", self.tokens));
        }
        *left -= tokens;
        usize::try_from(tokens * self.dims.row_values()).map_err(|_| "an audio clip past the address space".into())
    }

    /// Refuses a request's clips when one is incomplete, too long, or their sum is.
    pub(super) fn validate(&self, clips: &[Clip]) -> Result<(), String> {
        self.budget.admit(&clips.iter().map(|c| c.tokens as u64).collect::<Vec<_>>())?;
        let mut left = self.tokens;
        for c in clips {
            if self.size(c.tokens as u64, &mut left)? != c.values.len() {
                return Err(format!("an audio clip of {} soft tokens with {} values", c.tokens, c.values.len()));
            }
        }
        Ok(())
    }
}

impl Link {
    /// The audio clips of the request that follows, in prompt order.
    pub(super) fn send_clips(&mut self, clips: &[Clip]) -> io::Result<()> {
        self.send_u64(clips.len() as u64)?;
        for c in clips {
            self.send_u64(c.tokens as u64)?;
            self.send_bf16(&c.values)?;
        }
        Ok(())
    }

    /// [`Link::send_clips`] on the worker's side, each checked against `input` before its values
    /// are read.
    pub(super) fn recv_clips(&mut self, input: Option<&AudioInput>) -> io::Result<Vec<Clip>> {
        let count = self.recv_u64()?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let input = input.ok_or_else(|| bad("a load without audio received clips"))?;
        let mut left = input.tokens;
        if count > left {
            return Err(bad("worker clip count too large"));
        }
        (0..count)
            .map(|_| {
                let tokens = self.recv_u64()?;
                let values = input.size(tokens, &mut left).map_err(bad)?;
                Ok(Clip { tokens: tokens as usize, values: self.recv_bf16(values)? })
            })
            .collect()
    }

    pub(super) fn send_bf16(&mut self, values: &[u16]) -> io::Result<()> {
        self.write.write_all(crate::logit_row::as_bytes(values))
    }

    /// `n` BF16 values; the caller has checked `n`.
    pub(super) fn recv_bf16(&mut self, n: usize) -> io::Result<Vec<u16>> {
        crate::logit_row::read(&mut self.read, n)
    }
}

/// The clips of a prompt as the table of kept prompts compares them: a clip has no token grid, so
/// none equals an image.
pub(super) fn clip_ids(clips: &[impl Borrow<Clip>], runs: &[(usize, usize)]) -> Vec<ImageId> {
    let id = |(c, &(start, len)): (&Clip, &(usize, usize))| ImageId {
        start: start as u64,
        len: len as u64,
        rows: 0,
        cols: 0,
        pixels: pixel_digest(&c.values, (c.tokens, 0)),
    };
    clips.iter().map(Borrow::borrow).zip(runs).map(id).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::os::unix::net::UnixStream;

    /// The audio input of a load of 4096 positions that takes `tokens` soft tokens a request.
    pub(crate) fn input(tokens: u64) -> AudioInput {
        let cfg = r#"{"text_config":{"hidden_size":3840},"audio_config":{"model_type":"gemma4_unified_audio","audio_embed_dim":640,"audio_samples_per_token":640,"hidden_size":640,"output_proj_dims":640}}"#;
        AudioInput { dims: G4aDims::raw_from_config_json(cfg, None).unwrap(), budget: AudioBudget::new_raw(tokens).unwrap(), pad: 7, tokens: tokens.min(4096) }
    }

    pub(crate) fn clip(tokens: usize, v: f32) -> Clip {
        input(1).clip(ClipFeatures { frames: tokens * 640, tokens, mel: vec![v; tokens * 640] }).unwrap()
    }

    /// The audio input of a load of 4096 positions with the small sizes' encoder.
    pub(crate) fn frames(tokens: u64) -> AudioInput {
        let cfg = crate::engine::gemma4::audio::tests::E4B_AUDIO;
        AudioInput { dims: G4aDims::from_config_json(cfg, 128).unwrap(), budget: AudioBudget::new(tokens, 750).unwrap(), pad: 7, tokens: tokens.min(4096) }
    }

    #[test]
    fn a_clip_of_frames_ends_in_zeros() {
        let of = |frames: usize, tokens| frames_input_clip(frames, tokens);
        // nine frames of 128 bins are three soft tokens of four, the last three of zeros
        let c = of(9, 3).unwrap();
        assert_eq!((c.tokens, c.values.len()), (3, 3 * 512));
        assert!(c.values[..9 * 128].iter().all(|&v| v == 0x3f80) && c.values[9 * 128..].iter().all(|&v| v == 0));
        frames(750).validate(&[of(3000, 750).unwrap()]).unwrap();
        assert!(of(8, 3).unwrap_err().contains("3 soft tokens with 1024 values") && of(13, 3).is_err() && of(0, 0).is_ok());
        // a request holds as many as the plan, and one clip as much as the processor leaves of it
        let e = frames(750).validate(&[of(3000, 750).unwrap(), of(1, 1).unwrap()]).unwrap_err();
        assert!(e.contains("751") || e.contains("750"), "{e}");
        assert!(frames(1500).validate(&[of(3004, 751).unwrap()]).unwrap_err().contains("751"));
    }

    fn frames_input_clip(frames_of: usize, tokens: usize) -> Result<Clip, String> {
        frames(750).clip(ClipFeatures { frames: frames_of, tokens, mel: vec![1.0; frames_of * 128] })
    }

    #[test]
    fn clips_cross_the_link_and_longer_ones_than_the_plan_do_not() {
        let sent = vec![clip(3, 0.5), clip(5, -0.25)];
        assert_eq!((sent[0].values[0], sent[1].values.len()), (0x3f00, 3200));
        input(8).validate(&sent).unwrap();
        let (a, b) = UnixStream::pair().unwrap();
        let (mut a, mut b) = (Link::new(a).unwrap(), Link::new(b).unwrap());
        let sender = {
            let sent = sent.clone();
            std::thread::spawn(move || {
                for clips in [&sent[..], &[], &sent, &sent[..1]] {
                    a.send_clips(clips).unwrap();
                }
                let _ = a.flush();
                a
            })
        };
        assert_eq!(b.recv_clips(Some(&input(8))).unwrap(), sent);
        assert!(b.recv_clips(None).unwrap().is_empty());
        // the second clip is one row over: refused before its values are read
        assert!(b.recv_clips(Some(&input(7))).unwrap_err().to_string().contains("5 soft tokens"));
        drop(b);
        let _ = sender.join();
    }

    #[test]
    fn a_request_past_the_plan_or_with_missing_samples_is_refused_with_its_numbers() {
        let long = input(4).validate(&[clip(5, 0.0)]).unwrap_err();
        assert!(long.contains('5') && long.contains('4') && long.contains("--audio-max-tokens"), "{long}");
        assert!(input(8).validate(&[clip(5, 0.0), clip(4, 0.0)]).is_err(), "9 of 8");
        let mut short = clip(2, 0.0);
        short.values.pop();
        assert!(input(8).validate(&[short]).unwrap_err().contains("1279 values"));
        assert!(input(8).validate(&[clip(0, 0.0)]).is_err());
    }

    #[test]
    fn clips_of_one_length_are_told_apart_and_none_is_an_image() {
        let ids = clip_ids(&[clip(3, 0.5), clip(3, 0.25), clip(3, 0.5)], &[(1, 3), (6, 3), (11, 3)]);
        assert_eq!((ids[1].start, ids[1].len, ids[1].rows), (6, 3, 0));
        assert!(ids[0].pixels != ids[1].pixels && ids[0].pixels == ids[2].pixels);
    }
}

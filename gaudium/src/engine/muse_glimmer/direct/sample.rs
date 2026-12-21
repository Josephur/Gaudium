//! Stateless target draws shared by plain decode and the block verifier.
use super::{Result, VOCAB};
use crate::{
    engine::GenParams,
    sampler::{sample_row, DevSampleParams, SampleParams},
};

#[derive(Clone, Copy)]
pub(super) struct Choice(Option<DevSampleParams>);

impl Choice {
    pub(super) fn new(p: &GenParams) -> std::result::Result<Self, String> {
        if !p.temperature.is_finite()
            || p.temperature < 0.
            || (p.temperature > 0. && !p.temperature.recip().is_finite())
            || !(0.0..=1.0).contains(&p.top_p)
            || !(0.0..=1.0).contains(&p.min_p)
            || p.host_picked()
            // a greedy teacher-forced run is scored by the engine itself (`serve_k0`)
            || (p.logprobs.is_some() && (p.force_tokens.is_none() || p.temperature > 0.))
            || p.sample_check
        {
            return Err("Direct Muse Glimmer needs valid sampling settings without grammar, penalties or logprob diagnostics".into());
        }
        Ok(Self((p.temperature > 0.).then(|| {
            SampleParams {
                temperature: p.temperature,
                top_k: p.top_k,
                top_p: p.top_p,
                min_p: p.min_p,
                seed: p.seed,
                coupled: p.coupled,
                draft_trunc: p.draft_trunc,
            }
            .to_dev(VOCAB as u64)
        })))
    }

    pub(super) fn sampled(self) -> bool {
        self.0.is_some()
    }

    // TODO(rusty-bends-overhaul): draw only from unpadded vocabulary
    // rows, at the actual input position irrespective of block boundaries.
    pub(super) fn draw(self, raw: &[u8], pos: u32) -> Result<u32> {
        let params = self.0.ok_or("unexpected Muse Glimmer sample")?;
        if raw.len() != 2 * VOCAB {
            return Err("invalid Muse Glimmer logit row length".into());
        }
        let logits = raw
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect::<Vec<_>>();
        if logits.iter().any(|x| x & 0x7f80 == 0x7f80) {
            return Err("non-finite Muse Glimmer target logits".into());
        }
        Ok(sample_row(&logits, &params, 0, pos, true).token as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checked_target_draws_are_position_keyed_and_require_an_exact_row() {
        let mut p = GenParams {
            temperature: 0.8,
            seed: 437,
            ..Default::default()
        };
        let sampler = Choice::new(&p).unwrap();
        let mut row = vec![0; VOCAB * 2];
        let t = sampler.draw(&row, 11).unwrap();
        assert!(t < VOCAB as u32);
        assert_eq!(sampler.draw(&row, 11).unwrap(), t);
        assert!(sampler.draw(&row[..row.len() - 2], 11).is_err());
        row[0..2].copy_from_slice(&0x7fc0u16.to_le_bytes());
        assert!(sampler.draw(&row, 11).is_err());
        p.temperature = 0.;
        assert!(!Choice::new(&p).unwrap().sampled());
        p.min_p = f32::NAN;
        assert!(Choice::new(&p).is_err());
    }
}

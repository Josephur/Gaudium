//! Target draws shared by plain decode and the block verifier.
//!
//! A plain request is stateless: greedy rows stay on the card (its argmax), sampled rows are drawn
//! here by position. A request with penalties, `logit_bias`, a grammar or log probabilities has
//! state (its token counts, its grammar, its log-probability sink) that lives with the request,
//! not with the owner: each of its rows is handed, in order, to the request's own picker
//! ([`RowPick`]), which is the shared `engine::host_pick::Picker` in this process or the parent's
//! across a worker link.
use super::{Result, VOCAB};
use crate::{
    engine::GenParams,
    sampler::{sample_row, DevSampleParams, SampleParams},
};
use std::sync::Arc;

/// The request's picker: the token after the full logits row of input position `pos`, with the
/// request's penalties, bias, grammar and log probabilities. Called once per emitted token, in
/// order, and never for a row past the first draft the pick rejects.
pub(super) type RowPick = Arc<dyn Fn(Vec<u16>, u32) -> std::result::Result<i32, String> + Send + Sync>;

#[derive(Clone)]
pub(super) struct Choice {
    device: Option<DevSampleParams>,
    host: Option<RowPick>,
}

/// Whether a request's rows go to its picker: penalties, bias, a grammar or log probabilities,
/// unless teacher forcing scores the request itself.
// TODO(rusty-bends-overhaul): a request reads rows on the host exactly when it is host-picked
// or asks for log probabilities, and is not teacher-forced.
pub(super) fn reads_rows(p: &GenParams) -> bool {
    (p.host_picked() || p.logprobs.is_some()) && p.force_tokens.is_none()
}

impl Choice {
    /// The request's draws, with `host` its picker, which [`reads_rows`] requires.
    pub(super) fn new(p: &GenParams, host: Option<RowPick>) -> std::result::Result<Self, String> {
        check(p)?;
        // A worker child's picker answers for fields its parent kept.
        if reads_rows(p) && host.is_none() {
            return Err("internal: a Muse Glimmer request's row picker does not match its fields".into());
        }
        Ok(Self {
            device: (p.temperature > 0.).then(|| {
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
            }),
            host,
        })
    }

    pub(super) fn sampled(&self) -> bool {
        self.device.is_some()
    }

    /// Every row is read to the host (sampled, or picked by the request's picker); otherwise
    /// the card's argmax is the pick.
    pub(super) fn reads_rows(&self) -> bool {
        self.device.is_some() || self.host.is_some()
    }

    // TODO(rusty-bends-overhaul): draw only from unpadded vocabulary
    // rows, at the actual input position irrespective of block boundaries.
    pub(super) fn draw(&self, raw: &[u8], pos: u32) -> Result<u32> {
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
        if let Some(host) = &self.host {
            let id = host(logits, pos)?;
            return u32::try_from(id)
                .ok()
                .filter(|&t| (t as usize) < VOCAB)
                .ok_or_else(|| "Muse Glimmer host pick outside the vocabulary".into());
        }
        let params = self.device.ok_or("unexpected Muse Glimmer sample")?;
        Ok(sample_row(&logits, &params, 0, pos, true).token as u32)
    }
}

/// The request fields the Direct paths can not serve, refused before the request reaches the
/// card.
pub(super) fn check(p: &GenParams) -> std::result::Result<(), String> {
    if !p.temperature.is_finite()
        || p.temperature < 0.
        || (p.temperature > 0. && !p.temperature.recip().is_finite())
        || !(0.0..=1.0).contains(&p.top_p)
        || !(0.0..=1.0).contains(&p.min_p)
        // a greedy teacher-forced run is scored by the engine itself (`serve_k0`)
        || (p.force_tokens.is_some() && (p.host_picked() || (p.logprobs.is_some() && p.temperature > 0.)))
        || p.sample_check
    {
        return Err("Direct Muse Glimmer needs valid sampling settings, and teacher forcing without grammar, penalties or sampled log probabilities".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler_penalty::{Bias, Penalties, TokenMask};
    use std::sync::Mutex;

    #[test]
    fn checked_target_draws_are_position_keyed_and_require_an_exact_row() {
        let mut p = GenParams {
            temperature: 0.8,
            seed: 437,
            ..Default::default()
        };
        let sampler = Choice::new(&p, None).unwrap();
        let mut row = vec![0; VOCAB * 2];
        let t = sampler.draw(&row, 11).unwrap();
        assert!(t < VOCAB as u32);
        assert_eq!(sampler.draw(&row, 11).unwrap(), t);
        assert!(sampler.draw(&row[..row.len() - 2], 11).is_err());
        row[0..2].copy_from_slice(&0x7fc0u16.to_le_bytes());
        assert!(sampler.draw(&row, 11).is_err());
        p.temperature = 0.;
        assert!(!Choice::new(&p, None).unwrap().reads_rows());
        p.min_p = f32::NAN;
        assert!(Choice::new(&p, None).is_err());
    }

    /// A penalised request hands every row to its picker, in order, and takes its answer; a
    /// plain one never does; the picker must match the request's fields.
    #[test]
    fn a_penalised_request_picks_each_row_with_its_own_picker() {
        let mut p = GenParams {
            penalties: Penalties {
                presence: 1.0,
                bias: TokenMask::new(vec![(3, Bias::Ban)]),
                ..Penalties::for_vocab(VOCAB as u64)
            },
            ..Default::default()
        };
        assert!(reads_rows(&p));
        assert!(Choice::new(&p, None).is_err());
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = Arc::clone(&seen);
        let pick: RowPick = Arc::new(move |row: Vec<u16>, pos| {
            log.lock().unwrap().push((row.len(), pos));
            Ok(7)
        });
        let c = Choice::new(&p, Some(Arc::clone(&pick))).unwrap();
        assert!(c.reads_rows() && !c.sampled());
        let row = vec![0u8; VOCAB * 2];
        assert_eq!(c.draw(&row, 40).unwrap(), 7);
        assert_eq!(c.draw(&row, 41).unwrap(), 7);
        assert_eq!(*seen.lock().unwrap(), vec![(VOCAB, 40), (VOCAB, 41)]);
        // an answer outside the vocabulary is refused
        let bad: RowPick = Arc::new(|_, _| Ok(VOCAB as i32));
        assert!(Choice::new(&p, Some(bad)).unwrap().draw(&row, 1).is_err());
        // teacher forcing scores the request itself: no picker, and penalties are refused
        p.force_tokens = Some(vec![1]);
        assert!(!reads_rows(&p));
        assert!(Choice::new(&p, None).is_err());
        // log probabilities alone read rows too
        let q = GenParams {
            logprobs: Some(crate::logprobs::LogprobTap::new(2)),
            ..Default::default()
        };
        assert!(reads_rows(&q) && Choice::new(&q, Some(pick)).is_ok());
        assert!(!reads_rows(&GenParams::default()));
    }
}

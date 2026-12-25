//! Target draws shared by plain decode and the block verifier.
//!
//! A plain request is stateless: its tokens, the largest or those drawn by position, come from the
//! list the card makes of each row's best scores ([`direct_row_list`]), or from the row itself where
//! the list does not decide. A request with penalties, `logit_bias`, a grammar or log probabilities has
//! state (its token counts, its grammar, its log-probability sink) that lives with the request,
//! not with the owner: each of its rows is handed, in order, to the request's own picker
//! ([`RowPick`]), which is the shared `engine::host_pick::Picker` in this process or the parent's
//! across a worker link.
use super::{Result, VOCAB};
use crate::{
    engine::{direct_batch_pick::NOT_FINITE, direct_row_list, GenParams},
    sampler::{sample_row, DevSampleParams, SampleParams},
};
use std::{cell::Cell, sync::Arc};

/// What a request's picker gets of a logits row.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Scores {
    /// The card's list of its best scores ([`direct_row_list`]).
    List(Vec<u8>),
    Row(Vec<u16>),
}

/// The request's picker: the token after the logits row of input position `pos`, with the
/// request's penalties, bias, grammar and log probabilities, or None where the row's list does not
/// decide it. Gives one token per emitted token, in order, and is never called for a row past the
/// first draft the pick rejects.
pub(super) type RowPick = Arc<dyn Fn(Scores, u32) -> std::result::Result<Option<i32>, String> + Send + Sync>;

/// A request's picker, and whether it takes lists.
#[derive(Clone)]
pub(super) struct Picker {
    pub pick: RowPick,
    pub lists: bool,
}

#[derive(Clone)]
pub(super) struct Choice {
    device: Option<DevSampleParams>,
    host: Option<Picker>,
    /// Whether a row of the request had scores that are not finite, or one beside the chain gave no guess.
    unreadable: Cell<bool>,
}

/// Whether a request's rows go to its picker: penalties, bias, a grammar or log probabilities. The picker
/// answers with the tokens the request forces too, and scores them as it scores its own.
// TODO(rusty-bends-overhaul): a request reads rows on the host exactly when it is host-picked
// or asks for log probabilities.
pub(super) fn reads_rows(p: &GenParams) -> bool {
    p.host_picked() || p.logprobs.is_some()
}

/// The sampler of a request that draws.
pub(super) fn device(p: &GenParams) -> Option<DevSampleParams> {
    (p.temperature > 0.).then(|| {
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
    })
}

/// Whether the drafter guesses with the draws of this sampler.
pub(super) fn guesses(p: &DevSampleParams) -> bool {
    p.i[3] & crate::sampler::F_COUPLED != 0
}

impl Choice {
    /// The request's draws, with `host` its picker, which [`reads_rows`] requires.
    pub(super) fn new(p: &GenParams, host: Option<Picker>) -> std::result::Result<Self, String> {
        check(p)?;
        // A worker child's picker answers for fields its parent kept.
        if reads_rows(p) && host.is_none() {
            return Err("internal: a Muse Glimmer request's row picker does not match its fields".into());
        }
        Ok(Self {
            device: device(p),
            host,
            unreadable: Cell::new(false),
        })
    }

    pub(super) fn sampled(&self) -> bool {
        self.device.is_some()
    }

    /// No picker of the request keeps state, so a row may be read that its reply does not go through.
    pub(super) fn stateless(&self) -> bool {
        self.host.is_none()
    }

    /// Whether rows beside a chain of drafts can tell this request what may come next.
    pub(super) fn hints(&self) -> bool {
        self.stateless() || self.lists() && direct_row_list::serves(self.device.as_ref())
    }

    /// A guess at the token after a row beside the chain, for a request whose picker keeps state: the one a
    /// request without that state takes from the row's list. A row whose list does not decide it is passed over
    /// ([`Self::passed_over`]).
    // TODO(rusty-bends-overhaul): the picker never hears of such a row, and the guess is only ever a draft.
    pub(super) fn hint(&self, list: &[u8], pos: u32) -> Result<u32> {
        let token = direct_row_list::pick(list, VOCAB, self.device.as_ref(), pos)?;
        self.unreadable.set(token.is_none());
        token.ok_or_else(|| "a list without a guess".into())
    }

    /// How the drafter guesses for this request: with the draws of its sampler, or None for the
    /// likeliest tokens.
    pub(super) fn guesses(&self) -> Option<&DevSampleParams> {
        self.device.as_ref().filter(|p| guesses(p))
    }

    /// The tokens of this request can come from the lists of their rows' best scores.
    pub(super) fn lists(&self) -> bool {
        self.host.as_ref().map_or_else(|| direct_row_list::serves(self.device.as_ref()), |h| h.lists)
    }

    /// The token after the row at input position `pos` from the list of the row's best scores: what
    /// [`Self::draw`] gives for the row, or None where the list does not decide it.
    // TODO(rusty-bends-overhaul): a request whose picker keeps state takes a token from a list only through that picker.
    pub(super) fn listed(&self, list: &[u8], pos: u32) -> Result<Option<u32>> {
        if !self.lists() {
            return Ok(None);
        }
        if let Some(host) = &self.host {
            return (host.pick)(Scores::List(list.to_vec()), pos)?.map(known).transpose();
        }
        Ok(direct_row_list::pick(list, VOCAB, self.device.as_ref(), pos)?)
    }

    /// Whether the error of the request's serving is that a finished row had scores that are not finite:
    /// the card is well, and only the request ends.
    // TODO(rusty-bends-overhaul): nothing runs for the request behind such a row.
    pub(super) fn unreadable(&self) -> bool {
        self.unreadable.get()
    }

    /// Whether the last pick failed for scores that are not finite, of a row the reply does not need: it goes on.
    pub(super) fn passed_over(&self) -> bool {
        self.unreadable.replace(false)
    }

    /// The token `force` puts at output index `step` where the engine itself takes it, and scores it: a
    /// request with a picker gets it from there.
    // TODO(rusty-bends-overhaul): each forced token is scored once, by the request's picker where it has
    // one and else by the engine.
    pub(super) fn forced(&self, force: Option<&[i32]>, step: usize) -> Option<i32> {
        force.filter(|_| self.host.is_none())?.get(step).copied()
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
        if !crate::logit_row::finite(&logits) {
            self.unreadable.set(true);
            return Err(NOT_FINITE.into());
        }
        if let Some(host) = &self.host {
            return known((host.pick)(Scores::Row(logits), pos)?.ok_or("a whole row did not decide its token")?);
        }
        Ok(match &self.device {
            Some(params) => sample_row(&logits, params, 0, pos, true).token as u32,
            None => crate::logit_row::largest(&logits),
        })
    }
}

/// A picker's token as one of the vocabulary.
fn known(id: i32) -> Result<u32> {
    let token = u32::try_from(id).ok().filter(|&t| (t as usize) < VOCAB);
    token.ok_or_else(|| "Muse Glimmer host pick outside the vocabulary".into())
}

/// The request fields the Direct paths can not serve, refused before the request reaches the
/// card.
pub(super) fn check(p: &GenParams) -> std::result::Result<(), String> {
    if !p.temperature.is_finite()
        || p.temperature < 0.
        || (p.temperature > 0. && !p.temperature.recip().is_finite())
        || !(0.0..=1.0).contains(&p.top_p)
        || !(0.0..=1.0).contains(&p.min_p)
        || p.sample_check
    {
        return Err("Direct Muse Glimmer needs valid sampling settings, and has no sample check".into());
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
        assert!(!sampler.unreadable() && !sampler.passed_over() && sampler.draw(&row, 11).is_err() && sampler.unreadable());
        // a row the reply does not need does not end the request
        assert!(sampler.passed_over() && !sampler.unreadable());
        p.temperature = 0.;
        let greedy = Choice::new(&p, None).unwrap();
        assert!(!greedy.sampled() && greedy.lists());
        // the first of the largest scores
        row[0..2].copy_from_slice(&0u16.to_le_bytes());
        for at in [900, 77] {
            row[2 * at..][..2].copy_from_slice(&0x4000u16.to_le_bytes());
            assert_eq!(greedy.draw(&row, 11).unwrap(), at as u32);
        }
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
        let pick: RowPick = Arc::new(move |scores, pos| {
            let (len, token) = match scores {
                Scores::Row(row) => (row.len(), Some(7)),
                // the list decides every other position
                Scores::List(list) => (list.len(), (pos % 2 == 0).then_some(5)),
            };
            log.lock().unwrap().push((len, pos));
            Ok(token)
        });
        let by = |lists| Some(Picker { pick: Arc::clone(&pick), lists });
        let c = Choice::new(&p, by(false)).unwrap();
        assert!(!c.lists() && !c.sampled());
        assert_eq!(c.listed(&[], 40).unwrap(), None);
        let row = vec![0u8; VOCAB * 2];
        assert_eq!(c.draw(&row, 40).unwrap(), 7);
        assert_eq!(c.draw(&row, 41).unwrap(), 7);
        assert_eq!(std::mem::take(&mut *seen.lock().unwrap()), vec![(VOCAB, 40), (VOCAB, 41)]);
        // one whose picker takes lists asks it with the list first
        let c = Choice::new(&p, by(true)).unwrap();
        assert!(c.lists() && !c.stateless());
        assert_eq!([c.listed(&[1; 4], 40).unwrap(), c.listed(&[1; 4], 41).unwrap()], [Some(5), None]);
        assert_eq!(std::mem::take(&mut *seen.lock().unwrap()), vec![(4, 40), (4, 41)]);
        // rows beside a chain are guessed at behind the picker's back, and one without a guess is passed over
        assert!(c.hints() && !Choice::new(&p, by(false)).unwrap().hints());
        let mut scores = vec![0u16; VOCAB.next_multiple_of(128)];
        scores[77] = 0x4000;
        assert_eq!(c.hint(&direct_row_list::list_of(&scores), 40).unwrap(), 77);
        assert!(!c.passed_over() && seen.lock().unwrap().is_empty());
        scores[78] = 0x7fc0;
        assert!(c.hint(&direct_row_list::list_of(&scores), 40).is_err() && c.passed_over() && !c.unreadable());
        // an answer outside the vocabulary is refused
        let bad = Choice::new(&p, Some(Picker { pick: Arc::new(|_, _| Ok(Some(VOCAB as i32))), lists: true })).unwrap();
        assert!(bad.draw(&row, 1).is_err() && bad.listed(&[], 1).is_err());
        // a forced token comes from the picker of a request that has one, and else from the engine
        p.force_tokens = Some(vec![1]);
        let c = Choice::new(&p, by(false)).unwrap();
        assert!(reads_rows(&p) && Choice::new(&p, None).is_err());
        assert_eq!((0..2).map(|i| c.forced(p.force_tokens.as_deref(), i)).collect::<Vec<_>>(), [None, None]);
        let plain = GenParams { force_tokens: Some(vec![1]), ..Default::default() };
        let c = Choice::new(&plain, None).unwrap();
        assert!(!reads_rows(&plain) && c.forced(None, 0).is_none());
        assert_eq!((0..2).map(|i| c.forced(plain.force_tokens.as_deref(), i)).collect::<Vec<_>>(), [Some(1), None]);
        // log probabilities alone read rows too, of forced tokens as of others
        for force_tokens in [None, Some(vec![1])] {
            let q = GenParams { logprobs: Some(crate::logprobs::LogprobTap::new(2)), force_tokens, ..Default::default() };
            assert!(reads_rows(&q) && Choice::new(&q, by(false)).is_ok());
        }
        assert!(!reads_rows(&GenParams::default()));
    }
}

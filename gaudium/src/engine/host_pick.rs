//! A request's host sampler. A lane can change batch slots between launches.
//! Its grammar and generated-token counts move with the request.

use super::{qwen3::samp_rt::dev_params, GenParams};
use crate::grammar::constraint::Constraint;
use crate::sampler_penalty::{pick_masked_at, PenaltyState};

pub(super) struct Picker {
    counts: PenaltyState,
    grammar: Option<Constraint>,
}

impl Picker {
    pub(super) fn begin(params: &GenParams, prompt_len: usize) -> Self {
        Self {
            counts: params.pen_begin(prompt_len),
            grammar: params.grammar.clone().map(Constraint::begin),
        }
    }

    /// Adjust the row in place so the logprob tap sees the same distribution.
    /// Callers check the raw row for non-finite values before masking it.
    pub(super) fn pick(
        &mut self,
        params: &GenParams,
        row: &mut [u16],
        pos: u64,
    ) -> Result<i32, String> {
        let pos = u32::try_from(pos).map_err(|_| "sampler position overflow")?;
        let next = pos.checked_add(1).ok_or("output position overflow")?;
        self.pick_at(params, row, next, pos)
    }

    pub(super) fn pick_at(
        &mut self,
        params: &GenParams,
        row: &mut [u16],
        next: u32,
        pos: u32,
    ) -> Result<i32, String> {
        let settings = dev_params(params, row.len() as u64);
        if !params.host_picked() {
            return Ok(crate::sampler::sample_row(row, &settings, 0, pos, true).token as i32);
        }
        let mask = self.grammar.as_mut().map(Constraint::mask).transpose()?;
        let predicted = pick_masked_at(
            &params.penalties,
            &self.counts,
            row,
            &settings,
            next,
            pos,
            mask.as_deref(),
        )?;
        // TODO(rusty-bends-overhaul): each chosen row advances the ledger and grammar exactly
        // once, with the emitted ID, including the first token and any teacher-forced fork.
        let actual = params
            .force_tokens
            .as_ref()
            .and_then(|ids| ids.get(self.counts.generated() as usize).copied())
            .unwrap_or(predicted);
        self.counts.commit(&params.penalties, actual)?;
        if let Some(g) = &mut self.grammar {
            g.commit(actual)?;
        }
        Ok(predicted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler_penalty::{Bias, Penalties, TokenMask, BF16_NEG_INF};

    fn request() -> GenParams {
        GenParams {
            temperature: 0.0,
            penalties: Penalties {
                presence: 2.,
                bias: TokenMask::new(vec![(0, Bias::Ban)]),
                ..Penalties::for_vocab(3)
            },
            ..GenParams::default()
        }
    }

    #[test]
    fn each_lane_counts_its_own_history_and_masks_the_scored_row() {
        let p = request();
        let row = [0x4040, 0x4000, 0x3f80];
        let mut a = Picker::begin(&p, 8);
        let mut b = Picker::begin(&p, 19);
        let mut logits = row;
        assert_eq!(a.pick(&p, &mut logits, 7).unwrap(), 1);
        assert_eq!(logits[0], BF16_NEG_INF);
        let mut next = row;
        assert_eq!(a.pick(&p, &mut next, 8).unwrap(), 2);
        assert_eq!(b.pick(&p, &mut row.clone(), 18).unwrap(), 1);
        assert_eq!((a.counts.total(), b.counts.total()), (2, 1));
        assert!(a.pick(&p, &mut row.clone(), 8).is_err());
        assert!(a.pick(&p, &mut row.clone(), 1 << 32).is_err());
        assert_eq!(a.counts.total(), 2);
    }

    #[test]
    fn a_neutral_mask_preserves_the_input_rows_seeded_noise() {
        let p = GenParams {
            temperature: 1.0,
            seed: 863,
            ..GenParams::default()
        };
        let mut biased = p.clone();
        biased.penalties = Penalties {
            bias: TokenMask::new(vec![(0, Bias::Add(0.0))]),
            ..Penalties::for_vocab(3)
        };
        assert!(biased.host_picked());
        let mut a = Picker::begin(&p, 11);
        let mut b = Picker::begin(&biased, 11);
        for pos in 10..74 {
            assert_eq!(
                a.pick(&p, &mut [0; 3], pos).unwrap(),
                b.pick(&biased, &mut [0; 3], pos).unwrap()
            );
        }
        assert_eq!(b.counts.total(), 64);
    }

    #[test]
    fn forced_tokens_update_the_ledger_and_cannot_override_a_ban() {
        let p = GenParams {
            force_tokens: Some(vec![2, 0]),
            ..request()
        };
        let mut a = Picker::begin(&p, 1);
        let row = [0x4040, 0x4000, 0x3f80];
        assert_eq!(a.pick(&p, &mut row.clone(), 0).unwrap(), 1);
        assert_eq!((a.counts.count(1), a.counts.count(2)), (0, 1));
        assert!(a.pick(&p, &mut row.clone(), 1).is_err());
        assert_eq!(a.counts.total(), 1);
    }

    /// A reply resumed after a thinking budget's forced close: the picker counts the carried
    /// tokens from the start (token 1 is already penalised), checks positions from the prompt's
    /// end, and forces from the first token this generation picks.
    #[test]
    fn a_resumed_reply_penalises_its_carried_tokens() {
        let row = [0x4040, 0x4000, 0x3f80];
        let carried = GenParams {
            pen_carried: vec![1, 1],
            ..request()
        };
        // prompt of 3 tokens, then the reply's two carried tokens
        let mut a = Picker::begin(&carried, 5);
        assert_eq!(a.counts.count(1), 2);
        // token 1 (2.0 - presence 2.0) now loses to token 2 (1.0)
        assert_eq!(a.pick(&carried, &mut row.clone(), 4).unwrap(), 2);
        let mut plain = Picker::begin(&request(), 5);
        assert_eq!(plain.pick(&request(), &mut row.clone(), 4).unwrap(), 1);
        assert!(Picker::begin(&carried, 5)
            .pick(&carried, &mut row.clone(), 6)
            .is_err());
        let forced = GenParams {
            force_tokens: Some(vec![1]),
            ..carried
        };
        let mut f = Picker::begin(&forced, 5);
        f.pick(&forced, &mut row.clone(), 4).unwrap();
        assert_eq!((f.counts.count(1), f.counts.generated()), (3, 1));
    }
}

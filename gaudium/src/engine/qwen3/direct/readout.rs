//! Read exactly the committed prefix of a target step. Each candidate uses
//! the same sequence index, seed, history and token masks as a T=1 request.
use crate::{
    engine::{
        qwen3::{samp_rt, ForkRecord},
        GenParams, GenReport,
    },
    grammar::constraint::Constraint,
    logprobs::{row_logprobs_u16, TokenLogprob},
    sampler::{sample_row, DevSampleParams},
    sampler_penalty::{pick_masked, PenaltyState},
};

pub(crate) struct Readout<'a> {
    params: &'a GenParams,
    device: DevSampleParams,
    history: PenaltyState,
    grammar: Option<Constraint>,
}
pub(crate) struct Choice {
    pub token: i32,
    pub probabilities: Option<TokenLogprob>,
}

impl<'a> Readout<'a> {
    pub fn new(params: &'a GenParams, prompt_len: usize, vocab: u64) -> Self {
        Self {
            params,
            device: samp_rt::dev_params(params, vocab),
            history: params.pen_begin(prompt_len),
            grammar: params.grammar.clone().map(Constraint::begin),
        }
    }
    /// A reader that takes over a request's penalty ledger and grammar where another path left
    /// them (the Qwen3 engine's prefill picked and committed the first token).
    pub fn resume(
        params: &'a GenParams,
        vocab: u64,
        history: PenaltyState,
        grammar: Option<Constraint>,
    ) -> Self {
        Self {
            params,
            device: samp_rt::dev_params(params, vocab),
            history,
            grammar,
        }
    }
    pub fn needs_logits(&self) -> bool {
        let p = self.params;
        p.temperature > 0.0 || p.host_picked() || p.force_tokens.is_some() || p.logprobs.is_some()
    }
    // TODO(rusty-bends-overhaul): the row at input cursor i predicts
    // position i+1. Never advance penalties or grammar for rejected drafts.
    pub fn pick(
        &mut self,
        report: &mut GenReport,
        index: usize,
        position: u32,
        argmax: u32,
        row: &mut [u16],
    ) -> Result<Choice, String> {
        let p = self.params;
        let predicted = if p.host_picked() {
            let mask = self.grammar.as_mut().map(Constraint::mask).transpose()?;
            pick_masked(
                &p.penalties,
                &self.history,
                row,
                &self.device,
                position,
                mask.as_deref(),
            )?
        } else if p.temperature > 0.0 {
            sample_row(row, &self.device, 0, position, true).token as i32
        } else {
            argmax as i32
        };
        let token = p
            .force_tokens
            .as_ref()
            .and_then(|ids| ids.get(index))
            .copied()
            .unwrap_or(predicted);
        if predicted != token {
            report.forks.push(ForkRecord::of(index, predicted, token, row)?);
        }
        if p.host_picked() {
            self.history.commit(&p.penalties, token)?;
            if let Some(g) = self.grammar.as_mut() {
                g.commit(token)?
            }
        }
        let probabilities = p
            .logprobs
            .as_ref()
            .map(|out| row_logprobs_u16(row, &self.device, token, out.top));
        Ok(Choice {
            token,
            probabilities,
        })
    }
}

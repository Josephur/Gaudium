//! Read exactly the committed prefix of a target step. Each candidate uses
//! the same sequence index, seed, history and token masks as a T=1 request.
use crate::{
    engine::{
        listed_pick::{self, Gate},
        {qwen3::ForkRecord, shared::sampling},
        GenParams, GenReport,
    },
    grammar::constraint::Constraint,
    logprobs::TokenLogprob,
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
            device: sampling::dev_params(params, vocab),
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
            device: sampling::dev_params(params, vocab),
            history,
            grammar,
        }
    }
    pub fn needs_logits(&self) -> bool {
        let p = self.params;
        p.temperature > 0.0 || p.host_picked() || p.force_tokens.is_some() || p.logprobs.is_some()
    }
    /// The token for output `position` from the card's list of the row's best scores, or None: read the row.
    // TODO(rusty-bends-overhaul): the ledger and the grammar advance once a position, by the token given.
    pub fn pick_list(&mut self, position: u32, vocab: usize, list: &[u8]) -> Result<Option<i32>, String> {
        let gate = self.grammar.as_mut().map_or(Gate::Open, Gate::Grammar);
        let token = listed_pick::of_list(self.params, vocab, list, &self.history, gate, position, position)?;
        token.map(|t| self.commit(t).map(|()| t)).transpose()
    }
    fn commit(&mut self, token: i32) -> Result<(), String> {
        self.history.commit(&self.params.penalties, token)?;
        self.grammar.as_mut().map_or(Ok(()), |g| g.commit(token))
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
            self.commit(token)?;
        }
        let probabilities = p
            .logprobs
            .as_ref()
            .map(|out| out.read_row(row, &self.device, token));
        Ok(Choice {
            token,
            probabilities,
        })
    }
}

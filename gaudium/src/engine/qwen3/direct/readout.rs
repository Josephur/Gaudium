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
    pub fn needs_logits(&self) -> bool {
        let p = self.params;
        p.temperature > 0.0 || p.host_picked() || p.force_tokens.is_some() || p.logprobs.is_some()
    }
    /// The token for output `position` from the card's list of the row's best scores, or None: read the row.
    // TODO(proof #1217): the ledger and the grammar advance once a position, by the token given.
    pub fn pick_list(&mut self, position: u32, vocab: usize, list: &[u8]) -> Result<Option<i32>, String> {
        let gate = self.grammar.as_mut().map_or(Gate::Open, Gate::Grammar);
        let token = listed_pick::of_list(self.params, vocab, list, &self.history, gate, position, position)?;
        token.map(|t| self.commit(t).map(|()| t)).transpose()
    }
    fn commit(&mut self, token: i32) -> Result<(), String> {
        self.history.commit(&self.params.penalties, token)?;
        self.grammar.as_mut().map_or(Ok(()), |g| g.commit(token))
    }
    // TODO(proof #1217): the row at input cursor i predicts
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
    use crate::sampler_penalty::{Bias, Penalties, TokenMask};

    /// As many tokens as fill no whole blocks of 128: what the row of a model with rows behind its
    /// vocabulary is cut to before a pick sees it.
    const TOKENS: usize = 1000;
    const PROMPT: usize = 4;

    /// The scores of the tokens at a step, like a model's.
    fn scores(step: usize) -> Vec<u16> {
        let mut state = 0x9E37_79B9u32.wrapping_mul(step as u32 + 1);
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1u32 << 24) as f32
        };
        (0..TOKENS).map(|_| f32_to_bf16_rne((0..4).map(|_| next() - 0.5).sum::<f32>() * 12.0)).collect()
    }

    fn best(row: &[u16]) -> usize {
        (1..row.len()).fold(0, |best, i| if bf16_to_f32(row[i]) > bf16_to_f32(row[best]) { i } else { best })
    }

    /// The tokens of `steps` steps of a request, each from the scores of the tokens alone.
    fn reply(p: &GenParams, steps: usize) -> Result<Vec<i32>, String> {
        let mut reader = Readout::new(p, PROMPT, TOKENS as u64);
        let mut report = GenReport::default();
        (0..steps)
            .map(|i| {
                let mut row = scores(i);
                let greedy = best(&row) as u32;
                reader.pick(&mut report, i, (PROMPT + i) as u32, greedy, &mut row).map(|c| c.token)
            })
            .collect()
    }

    fn biased(temperature: f32, bias: impl Fn(u32) -> Option<Bias>) -> GenParams {
        let entries = (0..TOKENS as u32).filter_map(|id| Some((id, bias(id)?))).collect();
        GenParams { temperature, seed: 5, penalties: Penalties { bias: TokenMask::new(entries), ..Penalties::for_vocab(TOKENS as u64) }, ..GenParams::default() }
    }

    /// Every temperature a request may have: finite, above zero, with a finite inverse.
    const TEMPERATURES: [f32; 7] = [3.0e-39, 1.0e-10, 0.6, 1.0, 1.0e20, 1.0e35, 3.0e38];

    /// A draw of the host is a token of the row it was given, with the cuts off and on and at any
    /// temperature: cut to one token it has the best score, and without a temperature it is the
    /// card's pick.
    #[test]
    fn every_draw_is_a_token_of_the_scores_given() {
        let greedy: Vec<i32> = (0..300).map(|i| best(&scores(i)) as i32).collect();
        for (top_k, top_p, min_p) in [(0, 1.0, 0.0), (20, 0.95, 0.0), (1, 1.0, 0.0), (0, 0.5, 0.1)] {
            for temperature in TEMPERATURES {
                let p = GenParams { temperature, top_k, top_p, min_p, seed: 9, ..GenParams::default() };
                assert!(!p.host_picked());
                let got = reply(&p, 300).unwrap();
                assert!(got.iter().all(|t| (0..TOKENS as i32).contains(t)), "{temperature} {top_k} {top_p} {min_p}");
                if top_k == 1 {
                    // (of equal best scores the draw may take any, the card's pick the lowest)
                    let score = |i: usize, t: i32| scores(i)[t as usize];
                    assert!(got.iter().zip(&greedy).enumerate().all(|(i, (&t, &g))| score(i, t) == score(i, g)), "{temperature}");
                }
            }
        }
        assert_eq!(reply(&GenParams::default(), 300).unwrap(), greedy);
    }

    /// A bias, however low, leaves a draw among the tokens: one that sets every other token far below
    /// gives the one left at an ordinary temperature, a ban of every other token gives it at any, and
    /// a ban of every token ends the request with the reason instead of a token.
    #[test]
    fn a_bias_or_a_ban_gives_a_token_or_the_reason() {
        const LEFT: u32 = 777;
        for temperature in TEMPERATURES {
            let low = biased(temperature, |id| (id != LEFT).then_some(Bias::Add(-1.0e30)));
            assert!(low.host_picked());
            let got = reply(&low, 100).unwrap();
            assert!(got.iter().all(|t| (0..TOKENS as i32).contains(t)), "{temperature}");
            if temperature <= 1.0 {
                assert!(got.iter().all(|&t| t == LEFT as i32), "{temperature}: {got:?}");
            }
            // (the lowest finite score for every token: none is above another)
            let lowest = biased(temperature, |_| Some(Bias::Add(-3.0e38)));
            assert!(reply(&lowest, 100).unwrap().iter().all(|t| (0..TOKENS as i32).contains(t)), "{temperature}");
            let banned = biased(temperature, |id| (id != LEFT).then_some(Bias::Ban));
            assert!(reply(&banned, 100).unwrap().iter().all(|&t| t == LEFT as i32), "{temperature}");
            let none = biased(temperature, |_| Some(Bias::Ban));
            let why = reply(&none, 1).unwrap_err();
            assert!(why.contains("no token to emit") && why.contains("1000 token ids"), "{temperature}: {why}");
        }
        // the best score of a request that draws nothing follows the bias too
        assert!(reply(&biased(0.0, |id| (id != LEFT).then_some(Bias::Ban)), 20).unwrap().iter().all(|&t| t == LEFT as i32));
        assert!(reply(&biased(0.0, |_| Some(Bias::Ban)), 1).unwrap_err().contains("no token to emit"));
    }

    /// A reply held to a format is made of tokens the format admits at its place, drawn or not.
    #[test]
    fn a_format_gives_tokens_it_admits() {
        use crate::grammar::{build, constraint::Plan, vocab::{Kind, TokenTable}};
        // the bytes, then pieces of letters, digits, quotes and brackets; the first token ends a reply
        let mut state = 3u32;
        let mut next = |below: u32| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) % below
        };
        let letters = b"abcxyz0123\": ,{}[]-.";
        let mut bytes: Vec<Vec<u8>> = (0u8..128).map(|b| vec![b]).collect();
        bytes.extend((128..TOKENS).map(|_| (0..2 + next(4)).map(|_| letters[next(letters.len() as u32) as usize]).collect::<Vec<u8>>()));
        let mut kinds = vec![Kind::Text; TOKENS];
        (bytes[0], kinds[0]) = (Vec::new(), Kind::End);
        let table = std::sync::Arc::new(TokenTable::new(bytes, kinds));
        let schema = crate::json::parse_json(r#"{"type":"object","properties":{"a":{"type":"string"},"b":{"type":"array","items":{"type":"integer"}}},"required":["a","b"]}"#).unwrap();
        let grammar = build::schema_doc(&schema).unwrap();
        let start = grammar.start().unwrap();
        let plan = std::sync::Arc::new(Plan::new(grammar, table, None, start, "test".into()));
        for temperature in [0.0, 0.6, 1.0, 1.0e35] {
            let p = GenParams { temperature, seed: 3, grammar: Some(plan.clone()), penalties: Penalties::for_vocab(TOKENS as u64), ..GenParams::default() };
            assert!(p.host_picked());
            let mut reader = Readout::new(&p, PROMPT, TOKENS as u64);
            let mut admits = Constraint::begin(plan.clone());
            let mut report = GenReport::default();
            let mut ended = false;
            for i in 0..200 {
                let mut row = scores(i);
                let greedy = best(&row) as u32;
                let token = reader.pick(&mut report, i, (PROMPT + i) as u32, greedy, &mut row).unwrap().token;
                assert!((0..TOKENS as i32).contains(&token), "{temperature}, step {i}: {token}");
                assert!(admits.mask().unwrap().has(token as u32), "{temperature}, step {i}: {token}");
                admits.commit(token).unwrap();
                if token == 0 {
                    ended = true;
                    break;
                }
            }
            // (at the highest temperature the draw is among all the format admits, and a reply can run on)
            assert!(ended || temperature == 1.0e35, "{temperature}");
        }
    }
}

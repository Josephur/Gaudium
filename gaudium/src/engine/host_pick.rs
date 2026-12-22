//! A request's host sampler. A lane can change batch slots between launches.
//! Its grammar and generated-token counts move with the request.

use super::{qwen3::samp_rt::dev_params, GenParams};
use crate::grammar::constraint::{Constraint, Mask};
use crate::sampler_penalty::{pick_masked_at, PenaltyState};

/// Whether a request keeps the drafter of an engine that verifies one step at a time and walks a
/// host-picked request's rows ([`Picker::walk`]: Gemma 4 and Inkling 2, one request at a time).
/// It runs the plain `K = 0` loop only when it asks for it (`gaudium_method: "0"`), asks for log
/// probabilities (read in that loop) or forces its tokens. Penalties, `logit_bias` and a grammar
/// keep the drafter.
// TODO(rusty-bends-overhaul): a host-picked request keeps the drafter exactly when the same
// request without penalties, bias or grammar does.
pub(super) fn walk_keeps_drafter(drafter_on: bool, params: &GenParams) -> bool {
    crate::verified::spec_request_runs_drafter(
        drafter_on,
        params.non_speculative || params.logprobs.is_some() || params.force_tokens.is_some(),
    )
}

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
        self.commit(params, predicted)?;
        Ok(predicted)
    }

    /// A host-picked request's pick proven without its whole row: `prove` gets the ledger
    /// and the position's grammar mask and returns the token the whole row's pick would take,
    /// or `None` (nothing is committed: read the row and [`Picker::pick_at`] it).
    pub(super) fn pick_proven(
        &mut self,
        params: &GenParams,
        prove: impl FnOnce(&PenaltyState, Option<&Mask>) -> Result<Option<i32>, String>,
    ) -> Result<Option<i32>, String> {
        if !params.host_picked() {
            return Err("internal: a proven pick of a request the host does not pick".into());
        }
        let mask = self.grammar.as_mut().map(Constraint::mask).transpose()?;
        let Some(predicted) = prove(&self.counts, mask.as_deref())? else {
            return Ok(None);
        };
        self.commit(params, predicted)?;
        Ok(Some(predicted))
    }

    /// The tokens one chain verify step emits for this request, as the Qwen3 chain walks them
    /// (`spec::host_chain_emit`). `ids` is the step's row 0 (the last token emitted, at sequence
    /// index `cursor`) and its drafts. `row(i, pos)` reads back the logits row the step computed
    /// after `ids[i]`, at sequence index `pos`. Rows are picked in order, each with the ledger and
    /// grammar of every token before it. The walk stops at the first pick that differs from the
    /// next draft, or at an end token. The stream is the request's K=0 stream whatever the drafts
    /// are, and neither a rejected draft nor a token past an end reaches the ledger.
    // TODO(rusty-bends-overhaul): row i is picked, at sequence index cursor + i, only after every
    // draft before it was accepted; the ledger advances once per emitted token.
    pub(super) fn walk(
        &mut self,
        params: &GenParams,
        ids: &[i32],
        cursor: u64,
        is_end: impl Fn(i32) -> bool,
        mut row: impl FnMut(usize, u64) -> Result<Vec<u16>, String>,
    ) -> Result<Vec<i32>, String> {
        super::qwen3::spec::host_chain_emit(ids, is_end, |i| {
            let pos = cursor.checked_add(i as u64).ok_or("host pick: position overflow")?;
            let mut r = row(i, pos)?;
            self.pick(params, &mut r, pos)
        })
    }

    fn commit(&mut self, params: &GenParams, predicted: i32) -> Result<(), String> {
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
        Ok(())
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

    /// A deterministic "model": the BF16 logits row that follows `history` (every token so far,
    /// prompt included), over a vocabulary of `V` ids, distinct values in -4..4.
    const V: usize = 16;
    fn model_row(history: &[i32]) -> Vec<u16> {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &t in history {
            h = (h ^ t as u64).wrapping_mul(0x100_0000_01b3);
        }
        let mut row: Vec<u16> = (0..V)
            .map(|i| {
                h = h.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let x = ((h >> 33) % 800) as f32 / 100.0 - 4.0 + i as f32 * 1e-3;
                crate::fp8::f32_to_bf16_rne(x)
            })
            .collect();
        // a small vocabulary repeats itself quickly: favour the last token, so the penalties
        // decide the stream
        if let Some(&last) = history.last() {
            row[last as usize] = crate::fp8::f32_to_bf16_rne(4.5);
        }
        row
    }

    fn penalised(temperature: f32) -> GenParams {
        GenParams {
            temperature,
            seed: 91,
            penalties: Penalties {
                presence: 0.7,
                frequency: 0.4,
                repetition: 1.3,
                bias: TokenMask::new(vec![(3, Bias::Add(1.5)), (5, Bias::Ban), (9, Bias::Add(-2.0))]),
                ..Penalties::for_vocab(V as u64)
            },
            ..GenParams::default()
        }
    }

    /// The reference: presence, frequency and repetition from the counts of the tokens emitted
    /// so far, then the bias, each logit rounded once to BF16, then the greedy pick.
    fn reference_pick(p: &Penalties, emitted: &[i32], row: &[u16]) -> Option<i32> {
        let adjusted: Vec<f32> = row
            .iter()
            .enumerate()
            .map(|(i, &b)| {
                let count = emitted.iter().filter(|&&t| t as usize == i).count();
                let bias = p.bias.get(i as u32);
                if matches!(bias, Some(Bias::Ban)) {
                    return f32::NEG_INFINITY;
                }
                let mut x = crate::fp8::bf16_to_f32(b);
                if count > 0 {
                    x = if x > 0.0 { x / p.repetition } else { x * p.repetition };
                    x -= p.frequency * count as f32 + p.presence;
                }
                if let Some(Bias::Add(v)) = bias {
                    x += v;
                }
                crate::fp8::bf16_to_f32(crate::fp8::f32_to_bf16_rne(x))
            })
            .collect();
        let best = adjusted.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut at = adjusted.iter().enumerate().filter(|(_, &x)| x == best);
        let (i, _) = at.next()?;
        // (a tie is the sampler's to break: no reference verdict)
        at.next().is_none().then_some(i as i32)
    }

    /// The K=0 stream of the shared pick: one row per token, the ledger committed in between.
    fn k0_stream(p: &GenParams, prompt: &[i32], n: usize) -> Vec<i32> {
        let mut pick = Picker::begin(p, prompt.len());
        let mut history = prompt.to_vec();
        for _ in 0..n {
            let pos = history.len() as u64 - 1;
            let t = pick.pick(p, &mut model_row(&history), pos).unwrap();
            history.push(t);
        }
        history.split_off(prompt.len())
    }

    #[test]
    fn greedy_picks_follow_a_reference_of_the_three_penalties_and_the_bias() {
        let p = penalised(0.0);
        let prompt = [1, 2, 3];
        let out = k0_stream(&p, &prompt, 64);
        let mut history = prompt.to_vec();
        let mut checked = 0;
        for (i, &t) in out.iter().enumerate() {
            if let Some(want) = reference_pick(&p.penalties, &out[..i], &model_row(&history)) {
                assert_eq!(t, want, "token {i}");
                checked += 1;
            }
            assert_ne!(t, 5, "a banned token");
            history.push(t);
        }
        assert!(checked > 56, "{checked}");
        // the penalties change the stream: without them the favoured last token repeats
        let plain = k0_stream(&GenParams::default(), &prompt, 8);
        assert!(plain.windows(2).all(|w| w[0] == w[1]));
        assert!(out.windows(2).any(|w| w[0] != w[1]));
    }

    /// Penalties, `logit_bias` and a grammar keep the drafter; the plain loop's own reasons do not.
    #[test]
    fn a_host_picked_request_keeps_the_drafter() {
        let picked = request();
        assert!(picked.host_picked());
        assert!(walk_keeps_drafter(true, &picked));
        assert!(walk_keeps_drafter(true, &GenParams::default()));
        assert!(!walk_keeps_drafter(false, &picked));
        for off in [
            GenParams { non_speculative: true, ..request() },
            GenParams { logprobs: Some(crate::logprobs::LogprobTap::new(1)), ..request() },
            GenParams { force_tokens: Some(vec![1]), ..request() },
        ] {
            assert!(!walk_keeps_drafter(true, &off));
        }
    }

    /// An end token ends a walk: no row after it is read, and the ledger and the grammar never
    /// see a token past it, even when the next draft is the end token too.
    #[test]
    fn a_walk_stops_at_an_end_token() {
        let p = request();
        let mut pick = Picker::begin(&p, 4);
        let mut read = Vec::new();
        // row 0 picks 1 (the end), the draft agrees; row 1 must not be read
        let toks = pick
            .walk(&p, &[2, 1, 1, 2], 3, |t| t == 1, |i, _| {
                read.push(i);
                Ok(vec![0x3f80, 0x4040, 0x4000])
            })
            .unwrap();
        assert_eq!((toks, read), (vec![1], vec![0]));
        assert_eq!(pick.counts.total(), 1);
    }

    /// A schema request: a drafter that never sees the grammar's mask proposes the unmasked
    /// argmax, and the walk still emits the masked K=0 stream, greedy and seeded.
    #[test]
    fn a_constrained_walk_is_the_k0_stream() {
        use crate::grammar::vocab::{Kind, TokenTable};
        const END: i32 = 128;
        let mut bytes: Vec<Vec<u8>> = (0u8..128).map(|b| vec![b]).collect();
        let mut kinds = vec![Kind::Text; bytes.len()];
        bytes.push(Vec::new());
        kinds.push(Kind::End);
        let table = std::sync::Arc::new(TokenTable::new(bytes, kinds));
        let schema = r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string","maxLength":6}},"required":["a","b"],"additionalProperties":false}"#;
        let g = crate::grammar::build::schema_doc(&crate::json::parse_json(schema).unwrap()).unwrap();
        let start = g.start().unwrap();
        let plan = std::sync::Arc::new(crate::grammar::constraint::Plan::new(g, table, None, start, "test".into()));
        // what the unconstrained model wants at every index: prose, not JSON
        let want: Vec<i32> = b"Sure! Here is the object you asked for.".iter().map(|&b| b as i32).collect();
        let row_at = |pos: u64| -> Vec<u16> {
            let top = want.get(pos as usize % want.len()).copied().unwrap();
            (0..=END)
                .map(|t| {
                    let v = if t == top { 12.0 } else if t == END { 11.0 } else { (t % 37) as f32 * 0.25 - (t / 37) as f32 };
                    crate::fp8::f32_to_bf16_rne(v)
                })
                .collect()
        };
        for temperature in [0.0, 0.7] {
            let mut p = GenParams { grammar: Some(plan.clone()), temperature, seed: 5, ..GenParams::default() };
            p.penalties.vocab = (END + 1) as u64;
            p.penalties.presence = 0.3;
            assert!(p.host_picked());
            let start = 10u64;
            // K=0
            let mut k0 = Picker::begin(&p, start as usize + 1);
            let mut ref_out = Vec::new();
            for i in 0..80u64 {
                let t = k0.pick(&p, &mut row_at(start + i), start + i).unwrap();
                ref_out.push(t);
                if t == END {
                    break;
                }
            }
            assert_eq!(*ref_out.last().unwrap(), END, "the schema closes");
            // speculative: the first token from the prefill row, then steps of three drafts
            let mut pick = Picker::begin(&p, start as usize + 1);
            let mut out = vec![pick.pick(&p, &mut row_at(start), start).unwrap()];
            let mut cursor = start + 1;
            while *out.last().unwrap() != END && out.len() < 80 {
                let mut ids = vec![*out.last().unwrap()];
                ids.extend((1..=3).map(|j| want[(cursor + j) as usize % want.len()]));
                let toks = pick.walk(&p, &ids, cursor, |t| t == END, |_, pos| Ok(row_at(pos))).unwrap();
                cursor += toks.len() as u64;
                out.extend(toks);
            }
            assert_eq!(out, ref_out, "T={temperature}");
        }
    }

    /// The verify rows of one speculative step: row `i` was computed by the card from the
    /// history with drafts `0..i` appended, and the host walks them in order with the shared
    /// pick, committing each token before the next row, and stops at the first pick that
    /// differs from its draft. A row is read only after every draft before it was accepted, so
    /// it saw exactly the history the K=0 stream has there; the ledger never sees a rejected
    /// draft. The emitted stream is the K=0 stream for every draft source, greedy and seeded.
    #[test]
    fn verify_rows_see_the_tokens_accepted_before_them_in_the_step() {
        for temperature in [0.0, 0.8] {
            let p = penalised(temperature);
            let prompt = [4, 7, 1];
            let want = k0_stream(&p, &prompt, 48);
            for (k, wrong_every) in [(1usize, 2usize), (3, 3), (7, 5), (7, usize::MAX)] {
                let mut pick = Picker::begin(&p, prompt.len());
                let mut history = prompt.to_vec();
                let mut steps = 0;
                while history.len() - prompt.len() < want.len() {
                    let done = history.len() - prompt.len();
                    // drafts: the K=0 continuation, wrong at every `wrong_every`-th position
                    let drafts: Vec<i32> = (0..k)
                        .map(|j| {
                            let right = want.get(done + j).copied().unwrap_or(0);
                            if (done + j + 1) % wrong_every == 0 { (right + 1) % V as i32 } else { right }
                        })
                        .collect();
                    // the step's rows: the last token, then the drafts the budget leaves room for
                    let room = (want.len() - done).min(k + 1);
                    let mut ids = vec![*history.last().unwrap()];
                    ids.extend_from_slice(&drafts[..room - 1]);
                    let cursor = history.len() as u64 - 1;
                    // the card's row i, from the draft-extended history
                    let base = history.clone();
                    let toks = pick
                        .walk(&p, &ids, cursor, |_| false, |i, pos| {
                            assert_eq!(pos, cursor + i as u64);
                            let mut h = base.clone();
                            h.extend_from_slice(&ids[1..=i]);
                            Ok(model_row(&h))
                        })
                        .unwrap();
                    history.extend_from_slice(&toks);
                    steps += 1;
                }
                let got = &history[prompt.len()..];
                assert_eq!(got, &want[..], "T={temperature} K={k}");
                assert_eq!(pick.counts.total(), want.len() as u64);
                if wrong_every == usize::MAX {
                    assert!(steps <= want.len().div_ceil(k + 1) + 1, "{steps} steps");
                }
            }
        }
    }
}

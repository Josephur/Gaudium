//! A request's host sampler. A lane can change batch slots between launches.
//! Its grammar and generated-token counts move with the request.

use super::{
    qwen3::ForkRecord, shared::sampling::dev_params,
    teacher_force::forced_at,
    GenParams,
};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use super::{direct_row_list, listed_pick::{self, Gate}};
use crate::grammar::constraint::Constraint;
use crate::sampler_penalty::{pick_masked_at, PenaltyState};

/// Whether the lists of the rows' best scores can give the tokens of a request ([`Picker::pick_listed`]).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn takes_lists(p: &GenParams, vocab: u64) -> bool {
    if p.host_picked() {
        return listed_pick::serves(p, vocab);
    }
    let plain = p.force_tokens.is_none() && p.logprobs.is_none() && !p.sample_check && vocab > 0;
    plain && direct_row_list::serves((p.temperature != 0.0).then(|| dev_params(p, vocab)).as_ref())
}

pub(crate) struct Picker {
    counts: PenaltyState,
    grammar: Option<Constraint>,
}

impl Picker {
    pub(crate) fn begin(params: &GenParams, prompt_len: usize) -> Self {
        Self {
            counts: params.pen_begin(prompt_len),
            grammar: params.grammar.clone().map(Constraint::begin),
        }
    }

    /// Adjust the row in place so the logprob tap sees the same distribution.
    /// Callers check the raw row for non-finite values before masking it.
    pub(crate) fn pick(
        &mut self,
        params: &GenParams,
        row: &mut [u16],
        pos: u64,
    ) -> Result<i32, String> {
        let pos = u32::try_from(pos).map_err(|_| "sampler position overflow")?;
        let next = pos.checked_add(1).ok_or("output position overflow")?;
        self.pick_at(params, row, next, pos)
    }

    pub(crate) fn pick_at(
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

    /// Shared checked host pick over a full BF16 logits row: rejects non-finite scores, applies
    /// temperature/top-k/top-p/min-p, penalties, logit bias, grammar constraint, teacher forcing
    /// (recording forks), and logprob capture.
    // TODO(rusty-bends-overhaul): the token returned, scored and committed is the forced one where
    // there is one, and a fork is recorded exactly where the pick differs from it.
    pub(crate) fn pick_checked_row(
        &mut self,
        p: &GenParams,
        row: &mut [u16],
        prompt: usize,
        pos: u32,
        noise: u32,
        forks: &mut Vec<ForkRecord>,
    ) -> Result<i32, String> {
        self.pick_checked_row_mode::<false>(p, row, prompt, pos, noise, forks)
            .map(|(token, _)| token)
    }

    /// [`Self::pick_checked_row`], also returning the unmasked selected-token log-probability
    /// for GDMTAPS1 decode capture (`None` when `p.host_picked()` applied a penalty, bias, or
    /// grammar mask, so masked rows are never mixed with unmasked rows).
    pub(crate) fn pick_checked_row_with_logprob(
        &mut self,
        p: &GenParams,
        row: &mut [u16],
        prompt: usize,
        pos: u32,
        noise: u32,
        forks: &mut Vec<ForkRecord>,
    ) -> Result<(i32, Option<f32>), String> {
        self.pick_checked_row_mode::<true>(p, row, prompt, pos, noise, forks)
    }

    // TODO(rusty-bends-overhaul): API `p.logprobs` still receives the post-mask entry while the
    // capture logprob is returned only for unmasked rows (`!p.host_picked()`); `NEED_UNMASKED_LP = false`
    // folds out all capture work on ordinary rows.
    fn pick_checked_row_mode<const NEED_UNMASKED_LP: bool>(
        &mut self,
        p: &GenParams,
        row: &mut [u16],
        prompt: usize,
        pos: u32,
        noise: u32,
        forks: &mut Vec<ForkRecord>,
    ) -> Result<(i32, Option<f32>), String> {
        if !crate::logit_row::finite(row) {
            return Err("nonfinite logit row".to_owned());
        }
        let picked = self.pick_at(p, row, pos, noise)?;
        let at = (pos as usize).checked_sub(prompt).ok_or("a pick inside the prompt")?;
        let token = forced_at(p, at).unwrap_or(picked);
        if token != picked {
            forks.push(ForkRecord::of(at, picked, token, row)?);
        }
        let mut unmasked_lp = None;
        if let Some(tap) = &p.logprobs {
            let dev = dev_params(p, row.len() as u64);
            let entry = tap.read_row(row, &dev, token);
            if NEED_UNMASKED_LP && !p.host_picked() {
                unmasked_lp = Some(entry.logprob as f32);
            }
            tap.push(entry);
        } else if NEED_UNMASKED_LP && !p.host_picked() {
            let dev = dev_params(p, row.len() as u64);
            unmasked_lp =
                Some(crate::logprobs::row_logprobs_u16(row, &dev, token, 0).logprob as f32);
        }
        Ok((token, unmasked_lp))
    }

    /// Shared checked host pick over a full FP32 logits row.
    ///
    /// Rejects non-finite scores before any rounding or selection. For plain greedy requests
    /// (`temperature <= 0.0` without penalties, logit bias, or grammar), picks directly in FP32
    /// (lowest token ID on exact FP32 ties) so requesting `logprobs` or `force_tokens` cannot
    /// diverge from on-card FP32 argmax due to BF16 rounding; reported greedy logprobs and fork
    /// logits are also computed from the exact FP32 row. Sampled (`temperature > 0.0`) and
    /// penalized/biased/grammar requests round once to BF16 and delegate to
    /// [`Self::pick_checked_row`], preserving existing BF16 sampler, RNG, bias, penalty, and
    /// grammar semantics unchanged.
    // TODO(rusty-bends-overhaul): non-finite FP32 rows are rejected before selection, plain greedy
    // picks the first token of the largest FP32 score, and forced tokens / logprobs match the
    // selected row precision.
    pub(crate) fn pick_checked_row_f32(
        &mut self,
        p: &GenParams,
        row: &[f32],
        prompt: usize,
        pos: u32,
        noise: u32,
        forks: &mut Vec<ForkRecord>,
    ) -> Result<i32, String> {
        if row.is_empty() {
            return Err("empty logit row".to_owned());
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite logit row".to_owned());
        }
        let dev = dev_params(p, row.len() as u64);
        if !p.host_picked() && (dev.i[3] & crate::sampler::F_GREEDY) != 0 {
            let mut best_i = 0usize;
            let mut best_v = row[0];
            for (idx, &v) in row.iter().enumerate().skip(1) {
                if v > best_v {
                    best_v = v;
                    best_i = idx;
                }
            }
            let picked = i32::try_from(best_i).map_err(|_| "vocab index overflow".to_owned())?;
            let at = (pos as usize).checked_sub(prompt).ok_or("a pick inside the prompt")?;
            let token = forced_at(p, at).unwrap_or(picked);
            if token != picked {
                forks.push(ForkRecord::of_f32(at, picked, token, row)?);
            }
            if let Some(tap) = &p.logprobs {
                tap.push(tap.read_row_f32(row, &dev, token));
            }
            return Ok(token);
        }
        let mut bf16: Vec<u16> = row.iter().map(|&v| crate::fp8::f32_to_bf16_rne(v)).collect();
        self.pick_checked_row(p, &mut bf16, prompt, pos, noise, forks)
    }

    /// A host-picked request's pick proven without its whole row: `prove` gets the ledger
    /// and the position's grammar and returns the token the whole row's pick would take,
    /// or `None` (nothing is committed: read the row and [`Picker::pick_at`] it).
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(super) fn pick_proven(
        &mut self,
        params: &GenParams,
        prove: impl FnOnce(&PenaltyState, Gate<'_>) -> Result<Option<i32>, String>,
    ) -> Result<Option<i32>, String> {
        if !params.host_picked() {
            return Err("internal: a proven pick of a request the host does not pick".into());
        }
        let gate = self.grammar.as_mut().map_or(Gate::Open, Gate::Grammar);
        let Some(predicted) = prove(&self.counts, gate)? else {
            return Ok(None);
        };
        self.commit(params, predicted)?;
        Ok(Some(predicted))
    }

    /// The token [`Self::pick_checked_row`] takes from the row, from the list of its best scores, where
    /// [`takes_lists`] holds. `None`: the list does not decide it, and nothing is committed.
    // TODO(rusty-bends-overhaul): a list and then its row pick one token and commit it once.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub(crate) fn pick_listed(
        &mut self,
        p: &GenParams,
        list: &[u8],
        vocab: usize,
        pos: u32,
        noise: u32,
    ) -> Result<Option<i32>, String> {
        if p.host_picked() {
            return self.pick_proven(p, |counts, gate| listed_pick::of_list(p, vocab, list, counts, gate, pos, noise));
        }
        let dev = (p.temperature != 0.0).then(|| dev_params(p, vocab as u64));
        Ok(direct_row_list::pick(list, vocab, dev.as_ref(), noise)?.map(|t| t as i32))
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
                    // the card's rows, from the draft-extended history
                    let rows: Vec<Vec<u16>> = (0..=k)
                        .map(|i| {
                            let mut h = history.clone();
                            h.extend_from_slice(&drafts[..i]);
                            model_row(&h)
                        })
                        .collect();
                    for (i, row) in rows.into_iter().enumerate() {
                        if history.len() - prompt.len() == want.len() {
                            break;
                        }
                        let pos = history.len() as u64 - 1;
                        let t = pick.pick(&p, &mut row.clone(), pos).unwrap();
                        history.push(t);
                        if drafts.get(i) != Some(&t) {
                            break;
                        }
                    }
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

    #[test]
    fn fp32_pick_preserves_greedy_near_ties_exact_ties_nonfinite_forcing_and_bf16_sampling_penalties() {
        use crate::fp8::f32_to_bf16_rne;
        use crate::logprobs::LogprobTap;

        assert_eq!(f32_to_bf16_rne(16.00), f32_to_bf16_rne(16.04));

        // 1. Plain greedy + logprobs resolves BF16-collapsing near-tie in FP32 and reports FP32 logprobs.
        let tap = LogprobTap::new(3);
        let p_lp = GenParams { temperature: 0.0, logprobs: Some(tap.clone()), ..GenParams::default() };
        let mut picker = Picker::begin(&p_lp, 4);
        let mut forks = Vec::new();
        let row = [16.00f32, -3.0, 16.04, 1.0];
        let tok = picker.pick_checked_row_f32(&p_lp, &row, 4, 4, 3, &mut forks).unwrap();
        assert_eq!(tok, 2);
        assert!(forks.is_empty());
        let lp = tap.pop().unwrap();
        assert_eq!(lp.token, 2);
        assert_eq!(lp.top[0].0, 2);
        assert_eq!(lp.top[1].0, 0);
        assert!(lp.top[0].1 > lp.top[1].1);

        // 2. Exact FP32 tie and -0.0/+0.0 tie keep lowest token ID.
        let tok_tie = picker.pick_checked_row_f32(&p_lp, &[12.5, 12.5, 1.0], 4, 5, 4, &mut forks).unwrap();
        assert_eq!(tok_tie, 0);
        let lp_tie = tap.pop().unwrap();
        assert_eq!((lp_tie.top[0].0, lp_tie.top[1].0), (0, 1));
        assert!((lp_tie.top[0].1 - lp_tie.top[1].1).abs() < 1e-12);
        let tok_zero = picker.pick_checked_row_f32(&p_lp, &[-1.0, -0.0, 0.0], 4, 6, 5, &mut forks).unwrap();
        assert_eq!(tok_zero, 1);

        // 3. Nonfinite (NaN, +Inf, -Inf) and empty rows fail closed.
        for bad in [&[][..], &[1.0, f32::NAN], &[1.0, f32::INFINITY], &[1.0, f32::NEG_INFINITY]] {
            assert!(picker.pick_checked_row_f32(&p_lp, bad, 4, 7, 6, &mut forks).is_err());
        }

        // 4. Forced tokens record exact FP32 logits on fork and no fork when matching FP32 argmax.
        let p_force = GenParams {
            temperature: 0.0,
            force_tokens: Some(vec![2, 0]),
            ..GenParams::default()
        };
        let mut pf = Picker::begin(&p_force, 4);
        let mut ff = Vec::new();
        assert_eq!(pf.pick_checked_row_f32(&p_force, &row, 4, 4, 3, &mut ff).unwrap(), 2);
        assert!(ff.is_empty(), "forcing the FP32 winner must not record a fork");
        assert_eq!(pf.pick_checked_row_f32(&p_force, &row, 4, 5, 4, &mut ff).unwrap(), 0);
        assert_eq!(ff.len(), 1);
        assert_eq!((ff[0].engine_token, ff[0].forced_token), (2, 0));
        assert_eq!((ff[0].engine_logit, ff[0].forced_logit), (16.04, 16.00));

        // 5. Seeded sampling (temperature > 0) stays bit-identical to BF16 pick_checked_row.
        let p_samp = GenParams { temperature: 0.9, top_p: 0.95, seed: 42, ..GenParams::default() };
        let mut pa = Picker::begin(&p_samp, 4);
        let mut pb = Picker::begin(&p_samp, 4);
        let srow = [2.11f32, 2.13, 1.87, -0.33, 2.09, 0.5];
        let sbf16: Vec<u16> = srow.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        for step in 0..8u32 {
            let ta = pa.pick_checked_row_f32(&p_samp, &srow, 4, 4 + step, 3 + step, &mut Vec::new()).unwrap();
            let tb = pb.pick_checked_row(&p_samp, &mut sbf16.clone(), 4, 4 + step, 3 + step, &mut Vec::new()).unwrap();
            assert_eq!(ta, tb, "seeded sampling step {step} must remain identical to BF16 path");
        }

        // 6. Penalties/logit_bias (host_picked) preserve existing BF16 semantics identically.
        let p_pen = request();
        let mut pp_f32 = Picker::begin(&p_pen, 4);
        let mut pp_bf16 = Picker::begin(&p_pen, 4);
        let prow = [16.04f32, 16.00, 16.02];
        let mut pbf16: Vec<u16> = prow.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        assert_eq!(
            pp_f32.pick_checked_row_f32(&p_pen, &prow, 4, 4, 3, &mut Vec::new()).unwrap(),
            pp_bf16.pick_checked_row(&p_pen, &mut pbf16, 4, 4, 3, &mut Vec::new()).unwrap(),
        );
    }
}

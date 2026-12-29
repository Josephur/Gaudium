//! Teacher forcing (`GenParams::force_tokens`), written once for the engine families that read a
//! logits row on the host: the request check every engine runs before it generates, and the
//! record of one forced position (fork, exact negative log-likelihood).

#[cfg(test)]
use crate::engine::qwen3::ForkRecord;
use crate::engine::qwen3::Qwen3GenParams as GenParams;

/// Refuses a teacher-forced reference stream an engine cannot run, before anything is generated:
/// an id the model cannot emit (negative, or at or past `vocab_out`; each forced id is emitted in
/// place of the engine's token and fed back to the embedding gather), or a sampled request (the
/// forks and the top-1 agreement teacher forcing reports compare the reference stream with the
/// greedy token, which a sampled pick is not).
// TODO(rusty-bends-overhaul): Ok iff force is None, or temperature <= 0 and every id is in 0..vocab_out.
#[cfg(test)]
pub fn check_forced_tokens(
    force: Option<&[i32]>,
    vocab_out: u64,
    temperature: f32,
) -> Result<(), String> {
    if force.is_some() && temperature > 0.0 {
        return Err(format!(
            "teacher forcing compares the reference stream with the greedy token: it needs temperature 0, got {temperature}"
        ));
    }
    match force
        .into_iter()
        .flatten()
        .enumerate()
        .find(|&(_, &id)| id < 0 || id as u64 >= vocab_out)
    {
        Some((pos, &bad)) => Err(format!(
            "forced token id {bad} at position {pos} is outside the model's output vocabulary (0..{vocab_out})"
        )),
        None => Ok(()),
    }
}

/// What teacher forcing gathered over one request: the positions where the engine's token
/// differed from the forced one, and the exact negative log-likelihood of the forced stream.
#[derive(Debug, Default)]
pub struct Forcing {
    #[cfg(test)]
    pub forks: Vec<ForkRecord>,
    #[cfg(test)]
    pub nll_sum: f64,
    #[cfg(test)]
    pub nll_count: u64,
}

impl Forcing {
    /// The token the request forces at generated position `pos` (0 = the first generated token),
    /// if any.
    pub fn forced_at(params: &GenParams, pos: usize) -> Option<i32> {
        params.force_tokens.as_ref().and_then(|f| f.get(pos).copied())
    }

    /// Records generated position `pos`, where the engine picked `engine_tok` and the request
    /// forces `forced`, from that position's logits row `row` (little-endian BF16 bytes).
    /// `softcap`: the soft cap the host applies to the row (0 when the card capped it already or
    /// the model has none). Returns the forced token, which generation continues with.
    #[cfg(test)]
    pub fn record(&mut self, pos: usize, engine_tok: i32, forced: i32, row: &[u8], softcap: f32) -> i32 {
        let (nll, engine_logit, forced_logit) = softcap_nll_and_logits(row, softcap, engine_tok, forced);
        if let Some(v) = nll {
            self.nll_sum += v;
            self.nll_count += 1;
        }
        if forced != engine_tok {
            self.forks.push(ForkRecord {
                pos,
                engine_token: engine_tok,
                forced_token: forced,
                engine_logit,
                forced_logit,
            });
        }
        forced
    }
}

/// Exact `f64` negative log-likelihood of `forced` and soft-capped logits `(eng, forced)` over one
/// row stored as little-endian BF16 bytes. `cap` 0: no cap.
#[cfg(test)]
pub fn softcap_nll_and_logits(raw_bf16: &[u8], cap: f32, eng: i32, forced: i32) -> (Option<f64>, f32, f32) {
    let cap64 = f64::from(cap);
    let n = raw_bf16.len() / 2;
    let mut vals = Vec::with_capacity(n);
    let mut max_v = f64::NEG_INFINITY;
    for ch in raw_bf16.chunks_exact(2) {
        let x = f64::from(crate::fp8::bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
        let v = if cap > 0.0 { (x / cap64).tanh() * cap64 } else { x };
        if v > max_v {
            max_v = v;
        }
        vals.push(v);
    }
    let eng_v = if eng >= 0 && (eng as usize) < n {
        vals[eng as usize] as f32
    } else {
        f32::NAN
    };
    let Some(fi) = usize::try_from(forced).ok().filter(|&i| i < n) else {
        return (None, eng_v, f32::NAN);
    };
    let fv = vals[fi];
    let sum_exp: f64 = vals.iter().map(|&v| (v - max_v).exp()).sum();
    let lse = max_v + sum_exp.ln();
    (Some(lse - fv), eng_v, fv as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(vals: &[f32]) -> Vec<u8> {
        vals.iter()
            .flat_map(|&x| crate::fp8::f32_to_bf16_rne(x).to_le_bytes())
            .collect()
    }

    #[test]
    fn softcap_nll_matches_exact_log_softmax() {
        let raw = row(&[0.0, 30.0, -30.0, 15.0]);
        let (nll_none, e0, f0) = softcap_nll_and_logits(&raw, 0.0, 1, 3);
        let exp_none = {
            let m = 30.0f64;
            let lse = m + ((0.0 - m).exp() + 1.0 + (-60.0f64).exp() + (-15.0f64).exp()).ln();
            lse - 15.0
        };
        assert!((nll_none.unwrap() - exp_none).abs() < 1e-12);
        assert!((e0 - 30.0).abs() < 1e-5);
        assert!((f0 - 15.0).abs() < 1e-5);

        let (nll_cap, e1, f1) = softcap_nll_and_logits(&raw, 30.0, 1, 3);
        let c = 30.0f64;
        let vs = [0.0f64, (30.0 / c).tanh() * c, (-30.0 / c).tanh() * c, (15.0 / c).tanh() * c];
        let m = vs[1];
        let lse = m + vs.iter().map(|v| (v - m).exp()).sum::<f64>().ln();
        assert!((nll_cap.unwrap() - (lse - vs[3])).abs() < 1e-12);
        assert!((e1 - vs[1] as f32).abs() < 1e-5);
        assert!((f1 - vs[3] as f32).abs() < 1e-5);
    }

    #[test]
    fn forced_tokens_outside_the_vocabulary_or_sampled_are_refused() {
        assert!(check_forced_tokens(None, 10, 0.0).is_ok());
        assert!(check_forced_tokens(Some(&[]), 10, 0.0).is_ok());
        assert!(check_forced_tokens(Some(&[0, 5, 9]), 10, 0.0).is_ok());
        let e = check_forced_tokens(Some(&[1, -1, 2]), 10, 0.0).unwrap_err();
        assert!(e.contains("-1") && e.contains("position 1"), "{e}");
        let e = check_forced_tokens(Some(&[1, 2, 10]), 10, 0.0).unwrap_err();
        assert!(e.contains("10") && e.contains("position 2"), "{e}");
        assert!(check_forced_tokens(Some(&[i32::MAX]), 10, 0.0).is_err());
        let e = check_forced_tokens(Some(&[1, 2]), 10, 0.7).unwrap_err();
        assert!(e.contains("temperature 0"), "{e}");
        assert!(check_forced_tokens(None, 10, 0.7).is_ok());
    }

    #[test]
    fn a_record_returns_the_forced_token_and_counts_forks_and_nll() {
        let raw = row(&[0.0, 2.0, 1.0]);
        let mut f = Forcing::default();
        assert_eq!(f.record(0, 1, 1, &raw, 0.0), 1);
        assert!(f.forks.is_empty());
        assert_eq!(f.record(1, 1, 2, &raw, 0.0), 2);
        assert_eq!(f.forks.len(), 1);
        assert_eq!((f.forks[0].pos, f.forks[0].engine_token, f.forks[0].forced_token), (1, 1, 2));
        assert_eq!(f.nll_count, 2);
        assert!(f.nll_sum > 0.0);
        let p = GenParams { force_tokens: Some(vec![4, 5]), ..GenParams::default() };
        assert_eq!(Forcing::forced_at(&p, 1), Some(5));
        assert_eq!(Forcing::forced_at(&p, 2), None);
        assert_eq!(Forcing::forced_at(&GenParams::default(), 0), None);
    }
}

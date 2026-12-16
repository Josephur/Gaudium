//! One committed stream. Proposal rows may run ahead of the cursor, but
//! only the exact accepted prefix can reach the callback or the PLE history.
use super::*;
use crate::{
    core::budget::SequenceBudget,
    engine::{GenParams, GenReport},
};

fn eos(p: &GenParams, spec: &ModelSpec, id: i32) -> bool {
    p.stop_on_eos && (spec.eos_token_ids.contains(&id) || p.extra_eos_ids.contains(&id))
}

// TODO(rusty-bends-overhaul): ragged prompt suffixes consume only their valid
// prefix. The uncommitted tail and the replay checkpoint are replaced next step.
fn prompt_block(prompt: &[i32], pos: usize) -> Result<(Vec<i32>, usize)> {
    if pos >= prompt.len() || prompt.len() > KV_CHUNK as usize || !pos.is_multiple_of(8) {
        return Err("bad Direct prompt offset".into());
    }
    let left = prompt.len() - pos;
    // Two 8-row passes cost less than one 32-row pass on a short tail.
    // The smallest plan with a drafter context pass covers two rows.
    let rows = match left {
        1..=2 => 2,
        3..=4 => 4,
        5..=16 => 8,
        _ => super::super::super::planner::RING as usize,
    };
    if pos + rows > KV_CHUNK as usize {
        return Err("Direct prompt tile exceeds context".into());
    }
    let n = left.min(rows);
    let mut block = prompt[pos..pos + n].to_vec();
    block.resize(rows, block[n - 1]);
    Ok((block, n))
}

// The one-row replay form consumes the previous verify checkpoint even at
// the final positions of a full context. Do not transition to the plain kernel.
fn width(k: usize, pos: usize) -> usize {
    if pos + k < KV_CHUNK as usize {
        k + 1
    } else {
        1
    }
}

impl Resident<'_, '_> {
    pub(in crate::engine::qwen4::direct) fn generate(
        &mut self,
        prompt: &[i32],
        params: &GenParams,
        k: usize,
        adaptive: bool,
        mut budget: SequenceBudget,
        mut cancelled: impl FnMut() -> bool,
        mut token: impl FnMut(i32) -> std::result::Result<(), String>,
    ) -> Result<GenReport> {
        let s = &mut self.session;
        let mut report = GenReport {
            prompt_tokens: prompt.len(),
            method: if k == 0 {
                "K=0 BF16 Direct-SCAL greedy".into()
            } else if adaptive {
                "dflash2 K=1,3,7 BF16 Direct-SCAL greedy".into()
            } else {
                format!("dflash2 K={k} BF16 Direct-SCAL greedy")
            },
            ..GenReport::default()
        };
        s.live
            .begin_request(prompt.len() as u64, &report.method, "");
        let start = Instant::now();
        if cancelled() {
            report.stopped_by_cancel = true;
            return Ok(report);
        }
        let mut lane = self.draft.fresh(s)?;
        let mut next = Vec::new();
        let mut hits = vec![0u64; k];
        let mut attempts = vec![0u64; k];
        while lane.pos < prompt.len() {
            if cancelled() {
                report.stopped_by_cancel = true;
                return Ok(report);
            }
            let (input, n) = prompt_block(prompt, lane.pos)?;
            let last = lane.pos + n == prompt.len();
            let r = s.step(&lane, &input)?;
            let anchor = r.tokens[n - 1];
            let committed = lane.pos + n;
            s.live.prefill_progress(committed as u64);
            if cancelled() {
                report.stopped_by_cancel = true;
                return Ok(report);
            }
            if k > 0
                && (!last
                    || (budget.remaining() > 1
                        && !eos(params, self.spec, anchor)
                        && width(k, committed) > 1))
            {
                next = self.draft.propose(s, &lane, &r, n, true, !last)?;
            }
            lane.advance(&input, n)?;
            if last && !budget.is_exhausted() {
                if cancelled() {
                    report.stopped_by_cancel = true;
                    return Ok(report);
                }
                report.generated_tokens.push(anchor);
                report.stopped_by_eos = eos(params, self.spec, anchor);
                budget.record_emitted(1);
                token(anchor)?;
            }
        }
        let first = Instant::now();
        report.ttft_ms = first.duration_since(start).as_secs_f64() * 1000.;
        report.prefill_tok_s = prompt.len() as f64 * 1000. / report.ttft_ms.max(1e-9);
        if !report.generated_tokens.is_empty() {
            s.live.first_token(Some(report.ttft_ms), 1);
        }
        while !budget.is_exhausted() && !report.stopped_by_eos {
            if cancelled() {
                report.stopped_by_cancel = true;
                break;
            }
            let max = width(k, lane.pos);
            let t = if adaptive && max > 1 {
                self.draft
                    .choose(s, lane.prev, budget.remaining().try_into()?)?
            } else {
                max
            };
            if t > max || !matches!(t, 1 | 2 | 4 | 8) {
                return Err("invalid scheduled verify width".into());
            }
            let anchor = *report.generated_tokens.last().ok_or("no verified anchor")?;
            if t == 1 {
                next.clear();
                next.push(anchor);
            }
            if next.first() != Some(&anchor)
                || next.len() < t
                || lane.pos + 1 != prompt.len() + report.generated_tokens.len()
            {
                return Err("invalid DFlash2 anchor or cursor".into());
            }
            let block = &next[..t];
            let r = s.step(&lane, block)?;
            if r.count == 0 || r.count > t || r.tokens[..r.count - 1] != block[1..r.count] {
                return Err("invalid DFlash2 verify prefix".into());
            }
            let mut n = 0;
            for &id in &r.tokens[..r.count] {
                if cancelled() {
                    report.stopped_by_cancel = true;
                    break;
                }
                report.generated_tokens.push(id);
                budget.record_emitted(1);
                n += 1;
                token(id)?;
                report.stopped_by_eos = eos(params, self.spec, id);
                if report.stopped_by_eos || budget.is_exhausted() {
                    break;
                }
            }
            if n == 0 {
                break;
            }
            report.launches += 1;
            report.drafted += (t - 1) as u64;
            report.draft_accepted += (n - 1) as u64;
            if t > 1 {
                for attempts in &mut attempts[..t - 1] {
                    *attempts += 1;
                }
                for v in &mut hits[..n - 1] {
                    *v += 1;
                }
            }
            s.live.step(n as u64, (t - 1) as u64, (n - 1) as u64);
            if report.stopped_by_cancel || report.stopped_by_eos || budget.is_exhausted() {
                break;
            }
            if cancelled() {
                report.stopped_by_cancel = true;
                break;
            }
            // Every emitted row will index the next request-local state.
            let proposed = if width(k, lane.pos + n) > 1 {
                self.draft.propose(s, &lane, &r, n, false, false)?
            } else {
                Vec::new()
            };
            lane.advance(block, n)?;
            next = proposed;
        }
        let steps = report.launches as f64;
        let count = report.generated_tokens.len().saturating_sub(1);
        if count as u64 != report.launches + report.draft_accepted {
            return Err("DFlash2 accounting drift".into());
        }
        if steps > 0. {
            report.decode_ms = first.elapsed().as_secs_f64() * 1000.;
            report.decode_tok_s = count as f64 * 1000. / report.decode_ms.max(1e-9);
            report.ms_per_step = report.decode_ms / steps;
            report.tokens_per_launch = count as f64 / steps;
        }
        report.accept_per_pos = hits
            .into_iter()
            .zip(attempts)
            .take_while(|&(_, count)| count > 0)
            .map(|(n, count)| n as f64 / count as f64)
            .collect();
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prompt_padding_and_terminal_replay_fit_the_plan() {
        for len in (1..=65).chain(4032..=4096) {
            let prompt: Vec<_> = (0..len as i32).collect();
            let mut cursor = 0;
            while cursor < len {
                let (b, n) = prompt_block(&prompt, cursor).unwrap();
                let remaining = len - cursor;
                assert_eq!(
                    b.len(),
                    if remaining > 16 {
                        32
                    } else {
                        remaining.next_power_of_two().clamp(2, 8)
                    }
                );
                assert!(n > 0 && (n == b.len() || n == remaining));
                assert!(cursor + b.len() <= 4096);
                assert_eq!(&b[..n], &prompt[cursor..cursor + n]);
                assert!(b[n..].iter().all(|v| *v == b[n - 1]));
                cursor += n;
            }
            assert_eq!(cursor, len);
        }
        assert!(prompt_block(&[], 0).is_err());
        assert!(prompt_block(&[0; 9], 1).is_err());
        assert!(prompt_block(&[0; 4097], 0).is_err());
        for k in [0, 1, 3, 7] {
            for p in 0..4096 {
                let w = width(k, p);
                assert!(p + w <= 4096);
                assert_eq!(w, if p + k >= 4096 { 1 } else { 1 + k });
            }
        }
    }
}

//! One committed stream. Proposal rows may run ahead of the cursor, but
//! only the exact accepted prefix can reach the callback or the PLE history.
use super::super::super::{decode::PickRejected, worker::Remote};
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
    // A 32-row tile and one remaining pass also beat a padded 64-row
    // tile. Beyond 40 rows that tail would take at least two passes.
    // The smallest plan with a drafter context pass covers two rows.
    let rows = match left {
        1..=2 => 2,
        3..=4 => 4,
        5..=16 => 8,
        17..=40 => 32,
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

// TODO(rusty-bends-overhaul): select the final real input row of a
// padded prompt, then only row zero of the plain replay continuation.
fn logits_row(logits: Span, t: usize, row: usize) -> Result<Span> {
    let bytes = 2 * VOCAB as u64;
    if !WIDTHS.contains(&(t as u64)) || row >= t || logits.bytes() != bytes * t as u64 {
        return Err("invalid Direct logits plane".into());
    }
    Ok(logits.subspan(row as u64 * bytes, bytes)?)
}

impl Reply {
    fn replace(&mut self, row: usize, id: i32) {
        self.repicked |= self.tokens[row] != id;
        self.tokens[row] = id;
    }

    // TODO(rusty-bends-overhaul): request exactly one choice per commit.
    // Row i+1 is valid only if the chosen token for row i matches its input.
    // Stop before reading another row on a mismatch, EOS, budget or cancel.
    fn verify(
        &mut self,
        block: &[i32],
        mut choose: impl FnMut(usize, i32) -> Result<Option<(i32, bool)>>,
    ) -> Result<usize> {
        if self.tokens.len() != block.len()
            || self.count == 0
            || self.count > block.len()
            || self.tokens[..self.count - 1] != block[1..self.count]
        {
            return Err("invalid DFlash2 verify prefix".into());
        }
        let mut n = 0;
        for i in 0..block.len() {
            let Some((id, stop)) = choose(i, self.tokens[i])? else {
                break;
            };
            self.replace(i, id);
            n += 1;
            if stop || block.get(n) != Some(&id) {
                break;
            }
        }
        self.count = n;
        Ok(n)
    }
}

impl Session<'_, '_> {
    fn pick(
        &mut self,
        remote: Option<&Remote>,
        predicted: i32,
        t: usize,
        odd: bool,
        row: usize,
    ) -> Result<i32> {
        let Some(host) = remote.filter(|r| r.needs_row()) else {
            return Ok(predicted);
        };
        self.lease.verify()?;
        let p = self
            .pairs
            .iter()
            .find(|p| p.plan.rows == t as u64)
            .ok_or("missing readout width")?;
        let logits = logits_row(p.bindings.tensor("logits", odd)?, t, row)?;
        let bytes = self.buf.read(self.s, logits)?;
        super::super::super::finite(&[&bytes])?;
        let scores: Vec<_> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect();
        let token = host
            .pick(predicted, &scores)?
            .ok_or_else(|| PickRejected("host rejected Direct row".into()))?;
        if !(0..VOCAB as i32).contains(&token) {
            return Err("bad host pick".into());
        }
        Ok(token)
    }
}

impl Resident<'_, '_> {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine::qwen4::direct) fn generate(
        &mut self,
        prompt: &[i32],
        params: &GenParams,
        k: usize,
        adaptive: bool,
        mut budget: SequenceBudget,
        remote: Option<&Remote>,
        mut taps: Option<&mut Taps>,
        mut cancelled: impl FnMut() -> bool,
        mut token: impl FnMut(i32) -> std::result::Result<(), String>,
    ) -> Result<GenReport> {
        let s = &mut self.session;
        let host = remote.is_some_and(Remote::needs_row);
        let mut report = GenReport {
            prompt_tokens: prompt.len(),
            method: if k == 0 {
                if host {
                    "K=0 BF16 Direct-SCAL host readout".into()
                } else {
                    "K=0 BF16 Direct-SCAL greedy".into()
                }
            } else {
                let mode = if host { "sampled" } else { "greedy" };
                let widths = if adaptive {
                    "1,3,7".to_owned()
                } else {
                    k.to_string()
                };
                format!("dflash2 K={widths} BF16 Direct-SCAL {mode}")
            },
            ..GenReport::default()
        };
        s.live
            .begin_request(prompt.len() as u64, &report.method, "");
        let start = Instant::now();
        if let Some(tap) = taps.as_deref_mut() {
            tap.begin(s, prompt.len(), params)?;
        }
        let progress = |n: usize| -> Result<bool> {
            Ok(if let Some(r) = remote {
                r.prompt_progress(n as u64, 0)?
            } else {
                false
            })
        };
        if cancelled() || progress(0)? {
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
            let mut r = s.step(&lane, &input)?;
            let committed = lane.pos + n;
            s.live.prefill_progress(committed as u64);
            if cancelled() || progress(committed)? {
                report.stopped_by_cancel = true;
                return Ok(report);
            }
            let anchor = if last && !budget.is_exhausted() {
                s.pick(remote, r.tokens[n - 1], input.len(), lane.odd, n - 1)?
            } else {
                r.tokens[n - 1]
            };
            r.replace(n - 1, anchor);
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
                if let Some(tap) = taps.as_deref_mut() {
                    tap.commit(s, start, 0, prompt.len(), 1)?;
                }
                if let Some(r) = remote {
                    report.stopped_by_cancel = r.block(&[anchor], 0, params.insight.as_ref())?;
                } else {
                    token(anchor)?;
                }
            }
        }
        let first = Instant::now();
        report.ttft_ms = first.duration_since(start).as_secs_f64() * 1000.;
        report.prefill_tok_s = prompt.len() as f64 * 1000. / report.ttft_ms.max(1e-9);
        if !report.generated_tokens.is_empty() {
            s.live.first_token(Some(report.ttft_ms), 1);
        }
        let prepare = |s: &mut Session<'_, '_>,
                       lane: &Lane,
                       next: &mut Vec<i32>,
                       report: &GenReport,
                       remaining: u64|
         -> Result<()> {
            let max = width(k, lane.pos);
            let t = if adaptive && max > 1 {
                self.draft.choose(s, lane.prev, remaining.try_into()?)?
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
            next.truncate(t);
            Ok(())
        };
        let mut ready = None;
        while !budget.is_exhausted() && !report.stopped_by_eos && !report.stopped_by_cancel {
            if cancelled() {
                report.stopped_by_cancel = true;
                break;
            }
            let mut r = match ready.take() {
                Some(verified) => verified,
                None => {
                    prepare(s, &lane, &mut next, &report, budget.remaining())?;
                    if let Some(host) = remote.filter(|_| next.len() > 1) {
                        host.preview(&next.iter().map(|&id| id as u32).collect::<Vec<_>>())?;
                    }
                    s.step(&lane, &next)?
                }
            };
            let block = next.as_slice();
            let t = block.len();
            let n = r.verify(block, |row, predicted| {
                if cancelled() {
                    report.stopped_by_cancel = true;
                    return Ok(None);
                }
                let id = s.pick(remote, predicted, t, lane.odd, row)?;
                report.generated_tokens.push(id);
                budget.record_emitted(1);
                if remote.is_none() {
                    token(id)?;
                }
                report.stopped_by_eos = eos(params, self.spec, id);
                Ok(Some((id, report.stopped_by_eos || budget.is_exhausted())))
            })?;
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
            let last = report.stopped_by_cancel || report.stopped_by_eos || budget.is_exhausted();
            let ids = &report.generated_tokens[report.generated_tokens.len() - n..];
            let drafted = (t - 1) as u64;
            let insight = params.insight.as_ref();
            let work = if let Some(tap) = taps.as_deref_mut() {
                tap.step(s, lane.pos, t, n, start, !last && remote.is_some())?
            } else {
                None
            };
            s.live.step(n as u64, drafted, (n - 1) as u64);
            let advance = |s: &mut Session<'_, '_>, lane: &mut Lane| -> Result<Vec<i32>> {
                let proposed = if width(k, lane.pos + n) > 1 {
                    self.draft.propose(s, lane, &r, n, false, false)?
                } else {
                    Vec::new()
                };
                lane.advance(block, n)?;
                Ok(proposed)
            };
            if let Some(pending) = work {
                let host = remote.ok_or("missing readout owner")?;
                let computed =
                    host.while_delivering(pending, ids, drafted, insight, |preview| {
                        let mut inputs = advance(s, &mut lane)?;
                        prepare(s, &lane, &mut inputs, &report, budget.remaining())?;
                        if inputs.len() > 1 {
                            // A dropped receiver means the parent stopped.
                            if preview
                                .send(inputs.iter().map(|&i| i as u32).collect())
                                .is_err()
                            {
                                return Ok(None);
                            }
                        }
                        let verified = s.step(&lane, &inputs)?;
                        Ok(Some((inputs, verified)))
                    })?;
                let Some((inputs, verified)) = computed.flatten() else {
                    report.stopped_by_cancel = true;
                    break;
                };
                next = inputs;
                ready = Some(verified);
            } else {
                if let Some(host) = remote {
                    report.stopped_by_cancel |= host.block(ids, drafted, insight)?;
                }
                if last || report.stopped_by_cancel {
                    break;
                }
                if cancelled() {
                    report.stopped_by_cancel = true;
                    break;
                }
                next = advance(s, &mut lane)?;
            }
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
    fn sampling_can_shorten_or_extend_the_greedy_prefix_without_extra_draws() -> Result<()> {
        for t in [1, 2, 4, 8] {
            let block = (0..t as i32).collect::<Vec<_>>();
            for greedy in 1..=t {
                let mut tokens = (1..=t as i32).collect::<Vec<_>>();
                tokens[greedy - 1] = 400;
                for accepted in 1..=t {
                    for limit in 1..=t {
                        let mut reply = Reply {
                            tokens: tokens.clone(),
                            count: greedy,
                            repicked: false,
                        };
                        let mut picks = Vec::new();
                        let n = reply.verify(&block, |row, predicted| {
                            assert_eq!(row, picks.len());
                            assert_eq!(predicted, tokens[row]);
                            let id = if row + 1 == accepted {
                                500
                            } else {
                                block[row + 1]
                            };
                            picks.push(id);
                            Ok(Some((id, row + 1 == limit)))
                        })?;
                        assert_eq!(n, accepted.min(limit));
                        assert_eq!(reply.count, n);
                        assert_eq!(reply.tokens[..n], picks);
                        assert_eq!(reply.repicked, picks != tokens[..n]);
                        assert_eq!(reply.tokens[..n - 1], block[1..n]);
                        assert_eq!(reply.tokens[n..], tokens[n..]);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn cancelled_or_invalid_target_never_consumes_the_next_pick() -> Result<()> {
        let mut reply = Reply {
            tokens: vec![20, 30, 40, 50],
            count: 4,
            repicked: false,
        };
        let block = [10, 20, 30, 40];
        assert!(reply.verify(&block[..3], |_, _| unreachable!()).is_err());
        assert!(reply
            .verify(&[10, 20, 31, 40], |_, _| unreachable!())
            .is_err());
        let n = reply.verify(&block, |row, id| match row {
            0 => Ok(Some((id, false))),
            1 => Ok(None),
            _ => unreachable!(),
        })?;
        assert_eq!(n, 1);
        assert!(!reply.repicked);
        Ok(())
    }

    #[test]
    fn logit_rows_end_at_the_last_real_token() -> Result<()> {
        let h = Arena::hbm(0x1001_6000_0000_0000, 2 * VOCAB as u64 * 64)?.backing();
        for t in WIDTHS {
            let bytes = 2 * VOCAB as u64;
            let logits = h.subspan(0, bytes * t)?;
            for row in 0..t as usize {
                let slice = logits_row(logits, t as usize, row)?;
                assert_eq!(slice.address(), h.address() + bytes * row as u64);
                assert_eq!(slice.bytes(), bytes);
            }
            assert!(logits_row(logits, t as usize, t as usize).is_err());
            assert!(logits_row(logits, t as usize, usize::MAX).is_err());
        }
        assert!(logits_row(h, 2, 0).is_err());
        Ok(())
    }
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
                    if remaining > 40 {
                        64
                    } else if remaining > 16 {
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

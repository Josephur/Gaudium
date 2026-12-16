//! One committed stream. Proposal rows may run ahead of the cursor, but
//! only the exact accepted prefix can reach the callback or the PLE history.
use super::super::super::{decode::PickRejected, worker::Remote};
use super::*;
use crate::{
    core::budget::SequenceBudget,
    engine::{GenParams, GenReport},
};

use std::sync::mpsc::{channel, Sender};

// TODO(rusty-bends-overhaul): only the compute owner touches the DAG.
// The reader publishes its pending block first and waits for the parent's
// acknowledgment before sending a new preview. At most one drained result
// can be discarded, and no reader outlives the step or its staging buffer.
fn while_delivering<T>(
    deliver: impl FnOnce() -> std::result::Result<bool, String> + Send,
    preview: impl FnOnce(&[u32]) -> std::io::Result<()> + Send,
    compute: impl FnOnce(&Sender<Vec<u32>>) -> Result<T>,
) -> Result<Option<T>> {
    std::thread::scope(|scope| {
        let (send, receive) = channel::<Vec<u32>>();
        let reader = std::thread::Builder::new()
            .name("direct-probes".into())
            .spawn_scoped(scope, move || -> std::result::Result<bool, String> {
                if deliver()? {
                    return Ok(true);
                }
                if let Ok(ids) = receive.recv() {
                    preview(&ids).map_err(|e| e.to_string())?;
                }
                Ok(false)
            })?;
        // Unblock a waiting reader on K=0 and also when the drafter
        // fails. Always join before propagating either error.
        let result = compute(&send);
        drop(send);
        let stop = reader
            .join()
            .map_err(|_| "Direct readout thread panicked")??;
        let result = result?;
        Ok((!stop).then_some(result))
    })
}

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

// TODO(rusty-bends-overhaul): select the final real input row of a
// padded prompt, then only row zero of the plain replay continuation.
fn logits_row(logits: Span, t: usize, row: usize) -> Result<Span> {
    let bytes = 2 * VOCAB as u64;
    if !WIDTHS.contains(&(t as u64)) || row >= t || logits.bytes() != bytes * t as u64 {
        return Err("invalid Direct logits plane".into());
    }
    Ok(logits.subspan(row as u64 * bytes, bytes)?)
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
        let mut report = GenReport {
            prompt_tokens: prompt.len(),
            method: if k == 0 {
                if remote.is_some_and(Remote::needs_row) {
                    "K=0 BF16 Direct-SCAL host readout".into()
                } else {
                    "K=0 BF16 Direct-SCAL greedy".into()
                }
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
            let r = s.step(&lane, &input)?;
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
            let r = match ready.take() {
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
            if r.count == 0 || r.count > t || r.tokens[..r.count - 1] != block[1..r.count] {
                return Err("invalid DFlash2 verify prefix".into());
            }
            let mut n = 0;
            for &id in &r.tokens[..r.count] {
                if cancelled() {
                    report.stopped_by_cancel = true;
                    break;
                }
                let id = if t == 1 {
                    s.pick(remote, id, t, lane.odd, 0)?
                } else {
                    id
                };
                report.generated_tokens.push(id);
                budget.record_emitted(1);
                n += 1;
                if remote.is_none() {
                    token(id)?;
                }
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
                let computed = while_delivering(
                    move || {
                        pending.finish()?;
                        host.block(ids, drafted, insight).map_err(|e| e.to_string())
                    },
                    |inputs| host.preview(inputs),
                    |preview| {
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
                    },
                )?;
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
    fn overlap_orders_the_ack_and_preview_and_drains_before_the_next_block() -> Result<()> {
        use std::sync::{
            atomic::{AtomicUsize, Ordering::SeqCst},
            Barrier,
        };
        let phase = AtomicUsize::new(0);
        let ready = Barrier::new(2);
        let result = while_delivering(
            || {
                ready.wait();
                assert_eq!(phase.swap(2, SeqCst), 1);
                Ok(false)
            },
            |inputs| {
                assert_eq!(inputs, [10, 11]);
                assert_eq!(phase.swap(3, SeqCst), 2);
                Ok(())
            },
            |tx| {
                tx.send(vec![10, 11])?;
                assert_eq!(phase.swap(1, SeqCst), 0);
                ready.wait();
                Ok(42)
            },
        )?;
        assert_eq!(phase.load(SeqCst), 3);
        assert_eq!(result, Some(42));
        Ok(())
    }

    #[test]
    fn cancellation_discards_the_successor_and_suppresses_its_preview() -> Result<()> {
        use std::sync::Barrier;
        let queued = Barrier::new(2);
        let result = while_delivering(
            || {
                queued.wait();
                Ok(true)
            },
            |_| panic!("unacknowledged preview"),
            |tx| {
                tx.send(vec![8, 9])?;
                queued.wait();
                Ok(123)
            },
        )?;
        assert_eq!(result, None);
        Ok(())
    }

    #[test]
    fn reader_and_compute_failures_propagate_even_at_cancel_or_no_preview() {
        let unwritten = |_: &[u32]| panic!("no preview on K=0");
        assert_eq!(
            while_delivering(|| Ok(false), unwritten, |_| Ok(8)).unwrap(),
            Some(8)
        );
        for stop in [false, true] {
            let err = while_delivering::<()>(|| Ok(stop), unwritten, |_| Err("compute".into()))
                .unwrap_err();
            assert_eq!(err.to_string(), "compute");
        }
        let err = while_delivering(|| Err("probe".into()), unwritten, |_| Ok(42)).unwrap_err();
        assert_eq!(err.to_string(), "probe");
        let err = while_delivering(
            || Ok(false),
            |_| Err(std::io::Error::other("preview")),
            |tx| {
                tx.send(vec![1, 2])?;
                Ok(1)
            },
        )
        .unwrap_err();
        assert_eq!(err.to_string(), "preview");
    }

    #[test]
    fn logit_rows_end_at_the_last_real_token() -> Result<()> {
        let h = Arena::hbm(0x1001_6000_0000_0000, 2 * VOCAB as u64 * 32)?.backing();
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

//! Enqueue-ahead `K = 0` decode: a child module of `engine::qwen3`.
//!
//! The plain `K = 0` loop is a host round trip per token: write the token and the cursor, launch,
//! wait, read the token back. Between two steps the card waits for the host: about 0.49 ms of a
//! 15.3 ms sampled step of the 64-layer hybrid model and 0.55 ms of a 7.9 ms step of the routed
//! MoE model, against 0.2 ms here (`docs/measurements/step-ahead`).
//!
//! Here the next step is enqueued while the current one runs, with the same step recipes: only
//! the bindings alternate. A step of parity `p` reads its token from buffer `tok[p]` and writes
//! the token it picks (the argmax, or the on-card sampler's draw) to `tok[1 - p]`, which is the
//! buffer the next step (parity `1 - p`) reads its token from, so the token never visits the
//! host on its way into the next step. The cursor is a host-known sequence: step `n` reads
//! `cur[p]`, written by the host after step `n - 2` (the last user of that buffer) has been
//! collected and before step `n` is enqueued. The host reads step `n`'s token from `tok[1 - p]`
//! after it completes; step `n + 2`, the next writer of that buffer, is enqueued only after that
//! read.
//!
//! The recipes, their graphs and every value they compute are those of the plain loop: the
//! stream is the plain loop's stream by construction. The on-card sampler's noise is a function
//! of the request's seed, the token's sequence index (the cursor) and the token id, so a sampled
//! step draws what it draws in the plain loop.
//!
//! A launch the runtime accepted runs to its end, so a step enqueued behind the one that yields
//! the end of the answer is waited for and its token dropped: about one step. A sampled or MoE
//! request therefore decodes one step at a time until it has produced its hold of tokens
//! (`--k0-hold`): an answer shorter than that ends as it does in the plain loop, with nothing
//! queued behind its last step. Greedy requests of the dense models enqueue ahead from their
//! first step, as they did before the hold existed.
//!
//! Which requests take this loop, and when it may enqueue a step, is decided in
//! `verified/step_ahead.bend`; everything else keeps the plain loop (the host has a turn between
//! steps there).

use super::*;
use crate::synapse::device::DeviceEvent;
use crate::synapse::ffi::SynapseError;

pub(super) struct PipeOut {
    pub steps: usize,
    pub decode_ms: f64,
    pub eos: bool,
    pub cancel: bool,
}

/// What the engine and a request say about the loop: the engine's switch, whether the request
/// samples and whether the on-card sampler serves it, and the three ways the host has a turn
/// (teacher forcing, a request for the plain loop, `sample_check`), with the fourth the engine
/// adds: the slot tier of a routed MoE trunk, whose steps wait for the host at their gates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Facts {
    pub switch: bool,
    pub sampled: bool,
    pub card_sampler: bool,
    pub forced: bool,
    pub plain: bool,
    pub recheck: bool,
    pub gates: bool,
}

/// May a request with these facts decode enqueue-ahead (`step_ahead_allowed`)?
pub(super) fn allowed(f: Facts) -> bool {
    crate::verified::step_ahead_allowed(
        f.switch,
        crate::verified::step_card_feeds(f.sampled, f.card_sampler),
        crate::verified::step_host_turn(f.forced, f.plain, f.recheck, f.gates),
    )
}

/// Can this request decode enqueue-ahead? `samp_on`: the on-card sampler serves it.
pub(super) fn usable(eng: &Qwen3Engine, params: &Qwen3GenParams, samp_on: bool) -> bool {
    allowed(Facts {
        switch: eng.step_k0_pipeline,
        sampled: params.temperature > 0.0,
        card_sampler: samp_on,
        forced: params.force_tokens.is_some(),
        plain: params.k0_plain,
        recheck: params.sample_check,
        gates: eng.moe_slots.is_some(),
    })
}

/// Tokens a request produces before a step is enqueued behind another. The hold (`configured`)
/// is for the requests that had no step to wait for at their end before they took this loop:
/// the on-card sampler's and a MoE model's. Greedy requests of the dense models enqueue ahead
/// from their first step, as they did before the hold existed.
pub(super) fn hold(samp_on: bool, moe: bool, configured: u64) -> u64 {
    if samp_on || moe {
        configured
    } else {
        0
    }
}

/// Drains all streams after an error; if synchronization fails, marks the device undrained and
/// abandons pinned rings, staging buffers, and in-flight step events so `Drop` skips freeing them.
fn drain_or_preserve(
    eng: &mut Qwen3Engine,
    events: &mut [DeviceEvent; 2],
) -> Result<(), SynapseError> {
    let res = eng.dev.sync_all();
    if res.is_err() || eng.dev.is_undrained() {
        eng.preserve_resources_for_teardown();
        for ev in events {
            ev.leak_for_device_teardown();
        }
    }
    res
}

/// Decodes from `first_tok` (the prefill's token, at sequence index `prompt_len`) until the
/// budget, an EOS or a cancel. `gdn_parity` = the parity holding the prompt's DeltaNet state.
/// `samp_on`: the steps are the on-card sampler's.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode(
    eng: &mut Qwen3Engine,
    prompt_len: usize,
    params: &Qwen3GenParams,
    budget: &mut SequenceBudget,
    is_eos: &impl Fn(i32) -> bool,
    is_cancelled: &impl Fn() -> bool,
    on_token: &mut impl FnMut(i32),
    generated: &mut Vec<i32>,
    gdn_parity: usize,
    first_tok: i32,
    samp_on: bool,
) -> Result<PipeOut, String> {
    if eng.dev.is_undrained() || eng.stage_io.len() < 68 {
        return Err("k0 pipeline: device or staging buffer unavailable after an unconfirmed drain".into());
    }
    let t0 = Instant::now();
    let tok_addr = [eng.step_ids, eng.step_tokens];
    let cur_addr = [eng.step_cursor, eng.step_cursor_b];
    let mk = |eng: &Qwen3Engine| {
        eng.dev
            .create_event(false)
            .map_err(|e| format!("create step event: {e}"))
    };
    let mut events = [mk(eng)?, mk(eng)?];
    let mut p = gdn_parity;
    // the first step's token and cursor
    {
        let buf = eng.stage_io.as_mut_slice();
        buf[0..4].copy_from_slice(&first_tok.to_le_bytes());
        buf[64..68].copy_from_slice(&(prompt_len as i32).to_le_bytes());
        eng.dev
            .copy_h2d_pinned_batch_sync(&eng.stage_io, &[(0, 4, tok_addr[p]), (64, 4, cur_addr[p])])
            .map_err(|e| format!("write first step inputs H2D: {e}"))?;
    }

    let mut out = PipeOut {
        steps: 0,
        decode_ms: 0.0,
        eos: false,
        cancel: false,
    };
    if lp_rt::wanted(params) {
        lp_rt::loop_fits(eng, 1)?;
    }
    let mut launched = 0usize;
    let mut flights: std::collections::VecDeque<(usize, ins_rt::Launch)> = std::collections::VecDeque::new();
    // May one more step be enqueued, with `remaining` tokens left in the budget?
    let hold = hold(samp_on, eng.spec.is_moe(), eng.step_k0_hold);
    let may_launch = |in_flight: usize, remaining: u64, collected: usize| {
        crate::verified::step_ahead_may_launch(
            in_flight as u64,
            remaining,
            collected as u64,
            hold,
            tok_addr.len() as u64,
        )
    };
    // From here on a launch may be queued: every error or unwind drains the device first.
    let loop_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), String> {
        macro_rules! tryd {
            ($e:expr) => {
                match $e {
                    Ok(v) => v,
                    Err(e) => {
                        if let Err(se) = drain_or_preserve(eng, &mut events) {
                            return Err(format!("{e}; stream drain failed ({se})"));
                        }
                        return Err(e);
                    }
                }
            };
        }
        loop {
            // (a cancel is seen whenever the queue has room for a step, whatever the budget)
            while may_launch(flights.len(), u64::MAX, out.steps) {
                if is_cancelled() {
                    out.cancel = true;
                    break;
                }
                // every launch in flight yields one token
                if !may_launch(flights.len(), budget.remaining(), out.steps) {
                    break;
                }
                if !tryd!(prof_rt::before_launch(eng, launched as u64, flights.len())) {
                    break;
                }
                let cursor_val = (prompt_len + launched) as u64;
                let nch = (cursor_val + 1).div_ceil(KV_CHUNK).clamp(1, eng.max_chunks);
                if samp_on {
                    tryd!(samp_rt::ensure_step(eng, nch));
                } else {
                    tryd!(eng.ensure_step_recipe(nch));
                }
                if launched > 0 {
                    // the last step that read this buffer (two launches back) has been collected
                    tryd!(eng.write_i32_scalar(cur_addr[p], cursor_val as i32));
                }
                eng.live.launch_begin_with(nch, || {
                    qwen3_traffic::decode_step(&eng.spec, eng.max_ctx, nch)
                });
                let tl = if samp_on {
                    // the on-card sampler's steps write the tapped tensors and are not reported
                    ins_rt::stray(eng);
                    tryd!(samp_rt::launch_step_ahead(eng, nch, p)
                        .map_err(|e| format!("decode step {launched} (cursor={cursor_val}): {e}")));
                    ins_rt::Launch::default()
                } else {
                    // [taps] counted before it is submitted; the second pair of four writes the
                    // tapped tensors' other two buffers
                    let tl = ins_rt::launch(eng, true, p);
                    let table = if tl.second { &eng.step_fb_launches_b } else { &eng.step_fb_launches };
                    tryd!(eng.step_recipes[&nch]
                        .launch_prepared(&eng.dev, &table[&nch][p])
                        .map_err(|e| format!("launch decode step {launched} (cursor={cursor_val}): {e}")));
                    tl
                };
                eng.live.launch_submitted();
                if lp_rt::wanted(params) {
                    // the step's logits row, before the step queued behind it overwrites it
                    let (logits, bytes) = (eng.step_logits, eng.step_logits_bytes);
                    tryd!(lp_rt::enqueue_rows(eng, logits, bytes, 1, p));
                }
                tryd!(events[p]
                    .record_compute(&eng.dev)
                    .map_err(|e| format!("record step event: {e}")));
                flights.push_back((p, tl));
                p ^= 1;
                launched += 1;
            }
            let Some((fp, tl)) = flights.pop_front() else {
                break;
            };
            if out.cancel {
                flights.push_front((fp, tl));
                break;
            }
            tryd!(events[fp]
                .synchronize()
                .map_err(|e| format!("wait decode step {}: {e}", out.steps)));
            let tok = tryd!(eng.read_i32_scalar(tok_addr[1 - fp]));
            let lp = tryd!(lp_rt::slot_entries(eng, fp, 1, &[tok], params)).pop();
            // step taps: this step's row (the on-card sampler's steps are not reported)
            if !samp_on {
                let (cursor, tok_in) = ((prompt_len + out.steps) as u64, *generated.last().unwrap_or(&first_tok));
                let top1 = lp.as_ref().map_or(f32::NAN, |e| e.logprob as f32);
                tryd!(ins_rt::step(eng, ins_rt::Path::K0, tl, 1, &[0], cursor, 1, &[tok_in], &[tok], &[top1]));
            }
            out.steps += 1;
            budget.record_emitted(1);
            generated.push(tok);
            eng.live.step(1, 0, 0);
            lp_rt::push(params, lp);
            on_token(tok);
            if params.stop_on_eos && is_eos(tok) {
                out.eos = true;
                break;
            }
            if budget.remaining() == 0 {
                break;
            }
        }
        Ok(())
    }));
    match loop_res {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return Err(e),
        Err(panic) => {
            let _ = drain_or_preserve(eng, &mut events);
            std::panic::resume_unwind(panic);
        }
    }
    // Decode time ends with the last token; a step enqueued ahead of an EOS / cancel still runs
    // on the card: wait for it and drop its token.
    out.decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if !flights.is_empty() {
        let sync_res = unsafe { eng.dev.sync_stream(eng.dev.compute_stream()) };
        if sync_res.is_err() || eng.dev.is_undrained() {
            eng.preserve_resources_for_teardown();
            for ev in &mut events {
                ev.leak_for_device_teardown();
            }
            return Err(match sync_res {
                Err(e) => format!("drain decode steps: {e}"),
                Ok(()) => "drain decode steps: device drainage unconfirmed".into(),
            });
        }
    }
    prof_rt::end_request(eng, launched as u64)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::step_opts::{StepOpts, DEFAULT_K0_HOLD};

    const GREEDY: Facts = Facts {
        switch: true,
        sampled: false,
        card_sampler: false,
        forced: false,
        plain: false,
        recheck: false,
        gates: false,
    };

    #[test]
    fn card_picked_requests_take_the_loop_and_a_host_turn_keeps_a_request_off_it() {
        let sampled = Facts {
            sampled: true,
            card_sampler: true,
            ..GREEDY
        };
        assert!(allowed(GREEDY));
        assert!(allowed(sampled), "the on-card sampler picks the token on the card");
        // a sampled request the host samples for has its token picked on the host
        assert!(!allowed(Facts {
            card_sampler: false,
            ..sampled
        }));
        for base in [GREEDY, sampled] {
            assert!(!allowed(Facts { switch: false, ..base }));
            assert!(!allowed(Facts { forced: true, ..base }));
            assert!(!allowed(Facts { plain: true, ..base }));
            assert!(!allowed(Facts { recheck: true, ..base }));
            assert!(!allowed(Facts { gates: true, ..base }));
        }
    }

    #[test]
    fn the_hold_is_for_sampled_and_moe_requests() {
        assert_eq!(StepOpts::default().k0_hold, DEFAULT_K0_HOLD);
        assert_eq!(DEFAULT_K0_HOLD, 64);
        // greedy, dense: from the first step, whatever is configured
        assert_eq!(hold(false, false, 64), 0);
        assert_eq!(hold(true, false, 64), 64);
        assert_eq!(hold(false, true, 64), 64);
        assert_eq!(hold(true, true, 7), 7);
    }

    /// The loop's launches and collections for an answer that ends with its `eos_at`-th token
    /// (or at its budget of tokens), in the loop's order: every step it may enqueue, then the
    /// oldest step's token. Returns (tokens handed on, steps launched, most steps in flight).
    fn run(hold: u64, budget: u64, eos_at: Option<u64>) -> (u64, u64, u64) {
        let (mut launched, mut collected, mut in_flight, mut most) = (0u64, 0u64, 0u64, 0u64);
        loop {
            while crate::verified::step_ahead_may_launch(in_flight, budget - collected, collected, hold, 2) {
                in_flight += 1;
                launched += 1;
                most = most.max(in_flight);
            }
            if in_flight == 0 {
                break;
            }
            in_flight -= 1;
            collected += 1;
            if eos_at == Some(collected) || collected == budget {
                break;
            }
        }
        (collected, launched, most)
    }

    #[test]
    fn an_answer_inside_the_hold_ends_with_nothing_queued_behind_it() {
        // no hold: one step is in flight behind the one that ends the answer
        assert_eq!(run(0, 1000, Some(10)), (10, 11, 2));
        // inside the hold: one step at a time, none to wait for at the end
        assert_eq!(run(64, 1000, Some(1)), (1, 1, 1));
        assert_eq!(run(64, 1000, Some(10)), (10, 10, 1));
        assert_eq!(run(64, 1000, Some(64)), (64, 64, 1));
        // past it: two in flight, and one to wait for
        assert_eq!(run(64, 1000, Some(65)), (65, 66, 2));
        assert_eq!(run(64, 1000, Some(300)), (300, 301, 2));
    }

    #[test]
    fn no_step_is_launched_past_the_budget_or_the_buffers() {
        for hold in [0, 1, 2, 5, 64] {
            for budget in 1..=80u64 {
                // an answer that runs to its budget launches exactly its tokens
                let (collected, launched, most) = run(hold, budget, None);
                assert_eq!((collected, launched), (budget, budget), "hold {hold}, budget {budget}");
                assert!(most <= 2);
                for eos_at in 1..=budget {
                    let (collected, launched, most) = run(hold, budget, Some(eos_at));
                    assert_eq!(collected, eos_at);
                    assert!(launched <= budget && launched - collected <= 1 && most <= 2);
                    if eos_at <= hold {
                        assert_eq!(launched, collected, "hold {hold}, budget {budget}, eos {eos_at}");
                    }
                }
            }
        }
    }
}

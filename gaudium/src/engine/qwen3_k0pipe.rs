//! Enqueue-ahead greedy `K = 0` decode: a child module of `engine::qwen3`.
//!
//! The plain `K = 0` loop is a host round trip per token: write the token and the cursor, launch,
//! wait, read the token back. Measured on the 64-layer hybrid model (device trace, FP8 weights),
//! that leaves the card idle for about 0.6 ms of every 15.7 ms step.
//!
//! Here the next step is enqueued while the current one runs, with the same step recipes: only
//! the bindings alternate. A step of parity `p` reads its token from buffer `tok[p]` and writes
//! its argmax to `tok[1 - p]`, which is the buffer the next step (parity `1 - p`) reads its
//! token from, so the token never visits the host on its way into the next step. The cursor is a
//! host-known sequence: step `n` reads `cur[p]`, written by the host after step `n - 2` (the
//! last user of that buffer) has been collected and before step `n` is enqueued. The host reads
//! step `n`'s token from `tok[1 - p]` after it completes; step `n + 2`, the next writer of that
//! buffer, is enqueued only after that read.
//!
//! The recipes, their graphs and every value they compute are those of the plain loop: the
//! stream is the plain loop's stream by construction.
//!
//! Used for greedy requests of the dense models without teacher forcing; everything else keeps
//! the plain loop (the host is needed between steps there).

use super::*;
use crate::synapse::device::DeviceEvent;
use crate::synapse::ffi::SynapseError;

pub(super) struct PipeOut {
    pub steps: usize,
    pub decode_ms: f64,
    pub eos: bool,
    pub cancel: bool,
}

/// Can this request decode enqueue-ahead?
pub(super) fn usable(eng: &Qwen3Engine, params: &Qwen3GenParams) -> bool {
    params.temperature <= 0.0
        && !params.k0_plain
        && params.force_tokens.is_none()
        && !eng.spec.is_moe()
        && eng.step_k0_pipeline
        && !eng.step_fb_launches.is_empty()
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
            while flights.len() < 2 {
                if is_cancelled() {
                    out.cancel = true;
                    break;
                }
                // every launch in flight yields one token
                if budget.remaining() <= flights.len() as u64 {
                    break;
                }
                if !tryd!(prof_rt::before_launch(eng, launched as u64, flights.len())) {
                    break;
                }
                let cursor_val = (prompt_len + launched) as u64;
                let nch = (cursor_val + 1).div_ceil(KV_CHUNK).clamp(1, eng.max_chunks);
                tryd!(eng.ensure_step_recipe(nch));
                if launched > 0 {
                    // the last step that read this buffer (two launches back) has been collected
                    tryd!(eng.write_i32_scalar(cur_addr[p], cursor_val as i32));
                }
                eng.live.launch_begin_with(nch, || {
                    qwen3_traffic::decode_step(&eng.spec, eng.max_ctx, nch)
                });
                // [taps] counted before it is submitted; the second pair of four writes the tapped
                // tensors' other two buffers
                let tl = ins_rt::launch(eng, true, p);
                let table = if tl.second { &eng.step_fb_launches_b } else { &eng.step_fb_launches };
                tryd!(eng.step_recipes[&nch]
                    .launch_prepared(&eng.dev, &table[&nch][p])
                    .map_err(|e| format!("launch decode step {launched} (cursor={cursor_val}): {e}")));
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
            // step taps: this step's row
            {
                let (cursor, tok_in) = ((prompt_len + out.steps) as u64, *generated.last().unwrap_or(&first_tok));
                let top1 = lp.as_ref().map_or(f32::NAN, |e| e.logprob as f32);
                tryd!(ins_rt::step(eng, ins_rt::Path::K0, tl, 1, 1, cursor, &[tok_in], &[tok], &[top1]));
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

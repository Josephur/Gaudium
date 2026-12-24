//! `--ik2-direct-batch`: standalone Direct Inkling 2 generation from JSONL requests, one lane,
//! greedy. The prompt is read in prompt tiles; `--step-prompt` runs it through the decode step one
//! position at a time instead (a check of the step against a reference). `--draft` writes with the
//! checkpoint's block drafter, `--draft-check` every request without it and then with it, and fails
//! unless both write the same tokens; `--draft-k` names the draft counts a step may take.

use super::draft;
use super::runtime::{checkpoint, describe, experts, weights, Engine, Options};
use crate::engine::fp8_graph::WeightPrecision;
use crate::engine::direct_owner::command::{prompt, Replies};
use crate::engine::{qwen3::samp_rt::dev_params, GenReport};
use crate::live_profile::{during, Phase};
use crate::logprobs::row_logprobs_u16;
use std::io::BufRead;
use std::path::PathBuf;
use std::time::Instant;

pub fn run_cli(args: &[String]) -> Result<(), String> {
    crate::signals::run_direct_command(|| run(args))
}

fn run(args: &[String]) -> Result<(), String> {
    let (mut model, mut kernels, mut h6, mut prompts, mut out) = (None, None, None, None, None);
    let (mut max_new, mut max_ctx, mut hbm_gib, mut verbose, mut plan_only) = (64u64, 4096u64, None, false, false);
    let (mut step_prompt, mut drafting, mut draft_check) = (false, false, false);
    let mut counts = draft::COUNTS.to_vec();
    let mut precision = WeightPrecision::Auto;
    let mut score_last = 0u64;
    let (mut profile, mut profile_at) = (None, None);
    let mut dump = crate::engine::inkling2::dump_dir_from_env();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let mut value = || {
            i += 1;
            args.get(i).cloned().ok_or_else(|| format!("missing value for {flag}"))
        };
        let number = |v: String| v.parse::<u64>().map_err(|e| format!("{flag}: {e}"));
        match flag {
            "--model" => model = Some(PathBuf::from(value()?)),
            "--kernels" => kernels = Some(PathBuf::from(value()?)),
            "--h6" => h6 = Some(PathBuf::from(value()?)),
            "--prompts" => prompts = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--precision" => {
                let v = value()?;
                precision = WeightPrecision::parse(&v).ok_or_else(|| format!("invalid --precision '{v}' (auto, bf16, hybrid-moe-fp8)"))?;
            }
            "--max-new" => max_new = number(value()?)?,
            "--max-ctx" => max_ctx = number(value()?)?,
            "--hbm-gib" => hbm_gib = Some(number(value()?)?),
            "--dump" => dump = Some(PathBuf::from(value()?)),
            "--profile" => profile = Some(PathBuf::from(value()?)),
            "--profile-at" => profile_at = Some(number(value()?)?),
            "--verbose" | "-v" => verbose = true,
            "--plan-only" => plan_only = true,
            "--step-prompt" => step_prompt = true,
            "--draft" => drafting = true,
            "--draft-k" => counts = value()?.split(',').map(|v| number(v.into())).collect::<Result<_, _>>()?,
            "--draft-check" => (drafting, draft_check) = (true, true),
            "--score-last" => score_last = number(value()?)?,
            _ => return Err(format!("unknown --ik2-direct-batch option: {flag}")),
        }
        i += 1;
    }
    let o = Options {
        model_dir: model.ok_or("--ik2-direct-batch requires --model <dir>")?,
        kernels_dir: kernels.ok_or("--ik2-direct-batch requires --kernels <dir>")?,
        h6: h6.ok_or("--ik2-direct-batch requires --h6 <file>")?,
        precision,
        max_ctx,
        hbm_budget: match hbm_gib {
            Some(n) => n.checked_mul(1 << 30).ok_or("--hbm-gib overflows")?,
            None => crate::engine::direct_hbm::limit().map_err(|e| format!("{e}; --hbm-gib <n> plans without it"))?,
        },
        draft: drafting,
        lanes: 1,
        keep: Default::default(),
        probes: None,
        nic: false,
        images: None,
        verbose,
        parent: None,
        steer: None,
    };
    let tokenizer = crate::tokenizer::Tokenizer::from_model_dir(&o.model_dir).ok();
    // Everything is checked before the card: the requests, the model, the plan.
    let m = describe(&o)?;
    if plan_only {
        // No device: the plan, and every weight packed as the load would upload it.
        let p = &m.plan;
        eprintln!(
            "[ik2-direct] plan at {} positions: serving {} bytes (weights {}, K/V {}, rings {}, activations {}, prompt scratch {} at {}-row tiles, code {})",
            p.max_ctx, p.serving_bytes()?, p.weights, p.kv, p.rings, p.acts, p.scratch, p.tile, p.code
        );
        let t = Instant::now();
        let store = checkpoint(&o.model_dir)?;
        let source = crate::engine::inkling2::packer::StSource::new(&store);
        let mut w = weights(&o.model_dir, &source, &m, &mut |_, _, _| Ok(()))?;
        for layer in 0..m.d.n_layers {
            w.expert(&experts(&source, &m, layer)?.1);
        }
        eprintln!(
            "[ik2-direct] packed {} weights, {} bytes, {} stored as [K, N], in {:.1} s; every size matches the plan",
            w.count,
            w.bytes,
            w.transposed,
            t.elapsed().as_secs_f64()
        );
        return Ok(());
    }
    if let Some(pos) = profile_at.filter(|&p| p >= max_ctx) {
        return Err(format!("--profile-at {pos} is past the context of {max_ctx}"));
    }
    let mut reqs = Vec::new();
    match &prompts {
        Some(p) => {
            let f = std::fs::File::open(p).map_err(|e| format!("open {}: {e}", p.display()))?;
            for (idx, line) in std::io::BufReader::new(f).lines().enumerate() {
                let line = line.map_err(|e| e.to_string())?;
                if !line.trim().is_empty() {
                    reqs.push(prompt(&line, idx, max_new, m.spec.vocab, max_ctx, tokenizer.as_ref())?);
                }
            }
        }
        None => return Err("--ik2-direct-batch requires --prompts <file> (JSONL with prompt_ids or prompt)".into()),
    }
    let mut forced: Vec<Vec<i32>> = Vec::new();
    for (id, ids, n) in &mut reqs {
        // Scoring moves the end of the prompt into the reply, token for token.
        // TODO(rusty-bends-overhaul): prompt + forced == the request's ids, and the prompt keeps
        // at least one token.
        if score_last >= ids.len() as u64 {
            return Err(format!("{id}: --score-last {score_last} leaves nothing of {} prompt tokens", ids.len()));
        }
        forced.push(ids.split_off(ids.len() - score_last as usize));
        if score_last > 0 {
            *n = score_last;
        }
        if ids.len() as u64 + *n > max_ctx {
            return Err(format!("{id}: {} prompt tokens and {n} new exceed the context of {max_ctx}", ids.len()));
        }
    }
    let p = &m.plan;
    eprintln!(
        "[ik2-direct] {} requests; plan at {} positions: serving {} bytes (weights {}, K/V {}, rings {}, activations {}, prompt scratch {} at {}-row tiles, code {})",
        reqs.len(),
        p.max_ctx,
        p.serving_bytes()?,
        p.weights,
        p.kv,
        p.rings,
        p.acts,
        p.scratch,
        p.tile,
        p.code
    );
    let mut e = Engine::open(&o, m, &Default::default())?;
    let mut replies = Replies::new(1, None, out.as_deref())?;
    // Every request with the way it is written: with `--draft-check` both.
    let ways: &[bool] = if draft_check { &[false, true] } else { &[drafting] };
    let (mut undrafted, mut differ): (Vec<i32>, Vec<String>) = (Vec::new(), Vec::new());
    let runs = reqs.into_iter().zip(forced).flat_map(|((id, ids, n), forced)| {
        ways.iter().map(move |&drafted| {
            let id = if draft_check && drafted { format!("{id}+draft") } else { id.clone() };
            (id, ids.clone(), n, forced.clone(), drafted)
        })
    });
    let mut end = 0;
    let (mut prompt_total, mut gen_total, mut prompt_s, mut gen_s) = (0u64, 0u64, 0f64, 0f64);
    let greedy = dev_params(&crate::engine::GenParams::default(), e.model.spec.vocab);
    for (id, ids, n, forced, drafted) in runs {
        if crate::signals::term_requested() {
            return Err("stop requested during the Direct Inkling 2 batch".into());
        }
        replies.assign(0, id.clone(), &ids)?;
        e.owner.live.begin_request(ids.len() as u64, "direct", if drafted { "mtp" } else { "" });
        e.follow = drafted;
        let mut drafts = crate::engine::direct_batch_pick::Drafts::default();
        let mut policy = drafted.then(|| draft::policy(&counts)).flatten();
        // The steps of this request and their time, by draft count.
        let mut ran: std::collections::BTreeMap<u64, (usize, f64)> = Default::default();
        let mut cycles = 0usize;
        let prep = e.prepare_time;
        let t = Instant::now();
        let mut next = 0;
        if step_prompt {
            for (pos, &tok) in ids.iter().enumerate() {
                next = e.step(tok, pos as u64)?;
                e.owner.live.prefill_progress(pos as u64 + 1);
            }
        } else {
            next = e.prefill(&ids)?;
            if verbose {
                for line in e.prompt_stats()? {
                    eprintln!("[ik2-direct] {id} {line}");
                }
            }
        }
        let first = t.elapsed().as_secs_f64();
        let prompt_prep = (e.prepare_time - prep).as_secs_f64();
        if verbose {
            let top = row_logprobs_u16(&e.logits_row()?, &greedy, next, 5).top;
            let top: Vec<String> = top.iter().map(|(t, lp)| format!("{t} {lp:.3}")).collect();
            eprintln!("[ik2-direct] {id} first token, best five log-probabilities: {}", top.join(", "));
        }
        e.owner.live.first_token(Some(first * 1e3), 1);
        if let Some(dir) = &dump {
            e.dump(&dir.join(&id))?;
        }
        let mut report = GenReport { prompt_tokens: ids.len(), ..GenReport::default() };
        let prep = e.prepare_time;
        let t = Instant::now();
        let mut pos = ids.len() as u64;
        let (mut nll, mut agree) = (0f64, 0usize);
        loop {
            if let Some(&f) = forced.get(report.generated_tokens.len()) {
                nll -= row_logprobs_u16(&e.logits_row()?, &greedy, f, 0).logprob;
                agree += usize::from(next == f);
                next = f;
            }
            report.generated_tokens.push(next);
            if forced.is_empty() && e.model.eos.contains(&next) {
                report.stopped_by_eos = true;
                break;
            }
            if report.generated_tokens.len() as u64 >= n {
                break;
            }
            cycles += 1;
            let room = if drafted && forced.is_empty() { e.drafts_at(pos) } else { 0 };
            let room = e.choose(None, policy.as_ref(), pos, room, n as usize - report.generated_tokens.len()) as usize;
            if room == 0 {
                next = during(Phase::Verify, || e.step(next, pos))?;
                if let Some(p) = &mut policy {
                    p.observe_acceptance(0, 0);
                    let of = ran.entry(0).or_default();
                    *of = (of.0 + 1, of.1 + e.step_ms);
                }
                e.owner.live.step(1, 0, 0);
                pos += 1;
                continue;
            }
            let (tried, picks) = during(Phase::Verify, || e.draft_step(next, pos, room as u64))?;
            // The rows whose draft was the pick before it; the last pick opens the next round.
            let mut row = 0;
            while row < room && tried[row] == picks[row] && !e.model.eos.contains(&picks[row]) && report.generated_tokens.len() as u64 + 1 < n {
                report.generated_tokens.push(picks[row]);
                row += 1;
            }
            next = picks[row];
            e.kept(row + 1);
            drafts.step(room, row);
            if let Some(p) = &mut policy {
                p.observe_acceptance(room as u64, row);
            }
            let of = ran.entry(room as u64).or_default();
            *of = (of.0 + 1, of.1 + e.step_ms);
            e.owner.live.step(row as u64 + 1, room as u64, row as u64);
            pos += row as u64 + 1;
        }
        end = pos;
        let decode = t.elapsed().as_secs_f64();
        e.owner.live.end_request();
        let steps = cycles.max(1);
        let made = report.generated_tokens.len().saturating_sub(1).max(1);
        // Rates count the work of the request; first-use preparation is printed beside them.
        let step_prep = (e.prepare_time - prep).as_secs_f64();
        let (prompt_run, step_run) = ((first - prompt_prep).max(1e-9), (decode - step_prep).max(1e-9));
        eprintln!(
            "[ik2-direct] {id}: prompt {} tok in {:.1} ms + {:.1} ms preparation ({:.1} tok/s {}), {} new in {:.1} ms + {:.1} ms preparation ({:.2} ms/step, {:.1} tok/s){}",
            ids.len(),
            prompt_run * 1e3,
            prompt_prep * 1e3,
            ids.len() as f64 / prompt_run,
            if step_prompt { "through the step" } else { "in prompt tiles" },
            report.generated_tokens.len(),
            step_run * 1e3,
            step_prep * 1e3,
            step_run * 1e3 / steps as f64,
            made as f64 / step_run,
            if report.stopped_by_eos { ", stopped at EOS" } else { "" }
        );
        if drafted && forced.is_empty() {
            let kept: Vec<String> = drafts.rates().iter().map(|r| format!("{:.0}%", 100.0 * r)).collect();
            eprintln!("[ik2-direct] {id}: {:.2} tokens a step, drafts kept by place: {}", made as f64 / steps as f64, kept.join(" "));
            let ran: Vec<String> = ran.iter().map(|(k, (n, ms))| format!("{n} of {k} at {:.2} ms", ms / *n as f64)).collect();
            eprintln!("[ik2-direct] {id}: steps by draft count: {}", ran.join(", "));
        }
        if draft_check && drafted && report.generated_tokens != undrafted {
            let at = report.generated_tokens.iter().zip(&undrafted).take_while(|(a, b)| a == b).count();
            eprintln!("[ik2-direct] {id}: DIFFERS from the undrafted reply at token {at}");
            differ.push(id.clone());
        } else if draft_check && drafted {
            eprintln!("[ik2-direct] {id}: same {} tokens as undrafted", undrafted.len());
        }
        undrafted.clone_from(&report.generated_tokens);
        if !forced.is_empty() {
            let mean = nll / forced.len() as f64;
            eprintln!(
                "[ik2-direct] {id}: teacher-forced NLL {mean:.6} | PPL {:.6} ({} tokens, top-1 agree {:.2}%)",
                mean.exp(),
                forced.len(),
                100.0 * agree as f64 / forced.len() as f64
            );
        }
        if verbose {
            // The ids in the forms a reference run takes and prints, for token-for-token checks.
            let list: Vec<String> = ids.iter().map(i32::to_string).collect();
            eprintln!("[ik2-direct] {id} prompt ids: {}", list.join(","));
            eprintln!("[ik2-direct] {id} TOKENS: {:?}", report.generated_tokens);
            if let Some(tk) = &tokenizer {
                eprintln!("[ik2-direct] {id}: {:?}", tk.decode(&report.generated_tokens, false));
            }
        }
        prompt_total += ids.len() as u64;
        gen_total += report.generated_tokens.len() as u64;
        prompt_s += first;
        gen_s += decode;
        replies.complete(0, &report)?;
    }
    eprintln!(
        "[ik2-direct] DONE: prompt {prompt_total} tok in {:.1} s, generated {gen_total} tok in {:.1} s",
        prompt_s, gen_s
    );
    if let Some(dir) = &profile {
        // The results stand without it: a program the tracer refuses is reported only.
        let pos = profile_at.unwrap_or(end.min(max_ctx - 1));
        eprintln!("[ik2-direct] a step at position {pos}: {:.2} ms (median of 9)", e.time_step(pos)?);
        if let Err(why) = e.profile(pos, dir) {
            eprintln!("[ik2-direct] profile: {why}");
        }
    }
    e.close()?;
    if differ.is_empty() { Ok(()) } else { Err(format!("drafted replies differ from the undrafted ones: {}", differ.join(", "))) }
}

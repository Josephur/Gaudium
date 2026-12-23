//! `--ik2-direct-batch`: standalone Direct Inkling 2 generation from JSONL requests, one lane,
//! greedy. The prompt is read in prompt tiles; `--step-prompt` runs it through the decode step one
//! position at a time instead (a check of the step against a reference).

use super::runtime::{describe, weights, Engine, Options};
use crate::engine::direct_owner::command::{prompt, Replies};
use crate::engine::GenReport;
use std::io::BufRead;
use std::path::PathBuf;
use std::time::Instant;

/// Device bytes a load may reserve unless `--hbm-gib` says otherwise: the Gaudi 2 card's 96 GiB
/// less the driver's own reserve, as the other Direct owners budget it.
pub(crate) const DEFAULT_HBM_GIB: u64 = 93;

pub fn run_cli(args: &[String]) -> Result<(), String> {
    crate::signals::run_direct_command(|| run(args))
}

fn run(args: &[String]) -> Result<(), String> {
    let (mut model, mut kernels, mut h6, mut prompts, mut out) = (None, None, None, None, None);
    let (mut max_new, mut max_ctx, mut hbm_gib, mut verbose, mut plan_only) = (64u64, 4096u64, DEFAULT_HBM_GIB, false, false);
    let mut step_prompt = false;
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
            "--max-new" => max_new = number(value()?)?,
            "--max-ctx" => max_ctx = number(value()?)?,
            "--hbm-gib" => hbm_gib = number(value()?)?,
            "--dump" => dump = Some(PathBuf::from(value()?)),
            "--profile" => profile = Some(PathBuf::from(value()?)),
            "--profile-at" => profile_at = Some(number(value()?)?),
            "--verbose" | "-v" => verbose = true,
            "--plan-only" => plan_only = true,
            "--step-prompt" => step_prompt = true,
            _ => return Err(format!("unknown --ik2-direct-batch option: {flag}")),
        }
        i += 1;
    }
    let o = Options {
        model_dir: model.ok_or("--ik2-direct-batch requires --model <dir>")?,
        kernels_dir: kernels.ok_or("--ik2-direct-batch requires --kernels <dir>")?,
        h6: h6.ok_or("--ik2-direct-batch requires --h6 <file>")?,
        max_ctx,
        hbm_budget: hbm_gib.checked_mul(1 << 30).ok_or("--hbm-gib overflows")?,
        verbose,
        parent: None,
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
        let w = weights(&o.model_dir, &m, &mut |_, _| Ok(()))?;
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
    for (id, ids, n) in &reqs {
        if ids.len() as u64 + n > max_ctx {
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
    let mut e = Engine::open(&o, m)?;
    let mut replies = Replies::new(1, None, out.as_deref())?;
    let mut end = 0;
    let (mut prompt_total, mut gen_total, mut prompt_s, mut gen_s) = (0u64, 0u64, 0f64, 0f64);
    for (id, ids, n) in reqs {
        if crate::signals::term_requested() {
            return Err("stop requested during the Direct Inkling 2 batch".into());
        }
        replies.assign(0, id.clone(), &ids)?;
        e.owner.live.begin_request(ids.len() as u64, "direct", "");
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
        e.owner.live.first_token(Some(first * 1e3), 1);
        if let Some(dir) = &dump {
            e.dump(&dir.join(&id))?;
        }
        let mut report = GenReport { prompt_tokens: ids.len(), ..GenReport::default() };
        let t = Instant::now();
        let mut pos = ids.len() as u64;
        loop {
            report.generated_tokens.push(next);
            if e.model.eos.contains(&next) {
                report.stopped_by_eos = true;
                break;
            }
            if report.generated_tokens.len() as u64 >= n {
                break;
            }
            next = e.step(next, pos)?;
            e.owner.live.step(1, 0, 0);
            pos += 1;
        }
        end = pos;
        let decode = t.elapsed().as_secs_f64();
        e.owner.live.end_request();
        let steps = report.generated_tokens.len().saturating_sub(1).max(1);
        eprintln!(
            "[ik2-direct] {id}: prompt {} tok in {:.1} ms ({:.1} tok/s {}), {} new in {:.1} ms ({:.2} ms/step, {:.1} tok/s){}",
            ids.len(),
            first * 1e3,
            ids.len() as f64 / first.max(1e-9),
            if step_prompt { "through the step" } else { "in prompt tiles" },
            report.generated_tokens.len(),
            decode * 1e3,
            decode * 1e3 / steps as f64,
            steps as f64 / decode.max(1e-9),
            if report.stopped_by_eos { ", stopped at EOS" } else { "" }
        );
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
    e.close()
}

//! `--ik2-direct-batch`: standalone Direct Inkling 2 generation from JSONL requests.
//! Diagnostics use one greedy lane. The prompt is read in prompt tiles; `--step-prompt` runs it through the decode step one
//! position at a time instead (a check of the step against a reference). `--draft` writes with the
//! checkpoint's block drafter, `--draft-check` every request without it and then with it, and fails
//! unless both write the same tokens; `--draft-k` names the draft counts a step may take.

use super::draft;
use super::runtime::{check_host, describe, experts, profile::Sheets, weights, Engine, Options};
use crate::engine::direct_close::{Failed, Left};
use crate::engine::direct_owner::command::{batch::{Batch, check_room}, Replies};
use crate::engine::direct_owner::finish_command;
use crate::engine::shared::spec::{DraftBudget, SpecConfig, SpecMethod, StepClock};
use crate::engine::GenReport;
use crate::engine::shared::sampling::dev_params;
use crate::live_profile::{during, Phase};
use crate::logprobs::row_logprobs_u16;
use std::cell::Cell;
use std::path::PathBuf;
use std::time::Instant;

pub fn run_cli(args: &[String]) -> Result<(), String> {
    crate::signals::run_direct_command(|| run(args))
}

fn run(args: &[String]) -> Result<(), String> {
    let (mut hbm_gib, mut verbose, mut plan_only) = (None, false, false);
    let (mut step_prompt, mut drafting, mut draft_check, mut draft_trace) = (false, false, false, false);
    let mut widths = None;
    let mut score_last = 0u64;
    let (mut profile, mut profile_at, mut time_at) = (None, None, Vec::new());
    let mut dump = crate::engine::inkling2::dump_dir_from_env();
    let mut diagnostic = dump.is_some();
    let batch = Batch::new("ik2", 1, 64).parse(args, |b, flag, value| {
        let number = |v: String| v.parse::<u64>().map_err(|e| format!("{flag}: {e}"));
        match flag {
            "--draft" => { drafting = true; return Ok(()); }
            "--draft-k" => { widths = Some(Batch::widths(&value()?)?); return Ok(()); }
            "--hbm-gib" => hbm_gib = Some(number(value()?)?),
            "--dump" => dump = Some(PathBuf::from(value()?)),
            "--profile" => profile = Some(PathBuf::from(value()?)),
            "--profile-at" => profile_at = Some(number(value()?)?),
            "--time-at" => time_at = value()?.split(',').map(|v| number(v.trim().into())).collect::<Result<Vec<_>, _>>()?,
            "--verbose" | "-v" => verbose = true,
            "--plan-only" => plan_only = true,
            "--step-prompt" => step_prompt = true,
            "--draft-check" => (drafting, draft_check) = (true, true),
            "--draft-trace" => (drafting, draft_trace) = (true, true),
            "--score-last" => score_last = number(value()?)?,
            _ => return Err(b.unknown(flag)),
        }
        diagnostic = true;
        Ok(())
    })?;
    if batch.fp8_act.is_some() || batch.fp8_cache.is_some() || batch.dfusion.is_some() {
        return Err("Inkling 2 Direct does not take --fp8-act, --fp8-cache or --dfusion-*".into());
    }
    if widths.is_some() && !drafting {
        return Err("Inkling 2 --draft-k requires --draft or --draft-check".into());
    }
    let counts = widths.unwrap_or_else(|| draft::COUNTS.to_vec());
    if !diagnostic {
        let spec = drafting.then_some(SpecConfig {
            method: SpecMethod::Mtp { tree: None, reference: Vec::new(), draft_vocab: 0 },
            draft_k: counts,
        });
        return batch.text(spec, |cfg, h6| super::worker::load(cfg, h6, None));
    }
    let sampler = &batch.params;
    if batch.lanes != 1 || sampler.temperature != 0. || sampler.top_p != 1. || sampler.top_k != 0 || batch.seed_set || !sampler.stop_on_eos {
        return Err("Inkling 2 diagnostics require one greedy lane without sampling options or --no-eos".into());
    }
    let max_ctx = batch.max_ctx;
    let (cfg, h6) = batch.config()?;
    let cap = hbm_gib
        .map(|n| n.checked_mul(1 << 30).ok_or("--hbm-gib overflows"))
        .transpose()?;
    let hbm_budget = resolve_diagnostic_hbm(&cfg, cap, plan_only)?;
    let o = Options {
        model_dir: cfg.model_dir,
        kernels_dir: cfg.kernels_dir,
        h6: h6.into(),
        precision: batch.precision,
        max_ctx,
        hbm_budget,
        draft: drafting,
        lanes: 1,
        keep: Default::default(),
        probes: None,
        nic: false,
        images: None,
        verbose,
        dump: dump.is_some(),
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
        let files = m.files.as_ref().ok_or("a plan without its weight files")?;
        let source = crate::engine::inkling2::packer::StSource::new(&files.model);
        let mut w = weights(files, &source, &m, &mut |_, _, _| Ok(()))?;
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
    if let Some(pos) = time_at.iter().find(|&&p| p >= max_ctx) {
        return Err(format!("--time-at {pos} is past the context of {max_ctx}"));
    }
    let mut reqs = batch.read(m.spec.vocab, tokenizer.as_ref())?;
    let mut forced: Vec<Vec<i32>> = Vec::new();
    for (id, ids, n) in &mut reqs {
        // Scoring moves the end of the prompt into the reply, token for token.
        // TODO(proof #1217): prompt + forced == the request's ids, and the prompt keeps
        // at least one token.
        if score_last >= ids.len() as u64 {
            return Err(format!("{id}: --score-last {score_last} leaves nothing of {} prompt tokens", ids.len()));
        }
        forced.push(ids.split_off(ids.len() - score_last as usize));
        if score_last > 0 {
            *n = score_last;
        }
        check_room(id, ids.len(), *n, max_ctx)?;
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
    check_host(&m, o.images.as_ref(), [])?;
    // (ahead of the card: whatever ends the command from here on, the files say so)
    let mut sheets = profile.as_deref().map(Sheets::create).transpose()?;
    let mut e = Engine::open(&o, m, &Default::default())?;
    let body = |e: &mut Engine, differ: &mut Vec<String>, sheets: Option<&mut Sheets>| -> Result<(), Failed> {
        let mut replies = Replies::new(1, None, batch.out.as_deref())?;
        // Every request with the way it is written: with `--draft-check` both.
        let ways: &[bool] = if draft_check { &[false, true] } else { &[drafting] };
        let mut undrafted = Vec::new();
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
            let mut policy = drafted.then(|| DraftBudget::new(&counts).map(DraftBudget::trying)).flatten();
            // The steps of this request and their time, by draft count.
            let mut ran: std::collections::BTreeMap<u64, (usize, f64)> = Default::default();
            let mut cycles = 0usize;
            // With `--draft-trace`, how many drafts of a whole block each token would have kept.
            let mut kept_at = String::new();
            let prep = e.programs.spent;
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
            let prompt_prep = (e.programs.spent - prep).as_secs_f64();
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
            let prep = e.programs.spent;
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
                if draft_trace && room > 0 {
                    let (tried, picks) = during(Phase::Verify, || e.draft_step(next, pos, room as u64))?;
                    let row = tried.iter().zip(&picks).take_while(|(a, b)| a == b).count();
                    kept_at.push_str(&row.to_string());
                    next = picks[0];
                    e.kept(1);
                    e.owner.live.step(1, room as u64, 0);
                    pos += 1;
                    continue;
                }
                let room = policy.as_ref().map_or(0, |p| e.tries(p, pos, room, n as usize - report.generated_tokens.len())) as usize;
                let quote = policy.as_ref().map(|p| e.quote(p, pos)).unwrap_or_default();
                if room == 0 {
                    next = during(Phase::Verify, || e.step(next, pos))?;
                    if let Some(p) = &mut policy {
                        p.saw_by(0, 0, e.spent(), quote, StepClock { ms: e.step_ms, prepared: 0.0 });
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
                    p.saw_by(room as u64, row, e.spent(), quote, e.clock());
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
            let step_prep = (e.programs.spent - prep).as_secs_f64();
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
            if draft_trace {
                eprintln!("[ik2-direct] {id}: drafts kept behind each token: {kept_at}");
            } else if drafted && forced.is_empty() {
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
        for &pos in &time_at {
            for line in e.time_at(pos)? {
                eprintln!("[ik2-direct] {line}");
            }
        }
        if let Some(sheets) = sheets {
            // The results stand without it: a program the session has no place for is reported only. Behind
            // any other failure the session takes no more work, and the command ends with the reason.
            let pos = profile_at.unwrap_or(end.min(max_ctx - 1));
            for why in e.profile(pos, sheets)? {
                eprintln!("[ik2-direct] profile without {why}");
            }
        }
        Ok(())
    };
    let left = Cell::new(Left::Whole);
    run_and_close(
        &mut e,
        |e, differ| {
            let ran = body(e, differ, sheets.as_mut());
            ended(ran, &left, sheets.as_mut())
        },
        |e| e.close(left.get()),
    )
}

/// How the work of the command ended, told to its close and to the files of a profile.
// TODO(proof #1217): behind a refused route word the session is closed without a release.
fn ended(ran: Result<(), Failed>, left: &Cell<Left>, sheets: Option<&mut Sheets>) -> Result<(), String> {
    ran.map_err(|failed| {
        left.set(failed.left());
        let why = String::from(failed);
        match sheets.map(|sheets| sheets.stop(&why)) {
            Some(Err(also)) => format!("{why} ({also})"),
            _ => why,
        }
    })
}

fn run_and_close<E>(
    engine: &mut E,
    run: impl FnOnce(&mut E, &mut Vec<String>) -> Result<(), String>,
    close: impl FnOnce(&mut E) -> Result<(), String>,
) -> Result<(), String> {
    let mut differ = Vec::new();
    let run = run(engine, &mut differ);
    let run = if differ.is_empty() {
        run
    } else {
        let mismatch = format!("drafted replies differ from the undrafted ones: {}", differ.join(", "));
        Err(match run {
            Ok(()) => mismatch,
            Err(why) => format!("{mismatch} (Direct batch: {why})"),
        })
    };
    finish_command(run, close(engine))
}

/// Resolves the HBM budget for diagnostic Inkling 2 Direct runs.
///
/// Live diagnostic runs (`!plan_only`) open this process's default card in-process, so they
/// refuse PCI placement (`cfg.cards`) before planning and require a physical card probe
/// (tightened by `--hbm-gib` if provided). Offline `--plan-only` runs preserve `--hbm-gib <n>`
/// without a card and continue to resolve `cfg.cards` when named.
// TODO(proof #1217): a live diagnostic Inkling 2 run never plans against `cfg.cards`
// while opening the process's default card, and `--plan-only --hbm-gib <n>` works without a card.
fn resolve_diagnostic_hbm(
    cfg: &crate::engine::EngineConfig,
    cap: Option<u64>,
    plan_only: bool,
) -> Result<u64, String> {
    if !plan_only {
        crate::engine::direct_hbm::check_in_process_placement(cfg)?;
    }
    if plan_only && cap.is_some() && cfg.cards.is_none() {
        return Ok(cap.expect("checked Some"));
    }
    let mut sized = cfg.clone();
    sized.hbm_limit_bytes = cap;
    crate::engine::direct_hbm::limit_for(&sized).map_err(|e| {
        if cap.is_none() {
            format!("{e}; --hbm-gib <n> plans without it")
        } else {
            e
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{
        direct_hbm::{limit_of, with_test_probes, TestFixture, TEST_CARD_BYTES},
        EngineConfig,
    };
    use std::io::{ErrorKind, Write};
    use std::path::Path;

    #[test]
    fn draft_mismatch_survives_a_failed_reply_write_and_close() {
        let full = Path::new("/dev/full");
        let write_error = std::fs::File::create(full).unwrap().write_all(b"reply").unwrap_err();
        assert_eq!(write_error.kind(), ErrorKind::StorageFull);
        let mut replies = Replies::new(1, None, Some(full)).unwrap();
        let id = "req_3+draft";
        replies.assign(0, id.to_owned(), &[1]).unwrap();
        let report = GenReport { generated_tokens: vec![2], prompt_tokens: 1, ..GenReport::default() };

        let mut closes = 0;
        let result = run_and_close(
            &mut closes,
            |_, differ| {
                differ.push(id.to_owned());
                replies.complete(0, &report)?;
                Ok(())
            },
            |closes| {
                *closes += 1;
                Err("teardown".to_owned())
            },
        );

        assert_eq!(
            result,
            Err(format!(
                "drafted replies differ from the undrafted ones: {id} (Direct batch: {write_error}) (close Direct batch: teardown)"
            ))
        );
        assert_eq!(closes, 1);
    }

    /// A refused route word anywhere in the command, the runs ahead of the profile too, leaves a session that is
    /// only closed, and files that do not pass for complete ones.
    #[test]
    fn a_refused_route_word_reaches_the_close_and_the_files() {
        let dir = std::env::temp_dir().join(format!("gaudium-ik2-ended-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let read = |file: &str| std::fs::read_to_string(dir.join(file)).unwrap();
        std::fs::write(dir.join("step.tsv"), "an earlier profile\n# complete\n").unwrap();
        let mut sheets = Sheets::create(&dir).unwrap();
        assert_eq!(read("step.tsv"), "", "an earlier profile is gone before the card is opened");
        let left = Cell::new(Left::Whole);
        let mut closed = None;
        let out = run_and_close(
            &mut (),
            |(), _| ended(Err(Failed::refused_route_word("invalid MME report pair for request 11639, fault 4")), &left, Some(&mut sheets)),
            |()| {
                closed = Some(left.get());
                Ok(())
            },
        );
        assert_eq!(closed, Some(Left::Refused));
        let why = out.unwrap_err();
        assert!(why.contains("fault 4") && !why.contains("tainted"), "{why}");
        for file in ["chain.tsv", "step.tsv", "draft.tsv", "prompt.tsv"] {
            assert_eq!(read(file), format!("# incomplete: {why}\n"));
        }
        // One that ends in another way: the load was refused, or the thread panicked.
        drop(Sheets::create(&dir).unwrap());
        assert!(read("chain.tsv").starts_with("# incomplete: the command ended"));
        left.set(Left::Whole);
        assert_eq!((ended(Ok(()), &left, None), left.get()), (Ok(()), Left::Whole));
        assert_eq!((ended(Err("counts".into()), &left, None), left.get()), (Err("counts".to_string()), Left::Whole));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn diagnostic_hbm_refuses_live_pci_and_preserves_offline_plan_only() {
        const G: u64 = 1 << 30;
        let unequal = TestFixture::from_cards(
            &[("01:00.0", 0, Some(TEST_CARD_BYTES)), ("02:00.0", 1, Some(48 * G))],
            Ok(Some(PathBuf::from("/dev/accel/accel_controlD0"))),
        );
        with_test_probes(unequal, || {
            let mut pci = EngineConfig::new("model".into(), "kernels".into());
            pci.cards = Some("02:00.0".into());

            // Live diagnostic load opens in-process and must refuse PCI placement before planning.
            let err = resolve_diagnostic_hbm(&pci, None, false).unwrap_err();
            assert!(err.contains("GAUDIUM_CARDS") && err.contains("02:00.0"), "{err}");

            // Offline `--plan-only` still resolves named PCI placement.
            assert_eq!(resolve_diagnostic_hbm(&pci, None, true), Ok(limit_of(48 * G)));

            // Live diagnostic load without PCI resolves the default card and honors `--hbm-gib`.
            let mut default_cfg = EngineConfig::new("model".into(), "kernels".into());
            default_cfg.cards = None;
            assert_eq!(resolve_diagnostic_hbm(&default_cfg, None, false), Ok(limit_of(TEST_CARD_BYTES)));
            assert_eq!(resolve_diagnostic_hbm(&default_cfg, Some(40 * G), false), Ok(40 * G));
        });

        let cardless = TestFixture::from_cards(&[], Ok(None));
        with_test_probes(cardless, || {
            let mut default_cfg = EngineConfig::new("model".into(), "kernels".into());
            default_cfg.cards = None;

            // Live diagnostic load requires a physical card even when `--hbm-gib` is given.
            let live_err = resolve_diagnostic_hbm(&default_cfg, Some(48 * G), false).unwrap_err();
            assert!(live_err.contains("no card is on this machine"), "{live_err}");

            // Offline `--plan-only --hbm-gib <n>` works without a card.
            assert_eq!(resolve_diagnostic_hbm(&default_cfg, Some(48 * G), true), Ok(48 * G));

            // Offline `--plan-only` without `--hbm-gib` tells how to plan without a card.
            let hint_err = resolve_diagnostic_hbm(&default_cfg, None, true).unwrap_err();
            assert!(hint_err.contains("--hbm-gib <n> plans without it"), "{hint_err}");

            // `--hbm-gib` never masks a missing named PCI card even in `--plan-only`.
            let mut missing_pci = default_cfg.clone();
            missing_pci.cards = Some("09:00.0".into());
            let miss_err = resolve_diagnostic_hbm(&missing_pci, Some(48 * G), true).unwrap_err();
            assert!(miss_err.contains("not found"), "{miss_err}");
        });
    }
}

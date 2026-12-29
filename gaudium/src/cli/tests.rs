//! Unit tests for CLI option parsing, calibration, and teacher-forcing helpers.

use gaudium::engine::fp8_graph::WeightPrecision;
use super::commands::calibration_ctx;
use super::options::{
    check_direct_options, check_forced, direct_cli_engine, logprob_line, parse_force_tokens,
    prompt_params, tapped_params, teacher_nll_from_logprobs, teacher_prefix, write_prompt_ids,
    Forced,
};

#[test]
fn hybrid_chat_uses_the_checkpoint_prompt_when_available() {
    use gaudium::model_spec::ModelFamily::*;
    for family in [Qwen35Dense, Qwen35Moe] {
        assert!(!super::options::use_builtin_chat_form(family, true));
        assert!(super::options::use_builtin_chat_form(family, false));
    }
    assert!(super::options::use_builtin_chat_form(Qwen3, true));
    assert!(!super::options::use_builtin_chat_form(Qwen4Moe, true));
}

#[test]
fn prompt_dump_keeps_duplicate_inputs_and_labels_the_followup() {
    let mut out = Vec::new();
    let prompts = [vec![1], vec![2, 3], vec![1]];
    write_prompt_ids(&mut out, &prompts, Some(&[4, 5])).unwrap();
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "PROMPT_IDS: [1]\nPROMPT_IDS: [2, 3]\nPROMPT_IDS: [1]\nAFTER_PROMPT_IDS: [4, 5]\n"
    );
}

#[test]
fn q3_calibration_check_refuses_a_foreign_table_before_prompts() {
    use std::fs;
    let dir = std::env::temp_dir().join(format!("gaudium-check-q3-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("config.json"), "{}").unwrap();
    fs::write(dir.join("model.safetensors"), b"test").unwrap();
    let path = dir.join("act.txt");
    fs::write(&path, format!("# qwen3-direct-source {}\nL0_h 2 30 1\n", "0".repeat(64))).unwrap();
    let args = [
        "--fp8-calibrate", "--model", dir.to_str().unwrap(), "--kernels", "kernels", "--q3-direct", "h6",
        "--check", path.to_str().unwrap(), "--prompt-file", dir.join("missing").to_str().unwrap(),
    ].map(str::to_string);
    let mut turn = super::Turn::new(|_, _| true);
    let error = turn.offer(&["--fp8-calibrate"], |turn| super::run_fp8_calibrate(&args, turn)).unwrap().unwrap_err();
    fs::remove_dir_all(dir).unwrap();
    assert!(error.contains("read --check") && error.contains("different checkpoint"), "{error}");
}

#[test]
fn a_calibration_makes_room_for_its_longest_prompt() {
    let prompts = |lens: &[usize]| lens.iter().map(|&n| (String::new(), vec![0; n])).collect::<Vec<_>>();
    for (asked, lens, want) in [(0, vec![1], 4096), (4096, vec![5, 3967, 9], 4096), (4096, vec![4154, 9], 8192), (32_768, vec![4154], 32_768), (5000, vec![1], 8192)] {
        let ctx = calibration_ctx(asked, &prompts(&lens));
        assert_eq!(ctx, want, "{asked} positions for {lens:?}");
        assert!(lens.iter().all(|&n| gaudium::core::budget::ctx_for_prompt(n as u64) <= ctx));
    }
}

#[test]
fn q4_direct_requires_the_qualified_text_path() {
    use check_direct_options as check;
    use WeightPrecision::{Bf16, Fp8};
    assert!(check(
        &[
            "--generate",
            "--q4-direct",
            "--prompt-file",
            "--sample-check",
            "--profile-steps"
        ],
        0.,
        Bf16,
        4096
    )
    .is_ok());
    for flag in [
        "--build-cache",
        "--spec",
        "--image",
        "--kv-dtype",
        "--draft-k",
    ] {
        assert!(check(&[flag], 0., Bf16, 4096).is_err());
    }
    assert!(check(&[], 0.5, Bf16, 4096).is_err());
    assert!(check(&[], 0., Fp8, 4096).is_err());
    let save = "--q4-save-prefill";
    let resume = "--q4-resume-prefill";
    let direct = "--q4-direct";
    let verify = [direct, "--spec", "--draft-model", "--draft-k", "--compare-k0"];
    assert!(check(&verify, 0., Bf16, 4096).is_ok());
    assert!(check(&verify, 0.25, Bf16, 4096).is_ok());
    // Converted FP8 runs on the block verifier, with or without a drafter.
    let mut fp8 = verify.to_vec();
    fp8.extend(["--fp8-act", "--fp8-cache"]);
    for p in [Fp8, WeightPrecision::HybridMoeFp8, WeightPrecision::Fp8All] {
        assert!(check(&fp8, 0., p, 8192).is_ok());
        assert!(check(&[direct, "--fp8-act", "--fp8-cache"], 0., p, 1048576).is_ok());
        assert!(check(&[direct, "--profile-steps"], 0., p, 4096).unwrap_err().starts_with("--profile-steps"));
    }
    for flag in ["--sampling", "--top-p", "--top-k", "--min-p"] {
        let mut sampled = verify.to_vec();
        sampled.push(flag);
        assert!(check(&sampled, 0.65, Bf16, 4096).is_ok());
    }
    assert!(check(&[direct, "--spec"], 0., Bf16, 4096).is_err());
    for flag in ["--draft-model", "--draft-k", "--compare-k0"] {
        assert!(check(&[direct, flag], 0., Bf16, 4096).is_err());
    }
    // A reference stream is scored on the verifier at K=0.
    let mut scored = fp8.clone();
    scored.extend(["--force-tokens-file", "--prompt-ids-file", "--no-eos"]);
    assert!(check(&scored, 0., Fp8, 4096).is_ok());
    for flag in ["--prefix-cache", "--q4-direct-nic", "--q4-save-readout",
        "--profile-steps", "--sample-check"]
    {
        let mut disallowed = verify.to_vec();
        disallowed.push(flag);
        assert!(check(&disallowed, 0., Bf16, 4096).is_err(), "{flag}");
    }

    for ctx in [4096, 8192, 262144, 1048576] {
        for extra in [&[][..], &["--spec", "--draft-model"], &["--image", "--vision-host"]] {
            let mut flags = vec![direct, "--dfusion-file", "--compare-k0"];
            flags.extend_from_slice(extra);
            assert!(check(&flags, 0., Bf16, ctx).is_ok());
        }
    }
    for ctx in [0, 4097, 1_052_672, u64::MAX] {
        assert!(check(&[direct, "--dfusion-file"], 0., Bf16, ctx).is_err());
        assert!(check(&[direct], 0., Bf16, ctx).is_err());
    }
    // no drafter: any context, images, kept prompts, forced tokens
    for ctx in [4096, 8192, 262144, 1048576] {
        for extra in [&[][..], &["--image", "--vision-host"], &["--vision-max-patches"], &["--prefix-cache"],
            &["--force-tokens-file"], &["--sample-check"], &["--q4-direct-g2r1", "--q4-direct-plan"]]
        {
            let mut flags = vec![direct];
            flags.extend_from_slice(extra);
            assert!(check(&flags, 0.7, Bf16, ctx).is_ok(), "{extra:?} {ctx}");
        }
    }
    // a diagnostic option keeps the one-row engine, and a refusal names it
    for name in ["--q4-direct-nic", save, resume, "--q4-save-readout", "--profile-steps"] {
        assert!(check(&[direct, name], 0., Bf16, 4096).is_ok(), "{name}");
        assert!(check(&[direct, name], 0., Bf16, 8192).unwrap_err().starts_with(name));
        assert!(check(&[direct, name, "--image"], 0., Bf16, 4096).unwrap_err().starts_with(name));
    }
    let steps = "--q4-step-prefill";
    assert!(check(&[steps, save, "--seed"], 0., Bf16, 4096).is_ok());
    assert!(check(&[steps, "--sampling", "--cache-dir"], 0.7, Bf16, 4096).is_ok());
    assert!(check(&[steps, save, "--sampling"], 0., Bf16, 4096).is_err());
    assert!(check(&[steps, save], 0.1, Bf16, 4096).is_err());
    assert!(check(&[steps], 0., Fp8, 4096).is_err());
    for incompatible in [direct, resume, "--prefill", "--spec", "--image", "--q4-save-readout"] {
        assert!(check(&[steps, incompatible], 0., Bf16, 4096).is_err());
    }
    assert!(check(&[direct, "--seed"], 0.65, Bf16, 4096).is_ok());
    assert!(check(&[save, "--seed"], 0., Bf16, 4096).is_ok());
    assert!(check(&[direct, save, "--seed"], 0., Bf16, 4096).is_ok());
    assert!(check(&[direct, save], 0.65, Bf16, 4096).is_err());
    assert!(check(&[direct, save, resume], 0., Bf16, 4096).is_err());
    assert!(check(&[direct, save, "--q4-save-readout"], 0., Bf16, 4096).is_err());
    assert!(check(&[direct, save, "--prefill"], 0., Bf16, 4096).is_err());
    for flag in ["--top-p", "--top-k", "--min-p", "--sampling"] {
        assert!(check(&[direct, flag], 0.65, Bf16, 4096).is_ok());
        assert!(check(&[save, flag], 0., Bf16, 4096).is_err());
        assert!(check(&[direct, save, flag], 0., Bf16, 4096).is_err());
    }
    assert!(check(&[direct], f32::NAN, Bf16, 4096).is_err());
    assert!(check(&[direct], -0.2, Bf16, 4096).is_err());
    assert!(check(
        &[save, "--prefill", "--ple-tier", "--cache-dir"],
        0.,
        Bf16,
        4096
    )
    .is_ok());
    assert!(check(&[direct, resume], 0., Bf16, 4096).is_ok());
    assert!(check(&[resume, "--prompt", "--cache-dir"], 0., Bf16, 4096).is_ok());
    assert!(check(&[resume, "--seed", "--sampling"], 0.65, Bf16, 4096).is_ok());
    assert!(check(&[resume, "--seed"], 0., Fp8, 4096).is_err());
    assert!(check(&[resume], 0., Bf16, 8192).is_err());
    assert!(check(&[direct, resume, "--q4-save-readout"], 0., Bf16, 4096).is_err());
    for selector in ["--q4-direct-g2r1", "--q4-direct-plan", "--q4-direct-nic"] {
        assert!(check(&[direct, selector], 0., Bf16, 4096).is_ok());
        assert!(check(&[selector], 0., Bf16, 4096).is_err());
        assert!(check(&[save, selector], 0., Bf16, 4096).is_err());
    }
    for incompatible in [
        [save, resume],
        [resume, "--prefill"],
        [resume, "--spec"],
        [resume, "--q4-direct-nic"],
        [direct, "--prefill"],
        [save, "--spec"],
    ] {
        assert!(check(&incompatible, 0., Bf16, 4096).is_err());
    }
    assert!(check(&[], 0., Bf16, 8192).is_err());
}
use gaudium::engine::qwen3::Qwen3GenParams;
use gaudium::logprobs::{LogprobTap, TokenLogprob};

fn entry(lp: f64) -> TokenLogprob {
    TokenLogprob { token: 1, logprob: lp, top: Vec::new() }
}

#[test]
fn a_teacher_forced_run_always_scores_from_the_requests_own_tap() {
    // no tap asked for: the run gets one, and the engine's entries reach the NLL
    let mut p = Qwen3GenParams::default();
    assert!(tapped_params(&p, None, 3).2.is_none(), "an unforced run gets no NLL tap");
    p.force_tokens = Some(vec![1, 2]);
    let (q, _, nll) = tapped_params(&p, None, 3);
    assert_eq!(q.logprobs.as_ref().unwrap().top, 3);
    q.logprobs.as_ref().unwrap().push(entry(-0.5));
    assert_eq!(nll.unwrap().pop().map(|e| e.logprob), Some(-0.5));
    // a tap another feature asked for (a capture) is the one scored, not replaced
    let other = LogprobTap::new(1);
    p.logprobs = Some(other.clone());
    let (q, _, nll) = tapped_params(&p, None, 3);
    assert_eq!(q.logprobs.as_ref().unwrap().top, 1);
    other.push(entry(-2.0));
    assert_eq!(nll.unwrap().pop().map(|e| e.logprob), Some(-2.0));
    // a sampled or penalised row's readout is not the model's own distribution: no NLL
    let mut s = p.clone();
    s.temperature = 0.7;
    assert!(tapped_params(&s, None, 3).2.is_none(), "a sampled run is not scored");
    let mut r = p.clone();
    r.penalties.repetition = 1.1;
    assert!(tapped_params(&r, None, 3).2.is_none(), "a penalised run is not scored");
}

#[test]
fn a_dumped_row_names_its_token_and_the_likeliest_ones() {
    let row = TokenLogprob { token: 7, logprob: -1.5, top: vec![(3, -0.25), (7, -1.5)] };
    assert_eq!(logprob_line(4, &row), "LOGPROBS @4: 7:-1.500000 | 3:-0.250000 7:-1.500000");
    assert_eq!(logprob_line(0, &entry(-0.5)), "LOGPROBS @0: 1:-0.500000 |");
}

#[test]
fn teacher_nll_sums_the_forced_positions_only() {
    let tap = LogprobTap::new(0);
    for lp in [-0.5, -1.0, -2.0, -4.0] {
        tap.push(entry(lp));
    }
    let prefix = teacher_prefix(&[1, 1, 1], &[1, 1, 1, 2]).unwrap();
    assert_eq!(teacher_nll_from_logprobs(&tap, prefix), Ok((3.5, 3)));
    assert!(tap.pop().is_none());
    // A run shorter than its forced stream scores only what it emitted.
    let short = teacher_prefix(&[1, 2], &[1]).unwrap();
    tap.push(entry(f64::NEG_INFINITY));
    assert_eq!(teacher_nll_from_logprobs(&tap, short), Ok((f64::INFINITY, 1)));
    assert_eq!(teacher_nll_from_logprobs(&tap, &[]), Ok((0.0, 0)));
}

#[test]
fn teacher_nll_rejects_free_running_tokens_and_missing_or_wrong_scores() {
    assert!(teacher_prefix(&[1, 2], &[1, 3]).unwrap_err().contains("position 1"));
    let tap = LogprobTap::new(0);
    tap.push(entry(-0.1));
    assert!(teacher_nll_from_logprobs(&tap, &[1, 2]).is_err());
    tap.push(entry(-0.1));
    tap.push(entry(-0.2));
    assert!(teacher_nll_from_logprobs(&tap, &[1, 2]).is_err());
}

#[test]
fn a_forced_list_pairs_requests_and_names_earlier_replies_only() {
    
    let list = [Forced::parse("-").unwrap(), Forced::parse("@0").unwrap(), Forced::Ids(vec![4])];
    assert_eq!(check_forced(&list, 3, 1), Ok(()));
    assert!(check_forced(&list, 2, 1).is_err() && check_forced(&list, 3, 2).is_err());
    assert!(check_forced(&[Forced::Reply(0)], 1, 1).is_err());
    assert!(check_forced(&[Forced::Free, Forced::Reply(2), Forced::Free], 3, 1).is_err());
    assert!(Forced::parse("@x").is_err() && Forced::parse("/nonexistent/ids").is_err());
    let replies = [vec![7, 8]];
    assert_eq!(list.iter().map(|f| f.ids(&replies)).collect::<Vec<_>>(), [None, Some(&[7, 8][..]), Some(&[4][..])]);
}

#[test]
fn a_forced_stream_belongs_to_the_first_prompt() {
    let base = Qwen3GenParams { stop_on_eos: true, force_tokens: Some(vec![1, 2]), ..Default::default() };
    let (first, next) = (prompt_params(&base, 0), prompt_params(&base, 1));
    assert!(first.force_tokens.is_some() && !first.stop_on_eos);
    assert!(next.force_tokens.is_none() && next.stop_on_eos);
    let free = Qwen3GenParams { force_tokens: None, ..base };
    assert!(prompt_params(&free, 0).stop_on_eos);
}

#[test]
fn force_tokens_file_refuses_negative_and_oversized_ids() {
    assert_eq!(parse_force_tokens("1, 2\n3\t4,,"), Ok(vec![1, 2, 3, 4]));
    assert_eq!(parse_force_tokens(""), Ok(vec![]));
    assert!(parse_force_tokens("1,-2,3").unwrap_err().contains("'-2'"));
    assert!(parse_force_tokens("2147483648").is_err());
    assert!(parse_force_tokens("1,x").unwrap_err().contains("'x'"));
}

#[test]
fn direct_cli_engine_maps_every_standalone_flag() {
    use gaudium::engine::option_support::DirectEngine;
    assert_eq!(direct_cli_engine(false, false, false, false, false, false, false, false), None);
    assert_eq!(direct_cli_engine(true, false, false, false, false, false, false, false), Some(DirectEngine::Inkling2));
    assert_eq!(direct_cli_engine(false, true, false, false, false, false, false, false), Some(DirectEngine::Gemma4));
    assert_eq!(direct_cli_engine(false, true, true, false, false, false, false, false), Some(DirectEngine::Gemma4Check));
    assert_eq!(direct_cli_engine(false, false, false, true, false, false, false, false), Some(DirectEngine::MuseGlimmer));
    assert_eq!(direct_cli_engine(false, false, false, false, true, false, false, false), Some(DirectEngine::Qwen3));
    assert_eq!(direct_cli_engine(false, false, false, false, true, true, false, false), Some(DirectEngine::Qwen3Embed));
    assert_eq!(direct_cli_engine(false, false, false, false, false, false, true, false), Some(DirectEngine::Qwen4));
    assert_eq!(direct_cli_engine(false, false, false, false, false, false, false, true), Some(DirectEngine::NemoChonk));
}

#[test]
fn the_first_stop_limit_holds_and_every_one_is_checked() {
    use super::options::note_stop_limit;
    let secs = std::time::Duration::from_secs;
    let mut held = None;
    note_stop_limit(&mut held, "320").unwrap();
    note_stop_limit(&mut held, "5").unwrap();
    assert_eq!(held, Some(secs(320)), "the limit is set once, by the first");
    for bad in ["oops", "", "-1", "18446744073709551615"] {
        assert!(note_stop_limit(&mut held, bad).unwrap_err().contains("--stop-limit expects"), "{bad}");
    }
    assert_eq!(held, Some(secs(320)));
    let mut held = None;
    note_stop_limit(&mut held, "5").unwrap();
    assert_eq!(held, Some(secs(5)));
}

/// A parser of the options `--text <value>` and `--flag`, as the commands write theirs.
fn toy(args: &[String], turn: &mut super::Turn) -> Result<&'static str, String> {
    let mut i = 0;
    while i < args.len() {
        if turn.reads(args, i) {
            return Ok("help");
        }
        match args[i].as_str() {
            "--help" | "-h" | "--toy" | "--flag" => {}
            "--text" => i += 1,
            other => return Err(format!("unknown {other}")),
        }
        i += 1;
    }
    turn.begin().map(|_| "began")
}

#[test]
fn a_command_is_named_by_an_option_of_its_own_parser_never_by_a_value() {
    let began = std::cell::Cell::new(0);
    let read = |line: &str| {
        let args: Vec<String> = line.split(' ').map(str::to_string).collect();
        let mut turn = super::Turn::new(|mode, _| {
            assert_eq!(mode, Some("--toy"));
            began.set(began.get() + 1);
            true
        });
        turn.offer(&["--toy"], |turn| toy(&args, turn))
    };
    for line in ["--toy", "--flag --toy", "--text --flag --toy", "--toy --text --help", "--text -h --toy"] {
        let before = began.get();
        assert_eq!(read(line), Some(Ok("began")), "{line}");
        assert_eq!(began.get(), before + 1, "{line}");
    }
    // not its command: the name is a value, is missing, or stands behind what it cannot read
    for line in ["--text --toy", "--flag", "--help", "--other --toy", "--text"] {
        assert_eq!(read(line), None, "{line}");
    }
    for line in ["--toy --help", "--help --toy", "--flag -h --text x --toy", "--toy --help --other"] {
        assert_eq!(read(line), Some(Ok("help")), "{line}");
    }
    assert_eq!(read("--toy --other"), Some(Err("unknown --other".into())));
    assert_eq!(began.get(), 5, "only a command that is named and not asked for help begins");
}

#[test]
fn a_command_read_by_place_is_asked_for_help_anywhere_but_in_its_text() {
    let asks = |line: &str| super::turn::help_by_place(&line.split(' ').map(str::to_string).collect::<Vec<_>>());
    for line in ["gaudium --help", "gaudium -h", "gaudium --inspect-model dir --help", "gaudium --probe-copy 1 -h", "gaudium --tokenize --help", "gaudium --tokenize dir text --help", "gaudium --detokenize dir --help"] {
        assert!(asks(line), "{line}");
    }
    for line in ["gaudium", "gaudium --doctor", "gaudium --tokenize dir --help", "gaudium --tokenize dir -h", "gaudium --tokenize dir --help --bogus", "gaudium --inspect-model dir"] {
        assert!(!asks(line), "{line}");
    }
}

#[test]
fn a_line_no_parser_took_asks_for_help_only_where_help_is_no_value() {
    let asked = |line: &str, placed: bool| {
        let args: Vec<String> = line.split(' ').map(str::to_string).collect();
        let mut turn = super::Turn::new(|_, _| unreachable!("no command begins"));
        assert_eq!(turn.offer(&["--toy"], |turn| toy(&args[1..], turn)), None, "{line}");
        turn.asked_without_a_parser(&args, placed)
    };
    // the first word, an option of a parser that read the whole line, a command by place
    for (line, placed) in [("gaudium --help --other", false), ("gaudium --flag --help", false), ("gaudium --text x -h", false), ("gaudium --other dir --help", true)] {
        assert!(asked(line, placed), "{line}");
    }
    // a value, a line the parser could not read to its end, a first word that is no command
    for line in ["gaudium --text --help", "gaudium --text --help --other", "gaudium --flag --help --other", "gaudium --other --help", "gaudium --flag", "gaudium"] {
        assert!(!asked(line, false), "{line}");
    }
}

#[test]
fn help_among_handed_on_options_is_read_by_their_parser() {
    let asked = |line: &str| {
        let args: Vec<String> = line.split(' ').filter(|word| !word.is_empty()).map(str::to_string).collect();
        super::Turn::forwarded(|turn| toy(&args, turn))
    };
    // (help that is read before what the parser refuses is help, as in a line of its own)
    for line in ["--help", "--flag -h", "--text x --help", "--text --help -h", "--help --other"] {
        assert_eq!(asked(line), Ok(true), "{line}");
    }
    for line in ["", "--flag", "--text --help", "--text -h --flag", "--toy --text x"] {
        assert_eq!(asked(line), Ok(false), "{line}");
    }
    // what the parser refuses is refused before the command they are handed to starts
    for line in ["--other", "--other --help", "--flag --other -h"] {
        assert_eq!(asked(line), Err("unknown --other".into()), "{line}");
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn parse_front_defers_load_threads_until_setup_and_keeps_last_value() {
    use gaudium::engine::direct_load::packing;
    use std::ffi::OsString;
    use std::process::Command;
    const CASE_VAR: &str = "CLI_LOAD_THREADS_ISOLATED_CASE";
    const TEST_NAME: &str = "cli::tests::parse_front_defers_load_threads_until_setup_and_keeps_last_value";

    let vec_args = |items: &[&str]| items.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    if let Ok(case) = std::env::var(CASE_VAR) {
        match case.as_str() {
            "help_and_refusals_leave_unset" => {
                let mut args = vec_args(&["gaudium", "--load-threads", "4", "--help"]);
                let setup = super::options::parse_front(&mut args);
                assert!(setup.is_some());
                assert_eq!(args, ["gaudium", "--help"]);
                assert_eq!(packing::configured(), None);
                assert_eq!(std::env::var_os(packing::ENV), Some(OsString::from("17")));

                let mut version_args = vec_args(&["gaudium", "--load-threads", "4", "--version"]);
                assert!(super::options::parse_front(&mut version_args).is_none());
                assert_eq!(packing::configured(), None);
                assert_eq!(std::env::var_os(packing::ENV), Some(OsString::from("17")));

                // Genuine help behind --serve with repeated --stop-limit never runs setup.
                let mut serve_args = vec_args(&[
                    "gaudium",
                    "--load-threads",
                    "4",
                    "--serve",
                    "--stop-limit",
                    "320",
                    "--stop-limit",
                    "5",
                    "--help",
                ]);
                let setup = super::options::parse_front(&mut serve_args).unwrap();
                let mut turn = super::Turn::new(setup);
                assert_eq!(
                    turn.offer(&["--serve"], |turn| super::run_serve(&serve_args[1..], turn)),
                    Some(Ok(()))
                );
                assert_eq!(packing::configured(), None);
                assert_eq!(std::env::var_os(packing::ENV), Some(OsString::from("17")));

                // Invalid repeated --stop-limit behind --load-threads fails before setup runs.
                let mut bad_stop = vec_args(&[
                    "gaudium",
                    "--load-threads",
                    "4",
                    "--serve",
                    "--stop-limit",
                    "320",
                    "--stop-limit",
                    "oops",
                ]);
                let setup = super::options::parse_front(&mut bad_stop).unwrap();
                let mut turn = super::Turn::new(setup);
                let err = turn
                    .offer(&["--serve"], |turn| super::run_serve(&bad_stop[1..], turn))
                    .unwrap()
                    .unwrap_err();
                assert!(err.contains("--stop-limit expects"), "{err}");
                assert_eq!(packing::configured(), None);
                assert_eq!(std::env::var_os(packing::ENV), Some(OsString::from("17")));

                for (extra, reason) in [
                    (&[][..], "missing --kernels"),
                    (&["--kernels", "absent", "--card-queue", "unused", "--idle-park", "1"], "--idle-park and --card-queue"),
                ] {
                    let mut args = vec_args(&["gaudium", "--load-threads", "4", "--serve", "--model", "m=absent", "--profile-steps", "0-1"]);
                    args.extend(vec_args(extra));
                    let setup = super::options::parse_front(&mut args).unwrap();
                    let mut turn = super::Turn::new(setup);
                    let err = turn.offer(&["--serve"], |turn| super::run_serve(&args[1..], turn)).unwrap().unwrap_err();
                    assert!(err.contains(reason), "{err}");
                    assert_eq!(packing::configured(), None);
                    assert_eq!(std::env::var_os("HABANA_PROFILE"), None);
                }

                let mut calibration = vec_args(&[
                    "gaudium", "--load-threads", "4", "--fp8-calibrate",
                    "--model", "unused-model", "--kernels", "unused-kernels",
                    "--check", "unused-table", "--out", "unused-output",
                ]);
                let setup = super::options::parse_front(&mut calibration).unwrap();
                let mut turn = super::Turn::new(setup);
                let err = turn
                    .offer(&["--fp8-calibrate"], |turn| super::run_fp8_calibrate(&calibration[1..], turn))
                    .unwrap()
                    .unwrap_err();
                assert!(err.contains("--check measures a table and writes none"), "{err}");
                assert_eq!(packing::configured(), None);
                assert_eq!(std::env::var_os(packing::ENV), Some(OsString::from("17")));
            }
            "setup_applies_last_without_env_mutation" => {
                let generate = [
                    "--generate", "--q3-direct", "unused-h6", "--model", "/dev/null/unused-model",
                    "--kernels", "unused-kernels", "--prompt", "hi",
                ];
                let mut args = vec_args(&["gaudium", "--load-threads", "4", "--load-threads", "9"]);
                args.extend(generate.map(str::to_string));
                let setup = super::options::parse_front(&mut args).unwrap();
                assert_eq!(args[1..], generate);
                assert_eq!(packing::configured(), None);
                assert_eq!(std::env::var_os(packing::ENV), Some(OsString::from("17")));
                let mut turn = super::Turn::new(setup);
                let err = turn
                    .offer(&["--generate"], |turn| super::run_generate(&args[1..], turn))
                    .unwrap()
                    .unwrap_err();
                assert!(err.contains("no tokenizer"), "{err}");
                assert_eq!(packing::configured(), Some(9));
                assert_eq!(
                    std::env::var_os(packing::ENV),
                    Some(OsString::from("17")),
                    "setup must never mutate the process environment"
                );
            }
            other => panic!("unknown isolated case: {other}"),
        }
        return;
    }

    for case in ["help_and_refusals_leave_unset", "setup_applies_last_without_env_mutation"] {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args(["--exact", TEST_NAME, "--nocapture"])
            .env_clear()
            .env(CASE_VAR, case)
            .env(packing::ENV, "17");
        if let Some(lib_path) = std::env::var_os("LD_LIBRARY_PATH") {
            cmd.env("LD_LIBRARY_PATH", lib_path);
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "case {case} failed: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }
}

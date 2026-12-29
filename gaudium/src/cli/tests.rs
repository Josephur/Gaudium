//! Unit tests for CLI option parsing, calibration, and teacher-forcing helpers.

use gaudium::engine::fp8_graph::WeightPrecision;
use super::commands::calibration_ctx;
use super::options::{
    check_direct_options, check_forced, logprob_line, parse_force_tokens,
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
        "--model", dir.to_str().unwrap(), "--kernels", "kernels", "--q3-direct", "h6",
        "--check", path.to_str().unwrap(), "--prompt-file", dir.join("missing").to_str().unwrap(),
    ].map(str::to_string);
    let error = super::run_fp8_calibrate(&args).unwrap_err();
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
fn standalone_generate_rejects_in_process_pci_before_fp8_calibration() {
    if std::env::var_os("TEST_STANDALONE_GEN_PCI_ALONE").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .env("TEST_STANDALONE_GEN_PCI_ALONE", "1")
            .env("GAUDIUM_CARDS", "02:00.0")
            .env("GAUDIUM_CARD_LAUNCH", "true --only {pci} --")
            .env_remove("GAUDIUM_FP8_ACT")
            .args(["--exact", std::thread::current().name().unwrap()])
            .output()
            .unwrap();
        assert!(
            out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
            "{out:?}"
        );
        return;
    }

    let dir = std::env::temp_dir().join(format!("gaudium-gen-pci-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // Minimal Qwen3 checkpoint config + tokenizer, FP8 requested without an activation scale table.
    std::fs::write(
        dir.join("config.json"),
        r#"{
            "model_type": "qwen3",
            "hidden_size": 1024,
            "intermediate_size": 3072,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "vocab_size": 256,
            "max_position_embeddings": 8192,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0
        }"#,
    )
    .unwrap();
    let mut vocab = Vec::with_capacity(256);
    let mut extra = 0u32;
    for b in 0u32..256 {
        let cp = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
            b
        } else {
            let v = 256 + extra;
            extra += 1;
            v
        };
        let s = char::from_u32(cp).unwrap().to_string();
        vocab.push(format!("{}: {b}", gaudium::json::quote_json(&s)));
    }
    std::fs::write(
        dir.join("tokenizer.json"),
        format!(
            r#"{{"model": {{"type": "BPE", "vocab": {{{}}}, "merges": []}}, "added_tokens": []}}"#,
            vocab.join(", ")
        ),
    )
    .unwrap();

    let args = [
        "--generate",
        "--model",
        dir.to_str().unwrap(),
        "--kernels",
        dir.to_str().unwrap(),
        "--q3-direct",
        "h6",
        "--precision",
        "fp8",
        "--prompt-ids",
        "0,1",
    ]
    .map(str::to_string);
    let err = super::run_generate(&args, true).unwrap_err();
    let fp8_dir_created = dir.join("fp8").exists();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        err.contains("in-process Direct load cannot honor --cards / GAUDIUM_CARDS")
            && err.contains("02:00.0"),
        "expected placement refusal before first_scales::ensure: {err}"
    );
    assert!(!fp8_dir_created, "first_scales::ensure must not create fp8/ before placement is checked");
}

#[test]
fn standalone_generate_rejects_multi_card_gemma4_before_fp8_calibration() {
    if std::env::var_os("TEST_STANDALONE_G4_MULTI_PCI_ALONE").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .env("TEST_STANDALONE_G4_MULTI_PCI_ALONE", "1")
            .env("GAUDIUM_CARDS", "01:00.0,02:00.0")
            .env("GAUDIUM_CARD_LAUNCH", "true --only {pci} --")
            .env_remove("GAUDIUM_FP8_ACT")
            .args(["--exact", std::thread::current().name().unwrap()])
            .output()
            .unwrap();
        assert!(
            out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
            "{out:?}"
        );
        return;
    }

    let dir = std::env::temp_dir().join(format!("gaudium-g4-multi-pci-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let types: Vec<&str> = (0..42)
        .map(|l| if (l + 1) % 6 == 0 { "\"full_attention\"" } else { "\"sliding_attention\"" })
        .collect();
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{
              "architectures": ["Gemma4ForConditionalGeneration"],
              "model_type": "gemma4",
              "tie_word_embeddings": true,
              "eos_token_id": [1, 106],
              "text_config": {{
                "model_type": "gemma4_text",
                "vocab_size": 262144, "num_hidden_layers": 42,
                "head_dim": 256, "global_head_dim": 512, "final_logit_softcapping": 30.0,
                "rms_norm_eps": 1e-06,
                "layer_types": [{}],
                "rope_parameters": {{
                    "sliding_attention": {{"rope_theta": 10000.0, "rope_type": "default"}},
                    "full_attention": {{"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}}
                }},
                "hidden_size": 2560, "intermediate_size": 10240, "num_attention_heads": 8,
                "num_key_value_heads": 2, "num_global_key_value_heads": null, "sliding_window": 512,
                "attention_k_eq_v": false, "hidden_size_per_layer_input": 256,
                "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 18,
                "max_position_embeddings": 131072
              }}
            }}"#,
            types.join(", ")
        ),
    )
    .unwrap();
    let mut vocab = Vec::with_capacity(256);
    let mut extra = 0u32;
    for b in 0u32..256 {
        let cp = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
            b
        } else {
            let v = 256 + extra;
            extra += 1;
            v
        };
        let s = char::from_u32(cp).unwrap().to_string();
        vocab.push(format!("{}: {b}", gaudium::json::quote_json(&s)));
    }
    std::fs::write(
        dir.join("tokenizer.json"),
        format!(
            r#"{{"model": {{"type": "BPE", "vocab": {{{}}}, "merges": []}}, "added_tokens": []}}"#,
            vocab.join(", ")
        ),
    )
    .unwrap();

    let args = [
        "--generate",
        "--model",
        dir.to_str().unwrap(),
        "--kernels",
        dir.to_str().unwrap(),
        "--g4-direct",
        "h6",
        "--precision",
        "fp8",
        "--prompt-ids",
        "0,1",
    ]
    .map(str::to_string);
    let err = super::run_generate(&args, true).unwrap_err();
    let fp8_dir_created = dir.join("fp8").exists();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        err.contains("single-worker Direct load cannot honor 2 cards")
            && err.contains("01:00.0,02:00.0"),
        "expected multi-card single-worker refusal before first_scales::ensure: {err}"
    );
    assert!(!fp8_dir_created, "first_scales::ensure must not create fp8/ before placement is checked");
}

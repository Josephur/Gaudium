//! Tests of the vision suite's commands and judging.

use std::path::{Path, PathBuf};

use crate::decisions::{vs_method_opt_in, vs_row_verdict, vs_suite_ok, VsIdentity};

use gaudium_engine_alias::DirectEngine;
use super::runner::{row_runtime, selected};
use super::*;

use crate::engine::option_support as gaudium_engine_alias;


#[test]
fn direct_taps_and_steering_reach_each_live_row() {
    let taps = crate::nic::options::Options {
        recorder: true,
        radar: true,
        radar_layer: Some(3),
        probes_file: Some("fallback".into()),
        probes_by_model: vec![("small".into(), "own".into())],
        steer_by_model: vec![("large".into(), "direction".into())],
        ..Default::default()
    };
    let small = row_runtime(&taps, "small", Some(DirectEngine::Qwen3)).unwrap();
    assert_eq!(
        small,
        [
            "--context-radar",
            "--context-radar-layer",
            "3",
            "--mind-reader",
            "own",
        ]
    );
    let large = row_runtime(&taps, "large", Some(DirectEngine::Gemma4)).unwrap();
    assert!(large
        .windows(4)
        .any(|a| a == ["--mind-reader", "fallback", "--steer", "direction"]));
    // Qwen4 Direct vision rows reject NIC taps and steering upfront.
    let q4_err = row_runtime(&taps, "qwen4-35b-a3b-bf16", Some(DirectEngine::Qwen4)).unwrap_err();
    assert!(q4_err.contains("--q4-direct-nic"), "{q4_err}");
}

#[test]
fn suite_default_emits_no_front_options() {
    let taps = crate::nic::options::Options::default();
    assert!(row_runtime(&taps, "small", Some(DirectEngine::Qwen3)).unwrap().is_empty());
    assert!(row_runtime(&taps, "qwen4-35b-a3b-bf16", Some(DirectEngine::Qwen4)).unwrap().is_empty());
}

fn tracked_suite() -> Suite {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vision_suite/suite.json");
    Suite::load(&p).unwrap()
}

#[test]
fn tracked_suite_file_is_complete() {
    let s = tracked_suite();
    for c in &s.cases {
        for img in &c.images {
            for m in &s.models {
                let p = s.image_path(m.image(img));
                assert!(p.is_file(), "{}", p.display());
            }
        }
    }
    // greedy first (the after request's first setting), then a seeded sampled setting
    assert_eq!(s.samplings[0], "0");
    assert!(s.samplings.len() >= 2);
    // the methods every row of a model carries: each Qwen3.8-27B row every drafter of its
    // family, the mixture-of-experts row both of its drafters, each Gemma 4 row its size's
    // -assistant drafter, all of them K=0
    for m in &s.models {
        let names: Vec<&str> = m.methods.iter().map(|k| k.name.as_str()).collect();
        let wants: &[&str] = if m.model.starts_with("gemma-4-") {
            &["k0", "assistant"]
        } else if m.model == "Qwen3.6-35B-A3B-FP8" {
            &["k0", "dflash2", "mtp-chain"]
        } else if m.model == "Qwen4-35B-A3B" {
            &["k0", "dflash2", "mtp", "df2-mtpg"]
        } else {
            assert_eq!(m.model, "Qwen3.8-27B", "{}", m.name);
            &["k0", "dspine", "dflash2", "mtp-chain", "mtp-tree"]
        };
        for want in wants {
            assert!(names.contains(want), "{}: {want}", m.name);
        }
        // only the draft tree may fork (opt-in); Qwen MTP and Wave --mtp-gate rows are visibly deferred (#784)
        for k in &m.methods {
            assert_eq!(k.opt_in(), k.name == "mtp-tree", "{}", k.name);
            let expect_deferred = matches!(k.name.as_str(), "mtp-chain" | "mtp-tree" | "mtp" | "df2-mtpg");
            assert_eq!(k.is_deferred(), expect_deferred, "{}/{}", m.name, k.name);
            if expect_deferred {
                assert!(
                    k.deferred.as_deref().is_some_and(|why| why.contains("#784")),
                    "{}/{}: {:?}",
                    m.name,
                    k.name,
                    k.deferred
                );
            }
            if m.model == "Qwen4-35B-A3B" && !k.is_deferred() {
                // The BF16 Wave shapes answer needs 222 tokens including EOS.
                let opts = SuiteOptions {
                    models_dir: Some(PathBuf::from("/models")),
                    ..Default::default()
                };
                let args = child_args(&s, &opts, m, k, Path::new("/out/r")).unwrap();
                let budget = args.windows(2).rfind(|w| w[0] == "--max-new").unwrap();
                assert!(budget[1].parse::<usize>().unwrap() >= 222, "{}", k.name);
            }
        }
    }
    // a case whose second image span crosses the first 512-row prefill tile (and the MTP
    // row 511, which embeds slot 512): with a few template tokens in front, the first image
    // ends well before row 512 and the second one well after it
    let two = s.cases.iter().find(|c| c.images.len() == 2).unwrap();
    let vs = crate::vision::test_util::qwen38_vision_spec();
    let tokens: Vec<usize> = two
        .images
        .iter()
        .map(|p| {
            let bytes = std::fs::read(s.image_path(p)).unwrap();
            let limits = crate::vision::decode::DecodeLimits {
                max_pixels: 64_000_000,
            };
            let rgb = crate::vision::decode::decode_image(&bytes, &limits).unwrap();
            crate::vision::preprocess::prepare_image(&rgb, &vs)
                .unwrap()
                .n_tokens()
        })
        .collect();
    assert_eq!(tokens, vec![300, 300]);
    // `<|im_start|>user\n<|vision_start|>` before the first, `<|vision_end|><|vision_start|>`
    // between them: the second span starts near row 306
    let start2 = 4 + tokens[0] + 2;
    assert!(start2 + 32 < 512 && start2 + tokens[1] > 512 + 32);
}

#[test]
fn child_command_carries_every_request_and_check() {
    let s = tracked_suite();
    let opts = SuiteOptions {
        models_dir: Some(PathBuf::from("/models")),
        kernels: Some(PathBuf::from("/k")),
        h6: Some(PathBuf::from("/h6/coeffs.bin")),
        ..Default::default()
    };
    let row = &s.models[0];
    let k = row.methods.iter().find(|k| k.name == "dspine").unwrap();
    let a = child_args(&s, &opts, row, k, Path::new("/out/r")).unwrap();
    assert_eq!(a[..3], ["--generate", "--model", "/models/Qwen3.8-27B"]);
    assert!(a.windows(2).any(|w| w == ["--h6", "/h6/coeffs.bin"]));
    let pos = |f: &str| a.iter().position(|x| x == f).unwrap();
    assert!(a.iter().any(|x| x == "/models/Qwen3.8-27B-DSpine-b16"));
    assert_eq!(a.iter().filter(|x| *x == "--also-prompt-file").count(), s.cases.len());
    assert_eq!(a.iter().filter(|x| *x == "--sampling").count(), s.samplings.len());
    // images follow the request they belong to; the text request runs first and last
    assert!(pos("--prompt-file") < pos("--also-prompt-file"));
    assert!(pos("--also-prompt-file") < pos("--image"));
    assert_eq!(a[pos("--prompt-file") + 1], a[pos("--after-prompt-file") + 1]);
    assert!(a.contains(&"--compare-k0".to_string()) && a.contains(&"--dump-tokens".to_string()));
    // a model's own picture replaces the case's, for that model only
    assert!(a.iter().any(|x| x.ends_with("/number.png")));
    let moe = s.models.iter().find(|m| m.name == "qwen3.6-35b-a3b-fp8").unwrap();
    let b = child_args(&s, &opts, moe, &moe.methods[0], Path::new("/out/r")).unwrap();
    assert!(b.iter().any(|x| x.ends_with("/number-960.png")));
    assert!(!b.iter().any(|x| x.ends_with("/number.png")));
    // a relative model or {models} without a models directory is refused
    let none = SuiteOptions::default();
    assert!(child_args(&s, &none, row, k, Path::new("/out/r")).is_err());
}

#[test]
fn qwen4_child_command_matches_direct_cli_capabilities() {
    let s = tracked_suite();
    let opts = SuiteOptions {
        models_dir: Some(PathBuf::from("/models")),
        kernels: Some(PathBuf::from("/k")),
        h6: Some(PathBuf::from("/h6/coeffs.bin")),
        cache_dir: Some(PathBuf::from("/cache")),
        ..Default::default()
    };
    let q4 = s.models.iter().find(|m| m.name == "qwen4-35b-a3b-bf16").unwrap();

    // K=0: trailing text check uses --also-prompt-file, omits --after-prompt-file, --compare-k0, and --cache-dir
    let k0 = q4.methods.iter().find(|k| k.name == "k0").unwrap();
    let c0 = child_command(&s, &opts, q4, k0, Path::new("/out/q4-k0")).unwrap();
    assert_eq!(c0.engine, Some(DirectEngine::Qwen4));
    assert_eq!(
        c0.plan,
        RowPlan {
            compare_k0: false,
            after_request_index: Some(s.n_requests()),
            supports_cache_dir: false,
            opt_in_forks: None,
        }
    );
    assert!(!c0.args.contains(&"--after-prompt-file".to_string()));
    assert!(!c0.args.contains(&"--compare-k0".to_string()));
    assert!(!c0.args.contains(&"--cache-dir".to_string()));
    assert_eq!(
        c0.args.iter().filter(|x| *x == "--also-prompt-file").count(),
        s.cases.len() + 1
    );
    assert_eq!(
        c0.args.windows(2).rfind(|w| w[0] == "--also-prompt-file").unwrap()[1],
        "/out/q4-k0/text.txt"
    );

    // DFlash2: trailing text check uses --also-prompt-file, keeps --compare-k0, omits --after-prompt-file and --cache-dir
    let df2 = q4.methods.iter().find(|k| k.name == "dflash2").unwrap();
    let c1 = child_command(&s, &opts, q4, df2, Path::new("/out/q4-df2")).unwrap();
    assert_eq!(c1.engine, Some(DirectEngine::Qwen4));
    assert_eq!(
        c1.plan,
        RowPlan {
            compare_k0: true,
            after_request_index: Some(s.n_requests()),
            supports_cache_dir: false,
            opt_in_forks: None,
        }
    );
    assert!(!c1.args.contains(&"--after-prompt-file".to_string()));
    assert!(c1.args.contains(&"--compare-k0".to_string()));
    assert!(!c1.args.contains(&"--cache-dir".to_string()));
    assert_eq!(
        c1.args.iter().filter(|x| *x == "--also-prompt-file").count(),
        s.cases.len() + 1
    );

    // Extra --q4-direct-nic is refused when parsed by a flag parser (the binary CLI supplies the
    // real `--generate` parser; see `cli::tests::vision_suite_qwen4_planning_*`).
    let mut bad_opts = opts.clone();
    bad_opts.extra = vec!["--q4-direct-nic".into(), "/nic".into()];
    bad_opts.parse_generate_flags = Some(|_| Ok(vec!["--q4-direct-nic".into()]));
    let err = child_command(&s, &bad_opts, q4, df2, Path::new("/out/q4-df2")).unwrap_err();
    assert!(err.contains("--q4-direct-nic"), "{err}");
}

#[test]
fn judge_supports_qwen4_k0_and_also_prompt_after_check() {
    let mut s = tracked_suite();
    s.cases.truncate(1);
    s.samplings = vec!["0".into(), "0.7:20:0.95:0:7".into()];
    s.text_expect = vec![vec!["paris".into()]];
    s.cases[0].expect = vec![vec!["red".into()], vec!["circle".into(), "disc".into()]];
    let k0 = Method {
        name: "k0".into(),
        args: Vec::new(),
        opt_in_forks: false,
        deferred: None,
    };
    let decode = |ids: &[i32]| -> String {
        match ids.first() {
            Some(1) => "Paris.".into(),
            Some(5) => "A red disc.".into(),
            _ => "Lyon".into(),
        }
    };
    let stderr = "\
[gaudium] request 0: prompt_tokens=20 sampling: greedy
TOKENS: [1, 2, 3]
[gaudium] request 0: prompt_tokens=20 sampling: T=0.7 seed 7
TOKENS: [1, 2, 4]
[gaudium] request 1: prompt_tokens=300 sampling: greedy
TOKENS: [5, 6]
[gaudium] request 1: prompt_tokens=300 sampling: T=0.7 seed 7
TOKENS: [5, 8]
[gaudium] request 2: prompt_tokens=20 sampling: greedy
TOKENS: [1, 2, 3]
[gaudium] request 2: prompt_tokens=20 sampling: T=0.7 seed 7
TOKENS: [1, 2, 4]
";
    let mut rep = parse_child_stderr(stderr);
    let plan = RowPlan {
        compare_k0: false,
        after_request_index: Some(s.n_requests()),
        supports_cache_dir: false,
        opt_in_forks: None,
    };
    let r = judge_with_plan(&s, &k0, &rep, plan, &decode);
    assert!(r.pass && r.identity_ok && r.after_ok, "{r:?}");
    assert_eq!(r.identity, (0, 0));
    assert_eq!(r.semantic, (4, 4));
    assert!(table_line(&r).contains("      -"));

    // State left behind in the trailing --also-prompt-file fails after_ok.
    rep.runs.get_mut(&(2, 1)).unwrap().tokens = Some(vec![1, 2, 9]);
    let bad_after = judge_with_plan(&s, &k0, &rep, plan, &decode);
    assert!(!bad_after.pass && !bad_after.after_ok, "{bad_after:?}");

    // With compare_k0=true (Qwen4 DFlash2), missing identity reports fail.
    rep.runs.get_mut(&(2, 1)).unwrap().tokens = Some(vec![1, 2, 4]);
    let df2_plan = RowPlan {
        compare_k0: true,
        after_request_index: Some(s.n_requests()),
        supports_cache_dir: false,
        opt_in_forks: None,
    };
    assert!(!judge_with_plan(&s, &k0, &rep, df2_plan, &decode).pass);
    for r_idx in 0..=2 {
        for s_idx in 0..2 {
            rep.runs.get_mut(&(r_idx, s_idx)).unwrap().identity = Some(IdentityLine::Identical);
        }
    }
    let ok_df2 = judge_with_plan(&s, &k0, &rep, df2_plan, &decode);
    assert!(ok_df2.pass && ok_df2.identity == (6, 6) && ok_df2.after_ok, "{ok_df2:?}");
}

const STDERR: &str = "\
[gaudium] request 0: prompt_tokens=20 sampling: greedy
[gaudium] K=0 reference: plain | prefill 10.0 ms | decode: 5 tok in 10.0 ms (1 tok/s, 1 ms/step)
TOKENS: [1, 2, 3]
[gaudium] method: dspine K=7,15 | launches: 2 | tokens/launch: 1.500 | ms/launch: 20.00 | drafts accepted: 4/14 (28.6%)
[gaudium] IDENTITY vs K=0 (greedy): identical, 3 tokens
[gaudium] request 0: prompt_tokens=20 sampling: T=0.7 seed 7
TOKENS: [1, 2, 4]
[gaudium] IDENTITY vs K=0 (T=0.7): identical, 3 tokens
[gaudium] request 1: prompt_tokens=300 sampling: greedy
TOKENS: [5, 6]
[gaudium] IDENTITY vs K=0 (greedy): FIRST DIVERGENCE at generated index 1: K=0 7 vs speculative 6 (of 2 / 2 tokens)
[gaudium] FORK TRACE at generated index 1: K=0 token 7 logit 21.3750 vs the run's token 6 logit 21.2500 (margin 0.1250 BF16 logits)
[gaudium] FORK TRACE done: the run's 2 tokens replayed on the K=0 loop, 1 disagreement(s)
[gaudium] request 1: prompt_tokens=300 sampling: T=0.7 seed 7
TOKENS: [5, 8]
[gaudium] IDENTITY vs K=0 (T=0.7): LENGTH DIFFERS (K=0 3 tokens, speculative 2), common prefix identical
AFTER TOKENS: [1, 2, 3]
[gaudium] text after image: prefill 20 tok
AFTER TOKENS: [1, 2, 4]
";

#[test]
fn child_report_is_parsed_per_request_and_setting() {
    let r = parse_child_stderr(STDERR);
    assert_eq!(r.runs.len(), 4);
    let a = &r.runs[&(0, 0)];
    assert_eq!(a.tokens, Some(vec![1, 2, 3]));
    assert_eq!(a.identity, Some(IdentityLine::Identical));
    assert_eq!(a.drafts, Some((4, 14)));
    assert_eq!(a.tokens_per_launch, Some(1.5));
    assert_eq!(r.runs[&(0, 1)].tokens, Some(vec![1, 2, 4]));
    assert_eq!(
        r.runs[&(1, 0)].identity,
        Some(IdentityLine::Diverged {
            index: 1,
            traces: vec![(1, 21.375, 21.25)],
            replayed: true,
        })
    );
    assert_eq!(r.runs[&(1, 1)].identity, Some(IdentityLine::LengthDiffers));
    assert_eq!(r.after, vec![vec![1, 2, 3], vec![1, 2, 4]]);
}

#[test]
fn only_a_traced_tie_within_one_bf16_step_is_a_tie() {
    // BF16 has 8 significant bits: logits in [16, 32) step by 1/8
    assert_eq!(bf16_ulp(21.375), 0.125);
    assert_eq!(bf16_ulp(-3.0), 1.0 / 64.0);
    let fork = |traces: Vec<(usize, f64, f64)>, replayed: bool| IdentityLine::Diverged {
        index: 3,
        traces,
        replayed,
    };
    let c = |t: Vec<(usize, f64, f64)>| classify(Some(&fork(t, true)));
    assert_eq!(c(vec![(3, 21.375, 21.25)]), VsIdentity::VsTracedTie);
    assert_eq!(c(vec![(3, 21.375, 21.375)]), VsIdentity::VsTracedTie);
    assert_eq!(c(vec![(3, 21.5, 21.25)]), VsIdentity::VsFork);
    // every later disagreement along the run's stream must be a tie too
    assert_eq!(
        c(vec![(3, 21.375, 21.25), (9, 12.0, 11.9921875)]),
        VsIdentity::VsTracedTie
    );
    assert_eq!(c(vec![(3, 21.375, 21.25), (9, 12.0, 10.0)]), VsIdentity::VsFork);
    // the first divergence itself must be traced, and the replay must have completed
    assert_eq!(c(vec![(5, 21.375, 21.25)]), VsIdentity::VsFork);
    assert_eq!(c(vec![]), VsIdentity::VsFork);
    assert_eq!(
        classify(Some(&fork(vec![(3, 21.375, 21.25)], false))),
        VsIdentity::VsFork
    );
    assert_eq!(classify(Some(&IdentityLine::LengthDiffers)), VsIdentity::VsFork);
    assert_eq!(classify(None), VsIdentity::VsMissing);
}

#[test]
fn the_verified_verdicts_pass_when_everything_held() {
    // the laws seal only what never passes; these pin today's passing cases
    assert!(vs_method_opt_in(true, true));
    assert!(vs_row_verdict(true, true));
    assert!(vs_suite_ok(3, 3, true));
    assert!(!vs_suite_ok(3, 2, true) && !vs_suite_ok(0, 0, true));
}

#[test]
fn a_row_needs_identity_answers_and_a_clean_after_request() {
    let mut s = tracked_suite();
    s.cases.truncate(1);
    s.samplings = vec!["0".into(), "0.7:20:0.95:0:7".into()];
    s.text_expect = vec![vec!["paris".into()]];
    s.cases[0].expect = vec![vec!["red".into()], vec!["circle".into(), "disc".into()]];
    let exact = Method {
        name: "dspine".into(),
        args: Vec::new(),
        opt_in_forks: false,
        deferred: None,
    };
    let tree = Method {
        opt_in_forks: true,
        args: vec!["--spec".into(), "mtp".into(), "--tree".into(), "4:1-2@2".into()],
        ..exact.clone()
    };
    // a default method marked opt-in in the file is still held to identity
    let mislabelled = Method {
        opt_in_forks: true,
        ..exact.clone()
    };
    assert!(tree.opt_in() && !mislabelled.opt_in());
    let mme = Method {
        opt_in_forks: true,
        args: vec!["--gdn-verify".into(), "mme".into()],
        ..exact.clone()
    };
    assert!(mme.opt_in());
    let decode = |ids: &[i32]| -> String {
        match ids.first() {
            Some(1) => "Paris.".into(),
            Some(5) => "A red disc.".into(),
            _ => "Lyon".into(),
        }
    };
    let mut rep = parse_child_stderr(STDERR);
    // the traced tie of request 1 passes the tree, never the default method; the length
    // difference fails both
    let r = judge(&s, &exact, &rep, &decode);
    assert!(!r.pass && !r.identity_ok && r.after_ok);
    assert_eq!(r.identity, (2, 4));
    assert_eq!(r.semantic, (4, 4));
    rep.runs.get_mut(&(1, 1)).unwrap().identity = Some(IdentityLine::Identical);
    assert!(!judge(&s, &exact, &rep, &decode).pass);
    assert!(!judge(&s, &mislabelled, &rep, &decode).pass);
    let t = judge(&s, &tree, &rep, &decode);
    assert!(t.pass, "{t:?}");
    // a wrong answer fails the row even with identical streams
    let lyon = |_: &[i32]| -> String { "Lyon".into() };
    assert!(!judge(&s, &tree, &rep, &lyon).pass);
    // state left behind: the after request differs from the fresh engine's
    rep.after[1] = vec![1, 2, 5];
    assert!(!judge(&s, &tree, &rep, &decode).pass);
    // a missing after request fails too
    rep.after.truncate(1);
    assert!(!judge(&s, &tree, &rep, &decode).pass);
    // a run that never reported (the process died) fails
    let mut cut = parse_child_stderr(STDERR);
    cut.runs.remove(&(1, 1));
    assert!(!judge(&s, &tree, &cut, &decode).pass);
}

#[test]
fn answers_need_one_word_of_every_group() {
    let e: Expect = vec![
        vec!["red".into()],
        vec!["square".into(), "rectangle".into()],
    ];
    assert!(answer_ok("A RED Rectangle and more", &e));
    assert!(!answer_ok("A blue square", &e));
    assert!(!answer_ok("", &e));
}

#[test]
fn rows_are_selected_by_model_or_model_and_method() {
    assert!(selected(&[], "a", "k0"));
    let only = vec!["a".to_string(), "b/mtp-tree".to_string()];
    assert!(selected(&only, "a", "dspine"));
    assert!(selected(&only, "b", "mtp-tree"));
    assert!(!selected(&only, "b", "k0"));
}

#[test]
fn own_card_lock_refuses_cards_in_manifest_rows() {
    let mut suite = tracked_suite();
    let row = suite.models[0].clone();
    let method = row.methods[0].clone();
    let mut opts = SuiteOptions {
        models_dir: Some(PathBuf::from("/nonexistent-models")),
        own_card: true,
        ..Default::default()
    };
    let row_dir = Path::new("/tmp/gaudium-vs-own-card");
    assert!(child_command(&suite, &opts, &row, &method, row_dir).is_ok());

    let mut row_with_cards = row.clone();
    row_with_cards.args.extend(["--cards".into(), "01:00.0,02:00.0".into()]);
    let err = child_command(&suite, &opts, &row_with_cards, &method, row_dir).unwrap_err();
    assert!(err.contains("does not go together with --cards"), "{err}");

    suite.args.extend(["--cards".into(), "01:00.0".into()]);
    let err = child_command(&suite, &opts, &row, &method, row_dir).unwrap_err();
    assert!(err.contains("does not go together with --cards"), "{err}");

    opts.own_card = false;
    assert!(child_command(&suite, &opts, &row, &method, row_dir).is_ok());
}

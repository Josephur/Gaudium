//! Unit tests for CLI option parsing, calibration, and teacher-forcing helpers.

use gaudium::engine::fp8_graph::WeightPrecision;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use gaudium::engine::{qwen3::Qwen3Config, qwen4::direct::Options as Qwen4Options, GenEngine};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::path::Path;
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
        "--fp8-calibrate", "--model", dir.to_str().unwrap(), "--kernels", "kernels", "--q3-direct", "h6",
        "--check", path.to_str().unwrap(), "--prompt-file", dir.join("missing").to_str().unwrap(),
    ].map(str::to_string);
    let mut turn = super::Turn::new(None, Default::default(), |_, _| {
        panic!("turn.begin() ran on a foreign --check table");
    });
    let error = turn.offer(&["--fp8-calibrate"], |turn| super::run_fp8_calibrate(&args, turn)).unwrap().unwrap_err();
    fs::remove_dir_all(dir).unwrap();
    assert!(error.contains("read --check") && error.contains("different checkpoint"), "{error}");
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_calibration_writes_and_reports_only_after_a_clean_close() {
    use gaudium::engine::fp8_graph::ActCalibrator;
    use gaudium::engine::{GenParams, GenReport};
    use gaudium::model_spec::ModelSpec;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::{atomic::{AtomicBool, Ordering}, Arc, Mutex};

    #[derive(Clone, Copy, PartialEq)]
    enum Work { Whole, Fails, Cancelled, NoSite }

    /// Measures one site of largest value 1. Its drop checks that nothing was written before it.
    struct Measurer {
        spec: ModelSpec,
        work: Work,
        close_error: Option<&'static str>,
        teardown: Arc<Mutex<Option<String>>>,
        closed: Arc<AtomicBool>,
        out: PathBuf,
        before: Option<Vec<u8>>,
    }

    impl Drop for Measurer {
        fn drop(&mut self) {
            assert_eq!(fs::read(&self.out).ok(), self.before, "the table was touched before the close");
            if let Some(e) = self.close_error {
                *self.teardown.lock().unwrap() = Some(e.into());
            }
            self.closed.store(true, Ordering::Relaxed);
        }
    }

    impl GenEngine for Measurer {
        fn spec(&self) -> &ModelSpec {
            &self.spec
        }
        fn max_ctx(&self) -> u64 {
            4096
        }
        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }
        fn generate_cancellable(
            &mut self, _: &[i32], _: &GenParams, _: Option<&AtomicBool>, _: &mut dyn FnMut(i32),
        ) -> Result<GenReport, String> {
            match self.work {
                Work::Fails => Err("prefill failed".into()),
                work => Ok(GenReport { stopped_by_cancel: work == Work::Cancelled, ..GenReport::default() }),
            }
        }
        fn fp8_calibration(&self) -> Option<ActCalibrator> {
            let mut all = ActCalibrator::new();
            if self.work != Work::NoSite {
                all.observe_bytes("L0_h", &0x3f80u16.to_le_bytes());
            }
            Some(all)
        }
        fn teardown_status(&self) -> Option<Arc<Mutex<Option<String>>>> {
            Some(self.teardown.clone())
        }
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Broken { No, Write, Flush }

    /// An output that keeps what it is told, and breaks at the start or once the table is written.
    struct Told {
        text: Vec<u8>,
        broken: Broken,
        after: bool,
        out: PathBuf,
        before: Option<Vec<u8>>,
    }

    impl Told {
        fn check(&self, broken: Broken) -> std::io::Result<()> {
            let written = fs::read(&self.out).ok() != self.before;
            if self.broken == broken && (written || !self.after) { Err(std::io::ErrorKind::BrokenPipe.into()) } else { Ok(()) }
        }
    }

    impl std::io::Write for Told {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.check(Broken::Write)?;
            self.text.extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            self.check(Broken::Flush)
        }
    }

    const CLOSE: &str = "Direct worker did not drain D2H";
    // (a program that was not given back, behind a clean close and a failed one)
    const RELEASE: &str = "Direct Muse Glimmer close: release of a program: lost";
    const RELEASE_AND_CLOSE: &str = "Gemma 4 Direct calibration close: observer 0 timed out; then observer 2 still busy; then D2H did not drain";
    const POISONED: &str = "Direct-SCAL teardown status poisoned";
    const MISFIT: &str = "the table does not fit these texts: calibrate again with texts like them";
    let dir = std::env::temp_dir().join(format!("gaudium-calibrate-close-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir(&dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{
            "model_type":"qwen3", "architectures":["Qwen3ForCausalLM"],
            "hidden_size":1024, "intermediate_size":3072, "vocab_size":512,
            "num_hidden_layers":2, "num_attention_heads":8,
            "num_key_value_heads":2, "head_dim":128
        }"#,
    )
    .unwrap();
    fs::write(dir.join("model.safetensors"), b"test").unwrap();
    let ids = dir.join("ids.txt");
    fs::write(&ids, "1,2,3").unwrap();
    let spec = gaudium::engine::model_spec(&dir).unwrap();
    let out = dir.join("made").join("act.txt");
    let run_with = |table: &str, work, close_error, poison: bool, [stdout, stderr]: [Broken; 2], after| {
        let teardown = Arc::new(Mutex::new(None));
        if poison {
            poison_mutex(&teardown);
        }
        let args = [
            "--fp8-calibrate", "--model", dir.to_str().unwrap(), "--kernels", "unused-kernels", "--q3-direct", "unused-h6",
            "--prompt-ids-file", ids.to_str().unwrap(), table, out.to_str().unwrap(), "--verbose",
        ].map(str::to_owned);
        let closed = Arc::<AtomicBool>::default();
        let told = |broken| Told { text: vec![], broken, after, out: out.clone(), before: fs::read(&out).ok() };
        let (mut stdout, mut stderr) = (told(stdout), told(stderr));
        let mut turn = super::Turn::new(None, Default::default(), |_, _| {});
        let result = turn.offer(&["--fp8-calibrate"], |turn| {
            super::commands::run_fp8_calibrate_with(&args, turn, (&mut stdout, &mut stderr), |_, cfg| {
                assert!(cfg.fp8_calibrate);
                let engine: Box<dyn GenEngine> = Box::new(Measurer {
                    spec: spec.clone(), work, close_error, teardown: teardown.clone(), closed: closed.clone(),
                    out: out.clone(), before: fs::read(&out).ok(),
                });
                Ok(Box::new(engine))
            })
        }).unwrap();
        assert!(closed.load(Ordering::Relaxed), "the load closes however the run ends");
        (result, String::from_utf8(stdout.text).unwrap(), String::from_utf8(stderr.text).unwrap())
    };
    let run = |table: &str, work, close_error, poison| {
        let (result, told, _) = run_with(table, work, close_error, poison, [Broken::No; 2], false);
        (result, told)
    };

    // (scales that hold a value of 1, and scales that clip it)
    let (fits, clips) = (b"L0_h 2 30 1\n".as_slice(), b"L0_h 9 0.1 1\n".as_slice());
    for before in [None, Some(fits), Some(b"no table".as_slice())] {
        for (work, close_error, poison, want) in [
            (Work::Whole, Some(CLOSE), false, CLOSE.to_owned()),
            (Work::Whole, Some(RELEASE), false, RELEASE.to_owned()),
            (Work::Whole, Some(RELEASE_AND_CLOSE), false, RELEASE_AND_CLOSE.to_owned()),
            (Work::Whole, None, true, POISONED.to_owned()),
            (Work::Fails, None, false, "prefill failed".to_owned()),
            (Work::Fails, Some(CLOSE), false, format!("prefill failed (teardown: {CLOSE})")),
            (Work::Cancelled, Some(CLOSE), false, format!("cancelled before every prompt was measured: no table written (teardown: {CLOSE})")),
            (Work::NoSite, Some(CLOSE), false, format!("calibration measured no site (prompts of one token run no prefill) (teardown: {CLOSE})")),
        ] {
            if cfg!(feature = "openrattle-native") && poison {
                continue;
            }
            let _ = fs::remove_dir_all(out.parent().unwrap());
            if let Some(bytes) = before {
                fs::create_dir(out.parent().unwrap()).unwrap();
                fs::write(&out, bytes).unwrap();
            }
            let (result, told) = run("--out", work, close_error, poison);
            assert_eq!(result, Err(want));
            assert_eq!(told, "", "reported despite a failure");
            assert_eq!(fs::read(&out).ok().as_deref(), before);
            // no folder for a table that was not made, and no part of one beside an older table
            assert_eq!(fs::read_dir(out.parent().unwrap()).map_or(0, Iterator::count), usize::from(before.is_some()));
        }
        // a clean close writes the table, also over an older one
        let (result, told) = run("--out", Work::Whole, None, false);
        assert_eq!(result, Ok(()));
        assert!(told.contains("FP8 CALIBRATION OK: 1 sites from 1 prompts (3 rows)"), "{told}");
        assert_eq!(told.contains("0 of 1 sites clip"), before == Some(fits), "{told}");
        let (made, _) = gaudium::engine::fp8_pack::read_q3_sites(&out, &dir).unwrap();
        assert_eq!((made.len(), made["L0_h"].amax), (1, 1.0));
    }

    // Once the table is written, an output that breaks does not make the run fail. Before that it does,
    // and an older table stays.
    let broken = "write the calibration report: broken pipe";
    for how in [Broken::Write, Broken::Flush] {
        for (outputs, sites, report) in [([how, Broken::No], true, how == Broken::Flush), ([Broken::No, how], how == Broken::Flush, true), ([how, how], how == Broken::Flush, how == Broken::Flush)] {
            fs::write(&out, fits).unwrap();
            let (result, told, err) = run_with("--out", Work::Whole, None, false, outputs, true);
            assert_eq!(result, Ok(()));
            assert_eq!((told.contains("FP8 CALIBRATION OK"), err.contains("[calibrate] L0_h k=")), (report, sites), "{told}{err}");
            assert_eq!(err.contains("is written, but not all of its report: broken pipe"), outputs[0] != Broken::No && sites, "{err}");
            assert_ne!(fs::read(&out).unwrap(), fits);
            assert_eq!(gaudium::engine::fp8_pack::read_q3_sites(&out, &dir).unwrap().0["L0_h"].amax, 1.0);
        }
        for (table, bytes, want) in [("--out", fits, broken), ("--check", fits, broken), ("--check", clips, MISFIT)] {
            fs::write(&out, bytes).unwrap();
            let (result, told, _) = run_with(table, Work::Whole, None, false, [how, Broken::No], false);
            assert_eq!(result, Err(want.to_owned()));
            assert!(!told.contains("FP8 CALIBRATION OK"), "{told}");
            assert_eq!(fs::read(&out).unwrap(), bytes);
        }
    }

    // a table that cannot be written is a failure, and no success is told (its place is a folder)
    fs::remove_file(&out).unwrap();
    fs::create_dir(&out).unwrap();
    let (result, told) = run("--out", Work::Whole, None, false);
    assert!(result.is_err_and(|e| e.starts_with(&format!("write {}: ", out.display()))));
    assert_eq!((told.as_str(), fs::read_dir(out.parent().unwrap()).unwrap().count()), ("", 1));
    fs::remove_dir(&out).unwrap();

    // --check writes nothing and says that a table fits only after a clean close
    for (table, close_error, want) in [
        (fits, None, Ok(())),
        (fits, Some(CLOSE), Err(CLOSE.to_owned())),
        (clips, None, Err(MISFIT.to_owned())),
        (clips, Some(CLOSE), Err(format!("{MISFIT} (teardown: {CLOSE})"))),
    ] {
        fs::write(&out, table).unwrap();
        let (result, told) = run("--check", Work::Whole, close_error, false);
        assert_eq!(result, want);
        assert_eq!(told.contains("0 of 1 sites clip"), result.is_ok(), "{told}");
        assert_eq!(told.contains("1 of 1 sites clip"), table == clips, "{told}");
        assert_eq!(fs::read(&out).unwrap(), table);
    }
    fs::remove_dir_all(dir).unwrap();
}

/// The whole calibration, not only its progress note, goes on where nobody reads the log any more.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn a_calibration_goes_on_behind_a_broken_stderr() {
    use gaudium_base::process::{Command, Stdio};
    let (log, reader) = std::os::unix::net::UnixStream::pair().unwrap();
    drop(reader);
    let whole = "cli::tests::a_calibration_writes_and_reports_only_after_a_clean_close";
    let run = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", whole, "--nocapture"])
        .stderr(Stdio::from(std::os::fd::OwnedFd::from(log)))
        .output()
        .unwrap();
    assert!(run.status.success() && String::from_utf8_lossy(&run.stdout).contains("1 passed"), "{run:?}");
}

#[test]
fn fp8_calibration_conflicts_return_before_turn_begin() {
    use std::fs;
    let dir = std::env::temp_dir().join(format!("gaudium-cal-conflict-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    fs::write(
        dir.join("config.json"),
        r#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":1024,"intermediate_size":2048,"vocab_size":512,"num_hidden_layers":2,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":128}"#,
    )
    .unwrap();
    fs::write(dir.join("model.safetensors"), b"test").unwrap();
    let dir_s = dir.to_str().unwrap();
    for (args, expected) in [
        (
            vec!["--fp8-calibrate", "--model", dir_s, "--kernels", "k", "--q4-direct", "h6"],
            "conflicts with the checkpoint",
        ),
        (
            vec!["--fp8-calibrate", "--model", dir_s, "--kernels", "k", "--ik2-direct", "h6"],
            "has no FP8 activation scale collector",
        ),
        (
            vec!["--fp8-calibrate", "--model", dir_s, "--kernels", "k", "--h6", "a", "--q3-direct", "b"],
            "only one Direct backend",
        ),
        (
            vec!["--fp8-calibrate", "--model", dir_s, "--kernels", "k", "--check", "a", "--out", "b"],
            "--check measures a table and writes none",
        ),
    ] {
        let owned: Vec<String> = args.iter().map(|s| (*s).to_string()).collect();
        let mut turn = super::Turn::new(None, Default::default(), |_, _| {
            panic!("turn.begin() ran on calibration conflict {args:?}");
        });
        let error = turn
            .offer(&["--fp8-calibrate"], |turn| super::run_fp8_calibrate(&owned, turn))
            .unwrap()
            .unwrap_err();
        assert!(error.contains(expected), "{args:?}: {error}");
    }
    fs::remove_dir_all(dir).unwrap();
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
    use WeightPrecision::{Bf16, Fp8};
    let check = |flags: &[&str], temperature, precision, ctx| {
        let diagnostic = flags.iter().copied().find(|name| {
            matches!(*name,
                "--q4-direct-nic" | "--q4-save-prefill" | "--q4-resume-prefill"
                | "--q4-save-readout" | "--profile-steps")
        });
        check_direct_options(flags, temperature, precision, ctx, diagnostic, flags.contains(&"--sample-check"))
    };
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
        "--cache-dir",
        "--kv-dtype",
        "--draft-k",
    ] {
        assert!(check(&[flag], 0., Bf16, 4096).is_err());
    }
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
    assert!(check(&[direct, "--seed"], 0.65, Bf16, 4096).is_ok());
    assert!(check(&[save, "--seed"], 0., Bf16, 4096).is_ok());
    assert!(check(&[direct, save, "--seed"], 0., Bf16, 4096).is_ok());
    assert!(check(&[direct, save], 0.65, Bf16, 4096).is_err());
    assert!(check(&[direct, save, resume], 0., Bf16, 4096).is_err());
    assert!(check(&[direct, save, "--q4-save-readout"], 0., Bf16, 4096).is_err());
    for flag in ["--top-p", "--top-k", "--min-p", "--sampling"] {
        assert!(check(&[direct, flag], 0.65, Bf16, 4096).is_ok());
        assert!(check(&[save, flag], 0., Bf16, 4096).is_err());
        assert!(check(&[direct, save, flag], 0., Bf16, 4096).is_err());
    }
    assert!(check(&[direct], f32::NAN, Bf16, 4096).is_err());
    assert!(check(&[direct], -0.2, Bf16, 4096).is_err());
    assert!(check(&[save, "--ple-tier"], 0., Bf16, 4096).is_ok());
    assert!(check(&[direct, resume], 0., Bf16, 4096).is_ok());
    assert!(check(&[resume, "--prompt"], 0., Bf16, 4096).is_ok());
    assert!(check(&[resume, "--seed", "--sampling"], 0.65, Bf16, 4096).is_ok());
    assert!(check(&[resume, "--seed"], 0., Fp8, 4096).is_err());
    assert!(check(&[resume], 0., Bf16, 8192).is_err());
    assert!(check(&[direct, resume, "--q4-save-readout"], 0., Bf16, 4096).is_err());
    for selector in ["--q4-direct-g2r1", "--q4-direct-plan", "--q4-direct-nic"] {
        assert!(check(&[direct, selector], 0., Bf16, 4096).is_ok());
    }
    for incompatible in [
        [save, resume],
        [resume, "--spec"],
        [save, "--spec"],
    ] {
        assert!(check(&incompatible, 0., Bf16, 4096).is_err());
    }
}

#[test]
fn q4_direct_checks_effective_sample_check_for_repeat_and_verification() {
    use super::options::parse_sampling;
    let base = Qwen3GenParams { sample_check: true, ..Default::default() };
    let off = parse_sampling("0.7:40:0.95:0:1:0:0", &base).unwrap();
    let inherited = parse_sampling("0.7", &base).unwrap();
    let on = parse_sampling("0.7:40:0.95:0:1:0:1", &off).unwrap();
    for flags in [
        &["--q4-direct", "--repeat", "--sampling"][..],
        &["--q4-direct", "--spec", "--draft-model", "--sampling"],
    ] {
        for (params, allowed) in [(&off, true), (&inherited, false), (&on, false)] {
            let result = check_direct_options(flags, params.temperature, WeightPrecision::Bf16, 4096, None, params.sample_check);
            assert_eq!(result.is_ok(), allowed, "{flags:?} {result:?}");
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn q4_cli_checkpoint(label: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("gaudium-q4-cli-{label}-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("config.json"), include_str!("../../tests/data/qwen4-moe.json")).unwrap();
    std::fs::write(dir.join("tokenizer.json"), gaudium_text::tokenizer::test_tokenizer_json(&[])).unwrap();
    dir
}

/// `--generate` and `run` as [`super::run`] hands them to their one parser, with a loader of the
/// test and no global options.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn generate_with(
    task: Option<super::Task>,
    args: &[String],
    load: impl FnOnce(&gaudium::engine::DirectLoad, &Qwen3Config) -> Result<Box<dyn GenEngine>, String>,
) -> Result<(), String> {
    let mut turn = super::Turn::new(task, Default::default(), |mode, _| assert_eq!(mode, Some("--generate")));
    turn.offer(&["--generate"], |turn| super::generate::run_generate_with(args, turn, |direct, cfg, _, _, _| {
        load(direct, cfg).map(gaudium::engine::DirectOpened::Engine)
    }))
        .expect("the line names --generate")
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const GENERATE_FORMS: [Option<super::Task>; 2] = [None, Some(super::Task::Run)];

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn q4_direct_checks_the_score_parent_before_the_model_loader() {
    let dir = q4_cli_checkpoint("score-parent");
    let forced = dir.join("forced.txt");
    std::fs::write(&forced, "7\n").unwrap();
    let file_parent = dir.join("file-parent");
    std::fs::write(&file_parent, "file\n").unwrap();

    for (scores, expected) in [
        (dir.join("missing-dir/rows.bin"), "No such file or directory"),
        (file_parent.join("rows.bin"), "is not a directory"),
        (dir.join("rows.bin"), "model loader reached"),
    ] {
        let args = [
            "--generate", "--model", dir.to_str().unwrap(), "--kernels", "unused-kernels",
            "--h6", "unused-h6", "--prompt-ids", "17,19", "--precision", "bf16",
            "--force-tokens-file", forced.to_str().unwrap(), "--score-rows", scores.to_str().unwrap(),
        ].map(str::to_owned);
        for task in GENERATE_FORMS {
            let error = generate_with(task, &args, |_, _| Err("model loader reached".into())).unwrap_err();
            assert!(error.contains(expected), "{}: {error}", scores.display());
            if expected != "model loader reached" {
                assert!(error.contains("--score-rows") && error.contains("parent"), "{error}");
            }
            assert!(!scores.exists());
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn q4_direct_refuses_unwritable_score_rows_folder_before_loading() {
    use std::os::unix::fs::PermissionsExt;
    let dir = q4_cli_checkpoint("score-ro-parent");
    let forced = dir.join("forced.txt");
    std::fs::write(&forced, "7\n").unwrap();
    let ro = dir.join("readonly");
    std::fs::create_dir(&ro).unwrap();
    std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o555)).unwrap();
    let scores = ro.join("rows.bin");

    // Root bypasses 0555 DAC bits, so only assert when unprivileged.
    let probe = ro.join(".probe");
    let unwritable = std::fs::File::create_new(&probe).is_err();
    let _ = std::fs::remove_file(&probe);
    if unwritable {
        let args = [
            "--generate", "--model", dir.to_str().unwrap(), "--kernels", "unused-kernels",
            "--h6", "unused-h6", "--prompt-ids", "17,19", "--precision", "bf16",
            "--force-tokens-file", forced.to_str().unwrap(), "--score-rows", scores.to_str().unwrap(),
        ].map(str::to_owned);
        for task in GENERATE_FORMS {
            let error = generate_with(task, &args, |_, _| {
                panic!("model loader reached with unwritable --score-rows folder");
            }).unwrap_err();
            assert!(error.contains("--score-rows"), "{error}");
            assert!(!scores.exists());
        }
    }
    std::fs::set_permissions(&ro, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn q4_direct_rejects_unscorable_settings_and_invalid_ids_before_loading() {
    let dir = q4_cli_checkpoint("score-admission");
    let forced = dir.join("forced.txt");
    let scores = dir.join("rows.bin");
    for (prompt, id, sampling, expected) in [
        ("17,19", "7", "0.7", "requires greedy sampling"),
        ("-1", "7", "0", "prompt token ID -1"),
        ("17,19", "248320", "0", "forced token ID 248320"),
    ] {
        std::fs::write(&forced, id).unwrap();
        let args = [
            "--generate", "--model", dir.to_str().unwrap(), "--kernels", "unused-kernels",
            "--h6", "unused-h6", "--prompt-ids", prompt, "--precision", "bf16",
            "--force-tokens-file", forced.to_str().unwrap(), "--score-rows", scores.to_str().unwrap(),
            "--sampling", sampling, "--max-new", "1",
        ].map(str::to_owned);
        for task in GENERATE_FORMS {
            let error = generate_with(task, &args, |_, _| {
                panic!("model loader reached for {expected}");
            }).unwrap_err();
            assert!(error.contains("--score-rows") && error.contains(expected), "{error}");
            assert!(!scores.exists());
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn q4_direct_publishes_only_successful_greedy_score_rows() {
    use gaudium::core::budget::SequenceBudget;
    use gaudium::engine::{GenParams, GenReport};
    use gaudium::model_spec::ModelSpec;
    use gaudium::sampler::SampleParams;
    use std::path::PathBuf;
    use std::sync::{atomic::AtomicBool, Arc, Mutex};

    #[derive(Clone, Copy)]
    enum Outcome { Empty, Error, Cancel, Collision, TeardownError, Success }

    struct Scorer {
        spec: ModelSpec,
        destination: PathBuf,
        max_ctx: u64,
        outcome: Outcome,
        teardown: Arc<Mutex<Option<String>>>,
    }

    impl Drop for Scorer {
        fn drop(&mut self) {
            if matches!(self.outcome, Outcome::TeardownError) {
                *self.teardown.lock().unwrap() = Some("Direct worker failed to close".into());
            }
        }
    }

    impl GenEngine for Scorer {
        fn spec(&self) -> &ModelSpec {
            &self.spec
        }
        fn max_ctx(&self) -> u64 {
            self.max_ctx
        }
        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }
        fn teardown_status(&self) -> Option<Arc<Mutex<Option<String>>>> {
            Some(self.teardown.clone())
        }
        fn generate_cancellable(
            &mut self,
            prompt: &[i32],
            params: &GenParams,
            _cancel: Option<&AtomicBool>,
            _emit: &mut dyn FnMut(i32),
        ) -> Result<GenReport, String> {
            assert!(!self.destination.exists());
            assert_eq!(params.temperature, 0.0);
            let forced = params.force_tokens.as_deref().unwrap();
            assert_eq!(forced, [7, 6]);
            assert_eq!(params.max_new, 2);
            if matches!(self.outcome, Outcome::Empty) {
                return Ok(GenReport::default());
            }
            let budget = SequenceBudget::admit(prompt.len() as u64, Some(params.max_new), self.max_ctx).unwrap();
            let tap = params.logprobs.as_ref().unwrap();
            let sampler = SampleParams::default().to_dev(8);
            let mut generated = Vec::new();
            for &id in forced.iter().take(budget.max_new() as usize) {
                let mut logits = [0; 8];
                logits[id as usize] = 0x3f80;
                tap.push(tap.read_row(&logits, &sampler, id));
                generated.push(id);
                match self.outcome {
                    Outcome::Error => return Err("generation rejected after one row".into()),
                    Outcome::Cancel => break,
                    _ => {}
                }
            }
            if matches!(self.outcome, Outcome::Collision) {
                std::fs::write(&self.destination, b"concurrent output").unwrap();
            }
            Ok(GenReport {
                generated_tokens: generated,
                stopped_by_cancel: matches!(self.outcome, Outcome::Cancel),
                ..GenReport::default()
            })
        }
    }

    let dir = q4_cli_checkpoint("score-publication");
    let spec = gaudium::engine::model_spec(&dir).unwrap();
    let forced = dir.join("forced.txt");
    std::fs::write(&forced, "7 6\n").unwrap();
    let scores = dir.join("rows.bin");
    let run = |task, selector, prompt, ctx, outcome| {
        let args = [
            "--generate", "--model", dir.to_str().unwrap(), "--kernels", "unused-kernels",
            selector, "unused-h6", "--prompt-ids", prompt, "--precision", "bf16",
            "--force-tokens-file", forced.to_str().unwrap(), "--score-rows", scores.to_str().unwrap(),
            "--temperature", "0.7", "--sampling", "0", "--max-new", "2", "--max-ctx", ctx,
        ].map(str::to_owned);
        generate_with(task, &args, |_, cfg| {
            Ok(Box::new(Scorer {
                spec: spec.clone(),
                destination: scores.clone(),
                max_ctx: cfg.max_ctx,
                outcome,
                teardown: Arc::default(),
            }))
        })
    };
    let prompt = "17,".repeat(3967);
    let mut expected = [0; 32];
    expected[14..16].copy_from_slice(&0x3f80u16.to_le_bytes());
    expected[28..30].copy_from_slice(&0x3f80u16.to_le_bytes());
    let assert_no_staged_rows = || assert!(std::fs::read_dir(&dir).unwrap().all(|e| {
        !e.unwrap().file_name().to_string_lossy().starts_with(".gaudium-score-")
    }));
    for task in GENERATE_FORMS {
        for (outcome, expected) in [
            (Outcome::Empty, "emitted 0 of 2 requested reference tokens"),
            (Outcome::Error, "generation rejected after one row"),
            (Outcome::Cancel, "generation cancelled"),
        ] {
            let error = run(task, "--q4-direct", "17,19", "4096", outcome).unwrap_err();
            assert!(error.contains(expected), "{error}");
            assert!(!scores.exists());
            assert_no_staged_rows();
        }
        let error = run(task, "--q4-direct", "17,19", "4096", Outcome::Collision).unwrap_err();
        assert!(error.contains("File exists"), "{error}");
        assert_eq!(std::fs::read(&scores).unwrap(), b"concurrent output");
        std::fs::remove_file(&scores).unwrap();

        for selector in ["--h6", "--q4-direct"] {
            let error = run(task, selector, &prompt, "4096", Outcome::Success).unwrap_err();
            assert!(error.contains("emitted 1 of 2 requested reference tokens"), "{selector}: {error}");
            assert!(!scores.exists());
            assert_no_staged_rows();

            let error = run(task, selector, &prompt, "4096", Outcome::TeardownError).unwrap_err();
            assert_eq!(
                error,
                "--score-rows: request 0 emitted 1 of 2 requested reference tokens (teardown: Direct worker failed to close)",
                "{selector}"
            );
            assert!(!scores.exists());
            assert_no_staged_rows();

            let error = run(task, selector, &prompt, "8192", Outcome::TeardownError).unwrap_err();
            assert_eq!(error, "Direct worker failed to close", "{selector}");
            assert!(!scores.exists());
            assert_no_staged_rows();

            run(task, selector, &prompt, "8192", Outcome::Success).unwrap();
            assert_eq!(std::fs::read(&scores).unwrap(), expected);
            assert_no_staged_rows();
            std::fs::remove_file(&scores).unwrap();
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

/// Generation may run on past a forced reference. The file holds the rows of the forced positions only.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn score_rows_hold_the_forced_positions_whatever_the_generation_budget() {
    use gaudium::core::budget::SequenceBudget;
    use gaudium::engine::{GenParams, GenReport};
    use gaudium::model_spec::ModelSpec;
    use gaudium::sampler::SampleParams;
    use std::sync::{atomic::AtomicBool, Arc, Mutex};

    const FREE: i32 = 3;
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Fault { None, RepeatedRow, SkippedRow, Truncated, CancelInSuffix, ErrorInSuffix, Teardown }

    /// Reads one row for each emitted token, forced or free, as the Direct engines do.
    struct Runner {
        spec: ModelSpec,
        fault: Fault,
        replies: Arc<Mutex<Vec<Vec<i32>>>>,
        teardown: Arc<Mutex<Option<String>>>,
    }
    impl Drop for Runner {
        fn drop(&mut self) {
            if self.fault == Fault::Teardown {
                *self.teardown.lock().unwrap() = Some("Direct worker failed to close".into());
            }
        }
    }
    impl GenEngine for Runner {
        fn spec(&self) -> &ModelSpec {
            &self.spec
        }
        fn max_ctx(&self) -> u64 {
            4096
        }
        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }
        fn teardown_status(&self) -> Option<Arc<Mutex<Option<String>>>> {
            Some(self.teardown.clone())
        }
        fn generate_cancellable(
            &mut self,
            prompt: &[i32],
            params: &GenParams,
            _cancel: Option<&AtomicBool>,
            emit: &mut dyn FnMut(i32),
        ) -> Result<GenReport, String> {
            let budget = SequenceBudget::admit(prompt.len() as u64, Some(params.max_new), 4096).unwrap();
            let forced = params.force_tokens.as_deref().unwrap_or_default();
            let sampler = SampleParams::default().to_dev(8);
            let mut report = GenReport::default();
            for at in 0..budget.max_new() as usize {
                let id = forced.get(at).copied().unwrap_or(FREE);
                let reads = match self.fault {
                    Fault::RepeatedRow if at == 0 => 2,
                    Fault::SkippedRow if at == 0 => 0,
                    _ => 1,
                };
                if let Some(tap) = &params.logprobs {
                    let mut logits = [0; 8];
                    logits[id as usize] = 0x3f80;
                    if let Some(read) = (0..reads).map(|_| tap.read_row(&logits, &sampler, id)).last() {
                        tap.push(read);
                    }
                }
                emit(id);
                report.generated_tokens.push(id);
                if self.fault == Fault::Truncated {
                    break;
                }
                if at == forced.len() {
                    match self.fault {
                        Fault::CancelInSuffix => {
                            report.stopped_by_cancel = true;
                            break;
                        }
                        Fault::ErrorInSuffix => return Err("generation failed past the reference".into()),
                        _ => {}
                    }
                }
            }
            self.replies.lock().unwrap().push(report.generated_tokens.clone());
            Ok(report)
        }
    }

    let dir = q4_cli_checkpoint("score-suffix");
    let spec = gaudium::engine::model_spec(&dir).unwrap();
    let file = |name: &str, text: &str| {
        let path = dir.join(name);
        std::fs::write(&path, text).unwrap();
        path.to_str().unwrap().to_owned()
    };
    let (two, three) = (file("two.txt", "7 6\n"), file("three.txt", "5,4,1\n"));
    let also = file("also.ids", "19,17");
    let scores = dir.join("rows.bin");
    let command = |more: &[&str]| {
        let mut args = [
            "--generate", "--model", dir.to_str().unwrap(), "--kernels", "unused-kernels",
            "--q4-direct", "unused-h6", "--prompt-ids", "17,19", "--precision", "bf16",
            "--score-rows", scores.to_str().unwrap(),
        ].map(str::to_owned).to_vec();
        args.extend(more.iter().map(|&s| s.to_owned()));
        args
    };
    let run = |task, more: &[&str], fault| {
        let replies = Arc::new(Mutex::new(Vec::new()));
        let done = generate_with(task, &command(more), |_, _| {
            Ok(Box::new(Runner { spec: spec.clone(), fault, replies: replies.clone(), teardown: Arc::default() }))
        });
        let replies = replies.lock().unwrap().clone();
        (done, replies)
    };
    let rows = |ids: &[i32]| -> Vec<u8> {
        ids.iter().flat_map(|&id| (0..8).flat_map(move |t| if t == id { 0x3f80u16 } else { 0 }.to_le_bytes())).collect()
    };
    let reply = |forced: &[i32], len: usize| -> Vec<i32> {
        forced.iter().copied().chain(std::iter::repeat(FREE)).take(len).collect()
    };
    let assert_unpublished = || {
        assert!(!scores.exists());
        assert!(std::fs::read_dir(&dir).unwrap().all(|e| {
            !e.unwrap().file_name().to_string_lossy().starts_with(".gaudium-score-")
        }));
    };

    let one = ["--force-tokens-file", two.as_str()];
    let (full, over) = (file("full.txt", &"7 ".repeat(64)), file("over.txt", &"7 ".repeat(65)));
    let beside = ["--also-prompt-ids-file", &also, "--force-tokens-file", &over, "--force-tokens-file", &two];

    for task in GENERATE_FORMS {
        // One reference: the budget is the request's own, and what follows the reference is generated freely.
        for (budget, len) in [(&["--max-new", "2"][..], 2), (&["--max-new", "3"], 3), (&["--max-new", "9"], 9), (&[], 64)] {
            let (done, replies) = run(task, &[&one[..], budget].concat(), Fault::None);
            assert_eq!(done, Ok(()), "{budget:?}");
            assert_eq!(replies, [reply(&[7, 6], len)], "{budget:?}");
            assert_eq!(std::fs::read(&scores).unwrap(), rows(&[7, 6]), "{budget:?}");
            std::fs::remove_file(&scores).unwrap();
            assert_unpublished();
        }
        // A prompt after the only reference runs free and is not scored. Each sampler setting scores the reference again.
        let (done, replies) = run(task, &[&one[..], &["--also-prompt-ids-file", &also, "--max-new", "3"]].concat(), Fault::None);
        assert_eq!((done, replies), (Ok(()), vec![reply(&[7, 6], 3), reply(&[], 3)]));
        assert_eq!(std::fs::read(&scores).unwrap(), rows(&[7, 6]));
        std::fs::remove_file(&scores).unwrap();
        let (done, replies) = run(task, &[&one[..], &["--sampling", "0", "--sampling", "0", "--max-new", "3"]].concat(), Fault::None);
        assert_eq!((done, replies), (Ok(()), vec![reply(&[7, 6], 3); 2]));
        assert_eq!(std::fs::read(&scores).unwrap(), rows(&[7, 6, 7, 6]));
        std::fs::remove_file(&scores).unwrap();

        // Several references: every request runs for the length of its own, whatever --max-new says.
        for budget in [&[][..], &["--max-new", "1"], &["--max-new", "9"]] {
            let several = ["--also-prompt-ids-file", &also, "--force-tokens-file", &two, "--force-tokens-file", &three];
            let (done, replies) = run(task, &[&several[..], budget].concat(), Fault::None);
            assert_eq!((done, replies), (Ok(()), vec![vec![7, 6], vec![5, 4, 1]]), "{budget:?}");
            assert_eq!(std::fs::read(&scores).unwrap(), rows(&[7, 6, 5, 4, 1]), "{budget:?}");
            std::fs::remove_file(&scores).unwrap();
        }
        // A free request keeps its budget and is not scored. '@0' forces the reply it gave.
        let replay = ["--also-prompt-ids-file", &also, "--force-tokens-file", "-", "--force-tokens-file", "@0", "--max-new", "4"];
        let (done, replies) = run(task, &replay, Fault::None);
        assert_eq!((done, replies), (Ok(()), vec![reply(&[], 4); 2]));
        assert_eq!(std::fs::read(&scores).unwrap(), rows(&[FREE; 4]));
        std::fs::remove_file(&scores).unwrap();

        // Nothing is published for a truncated reference, a row read twice or not at all, or a run that did not end well.
        for (budget, fault, expected) in [
            ("2", Fault::Truncated, "emitted 1 of 2 requested reference tokens"),
            ("9", Fault::Truncated, "emitted 1 of 2 requested reference tokens"),
            ("2", Fault::RepeatedRow, "read 3 rows for 2 generated tokens"),
            ("3", Fault::RepeatedRow, "read 4 rows for 3 generated tokens"),
            ("3", Fault::SkippedRow, "teacher forcing expected 7 at position 0"),
            ("3", Fault::CancelInSuffix, "generation cancelled"),
            ("3", Fault::ErrorInSuffix, "generation failed past the reference"),
            ("3", Fault::Teardown, "Direct worker failed to close"),
        ] {
            let error = run(task, &[&one[..], &["--max-new", budget]].concat(), fault).0.unwrap_err();
            assert!(error.contains(expected), "{budget} {fault:?}: {error}");
            assert_unpublished();
        }
        // A budget that ends inside the only reference is refused before the model loads, under any setting.
        for (reference, more, budget, need) in [
            (&two, &["--max-new", "1"][..], 1, 2),
            (&two, &["--max-new", "0"], 0, 2),
            (&two, &["--max-new", "1", "--also-prompt-ids-file", &also], 1, 2),
            (&two, &["--max-new", "1", "--sampling", "0", "--sampling", "0"], 1, 2),
            (&over, &[], 64, 65),
        ] {
            let args = command(&[&["--force-tokens-file", reference.as_str()][..], more].concat());
            let error = generate_with(task, &args, |_, _| {
                panic!("model loader reached with a budget of {budget}");
            }).unwrap_err();
            let expected = format!("--score-rows: --max-new {budget} ends inside the reference of {need} tokens");
            assert!(error.contains(&expected), "{error}");
            assert_unpublished();
        }
        // The default budget holds 64 forced tokens, and a longer reference runs with a budget of its length.
        // Beside a second reference it needs none.
        for (more, forced) in [
            (&["--force-tokens-file", full.as_str()][..], vec![7; 64]),
            (&["--force-tokens-file", &over, "--max-new", "65"], vec![7; 65]),
            (&beside, [vec![7; 65], vec![7, 6]].concat()),
        ] {
            let (done, replies) = run(task, more, Fault::None);
            assert_eq!((done, replies.concat()), (Ok(()), forced.clone()));
            assert_eq!(std::fs::read(&scores).unwrap(), rows(&forced));
            std::fs::remove_file(&scores).unwrap();
        }
        // Without a score file a short budget still runs, and cuts the reference short.
        let (at, args) = (Arc::new(Mutex::new(Vec::new())), command(&["--force-tokens-file", &two, "--max-new", "1"]));
        let unscored: Vec<String> = args.iter().filter(|a| *a != "--score-rows" && *a != scores.to_str().unwrap()).cloned().collect();
        generate_with(task, &unscored, |_, _| {
            Ok(Box::new(Runner { spec: spec.clone(), fault: Fault::None, replies: at.clone(), teardown: Arc::default() }))
        }).unwrap();
        assert_eq!(*at.lock().unwrap(), [[7]]);
        assert_unpublished();
        // An existing file is kept, also when there is a suffix.
        std::fs::write(&scores, "keep").unwrap();
        let error = run(task, &[&one[..], &["--max-new", "3"]].concat(), Fault::None).0.unwrap_err();
        assert!(error.contains("file already exists"), "{error}");
        assert_eq!(std::fs::read(&scores).unwrap(), b"keep");
        std::fs::remove_file(&scores).unwrap();
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn q4_direct_dispatch_forwards_kv_and_repeats_the_first_seeded_sampler() {
    use gaudium::engine::{GenParams, GenReport};
    use gaudium::model_spec::ModelSpec;
    use gaudium::decisions::KvDtype::KvBf16;
    use std::sync::{atomic::AtomicBool, Arc, Mutex};

    type Sample = (f32, u64, f32, f32, u64, bool);
    struct Recorder {
        spec: ModelSpec,
        calls: Arc<Mutex<Vec<Sample>>>,
        teardown: Arc<Mutex<Option<String>>>,
    }

    impl GenEngine for Recorder {
        fn spec(&self) -> &ModelSpec {
            &self.spec
        }
        fn max_ctx(&self) -> u64 {
            4096
        }
        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }
        fn teardown_status(&self) -> Option<Arc<Mutex<Option<String>>>> {
            Some(self.teardown.clone())
        }
        fn generate_cancellable(
            &mut self,
            prompt: &[i32],
            params: &GenParams,
            _cancel: Option<&AtomicBool>,
            _emit: &mut dyn FnMut(i32),
        ) -> Result<GenReport, String> {
            assert_eq!(prompt, [17, 19]);
            self.calls.lock().unwrap().push((
                params.temperature, params.top_k, params.top_p, params.min_p, params.seed, params.coupled,
            ));
            Ok(GenReport { prompt_tokens: prompt.len(), ..GenReport::default() })
        }
    }

    let dir = q4_cli_checkpoint("dispatch");
    let spec = gaudium::engine::model_spec(&dir).unwrap();
    let first = (0.7, 40, 0.95, 0.1, 7, false);
    let second = (0.8, 20, 0.9, 0.0, 13, true);
    for (selector, kv, mixed) in [("--q4-direct", "bf16", false), ("--h6", "bf16-fp8", true)] {
        let args = [
            "--generate", "--model", dir.to_str().unwrap(), "--kernels", "unused-kernels",
            selector, "unused-h6", "--prompt-ids", "17,19", "--precision", "bf16",
            "--kv-cache", kv, "--repeat", "2", "--top-p", "2", "--seed", "13",
            "--sampling", "0.7:40:0.95:0.1:7:0", "--sampling", "0.8:20:0.9",
        ].map(str::to_owned);
        for task in GENERATE_FORMS {
            // (a task takes one H6 file as one word as well)
            let mut args = args.to_vec();
            if task.is_some() {
                let value = args.remove(6);
                args[5] = format!("{selector}={value}");
            }
            let calls = Arc::new(Mutex::new(Vec::new()));
            generate_with(task, &args, |load, cfg| {
                assert_eq!(load.h6.as_deref(), Some(Path::new("unused-h6")));
                assert_eq!(load.specializations.qwen4_options, Some(Qwen4Options::TOKEN));
                assert!(load.specializations.qwen4_save_readout.is_none() && load.nic.is_none());
                assert_eq!(cfg.kv_dtype, KvBf16);
                assert_eq!(cfg.kv_fp8_values, Some(mixed));
                Ok(Box::new(Recorder { spec: spec.clone(), calls: calls.clone(), teardown: Arc::default() }))
            }).unwrap();
            assert_eq!(*calls.lock().unwrap(), [first, second, first]);
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn q4_save_readout_and_g4_check_reject_unsupported_combinations_before_loading() {
    let dir = q4_cli_checkpoint("unsupported-combos");
    let readout = dir.join("readout.bin");
    let scores = dir.join("scores.bin");
    let forced = dir.join("forced.txt");
    std::fs::write(&forced, "7\n").unwrap();
    let second = dir.join("second.ids");
    std::fs::write(&second, "19\n").unwrap();

    for (extra, expected) in [
        (
            vec![
                "--q4-save-readout", readout.to_str().unwrap(),
                "--q4-direct-plan", "token",
                "--prompt-ids", "17",
                "--prompt-ids-file", second.to_str().unwrap(),
            ],
            "--q4-save-readout needs --q4-direct-plan token and one unforced greedy request",
        ),
        (
            vec![
                "--q4-save-readout", readout.to_str().unwrap(),
                "--q4-direct-plan", "token",
                "--prompt-ids-file", second.to_str().unwrap(),
                "--prompt-ids-file", second.to_str().unwrap(),
            ],
            "--q4-save-readout needs --q4-direct-plan token and one unforced greedy request",
        ),
        (
            vec![
                "--g4-direct-check",
                "--prompt-ids", "17",
                "--force-tokens-file", forced.to_str().unwrap(),
                "--score-rows", scores.to_str().unwrap(),
            ],
            "--g4-direct-check runs one unforced greedy text prompt",
        ),
    ] {
        let mut args = vec![
            "--generate".to_owned(),
            "--model".to_owned(),
            dir.to_str().unwrap().to_owned(),
            "--kernels".to_owned(),
            "unused-kernels".to_owned(),
            "--h6".to_owned(),
            "unused-h6".to_owned(),
        ];
        args.extend(extra.into_iter().map(str::to_owned));
        for task in GENERATE_FORMS {
            let error = generate_with(task, &args, |_, _| {
                panic!("model loader reached for {expected}");
            }).unwrap_err();
            assert!(error.contains(expected), "{error}");
            assert!(!readout.exists() && !scores.exists());
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn direct_embed_prints_json_only_after_clean_teardown() {
    use gaudium::engine::{EmbedOpts, EmbedReport, GenParams, GenReport};
    use gaudium::model_spec::ModelSpec;
    use std::sync::{atomic::AtomicBool, Arc, Mutex};

    struct Embedder {
        spec: ModelSpec,
        embed_error: Option<&'static str>,
        teardown: Arc<Mutex<Option<String>>>,
        close_error: Option<&'static str>,
    }

    impl Drop for Embedder {
        fn drop(&mut self) {
            if let Some(err) = self.close_error {
                *self.teardown.lock().unwrap() = Some(err.into());
            }
        }
    }

    impl GenEngine for Embedder {
        fn spec(&self) -> &ModelSpec {
            &self.spec
        }
        fn max_ctx(&self) -> u64 {
            4096
        }
        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }
        fn generate_cancellable(
            &mut self,
            _: &[i32],
            _: &GenParams,
            _: Option<&AtomicBool>,
            _: &mut dyn FnMut(i32),
        ) -> Result<GenReport, String> {
            unreachable!()
        }
        fn embed_batch(
            &mut self,
            items: &[Vec<i32>],
            _: &EmbedOpts,
            _: Option<&AtomicBool>,
        ) -> Result<EmbedReport, String> {
            if let Some(err) = self.embed_error {
                return Err(err.into());
            }
            Ok(EmbedReport {
                embeddings: vec![vec![0.25, 0.75]; items.len()],
                prompt_tokens: items.iter().map(Vec::len).sum(),
                elapsed_ms: 1.0,
                batches: 1,
            })
        }
        fn teardown_status(&self) -> Option<Arc<Mutex<Option<String>>>> {
            Some(self.teardown.clone())
        }
    }

    let dir = std::env::temp_dir().join(format!("gaudium-embed-close-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(
        dir.join("config.json"),
        r#"{
            "model_type":"qwen3", "architectures":["Qwen3ForCausalLM"],
            "hidden_size":1024, "intermediate_size":3072, "vocab_size":512,
            "num_hidden_layers":2, "num_attention_heads":8,
            "num_key_value_heads":2, "head_dim":128
        }"#,
    )
    .unwrap();
    std::fs::write(
        dir.join("tokenizer.json"),
        gaudium_text::tokenizer::test_tokenizer_json(&[]),
    )
    .unwrap();
    let spec = gaudium::engine::model_spec(&dir).unwrap();
    let args = [
        "--embed", "--model", dir.to_str().unwrap(), "--kernels", "unused-kernels",
        "--h6", "unused-h6", "--prompt", "hello",
    ]
    .map(str::to_owned);

    for task in [None, Some(super::Task::Embed)] {
        let run_case = |embed_error, close_error, poison| {
            let teardown = Arc::new(Mutex::new(None));
            if poison {
                poison_mutex(&teardown);
            }
            let mut out = Vec::new();
            let mut turn = super::Turn::new(task, Default::default(), |mode, _| {
                assert_eq!(mode, Some("--embed"));
            });
            let result = turn
                .offer(&["--embed"], |turn| {
                    super::commands::run_embed_with(&args, turn, &mut out, |_, _| {
                        Ok(Box::new(Embedder {
                            spec: spec.clone(),
                            embed_error,
                            teardown: teardown.clone(),
                            close_error,
                        }))
                    })
                })
                .expect("the line names --embed");
            (result, String::from_utf8(out).unwrap())
        };

        let (ok, json) = run_case(None, None, false);
        assert_eq!(ok, Ok(()));
        assert!(json.contains("\"object\":\"list\"") && json.contains("\"embedding\""), "{json}");

        let (res, out) = run_case(None, Some("Direct worker did not drain D2H"), false);
        assert_eq!(res, Err("Direct worker did not drain D2H".into()));
        assert!(out.is_empty(), "printed JSON despite teardown failure: {out}");

        let (res, out) = run_case(Some("embed batch failed"), None, false);
        assert_eq!(res, Err("embed batch failed".into()));
        assert!(out.is_empty());

        let (res, out) = run_case(Some("embed batch failed"), Some("Direct worker did not drain D2H"), false);
        assert_eq!(res, Err("embed batch failed (teardown: Direct worker did not drain D2H)".into()));
        assert!(out.is_empty());

        let (res, out) = run_case(Some("Direct worker did not drain D2H"), Some("Direct worker did not drain D2H"), false);
        assert_eq!(res, Err("Direct worker did not drain D2H".into()));
        assert!(out.is_empty());

        if !cfg!(feature = "openrattle-native") {
            let (res, out) = run_case(None, None, true);
            assert_eq!(res, Err("Direct-SCAL teardown status poisoned".into()));
            assert!(out.is_empty(), "printed JSON despite poisoned teardown status: {out}");
        }
    }

    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(not(feature = "openrattle-native"))]
fn poison_mutex<T>(mutex: &std::sync::Mutex<T>) {
    let _ = std::panic::catch_unwind(|| {
        let _guard = mutex.lock().unwrap();
        panic!("poison teardown status");
    });
}

#[cfg(feature = "openrattle-native")]
fn poison_mutex<T>(_: &std::sync::Mutex<T>) {}

use gaudium::engine::qwen3::Qwen3GenParams;
use gaudium::logprobs::{LogprobTap, TokenLogprob};

fn entry(lp: f64) -> TokenLogprob {
    TokenLogprob { token: 1, logprob: lp, top: Vec::new() }
}

#[test]
fn a_teacher_forced_run_always_scores_from_the_requests_own_tap() {
    // no tap asked for: the run gets one, and the engine's entries reach the NLL
    let mut p = Qwen3GenParams::default();
    assert!(tapped_params(&p, None, 3, false).2.is_none(), "an unforced run gets no NLL tap");
    p.force_tokens = Some(vec![1, 2]);
    let (q, _, nll) = tapped_params(&p, None, 3, false);
    assert_eq!(q.logprobs.as_ref().unwrap().top, 3);
    q.logprobs.as_ref().unwrap().push(entry(-0.5));
    assert_eq!(nll.unwrap().pop().map(|e| e.logprob), Some(-0.5));
    // a tap another feature asked for (a capture) is the one scored, not replaced
    let other = LogprobTap::new(1);
    p.logprobs = Some(other.clone());
    let (q, _, nll) = tapped_params(&p, None, 3, false);
    assert_eq!(q.logprobs.as_ref().unwrap().top, 1);
    other.push(entry(-2.0));
    assert_eq!(nll.unwrap().pop().map(|e| e.logprob), Some(-2.0));
    // a sampled or penalised row's readout is not the model's own distribution: no NLL
    let mut s = p.clone();
    s.temperature = 0.7;
    assert!(tapped_params(&s, None, 3, false).2.is_none(), "a sampled run is not scored");
    let mut r = p.clone();
    r.penalties.repetition = 1.1;
    assert!(tapped_params(&r, None, 3, false).2.is_none(), "a penalised run is not scored");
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
        let out = gaudium_base::process::Command::new(std::env::current_exe().unwrap())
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
    let mut turn = super::Turn::new(None, Default::default(), |mode, _| assert_eq!(mode, Some("--generate")));
    let err = turn.offer(&["--generate"], |turn| super::run_generate(&args, turn)).unwrap().unwrap_err();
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
        let out = gaudium_base::process::Command::new(std::env::current_exe().unwrap())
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
    let mut turn = super::Turn::new(None, Default::default(), |mode, _| assert_eq!(mode, Some("--generate")));
    let err = turn.offer(&["--generate"], |turn| super::run_generate(&args, turn)).unwrap().unwrap_err();
    let fp8_dir_created = dir.join("fp8").exists();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        err.contains("single-worker Direct load cannot honor 2 cards")
            && err.contains("01:00.0,02:00.0"),
        "expected multi-card single-worker refusal before first_scales::ensure: {err}"
    );
    assert!(!fp8_dir_created, "first_scales::ensure must not create fp8/ before placement is checked");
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
        let mut turn = super::Turn::new(None, Default::default(), |mode, _| {
            assert_eq!(mode, Some("--toy"));
            began.set(began.get() + 1);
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
    for line in ["gaudium --help", "gaudium -h", "gaudium --inspect-model dir --help", "gaudium --nic-selftest image -h", "gaudium --tokenize --help", "gaudium --tokenize dir text --help", "gaudium --detokenize dir --help"] {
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
        let mut turn = super::Turn::new(None, Default::default(), |_, _| unreachable!("no command begins"));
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

#[test]
fn vision_suite_qwen4_planning_uses_shared_generate_parser_and_never_treats_values_as_flags() {
    use gaudium::vision::suite::{child_command, RowPlan, Suite, SuiteOptions};
    use std::path::{Path, PathBuf};

    let suite_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vision_suite/suite.json");
    let suite = Suite::load(&suite_path).unwrap();
    let q4 = suite
        .models
        .iter()
        .find(|m| m.name == "qwen4-35b-a3b-bf16")
        .unwrap();
    let k0 = q4.methods.iter().find(|k| k.name == "k0").unwrap();
    let df2 = q4.methods.iter().find(|k| k.name == "dflash2").unwrap();

    let base_opts = SuiteOptions {
        models_dir: Some(PathBuf::from("/models")),
        kernels: Some(PathBuf::from("/k")),
        h6: Some(PathBuf::from("/h6/coeffs.bin")),
        parse_generate_flags: Some(super::generate::parse_forwarded_flags),
        validate_child_command: Some(super::generate::validate_complete_generate_flags),
        ..Default::default()
    };

    // Every shipped runnable row in both tracked manifests passes complete child validation.
    for manifest in ["tests/vision_suite/suite.json", "tests/vision_suite/lm_head_fp8.json"] {
        let s = Suite::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join(manifest)).unwrap();
        for row in &s.models {
            for method in &row.methods {
                if !method.is_deferred() {
                    child_command(&s, &base_opts, row, method, Path::new("/out/shipped"))
                        .unwrap_or_else(|e| panic!("{manifest} {}/{}: {e}", row.name, method.name));
                }
            }
        }
    }

    // `--system --spec` and `--prompt --q4-direct-nic` are values, never flags.
    let mut collision = base_opts.clone();
    collision.extra = vec![
        "--system".into(),
        "--spec".into(),
        "--prompt".into(),
        "--q4-direct-nic".into(),
    ];
    let c0 = child_command(&suite, &collision, q4, k0, Path::new("/out/q4-k0")).unwrap();
    assert_eq!(
        c0.plan,
        RowPlan {
            compare_k0: false,
            after_request_index: Some(suite.n_requests()),
            supports_cache_dir: false,
            opt_in_forks: Some(false),
        }
    );
    assert!(
        !c0.args.contains(&"--compare-k0".to_string()),
        "value '--spec' after '--system' must not add --compare-k0: {:?}",
        c0.args
    );

    // An actual `--q4-direct-nic` flag is still refused.
    let mut bad_nic = base_opts.clone();
    bad_nic.extra = vec!["--q4-direct-nic".into(), "/nic".into()];
    let err = child_command(&suite, &bad_nic, q4, df2, Path::new("/out/q4-df2")).unwrap_err();
    assert!(err.contains("--q4-direct-nic"), "{err}");

    // A real `--dfusion-file` flag activates verification (`compare_k0: true`).
    let mut dfusion = base_opts.clone();
    dfusion.extra = vec!["--dfusion-file".into(), "seed.dfusion".into()];
    let c_df = child_command(&suite, &dfusion, q4, k0, Path::new("/out/q4-df")).unwrap();
    assert!(c_df.plan.compare_k0 && c_df.args.contains(&"--compare-k0".to_string()));

    // Cross-source duplicates and conflicts are rejected before spawning any child.
    let mut dup_h6 = base_opts.clone();
    dup_h6.extra = vec!["--h6".into(), "/other/h6.bin".into()];
    let err = child_command(&suite, &dup_h6, q4, k0, Path::new("/out/dup-h6")).unwrap_err();
    assert!(err.contains("duplicate --h6"), "{err}");

    let mut conflict_selector = base_opts.clone();
    conflict_selector.extra = vec!["--q4-direct".into(), "/other/h6.bin".into()];
    let err = child_command(&suite, &conflict_selector, q4, k0, Path::new("/out/conflict")).unwrap_err();
    assert!(err.contains("only one Direct backend"), "{err}");

    let mut manifest_and_extra_conflict = base_opts.clone();
    manifest_and_extra_conflict.h6 = None;
    let mut suite_with_h6 = suite.clone();
    suite_with_h6.args.extend(["--h6".into(), "/manifest/h6.bin".into()]);
    manifest_and_extra_conflict.extra = vec!["--q4-direct".into(), "/extra/h6.bin".into()];
    let err = child_command(&suite_with_h6, &manifest_and_extra_conflict, q4, k0, Path::new("/out/m-conflict")).unwrap_err();
    assert!(err.contains("only one Direct backend"), "{err}");

    let mut dup_kernels = base_opts.clone();
    dup_kernels.extra = vec!["--kernels".into(), "/other-k".into()];
    let err = child_command(&suite, &dup_kernels, q4, k0, Path::new("/out/dup-k")).unwrap_err();
    assert!(err.contains("duplicate --kernels"), "{err}");

    // Malformed manifest `samplings` are rejected during row planning before `--out` creation.
    let mut bad_sampling_suite = suite.clone();
    bad_sampling_suite.samplings.push("0.7:oops".into());
    let err = child_command(&bad_sampling_suite, &base_opts, q4, k0, Path::new("/out/bad-samp")).unwrap_err();
    assert!(err.contains("invalid --sampling '0.7:oops'"), "{err}");

    // Complete-line requirements missing across the whole assembled row are rejected before
    // `--out` creation or child launch.
    for (extra, expected) in [
        (vec!["--score-rows".into(), "rows.bin".into()], "--score-rows needs --force-tokens-file"),
        (vec!["--dfusion-rank".into(), "4".into()], "DFusion options require --dfusion-file"),
        (vec!["--tree".into(), "4:1-2@2".into()], "need --spec <method>"),
        (vec!["--spec".into(), "dfusion".into()], "--spec dfusion requires --dfusion-file and no --draft-model"),
        (vec!["--spec".into(), "dspine".into()], "--spec dspine needs --draft-model"),
        (vec!["--spec".into(), "dflash2".into()], "--spec dflash2 needs --draft-model"),
    ] {
        let mut incomplete = base_opts.clone();
        incomplete.extra = extra;
        let err = child_command(&suite, &incomplete, q4, k0, Path::new("/out/incomplete")).unwrap_err();
        assert!(err.contains(expected), "{err}");
    }

    // Documented DFusion invocations infer `--spec` from `--dfusion-file` (with `--draft-model`
    // or `--draft-k`) and must not be rejected by early complete-command validation.
    for extra in [
        vec!["--dfusion-file".into(), "seed.dfusion".into(), "--draft-model".into(), "/draft".into()],
        vec!["--dfusion-file".into(), "seed.dfusion".into(), "--draft-k".into(), "7".into()],
    ] {
        let mut cmd = vec!["--generate".into()];
        cmd.extend(extra.iter().cloned());
        super::generate::validate_complete_generate_flags(&cmd)
            .unwrap_or_else(|e| panic!("documented DFusion invocation {cmd:?} was rejected: {e}"));

        let mut inferred = base_opts.clone();
        inferred.extra = extra;
        let c = child_command(&suite, &inferred, q4, k0, Path::new("/out/dfusion-infer"))
            .unwrap_or_else(|e| panic!("DFusion vision row was rejected: {e}"));
        assert!(c.plan.compare_k0 && c.args.contains(&"--compare-k0".to_string()));
    }
}

#[test]
fn vision_suite_opt_in_judging_never_treats_option_values_as_tree_or_mme_flags() {
    use gaudium::vision::suite::{
        child_command, judge_with_plan, parse_child_stderr, Method, Suite, SuiteOptions,
    };
    use std::path::{Path, PathBuf};

    let suite_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vision_suite/suite.json");
    let mut suite = Suite::load(&suite_path).unwrap();
    suite.cases.truncate(1);
    suite.samplings = vec!["0".into()];
    suite.text_expect = vec![vec!["paris".into()]];
    suite.cases[0].expect = vec![vec!["red".into()]];

    let row = &suite.models[0];
    let opts = SuiteOptions {
        models_dir: Some(PathBuf::from("/models")),
        kernels: Some(PathBuf::from("/k")),
        h6: Some(PathBuf::from("/h6/coeffs.bin")),
        parse_generate_flags: Some(super::generate::parse_forwarded_flags),
        validate_child_command: Some(super::generate::validate_complete_generate_flags),
        ..Default::default()
    };

    // `--system --tree` passes `--tree` as literal system text; it must NOT relax exact identity.
    let value_collision = Method {
        name: "dflash2-system-tree".into(),
        args: vec![
            "--spec".into(),
            "dflash2".into(),
            "--draft-model".into(),
            "{models}/draft".into(),
            "--system".into(),
            "--tree".into(),
        ],
        opt_in_forks: true,
        deferred: None,
    };
    let cmd = child_command(&suite, &opts, row, &value_collision, Path::new("/out/tie")).unwrap();
    assert_eq!(cmd.plan.opt_in_forks, Some(false));

    // Overriding `--gdn-verify mme` with `--gdn-verify replay` also stays exact-identity.
    let overridden_mme = Method {
        name: "dflash2-gdn-replay".into(),
        args: vec![
            "--spec".into(),
            "dflash2".into(),
            "--draft-model".into(),
            "{models}/draft".into(),
            "--gdn-verify".into(),
            "mme".into(),
            "--gdn-verify".into(),
            "replay".into(),
        ],
        opt_in_forks: true,
        deferred: None,
    };
    let cmd_replay =
        child_command(&suite, &opts, row, &overridden_mme, Path::new("/out/replay")).unwrap();
    assert_eq!(cmd_replay.plan.opt_in_forks, Some(false));

    // Real `--gdn-verify mme` and real `--tree` with `opt_in_forks: true` DO permit a traced tie.
    let real_mme = Method {
        name: "dflash2-gdn-mme".into(),
        args: vec![
            "--spec".into(),
            "dflash2".into(),
            "--draft-model".into(),
            "{models}/draft".into(),
            "--gdn-verify".into(),
            "mme".into(),
        ],
        opt_in_forks: true,
        deferred: None,
    };
    let cmd_mme = child_command(&suite, &opts, row, &real_mme, Path::new("/out/mme")).unwrap();
    assert_eq!(cmd_mme.plan.opt_in_forks, Some(true));

    // Appending `-- --gdn-verify replay` overrides the method's `--gdn-verify mme` in the
    // final child command, so judging must fall back to exact identity.
    let mut replay_override_opts = opts.clone();
    replay_override_opts.extra = vec!["--gdn-verify".into(), "replay".into()];
    let cmd_mme_overridden =
        child_command(&suite, &replay_override_opts, row, &real_mme, Path::new("/out/mme-replay"))
            .unwrap();
    assert_eq!(cmd_mme_overridden.plan.opt_in_forks, Some(false));

    let real_tree = Method {
        name: "mtp-tree".into(),
        args: vec!["--spec".into(), "mtp".into(), "--tree".into(), "4:1-2@2".into()],
        opt_in_forks: true,
        deferred: None,
    };
    let cmd_tree = child_command(&suite, &opts, row, &real_tree, Path::new("/out/tree")).unwrap();
    assert_eq!(cmd_tree.plan.opt_in_forks, Some(true));

    let traced_tie_stderr = "\
[gaudium] request 0: prompt_tokens=20 sampling: greedy
TOKENS: [1]
[gaudium] IDENTITY vs K=0 (greedy): FIRST DIVERGENCE at generated index 0: K=0 2 vs speculative 1 (of 1 / 1 tokens)
[gaudium] FORK TRACE at generated index 0: K=0 token 2 logit 21.3750 vs the run's token 1 logit 21.2500 (margin 0.1250 BF16 logits)
[gaudium] FORK TRACE done: the run's 1 tokens replayed on the K=0 loop, 1 disagreement(s)
[gaudium] request 1: prompt_tokens=300 sampling: greedy
TOKENS: [5]
[gaudium] IDENTITY vs K=0 (greedy): identical, 1 tokens
AFTER TOKENS: [1]
";
    let rep = parse_child_stderr(traced_tie_stderr);
    let decode = |ids: &[i32]| -> String {
        match ids.first() {
            Some(1) => "Paris.".into(),
            Some(5) => "Red.".into(),
            _ => String::new(),
        }
    };
    let strict_verdict = judge_with_plan(&suite, &value_collision, &rep, cmd.plan, &decode);
    assert!(
        !strict_verdict.pass && !strict_verdict.identity_ok,
        "dash-looking --system value '--tree' must not relax identity: {strict_verdict:?}"
    );
    let mme_verdict = judge_with_plan(&suite, &real_mme, &rep, cmd_mme.plan, &decode);
    assert!(
        mme_verdict.pass && mme_verdict.identity_ok,
        "real --gdn-verify mme with opt_in_forks should accept a traced tie: {mme_verdict:?}"
    );
    let mme_overridden_verdict =
        judge_with_plan(&suite, &real_mme, &rep, cmd_mme_overridden.plan, &decode);
    assert!(
        !mme_overridden_verdict.pass && !mme_overridden_verdict.identity_ok,
        "forwarded `-- --gdn-verify replay` override must enforce exact identity: {mme_overridden_verdict:?}"
    );
    let tree_verdict = judge_with_plan(&suite, &real_tree, &rep, cmd_tree.plan, &decode);
    assert!(
        tree_verdict.pass && tree_verdict.identity_ok,
        "real --tree with opt_in_forks should accept a traced tie: {tree_verdict:?}"
    );
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn qwen4_direct_refuses_repeat_with_force_tokens_before_loading() {
    let dir = q4_cli_checkpoint("q4-forced-repeat");
    let forced = dir.join("ref.txt");
    let scores = dir.join("rows.bin");
    std::fs::write(&forced, "7 6\n").unwrap();

    for extra in [
        vec!["--force-tokens-file", forced.to_str().unwrap(), "--repeat", "2"],
        vec![
            "--force-tokens-file",
            forced.to_str().unwrap(),
            "--score-rows",
            scores.to_str().unwrap(),
            "--repeat",
            "2",
        ],
    ] {
        let mut args = vec![
            "--generate".to_owned(),
            "--model".to_owned(),
            dir.to_str().unwrap().to_owned(),
            "--kernels".to_owned(),
            "unused-kernels".to_owned(),
            "--h6".to_owned(),
            "unused-h6".to_owned(),
            "--prompt-ids".to_owned(),
            "17".to_owned(),
        ];
        args.extend(extra.into_iter().map(str::to_owned));
        for task in GENERATE_FORMS {
            let err = generate_with(task, &args, |_, _| {
                panic!("Qwen4 Direct must refuse --repeat with --force-tokens-file before loading");
            })
            .unwrap_err();
            assert!(err.contains("--repeat"), "{err}");
            assert!(!scores.exists(), "refused run must not create --score-rows");
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn parse_front_defers_load_threads_until_setup_and_keeps_last_value() {
    use gaudium::engine::direct_load::packing;
    use std::ffi::OsString;
    use gaudium_base::process::Command;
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
                let (front, setup) = super::options::parse_front(&mut serve_args).unwrap();
                let mut turn = super::Turn::new(None, front, setup);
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
                let (front, setup) = super::options::parse_front(&mut bad_stop).unwrap();
                let mut turn = super::Turn::new(None, front, setup);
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
                    let (front, setup) = super::options::parse_front(&mut args).unwrap();
                    let mut turn = super::Turn::new(None, front, setup);
                    let err = turn.offer(&["--serve"], |turn| super::run_serve(&args[1..], turn)).unwrap().unwrap_err();
                    assert!(err.contains(reason), "{err}");
                    assert_eq!(packing::configured(), None);
                }

                let mut calibration = vec_args(&[
                    "gaudium", "--load-threads", "4", "--fp8-calibrate",
                    "--model", "unused-model", "--kernels", "unused-kernels",
                    "--check", "unused-table", "--out", "unused-output",
                ]);
                let (front, setup) = super::options::parse_front(&mut calibration).unwrap();
                let mut turn = super::Turn::new(None, front, setup);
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
                let (front, setup) = super::options::parse_front(&mut args).unwrap();
                assert_eq!(args[1..], generate);
                assert_eq!(packing::configured(), None);
                assert_eq!(std::env::var_os(packing::ENV), Some(OsString::from("17")));
                let mut turn = super::Turn::new(None, front, setup);
                let err = turn
                    .offer(&["--generate"], |turn| super::run_generate(&args[1..], turn))
                    .unwrap()
                    .unwrap_err();
                assert!(err.contains("no config.json"), "{err}");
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

#[test]
fn direct_decode_capture_is_a_front_option_without_nic_requirements() {
    use gaudium::engine::option_support::DirectEngine;

    let mut args = ["gaudium", "--tap-capture", "out", "--tap-capture-tensors", "L30_out", "--generate"]
        .into_iter().map(str::to_owned).collect();
    let (front, _) = super::options::parse_front(&mut args).unwrap();
    assert_eq!(args, ["gaudium", "--generate"]);
    assert!(front.captures() && front.captures_decode() && front.standalone() && front.routed());
    assert!(!front.taps() && !front.load_only());
    for engine in [DirectEngine::Qwen3, DirectEngine::Gemma4, DirectEngine::MuseGlimmer, DirectEngine::Inkling2, DirectEngine::Qwen4, DirectEngine::NemoChonk] {
        super::direct::check_controls(engine, &front, false, false);
    }

    for (tensors, captures_decode) in [("prompt_logits", false), ("prompt_logits,L30_out", true)] {
        let mut args = ["gaudium", "--tap-capture", "out", "--tap-capture-tensors", tensors, "--serve"]
            .into_iter().map(str::to_owned).collect();
        let (front, _) = super::options::parse_front(&mut args).unwrap();
        assert_eq!(args, ["gaudium", "--serve"]);
        assert!(front.captures() && front.routed() && !front.taps());
        assert_eq!(front.captures_decode(), captures_decode);
    }
}

/// The lock of the card changes nothing about which owners take the other global options.
#[test]
fn the_own_card_lock_is_no_option_of_an_engine() {
    let front = |words: &[&str]| {
        let mut args = words.iter().map(|w| w.to_string()).collect();
        let (front, _) = super::options::parse_front(&mut args).unwrap();
        (args, front)
    };
    let lock = gaudium::own_card::FLAG;
    let accept = gaudium::own_card::ACCEPT_THUNK_FLAG;
    let digest = "0123456789abcdef".repeat(4);
    for line in [
        &["gaudium", lock, "--serve"][..],
        &["gaudium", lock, "--load-threads", "4", lock, "--serve"],
        &["gaudium", lock, accept, digest.as_str(), "--serve"],
        &["gaudium", accept, digest.as_str(), "--load-threads", "4", "--serve"],
    ] {
        let (args, front) = front(line);
        assert_eq!(args, ["gaudium", "--serve"]);
        assert!(front.standalone() && front.routed() && front.load_only());
        assert_eq!(front.own_card(), line.contains(&lock));
    }
    let (_, other) = front(&["gaudium", lock, accept, digest.as_str(), "--flight-recorder", "absent", "--serve"]);
    assert!(other.own_card() && !other.standalone() && !other.routed() && !other.load_only());
    let (args, plain) = front(&["gaudium", "--generate", lock]);
    assert!(!plain.own_card() && args.len() == 3);
}

//! Regression tests for #1135: old start commands must either keep working consistently across
//! one-model and multi-model starts or be refused by option/setting name with the actual
//! replacement (never with a vague generic refusal or stale "old engine" / "comparison" wording).
//! Hardware-free: names a nonexistent card control node and never opens a device.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

#[path = "support/bin_path.rs"]
mod bin_path;

use gaudium::engine::fp8_pack;
use gaudium::engine::load_formats::{self, Cache, Kind, Shape, Support, Weights};
use gaudium::engine::qwen3::spec::{SpecConfig, SpecMethod};
use gaudium::engine::{DirectLoad, EngineConfig};
use gaudium::model_spec::ModelFamily;
use std::fs;
use std::path::{Path, PathBuf};
use gaudium_base::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const QWEN3: &str = r#"{
  "model_type": "qwen3",
  "architectures": ["Qwen3ForCausalLM"],
  "hidden_size": 4096,
  "intermediate_size": 12288,
  "vocab_size": 151936,
  "num_hidden_layers": 36,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "max_position_embeddings": 40960
}"#;

fn qwen35(experts: bool) -> String {
    let (family, own) = if experts {
        (
            "qwen3_5_moe",
            r#""hidden_size":2048,"moe_intermediate_size":512,"shared_expert_intermediate_size":512,
               "num_experts":256,"num_experts_per_tok":8,"num_hidden_layers":40,"num_attention_heads":16,
               "num_key_value_heads":2,"linear_num_value_heads":32"#,
        )
    } else {
        (
            "qwen3_5",
            r#""hidden_size":5120,"intermediate_size":17408,"num_hidden_layers":64,
               "num_attention_heads":24,"num_key_value_heads":4,"linear_num_value_heads":48"#,
        )
    };
    format!(
        r#"{{"model_type":"{family}","text_config":{{"model_type":"{family}_text",{own},"head_dim":256,
        "vocab_size":248320,"rms_norm_eps":1e-6,"max_position_embeddings":262144,"linear_num_key_heads":16,
        "linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"full_attention_interval":4,
        "rope_parameters":{{"rope_theta":10000000.0,"partial_rotary_factor":0.25}}}}}}"#
    )
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "gaudium-cli-1135-{label}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("h6"), b"not-the-real-h6").unwrap();
        fs::create_dir_all(dir.join("kernels")).unwrap();
        Self(dir)
    }

    fn model(&self, name: &str, config: &str) -> PathBuf {
        let dir = self.0.join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("config.json"), config).unwrap();
        fs::write(dir.join("tokenizer.json"), gaudium::tokenizer::test_tokenizer_json(&[])).unwrap();
        dir
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(bin_path::gaudium())
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("HOME", &self.0)
            .env("TMPDIR", &self.0)
            .env("GAUDIUM_H6", self.0.join("h6"))
            .env("GAUDIUM_KERNELS", self.0.join("kernels"))
            .env("GAUDIUM_CARD_CONTROL", self.0.join("missing-card-control"))
            .args(args)
            .output()
            .unwrap()
    }

    fn stderr(&self, args: &[&str]) -> String {
        let out = self.run(args);
        assert!(!out.status.success(), "{args:?} unexpectedly succeeded");
        String::from_utf8_lossy(&out.stderr).into_owned()
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn s(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// Rows 1–4 and the 1-model vs 2-model consistency rule:
/// - `--no-comm-layer` is accepted with a one-line notice on `--serve`, `serve`, `--generate`, `run`
///   for both 1 model and 2 models.
/// - `--busy-wait` is accepted with a one-line notice on `--serve`, `serve`, `--generate`, `run`
///   for both 1 model and 2 models.
/// - `--prefix-park-gb` / `--prefix-park-rows` are accepted on `--serve` / `serve`
///   for both 1 model and 2 models, and refused by name on `--generate` / `run`.
/// - `--nic-firmware` and `--mme-firmware` are refused by name with `--direct-nic` / `--q4-direct-nic`
///   (and `--steer` needs no firmware) on both 1 model and 2 models (`--serve` and `--generate`).
#[test]
fn front_options_behave_consistently_across_one_and_several_models() {
    let f = Scratch::new("front");
    let m1 = f.model("m1", QWEN3);
    let m2 = f.model("m2", &qwen35(false));
    let m1_spec = format!("a={}", s(&m1));
    let m2_spec = format!("b={}", s(&m2));

    let serve_one = ["--serve", "--model", &m1_spec, "--port", "0"];
    let serve_two = ["--serve", "--model", &m1_spec, "--model", &m2_spec, "--port", "0"];
    let serve_sub_one = ["serve", "--model", &m1_spec, "--port", "0"];
    let gen = ["--generate", "--model", s(&m1), "--prompt-ids", "1,2", "--max-new", "1"];
    let run_sub = ["run", "--model", s(&m1), "--prompt-ids", "1,2", "--max-new", "1"];

    // Row 1: `--no-comm-layer` is accepted on all 1-model and 2-model starts (and prints a one-line
    // notice once setup runs).
    for (label, mode, expects_notice) in [
        ("serve-1", &serve_one[..], false),
        ("serve-2", &serve_two[..], false),
        ("serve-sub-1", &serve_sub_one[..], false),
        ("generate", &gen[..], true),
        ("run", &run_sub[..], true),
    ] {
        let mut args = vec!["--no-comm-layer"];
        args.extend_from_slice(mode);
        let said = f.stderr(&args);
        if expects_notice {
            assert!(
                said.contains("--no-comm-layer has no effect: the Direct engines do not start that layer"),
                "{label}: expected notice, got: {said}"
            );
        }
        assert!(
            !said.contains("without global runtime options"),
            "{label}: must not hit generic front refusal: {said}"
        );
    }

    // Row 2: `--busy-wait` is accepted with a one-line notice on 1 model, 2 models, --generate, and run.
    for (label, mode, expects_notice) in [
        ("serve-1", &serve_one[..], false),
        ("serve-2", &serve_two[..], false),
        ("serve-sub-1", &serve_sub_one[..], false),
        ("generate", &gen[..], true),
        ("run", &run_sub[..], true),
    ] {
        let mut args = vec!["--busy-wait", "50"];
        args.extend_from_slice(mode);
        let said = f.stderr(&args);
        if expects_notice {
            assert!(
                said.contains("--busy-wait has no effect"),
                "{label}: expected --busy-wait notice, got: {said}"
            );
        }
        assert!(
            !said.contains("without global runtime options"),
            "{label}: must not hit generic front refusal: {said}"
        );
    }

    // Row 3: `--prefix-park-gb` / `--prefix-park-rows` accepted on 1-model and 2-model `--serve`/`serve`.
    for (label, mode) in [
        ("serve-1", &serve_one[..]),
        ("serve-2", &serve_two[..]),
        ("serve-sub-1", &serve_sub_one[..]),
    ] {
        let mut args = vec!["--prefix-park-gb", "2.7", "--prefix-park-rows", "2048"];
        args.extend_from_slice(mode);
        let said = f.stderr(&args);
        assert!(
            !said.contains("without global runtime options")
                && !said.contains("apply to --serve only"),
            "{label}: 1-model and 2-model serve must accept prefix parking, got: {said}"
        );
    }
    // Verify per-model and plain prefix-park flags parse cleanly and wire into EngineConfig.park
    // via `prefix_park::config_for` (as `server/admission.rs` and `server/direct.rs` both call).
    {
        let mut park_opts = gaudium::prefix_park::FrontOptions::default();
        let mut raw = vec![
            "gaudium".to_string(),
            "--prefix-park-gb".into(),
            "m=2.7".into(),
            "--prefix-park-rows".into(),
            "m=2048".into(),
            "--serve".into(),
        ];
        assert!(park_opts.take_one(&mut raw).unwrap());
        assert!(park_opts.take_one(&mut raw).unwrap());
        let parsed = park_opts.finish().unwrap().expect("park config present");
        gaudium::prefix_park::configure(parsed);
        let got = gaudium::prefix_park::config_for(Some("m")).expect("m gets park config");
        assert_eq!(got.rows, 2048);
        assert!(got.bytes > (2u64 << 30) && got.bytes < (3u64 << 30), "bytes={}", got.bytes);
    }
    // On `--generate` / `run`, prefix parking is refused by name with its replacement.
    for (label, mode) in [("generate", &gen[..]), ("run", &run_sub[..])] {
        let mut args = vec!["--prefix-park-gb", "2.7"];
        args.extend_from_slice(mode);
        let said = f.stderr(&args);
        assert!(
            said.contains("--prefix-park-gb") && said.contains("--serve"),
            "{label}: expected named --prefix-park-gb refusal on generate, got: {said}"
        );
    }

    // Row 4: `--nic-firmware` and `--mme-firmware` refused by name with replacements across all modes.
    for (label, extra, mode) in [
        ("nic-serve-1", &["--nic-firmware", "fw.bin"][..], &serve_one[..]),
        ("nic-serve-2", &["--nic-firmware", "fw.bin"][..], &serve_two[..]),
        ("nic-radar", &["--nic-firmware", "fw.bin", "--context-radar"][..], &serve_one[..]),
        ("nic-steer", &["--nic-firmware", "fw.bin", "--steer", "s.json"][..], &serve_one[..]),
        ("nic-gen", &["--nic-firmware", "fw.bin"][..], &gen[..]),
    ] {
        let mut args = extra.to_vec();
        args.extend_from_slice(mode);
        let said = f.stderr(&args);
        assert!(
            said.contains("--nic-firmware has been retired")
                && said.contains("--nic-selftest")
                && said.contains("--direct-nic")
                && said.contains("--q4-direct-nic")
                && said.contains("--steer"),
            "{label}: expected named --nic-firmware refusal with replacements, got: {said}"
        );
    }
    for (label, mode) in [
        ("mme-serve-1", &serve_one[..]),
        ("mme-serve-2", &serve_two[..]),
        ("mme-gen", &gen[..]),
    ] {
        let mut args = vec!["--mme-firmware", "mme.bin"];
        args.extend_from_slice(mode);
        let said = f.stderr(&args);
        assert!(
            said.contains("--mme-firmware has been retired")
                && said.contains("GAUDIUM_DIRECT_ROUTED_PROFILE")
                && said.contains("--direct-nic")
                && said.contains("--q4-direct-nic"),
            "{label}: expected named --mme-firmware refusal with replacements, got: {said}"
        );
    }

    // `run` with no family selector and a missing checkpoint hits the named front refusal before
    // `ModelText::open`.
    let missing_rec = f.0.join("missing-run-fr.bin");
    for (front, expected) in [
        (&["--prefix-park-gb", "1"][..], "--prefix-park-gb"),
        (&["--nic-firmware", "missing"][..], "--nic-firmware"),
        (&["--mme-firmware", "missing"][..], "GAUDIUM_DIRECT_ROUTED_PROFILE"),
        (&["--flight-recorder", s(&missing_rec)][..], "--flight-recorder and its settings have been retired"),
    ] {
        let mut args = front.to_vec();
        args.extend_from_slice(&[
            "run",
            "--model",
            "/nonexistent-gaudium-checkpoint",
            "--kernels",
            "/nonexistent-kernels",
            "--prompt-ids",
            "1",
        ]);
        let said = f.stderr(&args);
        assert!(
            said.contains(expected) && !said.contains("no config.json"),
            "run missing-checkpoint {front:?}: expected named refusal before checkpoint read, got: {said}"
        );
    }
    assert!(!missing_rec.exists(), "missing-checkpoint run must not create flight-recorder file");

    // `--flight-recorder` is retired (with or without sleep/mib knobs): it is refused by name on 1-model
    // and 2-model `--serve`, `serve`, `--generate`, `run`, `--embed`, `--fp8-calibrate`, and
    // `--vision-suite`, before global setup creates any recording file or opens any card.
    let rec = f.0.join("fr.bin");
    for (label, front, mode) in [
        ("fr-serve-1", &["--flight-recorder", s(&rec)][..], &serve_one[..]),
        ("fr-serve-2", &["--flight-recorder", s(&rec)], &serve_two[..]),
        ("fr-serve-sub-1", &["--flight-recorder", s(&rec)], &serve_sub_one[..]),
        ("fr-gen", &["--flight-recorder", s(&rec)], &gen[..]),
        ("fr-run", &["--flight-recorder", s(&rec)], &run_sub[..]),
        (
            "fr-knobs-serve-1",
            &["--flight-recorder", s(&rec), "--flight-recorder-sleep-us", "0", "--flight-recorder-mib", "16"],
            &serve_one[..],
        ),
        (
            "fr-knobs-run",
            &["--flight-recorder", s(&rec), "--flight-recorder-sleep-us", "0", "--flight-recorder-mib", "16"],
            &run_sub[..],
        ),
        (
            "fr-embed",
            &["--flight-recorder", s(&rec)],
            &["--embed", "--model", s(&m1), "--prompt", "hello"][..],
        ),
        (
            "fr-fp8-cal",
            &["--flight-recorder", s(&rec)],
            &["--fp8-calibrate", "--model", s(&m1)][..],
        ),
        (
            "fr-fp8-cal-missing",
            &["--flight-recorder", s(&rec)],
            &["--fp8-calibrate", "--model", "/nonexistent-gaudium-checkpoint"][..],
        ),
        (
            "fr-kv-cal",
            &["--flight-recorder", s(&rec)],
            &["--kv-calibrate", "--model", s(&m1)][..],
        ),
        (
            "fr-vision-suite",
            &["--flight-recorder", s(&rec)],
            &["--vision-suite", "missing.json"][..],
        ),
    ] {
        let mut args = front.to_vec();
        args.extend_from_slice(mode);
        let said = f.stderr(&args);
        assert!(
            said.contains("--flight-recorder and its settings have been retired")
                && said.contains("tools/flight_recorder.py")
                && !said.contains("no config.json"),
            "{label}: expected named --flight-recorder refusal, got: {said}"
        );
        assert!(!rec.exists(), "{label}: must not create recording file");
        assert!(
            !said.contains("HBM size") && !said.contains("missing-card-control") && !said.contains("not-the-real-h6"),
            "{label}: --flight-recorder must be refused before opening card or H6, got: {said}"
        );
    }

    // Its settings alone get the same answer.
    for knob in [
        &["--flight-recorder-sleep-us", "0"][..],
        &["--flight-recorder-mib", "16"],
        &["--flight-recorder-nic"],
    ] {
        let said = f.stderr(&[knob, &gen[..]].concat());
        assert!(
            said.contains("--flight-recorder and its settings have been retired"),
            "{knob:?}: expected the retired message, got: {said}"
        );
    }
}

/// Row 5: Qwen3 / Qwen3.6 / Qwen3.8 refusals name the exact rejected setting and the actual model family.
/// Every line that worked with the vendor's runtime names what is there in its place, however many arguments it has.
#[test]
fn old_checks_of_the_card_name_their_replacement() {
    let f = Scratch::new("old-checks");
    for (args, expected) in [
        (&["--no-comm-layer", "--nic-firmware", "image.bin", "--nic-selftest"][..], &["--nic-firmware has been retired", "--nic-selftest <image>"][..]),
        (&["--nic-firmware", "image.bin", "--nic-selftest", "image.bin"], &["--nic-firmware has been retired", "--nic-selftest <image>"]),
        (&["--nic-selftest"], &["--nic-selftest needs the image", "--nic-selftest <image>"]),
        (&["--no-comm-layer", "--nic-selftest"], &["--nic-selftest needs the image", "--nic-selftest <image>"]),
        (&["--hpu-smoke"], &["--hpu-smoke has been retired", "--doctor --on-card <kernel folder>"]),
        (&["--flight-recorder", "file", "--hpu-smoke"], &["--hpu-smoke has been retired", "--doctor --on-card <kernel folder>"]),
        (&["--mme-firmware", "image.bin", "--mme-selftest"], &["--mme-selftest has been retired", "--doctor --on-card <kernel folder>"]),
        (&["--probe-copy"], &["--probe-copy has been retired", "The load of a model"]),
        (&["--probe-copy", "1", "2"], &["--probe-copy has been retired", "The load of a model"]),
        (&["--probe-park-copy", "4"], &["--probe-park-copy has been retired", "--prefix-park-gb"]),
    ] {
        let said = f.stderr(args);
        assert!(expected.iter().all(|part| said.contains(part)) && !said.contains("unknown or incomplete"), "{args:?}: {said}");
    }
}

/// #1074: three replays of files that no build records are gone, from the help too. The replays beside them stay.
#[test]
fn removed_qwen4_replays_are_refused_and_not_in_the_help() {
    let f = Scratch::new("removed-replays");
    let help = f.run(&["--help-all"]);
    assert!(help.status.success());
    let help = String::from_utf8_lossy(&help.stdout).into_owned() + &String::from_utf8_lossy(&help.stderr);
    for args in [
        &["--q4-direct-w12", "capture"][..],
        &["--q4-direct-hot", "capture", "model"],
        &["--q4-direct-hc", "capture", "model", "kernels", "h6"],
    ] {
        let said = f.stderr(args);
        assert!(said.contains(&format!("unknown or incomplete command '{}'", args[0])), "{args:?}: {said}");
        assert!(!help.contains(args[0]), "{} is in the help", args[0]);
    }
    for kept in ["--q4-direct-experts", "--q4-direct-dag", "--q4-v5-experts", "--q4-v5-readout"] {
        let said = f.stderr(&[kept]);
        assert!(said.contains("direct replay requires the capture and arguments"), "{kept}: {said}");
        assert!(help.contains(kept), "{kept} is not in the help");
    }
}

#[test]
fn qwen3_owner_refusals_name_setting_and_family() {
    let f = Scratch::new("qwen3-row5");
    let q3 = f.model("q3-8b", QWEN3);
    let q38 = f.model("q38-27b", &qwen35(false));
    let q36 = f.model("q36-35b", &qwen35(true));
    let h6 = f.0.join("h6");

    // `--kv-cache k8v4` on Qwen3-8B and Qwen3.8-27B
    for (label, model) in [("q3-8b", &q3), ("q38-27b", &q38)] {
        let said = f.stderr(&[
            "--generate", "--model", s(model), "--kv-cache", "k8v4",
            "--prompt-ids", "1,2", "--max-new", "1",
        ]);
        assert!(
            said.contains("Direct Qwen3") && said.contains("--kv-cache k8v4"),
            "{label} k8v4: {said}"
        );
        assert!(!said.contains("Qwen3.8"), "must not hardcode Qwen3.8 for {label}: {said}");
        assert!(
            !said.contains("with at most one resident prefix"),
            "must name only the failing option, not all of them: {said}"
        );
    }

    // `--lm-head fp8` beside BF16 weights on Qwen3-8B and Qwen3.8-27B
    for (label, model) in [("q3-8b", &q3), ("q38-27b", &q38)] {
        let said = f.stderr(&[
            "--generate", "--model", s(model), "--lm-head", "fp8",
            "--prompt-ids", "1,2", "--max-new", "1",
        ]);
        assert!(
            said.contains("--lm-head fp8: the trunk runs BF16 weights") && said.contains("--precision fp8"),
            "{label} lm-head fp8: {said}"
        );
        assert!(!said.contains("Qwen3.8"), "must not hardcode Qwen3.8 for {label}: {said}");
        assert!(
            !said.contains("K/V scale table"),
            "must name only the failing option, not all of them: {said}"
        );
    }

    // 1-lane with `prefix_slots > 1` on Qwen3.6 (as triggered by `--moe-lanes ID=off` with `--prefix-cache > 1`)
    let mut cfg = EngineConfig::new(q36, f.0.join("kernels"));
    cfg.lanes = 1;
    cfg.prefix_slots = 2;
    let err = DirectLoad::with_h6(&h6).preflight(&cfg).unwrap_err();
    assert!(
        err.contains("Direct Qwen3") && err.contains("got 2 slots") && err.contains("--prefix-cache 1"),
        "q36 1-lane prefix_slots=2: {err}"
    );
    assert!(!err.contains("Qwen3.8"), "q36 must not say Qwen3.8: {err}");
    assert!(!err.contains("BF16 readout"), "must name only --prefix-cache: {err}");
}

/// Row 6: `--spec layerskip` and `--spec oracle` name the method and say Direct does not support it.
#[test]
fn qwen3_unsupported_spec_methods_name_method() {
    let f = Scratch::new("qwen3-row6");
    let q3 = f.model("q3", QWEN3);
    let h6 = f.0.join("h6");

    for (method, name) in [
        (SpecMethod::LayerSkip { schedule: String::new() }, "layerskip"),
        (SpecMethod::Oracle { requests: vec![] }, "oracle"),
    ] {
        let mut cfg = EngineConfig::new(q3.clone(), f.0.join("kernels"));
        cfg.spec = Some(SpecConfig { method, draft_k: vec![] });
        let err = DirectLoad::with_h6(&h6).preflight(&cfg).unwrap_err();
        assert!(
            err.contains(name) && err.contains("Direct Qwen3"),
            "{name}: {err}"
        );
    }
}

/// Row 7: Qwen MTP head refusal cites issue #784 (multi-lane server path is also checked in
/// `server::direct::aliases` unit tests).
#[test]
fn qwen_mtp_refusal_cites_issue_784() {
    let f = Scratch::new("row7");
    let q38 = f.model("q38", &qwen35(false));
    let q36 = f.model("q36", &qwen35(true));
    for (label, model) in [("q38", &q38), ("q36", &q36)] {
        let said = f.stderr(&[
            "--generate",
            "--model",
            s(model),
            "--spec",
            "mtp",
            "--prompt-ids",
            "1,2",
            "--max-new",
            "1",
        ]);
        assert!(said.contains("#784"), "{label} MTP refusal must cite #784: {said}");
    }
}

/// Row 8: Qwen4 refusals for `--lm-head`, `--moe-cache-mb`, `--mtp-gate` do not say "comparison".
#[test]
fn qwen4_refusals_drop_leftover_comparison_word() {
    let f = Scratch::new("row8");
    let q4 = f.model("q4", include_str!("data/qwen4-moe.json"));
    for (flag, extra) in [
        ("--lm-head", &["--lm-head", "fp8"][..]),
        ("--moe-cache-mb", &["--moe-cache-mb", "4096"][..]),
        ("--mtp-gate", &["--mtp-gate"][..]),
    ] {
        let mut args = vec!["--generate", "--model", s(&q4), "--prompt-ids", "1,2", "--max-new", "1"];
        args.extend_from_slice(extra);
        let said = f.stderr(&args);
        assert!(said.contains(flag), "{flag}: {said}");
        assert!(
            !said.to_ascii_lowercase().contains("comparison"),
            "{flag}: leftover word 'comparison' in: {said}"
        );
    }
}

/// Row 9: Qwen3.6-35B-A3B FP8 with an old dense-expert activation table (`L0_m` instead of `L0_ms`)
/// explains that the table is for the dense form and advises moving it away or calibrating again,
/// without deleting or modifying the user's file.
#[test]
fn old_dense_qwen36_activation_table_explains_and_never_deletes_file() {
    let f = Scratch::new("row9");
    let q36 = f.model("q36", &qwen35(true));
    let mut spec = gaudium::engine::model_spec(&q36).unwrap();
    spec.moe_routed = true;
    let table_path = f.0.join("act_scales_lc.txt");
    let mut dense_table = String::from("# texts: raw\n");
    for l in 0..spec.n_layers {
        for site in ["h", "core", "h2", "m"] {
            dense_table.push_str(&format!("L{l}_{site} 2 30.0 1.5\n"));
        }
    }
    fs::write(&table_path, &dense_table).unwrap();

    let err = fp8_pack::load_act_table(&table_path, &spec).unwrap_err();
    assert!(
        err.contains("L0_ms") && err.contains("dense") && err.contains("--fp8-calibrate"),
        "expected clear dense-expert table guidance, got: {err}"
    );
    assert!(table_path.is_file(), "user activation table must never be deleted");
    assert_eq!(
        fs::read_to_string(&table_path).unwrap(),
        dense_table,
        "user activation table must never be modified"
    );
}

/// Row 10: `--generate --profile-steps` and `--audio-max-tokens` on Qwen3 each name their own flag.
#[test]
fn qwen3_generate_refuses_profile_steps_and_audio_by_name() {
    let f = Scratch::new("row10");
    let q3 = f.model("q3", QWEN3);

    let prof = f.stderr(&[
        "--generate", "--model", s(&q3), "--profile-steps", "3-6",
        "--prompt-ids", "1,2", "--max-new", "1",
    ]);
    assert!(
        prof.contains("--profile-steps") && !prof.to_ascii_lowercase().contains("audio"),
        "profile-steps: {prof}"
    );

    let audio = f.stderr(&[
        "--generate", "--model", s(&q3), "--audio-max-tokens", "16",
        "--prompt-ids", "1,2", "--max-new", "1",
    ]);
    assert!(
        audio.contains("--audio-max-tokens") && !audio.contains("Synapse steps"),
        "audio-max-tokens: {audio}"
    );
}

/// Row 11: format support reasons never mention "old engine" (there is none); they say "not on Direct yet".
#[test]
fn format_support_reasons_never_mention_old_engine() {
    let families = [
        ModelFamily::Qwen3,
        ModelFamily::Qwen3Moe,
        ModelFamily::Qwen35Dense,
        ModelFamily::Qwen35Moe,
        ModelFamily::Qwen4Moe,
        ModelFamily::MuseGlimmer,
        ModelFamily::Gemma4,
        ModelFamily::Gemma4Assistant,
        ModelFamily::Inkling2,
        ModelFamily::NemoChonk,
    ];
    let check = |label: &str, sup: Support| {
        if let Support::NotYet(_, msg) | Support::Never(msg) = sup {
            assert!(
                !msg.to_ascii_lowercase().contains("old engine"),
                "{label} still mentions 'old engine': {msg}"
            );
        }
    };
    for family in families {
        for lanes in [1u64, 2, 16] {
            for embeds in [false, true] {
                let shape = Shape {
                    family,
                    experts: matches!(
                        family,
                        ModelFamily::Qwen3Moe | ModelFamily::Qwen35Moe | ModelFamily::Qwen4Moe | ModelFamily::Inkling2 | ModelFamily::NemoChonk
                    ),
                    lanes,
                    embeds,
                    tail: false,
                };
                for w in Weights::ALL {
                    check("weights", load_formats::weights(&shape, w));
                    for c in [Cache::Bf16, Cache::Bf16Fp8, Cache::Fp8, Cache::Fp8Int4] {
                        check("cache", load_formats::cache(&shape, c, w));
                    }
                }
                check("fp8_head", load_formats::fp8_head(&shape));
                for k in [Kind::DFlash2, Kind::DSpine, Kind::Mtp] {
                    check("drafter", load_formats::drafter(&shape, k, true));
                    for (fp8, w) in [false, true].into_iter().flat_map(|fp8| Weights::ALL.map(|w| (fp8, w))) {
                        if let Some(sup) = load_formats::draft_format(&shape, k, fp8, w) {
                            check("draft_format", sup);
                        }
                    }
                }
            }
        }
    }
    // Check NotYet rows that previously said "old engine" now use Direct-first wording.
    let q3 = Shape { family: ModelFamily::Qwen3, experts: false, lanes: 1, embeds: false, tail: false };
    assert!(matches!(load_formats::weights(&q3, Weights::LowBit), Support::NotYet(_, m) if m.contains("not supported yet")));
    assert!(matches!(load_formats::cache(&q3, Cache::Fp8Int4, Weights::Bf16), Support::NotYet(447, m) if m.contains("not supported yet")));
    let q4 = Shape { family: ModelFamily::Qwen4Moe, experts: true, lanes: 1, embeds: false, tail: false };
    assert!(matches!(load_formats::fp8_head(&q4), Support::NotYet(_, m) if m.contains("does not run in FP8 yet")));
    let q38 = Shape { family: ModelFamily::Qwen35Dense, experts: false, lanes: 1, embeds: false, tail: false };
    assert!(matches!(load_formats::drafter(&q38, Kind::Mtp, true), Support::NotYet(_, m) if m.contains("not supported yet")));
    let q3m = Shape { family: ModelFamily::Qwen3Moe, experts: true, lanes: 1, embeds: false, tail: false };
    assert!(matches!(load_formats::weights(&q3m, Weights::Bf16), Support::NotYet(568, m) if m.contains("not supported yet")));
}

/// Help text must not claim FP8 K/V reads `<model_dir>-gaudium-pc/kv_scales.txt` automatically.
#[test]
fn help_text_does_not_claim_kv_scales_txt_is_auto_loaded() {
    let f = Scratch::new("help-kv");
    let out = f.run(&["--help"]);
    assert!(out.status.success());
    let help = String::from_utf8_lossy(&out.stdout);
    assert!(
        !help.contains("fp8 uses <model_dir>-gaudium-pc/kv_scales.txt when present"),
        "stale --kv-cache help text still mentions kv_scales.txt"
    );
    assert!(
        !help.contains("default: <model_dir>-gaudium-pc/kv_scales.txt"),
        "stale --kv-scales help text still mentions kv_scales.txt"
    );
}

/// Setup-level regression for Rows 1–3 on `--serve` and `serve`: a registry-only server needs no
/// H6 table, so it reaches `turn.begin_as(true)` and prints the actual no-op notices for
/// `--no-comm-layer` and `--busy-wait` plus the real `[gaudium] prefix parking on` log line before
/// exiting on the empty registry (never opening a card).
#[test]
fn server_setup_prints_notices_and_configures_prefix_parking() {
    let f = Scratch::new("serve-setup");
    let reg = f.0.join("registry");
    fs::create_dir_all(&reg).unwrap();
    let kernels = f.0.join("kernels");
    for (label, mode) in [
        (
            "serve-flag",
            ["--serve", "--kernels", s(&kernels), "--host", "256.256.256.256", "--port", "0"],
        ),
        (
            "serve-sub",
            ["serve", "--kernels", s(&kernels), "--host", "256.256.256.256", "--port", "0"],
        ),
    ] {
        let mut args = vec![
            "--no-comm-layer",
            "--busy-wait",
            "50",
            "--prefix-park-gb",
            "2.7",
            "--prefix-park-rows",
            "2048",
        ];
        args.extend_from_slice(&mode);
        let out = Command::new(bin_path::gaudium())
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .env("HOME", &f.0)
            .env("TMPDIR", &f.0)
            .env("HABANA_VISIBLE_DEVICES", "")
            .env("GAUDIUM_MODEL_REGISTRY", &reg)
            .env("GAUDIUM_KERNELS", &kernels)
            .env("GAUDIUM_CARD_CONTROL", f.0.join("missing-card-control"))
            .args(&args)
            .output()
            .unwrap();
        assert!(!out.status.success(), "{label} unexpectedly succeeded");
        let said = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(
            said.contains("--no-comm-layer has no effect: the Direct engines do not start that layer"),
            "{label}: missing --no-comm-layer notice at server setup: {said}"
        );
        assert!(
            said.contains("--busy-wait has no effect: the Direct engines do not wait through the vendor's runtime"),
            "{label}: missing --busy-wait notice at server setup: {said}"
        );
        assert!(
            said.contains("[gaudium] prefix parking on (--prefix-park-gb): up to 2.70 GiB of device memory, slots of 2048 rows"),
            "{label}: missing prefix parking setup log on server start: {said}"
        );
    }
}

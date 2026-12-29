//! A server checks the files, the cards and the queue options of its Direct families before anything
//! takes effect: no global option, no calibration in a child process, no file. Nothing here opens a device.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::path::{Path, PathBuf};
use std::process::Command;

/// Bytes of the real table, which is not distributed.
const H6_BYTES: usize = 819_200;
/// What `first_scales` writes before it starts the calibration's process.
const CALIBRATES: &str = "measuring its activation scales";

struct Root(PathBuf);

impl Root {
    fn new(label: &str) -> Self {
        let root = std::env::temp_dir().join(format!("gaudium-serve-h6-{label}-{}", std::process::id()));
        for dir in ["q3", "q4", "nemo", "kernels", "directory"] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
        }
        let root = Self(root);
        root.write(
            "q3/config.json",
            br#"{
            "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
            "hidden_size": 4096, "intermediate_size": 12288, "vocab_size": 151936,
            "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8,
            "head_dim": 128, "max_position_embeddings": 32768
        }"#,
        );
        root.write("q4/config.json", include_bytes!("data/qwen4-moe.json"));
        for model in ["q3", "q4"] {
            root.write(&format!("{model}/tokenizer.json"), gaudium::tokenizer::test_tokenizer_json(&[]).as_bytes());
        }
        root.write("nemo/params.json", include_bytes!("data/nemochonk/mini_scaled_params.json"));
        root.write("empty", b"");
        root.write("short", b"h6");
        root.write("altered", &vec![0; H6_BYTES]);
        root.write("long", &vec![0; H6_BYTES + 1]);
        root
    }

    fn write(&self, name: &str, bytes: &[u8]) {
        std::fs::write(self.0.join(name), bytes).unwrap();
    }

    fn at(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().into()
    }

    /// Everything below the folder, to see that a refused start left nothing.
    fn files(&self) -> Vec<PathBuf> {
        fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    walk(&path, out);
                }
                out.push(path);
            }
        }
        let mut out = Vec::new();
        walk(&self.0, &mut out);
        out.sort();
        out
    }

    /// The error of a server that has two FP8 aliases of one checkpoint, which has no table of
    /// scales yet, and `--check-placement` with a new folder.
    fn refused(&self, form: &str, args: &[&str], env: Option<&str>) -> String {
        let (a, b) = (format!("a={}", self.at("q3")), format!("b={}", self.at("q3")));
        let (placement, kernels) = (self.at("placement"), self.at("kernels"));
        self.fails(
            &[
                &["--no-comm-layer", "--check-placement", &placement, form, "--model", &a, "--model", &b, "--kernels", &kernels, "--precision", "a=fp8", "--precision", "b=fp8"],
                args,
            ]
            .concat(),
            env,
        )
    }

    fn fails(&self, args: &[&str], h6: Option<&str>) -> String {
        self.fails_in(args, &[("GAUDIUM_H6", h6)])
    }

    /// The error with these variables set, or taken out.
    fn fails_in(&self, args: &[&str], env: &[(&str, Option<&str>)]) -> String {
        let mut command = Command::new(env!("CARGO_BIN_EXE_gaudium"));
        for name in [
            "GAUDIUM_MODEL", "GAUDIUM_MODEL_REGISTRY", "GAUDIUM_KERNELS", "GAUDIUM_H6", "GAUDIUM_FP8_ACT",
            "GAUDIUM_FP8_CACHE", "GAUDI_CARDLOCK_DIR", "GAUDI_CARD_OWNER", "GAUDIUM_QUEUE_CONFIG", "GAUDIUM_Q4_DIRECT_PREFILL_COMMIT",
            "GAUDIUM_CARDS", "IG_PCI",
        ] {
            command.env_remove(name);
        }
        command.env("GAUDIUM_CARD_LAUNCH", "true {pci}");
        for (name, value) in env {
            match value {
                Some(value) => command.env(name, value),
                None => command.env_remove(name),
            };
        }
        let out = command.args(args).current_dir(&self.0).output().unwrap();
        let stderr = String::from_utf8(out.stderr).unwrap();
        assert_eq!(out.status.code(), Some(1), "{args:?}: {stderr}");
        assert!(!stderr.contains(CALIBRATES), "{args:?} started a calibration: {stderr}");
        stderr
    }
}

impl Drop for Root {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn an_h6_file_no_owner_could_load_ends_both_forms_before_any_setup() {
    let root = Root::new("unsuitable");
    let before = root.files();
    for (name, why) in [
        ("missing", "is not a file"),
        ("directory", "is not a file"),
        ("empty", "is not the coefficient table"),
        ("short", "is not the coefficient table"),
        ("altered", "is not the coefficient table"),
        ("long", "is not the coefficient table"),
    ] {
        let file = root.at(name);
        let mut said = Vec::new();
        for form in ["serve", "--serve"] {
            for (args, env) in [
                (&["--h6", &file][..], None),
                (&[], Some(file.as_str())),
                (&["--q3-direct", &file, "--q3-direct-model", "a"], None),
            ] {
                let stderr = root.refused(form, args, env);
                assert!(
                    stderr.contains(&format!("SERVE FAIL: --q3-direct-model needs an H6 file: {file}")) && stderr.contains(why),
                    "{form} {args:?}: {stderr}"
                );
                assert_eq!(root.files(), before, "{form} {args:?} left something");
                said.push(stderr);
            }
        }
        assert!(said.windows(2).all(|two| two[0] == two[1]), "{said:?}");
    }
}

#[test]
fn the_file_checked_is_the_one_the_start_resolved() {
    let root = Root::new("precedence");
    let [family, flag, env] = ["family", "flag", "env"].map(|name| root.at(name));
    let q3 = ["--q3-direct", &family, "--q3-direct-model", "a"];
    for form in ["serve", "--serve"] {
        for (args, checked) in [
            (&[][..], &env),
            (&["--h6", &flag], &flag),
            (&[&["--h6", &flag][..], &q3].concat(), &family),
            (&q3, &family),
        ] {
            let stderr = root.refused(form, args, Some(&env));
            assert!(stderr.contains(&format!("needs an H6 file: {checked} ")), "{form} {args:?}: {stderr}");
        }
        // each family is told by its own selector
        let (a, b) = (format!("a={}", root.at("q3")), format!("b={}", root.at("q4")));
        let start = [form, "--model", &a, "--model", &b, "--kernels", "absent", "--mock-engine"];
        let stderr = root.fails(&[&start[..], &["--h6", &flag, "--q3-direct", &root.at("short"), "--q3-direct-model", "a"]].concat(), None);
        assert!(stderr.contains(&format!("--q4-direct-model needs an H6 file: {flag} ")), "{stderr}");
    }
}

#[test]
fn kernels_that_are_not_there_end_both_forms_before_any_setup() {
    let root = Root::new("kernels");
    let before = root.files();
    let (h6, missing) = (root.at("missing"), root.at("no-kernels"));
    for form in ["serve", "--serve"] {
        for kernels in [&missing, &h6, &root.at("short")] {
            // (told beside the H6 file, whose real bytes no test has)
            let model = format!("a={}", root.at("q3"));
            let stderr = root.fails(
                &["--check-placement", &root.at("placement"), form, "--model", &model, "--kernels", kernels, "--h6", &h6],
                None,
            );
            assert!(stderr.contains("needs an H6 file") && stderr.contains(&format!("--kernels {kernels} is not a directory")), "{stderr}");
            assert_eq!(root.files(), before, "{form}");
        }
        let stderr = root.fails(&["--check-placement", &root.at("placement"), form, "--model", "a=q3", "--h6", &h6], None);
        assert!(stderr.contains("missing --kernels"), "{stderr}");
        assert_eq!(root.files(), before, "{form}");
    }
}

#[test]
fn queue_parking_and_profile_options_that_do_not_fit_end_both_forms_before_any_setup() {
    let root = Root::new("queue");
    let before = root.files();
    let (file, dir) = (root.at("short"), root.at("directory"));
    let queue = ["--mock-engine", "--h6", &file, "--card-queue", "unused-tool", "--card-queue-dir"];
    for form in ["serve", "--serve"] {
        for (dir, args, why) in [
            (dir.as_str(), &["--idle-park", "5"][..], "--idle-park and --card-queue do not go together"),
            (&dir, &["--card-lease", "999"], "takes at most"),
            ("relative", &[], "a named card owner and absolute queue directory"),
            (&dir, &["--card-owner", ""], "a named card owner and absolute queue directory"),
            (&dir, &["--cards", "01:00.0,02:00.0"], "model 'a': a model on several cards"),
            (&dir, &["--cards", "b=01:00.0,02:00.0"], "model 'b': a model on several cards"),
            (&dir, &["--profile-steps", "1-1"], "Direct routing cannot use profile windows"),
        ] {
            let stderr = root.refused(form, &[&queue[..], &[dir], args].concat(), None);
            assert!(stderr.contains(why), "{form} {args:?}: {stderr}");
            assert_eq!(root.files(), before, "{form} {args:?} left something");
        }
    }
}

/// `n`, a NemoChonk alias: its cards are ranks of one engine, and the environment may name them.
#[test]
fn a_model_split_over_cards_never_starts_with_the_queue_of_one_card() {
    const TWO: &str = "01:00.0,02:00.0";
    let root = Root::new("ranks");
    let before = root.files();
    let model = format!("n={}", root.at("nemo"));
    let (file, dir, placement) = (root.at("short"), root.at("directory"), root.at("placement"));
    for form in ["serve", "--serve"] {
        let start = [
            "--no-comm-layer", "--check-placement", &placement, form, "--model", &model, "--mock-engine", "--h6", &file,
            "--card-queue", "unused-tool", "--card-queue-dir", &dir,
        ];
        for (args, env, why) in [
            (&["--cards", TWO][..], &[][..], "cannot wait in the card queue"),
            (&["--cards", "n=01:00.0 02:00.0"], &[], "cannot wait in the card queue"),
            (&["--cards", "n=01:00.0,02:00.0", "--cards", "01:00.0"], &[("GAUDIUM_CARDS", Some("01:00.0"))], "cannot wait in the card queue"),
            (&[], &[("GAUDIUM_CARDS", Some(TWO)), ("IG_PCI", Some("01:00.0"))], "cannot wait in the card queue"),
            (&[], &[("IG_PCI", Some("01:00.0 02:00.0"))], "cannot wait in the card queue"),
            (&[], &[("GAUDIUM_CARDS", Some("01:00.0,01:00.0"))], "duplicate PCI card address"),
            (&[], &[], "NemoChonk requires --cards"),
        ] {
            let stderr = root.fails_in(&[&start[..], args].concat(), env);
            assert!(stderr.contains("SERVE FAIL: model 'n': ") && stderr.contains(why), "{form} {args:?} {env:?}: {stderr}");
            assert_eq!(root.files(), before, "{form} {args:?} {env:?} left something");
        }
        // the option goes before the environment, and one card may wait: the start gets past its checks
        let stderr = root.fails_in(&[&start[..], &["--cards", "01:00.0", "--draft-model", "n=other"]].concat(), &[("GAUDIUM_CARDS", Some(TWO))]);
        assert!(stderr.contains("Direct alias n"), "{form}: {stderr}");
        std::fs::remove_dir(&placement).expect("the global option took effect");
    }
}

#[test]
fn cards_that_no_load_accepts_end_both_forms_before_any_setup() {
    const LAUNCH: &str = "GAUDIUM_CARD_LAUNCH";
    let root = Root::new("cards");
    let before = root.files();
    let model = format!("a={}", root.at("q3"));
    let (file, dir, placement) = (root.at("short"), root.at("directory"), root.at("placement"));
    let queue = ["--card-queue", "unused-tool", "--card-queue-dir", &dir];
    for form in ["serve", "--serve"] {
        for queue in [&queue[..], &[]] {
            for (cards, launch, why) in [
                ("bad", Some("true {pci}"), "PCI"),
                ("a=01:00.0,bad", Some("true {pci}"), "PCI"),
                ("a=", Some("true {pci}"), "card PCI address list is empty"),
                ("01:00.0,01:00.0", Some("true {pci}"), "duplicate PCI card address"),
                ("a=01:00.0", None, "--cards needs GAUDIUM_CARD_LAUNCH"),
                ("01:00.0", Some("true"), "GAUDIUM_CARD_LAUNCH names no card"),
            ] {
                let start = [
                    "--no-comm-layer", "--check-placement", &placement, form, "--model", &model, "--mock-engine",
                    "--h6", &file, "--cards", cards,
                ];
                let stderr = root.fails_in(&[&start[..], queue].concat(), &[(LAUNCH, launch)]);
                assert!(stderr.contains("SERVE FAIL: model 'a': ") && stderr.contains(why), "{form} {cards} {launch:?}: {stderr}");
                assert_eq!(root.files(), before, "{form} {cards} {launch:?} left something");
            }
        }
    }
}

/// The environment's list goes to every family's load, so it is checked like the option. `IG_PCI` only tells
/// which cards a job was given: a model that runs whole on each does not take it for a list.
#[test]
fn cards_of_the_environment_are_those_the_load_takes() {
    const TWO: &str = "01:00.0,02:00.0";
    const HINT: &str = "name its cards with --cards <id>=<pci>";
    let root = Root::new("env-cards");
    let before = root.files();
    let (a, n) = (format!("a={}", root.at("q3")), format!("n={}", root.at("nemo")));
    let (file, dir, placement) = (root.at("short"), root.at("directory"), root.at("placement"));
    let queue = ["--card-queue", "unused-tool", "--card-queue-dir", &dir];
    let no_launch = ("GAUDIUM_CARD_LAUNCH", None);
    for form in ["serve", "--serve"] {
        let start = [
            "--no-comm-layer", "--check-placement", &placement, form, "--model", &a, "--mock-engine", "--h6", &file,
        ];
        let split = ["--model", &n];
        for (args, env, why) in [
            (&queue[..], &[("GAUDIUM_CARDS", Some(TWO))][..], &["cannot wait in the card queue"][..]),
            (&[], &[("GAUDIUM_CARDS", Some("bad"))], &["invalid PCI address 'bad'", HINT]),
            (&queue, &[("GAUDIUM_CARDS", Some("bad"))], &["invalid PCI address 'bad'", HINT]),
            (&[], &[("GAUDIUM_CARDS", Some("01:00.0,01:00.0"))], &["duplicate PCI card address", HINT]),
            (&[], &[("GAUDIUM_CARDS", Some("01:00.0")), no_launch], &["--cards needs GAUDIUM_CARD_LAUNCH", HINT]),
            // (the list was meant for the split model, but the other one would take it too)
            (&split, &[("GAUDIUM_CARDS", Some(TWO)), no_launch], &["--cards needs GAUDIUM_CARD_LAUNCH", HINT]),
            // an empty list of its own is no reason to take the environment's
            (&["--cards", "a="], &[("GAUDIUM_CARDS", Some("01:00.0"))], &["card PCI address list is empty"]),
        ] {
            let stderr = root.fails_in(&[&start[..], args].concat(), env);
            assert!(stderr.contains("SERVE FAIL: model 'a': ") && why.iter().all(|w| stderr.contains(w)), "{form} {args:?} {env:?}: {stderr}");
            assert_eq!(root.files(), before, "{form} {args:?} {env:?} left something");
        }
        // these get past the checks, to a refusal where the aliases are planned
        let planned = ["--parallel", "2", "--draft-model", "a=mtp"];
        for (args, env) in [
            (&["--cards", "a=01:00.0"][..], &[("GAUDIUM_CARDS", Some(TWO))][..]),
            (&["--cards", "01:00.0"], &[("GAUDIUM_CARDS", Some("bad"))]),
            (&[], &[("GAUDIUM_CARDS", Some(" ")), no_launch]),
            (&[], &[("IG_PCI", Some(TWO)), no_launch]),
            (&[], &[("IG_PCI", Some("bad")), no_launch]),
        ] {
            let stderr = root.fails_in(&[&start[..], &queue, &planned, args].concat(), env);
            assert!(stderr.contains("Direct alias a"), "{form} {args:?} {env:?}: {stderr}");
            std::fs::remove_dir(&placement).expect("the global option took effect");
        }
    }
}

/// Loaders join file names onto the kernel path, so an empty one has always been the working directory.
#[test]
fn an_empty_kernel_path_is_the_working_directory() {
    let root = Root::new("empty-kernels");
    let (model, h6) = (format!("a={}", root.at("q3")), root.at("missing"));
    for form in ["serve", "--serve"] {
        let start = [form, "--model", &model, "--h6", &h6];
        let stderr = root.fails_in(&start, &[("GAUDIUM_KERNELS", Some(""))]);
        assert!(stderr.contains("needs an H6 file") && !stderr.contains("--kernels"), "{form}: {stderr}");
        let stderr = root.fails_in(&start, &[("GAUDIUM_KERNELS", Some("no-kernels"))]);
        assert!(stderr.contains("needs an H6 file") && stderr.contains("--kernels no-kernels is not a directory"), "{form}: {stderr}");
        // an option of the explicit task needs a value
        let stderr = root.fails(&[&start[..], &["--kernels", ""]].concat(), None);
        assert_eq!(stderr.contains("missing value for --kernels"), form == "serve", "{form}: {stderr}");
        assert_eq!(stderr.contains("needs an H6 file"), form == "--serve", "{form}: {stderr}");
        assert!(!stderr.contains("is not a directory"), "{form}: {stderr}");
    }
}

#[test]
fn a_start_in_order_still_applies_its_global_options() {
    let root = Root::new("control");
    // (the mock engine loads no coefficients, so any file will do, whatever the environment names)
    let (file, missing) = (root.at("short"), root.at("missing"));
    for form in ["serve", "--serve"] {
        // one card may wait in the queue. Lanes with MTP are refused where the aliases are planned
        let args = [
            "--mock-engine", "--h6", &file, "--card-queue", "unused-tool", "--card-queue-dir", &root.at("directory"),
            "--cards", "01:00.0", "--parallel", "2", "--draft-model", "a=mtp",
        ];
        let stderr = root.refused(form, &args, Some(&missing));
        assert!(stderr.contains("Direct alias a"), "{form}: {stderr}");
        std::fs::remove_dir(root.at("placement")).expect("the global option took effect");
    }
}

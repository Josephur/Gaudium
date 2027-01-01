//! `--own-card-lock` and `--h6 auto` on the command line. Every start here is told of a card that is a plain file or of
//! a queue that does not exist, so none can open a device.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "support/bin_path.rs"]
mod bin_path;

use std::path::Path;
use gaudium_base::process::Command;

/// What the program says and its exit code, in a process with nothing in its environment but `vars`.
fn run(args: &[&str], card: &Path, vars: &[(&str, &str)]) -> (String, Option<i32>) {
    let mut cmd = Command::new(bin_path::gaudium());
    cmd.args(args).env_clear().env("GAUDIUM_CARD_CONTROL", format!("scan:{}", card.display()));
    let out = cmd.env("TMPDIR", card.parent().unwrap()).envs(vars.iter().copied()).output().unwrap();
    (String::from_utf8_lossy(&out.stderr).into_owned(), out.status.code())
}

fn join<'a>(first: &[&'a str], more: &[&'a str]) -> Vec<&'a str> {
    [first, more].concat()
}

const GENERATE: [&str; 7] = ["--generate", "--model", "no-model", "--kernels", "no-kernels", "--prompt", "hi"];
const HELD: &str = "this process holds the lock of the card itself";

#[test]
fn the_option_takes_the_card_or_says_why_not() {
    let dir = std::env::temp_dir().join(format!("gaudium-own-card-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let card = dir.join("card");
    std::fs::write(&card, "").unwrap();

    let (plain, code) = run(&GENERATE, &card, &[]);
    assert!(code == Some(1) && plain.contains("no-model") && !plain.contains("own-card-lock"), "{plain}");
    // On a host with an installed queue link (/etc/gaudium-live), the binary must refuse --own-card-lock;
    // on a host without one, it takes the lock and reaches the same end of the command.
    let host_has_queue = Path::new(gaudium::live_report::SITE).symlink_metadata().is_ok();
    let (own, code) = run(&join(&["--own-card-lock"], &GENERATE), &card, &[]);
    if host_has_queue {
        assert!(code == Some(2) && own.contains("this machine has a card queue") && own.contains(gaudium::live_report::SITE) && !own.contains(HELD), "{own}");
    } else {
        assert!(code == Some(1) && own.contains(HELD) && own.contains(plain.lines().last().unwrap()), "{own}");
    }

    let queue = [("GAUDI_LIVE_DIR", "x")];
    let mut refused: Vec<(&[&str], &[(&str, &str)], i32, &str)> = vec![
        (&GENERATE, &queue, 2, "this machine has a card queue (GAUDI_LIVE_DIR is set)"),
        (&["--generate", "--cards", "01:00.0", "--model", "m", "--kernels", "k", "--prompt", "hi"], &[], 1, "does not go together with --cards"),
        (&["--serve", "--model", "m", "--kernels", "k", "--cards", "01:00.0"], &[], 1, "does not go together with --cards"),
        (&["--vision-suite", "missing.json", "--", "--cards", "01:00.0"], &[], 2, "does not go together with --cards"),
        (&["--serve", "--model", "m", "--kernels", "k", "--card-queue", "tool"], &[], 1, "does not go together with --card-queue"),
        (&["--inspect-model", "no-model"], &[], 2, "goes in front of a command that opens the card"),
    ];
    if !host_has_queue {
        refused.push((&GENERATE, &[("GAUDIUM_CARDS", "01:00.0")], 2, "it holds one card, but GAUDIUM_CARDS is set"));
    }
    for (args, vars, want, why) in refused {
        let (said, code) = run(&join(&["--own-card-lock"], args), &card, vars);
        assert!(code == Some(want) && said.contains(why) && !said.contains(HELD), "{args:?}: {code:?} {said}");
    }
    // a word behind the command is not the option
    let (prompt, _) = run(&["--generate", "--model", "no-model", "--kernels", "k", "--prompt", "--own-card-lock"], &card, &queue);
    assert!(prompt.contains("no-model"), "{prompt}");

    // --accept-thunk-sha256: malformed digests, missing arguments and non-card commands fail before opening anything
    let valid_sha = "0123456789abcdef".repeat(4);
    let (missing, code) = run(&["--accept-thunk-sha256"], &card, &[]);
    assert!(code == Some(2) && missing.contains("--accept-thunk-sha256 requires"), "{code:?} {missing}");
    let (bad_flag, code) = run(&join(&["--accept-thunk-sha256", "not-a-sha"], &GENERATE), &card, &[]);
    assert!(code == Some(2) && bad_flag.contains("64 lowercase hexadecimal digits"), "{code:?} {bad_flag}");
    let (bad_env, code) = run(&GENERATE, &card, &[("GAUDIUM_ACCEPT_THUNK_SHA256", "ABCDEF")]);
    assert!(code == Some(2) && bad_env.contains("GAUDIUM_ACCEPT_THUNK_SHA256") && bad_env.contains("64 lowercase"), "{code:?} {bad_env}");
    let (offline, code) = run(&["--accept-thunk-sha256", &valid_sha, "--inspect-model", "no-model"], &card, &[]);
    assert!(code == Some(2) && offline.contains("goes in front of a command that opens the card"), "{code:?} {offline}");
    let (good_flag, code) = run(&join(&["--accept-thunk-sha256", &valid_sha], &GENERATE), &card, &[]);
    assert!(code == Some(1) && good_flag.contains("no-model"), "{code:?} {good_flag}");

    // the vendor's library is looked for only where the command says so, and a wrong one is refused with the reason
    std::fs::write(dir.join("libSynapse.so"), "no library").unwrap();
    std::fs::create_dir(dir.join("model")).unwrap();
    std::fs::write(dir.join("model/config.json"), QWEN3).unwrap();
    std::fs::write(dir.join("model/tokenizer.json"), gaudium::tokenizer::test_tokenizer_json(&[])).unwrap();
    let model = dir.join("model").display().to_string();
    let search = [("LD_LIBRARY_PATH", dir.to_str().unwrap())];
    let start = ["--generate", "--model", &model, "--kernels", "k", "--prompt", "hi"];
    let (none, _) = run(&start, &card, &search);
    assert!(none.contains("Direct needs an H6 file") && none.contains("--h6 auto takes the table"), "{none}");
    let auto = "the H6 table cannot be taken from";
    let (flag, _) = run(&join(&start, &["--h6", "auto"]), &card, &search);
    assert!(flag.contains(auto) && flag.contains("libSynapse.so") && flag.contains("ends too early"), "{flag}");
    let (variable, _) = run(&start, &card, &[search[0], ("GAUDIUM_H6", "auto")]);
    assert!(variable.contains(auto), "{variable}");
    std::fs::remove_dir_all(&dir).unwrap();
}

const QWEN3: &str = r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "hidden_size": 4096,
    "intermediate_size": 12288, "vocab_size": 151936, "num_hidden_layers": 36, "num_attention_heads": 32,
    "num_key_value_heads": 8, "head_dim": 128, "max_position_embeddings": 32768}"#;

//! The activation scales of a model that starts with FP8 weights and has no table yet: measured once by the
//! shared calibration (`gaudium --fp8-calibrate`) over texts of our own, and kept beside the checkpoint. A
//! published FP8 file brings no such scales, so whoever has only that file gets a table made from it.
use super::{direct_left::tell, fp8_graph::WeightPrecision, fp8_pack, EngineConfig, ModelSpec};
use crate::model_spec::ModelFamily;
use std::io;
use std::path::{Path, PathBuf};
use gaudium_base::process::{Command, Stdio};

/// The texts, each read as one conversation: prose, code in two languages, a question, and the short
/// requests of the probe calibration in five languages. They stay as they are: the task scores in
/// docs/quality.md are those of the tables these texts give.
pub fn texts() -> Vec<(String, String)> {
    let files = [
        ("prose", include_str!("first_scales/prose.txt")),
        ("code", include_str!("first_scales/code.txt")),
        ("script", include_str!("first_scales/script.txt")),
        ("question", "What is the capital of France?"),
    ];
    let mut all: Vec<_> = files.map(|(name, text)| (name.to_string(), text.to_string())).into();
    all.extend((0..5).map(|language| {
        let lines: Vec<_> = (0..20).map(|round| super::insight::calibrate::prompt(round * 8 + language).0).collect();
        (format!("language {}", language + 1), lines.join("\n"))
    }));
    all
}

/// The table a load of `cfg` reads and nobody has made yet; `None`: it needs none, or has it, or one was named.
// TODO(rusty-bends-overhaul): `Some` only for a load that would be refused for want of exactly this file.
fn missing(cfg: &EngineConfig, spec: &ModelSpec) -> Option<PathBuf> {
    let dense = matches!(cfg.precision.of_checkpoint(spec), WeightPrecision::Fp8 | WeightPrecision::Fp8All);
    let path = fp8_pack::act_path_of(cfg);
    (dense && spec.family != ModelFamily::Inkling2 && !cfg.fp8_calibrate && fp8_pack::configured_act(cfg).is_none() && !path.exists()).then_some(path)
}

fn route(family: ModelFamily) -> &'static str {
    match family {
        ModelFamily::MuseGlimmer => "--mg-direct",
        ModelFamily::Gemma4 => "--g4-direct",
        ModelFamily::Qwen4Moe => "--q4-direct",
        _ => "--q3-direct",
    }
}

/// Whether [`ensure`] has a table to make for this load first.
pub fn needed(cfg: &EngineConfig) -> bool {
    super::model_spec(&cfg.model_dir).is_ok_and(|spec| missing(cfg, &spec).is_some())
}

pub(crate) fn calibration_command(exe: &Path, cfg: &EngineConfig, flag: &str, h6: &Path, table: &Path) -> Command {
    let mut run = gaudium_base::environment::child(Command::new(exe));
    run.arg("--fp8-calibrate")
        .arg("--model")
        .arg(&cfg.model_dir)
        .arg("--kernels")
        .arg(&cfg.kernels_dir)
        .arg(flag)
        .arg(h6)
        .arg("--out")
        .arg(table);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    run.envs(super::direct_load::packing::child_env());
    run
}

/// Makes the table a Direct load of `cfg` is missing, on the card, in a process of its own that has released
/// the card when this returns. Nothing in this process may have the card open. `shared`: the card is handed
/// out by a queue this process has no turn of, so nothing is measured and the error says how to do it.
// TODO(rusty-bends-overhaul): no card is opened while `shared`, and a table that a run did not finish is not left behind.
pub fn ensure(cfg: &EngineConfig, h6: &Path, shared: bool) -> Result<(), String> {
    // (a model that cannot be read is refused by the checks of the start, in their order and words)
    let Ok(spec) = super::model_spec(&cfg.model_dir) else { return Ok(()) };
    let Some(table) = missing(cfg, &spec) else { return Ok(()) };
    let (flag, model) = (route(spec.family), cfg.model_dir.display());
    let by_hand = format!("gaudium --fp8-calibrate --model {model} --kernels {} {flag} <H6>", cfg.kernels_dir.display());
    if shared {
        return Err(format!("FP8 weights need a table of activation scales, {}, and this server gets its card from a queue: make the table once with `{by_hand}`", table.display()));
    }
    // (before minutes of card time: the place takes a file)
    let dir = table.parent().ok_or("a table without a folder")?;
    let probe = dir.join(format!(".writable-{}", std::process::id()));
    std::fs::create_dir_all(dir).and_then(|()| std::fs::write(&probe, "")).and_then(|()| std::fs::remove_file(&probe)).map_err(|e| {
        format!("FP8 weights need a table of activation scales and {} cannot be written ({e}): make it elsewhere with `{by_hand} --out <file>` and name it with --fp8-act", dir.display())
    })?;
    tell(format_args!("[gaudium] first start of {model} with FP8 weights: measuring its activation scales. This loads the model once in BF16 and happens only once"));
    let start = std::time::Instant::now();
    let exe = std::env::current_exe().map_err(|e| format!("this program's path: {e}"))?;
    let mut run = calibration_command(&exe, cfg, flag, h6, &table);
    // (the card's setup of the model's own worker, which a server that also runs others names apart)
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let _copy = super::direct_owner::one_lane_environment(&mut run, &spec)?;
    run_calibration(run, &table, &cfg.model_dir, &by_hand)?;
    tell(format_args!("[gaudium] activation scales of {model} measured in {:.0} s, kept in {}", start.elapsed().as_secs_f64(), table.display()));
    Ok(())
}

fn run_calibration(mut run: Command, table: &Path, model: &Path, by_hand: &str) -> Result<(), String> {
    // Ordinary loaders use eprintln! before measurement. Give them a live reader even if our
    // log goes away, and drain as they run so a full pipe cannot stall calibration.
    let mut child = run.stderr(Stdio::piped()).spawn().map_err(|e| format!("start the FP8 calibration: {e}"))?;
    if let Some(mut log) = child.stderr.take() {
        if io::copy(&mut log, &mut io::stderr()).is_err() {
            let _ = io::copy(&mut log, &mut io::sink());
        }
    }
    let status = child.wait().map_err(|e| format!("wait for the FP8 calibration: {e}"))?;
    if !status.success() || !table.is_file() {
        let model = model.display();
        return Err(format!("the FP8 calibration of {model} did not finish ({status}); its messages are above. By hand: `{by_hand}`"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Characters of one text: a request of a few thousand tokens, with several prompt steps in it.
    const LONGEST: usize = 12_000;

    #[cfg(unix)]
    #[test]
    fn calibration_diagnostics_are_best_effort_when_stderr_breaks() {
        use std::io::Write;
        use std::os::{fd::OwnedFd, unix::net::UnixStream};

        const CHILD: &str = "GAUDIUM_FIRST_SCALES_BROKEN_STDERR_TEST";
        let subprocess = |mode: &str| {
            let mut cmd = Command::new(std::env::current_exe().unwrap());
            cmd.env(CHILD, mode).args(["--exact", std::thread::current().name().unwrap(), "--nocapture"]);
            cmd
        };
        match std::env::var(CHILD).as_deref() {
            Ok(mode @ ("fail" | "missing" | "success")) => {
                // Exercise the actual plan diagnostic without opening a card.
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                crate::engine::qwen4::direct::decode::note_engine(None, &Default::default());
                if mode == "fail" {
                    std::process::exit(23);
                }
                if mode == "success" {
                    eprintln!("{}", "x".repeat(256 * 1024));
                    eprintln!("[loader] done");
                    std::fs::File::create_new("scales").unwrap().write_all(b"measured").unwrap();
                    println!("calibration output");
                }
                return;
            }
            Ok(mode @ ("open" | "broken")) => {
                if mode == "broken" {
                    let error = io::stderr().write_all(b"check stderr").unwrap_err();
                    assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
                }
                tell(format_args!("[gaudium] first-start calibration diagnostic"));
                let dir = std::env::temp_dir().join(format!("gaudium-calibration-{}", std::process::id()));
                std::fs::create_dir(&dir).unwrap();
                let table = dir.join("scales");
                let attempt = |mode| {
                    let mut cmd = subprocess(mode);
                    cmd.current_dir(&dir);
                    run_calibration(cmd, &table, &dir, "calibrate")
                };
                let failure = attempt("fail").unwrap_err();
                assert!(failure.contains("exit status: 23"), "{failure}");
                assert!(!table.exists());
                let missing = attempt("missing").unwrap_err();
                assert!(missing.contains("exit status: 0"), "{missing}");
                attempt("success").unwrap();
                assert_eq!(std::fs::read_to_string(table).unwrap(), "measured");
                std::fs::remove_dir_all(dir).unwrap();
                return;
            }
            _ => {}
        }

        let normal = subprocess("open").output().unwrap();
        assert!(normal.status.success(), "{}", String::from_utf8_lossy(&normal.stdout));
        let log = String::from_utf8(normal.stderr).unwrap();
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        assert!(log.contains("Qwen4 Direct engine"));
        assert!(log.contains("[loader] done"));
        let (writer, reader) = UnixStream::pair().unwrap();
        drop(reader);
        let broken = subprocess("broken").stderr(Stdio::from(OwnedFd::from(writer))).output().unwrap();
        assert!(broken.status.success(), "{broken:?}");
        for output in [normal.stdout, broken.stdout] {
            assert!(String::from_utf8_lossy(&output).contains("calibration output"));
        }
    }

    /// Another text gives another table, and the task scores of the FP8 formats have to be measured again.
    #[test]
    fn the_texts_are_those_the_judged_tables_were_measured_on() {
        let all: String = texts().into_iter().map(|(name, text)| format!("{name}\n{text}\n")).collect();
        assert_eq!(crate::synapse::recipe_cache::sha256_hex(all.as_bytes()), "2d1bcefcb81efc967f72fcf4048d9db7eebb9a8ae2a01969daffd57f0f3aa6f5");
    }

    #[test]
    fn the_texts_are_several_kinds_and_none_is_too_long() {
        let all = texts();
        assert_eq!(all.len(), 9);
        assert!(all.iter().all(|(_, t)| !t.trim().is_empty() && t.chars().count() <= LONGEST));
        let names: std::collections::BTreeSet<_> = all.iter().map(|(n, _)| n).collect();
        let kinds: std::collections::BTreeSet<_> = all.iter().map(|(_, t)| t).collect();
        assert_eq!((names.len(), kinds.len()), (9, 9));
    }

    #[test]
    fn only_a_load_that_has_no_table_and_needs_one_measures() {
        let dir = std::env::temp_dir().join(format!("gaudium-first-scales-{}", std::process::id()));
        let mut cfg = EngineConfig::new(dir.join("M"), PathBuf::new());
        let spec = |family, fp8_quantized| ModelSpec { family, fp8_quantized, ..super::super::gemma4::tests::e4b() };
        use {ModelFamily::*, WeightPrecision::*};
        let needs = |cfg: &EngineConfig, family, file| missing(cfg, &spec(family, file)).is_some();
        if fp8_pack::configured_act(&cfg).is_some() {
            return; // (this machine names a table for every load)
        }
        for family in [Qwen3, Qwen35Dense, Qwen35Moe, MuseGlimmer, Gemma4] {
            // an FP8 file loads as FP8 unasked, a BF16 one does not
            cfg.precision = Auto;
            assert!(needs(&cfg, family, true) && !needs(&cfg, family, false), "{family:?}");
            for (precision, needed) in [(Fp8, true), (Fp8All, true), (Bf16, false), (Lbf16, false)] {
                cfg.precision = precision;
                assert_eq!(needs(&cfg, family, true), needed, "{family:?} {precision:?}");
            }
        }
        // the experts of Qwen4 scale their rows as they run
        for (precision, needed) in [(Auto, false), (Fp8, false), (HybridMoeFp8, false), (Fp8All, true)] {
            cfg.precision = precision;
            assert_eq!(needs(&cfg, Qwen4Moe, true), needed, "{precision:?}");
            assert!(!needs(&cfg, Inkling2, false));
        }
        cfg.precision = Fp8;
        cfg.fp8_calibrate = true;
        assert!(!needs(&cfg, Gemma4, true), "a calibration does not start another");
        cfg.fp8_calibrate = false;
        let table = fp8_pack::act_path_of(&cfg);
        std::fs::create_dir_all(table.parent().unwrap()).unwrap();
        std::fs::write(&table, "").unwrap();
        assert!(!needs(&cfg, Gemma4, true), "it has one");
        std::fs::remove_file(&table).unwrap();
        cfg.fp8_act = Some("named".into());
        assert!(!needs(&cfg, Gemma4, true), "one was named");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_server_with_a_card_queue_is_told_the_command_and_opens_nothing() {
        let dir = std::env::temp_dir().join(format!("gaudium-first-scales-shared-{}", std::process::id()));
        let model = dir.join("M");
        std::fs::create_dir_all(&model).unwrap();
        let text = r#""hidden_size": 2560, "intermediate_size": 10240, "num_attention_heads": 8,
            "num_key_value_heads": 2, "num_global_key_value_heads": null, "sliding_window": 512,
            "attention_k_eq_v": false, "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 18"#;
        std::fs::write(model.join("config.json"), super::super::gemma4::tests::spec_json(text, 42, 6)).unwrap();
        let mut cfg = EngineConfig::new(dir.join("absent"), "kernels".into());
        cfg.precision = WeightPrecision::Fp8;
        ensure(&cfg, Path::new("h6"), true).expect("the load names the missing model");
        cfg = EngineConfig::new(model, "kernels".into());
        ensure(&cfg, Path::new("h6"), true).unwrap();
        cfg.precision = WeightPrecision::Fp8All;
        if fp8_pack::configured_act(&cfg).is_none() {
            let e = ensure(&cfg, Path::new("h6"), true).unwrap_err();
            assert!(e.contains("--fp8-calibrate") && e.contains("--g4-direct") && e.contains("queue"), "{e}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

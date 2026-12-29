//! The activation scales of a model that starts with FP8 weights and has no table yet: measured once by the
//! shared calibration (`gaudium --fp8-calibrate`) over texts of our own, and kept beside the checkpoint. A
//! published FP8 file brings no such scales, so whoever has only that file gets a table made from it.
use super::{fp8_graph::WeightPrecision, fp8_pack, EngineConfig, ModelSpec};
use super::direct_target::DirectTarget;
#[cfg(test)]
use crate::model_spec::ModelFamily;
use std::path::{Path, PathBuf};
use std::process::Command;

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
    let collector = DirectTarget::for_model(spec.family).is_ok_and(DirectTarget::measures_scales);
    (dense && collector && !cfg.fp8_calibrate && fp8_pack::configured_act(cfg).is_none() && !path.exists()).then_some(path)
}

/// The table [`ensure`] has to make for this load first.
pub fn table_to_make(cfg: &EngineConfig) -> Option<PathBuf> {
    missing(cfg, &super::model_spec(&cfg.model_dir).ok()?)
}

/// Whether [`ensure`] has a table to make for this load first.
pub fn needed(cfg: &EngineConfig) -> bool {
    table_to_make(cfg).is_some()
}

/// Makes the table a Direct load of `cfg` is missing, on the card, in a process of its own that has released
/// the card when this returns. Nothing in this process may have the card open. `shared`: the card is handed
/// out by a queue this process has no turn of, so nothing is measured and the error says how to do it.
// TODO(rusty-bends-overhaul): no card is opened while `shared`, and a table that a run did not finish is not left behind.
pub fn ensure(cfg: &EngineConfig, h6: &Path, shared: bool) -> Result<(), String> {
    // (a model that cannot be read is refused by the checks of the start, in their order and words)
    let Ok(spec) = super::model_spec(&cfg.model_dir) else { return Ok(()) };
    let Some(table) = missing(cfg, &spec) else { return Ok(()) };
    let (flag, model) = (DirectTarget::for_model(spec.family)?.flag, cfg.model_dir.display());
    let by_hand = format!("gaudium --fp8-calibrate --model {model} --kernels {} {flag} <H6>", cfg.kernels_dir.display());
    if shared {
        return Err(format!("FP8 weights need a table of activation scales, {}, and this server gets its card from a queue: make the table once with `{by_hand}`", table.display()));
    }
    // Verify a physical card (selected PCI card(s) or default card) exists and reports HBM, and
    // validate launcher substitutions (`{module}`) for every selected card before creating a probe
    // file or spawning a calibration child.
    super::direct_hbm::limit_for(cfg)?;
    #[cfg(target_os = "linux")]
    if let Some(list) = cfg.cards.as_deref() {
        let (resolved, _) = super::direct_hbm::pci_placement_for(list)?;
        super::multi_card::seat::check_launch_for(
            std::env::var(super::multi_card::seat::LAUNCH).ok().as_deref(),
            &resolved,
        )?;
    }
    // (before minutes of card time: the place takes a file)
    let dir = table.parent().ok_or("a table without a folder")?;
    let probe = dir.join(format!(".writable-{}", std::process::id()));
    std::fs::create_dir_all(dir).and_then(|()| std::fs::write(&probe, "")).and_then(|()| std::fs::remove_file(&probe)).map_err(|e| {
        format!("FP8 weights need a table of activation scales and {} cannot be written ({e}): make it elsewhere with `{by_hand} --out <file>` and name it with --fp8-act", dir.display())
    })?;
    eprintln!("[gaudium] first start of {model} with FP8 weights: measuring its activation scales. This loads the model once in BF16 and happens only once");
    let start = std::time::Instant::now();
    let mut run = calibration_command(cfg, flag, h6, &table)?;
    // (the card's setup of the model's own worker, which a server that also runs others names apart)
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let _copy = super::direct_owner::one_lane_environment(&mut run, &spec)?;
    let status = run.status().map_err(|e| format!("start the FP8 calibration: {e}"))?;
    if !status.success() || !table.is_file() {
        return Err(format!("the FP8 calibration of {model} did not finish ({status}); its messages are above. By hand: `{by_hand}`"));
    }
    eprintln!("[gaudium] activation scales of {model} measured in {:.0} s, kept in {}", start.elapsed().as_secs_f64(), table.display());
    Ok(())
}

/// Builds the `--fp8-calibrate` child command for `cfg`. When `cfg.cards` names a PCI placement,
/// routes through `multi_card::seat::program` so the calibration child runs on the alias's own
/// selected card and does not inherit the parent's default card control variables.
fn calibration_command(cfg: &EngineConfig, flag: &str, h6: &Path, table: &Path) -> Result<Command, String> {
    let own = || std::env::current_exe().map_err(|e| format!("this program's path: {e}"));
    #[cfg(target_os = "linux")]
    {
        calibration_command_with(
            cfg,
            flag,
            h6,
            table,
            std::env::var(super::multi_card::seat::LAUNCH).ok().as_deref(),
            own,
            &super::multi_card::pci::resolve_pci_cards,
        )
    }
    #[cfg(not(target_os = "linux"))]
    {
        if cfg.cards.is_some() {
            return Err("--cards needs Linux".into());
        }
        let mut run = Command::new(own()?);
        run.arg("--fp8-calibrate")
            .arg("--model")
            .arg(&cfg.model_dir)
            .arg("--kernels")
            .arg(&cfg.kernels_dir)
            .arg(flag)
            .arg(h6)
            .arg("--out")
            .arg(table);
        Ok(run)
    }
}

#[cfg(target_os = "linux")]
fn calibration_command_with(
    cfg: &EngineConfig,
    flag: &str,
    h6: &Path,
    table: &Path,
    launch: Option<&str>,
    own_exe: impl FnOnce() -> Result<PathBuf, String>,
    resolve: &dyn Fn(&[super::multi_card::pci::PciAddr]) -> Result<Vec<super::multi_card::pci::CardDeviceInfo>, String>,
) -> Result<Command, String> {
    let mut run = if let Some(list) = cfg.cards.as_deref() {
        // FP8 calibration intentionally runs one BF16 child on the first selected card of a
        // multi-replica server alias (matching `aliases.rs` BF16 calibration capacity checks).
        let parsed = super::multi_card::pci::parse_pci_list(list)?;
        let idx = cfg.card_at.as_ref().map_or(0, |s| s.at);
        let card = parsed
            .get(idx)
            .ok_or_else(|| format!("no calibration card {idx} of {}", parsed.len()))?;
        let mut one = cfg.clone();
        one.cards = Some(card.canonical());
        one.card_at = None;
        super::multi_card::seat::program_with(&one, launch, own_exe, resolve)?
    } else {
        Command::new(own_exe()?)
    };
    run.arg("--fp8-calibrate")
        .arg("--model")
        .arg(&cfg.model_dir)
        .arg("--kernels")
        .arg(&cfg.kernels_dir)
        .arg(flag)
        .arg(h6)
        .arg("--out")
        .arg(table);
    Ok(run)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Characters of one text: a request of a few thousand tokens, with several prompt steps in it.
    const LONGEST: usize = 12_000;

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
            assert!(!needs(&cfg, NemoChonk, false));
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
            "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 18,
            "max_position_embeddings": 131072"#;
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

    #[test]
    fn ensure_refuses_missing_pci_card_before_probe_or_spawn() {
        use super::super::direct_hbm::{with_test_probes, TestFixture, TEST_CARD_BYTES};
        use super::super::multi_card::pci::PciAddr;

        let dir = std::env::temp_dir().join(format!("gaudium-first-scales-pci-{}", std::process::id()));
        let model = dir.join("M");
        std::fs::create_dir_all(&model).unwrap();
        let text = r#""hidden_size": 2560, "intermediate_size": 10240, "num_attention_heads": 8,
            "num_key_value_heads": 2, "num_global_key_value_heads": null, "sliding_window": 512,
            "attention_k_eq_v": false, "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 18,
            "max_position_embeddings": 131072"#;
        std::fs::write(model.join("config.json"), super::super::gemma4::tests::spec_json(text, 42, 6)).unwrap();

        let mut cfg = EngineConfig::new(model, "kernels".into());
        cfg.precision = WeightPrecision::Fp8All;
        cfg.cards = Some("09:00.0".into());
        if fp8_pack::configured_act(&cfg).is_none() {
            let fixture = TestFixture::from_cards(
                &[("01:00.0", 0, Some(TEST_CARD_BYTES))],
                Err("ambiguous default control".into()),
            );
            let miss = PciAddr::parse("09:00.0").unwrap().canonical();
            let err = with_test_probes(fixture, || ensure(&cfg, Path::new("h6"), false)).unwrap_err();
            assert!(err.contains(&miss) && err.contains("not found"), "{err}");

            // Cardless default host (`cards = None`, `default_control = Ok(None)`): live
            // calibration refuses before probe creation or spawn, while offline Gemma 4
            // `calibration_bytes(..., None)` still succeeds.
            let mut default_cfg = cfg.clone();
            default_cfg.cards = None;
            let cardless = TestFixture::from_cards(&[], Ok(None));
            with_test_probes(cardless, || {
                let err_ensure = ensure(&default_cfg, Path::new("h6"), false).unwrap_err();
                assert!(
                    err_ensure.contains("no card is on this machine"),
                    "ensure must refuse cardless default host: {err_ensure}"
                );
                let mut cal = EngineConfig::new(default_cfg.model_dir.clone(), PathBuf::new());
                cal.precision = WeightPrecision::Bf16;
                cal.fp8_calibrate = true;
                cal.prefix_slots = 0;
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    assert!(
                        super::super::gemma4::direct::calibration_bytes(&cal, None).is_ok(),
                        "offline calibration_bytes must stay cardless-compatible"
                    );
                    let err_cal = super::super::gemma4::direct::calibrate(&cal, Path::new("h6"))
                        .err()
                        .expect("live calibrate must refuse cardless host");
                    assert!(err_cal.contains("no card is on this machine"), "{err_cal}");
                }
            });
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn calibration_command_uses_selected_pci_card_and_drops_parent_card_env() {
        use super::super::multi_card::pci::{CardDeviceInfo, PciAddr};

        let mut cfg = EngineConfig::new("model".into(), "kernels".into());
        cfg.cards = Some("02:00.0".into());
        let card_b = PciAddr::parse("02:00.0").unwrap().canonical();
        let own = || std::env::current_exe().map_err(|e| e.to_string());
        let resolve = |requested: &[PciAddr]| -> Result<Vec<CardDeviceInfo>, String> {
            Ok(requested
                .iter()
                .map(|pci| CardDeviceInfo {
                    pci: pci.clone(),
                    accel_index: 1,
                    module_id: Some(1),
                    compute_node: PathBuf::from("/dev/accel/accel1"),
                    control_node: PathBuf::from("/dev/accel/accel_controlD1"),
                })
                .collect())
        };
        let cmd = calibration_command_with(
            &cfg,
            "--g4-direct",
            Path::new("h6"),
            Path::new("scales.txt"),
            Some("card-launcher --only {pci} --"),
            own,
            &resolve,
        )
        .unwrap();
        assert_eq!(cmd.get_program(), "card-launcher");
        let args: Vec<String> = cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(args.iter().any(|a| a == &card_b), "expected {card_b} in {args:?}");
        assert!(args.iter().any(|a| a == "--fp8-calibrate"), "{args:?}");
        for key in [
            "GAUDIUM_CARDS",
            crate::media::probe::CARD_CONTROL_ENV,
            crate::media::probe::ACCEL_INDEX_ENV,
        ] {
            assert!(
                cmd.get_envs().any(|(k, v)| k == key && v.is_none()),
                "expected {key} removed from calibration command"
            );
        }

        // Server multi-replica alias: calibration intentionally runs on the first selected card.
        let card_a = PciAddr::parse("01:00.0").unwrap().canonical();
        let mut multi = cfg.clone();
        multi.cards = Some("01:00.0,02:00.0".into());
        let multi_cmd = calibration_command_with(
            &multi,
            "--g4-direct",
            Path::new("h6"),
            Path::new("scales.txt"),
            Some("card-launcher --only {pci} --"),
            own,
            &resolve,
        )
        .unwrap();
        let multi_args: Vec<String> = multi_cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        assert!(multi_args.iter().any(|a| a == &card_a), "expected first card {card_a} in {multi_args:?}");
    }
}

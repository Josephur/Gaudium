//! The activation scales of a model that starts with FP8 weights and has no table yet: measured once by the
//! shared calibration (`gaudium --fp8-calibrate`) over texts of our own, and kept beside the checkpoint. A
//! published FP8 file brings no such scales, so whoever has only that file gets a table made from it.
use super::{fp8_graph::WeightPrecision, fp8_pack, EngineConfig, ModelSpec};
use super::direct_target::DirectTarget;
#[cfg(test)]
use crate::model_spec::ModelFamily;
use std::path::{Path, PathBuf};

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

/// Whether [`ensure`] has a table to make for this load first.
pub fn needed(cfg: &EngineConfig) -> bool {
    super::model_spec(&cfg.model_dir).is_ok_and(|spec| missing(cfg, &spec).is_some())
}

/// Whether the table of activation scales is there when a load's options are decided. An owner's own
/// admission takes this, so the check before a calibration is the one its load runs afterwards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scales {
    /// The load reads its table: a missing or foreign one is refused.
    Read,
    /// [`ensure`] measures the table before the load: everything is decided but what the table says.
    Pending,
}

impl Scales {
    /// `Pending` exactly where [`ensure`] would measure a table for a load of `cfg`.
    // TODO(rusty-bends-overhaul): a load is admitted without its table only if `ensure` makes that table first.
    pub fn of(cfg: &EngineConfig, ensures: bool) -> Self {
        if ensures && needed(cfg) { Self::Pending } else { Self::Read }
    }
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
    // (before minutes of card time: the program that measures is one that runs the calibration, and the
    // place takes a file)
    // A load on a named card measures on that card, shown to the child as it is to the load's worker.
    #[cfg(target_os = "linux")]
    let mut run = super::multi_card::seat::program(cfg)?;
    #[cfg(not(target_os = "linux"))]
    let mut run = crate::child_program::command()?;
    let dir = table.parent().ok_or("a table without a folder")?;
    let probe = dir.join(format!(".writable-{}", std::process::id()));
    std::fs::create_dir_all(dir).and_then(|()| std::fs::write(&probe, "")).and_then(|()| std::fs::remove_file(&probe)).map_err(|e| {
        format!("FP8 weights need a table of activation scales and {} cannot be written ({e}): make it elsewhere with `{by_hand} --out <file>` and name it with --fp8-act", dir.display())
    })?;
    eprintln!("[gaudium] first start of {model} with FP8 weights: measuring its activation scales. This loads the model once in BF16 and happens only once");
    let start = std::time::Instant::now();
    run.arg("--fp8-calibrate").arg("--model").arg(&cfg.model_dir).arg("--kernels").arg(&cfg.kernels_dir).arg(flag).arg(h6).arg("--out").arg(&table);
    // First-load calibration runs the target model in BF16 with no drafter, so inherited drafter
    // environment variables from the parent must not leak into the calibration child.
    // TODO(rusty-bends-overhaul): the calibration child never inherits parent drafter env vars.
    for var in super::step_opts::DRAFTER_ENV_VARS {
        run.env_remove(var);
    }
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

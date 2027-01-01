//! Calibrations driven through an engine of the test's own, and the checkpoint they are keyed on.

use super::*;

/// A directory that fingerprints as a checkpoint, and the configuration of an automatic load of it.
fn checkpoint(tag: &str) -> (PathBuf, EngineConfig) {
    let dir = std::env::temp_dir().join(format!("gaudium-probes-{tag}-{}-{:?}", std::process::id(), std::thread::current().id()));
    let _ = std::fs::remove_dir_all(&dir);
    let model = dir.join("M");
    std::fs::create_dir_all(&model).unwrap();
    for (name, text) in [("config.json", "{}"), ("tokenizer.json", "{}"), ("model.safetensors", "w")] {
        std::fs::write(model.join(name), text).unwrap();
    }
    let mut cfg = EngineConfig::new(model, PathBuf::new());
    cfg.probes_file = Some(PathBuf::from(options::PROBES_AUTO));
    cfg.fp8_act = None;
    (dir, cfg)
}

#[test]
fn the_fingerprint_holds_the_table_an_fp8_load_reads_wherever_it_is() {
    use crate::engine::fp8_graph::WeightPrecision;
    // Exercise default resolution without changing the environment of concurrent tests or
    // writing to a caller's table. The child must actually run this test.
    if std::env::var_os("GAUDIUM_FP8_ACT").is_some() {
        let child = gaudium_base::process::Command::new(std::env::current_exe().unwrap())
            .env_remove("GAUDIUM_FP8_ACT")
            .args(["--exact", std::thread::current().name().unwrap()])
            .output().unwrap();
        assert!(child.status.success() && String::from_utf8_lossy(&child.stdout).contains("1 passed"), "{child:?}");
        return;
    }
    let (dir, mut cfg) = checkpoint("act");
    let digest = |cfg: &EngineConfig| {
        let mut h = Sha256::new();
        act_table(cfg, &mut h).map(|()| h.finalize_hex())
    };
    let none = Sha256::new().finalize_hex();
    let table = crate::engine::fp8_pack::act_path_of(&cfg);
    assert!(table.starts_with(&dir), "unexpected table {}", table.display());
    // no table: an FP8 load has nothing to run with, the others read none
    cfg.precision = WeightPrecision::Fp8;
    assert!(digest(&cfg).unwrap_err().contains("act_scales"));
    for precision in [WeightPrecision::Auto, WeightPrecision::HybridMoeFp8] {
        cfg.precision = precision;
        assert_eq!(digest(&cfg).unwrap(), none);
    }
    // the default table is in an FP8 fingerprint without being named, and its contents count
    std::fs::create_dir_all(table.parent().unwrap()).unwrap();
    std::fs::write(&table, "site 1.0\n").unwrap();
    cfg.precision = WeightPrecision::Fp8;
    let first = digest(&cfg).unwrap();
    assert_ne!(first, none);
    assert_eq!(fingerprint(&cfg).unwrap(), fingerprint(&cfg).unwrap());
    let key = fingerprint(&cfg).unwrap();
    std::fs::write(&table, "site 2.0\n").unwrap();
    assert_ne!(digest(&cfg).unwrap(), first);
    assert_ne!(fingerprint(&cfg).unwrap(), key);
    // FP8 experts alone read the layers it keeps, so it counts for them once it is there
    cfg.precision = WeightPrecision::HybridMoeFp8;
    assert_ne!(digest(&cfg).unwrap(), none);
    cfg.precision = WeightPrecision::Fp8;
    // a named table takes the default one's place
    let named = dir.join("named.txt");
    std::fs::write(&named, "site 1.0\n").unwrap();
    cfg.fp8_act = Some(named);
    assert_eq!(digest(&cfg).unwrap(), first);
    // a BF16 load reads no table
    cfg.precision = WeightPrecision::Bf16;
    assert_eq!(digest(&cfg).unwrap(), none);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The file named for every model is one model's only if it fits and, where it says what it was
/// calibrated for, was calibrated for this checkpoint at this precision.
#[test]
fn a_file_for_every_model_is_foreign_to_the_checkpoints_it_was_not_made_for() {
    use crate::engine::fp8_graph::WeightPrecision;
    let (dir, mut cfg) = checkpoint("foreign");
    cfg.precision = WeightPrecision::Bf16;
    let file = dir.join("shared.json");
    let by_hand = crate::nic::probes::tests::file(24, 2); // layer 47, rows of 24 values
    let foreign = |cfg: &EngineConfig, hidden, units| super::foreign(cfg, &file, hidden, units).unwrap();
    std::fs::write(&file, &by_hand).unwrap();
    assert_eq!(foreign(&cfg, 24, 64), None, "made by hand and it fits");
    assert_eq!(foreign(&cfg, 24, 48), None);
    for (hidden, units) in [(24, 47), (24, 40), (16, 64), (32, 64)] {
        let why = foreign(&cfg, hidden, units).unwrap();
        assert!(why.contains("layer 47") && why.contains(&format!("rows of {hidden}")), "{why}");
    }
    // a calibrated file is its own checkpoint's, at its own precision
    let made_for = |key: &str| std::fs::write(&file, by_hand.replacen('{', &format!("{{\"calibration\":{{\"fingerprint\":\"{key}\"}},"), 1)).unwrap();
    made_for(&fingerprint(&cfg).unwrap());
    assert_eq!(foreign(&cfg, 24, 64), None);
    cfg.precision = WeightPrecision::Auto;
    assert!(foreign(&cfg, 24, 64).unwrap().contains("another checkpoint or precision"));
    cfg.precision = WeightPrecision::Bf16;
    std::fs::write(cfg.model_dir.join("config.json"), "{\"a\":1}").unwrap();
    assert!(foreign(&cfg, 24, 64).is_some());
    // a file that cannot be read fails the start, whoever it is for
    std::fs::write(&file, "{}").unwrap();
    assert!(super::foreign(&cfg, &file, 24, 64).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

// SIGTERM during a calibration: the engine ends the reply early and as a success. The
// calibration must not train on it, write a file, record a failure or open the model again.
#[test]
fn a_stop_during_calibration_leaves_no_file_no_failure_and_opens_nothing_more() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    struct Stopper {
        stop: Arc<AtomicBool>,
        asked: Arc<AtomicUsize>,
    }
    impl GenEngine for Stopper {
        fn spec(&self) -> &crate::engine::ModelSpec {
            unreachable!("a calibration reads no model description")
        }
        fn max_ctx(&self) -> u64 {
            4096
        }
        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }
        fn generate_cancellable(
            &mut self,
            _prompt: &[i32],
            _params: &GenParams,
            _cancel: Option<&AtomicBool>,
            on_token: &mut dyn FnMut(i32),
        ) -> Result<crate::engine::GenReport, String> {
            self.asked.fetch_add(1, Ordering::Relaxed);
            on_token(65);
            self.stop.store(true, Ordering::Relaxed);
            Ok(crate::engine::GenReport::default())
        }
    }
    let (dir, cfg) = checkpoint("stop");
    let cache = cache_path(&cfg.model_dir);
    let failed = cache.with_file_name(probes::FAILED_NAME);
    let (stop, asked, opens) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)), AtomicUsize::new(0));
    let cfg = EngineConfig { lanes: 4, ..cfg };
    let open = |c: &EngineConfig| -> Result<Box<dyn GenEngine>, String> {
        opens.fetch_add(1, Ordering::Relaxed);
        assert_eq!(c.lanes, 1, "a capture runs on one lane");
        // the capture load begins the file its rows go to
        capture::Writer::open(c.probes_file.as_deref().unwrap(), 59, 12)?;
        Ok(Box::new(Stopper { stop: Arc::clone(&stop), asked: Arc::clone(&asked) }))
    };
    let tokenizer = crate::tokenizer::test_tokenizer(&[]);
    let prompt = |text: &str, _think: bool| Ok(text.bytes().map(i32::from).collect());
    let chat = Chat { tokenizer: &tokenizer, prompt: &prompt, think_open: "<think>", think_close: "</think>", eos: &[] };
    let requested = || stop.load(Ordering::Relaxed);
    let nothing_left = || {
        let left: Vec<_> = std::fs::read_dir(cache.parent().unwrap()).map(|d| d.flatten().map(|e| e.file_name()).collect()).unwrap_or_default();
        assert!(left.is_empty(), "{left:?}");
        assert!(!probes::failure_recorded(&failed));
    };
    // the stop arrives inside the first reply: one prompt asked, one engine opened
    let stopped = load_until(None, &cfg, Ok(&chat), &open, &requested).err().unwrap();
    assert_eq!(stopped, STOPPED);
    assert_eq!((opens.load(Ordering::Relaxed), asked.load(Ordering::Relaxed)), (1, 1));
    nothing_left();
    // a load that begins after the stop opens nothing at all
    assert_eq!(load_until(None, &cfg, Ok(&chat), &open, &requested).err().unwrap(), STOPPED);
    assert_eq!((opens.load(Ordering::Relaxed), asked.load(Ordering::Relaxed)), (1, 1));
    nothing_left();
    // without a stop the same short replies are a failed calibration, which is recorded
    stop.store(false, Ordering::Relaxed);
    struct Quiet(Stopper);
    impl GenEngine for Quiet {
        fn spec(&self) -> &crate::engine::ModelSpec {
            self.0.spec()
        }
        fn max_ctx(&self) -> u64 {
            4096
        }
        fn hbm_bytes(&self) -> [u64; 5] {
            [0; 5]
        }
        fn generate_cancellable(
            &mut self,
            _prompt: &[i32],
            _params: &GenParams,
            _cancel: Option<&AtomicBool>,
            on_token: &mut dyn FnMut(i32),
        ) -> Result<crate::engine::GenReport, String> {
            on_token(65);
            Ok(crate::engine::GenReport::default())
        }
    }
    let quiet = |c: &EngineConfig| -> Result<Box<dyn GenEngine>, String> {
        opens.fetch_add(1, Ordering::Relaxed);
        let capturing = c.probes_file.as_deref().is_some_and(probes::capture_request);
        assert_eq!(c.lanes, if capturing { 1 } else { 4 });
        if capturing {
            capture::Writer::open(c.probes_file.as_deref().unwrap(), 59, 12)?;
        }
        Ok(Box::new(Quiet(Stopper { stop: Arc::clone(&stop), asked: Arc::clone(&asked) })))
    };
    assert!(load_until(None, &cfg, Ok(&chat), &quiet, &requested).is_ok());
    assert!(probes::failure_recorded(&failed) && !cache.exists());
    assert_eq!(opens.load(Ordering::Relaxed), 3);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn named_probes_check_matches_refuses_mismatch_and_accepts_unknown_origin() {
    use crate::engine::fp8_graph::WeightPrecision;
    let (dir, mut cfg) = checkpoint("named_fp");
    cfg.precision = WeightPrecision::Bf16;
    let file = dir.join("named.json");
    let raw = crate::nic::probes::tests::file(24, 2);

    // 1. Matching checkpoint fingerprint: kept with no unavailable note.
    let key = fingerprint(&cfg).unwrap();
    std::fs::write(
        &file,
        raw.replacen('{', &format!("{{\"calibration\":{{\"fingerprint\":\"{key}\"}},"), 1),
    )
    .unwrap();
    crate::nic::probes::forget(&file);
    cfg.probes_file = Some(file.clone());
    let kept = options::planned_apart(|| {
        let out = super::check_named_probes(&cfg);
        assert!(!options::has_load_note(options::PROBES_FLAG));
        out
    });
    assert_eq!(kept.probes_file.as_deref(), Some(file.as_path()));

    // 2. Mismatched checkpoint fingerprint (edited checkpoint with same shapes): refused with an
    // unavailable note, leaving probes_file = None so the model still loads.
    std::fs::write(cfg.model_dir.join("config.json"), "{\"edited\":true}").unwrap();
    let refused = options::planned_apart(|| {
        let out = super::check_named_probes(&cfg);
        assert!(options::has_load_note(options::PROBES_FLAG));
        out
    });
    assert_eq!(refused.probes_file, None);

    // 3. Older file without a fingerprint: accepted (unknown origin).
    std::fs::write(&file, &raw).unwrap();
    crate::nic::probes::forget(&file);
    let legacy = options::planned_apart(|| {
        let out = super::check_named_probes(&cfg);
        assert!(!options::has_load_note(options::PROBES_FLAG));
        out
    });
    assert_eq!(legacy.probes_file.as_deref(), Some(file.as_path()));
    assert!(crate::nic::probes::load(&file).unwrap().fingerprint.is_none());

    let _ = std::fs::remove_dir_all(&dir);
}


#[test]
fn fingerprint_supports_params_json_checkpoints_and_preserves_config_json_digests() {
    use crate::engine::fp8_graph::WeightPrecision;
    // 1. config.json checkpoint keeps its exact digest even if params.json is also present.
    let (cfg_dir, mut cfg) = checkpoint("cfg_precedence");
    cfg.precision = WeightPrecision::Bf16;
    let cfg_key = fingerprint(&cfg).unwrap();
    std::fs::write(cfg.model_dir.join("params.json"), "{\"extra\":1}").unwrap();
    assert_eq!(fingerprint(&cfg).unwrap(), cfg_key);

    // 2. NemoChonk-style params.json + tekken.json checkpoint (no config.json) fingerprints
    //    cleanly, detects edits to params.json, and works with check_named_probes.
    let nemo_dir = std::env::temp_dir().join(format!(
        "gaudium-probes-params-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&nemo_dir);
    let model = nemo_dir.join("Nemo");
    std::fs::create_dir_all(&model).unwrap();
    for (name, text) in [
        ("params.json", "{\"n_layers\":1}"),
        ("tekken.json", "{}"),
        ("model.safetensors", "w"),
    ] {
        std::fs::write(model.join(name), text).unwrap();
    }
    let mut nemo_cfg = EngineConfig::new(model.clone(), PathBuf::new());
    nemo_cfg.precision = WeightPrecision::Bf16;
    let nemo_key = fingerprint(&nemo_cfg).unwrap();
    assert_eq!(fingerprint(&nemo_cfg).unwrap(), nemo_key);

    let file = nemo_dir.join("named.json");
    let raw = crate::nic::probes::tests::file(24, 2);
    std::fs::write(
        &file,
        raw.replacen('{', &format!("{{\"calibration\":{{\"fingerprint\":\"{nemo_key}\"}},"), 1),
    )
    .unwrap();
    crate::nic::probes::forget(&file);
    nemo_cfg.probes_file = Some(file.clone());
    let kept = options::planned_apart(|| {
        let out = super::check_named_probes(&nemo_cfg);
        assert!(!options::has_load_note(options::PROBES_FLAG));
        out
    });
    assert_eq!(kept.probes_file.as_deref(), Some(file.as_path()));

    // Editing params.json changes the fingerprint and causes check_named_probes to refuse.
    std::fs::write(model.join("params.json"), "{\"n_layers\":2}").unwrap();
    assert_ne!(fingerprint(&nemo_cfg).unwrap(), nemo_key);
    let refused = options::planned_apart(|| {
        let out = super::check_named_probes(&nemo_cfg);
        assert!(options::has_load_note(options::PROBES_FLAG));
        out
    });
    assert_eq!(refused.probes_file, None);

    // 3. A folder with neither config.json nor params.json still fails.
    std::fs::remove_file(model.join("params.json")).unwrap();
    assert!(fingerprint(&nemo_cfg).is_err());

    let _ = std::fs::remove_dir_all(&cfg_dir);
    let _ = std::fs::remove_dir_all(&nemo_dir);
}
